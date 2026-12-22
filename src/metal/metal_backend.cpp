#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "metal/metal_backend.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>

#include "metal/kernels_source.h"
#include "quant/quantize.h"

namespace tinyinfer {
namespace {

using BufferPtr = NS::SharedPtr<MTL::Buffer>;

// These mirror the structs of the same names in kernels.metal.
struct LinearParams {
    uint32_t rows, cols;
};
struct NormParams {
    uint32_t width;
    float eps;
};
struct AttentionParams {
    uint32_t heads, kv_heads, dim, start, capacity;
};

// A position inside a GPU buffer.
struct Slice {
    MTL::Buffer* buffer = nullptr;
    size_t offset = 0;
};

// A weight tensor as the kernels see it.
struct Matrix {
    Slice codes, scales, zeros;
    LinearParams shape{};
    DType dtype{};
};

struct Layer {
    Slice input_norm, post_attn_norm, q_bias, k_bias, v_bias;
    Matrix q, k, v, o, gate, up, down;
};

std::runtime_error metal_error(const std::string& what, NS::Error* error) {
    return std::runtime_error(
        "Metal: " + what +
        (error ? std::string(": ") + error->localizedDescription()->utf8String() : std::string()));
}

class MetalBackend : public Backend {
  public:
    MetalBackend(std::shared_ptr<const ModelFile> file, int64_t context)
        : file_(std::move(file)),
          c_(file_->config()),
          capacity_(std::min(context, c_.max_position_embeddings)) {
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        device_ = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        if (!device_) throw std::runtime_error("Metal: no GPU available");
        queue_ = NS::TransferPtr(device_->newCommandQueue());
        if (c_.head_dim() % 4 != 0 || c_.head_dim() > 128)
            throw std::runtime_error("Metal: unsupported head dimension");
        compile();
        bind_weights();
        allocate();
    }

    const ModelConfig& config() const override { return c_; }
    int64_t length() const override { return length_; }
    int64_t capacity() const override { return capacity_; }
    void truncate(int64_t n) override {
        if (n < 0 || n > length_) throw std::invalid_argument("truncate: bad length");
        length_ = n;
    }

    std::vector<float> forward(const std::vector<int32_t>& tokens, int64_t num_logits) override {
        const int64_t n = static_cast<int64_t>(tokens.size());
        if (num_logits < 1 || num_logits > n)
            throw std::invalid_argument("forward: bad num_logits");
        if (length_ + n > capacity_) throw std::length_error("KV cache is full");
        for (const int32_t t : tokens)
            if (t < 0 || t >= c_.vocab_size)
                throw std::invalid_argument("token id out of range: " + std::to_string(t));

        std::vector<float> logits(num_logits * c_.vocab_size);
        for (int64_t begin = 0; begin < n; begin += kBatch) {
            const int64_t T = std::min(kBatch, n - begin);
            // The positions of this batch whose logits were asked for are its last `wanted` ones.
            const int64_t skipped = std::max<int64_t>(0, n - num_logits - begin);
            const int64_t wanted = std::max<int64_t>(0, T - skipped);
            run(&tokens[begin], T, wanted);
            if (wanted > 0)
                std::memcpy(&logits[(begin + T - wanted - (n - num_logits)) * c_.vocab_size],
                            logits_->contents(), wanted * c_.vocab_size * sizeof(float));
        }
        return logits;
    }

    std::map<std::string, double> profile;  // GPU seconds by kernel, filled while profiling
    bool profiling = false;

  private:
    static constexpr int64_t kBatch = 512;       // most positions per command buffer
    static constexpr int64_t kRowsPerGroup = 8;  // rows per threadgroup in gemv
    static constexpr int64_t kSimdWidth = 32;    // threads per SIMD group, on every Apple GPU

    void compile() {
        NS::Error* error = nullptr;
        const auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
        options->setLanguageVersion(MTL::LanguageVersion3_1);  // the first with bfloat
        const auto source = NS::String::string(kKernelsSource, NS::UTF8StringEncoding);
        const auto library = NS::TransferPtr(device_->newLibrary(source, options.get(), &error));
        if (!library) throw metal_error("cannot compile kernels", error);
        const NS::Array* names = library->functionNames();
        for (NS::UInteger i = 0; i < names->count(); ++i) {
            const auto* name = static_cast<NS::String*>(names->object(i));
            const auto function = NS::TransferPtr(library->newFunction(name));
            auto pipeline =
                NS::TransferPtr(device_->newComputePipelineState(function.get(), &error));
            if (!pipeline) throw metal_error(name->utf8String(), error);
            pipelines_[name->utf8String()] = std::move(pipeline);
        }
    }

    // Wraps the weights' memory in GPU buffers without copying it.
    void bind_weights() {
        for (const ModelFile::Region& r : file_->regions()) {
            auto buffer = NS::TransferPtr(
                device_->newBuffer(r.data, r.size, MTL::ResourceStorageModeShared, nullptr));
            if (!buffer) throw std::runtime_error("Metal: cannot map the weights");
            weight_buffers_.push_back(std::move(buffer));
        }
        const ModelWeights& w = file_->weights();
        for (const LayerWeights& l : w.layers)
            layers_.push_back({slice(l.input_norm), slice(l.post_attn_norm), slice(l.q_bias),
                               slice(l.k_bias), slice(l.v_bias), matrix(l.q_proj), matrix(l.k_proj),
                               matrix(l.v_proj), matrix(l.o_proj), matrix(l.gate_proj),
                               matrix(l.up_proj), matrix(l.down_proj)});
        final_norm_ = slice(w.final_norm);
        lm_head_ = matrix(w.lm_head);
    }

    Slice slice(const TensorView& t) const {
        for (size_t i = 0; i < weight_buffers_.size(); ++i) {
            const ModelFile::Region& r = file_->regions()[i];
            if (t.data >= r.data && t.data < r.data + r.size)
                return {weight_buffers_[i].get(), static_cast<size_t>(t.data - r.data)};
        }
        throw std::logic_error("Metal: tensor outside every region");
    }

    Matrix matrix(const TensorView& t) const {
        if (t.shape[1] % quant::kBlock != 0)
            throw std::runtime_error("Metal: row length must be a multiple of 32");
        if (t.shape[0] % kRowsPerGroup != 0)
            throw std::runtime_error("Metal: row count must be a multiple of 8");
        const Slice s = slice(t);
        Matrix m{s,
                 s,
                 s,
                 {static_cast<uint32_t>(t.shape[0]), static_cast<uint32_t>(t.shape[1])},
                 t.dtype};
        if (quant::is_quantized(t.dtype)) {
            const quant::Layout l = quant::layout(t.dtype, t.shape[0], t.shape[1]);
            m.scales.offset += l.scales_offset;
            if (t.dtype == DType::Q4A) m.zeros.offset += l.zeros_offset;
        }
        return m;
    }

    BufferPtr buffer(int64_t floats) {
        auto b = NS::TransferPtr(
            device_->newBuffer(floats * sizeof(float), MTL::ResourceStorageModeShared));
        if (!b) throw std::runtime_error("Metal: out of memory");
        return b;
    }

    void allocate() {
        const int64_t H = c_.hidden_size, F = c_.intermediate_size, D = c_.head_dim();
        const int64_t Q = c_.num_heads * D, KV = c_.num_kv_heads * D;
        x_ = buffer(kBatch * H);
        normed_ = buffer(kBatch * H);
        out_ = buffer(kBatch * H);
        q_ = buffer(kBatch * Q);
        heads_ = buffer(kBatch * Q);
        k_ = buffer(kBatch * KV);
        v_ = buffer(kBatch * KV);
        gate_ = buffer(kBatch * F);
        up_ = buffer(kBatch * F);
        keys_ = buffer(c_.num_layers * capacity_ * KV);
        values_ = buffer(c_.num_layers * capacity_ * KV);

        // The same FP32 arithmetic as cpu::Rope.
        rope_ = buffer(capacity_ * D);
        auto* table = static_cast<float*>(rope_->contents());
        for (int64_t i = 0; i < D / 2; ++i) {
            const float exponent = static_cast<float>(2 * i) / static_cast<float>(D);
            const float inv_freq = 1.0f / std::pow(static_cast<float>(c_.rope_theta), exponent);
            for (int64_t pos = 0; pos < capacity_; ++pos) {
                const float angle = static_cast<float>(pos) * inv_freq;
                table[pos * D + 2 * i] = std::cos(angle);
                table[pos * D + 2 * i + 1] = std::sin(angle);
            }
        }
    }

    // ------------------------------------------------------------ encoding

    void set(int index, const Slice& s) { encoder_->setBuffer(s.buffer, s.offset, index); }
    void set(int index, const BufferPtr& b) { encoder_->setBuffer(b.get(), 0, index); }
    template <typename Params>
    void set_params(int index, const Params& p) {
        encoder_->setBytes(&p, sizeof(p), index);
    }

    void begin() {
        commands_ = queue_->commandBufferWithUnretainedReferences();
        encoder_ = commands_->computeCommandEncoder(MTL::DispatchTypeConcurrent);
    }

    void finish() {
        encoder_->endEncoding();
        commands_->commit();
        commands_->waitUntilCompleted();
        if (commands_->status() == MTL::CommandBufferStatusError)
            throw metal_error("command buffer failed", commands_->error());
    }

    // Kernels may overlap on the GPU unless a barrier separates them. One is needed wherever a
    // kernel reads what an earlier one wrote.
    void barrier() { encoder_->memoryBarrier(MTL::BarrierScopeBuffers); }

    // Starts a kernel; the caller then sets its arguments and calls dispatch().
    void use(const std::string& kernel) {
        current_ = kernel;
        pipeline_ = pipelines_.at(kernel).get();
        encoder_->setComputePipelineState(pipeline_);
    }

    void dispatch(int64_t width, int64_t height = 1) {
        const auto max = pipeline_->maxTotalThreadsPerThreadgroup();
        encoder_->dispatchThreads(
            MTL::Size(width, height, 1),
            MTL::Size(std::min<int64_t>(width, static_cast<int64_t>(max)), 1, 1));
        after_dispatch();
    }

    void dispatch_groups(int64_t width, int64_t height, int64_t threads_per_group) {
        encoder_->dispatchThreadgroups(MTL::Size(width, height, 1),
                                       MTL::Size(threads_per_group, 1, 1));
        after_dispatch();
    }

    // While profiling, runs what was just encoded alone and records its GPU time.
    void after_dispatch() {
        if (!profiling) return;
        finish();
        profile[current_] += commands_->GPUEndTime() - commands_->GPUStartTime();
        begin();
    }

    void linear(const Matrix& w, const Slice& x, const BufferPtr& y, int64_t T) {
        use(std::string("gemv_") + dtype_name(w.dtype));
        set(0, w.codes);
        set(1, w.scales);
        set(2, w.zeros);
        set(3, x);
        set(4, y);
        set_params(5, w.shape);
        if (profiling)
            current_ += " " + std::to_string(w.shape.rows) + "x" + std::to_string(w.shape.cols);
        dispatch_groups(w.shape.rows / kRowsPerGroup, T, kSimdWidth);
    }
    void linear(const Matrix& w, const BufferPtr& x, const BufferPtr& y, int64_t T) {
        linear(w, Slice{x.get(), 0}, y, T);
    }

    void add_bias(const Slice& bias, const BufferPtr& y, uint32_t width, int64_t T) {
        use("add_bias");
        set(0, bias);
        set(1, y);
        set_params(2, width);
        dispatch(width, T);
    }

    void norm(const Slice& weight, const BufferPtr& x, const BufferPtr& y, int64_t T) {
        use("rms_norm");
        set(0, weight);
        set(1, x);
        set(2, y);
        set_params(3, NormParams{static_cast<uint32_t>(c_.hidden_size),
                                 static_cast<float>(c_.rms_norm_eps)});
        dispatch_groups(T, 1, kSimdWidth);
    }

    void add_to_residual(int64_t T) {
        use("add");
        set(0, x_);
        set(1, out_);
        dispatch(T * c_.hidden_size);
    }

    void encode_attention(int64_t index, int64_t T) {
        const Layer& l = layers_[index];
        const AttentionParams p{static_cast<uint32_t>(c_.num_heads),
                                static_cast<uint32_t>(c_.num_kv_heads),
                                static_cast<uint32_t>(c_.head_dim()),
                                static_cast<uint32_t>(length_), static_cast<uint32_t>(capacity_)};
        const size_t cache_offset =
            index * c_.num_kv_heads * capacity_ * c_.head_dim() * sizeof(float);
        const Slice keys{keys_.get(), cache_offset}, values{values_.get(), cache_offset};

        norm(l.input_norm, x_, normed_, T);
        barrier();
        linear(l.q, normed_, q_, T);
        linear(l.k, normed_, k_, T);
        linear(l.v, normed_, v_, T);
        barrier();
        add_bias(l.q_bias, q_, l.q.shape.rows, T);
        add_bias(l.k_bias, k_, l.k.shape.rows, T);
        add_bias(l.v_bias, v_, l.v.shape.rows, T);
        barrier();
        use("rope_queries");
        set(0, q_);
        set(1, rope_);
        set_params(2, p);
        dispatch(c_.num_heads, T);
        use("store_kv");
        set(0, k_);
        set(1, v_);
        set(2, keys);
        set(3, values);
        set(4, rope_);
        set_params(5, p);
        dispatch(c_.num_kv_heads, T);
        barrier();
        use("attention");
        set(0, q_);
        set(1, keys);
        set(2, values);
        set(3, heads_);
        set_params(4, p);
        // About 32 cached positions per thread, within the limits of one to eight SIMD groups.
        const int64_t groups = std::clamp<int64_t>((length_ + T) / 128, 1, 8);
        encoder_->setThreadgroupMemoryLength(groups * 16, 0);
        encoder_->setThreadgroupMemoryLength(groups * c_.head_dim() * sizeof(float), 1);
        dispatch_groups(c_.num_heads, T, groups * kSimdWidth);
        barrier();
        linear(l.o, heads_, out_, T);
        barrier();
        add_to_residual(T);
        barrier();
    }

    void encode_mlp(int64_t index, int64_t T) {
        const Layer& l = layers_[index];
        norm(l.post_attn_norm, x_, normed_, T);
        barrier();
        linear(l.gate, normed_, gate_, T);
        linear(l.up, normed_, up_, T);
        barrier();
        use("swiglu");
        set(0, gate_);
        set(1, up_);
        dispatch(T * c_.intermediate_size);
        barrier();
        linear(l.down, gate_, out_, T);
        barrier();
        add_to_residual(T);
        barrier();
    }

    // One batch. Leaves the logits of the last `wanted` positions in logits_.
    void run(const int32_t* tokens, int64_t T, int64_t wanted) {
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        const int64_t H = c_.hidden_size;
        auto* x = static_cast<float*>(x_->contents());
        for (int64_t t = 0; t < T; ++t)
            quant::unpack_row(file_->weights().embed_tokens, tokens[t], x + t * H);
        if (wanted > logits_capacity_) {
            logits_ = buffer(wanted * c_.vocab_size);
            logits_capacity_ = wanted;
        }

        begin();
        for (int64_t l = 0; l < c_.num_layers; ++l) {
            encode_attention(l, T);
            encode_mlp(l, T);
        }
        if (wanted > 0) {
            norm(final_norm_, x_, normed_, T);
            barrier();
            linear(lm_head_, Slice{normed_.get(), (T - wanted) * H * sizeof(float)}, logits_,
                   wanted);
        }
        finish();
        length_ += T;
    }

    std::shared_ptr<const ModelFile> file_;
    const ModelConfig& c_;
    int64_t capacity_;
    int64_t length_ = 0;

    NS::SharedPtr<MTL::Device> device_;
    NS::SharedPtr<MTL::CommandQueue> queue_;
    std::map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> pipelines_;
    std::vector<BufferPtr> weight_buffers_;
    std::vector<Layer> layers_;
    Slice final_norm_;
    Matrix lm_head_;

    // Activations of one batch, the KV cache [layer][kv head][position][dim], and the RoPE table.
    BufferPtr x_, normed_, out_, q_, k_, v_, heads_, gate_, up_, logits_, keys_, values_, rope_;
    int64_t logits_capacity_ = 0;

    // The command buffer being recorded.
    MTL::CommandBuffer* commands_ = nullptr;
    MTL::ComputeCommandEncoder* encoder_ = nullptr;
    MTL::ComputePipelineState* pipeline_ = nullptr;
    std::string current_;
};

}  // namespace

std::unique_ptr<Backend> make_metal_backend(std::shared_ptr<const ModelFile> file,
                                            const BackendOptions& options) {
    return std::make_unique<MetalBackend>(std::move(file), options.context);
}

std::map<std::string, double> profile_metal(std::shared_ptr<const ModelFile> file, int64_t context,
                                            int64_t tokens, int64_t repeats) {
    MetalBackend backend(std::move(file), context + tokens);
    if (context > 0) backend.forward(std::vector<int32_t>(context, 1000), 1);
    backend.profiling = true;
    for (int64_t i = 0; i < repeats; ++i) {
        backend.truncate(context);
        backend.forward(std::vector<int32_t>(tokens, 1000), 1);
    }
    for (auto& [kernel, seconds] : backend.profile) seconds /= static_cast<double>(repeats);
    return backend.profile;
}

}  // namespace tinyinfer
