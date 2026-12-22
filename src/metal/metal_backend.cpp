#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "metal/metal_backend.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <algorithm>
#include <chrono>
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
    uint32_t rows, cols, has_bias;
};
struct NormParams {
    uint32_t width;
    float eps;
    uint32_t has_update;
};
struct AttentionParams {
    uint32_t heads, kv_heads, start, capacity;
};

// A position inside a GPU buffer.
struct Slice {
    MTL::Buffer* buffer = nullptr;
    size_t offset = 0;
};

// A weight tensor as the kernels see it.
struct Matrix {
    Slice codes, scales, zeros, bias;
    LinearParams shape{};
    DType dtype{};
};

struct Layer {
    Slice input_norm, post_attn_norm;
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

    // Reads `bytes` of memory on the GPU and returns the bytes per second.
    double read_bandwidth(int64_t bytes) {
        constexpr int64_t kPerThread = 4096;  // as in read_memory
        const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        const BufferPtr data = buffer(bytes / sizeof(float)), out = buffer(1);
        std::memset(data->contents(), 1, bytes);  // touch every page first
        double best = 0;
        for (int i = 0; i < 20; ++i) {
            begin();
            use("read_memory");
            set(0, data);
            set(1, out);
            dispatch(bytes / kPerThread);
            finish();
            best = std::max(best, static_cast<double>(bytes) / last_gpu_seconds);
        }
        return best;
    }

    std::map<std::string, double> profile;  // GPU seconds by kernel, filled while profiling
    bool profiling = false;
    double last_gpu_seconds = 0;  // of the latest command buffer

  private:
    static constexpr int64_t kBatch = 512;        // most positions per command buffer
    static constexpr int64_t kGemmPositions = 4;  // use gemm from this many positions on
    static constexpr int64_t kRowsPerGroup = 8;   // rows per threadgroup in gemv
    static constexpr int64_t kTileRows = 32;      // rows and positions per threadgroup in gemm
    static constexpr int64_t kTilePositions = 16;
    static constexpr int64_t kSimdWidth = 32;  // threads per SIMD group, on every Apple GPU

    void compile() {
        NS::Error* error = nullptr;
        const auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
        options->setLanguageVersion(MTL::LanguageVersion3_1);  // the first with bfloat
        const auto source = NS::String::string(kKernelsSource, NS::UTF8StringEncoding);
        const auto library = NS::TransferPtr(device_->newLibrary(source, options.get(), &error));
        if (!library) throw metal_error("cannot compile kernels", error);
        const auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
        const auto dim = static_cast<uint32_t>(c_.head_dim());
        constants->setConstantValue(&dim, MTL::DataTypeUInt, NS::UInteger(0));
        const NS::Array* names = library->functionNames();
        for (NS::UInteger i = 0; i < names->count(); ++i) {
            const auto* name = static_cast<NS::String*>(names->object(i));
            const auto function =
                NS::TransferPtr(library->newFunction(name, constants.get(), &error));
            if (!function) throw metal_error(name->utf8String(), error);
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
            layers_.push_back({slice(l.input_norm), slice(l.post_attn_norm),
                               matrix(l.q_proj, &l.q_bias), matrix(l.k_proj, &l.k_bias),
                               matrix(l.v_proj, &l.v_bias), matrix(l.o_proj), matrix(l.gate_proj),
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

    Matrix matrix(const TensorView& t, const TensorView* bias = nullptr) const {
        if (t.shape[1] % quant::kBlock != 0)
            throw std::runtime_error("Metal: row length must be a multiple of 32");
        if (t.shape[0] % kTileRows != 0)
            throw std::runtime_error("Metal: row count must be a multiple of 32");
        const Slice s = slice(t);
        // Unused bindings point at the codes, since every buffer a kernel names must be bound.
        Matrix m{
            s,
            s,
            s,
            bias ? slice(*bias) : s,
            {static_cast<uint32_t>(t.shape[0]), static_cast<uint32_t>(t.shape[1]), bias != nullptr},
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
        // gemm reads whole tiles, so its inputs have room for one more.
        const int64_t rows = kBatch + kTilePositions;
        x_ = buffer(kBatch * H);
        normed_ = buffer(rows * H);
        out_ = buffer(kBatch * H);
        q_ = buffer(kBatch * Q);
        heads_ = buffer(rows * Q);
        k_ = buffer(kBatch * KV);
        v_ = buffer(kBatch * KV);
        gate_ = buffer(rows * F);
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

    // Sends what was encoded so far to the GPU and continues in a new command buffer, so that the
    // GPU is already working while the CPU encodes the rest. Command buffers run in order.
    void submit() {
        encoder_->endEncoding();
        commands_->commit();
        if (!first_) first_ = commands_;
        begin();
    }

    void finish() {
        encoder_->endEncoding();
        commands_->commit();
        commands_->waitUntilCompleted();
        if (!first_) first_ = commands_;
        for (const MTL::CommandBuffer* c : {first_, commands_})
            if (c->status() == MTL::CommandBufferStatusError)
                throw metal_error("command buffer failed", c->error());
        last_gpu_seconds = commands_->GPUEndTime() - first_->GPUStartTime();
        first_ = nullptr;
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
        profile[current_] += last_gpu_seconds;
        begin();
    }

    void linear(const Matrix& w, const Slice& x, const BufferPtr& y, int64_t T) {
        const bool many = T >= kGemmPositions;
        use((many ? "gemm_" : "gemv_") + std::string(dtype_name(w.dtype)));
        set(0, w.codes);
        set(1, w.scales);
        set(2, w.zeros);
        set(3, x);
        set(4, y);
        set(5, w.bias);
        set_params(6, w.shape);
        if (profiling)
            current_ += " " + std::to_string(w.shape.rows) + "x" + std::to_string(w.shape.cols);
        if (!many) {
            dispatch_groups(w.shape.rows / kRowsPerGroup, T, kSimdWidth);
            return;
        }
        set_params(7, static_cast<uint32_t>(T));
        encoder_->setThreadgroupMemoryLength(kTileRows * quant::kBlock * sizeof(float), 0);
        dispatch_groups(w.shape.rows / kTileRows, (T + kTilePositions - 1) / kTilePositions,
                        kSimdWidth);
    }
    void linear(const Matrix& w, const BufferPtr& x, const BufferPtr& y, int64_t T) {
        linear(w, Slice{x.get(), 0}, y, T);
    }

    // normed_ = norm(x_), after adding out_ to x_ if `update` is set.
    void norm(const Slice& weight, int64_t T, bool update) {
        use("add_and_norm");
        set(0, weight);
        set(1, x_);
        set(2, out_);
        set(3, normed_);
        set_params(4, NormParams{static_cast<uint32_t>(c_.hidden_size),
                                 static_cast<float>(c_.rms_norm_eps), update});
        dispatch_groups(T, 1, kSimdWidth);
        barrier();
    }

    // Both blocks read normed_ and leave their output in out_.
    void encode_attention(int64_t index, int64_t T) {
        const Layer& l = layers_[index];
        const AttentionParams p{static_cast<uint32_t>(c_.num_heads),
                                static_cast<uint32_t>(c_.num_kv_heads),
                                static_cast<uint32_t>(length_), static_cast<uint32_t>(capacity_)};
        const size_t cache_offset =
            index * c_.num_kv_heads * capacity_ * c_.head_dim() * sizeof(float);
        const Slice keys{keys_.get(), cache_offset}, values{values_.get(), cache_offset};

        linear(l.q, normed_, q_, T);
        linear(l.k, normed_, k_, T);
        linear(l.v, normed_, v_, T);
        barrier();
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
        set(4, rope_);
        set_params(5, p);
        // For one new token, about 4 cached positions per thread, up to eight SIMD groups. A prompt
        // has enough positions to fill the GPU with one SIMD group each.
        const int64_t groups = T >= 16 ? 1 : std::clamp<int64_t>((length_ + T) / 128, 1, 8);
        encoder_->setThreadgroupMemoryLength(groups * 16, 0);
        encoder_->setThreadgroupMemoryLength(groups * c_.head_dim() * sizeof(float), 1);
        dispatch_groups(c_.num_heads, T, groups * kSimdWidth);
        barrier();
        linear(l.o, heads_, out_, T);
        barrier();
    }

    void encode_mlp(int64_t index, int64_t T) {
        const Layer& l = layers_[index];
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
            norm(layers_[l].input_norm, T, l > 0);
            encode_attention(l, T);
            norm(layers_[l].post_attn_norm, T, true);
            encode_mlp(l, T);
            if (l == 0) submit();
        }
        if (wanted > 0) {
            norm(final_norm_, T, true);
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
    MTL::CommandBuffer* first_ = nullptr;  // the first of this pass, if there are several
    MTL::ComputeCommandEncoder* encoder_ = nullptr;
    MTL::ComputePipelineState* pipeline_ = nullptr;
    std::string current_;
};

}  // namespace

std::unique_ptr<Backend> make_metal_backend(std::shared_ptr<const ModelFile> file,
                                            const BackendOptions& options) {
    return std::make_unique<MetalBackend>(std::move(file), options.context);
}

double metal_read_bandwidth(std::shared_ptr<const ModelFile> file) {
    return MetalBackend(std::move(file), 1).read_bandwidth(int64_t{1} << 30);
}

std::map<std::string, double> profile_metal(std::shared_ptr<const ModelFile> file, int64_t context,
                                            int64_t tokens, int64_t repeats) {
    MetalBackend backend(std::move(file), context + tokens);
    if (context > 0) backend.forward(std::vector<int32_t>(context, 1000), 1);
    // First the pass as it normally runs, then kernel by kernel.
    std::map<std::string, double> whole;
    for (int64_t i = 0; i < repeats; ++i) {
        backend.truncate(context);
        const auto start = std::chrono::steady_clock::now();
        backend.forward(std::vector<int32_t>(tokens, 1000), 1);
        whole["(wall time)"] +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        whole["(GPU time)"] += backend.last_gpu_seconds;
    }
    backend.profile = whole;
    backend.profiling = true;
    for (int64_t i = 0; i < repeats; ++i) {
        backend.truncate(context);
        backend.forward(std::vector<int32_t>(tokens, 1000), 1);
    }
    for (auto& [kernel, seconds] : backend.profile) seconds /= static_cast<double>(repeats);
    return backend.profile;
}

}  // namespace tinyinfer
