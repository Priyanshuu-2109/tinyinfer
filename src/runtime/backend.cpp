#include "runtime/backend.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

#include "cpu/thread_pool.h"
#include "metal/metal_backend.h"
#include "model/model_file.h"
#include "runtime/forward.h"

namespace tinyinfer {
namespace {

class CpuBackend : public Backend {
  public:
    CpuBackend(std::shared_ptr<const ModelFile> file, const CpuOptions& cpu, int64_t context)
        : model_(std::move(file), cpu),
          cache_(model_.config(), std::min(context, model_.config().max_position_embeddings)) {}

    const ModelConfig& config() const override { return model_.config(); }
    int64_t length() const override { return cache_.length(); }
    int64_t capacity() const override { return cache_.capacity(); }
    void truncate(int64_t n) override {
        if (n < 0 || n > cache_.length()) throw std::invalid_argument("truncate: bad length");
        cache_.set_length(n);
    }
    std::vector<float> forward(const std::vector<int32_t>& tokens, int64_t num_logits) override {
        if (num_logits < 1 || num_logits > static_cast<int64_t>(tokens.size()))
            throw std::invalid_argument("forward: bad num_logits");
        const std::vector<float> hidden = model_.forward(tokens, cache_);
        return model_.logits({hidden.end() - num_logits * config().hidden_size, hidden.end()});
    }

  private:
    Model model_;
    KVCache cache_;
};

}  // namespace

std::vector<float> Backend::score(const std::vector<int32_t>& tokens,
                                  const std::vector<int32_t>& targets) {
    const int64_t V = config().vocab_size, n = static_cast<int64_t>(targets.size());
    const std::vector<float> logits = forward(tokens, n);
    std::vector<float> nll(n);
    static cpu::ThreadPool pool(cpu::default_threads());
    pool.parallel_for(n, 1, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const float* row = &logits[i * V];
            const float max = *std::max_element(row, row + V);
            double sum = 0;  // log-softmax, with the maximum taken out for stability
            for (int64_t v = 0; v < V; ++v) sum += std::exp(row[v] - max);
            nll[i] = static_cast<float>(max + std::log(sum) - row[targets[i]]);
        }
    });
    return nll;
}

std::unique_ptr<Backend> make_backend(const std::string& model, const BackendOptions& o) {
    std::optional<quant::PrecisionMap> precision;
    if (!o.precision.empty()) precision = quant::PrecisionMap::parse(o.precision);
    const auto file = std::make_shared<const ModelFile>(model, precision);
    if (o.kind == "cpu" || o.kind == "reference")
        return std::make_unique<CpuBackend>(file, CpuOptions{o.kind == "reference", o.threads},
                                            o.context);
    if (o.kind == "metal") return make_metal_backend(file, o);
    throw std::invalid_argument("unknown backend \"" + o.kind + "\"");
}

}  // namespace tinyinfer
