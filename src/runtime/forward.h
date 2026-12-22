#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cpu/kernels.h"
#include "cpu/thread_pool.h"
#include "model/config.h"
#include "model/model_file.h"
#include "runtime/kv_cache.h"

namespace tinyinfer {

// Receives intermediate activations by name; the names match tools/reference/dump.py.
using Observer = std::function<void(const std::string& name, const std::vector<float>& activation)>;

struct CpuOptions {
    bool reference = false;  // plain single-threaded kernels.h instead of NEON and threads
    int threads = 0;         // 0 means cpu::default_threads()
};

// CPU forward pass. Activations are [T, hidden], row-major: one row per position.
class Model {
  public:
    explicit Model(std::shared_ptr<const ModelFile> file, const CpuOptions& options = {});

    const ModelConfig& config() const { return config_; }

    // The whole stack: token ids -> hidden states after the final norm. The tokens continue the
    // sequence already in the cache, and are added to it. Prefill passes the whole prompt, decode
    // one token. Activations are reported only if an observer is given: the module outputs and the
    // residual stream after each addition.
    std::vector<float> forward(const std::vector<int32_t>& tokens, KVCache& cache,
                               const Observer& observe = {}) const;

    // Hidden states -> logits, [T, vocab]. Separate from forward() because generation needs only
    // the last position's logits, and the output head is over a quarter of the weights.
    std::vector<float> logits(const std::vector<float>& hidden) const;

    // The stages of the forward pass, public so that each can be tested alone.
    std::vector<float> embed(const std::vector<int32_t>& tokens) const;
    // Input norm + attention, without the residual add. x is the residual stream of the positions
    // following cache.length(). Writes their keys and values, but leaves the length unchanged.
    std::vector<float> attention(int64_t layer, const std::vector<float>& x, KVCache& cache) const;
    // Post-attention norm + SwiGLU MLP, without the residual add.
    std::vector<float> mlp(int64_t layer, const std::vector<float>& x) const;
    std::vector<float> final_norm(const std::vector<float>& x) const;

  private:
    // Y = X W^T for all T rows of x, with whichever kernels were chosen.
    void linear(const TensorView& w, const float* x, int64_t T, float* y) const;
    std::vector<float> normalize(const TensorView& weight, const std::vector<float>& x) const;
    // Number of positions in an activation; throws if its size is not a multiple of hidden.
    int64_t positions(const std::vector<float>& x) const;

    std::shared_ptr<const ModelFile> file_;
    const ModelConfig& config_;
    const ModelWeights& weights_;
    float eps_;
    cpu::Rope rope_;
    bool reference_;
    std::unique_ptr<cpu::ThreadPool> pool_;
};

}  // namespace tinyinfer
