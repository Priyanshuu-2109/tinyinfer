#pragma once

#include <functional>
#include <string>
#include <vector>

#include "cpu/kernels.h"
#include "model/config.h"
#include "model/safetensors.h"
#include "model/weights.h"

namespace tinyinfer {

// Receives intermediate activations by name; the names match tools/reference/dump.py.
using Observer = std::function<void(const std::string& name, const std::vector<float>& activation)>;

// Uncached reference forward pass. Activations are [T, hidden], row-major: one row per position.
class Model {
  public:
    // Loads config.json and model.safetensors from a directory.
    explicit Model(const std::string& dir);

    const ModelConfig& config() const { return config_; }

    // The whole stack: token ids -> hidden states after the final norm. Activations are reported
    // only if an observer is given: the module outputs and the residual stream after each addition.
    std::vector<float> forward(const std::vector<int32_t>& tokens,
                               const Observer& observe = {}) const;

    // Hidden states -> logits, [T, vocab]. Separate from forward() because generation needs only
    // the last position's logits, and the output head is over a quarter of the weights.
    std::vector<float> logits(const std::vector<float>& hidden) const;

    // The stages of the forward pass, public so that each can be tested alone.
    std::vector<float> embed(const std::vector<int32_t>& tokens) const;
    // Input norm + attention, without the residual add. x is the residual stream from position 0.
    std::vector<float> attention(int64_t layer, const std::vector<float>& x) const;
    // Post-attention norm + SwiGLU MLP, without the residual add.
    std::vector<float> mlp(int64_t layer, const std::vector<float>& x) const;
    std::vector<float> final_norm(const std::vector<float>& x) const;

  private:
    std::vector<float> normalize(const TensorView& weight, const std::vector<float>& x) const;
    // Number of positions in an activation; throws if its size is not a multiple of hidden.
    int64_t positions(const std::vector<float>& x) const;

    ModelConfig config_;
    SafeTensors file_;
    ModelWeights weights_;
    float eps_;
    cpu::Rope rope_;
};

}  // namespace tinyinfer
