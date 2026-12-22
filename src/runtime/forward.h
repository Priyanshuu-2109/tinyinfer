#pragma once

#include <string>
#include <vector>

#include "model/config.h"
#include "model/safetensors.h"
#include "model/weights.h"

namespace tinyinfer {

// Uncached reference forward pass. Activations are [T, hidden], row-major: one row per position.
class Model {
  public:
    // Loads config.json and model.safetensors from a directory.
    explicit Model(const std::string& dir);

    const ModelConfig& config() const { return config_; }

    // The stages of the forward pass, public so that each can be tested alone.
    std::vector<float> embed(const std::vector<int32_t>& tokens) const;
    std::vector<float> final_norm(const std::vector<float>& x) const;

  private:
    // Number of positions in an activation; throws if its size is not a multiple of hidden.
    int64_t positions(const std::vector<float>& x) const;

    ModelConfig config_;
    SafeTensors file_;
    ModelWeights weights_;
    float eps_;
};

}  // namespace tinyinfer
