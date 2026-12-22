#pragma once

#include <cstdint>
#include <string>

namespace tinyinfer {

// Hyperparameters read from the model's config.json. Nothing here has a default: a missing key is
// an error, because a silently wrong hyperparameter shows up much later as slightly wrong logits.
struct ModelConfig {
    std::string model_type;
    int64_t vocab_size;
    int64_t hidden_size;
    int64_t intermediate_size;
    int64_t num_layers;
    int64_t num_heads;
    int64_t num_kv_heads;
    int64_t max_position_embeddings;
    double rope_theta;
    double rms_norm_eps;
    bool tie_word_embeddings;

    int64_t head_dim() const { return hidden_size / num_heads; }
};

// Throws std::runtime_error if the file is unreadable, incomplete, inconsistent, or describes a
// model this engine does not implement.
ModelConfig load_config(const std::string& path);
// The same, from the JSON text itself. `source` names it in error messages.
ModelConfig parse_config(const std::string& text, const std::string& source);

}  // namespace tinyinfer
