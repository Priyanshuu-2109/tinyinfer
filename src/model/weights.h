#pragma once

#include <string>
#include <vector>

#include "model/config.h"
#include "model/safetensors.h"

namespace tinyinfer {

// Weight matrices are stored [out_features, in_features], row-major: y[i] = dot(row i, x).
struct LayerWeights {
    TensorView input_norm;          // [hidden]
    TensorView q_proj, q_bias;      // [heads * head_dim, hidden]
    TensorView k_proj, k_bias;      // [kv_heads * head_dim, hidden]
    TensorView v_proj, v_bias;      // [kv_heads * head_dim, hidden]
    TensorView o_proj;              // [hidden, heads * head_dim]
    TensorView post_attn_norm;      // [hidden]
    TensorView gate_proj, up_proj;  // [intermediate, hidden]
    TensorView down_proj;           // [hidden, intermediate]
};

// Named views into a SafeTensors file, which must outlive this struct.
struct ModelWeights {
    TensorView embed_tokens;  // [vocab, hidden]
    std::vector<LayerWeights> layers;
    TensorView final_norm;  // [hidden]
    TensorView lm_head;     // [vocab, hidden]; same memory as embed_tokens when tied
};

// Checks every tensor's shape against the config, and that the file holds no tensor we do not use.
ModelWeights bind_weights(const ModelConfig& config, const SafeTensors& file);

// Parameters stored in the file. A tied output head is therefore counted once.
int64_t count_parameters(const SafeTensors& file);

}  // namespace tinyinfer
