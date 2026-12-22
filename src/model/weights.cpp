#include "model/weights.h"

#include <set>
#include <stdexcept>

namespace tinyinfer {
namespace {

std::string shape_string(const std::vector<int64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
    return s + "]";
}

}  // namespace

ModelWeights bind_weights(const ModelConfig& c, const TensorMap& tensors) {
    std::set<std::string> used;
    const auto bind = [&](const std::string& name, const std::vector<int64_t>& expected) {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing tensor \"" + name + "\"");
        const TensorView& t = it->second;
        if (t.shape != expected)
            throw std::runtime_error("tensor \"" + name + "\" has shape " + shape_string(t.shape) +
                                     ", config.json implies " + shape_string(expected));
        used.insert(name);
        return t;
    };

    const int64_t q_dim = c.num_heads * c.head_dim();
    const int64_t kv_dim = c.num_kv_heads * c.head_dim();

    ModelWeights w;
    w.embed_tokens = bind("model.embed_tokens.weight", {c.vocab_size, c.hidden_size});
    for (int64_t i = 0; i < c.num_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        LayerWeights l;
        l.input_norm = bind(p + "input_layernorm.weight", {c.hidden_size});
        l.q_proj = bind(p + "self_attn.q_proj.weight", {q_dim, c.hidden_size});
        l.q_bias = bind(p + "self_attn.q_proj.bias", {q_dim});
        l.k_proj = bind(p + "self_attn.k_proj.weight", {kv_dim, c.hidden_size});
        l.k_bias = bind(p + "self_attn.k_proj.bias", {kv_dim});
        l.v_proj = bind(p + "self_attn.v_proj.weight", {kv_dim, c.hidden_size});
        l.v_bias = bind(p + "self_attn.v_proj.bias", {kv_dim});
        l.o_proj = bind(p + "self_attn.o_proj.weight", {c.hidden_size, q_dim});
        l.post_attn_norm = bind(p + "post_attention_layernorm.weight", {c.hidden_size});
        l.gate_proj = bind(p + "mlp.gate_proj.weight", {c.intermediate_size, c.hidden_size});
        l.up_proj = bind(p + "mlp.up_proj.weight", {c.intermediate_size, c.hidden_size});
        l.down_proj = bind(p + "mlp.down_proj.weight", {c.hidden_size, c.intermediate_size});
        w.layers.push_back(std::move(l));
    }
    w.final_norm = bind("model.norm.weight", {c.hidden_size});
    w.lm_head = c.tie_word_embeddings ? w.embed_tokens
                                      : bind("lm_head.weight", {c.vocab_size, c.hidden_size});

    // An unused tensor means the model has a component we would silently skip.
    for (const auto& [name, tensor] : tensors)
        if (!used.count(name)) throw std::runtime_error("unexpected tensor \"" + name + "\"");
    return w;
}

int64_t count_parameters(const TensorMap& tensors) {
    int64_t total = 0;
    for (const auto& [name, tensor] : tensors) total += tensor.numel();
    return total;
}

}  // namespace tinyinfer
