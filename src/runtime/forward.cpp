#include "runtime/forward.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace tinyinfer {

Model::Model(const std::string& dir)
    : config_(load_config(dir + "/config.json")),
      file_(dir + "/model.safetensors"),
      weights_(bind_weights(config_, file_)),
      eps_(static_cast<float>(config_.rms_norm_eps)),
      rope_(config_.head_dim(), config_.rope_theta, config_.max_position_embeddings) {
    for (const auto& [name, tensor] : file_.tensors())
        if (tensor.dtype != DType::BF16)
            throw std::runtime_error("tensor \"" + name + "\" is " + dtype_name(tensor.dtype) +
                                     "; only BF16 weights are supported");
}

int64_t Model::positions(const std::vector<float>& x) const {
    const int64_t size = static_cast<int64_t>(x.size());
    if (size == 0 || size % config_.hidden_size != 0)
        throw std::invalid_argument("activation size is not a multiple of hidden_size");
    if (size / config_.hidden_size > config_.max_position_embeddings)
        throw std::invalid_argument("sequence longer than max_position_embeddings");
    return size / config_.hidden_size;
}

std::vector<float> Model::forward(const std::vector<int32_t>& tokens, KVCache& cache,
                                  const Observer& observe) const {
    const int64_t new_length = cache.length() + static_cast<int64_t>(tokens.size());
    if (new_length > cache.capacity()) throw std::length_error("KV cache is full");

    const auto report = [&](const char* name, const std::vector<float>& activation) {
        if (observe) observe(name, activation);
    };
    std::vector<float> x = embed(tokens);
    report("embed", x);

    const auto add_to_residual = [&](int64_t layer, const char* module,
                                     const std::vector<float>& out) {
        for (size_t i = 0; i < x.size(); ++i) x[i] += out[i];
        if (!observe) return;
        char name[48];
        std::snprintf(name, sizeof(name), "layer_%02d_%s_out", static_cast<int>(layer), module);
        observe(name, out);
        std::snprintf(name, sizeof(name), "layer_%02d_%s_resid", static_cast<int>(layer), module);
        observe(name, x);
    };
    for (int64_t l = 0; l < config_.num_layers; ++l) {
        add_to_residual(l, "attn", attention(l, x, cache));
        add_to_residual(l, "mlp", mlp(l, x));
    }

    cache.set_length(new_length);
    x = final_norm(x);
    report("final_norm", x);
    return x;
}

std::vector<float> Model::logits(const std::vector<float>& hidden) const {
    const int64_t T = positions(hidden);
    std::vector<float> out(T * config_.vocab_size);
    cpu::linear(weights_.lm_head, hidden.data(), T, out.data());
    return out;
}

std::vector<float> Model::embed(const std::vector<int32_t>& tokens) const {
    const int64_t T = static_cast<int64_t>(tokens.size()), H = config_.hidden_size;
    const auto* table = reinterpret_cast<const uint16_t*>(weights_.embed_tokens.data);
    std::vector<float> x(T * H);
    for (int64_t t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= config_.vocab_size)
            throw std::invalid_argument("token id out of range: " + std::to_string(tokens[t]));
        for (int64_t i = 0; i < H; ++i) x[t * H + i] = cpu::to_float(table[tokens[t] * H + i]);
    }
    return x;
}

std::vector<float> Model::normalize(const TensorView& weight, const std::vector<float>& x) const {
    const int64_t T = positions(x), H = config_.hidden_size;
    std::vector<float> out(T * H);
    for (int64_t t = 0; t < T; ++t) cpu::rms_norm(weight, eps_, &x[t * H], &out[t * H]);
    return out;
}

std::vector<float> Model::attention(int64_t layer, const std::vector<float>& x,
                                    KVCache& cache) const {
    const LayerWeights& w = weights_.layers.at(layer);
    const int64_t T = positions(x), H = config_.hidden_size, D = config_.head_dim();
    const int64_t Nq = config_.num_heads, Nkv = config_.num_kv_heads;
    const int64_t queries_per_kv = Nq / Nkv;
    const int64_t start = cache.length();  // position of x's first row
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    const std::vector<float> normed = normalize(w.input_norm, x);
    const auto project = [&](const TensorView& weight, const TensorView& bias) {
        std::vector<float> y(T * weight.shape[0]);
        cpu::linear(weight, normed.data(), T, y.data());
        cpu::add_bias(bias, T, y.data());
        return y;
    };
    std::vector<float> q = project(w.q_proj, w.q_bias);        // [T, Nq, D]
    const std::vector<float> k = project(w.k_proj, w.k_bias);  // [T, Nkv, D]
    const std::vector<float> v = project(w.v_proj, w.v_bias);  // [T, Nkv, D]
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < Nq; ++h) rope_.apply(&q[(t * Nq + h) * D], start + t);
        for (int64_t h = 0; h < Nkv; ++h) {
            float* key = cache.key(layer, h, start + t);
            std::copy_n(&k[(t * Nkv + h) * D], D, key);
            rope_.apply(key, start + t);
            std::copy_n(&v[(t * Nkv + h) * D], D, cache.value(layer, h, start + t));
        }
    }

    std::vector<float> heads(T * Nq * D, 0.0f), probs(start + T);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t visible = start + t + 1;  // causal: this position and everything before it
        for (int64_t h = 0; h < Nq; ++h) {
            const int64_t kv = h / queries_per_kv;  // GQA: neighbouring query heads share a KV head
            const float* query = &q[(t * Nq + h) * D];
            const float* keys = cache.key(layer, kv, 0);
            const float* values = cache.value(layer, kv, 0);
            for (int64_t s = 0; s < visible; ++s)
                probs[s] = cpu::dot(query, keys + s * D, D) * scale;
            cpu::softmax(probs.data(), visible);

            float* head = &heads[(t * Nq + h) * D];
            for (int64_t s = 0; s < visible; ++s)
                for (int64_t i = 0; i < D; ++i) head[i] += probs[s] * values[s * D + i];
        }
    }
    std::vector<float> out(T * H);
    cpu::linear(w.o_proj, heads.data(), T, out.data());
    return out;
}

std::vector<float> Model::mlp(int64_t layer, const std::vector<float>& x) const {
    const LayerWeights& w = weights_.layers.at(layer);
    const int64_t T = positions(x), F = config_.intermediate_size;
    const std::vector<float> normed = normalize(w.post_attn_norm, x);

    std::vector<float> gate(T * F), up(T * F), out(x.size());
    cpu::linear(w.gate_proj, normed.data(), T, gate.data());
    cpu::linear(w.up_proj, normed.data(), T, up.data());
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = cpu::silu(gate[i]) * up[i];
    cpu::linear(w.down_proj, gate.data(), T, out.data());
    return out;
}

std::vector<float> Model::final_norm(const std::vector<float>& x) const {
    return normalize(weights_.final_norm, x);
}

}  // namespace tinyinfer
