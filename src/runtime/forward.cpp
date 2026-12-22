#include "runtime/forward.h"

#include <stdexcept>

#include "cpu/kernels.h"

namespace tinyinfer {

Model::Model(const std::string& dir)
    : config_(load_config(dir + "/config.json")),
      file_(dir + "/model.safetensors"),
      weights_(bind_weights(config_, file_)),
      eps_(static_cast<float>(config_.rms_norm_eps)) {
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

std::vector<float> Model::final_norm(const std::vector<float>& x) const {
    const int64_t T = positions(x), H = config_.hidden_size;
    std::vector<float> out(T * H);
    for (int64_t t = 0; t < T; ++t)
        cpu::rms_norm(weights_.final_norm, eps_, &x[t * H], &out[t * H]);
    return out;
}

}  // namespace tinyinfer
