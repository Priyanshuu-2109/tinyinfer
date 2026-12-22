#include "model/config.h"

#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace tinyinfer {
namespace {

using nlohmann::json;

void require(bool ok, const std::string& path, const std::string& message) {
    if (!ok) throw std::runtime_error(path + ": " + message);
}

template <typename T>
T get(const json& j, const std::string& path, const char* key) {
    require(j.contains(key), path, std::string("missing key \"") + key + "\"");
    try {
        return j.at(key).get<T>();
    } catch (const json::exception& e) {
        throw std::runtime_error(path + ": bad value for \"" + key + "\": " + e.what());
    }
}

}  // namespace

ModelConfig load_config(const std::string& path) {
    std::ifstream file(path);
    require(file.is_open(), path, "cannot open file");
    return parse_config({std::istreambuf_iterator<char>(file), {}}, path);
}

ModelConfig parse_config(const std::string& text, const std::string& path) {
    json j;
    try {
        j = json::parse(text);
    } catch (const json::exception& e) {
        throw std::runtime_error(path + ": invalid JSON: " + e.what());
    }
    require(j.is_object(), path, "expected a JSON object");

    ModelConfig c{};
    c.model_type = get<std::string>(j, path, "model_type");
    require(c.model_type == "qwen2", path, "unsupported model_type \"" + c.model_type + "\"");

    c.vocab_size = get<int64_t>(j, path, "vocab_size");
    c.hidden_size = get<int64_t>(j, path, "hidden_size");
    c.intermediate_size = get<int64_t>(j, path, "intermediate_size");
    c.num_layers = get<int64_t>(j, path, "num_hidden_layers");
    c.num_heads = get<int64_t>(j, path, "num_attention_heads");
    c.num_kv_heads = get<int64_t>(j, path, "num_key_value_heads");
    c.max_position_embeddings = get<int64_t>(j, path, "max_position_embeddings");
    c.rope_theta = get<double>(j, path, "rope_theta");
    c.rms_norm_eps = get<double>(j, path, "rms_norm_eps");
    c.tie_word_embeddings = get<bool>(j, path, "tie_word_embeddings");

    require(c.vocab_size > 0 && c.hidden_size > 0 && c.intermediate_size > 0 && c.num_layers > 0 &&
                c.num_heads > 0 && c.num_kv_heads > 0 && c.max_position_embeddings > 0,
            path, "all sizes must be positive");
    require(c.hidden_size % c.num_heads == 0, path, "hidden_size not divisible by num_heads");
    require(c.num_heads % c.num_kv_heads == 0, path, "num_heads not divisible by num_kv_heads");
    require(c.head_dim() % 2 == 0, path, "head_dim must be even for RoPE");

    // Features that would change the maths. Refuse them rather than ignore them.
    require(get<std::string>(j, path, "hidden_act") == "silu", path, "only hidden_act=silu");
    require(!j.value("use_sliding_window", false), path, "sliding-window attention unsupported");
    require(!j.contains("rope_scaling") || j["rope_scaling"].is_null(), path,
            "rope_scaling unsupported");
    return c;
}

}  // namespace tinyinfer
