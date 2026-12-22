// Checks against the real downloaded model and the HuggingFace reference dump. Skipped when those
// files are absent (for example in CI).
#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

#include "model/config.h"
#include "model/safetensors.h"
#include "model/weights.h"

using namespace tinyinfer;

namespace {
const std::string kModelDir = TINYINFER_ROOT "/models/Qwen2.5-0.5B-Instruct";
const std::string kManifest = TINYINFER_ROOT "/tools/reference/out/manifest.json";
}  // namespace

TEST_CASE("real model: weights match config and HuggingFace parameter count") {
    if (!std::filesystem::exists(kModelDir + "/model.safetensors")) SKIP("model not downloaded");
    const ModelConfig config = load_config(kModelDir + "/config.json");
    const SafeTensors file(kModelDir + "/model.safetensors");
    const ModelWeights w = bind_weights(config, file.tensors());
    CHECK(static_cast<int64_t>(w.layers.size()) == config.num_layers);
    if (config.tie_word_embeddings) CHECK(w.lm_head.data == w.embed_tokens.data);

    // A config that disagrees with the file must be caught, not silently misread.
    ModelConfig wrong = config;
    wrong.num_kv_heads = config.num_heads;
    CHECK_THROWS(bind_weights(wrong, file.tensors()));

    if (!std::filesystem::exists(kManifest)) SKIP("reference dump not generated");
    std::ifstream in(kManifest);
    const auto manifest = nlohmann::json::parse(in);
    CHECK(count_parameters(file.tensors()) == manifest.at("parameter_count").get<int64_t>());
}
