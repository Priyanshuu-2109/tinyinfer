#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <nlohmann/json.hpp>

#include "model/config.h"
#include "temp_file.h"

using Catch::Matchers::ContainsSubstring;
using nlohmann::json;
using tinyinfer::load_config;

namespace {

// Deliberately not Qwen2.5-0.5B's values, so a hard-coded hyperparameter would fail here.
json small_config() {
    return {{"model_type", "qwen2"},      {"hidden_act", "silu"},
            {"vocab_size", 100},          {"hidden_size", 48},
            {"intermediate_size", 96},    {"num_hidden_layers", 3},
            {"num_attention_heads", 6},   {"num_key_value_heads", 2},
            {"rope_theta", 5000.0},       {"max_position_embeddings", 256},
            {"rms_norm_eps", 1e-5},       {"tie_word_embeddings", false},
            {"use_sliding_window", false}};
}

}  // namespace

TEST_CASE("config: reads every field") {
    const TempFile f(small_config().dump());
    const auto c = load_config(f.path());
    CHECK(c.vocab_size == 100);
    CHECK(c.hidden_size == 48);
    CHECK(c.intermediate_size == 96);
    CHECK(c.num_layers == 3);
    CHECK(c.num_heads == 6);
    CHECK(c.num_kv_heads == 2);
    CHECK(c.head_dim() == 8);
    CHECK(c.rope_theta == 5000.0);
    CHECK(c.max_position_embeddings == 256);
    CHECK(c.rms_norm_eps == 1e-5);
    CHECK_FALSE(c.tie_word_embeddings);
}

TEST_CASE("config: rejects bad input with a useful message") {
    json j = small_config();
    std::string expected;
    SECTION("missing key") {
        j.erase("rope_theta");
        expected = "rope_theta";
    }
    SECTION("wrong type") {
        j["num_hidden_layers"] = "three";
        expected = "num_hidden_layers";
    }
    SECTION("other architecture") {
        j["model_type"] = "llama";
        expected = "unsupported model_type";
    }
    SECTION("heads do not divide hidden size") {
        j["num_attention_heads"] = 7;
        expected = "not divisible";
    }
    SECTION("zero heads") {
        j["num_attention_heads"] = 0;
        expected = "positive";
    }
    SECTION("sliding window") {
        j["use_sliding_window"] = true;
        expected = "sliding-window";
    }
    SECTION("rope scaling") {
        j["rope_scaling"] = {{"type", "linear"}, {"factor", 2.0}};
        expected = "rope_scaling";
    }
    const TempFile f(j.dump());
    CHECK_THROWS_WITH(load_config(f.path()), ContainsSubstring(expected));
}

TEST_CASE("config: missing file") {
    CHECK_THROWS_WITH(load_config("/nonexistent/config.json"), ContainsSubstring("cannot open"));
}
