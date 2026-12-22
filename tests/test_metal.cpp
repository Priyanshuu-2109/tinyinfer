// The GPU against the CPU, for every weight format. Skipped where there is no model (as in CI).
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>

#include "runtime/backend.h"
#include "temp_file.h"

using namespace tinyinfer;

namespace {

const std::string kModelDir = TINYINFER_ROOT "/models/Qwen2.5-0.5B-Instruct";
bool have_model() { return std::filesystem::exists(kModelDir + "/model.safetensors"); }

std::unique_ptr<Backend> open(const std::string& kind, const std::string& precision,
                              int64_t context) {
    BackendOptions o;
    o.kind = kind;
    o.precision = precision;
    o.context = context;
    return make_backend(kModelDir, o);
}

std::vector<int32_t> random_tokens(size_t n) {
    std::mt19937 rng(11);
    std::vector<int32_t> tokens(n);
    for (int32_t& t : tokens) t = static_cast<int32_t>(rng() % 100000);
    return tokens;
}

double relative_error(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double diff = 0, norm = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff += std::pow(static_cast<double>(a[i]) - b[i], 2);
        norm += std::pow(static_cast<double>(b[i]), 2);
    }
    return std::sqrt(diff / norm);
}

void compare_with_cpu(const std::string& precision) {
    if (!have_model()) SKIP("model not downloaded");
    const auto metal = open("metal", precision, 64), cpu = open("cpu", precision, 64);
    const auto prompt = random_tokens(37);  // not a multiple of any tile size
    CHECK(relative_error(metal->forward(prompt, 37), cpu->forward(prompt, 37)) < 1e-4);
    for (const int32_t token : {5, 77, 1234})
        CHECK(relative_error(metal->forward({token}, 1), cpu->forward({token}, 1)) < 1e-4);
    const auto more = random_tokens(3);  // a short batch after decoding
    CHECK(relative_error(metal->forward(more, 2), cpu->forward(more, 2)) < 1e-4);
}

}  // namespace

TEST_CASE("metal: matches the CPU in BF16") { compare_with_cpu("bf16"); }
TEST_CASE("metal: matches the CPU in Q8") { compare_with_cpu("q8"); }
TEST_CASE("metal: matches the CPU in Q4") { compare_with_cpu("q4"); }
TEST_CASE("metal: matches the CPU in Q4A") { compare_with_cpu("q4a"); }

TEST_CASE("metal: matches the CPU with mixed precision") {
    const TempFile f(R"({"default": "q4", "tensors": {
        "model.embed_tokens.weight": "q8", "model.layers.3.mlp.down_proj.weight": "bf16",
        "model.layers.7.self_attn.q_proj.weight": "q4a"}})");
    const std::string path = f.path() + ".json";
    std::filesystem::copy_file(f.path(), path);
    compare_with_cpu(path);
    std::filesystem::remove(path);
}

TEST_CASE("metal: prompts longer than one batch, and rewinding") {
    if (!have_model()) SKIP("model not downloaded");
    const auto tokens = random_tokens(700);
    const auto a = open("metal", "q4", 700), b = open("metal", "q4", 700);
    const auto whole = a->forward(tokens, 300);  // logits span the boundary between two batches
    b->forward({tokens.begin(), tokens.begin() + 450}, 1);
    b->truncate(400);
    CHECK(relative_error(b->forward({tokens.begin() + 400, tokens.end()}, 300), whole) < 1e-4);
    CHECK_THROWS(a->forward({1}, 1));  // full
}
