#include <catch2/catch_test_macros.hpp>
#include <filesystem>

#include "runtime/forward.h"

using namespace tinyinfer;

namespace {
const std::string kModelDir = TINYINFER_ROOT "/models/Qwen2.5-0.5B-Instruct";
}

// Exact, not approximate: the greedy replay in compare_reference.cpp relies on it.
TEST_CASE("forward: later tokens never change earlier positions") {
    if (!std::filesystem::exists(kModelDir + "/model.safetensors")) SKIP("model not downloaded");
    const Model model(kModelDir);
    const auto prefix = model.forward({9707, 11});
    const auto full = model.forward({9707, 11, 1879, 0});
    CHECK(std::equal(prefix.begin(), prefix.end(), full.begin()));
}

TEST_CASE("forward: rejects invalid tokens") {
    if (!std::filesystem::exists(kModelDir + "/model.safetensors")) SKIP("model not downloaded");
    const Model model(kModelDir);
    CHECK_THROWS(model.forward({}));
    CHECK_THROWS(model.forward({-1}));
    CHECK_THROWS(model.forward({static_cast<int32_t>(model.config().vocab_size)}));
}
