#include <catch2/catch_test_macros.hpp>
#include <filesystem>

#include "runtime/forward.h"

using namespace tinyinfer;

namespace {
const std::string kModelDir = TINYINFER_ROOT "/models/Qwen2.5-0.5B-Instruct";
bool have_model() { return std::filesystem::exists(kModelDir + "/model.safetensors"); }
}  // namespace

// Exact, not approximate: the greedy replay in compare_reference.cpp relies on it.
TEST_CASE("forward: later tokens never change earlier positions") {
    if (!have_model()) SKIP("model not downloaded");
    const Model model(std::make_shared<const ModelFile>(kModelDir));
    KVCache a(model.config(), 2), b(model.config(), 4);
    const auto prefix = model.forward({9707, 11}, a);
    const auto full = model.forward({9707, 11, 1879, 0}, b);
    CHECK(std::equal(prefix.begin(), prefix.end(), full.begin()));
}

TEST_CASE("forward: prefill, chunked prefill and decode agree exactly") {
    if (!have_model()) SKIP("model not downloaded");
    const Model model(std::make_shared<const ModelFile>(kModelDir));
    const int64_t H = model.config().hidden_size;
    KVCache once(model.config(), 5), steps(model.config(), 8);
    const auto expected = model.forward({9707, 11, 1879, 0, 358}, once);

    std::vector<float> got = model.forward({9707, 11}, steps);
    for (const int32_t token : {1879, 0, 358}) {
        const auto h = model.forward({token}, steps);
        got.insert(got.end(), h.begin(), h.end());
    }
    CHECK(got == expected);
    CHECK(steps.length() == 5);

    // Rewinding and replacing the tail must leave no trace of the old tail.
    steps.set_length(2);
    model.forward({100, 200}, steps);
    steps.set_length(2);
    const auto redo = model.forward({1879, 0, 358}, steps);
    CHECK(std::equal(redo.begin(), redo.end(), expected.begin() + 2 * H));
}

TEST_CASE("forward: rejects bad input") {
    if (!have_model()) SKIP("model not downloaded");
    const Model model(std::make_shared<const ModelFile>(kModelDir));
    KVCache cache(model.config(), 2);
    CHECK_THROWS(model.forward({}, cache));
    CHECK_THROWS(model.forward({-1}, cache));
    CHECK_THROWS(model.forward({static_cast<int32_t>(model.config().vocab_size)}, cache));
    CHECK_THROWS(model.forward({1, 2, 3}, cache));  // over capacity
    CHECK(cache.length() == 0);
}
