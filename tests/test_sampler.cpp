#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <map>

#include "sampling/sampler.h"

using namespace tinyinfer;
using Catch::Matchers::WithinAbs;

namespace {

std::map<int32_t, double> frequencies(const SamplingOptions& o, const std::vector<float>& logits) {
    Sampler sampler(o);
    constexpr int kDraws = 100000;
    std::map<int32_t, double> f;
    for (int i = 0; i < kDraws; ++i) f[sampler.sample(logits)] += 1.0 / kDraws;
    return f;
}

const std::vector<float> kLogits = {std::log(0.1f), std::log(0.5f), std::log(0.15f),
                                    std::log(0.25f)};

}  // namespace

TEST_CASE("sampler: temperature 0 is argmax") { CHECK(Sampler({}).sample(kLogits) == 1); }

TEST_CASE("sampler: temperature 1 draws from the softmax") {
    auto f = frequencies({1.0f, 0, 1.0f, 7}, kLogits);
    CHECK_THAT(f[0], WithinAbs(0.10, 0.01));
    CHECK_THAT(f[1], WithinAbs(0.50, 0.01));
    CHECK_THAT(f[2], WithinAbs(0.15, 0.01));
    CHECK_THAT(f[3], WithinAbs(0.25, 0.01));
}

TEST_CASE("sampler: temperature sharpens") {
    auto f = frequencies({0.5f, 0, 1.0f, 7}, kLogits);  // probabilities squared, renormalised
    CHECK_THAT(f[1], WithinAbs(0.25 / 0.345, 0.01));
}

TEST_CASE("sampler: top-k and top-p cut the tail and renormalise") {
    auto k = frequencies({1.0f, 2, 1.0f, 7}, kLogits);
    CHECK(k.size() == 2);
    CHECK_THAT(k[1], WithinAbs(0.5 / 0.75, 0.01));
    auto p = frequencies({1.0f, 0, 0.8f, 7}, kLogits);  // 0.5 + 0.25 < 0.8, so a third is kept
    CHECK(p.size() == 3);
    CHECK(p.count(0) == 0);
    CHECK(frequencies({1.0f, 0, 0.01f, 7}, kLogits).size() == 1);  // always keeps one
}

TEST_CASE("sampler: the seed fixes the sequence") {
    const auto draw = [](uint64_t seed) {
        Sampler s({1.0f, 0, 1.0f, seed});
        std::vector<int32_t> out;
        for (int i = 0; i < 50; ++i) out.push_back(s.sample(kLogits));
        return out;
    };
    CHECK(draw(1) == draw(1));
    CHECK(draw(1) != draw(2));
}

TEST_CASE("sampler: rejects bad options") {
    CHECK_THROWS(Sampler({-1.0f, 0, 1.0f, 0}));
    CHECK_THROWS(Sampler({1.0f, -1, 1.0f, 0}));
    CHECK_THROWS(Sampler({1.0f, 0, 0.0f, 0}));
    CHECK_THROWS(Sampler({NAN, 0, 1.0f, 0}));
}
