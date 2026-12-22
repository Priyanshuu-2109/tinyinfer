#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <random>

#include "cpu/kernels.h"

using namespace tinyinfer;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

// Truncates to BF16. Exact for the small dyadic values used here.
uint16_t to_bf16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

struct Bf16Tensor {
    std::vector<uint16_t> data;
    std::vector<int64_t> shape;
    Bf16Tensor(std::vector<int64_t> s, const std::vector<float>& values) : shape(std::move(s)) {
        for (const float v : values) data.push_back(to_bf16(v));
    }
    TensorView view() const {
        return {DType::BF16, shape, reinterpret_cast<const std::byte*>(data.data()),
                data.size() * 2};
    }
};

}  // namespace

TEST_CASE("kernels: BF16 widening") {
    CHECK(cpu::to_float(uint16_t{0x3f80}) == 1.0f);
    CHECK(cpu::to_float(uint16_t{0xc000}) == -2.0f);
    CHECK(cpu::to_float(uint16_t{0x0000}) == 0.0f);
    CHECK(std::isinf(cpu::to_float(uint16_t{0x7f80})));
}

TEST_CASE("kernels: dot matches a double-precision sum at every length") {
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    for (int64_t n = 0; n <= 67; ++n) {  // covers empty, tail-only, exact and mixed lane counts
        std::vector<float> a(n), b(n);
        std::vector<uint16_t> a16(n);
        double expected = 0, expected16 = 0;
        for (int64_t i = 0; i < n; ++i) {
            a[i] = normal(rng);
            b[i] = normal(rng);
            a16[i] = to_bf16(a[i]);
            expected += static_cast<double>(a[i]) * b[i];
            expected16 += static_cast<double>(cpu::to_float(a16[i])) * b[i];
        }
        CHECK_THAT(cpu::dot(a.data(), b.data(), n), WithinAbs(expected, 1e-5));
        CHECK_THAT(cpu::dot(a16.data(), b.data(), n), WithinAbs(expected16, 1e-5));
    }
}

TEST_CASE("kernels: rms_norm") {
    const Bf16Tensor w({2}, {1, 2});
    float x[2] = {3, 4};  // mean square 12.5
    cpu::rms_norm(w.view(), 0.0f, x, x);
    CHECK_THAT(x[0], WithinRel(3 / std::sqrt(12.5f), 1e-6f));
    CHECK_THAT(x[1], WithinRel(8 / std::sqrt(12.5f), 1e-6f));

    float zero[2] = {0, 0};  // eps must prevent 0/0
    cpu::rms_norm(w.view(), 1e-6f, zero, zero);
    CHECK(zero[0] == 0.0f);
}
