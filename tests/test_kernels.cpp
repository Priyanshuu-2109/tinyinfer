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

TEST_CASE("kernels: linear is row-major over positions, and bias adds to every position") {
    const Bf16Tensor w({2, 3}, {1, 2, 3, 4, 5, 6});
    const Bf16Tensor b({2}, {0.5f, -1});
    const float x[6] = {1, 0, -1, 0, 1, 0};  // two positions
    float y[4];
    cpu::linear(w.view(), x, 2, y);
    CHECK(std::vector<float>(y, y + 4) == std::vector<float>{-2, -2, 2, 5});
    cpu::add_bias(b.view(), 2, y);
    CHECK(std::vector<float>(y, y + 4) == std::vector<float>{-1.5f, -3, 2.5f, 4});
}

TEST_CASE("kernels: silu") {
    CHECK(cpu::silu(0.0f) == 0.0f);
    CHECK_THAT(cpu::silu(1.0f), WithinRel(0.7310586f, 1e-6f));
    CHECK_THAT(cpu::silu(-200.0f), WithinAbs(0.0, 1e-30));  // exp(200) overflows FP32
    CHECK(cpu::silu(200.0f) == 200.0f);
}

TEST_CASE("kernels: softmax") {
    float x[3] = {1000.0f, 1000.0f + std::log(2.0f), -1000.0f};  // naive exp() would overflow
    cpu::softmax(x, 3);
    CHECK_THAT(x[0], WithinAbs(1.0 / 3, 1e-4));
    CHECK_THAT(x[1], WithinAbs(2.0 / 3, 1e-4));
    CHECK(x[2] == 0.0f);
}

TEST_CASE("kernels: rope pairs (i, i + D/2) and rotates by pos * theta^(-2i/D)") {
    const cpu::Rope rope(4, 100.0, 8);  // frequencies: 1 and 100^(-1/2) = 0.1
    float at_zero[4] = {1, 2, 3, 4};
    rope.apply(at_zero, 0);
    CHECK(at_zero[0] == 1.0f);
    CHECK(at_zero[3] == 4.0f);

    float v[4] = {1, 1, 0, 0};
    rope.apply(v, 5);
    CHECK_THAT(v[0], WithinAbs(std::cos(5.0), 1e-6));
    CHECK_THAT(v[2], WithinAbs(std::sin(5.0), 1e-6));
    CHECK_THAT(v[1], WithinAbs(std::cos(0.5), 1e-6));
    CHECK_THAT(v[3], WithinAbs(std::sin(0.5), 1e-6));
}
