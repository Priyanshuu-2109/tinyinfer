#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>
#include <vector>

#include "cpu/fast.h"
#include "cpu/kernels.h"

using namespace tinyinfer;

TEST_CASE("thread pool: every index runs exactly once, over many short jobs") {
    for (const int threads : {1, 2, 5, 10}) {
        cpu::ThreadPool pool(threads);
        for (int64_t n = 0; n < 300; ++n) {
            std::vector<std::atomic<int>> hits(n);
            pool.parallel_for(n, 7, [&](int64_t begin, int64_t end) {
                for (int64_t i = begin; i < end; ++i) ++hits[i];
            });
            for (const auto& h : hits) REQUIRE(h == 1);
        }
    }
}

TEST_CASE("thread pool: wakes up after sleeping") {
    cpu::ThreadPool pool(4);
    for (int round = 0; round < 3; ++round) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::atomic<int64_t> sum{0};
        pool.parallel_for(100, 1, [&](int64_t begin, int64_t) { sum += begin; });
        CHECK(sum == 4950);
    }
}

TEST_CASE("linear_fast matches the reference kernel") {
    std::mt19937 rng(3);
    std::normal_distribution<float> normal;
    cpu::ThreadPool pool(4);
    for (const int64_t cols : {1, 31, 64, 100, 896}) {
        for (const int64_t T : {1, 3, 9}) {
            const int64_t rows = 37;
            std::vector<uint16_t> w(rows * cols);
            for (uint16_t& v : w) {
                const float f = normal(rng);
                uint32_t bits;
                std::memcpy(&bits, &f, 4);
                v = static_cast<uint16_t>(bits >> 16);
            }
            std::vector<float> x(T * cols), expected(T * rows), got(T * rows);
            for (float& v : x) v = normal(rng);
            const TensorView view{DType::BF16,
                                  {rows, cols},
                                  reinterpret_cast<const std::byte*>(w.data()),
                                  w.size() * 2};
            cpu::linear(view, x.data(), T, expected.data());
            cpu::linear_fast(pool, view, x.data(), T, got.data());
            const float tolerance = 1e-6f * static_cast<float>(cols);
            for (size_t i = 0; i < got.size(); ++i)
                REQUIRE(std::fabs(got[i] - expected[i]) <= tolerance);
        }
    }
}
