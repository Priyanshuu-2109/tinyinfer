#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <filesystem>
#include <random>
#include <vector>

#include "cpu/fast.h"
#include "cpu/kernels.h"
#include "model/model_file.h"
#include "quant/quantize.h"
#include "temp_file.h"

using namespace tinyinfer;

namespace {

struct Matrix {
    std::vector<uint16_t> data;
    std::vector<int64_t> shape;
    Matrix(int64_t rows, int64_t cols, const std::vector<float>& values) : shape{rows, cols} {
        for (const float v : values) {
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            data.push_back(static_cast<uint16_t>(bits >> 16));
        }
    }
    TensorView view() const {
        return {DType::BF16, shape, reinterpret_cast<const std::byte*>(data.data()),
                data.size() * 2};
    }
};

struct Quantized {
    std::vector<std::byte> data;
    TensorView view;
    Quantized(const Matrix& m, DType t)
        : data(quant::layout(t, m.shape[0], m.shape[1]).nbytes),
          view{t, m.shape, data.data(), data.size()} {
        quant::quantize(m.view(), t, data.data());
    }
    std::vector<float> row(int64_t i) const {
        std::vector<float> out(view.shape[1]);
        quant::unpack_row(view, i, out.data());
        return out;
    }
};

std::vector<float> random_values(size_t n, float sigma) {
    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0, sigma);
    std::vector<float> v(n);
    for (float& x : v) x = normal(rng);
    return v;
}

constexpr DType kFormats[] = {DType::Q8, DType::Q4, DType::Q4A};

}  // namespace

TEST_CASE("quantize: layout sizes match the documented bytes per weight") {
    CHECK(quant::layout(DType::Q8, 10, 64).nbytes == 680);   // 640 * 1.0625
    CHECK(quant::layout(DType::Q4, 10, 64).nbytes == 360);   // 640 * 0.5625
    CHECK(quant::layout(DType::Q4A, 10, 64).nbytes == 380);  // 640 * 0.59375
    CHECK_THROWS(quant::layout(DType::Q4, 10, 63));
}

TEST_CASE("quantize: the error is at most half a step (one step at the clipped end of Q4)") {
    const Matrix m(8, 896, random_values(8 * 896, 0.02f));
    for (const DType t : kFormats) {
        const Quantized q(m, t);
        for (int64_t i = 0; i < 8; ++i) {
            const auto got = q.row(i);
            for (int64_t b = 0; b < 896; b += 32) {
                float low = 0, high = 0;
                for (int64_t j = b; j < b + 32; ++j) {
                    const float w = cpu::to_float(m.data[i * 896 + j]);
                    low = std::min(low, w);
                    high = std::max(high, w);
                }
                const float peak = std::max(-low, high);
                const float step = t == DType::Q8   ? peak / 127
                                   : t == DType::Q4 ? peak / 8
                                                    : (high - low) / 15;
                const float limit = (t == DType::Q8 ? 0.51f : 1.01f) * step;
                for (int64_t j = b; j < b + 32; ++j)
                    REQUIRE(std::fabs(got[j] - cpu::to_float(m.data[i * 896 + j])) <= limit);
            }
        }
    }
}

TEST_CASE("quantize: special blocks") {
    std::vector<float> v(96, 0.0f);         // block 0 is all zero
    std::fill_n(v.begin() + 32, 32, 0.5f);  // block 1 is constant and positive
    for (int j = 0; j < 32; ++j) v[64 + j] = j == 7 ? -1.0f : 0.125f;  // block 2 has an outlier
    const Matrix m(1, 96, v);
    for (const DType t : kFormats) {
        const auto got = Quantized(m, t).row(0);
        for (int j = 0; j < 32; ++j) CHECK(got[j] == 0.0f);
        for (int j = 32; j < 64; ++j) CHECK(std::fabs(got[j] - 0.5f) < 2e-3f);
        CHECK(std::fabs(got[71] + 1.0f) < 0.04f);
    }
}

TEST_CASE("quantize: fast kernels match the reference on every format") {
    std::mt19937 rng(9);
    std::normal_distribution<float> normal;
    cpu::ThreadPool pool(4);
    const int64_t rows = 40, cols = 896;
    const Matrix m(rows, cols, random_values(rows * cols, 0.02f));
    for (const DType t : kFormats) {
        const Quantized q(m, t);
        for (const int64_t T : {1, 6}) {
            std::vector<float> x(T * cols), expected(T * rows), got(T * rows);
            for (float& f : x) f = normal(rng);
            cpu::linear(q.view, x.data(), T, expected.data());
            cpu::linear_fast(pool, q.view, x.data(), T, got.data());
            for (size_t i = 0; i < got.size(); ++i)
                REQUIRE(std::fabs(got[i] - expected[i]) < 5e-6f);
        }
    }
}

TEST_CASE("precision map: parsing") {
    CHECK(quant::PrecisionMap::parse("q4").format_of("x") == DType::Q4);
    CHECK_THROWS(quant::PrecisionMap::parse("q5"));
    const TempFile f(R"({"default": "q4", "tensors": {"a": "q8"}})");
    const std::string path = f.path() + ".json";
    std::filesystem::copy_file(f.path(), path);
    const auto map = quant::PrecisionMap::parse(path);
    std::filesystem::remove(path);
    CHECK(map.format_of("a") == DType::Q8);
    CHECK(map.format_of("b") == DType::Q4);
}

TEST_CASE("tinf: saving and loading keeps every byte") {
    const std::string dir = TINYINFER_ROOT "/models/Qwen2.5-0.5B-Instruct";
    if (!std::filesystem::exists(dir + "/model.safetensors")) SKIP("model not downloaded");
    quant::PrecisionMap map;
    map.default_format = DType::Q4;
    map.tensors["model.layers.0.mlp.up_proj.weight"] = DType::Q8;
    map.tensors["model.layers.1.mlp.up_proj.weight"] = DType::Q4A;
    map.tensors["model.layers.2.mlp.up_proj.weight"] = DType::BF16;
    const ModelFile original(dir, map);
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("tinf_test_" + std::to_string(::getpid()) + ".tinf"))
                                 .string();
    original.save(path);
    {
        const ModelFile loaded(path);
        REQUIRE(loaded.tensors().size() == original.tensors().size());
        for (const auto& [name, a] : original.tensors()) {
            const TensorView& b = loaded.tensors().at(name);
            REQUIRE(a.dtype == b.dtype);
            REQUIRE(a.shape == b.shape);
            REQUIRE(a.nbytes == b.nbytes);
            REQUIRE(std::memcmp(a.data, b.data, a.nbytes) == 0);
        }
        CHECK(loaded.weight_bytes() == original.weight_bytes());
    }
    std::filesystem::resize_file(path, 1000000);
    CHECK_THROWS(ModelFile(path));
    std::filesystem::remove(path);

    quant::PrecisionMap unknown;
    unknown.tensors["no.such.tensor"] = DType::Q4;
    CHECK_THROWS(ModelFile(dir, unknown));
}
