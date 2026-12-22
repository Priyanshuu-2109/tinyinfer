#include "cpu/kernels.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tinyinfer::cpu {
namespace {

float to_float(float f) { return f; }
using cpu::to_float;

const uint16_t* bf16_data(const TensorView& t) {
    if (t.dtype != DType::BF16)
        throw std::runtime_error(std::string("CPU kernels need BF16 weights, got ") +
                                 dtype_name(t.dtype));
    return reinterpret_cast<const uint16_t*>(t.data);
}

// Sums into 16 independent lanes. Float addition is not associative, so the compiler may not split
// a single running sum by itself; writing the lanes out makes the order explicit, which lets it use
// SIMD and also keeps rounding error lower than one long sum.
template <typename T>
float dot_lanes(const T* a, const float* b, int64_t n) {
    constexpr int64_t kLanes = 16;
    float lanes[kLanes] = {};
    int64_t i = 0;
    for (; i + kLanes <= n; i += kLanes)
        for (int64_t k = 0; k < kLanes; ++k) lanes[k] += to_float(a[i + k]) * b[i + k];

    float sum = 0.0f;
    for (; i < n; ++i) sum += to_float(a[i]) * b[i];
    for (const float lane : lanes) sum += lane;
    return sum;
}

}  // namespace

float dot(const float* a, const float* b, int64_t n) { return dot_lanes(a, b, n); }
float dot(const uint16_t* bf16, const float* b, int64_t n) { return dot_lanes(bf16, b, n); }

void rms_norm(const TensorView& w, float eps, const float* x, float* y) {
    const uint16_t* data = bf16_data(w);
    const int64_t n = w.numel();
    const float scale = 1.0f / std::sqrt(dot(x, x, n) / static_cast<float>(n) + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = to_float(data[i]) * (x[i] * scale);
}

void linear(const TensorView& w, const float* x, int64_t T, float* y) {
    const uint16_t* data = bf16_data(w);
    const int64_t out = w.shape.at(0), in = w.shape.at(1);
    // Rows outside, positions inside: each weight row is fetched from memory once and then reused
    // from cache for all T positions.
    for (int64_t i = 0; i < out; ++i)
        for (int64_t t = 0; t < T; ++t) y[t * out + i] = dot(data + i * in, x + t * in, in);
}

void add_bias(const TensorView& b, int64_t T, float* y) {
    const uint16_t* data = bf16_data(b);
    const int64_t n = b.numel();
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < n; ++i) y[t * n + i] += to_float(data[i]);
}

float silu(float z) { return z / (1.0f + std::exp(-z)); }

void softmax(float* x, int64_t n) {
    // Subtracting the maximum keeps exp() from overflowing and does not change the result.
    const float max = *std::max_element(x, x + n);
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) sum += x[i] = std::exp(x[i] - max);
    for (int64_t i = 0; i < n; ++i) x[i] /= sum;
}

Rope::Rope(int64_t head_dim, double theta, int64_t num_positions)
    : half_(head_dim / 2), cos_(num_positions * half_), sin_(num_positions * half_) {
    for (int64_t i = 0; i < half_; ++i) {
        // FP32 throughout, as in HuggingFace: more precision here would move us away from the
        // reference at large positions.
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(head_dim);
        const float inv_freq = 1.0f / std::pow(static_cast<float>(theta), exponent);
        for (int64_t pos = 0; pos < num_positions; ++pos) {
            const float angle = static_cast<float>(pos) * inv_freq;
            cos_[pos * half_ + i] = std::cos(angle);
            sin_[pos * half_ + i] = std::sin(angle);
        }
    }
}

void Rope::apply(float* head, int64_t pos) const {
    const float* c = &cos_[pos * half_];
    const float* s = &sin_[pos * half_];
    for (int64_t i = 0; i < half_; ++i) {
        const float a = head[i], b = head[i + half_];
        head[i] = a * c[i] - b * s[i];
        head[i + half_] = b * c[i] + a * s[i];
    }
}

}  // namespace tinyinfer::cpu
