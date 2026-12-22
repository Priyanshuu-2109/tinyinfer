#include "cpu/kernels.h"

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

}  // namespace tinyinfer::cpu
