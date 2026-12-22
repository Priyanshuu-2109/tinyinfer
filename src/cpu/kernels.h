#pragma once

#include <cstdint>
#include <cstring>

#include "model/safetensors.h"

// Reference CPU kernels: plain C++, single-threaded, one vector at a time. Every faster backend is
// tested against these, so clarity matters more than speed here.
namespace tinyinfer::cpu {

// BF16 is the top half of an FP32, so widening is an exact shift.
inline float to_float(uint16_t bf16) {
    const uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float dot(const float* a, const float* b, int64_t n);
float dot(const uint16_t* bf16, const float* b, int64_t n);

// y = w * x / sqrt(mean(x^2) + eps). x and y may be the same.
void rms_norm(const TensorView& w, float eps, const float* x, float* y);

}  // namespace tinyinfer::cpu
