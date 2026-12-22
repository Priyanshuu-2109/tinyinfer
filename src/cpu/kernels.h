#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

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

// Y = X W^T for T positions: x is [T, in], y is [T, out], W is [out, in] BF16. No overlap allowed.
void linear(const TensorView& w, const float* x, int64_t T, float* y);
// Adds b, [n] BF16, to each of T rows of y.
void add_bias(const TensorView& b, int64_t T, float* y);

float silu(float z);
void softmax(float* x, int64_t n);

// Rotary position embedding: rotates pairs (i, i + D/2) of a D-dimensional head vector by the angle
// pos * theta^(-2i/D).
class Rope {
  public:
    Rope(int64_t head_dim, double theta, int64_t num_positions);
    void apply(float* head, int64_t pos) const;

  private:
    int64_t half_;
    std::vector<float> cos_, sin_;  // [num_positions, half]
};

}  // namespace tinyinfer::cpu
