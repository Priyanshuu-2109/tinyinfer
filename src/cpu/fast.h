#pragma once

#include <cstdint>

#include "cpu/thread_pool.h"
#include "model/safetensors.h"

// NEON versions of the hot loops in kernels.h. Same results up to rounding, checked against them in
// tests/test_fast.cpp.
namespace tinyinfer::cpu {

float dot_neon(const float* a, const float* b, int64_t n);

// Dot product of row i of w with x, dequantizing on the fly.
float row_dot(const TensorView& w, int64_t i, const float* x);

// Same contract as linear(), split over output rows.
void linear_fast(ThreadPool& pool, const TensorView& w, const float* x, int64_t T, float* y);

}  // namespace tinyinfer::cpu
