#include "cpu/fast.h"

#include <arm_neon.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "cpu/kernels.h"
#include "quant/quantize.h"

namespace tinyinfer::cpu {
namespace {

// BF16 -> FP32: put the 16 bits in the top half of each lane.
inline float32x4_t widen_low(uint16x8_t v) {
    return vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16));
}
inline float32x4_t widen_high(uint16x8_t v) {
    return vreinterpretq_f32_u32(vshll_high_n_u16(v, 16));
}

float dot_bf16(const uint16_t* a, const float* x, int64_t n) {
    // An FMA takes several cycles but four can start per cycle. With a single accumulator each
    // would wait for the one before; eight independent ones keep the units busy.
    float32x4_t sum[8];
    for (float32x4_t& s : sum) s = vdupq_n_f32(0);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        for (int k = 0; k < 4; ++k) {
            const uint16x8_t v = vld1q_u16(a + i + 8 * k);
            sum[2 * k] = vfmaq_f32(sum[2 * k], widen_low(v), vld1q_f32(x + i + 8 * k));
            sum[2 * k + 1] = vfmaq_f32(sum[2 * k + 1], widen_high(v), vld1q_f32(x + i + 8 * k + 4));
        }
    }
    float32x4_t total = vdupq_n_f32(0);
    for (const float32x4_t& s : sum) total = vaddq_f32(total, s);
    float result = vaddvq_f32(total);
    for (; i < n; ++i) result += to_float(a[i]) * x[i];
    return result;
}

// Adds q[0..15] * x[0..15] to four accumulators, widening int8 -> int16 -> int32 -> FP32.
inline void add_products(float32x4_t sum[4], int8x16_t q, const float* x) {
    const int16x8_t low = vmovl_s8(vget_low_s8(q)), high = vmovl_high_s8(q);
    sum[0] = vfmaq_f32(sum[0], vcvtq_f32_s32(vmovl_s16(vget_low_s16(low))), vld1q_f32(x));
    sum[1] = vfmaq_f32(sum[1], vcvtq_f32_s32(vmovl_high_s16(low)), vld1q_f32(x + 4));
    sum[2] = vfmaq_f32(sum[2], vcvtq_f32_s32(vmovl_s16(vget_low_s16(high))), vld1q_f32(x + 8));
    sum[3] = vfmaq_f32(sum[3], vcvtq_f32_s32(vmovl_high_s16(high)), vld1q_f32(x + 12));
}

// The integer codes are multiplied with x directly, and the scale is applied once per block.
template <typename LoadBlock>
float dot_blocks(const __fp16* scales, const float* x, int64_t blocks, const LoadBlock& load) {
    float32x4_t total = vdupq_n_f32(0);
    for (int64_t b = 0; b < blocks; ++b, x += quant::kBlock) {
        float32x4_t sum[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
        int8x16_t first, second;
        load(b, first, second);
        add_products(sum, first, x);
        add_products(sum, second, x + 16);
        const float32x4_t block = vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3]));
        total = vfmaq_n_f32(total, block, scales[b]);
    }
    return vaddvq_f32(total);
}

float dot_q8(const int8_t* q, const __fp16* scales, const float* x, int64_t blocks) {
    return dot_blocks(scales, x, blocks, [q](int64_t b, int8x16_t& first, int8x16_t& second) {
        first = vld1q_s8(q + 32 * b);
        second = vld1q_s8(q + 32 * b + 16);
    });
}

// zeros is null for the symmetric format, whose zero point is always 8.
float dot_q4(const uint8_t* q, const __fp16* scales, const uint8_t* zeros, const float* x,
             int64_t blocks) {
    return dot_blocks(scales, x, blocks, [=](int64_t b, int8x16_t& first, int8x16_t& second) {
        const uint8x16_t packed = vld1q_u8(q + 16 * b);
        const int8x16_t zero = vdupq_n_s8(zeros ? static_cast<int8_t>(zeros[b]) : 8);
        first = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), zero);
        second = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), zero);
    });
}

}  // namespace

float dot_neon(const float* a, const float* b, int64_t n) {
    float32x4_t sum[8];
    for (float32x4_t& s : sum) s = vdupq_n_f32(0);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32)
        for (int k = 0; k < 8; ++k)
            sum[k] = vfmaq_f32(sum[k], vld1q_f32(a + i + 4 * k), vld1q_f32(b + i + 4 * k));
    float32x4_t total = vdupq_n_f32(0);
    for (const float32x4_t& s : sum) total = vaddq_f32(total, s);
    float result = vaddvq_f32(total);
    for (; i < n; ++i) result += a[i] * b[i];
    return result;
}

float row_dot(const TensorView& w, int64_t i, const float* x) {
    const int64_t cols = w.shape.at(1);
    if (w.dtype == DType::BF16)
        return dot_bf16(reinterpret_cast<const uint16_t*>(w.data) + i * cols, x, cols);

    const quant::Layout l = quant::layout(w.dtype, w.shape[0], cols);
    const std::byte* codes = w.data + i * l.code_bytes_per_row;
    const auto* scales = reinterpret_cast<const __fp16*>(w.data + l.scales_offset);
    const auto* zeros = reinterpret_cast<const uint8_t*>(w.data + l.zeros_offset);
    const int64_t first = i * l.blocks_per_row;
    if (w.dtype == DType::Q8)
        return dot_q8(reinterpret_cast<const int8_t*>(codes), scales + first, x, l.blocks_per_row);
    return dot_q4(reinterpret_cast<const uint8_t*>(codes), scales + first,
                  w.dtype == DType::Q4A ? zeros + first : nullptr, x, l.blocks_per_row);
}

void linear_fast(ThreadPool& pool, const TensorView& w, const float* x, int64_t T, float* y) {
    const int64_t rows = w.shape.at(0), cols = w.shape.at(1);
    // Small enough to balance performance and efficiency cores, large enough to keep the hardware
    // prefetcher streaming.
    const int64_t chunk = std::clamp<int64_t>(rows / (8 * pool.size()), 16, 1024);
    pool.parallel_for(rows, chunk, [&](int64_t begin, int64_t end) {
        if (T < 4) {
            for (int64_t i = begin; i < end; ++i)
                for (int64_t t = 0; t < T; ++t) y[t * rows + i] = row_dot(w, i, x + t * cols);
            return;
        }
        // With many positions it pays to unpack each row once and reuse it.
        std::vector<float> row(cols);
        for (int64_t i = begin; i < end; ++i) {
            quant::unpack_row(w, i, row.data());
            for (int64_t t = 0; t < T; ++t)
                y[t * rows + i] = dot_neon(row.data(), x + t * cols, cols);
        }
    });
}

}  // namespace tinyinfer::cpu
