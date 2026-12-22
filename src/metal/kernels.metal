// Metal kernels. Matrices are row-major [rows, cols]; activations are FP32, [positions, width].
// Weight formats are described in quant/quantize.h.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kBlock = 32;

// ---------------------------------------------------------------- weight formats

// Where one matrix lives: codes, and for quantized formats the scales and zero points.
struct Weights {
    device const uchar* codes;
    device const half* scales;
    device const uchar* zeros;
};

// Each format provides dot(): the product of 32 consecutive weights of a row with 32 inputs.
struct BF16 {
    static constexpr constant uint kBytes = 64;  // per block of 32 weights
    static float dot(Weights w, ulong block, device const float4* x) {
        device const bfloat4* q = (device const bfloat4*)(w.codes + block * kBytes);
        float sum = 0;
        for (uint i = 0; i < 8; ++i) sum += metal::dot(float4(q[i]), x[i]);
        return sum;
    }
};

struct Q8 {
    static constexpr constant uint kBytes = 32;
    static float dot(Weights w, ulong block, device const float4* x) {
        device const char4* q = (device const char4*)(w.codes + block * kBytes);
        float sum = 0;
        for (uint i = 0; i < 8; ++i) sum += metal::dot(float4(q[i]), x[i]);
        return sum * float(w.scales[block]);
    }
};

inline float dot_q4(device const uchar4* q, float zero, device const float4* x) {
    float sum = 0;
    for (uint i = 0; i < 4; ++i) {
        const uchar4 packed = q[i];
        sum += dot(float4(packed & 15) - zero, x[i]) + dot(float4(packed >> 4) - zero, x[i + 4]);
    }
    return sum;
}

struct Q4 {
    static constexpr constant uint kBytes = 16;
    static float dot(Weights w, ulong block, device const float4* x) {
        return dot_q4((device const uchar4*)(w.codes + block * kBytes), 8, x) *
               float(w.scales[block]);
    }
};

struct Q4A {
    static constexpr constant uint kBytes = 16;
    static float dot(Weights w, ulong block, device const float4* x) {
        return dot_q4((device const uchar4*)(w.codes + block * kBytes), w.zeros[block], x) *
               float(w.scales[block]);
    }
};

// ---------------------------------------------------------------- matrix products

struct LinearParams {
    uint rows;
    uint cols;
};

// y = W x for one position per threadgroup row. The unit of work is a quadgroup: its four threads each
// take a quarter of one matrix row, as a contiguous run of blocks, and quad_sum() adds the parts up. A
// threadgroup is one SIMD group, so 8 quadgroups and 8 rows. Cutting rows into quarters rather than 32
// parts keeps every thread busy: this model's rows are 28 or 152 blocks long, multiples of 4 but not
// of 32.
constant constexpr uint kRowsPerGroup = 8;

template <typename Format>
kernel void gemv(device const uchar* codes [[buffer(0)]],
                 device const half* scales [[buffer(1)]],
                 device const uchar* zeros [[buffer(2)]],
                 device const float* x [[buffer(3)]],
                 device float* y [[buffer(4)]],
                 constant LinearParams& p [[buffer(5)]],
                 uint2 group [[threadgroup_position_in_grid]],
                 uint quad [[quadgroup_index_in_threadgroup]],
                 uint part [[thread_index_in_quadgroup]]) {
    const Weights w{codes, scales, zeros};
    const uint blocks = p.cols / kBlock;
    const uint begin = part * blocks / 4, end = (part + 1) * blocks / 4;
    const uint row = group.x * kRowsPerGroup + quad;
    const ulong first = ulong(row) * blocks;
    device const float4* input = (device const float4*)(x + group.y * p.cols);
    float sum = 0;
    for (uint b = begin; b < end; ++b) sum += Format::dot(w, first + b, input + b * 8);
    sum = quad_sum(sum);
    if (part == 0) y[group.y * p.rows + row] = sum;
}

#define INSTANTIATE(name, Format)                                                          \
    template [[host_name("gemv_" name)]] kernel void gemv<Format>(                         \
        device const uchar*, device const half*, device const uchar*, device const float*, \
        device float*, constant LinearParams&, uint2, uint, uint);
INSTANTIATE("BF16", BF16)
INSTANTIATE("Q8", Q8)
INSTANTIATE("Q4", Q4)
INSTANTIATE("Q4A", Q4A)

// ---------------------------------------------------------------- elementwise

// y[t][i] += b[i]
kernel void add_bias(device const bfloat* b [[buffer(0)]],
                     device float* y [[buffer(1)]],
                     constant uint& width [[buffer(2)]],
                     uint2 id [[thread_position_in_grid]]) {
    y[id.y * width + id.x] += float(b[id.x]);
}

// a += b
kernel void add(device float* a [[buffer(0)]],
                device const float* b [[buffer(1)]],
                uint id [[thread_position_in_grid]]) {
    a[id] += b[id];
}

// gate = silu(gate) * up
kernel void swiglu(device float* gate [[buffer(0)]],
                   device const float* up [[buffer(1)]],
                   uint id [[thread_position_in_grid]]) {
    const float z = gate[id];
    gate[id] = z / (1 + exp(-z)) * up[id];
}

struct NormParams {
    uint width;
    float eps;
};

// y = w * x / sqrt(mean(x^2) + eps). One SIMD group per position; width is a multiple of 4.
kernel void rms_norm(device const bfloat4* w [[buffer(0)]],
                     device const float4* x [[buffer(1)]],
                     device float4* y [[buffer(2)]],
                     constant NormParams& p [[buffer(3)]],
                     uint t [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint lanes [[threads_per_simdgroup]]) {
    const uint width4 = p.width / 4;
    x += t * width4;
    y += t * width4;
    float sum = 0;
    for (uint i = lane; i < width4; i += lanes) sum += dot(x[i], x[i]);
    const float scale = rsqrt(simd_sum(sum) / p.width + p.eps);
    for (uint i = lane; i < width4; i += lanes) y[i] = float4(w[i]) * (x[i] * scale);
}

// ---------------------------------------------------------------- attention

struct AttentionParams {
    uint heads;
    uint kv_heads;
    uint dim;
    uint start;     // tokens already in the cache
    uint capacity;  // positions per head in the cache
};

// Rotates pairs (i, i + dim/2) by the angle of position pos. The table holds cos and sin per pair.
inline void rotate_head(device const float* in, device float* out, device const float2* table,
                        uint pos, uint dim) {
    const uint half_dim = dim / 2;
    table += pos * half_dim;
    for (uint i = 0; i < half_dim; ++i) {
        const float a = in[i], b = in[i + half_dim];
        const float c = table[i].x, s = table[i].y;
        out[i] = a * c - b * s;
        out[i + half_dim] = b * c + a * s;
    }
}

// Applies RoPE to the queries in place. Thread (head, position).
kernel void rope_queries(device float* q [[buffer(0)]],
                         device const float2* table [[buffer(1)]],
                         constant AttentionParams& p [[buffer(2)]],
                         uint2 id [[thread_position_in_grid]]) {
    device float* head = q + (id.y * p.heads + id.x) * p.dim;
    rotate_head(head, head, table, p.start + id.y, p.dim);
}

// Writes rotated keys, and values, into the cache, [kv head][position][dim]. Thread (head, position).
kernel void store_kv(device const float* k [[buffer(0)]],
                     device const float* v [[buffer(1)]],
                     device float* key_cache [[buffer(2)]],
                     device float* value_cache [[buffer(3)]],
                     device const float2* table [[buffer(4)]],
                     constant AttentionParams& p [[buffer(5)]],
                     uint2 id [[thread_position_in_grid]]) {
    const uint from = (id.y * p.kv_heads + id.x) * p.dim;
    const uint to = (id.x * p.capacity + p.start + id.y) * p.dim;
    rotate_head(k + from, key_cache + to, table, p.start + id.y, p.dim);
    for (uint i = 0; i < p.dim; ++i) value_cache[to + i] = v[from + i];
}

// Attention of one query head at one position, in a single pass over the cache. The softmax is
// computed as a running sum: it keeps the largest score so far and rescales when a larger one appears,
// so no list of scores has to be stored, whatever the context length. (MLX's vector attention uses the
// same trick.)
//
// One threadgroup per (head, position). Its threads take the cached positions in turn, and their
// running sums are merged at the end, first within each SIMD group and then across them.
kernel void attention(device const float* q [[buffer(0)]],
                      device const float* key_cache [[buffer(1)]],
                      device const float* value_cache [[buffer(2)]],
                      device float* out [[buffer(3)]],
                      constant AttentionParams& p [[buffer(4)]],
                      threadgroup float* shared_total [[threadgroup(0)]],  // [simd groups, 2]
                      threadgroup float4* shared_sum [[threadgroup(1)]],   // [simd groups, dim4]
                      uint2 id [[threadgroup_position_in_grid]],
                      uint thread_id [[thread_index_in_threadgroup]],
                      uint2 group_size [[threads_per_threadgroup]],
                      uint simd_id [[simdgroup_index_in_threadgroup]],
                      uint simd_count [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kMaxDim4 = 32;  // head_dim <= 128, checked by the host
    const uint threads = group_size.x;
    const uint dim4 = p.dim / 4;
    const uint row = (id.y * p.heads + id.x) * p.dim;
    const uint cache_row = id.x / (p.heads / p.kv_heads) * p.capacity * p.dim;
    device const float4* query = (device const float4*)(q + row);
    device const float4* key = (device const float4*)(key_cache + cache_row) + thread_id * dim4;
    device const float4* value = (device const float4*)(value_cache + cache_row) + thread_id * dim4;
    const float scale = rsqrt(float(p.dim));
    const uint visible = p.start + id.y + 1;

    float4 sum[kMaxDim4];
    for (uint i = 0; i < dim4; ++i) sum[i] = 0;
    float largest = -MAXFLOAT, total = 0;
    for (uint s = thread_id; s < visible; s += threads) {
        float score = 0;
        for (uint i = 0; i < dim4; ++i) score += dot(query[i], key[i]);
        score *= scale;
        if (score > largest) {
            const float shrink = exp(largest - score);
            for (uint i = 0; i < dim4; ++i) sum[i] *= shrink;
            total *= shrink;
            largest = score;
        }
        const float weight = exp(score - largest);
        total += weight;
        for (uint i = 0; i < dim4; ++i) sum[i] += weight * value[i];
        key += threads * dim4;
        value += threads * dim4;
    }

    const float group_largest = simd_max(largest);
    const float rescale = exp(largest - group_largest);  // 0 for threads that saw no position
    total = simd_sum(total * rescale);
    for (uint i = 0; i < dim4; ++i) sum[i] = simd_sum(sum[i] * rescale);
    device float4* result = (device float4*)(out + row);
    if (simd_count == 1) {
        if (lane < dim4) result[lane] = sum[lane] / total;
        return;
    }

    if (lane == 0) {
        shared_total[2 * simd_id] = group_largest;
        shared_total[2 * simd_id + 1] = total;
    }
    if (lane < dim4) shared_sum[simd_id * dim4 + lane] = sum[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_id >= dim4) return;
    float overall = -MAXFLOAT;
    for (uint g = 0; g < simd_count; ++g) overall = max(overall, shared_total[2 * g]);
    float4 merged = 0;
    float merged_total = 0;
    for (uint g = 0; g < simd_count; ++g) {
        const float f = exp(shared_total[2 * g] - overall);
        merged += f * shared_sum[g * dim4 + thread_id];
        merged_total += f * shared_total[2 * g + 1];
    }
    result[thread_id] = merged / merged_total;
}
