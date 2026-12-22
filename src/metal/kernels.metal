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

// Each format provides dot(), the product of 32 consecutive weights of a row with 32 inputs, and
// unpack(), which expands those weights to FP32.
struct BF16 {
    static float dot(Weights w, ulong block, device const float4* x) {
        device const bfloat4* q = (device const bfloat4*)w.codes + block * 8;
        float sum = 0;
        for (uint i = 0; i < 8; ++i) sum += metal::dot(float4(q[i]), x[i]);
        return sum;
    }
    static void unpack(Weights w, ulong block, threadgroup float4* out) {
        device const bfloat4* q = (device const bfloat4*)w.codes + block * 8;
        for (uint i = 0; i < 8; ++i) out[i] = float4(q[i]);
    }
};

struct Q8 {
    static float dot(Weights w, ulong block, device const float4* x) {
        device const char4* q = (device const char4*)w.codes + block * 8;
        float sum = 0;
        for (uint i = 0; i < 8; ++i) sum += metal::dot(float4(q[i]), x[i]);
        return sum * float(w.scales[block]);
    }
    static void unpack(Weights w, ulong block, threadgroup float4* out) {
        device const char4* q = (device const char4*)w.codes + block * 8;
        const float scale = w.scales[block];
        for (uint i = 0; i < 8; ++i) out[i] = scale * float4(q[i]);
    }
};

// A block of 4-bit codes, times x: weight j is in the low half of byte j, weight j + 16 in the high.
inline float dot_q4(uint4 packed, float zero, device const float4* x) {
    float sum = 0;
    for (uint i = 0; i < 4; ++i) {
        const uchar4 bytes = as_type<uchar4>(packed[i]);
        sum += dot(float4(bytes & 15) - zero, x[i]) + dot(float4(bytes >> 4) - zero, x[i + 4]);
    }
    return sum;
}

inline void unpack_q4(uint4 packed, float zero, float scale, threadgroup float4* out) {
    for (uint i = 0; i < 4; ++i) {
        const uchar4 bytes = as_type<uchar4>(packed[i]);
        out[i] = scale * (float4(bytes & 15) - zero);
        out[i + 4] = scale * (float4(bytes >> 4) - zero);
    }
}

struct Q4 {
    static float dot(Weights w, ulong block, device const float4* x) {
        return dot_q4(((device const uint4*)w.codes)[block], 8, x) * float(w.scales[block]);
    }
    static void unpack(Weights w, ulong block, threadgroup float4* out) {
        unpack_q4(((device const uint4*)w.codes)[block], 8, w.scales[block], out);
    }
};

struct Q4A {
    static float dot(Weights w, ulong block, device const float4* x) {
        return dot_q4(((device const uint4*)w.codes)[block], w.zeros[block], x) *
               float(w.scales[block]);
    }
    static void unpack(Weights w, ulong block, threadgroup float4* out) {
        unpack_q4(((device const uint4*)w.codes)[block], w.zeros[block], w.scales[block], out);
    }
};

// ---------------------------------------------------------------- matrix products

struct LinearParams {
    uint rows;
    uint cols;
    uint has_bias;
};

// y = W x + b for one position per threadgroup row. The unit of work is a quadgroup, which computes one
// matrix row: its four threads each take a quarter of the columns, as a contiguous run of blocks, and
// quad_sum() adds the parts up. A threadgroup is one SIMD group, so 8 quadgroups and 8 rows.
//
// Cutting rows into quarters rather than 32 parts keeps every thread busy: this model's rows are 28 or
// 152 blocks long, multiples of 4 but not of 32. Giving each thread several rows, to reuse the loaded
// inputs, was slower (docs/kernels.md).
constant constexpr uint kRowsPerGroup = 8;

template <typename Format>
kernel void gemv(device const uchar* codes [[buffer(0)]],
                 device const half* scales [[buffer(1)]],
                 device const uchar* zeros [[buffer(2)]],
                 device const float* x [[buffer(3)]],
                 device float* y [[buffer(4)]],
                 device const bfloat* bias [[buffer(5)]],
                 constant LinearParams& p [[buffer(6)]],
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
    if (p.has_bias) sum += float(bias[row]);
    if (part == 0) y[group.y * p.rows + row] = sum;
}

// Y = X W^T + b for many positions. Prefill is limited by arithmetic, not memory, so this uses the
// GPU's 8x8 matrix instructions. One threadgroup, a single SIMD group, computes a tile of 32 rows by
// kTilePositions positions. For each block of 32 columns, every thread unpacks one row's block into
// threadgroup memory, and the group then multiplies it with the matching piece of X.
constant constexpr uint kTileRows = 32;
constant constexpr uint kTilePositions = 16;

template <typename Format>
kernel void gemm(device const uchar* codes [[buffer(0)]],
                 device const half* scales [[buffer(1)]],
                 device const uchar* zeros [[buffer(2)]],
                 device const float* x [[buffer(3)]],
                 device float* y [[buffer(4)]],
                 device const bfloat* bias [[buffer(5)]],
                 constant LinearParams& p [[buffer(6)]],
                 constant uint& positions [[buffer(7)]],
                 threadgroup float* tile [[threadgroup(0)]],  // [32, 32]
                 uint2 group [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kPieces = kTilePositions / 8;
    const Weights w{codes, scales, zeros};
    const uint blocks = p.cols / kBlock;
    const uint row = group.x * kTileRows, position = group.y * kTilePositions;
    x += position * p.cols;

    simdgroup_float8x8 sum[kPieces][4];
    for (uint i = 0; i < kPieces; ++i)
        for (uint r = 0; r < 4; ++r) sum[i][r] = simdgroup_float8x8(0);
    const ulong first = ulong(row + lane) * blocks;
    for (uint b = 0; b < blocks; ++b) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Format::unpack(w, first + b, (threadgroup float4*)(tile + lane * kBlock));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < kBlock; c += 8) {
            simdgroup_float8x8 weights[4], inputs[kPieces];
            for (uint r = 0; r < 4; ++r)  // transposed: [8 columns, 8 rows]
                simdgroup_load(weights[r], tile + r * 8 * kBlock + c, kBlock, 0, true);
            for (uint i = 0; i < kPieces; ++i)
                simdgroup_load(inputs[i], x + i * 8 * p.cols + b * kBlock + c, p.cols);
            for (uint i = 0; i < kPieces; ++i)
                for (uint r = 0; r < 4; ++r)
                    simdgroup_multiply_accumulate(sum[i][r], inputs[i], weights[r], sum[i][r]);
        }
    }

    // Through threadgroup memory, so that padding positions are dropped and the bias is added.
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < kPieces; ++i)
        for (uint r = 0; r < 4; ++r)
            simdgroup_store(sum[i][r], tile + i * 8 * kTileRows + r * 8, kTileRows);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float b = p.has_bias ? float(bias[row + lane]) : 0;
    const uint count = min(kTilePositions, positions - position);
    for (uint t = 0; t < count; ++t)
        y[(position + t) * p.rows + row + lane] = tile[t * kTileRows + lane] + b;
}

#define INSTANTIATE(name, Format)                                                                \
    template [[host_name("gemv_" name)]] kernel void gemv<Format>(                               \
        device const uchar*, device const half*, device const uchar*, device const float*,       \
        device float*, device const bfloat*, constant LinearParams&, uint2, uint, uint);         \
    template [[host_name("gemm_" name)]] kernel void gemm<Format>(                               \
        device const uchar*, device const half*, device const uchar*, device const float*,       \
        device float*, device const bfloat*, constant LinearParams&, constant uint&,             \
        threadgroup float*, uint2, uint);
INSTANTIATE("BF16", BF16)
INSTANTIATE("Q8", Q8)
INSTANTIATE("Q4", Q4)
INSTANTIATE("Q4A", Q4A)

// ---------------------------------------------------------------- elementwise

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
    uint has_update;
};

// x += update, then y = w * x / sqrt(mean(x^2) + eps): the end of one block and the start of the next.
// Without an update, only the second part. One SIMD group per position; width is a multiple of 4.
kernel void add_and_norm(device const bfloat4* w [[buffer(0)]],
                         device float4* x [[buffer(1)]],
                         device const float4* update [[buffer(2)]],
                         device float4* y [[buffer(3)]],
                         constant NormParams& p [[buffer(4)]],
                         uint t [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint lanes [[threads_per_simdgroup]]) {
    const uint width4 = p.width / 4, first = t * width4;
    x += first;
    y += first;
    float sum = 0;
    for (uint i = lane; i < width4; i += lanes) {
        float4 v = x[i];
        if (p.has_update) x[i] = v += update[first + i];
        sum += dot(v, v);
    }
    const float scale = rsqrt(simd_sum(sum) / p.width + p.eps);
    for (uint i = lane; i < width4; i += lanes) y[i] = float4(w[i]) * (x[i] * scale);
}

// ---------------------------------------------------------------- attention

// The head dimension is fixed when the kernels are compiled for a model, so that the loops over it can
// be unrolled.
constant uint kDim [[function_constant(0)]];
constant uint kDim4 = kDim / 4;

struct AttentionParams {
    uint heads;
    uint kv_heads;
    uint start;     // tokens already in the cache
    uint capacity;  // positions per head in the cache
};

// Rotates pairs (i, i + dim/2) by the angle of position pos. The table holds cos and sin per pair.
template <typename Out>
inline void rotate_head(device const float* in, Out out, device const float2* table, uint pos) {
    const uint half_dim = kDim / 2;
    table += pos * half_dim;
    for (uint i = 0; i < half_dim; ++i) {
        const float a = in[i], b = in[i + half_dim];
        const float c = table[i].x, s = table[i].y;
        out[i] = a * c - b * s;
        out[i + half_dim] = b * c + a * s;
    }
}

// Writes rotated keys, and values, into the cache, [kv head][position][dim]. Thread (head, position).
kernel void store_kv(device const float* k [[buffer(0)]],
                     device const float* v [[buffer(1)]],
                     device float* key_cache [[buffer(2)]],
                     device float* value_cache [[buffer(3)]],
                     device const float2* table [[buffer(4)]],
                     constant AttentionParams& p [[buffer(5)]],
                     uint2 id [[thread_position_in_grid]]) {
    const uint from = (id.y * p.kv_heads + id.x) * kDim;
    const uint to = (id.x * p.capacity + p.start + id.y) * kDim;
    rotate_head(k + from, key_cache + to, table, p.start + id.y);
    for (uint i = 0; i < kDim; ++i) value_cache[to + i] = v[from + i];
}

// Attention of one query head (rotated here) at one position, in a single pass over the cache. The softmax is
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
                      device const float2* table [[buffer(4)]],
                      constant AttentionParams& p [[buffer(5)]],
                      threadgroup float* shared_total [[threadgroup(0)]],  // [simd groups, 2]
                      threadgroup float4* shared_sum [[threadgroup(1)]],   // [simd groups, dim / 4]
                      uint2 id [[threadgroup_position_in_grid]],
                      uint thread_id [[thread_index_in_threadgroup]],
                      uint2 group_size [[threads_per_threadgroup]],
                      uint simd_id [[simdgroup_index_in_threadgroup]],
                      uint simd_count [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kMaxDim4 = 32;  // head_dim <= 128, checked by the host
    const uint threads = group_size.x;
    const uint row = (id.y * p.heads + id.x) * kDim;
    const uint cache_row = id.x / (p.heads / p.kv_heads) * p.capacity * kDim;
    float4 query[kMaxDim4];
    rotate_head(q + row, (thread float*)query, table, p.start + id.y);
    device const float4* key = (device const float4*)(key_cache + cache_row) + thread_id * kDim4;
    device const float4* value = (device const float4*)(value_cache + cache_row) + thread_id * kDim4;
    const float scale = rsqrt(float(kDim));
    const uint visible = p.start + id.y + 1;

    float4 sum[kMaxDim4];
    for (uint i = 0; i < kDim4; ++i) sum[i] = 0;
    float largest = -MAXFLOAT, total = 0;
    for (uint s = thread_id; s < visible; s += threads) {
        float score = 0;
        for (uint i = 0; i < kDim4; ++i) score += dot(query[i], key[i]);
        score *= scale;
        if (score > largest) {
            const float shrink = exp(largest - score);
            for (uint i = 0; i < kDim4; ++i) sum[i] *= shrink;
            total *= shrink;
            largest = score;
        }
        const float weight = exp(score - largest);
        total += weight;
        for (uint i = 0; i < kDim4; ++i) sum[i] += weight * value[i];
        key += threads * kDim4;
        value += threads * kDim4;
    }

    const float group_largest = simd_max(largest);
    const float rescale = exp(largest - group_largest);  // 0 for threads that saw no position
    total = simd_sum(total * rescale);
    for (uint i = 0; i < kDim4; ++i) sum[i] = simd_sum(sum[i] * rescale);
    device float4* result = (device float4*)(out + row);
    if (simd_count == 1) {
        if (lane < kDim4) result[lane] = sum[lane] / total;
        return;
    }

    if (lane == 0) {
        shared_total[2 * simd_id] = group_largest;
        shared_total[2 * simd_id + 1] = total;
    }
    if (lane < kDim4) shared_sum[simd_id * kDim4 + lane] = sum[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_id >= kDim4) return;
    float overall = -MAXFLOAT;
    for (uint g = 0; g < simd_count; ++g) overall = max(overall, shared_total[2 * g]);
    float4 merged = 0;
    float merged_total = 0;
    for (uint g = 0; g < simd_count; ++g) {
        const float f = exp(shared_total[2 * g] - overall);
        merged += f * shared_sum[g * kDim4 + thread_id];
        merged_total += f * shared_total[2 * g + 1];
    }
    result[thread_id] = merged / merged_total;
}

// ---------------------------------------------------------------- bandwidth test

// Reads 4 KB of consecutive memory per thread and does almost nothing with it: an estimate of the
// memory bandwidth a kernel can reach in practice.
constant constexpr uint kReadVectors = 256;  // 4 KB per thread

kernel void read_memory(device const uint4* data [[buffer(0)]],
                        device uint* out [[buffer(1)]],
                        uint id [[thread_position_in_grid]],
                        uint group [[threadgroup_position_in_grid]]) {
    data += ulong(id) * kReadVectors;
    uint4 sum = 0;
    for (uint i = 0; i < kReadVectors; ++i) sum ^= data[i];
    // Practically never true, but the compiler cannot know, so the reads stay.
    if (all(sum == uint4(0x9E3779B9))) out[0] = group;
}
