#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

#include "model/safetensors.h"

// Blockwise quantization. Every row of a matrix is cut into blocks of 32 weights that share one
// scale, so a single large weight only costs precision in its own block.
//
//   Q8    w = scale * q          q in [-127, 127]   1.0625 bytes per weight
//   Q4    w = scale * (q - 8)    q in [0, 15]       0.5625
//   Q4A   w = scale * (q - z)    q, z in [0, 15]    0.59375
//
// A tensor is stored as three consecutive arrays, each in row order:
//   codes         Q8: one int8 per weight. Q4, Q4A: 16 bytes per block; byte j holds weight j in
//   its
//                 low half and weight j + 16 in its high half, which unpacks with one AND and one
//                 shift.
//   scales        one FP16 per block
//   zero points   one byte per block (Q4A only)
namespace tinyinfer::quant {

constexpr int64_t kBlock = 32;

struct Layout {
    int64_t blocks_per_row;
    size_t code_bytes_per_row;
    size_t scales_offset;
    size_t zeros_offset;
    size_t nbytes;
};

bool is_quantized(DType t);
// Throws if the row length is not a multiple of kBlock.
Layout layout(DType t, int64_t rows, int64_t cols);

// Quantizes a BF16 matrix into `out`, which must hold layout(...).nbytes bytes.
void quantize(const TensorView& bf16, DType to, std::byte* out);

// Expands row i of a matrix of any supported type to FP32.
void unpack_row(const TensorView& w, int64_t i, float* out);

// "bf16", "q8", "q4" or "q4a".
DType parse_format(const std::string& name);

// Which format each weight matrix gets. Vectors (norms, biases) always stay BF16.
struct PrecisionMap {
    DType default_format = DType::BF16;
    std::map<std::string, DType> tensors;  // exceptions, by tensor name

    DType format_of(const std::string& name) const;
    // Reads a format name, or a path to a JSON file:
    //   {"default": "q4", "tensors": {"model.embed_tokens.weight": "q8"}}
    static PrecisionMap parse(const std::string& format_or_path);
};

}  // namespace tinyinfer::quant
