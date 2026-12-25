#include "quant/quantize.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>

#include "cpu/kernels.h"

namespace tinyinfer::quant {
namespace {

// Rounds a scale to the FP16 value that will be stored. Codes are then computed with this value,
// not the exact one, so they compensate for the rounding.
float stored_scale(double scale) { return static_cast<__fp16>(scale); }

int nearest(float w, float scale, int offset, int low, int high) {
    if (scale == 0) return offset;
    return std::clamp(static_cast<int>(std::lround(w / scale)) + offset, low, high);
}

struct Block {
    float scale;
    int zero;
};

Block choose_q8(const float* w) {
    float peak = 0;
    for (int64_t j = 0; j < kBlock; ++j) peak = std::max(peak, std::fabs(w[j]));
    return {stored_scale(peak / 127), 0};
}

// Codes 0..15 with zero at 8 reach -8 but only +7. Making the scale negative when needed puts the
// weight of largest magnitude on the -8 end, so all 16 codes are usable. (Idea from llama.cpp's
// Q4_0.)
Block choose_q4(const float* w) {
    // In two steps on purpose: Apple clang 17 gets the one-loop version wrong (docs/bugs.md).
    float peak = 0;
    for (int64_t j = 0; j < kBlock; ++j) peak = std::max(peak, std::fabs(w[j]));
    const float extreme =
        *std::find_if(w, w + kBlock, [peak](float x) { return std::fabs(x) == peak; });
    return {stored_scale(extreme / -8), 8};
}

Block choose_q4a(const float* w) {
    float low = 0, high = 0;  // the range must include 0 for the zero point to be a valid code
    for (int64_t j = 0; j < kBlock; ++j) {
        low = std::min(low, w[j]);
        high = std::max(high, w[j]);
    }
    const float scale = stored_scale((high - low) / 15);
    return {scale, nearest(-low, scale, 0, 0, 15)};
}

template <typename T>
T* at(std::byte* base, size_t offset) {
    return reinterpret_cast<T*>(base + offset);
}
template <typename T>
const T* at(const std::byte* base, size_t offset) {
    return reinterpret_cast<const T*>(base + offset);
}

}  // namespace

bool is_quantized(DType t) { return t == DType::Q8 || t == DType::Q4 || t == DType::Q4A; }

Layout layout(DType t, int64_t rows, int64_t cols) {
    if (!is_quantized(t)) throw std::logic_error("layout: not a quantized type");
    if (cols % kBlock != 0)
        throw std::runtime_error("cannot quantize: row length " + std::to_string(cols) +
                                 " is not a multiple of " + std::to_string(kBlock));
    Layout l{};
    l.blocks_per_row = cols / kBlock;
    l.code_bytes_per_row = static_cast<size_t>(t == DType::Q8 ? cols : cols / 2);
    const size_t blocks = static_cast<size_t>(rows * l.blocks_per_row);
    l.scales_offset = static_cast<size_t>(rows) * l.code_bytes_per_row;
    l.zeros_offset = l.scales_offset + blocks * sizeof(__fp16);
    l.nbytes = l.zeros_offset + (t == DType::Q4A ? blocks : 0);
    return l;
}

void quantize(const TensorView& in, DType to, std::byte* out) {
    if (in.dtype != DType::BF16 || in.shape.size() != 2)
        throw std::logic_error("quantize: expected a BF16 matrix");
    const int64_t rows = in.shape[0], cols = in.shape[1];
    const Layout l = layout(to, rows, cols);
    std::vector<float> row(cols);
    for (int64_t i = 0; i < rows; ++i) {
        unpack_row(in, i, row.data());
        std::byte* codes = out + i * l.code_bytes_per_row;
        for (int64_t b = 0; b < l.blocks_per_row; ++b) {
            const float* w = &row[b * kBlock];
            const int64_t block = i * l.blocks_per_row + b;
            const Block chosen = to == DType::Q8   ? choose_q8(w)
                                 : to == DType::Q4 ? choose_q4(w)
                                                   : choose_q4a(w);
            at<__fp16>(out, l.scales_offset)[block] = chosen.scale;
            if (to == DType::Q8) {
                auto* q = at<int8_t>(codes, b * kBlock);
                for (int64_t j = 0; j < kBlock; ++j)
                    q[j] = static_cast<int8_t>(nearest(w[j], chosen.scale, 0, -127, 127));
                continue;
            }
            auto* q = at<uint8_t>(codes, b * kBlock / 2);
            for (int64_t j = 0; j < kBlock / 2; ++j) {
                const int low = nearest(w[j], chosen.scale, chosen.zero, 0, 15);
                const int high = nearest(w[j + kBlock / 2], chosen.scale, chosen.zero, 0, 15);
                q[j] = static_cast<uint8_t>(low | high << 4);
            }
            if (to == DType::Q4A)
                at<uint8_t>(out, l.zeros_offset)[block] = static_cast<uint8_t>(chosen.zero);
        }
    }
}

void unpack_row(const TensorView& w, int64_t i, float* out) {
    const int64_t rows = w.shape.at(0), cols = w.shape.at(1);
    if (w.dtype == DType::BF16) {
        const uint16_t* row = at<uint16_t>(w.data, i * cols * sizeof(uint16_t));
        for (int64_t j = 0; j < cols; ++j) out[j] = cpu::to_float(row[j]);
        return;
    }
    const Layout l = layout(w.dtype, rows, cols);
    const std::byte* codes = w.data + i * l.code_bytes_per_row;
    for (int64_t b = 0; b < l.blocks_per_row; ++b, out += kBlock) {
        const int64_t block = i * l.blocks_per_row + b;
        const float scale = at<__fp16>(w.data, l.scales_offset)[block];
        if (w.dtype == DType::Q8) {
            const int8_t* q = at<int8_t>(codes, b * kBlock);
            for (int64_t j = 0; j < kBlock; ++j) out[j] = scale * static_cast<float>(q[j]);
            continue;
        }
        const int zero = w.dtype == DType::Q4A ? at<uint8_t>(w.data, l.zeros_offset)[block] : 8;
        const uint8_t* q = at<uint8_t>(codes, b * kBlock / 2);
        for (int64_t j = 0; j < kBlock / 2; ++j) {
            out[j] = scale * static_cast<float>((q[j] & 15) - zero);
            out[j + kBlock / 2] = scale * static_cast<float>((q[j] >> 4) - zero);
        }
    }
}

DType parse_format(const std::string& name) {
    if (name == "bf16") return DType::BF16;
    if (name == "q8") return DType::Q8;
    if (name == "q4") return DType::Q4;
    if (name == "q4a") return DType::Q4A;
    throw std::invalid_argument("unknown format \"" + name + "\" (use bf16, q8, q4 or q4a)");
}

DType PrecisionMap::format_of(const std::string& name) const {
    const auto it = tensors.find(name);
    return it == tensors.end() ? default_format : it->second;
}

PrecisionMap PrecisionMap::parse(const std::string& arg) {
    PrecisionMap map;
    if (arg.find(".json") == std::string::npos) {
        map.default_format = parse_format(arg);
        return map;
    }
    std::ifstream file(arg);
    if (!file) throw std::runtime_error(arg + ": cannot open file");
    try {
        const auto j = nlohmann::json::parse(file);
        map.default_format = parse_format(j.at("default").get<std::string>());
        const auto exceptions = j.value("tensors", nlohmann::json::object());
        for (const auto& [name, format] : exceptions.items())
            map.tensors[name] = parse_format(format.get<std::string>());
    } catch (const std::exception& e) {
        throw std::runtime_error(arg + ": " + e.what());
    }
    return map;
}

}  // namespace tinyinfer::quant
