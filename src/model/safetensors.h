#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace tinyinfer {

// F32, F16 and BF16 are plain arrays. The Q types are blockwise quantized, see quant/quantize.h.
enum class DType { F32, F16, BF16, Q8, Q4, Q4A };

size_t dtype_size(DType t);  // bytes per element; plain types only
const char* dtype_name(DType t);

// Read-only memory mapping of a whole file. Owns the mapping; move-only.
class MappedFile {
  public:
    explicit MappedFile(const std::string& path);
    ~MappedFile();
    MappedFile(MappedFile&& other) noexcept;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile& operator=(MappedFile&&) = delete;

    const std::byte* data() const { return data_; }
    size_t size() const { return size_; }

  private:
    const std::byte* data_ = nullptr;
    size_t size_ = 0;
};

// Non-owning view of one tensor. Valid only while the SafeTensors it came from is alive.
struct TensorView {
    DType dtype;
    std::vector<int64_t> shape;
    const std::byte* data;
    size_t nbytes;

    int64_t numel() const;
};

using TensorMap = std::map<std::string, TensorView>;

// A safetensors file:
//   [8 bytes: little-endian u64 N] [N bytes: JSON header] [raw tensor bytes]
// The header maps each name to {dtype, shape, data_offsets: [begin, end)}, with offsets relative to
// the first byte after the header. Every entry is validated when the file is opened, so a
// TensorView always points inside the mapping.
class SafeTensors {
  public:
    explicit SafeTensors(const std::string& path);

    const TensorMap& tensors() const { return tensors_; }
    const MappedFile& file() const { return file_; }

  private:
    MappedFile file_;
    TensorMap tensors_;
};

}  // namespace tinyinfer
