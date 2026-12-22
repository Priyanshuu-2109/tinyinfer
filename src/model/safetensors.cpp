#include "model/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace tinyinfer {
namespace {

using nlohmann::json;

DType parse_dtype(const std::string& s) {
    if (s == "F32") return DType::F32;
    if (s == "F16") return DType::F16;
    if (s == "BF16") return DType::BF16;
    throw std::runtime_error("unsupported dtype \"" + s + "\"");
}

TensorView parse_entry(const json& entry, const std::byte* data, size_t data_size) {
    TensorView t{};
    t.dtype = parse_dtype(entry.at("dtype").get<std::string>());

    size_t nbytes = dtype_size(t.dtype);
    for (const json& dim : entry.at("shape")) {
        if (!dim.is_number_unsigned()) throw std::runtime_error("bad dimension in shape");
        const auto d = dim.get<uint64_t>();
        if (__builtin_mul_overflow(nbytes, d, &nbytes)) throw std::runtime_error("shape overflows");
        t.shape.push_back(static_cast<int64_t>(d));
    }

    const json& offsets = entry.at("data_offsets");
    if (offsets.size() != 2 || !offsets[0].is_number_unsigned() || !offsets[1].is_number_unsigned())
        throw std::runtime_error("data_offsets must be two non-negative integers");
    const auto begin = offsets[0].get<uint64_t>();
    const auto end = offsets[1].get<uint64_t>();
    if (begin > end || end > data_size)
        throw std::runtime_error("data_offsets outside the file (truncated download?)");
    if (end - begin != nbytes) throw std::runtime_error("shape and data_offsets disagree");

    t.data = data + begin;
    t.nbytes = nbytes;
    // mmap returns page-aligned memory, so this is a property of the file, not of this run.
    if (reinterpret_cast<uintptr_t>(t.data) % dtype_size(t.dtype) != 0)
        throw std::runtime_error("tensor data is misaligned for its dtype");
    return t;
}

}  // namespace

size_t dtype_size(DType t) {
    switch (t) {
        case DType::F32:
            return 4;
        case DType::F16:
        case DType::BF16:
            return 2;
        default:
            throw std::logic_error("dtype_size: quantized types have no element size");
    }
}

const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32:
            return "F32";
        case DType::F16:
            return "F16";
        case DType::BF16:
            return "BF16";
        case DType::Q8:
            return "Q8";
        case DType::Q4:
            return "Q4";
        case DType::Q4A:
            return "Q4A";
    }
    return "?";
}

MappedFile::MappedFile(const std::string& path) {
    const auto fail = [&path](const char* what) {
        throw std::runtime_error(path + ": " + what + ": " + std::strerror(errno));
    };
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) fail("cannot open file");

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        fail("cannot stat file");
    }
    if (st.st_size == 0) {
        ::close(fd);
        throw std::runtime_error(path + ": file is empty");
    }
    size_ = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int mmap_errno = errno;
    ::close(fd);  // the mapping keeps its own reference to the file
    if (p == MAP_FAILED) {
        errno = mmap_errno;
        fail("cannot memory-map file");
    }
    data_ = static_cast<const std::byte*>(p);
}

MappedFile::~MappedFile() {
    if (data_) ::munmap(const_cast<std::byte*>(data_), size_);
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

int64_t TensorView::numel() const {
    int64_t n = 1;
    for (const int64_t d : shape) n *= d;
    return n;
}

SafeTensors::SafeTensors(const std::string& path) : file_(path) {
    constexpr size_t kPrefix = sizeof(uint64_t);
    if (file_.size() < kPrefix) throw std::runtime_error(path + ": too small to be safetensors");

    uint64_t header_size = 0;
    std::memcpy(&header_size, file_.data(), kPrefix);  // Apple Silicon is little-endian too
    if (header_size > file_.size() - kPrefix)
        throw std::runtime_error(path + ": header length exceeds file size");

    const char* header_begin = reinterpret_cast<const char*>(file_.data()) + kPrefix;
    json header;
    try {
        header = json::parse(header_begin, header_begin + header_size);
    } catch (const json::exception& e) {
        throw std::runtime_error(path + ": invalid header JSON: " + e.what());
    }
    if (!header.is_object()) throw std::runtime_error(path + ": header is not a JSON object");

    const std::byte* data = file_.data() + kPrefix + header_size;
    const size_t data_size = file_.size() - kPrefix - header_size;
    for (const auto& [name, entry] : header.items()) {
        if (name == "__metadata__") continue;  // optional free-form strings, not a tensor
        try {
            tensors_.emplace(name, parse_entry(entry, data, data_size));
        } catch (const std::exception& e) {
            throw std::runtime_error(path + ": tensor \"" + name + "\": " + e.what());
        }
    }
}

}  // namespace tinyinfer
