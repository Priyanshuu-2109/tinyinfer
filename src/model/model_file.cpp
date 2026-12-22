#include "model/model_file.h"

#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <new>
#include <nlohmann/json.hpp>
#include <stdexcept>

#include "cpu/thread_pool.h"

namespace tinyinfer {
namespace {

using nlohmann::json;

constexpr char kMagic[4] = {'T', 'I', 'N', 'F'};
constexpr uint32_t kVersion = 1;
constexpr size_t kPrefix = 16;  // magic, version, header size
constexpr size_t kTensorAlignment = 64;
constexpr size_t kDataAlignment = 16384;  // the page size of Apple Silicon

size_t round_up(size_t n, size_t to) { return (n + to - 1) / to * to; }

DType parse_dtype_name(const std::string& name) {
    for (const DType t : {DType::BF16, DType::Q8, DType::Q4, DType::Q4A})
        if (name == dtype_name(t)) return t;
    throw std::runtime_error("unknown dtype \"" + name + "\"");
}

size_t tensor_bytes(DType t, const std::vector<int64_t>& shape) {
    if (quant::is_quantized(t)) return quant::layout(t, shape.at(0), shape.at(1)).nbytes;
    size_t n = dtype_size(t);
    for (const int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
}

}  // namespace

void ModelFile::Free::operator()(std::byte* p) const { std::free(p); }

ModelFile::ModelFile(const std::string& path, const std::optional<quant::PrecisionMap>& precision) {
    if (std::filesystem::path(path).extension() == ".tinf") {
        open_tinf(path);
    } else {
        std::ifstream file(path + "/config.json");
        if (!file) throw std::runtime_error(path + "/config.json: cannot open file");
        config_json_.assign(std::istreambuf_iterator<char>(file), {});
        config_ = parse_config(config_json_, path + "/config.json");
        safetensors_ = std::make_unique<SafeTensors>(path + "/model.safetensors");
        tensors_ = safetensors_->tensors();
        regions_.push_back(
            {safetensors_->file().data(), round_up(safetensors_->file().size(), ::getpagesize())});
        for (const auto& [name, t] : tensors_)
            if (t.dtype != DType::BF16)
                throw std::runtime_error("tensor \"" + name + "\" is " + dtype_name(t.dtype) +
                                         "; only BF16 safetensors are supported");
    }
    if (precision) apply(*precision);
    weights_ = bind_weights(config_, tensors_);
}

void ModelFile::open_tinf(const std::string& path) {
    tinf_ = std::make_unique<MappedFile>(path);
    const std::byte* data = tinf_->data();
    const size_t size = tinf_->size();
    uint32_t version = 0;
    uint64_t header_size = 0;
    if (size < kPrefix || std::memcmp(data, kMagic, sizeof(kMagic)) != 0)
        throw std::runtime_error(path + ": not a .tinf file");
    std::memcpy(&version, data + 4, sizeof(version));
    std::memcpy(&header_size, data + 8, sizeof(header_size));
    if (version != kVersion)
        throw std::runtime_error(path + ": unsupported version " + std::to_string(version));
    if (header_size > size - kPrefix) throw std::runtime_error(path + ": truncated header");
    try {
        const char* text = reinterpret_cast<const char*>(data) + kPrefix;
        const json header = json::parse(text, text + header_size);
        config_json_ = header.at("config").dump();
        config_ = parse_config(config_json_, path);
        for (const auto& [name, entry] : header.at("tensors").items()) {
            TensorView t{};
            t.dtype = parse_dtype_name(entry.at("dtype").get<std::string>());
            t.shape = entry.at("shape").get<std::vector<int64_t>>();
            for (const int64_t d : t.shape)
                if (d <= 0 || d > INT32_MAX) throw std::runtime_error(name + ": bad shape");
            t.nbytes = tensor_bytes(t.dtype, t.shape);
            const auto offset = entry.at("offset").get<uint64_t>();
            if (offset % kTensorAlignment != 0 || offset > size || t.nbytes > size - offset)
                throw std::runtime_error(name + ": data outside the file (truncated?)");
            t.data = data + offset;
            tensors_[name] = t;
        }
    } catch (const std::exception& e) {
        throw std::runtime_error(path + ": " + e.what());
    }
    regions_.push_back({data, round_up(size, ::getpagesize())});
}

void ModelFile::apply(const quant::PrecisionMap& precision) {
    for (const auto& [name, format] : precision.tensors)
        if (!tensors_.count(name))
            throw std::runtime_error("precision map names an unknown tensor \"" + name + "\"");

    struct Job {
        TensorView from;
        DType to;
        std::byte* out;
    };
    std::vector<Job> jobs;
    for (auto& [name, t] : tensors_) {
        const DType to = precision.format_of(name);
        if (t.shape.size() != 2 || to == t.dtype) continue;
        if (t.dtype != DType::BF16)
            throw std::runtime_error("cannot convert \"" + name + "\": it is already quantized");
        const size_t page = static_cast<size_t>(::getpagesize());
        const size_t nbytes = tensor_bytes(to, t.shape), size = round_up(nbytes, page);
        auto* memory = static_cast<std::byte*>(std::aligned_alloc(page, size));
        if (!memory) throw std::bad_alloc();
        owned_.emplace_back(memory);
        regions_.push_back({memory, size});
        jobs.push_back({t, to, memory});
        t = {to, t.shape, memory, nbytes};
    }
    cpu::ThreadPool pool(cpu::default_threads());
    pool.parallel_for(static_cast<int64_t>(jobs.size()), 1, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i)
            quant::quantize(jobs[i].from, jobs[i].to, jobs[i].out);
    });
}

size_t ModelFile::weight_bytes() const {
    size_t total = 0;
    for (const auto& [name, t] : tensors_) total += t.nbytes;
    return total;
}

void ModelFile::save(const std::string& path) const {
    // Offsets depend on the header's length, which depends on the offsets' digits. Reserving
    // generous room for the header breaks the circle.
    const size_t data_start =
        round_up(kPrefix + config_json_.size() + 256 * (tensors_.size() + 1), kDataAlignment);
    json entries = json::object();
    size_t offset = data_start;
    for (const auto& [name, t] : tensors_) {
        entries[name] = {{"dtype", dtype_name(t.dtype)}, {"shape", t.shape}, {"offset", offset}};
        offset = round_up(offset + t.nbytes, kTensorAlignment);
    }
    const std::string header =
        json{{"config", json::parse(config_json_)}, {"tensors", entries}}.dump();
    if (kPrefix + header.size() > data_start) throw std::logic_error("tinf header does not fit");

    const std::string partial = path + ".partial";  // never leave a broken file under the real name
    {
        std::ofstream out(partial, std::ios::binary);
        const uint64_t header_size = header.size();
        out.write(kMagic, sizeof(kMagic));
        out.write(reinterpret_cast<const char*>(&kVersion), sizeof(kVersion));
        out.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
        out << header;
        size_t position = kPrefix + header.size();
        const auto pad_to = [&](size_t target) {
            out << std::string(target - position, '\0');
            position = target;
        };
        pad_to(data_start);
        for (const auto& [name, t] : tensors_) {
            pad_to(round_up(position, kTensorAlignment));
            out.write(reinterpret_cast<const char*>(t.data),
                      static_cast<std::streamsize>(t.nbytes));
            position += t.nbytes;
        }
        if (!out.flush()) throw std::runtime_error(partial + ": write failed (disk full?)");
    }
    std::filesystem::rename(partial, path);
}

std::string ModelFile::tokenizer_path(const std::string& path) {
    const std::filesystem::path p(path);
    return ((p.extension() == ".tinf" ? p.parent_path() : p) / "tokenizer.json").string();
}

}  // namespace tinyinfer
