#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "model/config.h"
#include "model/safetensors.h"
#include "model/weights.h"
#include "quant/quantize.h"

namespace tinyinfer {

// A model ready to run: its config and weights, and the memory that holds them.
//
// Opens either a HuggingFace directory (config.json + model.safetensors) or a .tinf file:
//   "TINF", u32 version, u64 header size, JSON header, padding to a page, tensor data
// whose header is {"config": <config.json>, "tensors": {name: {dtype, shape, offset}}}. Tensors are
// 64-byte aligned.
class ModelFile {
  public:
    // With `precision`, matrices are quantized in memory while loading (from BF16 sources only).
    explicit ModelFile(const std::string& path,
                       const std::optional<quant::PrecisionMap>& precision = std::nullopt);

    const ModelConfig& config() const { return config_; }
    const ModelWeights& weights() const { return weights_; }
    const TensorMap& tensors() const { return tensors_; }
    size_t weight_bytes() const;

    // Every tensor lies inside one of these page-aligned regions, which lets a GPU use the memory
    // in place. Lengths are rounded up to whole pages.
    struct Region {
        const std::byte* data;
        size_t size;
    };
    const std::vector<Region>& regions() const { return regions_; }

    void save(const std::string& path) const;  // as .tinf

    // The tokenizer.json that belongs to a model path.
    static std::string tokenizer_path(const std::string& path);

  private:
    struct Free {
        void operator()(std::byte* p) const;
    };
    void open_tinf(const std::string& path);
    void apply(const quant::PrecisionMap& precision);

    std::string config_json_;
    ModelConfig config_;
    std::unique_ptr<SafeTensors> safetensors_;
    std::unique_ptr<MappedFile> tinf_;
    std::vector<std::unique_ptr<std::byte, Free>> owned_;
    TensorMap tensors_;
    ModelWeights weights_;
    std::vector<Region> regions_;
};

}  // namespace tinyinfer
