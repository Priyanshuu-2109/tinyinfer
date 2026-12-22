#pragma once

#include <memory>
#include <string>
#include <vector>

#include "model/config.h"

namespace tinyinfer {

// A model with its KV cache, on some processor. What the CLI, benchmarks and evaluation use.
class Backend {
  public:
    virtual ~Backend() = default;

    virtual const ModelConfig& config() const = 0;
    virtual int64_t length() const = 0;    // tokens in the KV cache
    virtual int64_t capacity() const = 0;  // most tokens it can hold
    virtual void truncate(int64_t length) = 0;

    // Appends the tokens to the cached sequence. Returns the logits of the last `num_logits` of
    // them, [num_logits, vocab].
    virtual std::vector<float> forward(const std::vector<int32_t>& tokens, int64_t num_logits) = 0;

    // Appends the tokens and returns -log p(targets[i] | everything up to tokens[i]) for the last
    // targets.size() of them.
    virtual std::vector<float> score(const std::vector<int32_t>& tokens,
                                     const std::vector<int32_t>& targets);
};

struct BackendOptions {
    std::string kind = "metal";  // "cpu", "metal", or "reference" for plain scalar code
    int64_t context = 4096;
    std::string
        precision;    // quantize while loading: a format or a JSON map; empty keeps the file's
    int threads = 0;  // CPU threads; 0 means all cores but two
};

std::unique_ptr<Backend> make_backend(const std::string& model, const BackendOptions& options);

}  // namespace tinyinfer
