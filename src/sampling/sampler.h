#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace tinyinfer {

struct SamplingOptions {
    float temperature = 0.0f;  // 0 means greedy
    int top_k = 0;             // keep the k most likely tokens; 0 keeps all
    float top_p = 1.0f;        // then keep the smallest set with at least this probability
    uint64_t seed = 0;
};

class Sampler {
  public:
    explicit Sampler(const SamplingOptions& options);  // throws on values out of range
    int32_t sample(const std::vector<float>& logits);

  private:
    SamplingOptions options_;
    std::mt19937_64 rng_;
};

int32_t argmax(const std::vector<float>& v);

}  // namespace tinyinfer
