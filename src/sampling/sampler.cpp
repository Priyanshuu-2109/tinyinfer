#include "sampling/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace tinyinfer {

int32_t argmax(const std::vector<float>& v) {
    return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

Sampler::Sampler(const SamplingOptions& options) : options_(options), rng_(options.seed) {
    if (!(options.temperature >= 0)) throw std::invalid_argument("temperature must be >= 0");
    if (options.top_k < 0) throw std::invalid_argument("top-k must be >= 0");
    if (!(options.top_p > 0 && options.top_p <= 1))
        throw std::invalid_argument("top-p must be in (0, 1]");
}

int32_t Sampler::sample(const std::vector<float>& logits) {
    if (options_.temperature == 0) return argmax(logits);

    // Candidates, most likely first. Ties are broken by id so that results are reproducible.
    std::vector<int32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    const size_t k = options_.top_k > 0 ? std::min<size_t>(options_.top_k, ids.size()) : ids.size();
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int32_t a, int32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    });
    ids.resize(k);

    std::vector<double> probs(k);
    double total = 0;
    for (size_t i = 0; i < k; ++i)
        total += probs[i] =
            std::exp((static_cast<double>(logits[ids[i]]) - logits[ids[0]]) / options_.temperature);

    size_t kept = 0;
    double kept_mass = 0;
    while (kept < k && kept_mass < options_.top_p * total) kept_mass += probs[kept++];

    // std::uniform_real_distribution may differ between standard libraries; this does not.
    double r = static_cast<double>(rng_() >> 11) * 0x1.0p-53 * kept_mass;
    for (size_t i = 0; i + 1 < kept; ++i)
        if ((r -= probs[i]) < 0) return ids[i];
    return ids[kept - 1];
}

}  // namespace tinyinfer
