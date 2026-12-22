#include "bench.h"

#include <sys/resource.h>

#include <chrono>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>

#include "sampling/sampler.h"

namespace tinyinfer {

void run_bench(const std::string& model, const BackendOptions& options, const BenchOptions& bench) {
    if (bench.prompt_tokens < 1 || bench.generate < 1 || bench.runs < 1)
        throw std::invalid_argument("bench: prompt-tokens, generate and runs must be positive");
    const auto backend = make_backend(model, options);

    // The time does not depend on which tokens are processed, so fixed pseudo-random ids will do.
    std::mt19937 rng(0);
    std::vector<int32_t> prompt(bench.prompt_tokens);
    for (int32_t& t : prompt) t = static_cast<int32_t>(rng() % 100000);

    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };
    std::vector<double> prefill, decode;
    for (int64_t run = 0; run < bench.warmup + bench.runs; ++run) {
        backend->truncate(0);
        const auto t0 = Clock::now();
        int32_t token = argmax(backend->forward(prompt, 1));
        const auto t1 = Clock::now();
        for (int64_t i = 0; i < bench.generate; ++i) token = argmax(backend->forward({token}, 1));
        const auto t2 = Clock::now();
        if (run < bench.warmup) continue;
        prefill.push_back(bench.prompt_tokens / seconds(t1 - t0));
        decode.push_back(bench.generate / seconds(t2 - t1));
    }

    rusage usage{};
    ::getrusage(RUSAGE_SELF, &usage);
    const nlohmann::ordered_json out = {{"backend", options.kind},
                                        {"threads", options.threads},
                                        {"prompt_tokens", bench.prompt_tokens},
                                        {"generated_tokens", bench.generate},
                                        {"warmup_runs", bench.warmup},
                                        {"prefill_tok_s", prefill},
                                        {"decode_tok_s", decode},
                                        {"peak_rss_bytes", usage.ru_maxrss}};
    std::printf("%s\n", out.dump().c_str());
}

}  // namespace tinyinfer
