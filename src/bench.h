#pragma once

#include <string>

#include "runtime/backend.h"

namespace tinyinfer {

struct BenchOptions {
    int64_t prompt_tokens = 512;
    int64_t generate = 128;
    int64_t warmup = 3;
    int64_t runs = 10;
};

// Times prefill and decode separately and prints one JSON object with every run to stdout.
// Statistics are left to tools/bench/run.py, so that the raw numbers are kept.
void run_bench(const std::string& model, const BackendOptions& backend, const BenchOptions& bench);

}  // namespace tinyinfer
