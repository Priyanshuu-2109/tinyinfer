#pragma once

#include <string>

#include "runtime/backend.h"

namespace tinyinfer {

struct PerplexityOptions {
    int64_t window = 1024;
    int64_t first_window = 0;
    int64_t max_windows = 0;  // 0 means all
};

// Cuts the text into consecutive windows of `window` tokens and scores the second half of each, so
// that every scored token has at least window / 2 tokens of context. This is the scheme of
// llama.cpp's llama-perplexity, which makes the numbers comparable. Prints JSON with the mean
// negative log-likelihood of every window, so that two models can be compared window by window.
void run_perplexity(const std::string& model, const BackendOptions& backend,
                    const std::string& text_path, const PerplexityOptions& options);

// Greedy multiple choice: each question is put to the model in chat format, and its answer is the
// option letter with the highest logit. The file is a JSON list of {"prompt", "letters", "answer"}.
void run_choice(const std::string& model, const BackendOptions& backend,
                const std::string& questions_path);

}  // namespace tinyinfer
