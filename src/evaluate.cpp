#include "evaluate.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>

#include "model/model_file.h"
#include "tokenizer/tokenizer.h"

namespace tinyinfer {
namespace {

using nlohmann::json;

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(path + ": cannot open file");
    return {std::istreambuf_iterator<char>(in), {}};
}

}  // namespace

void run_perplexity(const std::string& model, const BackendOptions& backend_options,
                    const std::string& text_path, const PerplexityOptions& o) {
    if (o.window < 4 || o.window % 2 != 0)
        throw std::invalid_argument("--window must be an even number, at least 4");
    const std::vector<int32_t> tokens =
        Tokenizer(ModelFile::tokenizer_path(model)).encode(read_file(text_path));
    const int64_t available = static_cast<int64_t>(tokens.size()) / o.window;
    int64_t end = o.max_windows > 0 ? o.first_window + o.max_windows : available;
    if (o.first_window >= available || end > available)
        throw std::invalid_argument("the text has only " + std::to_string(available) + " windows");

    BackendOptions options = backend_options;
    options.context = o.window;
    const auto backend = make_backend(model, options);

    constexpr int64_t kChunk = 128;  // limits the memory for logits
    const int64_t half = o.window / 2;
    const auto start = std::chrono::steady_clock::now();
    std::vector<double> window_nll;
    for (int64_t w = o.first_window; w < end; ++w) {
        const auto first = tokens.begin() + w * o.window;
        backend->truncate(0);
        // The token at position i is predicted from position i - 1.
        backend->forward({first, first + half - 1}, 1);
        double sum = 0;
        for (int64_t i = half - 1; i < o.window - 1; i += kChunk) {
            const int64_t stop = std::min(i + kChunk, o.window - 1);
            const auto nll =
                backend->score({first + i, first + stop}, {first + i + 1, first + stop + 1});
            sum = std::accumulate(nll.begin(), nll.end(), sum);
        }
        window_nll.push_back(sum / static_cast<double>(half));
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double mean = std::accumulate(window_nll.begin(), window_nll.end(), 0.0) /
                        static_cast<double>(window_nll.size());
    const nlohmann::ordered_json out = {
        {"perplexity", std::exp(mean)},
        {"mean_nll", mean},
        {"window", o.window},
        {"first_window", o.first_window},
        {"windows", window_nll.size()},
        {"scored_tokens", static_cast<int64_t>(window_nll.size()) * half},
        {"seconds", seconds},
        {"window_nll", window_nll}};
    std::printf("%s\n", out.dump().c_str());
}

void run_choice(const std::string& model, const BackendOptions& options,
                const std::string& questions_path) {
    const Tokenizer tokenizer(ModelFile::tokenizer_path(model));
    const json questions = json::parse(read_file(questions_path));
    const auto backend = make_backend(model, options);
    std::vector<int> correct;
    std::string answers;
    for (const json& q : questions) {
        const auto tokens = encode_chat(tokenizer, {{"user", q.at("prompt").get<std::string>()}});
        backend->truncate(0);
        const std::vector<float> logits = backend->forward(tokens, 1);
        const auto letters = q.at("letters").get<std::string>();
        char best = 0;
        float best_logit = 0;
        for (const char letter : letters) {
            const auto id = tokenizer.encode(std::string(1, letter));
            const float logit = logits.at(id.at(0));
            if (!best || logit > best_logit) {
                best = letter;
                best_logit = logit;
            }
        }
        answers += best;
        correct.push_back(best == q.at("answer").get<std::string>().at(0));
    }
    const int total = std::accumulate(correct.begin(), correct.end(), 0);
    const nlohmann::ordered_json out = {{"accuracy", static_cast<double>(total) / correct.size()},
                                        {"correct", total},
                                        {"questions", correct.size()},
                                        {"answers", answers}};
    std::printf("%s\n", out.dump().c_str());
}

}  // namespace tinyinfer
