// Command line interface. Run without arguments for usage.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

#include "bench.h"
#include "evaluate.h"
#include "metal/metal_backend.h"
#include "model/model_file.h"
#include "runtime/backend.h"
#include "sampling/sampler.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/unicode.h"

namespace {

using namespace tinyinfer;

constexpr const char* kDefaultModel = "models/Qwen2.5-0.5B-Instruct";

constexpr const char* kUsage = R"(usage: tinyinfer <command> [options]

commands:
  info       print a summary of the model
  generate   continue --prompt
  chat       interactive conversation
  quantize   convert a model: --format or --precision, and --output FILE.tinf
  bench      time prefill and decode, print JSON
  profile    GPU time per kernel (--context, --tokens), print JSON
  bandwidth  measure how fast the GPU can read memory, print JSON
  perplexity score a text file (--text), print JSON
  choice     answer multiple-choice questions (--questions), print JSON

options:
  --model PATH        model directory or .tinf file (default models/Qwen2.5-0.5B-Instruct)
  --precision P       quantize while loading: bf16, q8, q4, q4a, or a JSON precision map
  --prompt TEXT       text to continue (generate)
  --system TEXT       system message (chat)
  --max-tokens N      most tokens to generate per reply (default 256)
  --context N         KV cache size in tokens (default 4096)
  --backend KIND      metal (default), cpu, or reference
  --threads N         CPU threads (default: all cores but two)
  --temperature X     0 is greedy (default: 0 for generate, 0.7 for chat)
  --top-k N           0 is off (default: 0 for generate, 20 for chat)
  --top-p X           1 is off (default: 1 for generate, 0.8 for chat)
  --seed N            random seed (default 0)
  --prompt-tokens N, --generate N, --warmup N, --runs N    (bench: 512, 128, 3, 10)
)";

// Options given as "--name value".
class Options {
  public:
    Options(int argc, char** argv, int first) {
        for (int i = first; i < argc; i += 2) {
            const std::string name = argv[i];
            if (name.rfind("--", 0) != 0 || i + 1 == argc)
                throw std::invalid_argument("expected --option value, got \"" + name + "\"");
            values_[name.substr(2)] = argv[i + 1];
        }
    }
    std::string text(const std::string& name, const std::string& fallback) {
        const auto it = values_.find(name);
        if (it == values_.end()) return fallback;
        std::string value = it->second;
        values_.erase(it);
        return value;
    }
    double number(const std::string& name, double fallback) {
        const std::string value = text(name, "");
        if (value.empty()) return fallback;
        size_t used = 0;
        double x = 0;
        try {
            x = std::stod(value, &used);
        } catch (const std::exception&) {
        }
        if (used != value.size())
            throw std::invalid_argument("--" + name + " needs a number, got \"" + value + "\"");
        return x;
    }
    int64_t count(const std::string& name, int64_t fallback) {
        const double x = number(name, static_cast<double>(fallback));
        if (x < 0 || x != static_cast<double>(static_cast<int64_t>(x)))
            throw std::invalid_argument("--" + name + " needs a non-negative integer");
        return static_cast<int64_t>(x);
    }
    // Call after reading every option the command knows.
    void reject_unknown() const {
        if (!values_.empty())
            throw std::invalid_argument("unknown option --" + values_.begin()->first);
    }

  private:
    std::map<std::string, std::string> values_;
};

int info(Options& options) {
    const std::string path = options.text("model", kDefaultModel);
    options.reject_unknown();
    const ModelFile file(path);
    const ModelConfig& c = file.config();
    std::map<std::string, int64_t> formats;
    for (const auto& [name, tensor] : file.tensors())
        formats[dtype_name(tensor.dtype)] += tensor.numel();

    const auto row = [](const char* label, int64_t value) {
        std::printf("  %-18s %lld\n", label, static_cast<long long>(value));
    };
    std::printf("%s (%s)\n", path.c_str(), c.model_type.c_str());
    row("layers", c.num_layers);
    row("hidden size", c.hidden_size);
    row("MLP size", c.intermediate_size);
    row("query heads", c.num_heads);
    row("KV heads", c.num_kv_heads);
    row("head dim", c.head_dim());
    row("vocabulary", c.vocab_size);
    row("max positions", c.max_position_embeddings);
    std::printf("  %-18s %g\n", "RoPE theta", c.rope_theta);
    std::printf("  %-18s %g\n", "RMSNorm eps", c.rms_norm_eps);
    std::printf("  %-18s %s\n", "output head",
                c.tie_word_embeddings ? "tied to embeddings" : "separate");
    row("tensors", static_cast<int64_t>(file.tensors().size()));
    row("parameters", count_parameters(file.tensors()));
    std::printf("  %-18s %.1f MB\n", "weights", file.weight_bytes() / 1e6);
    for (const auto& [format, parameters] : formats) row(("  as " + format).c_str(), parameters);
    return 0;
}

int quantize(Options& options) {
    const std::string path = options.text("model", kDefaultModel);
    const std::string output = options.text("output", "");
    const std::string precision = options.text("precision", options.text("format", ""));
    options.reject_unknown();
    if (precision.empty() || output.empty())
        throw std::invalid_argument("quantize needs --format (or --precision) and --output");
    if (output.size() < 5 || output.substr(output.size() - 5) != ".tinf")
        throw std::invalid_argument("--output must end in .tinf");
    const ModelFile file(path, quant::PrecisionMap::parse(precision));
    file.save(output);
    std::printf("%s: %.1f MB of weights\n", output.c_str(), file.weight_bytes() / 1e6);
    return 0;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// A model with its cache, tokenizer and sampler: everything needed to produce text.
class Session {
  public:
    Session(const std::string& dir, const BackendOptions& backend, const SamplingOptions& sampling)
        : tokenizer(ModelFile::tokenizer_path(dir)),
          backend_(make_backend(dir, backend)),
          sampler_(sampling),
          stop_{tokenizer.special("<|im_end|>"), tokenizer.special("<|endoftext|>")} {}

    // Streams a continuation of `sequence` to stdout and returns its text. Reuses whatever prefix
    // of the sequence is already in the KV cache, so a chat only processes its new messages.
    std::string reply(const std::vector<int32_t>& sequence, int64_t max_tokens) {
        const size_t limit = std::min(cached_.size(), sequence.size() - 1);
        const size_t shared =
            std::mismatch(cached_.begin(), cached_.begin() + limit, sequence.begin()).first -
            cached_.begin();
        cached_.resize(shared);
        backend_->truncate(static_cast<int64_t>(shared));

        std::vector<int32_t> pending(sequence.begin() + shared, sequence.end());
        std::string text;
        size_t printed = 0;
        int64_t generated = 0;
        double prefill = 0, decode = 0;
        const size_t prompt_tokens = pending.size();
        while (generated < max_tokens) {
            if (backend_->length() + static_cast<int64_t>(pending.size()) > backend_->capacity()) {
                std::fprintf(stderr, "\n[context is full: %lld tokens]",
                             static_cast<long long>(backend_->capacity()));
                break;
            }
            const auto start = std::chrono::steady_clock::now();
            const std::vector<float> logits = backend_->forward(pending, 1);
            (generated ? decode : prefill) += seconds_since(start);
            cached_.insert(cached_.end(), pending.begin(), pending.end());

            const int32_t token = sampler_.sample(logits);
            ++generated;
            if (token == stop_[0] || token == stop_[1]) break;
            text += tokenizer.token_bytes(token);
            // A token may end in the middle of a character; print only whole ones.
            const size_t whole = unicode::complete_utf8_prefix(text);
            std::fwrite(text.data() + printed, 1, whole - printed, stdout);
            std::fflush(stdout);
            printed = whole;
            pending = {token};
        }
        std::printf("\n");
        std::fflush(stdout);
        std::fprintf(stderr, "[prefill %zu tokens, %.1f tok/s | decode %lld tokens, %.1f tok/s]\n",
                     prompt_tokens, prompt_tokens / std::max(prefill, 1e-9),
                     static_cast<long long>(std::max<int64_t>(generated - 1, 0)),
                     generated > 1 ? (generated - 1) / decode : 0.0);
        return text;
    }

    const Tokenizer tokenizer;

  private:
    std::unique_ptr<Backend> backend_;
    std::vector<int32_t> cached_;  // the tokens whose keys and values are in the KV cache
    Sampler sampler_;
    int32_t stop_[2];
};

BackendOptions backend_options(Options& options) {
    BackendOptions b;
    b.kind = options.text("backend", b.kind);
    b.precision = options.text("precision", b.precision);
    b.context = options.count("context", b.context);
    b.threads = static_cast<int>(options.count("threads", b.threads));
    return b;
}

Session make_session(Options& options, SamplingOptions defaults) {
    const std::string dir = options.text("model", kDefaultModel);
    const BackendOptions backend = backend_options(options);
    defaults.temperature = static_cast<float>(options.number("temperature", defaults.temperature));
    defaults.top_k = static_cast<int>(options.count("top-k", defaults.top_k));
    defaults.top_p = static_cast<float>(options.number("top-p", defaults.top_p));
    defaults.seed = static_cast<uint64_t>(options.count("seed", 0));
    options.reject_unknown();
    return Session(dir, backend, defaults);
}

int generate(Options& options) {
    const std::string prompt = options.text("prompt", "");
    const int64_t max_tokens = options.count("max-tokens", 256);
    if (prompt.empty()) throw std::invalid_argument("generate needs --prompt");
    Session session = make_session(options, {});
    std::fputs(prompt.c_str(), stdout);
    session.reply(session.tokenizer.encode(prompt), max_tokens);
    return 0;
}

int bench(Options& options) {
    const std::string dir = options.text("model", kDefaultModel);
    BenchOptions b;
    b.prompt_tokens = options.count("prompt-tokens", b.prompt_tokens);
    b.generate = options.count("generate", b.generate);
    b.warmup = options.count("warmup", b.warmup);
    b.runs = options.count("runs", b.runs);
    BackendOptions backend = backend_options(options);
    options.reject_unknown();
    backend.context = b.prompt_tokens + b.generate;
    run_bench(dir, backend, b);
    return 0;
}

int profile(Options& options) {
    const std::string model = options.text("model", kDefaultModel);
    const std::string precision = options.text("precision", "bf16");
    const int64_t context = options.count("context", 128), tokens = options.count("tokens", 1);
    options.reject_unknown();
    const auto file =
        std::make_shared<const ModelFile>(model, quant::PrecisionMap::parse(precision));
    std::string separator = "{";
    for (const auto& [kernel, seconds] : profile_metal(file, context, tokens, 20)) {
        std::printf("%s\"%s\": %.3e", separator.c_str(), kernel.c_str(), seconds);
        separator = ", ";
    }
    std::printf("}\n");
    return 0;
}

int bandwidth(Options& options) {
    const std::string model = options.text("model", kDefaultModel);
    options.reject_unknown();
    std::printf("{\"read_gbps\": %.1f}\n",
                metal_read_bandwidth(std::make_shared<const ModelFile>(model)) / 1e9);
    return 0;
}

int perplexity(Options& options) {
    const std::string model = options.text("model", kDefaultModel);
    const std::string text = options.text("text", "");
    PerplexityOptions p;
    p.window = options.count("window", p.window);
    p.first_window = options.count("first-window", p.first_window);
    p.max_windows = options.count("max-windows", p.max_windows);
    BackendOptions backend = backend_options(options);
    options.reject_unknown();
    if (text.empty()) throw std::invalid_argument("perplexity needs --text");
    run_perplexity(model, backend, text, p);
    return 0;
}

int choice(Options& options) {
    const std::string model = options.text("model", kDefaultModel);
    const std::string questions = options.text("questions", "");
    BackendOptions backend = backend_options(options);
    options.reject_unknown();
    if (questions.empty()) throw std::invalid_argument("choice needs --questions");
    run_choice(model, backend, questions);
    return 0;
}

int chat(Options& options) {
    const int64_t max_tokens = options.count("max-tokens", 256);
    std::vector<ChatMessage> messages;
    if (const std::string system = options.text("system", ""); !system.empty())
        messages.push_back({"system", system});
    Session session = make_session(options, {0.7f, 20, 0.8f, 0});  // Qwen's recommended sampling

    std::fprintf(stderr, "Type a message; Ctrl-D ends the chat.\n");
    std::string line;
    while (std::fputs("> ", stderr), std::getline(std::cin, line)) {
        if (line.empty()) continue;
        messages.push_back({"user", line});
        messages.push_back(
            {"assistant", session.reply(encode_chat(session.tokenizer, messages), max_tokens)});
    }
    std::fprintf(stderr, "\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::map<std::string, std::function<int(Options&)>> commands = {
        {"info", info},           {"generate", generate},     {"chat", chat},
        {"bench", bench},         {"quantize", quantize},     {"profile", profile},
        {"bandwidth", bandwidth}, {"perplexity", perplexity}, {"choice", choice}};
    const auto command = commands.find(argc > 1 ? argv[1] : "");
    if (command == commands.end()) {
        std::fputs(kUsage, stderr);
        return 2;
    }
    try {
        Options options(argc, argv, 2);
        return command->second(options);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
