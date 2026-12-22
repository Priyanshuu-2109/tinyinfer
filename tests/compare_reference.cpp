// Compares the engine with the HuggingFace FP32 dump (tools/reference/dump.py), one stage at a
// time.
//
//   compare_reference <backend> <stage> <model-dir> <reference-dir> <prompt>...
//
// Module stages feed HuggingFace's own activations into one module, so an error there cannot come
// from an earlier part of the model.
//
// Prints one CSV row per compared tensor to stdout and a summary to stderr.
// Exit code: 0 pass, 1 fail, 2 usage, 4 files missing (ctest reports a skip).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>

#include "npy.h"
#include "runtime/backend.h"
#include "runtime/forward.h"

namespace {

using tinyinfer::Backend;
using tinyinfer::KVCache;
using tinyinfer::Model;

// Limits for the worst single position of a tensor. FP32 rounding gives about 1e-7 to 3e-5 here.
// Deliberately planted mistakes (RoPE pairing, KV head mapping, missing bias, swapped gate/up,
// wrong RMSNorm eps) gave 6e-2 or more in the attention and MLP stages.
constexpr double kMaxRelativeError = 1e-4;
constexpr double kMinCosine = 1.0 - 1e-6;

struct Context {
    Backend& backend;    // whole-model stages
    const Model& model;  // module stages: the CPU model behind the backend
    std::string prompt;
    std::string dir;  // reference files of this prompt
    bool ok = true;
    int compared = 0;
    double worst_relative = 0;
    double worst_cosine = 1;

    std::vector<float> reference(const std::string& name) const {
        return load_npy<float>(dir + name + ".npy", "<f4").data;
    }
    std::vector<int32_t> reference_tokens(const std::string& name) const {
        return load_npy<int32_t>(dir + name + ".npy", "<i4").data;
    }

    // Judges each row (position) separately: some positions hold values near 1,700, which would
    // hide an error at another position if the tensor were judged as a whole.
    void check(const std::string& name, const std::vector<float>& ours, int64_t width) {
        const std::vector<float> ref = reference(name);
        if (ours.size() != ref.size()) throw std::runtime_error(name + ": size mismatch");
        double max_abs = 0, max_relative = 0, min_cosine = 1;
        for (size_t row = 0; row < ref.size(); row += width) {
            double diff2 = 0, ours2 = 0, ref2 = 0, product = 0;
            for (size_t i = row; i < row + width; ++i) {
                const double a = ours[i], b = ref[i];
                max_abs = std::max(max_abs, std::fabs(a - b));
                diff2 += (a - b) * (a - b);
                ours2 += a * a;
                ref2 += b * b;
                product += a * b;
            }
            if (!std::isfinite(ours2) || ours2 == 0 || ref2 == 0)
                throw std::runtime_error(name + ": non-finite or all-zero row");
            max_relative = std::max(max_relative, std::sqrt(diff2 / ref2));
            min_cosine = std::min(min_cosine, product / std::sqrt(ours2 * ref2));
        }
        std::printf("%s,%s,%.3e,%.3e,%.3e\n", prompt.c_str(), name.c_str(), max_relative,
                    1 - min_cosine, max_abs);
        ++compared;
        worst_relative = std::max(worst_relative, max_relative);
        worst_cosine = std::min(worst_cosine, min_cosine);
        ok &= max_relative < kMaxRelativeError && min_cosine > kMinCosine;
    }
};

std::string layer_name(int64_t layer, const char* suffix) {
    char name[48];
    std::snprintf(name, sizeof(name), "layer_%02d_%s", static_cast<int>(layer), suffix);
    return name;
}

// Token embedding, and the final RMSNorm applied to HuggingFace's last residual stream.
void embed_norm(Context& c) {
    const int64_t H = c.model.config().hidden_size;
    const std::vector<float> x = c.model.embed(c.reference_tokens("tokens"));
    c.check("embed", x, H);
    c.ok &= x == c.reference("embed");  // a table lookup must be exact
    const std::string last = layer_name(c.model.config().num_layers - 1, "mlp_resid");
    c.check("final_norm", c.model.final_norm(c.reference(last)), H);
}

// The residual stream entering a layer, from the reference.
std::vector<float> layer_input(const Context& c, int64_t layer) {
    return c.reference(layer == 0 ? "embed" : layer_name(layer - 1, "mlp_resid"));
}

void attention(Context& c) {
    const auto attend = [&](int64_t layer, const std::vector<float>& x) {
        KVCache cache(c.model.config(), x.size() / c.model.config().hidden_size);
        return c.model.attention(layer, x, cache);
    };
    for (int64_t l = 0; l < c.model.config().num_layers; ++l)
        c.check(layer_name(l, "attn_out"), attend(l, layer_input(c, l)),
                c.model.config().hidden_size);
}

void mlp(Context& c) {
    for (int64_t l = 0; l < c.model.config().num_layers; ++l)
        c.check(layer_name(l, "mlp_out"), c.model.mlp(l, c.reference(layer_name(l, "attn_resid"))),
                c.model.config().hidden_size);
}

// The two largest entries of a row of logits.
struct Top2 {
    int32_t first, second;
    float margin;  // logit(first) - logit(second)
};

Top2 top2(const float* row, int64_t n) {
    int64_t first = 0, second = 1;
    if (row[second] > row[first]) std::swap(first, second);
    for (int64_t i = 2; i < n; ++i) {
        if (row[i] > row[first]) {
            second = first;
            first = i;
        } else if (row[i] > row[second]) {
            second = i;
        }
    }
    return {static_cast<int32_t>(first), static_cast<int32_t>(second), row[first] - row[second]};
}

// When HuggingFace's two best logits are closer than this, FP32 rounding alone can swap them. Logit
// errors here are below 1e-3, so the difference of two logits is off by less than 2e-3.
constexpr float kTieMargin = 2e-3f;

// Compares one chosen token with HuggingFace's. The runner-up is accepted, and reported, only at a
// near-tie.
bool same_token(const Context& c, const char* what, int64_t index, int32_t ours, const Top2& hf) {
    if (ours == hf.first) return true;
    const bool tie = ours == hf.second && hf.margin < kTieMargin;
    std::fprintf(stderr, "%s: %s %lld: ours %d, HF %d (runner-up %d, top-2 margin %.4g): %s\n",
                 c.prompt.c_str(), what, static_cast<long long>(index), ours, hf.first, hf.second,
                 hf.margin, tie ? "near-tie, accepted" : "MISMATCH");
    return tie;
}

// The whole forward pass, where errors accumulate from layer to layer.
void stack(Context& c) {
    const auto& config = c.model.config();
    const std::vector<int32_t> tokens = c.reference_tokens("tokens");
    KVCache cache(config, tokens.size());
    const std::vector<float> hidden =
        c.model.forward(tokens, cache, [&](const std::string& name, const std::vector<float>& x) {
            c.check(name, x, config.hidden_size);
        });
    c.ok &= c.compared == 4 * config.num_layers + 2;  // every activation was reported
}

// Logits of every prompt position from the backend.
void logits(Context& c) {
    const int64_t V = c.model.config().vocab_size;
    const std::vector<int32_t> tokens = c.reference_tokens("tokens");
    c.backend.truncate(0);
    const std::vector<float> ours = c.backend.forward(tokens, tokens.size());
    const std::vector<float> reference = c.reference("logits");
    c.check("logits", ours, V);
    for (size_t t = 0; t < tokens.size(); ++t)
        c.ok &= same_token(c, "top-1 at position", t, top2(&ours[t * V], V).first,
                           top2(&reference[t * V], V));
}

// HuggingFace's greedy continuation, with the runner-up and top-2 margin at each step.
std::vector<Top2> reference_greedy(const Context& c) {
    const auto first = c.reference_tokens("greedy"), second = c.reference_tokens("greedy_second");
    const auto margin = c.reference("greedy_margin");
    std::vector<Top2> steps;
    for (size_t i = 0; i < first.size(); ++i) steps.push_back({first[i], second[i], margin[i]});
    return steps;
}

// Fast check of greedy generation: one pass over prompt + HuggingFace's continuation, requiring the
// argmax at each position to be the next token. Position t depends only on tokens <= t (exactly,
// see test_forward.cpp), so by induction this implies that token-by-token generation gives the same
// text.
void greedy_replay(Context& c) {
    const int64_t V = c.model.config().vocab_size;
    const std::vector<Top2> expected = reference_greedy(c);
    std::vector<int32_t> sequence = c.reference_tokens("tokens");
    for (size_t i = 0; i + 1 < expected.size(); ++i) sequence.push_back(expected[i].first);

    c.backend.truncate(0);
    const std::vector<float> logits = c.backend.forward(sequence, expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        c.ok &= same_token(c, "greedy token", i, top2(&logits[i * V], V).first, expected[i]);
}

// The real thing: generate token by token, either with the KV cache or recomputing the whole
// sequence at every step (slow). Both must give HuggingFace's tokens, and so the same as each
// other. Stops at the first divergence, since everything after it would differ anyway.
void generate(Context& c, bool cached) {
    const int64_t V = c.model.config().vocab_size;
    const std::vector<Top2> expected = reference_greedy(c);
    std::vector<int32_t> sequence = c.reference_tokens("tokens");
    std::vector<int32_t> pending = sequence;  // not in the cache yet
    c.backend.truncate(0);
    size_t matched = 0;
    for (; matched < expected.size(); ++matched) {
        if (!cached) c.backend.truncate(0);
        const std::vector<float> logits = c.backend.forward(cached ? pending : sequence, 1);
        const int32_t token = top2(logits.data(), V).first;
        if (!same_token(c, "first divergence at token", matched, token, expected[matched])) break;
        pending = {expected[matched].first};  // equal to ours, except after a near-tie
        sequence.push_back(pending[0]);
    }
    c.ok &= matched == expected.size();
    std::fprintf(stderr, "%s: %zu/%zu generated tokens match\n", c.prompt.c_str(), matched,
                 expected.size());
}

const std::map<std::string, std::function<void(Context&)>> kStages = {
    {"embed_norm", embed_norm},
    {"attention", attention},
    {"mlp", mlp},
    {"stack", stack},
    {"logits", logits},
    {"greedy_replay", greedy_replay},
    {"generate", [](Context& c) { generate(c, true); }},
    {"generate_uncached", [](Context& c) { generate(c, false); }},
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6 || !kStages.count(argv[2])) {
        std::fprintf(stderr,
                     "usage: %s <backend> <stage> <model-dir> <reference-dir> <prompt>...\nstages:",
                     argv[0]);
        for (const auto& [name, stage] : kStages) std::fprintf(stderr, " %s", name.c_str());
        std::fprintf(stderr, "\n");
        return 2;
    }
    const std::string kind = argv[1], stage = argv[2], model_dir = argv[3], reference_dir = argv[4];
    if (!std::filesystem::exists(model_dir + "/model.safetensors") ||
        !std::filesystem::exists(reference_dir + "/manifest.json")) {
        std::fprintf(stderr, "skipped: model or reference dump not found\n");
        return 4;
    }
    try {
        tinyinfer::BackendOptions options;
        options.kind = kind;
        options.context = 1024;
        const auto backend = tinyinfer::make_backend(model_dir, options);
        const Model model(std::make_shared<const tinyinfer::ModelFile>(model_dir),
                          {kind == "reference", 0});
        bool ok = true;
        std::printf("prompt,tensor,max_relative_error,max_cosine_distance,max_abs_error\n");
        for (int i = 5; i < argc; ++i) {
            Context c{*backend, model, argv[i], reference_dir + "/" + argv[i] + "/"};
            kStages.at(stage)(c);
            ok &= c.ok;
            std::fprintf(stderr, "%s %s %s: %s", kind.c_str(), stage.c_str(), c.prompt.c_str(),
                         c.ok ? "PASS" : "FAIL");
            if (c.compared)
                std::fprintf(stderr, " (%d tensors, worst relative %.1e, worst 1-cosine %.1e)",
                             c.compared, c.worst_relative, 1 - c.worst_cosine);
            std::fprintf(stderr, "\n");
        }
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
