// Compares the engine with the HuggingFace FP32 dump (tools/reference/dump.py), one stage at a
// time.
//
//   compare_reference <stage> <model-dir> <reference-dir> <prompt>...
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
#include "runtime/forward.h"

namespace {

using tinyinfer::Model;

// Limits for the worst single position of a tensor. FP32 rounding gives about 1e-7 to 3e-5 here.
// Deliberately planted mistakes (RoPE pairing, KV head mapping, missing bias, swapped gate/up, wrong
// RMSNorm eps) gave 6e-2 or more in the attention and MLP stages.
constexpr double kMaxRelativeError = 1e-4;
constexpr double kMinCosine = 1.0 - 1e-6;

struct Context {
    const Model& model;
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
    for (int64_t l = 0; l < c.model.config().num_layers; ++l)
        c.check(layer_name(l, "attn_out"), c.model.attention(l, layer_input(c, l)),
                c.model.config().hidden_size);
}

void mlp(Context& c) {
    for (int64_t l = 0; l < c.model.config().num_layers; ++l)
        c.check(layer_name(l, "mlp_out"), c.model.mlp(l, c.reference(layer_name(l, "attn_resid"))),
                c.model.config().hidden_size);
}

const std::map<std::string, std::function<void(Context&)>> kStages = {
    {"embed_norm", embed_norm},
    {"attention", attention},
    {"mlp", mlp},
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5 || !kStages.count(argv[1])) {
        std::fprintf(stderr,
                     "usage: %s <stage> <model-dir> <reference-dir> <prompt>...\nstages:", argv[0]);
        for (const auto& [name, stage] : kStages) std::fprintf(stderr, " %s", name.c_str());
        std::fprintf(stderr, "\n");
        return 2;
    }
    const std::string stage = argv[1], model_dir = argv[2], reference_dir = argv[3];
    if (!std::filesystem::exists(model_dir + "/model.safetensors") ||
        !std::filesystem::exists(reference_dir + "/manifest.json")) {
        std::fprintf(stderr, "skipped: model or reference dump not found\n");
        return 4;
    }
    try {
        const Model model(model_dir);
        bool ok = true;
        std::printf("prompt,tensor,max_relative_error,max_cosine_distance,max_abs_error\n");
        for (int i = 4; i < argc; ++i) {
            Context c{model, argv[i], reference_dir + "/" + argv[i] + "/"};
            kStages.at(stage)(c);
            ok &= c.ok;
            std::fprintf(stderr, "%s %s: %s", stage.c_str(), c.prompt.c_str(),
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
