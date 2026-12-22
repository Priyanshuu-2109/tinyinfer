#include <cstdio>
#include <exception>
#include <string>

#include "model/config.h"
#include "model/safetensors.h"
#include "model/weights.h"

namespace {

int info(const std::string& model_dir) {
    using namespace tinyinfer;
    const ModelConfig c = load_config(model_dir + "/config.json");
    const SafeTensors file(model_dir + "/model.safetensors");
    const ModelWeights w = bind_weights(c, file);

    size_t weight_bytes = 0;
    for (const auto& [name, tensor] : file.tensors()) weight_bytes += tensor.nbytes;

    const auto row = [](const char* label, int64_t value) {
        std::printf("  %-18s %lld\n", label, static_cast<long long>(value));
    };
    std::printf("%s (%s)\n", model_dir.c_str(), c.model_type.c_str());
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
    row("parameters", count_parameters(file));
    std::printf("  %-18s %.1f MB (embeddings stored as %s)\n", "weights", weight_bytes / 1e6,
                dtype_name(w.embed_tokens.dtype));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || std::string(argv[1]) != "info") {
        std::fprintf(stderr, "usage: tinyinfer info <model-dir>\n");
        return 2;
    }
    try {
        return info(argv[2]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
