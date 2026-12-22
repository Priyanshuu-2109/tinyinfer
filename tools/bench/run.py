"""The full speed benchmark: engines x formats x context lengths. Writes results/bench.json.

Conditions (see README): on mains power, other apps closed. Each configuration does 3 warm-up runs and 10
measured ones, except the CPU backend at 1,024 tokens and more, where 5 measured runs keep the time down.
Configurations of the two engines alternate, so slow drifts such as heating affect both.
"""

import json
import subprocess

from common import PEAK_GBPS, ROOT, SAFETENSORS_DIR, engine, environment, save, sh, summary

CONTEXTS = (128, 512, 1024, 2048)
GENERATE = 128
FORMATS = {"bf16": 2.0, "q8": 34 / 32, "q4": 18 / 32}  # bytes per weight
LLAMA = ROOT / "third_party/llama.cpp"
CONFIG = json.loads((SAFETENSORS_DIR / "config.json").read_text())


def matrix_weights():
    c = CONFIG
    h, f = c["hidden_size"], c["intermediate_size"]
    kv = h // c["num_attention_heads"] * c["num_key_value_heads"]
    return c["vocab_size"] * h + c["num_hidden_layers"] * (2 * h * h + 2 * kv * h + 3 * h * f)


def bytes_per_token(fmt, context):
    """Memory a decode step must read: every weight once, and the KV cache (FP32 in our engine).

    The cache grows while generating, so this uses its average length over the run.
    """
    c = CONFIG
    kv_values = 2 * c["num_hidden_layers"] * c["num_key_value_heads"] * (c["hidden_size"] // c["num_attention_heads"])
    return matrix_weights() * FORMATS[fmt] + kv_values * 4 * (context + GENERATE / 2)


def tinyinfer(backend, fmt, context):
    runs = 5 if backend == "cpu" and context >= 1024 else 10
    r = engine("bench", backend=backend, precision=fmt, prompt_tokens=context, generate=GENERATE, warmup=3, runs=runs)
    return {"prefill": summary(r["prefill_tok_s"]), "decode": summary(r["decode_tok_s"]), "peak_rss_bytes": r["peak_rss_bytes"]}


def llama(fmt, context):
    """llama-bench: prefill alone, then decode after a prompt of the same length. It warms up by itself."""
    command = [LLAMA / "build/bin/llama-bench", "-m", SAFETENSORS_DIR / f"llama-{fmt}.gguf", "-ngl", "99",
               "-p", context, "-n", 0, "-pg", f"{context},{GENERATE}", "-r", 10, "-o", "json"]
    rows = json.loads(sh(*command))
    prefill = next(r for r in rows if r["n_gen"] == 0)
    both = next(r for r in rows if r["n_gen"] == GENERATE)
    # -pg times prompt and generation together; subtracting the median prefill leaves the decode time.
    prefill_seconds = context / summary(prefill["samples_ts"])["median"]
    totals = [(context + GENERATE) / ts for ts in both["samples_ts"]]
    return {"prefill": summary(prefill["samples_ts"]), "decode": summary([GENERATE / (t - prefill_seconds) for t in totals]),
            "command": " ".join(str(a).replace(str(ROOT) + "/", "") for a in command)}


def main():
    rows = []
    for context in CONTEXTS:
        for fmt in FORMATS:
            for name in ("metal", "llama.cpp", "cpu"):
                r = llama(fmt, context) if name == "llama.cpp" else tinyinfer(name, fmt, context)
                row = {"engine": name, "format": fmt, "context": context, **r}
                if name != "llama.cpp":
                    row["bytes_per_token"] = bytes_per_token(fmt, context)
                    row["achieved_gbps"] = row["bytes_per_token"] * r["decode"]["median"] / 1e9
                    row["utilisation"] = row["achieved_gbps"] / PEAK_GBPS
                rows.append(row)
                print(f"{context:5d} {fmt:5s} {name:10s} prefill {r['prefill']['median']:7.0f}  decode {r['decode']['median']:6.1f}"
                      + (f"  {row['utilisation']:.0%}" if "utilisation" in row else ""), flush=True)
    save("bench.json", {
        "environment": environment(),
        "generated_tokens": GENERATE,
        "llama_cpp_commit": sh("git", "-C", LLAMA, "rev-parse", "HEAD").strip(),
        "gpu_read_bandwidth_gbps": engine("bandwidth")["read_gbps"],
        "matrix_weights": matrix_weights(),
        "profile_seconds": {f: engine("profile", precision=f, context=512) for f in FORMATS},
        "rows": rows,
    })


if __name__ == "__main__":
    main()
