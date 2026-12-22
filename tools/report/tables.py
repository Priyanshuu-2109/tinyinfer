"""Fill the result tables in the documents from results/, so that no number is copied by hand.

A table named `quality` goes between the lines `<!-- table:quality -->` and `<!-- end table -->`.
With --check, nothing is written and the exit status says whether every table is up to date.
"""

import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from common import RESULTS, ROOT, SAFETENSORS_DIR  # noqa: E402

EMBEDDING = "model.embed_tokens.weight"
BYTES = {"bf16": 2, "q8": 1.0625, "q4": 0.5625, "q4a": 0.59375}  # per weight, see quant/quantize.h
LABELS = {"bf16": "BF16", "q8": "INT8", "q4": "INT4 symmetric", "q4a": "INT4 asymmetric"}


def load(name):
    return json.loads((RESULTS / name).read_text())


def label(config):
    layers, _, head = config.partition(", head ")
    return LABELS[layers] + (f", head in {LABELS[head].split()[0]}" if head else "")


def megabytes(config):
    """Size of the weights when all matrices use one format and the embedding / output head another."""
    layers, _, head = config.partition(", head ")
    with (SAFETENSORS_DIR / "model.safetensors").open("rb") as file:
        header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
    total = 0
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        fmt = "bf16" if len(tensor["shape"]) == 1 else (head or layers) if name == EMBEDDING else layers
        total += math.prod(tensor["shape"]) * BYTES[fmt]
    return total / 1e6


def markdown(header, rows):
    align = ["---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, align, *rows])


def quality():
    data, hf = load("quality.json"), load("quality_hf.json")
    rows = [["HuggingFace, FP32", "", f"{hf['perplexity']:.3f}", "", f"{hf['accuracy']:.1%}"]]
    base = data["tinyinfer"]["bf16"]["perplexity"]
    for config, r in data["tinyinfer"].items():
        rows.append([label(config), f"{megabytes(config):.0f}", f"{r['perplexity']:.3f}",
                     f"{r['perplexity'] - base:+.3f}", f"{r['accuracy']:.1%}"])  # fmt: skip
    return markdown(["Weights", "Size (MB)", "Perplexity", "vs BF16", "ARC-Easy"], rows)


def quality_llama():
    data = load("quality.json")
    rows = [[LABELS[f], f"{data['tinyinfer'][f]['perplexity']:.4f}", f"{p:.4f}"] for f, p in data["llama.cpp"].items()]
    return markdown(["Format", "tinyinfer", "llama.cpp"], rows)


def significance():
    rows = []
    for r in load("quality_significance.json"):
        low, high = r["nll_interval_95"]
        rows.append([f"{label(r['a'])} → {label(r['b'])}", f"{r['nll_difference']:+.4f} ± {(high - low) / 2:.4f}",
                     str(r["only_a_right"]), str(r["only_b_right"]), f"{r['accuracy_p']:.2g}"])  # fmt: skip
    return markdown(["Change", "NLL per token", "Answers lost", "Answers gained", "p (accuracy)"], rows)


def timeline():
    rows, before = [], None
    for s in load("kernel_timeline.json")["steps"]:
        speed = {m: {f: s[f][m]["median"] for f in ("bf16", "q8", "q4")} for m in ("decode", "prefill")}
        change = [f"{speed[m]['q4'] / before[m]['q4'] - 1:+.1%}" if before else "" for m in speed]
        rows.append([f"{s['step']} {s['name']}", *(f"{v:.1f}" for v in speed["decode"].values()), change[0],
                     f"{speed['prefill']['q4']:.0f}", change[1]])  # fmt: skip
        before = speed
    return markdown(["Step", "Decode BF16", "INT8", "INT4", "Change", "Prefill INT4", "Change"], rows)


def experiments():
    variants = {n: v["q4"] for n, v in load("kernel_experiments.json")["variants"].items()}
    base = variants["current"]
    rows = []
    for name, v in variants.items():
        cells = []
        for m in ("decode", "prefill"):
            cells += [f"{v[m]['median']:.1f}", f"{v[m]['median'] / base[m]['median'] - 1:+.1%}" if v is not base else ""]
        rows.append([name, *cells])
    return markdown(["Variant", "Decode", "Change", "Prefill", "Change"], rows)


def profile():
    """GPU time per kernel for one INT4 decode step, and the bandwidth of each matrix product."""
    data = load("bench.json")
    seconds = data["profile_seconds"]["q4"]
    layers = json.loads((SAFETENSORS_DIR / "config.json").read_text())["num_hidden_layers"]
    uses = {"896x896": ("Q and output projections", 2 * layers), "128x896": ("K and V projections", 2 * layers),
            "4864x896": ("gate and up projections", 2 * layers), "896x4864": ("down projections", layers),
            "151936x896": ("output head", 1)}  # fmt: skip
    kernels = {k: s for k, s in seconds.items() if not k.startswith("(")}
    rows = []
    for name, s in sorted(kernels.items(), key=lambda item: -item[1]):
        text, bandwidth = f"`{name}`", ""
        if " " in name:
            what, count = uses[name.split()[1]]
            text = f"{text}: {what}"
            bandwidth = f"{math.prod(map(int, name.split()[1].split('x'))) * count * BYTES['q4'] / s / 1e9:.0f}"
        rows.append([text, f"{s * 1e3:.2f}", bandwidth])
    rows.append(["Sum, every kernel run alone", f"{sum(kernels.values()) * 1e3:.2f}", ""])
    rows.append(["Real step, GPU time", f"{seconds['(GPU time)'] * 1e3:.2f}", ""])
    rows.append(["Real step, wall time", f"{seconds['(wall time)'] * 1e3:.2f}", ""])
    return markdown(["Kernel", "ms per token", "Weights read (GB/s)"], rows)


ENGINE_LABELS = {"metal": "tinyinfer, Metal", "llama.cpp": "llama.cpp, Metal", "cpu": "tinyinfer, CPU"}


def speeds(context=512):
    return {(r["engine"], r["format"]): r for r in load("bench.json")["rows"] if r["context"] == context}


def results():
    """The README's main table."""
    quality_data, rows = load("quality.json"), []
    for (engine, fmt), r in sorted(speeds().items(), key=lambda i: list(ENGINE_LABELS).index(i[0][0])):
        ppl = quality_data["llama.cpp"][fmt] if engine == "llama.cpp" else quality_data["tinyinfer"][fmt]["perplexity"]
        rows.append([f"{ENGINE_LABELS[engine]}, {LABELS[fmt].split()[0]}", f"{r['decode']['median']:.0f}",
                     f"{r['prefill']['median']:.0f}", f"{r['utilisation']:.0%}" if "utilisation" in r else "",
                     f"{ppl:.2f}", f"{r['peak_rss_bytes'] / 1e6:.0f}" if "peak_rss_bytes" in r else ""])  # fmt: skip
    return markdown(["Engine and weights", "Decode (tok/s)", "Prefill (tok/s)", "Peak bandwidth used", "Perplexity",
                     "Memory (MB)"], rows)  # fmt: skip


def contexts():
    data = {(r["engine"], r["format"], r["context"]): r for r in load("bench.json")["rows"]}
    lengths = sorted({c for _, _, c in data})
    rows = []
    for metric in ("decode", "prefill"):
        for engine, name in ENGINE_LABELS.items():
            for fmt in ("bf16", "q8", "q4"):
                rows.append([f"{metric}: {name}, {LABELS[fmt].split()[0]}",
                             *(f"{data[engine, fmt, c][metric]['median']:.0f}" for c in lengths)])  # fmt: skip
    return markdown(["Tokens/s after a prompt of", *(str(c) for c in lengths)], rows)


def ratio():
    data = {(r["engine"], r["format"], r["context"]): r for r in load("bench.json")["rows"]}
    lengths = sorted({c for _, _, c in data})
    rows = [[f"{metric}, {LABELS[fmt].split()[0]}",
             *(f"{data['metal', fmt, c][metric]['median'] / data['llama.cpp', fmt, c][metric]['median']:.2f}×" for c in lengths)]
            for metric in ("decode", "prefill") for fmt in ("bf16", "q8", "q4")]  # fmt: skip
    return markdown(["tinyinfer / llama.cpp", *(str(c) for c in lengths)], rows)


def ceiling():
    """Theoretical and achieved decode speed after a 512-token prompt."""
    data = load("bench.json")
    peak, rows = data["environment"]["peak_memory_gbps"], []
    for fmt in ("bf16", "q8", "q4"):
        r = speeds()["metal", fmt]
        rows.append([LABELS[fmt].split()[0], f"{r['bytes_per_token'] / 1e6:.0f}", f"{peak * 1e9 / r['bytes_per_token']:.0f}",
                     f"{r['decode']['median']:.0f}", f"{r['achieved_gbps']:.0f}", f"{r['utilisation']:.0%}"])  # fmt: skip
    return markdown(["Weights", "MB read per token", "Ceiling (tok/s)", "Measured (tok/s)", "GB/s", "Of peak"], rows)


def sensitivity():
    rows = [[f"`{kind}`" if t["tensors"] > 1 else kind, str(t["tensors"]), f"{t['share_of_parameters']:.1%}",
             f"{t['share_of_loss']:.1%}", f"{t['share_of_loss'] / t['share_of_parameters']:.1f}×"]
            for kind, t in load("research/analysis.json")["sensitivity"]["by_type"].items()]  # fmt: skip
    return markdown(["Tensor type", "Tensors", "Share of weights", "Share of INT4 loss", "Loss per weight vs average"], rows)


def proxies():
    rows = [[c["label"], f"{c['spearman']:+.2f}", f"{c['ci95'][0]:+.2f} to {c['ci95'][1]:+.2f}"]
            for c in load("research/proxies.json")["correlation"].values()]  # fmt: skip
    return markdown(["Signal", "Rank correlation with measured loss", "95% interval"], rows)


def policies():
    rows = []
    for r in sorted(load("research/analysis.json")["policies"], key=lambda r: (r["policy"] != "uniform INT4", r["policy"], r["k"])):
        spread = (f"{r['recovered']:.0%} ({r['recovered_min']:.0%} to {r['recovered_max']:.0%})" if r["policy"] == "random"
                  else f"{r['recovered']:.0%} ± {r['recovered_margin_95']:.0%}")  # fmt: skip
        rows.append([r["policy"], str(r["k"]), f"{r['megabytes']:.1f}", f"{r['perplexity']:.3f}", spread,
                     f"{r['accuracy']:.1%}" if "accuracy" in r else "",
                     f"{r['decode_tok_s']:.0f}" if r.get("decode_tok_s") else ""])  # fmt: skip
    return markdown(["Policy", "Tensors in INT8", "Size (MB)", "Perplexity", "INT4 loss recovered", "ARC-Easy",
                     "Decode (tok/s)"], rows)  # fmt: skip


TABLES = {f.__name__: f for f in (quality, quality_llama, significance, timeline, experiments, profile, results, contexts,
                                  ratio, ceiling, sensitivity, proxies, policies)}  # fmt: skip


def main():
    check, stale = "--check" in sys.argv[1:], []
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = path.read_text()
        missing = set(re.findall(r"<!-- table:(\w+) -->", text)) - set(TABLES)
        assert not missing, f"{path.name}: unknown tables {missing}"
        new = re.sub(
            r"(<!-- table:(\w+) -->\n).*?(<!-- end table -->)",
            lambda m: f"{m[1]}{TABLES[m[2]]()}\n{m[3]}",
            text,
            flags=re.S,
        )
        if new != text:
            stale.append(path.relative_to(ROOT))
            if not check:
                path.write_text(new)
    print("out of date:" if check else "updated:", *(stale or ["nothing"]))
    return 1 if check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
