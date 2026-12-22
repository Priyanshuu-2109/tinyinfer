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


TABLES = {f.__name__: f for f in (quality, quality_llama, significance)}


def main():
    check, stale = "--check" in sys.argv[1:], []
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = path.read_text()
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
