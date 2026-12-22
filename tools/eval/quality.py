"""Quality of every weight format: WikiText-2 perplexity and ARC-Easy accuracy, on the Metal backend.

Also runs llama.cpp's perplexity tool on its closest formats, if tools/bench/setup_llama_cpp.sh was run.
Writes results/quality.json.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/bench"))
from common import SAFETENSORS_DIR, engine, environment, save  # noqa: E402

EMBEDDING = "model.embed_tokens.weight"
# name -> (format of all matrices, format of the embedding / output head)
CONFIGS = {
    "bf16": ("bf16", "bf16"),
    "q8": ("q8", "q8"),
    "q4": ("q4", "q4"),
    "q4a": ("q4a", "q4a"),
    "q8, head bf16": ("q8", "bf16"),
    "q4, head q8": ("q4", "q8"),
    "q4, head bf16": ("q4", "bf16"),
    "q4a, head q8": ("q4a", "q8"),
    "bf16, head q8": ("bf16", "q8"),
    "bf16, head q4": ("bf16", "q4"),
}
TEXT = ROOT / "data/wikitext2_test.txt"


def llama(fmt):
    out = subprocess.run(
        [ROOT / "third_party/llama.cpp/build/bin/llama-perplexity", "-m", SAFETENSORS_DIR / f"llama-{fmt}.gguf",
         "-f", TEXT, "-c", "1024", "-b", "1024", "-ngl", "99"],
        check=True, capture_output=True, text=True)
    return float(re.search(r"Final estimate: PPL = ([\d.]+)", out.stdout + out.stderr)[1])


def main():
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (default, head) in CONFIGS.items():
            path = Path(tmp) / "map.json"
            path.write_text(json.dumps({"default": default, "tensors": {EMBEDDING: head}}))
            ppl = engine("perplexity", precision=path, text=TEXT)
            arc = engine("choice", precision=path, questions=ROOT / "data/arc_easy.json")
            rows[name] = {"perplexity": ppl["perplexity"], "mean_nll": ppl["mean_nll"], "window_nll": ppl["window_nll"],
                          "accuracy": arc["accuracy"], "correct": arc["correct"], "questions": arc["questions"],
                          "answers": arc["answers"]}
            print(f"{name:15s} perplexity {ppl['perplexity']:.4f}  accuracy {arc['accuracy']:.4f}  ({ppl['seconds']:.0f} s)", flush=True)
    result = {"environment": environment(), "window": 1024, "tinyinfer": rows}
    if (SAFETENSORS_DIR / "llama-q4.gguf").exists():
        result["llama.cpp"] = {fmt: llama(fmt) for fmt in ("bf16", "q8", "q4")}
        print(result["llama.cpp"])
    save("quality.json", result)


if __name__ == "__main__":
    main()
