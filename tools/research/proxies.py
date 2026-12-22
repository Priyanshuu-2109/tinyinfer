"""Step 2: cheap signals for every tensor, and how well each predicts the measured sensitivity.

Weight signals need only the weights; activation signals also need one forward pass over a little
calibration text. The INT4 weights are read from a file written by the engine, so they are exactly the
ones whose effect was measured. Writes results/research/proxies.json.
"""

import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from common_research import CALIBRATION, EMBEDDING, RESULTS, SAFETENSORS_DIR, all_tensors, environment, save
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import TINYINFER

TOKENS = 1024
LABELS = {
    "parameters": "Tensor size",
    "weight_mse": "Weight MSE",
    "weight_relative_error": "Weight relative error",
    "outlier_fraction": "Outlier weights (> 4 sigma)",
    "output_relative_error": "Output relative error",
    "output_rms_error": "Output absolute error",
}


def read_q4(path):
    """Yield (name, FP32 weights) of every Q4 matrix in a .tinf file (format: src/quant/quantize.h)."""
    data = np.memmap(path, np.uint8, "r")
    header = json.loads(bytes(data[16 : 16 + struct.unpack("<Q", bytes(data[8:16]))[0]]))
    for name, t in header["tensors"].items():
        if t["dtype"] != "Q4":
            continue
        rows, cols = t["shape"]
        blocks = rows * cols // 32
        codes = data[t["offset"] : t["offset"] + blocks * 16].reshape(blocks, 16)
        start = t["offset"] + blocks * 16
        scales = np.frombuffer(bytes(data[start : start + blocks * 2]), np.float16).astype(np.float32)
        q = np.concatenate([codes & 15, codes >> 4], axis=1).astype(np.float32) - 8
        yield name, (q * scales[:, None]).reshape(rows, cols)


def ranks(x):
    """Ranks with ties averaged."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    return (last - (counts - 1) / 2)[inverse]


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def bootstrap(a, b, rounds=2000):
    rng = np.random.default_rng(0)
    values = [spearman(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(rounds))]
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


@torch.inference_mode()
def main():
    tokenizer = AutoTokenizer.from_pretrained(SAFETENSORS_DIR)
    model = AutoModelForCausalLM.from_pretrained(SAFETENSORS_DIR, dtype=torch.float32).eval()
    ids = tokenizer.backend_tokenizer.encode(CALIBRATION.read_text(encoding="utf-8"), add_special_tokens=False).ids

    inputs = {}
    modules = {n + ".weight": m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    modules[EMBEDDING] = modules.pop("lm_head.weight")  # tied; what matters is its use as the output head
    for name, module in modules.items():
        module.register_forward_pre_hook(lambda m, args, name=name: inputs.__setitem__(name, args[0][0]))
    model(torch.tensor(ids[:TOKENS])[None], use_cache=False)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "q4.tinf"
        subprocess.run([TINYINFER, "quantize", "--format", "q4", "--model", SAFETENSORS_DIR, "--output", path],
                       check=True, capture_output=True)
        signals = {}
        for name, quantized in read_q4(path):
            w = modules[name].weight
            error = torch.from_numpy(quantized) - w
            x = inputs[name]
            output_error, output = x @ error.T, x @ w.T
            signals[name] = {
                "parameters": w.numel(),
                "weight_mse": error.pow(2).mean().item(),
                "weight_relative_error": (error.norm() / w.norm()).item(),
                "outlier_fraction": (w.abs() > 4 * w.std()).float().mean().item(),
                "output_relative_error": (output_error.norm() / output.norm()).item(),
                "output_rms_error": output_error.pow(2).mean().sqrt().item(),
            }

    measured = json.loads((RESULTS / "research/sensitivity.json").read_text())["tensors"]
    names = [n for n, _, _ in all_tensors()]
    target = np.array([measured[n]["nll_increase"] for n in names])
    correlation = {}
    for key, label in LABELS.items():
        values = np.array([signals[n][key] for n in names])
        correlation[key] = {"label": label, "spearman": spearman(values, target), "ci95": bootstrap(values, target)}
        print(f"{label:30s} {correlation[key]['spearman']:+.2f}  {correlation[key]['ci95']}")
    save("research/proxies.json", {"environment": environment(), "calibration_tokens": TOKENS,
                                   "correlation": correlation, "tensors": signals})


if __name__ == "__main__":
    main()
