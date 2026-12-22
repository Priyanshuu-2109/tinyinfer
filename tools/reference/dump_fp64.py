"""Near-exact FP64 reference, to tell rounding error apart from bugs.

HuggingFace's FP32 output contains rounding error of its own. This is an independent NumPy forward pass
in FP64 (HuggingFace casts to FP32 inside RMSNorm, RoPE and softmax, so it cannot simply be run in FP64).
It writes the same files as dump.py, for the same tokens, and prints HuggingFace FP32's own error against
it as CSV. Run `compare_reference <model> <this output> <prompt>` for the engine's error against it.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]


def forward(config, weight, tokens):
    """Yield (activation name, FP64 array) in execution order."""
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    dim = config["hidden_size"] // heads
    n = len(tokens)

    def norm(x, name):
        return weight(name) * x / np.sqrt((x * x).mean(-1, keepdims=True) + config["rms_norm_eps"])

    angles = np.arange(n)[:, None] * config["rope_theta"] ** (-2.0 * np.arange(dim // 2) / dim)
    cos, sin = np.cos(angles), np.sin(angles)

    def rope(x):  # [heads, T, dim]
        a, b = x[..., : dim // 2], x[..., dim // 2 :]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)

    embedding = weight("model.embed_tokens.weight")
    x = embedding[tokens]
    yield "embed", x
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}."

        def project(name, h):
            y = h @ weight(p + f"self_attn.{name}.weight").T + weight(p + f"self_attn.{name}.bias")
            return y.reshape(n, -1, dim).transpose(1, 0, 2)

        h = norm(x, p + "input_layernorm.weight")
        q, k, v = rope(project("q_proj", h)), rope(project("k_proj", h)), project("v_proj", h)
        k, v = (np.repeat(a, heads // kv_heads, axis=0) for a in (k, v))
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(dim)
        scores[:, np.triu(np.ones((n, n), bool), 1)] = -np.inf
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        out = (probs @ v).transpose(1, 0, 2).reshape(n, -1)
        out = out @ weight(p + "self_attn.o_proj.weight").T
        yield f"layer_{i:02d}_attn_out", out
        x = x + out
        yield f"layer_{i:02d}_attn_resid", x

        h = norm(x, p + "post_attention_layernorm.weight")
        gate = h @ weight(p + "mlp.gate_proj.weight").T
        up = h @ weight(p + "mlp.up_proj.weight").T
        out = (gate / (1 + np.exp(-gate)) * up) @ weight(p + "mlp.down_proj.weight").T
        yield f"layer_{i:02d}_mlp_out", out
        x = x + out
        yield f"layer_{i:02d}_mlp_resid", x
    x = norm(x, "model.norm.weight")
    yield "final_norm", x
    yield "logits", x @ embedding.T


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=ROOT / "models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--hf", type=Path, default=ROOT / "tools/reference/out")
    parser.add_argument("--out", type=Path, default=ROOT / "tools/reference/out/fp64")
    args = parser.parse_args()

    config = json.loads((args.model / "config.json").read_text())
    file = safe_open(args.model / "model.safetensors", "pt")

    def weight(name):
        return file.get_tensor(name).to(torch.float64).numpy()

    print("prompt,tensor,max_abs_error,reference_at_max,relative_l2_error")
    for prompt in json.loads((args.hf / "manifest.json").read_text())["prompts"]:
        src, out = args.hf / prompt, args.out / prompt
        out.mkdir(parents=True, exist_ok=True)
        for name in ("tokens", "greedy", "greedy_second", "greedy_margin"):
            shutil.copy(src / f"{name}.npy", out)
        for name, exact in forward(config, weight, np.load(src / "tokens.npy")):
            np.save(out / f"{name}.npy", exact.astype(np.float32))
            diff = np.abs(np.load(src / f"{name}.npy") - exact)
            at = np.unravel_index(diff.argmax(), diff.shape)
            relative = np.linalg.norm(diff) / np.linalg.norm(exact)
            print(f"{prompt},{name},{diff[at]:.3e},{exact[at]:.6g},{relative:.3e}")
    shutil.copy(args.hf / "manifest.json", args.out / "manifest.json")


if __name__ == "__main__":
    main()
