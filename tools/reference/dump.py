"""Dump HuggingFace FP32 activations, logits and greedy tokens as the ground truth for the engine.

For each prompt in prompts.json this writes to <out>/<prompt name>/:
  tokens.npy               [T]          input token ids
  embed.npy                [T, hidden]  after the token embedding
  layer_NN_attn_out.npy    [T, hidden]  output of layer NN's attention module
  layer_NN_attn_resid.npy  [T, hidden]  residual stream after adding it
  layer_NN_mlp_out.npy     [T, hidden]  output of layer NN's MLP module
  layer_NN_mlp_resid.npy   [T, hidden]  residual stream after adding it
  final_norm.npy           [T, hidden]  after the final RMSNorm
  logits.npy               [T, vocab]
  greedy.npy               [N]          N greedy continuation tokens
  greedy_second.npy        [N]          the runner-up token at each of those steps
  greedy_margin.npy        [N]          top-1 logit minus top-2 logit at each of those steps

The weights are the file's BF16 values widened to FP32 (exact), and all arithmetic is FP32.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]


def capture_activations(model, tokens):
    """Run one forward pass; return (activations by name, logits)."""
    captured, hooks = {}, []

    def save(name, tensor):
        captured[name] = tensor[0].detach().clone().numpy()

    base = model.model
    hooks.append(base.embed_tokens.register_forward_hook(lambda m, a, out: save("embed", out)))
    hooks.append(base.norm.register_forward_hook(lambda m, a, out: save("final_norm", out)))
    for i, layer in enumerate(base.layers):
        for module, name in ((layer.self_attn, "attn"), (layer.mlp, "mlp")):
            hooks.append(
                module.register_forward_hook(
                    lambda m, a, out, key=f"layer_{i:02d}_{name}_out": save(
                        key, out[0] if isinstance(out, tuple) else out
                    )
                )
            )
        # The input of post_attention_layernorm is exactly the residual stream after attention.
        hooks.append(
            layer.post_attention_layernorm.register_forward_pre_hook(
                lambda m, args, i=i: save(f"layer_{i:02d}_attn_resid", args[0])
            )
        )
        hooks.append(
            layer.register_forward_hook(
                lambda m, a, out, i=i: save(
                    f"layer_{i:02d}_mlp_resid", out[0] if isinstance(out, tuple) else out
                )
            )
        )
    try:
        logits = model(tokens, use_cache=False).logits[0].numpy()
    finally:
        for h in hooks:
            h.remove()
    return captured, logits


def greedy(model, tokens, n):
    """Plain argmax loop with no KV cache.

    model.generate() is avoided on purpose: this model's generation_config.json sets a repetition
    penalty, so its "greedy" output is not the argmax of the logits. EOS does not stop the loop,
    which keeps the comparison length fixed. Returns (tokens, runner-up tokens, top-2 margins).
    """
    seq = tokens
    second, margins = [], []
    for _ in range(n):
        top = model(seq, use_cache=False, logits_to_keep=1).logits[0, -1].topk(2)
        seq = torch.cat([seq, top.indices[:1].view(1, 1)], dim=1)
        second.append(top.indices[1].item())
        margins.append((top.values[0] - top.values[1]).item())
    first = seq[0, tokens.shape[1] :].numpy().astype(np.int32)
    return first, np.array(second, np.int32), np.array(margins, np.float32)


def assert_weights_are_widened_bf16(model, path):
    """The reference must use exactly the weights in the file, not a re-rounded copy."""
    with safe_open(path, "pt") as file:
        for name, p in model.named_parameters():
            stored = file.get_tensor(name)
            assert stored.dtype == torch.bfloat16 and p.dtype == torch.float32, name
            assert torch.equal(p, stored.to(torch.float32)), name


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=ROOT / "models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", type=Path, default=ROOT / "tools/reference/out")
    parser.add_argument("--greedy-tokens", type=int, default=64)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    assert_weights_are_widened_bf16(model, args.model / "model.safetensors")
    n_layers = model.config.num_hidden_layers

    manifest = {
        "model": args.model.name,
        "dtype": "float32",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "platform": platform.platform(),
        # parameters() yields a tied output head once.
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "prompts": {},
    }
    prompts = json.loads((Path(__file__).parent / "prompts.json").read_text())
    with torch.inference_mode():
        for name, text in prompts.items():
            tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
            arrays, logits = capture_activations(model, tokens)
            assert len(arrays) == 4 * n_layers + 2, f"missing activations: {sorted(arrays)}"
            continuation, second, margins = greedy(model, tokens, args.greedy_tokens)
            assert continuation[0] == logits[-1].argmax()

            out = args.out / name
            out.mkdir(parents=True, exist_ok=True)
            arrays.update(
                tokens=tokens[0].numpy().astype(np.int32),
                logits=logits,
                greedy=continuation,
                greedy_second=second,
                greedy_margin=margins,
            )
            for key, array in arrays.items():
                np.save(out / f"{key}.npy", array)
            manifest["prompts"][name] = {
                "text": text,
                "num_tokens": tokens.shape[1],
                "min_greedy_margin": float(margins.min()),
                "greedy_text": tokenizer.decode(continuation),
            }
            print(f"{name}: {tokens.shape[1]} tokens -> {tokenizer.decode(continuation)!r}")

    # Written last, so its presence means the dump is complete.
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"parameters: {manifest['parameter_count']}")


if __name__ == "__main__":
    main()
