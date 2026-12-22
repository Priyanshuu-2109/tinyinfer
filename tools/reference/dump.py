"""Dump HuggingFace FP32 activations, logits and greedy tokens as the ground truth for the engine.

For each prompt in prompts.json this writes to <out>/<prompt name>/:
  tokens.npy            [T]          input token ids
  embed.npy             [T, hidden]  after the token embedding
  layer_NN_attn.npy     [T, hidden]  residual stream after layer NN's attention block (x + attn)
  layer_NN_mlp.npy      [T, hidden]  residual stream after layer NN's MLP block (x + mlp)
  final_norm.npy        [T, hidden]  after the final RMSNorm
  logits.npy            [T, vocab]
  greedy.npy            [N]          N greedy continuation tokens
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
import transformers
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
        # The input of post_attention_layernorm is exactly the residual stream after attention.
        hooks.append(
            layer.post_attention_layernorm.register_forward_pre_hook(
                lambda m, args, i=i: save(f"layer_{i:02d}_attn", args[0])
            )
        )
        hooks.append(
            layer.register_forward_hook(
                lambda m, a, out, i=i: save(
                    f"layer_{i:02d}_mlp", out[0] if isinstance(out, tuple) else out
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
    which keeps the comparison length fixed.
    """
    seq = tokens
    for _ in range(n):
        next_token = model(seq, use_cache=False, logits_to_keep=1).logits[0, -1].argmax()
        seq = torch.cat([seq, next_token.view(1, 1)], dim=1)
    return seq[0, tokens.shape[1] :].numpy()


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
            assert len(arrays) == 2 * n_layers + 2, f"missing activations: {sorted(arrays)}"
            continuation = greedy(model, tokens, args.greedy_tokens)
            assert continuation[0] == logits[-1].argmax()

            out = args.out / name
            out.mkdir(parents=True, exist_ok=True)
            arrays.update(
                tokens=tokens[0].numpy().astype(np.int32),
                logits=logits,
                greedy=continuation.astype(np.int32),
            )
            for key, array in arrays.items():
                np.save(out / f"{key}.npy", array)
            manifest["prompts"][name] = {
                "text": text,
                "num_tokens": tokens.shape[1],
                "greedy_text": tokenizer.decode(continuation),
            }
            print(f"{name}: {tokens.shape[1]} tokens -> {tokenizer.decode(continuation)!r}")

    # Written last, so its presence means the dump is complete.
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"parameters: {manifest['parameter_count']}")


if __name__ == "__main__":
    main()
