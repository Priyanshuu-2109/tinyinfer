"""Perplexity and multiple-choice accuracy of HuggingFace transformers in FP32: the quality reference.

Uses the same windows, scored tokens and prompts as `tinyinfer perplexity` and `tinyinfer choice`.
"""

import json
import math
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/bench"))
from common import SAFETENSORS_DIR, environment, save  # noqa: E402

WINDOW = 1024


@torch.inference_mode()
def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(SAFETENSORS_DIR)
    model = AutoModelForCausalLM.from_pretrained(SAFETENSORS_DIR, dtype=torch.float32).to(device).eval()

    text = (ROOT / "data/wikitext2_test.txt").read_text(encoding="utf-8")
    ids = torch.tensor(tokenizer.backend_tokenizer.encode(text, add_special_tokens=False).ids)
    window_nll = []
    for w in range(len(ids) // WINDOW):
        window = ids[w * WINDOW : (w + 1) * WINDOW].to(device)
        # Logits of positions half-1 .. end-1 predict tokens half .. end.
        logits = model(window[None], use_cache=False, logits_to_keep=WINDOW // 2 + 1).logits[0, :-1]
        window_nll.append(torch.nn.functional.cross_entropy(logits, window[WINDOW // 2 :]).item())
    mean = sum(window_nll) / len(window_nll)

    questions = json.loads((ROOT / "data/arc_easy.json").read_text())
    answers, correct = "", 0
    for q in questions:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": q["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        logits = model(tokens, use_cache=False, logits_to_keep=1).logits[0, -1]
        letter_ids = [tokenizer.encode(letter)[0] for letter in q["letters"]]
        answers += q["letters"][int(logits[letter_ids].argmax())]
        correct += answers[-1] == q["answer"]

    save(
        "quality_hf.json",
        {
            "environment": environment(),
            "torch": torch.__version__,
            "device": device,
            "perplexity": math.exp(mean),
            "mean_nll": mean,
            "windows": len(window_nll),
            "window_nll": window_nll,
            "accuracy": correct / len(questions),
            "correct": correct,
            "questions": len(questions),
            "answers": answers,
        },
    )
    print(f"HF FP32: perplexity {math.exp(mean):.4f}, accuracy {correct / len(questions):.4f}")


if __name__ == "__main__":
    main()
