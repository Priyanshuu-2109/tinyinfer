"""Record the Metal backend's speed at the current commit as one step of the optimisation log.

  python tools/bench/kernel_step.py "name of the step"

Appends to results/kernel_steps.json, which docs/kernels.md and the timeline figure are based on.
"""

import json
import sys

from common import RESULTS, engine, environment, save, summary

FORMATS = ("bf16", "q8", "q4")

name = sys.argv[1]
row = {"step": name, "environment": environment()}
for fmt in FORMATS:
    short = engine("bench", backend="metal", precision=fmt, prompt_tokens=128, generate=64, warmup=1, runs=7)
    long = engine("bench", backend="metal", precision=fmt, prompt_tokens=1024, generate=32, warmup=1, runs=3)
    row[fmt] = {
        "decode_128": summary(short["decode_tok_s"]),
        "decode_1024": summary(long["decode_tok_s"]),
        "prefill_1024": summary(long["prefill_tok_s"]),
    }
    print(fmt, *(f"{k} {v['median']:.1f}" for k, v in row[fmt].items()))
path = RESULTS / "kernel_steps.json"
rows = json.loads(path.read_text()) if path.exists() else []
save("kernel_steps.json", [r for r in rows if r["step"] != name] + [row])
