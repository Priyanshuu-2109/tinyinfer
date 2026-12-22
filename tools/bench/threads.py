"""CPU thread sweep: decode and prefill speed for each thread count."""

from common import engine, environment, save, summary

rows = []
for threads in (1, 2, 4, 6, 8, 10):
    r = engine("bench", threads=threads, prompt_tokens=128, generate=64, warmup=1, runs=5)
    rows.append({"threads": threads, "prefill_tok_s": summary(r["prefill_tok_s"]), "decode_tok_s": summary(r["decode_tok_s"])})
    print(threads, *(f"{rows[-1][k]['median']:.1f}" for k in ("prefill_tok_s", "decode_tok_s")))
save("cpu_threads.json", {"environment": environment(), "format": "bf16", "rows": rows})
