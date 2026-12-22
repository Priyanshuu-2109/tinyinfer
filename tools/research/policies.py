"""Steps 3-5: INT4 models that keep a few tensors in INT8, chosen by different policies.

Tensors are ranked on the calibration split; every policy is judged on the held-out test split.
Writes results/research/policies.json. Speeds are added by speed.py, on an otherwise idle machine.
"""

import json
import random

from common_research import (
    EMBEDDING, HELD_OUT, LAYERS, RESULTS, ROOT, all_tensors, environment, model_megabytes, parameters, run_with_map, save,
)

WINDOWS = 100
KS = (1, 3, 5, 10, 20, 40, 80)
RANDOM_KS = (5, 10, 20, 40, 80)
SEEDS = 5
PATH = "research/policies.json"


def policies():
    """Yield (policy, k, seed, tensors kept in INT8)."""
    measured = json.loads((RESULTS / "research/sensitivity.json").read_text())["tensors"]
    proxies = json.loads((RESULTS / "research/proxies.json").read_text())
    kinds = {name: kind for name, _, kind in all_tensors()}
    names = list(kinds)
    # The best signal that needs no perplexity runs, chosen by its rank correlation.
    best = max((k for k in proxies["correlation"] if k != "parameters"), key=lambda k: proxies["correlation"][k]["spearman"])
    print("best proxy:", best)
    rankings = {
        "sensitivity": lambda n: measured[n]["nll_increase"],
        "sensitivity per byte": lambda n: measured[n]["nll_increase"] / parameters(kinds[n]),
        "proxy": lambda n: proxies["tensors"][n][best],
    }
    yield "uniform INT4", 0, None, []
    yield "uniform INT8", len(names), None, names
    ends = [n for n, layer, _ in all_tensors() if layer in (0, LAYERS - 1)]
    yield "first and last layers", len(ends), None, ends
    # A rule read off the sensitivity table: value projections are tiny and carry a fifth of the loss.
    values = [n for n, _, kind in all_tensors() if kind == "v"]
    yield "value projections", len(values), None, values
    yield "value projections and head", len(values) + 1, None, [*values, EMBEDDING]
    for policy, key in rankings.items():
        ranked = sorted(names, key=key, reverse=True)
        for k in KS:
            yield policy, k, None, ranked[:k]
    for k in RANDOM_KS:
        for seed in range(SEEDS):
            yield "random", k, seed, random.Random(1000 * k + seed).sample(names, k)


def main():
    path = RESULTS / PATH
    done = json.loads(path.read_text()) if path.exists() else {"environment": environment(), "windows": WINDOWS, "rows": []}
    if "bf16" not in done:
        done["bf16"] = run_with_map("perplexity", "bf16", {}, text=HELD_OUT, max_windows=WINDOWS)
    finished = {(r["policy"], r["k"], r["seed"]) for r in done["rows"]}
    for policy, k, seed, kept in policies():
        if (policy, k, seed) in finished:
            continue
        tensors = {n: "q8" for n in kept}
        ppl = run_with_map("perplexity", "q4", tensors, text=HELD_OUT, max_windows=WINDOWS)
        row = {"policy": policy, "k": k, "seed": seed, "megabytes": model_megabytes("q4", tensors),
               "perplexity": ppl["perplexity"], "mean_nll": ppl["mean_nll"], "window_nll": ppl["window_nll"], "int8": kept}
        if policy != "random":
            arc = run_with_map("choice", "q4", tensors, questions=ROOT / "data/arc_easy.json")
            row["accuracy"] = arc["accuracy"]
        done["rows"].append(row)
        print(f"{policy:24s} k={k:3d} {row['megabytes']:6.1f} MB  perplexity {row['perplexity']:.3f}  {row.get('accuracy', '')}", flush=True)
        save(PATH, done)


if __name__ == "__main__":
    main()
