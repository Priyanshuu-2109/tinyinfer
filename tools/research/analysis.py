"""Step 6: the numbers quoted in docs/research.md, computed from the raw results of the earlier steps.
Writes results/research/analysis.json.
"""

import json
import math
from collections import defaultdict
from statistics import mean, stdev, variance

from common_research import RESULTS, save

T_95 = 1.984  # 95% point of Student's t, 99 degrees of freedom (100 windows)


def load(name):
    return json.loads((RESULTS / "research" / name).read_text())


def variance_explained(layers, key):
    """One-way analysis of variance: the share of the differences between tensors that `key` accounts for,
    and the F statistic (about 1 is what chance alone gives)."""
    groups = defaultdict(list)
    for t in layers:
        groups[t[key]].append(t["nll_increase"])
    everything = [t["nll_increase"] for t in layers]
    total = sum((x - mean(everything)) ** 2 for x in everything)
    between = sum(len(g) * (mean(g) - mean(everything)) ** 2 for g in groups.values())
    f = (between / (len(groups) - 1)) / ((total - between) / (len(everything) - len(groups)))
    return {"share": between / total, "f": f}


def sensitivity(data):
    tensors = data["tensors"].values()
    total = sum(t["nll_increase"] for t in tensors)
    weights = sum(t["parameters"] for t in tensors)
    groups = defaultdict(list)
    for t in tensors:
        groups[t["type"]].append(t)
    layers = [t for t in tensors if t["layer"] is not None]
    noise = mean(t["standard_error"] ** 2 for t in layers)
    return {
        "sum_of_single_increases": total,
        "all_int4_increase": data["all_q4"]["nll_increase"],
        "clearly_harmful": sum(t["nll_increase"] > 2 * t["standard_error"] for t in tensors),
        "clearly_helpful": sum(t["nll_increase"] < -2 * t["standard_error"] for t in tensors),
        # Share of the variance between tensors that is not measurement noise.
        "reliability": 1 - noise / variance(t["nll_increase"] for t in layers),
        "explained_by_type": variance_explained(layers, "type"),
        "explained_by_layer": variance_explained(layers, "layer"),
        "by_type": {
            kind: {"tensors": len(g), "share_of_parameters": sum(t["parameters"] for t in g) / weights,
                   "share_of_loss": sum(t["nll_increase"] for t in g) / total}
            for kind, g in groups.items()
        },
    }  # fmt: skip


def policies(data):
    """How much of INT4's loss each policy recovers on held-out text, and how sure that is."""
    rows = {(r["policy"], r["k"], r["seed"]): r for r in data["rows"]}
    q4, bf16 = rows["uniform INT4", 0, None], data["bf16"]
    loss = q4["mean_nll"] - bf16["mean_nll"]

    def gain(row):
        return [a - b for a, b in zip(q4["window_nll"], row["window_nll"], strict=True)]

    result = []
    for (policy, k, seed), row in rows.items():
        if policy == "random":
            continue
        g = gain(row)
        entry = {"policy": policy, "k": k, "megabytes": row["megabytes"], "perplexity": row["perplexity"],
                 "accuracy": row["accuracy"], "decode_tok_s": row.get("decode_tok_s"), "recovered": mean(g) / loss,
                 "recovered_margin_95": T_95 * stdev(g) / math.sqrt(len(g)) / loss}  # fmt: skip
        result.append(entry)
    for k in sorted({k for policy, k, _ in rows if policy == "random"}):
        seeds = [r for (policy, n, _), r in rows.items() if policy == "random" and n == k]
        recovered = [mean(gain(r)) / loss for r in seeds]
        result.append({"policy": "random", "k": k, "megabytes": mean(r["megabytes"] for r in seeds),
                       "perplexity": mean(r["perplexity"] for r in seeds), "recovered": mean(recovered),
                       "recovered_min": min(recovered), "recovered_max": max(recovered)})  # fmt: skip
    return result


def main():
    s, p = sensitivity(load("sensitivity.json")), policies(load("policies.json"))
    print(json.dumps(s, indent=1))
    for r in p:
        print(f"{r['policy']:30s} k={r['k']:3d} {r['megabytes']:6.1f} MB  perplexity {r['perplexity']:.3f}"
              f"  recovers {r['recovered']:6.1%}  arc {r.get('accuracy', '')}  {r.get('decode_tok_s') or ''}")  # fmt: skip
    save("research/analysis.json", {"sensitivity": s, "policies": p})


if __name__ == "__main__":
    main()
