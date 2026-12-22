"""Are the differences between formats larger than chance? Reads results/quality.json and writes
results/quality_significance.json.

All formats saw the same text and the same questions, so they are compared in pairs, which removes the
variation between easy and hard ones:
- perplexity: mean difference in NLL per window, with a 95% interval from a paired t statistic,
- accuracy: exact McNemar test, on the questions that exactly one of the two formats got right.
"""

import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/bench"))
from common import RESULTS, save  # noqa: E402

PAIRS = [
    ("bf16", "q8"),
    ("bf16", "q4"),
    ("bf16", "q4a"),
    ("q4", "q4a"),
    ("q4", "q4, head q8"),
    ("q4, head q8", "q4, head bf16"),
    ("q4, head q8", "q4a, head q8"),
    ("bf16", "bf16, head q8"),
    ("bf16", "bf16, head q4"),
]


def mcnemar(only_a, only_b):
    """Two-sided probability of a split at least this uneven if both formats were equally good."""
    n, k = only_a + only_b, min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def main():
    rows = json.loads((RESULTS / "quality.json").read_text())["tinyinfer"]
    truth = [q["answer"] for q in json.loads((ROOT / "data/arc_easy.json").read_text())]
    truth = [t if isinstance(t, str) else "ABCDE"[t] for t in truth]
    right = {name: [a == t for a, t in zip(row["answers"], truth, strict=True)] for name, row in rows.items()}
    for name, row in rows.items():
        assert sum(right[name]) == row["correct"], name

    result = []
    for a, b in PAIRS:
        differences = [y - x for x, y in zip(rows[a]["window_nll"], rows[b]["window_nll"], strict=True)]
        d, margin = mean(differences), 1.97 * stdev(differences) / math.sqrt(len(differences))
        only_a = sum(x and not y for x, y in zip(right[a], right[b]))
        only_b = sum(y and not x for x, y in zip(right[a], right[b]))
        result.append({"a": a, "b": b, "nll_difference": d, "nll_interval_95": [d - margin, d + margin],
                       "only_a_right": only_a, "only_b_right": only_b, "accuracy_p": mcnemar(only_a, only_b)})  # fmt: skip
        print(f"{a:>14} -> {b:14} NLL {d:+.4f} ± {margin:.4f}   accuracy {(only_b - only_a) / len(truth):+.1%}"
              f"  ({only_a} lost, {only_b} gained, p = {result[-1]['accuracy_p']:.2g})")  # fmt: skip
    save("quality_significance.json", result)


if __name__ == "__main__":
    main()
