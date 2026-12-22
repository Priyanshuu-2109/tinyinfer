"""Step 1: quantize one tensor at a time to INT4, all others BF16, and measure the perplexity increase.

Every configuration scores the same windows of the calibration split, so the increase is a paired
difference, which is far less noisy than the difference of two perplexities. The run can be interrupted
and resumed. Writes results/research/sensitivity.json.
"""

import json
import math
import statistics

from common_research import CALIBRATION, RESULTS, all_tensors, environment, parameters, run_with_map, save

WINDOWS = 16
PATH = "research/sensitivity.json"


def nll(tensors, default="bf16"):
    return run_with_map("perplexity", default, tensors, text=CALIBRATION, max_windows=WINDOWS)["window_nll"]


def compare(window_nll, baseline):
    """Mean increase in NLL over the baseline, and its standard error over windows."""
    diff = [a - b for a, b in zip(window_nll, baseline)]
    return statistics.mean(diff), statistics.stdev(diff) / math.sqrt(len(diff))


def main():
    done = json.loads((RESULTS / PATH).read_text()) if (RESULTS / PATH).exists() else None
    if not done:
        done = {"environment": environment(), "windows": WINDOWS, "baseline_window_nll": nll({}), "tensors": {}}
        all_q4 = nll({}, default="q4")
        done["all_q4"] = dict(zip(("nll_increase", "standard_error"), compare(all_q4, done["baseline_window_nll"])))
    baseline = done["baseline_window_nll"]
    ppl = math.exp(statistics.mean(baseline))
    for name, layer, kind in all_tensors():
        if name in done["tensors"]:
            continue
        increase, error = compare(nll({name: "q4"}), baseline)
        done["tensors"][name] = {
            "layer": layer, "type": kind, "parameters": parameters(kind),
            "nll_increase": increase, "standard_error": error, "perplexity_increase": ppl * (math.exp(increase) - 1),
        }
        print(f"{name:45s} {increase:+.5f} +- {error:.5f}", flush=True)
        if len(done["tensors"]) % 20 == 0:
            save(PATH, done)
    save(PATH, done)


if __name__ == "__main__":
    main()
