"""Step 4, second half: size on disk is computed, but speed has to be measured. Adds the Metal decode speed of
every policy (except the random ones) to results/research/policies.json. Run on an otherwise idle machine.
"""

import json

from common_research import RESULTS, run_with_map, save

from common import summary

ROUNDS = 3


def main():
    data = json.loads((RESULTS / "research/policies.json").read_text())
    rows = [r for r in data["rows"] if r["policy"] != "random"]
    runs = {i: [] for i in range(len(rows))}
    for round_ in range(ROUNDS):  # several passes in alternating order, so that drift affects all alike
        order = list(runs) if round_ % 2 == 0 else list(runs)[::-1]
        for i in order:
            r = run_with_map("bench", "q4", {n: "q8" for n in rows[i]["int8"]}, prompt_tokens=512, generate=64, warmup=1, runs=3)
            runs[i] += r["decode_tok_s"]
    for i, row in enumerate(rows):
        row["decode_tok_s"] = summary(runs[i])["median"]
        print(f"{row['policy']:24s} k={row['k']:3d} {row['decode_tok_s']:.1f} tok/s")
    save("research/policies.json", data)


if __name__ == "__main__":
    main()
