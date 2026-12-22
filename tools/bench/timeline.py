"""Speed of the Metal backend after each optimisation step. Writes results/kernel_timeline.json.

Steps are the commits whose message starts with "Phase 6, step N".
"""

import re

from common import ROOT, environment, save, sh
from versions import built, compare

PROMPT_TOKENS = 512
FORMATS = ("bf16", "q8", "q4")


def main():
    log = sh("git", "-C", ROOT, "log", "--reverse", "--format=%h %s")
    steps = {int(n): (commit, name) for commit, n, name in re.findall(r"^(\w+) Phase 6, step (\d+):? (.+)$", log, re.M)}
    with built({n: (commit, []) for n, (commit, _) in steps.items()}) as executables:
        speeds = compare(executables, FORMATS, prompt_tokens=PROMPT_TOKENS)
    rows = [{"step": n, "name": name, "commit": commit, **speeds[n]} for n, (commit, name) in steps.items()]
    for row in rows:
        print(row["step"], row["name"], *(f"{f} {row[f]['decode']['median']:.1f}/{row[f]['prefill']['median']:.0f}" for f in FORMATS))
    save("kernel_timeline.json", {"environment": environment(), "prompt_tokens": PROMPT_TOKENS, "steps": rows})


if __name__ == "__main__":
    main()
