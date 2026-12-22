"""GPU time of every kernel in one decode step after a 512-token prompt. Writes results/profile.json."""

from common import engine, environment, save, summary

ROUNDS = 5
FORMATS = ("bf16", "q8", "q4")


def main():
    runs = {f: [] for f in FORMATS}
    for _ in range(ROUNDS):
        for f in FORMATS:
            runs[f].append(engine("profile", precision=f, context=512))
    seconds = {f: {kernel: summary([r[kernel] for r in rs])["median"] for kernel in rs[0]} for f, rs in runs.items()}
    save("profile.json", {"environment": environment(), "context": 512, "seconds": seconds})


if __name__ == "__main__":
    main()
