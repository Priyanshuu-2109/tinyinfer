"""Draw every figure from the JSON files in results/, in light and dark, into docs/figures/.

A figure whose data is missing is skipped with a message.
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS, OUT = ROOT / "results", ROOT / "docs/figures"

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", muted="#666666", grid="#e7e7e7", neutral="#9a9a9a",
                  blue="#257de0", orange="#f47230", aqua="#00b894",
                  ramp=["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]),
    "dark": dict(surface="#191919", ink="#efefef", muted="#9c9c9c", grid="#303030", neutral="#7a7a7a",
                 blue="#338ced", orange="#e76624", aqua="#00a888",
                 ramp=["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"]),
}
ENGINES = {"metal": ("tinyinfer, Metal", "blue"), "llama.cpp": ("llama.cpp, Metal", "orange"), "cpu": ("tinyinfer, CPU", "aqua")}
FORMATS = {"bf16": "BF16", "q8": "INT8", "q4": "INT4"}


def load(name):
    return json.loads((RESULTS / name).read_text())


def axes(theme, title, subtitle, columns=1, size=(7.2, 4.3), **kwargs):
    fig, ax = plt.subplots(1, columns, figsize=size, squeeze=False, **kwargs)
    fig.patch.set_facecolor(theme["surface"])
    fig.text(0.01, 0.985, title, fontsize=13, fontweight="bold", color=theme["ink"], va="top")
    fig.text(0.01, 0.92, subtitle, fontsize=9.5, color=theme["muted"], va="top")
    for a in ax[0]:
        a.set_facecolor(theme["surface"])
        a.tick_params(colors=theme["muted"], length=0, labelsize=9)
        a.grid(True, axis="y", color=theme["grid"], linewidth=0.8)
        a.set_axisbelow(True)
        for side, spine in a.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color(theme["grid"])
        a.xaxis.label.set_color(theme["muted"])
        a.yaxis.label.set_color(theme["muted"])
    return fig, ax[0]


def legend(target, theme, **kwargs):
    target.legend(frameon=False, fontsize=9, labelcolor=theme["ink"], **kwargs)


def dots(ax, theme, x, y, color, label=None, marker="o", size=70, zorder=4):
    ax.scatter(x, y, s=size, color=color, edgecolors=theme["surface"], linewidths=1.6, marker=marker, label=label, zorder=zorder)


def roofline(theme):
    bench = load("bench.json")
    rows = [r for r in bench["rows"] if r["context"] == 512]
    size = {r["format"]: r["bytes_per_token"] / 1e9 for r in rows if r["engine"] == "metal"}
    peak, measured = bench["environment"]["peak_memory_gbps"], bench["gpu_read_bandwidth_gbps"]
    fig, (ax,) = axes(theme, "Decode speed against the memory-bandwidth ceiling",
                      "A decode step reads every weight once, so speed cannot exceed bandwidth / bytes per token. 512-token prompt.")
    x = np.linspace(0.2, 1.1, 200)
    for bandwidth, style, name in ((peak, "-", f"Apple's specification, {peak:.0f} GB/s"), (measured, (0, (4, 3)), f"Measured GPU read rate, {measured:.0f} GB/s")):
        ax.plot(x, bandwidth / x, color=theme["muted"], linewidth=1.5, linestyle=style, label=name)
    for engine in ("metal", "llama.cpp"):
        label, color = ENGINES[engine]
        points = {r["format"]: r["decode"]["median"] for r in rows if r["engine"] == engine}
        dots(ax, theme, [size[f] for f in FORMATS], [points[f] for f in FORMATS], theme[color], label)
        if engine == "metal":
            for f in FORMATS:
                ax.annotate(f"{FORMATS[f]}: {points[f]:.0f} tok/s,\n{points[f] * size[f] / peak:.0%} of peak", (size[f], points[f]),
                            xytext=(-8, -8), textcoords="offset points", ha="right", va="top", fontsize=8.5, color=theme["ink"])
    ax.set(xlim=(0.1, 1.1), ylim=(0, 480), xlabel="Memory read per token (GB)", ylabel="Decode speed (tokens/s)")
    legend(ax, theme, loc="upper right")
    return fig


def context(theme):
    rows = load("bench.json")["rows"]
    fig, ax = axes(theme, "Decode speed against context length", "Median of repeated runs, 128 generated tokens after each prompt.", 3, (9, 4.1), sharey=True)
    for a, (fmt, name) in zip(ax, FORMATS.items()):
        for engine, (label, color) in ENGINES.items():
            points = [(r["context"], r["decode"]["median"]) for r in rows if r["engine"] == engine and r["format"] == fmt]
            a.plot(*zip(*points), color=theme[color], linewidth=2, marker="o", markersize=6, markeredgecolor=theme["surface"], label=label)
        a.set_title(name, fontsize=10.5, color=theme["ink"], loc="left")
        a.set(ylim=(0, None), xticks=[128, 512, 1024, 2048], xlabel="Prompt length (tokens)")
        a.tick_params(axis="x", labelsize=8)
    ax[0].set_ylabel("Decode speed (tokens/s)")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=theme["ink"])
    fig.subplots_adjust(bottom=0.24, top=0.79, wspace=0.08, left=0.07, right=0.99)
    return fig


def speed_quality(theme):
    quality, rows = load("quality.json"), load("bench.json")["rows"]
    speed = {(r["engine"], r["format"]): r["decode"]["median"] for r in rows if r["context"] == 512}
    ppl = {"metal": {f: quality["tinyinfer"][f]["perplexity"] for f in FORMATS}, "llama.cpp": quality["llama.cpp"]}
    ppl["cpu"] = ppl["metal"]  # the same weights and arithmetic
    fig, (ax,) = axes(theme, "Speed against quality", "WikiText-2 perplexity (lower is better) and decode speed after a 512-token prompt.")
    for engine, (label, color) in ENGINES.items():
        x, y = [speed[engine, f] for f in FORMATS], [ppl[engine][f] for f in FORMATS]
        ax.plot(x, y, color=theme[color], linewidth=1, alpha=0.5)
        dots(ax, theme, x, y, theme[color], label)
        offset = {"metal": (-8, 9, "right"), "llama.cpp": (8, 7, "left"), "cpu": (0, 11, "center")}[engine]
        for f, a, b in zip(FORMATS, x, y):
            ax.annotate(FORMATS[f], (a, b), xytext=offset[:2], textcoords="offset points", fontsize=8.5, ha=offset[2], color=theme["ink"])
    ax.margins(0.12, 0.18)
    ax.set(xlabel="Decode speed (tokens/s)", ylabel="Perplexity")
    legend(ax, theme, loc="upper left")
    return fig


def timeline(theme):
    steps = load("kernel_timeline.json")["steps"]
    fig, ax = axes(theme, "What each Metal optimisation was worth", "Speed at the commit of each step, all measured in one interleaved session. 512-token prompt.", 2, (9.6, 4.9))
    x = range(len(steps))
    for a, metric, name in ((ax[0], "decode", "Decode (tokens/s)"), (ax[1], "prefill", "Prefill (tokens/s)")):
        for (fmt, label), color in zip(FORMATS.items(), ("blue", "orange", "aqua")):
            y = [s[fmt][metric]["median"] for s in steps]
            a.plot(x, y, color=theme[color], linewidth=2, marker="o", markersize=5.5, markeredgecolor=theme["surface"], label=label)
        a.set_title(name, fontsize=10.5, color=theme["ink"], loc="left")
        a.set_xticks(list(x), [f"{s['step']} {s['name']}" for s in steps], rotation=40, ha="right", fontsize=8)
        a.set_ylim(0, None)
    legend(ax[0], theme, loc="upper left")
    fig.subplots_adjust(top=0.8, bottom=0.31, left=0.06, right=0.99, wspace=0.16)
    return fig


def heatmap(theme):
    data = load("research/sensitivity.json")["tensors"]
    kinds = ["q", "k", "v", "o", "gate", "up", "down"]
    layers = 1 + max(t["layer"] for t in data.values() if t["layer"] is not None)
    grid = np.zeros((layers, len(kinds)))
    for t in data.values():
        if t["layer"] is None:
            embedding = t["nll_increase"]
        else:
            grid[t["layer"], kinds.index(t["type"])] = t["nll_increase"]
    top = np.sort(grid.ravel())[-1] * 1e3
    fig, (ax,) = axes(theme, "Where INT4 hurts", "Increase in NLL (thousandths of a nat) when only that tensor is INT4. Below zero: the text became more likely.", size=(6.4, 7.6))
    ramp = LinearSegmentedColormap.from_list("ramp", [theme["surface"]] + theme["ramp"])
    image = ax.imshow(np.clip(grid * 1e3, 0, None), aspect="auto", cmap=ramp, vmin=0, vmax=top)
    for layer in range(layers):
        for j in range(len(kinds)):
            value = round(grid[layer, j] * 1e3, 1) + 0.0  # + 0.0 turns -0.0 into 0.0
            r, g, b, _ = image.cmap(image.norm(max(value, 0)))
            ink = "#0b0b0b" if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else "#ffffff"
            ax.text(j, layer, f"{value:.1f}", ha="center", va="center", fontsize=8, color=ink)
    ax.grid(False)
    ax.set_xticks(range(len(kinds)), kinds)
    ax.set_yticks(range(layers))
    ax.set_xticks(np.arange(-0.5, len(kinds)), minor=True)
    ax.set_yticks(np.arange(-0.5, layers), minor=True)
    ax.grid(which="minor", color=theme["surface"], linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.xaxis.tick_top()
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("Layer", labelpad=8)
    fig.text(0.13, 0.015, f"The tied embedding / output head, not shown: {embedding * 1e3:.1f}", fontsize=9.5, color=theme["ink"])
    fig.subplots_adjust(top=0.87, bottom=0.05, left=0.12, right=0.98)
    return fig


def pareto(theme):
    data = load("research/policies.json")
    rows = data["rows"]
    lines = (("sensitivity", "Most sensitive first", "blue"), ("sensitivity per byte", "Most sensitive per byte first", "orange"), ("proxy", "Best cheap proxy first", "aqua"))
    fig, ax = axes(theme, "Keeping k tensors in INT8, the rest in INT4", "Held-out WikiText-2 perplexity, lower is better. Tensors were ranked on a different split.", 2, (10, 4.9), sharey=True)
    uniform = {r["policy"]: r for r in rows if r["policy"].startswith("uniform")}
    for a, key, label in ((ax[0], "megabytes", "Weights (MB)"), (ax[1], "decode_tok_s", "Decode speed (tokens/s)")):
        by_k = defaultdict(list)
        for r in rows:
            if r["policy"] == "random":
                by_k[r["k"]].append(r)
        if key == "megabytes":
            dots(a, theme, [r[key] for g in by_k.values() for r in g], [r["perplexity"] for g in by_k.values() for r in g], theme["neutral"], "Random choice, 5 seeds each", size=26, zorder=2)
        for policy, name, color in lines:
            points = [uniform["uniform INT4"]] + sorted((r for r in rows if r["policy"] == policy), key=lambda r: r["k"]) + [uniform["uniform INT8"]]
            points = [p for p in points if key in p]
            a.plot([p[key] for p in points], [p["perplexity"] for p in points], color=theme[color], linewidth=2, marker="o", markersize=5, markeredgecolor=theme["surface"], label=name, zorder=3)
        for policy, name, marker in (("first and last layers", "First and last layers", "D"), ("value projections", "Value projections", "^"), ("value projections and head", "Value projections and head", "s")):
            rule = next(r for r in rows if r["policy"] == policy)
            if key in rule:
                dots(a, theme, [rule[key]], [rule["perplexity"]], theme["ink"], name, marker=marker, size=48)
        for r, name in ((uniform["uniform INT4"], "all INT4"), (uniform["uniform INT8"], "all INT8")):
            if key in r:
                dots(a, theme, [r[key]], [r["perplexity"]], theme["ink"], size=48)
                a.annotate(name, (r[key], r["perplexity"]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=theme["ink"])
        a.axhline(data["bf16"]["perplexity"], color=theme["muted"], linewidth=1.5, linestyle=(0, (4, 3)))
        a.set_xlabel(label)
        a.margins(0.08, 0.12)
    ax[0].annotate(f"BF16, {data['bf16']['perplexity']:.2f}", (0.02, data["bf16"]["perplexity"]), xycoords=("axes fraction", "data"), xytext=(0, -11), textcoords="offset points", fontsize=8.5, color=theme["muted"])
    ax[0].set_ylabel("Perplexity")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=theme["ink"])
    fig.subplots_adjust(top=0.84, bottom=0.25, left=0.06, right=0.99, wspace=0.06)
    return fig


def main():
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (roofline, context, speed_quality, timeline, heatmap, pareto):
        try:
            for mode, theme in THEMES.items():
                fig = draw(theme)
                if draw in (roofline, speed_quality):
                    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.09, right=0.98)
                fig.savefig(OUT / f"{draw.__name__}-{mode}.png", dpi=170, facecolor=theme["surface"])
                plt.close(fig)
            print("drew", draw.__name__)
        except FileNotFoundError as e:
            print("skipped", draw.__name__, "- missing", Path(e.filename).name)


if __name__ == "__main__":
    main()
