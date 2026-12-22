"""Builds several versions of the engine side by side and times them in alternation.

Timings on a laptop drift with temperature, so versions measured one after the other cannot be compared.
Here every round runs every version once, in alternating order.
"""

import contextlib
import json
import subprocess
import tempfile
from pathlib import Path

from common import ROOT, SAFETENSORS_DIR, sh, summary

DEPENDENCIES = ("json", "catch2", "metal_cpp")


@contextlib.contextmanager
def built(versions):
    """versions: {name: (commit, [(file, old text, new text), ...])}. Yields {name: executable}."""
    with tempfile.TemporaryDirectory() as tmp:
        trees = {name: Path(tmp) / str(i) for i, name in enumerate(versions)}
        try:
            for name, (commit, edits) in versions.items():
                tree = trees[name]
                sh("git", "-C", ROOT, "worktree", "add", "--detach", tree, commit)
                for file, old, new in edits:
                    text = (tree / file).read_text()
                    if text.count(old) != 1:
                        raise RuntimeError(f"{name}: expected exactly one match in {file} for: {old}")
                    (tree / file).write_text(text.replace(old, new))
                sources = [f"-DFETCHCONTENT_SOURCE_DIR_{d.upper()}={ROOT}/build/_deps/{d}-src" for d in DEPENDENCIES]
                sh("cmake", "-S", tree, "-B", tree / "build", "-G", "Ninja", *sources)
                sh("cmake", "--build", tree / "build", "--target", "tinyinfer")
            yield {name: tree / "build/tinyinfer" for name, tree in trees.items()}
        finally:
            for tree in trees.values():
                subprocess.run(["git", "-C", ROOT, "worktree", "remove", "--force", tree], capture_output=True)


def compare(executables, formats, rounds=5, prompt_tokens=512):
    """Returns {name: {format: {"decode": summary, "prefill": summary}}} in tok/s."""
    runs = {name: {f: {"decode": [], "prefill": []} for f in formats} for name in executables}
    for i in range(rounds):
        order = list(executables)
        for name in order if i % 2 == 0 else reversed(order):
            for f in formats:
                out = sh(executables[name], "bench", "--backend", "metal", "--model", SAFETENSORS_DIR, "--precision", f,
                         "--prompt-tokens", prompt_tokens, "--generate", 32, "--warmup", 1, "--runs", 2)  # fmt: skip
                result = json.loads(out)
                runs[name][f]["decode"] += result["decode_tok_s"]
                runs[name][f]["prefill"] += result["prefill_tok_s"]
    return {n: {f: {k: summary(v) for k, v in r.items()} for f, r in by_format.items()} for n, by_format in runs.items()}
