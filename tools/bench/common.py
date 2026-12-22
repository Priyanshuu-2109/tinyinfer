"""Shared helpers for the benchmark and evaluation scripts."""

import json
import platform
import re
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TINYINFER = ROOT / "build/tinyinfer"
RESULTS = ROOT / "results"
SAFETENSORS_DIR = ROOT / "models/Qwen2.5-0.5B-Instruct"

# Apple's specification for the base M4: https://support.apple.com/en-us/121552
PEAK_GBPS = 120.0


def sh(*args, **kwargs):
    return subprocess.run([str(a) for a in args], check=True, capture_output=True, text=True, **kwargs).stdout


def engine(command, **options):
    """Run a tinyinfer command that prints JSON, and return it parsed."""
    args = [TINYINFER, command]
    for name, value in options.items():
        if value is not None:
            args += ["--" + name.replace("_", "-"), value]
    return json.loads(sh(*args).splitlines()[-1])


def environment():
    """What a reader needs to judge or repeat a measurement. Contains no personal information."""
    battery = sh("pmset", "-g", "batt")
    return {
        "date": time.strftime("%Y-%m-%d"),
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string").strip(),
        "memory_gb": int(sh("sysctl", "-n", "hw.memsize")) / 2**30,
        "macos": platform.mac_ver()[0],
        "compiler": sh("clang++", "--version").splitlines()[0],
        "power": "AC" if "AC Power" in battery else "battery",
        "low_power_mode": bool(re.search(r"lowpowermode\s+1", sh("pmset", "-g"))),
        "commit": sh("git", "-C", ROOT, "rev-parse", "--short", "HEAD").strip(),
        "peak_memory_gbps": PEAK_GBPS,
    }


def summary(values):
    """Median and spread of repeated runs."""
    ordered = sorted(values)
    return {"median": statistics.median(ordered), "min": ordered[0], "max": ordered[-1], "runs": values}


def save(path, data):
    path = RESULTS / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
