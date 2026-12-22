"""Kernel variants that were tried and rejected, kept as edits to the current code so that the comparison can
be repeated. Writes results/kernel_experiments.json.
"""

from common import environment, save
from versions import built, compare

KERNELS, HOST = "src/metal/kernels.metal", "src/metal/metal_backend.cpp"


def rows_per_thread(n):
    """Every quadgroup computes n rows at once, so that loaded inputs can be reused n times."""
    return [
        (HOST, "kRowsPerGroup = 8;", f"kRowsPerGroup = {8 * n};"),
        (KERNELS, "kRowsPerGroup = 8;", f"kRowsPerGroup = {8 * n};"),
        (KERNELS, "group.x * kRowsPerGroup + quad;", f"group.x * kRowsPerGroup + quad * {n};"),
        (KERNELS, "    float sum = 0;\n    for (uint b = begin; b < end; ++b) sum += Format::dot(w, first + b, input + b * 8);\n"
                  "    sum = quad_sum(sum);\n    if (p.has_bias) sum += float(bias[row]);\n"
                  "    if (part == 0) y[group.y * p.rows + row] = sum;\n",
         f"    float sum[{n}] = {{}};\n    for (uint b = begin; b < end; ++b)\n        for (uint r = 0; r < {n}; ++r)\n"
         "            sum[r] += Format::dot(w, first + r * blocks + b, input + b * 8);\n"
         f"    for (uint r = 0; r < {n}; ++r) {{\n        float total = quad_sum(sum[r]);\n"
         "        if (p.has_bias) total += float(bias[row + r]);\n"
         "        if (part == 0) y[group.y * p.rows + row + r] = total;\n    }\n"),
    ]  # fmt: skip


def tile_positions(n):
    """The prefill kernel computes tiles of 32 rows by n positions."""
    return [(file, "kTilePositions = 16;", f"kTilePositions = {n};") for file in (HOST, KERNELS)]


VARIANTS = {
    "current": [],
    "2 rows per thread": rows_per_thread(2),
    "4 rows per thread": rows_per_thread(4),
    "8-position tiles": tile_positions(8),
    "32-position tiles": tile_positions(32),
}


def main():
    with built({name: ("HEAD", edits) for name, edits in VARIANTS.items()}) as executables:
        speeds = compare(executables, ("q4",))
    for name, speed in speeds.items():
        print(f"{name:20} decode {speed['q4']['decode']['median']:7.1f}  prefill {speed['q4']['prefill']['median']:7.0f}")
    save("kernel_experiments.json", {"environment": environment(), "prompt_tokens": 512, "variants": speeds})


if __name__ == "__main__":
    main()
