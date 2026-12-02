# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recompute the Qwen3.8-Flash-Next prefill host floor from shapes.csv.

Usage: recompute.py [SHAPES_CSV]

Prints, per system and TP/EP cell, the launch counts and host us per launch of
PREFILL_LAUNCH_COST, and the exposed share PREFILL_HOST_EXPOSED, both in
crates/core/src/perfmodel/operators/qwen38.rs. The rules are in README.md.
"""

import csv
import sys
from pathlib import Path
from statistics import mean, median

SHAPES = Path(__file__).with_name("shapes.csv")
# Per-request new tokens from which a forward runs the long launch count
# (PREFILL_LONG_TOKENS in qwen38.rs).
LONG_TOKENS = 128
SINGLE = "single-request host-bound shapes"
ALL = "all shapes (no single-request host-bound shape)"


def load(path: Path = SHAPES) -> list[dict]:
    rows = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            row = {
                **r,
                "tp": int(r["tp"]),
                "ep": int(r["ep"]),
                "length": int(r["new_tokens_per_request"]),
                "requests": int(r["requests"]),
                "wall_ms": float(r["wall_ms_median"]),
                "gpu_ms": float(r["gpu_busy_ms"]),
                "launches": int(r["launches"]),
                "host_bound": r["host_bound"] == "yes",
            }
            row["us"] = row["wall_ms"] * 1000.0 / row["launches"]
            if abs(row["us"] - float(r["us_per_launch"])) > 1e-3:
                raise ValueError(f"us_per_launch disagrees with wall / launches: {r}")
            if row["host_bound"] != (float(r["host_bound_fraction"]) >= 0.5):
                raise ValueError(f"host_bound disagrees with host_bound_fraction: {r}")
            rows.append(row)
    return rows


def _one(values: set[int], what: str) -> int:
    if len(values) != 1:
        raise ValueError(f"{what}: expected one launch count, got {sorted(values)}")
    return values.pop()


def launch_cost(rows: list[dict]) -> dict[tuple[str, int, int], dict]:
    """Per cell: launches below and from LONG_TOKENS and host us per launch.

    Host us per launch is the median, over the cell's single-request
    host-bound launch-cost shapes, of FPM wall / launches; a cell with none
    takes the median over all its launch-cost shapes. Launch counts are the
    single-request ones.
    """
    cells: dict[tuple[str, int, int], list[dict]] = {}
    for r in rows:
        if r["set"] == "launchcost":
            cells.setdefault((r["system"], r["tp"], r["ep"]), []).append(r)
    table = {}
    for cell, shapes in cells.items():
        single = [r for r in shapes if r["requests"] == 1]
        used = [r for r in single if r["host_bound"]]
        rule = SINGLE
        if not used:
            used, rule = shapes, ALL
        us = median(r["us"] for r in used)
        table[cell] = {
            "short": _one({r["launches"] for r in single if r["length"] < LONG_TOKENS}, f"{cell} short"),
            "long": _one({r["launches"] for r in single if r["length"] >= LONG_TOKENS}, f"{cell} long"),
            "us_unrounded": us,
            "us": round(us, 1),
            "rule": rule,
            "shapes": [(r["length"], r["requests"]) for r in used],
        }
    return table


def exposed_share(rows: list[dict], table: dict) -> dict:
    """PREFILL_HOST_EXPOSED: mean of (W - G) / H over the GPU-bound TP1 shapes.

    H = the shape's launches x the cell's committed (rounded) us per launch.
    TP>1 shapes are left out: rank 0's GPU spins in collectives there, so G is
    not its compute.
    """
    shares: dict[str, list[float]] = {}
    for r in rows:
        if r["set"] != "gpubound" or r["tp"] != 1:
            continue
        host_ms = r["launches"] * table[(r["system"], r["tp"], r["ep"])]["us"] / 1000.0
        shares.setdefault(r["system"], []).append((r["wall_ms"] - r["gpu_ms"]) / host_ms)
    every = [s for v in shares.values() for s in v]
    return {
        "b": round(mean(every), 3),
        "b_unrounded": mean(every),
        "shapes": len(every),
        "median_by_system": {k: median(v) for k, v in shares.items()},
    }


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else SHAPES
    rows = load(path)
    table = launch_cost(rows)
    print("| System | TP / EP | Launches (< 128 / >= 128 tokens) | Host us per launch | Unrounded | Rule | Shapes |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for (system, tp, ep), c in table.items():
        shapes = ", ".join(f"{n}x{b}" for n, b in c["shapes"])
        print(
            f"| {system} | {tp} / {ep} | {c['short']} / {c['long']} | {c['us']} | {c['us_unrounded']:.3f} "
            f"| {c['rule']} | {shapes} |"
        )
    share = exposed_share(rows, table)
    medians = ", ".join(f"{k} {v:.3f}" for k, v in share["median_by_system"].items())
    print(
        f"\nPREFILL_HOST_EXPOSED = {share['b']} (mean {share['b_unrounded']:.4f} of "
        f"{share['shapes']} GPU-bound TP1 shapes; per-system medians {medians})"
    )


if __name__ == "__main__":
    main()
