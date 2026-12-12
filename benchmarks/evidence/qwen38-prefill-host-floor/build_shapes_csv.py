# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write shapes.csv from the launch-cost summaries in ai-dynamo/aisim-data-internal.

Usage: build_shapes_csv.py DATASET_ROOT OUT_CSV

DATASET_ROOT is a local copy of the dataset holding these files (see README.md
for the revisions):

  evidence/data/host/Qwen3.8-Flash-Next/launchcost-summary.json   (Blackwell, 32-512 tokens)
  evidence/data/host/Qwen3.8-Flash-Next/gpubound-summary.json     (Blackwell, 2048-4096 tokens)
  evidence/data/host/Qwen3.8-Flash-Next/h200_sxm/sglang/0.5.23/tp{2,4}/summary.json

Only per-shape numbers are copied; node and host fields are left out.
"""

import csv
import json
import sys
from pathlib import Path

BLACKWELL_REVISION = "f50d7ab17f622aa55b7e1df830ca64f2d03c70f8"
H200_REVISION = "684c7121e2e468b30a88f3d38b259673b0d95a2a"
BASE = "evidence/data/host/Qwen3.8-Flash-Next"
BLACKWELL = {"launchcost": f"{BASE}/launchcost-summary.json", "gpubound": f"{BASE}/gpubound-summary.json"}
H200 = {
    (2, 2, 6712269): f"{BASE}/h200_sxm/sglang/0.5.23/tp2/summary.json",
    (4, 4, 6712278): f"{BASE}/h200_sxm/sglang/0.5.23/tp4/summary.json",
}
COLUMNS = [
    "system",
    "tp",
    "ep",
    "set",
    "new_tokens_per_request",
    "requests",
    "tokens",
    "wall_ms_median",
    "wall_ms_p10",
    "wall_ms_p90",
    "wall_forwards",
    "gpu_busy_ms",
    "gpu_busy_excl_collectives_ms",
    "launches",
    "us_per_launch",
    "host_bound_fraction",
    "host_bound",
    "job",
    "source_revision",
    "source_file",
]


def row(**values) -> dict:
    wall = values["wall_ms_median"]
    launches = int(values["launches"])
    us = wall * 1000.0 / launches
    if abs(us - values.pop("us_per_launch_source")) > 1e-6:
        raise SystemExit(f"us per launch does not match its source: {values}")
    fraction = values["host_bound_fraction"]
    return {
        **values,
        "tokens": values["new_tokens_per_request"] * values["requests"],
        "wall_ms_median": f"{wall:.4f}",
        "wall_ms_p10": f"{values['wall_ms_p10']:.4f}",
        "wall_ms_p90": f"{values['wall_ms_p90']:.4f}",
        "gpu_busy_ms": f"{values['gpu_busy_ms']:.4f}",
        "gpu_busy_excl_collectives_ms": f"{values['gpu_busy_excl_collectives_ms']:.4f}",
        "launches": launches,
        "us_per_launch": f"{us:.3f}",
        "host_bound_fraction": f"{fraction:.3f}",
        "host_bound": "yes" if fraction >= 0.5 else "no",
    }


def blackwell_rows(root: Path) -> list[dict]:
    rows = []
    for name, rel in BLACKWELL.items():
        for key, cell in json.loads((root / rel).read_text()).items():
            for s in cell["shapes"]:
                fraction = s["fraction_forwards_gpu_busy_below_50pct_nsys"]
                if s["host_bound"] != (fraction >= 0.5):
                    raise SystemExit(f"{key} {s['length']}x{s['batch']}: host-bound flag disagrees with its rule")
                if s["tokens"] != s["length"] * s["batch"]:
                    raise SystemExit(f"{key} {s['length']}x{s['batch']}: tokens is not length x batch")
                rows.append(
                    row(
                        system=cell["system"],
                        tp=cell["tp"],
                        ep=cell["ep"],
                        set=name,
                        new_tokens_per_request=s["length"],
                        requests=s["batch"],
                        wall_ms_median=s["wall_ms"]["median"],
                        wall_ms_p10=s["wall_ms"]["p10"],
                        wall_ms_p90=s["wall_ms"]["p90"],
                        wall_forwards=s["wall_ms"]["forwards"],
                        gpu_busy_ms=s["gpu_kernel_busy_us_nsys_median"] / 1000.0,
                        gpu_busy_excl_collectives_ms=s["gpu_kernel_busy_excl_collectives_us_nsys_median"] / 1000.0,
                        launches=s["launches_median"]["total"],
                        us_per_launch_source=s["us_per_launch"],
                        host_bound_fraction=fraction,
                        job=cell["job_id"],
                        source_revision=BLACKWELL_REVISION,
                        source_file=f"{rel}#{key}",
                    )
                )
    return rows


def h200_rows(root: Path) -> list[dict]:
    rows = []
    for (tp, ep, job), rel in H200.items():
        for s in json.loads((root / rel).read_text())["cells"]:
            fpm, nsys = s["fpm"], s["nsys"]
            rows.append(
                row(
                    system="h200_sxm",
                    tp=tp,
                    ep=ep,
                    set="launchcost",
                    new_tokens_per_request=s["length"],
                    requests=s["batch"],
                    wall_ms_median=fpm["wall_ms"]["median"],
                    wall_ms_p10=fpm["wall_ms"]["p10"],
                    wall_ms_p90=fpm["wall_ms"]["p90"],
                    wall_forwards=fpm["wall_ms"]["n"],
                    gpu_busy_ms=nsys["gpu_busy_ms"]["median"],
                    gpu_busy_excl_collectives_ms=s["host_bound_excluding_nccl"]["gpu_busy_ms_median"],
                    launches=nsys["extend"]["launches"]["median"],
                    us_per_launch_source=s["us_per_launch"],
                    host_bound_fraction=s["host_bound"]["fraction_kept"],
                    job=job,
                    source_revision=H200_REVISION,
                    source_file=rel,
                )
            )
    return rows


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = blackwell_rows(root) + h200_rows(root)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} shapes -> {out}")


if __name__ == "__main__":
    main()
