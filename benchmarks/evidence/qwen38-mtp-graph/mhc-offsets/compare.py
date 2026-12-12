# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AISim's mHC price per verify forward against serving's mHC exclusive time, per cell and batch, in us.
Inputs (this directory): aisim_hc.txt (aisim_hc.py) and serving_<system>_tp<tp>.txt (mhc_excl.py on each cell's nsys
captures). Delta = AISim - serving; "weighted" is the mean over the cell's batches weighted by the serving passes kept.
Usage: python compare.py [DIR]"""
import re
import sys
from pathlib import Path

here = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
aisim = {}
for line in (here / "aisim_hc.txt").read_text().splitlines():
    m = re.match(r"(\S+) tp(\d+) verify\|(\d+) hc_total ([\d.]+)", line)
    if m:
        aisim[(m[1], int(m[2]), int(m[3]))] = float(m[4])
print("| cell | batch | serving passes | serving mHC kernels | serving mHC exclusive | AISim mHC | delta |")
print("| --- | --- | --- | --- | --- | --- | --- |")
summary = []
for path in sorted(here.glob("serving_*_tp*.txt")):
    system, tp = re.match(r"serving_(.+)_tp(\d+)\.txt", path.name).groups()
    system = {"b200": "b200_sxm", "b300": "b300_sxm", "h200": "h200_sxm"}.get(system, system)
    rows = []
    for line in path.read_text().splitlines():
        m = re.match(r"verify\|(\d+) kept (\d+) mhc_excl ([\d.]+) mhc_ksum [\d.]+ n_mhc_kernels ([\d.]+)", line)
        bs, kept, excl, kernels = int(m[1]), int(m[2]), float(m[3]), float(m[4])
        price = aisim[(system, int(tp), bs)]
        rows.append((kept, price - excl))
        print(f"| {system} TP{tp} | {bs} | {kept} | {kernels:.0f} | {excl:.1f} | {price:.1f} | {price - excl:+.1f} |")
    weighted = sum(k * d for k, d in rows) / sum(k for k, _ in rows)
    summary.append(f"| {system} TP{tp} | {min(d for _, d in rows):+.1f} .. {max(d for _, d in rows):+.1f} | {weighted:+.1f} |")
print("\n| cell | delta range over batches | pass-weighted delta |\n| --- | --- | --- |")
print("\n".join(summary))
