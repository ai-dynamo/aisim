# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pool the scored points of one build per cell (system, TP/EP) and print the phase MAPE % (signed bias %).

With a baseline directory, each entry reads "baseline -> build (bias of the build)". A cross marks a MAPE above the
pass line (prefill 11 %, verify, draft and draft extend 6 %).
Usage: summarize.py DIR [BASE_DIR]
DIR and BASE_DIR hold the <point>.json outputs of score_point.sh for one build each; the cell comes from each output's
label (for example gb300-tp4-ep4-c3)."""

import collections
import glob
import json
import math
import re
import sys

PASS_LINE = {"prefill": 11, "verify": 6, "draft": 6, "draft_extend": 6}
LABEL = re.compile(r"^([a-z0-9]+)-tp(\d+)-ep(\d+)-c\d+$")


def cell(label):
    sku, tp, ep = LABEL.match(label).groups()
    return f"{sku.upper()} TP{tp}" + (f"/EP{ep}" if int(ep) > 1 else "")


def pool(directory):
    cells = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0]))
    for path in glob.glob(f"{directory}/*.json"):
        with open(path) as f:
            result = json.load(f)
        for phase, value in result["phases"].items():
            acc, x = value["accumulator"], cells[cell(result["label"])][phase]
            x[0] += acc["n"]
            x[1] += acc["sum_ape"]
            x[2] += acc["sum_sq_ape"]
            x[3] += acc["sum_signed"]
    out = {}
    for name, phases in cells.items():
        for phase, (n, s, ss, sg) in phases.items():
            if n:
                m = s / n
                out[(name, phase)] = (m, math.sqrt(max(ss / n - m * m, 0) / n), sg / n)
    return out


build = pool(sys.argv[1])
base = pool(sys.argv[2]) if len(sys.argv) > 2 else None
print("| Cell | " + " | ".join(PASS_LINE) + " |")
print("|---" * (len(PASS_LINE) + 1) + "|")
for name in sorted({c for c, _ in build}, key=lambda c: (c.split()[0], c)):
    row = []
    for phase, line in PASS_LINE.items():
        if (name, phase) not in build:
            row.append("-")
            continue
        m, _, bias = build[(name, phase)]
        before = f"{base[(name, phase)][0]:.1f} → " if base and (name, phase) in base else ""
        row.append(f"{before}{m:.1f}{'' if m <= line else ' ✗'} ({bias:+.1f})")
    print(f"| {name} | " + " | ".join(row) + " |")
