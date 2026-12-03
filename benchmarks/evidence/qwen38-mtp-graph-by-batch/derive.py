# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Derive the Qwen3.8-Flash-Next ``nextn`` 3 graph terms by batch from terms.csv and the per-batch medians of
``../qwen38-mtp-graph/``.

Prints the batch ranges of ``crates/core/src/perfmodel/operators/qwen38.rs``:

- ``VERIFY_GRAPH_BY_BATCH_US``: the verify graph term of H200 TP4/EP4, B200 TP1 and B300 TP1 by batch;
- ``DRAFT_DECODE_GRAPH_BY_BATCH_US``: the B300 TP1 draft decode graph term by batch;
- the B300 TP1 rows of ``DRAFT_QSA_ATTENTION_US``.

A term is the cell's derivation (``../qwen38-mtp-graph/rollup.py``) per batch: other + idle in the graph window, minus
the model's own ops of family ``other`` in that forward. Method and sources: README.md.
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = HERE.parent / "qwen38-mtp-graph"
PER_BATCH_MIN = 10  # kept passes for a batch of its own
REGION_MIN = 5  # kept passes for a batch inside a region median (the cells' rule)
# The estimator's verify `other` ops per cell, and the draft decode graph's own ops (rollup.py).
OWN_VERIFY = {"447134": 154.1, "447675": 148.9, "447796": 156.3}
OWN_DRAFT_DECODE = 24.0
# The B300 TP1 draft QSA cell at 9-12 rows (nsys, DRAFT_QSA_ATTENTION_US).
B300_DRAFT_QSA_NSYS = (9, 12, 8.14, 1.809)


def wmedian(items):
    items = sorted(items)
    half, seen = sum(w for _, w in items) / 2, 0
    for value, weight in items:
        seen += weight
        if seen >= half:
            return value
    raise ValueError("empty")


def wls(points):
    """Least-squares line through (x, y, weight) points: (base, slope)."""
    total = sum(w for *_, w in points)
    mx = sum(x * w for x, _, w in points) / total
    my = sum(y * w for _, y, w in points) / total
    slope = sum(w * (x - mx) * (y - my) for x, y, w in points) / sum(
        w * (x - mx) ** 2 for x, _, w in points
    )
    return my - slope * mx, slope


def load():
    """terms.csv rows keyed by (system, graph) -> {bs: (term inputs)}, and the cells' per-batch medians."""
    terms = {}
    with open(HERE / "terms.csv", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["system"], int(row["tp"]), row["graph"], row["tracer"])
            terms.setdefault(key, {})[int(row["bs"])] = (
                float(row["other_idle_us"]),
                int(row["kept"]),
                float(row["qsa_attn_us"]) if row["qsa_attn_us"] else None,
                row["point"],
            )
    cells = {}
    for kind, point in (
        ("verify", "447134"),
        ("verify", "447675"),
        ("verify", "447796"),
        ("mtp", "447134"),
    ):
        cells[(kind, point)] = json.loads((CELLS / kind / f"{point}.json").read_text())
    return terms, cells


def cell_term(medians, label, own):
    """The cell: pass-weighted median over its batches (>= REGION_MIN kept) of other + idle, minus own ops."""
    rows = [
        (v["other"] + v["idle"] - own, v["kept"])
        for k, v in medians.items()
        if k.split("|")[0] == label and v["kept"] >= REGION_MIN
    ]
    return wmedian(rows)


def derive(terms, cells):
    verify, draft_decode = [], []
    # H200 TP4/EP4: batches of their own below the step, the cell (6727601, 7-10) at 5-10.
    h200 = terms[("h200_sxm", 4, "verify", "nsys")]
    h200_cell = cell_term(cells[("verify", "447796")], "verify", OWN_VERIFY["447796"])
    for bs in sorted(h200):
        if bs <= 4 and h200[bs][1] >= PER_BATCH_MIN:
            verify.append(
                (
                    "h200_sxm",
                    4,
                    bs,
                    bs,
                    round(h200[bs][0] - OWN_VERIFY["447796"], 1),
                    0.0,
                )
            )
    verify.append(("h200_sxm", 4, 5, 10, round(h200_cell, 1), 0.0))
    # B200 TP1: the cell's own captures per batch below the step, the 7-9 region median above.
    b200 = {
        int(k.split("|")[1]): (v["other"] + v["idle"] - OWN_VERIFY["447675"], v["kept"])
        for k, v in cells[("verify", "447675")].items()
        if k.startswith("verify|")
    }
    for bs in sorted(b200):
        if bs <= 6 and b200[bs][1] >= PER_BATCH_MIN:
            verify.append(("b200_sxm", 1, bs, bs, round(b200[bs][0], 1), 0.0))
    high = wmedian(
        [(t, k) for bs, (t, k) in b200.items() if 7 <= bs <= 9 and k >= REGION_MIN]
    )
    verify.append(("b200_sxm", 1, 7, 9, round(high, 1), 0.0))
    # B300 TP1: nsys at 1 request (job 1807862); the nsys cell as priced (9-12, rounded as in the table) plus the CUPTI
    # step from CUPTI's own 9-12 level at 2-6; the cell at 7-12.
    b300_nsys = terms[("b300_sxm", 1, "verify", "nsys")]
    for bs in sorted(b300_nsys):
        if b300_nsys[bs][1] >= PER_BATCH_MIN:
            verify.append(
                (
                    "b300_sxm",
                    1,
                    bs,
                    bs,
                    round(b300_nsys[bs][0] - OWN_VERIFY["447134"], 1),
                    0.0,
                )
            )
    b300 = terms[("b300_sxm", 1, "verify", "cupti")]
    b300_cell = cell_term(cells[("verify", "447134")], "verify", OWN_VERIFY["447134"])
    level = wmedian(
        [(t, k) for bs, (t, k, *_) in b300.items() if 9 <= bs <= 12 and k >= REGION_MIN]
    )
    for bs in sorted(b300):
        if 2 <= bs <= 6 and b300[bs][1] >= PER_BATCH_MIN:
            verify.append(
                (
                    "b300_sxm",
                    1,
                    bs,
                    bs,
                    round(round(b300_cell, 1) + b300[bs][0] - level, 1),
                    0.0,
                )
            )
    verify.append(("b300_sxm", 1, 7, 12, round(b300_cell, 1), 0.0))
    # B300 TP1 draft decode graph: nsys at 1 request; the line through CUPTI 2-8 on the nsys cell's level; the cell at
    # 9-12. The draft QSA the same way, CUPTI used directly.
    draft_nsys = terms[("b300_sxm", 1, "draft_decode", "nsys")]
    low_nsys = [bs for bs in sorted(draft_nsys) if draft_nsys[bs][1] >= PER_BATCH_MIN]
    for bs in low_nsys:
        draft_decode.append(
            ("b300_sxm", 1, bs, bs, round(draft_nsys[bs][0] - OWN_DRAFT_DECODE, 1), 0.0)
        )
    draft = terms[("b300_sxm", 1, "draft_decode", "cupti")]
    draft_cell = cell_term(cells[("mtp", "447134")], "draft", OWN_DRAFT_DECODE)
    draft_level = wmedian(
        [
            (t - OWN_DRAFT_DECODE, k)
            for bs, (t, k, *_) in draft.items()
            if 9 <= bs <= 12 and k >= REGION_MIN
        ]
    )
    shift = round(draft_cell, 1) - OWN_DRAFT_DECODE - draft_level
    low = [
        (bs, t + shift, k)
        for bs, (t, k, *_) in draft.items()
        if bs <= 8 and k >= PER_BATCH_MIN
    ]
    base, slope = wls(low)
    draft_decode.append(("b300_sxm", 1, 2, 8, round(base, 2), round(slope, 3)))
    draft_decode.append(("b300_sxm", 1, 9, 12, round(draft_cell, 1), 0.0))
    # B300 TP1 draft QSA per decode: CUPTI 2-8 directly (two decodes per graph); the nsys cell at 9-12.
    qbase, qslope = wls(
        [
            (bs, q / 2, k)
            for bs, (_, k, q, _) in draft.items()
            if bs <= 8 and k >= PER_BATCH_MIN
        ]
    )
    qsa = [
        ("b300_sxm", 1, bs, bs, round(draft_nsys[bs][2] / 2, 2), 0.0) for bs in low_nsys
    ]
    qsa += [
        ("b300_sxm", 1, 2, 8, round(qbase, 2), round(qslope, 3)),
        ("b300_sxm", 1, *B300_DRAFT_QSA_NSYS),
    ]
    checks = {
        "b300_cupti_verify_level_9_12": level,
        "b300_cupti_draft_level_9_12": draft_level,
        "cells": {
            "h200_tp4_verify": h200_cell,
            "b300_tp1_verify": b300_cell,
            "b300_tp1_draft_decode": draft_cell,
        },
        "draft_line_residuals": [round(y - base - slope * x, 2) for x, y, _ in low],
    }
    return verify, draft_decode, qsa, checks


def rust(rows):
    return "\n".join(
        f'    ("{s}", {tp}, {lo}, {hi}, {base!r}, {per!r}),'
        for s, tp, lo, hi, base, per in rows
    )


def main():
    verify, draft_decode, qsa, checks = derive(*load())
    print("VERIFY_GRAPH_BY_BATCH_US:\n" + rust(verify))
    print("DRAFT_DECODE_GRAPH_BY_BATCH_US:\n" + rust(draft_decode))
    print("DRAFT_QSA_ATTENTION_US (B300 TP1 rows):\n" + rust(qsa))
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
