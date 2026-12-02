# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recompute the Qwen3.8-Flash-Next MTP decode-iteration terms from buckets.csv and fpm_bybs.csv.

Prints, per system and TP/EP size, the fixed part and the per-request part of each verify_post kernel type
(sampling, GDN state commit, other eager kernels), the in-span host idle and the measured batch range, as the
``MTP_ITERATION_US`` rows of ``crates/core/src/perfmodel/operators/qwen38.rs``; then the model against the
profiler-free FPM (wall - device) at every batch the FPM captures of the cell's GDN verify lane and state dtype hold.

Method (README.md): buckets are batch sizes (running requests) with at least ``N_MIN`` traced iterations. Per kernel
type the per-request part is the median over the buckets above the smallest one of the slope from the smallest
bucket's mean, and the fixed part is the smallest bucket's mean minus its batch times that; a negative slope is noise
around a flat type, priced at the median bucket mean. A cell with one bucket takes the per-request parts of
``BORROW``. The idle is the median of the bucket medians, leaving out the buckets whose traced span - windows lies more
than ``CLOSE_PCT`` from the FPM median at the same batch; a bucket without an FPM batch of ``FPM_MIN_STEPS`` steps is
kept unchecked. When every bucket is left out, the idle is the FPM median minus the traced kernels.
"""

import csv
import decimal
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
N_MIN = 5
CLOSE_PCT = 5.0
FPM_MIN_STEPS = 50
TYPES = ("sampling", "commit", "other")
# One-bucket cells: "per-request part from B300 (same SM103 kernels)", the B300 row of the same TP/EP size.
BORROW = {("gb300", 1, 1): ("b300_sxm", 1, 1), ("gb300", 4, 4): ("b300_sxm", 4, 4)}


def load():
    buckets = defaultdict(dict)
    with open(HERE / "buckets.csv", newline="") as f:
        for r in csv.DictReader(f):
            buckets[(r["system"], int(r["tp"]), int(r["ep"]))][int(r["bs"])] = r
    # The GDN verify lane and state dtype each cell served with (its traces); an FPM capture served on another lane or
    # dtype is another deployment, which the cell does not price, so it is left out.
    lanes = {cell: {(r["gdn_verify_lane"], r["ssm_dtype"]) for r in rows.values()} for cell, rows in buckets.items()}
    assert all(len(lane) == 1 for lane in lanes.values()), lanes
    fpm = defaultdict(lambda: defaultdict(dict))
    with open(HERE / "fpm_bybs.csv", newline="") as f:
        for r in csv.DictReader(f):
            cell = (r["system"], int(r["tp"]), int(r["ep"]))
            if (r["gdn_verify_lane"], r["ssm_dtype"]) in lanes[cell]:
                fpm[cell][r["capture"]][int(r["bs"])] = r
    return buckets, fpm


def closes(trace_us, fpm_row):
    """``None`` without an FPM bucket of enough steps, else whether the trace lies within CLOSE_PCT of it."""
    if fpm_row is None or int(fpm_row["n"]) < FPM_MIN_STEPS:
        return None
    median = float(fpm_row["wall_minus_device_median_us"])
    return abs(trace_us - median) <= CLOSE_PCT / 100 * median


def derive(buckets, fpm):
    table = {}
    order = sorted(buckets, key=lambda cell: cell in BORROW)  # borrowing cells after their sources
    for cell in order:
        rows = buckets[cell]
        used = sorted(b for b, r in rows.items() if int(r["n"]) >= N_MIN)
        b0 = used[0]

        def mean(b, t):
            return float(rows[b][f"{t}_mean_us"])

        parts = {}
        for t in TYPES:
            if len(used) > 1:
                p = statistics.median((mean(b, t) - mean(b0, t)) / (b - b0) for b in used[1:])
            else:
                p = table[BORROW[cell]]["parts"][t][1]
            if p < 0:
                parts[t] = (statistics.median(mean(b, t) for b in used), 0.0)
            else:
                parts[t] = (mean(b0, t) - b0 * p, p)
        own = fpm[cell][rows[b0]["fpm_capture"]]
        # Leave out the buckets that fail the closure; keep the closing ones and those the FPM cannot check (None).
        ok = [b for b in used if closes(float(rows[b]["span_minus_windows_median_us"]), own.get(b)) is not False]
        if ok:
            idle = statistics.median(float(rows[b]["idle_in_span_median_us"]) for b in ok)
        else:
            idle = statistics.median(
                float(own[b]["wall_minus_device_median_us"]) - float(rows[b]["kernels_union_median_us"])
                for b in used
                if b in own
            )
        table[cell] = {
            "parts": parts,
            "idle": idle,
            "range": (used[0], used[-1]),
            "closing": ok,
        }
    return table


def rounded(table):
    """The table as the Rust source holds it: fixed parts and idle to 0.1 us, per-request parts to 0.01 us."""
    return {
        cell: {
            "parts": tuple((round(f, 1), round(p, 2)) for f, p in (c["parts"][t] for t in TYPES)),
            "idle": round(c["idle"], 1),
            "range": c["range"],
        }
        for cell, c in table.items()
    }


def model_us(cell_table, requests):
    return sum(f + p * requests for f, p in cell_table["parts"]) + cell_table["idle"]


def main():
    buckets, fpm = load()
    table = rounded(derive(buckets, fpm))
    print("MTP_ITERATION_US rows (system, tp, ep, [(fixed, per request) sampling, commit, other], idle, (lo, hi)):")
    for (system, tp, ep), c in sorted(table.items()):
        parts = ", ".join(f"({f:.1f}, {p:.2f})" for f, p in c["parts"])
        print(f'    ("{system}", {tp}, {ep}, [{parts}], {c["idle"]:.1f}, {c["range"]}),')
    print("\nModel - FPM median (wall - device), % per batch; * = outside the measured batch range:")
    for cell, c in sorted(table.items()):
        lo, hi = c["range"]
        for capture, rows in sorted(fpm[cell].items()):
            cells = []
            for b in sorted(rows):
                median = float(rows[b]["wall_minus_device_median_us"])
                star = "" if lo <= b <= hi else "*"
                cells.append(f"{b}{star}:{(model_us(c, b) - median) / median * 100:+.1f}")
            print(f"  {cell[0]} TP{cell[1]}/EP{cell[2]} {capture}: " + " ".join(cells))
    print("\nPer cell, model - FPM median (%) over every FPM batch, inside and outside the measured batch range:")
    print("\n".join(residual_table(table, fpm)))


def residual_table(table, fpm):
    """The README's model-against-FPM table, one Markdown line each, cells sorted."""
    lines = ["| Cell | Inside the measured requests | Extrapolated |", "| --- | --- | --- |"]
    for cell, (inside, outside) in sorted(residuals(table, fpm).items()):
        lines.append(f"| {cell[0]} TP{cell[1]}/EP{cell[2]} | {span(inside)} | {span(outside, with_batches=True)} |")
    return lines


def residuals(table, fpm):
    """Per cell: (inside, outside) lists of (batch, model - FPM median in %) over every FPM capture of the cell."""
    out = {}
    for cell, c in table.items():
        lo, hi = c["range"]
        inside, outside = [], []
        for rows in fpm[cell].values():
            for b, row in rows.items():
                median = float(row["wall_minus_device_median_us"])
                (inside if lo <= b <= hi else outside).append((b, (model_us(c, b) - median) / median * 100))
        out[cell] = (inside, outside)
    return out


def span(points, with_batches=False):
    """``lo..hi %`` of the residuals (one decimal, rounded half away from zero), with the batches when asked."""
    if not points:
        return "-"
    values = [round_half_away(v) for _, v in points]
    text = f"{min(values):+.1f} %" if min(values) == max(values) else f"{min(values):+.1f}..{max(values):+.1f} %"
    if with_batches:
        text += f" ({batches(sorted({b for b, _ in points}))})"
    return text


def round_half_away(value):
    return float(decimal.Decimal(repr(value)).quantize(decimal.Decimal("0.1"), rounding=decimal.ROUND_HALF_UP))


def batches(values):
    """Contiguous runs of batch sizes, as ``1-8, 13-24``."""
    runs = []
    for b in values:
        if runs and b == runs[-1][1] + 1:
            runs[-1][1] = b
        else:
            runs.append([b, b])
    return ", ".join(f"{a}" if a == z else f"{a}-{z}" for a, z in runs)


if __name__ == "__main__":
    main()
