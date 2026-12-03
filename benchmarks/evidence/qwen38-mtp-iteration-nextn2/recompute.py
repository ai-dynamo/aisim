# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recompute the Qwen3.8-Flash-Next MTP terms at nextn 2 from buckets.csv, fpm_bybs.csv and graph_terms.csv.

Prints the ``nextn`` 2 constants of ``crates/core/src/perfmodel/operators/qwen38.rs``:

- ``MTP_ITERATION_NEXTN2_US``: per measured range of running requests, the fixed and per-request parts of each
  verify_post kernel type (sampling, GDN state commit, other eager kernels), the in-span host idle and the range;
- ``MTP_GRAPH_NEXTN2_US``: per measured range, the draft-extend and draft-decode graph terms per replay;
- ``VERIFY_GRAPH_NEXTN2_US``: per measured range, the verify graph term per replay;
- ``DRAFT_QSA_ATTENTION_NEXTN2_US``: per measured range, the draft decode's QSA call apart from its GEMMs;

then the iteration model (inside a range its line, interpolated between two ranges, extrapolated outside) against the
profiler-free FPM wall - device time at every batch the FPM holds, and the nsys capture of the B200 point (job 3144237,
a validation, not an input) against the CUPTI capture its row comes from. Method: README.md.
"""

import csv
import decimal
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
N_MIN = 5
FPM_MIN = 10
TYPES = ("sampling", "commit", "other")

B200 = ("b200_sxm", 1, 1)
GB300 = ("gb300", 1, 1)
# Traced captures: (cell, job, capture). The FPM tables are keyed by capture, the traced tables by job.
B200_TRACE = (B200, "3142950", "447673-s42-c24")
B200_NSYS = (B200, "3144237", "447673-s42-c24")
GB300_LOW = (GB300, "2545227", "447619-s42-c36")
GB300_HIGH = (GB300, "2544362", "447621-s42-c80")
# The B200 idle: buckets with at least this many traced iterations, and 1 request left out: its traced
# iterations are profiler-stalled (the FPM inside the windows lies about 500 us above the FPM outside them).
B200_IDLE_TRACE_MIN = 10
B200_IDLE_LEFT_OUT = {1}
# GB300 below 36 requests: the iteration total is the profiler-free FPM of phase A at these batches (1 request is left
# out: its steps hold multi-ms stalls, mean 983 us against a median of 460 us), split by the traced kernel shares at
# SHARE_BATCHES.
LOW_FIT_BATCHES = range(2, 13)
SHARE_BATCHES = (11, 12)
# Graph terms fitted as a line over their measured batches; every other term is flat.
SLOPED = {(GB300_HIGH[1], "draft_decode")}
# The draft QSA: B200 a line through its batches; GB300 below flat; GB300 above its measured median at the first batch
# and, from the next batch on, the line through the batches above the first (the point it overrides is left out).
QSA_FLAT = {GB300_LOW[1]}
QSA_FIRST_BATCH_MEDIAN = {GB300_HIGH[1]}
# The validation compares batches with at least this many iterations in both captures.
VALIDATION_MIN = 10
# The verify graph at nextn 2 reads the nsys captures only (CUPTI splits its kernel and idle time differently from
# nsys): per deployment the nextn-3 nsys cells of ``VERIFY_GRAPH_US`` (../qwen38-mtp-graph/, measured at 4 verify tokens
# per request) at the batches they stand for, ``((lo, hi), us)``, and the nsys jobs measured at nextn 2.
NEXTN3_VERIFY = {B200: ((3, 6), 291.3), GB300: ((2, 2), 267.1)}
VERIFY_NSYS = {B200: B200_NSYS[1]}


def load():
    buckets = defaultdict(dict)
    with open(HERE / "buckets.csv", newline="") as f:
        for r in csv.DictReader(f):
            buckets[r["job"]][int(r["bs"])] = r
    fpm = defaultdict(dict)
    with open(HERE / "fpm_bybs.csv", newline="") as f:
        for r in csv.DictReader(f):
            fpm[r["capture"]][int(r["bs"])] = r
    graph = defaultdict(dict)
    with open(HERE / "graph_terms.csv", newline="") as f:
        for r in csv.DictReader(f):
            graph[r["job"]][int(r["bs"])] = r
    return buckets, fpm, graph


def per_request(rows):
    """Per kernel type ``(fixed, per_request)`` from the bucket means (the nextn-3 method), and the buckets used."""
    used = sorted(b for b, r in rows.items() if int(r["n"]) >= N_MIN)
    b0 = used[0]

    def mean(b, t):
        return float(rows[b][f"{t}_mean_us"])

    parts = {}
    for t in TYPES:
        p = statistics.median((mean(b, t) - mean(b0, t)) / (b - b0) for b in used[1:])
        parts[t] = (
            (statistics.median(mean(b, t) for b in used), 0.0)
            if p < 0
            else (mean(b0, t) - b0 * p, p)
        )
    return parts, used


def implied_idle(rows, buckets):
    """The profiler-free FPM wall - device median minus the traced kernel union median, median over ``buckets``."""
    return statistics.median(
        float(rows[b]["fpm_wall_minus_device_median_us"])
        - float(rows[b]["kernels_union_median_us"])
        for b in buckets
    )


def ols(points):
    """``(base, slope)`` of the least-squares line through ``(x, y)`` points."""
    xm = statistics.fmean(x for x, _ in points)
    ym = statistics.fmean(y for _, y in points)
    slope = sum((x - xm) * (y - ym) for x, y in points) / sum(
        (x - xm) ** 2 for x, _ in points
    )
    return ym - slope * xm, slope


def wfit(points):
    """``(base, slope)`` of the least-squares line through ``(x, y, weight)`` points."""
    w = sum(k for *_, k in points)
    xm = sum(k * x for x, _, k in points) / w
    ym = sum(k * y for _, y, k in points) / w
    slope = sum(k * (x - xm) * (y - ym) for x, y, k in points) / sum(
        k * (x - xm) ** 2 for x, _, k in points
    )
    return ym - slope * xm, slope


def wmedian(points):
    """The weighted median of ``(value, weight)`` points (the lower one at an even split)."""
    points = sorted(points)
    half, seen = sum(k for _, k in points) / 2, 0
    for value, k in points:
        seen += k
        if seen >= half:
            return value
    raise ValueError("no points")


def iteration(buckets, fpm):
    """The iteration rows: ``[(cell, parts, idle, (lo, hi), capture)]``, ordered by cell and range."""
    rows = []
    # B200 TP1 (provisional) and GB300 TP1 above: traced kernel parts, FPM-implied idle.
    traced = buckets[B200_TRACE[1]]
    parts, used = per_request(traced)
    idle_buckets = [
        b
        for b in used
        if int(traced[b]["n"]) >= B200_IDLE_TRACE_MIN
        and int(traced[b]["fpm_n"]) >= FPM_MIN
        and b not in B200_IDLE_LEFT_OUT
    ]
    rows.append(
        (
            B200,
            parts,
            implied_idle(traced, idle_buckets),
            (used[0], used[-1]),
            B200_TRACE[2],
        )
    )
    traced = buckets[GB300_HIGH[1]]
    parts, used = per_request(traced)
    idle_buckets = [b for b in used if int(traced[b]["fpm_n"]) >= FPM_MIN]
    high = (
        GB300,
        parts,
        implied_idle(traced, idle_buckets),
        (used[0], used[-1]),
        GB300_HIGH[2],
    )
    # GB300 TP1 below: the FPM total fitted over LOW_FIT_BATCHES, less the FPM-implied idle, split by kernel shares.
    traced = buckets[GB300_LOW[1]]
    used = sorted(b for b, r in traced.items() if int(r["n"]) >= N_MIN)
    idle = implied_idle(traced, [b for b in used if int(traced[b]["fpm_n"]) >= FPM_MIN])
    total = fpm[GB300_LOW[2]]
    base, slope = ols(
        [(b, float(total[b]["wall_minus_device_median_us"])) for b in LOW_FIT_BATCHES]
    )
    time = {
        t: sum(
            int(traced[b]["n"]) * float(traced[b][f"{t}_mean_us"])
            for b in SHARE_BATCHES
        )
        for t in TYPES
    }
    share = {t: time[t] / sum(time.values()) for t in TYPES}
    parts = {t: (share[t] * (base - idle), share[t] * slope) for t in TYPES}
    low = (GB300, parts, idle, (LOW_FIT_BATCHES[0], LOW_FIT_BATCHES[-1]), GB300_LOW[2])
    return [*rows, low, high]


def graph_terms(graph):
    """The draft graph ranges: ``[(cell, (lo, hi), (extend base, per), (decode base, per))]``."""
    out = []
    for cell, job, _ in (B200_TRACE, GB300_LOW, GB300_HIGH):
        rows = graph[job]
        lines = {}
        for term in ("draft_extend", "draft_decode"):
            points = [
                (b, float(r[f"{term}_term_us"]), int(r[f"kept_{term}"]))
                for b, r in sorted(rows.items())
            ]
            if (job, term) in SLOPED:
                lines[term] = wfit(points)
            else:
                lines[term] = (wmedian([(y, k) for _, y, k in points]), 0.0)
        out.append(
            (cell, (min(rows), max(rows)), lines["draft_extend"], lines["draft_decode"])
        )
    return out


def draft_qsa(graph):
    """The draft QSA ranges: ``[(cell, (lo, hi), base, per_row)]``."""
    out = []
    for cell, job, _ in (B200_TRACE, GB300_LOW, GB300_HIGH):
        rows = graph[job]
        points = [
            (b, float(r["draft_qsa_per_decode_us"]), int(r["kept_draft_decode"]))
            for b, r in sorted(rows.items())
        ]
        lo, hi = min(rows), max(rows)
        if job in QSA_FLAT:
            out.append((cell, (lo, hi), wmedian([(y, k) for _, y, k in points]), 0.0))
        elif job in QSA_FIRST_BATCH_MEDIAN:
            out.append((cell, (lo, lo), points[0][1], 0.0))
            out.append((cell, (lo + 1, hi), *wfit(points[1:])))
        else:
            out.append((cell, (lo, hi), *wfit(points)))
    return out


def verify_terms(graph):
    """The verify graph ranges: ``[(cell, (lo, hi), us, from_nextn3)]``: the nextn-3 cell, then the pass-weighted
    median of each nsys capture at nextn 2 over its batches."""
    out = []
    for cell in (B200, GB300):
        span, us = NEXTN3_VERIFY[cell]
        out.append((cell, span, us, True))
        if cell in VERIFY_NSYS:
            rows = graph[VERIFY_NSYS[cell]]
            median = wmedian(
                [
                    (float(r["verify_term_us"]), int(r["kept_verify"]))
                    for r in rows.values()
                ]
            )
            out.append((cell, (min(rows), max(rows)), median, False))
    return out


def cupti_verify(graph):
    """The verify term of each CUPTI capture (pass-weighted median), which the constants do not use."""
    return {
        job: wmedian(
            [
                (float(r["verify_term_us"]), int(r["kept_verify"]))
                for r in graph[job].values()
            ]
        )
        for _, job, _ in (B200_TRACE, GB300_LOW, GB300_HIGH)
    }


def rounded(table):
    """The constants as the Rust source holds them."""
    iteration_rows, graph_rows, qsa_rows, verify_rows = table
    return (
        [
            (
                cell,
                tuple((round(f, 1), round(p, 2)) for f, p in (parts[t] for t in TYPES)),
                round(idle, 1),
                span,
            )
            for cell, parts, idle, span, _ in iteration_rows
        ],
        [
            (
                cell,
                span,
                *(
                    ((round(b, 1), 0.0) if p == 0 else (round(b, 2), round(p, 3)))
                    for b, p in (ext, dec)
                ),
            )
            for cell, span, ext, dec in graph_rows
        ],
        [(cell, span, round(b, 2), round(p, 3)) for cell, span, b, p in qsa_rows],
        [
            (cell, span, round(us, 1), from_nextn3)
            for cell, span, us, from_nextn3 in verify_rows
        ],
    )


def derive(buckets, fpm, graph):
    return (
        iteration(buckets, fpm),
        graph_terms(graph),
        draft_qsa(graph),
        verify_terms(graph),
    )


def ranged(ranges, r):
    """The iteration model of one part: ``ranges`` are ``(lo, hi, base, per)``; inside a range its line, between two
    ranges the straight line between their nearer ends, outside every range the nearest range's line."""
    below = [x for x in ranges if x[0] <= r]
    above = [x for x in ranges if x[1] >= r]
    if below and above and below[-1] is above[0]:
        lo, hi, base, per = below[-1]
        return base + per * r
    if below and above:
        (_, x0, b0, p0), (x1, _, b1, p1) = below[-1], above[0]
        y0, y1 = b0 + p0 * x0, b1 + p1 * x1
        return y0 + (y1 - y0) * (r - x0) / (x1 - x0)
    lo, hi, base, per = (below or above)[-1 if below else 0]
    return base + per * r


def model_us(rows, cell, requests):
    """The sum of the four iteration terms of ``cell`` at ``requests``, each kernel part held at 0 or more."""
    cells = [(span, parts, idle) for c, parts, idle, span in rows if c == cell]
    total = 0.0
    for k in range(len(TYPES)):
        total += max(
            0.0, ranged([(lo, hi, *parts[k]) for (lo, hi), parts, _ in cells], requests)
        )
    return total + ranged(
        [(lo, hi, idle, 0.0) for (lo, hi), _, idle in cells], requests
    )


def where(rows, cell, requests):
    spans = [span for c, _, _, span in rows if c == cell]
    if any(lo <= requests <= hi for lo, hi in spans):
        return "measured"
    if min(lo for lo, _ in spans) < requests < max(hi for _, hi in spans):
        return "interpolated"
    return "extrapolated"


def residual_table(rows, fpm):
    """The README's model-against-FPM table, one Markdown line each."""
    lines = [
        "| Capture | Measured requests | Interpolated | Extrapolated |",
        "| --- | --- | --- | --- |",
    ]
    for cell, capture in (
        (B200, B200_TRACE[2]),
        (GB300, GB300_LOW[2]),
        (GB300, GB300_HIGH[2]),
    ):
        groups = defaultdict(list)
        for b, r in sorted(fpm[capture].items()):
            median = float(r["wall_minus_device_median_us"])
            groups[where(rows, cell, b)].append(
                (b, (model_us(rows, cell, b) - median) / median * 100)
            )
        label = f"{cell[0]} TP{cell[1]}/EP{cell[2]} {capture}"
        cols = [
            span_text(groups[k]) for k in ("measured", "interpolated", "extrapolated")
        ]
        lines.append(f"| {label} | {' | '.join(cols)} |")
    return lines


def span_text(points):
    if not points:
        return "-"
    values = [round_half_away(v) for _, v in points]
    text = (
        f"{min(values):+.1f} %"
        if min(values) == max(values)
        else f"{min(values):+.1f}..{max(values):+.1f} %"
    )
    return f"{text} ({batches(sorted(b for b, _ in points))})"


def round_half_away(value):
    return float(
        decimal.Decimal(repr(value)).quantize(
            decimal.Decimal("0.1"), rounding=decimal.ROUND_HALF_UP
        )
    )


def batches(values):
    runs = []
    for b in values:
        if runs and b == runs[-1][1] + 1:
            runs[-1][1] = b
        else:
            runs.append([b, b])
    return ", ".join(f"{a}" if a == z else f"{a}-{z}" for a, z in runs)


def validation(buckets, graph):
    """The nsys capture of the B200 point against the CUPTI capture of its row: per kernel type and the kernel union,
    the range of nsys - CUPTI over the batches with VALIDATION_MIN or more iterations in both, in % of CUPTI; the
    flat graph terms of each capture; and the nsys draft QSA line against the row's line at the nsys batches."""
    nsys, cupti = buckets[B200_NSYS[1]], buckets[B200_TRACE[1]]
    common = sorted(
        b
        for b in nsys
        if b in cupti and min(int(nsys[b]["n"]), int(cupti[b]["n"])) >= VALIDATION_MIN
    )
    kernels = {}
    for t in (*TYPES, "kernels_union"):
        column = f"{t}_mean_us"
        diffs = [
            (float(nsys[b][column]) - float(cupti[b][column]))
            / float(cupti[b][column])
            * 100
            for b in common
        ]
        kernels[t] = (min(diffs), max(diffs))
    terms = {}
    for job in (B200_NSYS[1], B200_TRACE[1]):
        rows = graph[job]
        terms[job] = {
            term: wmedian(
                [
                    (float(r[f"{term}_term_us"]), int(r[f"kept_{term}"]))
                    for r in rows.values()
                ]
            )
            for term in ("draft_extend", "draft_decode")
        }

    def qsa_line(job):
        return wfit(
            [
                (b, float(r["draft_qsa_per_decode_us"]), int(r["kept_draft_decode"]))
                for b, r in graph[job].items()
            ]
        )

    (b_n, p_n), (b_c, p_c) = qsa_line(B200_NSYS[1]), qsa_line(B200_TRACE[1])
    qsa = [
        ((b_n + p_n * r) - (b_c + p_c * r)) / (b_c + p_c * r) * 100
        for r in sorted(graph[B200_NSYS[1]])
    ]
    return {
        "batches": common,
        "nsys_batches": (min(nsys), max(nsys)),
        "kernels": kernels,
        "terms": terms,
        "qsa": (min(qsa), max(qsa)),
    }


def validation_table(check):
    """The README's validation table, one Markdown line each."""
    nsys, cupti = B200_NSYS[1], B200_TRACE[1]
    lo, hi = check["nsys_batches"]
    names = {
        "sampling": "Sampling",
        "commit": "State commit",
        "other": "Other",
        "kernels_union": "Kernel union",
    }
    lines = [
        f"| Quantity | nsys {nsys} ({lo}-{hi} requests) against CUPTI {cupti} |",
        "| --- | --- |",
    ]
    common = ", ".join(map(str, check["batches"]))
    for t, (a, b) in check["kernels"].items():
        lines.append(
            f"| {names[t]}, bucket means at {common} requests | {round_half_away(a):+.1f}..{round_half_away(b):+.1f} % |"
        )
    for term, label in (
        ("draft_extend", "Draft extend graph"),
        ("draft_decode", "Draft decode graph"),
    ):
        n, c = check["terms"][nsys][term], check["terms"][cupti][term]
        lines.append(f"| {label} term (us per replay) | {n:.1f} against {c:.1f} |")
    a, b = check["qsa"]
    lines.append(
        f"| Draft QSA line at {lo}-{hi} rows | {round_half_away(a):+.1f}..{round_half_away(b):+.1f} % |"
    )
    return lines


def main():
    buckets, fpm, graph = load()
    iteration_rows, graph_rows, qsa_rows, verify_rows = rounded(
        derive(buckets, fpm, graph)
    )
    print(
        "MTP_ITERATION_NEXTN2_US rows (system, tp, ep, [(fixed, per request) sampling, commit, other], idle, (lo, hi)):"
    )
    for (system, tp, ep), parts, idle, span in iteration_rows:
        text = ", ".join(f"({f:.1f}, {p:.2f})" for f, p in parts)
        print(f'    ("{system}", {tp}, {ep}, [{text}], {idle:.1f}, {span}),')
    print(
        "\nMTP_GRAPH_NEXTN2_US rows (system, tp, lo, hi, draft extend (base, per), draft decode (base, per)):"
    )
    for (system, tp, _), (lo, hi), ext, dec in graph_rows:
        print(f'    ("{system}", {tp}, {lo}, {hi}, {ext}, {dec}),')
    print(
        "\nDRAFT_QSA_ATTENTION_NEXTN2_US rows (system, tp, rows lo, rows hi, base, per row):"
    )
    for (system, tp, _), (lo, hi), base, per in qsa_rows:
        print(f'    ("{system}", {tp}, {lo}, {hi}, {base}, {per}),')
    print("\nVERIFY_GRAPH_NEXTN2_US rows (system, tp, lo, hi, us, from nextn 3):")
    for (system, tp, _), (lo, hi), us, from_nextn3 in verify_rows:
        print(f'    ("{system}", {tp}, {lo}, {hi}, {us}, {str(from_nextn3).lower()}),')
    print(
        "\nCUPTI verify terms, not used (us per replay): "
        + ", ".join(f"{job} {us:.1f}" for job, us in cupti_verify(graph).items())
    )
    rows = [(cell, parts, idle, span) for cell, parts, idle, span in iteration_rows]
    print("\nIteration model - FPM median (wall - device), % per batch:")
    for cell, capture in (
        (B200, B200_TRACE[2]),
        (GB300, GB300_LOW[2]),
        (GB300, GB300_HIGH[2]),
    ):
        cells = []
        for b, r in sorted(fpm[capture].items()):
            median = float(r["wall_minus_device_median_us"])
            tag = {"measured": "", "interpolated": "~", "extrapolated": "*"}[
                where(rows, cell, b)
            ]
            cells.append(
                f"{b}{tag}:{(model_us(rows, cell, b) - median) / median * 100:+.1f}"
            )
        print(f"  {capture} (~ interpolated, * extrapolated): " + " ".join(cells))
    print("\n" + "\n".join(residual_table(rows, fpm)))
    print("\nValidation of the B200 row by its nsys capture:")
    print("\n".join(validation_table(validation(buckets, graph))))


if __name__ == "__main__":
    main()
