#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GB300 TP1 calibration of the CUPTI (Kineto) capture against nsys capture 2484192 (spec gb300-capture.md, rule 2).

Both sides go through the same derivation (mtp_constants.py / verify_constants.py medians per batch, then the roll-up of
benchmarks/evidence/qwen38-mtp-graph/rollup.py): graph term = pass-weighted median over batches of (other + idle) minus
the model's own `other` ops (12 us per draft extend, 24 us per draft decode graph, 148.2 us per verify on GB300 TP1);
draft QSA attention per decode = pass-weighted median of qsa_attn / 2 (two draft decodes per graph at nextn 3).
Rule 2: each of the four within +-10 % of nsys (63.8, 72.9, 267.1, 16.47 us). If a graph term misses while the kernel
time of the same graph (window - idle) agrees within +-5 %, the result is "stop: idle not comparable across methods".
Usage: calibrate.py KINETO_MTP.json KINETO_VERIFY.json NSYS_MTP.json NSYS_VERIFY.json"""
import json
import sys

OWN = {"draft_extend": 12.0, "draft": 24.0, "verify": 148.2}


def wmedian(items):
    items = sorted(items)
    half, c = sum(w for _, w in items) / 2, 0
    for v, w in items:
        c += w
        if c >= half:
            return v
    return float("nan")


def values(mtp, ver):
    out = {}
    for label, d in (("draft_extend", mtp), ("draft", mtp), ("verify", ver)):
        rows = [(v, k) for k, v in d.items() if k.split("|")[0] == label and v["kept"] >= 5]
        if not rows:
            out[label] = out[label + "_kernels"] = None
            continue
        out[label] = wmedian([(v["other"] + v["idle"] - OWN[label], v["kept"]) for v, _ in rows])
        out[label + "_kernels"] = wmedian([(v["window"] - v["idle"], v["kept"]) for v, _ in rows])
        out[label + "_batches"] = sorted(int(k.split("|")[1]) for _, k in rows)
        if label == "draft":
            out["draft_qsa_attention"] = wmedian([(v["qsa_attn"] / 2, v["kept"]) for v, _ in rows])
    return out


k = values(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])))
n = values(json.load(open(sys.argv[3])), json.load(open(sys.argv[4])))
verdict = "pass"
print("| quantity | CUPTI | nsys | ratio | rule |\n|---|---|---|---|---|")
for q in ("draft_extend", "draft", "verify", "draft_qsa_attention"):
    if k.get(q) is None:
        print(f"| {q} | missing | {n[q]:.1f} | - | FAIL (no passes) |"); verdict = "fail"; continue
    r = k[q] / n[q]
    ok = abs(r - 1) <= 0.10
    note = "pass" if ok else "FAIL"
    if not ok and q != "draft_qsa_attention":
        kr = k[q + "_kernels"] / n[q + "_kernels"]
        if abs(kr - 1) <= 0.05:
            note = f"STOP: kernel time agrees ({kr:.3f}) but the graph term misses"; verdict = "stop"
        elif verdict == "pass":
            verdict = "fail"
    elif not ok and verdict == "pass":
        verdict = "fail"
    print(f"| {q} | {k[q]:.1f} | {n[q]:.1f} | {r:.3f} | {note} |")
for q in ("draft_extend", "draft", "verify"):
    if k.get(q + "_kernels"):
        print(f"| {q} kernel time (window - idle) | {k[q + '_kernels']:.1f} | {n[q + '_kernels']:.1f} | {k[q + '_kernels'] / n[q + '_kernels']:.3f} | report |")
print(f"batches: CUPTI {k.get('verify_batches')} nsys {n.get('verify_batches')}")
print("VERDICT", verdict)
