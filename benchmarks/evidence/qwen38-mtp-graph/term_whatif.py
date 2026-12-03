# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seed-7 verify MAPE (bias) of the bundle with its verify graph term, without it, and with the term minus the idle
inside MoE/mHC/QSA blocks (upper bound of a repeat with the module rows).

Usage: term_whatif.py PAIRS_DIR POINTS_JSON. PAIRS_DIR holds the step scorer's ``*.pairs.jsonl.gz`` of the bundle's
seed-7 run at aisim 5019bc9e1 (step records: aisim-data-internal bba43209b921f3da826aebdb5e87ad80914f577b);
POINTS_JSON is the scorer's point list, which maps each point id to its ``sku`` and ``tp``."""
import json, gzip, collections, sys
from pathlib import Path
B = Path(sys.argv[1])
P = {p["id"]: p for p in json.load(open(sys.argv[2]))}
TERM = {("b200", 1): 291.3, ("b200", 2): 290.3, ("b300", 1): 453.8, ("b300", 4): 258.9, ("gb300", 1): 267.1, ("gb300", 4): 267.1, ("h200", 2): 926.9, ("h200", 4): 1008.2}
INSIDE = {("b200", 1): 61.7, ("b200", 2): 61.8, ("b300", 1): 135.2, ("b300", 4): 62.5, ("gb300", 1): 54.9, ("gb300", 4): 54.9, ("h200", 2): 510.0, ("h200", 4): 541.5}
acc = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(B.glob("*.pairs.jsonl.gz")):
    pid = f.name.split(".")[0]; p = P[pid]; key = (p["sku"], p["tp"])
    t, ins = TERM[key] / 1e3, INSIDE[key] / 1e3
    for line in gzip.open(f, "rt"):
        r = json.loads(line)
        if r["level"] != "forward" or r["phase"] != "verify" or r["status"] != "scored": continue
        m, pr = r["measured_ms"], r["predicted_ms"]
        a = acc[key]
        a["bundle"].append(pr / m - 1); a["no_term"].append((pr - t) / m - 1); a["term_minus_inside"].append((pr - ins) / m - 1)
def fmt(v): n = len(v); return f"{sum(map(abs, v)) / n * 100:.1f} ({sum(v) / n * 100:+.1f})"
print("| cell | bundle | without verify graph term | term minus inside-block idle |\n|---|---|---|---|")
for k in sorted(acc): a = acc[k]; print(f"| {k[0].upper()} TP{k[1]} | {fmt(a['bundle'])} | {fmt(a['no_term'])} | {fmt(a['term_minus_inside'])} |")
