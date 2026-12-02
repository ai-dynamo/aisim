# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Roll the per-batch graph medians up to the per-SKU constants of operators/qwen38.rs, and size the idle that may
repeat inside module rows.

term = pass-weighted median over the cell's batches of (median other + median idle), minus the model's own ops of
family `other` in that forward: 12 us per draft extend and 24 us per draft decode graph (embedding, two pre-fusion
norms and the shared merge at 3 us each, per forward; two decodes per graph at nextn 3), and the estimator's verify
`other` ops (model_other, per cell) per verify. TP>1 MTP cells use batch-1 passes where they exist (B300 TP4/EP4).
The verify constant in qwen38.rs also leaves out the idle between adjacent mHC kernels (idle_same:mhc>mhc), which the
mHC collector rows already time (README, "mHC same-block idle"): last column, per pass before the median.
Usage: rollup.py MTP_DIR VERIFY_DIR IDLE_DIR"""
import json, sys
from pathlib import Path
mtp, ver, idl = map(Path, sys.argv[1:4])
CELLS = {"447675": ("b200_sxm", 1), "447676": ("b200_sxm", 2), "447622": ("gb300", 1), "447134": ("b300_sxm", 1),
         "447141": ("b300_sxm", 4), "447790": ("h200_sxm", 2), "447796": ("h200_sxm", 4)}
MODEL_OTHER = {"447675": 148.9, "447676": 149.0, "447622": 148.2, "447134": 154.1, "447141": 147.7, "447790": 156.3, "447796": 156.3}
OWN = {"draft_extend": 12.0, "draft": 24.0}
MODULE_ROWS = ("moe>moe", "mhc>mhc", "qwen38>qwen38")  # gaps inside blocks that one module row times as a whole
def wmedian(items):
    items = sorted(items); half = sum(w for _, w in items) / 2; c = 0
    for v, w in items:
        c += w
        if c >= half: return v
def term(d, label, own, idle_d=None, bs_only=None):
    rows, inside, no_mhc = [], [], []
    for k, v in d.items():
        lab, bs = k.split("|")
        if lab != label or v["kept"] < 5 or (bs_only and int(bs) != bs_only): continue
        rows.append((v["other"] + v["idle"] - own, v["kept"]))
        if idle_d and k in idle_d:
            iv = idle_d[k]; inside.append((sum(g for n, g in iv["top_gaps_us"].items() if n.split(":", 1)[1] in MODULE_ROWS), v["kept"]))
            no_mhc.append((rows[-1][0] - iv["top_gaps_us"].get("idle_same:mhc>mhc", 0.0), v["kept"]))
    bss = sorted({int(k.split("|")[1]) for k in d if k.startswith(label + "|") and d[k]["kept"] >= 5})
    return wmedian(rows), (wmedian(inside) if inside else None), bss, (wmedian(no_mhc) if no_mhc else None)
print("| system | tp | graph | batches | term us | idle inside MoE/mHC/QSA blocks (upper bound) | verify term without mHC same-block idle us |\n|---|---|---|---|---|---|---|")
for p, (sys_, tp) in CELLS.items():
    m = json.load(open(mtp / f"{p}.json")); v = json.load(open(ver / f"{p}.json")); i = json.load(open(idl / f"{p}.json"))
    one = 1 if p == "447141" else None
    for label, d, own in (("draft_extend", m, OWN["draft_extend"]), ("draft", m, OWN["draft"]), ("verify", v, MODEL_OTHER[p])):
        t, ins, bss, no_mhc = term(d, label, own, i, one if label != "verify" else None)
        col = f"{no_mhc:.2f}" if label == "verify" else ""
        print(f"| {sys_} | {tp} | {label} | {bss[0] if one is None or label == 'verify' else 1}-{bss[-1] if one is None or label == 'verify' else 1} | {t:.1f} | {ins:.1f} | {col} |")
