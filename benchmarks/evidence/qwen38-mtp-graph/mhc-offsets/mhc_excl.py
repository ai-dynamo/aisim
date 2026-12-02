# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per verify batch: median mHC exclusive time and kernel sum (us) and mHC kernel count, from nsys captures.
Usage: mhc_excl.py D1_DIR CAPTURE_PREFIX... (D1_DIR: ../d1; a prefix names one capture's nsys-stats CSVs)"""
import sys, collections, statistics as st
sys.path.insert(0, sys.argv[1])
import nsys_steps as ns, d1_families as d1
out = collections.defaultdict(list)
for prefix in sys.argv[2:]:
    cap = ns.Capture(ns.read_csv(prefix + "_cuda_gpu_trace.csv"), ns.read_csv(prefix + "_cuda_api_trace.csv"), ns.read_csv(prefix + "_nvtx_pushpop_trace.csv"))
    its = ns.iterations(cap); ns.assign(cap, its)
    for it in its:
        k, bs, toks = ns.describe(it)
        if it.get("partial") or k != "decode" or not ns.is_complete(it, k): continue
        for g in ns.segments(it):
            if g["label"] != "verify": continue
            rows = sorted([r for l in g["graphs"] for r in l["rows"]], key=lambda r: r["start"])
            if not rows: continue
            fam = d1.classify_rows(rows, decode=True)
            ex = d1.exclusive_ms(rows, fam)
            ksum = sum(r["dur"] for r, f in zip(rows, fam) if f == "mhc") / 1e3
            win = (max(r["start"] + r["dur"] for r in rows) - rows[0]["start"]) / 1e3
            out[bs].append((ex.get("mhc", 0) * 1e3, ksum, win, sum(1 for f in fam if f == "mhc")))
for bs in sorted(out):
    ps = out[bs]; med = st.median(p[2] for p in ps); keep = [p for p in ps if p[2] <= 1.5 * med]
    if len(keep) < 5: continue
    print(f"verify|{bs} kept {len(keep)} mhc_excl {st.median(p[0] for p in keep):.1f} mhc_ksum {st.median(p[1] for p in keep):.1f} n_mhc_kernels {st.median(p[3] for p in keep)}")
