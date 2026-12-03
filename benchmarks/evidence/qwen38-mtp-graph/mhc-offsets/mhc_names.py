# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per kernel name: count and duration of the kernels classified mHC in the verify passes of one batch (first 20).
Usage: mhc_names.py D1_DIR BATCH CAPTURE_PREFIX..."""
import sys, collections, statistics as st, re
sys.path.insert(0, sys.argv[1]); want = int(sys.argv[2])
import nsys_steps as ns, d1_families as d1
agg = collections.defaultdict(list); npass = 0
for prefix in sys.argv[3:]:
    cap = ns.Capture(ns.read_csv(prefix + "_cuda_gpu_trace.csv"), ns.read_csv(prefix + "_cuda_api_trace.csv"), ns.read_csv(prefix + "_nvtx_pushpop_trace.csv"))
    its = ns.iterations(cap); ns.assign(cap, its)
    for it in its:
        k, bs, toks = ns.describe(it)
        if bs != want or it.get("partial") or k != "decode" or not ns.is_complete(it, k): continue
        for g in ns.segments(it):
            if g["label"] != "verify": continue
            rows = sorted([r for l in g["graphs"] for r in l["rows"]], key=lambda r: r["start"])
            fam = d1.classify_rows(rows, decode=True); npass += 1
            per = collections.defaultdict(lambda: [0, 0.0])
            for r, f in zip(rows, fam):
                if f == "mhc":
                    n = re.sub(r"<.*|\(.*", "", r["name"])[:60]; per[n][0] += 1; per[n][1] += r["dur"] / 1e3
            for n, (c, d) in per.items(): agg[n].append((c, d))
        if npass >= 20: break
print("passes", npass)
for n, v in sorted(agg.items(), key=lambda kv: -st.median(x[1] for x in kv[1])):
    c = st.median(x[0] for x in v); d = st.median(x[1] for x in v)
    print(f"  {n:60s} count {c:6.1f} total {d:8.1f} us  mean {d / c:6.2f} us")
