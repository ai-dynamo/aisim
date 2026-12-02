# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collector graph replays under nsys: per op call, kernel sum K, span S and period P (start of a call to the start of the
next call of the same op inside the timed graph). A call starts at each occurrence of the graph's first kernel name.
Usage: rowgap.py NSYS_PREFIX [LABEL]"""
import sys, csv, gzip, os, collections, statistics as st, re
def read(p):
    p2 = p if os.path.exists(p) else p + ".gz"
    op = gzip.open if p2.endswith(".gz") else open
    lines = op(p2, "rt").read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.lstrip('"').startswith("Start (ns)"))
    return list(csv.DictReader(lines[i:]))
pre = sys.argv[1]
gpu = read(pre + "_cuda_gpu_trace.csv"); api = read(pre + "_cuda_api_trace.csv")
graph_corr = {int(float(a.get("CorrID") or a.get("CorrId"))) for a in api if re.sub(r"_v\d+$", "", a["Name"]) in ("cudaGraphLaunch", "cuGraphLaunch")}
by = collections.defaultdict(list)
for r in gpu:
    c = int(float(r.get("CorrId") or r.get("CorrID") or 0))
    if c in graph_corr: by[c].append((float(r["Start (ns)"]), float(r["Duration (ns)"]), r["Name"]))
sizes = collections.Counter(len(v) for v in by.values())
print("graph launches", len(by), "kernels per launch (count: launches)", dict(sorted(sizes.items())))
for c, rows in sorted(by.items(), key=lambda kv: -len(kv[1]))[:1]:
    rows.sort()
    first = rows[0][2]; starts = [i for i, r in enumerate(rows) if r[2] == first]
    calls = [rows[a:b] for a, b in zip(starts, starts[1:] + [len(rows)])]
    K = [sum(d for _, d, _ in cl) / 1e3 for cl in calls]
    S = [(max(s + d for s, d, _ in cl) - cl[0][0]) / 1e3 for cl in calls]
    P = [(calls[i + 1][0][0] - calls[i][0][0]) / 1e3 for i in range(len(calls) - 1)]
    print(f"largest launch: {len(rows)} kernels, {len(calls)} calls of {len(calls[0])} kernels; first kernel {first[:60]}")
    print(f"per call median us: K {st.median(K):.2f}  S {st.median(S):.2f}  P {st.median(P) if P else float('nan'):.2f}  (S-K {st.median(S)-st.median(K):.2f}, P-K {(st.median(P) if P else float('nan'))-st.median(K):.2f})")
    names = collections.Counter(re.sub(r"<.*", "", n)[:50] for _, _, n in calls[0])
    print("kernels of one call:", dict(names))
