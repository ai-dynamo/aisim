# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-draw fused_moe kernel time of the swap test's nsys runs, and the pooled line against distinct local experts.

Run in step_swap.sh's output directory after the nsys runs (no GPU). For each of nsys_ctl32 and nsys_swap32 it reads
the nsys CSV exports (rep_cuda_gpu_trace.csv, rep_nvtx_gpu_proj_trace.csv) and the draws the driver logged
(draws_used_<mode>_<label>.json). Each NVTX range moe_point_<n> is one timed point of 5 draws; its fused_moe_kernel
launches are paired as (gate_up, down), the first 5 pairs are dropped and pair i is counted for draw i mod 5. Writes
perdraw_fused_moe.json and prints the mean over the 20 draws of each set and the pooled fit
fused_moe_us = a + b * distinct local experts (EP2 rank 0, experts 0..255).

The analysis ran inline after the run. Its code was recovered from the analysis session's record and is unchanged
apart from this header. Rerun on the run's nsys exports, it reproduces perdraw_fused_moe.json exactly; the exports are
not committed (they are kept on the cluster).
"""

import csv, json, statistics, collections
def analyze(label):
    d = f"{label}/"
    rows = sorted(csv.DictReader(open(d+"rep_cuda_gpu_trace.csv")), key=lambda r: int(r["Start (ns)"]))
    wins = [(r["Name"], int(r["Projected Start (ns)"]), int(r["Projected Start (ns)"])+int(r["Projected Duration (ns)"])) for r in csv.DictReader(open(d+"rep_nvtx_gpu_proj_trace.csv"))]
    mode = "swap" if "swap" in label else "run"
    used = json.load(open(d+f"draws_used_{mode}_{label}.json"))
    out = []
    for k, (name, s, e) in enumerate(wins):
        ks = [r for r in rows if s <= int(r["Start (ns)"]) <= e]
        fm = [r for r in ks if r["Name"] == "fused_moe_kernel"]
        pairs = [(fm[i], fm[i+1]) for i in range(0, len(fm)-1, 2)]
        draws = used[5*k:5*k+5]
        for j in range(5):
            gu = [int(p[0]["Duration (ns)"])/1e3 for i, p in enumerate(pairs) if i % 5 == j and i >= 5]
            dn = [int(p[1]["Duration (ns)"])/1e3 for i, p in enumerate(pairs) if i % 5 == j and i >= 5]
            ids = draws[j]["ids"]
            cnt = collections.Counter(x for t in ids for x in t)
            loc = {e: c for e, c in cnt.items() if e < 256}
            out.append(dict(point=k, draw=j, n=len(pairs), gate_up=statistics.mean(gu), down=statistics.mean(dn), distinct0=len(loc), pairs0=sum(loc.values()), max0=max(loc.values()) if loc else 0))
    return out
res = {}
for label in ("nsys_ctl32", "nsys_swap32"):
    o = analyze(label)
    res[label] = o
    print("==", label, "launch pairs per point", o[0]["n"])
    print("  fused_moe gate_up %.1f down %.1f total %.1f us (mean of 20 draws); distinct0 %.1f pairs0 %.1f max0 %.1f" % (
        statistics.mean(x["gate_up"] for x in o), statistics.mean(x["down"] for x in o), statistics.mean(x["gate_up"]+x["down"] for x in o),
        statistics.mean(x["distinct0"] for x in o), statistics.mean(x["pairs0"] for x in o), statistics.mean(x["max0"] for x in o)))
# pooled regression of fused_moe total on distinct0 (both sets)
import itertools
pts = [(x["distinct0"], x["gate_up"]+x["down"], x["pairs0"]) for o in res.values() for x in o]
n = len(pts); mx = statistics.mean(p[0] for p in pts); my = statistics.mean(p[1] for p in pts)
b = sum((p[0]-mx)*(p[1]-my) for p in pts)/sum((p[0]-mx)**2 for p in pts); a = my-b*mx
ss_res = sum((p[1]-(a+b*p[0]))**2 for p in pts); ss_tot = sum((p[1]-my)**2 for p in pts)
print("pooled fit fused_moe_us = %.1f + %.2f * distinct0  (R2 %.2f, n=%d)" % (a, b, 1-ss_res/ss_tot, n))
json.dump(res, open("perdraw_fused_moe.json", "w"), indent=1)
