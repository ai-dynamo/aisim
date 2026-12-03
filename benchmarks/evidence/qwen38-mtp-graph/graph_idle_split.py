# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle time inside each MTP/verify CUDA-graph window (seed-42 nsys), split by the families of the kernels around each gap.

A gap is idle time with no kernel running. ``same`` gaps lie between two kernels of the same module family (gemm, moe,
linear_attention, mhc, qwen38): an upper bound on idle inside one module op, which a collector row timed as a CUDA-graph
replay with CUDA events already contains. ``cross`` gaps touch a framework kernel (``other``) or join two families:
between ops, which no module row contains. Usage: graph_idle_split.py TOOLS OUT.json PREFIX [PREFIX ...]"""
import sys, json, collections, statistics as st
sys.path.insert(0, sys.argv[1]); out_path = sys.argv[2]
import nsys_steps as ns, d1_families as d1
MODULE = {"gemm", "moe", "linear_attention", "mhc", "qwen38"}
def split(rows, fam):
    ev = sorted(((r["start"], r["start"] + r["dur"], f) for r, f in zip(rows, fam) if r["dur"] > 0))
    out = {"window": (max(e for _, e, _ in ev) - ev[0][0]) / 1e3, "idle_same": 0.0, "idle_cross": 0.0}
    by = collections.defaultdict(float)
    end, last_f = ev[0][1], ev[0][2]
    for s, e, f in ev[1:]:
        if s > end:  # a gap: nothing runs between the latest end so far and this start
            gap = (s - end) / 1e3
            k = "idle_same" if (f == last_f and f in MODULE) else "idle_cross"
            out[k] += gap; by[f"{k}:{last_f}>{f}"] += gap
        if e >= end: end, last_f = e, f
    out["idle"] = out["idle_same"] + out["idle_cross"]
    out["by"] = dict(by)
    return out
passes = collections.defaultdict(list)
for prefix in sys.argv[3:]:
    cap = ns.Capture(ns.read_csv(prefix + "_cuda_gpu_trace.csv"), ns.read_csv(prefix + "_cuda_api_trace.csv"), ns.read_csv(prefix + "_nvtx_pushpop_trace.csv"))
    its = ns.iterations(cap); ns.assign(cap, its)
    for it in its:
        kind, bs, toks = ns.describe(it)
        if it.get("partial") or kind != "decode" or not ns.is_complete(it, kind): continue
        for g in ns.segments(it):
            if g["label"] not in ("draft", "draft_extend", "verify"): continue
            rows = sorted([r for l in g["graphs"] for r in l["rows"]], key=lambda r: r["start"])
            if not rows: continue
            passes[(g["label"], bs)].append(split(rows, d1.classify_rows(rows, decode=True)))
out = {}
for (label, bs), ps in passes.items():
    med = st.median(p["window"] for p in ps); keep = [p for p in ps if p["window"] <= 1.5 * med]
    top = collections.Counter()
    for p in keep: top.update(p["by"])
    out[f"{label}|{bs}"] = {"passes": len(ps), "kept": len(keep),
                            **{k: round(st.median(p[k] for p in keep), 2) for k in ("window", "idle", "idle_same", "idle_cross")},
                            "top_gaps_us": {k: round(v / len(keep), 2) for k, v in top.most_common(6)}}
json.dump(out, open(out_path, "w"), indent=1)
for k in sorted(out, key=lambda x: (x.split("|")[0], int(x.split("|")[1]))):
    v = out[k]
    if v["kept"] < 5: continue
    print(f"{k:16s} kept {v['kept']:4d} window {v['window']:7.1f} idle {v['idle']:6.1f} = same {v['idle_same']:6.1f} + cross {v['idle_cross']:6.1f} | {v['top_gaps_us']}")
