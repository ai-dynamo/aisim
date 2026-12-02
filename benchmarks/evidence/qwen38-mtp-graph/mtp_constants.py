# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-pass exclusive time of the MTP graphs by sub-family (seed-42 nsys): QSA attention+prep (non-GEMM), QSA projection
GEMMs, framework ('other'), idle. Usage: mtp_constants.py TOOLS OUT.json PREFIX [PREFIX ...]"""
import sys, json, re, collections, statistics as st
sys.path.insert(0, sys.argv[1]); out_path = sys.argv[2]
import nsys_steps as ns, d1_families as d1
GEMM = re.compile(r"nvjet|TgvGemm|splitKreduce|cublas|gemv|dense_bf16_gemm|^bmm_Bfloat16|cutlass_kernel_.*gemm|Gemm|flashinfergemm")
def excl(rows, labels):
    ev = [(r["start"], r["start"] + r["dur"], i) for i, r in enumerate(rows) if r["dur"] > 0]
    pts = sorted({p for e in ev for p in e[:2]})
    bs_, be_ = collections.defaultdict(list), collections.defaultdict(list)
    for s, e, i in ev: bs_[s].append(i); be_[e].append(i)
    tot = collections.defaultdict(float); act = set()
    for t, nx in zip(pts, pts[1:]):
        act.difference_update(be_.get(t, [])); act.update(bs_.get(t, []))
        if not act: tot["idle"] += nx - t; continue
        comp = [i for i in act if labels[i] != "comm"] or list(act)
        tot[labels[min(comp, key=lambda i: (rows[i]["start"], i))]] += nx - t
    return {k: v / 1e3 for k, v in tot.items()}  # us
passes = collections.defaultdict(list)
for prefix in sys.argv[3:]:
    cap = ns.Capture(ns.read_csv(prefix + "_cuda_gpu_trace.csv"), ns.read_csv(prefix + "_cuda_api_trace.csv"), ns.read_csv(prefix + "_nvtx_pushpop_trace.csv"))
    its = ns.iterations(cap); ns.assign(cap, its)
    for it in its:
        kind, bs, toks = ns.describe(it)
        if it.get("partial") or kind != "decode" or not ns.is_complete(it, kind): continue
        for g in ns.segments(it):
            if g["label"] not in ("draft", "draft_extend"): continue
            rows = sorted([r for l in g["graphs"] for r in l["rows"]], key=lambda r: r["start"])
            if not rows: continue
            fam = d1.classify_rows(rows, decode=True)
            lab = [("qsa_gemm" if GEMM.search(r["name"]) else "qsa_attn") if f == "qwen38" else f for r, f in zip(rows, fam)]
            e = excl(rows, lab)
            e["window"] = sum(e.values()); e["n_other"] = sum(1 for x in lab if x == "other")
            passes[(g["label"], bs)].append(e)
out = {}
for (label, bs), ps in passes.items():
    med = st.median(p["window"] for p in ps)
    keep = [p for p in ps if p["window"] <= 1.5 * med]
    keys = ["window", "qsa_attn", "qsa_gemm", "other", "idle", "comm", "n_other"]
    out[f"{label}|{bs}"] = {"passes": len(ps), "kept": len(keep), **{k: st.median(p.get(k, 0.0) for p in keep) for k in keys}}
json.dump(out, open(out_path, "w"), indent=1)
for k in sorted(out, key=lambda x: (x.split("|")[0], int(x.split("|")[1]))):
    v = out[k]
    if v["kept"] < 5: continue
    print(f"{k:16s} kept {v['kept']:4d}/{v['passes']:4d} window {v['window']:6.1f} | qsa_attn {v['qsa_attn']:6.1f} qsa_gemm {v['qsa_gemm']:5.1f} other {v['other']:6.1f} ({v['n_other']:.0f} k) idle {v['idle']:5.1f} comm {v['comm']:5.1f}")
