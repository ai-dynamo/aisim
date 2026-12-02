# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify-pass GEMM family: predicted ops (name, latency) vs nsys gemm-family kernels (name, count, us) at one batch size."""
import sys, json, collections, statistics, re
from pathlib import Path
CODE = Path(sys.argv[1]); sys.path.insert(0, str(CODE / "nsys"))
import d1_analyze as da, d1_families as d1
from scripts.fpm_accuracy import score_sglang_steps as sc
point, cfg, root, want_bs = sys.argv[2], sys.argv[3], Path(sys.argv[4]), int(sys.argv[5]); prefixes = sys.argv[6:]
timing = json.load(open(CODE / "timing" / f"{point}.json")); width = int(timing.get("nextn") or 0) + 1
est = sc.build_estimator(timing)
shard = next((root / cfg / "step-capture" / "seed42").glob("c*/profiling.jsonl.gz"))
recs = da.read_fpm(shard)
pat = re.compile(next(p for k, es in sc.FORWARDS.items() for ph, _, p in es if ph == "verify"))
passes = [p for p in da.load_forward_passes(prefixes) if p["phase"] == "verify" and p["bs"] == want_bs]
print(f"point {point} bs {want_bs}: {len(passes)} verify passes")
rec = da.nearest_record(recs, "verify", want_bs, None)
det = est.estimate_forward_pass_detailed([sc.query(rec, width)])
ops = det["ranks"][det["max_rank"]]["operations"]
if ops: print("op keys:", list(ops[0].keys()))
pred = collections.defaultdict(float); pc = collections.Counter()
for op in ops:
    if pat.match(op["name"]) and d1.op_family(op["name"]) == "gemm":
        pred[op["name"]] += op["latency_ms"] * 1e3; pc[op["name"]] += 1
print("PRED gemm ops (us per pass, count):")
for k, v in sorted(pred.items(), key=lambda kv: -kv[1]): print(f"  {k:55s} {v:8.1f}  x{pc[k]}")
print(f"  total {sum(pred.values()):.1f}")
# truth: per kernel name, per pass mean us and count
tot = collections.defaultdict(list); cnt = collections.defaultdict(list); fam_tot = []
for p in passes:
    fams = d1.classify_rows(p["rows"], decode=True)
    k = collections.defaultdict(float); c = collections.Counter()
    for r, f in zip(p["rows"], fams):
        if f == "gemm": k[r["name"][:110]] += r["dur"] / 1e3; c[r["name"][:110]] += 1
    for n in set(tot) | set(k): tot[n].append(k.get(n, 0.0)); cnt[n].append(c.get(n, 0))
    fam_tot.append(d1.exclusive_ms(p["rows"], fams).get("gemm", 0) * 1e3)
print("TRUTH gemm kernels (mean us per pass, mean count, us per launch):")
for n in sorted(tot, key=lambda n: -statistics.mean(tot[n])):
    m = statistics.mean(tot[n]); c = statistics.mean(cnt[n])
    if m > 0.5: print(f"  {n:110s} {m:8.1f}  x{c:5.1f}  {m / c if c else 0:6.2f}")
print(f"  sum {sum(statistics.mean(v) for v in tot.values()):.1f}   exclusive-gemm {statistics.mean(fam_tot) if fam_tot else 0:.1f}")
