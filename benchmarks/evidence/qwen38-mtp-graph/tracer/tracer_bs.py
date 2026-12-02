# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per phase and batch: median exclusive time per family (us) and pass counts, for one capture. Output JSON."""
import sys, json, collections, statistics as st
sys.path.insert(0, sys.argv[1])
import d1_analyze as da, d1_families as d1
out = collections.defaultdict(lambda: collections.defaultdict(list))
for p in da.load_forward_passes(sys.argv[3:]):
    if p["phase"] == "prefill": continue
    rows = sorted(p["rows"], key=lambda r: r["start"]); fam = d1.classify_rows(rows, decode=True)
    ex = d1.exclusive_ms(rows, fam)
    k = f"{p['phase']}|{p['bs']}"
    for f in d1.FAMILIES: out[k][f].append(ex.get(f, 0) * 1e3)
    out[k]["window"].append(sum(ex.values()) * 1e3)
res = {k: {"n": len(v["window"]), **{f: round(st.median(x), 2) for f, x in v.items()}} for k, v in out.items()}
json.dump(res, open(sys.argv[2], "w"), indent=1)
for k in sorted(res): print(k, res[k])
