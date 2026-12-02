#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-layer MoE block of serving verify passes (nsys): span from the router kernel to the end of _moe_sum_reduce on the
router's stream, and the kernels inside it by class. Usage: serving_moe_span.py TOOLS PREFIX BS"""

import collections
import re
import statistics as st
import sys

sys.path.insert(0, sys.argv[1])
import d1_analyze as da

CLS = [
    ("fused_moe", r"fused_moe_kernel"),
    ("align_sort_sum", r"moe_align|count_and_sort|_moe_sum_reduce"),
    ("fp8_quant", r"per_token_group_quant"),
    ("router", r"_router_triton_kernel"),
    ("act", r"act_and_mul"),
    ("topk_elementwise", r"at::native|Fill"),
    ("shared_gemm", r"nvjet|cublas|splitK"),
]


def cls(n):
    for c, p in CLS:
        if re.search(p, n):
            return c
    return "other:" + n[:40]


bs = int(sys.argv[3])
per = collections.defaultdict(list)
spans = []
side = []
for p in da.load_forward_passes([sys.argv[2]]):
    if p["phase"] != "verify" or p["bs"] != bs:
        continue
    rows = sorted(p["rows"], key=lambda r: r["start"])
    routers = [i for i, r in enumerate(rows) if "_router_triton_kernel" in r["name"]]
    for i in routers:
        s0 = rows[i]["start"]
        strm = rows[i].get("strm")
        end = next(
            (j for j in range(i, len(rows)) if "_moe_sum_reduce" in rows[j]["name"] and rows[j].get("strm") == strm),
            None,
        )
        if end is None:
            continue
        e0 = rows[end]["start"] + rows[end]["dur"]
        tot = collections.defaultdict(float)
        stot = collections.defaultdict(float)
        for r in rows[i : end + 1]:
            (tot if r.get("strm") == strm else stot)[cls(r["name"])] += r["dur"] / 1e3
        spans.append((e0 - s0) / 1e3)
        side.append(sum(stot.values()))
        for k, v in tot.items():
            per[k].append(v)
        for k, v in stot.items():
            per["side:" + k].append(v)
n = len(spans)
print(f"bs {bs}: {n} MoE blocks; span router->sum_reduce end {st.mean(spans):.1f} us (median {st.median(spans):.1f})")
main = 0.0
for k in sorted(per, key=lambda k: -sum(per[k]) / n):
    v = sum(per[k]) / n
    if not k.startswith("side:"):
        main += v
    print(f"  {k:28s} {v:7.2f} us/layer (in {len(per[k])} blocks)")
print(
    f"  main-stream kernel sum {main:.1f} us; gaps on main stream {st.mean(spans) - main:.1f} us; side-stream kernels {st.mean(side):.1f} us"
)
