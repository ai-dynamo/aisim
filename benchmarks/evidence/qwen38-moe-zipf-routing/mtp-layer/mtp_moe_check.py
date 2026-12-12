# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MTP-layer MoE per pass (nsys, MoE family exclusive time) by batch size, against the H200 FP8-block MoE rows of
distributions power_law_1.2 and zipf_1.04.

Draft extend: one MoE call at 4 tokens per request (nextn 3), so the row at 4 x batch. Draft decode graph: two
single-token draft decodes, so twice the row at the batch. Rows between grid points are interpolated linearly.

Usage: mtp_moe_check.py D1_TOOLS MOE_PERF_PARQUET MOE_EP NSYS_PREFIX [NSYS_PREFIX ...]
  D1_TOOLS: ../../qwen38-mtp-graph/d1 (nsys pass reader and family classifier)
  MOE_PERF_PARQUET: ai-dynamo/aisim-data 257447fc, data/h200_sxm/moe/sglang/0.5.23/moe_perf.parquet
  NSYS_PREFIX: the nsys export prefix of a capture (<prefix>_cuda_gpu_trace.csv and siblings)
"""

import collections
import statistics as st
import sys

sys.path.insert(0, sys.argv[1])
import d1_analyze as da  # noqa: E402
import d1_families as d1  # noqa: E402
import pandas as pd  # noqa: E402

df = pd.read_parquet(sys.argv[2])
ep = int(sys.argv[3])
q = df[
    (df.moe_dtype == "fp8_block")
    & (df.num_experts == 512)
    & (df.hidden_size == 2560)
    & (df.moe_ep_size == ep)
    & (df.moe_tp_size == 1)
]


def row(dist, tok):
    s = q[(q.distribution == dist)].groupby("num_tokens").latency.median()
    xs = sorted(s.index)
    if tok in s.index:
        return s[tok] * 1e3
    lo = max([x for x in xs if x < tok], default=None)
    hi = min([x for x in xs if x > tok], default=None)
    if lo is None or hi is None:
        return float("nan")
    return (s[lo] + (s[hi] - s[lo]) * (tok - lo) / (hi - lo)) * 1e3


by = collections.defaultdict(list)
for p in da.load_forward_passes(sys.argv[4:]):
    if p["phase"] not in ("draft", "draft_extend"):
        continue
    rows = sorted(p["rows"], key=lambda r: r["start"])
    fam = d1.classify_rows(rows, decode=True)
    by[(p["phase"], p["bs"])].append(d1.exclusive_ms(rows, fam).get("moe", 0) * 1e3)
print("phase bs n | nsys MoE us | power_law | zipf | err pl % | err zipf %")
for (ph, bs), v in sorted(by.items()):
    if len(v) < 5:
        continue
    t = st.median(v)
    if ph == "draft_extend":
        pl, zf = row("power_law_1.2", 4 * bs), row("zipf_1.04", 4 * bs)
    else:
        pl, zf = 2 * row("power_law_1.2", bs), 2 * row("zipf_1.04", bs)
    print(f"{ph} {bs} {len(v)} | {t:.1f} | {pl:.1f} | {zf:.1f} | {(pl / t - 1) * 100:+.1f} | {(zf / t - 1) * 100:+.1f}")
