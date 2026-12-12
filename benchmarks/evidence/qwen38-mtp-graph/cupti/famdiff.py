# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Graph passes of one phase in two captures: median exclusive time and kernel count per family, and the mean time per
pass of the framework kernels (`other`) by name, first capture (CUPTI) against the second (nsys).
Usage: [PH=verify|draft|draft_extend] famdiff.py D1_DIR CUPTI_PREFIX NSYS_PREFIX
D1_DIR is ../d1/; each prefix names a capture's CSV exports (<prefix>_cuda_gpu_trace.csv and so on; kineto_to_d1.py
writes them for a CUPTI trace). PH defaults to verify.
gb300-tp1-2513385/famdiff_verify_cupti_vs_nsys.txt: the GB300 TP1 CUPTI capture (job 2513385) against nsys 2484192.
gb300-tp4-2514194/famdiff_draft_vs_b300tp4_nsys.txt: PH=draft, the GB300 TP4/EP4 CUPTI capture (job 2514194) against the
B300 TP4/EP4 nsys capture 1744469."""

import collections
import os
import re
import statistics as st
import sys

PH = os.environ.get("PH", "verify")
sys.path.insert(0, sys.argv[1])
import d1_analyze as da
import d1_families as d1


def summarize(prefix):
    fam_t = collections.defaultdict(list)
    other = collections.defaultdict(list)
    cnt = collections.defaultdict(list)
    n = 0
    for p in da.load_forward_passes([prefix]):
        if p["phase"] != PH:
            continue
        rows = sorted(p["rows"], key=lambda r: r["start"])
        fam = d1.classify_rows(rows, decode=True)
        ex = d1.exclusive_ms(rows, fam)
        for f in d1.FAMILIES:
            fam_t[f].append(ex.get(f, 0) * 1e3)
        c = collections.Counter(fam)
        for f in d1.FAMILIES:
            cnt[f].append(c.get(f, 0))
        o = collections.defaultdict(float)
        for r, f in zip(rows, fam, strict=True):
            if f == "other":
                o[re.sub(r"<.*", "", r["name"])[:70]] += r["dur"] / 1e3
        for k in set(other) | set(o):
            other[k].append(o.get(k, 0.0))
        n += 1
    return (
        n,
        {f: st.median(v) for f, v in fam_t.items()},
        {f: st.median(v) for f, v in cnt.items()},
        {k: st.mean(v) for k, v in other.items()},
    )


a = summarize(sys.argv[2])
b = summarize(sys.argv[3])
print("passes", a[0], b[0])
for f in d1.FAMILIES:
    us = f"{a[1].get(f, 0):8.1f} {b[1].get(f, 0):8.1f}"
    print(f"{f:18s} us {us} | kernels {a[2].get(f, 0):5.0f} {b[2].get(f, 0):5.0f}")
print("-- other kernels (mean us/pass): CUPTI vs nsys")
for k in sorted(set(a[3]) | set(b[3]), key=lambda k: -(a[3].get(k, 0) + b[3].get(k, 0)))[:25]:
    print(f"  {k:72s} {a[3].get(k, 0):7.1f} {b[3].get(k, 0):7.1f}")
