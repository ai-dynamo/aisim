# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What-if (CPU, no records): the GB300 TP4/EP4 MTP draft cells replaced by the CUPTI values, on seed-7 pairs.

pred' = pred + (CUPTI - derived) per forward: draft extend graph term 80.4 - 71.1 us per draft extend; per draft decode
graph, graph term 123.3 - 69.3 us plus draft QSA attention 2 x (13.1 - 16.47) us (two draft decodes per graph at
nextn 3).
The CUPTI values are the rounded ones the what-if was run with (qwen38.rs holds 13.12 us for the draft QSA cell).
Usage: whatif_seed7.py PAIRS
PAIRS is the scored 447623.pairs.jsonl.gz (GB300 TP4/EP4, concurrency 3) of the bundle (5019bc9e1), whose cells are the
derived ones."""

import collections
import gzip
import json
import sys

D_EXTEND = (80.4 - 71.1) / 1e3
D_DECODE_GRAPH = (123.3 - 69.3) / 1e3
D_DECODE_QSA = 2 * (13.1 - 16.47) / 1e3
acc = collections.defaultdict(list)
with gzip.open(sys.argv[1], "rt") as pairs:
    for line in pairs:
        r = json.loads(line)
        if r["level"] != "forward" or r["status"] != "scored" or r["phase"] not in ("draft", "draft_extend"):
            continue
        m, p = r["measured_ms"], r["predicted_ms"]
        acc[(r["phase"], "bundle")].append(p / m - 1)
        if r["phase"] == "draft_extend":
            acc[(r["phase"], "replace")].append((p + D_EXTEND) / m - 1)
        else:
            acc[(r["phase"], "replace all")].append((p + D_DECODE_GRAPH + D_DECODE_QSA) / m - 1)
            acc[(r["phase"], "replace QSA only")].append((p + D_DECODE_QSA) / m - 1)
for k, v in sorted(acc.items()):
    n = len(v)
    print(f"{k[0]:13s} {k[1]:17s} MAPE {sum(map(abs, v)) / n * 100:5.2f} bias {sum(v) / n * 100:+5.2f} n {n}")
