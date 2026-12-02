# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Busiest-rank routing statistics of a served window (CPU only), from the expert-distribution recorder's per_pass counts.

Usage: busiest_rank_stats.py COUNTS_NPY OUT_PREFIX [--tokens 4,8,16,28,32,36,40,48,56] [--topk 10]
COUNTS_NPY is [records, layers, experts] int16: ``global_physical_count`` of each recorded forward (load_dump.py of this
directory builds it from the dump). A record is a target forward when at least 40 layers are active; its token count is a
layer's pair total / topk (padded rows carry topk_id -1 and are not counted). The unit is a (forward, layer) sample whose
pair total is exactly topk * tokens.

Per sample and per partition of the experts into contiguous equal ranks (EP2: 0-255 | 256-511, EP4: quarters of 128):
  distinct   experts with at least one pair on a rank (what the fused-MoE kernel time follows)
  max rank   the rank with the most distinct experts (ties: the one with more pairs): its distinct count is
             "max over ranks"; ``max_per_expert`` is the largest per-expert pair count (= tokens on that expert, a token
             routes to an expert at most once) on that rank
  busiest by pairs  the rank with the most pairs (ties: more distinct): the same two quantities, for the other reading
             of "busiest"
Reported per token count: mean and median over samples, next to rank 0 and the mean over ranks. EP4 is the same routing
re-partitioned (the served run was EP2): quarters are contiguous like the collector's expert-to-rank map, not a served EP4.
"""
import argparse
import json

import numpy as np


def rank_stats(c, ranks):
    """Per-sample statistics of the contiguous partition of the expert axis of ``c`` [samples, experts] into ``ranks``."""
    n, experts = c.shape
    part = c.reshape(n, ranks, experts // ranks)
    distinct = (part > 0).sum(2)  # [n, ranks]
    pairs = part.sum(2)
    peak = part.max(2)
    rows = np.arange(n)
    # one combined key per rank: the primary quantity, then the other as the tie break (pairs stay far below 1e6)
    busiest_d = (distinct.astype(np.int64) * 10**6 + pairs).argmax(1)  # most distinct experts, ties: more pairs
    busiest_p = (pairs.astype(np.int64) * 10**6 + distinct).argmax(1)  # most pairs, ties: more distinct experts
    return {
        "distinct_rank0": distinct[:, 0],
        "distinct_mean_over_ranks": distinct.mean(1),
        "distinct_max": distinct[rows, busiest_d],
        "max_per_expert_on_max_distinct_rank": peak[rows, busiest_d],
        "pairs_on_max_distinct_rank": pairs[rows, busiest_d],
        "distinct_on_busiest_by_pairs": distinct[rows, busiest_p],
        "max_per_expert_on_busiest_by_pairs": peak[rows, busiest_p],
        "pairs_on_busiest_by_pairs": pairs[rows, busiest_p],
        "max_per_expert_any_rank": peak.max(1),
    }


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": round(float(values.mean()), 3), "median": round(float(np.median(values)), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("counts")
    ap.add_argument("out_prefix")
    ap.add_argument("--tokens", default="4,8,16,28,32,36,40,48,56")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--min-layers", type=int, default=40)
    args = ap.parse_args()
    counts = np.load(args.counts, mmap_mode="r")  # [records, layers, experts]
    layers = counts.shape[1]
    total = counts.sum(2)
    active = (total > 0).sum(1)
    tokens_of = total.max(1) // args.topk
    result = {"source": "expert-distribution recorder per_pass, global_physical_count", "records": int(counts.shape[0]),
              "topk": args.topk, "layers": layers, "experts": int(counts.shape[2]), "tokens": {}}
    for tokens in [int(t) for t in args.tokens.split(",")]:
        index = np.where((active >= args.min_layers) & (tokens_of == tokens))[0]
        entry = {"forwards": int(len(index))}
        if len(index):
            c = np.asarray(counts[index]).reshape(-1, counts.shape[2]).astype(np.int32)
            ok = c.sum(1) == args.topk * tokens  # a sample of an active layer; an idle layer of a forward is skipped
            c = c[ok]
            entry["samples"] = int(len(c))
            for name, ranks in (("ep2", 2), ("ep4", 4)):
                stats = rank_stats(c, ranks)
                entry[name] = {key: summarize(value) for key, value in stats.items()}
        result["tokens"][tokens] = entry
    with open(args.out_prefix + ".json", "w") as stream:
        json.dump(result, stream, indent=1)
    lines = ["| tokens | forwards | samples | partition | distinct rank 0 | distinct mean over ranks | distinct max over ranks (mean / median) | max per expert on that rank (mean / median) | busiest by pairs: distinct (mean) | busiest by pairs: max per expert (mean / median) |",
             "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for tokens, entry in result["tokens"].items():
        if "samples" not in entry:
            lines.append(f"| {tokens} | 0 | 0 | | no forward of this size in the window | | | | | |")
            continue
        for name in ("ep2", "ep4"):
            s = entry[name]
            lines.append(
                f"| {tokens} | {entry['forwards']} | {entry['samples']} | {name.upper()} | {s['distinct_rank0']['mean']:.1f} | "
                f"{s['distinct_mean_over_ranks']['mean']:.1f} | {s['distinct_max']['mean']:.1f} / {s['distinct_max']['median']:.1f} | "
                f"{s['max_per_expert_on_max_distinct_rank']['mean']:.2f} / {s['max_per_expert_on_max_distinct_rank']['median']:.1f} | "
                f"{s['distinct_on_busiest_by_pairs']['mean']:.1f} | "
                f"{s['max_per_expert_on_busiest_by_pairs']['mean']:.2f} / {s['max_per_expert_on_busiest_by_pairs']['median']:.1f} |"
            )
    with open(args.out_prefix + ".md", "w") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
