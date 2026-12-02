# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing of the verify forwards of a served window, from the expert-distribution recorder's per_pass dump (CPU only).

Usage: analyze_serving.py DUMP_DIR OUT_DIR [--topk 10] [--local 256] [--draws-per-size 20] [--seed 0]
Each record holds ``global_physical_count`` [layers, experts]: per MoE layer, how many token-expert pairs the forward routed to
each physical expert (all tokens, before the EP dispatch). A record is a target forward when most layers are active; its token
count is the layer's pair total / topk. Rank 0 owns experts [0, local). Per (forward, layer) sample the statistics are the number
of distinct experts hit on rank 0 and 1, the pairs on each rank and the largest per-expert count. Writes ``serving_routing.json``
and ``draws_serving_<tokens>.json`` (random samples, each rebuilt into a [tokens, topk] assignment with the recorded per-expert
counts: pair k of the expert-major list goes to token k mod tokens, so no token repeats an expert).
"""
import argparse
import collections
import glob
import json
import random
import statistics
from pathlib import Path

import torch


def load(dump_dir):
    files = sorted(glob.glob(str(Path(dump_dir) / "*.pt")))
    out = {}
    for f in files:
        data = torch.load(f, map_location="cpu", weights_only=False)
        rank = f.rsplit("_", 1)[-1].split(".")[0]
        out[rank] = data["records"]
    return files, out


def sample_stats(row, local):
    r0, r1 = row[:local], row[local:]
    return {"distinct0": int((r0 > 0).sum()), "pairs0": int(r0.sum()), "max0": int(r0.max()),
            "distinct1": int((r1 > 0).sum()), "pairs1": int(r1.sum()), "max1": int(r1.max())}


def rebuild(row, tokens, topk):
    seq = []
    for expert in torch.nonzero(row, as_tuple=False).flatten().tolist():
        seq += [expert] * int(row[expert])
    assert len(seq) == tokens * topk, (len(seq), tokens, topk)
    ids = [[] for _ in range(tokens)]
    for k, expert in enumerate(seq):
        ids[k % tokens].append(expert)
    assert all(len(set(t)) == topk for t in ids)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--local", type=int, default=256)
    ap.add_argument("--draws-per-size", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-layers", type=int, default=40, help="a record with at least this many active layers is a target forward")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, ranks = load(args.dump_dir)
    summary = {"files": [Path(f).name for f in files], "ranks": {r: len(v) for r, v in ranks.items()}}
    records = ranks.get("0") or next(iter(ranks.values()))
    first = records[0]
    summary["record_keys"] = {k: (list(v.shape) if hasattr(v, "shape") else type(v).__name__) for k, v in first.items()}
    # tokens per record from the pair total of the active layers
    by_tokens = collections.Counter()
    active_hist = collections.Counter()
    kept = collections.defaultdict(list)  # tokens -> [(record index, layer rows tensor)]
    for i, rec in enumerate(records):
        counts = rec["global_physical_count"]
        totals = counts.sum(1)
        active = int((totals > 0).sum())
        active_hist[active] += 1
        if active < args.min_layers:
            continue
        tokens = int(totals.max()) // args.topk
        by_tokens[tokens] += 1
        kept[tokens].append(i)
    summary["records"] = len(records)
    summary["active_layers_histogram"] = dict(sorted(active_hist.items()))
    summary["target_forwards_by_tokens"] = dict(sorted(by_tokens.items()))
    rng = random.Random(args.seed)
    routing = {}
    for tokens in sorted(kept):
        if not (24 <= tokens <= 44 and tokens % 4 == 0):
            continue
        stats = []
        layers_seen = set()
        for i in kept[tokens]:
            counts = records[i]["global_physical_count"]
            for layer in range(counts.shape[0]):
                if int(counts[layer].sum()) != tokens * args.topk:
                    continue
                layers_seen.add(layer)
                stats.append(sample_stats(counts[layer], args.local))
        agg = {k: {"mean": statistics.mean(s[k] for s in stats), "sd": statistics.pstdev(s[k] for s in stats)} for k in stats[0]}
        routing[str(tokens)] = {"forwards": len(kept[tokens]), "layer_samples": len(stats), "layers": len(layers_seen), "mean_sd": agg}
        # random draws for the swap test
        picks = []
        for _ in range(args.draws_per_size):
            i = rng.choice(kept[tokens])
            counts = records[i]["global_physical_count"]
            layer = rng.choice([l for l in range(counts.shape[0]) if int(counts[l].sum()) == tokens * args.topk])
            picks.append((i, layer))
        draws = [rebuild(records[i]["global_physical_count"][l], tokens, args.topk) for i, l in picks]
        meta = [dict(record=i, layer=l, forward_pass_id=int(records[i]["forward_pass_id"]), **sample_stats(records[i]["global_physical_count"][l], args.local)) for i, l in picks]
        (out_dir / f"draws_serving_{tokens}.json").write_text(json.dumps(draws))
        (out_dir / f"draws_serving_{tokens}_meta.json").write_text(json.dumps(meta, indent=1))
    summary["routing"] = routing
    (out_dir / "serving_routing.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("records", "record_keys", "active_layers_histogram", "target_forwards_by_tokens")}, indent=1)[:3000])
    for t, v in routing.items():
        print(t, v["forwards"], "forwards", v["layer_samples"], "samples", {k: round(x["mean"], 2) for k, x in v["mean_sd"].items()})


if __name__ == "__main__":
    main()
