#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-family truth (nsys, exclusive time) and prediction (op model) of captured forward passes, for the D1 records.

Usage:
  d1_analyze.py POINT_ID CONFIG_DIR_IN_DATASET DATASET_ROOT --nsys PREFIX [--nsys PREFIX ...] --phases verify,draft_extend
                [--worst 5] --out OUT.json

PREFIX names the exports of one nsys report (PREFIX_cuda_gpu_trace.csv, _cuda_api_trace.csv, _nvtx_pushpop_trace.csv; see
nsys_steps.py). Every complete forward pass of the wanted phases is classified (d1_families.classify_rows), its time is split
into families without overlap (exclusive_ms), and the op model prices the same scheduled work (the nearest real recorded step
of the published seed-42 capture with the same batch size or fresh tokens, taken from the shard of CONFIG_DIR_IN_DATASET).
The ``--worst`` passes of each phase with the largest relative error of the whole forward pass are kept.

Windows: verify, draft and draft_extend are the span of the graph replay (first to last kernel of the stage's graph, the
interval the recording's device timer covers); a prefill is the span from the first target-extend kernel to the last draft
prefill kernel. Under nsys the eager prefill is launch-bound, so its host_gap is larger than serving's; the result says so.
"""

import argparse
import collections
import gzip
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d1_families as d1  # noqa: E402
import nsys_steps as ns  # noqa: E402

PHASE_STAGE = {"verify": "verify", "draft": "draft", "draft_extend": "draft_extend"}


def load_forward_passes(prefixes):
    """``[dict(run, index, phase, bs, toks, rows, window)]`` of every complete forward pass in the reports."""
    passes = []
    for prefix in prefixes:
        gpu = ns.read_csv(prefix + "_cuda_gpu_trace.csv")
        api = ns.read_csv(prefix + "_cuda_api_trace.csv")
        nvtx = ns.read_csv(prefix + "_nvtx_pushpop_trace.csv")
        cap = ns.Capture(gpu, api, nvtx)
        its = ns.iterations(cap)
        ns.assign(cap, its)
        run = Path(prefix).parent.name + "/" + Path(prefix).name
        for index, it in enumerate(its):
            kind, bs, toks = ns.describe(it)
            if it.get("partial") or not ns.is_complete(it, kind):
                continue
            segs = ns.segments(it)
            if kind == "decode":
                for phase, label in PHASE_STAGE.items():
                    groups = [g for g in segs if g["label"] == label]
                    graph_rows = [r for g in groups for launch in g["graphs"] for r in launch["rows"]]
                    if graph_rows:
                        rows = sorted(graph_rows, key=lambda r: r["start"])
                        passes.append({"run": run, "index": index, "phase": phase, "bs": bs, "toks": toks, "rows": rows})
            elif kind == "prefill":
                rows = sorted((r for g in segs if g["label"] in ("extend", "draft_extend") for r in g["rows"]), key=lambda r: r["start"])
                if rows:
                    passes.append({"run": run, "index": index, "phase": "prefill", "bs": bs, "toks": toks, "rows": rows})
    return passes


def read_fpm(shard):
    with gzip.open(shard, "rt") as stream:
        return [json.loads(line)["fpm"] for line in stream]


def nearest_record(records, phase, bs, toks):
    """The recorded step to price for a captured pass: median-KV decode of that batch size, or the closest prefill."""
    if phase == "prefill":
        pool = [r for r in records if r["scheduled_requests"]["num_prefill_requests"] == (bs or 1) and not r["scheduled_requests"]["num_decode_requests"]]
        if not pool or toks is None:
            return pool[len(pool) // 2] if pool else None
        return min(pool, key=lambda r: abs(r["scheduled_requests"]["sum_prefill_tokens"] - toks))
    pool = [r for r in records if r["scheduled_requests"]["num_decode_requests"] == bs and not r["scheduled_requests"]["num_prefill_requests"]]
    if not pool:
        return None
    median = statistics.median(r["scheduled_requests"]["sum_decode_kv_tokens"] for r in pool)
    return min(pool, key=lambda r: abs(r["scheduled_requests"]["sum_decode_kv_tokens"] - median))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("point")
    parser.add_argument("config_dir")
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--nsys", action="append", required=True)
    parser.add_argument("--phases", required=True)
    parser.add_argument("--worst", type=int, default=5)
    parser.add_argument(
        "--outlier-factor",
        type=float,
        default=1.5,
        help="a pass longer than this multiple of the median of its phase and batch size is a skew outlier, kept apart",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    from scripts.fpm_accuracy import score_sglang_steps as sc  # needs PYTHONPATH of the scorer checkout

    evid = HERE.parent
    timing = json.load(open(evid / "timing" / f"{args.point}.json"))
    width = int(timing.get("nextn") or 0) + 1
    estimator = sc.build_estimator(timing)
    shard = next((args.dataset_root / args.config_dir / "step-capture" / "seed42").glob("c*/profiling.jsonl.gz"))
    records = read_fpm(shard)
    wanted = set(args.phases.split(","))
    patterns = {}
    for kind, entries in sc.FORWARDS.items():
        for phase, _, pattern in entries:
            patterns[phase] = __import__("re").compile(pattern)

    out = []
    for fp in load_forward_passes(args.nsys):
        if fp["phase"] not in wanted:
            continue
        record = nearest_record(records, fp["phase"], fp["bs"], fp["toks"])
        if record is None:
            continue
        detail = estimator.estimate_forward_pass_detailed([sc.query(record, width)])
        ops = detail["ranks"][detail["max_rank"]]["operations"]
        predicted = collections.defaultdict(float)
        for op in ops:
            if patterns[fp["phase"]].match(op["name"]):
                predicted[d1.op_family(op["name"])] += op["latency_ms"]
        fam_rows = d1.classify_rows(fp["rows"], decode=fp["phase"] != "prefill")
        truth = d1.exclusive_ms(fp["rows"], fam_rows)
        kernels = collections.defaultdict(lambda: collections.defaultdict(float))
        for row, family in zip(fp["rows"], fam_rows, strict=True):
            kernels[family][row["name"][:100]] += row["dur"] / 1e6
        total_truth, total_pred = sum(truth.values()), sum(predicted.values())
        busy_truth = total_truth - truth.get("host_gap", 0.0)
        # a graph stage's idle time is part of its step; an eager prefill's idle time is launch-bound under nsys, so a
        # prefill is judged on its kernel time
        judged = busy_truth if fp["phase"] == "prefill" else total_truth
        out.append(
            {
                "run": fp["run"],
                "iteration": fp["index"],
                "phase": fp["phase"],
                "batch_size": fp["bs"],
                "num_tokens": fp["toks"],
                "priced_step": {
                    "decode_requests": record["scheduled_requests"]["num_decode_requests"],
                    "decode_kv_tokens": record["scheduled_requests"]["sum_decode_kv_tokens"],
                    "prefill_tokens": record["scheduled_requests"]["sum_prefill_tokens"],
                    "prefill_kv_tokens": record["scheduled_requests"]["sum_prefill_kv_tokens"],
                },
                "truth_ms": {f: round(truth.get(f, 0.0), 6) for f in d1.FAMILIES},
                "predicted_ms": {f: round(predicted.get(f, 0.0), 6) for f in d1.FAMILIES},
                "truth_total_ms": total_truth,
                "predicted_total_ms": total_pred,
                "truth_busy_ms": busy_truth,
                "rel_error_pct": (total_pred / judged - 1) * 100 if judged else None,
                "rel_error_total_pct": (total_pred / total_truth - 1) * 100 if total_truth else None,
                "kernels_ms": {f: dict(sorted(k.items(), key=lambda kv: -kv[1])[:8]) for f, k in kernels.items()},
            }
        )
    medians = {}
    for x in out:
        medians.setdefault((x["phase"], x["batch_size"]), []).append(x["truth_total_ms"])
    medians = {k: statistics.median(v) for k, v in medians.items()}
    for x in out:
        # rank skew stretches graph stages with collectives; prefill sizes differ by 100x, so "longer than usual" says nothing there
        x["skew_outlier"] = x["phase"] != "prefill" and x["truth_total_ms"] > args.outlier_factor * medians[(x["phase"], x["batch_size"])]
    chosen, outliers = [], collections.Counter()
    for phase in sorted(wanted):
        items = [x for x in out if x["phase"] == phase and x["rel_error_pct"] is not None]
        outliers[phase] = sum(x["skew_outlier"] for x in items)
        items = [x for x in items if not x["skew_outlier"]] or items
        items.sort(key=lambda x: -abs(x["rel_error_pct"]))
        chosen += items[: args.worst]
    def group(x):
        if x["phase"] != "prefill":
            return x["phase"]
        tokens = x["num_tokens"] or 0
        return "prefill<1k" if tokens < 1024 else "prefill1k-4k" if tokens < 4096 else "prefill>=4k"

    aggregate = {}
    for name in sorted({group(x) for x in out}):
        phase = "prefill" if name.startswith("prefill") else name
        items = [x for x in out if group(x) == name and x["rel_error_pct"] is not None]
        kept = [x for x in items if not x["skew_outlier"]] or items
        if not kept:
            continue
        aggregate[name] = {
            "phase": phase,
            "passes": len(items),
            "skew_outliers": sum(x["skew_outlier"] for x in items),
            "averaged": len(kept),
            "batch_sizes": sorted({x["batch_size"] for x in kept if x["batch_size"] is not None}),
            "truth_ms": {f: round(statistics.mean(x["truth_ms"][f] for x in kept), 4) for f in d1.FAMILIES},
            "predicted_ms": {f: round(statistics.mean(x["predicted_ms"][f] for x in kept), 4) for f in d1.FAMILIES},
            "truth_total_ms": round(statistics.mean(x["truth_total_ms"] for x in kept), 4),
            "predicted_total_ms": round(statistics.mean(x["predicted_total_ms"] for x in kept), 4),
            "mean_rel_error_pct": round(statistics.mean(x["rel_error_pct"] for x in kept), 2),
            "tokens": sorted({x["num_tokens"] for x in kept if x["num_tokens"] is not None}) if phase == "prefill" else None,
            "judged_on": "kernel time (host_gap excluded)" if phase == "prefill" else "whole window (host_gap included)",
        }
    args.out.write_text(
        json.dumps(
            {
                "point": args.point,
                "width": width,
                "all_passes": len(out),
                "skew_outliers": dict(outliers),
                "outlier_factor": args.outlier_factor,
                "aggregate": aggregate,
                "steps": chosen,
            },
            indent=1,
        )
    )
    for phase in sorted(wanted):
        items = [x for x in out if x["phase"] == phase]
        if items:
            print(
                f"{phase}: {len(items)} passes ({outliers[phase]} skew outliers), mean rel error "
                f"{statistics.mean(x['rel_error_pct'] for x in items):+.1f} %, kept {min(args.worst, len(items))} worst"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
