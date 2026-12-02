# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What-if (CPU, no records): price the GDN in_proj and in_proj_ba as SGLang's one fused BF16 GEMM in verify passes.
pred' = pred - ba(bs) + in_proj(bs) * ba_sol/in_proj_sol (memory-bound growth of N), on the bundle's seed-7 pairs.
Usage (from an AISim checkout, for scripts.fpm_accuracy):
  whatif_ba.py BUNDLE_PAIRS_DIR TIMING_DIR POINTS_JSON
BUNDLE_PAIRS_DIR holds the scored <point>.pairs.jsonl.gz of the bundle (5019bc9e1), TIMING_DIR the <point>.json timing
configs, POINTS_JSON the campaign point list (id, sku, tp)."""
import json, gzip, sys, collections
from pathlib import Path
from scripts.fpm_accuracy import score_sglang_steps as sc
B, T, POINTS = map(Path, sys.argv[1:4])
P = {p["id"]: p for p in json.load(open(POINTS))}
cells = collections.defaultdict(lambda: {"b": [], "a": [], "bs": collections.Counter(), "ba": {}})
for f in sorted(B.glob("*.pairs.jsonl.gz")):
    pid = f.name.split(".")[0]; p = P[pid]; key = f"{p['sku'].upper()} TP{p['tp']}"
    est = sc.build_estimator(json.load(open(T / f"{pid}.json"))); cache = {}
    def adj(bs):
        if bs not in cache:
            q = {"scheduled_requests": {"num_decode_requests": bs, "num_prefill_requests": 0, "sum_decode_kv_tokens": 40000 * bs,
                                        "sum_prefill_tokens": 0, "sum_prefill_kv_tokens": 0}}
            ops = {o["name"]: o for o in est.estimate_forward_pass_detailed([sc.query(q, 4)])["ranks"][0]["operations"]}
            ba, ip = ops["generation_gdn_in_proj_ba_gemm"], ops["generation_gdn_in_proj_gemm"]
            r = ba["details"]["sol"]["memory_ms"] / ip["details"]["sol"]["memory_ms"]
            cache[bs] = (-ba["latency_ms"] + ip["latency_ms"] * r, ba["latency_ms"])
        return cache[bs]
    for line in gzip.open(f, "rt"):
        r = json.loads(line)
        if r["level"] != "forward" or r["phase"] != "verify" or r["status"] != "scored": continue
        d, ba = adj(r["batch_size"]); m = r["measured_ms"]
        c = cells[key]; c["b"].append(r["predicted_ms"] / m - 1); c["a"].append((r["predicted_ms"] + d) / m - 1)
        c["bs"][r["batch_size"]] += 1; c["ba"][r["batch_size"]] = ba
for k in sorted(cells):
    c = cells[k]; n = len(c["b"])
    mb = sum(map(abs, c["b"])) / n * 100; bb = sum(c["b"]) / n * 100; ma = sum(map(abs, c["a"])) / n * 100; ba_ = sum(c["a"]) / n * 100
    top = c["bs"].most_common(1)[0][0]
    print(f"| {k} | {mb:.1f} ({bb:+.1f}) | {ma:.1f} ({ba_:+.1f}) | {c['ba'][top]*1e3:.0f} us at bs {top} | n={n} |")
