# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate the frozen tiled formula on official TP4 full-forward holdouts."""

import argparse
import json
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from benchmark import KEYS, digest, evaluate, fetch, stats
from native import build, predict


def test_rows(path):
    heldout = json.loads(path.read_text())
    groups = defaultdict(dict)
    for record in heldout["attempts"]:
        assert record["geometry_qualified"]
        geometry = record["geometry"]
        key = (
            geometry["batch_size"],
            geometry.get("total_prefill_tokens", 0),
            geometry["total_kv_read_tokens"],
        )
        trials = groups[key]
        assert record["trial_index"] not in trials
        trials[record["trial_index"]] = record["observed_ms"]
    assert len(groups) == 38
    rows = []
    for shape, trials in sorted(groups.items()):
        assert set(trials) == set(range(10))
        rows.append(
            dict(zip(KEYS, shape), latency_ms=statistics.median(trials.values()))
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autosim", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reductions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    upstream = args.autosim.resolve()
    sys.path.insert(0, str(upstream / "py"))
    results = {}
    for gpu in ("gb200", "h200", "b200"):
        profile = gpu + "-tp4-full"
        reduction = args.reductions / (gpu + "-verified")
        receipt = json.loads((reduction / "reduction-receipt.json").read_text())
        assert (
            receipt["state"] == "native_admission_and_byte_identical_reduction_passed"
        )
        root = args.cache / profile
        source, identity = fetch(profile, root, "four_gpu_hf_dataset.json")
        assert digest(source.read_bytes()) == digest(
            (reduction / "reproduced-fpm.parquet").read_bytes()
        )
        train = pq.read_table(source).to_pylist()
        test = test_rows(reduction / "heldout.json")
        assert {tuple(r[k] for k in KEYS) for r in train}.isdisjoint(
            tuple(r[k] for k in KEYS) for r in test
        )
        with tempfile.TemporaryDirectory() as tmp:
            preds = evaluate(
                "tiled",
                train + test,
                ["train"] * len(train) + ["test"] * len(test),
                ["train", "test"],
                upstream,
                Path(tmp),
            )["test"]
        fpm = build("FPM", root, identity)
        try:
            native = [predict(fpm, r) for r in test]
        finally:
            fpm.close()
        scores = {"AutoSim": stats(test, preds), "FPM": stats(test, native)}
        # The independent published comparison is a cross-check on the target and units.
        published = {"gb200": 1.18418035, "h200": 1.50639143, "b200": 8.48723299}
        assert np.isclose(published[gpu], scores["FPM"]["mape_pct"], atol=0.00001), (
            scores
        )
        results[profile] = {
            "test": scores,
            "source_sha256": digest(source.read_bytes()),
            "heldout_sha256": digest((reduction / "heldout.json").read_bytes()),
            "test_predictions": [
                {
                    "shape": [r[k] for k in KEYS],
                    "measured_ms": r["latency_ms"],
                    "AutoSim": a,
                    "FPM": f,
                }
                for r, a, f in zip(test, preds, native, strict=True)
            ],
        }
        print(profile, scores, flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
