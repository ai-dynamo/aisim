# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate candidate programs with AutoSim's Python data plane and AISim's native SDK."""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from native import build, predict

HERE = Path(__file__).resolve().parent
AISIM = HERE.parents[2]
PROFILES = AISIM / "python/aisim/src/aisim_core/systems/profiles"
KEYS = ("batch_size", "total_prefill_tokens", "total_kv_read_tokens")
FORMS = ("linear", "tiled", "interaction")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(profile, root, manifest_name="hf_dataset.json"):
    manifest = json.loads((PROFILES / "dsv41_fpm" / manifest_name).read_text())
    record = manifest["profiles"][profile]
    for file in record["files"]:
        path = root / file["target"]
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            url = f"https://huggingface.co/datasets/{manifest['repo_id']}/resolve/{manifest['revision']}/{file['path']}"
            data = urllib.request.urlopen(url, timeout=60).read()
            if digest(data) != file["sha256"]:
                raise ValueError(f"Download hash mismatch for {path}")
            path.write_bytes(data)
        if digest(path.read_bytes()) != file["sha256"]:
            raise ValueError(f"Cache hash mismatch for {path}")
    (parquet,) = [
        root / f["target"] for f in record["files"] if f["target"].endswith(".parquet")
    ]
    return parquet, record["identity"]


def partition(rows):
    groups = defaultdict(list)
    geometry = [tuple(row[k] for k in KEYS) for row in rows]
    if len(set(geometry)) != len(rows):
        raise ValueError("Repeated geometry requires grouped handling")
    for i, (b, q, kv) in enumerate(geometry):
        groups[b, q > 0].append(i)
    folds = ["train"] * len(rows)
    for group in groups.values():
        # The two endpoint rows were used to check SDK units. Reserve them for training.
        eligible = [i for i in group if i not in (0, len(rows) - 1)]
        ordered = sorted(
            eligible, key=lambda i: digest(f"pilot-v1/{geometry[i]}".encode())
        )
        n = len(group) // 5
        for i in ordered[:n]:
            folds[i] = "val"
        for i in ordered[n : 2 * n]:
            folds[i] = "test"
    return folds


def truncated_store(source, destination, table, indices):
    source_file = next(source.rglob("*.parquet"))
    shutil.copytree(source, destination)
    path = destination / source_file.relative_to(source)
    pq.write_table(table.take(indices), path)
    sidecar = path.with_suffix(".metadata.json")
    meta = json.loads(sidecar.read_text())
    meta.update(
        row_count=len(indices),
        parquet_sha256=digest(path.read_bytes()),
        benchmark_subset="pilot-v1 training geometries only",
    )
    sidecar.write_text(json.dumps(meta))
    return path


def evaluate(form, rows, folds, splits, upstream, work):
    from autosim_eval.runner import run_eval

    samples = defaultdict(list)
    for r, fold in zip(rows, folds, strict=True):
        if fold in splits:
            samples[fold].append(([r[k] for k in KEYS], r["latency_ms"]))
    access = """
import numpy as np
def load_samples():
    return {split: [dict(data_in=np.zeros((1, 1)), data_out=np.array([[latency]]),
                         scalars=np.array(shape, dtype=float), dt=1.0) for shape, latency in values]
            for split, values in DATA.items()}
"""
    # The trusted parent records raw predictions before the stock trajectory scorer.
    capture = work / "predictions.json"
    if capture.exists():
        capture.unlink()
    comparison = (upstream / "py/autosim_eval/seed/rollout_rmse.py").read_text()
    comparison += "\nCAPTURE = " + repr(str(capture)) + "\n"
    comparison += """
_original_score = score_splits
def score_splits(by_split, *args, **kwargs):
    import json
    with open(CAPTURE, 'w') as output:
        json.dump({s: [float(r['preds'].item()) for r in records] for s, (records, _) in by_split.items()}, output)
    return _original_score(by_split, *args, **kwargs)
"""
    code = (
        (HERE / "candidate.py")
        .read_text()
        .replace('FORM = "tiled"', f'FORM = "{form}"')
    )
    req = {
        "simulationId": form,
        "datasetId": "forward_latency",
        "language": "python",
        "fieldNames": ["latency_ms"],
        "runCode": code,
        "accessCode": "DATA = " + repr(dict(samples)) + "\n" + access,
        "comparisonCode": comparison,
        "fit": True,
        "splits": splits,
        "seed": 0,
    }
    result = run_eval(req)
    metric = "valRmse" if "val" in splits else "testRmse"
    if not capture.exists() or result.get(metric) is None:
        raise RuntimeError(
            f"AutoSim failed for {form}: {result.get('message')}, {result.get('fitError')}"
        )
    predictions = json.loads(capture.read_text())
    for split in splits:
        assert (
            len(predictions[split]) == len(samples[split])
            and np.isfinite(predictions[split]).all()
        )
    return predictions


def stats(rows, predictions):
    usable = [
        (r, p)
        for r, p in zip(rows, predictions, strict=True)
        if p is not None and np.isfinite(p)
    ]
    if not usable:
        return {"count": 0, "total": len(rows)}
    error = [abs(p / r["latency_ms"] - 1) * 100 for r, p in usable]
    return {
        "count": len(usable),
        "total": len(rows),
        "mape_pct": np.mean(error),
        "p90_ape_pct": np.percentile(error, 90),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autosim", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--test",
        action="store_true",
        help="Score only the validation-selected winner on test",
    )
    args = parser.parse_args()
    upstream = args.autosim.resolve()
    sys.path.insert(0, str(upstream / "py"))
    report = {}
    for tp in (2, 4):
        profile = f"b300_sxm-tp{tp}-full"
        root = args.cache.resolve() / profile
        path, identity = fetch(profile, root)
        table = pq.read_table(path)
        rows = table.to_pylist()
        folds = partition(rows)
        val = [r for r, f in zip(rows, folds) if f == "val"]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            val_scores = {}
            for form in FORMS:
                predictions = evaluate(
                    form, rows, folds, ["train", "val"], upstream, work
                )
                val_scores[form] = stats(val, predictions["val"])
            winner = min(val_scores, key=lambda form: val_scores[form]["mape_pct"])
            result = report[profile] = {
                "validation": val_scores,
                "selected": winner,
                "split_counts": {f: folds.count(f) for f in ("train", "val", "test")},
                "source_sha256": digest(path.read_bytes()),
            }
            print(profile, val_scores, winner, flush=True)
            if args.test:
                predictions = evaluate(
                    winner, rows, folds, ["train", "val", "test"], upstream, work
                )
                test_rows = [r for r, f in zip(rows, folds) if f == "test"]
                results = {"AutoSim": predictions["test"]}
                op_root = PROFILES / "dsv41" / ("tp2/full" if tp == 2 else "full")
                store = work / "fpm"
                truncated_store(
                    root, store, table, [i for i, f in enumerate(folds) if f == "train"]
                )
                failures = {}
                for mode in ("FPM", "Ops", "Hybrid"):
                    model = build(mode, store if mode == "FPM" else op_root, identity)
                    results[mode] = []
                    try:
                        for r in test_rows:
                            try:
                                results[mode].append(predict(model, r))
                            except (RuntimeError, ValueError) as exc:
                                failures.setdefault(mode, []).append(str(exc))
                                results[mode].append(None)
                    finally:
                        model.close()
                result["test"] = {m: stats(test_rows, p) for m, p in results.items()}
                common = [
                    i
                    for i in range(len(test_rows))
                    if all(
                        p[i] is not None and np.isfinite(p[i]) for p in results.values()
                    )
                ]
                result["paired"] = {
                    m: stats([test_rows[i] for i in common], [p[i] for i in common])
                    for m, p in results.items()
                }
                result["failures"] = failures
                result["test_predictions"] = [
                    dict(
                        shape=[r[k] for k in KEYS],
                        measured_ms=r["latency_ms"],
                        **{m: p[i] for m, p in results.items()},
                    )
                    for i, r in enumerate(test_rows)
                ]
                print("test", result["test"], flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
