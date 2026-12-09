# SPDX-License-Identifier: Apache-2.0
"""Run the public FPM Gym overview and paired challenger comparisons, one catalog entry per process."""

import argparse
import fcntl
import hashlib
import json
import sys
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np
from candidate import basis, fit_coefficients

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.fpm_accuracy.evaluate import evaluate_case, score
from scripts.fpm_accuracy.hf import HfDataset
from scripts.fpm_accuracy.hf.overrides import load_overrides
from scripts.fpm_accuracy.models.learned_predictor import training_observation_ids
from scripts.fpm_accuracy.scenarios import evaluate_scenario_case
from scripts.notifications.accuracy_digest import decode_points

REV = "f3a67509673fafa379ccbda4192fc6085ea51d15"
REPO = "ai-dynamo/aisim-data"


def read_verified(root, ref):
    raw = (root / ref["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError(f"Checksum mismatch for {ref['path']}")
    return json.loads(raw)


def shape(iteration):
    # Mixed queues were outside the original equation. For pure multirank
    # iterations use Gym's scheduled-load representative, never the slowest label.
    phases = {rank.workload_kind.value for rank in iteration.ranks} - {"empty"}
    if phases not in ({"prefill"}, {"decode"}):
        return None
    rank = iteration.representative_rank
    s = rank.scheduled
    b = s.num_prefill_requests if s.sum_prefill_tokens else s.num_decode_requests
    if not b:
        return None
    kv = s.sum_prefill_kv_tokens if s.sum_prefill_tokens else s.sum_decode_kv_tokens
    return (rank.worker_id, rank.workload_kind.value), (b, s.sum_prefill_tokens, kv)


def predictions(case):
    observations = case.observations
    n = len(observations)
    online, offline = np.full(n, -1.0), np.full(n, -1.0)
    actual = np.array([o.actual_ms for o in observations])
    selected = training_observation_ids(observations)
    training = np.array([o.observation_id in selected for o in observations])
    design = np.zeros((n, 10))
    groups = defaultdict(list)
    reasons = Counter()
    for i, o in enumerate(observations):
        record = shape(o.iteration)
        if record is None:
            reasons["mixed_or_unrepresentable"] += 1
            continue
        store, coords = record
        groups[store].append(i)
        design[i] = basis(coords)
    for rows in groups.values():
        ids = np.asarray(rows)
        train, test = ids[training[ids]], ids[~training[ids]]
        if len(train) >= 5 and len(test):
            coef = fit_coefficients(design[train], actual[train])
            offline[test] = (
                np.abs(np.maximum(0.001, design[test] @ coef) / actual[test] - 1) * 100
            )
        # Predict every observation in a block before admitting that block's labels.
        # First fit after 5, then refresh every 16 accepted observations, retaining 64.
        reasons["online_cold_start"] += min(5, len(ids))
        for start in range(5, len(ids), 16):
            previous = ids[max(0, start - 64) : start]
            block = ids[start : start + 16]
            coef = fit_coefficients(design[previous], actual[previous])
            online[block] = (
                np.abs(np.maximum(0.001, design[block] @ coef) / actual[block] - 1)
                * 100
            )
    if not np.isfinite(online).all() or not np.isfinite(offline).all():
        raise ValueError("non-finite challenger prediction")
    return {"online": online, "offline": offline}, dict(reasons)


def compare(challengers, baselines, workload):
    results = {}
    for name, values in challengers.items():
        overall = values >= 0
        entry = {
            "n": int(overall.sum()),
            "ape_sum": float(values[overall].sum()),
            "paired": {},
        }
        for base, ape in baselines.items():
            matched = overall & (ape >= 0)
            by_phase = {}
            for phase, mask in workload.items():
                use = matched & mask
                by_phase[phase] = {
                    "n": int(use.sum()),
                    "challenger_ape_sum": float(values[use].sum()),
                    "baseline_ape_sum": float(ape[use].sum()),
                    "challenger_wins": int(np.count_nonzero(values[use] < ape[use])),
                }
            entry["paired"][base] = by_phase
        results[name] = entry
    return results


def score_entry(root, item, suite="overview"):
    ref = item["manifest"]
    envelope = read_verified(root, ref)
    identity = item["configuration_id"]
    row = {
        "catalog_id": identity,
        "path": ref["path"],
        "model": item["identity"]["model"],
    }
    leaves = [
        f for f in envelope["artifacts"] if f["role"] == "legacy-configuration-manifest"
    ]
    if not leaves:
        return {
            **row,
            "status": "outside_gym_manifest_schema",
            "roles": sorted({f["role"] for f in envelope["artifacts"]}),
        }
    dataset = HfDataset(
        root,
        repo_id=REPO,
        revision=REV,
        overrides=load_overrides(None),
        overrides_sha256=None,
        configuration_ids=[identity],
    )
    configs = dataset.configurations()
    if not configs:
        return {**row, "status": "historical_only"}
    (config,) = configs
    case = dataset.measurement_case(
        config.configuration_path, snapshot_id=config.snapshot_id
    )
    print(
        f"Case {config.configuration_path}: {case.status}, {len(case.observations)} observations",
        flush=True,
    )
    if suite == "ops":
        row.update(
            status=str(case.status),
            ordering=str(case.ordering),
            n=len(case.observations),
            config=config.configuration_path,
            membership_sha256=case.measurement_membership_sha256,
        )
        if row["status"] == "ready":
            native = score(case, "op_level", include_points=True)
            ape = np.asarray(decode_points(native.pop("_points")))
            row["methods"] = {"op_level": native}
            assert (
                len(ape) == row["n"]
                and (ape >= 0).sum() == native["metrics"]["all"]["predicted_count"]
            )
            if np.any(ape >= 0):
                challengers, _ = predictions(case)
                kinds = np.asarray([o.workload_kind.value for o in case.observations])
                workload = {k: kinds == k for k in ("prefill", "decode", "mixed")}
                workload["all"] = np.ones(len(kinds), dtype=bool)
                row["challenger"] = compare(
                    {"online": challengers["online"]}, {"op_level": ape}, workload
                )
        return row
    if suite == "scenarios":
        return {**row, **evaluate_scenario_case(case)}
    comparison = {}
    gym = evaluate_case(case, comparison=comparison)
    row.update(
        status=gym["status"],
        ordering=gym["ordering"],
        config=config.configuration_path,
        n=gym["measurement_count"],
        skipped=gym["skipped_count"],
        membership_sha256=gym["membership_sha256"],
        methods=gym["results"],
        issues=[
            {"reason": issue.reason, "count": issue.count} for issue in case.issues
        ],
    )
    if row["n"]:
        (points,) = comparison.values()
        order_hash = hashlib.sha256(
            json.dumps([o.observation_id for o in case.observations]).encode()
        ).hexdigest()
        assert points["order_sha256"] == order_hash
        base = {m: np.asarray(decode_points(p)) for m, p in points["methods"].items()}
        for m, values in base.items():
            successful = values[values >= 0]
            metric = gym["results"][m]["metrics"]["all"]
            assert (
                len(values) == row["n"] and len(successful) == metric["predicted_count"]
            )
            if len(successful):
                assert np.isclose(successful.mean(), metric["mape_pct"])
        challengers, reasons = predictions(case)
        kinds = np.asarray([o.workload_kind.value for o in case.observations])
        workload = {k: kinds == k for k in ("prefill", "decode", "mixed")}
        workload["all"] = np.ones(len(kinds), dtype=bool)
        row.update(
            challenger=compare(challengers, base, workload),
            unavailable_reasons=reasons,
            order_sha256=order_hash,
        )
    return row


def run_one(root, item, out, suite="overview"):
    path = out / (item["configuration_id"] + ".json")
    locks = out / ".locks"
    locks.mkdir(exist_ok=True)
    with (locks / item["configuration_id"]).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            return json.loads(path.read_text())["status"]
        row = score_entry(root, item, suite)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
        tmp.replace(path)
        return row["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--root", type=Path, help="Verified data cache root for the pinned SHA"
    )
    source.add_argument(
        "--fetch-cache",
        type=Path,
        help="Fetch and verify the pinned evaluation data into this cache",
    )
    parser.add_argument(
        "--suite", choices=("overview", "scenarios", "ops"), default="overview"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.fetch_cache:
        from aisim_core.data.fetch import Cache, HfTransport, Selection, fetch

        from scripts.fpm_accuracy.hf.dataset import EVALUATION_EXCLUDED_ROLES

        staged = fetch(
            Selection(
                category="fpm", select_all=True, exclude_roles=EVALUATION_EXCLUDED_ROLES
            ),
            repo=REPO,
            revision=REV,
            transport=HfTransport(),
            cache=Cache(args.fetch_cache),
        )
        root = staged.root.resolve()
    else:
        root = args.root.resolve()
    if root.name != REV:
        raise ValueError("cache revision mismatch")
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    dataset = json.loads((root / "catalog/dataset.json").read_text())
    items = read_verified(root, dataset["categories"]["fpm"]["index"])["entries"]

    # Large streams start first so one late case doesn't hold up the campaign.
    def size(item):
        env = read_verified(root, item["manifest"])
        return sum(
            f["bytes"] for f in env["artifacts"] if f["role"] == "measurement-data"
        )

    pending = sorted(
        (i for i in items if not (out / (i["configuration_id"] + ".json")).exists()),
        key=size,
        reverse=True,
    )
    print(
        f"Gym inventory {len(items)}, pending {len(pending)}, wheel {version('aisim')}",
        flush=True,
    )
    errors = {}
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        jobs = {pool.submit(run_one, root, i, out, args.suite): i for i in pending}
        for job in as_completed(jobs):
            item = jobs[job]
            error = job.exception()
            if error is None:
                print("Completed", item["configuration_id"], job.result(), flush=True)
            else:
                traceback.print_exception(error)
                errors[item["configuration_id"]] = str(error)
    (out / "errors.json").write_text(json.dumps(errors, indent=2) + "\n")
    if errors:
        raise SystemExit(f"{len(errors)} cases require investigation")


if __name__ == "__main__":
    main()
