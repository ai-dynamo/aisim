# SPDX-License-Identifier: Apache-2.0
"""Compare the tiled candidate with native Hybrid on Gym's strict online C protocol."""

import argparse
import json
import math
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from candidate import basis, fit_coefficients
from gym_run import REPO, REV, HfDataset, compare, load_overrides, shape

# isort: split
from scripts.fpm_accuracy.models.scenario_predictors import create_scenario_predictor
from scripts.fpm_accuracy.scenario_contract import ONLINE_UPDATE_INTERVAL_MS
from scripts.fpm_accuracy.scenarios import score_scenario


class RecordPredictions:
    def __init__(self, native, points, observations):
        self.native = native
        self.points = points
        self.observations = observations
        self.index = 0
        self.identity_mismatches = 0

    def predict(self, features):
        i = self.index
        self.index += 1
        self.identity_mismatches += (
            features.iteration_id != self.observations[i].iteration.iteration_id
        )
        result = self.native.predict(features)
        if (
            result.value_ms is not None
            and math.isfinite(result.value_ms)
            and result.value_ms >= 0
        ):
            self.points[i] = result.value_ms
        return result

    def __getattr__(self, name):
        return getattr(self.native, name)


def scheduled_candidate(observations):
    predictions = np.full(len(observations), -1.0)
    buffers = defaultdict(lambda: deque(maxlen=64))
    admitted = defaultdict(int)
    coefficients = {}
    anchor = observations[0].event_time_ms
    last_tick = updates = 0
    for i, obs in enumerate(observations):
        item = shape(obs.iteration)
        if item is not None:
            group, coords = item
            features = basis(coords)
            if group in coefficients:
                predictions[i] = max(0.001, float(features @ coefficients[group]))
        tick = math.floor((obs.event_time_ms - anchor) / ONLINE_UPDATE_INTERVAL_MS)
        if tick > last_tick:
            last_tick = tick
            updates += 1
            if item is not None:
                buffers[group].append((features, obs.actual_ms))
                admitted[group] += 1
                if admitted[group] >= 5 and (admitted[group] - 5) % 16 == 0:
                    design, y = zip(*buffers[group], strict=True)
                    coefficients[group] = fit_coefficients(
                        np.stack(design), np.asarray(y)
                    )
    return predictions, updates


def run_case(root, overview):
    ident = overview["catalog_id"]
    dataset = HfDataset(
        root,
        repo_id=REPO,
        revision=REV,
        overrides=load_overrides(None),
        overrides_sha256=None,
        configuration_ids=[ident],
    )
    (config,) = dataset.configurations()
    case = dataset.measurement_case(
        config.configuration_path, snapshot_id=config.snapshot_id
    )
    assert (
        str(case.ordering) == "chronological"
        and case.measurement_membership_sha256 == overview["membership_sha256"]
    )
    observations = case.observations
    hybrid = np.full(len(observations), -1.0)
    recorders = []

    def factory(*args, **kwargs):
        recorder = RecordPredictions(
            create_scenario_predictor(*args, **kwargs), hybrid, observations
        )
        recorders.append(recorder)
        return recorder

    gym = score_scenario(case, "hybrid", "c", factory=factory)
    tiled, updates = scheduled_candidate(observations)
    if recorders:
        (recorder,) = recorders
        assert recorder.index == len(observations) and not recorder.identity_mismatches
        assert updates == gym["online_schedule"]["submitted_observation_count"]
    actual = np.array([o.actual_ms for o in observations])

    def ape(ms):
        return np.where(ms >= 0, np.abs(ms / actual - 1) * 100, -1)

    hybrid_ape = ape(hybrid)
    metrics = gym["metrics"]["all"]
    assert metrics["predicted_count"] == np.count_nonzero(hybrid >= 0)
    if metrics["predicted_count"]:
        assert np.isclose(hybrid_ape[hybrid >= 0].mean(), metrics["mape_pct"])
    phases = np.array([str(o.workload_kind) for o in observations])
    masks = {k: phases == k for k in ("decode", "prefill", "mixed")}
    masks["all"] = np.ones(len(observations), dtype=bool)
    return {
        "catalog_id": ident,
        "config": config.configuration_path,
        "membership_sha256": case.measurement_membership_sha256,
        "n": len(observations),
        "admission_ticks": updates,
        "native_metrics": metrics,
        "native_status": gym["status"],
        "challenger": compare({"strict_c": ape(tiled)}, {"hybrid": hybrid_ape}, masks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--overview", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(f.read_text()) for f in sorted(args.overview.glob("cfg*.json"))]
    rows = [
        r for r in rows if r["status"] == "ready" and r["ordering"] == "chronological"
    ]
    if not rows:
        raise ValueError("No timestamped overview cases")
    with ProcessPoolExecutor(len(rows), max_tasks_per_child=1) as pool:
        cases = [
            j.result() for j in [pool.submit(run_case, args.root, r) for r in rows]
        ]
    args.output.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
