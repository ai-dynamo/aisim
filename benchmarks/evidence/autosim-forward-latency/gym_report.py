# SPDX-License-Identifier: Apache-2.0
"""Validate both suites against the source inventory and summarize matched errors."""

import argparse
import gzip
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from gym_run import REV, read_verified

# isort: split
from scripts.fpm_accuracy.scenario_contract import (
    METHODS,
    PROTOCOL_ID,
    ROW_FIELDS,
    SCENARIOS,
    SCHEMA_VERSION,
    TRAIN_PERCENTAGES,
    validate_scenario_row,
)


def matched(rows, candidate, method, phase="all"):
    pairs = [
        r["challenger"][candidate]["paired"][method][phase]
        for r in rows
        if "challenger" in r and method in r["challenger"][candidate]["paired"]
    ]
    covered = [p for p in pairs if p["n"]]
    n = sum(p["n"] for p in covered)
    return {
        "paired_observations": n,
        "candidate_mape_pct": sum(p["challenger_ape_sum"] for p in covered) / n
        if n
        else None,
        "gym_mape_pct": sum(p["baseline_ape_sum"] for p in covered) / n if n else None,
        "configurations_compared": len(covered),
        "configurations_won_by_candidate": sum(
            p["challenger_ape_sum"] < p["baseline_ape_sum"] for p in covered
        ),
    }


def aggregate(rows):
    ready = [r for r in rows if r["status"] == "ready"]
    counts = Counter(r["status"] for r in rows)
    return {
        "inventory": dict(counts),
        "eligible_observations": sum(r["n"] for r in ready),
        "observations_by_ordering": {
            k: sum(r["n"] for r in ready if r["ordering"] == k)
            for k in sorted({r["ordering"] for r in ready})
        },
        "coverage": {
            **{
                m: sum(
                    r["methods"][m]["metrics"]["all"]["predicted_count"] for r in ready
                )
                for m in ("regression", "warmup", "nowarmup", "learned")
            },
            **{
                m: sum(r["challenger"][m]["n"] for r in ready)
                for m in ("online", "offline")
            },
        },
        "paired": {
            population: {
                m: {
                    p: matched(group, c, m, p)
                    for p in ("all", "prefill", "decode", "mixed")
                }
                for c, m in (
                    ("online", "regression"),
                    ("online", "warmup"),
                    ("online", "nowarmup"),
                    ("offline", "learned"),
                )
            }
            for population, group in (
                ("all", ready),
                (
                    "chronological",
                    [r for r in ready if r["ordering"] == "chronological"],
                ),
            )
        },
    }


def scenario_summary(rows):
    scores = {}
    for scenario in SCENARIOS:
        scores[scenario] = {}
        for method in METHODS:
            cells = [
                r["results"][scenario][method] for r in rows if r["status"] == "ready"
            ]
            cells = [c for c in cells if c is not None]
            if not cells:
                continue
            metrics = [c["metrics"]["all"] for c in cells]
            n = sum(m["predicted_count"] for m in metrics)
            scores[scenario][method] = {
                "statuses": dict(Counter(c["status"] for c in cells)),
                "measured_count": sum(m["measured_count"] for m in metrics),
                "predicted_count": n,
                "mape_pct": sum(
                    m["predicted_count"] * (m["mape_pct"] or 0) for m in metrics
                )
                / n
                if n
                else None,
            }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--overview", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--ops", type=Path, required=True)
    parser.add_argument("--hybrid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    catalog = json.loads((args.root / "catalog/dataset.json").read_text())
    ids = {
        entry["configuration_id"]
        for entry in read_verified(args.root, catalog["categories"]["fpm"]["index"])[
            "entries"
        ]
    }

    def read(directory):
        rows = [json.loads(p.read_text()) for p in sorted(directory.glob("cfg-*.json"))]
        if {r["catalog_id"] for r in rows} != ids or len(rows) != len(ids):
            raise ValueError(f"Incomplete inventory in {directory}")
        return rows

    overview, scenarios, ops = read(args.overview), read(args.scenarios), read(args.ops)
    for o, op in zip(overview, ops, strict=True):
        assert (o["catalog_id"], o["status"], o.get("membership_sha256")) == (
            op["catalog_id"],
            op["status"],
            op.get("membership_sha256"),
        )
    for o, s in zip(overview, scenarios, strict=True):
        assert (o["catalog_id"], o["status"]) == (s["catalog_id"], s["status"])
        if "results" in s:
            assert (
                o["membership_sha256"] == s["membership_sha256"]
                and o["n"] == s["measurement_count"]
            )
            canonical = {k: s[k] for k in (*ROW_FIELDS, "results", "split_results")}
            source = {
                **{k: s[k] for k in ROW_FIELDS},
                "results": o["methods"],
                "ordering": o["ordering"],
                "membership_sha256": o["membership_sha256"],
                "measurement_count": o["n"],
                "status": o["status"],
                "configuration_path": o["config"],
                "model": o["model"],
            }
            validate_scenario_row(canonical, source, SCHEMA_VERSION)
            assert set(s["results"]) == set(SCENARIOS)
            assert set(s["split_results"]) == {str(p) for p in TRAIN_PERCENTAGES}
    strict = json.loads(args.hybrid.read_text())
    timestamped = {
        s["catalog_id"]: s
        for s in scenarios
        if s["status"] == "ready" and s["ordering"] == "chronological"
    }
    assert {r["catalog_id"] for r in strict} == set(timestamped) and len(strict) == len(
        timestamped
    )
    for r in strict:
        s = timestamped[r["catalog_id"]]
        native = s["results"]["c"]["hybrid"]
        assert (
            r["membership_sha256"] == s["membership_sha256"]
            and r["native_status"] == native["status"]
        )
        assert native["metrics"]["all"] == r["native_metrics"]
    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "dataset_revision": REV,
        "wheel_version": version("aisim"),
        "scenario_protocol": PROTOCOL_ID,
        **aggregate(overview),
        "operator": {
            "matched": {
                phase: matched(ops, "online", "op_level", phase)
                for phase in ("all", "prefill", "decode", "mixed")
            },
            "ready_case_statuses": dict(
                Counter(
                    row["methods"]["op_level"]["status"]
                    for row in ops
                    if row["status"] == "ready"
                )
            ),
            "predicted_count": sum(
                row["methods"]["op_level"]["metrics"]["all"]["predicted_count"]
                for row in ops
                if row["status"] == "ready"
            ),
        },
        "scenario_default_split": scenario_summary(scenarios),
        "strict_c_hybrid": {
            "eligible_observations": sum(r["n"] for r in strict),
            "native_predictions": sum(
                r["native_metrics"]["predicted_count"] for r in strict
            ),
            "candidate_predictions": sum(
                r["challenger"]["strict_c"]["n"] for r in strict
            ),
            "matched": {
                phase: matched(strict, "strict_c", "hybrid", phase)
                for phase in ("all", "prefill", "decode", "mixed")
            },
            "cases": strict,
        },
    }
    (args.output / "gym-summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for name, rows in (("overview", overview), ("scenarios", scenarios), ("ops", ops)):
        data = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
        (args.output / f"gym-{name}.json.gz").write_bytes(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    main()
