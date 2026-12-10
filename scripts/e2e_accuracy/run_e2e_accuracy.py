#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay a fixed public measurement cohort with the engine of one exact wheel.

The campaign runs no legacy estimate, whether or not the evaluated wheel ships
that command: every AIC result is recorded as unsupported.

Per-point checkpoints and shard results are internal workflow artifacts. Only a
complete, validated summary and qualification record are eligible for Pages.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from numbers import Real
from pathlib import Path

# Support direct execution as well as package imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.e2e_accuracy.build_e2e_accuracy_overview import build_summary, measurement_source_url
from scripts.e2e_accuracy.fetch_accuracy_measurements import MTP_POLICY, digest, validate_manifest
from scripts.e2e_accuracy.hf_measurements import MTP_POLICY as HF_MTP_POLICY
from scripts.e2e_accuracy.hf_measurements import check_pinned_dataset, read_dataset
from scripts.e2e_accuracy.source.cohort import select_points as select_resolved_points
from scripts.e2e_accuracy.source.recipes.runtime_evidence import prepare_runtime_evidence
from scripts.pages.build_pages_site import _accuracy_summary
from scripts.release.package_identity import installed_distribution, runtime_module

REPOSITORY = "https://github.com/ai-dynamo/aisim"


def encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def sha(value) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


def positive(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def wheel_identity(wheel: Path) -> dict:
    """Check the installed runtime bytes and imports against the single wheel."""
    dist = installed_distribution()
    checked = 0
    with zipfile.ZipFile(wheel) as archive:
        members = archive.namelist()
        application = "aisim" if "aisim/runner.py" in members else "aisimulate"
        for member in archive.namelist():
            if member.endswith("/") or not member.startswith(
                ("aisim/", "aisimulate/", "aiconfigurator/", "aisim_core/", "aisimulate_core/")
            ):
                continue
            installed = Path(dist.locate_file(member))
            if not installed.is_file() or archive.read(member) != installed.read_bytes():
                raise ValueError("installed package differs from qualified wheel")
            checked += 1
    if checked < 3:
        raise ValueError("wheel does not contain the unified package")
    for name in (f"{application}._runtime", f"{application}.runner"):
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(Path(dist.locate_file("")).resolve()):
            raise ValueError("import resolved outside installed wheel")
    return {"wheel_sha256": digest(wheel), "packages": {dist.metadata["Name"]: dist.version}}


def optional_positive(value):
    return float(value) if positive(value) else None


def measurement_chart_metrics(metrics, total_gpus, decode_gpus=None):
    e2e = optional_positive(metrics.get("mean_e2el"))
    total = metrics.get("tput_per_gpu")
    if not positive(total) and positive(metrics.get("total_token_throughput")):
        total = metrics["total_token_throughput"] / total_gpus
    output = metrics.get("output_tput_per_gpu")
    if positive(output) and decode_gpus and 0 < decode_gpus < total_gpus:
        # perf-DB reports per-decode-GPU on disagg rows; re-express per total GPU
        # so both sides of the accuracy chart share the same denominator. The
        # fallback below already yields a per-total value, so it must not be
        # rescaled.
        output = output * decode_gpus / total_gpus
    elif not positive(output) and positive(metrics.get("output_throughput")):
        output = metrics["output_throughput"] / total_gpus
    return {
        "silicon_e2e_ms": e2e * 1000 if e2e is not None else None,
        "silicon_total_per_gpu": optional_positive(total),
        "silicon_output_per_gpu": optional_positive(output),
    }


def replay_chart_metrics(metrics, total_gpus):
    return {
        "dynamo_e2e_ms": optional_positive(metrics.get("mean_e2e_latency_ms")),
        **{
            f"dynamo_{kind}_per_gpu": float(metrics[key]) / total_gpus if positive(metrics.get(key)) else None
            for kind, key in (
                ("output", "output_throughput_tok_s"),
                ("total", "total_throughput_tok_s"),
            )
        },
    }


def predict_resolved_point(point):
    if point.get("resolution_error"):
        return {
            "id": point["id"],
            "outcome": "unsupported",
            "reason": "source_unresolved",
        }

    runner_factory_type = runtime_module("aisim.runner").EngineReplayRunnerFactory
    replay = runtime_module("aisim.sweeper.replay")
    deployment_type, replay_type = replay.BackendDeploymentSpec, replay.ReplaySpec
    from scripts.e2e_accuracy.source.replay import replay_spec as resolved_replay_spec

    deployment = point["deployment"]
    config, bench = point["config"], point["benchmark"]
    try:
        try:
            database = runtime_module("aisim_core.sdk.perf_database")
        except ModuleNotFoundError:
            # 0.12 wheels ship the performance database under the aiconfigurator namespace only.
            database = importlib.import_module("aiconfigurator.sdk.perf_database")
        version = database.get_latest_database_version(system=deployment["system"], backend=deployment["backend"])
        if not version:
            raise ValueError("no performance-data version")
    except Exception:
        return {"id": point["id"], "outcome": "unsupported", "reason": "database_unavailable"}
    roles = deployment["roles"]
    shape = roles["decode" if config["disagg"] else "aggregated"]["topology"]
    row = {
        "silicon_github_run_id": point["source_row"].get("github_run_id"),
        "silicon_model": config["model"],
        "display_name": config["model"],
        "hf_model_path": deployment["model_path"],
        "hardware": config["hardware"],
        "framework": config["framework"],
        "precision": config["precision"],
        "spec_method": config["spec_method"],
        "disagg": config["disagg"],
        "config_id": sha([config["id"], bench.get("recipe_fingerprint")]),
        "isl": bench["isl"],
        "osl": bench["osl"],
        "conc": bench["conc"],
        "is_multinode": config["is_multinode"],
        "silicon_ttft_ms": bench["metrics"]["mean_ttft"] * 1000,
        "silicon_tpot_ms": bench["metrics"]["mean_tpot"] * 1000,
        "configuration_quality": deployment["configuration_quality"],
        "configuration": {"backend_version": version, "forward_model": "op_level"},
        # The public summary keeps its AIC series for stored results; the campaign no longer fills it.
        "aic_status": "unsupported",
        "aic_ttft_ms": None,
        "aic_tpot_ms": None,
        "aic_error": "the campaign does not run the legacy estimate",
        "aisimulate_status": "failed",
        "aisimulate_total_gpus": sum(
            spec["topology"]["tp"]
            * spec["topology"]["pp"]
            * spec["topology"]["attention_dp"]
            * spec["topology"]["workers"]
            for spec in roles.values()
        ),
        **{
            field: shape[key]
            for field, key in (
                ("tp_size", "tp"),
                ("pp_size", "pp"),
                ("attention_dp_size", "attention_dp"),
                ("moe_tp_size", "moe_tp"),
                ("moe_ep_size", "moe_ep"),
            )
        },
    }
    if mtp := roles["decode" if config["disagg"] else "aggregated"].get("mtp"):
        row["configuration"].update(
            mtp_depth=mtp["depth"],
            mtp_accepted_draft_tokens=mtp["accepted_draft_tokens"],
            mtp_acceptance_source=mtp["kind"],
        )
    total_gpus = row["aisimulate_total_gpus"]
    row.update(measurement_chart_metrics(bench["metrics"], total_gpus, decode_gpus=config.get("num_decode_gpu")))
    try:
        spec = resolved_replay_spec(deployment, version, deployment_type, replay_type)
        runner = runner_factory_type().create(0)
        try:
            metrics = runner.run(spec).metrics
        finally:
            runner.close()
        if metrics.get("completed_requests") != deployment["workload"]["request_count"]:
            raise ValueError("replay did not complete the source workload")
        ttft, tpot = metrics.get("mean_ttft_ms"), metrics.get("mean_tpot_ms")
        if not all(positive(value) for value in (ttft, tpot)):
            raise ValueError("invalid replay latency")
        row.update(
            aisimulate_status="success",
            dynamo_ttft_ms=ttft,
            dynamo_tpot_ms=tpot,
            aisimulate_runner="aisim.engine_replay",
            **replay_chart_metrics(metrics, total_gpus),
        )
    except Exception as error:
        row.update(aisimulate_error_type=type(error).__name__, aisimulate_error=str(error))
    return {"id": point["id"], "outcome": "evaluated", "row": row, "backend_version": version}


def resolve_points(points, cache_dir, workers, *, allow_estimated_defaults=False):
    from scripts.e2e_accuracy.source.deployment import inspect_deployment, read_deployment_recipe
    from scripts.e2e_accuracy.source.mtp import log_files, runtime_inputs
    from scripts.e2e_accuracy.source.recipes.inferencex_recipe import GitHubRecipeSource
    from scripts.e2e_accuracy.source.schema import SiliconRow

    source = GitHubRecipeSource(cache_dir=cache_dir, archived_runtime=True)

    def resolve(point):
        evidence = {}
        stage = "source_unresolved"
        try:
            parsed, mtp = None, None
            if point["config"]["spec_method"] == "mtp":
                stage = "mtp_source_unresolved"
                parsed = read_deployment_recipe(SiliconRow(**point["source_row"]), source)
                logs = log_files(point, cache_dir / "mtp-logs")
                evidence["mtp_runtime_logs"] = {role: [proof for _, proof in files] for role, files in logs.items()}
                stage = "mtp_configuration_unresolved"
                parsed, mtp = runtime_inputs(point, parsed, logs)
                if point.get("server_log_uses", 0) != 1 and any(
                    value["kind"] != "configured_synthetic" for value in mtp.values()
                ):
                    raise ValueError("shared or unidentified server log; acceptance window unresolved")
            deployment, evidence, issues = inspect_deployment(
                SiliconRow(**point["source_row"]),
                source,
                parsed=parsed,
                mtp_by_role=mtp,
                allow_estimated_defaults=allow_estimated_defaults,
            )
            return {**point, "deployment": deployment, "evidence": evidence, "resolution_error": issues}
        except Exception as error:
            if "missing acceptance" in str(error) or "missing configured synthetic acceptance" in str(error):
                stage = "mtp_acceptance_missing"
            return {**point, "evidence": evidence, "resolution_error": [{"stage": stage, "message": str(error)}]}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        resolved = []
        for point in pool.map(resolve, points):
            resolved.append(point)
            if len(resolved) % 50 == 0:
                print(f"Resolved source evidence for {len(resolved)}/{len(points)} points", flush=True)
        return resolved


def run_child(point: dict, timeout: int) -> dict:
    # Each child is bounded independently; native aborts and hangs cannot erase
    # the remaining cohort. The parent retains one outcome per selected point.
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "point"],
            input=encoded(point),
            capture_output=True,
            timeout=timeout,
            check=True,
        )
        value = json.loads(result.stdout)
        if value.get("id") != point["id"]:
            raise ValueError("child returned a different point")
        return value
    except (subprocess.SubprocessError, ValueError):
        return {
            "id": point["id"],
            "outcome": "worker_failed",
            "reason": "worker_failed",
        }


def validate_outcomes(points: list[dict], results: list[dict]) -> None:
    expected = {point["id"] for point in points}
    actual = [result["id"] for result in results]
    if len(expected) != len(points) or len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("campaign is incomplete or has overlapping points")
    if any(result.get("outcome") not in {"evaluated", "unsupported"} for result in results):
        raise ValueError("campaign child failed before recording its outcome")


def qualify_results(points: list[dict], results: list[dict]) -> list[dict]:
    validate_outcomes(points, results)
    rows = [result["row"] for result in results if result["outcome"] == "evaluated"]
    if not rows or not any(row.get("aisimulate_status") == "success" for row in rows):
        raise ValueError("campaign has no successful matched predictions")
    return rows


def campaign(args) -> None:
    preview = getattr(args, "preview", False)
    branch_pattern = r"[A-Za-z0-9][A-Za-z0-9._/-]*" if preview else r"release/[A-Za-z0-9][A-Za-z0-9._/-]*"
    if args.branch.endswith("/") or (args.branch != "main" and not re.fullmatch(branch_pattern, args.branch)):
        raise ValueError("expected main or release/* branch")
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        raise ValueError("expected full source commit")
    if not 1 <= args.workers <= 8:
        raise ValueError("workers must be in 1..8")
    manifest = json.loads(args.manifest.read_text())
    validate_manifest(manifest)
    identity = wheel_identity(args.wheel)
    tables = json.loads(args.tables.read_text())
    options = {"include_mtp": True} if manifest["selection_policy"] in {MTP_POLICY, HF_MTP_POLICY} else {}
    points, selection = select_resolved_points(tables, manifest["max_age_days"], **options)
    for point in points:
        point["id"] = sha([point["benchmark"]["id"], point["config"]["id"]])
    del tables
    points.sort(key=lambda point: point["id"])
    point_ids = [point["id"] for point in points]
    if len(set(point_ids)) != len(point_ids):
        raise ValueError("duplicate selected point IDs")
    shard_count = getattr(args, "shard_count", 1)
    shard_index = getattr(args, "shard_index", 0)
    if not 0 <= shard_index < shard_count:
        raise ValueError("invalid shard index/count")
    if shard_count > 1 and args.output.exists() and any(args.output.iterdir()):
        raise ValueError("shard output directory must be empty")
    dataset = read_dataset(args.tables)
    check_pinned_dataset(dataset, manifest)
    metadata = {
        "manifest": manifest,
        "identity": identity,
        "selection": selection,
        "point_ids": point_ids,
        "branch": args.branch,
        "commit": args.commit,
        "run_id": args.run_id,
        "preview": preview,
        "configuration_mode": getattr(args, "configuration_mode", "verified"),
        "point_timeout": args.point_timeout,
        "dataset": dataset,
        "dataset_sha256": digest(args.manifest),
        "measurement_sha256": digest(args.tables),
        "driver_sha256": driver_digest(),
    }
    points = points[shard_index::shard_count]
    started = datetime.now(UTC).isoformat()
    args.evidence.mkdir(parents=True, exist_ok=True)
    if getattr(args, "fetch_runtime_evidence", False):
        acquired = prepare_runtime_evidence(points, args.source_cache)
        (args.evidence / "runtime-fetch.json").write_bytes(encoded(acquired))
        print("Runtime evidence: " + json.dumps(acquired["counts"]), flush=True)
    points = resolve_points(
        points,
        args.source_cache,
        args.workers,
        allow_estimated_defaults=getattr(args, "configuration_mode", "verified") == "estimated",
    )
    (args.evidence / "resolved-points.json").write_bytes(encoded(points))
    print(
        f"Resolved {sum(not p.get('resolution_error') for p in points)}/{len(points)} source deployments",
        flush=True,
    )
    results = []
    # Completion order preserves progress even when an earlier point stalls.
    with (args.evidence / "results.jsonl").open("wb") as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_child, point, args.point_timeout) for point in points]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            stream.write(encoded(result))
            stream.flush()
            if len(results) % 50 == 0:
                print(f"Recorded {len(results)}/{len(points)} point outcomes", flush=True)
    results.sort(key=lambda result: result["id"])
    (args.evidence / "results.json").write_bytes(encoded(results))
    validate_outcomes(points, results)
    if wheel_identity(args.wheel) != identity:
        raise ValueError("runtime changed during campaign")
    cohort_sha = sha(
        [
            {"id": point["id"], "source_row": point["source_row"], "deployment": point.get("deployment")}
            for point in points
        ]
    )
    if shard_count > 1:
        args.output.mkdir(parents=True, exist_ok=True)
        bundle = {
            "schema_version": 1,
            "metadata": metadata,
            "shard_index": shard_index,
            "shard_count": shard_count,
            "run_attempt": args.run_attempt,
            "cohort_sha256": cohort_sha,
            "started_at": started,
            "results": results,
        }
        (args.output / f"shard-{shard_index}.json").write_bytes(encoded(bundle))
    else:
        publish_campaign(metadata, results, cohort_sha, started, args.output, args.run_attempt)


def driver_digest() -> str:
    return sha(
        {
            os.path.relpath(path, Path(__file__).parent): digest(path)
            for path in [
                Path(__file__),
                Path(__file__).resolve().parents[1] / "release/package_identity.py",
                Path(__file__).with_name("hf_measurements.py"),
                *sorted(Path(__file__).with_name("source").rglob("*.py")),
                *sorted(Path(__file__).with_name("source").rglob("*.json")),
            ]
        }
    )


def merge_shards(args) -> None:
    """Reuse complete siblings from earlier attempts of this same workflow run."""
    if args.shard_count < 1:
        raise ValueError("shard count must be positive")
    paths = sorted(args.shards.glob("*.json"))
    if {path.name for path in paths} != {f"shard-{i}.json" for i in range(args.shard_count)}:
        raise ValueError("missing or unexpected shard files")
    bundles = [json.loads((args.shards / f"shard-{i}.json").read_text()) for i in range(args.shard_count)]
    metadata = bundles[0]["metadata"]
    expected = {
        "branch": args.branch,
        "commit": args.commit,
        "run_id": args.run_id,
        "preview": args.preview,
        "configuration_mode": args.configuration_mode,
        "dataset_sha256": digest(args.manifest),
        "driver_sha256": driver_digest(),
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("shard provenance does not match this campaign")
    if metadata["identity"]["wheel_sha256"] != args.wheel_sha256:
        raise ValueError("shard wheel does not match this campaign")
    if metadata["manifest"] != json.loads(args.manifest.read_text()):
        raise ValueError("shard dataset manifest mismatch")
    ids = metadata["point_ids"]
    if ids != sorted(set(ids)):
        raise ValueError("selected point IDs must be unique and sorted")
    results = []
    for index, bundle in enumerate(bundles):
        if (
            bundle["schema_version"] != 1
            or bundle["metadata"] != metadata
            or bundle["shard_count"] != args.shard_count
            or bundle["shard_index"] != index
            or not 1 <= int(bundle["run_attempt"]) <= int(args.run_attempt)
            or not re.fullmatch(r"[0-9a-f]{64}", bundle["cohort_sha256"])
        ):
            raise ValueError("inconsistent shard provenance")
        validate_outcomes([{"id": id_} for id_ in ids[index :: args.shard_count]], bundle["results"])
        results.extend(bundle["results"])
    results.sort(key=lambda result: result["id"])
    publish_campaign(
        metadata,
        results,
        sha([bundle["cohort_sha256"] for bundle in bundles]),
        min(bundle["started_at"] for bundle in bundles),
        args.output,
        args.run_attempt,
    )


def publish_campaign(metadata, results, cohort_sha, started, output, run_attempt) -> None:
    manifest, identity, selection = (metadata[key] for key in ("manifest", "identity", "selection"))
    preview = metadata["preview"]
    points = [{"id": id_} for id_ in metadata["point_ids"]]
    rows = qualify_results(points, results)
    source = {"branch": metadata["branch"], "commit_sha": metadata["commit"], "clean": True}
    counts = Counter(row["aisimulate_status"] for row in rows)
    run = {
        "status": "complete",
        "selected": len(rows),
        **{status: counts[status] for status in ("success", "failed", "unsupported")},
        "started_at": started,
        "completed_at": datetime.now(UTC).isoformat(),
        "method": "randomized_synthetic_engine_replay",
        "runtime": {**identity, "source_checkout": source},
    }
    baseline = {
        "status": "complete",
        "runtime": {
            **identity,
            # The summary builder takes these explicit nulls as "no legacy estimate was run".
            "baseline_api": None,
            "config_adapter": None,
            "cli_entry_point": None,
            "source_checkout": {**source, "repository": REPOSITORY},
        },
    }
    common = {
        "release_tag": manifest["release_tag"],
        "aic_commit_sha": metadata["commit"],
        "aisimulate_run": run,
        "aic_run": baseline,
    }
    predictions = {**common, "rows": rows, "generated_at": started}
    summary = build_summary(
        predictions,
        {**common, "point_count": len(rows), "sha256": sha(results)},
        {
            **common,
            "final_unique_groups": len(rows),
            "dump_max_date": selection["measurement_date_through"],
        },
        predictions_sha256=sha(predictions),
        source_url=measurement_source_url(manifest["release_tag"]),
        branch=metadata["branch"],
        preview=preview,
        exclude_multinode=False,
    )
    campaign_info = {
        "metric_contract": "serving-metrics-v1",
        "schema_version": 1,
        "branch": metadata["branch"],
        "commit_sha": metadata["commit"],
        "wheel_sha256": identity["wheel_sha256"],
        "dataset_sha256": metadata["dataset_sha256"],
        "measurement_sha256": metadata["measurement_sha256"],
        "cohort_sha256": cohort_sha,
        "driver_sha256": metadata["driver_sha256"],
        "run_id": metadata["run_id"],
        "run_attempt": run_attempt,
        "selection_policy": manifest["selection_policy"],
        "measurement_filter_counts": selection["excluded"],
        "selected": len(points),
        "published": summary["totals"]["rows"],
        "outcomes": dict(sorted(Counter(result["outcome"] for result in results).items())),
        "exclusion_reasons": dict(
            sorted(Counter(result["reason"] for result in results if "reason" in result).items())
        ),
        "backend_versions": sorted({result["backend_version"] for result in results if "backend_version" in result}),
        "release_tag": manifest["release_tag"],
        "started_at": started,
        "completed_at": run["completed_at"],
        "status": "complete",
        "advisory": True,
    }
    if metadata.get("dataset") is not None:
        # Exact input identity: repository, commit and snapshot; reruns reuse these.
        campaign_info["dataset"] = metadata["dataset"]
    campaign_info["configuration"] = {
        "profile": "coverage-experiment/1" if metadata["configuration_mode"] == "estimated" else "verified",
        "counts": dict(Counter(row["configuration_quality"] for row in rows)),
    }
    summary["snapshot"]["campaign"] = campaign_info
    if preview:
        campaign_info["preview"] = True
    _accuracy_summary(encoded(summary).decode(), allow_preview=preview)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("public artifact directory must be empty")
    (output / "summary.json").write_bytes(encoded(summary))
    (output / "qualification.json").write_bytes(
        encoded({**campaign_info, "summary_sha256": digest(output / "summary.json")})
    )
    print(json.dumps({"selected": len(points), "published": len(rows), "replay": dict(counts)}))


def main():
    if sys.argv[1:] == ["point"]:
        point = json.load(sys.stdin)
        # Native Rust logging bypasses redirect_stdout; redirect the descriptors
        # too so raw per-point metrics cannot leak into Actions logs.
        saved = os.dup(1)
        with tempfile.TemporaryFile(mode="w+") as logs:
            os.dup2(logs.fileno(), 1)
            os.dup2(logs.fileno(), 2)
            with redirect_stdout(logs), redirect_stderr(logs):
                if systems_root := os.environ.get("AISIM_E2E_SYSTEMS_ROOT"):
                    importlib.import_module("aisim_core.sdk.perf_database").set_systems_paths([systems_root])
                result = predict_resolved_point(point)
            sys.stdout.flush()
            os.dup2(saved, 1)
        os.close(saved)
        sys.stdout.buffer.write(encoded(result))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["merge"]:
        for name in ("shards", "manifest", "output"):
            parser.add_argument("--" + name, type=Path, required=True)
        for name in ("branch", "commit", "run-id", "run-attempt", "wheel-sha256"):
            parser.add_argument("--" + name, required=True)
        parser.add_argument("--shard-count", type=int, required=True)
        parser.add_argument("--configuration-mode", choices=("verified", "estimated"), default="verified")
        parser.add_argument("--preview", action="store_true")
        merge_shards(parser.parse_args(sys.argv[2:]))
        return
    for name in ("tables", "manifest", "wheel", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("branch", "commit", "run-id", "run-attempt"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--configuration-mode", choices=("verified", "estimated"), default="verified")
    parser.add_argument("--fetch-runtime-evidence", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--point-timeout", type=int, default=180)
    parser.add_argument("--source-cache", type=Path, default=Path(".cache/e2e-accuracy/source"))
    parser.add_argument("--evidence", type=Path, default=Path(".cache/e2e-accuracy/evidence"))
    parser.add_argument(
        "--preview", action="store_true", help="Produce a branch preview excluded from public publication"
    )
    campaign(parser.parse_args())


if __name__ == "__main__":
    main()
