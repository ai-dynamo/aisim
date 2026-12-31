# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Re-predict published E2E accuracy rows with this checkout.

Inputs are public: the Pages summary.json (measured TTFT/TPOT, topology,
concurrency, workload, InferenceX run ID) and the InferenceX recipe at that
run's commit. Resolution and replay are the campaign's own
(scripts/e2e_accuracy/source), with estimated defaults as in CI.
Single-node aggregated rows only: disaggregated rows need fields the summary
does not carry.

  python rescore.py --summary summary.json --model MiniMaxAI/MiniMax-M3-MXFP8 --gpu b200 --out rows.jsonl
  python rescore.py --score rows.jsonl
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
PREFIX = {
    "MiniMaxAI/MiniMax-M3-MXFP8": "minimaxm3"
}  # Hugging Face ID -> InferenceX model prefix


def run_meta(run_id, cache):
    path = cache / f"run_{run_id}.json"
    if not path.exists():
        path.write_bytes(
            subprocess.check_output(
                ["gh", "api", f"repos/SemiAnalysisAI/InferenceX/actions/runs/{run_id}"]
            )
        )
    return json.loads(path.read_text())


def flatten(summary):
    for model in summary["models"]:
        for workload in model["workloads"]:
            isl, osl = map(int, workload["identity"].split(":"))
            for gpu in workload["gpus"]:
                for topology in gpu["topologies"]:
                    for point in topology["points"]:
                        yield dict(
                            model=model["model"],
                            isl=isl,
                            osl=osl,
                            gpu=gpu["gpu"],
                            topology=topology,
                            precision=gpu["precisions"][0],
                            point=point,
                        )


def silicon_row(row, cache):
    from scripts.e2e_accuracy.source.schema import SiliconRow

    par, point = row["topology"]["parallelism"], row["point"]
    dp = par["attention_dp_size"] > 1
    tp = par["attention_dp_size"] if dp else par["tp_size"]
    gpus = par["tp_size"] * par["attention_dp_size"] * par["pp_size"]
    meta = run_meta(point["infx_run_id"], cache)
    shape = dict(
        prefill_tp=tp,
        prefill_ep=par["moe_ep_size"],
        prefill_dp_attention=dp,
        prefill_num_workers=0,
        decode_tp=tp,
        decode_ep=par["moe_ep_size"],
        decode_dp_attention=dp,
        decode_num_workers=0,
        num_prefill_gpu=0,
        num_decode_gpu=gpus,
    )
    common = dict(
        hardware=row["gpu"],
        framework=row["topology"]["framework"],
        precision=row["precision"],
        spec_method="none",
        disagg=False,
        is_multinode=row["topology"]["is_multinode"],
        **shape,
    )
    config = dict(model=PREFIX[row["model"]], offload_mode="off", **common)
    key = json.dumps(
        [row["topology"]["id"], row["isl"], row["osl"], point["concurrency"]]
    )
    return SiliconRow(
        config_id="pub:"
        + hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12],
        bench_id="pub:" + hashlib.sha1(key.encode()).hexdigest()[:12],
        isl=row["isl"],
        osl=row["osl"],
        conc=point["concurrency"],
        silicon_model=config["model"],
        image=None,
        workflow_run_id=str(point["infx_run_id"]),
        github_run_id=str(point["infx_run_id"]),
        date=meta["created_at"][:10],
        run_started_at=meta.get("run_started_at"),
        run_attempt=meta.get("run_attempt"),
        head_sha=meta["head_sha"],
        head_branch=meta.get("head_branch"),
        workflow_url=meta.get("html_url"),
        metrics={
            "mean_ttft": point["measured"]["ttft_ms"] / 1000,
            "mean_tpot": point["measured"]["tpot_ms"] / 1000,
        },
        infx_config=config,
        **common,
    )


def predict(job):
    """One replay per fresh process, as in the campaign workers."""
    deployment, systems_root, database_mode = job
    if database_mode:
        import scripts.e2e_accuracy.source.replay as replay_source

        projected = replay_source.engine_args
        replay_source.engine_args = lambda *a: {
            **projected(*a),
            "aic_database_mode": database_mode,
        }
    if systems_root:
        from aisim_core.sdk import perf_database

        perf_database.set_systems_paths([systems_root])
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper import replay
    from aisim_core.sdk.perf_database import get_latest_database_version
    from scripts.e2e_accuracy.source.replay import replay_spec

    started = time.time()
    try:
        version = get_latest_database_version(
            system=deployment["system"], backend=deployment["backend"]
        )
        spec = replay_spec(
            deployment, version, replay.BackendDeploymentSpec, replay.ReplaySpec
        )
        runner = EngineReplayRunnerFactory().create(0)
        try:
            metrics = runner.run(spec).metrics
        finally:
            runner.close()
        if metrics.get("completed_requests") != deployment["workload"]["request_count"]:
            raise ValueError("replay did not complete the source workload")
        return dict(
            status="success",
            ttft_ms=metrics["mean_ttft_ms"],
            tpot_ms=metrics["mean_tpot_ms"],
            database_version=version,
            seconds=round(time.time() - started, 1),
        )
    except Exception as error:
        return dict(
            status="failed", error=f"{type(error).__name__}: {str(error)[:600]}"
        )


def rescore(args):
    from scripts.e2e_accuracy.source.deployment import inspect_deployment
    from scripts.e2e_accuracy.source.recipes.inferencex_recipe import GitHubRecipeSource

    args.cache.mkdir(parents=True, exist_ok=True)
    source = GitHubRecipeSource(cache_dir=args.cache / "source", archived_runtime=True)
    records, jobs, skipped = [], [], 0
    for row in flatten(json.loads(args.summary.read_text())):
        if row["model"] != args.model or (args.gpu and row["gpu"] not in args.gpu):
            continue
        if row["topology"]["framework"] not in (args.framework or ["vllm"]):
            continue
        if row["topology"]["is_multinode"]:
            skipped += 1
            continue
        point = row["point"]
        record = dict(
            gpu=row["gpu"],
            framework=row["topology"]["framework"],
            parallelism=row["topology"]["parallelism"],
            isl=row["isl"],
            osl=row["osl"],
            concurrency=point["concurrency"],
            infx_run_id=point["infx_run_id"],
            measured={k: point["measured"][k] for k in ("ttft_ms", "tpot_ms")},
            published=dict(
                status=point["status"],
                **{k: (point["aisim"] or {}).get(k) for k in ("ttft_ms", "tpot_ms")},
            ),
        )
        try:
            deployment, _, issues = inspect_deployment(
                silicon_row(row, args.cache), source, allow_estimated_defaults=True
            )
            if issues:
                record["local"] = dict(
                    status="unsupported", error=json.dumps(issues)[:600]
                )
            else:
                record["configuration_quality"] = deployment.get(
                    "configuration_quality"
                )
                record["estimated_defaults"] = deployment.get("estimated_defaults", [])
                jobs.append((len(records), deployment))
        except Exception as error:
            record["local"] = dict(
                status="unresolved", error=f"{type(error).__name__}: {str(error)[:600]}"
            )
        records.append(record)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(
            predict, [(d, args.systems_root, args.database_mode) for _, d in jobs]
        )
        for (index, _), result in zip(jobs, results, strict=True):
            records[index]["local"] = result
    args.out.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(
        Counter(r["local"]["status"] for r in records),
        f"multinode rows skipped: {skipped}",
    )


def score(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines()]
    qualities = Counter(r.get("configuration_quality") or "unknown" for r in records)
    print(
        path,
        dict(Counter(r["local"]["status"] for r in records)),
        f"configuration_quality={dict(qualities)}",
    )
    for name in ("published", "local"):
        rows = [
            r
            for r in records
            if r[name].get("status") == "success" and r[name].get("ttft_ms")
        ]
        if not rows:
            print(f"  {name}: no successful rows")
            continue
        by_quality = {}
        for r in rows:
            q = r.get("configuration_quality") or "unknown"
            by_quality.setdefault(q, []).append(r)
        groups = [(f"quality={q}", by_quality[q]) for q in sorted(by_quality)]
        if len(by_quality) > 1:
            groups.append(("combined (all qualities)", rows))
        for label, group in groups:
            out = [f"  {name} [{label}]: n={len(group)}"]
            for metric in ("ttft_ms", "tpot_ms"):
                ratios = [r[name][metric] / r["measured"][metric] for r in group]
                mape = statistics.mean(abs(x - 1) for x in ratios) * 100
                out.append(
                    f"{metric[:4].upper()} MAPE {mape:.1f}% median pred/meas {statistics.median(ratios):.3f}"
                )
            print(", ".join(out))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--score", nargs="+", help="score existing output files and exit"
    )
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--gpu", action="append")
    parser.add_argument("--framework", action="append", help="default: vllm")
    parser.add_argument(
        "--systems-root",
        help="performance-database root, for an overlay with added rows",
    )
    parser.add_argument(
        "--database-mode", help="override the campaign's SILICON mode, e.g. HYBRID"
    )
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2)
    )
    parser.add_argument("--cache", type=Path, default=Path(".rescore-cache"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.score:
        for path in args.score:
            score(path)
    else:
        rescore(args)


if __name__ == "__main__":
    main()
