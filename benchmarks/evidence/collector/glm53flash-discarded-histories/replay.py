# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay the discarded GLM prefill controls and, when available, the archived rank inputs."""

import argparse
import base64
import hashlib
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
from copy import deepcopy
from dataclasses import fields
from importlib.metadata import distribution
from importlib.util import cache_from_source
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def oracle(scene, variances):
    """Enumerate labelled four-request schedules, independently of the importer."""
    prompts = scene["prompts"]
    seeds = scene["seeds"]
    steps = scene["dispatch_chunks"]
    if len(prompts) == 32:
        # Only the first 16 requests reach offsets 16 and 32. The same 16 must leave each.
        assert prompts == list(range(100, 225, 4)) and seeds == [0] * 32
        assert steps == [
            [[0, 16]] * 16,
            [[0, 96]] * 16,
            [[16, 16]] * 16,
            [[32, 64]] * 16,
            [[96, p - 96] for p in prompts],
        ]
        outside = prompts[:8] + prompts[-8:]
        witness = [outside, prompts[8:-8], outside, outside, prompts]
        if all(
            math.isclose(v, statistics.pvariance(group), rel_tol=1e-9)
            for v, group in zip(variances, witness, strict=True)
        ):
            return True
        assert not math.isclose(variances[0], variances[2], rel_tol=2e-9)
        return False
    assert len(prompts) == 4
    states = {(-1,) * len(prompts)}
    for chunks, variance in zip(steps, variances, strict=True):
        following = set()
        for slots in itertools.permutations(range(len(prompts)), len(chunks)):
            if not math.isclose(statistics.pvariance(prompts[i] for i in slots), variance, rel_tol=1e-9):
                continue
            for state in states:
                updated = list(state)
                for i, (start, width) in zip(slots, chunks, strict=True):
                    if not (state[i] == start or (state[i] < 0 and start <= seeds[i])) or start + width > prompts[i]:
                        break
                    updated[i] = start + width
                else:
                    following.add(tuple(updated))
        states = following
    return tuple(prompts) in states


def review_oracle(scene, variances):
    """Enumerate labelled schedules for the cold captures, pruning chunks that cannot reach a prompt's end."""
    prompts = scene["prompts"]
    assert scene["seeds"] == [0] * len(prompts)
    future = {}
    candidates = []
    for chunks in reversed(scene["dispatch_chunks"]):
        ends = [start + width for start, width in chunks]
        reachable = [future.get(end, set()) | {end} for end in ends]
        candidates.append([[i for i, p in enumerate(prompts) if p in lengths] for lengths in reachable])
        for (start, _), lengths in zip(chunks, reachable, strict=True):
            future.setdefault(start, set()).update(lengths)

    positions = {(0,) * len(prompts)}
    for chunks, slots, variance in zip(scene["dispatch_chunks"], reversed(candidates), variances, strict=True):
        assignments = [
            ids
            for ids in itertools.product(*slots)
            if len(set(ids)) == len(ids)
            and math.isclose(statistics.pvariance(prompts[i] for i in ids), variance, rel_tol=1e-9)
        ]
        following = set()
        for state in positions:
            for ids in assignments:
                if all(state[i] == start for i, (start, _) in zip(ids, chunks, strict=True)):
                    updated = list(state)
                    for i, (start, width) in zip(ids, chunks, strict=True):
                        updated[i] = start + width
                    following.add(tuple(updated))
        positions = following
    return tuple(prompts) in positions


def review_inputs():
    controls = json.loads(Path(__file__).with_name("review-histories.json").read_bytes())
    if outcomes_digest({key: controls[key] for key in ("scenarios", "cases")}) != controls["measured_inputs_sha256"]:
        raise ValueError("review histories differ from the measured inputs")
    return controls


def outcomes_digest(rows):
    return digest(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())


def original_inputs_digest(manifest):
    cases = [{k: v for k, v in case.items() if k not in ("base", "source", "wheel")} for case in manifest["cases"]]
    return outcomes_digest({"scenarios": manifest["scenarios"], "cases": cases})


def historical_outcomes(controls, role):
    before = controls["history"][role]
    rows = {name: controls["outcomes"][key] for name, key in before["review_cases"].items()}
    if outcomes_digest(rows) != before["review_cases_sha256"]:
        raise ValueError(f"{role} historical review outcomes differ from their recorded digest")
    return rows


def current_outcome(controls, case_id, historical):
    change = controls["continuation_diagnostic"]
    if case_id in change["cases"]:
        if historical != controls["outcomes"][change["previous"]]:
            raise ValueError(f"{case_id} lacks the recorded historical continuation rejection")
        return controls["outcomes"][change["current"]]
    return historical


def golden_diff(manifest, controls, runs, reference):
    """Compare every original result to the measured reference and show the later review traces separately."""
    history = controls["history"]
    original_digest = original_inputs_digest(manifest)
    if original_digest != controls["original_inputs_sha256"]:
        raise ValueError("original inputs differ from the historical reference")
    for role, run in runs.items():
        if run.get("original_inputs_sha256") != original_digest:
            raise ValueError(f"{role} report does not measure the original inputs")
        if run.get("review_inputs_sha256") != controls["measured_inputs_sha256"]:
            raise ValueError(f"{role} report does not measure these review histories")
    original = {name: controls["outcomes"][key] for name, key in controls["reference_cases"].items()}
    if outcomes_digest(original) != history["reference"]["cases_sha256"]:
        raise ValueError("historical reference cases differ from their recorded digest")
    if outcomes_digest(runs["base"]["cases"]) != history["base"]["cases_sha256"]:
        raise ValueError("original cases differ from the measured base")
    current = runs["source"]["cases"]
    if current.keys() != original.keys() or current != runs["wheel"]["cases"]:
        raise ValueError("original source and wheel cases differ or a historical case is missing")

    changes = []
    for name, before in sorted(original.items()):
        expected = current_outcome(controls, name, before)
        if expected != before and expected != current[name]:
            raise ValueError(f"original case {name} differs from its recorded continuation rejection")
        if before != current[name]:
            explanation = (
                controls["continuation_diagnostic"]["explanation"]
                if before != expected
                else controls.get("original_case_explanations", {}).get(name)
            )
            if not explanation:
                raise ValueError(f"changed original case {name} needs an explanation")
            changes.append(
                {
                    "id": name,
                    "reference": reference(before),
                    "source": reference(current[name]),
                    "explanation": explanation,
                }
            )

    historical = {role: historical_outcomes(controls, role) for role in ("reference", "public", "base", "corrected")}
    ids = {case["id"] for case in controls["cases"]}
    if len(ids) != len(controls["cases"]) or any(run.get("review_cases", {}).keys() != ids for run in runs.values()):
        raise ValueError("a review history is missing, repeated or unexpected")
    if runs["base"]["review_cases"] != historical["base"]:
        raise ValueError("review history results differ from the historical base")
    if runs["source"]["review_cases"] != runs["wheel"]["review_cases"]:
        raise ValueError("review history source and installed wheel results differ")

    cases = []
    for case in controls["cases"]:
        name = case["id"]
        observed = runs["source"]["review_cases"][name]
        before = historical["corrected"][name]
        expected = current_outcome(controls, name, before)
        check_case_outcome("source", case, observed, expected)
        if case["expected"] == "accept" and observed != historical["base"][name]:
            raise ValueError(f"review case {name} changed its retained timing row")
        if observed != expected:
            raise ValueError(f"review case {name} differs from the measured corrected result")
        cases.append(
            {
                "id": name,
                "expected": case["expected"],
                "explanation": case["explanation"],
                **{role: reference(historical[role][name]) for role in ("reference", "public")},
                **(
                    {
                        "corrected": reference(before),
                        "diagnostic_change": controls["continuation_diagnostic"]["explanation"],
                    }
                    if before != expected
                    else {}
                ),
                **{role: reference(run["review_cases"][name]) for role, run in runs.items()},
            }
        )
    return {
        "reference_commit": history["reference"]["commit"],
        "public_commit": history["public"]["commit"],
        "original_cases": len(original),
        "original_inputs_sha256": original_digest,
        "changed_cases": changes,
        "review_cases": cases,
    }


def record_cases(inputs, fixtures, database, label, oracle, recorded):
    rows = {}
    for scene_id, scene in inputs["scenarios"].items():
        with TemporaryDirectory() as temp:
            root = Path(temp)
            template = prefill_record(root, fixtures, scene)
            for index, case in enumerate(c for c in inputs["cases"] if c["scenario"] == scene_id):
                if oracle(scene, case["prefill_length_variances"]) != (case["expected"] == "accept"):
                    raise ValueError(f"independent request assignment disagrees for {case['id']}")
                result = publish(root, fixtures, database, template, case, root / f"output-{index}")
                if label not in ("reference", "public", "corrected"):
                    check_case_outcome(label, case, result, recorded[case["id"]])
                rows[case["id"]] = result
    return rows


def prefill_record(root, fixtures, scene):
    """Use the producer-shaped public fixture and add one discarded attempt."""
    prompts, seeds = scene["prompts"], scene["seeds"]
    rows = [[p - s, s] for p, s in zip(prompts, seeds, strict=True)]
    cell = fixtures.glm_cell("prefill")
    point = {
        **(fixtures.PREFILL_CACHED if any(seeds) else fixtures.PREFILL_COLD),
        "batch_size": len(prompts),
        "rows": rows,
        "total_prefill_tokens": sum(p[0] for p in rows),
        "total_kv_read_tokens": sum(seeds),
    }
    payload = fixtures.glm_native_payload("prefill", points=[point])
    fixtures._glm_producer_shape(root)("prefill", payload)
    artifact = fixtures.write_glm_rank(fixtures._pod(root, cell), payload)
    sidecar = artifact.with_suffix(".repetitions.jsonl")
    record = json.loads(sidecar.read_bytes())
    dropped = deepcopy(record["repetitions"][0])
    del dropped["repetition"], dropped["role"]
    record["rejected_repetitions"] = [dropped]
    clock = 1795000000000000000
    bi = record["benchmark_id"]
    seeded = [i for i, prefix in enumerate(seeds) if prefix]
    record["seed"] = {
        "lengths": seeds,
        "specs": [[[131 * i + 17 * bi, seeds[i]]] for i in seeded],
        "request_ids": [f"run-seed-{j}" for j in range(len(seeded))],
        "started_unix_ns": clock,
    }
    if seeded:
        record["seed"].update(completed_unix_ns=clock + 100000, prefill_chunks=[[[0, seeds[i]] for i in seeded]])
    for attempt, stage in enumerate([dropped, *record["repetitions"]]):
        start = clock + 1000000 * (1 + attempt)
        stage.update(attempt=attempt, started_unix_ns=start, ended_unix_ns=start + 300000)
        for i, (fresh, prefix) in enumerate(rows):
            token = 131 * i + 17 * bi
            stage["prompt_specs"][i] = (
                [[token, prefix], [token + prefix + 1 + 7 * (attempt + 1), fresh]]
                if prefix
                else [[token + 53 * attempt, fresh]]
            )
            stage["salts"][i] = f"run-p{bi}-s{i}" + ("" if prefix else f"-r{attempt}")
        stage["request_ids"] = [
            f"run-r{attempt}-{len(seeded) + attempt * len(prompts) + i}" for i in range(len(prompts))
        ]
    (template,) = dropped["fpms"]
    chunks_by_step = scene["dispatch_chunks"]
    dropped.update(
        prefill_chunks=chunks_by_step,
        fpms=[],
        dispatches=[],
        scheduled_token_counts=[],
        rejection_reason=f"recorded {len(chunks_by_step)} native FPMs, expected 1",
    )
    for step, chunks in enumerate(chunks_by_step):
        event = deepcopy(template)
        count = sum(width for _, width in chunks)
        event["scheduled_requests"].update(
            num_prefill_requests=len(chunks),
            sum_prefill_tokens=count,
            sum_prefill_kv_tokens=sum(start for start, _ in chunks),
        )
        dispatch = {"runtime_mode": "FULL", "num_unpadded_tokens": count, "num_padded_tokens": count, "num_paddings": 0}
        sample = event["benchmark_sample"]
        sample.update(sample_index=step, forward_index=step, cudagraph={"status": "observed", **dispatch})
        sample["timing"].update(start_monotonic=float(step), end_monotonic=step + event["wall_time"])
        dropped["fpms"].append(event)
        dropped["dispatches"].append(dispatch)
        dropped["scheduled_token_counts"].append(count)
    return cell, payload, artifact, record


def publish(root, fixtures, database, template, case, output):
    import pyarrow.parquet as pq

    cell, payload, artifact, record = template
    for event, value in zip(record["rejected_repetitions"][0]["fpms"], case["prefill_length_variances"], strict=True):
        event["scheduled_requests"]["var_prefill_length"] = value
    line = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    fixtures._rewrite_sidecar(payload, artifact.with_suffix(".repetitions.jsonl"), [line])
    payload["results"][0]["repetition_evidence_sha256"] = digest(line)
    artifact.write_text(json.dumps(payload, sort_keys=True))
    plan = fixtures._glm_plan()
    try:
        rows = database.aggregate_cell(plan, cell, root, expected_attempt_id=fixtures.ATTEMPT_ID)
    except ValueError as exc:
        return {"reject": str(exc).partition(f": {root}")[0]}
    assert len(rows) == 1
    parquet, metadata, skipped = database.write_formal_database(plan, rows, systems_root=output)
    commit = database.validate_formal_database_commit(parquet, metadata, plan, required_cells=(cell,))
    assert not skipped and commit["measurement_policy"] == rows[0]["measurement_policy"]
    assert pq.read_table(parquet).to_pylist() == rows
    return {
        "row_sha256": digest(json.dumps(rows, sort_keys=True).encode()),
        "latency_ms": rows[0]["latency_ms"],
        "columns": len(rows[0]),
    }


def archive_gpu_allocation(cell_dir, run_dir):
    cell_allocation = cell_dir / "slurm-cpu-allocation.json"
    job_id = json.loads(cell_allocation.read_bytes()).get("job_id") if cell_allocation.is_file() else None
    gpu_count = allocation_sha = None
    if job_id is not None:
        allocation = run_dir.parent / "logs" / f"{run_dir.name}-smoke-{job_id}" / "allocation.txt"
        if allocation.is_file():
            raw = allocation.read_bytes()
            fields = dict(word.split("=", 1) for word in raw.decode().split() if "=" in word)
            if fields.get("JobId") != job_id:
                raise ValueError("Slurm allocation differs from the archived cell's job ID")
            allocation_sha = digest(raw)
            for resource in fields.get("AllocTRES", "").split(","):
                if resource.startswith("gres/gpu="):
                    gpu_count = int(resource.removeprefix("gres/gpu="))
    return {
        "slurm_job_id": job_id,
        "slurm_allocation_sha256": allocation_sha,
        "gpu_count": gpu_count,
        # The snapshots were taken while the jobs were running. Each job spans two cells.
        "gpu_wall_seconds": None,
        "gpu_seconds": None,
    }


def archive_provenance(path, plan, producer):
    from collector.fpm_forward.planner import GlmProducerDigests

    cell_dir = path.parents[2]
    staged = GlmProducerDigests.from_runtime(cell_dir / "slurm-runtime")
    if any(producer[key] != value for key, value in staged._asdict().items()):
        raise ValueError(f"staged GLM producer differs from the archived rank: {path}")
    receipt_bytes = (path.parent / "collector-provenance.json").read_bytes()
    receipt = json.loads(receipt_bytes)
    context_bytes = (cell_dir / "runtime-probe-context.json").read_bytes()
    context = json.loads(context_bytes)
    manifest_bytes = (path.parents[4] / "run-manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    assert receipt["plan_sha256"] == manifest["plan_sha256"] == plan["sha256"]
    assert context["bundle_sha256"] == plan["runtime_observation"]["bundle_sha256"]
    assert receipt["cell_id"] == context["cell_id"] == cell_dir.name
    assert receipt["attempt_id"] == context["collector_attempt_id"]
    (attempt,) = (a for a in manifest["attempts"] if a["attempt_id"] == receipt["attempt_id"])
    assert attempt["cell_id"] == cell_dir.name and attempt["workload_kind"] == context["phase"]

    workers = {}
    effective = set()
    gpu_types = set()
    for observation in sorted(path.parent.glob("runtime-observation-worker-*.json")):
        raw = observation.read_bytes()
        worker = json.loads(raw)
        assert all(worker[k] == context[k] for k in ("attempt_id", "bundle_sha256", "phase", "configuration", "launch"))
        assert (
            worker["instrumentation_binding"]["loader_sha256"] == context["instrumentation_binding"]["loader_sha256"]
        ), "worker instrumentation loader differs from the archived probe context"
        rank = tuple(worker[k] for k in ("dp_rank", "tp_rank", "pp_rank"))
        assert rank not in workers
        workers[rank] = digest(raw)
        gpu_types.add(worker.get("hardware", {}).get("device_name"))
        effective.add(
            (
                worker["identity"]["model_revision"],
                worker["runtime"]["source_revision"],
                tuple(worker["attention_backend"]),
            )
        )
    assert set(workers) == {
        tuple(r[k] for k in ("dp_rank", "tp_rank", "pp_rank")) for r in context["expected_ranks"]["workers"]
    }
    ((model_revision, vllm_revision, attention_backends),) = effective

    commands = (path.parents[7] / "commands.json").read_bytes()
    argv = json.loads(commands)["fpm_run_local"]
    options = plan["options"]
    image = Path(options["slurm_container_image"]).name
    assert "--execute" in argv and argv[1:3] == ["onboard", "collect-fpm"]
    assert Path(argv[0]).name in {"aisim", "aisimulate"} and Path(argv[argv.index("--image") + 1]).name == image
    for flag, key in (
        ("--executor", "executor"),
        ("--cpu-bind", "slurm_cpu_bind"),
        ("--cpus-per-task", "slurm_cpus_per_task"),
    ):
        assert argv[argv.index(flag) + 1] == str(options[key])
    assert context["launch"]["precision"]["attention_backend"] == options["attention_backend"]
    return receipt["attempt_id"], {
        "collection_revision": plan["aic_revision"],
        "producer": {
            key: producer[key]
            for key in (
                "runtime_scheduler_revision",
                "instrumentation_revision",
                "real_seed_port_source",
                "queued_metrics_port_source",
                "runtime_source_manifest_sha256",
                "overlay_sha256",
            )
        },
        "plan_sha256": plan["sha256"],
        "collector_provenance_sha256": digest(receipt_bytes),
        "runtime_probe_context_sha256": digest(context_bytes),
        "dynamo_version": receipt["runtime"]["dynamo_version"],
        "run_manifest_sha256": digest(manifest_bytes),
        "commands_sha256": digest(commands),
        "launch": {
            "command": " ".join([Path(argv[0]).name, *argv[1:3]]),
            "executor": options["executor"],
            "container_image": image,
            "cpus_per_task": options["slurm_cpus_per_task"],
            "cpu_bind": options["slurm_cpu_bind"],
            "attention_backend": options["attention_backend"],
        },
        "model_revision": model_revision,
        "vllm_revision": vllm_revision,
        "observed_attention_backends": list(attention_backends),
        "worker_sha256": {f"dp{dp}-tp{tp}-pp{pp}": sha for (dp, tp, pp), sha in sorted(workers.items())},
        "cell_wall_seconds": attempt["cell_total_s"],
        "gpu_type": gpu_types.pop() if len(gpu_types) == 1 else None,
        **archive_gpu_allocation(cell_dir, path.parents[7].parent),
        "collector_phase_seconds": attempt["collector_phase_seconds"],
        "engine_phase_seconds": {k: v for k, v in attempt["engine_phase_seconds"].items() if k.endswith("_s")},
    }


def replay_archives(archive_root, references, database, native):
    from collector.fpm_forward.runtime_memory import saved_plan_identity

    from aisim_core.sdk.fpm_profile import load_fpm_profile

    archive_root = archive_root.resolve()
    expected = {r["rank_sha256"]: r["sidecar_sha256"] for r in references}
    results = {}
    for path in sorted(archive_root.rglob("benchmark.json")):
        raw = path.read_bytes()
        identity = digest(raw)
        if identity not in expected or identity in results:
            continue
        sidecar = path.with_suffix(".repetitions.jsonl").read_bytes()
        rank = json.loads(raw)
        assert (
            digest(sidecar) == expected[identity] == rank["input_provenance"]["repetition_evidence_manifest"]["sha256"]
        )
        rank_rows = {row["point"]["benchmark_id"]: row for row in rank["results"]}
        boundary = (-1, -math.inf)
        points = []
        for line in sidecar.splitlines():
            record = json.loads(line)
            bench = record["benchmark_id"]
            row = rank_rows[bench]
            assert digest(line) == row["repetition_evidence_sha256"]
            boundary = native._validate_glm_repetitions(
                record,
                row,
                rank["dp"]["rank"],
                rank["producer"],
                path,
                boundary,
                rank["serving_config"]["block_size"],
                balanced_decode=rank["input_provenance"].get("decode_contexts_sha256", "") is None,
                context_limit=rank["kvwarm"]["max_context"],
            )
            (fpm,) = row["fpms"]
            measurement = fpm["benchmark_measurement"]
            estimate = measurement["estimate"]
            assert estimate["method"] == "adjacent_upper_median"
            selected = [measurement["raw_fpms"][i]["wall_time"] for i in estimate["raw_sample_indices"]]
            seconds = statistics.median_high(selected)
            assert seconds == fpm["wall_time"]
            points.append({"benchmark_id": bench, "phase": record["point_type"], "seconds": seconds})
        assert len(points) == len(rank_rows)
        cell_dir = path.parents[2]
        plan_input = json.loads((path.parents[4] / "collection-plan.json").read_bytes())
        saved = saved_plan_identity(plan_input)
        plan = SimpleNamespace(
            **{f.name: getattr(saved, f.name) for f in fields(saved)}, aic_revision=plan_input["aic_revision"]
        )
        cell = next(c for c in plan.cells if c.cell_id == cell_dir.name)
        deployment = None
        if "fpm_profile" in plan_input:
            deployment = load_fpm_profile(plan_input["fpm_profile"]).select(
                model=plan.model_path,
                system=plan.system,
                backend=plan.backend,
                backend_version=plan.capability.aic_database_version,
                tp_size=cell.topology.tp,
                pp_size=cell.topology.pp,
                attention_dp_size=cell.topology.dp,
                moe_tp_size=cell.topology.moe_tp,
                moe_ep_size=cell.topology.moe_ep,
                cp_size=cell.topology.cp,
                worker_type=plan_input["options"].get("worker_type") or "aggregated",
            )
        attempt_id, provenance = archive_provenance(path, plan_input, rank["producer"])
        assert provenance["dynamo_version"] == rank["engine"]["versions"]["dynamo"], (
            "collector Dynamo version differs from the archived rank"
        )
        try:
            rows = database.aggregate_cell(plan, cell, cell_dir, expected_attempt_id=attempt_id, deployment=deployment)
        except ValueError as exc:
            publication = {"reject": str(exc).partition(f": {archive_root}")[0]}
        else:
            publication = {"rows": len(rows)}
        results[identity] = {
            "sidecar_sha256": expected[identity],
            "points": points,
            "aggregate_cell": publication,
            "provenance": provenance,
        }
    assert expected.keys() == results.keys(), f"missing archive digests: {sorted(expected.keys() - results.keys())}"
    return results


def native_source_digest(runtime, checkout):
    identity = getattr(runtime, "_build_source_files_json", None)
    if identity is None:
        raise ValueError("the loaded native extension has no build-time source inventory")
    built = json.loads(identity())
    if checkout is not None:
        # crates/core/build.rs records the workspace and crate manifests and every file under src.
        crate = checkout / "crates/core"
        files = [checkout / "Cargo.toml", checkout / "Cargo.lock", crate / "Cargo.toml", crate / "build.rs"]

        def raise_scan_error(error):
            raise error

        for directory, _, names in os.walk(crate / "src", onerror=raise_scan_error, followlinks=True):
            entries = (Path(directory, name) for name in names)
            files.extend(path for path in entries if path.is_file())
        current = {path.relative_to(checkout).as_posix(): digest(path.read_bytes()) for path in files}
        if current != built:
            raise ValueError("the loaded native extension was built from different sources than the selected checkout")
    return digest(json.dumps(built, sort_keys=True).encode())


def run_provenance(package, database, validator, *, installed, wheel_file):
    from aisim import _runtime

    modules = {"collector/fpm_forward/database.py": database, "collector/fpm_forward/native_artifact.py": validator}
    native_member = "aisim/" + Path(_runtime.__file__).name
    modules[native_member if installed else "src/" + native_member] = _runtime

    if installed:
        records = {str(entry): entry for entry in distribution("aisim").files or ()}
    for member, module in modules.items():
        path = Path(module.__file__).resolve()
        if member.endswith(".py") and getattr(module, "__cached__", None) != cache_from_source(module.__file__):
            raise ValueError(f"loaded {member} predates the replay's private bytecode cache")
        if installed:
            entry = records.get(member)
            if entry is None or entry.hash is None or entry.locate().resolve() != path:
                raise ValueError(f"loaded {member} does not belong to the installed aisim distribution")
            with path.open("rb") as stream:
                recorded = hashlib.file_digest(stream, entry.hash.mode).digest()
            if base64.urlsafe_b64encode(recorded).decode().rstrip("=") != entry.hash.value:
                raise ValueError(f"loaded {member} differs from the installed distribution RECORD")
        elif path != (package / member).resolve():
            raise ValueError(f"loaded {member} does not belong to the selected source checkout")
    report = {
        "mode": "installed" if installed else "source",
        "validator_sha256": digest(Path(validator.__file__).read_bytes()),
        "database_sha256": digest(Path(database.__file__).read_bytes()),
        "native_source_sha256": native_source_digest(_runtime, None if installed else package.parents[1]),
    }
    if wheel_file is not None:
        with wheel_file.open("rb") as stream, ZipFile(stream) as wheel:
            names = set(wheel.namelist())
            packages = {
                name.split("/")[0] for name in records if name.count("/") == 1 and name.endswith("/__init__.py")
            }
            payload = {
                name
                for name, entry in records.items()
                if name.split("/")[0] in packages and "__pycache__" not in entry.parts and entry.hash
            }
            metadata = {
                name
                for name in records
                if name.endswith((".dist-info/METADATA", ".dist-info/WHEEL", ".dist-info/RECORD"))
            }
            if len(metadata) != 3 or not (payload | metadata) <= names:
                raise ValueError("the wheel lacks files recorded for the installed AISim packages or their metadata")
            for member in wheel.infolist():
                if member.is_dir() or member.filename.endswith(".dist-info/RECORD"):
                    continue  # Installers regenerate RECORD, including entries for their generated files.
                entry = records.get(member.filename)
                if entry is None:
                    raise ValueError(f"wheel member is absent from the installed distribution: {member.filename}")
                with wheel.open(member) as archived, entry.locate().open("rb") as active:
                    if (
                        hashlib.file_digest(archived, "sha256").digest()
                        != hashlib.file_digest(active, "sha256").digest()
                    ):
                        raise ValueError(f"wheel member differs from the installed distribution: {member.filename}")
            stream.seek(0)
            report["wheel_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return report


def check_provenance(manifest, label, run, *, assemble=False):
    mode = "installed" if label == "wheel" else "source"
    if run.get("mode") != mode:
        raise ValueError(f"{label} comparison requires {mode} mode")
    revision = "base" if label == "base" else "source"
    for module in ("validator", "database", "native_source"):
        if run.get(f"{module}_sha256") != manifest[f"{revision}_{module}_sha256"]:
            raise ValueError(f"{label} {module} differs from the recorded implementation")
    if assemble and label == "wheel" and run.get("wheel_sha256") != manifest["release_wheel_sha256"]:
        raise ValueError("the recorded release wheel SHA-256 requires a matching --wheel-file in the installed run")


def check_case_outcome(label, case, result, recorded=None):
    expected = {"accept": "row_sha256", "reject": "reject"}[case["expected"]]
    outcome = result.keys() & {"row_sha256", "reject"}
    if label == "base":
        return
    if outcome != {expected}:
        raise ValueError(f"{label} case {case['id']} expected {case['expected']}, observed {result}")
    if expected == "reject":
        if recorded is None:
            controls = review_inputs()
            references = controls["reference_cases"] | controls["history"]["corrected"]["review_cases"]
            recorded = controls["outcomes"].get(references.get(case["id"]))
            if recorded is None:
                raise ValueError(f"{label} case {case['id']} has no recorded rejection")
            recorded = current_outcome(controls, case["id"], recorded)
        if result != recorded:
            raise ValueError(f"{label} case {case['id']} expected recorded rejection {recorded}, observed {result}")


def assemble(manifest, files, output, controls=None):
    """Regenerate recorded outcomes from independent base, source and installed-wheel runs."""
    runs = {
        label: json.loads(path.read_bytes()) for label, path in zip(("base", "source", "wheel"), files, strict=True)
    }
    for label, run in runs.items():
        check_provenance(manifest, label, run, assemble=True)
    outcomes = {}

    def reference(value):
        if "row_sha256" in value:
            key = "row-" + value["row_sha256"][:12]
        elif "rows" in value:
            key = f"rows-{value['rows']}"
        else:
            key = "reject-" + digest(json.dumps(value, sort_keys=True).encode())[:12]
        assert key not in outcomes or outcomes[key] == value
        outcomes[key] = value
        return key

    for run in runs.values():
        assert run["cases"].keys() == {case["id"] for case in manifest["cases"]}
        assert run["archives"].keys() == {ref["rank_sha256"] for ref in manifest["archives"]}
    for case in manifest["cases"]:
        recorded = manifest.get("outcomes", {}).get(case.get("source"))
        for label, run in runs.items():
            result = run["cases"][case["id"]]
            check_case_outcome(label, case, result, recorded)
            case[label] = reference(result)
    for archive in manifest["archives"]:
        rank = archive["rank_sha256"]
        cells = {role: run["archives"][rank]["aggregate_cell"] for role, run in runs.items()}
        for role, cell in cells.items():
            if not (
                isinstance(cell, dict)
                and (
                    (cell.keys() == {"rows"} and type(cell["rows"]) is int and cell["rows"] >= 0)
                    or (cell.keys() == {"reject"} and isinstance(cell["reject"], str))
                )
            ):
                raise ValueError(f"invalid {role} aggregate_cell result for archive {rank}")
            if cell != manifest["outcomes"][archive["aggregate_cell"][role]]:
                raise ValueError(f"{role} aggregate_cell differs from the recorded result for archive {rank}")
        archive["aggregate_cell"] = {role: reference(cell) for role, cell in cells.items()}
        # Every role reads the same sealed rank and sidecar. Their benchmark IDs, phases and
        # upper medians are fixed by those input bytes, including when regenerating the comparison.
        expected = {p["benchmark_id"]: (p["phase"], p["base_seconds"]) for p in archive["points"]}
        if len(expected) != len(archive["points"]) or any(
            type(p["benchmark_id"]) is not int
            or p["phase"] not in ("prefill", "decode")
            or not all(p.get(label + "_seconds") == p["base_seconds"] for label in runs)
            for p in archive["points"]
        ):
            raise ValueError(f"reference benchmark IDs, phases or medians differ for archive {archive['rank_sha256']}")
        points = {i: {"benchmark_id": i, "phase": phase} for i, (phase, _) in expected.items()}
        for label, run in runs.items():
            data = run["archives"][archive["rank_sha256"]]
            assert data["sidecar_sha256"] == archive["sidecar_sha256"]
            assert data["provenance"] == archive["provenance"]
            observed = data["points"]
            actual = {p["benchmark_id"]: (p["phase"], p["seconds"]) for p in observed}
            if len(actual) != len(observed) or actual != expected or any(type(i) is not int for i in actual):
                raise ValueError(
                    f"{label} benchmark IDs, phases or medians differ for archive {archive['rank_sha256']}"
                )
            for i, (_, seconds) in actual.items():
                points[i][label + "_seconds"] = seconds
        archive["points"] = list(points.values())
    if controls is not None:
        manifest["golden_diff"] = golden_diff(manifest, controls, runs, reference)
    manifest["outcomes"] = dict(sorted(outcomes.items()))
    # One line per case or scenario keeps changes easy to inspect.
    content = []
    for key, data in manifest.items():
        if key == "scenarios":
            lines = [json.dumps(name) + ": " + json.dumps(scene, separators=(",", ":")) for name, scene in data.items()]
            value = "{\n    " + ",\n    ".join(lines) + "\n  }"
        elif key == "cases":
            value = "[\n    " + ",\n    ".join(json.dumps(c, separators=(",", ":")) for c in data) + "\n  ]"
        else:
            value = json.dumps(data, indent=2).replace("\n", "\n  ")
        content.append("  " + json.dumps(key) + ": " + value)
    output.write_text("{\n" + ",\n".join(content) + "\n}\n")


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled to verify the recorded outcomes.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkout", type=Path, default=Path.cwd(), help="AISim checkout supplying the public test fixtures"
    )
    parser.add_argument(
        "--installed", action="store_true", help="use the collector installed in this Python environment"
    )
    parser.add_argument("--wheel-file", type=Path, help="verify the supplied wheel against its installed files")
    parser.add_argument("--archives", type=Path, help="optional root of the six original collection bundles")
    parser.add_argument(
        "--compare",
        choices=("base", "source", "wheel", "reference", "public", "corrected"),
        help="compare against a recorded run",
    )
    parser.add_argument("--output", type=Path, help="write the complete observed outputs to a JSON file")
    parser.add_argument(
        "--assemble",
        nargs=3,
        type=Path,
        metavar=("BASE", "SOURCE", "WHEEL"),
        help="assemble three full run outputs into a reference comparison",
    )
    args = parser.parse_args()
    if args.wheel_file and (not args.installed or args.assemble):
        parser.error("--wheel-file requires an installed replay")
    inputs = json.loads(Path(__file__).with_name("comparison.json").read_bytes())
    if args.assemble:
        if not args.output:
            parser.error("--assemble needs --output")
        assemble(inputs, args.assemble, args.output, review_inputs())
        return
    # A timestamp-valid .pyc can contain different code from the .py whose hash we report.
    # Import from source even when the caller has configured a shared bytecode cache.
    with TemporaryDirectory() as cache:
        previous = sys.pycache_prefix
        sys.pycache_prefix = cache
        try:
            record_replay(args, inputs)
        finally:
            sys.pycache_prefix = previous


def record_replay(args, inputs):
    package = args.checkout.resolve() / "python/aisim"
    if not args.installed:
        sys.path[:0] = [str(package / "src"), str(package)]
    # Import the implementation before making the checkout's test helpers visible to an installed wheel.
    from collector.fpm_forward import database, native_artifact

    result = run_provenance(
        package,
        database,
        native_artifact,
        installed=args.installed,
        wheel_file=args.wheel_file,
    )
    controls = review_inputs()
    result["original_inputs_sha256"] = original_inputs_digest(inputs)
    if args.compare and result["original_inputs_sha256"] != controls["original_inputs_sha256"]:
        raise ValueError("original inputs differ from the historical reference")
    history = args.compare in ("reference", "public", "corrected")
    if history:
        historical = controls["history"][args.compare]
        revision = subprocess.check_output(["git", "-C", args.checkout, "rev-parse", "HEAD"], text=True).strip()
        if revision != historical["commit"]:
            raise ValueError(f"{args.compare} checkout differs from the recorded historical Git commit")
        result["historical_commit"] = revision
        if args.installed or any(
            result[key] != historical[key] for key in ("validator_sha256", "database_sha256", "native_source_sha256")
        ):
            raise ValueError(f"{args.compare} source differs from the recorded historical implementation")
    elif args.compare:
        check_provenance(inputs, args.compare, result)
    sys.path.insert(0, str(package))
    from tests.unit.collector import test_fpm_glm53flash_native_collection as fixtures

    assert (
        Path(fixtures.__file__).resolve()
        == (package / "tests/unit/collector/test_fpm_glm53flash_native_collection.py").resolve()
    )
    label = args.compare or ("wheel" if args.installed else "source")
    recorded = {case["id"]: inputs.get("outcomes", {}).get(case.get("source")) for case in inputs["cases"]}
    result["cases"] = record_cases(inputs, fixtures, database, label, oracle, recorded)
    if args.compare and not history:
        for case in inputs["cases"]:
            assert result["cases"][case["id"]] == inputs["outcomes"][case[label]], (case["id"], label)
    result["review_inputs_sha256"] = controls["measured_inputs_sha256"]
    previous = historical_outcomes(controls, "corrected")
    recorded_review = {name: current_outcome(controls, name, row) for name, row in previous.items()}
    result["review_cases"] = record_cases(controls, fixtures, database, label, review_oracle, recorded_review)
    if history:
        if outcomes_digest(result["cases"]) != historical["cases_sha256"]:
            raise ValueError(f"{label} original cases differ from the historical run")
        if result["review_cases"] != historical_outcomes(controls, label):
            raise ValueError(f"{label} review histories differ from the historical run")
    elif args.compare == "base":
        if result["review_cases"] != historical_outcomes(controls, "base"):
            raise ValueError("review histories differ from the recorded base")
    elif args.compare:
        recorded = inputs["golden_diff"]["review_cases"]
        if len(recorded) != len(result["review_cases"]) or {r["id"] for r in recorded} != result["review_cases"].keys():
            raise ValueError("recorded comparison has a missing, repeated or unexpected review history")
        for row in recorded:
            assert result["review_cases"][row["id"]] == inputs["outcomes"][row[label]], (label, row["id"])
    if args.archives:
        result["archives"] = replay_archives(args.archives, inputs["archives"], database, native_artifact)
        if args.compare and not history:
            for ref in inputs["archives"]:
                actual = result["archives"][ref["rank_sha256"]]
                assert actual["provenance"] == ref["provenance"], f"archive provenance differs for {ref['rank_sha256']}"
                assert actual["aggregate_cell"] == inputs["outcomes"][ref["aggregate_cell"][args.compare]]
                points = [(p["benchmark_id"], p["phase"], p["seconds"]) for p in actual["points"]]
                assert points == [(p["benchmark_id"], p["phase"], p[args.compare + "_seconds"]) for p in ref["points"]]
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    accepted = sum("row_sha256" in row for row in result["cases"].values())
    print(f"{len(result['cases'])} controls: {accepted} accepted, {len(result['cases']) - accepted} rejected")
    if args.archives:
        count = sum(len(r["points"]) for r in result["archives"].values())
        print(f"{len(result['archives'])} rank/sidecar pairs, {count} timing medians")


if __name__ == "__main__":
    main()
