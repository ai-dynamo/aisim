# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only collection readiness from attempt-bound native evidence."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .schema import SupportRequest

REPORT_FILENAME = "fpm-readiness.json"


def _missing_cpu_records_are_optional(plan) -> bool:
    """Allow missing rank records only for unaudited vLLM without instrumentation."""
    from collector.fpm_forward.runtime.fpm_memory_observer import (
        EXECUTION_SUPPORTED_VERSIONS,
        MEMORY_SUPPORTED_VERSIONS,
        audited_release,
    )

    return (
        plan.backend == "vllm"
        and plan.runtime_instrumentation is None
        and plan.runtime_backend_version is not None
        and audited_release(plan.runtime_backend_version, (*MEMORY_SUPPORTED_VERSIONS, *EXECUTION_SUPPORTED_VERSIONS))
        is None
    )


def _rank_diagnostic(path: Path, payload: dict[str, Any], *, contract: bool) -> dict[str, Any]:
    """What a rank file says of the cached state of its points, before anything of the file is validated.

    ``contract`` says that the cell runs through the self-benchmark contract. Its results hold the cached state in
    the protocol and in each row, and a backend can add what each rank did to make it. The rank artifacts of
    Dynamo's vLLM worker hold both under names of their own. A file of a rejected attempt can have any shape.
    """
    from collector.fpm_forward.execution_evidence import file_evidence

    def block(holder: Any, *names: str) -> dict[str, Any]:
        for name in names:
            holder = holder.get(name) if isinstance(holder, dict) else None
        return holder if isinstance(holder, dict) else {}

    rows = payload.get("results", [])
    if contract:
        rows = rows if isinstance(rows, list) else []
        kvwarm = block(payload, "protocol", "state", "decode_context") or None
        ranks = block(payload, "engine", "native").get("ranks")
        rank = block(payload, "engine", "layout").get("dp_rank")
        for own in ranks if isinstance(ranks, list) else ():
            if kvwarm is not None and rank is not None and block(own).get("dp_rank") == rank:
                kvwarm = {**kvwarm, **block(own, "end", "kvwarm")}
        # A point without a cached state names no way in which one was made.
        absent, regimes = "not_applicable", [row.get("state_method") for row in rows if isinstance(row, dict)]
    else:
        kvwarm = payload.get("kvwarm")
        absent, regimes = "unreported", [row.get("kv_seed_regime") for row in rows if isinstance(row, dict)]
    return {
        "source": file_evidence(path),
        "verified": False,
        "kvwarm": kvwarm,
        "regime_counts": dict(
            Counter(value if isinstance(value, str) else absent if value is None else "invalid" for value in regimes)
        ),
    }


def _as_reviewed(plan, reviewed: dict[str, Any], found: dict[str, Any], names: dict[str, str], max_num_seqs) -> bool:
    """Whether a reported graph configuration keeps the reviewed settings, for the settings that it reports.

    ``names`` gives the name of each setting in ``found``. From 0.34.0 on vLLM adds ``max_num_seqs`` to the sizes that
    it captures when a size of the list lies above it. AISim's launcher accepts that one size, and so does this check
    for its cells; it tells every other difference.
    """
    from collector.fpm_forward.runtime_memory import captures_as_asked

    for name, value in reviewed.items():
        if names[name] not in found or found[names[name]] == value:
            continue
        if (
            name != "cudagraph_capture_sizes"
            or plan.options.vllm_producer != "aisim"
            or not captures_as_asked(value, found[names[name]], max_num_seqs)
        ):
            return False
    return True


def _cell_report(plan, cell, campaign: Path, entry: Any) -> dict[str, Any]:
    from collector.fpm_forward.database import aggregate_cell
    from collector.fpm_forward.execution_evidence import _effective_launch, file_evidence, inspect_execution_evidence
    from collector.fpm_forward.native_artifact import (
        _rank_artifacts,
        plan_is_moe,
        plan_points_source,
        validate_native_collection,
    )
    from collector.fpm_forward.selfbench_registry import plan_backend

    selfbench = plan_backend(plan)
    directory = campaign / "cells" / cell.cell_id
    raw = directory / "raw"
    entry = entry if isinstance(entry, dict) else {}
    result = {
        "cell": cell.to_dict(),
        "checkpoint_status": entry.get("status", "missing"),
        "attempt_id": entry.get("attempt_id"),
        "status": "incomplete",
        "blockers": [],
        "raw_artifact_root": str(raw),
        "native_regime_counts": {},
        "formal_regime_counts": {},
        "classification_scope": (
            "formal_regime_counts and direct_eligible_points describe current reaggregation of verified native "
            "artifacts; they do not assess or upgrade an existing published table. Existing publications keep "
            "their saved classification. Publish revised classification to a fresh output tree and retain the "
            "original pair."
        ),
        "direct_eligible_points": 0,
        "coverage": "unverified",
        "rank_diagnostics": [],
        "launch_evidence": [],
        "cache_observation_evidence": [],
    }
    if selfbench is not None:
        # What the evidence states whatever the files hold, so a cell whose files cannot be read states it too.
        result["warnings"] = list(selfbench.execution_evidence_basis(plan)["warnings"])
    try:
        result["launch_evidence"] = [
            file_evidence(directory / name)
            for name in (
                "generator-request.json",
                "run.sh",
                "fpm_env.sh",
                "collector-runtime-env.sh",
                *(("request.json", "launch.json") if selfbench is not None else ()),
            )
            if (directory / name).is_file()
        ]
        result["cache_observation_evidence"] = [
            file_evidence(path) for path in sorted(raw.glob("**/fpm-memory-*.json"))
        ]
        # Preserve diagnostics even when protocol validation rejects the attempt.
        # They remain explicitly unverified; never use these counts for admission.
        artifacts = _rank_artifacts(raw)
        for path, payload in artifacts:
            result["rank_diagnostics"].append(_rank_diagnostic(path, payload, contract=selfbench is not None))
        attempt = entry.get("attempt_id")
        if not isinstance(attempt, str) or not attempt:
            raise ValueError("checkpoint has no current attempt identity; inspect existing artifacts before retrying")
        collection = validate_native_collection(
            cell,
            raw,
            expected_plan_sha256=plan.sha256,
            expected_attempt_id=attempt,
            expected_backend=plan.backend,
            expected_moe=plan_is_moe(plan),
            expected_points=plan_points_source(plan),
            expected_power=bool(getattr(plan.options, "measure_power", False)),
        )
        result.update(
            native_regime_counts=dict(Counter(item.kv_seed_regime or "unreported" for item in collection.points)),
            kvwarm=collection.kvwarm_meta,
            observed_backend_version=collection.backend_version,
            runtime_run_id=collection.runtime_run_id,
            runtime_grid_digest=collection.runtime_grid_digest,
        )
        for diagnostic in result["rank_diagnostics"]:
            diagnostic["verified"] = True
        rows = aggregate_cell(plan, cell, directory, expected_attempt_id=attempt)
        formal_counts = Counter(row["kv_seed_regime"] for row in rows)
        # This is the existing direct consumer's row eligibility rule, not an
        # interpolation implementation or a claim of query-domain coverage.
        eligible = len(rows) - formal_counts["fake_fallback"]
        execution = (
            inspect_execution_evidence(cell, raw, collection, plan=plan)
            if selfbench is None
            else selfbench.execution_evidence(plan, cell, raw, collection)
        )
        result.update(
            formal_regime_counts=dict(formal_counts),
            direct_eligible_points=eligible,
            coverage="partial" if formal_counts["fake_fallback"] else "sampled_points_only",
            execution=execution,
        )
        for warning in execution.get("warnings", []):
            if warning not in result.setdefault("warnings", []):
                result["warnings"].append(warning)
        if cell.workload_kind == "decode" and collection.kvwarm_meta is None:
            result["blockers"].append("decode KV warm-up metadata is unreported; inspect the runtime protocol")
        if not eligible:
            cause = None
            if selfbench is not None and plan.backend == "vllm" and cell.workload_kind == "decode":
                from collector.fpm_forward.vllm_backend import fabricated_decode_cells

                cause = fabricated_decode_cells(plan)
            result["blockers"].append(
                "no direct-eligible timing points; inspect KV warm-up eligibility/skip reason and fallback logs; "
                "an unchanged full collection is not justified" + ("" if cause is None else f". The cause: {cause}")
            )
        captures = plan.options.prefill_sampling.cudagraph_capture_sizes
        expected = dict(plan.options.compilation_config)
        if captures is not None and (cell.workload_kind == "prefill" or plan.options.worker_type is not None):
            expected.update(
                cudagraph_capture_sizes=list(captures),
                max_cudagraph_capture_size=plan.options.prefill_sampling.max_cudagraph_capture_size,
            )
        if expected and not plan.options.enforce_eager:
            # The validation has held the arguments that each rank records to the record of the launch.
            engine = None if selfbench is None else artifacts[0][1]["engine"]
            argv = None if engine is None else engine["argv"]
            max_num_seqs = None if engine is None else engine["limits"]["max_num_seqs"]
            flags = _effective_launch(plan, directory, argv=argv)
            configured = json.loads(flags.get("--compilation-config", "{}"))
            if not isinstance(configured, dict) or any(configured.get(key) != value for key, value in expected.items()):
                result["blockers"].append(
                    "saved serving launch does not preserve the reviewed explicit graph configuration"
                )
            # Effective modes may downgrade for the initialized backend. Full
            # memory import verifies initial settings and those downgrades;
            # the graph size fields must still match here when reported.
            expected.pop("cudagraph_mode", None)
            for worker in execution["observed_workers"]:
                graph = worker.get("graph_config")
                if isinstance(graph, dict) and not _as_reviewed(
                    plan, expected, graph, {name: name for name in expected}, max_num_seqs
                ):
                    result["blockers"].append(
                        "observed prefill graph configuration differs from the reviewed explicit settings"
                    )
            # Dynamo b83b1d9304ebfc624709ac46db32b1b6f1ff1615 instrumented_scheduler.py:2302-2350,6223-6236:
            # Full native captures reflect compilation_config; phase lists may be filtered.
            native_names = {
                "cudagraph_capture_sizes": "capture_sizes",
                "max_cudagraph_capture_size": "max_capture_size",
            }
            native_expected = {name: value for name, value in expected.items() if name in native_names}
            for native in execution["native_graph_config"]:
                graph = native["config"]
                if isinstance(graph, dict) and not _as_reviewed(
                    plan, native_expected, graph, native_names, max_num_seqs
                ):
                    result["blockers"].append(
                        "native prefill graph configuration differs from the reviewed explicit settings"
                    )
        if execution["failures"]:
            result["blockers"].extend(execution["failures"])
        cpu = execution["cpu_affinity"]
        if cpu["policy_required"]:
            # Unaudited vLLM without instrumentation cannot emit rank CPU records. Keep other plans strict even
            # when their cell-specific observer predicates are false. Launcher evidence is always required;
            # unknown missing-evidence categories fail closed. Contradictions still block above.
            optional_rank_records = _missing_cpu_records_are_optional(plan)
            for message in cpu["missing_evidence"]:
                if optional_rank_records and message.startswith(
                    ("worker CPU observations missing for ranks ", "scheduler CPU observations missing for DP ranks ")
                ):
                    result.setdefault("warnings", []).append(f"CPU affinity: {message}")
                else:
                    result["blockers"].append(f"CPU affinity: {message}")
        if entry.get("cleanup_error"):
            result["blockers"].append(
                "current attempt has unresolved resource cleanup; retain its cleanup error and inspect"
            )
        if entry.get("status") != "passed":
            result["blockers"].append(
                "current attempt is not passed; inspect or resume saved evidence before collection"
            )
        result["status"] = "blocked" if result["blockers"] else "ready"
    except (OSError, TypeError, ValueError, KeyError) as error:
        result["blockers"].append(str(error))
        result["status"] = "blocked" if result["rank_diagnostics"] else "incomplete"
    result["next_action"] = (
        "full collection may proceed; repeatability, query coverage, memory and serving accuracy remain separate"
        if result["status"] == "ready"
        else "inspect preserved evidence and resolve the blocker before an unchanged full collection; "
        "qualify a runtime/launch change with a new bounded campaign when required"
    )
    return result


def measured_as_requested(request: SupportRequest, plan) -> bool:
    """Whether the cells of a saved plan were measured by the producer and on the clock of the request.

    The times of two producers, or of two clocks, are two measurements. A request that names no clock leaves it to the
    collector, which derives it from the observed vLLM version and freezes it in the plan. A request that names no
    producer is one of Dynamo's worker, and so is a plan that names none.
    """
    from collector.fpm_forward.config import TIMING_SOURCE_AUTO, derived_timing_source

    clock = request.collection.timing_source
    if request.collection.producer == "aisim" and clock in (None, TIMING_SOURCE_AUTO):
        clock = derived_timing_source(getattr(plan, "runtime_backend_version", None))
    return (plan.options.vllm_producer, plan.options.timing_source) == (request.collection.producer, clock)


def _matches_request(request: SupportRequest, plan) -> bool:
    from collector.fpm_forward.config import FPM_WARMUP_ITERATIONS

    if (
        plan.model_path != request.identity.model
        or plan.system != request.identity.gpu
        or plan.backend != request.identity.framework
        or plan.capability.aic_database_version != request.identity.framework_version
        or (
            request.identity.runtime_framework_version is not None
            and getattr(plan, "runtime_backend_version", None) != request.identity.runtime_framework_version
        )
        or plan.fpm_profile != request.fpm_profile
    ):
        return False
    scheduler = request.scheduler_limits()
    parallel = request.parallelism()
    warmup = request.collection.warmup_iterations
    return (
        plan.options.vllm_max_model_len == request.search.context_length
        and plan.options.max_num_batched_tokens == scheduler["max_batched_tokens"]
        and plan.options.max_num_seqs == scheduler["max_sequences"]
        and plan.options.prefill_cudagraph_policy == request.collection.prefill_cudagraph_policy
        and plan.options.max_prefill_cudagraph_size == request.collection.max_prefill_cudagraph_size
        and plan.options.worker_type == request.worker_type
        and plan.options.cudagraph_mode == request.collection.cudagraph_mode
        and plan.options.cudagraph_capture_sizes
        == (
            tuple(request.collection.cudagraph_capture_sizes)
            if request.collection.cudagraph_capture_sizes is not None
            else None
        )
        and plan.options.max_cudagraph_capture_size == request.collection.max_cudagraph_capture_size
        and (plan.options.gpu_memory_utilization or 0.9) == request.collection.memory_fraction
        and plan.options.measure_power == request.collection.measure_power
        and measured_as_requested(request, plan)
        and plan.options.warmup_iterations == (FPM_WARMUP_ITERATIONS if warmup is None else warmup)
        and all(
            cell.topology.tp == parallel["tensor"]
            and cell.topology.dp == parallel["attention_data"]
            and cell.topology.moe_tp == parallel["moe_tensor"]
            and cell.topology.moe_ep == parallel["moe_expert"]
            for cell in plan.cells
        )
    )


def _verify_plan_compatibility(expected_plan, plan, checkpoint_path, root, deployment, *, smoke, cell_ids):
    from collector.fpm_forward.runner import resume_legacy_profile_plan

    if plan.sha256 == expected_plan.sha256:
        return
    compatible = resume_legacy_profile_plan(
        expected_plan,
        checkpoint_path,
        root / "fpm-artifacts",
        smoke=smoke,
        generator_overrides=deployment,
        placement_cell_ids=cell_ids,
    )
    if compatible.sha256 != plan.sha256:
        raise ValueError("saved collection differs from the current frozen runtime/launch plan; use a new campaign")


def assess_readiness(
    request: SupportRequest,
    root: Path,
    checkpoint_root: Path,
    *,
    expected_plan=None,
    runtime_bindings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inspect saved sources without model fetching, reruns or checkpoint writes.

    A formal attempt supersedes smoke evidence for the same cell, even when it
    failed. Only the selected checkpoint's current attempt can qualify a cell.
    """
    from collector.fpm_forward.execution_evidence import file_evidence
    from collector.fpm_forward.repeatability import load_repeatability_deployment, load_repeatability_source
    from collector.fpm_forward.runner import CHECKPOINT_SCHEMA

    from .runtime import runtime_probe_manifest, verify_collection_runtime_bindings
    from .runtime_collection import checkpoint_observation_index

    if runtime_bindings is not None:
        if expected_plan is not None:
            raise ValueError("expected_plan and runtime_bindings are mutually exclusive")
        return _bound_readiness(request, runtime_bindings)
    campaigns = []
    sources = []
    selected = {}
    selected_runtime = {}
    selected_runtime_errors = {}
    blockers = []
    requires_runtime = runtime_probe_manifest(request) is not None
    if expected_plan is not None:
        expected_plan = expected_plan._resume_comparison_plan or expected_plan
    for smoke in (True, False):
        checkpoint_path = checkpoint_root / ("fpm_forward_smoke.json" if smoke else "fpm_forward.json")
        if not checkpoint_path.exists():
            continue
        report = {"kind": "smoke" if smoke else "formal", "cells": [], "errors": []}
        campaigns.append(report)
        try:
            report["checkpoint"] = file_evidence(checkpoint_path)
            checkpoint = json.loads(checkpoint_path.read_text())
            if not isinstance(checkpoint, dict):
                raise ValueError("collector checkpoint must be an object")
            sha = checkpoint.get("plan_sha256")
            if (
                checkpoint.get("schema") != CHECKPOINT_SCHEMA
                or not isinstance(sha, str)
                or not re.fullmatch(r"[0-9a-f]{64}", sha)
                or not isinstance(checkpoint.get("cells"), dict)
            ):
                raise ValueError("invalid collector checkpoint identity or cell records")
            campaign = root / "fpm-artifacts" / sha[:16]
            if smoke:
                campaign /= "smoke"
            plan = load_repeatability_source(campaign)
            if plan.sha256 != sha or not _matches_request(request, plan):
                raise ValueError("saved collection differs from the reviewed onboarding request")
            deployment = load_repeatability_deployment(campaign)
            sources.append((plan, checkpoint_path, deployment, smoke))
            report.update(
                plan_sha256=plan.sha256,
                source_plan=file_evidence(campaign / "collection-plan.json"),
                runtime_identity={
                    "model": plan.model_path,
                    "model_revision": request.identity.model_revision,
                    "system": plan.system,
                    "backend": plan.backend,
                    "backend_version": plan.capability.aic_database_version,
                    "collector_revision": plan.aic_revision,
                    "generator_config_sha256": plan.generator_config_sha256,
                    "deployment": deployment,
                    "executor": plan.options.executor,
                    "slurm_image": plan.options.slurm_container_image,
                    "runtime_observation": plan.to_dict().get("runtime_observation"),
                    "scope": "frozen requested identity; observed backend and launch evidence are reported per cell",
                },
            )
            runtime_binding = None
            runtime_error = None
            if requires_runtime and any(
                cell.cell_id not in selected or cell.cell_id in checkpoint["cells"] for cell in plan.cells
            ):
                try:
                    index = checkpoint_observation_index(checkpoint_path, checkpoint)
                    evidence = file_evidence(index)
                    runtime_binding = {
                        "plan": {"path": str(campaign / "collection-plan.json"), "sha256": plan.sha256},
                        "checkpoint": {key: report["checkpoint"][key] for key in ("path", "sha256")},
                        "observations": {key: evidence[key] for key in ("path", "sha256")},
                        "attempt_id": checkpoint.get("runtime_observation_attempt_id"),
                    }
                except (OSError, TypeError, ValueError, KeyError) as error:
                    report["errors"].append(f"runtime memory: {error}")
                    runtime_error = f"{report['kind']}: runtime memory: {error}"
            for cell in plan.cells:
                entry = checkpoint["cells"].get(cell.cell_id)
                cell_report = _cell_report(plan, cell, campaign, entry)
                report["cells"].append(cell_report)
                if cell.cell_id not in selected or cell.cell_id in checkpoint["cells"]:
                    selected[cell.cell_id] = {"campaign": report["kind"], "plan_sha256": plan.sha256, **cell_report}
                    # A later formal attempt supersedes its smoke memory evidence
                    # even when its observation index is missing or unreadable.
                    selected_runtime.pop(cell.cell_id, None)
                    selected_runtime_errors.pop(cell.cell_id, None)
                    if runtime_error is not None:
                        selected_runtime_errors[cell.cell_id] = runtime_error
                    if runtime_binding is not None:
                        selected_runtime[cell.cell_id] = {
                            **runtime_binding,
                            "phase": cell.workload_kind,
                            "collector_attempt_id": entry.get("attempt_id") if isinstance(entry, dict) else None,
                        }
        except (OSError, TypeError, ValueError, KeyError) as error:
            report["errors"].append(str(error))
            blockers.append(f"{report['kind']}: {error}")
    if expected_plan is None and len({item["plan_sha256"] for item in selected.values()}) > 1:
        # A read-only check can use a verified hardware-bound archive as the
        # comparison source, without resolving models or creating a new plan.
        expected_plan = next((plan for plan, _, _, _ in reversed(sources) if plan.system_spec is not None), None)
        if expected_plan is None:
            blockers.append("selected phase evidence belongs to different frozen runtime/launch plans")
    if expected_plan is not None:
        for plan, checkpoint_path, deployment, smoke in sources:
            kind = "smoke" if smoke else "formal"
            cell_ids = {
                cell_id
                for cell_id, item in selected.items()
                if (item["campaign"], item["plan_sha256"]) == (kind, plan.sha256)
            }
            if not cell_ids:
                continue
            try:
                _verify_plan_compatibility(
                    expected_plan, plan, checkpoint_path, root, deployment, smoke=smoke, cell_ids=cell_ids
                )
            except (OSError, TypeError, ValueError, KeyError) as error:
                blockers.append(f"{kind}: {error}")
    # Validate placement only for archives contributing selected cells. Formal
    # attempts supersede smoke, whose deployment manifests may be reclaimed.
    # Partial formal runs still require compatibility of the smoke they use.
    if expected_plan is not None and set(selected) != {cell.cell_id for cell in expected_plan.cells}:
        blockers.append("not every current planned cell has saved readiness evidence")
    if {item["cell"]["workload_kind"] for item in selected.values()} != set(request.collection_phases):
        blockers.append("readiness requires every phase of the selected serving role")
    for item in selected.values():
        blockers.extend(
            f"{item['cell']['workload_kind']} {item['cell']['cell_id']}: {reason}" for reason in item["blockers"]
        )
    runtime = None
    if requires_runtime:
        blockers.extend(dict.fromkeys(selected_runtime_errors.values()))
        try:
            runtime = verify_collection_runtime_bindings(request, list(selected_runtime.values()))
        except (OSError, TypeError, ValueError, KeyError) as error:
            blockers.append(f"runtime memory: {error}")
    ready = bool(selected) and not blockers and all(item["status"] == "ready" for item in selected.values())
    return {
        "status": "ready" if ready else "blocked" if campaigns else "incomplete",
        "ready_for_full_collection": ready,
        "scope": "sampled native timing readiness with runtime memory checks for imported profiles; "
        "not complete query coverage, repeatability or serving accuracy",
        "request_identity": request.identity.model_dump(mode="json"),
        "blockers": blockers,
        "selected_cells": list(selected.values()),
        "campaigns": campaigns,
        "runtime_compatibility": runtime,
    }


def _bound_readiness(request: SupportRequest, bindings: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the same timing and memory gates to explicitly selected phase plans."""
    from collector.fpm_forward.repeatability import load_repeatability_source

    from .runtime import verify_collection_runtime_bindings

    cells, blockers = [], []
    runtime = None
    try:
        runtime = verify_collection_runtime_bindings(request, bindings)
        for binding in bindings:
            campaign = Path(binding["plan"]["path"]).parent
            plan = load_repeatability_source(campaign)
            if plan.options.measure_power != request.collection.measure_power:
                blockers.append(f"{binding['phase']}: measure_power differs from the request")
                continue
            if plan.options.vllm_producer != request.collection.producer:
                blockers.append(f"{binding['phase']}: vllm_producer differs from the request")
                continue
            cell = next(cell for cell in plan.cells if cell.workload_kind == binding["phase"])
            checkpoint = json.loads(Path(binding["checkpoint"]["path"]).read_text())
            result = _cell_report(plan, cell, campaign, checkpoint["cells"][cell.cell_id])
            cells.append({"campaign": str(campaign), "plan_sha256": plan.sha256, **result})
            blockers.extend(f"{binding['phase']}: {message}" for message in result["blockers"])
    except (OSError, ValueError, TypeError, KeyError) as error:
        blockers.append(str(error))
    ready = bool(cells) and not blockers and all(item["status"] == "ready" for item in cells)
    return {
        "status": "ready" if ready else "blocked",
        "ready_for_full_collection": ready,
        "scope": "sampled native timing and compatible runtime memory; not complete query coverage or serving accuracy",
        "request_identity": request.identity.model_dump(mode="json"),
        "blockers": blockers,
        "selected_cells": cells,
        "runtime_compatibility": runtime,
    }


def resume_without_workers(plan, checkpoint_path: Path) -> bool:
    """Recognize only the runner's guaranteed no-worker resume path.

    Running/interrupted/missing cells can launch cleanup or workers. Do not
    admit those states, even if their raw files look complete. Failed and
    cleanup-failed cells are skipped without --resume-retry-failed, which the
    guided CLI does not expose. The collector still revalidates recovery.
    """
    from collector.fpm_forward.runner import CHECKPOINT_SCHEMA

    try:
        checkpoint = json.loads(checkpoint_path.read_text())
        return (
            isinstance(checkpoint, dict)
            and checkpoint.get("schema") == CHECKPOINT_SCHEMA
            and checkpoint.get("plan_sha256") == plan.sha256
            and isinstance(checkpoint.get("cells"), dict)
            and bool(plan.cells)
            and all(
                isinstance(entry := checkpoint["cells"].get(cell.cell_id), dict)
                and entry.get("status") in {"passed", "failed", "cleanup_failed"}
                and isinstance(entry.get("attempt_id"), str)
                and bool(entry["attempt_id"])
                for cell in plan.cells
            )
        )
    except (OSError, TypeError, ValueError):
        return False
