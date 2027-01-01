# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The execution and measurement evidence of a cell of AISim's vLLM self-benchmark (vllm_evidence.py).

The cells of these tests are folders with result files of the contract. Each one is validated by the host with the
real rules of the backend before its evidence is read, so the evidence is always that of a cell the host accepts.

``_recorded``
    The passes, limits, graphs and warm-up records of ``fixtures/vllmbench_qwen3_06b_vllm_0350``, which vLLM 0.35.0
    wrote in an earlier form of the result. The pod modules make the blocks of the present form of them. A change
    of a recorded file (``CHANGES``) stands for another launch.
``_two_ranks``
    A model with expert layers on two data-parallel ranks and decode contexts that were warmed. Its times are FAKE.

No engine is started, and the observations of the workers are FAKE.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from collector.fpm_forward import execution_evidence, repeatability, selfbench_evidence, selfbench_host, vllm_evidence
from collector.fpm_forward.native_artifact import COLLECTOR_PROVENANCE_FILENAME
from collector.fpm_forward.runtime import (
    selfbench_artifact,
    vllmbench_engine,
    vllmbench_grid,
    vllmbench_record,
    vllmbench_rules,
)
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.selfbench_api import REQUEST_FILENAME, Launch

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).parent / "fixtures" / "vllmbench_qwen3_06b_vllm_0350"
VLLM_VERSION = "0.35.0"
MODEL = "/models/example"
REVISION = "c" * 40
PLAN_SHA256 = "a" * 64
ATTEMPT = "attempt-0001"
DENSE_SKIP = "dense_model_content_insensitive"
POINT_KEYS = ("point_type", "benchmark_id", "batch_size", "total_prefill_tokens", "total_kv_read_tokens")
UNTESTED = (
    "vLLM 0.35.0 is not a release AISim's vLLM self-benchmark was tested with (none is recorded yet); the rows carry "
    "that release"
)
# What no vLLM cell records.
NEVER_OBSERVED = [
    "capture_versus_replay",
    "complete_cuda_graph_descriptor",
    "decode_real_kv_chain_warmup_history",
    "execution_history_equivalence",
    "kv_cache_tensors",
    "recurrent_state_tensors",
    "sampled_continuation_token_ids",
    "warmup_graph_kernel_and_cache_equivalence",
]


# ---------------------------------------------------------------------------------------------------------------
# A launch, as the pod reports it, and the cell folder it leaves
# ---------------------------------------------------------------------------------------------------------------


def _request(
    phase: str,
    points: dict,
    limits: dict,
    *,
    ranks=1,
    experts=False,
    prefix_cache=True,
    warmup_iterations=5,
    clock="gpu",
) -> dict:
    layout = {"tp": 1, "pp": 1, "dp": ranks, "cp": 1, "moe_tp": 1, "moe_ep": ranks if experts else 1, "nodes": 1}
    return {
        "schema": contract.REQUEST_SCHEMA,
        "schema_version": 1,
        "run": {"cell_id": f"cell-{phase}", "plan_sha256": PLAN_SHA256, "attempt_id": ATTEMPT},
        "target": {
            "backend": "vllm",
            "backend_version": VLLM_VERSION,
            "model": {"path": MODEL, "served_name": "example", "revision": None, "has_expert_layers": experts},
            "layout": layout,
        },
        "engine": {
            "limits": {
                "context_length": limits["max_model_len"],
                "max_num_batched_tokens": limits["max_num_scheduled_tokens"],
                "max_num_seqs": limits["max_num_running_reqs"],
            },
            "kv_cache_dtype": "bfloat16",
            "prefix_cache": prefix_cache,
        },
        "workload": {"phases": [phase], "points": points},
        "state": {"prefill_prefix": "real"},
        "measurement": {"clock": clock, "warmup_iterations": warmup_iterations},
    }


def _warmup_record(kind: str, start: int | None, end: int | None, before: int, **changes) -> dict:
    return {
        "kind": kind,
        "requested_shape": {"prompt_lengths": [256], "max_tokens": 5},
        "forward_index_start": start,
        "forward_index_end": end,
        "completed_points_before": before,
        "status": "completed",
        "validation": {"status": "not_performed", "reason": None},
        "observed_forward_count": 0 if start is None or end is None else end - start,
        "first_scheduled_requests": None,
        "last_scheduled_requests": None,
        **changes,
    }


def _launch(
    request: dict,
    planning: dict,
    *,
    snapshot: dict,
    limits: list[dict],
    records: list[list[dict]],
    measure,
    order: list[int] | None = None,
) -> SimpleNamespace:
    """What a launch reports. ``limits`` and ``records`` are those of each rank. ``measure(point, rank, position,
    covered)`` gives the arguments of the step record of a point: its ``passes``, ``iterations``, ``planned_samples``
    and ``prompts``, and the number of warm-up records before it. ``order`` holds the ids of the points as they ran.
    """
    plan = vllmbench_grid.plan(vllmbench_grid.grid_inputs(contract.read_request(request), planning))
    on_gpu = request["measurement"]["clock"] == "gpu"
    reason = None if on_gpu else "disabled_by_flag"
    timing = {"enabled": on_gpu, "reason": reason}
    facts = [
        {
            "rank": rank,
            "limits": own,
            "block_tokens": planning["cache"]["block_tokens"],
            "vocab_size": 151936,
            "engine": snapshot,
            "timing": timing,
        }
        for rank, own in enumerate(limits)
    ]
    ends = [
        {
            "kind": "end",
            "rank": rank,
            "timing": {
                "status": "complete" if on_gpu else "unavailable",
                "reason": reason,
                "counters": None,
                "delivery_lag_steps": None,
                "flush": None,
            },
            "warmup_records": own,
            "kvwarm": {"stages": [], "points_real_kv": 0, "points_fake_fallback": 0, "points_gate_skipped": 0},
            "elapsed_seconds": 1.0,
        }
        for rank, own in enumerate(records)
    ]
    planned_points = {point["benchmark_id"]: point for point in plan.points}
    rows = []
    for position, planned in enumerate(planned_points[number] for number in order or planned_points):
        point = copy.deepcopy(planned)
        covered = point["point_type"] == "decode" and plan.covers(point["batch_size"], point["total_kv_read_tokens"])
        if covered:
            point["sample_reasons"].append("kvwarm_real_kv")
        elif point["point_type"] == "prefill" and point["total_kv_read_tokens"]:
            point["sample_reasons"].append("prefill_real_seed")
        rank_fpms = {}
        for rank in range(len(limits)):
            measured = measure(planned, rank, position, covered)
            before = {"completed_points_before": position, "warmup_records_before": measured.pop("warmup_before")}
            if not on_gpu:
                measured["iterations"] = None
            rank_fpms[rank] = vllmbench_record.step_record(
                benchmark_id=point["benchmark_id"], dp_rank=rank, preparation=before, **measured
            )
        state, method = vllmbench_record.row_state(point, planning["warmup"]["skip_reason"])
        rows.append({"point": point, "state": state, "state_method": method, "rank_fpms": rank_fpms})
    return SimpleNamespace(request=request, planning=planning, plan=plan, facts=facts, ends=ends, rows=rows)


def _protocol(launch, engine: dict) -> dict:
    request, native = contract.read_request(launch.request), engine["native"]
    (phase,) = request["workload"]["phases"]
    warmup, on_gpu = launch.planning["warmup"], native["timing"]["enabled"]
    warmed = any(row["state_method"] == "real_kv" for row in launch.rows)
    seeded = any(row["state_method"] == "real_prefix" for row in launch.rows)
    dataset = {
        "path": "/tmp/fpm_datasets/FAKE.json",
        "sha256": "d" * 64,
        "collection_pool": "conversation_sha256_even",
        "conversations": 46611,
        "url": "https://example.invalid/FAKE.json",
        "downloaded": False,
        "cache_dir": "/tmp/fpm_datasets",
    }
    text = native["model"]["has_expert_layers"]
    context = {"requested": "auto", "resolved": None, "method": None, "reason": None}
    if phase == "decode":
        method = None if warmup["strategy"] == "none" else warmup["strategy"]
        context |= {
            "resolved": "real" if warmed else "synthetic",
            "method": method,
            "reason": warmup["skip_reason"],
        }
    prefix = {"resolved": "real" if seeded else None, "method": "real_prefix" if seeded else None, "reason": None}
    of_the_phase = {
        "prefill": {"samples": 1, "basis": "schedule_to_output"},
        "decode": {"raw_steps": 4, "kept_steps": [1, 2, 3], "reduction": "upper_median", "basis": "inter_output"},
    }
    return {
        "content": {
            "source": "dataset_text" if text else "seeded_token_ids",
            "seed": request["content"]["seed"],
            "identity": "coordinate_rank_slot_v1",
            "token_range": {"vocab_size": 151936},
            "dataset": dataset if text else None,
        },
        "state": {"prefill_prefix": {"requested": "real", **prefix}, "decode_context": context},
        "timing": {
            "metric": "gpu_time" if on_gpu else "wall_time",
            "clock": "gpu" if on_gpu else "host",
            "requested": request["measurement"]["clock"],
            "status": "complete" if on_gpu else "unavailable",
            "reason": native["timing"]["reason"],
        },
        phase: of_the_phase[phase],
        "warmup": {"iterations": request["measurement"]["warmup_iterations"], "prompt_tokens": 256},
        "ranks": {"alignment": "barrier" if len(launch.facts) > 1 else None},
    }


class _Backend:
    """The backend of the host, as far as the validation of a cell asks it: the real rules, and no evidence check."""

    name = "vllm"
    rules = vllmbench_rules.RULES

    def validate_evidence(self, evidence, cell, plan=None):
        pass


class _Cell:
    """A collected cell: its folder, its plan, and the validated collection."""

    def __init__(self, root: Path, launch, *, run_id: str = "run-a", edit=None, argv: tuple[str, ...] = ()) -> None:
        request = copy.deepcopy(launch.request)
        layout = request["target"]["layout"]
        self.cell = SimpleNamespace(
            cell_id=request["run"]["cell_id"],
            workload_kind=request["workload"]["phases"][0],
            topology=SimpleNamespace(**layout),
            kv_cache_dtype=request["engine"]["kv_cache_dtype"],
            gemm_quant_mode="bfloat16",
            moe_quant_mode="bfloat16",
            backend_policy=SimpleNamespace(aic_fields={}),
        )
        self.folder = root / "cells" / self.cell.cell_id
        self.raw = self.folder / "raw"
        self.pod = self.raw / "pod-0"
        self.pod.mkdir(parents=True)
        self.launch = launch
        request["run"]["output_path"] = str(self.pod / "benchmark.json")
        self.request = request
        self.argv = ["--model", MODEL, "--revision", REVISION, "--kv-cache-dtype", "bfloat16", *argv]
        self._write_results(run_id, edit)
        provenance = {
            "schema_name": "aic_fpm_collector_provenance",
            "schema_version": 1,
            "cell_id": self.cell.cell_id,
            "plan_sha256": PLAN_SHA256,
            "attempt_id": ATTEMPT,
            "runtime": {"backend": "vllm", "backend_version": VLLM_VERSION},
        }
        (self.pod / COLLECTOR_PROVENANCE_FILENAME).write_text(json.dumps(provenance))
        self.collection = selfbench_host.validate_collection(_Backend(), self.cell, self.raw)

    def _engine(self) -> dict:
        ranks = len(self.launch.facts)
        workers = [
            {
                "dp_rank": rank,
                "worker_rank": 0,
                "tp_rank": 0,
                "pp_rank": 0,
                "pcp_rank": 0,
                "attention_backends": {"model.layers.0.self_attn.attn": "FLASH_ATTN"},
                "mla_prefill_backend": None,
                "cudagraph_mode_resolved": "FULL_AND_PIECEWISE",
                "cudagraph_capture_sizes_resolved": [1],
                "capture_errors": {},
                "host": {"gpu_model": "FAKE GPU", "torch": "2.13.0", "cuda": "13.0"},
            }
            for rank in range(ranks)
        ]
        launcher = {"distributed_executor_backend": "mp"}
        request = contract.read_request(self.request)
        block = vllmbench_engine.build_block(
            request, self.launch.facts, (workers, []), argv=self.argv, launcher=launcher
        )
        return vllmbench_engine.with_end(vllmbench_engine.with_planning(block, self.launch.planning), self.launch.ends)

    def _write_results(self, run_id: str, edit) -> None:
        rules, engine = vllmbench_rules.RULES, self._engine()
        text = contract.request_text(self.request)
        repeats = self.launch.plan.inputs["workload"]["decode_repeats"]
        on_gpu = engine["native"]["timing"]["enabled"]
        payloads = [
            selfbench_artifact.build_rank_result(
                rules=rules,
                producer={"name": "aisim_vllmbench", "version": 2, "backend": "vllm", "variant": None},
                dp_rank=rank,
                request=self.request,
                request_sha256=contract.request_sha256(text),
                run_id=run_id,
                started_at="2026-12-31T00:00:00Z",
                completed_at="2026-12-31T00:01:00Z",
                elapsed_seconds=60.0,
                environment=contract.environment_record({}, {}, rules.measurement_env, rules.environment_prefixes),
                checks=rules.fact_checks(self.request, engine),
                engine=engine,
                protocol=_protocol(self.launch, engine),
                grid=rules.grid(self.launch.plan.inputs),
                measurements=self.launch.rows,
            )
            for rank in range(len(self.launch.facts))
        ]
        for payload in payloads:
            if edit is not None:
                edit(payload)
        rows = vllmbench_record.measurements_of(payloads)
        vllmbench_record.check_rows(rows, ranks=len(payloads), gpu_time=on_gpu, repeats=repeats)
        selfbench_artifact.write_results(self.request["run"]["output_path"], payloads, rules)
        launched = Launch(
            spec=SimpleNamespace(engine_command=["FAKE", "--", *self.argv], wait_timeout_seconds=60),
            staged_files=(REQUEST_FILENAME,),
            preflight_command=(),
            host_timeout_seconds=120,
            request_text=text,
            request_sha256=contract.request_sha256(text),
            engine_argv=tuple(self.argv),
        )
        selfbench_host.write_cell_documents(self.folder, launched)

    def measured(self, **settings) -> dict:
        return vllm_evidence.measurement_evidence(self.cell, self.raw, self.collection, **settings)


# ---------------------------------------------------------------------------------------------------------------
# The recorded launch
# ---------------------------------------------------------------------------------------------------------------


def _file(phase: str) -> dict:
    return json.loads((FIXTURE / phase / "benchmark.json").read_text())


def _passes(evidence: dict) -> list[dict]:
    passes = []
    for raw in evidence["raw_fpms"]:
        sample, seen = raw["benchmark_sample"], raw["benchmark_sample"]["cudagraph"]
        graph = None
        if seen["status"] == "observed":
            graph = {
                "mode": seen["runtime_mode"],
                **{key: seen[f"num_{key}"] for key in vllmbench_record.GRAPH_NUMBERS},
            }
        passes.append(
            vllmbench_record.pass_record(
                start=sample["timing"]["start_monotonic"],
                end=sample["timing"]["end_monotonic"],
                basis=sample["timing"]["basis"],
                forward_index=sample["forward_index"],
                scheduled=raw["scheduled_requests"],
                graph=graph,
            )
        )
    return passes


def launch_of(payload: dict, *, clock: str = "gpu"):
    """The launch that wrote ``payload``, a rank file of result version 2, as its pod reports it today."""
    (phase,) = {row["point"]["point_type"] for row in payload["results"]}
    recorded, engine = payload["capacity"]["common"], payload["engine"]
    limits = {key: recorded[key] for key in ("max_model_len", "max_num_scheduled_tokens", "max_num_running_reqs")}
    usable = {key: recorded[key] for key in ("usable_blocks_without_watermark", "usable_blocks_with_watermark")}
    graph, prefix_cache = payload["cudagraph"], engine["kv_cache"]["enable_prefix_caching"]
    planning = {
        "limits": {**limits, **usable},
        "cache": _cache(payload["limits"]["block_size"], prefix_cache),
        "graphs": {
            "prefill_mode": graph["prefill_mode"],
            "decode_mode": graph["decode_mode"],
            "prefill_sizes": graph["prefill_capture_sizes"],
            "decode_sizes": graph["capture_sizes"],
        },
        "splits": None,
        "warmup": {"strategy": "none", "skip_reason": DENSE_SKIP if phase == "decode" else None},
    }
    snapshot = {
        **{
            key: engine[key]
            for key in ("scheduler", "attention", "quantization", "kv_cache", "speculative", "versions")
        },
        "parallel": {key: value for key, value in engine["parallel"].items() if key != "data_parallel_rank"},
        "model": {**engine["model"], "has_expert_layers": False, "has_state_layers": False},
        "graph": {**graph, "resolution": "pre_resolution"},
        "recurrent_state": payload["recurrent_state"],
    }
    of_the_point = {row["point"]["benchmark_id"]: row["fpms"][0]["benchmark_measurement"] for row in payload["results"]}

    def measure(point, _rank, _position, _covered):
        evidence = of_the_point[point["benchmark_id"]]
        timed = [raw["benchmark_sample"]["gpu_timing"] for raw in evidence["raw_fpms"]]
        return {
            "passes": _passes(evidence),
            "iterations": [(item["iteration_index"], item["elapsed_ms"]) for item in timed],
            "planned_samples": evidence["expected_internal_samples"],
            "prompts": {"sha256": evidence["prompts"]["sha256"], "requests": len(evidence["prompts"]["requests"])},
            "warmup_before": evidence["preparation"]["warmup_records_before"],
        }

    points = (FIXTURE / "benchmark-points.json").read_text()
    launch = _launch(
        _request(
            phase,
            {"source": "manifest", "manifest": points, "sha256": contract.sha256_hex(points.encode())},
            limits,
            prefix_cache=prefix_cache,
            warmup_iterations=payload["measurement_protocol"]["preparation"]["warmup_iterations"],
            clock=clock,
        ),
        planning,
        snapshot=snapshot,
        limits=[{**limits, "num_gpu_blocks": payload["limits"]["num_gpu_blocks"]}],
        records=[payload["warmup_evidence"]["records"]],
        measure=measure,
        order=[row["point"]["benchmark_id"] for row in payload["results"]],
    )
    # The planned points are the recorded ones.
    planned = [[point[key] for key in POINT_KEYS] for point in launch.plan.points]
    assert planned == sorted(
        ([row["point"][key] for key in POINT_KEYS] for row in payload["results"]), key=lambda values: values[1]
    )
    return launch


def _cache(block_tokens: int, prefix_caching: bool) -> dict:
    manager = {
        "type": "FullAttentionManager",
        "block_tokens": block_tokens,
        "cross_attention": False,
        "admission_cap": None,
        "ring_blocks": None,
        "mamba_mode": None,
        "checkpoint_blocks": 0,
        "speculative_blocks": 0,
        "state_role": None,
    }
    return {
        "block_tokens": block_tokens,
        "hash_block_tokens": block_tokens,
        "cache_block_tokens": block_tokens,
        "prefix_caching": prefix_caching,
        "lookahead_tokens": 0,
        "prefix_proof_tokens": 0,
        "minimum_tail_tokens": 0,
        "long_prefill_token_threshold": 0,
        "block_aligned_split": False,
        "managers": [manager],
    }


def _measured(payload: dict, row: int) -> list[dict]:
    """The measurement of a point in a file of version 2, in both places that hold it."""
    point = payload["results"][row]["point"]["benchmark_id"]
    group = next(group for group in payload["iteration_groups"] if group["benchmark_id"] == point)
    fpms = [payload["results"][row]["fpms"][0], *(entry["fpms"][0] for entry in group["rank_results"])]
    return [fpm["benchmark_measurement"] for fpm in fpms]


def _change_prompt(payload: dict) -> None:
    for evidence in _measured(payload, 0):
        requests = evidence["prompts"]["requests"]
        requests[0]["sha256"] = "b" * 64
        text = json.dumps(requests, sort_keys=True, separators=(",", ":"))
        evidence["prompts"]["sha256"] = hashlib.sha256(text.encode()).hexdigest()


def _change_dispatch(payload: dict) -> None:
    for evidence in _measured(payload, 0):
        for raw in evidence["raw_fpms"]:
            seen = raw["benchmark_sample"]["cudagraph"]
            seen["runtime_mode"] = "PIECEWISE" if seen["runtime_mode"] == "NONE" else "NONE"


def _change_padding(payload: dict) -> None:
    for evidence in _measured(payload, 0):
        seen = evidence["raw_fpms"][0]["benchmark_sample"]["cudagraph"]
        seen["num_padded_tokens"], seen["num_paddings"] = seen["num_padded_tokens"] + 8, seen["num_paddings"] + 8


def _lose_dispatch(payload: dict) -> None:
    for evidence in _measured(payload, 0):
        evidence["raw_fpms"][0]["benchmark_sample"]["cudagraph"] = {
            "status": "unavailable",
            "runtime_mode": None,
            "num_unpadded_tokens": None,
            "num_padded_tokens": None,
            "num_paddings": None,
        }


def _change_preparation(payload: dict) -> None:
    payload["measurement_protocol"]["preparation"]["warmup_iterations"] += 1


def _change_warmup_shape(payload: dict) -> None:
    payload["warmup_evidence"]["records"][0]["requested_shape"]["prompt_lengths"] = [128]


def _change_pool(payload: dict) -> None:
    payload["limits"]["num_gpu_blocks"] += 1


def _change_scheduling(payload: dict) -> None:
    scheduler = payload["engine"]["scheduler"]
    scheduler["async_scheduling"] = not scheduler["async_scheduling"]


def _change_recurrent_state(payload: dict) -> None:
    payload["recurrent_state"]["initialization"] = "hybrid_live"


def _never_end_warmup(payload: dict) -> None:
    payload["warmup_evidence"]["records"][0].update(status="running", forward_index_end=None)


def _change_order(payload: dict) -> None:
    """The first two points in the other order. The place in the run and the forward passes stay with the place."""
    for left, right in zip(_measured(payload, 0), _measured(payload, 1), strict=True):
        left["preparation"], right["preparation"] = right["preparation"], left["preparation"]
        samples = [[raw["benchmark_sample"] for raw in evidence["raw_fpms"]] for evidence in (left, right)]
        for first, second in zip(*samples, strict=True):
            first["forward_index"], second["forward_index"] = second["forward_index"], first["forward_index"]
            first["gpu_timing"]["iteration_index"], second["gpu_timing"]["iteration_index"] = (
                second["gpu_timing"]["iteration_index"],
                first["gpu_timing"]["iteration_index"],
            )
    payload["results"][:2] = payload["results"][1::-1]


def _nothing(payload: dict) -> None:
    pass


# What a second launch can differ in, as changes of a recorded file of version 2.
CHANGES = {
    "nothing": _nothing,
    "prompt": _change_prompt,
    "graph dispatch": _change_dispatch,
    "graph padding": _change_padding,
    "lost graph dispatch": _lose_dispatch,
    "preparation": _change_preparation,
    "warm-up prefix": _change_warmup_shape,
    "KV pool": _change_pool,
    "scheduling": _change_scheduling,
    "recurrent state": _change_recurrent_state,
    "warm-up that never ended": _never_end_warmup,
    "order": _change_order,
}


def _recorded(root: Path, phase: str, change: str = "nothing", *, clock: str = "gpu", **settings) -> _Cell:
    payload = _file(phase)
    CHANGES[change](payload)
    return _Cell(root, launch_of(payload, clock=clock), **settings)


def _key(evidence: dict, benchmark_id: int = 1) -> str:
    return next(key for key, entry in evidence["points"].items() if entry["point"]["benchmark_id"] == benchmark_id)


# ---------------------------------------------------------------------------------------------------------------
# Two ranks with warmed contexts
# ---------------------------------------------------------------------------------------------------------------


def _two_ranks(root: Path, **settings) -> _Cell:
    limits = {"max_model_len": 512, "max_num_scheduled_tokens": 128, "max_num_running_reqs": 8}
    sizes = [1, 2, 4, 8, 16, 32]
    caps = {"decode_context_token_samples": 3, "decode_batch_size_samples": 2}
    parallel = {
        "data_parallel_size": 2,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "enable_expert_parallel": True,
    }
    snapshot = {
        "scheduler": {"max_num_batched_tokens": 128, "max_num_seqs": 8, "async_scheduling": True},
        "parallel": parallel,
        "attention": {"backend_resolved": None, "mla_prefill_backend_resolved": None},
        "quantization": {"method": None, "checkpoint_config": None, "quant_config_class": None},
        "kv_cache": {
            "cache_dtype": "bfloat16",
            "enable_prefix_caching": True,
            "groups": [{"type": "AttentionSpec", "dtype": "bfloat16"}],
        },
        "model": {
            "model": MODEL,
            "architectures": ["Qwen3MoeForCausalLM"],
            "dtype": "bfloat16",
            "has_expert_layers": True,
            "has_state_layers": False,
        },
        "graph": {
            "mode": "FULL_AND_PIECEWISE",
            "prefill_mode": "PIECEWISE",
            "decode_mode": "FULL",
            "max_capture_size": 32,
            "capture_sizes": sizes,
            "prefill_capture_sizes": sizes,
            "decode_capture_sizes": sizes,
            "resolution": "pre_resolution",
        },
        "speculative": None,
        "recurrent_state": {"initialization": "unchanged", "policy": None, "uniform_bound": None},
        "versions": {"vllm": VLLM_VERSION, "vllm_build_commit": "unknown", "python": "3.12.3"},
    }
    planning = {
        "limits": {**limits, "usable_blocks_without_watermark": 400, "usable_blocks_with_watermark": 400},
        "cache": _cache(16, True),
        "graphs": {"prefill_mode": "PIECEWISE", "decode_mode": "FULL", "prefill_sizes": sizes, "decode_sizes": sizes},
        "splits": None,
        "warmup": {"strategy": "shared_chains", "skip_reason": None},
    }

    def measure(point, rank, position, covered):
        assert covered
        batch, context = point["batch_size"], point["total_kv_read_tokens"]
        padded = min(size for size in sizes if size >= batch)
        first = 5 + 4 * position
        passes = [
            vllmbench_record.pass_record(
                start=1000.0 * (rank + 1) + first + index,
                end=1000.0 * (rank + 1) + first + index + 1.0,
                basis="inter_output" if index else "schedule_to_output",
                forward_index=first + index,
                scheduled={
                    "num_prefill_requests": 0,
                    "sum_prefill_tokens": 0,
                    "var_prefill_length": 0.0,
                    "sum_prefill_kv_tokens": 0,
                    "num_decode_requests": batch,
                    "sum_decode_kv_tokens": context + (index - 1) * batch,
                    "var_decode_kv_tokens": 0.0,
                },
                graph={
                    "mode": "FULL",
                    "unpadded_tokens": batch,
                    "padded_tokens": padded,
                    "paddings": padded - batch,
                },
            )
            for index in range(4)
        ]
        return {
            "passes": passes,
            # FAKE: the GPU time of a pass grows with the rank and with the point, the last steady pass is the slowest.
            "iterations": [(first + index, 2.0 + rank + position + index / 8) for index in range(4)],
            "planned_samples": 4,
            "prompts": vllmbench_record.prompt_evidence([[rank, position, slot] for slot in range(batch)]),
            "warmup_before": 1,
        }

    launch = _launch(
        _request("decode", {"caps": caps}, limits, ranks=2, experts=True),
        planning,
        snapshot=snapshot,
        limits=[{**limits, "num_gpu_blocks": 401 + rank} for rank in range(2)],
        records=[[_warmup_record("global", 0, 5, 0)] for _rank in range(2)],
        measure=measure,
    )
    return _Cell(root, launch, **settings)


# ---------------------------------------------------------------------------------------------------------------
# The measurement evidence of one launch
# ---------------------------------------------------------------------------------------------------------------

# Typed from the files: for each point the GPU time and the wall time in seconds, and the forward passes that it ran.
RECORDED = {
    "prefill": [
        (0.011571231842041016, 0.011891638860106468, [10]),
        (0.011455391883850098, 0.011782359797507524, [11]),
        (0.011715583801269532, 0.012031289748847485, [13]),
    ],
    "decode": [
        (0.0022098879814147947, 0.0021515488624572754, [5, 6]),
        (0.0025026559829711913, 0.002475388813763857, [7, 8]),
        (0.002736128091812134, 0.0026526949368417263, [9, 10]),
    ],
}
# The warm-up records of the prefill launch, and how many of them stand before each point.
WARMUP_RECORDS = {"prefill": (7, [6, 6, 7]), "decode": (1, [1, 1, 1])}


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_the_evidence_of_a_recorded_launch(phase, tmp_path):
    payload, cell = _file(phase), _recorded(tmp_path, phase)

    evidence = cell.measured()

    assert (evidence["status"], evidence["reasons"], evidence["schema_version"]) == ("recorded", [], 2)
    assert evidence["unobserved"] == NEVER_OBSERVED
    assert evidence["runtime_identity"] == {
        "0": {
            "limits": {
                "max_model_len": 1024,
                "max_num_scheduled_tokens": 256,
                "max_num_running_reqs": 16,
                "num_gpu_blocks": 2880,
            },
            "graph": {**payload["cudagraph"], "resolution": "pre_resolution"},
            "recurrent_state": {"initialization": "unchanged", "policy": None, "uniform_bound": None},
        }
    }
    assert evidence["scheduling"] == {"0": {"async_scheduling": phase == "decode"}}
    records, before = WARMUP_RECORDS[phase]
    assert evidence["warmup_evidence"] == {"0": {"status": "recorded", "records": records}}
    points = sorted(evidence["points"].values(), key=lambda entry: entry["point"]["benchmark_id"])
    for position, (entry, row) in enumerate(zip(points, payload["results"], strict=True)):
        measured = row["fpms"][0]["benchmark_measurement"]
        gpu_time, _wall_time, forward_index = RECORDED[phase][position]
        assert (entry["status"], entry["reasons"]) == ("recorded", [])
        # The time of the GPU stands under its own name and under no other.
        assert entry["gpu_time_seconds"] == gpu_time
        assert "wall_time_seconds" not in entry
        # The engine that wrote the file worked the same expected graph out.
        expected = ("expected_cudagraph_mode", "expected_capture_size", "padding_tokens")
        assert entry["regime"] == {key: row["point"][key] for key in expected}
        assert entry["kv_seed_regime"] == row["kv_seed_regime"]
        own = entry["ranks"]["0"]
        assert own["prompts"] == {
            "sha256": measured["prompts"]["sha256"],
            "requests": len(measured["prompts"]["requests"]),
        }
        assert own["preparation"] == {"completed_points_before": position, "warmup_records_before": before[position]}
        assert own["planned_samples"] == measured["expected_internal_samples"]
        assert own["forward_index"] == forward_index
        assert len(own["graphs"]) == len(own["samples"]) == len(forward_index)
    # A saved repeat plan holds the evidence and is compared with a new one.
    assert json.loads(json.dumps(evidence)) == evidence == cell.measured()


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_a_launch_on_the_host_clock_keeps_the_name_of_the_wall_time(phase, tmp_path):
    cell = _recorded(tmp_path, phase, clock="host")

    evidence = cell.measured()

    points = sorted(evidence["points"].values(), key=lambda entry: entry["point"]["benchmark_id"])
    assert [entry["wall_time_seconds"] for entry in points] == [wall for _gpu, wall, _forward in RECORDED[phase]]
    assert not any("gpu_time_seconds" in entry for entry in points)
    assert evidence["unobserved"] == sorted([*NEVER_OBSERVED, "gpu_execution_time"])
    # The shared evidence of such a cell has the names and the order that it had before there was another clock.
    shared = selfbench_evidence.measurement_evidence(cell.raw, cell.collection)
    assert list(next(iter(shared["points"].values()))) == [
        "point",
        "kv_seed_regime",
        "state",
        "state_method",
        "wall_time_seconds",
        "ranks",
        "reasons",
        "status",
    ]


def _digest(*texts: str) -> str:
    rolled = hashlib.sha256()
    for text in texts:
        rolled.update(text.encode())
    return rolled.hexdigest()


def _of(value) -> str:
    return _digest(json.dumps(value, sort_keys=True, separators=(",", ":")))


def test_each_rank_has_its_own_pool_prompts_and_history(tmp_path):
    cell = _two_ranks(tmp_path)

    evidence = cell.measured()

    assert [evidence["runtime_identity"][rank]["limits"]["num_gpu_blocks"] for rank in ("0", "1")] == [401, 402]
    assert evidence["scheduling"] == {rank: {"async_scheduling": True} for rank in ("0", "1")}
    first, second = sorted(evidence["points"].values(), key=lambda entry: entry["point"]["benchmark_id"])
    # The slowest rank gives the time: 2 ms, 1 ms more for rank 1, 1 ms more for the second point, and the upper
    # median of the three steady passes.
    assert [first["gpu_time_seconds"], second["gpu_time_seconds"]] == [0.00325, 0.00425]
    assert first["regime"] == {"expected_cudagraph_mode": "FULL", "expected_capture_size": 1, "padding_tokens": 0}
    assert second["regime"] == first["regime"]
    assert first["ranks"]["0"]["planned_samples"] == 4
    assert first["ranks"]["0"]["prompts"] != first["ranks"]["1"]["prompts"]
    for rank in ("0", "1"):
        # Before the first point stands the one warm-up record and no point, before the second one the first point.
        records = cell.launch.ends[int(rank)]["warmup_records"]
        assert first["ranks"][rank]["warmup_prefix_sha256"] == _digest(_of(records[0]))
        assert first["ranks"][rank]["execution_prefix_sha256"] == _digest()
        measured = {
            "point": first["point"],
            "state_method": "real_kv",
            "prompts": first["ranks"][rank]["prompts"],
            "preparation": {"completed_points_before": 0},
        }
        assert second["ranks"][rank]["execution_prefix_sha256"] == _digest(_of(measured))
        assert second["ranks"][rank]["warmup_prefix_sha256"] == first["ranks"][rank]["warmup_prefix_sha256"]


def test_the_readers_of_a_campaign_find_the_expected_graph_of_a_point(tmp_path):
    evidence = _recorded(tmp_path, "decode").measured()
    point = evidence["points"][_key(evidence, 3)]["point"]
    assert "expected_capture_size" not in point
    assert repeatability.point_regime(point, evidence) == {
        "expected_cudagraph_mode": "FULL",
        "expected_capture_size": 8,
        "padding_tokens": 0,
    }


def test_a_pass_without_a_reported_graph_leaves_its_point_unestablished(tmp_path):
    evidence = _recorded(tmp_path, "decode", "lost graph dispatch").measured()

    assert evidence["status"] == "unestablished"
    found = {entry["point"]["benchmark_id"]: entry for entry in evidence["points"].values()}
    assert found[1]["reasons"] == ["rank 0: per-sample CUDA graph dispatch is unavailable"]
    assert [found[number]["status"] for number in (1, 2, 3)] == ["unestablished", "recorded", "recorded"]
    assert "observed_per_call_graph_dispatch" in evidence["unobserved"]


def test_a_warmup_that_never_ended_leaves_every_point_behind_it_unestablished(tmp_path):
    evidence = _recorded(tmp_path, "decode", "warm-up that never ended").measured()

    assert evidence["status"] == "unestablished"
    for entry in evidence["points"].values():
        assert entry["reasons"] == ["rank 0: referenced warmup preparation is still running"]
        assert entry["ranks"]["0"]["warmup_prefix_sha256"] is None


def _records(payload: dict) -> list[dict]:
    return payload["warmup_evidence"]["records"]


def _append(payload: dict, *arguments, **changes) -> None:
    _records(payload).append(_warmup_record(*arguments, **changes))


def test_a_later_warmup_does_not_touch_the_points_before_it(tmp_path):
    # An eager replica after the last point, which the end of the run interrupted.
    payload = _file("decode")
    _append(payload, "eager_shape", 13, None, 3, status="running")
    cell = _Cell(tmp_path, launch_of(payload))

    evidence = cell.measured()

    assert evidence["status"] == "recorded"
    assert evidence["warmup_evidence"] == {"0": {"status": "recorded", "records": 2}}


FAILED_VALIDATION = {"status": "failed", "reason": "shape_mismatch"}


def _count(payload: dict, row: int, records: int) -> None:
    for evidence in _measured(payload, row):
        evidence["preparation"]["warmup_records_before"] = records


def _one_more_before_the_second_point(payload: dict, *arguments, **changes) -> None:
    """A second warm-up record, and one forward pass for it between the first point and the second one."""
    _append(payload, *arguments, **changes)
    for row in (1, 2):
        _count(payload, row, 2)
        for evidence in _measured(payload, row):
            for raw in evidence["raw_fpms"]:
                raw["benchmark_sample"]["forward_index"] += 1
                raw["benchmark_sample"]["gpu_timing"]["iteration_index"] += 1


@pytest.mark.parametrize(
    ("change", "text"),
    [
        (lambda payload: payload["warmup_evidence"].update(records={}), "invalid warmup_evidence records"),
        (lambda payload: _records(payload).append(None), "malformed warmup_evidence record"),
        (lambda payload: _records(payload)[0].update(kind="another"), "malformed warmup_evidence record"),
        (lambda payload: _records(payload)[0].update(status="passed"), "malformed warmup_evidence record"),
        (lambda payload: _records(payload)[0].update(validation=None), "malformed warmup_evidence record"),
        (lambda payload: _records(payload)[0]["validation"].update(status="x"), "malformed warmup_evidence record"),
        (lambda payload: _records(payload)[0].update(completed_points_before=True), "malformed warmup_evidence record"),
        (
            lambda payload: _records(payload)[0].update(observed_forward_count=None),
            "contradictory completion or forward",
        ),
        (
            lambda payload: _records(payload)[0].update(observed_forward_count=5.0),
            "contradictory completion or forward",
        ),
        (lambda payload: _records(payload)[0].update(forward_index_start=False), "contradictory completion or forward"),
        (lambda payload: _records(payload)[0].update(observed_forward_count=4), "contradictory completion or forward"),
        (lambda payload: _records(payload)[0].update(forward_index_end=-1), "contradictory completion or forward"),
        (lambda payload: _records(payload)[0].update(forward_index_end=None), "contradictory completion or forward"),
        (lambda payload: _records(payload)[0].update(status="running"), "contradictory completion or forward"),
        (lambda payload: _records(payload)[0].update(forward_index_start=None), "contradictory completion or forward"),
        (
            lambda payload: _records(payload)[0].update(validation=FAILED_VALIDATION),
            "contradictory completion or forward",
        ),
        (
            lambda payload: _records(payload)[0].update(status="failed", validation={"status": "passed"}),
            "contradictory completion or forward",
        ),
        (lambda payload: _append(payload, "eager_shape", 13, 14, 4), "impossible preparation order"),
        (lambda payload: _append(payload, "global", 13, 14, 3), "impossible preparation order"),
        (
            lambda payload: (
                _append(payload, "eager_shape", 13, 14, 3),
                _append(payload, "eager_shape", 12, 13, 3),
            ),
            "impossible preparation order",
        ),
        (
            lambda payload: (
                _append(payload, "eager_shape", 13, 14, 3),
                _append(payload, "eager_shape", 14, 15, 2),
            ),
            "impossible preparation order",
        ),
        (lambda payload: _count(payload, 0, 0), "warmup_records_before contradicts preparation order"),
        (lambda payload: _count(payload, 2, 2), "warmup_records_before contradicts preparation order"),
        (
            lambda payload: _append(payload, "eager_shape", 7, 8, 1),
            "warmup_records_before contradicts preparation order",
        ),
        (
            lambda payload: _records(payload)[0].update(forward_index_end=6, observed_forward_count=6),
            "recorded preparation ends after its measurement",
        ),
        (
            lambda payload: _records(payload)[0].update(
                status="running", forward_index_start=6, forward_index_end=None
            ),
            "recorded preparation ends after its measurement",
        ),
        (
            lambda payload: _one_more_before_the_second_point(payload, "eager_shape", 6, 7, 1),
            "recorded warmup preparation precedes its completed point count",
        ),
    ],
)
def test_warmup_records_that_contradict_the_run_are_refused(change, text, tmp_path):
    payload = _file("decode")
    change(payload)
    cell = _Cell(tmp_path, launch_of(payload))
    with pytest.raises(ValueError, match=f"^rank 0: .*{text}"):
        cell.measured()


def test_a_warmup_between_two_points_belongs_to_the_later_one(tmp_path):
    payload = _file("decode")
    _one_more_before_the_second_point(payload, "eager_shape", 7, 8, 1)
    before = _recorded(tmp_path / "before", "decode").measured()
    evidence = _Cell(tmp_path / "after", launch_of(payload)).measured()

    def prefixes(found):
        ordered = sorted(found["points"].values(), key=lambda entry: entry["point"]["benchmark_id"])
        return [entry["ranks"]["0"]["warmup_prefix_sha256"] for entry in ordered]

    assert evidence["status"] == "recorded"
    assert prefixes(evidence)[0] == prefixes(before)[0]
    assert prefixes(evidence)[1] == prefixes(evidence)[2] != prefixes(before)[1]


def test_a_shape_that_never_ran_is_a_warmup_without_a_start(tmp_path):
    # The end is the number of the next forward pass, so it does not stand before the point that ended just now.
    payload = _file("decode")
    failed = {"status": "failed", "validation": {"status": "failed", "reason": "decode_injection_failed"}}
    _one_more_before_the_second_point(payload, "eager_shape", None, 7, 1, **failed)
    assert _Cell(tmp_path, launch_of(payload)).measured()["status"] == "recorded"


@pytest.mark.parametrize(
    ("mode", "reasons", "status"),
    [(None, ["rank 0: effective async_scheduling is unreported"], "unestablished"), (True, [], "recorded")],
)
def test_a_scheduling_mode_that_is_not_reported_is_no_default(mode, reasons, status, tmp_path):
    payload = _file("decode")
    payload["engine"]["scheduler"]["async_scheduling"] = mode
    evidence = _Cell(tmp_path, launch_of(payload)).measured()
    assert (evidence["reasons"], evidence["status"]) == (reasons, status)
    assert evidence["scheduling"] == {"0": {"async_scheduling": mode}}


def _set_mode(rank: int, mode):
    def edit(payload: dict) -> None:
        if payload["engine"]["layout"]["dp_rank"] == rank:
            payload["engine"]["native"]["scheduler"]["async_scheduling"] = mode

    return edit


@pytest.mark.parametrize(
    ("mode", "text"),
    [("yes", "observed async_scheduling must be Boolean"), (False, "native ranks disagree on effective async_sch")],
)
def test_scheduling_modes_that_no_run_can_have_are_refused(mode, text, tmp_path):
    cell = _two_ranks(tmp_path, edit=_set_mode(1, mode))
    with pytest.raises(ValueError, match=text):
        cell.measured()


def test_a_rank_that_does_not_say_how_it_ended_is_refused(tmp_path):
    def cut(payload: dict) -> None:
        payload["engine"]["native"]["ranks"][1]["end"] = None

    cell = _two_ranks(tmp_path, edit=cut)
    with pytest.raises(ValueError, match="^rank 1: the result does not say how the rank ended its run$"):
        cell.measured()


@pytest.mark.parametrize("version", [1, 3, 2.0, True, "2", None])
def test_there_is_one_version_of_the_evidence(version, tmp_path):
    cell = _recorded(tmp_path, "decode")
    with pytest.raises(ValueError, match=r"^unsupported measurement evidence version .* version 2 only$"):
        cell.measured(evidence_version=version)
    with pytest.raises(ValueError, match="unsupported measurement evidence version"):
        vllm_evidence.execution_evidence(None, cell.cell, cell.raw, cell.collection, evidence_version=version)


# ---------------------------------------------------------------------------------------------------------------
# The comparison of two launches
# ---------------------------------------------------------------------------------------------------------------

CROSS = "cross-context execution history equivalence has not been established"
WARMUP_DIFFERS = "rank 0: observed warmup preparation differs"
LOST = [
    "candidate: rank 0: per-sample CUDA graph dispatch is unavailable",
    "rank 0: observed graph dispatch comparison is unestablished",
]
UNENDED = [
    "candidate: rank 0: referenced warmup preparation is still running",
    "rank 0: observed warmup comparison is unestablished",
]
# By the change of the second launch: the verdict of its first point for the same list of points, with the reasons.
SAME_LIST = {
    "nothing": ("comparable", []),
    "prompt": ("mismatch", ["rank 0: prompts differs"]),
    "graph dispatch": ("mismatch", ["rank 0: observed graph dispatch differs"]),
    "graph padding": ("mismatch", ["rank 0: observed graph dispatch differs"]),
    "lost graph dispatch": ("unestablished", LOST),
    "preparation": ("mismatch", ["measurement_protocol differs"]),
    "warm-up prefix": ("mismatch", [WARMUP_DIFFERS]),
    "KV pool": ("mismatch", ["runtime_identity differs"]),
    "scheduling": ("mismatch", ["rank 0: effective async_scheduling differs"]),
    "recurrent state": ("mismatch", ["runtime_identity differs"]),
    "warm-up that never ended": ("unestablished", UNENDED),
    "order": (
        "mismatch",
        [
            "rank 0: execution_prefix_sha256 differs",
            "rank 0: observed sample order differs",
            "rank 0: preparation differs",
        ],
    ),
}
# What of it belongs to the list of points and says nothing of a point of another list.
OF_THE_LIST = ("observed warmup", "execution_prefix_sha256", "sample order", "preparation differs")


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("change", CHANGES)
def test_what_a_second_launch_differs_in(change, phase, tmp_path):
    reference = _recorded(tmp_path / "source", phase).measured()
    candidate = _recorded(tmp_path / "repeat", phase, change, run_id="run-b").measured()
    key = _key(reference)

    found = vllm_evidence.compare_measurements(reference, candidate, point_key=key)

    status, reasons = SAME_LIST[change]
    assert (found["status"], found["identity_status"], found["reasons"]) == (status, status, reasons)
    assert found["context"] == "matched_native_sweep"
    lost = ["observed_per_call_graph_dispatch"] if change == "lost graph dispatch" else []
    assert found["unobserved"] == sorted([*NEVER_OBSERVED, *lost])

    # A point of another list: what ran before it belongs to the list, and nothing else does.
    found = vllm_evidence.compare_measurements(reference, candidate, point_key=key, same_context=False)
    if reasons and all(any(text in reason for text in OF_THE_LIST) for reason in reasons):
        status = "comparable"
    reasons = [reason for reason in reasons if not any(text in reason for text in OF_THE_LIST)]
    assert found["identity_status"] == status
    assert found["status"] == ("unestablished" if status == "comparable" else status)
    assert found["reasons"] == sorted([*reasons, CROSS])
    assert found["context"] == "cross_context_unproven"


def test_the_prompts_of_a_point_count_for_every_point_after_it(tmp_path):
    reference = _recorded(tmp_path / "source", "decode").measured()
    candidate = _recorded(tmp_path / "repeat", "decode", "prompt", run_id="run-b").measured()
    key = _key(reference, 2)
    found = vllm_evidence.compare_measurements(reference, candidate, point_key=key)
    assert found["reasons"] == ["rank 0: execution_prefix_sha256 differs"]
    found = vllm_evidence.compare_measurements(reference, candidate, point_key=key, same_context=False)
    assert (found["identity_status"], found["status"]) == ("comparable", "unestablished")


def test_two_orders_of_one_list_are_not_one_measurement(tmp_path):
    reference = _recorded(tmp_path / "source", "decode").measured()
    candidate = _recorded(tmp_path / "repeat", "decode", "order", run_id="run-b").measured()
    # The third point ran in its own place, with the same two points in another order before it.
    found = vllm_evidence.compare_measurements(reference, candidate, point_key=_key(reference, 3))
    assert found["reasons"] == ["rank 0: execution_prefix_sha256 differs"]


def test_a_graph_that_neither_launch_reported_is_not_an_equal_graph(tmp_path):
    evidence = [
        _recorded(tmp_path / run, "decode", "lost graph dispatch", run_id=run).measured() for run in ("run-a", "run-b")
    ]
    found = vllm_evidence.compare_measurements(*evidence, point_key=_key(evidence[0]))
    assert found["status"] == "unestablished"
    assert found["reasons"] == sorted([*LOST, LOST[0].replace("candidate", "reference")])


def test_the_difference_of_one_rank_is_a_difference_of_the_point(tmp_path):
    def edit(payload: dict) -> None:
        if payload["engine"]["layout"]["dp_rank"] == 1:
            payload["results"][0]["fpms"][0]["vllm"]["prompts"]["sha256"] = "b" * 64

    reference = _two_ranks(tmp_path / "source").measured()
    same = _two_ranks(tmp_path / "repeat", run_id="run-b").measured()
    other = _two_ranks(tmp_path / "other", run_id="run-c", edit=edit).measured()
    key = _key(reference)
    assert vllm_evidence.compare_measurements(reference, same, point_key=key)["status"] == "comparable"
    found = vllm_evidence.compare_measurements(reference, other, point_key=key)
    assert (found["status"], found["reasons"]) == ("mismatch", ["rank 1: prompts differs"])


def test_the_two_clocks_are_not_compared(tmp_path):
    reference = _recorded(tmp_path / "source", "decode").measured()
    candidate = _recorded(tmp_path / "repeat", "decode", clock="host", run_id="run-b").measured()
    found = vllm_evidence.compare_measurements(reference, candidate, point_key=_key(reference))
    assert (found["status"], found["reasons"]) == (
        "mismatch",
        ["measurement_metric differs", "measurement_protocol differs"],
    )
    assert "gpu_execution_time" in found["unobserved"]


def test_the_time_is_never_compared(tmp_path):
    def slower(payload: dict) -> None:
        for row in payload["results"]:
            fpm = row["fpms"][0]
            fpm["gpu_time"] *= 6
            fpm["vllm"]["elapsed_ms"] = [6 * value for value in fpm["vllm"]["elapsed_ms"]]
            for sample, elapsed_ms in zip(fpm["samples"], fpm["vllm"]["elapsed_ms"], strict=True):
                sample["gpu_time"] = elapsed_ms / 1000.0
            if row["point"]["point_type"] == "decode":
                # The admission pass is held to the interval around it.
                fpm["samples"][0]["gpu_time"] /= 6
                fpm["vllm"]["elapsed_ms"][0] /= 6
            fpm["gpu_time"] = fpm["samples"][-1]["gpu_time"]

    reference = _recorded(tmp_path / "source", "decode").measured()
    candidate = _recorded(tmp_path / "repeat", "decode", run_id="run-b", edit=slower).measured()
    key = _key(reference)
    times = [found["points"][key]["gpu_time_seconds"] for found in (reference, candidate)]
    assert times[1] == pytest.approx(6 * times[0])
    assert vllm_evidence.compare_measurements(reference, candidate, point_key=key)["status"] == "comparable"


@pytest.mark.parametrize("same_context", [True, False])
def test_missing_evidence_is_not_a_difference(same_context, tmp_path):
    evidence = _recorded(tmp_path, "decode").measured()
    for pair in ((evidence, {}), ({}, evidence), ({}, {})):
        found = vllm_evidence.compare_measurements(*pair, point_key=_key(evidence), same_context=same_context)
        assert found["status"] == found["identity_status"] == "unestablished"
        assert "point is missing from reference or candidate" in found["reasons"]
        if pair != ({}, {}):
            assert "rank 0: effective async_scheduling comparison is unestablished" in found["reasons"]


def test_a_scheduling_mode_that_one_launch_does_not_have_is_not_a_difference(tmp_path):
    reference = _recorded(tmp_path, "decode").measured()
    candidate = {**reference, "runtime_run_id": "run-b", "scheduling": {}}
    found = vllm_evidence.compare_measurements(reference, candidate, point_key=_key(reference))
    assert (found["status"], found["reasons"]) == (
        "unestablished",
        ["rank 0: effective async_scheduling comparison is unestablished"],
    )
    # The statement of what was compared names what the shared comparison does not hold.
    assert "KV pool" in found["scope"] and found["scope"].endswith("by the observations of its workers")


def test_one_launch_is_not_two(tmp_path):
    evidence = _recorded(tmp_path, "decode").measured()
    found = vllm_evidence.compare_measurements(evidence, evidence, point_key=_key(evidence))
    assert (found["status"], found["reasons"]) == ("mismatch", ["runtime_run_id is not an independent launch"])


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda entry: entry["regime"].update(expected_capture_size=2), "regime differs"),
        (lambda entry: entry["ranks"]["0"].update(planned_samples=4), "rank 0: planned_samples differs"),
        (lambda entry: entry["ranks"]["0"]["samples"].pop(), "rank 0: samples differs"),
        (lambda entry: entry["ranks"].pop("0"), "DP rank set differs"),
    ],
)
def test_the_other_differences_of_a_point(change, reason, tmp_path):
    reference = _recorded(tmp_path, "decode").measured()
    candidate = copy.deepcopy({**reference, "runtime_run_id": "run-b"})
    key = _key(reference)
    change(candidate["points"][key])
    before = copy.deepcopy((reference, candidate))
    found = vllm_evidence.compare_measurements(reference, candidate, point_key=key)
    assert (found["status"], found["reasons"]) == ("mismatch", [reason])
    assert (reference, candidate) == before


# ---------------------------------------------------------------------------------------------------------------
# The execution evidence
# ---------------------------------------------------------------------------------------------------------------


def _plan(**changes) -> SimpleNamespace:
    """What the execution evidence reads of a plan."""
    (config_sha256, *_) = execution_evidence._deployment_hashes({})
    options = SimpleNamespace(enforce_eager=False, vllm_max_model_len=0, gpu_memory_utilization=None, executor="k8s")
    values = {
        "sha256": PLAN_SHA256,
        "model_path": MODEL,
        "generator_config_sha256": config_sha256,
        "runtime_backend_version": VLLM_VERSION,
        "options": options,
        "fpm_profile": SimpleNamespace(model_revision=REVISION),
    }
    return SimpleNamespace(**{**values, **changes})


def _observe(cell: _Cell, *, workers: bool = True, edit=None) -> _Cell:
    """The files of the launch of ``cell``, and the FAKE observations of its workers."""
    (cell.folder.parent.parent / "generator-overrides.json").write_text("{}")
    for name in ("fpm_env.sh", "collector-runtime-env.sh"):
        (cell.folder / name).write_text("")
    (cell.folder / "generator-request.json").write_text(json.dumps({"ServiceConfig": {"model_path": MODEL}}))
    if not workers:
        return cell
    payload = selfbench_evidence.rank_results(cell.raw)[0][1]
    native, ranks = payload["engine"]["native"], payload["engine"]["layout"]["dp_size"]
    graph = {
        "mode": "VLLM_COMPILE",
        "cudagraph_mode": native["graph"]["mode"],
        "cudagraph_capture_sizes": native["graph"]["capture_sizes"],
        "max_cudagraph_capture_size": native["graph"]["max_capture_size"],
    }
    config = {
        "model_config": {
            "model": MODEL,
            "revision": REVISION,
            "dtype": "bfloat16",
            "quantization": None,
            "max_model_len": payload["engine"]["limits"]["context_length"],
            "enforce_eager": False,
        },
        "cache_config": {
            "cache_dtype": "bfloat16",
            "gpu_memory_utilization": 0.9,
            "enable_prefix_caching": payload["engine"]["kv_cache"]["prefix_cache"],
            "kv_cache_memory_bytes": None,
            "num_gpu_blocks_override": None,
        },
        "scheduler_config": {
            "max_num_batched_tokens": payload["engine"]["limits"]["max_num_batched_tokens"],
            "max_num_seqs": payload["engine"]["limits"]["max_num_seqs"],
            "async_scheduling": native["scheduler"]["async_scheduling"],
        },
        "parallel_config": {
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "data_parallel_size": ranks,
            "data_parallel_size_local": ranks,
            "data_parallel_external_lb": False,
            "enable_expert_parallel": native["parallel"]["enable_expert_parallel"],
            "enable_eplb": False,
            "decode_context_parallel_size": 1,
            "prefill_context_parallel_size": 1,
        },
        "kernel_config": {"moe_backend": "auto"},
        "compilation_config": graph,
        "quantization_config": None,
    }
    for rank in range(ranks):
        worker = {
            "schema_name": "aisimulate_fpm_runtime_execution",
            "schema_version": 1,
            "collector_provenance": json.loads((cell.pod / COLLECTOR_PROVENANCE_FILENAME).read_text()),
            "backend_version": VLLM_VERSION,
            "dp_rank": rank,
            "tp_rank": 0,
            "pp_rank": 0,
            "status": "observed",
            "attention_groups": [{"kv_cache_group_id": 0, "backend_class": "FAKE.Backend", "layer_names": ["layer.0"]}],
            "graph_config": copy.deepcopy(graph),
            "resolved_config": copy.deepcopy(config),
        }
        if edit is not None:
            edit(worker)
        (cell.pod / f"fpm-execution-worker-dp{rank}-tp0-pp0.json").write_text(json.dumps(worker))
    return cell


def _executed(cell: _Cell, plan=None, **settings) -> dict:
    return vllm_evidence.execution_evidence(plan or _plan(), cell.cell, cell.raw, cell.collection, **settings)


def _cell(kind: str, root: Path, **settings) -> _Cell:
    return _two_ranks(root, **settings) if kind == "two ranks" else _recorded(root, kind, **settings)


@pytest.mark.parametrize("kind", ["prefill", "decode", "two ranks"])
def test_the_execution_evidence_is_the_observation_of_the_workers(kind, tmp_path):
    cell = _observe(_cell(kind, tmp_path))

    evidence = _executed(cell)

    assert (evidence["status"], evidence["missing_evidence"], evidence["failures"]) == ("qualified", [], [])
    assert (evidence["source"], evidence["warnings"]) == ("worker_observations", [UNTESTED])
    # The reports compare the workers of two launches. An identity beside them would say that there are none.
    assert "identity" not in evidence
    ranks = len(cell.launch.facts)
    assert [worker["dp_rank"] for worker in evidence["observed_workers"]] == list(range(ranks))
    assert len(repeatability._worker_identity(evidence)) == ranks
    results = selfbench_evidence.rank_results(cell.raw)
    assert evidence["native_graph_config"] == [
        {
            "dp_rank": rank,
            "config": payload["engine"]["native"]["graph"],
            "source": execution_evidence.file_evidence(path),
        }
        for rank, (path, payload) in enumerate(results)
    ]
    assert evidence["per_point_dispatch"] == "observed"
    assert evidence["scheduling"]["status"] == "observed"
    basis = vllm_evidence.execution_evidence_basis(_plan())
    assert basis == {key: evidence[key] for key in ("source", "warnings")}


@pytest.mark.parametrize(("kind", "missing"), [("decode", "[(0, 0, 0)]"), ("two ranks", "[(0, 0, 0), (1, 0, 0)]")])
def test_a_cell_without_the_files_of_its_workers_is_incomplete(kind, missing, tmp_path):
    evidence = _executed(_observe(_cell(kind, tmp_path), workers=False))
    assert (evidence["status"], evidence["failures"]) == ("incomplete", [])
    assert evidence["missing_evidence"] == [f"worker execution observations missing for ranks {missing}"]


def test_the_gaps_of_the_measurement_evidence_hold_the_cell_back(tmp_path):
    evidence = _executed(_observe(_recorded(tmp_path, "decode", "lost graph dispatch")))
    assert evidence["status"] == "incomplete"
    assert evidence["missing_evidence"] == [
        "measurement evidence: rank 0: per-sample CUDA graph dispatch is unavailable"
    ]
    assert evidence["per_point_dispatch"] == "incomplete"


def test_the_workers_are_held_to_the_arguments_of_the_engine(tmp_path):
    evidence = _executed(_observe(_recorded(tmp_path, "decode", argv=("--max-num-seqs", "3"))))
    assert evidence["status"] == "failed"
    assert evidence["failures"] == ["runtime scheduler_config.max_num_seqs differs from generated --max-num-seqs"]


@pytest.mark.parametrize("rank", [0, 1])
def test_a_worker_with_another_scheduling_mode_than_its_scheduler_is_refused(rank, tmp_path):
    def edit(worker: dict) -> None:
        worker["resolved_config"]["scheduler_config"]["async_scheduling"] = worker["dp_rank"] != rank

    cell = _observe(_two_ranks(tmp_path), edit=edit)
    with pytest.raises(ValueError, match=f"^rank {rank}: native scheduler and workers disagree on async_scheduling$"):
        _executed(cell)


def test_a_release_that_was_tested_is_not_warned_about(tmp_path, monkeypatch):
    cell = _observe(_recorded(tmp_path, "decode"))
    monkeypatch.setattr(vllmbench_rules, "TESTED_RELEASES", ("0.34.0", VLLM_VERSION))
    assert _executed(cell)["warnings"] == []
    assert vllm_evidence.execution_evidence_basis(_plan())["warnings"] == []
    (warning,) = vllm_evidence.execution_evidence_basis(_plan(runtime_backend_version="0.36.0"))["warnings"]
    assert warning == (
        "vLLM 0.36.0 is not a release AISim's vLLM self-benchmark was tested with (tested: 0.34.0, 0.35.0); the rows "
        "carry that release"
    )
    assert vllm_evidence.execution_evidence_basis(_plan(runtime_backend_version=None))["warnings"] == []
