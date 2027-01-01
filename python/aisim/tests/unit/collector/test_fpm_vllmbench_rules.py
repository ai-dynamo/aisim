# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of ``runtime/vllmbench_rules.py``: the capabilities, the options, the fact rules, the engine
variables, the shape of ``engine.native`` and the rules of the protocol.

No vLLM and no GPU are involved. The engine blocks and results are FAKE: they have the shapes a pod writes, and
every time in them was typed in to exercise the checks and was never measured. The grid of a result is planned by
``vllmbench_grid`` from its inputs, as in a run.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from collector.fpm_forward import selfbench_api
from collector.fpm_forward.runtime import selfbench_artifact as artifact
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import vllmbench_grid as grid
from collector.fpm_forward.runtime import vllmbench_rules as rules
from collector.fpm_forward.runtime import vllmbench_timing as timing

pytestmark = pytest.mark.unit

RUNTIME = Path(rules.__file__).resolve().parent
RULES = rules.RULES
DENSE = rules.SKIP_DENSE_MODEL_CONTENT_INSENSITIVE
SIZES = [1, 2, 4, 8, 16, 32]
SMALL_CAPS = {
    "prefill_new_token_samples": 2,
    "prefill_cached_token_samples": 2,
    "prefill_batch_size_samples": 1,
    "decode_context_token_samples": 2,
    "decode_batch_size_samples": 2,
}
LAYOUT_SIZES = ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep")


# ---------------------------------------------------------------------------------------------------------------
# FAKE requests, engines and results
# ---------------------------------------------------------------------------------------------------------------


def put(document, path, value):
    """``document`` with ``value`` at the dotted ``path``. Missing blocks are made."""
    *blocks, last = path.split(".")
    for key in blocks:
        document = document.setdefault(key, {})
    document[last] = value


def vllm_request(*phases, experts=False, tp=1, dp=1, version="0.35.0", **fields):
    """A request for a vLLM cell. ``fields`` are dotted paths with ``__`` for the dot."""
    document = {
        "schema": contract.REQUEST_SCHEMA,
        "schema_version": contract.REQUEST_SCHEMA_VERSION,
        "run": {"cell_id": "fpm-fake", "plan_sha256": "a" * 64, "attempt_id": "attempt-0"},
        "target": {
            "backend": rules.BACKEND,
            "backend_version": version,
            "model": {
                "path": "/models/fake",
                "served_name": "fake/model",
                "revision": None,
                "has_expert_layers": experts,
            },
            "layout": {
                "tp": tp,
                "pp": 1,
                "dp": dp,
                "cp": 1,
                "moe_tp": 1,
                "moe_ep": tp * dp if experts else 1,
                "nodes": 1,
            },
        },
        "engine": {"kv_cache_dtype": "bfloat16"},
        "workload": {"phases": list(phases or ("decode",)), "points": {"caps": dict(SMALL_CAPS)}},
        "measurement": {"clock": "gpu"},
    }
    for path, value in fields.items():
        put(document, path.replace("__", "."), value)
    return document


def with_options(*phases, **options):
    return vllm_request(*phases, engine__options={"vllm": options})


def planning_block(strategy="none", skip_reason=None, *, aligned=False):
    manager = {
        "type": "FullAttentionManager",
        "block_tokens": 16,
        "cross_attention": False,
        "admission_cap": None,
        "ring_blocks": None,
        "mamba_mode": None,
        "checkpoint_blocks": 0,
        "speculative_blocks": 0,
        "state_role": None,
    }
    managers = [manager]
    if aligned:
        managers.append(manager | {"type": "MambaManager", "mamba_mode": "align", "block_tokens": 64})
    return {
        "limits": {
            "max_model_len": 512,
            "max_num_scheduled_tokens": 128,
            "max_num_running_reqs": 8,
            "usable_blocks_without_watermark": 400,
            "usable_blocks_with_watermark": 400,
        },
        "cache": {
            "block_tokens": 16,
            "hash_block_tokens": 16,
            "cache_block_tokens": 16,
            "prefix_caching": True,
            "lookahead_tokens": 0,
            "prefix_proof_tokens": 0,
            "minimum_tail_tokens": 0,
            "long_prefill_token_threshold": 0,
            "block_aligned_split": False,
            "managers": managers,
        },
        "graphs": {
            "prefill_mode": "PIECEWISE",
            "decode_mode": "FULL",
            "prefill_sizes": list(SIZES),
            "decode_sizes": list(SIZES),
        },
        "splits": None,
        "warmup": {"strategy": strategy, "skip_reason": skip_reason},
    }


def worker_answer(rank, worker):
    return {
        "dp_rank": rank,
        "worker_rank": worker,
        "tp_rank": worker,
        "pp_rank": 0,
        "pcp_rank": 0,
        "attention_backends": {"layers.0": "FLASH_ATTN"},
        "mla_prefill_backend": None,
        "cudagraph_mode_resolved": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes_resolved": list(SIZES),
        "capture_errors": {},
        "host": {"gpu_model": "FAKE GPU", "torch": "2.13.0", "cuda": "13.0"},
    }


def rank_end(reason):
    return {
        "timing": {
            "status": "complete" if reason is None else "unavailable",
            "reason": reason,
            "counters": None,
            "delivery_lag_steps": None,
            "flush": None,
        },
        "warmup_records": [],
        "kvwarm": {"stages": [], "points_real_kv": 0, "points_fake_fallback": 0, "points_gate_skipped": 0},
        "elapsed_seconds": 1.5,
    }


def native_block(document, planning=None, *, state_layers=False, reason=None, ended=True):
    request = contract.read_request(document)
    layout, experts = request["target"]["layout"], request["target"]["model"]["has_expert_layers"]
    enabled = reason is None
    return {
        "scheduler": {
            "max_num_batched_tokens": 128,
            "max_num_seqs": 8,
            "async_scheduling": True,
            "enable_chunked_prefill": True,
            "long_prefill_token_threshold": 0,
        },
        "parallel": {
            "data_parallel_size": layout["dp"],
            "tensor_parallel_size": layout["tp"],
            "pipeline_parallel_size": 1,
            "prefill_context_parallel_size": 1,
            "decode_context_parallel_size": 1,
            "enable_expert_parallel": layout["moe_ep"] > 1,
            "enable_eplb": False,
            "all2all_backend": None,
            "eplb_config": None,
        },
        "attention": {},
        "quantization": {},
        "kv_cache": {"cache_dtype": "bfloat16", "enable_prefix_caching": True, "groups": []},
        "model": {"model": "/models/fake", "has_expert_layers": experts, "has_state_layers": state_layers},
        "graph": {
            "mode": "FULL_AND_PIECEWISE",
            "prefill_mode": "PIECEWISE",
            "decode_mode": "FULL",
            "max_capture_size": 32,
            "capture_sizes": list(SIZES),
            "prefill_capture_sizes": list(SIZES),
            "decode_capture_sizes": [1, 2, 4, 8],
            "resolution": "pre_resolution",
        },
        "speculative": None,
        "recurrent_state": {"initialization": "unchanged", "policy": None, "uniform_bound": None},
        "versions": {"vllm": request["target"]["backend_version"], "vllm_build_commit": "fake", "python": "3.12.3"},
        "timing": {
            "requested": request["measurement"]["clock"],
            "enabled": enabled,
            "reason": reason,
            **(rules.TIMING_IDENTITY if enabled else dict.fromkeys(rules.TIMING_IDENTITY)),
        },
        "launcher": {"distributed_executor_backend": "mp"},
        "planning": copy.deepcopy(planning),
        "ranks": [
            {
                "dp_rank": rank,
                "limits": {
                    "max_model_len": 512,
                    "max_num_scheduled_tokens": 128,
                    "max_num_running_reqs": 8,
                    "num_gpu_blocks": 401 + rank,
                },
                "timing": {"enabled": enabled, "reason": reason},
                "end": rank_end(reason) if ended else None,
            }
            for rank in range(layout["dp"])
        ],
        "workers": [worker_answer(rank, worker) for rank in range(layout["dp"]) for worker in range(layout["tp"])],
        "unobserved_ranks": [],
    }


def engine_block(document, planning=None, **native):
    """The ``engine`` block of a run that resolved what ``document`` asks for."""
    request = contract.read_request(document)
    block = native_block(document, planning, **native)
    experts = block["model"]["has_expert_layers"]
    dp = block["parallel"]["data_parallel_size"]
    return {
        "name": rules.BACKEND,
        "version": request["target"]["backend_version"],
        "build": "fake",
        "argv": ["--model", "/models/fake"],
        "layout": rules.neutral_layout(block["parallel"], experts) | {"dp_size": dp},
        "limits": {
            "max_num_batched_tokens": 128,
            "max_num_seqs": 8,
            "context_length": 512,
            "max_kv_tokens": 401 * 16,
            "kv_block_tokens": 16,
            "scope": "common_minimum" if dp > 1 else "identical",
        },
        "graphs": {
            "prefill_token_sizes": block["graph"]["prefill_capture_sizes"],
            "decode_batch_sizes": block["graph"]["decode_capture_sizes"],
            "resolution": "configured",
        },
        "kv_cache": {
            "dtype": request["engine"]["kv_cache_dtype"],
            "stored_dtype": "bfloat16",
            "argument": "bfloat16",
            "prefix_cache": True,
        },
        "model": {"path": "/models/fake", "architectures": None, "dtype": "bfloat16", "has_expert_layers": experts},
        "host": {"gpu_model": "FAKE GPU", "gpu_count": len(block["workers"]), "torch": "2.13.0", "cuda": "13.0"},
        "native": block,
    }


def protocol_block(document, engine, planned):
    request, native = contract.read_request(document), engine["native"]
    model, gate, warmup = native["model"], native["timing"], native["planning"]["warmup"]
    phases = request["workload"]["phases"]
    source = rules.content_source(document, has_expert_layers=model["has_expert_layers"], strategy=warmup["strategy"])
    cached = any(p["point_type"] == "prefill" and p["total_kv_read_tokens"] for p in planned.points)
    warmed = any(
        p["point_type"] == "decode" and planned.covers(p["batch_size"], p["total_kv_read_tokens"])
        for p in planned.points
    )
    prefix = rules.prefill_prefix(document, has_state_layers=model["has_state_layers"]) if cached else None
    context = ("real" if warmed else "synthetic") if "decode" in phases else None
    block = {
        "content": {
            "source": source,
            "seed": request["content"]["seed"],
            "identity": "coordinate_rank_slot_v1",
            "token_range": {"vocab_size": 1000},
            "dataset": {"path": "/tmp/fake.json", "sha256": "b" * 64} if source == "dataset_text" else None,
        },
        "state": {
            "prefill_prefix": {
                "requested": request["state"]["prefill_prefix"],
                "resolved": prefix,
                "method": {"real": "real_prefix", "synthetic": "fake_prefix", None: None}[prefix],
                "reason": None,
            },
            "decode_context": {
                "requested": request["state"]["decode_context"],
                "resolved": context,
                "method": None if warmup["strategy"] == "none" else warmup["strategy"],
                "reason": warmup["skip_reason"],
            },
        },
        "timing": {
            "metric": "gpu_time" if gate["enabled"] else "wall_time",
            "clock": "gpu" if gate["enabled"] else "host",
            "requested": request["measurement"]["clock"],
            "status": "complete" if gate["enabled"] else "unavailable",
            "reason": gate["reason"],
        },
        "warmup": {"iterations": request["measurement"]["warmup_iterations"], "prompt_tokens": 256},
        "ranks": {"alignment": "barrier" if request["target"]["layout"]["dp"] > 1 else None},
    }
    if "prefill" in phases:
        block["prefill"] = {"samples": 1, "basis": "schedule_to_output"}
    if "decode" in phases:
        block["decode"] = {
            "raw_steps": 4,
            "kept_steps": [1, 2, 3],
            "reduction": "upper_median",
            "basis": "inter_output",
        }
    return block


def step_record(point, rank, raw, *, gpu):
    """A FAKE step record: ``raw`` passes, of which the first one admits a decode point."""
    kept = [0] if raw == 1 else list(range(1, raw))
    walls = [0.002 + 0.0001 * index for index in range(raw)]
    samples = [
        {
            "index": index,
            "wall_time": wall,
            "basis": "inter_output" if index else "schedule_to_output",
            "start": 100.0 + index,
            "end": 100.0 + index + wall,
            "graph": None,
        }
        | ({"gpu_time": wall / 2} if gpu else {})
        for index, wall in enumerate(walls)
    ]
    method = "upper_median" if len(kept) > 1 else "single_sample"
    wall = contract.estimate_value(method, [walls[index] for index in kept])
    published = wall / 2 if gpu else wall
    values = [walls[index] / 2 if gpu else walls[index] for index in kept]
    return {
        "counter_id": point["benchmark_id"],
        "dp_rank": rank,
        "wall_time": wall,
        "scheduled_requests": contract.expected_scheduled_requests(point),
        "estimate": {
            "method": method,
            "sample_indices": kept,
            "spread": contract.estimate_spread(values, published),
            "repeats": 0,
        },
        "samples": samples,
    } | ({"gpu_time": published} if gpu else {})


def rows_of(document, engine, planned):
    request, warmup = contract.read_request(document), engine["native"]["planning"]["warmup"]
    real_prefix = rules.prefill_prefix(document, has_state_layers=False) == "real"
    rows = []
    for planned_point in planned.points:
        point = copy.deepcopy(planned_point)
        raw, state, method, stamp = 1, "not_applicable", None, None
        if point["point_type"] == "decode":
            raw, state, method = 2, "synthetic", f"skip:{warmup['skip_reason']}"
            if warmup["strategy"] != "none":
                raw, state, method, stamp = 4, "real", "real_kv", "kvwarm_real_kv"
                assert planned.covers(point["batch_size"], point["total_kv_read_tokens"])
        elif point["total_kv_read_tokens"]:
            state, method, stamp = (
                ("real", "real_prefix", "prefill_real_seed")
                if real_prefix
                else ("synthetic", "fake_prefix", "prefill_fake_prefix")
            )
        point["sample_reasons"] = [*point["sample_reasons"], *([stamp] if stamp else [])]
        gpu = engine["native"]["timing"]["enabled"]
        records = {rank: step_record(point, rank, raw, gpu=gpu) for rank in range(request["target"]["layout"]["dp"])}
        rows.append({"point": point, "state": state, "state_method": method, "rank_fpms": records})
    return rows


def rank_results(document, engine, *, checks=None, **parts):
    """The rank results of one run from its parts, built and validated by the shared builder with ``RULES``."""
    text = contract.request_text(document)
    return [
        artifact.build_rank_result(
            rules=RULES,
            producer={"name": "aisim_vllmbench", "version": 2, "backend": rules.BACKEND, "variant": None},
            dp_rank=rank,
            request=document,
            request_sha256=contract.request_sha256(text),
            run_id="run-0001",
            started_at="2026-01-01T00:00:00Z",
            completed_at="2026-01-01T00:01:00Z",
            elapsed_seconds=60.0,
            environment=contract.environment_record({}, {}, RULES.measurement_env, RULES.environment_prefixes),
            checks=rules.fact_checks(document, engine) if checks is None else checks,
            engine=engine,
            **parts,
        )
        for rank in range(contract.read_request(document)["target"]["layout"]["dp"])
    ]


def complete_run(document, planning, *, change=None, partial=False, **native):
    """The rank results of a run of ``document``. ``change`` edits the engine and the protocol before the build."""
    assert contract.request_refusals(RULES.capabilities(document["target"]["backend_version"]), document) == []
    assert rules.option_problem(document) is None
    inputs = grid.grid_inputs(document, planning)
    planned = grid.plan(inputs)
    engine = engine_block(document, planning, **native)
    protocol = protocol_block(document, engine, planned)
    rows = [] if partial else rows_of(document, engine, planned)
    if change is not None:
        change(engine, protocol)
    return rank_results(
        document,
        engine,
        protocol=protocol,
        grid=RULES.grid(inputs),
        measurements=rows,
        stop_reason="timeout" if partial else None,
    )


POINTS_FILE = json.dumps(
    {
        "schema_version": 1,
        "prefill": [],
        "decode": [{"batch_size": 4, "total_kv_read_tokens": 5}, {"batch_size": 2, "total_kv_read_tokens": 100}],
    }
)
MANIFEST = {
    "source": "manifest",
    "manifest": POINTS_FILE,
    "sha256": contract.sha256_hex(POINTS_FILE.encode()),
    "caps": SMALL_CAPS,
}
RUNS = {
    "prefill": (vllm_request("prefill", state__prefill_prefix="real"), planning_block(), {}),
    "prefill, synthetic prefix": (vllm_request("prefill"), planning_block(), {}),
    "decode, dense": (vllm_request("decode"), planning_block(skip_reason=DENSE), {}),
    "decode, both phases": (vllm_request("prefill", "decode"), planning_block(skip_reason=DENSE), {}),
    "decode, two ranks, warmed": (vllm_request("decode", experts=True, dp=2), planning_block("shared_chains"), {}),
    "decode, state layers, warmed": (
        vllm_request("decode", state__decode_context="real"),
        planning_block("native_exact_context", aligned=True),
        {"state_layers": True},
    ),
    "decode, synthetic by request": (
        vllm_request("decode", state__decode_context="synthetic"),
        planning_block(skip_reason=rules.SKIP_FLAG_OFF),
        {},
    ),
    "decode, host clock": (
        vllm_request("decode", version="0.34.0", measurement__clock="auto"),
        planning_block(skip_reason=DENSE),
        {"reason": "vllm_version_below_0.35.0"},
    ),
    "decode, points file": (
        vllm_request("decode", workload__points=MANIFEST),
        planning_block(skip_reason=DENSE),
        {},
    ),
    "partial, no rows": (vllm_request("prefill"), planning_block(), {"partial": True, "ended": False}),
}


@pytest.mark.parametrize("name", RUNS)
def test_the_results_of_every_kind_of_run_pass_the_contract_with_these_rules(name):
    document, planning, run = RUNS[name]

    ranks = complete_run(document, planning, **run)

    for payload in ranks:
        contract.validate_result(payload, RULES)
        assert {row["verdict"] for row in payload["checks"]} == {"pass"}
        assert payload["grid"]["rules"] == {"name": "aisim_vllmbench_grid", "version": 1}
        assert payload["results"] or run.get("partial")
    contract.validate_rank_set(ranks, RULES)
    merged = artifact.build_merged_result(ranks, RULES)
    contract.validate_merged(merged, ranks, merged["files"], RULES)
    # A result is read again from its file.
    for payload in json.loads(json.dumps(ranks)):
        contract.validate_result(payload, RULES)


# ---------------------------------------------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------------------------------------------

# Every field with a rule: the values that are accepted and the values that are refused, with a part of the text.
FIELD_CASES = [
    ("run.stop_grace_seconds", [30], [(0, "gives a stopped engine 30 seconds"), (31, "31")]),
    ("target.model.revision", [None], [("main", "loads the checkpoint at the model path as it is")]),
    ("target.layout.pp", [1], [(2, "pipeline parallelism is not supported (target.layout.pp = 2)")]),
    ("target.layout.cp", [1], [(2, "context parallelism is not supported")]),
    ("target.layout.nodes", [1], [(2, "more than one node is not supported")]),
    ("target.layout.dp", [1], [(2, "not supported for a model without expert layers")]),
    ("engine.kv_cache_dtype", ["auto", "bfloat16", "fp8"], [("nvfp4", "are auto, bfloat16, fp8"), ("bf16", "bf16")]),
    (
        "engine.environment",
        [
            {},
            {"VLLM_BATCH_INVARIANT": "1"},
            {"VLLM_USE_NCCL_SYMM_MEM": "0"},
            {"VLLM_USE_NCCL_SYMM_MEM": "1"},
            {"VLLM_SSM_CONV_STATE_LAYOUT": "DS"},
        ],
        [
            ({"VLLM_USE_NCCL_SYMM_MEM": "yes"}, "engine.environment.VLLM_USE_NCCL_SYMM_MEM must be 0 or 1, got yes"),
            ({"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}, "declares VLLM_ENABLE_V1_MULTIPROCESSING"),
            ({"OTHER": "1"}, "declares OTHER: a vLLM cell declares"),
        ],
    ),
    ("engine.graphs.policy", ["engine", "explicit"], [("disabled", "leave --fpm-enforce-eager out")]),
    *(
        (f"workload.points.caps.{name}", [2, 64], [(1, f"workload.points.caps.{name} must be at least 2, got 1")])
        for name in (
            "prefill_new_token_samples",
            "prefill_cached_token_samples",
            "decode_context_token_samples",
            "decode_batch_size_samples",
        )
    ),
    ("workload.points.caps.prefill_batch_size_samples", [1, 3], []),
    ("workload.points.caps.decode_max_batch_size", [None, 1], []),
    ("workload.imbalanced", [False], [(True, "split evenly over its requests")]),
    ("content.source", ["auto", "seeded_token_ids", "dataset_text"], []),
    ("state.prefill_prefix", ["auto", "real", "synthetic"], []),
    ("state.decode_context", ["auto", "real", "synthetic"], []),
    ("measurement.clock", ["auto", "host", "gpu"], []),
    ("measurement.decode_repeats", [None, 1, 5], []),
    ("measurement.gc_policy", ["default", "freeze"], []),
    ("measurement.power_window_seconds", [None], [(2.0, "leave --fpm-measure-power out")]),
    ("measurement.point_timeout_seconds", [None], [(5, "are fixed in a vLLM run")]),
    ("measurement.on_point_failure", ["stop"], [("skip", "ends at the first point that fails")]),
    ("measurement.agreement.tolerance", [None], [(0.1, "has no agreement rule")]),
    ("measurement.agreement.max_repeats", [0], [(1, "has no agreement rule")]),
]


def request_with(field, value):
    document = vllm_request("prefill", "decode")
    put(document, field, value)
    return document


@pytest.mark.parametrize(("field", "accepted", "refused"), FIELD_CASES, ids=[case[0] for case in FIELD_CASES])
def test_every_row_of_the_table_accepts_and_refuses(field, accepted, refused):
    table = RULES.capabilities("0.35.0")

    for value in accepted:
        assert contract.request_refusals(table, request_with(field, value)) == [], value
    for value, text in refused:
        (refusal,) = contract.request_refusals(table, request_with(field, value))
        assert refusal["field"] == field
        assert text in refusal["message"]


def test_every_field_of_the_table_has_a_case_and_every_rule_that_can_refuse_has_a_text():
    table = RULES.capabilities("0.34.0")
    covered = {case[0] for case in FIELD_CASES if case[2]}
    assert set(table["fields"]) == covered | {"engine.options", "measurement.clock"}

    def without_text(rule, path):
        for one in rule if isinstance(rule, list) else [rule]:
            if one.keys() - {"when", "message"} and not one.get("message"):
                yield path
            for key, nested in one.get("keys", {}).items():
                yield from without_text(nested, f"{path}.{key}")

    for version in (None, "0.32.1", "0.35.0", "main"):
        table = RULES.capabilities(version)
        rows = {**table["fields"], **table["features"]}
        assert [path for name, rule in rows.items() for path in without_text(rule, name)] == []


def test_several_ranks_are_accepted_for_a_model_with_expert_layers():
    assert contract.request_refusals(RULES.capabilities("0.35.0"), vllm_request("decode", experts=True, dp=8)) == []


@pytest.mark.parametrize(
    ("version", "text"),
    [
        ("0.33.0", None),
        ("0.34.0", None),
        ("0.36.0rc1", None),
        ("0.35.0+cu130", None),
        ("1.0.0", None),
        ("0.32.1", "vLLM 0.32.1 is not supported: the self-benchmark needs vLLM 0.33.0 or later"),
        ("0.9", "vLLM 0.9 is not supported"),
        ("0.35.0-nightly", "target.backend_version = 0.35.0-nightly is not the version of a vLLM release"),
        ("main", "is not the version of a vLLM release"),
    ],
)
def test_the_release_row_stands_for_the_releases_below_the_floor_and_for_no_release(version, text):
    table = RULES.capabilities(version)
    refusals = contract.request_refusals(table, vllm_request("decode", version=version, measurement__clock="auto"))

    assert ("target.backend_version" in table["fields"]) == (text is not None)
    if text is None:
        assert refusals == []
    else:
        assert [refusal["field"] for refusal in refusals] == ["target.backend_version"]
        assert text in refusals[0]["message"]


@pytest.mark.parametrize(
    "version", ["0.33.0", "0.34.0", "0.35.0rc1", "0.35.0.dev3", "0.35.0", "0.35.0.post1", "0.35.1rc1"]
)
def test_the_gpu_clock_is_refused_exactly_where_vllm_does_not_time_iterations(version):
    table = RULES.capabilities(version)
    refusals = contract.request_refusals(table, vllm_request("decode", version=version))

    if timing.supports_gpu_timing(version):
        assert "measurement.clock" not in table["fields"]
        assert refusals == []
    else:
        assert [refusal["field"] for refusal in refusals] == ["measurement.clock"]
        assert "starts with release 0.35.0; ask for auto or host" in refusals[0]["message"]
    for clock in ("auto", "host"):
        document = vllm_request("decode", version=version, measurement__clock=clock)
        assert contract.request_refusals(table, document) == []


@pytest.mark.parametrize("version", [None, "", "main", "0.32.1", "0.33.0", "0.34.0", "0.35.0", "9.9.9"])
def test_the_table_is_one_for_every_version_and_a_copy_each_time(version):
    table = RULES.capabilities(version)
    contract.check_capabilities(table)
    assert table["backend"] == "vllm"
    assert json.loads(json.dumps(table)) == table
    table["fields"].clear()
    table["features"]["points_file"]["values"].append("changed")
    assert RULES.capabilities(version)["fields"]
    assert RULES.capabilities(version)["features"]["points_file"]["values"] == [None]


def test_without_a_version_no_row_depends_on_one():
    assert not {"target.backend_version", "measurement.clock"} & set(RULES.capabilities(None)["fields"])


@pytest.mark.parametrize(
    ("feature", "accepted", "refused"),
    [
        ("speculative_decoding", [False, None], [(True, "speculative decoding is not supported")]),
        (
            "points_file",
            [None],
            [("prefill[0]: is wrong", "--fpm-benchmark-points-file cannot run on vLLM: prefill[0]")],
        ),
        (
            "campaign_reader",
            [selfbench_api.READER_ONBOARD, selfbench_api.READER_REPEATABILITY],
            [(selfbench_api.READER_READINESS, "the readiness reader of a collected campaign does not read")],
        ),
        ("worker_observation", [True], [(False, "the observation of its workers")]),
        ("cpu_observation", [True], [(False, "the CPUs of its processes")]),
    ],
)
def test_every_feature_accepts_and_refuses(feature, accepted, refused):
    table = RULES.capabilities("0.35.0")
    for value in accepted:
        assert contract.capability_refusal(table, feature, value) is None
    for value, text in refused:
        assert text in contract.capability_refusal(table, feature, value)
    assert len(table["features"]) == 5


def test_the_points_file_row_shows_what_the_grid_module_says_of_a_file():
    table = RULES.capabilities("0.35.0")
    assert grid.manifest_refusal(POINTS_FILE, ["decode"]) is None
    found = grid.manifest_refusal(POINTS_FILE, ["prefill"])
    assert found and contract.capability_refusal(table, rules.FEATURE_POINTS_FILE, found).endswith(found)


# ---------------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------------

# Every option: the values that are accepted and those that are refused, by the table or by ``option_problem``.
OPTION_CASES = [
    ("context_length_auto_fit", [True, False], [1, "true"]),
    ("block_size", [1, 256], [0, -1, 1.5, True, "16"]),
    ("trust_remote_code", [True, False], [0, "yes"]),
    ("flashinfer_autotune", [False], [True, 0]),
    ("moe_backend", ["fake"], ["", 1, []]),
    ("reasoning_parser", ["fake"], ["", False]),
    ("compilation", [{}, {"mode": 3, "cudagraph_mode": "NONE"}], ["FULL", 3, [], {"backend": "x"}]),
    ("compilation.mode", [0, 1, 2, 3], [4, -1, True, "3"]),
    (
        "compilation.cudagraph_mode",
        ["NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"],
        ["full", 2],
    ),
    ("compilation.max_cudagraph_capture_size", [1, 512], [0, 1.5, True, "8"]),
    ("compilation.custom_ops", [[], ["fake::op"]], ["fake::op", [1], [""]]),
    ("compilation.pass_config", [{}, {"any": {"key": [1]}}], [[], "x", 1]),
    ("async_scheduling", [False], [True, 0]),
    ("observer", ["execution", "memory"], ["worker", True]),
    ("recurrent_state", ["native", "random", "hybrid_live"], ["real", False]),
    ("repeat_threshold_tokens", [0, 1_000_000], [-1, 0.5, True, "1"]),
    ("gc_freeze_interval_seconds", [1, 60.0], [0.5, 0, True, "60"]),
]


def option_request(path, value):
    document = with_options("decode")
    put(document["engine"]["options"]["vllm"], path, value)
    if path == "gc_freeze_interval_seconds":
        document["measurement"]["gc_policy"] = "freeze"
    return document


def option_refusals(document):
    """What refuses the options of a request: the texts of the table, then what ``option_problem`` says."""
    texts = [row["message"] for row in contract.request_refusals(RULES.capabilities("0.35.0"), document)]
    found = rules.option_problem(document)
    return [*texts, *([found] if found else [])]


@pytest.mark.parametrize(("path", "accepted", "refused"), OPTION_CASES, ids=[case[0] for case in OPTION_CASES])
def test_every_option_accepts_and_refuses(path, accepted, refused):
    for value in accepted:
        assert option_refusals(option_request(path, value)) == [], value
    for value in refused:
        texts = option_refusals(option_request(path, value))
        assert texts, value
        assert all(f"engine.options.vllm.{path}" in text for text in texts), texts


@pytest.mark.parametrize(("path", "value"), [("repeat_threshold_tokens", -1), ("gc_freeze_interval_seconds", 0.5)])
def test_a_number_out_of_its_range_is_refused_without_the_table(path, value):
    assert f"engine.options.vllm.{path} must be" in rules.option_problem(option_request(path, value))


def test_every_option_key_has_a_case_and_an_operator_may_set_two_of_them():
    nested = [f"compilation.{key}" for key in rules._COMPILATION]
    assert [case[0] for case in OPTION_CASES if case[0] not in nested] == list(rules.OPTIONS)
    assert [case[0] for case in OPTION_CASES if case[0] in nested] == nested
    assert rules.OPERATOR_OPTIONS == ("repeat_threshold_tokens", "gc_freeze_interval_seconds")
    assert set(rules.OPERATOR_OPTIONS) < set(rules.OPTIONS)


@pytest.mark.parametrize("path", [case[0] for case in OPTION_CASES if case[0] != "compilation"])
def test_null_stands_for_the_default_of_vllm(path):
    assert option_refusals(option_request(path, None)) == []


def test_a_null_compilation_object_is_refused_with_the_way_on():
    # A rule of the contract that names the keys of an object refuses null.
    (text,) = option_refusals(option_request("compilation", None))
    assert text == ("engine.options.vllm.compilation must be an object, got null; leave it out for vLLM's own settings")


def test_an_unknown_option_and_the_options_of_another_backend_are_refused_by_name():
    (text,) = option_refusals(option_request("eager", True))
    assert "engine.options.vllm does not accept the option eager: the options are context_length_auto_fit" in text
    (text,) = option_refusals(option_request("compilation.backend", "x"))
    assert "engine.options.vllm.compilation does not accept the key backend" in text
    (text,) = option_refusals(vllm_request("decode", engine__options={"sglang": {}}))
    assert text == "engine.options holds options of sglang: a vLLM cell takes those of vllm only"


@pytest.mark.parametrize(
    ("refused", "accepted", "text"),
    [
        (
            {"engine__graphs": {"prefill_token_sizes": [8, 16], "decode_batch_sizes": [8]}},
            {"engine__graphs": {"prefill_token_sizes": [8, 16], "decode_batch_sizes": [16, 8]}},
            "engine.graphs: prefill_token_sizes and decode_batch_sizes differ",
        ),
        (
            {
                "engine__graphs": {"decode_batch_sizes": [8]},
                "engine__options": {"vllm": {"compilation": {"max_cudagraph_capture_size": 8}}},
            },
            {"engine__options": {"vllm": {"compilation": {"max_cudagraph_capture_size": 8}}}},
            "cannot be given beside a list of sizes",
        ),
        (
            {
                "engine__limits": {"context_length": 512},
                "engine__options": {"vllm": {"context_length_auto_fit": True}},
            },
            {
                "engine__limits": {"context_length": 512},
                "engine__options": {"vllm": {"context_length_auto_fit": False}},
            },
            "cannot be given beside engine.limits.context_length",
        ),
        (
            {"engine__options": {"vllm": {"gc_freeze_interval_seconds": 30}}},
            {"engine__options": {"vllm": {"gc_freeze_interval_seconds": 30}}, "measurement__gc_policy": "freeze"},
            "is read only with measurement.gc_policy = freeze",
        ),
        (
            {"engine__options": {"vllm": {"recurrent_state": "hybrid_live"}}, "workload__phases": ["prefill"]},
            {"engine__options": {"vllm": {"recurrent_state": "native"}}, "workload__phases": ["prefill"]},
            "hybrid_live prepares decode contexts, and the request has no decode phase",
        ),
        (
            {"engine__options": {"vllm": {"recurrent_state": "random"}}, "workload__phases": ["prefill"]},
            {"engine__options": {"vllm": {"recurrent_state": "random"}}, "workload__phases": ["prefill", "decode"]},
            "random prepares decode contexts",
        ),
        (
            {"engine__options": {"vllm": {"recurrent_state": "random", "observer": "memory"}}},
            {"engine__options": {"vllm": {"recurrent_state": "hybrid_live", "observer": "memory"}}},
            "cannot be combined with engine.options.vllm.observer",
        ),
    ],
)
def test_the_rules_that_join_two_fields(refused, accepted, text):
    assert text in rules.option_problem(vllm_request("decode", **refused))
    assert rules.option_problem(vllm_request("decode", **accepted)) is None


def test_the_classes_of_the_observers_are_defined_in_the_files_the_collector_stages():
    assert set(rules.OBSERVERS) == {"execution", "memory"}
    for worker, scheduler in rules.OBSERVERS.values():
        for path in (worker, scheduler):
            module, name = path.split(".")
            tree = ast.parse((RUNTIME / f"{module}.py").read_text(encoding="utf-8"))
            assert name in {node.name for node in tree.body if isinstance(node, ast.ClassDef)}


# ---------------------------------------------------------------------------------------------------------------
# Model, content and state
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts"])
def test_expert_layers_are_found_on_a_mapping_and_on_an_object(key):
    for config in ({key: 8}, types.SimpleNamespace(**{key: 8})):
        assert rules.has_expert_layers(config)
        assert rules.has_expert_layers({}, config)
        assert rules.has_expert_layers(None, config)
    for config in ({key: 0}, {key: None}, {}, types.SimpleNamespace(**{key: 0}), types.SimpleNamespace(), None):
        assert not rules.has_expert_layers(config)
        assert not rules.has_expert_layers(config, config)


@pytest.mark.parametrize(
    ("phases", "source", "context", "experts", "state", "needed"),
    [
        (("prefill",), "auto", "auto", False, False, False),
        (("prefill",), "auto", "auto", False, True, False),
        (("prefill",), "auto", "auto", True, False, True),
        (("prefill",), "seeded_token_ids", "auto", True, False, False),
        (("prefill",), "dataset_text", "auto", False, False, True),
        (("decode",), "auto", "auto", False, False, False),
        (("decode",), "auto", "auto", False, True, True),
        (("decode",), "auto", "real", False, True, True),
        (("decode",), "auto", "synthetic", False, True, False),
        (("decode",), "auto", "synthetic", True, False, True),
        (("decode",), "seeded_token_ids", "synthetic", True, True, False),
        (("decode",), "dataset_text", "synthetic", False, False, True),
        (("prefill", "decode"), "seeded_token_ids", "auto", True, False, True),
    ],
)
def test_the_dataset_is_fetched_where_the_run_may_need_it(phases, source, context, experts, state, needed):
    document = vllm_request(*phases, content__source=source, state__decode_context=context)
    assert rules.dataset_needed(document, has_expert_layers=experts, has_state_layers=state) is needed


@pytest.mark.parametrize("experts", [False, True])
@pytest.mark.parametrize("strategy", grid.STRATEGIES)
def test_the_content_is_dataset_text_for_expert_layers_and_for_warmed_contexts(experts, strategy):
    expected = "dataset_text" if experts or strategy != "none" else "seeded_token_ids"
    assert rules.content_source(vllm_request(), has_expert_layers=experts, strategy=strategy) == expected
    for word in ("seeded_token_ids", "dataset_text"):
        document = vllm_request(content__source=word)
        assert rules.content_source(document, has_expert_layers=experts, strategy=strategy) == word


def test_a_run_that_uses_the_dataset_always_fetched_it():
    for experts in (False, True):
        for state in (False, True):
            for source in contract.CONTENT_SOURCES:
                for context in contract.STATE_REQUESTS:
                    document = vllm_request(content__source=source, state__decode_context=context)
                    # A context is warmed for a model with one of the two kinds of layer, unless it was refused.
                    warms = context != "synthetic" and (experts or state)
                    strategy = "shared_chains" if warms else "none"
                    if rules.content_source(document, has_expert_layers=experts, strategy=strategy) == "dataset_text":
                        assert rules.dataset_needed(document, has_expert_layers=experts, has_state_layers=state)


@pytest.mark.parametrize(
    ("word", "dp", "state", "expected"),
    [
        ("auto", 1, True, "real"),
        ("auto", 2, True, "synthetic"),
        ("auto", 1, False, "synthetic"),
        ("real", 2, False, "real"),
        ("synthetic", 1, True, "synthetic"),
    ],
)
def test_the_prefix_of_a_prefill_point(word, dp, state, expected):
    document = vllm_request("prefill", experts=True, dp=dp, state__prefill_prefix=word)
    assert rules.prefill_prefix(document, has_state_layers=state) == expected


@pytest.mark.parametrize(
    ("phases", "context", "source", "experts", "state", "text"),
    [
        (("decode",), "real", "auto", False, False, "state.decode_context = real is not supported"),
        (("decode",), "real", "auto", False, None, None),
        (("decode",), "real", "auto", False, True, None),
        (("decode",), "real", "auto", True, False, None),
        (("decode",), "real", "auto", True, None, None),
        (("prefill",), "real", "auto", False, False, None),
        (("decode",), "auto", "auto", False, False, None),
        (("decode",), "auto", "seeded_token_ids", True, False, "content.source = seeded_token_ids cannot give"),
        (("decode",), "auto", "seeded_token_ids", False, True, "content.source = seeded_token_ids cannot give"),
        (("decode",), "real", "seeded_token_ids", True, None, "content.source = seeded_token_ids cannot give"),
        (("decode",), "auto", "seeded_token_ids", False, False, None),
        (("decode",), "auto", "seeded_token_ids", False, None, None),
        (("decode",), "synthetic", "seeded_token_ids", True, True, None),
        (("prefill",), "auto", "seeded_token_ids", True, False, None),
    ],
)
def test_the_state_and_the_content_of_a_request_against_its_model(phases, context, source, experts, state, text):
    document = vllm_request(*phases, state__decode_context=context, content__source=source)
    found = rules.state_problem(document, has_expert_layers=experts, has_state_layers=state)
    assert found is None if text is None else text in found


# ---------------------------------------------------------------------------------------------------------------
# Layout and graphs
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tp", "dp", "expert_parallel", "experts", "moe_tp", "moe_ep"),
    [
        (1, 1, False, False, 1, 1),
        (4, 1, False, False, 1, 1),
        (4, 1, True, False, 1, 1),
        (4, 1, False, True, 4, 1),
        (4, 1, True, True, 1, 4),
        (1, 4, True, True, 1, 4),
        (2, 4, True, True, 1, 8),
    ],
)
def test_the_neutral_layout(tp, dp, expert_parallel, experts, moe_tp, moe_ep):
    parallel = {
        "tensor_parallel_size": tp,
        "pipeline_parallel_size": 1,
        "data_parallel_size": dp,
        "prefill_context_parallel_size": 7,
        "decode_context_parallel_size": 2,
        "enable_expert_parallel": expert_parallel,
    }
    found = rules.neutral_layout(parallel, experts)
    assert found == {"tp": tp, "pp": 1, "dp": dp, "cp": 2, "moe_tp": moe_tp, "moe_ep": moe_ep}
    for value in (0, None, True, "1"):
        with pytest.raises(ValueError, match=r"^parallel\.tensor_parallel_size must be a whole number"):
            rules.neutral_layout(parallel | {"tensor_parallel_size": value}, experts)


@pytest.mark.parametrize(
    ("phase", "size", "expected"),
    [
        ("prefill", 1, ("PIECEWISE", 1, 0)),
        ("prefill", 17, ("PIECEWISE", 32, 15)),
        ("prefill", 33, ("NONE", None, None)),
        ("decode", 5, ("FULL", 8, 3)),
        ("decode", 8, ("FULL", 8, 0)),
        ("decode", 9, ("NONE", None, None)),
    ],
)
def test_the_expected_graph_of_a_point(phase, size, expected):
    graph = native_block(vllm_request())["graph"]
    # The other size of the point is one that has a graph, so that a mix-up of the two shows.
    point = {"point_type": phase, "batch_size": 2, "total_prefill_tokens": 2, "total_kv_read_tokens": 64}
    point["total_prefill_tokens" if phase == "prefill" else "batch_size"] = size
    keys = ("expected_cudagraph_mode", "expected_capture_size", "padding_tokens")

    assert rules.expected_graph(point, graph) == dict(zip(keys, expected, strict=True))
    without = graph | {f"{phase}_mode": "NONE"}
    assert rules.expected_graph(point, without) == dict(zip(keys, ("NONE", None, None), strict=True))
    with pytest.raises(ValueError, match="point_type must be one of"):
        rules.expected_graph(point | {"point_type": "agg"}, graph)


@pytest.mark.parametrize(
    ("mode", "decode_mode", "sizes", "limit", "kept"),
    [
        ("FULL_AND_PIECEWISE", "FULL", [1, 2, 8, 16], 6, [1, 2]),
        ("FULL_DECODE_ONLY", "FULL", [1, 2, 8, 16], 8, [1, 2, 8]),
        # One mode for every step: a batch of 3 to 6 requests is padded to the graph for 8 tokens.
        ("PIECEWISE", "PIECEWISE", [1, 2, 8, 16], 6, [1, 2, 8]),
        ("FULL", "FULL", [1, 2, 8, 16], 8, [1, 2, 8]),
        ("FULL", "FULL", [1, 2], 6, [1, 2]),
        ("NONE", "NONE", [], 6, []),
    ],
)
def test_the_decode_sizes_a_run_can_use(mode, decode_mode, sizes, limit, kept):
    graph = {"mode": mode, "decode_mode": decode_mode, "prefill_capture_sizes": [32], "decode_capture_sizes": sizes}
    assert rules.cut_decode_sizes(graph, limit) == graph | {"decode_capture_sizes": kept}
    assert graph["decode_capture_sizes"] is sizes


# ---------------------------------------------------------------------------------------------------------------
# Fact rules
# ---------------------------------------------------------------------------------------------------------------


def fact_rows(document, engine):
    rows = rules.fact_checks(document, engine)
    assert len({row["rule"] for row in rows}) == len(rows)
    for row in rows:
        keys = {"rule", "verdict", "requested", "resolved"} | ({"detail"} if row["verdict"] != "pass" else set())
        assert set(row) == keys
    assert json.loads(json.dumps(rows)) == rows
    return {row["rule"]: (row["verdict"], row["requested"], row["resolved"]) for row in rows}


ALL_FACTS = {
    "engine__limits": {"max_num_batched_tokens": 128, "max_num_seqs": 8, "context_length": 512},
    "engine__graphs": {"prefill_token_sizes": SIZES, "decode_batch_sizes": SIZES},
}


def test_a_run_that_resolved_what_was_asked_passes_every_rule():
    document = vllm_request("decode", **ALL_FACTS)
    engine = engine_block(document)
    rows = fact_rows(document, engine)
    assert list(rows) == [
        "release",
        "layout",
        "model.has_expert_layers",
        "kv_cache.argument",
        "kv_cache.prefix_cache",
        "limits.max_num_batched_tokens",
        "limits.max_num_seqs",
        "limits.context_length",
        "graphs.prefill_token_sizes",
        "graphs.decode_batch_sizes",
        "executor",
        "measurement.clock",
    ]
    assert {verdict for verdict, _requested, _resolved in rows.values()} == {"pass"}
    assert rows["layout"][1] == dict.fromkeys(LAYOUT_SIZES, 1)


@pytest.mark.parametrize(
    ("rule", "path", "value"),
    [
        ("release", "version", "0.35.1"),
        ("layout", "layout.tp", 2),
        ("layout", "layout.moe_ep", 2),
        ("model.has_expert_layers", "model.has_expert_layers", True),
        ("kv_cache.argument", "kv_cache.argument", "fp8"),
        ("kv_cache.argument", "kv_cache.argument", None),
        ("kv_cache.prefix_cache", "kv_cache.prefix_cache", False),
        ("kv_cache.prefix_cache", "kv_cache.prefix_cache", 1),
        ("limits.max_num_batched_tokens", "limits.max_num_batched_tokens", 129),
        ("limits.max_num_seqs", "limits.max_num_seqs", 9),
        ("limits.context_length", "limits.context_length", None),
        ("executor", "native.launcher.distributed_executor_backend", "uni"),
        ("measurement.clock", "native.timing.enabled", False),
    ],
)
def test_a_resolved_value_that_differs_fails_its_own_rule_alone(rule, path, value):
    document = vllm_request("decode", engine__limits=ALL_FACTS["engine__limits"])
    engine = engine_block(document)
    put(engine, path, value)
    rows = fact_rows(document, engine)
    assert {name for name, row in rows.items() if row[0] != "pass"} == {rule}
    assert rows[rule][0] == "fail"


def test_a_model_without_the_expert_layers_of_its_cell_fails():
    document = vllm_request("decode", experts=True)
    engine = engine_block(document)
    engine["model"]["has_expert_layers"] = False
    assert fact_rows(document, engine)["model.has_expert_layers"] == ("fail", True, False)


@pytest.mark.parametrize("key", ["max_num_batched_tokens", "max_num_seqs", "context_length"])
def test_a_lower_limit_is_adjusted_and_a_limit_that_was_not_asked_for_has_no_row(key):
    document = vllm_request("decode", engine__limits={key: 100_000})
    rows = fact_rows(document, engine_block(document))
    assert rows[f"limits.{key}"][0] == "adjusted"
    assert [name for name in rows if name.startswith("limits.")] == [f"limits.{key}"]


def test_the_label_auto_has_no_argument_row():
    document = vllm_request("decode", engine__kv_cache_dtype="auto")
    assert "kv_cache.argument" not in fact_rows(document, engine_block(document))


@pytest.mark.parametrize("policy", ["engine", "explicit"])
@pytest.mark.parametrize("key", ["prefill_token_sizes", "decode_batch_sizes"])
@pytest.mark.parametrize(
    ("sizes", "verdict"),
    [
        (SIZES, "pass"),
        ([*reversed(SIZES), 1], "pass"),
        ([*SIZES, 129, 256], "adjusted"),  # above the token budget of 128
        ([*SIZES, 128], "fail"),  # at the budget: vLLM keeps such a size
        ([*SIZES, 64, 256], "fail"),
        ([1, 2, 4], "fail"),
        ([1, 2, 64], "fail"),
    ],
)
def test_a_list_of_capture_sizes_is_held_under_every_policy(policy, key, sizes, verdict):
    document = vllm_request("decode", engine__graphs={"policy": policy, key: sizes})
    rows = fact_rows(document, engine_block(document))
    found = {name: row for name, row in rows.items() if name.startswith("graphs.")}
    assert found == {f"graphs.{key}": (verdict, sorted(set(sizes)), SIZES)}


@pytest.mark.parametrize("key", ["prefill_token_sizes", "decode_batch_sizes"])
@pytest.mark.parametrize(
    ("sizes", "captured", "verdict"),
    [
        ([1, 2, 4, 16], [1, 2, 4, 6, 16], "pass"),  # the decode graph for 16 is captured at the limit of 6
        ([1, 2, 4, 16, 256], [1, 2, 4, 6, 16], "adjusted"),
        ([1, 2, 4, 16], [1, 2, 4, 5, 16], "fail"),
        ([1, 2, 4, 16], [1, 2, 6, 16], "fail"),
        ([1, 2, 4], [1, 2, 4, 6], "fail"),  # no listed size is above the limit
    ],
)
def test_vllm_may_add_the_running_limit_to_a_list_that_goes_above_it(key, sizes, captured, verdict):
    document = vllm_request("decode", engine__graphs={key: sizes})
    engine = engine_block(document)
    engine["native"]["scheduler"]["max_num_seqs"] = 6
    engine["native"]["graph"]["capture_sizes"] = captured
    assert fact_rows(document, engine)[f"graphs.{key}"] == (verdict, sizes, captured)


@pytest.mark.parametrize(
    ("asked", "found", "verdict"),
    [(32, 32, "pass"), (33, 32, "adjusted"), (16, 32, "fail"), (32, 0, "fail"), (32, None, "fail"), (None, 32, None)],
)
def test_a_largest_capture_size_alone(asked, found, verdict):
    document = with_options("decode", compilation={"max_cudagraph_capture_size": asked})
    engine = engine_block(document)
    engine["native"]["graph"]["max_capture_size"] = found
    row = fact_rows(document, engine).get("graphs.max_capture_size")
    assert row == (None if verdict is None else (verdict, asked, found))


def test_the_scheduler_mode_has_a_row_only_when_the_option_switches_it_off():
    engine = engine_block(vllm_request())
    for found, verdict in ((False, "pass"), (True, "fail")):
        engine["native"]["scheduler"]["async_scheduling"] = found
        row = fact_rows(with_options("decode", async_scheduling=False), engine)["scheduler.async_scheduling"]
        assert row == (verdict, False, found)
        assert "scheduler.async_scheduling" not in fact_rows(vllm_request(), engine)


@pytest.mark.parametrize(
    ("asked", "enabled", "verdict"),
    [
        ("auto", True, "pass"),
        ("auto", False, "pass"),
        ("gpu", True, "pass"),
        ("gpu", False, "fail"),
        ("host", False, "pass"),
        ("host", True, "fail"),
    ],
)
def test_the_clock_of_a_run(asked, enabled, verdict):
    document = vllm_request("decode", measurement__clock=asked)
    engine = engine_block(document, reason=None if enabled else "gate:device_type")
    rows = {row["rule"]: row for row in rules.fact_checks(document, engine)}
    assert rows["measurement.clock"]["verdict"] == verdict
    assert rows["measurement.clock"]["resolved"] == ("gpu" if enabled else "host")
    if (asked, enabled) == ("gpu", False):
        assert rows["measurement.clock"]["detail"].endswith("gate:device_type")


def test_a_block_that_is_being_filled_gives_the_rows_it_has_values_for():
    document = vllm_request("decode", **ALL_FACTS)
    whole = engine_block(document)
    assert rules.fact_checks(document, {}) == []
    assert rules.fact_checks(document, {"native": {}, "limits": {}, "kv_cache": {}, "model": {}}) == []
    assert list(fact_rows(document, {"limits": {"max_num_seqs": 8}})) == ["limits.max_num_seqs"]
    assert list(fact_rows(document, {"native": {"launcher": whole["native"]["launcher"]}})) == ["executor"]
    # What preflight knows: the token budget is that of the scheduler configuration until the ranks report theirs.
    document["engine"]["graphs"]["decode_batch_sizes"] = [*SIZES, 256]
    native = {key: whole["native"][key] for key in ("graph", "scheduler")}
    assert fact_rows(document, {"native": native})["graphs.decode_batch_sizes"][0] == "adjusted"
    del native["scheduler"]
    assert fact_rows(document, {"native": native})["graphs.decode_batch_sizes"][0] == "fail"
    native["graph"] = {"capture_sizes": None}
    assert fact_rows(document, {"native": native})["graphs.decode_batch_sizes"][2] is None
    # An option whose resolved value is not known yet has no row either.
    document = with_options("decode", async_scheduling=False, compilation={"max_cudagraph_capture_size": 8})
    assert rules.fact_checks(document, {"native": {"scheduler": {"max_num_seqs": 8}, "graph": {}}}) == []


def test_the_rows_do_not_depend_on_what_a_run_learns_later():
    """The rows are made again whenever a result is built, and a result must hold the rows made from its block."""
    document = vllm_request("decode", experts=True, dp=2, **ALL_FACTS)
    early = engine_block(document, ended=False)
    late = engine_block(document, planning_block("shared_chains"))
    late["native"]["ranks"][0]["end"]["timing"].update(status="invalid", reason="fake")
    assert rules.fact_checks(document, early) == rules.fact_checks(document, late)


# ---------------------------------------------------------------------------------------------------------------
# Engine variables
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "harmless", "refused"),
    [
        ("VLLM_ENABLE_V1_MULTIPROCESSING", ["1"], ["0", "", "true"]),
        ("VLLM_BATCH_INVARIANT", ["0", ""], ["1", "true"]),
        ("VLLM_USE_NCCL_SYMM_MEM", ["0", "1"], ["", "2", "yes"]),
        ("VLLM_SSM_CONV_STATE_LAYOUT", ["SD", "DS", "other"], []),
    ],
)
def test_the_variables_of_the_pod(name, harmless, refused):
    for value in harmless:
        found = rules.engine_variable_checks({name: value, "VLLM_OTHER": "1"}, {})
        row = {"rule": f"environment.{name}", "verdict": "pass", "requested": None, "resolved": value}
        assert found == {"checks": [row], "reason": None, "messages": []}
        assert RULES.engine_variable_refusal(name, value, {}) is None
    for value in refused:
        found = rules.engine_variable_checks({name: value}, {})
        (row,), (text,) = found["checks"], found["messages"]
        assert (row["verdict"], row["resolved"], row["detail"]) == ("fail", value, text)
        assert found["reason"] == "undeclared_engine_environment"
        assert name in text
        assert RULES.engine_variable_refusal(name, value, {}) == text


def test_a_declared_variable():
    # Declaring it admits the one value that changes a step; the two others are held whether declared or not.
    found = rules.engine_variable_checks({"VLLM_BATCH_INVARIANT": "1"}, {"VLLM_BATCH_INVARIANT": "1"})
    assert (found["reason"], found["checks"][0]["requested"]) == (None, "1")
    # A declared variable is set by the pod after this check, so it need not be there yet.
    found = rules.engine_variable_checks({}, {"VLLM_BATCH_INVARIANT": "1"})
    assert found["checks"] == [
        {"rule": "environment.VLLM_BATCH_INVARIANT", "verdict": "pass", "requested": "1", "resolved": None}
    ]
    found = rules.engine_variable_checks({"VLLM_USE_NCCL_SYMM_MEM": "2"}, {"VLLM_USE_NCCL_SYMM_MEM": "1"})
    assert found["reason"] == "undeclared_engine_environment"
    assert rules.engine_variable_checks({}, {}) == {"checks": [], "reason": None, "messages": []}


def test_every_harmful_variable_is_named_and_a_name_or_value_without_a_rule_raises():
    live = {"VLLM_USE_NCCL_SYMM_MEM": "x", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    found = rules.engine_variable_checks(live, {})
    assert [row["rule"].split(".")[1] for row in found["checks"]] == [
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        "VLLM_USE_NCCL_SYMM_MEM",
    ]
    assert len(found["messages"]) == 2
    with pytest.raises(ValueError, match="is not a variable of"):
        RULES.engine_variable_refusal("VLLM_OTHER", "1", {})
    with pytest.raises(ValueError, match="must be text, got int"):
        rules.engine_variable_checks({"VLLM_BATCH_INVARIANT": 1}, {})


# ---------------------------------------------------------------------------------------------------------------
# The native block
# ---------------------------------------------------------------------------------------------------------------


GONE = object()


def edited(path, value):
    """A change of a native block: the value at a path of keys and indices, or ``GONE`` to take the entry away."""

    def change(block):
        *way, last = path
        for key in way:
            block = block[key]
        if value is GONE:
            del block[last]
        else:
            block[last] = value

    return change


def two_ranks(**native):
    document = vllm_request("decode", experts=True, tp=2, dp=2)
    return native_block(document, planning_block("shared_chains"), **native)


@pytest.mark.parametrize(
    ("change", "text"),
    [
        *((edited([key], GONE), "must have exactly the keys") for key in rules.NATIVE_KEYS),
        (edited(["cudagraph"], {}), 'differing: ["cudagraph"]'),
        *(
            (edited(["graph", key], GONE), f'graph: must have exactly its keys; missing ["{key}"]')
            for key in rules.GRAPH_KEYS
        ),
        (edited(["graph", "sizes"], []), 'unknown ["sizes"]'),
        (edited(["graph", "capture_sizes"], [0]), "graph.capture_sizes"),
        (edited(["graph", "capture_sizes"], None), "graph.capture_sizes: must be a list, got null"),
        (edited(["graph", "max_capture_size"], None), "graph.max_capture_size"),
        (edited(["graph", "max_capture_size"], -1), "graph.max_capture_size"),
        (edited(["graph", "mode"], None), "graph.mode"),
        (edited(["scheduler"], None), "scheduler: must be an object, got null"),
        (edited(["model", "has_state_layers"], None), "model.has_state_layers"),
        (edited(["timing", "requested"], "cuda-event"), "timing.requested: must be one of auto, gpu, host"),
        (edited(["timing", "requested"], []), "timing.requested: must be one of auto, gpu, host, got []"),
        (edited(["timing", "span"], None), "timing.span"),
        (edited(["timing", "scope"], "other"), "timing.scope"),
        (edited(["timing", "reason"], "why"), "timing.reason"),
        (edited(["timing", "enabled"], 1), "timing.enabled"),
        (
            edited(["timing", "status"], "complete"),
            'timing: must have exactly its keys; missing [], unknown ["status"]',
        ),
        (edited(["parallel", "data_parallel_size"], None), "parallel.data_parallel_size"),
        (
            edited(["ranks", 1], GONE),
            "ranks: must hold one entry for each data-parallel rank, in order: 2 ranks, got [0]",
        ),
        (edited(["ranks", 0, "dp_rank"], 1), "got [1, 1]"),
        (edited(["ranks", 0, "end"], GONE), 'ranks[0]: must have exactly its keys; missing ["end"]'),
        (edited(["ranks", 1, "end", "kvwarm"], GONE), 'ranks[1].end: must have exactly its keys; missing ["kvwarm"]'),
        (edited(["ranks", 1, "end", "timing"], None), "ranks[1].end.timing: must be an object"),
        (edited(["ranks", 1, "limits", "num_gpu_blocks"], 0), "ranks[1].limits.num_gpu_blocks"),
        (edited(["ranks", 1, "timing"], {"enabled": False, "reason": "gate:x"}), "exactly when every rank takes GPU"),
        (edited(["ranks", 1, "timing", "reason"], "gate:x"), "ranks[1].timing.reason"),
        (edited(["workers", 3], GONE), "workers: rank 1 has the workers [0] of 2 and is not named"),
        (edited(["workers"], []), "workers: rank 0 has the workers [] of 2"),
        (edited(["workers", 0, "worker_rank"], 1), "workers: rank 0 has the workers [1, 1] of 2"),
        (edited(["workers", 0, "dp_rank"], 2), "workers[0].dp_rank: is 2, outside the 2 ranks"),
        (edited(["workers", 0, "dp_rank"], 1), "workers[1]: must be sorted by dp_rank"),
        (edited(["unobserved_ranks"], [0]), "unobserved_ranks: names rank 0, whose 2 workers all answered"),
        (edited(["workers", 2, "dp_rank"], True), "workers[2].dp_rank: is true, outside"),
        (edited(["ranks", 0, "timing"], {"enabled": False, "reason": ""}), "ranks[0].timing.reason: must be a text"),
        (edited(["unobserved_ranks"], [2]), "unobserved_ranks: must name data-parallel ranks"),
        (edited(["unobserved_ranks"], [True]), "unobserved_ranks: must name data-parallel ranks"),
        (edited(["unobserved_ranks"], [1, 0]), "unobserved_ranks: must name data-parallel ranks"),
        (edited(["planning", "splits"], GONE), 'planning: must have exactly its keys; missing ["splits"]'),
        (
            edited(["planning", "workload"], {}),
            'planning: must have exactly its keys; missing [], unknown ["workload"]',
        ),
        (edited(["planning", "warmup"], None), "planning.warmup: must be an object, got null"),
        (edited(["planning", "warmup"], {}), "planning.warmup: must have exactly its keys"),
    ],
)
def test_a_native_block_of_another_shape_is_refused(change, text):
    block = two_ranks()
    RULES.validate_native(block)
    change(block)
    with pytest.raises(ValueError) as refused:
        RULES.validate_native(block)
    assert text in str(refused.value)


def test_what_a_run_may_not_know_yet_is_null():
    block = two_ranks(ended=False)
    block["planning"] = None
    RULES.validate_native(block)
    # One rank ended and the other did not.
    block["ranks"][1]["end"] = rank_end(None)
    RULES.validate_native(block)
    # A rank whose workers answered in part, or not at all, is named.
    for answers in (block["workers"][:3], block["workers"][:2]):
        RULES.validate_native(block | {"workers": answers, "unobserved_ranks": [1]})
    RULES.validate_native(block | {"workers": [], "unobserved_ranks": [0, 1]})


def test_an_engine_without_cuda_graphs_is_a_native_block():
    # No request may ask for it, but a compilation option can resolve to it, and the block must say so.
    block = two_ranks()
    block["graph"].update(mode="NONE", prefill_mode="NONE", decode_mode="NONE", max_capture_size=0)
    block["graph"].update(capture_sizes=[], prefill_capture_sizes=[], decode_capture_sizes=[])
    RULES.validate_native(block)


def test_a_run_on_the_host_clock_names_no_gpu_time():
    block = two_ranks(reason="vllm_version_below_0.35.0")
    RULES.validate_native(block)
    assert {block["timing"][key] for key in rules.TIMING_IDENTITY} == {None}
    block["timing"]["source"] = rules.TIMING_IDENTITY["source"]
    with pytest.raises(ValueError, match="timing.source: must be null"):
        RULES.validate_native(block)
    block["timing"].update(source=None, reason=None)
    with pytest.raises(ValueError, match="timing.reason: must be a text"):
        RULES.validate_native(block)
    # One rank without GPU timing puts the group on the host clock; the other rank keeps its own words.
    mixed = two_ranks(reason="rank 1: gpu_timing_unavailable")
    mixed["ranks"][0]["timing"] = {"enabled": True, "reason": None}
    RULES.validate_native(mixed)


@pytest.mark.parametrize("anything", [None, [], "native", 1])
def test_a_native_block_that_is_no_object_is_refused(anything):
    with pytest.raises(ValueError, match="must have exactly the keys scheduler, parallel"):
        RULES.validate_native(anything)


# ---------------------------------------------------------------------------------------------------------------
# Failed results
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("reason", ["dataset_empty", rules.REASON_ENGINE_ENDED_EARLY])
def test_a_run_that_failed_before_its_plan_is_a_result_with_nulls(dp, reason):
    document = vllm_request("decode", experts=True, dp=dp)
    engine = engine_block(document, ended=False)
    engine["native"].update(workers=[], unobserved_ranks=list(range(dp)))
    engine["host"] = dict.fromkeys(engine["host"])
    failure = {"point": None, "reason": reason, "detail": "fake", "engine_message": None}

    for payload in rank_results(document, engine, failure=failure):
        assert payload["status"] == "failed"
        assert payload["engine"]["native"]["planning"] is None
        contract.validate_result(payload, RULES)


def test_a_run_that_failed_at_a_point_keeps_what_its_ranks_said():
    document, planning = vllm_request("decode", experts=True, dp=2), planning_block("shared_chains")
    engine = engine_block(document, planning, ended=False)
    engine["native"]["ranks"][1]["end"] = rank_end(None)
    inputs = grid.grid_inputs(document, planning)
    planned = grid.plan(inputs)
    failure = {
        "point": planned.points[0],
        "reason": "cached_state_unavailable",
        "detail": "fake",
        "engine_message": None,
    }
    parts = {"protocol": protocol_block(document, engine, planned), "grid": RULES.grid(inputs), "failure": failure}
    ends = [payload["engine"]["native"]["ranks"][1]["end"] for payload in rank_results(document, engine, **parts)]
    assert ends == [rank_end(None)] * 2


def test_a_run_whose_facts_failed_is_a_result_with_its_rows():
    document = vllm_request("decode")
    engine = engine_block(document, ended=False)
    engine["layout"]["tp"] = 2
    checks = rules.fact_checks(document, engine)
    assert [row["rule"] for row in checks if row["verdict"] == "fail"] == ["layout"]
    failure = {"point": None, "reason": "resolved_facts_mismatch", "detail": "layout", "engine_message": None}
    (payload,) = rank_results(document, engine, checks=checks, failure=failure)
    contract.validate_result(payload, RULES)
    # The rows of a result are the ones these rules make from its block.
    payload["checks"][1]["resolved"]["tp"] = 1
    with pytest.raises(ValueError, match="result.checks: holds no row equal to"):
        contract.validate_result(payload, RULES)


def test_the_failure_reasons_are_words_of_the_backend():
    words = {name: value for name, value in vars(rules).items() if name.startswith("REASON_")}
    assert words == {
        "REASON_GPU_TIMING_INVALID": "vllm:gpu_timing_invalid",
        "REASON_GPU_TIMING_UNAVAILABLE": "vllm:gpu_timing_unavailable",
        "REASON_ENGINE_ENDED_EARLY": "vllm:engine_ended_early",
        "REASON_RANK_GRID_MISMATCH": "vllm:rank_grid_mismatch",
        "REASON_BENCHMARK_ABORTED": "vllm:benchmark_aborted",
        "REASON_NO_REPORT_BEFORE_LIMIT": "vllm:no_report_before_limit",
        "REASON_ENGINE_FACTS_UNREADABLE": "vllm:engine_facts_unreadable",
        "REASON_INJECTION_FAILED": "vllm:injection_failed",
        "REASON_STEP_RECORD_INVALID": "vllm:step_record_invalid",
    }
    assert {contract.exit_code("failed", reason) for reason in words.values()} == {contract.EXIT_FAILED}
    assert {value for name, value in vars(rules).items() if name.startswith("SKIP_")} == {
        "flag_off",
        "dense_model_content_insensitive",
        "prefix_caching_disabled",
        "hybrid_state_layers_unsupported",
        "random_state_manager_unresolved",
    }


# ---------------------------------------------------------------------------------------------------------------
# The protocol
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", RUNS)
def test_the_planning_of_every_kind_of_run_restates_the_facts_of_its_engine(name):
    document, planning, native = RUNS[name]
    native = {key: value for key, value in native.items() if key != "partial"}
    assert rules.planning_differences(engine_block(document, planning, **native)) == []


@pytest.mark.parametrize(
    ("path", "value", "text"),
    [
        ("limits.max_num_scheduled_tokens", 64, "limits.max_num_scheduled_tokens is 64 and engine.limits.max_num_ba"),
        ("limits.max_num_running_reqs", 4, "limits.max_num_running_reqs is 4 and engine.limits.max_num_seqs is 8"),
        ("limits.max_model_len", 256, "limits.max_model_len is 256 and engine.limits.context_length is 512"),
        ("limits.usable_blocks_with_watermark", 402, "is 402, and the lowest num_gpu_blocks of a rank is 401"),
        ("cache.block_tokens", 32, "cache.block_tokens is 32 and engine.limits.kv_block_tokens is 16"),
        ("cache.prefix_caching", False, "cache.prefix_caching is false and engine.native.kv_cache.enable_prefix_ca"),
        ("cache.long_prefill_token_threshold", 9, "is 9 and engine.native.scheduler.long_prefill_token_threshold is"),
        ("graphs.prefill_mode", "NONE", 'graphs.prefill_mode is "NONE" and engine.native.graph.prefill_mode is "P'),
        ("graphs.decode_mode", "NONE", 'graphs.decode_mode is "NONE" and engine.native.graph.decode_mode is "FULL"'),
        ("graphs.prefill_sizes", [1], "graphs.prefill_sizes is [1] and engine.native.graph.prefill_capture_sizes is"),
        ("graphs.decode_sizes", [1, 32], "graphs.decode_sizes is [1] and engine.native.graph.decode_capture_sizes is"),
    ],
)
def test_a_planning_fact_that_contradicts_the_engine_is_named(path, value, text):
    document, planning, native = RUNS["decode, two ranks, warmed"]
    engine = engine_block(document, planning, **native)
    put(engine, f"native.planning.{path}", value)
    first, *others = rules.planning_differences(engine)
    assert first.startswith(f"engine.native.planning.{path}") and text in first
    # A limit is restated by the common limits and by those of the ranks; the running limit cuts the decode sizes too.
    counts = {"max_num_scheduled_tokens": 1, "max_num_running_reqs": 2, "max_model_len": 1}
    assert len(others) == counts.get(path.partition(".")[2], 0)


WARMED = RUNS["decode, two ranks, warmed"]
STATE_WARMED = RUNS["decode, state layers, warmed"]
DENSE_DECODE = RUNS["decode, dense"]


def change_protocol(**changes):
    def change(engine, protocol):
        for path, value in changes.items():
            put(protocol, path.replace("__", "."), value)

    return change


@pytest.mark.parametrize(
    ("run", "change", "text"),
    [
        (WARMED, change_protocol(content__dataset=None), "content.dataset does not say which dataset"),
        (
            WARMED,
            change_protocol(content__source="seeded_token_ids", content__dataset=None),
            'and protocol.content.source is "seeded_token_ids"',
        ),
        (STATE_WARMED, change_protocol(content__source="seeded_token_ids"), "expert or recurrent-state layers"),
        (DENSE_DECODE, change_protocol(content__source="dataset_text"), "content.dataset does not say"),
        (
            DENSE_DECODE,
            change_protocol(state__decode_context__reason=None),
            'reason is null, and the plan says "dense_model_content_insensitive"',
        ),
        (DENSE_DECODE, change_protocol(state__decode_context__reason="flag_off"), 'reason is "flag_off", and the plan'),
        (WARMED, change_protocol(state__decode_context__reason="flag_off"), "the plan says null"),
    ],
)
def test_a_protocol_that_contradicts_its_run_is_refused_in_the_result(run, change, text):
    document, planning, native = run
    with pytest.raises(ValueError, match="result.protocol") as refused:
        complete_run(document, planning, change=change, **native)
    assert text in str(refused.value)


def protocol_parts(run):
    document, planning, native = run
    engine = engine_block(document, planning, **native)
    return document, engine, protocol_block(document, engine, grid.plan(grid.grid_inputs(document, planning)))


@pytest.mark.parametrize("name", RUNS)
def test_the_protocol_of_every_kind_of_run_is_accepted(name):
    document, planning, native = RUNS[name]
    native = {key: value for key, value in native.items() if key != "partial"}
    assert RULES.protocol_refusal(*protocol_parts((document, planning, native))) is None


def test_a_request_for_the_gpu_clock_must_have_got_it():
    document, engine, protocol = protocol_parts(DENSE_DECODE)
    for clock, status in (("host", "unavailable"), ("gpu", "invalid"), ("gpu", "unavailable")):
        protocol["timing"].update(clock=clock, status=status)
        refusal = RULES.protocol_refusal(document, engine, protocol)
        assert refusal.startswith("the request asks for the GPU clock")
        # The first rule comes first.
        assert refusal == RULES.protocol_refusal(
            document, engine, protocol | {"content": {"source": "dataset_text", "dataset": None}}
        )


@pytest.mark.parametrize("reason", [None, "gate:collect_stats"], ids=["gpu", "host"])
def test_the_clock_of_the_rows_is_the_clock_the_engine_reports(reason):
    document = vllm_request("decode", measurement__clock="auto")
    planning = planning_block(skip_reason=rules.SKIP_DENSE_MODEL_CONTENT_INSENSITIVE)
    _document, engine, protocol = protocol_parts((document, planning, {"reason": reason}))
    assert RULES.protocol_refusal(document, engine, protocol) is None
    other = {"clock": "host", "status": "unavailable"} if reason is None else {"clock": "gpu", "status": "complete"}
    for change in (other, {"reason": "gate:another"}, {"requested": "host"}):
        changed = protocol | {"timing": protocol["timing"] | change}
        assert "and engine.native.timing gives" in RULES.protocol_refusal(document, engine, changed)


def test_a_plan_that_warms_nothing_must_say_why():
    document, engine, protocol = protocol_parts(DENSE_DECODE)
    engine["native"]["planning"]["warmup"]["skip_reason"] = None
    protocol["state"]["decode_context"]["reason"] = None
    assert "the plan warms no decode context" in RULES.protocol_refusal(document, engine, protocol)
    # Nothing is held before there is a plan, and nothing for a run without a decode phase.
    engine["native"]["planning"] = None
    assert RULES.protocol_refusal(document, engine, protocol) is None
    assert RULES.protocol_refusal(*protocol_parts(RUNS["prefill"])) is None


def test_the_content_of_a_real_context_is_held_for_a_model_with_one_of_the_two_kinds_of_layer():
    document, engine, protocol = protocol_parts(DENSE_DECODE)
    protocol["state"]["decode_context"]["resolved"] = "real"
    assert RULES.protocol_refusal(document, engine, protocol) is None
    for key in ("has_expert_layers", "has_state_layers"):
        model = {"has_expert_layers": False, "has_state_layers": False, key: True}
        found = RULES.protocol_refusal(document, {"native": engine["native"] | {"model": model}}, protocol)
        assert "is built from dataset text" in found


def test_dataset_text_is_not_asked_of_a_model_with_experts_whose_context_is_synthetic():
    document = vllm_request(
        "decode", experts=True, content__source="seeded_token_ids", state__decode_context="synthetic"
    )
    run = (document, planning_block(skip_reason=rules.SKIP_FLAG_OFF), {})
    assert RULES.protocol_refusal(*protocol_parts(run)) is None
    complete_run(*run[:2])


# ---------------------------------------------------------------------------------------------------------------
# The object and the module
# ---------------------------------------------------------------------------------------------------------------


def test_the_rules_object_has_every_member_of_the_contract():
    assert (RULES.backend, RULES.name, RULES.version) == ("vllm", grid.RULES_NAME, grid.RULES_VERSION)
    assert RULES.environment_prefixes == ("VLLM_",)
    assert RULES.measurement_env == (
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        "VLLM_BATCH_INVARIANT",
        "VLLM_USE_NCCL_SYMM_MEM",
        "VLLM_SSM_CONV_STATE_LAYOUT",
    )
    members = {name for name, value in vars(contract.BackendRules).items() if callable(value)}
    # The point types are those of the shared base: the phases of the request.
    assert members - set(vars(type(RULES))) == {"point_types"}
    assert RULES.point_types(contract.read_request(vllm_request("prefill", "decode"))) == ["prefill", "decode"]


def test_the_numbers_of_a_step():
    request = contract.read_request(vllm_request())
    assert RULES.step_numbers("prefill", request) == {
        "raw_samples": 1,
        "kept_indices": [0],
        "method": "single_sample",
    }
    assert RULES.step_numbers("decode", request) is None
    with pytest.raises(ValueError, match="phase must be one of"):
        RULES.step_numbers("agg", request)


def test_the_grid_is_that_of_the_grid_module():
    inputs = grid.grid_inputs(vllm_request("decode"), planning_block(skip_reason=DENSE))
    assert RULES.grid(inputs) == grid.grid(inputs)
    assert RULES.grid(json.loads(json.dumps(inputs)))["digest"] == grid.plan(inputs).digest


def test_the_constants_other_modules_import():
    assert rules.MIN_SUPPORTED_RELEASE == (0, 33, 0)
    assert all(timing.parse_version(release) >= rules.MIN_SUPPORTED_RELEASE for release in rules.TESTED_RELEASES)
    assert rules.CLOCK_WORDS == {"auto": "auto", "gpu": "cuda-event", "host": "host"}
    assert set(rules.CLOCK_WORDS) == set(contract.CLOCKS)
    assert set(rules.CLOCK_WORDS.values()) == set(timing.TIMING_SOURCES)
    assert rules.TIMING_IDENTITY == {
        "source": "vllm_iteration_record",
        "scope": "model_step_cuda",
        "clock": "cuda_event",
        "span": "execute_model_start_to_sample_tokens_return",
    }
    assert rules.DEFAULT_REPEAT_THRESHOLD_TOKENS == 1_000_000
    assert rules.DEFAULT_GC_FREEZE_INTERVAL_SECONDS == 60.0


def test_a_message_shows_a_long_value_cut():
    text = rules.option_problem(with_options("decode", moe_backend=["x" * 1000]))
    assert text.endswith("... (1004 characters)")
    assert len(text) < 320


def test_the_module_loads_in_a_pod_without_vllm_torch_or_aisim(tmp_path):
    script = f"""
import importlib.abc, os, sys

REFUSED = {{"vllm", "torch", "numpy", "msgspec", "pydantic", "zmq", "aisim", "aisim_core", "collector"}}

class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in REFUSED:
            raise ImportError(f"refused in this test: {{name}}")
        return None

sys.meta_path.insert(0, Refuse())
sys.path.append({str(RUNTIME)!r})
before = dict(os.environ)
import vllmbench_rules
assert dict(os.environ) == before
own = sorted(name for name in sys.modules if name.startswith(("vllmbench_", "selfbench_")))
assert own == ["selfbench_contract", "selfbench_grid", "vllmbench_grid", "vllmbench_rules", "vllmbench_timing"], own
vllmbench_rules.contract.check_capabilities(vllmbench_rules.RULES.capabilities("0.35.0"))
print("imported")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, "imported\n", "")
    assert os.listdir(tmp_path) == []
