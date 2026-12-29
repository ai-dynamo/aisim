# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The expected statuses, point rules and decode sample follow ai-dynamo/dynamo (Apache-2.0,
# https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/instrumented_scheduler.py and
# worker_factory.py at b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""CPU-only checks of ``runtime/sglbench_artifact.py`` against AISim's real checkers.

No SGLang and no GPU are involved. Every time value in this file is FAKE: it was typed in to exercise the
result arithmetic and was never measured on an engine.

The checkers are used as shipped, not copied:

- the contract validator, ``selfbench_contract.validate_result``, ``validate_rank_set`` and ``validate_merged``
  with SGLang's rules, run on the files as they are read back from disk (``_contract``);
- the result check of the gate, the command ``check-results`` of ``runtime/selfbench_contract.py``, run in a
  subprocess (``_gate``);
- the host validator, ``collector.fpm_forward.native_artifact.validate_native_collection`` (``_validate``),
  which hands an SGLang cell to ``selfbench_host.validate_collection``. The tests under "Host" hold the
  files to it and to the publication step.

The folder of a collected cell that the host validator reads is written by ``_pod`` and ``_collected_cell``:
the provenance file of the pod, the request file and the record of the launch beside ``raw``, and the result
files. The request of a cell (``_request`` with ``cell``), its launch (``_launch``, the render of the SGLang
backend), the arguments in the ``engine`` block of its results (``_engine``) and the digest its results echo
all come from that one request, under one identity: the id of the cell, the plan ``FAKE_PLAN_SHA256`` and the
attempt ``attempt``.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest
from collector.fpm_forward import runner, selfbench_host
from collector.fpm_forward.capabilities import GENERIC_RUNTIME_TEMPLATE_ID
from collector.fpm_forward.database import aggregate_cell
from collector.fpm_forward.native_artifact import (
    _InvalidGlmMeasurement,
    select_native_measurements,
    validate_native_collection,
)
from collector.fpm_forward.runtime import selfbench_artifact as core_artifact
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_artifact as artifact
from collector.fpm_forward.runtime import sglbench_grid as grid
from collector.fpm_forward.runtime import sglbench_rules as rules
from collector.fpm_forward.selfbench_api import REQUEST_FILENAME, Infrastructure, Launch
from collector.fpm_forward.selfbench_registry import selfbench_backend

from aisim import fpm_contract
from aisim.fpm_contract import FpmLayout, fpm_benchmark_result_name

from .test_fpm_runner import _cell, _plan

pytestmark = pytest.mark.unit

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"

# Exit statuses of the gate's result check (selfbench_contract.py, ``check_results``).
GATE_ACCEPT, GATE_RANK_PENDING, GATE_MERGED_PENDING, GATE_INVALID = 0, 10, 11, 20

# The SGLang release of the FAKE pod, one of the two the launcher accepts. The collector records the installed
# release in the provenance file, and the engine block of every rank result names the release the run was on.
POD_SGLANG_VERSION = "0.5.23"
# What the FAKE pod of a cell records about its KV cache, by the KV-cache label of the cell: the argument SGLang
# resolves for the command of the cell (``auto`` for bfloat16, ``fp8_e4m3`` for fp8), and the text of the torch
# dtype the engine then builds its KV pool with for a model that loads in bfloat16. Typed here; no engine wrote
# these values. The third label is the one AISim infers for a checkpoint with an NVFP4 KV cache of its own,
# which no plan carries.
POD_KV_CACHE = {
    "bfloat16": {"kv_cache_dtype": "auto", "kv_cache_stored_dtype": "torch.bfloat16"},
    "fp8": {"kv_cache_dtype": "fp8_e4m3", "kv_cache_stored_dtype": "torch.float8_e4m3fn"},
    "nvfp4": {"kv_cache_dtype": "nvfp4", "kv_cache_stored_dtype": "torch.float4_e2m1fn_x2"},
}
# The warm-up record that the host validator makes of a decode cell whose contexts the FAKE run seeded through
# the radix cache. The record of a cell whose prompts are dataset text also names the dataset.
EXPECTED_KVWARM = {"enabled": True, "warm_eligible": True, "skip_reason": None, "method": "radix_cache_seed"}

FAKE_RUN_ID = "fake-run-1"
FAKE_GRID_DIGEST = "fake-grid-digest"
# The digests that the grid rules give the points of the FAKE run of each phase (``_points``), typed in from
# a run of the rules.
GRID_DIGESTS = {
    "prefill": "f32a83bc732a3186cac68288a48b91c67430acb591cd623bc1d9de293a793b18",
    "decode": "d131e0fb1ba1318aa103f417b53c342daea131ed60ad7141933984043ecd06d0",
}
FAKE_ELAPSED_SECONDS = 12.5
# The plan hash of the fixture: the request, the provenance file and the stand-in plan carry this one value.
FAKE_PLAN_SHA256 = "5" * 64
FAKE_ATTEMPT_ID = "attempt"
FAKE_STARTED_AT = "2026-11-14T10:00:00+00:00"
FAKE_COMPLETED_AT = "2026-11-14T10:00:13+00:00"
FAKE_OUTPUT_PATH = "/results/benchmark.json"
# What one rank of the FAKE engine reports, under SGLang's names (the keys of ``sglbench_grid.Limits``), and
# the three limits a request asks for, which that rank resolves.
FAKE_RANK_LIMITS = {
    "page_size": 1,
    "max_req_input_len": 16378,
    "max_total_num_tokens": 100000,
    "max_running_requests": 64,
    "max_prefill_tokens": 8192,
    "chunked_prefill_size": 8192,
    "decode_graph_sizes": [1, 2, 4],
    "prefill_graph_sizes": [],
}
FAKE_REQUESTED_LIMITS = {"max_num_batched_tokens": 8192, "max_num_seqs": 64, "context_length": 16384}
# A FAKE record of the dataset whose text the prompts of a run were made of: no such file exists and nothing
# was hashed.
FAKE_DATASET = {
    "path": "/fake-cache/fpm_datasets/fake_dataset.json",
    "sha256": "0123456789abcdef" * 4,
    "collection_pool": "conversation_sha256_even",
    "conversations": 1234,
}
PHASES = {"prefill": ["prefill"], "decode": ["decode"], "agg": ["prefill", "decode"]}


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------


def _gate(rank_paths, mode: str, *, start_rank: int = 0) -> subprocess.CompletedProcess:
    """Run the gate's result check on ``rank_paths``, as ``fpm_exec.sh`` starts it for a cell of version 4.

    -I and -S: the pod's Python has neither AISim nor this process's variables.
    """
    command = [sys.executable, "-I", "-S", "-B", str(RUNTIME / "selfbench_contract.py"), "check-results"]
    command += [str(start_rank), mode, str(contract.RESULT_SCHEMA_VERSION), *map(str, rank_paths)]
    return subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)


def _contract(rank_paths, merged_path=None) -> list[dict]:
    """Hold the files on disk to the contract validator with SGLang's rules. Returns the rank results.

    The files are read back as a reader gets them: the rank results as one run (``validate_rank_set``) and,
    with ``merged_path``, the merged file as theirs (``validate_merged``), with the digest and the size of
    every rank file taken from its bytes.
    """
    data = [Path(path).read_bytes() for path in rank_paths]
    payloads = [contract.load_json(raw.decode("utf-8")) for raw in data]
    contract.validate_rank_set(payloads, rules.RULES)
    if merged_path is not None:
        files = [contract.file_entry(str(path), raw) for path, raw in zip(rank_paths, data, strict=True)]
        merged = contract.load_json(Path(merged_path).read_text(encoding="utf-8"))
        contract.validate_merged(merged, payloads, files, rules.RULES)
    return payloads


def _point(phase: str, benchmark_id: int, batch: int, total_new: int, total_kv: int, reasons=()) -> dict:
    return {
        "point_type": phase,
        "benchmark_id": benchmark_id,
        "total_prefill_tokens": total_new,
        "total_kv_read_tokens": total_kv,
        "batch_size": batch,
        "sample_reasons": list(reasons),
    }


# The points of the FAKE run, typed in as the grid rules plan them from a points list that names their
# coordinates in this order (``_points_file``): the ids count from 1 within a phase, and every point of a list
# carries the stamp ``explicit``.
def _prefill_points() -> list[dict]:
    return [
        # 2 requests of 128 new and 64 cached tokens
        _point("prefill", 1, 2, 256, 128, ["explicit", "prefill_real_seed"]),
        _point("prefill", 2, 2, 256, 0, ["explicit"]),  # the same without cached tokens
        _point("prefill", 3, 1, 48, 32, ["explicit", "prefill_real_seed"]),  # one request, cached
        _point("prefill", 4, 4, 64, 0, ["explicit"]),  # four requests, not cached
    ]


def _decode_points() -> list[dict]:
    return [
        _point("decode", 1, 2, 0, 2048, ["explicit", "kvwarm_real_kv"]),  # 2 requests with 1024 past tokens each
        _point("decode", 2, 2, 0, 8, ["explicit", "kvwarm_real_kv"]),  # the 4-token minimum context
        _point("decode", 3, 3, 0, 300, ["explicit", "kvwarm_real_kv"]),  # 3 requests with 100 past tokens each
    ]


def _agg_points() -> list[dict]:
    return _prefill_points() + [{**point, "benchmark_id": point["benchmark_id"] + 4} for point in _decode_points()]


def _points(phase: str) -> list[dict]:
    return {"prefill": _prefill_points, "decode": _decode_points, "agg": _agg_points}[phase]()


# The states of the points above, written out by hand: real for a prefill point with cached tokens,
# not_applicable for one without, real for a decode point.
EXPECTED_STATES = {
    "prefill": ["real", "not_applicable", "real", "not_applicable"],
    "decode": ["real", "real", "real"],
}
# The regimes the host validator reads for the same points.
EXPECTED_REGIMES = {
    "prefill": ["real_prefix", "not_applicable", "real_prefix", "not_applicable"],
    "decode": ["real_kv", "real_kv", "real_kv"],
}


def _fake_wall_time(benchmark_id: int, rank: int) -> float:
    """FAKE seconds. Rank 0 is the slower rank on odd ids and rank 1 on even ids."""
    return 0.004 + 0.0007 * benchmark_id + (0.0003 if (benchmark_id + rank) % 2 else 0.0)


def _fake_decode_steps(benchmark_id: int, rank: int) -> list[float]:
    """FAKE seconds for six decode steps: a short first step, a short last step, unsorted kept steps."""
    base = _fake_wall_time(benchmark_id, rank)
    return [base * 0.5, base * 1.4, base * 1.2, base * 0.9, base, base * 0.3]


def _expected_wall_time(point: dict, rank: int) -> float:
    """The sample the result must carry, worked out without the module."""
    if point["point_type"] == "decode":
        # Decode steps 3 to 5 are the list items 2, 3 and 4; the upper median of three values is the middle one.
        return statistics.median_high(_fake_decode_steps(point["benchmark_id"], rank)[2:5])
    return _fake_wall_time(point["benchmark_id"], rank)


def _samples(point: dict, rank: int) -> list[dict]:
    """The raw samples of ``point`` on ``rank`` as a driver hands them over, with FAKE clock readings.

    The readings of a rank start at a base of its own: clocks of different scheduler processes are not
    comparable. A decode step starts where the step before it ended.
    """
    times = [_fake_wall_time(point["benchmark_id"], rank)]
    if point["point_type"] == "decode":
        times = _fake_decode_steps(point["benchmark_id"], rank)
    samples, clock = [], 1000.0 * (rank + 1) + point["benchmark_id"]
    for wall_time in times:
        samples.append({"wall_time": wall_time, "start": clock, "end": clock + wall_time})
        clock += wall_time
    return samples


def _fpm(point: dict, rank: int, **extra) -> dict:
    observed = contract.expected_scheduled_requests(point)
    return artifact.build_fpm(point, rank, _samples(point, rank), scheduled_requests=observed, extra=extra or None)


def _measurement(point: dict, dp: int) -> dict:
    return artifact.build_measurement(
        point, {rank: _fpm(point, rank, worker_id=f"fake-worker-{rank}") for rank in range(dp)}
    )


def _request(
    mode: str = "prefill", dp: int = 1, output_path: str = FAKE_OUTPUT_PATH, *, cell=None, experts: bool | None = None
) -> dict:
    """A request for an SGLang cell that SGLang's capability table accepts.

    One rank is a cell of a model without expert layers. More ranks are a cell of a model with them, its
    experts spread over the ranks; such a cell declares the input blocker and its prompts are dataset text.
    The points of every request are one points list, that of the points of the FAKE run of both phases
    (``_agg_points``), as the cells of a plan with a points file carry the text of that one file.

    With ``cell`` the request is that of the cell: it carries the id of the cell, its layout and its KV-cache
    label, and ``dp`` is not read. The model then has expert layers when the cell spreads them over more than
    one rank; ``experts`` says so for a cell that does not show it, such as a cell of a model with expert
    layers that runs them tensor-parallel. The plan and the attempt of every request are ``FAKE_PLAN_SHA256``
    and ``FAKE_ATTEMPT_ID``, which ``_pod`` writes into the provenance file.
    """
    cell_id, label = "cell-0001", "fp8"
    layout = {"tp": 1, "pp": 1, "dp": dp, "cp": 1, "moe_tp": 1, "moe_ep": dp, "nodes": 1}
    if cell is not None:
        cell_id, label = cell.cell_id, cell.kv_cache_dtype
        layout = {axis: getattr(cell.topology, axis) for axis in ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep")}
        layout["nodes"] = 1
    has_expert_layers = layout["moe_ep"] > 1 if experts is None else experts
    listed = _points_file(_agg_points())
    points = {"source": "manifest", "manifest": listed, "sha256": contract.sha256_hex(listed.encode("utf-8"))}
    document = {
        "schema": "aisim.selfbench.request",
        "schema_version": 1,
        "run": {
            "cell_id": cell_id,
            "plan_sha256": FAKE_PLAN_SHA256,
            "attempt_id": FAKE_ATTEMPT_ID,
            "output_path": output_path,
            "label": f"{cell_id}-node0",
        },
        "target": {
            "backend": "sglang",
            "backend_version": POD_SGLANG_VERSION,
            "model": {
                "path": "/models/fake",
                "served_name": "fake",
                "revision": None,
                "has_expert_layers": has_expert_layers,
            },
            "layout": layout,
        },
        "engine": {"kv_cache_dtype": label, "limits": dict(FAKE_REQUESTED_LIMITS)},
        "workload": {"phases": list(PHASES[mode]), "points": points},
    }
    if layout["dp"] > 1:
        document["engine"]["environment"] = {rules.INPUT_BLOCKER_VARIABLE: "1"}
    return document


def _launch(request: dict) -> Launch:
    """The launch of ``request`` as the SGLang backend renders it, placed in the layout that the request names.

    A launch description admits an output path in the results folder of a pod only
    (``aisim.fpm_contract.fpm_validate_benchmark_output_path``), and the FAKE pod of a test writes into a
    folder of the test. For the time of the render of such a request the results folder is the root of its
    output path, so the request is rendered as it is and nothing of the launch is rewritten afterwards.
    """
    layout = FpmLayout(**request["target"]["layout"])
    infrastructure = Infrastructure(staging_dir=runner.REMOTE_WORKDIR, layout=layout, executor="kubernetes")
    output_path = PurePosixPath(contract.read_request(request)["run"]["output_path"])
    with pytest.MonkeyPatch.context() as patched:
        if PurePosixPath(fpm_contract.FPM_RESULTS_DIR) not in output_path.parents:
            patched.setattr(fpm_contract, "FPM_RESULTS_DIR", output_path.anchor)
        return selfbench_backend("sglang").render(request, infrastructure)


def _engine_argv(request: dict) -> list[str]:
    """The arguments SGLang is started with for ``request``: those of its launch.

    A request of both phases has no launch, because a cell measures one phase. Its arguments are those of the
    launch of its first phase: the arguments of a launch are not made of the phase.
    """
    phases = request["workload"]["phases"]
    one_phase = request if len(phases) == 1 else {**request, "workload": {**request["workload"], "phases": phases[:1]}}
    return list(_launch(one_phase).engine_argv)


def _request_sha256(request: dict) -> str:
    """The digest of the bytes of the request file of ``request``, which every result of its run echoes."""
    return contract.request_sha256(contract.request_text(request))


def _engine(request: dict) -> dict:
    """The ``engine`` block of a run that resolved what ``request`` asks for, without the rank of its layout.

    The arguments are those of the launch of the request, and a limit the request sets is the limit the
    FAKE rank reports.
    """
    read = contract.read_request(request)
    layout, model, label = read["target"]["layout"], read["target"]["model"], read["engine"]["kv_cache_dtype"]
    limits = {
        key: default if read["engine"]["limits"][key] is None else read["engine"]["limits"][key]
        for key, default in FAKE_REQUESTED_LIMITS.items()
    }
    native = {
        "tp_size": layout["tp"] * layout["dp"],
        "attn_dp_size": layout["dp"],
        "moe": {"ep_size": layout["moe_ep"]} if model["has_expert_layers"] else None,
        "limits": FAKE_RANK_LIMITS
        | {
            # SGLang keeps a few tokens of the context for itself: 16378 of the 16384 of the default request.
            "max_req_input_len": limits["context_length"] - 6,
            "max_running_requests": limits["max_num_seqs"],
            "max_prefill_tokens": limits["max_num_batched_tokens"],
            "chunked_prefill_size": limits["max_num_batched_tokens"],
        },
    }
    return {
        "name": "sglang",
        "version": read["target"]["backend_version"],
        "build": {"FAKE": "typed into test_fpm_sglbench_artifact.py"},
        "argv": _engine_argv(request),
        "layout": rules.neutral_layout(native, model["has_expert_layers"]) | {"dp_size": layout["dp"]},
        "limits": limits | {"max_kv_tokens": 100000, "kv_block_tokens": 1, "scope": "identical"},
        "graphs": {"decode_batch_sizes": [1, 2, 4], "prefill_token_sizes": [], "resolution": "resolved"},
        "kv_cache": {
            "dtype": label,
            "stored_dtype": POD_KV_CACHE[label]["kv_cache_stored_dtype"],
            "argument": POD_KV_CACHE[label]["kv_cache_dtype"],
            "prefix_cache": True,
        },
        "model": {
            "path": model["path"],
            "architectures": ["FakeForCausalLM"],
            "dtype": "bfloat16",
            "has_expert_layers": model["has_expert_layers"],
        },
        "host": {"gpu_model": "FAKE GPU", "gpu_count": layout["tp"] * layout["dp"], "torch": None, "cuda": None},
        "native": native,
    }


def _protocol(request: dict, points: list[dict]) -> dict:
    """The ``protocol`` block of a run of ``request`` over ``points``, as the driver fills it."""
    text = request["target"]["model"]["has_expert_layers"]
    kinds = {"prefill_prefix": "prefill", "decode_context": "decode"}
    real = {
        kind: any(point["point_type"] == phase and artifact.point_state(point)[0] == "real" for point in points)
        for kind, phase in kinds.items()
    }
    state = {
        kind: {
            "requested": "auto",
            "resolved": "real" if real[kind] else None,
            "method": artifact.STATE_METHOD if real[kind] else None,
            "reason": None,
        }
        for kind in kinds
    }
    block = {
        "content": {
            "source": "dataset_text" if text else "seeded_token_ids",
            "seed": "0",
            "identity": "FAKE-content-identity",
            "token_range": [1000, 2000],
            "dataset": dict(FAKE_DATASET) if text else None,
        },
        "state": state,
        "timing": {
            "metric": "wall_time",
            "clock": "host",
            "requested": "host",
            "status": "unavailable",
            "reason": "FAKE: the scheduler's clock is the clock of the host",
        },
        "warmup": {"iterations": 5, "prompt_tokens": 256},
        "ranks": {"alignment": "engine_blocker" if request["target"]["layout"]["dp"] > 1 else None},
    }
    if "prefill" in request["workload"]["phases"]:
        block["prefill"] = {"samples": 1, "basis": artifact.SAMPLE_BASIS["prefill"]}
    if "decode" in request["workload"]["phases"]:
        block["decode"] = {
            "raw_steps": 6,
            "kept_steps": [2, 3, 4],
            "reduction": "upper_median",
            "basis": artifact.SAMPLE_BASIS["decode"],
        }
    return block


def _points_file(points: list[dict]) -> str:
    """The text of a points file that lists ``points`` in their order."""
    listed: dict = {"prefill": [], "decode": []}
    for point in points:
        row = {"batch_size": point["batch_size"], "total_kv_read_tokens": point["total_kv_read_tokens"]}
        if point["point_type"] == "prefill":
            row["total_prefill_tokens"] = point["total_prefill_tokens"]
        listed[point["point_type"]].append(row)
    return json.dumps({"schema_version": 3, **listed})


def _write_points_file(folder: Path) -> str:
    """Write the points file of the FAKE run of both phases into ``folder`` and return its path: the points
    file of a plan whose cells the FAKE pods measure with the points of ``_points``."""
    path = folder / "fake-run-points.json"
    path.write_text(_points_file(_agg_points()))
    return str(path)


def _run_points(request: dict) -> list[dict]:
    """The points a FAKE pod measures for ``request``: those the grid rules plan for it on the FAKE rank.

    For a request with a points list these are the points of the list for the phases of the request, which
    are the points of ``_points`` for the list of ``_points_file(_agg_points())``. For a request that
    generates its grid they are the generated grid.
    """
    listed = contract.read_request(request)["workload"]["points"]["manifest"]
    manifest = None if listed is None else grid.parse_points_manifest(listed)
    return rules.grid(rules.grid_inputs(request, _engine(request)["native"]["limits"], manifest))["points"]


def _grid(request: dict, points: list[dict], limits: dict) -> dict:
    """The ``grid`` block of a run of ``points`` under ``request`` on ranks that report ``limits``.

    Where the grid rules plan exactly ``points``, the block is what they return: for a request with a points
    list, from a list of ``points``; for a request that generates its grid, from the request alone. The host
    plans the same points from the inputs of such a block (``selfbench_host.hold_grid``).

    Every other run gets a block with a FAKE digest and FAKE inputs, for which no grid was planned: points
    that the rules refuse or number otherwise, and typed points under a request that generates its grid. The
    contract validator takes such a block, and the host refuses the cell that carries it.
    """
    read = contract.read_request(request)
    from_a_list = read["workload"]["points"]["source"] == contract.POINTS_MANIFEST
    try:
        manifest = grid.parse_points_manifest(_points_file(points)) if from_a_list else None
        planned = rules.grid(rules.grid_inputs(request, limits, manifest))
    except ValueError:
        planned = None
    if planned is not None and planned["points"] == points:
        return {key: value for key, value in planned.items() if key != "points"}
    return {
        "digest": FAKE_GRID_DIGEST,
        "source": read["workload"]["points"]["source"],
        "rules": {"name": rules.RULES_NAME, "version": rules.RULES_VERSION},
        "inputs": {"FAKE": "typed into test_fpm_sglbench_artifact.py"},
        "expected_points": len(points),
        "missing_phases": [],
        "excluded": [],
    }


def _elapsed_seconds(measured_seconds: float) -> float:
    """The time a FAKE run took whose FAKE times sum to ``measured_seconds``: ``FAKE_ELAPSED_SECONDS``, or the
    first of its tenfolds that holds them, as the run of a generated grid needs."""
    elapsed = FAKE_ELAPSED_SECONDS
    while elapsed < measured_seconds:
        elapsed *= 10
    return elapsed


def _build_kwargs(
    mode: str,
    points: list[dict],
    *,
    dp: int = 1,
    completed: int | None = None,
    output_path: str = FAKE_OUTPUT_PATH,
    cell=None,
    request: dict | None = None,
) -> dict:
    """The arguments of ``build_rank_artifact`` for rank 0 of a run of ``points``, of which ``completed`` ran.

    The run is that of ``request``, and without one that of ``_request`` for ``mode``, ``dp``, ``output_path``
    and ``cell``. The engine block, the checks, the protocol and the digest are those of that request. The run
    took the time of ``_elapsed_seconds``.
    """
    measured = points if completed is None else points[:completed]
    if request is None:
        request = _request(mode, dp, output_path, cell=cell)
    engine = _engine(request)
    slowest = sum(max(_expected_wall_time(point, rank) for rank in range(dp)) for point in measured)
    return {
        "dp_rank": 0,
        "request": request,
        "request_sha256": _request_sha256(request),
        "run_id": FAKE_RUN_ID,
        "started_at": FAKE_STARTED_AT,
        "completed_at": FAKE_COMPLETED_AT,
        "elapsed_seconds": _elapsed_seconds(slowest),
        "environment": {"retired_set": [], "engine": {}, "declared": dict(request["engine"].get("environment", {}))},
        "checks": rules.fact_checks(request, engine),
        "engine": engine,
        "protocol": _protocol(request, points),
        "grid": _grid(request, points, engine["native"]["limits"]),
        "measurements": [_measurement(point, dp) for point in measured],
        "diagnostics": [],
    }


def _rank_artifacts(
    mode: str,
    points: list[dict],
    *,
    dp: int = 1,
    completed: int | None = None,
    output_path: str = FAKE_OUTPUT_PATH,
    producer: dict | None = None,
    config: dict | None = None,
    kvwarm_dataset: dict | None = None,
    cell=None,
    request: dict | None = None,
    **extra,
) -> list[dict]:
    """The rank results of a run of ``points``: one per rank, built by the module.

    ``cell`` and ``request`` say whose run it is (``_build_kwargs``). ``extra`` replaces arguments of
    ``build_rank_artifact``. ``producer``, ``config`` and ``kvwarm_dataset`` name blocks of a rank file of
    another shape; this helper takes them and builds nothing from them.
    """
    kwargs = _build_kwargs(
        mode, points, dp=dp, completed=completed, output_path=output_path, cell=cell, request=request
    )
    kwargs = {**kwargs, **extra}
    kwargs.pop("dp_rank")
    return [artifact.build_rank_artifact(dp_rank=rank, **kwargs) for rank in range(dp)]


def _cell_documents(root: Path, request: dict) -> Launch:
    """Write the request file of ``request`` and the record of its launch into the cell folder ``root``, as the
    render of a cell does (``selfbench_host.write_cell_documents``). Returns the launch."""
    launch = _launch(request)
    selfbench_host.write_cell_documents(root, launch)
    return launch


def _pod(root: Path, cell, *, sglang_version: str = POD_SGLANG_VERSION, request: dict | None = None) -> Path:
    """The folder of a collected cell as the host validator needs it, without result files. Returns the pod
    folder ``<root>/raw/pod-0``, into which a test writes them.

    The pod folder holds the provenance file that the collector writes in the pod of an SGLang cell
    (runner.py, ``_attempt_provenance_command``): backend ``sglang``, the version of the installed
    distribution, the plan ``FAKE_PLAN_SHA256`` and the attempt ``FAKE_ATTEMPT_ID``.

    ``root`` is the cell folder: beside ``raw`` it gets the request file and the record of the launch of
    ``request`` (``_cell_documents``). Without ``request`` they are those of the request of ``cell`` for a run
    that writes its results to ``benchmark.json`` of the pod folder, which is the request ``_rank_artifacts``
    gives its results when it is handed the same cell and that path.
    """
    pod = root / "raw" / "pod-0"
    pod.mkdir(parents=True)
    provenance = {
        "schema_name": "aic_fpm_collector_provenance",
        "schema_version": 1,
        "cell_id": cell.cell_id,
        "plan_sha256": FAKE_PLAN_SHA256,
        "attempt_id": FAKE_ATTEMPT_ID,
        "runtime": {"backend": "sglang", "backend_version": sglang_version},
    }
    (pod / "collector-provenance.json").write_text(json.dumps(provenance))
    if request is None:
        request = _request(cell.workload_kind, output_path=str(pod / "benchmark.json"), cell=cell)
    _cell_documents(root, request)
    return pod


def _collected_cell(root: Path, cell, points: list[dict] | None = None, **keywords) -> dict:
    """Write a collected cell into the cell folder ``root``: what ``_pod`` writes, and the result files of a run
    of ``points`` under the request of ``cell``. Without ``points`` they are the points of the phase of the cell.

    ``keywords`` are those of ``_rank_artifacts``. Returns what ``write_artifacts`` returns.
    """
    pod = _pod(root, cell)
    phase, output_path = cell.workload_kind, str(pod / "benchmark.json")
    payloads = _rank_artifacts(
        phase,
        _points(phase) if points is None else points,
        dp=cell.topology.dp,
        output_path=output_path,
        cell=cell,
        **keywords,
    )
    return artifact.write_artifacts(output_path, payloads)


def _validate(cell, root: Path, **keywords):
    """The validator as a caller without a plan calls it for the SGLang cell in the cell folder ``root``.

    Such a caller knows the hash of the plan and the attempt, and says nothing of expert layers and nothing
    of where the points come from. With a plan the host also passes ``expected_moe`` and ``expected_points``
    (``plan_is_moe``, ``plan_points_source``); ``keywords`` add them or replace the three.
    """
    expected = {
        "expected_plan_sha256": FAKE_PLAN_SHA256,
        "expected_attempt_id": FAKE_ATTEMPT_ID,
        "expected_backend": "sglang",
    }
    return validate_native_collection(cell, root / "raw", **{**expected, **keywords})


def _sglang_plan(cell):
    """The helper plan of the vLLM runner suite, with the backend of an SGLang collection and the plan hash of
    the fixture (``FAKE_PLAN_SHA256``)."""
    plan = _plan(cell)
    plan.backend = "sglang"
    plan.sha256 = FAKE_PLAN_SHA256
    plan.to_dict = lambda: {"sha256": FAKE_PLAN_SHA256}
    return plan


def _result_files(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir() if path.name != "collector-provenance.json")


def _written(tmp_path: Path, mode: str, dp: int = 1, **keywords) -> tuple[dict, list[dict]]:
    """Write the files of a run into ``tmp_path``. Returns what ``write_artifacts`` returns and the rank results."""
    output_path = str(tmp_path / "benchmark.json")
    payloads = _rank_artifacts(mode, _points(mode), dp=dp, output_path=output_path, **keywords)
    return artifact.write_artifacts(output_path, payloads), payloads


# ---------------------------------------------------------------------------------------------------------------
# Complete results: the contract validator and the gate's check accept
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("mode", ["prefill", "decode", "agg"])
def test_complete_results_pass_the_contract_validator_and_the_gate_check(tmp_path, mode, dp):
    points = _points(mode)
    output_path = str(tmp_path / "benchmark.json")

    written, built = _written(tmp_path, mode, dp)

    assert written == {
        "rank_files": [fpm_benchmark_result_name(output_path, rank) for rank in range(dp)],
        "merged_output_path": str(tmp_path / "benchmark_merged.json"),
    }
    expected_files = ["benchmark.json", "benchmark_merged.json"] + [f"benchmark_dp{rank}.json" for rank in range(1, dp)]
    assert _result_files(tmp_path) == sorted(expected_files)
    on_disk = _contract(written["rank_files"], written["merged_output_path"])
    assert on_disk == built
    for rank, payload in enumerate(on_disk):
        assert [row["point"] for row in payload["results"]] == points
        # The floats reach the reader unrounded, each in the file of its own rank.
        assert [row["fpms"][0]["wall_time"] for row in payload["results"]] == [
            _expected_wall_time(point, rank) for point in points
        ]
    merged = json.loads(Path(written["merged_output_path"]).read_text(encoding="utf-8"))
    assert merged["files"] == [
        {
            "name": Path(path).name,
            "sha256": contract.sha256_hex(Path(path).read_bytes()),
            "bytes": Path(path).stat().st_size,
        }
        for path in written["rank_files"]
    ]
    assert [[fpm["dp_rank"] for fpm in row["fpms"]] for row in merged["results"]] == [list(range(dp))] * len(points)
    gate = _gate(written["rank_files"], mode)
    assert (gate.returncode, gate.stdout, gate.stderr) == (GATE_ACCEPT, "", "")
    # A gate that was started for another mode refuses the same files.
    other = "decode" if mode == "prefill" else "prefill"
    assert _gate(written["rank_files"], other).returncode == GATE_INVALID


def test_a_rank_result_of_a_complete_run_key_by_key():
    points = _decode_points()
    kwargs = _build_kwargs("decode", points, dp=2)
    rank0, rank1 = _rank_artifacts("decode", points, dp=2)

    assert list(rank0) == [
        *("schema", "schema_version", "artifact_type", "status", "valid", "stop_reason", "error", "errors"),
        *("run", "producer", "request", "environment", "checks", "engine", "protocol", "grid"),
        *("coverage", "results", "skipped_points", "diagnostics"),
    ]
    assert (rank0["schema"], rank0["schema_version"], rank0["artifact_type"]) == ("aisim.selfbench.result", 4, "rank")
    assert (rank0["status"], rank0["valid"]) == ("complete", True)
    assert (rank0["stop_reason"], rank0["error"], rank0["errors"]) == (None, None, [])
    # The time of a point is the slower rank's sample, and the run's measured time their plain sum in id order.
    measured = 0.0
    for point in points:
        measured += max(_expected_wall_time(point, rank) for rank in range(2))
    assert rank0["run"] == {
        "run_id": FAKE_RUN_ID,
        "cell_id": "cell-0001",
        "plan_sha256": FAKE_PLAN_SHA256,
        "attempt_id": "attempt",
        "request_sha256": contract.request_sha256(contract.request_text(kwargs["request"])),
        "started_at": FAKE_STARTED_AT,
        "completed_at": FAKE_COMPLETED_AT,
        "elapsed_seconds": FAKE_ELAPSED_SECONDS,
        "measured_seconds": measured,
    }
    assert rank0["producer"] == {"name": "aisim_sglbench", "version": 2, "backend": "sglang", "variant": None}
    assert artifact.BACKEND == rules.BACKEND
    assert rank0["request"] == kwargs["request"]
    assert rank0["environment"] == kwargs["environment"]
    assert rank0["checks"] == kwargs["checks"] and {row["verdict"] for row in rank0["checks"]} == {"pass"}
    assert rank0["engine"] == kwargs["engine"] | {"layout": kwargs["engine"]["layout"] | {"dp_rank": 0}}
    assert rank0["protocol"] == kwargs["protocol"]
    assert rank0["grid"] == kwargs["grid"]
    assert rank0["coverage"] == {"expected_points": 3, "completed_points": 3, "skipped_points": 0}
    assert (rank0["skipped_points"], rank0["diagnostics"]) == ([], [])

    for rank, payload in enumerate((rank0, rank1)):
        for point, row in zip(points, payload["results"], strict=True):
            steps = _fake_decode_steps(point["benchmark_id"], rank)
            kept = [steps[index] for index in (2, 3, 4)]
            assert list(row) == ["point", "state", "state_method", "fpms"]
            assert (row["point"], row["state"], row["state_method"]) == (point, "real", "radix_cache_seed")
            (fpm,) = row["fpms"]
            assert fpm == {
                "counter_id": point["benchmark_id"],
                "dp_rank": rank,
                "wall_time": statistics.median_high(kept),
                "scheduled_requests": {
                    "num_prefill_requests": 0,
                    "sum_prefill_tokens": 0,
                    "sum_prefill_kv_tokens": 0,
                    "num_decode_requests": point["batch_size"],
                    "sum_decode_kv_tokens": point["total_kv_read_tokens"],
                },
                "estimate": {
                    "method": "upper_median",
                    "sample_indices": [2, 3, 4],
                    "spread": pytest.approx((max(kept) - min(kept)) / statistics.median_high(kept)),
                    "repeats": 0,
                },
                "samples": [
                    {"index": index, "basis": "decode_step_output_to_output", "graph": None, **sample}
                    for index, sample in enumerate(_samples(point, rank))
                ],
                "worker_id": f"fake-worker-{rank}",
            }
            assert [sample["wall_time"] for sample in fpm["samples"]] == steps
    # The ranks differ in the rank of their layout and in the step record of each row, and in nothing else.
    for payload in (rank0, rank1):
        payload["engine"]["layout"].pop("dp_rank")
        for row in payload["results"]:
            row.pop("fpms")
    assert rank0 == rank1


def test_a_prefill_step_record_keeps_its_one_sample_and_has_no_spread():
    point = _point("prefill", 1, 2, 256, 128, ["prefill_real_seed"])

    fpm = _fpm(point, 0)

    (sample,) = _samples(point, 0)
    assert fpm == {
        "counter_id": 1,
        "dp_rank": 0,
        "wall_time": sample["wall_time"],
        "scheduled_requests": {
            "num_prefill_requests": 2,
            "sum_prefill_tokens": 256,
            "sum_prefill_kv_tokens": 128,
            "num_decode_requests": 0,
            "sum_decode_kv_tokens": 0,
        },
        "estimate": {"method": "single_sample", "sample_indices": [0], "spread": None, "repeats": 0},
        "samples": [{"index": 0, "basis": "extend_batch_launch_to_output", "graph": None, **sample}],
    }
    (payload,) = _rank_artifacts("prefill", _prefill_points())
    assert [row["state"] for row in payload["results"]] == EXPECTED_STATES["prefill"]
    assert [row["state_method"] for row in payload["results"]] == ["radix_cache_seed", None, "radix_cache_seed", None]


# ---------------------------------------------------------------------------------------------------------------
# Partial and failed results: written, and refused by the gate's check
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("completed", [0, 1, 2])
@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_a_partial_run_is_written_and_refused_by_the_gate_check(tmp_path, mode, dp, completed):
    points = _points(mode)

    written, payloads = _written(tmp_path, mode, dp, completed=completed, stop_reason="timeout")

    for payload in payloads:
        assert (payload["status"], payload["valid"]) == ("partial", False)
        assert (payload["stop_reason"], payload["error"]) == ("timeout", None)
        assert payload["errors"] == [f"the time budget ended the run after {completed} of {len(points)} points"]
        assert payload["coverage"] == {
            "expected_points": len(points),
            "completed_points": completed,
            "skipped_points": 0,
        }
        assert [row["point"] for row in payload["results"]] == points[:completed]
        assert (payload["skipped_points"], payload["diagnostics"]) == ([], [])
        # What the run was, and how it would have measured, does not depend on how far it came.
        assert {"engine", "protocol", "grid"} <= set(payload)
    # A partial run still gets its merged file; the gate fails on the rank file before reading it.
    _contract(written["rank_files"], written["merged_output_path"])
    merged = json.loads(Path(written["merged_output_path"]).read_text())
    assert (merged["artifact_type"], merged["status"], merged["valid"]) == ("merged", "partial", False)
    gate = _gate(written["rank_files"], mode)
    assert gate.returncode == GATE_INVALID
    assert "status='partial' valid=False" in gate.stderr
    assert "the time budget ended the run" in gate.stderr  # the gate prints "errors", which carries the reason


@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_a_failed_point_is_recorded_and_refused_by_the_gate_check(tmp_path, mode, dp):
    points = _points(mode)
    failure = {
        "point": points[2],
        "reason": "measured_batch_size_mismatch",
        "detail": "FAKE: the batch held 3 requests",
        "engine_message": None,
    }

    written, payloads = _written(tmp_path, mode, dp, completed=2, failure=failure)

    message = "benchmark_id=3: benchmark point failed: measured_batch_size_mismatch: FAKE: the batch held 3 requests"
    for payload in payloads:
        assert (payload["status"], payload["valid"], payload["stop_reason"]) == ("failed", False, None)
        assert payload["error"] == {
            "reason": "measured_batch_size_mismatch",
            "detail": "benchmark_id=3: FAKE: the batch held 3 requests",
            "engine_message": None,
        }
        assert payload["errors"] == [message]
        # The failed point is recorded whole, and it is not a skipped point: the run ended on it.
        assert payload["diagnostics"] == [{"kind": "failed_point", "point": points[2]}]
        assert payload["skipped_points"] == []
        assert payload["coverage"] == {"expected_points": len(points), "completed_points": 2, "skipped_points": 0}
        assert [row["point"]["benchmark_id"] for row in payload["results"]] == [1, 2]  # the evidence is kept
    assert written["merged_output_path"] is None
    assert _result_files(tmp_path) == sorted(["benchmark.json"] + [f"benchmark_dp{rank}.json" for rank in range(1, dp)])
    _contract(written["rank_files"])
    gate = _gate(written["rank_files"], mode)
    assert gate.returncode == GATE_INVALID
    assert "status='failed' valid=False" in gate.stderr
    assert "measured_batch_size_mismatch" in gate.stderr


def _failure(reason: str, detail: str | None = None, point: dict | None = None, engine_message: str | None = None):
    return {"point": point, "reason": reason, "detail": detail, "engine_message": engine_message}


def test_failure_bookkeeping():
    points = _decode_points()

    def build(**changes) -> dict:
        return artifact.build_rank_artifact(**{**_build_kwargs("decode", points, completed=1), **changes})

    # A failure that names no point: the reason and the detail as they were given.
    failed = build(failure=_failure("sglang:recorder_fault", "sched-1.jsonl"))
    assert failed["error"] == {"reason": "sglang:recorder_fault", "detail": "sched-1.jsonl", "engine_message": None}
    assert (failed["errors"], failed["diagnostics"]) == (["sglang:recorder_fault: sched-1.jsonl"], [])
    assert failed["coverage"] == {"expected_points": 3, "completed_points": 1, "skipped_points": 0}
    # A failed point without a detail is named by its id alone.
    pointed = build(failure=_failure("cached_state_validation_failed", point=points[1]))
    assert pointed["error"]["detail"] == "benchmark_id=2"
    assert pointed["errors"] == ["benchmark_id=2: benchmark point failed: cached_state_validation_failed"]
    # The engine's own text stands beside the reason.
    refused = build(
        measurements=[],
        engine=None,
        protocol=None,
        grid=None,
        checks=[],
        failure=_failure("engine_refused", "the build raised", engine_message="FAKE: no such model"),
    )
    assert refused["error"]["engine_message"] == "FAKE: no such model"
    assert {"engine", "protocol", "grid"} & set(refused) == set()
    assert refused["coverage"] == {"expected_points": 0, "completed_points": 0, "skipped_points": 0}

    # A run that was told to stop failed, and its stop reason says so; the points it measured are kept.
    stopped = build(failure=_failure("stopped", "signal 15"), stop_reason="signal")
    assert (stopped["status"], stopped["stop_reason"], len(stopped["results"])) == ("failed", "signal", 1)
    # No other failure keeps a stop reason, and "stopped" does not go without one.
    with pytest.raises(ValueError, match="the reason 'stopped' and a stop reason go together"):
        build(failure=_failure("sglang:recorder_fault"), stop_reason="timeout")
    with pytest.raises(ValueError, match="the reason 'stopped' and a stop reason go together"):
        build(failure=_failure("sglang:recorder_fault"), stop_reason="signal")
    with pytest.raises(ValueError, match="the reason 'stopped' and a stop reason go together"):
        build(failure=_failure("stopped"))
    # Once the grid exists, the time budget ends a run as partial and never as failed.
    with pytest.raises(ValueError, match="'timeout' belongs to a failed result only before the grid exists"):
        build(failure=_failure("stopped"), stop_reason="timeout")
    with pytest.raises(ValueError, match="the stop reason 'signal' needs a failure"):
        build(stop_reason="signal")
    with pytest.raises(ValueError, match="stop_reason must be None, 'timeout' or 'signal', got 'deadline'"):
        build(stop_reason="deadline")

    # Points that are missing without a recorded reason.
    with pytest.raises(ValueError, match="a complete run measures or skips every point"):
        build()
    # The time budget ends a run before its last point: a run that measured every point is complete.
    with pytest.raises(ValueError, match="a partial run leaves points unmeasured"):
        build(measurements=[_measurement(point, 1) for point in points], stop_reason="timeout")
    # A reason that is neither a word of the contract nor one of SGLang's own.
    with pytest.raises(ValueError, match=r"^result\.error\.reason: "):
        build(failure=_failure("recorder_fault"))
    # The failed point is the one after the completed ones.
    with pytest.raises(ValueError, match="the failed point has benchmark_id=3, but 1 points completed before it"):
        build(failure=_failure("measured_batch_size_mismatch", point=points[2]))
    # The shared builder holds less of the failed point, for a producer without that order: it is none of
    # the points that the run measured.
    shared = {"rules": rules.RULES, "producer": artifact.PRODUCER, **_build_kwargs("decode", points, completed=1)}
    with pytest.raises(ValueError, match="the failed point has benchmark_id=1, which the run measured or skipped"):
        core_artifact.build_rank_result(**shared, failure=_failure("measured_batch_size_mismatch", point=points[0]))
    with pytest.raises(ValueError, match="failure must have exactly the keys"):
        build(failure={"point": None, "reason": "stopped"})
    # A reason that ends a run before its first point holds no row.
    with pytest.raises(ValueError, match="must be empty: the reason 'rejected' ends a run before its first point"):
        build(failure=_failure("rejected", "FAKE"))
    # A fact row that failed belongs to a run that ended on its facts.
    row = {"rule": "release", "verdict": "fail", "requested": "0.5.23", "resolved": "0.5.21"}
    with pytest.raises(ValueError, match=r"^result\.checks: a row with the verdict 'fail' belongs to a failed"):
        build(checks=[*_build_kwargs("decode", points)["checks"], row], stop_reason="timeout")
    # The rows the rules give for the engine block must stand in the result.
    with pytest.raises(ValueError, match=r"^result\.checks: holds no row equal to "):
        build(checks=[], stop_reason="timeout")


# ---------------------------------------------------------------------------------------------------------------
# Write order and pending states
# ---------------------------------------------------------------------------------------------------------------


def test_rank_files_are_written_highest_rank_first_and_the_merged_file_last(tmp_path, monkeypatch):
    replaced = []
    real_replace = os.replace

    def spy(source, target):
        replaced.append(Path(target).name)
        return real_replace(source, target)

    monkeypatch.setattr(os, "replace", spy)
    output_path = str(tmp_path / "benchmark.json")
    request = _request("decode", 3, output_path)
    assert request["target"]["layout"]["dp"] == 3

    artifact.write_artifacts(output_path, _rank_artifacts("decode", _decode_points(), dp=3, output_path=output_path))

    assert replaced == ["benchmark_dp2.json", "benchmark_dp1.json", "benchmark.json", "benchmark_merged.json"]
    assert [path.name for path in tmp_path.iterdir() if path.name.endswith(".tmp")] == []


def test_files_written_through_a_link_to_the_results_folder_keep_the_names_they_were_given(tmp_path):
    real = tmp_path / "real-results"
    real.mkdir()
    link = tmp_path / "results-link"
    link.symlink_to(real, target_is_directory=True)
    output_path = str(link / "benchmark.json")
    payloads = _rank_artifacts("decode", _decode_points(), dp=2, output_path=output_path)

    written = artifact.write_artifacts(output_path, payloads)

    # The names are the ones that were given, under the link, and are not resolved to the folder it names.
    assert written == {
        "rank_files": [str(link / "benchmark.json"), str(link / "benchmark_dp1.json")],
        "merged_output_path": str(link / "benchmark_merged.json"),
    }
    # The files lie in the real folder, the link is still a link, and nothing else was made beside the two.
    assert _result_files(real) == ["benchmark.json", "benchmark_dp1.json", "benchmark_merged.json"]
    assert link.is_symlink() and sorted(path.name for path in tmp_path.iterdir()) == ["real-results", "results-link"]
    # The results echo the output path as it was given, and a reader under either name takes the files.
    assert [payload["request"]["run"]["output_path"] for payload in payloads] == [output_path, output_path]
    _contract(written["rank_files"], written["merged_output_path"])
    _contract([real / "benchmark.json", real / "benchmark_dp1.json"], real / "benchmark_merged.json")


def test_the_gate_check_waits_for_rank_zero_and_then_for_the_merged_file(tmp_path):
    output_path = str(tmp_path / "benchmark.json")
    payloads = _rank_artifacts("decode", _decode_points(), dp=2, output_path=output_path)
    paths = [core_artifact.rank_output_path(output_path, rank) for rank in range(2)]

    assert _gate(paths, "decode").returncode == GATE_RANK_PENDING  # nothing on disk
    core_artifact.atomic_write_json(paths[1], payloads[1])
    assert _gate(paths, "decode").returncode == GATE_RANK_PENDING  # rank 0 is written last
    core_artifact.atomic_write_json(paths[0], payloads[0])
    assert _gate(paths, "decode").returncode == GATE_MERGED_PENDING
    core_artifact.atomic_write_json(
        core_artifact.merged_output_path(paths[0]), artifact.build_merged_artifact(payloads)
    )
    assert _gate(paths, "decode").returncode == GATE_ACCEPT


def test_the_gate_check_reacts_to_a_partial_run_only_once_rank_zero_is_on_disk(tmp_path):
    output_path = str(tmp_path / "benchmark.json")
    points = _decode_points()
    payloads = _rank_artifacts("decode", points, dp=2, completed=1, stop_reason="timeout", output_path=output_path)
    paths = [core_artifact.rank_output_path(output_path, rank) for rank in range(2)]

    core_artifact.atomic_write_json(paths[1], payloads[1])
    assert _gate(paths, "decode").returncode == GATE_RANK_PENDING  # rank 0 is read first, and it is not there
    core_artifact.atomic_write_json(paths[0], payloads[0])
    assert _gate(paths, "decode").returncode == GATE_INVALID


def test_the_gate_check_refuses_a_result_that_stands_under_another_name(tmp_path):
    written, _ = _written(tmp_path, "prefill")
    moved = tmp_path / "moved"
    moved.mkdir()
    for name in ("benchmark.json", "benchmark_merged.json"):
        (moved / name).write_bytes((tmp_path / name).read_bytes())

    gate = _gate([moved / "benchmark.json"], "prefill")

    assert gate.returncode == GATE_INVALID
    assert f"the request names {written['rank_files'][0]!r} as the file of rank 0" in gate.stderr


# ---------------------------------------------------------------------------------------------------------------
# Per-point pieces
# ---------------------------------------------------------------------------------------------------------------


def test_decode_wall_time_is_the_upper_median_of_steps_three_to_five():
    values = [0.011, 0.012, 0.013, 0.014, 0.015, 0.016]  # FAKE seconds, all distinct
    for steps in itertools.permutations(values):
        chosen = artifact.decode_wall_time(list(steps))
        kept = sorted([steps[2], steps[3], steps[4]])  # decode steps 3, 4 and 5
        assert chosen == kept[1]
        assert chosen == statistics.median_high(steps[2:5])
        # The rules give the same value for the same six times, which is what a step record carries.
        assert rules.step_estimate("decode", list(steps))["value"] == chosen

    steps = (0.5, 0.7, 0.031, 0.029, 0.030, 0.001)  # a tuple is accepted; steps 1, 2 and 6 never count
    chosen = artifact.decode_wall_time(steps)
    assert chosen == 0.030
    assert any(chosen is step for step in steps), "the sample must be one of the inputs, unchanged"
    # Two equal kept steps: the upper median of (a, a, b) with a < b is a.
    assert artifact.decode_wall_time([9.0, 9.0, 0.02, 0.02, 0.05, 9.0]) == 0.02
    assert (artifact.DECODE_RAW_STEPS, artifact.DECODE_KEPT_STEP_INDICES) == (6, (2, 3, 4))


@pytest.mark.parametrize(
    ("steps", "error"),
    [
        ([0.01] * 5, ValueError),
        ([0.01] * 7, ValueError),
        ([0.01, 0.01, 0.0, 0.01, 0.01, 0.01], ValueError),
        ([float("nan"), 0.01, 0.01, 0.01, 0.01, 0.01], ValueError),  # not a kept step, still refused
        ([0.01, 0.01, 1, 0.01, 0.01, 0.01], TypeError),
        (None, TypeError),
    ],
)
def test_decode_wall_time_rejects_bad_step_lists(steps, error):
    with pytest.raises(error):
        artifact.decode_wall_time(steps)


def _accepted_by_the_contract(point: dict) -> bool:
    """Whether the contract validator takes ``point`` as the one point of a complete run."""
    mode = point["point_type"]
    payload = artifact.build_rank_artifact(**_build_kwargs(mode, [_points(mode)[0]]))
    row = payload["results"][0]
    row["point"] = point
    try:
        contract.validate_result(payload, rules.RULES)
    except ValueError as error:
        if not str(error).startswith("result.results[0].point"):
            raise
        return False
    return True


def test_scheduled_requests_and_point_rules_agree_with_the_contract_validator():
    """Every small coordinate: the module accepts a point exactly when the validator's own rule does."""
    accepted = 0
    for phase, batch, total_new, total_kv in itertools.product(
        ("prefill", "decode"), range(4), range(-1, 5), range(-1, 5)
    ):
        base = _points(phase)[0]
        point = _point(phase, 1, batch, total_new, total_kv, base["sample_reasons"])
        try:
            artifact.validate_point(point)
        except ValueError:
            with pytest.raises(ValueError):
                artifact.scheduled_requests(point)
            assert not _accepted_by_the_contract(point)
            continue
        accepted += 1
        assert artifact.scheduled_requests(point) == contract.expected_scheduled_requests(point)
        # The row of the validator's run carries the counters of another point, so a point the validator's
        # own point rule takes is refused there only for its step record.
        try:
            assert _accepted_by_the_contract(point)
        except ValueError as error:
            assert str(error).startswith(("result.results[0].fpms[0].scheduled_requests", "result.results[0].state"))
    # Hand count over batch 1..3, new and cached tokens -1..4.
    # Prefill needs new >= batch and cached >= 0: (4 + 3 + 2) * 5 = 45.
    # Decode needs new == 0 and context >= batch: 4 + 3 + 2 = 9.
    assert accepted == 45 + 9


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda point: point.pop("point_type"), ValueError),
        (lambda point: point.update(point_type="agg"), ValueError),
        (lambda point: point.update(benchmark_id=0), ValueError),
        (lambda point: point.update(batch_size=True), TypeError),
        (lambda point: point.update(total_kv_read_tokens=64.0), TypeError),
        (lambda point: point.update(sample_reasons=("kvwarm_real_kv",)), TypeError),
    ],
)
def test_validate_point_rejects_malformed_points(change, error):
    point = _point("decode", 1, 2, 0, 64, ["kvwarm_real_kv"])
    artifact.validate_point(point)
    samples = _samples(point, 0)
    observed = contract.expected_scheduled_requests(point)
    assert artifact.build_fpm(point, 0, samples, scheduled_requests=observed)["counter_id"] == 1
    change(point)
    with pytest.raises(error):
        artifact.validate_point(point)
    with pytest.raises(error):
        artifact.build_fpm(point, 0, samples, scheduled_requests=observed)


def test_point_state_agrees_with_the_contract_on_every_stamp_combination():
    """The module accepts a point exactly when it carries the one stamp set of its state, as the contract reads it."""
    stamps = ["prefill_real_seed", "prefill_fake_prefix", "kvwarm_real_kv", "kvwarm_fake_fallback"]
    assert set(stamps) == artifact.REGIME_STAMPS == set(contract.STATE_STAMPS)
    kinds = {
        "decode": _point("decode", 1, 2, 0, 64),
        "cached prefill": _point("prefill", 1, 2, 16, 32),
        "uncached prefill": _point("prefill", 1, 2, 16, 0),
    }
    accepted = []
    for (kind, base), size, other in itertools.product(kinds.items(), range(5), ([], ["explicit", "capture"])):
        for chosen in itertools.combinations(stamps, size):
            point = {**base, "sample_reasons": [*other, *chosen]}
            try:
                state, method = artifact.point_state(point)
            except ValueError as error:
                assert "stamps" in str(error)
                continue
            accepted.append((kind, tuple(point["sample_reasons"])))
            # The contract reads the same state from the stamps, and none from a point without one.
            assert contract.stamped_state(point) == (None if state == "not_applicable" else state)
            assert method == (None if state == "not_applicable" else "radix_cache_seed")
            assert state == ("not_applicable" if kind == "uncached prefill" else "real")
    # Exactly one stamp set is right per kind, with or without the free reasons. A synthetic stamp is never
    # taken: this producer computes every cached state with the engine.
    assert sorted(accepted) == sorted(
        [
            ("decode", ("kvwarm_real_kv",)),
            ("decode", ("explicit", "capture", "kvwarm_real_kv")),
            ("cached prefill", ("prefill_real_seed",)),
            ("cached prefill", ("explicit", "capture", "prefill_real_seed")),
            ("uncached prefill", ()),
            ("uncached prefill", ("explicit", "capture")),
        ]
    )


def test_one_cached_token_in_total_is_a_cached_prefill_point(tmp_path):
    """The smallest cached prefix: one request with one cached token, which is legal at page size 1."""
    point = _point("prefill", 1, 1, 4, 1, ["prefill_real_seed"])
    assert artifact.point_state(point) == ("real", "radix_cache_seed")
    # The refusal starts with the point.
    message = r"^benchmark_id=1: the state 'real' needs the stamps \['prefill_real_seed'\]"
    with pytest.raises(ValueError, match=message):
        artifact.point_state({**point, "sample_reasons": []})
    # One cached token fewer is a point without cached state, which takes no stamp.
    uncached = _point("prefill", 1, 1, 4, 0)
    assert artifact.point_state(uncached) == ("not_applicable", None)
    with pytest.raises(ValueError, match=r"^benchmark_id=1: the state 'not_applicable' needs the stamps \[\]"):
        artifact.point_state({**uncached, "sample_reasons": ["prefill_real_seed"]})

    # The contract validator and the gate's check accept a run of that one point.
    output_path = str(tmp_path / "benchmark.json")
    written = artifact.write_artifacts(output_path, _rank_artifacts("prefill", [point], output_path=output_path))
    (payload,) = _contract(written["rank_files"], written["merged_output_path"])
    assert [(row["point"], row["state"]) for row in payload["results"]] == [(point, "real")]
    assert _gate(written["rank_files"], "prefill").returncode == GATE_ACCEPT


BAD_SAMPLES = {
    "no-sample": (lambda samples: samples.clear(), ValueError, "a decode point has exactly 6 samples, got 0"),
    "five-samples": (lambda samples: samples.pop(), ValueError, "a decode point has exactly 6 samples, got 5"),
    "a-seventh-sample": (
        lambda samples: samples.append(dict(samples[0])),
        ValueError,
        "a decode point has exactly 6 samples, got 7",
    ),
    "time-is-zero": (lambda samples: samples[1].update(wall_time=0.0), ValueError, r"samples\[1\]\['wall_time'\]"),
    "time-is-nan": (
        lambda samples: samples[5].update(wall_time=float("nan")),
        ValueError,
        r"samples\[5\]\['wall_time'\]",
    ),
    "time-is-an-int": (lambda samples: samples[2].update(wall_time=1), TypeError, r"samples\[2\]\['wall_time'\]"),
    "time-is-a-bool": (lambda samples: samples[2].update(wall_time=True), TypeError, r"samples\[2\]\['wall_time'\]"),
    "start-is-text": (lambda samples: samples[0].update(start="1.0"), TypeError, r"samples\[0\]\['start'\]"),
    "end-is-infinite": (lambda samples: samples[0].update(end=float("inf")), ValueError, r"samples\[0\]\['end'\]"),
    "end-before-start": (
        lambda samples: samples[3].update(end=samples[3]["start"] - 1.0),
        ValueError,
        r"samples\[3\]: the end .* is before the start",
    ),
    "a-key-is-missing": (lambda samples: samples[0].pop("end"), ValueError, r"samples\[0\] must have exactly the keys"),
    "one-key-too-many": (
        lambda samples: samples[0].update(graph=4),
        ValueError,
        r"samples\[0\] must have exactly the keys",
    ),
    "a-sample-is-a-float": (lambda samples: samples.__setitem__(0, 0.01), TypeError, r"samples\[0\] must be a dict"),
}


@pytest.mark.parametrize("name", sorted(BAD_SAMPLES))
def test_build_fpm_refuses_samples_it_cannot_record(name):
    change, error, message = BAD_SAMPLES[name]
    point = _point("decode", 1, 2, 0, 64, ["kvwarm_real_kv"])
    samples = _samples(point, 0)
    change(samples)

    with pytest.raises(error, match="^benchmark_id=1 rank=0: .*" + message):
        artifact.build_fpm(point, 0, samples, scheduled_requests=contract.expected_scheduled_requests(point))


def test_build_fpm_takes_readings_it_was_not_given_as_null_and_one_sample_for_a_prefill_point():
    point = _point("prefill", 3, 2, 16, 0)
    observed = contract.expected_scheduled_requests(point)

    fpm = artifact.build_fpm(point, 1, [{"wall_time": 0.25, "start": None, "end": None}], scheduled_requests=observed)

    assert (fpm["wall_time"], fpm["samples"][0]["start"], fpm["samples"][0]["end"]) == (0.25, None, None)
    with pytest.raises(ValueError, match="^benchmark_id=3 rank=1: a prefill point has exactly 1 samples, got 2"):
        artifact.build_fpm(point, 1, [*_samples(point, 1), *_samples(point, 1)], scheduled_requests=observed)
    with pytest.raises(TypeError, match="samples must be a list or tuple"):
        artifact.build_fpm(point, 1, 0.25, scheduled_requests=observed)


@pytest.mark.parametrize(
    ("observed", "error"),
    [
        ({"num_prefill_requests": 2}, ValueError),
        (dict.fromkeys(contract.SCHEDULED_REQUEST_KEYS, 0), ValueError),
        # One request fewer than the point plans: the caller fails such a point and never builds a record.
        (
            {
                "num_prefill_requests": 0,
                "sum_prefill_tokens": 0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 1,
                "sum_decode_kv_tokens": 64,
            },
            ValueError,
        ),
        (
            {
                "num_prefill_requests": 0,
                "sum_prefill_tokens": 0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 2.0,
                "sum_decode_kv_tokens": 64,
            },
            ValueError,
        ),
        (None, TypeError),
    ],
)
def test_build_fpm_holds_the_observed_counters_to_the_point(observed, error):
    point = _point("decode", 1, 2, 0, 64, ["kvwarm_real_kv"])

    with pytest.raises(error, match="^benchmark_id=1 rank=0: scheduled_requests"):
        artifact.build_fpm(point, 0, _samples(point, 0), scheduled_requests=observed)


@pytest.mark.parametrize(
    ("extra", "error"),
    [
        ({"counter_id": 1}, ValueError),
        ({"scheduled_requests": {}}, ValueError),
        ({"estimate": {}}, ValueError),
        ({"samples": []}, ValueError),
        # This producer measures no GPU time, and the contract ties the key to runs that do. The power block
        # of a record is given by its own argument, not among the extras.
        ({"gpu_time": 0.01}, ValueError),
        ({"power": {}}, ValueError),
        ([("worker_id", "w")], TypeError),
    ],
)
def test_build_fpm_rejects_bad_extras(extra, error):
    point = _point("prefill", 1, 2, 16, 0)
    observed = contract.expected_scheduled_requests(point)

    with pytest.raises(error):
        artifact.build_fpm(point, 0, _samples(point, 0), scheduled_requests=observed, extra=extra)


def test_build_measurement_checks_every_fpm_and_orders_the_ranks():
    point = _point("prefill", 5, 2, 16, 0)
    fpms = {rank: _fpm(point, rank) for rank in (1, 0)}

    measurement = artifact.build_measurement(point, fpms)

    assert list(measurement["rank_fpms"]) == [0, 1]
    assert (measurement["state"], measurement["state_method"]) == ("not_applicable", None)
    with pytest.raises(ValueError, match="rank_fpms is empty"):
        artifact.build_measurement(point, {})
    with pytest.raises(TypeError, match="rank_fpms must be a dict"):
        artifact.build_measurement(point, [fpms[0]])
    with pytest.raises(ValueError, match="benchmark_id=5 rank=1: fpm dp_rank is 0"):
        artifact.build_measurement(point, {1: fpms[0]})
    with pytest.raises(ValueError, match="benchmark_id=5 rank=0: fpm counter_id is 6"):
        artifact.build_measurement(point, {0: {**fpms[0], "counter_id": 6}})
    with pytest.raises(ValueError, match=r"benchmark_id=5 rank=0: fpm lacks \['samples'\]"):
        artifact.build_measurement(point, {0: {key: value for key, value in fpms[0].items() if key != "samples"}})
    with pytest.raises(ValueError, match=r"benchmark_id=5 rank=0: fpm may not contain \['gpu_time'\]"):
        artifact.build_measurement(point, {0: {**fpms[0], "gpu_time": 0.01}})
    # The power block of a record is the contract validator's to hold: a measurement takes a record with one.
    with_power = {rank: {**fpm, "power": artifact.unavailable_power("window_short")} for rank, fpm in fpms.items()}
    assert artifact.build_measurement(point, with_power)["rank_fpms"][0]["power"]["status"] == "unavailable"
    with pytest.raises(TypeError, match="fpm wall_time must be a float"):
        artifact.build_measurement(point, {0: {**fpms[0], "wall_time": 1}})


NOT_JSON = {
    "a-set": {1, 2},
    "nan": float("nan"),
    "infinity": float("inf"),
    "bytes": b"raw",
    "an-object": object(),
}


@pytest.mark.parametrize("nested", [False, True], ids=["top", "nested"])
@pytest.mark.parametrize("name", sorted(NOT_JSON))
def test_evidence_that_is_not_json_is_refused_by_the_call_that_receives_it(name, nested):
    value = {"deep": [NOT_JSON[name]]} if nested else NOT_JSON[name]
    point = _point("prefill", 1, 2, 16, 0)
    observed = contract.expected_scheduled_requests(point)
    kwargs = _build_kwargs("prefill", _prefill_points())

    with pytest.raises((TypeError, ValueError), match="^extra is not JSON data: "):
        artifact.build_fpm(point, 0, _samples(point, 0), scheduled_requests=observed, extra={"evidence": value})
    for block in ("engine", "protocol", "grid", "environment", "request"):
        with pytest.raises((TypeError, ValueError), match=f"^{block} is not JSON data: "):
            artifact.build_rank_artifact(**{**kwargs, block: {**kwargs[block], "evidence": value}})
    with pytest.raises((TypeError, ValueError), match="^diagnostics is not JSON data: "):
        artifact.build_rank_artifact(**{**kwargs, "diagnostics": [{"kind": "FAKE", "evidence": value}]})
    with pytest.raises((TypeError, ValueError), match="^checks is not JSON data: "):
        artifact.build_rank_artifact(**{**kwargs, "checks": [*kwargs["checks"], {"rule": value}]})
    # A dict key that is not text would be written as text, and the file would not read back equal.
    with pytest.raises(TypeError, match="^engine is not JSON data: dict keys must be str at every depth, got 1"):
        artifact.build_rank_artifact(**{**kwargs, "engine": {**kwargs["engine"], "native": {1: "one"}}})


# ---------------------------------------------------------------------------------------------------------------
# Producer bugs raise
# ---------------------------------------------------------------------------------------------------------------


def _decode_run() -> dict:
    return {**_build_kwargs("decode", _decode_points(), dp=2), "dp_rank": 1}


def _with(**changes):
    return lambda kwargs: kwargs.update(changes)


def _edit_measurement(index: int, edit):
    return lambda kwargs: edit(kwargs["measurements"][index])


def _duplicate_coordinate(kwargs: dict) -> None:
    points = _decode_points()
    points[2] = {**points[0], "benchmark_id": 3}
    kwargs["measurements"] = [_measurement(point, 2) for point in points]


def _prefill_point_in_a_decode_run(kwargs: dict) -> None:
    kwargs["measurements"][2] = _measurement(_point("prefill", 3, 2, 16, 0), 2)


PRODUCER_BUGS = {
    "rank-outside-the-request": (_with(dp_rank=2), ValueError, "dp_rank 2 is outside the 2 ranks of the request"),
    "rank-is-negative": (_with(dp_rank=-1), ValueError, "dp_rank must be >= 0"),
    "rank-is-a-bool": (_with(dp_rank=True), TypeError, "dp_rank must be an int"),
    "run-id-is-empty": (_with(run_id=""), ValueError, "run_id must not be empty"),
    "elapsed-is-negative": (_with(elapsed_seconds=-1.0), ValueError, "elapsed_seconds must be finite and >= 0"),
    "elapsed-is-text": (_with(elapsed_seconds="12.5"), TypeError, "elapsed_seconds must be a number"),
    "measured-above-elapsed": (
        _with(elapsed_seconds=0.001),
        ValueError,
        "the measured steps sum to .* more than the elapsed 0.001 s of the run",
    ),
    "request-is-not-a-request": (_with(request={"schema": "other"}), ValueError, "^request: "),
    "measurements-is-a-dict": (_with(measurements={}), TypeError, "measurements must be a list or tuple"),
    "a-measurement-is-missing": (
        lambda kwargs: kwargs["measurements"].pop(1),
        ValueError,
        r"measurements\[1\]: benchmark_id is 3, expected 2",
    ),
    "a-rank-is-missing": (
        _edit_measurement(0, lambda measurement: measurement["rank_fpms"].pop(1)),
        ValueError,
        r"measurements\[0\]: rank_fpms has ranks \[0\], expected \[0, 1\]",
    ),
    "state-does-not-fit-the-point": (
        _edit_measurement(0, lambda measurement: measurement.update(state="synthetic")),
        ValueError,
        r"measurements\[0\]: state and state_method are 'synthetic' and 'radix_cache_seed'",
    ),
    "a-key-of-a-measurement-is-missing": (
        _edit_measurement(2, lambda measurement: measurement.pop("state_method")),
        ValueError,
        r"measurements\[2\] lacks \['state_method'\]",
    ),
    "second-sample-of-a-coordinate": (_duplicate_coordinate, ValueError, "second measurement of coordinate"),
    "a-point-of-another-phase": (_prefill_point_in_a_decode_run, ValueError, r"^result\.results\[2\]\.point"),
    "more-points-than-the-grid": (
        lambda kwargs: kwargs["grid"].update(expected_points=2),
        ValueError,
        r"^result\.coverage: 3 measured and 0 skipped points are more than the 2 expected",
    ),
    "rows-without-a-protocol": (_with(protocol=None), ValueError, r"^result\.protocol: is required"),
    "a-grid-without-an-engine": (_with(engine=None), ValueError, r"^result\.engine: is required"),
    "engine-without-a-layout": (
        lambda kwargs: kwargs["engine"].pop("layout"),
        TypeError,
        "engine must hold its layout as a dict",
    ),
    "a-layout-of-another-cell": (
        lambda kwargs: kwargs["engine"]["layout"].update(tp=2),
        ValueError,
        r"^result\.engine\.layout\.tp: is 2, the request says 1",
    ),
    "seeded-ids-for-a-model-with-expert-layers": (
        lambda kwargs: kwargs["protocol"]["content"].update(source="seeded_token_ids"),
        ValueError,
        r"^result\.protocol: native SGLang rank artifact of a MoE plan did not send dataset text",
    ),
    "another-number-of-decode-steps-in-the-protocol": (
        lambda kwargs: kwargs["protocol"]["decode"].update(raw_steps=5, kept_steps=[2, 3, 4]),
        ValueError,
        r"^result\.protocol\.decode: states raw_samples = 5, the rules of the backend give 6",
    ),
    "a-kept-step-swapped-for-another": (
        _edit_measurement(
            1, lambda measurement: measurement["rank_fpms"][1]["estimate"].update(sample_indices=[1, 3, 4])
        ),
        ValueError,
        r"^result\.results\[1\]\.fpms\[0\]: has kept_indices = \[1, 3, 4\], the rules of the backend give \[2, 3, 4\]",
    ),
    "a-time-that-is-not-the-kept-sample": (
        _edit_measurement(0, lambda measurement: measurement["rank_fpms"][1].update(wall_time=9.0)),
        ValueError,
        r"^result\.results\[0\]\.fpms\[0\]\.wall_time: is 9.0, the method 'upper_median' gives",
    ),
    "a-diagnostic-without-a-kind": (_with(diagnostics=[{"lines": []}]), ValueError, r"^result\.diagnostics\[0\]\.kind"),
    "a-retired-name-that-is-not-reported": (
        lambda kwargs: kwargs["environment"].update(retired_set=[contract.RETIRED_ENV_NAMES[0]]),
        ValueError,
        r"^result\.diagnostics: must report each name of environment\.retired_set once",
    ),
}


@pytest.mark.parametrize("name", sorted(PRODUCER_BUGS))
def test_producer_bugs_raise(name):
    change, error, message = PRODUCER_BUGS[name]
    kwargs = _decode_run()
    artifact.build_rank_artifact(**kwargs)  # the unchanged run builds
    change(kwargs)

    with pytest.raises(error, match=message):
        artifact.build_rank_artifact(**kwargs)


def test_a_retired_name_is_reported_once_in_the_diagnostics():
    kwargs = _decode_run()
    name = contract.RETIRED_ENV_NAMES[0]
    kwargs["environment"]["retired_set"] = [name]

    payload = artifact.build_rank_artifact(**{**kwargs, "diagnostics": [contract.retired_name_diagnostic(name)]})

    assert payload["diagnostics"] == [{"kind": "retired_environment_name", "name": name}]


# ---------------------------------------------------------------------------------------------------------------
# Rank sets and the merged file
# ---------------------------------------------------------------------------------------------------------------


def _two_ranks() -> list[dict]:
    return _rank_artifacts("decode", _decode_points(), dp=2)


def _other_run(payloads: list[dict]) -> None:
    payloads[1]["run"]["run_id"] = "another-run"


def _other_points(payloads: list[dict]) -> None:
    payloads[1]["results"][0]["point"]["sample_reasons"].append("explicit")


MERGE_BUGS = {
    "no-rank": (lambda payloads: payloads.clear(), ValueError, "there is no rank result"),
    "ranks-in-descending-order": (
        lambda payloads: payloads.reverse(),
        ValueError,
        r"must be given in ascending rank order without a gap, got the ranks \[1, 0\]",
    ),
    "the-same-rank-twice": (
        lambda payloads: payloads.__setitem__(1, copy.deepcopy(payloads[0])),
        ValueError,
        r"must be given in ascending rank order without a gap, got the ranks \[0, 0\]",
    ),
    "a-rank-of-another-run": (
        _other_run,
        ValueError,
        r"rank results\[1\]: differs from the first rank result in its run",
    ),
    "ranks-with-other-points": (
        _other_points,
        ValueError,
        r"rank results\[1\]: differs from the first rank result in its points",
    ),
    "a-rank-with-another-status": (
        lambda payloads: payloads[1].update(status="partial", valid=False, stop_reason="timeout", errors=["FAKE"]),
        ValueError,
        r"^rank results\[1\]: result\.coverage: a partial run leaves points unmeasured",
    ),
    "a-merged-file-among-the-ranks": (
        lambda payloads: payloads.__setitem__(1, artifact.build_merged_artifact(_two_ranks())),
        ValueError,
        r"rank results\[1\]: result\.artifact_type: must be 'rank'",
    ),
    "a-rank-that-is-not-a-dict": (lambda payloads: payloads.__setitem__(1, []), (TypeError, ValueError), "rank"),
}


@pytest.mark.parametrize("name", sorted(MERGE_BUGS))
def test_rank_sets_that_do_not_belong_together_are_refused_before_any_write(tmp_path, name):
    change, error, message = MERGE_BUGS[name]
    payloads = _two_ranks()
    change(payloads)

    with pytest.raises(error, match=message):
        artifact.build_merged_artifact(payloads)
    with pytest.raises(error, match=message):
        artifact.write_artifacts(str(tmp_path / "benchmark.json"), payloads)
    assert list(tmp_path.iterdir()) == []


def test_a_failed_run_has_no_merged_file(tmp_path):
    failure = _failure("stopped", "signal 15")
    payloads = _rank_artifacts("decode", _decode_points(), dp=2, completed=1, failure=failure, stop_reason="signal")

    # The refusal is the contract validator's, for a run that failed with rows as for one that failed before
    # the engine was built.
    before_the_build = _rank_artifacts(
        "decode",
        _decode_points(),
        dp=2,
        completed=0,
        failure=_failure("rejected", "FAKE: refused before the build"),
        engine=None,
        protocol=None,
        grid=None,
        checks=[],
    )
    for failed in (payloads, before_the_build):
        with pytest.raises(ValueError, match="^merged result: a failed run has no merged file$"):
            artifact.build_merged_artifact(failed)
    written = artifact.write_artifacts(str(tmp_path / "benchmark.json"), payloads)
    assert written["merged_output_path"] is None
    assert _result_files(tmp_path) == ["benchmark.json", "benchmark_dp1.json"]
    # A failed rank beside a rank that is not failed is no rank set.
    with pytest.raises(ValueError, match="the rank files of one run are all failed or none of them is"):
        artifact.write_artifacts(str(tmp_path / "other.json"), [_two_ranks()[0], payloads[1]])
    with pytest.raises(ValueError, match="the rank files of one run are all failed or none of them is"):
        artifact.write_artifacts(str(tmp_path / "other.json"), [payloads[0], _two_ranks()[1]])
    assert _result_files(tmp_path) == ["benchmark.json", "benchmark_dp1.json"]


def _set(*path_and_value):
    *path, key, value = path_and_value

    def edit(payload: dict) -> None:
        target = payload
        for step in path:
            target = target[step]
        target[key] = value

    return edit


RESULT_EDITS = {
    "status": (_set("status", "partial"), r"result\.valid: must be false for the status 'partial'"),
    "schema-version": (_set("schema_version", 2), r"result\.schema_version"),
    "a-key-of-another-version": (_set("usable", True), r'result: unknown key "usable"'),
    "a-row-dropped": (lambda payload: payload["results"].pop(), r"result\.coverage\.completed_points: is 3"),
    "a-sample-dropped": (
        lambda payload: payload["results"][0]["fpms"][0]["samples"].pop(),
        r"result\.results\[0\]\.fpms\[0\]",
    ),
    "a-kept-sample-changed": (
        _set("results", 1, "fpms", 0, "samples", 3, "wall_time", 9.0),
        r"result\.results\[1\]\.fpms\[0\]",
    ),
    "the-time-changed": (
        _set("results", 2, "fpms", 0, "wall_time", 9.0),
        r"result\.results\[2\]\.fpms\[0\]\.wall_time: is 9.0",
    ),
    "the-state-changed": (_set("results", 0, "state", "synthetic"), r"result\.results\[0\]\.state"),
    "a-stamp-removed": (
        _set("results", 0, "point", "sample_reasons", []),
        r"result\.results\[0\]\.state: is 'real', and the point carries no stamp of a real state",
    ),
    "the-counters-changed": (
        _set("results", 0, "fpms", 0, "scheduled_requests", "num_decode_requests", 1),
        r"result\.results\[0\]\.fpms\[0\]\.scheduled_requests",
    ),
    "the-rank-of-a-step-record": (
        _set("results", 0, "fpms", 0, "dp_rank", 1),
        r"result\.results\[0\]\.fpms: must hold one step record for each of \[0\]",
    ),
    "a-fact-row-removed": (lambda payload: payload["checks"].pop(0), r"result\.checks: holds no row equal to"),
    "the-release-changed": (_set("engine", "version", "0.5.22"), r"result\.checks: holds no row equal to"),
    "the-request-changed": (
        _set("request", "run", "cell_id", "cell-0002"),
        r'result\.run\.cell_id: is "cell-0001", the request says "cell-0002"',
    ),
    "the-grid-rules-changed": (_set("grid", "rules", "version", 2), r"result\.grid\.rules"),
}


@pytest.mark.parametrize("name", sorted(RESULT_EDITS))
def test_a_result_edited_after_the_build_is_refused_before_any_write(tmp_path, name):
    edit, message = RESULT_EDITS[name]
    payloads = _two_ranks()
    edit(payloads[0])

    with pytest.raises(ValueError, match=r"^rank results\[0\]: " + message):
        artifact.write_artifacts(str(tmp_path / "benchmark.json"), payloads)
    assert list(tmp_path.iterdir()) == []


def test_the_result_shares_no_object_with_the_callers_inputs():
    kwargs = _build_kwargs("decode", _decode_points())
    kwargs["diagnostics"] = [{"kind": "FAKE", "lines": ["one"]}]
    before = copy.deepcopy(kwargs)

    payload = artifact.build_rank_artifact(**kwargs)
    # Change every part of the result that came from an argument.
    payload["request"]["run"]["cell_id"] = "changed"
    payload["environment"]["declared"]["CHANGED"] = "1"
    payload["checks"][0]["verdict"] = "changed"
    payload["engine"]["native"]["limits"]["page_size"] = 99
    payload["protocol"]["content"]["seed"] = "changed"
    payload["grid"]["inputs"]["changed"] = True
    payload["diagnostics"][0]["lines"].append("two")
    payload["results"][0]["point"]["sample_reasons"].append("changed")
    payload["results"][0]["fpms"][0]["samples"][0]["wall_time"] = 9.0

    assert kwargs == before
    # The layout of the caller's engine block does not get the rank of the result.
    assert "dp_rank" not in kwargs["engine"]["layout"]


def test_the_grid_block_takes_the_result_of_the_rule_function_without_its_points():
    request = _request("decode")
    request["workload"]["points"] = {"caps": {"decode_context_token_samples": 2, "decode_batch_size_samples": 2}}
    planned = rules.grid(rules.grid_inputs(request, dict(FAKE_RANK_LIMITS)))
    points = planned["points"]
    kwargs = {**_build_kwargs("decode", points), "request": request, "grid": planned}

    payload = artifact.build_rank_artifact(**kwargs)

    assert "points" in planned and "points" not in payload["grid"]
    assert payload["grid"] == {key: value for key, value in planned.items() if key != "points"}
    assert payload["coverage"]["expected_points"] == len(points) == planned["expected_points"] > 0
    assert [row["point"] for row in payload["results"]] == points


# ---------------------------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------------------------


def test_write_artifacts_refuses_unserialisable_input_with_the_disk_untouched(tmp_path):
    payloads = _two_ranks()
    payloads[1]["engine"]["native"]["evidence"] = {1, 2}

    with pytest.raises(TypeError):
        artifact.write_artifacts(str(tmp_path / "benchmark.json"), payloads)
    with pytest.raises(ValueError, match="there is no rank result"):
        artifact.write_artifacts(str(tmp_path / "benchmark.json"), [])
    with pytest.raises(TypeError, match="rank_payloads must be a list or tuple"):
        artifact.write_artifacts(str(tmp_path / "benchmark.json"), {0: payloads[0]})
    with pytest.raises(ValueError, match="output_path: must name a file"):
        artifact.write_artifacts(str(tmp_path) + "/", _two_ranks())
    # A time that is not a number JSON can hold.
    payloads = _two_ranks()
    payloads[0]["results"][0]["fpms"][0]["wall_time"] = float("nan")
    with pytest.raises(ValueError, match="Out of range float values"):
        artifact.write_artifacts(str(tmp_path / "benchmark.json"), payloads)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("status", ["complete", "partial", "failed"])
def test_every_document_is_serialised_before_the_first_file_is_written(tmp_path, monkeypatch, status):
    keywords = {
        "complete": {},
        "partial": {"completed": 1, "stop_reason": "timeout"},
        "failed": {"completed": 1, "failure": _failure("stopped", "signal 15"), "stop_reason": "signal"},
    }[status]
    payloads = _rank_artifacts("decode", _decode_points(), dp=2, **keywords)
    events = []
    real_serialize, real_write = core_artifact.serialize, core_artifact.atomic_write_text

    def noted_serialize(payload):
        events.append("serialize")
        return real_serialize(payload)

    def noted_write(path, text):
        events.append("write")
        return real_write(path, text)

    monkeypatch.setattr(core_artifact, "serialize", noted_serialize)
    monkeypatch.setattr(core_artifact, "atomic_write_text", noted_write)

    artifact.write_artifacts(str(tmp_path / "benchmark.json"), payloads)

    files = 2 if status == "failed" else 3
    assert events[-files:] == ["write"] * files
    assert "write" not in events[:-files] and "serialize" in events[:-files]


PATH_VECTORS = [
    ("/results/benchmark.json", 0),
    ("/results/benchmark.json", 1),
    ("/results/benchmark.json", 12),
    ("/results/sub.dir/benchmark.v2.json", 3),
    ("benchmark.json", 2),
    ("/results/benchmark", 1),
    ("/results//benchmark.json", 1),
]


@pytest.mark.parametrize(("output_path", "dp_rank"), PATH_VECTORS)
def test_rank_output_path_equals_the_aisim_contract(output_path, dp_rank):
    expected = fpm_benchmark_result_name(output_path, dp_rank)

    assert core_artifact.rank_output_path(output_path, dp_rank) == expected
    assert contract.result_paths(output_path, dp_rank + 1)["rank_paths"][dp_rank] == expected
    assert core_artifact.merged_output_path(output_path) == contract.result_paths(output_path, 1)["merged_path"]


@pytest.mark.parametrize("path", ["", "/results/", "/", None, 7])
def test_a_path_that_names_no_file_is_refused(path):
    with pytest.raises((TypeError, ValueError)):
        core_artifact.rank_output_path(path, 0)
    with pytest.raises((TypeError, ValueError)):
        core_artifact.merged_output_path(path)
    with pytest.raises((TypeError, ValueError)):
        core_artifact.rank_output_path("/results/benchmark.json", -1)


def test_atomic_write_replaces_an_existing_target_in_one_rename(tmp_path, monkeypatch):
    target = tmp_path / "benchmark.json"
    target.write_text("old")
    calls = []
    real_replace = os.replace

    def spy(source, destination):
        # At the rename the temporary holds the whole new text and the target still holds the old one.
        calls.append((Path(source).name, Path(source).read_text(), Path(destination).read_text()))
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", spy)

    core_artifact.atomic_write_json(target, {"key": [1, 2.5, None]})

    ((temporary, new_text, old_text),) = calls
    assert temporary.startswith(".benchmark.json.") and temporary.endswith(".tmp")
    assert (json.loads(new_text), old_text) == ({"key": [1, 2.5, None]}, "old")
    assert json.loads(target.read_text()) == {"key": [1, 2.5, None]}
    assert [path.name for path in tmp_path.iterdir()] == ["benchmark.json"]
    # A payload that cannot be written leaves the target and the folder as they are.
    with pytest.raises(ValueError):
        core_artifact.atomic_write_json(target, {"key": float("nan")})
    with pytest.raises(TypeError):
        core_artifact.atomic_write_json(target, {"key": object()})
    assert [path.name for path in tmp_path.iterdir()] == ["benchmark.json"]
    assert json.loads(target.read_text()) == {"key": [1, 2.5, None]}


def test_written_files_are_ascii_json_that_keeps_text_outside_ascii(tmp_path):
    # An engine message with a character outside ASCII and with a stray byte, which Python hands over as a
    # lone surrogate: neither has to be valid UTF-8 for the file to be written and read back.
    message = "FAKE: modèle introuvable \udcff"
    failure = _failure("engine_refused", "the build raised", engine_message=message)
    output_path = str(tmp_path / "benchmark.json")
    payloads = _rank_artifacts(
        "prefill", [], output_path=output_path, engine=None, protocol=None, grid=None, checks=[], failure=failure
    )

    written = artifact.write_artifacts(output_path, payloads)

    raw = Path(written["rank_files"][0]).read_bytes()
    assert raw.isascii() and b"\\udcff" in raw and b"\\u00e8" in raw
    for encoding in ("utf-8", "ascii", "latin-1"):
        assert json.loads(raw.decode(encoding))["error"]["engine_message"] == message
    gate = _gate(written["rank_files"], "prefill")
    assert gate.returncode == GATE_INVALID and "status='failed' valid=False" in gate.stderr


# ---------------------------------------------------------------------------------------------------------------
# Whatever ends a run
# ---------------------------------------------------------------------------------------------------------------

NOT_COMPLETE_RUNS = {
    "the-time-budget": ({"stop_reason": "timeout"}, "partial", "timeout"),
    "a-failure": ({"failure": _failure("sglang:recorder_fault", "sched-1.jsonl")}, "failed", None),
    # A failure after the deadline had passed is a failure: the result keeps no stop reason beside it.
    "a-failure-after-the-deadline": (
        {"failure": _failure("sglang:recorder_fault", "sched-1.jsonl; the time budget of the run had passed")},
        "failed",
        None,
    ),
    "a-stop": ({"failure": _failure("stopped", "signal 15"), "stop_reason": "signal"}, "failed", "signal"),
}


@pytest.mark.parametrize("ending", sorted(NOT_COMPLETE_RUNS))
def test_whatever_ends_a_run_its_result_keeps_the_callers_blocks_and_the_rows_of_the_completed_points(ending):
    keywords, status, stop_reason = NOT_COMPLETE_RUNS[ending]
    points = _decode_points()
    kwargs = _build_kwargs("decode", points, dp=2, completed=2)

    payloads = _rank_artifacts("decode", points, dp=2, completed=2, **keywords)

    for rank, payload in enumerate(payloads):
        assert (payload["status"], payload["valid"], payload["stop_reason"]) == (status, False, stop_reason)
        assert payload["engine"] == kwargs["engine"] | {"layout": kwargs["engine"]["layout"] | {"dp_rank": rank}}
        assert (payload["protocol"], payload["grid"]) == (kwargs["protocol"], kwargs["grid"])
        assert payload["checks"] == kwargs["checks"]
        assert [row["point"] for row in payload["results"]] == points[:2]
        assert [row["fpms"][0]["wall_time"] for row in payload["results"]] == [
            _expected_wall_time(point, rank) for point in points[:2]
        ]
        assert payload["coverage"] == {"expected_points": 3, "completed_points": 2, "skipped_points": 0}


# ---------------------------------------------------------------------------------------------------------------
# Host: the validator of the collector and the publication step
# ---------------------------------------------------------------------------------------------------------------


def _refusal_of(cell, root: Path) -> str:
    """The text with which the host validator refuses the cell folder ``root`` as one whose files contradict
    the cell: the error a resume fails a passed cell on (runner.py, the refresh of a passed cell)."""
    with pytest.raises(ValueError) as refused:
        _validate(cell, root)
    assert type(refused.value) is _InvalidGlmMeasurement
    return str(refused.value)


@pytest.mark.parametrize("strategy", ["single", "tp", "dep"])
@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_complete_artifacts_pass_the_validator_and_the_gate(tmp_path, phase, dp, strategy):
    cell = _cell(phase=phase, dp=dp, strategy=strategy)
    points = _points(phase)

    written = _collected_cell(tmp_path, cell, points)

    collection = _validate(cell, tmp_path)
    assert [measurement.point for measurement in collection.points] == points
    assert [measurement.kv_seed_regime for measurement in collection.points] == EXPECTED_REGIMES[phase]
    for point, measurement in zip(points, collection.points, strict=True):
        # The floats reach the reader unrounded.
        assert measurement.rank_wall_times == tuple((rank, _expected_wall_time(point, rank)) for rank in range(dp))
        assert measurement.power_w is None
    assert (collection.runtime_run_id, collection.runtime_grid_digest) == (FAKE_RUN_ID, GRID_DIGESTS[phase])
    # The measured time of a run is the plain sum, in id order, of the slower rank's sample of each point.
    measured = 0.0
    for point in points:
        measured += max(_expected_wall_time(point, rank) for rank in range(dp))
    assert collection.rank_timings == tuple((rank, FAKE_ELAPSED_SECONDS, measured) for rank in range(dp))
    # What a result has no key for: the release and the attempt of the provenance file, no execution mode, no
    # input provenance and no warm-up strategy, and the schema version of a result, which is not that of a
    # rank artifact with a power window.
    assert (collection.backend_version, collection.collector_attempt_id) == (POD_SGLANG_VERSION, FAKE_ATTEMPT_ID)
    assert (collection.execution_mode, collection.input_provenance) == (None, None)
    assert collection.kvwarm_initialization_strategies == (None,) * dp
    assert collection.artifact_schema_version == contract.RESULT_SCHEMA_VERSION == 4
    if phase == "decode":
        # The prompts of a cell of more than one rank are dataset text here, and the warm-up record of a decode
        # cell then names the dataset as the result does.
        assert collection.kvwarm_meta == EXPECTED_KVWARM | ({"dataset": FAKE_DATASET} if dp > 1 else {})
    else:
        assert collection.kvwarm_meta is None

    gate = _gate(written["rank_files"], phase)
    assert gate.returncode == GATE_ACCEPT, gate.stderr


@pytest.mark.parametrize("completed", [0, 1, 2])
@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_partial_run_is_written_and_rejected_by_both_checkers(tmp_path, phase, dp, completed):
    cell = _cell(phase=phase, dp=dp, strategy="tp")

    written = _collected_cell(tmp_path, cell, completed=completed, stop_reason="timeout")

    first = tmp_path / "raw" / "pod-0" / "benchmark.json"
    payload = json.loads(first.read_text())
    assert (payload["status"], payload["valid"]) == ("partial", False)
    assert _refusal_of(cell, tmp_path) == selfbench_host.refusal(
        "not_complete", path=first, status="partial", valid=False, errors=payload["errors"]
    )
    assert _gate(written["rank_files"], phase).returncode == GATE_INVALID


@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_failed_point_is_recorded_and_rejected_by_both_checkers(tmp_path, phase, dp):
    cell = _cell(phase=phase, dp=dp, strategy="tp")
    failure = _failure("measured_batch_size_mismatch", point=_points(phase)[2])

    written = _collected_cell(tmp_path, cell, completed=2, failure=failure)

    first = tmp_path / "raw" / "pod-0" / "benchmark.json"
    payload = json.loads(first.read_text())
    assert (payload["status"], payload["valid"]) == ("failed", False)
    assert _refusal_of(cell, tmp_path) == selfbench_host.refusal(
        "not_complete", path=first, status="failed", valid=False, errors=payload["errors"]
    )
    assert _gate(written["rank_files"], phase).returncode == GATE_INVALID


# The policy columns of the rows of an SGLang cell: one sample of each point, with no warm-up repeat of its
# own. Written out by hand; the backend gives them (``SglangBackend.published_measurement``).
EXPECTED_POLICY_COLUMNS = ("dynamo_native_single_sample_v1", 0, 1)


def _policy_columns(rows: list[dict]) -> set[tuple]:
    return {(row["measurement_policy"], row["warmup_repeats"], row["measurement_repeats"]) for row in rows}


@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("strategy", ["single", "tp", "dep"])
def test_decode_rows_are_published_as_real_kv(tmp_path, strategy, dp):
    cell = _cell(phase="decode", dp=dp, strategy=strategy)
    points = _decode_points()
    _collected_cell(tmp_path, cell, points)

    rows = aggregate_cell(_sglang_plan(cell), cell, tmp_path, expected_attempt_id=FAKE_ATTEMPT_ID)

    assert [row["kv_seed_regime"] for row in rows] == ["real_kv"] * len(points)
    assert [(row["batch_size"], row["total_prefill_tokens"], row["total_kv_read_tokens"]) for row in rows] == [
        (2, 0, 2048),
        (2, 0, 8),
        (3, 0, 300),
    ]
    for point, row in zip(points, rows, strict=True):
        slowest = max(_expected_wall_time(point, rank) for rank in range(dp))
        assert row["latency_ms"] == slowest * 1000.0
    assert _policy_columns(rows) == {EXPECTED_POLICY_COLUMNS}
    assert {row["source_plan_sha256"] for row in rows} == {FAKE_PLAN_SHA256}


@pytest.mark.parametrize("template_id", [None, GENERIC_RUNTIME_TEMPLATE_ID])
def test_prefill_rows_are_published_with_real_prefix_provenance(tmp_path, template_id):
    cell = _cell(phase="prefill", strategy="tp")
    points = _prefill_points()
    _collected_cell(tmp_path, cell, points)
    plan = _sglang_plan(cell)
    # The generic template refuses a cached prefill row whose native regime is not "real_prefix".
    plan.capability.template_id = template_id

    rows = aggregate_cell(plan, cell, tmp_path, expected_attempt_id=FAKE_ATTEMPT_ID)

    assert [row["kv_seed_regime"] for row in rows] == ["n/a"] * len(points)  # the formal prefill label
    assert _policy_columns(rows) == {EXPECTED_POLICY_COLUMNS}
    selected = select_native_measurements(_validate(cell, tmp_path), cell_id=cell.cell_id)
    assert [measurement.kv_seed_regime for measurement in selected] == EXPECTED_REGIMES["prefill"]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_agg_artifact_passes_the_gate_in_agg_mode_and_no_cell(tmp_path, phase):
    cell = _cell(phase=phase, strategy="tp")
    pod = _pod(tmp_path, cell)
    output_path = str(pod / "benchmark.json")
    payloads = _rank_artifacts("agg", _agg_points(), output_path=output_path, cell=cell)

    written = artifact.write_artifacts(output_path, payloads)

    assert _gate(written["rank_files"], "agg").returncode == GATE_ACCEPT
    # AISim launches one phase per cell, so the request of a cell asks for one phase and an agg file never
    # echoes it ...
    echo = selfbench_host.refusal("echo", rank=0, request_file=REQUEST_FILENAME, fields="workload.phases")
    assert _refusal_of(cell, tmp_path) == selfbench_host.refusal(
        "evidence", cell_id=cell.cell_id, folder=pod, error=echo
    )
    # ... and a gate started for one phase refuses it as well.
    assert _gate(written["rank_files"], phase).returncode == GATE_INVALID


# ---------------------------------------------------------------------------------------------------------------
# The power window of a point: what the two boundary lines of the leader and the batch lines give
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("issue", "reason"),
    [
        ("none", None),
        ("follower_missing", "rank_steps_mismatch"),
        ("follower_wrong_requests", "rank_steps_mismatch"),
        ("follower_drift", "latency_drift"),
        ("follower_no_copy", "latency_evidence_invalid"),
        ("gpu_mapping", "gpu_mapping_unavailable"),
        ("counter_reset", "counter_reset"),
        ("short", "window_short"),
        ("nvml", "nvml_error"),
        ("longer_request", "window_short"),
        ("one_rank_twice", "rank_steps_mismatch"),
    ],
)
def test_a_decode_power_window_needs_the_steps_of_every_tensor_parallel_rank(issue, reason):
    run = "pw-decode-run"
    rids = [f"{run}-{slot}" for slot in range(4)]
    point = {"point_type": "decode", "batch_size": 4}
    headers = {
        "leader": {"gpu_uuid": "GPU-a", "ranks": {"attn_tp_rank": 0}},
        "follower": {"gpu_uuid": "GPU-b", "ranks": {"attn_tp_rank": 1}},
    }
    # FAKE: sixteen decode steps of 250 ms on both ranks.
    batches = {
        name: [
            {
                "forward_iter": i,
                "mode": "DECODE",
                "rids": rids[:],
                "copy_done": True,
                "out_ts": 0.25 * i,
                "launch_ts": 0.25 * i - 0.1,
            }
            for i in range(1, 17)
        ]
        for name in headers
    }

    def boundary(event, step, energy):
        return {
            "event": event,
            "run": run,
            "forward_iter": step,
            "t0": 0.25 * step,
            "t1": 0.25 * step + 0.0001,
            "gpus": [{"gpu_uuid": uuid, "energy_mj": energy} for uuid in ("GPU-a", "GPU-b")],
        }

    # FAKE: the window opens at step 3 and closes at step 13, with 750 J on each GPU between the two.
    events = [boundary("open", 3, 1500), boundary("close", 13, 751500)]
    if issue == "follower_missing":
        batches["follower"].pop(7)
    if issue == "follower_wrong_requests":
        batches["follower"][7]["rids"][-1] = "foreign"
    if issue == "follower_drift":
        for offset, line in enumerate(batches["follower"][8:], 1):
            line["out_ts"] += offset * 0.1
    if issue == "follower_no_copy":
        batches["follower"][7]["copy_done"] = False
    if issue == "gpu_mapping":
        headers["follower"]["gpu_uuid"] = "GPU-c"
    if issue == "one_rank_twice":
        # Both logs are of tensor-parallel rank 0: the steps of rank 1 were not recorded.
        headers["follower"]["ranks"]["attn_tp_rank"] = 0
    if issue == "counter_reset":
        events[-1]["gpus"][1]["energy_mj"] = 1000
    if issue == "short":
        events[-1].update(t0=2.0, t1=2.0001)
    if issue == "nvml":
        events[-1]["error"] = "nvml_error"
    # The length a window must have is the one the request asks for.
    minimum = 3.0 if issue == "longer_request" else 2.0

    power, diagnostics = artifact.power_window(
        point, events, headers, batches, "leader", run, minimum_seconds=minimum, decode_outputs=17
    )

    assert power["unavailable_reason"] == reason
    if reason is None:
        assert power["window_iterations"] == 10
        assert power["kv_drift_tokens"] == 40
        assert power["window_s"] == 2.5
        assert sum(entry["energy_wms"] for entry in power["gpu_energy"]) == 1500000
        assert len(diagnostics["step_wall_times_by_scheduler"]["follower"]) == 10
    else:
        assert power == artifact.unavailable_power(reason)
