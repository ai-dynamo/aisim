# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The cases of the engine arguments and their expected values follow the tests of ai-dynamo/dynamo (Apache-2.0,
# https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/tests/test_vllm_unit.py (``TestBenchmarkConfig``
# and the worker-extension and cudagraph_metrics cases) at 77723136624bbcb3270725443f9026dcd6f45d27. See
# THIRD_PARTY_NOTICES.md.

"""Tests of ``runtime/vllmbench_launcher.py``. No GPU and no engine are involved.

The launcher, the shared driver and every module they import are the real ones, loaded flat from the runtime directory
as the pod loads them. The file has two parts.

Without vLLM
    A launch from its command line to its result files, against the FAKE vLLM of ``_fake_vllm_engine.py``. Every result
    is held by the validators of the contract with the real rules of the backend.

With vLLM
    Guarded with ``require_real_vllm()``: the launcher's arguments against vLLM's real parser and the config vLLM
    builds, up to but not including the start of an engine.
"""

from __future__ import annotations

import asyncio
import dataclasses
import gc
import json
import os
import pickle
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit.collector._fake_vllm_engine import RUNTIME, World, install, worker_answer
from tests.unit.collector._real_vllm import require_real_vllm

# isort: split
import selfbench_artifact
import selfbench_contract as contract
import selfbench_driver as driver
import vllmbench_grid as grid
import vllmbench_launcher as launcher
import vllmbench_points as points_module
import vllmbench_reports as reports
import vllmbench_rules as rules
import vllmbench_timing as timing

pytestmark = pytest.mark.unit

MODULE_PATH = RUNTIME / "vllmbench_launcher.py"
MODEL = "Qwen/Qwen3-0.6B"
ENGINE_VARIABLES = (
    *rules.MEASUREMENT_ENV,
    launcher.ENV_NO_USAGE_STATS,
    launcher.ENV_WORKER_METHOD,
    launcher.ENV_STARTUP_PLAN,
    points_module.ENV_GC_POLICY,
    points_module.ENV_GC_FREEZE_INTERVAL,
)
PASSED = contract.DETAIL_TIME_BUDGET_PASSED


# ---------------------------------------------------------------------------------------------------------------
# A launch against the FAKE vLLM
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_process(monkeypatch):
    """No test reads an engine variable of the session it runs in, and what a launch changes is put back."""
    for name in (*ENGINE_VARIABLES, *contract.RETIRED_ENV_NAMES):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    monkeypatch.setattr(sys, "path", list(sys.path))
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    yield
    for signum, handler in handlers.items():
        signal.signal(signum, handler)


def _request(tmp_path: Path, *phases: str, dp: int = 1, tp: int = 1, moe: bool = False, **changes) -> dict:
    """A request of the collector's form. ``changes`` maps a field, with ``__`` for a dot, to its value."""
    document = {
        "schema": contract.REQUEST_SCHEMA,
        "schema_version": contract.REQUEST_SCHEMA_VERSION,
        "run": {
            "cell_id": "cell",
            "plan_sha256": "a" * 64,
            "attempt_id": "attempt-0",
            "output_path": str(tmp_path / "results" / "benchmark.json"),
            "time_budget_seconds": 600,
        },
        "target": {
            "backend": "vllm",
            "backend_version": "0.35.0",
            "model": {"path": "/models/fake", "served_name": "fake", "revision": None, "has_expert_layers": moe},
            "layout": {
                "tp": tp,
                "pp": 1,
                "dp": dp,
                "cp": 1,
                "moe_tp": 1,
                "moe_ep": tp * dp if moe else 1,
                "nodes": 1,
            },
        },
        "engine": {"kv_cache_dtype": "bfloat16", "limits": {}, "graphs": {}, "options": {"vllm": {}}},
        "workload": {
            "phases": list(phases or ("decode",)),
            "points": {
                "caps": {
                    "prefill_new_token_samples": 2,
                    "prefill_cached_token_samples": 2,
                    "prefill_batch_size_samples": 1,
                    "decode_context_token_samples": 4,
                    "decode_batch_size_samples": 3,
                }
            },
        },
        "content": {"dataset": {"uri": str(_dataset(tmp_path))}},
        "state": {"prefill_prefix": "real"},
        "measurement": {"clock": "auto"},
    }
    for path, value in changes.items():
        *blocks, key = path.split("__")
        block = document
        for name in blocks:
            block = block.setdefault(name, {})
        block[key] = value
    return document


def _dataset(tmp_path: Path) -> Path:
    path = tmp_path / "inputs" / "conversations.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps([{"conversations": [{"value": "FAKE text " * 20}]}]))
    return path


def _command(request: dict) -> list[str]:
    """vLLM's arguments as the collector writes them for the request."""
    layout = request["target"]["layout"]
    argv = ["--model", "/models/fake", "--served-model-name", "fake", "--tensor-parallel-size", str(layout["tp"])]
    if layout["dp"] > 1:
        argv += ["--data-parallel-size", str(layout["dp"]), "--data-parallel-backend", "mp"]
    if layout["moe_ep"] > 1:
        argv += ["--enable-expert-parallel"]
    return [*argv, "--kv-cache-dtype", "bfloat16", "--distributed-executor-backend", "mp", "--no-enable-log-requests"]


@dataclasses.dataclass
class Launch:
    """What a launch left behind."""

    world: World
    code: int
    lines: list[str]
    ranks: list[dict]
    merged: dict | None
    folder: Path

    @property
    def result(self) -> dict:
        return self.ranks[0]

    @property
    def error(self) -> tuple[str, str | None]:
        return self.result["error"]["reason"], self.result["error"]["detail"]

    @property
    def rows(self) -> int:
        return len(self.result["results"])


@pytest.fixture
def launch(tmp_path, monkeypatch, capsys):
    """Run one launch and hold its files with the validators of the contract and the real rules."""
    step = launcher.VllmSession._step

    def run(
        request: dict | None = None,
        *arguments: str,
        world: World | None = None,
        argv: list | None = None,
        beside: set[str] = frozenset(),
    ):
        request = _request(tmp_path) if request is None else request
        world = World() if world is None else world
        world.experts = world.experts or request["target"]["model"]["has_expert_layers"]

        def counted(session):
            # The launcher has just read every report that was written so far.
            world.turns += 1
            step(session)

        install(monkeypatch, world)
        monkeypatch.setattr(driver, "FINAL_WAIT_SECONDS", 0.0)
        monkeypatch.setattr(launcher, "POLL_SECONDS", 0.0005)
        monkeypatch.setattr(launcher, "GRACE_SECONDS", 0.1)
        monkeypatch.setattr(launcher.VllmSession, "_step", counted)
        clock = SimpleNamespace(**{name: getattr(time, name) for name in ("sleep", "strftime", "gmtime")})
        clock.monotonic = world.monotonic
        monkeypatch.setattr(driver, "time", clock)
        path = tmp_path / "inputs" / "request.json"
        path.write_text(json.dumps(request))
        command = _command(request) if argv is None else argv
        code = launcher.main(["--request", str(path), "--", *command, *arguments])
        return _read(world, code, request, capsys, beside)

    return run


def _read(world: World, code: int, request: dict, capsys, beside: set[str]) -> Launch:
    folder = Path(request["run"]["output_path"]).parent
    ranks = request["target"]["layout"]["dp"]
    paths = [Path(selfbench_artifact.rank_output_path(request["run"]["output_path"], rank)) for rank in range(ranks)]
    results = [json.loads(path.read_text()) for path in paths]
    for result in results:
        contract.validate_result(result, rules.RULES)
        assert result["request"] == request
        if "grid" in result:
            again = rules.RULES.grid(result["grid"]["inputs"])
            assert again["digest"] == result["grid"]["digest"]
            planned = [{**point, "sample_reasons": None} for point in again["points"]]
            rows = [{**row["point"], "sample_reasons": None} for row in result["results"]]
            assert rows == planned[: len(rows)]
    contract.validate_rank_set(results, rules.RULES)
    assert code == contract.exit_code(results[0]["status"], (results[0]["error"] or {}).get("reason"))
    merged_path = Path(selfbench_artifact.merged_output_path(str(paths[0])))
    merged = None
    if merged_path.exists():
        merged = json.loads(merged_path.read_text())
        files = [contract.file_entry(path.name, path.read_bytes()) for path in paths]
        contract.validate_merged(merged, results, files, rules.RULES)
    # The engine was ended, its loop was closed and its socket is gone, however the launch ended.
    if world.engine is not None:
        assert len(world.engine.shutdowns) == 1 and world.engine.output_handler.get_loop().is_closed()
    names = {path.name for path in folder.iterdir()}
    assert names - {path.name for path in (*paths, merged_path)} <= {reports.REPORTS_FOLDER, *beside}
    return Launch(world, code, capsys.readouterr().err.splitlines(), results, merged, folder)


def _said(launch: Launch, text: str) -> bool:
    return any(line.startswith("[vllmbench] ") and text in line for line in launch.lines)


# ---------------------------------------------------------------------------------------------------------------
# Complete runs
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("phases", [("prefill",), ("decode",), ("prefill", "decode")], ids="+".join)
def test_a_complete_run_measures_every_point_on_every_rank(tmp_path, launch, phases, ranks):
    done = launch(_request(tmp_path, *phases, dp=ranks, moe=ranks > 1))

    assert done.code == 0
    assert done.merged["status"] == "complete"
    assert done.rows == done.result["grid"]["expected_points"] > 1
    assert {row["point"]["point_type"] for row in done.result["results"]} == set(phases)
    for rank, result in enumerate(done.ranks):
        native = result["engine"]["native"]
        assert result["engine"]["layout"]["dp_rank"] == rank
        assert [entry["end"]["timing"]["status"] for entry in native["ranks"]] == ["complete"] * ranks
        assert native["planning"]["limits"]["max_model_len"] == 512
        assert [worker["dp_rank"] for worker in native["workers"]] == list(range(ranks))
        assert native["unobserved_ranks"] == []
        assert {row["verdict"] for row in result["checks"]} == {"pass"}
    # Both orders of the driver end the engine before the files of a run that ended by itself.
    assert done.world.calls[-1] == "shutdown"
    assert done.world.engine.shutdowns == [15.0]
    assert _said(done, "complete: wrote ")


def test_what_vllm_and_the_scheduler_are_given(tmp_path, launch):
    request = _request(tmp_path, dp=2, moe=True)
    done = launch(request)

    args, config, run_id = done.world.engine_args, done.world.config, done.result["run"]["run_id"]
    assert args.scheduler_cls == config.scheduler_config.scheduler_cls == "vllmbench_scheduler.VllmBenchScheduler"
    assert args.worker_extension_cls == "vllmbench_worker.FpmBenchmarkWorkerExtension"
    assert (args.worker_cls, args.distributed_executor_backend) == ("auto", "mp")
    assert (args.cudagraph_metrics, args.enable_log_requests) == (True, False)
    assert args.enable_logging_iteration_details is True
    # vLLM keys its compile cache by the entries, so the settings of the benchmark are none of them.
    assert config.additional_config == {}
    folder = done.folder / "vllmbench-reports" / run_id
    data = Path(request["content"]["dataset"]["uri"])
    benchmark = done.world.benchmark
    started = benchmark.pop("deadline") - 600
    assert abs(started - time.monotonic()) < 120
    assert benchmark == {
        "run_id": run_id,
        "request": contract.read_request(request),
        "reports": str(folder),
        "clock": "auto",
        "clock_reason": None,
        "dataset": {
            "path": str(data),
            "sha256": contract.sha256_hex(data.read_bytes()),
            "url": None,
            "downloaded": False,
            "cache_dir": None,
        },
        "dataset_problem": None,
        "sync_endpoint": f"ipc://{launcher._socket_path(run_id)}",
        "gc": {"policy": "default", "freeze_interval_seconds": 60.0},
    }
    assert json.loads((folder / "go.json").read_text()) == {"run_id": run_id, "digest": done.result["grid"]["digest"]}
    assert sorted(path.name for path in folder.iterdir()) == ["go.json", "rank0.jsonl", "rank1.jsonl"]
    assert done.world.kwargs["enable_log_requests"] is False
    assert ("collective_rpc", ("fpm_engine_probe", None, (), None)) in done.world.calls
    assert done.result["producer"] == {"name": "aisim_vllmbench", "version": 2, "backend": "vllm", "variant": None}
    assert done.result["engine"]["argv"] == _command(request)
    assert done.result["engine"]["native"]["launcher"] == {
        "scheduler_cls": "vllmbench_scheduler.VllmBenchScheduler",
        "worker_cls": "auto",
        "worker_extension_cls": "vllmbench_worker.FpmBenchmarkWorkerExtension",
        "distributed_executor_backend": "mp",
        "cudagraph_metrics_auto_enabled": True,
        "iteration_details": True,
        "shutdown_window_seconds": 15.0,
        "tested_releases": list(rules.TESTED_RELEASES),
        "release_tested": "0.35.0" in rules.TESTED_RELEASES,
    }


def test_the_variables_of_the_processes_vllm_starts(tmp_path, launch, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "1")
    monkeypatch.setenv("PYTHONPATH", "/first")
    environment = {"VLLM_BATCH_INVARIANT": "1"}
    request = _request(
        tmp_path,
        engine__environment=environment,
        measurement__gc_policy="freeze",
        engine__options={"vllm": {"gc_freeze_interval_seconds": 7}},
    )
    done = launch(request)

    assert done.code == 0
    assert {name: os.environ.get(name) for name in ENGINE_VARIABLES if name in os.environ} == {
        "VLLM_BATCH_INVARIANT": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_ENABLE_STARTUP_PLAN": "0",
        "VLLMBENCH_GC_POLICY": "freeze",
        "VLLMBENCH_GC_FREEZE_INTERVAL_S": "7.0",
    }
    assert os.environ["PYTHONPATH"] == os.pathsep.join(["/first", str(RUNTIME)])
    assert done.world.engine_args.worker_extension_cls == "vllmbench_worker.FpmBenchmarkWorkerExtension"
    assert done.world.benchmark["gc"] == {"policy": "freeze", "freeze_interval_seconds": 7.0}
    assert done.result["checks"][0] == {
        "rule": "environment.VLLM_BATCH_INVARIANT",
        "verdict": "pass",
        "requested": "1",
        # What the pod was given: the launcher sets the declared value afterwards.
        "resolved": None,
    }


PROTOCOL_CASES = {
    # phases, ranks, experts, changes -> source, prefix (resolved, method), context (resolved, method, reason)
    "prefill": (("prefill",), False, {}, "seeded_token_ids", ("real", "real_prefix"), (None, None, None)),
    "prefill_moe": (("prefill",), True, {}, "dataset_text", ("real", "real_prefix"), (None, None, None)),
    "prefill_synthetic": (
        ("prefill",),
        False,
        {"state__prefill_prefix": "synthetic"},
        "seeded_token_ids",
        ("synthetic", "fake_prefix"),
        (None, None, None),
    ),
    "decode_dense": (
        ("decode",),
        False,
        {},
        "seeded_token_ids",
        (None, None),
        ("synthetic", None, "dense_model_content_insensitive"),
    ),
    "decode_warmed": (("decode",), True, {}, "dataset_text", (None, None), ("real", "shared_chains", None)),
    "decode_flag_off": (
        ("decode",),
        False,
        {"state__decode_context": "synthetic"},
        "seeded_token_ids",
        (None, None),
        ("synthetic", None, "flag_off"),
    ),
    "decode_dataset_text": (
        ("decode",),
        False,
        {"content__source": "dataset_text"},
        "dataset_text",
        (None, None),
        ("synthetic", None, "dense_model_content_insensitive"),
    ),
}


@pytest.mark.parametrize("case", PROTOCOL_CASES)
def test_the_protocol_of_a_run(tmp_path, launch, case):
    phases, moe, changes, source, prefix, context = PROTOCOL_CASES[case]
    done = launch(_request(tmp_path, *phases, moe=moe, **changes))

    assert done.code == 0, done.lines
    protocol = done.result["protocol"]
    assert protocol["content"] == {
        "source": source,
        "seed": done.world.benchmark["request"]["content"]["seed"],
        "identity": "coordinate_rank_slot_v1",
        "token_range": {"vocab_size": 1000},
        "dataset": {
            **done.world.benchmark["dataset"],
            "collection_pool": "conversation_sha256_even",
            "conversations": 3,
        }
        if source == "dataset_text"
        else None,
    }
    state = protocol["state"]
    assert (state["prefill_prefix"]["resolved"], state["prefill_prefix"]["method"]) == prefix
    assert tuple(state["decode_context"][key] for key in ("resolved", "method", "reason")) == context
    assert protocol["warmup"] == {"iterations": 5, "prompt_tokens": 256}
    assert protocol["ranks"] == {"alignment": None}
    assert protocol.get("prefill") == (
        {"samples": 1, "basis": "schedule_to_output"} if phases == ("prefill",) else None
    )
    assert protocol.get("decode") == (
        {"raw_steps": 4, "kept_steps": [1, 2, 3], "reduction": "upper_median", "basis": "inter_output"}
        if phases == ("decode",)
        else None
    )


def test_a_run_without_warm_up_iterations_has_no_prompt_length(tmp_path, launch):
    done = launch(_request(tmp_path, dp=2, moe=True, measurement__warmup_iterations=0, measurement__decode_repeats=2))

    assert done.result["protocol"]["warmup"] == {"iterations": 0, "prompt_tokens": None}
    assert done.result["protocol"]["decode"]["kept_steps"] == [1, 2]
    assert done.result["protocol"]["ranks"] == {"alignment": "barrier"}


def test_a_points_file_is_planned_as_it_is_written(tmp_path, launch):
    manifest = {"schema_version": 1, "prefill": [], "decode": [{"batch_size": 2, "total_kv_read_tokens": 64}]}
    text = json.dumps(manifest)
    request = _request(tmp_path)
    request["workload"]["points"] = {
        "source": "manifest",
        "manifest": text,
        "sha256": contract.sha256_hex(text.encode()),
    }
    done = launch(request)

    assert done.code == 0
    assert [row["point"]["total_kv_read_tokens"] for row in done.result["results"]] == [64]
    assert done.result["grid"]["source"] == "manifest"


def test_two_workers_of_one_rank_are_asked_and_a_missing_one_is_named(tmp_path, launch):
    def one_silent(_core):
        return [[worker_answer(0, 1)]]

    assert launch(_request(tmp_path, tp=2)).result["engine"]["host"]["gpu_count"] == 2
    silent = launch(_request(tmp_path, tp=2), world=World(probe=one_silent)).result["engine"]
    assert [worker["worker_rank"] for worker in silent["native"]["workers"]] == [1]
    assert silent["native"]["unobserved_ranks"] == [0]


def test_points_that_cannot_be_warmed_are_said_once(tmp_path, launch):
    def small_pool(_rank, payload):
        payload["planning"]["limits"]["usable_blocks_with_watermark"] = 40
        payload["planning"]["limits"]["usable_blocks_without_watermark"] = 40
        planned = grid.plan(grid.grid_inputs(contract.read_request(request), payload["planning"]))
        payload.update(digest=planned.digest, expected_points=len(planned.points))
        core.plan = planned

    world = World(experts=True, change={"plan": small_pool})
    request = _request(tmp_path, dp=2, moe=True)
    core = SimpleNamespace(plan=None)
    world.at["planned"] = lambda engine: setattr(engine, "plan", core.plan)
    done = launch(request, world=world)

    assert done.code == 0, done.lines
    assert done.result["grid"]["excluded"]
    lines = [line for line in done.lines if "left out" in line]
    assert len(lines) == 1 and "state_preparation_unavailable" in lines[0]
    assert sum("planned " in line for line in done.lines) == 1


# ---------------------------------------------------------------------------------------------------------------
# The clock
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("clock", "world", "requested", "reason"),
    [
        ("auto", {}, "auto", None),
        ("gpu", {}, "cuda-event", None),
        ("host", {}, "host", "disabled_by_flag"),
        ("auto", {"version": "0.34.0"}, "host", "vllm_version_below_0.35.0"),
        ("auto", {"gate": False}, "host", "gate:gpu_iteration_timing"),
        ("auto", {"batches": 3}, "host", "record_order_hazard"),
    ],
)
def test_the_clock_is_settled_before_the_engine_is_built(tmp_path, launch, clock, world, requested, reason):
    world = World(**world)
    request = _request(tmp_path, dp=2, moe=True, measurement__clock=clock, target__backend_version=world.version)
    done = launch(request, world=world)

    assert done.code == 0, done.lines
    gpu = reason is None
    assert (done.world.benchmark["clock"], done.world.benchmark["clock_reason"]) == (requested, reason)
    assert done.world.config.observability_config.enable_logging_iteration_details is gpu
    assert done.world.kwargs["disable_log_stats"] is gpu
    assert [logger.__name__ for logger in done.world.kwargs["stat_loggers"]] == ["QuietStatLogger"] * gpu
    assert done.result["protocol"]["timing"] == {
        "metric": "gpu_time" if gpu else "wall_time",
        "clock": "gpu" if gpu else "host",
        "requested": clock,
        "status": "complete" if gpu else "unavailable",
        "reason": reason,
    }
    assert done.result["engine"]["native"]["timing"]["reason"] == reason
    assert all(("gpu_time" in row["fpms"][0]) is gpu for row in done.result["results"])


def test_iteration_details_of_the_command_are_switched_off_on_the_host_clock(tmp_path, launch):
    done = launch(_request(tmp_path, measurement__clock="host"), "--enable-logging-iteration-details")

    assert done.code == 0
    assert done.world.engine_args.enable_logging_iteration_details is False


@pytest.mark.parametrize(
    ("world", "text"),
    [
        ({"gate": False}, "vLLM gives no GPU time for this run: gate:gpu_iteration_timing"),
        ({"batches": 3}, "is not supported with --data-parallel-size 2 with 3 concurrent batches"),
    ],
)
def test_a_required_gpu_clock_that_cannot_be_had_is_refused_before_the_engine(tmp_path, launch, world, text):
    done = launch(_request(tmp_path, dp=2, moe=True, measurement__clock="gpu"), world=World(**world))

    assert done.code == 64 and done.world.engine is None
    assert done.error[0] == "rejected" and text in done.error[1]


def test_a_rank_without_gpu_timing_puts_the_group_on_the_host_clock_or_fails_it(tmp_path, launch):
    def no_timing(rank, payload):
        if rank == 1:
            payload["timing"] = {"enabled": False, "reason": "gate:collect_stats"}

    required = launch(
        _request(tmp_path, dp=2, moe=True, measurement__clock="gpu"), world=World(change={"facts": no_timing})
    )
    assert required.code == 64
    assert required.error[0] == "resolved_facts_mismatch"
    assert "measurement.clock: vLLM gives no GPU time for this run: rank 1: gpu_timing" in required.error[1]

    # The plan of a rank must not say another clock than the group settled on.
    changed = launch(_request(tmp_path, dp=2, moe=True), world=World(change={"facts": no_timing}))
    assert changed.code == 65
    assert changed.error == ("vllm:gpu_timing_invalid", "rank 0 changed its clock after it reported its facts: None")


def test_gpu_timing_that_ends_invalid_fails_the_run_and_keeps_its_rows(tmp_path, launch):
    def invalid(rank, payload):
        payload["timing"].update(status="invalid", reason="FAKE reason")

    done = launch(world=World(change={"end": invalid}))

    assert (done.code, done.error) == (65, ("vllm:gpu_timing_invalid", "rank 0: invalid: FAKE reason"))
    assert done.rows == done.result["grid"]["expected_points"]
    assert done.result["engine"]["native"]["ranks"][0]["end"]["timing"]["status"] == "invalid"


# ---------------------------------------------------------------------------------------------------------------
# Refusals before the engine
# ---------------------------------------------------------------------------------------------------------------


REFUSED_ARGUMENTS = {
    "mode": (
        ["--benchmark-mode", "decode"],
        "--benchmark-mode is no argument of a run: workload.phases of the request",
    ),
    "underscores": (["--benchmark_timeout=5"], "--benchmark-timeout is no argument of a run: run.time_budget_seconds"),
    "abbreviated": (["--benchmark-ti", "5"], "--benchmark-ti is no argument of a run: the request decides"),
    "prefill_cap": (["--prefill-max-new-token-samples", "4"], "workload.points.caps.prefill_new_token_samples"),
    "prefix_cap": (["--prefix-max-batch-size-samples", "4"], "workload.points.caps.prefill_batch_size_samples"),
    "decode_cap": (["--decode-max-batch-size-samples", "4"], "workload.points.caps.decode_batch_size_samples"),
    "config": (["--config", "file.yaml"], "--config is not supported"),
    "config_equals": (["--config=file.yaml"], "--config is not supported"),
    "extension": (["--worker-extension-cls", "own.Extension"], "--worker-extension-cls own.Extension is not supported"),
    "scheduler": (["--scheduler-cls", "own.Scheduler"], "--scheduler-cls own.Scheduler is not supported"),
    "executor": (["--distributed-executor-backend", "uni"], "--distributed-executor-backend uni is not supported"),
    "ray": (["--distributed-executor-backend", "ray"], "--distributed-executor-backend ray is not supported"),
    "external_lb": (["--data-parallel-external-lb"], "external and hybrid load balancing are not supported"),
    "hybrid_lb": (["--data-parallel-hybrid-lb"], "external and hybrid load balancing are not supported"),
    "dp_rank": (["--data-parallel-rank", "0"], "--data-parallel-rank is not supported"),
    "dp_start_rank": (["--data-parallel-start-rank", "0"], "--data-parallel-start-rank is not supported"),
    "local_ranks": (["--data-parallel-size-local", "3"], "more than one node is not supported"),
    "nodes": (["--nnodes", "2"], "more than one node is not supported"),
    "speculation": (["--speculative-config", "{}"], "speculative decoding is not supported in a run with a decode"),
}


@pytest.mark.parametrize("case", REFUSED_ARGUMENTS)
def test_an_argument_the_benchmark_cannot_run_with_is_rejected(launch, case):
    arguments, text = REFUSED_ARGUMENTS[case]
    done = launch(None, *arguments)

    assert done.code == 64 and done.world.engine is None
    assert done.error[0] == "rejected" and text in done.error[1]
    assert not {"engine", "protocol", "grid"} & set(done.result)


def test_every_replaced_flag_names_a_field_of_the_request(tmp_path):
    document = contract.read_request(_request(tmp_path))
    for flag, field in launcher._REPLACED_FLAGS.items():
        assert flag.startswith(launcher._REPLACED_FLAG_PREFIXES)
        block = document
        names = field.split(".")
        for name in names[:2] if field.startswith("engine.options.") else names:
            block = block[name]
        assert field in launcher._argument_problem([flag])
    assert launcher._REPLACED_FLAGS["--benchmark-hybrid-live-state"].rpartition(".")[2] in rules.OPTIONS
    # The value of a flag is no flag, and a flag of vLLM that only looks alike goes through.
    assert (
        launcher._argument_problem(["--model", "benchmark-mode", "--config-format", "auto", "--max-num-seqs"]) is None
    )


def test_speculative_decoding_is_no_matter_of_a_prefill_run(tmp_path, launch):
    assert launch(_request(tmp_path, "prefill"), "--speculative-config", "{}").code == 0


def test_a_scheduler_that_names_the_benchmarks_and_a_worker_class_are_kept(tmp_path, launch):
    worker_cls, scheduler_cls = rules.OBSERVERS["execution"]
    request = _request(tmp_path, engine__options={"vllm": {"observer": "execution"}})
    done = launch(request, "--worker-cls", worker_cls, "--scheduler-cls", scheduler_cls)

    native = done.result["engine"]["native"]["launcher"]
    assert (native["worker_cls"], native["scheduler_cls"]) == (worker_cls, scheduler_cls)


def test_random_recurrent_state_needs_its_own_worker_class(tmp_path, launch):
    request = _request(tmp_path, engine__options={"vllm": {"recurrent_state": "random"}})
    done = launch(request, world=World(at={"build": lambda core: core.die()}))
    assert done.world.engine_args.worker_cls == "vllmbench_worker.BenchmarkWorker"

    refused = launch(request, "--worker-cls", "own.Worker")
    assert refused.error[0] == "rejected" and "--worker-cls own.Worker is not supported" in refused.error[1]


def test_a_command_without_an_executor_gets_mp(tmp_path, launch):
    done = launch(argv=["--model", "/models/fake", "--kv-cache-dtype", "bfloat16"])

    assert done.code == 0
    assert done.world.engine_args.distributed_executor_backend == "mp"


def test_data_parallel_ranks_of_a_model_vllm_calls_dense_are_rejected(tmp_path, launch):
    def dense(config):
        config.model_config.is_moe = False

    done = launch(_request(tmp_path, dp=2, moe=True), world=World(edit_config=dense))
    assert done.code == 64
    assert "--data-parallel-size 2 is not supported for a model without expert layers" in done.error[1]


@pytest.mark.parametrize(
    ("changes", "arguments", "row"),
    [
        ({}, ["--tensor-parallel-size", "2"], "layout: "),
        (
            {"target__model": {"path": "/m", "served_name": "m", "revision": None, "has_expert_layers": True}},
            [],
            "expert",
        ),
        ({"engine__kv_cache_dtype": "fp8"}, [], "kv_cache.argument: "),
        ({"engine__prefix_cache": True}, ["--no-enable-prefix-caching"], "kv_cache.prefix_cache: "),
        ({"engine__limits": {"max_num_seqs": 4}}, [], "limits.max_num_seqs: "),
        ({"engine__options": {"vllm": {"async_scheduling": False}}}, [], "scheduler.async_scheduling: "),
        ({"engine__graphs": {"policy": "explicit", "decode_batch_sizes": [1, 4]}}, [], "graphs.decode_batch_sizes: "),
        ({"target__backend_version": "0.35.1"}, [], "release: "),
    ],
    ids=["layout", "experts", "kv_dtype", "prefix_cache", "limit", "async", "graphs", "release"],
)
def test_a_config_that_is_not_the_requested_one_fails_before_the_engine(tmp_path, launch, changes, arguments, row):
    world = World()
    request = _request(tmp_path, **changes)
    if request["target"]["model"]["has_expert_layers"]:
        world.arguments, world.edit_config = {}, lambda config: vars(config.model_config.hf_config).pop("num_experts")
    done = launch(request, *arguments, world=world)

    assert done.code == 64 and done.world.engine is None
    assert done.error[0] == "resolved_facts_mismatch" and row in done.error[1]
    # Every row is recorded when one of them fails, although there is no engine block.
    assert "fail" in {check["verdict"] for check in done.result["checks"]}
    assert len(done.result["checks"]) > 1 and "engine" not in done.result


def test_a_vllm_that_lost_a_part_of_its_config_is_found_before_the_engine(launch):
    world = World(edit_config=lambda config: delattr(config.attention_config, "use_trtllm_attention"))
    done = launch(world=world)

    assert (done.code, done.error[0]) == (65, "vllm:engine_facts_unreadable")
    assert "use_trtllm_attention" in done.error[1] and done.world.engine is None


def test_a_limit_vllm_lowers_is_recorded_and_the_run_goes_on(tmp_path, launch):
    done = launch(_request(tmp_path, engine__limits={"max_num_seqs": 12}))

    assert done.code == 0
    assert {row["rule"]: row["verdict"] for row in done.result["checks"]}["limits.max_num_seqs"] == "adjusted"


@pytest.mark.parametrize(
    ("changes", "moe", "text"),
    [
        ({"engine__options": {"vllm": {"gc_freeze_interval_seconds": 5}}}, False, "gc_freeze_interval_seconds"),
        ({"state__decode_context": "real"}, False, "state.decode_context = real is not supported for a model without"),
        (
            {"content__source": "seeded_token_ids"},
            True,
            "content.source = seeded_token_ids cannot give the real decode context",
        ),
        ({"measurement__power_window_seconds": 1.0}, False, "a vLLM run has no power window"),
    ],
    ids=["joined_option", "real_dense", "seeded_moe", "capability"],
)
def test_a_request_the_backend_cannot_run_is_rejected(tmp_path, launch, changes, moe, text):
    done = launch(_request(tmp_path, moe=moe, **changes))

    assert done.code == 64 and done.world.engine is None
    assert done.error[0] == "rejected" and text in done.error[1]


@pytest.mark.parametrize(
    ("manifest", "text"),
    [
        ({"schema_version": 1, "prefill": [], "decode": []}, "holds no point for this phase"),
        ({"schema_version": 1, "prefill": [], "decode": [{"batch_size": 0, "total_kv_read_tokens": 4}]}, "decode[0]"),
    ],
)
def test_a_points_file_that_cannot_run_is_rejected_before_vllm_is_asked(tmp_path, launch, manifest, text):
    request = _request(tmp_path)
    written = json.dumps(manifest)
    request["workload"]["points"] = {
        "source": "manifest",
        "manifest": written,
        "sha256": contract.sha256_hex(written.encode()),
    }
    done = launch(request)

    assert done.code == 64 and done.world.calls == []
    assert "--fpm-benchmark-points-file cannot run on vLLM" in done.error[1] and text in done.error[1]


@pytest.mark.parametrize(
    ("version", "text"),
    [("0.32.1", "vLLM 0.32.1 is not supported: "), ("dev", "vLLM dev is no release: ")],
)
def test_an_installed_release_below_the_floor_is_rejected(tmp_path, launch, version, text):
    done = launch(world=World(version=version))
    assert done.code == 64 and done.error[0] == "rejected" and done.error[1].startswith(text)


def test_an_untested_release_is_said_and_runs(tmp_path, launch, monkeypatch):
    monkeypatch.setattr(rules, "TESTED_RELEASES", ("0.35.0",))
    done = launch(_request(tmp_path, target__backend_version="0.36.0"), world=World(version="0.36.0"))
    assert done.code == 0
    assert _said(done, "vLLM 0.36.0 is not a tested release (tested: 0.35.0); the run goes on")
    assert done.result["engine"]["native"]["launcher"]["release_tested"] is False
    assert not _said(launch(), "not a tested release")


def test_an_undeclared_engine_variable_ends_the_run_with_its_row(launch, monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    done = launch()

    assert (done.code, done.error[0], done.world.calls) == (64, "undeclared_engine_environment", [])
    assert [(row["rule"], row["verdict"]) for row in done.result["checks"]] == [
        ("environment.VLLM_BATCH_INVARIANT", "fail")
    ]


def test_a_retired_name_in_the_pod_changes_nothing_and_is_recorded(launch, monkeypatch):
    monkeypatch.setenv("DYN_BENCHMARK_MODE", "prefill")
    monkeypatch.setenv("DYN_FPM_GC_POLICY", "freeze")
    done = launch()

    assert done.code == 0
    assert {row["point"]["point_type"] for row in done.result["results"]} == {"decode"}
    assert done.world.benchmark["gc"]["policy"] == "default"
    assert [entry["name"] for entry in done.result["diagnostics"]] == ["DYN_BENCHMARK_MODE", "DYN_FPM_GC_POLICY"]


def _raises(error):
    def function(_core):
        raise error

    return function


@pytest.mark.parametrize(
    ("moment", "error", "code", "reason", "message"),
    [
        ("parse", ValueError("FAKE bad value"), 64, "engine_refused", "ValueError: FAKE bad value"),
        ("config", OSError("FAKE no model"), 64, "engine_refused", "OSError: FAKE no model"),
        ("config", RuntimeError("FAKE no device"), 64, "engine_refused", "RuntimeError: FAKE no device"),
        ("build", ValueError("FAKE bad limit"), 64, "engine_refused", "ValueError: FAKE bad limit"),
        ("build", RuntimeError("FAKE core died"), 65, "engine_call_failed", None),
        ("config", KeyError("FAKE"), 70, "internal_error", None),
    ],
)
def test_what_vllm_raises_before_the_engine_stands(launch, moment, error, code, reason, message):
    done = launch(world=World(at={moment: _raises(error)}))

    assert (done.code, done.result["error"]["reason"]) == (code, reason)
    assert done.result["error"]["engine_message"] == message
    if reason == "engine_call_failed":
        assert done.error[1] == "the engine build raised RuntimeError: FAKE core died"


def test_a_flag_vllm_does_not_know_is_refused_with_the_message_of_its_parser(launch):
    done = launch(None, "--no-such-flag")

    assert (done.code, done.result["error"]["reason"]) == (64, "engine_refused")
    assert done.result["error"]["engine_message"] == "unrecognized arguments: --no-such-flag"
    # The usage text stays in the log of the pod.
    assert any("unrecognized arguments: --no-such-flag" in line for line in done.lines)


def test_an_image_without_vllm_is_an_internal_error(launch, monkeypatch):
    monkeypatch.setattr(launcher, "_vllm_version", _raises_import_error)
    done = launch()
    assert (done.code, done.error) == (70, ("internal_error", "ImportError: No module named 'vllm'"))


def _raises_import_error():
    raise ImportError("No module named 'vllm'")


# ---------------------------------------------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_a_run_that_must_have_a_dataset_ends_without_one_before_the_engine(tmp_path, launch, phase):
    missing = str(tmp_path / "inputs" / "none.json")
    error = ("dataset_unavailable", f"the dataset path {missing} is not an existing file")

    experts = launch(_request(tmp_path, phase, moe=True, content__dataset={"uri": missing}))
    asked = launch(
        _request(tmp_path, phase, content__dataset={"uri": missing}, content__source="dataset_text"),
    )

    for done in (experts, asked):
        assert (done.code, done.error) == (65, error)
        assert done.world.engine is None and "build" not in done.world.calls


def test_a_dataset_that_cannot_be_had_is_handed_on_where_the_engine_settles_the_content(tmp_path, launch):
    missing = str(tmp_path / "inputs" / "none.json")
    request = _request(tmp_path, content__dataset={"uri": missing})

    def needs_it(core):
        problem = core.benchmark["dataset_problem"]
        core.fail(problem["reason"], problem["text"])
        core.die()

    # Recurrent state without expert layers: whether a context is warmed depends on the cache layout.
    done = launch(request, world=World(hybrid=True, at={"planning": needs_it}))
    assert done.code == 65
    assert done.error == ("dataset_unavailable", f"the dataset path {missing} is not an existing file")
    assert _said(done, "the dataset cannot be had: dataset_unavailable")

    # A model with neither uses no dataset, so nothing is looked for.
    dense = launch(request)
    assert dense.code == 0
    assert dense.world.benchmark["dataset"] is dense.world.benchmark["dataset_problem"] is None


def test_a_dataset_that_is_fetched(tmp_path, launch, monkeypatch):
    data = _dataset(tmp_path).read_bytes()

    def serve(announced):
        class Response:
            def __init__(self):
                self.headers = {"Content-Length": str(announced)}
                self.pieces = [data[:10], data[10:], b""]

            def read(self, _size):
                return self.pieces.pop(0)

            def __enter__(self):
                return self

            def __exit__(self, *_error):
                return False

        def urlopen(url, timeout):
            assert (url, timeout) == ("https://example.com/data.json", 60)
            return Response()

        monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    dataset = {"uri": "https://example.com/data.json", "cache_dir": str(tmp_path / "cache")}
    serve(len(data) + 1)
    short = launch(_request(tmp_path, moe=True, content__dataset=dataset))
    assert short.error[0] == "dataset_unavailable" and "the transfer ended after" in short.error[1]
    serve(len(data))
    done = launch(_request(tmp_path, moe=True, content__dataset=dataset))
    assert done.code == 0
    assert done.result["protocol"]["content"]["dataset"]["downloaded"] is True
    assert (tmp_path / "cache" / "data.json").read_bytes() == data


def test_a_dataset_among_the_result_files_is_rejected(tmp_path, launch):
    place = tmp_path / "results" / "data" / "conversations.json"
    place.parent.mkdir(parents=True)
    place.write_text("[]")
    done = launch(_request(tmp_path, moe=True, content__dataset={"uri": str(place)}), beside={"data"})

    assert done.code == 64 and done.error[0] == "rejected"
    assert "lies in the folder of the result files" in done.error[1]


def test_a_dataset_that_was_fetched_into_the_result_files_is_rejected(tmp_path, launch, monkeypatch):
    """Without a cache folder it goes below the folder for temporary files, which here lies among the results."""

    def fetch(_url, target):
        Path(target).write_bytes(_dataset(tmp_path).read_bytes())

    monkeypatch.setattr(launcher, "_fetch_dataset", fetch)
    monkeypatch.setenv("HF_HOME", "/proc/none/hub")
    folder = tmp_path / "results" / "temporary"
    folder.mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(folder))
    request = _request(tmp_path, moe=True, content__dataset={"uri": "https://example.com/data.json"})

    done = launch(request, beside={"temporary"})

    assert done.code == 64 and done.error[0] == "rejected"
    assert "lies in the folder of the result files" in done.error[1]


# ---------------------------------------------------------------------------------------------------------------
# What the engine reports
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize(
    ("reason", "code"),
    [
        ("vllm:gpu_timing_unavailable", 65),
        ("vllm:engine_facts_unreadable", 65),
        ("engine_refused", 64),
    ],
)
def test_a_scheduler_that_refuses_to_start_is_the_cause_of_the_failed_build(tmp_path, launch, reason, code, ranks):
    def refuse(core):
        core.write("refused", ranks - 1, reason=reason, text="ValueError: FAKE\n  cause")
        raise RuntimeError("FAKE: Engine core initialization failed")

    done = launch(_request(tmp_path, dp=ranks, moe=ranks > 1), world=World(at={"build": refuse}))

    text = "ValueError: FAKE cause" if ranks == 1 else "rank 1: ValueError: FAKE cause"
    assert (done.code, done.result["error"]["reason"]) == (code, reason)
    if reason == "engine_refused":
        assert done.result["error"]["engine_message"] == text
    else:
        assert done.result["error"]["detail"] == text


REPORTED_REASONS = {
    **{reason: 65 for reason in contract.POINT_FAILURE_REASONS if reason != "samples_disagree"},
    "rejected": 64,
    "dataset_unavailable": 65,
    "dataset_digest_mismatch": 65,
    "dataset_empty": 65,
    "tokenizer_unavailable": 65,
    "content_too_shallow": 65,
    "vllm:gpu_timing_invalid": 65,
    "vllm:injection_failed": 65,
    "vllm:benchmark_aborted": 65,
}


@pytest.mark.parametrize("reason", REPORTED_REASONS)
def test_a_reported_failure_keeps_its_word_in_every_phase(launch, reason):
    def in_the_plan(core):
        core.fail(reason)
        core.die()

    planning = launch(world=World(at={"planning": in_the_plan}))
    assert (planning.code, planning.error) == (REPORTED_REASONS[reason], (reason, "FAKE detail"))
    assert "grid" not in planning.result
    if reason == "rejected":
        # The word of a run that ends before its first point: no row can stand beside it.
        return

    def at_the_point(core):
        core.fail(reason, benchmark_id=2, end=True)
        core.die()

    sweep = launch(world=World(at={"point:2": at_the_point}))
    assert (sweep.code, sweep.rows) == (REPORTED_REASONS[reason], 1)
    assert sweep.error == (reason, "benchmark_id=2: FAKE detail")
    # What the failed rank said of its run is in the result, as in the rank files of a run that ended well.
    assert sweep.result["engine"]["native"]["ranks"][0]["end"]["elapsed_seconds"] == 0.5


@pytest.mark.parametrize(
    ("benchmark_id", "detail"),
    [
        (None, "rank 1: FAKE detail"),
        (99, "rank 1: benchmark_id=99: FAKE detail"),
        (1, "rank 1: benchmark_id=1: FAKE detail"),
    ],
    ids=["no_point", "no_planned_point", "row_handed_over"],
)
def test_a_failure_without_an_open_point_names_none_and_keeps_the_rows(tmp_path, launch, benchmark_id, detail):
    def follower_fails(core):
        core.fail("vllm:benchmark_aborted", rank=1, benchmark_id=benchmark_id)
        core.die()

    done = launch(_request(tmp_path, dp=2, moe=True), world=World(at={"row:1": follower_fails}))

    assert (done.code, done.rows, done.error) == (65, 1, ("vllm:benchmark_aborted", detail))


@pytest.mark.parametrize(("detail", "shown"), [(None, None), ("FAKE: one\n  two\n", "FAKE: one two")])
def test_the_detail_of_a_failure_is_one_line_or_absent(launch, detail, shown):
    def fail(core):
        core.fail("vllm:benchmark_aborted", detail)

    done = launch(world=World(at={"warmup": fail}))
    assert done.error == ("vllm:benchmark_aborted", shown)
    assert _said(done, "FAILED: vllm:benchmark_aborted" + (f": {shown}" if shown else ""))


def test_the_rank_that_failed_itself_wins_over_the_ranks_that_passed_it_on(tmp_path, launch):
    def peer_first(core):
        core.fail("vllm:benchmark_aborted", "peer: FAKE", rank=0, benchmark_id=2, origin="peer")
        # The report of the rank itself comes a few polls later.
        loop = core.world.engine.output_handler.get_loop()
        loop.call_later(0.01, lambda: core.fail("cached_state_unavailable", rank=1, benchmark_id=2))
        core.die()

    request = _request(tmp_path, dp=2, moe=True)
    done = launch(request, world=World(at={"point:2": peer_first}))
    assert done.error == ("cached_state_unavailable", "benchmark_id=2: rank 1: FAKE detail")

    def peer_alone(core):
        core.fail("vllm:benchmark_aborted", "peer: FAKE", rank=0, benchmark_id=2, origin="peer")
        core.abort()
        core.die()

    done = launch(request, world=World(at={"point:2": peer_alone}))
    assert done.error == ("vllm:benchmark_aborted", "benchmark_id=2: rank 0: peer: FAKE")


@pytest.mark.parametrize("moment", ["planning", "hold", "warmup", "point:2", "cleanup"])
def test_an_engine_that_was_told_to_end_or_died_ends_the_run_early(tmp_path, launch, moment):
    def aborted(core):
        core.abort()
        core.die()

    told = launch(world=World(at={moment: aborted}))
    assert (told.code, told.error) == (65, ("vllm:engine_ended_early", "FAKE: every request was finished"))

    dead = launch(world=World(at={moment: lambda core: core.die()}))
    assert (dead.code, dead.error[0]) == (65, "vllm:engine_ended_early")
    cause, *more = dead.error[1].split("; ", 1)
    assert cause.endswith("vLLM's output handler ended with CoreDied: FAKE: EngineCore died")
    planned = dead.result.get("grid", {}).get("expected_points")
    rows = {"point:2": 1, "cleanup": planned}.get(moment, 0)
    assert told.rows == dead.rows == rows
    # A model step that fails ends the engine like this. The point it may have been for is named and not blamed.
    if moment in ("hold", "warmup", "point:2"):
        point = rules.RULES.grid(dead.result["grid"]["inputs"])["points"][rows]
        assert more[0].startswith(
            f"{rows} of {planned} points were measured, the next one is benchmark_id={rows + 1} (decode, "
            f"batch_size {point['batch_size']}, total_prefill_tokens 0, "
            f"total_kv_read_tokens {point['total_kv_read_tokens']}); the log of the run holds"
        )
    else:
        assert more == []


def test_rows_an_engine_wrote_before_it_died_are_kept_and_a_cut_line_is_named(launch):
    def cut(core):
        with open(Path(core.benchmark["reports"]) / "rank0.jsonl", "a") as handle:
            handle.write('{"kind": "measured", "run_id"')
        core.die()

    done = launch(world=World(at={"row:2": cut}))

    assert (done.code, done.rows) == (65, 2)
    assert done.error[0] == "vllm:engine_ended_early"
    assert done.error[1].endswith("; the last report is cut off for rank 0")


def test_a_report_that_is_none_is_an_internal_error_after_the_rows_before_it(launch):
    def garbage(core):
        with open(Path(core.benchmark["reports"]) / "rank0.jsonl", "a") as handle:
            handle.write("no report\n")

    done = launch(world=World(at={"row:1": garbage}))
    assert (done.code, done.rows, done.error[0]) == (70, 1, "internal_error")
    assert "rank0.jsonl, report 3: is no JSON" in done.error[1]


def test_an_engine_that_ends_its_sweep_too_early(launch):
    def forget(core):
        core.plan = dataclasses.replace(core.plan, points=core.plan.points[:1])

    done = launch(world=World(at={"warmup": forget}))
    left = done.result["grid"]["expected_points"] - 1
    assert done.error == (
        "vllm:engine_ended_early",
        f"the engine ended its sweep with {left} of {left + 1} points left",
    )


@pytest.mark.parametrize(
    ("kind", "edit", "text"),
    [
        (
            "facts",
            lambda payload: payload.update(vocab_size=7),
            "rank 1 resolved another engine than rank 0: vocab_size",
        ),
        ("plan", lambda payload: payload.update(digest="0" * 64), "rank 1 planned with another digest than rank 0"),
        ("plan", lambda payload: payload.update(dataset=None), "rank 1 planned with another dataset than rank 0"),
        (
            "plan",
            lambda payload: payload["planning"]["limits"].update(max_model_len=300),
            "rank 1 planned with another planning than rank 0",
        ),
    ],
)
def test_ranks_that_differ_fail_the_run(tmp_path, launch, kind, edit, text):
    def change(rank, payload):
        if rank == 1:
            edit(payload)

    done = launch(_request(tmp_path, dp=2, moe=True), world=World(change={kind: change}))
    assert (done.code, done.error) == (65, ("vllm:rank_grid_mismatch", text))


@pytest.mark.parametrize(
    ("edit", "text"),
    [
        (lambda payload: payload.update(digest="0" * 64), "the digests of the plans differ"),
        (lambda payload: payload.update(expected_points=1), "the engine planned 1 points, its inputs give"),
        (lambda payload: payload["planning"]["limits"].update(max_model_len=0), "the reported planning gives no plan"),
    ],
)
def test_a_plan_the_launcher_cannot_repeat_fails_the_run(launch, edit, text):
    done = launch(world=World(change={"plan": lambda _rank, payload: edit(payload)}))
    assert (done.code, done.error[0]) == (65, "vllm:rank_grid_mismatch") and text in done.error[1]


def test_a_plan_from_other_facts_than_those_of_the_engine_fails_the_run(tmp_path, launch):
    """Its grid is smaller and consistent in itself, so the host would take the result for a complete one."""
    request = _request(tmp_path, "prefill")

    def without_the_cache(_rank, payload):
        payload["planning"]["cache"]["prefix_caching"] = False
        planned = grid.plan(grid.grid_inputs(contract.read_request(request), payload["planning"]))
        payload.update(digest=planned.digest, expected_points=len(planned.points))

    done = launch(request, world=World(change={"plan": without_the_cache}))

    assert (done.code, done.rows, done.error[0]) == (65, 0, "vllm:rank_grid_mismatch")
    assert "engine.native.planning.cache.prefix_caching is false and engine.native.kv_cache" in done.error[1]


def test_a_real_context_the_engine_cannot_warm_is_rejected(tmp_path, launch):
    def no_warm_up(_rank, payload):
        payload["planning"]["warmup"] = {"strategy": "none", "skip_reason": "prefix_caching_disabled"}
        request = contract.read_request(_request(tmp_path, moe=True, state__decode_context="real"))
        planned = grid.plan(grid.grid_inputs(request, payload["planning"]))
        payload.update(digest=planned.digest, expected_points=len(planned.points))

    done = launch(_request(tmp_path, moe=True, state__decode_context="real"), world=World(change={"plan": no_warm_up}))
    assert done.code == 64 and done.error[0] == "rejected"
    assert "prefix_caching_disabled" in done.error[1] or "no feasible benchmark points" in done.error[1]


# ---------------------------------------------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------------------------------------------


def _step(payload: dict, rank: int = 0) -> dict:
    return payload["rank_fpms"][rank]


BAD_ROWS = {
    "another_point": (lambda p: p["point"].update(batch_size=77), "the row is for the point"),
    "another_id": (lambda p: p["point"].update(benchmark_id=3), "the row is for the point"),
    "unknown_reason": (lambda p: p["point"]["sample_reasons"].append("own"), "the row is for the point"),
    "two_stamps": (lambda p: p["point"]["sample_reasons"].append("kvwarm_fake_fallback"), "the row is for the point"),
    "state": (lambda p: p.update(state="synthetic"), "its point says"),
    "state_method": (lambda p: p.update(state_method="fake_fallback"), "its point says"),
    "wall_time": (lambda p: _step(p).update(wall_time=1.0), "wall_time is 1.0"),
    "forward_index": (lambda p: _step(p)["vllm"].update(forward_index=[0] * 4), "does not rise"),
    "iterations": (lambda p: _step(p)["vllm"].update(iteration_index=None), "iteration_index"),
    "position": (
        lambda p: _step(p)["vllm"]["preparation"].update(completed_points_before=5),
        "completed_points_before",
    ),
    "missing_key": (lambda p: _step(p).pop("samples"), "a step record must have"),
}


@pytest.mark.parametrize("case", BAD_ROWS)
def test_a_row_that_does_not_hold_fails_at_its_point_and_the_rows_before_it_stay(tmp_path, launch, case):
    edit, text = BAD_ROWS[case]

    def second_row(_rank, payload):
        if payload["point"]["benchmark_id"] == 2:
            edit(payload)

    done = launch(_request(tmp_path, dp=2, moe=True), world=World(change={"measured": second_row}))

    assert (done.code, done.rows, done.error[0]) == (65, 1, "vllm:step_record_invalid")
    assert done.error[1].startswith("benchmark_id=2: ") and text in done.error[1]


def test_a_real_context_is_refused_for_a_point_the_plan_does_not_warm(tmp_path, launch):
    def small_pool(_rank, payload):
        payload["planning"]["limits"].update(usable_blocks_without_watermark=40, usable_blocks_with_watermark=40)
        planned = grid.plan(grid.grid_inputs(contract.read_request(request), payload["planning"]))
        payload.update(digest=planned.digest, expected_points=len(planned.points))
        plans.append(planned)

    def all_real(_rank, payload):
        reasons = payload["point"]["sample_reasons"]
        if reasons[-1] == "kvwarm_fake_fallback":
            reasons[-1] = "kvwarm_real_kv"
            payload.update(state="real", state_method="real_kv")

    request, plans = _request(tmp_path, moe=True), []

    def take_the_plan(core):
        core.plan = plans[0]

    world = World(change={"plan": small_pool, "measured": all_real}, at={"planned": take_the_plan})
    done = launch(request, world=world)

    covered = [plans[0].covers(p["batch_size"], p["total_kv_read_tokens"]) for p in plans[0].points]
    assert 0 < sum(covered) < len(covered)
    assert (done.rows, done.error[0]) == (sum(covered), "vllm:step_record_invalid")
    assert "the plan warms none for its point" in done.error[1]


def test_a_step_at_another_coordinate_fails_with_the_word_of_the_contract(tmp_path, launch):
    def one_token_less(_rank, payload):
        for step in payload["rank_fpms"].values():
            for scheduled in step["vllm"]["scheduled"]:
                scheduled["sum_decode_kv_tokens"] -= 1
            step["scheduled_requests"]["sum_decode_kv_tokens"] -= 1

    done = launch(_request(tmp_path, dp=2, moe=True), world=World(change={"measured": one_token_less}))
    assert (done.code, done.rows, done.error[0]) == (65, 0, "measured_decode_context_mismatch")
    assert done.error[1].startswith("benchmark_id=1: rank 0 ran {")


def test_more_rows_than_points(launch):
    def again(core):
        core.report_row(core.plan.points[-1])

    done = launch(world=World(at={"cleanup": again}))
    assert done.error == ("vllm:step_record_invalid", "the engine reported more rows than points")
    assert done.rows == done.result["grid"]["expected_points"]


def test_the_adapter_holds_the_rows_once_the_clock_is_settled():
    adapter = launcher.VllmAdapter()
    adapter.check_rows([{"point": None}], 1, None)
    adapter._session = SimpleNamespace(settled=None)
    adapter.check_rows([{"point": None}], 1, None)
    adapter._session.settled = {"gpu_time": True, "repeats": 3}
    adapter.check_rows([], 1, None)
    with pytest.raises(ValueError, match="benchmark_id=1: must hold one step record for each of the 2 ranks"):
        adapter.check_rows([{"point": {"benchmark_id": 1}, "rank_fpms": {}}], 2, None)


# ---------------------------------------------------------------------------------------------------------------
# The call of the model workers
# ---------------------------------------------------------------------------------------------------------------


def test_the_answers_of_the_workers_may_come_after_the_plan(tmp_path, launch):
    async def after_the_plan(core):
        while "planned" not in core.world.calls:
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        core.world.calls.append("answered")
        return [[worker_answer(rank)] for rank in range(core.ranks)]

    done = launch(_request(tmp_path, dp=2, moe=True), world=World(probe=after_the_plan))

    assert done.code == 0
    assert done.world.calls.index("planned") < done.world.calls.index("answered") < done.world.calls.index("warmup")


def test_a_failure_in_the_first_pass_wins_over_the_call_it_breaks(launch):
    def fail_later(core):
        loop = core.world.engine.output_handler.get_loop()
        loop.call_later(0.01, lambda: core.fail("tokenizer_unavailable"))
        raise RuntimeError("FAKE: the call was lost")

    done = launch(world=World(probe=fail_later, at={"planning": lambda core: core.die()}))
    assert (done.code, done.error) == (65, ("tokenizer_unavailable", "FAKE detail"))
    # The facts were never read, so the result holds no block of the engine.
    assert "engine" not in done.result


def test_an_engine_that_was_told_to_end_wins_over_the_call_as_well(launch):
    def told(core):
        loop = core.world.engine.output_handler.get_loop()
        loop.call_later(0.01, core.abort)
        raise RuntimeError("FAKE: the call was lost")

    done = launch(world=World(probe=told))
    assert done.error == ("vllm:engine_ended_early", "FAKE: every request was finished")


def test_a_refusal_that_arrives_after_the_build(launch):
    done = launch(world=World(at={"planning": lambda core: core.write("refused", reason="engine_refused", text="")}))
    assert (done.code, done.error) == (64, ("engine_refused", "vLLM refused to start the engine"))
    assert done.result["error"]["engine_message"] == "vLLM gave no message"


def test_a_call_that_fails_by_itself_fails_the_run(launch):
    done = launch(world=World(probe=_raises(RuntimeError("FAKE: no such method"))))
    assert (done.code, done.error) == (
        65,
        ("engine_call_failed", "the call fpm_engine_probe of the model workers: RuntimeError: FAKE: no such method"),
    )


# ---------------------------------------------------------------------------------------------------------------
# The time budget
# ---------------------------------------------------------------------------------------------------------------


BUDGET_CASES = {
    # The moment at which the budget passes -> how many points have a row.
    "planned": 0,
    "hold": 0,
    "warmup": 0,
    "point:1": 1,
    "row:1": 1,
    "point:2": 2,
}


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("moment", BUDGET_CASES)
def test_a_budget_that_ends_the_run_leaves_a_partial_result(tmp_path, launch, moment, ranks):
    world = World(at={moment: lambda core: core.pass_the_budget()})
    done = launch(_request(tmp_path, dp=ranks, moe=ranks > 1), world=world)

    rows, expected = BUDGET_CASES[moment], done.result["grid"]["expected_points"]
    assert (done.code, done.result["status"], done.result["stop_reason"]) == (66, "partial", "timeout")
    assert done.result["errors"] == [f"the time budget ended the run after {rows} of {expected} points"]
    assert done.rows == rows
    assert (done.merged["status"], len(done.merged["results"])) == ("partial", rows)
    # A budget that ends before the driver accepted the plan never releases the engine.
    folder = done.folder / reports.REPORTS_FOLDER / done.result["run"]["run_id"]
    assert (folder / "go.json").exists() is ("warmup" in done.world.calls)
    ends = [entry["end"] for entry in done.result["engine"]["native"]["ranks"]]
    assert all((end is not None) or moment in ("planned", "hold") for end in ends)


def test_a_budget_that_a_long_engine_build_took_still_plans_the_points(launch):
    """The engine gets its time to answer although the limit behind the budget has passed as well."""
    late = 600 + launcher.OVERTIME_SECONDS + 1
    done = launch(world=World(at={"build": lambda core: core.world.skip(late)}))
    assert (done.code, done.result["status"], done.rows) == (66, "partial", 0)
    assert done.result["grid"]["expected_points"] > 0


def test_a_budget_that_passes_in_the_last_point_leaves_a_complete_result(launch):
    def last(core):
        core.world.at[f"point:{len(core.plan.points)}"] = lambda engine: engine.pass_the_budget()

    done = launch(world=World(at={"warmup": last}))
    assert (done.code, done.result["status"]) == (0, "complete")


@pytest.mark.parametrize("moment", ["planning", "hold", "point:2"])
def test_an_engine_that_stays_silent_ends_the_run_after_its_budget(tmp_path, launch, moment):
    def silent(core):
        core.hung = True
        core.world.skip(600 + launcher.OVERTIME_SECONDS)

    done = launch(world=World(at={moment: silent}))

    if moment == "hold":
        # The driver asks for the time before it releases the engine.
        assert (done.code, done.rows) == (66, 0)
        return
    assert (done.code, done.error[0]) == (65, "vllm:no_report_before_limit")
    assert "within 90 s after the time budget of 600 s" in done.error[1]
    assert (PASSED in done.error[1]) is (moment == "point:2")
    assert done.rows == (1 if moment == "point:2" else 0)


# ---------------------------------------------------------------------------------------------------------------
# Stops
# ---------------------------------------------------------------------------------------------------------------


# What a stopped launch leaves behind, state by state in the order of a launch. The rows name nothing of the engine, so
# the same table can be held against the launcher of another backend.
#
# ``code``       the exit code
# ``status``     of every rank file
# ``error``      reason and detail of the failure, None for a result without one
# ``stop``       ``stop_reason`` of every rank file
# ``blocks``     the blocks of the result: "engine", "protocol", "grid"
# ``rows``       how many rows the result holds, or "every"
ALL_BLOCKS = {"engine", "protocol", "grid"}
SIGNAL = ("stopped", "signal {signal}")
STOP_OUTCOMES = {
    "before_the_build": {"code": 65, "status": "failed", "error": SIGNAL, "stop": "signal", "blocks": set(), "rows": 0},
    "in_the_build": {"code": 65, "status": "failed", "error": SIGNAL, "stop": "signal", "blocks": set(), "rows": 0},
    # The scheduler encodes the texts in its first pass, before it answers the workers' call.
    "while_the_texts_are_encoded": {
        "code": 65,
        "status": "failed",
        "error": SIGNAL,
        "stop": "signal",
        "blocks": None,
        "rows": 0,
    },
    "in_the_self_test": {
        "code": 65,
        "status": "failed",
        "error": SIGNAL,
        "stop": "signal",
        "blocks": ALL_BLOCKS,
        "rows": 0,
    },
    "in_the_sweep": {
        "code": 65,
        "status": "failed",
        "error": SIGNAL,
        "stop": "signal",
        "blocks": ALL_BLOCKS,
        "rows": 1,
    },
    "at_the_time_budget": {
        "code": 66,
        "status": "partial",
        "error": None,
        "stop": "timeout",
        "blocks": ALL_BLOCKS,
        "rows": 2,
    },
    "during_the_shutdown": {
        "code": 65,
        "status": "failed",
        "error": ("stopped", "signal {signal} before the result files were written"),
        "stop": "signal",
        "blocks": ALL_BLOCKS,
        "rows": "every",
    },
    "during_the_shutdown_after_the_time_budget": {
        "code": 65,
        "status": "failed",
        "error": ("stopped", f"signal {{signal}} before the result files were written; {PASSED}"),
        "stop": "signal",
        "blocks": ALL_BLOCKS,
        "rows": 2,
    },
    "a_failure_after_the_time_budget": {
        "code": 65,
        "status": "failed",
        "error": ("vllm:gpu_timing_invalid", f"{{rank}}FAKE detail; {PASSED}"),
        "stop": None,
        "blocks": ALL_BLOCKS,
        "rows": 2,
    },
}


def _signal(name: str = "SIGTERM"):
    return lambda _core: signal.raise_signal(getattr(signal, name))


def _budget(core) -> None:
    core.pass_the_budget()


def _fail_late(core) -> None:
    core.fail("vllm:gpu_timing_invalid")
    core.die()


def _deliveries(signal_name: str) -> dict[str, dict]:
    """How the FAKE vLLM brings each state about: what happens at which moment."""
    stop = _signal(signal_name)
    return {
        "before_the_build": {"config": stop},
        "in_the_build": {"build": stop},
        "while_the_texts_are_encoded": {"planning": stop},
        "in_the_self_test": {"warmup": stop},
        "in_the_sweep": {"point:2": stop},
        "at_the_time_budget": {"point:2": _budget},
        "during_the_shutdown": {"shutdown": stop},
        "during_the_shutdown_after_the_time_budget": {"point:2": _budget, "shutdown": stop},
        "a_failure_after_the_time_budget": {"point:2": _budget, "cleanup": _fail_late},
    }


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGINT"])
@pytest.mark.parametrize("state", STOP_OUTCOMES)
def test_the_outcome_of_a_stop_in_every_state(tmp_path, launch, state, signal_name, ranks):
    assert list(_deliveries("SIGTERM")) == list(STOP_OUTCOMES)
    outcome = STOP_OUTCOMES[state]
    done = launch(_request(tmp_path, dp=ranks, moe=ranks > 1), world=World(at=_deliveries(signal_name)[state]))

    assert done.code == outcome["code"]
    assert (done.merged is not None) is (outcome["status"] == "partial")
    for result in done.ranks:
        assert (result["status"], result["stop_reason"]) == (outcome["status"], outcome["stop"])
        if outcome["blocks"] is not None:
            assert ALL_BLOCKS & set(result) == outcome["blocks"]
        expected = result["grid"]["expected_points"] if "grid" in result else 0
        rows = expected if outcome["rows"] == "every" else outcome["rows"]
        assert len(result["results"]) == rows
        assert result["coverage"] == {"expected_points": expected, "completed_points": rows, "skipped_points": 0}
        if outcome["error"] is None:
            assert result["error"] is None
            continue
        reason, detail = outcome["error"]
        assert result["error"] == {
            "reason": reason,
            "detail": detail.format(signal=signal_name, rank="rank 0: " if ranks > 1 else ""),
            "engine_message": None,
        }


@pytest.mark.parametrize("moment", ["parse", "facts", "planned", "hold", "row:1", "cleanup"])
def test_a_signal_between_the_states_of_the_table_stops_the_run(launch, moment):
    done = launch(world=World(at={moment: _signal()}))
    assert (done.code, done.error) == (65, ("stopped", "signal SIGTERM"))
    # The files of a run that was told to stop are written before the engine is ended, or there was none.
    assert done.lines[-1].startswith(("[vllmbench] wrote the failed result", "[vllmbench] the engine"))


def test_a_signal_raised_inside_a_task_of_vllm_leaves_no_traceback(launch, caplog):
    """asyncio reports a task whose error nobody asked for. The stop signal is no error of the task it interrupts."""
    done = launch(world=World(at={"point:2": _signal()}))
    assert done.error == ("stopped", "signal SIGTERM")
    done.world.engine = None
    gc.collect()
    # An engine of an earlier test can be collected here as well, so the message is known by the signal in it.
    assert "SIGTERM" not in caplog.text


def test_any_other_error_that_nobody_asked_for_is_still_reported(caplog):
    loop = asyncio.new_event_loop()
    loop.set_exception_handler(launcher._report_unhandled)
    loop.call_soon(lambda: 1 // 0)
    loop.run_until_complete(asyncio.sleep(0))
    loop.close()
    assert "ZeroDivisionError" in caplog.text


def test_a_signal_that_the_engine_answers_first_is_still_a_stop(launch):
    """The gate signals the whole process group, so EngineCore can report its end before the launcher is reached."""

    def engine_first(core):
        core.abort()
        loop = core.world.engine.output_handler.get_loop()
        loop.call_later(0.01, lambda: signal.raise_signal(signal.SIGTERM))
        core.die()

    done = launch(world=World(at={"point:2": engine_first}))
    assert (done.code, done.error, done.rows) == (65, ("stopped", "signal SIGTERM"), 1)


def test_rows_that_come_while_the_run_waits_for_the_signal_are_kept(launch):
    def late_row(core):
        loop = core.world.engine.output_handler.get_loop()
        loop.call_later(0.01, lambda: core.report_row(core.plan.points[1]))
        core.abort()
        core.die()

    done = launch(world=World(at={"point:2": late_row}))
    assert (done.error[0], done.rows) == ("vllm:engine_ended_early", 2)


def test_the_last_words_of_the_ranks_are_in_a_failed_result(tmp_path, launch):
    """A rank that did not fail itself reports ``aborted`` only when the engine is shut down."""

    def fail(core):
        core.fail("cached_state_unavailable", rank=1, benchmark_id=1)

    done = launch(_request(tmp_path, dp=2, moe=True), world=World(at={"point:1": fail}))
    ends = [entry["end"] for entry in done.result["engine"]["native"]["ranks"]]
    assert [end["elapsed_seconds"] for end in ends] == [0.5, 0.5]


def test_a_shutdown_that_fails_is_a_diagnostic_of_a_complete_run(launch):
    done = launch(world=World(at={"shutdown": _raises(RuntimeError("FAKE: still there"))}))
    assert done.code == 0
    assert done.result["diagnostics"] == [{"kind": "engine_shutdown_error", "error": "RuntimeError: FAKE: still there"}]


@pytest.mark.parametrize(("arguments", "window"), [([], 15.0), (["--shutdown-timeout", "42"], 42.0)])
def test_the_engine_aborts_at_a_shutdown_and_gets_the_seconds_of_the_command(launch, arguments, window):
    done = launch(None, *arguments)
    assert done.world.config.shutdown_timeout == 0
    assert done.world.engine.shutdowns == [window]


# ---------------------------------------------------------------------------------------------------------------
# Small parts
# ---------------------------------------------------------------------------------------------------------------


def test_the_socket_lies_in_the_folder_for_temporary_files_and_is_removed(tmp_path, launch, monkeypatch):
    monkeypatch.setattr(launcher.tempfile, "gettempdir", lambda: "/tmp")
    seen = {}

    def bind(core):
        path = Path(core.benchmark["sync_endpoint"].removeprefix("ipc://"))
        path.write_text("")
        seen["path"] = path

    done = launch(_request(tmp_path, dp=2, moe=True), world=World(at={"build": bind}))
    assert done.code == 0
    assert seen["path"].name == f"vllmbench-{done.result['run']['run_id'][:12]}.sock" and not seen["path"].exists()

    def bind_and_fail(core):
        bind(core)
        raise RuntimeError("FAKE")

    launch(_request(tmp_path, dp=2, moe=True), world=World(at={"build": bind_and_fail}))
    assert not seen["path"].exists()

    folder = "/" + "x" * 78
    monkeypatch.setattr(launcher.tempfile, "gettempdir", lambda: folder)
    # 107 bytes: the slash, 78 characters, the slash and the 27 of the name.
    assert len(launcher._socket_path("0" * 32)) == 107
    folder += "x"
    refused = launch(_request(tmp_path, dp=2, moe=True))
    assert refused.code == 64 and "longer path than the 107 bytes" in refused.error[1]
    assert launch(_request(tmp_path)).code == 0


def test_a_run_whose_gpus_the_command_picks_has_an_entry_of_its_own(tmp_path, launch):
    done = launch(None, "--device-ids", "1")
    output = str(tmp_path / "results" / "benchmark.json")
    assert done.world.config.additional_config == {"benchmark_output_path": output}


def test_a_standard_error_that_takes_nothing_does_not_break_the_parse(monkeypatch):
    class Broken:
        encoding = "utf-8"

        def write(self, _text):
            raise BrokenPipeError

        flush = write

    kept = launcher._KeptStderr(Broken())
    print("kept", file=kept, flush=True)
    assert kept.encoding == "utf-8"
    assert kept.take() == "kept\n"
    print("not kept", file=kept)
    assert kept.take() == ""
    with pytest.raises(BrokenPipeError):
        kept._stream.flush("")


@pytest.mark.parametrize(
    ("written", "message"),
    [
        ("usage: x [-h]\nx: error: bad flag\n", "bad flag\n"),
        ("only words\n", "only words\n"),
        ("", ""),
    ],
)
def test_the_message_of_a_parser_is_what_follows_its_usage(written, message):
    assert launcher._parser_message(written) == message
    assert launcher._engine_refused("x", message).engine_message == (message.strip() or "vLLM gave no message")


def test_make_importable_puts_the_directory_last_on_both_paths_once(monkeypatch):
    monkeypatch.setattr(sys, "path", ["/first"])
    environ = {"PYTHONPATH": os.pathsep.join(["/opt/a", "/opt/b"])}
    launcher._make_importable(environ)
    launcher._make_importable(environ)

    assert sys.path == ["/first", str(RUNTIME)]
    assert environ["PYTHONPATH"] == os.pathsep.join(["/opt/a", "/opt/b", str(RUNTIME)])


@pytest.mark.parametrize("spawned", [False, True])
def test_nothing_runs_at_import_and_the_import_needs_the_standard_library_only(tmp_path, spawned):
    """vLLM's processes import the launcher again as ``__mp_main__``. ``-I -S`` leaves out site-packages."""
    load = (
        "import multiprocessing.spawn as spawn; spawn.import_main_path(sys.argv[1]); "
        "assert callable(sys.modules['__mp_main__'].main)"
        if spawned
        else "import vllmbench_launcher"
    )
    program = (
        "import signal, sys; sys.path.append(sys.argv[2]); before = signal.getsignal(signal.SIGTERM); "
        f"{load}; assert signal.getsignal(signal.SIGTERM) is before; "
        "assert not {'vllm', 'torch', 'vllmbench_scheduler', 'vllmbench_worker'} & set(sys.modules); print('imported')"
    )
    command = [sys.executable, "-I", "-S", "-B", "-c", program, str(MODULE_PATH), str(RUNTIME)]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False)
    assert (done.returncode, done.stdout.strip(), done.stderr) == (0, "imported", "")
    assert list(tmp_path.iterdir()) == []


def test_started_by_path_without_a_request_it_exits_64(tmp_path):
    command = [sys.executable, "-S", "-B", str(MODULE_PATH), "--model", MODEL]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 64
    assert launcher.USAGE in done.stderr
    assert list(tmp_path.iterdir()) == []


def test_the_constants_have_one_home():
    assert launcher.REASON_RECORD_ORDER_HAZARD == "record_order_hazard"
    assert launcher.PRODUCER["backend"] == rules.BACKEND == launcher.VllmAdapter.name
    for worker_cls, scheduler_cls in rules.OBSERVERS.values():
        assert launcher.SCHEDULER_CLASS_WORD in scheduler_cls and worker_cls
    assert points_module.BENCHMARK_SCHEDULER.rpartition(".")[2] == launcher.SCHEDULER_CLASS_WORD
    assert set(rules.CLOCK_WORDS.values()) == set(timing.TIMING_SOURCES)


POD_FILES = sorted([*RUNTIME.glob("vllmbench_*.py"), RUNTIME / "fpm_memory_vllmbench_scheduler.py"])


@pytest.mark.parametrize("path", POD_FILES, ids=lambda path: path.stem)
def test_no_file_of_the_pod_names_a_retired_variable(path):
    """The request replaced them: a row depends on the request, the command and the declared engine variables."""
    text = path.read_text(encoding="utf-8")
    assert not [name for name in contract.RETIRED_ENV_NAMES if re.search(rf"\b{name}\b", text)]
    assert not re.search(r"\bDYN_[A-Z]", text)


# ---------------------------------------------------------------------------------------------------------------
# With vLLM
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture
def real(monkeypatch, tmp_path):
    """Run ``preflight`` against the installed vLLM, on the host clock unless a test asks for another one."""
    import importlib.metadata

    version = importlib.metadata.version("vllm") if require_real_vllm() else None
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if not (hub / f"models--{MODEL.replace('/', '--')}").is_dir():
        pytest.skip(f"{MODEL} is not in the local Hugging Face cache")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    numbers = iter(range(100))

    def preflight(*arguments: str, clock: str = "host", request: dict | None = None):
        import vllm

        run_id = f"{next(numbers):032x}"
        folder = tmp_path / run_id
        folder.mkdir()
        if request is None:
            request = _request(folder, engine__kv_cache_dtype="auto", measurement__clock=clock)
        request["target"]["backend_version"] = str(vllm.__version__)
        adapter = launcher.VllmAdapter()
        context = SimpleNamespace(
            request=contract.read_request(request),
            environ=dict(os.environ),
            checks=[],
            run_id=run_id,
            engine_argv=["--model", MODEL, "--max-num-seqs", "8", *arguments],
            started_at=time.monotonic(),
        )
        problem = adapter.request_problem(context)
        assert problem is None, problem
        adapter.preflight(context)
        return adapter, adapter._vllm_config

    preflight.version = version
    return preflight


def test_vllm_builds_the_config_the_benchmark_needs(real):
    adapter, config = real("--shutdown-timeout", "25")

    assert config.scheduler_config.scheduler_cls == points_module.BENCHMARK_SCHEDULER
    assert config.parallel_config.worker_extension_cls == points_module.BENCHMARK_WORKER_EXTENSION
    assert config.parallel_config.distributed_executor_backend == "mp"
    assert config.observability_config.cudagraph_metrics is True
    assert config.observability_config.enable_logging_iteration_details is False
    assert config.shutdown_timeout == 0
    assert adapter._launcher["shutdown_window_seconds"] == 25.0
    assert adapter._launcher["distributed_executor_backend"] == "mp"
    # The config travels to EngineCore pickled, with the settings of the benchmark.
    benchmark = points_module.get_benchmark_config(pickle.loads(pickle.dumps(config)).additional_config)
    assert benchmark == points_module.get_benchmark_config(config.additional_config)
    assert json.loads(json.dumps(benchmark)) == benchmark
    assert set(json.loads(json.dumps(adapter._launcher))) == set(adapter._launcher)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_capture_sizes_above_the_running_limit_pass_the_start_up_checks(real, tmp_path, phase):
    """Since 0.34.0 vLLM captures the decode graph of the first larger size at the limit itself."""
    key = {"prefill": "prefill_token_sizes", "decode": "decode_batch_sizes"}[phase]
    request = _request(tmp_path, phase, engine__kv_cache_dtype="auto", measurement__clock="host")
    request["engine"]["graphs"] = {"policy": "explicit", key: [1, 2, 4, 16]}

    _adapter, config = real(
        "--compilation-config", '{"cudagraph_capture_sizes":[1,2,4,16]}', "--max-num-seqs", "6", request=request
    )

    assert launcher.engine_block.graph_block(config.compilation_config)["prefill_capture_sizes"] == [1, 2, 4, 16]


def test_the_scheduler_takes_the_settings_the_launcher_hands_over(real):
    import vllmbench_types

    _adapter, config = real()
    benchmark = points_module.get_benchmark_config(config.additional_config)
    taken = vllmbench_types.BenchmarkConfig.from_dict(benchmark)
    assert dataclasses.asdict(taken) == benchmark


def test_the_settings_of_the_benchmark_are_in_none_of_vllms_cache_keys(real, tmp_path):
    from vllm.config.utils import hash_config, replace

    configs = [
        real()[1],
        real(request=_request(tmp_path, "prefill", engine__kv_cache_dtype="auto", measurement__clock="host"))[1],
    ]
    keys = {hash_config(config) for config in configs}
    # vLLM builds the key of its FlashInfer autotune cache from a copy that ``replace`` made.
    keys |= {hash_config(replace(config, cache_config=config.cache_config)) for config in configs}
    without = pickle.loads(pickle.dumps(configs[0]))
    without.additional_config = {}
    assert keys == {hash_config(without)}
    # A run whose GPU the command picks keeps a compiled model of its own.
    assert len(keys | {hash_config(real("--device-ids", index)[1]) for index in ("0", "1")}) == 3


def test_vllms_own_refusals_and_spellings(real, tmp_path):
    with pytest.raises(launcher.Failure) as refused:
        real("--no-such-flag-of-vllm")
    assert refused.value.reason == "engine_refused"
    assert refused.value.engine_message == "unrecognized arguments: --no-such-flag-of-vllm"
    for arguments in (["--distributed_executor_backend", "uni"], ["--distributed-executor=uni"]):
        with pytest.raises(launcher.Failure, match="--distributed-executor-backend uni is not supported"):
            real(*arguments)
    with pytest.raises(launcher.Failure, match="--data-parallel-rank is not supported"):
        real("--data-parallel-size", "2", "--data-parallel-rank", "0")
    with pytest.raises(launcher.Failure, match="data-parallel ranks of such a model as independent engines"):
        real("--data-parallel-size", "2")
    with pytest.raises(launcher.Failure) as missing:
        real("--model", str(tmp_path / "no-such-model"))
    assert missing.value.reason == "engine_refused" and missing.value.engine_message


def test_no_replaced_flag_is_a_flag_of_vllm(real):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser(add_help=False)
    AsyncEngineArgs.add_cli_args(parser, async_args_only=False)
    theirs = {option for action in parser._actions for option in action.option_strings}
    assert not [option for option in theirs if option.startswith(launcher._REPLACED_FLAG_PREFIXES)]
    # The file of --config is read before the parse, so the flag itself is not one of the parser's.
    assert "--config" not in theirs


def test_the_usage_context_of_vllm_serve_decides_the_default_batch_limits(real):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.usage.usage_lib import UsageContext

    ours = launcher._create_engine_config(launcher._parse_engine_args(["--model", MODEL]))
    serve = AsyncEngineArgs(model=MODEL).create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
    for name in ("max_num_seqs", "max_num_batched_tokens"):
        assert getattr(ours.scheduler_config, name) == getattr(serve.scheduler_config, name)


@pytest.mark.parametrize("clock", ["auto", "host"])
def test_the_engine_vllm_would_start(real, monkeypatch, clock):
    """vLLM's own ``AsyncLLM.__init__`` runs with a FAKE in the place of the call that starts EngineCore."""
    from vllm.v1.engine import async_llm
    from vllm.v1.metrics.loggers import LoggingStatLogger, PerEngineStatLoggerAdapter

    adapter, config = real(clock=clock)
    details = adapter._launcher["iteration_details"]
    if clock == "auto" and not details:
        pytest.skip("the installed vLLM gives no GPU time on this machine")
    started = {}

    def fake_client(**kwargs):
        started.update(kwargs)

        async def get_output_async():
            await asyncio.Event().wait()

        return SimpleNamespace(
            engine_ranks_managed=[0],
            get_output_async=get_output_async,
            shutdown=lambda timeout=None: started.update(timeout=timeout),
            resources=SimpleNamespace(engine_dead=False, stop_requested=True),
        )

    monkeypatch.setattr(async_llm.EngineCoreClient, "make_async_mp_client", staticmethod(fake_client))
    request = points_module.get_benchmark_config(config.additional_config)["request"]
    context = SimpleNamespace(run_id="0" * 32, started_at=time.monotonic(), clock=time.monotonic, request=request)
    session = adapter.open(context)
    engine = session._engine
    try:
        # The scheduler collects stats on both clocks, and vLLM's own logger would print a line for every record.
        assert started["vllm_config"] is config
        # vLLM 0.34 names the argument after its stat logging.
        assert started.get("collect_stats", started.get("log_stats")) is True
        inner = [
            logger
            for each in engine.logger_manager.stat_loggers
            if isinstance(each, PerEngineStatLoggerAdapter)
            for logger in each.per_engine_stat_loggers.values()
        ]
        assert any(isinstance(logger, LoggingStatLogger) for logger in inner) is not details
        quiet = [logger for logger in inner if type(logger).__name__ == "QuietStatLogger"]
        assert len(quiet) == details
        for logger in quiet:
            logger.record(SimpleNamespace(iteration_records=[object()]), None, mm_cache_stats=None, engine_idx=0)
            logger.log_engine_initialized()
            logger.log()
        # The output handler runs in the loop of the session, and the engine counts as alive.
        session._step()
        assert launcher._engine_failure(engine) is None
    finally:
        session.close()
    assert started["timeout"] == adapter._launcher["shutdown_window_seconds"]
    assert engine.output_handler.done() and session._loop.is_closed()
    assert launcher._engine_failure(engine) == "vLLM reports the engine as dead"


_RESOLVE_IN_A_SPAWNED_PROCESS = """
import multiprocessing, os, sys


def resolve(names, queue):
    from vllm.utils.import_utils import resolve_obj_by_qualname

    queue.put([resolve_obj_by_qualname(name).__name__ for name in names])


if __name__ == "__main__":
    sys.path.append(sys.argv[1])
    import vllmbench_launcher as launcher

    sys.path.remove(sys.argv[1])
    # The launcher's own step: from here on its directory is where a spawned process looks for modules.
    launcher._make_importable(os.environ)
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    child = context.Process(target=resolve, args=(sys.argv[2:], queue))
    child.start()
    child.join(300)
    if child.exitcode:
        sys.exit(child.exitcode)
    print(queue.get(timeout=5))
"""


def test_a_spawned_process_resolves_the_classes_the_launcher_hands_vllm(tmp_path):
    """vLLM resolves them in EngineCore and in the workers, with the function this child calls. Nothing but
    ``_make_importable`` tells the child where the modules of the benchmark are. No engine is started."""
    require_real_vllm()
    script = tmp_path / "program" / "resolve.py"
    script.parent.mkdir()
    script.write_text(_RESOLVE_IN_A_SPAWNED_PROCESS)
    names = [
        points_module.BENCHMARK_SCHEDULER,
        points_module.BENCHMARK_WORKER_EXTENSION,
        points_module.RANDOM_KDA_WORKER,
    ]
    environ = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    command = [sys.executable, str(script), str(RUNTIME), *names]
    done = subprocess.run(command, cwd=tmp_path, env=environ, capture_output=True, text=True, timeout=600, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == str([name.rpartition(".")[2] for name in names])
