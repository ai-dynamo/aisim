# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The engine flags and the assertions on the result points follow ai-dynamo/dynamo (Apache-2.0,
# https://github.com/ai-dynamo/dynamo), tests/vllm_self_benchmark/test_self_benchmark_gpu.py at
# 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.
"""Real-GPU run of AISim's vLLM self-benchmark launcher. Opt-in.

The test starts ``collector/fpm_forward/runtime/vllmbench_launcher.py`` by path, as a pod does, with the
interpreter that runs pytest, and holds the result files with the validators of the contract, the rules of the
backend and the check of the gate. It is skipped unless all of these hold:

* ``AISIM_VLLMBENCH_GPU_TEST=1`` is set;
* vLLM is installed for this interpreter and CUDA is available;
* the model (``AISIM_VLLMBENCH_GPU_MODEL``, default ``Qwen/Qwen3-0.6B``; a dense model) is in the local Hugging
  Face cache, or the variable names a local directory. The engine is started with ``HF_HUB_OFFLINE=1``.

Run it with the interpreter of a vLLM environment, one engine at a time on the GPU::

    AISIM_VLLMBENCH_GPU_TEST=1 <vllm python> -m pytest --noconftest -o addopts="" --strict-markers \
        tests/e2e/collector/test_fpm_vllmbench_gpu.py

``--noconftest`` leaves out ``tests/conftest.py``, which needs the AISim package.
"""

from __future__ import annotations

import collections
import importlib.metadata
import itertools
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from tests.unit.collector._real_vllm import require_real_vllm

try:
    import pytest_timeout  # noqa: F401

    _TIMEOUT = [pytest.mark.timeout(900)]
except ImportError:
    _TIMEOUT = []

pytestmark = [pytest.mark.e2e, *_TIMEOUT]

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import selfbench_contract as contract
import vllmbench_grid as grid
import vllmbench_record as record
import vllmbench_reports as reports
import vllmbench_rules as rules
import vllmbench_timing as timing

LAUNCHER = RUNTIME / "vllmbench_launcher.py"
MODEL = os.environ.get("AISIM_VLLMBENCH_GPU_MODEL", "Qwen/Qwen3-0.6B")
CAPTURE_SIZES = [1, 2, 4, 8]

# A small engine and a small grid: CUDA graphs for one to eight requests, sixteen sequences, 128 tokens.
ENGINE_FLAGS = [
    *("--model", MODEL),
    *("--kv-cache-dtype", "auto"),
    *("--compilation-config", json.dumps({"cudagraph_capture_sizes": CAPTURE_SIZES})),
    *("--max-num-seqs", "16"),
    *("--max-num-batched-tokens", "128"),
    *("--gpu-memory-utilization", "0.45"),
    *("--max-model-len", "512"),
]


def _model_is_local() -> bool:
    if Path(MODEL).is_dir():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(MODEL, "config.json"), str)


@pytest.fixture(scope="module", autouse=True)
def _opted_in():
    if os.environ.get("AISIM_VLLMBENCH_GPU_TEST") != "1":
        pytest.skip("set AISIM_VLLMBENCH_GPU_TEST=1 to run the vLLM self-benchmark on the GPU")
    require_real_vllm()
    # vLLM needs torch: where vLLM is installed, a torch that does not import is an error and not a skip.
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not _model_is_local():
        pytest.skip(f"{MODEL} is not in the local Hugging Face cache")


def _gpu_processes() -> set[str] | None:
    """The compute processes on the GPUs, or None where ``nvidia-smi`` is not there to ask."""
    if shutil.which("nvidia-smi") is None:
        return None
    listing = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return None if listing.returncode else {line.strip() for line in listing.stdout.splitlines() if line.strip()}


def _left_on_gpu(before: set[str] | None) -> set[str]:
    """The compute processes on the GPUs that were not there at ``before``, the listing a test took at its start.

    The GPUs of the machine may serve processes that are not of this test, on another GPU or of another user;
    only what a run adds is its own. Where ``nvidia-smi`` is not there to ask, nothing is counted.
    """
    after = _gpu_processes()
    return set() if before is None or after is None else after - before


def _running_vllm() -> str:
    import vllm

    return vllm.__version__


def _running_vllm_times_iterations() -> bool:
    return timing.supports_gpu_timing(_running_vllm())


def _request(tmp_path: Path, *phases: str, clock: str = "auto", budget: int = 600, options: dict | None = None) -> Path:
    """Write the request of one run and return its path."""
    document = {
        "schema": contract.REQUEST_SCHEMA,
        "schema_version": contract.REQUEST_SCHEMA_VERSION,
        "run": {
            "cell_id": "gpu-test",
            "plan_sha256": "0" * 64,
            "attempt_id": "attempt-0",
            "output_path": str(tmp_path / "results" / "benchmark.json"),
            "time_budget_seconds": budget,
        },
        "target": {
            "backend": rules.BACKEND,
            "backend_version": _running_vllm(),
            "model": {"path": MODEL, "served_name": MODEL, "revision": None, "has_expert_layers": False},
            "layout": dict.fromkeys(("tp", "pp", "dp", "cp", "moe_tp", "moe_ep", "nodes"), 1),
        },
        "engine": {
            "limits": {"max_num_batched_tokens": 128, "max_num_seqs": 16, "context_length": 512},
            "kv_cache_dtype": "auto",
            "graphs": {"policy": "explicit", "decode_batch_sizes": CAPTURE_SIZES},
            "options": {rules.BACKEND: options or {}},
        },
        "workload": {"phases": list(phases)},
        "state": {"prefill_prefix": "real"},
        "measurement": {"clock": clock, "warmup_iterations": 2},
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps(document))
    return path


def _command(request: Path, *flags: str) -> list[str]:
    return [sys.executable, str(LAUNCHER), "--request", str(request), "--", *ENGINE_FLAGS, *flags]


def _environment(cache_root: Path) -> dict[str, str]:
    environment = {**os.environ, "HF_HUB_OFFLINE": "1"}
    # The pod has no AISim on its path; the launcher makes its own directory importable.
    environment.pop("PYTHONPATH", None)
    # Keep the compiled model with the test's own files and out of the user's cache.
    environment["VLLM_CACHE_ROOT"] = str(cache_root)
    return environment


def _output_path(request: Path) -> Path:
    return Path(json.loads(request.read_text())["run"]["output_path"])


def _launch(request: Path, *flags: str, cache_root: Path | None = None) -> subprocess.CompletedProcess:
    """Start the launcher by path from a directory that holds nothing of AISim, and wait for it."""
    cwd = request.parent / "cwd"
    cwd.mkdir()
    return subprocess.run(
        _command(request, *flags),
        cwd=cwd,
        env=_environment(cache_root or request.parent / "vllm-cache"),
        capture_output=True,
        text=True,
        timeout=840,
        check=False,
    )


def _read(request: Path) -> dict:
    """The rank file of a run, held with the validators of the contract and the rules of the backend."""
    output = _output_path(request)
    data = output.read_bytes()
    result = json.loads(data)
    contract.validate_rank_set([result], rules.RULES)
    assert result["request"] == json.loads(request.read_text())
    merged_path = output.with_name("benchmark_merged.json")
    names = {"benchmark.json", reports.REPORTS_FOLDER}
    if result["status"] != contract.STATUS_FAILED:
        merged = json.loads(merged_path.read_text())
        contract.validate_merged(merged, [result], [contract.file_entry(output.name, data)], rules.RULES)
        names.add(merged_path.name)
    assert {path.name for path in output.parent.iterdir()} <= names
    if "grid" in result:
        inputs = result["grid"]["inputs"]
        # The host plans the same points from the request and from what the engine reported.
        planned = grid.grid_inputs(result["request"], result["engine"]["native"]["planning"])
        assert planned == inputs
        points = rules.RULES.grid(planned)["points"]
        record.check_rows(
            record.measurements_of([result]),
            ranks=1,
            gpu_time=result["protocol"]["timing"]["clock"] == contract.CLOCK_GPU,
            repeats=inputs["workload"]["decode_repeats"],
        )
        assert [row["point"]["benchmark_id"] for row in result["results"]] == [
            point["benchmark_id"] for point in points[: len(result["results"])]
        ]
    return result


def _check_complete(request: Path) -> dict:
    """What the gate accepts, and what Dynamo's GPU test asserts on a rank file: every point was measured as planned."""
    result = _read(request)
    phases = result["request"]["workload"]["phases"]
    mode = phases[0] if len(phases) == 1 else "agg"
    assert contract.check_results(0, mode, [str(_output_path(request))]) == 0
    rows = result["results"]
    assert len(rows) == result["grid"]["expected_points"] > 0
    assert {row["point"]["point_type"] for row in rows} == set(phases)
    for row in rows:
        (step,) = row["fpms"]
        assert step["counter_id"] == row["point"]["benchmark_id"]
        assert step["wall_time"] > 0
        assert step["scheduled_requests"] == contract.expected_scheduled_requests(row["point"])
    assert result["engine"]["version"] == _running_vllm()
    assert result["engine"]["native"]["unobserved_ranks"] == []
    return result


def _check_gpu_timed(result: dict, requested: str) -> None:
    """Every recorded sample of every point has the GPU time of its own model step."""
    native = result["engine"]["native"]
    assert result["protocol"]["timing"] == {
        "metric": "gpu_time",
        "clock": "gpu",
        "requested": requested,
        "status": "complete",
        "reason": None,
    }
    assert native["timing"] == {"requested": requested, "enabled": True, "reason": None, **rules.TIMING_IDENTITY}
    assert native["launcher"]["iteration_details"] is True
    # Per point, how far the worker's index of its steps is ahead of the scheduler's forward index.
    ahead = []
    for row in result["results"]:
        (step,) = row["fpms"]
        passes = step["vllm"]
        assert len(step["samples"]) == (1 if row["point"]["point_type"] == "prefill" else 2)
        # The flush steps of a point run after its samples, so its samples share one offset.
        (offset,) = {
            index - forward for index, forward in zip(passes["iteration_index"], passes["forward_index"], strict=True)
        }
        ahead.append(offset)
    run = result["run"]
    assert math.isclose(run["measured_seconds"], sum(row["fpms"][0]["wall_time"] for row in result["results"]))
    assert run["measured_seconds"] <= run["elapsed_seconds"]
    ended = native["ranks"][0]["end"]["timing"]
    assert (ended["status"], ended["reason"]) == ("complete", None)
    assert ended["counters"]["dummy_records"] == 0
    assert ended["counters"]["issued_steps"] == ended["counters"]["completed_steps"]
    # A waiting point needed a small number of flush steps, none of them recorded as a sample.
    flush = ended["flush"]
    assert all(int(steps) <= 4 for steps in flush["steps_per_point"])
    # One rank and no dummy batch: the worker's index of a step is its ordinal among the non-empty steps, and
    # the forward index is that ordinal without the flush steps, which take none. So the offset of a point is
    # the number of flush steps before it: zero for the first point, then growing by what each point took.
    assert ahead[0] == 0
    taken = [later - earlier for earlier, later in itertools.pairwise(ahead)]
    taken.append(flush["steps"] - ahead[-1])
    assert all(steps >= 0 for steps in taken)
    assert {str(steps): taken.count(steps) for steps in set(taken) if steps} == flush["steps_per_point"]
    assert sum(1 for steps in taken if steps) == flush["points"]


def _check_host_clock(result: dict, requested: str, reason: str) -> None:
    assert result["protocol"]["timing"] == {
        "metric": "wall_time",
        "clock": "host",
        "requested": requested,
        "status": "unavailable",
        "reason": reason,
    }
    native = result["engine"]["native"]
    assert (native["timing"]["enabled"], native["timing"]["reason"]) == (False, reason)
    assert native["launcher"]["iteration_details"] is False
    assert native["ranks"][0]["end"]["timing"]["counters"] is None
    for row in result["results"]:
        (step,) = row["fpms"]
        assert "gpu_time" not in step and step["vllm"]["elapsed_ms"] is None


def _check_process(completed: subprocess.CompletedProcess, request: Path, before: set[str] | None) -> None:
    output = _output_path(request)
    merged = output.with_name("benchmark_merged.json")
    assert f"[vllmbench] complete: wrote {output}, {merged}" in completed.stderr.splitlines()
    # The engine collects stats without vLLM's logging stat logger: no line per iteration.
    assert not re.search(r"Iteration\(\d+\)", completed.stdout + completed.stderr)
    assert "Traceback" not in completed.stderr
    assert not _left_on_gpu(before)


def test_a_run_of_both_phases_times_every_point_on_the_gpu_and_on_the_host_clock(tmp_path):
    before = _gpu_processes()
    request = _request(tmp_path, "prefill", "decode")
    completed = _launch(request)

    assert completed.returncode == 0, completed.stderr[-4000:]
    result = _check_complete(request)
    if _running_vllm_times_iterations():
        _check_gpu_timed(result, "auto")
    else:
        _check_host_clock(result, "auto", "vllm_version_below_0.35.0")
    _check_process(completed, request, before)


def test_decode_run_on_the_host_clock_carries_no_gpu_field(tmp_path):
    before = _gpu_processes()
    request = _request(tmp_path, "decode", clock="host")
    completed = _launch(request)

    assert completed.returncode == 0, completed.stderr[-4000:]
    _check_host_clock(_check_complete(request), "host", "disabled_by_flag")
    _check_process(completed, request, before)


def test_the_execution_observers_run_beside_the_benchmark(tmp_path, monkeypatch):
    """The observer classes of a collector cell, with the output directory that the observers take outside a cell."""
    provenance, observed = tmp_path / "provenance.json", tmp_path / "observed"
    provenance.write_text(json.dumps({"run_id": "gpu-test", "purpose": "matched_serving_accuracy"}))
    monkeypatch.setenv("FPM_EXECUTION_PROVENANCE_FILE", str(provenance))
    monkeypatch.setenv("FPM_EXECUTION_OUTPUT_DIR", str(observed))
    before = _gpu_processes()
    request = _request(tmp_path, "prefill", options={"observer": "execution"})
    worker, scheduler = rules.OBSERVERS["execution"]
    completed = _launch(request, "--worker-cls", worker, "--scheduler-cls", scheduler)

    assert completed.returncode == 0, completed.stderr[-4000:]
    _check_complete(request)
    records = {path.name: json.loads(path.read_text()) for path in observed.glob("fpm-*.json")}
    assert set(records) == {
        "fpm-cpu-scheduler-dp0.json",
        "fpm-cpu-worker-dp0-tp0-pp0.json",
        "fpm-execution-worker-dp0-tp0-pp0.json",
    }
    # On a release that the observers are not audited for, such as 0.34.0, the record says so.
    from fpm_memory_observer import EXECUTION_SUPPORTED_VERSIONS, audited_release

    audited = audited_release(importlib.metadata.version("vllm"), EXECUTION_SUPPORTED_VERSIONS)
    assert records["fpm-execution-worker-dp0-tp0-pp0.json"]["status"] == ("observed" if audited else "unresolved")
    _check_process(completed, request, before)


def test_a_run_with_another_output_path_loads_the_compiled_model(tmp_path):
    """The settings of the benchmark are in no key of vLLM's compile cache."""
    root = tmp_path / "vllm-cache"
    compiled = []
    for name, phase in (("first", "prefill"), ("second", "decode")):
        (tmp_path / name).mkdir()
        request = _request(tmp_path / name, phase)
        completed = _launch(request, cache_root=root)
        assert completed.returncode == 0, completed.stderr[-4000:]
        _check_complete(request)
        compiled.append({path.name for path in (root / "torch_compile_cache").iterdir()})
    assert compiled[0] and compiled[0] == compiled[1]


def test_required_gpu_timing_is_kept_or_refused(tmp_path):
    before = _gpu_processes()
    request = _request(tmp_path, "prefill", clock="gpu")
    completed = _launch(request)

    if _running_vllm_times_iterations():
        assert completed.returncode == 0, completed.stderr[-4000:]
        _check_gpu_timed(_check_complete(request), "gpu")
        _check_process(completed, request, before)
    else:
        # Known before the engine is built: refused by the table of the release.
        assert completed.returncode == 64
        result = _read(request)
        assert result["error"]["reason"] == "rejected"
        assert "its GPU iteration timing starts with release 0.35.0" in result["error"]["detail"]
        assert "engine" not in result
        assert not _left_on_gpu(before)


def test_a_budget_that_ends_in_the_engine_build_leaves_a_partial_result_without_rows(tmp_path):
    """The budget counts from the start of the process. The points are planned, and the engine is never released."""
    before = _gpu_processes()
    request = _request(tmp_path, "decode", budget=1)
    completed = _launch(request)

    assert completed.returncode == 66, completed.stderr[-4000:]
    result = _read(request)
    assert (result["status"], result["stop_reason"], result["results"]) == ("partial", "timeout", [])
    assert result["grid"]["expected_points"] > 0
    (folder,) = (_output_path(request).parent / reports.REPORTS_FOLDER).iterdir()
    assert not (folder / reports.GO_FILE).exists()
    assert not _left_on_gpu(before)


def _reported(request: Path) -> collections.Counter:
    """How many reports of each kind the engine of the running launch has written."""
    seen: collections.Counter = collections.Counter()
    for path in (_output_path(request).parent / reports.REPORTS_FOLDER).glob("*/rank0.jsonl"):
        lines = path.read_text().splitlines(keepends=True)
        seen.update(json.loads(line)["kind"] for line in lines if line.endswith("\n"))
    return seen


@pytest.mark.parametrize(("moment", "kind", "count"), [("hold", "plan", 1), ("sweep", "measured", 40)])
def test_a_stop_of_the_launcher_alone_ends_the_run_where_it_is(tmp_path, moment, kind, count):
    """SIGTERM to the launcher process and to none of its children, before the release and in the middle of the sweep.

    The launcher shuts the engine down, and vLLM's EngineCore then finishes every request and keeps stepping for
    as long as the scheduler says it has requests. The benchmark must end at that moment, and the result holds the
    points done so far; it must not run on to a complete one while the launcher reports the stop.
    """
    before = _gpu_processes()
    request = _request(tmp_path, "prefill", "decode")
    output = _output_path(request)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    log = tmp_path / "launcher.log"
    with open(log, "w") as stream:
        # A session of its own, so that the signal below reaches the launcher alone and whatever is left of
        # the run can be found and ended.
        process = subprocess.Popen(
            _command(request),
            cwd=cwd,
            env=_environment(tmp_path / "vllm-cache"),
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            give_up = time.monotonic() + 600
            while process.poll() is None and _reported(request)[kind] < count:
                assert time.monotonic() < give_up, log.read_text(errors="replace")[-4000:]
                time.sleep(0.01)
            assert process.poll() is None, log.read_text(errors="replace")[-4000:]
            stopped_at = time.time()
            process.send_signal(signal.SIGTERM)
            returncode = process.wait(timeout=180)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    text = log.read_text(errors="replace")

    assert returncode == 65, text[-4000:]
    assert "[vllmbench] FAILED: stopped" in text
    # EngineCore left its loop by itself; vLLM did not have to kill it at the end of its shutdown window.
    assert "force killing" not in text
    assert "Traceback" not in text
    result = _read(request)
    assert (result["status"], result["stop_reason"]) == ("failed", "signal")
    assert (result["error"]["reason"], result["error"]["detail"]) == ("stopped", "signal SIGTERM")
    # The run ended where the stop came: the file holds the points done by then and was written at once.
    if moment == "sweep":
        assert 0 < len(result["results"]) < result["coverage"]["expected_points"]
    else:
        assert result["results"] == []
    assert output.stat().st_mtime - stopped_at < 10
    seen = _reported(request)
    assert (seen["aborted"], seen["failed"], seen["end"]) == (1, 0, 0)
    assert not _left_on_gpu(before)
    # No process of the run is left in its session.
    with pytest.raises(ProcessLookupError):
        os.killpg(process.pid, 0)


def test_a_refused_flag_leaves_a_failed_result_and_starts_no_engine(tmp_path):
    request = _request(tmp_path, "decode")
    completed = _launch(request, "--benchmark-mode", "decode")

    assert completed.returncode == 64
    result = _read(request)
    assert result["error"]["reason"] == "rejected"
    assert "workload.phases of the request takes its place" in result["error"]["detail"]
    assert "engine" not in result
    assert [path.name for path in _output_path(request).parent.iterdir()] == ["benchmark.json"]
