# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The engine flags and the assertions on the result points follow ai-dynamo/dynamo (Apache-2.0,
# https://github.com/ai-dynamo/dynamo), tests/vllm_self_benchmark/test_self_benchmark_gpu.py at
# 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.
"""Real-GPU run of AISim's vLLM self-benchmark launcher. Opt-in.

The test starts ``collector/fpm_forward/runtime/vllmbench_launcher.py`` by path, as a pod does, with the
interpreter that runs pytest, and reads the result files. It is skipped unless all of these hold:

* ``AISIM_VLLMBENCH_GPU_TEST=1`` is set;
* vLLM is installed for this interpreter and CUDA is available;
* the model (``AISIM_VLLMBENCH_GPU_MODEL``, default ``Qwen/Qwen3-0.6B``) is in the local Hugging Face cache,
  or the variable names a local directory. The engine is started with ``HF_HUB_OFFLINE=1``.

Run it with the interpreter of a vLLM environment, one engine at a time on the GPU::

    AISIM_VLLMBENCH_GPU_TEST=1 <vllm python> -m pytest --noconftest -o addopts="" --strict-markers \
        tests/e2e/collector/test_fpm_vllmbench_gpu.py

``--noconftest`` leaves out ``tests/conftest.py``, which needs the AISim package.
"""

from __future__ import annotations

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
LAUNCHER = RUNTIME / "vllmbench_launcher.py"
MODEL = os.environ.get("AISIM_VLLMBENCH_GPU_MODEL", "Qwen/Qwen3-0.6B")
GPU_TIMING_KEYS = {"requested", "status", "reason", "source", "timing_scope", "clock", "span"}

# A small engine and a small grid: CUDA graphs for one to eight requests, sixteen sequences, 512 tokens.
ENGINE_FLAGS = [
    "--model",
    MODEL,
    "--compilation-config",
    '{"cudagraph_capture_sizes":[1,2,4,8]}',
    "--max-num-seqs",
    "16",
    "--max-num-batched-tokens",
    "128",
    "--gpu-memory-utilization",
    "0.45",
    "--max-model-len",
    "512",
    "--benchmark-warmup-iterations",
    "2",
    "--benchmark-timeout",
    "240",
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


def _launch(
    tmp_path: Path, mode: str, *flags: str, cache_root: Path | None = None
) -> tuple[subprocess.CompletedProcess, Path]:
    """Start the launcher by path from a directory that holds nothing of AISim, and wait for it."""
    output = tmp_path / "results" / "benchmark.json"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    environment = {**os.environ, "HF_HUB_OFFLINE": "1"}
    # The pod has no AISim on its path; the launcher makes its own directory importable.
    environment.pop("PYTHONPATH", None)
    # Keep the compiled model with the test's own files and out of the user's cache.
    environment["VLLM_CACHE_ROOT"] = str(cache_root or tmp_path / "vllm-cache")
    completed = subprocess.run(
        [
            sys.executable,
            str(LAUNCHER),
            *ENGINE_FLAGS,
            "--benchmark-mode",
            mode,
            "--benchmark-output-path",
            str(output),
            *flags,
        ],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        timeout=840,
        check=False,
    )
    return completed, output


def _check_points(data: dict, mode: str) -> list[dict]:
    """What Dynamo's GPU test asserts on a rank file: every point produced a real forward-pass measurement."""
    assert data["schema_version"] == 2
    assert data["config"]["mode"] == mode
    assert data["valid"] is True, (data["coverage"], data["skipped_points"], data["missing_phases"])
    assert (data["status"], data["usable"]) == ("complete", True)
    results = data["results"]
    assert results
    assert [result["point"]["benchmark_id"] for result in results] == list(range(1, len(results) + 1))
    for result in results:
        point = result["point"]
        (fpm,) = result["fpms"]
        assert fpm["counter_id"] == point["benchmark_id"]
        assert fpm["wall_time"] > 0
        scheduled = fpm["scheduled_requests"]
        if point["point_type"] == "prefill":
            assert scheduled["num_prefill_requests"] == point["batch_size"]
            assert scheduled["sum_prefill_tokens"] == point["total_prefill_tokens"]
            assert scheduled["sum_prefill_kv_tokens"] == point["total_kv_read_tokens"]
        else:
            assert scheduled["num_decode_requests"] == point["batch_size"]
            assert scheduled["sum_decode_kv_tokens"] == point["total_kv_read_tokens"]
    expected_types = {"prefill": {"prefill"}, "decode": {"decode"}, "agg": {"prefill", "decode"}}[mode]
    assert {result["point"]["point_type"] for result in results} == expected_types
    return results


def _check_result_files(output: Path, data: dict) -> dict:
    merged_path = output.with_name(f"{output.stem}_merged{output.suffix}")
    merged = json.loads(merged_path.read_text())
    assert merged["artifact_type"] == "merged"
    assert merged["run_id"] == data["run_id"]
    assert len(merged["iteration_groups"]) == len(data["results"])
    assert merged["dp"]["ranks"] == [0]
    assert merged["producer"] == data["producer"]
    assert data["producer"]["name"] == "aisim_vllmbench"
    assert data["producer"]["written_by"] == "scheduler"
    sidecar = json.loads(Path(merged["worker_probe_path"]).read_text())
    assert sidecar["schema"] == "dynamo.fpm.benchmark_worker_probe"
    assert sidecar["run_id"] == data["run_id"]
    assert sorted(path.name for path in output.parent.iterdir()) == [
        "benchmark.json",
        "benchmark_merged.json",
        "benchmark_merged_worker_probe.json",
    ]
    return merged


def _check_gpu_timed(data: dict, merged: dict, requested: str) -> None:
    """Every recorded sample of every point has the GPU time of its own model step."""
    block = data["gpu_timing"]
    assert set(block) == GPU_TIMING_KEYS
    assert (block["requested"], block["status"], block["reason"]) == (requested, "complete", None)
    assert (block["source"], block["timing_scope"], block["clock"]) == (
        "vllm_iteration_record",
        "model_step_cuda",
        "cuda_event",
    )
    previous_index = -1
    # Per point, how far the worker's index of its steps is ahead of the scheduler's forward index.
    ahead = []
    for result in data["results"]:
        (fpm,) = result["fpms"]
        assert math.isfinite(fpm["gpu_time"]) and fpm["gpu_time"] > 0
        assert "benchmark_sample" not in fpm
        measurement = fpm["benchmark_measurement"]
        samples = measurement["raw_fpms"]
        assert len(samples) == (1 if result["point"]["point_type"] == "prefill" else 2)
        offsets = set()
        for sample in samples:
            record = sample["benchmark_sample"]["gpu_timing"]
            assert set(record) == {"iteration_index", "elapsed_ms"}
            assert record["iteration_index"] > previous_index
            previous_index = record["iteration_index"]
            offsets.add(record["iteration_index"] - sample["benchmark_sample"]["forward_index"])
            assert sample["gpu_time"] == record["elapsed_ms"] / 1000.0
            assert sample["wall_time"] > 0
        # The flush steps of a point run after its samples, so its samples share one offset.
        assert len(offsets) == 1
        ahead.append(offsets.pop())
        reduced = sorted(samples[index]["gpu_time"] for index in measurement["estimate"]["raw_sample_indices"])
        assert fpm["gpu_time"] == reduced[len(reduced) // 2]
    groups = data["iteration_groups"]
    assert [group["gpu_time"] for group in groups] == [result["fpms"][0]["gpu_time"] for result in data["results"]]
    assert math.isclose(data["timing"]["measured_gpu_iteration_seconds"], sum(group["gpu_time"] for group in groups))
    assert data["timing"]["measured_gpu_iteration_seconds"] <= data["timing"]["benchmark_elapsed_seconds"]
    # Host-clock fields stay what they are.
    assert data["measurement_protocol"]["timing_metric"] == "scheduler_wall_time"
    assert math.isclose(data["timing"]["measured_iteration_seconds"], sum(group["wall_time"] for group in groups))
    diagnostics = data["gpu_timing_diagnostics"]
    assert diagnostics["counters"]["dummy_records"] == 0
    assert diagnostics["counters"]["issued_steps"] == diagnostics["counters"]["completed_steps"]
    # A waiting point needed a small number of flush steps, none of them recorded as a sample.
    flush = diagnostics["flush"]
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
    assert merged["gpu_timing"] == block
    assert merged["timing"]["measured_gpu_iteration_seconds"] == data["timing"]["measured_gpu_iteration_seconds"]
    assert merged["launcher"]["timing"] == {"requested": requested, "enabled": True, "reason": None}
    assert merged["launcher"]["engine"]["iteration_details"] is True


def _check_host_clock(data: dict, merged: dict, output: Path, requested: str, reason: str) -> None:
    block = data["gpu_timing"]
    assert set(block) == GPU_TIMING_KEYS
    assert (block["requested"], block["status"], block["reason"]) == (requested, "unavailable", reason)
    text = output.read_text()
    assert '"gpu_time"' not in text
    assert '"elapsed_ms"' not in text
    assert "measured_gpu_iteration_seconds" not in data["timing"]
    assert "gpu_timing_diagnostics" not in data
    assert merged["launcher"]["timing"] == {"requested": requested, "enabled": False, "reason": reason}
    assert merged["launcher"]["engine"]["iteration_details"] is False


def _check_process(completed: subprocess.CompletedProcess, output: Path, before: set[str] | None) -> None:
    lines = completed.stderr.splitlines()
    merged_path = output.with_name(f"{output.stem}_merged{output.suffix}")
    assert f"[vllmbench] complete: wrote {merged_path}" in lines
    # The engine collects stats without vLLM's logging stat logger: no line per iteration.
    assert not re.search(r"Iteration\(\d+\)", completed.stdout + completed.stderr)
    assert "Traceback" not in completed.stderr
    assert not _left_on_gpu(before)


def _running_vllm_times_iterations() -> bool:
    sys.path.append(str(RUNTIME))
    try:
        import vllm
        import vllmbench_timing

        return vllmbench_timing.supports_gpu_timing(vllm.__version__)
    finally:
        sys.path.remove(str(RUNTIME))


def test_agg_run_times_every_point_on_the_gpu_and_on_the_host_clock(tmp_path):
    before = _gpu_processes()
    completed, output = _launch(tmp_path, "agg")

    assert completed.returncode == 0, completed.stderr[-4000:]
    data = json.loads(output.read_text())
    _check_points(data, "agg")
    merged = _check_result_files(output, data)
    if _running_vllm_times_iterations():
        _check_gpu_timed(data, merged, "auto")
    else:
        _check_host_clock(data, merged, output, "auto", "vllm_version_below_0.35.0")
    _check_process(completed, output, before)


def test_decode_run_on_the_host_clock_carries_no_gpu_field(tmp_path):
    before = _gpu_processes()
    completed, output = _launch(tmp_path, "decode", "--benchmark-timing-source", "host")

    assert completed.returncode == 0, completed.stderr[-4000:]
    data = json.loads(output.read_text())
    _check_points(data, "decode")
    merged = _check_result_files(output, data)
    _check_host_clock(data, merged, output, "host", "disabled_by_flag")
    _check_process(completed, output, before)


def test_the_execution_observers_run_beside_the_benchmark(tmp_path, monkeypatch):
    """The observer classes of a collector cell, with the output directory that the observers take outside a cell."""
    provenance, observed = tmp_path / "provenance.json", tmp_path / "observed"
    provenance.write_text(json.dumps({"run_id": "gpu-test", "purpose": "matched_serving_accuracy"}))
    monkeypatch.setenv("FPM_EXECUTION_PROVENANCE_FILE", str(provenance))
    monkeypatch.setenv("FPM_EXECUTION_OUTPUT_DIR", str(observed))
    before = _gpu_processes()
    completed, output = _launch(
        tmp_path,
        "prefill",
        *("--worker-cls", "fpm_memory_worker.FpmExecutionWorker"),
        *("--scheduler-cls", "fpm_memory_vllmbench_scheduler.FpmExecutionVllmBenchScheduler"),
    )

    assert completed.returncode == 0, completed.stderr[-4000:]
    data = json.loads(output.read_text())
    _check_points(data, "prefill")
    _check_result_files(output, data)
    records = {path.name: json.loads(path.read_text()) for path in observed.glob("fpm-*.json")}
    assert set(records) == {
        "fpm-cpu-scheduler-dp0.json",
        "fpm-cpu-worker-dp0-tp0-pp0.json",
        "fpm-execution-worker-dp0-tp0-pp0.json",
    }
    # On a release that the observers are not audited for, such as 0.34.0, the record says so.
    sys.path.append(str(RUNTIME))
    from fpm_memory_observer import EXECUTION_SUPPORTED_VERSIONS, audited_release

    audited = audited_release(importlib.metadata.version("vllm"), EXECUTION_SUPPORTED_VERSIONS)
    assert records["fpm-execution-worker-dp0-tp0-pp0.json"]["status"] == ("observed" if audited else "unresolved")
    _check_process(completed, output, before)


def test_a_run_with_another_output_path_loads_the_compiled_model(tmp_path):
    """The settings of the benchmark are in no key of vLLM's compile cache."""
    root = tmp_path / "vllm-cache"
    compiled = []
    for name, mode in (("first", "prefill"), ("second", "decode")):
        (tmp_path / name).mkdir()
        completed, output = _launch(tmp_path / name, mode, cache_root=root)
        assert completed.returncode == 0, completed.stderr[-4000:]
        _check_points(json.loads(output.read_text()), mode)
        compiled.append({path.name for path in (root / "torch_compile_cache").iterdir()})
    assert compiled[0] and compiled[0] == compiled[1]


def test_required_gpu_timing_is_kept_or_refused(tmp_path):
    before = _gpu_processes()
    completed, output = _launch(tmp_path, "prefill", "--benchmark-timing-source", "cuda-event")

    if _running_vllm_times_iterations():
        assert completed.returncode == 0, completed.stderr[-4000:]
        data = json.loads(output.read_text())
        _check_points(data, "prefill")
        _check_gpu_timed(data, _check_result_files(output, data), "cuda-event")
        _check_process(completed, output, before)
    else:
        # Known before the engine is built: refused, with a failed artifact of the launcher.
        assert completed.returncode == 64
        failed = json.loads(output.read_text())
        assert (failed["status"], failed["producer"]["written_by"]) == ("failed", "launcher")
        assert "gpu_timing_unavailable:vllm_version_below_0.35.0" in failed["error"]
        assert not _left_on_gpu(before)


def test_a_stop_of_the_launcher_alone_ends_the_sweep_where_it_is(tmp_path):
    """SIGTERM to the launcher process and to none of its children, in the middle of the sweep.

    The launcher shuts the engine down, and vLLM's EngineCore then finishes every request and keeps stepping for
    as long as the scheduler says it has requests. The benchmark must end at that moment with a failed rank file
    of the points done so far, and not run on to a complete one while the launcher reports the stop.
    """
    before = _gpu_processes()
    output = tmp_path / "results" / "benchmark.json"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "VLLM_CACHE_ROOT": str(tmp_path / "vllm-cache")}
    environment.pop("PYTHONPATH", None)
    log = tmp_path / "launcher.log"
    command = [sys.executable, str(LAUNCHER), *ENGINE_FLAGS, "--benchmark-mode", "agg"]
    with open(log, "w") as stream:
        # A session of its own, so that the signal below reaches the launcher alone and whatever is left of
        # the run can be found and ended.
        process = subprocess.Popen(
            [*command, "--benchmark-output-path", str(output)],
            cwd=cwd,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            give_up = time.monotonic() + 600
            started_points = 0
            while process.poll() is None and started_points < 40:
                assert time.monotonic() < give_up, log.read_text(errors="replace")[-4000:]
                time.sleep(0.05)
                started_points = len(re.findall(r"Benchmark (?:prefill|decode):", log.read_text(errors="replace")))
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
    assert "[vllmbench] FAILED: stopped: signal SIGTERM" in text
    # EngineCore left its loop by itself; vLLM did not have to kill it at the end of its shutdown window.
    assert "force killing" not in text
    rank = json.loads(output.read_text())
    assert (rank["status"], rank["valid"], rank["usable"]) == ("failed", False, False)
    assert rank["producer"]["written_by"] == "scheduler"
    assert rank["error"].startswith("engine_shutdown:")
    # The sweep ended where the stop came: the file holds the points done by then and was written at once.
    assert 0 < len(rank["results"]) < rank["coverage"]["expected_points"]
    assert output.stat().st_mtime - stopped_at < 10
    assert [path.name for path in output.parent.iterdir()] == ["benchmark.json"]
    assert not _left_on_gpu(before)
    # No process of the run is left in its session.
    with pytest.raises(ProcessLookupError):
        os.killpg(process.pid, 0)


def test_a_refused_flag_leaves_a_failed_artifact_and_starts_no_engine(tmp_path):
    completed, output = _launch(tmp_path, "decode", "--benchmark-power-window-s", "2")

    assert completed.returncode == 64
    assert "[vllmbench] FAILED: rejected: --benchmark-power-window-s is not supported" in completed.stderr
    failed = json.loads(output.read_text())
    assert (failed["schema_version"], failed["status"]) == (2, "failed")
    assert failed["producer"]["written_by"] == "launcher"
    assert [path.name for path in output.parent.iterdir()] == ["benchmark.json"]
