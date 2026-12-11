# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The collector's gate, ``fpm_exec.sh``, in the mode of a cell of AISim's vLLM producer. No vLLM, no GPU.

The whole script runs, staged by the helpers of test_fpm_exec.py and test_fpm_sglbench_gate.py. The mode is
switched on the way the collector does it, by the two lines ``vllm_fpm_builder.py`` adds to
``collector-runtime-env.sh``. The three preflight files are stand-ins that leave a mark; the one of the vLLM
launcher also records the arguments the gate gave it. The engine is the FAKE launcher of the SGLang gate tests: a
short program that writes typed-in result files and ends the way a launcher ends. It is not the launcher and no
engine produced the files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from collector.fpm_forward import sglang_fpm_builder, vllm_fpm_builder

from .test_fpm_exec import _benchmark_result, _run
from .test_fpm_sglbench_gate import ENGINE_EXITED, _complete_files, _engine_report, _fake_launcher, _stage_cell

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# The pod holds the runtime files flat in one directory and imports them by their plain names. The directory
# goes to the END of the path so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_launcher as launcher

pytestmark = pytest.mark.unit

# The cell builder writes the two lines and the gate reads them; neither file can import the other.
SWITCH = vllm_fpm_builder.GATE_SWITCH_ENV
CLOCK = vllm_fpm_builder.GATE_TIMING_SOURCE_ENV


def _stage_vllm_cell(tmp_path: Path, *, switch: str | None = "1", clock: str | None = "cuda-event", **options):
    """One staged pod of a cell of AISim's vLLM producer; ``switch`` and ``clock`` are the values of its lines."""
    staged = _stage_cell(tmp_path, switch=None, **options)
    for name in (SWITCH, CLOCK):
        staged.env.pop(name, None)
    staged.vllmbench_preflight_ran = tmp_path / "vllmbench-preflight-ran"
    (staged.workdir / "vllmbench_preflight.py").write_text(
        f"import json, sys\nopen({str(staged.vllmbench_preflight_ran)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    with (staged.workdir / "collector-runtime-env.sh").open("a") as handle:
        if switch is not None:
            handle.write(f"export {SWITCH}={switch}\n")
        if clock is not None:
            handle.write(f"export {CLOCK}={clock}\n")
    return staged


def test_the_switch_names_are_the_gates(tmp_path):
    script = (RUNTIME / "fpm_exec.sh").read_text()

    assert (SWITCH, CLOCK) == ("AISIMULATE_VLLMBENCH_GATE", "AISIMULATE_VLLMBENCH_TIMING_SOURCE")
    assert f'case "${{{SWITCH}:-}}" in' in script and f'case "${{{CLOCK}:-}}" in' in script
    assert SWITCH != sglang_fpm_builder.GATE_SWITCH_ENV


@pytest.mark.parametrize("clock", ["auto", "cuda-event", "host"])
def test_complete_files_give_0_with_no_etcd_and_the_vllm_launcher_preflight_is_given_the_clock(tmp_path, clock):
    staged = _stage_vllm_cell(tmp_path, clock=clock)
    _fake_launcher(tmp_path, staged, files=_complete_files(staged), exit_code=launcher.EXIT_COMPLETE)
    done = _run(staged)

    assert done.returncode == 0, done.stderr
    # No etcd was started or waited for, and the engine is given no endpoint.
    assert not (staged.results / "etcd.log").exists()
    assert "etcd exited" not in done.stderr and "etcd readiness timeout" not in done.stderr
    assert _engine_report(staged)["etcd_endpoints"] is None
    # The launcher's own preflight ran, with the clock of the plan, and neither of the two others.
    assert json.loads(staged.vllmbench_preflight_ran.read_text()) == ["--benchmark-timing-source", clock]
    assert not staged.sglbench_preflight_ran.exists() and not staged.dynamo_preflight_ran.exists()
    # The launcher ended by itself inside the grace period; nothing had to be killed.
    assert "sending SIGKILL" not in done.stderr


def test_a_failing_preflight_ends_the_cell_before_the_launcher_starts(tmp_path):
    staged = _stage_vllm_cell(tmp_path)
    (staged.workdir / "vllmbench_preflight.py").write_text(
        "import sys\nprint('[vllmbench] preflight FAILED: vLLM is not installed', file=sys.stderr)\nsys.exit(1)\n"
    )
    _fake_launcher(tmp_path, staged, files=_complete_files(staged), exit_code=launcher.EXIT_COMPLETE)
    done = _run(staged)

    assert done.returncode == 1
    assert "[vllmbench] preflight FAILED: vLLM is not installed" in done.stderr
    assert not staged.engine_report.exists()
    assert list(staged.results.glob("benchmark*")) == []


@pytest.mark.parametrize(
    ("exit_code", "expected"),
    [(launcher.EXIT_REJECTED, 64), (launcher.EXIT_FAILED, 65), (launcher.EXIT_INTERNAL, 70)],
)
def test_no_file_gives_the_status_the_launcher_ended_with(tmp_path, exit_code, expected):
    staged = _stage_vllm_cell(tmp_path)
    _fake_launcher(tmp_path, staged, files={}, exit_code=exit_code, final_wait=0)
    done = _run(staged)

    assert done.returncode == expected
    assert ENGINE_EXITED in done.stderr


def test_the_failed_rank_file_of_the_scheduler_gives_1_with_its_reason(tmp_path):
    staged = _stage_vllm_cell(tmp_path)
    # What the scheduler writes when it ends the sweep (runtime/vllmbench_scheduler.py, _bench_write_results): the
    # reason under ``error`` and no ``errors`` list. The launcher leaves a file of the scheduler as it is.
    failed = _benchmark_result(status="failed", valid=False)
    del failed["errors"]
    failed["error"] = "gpu_timing_invalid:step_without_iteration_details:ordinal=7"
    _fake_launcher(
        tmp_path, staged, files={str(staged.benchmark_output): failed}, exit_code=launcher.EXIT_FAILED, final_wait=0
    )
    done = _run(staged)

    assert done.returncode == 1
    assert (
        "status='failed' valid=False errors=None error='gpu_timing_invalid:step_without_iteration_details:ordinal=7'"
    ) in done.stderr


def test_the_failed_rank_file_of_the_launcher_gives_1_with_its_reason(tmp_path):
    staged = _stage_vllm_cell(tmp_path)
    # What the launcher writes where a failed run left no rank file (runtime/vllmbench_artifact.py,
    # build_failed_rank_artifact): the reason under both keys.
    reason = "rejected: data parallelism needs a model with expert layers"
    failed = _benchmark_result(status="failed", valid=False)
    failed.update(error=reason, errors=[reason])
    _fake_launcher(
        tmp_path, staged, files={str(staged.benchmark_output): failed}, exit_code=launcher.EXIT_REJECTED, final_wait=0
    )
    done = _run(staged)

    assert done.returncode == 1
    assert f"status='failed' valid=False errors=[{reason!r}] error={reason!r}" in done.stderr


@pytest.mark.parametrize(
    ("switch", "clock", "environment", "message"),
    [
        ("yes", "host", {}, f"{SWITCH} must be unset, empty or 1"),
        ("1", None, {}, f"{CLOCK} must be auto, cuda-event or host"),
        ("1", "gpu", {}, f"{CLOCK} must be auto, cuda-event or host"),
        ("1", "host", {"FPM_NODE_COUNT": "2"}, f"{SWITCH}=1 requires FPM_NODE_COUNT=1 and FPM_NODE_RANK=0"),
    ],
    ids=["switch-value", "no-clock", "unknown-clock", "two-nodes"],
)
def test_a_bad_switch_a_bad_clock_or_a_second_node_gives_2_before_anything_starts(
    tmp_path, switch, clock, environment, message
):
    staged = _stage_vllm_cell(tmp_path, switch=switch, clock=clock)
    if environment:
        env_script = staged.workdir / "fpm_env.sh"
        text = env_script.read_text()
        for name, value in environment.items():
            assert f"export {name}=1" in text
            text = text.replace(f"export {name}=1", f"export {name}={value}")
        env_script.write_text(text)
    _fake_launcher(tmp_path, staged, files=_complete_files(staged), exit_code=launcher.EXIT_COMPLETE)
    done = _run(staged)

    assert done.returncode == 2
    assert message in done.stderr
    assert not staged.vllmbench_preflight_ran.exists() and not staged.engine_report.exists()


def test_the_two_launcher_modes_cannot_both_be_switched_on(tmp_path):
    staged = _stage_vllm_cell(tmp_path)
    with (staged.workdir / "collector-runtime-env.sh").open("a") as handle:
        handle.write(f"export {sglang_fpm_builder.GATE_SWITCH_ENV}=1\n")
    _fake_launcher(tmp_path, staged, files=_complete_files(staged), exit_code=launcher.EXIT_COMPLETE)
    done = _run(staged)

    assert done.returncode == 2
    assert f"{SWITCH} and {sglang_fpm_builder.GATE_SWITCH_ENV} cannot both be 1" in done.stderr
    assert not staged.engine_report.exists()


def test_without_the_switch_the_cell_is_a_dynamo_cell(tmp_path):
    staged = _stage_vllm_cell(tmp_path, switch=None, clock=None, etcd_stub=True)
    _fake_launcher(
        tmp_path, staged, files=_complete_files(staged), exit_code=launcher.EXIT_COMPLETE, ends_on_sigterm=True
    )
    done = _run(staged)

    assert done.returncode == 0, done.stderr
    assert staged.dynamo_preflight_ran.exists() and not staged.vllmbench_preflight_ran.exists()
    assert _engine_report(staged)["etcd_endpoints"] is not None
