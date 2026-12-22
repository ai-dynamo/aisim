# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The collector's gate, ``fpm_exec.sh``, for a cell with a declared launch. No SGLang, no GPU.

The whole script runs, staged by the helpers of test_fpm_exec.py. What differs from those tests:

- A cell is declared the way its two files declare it. ``fpm_env.sh`` exports the two lifecycle names of
  ``aisim.fpm_contract`` in the form the Generator writes, and ``collector-runtime-env.sh`` names the
  preflight in the shell array ``fpm_preflight_command``, each word quoted. An SGLang self-benchmark cell is
  such a cell: its engine ends by itself, it needs no discovery service, its result files are of version 4,
  and its work folder holds the files the collector stages for it.
- ``PATH`` holds the commands the gate runs and nothing else, so no ``etcd`` of the machine can be found.
  Tests that have to show that etcd was NOT started keep the trace-writing stub of test_fpm_exec.py there.
- ``python3`` of that ``PATH`` writes down the arguments of every call before it runs it, so a test can say
  which program checked the result files and with which arguments.
- The preflight files are stand-ins that leave a mark. The preflight itself is tested in
  test_fpm_sglbench_preflight.py; one test here stages the shipped file, to show that the gate starts it by
  path and stops on its failure.
- The engine is a FAKE launcher: a short Python program that writes the result files it was handed and ends
  the way ``sglbench_launcher.py`` ends, with its exit codes and its wait after the last file. It is not the
  launcher and no engine produced the files. The files of an SGLang cell are built and serialized by the
  launcher's own artifact module from FAKE times, and the gate has them checked by the contract module that
  is staged beside it.

The tests of a cell without a launch description run the same script, to show that such a cell gets the steps
of a Dynamo cell whatever the gate's process inherited.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_artifact as artifact
from collector.fpm_forward.sglang_backend import _STAGED_PATTERNS

from aisim.fpm_contract import FPM_DISCOVERY_ENV, FPM_DISCOVERY_MODES, FPM_EXITS_WHEN_DONE_ENV

from .test_fpm_exec import (
    FPM_EXEC,
    _benchmark_result,
    _finalized_artifacts,
    _run,
    _setsid_run_script,
    _stage,
    _tree_killing_engine_prelude,
    _write_executable,
)
from .test_fpm_sglbench_artifact import _contract as _validate_on_disk
from .test_fpm_sglbench_artifact import _points, _rank_artifacts

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# The pod holds the runtime files flat in one directory and imports them by their plain names. The directory
# goes to the END of the path so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import sglbench_launcher as launcher

pytestmark = pytest.mark.unit

# The two lifecycle names. fpm_env.sh of a declared launch exports them and the gate reads them there. The gate
# is a shell script and imports nothing, so the tests write the names of the contract module. A name that
# changed on one side only would leave every declared cell with the steps of a Dynamo cell, which waits for an
# etcd that an SGLang image does not have; the first of these tests fails on it.
EXITS = FPM_EXITS_WHEN_DONE_ENV
DISCOVERY = FPM_DISCOVERY_ENV
# The shell array of collector-runtime-env.sh that names the preflight of a declared cell.
PREFLIGHT = "fpm_preflight_command"
# A name that is no input of the gate. A cell that holds it, in its environment or in a line of
# collector-runtime-env.sh, gets the steps its lifecycle values name, whatever the value.
UNREAD_SWITCH = "AISIMULATE_SGLBENCH_GATE"

# An SGLang self-benchmark cell: one launcher process that ends by itself, and no Dynamo runtime and so no
# discovery service.
SGLANG_LIFECYCLE = ("1", "none")

# Every command the gate runs: bash for run.sh, python3 for the preflight and the checker, awk for the two
# engine streams, mktemp and mkfifo for the folder of the two pipes the awks read and rm
# to remove it, sleep for the polls and the wait for the awks, dirname and mkdir for the result folders, and
# rm and tail around etcd, which a cell without a discovery service never starts.
GATE_COMMANDS = ("bash", "python3", "awk", "mktemp", "mkfifo", "sleep", "dirname", "mkdir", "rm", "tail")

ENGINE_EXITED = "Engine exited before writing all FPM benchmark outputs (rank, merged, and advertised worker probe)"
TIMED_OUT_WAITING = "Timed out waiting for all FPM benchmark outputs (rank, merged, and advertised worker probe)"
# The line of a cell that allows one second for its merged file.
FINALIZATION_STARTED = "Local FPM rank outputs complete; allowing 1s for artifact finalization"
TIMED_OUT_FINALIZING = (
    "Timed out finalizing FPM benchmark artifacts after valid local rank outputs; raw timings retained"
)
BAD_EXITS_WHEN_DONE = f"{EXITS} in fpm_env.sh must be 0 or 1"
BAD_DISCOVERY = f"{DISCOVERY} in fpm_env.sh must be {' or '.join(FPM_DISCOVERY_MODES)}"
PREFLIGHT_WITHOUT_A_PROGRAM = (
    f"{PREFLIGHT} in collector-runtime-env.sh must be an array with the preflight program as its first word"
)
LIVENESS_TEST = '  if ! kill -0 "$engine_pid" 2>/dev/null; then\n'
ETCD_STARTED = "  etcd_pid=$!\n"

# An etcd stand-in that says one line and ends before it listens (the form of test_fpm_exec.py), and what a
# gate that waits for etcd prints of it: its own line and the tail of the log, which is the stand-in's line.
ETCD_THAT_ENDS_AT_ONCE = "#!/bin/bash\necho 'etcd: FAKE: bind: address already in use' >&2\nexit 3\n"
ETCD_ENDED = "etcd exited with status 3 before becoming ready\netcd: FAKE: bind: address already in use\n"


def _leave_a_mark(mark: Path) -> str:
    """Python source of a stand-in for a preflight: it leaves ``mark`` and ends with 0."""
    return f"open({str(mark)!r}, 'w').close()\n"


def _program_that_leaves_a_mark(tmp_path: Path, name: str) -> tuple[Path, Path]:
    """A program ``name`` on the pod's PATH that leaves a mark. Returns its path and the mark."""
    program, mark = tmp_path / "bin" / name, tmp_path / f"{name}-ran"
    _write_executable(program, f"#!/bin/sh\n: > {shlex.quote(str(mark))}\n")
    return program, mark


def _write_python3(tmp_path: Path, staged: SimpleNamespace, *, options: str = "", first: str = "") -> None:
    """Write the pod's ``python3``: the interpreter of the tests behind a script that writes down its arguments.

    One call is one line of ``staged.python3_calls``, its arguments joined by the unit separator. ``options``
    go to the interpreter before the arguments. ``first`` is shell text that runs after the line is written
    and before the interpreter starts. The interpreter is named by its path: a pyenv shim needs utilities
    outside the restricted pod PATH.
    """
    log = shlex.quote(str(staged.python3_calls))
    _write_executable(
        tmp_path / "bin" / "python3",
        f"#!/bin/sh\n(IFS=$(printf '\\037'); printf '%s\\n' \"$*\" >> {log})\n{first}"
        f'exec {shlex.quote(sys.executable)} {options}"$@"\n',
    )


def _python3_calls(staged: SimpleNamespace) -> list[list[str]]:
    if not staged.python3_calls.exists():
        return []
    return [line.split("\x1f") for line in staged.python3_calls.read_text().split("\n")[:-1]]


# The mode words of fpm_env.sh. Of the programs that the gate hands to Python on its standard input, the result
# check alone gets one of them as its second argument.
MODES = ("prefill", "decode", "agg")


def _checker_calls(staged: SimpleNamespace) -> list[list[str]]:
    """The calls of the result check: the contract module staged beside the gate, or the program the gate
    carries in itself, which Python reads from its standard input."""
    contract_path = str(staged.workdir / "selfbench_contract.py")
    return [
        call
        for call in _python3_calls(staged)
        if call[0] == contract_path or (call[0] == "-" and len(call) > 2 and call[2] in MODES)
    ]


def _answer_every_check(tmp_path: Path, staged: SimpleNamespace, status: int) -> None:
    """Make the pod's python3 answer every result check with ``status`` and run no checker.

    It waits for the engine's report first. The FAKE engine of these tests has then taken SIGTERM as its
    end, so a check that ends the cell at once finds an engine that stops the same way every time.
    """
    report = shlex.quote(str(staged.engine_report))
    _write_python3(
        tmp_path,
        staged,
        first=f'checker=0\nif [ "$1" = {shlex.quote(staged.contract_path)} ]; then checker=1; fi\n'
        f'if [ "$1" = "-" ]; then case "${{3:-}}" in {"|".join(MODES)}) checker=1 ;; esac; fi\n'
        'if [ "$checker" = 1 ]; then\n'
        f"  while [ ! -e {report} ]; do sleep 0.05 2>/dev/null || sleep 1; done\n"
        '  if [ "$1" = "-" ]; then /bin/cat > /dev/null; fi\n'
        f"  exit {status}\nfi\n",
    )


def _stage_pod(tmp_path: Path, *, etcd_stub: bool = False, **stage_options) -> SimpleNamespace:
    """One staged pod of a cell without a launch description, with the restricted ``PATH``.

    Its ``preflight.py`` is a stand-in that leaves a mark. None of the names the tests set comes from the
    shell that runs them.
    """
    staged = _stage(tmp_path, run_script="", **stage_options)
    bin_dir = tmp_path / "bin"
    if etcd_stub:
        # The staged gate waits, right after it has started etcd, until the stub has left its trace or has
        # ended, for 10 s at most: a test that finds no trace has shown that the gate started no etcd, and not
        # that the gate ended before the stub could write.
        trace = shlex.quote(str(staged.etcd_trace))
        wait = (
            "  trace_deadline=$((SECONDS + 10))\n"
            f'  while [[ ! -e {trace} ]] && kill -0 "$etcd_pid" 2>/dev/null && (( SECONDS < trace_deadline )); do\n'
            "    sleep 0.05\n  done\n"
        )
        script = staged.script.read_text()
        assert script.count(ETCD_STARTED) == 1
        staged.script.write_text(script.replace(ETCD_STARTED, ETCD_STARTED + wait))
    else:
        (bin_dir / "etcd").unlink()
    for command in GATE_COMMANDS:
        if command == "python3":
            continue
        found = shutil.which(command)
        assert found, f"the gate needs {command}"
        _write_executable(bin_dir / command, f'#!/bin/sh\nexec {shlex.quote(found)} "$@"\n')
    staged.python3_calls = tmp_path / "python3-calls"
    _write_python3(tmp_path, staged)
    staged.env["PATH"] = str(bin_dir)
    assert (shutil.which("etcd", path=staged.env["PATH"]) is not None) == etcd_stub
    for name in (EXITS, DISCOVERY, PREFLIGHT, UNREAD_SWITCH, "ETCD_ENDPOINTS"):
        staged.env.pop(name, None)

    staged.declared_preflight_ran = tmp_path / "declared-preflight-ran"
    staged.dynamo_preflight_ran = tmp_path / "dynamo-preflight-ran"
    staged.engine_report = tmp_path / "engine-report.json"
    (staged.workdir / "preflight.py").write_text(_leave_a_mark(staged.dynamo_preflight_ran))
    return staged


def _declare_lifecycle(staged: SimpleNamespace, exits_when_done: str, discovery: str) -> None:
    """Append the two lifecycle exports to ``fpm_env.sh``, after the exports of every cell, in the form the
    Generator writes for a declared launch (fpm_builder.py). ``shlex.quote`` leaves the words of the two
    closed lists as they are."""
    with (staged.workdir / "fpm_env.sh").open("a") as handle:
        handle.write(f"export {EXITS}={shlex.quote(exits_when_done)}\nexport {DISCOVERY}={shlex.quote(discovery)}\n")


def _preflight_line(words: list[str]) -> str:
    """The line of ``collector-runtime-env.sh`` that names the preflight: an array that is not exported, each
    word quoted for the shell."""
    return f"{PREFLIGHT}=({' '.join(shlex.quote(word) for word in words)})\n"


def _append_to_runtime_env(staged: SimpleNamespace, text: str) -> None:
    with (staged.workdir / "collector-runtime-env.sh").open("a") as handle:
        handle.write(text)


def _stage_sglang_cell(
    tmp_path: Path,
    *,
    lifecycle: tuple[str, str] = SGLANG_LIFECYCLE,
    preflight_line: str | None = None,
    etcd_stub: bool = False,
    env_overrides: dict[str, object] | None = None,
    **stage_options,
) -> SimpleNamespace:
    """One staged pod of an SGLang self-benchmark cell, declared by its two files.

    The work folder holds what the collector stages for such a cell (runner.py): the modules of the request
    and the result and the launcher's files, flat, and no ``preflight.py``. ``sglbench_preflight.py`` is a
    stand-in that leaves a mark. ``lifecycle`` replaces the two values of ``fpm_env.sh``, and
    ``preflight_line`` the line of ``collector-runtime-env.sh`` that names the stand-in.
    """
    overrides = {"FPM_RESULT_SCHEMA_VERSION": contract.RESULT_SCHEMA_VERSION, **(env_overrides or {})}
    staged = _stage_pod(tmp_path, etcd_stub=etcd_stub, env_overrides=overrides, **stage_options)
    (staged.workdir / "preflight.py").unlink()
    for pattern in _STAGED_PATTERNS:
        for path in sorted(RUNTIME.glob(pattern)):
            shutil.copyfile(path, staged.workdir / path.name)
    staged.contract_path = str(staged.workdir / "selfbench_contract.py")
    staged.preflight_path = staged.workdir / "sglbench_preflight.py"
    assert Path(staged.contract_path).is_file() and staged.preflight_path.is_file()
    staged.preflight_path.write_text(_leave_a_mark(staged.declared_preflight_ran))
    _declare_lifecycle(staged, *lifecycle)
    if preflight_line is None:
        preflight_line = _preflight_line(["python3", str(staged.preflight_path)])
    _append_to_runtime_env(staged, preflight_line)
    return staged


def _names(*, exits=None, discovery=None, preflight=None, unread=None) -> dict:
    """What an engine sees of the four names the tests set, None for a name that is not in its environment."""
    return {EXITS: exits, DISCOVERY: discovery, PREFLIGHT: preflight, UNREAD_SWITCH: unread}


def _write_files_source(files: dict) -> str:
    """Python source that writes ``files`` in their order, each by a rename. A text is written as it is, so
    that a file keeps the bytes its digest was taken from."""
    return f"""\
for path, payload in json.loads({json.dumps(files)!r}).items():
    partial = path + ".tmp"
    text = payload if isinstance(payload, str) else json.dumps(payload)
    pathlib.Path(partial).write_bytes(text.encode("utf-8"))
    os.replace(partial, path)
"""


def _fake_launcher(
    tmp_path: Path,
    staged: SimpleNamespace,
    *,
    files: dict,
    exit_code: int,
    final_wait: float = launcher.FINAL_WAIT_SECONDS,
    wait_for: Path | None = None,
    kill_itself: bool = False,
    ends_on_sigterm: bool = False,
) -> None:
    """Stage the FAKE launcher as ``run.sh``.

    It reports what it was started with, waits for ``wait_for`` when one is given, writes ``files`` in their
    order by rename and then, like ``sglbench_launcher.py``, ignores SIGTERM, stays alive for ``final_wait``
    seconds and ends with ``exit_code``. With ``kill_itself`` it dies of SIGKILL before it writes anything,
    as the launcher does when SGLang kills it. With ``ends_on_sigterm`` it takes SIGTERM as its end before it
    reports, idles after its files and ends with 0 on the signal, which is what a Dynamo worker does.
    """
    body = f"""\
import json
import os
import pathlib
import signal
import sys
import time

if {ends_on_sigterm!r}:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
report = {str(staged.engine_report)!r}
pathlib.Path(report + ".tmp").write_text(json.dumps({{
    "etcd_endpoints": os.environ.get("ETCD_ENDPOINTS"),
    "pythonpath": os.environ.get("PYTHONPATH"),
    "preflight_ran_before": {{
        "declared": os.path.exists({str(staged.declared_preflight_ran)!r}),
        "dynamo": os.path.exists({str(staged.dynamo_preflight_ran)!r}),
    }},
    "names": {{name: os.environ.get(name) for name in {list(_names())!r}}},
}}))
os.replace(report + ".tmp", report)
wait_for = {str(wait_for) if wait_for else None!r}
deadline = time.monotonic() + 30
while wait_for and not os.path.exists(wait_for):
    if time.monotonic() > deadline:
        sys.exit("the FAKE launcher waited for the gate in vain")
    time.sleep(0.02)
if {kill_itself!r}:
    os.kill(os.getpid(), signal.SIGKILL)
if not {ends_on_sigterm!r}:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
{_write_files_source(files)}
if {ends_on_sigterm!r}:
    while True:
        time.sleep(0.1)
time.sleep({final_wait})
sys.exit({exit_code})
"""
    (staged.workdir / "run.sh").write_text(_setsid_run_script(tmp_path, body))


def _results(staged: SimpleNamespace) -> list[str]:
    return sorted(path.name for path in staged.results.glob("benchmark*"))


def _sglang_files(staged: SimpleNamespace, *, dp: int = 1, **keywords) -> dict[str, str]:
    """The result files of an SGLang cell as the launcher's artifact module builds and serializes them, from
    FAKE times: one rank file per rank and, for a run that did not fail, the merged file.

    ``write_artifacts`` writes them where the output path of the cell points. They are read back as text and
    taken away again, because the gate refuses a cell whose result files are already there. The order is the
    one the module writes in: the highest rank first, rank 0 next and the merged file last. ``keywords`` go
    to the helper that builds the rank results.
    """
    output_path = str(staged.benchmark_output)
    payloads = _rank_artifacts("prefill", _points("prefill"), dp=dp, output_path=output_path, **keywords)
    written = artifact.write_artifacts(output_path, payloads)
    paths = list(reversed(written["rank_files"]))
    if written["merged_output_path"] is not None:
        paths.append(written["merged_output_path"])
    files = {}
    for path in paths:
        files[path] = Path(path).read_text(encoding="utf-8")
        Path(path).unlink()
    assert _results(staged) == []
    return files


def _contract_check(staged: SimpleNamespace, rank_paths: list[str] | None = None) -> list[str]:
    """The call of the contract module's result check for a cell of version 4 on its one node: the program
    and its command, then the gate's four arguments, which are the first local rank, the mode, the version
    and the rank paths as the gate derives them from the output path."""
    paths = [str(staged.benchmark_output)] if rank_paths is None else rank_paths
    return [staged.contract_path, "check-results", "0", "prefill", str(contract.RESULT_SCHEMA_VERSION), *paths]


def _dynamo_files(staged: SimpleNamespace) -> dict:
    """Complete result files of a Dynamo cell, typed in (test_fpm_exec.py)."""
    return _finalized_artifacts({str(staged.benchmark_output): _benchmark_result()})


def _engine_report(staged: SimpleNamespace) -> dict:
    return json.loads(staged.engine_report.read_text())


def _hold_the_liveness_test(staged: SimpleNamespace, first_check_done: Path) -> None:
    """Make the gate wait, between its file check and its liveness test, until the engine is gone.

    The mark tells the FAKE launcher that the first check is over. The launcher then writes its files and
    ends, so the liveness test finds complete files on disk and no process: the window that the launcher's
    own wait keeps shut in a real cell.
    """
    script = staged.script.read_text()
    assert script.count(LIVENESS_TEST) == 1
    hold = (
        f'  : > {shlex.quote(str(first_check_done))}\n  while kill -0 "$engine_pid" 2>/dev/null; do sleep 0.1; done\n'
    )
    staged.script.write_text(script.replace(LIVENESS_TEST, hold + LIVENESS_TEST))


def _ends_after_the_first_check(tmp_path: Path, staged: SimpleNamespace, files: dict, exit_code: int = 0) -> Path:
    """Stage a FAKE launcher that writes ``files`` once the gate's first check is over and then ends at once.
    Returns the mark of that check."""
    first_check_done = tmp_path / "first-check-done"
    _hold_the_liveness_test(staged, first_check_done)
    _fake_launcher(tmp_path, staged, files=files, exit_code=exit_code, final_wait=0, wait_for=first_check_done)
    return first_check_done


def _assert_complete_on_disk(first_check_done: Path, files: dict) -> None:
    """The gate's first check is over, and every file of ``files`` is on disk as the FAKE launcher wrote it
    after that check: a text byte for byte, any other payload as its JSON."""
    assert first_check_done.exists()
    for path, payload in files.items():
        text = Path(path).read_text(encoding="utf-8")
        assert (text if isinstance(payload, str) else json.loads(text)) == payload


# ---------------------------------------------------------------------------------------------------------------
# An SGLang cell
# ---------------------------------------------------------------------------------------------------------------


def test_complete_files_give_0_with_no_etcd_no_endpoint_and_the_sglang_preflight(tmp_path):
    staged = _stage_sglang_cell(tmp_path)
    _fake_launcher(tmp_path, staged, files=_sglang_files(staged), exit_code=launcher.EXIT_COMPLETE)
    done = _run(staged)

    assert (done.returncode, done.stdout) == (0, ""), done.stderr
    assert not (staged.results / "etcd.log").exists()
    assert "etcd exited" not in done.stderr and "etcd readiness timeout" not in done.stderr
    assert _engine_report(staged) == {
        "etcd_endpoints": None,
        # The launcher is started by path and needs no import path from the gate.
        "pythonpath": staged.env.get("PYTHONPATH"),
        "preflight_ran_before": {"declared": True, "dynamo": False},
        # The two exports of fpm_env.sh reach the engine; the array of the preflight is no export.
        "names": _names(exits="1", discovery="none"),
    }
    # The files were checked by the contract module staged beside the gate, with the gate's four arguments.
    calls = _checker_calls(staged)
    assert calls and all(call == _contract_check(staged) for call in calls)
    assert _results(staged) == ["benchmark.json", "benchmark_merged.json"]
    # The launcher ended by itself inside the grace period; nothing had to be killed.
    assert "sending SIGKILL" not in done.stderr


@pytest.mark.parametrize(
    ("exit_code", "kill_itself", "expected"),
    [(launcher.EXIT_REJECTED, False, 64), (0, True, 137)],
    ids=["rejected-without-an-artifact", "killed"],
)
def test_no_file_gives_the_status_the_launcher_ended_with(tmp_path, exit_code, kill_itself, expected):
    staged = _stage_sglang_cell(tmp_path)
    _fake_launcher(tmp_path, staged, files={}, exit_code=exit_code, final_wait=0, kill_itself=kill_itself)
    done = _run(staged)

    assert done.returncode == expected
    assert ENGINE_EXITED in done.stderr
    assert _results(staged) == []


def test_what_the_launcher_prints_after_the_engine_shutdown_is_in_the_exec_stream_and_in_the_log(tmp_path):
    """SGLang's engine shutdown sends SIGKILL to every descendant of the launcher's process, and the launcher
    writes its files and prints its outcome after that. A cell that passes must keep the outcome line. A
    filter in the launcher's tree is dead by then, so the line has no reader and the print itself fails."""

    staged = _stage_sglang_cell(tmp_path)
    before = "[sglbench] SGLang 0.5.23: the start-up checks passed; building the engine"
    after = f"[sglbench] complete: wrote {staged.benchmark_output}"
    body = (
        _tree_killing_engine_prelude()
        + f"""import json
import pathlib
import sys
import time

print({before!r}, file=sys.stderr, flush=True)
_kill_descendants()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
{_write_files_source(_sglang_files(staged))}
print({after!r}, file=sys.stderr, flush=True)
time.sleep(1)
sys.exit({launcher.EXIT_COMPLETE})
"""
    )
    (staged.workdir / "run.sh").write_text(_setsid_run_script(tmp_path, body))

    done = _run(staged)

    assert done.returncode == 0, done.stderr
    assert before in done.stderr and after in done.stderr
    assert (staged.results / "engine.stderr.log").read_text().splitlines() == [before, after]
    assert list(staged.gate_tmp.iterdir()) == []


def test_the_second_check_gives_1_for_a_file_that_is_not_complete_as_the_first_does(tmp_path):
    staged = _stage_sglang_cell(tmp_path)
    failure = {
        "point": _points("prefill")[2],
        "reason": "measured_batch_size_mismatch",
        "detail": "FAKE: the batch held 3 requests",
        "engine_message": None,
    }
    files = _sglang_files(staged, completed=2, failure=failure)
    # A run that failed writes its rank file and no merged file.
    assert list(files) == [str(staged.benchmark_output)]
    _ends_after_the_first_check(tmp_path, staged, files, exit_code=launcher.EXIT_FAILED)
    done = _run(staged)

    # No check saw the file while the launcher lived. The result is still the one of a check that did: 1 and
    # the checker's line, not the launcher's code, so the status of a cell does not depend on the timing.
    assert done.returncode == 1
    assert f"Invalid FPM benchmark result {staged.benchmark_output}: " in done.stderr
    assert "status='failed' valid=False" in done.stderr and "measured_batch_size_mismatch" in done.stderr
    assert ENGINE_EXITED not in done.stderr
    # The checker's words are the last ones: the gate adds no line of a checker that broke.
    assert "FPM result checker failed" not in done.stderr


def test_the_second_check_reports_a_checker_that_broke_and_not_missing_outputs(tmp_path):
    staged = _stage_sglang_cell(tmp_path)
    # The pod's python3 runs the result check the first time and ends with 1 the second time.
    calls = shlex.quote(str(tmp_path / "checker-calls"))
    _write_python3(
        tmp_path,
        staged,
        first=f'if [ "$1" = {shlex.quote(staged.contract_path)} ]; then\n  n=0\n'
        f"  if [ -f {calls} ]; then read n < {calls}; fi\n"
        f'  n=$((n + 1))\n  echo "$n" > {calls}\n  if [ "$n" -ge 2 ]; then exit 1; fi\nfi\n',
    )
    _ends_after_the_first_check(tmp_path, staged, _sglang_files(staged))
    done = _run(staged)

    # The files are complete, and the check that would have said so broke: that is what the gate reports.
    assert (tmp_path / "checker-calls").read_text() == "2\n"
    assert done.returncode == 1
    assert done.stderr.endswith("FPM result checker failed with unexpected status 1\n")
    assert ENGINE_EXITED not in done.stderr


@pytest.mark.parametrize(("exit_code", "expected"), [(launcher.EXIT_COMPLETE, 1)], ids=["launcher-0"])
def test_the_second_check_does_not_accept_a_rank_file_without_its_merged_file(tmp_path, exit_code, expected):
    staged = _stage_sglang_cell(tmp_path)
    # A complete rank file alone is "merged file pending" for the checker, and nothing can write that file
    # once the launcher has ended.
    files = _sglang_files(staged)
    del files[str(staged.benchmark_output.with_name("benchmark_merged.json"))]
    _ends_after_the_first_check(tmp_path, staged, files, exit_code=exit_code)
    done = _run(staged)

    assert done.returncode == expected
    assert done.stderr.endswith(ENGINE_EXITED + "\n")
    assert json.loads(staged.benchmark_output.read_text())["status"] == "complete"
    assert _results(staged) == ["benchmark.json"]


def test_the_shipped_preflight_under_the_gate_ends_a_cell_whose_image_has_no_sglang(tmp_path):
    staged = _stage_sglang_cell(tmp_path)
    # The pod's python3 is the interpreter of the tests without the packages of this machine and without its
    # PYTHONPATH, so that no SGLang can be found whatever is installed or checked out here.
    _write_python3(tmp_path, staged, options="-E -S ")
    # The shipped preflight in the place of the stand-in, beside the modules the collector stages with it.
    text = (RUNTIME / "sglbench_preflight.py").read_text(encoding="utf-8")
    assert text.count('"/results/') == 1
    staged.preflight_path.write_text(text.replace('"/results/', f'"{staged.results}/'), encoding="utf-8")
    _fake_launcher(tmp_path, staged, files={}, exit_code=0)
    done = _run(staged)

    assert done.returncode == 1
    audit = json.loads((staged.results / "runtime-preflight.json").read_text())
    assert audit["status"] == "failed" and audit["sglang_version"] is None
    assert done.stderr.splitlines() == [f"[sglbench] preflight FAILED: {failure}" for failure in audit["failures"]]
    # Started by path, it found every module staged beside it without PYTHONPATH, the contract module among
    # them: no failure names one of them, and all failures are about SGLang.
    staged_modules = audit["launcher_modules"]
    assert {"selfbench_contract", "sglbench_launcher"} <= set(staged_modules)
    assert not [failure for failure in audit["failures"] if any(name in failure for name in staged_modules)]
    assert not staged.engine_report.exists()


# ---------------------------------------------------------------------------------------------------------------
# The two lifecycle values
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("discovery", FPM_DISCOVERY_MODES)
@pytest.mark.parametrize("exits_when_done", ["0", "1"])
def test_each_pair_of_lifecycle_values_is_accepted_and_each_value_decides_its_own_steps(
    tmp_path, exits_when_done, discovery
):
    staged = _stage_sglang_cell(tmp_path, lifecycle=(exits_when_done, discovery), etcd_stub=True)
    files = _sglang_files(staged)
    first_check_done = _ends_after_the_first_check(tmp_path, staged, files)
    done = _run(staged)

    # Whatever the pair, the files on disk are complete and were written after the first check.
    assert first_check_done.exists()
    for path, text in files.items():
        assert Path(path).read_text(encoding="utf-8") == text
    report = _engine_report(staged)
    assert report["preflight_ran_before"] == {"declared": True, "dynamo": False}
    assert report["names"] == _names(exits=exits_when_done, discovery=discovery)
    # Discovery: etcd is started, awaited and named to the engine, or none of the three.
    if discovery == "etcd":
        assert staged.etcd_trace.exists() and (staged.results / "etcd.log").exists()
        assert report["etcd_endpoints"] == f"http://127.0.0.1:{staged.etcd_port}"
    else:
        assert not staged.etcd_trace.exists() and not (staged.results / "etcd.log").exists()
        assert report["etcd_endpoints"] is None
    # Exits-when-done: the files are read once more after the engine has ended, or that end is a failure.
    if exits_when_done == "1":
        assert done.returncode == 0, done.stderr
        assert ENGINE_EXITED not in done.stderr
        assert _checker_calls(staged) == [_contract_check(staged)] * 2
    else:
        assert done.returncode == 1
        assert ENGINE_EXITED in done.stderr
        assert _checker_calls(staged) == [_contract_check(staged)]
    if (exits_when_done, discovery) == SGLANG_LIFECYCLE:
        assert done.stderr == ""


@pytest.mark.parametrize("cell", ["declared-to-exit-when-done", "no-launch-description-inherited-discovery-none"])
def test_a_cell_with_discovery_etcd_waits_for_etcd_whatever_else_it_holds(tmp_path, cell):
    """The wait for etcd follows the discovery value of fpm_env.sh and nothing else: not the other lifecycle
    value, and not a value of the discovery name that the gate's process inherited. The etcd stand-in ends
    before it listens, so a gate that waits for etcd ends the cell there and a gate that does not starts the
    engine."""
    if cell == "declared-to-exit-when-done":
        staged = _stage_sglang_cell(tmp_path, lifecycle=("1", "etcd"), etcd_stub=True)
        files: dict = _sglang_files(staged)
        inherited = None
    else:
        staged = _stage_pod(tmp_path, etcd_stub=True)
        files = _dynamo_files(staged)
        inherited = {DISCOVERY: "none"}
    # The helpers put the stub that listens on the pod's PATH; the stand-in takes its place there.
    _write_executable(tmp_path / "bin" / "etcd", ETCD_THAT_ENDS_AT_ONCE)
    _fake_launcher(tmp_path, staged, files=files, exit_code=0, final_wait=0)
    done = _run(staged, extra_env=inherited)

    assert (done.returncode, done.stdout, done.stderr) == (1, "", ETCD_ENDED)
    assert not staged.engine_report.exists()


@pytest.mark.parametrize(
    ("lifecycle", "message"),
    [
        (("2", "none"), BAD_EXITS_WHEN_DONE),
        (("yes", "etcd"), BAD_EXITS_WHEN_DONE),
        (("", "none"), BAD_EXITS_WHEN_DONE),
        (("10", "none"), BAD_EXITS_WHEN_DONE),
        (("1", "consul"), BAD_DISCOVERY),
        (("0", "ETCD"), BAD_DISCOVERY),
        (("1", ""), BAD_DISCOVERY),
        (("1", "etcd2"), BAD_DISCOVERY),
        (("1", "none2"), BAD_DISCOVERY),
    ],
    ids=[
        "exits-2",
        "exits-yes",
        "exits-empty",
        "exits-10",
        "discovery-consul",
        "discovery-upper-case",
        "discovery-empty",
        "discovery-etcd2",
        "discovery-none2",
    ],
)
def test_a_word_outside_a_closed_list_gives_2_before_anything_starts(tmp_path, lifecycle, message):
    staged = _stage_sglang_cell(tmp_path, lifecycle=lifecycle, etcd_stub=True)
    _fake_launcher(tmp_path, staged, files=_sglang_files(staged), exit_code=0, final_wait=0)
    done = _run(staged)

    assert (done.returncode, done.stdout, done.stderr) == (2, "", message + "\n")
    assert not staged.etcd_trace.exists()
    assert not staged.declared_preflight_ran.exists()
    assert not staged.engine_report.exists()
    assert _python3_calls(staged) == []


@pytest.mark.parametrize("node_rank", [0, 1], ids=["leader", "follower"])
def test_a_declared_cell_is_not_held_to_one_node_by_the_gate(tmp_path, node_rank):
    """Which layouts a launch without a discovery service may have is a rule of the launch description
    (``aisim.fpm_contract.FpmLaunchSpec``), applied when the cell is rendered. The gate takes the node count
    as fpm_env.sh gives it: both nodes run the preflight and the engine, and neither starts or awaits etcd."""
    staged = _stage_sglang_cell(
        tmp_path, etcd_stub=True, env_overrides={"FPM_NODE_COUNT": 2, "FPM_NODE_RANK": node_rank}
    )
    # The leader waits for its result files. A headless follower writes none and ends when its engine does.
    files = _sglang_files(staged) if node_rank == 0 else {}
    _fake_launcher(tmp_path, staged, files=files, exit_code=0, final_wait=0)
    done = _run(staged)

    assert done.returncode == 0, done.stderr
    report = _engine_report(staged)
    assert report["preflight_ran_before"] == {"declared": True, "dynamo": False}
    assert report["etcd_endpoints"] is None
    assert not staged.etcd_trace.exists()
    # A follower's wait for the leader's etcd is a Python program read from standard input.
    assert not [call for call in _python3_calls(staged) if call[0] == "-"]


# ---------------------------------------------------------------------------------------------------------------
# The preflight command
# ---------------------------------------------------------------------------------------------------------------

# Words that a shell would change if the gate did not keep each one whole: a blank, the two quotes, a variable,
# a pattern, an empty word, a backslash, the characters that end a command, and a tab.
AWKWARD_WORDS = ["two words", "it's", 'say "hi"', "$HOME", "*", "", "back\\slash", "a;b|c&d", "tab\there"]


def test_the_declared_preflight_is_run_word_for_word_and_its_failure_ends_the_cell_with_its_status(tmp_path):
    seen = tmp_path / "preflight-argv.json"
    staged = _stage_sglang_cell(tmp_path, preflight_line="", etcd_stub=True)
    # The program stands under a name with a blank and a quote.
    program = staged.workdir / "pre flight's.py"
    program.write_text(f"import json, sys\nopen({str(seen)!r}, 'w').write(json.dumps(sys.argv))\nsys.exit(7)\n")
    words = ["python3", str(program), *AWKWARD_WORDS]
    _append_to_runtime_env(staged, _preflight_line(words))
    _fake_launcher(tmp_path, staged, files=_sglang_files(staged), exit_code=0, final_wait=0)
    done = _run(staged)

    assert json.loads(seen.read_text()) == words[1:]
    assert (done.returncode, done.stdout, done.stderr) == (7, "", "")
    assert not staged.declared_preflight_ran.exists() and not staged.engine_report.exists()


# The three names a Slurm step starts the gate with (slurm.py). With them the gate's first python3 is its check
# of the CPUs of the step, and the stand-in for the observer of that check says that the one CPU asked for is
# there, so the check passes.
SLURM_STEP = {"FPM_SLURM_CPUS_PER_TASK": "1", "FPM_SLURM_CPU_BIND": "cores", "FPM_LOCAL_GPU_COUNT": "1"}
CPU_OBSERVER = 'def observe_cpu(kind, **_):\n    return {"status": "observed", "main_thread_allowed_cpus": [0]}\n'

# What collector-runtime-env.sh can set under the array's name that is no array with a program as its first
# word, as (cell, line). "{program}" stands for the path of a program that leaves a mark, so that a gate that
# ran a text as its one word, or the words after an empty first one, would run it.
REFUSED_PREFLIGHT_LINES = {
    "text": ("sglang", f"{PREFLIGHT}={{program}}\n"),
    "exported-text": ("sglang", f"export {PREFLIGHT}={{program}}\n"),
    "name-declared-without-a-value": ("sglang", f"declare {PREFLIGHT}\n"),
    "array-without-a-word": ("sglang", f"{PREFLIGHT}=()\n"),
    "empty-first-word": ("sglang", f'{PREFLIGHT}=("")\n'),
    "empty-first-word-then-a-program": ("sglang", f'{PREFLIGHT}=("" {{program}})\n'),
    # The file of a cell without a launch description is held to the same rule.
    "exported-text-without-a-launch-description": ("dynamo", f"export {PREFLIGHT}={{program}}\n"),
}


@pytest.mark.parametrize(("cell", "line"), REFUSED_PREFLIGHT_LINES.values(), ids=REFUSED_PREFLIGHT_LINES.keys())
def test_a_preflight_name_that_is_no_array_with_a_program_gives_2_before_anything_starts(tmp_path, cell, line):
    # A discovery service in the lifecycle and an etcd on the PATH: the refusal comes before etcd is started.
    if cell == "sglang":
        staged = _stage_sglang_cell(tmp_path, lifecycle=("1", "etcd"), preflight_line="", etcd_stub=True)
        files: dict = _sglang_files(staged)
    else:
        staged = _stage_pod(tmp_path, etcd_stub=True)
        files = _dynamo_files(staged)
    # The cell is started the way a Slurm step starts it: the refusal comes before the check of the step's
    # CPUs as well, which is the gate's first python3.
    (staged.workdir / "fpm_memory_observer.py").write_text(CPU_OBSERVER)
    program, mark = _program_that_leaves_a_mark(tmp_path, "named-under-the-array")
    _append_to_runtime_env(staged, line.format(program=shlex.quote(str(program))))
    _fake_launcher(tmp_path, staged, files=files, exit_code=0, final_wait=0)
    done = _run(staged, extra_env=SLURM_STEP)

    assert (done.returncode, done.stdout, done.stderr) == (2, "", PREFLIGHT_WITHOUT_A_PROGRAM + "\n")
    assert not staged.etcd_trace.exists()
    assert not mark.exists()
    assert not staged.dynamo_preflight_ran.exists() and not staged.engine_report.exists()
    assert _python3_calls(staged) == []


def test_a_declared_cell_without_the_array_runs_the_preflight_of_a_dynamo_cell(tmp_path):
    """The array alone decides which preflight runs; the two lifecycle values have no say in it."""
    staged = _stage_sglang_cell(tmp_path, preflight_line="")
    (staged.workdir / "preflight.py").write_text(_leave_a_mark(staged.dynamo_preflight_ran))
    _fake_launcher(tmp_path, staged, files=_sglang_files(staged), exit_code=0, final_wait=0)
    done = _run(staged)

    assert done.returncode == 0, done.stderr
    report = _engine_report(staged)
    assert report["preflight_ran_before"] == {"declared": False, "dynamo": True}
    assert report["etcd_endpoints"] is None


def test_a_cell_without_lifecycle_values_runs_a_preflight_its_array_names_and_after_etcd(tmp_path):
    staged = _stage_pod(tmp_path, etcd_stub=True)
    # The stand-in waits for the trace of the etcd stub, so that the order of the two is not left to chance.
    program = staged.workdir / "named_preflight.py"
    program.write_text(
        "import os, sys, time\n"
        "deadline = time.monotonic() + 30\n"
        f"while not os.path.exists({str(staged.etcd_trace)!r}):\n"
        "    if time.monotonic() > deadline:\n"
        "        sys.exit('etcd was not started before the preflight')\n"
        "    time.sleep(0.02)\n" + _leave_a_mark(staged.declared_preflight_ran)
    )
    _append_to_runtime_env(staged, _preflight_line(["python3", str(program)]))
    _fake_launcher(tmp_path, staged, files=_dynamo_files(staged), exit_code=0, ends_on_sigterm=True)
    done = _run(staged)

    assert done.returncode == 0, done.stderr
    report = _engine_report(staged)
    assert report["preflight_ran_before"] == {"declared": True, "dynamo": False}
    assert report["etcd_endpoints"] == f"http://127.0.0.1:{staged.etcd_port}"


# ---------------------------------------------------------------------------------------------------------------
# The result check
# ---------------------------------------------------------------------------------------------------------------

# What the gate does with each status of the result check while the engine lives, as (exit code, stderr): 0
# ends the cell well; 10 and 11 are waited out until the time for the outputs, or the time for the merged
# file, is over; 20 ends the cell with 1 and leaves the words to the checker; any other status is a checker
# that broke.
CHECKER_ANSWERS = {
    0: (0, ""),
    10: (124, TIMED_OUT_WAITING + "\n"),
    11: (124, FINALIZATION_STARTED + "\n" + TIMED_OUT_FINALIZING + "\n"),
    20: (1, ""),
    3: (1, "FPM result checker failed with unexpected status 3\n"),
}
# The version text of fpm_env.sh and a status of the checker. Version 4 alone goes to the contract module;
# every other text, also one that names 4 beside another version or in another spelling or that begins with
# 4, goes to the program the gate carries in itself.
CHECKS = [(versions, status) for versions in ("4", "2,3") for status in CHECKER_ANSWERS]
CHECKS += [(versions, 0) for versions in ("3", "3,4", "04", "4,5", "40")]


@pytest.mark.parametrize(("versions", "status"), CHECKS, ids=[f"version-{v}-status-{s}" for v, s in CHECKS])
def test_version_4_alone_is_checked_by_the_contract_module_and_every_status_is_answered_alike(
    tmp_path, versions, status
):
    overrides: dict[str, object] = {"FPM_RESULT_SCHEMA_VERSION": versions}
    if status == 10:
        overrides["FPM_WAIT_TIMEOUT_SECONDS"] = 1
    staged = _stage_sglang_cell(tmp_path, env_overrides=overrides)
    _answer_every_check(tmp_path, staged, status)
    _fake_launcher(tmp_path, staged, files={}, exit_code=0, ends_on_sigterm=True)
    done = _run(staged, extra_env={"FPM_FINALIZATION_TIMEOUT_SECONDS": "1"} if status == 11 else None)

    assert (done.returncode, done.stderr) == CHECKER_ANSWERS[status]
    # Either program gets the same four arguments in the same places.
    program = [staged.contract_path, "check-results"] if versions == "4" else ["-"]
    calls = _checker_calls(staged)
    assert calls and all(call == [*program, "0", "prefill", versions, str(staged.benchmark_output)] for call in calls)


@pytest.mark.parametrize("versions", ["4", "2,3"])
def test_the_result_check_of_a_second_node_gets_its_first_rank_its_mode_and_its_rank_path(tmp_path, versions):
    """The node of rank 1 of a cell with two data-parallel ranks on two nodes holds the second rank alone."""
    overrides = {
        "FPM_RESULT_SCHEMA_VERSION": versions,
        "FPM_BENCHMARK_MODE": "decode",
        "FPM_NODE_COUNT": 2,
        "FPM_NODE_RANK": 1,
        "FPM_DATA_PARALLEL_SIZE": 2,
        "FPM_LOCAL_DATA_PARALLEL_SIZE": 1,
    }
    staged = _stage_sglang_cell(tmp_path, env_overrides=overrides)
    _answer_every_check(tmp_path, staged, 0)
    _fake_launcher(tmp_path, staged, files={}, exit_code=0, ends_on_sigterm=True)
    # Such a node reports to the leader's completion barrier before it stops its engine. No leader runs here,
    # so the node gives the report up after the second it is allowed.
    done = _run(staged, extra_env={"FPM_COMPLETION_BARRIER_TIMEOUT_SECONDS": "1"})

    assert (done.returncode, done.stderr) == (0, "")
    program = [staged.contract_path, "check-results"] if versions == "4" else ["-"]
    rank_path = str(staged.benchmark_output.with_name("benchmark_dp1.json"))
    assert _checker_calls(staged) == [[*program, "1", "decode", versions, rank_path]]


def test_the_stop_grace_of_the_gate_is_the_default_of_the_request():
    """The gate forwards a stop to the engine's process group and waits a fixed time before it kills the
    group. A request that leaves ``run.stop_grace_seconds`` out names the same time (selfbench_contract.py),
    and SGLang's rules refuse a request with another value (sglbench_rules.py), so no request promises a wait
    that the gate does not keep."""
    literals = re.findall(r"^engine_shutdown_grace_seconds=(\d+)$", FPM_EXEC.read_text(), flags=re.MULTILINE)

    assert literals == [str(contract.DEFAULT_STOP_GRACE_SECONDS)]


# ---------------------------------------------------------------------------------------------------------------
# Two data-parallel ranks
# ---------------------------------------------------------------------------------------------------------------

# A DEP cell of two GPUs runs on one node with two attention-DP ranks, and the gate waits for one rank file per
# local rank and for the merged file that names both.

# What fpm_env.sh of a two-GPU DEP cell exports for its ranks.
TWO_LOCAL_RANKS = {"FPM_DATA_PARALLEL_SIZE": 2, "FPM_LOCAL_DATA_PARALLEL_SIZE": 2}


def _stage_two_ranks(tmp_path: Path) -> SimpleNamespace:
    """One staged pod of an SGLang cell with two data-parallel ranks on its one node."""
    staged = _stage_sglang_cell(tmp_path, env_overrides=TWO_LOCAL_RANKS)
    # The paths the gate derives for the two ranks (``benchmark_path_for_dp_rank``).
    staged.rank_paths = [str(staged.benchmark_output), str(staged.benchmark_output.with_name("benchmark_dp1.json"))]
    staged.merged_path = str(staged.benchmark_output.with_name("benchmark_merged.json"))
    return staged


def test_two_rank_files_and_the_merged_file_that_names_both_give_0(tmp_path):
    staged = _stage_two_ranks(tmp_path)
    files = _sglang_files(staged, dp=2)
    # The module's names are the gate's, and it writes the highest rank first and the merged file last.
    assert list(files) == [staged.rank_paths[1], staged.rank_paths[0], staged.merged_path]
    # The FAKE launcher waits as long as the launcher does: ``launcher.FINAL_WAIT_SECONDS`` is its default.
    _fake_launcher(tmp_path, staged, files=files, exit_code=launcher.EXIT_COMPLETE)
    done = _run(staged)

    assert done.returncode == 0, done.stderr
    assert _results(staged) == ["benchmark.json", "benchmark_dp1.json", "benchmark_merged.json"]
    # The contract module accepted them, started with both rank paths in rank order.
    calls = _checker_calls(staged)
    assert calls and all(call == _contract_check(staged, staged.rank_paths) for call in calls)
    # The files on disk are the module's, byte for byte, the merged file names both rank files, and the three
    # pass the contract validator with SGLang's rules.
    for path, text in files.items():
        assert Path(path).read_text(encoding="utf-8") == text
    merged = json.loads(Path(staged.merged_path).read_text())
    assert [entry["name"] for entry in merged["files"]] == ["benchmark.json", "benchmark_dp1.json"]
    _validate_on_disk(staged.rank_paths, staged.merged_path)


# ---------------------------------------------------------------------------------------------------------------
# What the gate's process inherited
# ---------------------------------------------------------------------------------------------------------------

# The gate's process can hold a value of each name before it reads the two files of the cell: from the image,
# from the shell that started it or from the private environment of the worker. Such a value is no fact of the
# cell. "{program}" stands for the path of a program that leaves a mark, so that a gate that took the inherited
# text for the cell's preflight would run it.
INHERITED = {
    "exits-when-done-1": {EXITS: "1"},
    "exits-when-done-empty": {EXITS: ""},
    "discovery-none": {DISCOVERY: "none"},
    "discovery-empty": {DISCOVERY: ""},
    "preflight-program": {PREFLIGHT: "{program}"},
    "preflight-empty": {PREFLIGHT: ""},
    "words-outside-the-lists": {EXITS: "yes", DISCOVERY: "consul"},
    "all-three": {EXITS: "1", DISCOVERY: "none", PREFLIGHT: "{program}"},
    "none": {},
}


def _inherited_program(tmp_path: Path) -> tuple[Path, Path]:
    """A program on the pod's PATH that leaves a mark. Returns its path and the mark."""
    return _program_that_leaves_a_mark(tmp_path, "inherited-preflight")


@pytest.mark.parametrize("inherited", INHERITED.values(), ids=INHERITED.keys())
def test_what_a_cell_without_a_launch_description_inherited_decides_nothing_and_reaches_its_engine(tmp_path, inherited):
    staged = _stage_pod(tmp_path, etcd_stub=True)
    program, mark = _inherited_program(tmp_path)
    inherited = {name: value.format(program=program) for name, value in inherited.items()}
    files = _dynamo_files(staged)
    first_check_done = _ends_after_the_first_check(tmp_path, staged, files)
    done = _run(staged, extra_env=inherited)

    # The steps of a Dynamo cell: etcd, the cell's own preflight.py, the endpoint for the engine, the checker
    # the gate carries in itself, read once, and an engine that ended by itself is a failure although its
    # files are complete. Nothing is printed on the gate's standard output, and the line of that failure is
    # the whole of its standard error: the gate's lines that hold and give back the inherited values, and its
    # question whether collector-runtime-env.sh named a preflight, say nothing.
    _assert_complete_on_disk(first_check_done, files)
    assert (done.returncode, done.stdout, done.stderr) == (1, "", ENGINE_EXITED + "\n")
    assert staged.etcd_trace.exists()
    assert not mark.exists()
    report = _engine_report(staged)
    assert report["preflight_ran_before"] == {"declared": False, "dynamo": True}
    assert report["etcd_endpoints"] == f"http://127.0.0.1:{staged.etcd_port}"
    assert [call[0] for call in _checker_calls(staged)] == ["-"]
    # The engine inherits each name as the gate's process did: with its value, empty, or not at all.
    assert report["names"] == {name: inherited.get(name) for name in _names()}


def test_a_declared_cell_is_decided_by_its_two_files_whatever_was_inherited(tmp_path):
    staged = _stage_sglang_cell(tmp_path, etcd_stub=True)
    program, mark = _inherited_program(tmp_path)
    _ends_after_the_first_check(tmp_path, staged, _sglang_files(staged))
    done = _run(staged, extra_env={EXITS: "0", DISCOVERY: "etcd", PREFLIGHT: str(program)})

    # The steps the two files name: no etcd, the preflight of the array, and files that are complete after
    # the engine's own end are accepted.
    assert done.returncode == 0, done.stderr
    assert not staged.etcd_trace.exists()
    assert not mark.exists()
    report = _engine_report(staged)
    assert report["preflight_ran_before"] == {"declared": True, "dynamo": False}
    assert report["etcd_endpoints"] is None
    # The engine sees the two values fpm_env.sh exported. A shell array is no export, so under the array's
    # name it sees what the gate's process inherited.
    assert report["names"] == _names(exits="1", discovery="none", preflight=str(program))


@pytest.mark.parametrize("value", ["1", "2", "word"])
@pytest.mark.parametrize(
    ("cell", "place"),
    [("dynamo", "inherited"), ("dynamo", "collector-runtime-env.sh"), ("sglang", "inherited")],
    ids=["dynamo-inherited", "dynamo-runtime-env-line", "sglang-inherited"],
)
def test_a_name_the_gate_does_not_read_changes_nothing(tmp_path, cell, place, value):
    if cell == "sglang":
        staged = _stage_sglang_cell(tmp_path, etcd_stub=True)
        files: dict = _sglang_files(staged)
    else:
        staged = _stage_pod(tmp_path, etcd_stub=True)
        files = _dynamo_files(staged)
    if place == "collector-runtime-env.sh":
        _append_to_runtime_env(staged, f"export {UNREAD_SWITCH}={value}\n")
    first_check_done = _ends_after_the_first_check(tmp_path, staged, files)
    done = _run(staged, extra_env={UNREAD_SWITCH: value} if place == "inherited" else None)

    # Either cell had its files complete on disk when its engine ended, and that end counts as its own
    # lifecycle says.
    _assert_complete_on_disk(first_check_done, files)
    report = _engine_report(staged)
    assert report["names"][UNREAD_SWITCH] == value
    if cell == "sglang":
        assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
        assert not staged.etcd_trace.exists()
        assert report["preflight_ran_before"] == {"declared": True, "dynamo": False}
        assert report["etcd_endpoints"] is None
    else:
        assert (done.returncode, done.stdout, done.stderr) == (1, "", ENGINE_EXITED + "\n")
        assert staged.etcd_trace.exists()
        assert report["preflight_ran_before"] == {"declared": False, "dynamo": True}
        assert report["etcd_endpoints"] == f"http://127.0.0.1:{staged.etcd_port}"


# ---------------------------------------------------------------------------------------------------------------
# Without a launch description
# ---------------------------------------------------------------------------------------------------------------


def test_lifecycle_names_that_collector_runtime_env_exports_decide_nothing_and_reach_the_engine(tmp_path):
    """The two values are the ones fpm_env.sh exported, read before collector-runtime-env.sh is sourced. The
    collector writes neither name into that file; a cell whose file exports both is still a cell without a
    launch description."""
    staged = _stage_pod(tmp_path, etcd_stub=True)
    _append_to_runtime_env(staged, f"export {EXITS}=1\nexport {DISCOVERY}=none\n")
    files = _dynamo_files(staged)
    first_check_done = _ends_after_the_first_check(tmp_path, staged, files)
    done = _run(staged)

    # The steps of a Dynamo cell: etcd, preflight.py, the endpoint, one read of the files by the checker the
    # gate carries in itself, and a failure for an engine that ended by itself with complete files.
    _assert_complete_on_disk(first_check_done, files)
    assert (done.returncode, done.stdout, done.stderr) == (1, "", ENGINE_EXITED + "\n")
    assert staged.etcd_trace.exists()
    report = _engine_report(staged)
    assert report["preflight_ran_before"] == {"declared": False, "dynamo": True}
    assert report["etcd_endpoints"] == f"http://127.0.0.1:{staged.etcd_port}"
    assert [call[0] for call in _checker_calls(staged)] == ["-"]
    # The engine sees both values, as it sees every export of that file.
    assert report["names"] == _names(exits="1", discovery="none")


def _export_in_the_run_script(staged: SimpleNamespace, exports: dict[str, str]) -> None:
    """Put one export line per name of ``exports`` into the staged ``run.sh``, before the line that starts
    the engine."""
    path = staged.workdir / "run.sh"
    *before, launch = path.read_text().splitlines()
    assert launch.startswith("exec ")
    lines = [f"export {name}={shlex.quote(value)}" for name, value in exports.items()]
    path.write_text("\n".join([*before, *lines, launch]) + "\n")


def test_lifecycle_names_that_run_sh_alone_exports_decide_nothing_and_reach_the_engine(tmp_path):
    """The gate starts run.sh as a child after it has read the two values from fpm_env.sh, and it reads
    nothing of that script. A cell whose run.sh exports both names, and whose fpm_env.sh exports neither, is
    a cell without a launch description."""
    staged = _stage_pod(tmp_path, etcd_stub=True)
    files = _dynamo_files(staged)
    first_check_done = _ends_after_the_first_check(tmp_path, staged, files)
    _export_in_the_run_script(staged, {EXITS: "1", DISCOVERY: "none"})
    lifecycle_of_fpm_env = [
        line for line in (staged.workdir / "fpm_env.sh").read_text().splitlines() if EXITS in line or DISCOVERY in line
    ]
    assert lifecycle_of_fpm_env == []
    done = _run(staged)

    # The steps of a Dynamo cell, as fpm_env.sh says by exporting neither name: etcd, preflight.py, the
    # endpoint, one read of the files by the checker the gate carries in itself, and a failure for an engine
    # that ended by itself with complete files.
    _assert_complete_on_disk(first_check_done, files)
    assert (done.returncode, done.stdout, done.stderr) == (1, "", ENGINE_EXITED + "\n")
    assert staged.etcd_trace.exists()
    report = _engine_report(staged)
    assert report["preflight_ran_before"] == {"declared": False, "dynamo": True}
    assert report["etcd_endpoints"] == f"http://127.0.0.1:{staged.etcd_port}"
    assert [call[0] for call in _checker_calls(staged)] == ["-"]
    # The engine is started by that script, so it sees both exports.
    assert report["names"] == _names(exits="1", discovery="none")


def test_without_a_launch_description_a_failing_preflight_still_ends_the_cell_with_its_status(tmp_path):
    staged = _stage_pod(tmp_path, etcd_stub=True)
    # The stand-in waits for the trace of the etcd stub, so that the order of the two is not left to chance.
    (staged.workdir / "preflight.py").write_text(
        "import os, sys, time\n"
        "deadline = time.monotonic() + 30\n"
        f"while not os.path.exists({str(staged.etcd_trace)!r}) and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
        "sys.exit(7)\n"
    )
    _fake_launcher(tmp_path, staged, files=_dynamo_files(staged), exit_code=0, ends_on_sigterm=True)
    done = _run(staged)

    # The stand-in prints nothing, and neither does the gate: the status is all the cell says.
    assert (done.returncode, done.stdout, done.stderr) == (7, "", "")
    assert staged.etcd_trace.exists(), "etcd is started before the preflight"
    assert not staged.engine_report.exists() and not staged.declared_preflight_ran.exists()
