# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run of the self-benchmark that every backend shares: the order of a launch, its outcome and its files.

This module runs inside the pod, where AISim is not installed: standard library only. It imports the shared
modules of the folder, by their bare names in the pod and as modules of this package on the collector host.
It names no engine: what touches an engine is the adapter's (selfbench_adapter.py).

    main                            one launch from the command line to the exit code
    Run                             one run: its outcome so far, the order of its steps, its result files
    engine_call                     one call of an engine that is sent one call at a time
    say, say_traceback              the lines of a launch
    StopRequested, SignalStops      a stop signal as an exception of the main thread, and who holds the handlers
    one_line, described, stop_text  the texts of an exception and of a stop
    read_command_line, read_request the command line and the request file of a launch
    dataset_address_problem         whether the address of the dataset could carry a secret
    input_files, input_problem      the input files of a run, and whether one of them is a result file
    result_paths, is_result_file    the result files of a run, and whether a path is one of them
    old_outputs, remove_old_outputs the result files an earlier run left
    same_file, inside               two paths that name one file, and a path below a folder
    utc_now                         the wall-clock time as a result writes it

The order of a launch is described in selfbench_adapter.py, beside the members an adapter brings.
"""

from __future__ import annotations

import copy
import datetime
import json
import math
import os
import signal
import sys
import time
import traceback
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

if __package__:
    # On the collector host this file is a module of a package, and so are the modules beside it.
    from . import selfbench_adapter as adapters
    from . import selfbench_artifact as artifact
    from . import selfbench_content as content
    from . import selfbench_contract as contract
else:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import selfbench_adapter as adapters
    import selfbench_artifact as artifact
    import selfbench_content as content
    import selfbench_contract as contract


# The one form of a launch's command line: the flag, the request file, the separator and then the engine's
# arguments.
REQUEST_FLAG = "--request"
ARGUMENT_SEPARATOR = "--"

# How long a launch stays alive after its last result file is in place. The gate polls every two seconds: one
# poll checks the files and then tests whether the launch still lives. A launch that ends between the two is
# reported as "Engine exited before writing all FPM benchmark outputs" although its files are complete
# (collector/fpm_forward/runtime/fpm_exec.sh, the wait loop). Five seconds cover one full poll with a wide
# margin, so the poll that accepts the files starts while the launch lives.
FINAL_WAIT_SECONDS = 5.0

# The two variables of the pod that say where a fetched dataset is cached when the request names no folder:
# the model cache of the launch and the folder for temporary files (selfbench_content.py
# ``dataset_cache_folder``). Neither is a retired name of the contract. An empty value counts as unset.
ENV_HF_HOME = "HF_HOME"
ENV_TEMP_ROOT = "TMPDIR"

REASON_REJECTED = contract.REASON_REJECTED
REASON_FACTS_MISMATCH = contract.REASON_FACTS_MISMATCH
REASON_STOPPED = contract.REASON_STOPPED
REASON_INTERNAL = contract.REASON_INTERNAL
REASON_ENGINE_REFUSED = contract.REASON_ENGINE_REFUSED
REASON_ENGINE_CALL = contract.REASON_ENGINE_CALL_FAILED

# What a failure says at the end of its detail when it was recorded after the time budget had ended the
# sweep: the points measured before stay in the result, and the reader learns why the sweep is short.
DEADLINE_PASSED = contract.DETAIL_TIME_BUDGET_PASSED

# The kind of the ``diagnostics[]`` entry that says what a failed result was written without, and why.
DIAGNOSTIC_BLOCKS_OMITTED = "blocks_omitted"
# The kind of the ``diagnostics[]`` entry for an engine shutdown that raised in a run that ended by itself.
DIAGNOSTIC_SHUTDOWN_ERROR = "engine_shutdown_error"

# How much of a failed result is written when it cannot be written whole (``Run.write``): everything;
# without the rows of the measured points; also without the ``engine``, ``protocol`` and ``grid`` blocks;
# and, last, with nothing but the request, the environment, the retired names and the reason
# ``internal_error``. Every level but the first says what it left out in a ``diagnostics[]`` entry of the
# kind ``DIAGNOSTIC_BLOCKS_OMITTED``.
_WHOLE, _WITHOUT_ROWS, _WITHOUT_BLOCKS, _BARE = range(4)
_OMITTED_AT = {
    _WITHOUT_ROWS: ["results"],
    _WITHOUT_BLOCKS: ["results", "engine", "protocol", "grid"],
    _BARE: ["results", "engine", "protocol", "grid", "checks", "diagnostics"],
}

_STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)


def one_line(error: BaseException) -> str:
    """The text of an exception on one line, so that a reason stays one line of a log."""
    return " ".join(str(error).split())


def described(error: BaseException) -> str:
    return f"{type(error).__name__}: {one_line(error)}"


class StopRequested(SystemExit):
    """Raised in the main thread by the driver's handler of SIGTERM and SIGINT.

    It subclasses ``SystemExit`` on purpose. A signal can arrive while an engine's event loop runs a callback
    or a task step, and asyncio lets only ``SystemExit`` and ``KeyboardInterrupt`` leave the loop from there;
    any other exception is handed to the loop's exception handler or stored on the task, and the run would go
    on (CPython 3.12, asyncio/events.py ``Handle._run`` and asyncio/tasks.py ``Task.__step``). Whether the
    event loop of an engine treats the exception as asyncio's does is the adapter's to establish.

    How a stop arrives:

    - while the driver's handler is on the signal: this exception, from the handler below;
    - once an engine has put a handler of its own on a signal: as that handler has it. An adapter whose
      engine does so takes the signal back after every engine call (``SignalStops.reclaim``), so that the
      stop arrives as this exception again. What the engine's handler noted during a call raises nothing:
      the adapter answers ``StepwiseEngine.stop_requested`` from it, which ``engine_call`` asks after every
      call, and the run then sends nothing more. An exit the engine raises by itself leaves the engine call
      as a plain ``SystemExit``.

    Each is recorded as the failure ``stopped``, with what stopped the run as its detail.
    """

    def __init__(self, what: str) -> None:
        super().__init__(what)
        self.what = what


class SignalStops:
    """The driver's handling of SIGTERM and SIGINT.

    While armed, the first signal raises ``StopRequested`` once; the handler disarms itself before it raises,
    so the code that handles the stop is not interrupted a second time. While disarmed, a signal is only
    noted in ``late``. ``ignore`` ends both: from the start of the final write a signal changes nothing.
    """

    def __init__(self) -> None:
        self._armed = False
        # The signal the handler raised a stop for, or None. It is kept because a stop can be lost on its way:
        # Python drops what a destructor raises, and library code may catch every exception.
        self.raised: str | None = None
        self.late: list[str] = []
        # One bound method object, kept so that ``signal.getsignal`` can be compared with it.
        self._handler = self._on_signal

    def install(self) -> None:
        self._armed = True
        for signum in _STOP_SIGNALS:
            signal.signal(signum, self._handler)

    def _on_signal(self, signum: int, _frame: object) -> None:
        name = signal.Signals(signum).name
        if self._armed:
            self._armed = False
            self.raised = name
            raise StopRequested(f"signal {name}")
        self.late.append(name)

    def disarm(self) -> None:
        self._armed = False

    def reclaim(self) -> None:
        """Put the driver's handler back on a signal that the engine has taken over, while the handler is armed.

        For an adapter whose engine puts a handler of its own on a stop signal, and whose handler does not
        stop a benchmark run: the adapter calls this after every engine call.
        """
        if not self._armed:
            return
        for signum in _STOP_SIGNALS:
            if signal.getsignal(signum) is not self._handler:
                signal.signal(signum, self._handler)

    def ignore(self) -> None:
        """Ignore SIGTERM and SIGINT from now on, where the handler is still the driver's.

        A handler that an engine has put in the place of the driver's is left alone.
        """
        for signum in _STOP_SIGNALS:
            if signal.getsignal(signum) is self._handler:
                signal.signal(signum, signal.SIG_IGN)


def stop_text(error: BaseException) -> str:
    """What stopped the run, for an exception that is not an ``Exception``."""
    if isinstance(error, SystemExit):
        return f"SystemExit({error.code!r})"
    text = one_line(error)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def result_paths(output_path: str) -> tuple[str, str]:
    """The file of attention-DP rank 0 and the merged file. Raises for a path that names none."""
    rank_path = artifact.rank_output_path(output_path, 0)
    return rank_path, artifact.merged_output_path(rank_path)


def rank_file_frame(output_path: str) -> tuple[str, str]:
    """``(head, tail)``: the file of an attention-DP rank ``r`` above 0 is named ``<head><r><tail>``.

    Both parts are read off the names selfbench_artifact.py gives ranks 1 and 2, so that the rule for the name
    of a rank file stays in that module alone. The two names differ in the rank only: what they share in
    front of it is the head, and what follows it is the tail.
    """
    first, second = (os.path.basename(artifact.rank_output_path(output_path, rank)) for rank in (1, 2))
    head = os.path.commonprefix([first, second])
    return head, first[len(head) + 1 :]


def is_rank_file_name(name: str, head: str, tail: str) -> bool:
    """Whether ``name`` is the canonical filename of some rank above 0 (no leading zeroes)."""
    digits = name[len(head) : len(name) - len(tail)]
    return name.startswith(head) and name.endswith(tail) and digits.isascii() and digits.isdigit() and digits[0] != "0"


def is_result_file(output_path: str, path: str) -> bool:
    """Whether ``path`` is a result file of a run with this output path: a rank file of any rank or the merged file.

    An earlier run in the same directory may have had more attention-DP ranks than the request of this run
    names, and its files are deleted too (``old_outputs``), so every name of the form of a rank file counts,
    whatever its rank.
    """
    if any(same_file(path, own) for own in result_paths(output_path)):
        return True
    # The two directories are compared as the places they are, not as they are spelt: under a link to the
    # results directory the name of a rank file is that rank file. The name is the writer's, so the file of
    # a rank need not exist yet.
    beside = same_file(os.path.dirname(path) or os.curdir, os.path.dirname(output_path) or os.curdir)
    return beside and is_rank_file_name(os.path.basename(path), *rank_file_frame(output_path))


def same_file(first: str, second: str) -> bool:
    """Whether two paths name one file: the file itself when both exist, else where the paths resolve to."""
    try:
        return os.path.samefile(first, second)
    except OSError:
        return os.path.realpath(first) == os.path.realpath(second)


def inside(folder: str, path: str) -> bool:
    """Whether ``path`` is ``folder`` or lies below it, as the places the two resolve to."""
    folder, path = os.path.realpath(folder), os.path.realpath(path)
    try:
        return os.path.commonpath([folder, path]) == folder
    except ValueError:
        return False


# ---------------------------------------------------------------------------------------------------------------
# The lines of a launch
# ---------------------------------------------------------------------------------------------------------------


def say(log_name: str, text: str) -> None:
    """Print one line of a launch, with ``log_name`` in brackets in front. It does not go through logging,
    whose setup an engine may reset.

    Raises no ``Exception``. Standard error can stop taking lines, as when its reader has gone
    (``BrokenPipeError``). A line that cannot be printed must change neither the outcome of the run nor its
    result files nor the exit code: the result files carry the outcome.
    """
    try:
        print(f"[{log_name}] {text}", file=sys.stderr, flush=True)
    except Exception:
        give_up_stderr()


def say_traceback() -> None:
    """Print the traceback of the exception that is being handled. Raises no ``Exception``, as ``say``."""
    try:
        traceback.print_exc(file=sys.stderr)
    except Exception:
        give_up_stderr()


def give_up_stderr() -> None:
    """Put a sink in the place of a standard error that a print has failed on. Raises no ``Exception``.

    Catching the error is not enough for the exit code. The stream keeps the bytes of the print that failed,
    and Python flushes ``sys.stderr`` once more when the process ends; a flush that fails there makes the exit
    status 120, whatever ``main`` returned (the Python documentation of ``sys.exit``; seen with CPython 3.12
    and a pipe whose reader was closed). With a sink under that name the last flush succeeds.

    The sink takes every later write to ``sys.stderr`` in this process, not only the lines of the launch: the
    message of an engine's argument parser, Python warnings and the traceback of an unexpected error go there
    as well. The stream is not tried again, so this also holds when the failure was a passing one, as a pipe
    that was full for a moment; the result files still carry the outcome.
    """
    try:
        # Opened without a ``with``: the sink is the standard error of the process from here to its end.
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    except Exception:
        pass


def utc_now() -> str:
    """The wall-clock time as the text a result carries in ``run.started_at`` and ``run.completed_at``.

    ISO 8601 in UTC with seconds, for example ``2026-11-14T10:00:00+00:00``. A launch takes one reading when
    it starts.
    """
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


def _not_before(read: str, started: str) -> str:
    """``read``, a reading of the wall clock, or ``started`` where ``read`` names an earlier time.

    The wall clock of a pod can be set back while a run goes on. The contract validator refuses a result
    whose ``run.completed_at`` lies before its ``run.started_at`` (selfbench_contract.py ``validate_result``),
    and it is asked about every result that is written, the barest failed one too: an end time before the
    start would leave the launch without a result file. The run ended no earlier than it started, so the
    start is written in the place of such a reading. Two texts that the validator does not compare, one that
    names no time or two of which one names an offset, are left as they are.
    """
    try:
        return started if datetime.datetime.fromisoformat(read) < datetime.datetime.fromisoformat(started) else read
    except (TypeError, ValueError):
        return read


def _same_json(first: object, second: object) -> bool:
    """True when two values are written as the same JSON; ``true`` is not ``1``. ``TypeError`` for other data."""
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


# ---------------------------------------------------------------------------------------------------------------
# The command line, the request and the files of a run
# ---------------------------------------------------------------------------------------------------------------


# Why a launch that is refused before the request is known leaves no result file.
NO_FILE_WITHOUT_REQUEST = "no result file was written: only a request that was read names the output path"
# Why a launch whose input file has the name of a result file leaves every file as it was.
NO_FILE_OVER_AN_INPUT = "no result file was written or deleted: one of them is an input file of the run"
# Why a launch whose request names the dataset by an address that could carry a secret leaves every file as
# it was: not even a failed result could say so without the address.
NO_FILE_WITH_THE_ADDRESS = (
    "no result file was written or deleted: every result holds the request it answers, "
    "and the address would stand in it in clear"
)
# What a launch says of such an address, by its form (selfbench_content.py ``dataset_address_secret``).
_ADDRESS_FORMS = {
    content.ADDRESS_AFTER_WHITE_SPACE: "starts with white space, behind which an address with a scheme would be "
    "read as a path",
    content.ADDRESS_WITH_QUERY: "carries a query string",
    content.ADDRESS_WITH_USER: "carries user information before the host",
}


def no_file_for_another_backend(title: str) -> str:
    """Why a launch for a request that names another backend leaves every file as it was.

    The validator holds the backend of a result to the one its request names (selfbench_contract.py
    ``validate_result``, at ``producer.backend``), so not even a failed result of this launch could be
    written for such a request. ``title`` is how the adapter names its engine.
    """
    return (
        f"no result file was written or deleted: a result of this launcher is one of {title}, "
        "which is not the backend of the request"
    )


class Refused(Exception):
    """The launch is refused before any file is written or deleted.

    ``reason`` is what is refused and ``note`` why no result file says so. ``main`` prints both and ends
    with the exit code of a rejection.
    """

    def __init__(self, reason: str, note: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.note = note


def read_command_line(argv: list[str], usage: str) -> tuple[str, list[str]]:
    """The path of the request file and the engine's arguments, from a command line of the form ``usage`` gives.

    Everything after the separator is the engine's and is not looked at here. It may be empty. In front of
    the separator stands the request and nothing else: a launch has no other flag, and a word it does not
    know is not passed on as if it had been meant for the engine.
    """
    if len(argv) < 3 or argv[0] != REQUEST_FLAG or not argv[1] or argv[2] != ARGUMENT_SEPARATOR:
        raise Refused(f"the command line is not the launcher's; {usage}", NO_FILE_WITHOUT_REQUEST)
    return argv[1], list(argv[3:])


def read_request(path: str) -> dict:
    """Read the request file: ``{"document", "request", "sha256"}`` of selfbench_contract.py ``load_request``.

    ``document`` is the JSON as it was read, which every result echoes; ``request`` is the document with its
    defaults; ``sha256`` is the digest of the bytes of the file. A file that cannot be read and a document
    the reader refuses end the launch: an unknown key, a missing field, a value of another type, and a
    ``run.output_path`` that names no file among them. Without a request the launch knows no output path,
    so no file could carry the failure.
    """
    try:
        return contract.load_request(path)
    except OSError as error:
        reason = f"the request file {path!r} cannot be read: {described(error)}"
        raise Refused(reason, NO_FILE_WITHOUT_REQUEST) from error
    except ValueError as error:
        reason = f"the request file {path!r} is refused: {one_line(error)}"
        raise Refused(reason, NO_FILE_WITHOUT_REQUEST) from error


def dataset_address_problem(request: Mapping[str, Any]) -> str | None:
    """Why the address of the dataset is not taken, or None: it has a form that could carry a secret.

    The rule is selfbench_content.py ``dataset_address_secret``, whatever the backend: every result holds
    the request it answers. The text names the form and does not repeat the address.
    """
    form = content.dataset_address_secret(request["content"]["dataset"]["uri"])
    if form is None:
        return None
    return (
        f"content.dataset.uri of the request {_ADDRESS_FORMS[form]}; put the file into the pod and give its "
        "path, or put it into the cache folder under its own name and give the address in a form without that"
    )


def input_files(request: Mapping[str, Any], request_path: str, hf_home: str | None) -> list[tuple[str, str]]:
    """The input files of the run, each with what a message calls it: the request file and the dataset file.

    The dataset file is the one selfbench_content.py ``dataset_file`` gives for ``content.dataset`` of the
    request: the local file, or the place of a fetched one in the cache folder, where an earlier run may have
    left it and where a download would put it. Nothing is made, looked for or fetched. The file is listed
    whatever the content of the run turns out to be: an engine may decide that only once it knows its model.
    """
    dataset = request["content"]["dataset"]
    place = content.dataset_file(dataset["uri"], dataset["cache_dir"], hf_home)
    name = "the cached dataset file" if content.dataset_is_remote(dataset["uri"]) else "the dataset file"
    return [("the request file", request_path), (name, place)]


def input_problem(request: Mapping[str, Any], request_path: str, hf_home: str | None) -> str | None:
    """Why an input file of the run would be lost to its result files, or None.

    A launch deletes the result files of an earlier run at its start and writes its own at its end, a
    failed one for a refused request too. An input file under one of those names, or a link to one, would be
    lost, so such a launch is refused before anything is deleted or written.
    """
    output_path = request["run"]["output_path"]
    try:
        result_files = old_outputs(output_path)
    except OSError:
        result_files = list(result_paths(output_path))
    for name, path in input_files(request, request_path, hf_home):
        # The files that are there, and the names the writer will use: the file of a rank need not exist
        # yet, and a dataset that is fetched to such a name would be put where that rank's file goes.
        if is_result_file(output_path, path) or any(same_file(path, result) for result in result_files):
            return f"{name} {path!r} is one of the result files of the run"
    return None


def table_problem(rules: Any, request: Mapping[str, Any], document: Mapping[str, Any]) -> str | None:
    """What the capability table of ``rules`` refuses of the request, or None: the text of every refusal.

    The table is the one of the release the request names (selfbench_contract.py ``request_refusals``). A
    request for another backend than the table's is refused before any of its fields is looked at.
    """
    table = rules.capabilities(request["target"]["backend_version"])
    refusals = contract.request_refusals(table, document)
    return "; ".join(refusal["message"] for refusal in refusals) if refusals else None


def old_outputs(output_path: str) -> list[str]:
    """The result files an earlier run may have left: the file of rank 0, the merged file and, beside them,
    every file with the name of the file of a rank above 0.

    An earlier run in the same directory may have had more ranks than the request of this run names. The
    directory is therefore listed and every name of the form ``rank_file_frame`` describes is taken, whatever
    its rank.
    """
    paths = list(result_paths(output_path))
    # The directory as the output path spells it, which is where the writer puts the files. An absolute
    # spelling with ``..`` collapsed names another directory when a part before the ``..`` is a link.
    directory = os.path.dirname(output_path) or os.curdir
    head, tail = rank_file_frame(output_path)
    try:
        names = sorted(os.listdir(directory))
    except FileNotFoundError:
        names = []
    paths.extend(os.path.join(directory, name) for name in names if is_rank_file_name(name, head, tail))
    return paths


def remove_old_outputs(output_path: str) -> None:
    """Delete the rank files and the merged file of an earlier run, and nothing else.

    A rank file that was left behind would be read with the new ones: AISim's collector takes every
    ``benchmark*.json`` under the results directory for a rank file of the cell.

    The results directory also holds files of the collector and of its gate (the provenance file, the points
    receipt, logs), which are not the launch's. Under the gate nothing is found here: it refuses to start
    when a result file exists (collector/fpm_forward/runtime/fpm_exec.sh).
    """
    for path in old_outputs(output_path):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def stay_alive(seconds: float) -> None:
    """Wait for ``seconds`` on the monotonic clock. A sleep that returns early is taken up again."""
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(remaining)


# ---------------------------------------------------------------------------------------------------------------
# One call of an engine that is sent one call at a time
# ---------------------------------------------------------------------------------------------------------------


def require_no_stop(engine: adapters.StepwiseEngine, what: str) -> None:
    """Ask the engine whether the run was told to stop, and end the run when it was.

    ``what`` names the engine call that has just ended. The answer must be a bool. Requests sent after a
    stop would fail one by one for a reason that is not theirs, so nothing more is sent: ``Stopped`` is
    raised, and the run fails with the reason ``stopped`` and keeps the points measured so far.
    """
    stopped = engine.stop_requested()
    if type(stopped) is not bool:
        raise TypeError(f"engine.stop_requested() must return a bool, got {stopped!r}")
    if stopped:
        raise adapters.Stopped(f"the run was told to stop; the engine said so after {what}")


def engine_call(
    engine: adapters.StepwiseEngine,
    prompts: Sequence[Any],
    request_ids: Sequence[str],
    output_tokens: int,
    what: str,
) -> Sequence[Any]:
    """Send one batch call and return its responses. ``what`` names the call in a message.

    After the call, whether it returned or raised, the engine is asked whether the run was told to stop
    (``require_no_stop``). A stop ends the run before the responses of the call are looked at: a call that a
    stop cut short says nothing about the engine. A call that raised without a stop is the failure
    ``engine_call_failed`` with what was raised.
    """
    try:
        responses = engine.generate(prompts, request_ids, output_tokens)
    except Exception as error:
        raised = f"{type(error).__name__}: {error}"
        require_no_stop(engine, f"{what}, which raised {raised}")
        raise adapters.Failure(REASON_ENGINE_CALL, raised) from error
    require_no_stop(engine, what)
    return responses


# ---------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------


class _Sink:
    """Where a session puts the outcome of each point (``selfbench_adapter.Sink``)."""

    def __init__(self, run: Run) -> None:
        self._run = run

    def begin(self, point: Mapping[str, Any]) -> None:
        self._run._current_point = point

    def completed(self, measurement: Mapping[str, Any]) -> None:
        self._run._measurements.append(measurement)
        self._run._current_point = None

    def skipped(self, skipped: Mapping[str, Any]) -> None:
        self._run._skipped.append(skipped)
        self._run._current_point = None


class _Stop:
    """The time budget of a run (``selfbench_adapter.Stop``)."""

    def __init__(self, run: Run) -> None:
        self._run = run

    def deadline_passed(self) -> bool:
        run = self._run
        if run._clock() - run._started_at >= run._timeout_seconds:
            # Noted before the session looks at anything else: what it raises from here on fails the run,
            # and the failed result says in its detail that the time budget had passed.
            run._timed_out = True
            return True
        return False


class Run:
    """One run: its outcome so far, the order of its steps and its result files.

    ``request`` is the request document as it was read from the request file, which every result echoes, and
    ``request_sha256`` the digest of the bytes of that file. ``run_id`` is new for every launch.
    ``started_at_utc`` is the wall-clock time at which the launch started (``utc_now``) and ``environment``
    the record of ``selfbench_contract.environment_record``. ``rules`` are the rules of the backend and
    ``producer`` the ``producer`` block of its results. ``checks`` and ``diagnostics`` are the adapter's rows
    of ``checks[]`` and its ``diagnostics[]`` entries; both are read when a result is built, not when the run
    is made, so what is added to them before ``write`` is written too. ``started_at`` is a reading of
    ``clock`` taken when the launch started: the time budget counts from it, so the engine build is inside
    the budget. ``clock`` is ``time.monotonic`` and ``now`` is ``utc_now`` unless a test replaces them.
    ``check_rows`` is the backend's own check of the rows of a result (``EngineAdapter.check_rows``), which
    every build of a result calls; None for a backend without one.

    The constructor raises for what not even a failed result can be written without: a request the
    contract's reader refuses (``ValueError`` that starts with the key path), an output path that no result
    file can carry, and a request digest, a start time or an environment record with which the barest failed
    result does not pass the contract validator.

    ``status`` is ``None`` until ``execute`` has returned or a failure was recorded, then ``"complete"``,
    ``"partial"`` or ``"failed"``. ``reason`` is ``None``, ``"timeout"`` or the failure in one line
    (``selfbench_artifact.failure_text``), which is the entry of ``errors`` of the result. ``failure`` is the
    record behind that line, ``stop_reason`` the stop reason of the result and ``exit_code`` the exit code
    a launch ends with for the outcome (``selfbench_contract.exit_code``).
    """

    def __init__(
        self,
        *,
        request: dict,
        request_sha256: str,
        run_id: str,
        started_at_utc: str,
        environment: dict,
        rules: Any,
        producer: Mapping[str, Any],
        checks: list,
        diagnostics: list,
        started_at: float,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], str] = utc_now,
        check_rows: Callable[[list, int, Any], None] | None = None,
    ) -> None:
        if type(run_id) is not str:
            raise TypeError(f"run_id must be a str, got {type(run_id).__name__}")
        if type(started_at) not in (int, float) or not math.isfinite(started_at):
            raise TypeError(f"started_at must be a finite reading of the clock, got {started_at!r}")
        # The request with its defaults. What the reader refuses is raised: without a request there is no
        # output path, and so no file a failure could be written to.
        self._request = contract.read_request(request)
        self._document = request
        self._request_sha256 = request_sha256
        self._run_id = run_id
        self._started_at_utc = started_at_utc
        self._environment = environment
        self._rules = rules
        self._producer = producer
        self._check_rows = check_rows
        self._given = {"checks": checks, "diagnostics": diagnostics}
        # The start of a reason word of the backend's own.
        self._own = rules.backend + contract.BACKEND_REASON_SEPARATOR
        # The number of rank files.
        self._ranks = self._request["target"]["layout"]["dp"]
        self._output_path = self._request["run"]["output_path"]
        # The time budget in seconds, counted from ``started_at``.
        self._timeout_seconds = self._request["run"]["time_budget_seconds"]
        # These raise for a value that no result file can carry, for every rank.
        for rank in range(self._ranks):
            artifact.rank_output_path(self._output_path, rank)
        artifact.merged_output_path(artifact.rank_output_path(self._output_path, 0))
        self._started_at = started_at
        self._clock = clock
        self._now = now

        self._session: adapters.EngineSession | None = None
        self._executed = False
        self._finished = False
        self._execute_started_at: float | None = None
        self._ended_at: float | None = None
        # The wall-clock time of ``run.completed_at``: taken when ``execute`` ends, or when the first result
        # of a run that was never executed is built.
        self._completed_at: str | None = None
        self._failure: dict | None = None
        # Whether the time budget ended the sweep. The result is then partial, unless a failure is recorded
        # as well: a failed result has no stop reason of the budget and says ``DEADLINE_PASSED``.
        self._timed_out = False
        # The ``grid`` block of the result: what the rule function returned, without its points; and the
        # points. Both None until the points were planned.
        self._grid_block: dict | None = None
        self._points: list | None = None
        # The rows of the facts check made from the ``engine`` block.
        self._fact_rows: list[dict] = []
        # The ``diagnostics[]`` entries given to ``add_diagnostic``.
        self._diagnostics: list[dict] = []
        self._measurements: list = []
        self._skipped: list = []
        self._current_point: Mapping[str, Any] | None = None
        # How much of the result is written (``_WHOLE`` to ``_BARE``), and the entry that says what a level
        # below ``_WHOLE`` left out and why.
        self._level = _WHOLE
        self._omission: dict | None = None
        self._write_started = False
        self._written: dict | None = None
        # The barest failed result must be one the contract validator accepts, for every rank: a launch
        # then always has a file to say a failure in. What the artifact module raises for the request digest,
        # the start time or the environment record is raised here.
        trial = {"point": None, "reason": REASON_INTERNAL, "detail": None, "engine_message": None}
        for rank in range(self._ranks):
            self._payload(rank, level=_BARE, failure=trial, completed_at=started_at_utc)

    # ------------------------------------------------------------------ outcome

    @property
    def ranks(self) -> int:
        """The number of rank files of the run: ``target.layout.dp`` of the request."""
        return self._ranks

    @property
    def output_path(self) -> str:
        """The path of the rank 0 result file: ``run.output_path`` of the request."""
        return self._output_path

    @property
    def measurements(self) -> list:
        """The measured points so far, as the sink was handed them. The list is the run's own."""
        return self._measurements

    @property
    def status(self) -> str | None:
        if self._failure is not None:
            return artifact.STATUS_FAILED
        if not self._finished:
            return None
        if self._timed_out and self._points_left():
            return artifact.STATUS_PARTIAL
        return artifact.STATUS_COMPLETE

    @property
    def reason(self) -> str | None:
        status = self.status
        if status == artifact.STATUS_PARTIAL:
            return artifact.STOP_REASON_TIMEOUT
        if status != artifact.STATUS_FAILED:
            return None
        return artifact.failure_text(self._failure)

    @property
    def failure(self) -> dict | None:
        """``{"point", "reason", "detail", "engine_message"}`` of the failure that was recorded, or ``None``."""
        return copy.deepcopy(self._failure)

    @property
    def stop_reason(self) -> str | None:
        """``"timeout"`` for a partial run, ``"signal"`` for a run that failed as ``stopped``, else ``None``."""
        status = self.status
        if status == artifact.STATUS_PARTIAL:
            return artifact.STOP_REASON_TIMEOUT
        if status == artifact.STATUS_FAILED:
            return self._stop_reason_of(self._failure)
        return None

    @property
    def exit_code(self) -> int:
        """The exit code of the launch for the outcome. ``RuntimeError`` while the run has none."""
        status = self.status
        if status is None:
            raise RuntimeError("the run has no outcome yet: execute has not returned and no failure was recorded")
        return contract.exit_code(status, None if self._failure is None else self._failure["reason"])

    def _is_reason(self, word: object) -> bool:
        """Whether ``word`` is a reason a result of this backend may carry (selfbench_contract.py ``_check_reason``)."""
        if type(word) is not str:
            return False
        if word in contract.RUN_FAILURE_REASONS or word in contract.POINT_FAILURE_REASONS:
            return True
        own = word[len(self._own) :] if word.startswith(self._own) else ""
        return bool(own) and not any(character.isspace() for character in own)

    def record_failure(self, reason: str, detail: str | None = None, engine_message: str | None = None) -> None:
        """Record a failure that belongs to no point. The first failure of a run is kept; later ones change nothing.

        ``reason`` is a reason word: one of the contract's shared words or one of the backend's own
        (``<backend>:<word>``). ``detail`` is what there is to say about it. ``engine_message`` is the
        engine's own text; the reason ``engine_refused`` requires it. ``ValueError`` for a word that is no
        reason and for ``engine_refused`` without the engine's text, ``TypeError`` for a detail or a message
        that is not a str or is empty.

        Before ``execute`` the result then has no ``engine``, ``protocol`` or ``grid`` block. After it, a
        complete or partial run becomes failed and keeps the rows of the points that completed. The reason
        ``stopped`` gives the result the stop reason ``signal``; every other reason leaves it null, and a
        failure recorded after the time budget had ended the sweep has ``DEADLINE_PASSED`` at the end of
        its detail.
        """
        problem = self._failure_problem(reason, detail, engine_message)
        if problem is not None:
            raise problem
        self._fail(reason, detail, None, engine_message)

    def _failure_problem(self, reason: object, detail: object, engine_message: object) -> Exception | None:
        """The error for a failure that no result can carry with these three values, or None when one can."""
        if not self._is_reason(reason):
            return ValueError(
                f"reason must be a shared reason word of the contract or {self._own}<word>, got {reason!r}; the "
                "detail is another argument"
            )
        for name, text in (("detail", detail), ("engine_message", engine_message)):
            if text is not None and (type(text) is not str or not text):
                return TypeError(f"{name} must be a str that is not empty, or None, got {text!r}")
        if reason == REASON_ENGINE_REFUSED and engine_message is None:
            return ValueError(f"the reason {REASON_ENGINE_REFUSED!r} needs the engine's text as engine_message")
        return None

    def _fail(
        self, reason: str, detail: str | None, point: Mapping[str, Any] | None, engine_message: str | None = None
    ) -> None:
        # Once the files are written the outcome is the one they carry: a later failure changes nothing.
        if self._failure is not None or self._written is not None:
            return
        if self._timed_out:
            detail = DEADLINE_PASSED if detail is None else f"{detail}; {DEADLINE_PASSED}"
        self._failure = {"point": point, "reason": reason, "detail": detail, "engine_message": engine_message}

    @staticmethod
    def _stop_reason_of(failure: dict) -> str | None:
        """The stop reason of a failed result: ``signal`` exactly for the reason ``stopped``."""
        return artifact.STOP_REASON_SIGNAL if failure["reason"] == REASON_STOPPED else None

    def add_diagnostic(self, entry: dict) -> None:
        """Add one entry to ``diagnostics[]`` of the result.

        ``entry`` is a dict of JSON data with a ``kind`` that is a str. An entry that is the same JSON as one
        the run or the adapter's list already holds is written once (``_diagnostic_entries``), and nothing is
        added once the files are written. ``TypeError`` for another shape; ``ValueError`` for the kind of a
        retired name, whose entries the run makes itself from the environment record.
        """
        if not isinstance(entry, dict) or type(entry.get("kind")) is not str or not entry["kind"]:
            raise TypeError(f"a diagnostics entry must be a dict with a kind that is a str, got {entry!r}")
        if entry["kind"] == contract.DIAGNOSTIC_RETIRED_NAME:
            raise ValueError("the entries of the retired names are made from the environment record")
        try:
            # The serialization the result is written with (selfbench_artifact.py): no NaN, and no key that
            # json would have to turn into text.
            copied = json.loads(json.dumps(entry, allow_nan=False, skipkeys=False))
        except (TypeError, ValueError) as error:
            raise TypeError(f"a diagnostics entry must be JSON data: {error}") from error
        if copied != entry:
            raise TypeError(f"a diagnostics entry must be JSON data with a str for every key, got {entry!r}")
        if self._written is None:
            self._diagnostics.append(copied)

    # ------------------------------------------------------------------ execute

    def execute(self, session: adapters.EngineSession) -> None:
        """Run the benchmark on ``session``, in the order selfbench_adapter.py describes.

        A failure of the run is recorded, not raised: see ``status`` and ``reason``. A ``Failure`` the
        session raises is recorded with its reason, and for the point that was being staged unless it says
        otherwise; one that no result can carry as it was raised (``record_failure`` says which) as
        ``internal_error`` for no point, with what was raised in its text and the rows of the completed
        points kept; a ``Stopped`` as the reason ``stopped`` for no point; any other ``Exception`` as
        ``internal_error`` for no point, with the point that was being staged in its text. An exception that
        is not an ``Exception`` (``SystemExit``, ``KeyboardInterrupt``) passes through, for the caller to
        record as a stop. A second call raises ``RuntimeError``. A run that already holds a failure asks the
        session nothing.
        """
        if self._executed:
            raise RuntimeError("execute was already called for this run")
        self._executed = True
        self._session = session
        if self._failure is not None:
            return
        self._execute_started_at = self._clock()
        try:
            self._run(session)
            self._finished = True
        except adapters.Failure as failure:
            # An empty detail or message counts as none, as where ``main`` records a failure.
            detail, engine_message = failure.detail or None, failure.engine_message or None
            problem = self._failure_problem(failure.reason, detail, engine_message)
            if problem is None:
                point = None if failure.no_point else self._current_point
                self._fail(failure.reason, detail, point, engine_message)
            else:
                # Written as raised, the result would be refused when it is written, and the rows of the
                # completed points would go with it. The failure then names no point; its text says which
                # point was being staged.
                staged = self._current_point
                where = "" if staged is None else f" (while staging benchmark_id={staged['benchmark_id']})"
                raised = f"{described(failure)}{where}"
                self._fail(REASON_INTERNAL, f"{raised}; it cannot be written as raised: {one_line(problem)}", None)
        except adapters.Stopped as stop:
            # A stop is no finding about the point that was being staged, so the failure names none; the
            # detail says which call the stop was found after.
            self._fail(REASON_STOPPED, stop.detail, None)
        except Exception as error:
            # An unexpected exception is not a finding about a point, so it names none in the result. The
            # point that was being staged is said in the text.
            point = self._current_point
            where = "" if point is None else f" (while staging benchmark_id={point['benchmark_id']})"
            self._fail(REASON_INTERNAL, f"{type(error).__name__}: {error}{where}", None)
        finally:
            self._ended_at = self._clock()
            self._completed_at = _not_before(self._now(), self._started_at_utc)

    def _run(self, session: adapters.EngineSession) -> None:
        session.read_facts()
        self._check_facts(session)
        planned = session.plan_points()
        self._grid_block = {key: value for key, value in planned.items() if key != "points"}
        self._points = list(planned["points"])
        session.note_plan()
        if planned["missing_phases"]:
            # The rows of a phase the request asks for cannot be measured on this engine at all.
            phases = ", ".join(planned["missing_phases"])
            raise adapters.Failure(REASON_REJECTED, f"no feasible benchmark points for phase(s): {phases}")
        session.settle_protocol()
        self._check_protocol(session)
        self._dry_build()
        session.run(self._points, _Sink(self), _Stop(self))

    def _check_facts(self, session: adapters.EngineSession) -> None:
        """Hold what the engine resolved against the request, once the session has read it.

        The rows are those the fact rules give for the request and the ``engine`` block. They go into
        ``checks[]`` behind the adapter's rows. A row with the verdict ``fail`` ends the run with the reason
        ``resolved_facts_mismatch`` before any point is staged; the result then holds the row and the
        ``engine`` block.
        """
        rows = self._rules.fact_checks(self._request, session.engine())
        self._fact_rows = copy.deepcopy(rows)
        failed = [
            f"{row['rule']}: {row.get('detail') or 'the resolved value is not the requested one'}"
            for row in rows
            if row["verdict"] == contract.VERDICT_FAIL
        ]
        if failed:
            raise adapters.Failure(REASON_FACTS_MISMATCH, "; ".join(failed))

    def _check_protocol(self, session: adapters.EngineSession) -> None:
        """Refuse a run whose ``protocol`` block no measured result could carry, before any point is staged.

        The contract validator asks the backend's rule about the block of every result that is not failed
        (``protocol_refusal``). Asked here as well, a run that reaches this point against the rule ends
        before its first point and not when its rows are written.
        """
        refusal = self._rules.protocol_refusal(self._request, session.engine(), session.protocol())
        if refusal is not None:
            raise adapters.Failure(REASON_REJECTED, refusal)

    def _dry_build(self) -> None:
        """Build one result without points from the blocks of the run, for every rank.

        A value that cannot be written (a part of the adapter's that is not JSON data, a block the contract
        validator refuses) fails here, before any point, and not after the sweep. The result is built as a
        failed one, the only status a result without points can have. The run then fails with the reason
        ``internal_error``, and its result is written without the ``engine``, ``protocol`` and ``grid``
        blocks, which are what could not be written.
        """
        trial = {"point": None, "reason": REASON_INTERNAL, "detail": "dry build", "engine_message": None}
        try:
            for rank in range(self._ranks):
                self._payload(rank, failure=trial, completed_at=self._started_at_utc)
        except (TypeError, ValueError) as error:
            text = f"{type(error).__name__}: {error}"
            self._leave_out(_WITHOUT_BLOCKS, text)
            raise adapters.Failure(REASON_INTERNAL, text) from error

    # ------------------------------------------------------------------ result

    def _expected_points(self) -> int:
        return 0 if self._points is None else len(self._points)

    def _points_left(self) -> bool:
        """Whether a point of the plan has neither a row nor an entry among the skipped points."""
        return len(self._measurements) + len(self._skipped) < self._expected_points()

    def _adapter_list(self, name: str) -> list:
        """The adapter's rows of ``checks[]`` or its ``diagnostics[]`` entries, as a new list.

        A value that is no list gives none. An item that is not JSON data raises ``TypeError`` or
        ``ValueError`` with the name of the list in front, as the artifact module words it for a block.
        """
        given = self._given[name]
        if not isinstance(given, list):
            return []
        try:
            json.dumps(given, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise type(error)(f"{name} is not JSON data: {error}") from error
        return list(given)

    def _checks(self, level: int) -> list:
        """``checks[]`` of the result: the adapter's rows, then the rows of the run that are not among them."""
        if level >= _BARE:
            return []
        rows = self._adapter_list("checks")
        rows.extend(row for row in self._fact_rows if not any(_same_json(row, written) for written in rows))
        return rows

    def _diagnostic_entries(self, level: int) -> list:
        """``diagnostics[]`` of the result, each entry once.

        One entry for every retired name the environment record lists, as the contract validator requires
        (selfbench_contract.py ``validate_result``); then the adapter's entries and the run's; then the
        entry that says what was left out of the result.
        """
        environment = self._environment
        retired = environment.get("retired_set") if isinstance(environment, dict) else None
        entries = [contract.retired_name_diagnostic(name) for name in retired] if isinstance(retired, list) else []
        if level < _BARE:
            entries.extend(self._adapter_list("diagnostics"))
            entries.extend(self._diagnostics)
        if self._omission is not None:
            entries.append(self._omission)
        kept: list = []
        for entry in entries:
            if not any(_same_json(entry, earlier) for earlier in kept):
                kept.append(entry)
        return kept

    def _payload(
        self,
        rank: int = 0,
        *,
        level: int | None = None,
        failure: dict | None = None,
        completed_at: str | None = None,
    ) -> dict:
        """The result of one rank for the state now.

        The ranks differ in the rank of ``engine.layout`` and in the step record each row holds; everything
        else is the same call. The ``engine`` and the ``protocol`` block are what the session says they are
        at this moment, and the ``grid`` block is there once the points were planned, so a result that
        failed earlier has none of them. ``level`` is how much of the result is written (``_WHOLE`` to
        ``_BARE``): the level of the run unless one is given. ``failure`` and ``completed_at`` replace the
        failure and the end time of the run for a trial build.

        The status follows from what is handed to the artifact module: a failure gives a failed result,
        whose stop reason is ``signal`` exactly for the reason ``stopped``; a sweep the time budget ended
        gives a partial one with the stop reason ``timeout``; anything else is complete.
        """
        level = self._level if level is None else level
        failure = self._failure if failure is None else failure
        session = self._session if level < _WITHOUT_BLOCKS else None
        if failure is not None:
            stop_reason = self._stop_reason_of(failure)
        elif self._timed_out and self._points_left():
            stop_reason = artifact.STOP_REASON_TIMEOUT
        else:
            stop_reason = None
        return artifact.build_rank_result(
            rules=self._rules,
            producer=self._producer,
            dp_rank=rank,
            request=self._document,
            request_sha256=self._request_sha256,
            run_id=self._run_id,
            started_at=self._started_at_utc,
            completed_at=self._completed_at if completed_at is None else completed_at,
            elapsed_seconds=self._elapsed(),
            environment=self._environment,
            checks=self._checks(level),
            engine=None if session is None else session.engine(),
            protocol=None if session is None else session.protocol(),
            grid=self._grid_block if level < _WITHOUT_BLOCKS else None,
            measurements=self._measurements,
            skipped=self._skipped,
            diagnostics=self._diagnostic_entries(level),
            stop_reason=stop_reason,
            failure=failure,
            check_rows=self._check_rows,
        )

    def _elapsed(self) -> float:
        """``run.elapsed_seconds``: from the start of ``execute`` to its end, on the clock of the time budget.

        It is 0.0 for a run that was never executed. The engine build lies before it. The time budget is
        another matter: it counts from ``started_at``.
        """
        if self._execute_started_at is None:
            return 0.0
        ended = self._clock() if self._ended_at is None else self._ended_at
        return ended - self._execute_started_at

    def payloads(self) -> list[dict]:
        """The rank results of the run as it stands now: one per rank, in rank order.

        Raises ``RuntimeError`` while the run has no outcome, and what
        ``selfbench_artifact.build_rank_result`` raises for a state it cannot write, the refusal of the
        contract validator among it.
        """
        if self.status is None:
            raise RuntimeError("the run has no outcome yet: execute has not returned and no failure was recorded")
        if self._completed_at is None:
            self._completed_at = _not_before(self._now(), self._started_at_utc)
        return [self._payload(rank) for rank in range(self._ranks)]

    def _leave_out(self, level: int, error: str) -> None:
        """Write less of the result from here on: ``level``, with ``error`` in the entry that says what is left out.

        From ``_WITHOUT_ROWS`` on the rows and the skipped points are dropped for good. Without them the
        point a run failed on has no place among the points, so the failure keeps its words and names its
        point in the detail, where the artifact module would have put it.
        """
        self._level = level
        self._omission = {"kind": DIAGNOSTIC_BLOCKS_OMITTED, "blocks": list(_OMITTED_AT[level]), "error": error}
        self._measurements = []
        self._skipped = []
        failure = self._failure
        if failure is not None and failure["point"] is not None:
            place = f"benchmark_id={failure['point']['benchmark_id']}"
            detail = place if failure["detail"] is None else f"{place}: {failure['detail']}"
            self._failure = {**failure, "point": None, "detail": detail}

    def write(self) -> dict:
        """Write the result files once and return ``{"status": ..., "paths": [...]}``.

        A failed run writes the rank files only. A complete or partial run writes the rank files and then the
        merged file. ``paths`` lists the rank files in rank order and then the merged file. Rank 0 is at
        ``run.output_path`` of the request and rank ``r`` beside it (``selfbench_artifact.rank_output_path``).

        If the result cannot be built or written as it stands (``TypeError`` or ``ValueError`` of the
        artifact module, the refusal of the contract validator among them), the run becomes failed with the
        reason ``internal_error`` and that text, and the failed result is written instead. If that one cannot
        be built either, less is written, step by step, and a ``diagnostics[]`` entry of the kind
        ``DIAGNOSTIC_BLOCKS_OMITTED`` says what was left out and why: first the rows of the completed points
        (a sample longer than the run, for one), then the ``engine``, ``protocol`` and ``grid`` blocks as
        well, which hold the adapter's parts. Last, the adapter's rows of ``checks[]`` and its
        ``diagnostics[]`` entries go too; that result has the reason ``internal_error`` and the failure of
        the run in its detail, so that the pod still holds a failed result with the reason. A run without an
        outcome is written as failed. Other errors, such as a missing directory, are raised.

        A second call returns the result of the first and touches no file. After a call that raised, a
        second call raises ``RuntimeError``: the files of a run are never written twice.
        """
        if self._written is not None:
            return {"status": self._written["status"], "paths": list(self._written["paths"])}
        if self._write_started:
            raise RuntimeError("write was already called for this run and did not finish")
        self._write_started = True
        if self.status is None:
            self._fail(REASON_INTERNAL, "the result files were written before the run had an outcome", None)
        while True:
            try:
                written = artifact.write_results(self._output_path, self.payloads(), self._rules)
                break
            except (TypeError, ValueError) as error:
                text = f"{type(error).__name__}: {error}"
                failure = self._failure
                if failure is None:
                    # A complete or partial result that cannot be written: the run failed for that. The
                    # failed result is tried with everything the run holds.
                    self._fail(REASON_INTERNAL, text, None)
                elif self._level == _WHOLE and (self._measurements or self._skipped or failure["point"] is not None):
                    self._leave_out(_WITHOUT_ROWS, text)
                elif self._level < _WITHOUT_BLOCKS:
                    self._leave_out(_WITHOUT_BLOCKS, text)
                elif self._level < _BARE:
                    self._leave_out(_BARE, text)
                    self._failure = {
                        "point": None,
                        "reason": REASON_INTERNAL,
                        "detail": f"{text}; the run had failed with: {artifact.failure_text(self._failure)}",
                        "engine_message": failure["engine_message"],
                    }
                else:
                    raise
        paths = list(written["rank_files"])
        if written["merged_output_path"] is not None:
            paths.append(written["merged_output_path"])
        self._written = {"status": self.status, "paths": paths}
        return {"status": self._written["status"], "paths": list(paths)}


# ---------------------------------------------------------------------------------------------------------------
# One launch
# ---------------------------------------------------------------------------------------------------------------


def _close(session: adapters.EngineSession, say_line: Callable[[str], None]) -> str | None:
    """End the engine; what the shutdown raised, as one line, or None. The line is printed here."""
    try:
        session.close()
    except BaseException as error:
        fault = described(error)
        say_line(f"the engine shutdown failed: {fault}")
        return fault
    return None


def _finish(
    adapter: adapters.EngineAdapter,
    run: Run,
    session: adapters.EngineSession | None,
    stops: SignalStops,
    say_line: Callable[[str], None],
) -> int:
    """End the engine, write the result files, print the outcome, wait, and return the exit code.

    The order depends on how the run ended.

    A run that ended by itself, complete, at its time budget or on a failure of its own: the shutdown comes
    first, so that what the engine leaves in the results directory does not change any more when the gate
    accepts the result files and the collector copies the directory. The write does not depend on the
    shutdown having worked: what the shutdown raised is printed and written into ``diagnostics[]``, and a
    complete run stays complete.

    A run that was told to stop, by a signal or by a stop the engine found: the write comes first. Whoever
    sent the stop waits a limited time for the process (the gate of AISim's collector waits
    ``run.stop_grace_seconds``), and an engine's shutdown alone can take longer. Before the write the
    session is asked to keep the engine from ending this process meanwhile (``prepare_stop``). Then the
    engine is shut down. What the shutdown raises then goes to standard error only: the files are written,
    and the files of a run are written once.

    In both orders a signal changes nothing from the start of the write: the gate sends SIGTERM once it has
    accepted the files, and a second write would replace files it has already read.
    """
    told_to_stop = stops.raised is not None or bool(stops.late) or run.stop_reason == artifact.STOP_REASON_SIGNAL
    if session is not None and told_to_stop:
        try:
            session.prepare_stop()
        except BaseException as error:
            say_line(f"the engine could not be prepared for the stop: {described(error)}")
    elif session is not None:
        fault = _close(session, say_line)
        if fault is not None:
            run.add_diagnostic({"kind": DIAGNOSTIC_SHUTDOWN_ERROR, "error": fault})

    stops.ignore()
    if stops.raised is not None:
        # Recorded already when the stop reached ``main``; this is for a stop that was lost on its way.
        run.record_failure(REASON_STOPPED, f"signal {stops.raised}")
    if stops.late:
        run.record_failure(REASON_STOPPED, f"signal {stops.late[0]} before the result files were written")

    write_error = None
    paths: list[str] = []
    try:
        paths = run.write()["paths"]
    except Exception as error:
        write_error = described(error)
    status, reason, failure = run.status, run.reason, run.failure

    # Once more, and before the outcome, so that the outcome stays the last thing the launch prints about
    # the run. A note about the plan must not change the outcome.
    if session is not None:
        try:
            session.note_plan()
        except Exception:
            pass
    if write_error is None and status == artifact.STATUS_COMPLETE:
        code = run.exit_code
        say_line(f"complete: wrote {', '.join(paths)}")
    elif write_error is None and status == artifact.STATUS_PARTIAL:
        code = run.exit_code
        say_line(f"PARTIAL: the time budget ended the run ({reason}); wrote {', '.join(paths)}")
    elif status == artifact.STATUS_FAILED:
        code = run.exit_code
        say_line(f"FAILED: {reason}")
        if failure is not None and failure["engine_message"] is not None:
            say_line(f"{adapter.title}'s message: {' '.join(failure['engine_message'].split())}")
        if write_error is None:
            say_line(f"wrote the failed result {', '.join(paths)}")
        else:
            say_line(f"the failed result could not be written: {write_error}")
    else:
        # A run that measured, and whose files could not be written.
        code = contract.exit_code(artifact.STATUS_FAILED, REASON_INTERNAL)
        say_line(f"FAILED: {REASON_INTERNAL}: the result files could not be written: {write_error}")

    if session is not None and told_to_stop:
        _close(session, say_line)
    # Nothing is written during the wait and nothing can end the process: see FINAL_WAIT_SECONDS.
    stay_alive(FINAL_WAIT_SECONDS)
    return code


def main(adapter: adapters.EngineAdapter, argv: list[str] | None = None) -> int:
    """Run one benchmark with ``adapter`` and return the exit code. selfbench_adapter.py gives the order."""
    # The clock is read before anything else, and before the adapter touches its engine: the gate's own
    # deadline counts from the start of the process, so the time budget must count the engine build as well.
    started_at = time.monotonic()
    started_at_utc = utc_now()
    hf_home = os.environ.get(ENV_HF_HOME) or None

    def say_line(text: str) -> None:
        say(adapter.log_name, text)

    try:
        request_path, engine_argv = read_command_line(sys.argv[1:] if argv is None else list(argv), adapter.usage)
        read = read_request(request_path)
        if read["request"]["target"]["backend"] != adapter.name:
            problem = table_problem(adapter.rules, read["request"], read["document"])
            raise Refused(problem, no_file_for_another_backend(adapter.title))
        problem = dataset_address_problem(read["request"])
        if problem is not None:
            raise Refused(problem, NO_FILE_WITH_THE_ADDRESS)
        problem = input_problem(read["request"], request_path, hf_home)
        if problem is not None:
            raise Refused(problem, NO_FILE_OVER_AN_INPUT)
    except Refused as refusal:
        say_line(f"FAILED: {REASON_REJECTED}: {refusal.reason}")
        say_line(refusal.note)
        return contract.exit_code(artifact.STATUS_FAILED, REASON_REJECTED)
    document, request = read["document"], read["request"]
    output_path = request["run"]["output_path"]

    # The environment as the pod inherited it, before the adapter touches its engine: an engine's import may
    # rewrite variables, and the record is of what the pod was given. The values of the engine's variables
    # that the rules name and of those the request declares are kept as they are, every other variable of
    # the engine as the digest of its value, and a retired name of the contract by its name alone.
    environment = contract.environment_record(
        os.environ, request["engine"]["environment"], adapter.rules.measurement_env, adapter.rules.environment_prefixes
    )
    # One for every launch: AISim refuses a run id it has seen before.
    run_id = uuid.uuid4().hex
    # The adapter's rows of ``checks[]``, filled in as the launch goes on and read when a result is built.
    checks: list = []
    try:
        run = Run(
            request=document,
            request_sha256=read["sha256"],
            run_id=run_id,
            started_at_utc=started_at_utc,
            environment=environment,
            rules=adapter.rules,
            producer=adapter.producer,
            checks=checks,
            diagnostics=[],
            started_at=started_at,
            clock=time.monotonic,
            check_rows=adapter.check_rows,
        )
    except (TypeError, ValueError) as error:
        # The run builds the barest failed result of the request once, to know that a failure can be
        # written. A request or an environment record with which not even that passes leaves no file.
        say_line(f"FAILED: {REASON_INTERNAL}: no result can be written for this launch: {described(error)}")
        say_line("no result file was written or deleted")
        return contract.exit_code(artifact.STATUS_FAILED, REASON_INTERNAL)
    stops = SignalStops()
    context = adapters.RunContext(
        request=request,
        document=document,
        request_path=request_path,
        request_sha256=read["sha256"],
        run_id=run_id,
        engine_argv=engine_argv,
        environ=os.environ,
        environment=environment,
        started_at=started_at,
        started_at_utc=started_at_utc,
        clock=time.monotonic,
        sleep=time.sleep,
        checks=checks,
        run=run,
        say=say_line,
        stops=stops,
    )
    session = None
    try:
        try:
            stops.install()
            # The failed result of a refused request needs the directory too; the gate makes it, a shell does
            # not.
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            remove_old_outputs(output_path)
            say_line(
                f"run {run_id}: request {request_path} (SHA-256 {read['sha256']}), phases "
                f"{'+'.join(request['workload']['phases'])}, output {output_path}{adapter.run_note(context)}"
            )
            if environment["retired_set"]:
                say_line(
                    "set in the pod and not read, because the request decides: " + ", ".join(environment["retired_set"])
                )
            problem = table_problem(adapter.rules, request, document) or adapter.request_problem(context)
            if problem is not None:
                raise adapters.Failure(REASON_REJECTED, problem)
            adapter.preflight(context)
            session = adapter.open(context)
            session.prepare()
            run.execute(session)
        finally:
            # From here on a signal is noted and not raised, so that what follows cannot be interrupted.
            stops.disarm()
    except adapters.Failure as failure:
        try:
            run.record_failure(failure.reason, failure.detail or None, failure.engine_message or None)
        except (TypeError, ValueError) as error:
            # A failure that no result can carry as it was raised: a word that is no reason, or the reason
            # of an engine's refusal without the engine's text. The launch still leaves a failed result
            # and ends its engine; the traceback says where the failure was raised.
            say_traceback()
            raised = f"{type(failure).__name__}: {one_line(failure)}"
            run.record_failure(REASON_INTERNAL, f"{raised}; it cannot be written as raised: {one_line(error)}")
    except StopRequested as stop:
        run.record_failure(REASON_STOPPED, stop.what)
    except Exception as error:
        # Not a failure the launch knows: the traceback goes to stderr for whoever has to find the cause.
        say_traceback()
        run.record_failure(REASON_INTERNAL, described(error))
    except BaseException as error:
        # SystemExit and KeyboardInterrupt that the launch did not raise itself: see ``StopRequested``.
        run.record_failure(REASON_STOPPED, stop_text(error))
    return _finish(adapter, run, session, stops, say_line)
