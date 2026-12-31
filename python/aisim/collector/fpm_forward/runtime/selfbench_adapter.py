# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pod side of one backend of the self-benchmark: what an engine adapter is to the shared driver.

This module runs inside the engine pod, where AISim is not installed: standard library only, and no import of
another module of this folder. It names no engine. It holds the three protocols a backend's pod code is
written against, the records and the two exceptions that pass between that code and the driver, and nothing
that runs.

Who brings what
    A backend brings one adapter (``EngineAdapter``) and an entry file that ends in
    ``selfbench_driver.main(adapter)``. The driver (selfbench_driver.py) owns the order of a run, the stop
    signals, the time budget, the failure policy, the result files and the exit code. The adapter owns
    everything that touches the engine: its start-up refusals, its build, its facts, its points, how a point
    is staged and measured, its own rules for the rows of a result, and its shutdown.

The order of one run (``selfbench_driver.main`` and ``selfbench_driver.Run.execute``)
    1.  The command line and the request file are read. A request for another backend than
        ``adapter.name``, a dataset address that could carry a secret and an input file under the name of a
        result file end the launch with no file.
    2.  The run is made, the stop signals are taken, the result files of an earlier run are removed and the
        run line is printed, with ``adapter.run_note`` at its end.
    3.  The capability table of ``adapter.rules`` and ``adapter.request_problem`` decide whether the request
        can be run at all. From here on every refusal is written as a failed result.
    4.  ``adapter.preflight(context)``: what can be decided without an engine.
    5.  ``adapter.open(context)``: the engine is started and its session returned at once.
    6.  ``session.prepare()``: what needs the engine and can fail.
    7.  ``session.read_facts()``, then the facts check: ``rules.fact_checks`` on ``session.engine()``.
    8.  ``session.plan_points()``: the ``grid`` block and its points. ``session.note_plan()`` follows. A
        phase without a point rejects the run.
    9.  ``session.settle_protocol()``, then the protocol check (``rules.protocol_refusal`` on
        ``session.protocol()``) and a trial build of the result.
    10. ``session.run(points, sink, stop)``: the sweep.
    11. The end. A run that ended by itself: ``session.close()``, then the result files. A run that was told
        to stop: ``session.prepare_stop()``, the result files, then ``session.close()``. In both orders
        ``session.note_plan()`` is called once more before the outcome is printed, for every launch that has
        a session, also one whose points were never planned.

    Every build of a result, the trial builds of steps 2 and 9 among them, calls ``adapter.check_rows``.

Two shapes of an engine
    An engine that runs the whole sweep by itself answers ``run`` directly: the adapter waits for the
    outcome of each point and hands it to the sink. Where such an engine starts its sweep as soon as it is
    started, the session waits for it from step 7 on and not in ``prepare``: the time of a run
    (``run.elapsed_seconds``) counts from step 7, and the steps the engine measured must lie inside it, or
    the result cannot be written. An engine that is sent one call at a time from this
    process is a ``StepwiseEngine``, and its adapter sends each call through
    ``selfbench_driver.engine_call``, which asks after every call whether the run was told to stop.

Failures
    Any member may raise ``Failure`` with a reason word of the contract (selfbench_contract.py) or one of
    the backend's own, written ``<backend>:<word>``. The driver records the first failure of a run and writes
    it. A ``Failure`` that no result can carry, with a word that is no reason or with the reason
    ``engine_refused`` and no ``engine_message``, is written as ``internal_error`` with its text in the
    detail. ``Stopped`` is raised by ``selfbench_driver.engine_call``. Any other ``Exception`` is recorded as
    ``internal_error``. An exception that is no ``Exception`` passes through to ``main``, which records a
    stop.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from typing import Any, Protocol

# ---------------------------------------------------------------------------------------------------------------
# What a member raises
# ---------------------------------------------------------------------------------------------------------------


class Failure(Exception):
    """A step of the run failed.

    ``reason`` is the reason word of the result, ``detail`` what there is to say about it, and
    ``engine_message`` the engine's own text when the engine refused the setup: ``error.reason``,
    ``error.detail`` and ``error.engine_message`` of the failed result. A failure raised while a point is
    being staged (after ``Sink.begin``) is the failure of that point, unless ``no_point`` says that it is
    not. The text of the exception is ``<reason>`` or ``<reason>: <detail>``.
    """

    def __init__(
        self,
        reason: str,
        detail: str | None = None,
        engine_message: str | None = None,
        *,
        no_point: bool = False,
    ) -> None:
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail
        self.engine_message = engine_message
        self.no_point = no_point


class Stopped(Exception):
    """The engine said, after an engine call, that the run was told to stop. ``detail`` says after which."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


# ---------------------------------------------------------------------------------------------------------------
# What the driver hands to the adapter
# ---------------------------------------------------------------------------------------------------------------


class Stops(Protocol):
    """The driver's handling of SIGTERM and SIGINT, as an adapter may use it.

    ``raised`` is the name of the signal the handler raised a stop for, or None. ``reclaim`` puts the
    driver's handler back on a signal that the engine has taken over, while the handler is armed.
    """

    raised: str | None

    def reclaim(self) -> None: ...


class RunView(Protocol):
    """The run of the launch, as an adapter may use it (``selfbench_driver.Run``).

    The driver executes the run and writes its files. An adapter reads the outcome so far and adds to
    ``diagnostics[]``; it does not call ``execute`` or ``write``.
    """

    @property
    def status(self) -> str | None: ...

    @property
    def reason(self) -> str | None: ...

    @property
    def failure(self) -> dict | None: ...

    def add_diagnostic(self, entry: dict) -> None: ...


@dataclasses.dataclass(frozen=True)
class RunContext:
    """One launch, as the adapter is handed it.

    ``request`` is the request with its defaults and ``document`` the JSON as it was read, which every result
    echoes; ``request_path`` and ``request_sha256`` are the file and the digest of its bytes. ``run_id`` is
    new for every launch. ``engine_argv`` is what follows the separator of the command line. ``environ`` is
    the environment of the process, which an adapter may change for the engine it builds, and ``environment``
    the record of it that every result carries (``selfbench_contract.environment_record``), taken before
    the adapter changed anything. ``started_at`` is a reading of ``clock`` taken when the process started,
    from which the time budget counts, and ``started_at_utc`` the wall-clock time of that moment as a
    result writes it.

    ``checks`` is the list of the rows of ``checks[]`` that the adapter makes before the engine exists; it
    is read when a result is built, and the rows the driver makes from the facts follow them. ``run`` is the
    run of the launch. ``say`` prints one line of the launch and raises no ``Exception``. ``stops`` is the
    driver's handling of the stop signals.
    """

    request: Mapping[str, Any]
    document: Mapping[str, Any]
    request_path: str
    request_sha256: str
    run_id: str
    engine_argv: Sequence[str]
    environ: MutableMapping[str, str]
    environment: Mapping[str, Any]
    started_at: float
    started_at_utc: str
    clock: Callable[[], float]
    sleep: Callable[[float], object]
    checks: list
    run: RunView
    say: Callable[[str], None]
    stops: Stops


class Stop(Protocol):
    """The time budget of the run, as ``EngineSession.run`` asks about it."""

    def deadline_passed(self) -> bool:
        """Whether the time budget has ended.

        A session that sends the points itself asks once before each point: before the first one and between
        two points. A point that has started is finished. On true the sweep ends and sends nothing more; the
        result is then partial, and complete when no point was left. The run is marked as out of time before
        this returns true, so a failure the session raises afterwards says that the time budget had passed.

        A session whose engine runs the sweep by itself has the engine count the budget of the request
        (``run.time_budget_seconds``) from ``RunContext.started_at`` on ``RunContext.clock``, and asks here
        once, when the engine reports that the budget ended its sweep. Only a run that was asked and
        answered true is written as partial.
        """
        ...


class Sink(Protocol):
    """Where ``EngineSession.run`` puts the outcome of each point."""

    def begin(self, point: Mapping[str, Any]) -> None:
        """The point that is staged from now on. A failure raised before its outcome names it."""
        ...

    def completed(self, measurement: Mapping[str, Any]) -> None:
        """One measured point: ``{"point", "state", "state_method", "rank_fpms"}``, with the step record of
        every rank under its rank number in ``rank_fpms`` (``selfbench_artifact.build_rank_result``).

        Nothing is checked here. A measurement of another shape is found when the result is built, after the
        sweep, and the failed result then keeps no row: a session that makes its own step records holds
        them to the contract before it hands them over.
        """
        ...

    def skipped(self, skipped: Mapping[str, Any]) -> None:
        """One point that was left out with a reason: an entry of ``skipped_points[]`` of the result,
        ``{"point", "reason"}`` and optionally ``detail`` and the pair ``state`` and ``state_method``. Only
        a run whose request says ``measurement.on_point_failure: skip`` has any."""
        ...


# ---------------------------------------------------------------------------------------------------------------
# What a backend brings
# ---------------------------------------------------------------------------------------------------------------


class EngineSession(Protocol):
    """One engine that was started, and the run on it."""

    def prepare(self) -> None:
        """Do what needs the engine and can fail, before the clock of the run starts.

        ``EngineAdapter.open`` returns as soon as the engine exists, so that an engine is never lost to a
        failure: whatever fails here is recorded, and the driver still ends the engine.
        """
        ...

    def read_facts(self) -> None:
        """Read what the engine resolved. After it ``engine()`` returns the block."""
        ...

    def engine(self) -> Mapping[str, Any] | None:
        """The ``engine`` block for the state now, without ``layout.dp_rank``, or None while the facts are
        not read. It is asked for every result that is built, also after ``close``, so it may grow with the
        run."""
        ...

    def plan_points(self) -> Mapping[str, Any]:
        """Plan the points: what ``rules.grid`` returns for the inputs of this run, ``points`` among it."""
        ...

    def note_plan(self) -> None:
        """Say what there is to say about the planned points.

        It is called once the ``grid`` block is kept, before a missing phase rejects the run, and once more
        at the end, before the outcome is printed. The call at the end is made for every launch that has a
        session, also when the run ended before its points were planned. An exception of the first call
        fails the run like any other; one of the second call is dropped.
        """
        ...

    def settle_protocol(self) -> None:
        """Settle how the points are measured, and refuse what cannot be. After it ``protocol()`` returns
        the block the points are measured under."""
        ...

    def protocol(self) -> Mapping[str, Any] | None:
        """The ``protocol`` block for the state now, or None while the points are not planned. It is asked
        for every result that is built, also after ``close``."""
        ...

    def run(self, points: Sequence[Mapping[str, Any]], sink: Sink, stop: Stop) -> None:
        """Measure the points and hand each outcome to ``sink``.

        ``points`` are the point dicts ``plan_points`` returned. ``stop.deadline_passed()`` says whether the
        time budget has ended, and the sweep ends when it says true (``Stop``).
        """
        ...

    def prepare_stop(self) -> None:
        """The run was told to stop: keep the engine from ending this process while the result files are
        written. It must not wait for the engine."""
        ...

    def close(self) -> None:
        """End the engine. What it raises is printed, and written into ``diagnostics[]`` when the run ended
        by itself."""
        ...


class EngineAdapter(Protocol):
    """One backend in the pod.

    ``name`` is the backend's name, ``target.backend`` of the requests it serves. ``title`` is how a message
    names the engine. ``log_name`` stands in front of every line the launch prints. ``usage`` is the one
    form of the command line, which begins with ``--request <request file> --``. ``rules`` is the backend's
    ``selfbench_contract.BackendRules``. ``producer`` is the ``producer`` block of every result.
    """

    name: str
    title: str
    log_name: str
    usage: str
    rules: Any
    producer: Mapping[str, Any]

    def request_problem(self, context: RunContext) -> str | None:
        """Why the request cannot be run, beyond what the capability table says, or None. No engine is
        touched. Such a request is answered with a failed result."""
        ...

    def run_note(self, context: RunContext) -> str:
        """What the adapter adds to the end of the run line, or an empty text."""
        ...

    def preflight(self, context: RunContext) -> None:
        """Decide what can be decided without an engine."""
        ...

    def open(self, context: RunContext) -> EngineSession:
        """Start the engine and return its session. Nothing may fail between the start and the return."""
        ...

    def check_rows(
        self, measurements: Sequence[Mapping[str, Any]], ranks: int, failure: Mapping[str, Any] | None
    ) -> None:
        """Hold the rows of a result to the backend's own rules, beyond what the contract holds.

        Every build of a result calls it before the rows are made (``selfbench_artifact.build_rank_result``):
        with the measured points so far, as ``Sink.completed`` was handed them, the number of ranks, and the
        failure of the run, ``{"point", "reason", "detail", "engine_message"}``, or None. It raises
        ``TypeError`` or ``ValueError`` for a row or a failed point that it refuses; the run then fails with
        the reason ``internal_error`` and its result keeps no row. A backend without rules of its own
        returns.
        """
        ...


class StepwiseEngine(Protocol):
    """An engine that is sent one call at a time (``selfbench_driver.engine_call``)."""

    def generate(self, prompts: Sequence[Any], request_ids: Sequence[str], output_tokens: int) -> Sequence[Any]:
        """Send one batch call and return one response per request."""
        ...

    def stop_requested(self) -> bool:
        """Whether the run was told to stop. It is asked after every ``generate``, also after one that
        raised."""
        ...
