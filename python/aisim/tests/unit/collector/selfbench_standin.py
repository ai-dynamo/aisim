# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A backend of the self-benchmark that exists in the tests alone, written the way a new backend is written.

No engine and no GPU are involved. The backend is ``standin``. Its pod side is an adapter for the shared driver
(``runtime/selfbench_driver.py``), and its host side holds the three members that the validation of a collected
cell asks of a backend (``selfbench_host.validate_collection``). The module uses the names without a leading
underscore of the shared modules and changes none of them; ``test_fpm_selfbench_standin.py`` holds both.

The engine has another shape than one that is sent one call at a time:

- It runs the whole sweep by itself. ``open`` starts it. It plans the points with the rules of the backend and
  measures them, and every rank reports its own outcome of every point. ``run`` of the session sends nothing: it
  waits for the reports and hands them to the sink.
- Its ranks resolve limits of their own, and the run goes by the smallest of each
  (``engine.limits.scope`` is ``common_minimum``).
- A request with ``workload.imbalanced`` gets points whose requests differ (``partition`` and ``rows``).
- It computes no cached state: the state of every point that has one is ``synthetic``.
- Every sample has two times, the wall time and the GPU time.
- A request with a power window gets a power block on every step record.
- It counts its points: the step record of a rank carries the id of the point it measured, and the backend
  holds every row to that (``Adapter.check_rows``).
- One request ends it (``close``), also in the middle of a sweep.

Every time, every energy and every limit here is FAKE: typed in or computed from the sizes of a point, and
never measured.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from collector.fpm_forward.runtime import selfbench_adapter as adapters
from collector.fpm_forward.runtime import selfbench_contract as contract

BACKEND = "standin"
TITLE = "StandIn"
PRODUCER = {"name": "standin-launcher", "version": 1, "backend": BACKEND, "variant": None}

# The backend's own reasons, written ``<backend>:<word>`` as the contract asks.
REASON_RANK_GRID = f"{BACKEND}{contract.BACKEND_REASON_SEPARATOR}rank_grid_mismatch"
REASON_ENGINE_ENDED = f"{BACKEND}{contract.BACKEND_REASON_SEPARATOR}engine_ended_early"
REASON_POINT_FAILED = f"{BACKEND}{contract.BACKEND_REASON_SEPARATOR}point_failed"

# FAKE: what a rank resolves unless a test says otherwise.
DEFAULT_LIMITS = {
    "max_num_batched_tokens": 4096,
    "max_num_seqs": 8,
    "context_length": 2048,
    "max_kv_tokens": 100000,
    "kv_block_tokens": 16,
}
# The limits a request can ask for, which are the limits the grid is planned from.
PLANNED_LIMITS = ("max_num_batched_tokens", "max_num_seqs", "context_length")
# FAKE: the dtype the engine stores its KV cache in, by the KV-cache label of a request.
STORED_DTYPES = {"bf16": "bfloat16", "bfloat16": "bfloat16", "fp8": "fp8_e4m3"}

# The grid: the batch sizes that are tried, and the tokens of one request of a point.
BATCH_SIZES = (1, 2, 4, 8)
NEW_TOKENS = 64
CACHED_TOKENS = 128
CONTEXT_TOKENS = 256
# The new tokens of every request but the first of a point whose requests differ.
UNEVEN_LOW_TOKENS = 16

# How a point is measured: the samples of a point, and which of them its one value is taken from.
STEP_NUMBERS = {
    contract.PHASE_PREFILL: {"raw_samples": 3, "kept_indices": [0, 1, 2], "method": contract.ESTIMATE_UPPER_MEDIAN},
    contract.PHASE_DECODE: {"raw_samples": 4, "kept_indices": [1, 2, 3], "method": contract.ESTIMATE_UPPER_MEDIAN},
}
SAMPLE_BASIS = "engine_step"
STATE_METHOD = "fabricated"
# FAKE: the GPU time of a sample as a share of its wall time.
GPU_SHARE = 0.9
# FAKE: the power window of a point, as a multiple of the window the request asks for, its steps, and the power
# every GPU draws.
POWER_WINDOW_FACTOR = 1.25
POWER_WINDOW_STEPS = 12
POWER_WATTS = 350.0
POWER_UNAVAILABLE_REASON = "window_too_short"

# What the engine says at the end of its sweep.
END_COMPLETE = "complete"
END_TIME_BUDGET = "time_budget"
# FAKE: what a miscounted point adds to the count of its step records.
MISCOUNT = 1000

# How often a session that waits for the engine looks whether a stop signal arrived, and how long it waits for
# one report on the clock of the machine before it gives the engine up.
POLL_SECONDS = 0.01
WAIT_LIMIT_SECONDS = 60.0


# ---------------------------------------------------------------------------------------------------------------
# The rules: standard library and the contract module only, as the rules of a backend are staged into the pod
# ---------------------------------------------------------------------------------------------------------------


def common_minimum(rank_limits: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The limits a run of several ranks goes by: the smallest value of each over the ranks."""
    return {key: min(limits[key] for limits in rank_limits) for key in DEFAULT_LIMITS}


def grid_inputs(request: Mapping[str, Any], limits: Mapping[str, Any]) -> dict[str, Any]:
    """The inputs of the grid function for ``request`` on ranks that resolve ``limits``."""
    return {
        "phases": list(request["workload"]["phases"]),
        "imbalanced": request["workload"]["imbalanced"],
        "limits": {key: limits[key] for key in PLANNED_LIMITS},
    }


def _point(phase: str, batch: int, new_tokens: int, kv_tokens: int) -> dict[str, Any]:
    return {
        "point_type": phase,
        "benchmark_id": 0,
        "batch_size": batch,
        "total_prefill_tokens": new_tokens,
        "total_kv_read_tokens": kv_tokens,
        "sample_reasons": ["grid"],
    }


def _uneven(point: dict[str, Any]) -> dict[str, Any]:
    """The twin of a prefill point with the same totals, whose first request holds most of the new tokens."""
    batch, total = point["batch_size"], point["total_prefill_tokens"]
    high = total - (batch - 1) * UNEVEN_LOW_TOKENS
    twin = copy.deepcopy(point)
    twin["partition"] = {"long_requests": 1, "share_of_new_tokens": high / total}
    twin["rows"] = [[high, 0]] + [[UNEVEN_LOW_TOKENS, 0] for _ in range(batch - 1)]
    return twin


class StandInRules(contract.BackendRules):
    """The rules of the backend ``standin``."""

    backend = BACKEND
    name = "standin-grid"
    version = 1
    environment_prefixes = ("STANDIN_",)
    measurement_env = ("STANDIN_GRAPHS",)

    def capabilities(self, backend_version: str | None = None) -> dict[str, Any]:
        synthetic_only = {
            "values": [contract.AUTO, contract.STATE_SYNTHETIC],
            "message": "StandIn computes no cached state; {field} = {value} cannot be asked for",
        }
        return {
            "backend": BACKEND,
            "fields": {
                "workload.points.source": {"values": [contract.POINTS_GENERATED]},
                "content.source": {"values": [contract.AUTO, contract.CONTENT_SEEDED_TOKEN_IDS]},
                "state.prefill_prefix": synthetic_only,
                "state.decode_context": synthetic_only,
            },
        }

    def fact_checks(self, request: dict[str, Any], engine: dict[str, Any]) -> list[dict[str, Any]]:
        label = request["engine"]["kv_cache_dtype"]
        stored = engine["kv_cache"]["stored_dtype"]
        row = {"rule": "kv_cache_dtype", "verdict": contract.VERDICT_PASS, "requested": label, "resolved": stored}
        if stored != STORED_DTYPES.get(label):
            row["verdict"] = contract.VERDICT_FAIL
            row["detail"] = f"the engine stores its KV cache as {stored}, and the label {label} stands for another"
        rows = [row]
        for key in PLANNED_LIMITS:
            asked, found = request["engine"]["limits"][key], engine["limits"][key]
            if asked is None:
                continue
            row = {"rule": key, "verdict": contract.VERDICT_PASS, "requested": asked, "resolved": found}
            if found < asked:
                row["verdict"] = contract.VERDICT_ADJUSTED
                row["detail"] = "the smallest value over the ranks"
            elif found > asked:
                row["verdict"] = contract.VERDICT_FAIL
                row["detail"] = "the engine resolved a larger limit than the request asks for"
            rows.append(row)
        return rows

    def grid(self, inputs: dict[str, Any]) -> dict[str, Any]:
        try:
            phases, imbalanced, limits = list(inputs["phases"]), inputs["imbalanced"], dict(inputs["limits"])
            sizes = {key: limits[key] for key in PLANNED_LIMITS}
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"the inputs name no grid: {type(error).__name__}: {error}") from error
        if type(imbalanced) is not bool or any(type(size) is not int or size < 1 for size in sizes.values()):
            raise ValueError("the inputs name no grid: imbalanced is a bool and every limit a whole number above 0")
        if any(phase not in contract.PHASES for phase in phases):
            raise ValueError(f"the inputs name no grid: the phases are {phases!r}")
        points: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        missing: list[str] = []
        for phase in phases:
            planned = self._phase_points(phase, sizes, imbalanced)
            if not planned:
                missing.append(phase)
            points.extend(planned)
            too_large = [batch for batch in BATCH_SIZES if batch > sizes["max_num_seqs"]]
            if too_large:
                excluded.append(
                    {
                        "phase": phase,
                        "reason": contract.EXCLUSION_ABOVE_ENGINE_LIMIT,
                        "count": len(too_large),
                        "bounds": {"batch_size": [too_large[0], too_large[-1]]},
                    }
                )
        for number, point in enumerate(points, start=1):
            point["benchmark_id"] = number
        text = json.dumps(points, sort_keys=True, allow_nan=False)
        return {
            "points": points,
            "digest": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "source": contract.POINTS_GENERATED,
            "rules": {"name": self.name, "version": self.version},
            "inputs": {"phases": phases, "imbalanced": imbalanced, "limits": sizes},
            "expected_points": len(points),
            "missing_phases": missing,
            "excluded": excluded,
        }

    @staticmethod
    def _phase_points(phase: str, sizes: dict[str, int], imbalanced: bool) -> list[dict[str, Any]]:
        points = []
        for batch in BATCH_SIZES:
            if batch > sizes["max_num_seqs"]:
                continue
            if phase == contract.PHASE_DECODE:
                if sizes["context_length"] >= CONTEXT_TOKENS:
                    points.append(_point(phase, batch, 0, batch * CONTEXT_TOKENS))
                continue
            if batch * NEW_TOKENS > sizes["max_num_batched_tokens"]:
                continue
            uniform = _point(phase, batch, batch * NEW_TOKENS, 0)
            points.append(uniform)
            if sizes["context_length"] >= NEW_TOKENS + CACHED_TOKENS:
                points.append(_point(phase, batch, batch * NEW_TOKENS, batch * CACHED_TOKENS))
            if imbalanced and batch > 1:
                points.append(_uneven(uniform))
        return points

    def engine_variable_refusal(self, name: str, value: str, facts: dict[str, Any]) -> str | None:
        if name == "STANDIN_GRAPHS" and value != "on":
            return f"{name}={value} takes the graphs of the engine away, with which every point is measured"
        return None

    def step_numbers(self, phase: str, request: dict[str, Any]) -> dict[str, Any] | None:
        return copy.deepcopy(STEP_NUMBERS[phase])

    def validate_native(self, native: dict[str, Any]) -> None:
        if not isinstance(native.get("ranks"), list) or not native["ranks"]:
            raise ValueError("ranks is required: what each rank resolved, in rank order")


RULES = StandInRules()


# ---------------------------------------------------------------------------------------------------------------
# The engine that does not exist
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Script:
    """What the FAKE engine of one launch resolves and does. A test types it in.

    ``rank_limits`` holds the limits of each rank, in rank order; without it every rank resolves
    ``DEFAULT_LIMITS``. ``stored_dtype`` is the dtype the engine stores its KV cache in; without it, the one
    of the label of the request. ``failing`` maps the id of a point that cannot be measured to its reason and
    its detail. ``other_grid_rank`` is a rank that plans from its own limits and not from the smallest ones.
    ``power_unavailable`` holds the ids of the points whose power window cannot be measured.
    ``miscounted`` holds the ids of the points whose step records carry another count than the id of the
    point. ``before_point`` is called in the engine, with the point and the engine, before a point is
    measured. ``on_event`` is called in the launch, with the name of a member of the adapter or of the
    session, each time one is called and after its entry of ``events`` was made.

    ``events`` is filled in by the launch: the members of the adapter and of the session in the order they
    were called. ``close`` is recorded with the result files that were there when it was called.
    """

    rank_limits: list[dict[str, Any]] | None = None
    stored_dtype: str | None = None
    failing: dict[int, tuple[str, str]] = dataclasses.field(default_factory=dict)
    other_grid_rank: int | None = None
    power_unavailable: tuple[int, ...] = ()
    miscounted: tuple[int, ...] = ()
    before_point: Callable[[dict[str, Any], Engine], None] | None = None
    on_event: Callable[[str], None] | None = None
    events: list[Any] = dataclasses.field(default_factory=list)

    def note(self, event: Any) -> None:
        """Record that a member was called: ``event`` is its name, or its name with what it found."""
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event if isinstance(event, str) else event[0])


def timing(request: Mapping[str, Any]) -> dict[str, Any]:
    """``protocol.timing`` of a run of ``request``: both times are on every sample, and the clock of the request
    says which one a row publishes. A request that leaves the clock to the backend gets the GPU clock."""
    requested = request["measurement"]["clock"]
    on_gpu = requested != contract.CLOCK_HOST
    return {
        "metric": contract.METRIC_GPU_TIME if on_gpu else contract.METRIC_WALL_TIME,
        "clock": contract.CLOCK_GPU if on_gpu else contract.CLOCK_HOST,
        "requested": requested,
        "status": contract.TIMING_COMPLETE,
        "reason": None,
    }


def staged_point(point: Mapping[str, Any]) -> tuple[dict[str, Any], str, str | None]:
    """A planned point as the engine stages it, with its state and the method of the state.

    A point with cached state gets the stamp of a fabricated state of its type. A prefill point without
    cached tokens has no state.
    """
    staged = copy.deepcopy(dict(point))
    phase = staged["point_type"]
    if phase == contract.PHASE_PREFILL and staged["total_kv_read_tokens"] == 0:
        return staged, contract.STATE_NOT_APPLICABLE, None
    staged["sample_reasons"].append(contract.SYNTHETIC_STATE_STAMPS[phase])
    return staged, contract.STATE_SYNTHETIC, STATE_METHOD


def fake_seconds(point: Mapping[str, Any], rank: int, index: int) -> float:
    """FAKE: the wall time of sample ``index`` of ``point`` on ``rank``. The first sample is the slowest."""
    size = point["batch_size"] * 0.002 + (point["total_prefill_tokens"] + point["total_kv_read_tokens"]) * 0.00001
    return size * (3.0 if index == 0 else 1.0 + 0.01 * index) + 0.0001 * rank


def power_block(point: Mapping[str, Any], gpu_uuid: str, window: float, wall_time: float, measured: bool) -> dict:
    """FAKE: the power block of one step record for a request that asks for a window of ``window`` seconds."""
    if not measured:
        return {
            "status": contract.POWER_UNAVAILABLE,
            "unavailable_reason": POWER_UNAVAILABLE_REASON,
            "gpu_energy": [],
            "window_s": None,
            "window_iterations": None,
            "kv_drift_tokens": None,
            "step_wall_times_s": None,
        }
    length = window * POWER_WINDOW_FACTOR
    decode = point["point_type"] == contract.PHASE_DECODE
    return {
        "status": contract.POWER_MEASURED,
        "unavailable_reason": None,
        "gpu_energy": [{"gpu_uuid": gpu_uuid, "energy_wms": POWER_WATTS * length * 1000.0}],
        "window_s": length,
        "window_iterations": POWER_WINDOW_STEPS,
        "kv_drift_tokens": POWER_WINDOW_STEPS * point["batch_size"] if decode else 0,
        "step_wall_times_s": [wall_time] * POWER_WINDOW_STEPS,
    }


def step_record(
    point: Mapping[str, Any], rank: int, request: Mapping[str, Any], gpu_uuid: str, power_measured: bool = True
) -> dict[str, Any]:
    """FAKE: the step record of ``rank`` for the staged ``point`` of a run of ``request``."""
    numbers = STEP_NUMBERS[point["point_type"]]
    samples = []
    for index in range(numbers["raw_samples"]):
        wall = fake_seconds(point, rank, index)
        samples.append(
            {
                "index": index,
                "wall_time": wall,
                "gpu_time": wall * GPU_SHARE,
                "basis": SAMPLE_BASIS,
                "start": None,
                "end": None,
                "graph": None,
            }
        )
    kept, method = numbers["kept_indices"], numbers["method"]
    record: dict[str, Any] = {
        "counter_id": point["benchmark_id"],
        "dp_rank": rank,
        "scheduled_requests": contract.expected_scheduled_requests(dict(point)),
    }
    for name in contract.TIMING_METRICS:
        record[name] = contract.estimate_value(method, [samples[index][name] for index in kept])
    published = timing(request)["metric"]
    record["estimate"] = {
        "method": method,
        "sample_indices": list(kept),
        "spread": contract.estimate_spread([samples[index][published] for index in kept], record[published]),
        "repeats": 0,
    }
    record["samples"] = samples
    window = request["measurement"]["power_window_seconds"]
    if window is not None:
        record["power"] = power_block(point, gpu_uuid, window, record[contract.METRIC_WALL_TIME], power_measured)
    return record


class Engine:
    """The FAKE engine: one thread that plans and runs the whole sweep, and one queue of reports for each rank.

    ``request`` is the request with its defaults. ``clock`` and ``started_at`` are the clock of the launch and
    its reading at the start of the launch: the engine ends its sweep by itself when the time budget of the
    request has passed on that clock. ``sleep`` is the sleep of the launch, on which the FAKE time of a
    point passes.

    FAKE: the build of an engine takes far longer than a launch needs to reach its first wait for the engine.
    This one holds its build until the session waits for it (``awaited``), so that no test depends on which
    of the two threads runs first.
    """

    def __init__(
        self,
        request: Mapping[str, Any],
        script: Script,
        clock: Callable[[], float],
        sleep: Callable[[float], object],
        started_at: float,
    ) -> None:
        self._request = request
        self._script = script
        self._clock = clock
        self._sleep = sleep
        self._started_at = started_at
        self._ranks = request["target"]["layout"]["dp"]
        self.reports: list[queue.Queue] = [queue.Queue() for _ in range(self._ranks)]
        self.awaited = threading.Event()
        # The points whose outcome every rank has reported, and those whose outcome the session has handed
        # on. The session counts the second.
        self._reported = 0
        self.handed_on = 0
        self._end = threading.Event()
        self._thread = threading.Thread(target=self._serve, name="standin-engine", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def request_end(self) -> None:
        """The one request that ends the engine, wherever it is in its sweep."""
        self._end.set()
        self.awaited.set()
        self._thread.join(WAIT_LIMIT_SECONDS)
        if self._thread.is_alive():
            raise RuntimeError(f"{TITLE} did not end within {WAIT_LIMIT_SECONDS} seconds of the request to end")

    def wait_for_end(self) -> None:
        """Block the engine until it is asked to end: for a ``before_point`` that stands for a long point."""
        self._end.wait()

    def wait_for_the_session(self) -> None:
        """Block the engine until the session has handed on the outcome of every point reported so far, or
        until the engine is asked to end: for a ``before_point`` that acts on a session that has caught up."""
        while self.handed_on < self._reported and not self._end.is_set():
            time.sleep(POLL_SECONDS)

    def gone(self) -> bool:
        return not self._thread.is_alive()

    def _report(self, rank: int, **report: Any) -> None:
        self.reports[rank].put(copy.deepcopy(report))

    def _report_all(self, **report: Any) -> None:
        for rank in range(self._ranks):
            self._report(rank, **report)

    def _serve(self) -> None:
        try:
            self._sweep()
        except Exception as error:
            self._report_all(kind="crashed", error=f"{type(error).__name__}: {error}")

    def _sweep(self) -> None:
        self.awaited.wait()
        if self._end.is_set():
            return
        request, script, ranks = self._request, self._script, self._ranks
        rank_limits = script.rank_limits or [DEFAULT_LIMITS] * ranks
        stored = script.stored_dtype or STORED_DTYPES.get(request["engine"]["kv_cache_dtype"])
        gpus = [f"GPU-FAKE-{rank}" for rank in range(ranks)]
        for rank in range(ranks):
            self._report(rank, kind="facts", limits=dict(rank_limits[rank]), stored_dtype=stored, gpu_uuid=gpus[rank])
        planned = RULES.grid(grid_inputs(request, common_minimum(rank_limits)))
        for rank in range(ranks):
            own = planned
            if rank == script.other_grid_rank:
                own = RULES.grid(grid_inputs(request, rank_limits[rank]))
            self._report(rank, kind="plan", inputs=own["inputs"], digest=own["digest"])
        skip = request["measurement"]["on_point_failure"] == contract.POINT_FAILURE_SKIP
        budget = request["run"]["time_budget_seconds"]
        for point in planned["points"]:
            if self._end.is_set():
                return
            if self._clock() - self._started_at >= budget:
                self._report_all(kind="end", why=END_TIME_BUDGET)
                return
            if script.before_point is not None:
                script.before_point(copy.deepcopy(point), self)
                if self._end.is_set():
                    return
            staged, state, method = staged_point(point)
            failure = script.failing.get(point["benchmark_id"])
            if failure is not None:
                self._report_all(
                    kind="skipped" if skip else "failed", point=staged, reason=failure[0], detail=failure[1]
                )
                if skip:
                    self._reported += 1
                    continue
                return
            powered = point["benchmark_id"] not in script.power_unavailable
            records = [step_record(staged, rank, request, gpus[rank], powered) for rank in range(ranks)]
            if point["benchmark_id"] in script.miscounted:
                for record in records:
                    record["counter_id"] += MISCOUNT
            # The ranks of a point run side by side, so the point takes as long as its slowest rank.
            self._sleep(max(sum(sample["wall_time"] for sample in record["samples"]) for record in records))
            for rank, record in enumerate(records):
                self._report(rank, kind="measured", point=staged, state=state, state_method=method, record=record)
            self._reported += 1
        # A budget that passed during the last point: the engine says so, and no point is left.
        passed = self._clock() - self._started_at >= budget
        self._report_all(kind="end", why=END_TIME_BUDGET if passed else END_COMPLETE)


# ---------------------------------------------------------------------------------------------------------------
# The pod side: the adapter and its session
# ---------------------------------------------------------------------------------------------------------------


def parse_engine_arguments(argv: Sequence[str]) -> dict[str, str]:
    """What the FAKE engine reads of its arguments: ``--model`` and ``--kv-cache-dtype``, each with a value.

    Any other word is refused with the engine's own message, as an engine refuses an argument it does not know.
    """
    known = {"--model": "model", "--kv-cache-dtype": "kv_cache_dtype"}
    found: dict[str, str] = {}
    words = list(argv)
    while words:
        word = words.pop(0)
        if word not in known or not words:
            raise adapters.Failure(
                contract.REASON_ENGINE_REFUSED,
                f"{TITLE} refused its arguments",
                f"{TITLE}: error: unrecognized arguments: {word}",
            )
        found[known[word]] = words.pop(0)
    return found


class Session:
    """One started FAKE engine, and the run on it (``selfbench_adapter.EngineSession``)."""

    def __init__(self, context: adapters.RunContext, script: Script, engine: Engine) -> None:
        self._context = context
        self._script = script
        self._engine = engine
        self._request = context.request
        self._ranks = context.request["target"]["layout"]["dp"]
        self._engine_block: dict[str, Any] | None = None
        self._planned: dict[str, Any] | None = None
        self._protocol: dict[str, Any] | None = None

    def _next(self, rank: int, kind: str | None = None) -> dict[str, Any]:
        """The next report of ``rank``. The wait is taken up again every ``POLL_SECONDS``, so that a stop
        signal that arrives meanwhile is raised here, in the thread that waits."""
        self._engine.awaited.set()
        given_up_at = time.monotonic() + WAIT_LIMIT_SECONDS
        while True:
            try:
                report = self._engine.reports[rank].get(timeout=POLL_SECONDS)
            except queue.Empty:
                if self._engine.gone() and self._engine.reports[rank].empty():
                    raise RuntimeError(f"{TITLE} ended and rank {rank} reported nothing more") from None
                if time.monotonic() > given_up_at:
                    raise RuntimeError(f"rank {rank} of {TITLE} reported nothing for {WAIT_LIMIT_SECONDS} s") from None
                continue
            if report["kind"] == "crashed":
                raise RuntimeError(f"{TITLE} crashed: {report['error']}")
            if kind is not None and report["kind"] != kind:
                raise RuntimeError(f"rank {rank} of {TITLE} reported {report['kind']!r} where {kind!r} was due")
            return report

    def prepare(self) -> None:
        # Nothing waits here: the engine is at its sweep from the start, and the time of a run counts from the
        # step after this one, so a wait for the engine belongs behind it.
        self._script.note("prepare")

    def read_facts(self) -> None:
        self._script.note("read_facts")
        facts = [self._next(rank, "facts") for rank in range(self._ranks)]
        request = self._request
        layout, model = request["target"]["layout"], request["target"]["model"]
        limits = common_minimum([rank["limits"] for rank in facts])
        self._engine_block = {
            "name": BACKEND,
            "version": request["target"]["backend_version"],
            "build": {"FAKE": "no engine was built"},
            "argv": list(self._context.engine_argv),
            "layout": {key: layout[key] for key in ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep")}
            | {"dp_size": layout["dp"]},
            "limits": limits | {"scope": "common_minimum" if self._ranks > 1 else "identical"},
            "graphs": {"decode_batch_sizes": None, "prefill_token_sizes": None, "resolution": "configured"},
            "kv_cache": {
                "dtype": request["engine"]["kv_cache_dtype"],
                "stored_dtype": facts[0]["stored_dtype"],
                "argument": None,
                "prefix_cache": request["engine"]["prefix_cache"],
            },
            "model": {
                "path": model["path"],
                "architectures": ["StandInForCausalLM"],
                "dtype": "bfloat16",
                "has_expert_layers": model["has_expert_layers"],
            },
            "host": {"gpu_model": "FAKE GPU", "gpu_count": layout["tp"] * layout["dp"], "torch": None, "cuda": None},
            # One block stands for every rank of a run, so what each rank resolved by itself is listed here.
            "native": {"ranks": [{"limits": rank["limits"], "gpu_uuid": rank["gpu_uuid"]} for rank in facts]},
        }

    def engine(self) -> Mapping[str, Any] | None:
        return self._engine_block

    def plan_points(self) -> Mapping[str, Any]:
        self._script.note("plan_points")
        plans = [self._next(rank, "plan") for rank in range(self._ranks)]
        for rank, plan in enumerate(plans):
            if plan["digest"] != plans[0]["digest"]:
                raise adapters.Failure(
                    REASON_RANK_GRID,
                    f"rank {rank} planned the grid {plan['digest']} and rank 0 the grid {plans[0]['digest']}",
                )
        # The engine planned. The grid function is pure, so the same inputs give its points here.
        planned = RULES.grid(plans[0]["inputs"])
        if planned["digest"] != plans[0]["digest"]:
            raise adapters.Failure(
                REASON_RANK_GRID,
                f"the ranks planned the grid {plans[0]['digest']}, and the rules plan {planned['digest']} "
                "from the inputs they report",
            )
        self._planned = planned
        return planned

    def note_plan(self) -> None:
        self._script.note("note_plan")
        if self._planned is not None:
            self._context.say(f"{self._planned['expected_points']} points, grid {self._planned['digest']}")

    def settle_protocol(self) -> None:
        self._script.note("settle_protocol")
        assert self._planned is not None
        request = self._request
        kinds = {"prefill_prefix": contract.PHASE_PREFILL, "decode_context": contract.PHASE_DECODE}
        state = {}
        for kind, phase in kinds.items():
            fabricated = any(
                point["point_type"] == phase and staged_point(point)[1] == contract.STATE_SYNTHETIC
                for point in self._planned["points"]
            )
            state[kind] = {
                "requested": request["state"][kind],
                "resolved": contract.STATE_SYNTHETIC if fabricated else None,
                "method": STATE_METHOD if fabricated else None,
                "reason": f"{TITLE} computes no cached state" if fabricated else None,
            }
        block: dict[str, Any] = {
            "content": {
                "source": contract.CONTENT_SEEDED_TOKEN_IDS,
                "seed": request["content"]["seed"],
                "identity": None,
                "token_range": [1000, 2000],
                "dataset": None,
            },
            "state": state,
            "timing": timing(request),
            "warmup": {"iterations": request["measurement"]["warmup_iterations"], "prompt_tokens": None},
            "ranks": {"alignment": "barrier" if self._ranks > 1 else None},
        }
        phases = request["workload"]["phases"]
        if contract.PHASE_PREFILL in phases:
            block["prefill"] = {"samples": STEP_NUMBERS[contract.PHASE_PREFILL]["raw_samples"], "basis": SAMPLE_BASIS}
        if contract.PHASE_DECODE in phases:
            numbers = STEP_NUMBERS[contract.PHASE_DECODE]
            block["decode"] = {
                "raw_steps": numbers["raw_samples"],
                "kept_steps": list(numbers["kept_indices"]),
                "reduction": numbers["method"],
                "basis": SAMPLE_BASIS,
            }
        self._protocol = block

    def protocol(self) -> Mapping[str, Any] | None:
        return self._protocol

    def run(self, points: Sequence[Mapping[str, Any]], sink: adapters.Sink, stop: adapters.Stop) -> None:
        self._script.note("run")
        for point in points:
            reports = [self._next(rank) for rank in range(self._ranks)]
            kinds = {report["kind"] for report in reports}
            if kinds == {"end"}:
                # The engine ended its sweep before this point. It counts the time budget on the clock of the
                # launch, so the run is asked once, here, whether the budget has ended; that marks it as out
                # of time.
                if reports[0]["why"] == END_TIME_BUDGET and stop.deadline_passed():
                    return
                raise adapters.Failure(
                    REASON_ENGINE_ENDED,
                    f"{TITLE} ended its sweep ({reports[0]['why']}) before benchmark_id={point['benchmark_id']}",
                    no_point=True,
                )
            sink.begin(point)
            ids = {report["point"]["benchmark_id"] for report in reports} if "point" in reports[0] else set()
            if len(kinds) != 1 or ids != {point["benchmark_id"]}:
                raise adapters.Failure(
                    REASON_ENGINE_ENDED,
                    f"the ranks reported {sorted(kinds)} of the points {sorted(ids)}",
                )
            first = reports[0]
            if kinds == {"failed"}:
                raise adapters.Failure(first["reason"], first["detail"])
            if kinds == {"skipped"}:
                sink.skipped({"point": first["point"], "reason": first["reason"], "detail": first["detail"]})
                self._engine.handed_on += 1
                continue
            sink.completed(
                {
                    "point": first["point"],
                    "state": first["state"],
                    "state_method": first["state_method"],
                    "rank_fpms": {rank: report["record"] for rank, report in enumerate(reports)},
                }
            )
            self._engine.handed_on += 1
        # Every point has its outcome. The engine says how its sweep ended; where it says that the budget
        # passed, the run is asked, as before a point, and stays complete: no point is left.
        ends = [self._next(rank, "end") for rank in range(self._ranks)]
        if ends[0]["why"] == END_TIME_BUDGET:
            stop.deadline_passed()

    def prepare_stop(self) -> None:
        # A thread cannot end the process, so there is nothing to keep the engine from.
        self._script.note("prepare_stop")

    def close(self) -> None:
        output_path = self._request["run"]["output_path"]
        names = contract.result_paths(output_path, self._ranks)
        written = [os.path.basename(path) for path in names["rank_paths"] if os.path.exists(path)]
        self._script.note(("close", written))
        self._engine.request_end()


class Adapter:
    """The backend ``standin`` in the pod (``selfbench_adapter.EngineAdapter``)."""

    name = BACKEND
    title = TITLE
    log_name = "standin-bench"
    usage = "usage: standin-bench --request <request file> -- <StandIn arguments>"
    rules = RULES
    producer = PRODUCER

    def __init__(self, script: Script | None = None) -> None:
        self.script = Script() if script is None else script

    def request_problem(self, context: adapters.RunContext) -> str | None:
        self.script.note("request_problem")
        request = context.request
        if request["workload"]["imbalanced"] and request["engine"]["limits"]["max_num_seqs"] == 1:
            return "workload.imbalanced asks for points of two requests and more, and engine.limits.max_num_seqs is 1"
        return None

    def run_note(self, context: adapters.RunContext) -> str:
        return f", {context.request['target']['layout']['dp']} rank(s)"

    def preflight(self, context: adapters.RunContext) -> None:
        self.script.note("preflight")
        facts = contract.request_facts(context.document)
        found = {name: context.environ[name] for name in self.rules.measurement_env if name in context.environ}
        for name, value in found.items():
            refusal = self.rules.engine_variable_refusal(name, value, facts)
            if refusal is not None:
                raise adapters.Failure(contract.REASON_UNDECLARED_ENVIRONMENT, refusal)
        context.checks.append(
            {
                "rule": "engine_variables",
                "verdict": contract.VERDICT_PASS,
                "requested": list(self.rules.measurement_env),
                "resolved": found,
            }
        )

    def open(self, context: adapters.RunContext) -> Session:
        self.script.note("open")
        # What the engine refuses of its arguments is raised before the engine exists.
        parse_engine_arguments(context.engine_argv)
        engine = Engine(context.request, self.script, context.clock, context.sleep, context.started_at)
        engine.start()
        return Session(context, self.script, engine)

    def check_rows(
        self, measurements: Sequence[Mapping[str, Any]], ranks: int, failure: Mapping[str, Any] | None
    ) -> None:
        # The engine counts its points, so the step record of a rank carries the id of its point.
        for measurement in measurements:
            point = measurement["point"]
            for rank in range(ranks):
                counted = measurement["rank_fpms"][rank]["counter_id"]
                if counted != point["benchmark_id"]:
                    raise ValueError(
                        f"benchmark_id={point['benchmark_id']}: the step record of rank {rank} counts {counted}"
                    )


# ---------------------------------------------------------------------------------------------------------------
# The host side
# ---------------------------------------------------------------------------------------------------------------


class HostBackend:
    """What the validation of a collected cell asks of a backend, for the backend ``standin``: its name, its
    rules and its evidence check. ``evidence`` keeps what the check was handed."""

    name = BACKEND
    rules = RULES

    def __init__(self) -> None:
        self.evidence: list[Any] = []

    def validate_evidence(self, evidence: Any, cell: Any, plan: Any = None) -> None:
        self.evidence.append(evidence)
        for rank, result in enumerate(evidence.rank_results):
            reported = len(result["engine"]["native"]["ranks"])
            if reported != cell.topology.dp:
                raise ValueError(
                    f"rank result {rank} lists what {reported} ranks resolved, and the cell has {cell.topology.dp}"
                )
