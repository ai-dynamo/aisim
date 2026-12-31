# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The names of the rank files and of the merged file follow ai-dynamo/dynamo (Apache-2.0,
# https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/
# worker_factory.py at b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""Result files of the self-benchmark that every backend writes the same way: names, the failure line, the write.

This module runs inside the pod, where AISim is not installed: standard library only. It imports the contract
module ``selfbench_contract``, by its bare name in the pod and as a module of this package on the collector host.

    rank_output_path, merged_output_path   the names of the result files of a run
    failure_text                           the one line that says why a run failed
    validate_point                         a point dict a result may hold
    build_rank_result                      the result of one rank, checked by the contract validator
    build_merged_result, write_results     the merged file of the ranks of one node, and the write of all files
    serialize                              the text of a result file
    atomic_write_text, atomic_write_json   a file that is whole or absent

The functions that build a result take the rules of the backend (``selfbench_contract.BackendRules``) and its
``producer`` block as arguments. This module names no backend.

No upstream function or block of source is copied. What follows Dynamo is named in the header of this file and
recorded in THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import secrets
from collections.abc import Callable
from typing import Any

if __package__:
    # On the collector host this file is a module of a package, and so are the modules beside it.
    from . import selfbench_contract as contract
else:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import selfbench_contract as contract


STATUS_COMPLETE = contract.STATUS_COMPLETE
STATUS_PARTIAL = contract.STATUS_PARTIAL
STATUS_FAILED = contract.STATUS_FAILED
STOP_REASON_TIMEOUT = contract.STOP_REASON_TIMEOUT
STOP_REASON_SIGNAL = contract.STOP_REASON_SIGNAL

PREFILL = contract.PHASE_PREFILL
DECODE = contract.PHASE_DECODE

# The kind of the diagnostics[] entry that records the point a run failed on: ``{"kind", "point"}``.
DIAGNOSTIC_FAILED_POINT = "failed_point"

_FAILURE_KEYS = ("point", "reason", "detail", "engine_message")
_MEASUREMENT_KEYS = ("point", "state", "state_method", "rank_fpms")
_SKIPPED_KEYS = ("point", "reason")
_POINT_INT_KEYS = ("benchmark_id", "total_prefill_tokens", "total_kv_read_tokens", "batch_size")
_POINT_KEYS = ("point_type", *_POINT_INT_KEYS, "sample_reasons")
# The keys of a point that say where it lies. Two measured points of one run differ in at least one of them
# or in a key beside the ones of ``_POINT_KEYS``.
_COORDINATE_KEYS = ("point_type", "batch_size", "total_prefill_tokens", "total_kv_read_tokens")


# ---------------------------------------------------------------------------------------------------------------
# Input checks. Nothing here repairs or coerces: a wrong input is a producer bug and raises.
# ---------------------------------------------------------------------------------------------------------------


def _require_int(value: Any, name: str, *, minimum: int) -> int:
    if type(value) is not int:  # rejects bool, float and numeric strings
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def require_text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {value!r}")
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


def require_sequence(value: Any, name: str) -> list[Any]:
    if not isinstance(value, (list, tuple)):  # a str or a dict would iterate, but is never what is meant
        raise TypeError(f"{name} must be a list or tuple, got {type(value).__name__}")
    return list(value)


def require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dict, got {type(value).__name__}")
    for key in value:
        if not isinstance(key, str):
            raise TypeError(f"{name} keys must be str, got {key!r}")
    return value


def _require_str_keys(value: Any, name: str, ancestors: tuple[Any, ...] = ()) -> None:
    """Raise TypeError, naming the argument and the key, if a dict key at any depth of ``value`` is not a str.

    Dicts, lists and tuples are searched, which are the containers json writes. ``ancestors`` holds the
    containers the search is inside of: one that contains itself is not entered again, and the serialisation
    that follows this check in ``require_json`` reports the reference cycle.
    """
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f"{name} is not JSON data: dict keys must be str at every depth, got {key!r}")
        children: Any = value.values()
    elif isinstance(value, (list, tuple)):
        children = value
    else:
        return
    if any(value is ancestor for ancestor in ancestors):
        return
    for child in children:
        _require_str_keys(child, name, (*ancestors, value))


def require_json(value: Any, name: str) -> None:
    """Raise, naming the argument, unless ``value`` is strict JSON data in which every dict key is a str.

    Two rules:

    - Every dict key, at every depth, is a str (``_require_str_keys``; TypeError, naming the key). json would
      write an int, float, bool or None key as text, so the file would not read back equal to the payload,
      and ``{1: "a", "1": "b"}`` would be written as one JSON object with the key ``"1"`` twice.
    - The value can be written as strict JSON, with no NaN and no infinity (the TypeError or ValueError of
      the serialisation, with the argument's name in front).

    A tuple is accepted and is written as a JSON list, so it reads back as a list.

    The files are written only after the sweep (``write_results``), where a value that cannot be written
    loses the whole run with nothing on disk. Evidence is therefore serialised once, and thrown away, by the
    call that receives it, so the error surfaces at the point or the setting that produced the value.
    """
    _require_str_keys(value, name)
    try:
        serialize(value)  # the same serialisation as the write, so the two can never disagree
    except TypeError as error:
        raise TypeError(f"{name} is not JSON data: {error}") from error
    except ValueError as error:
        raise ValueError(f"{name} is not JSON data: {error}") from error


# ---------------------------------------------------------------------------------------------------------------
# Paths, the failure line and the point
# ---------------------------------------------------------------------------------------------------------------


def rank_output_path(output_path: str, dp_rank: int) -> str:
    """Result path of one attention-DP rank: the name ``selfbench_contract.result_paths`` gives that rank.

    Rank 0 writes the configured output path unchanged; rank ``r`` inserts ``_dp<r>`` before the suffix. A
    path that names no file raises ValueError there. A caller should call this for every rank at startup, so
    that a bad path fails before the sweep and not after it.
    """
    _require_int(dp_rank, "dp_rank", minimum=0)
    return contract.result_paths(output_path, 1, dp_rank)["rank_paths"][0]


def merged_output_path(first_rank_path: str) -> str:
    """Path of the merged file: the first local rank file's name with ``_merged`` before the suffix.

    The name ``selfbench_contract.result_paths`` gives the merged file of a node whose first rank file is
    ``first_rank_path``.
    """
    return contract.result_paths(first_rank_path, 1)["merged_path"]


def failure_text(failure: dict[str, Any]) -> str:
    """The one line that says why a run failed, as it stands in ``errors`` of the result.

    ``<reason>`` or ``<reason>: <detail>``, and for a failed point
    ``benchmark_id=<id>: benchmark point failed: `` in front of it.
    """
    text = failure["reason"] if failure["detail"] is None else f"{failure['reason']}: {failure['detail']}"
    if failure["point"] is None:
        return text
    return f"benchmark_id={failure['point']['benchmark_id']}: benchmark point failed: {text}"


def serialize(payload: Any) -> str:
    """JSON text of a payload. NaN and infinity raise instead of producing a file no strict reader accepts.

    The default ``ensure_ascii`` keeps the text pure ASCII: every character outside ASCII is written as an
    escape, a stray byte of an engine message or of a variable (which Python holds as a lone surrogate)
    included. The file then reads the same under UTF-8 and under the locale's default encoding, and the text
    is recorded as it was.
    """
    return json.dumps(payload, allow_nan=False)


def atomic_write_text(path: str, text: str) -> None:
    directory, name = os.path.split(path)
    if not name:
        raise ValueError(f"path must name a file, got {path!r}")
    # The leading dot and the ".tmp" ending keep the temporary out of every "benchmark*.json" sweep: AISim
    # parses each match as a rank result (native_artifact.py, _rank_artifacts; runner.py,
    # _runtime_timing_summary). The random token keeps a temporary left behind by a killed earlier process
    # with the same pid (pids repeat across container restarts) from colliding with this one.
    temporary = os.path.join(directory, f".{name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    created = False
    replaced = False
    try:
        with open(temporary, "x", encoding="utf-8") as handle:  # "x": never write into an existing file
            created = True
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        # The rename is atomic: a reader sees the old file or the complete new one. The gate treats a
        # missing file as "still running" and any readable one as final, so a half-written file must not exist.
        os.replace(temporary, path)
        replaced = True
    finally:
        if created and not replaced:  # remove only a temporary this call created
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)


def atomic_write_json(path: str | os.PathLike[str], payload: Any) -> None:
    """Write ``payload`` as JSON to ``path`` so that the file appears complete or not at all.

    The payload is serialised first, so a value that is not JSON (or NaN, infinity) raises before anything
    touches the disk. The parent directory must exist; it is not created here. The payload is not checked
    against the contract.
    """
    target = os.fspath(path)
    if not isinstance(target, str):
        raise TypeError(f"path must be a str path, got {path!r}")
    atomic_write_text(target, serialize(payload))


# ---------------------------------------------------------------------------------------------------------------
# The point
# ---------------------------------------------------------------------------------------------------------------


def validate_point(point: Any) -> None:
    """Raise unless ``point`` is a point dict a result may hold.

    These are the point rules of the contract validator (selfbench_contract.py, ``_check_point``). Checking
    again here names a producer bug at the point that has it, before a result is built around it.
    """
    if not isinstance(point, dict):
        raise TypeError(f"benchmark point must be a dict, got {type(point).__name__}")
    missing = [key for key in _POINT_KEYS if key not in point]
    if missing:
        raise ValueError(f"benchmark point lacks {missing}: {point!r}")
    phase = point["point_type"]
    if phase not in (PREFILL, DECODE):
        raise ValueError(f"benchmark point has unknown point_type {phase!r}")
    for key in _POINT_INT_KEYS:
        if type(point[key]) is not int:  # the validator rejects bool and float coordinates
            raise TypeError(f"benchmark point field {key!r} must be an int, got {point[key]!r}")
    batch = point["batch_size"]
    total_new = point["total_prefill_tokens"]
    total_kv = point["total_kv_read_tokens"]
    if point["benchmark_id"] < 1:
        raise ValueError(f"benchmark_id must be >= 1: {point!r}")
    if batch < 1:
        raise ValueError(f"batch_size must be >= 1: {point!r}")
    if phase == PREFILL:
        # Every prefill request computes at least one new token; cached tokens may be zero.
        if total_new < batch:
            raise ValueError(f"prefill point schedules fewer new tokens than requests: {point!r}")
        if total_kv < 0:
            raise ValueError(f"prefill point has negative cached tokens: {point!r}")
    else:
        # A decode step computes no prompt tokens, and every request reads at least one past token.
        if total_new != 0:
            raise ValueError(f"decode point carries prefill tokens: {point!r}")
        if total_kv < batch:
            raise ValueError(f"decode point reads fewer past tokens than requests: {point!r}")
    reasons = point["sample_reasons"]
    if not isinstance(reasons, list) or any(not isinstance(reason, str) for reason in reasons):
        raise TypeError(f"sample_reasons must be a list of str: {point!r}")


def _coordinate(point: dict[str, Any]) -> tuple[Any, ...]:
    """Where a point lies: its type and its three sizes, and after them every key the split of a point adds."""
    place = tuple(point[key] for key in _COORDINATE_KEYS)
    split = sorted(key for key in point if key not in _POINT_KEYS)
    if not split:
        return place
    return (*place, *(f"{key}={serialize(point[key])}" for key in split))


# ---------------------------------------------------------------------------------------------------------------
# Rank result
# ---------------------------------------------------------------------------------------------------------------


def _check_measurement(measurement: Any, *, position: int, ranks: int) -> None:
    """Hold one measurement to what the build of a result reads of it. The contract validator holds the rest."""
    label = f"measurements[{position}]"
    if not isinstance(measurement, dict):
        raise TypeError(f"{label} must be a dict, got {type(measurement).__name__}")
    missing = [key for key in _MEASUREMENT_KEYS if key not in measurement]
    if missing:
        raise ValueError(f"{label} lacks {missing}")
    validate_point(measurement["point"])
    rank_fpms = measurement["rank_fpms"]
    if not isinstance(rank_fpms, dict):
        raise TypeError(f"{label}: rank_fpms must be a dict, got {type(rank_fpms).__name__}")
    for rank in rank_fpms:
        _require_int(rank, f"{label}: rank_fpms key", minimum=0)
    # One step record per rank of the run, no more and no fewer: the merged file holds every rank's record.
    if set(rank_fpms) != set(range(ranks)):
        raise ValueError(f"{label}: rank_fpms has ranks {sorted(rank_fpms)}, expected {list(range(ranks))}")
    for rank, fpm in rank_fpms.items():
        if not isinstance(fpm, dict):
            raise TypeError(f"{label}: the step record of rank {rank} must be a dict, got {type(fpm).__name__}")
        if type(fpm.get("wall_time")) not in (float, int):
            raise TypeError(f"{label}: the step record of rank {rank} has no wall_time that is a number")


def _check_failure(failure: Any, taken: set[int]) -> dict[str, Any]:
    """Validate ``failure`` and return ``{"point", "reason", "detail", "engine_message"}`` with a copied point.

    ``taken`` are the ids of the points the run measured or skipped: the point a run failed on is none of them.
    """
    if not isinstance(failure, dict):
        raise TypeError(f"failure must be a dict, got {type(failure).__name__}")
    if set(failure) != set(_FAILURE_KEYS):
        raise ValueError(f"failure must have exactly the keys {list(_FAILURE_KEYS)}, got {sorted(failure, key=repr)}")
    require_text(failure["reason"], "failure reason")
    for key in ("detail", "engine_message"):
        if failure[key] is not None:
            require_text(failure[key], f"failure {key}")
    point = failure["point"]
    if point is not None:
        validate_point(point)
        if point["benchmark_id"] in taken:
            raise ValueError(
                f"the failed point has benchmark_id={point['benchmark_id']}, which the run measured or skipped"
            )
    return {**failure, "point": copy.deepcopy(point)}


def build_rank_result(
    *,
    rules: Any,
    producer: dict[str, Any],
    dp_rank: int,
    request: dict[str, Any],
    request_sha256: str,
    run_id: str,
    started_at: str,
    completed_at: str,
    elapsed_seconds: float,
    environment: dict[str, Any],
    checks: Any = (),
    engine: dict[str, Any] | None = None,
    protocol: dict[str, Any] | None = None,
    grid: dict[str, Any] | None = None,
    measurements: Any = (),
    skipped: Any = (),
    diagnostics: Any = (),
    stop_reason: str | None = None,
    failure: dict[str, Any] | None = None,
    check_rows: Callable[[list[Any], int, Any], None] | None = None,
) -> dict[str, Any]:
    """Build the result of one rank.

    Call it once per rank with the SAME arguments but ``dp_rank``: the rank results of one run differ only in
    the rank of their ``engine.layout`` and in the step record each row holds. The number of ranks is
    ``target.layout.dp`` of the request.

    rules, producer
        The rules of the backend (``selfbench_contract.BackendRules``), with which the result is validated,
        and the ``producer`` block of the result: ``{"name", "version", "backend", "variant"}``.
    request, request_sha256
        The request document as the pod read it, which is echoed whole, and the SHA-256 of the bytes of the
        request file.
    run_id, started_at, completed_at, elapsed_seconds
        The pod's own identifier of this launch, the two wall-clock times of the run as text, and the seconds
        the benchmark took. The time spent in the timed steps (``run.measured_seconds``) is summed here: over
        the points, the largest ``wall_time`` of the point over the ranks, by plain left-to-right addition in
        the order of ``measurements``. A sum above ``elapsed_seconds`` raises.
    environment
        The record of ``selfbench_contract.environment_record``.
    checks
        The rows of the facts check, in the order they were made.
    engine
        The ``engine`` block, or None for a run that failed before the engine's facts were read. Its
        ``layout`` holds the six sizes and ``dp_size``; ``dp_rank`` is set here.
    protocol
        The ``protocol`` block, or None. A result with points needs it.
    grid
        The ``grid`` block, or None for a run that failed before the grid existed. The dict the rule
        function ``grid`` returns may be handed over as it is: its ``points`` are left out.
    measurements
        The completed points, each ``{"point", "state", "state_method", "rank_fpms"}`` with one step record
        for every rank under its rank number. No two of them lie at the same place.
    skipped
        The points that were left out with a reason, as the entries of ``skipped_points[]``.
    diagnostics
        The ``diagnostics[]`` entries of the run. The entry of a failed point is added here.
    stop_reason
        None, ``"timeout"`` (the time budget ended the run) or ``"signal"`` (the run was told to stop).
    failure
        None, or ``{"point": point dict or None, "reason": word, "detail": text or None, "engine_message":
        text or None}`` for what ended the run. The id of a failed point goes in front of ``error.detail``.
    check_rows
        None, or a function that is called with the measurements as a list, the number of ranks and
        ``failure``, after the other arguments were checked and before the rows are: a producer's own rules
        for its rows, which raise for a row they refuse.

    Every argument is copied, and must be JSON data without NaN or infinity, with a str for every dict key at
    every depth; a tuple is accepted and is written as a list. The result is serialised once here, so a value
    that cannot be written raises at this call and not in ``write_results`` after the sweep.

    Status, in this order:
        1. ``failure`` given: ``failed``.
        2. ``stop_reason`` is ``"timeout"``: ``partial``.
        3. otherwise ``complete``. A stop reason ``"signal"`` without a failure raises: a stop fails the run.
    Whether the status fits what the result holds (a complete run measured or skipped every point of its
    grid, a partial one fewer, a failed result names a reason the contract knows, a stop reason goes with the
    reason ``stopped``, the fact rules find their rows in ``checks``) is decided by
    ``selfbench_contract.validate_result`` with ``rules``, which is run on the result before it is returned.
    Its refusal is raised as it is (ValueError); every other inconsistency is a producer bug and raises
    TypeError or ValueError.
    """
    _require_int(dp_rank, "dp_rank", minimum=0)
    require_text(run_id, "run_id")
    if stop_reason not in (None, STOP_REASON_TIMEOUT, STOP_REASON_SIGNAL):
        raise ValueError(
            f"stop_reason must be None, {STOP_REASON_TIMEOUT!r} or {STOP_REASON_SIGNAL!r}, got {stop_reason!r}"
        )
    if type(elapsed_seconds) not in (float, int):
        raise TypeError(f"elapsed_seconds must be a number, got {elapsed_seconds!r}")
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError(f"elapsed_seconds must be finite and >= 0, got {elapsed_seconds!r}")
    blocks = {"request": request, "environment": environment, "engine": engine, "protocol": protocol, "grid": grid}
    for name, block in blocks.items():
        if block is not None:
            require_json(require_mapping(block, name), name)
    check_rows_given = require_sequence(checks, "checks")
    require_json(check_rows_given, "checks")
    entries = require_sequence(diagnostics, "diagnostics")
    require_json(entries, "diagnostics")
    require_json(require_mapping(producer, "producer"), "producer")
    try:
        read = contract.read_request(request)
    except ValueError as error:
        raise ValueError(f"request: {error}") from error
    ranks = read["target"]["layout"]["dp"]
    if dp_rank >= ranks:
        raise ValueError(f"dp_rank {dp_rank} is outside the {ranks} ranks of the request")

    measured = require_sequence(measurements, "measurements")
    left_out = require_sequence(skipped, "skipped")
    if check_rows is not None:
        check_rows(measured, ranks, failure)
    coordinates: set[tuple[Any, ...]] = set()
    taken: set[int] = set()
    for position, measurement in enumerate(measured):
        _check_measurement(measurement, position=position, ranks=ranks)
        point = measurement["point"]
        # AISim publishes one row per physical coordinate and raises on a second sample of the same one
        # (native_artifact.py, select_native_measurements), after the whole run has been collected.
        coordinate = _coordinate(point)
        if coordinate in coordinates:
            raise ValueError(f"benchmark_id={point['benchmark_id']}: second measurement of coordinate {coordinate}")
        coordinates.add(coordinate)
        taken.add(point["benchmark_id"])
    for position, entry in enumerate(left_out):
        label = f"skipped[{position}]"
        require_json(require_mapping(entry, label), label)
        missing = [key for key in _SKIPPED_KEYS if key not in entry]
        if missing:
            raise ValueError(f"{label} lacks {missing}")
        validate_point(entry["point"])
        taken.add(entry["point"]["benchmark_id"])
    completed = len(measured)

    grid_block = None
    if grid is not None:
        grid_block = {key: copy.deepcopy(value) for key, value in grid.items() if key != "points"}
    expected_points = grid_block.get("expected_points", 0) if grid_block is not None else 0
    written_diagnostics = copy.deepcopy(entries)
    error: dict[str, Any] | None = None
    errors: list[str] = []
    if failure is not None:
        status = STATUS_FAILED
        failed = _check_failure(failure, taken)
        detail = failed["detail"]
        if failed["point"] is not None:
            place = f"benchmark_id={failed['point']['benchmark_id']}"
            detail = place if detail is None else f"{place}: {detail}"
            written_diagnostics.append({"kind": DIAGNOSTIC_FAILED_POINT, "point": failed["point"]})
        error = {"reason": failed["reason"], "detail": detail, "engine_message": failed["engine_message"]}
        errors = [failure_text(failed)]
    elif stop_reason == STOP_REASON_TIMEOUT:
        status = STATUS_PARTIAL
        # "error" stays None (the run did not fail). The gate prints "errors" when it refuses the file, so
        # the reason for the refusal is put there.
        done = f"{completed}" if not left_out else f"{completed} measured and {len(left_out)} skipped"
        errors = [f"the time budget ended the run after {done} of {expected_points} points"]
    elif stop_reason is not None:
        raise ValueError(f"the stop reason {stop_reason!r} needs a failure: a run that was told to stop failed")
    else:
        status = STATUS_COMPLETE

    results = []
    measured_seconds = 0.0
    for measurement in measured:
        fpms = measurement["rank_fpms"]
        results.append(
            {
                "point": copy.deepcopy(measurement["point"]),
                "state": measurement["state"],
                "state_method": measurement["state_method"],
                # A row holds this rank's own step record only.
                "fpms": [copy.deepcopy(fpms[dp_rank])],
            }
        )
        # The time of a point is the largest rank wall_time: the ranks of a point run side by side, so the
        # point took as long as its slowest rank. Where a rank's wall_time is an estimate over several
        # samples, the ranks need not pick the same sample, and the point's time is then not the time of
        # any one step. max() returns one of the floats unchanged, and the sum is plain left-to-right
        # addition in the order of the measurements.
        measured_seconds += max(fpms[rank]["wall_time"] for rank in range(ranks))
    if measured_seconds > elapsed_seconds:
        raise ValueError(
            f"the measured steps sum to {measured_seconds!r} s, more than the elapsed {elapsed_seconds!r} s of the run"
        )

    payload: dict[str, Any] = {
        "schema": contract.RESULT_SCHEMA,
        "schema_version": contract.RESULT_SCHEMA_VERSION,
        "artifact_type": contract.ARTIFACT_RANK,
        "status": status,
        "valid": status == STATUS_COMPLETE,
        "stop_reason": stop_reason,
        "error": error,
        "errors": errors,
        "run": {
            "run_id": run_id,
            **{key: read["run"][key] for key in ("cell_id", "plan_sha256", "attempt_id")},
            "request_sha256": request_sha256,
            "started_at": started_at,
            "completed_at": completed_at,
            "elapsed_seconds": elapsed_seconds,
            "measured_seconds": measured_seconds,
        },
        "producer": copy.deepcopy(producer),
        "request": copy.deepcopy(request),
        "environment": copy.deepcopy(environment),
        "checks": copy.deepcopy(check_rows_given),
    }
    if engine is not None:
        block = copy.deepcopy(engine)
        if not isinstance(block.get("layout"), dict):
            raise TypeError("engine must hold its layout as a dict")
        block["layout"]["dp_rank"] = dp_rank
        payload["engine"] = block
    if protocol is not None:
        payload["protocol"] = copy.deepcopy(protocol)
    if grid_block is not None:
        payload["grid"] = grid_block
    payload.update(
        {
            "coverage": {
                "expected_points": expected_points,
                "completed_points": completed,
                "skipped_points": len(left_out),
            },
            "results": results,
            "skipped_points": copy.deepcopy(left_out),
            "diagnostics": written_diagnostics,
        }
    )
    contract.validate_result(payload, rules)
    return payload


# ---------------------------------------------------------------------------------------------------------------
# Merged file
# ---------------------------------------------------------------------------------------------------------------


def _rank_names(rank_payloads: list[Any]) -> list[str]:
    """The names of the rank files of ``rank_payloads``, from the output path of the request they echo."""
    for position, payload in enumerate(rank_payloads):
        if not isinstance(payload, dict):
            raise TypeError(f"rank_payloads[{position}] must be a dict, got {type(payload).__name__}")
    try:
        output_path = contract.read_request(rank_payloads[0].get("request"))["run"]["output_path"]
    except ValueError as error:
        raise ValueError(f"rank_payloads[0]: result.{error}") from error
    return contract.result_paths(output_path, len(rank_payloads))["rank_paths"]


def _merged(rank_payloads: list[Any], texts: list[str], rules: Any) -> dict[str, Any]:
    """The merged file of ``rank_payloads``, whose files will hold ``texts``. Checked before it is returned."""
    if not rank_payloads:
        raise ValueError("there is no rank result")
    names = _rank_names(rank_payloads)
    # The rank set first: its refusal names the rank result, where the checks below would name a key.
    contract.validate_rank_set(rank_payloads, rules)
    files = [contract.file_entry(name, text.encode("ascii")) for name, text in zip(names, texts, strict=True)]
    merged = copy.deepcopy(rank_payloads[0])
    merged["artifact_type"] = contract.ARTIFACT_MERGED
    merged["files"] = files
    for index, row in enumerate(merged["results"]):
        row["fpms"] = [copy.deepcopy(payload["results"][index]["fpms"][0]) for payload in rank_payloads]
    contract.validate_merged(merged, rank_payloads, files, rules)
    return merged


def build_merged_result(rank_payloads: Any, rules: Any) -> dict[str, Any]:
    """Build the merged file of one run: the first rank's result plus every rank's step record per row.

    ``rank_payloads`` are the rank results of ranks ``0..dp-1`` in rank order, and ``rules`` the rules of
    their backend. The merged file is the first rank's result with ``artifact_type`` ``merged``, with the step
    record of every rank in every row, and with ``files[]``: for each rank file its name without a folder
    (``selfbench_contract.result_paths`` on ``run.output_path`` of the echoed request), and the SHA-256 and
    the size of the text ``write_results`` writes for that rank result.

    The rank results must belong together (``selfbench_contract.validate_rank_set``) and the merged file must
    be theirs (``validate_merged``); a refusal is raised as it is (ValueError). A ``failed`` run has no merged
    file: ``validate_merged`` refuses failed rank results. A ``partial`` run has one.
    """
    payloads = require_sequence(rank_payloads, "rank_payloads")
    return _merged(payloads, [serialize(payload) for payload in payloads], rules)


# ---------------------------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------------------------


def write_results(output_path: str, rank_payloads: Any, rules: Any) -> dict[str, Any]:
    """Write the rank files of one run, then the merged file.

    ``rank_payloads`` is the list for ranks ``0..dp-1`` (every rank of the run is written here, so all ranks
    are on one node), with the result of rank ``i`` at index ``i``; it goes to
    ``rank_output_path(output_path, i)``. ``output_path`` is ``run.output_path`` of the request the results
    echo; the gate refuses a result file that stands under another name
    (``selfbench_contract.check_results``). ``rules`` are the rules of the backend of the results.

    Everything is checked and serialised before the first file is written, so an error leaves the disk
    untouched. "Checked" means ``selfbench_contract.validate_rank_set`` with ``rules`` for the rank results,
    whatever their status, and ``validate_merged`` for the merged file of a run that did not fail. A result
    that was edited after ``build_rank_result`` so that the contract refuses it raises ValueError here,
    naming the rank result and the key.

    Order on disk: rank files in DESCENDING rank order (rank 0 last), then the merged file. The gate reports
    "pending" while rank 0's file is missing and fails the pod at the first rank file that is not complete; with
    rank 0 last, every rank file of a partial or failed run is on disk before the gate can react. For a complete
    run the gate treats "rank files valid, merged missing" as still finalizing. A ``failed`` run writes no
    merged file.

    Returns ``{"rank_files": [...], "merged_output_path": str | None}``.
    """
    payloads = require_sequence(rank_payloads, "rank_payloads")
    if not payloads:
        raise ValueError("there is no rank result")
    rank_paths = contract.result_paths(output_path, len(payloads))["rank_paths"]
    texts = [serialize(payload) for payload in payloads]
    documents = list(zip(rank_paths, texts, strict=True))
    merged_path: str | None = None
    if all(isinstance(payload, dict) for payload in payloads) and payloads[0].get("status") == STATUS_FAILED:
        contract.validate_rank_set(payloads, rules)
    else:
        merged = _merged(payloads, texts, rules)
        merged_path = merged_output_path(rank_paths[0])
        documents.insert(0, (merged_path, serialize(merged)))

    # "documents" is [merged, rank 0, rank 1, ...]; written back to front, the merged file lands last.
    for path, text in reversed(documents):
        atomic_write_text(path, text)
    return {"rank_files": list(rank_paths), "merged_output_path": merged_path}
