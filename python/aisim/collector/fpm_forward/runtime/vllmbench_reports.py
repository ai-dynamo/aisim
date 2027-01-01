# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the engine and the launcher of AISim's vLLM self-benchmark tell each other while a run goes on.

This module runs inside the vLLM pod, where AISim is not installed: standard library only. It imports two
``selfbench_*`` modules of this folder, by their bare names in the pod and as modules of this package elsewhere.

The scheduler runs in the EngineCore processes of vLLM, one per data-parallel rank, and the launcher writes the
result files. Every rank appends its reports to a file of its own, ``rank<r>.jsonl``, one JSON object per line, and
the launcher reads the files while they grow. The other way there is one message: ``go.json``, which releases the
engine once the launcher has accepted its facts and its plan. Both lie in a folder of their own, new for every run
(``report_folder``); no name in it matches ``benchmark*.json``, so nothing takes a report for a result. The files
outlive a launcher that was killed.

``REPORT_KEYS`` names the kinds of report and the keys of each. In front of them every report has ``ENVELOPE_KEYS``:
its kind, the run, the rank, its number in the file of the rank and the time (CLOCK_MONOTONIC seconds). JSON has text
keys only, so the step records of a ``measured`` report stand under ``"0"``, ``"1"``, ... in the file; the writer
takes and the reader returns them under the rank as an int.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from typing import Any

if __package__:
    # Outside the pod this file is a module of a package, and so are the modules beside it.
    from . import selfbench_artifact as artifact
    from . import selfbench_contract as contract
else:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import selfbench_artifact as artifact
    import selfbench_contract as contract


REPORTS_FOLDER = "vllmbench-reports"
GO_FILE = "go.json"
GO_KEYS = ("run_id", "digest")

ENVELOPE_KEYS = ("kind", "run_id", "rank", "seq", "at")
REPORT_KEYS: dict[str, tuple[str, ...]] = {
    "refused": ("reason", "text"),
    "facts": ("limits", "block_tokens", "vocab_size", "engine", "timing"),
    "plan": ("planning", "digest", "expected_points", "dataset", "timing"),
    "measured": ("point", "state", "state_method", "rank_fpms"),
    "budget": ("next_benchmark_id", "completed_points"),
    "failed": ("benchmark_id", "reason", "detail", "origin", "end"),
    "aborted": ("text", "end"),
    "end": ("timing", "warmup_records", "kvwarm", "elapsed_seconds"),
}


class ReportError(ValueError):
    """A complete line of a report file is no report of this run, or one is missing before it."""


def report_folder(output_path: str, run_id: str) -> str:
    """The folder of the reports of a run, beside its result files. It is not made here."""
    return os.path.join(os.path.dirname(output_path), REPORTS_FOLDER, run_id)


def _rank_path(folder: str, rank: int) -> str:
    return os.path.join(folder, f"rank{rank}.jsonl")


# ---------------------------------------------------------------------------------------------------------------
# The engine tells the launcher
# ---------------------------------------------------------------------------------------------------------------


class ReportWriter:
    """The reports of one rank. The file must be new: a second writer of a rank would mix two runs."""

    def __init__(self, folder: str, run_id: str, rank: int) -> None:
        self._run_id = run_id
        self._rank = rank
        self._seq = 0
        self._file = open(_rank_path(folder, rank), "xb", buffering=0)  # noqa: SIM115
        # What the file has not taken yet: a write can fail in the middle of a line.
        self._unwritten = b""

    def write(self, kind: str, payload: Mapping[str, Any]) -> None:
        """Append one report and hand it to the operating system, so that it outlives this process.

        A payload that has other keys than ``REPORT_KEYS[kind]`` or is no JSON data raises before anything is
        written.
        """
        if kind not in REPORT_KEYS:
            raise ValueError(f"unknown kind of report {kind!r}")
        if set(payload) != set(REPORT_KEYS[kind]):
            raise ValueError(
                f"a report {kind!r} must have exactly the keys {list(REPORT_KEYS[kind])}, got {sorted(payload)}"
            )
        body = {key: payload[key] for key in REPORT_KEYS[kind]}
        if kind == "measured":
            body["rank_fpms"] = {str(rank): record for rank, record in body["rank_fpms"].items()}
        artifact.require_json(body, f"the report {kind!r}")
        envelope = (kind, self._run_id, self._rank, self._seq, time.monotonic())
        line = artifact.serialize({**dict(zip(ENVELOPE_KEYS, envelope, strict=True)), **body})
        # Counted first: after a failed write the rest of the line goes out in front of the next report.
        self._seq += 1
        self._unwritten += line.encode("ascii") + b"\n"
        while self._unwritten:
            self._unwritten = self._unwritten[self._file.write(self._unwritten) :]

    def close(self) -> None:
        self._file.close()


# ---------------------------------------------------------------------------------------------------------------
# The launcher reads
# ---------------------------------------------------------------------------------------------------------------


class ReportReader:
    """The reports of all ranks of a run, read while the engine writes them."""

    def __init__(self, folder: str, run_id: str, ranks: int) -> None:
        self._folder = folder
        self._run_id = run_id
        self._ranks = ranks
        self._offsets = [0] * ranks
        self._next_seq = [0] * ranks
        self._error: ReportError | None = None

    def poll(self) -> list[dict[str, Any]]:
        """Every complete line that was not returned yet: rank by rank, in the order of the file inside a rank.

        A rank whose file is not there yet gives nothing. Text behind the last line end is a line that is still
        being written; it is left for the next call. A line that is no report raises ``ReportError``. The reports in
        front of it are returned first, and the next call raises.
        """
        if self._error is not None:
            raise self._error
        reports: list[dict[str, Any]] = []
        for rank in range(self._ranks):
            lines, _unfinished = self._read(rank)
            for line in lines:
                try:
                    report = self._report(line, rank)
                except ReportError as error:
                    self._error = self._error or error
                    break
                reports.append(report)
                self._offsets[rank] += len(line) + 1
                self._next_seq[rank] += 1
        if self._error is not None and not reports:
            raise self._error
        return reports

    def unfinished(self) -> list[int]:
        """The ranks whose file ends inside a line. Once the engine is dead, that line is lost."""
        return [rank for rank in range(self._ranks) if self._read(rank)[1]]

    def _read(self, rank: int) -> tuple[list[bytes], bool]:
        """The complete lines of a rank that were not returned yet, and whether text follows the last of them."""
        try:
            with open(_rank_path(self._folder, rank), "rb") as handle:
                handle.seek(self._offsets[rank])
                data = handle.read()
        except FileNotFoundError:
            return [], False
        *lines, rest = data.split(b"\n")
        return lines, bool(rest)

    def _report(self, line: bytes, rank: int) -> dict[str, Any]:
        place = f"rank{rank}.jsonl, report {self._next_seq[rank]}"
        try:
            report = contract.load_json(line.decode("ascii"))
        except ValueError as error:
            raise ReportError(f"{place}: is no JSON: {error}") from error
        kind = report.get("kind") if isinstance(report, dict) else None
        if not isinstance(kind, str) or kind not in REPORT_KEYS:
            raise ReportError(f"{place}: is no report of a known kind")
        keys = (*ENVELOPE_KEYS, *REPORT_KEYS[kind])
        if set(report) != set(keys):
            raise ReportError(f"{place}: a report {kind!r} must have exactly the keys {list(keys)}")
        expected = {"run_id": self._run_id, "rank": rank, "seq": self._next_seq[rank]}
        for key, value in expected.items():
            if type(report[key]) is not type(value) or report[key] != value:
                raise ReportError(f"{place}: {key} is {report[key]!r}, expected {value!r}")
        if type(report["at"]) not in (int, float):
            raise ReportError(f"{place}: at must be a number")
        if kind == "measured":
            records = report["rank_fpms"]
            if not isinstance(records, dict) or set(records) != {str(index) for index in range(self._ranks)}:
                raise ReportError(f"{place}: rank_fpms must hold one step record for each of the {self._ranks} ranks")
            report["rank_fpms"] = {index: records[str(index)] for index in range(self._ranks)}
        return report


# ---------------------------------------------------------------------------------------------------------------
# The launcher releases the engine
# ---------------------------------------------------------------------------------------------------------------


def write_go(folder: str, run_id: str, digest: str) -> None:
    """Release the engine to measure the plan with this digest."""
    artifact.atomic_write_json(os.path.join(folder, GO_FILE), {"run_id": run_id, "digest": digest})


def read_go(folder: str, run_id: str, digest: str) -> bool:
    """Whether the launcher released this run and this plan. A release of another one raises ValueError."""
    try:
        with open(os.path.join(folder, GO_FILE), encoding="utf-8") as handle:
            text = handle.read()
    except FileNotFoundError:
        return False
    go = contract.load_json(text)
    if not isinstance(go, dict) or set(go) != set(GO_KEYS):
        raise ValueError(f"{GO_FILE} must have exactly the keys {list(GO_KEYS)}")
    for key, value in (("run_id", run_id), ("digest", digest)):
        if go[key] != value:
            raise ValueError(f"{GO_FILE}: {key} is {go[key]!r}, this engine has {value!r}")
    return True
