# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reports between the engine and the launcher of AISim's vLLM self-benchmark (``runtime/vllmbench_reports.py``).

The files are written and read as in a run, by one process that plays both sides. No vLLM and no GPU is involved,
and every value of a report is made up here.
"""

from __future__ import annotations

import errno
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from collector.fpm_forward.runtime import vllmbench_reports as reports

pytestmark = pytest.mark.unit

RUNTIME = Path(reports.__file__).resolve().parent
RUN_ID = "0d5de734c6e643f6a250ed0241cdb863"
DIGEST = "6f" * 32
END = {
    "timing": {"status": "complete", "reason": None},
    "warmup_records": [{"kind": "global"}],
    "kvwarm": {"stages": []},
    "elapsed_seconds": 1.5,
}
PAYLOADS = {
    "refused": {"reason": "engine_refused", "text": "the engine said: größer"},
    "facts": {
        "limits": {"max_model_len": 512},
        "block_tokens": 16,
        "vocab_size": 1000,
        "engine": {"scheduler": {}},
        "timing": {"enabled": True, "reason": None},
    },
    "plan": {
        "planning": {"splits": [[1, 0, True]]},
        "digest": DIGEST,
        "expected_points": 2,
        "dataset": None,
        "timing": {"enabled": True, "reason": None},
    },
    "measured": {
        "point": {"benchmark_id": 1},
        "state": "real",
        "state_method": "real_kv",
        "rank_fpms": {0: {"wall_time": 0.1 + 0.2, "dp_rank": 0}, 1: {"wall_time": 1e-05, "dp_rank": 1}},
    },
    "budget": {"next_benchmark_id": 2, "completed_points": 1},
    "failed": {
        "benchmark_id": 2,
        "reason": "cached_state_unavailable",
        "detail": "line one\nline two",
        "origin": "own",
        "end": END,
    },
    "aborted": {"text": "the engine was shut down", "end": None},
    "end": END,
}


def _writer(folder, rank=0):
    return reports.ReportWriter(str(folder), RUN_ID, rank)


def _reader(folder, ranks=2):
    return reports.ReportReader(str(folder), RUN_ID, ranks)


def _budgets(folder, rank, numbers):
    writer = _writer(folder, rank)
    for number in numbers:
        writer.write("budget", {"next_benchmark_id": number, "completed_points": 0})
    return writer


def _lines(folder, rank=0):
    return (folder / f"rank{rank}.jsonl").read_text().splitlines(keepends=True)


def test_the_module_loads_from_the_staged_folder_without_aisim_or_vllm():
    code = (
        f"import sys; sys.path.insert(0, {str(RUNTIME)!r}); import vllmbench_reports; "
        "names = {name.partition('.')[0] for name in sys.modules}; "
        "print(sorted(names & {'aisim', 'collector', 'vllm', 'torch', 'numpy', 'msgspec'}))"
    )
    done = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_the_folder_lies_beside_the_result_and_no_name_in_it_is_that_of_a_result(tmp_path):
    folder = Path(reports.report_folder(str(tmp_path / "benchmark.json"), RUN_ID))
    assert folder == tmp_path / "vllmbench-reports" / RUN_ID
    assert not folder.exists()
    folder.mkdir(parents=True)
    _budgets(folder, 1, [1]).close()
    reports.write_go(str(folder), RUN_ID, DIGEST)
    assert sorted(path.name for path in folder.iterdir()) == ["go.json", "rank1.jsonl"]
    assert list(tmp_path.rglob("benchmark*.json")) == []


# ---------------------------------------------------------------------------------------------------------------
# Every kind of report
# ---------------------------------------------------------------------------------------------------------------


def test_every_kind_of_report_has_a_payload_here():
    assert list(PAYLOADS) == list(reports.REPORT_KEYS)


@pytest.mark.parametrize("kind", list(PAYLOADS))
def test_a_report_reads_back_as_it_was_written(tmp_path, kind):
    before = time.monotonic()
    writer = _writer(tmp_path, 1)
    writer.write(kind, PAYLOADS[kind])
    # Read while the file is still open for writing, as the launcher does.
    (report,) = _reader(tmp_path).poll()
    writer.close()
    at = report.pop("at")
    assert before <= at <= time.monotonic()
    assert report == {"kind": kind, "run_id": RUN_ID, "rank": 1, "seq": 0, **PAYLOADS[kind]}
    (line,) = _lines(tmp_path, 1)
    assert line.isascii() and line.endswith("}\n")
    assert list(json.loads(line)) == [*reports.ENVELOPE_KEYS, *reports.REPORT_KEYS[kind]]


@pytest.mark.parametrize("kind", list(PAYLOADS))
def test_a_report_with_other_keys_is_refused_on_both_sides(tmp_path, kind):
    writer = _writer(tmp_path)
    first, *_others = PAYLOADS[kind]
    short = {key: value for key, value in PAYLOADS[kind].items() if key != first}
    for payload in (short, {**PAYLOADS[kind], "another": 1}):
        with pytest.raises(ValueError, match=f"a report '{kind}' must have exactly the keys"):
            writer.write(kind, payload)
    assert _lines(tmp_path) == []

    writer.write(kind, PAYLOADS[kind])
    line = json.loads(_lines(tmp_path)[0])
    for changed in ({key: value for key, value in line.items() if key != first}, {**line, "another": 1}):
        (tmp_path / "rank0.jsonl").write_text(json.dumps(changed) + "\n")
        with pytest.raises(reports.ReportError, match=f"rank0.jsonl, report 0: a report '{kind}' must have exactly"):
            _reader(tmp_path).poll()


# ---------------------------------------------------------------------------------------------------------------
# The writer
# ---------------------------------------------------------------------------------------------------------------


def test_a_line_that_was_cut_by_a_full_volume_is_completed_by_the_next_report(tmp_path):
    writer = _writer(tmp_path)
    file, room = writer._file, [30]

    def write(data):
        if not room[0]:
            raise OSError(errno.ENOSPC, "No space left on device")
        count = file.write(data[: room[0]])
        room[0] -= count
        return count

    writer._file = SimpleNamespace(write=write, close=file.close)
    for number in (1, 2):
        with pytest.raises(OSError):
            writer.write("budget", {"next_benchmark_id": number, "completed_points": 0})
    assert _reader(tmp_path).poll() == [] and _reader(tmp_path).unfinished() == [0]
    room[0] = 10_000
    writer.write("aborted", PAYLOADS["aborted"])
    writer.close()

    reader = _reader(tmp_path)
    assert [(report["kind"], report["seq"]) for report in reader.poll()] == [
        ("budget", 0),
        ("budget", 1),
        ("aborted", 2),
    ]
    assert reader.unfinished() == []


def test_a_second_writer_of_a_rank_is_refused(tmp_path):
    _writer(tmp_path).close()
    with pytest.raises(FileExistsError):
        _writer(tmp_path)


@pytest.mark.parametrize(
    ("kind", "payload", "error"),
    [
        ("another", {}, ValueError),
        ("aborted", {"text": "x", "end": float("nan")}, ValueError),
        ("aborted", {"text": "x", "end": {1, 2}}, TypeError),
        ("aborted", {"text": "x", "end": {1: "a number as a key would read back as text"}}, TypeError),
    ],
)
def test_a_report_that_cannot_be_read_back_is_refused_and_takes_no_number(tmp_path, kind, payload, error):
    writer = _writer(tmp_path)
    with pytest.raises(error):
        writer.write(kind, payload)
    writer.write("aborted", PAYLOADS["aborted"])
    assert [report["seq"] for report in _reader(tmp_path).poll()] == [0]


# ---------------------------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------------------------


def test_the_reader_returns_every_line_once_rank_by_rank(tmp_path):
    reader = _reader(tmp_path)
    assert reader.poll() == []
    second = _budgets(tmp_path, 1, [11])
    assert [report["next_benchmark_id"] for report in reader.poll()] == [11]
    first = _budgets(tmp_path, 0, [1, 2])
    second.write("budget", {"next_benchmark_id": 12, "completed_points": 0})
    found = reader.poll()
    assert [(report["rank"], report["seq"], report["next_benchmark_id"]) for report in found] == [
        (0, 0, 1),
        (0, 1, 2),
        (1, 1, 12),
    ]
    assert reader.poll() == []
    first.close()
    second.close()


def test_a_line_that_is_still_being_written_is_left_for_the_next_call(tmp_path):
    _budgets(tmp_path, 0, [1, 2]).close()
    path = tmp_path / "rank0.jsonl"
    whole = path.read_bytes()
    first_end = whole.index(b"\n") + 1
    path.write_bytes(b"")
    reader = _reader(tmp_path)
    returned = []
    # Byte by byte: a line appears in the call after its line end, and never in parts.
    for size in range(1, len(whole) + 1):
        with path.open("ab") as handle:
            handle.write(whole[size - 1 : size])
        found = reader.poll()
        assert len(found) == (size in (first_end, len(whole)))
        returned += found
        assert reader.unfinished() == ([] if size in (first_end, len(whole)) else [0])
    assert [report["next_benchmark_id"] for report in returned] == [1, 2]


def test_a_dead_engine_leaves_the_rank_of_its_last_line(tmp_path):
    _budgets(tmp_path, 0, [1]).close()
    _budgets(tmp_path, 1, [1]).close()
    with (tmp_path / "rank1.jsonl").open("a") as handle:
        handle.write('{"kind": "bud')
    reader = _reader(tmp_path, ranks=3)
    # Named whether or not the lines in front of it were read already.
    assert reader.unfinished() == [1]
    assert len(reader.poll()) == 2
    assert reader.unfinished() == [1]


def _with(**changes):
    return lambda line: json.dumps({**json.loads(line), **changes}) + "\n"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda line: "", "seq is 2, expected 1"),
        (lambda line: line * 2, "seq is 1, expected 2"),
        (_with(seq=True), "seq is True, expected 1"),
        (_with(run_id="another"), "run_id is 'another', expected"),
        (_with(rank=1), "rank is 1, expected 0"),
        (_with(at="now"), "at must be a number"),
        (_with(kind="another"), "is no report of a known kind"),
        (_with(kind=["budget"]), "is no report of a known kind"),
        (lambda line: "[]\n", "is no report of a known kind"),
        (lambda line: "\n", "is no JSON"),
        (lambda line: line[:20] + "\n", "is no JSON"),
        (lambda line: line.replace('"rank": 0', '"rank": 0, "rank": 0'), "is no JSON"),
        (lambda line: line.replace('"completed_points": 0', '"completed_points": NaN'), "is no JSON"),
        (lambda line: "\u00e4\n", "is no JSON"),
    ],
)
def test_a_line_that_is_no_report_of_the_run_is_an_error_after_the_reports_before_it(tmp_path, change, message):
    _budgets(tmp_path, 0, [1, 2, 3]).close()
    _budgets(tmp_path, 1, [11]).close()
    lines = _lines(tmp_path)
    lines[1] = change(lines[1])
    (tmp_path / "rank0.jsonl").write_text("".join(lines), encoding="utf-8")
    reader = _reader(tmp_path)
    found = [(report["rank"], report["next_benchmark_id"]) for report in reader.poll()]
    assert found[0] == (0, 1) and found[-1] == (1, 11)
    for _attempt in range(2):
        with pytest.raises(reports.ReportError, match=re.escape(message)):
            reader.poll()


@pytest.mark.parametrize("ranks", [1, 3])
def test_a_measured_report_holds_the_record_of_every_rank(tmp_path, ranks):
    writer = _writer(tmp_path)
    writer.write("measured", PAYLOADS["measured"])
    with pytest.raises(reports.ReportError, match=f"one step record for each of the {ranks} ranks"):
        _reader(tmp_path, ranks).poll()


# ---------------------------------------------------------------------------------------------------------------
# The release of the engine
# ---------------------------------------------------------------------------------------------------------------


def test_the_release_holds_for_its_run_and_its_plan_alone(tmp_path):
    folder = str(tmp_path)
    assert reports.read_go(folder, RUN_ID, DIGEST) is False
    reports.write_go(folder, RUN_ID, DIGEST)
    assert json.loads((tmp_path / "go.json").read_text()) == {"run_id": RUN_ID, "digest": DIGEST}
    assert reports.read_go(folder, RUN_ID, DIGEST) is True
    with pytest.raises(ValueError, match="go.json: run_id is"):
        reports.read_go(folder, "another", DIGEST)
    with pytest.raises(ValueError, match="go.json: digest is"):
        reports.read_go(folder, RUN_ID, "another")
    for text in ("{}", "[]", "", '{"run_id": "x"}'):
        (tmp_path / "go.json").write_text(text)
        with pytest.raises(ValueError):
            reports.read_go(folder, RUN_ID, DIGEST)
