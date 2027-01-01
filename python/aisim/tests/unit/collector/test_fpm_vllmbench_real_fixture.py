# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The step records of AISim's vLLM self-benchmark, built from the passes of a real engine.

``fixtures/vllmbench_qwen3_06b_vllm_0350`` holds every forward pass of a prefill cell and a decode cell on vLLM
0.35.0 with GPU iteration timing (its README says where and when). The passes go through
``runtime/vllmbench_record.py``, and the records must be those that the recorded step records of the files give when
their keys are renamed. The files are never made again here, and this module needs no vLLM.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import vllmbench_record as record
from collector.fpm_forward.runtime import vllmbench_reports as reports

from .test_fpm_selfbench_contract import rank_result, request_document

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).parent / "fixtures" / "vllmbench_qwen3_06b_vllm_0350"
PHASES = ("prefill", "decode")
VLLM_VERSION = "0.35.0"
POINT_KEYS = (
    "point_type",
    "benchmark_id",
    "batch_size",
    "total_prefill_tokens",
    "total_kv_read_tokens",
    "sample_reasons",
)
# The published time of every point in seconds, GPU clock and host clock, typed from the files.
PUBLISHED = {
    "prefill": [
        (0.011571231842041016, 0.011891638860106468),
        (0.011455391883850098, 0.011782359797507524),
        (0.011715583801269532, 0.012031289748847485),
    ],
    "decode": [
        (0.0022098879814147947, 0.0021515488624572754),
        (0.0025026559829711913, 0.002475388813763857),
        (0.002736128091812134, 0.0026526949368417263),
    ],
}
# What a file of the fixture may not hold: a path of the machine that made it.
PRIVATE_PATHS = ("/home/", "/Users/", "/dev/shm/")
# A line of the README's list: the sha256 of a file, two spaces, its path in the fixture.
SHA256_LINE = re.compile(r"[0-9a-f]{64}  \S+").fullmatch


def _rank_file(phase):
    return json.loads((FIXTURE / phase / "benchmark.json").read_text())


def _graph(sample):
    seen = sample["cudagraph"]
    assert seen["status"] == "observed"
    numbers = {key: seen[f"num_{key}"] for key in record.GRAPH_NUMBERS}
    return {"mode": seen["runtime_mode"], **numbers}


def _built(fpm, count=None, *, gpu=True):
    """The step record that the module makes of the first ``count`` recorded passes of a point, or of all of them."""
    evidence = fpm["benchmark_measurement"]
    raw_fpms = evidence["raw_fpms"][:count]
    passes, iterations = [], []
    for raw in raw_fpms:
        sample = raw["benchmark_sample"]
        passes.append(
            record.pass_record(
                start=sample["timing"]["start_monotonic"],
                end=sample["timing"]["end_monotonic"],
                basis=sample["timing"]["basis"],
                forward_index=sample["forward_index"],
                scheduled=raw["scheduled_requests"],
                graph=_graph(sample),
            )
        )
        iterations.append((sample["gpu_timing"]["iteration_index"], sample["gpu_timing"]["elapsed_ms"]))
    return record.step_record(
        benchmark_id=fpm["counter_id"],
        dp_rank=fpm["dp_rank"],
        passes=passes,
        iterations=iterations if gpu else None,
        planned_samples=evidence["expected_internal_samples"],
        prompts={"sha256": evidence["prompts"]["sha256"], "requests": len(evidence["prompts"]["requests"])},
        preparation=evidence["preparation"],
    )


def _renamed(fpm):
    """The step record that a recorded one gives when its keys are renamed; no time is computed here."""
    evidence = fpm["benchmark_measurement"]
    raw_fpms = evidence["raw_fpms"]
    samples = [raw["benchmark_sample"] for raw in raw_fpms]
    methods = {"single_step": "single_sample", "last_step": "single_sample"}
    return {
        "counter_id": fpm["counter_id"],
        "dp_rank": fpm["dp_rank"],
        "wall_time": fpm["wall_time"],
        "gpu_time": fpm["gpu_time"],
        "scheduled_requests": {key: fpm["scheduled_requests"][key] for key in contract.SCHEDULED_REQUEST_KEYS},
        "estimate": {
            "method": methods[evidence["estimate"]["method"]],
            "sample_indices": evidence["estimate"]["raw_sample_indices"],
            "spread": None,
            "repeats": 0,
        },
        "samples": [
            {
                "index": sample["sample_index"],
                "wall_time": raw["wall_time"],
                "gpu_time": raw["gpu_time"],
                "basis": sample["timing"]["basis"],
                "start": sample["timing"]["start_monotonic"],
                "end": sample["timing"]["end_monotonic"],
                "graph": sample["cudagraph"]["runtime_mode"],
            }
            for raw, sample in zip(raw_fpms, samples, strict=True)
        ],
        "vllm": {
            "forward_index": [sample["forward_index"] for sample in samples],
            "iteration_index": [sample["gpu_timing"]["iteration_index"] for sample in samples],
            "elapsed_ms": [sample["gpu_timing"]["elapsed_ms"] for sample in samples],
            "graphs": [
                {
                    "unpadded_tokens": sample["cudagraph"]["num_unpadded_tokens"],
                    "padded_tokens": sample["cudagraph"]["num_padded_tokens"],
                    "paddings": sample["cudagraph"]["num_paddings"],
                }
                for sample in samples
            ],
            "scheduled": [raw["scheduled_requests"] for raw in raw_fpms],
            "prompts": {"sha256": evidence["prompts"]["sha256"], "requests": len(evidence["prompts"]["requests"])},
            "preparation": {
                key: evidence["preparation"][key] for key in ("completed_points_before", "warmup_records_before")
            },
            "planned_samples": evidence["expected_internal_samples"],
        },
    }


def _measurements(phase, *, gpu=True):
    payload = _rank_file(phase)
    skip_reason = (payload.get("kvwarm") or {}).get("skip_reason")
    rows = []
    for row in payload["results"]:
        point = {key: row["point"][key] for key in POINT_KEYS}
        state, method = record.row_state(point, skip_reason)
        rows.append(
            {
                "point": point,
                "state": state,
                "state_method": method,
                "rank_fpms": {0: _built(row["fpms"][0], gpu=gpu)},
            }
        )
    return rows


def test_the_fixture_is_what_the_launcher_wrote_in_a_gpu_timed_cell():
    manifest = json.loads((FIXTURE / "benchmark-points.json").read_text())
    size = 0
    files = {}
    for path in sorted(FIXTURE.rglob("*")):
        if path.is_file():
            size += path.stat().st_size
            text = path.read_text(encoding="utf-8")
            assert not any(private in text for private in PRIVATE_PATHS), path.name
            files[path.relative_to(FIXTURE).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert size < 400_000
    # The files are the bytes the launcher wrote: the README of the fixture lists the sha256 of each.
    listed = dict(
        reversed(line.split("  ", 1)) for line in (FIXTURE / "README.md").read_text().splitlines() if SHA256_LINE(line)
    )
    files.pop("README.md")
    assert listed == files
    for phase in PHASES:
        payload = _rank_file(phase)
        assert (payload["schema_version"], payload["status"], payload["config"]["mode"]) == (2, "complete", phase)
        assert payload["engine"]["versions"]["vllm"] == VLLM_VERSION
        assert payload["gpu_timing"]["status"] == "complete"
        # The points of the run are those of the manifest.
        coordinates = ("batch_size", "total_prefill_tokens", "total_kv_read_tokens")
        assert sorted([row["point"][key] for key in coordinates] for row in payload["results"]) == sorted(
            [point.get(key, 0) for key in coordinates] for point in manifest[phase]
        )


@pytest.mark.parametrize("phase", PHASES)
def test_the_passes_of_the_engine_give_the_records_that_were_published(phase):
    rows = _rank_file(phase)["results"]
    built = [_built(row["fpms"][0]) for row in rows]
    assert built == [_renamed(row["fpms"][0]) for row in rows]
    assert [(entry["gpu_time"], entry["wall_time"]) for entry in built] == PUBLISHED[phase]
    # The kept pass is the one pass of a prefill point and the steady pass of a decode point.
    assert {tuple(entry["estimate"]["sample_indices"]) for entry in built} == {(0,) if phase == "prefill" else (1,)}


@pytest.mark.parametrize("phase", PHASES)
def test_the_state_words_are_those_of_the_files(phase):
    methods = [row["state_method"] or "not_applicable" for row in _measurements(phase)]
    assert methods == [row["kv_seed_regime"] for row in _rank_file(phase)["results"]]
    assert (
        methods
        == {
            "prefill": ["not_applicable", "not_applicable", "real_prefix"],
            "decode": ["skip:dense_model_content_insensitive"] * 3,
        }[phase]
    )


@pytest.mark.parametrize("gpu", [True, False])
@pytest.mark.parametrize("phase", PHASES)
def test_the_rows_hold_what_a_row_must_hold(phase, gpu):
    rows = _measurements(phase, gpu=gpu)
    assert [record.point_problem(row["point"], row["rank_fpms"][0]) for row in rows] == [None] * 3
    record.check_rows(rows, ranks=1, gpu_time=gpu, repeats=3)
    with pytest.raises(ValueError, match="benchmark_id=1, rank 0"):
        record.check_rows(rows, ranks=1, gpu_time=not gpu, repeats=3)
    if phase == "decode" and gpu:
        # A steady pass whose GPU time is longer than the time between the two outputs around it is a real reading.
        steady = rows[0]["rank_fpms"][0]["samples"][1]
        assert steady["gpu_time"] > steady["wall_time"]

    document = request_document(phases=(phase,))
    if gpu:
        document["measurement"] = {"clock": "gpu"}
    payload = rank_result(document, points=[row["point"] for row in rows], with_gpu_time=gpu)
    if phase == "decode":
        payload["protocol"]["state"]["decode_context"]["resolved"] = "synthetic"
    payload["results"] = [
        {**{key: row[key] for key in ("point", "state", "state_method")}, "fpms": [row["rank_fpms"][0]]} for row in rows
    ]
    contract.validate_result(payload)
    assert record.measurements_of([payload]) == rows


@pytest.mark.parametrize("phase", PHASES)
def test_the_rows_reach_the_launcher_unchanged(phase, tmp_path):
    rows = _measurements(phase)
    writer = reports.ReportWriter(str(tmp_path), "run-0001", 0)
    for row in rows:
        writer.write("measured", row)
    writer.close()
    found = reports.ReportReader(str(tmp_path), "run-0001", 1).poll()
    assert [{key: report[key] for key in reports.REPORT_KEYS["measured"]} for report in found] == rows


def test_the_admission_pass_of_a_recorded_decode_point_is_no_measurement():
    for row in _rank_file("decode")["results"]:
        built = _built(row["fpms"][0], count=1)
        assert built["estimate"]["sample_indices"] == [0]
        # It reads one token per request less than the point asks for.
        short = row["point"]["total_kv_read_tokens"] - built["scheduled_requests"]["sum_decode_kv_tokens"]
        assert short == row["point"]["batch_size"]
        assert record.point_problem(row["point"], built) == "measured_decode_context_mismatch"


def test_the_rows_of_a_run_are_held_in_their_order():
    rows = _measurements("decode")
    with pytest.raises(ValueError, match="benchmark_id=2, rank 0: completed_points_before is 1, the row is number 0"):
        record.check_rows([rows[1], rows[0], rows[2]], ranks=1, gpu_time=True, repeats=3)
    swapped = copy.deepcopy(rows)
    first, second = (row["rank_fpms"][0]["vllm"]["preparation"] for row in swapped[:2])
    first["completed_points_before"], second["completed_points_before"] = 1, 0
    with pytest.raises(ValueError, match="benchmark_id=1, rank 0: sample 0: the forward index .* does not rise"):
        record.check_rows([swapped[1], swapped[0], swapped[2]], ranks=1, gpu_time=True, repeats=3)
