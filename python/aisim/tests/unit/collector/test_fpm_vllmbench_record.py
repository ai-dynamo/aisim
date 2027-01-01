# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The step record of AISim's vLLM self-benchmark (``runtime/vllmbench_record.py``): which passes of a point count,
what a row says about its cached state, and which rows are refused.

No vLLM and no GPU is involved. Every time value in this file is FAKE: it was typed in to exercise the arithmetic
and was never measured on an engine. ``test_fpm_vllmbench_real_fixture.py`` holds the module to recorded passes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import vllmbench_record as record

from .test_fpm_selfbench_contract import rank_result, request_document

pytestmark = pytest.mark.unit

RUNTIME = Path(record.__file__).resolve().parent
PROMPTS = {"sha256": "ab" * 32}


def _point(phase="decode", benchmark_id=1, stamp=None, *, batch=4, total=64):
    return {
        "point_type": phase,
        "benchmark_id": benchmark_id,
        "batch_size": batch,
        "total_prefill_tokens": total if phase == "prefill" else 0,
        "total_kv_read_tokens": (0 if stamp is None else 32) if phase == "prefill" else total,
        "sample_reasons": ["capture", *([stamp] if stamp else [])],
    }


def _counters(point, index):
    """The counters of pass ``index`` of a point: a decode pass reads one token per request more than the last."""
    expected = contract.expected_scheduled_requests(point)
    if point["point_type"] == "decode":
        expected["sum_decode_kv_tokens"] += (index - 1) * point["batch_size"]
    return {**expected, "var_prefill_length": 0.0, "var_decode_kv_tokens": 0.25}


def _record(point, wall_times, gpu_times=None, *, planned=None, rank=0, position=0, forward=10):
    """A step record from FAKE times in milliseconds; the passes follow each other without a gap."""
    passes, clock = [], 1000.0 + forward
    for index, wall_time in enumerate(wall_times):
        end = clock + wall_time / 1000.0
        passes.append(
            record.pass_record(
                start=clock,
                end=end,
                basis="inter_output" if index else "schedule_to_output",
                forward_index=forward + index,
                scheduled=_counters(point, index),
                graph={"mode": "FULL", "unpadded_tokens": 4, "padded_tokens": 8, "paddings": 4},
            )
        )
        clock = end
    return record.step_record(
        benchmark_id=point["benchmark_id"],
        dp_rank=rank,
        passes=passes,
        iterations=None if gpu_times is None else [(forward + 5 + i, time) for i, time in enumerate(gpu_times)],
        planned_samples=len(wall_times) if planned is None else planned,
        prompts={**PROMPTS, "requests": point["batch_size"]},
        preparation={"completed_points_before": position, "warmup_records_before": 2},
    )


def _measurement(point, records):
    return {"point": point, "state": "real", "state_method": "real_kv", "rank_fpms": dict(enumerate(records))}


def _run(gpu=True):
    """The rows of a FAKE run on two ranks: a prefill point, a repeated decode point and one that ran two passes."""
    points = [_point("prefill", 1), _point("decode", 2), _point("decode", 3)]
    walls = [[8.0], [5.0, 2.0, 4.0, 3.0], [5.0, 2.0]]
    gpus = [[7.0], [4.0, 1.5, 1.0, 2.0], [4.0, 2.5]]
    rows = []
    for position, (point, wall_times, gpu_times) in enumerate(zip(points, walls, gpus, strict=True)):
        rows.append(
            _measurement(
                point,
                [
                    _record(
                        point,
                        wall_times,
                        gpu_times if gpu else None,
                        rank=rank,
                        position=position,
                        forward=10 * (position + 1),
                    )
                    for rank in range(2)
                ],
            )
        )
    return rows


def _check(rows, gpu=True, ranks=2, repeats=3):
    record.check_rows(rows, ranks=ranks, gpu_time=gpu, repeats=repeats)


# ---------------------------------------------------------------------------------------------------------------
# The module in the pod
# ---------------------------------------------------------------------------------------------------------------


def test_the_module_loads_from_the_staged_folder_without_aisim_or_vllm():
    code = (
        f"import sys; sys.path.insert(0, {str(RUNTIME)!r}); import vllmbench_record; "
        "names = {name.partition('.')[0] for name in sys.modules}; "
        "print(sorted(names & {'aisim', 'collector', 'vllm', 'torch', 'numpy', 'msgspec'}))"
    )
    done = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


# ---------------------------------------------------------------------------------------------------------------
# Passes and prompts
# ---------------------------------------------------------------------------------------------------------------


def test_a_pass_keeps_its_interval_its_counters_and_its_graph():
    point = _point()
    noted = record.pass_record(
        start=10.0,
        end=10.5,
        basis="inter_output",
        forward_index=7,
        scheduled={**_counters(point, 1), "another": 1},
        graph={"mode": "FULL", "unpadded_tokens": 4, "padded_tokens": 8, "paddings": 4, "another": 1},
    )
    assert noted == {
        "wall_time": 0.5,
        "basis": "inter_output",
        "start": 10.0,
        "end": 10.5,
        "forward_index": 7,
        "scheduled": {
            "num_prefill_requests": 0,
            "sum_prefill_tokens": 0,
            "var_prefill_length": 0.0,
            "sum_prefill_kv_tokens": 0,
            "num_decode_requests": 4,
            "sum_decode_kv_tokens": 64,
            "var_decode_kv_tokens": 0.25,
        },
        "graph": {"mode": "FULL", "unpadded_tokens": 4, "padded_tokens": 8, "paddings": 4},
    }


def test_a_pass_without_a_start_is_refused():
    with pytest.raises(ValueError, match="forward pass 7: a pass of a point needs its start and its end"):
        record.pass_record(
            start=None,
            end=1.0,
            basis="schedule_to_output",
            forward_index=7,
            scheduled=_counters(_point(), 0),
            graph=None,
        )


def test_the_prompt_digest_is_that_of_the_token_ids_in_slot_order():
    prompts = [[1, 2, 3], [70000]]
    entries = [
        {
            "num_tokens": len(tokens),
            "sha256": hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest(),
            "slot": slot,
        }
        for slot, tokens in enumerate(prompts)
    ]
    text = json.dumps(entries, separators=(",", ":"))
    assert record.prompt_evidence(prompts) == {"sha256": hashlib.sha256(text.encode()).hexdigest(), "requests": 2}
    assert record.prompt_evidence(prompts[::-1])["sha256"] != record.prompt_evidence(prompts)["sha256"]


# ---------------------------------------------------------------------------------------------------------------
# Which passes count
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("planned", "ran", "method", "kept"),
    [
        (1, 1, "single_sample", [0]),
        (2, 2, "single_sample", [1]),
        (3, 3, "upper_median", [1, 2]),
        (4, 4, "upper_median", [1, 2, 3]),
        # A repeat that ran out of blocks: the steady passes that ran count.
        (4, 3, "upper_median", [1, 2]),
        (4, 2, "upper_median", [1]),
        # The admission pass alone.
        (4, 1, "single_sample", [0]),
        (2, 1, "single_sample", [0]),
    ],
)
def test_the_estimate_keeps_the_steady_passes(planned, ran, method, kept):
    point = _point("prefill" if planned == 1 else "decode")
    built = _record(point, [9.0, 2.0, 3.0, 4.0][:ran], planned=planned)
    assert built["estimate"]["method"] == method
    assert built["estimate"]["sample_indices"] == kept
    assert built["estimate"]["repeats"] == 0
    assert built["wall_time"] == built["samples"][kept[len(kept) // 2]]["wall_time"]
    assert [sample["index"] for sample in built["samples"]] == list(range(ran))
    assert built["vllm"]["planned_samples"] == planned


def test_the_two_medians_are_taken_on_their_own_and_the_counters_are_those_of_the_first_kept_pass():
    point = _point()
    built = _record(point, [5.0, 2.0, 4.0, 3.0], [4.0, 1.5, 1.0, 2.0])
    walls = [sample["wall_time"] for sample in built["samples"]]
    # The wall time is that of pass 3, the GPU time that of pass 1.
    assert built["wall_time"] == walls[3]
    assert built["gpu_time"] == built["samples"][1]["gpu_time"] == 1.5 / 1000.0
    # The spread is that of the time the run publishes.
    assert built["estimate"]["spread"] == pytest.approx((2.0 - 1.0) / 1.5)
    assert built["scheduled_requests"] == contract.expected_scheduled_requests(point)
    assert built["vllm"]["scheduled"][3]["sum_decode_kv_tokens"] == 64 + 2 * 4
    assert built["vllm"]["elapsed_ms"] == [4.0, 1.5, 1.0, 2.0]
    assert built["vllm"]["iteration_index"] == [15, 16, 17, 18]
    assert built["vllm"]["forward_index"] == [10, 11, 12, 13]


def test_an_even_number_of_steady_passes_gives_the_upper_median():
    built = _record(_point(), [5.0, 2.0, 4.0], [4.0, 1.0, 3.0])
    assert built["wall_time"] == built["samples"][2]["wall_time"]
    assert built["gpu_time"] == 3.0 / 1000.0


def test_a_record_on_the_host_clock_holds_no_gpu_time():
    built = _record(_point(), [5.0, 2.0])
    assert "gpu_time" not in built
    assert all("gpu_time" not in sample for sample in built["samples"])
    assert built["vllm"]["iteration_index"] is None
    assert built["vllm"]["elapsed_ms"] is None
    assert built["estimate"]["spread"] is None


def test_a_pass_without_a_reported_graph_stays_without_one():
    noted = record.pass_record(
        start=1.0,
        end=2.0,
        basis="schedule_to_output",
        forward_index=0,
        scheduled=_counters(_point("prefill"), 0),
        graph=None,
    )
    built = record.step_record(
        benchmark_id=1,
        dp_rank=0,
        passes=[noted],
        iterations=None,
        planned_samples=1,
        prompts={**PROMPTS, "requests": 4},
        preparation={"completed_points_before": 0, "warmup_records_before": 0},
    )
    assert built["samples"][0]["graph"] is None
    assert built["vllm"]["graphs"] == [None]
    _check([_measurement(_point("prefill"), [built])], gpu=False, ranks=1)


def test_no_pass_gives_no_record():
    assert _record(_point(), [], planned=2) is None


@pytest.mark.parametrize(
    ("walls", "gpus", "message"),
    [
        ([0.0], None, "benchmark_id=1: pass 0 has no positive wall_time: 0.0"),
        ([5.0, 2.0], [4.0, 0.0], "benchmark_id=1: pass 1 has no positive gpu_time: 0.0"),
        ([5.0, 2.0], [4.0, float("nan")], "benchmark_id=1: pass 1 has no positive gpu_time: nan"),
        ([5.0, 2.0], [4.0], "benchmark_id=1: 1 iteration records for 2 passes"),
    ],
)
def test_a_pass_without_a_time_is_refused(walls, gpus, message):
    with pytest.raises(ValueError, match=message):
        _record(_point(), walls, gpus)


@pytest.mark.parametrize("gpu", [True, False])
def test_the_contract_accepts_the_records(gpu):
    points = [_point("prefill", 1), _point("prefill", 2, "prefill_real_seed"), _point("decode", 3, "kvwarm_real_kv")]
    document = request_document()
    if gpu:
        document["measurement"] = {"clock": "gpu"}
    payload = rank_result(document, points=points, with_gpu_time=gpu)
    for position, row in enumerate(payload["results"]):
        times = [5.0] if row["point"]["point_type"] == "prefill" else [5.0, 2.0, 4.0, 3.0]
        gpus = [time / 2 for time in times] if gpu else None
        row["fpms"] = [_record(row["point"], times, gpus, position=position, forward=10 * position)]
        row["state"], row["state_method"] = record.row_state(row["point"], None)
    contract.validate_result(json.loads(json.dumps(payload)))
    assert record.measurements_of([payload]) == [
        {key: row[key] for key in ("point", "state", "state_method")} | {"rank_fpms": {0: row["fpms"][0]}}
        for row in payload["results"]
    ]
    _check(record.measurements_of([payload]), gpu, ranks=1)


# ---------------------------------------------------------------------------------------------------------------
# The row
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("phase", "stamp", "skip_reason", "random_state", "row"),
    [
        ("prefill", None, None, False, ("not_applicable", None)),
        ("prefill", "prefill_real_seed", None, False, ("real", "real_prefix")),
        ("prefill", "prefill_fake_prefix", None, True, ("synthetic", "fake_prefix")),
        ("decode", "kvwarm_real_kv", None, False, ("real", "real_kv")),
        ("decode", "kvwarm_real_kv", None, True, ("real", "real_attention_kv_random_kda")),
        ("decode", "kvwarm_fake_fallback", None, False, ("synthetic", "fake_fallback")),
        ("decode", "kvwarm_fake_fallback", None, True, ("synthetic", "fake_attention_kv_random_kda")),
        ("decode", None, "flag_off", False, ("synthetic", "skip:flag_off")),
        ("decode", None, "prefix_caching_disabled", True, ("synthetic", "skip:prefix_caching_disabled")),
    ],
)
def test_the_state_of_a_row_follows_its_stamp(phase, stamp, skip_reason, random_state, row):
    assert record.row_state(_point(phase, stamp=stamp), skip_reason, random_state=random_state) == row


def test_a_decode_point_without_a_stamp_needs_a_reason():
    with pytest.raises(ValueError, match="benchmark_id=9: a decode point without a stamp needs the reason"):
        record.row_state(_point(benchmark_id=9), None)


@pytest.mark.parametrize(
    ("phase", "changes", "reason"),
    [
        ("decode", {}, None),
        ("prefill", {}, None),
        ("decode", {"num_decode_requests": 3}, "measured_batch_size_mismatch"),
        ("prefill", {"num_prefill_requests": 3, "sum_prefill_tokens": 1}, "measured_batch_size_mismatch"),
        ("prefill", {"sum_prefill_tokens": 63, "sum_prefill_kv_tokens": 1}, "measured_prefill_tokens_mismatch"),
        ("prefill", {"sum_prefill_kv_tokens": 16}, "measured_kv_read_mismatch"),
        ("decode", {"sum_decode_kv_tokens": 60}, "measured_decode_context_mismatch"),
        # A step that ran another phase beside its own is not the planned one either.
        ("decode", {"num_prefill_requests": 1, "sum_prefill_tokens": 8}, "measured_batch_size_mismatch"),
    ],
)
def test_a_step_off_its_point_has_a_reason(phase, changes, reason):
    point = _point(phase)
    built = _record(point, [5.0] if phase == "prefill" else [5.0, 2.0])
    built["scheduled_requests"].update(changes)
    assert record.point_problem(point, built) == reason


def test_a_point_without_a_record_and_one_with_its_admission_pass_alone_are_refused():
    assert record.point_problem(_point(), None) == "no_step_record_before_deadline"
    assert record.point_problem(_point(), _record(_point(), [5.0], planned=4)) == "measured_decode_context_mismatch"


# ---------------------------------------------------------------------------------------------------------------
# The rows of a run
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("gpu", [True, False])
def test_the_rows_of_a_run_are_accepted_before_and_after_json(gpu):
    rows = _run(gpu)
    _check(rows, gpu)
    texts = json.loads(json.dumps(rows))
    for row in texts:
        row["rank_fpms"] = {int(rank): fpm for rank, fpm in row["rank_fpms"].items()}
    assert texts == rows
    _check(texts, gpu)


def test_the_gpu_time_of_a_steady_pass_may_exceed_the_time_between_two_outputs():
    point = _point()
    _check([_measurement(point, [_record(point, [5.0, 2.0], [4.0, 9.0])])], ranks=1)


def test_the_measurements_of_all_ranks_come_from_the_rank_results():
    rows = _run()
    payloads = [
        {
            "results": [
                {key: row[key] for key in ("point", "state", "state_method")} | {"fpms": [row["rank_fpms"][rank]]}
                for row in rows
            ]
        }
        for rank in range(2)
    ]
    assert record.measurements_of(payloads) == rows
    other = copy.deepcopy(payloads)
    other[1]["results"][2]["state"] = "synthetic"
    with pytest.raises(ValueError, match=r"results\[2\]: rank 1 holds another point or state than rank 0"):
        record.measurements_of(other)
    del other[1]["results"][2]
    with pytest.raises(ValueError):
        record.measurements_of(other)


def _set(*path_and_value):
    """A change of the record of rank 1 of the second row, whose point ran four passes."""
    *path, last, value = path_and_value

    def change(fpm):
        for key in path:
            fpm = fpm[key]
        fpm[last] = value(fpm[last]) if callable(value) else value

    return change


def _drop(*path):
    *path, last = path

    def change(fpm):
        for key in path:
            fpm = fpm[key]
        del fpm[last]

    return change


def _both(*changes):
    def change(fpm):
        for one in changes:
            one(fpm)

    return change


GPU_REFUSALS = [
    (_drop("vllm"), "a step record must have"),
    (_drop("gpu_time"), "a step record must have"),
    (_set("samples", []), "samples must hold at least one sample"),
    (_drop("vllm", "prompts"), "vllm must have exactly the keys forward_index"),
    (_set("vllm", "another", "x"), "vllm must have exactly the keys forward_index"),
    (_set("vllm", "graphs", lambda value: value[:3]), "vllm.graphs must hold one entry for each of 4 samples"),
    (_set("vllm", "forward_index", None), "vllm.forward_index must hold one entry"),
    (_set("vllm", "iteration_index", None), "vllm.iteration_index must hold one entry"),
    (_set("vllm", "elapsed_ms", None), "vllm.elapsed_ms must hold one entry"),
    (_set("vllm", "elapsed_ms", 1, "1.5"), "vllm.elapsed_ms must hold floats above zero"),
    (_set("vllm", "forward_index", 0, True), "vllm.forward_index must hold counts"),
    (_drop("vllm", "scheduled", 1, "var_prefill_length"), r"vllm.scheduled\[1\] must have exactly the keys"),
    (
        _set("vllm", "scheduled", 1, "var_prefill_length", -1.0),
        r"vllm.scheduled\[1\].var_prefill_length must be a variance",
    ),
    (
        _set("vllm", "scheduled", 1, "sum_prefill_tokens", 0.0),
        r"vllm.scheduled\[1\].sum_prefill_tokens must be a count",
    ),
    (_set("vllm", "graphs", 2, {"paddings": 0}), r"vllm.graphs\[2\] must have exactly the keys"),
    (_set("vllm", "graphs", 2, "paddings", -4), r"vllm.graphs\[2\] must hold counts"),
    (_set("vllm", "graphs", 2, "paddings", 3), "sample 2: the paddings are not the padded tokens less"),
    (_set("vllm", "graphs", 2, None), "sample 2: the graph mode and the graph numbers"),
    (_set("samples", 2, "graph", None), "sample 2: the graph mode and the graph numbers"),
    (_set("vllm", "prompts", "sha256", "AB" * 32), "vllm.prompts.sha256 must be a SHA-256"),
    (_set("vllm", "prompts", "requests", 3), "the prompts are those of 3 requests, the point has 4"),
    (_set("vllm", "preparation", {}), "vllm.preparation must have exactly the keys"),
    (_set("vllm", "preparation", "warmup_records_before", None), "vllm.preparation must hold counts"),
    (_set("vllm", "preparation", "completed_points_before", 0), "completed_points_before is 0, the row is number 1"),
    (_set("vllm", "planned_samples", 5), "planned_samples is 5, a decode point plans 2 to 4"),
    (_set("vllm", "planned_samples", 1), "planned_samples is 1, a decode point plans 2 to 4"),
    (_set("vllm", "planned_samples", 3), "holds 4 samples, the point planned 3 and needs at least 2"),
    (_set("estimate", "method", "single_sample"), r"the estimate must be the upper_median of the samples \[1, 2, 3\]"),
    (_set("estimate", "sample_indices", [0, 1, 2]), "the estimate must be the upper_median"),
    (_set("estimate", "repeats", 1), "the estimate must be the upper_median"),
    (_set("wall_time", lambda value: value * 2), "wall_time is .*, the upper_median of the samples"),
    (_set("gpu_time", lambda value: value * 2), "gpu_time is .*, the upper_median of the samples"),
    (_set("vllm", "forward_index", [20, 21, 21, 23]), "sample 2: the forward index 21 does not rise from 21"),
    (_set("vllm", "forward_index", [10, 21, 22, 23]), "sample 0: the forward index 10 does not rise from 10"),
    (_set("vllm", "iteration_index", [25, 27, 26, 28]), "sample 2: the iteration index 26 does not rise from 27"),
    (_set("vllm", "iteration_index", [15, 26, 27, 28]), "sample 0: the iteration index 15 does not rise from 15"),
    (_set("samples", 0, "basis", "inter_output"), "sample 0: the basis must be 'schedule_to_output'"),
    (_set("samples", 3, "basis", "schedule_to_output"), "sample 3: the basis must be 'inter_output'"),
    (_set("samples", 3, "end", lambda value: value + 1e-6), "sample 3: the wall time .* is not the time from"),
    (_set("samples", 3, "start", None), "sample 3: the wall time .* is not the time from None"),
    (_drop("samples", 3, "gpu_time"), "sample 3 must have wall_time, basis, start, end, graph, gpu_time"),
    (_set("vllm", "elapsed_ms", 0, 4.1), "sample 0: the GPU time 0.004 s is not that of its iteration record, 4.1 ms"),
    (
        _both(_set("vllm", "elapsed_ms", 0, 6.5), _set("samples", 0, "gpu_time", 0.0065)),
        "sample 0: the GPU time 0.0065 s exceeds the host interval",
    ),
    (_set("scheduled_requests", "sum_decode_kv_tokens", 68), "scheduled_requests must be the counters of sample 1"),
    (
        _both(
            _set("vllm", "scheduled", 3, "num_decode_requests", 1),
            _set("vllm", "scheduled", 3, "sum_decode_kv_tokens", 18),
        ),
        "sample 3 ran num_prefill_requests 0, num_decode_requests 1, sum_decode_kv_tokens 18; beside sample 1 it must",
    ),
    (_set("vllm", "scheduled", 2, "sum_decode_kv_tokens", 64), "sample 2 ran .* beside sample 1 it must be 0, 4, 68"),
    (_set("vllm", "scheduled", 0, "num_prefill_requests", 1), "sample 0 ran num_prefill_requests 1"),
    (
        _both(
            _set("samples", 3, "start", lambda value: value + 1.0), _set("samples", 3, "end", lambda value: value + 1.0)
        ),
        "sample 3 does not start where the sample before it ends",
    ),
]


@pytest.mark.parametrize(("change", "message"), GPU_REFUSALS, ids=[message[:60] for _change, message in GPU_REFUSALS])
def test_a_wrong_row_is_refused_with_its_point_and_its_rank(change, message):
    rows = _run()
    change(rows[1]["rank_fpms"][1])
    with pytest.raises(ValueError, match=f"^benchmark_id=2, rank 1: {message}"):
        _check(rows)


@pytest.mark.parametrize("key", ["iteration_index", "elapsed_ms"])
def test_an_iteration_record_on_the_host_clock_is_refused(key):
    rows = _run(gpu=False)
    rows[1]["rank_fpms"][1]["vllm"][key] = [1, 2, 3, 4]
    with pytest.raises(ValueError, match="benchmark_id=2, rank 1: a run on the host clock holds no iteration record"):
        _check(rows, gpu=False)


def test_a_decode_row_needs_a_steady_pass_and_a_prefill_row_has_one_pass():
    decode, prefill = _point(), _point("prefill")
    with pytest.raises(ValueError, match="rank 0: holds 1 samples, the point planned 4 and needs at least 2"):
        _check([_measurement(decode, [_record(decode, [5.0], planned=4)])], gpu=False, ranks=1)
    with pytest.raises(ValueError, match="rank 0: planned_samples is 2, a prefill point plans 1 to 1"):
        _check([_measurement(prefill, [_record(prefill, [5.0, 2.0])])], gpu=False, ranks=1)


@pytest.mark.parametrize("ranks", [1, 3])
def test_a_row_holds_the_record_of_every_rank(ranks):
    with pytest.raises(ValueError, match=f"benchmark_id=1: must hold one step record for each of the {ranks} ranks"):
        _check(_run(), ranks=ranks)


def test_a_refused_row_leaves_the_checker_as_it_was():
    rows = _run()
    checker = record.RowChecker(ranks=2, gpu_time=True, repeats=3)
    checker.add(rows[0])
    wrong = copy.deepcopy(rows[1])
    wrong["rank_fpms"][1]["wall_time"] = 1.0
    with pytest.raises(ValueError, match="benchmark_id=2, rank 1: wall_time"):
        checker.add(wrong)
    checker.add(rows[1])
    checker.add(rows[2])
    # The same row again: neither its place nor its indices are those of a next row.
    with pytest.raises(ValueError, match="benchmark_id=3, rank 0"):
        checker.add(rows[2])
