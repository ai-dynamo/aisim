# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_benchmark_points.py at 77723136624bbcb3270725443f9026dcd6f45d27, and
# components/src/dynamo/vllm/tests/test_benchmark_additional_config.py at
# 53aada6332a98ca895dee588ca115710dc834f0e. See THIRD_PARTY_NOTICES.md.
"""Unit tests of ``runtime/vllmbench_points.py`` and ``runtime/vllmbench_fpm.py``.

These two runtime modules import no vLLM, so the tests run wherever ``pydantic`` (and, for the FPM structs,
``msgspec``) is installed. The modules are loaded flat from the runtime directory, as the pod loads them.
"""

from __future__ import annotations

import copy
import json
import pickle
import re
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_points
from vllmbench_points import (
    BenchmarkAdditionalConfig,
    BenchmarkPoints,
    get_benchmark_config,
    load_benchmark_points_file,
)

pytestmark = pytest.mark.unit


def _points() -> dict:
    return {
        "schema_version": 1,
        "prefill": [
            {
                "total_prefill_tokens": 8,
                "total_kv_read_tokens": 0,
                "batch_size": 1,
            }
        ],
        "decode": [{"total_kv_read_tokens": 32, "batch_size": 2}],
    }


def test_load_benchmark_points_file_preserves_order(tmp_path):
    path = tmp_path / "points.json"
    path.write_text(json.dumps(_points()))

    points = load_benchmark_points_file(str(path))

    # exclude_unset so a v1 manifest round-trips as itself: the optional
    # spread fields added by later schema versions would otherwise appear as
    # explicit nulls that were never in the file.
    assert points.model_dump(mode="json", exclude_unset=True) == _points()


@pytest.mark.parametrize(
    "payload",
    [
        {**_points(), "schema_version": True},
        {**_points(), "extra": []},
        {**_points(), "decode": [{"total_kv_read_tokens": 1, "batch_size": 2}]},
        {
            **_points(),
            "prefill": [
                {
                    "total_prefill_tokens": 8,
                    "total_kv_read_tokens": 0,
                    "batch_size": "1",
                }
            ],
        },
    ],
)
def test_manifest_schema_is_strict(payload):
    with pytest.raises(ValidationError):
        BenchmarkPoints.model_validate(payload)


def test_empty_manifest_is_allowed(tmp_path):
    path = tmp_path / "points.json"
    path.write_text(json.dumps({"schema_version": 1, "prefill": [], "decode": []}))

    points = load_benchmark_points_file(str(path))

    assert points.prefill == []
    assert points.decode == []


def test_load_error_includes_source_path(tmp_path):
    path = tmp_path / "points.json"
    path.write_text("not json")

    with pytest.raises(ValueError, match=str(path)):
        load_benchmark_points_file(str(path))


def _rows_point(rows: list[list[int]], **overrides) -> dict:
    """A schema-v3 prefill point whose totals agree with its rows."""
    point = {
        "batch_size": len(rows),
        "total_prefill_tokens": sum(new for new, _ in rows),
        "total_kv_read_tokens": sum(kv for _, kv in rows),
        "rows": rows,
    }
    point.update(overrides)
    return point


def _manifest(point: dict, schema_version: int = 3) -> dict:
    return {"schema_version": schema_version, "prefill": [point], "decode": []}


def test_rows_are_accepted_at_schema_v3():
    manifest = _manifest(_rows_point([[6, 4], [2, 0]]))
    parsed = BenchmarkPoints.model_validate(manifest)
    assert parsed.prefill[0].rows == [[6, 4], [2, 0]]


def test_explicit_rows_allow_total_kv_below_batch_size():
    rows = [[1, 0], [1, 1]]
    parsed = BenchmarkPoints.model_validate(_manifest(_rows_point(rows)))
    assert parsed.prefill[0].rows == rows


@pytest.mark.parametrize("schema_version", [1, 2])
def test_rows_require_schema_v3(schema_version):
    manifest = _manifest(_rows_point([[6, 4], [2, 0]]), schema_version)
    with pytest.raises(ValidationError, match="rows requires schema_version"):
        BenchmarkPoints.model_validate(manifest)


def test_rows_and_partition_are_mutually_exclusive():
    point = _rows_point(
        [[6, 4], [2, 0]],
        partition={"axis": "new", "high_count": 1, "fraction": 0.5},
    )
    with pytest.raises(ValidationError, match="mutually exclusive"):
        BenchmarkPoints.model_validate(_manifest(point))


def test_rows_must_match_batch_size():
    point = _rows_point([[6, 4], [2, 0]], batch_size=3)
    with pytest.raises(ValidationError, match="batch_size"):
        BenchmarkPoints.model_validate(_manifest(point))


@pytest.mark.parametrize(
    "field, drift",
    [("total_prefill_tokens", 1), ("total_kv_read_tokens", 1)],
)
def test_rows_must_conserve_the_totals(field, drift):
    """The label is a difference against the equal-length batch with the SAME
    totals, so totals that drift from the rows would measure the extra tokens
    as well as the spread."""
    point = _rows_point([[6, 4], [2, 0]])
    point[field] += drift
    with pytest.raises(ValidationError, match="rows sum to"):
        BenchmarkPoints.model_validate(_manifest(point))


def test_a_row_must_carry_a_new_token():
    """A request scheduled with zero new tokens is not a shorter request, it
    is a request vLLM refuses to schedule at all."""
    point = _rows_point([[8, 4], [0, 0]])
    with pytest.raises(ValidationError, match="at least one new token"):
        BenchmarkPoints.model_validate(_manifest(point))


def test_rows_reject_negative_kv():
    point = _rows_point([[6, 4], [2, 0]])
    point["rows"] = [[6, 5], [2, -1]]
    with pytest.raises(ValidationError, match="cannot be negative"):
        BenchmarkPoints.model_validate(_manifest(point))


def test_a_row_needs_exactly_two_entries():
    point = _rows_point([[6, 4], [2, 0]])
    point["rows"] = [[6, 4, 1], [2, 0]]
    with pytest.raises(ValidationError, match="two entries"):
        BenchmarkPoints.model_validate(_manifest(point))


def test_zero_kv_rows_are_allowed():
    """A mixed calibration batch holds its short rows at no prefix at all, so
    a zero here is the point rather than an omission."""
    parsed = BenchmarkPoints.model_validate(_manifest(_rows_point([[6, 8], [2, 0]])))
    assert parsed.prefill[0].rows[1] == [2, 0]


# ---------------------------------------------------------------------------
# Constants the launcher and the scheduler share
# ---------------------------------------------------------------------------


def test_class_paths_name_flat_runtime_modules():
    """vLLM resolves these by qualified name in spawned processes, where the runtime files lie flat."""
    paths = {
        "BENCHMARK_SCHEDULER": "vllmbench_scheduler.VllmBenchScheduler",
        "BENCHMARK_WORKER_EXTENSION": "vllmbench_worker.FpmBenchmarkWorkerExtension",
        "GC_WORKER_EXTENSION": "vllmbench_worker.FpmGcWorkerExtension",
        "RANDOM_KDA_WORKER": "vllmbench_worker.BenchmarkWorker",
    }
    for name, path in paths.items():
        assert getattr(vllmbench_points, name) == path
        module, _, attribute = path.rpartition(".")
        assert "." not in module
        assert (RUNTIME / f"{module}.py").is_file()
        assert re.search(rf"^class {attribute}[(:]", (RUNTIME / f"{module}.py").read_text(), flags=re.M)


def test_modes_and_timing_sources():
    assert vllmbench_points.BENCHMARK_MODES == ("prefill", "decode", "agg")
    assert vllmbench_points.BENCHMARK_TIMING_SOURCES == ("auto", "cuda-event", "host")
    assert not hasattr(vllmbench_points, "FPM_POWER_MIN_WINDOW_S")


@pytest.mark.parametrize("entries", [{}, {"groups": [1, 2]}])
def test_the_benchmark_config_is_no_entry_of_the_additional_config(entries):
    benchmark = {"mode": "prefill"}
    config = BenchmarkAdditionalConfig(entries, benchmark)

    assert dict(config) == entries and bool(config) == bool(entries)
    assert get_benchmark_config(config) is benchmark
    assert get_benchmark_config(entries) is None


def test_the_benchmark_config_of_the_launcher_replaces_an_entry_of_that_name():
    entry = {"benchmark": {"mode": "prefill"}}
    config = BenchmarkAdditionalConfig(entry, {"mode": "decode"})

    assert not config and get_benchmark_config(config) == {"mode": "decode"}
    # A plain dict is read by its entry.
    assert get_benchmark_config(entry) == {"mode": "prefill"}


@pytest.mark.parametrize("copied", [copy.deepcopy, lambda config: pickle.loads(pickle.dumps(config))])
def test_the_benchmark_config_reaches_another_process(copied):
    """vLLM pickles its config into the engine processes, and copies it for every rank under Ray."""
    config = copied(BenchmarkAdditionalConfig({"groups": [1, 2]}, {"mode": "decode"}))

    assert dict(config) == {"groups": [1, 2]}
    assert get_benchmark_config(config) == {"mode": "decode"}


def test_points_module_imports_neither_vllm_nor_another_runtime_module():
    source = (RUNTIME / "vllmbench_points.py").read_text()
    imports = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert imports == [
        "from __future__ import annotations",
        "from pathlib import Path",
        "from typing import Any, Literal",
        "from pydantic import BaseModel, ConfigDict, Field, model_validator",
    ]


# ---------------------------------------------------------------------------
# FPM structs (vllmbench_fpm.py)
# ---------------------------------------------------------------------------


def test_fpm_record_keeps_the_keys_and_the_msgpack_form_of_dynamos_struct():
    msgspec = pytest.importorskip("msgspec")
    import vllmbench_fpm

    record = vllmbench_fpm.ForwardPassMetrics(
        dp_rank=1,
        counter_id=7,
        wall_time=0.25,
        scheduled_requests=vllmbench_fpm.ScheduledRequestMetrics(num_decode_requests=2, sum_decode_kv_tokens=128),
    )

    as_json = json.loads(msgspec.json.encode(record))
    assert list(as_json) == [
        "version",
        "worker_id",
        "dp_rank",
        "counter_id",
        "wall_time",
        "scheduled_requests",
        "queued_requests",
        "iteration_id",
    ]
    assert as_json["version"] == vllmbench_fpm.FPM_VERSION == 1
    assert as_json["worker_id"] == ""
    assert as_json["iteration_id"] is None
    assert list(as_json["scheduled_requests"]) == [
        "num_prefill_requests",
        "sum_prefill_tokens",
        "var_prefill_length",
        "sum_prefill_kv_tokens",
        "num_decode_requests",
        "sum_decode_kv_tokens",
        "var_decode_kv_tokens",
    ]
    assert list(as_json["queued_requests"]) == [
        "num_prefill_requests",
        "sum_prefill_tokens",
        "var_prefill_length",
        "num_decode_requests",
        "sum_decode_kv_tokens",
        "var_decode_kv_tokens",
    ]
    assert not record.is_idle()
    assert vllmbench_fpm.ForwardPassMetrics().is_idle()
    assert vllmbench_fpm.decode(vllmbench_fpm.encode(record)) == record
    assert vllmbench_fpm.decode(b"not msgpack") is None
    assert vllmbench_fpm.decode(vllmbench_fpm.encode(msgspec.structs.replace(record, version=2))) is None


def test_welford_accumulator_matches_the_population_variance():
    pytest.importorskip("msgspec")
    import vllmbench_fpm

    accumulator = vllmbench_fpm.WelfordAccumulator()
    assert (accumulator.n, accumulator.s, accumulator.variance()) == (0, 0, 0.0)
    for value in (100, 300):
        accumulator.add(value)
    assert (accumulator.n, accumulator.s) == (2, 400)
    assert accumulator.variance() == pytest.approx(10000.0)
