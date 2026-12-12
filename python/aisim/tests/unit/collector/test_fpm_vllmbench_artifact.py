# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The tests above the line "GPU timing" are modified from ai-dynamo/dynamo (Apache-2.0,
# https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/tests/test_vllm_worker_factory.py at
# 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.

"""CPU-only tests of ``runtime/vllmbench_artifact.py``. No vLLM, no GPU and no engine are involved.

The module is loaded flat from the runtime directory, as the pod loads it. Every rank artifact, FPM and time
value in this file is FAKE: it was typed in to exercise the validation and the merge, and was never measured on
an engine. The engine client of the probe tests is a FAKE object with a ``collective_rpc`` coroutine.

The first part ports the tests Dynamo keeps for the same functions in its ``worker_factory.py``: the wait for
the rank files, the status and coverage rules, the merge across data-parallel ranks, engine provenance, the
measurement and execution evidence with the host-clock interval check, and the worker-probe sidecar. The second
part covers what this module adds: the GPU-timing keys, the envelope version, the launcher's entry in the rank
files and the merged file, rank files of another form, the engine that ends during the wait, the stale result
files and the launcher's failed rank artifact.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# The pod holds the runtime files flat in one directory and imports them by their plain names. The directory
# goes to the END of the path so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_artifact
from vllmbench_artifact import (
    ENGINE_PROBE_TIMEOUT_SECONDS,
    ENV_FPM_BENCHMARK_OUTPUT_PATH,
    _benchmark_engine_identity,
    attach_engine_resolved,
    benchmark_content_point_key,
    benchmark_worker_probe_path,
    merge_benchmark_rank_results,
    wait_and_load_benchmark,
)

pytestmark = pytest.mark.unit


def _single_rank_benchmark_payload(
    *,
    status: str = "complete",
    expected_points: int = 1,
) -> dict:
    point = {"benchmark_id": 1, "point_type": "decode"}
    fpm = {"counter_id": 1, "dp_rank": 0, "wall_time": 0.01}
    partial = status == "partial"
    return {
        "status": status,
        "valid": not partial,
        "usable": True,
        "stop_reason": "timeout" if partial else None,
        "run_id": "run-1",
        "grid_digest": "grid-1",
        "timing": {
            "started_at": "2026-07-13T12:00:00Z",
            "completed_at": "2026-07-13T12:00:01Z",
            "benchmark_elapsed_seconds": 1.0,
            "measured_iteration_seconds": 0.01,
        },
        "dp": {"rank": 0, "size": 1},
        "coverage": {
            "expected_points": expected_points,
            "completed_points": 1,
            "skipped_points": 0,
        },
        "results": [{"point": point, "fpms": [fpm]}],
        "iteration_groups": [
            {
                "benchmark_id": 1,
                "point": point,
                "expected_dp_ranks": [0],
                "complete": True,
                "wall_time": 0.01,
                "rank_results": [{"dp_rank": 0, "fpms": [fpm]}],
            }
        ],
        "skipped_points": [],
    }


@pytest.mark.asyncio
async def test_wait_and_load_benchmark_rejects_invalid_results(monkeypatch, tmp_path):
    output_path = tmp_path / "benchmark.json"
    output_path.write_text(
        json.dumps(
            {
                "valid": False,
                "coverage": {
                    "expected_points": 2,
                    "completed_points": 1,
                    "skipped_points": 1,
                },
                "skipped_points": [{"reason": "seed_cache_validation_failed"}],
                "missing_phases": ["decode"],
            }
        )
    )
    monkeypatch.setattr("vllmbench_artifact.get_dp_range_for_worker", lambda _config: (0, 1))

    with pytest.raises(RuntimeError, match="incomplete results") as exc_info:
        await wait_and_load_benchmark({"output_path": str(output_path), "timeout": 1}, Mock())
    assert "missing_phases=['decode']" in str(exc_info.value)


@pytest.mark.asyncio
async def test_wait_and_load_benchmark_accepts_timeout_partial(monkeypatch, tmp_path):
    output_path = tmp_path / "benchmark.json"
    output_path.write_text(json.dumps(_single_rank_benchmark_payload(status="partial", expected_points=2)))
    monkeypatch.setattr("vllmbench_artifact.get_dp_range_for_worker", lambda _config: (0, 1))

    merged = await wait_and_load_benchmark({"output_path": str(output_path), "timeout": 1}, Mock())

    assert merged["status"] == "partial"
    assert merged["valid"] is False
    assert merged["usable"] is True
    assert merged["stop_reason"] == "timeout"
    assert merged["coverage"] == {
        "expected_points": 2,
        "completed_points": 1,
        "skipped_points": 0,
    }


@pytest.mark.asyncio
async def test_wait_and_load_benchmark_warns_then_waits_for_partial(monkeypatch, tmp_path, caplog):
    output_path = tmp_path / "benchmark.json"
    payload = _single_rank_benchmark_payload(status="partial", expected_points=2)
    monotonic_times = iter([0.0, 2.0])

    async def finish_current_iteration(_delay):
        output_path.write_text(json.dumps(payload))

    monkeypatch.setattr("vllmbench_artifact.get_dp_range_for_worker", lambda _config: (0, 1))
    monkeypatch.setattr(
        "vllmbench_artifact._time.monotonic",
        lambda: next(monotonic_times, 2.0),
    )
    monkeypatch.setattr("vllmbench_artifact.asyncio.sleep", finish_current_iteration)
    caplog.set_level(logging.WARNING)

    merged = await wait_and_load_benchmark({"output_path": str(output_path), "timeout": 1}, Mock())

    assert merged["status"] == "partial"
    assert "for the current profiling iteration" in caplog.text
    assert "returned partial results" in caplog.text


@pytest.mark.asyncio
async def test_wait_and_load_benchmark_bounds_post_timeout_grace(monkeypatch, tmp_path, caplog):
    output_path = tmp_path / "benchmark.json"
    monotonic_times = iter([0.0, 2.0, 3.0])

    async def no_result(_delay):
        return None

    monkeypatch.setattr("vllmbench_artifact.get_dp_range_for_worker", lambda _config: (0, 1))
    monkeypatch.setattr("vllmbench_artifact.BENCHMARK_SOFT_TIMEOUT_GRACE_SECONDS", 1)
    monkeypatch.setattr(
        "vllmbench_artifact._time.monotonic",
        lambda: next(monotonic_times, 3.0),
    )
    monkeypatch.setattr("vllmbench_artifact.asyncio.sleep", no_result)
    caplog.set_level(logging.WARNING)

    with pytest.raises(TimeoutError, match="cleanup grace"):
        await wait_and_load_benchmark({"output_path": str(output_path), "timeout": 1}, Mock())

    assert "waiting up to 1s" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation",
    ["partial_valid", "partial_skipped", "complete_invalid", "complete_unusable"],
)
async def test_wait_and_load_benchmark_rejects_inconsistent_status(monkeypatch, tmp_path, mutation):
    output_path = tmp_path / "benchmark.json"
    if mutation in {"complete_invalid", "complete_unusable"}:
        payload = _single_rank_benchmark_payload()
        if mutation == "complete_invalid":
            payload["valid"] = False
        else:
            payload["usable"] = False
    else:
        payload = _single_rank_benchmark_payload(status="partial", expected_points=3)
        if mutation == "partial_valid":
            payload["valid"] = True
        else:
            payload["coverage"]["skipped_points"] = 1
            payload["skipped_points"] = [{"reason": "shape mismatch"}]
    output_path.write_text(json.dumps(payload))
    monkeypatch.setattr("vllmbench_artifact.get_dp_range_for_worker", lambda _config: (0, 1))

    with pytest.raises(RuntimeError, match="incomplete results"):
        await wait_and_load_benchmark({"output_path": str(output_path), "timeout": 1}, Mock())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("skip_reason", "hinted"),
    [("fake_prefix_cache_validation_failed", True), ("shape mismatch", False)],
)
async def test_wait_and_load_benchmark_hints_real_seed_for_fake_prefix_misses(
    monkeypatch, tmp_path, skip_reason, hinted
):
    output_path = tmp_path / "benchmark.json"
    payload = _single_rank_benchmark_payload(expected_points=2)
    payload["coverage"]["skipped_points"] = 1
    payload["skipped_points"] = [{"reason": skip_reason}]
    output_path.write_text(json.dumps(payload))
    monkeypatch.setattr("vllmbench_artifact.get_dp_range_for_worker", lambda _config: (0, 1))

    with pytest.raises(RuntimeError, match="inconsistent complete status") as exc_info:
        await wait_and_load_benchmark({"output_path": str(output_path), "timeout": 1}, Mock())
    assert ("DYN_BENCH_PREFILL_REAL_SEED=on" in str(exc_info.value)) is hinted


@pytest.mark.asyncio
async def test_wait_and_load_benchmark_aggregates_dp_coverage(monkeypatch, tmp_path):
    base_path = tmp_path / "benchmark.json"
    point = {"benchmark_id": 1, "point_type": "prefill"}
    rank_results = [
        {
            "dp_rank": 0,
            "fpms": [{"counter_id": 1, "dp_rank": 0, "wall_time": 0.01}],
        },
        {
            "dp_rank": 1,
            "fpms": [{"counter_id": 1, "dp_rank": 1, "wall_time": 0.02}],
        },
    ]
    iteration_groups = [
        {
            "benchmark_id": 1,
            "point": point,
            "expected_dp_ranks": [0, 1],
            "complete": True,
            "wall_time": 0.02,
            "rank_results": rank_results,
        }
    ]

    def rank_payload(dp_rank: int, wall_time: float) -> dict:
        return {
            "valid": True,
            "run_id": "run-1",
            "grid_digest": "grid-1",
            "timing": {
                "started_at": f"2026-07-10T12:00:0{dp_rank}Z",
                "completed_at": f"2026-07-10T12:00:1{dp_rank}Z",
                "benchmark_elapsed_seconds": 10.0 + dp_rank,
                "measured_iteration_seconds": 0.02,
            },
            "dp": {"rank": dp_rank, "size": 2},
            "coverage": {
                "expected_points": 1,
                "completed_points": 1,
                "skipped_points": 0,
            },
            "results": [
                {
                    "point": point,
                    "fpms": [
                        {
                            "counter_id": 1,
                            "dp_rank": dp_rank,
                            "wall_time": wall_time,
                        }
                    ],
                }
            ],
            "iteration_groups": iteration_groups,
            "skipped_points": [],
        }

    base_path.write_text(json.dumps(rank_payload(0, 0.01)))
    (tmp_path / "benchmark_dp1.json").write_text(json.dumps(rank_payload(1, 0.02)))
    monkeypatch.setattr("vllmbench_artifact.get_dp_range_for_worker", lambda _config: (0, 2))

    merged = await wait_and_load_benchmark({"output_path": str(base_path), "timeout": 1}, Mock())

    assert merged["coverage"] == {
        "expected_points": 2,
        "completed_points": 2,
        "skipped_points": 0,
    }
    assert merged["timing"] == {
        "started_at": "2026-07-10T12:00:01Z",
        "completed_at": "2026-07-10T12:00:11Z",
        "benchmark_elapsed_seconds": 11.0,
        "measured_iteration_seconds": 0.02,
        "rank_benchmark_elapsed_seconds": {"0": 10.0, "1": 11.0},
    }
    assert [result["point"]["dp_rank"] for result in merged["results"]] == [0, 1]
    assert merged["iteration_groups"] == [
        {
            "benchmark_id": 1,
            "point": point,
            "expected_dp_ranks": [0, 1],
            "complete": True,
            "wall_time": 0.02,
            "rank_results": [
                {
                    "dp_rank": 0,
                    "fpms": [{"counter_id": 1, "dp_rank": 0, "wall_time": 0.01}],
                },
                {
                    "dp_rank": 1,
                    "fpms": [{"counter_id": 1, "dp_rank": 1, "wall_time": 0.02}],
                },
            ],
        }
    ]
    merged_path = tmp_path / "benchmark_merged.json"
    assert merged_path.exists()
    assert json.loads(merged_path.read_text()) == merged

    bad_rank = rank_payload(1, 0.02)
    bad_rank["results"][0]["fpms"][0]["counter_id"] = 2
    (tmp_path / "benchmark_dp1.json").write_text(json.dumps(bad_rank))
    with pytest.raises(RuntimeError, match="FPM counter mismatch"):
        await wait_and_load_benchmark({"output_path": str(base_path), "timeout": 1}, Mock())

    partial_ranks = [rank_payload(0, 0.01), rank_payload(1, 0.02)]
    for data in partial_ranks:
        data.update(
            {
                "status": "partial",
                "valid": False,
                "usable": True,
                "stop_reason": "timeout",
            }
        )
        data["coverage"]["expected_points"] = 2
    base_path.write_text(json.dumps(partial_ranks[0]))
    (tmp_path / "benchmark_dp1.json").write_text(json.dumps(partial_ranks[1]))

    partial_merged = await wait_and_load_benchmark({"output_path": str(base_path), "timeout": 1}, Mock())

    assert partial_merged["status"] == "partial"
    assert partial_merged["coverage"] == {
        "expected_points": 4,
        "completed_points": 2,
        "skipped_points": 0,
    }


@pytest.mark.asyncio
async def test_wait_and_load_benchmark_external_dp_keeps_global_group(monkeypatch, tmp_path):
    base_path = tmp_path / "benchmark.json"
    point = {"benchmark_id": 1, "point_type": "decode"}
    rank_results = [
        {
            "dp_rank": 0,
            "fpms": [{"counter_id": 1, "dp_rank": 0, "wall_time": 0.01}],
        },
        {
            "dp_rank": 1,
            "fpms": [{"counter_id": 1, "dp_rank": 1, "wall_time": 0.02}],
        },
    ]
    base_path.write_text(
        json.dumps(
            {
                "valid": True,
                "run_id": "run-1",
                "grid_digest": "grid-1",
                "timing": {
                    "started_at": "2026-07-10T12:00:00Z",
                    "completed_at": "2026-07-10T12:00:10Z",
                    "benchmark_elapsed_seconds": 10.0,
                    "measured_iteration_seconds": 0.02,
                },
                "dp": {"rank": 0, "size": 2},
                "coverage": {
                    "expected_points": 1,
                    "completed_points": 1,
                    "skipped_points": 0,
                },
                "results": [
                    {
                        "point": point,
                        "fpms": rank_results[0]["fpms"],
                    }
                ],
                "iteration_groups": [
                    {
                        "benchmark_id": 1,
                        "point": point,
                        "expected_dp_ranks": [0, 1],
                        "complete": True,
                        "wall_time": 0.02,
                        "rank_results": rank_results,
                    }
                ],
                "skipped_points": [],
            }
        )
    )
    monkeypatch.setattr("vllmbench_artifact.get_dp_range_for_worker", lambda _config: (0, 1))

    merged = await wait_and_load_benchmark({"output_path": str(base_path), "timeout": 1}, Mock())

    assert merged["dp"] == {
        "ranks": [0, 1],
        "source_ranks": [0],
        "managed_size": 1,
        "global_size": 2,
    }
    assert [result["point"]["dp_rank"] for result in merged["results"]] == [0, 1]
    assert merged["coverage"] == {
        "expected_points": 2,
        "completed_points": 2,
        "skipped_points": 0,
    }


def _rank_artifact(dp_rank: int, regime: str) -> dict:
    point = {
        "point_type": "decode",
        "benchmark_id": 1,
        "total_prefill_tokens": 0,
        "total_kv_read_tokens": 64,
        "batch_size": 2,
        "expected_cudagraph_mode": "FULL",
        "expected_capture_size": 2,
        "padding_tokens": 0,
        "sample_reasons": ["explicit"],
        "partition": None,
        "rows": None,
    }
    fpm = {
        "version": 1,
        "worker_id": "w",
        "dp_rank": dp_rank,
        "counter_id": 1,
        "wall_time": 0.01,
        "scheduled_requests": {
            "num_prefill_requests": 0,
            "sum_prefill_tokens": 0,
            "var_prefill_length": 0.0,
            "sum_prefill_kv_tokens": 0,
            "num_decode_requests": 2,
            "sum_decode_kv_tokens": 64,
            "var_decode_kv_tokens": 0.0,
        },
        "queued_requests": {
            "num_prefill_requests": 0,
            "sum_prefill_tokens": 0,
            "var_prefill_length": 0.0,
            "num_decode_requests": 0,
            "sum_decode_kv_tokens": 0,
            "var_decode_kv_tokens": 0.0,
        },
    }
    return {
        "schema_version": 2,
        "artifact_type": "rank",
        "status": "complete",
        "valid": True,
        "usable": True,
        "stop_reason": None,
        "timing_valid": True,
        "run_id": "run",
        "grid_digest": "g" * 64,
        "timing": {
            "started_at": "2026-01-01T00:00:00Z",
            "completed_at": "2026-01-01T00:00:01Z",
            "benchmark_elapsed_seconds": 1.0,
            "measured_iteration_seconds": 0.01,
        },
        "dp": {"rank": dp_rank, "size": 1},
        "coverage": {"expected_points": 1, "completed_points": 1, "skipped_points": 0},
        "results": [{"point": point, "kv_seed_regime": regime, "fpms": [fpm]}],
        "iteration_groups": [
            {
                "benchmark_id": 1,
                "point": point,
                "expected_dp_ranks": [0],
                "complete": True,
                "wall_time": 0.01,
                "rank_results": [{"dp_rank": 0, "fpms": [fpm]}],
            }
        ],
        "skipped_points": [],
        "missing_phases": [],
        "error": None,
    }


def test_merge_benchmark_rank_results_carries_kv_seed_regime(tmp_path):
    artifact = _rank_artifact(0, "fake_fallback")
    merged = merge_benchmark_rank_results([(0, tmp_path / "rank0.json", artifact)], tmp_path / "merged.json")
    assert merged["results"][0]["kv_seed_regime"] == "fake_fallback"
    assert merged["results"][0]["point"]["dp_rank"] == 0


def _engine_block(dp_rank: int, backend: str | None = None) -> dict:
    """Minimal engine block shaped like the one the scheduler writes."""
    return {
        "attention": {
            "backend_requested": backend,
            "backend_resolved": None,
            "resolution": "pending_worker_probe",
        },
        "parallel": {"data_parallel_rank": dp_rank, "tensor_parallel_size": 4},
        "versions": {"vllm": "0.28.0"},
        "resolved": None,
        "resolution": "pending_worker_probe",
    }


def _engine_rank_payload(dp_rank: int, engine: dict | None) -> dict:
    """A two-rank-group rank artifact with optional engine provenance."""
    return _engine_rank_payload_group(dp_rank, engine, size=2)


def _engine_rank_payload_group(dp_rank: int, engine: dict | None, size: int) -> dict:
    """An N-rank-group rank artifact with optional engine provenance."""
    point = {"benchmark_id": 1, "point_type": "prefill"}
    # Scaled the same way as results[0].fpms[0] below, so a rank's own local
    # result matches its own copy of the synchronized group at every rank,
    # not just rank 0.
    rank_results = [
        {
            "dp_rank": r,
            "fpms": [{"counter_id": 1, "dp_rank": r, "wall_time": 0.01 * (r + 1)}],
        }
        for r in range(size)
    ]
    group_wall_time = 0.01 * size
    payload: dict = {
        "schema_version": 2,
        "artifact_type": "rank",
        "valid": True,
        "run_id": "run-1",
        "grid_digest": "grid-1",
        "timing": {
            "started_at": "2026-09-19T12:00:00Z",
            "completed_at": "2026-09-19T12:00:10Z",
            "benchmark_elapsed_seconds": 10.0,
            "measured_iteration_seconds": group_wall_time,
        },
        "dp": {"rank": dp_rank, "size": size},
        "coverage": {
            "expected_points": 1,
            "completed_points": 1,
            "skipped_points": 0,
        },
        "results": [
            {
                "point": point,
                "fpms": [
                    {
                        "counter_id": 1,
                        "dp_rank": dp_rank,
                        "wall_time": 0.01 * (dp_rank + 1),
                    }
                ],
            }
        ],
        "iteration_groups": [
            {
                "benchmark_id": 1,
                "point": point,
                "expected_dp_ranks": list(range(size)),
                "complete": True,
                "wall_time": group_wall_time,
                "rank_results": rank_results,
            }
        ],
        "skipped_points": [],
    }
    if engine is not None:
        payload["engine"] = engine
    return payload


def test_benchmark_engine_identity_strips_rank_and_probe_fields():
    identity = _benchmark_engine_identity({"engine": _engine_block(3, "FLASH_ATTN")})

    assert identity == {
        "attention": {"backend_requested": "FLASH_ATTN"},
        "parallel": {"tensor_parallel_size": 4},
        "versions": {"vllm": "0.28.0"},
    }
    assert _benchmark_engine_identity({}) is None


def test_merge_copies_engine_provenance_and_clears_the_rank(tmp_path):
    merged = merge_benchmark_rank_results(
        [
            (0, tmp_path / "rank0.json", _engine_rank_payload(0, _engine_block(0))),
            (1, tmp_path / "rank1.json", _engine_rank_payload(1, _engine_block(1))),
        ],
        tmp_path / "merged.json",
    )

    assert merged["engine"]["parallel"]["tensor_parallel_size"] == 4
    # Per-rank in a document that describes every rank would be a lie.
    assert merged["engine"]["parallel"]["data_parallel_rank"] is None
    assert merged["engine"]["versions"] == {"vllm": "0.28.0"}
    assert "capture_errors" not in merged["engine"]


def test_merge_rejects_engine_provenance_mismatch(tmp_path):
    with pytest.raises(RuntimeError, match="engine provenance mismatch"):
        merge_benchmark_rank_results(
            [
                (
                    0,
                    tmp_path / "rank0.json",
                    _engine_rank_payload(0, _engine_block(0, "FLASH_ATTN")),
                ),
                (
                    1,
                    tmp_path / "rank1.json",
                    _engine_rank_payload(1, _engine_block(1, "FLASHINFER")),
                ),
            ],
            tmp_path / "merged.json",
        )


def test_merge_engine_provenance_mismatch_with_absent_vs_none_key_still_raises(
    tmp_path,
):
    """A top-level engine key present-with-None on one rank and absent on
    the other makes every key's .get() comparison agree (None either way),
    even though the two identity dicts are still != as a whole (one has the
    key, one doesn't): the generator that looks for the differing field is
    empty. Before the fix this raised IndexError instead of the descriptive
    RuntimeError (M1)."""
    engine_0 = _engine_block(0, "FLASH_ATTN")
    engine_0["extra"] = None
    engine_1 = _engine_block(1, "FLASH_ATTN")  # no "extra" key at all

    with pytest.raises(RuntimeError, match="engine provenance mismatch"):
        merge_benchmark_rank_results(
            [
                (0, tmp_path / "rank0.json", _engine_rank_payload(0, engine_0)),
                (1, tmp_path / "rank1.json", _engine_rank_payload(1, engine_1)),
            ],
            tmp_path / "merged.json",
        )


def test_merge_carries_engine_capture_error_without_raising(tmp_path, caplog):
    """A rank whose engine capture raised (``_bench_capture_engine`` fails
    soft into ``capture_error``, AIC-1950 Task 1) must not fail the whole
    merge: its FPM numbers are still trustworthy even though its engine
    provenance is not. The failure is carried into the merged document
    instead of being compared for identity."""
    caplog.set_level(logging.WARNING)
    # A real capture failure yields a partially filled block -- whatever
    # sub-blocks _bench_capture_engine built before the exception -- plus
    # capture_error, not just the marker in isolation.
    partial_capture = {
        "attention": {
            "backend_requested": "FLASHINFER",
            "backend_resolved": None,
            "resolution": "pending_worker_probe",
        },
        "capture_error": "hf_config missing",
    }

    merged = merge_benchmark_rank_results(
        [
            (0, tmp_path / "rank0.json", _engine_rank_payload(0, _engine_block(0))),
            (1, tmp_path / "rank1.json", _engine_rank_payload(1, partial_capture)),
        ],
        tmp_path / "merged.json",
    )

    assert merged["engine"]["capture_errors"] == {"1": "hf_config missing"}
    # The reference rank (0) captured fine; its fields still come through.
    assert merged["engine"]["parallel"]["tensor_parallel_size"] == 4
    assert "engine provenance" in caplog.text


def test_merge_carries_engine_provenance_missing_on_one_rank_only(tmp_path, caplog):
    """A rank with no ``engine`` block at all (e.g. an older worker image)
    is handled the same way as a capture failure: recorded, not raised."""
    caplog.set_level(logging.WARNING)

    merged = merge_benchmark_rank_results(
        [
            (0, tmp_path / "rank0.json", _engine_rank_payload(0, _engine_block(0))),
            (1, tmp_path / "rank1.json", _engine_rank_payload(1, None)),
        ],
        tmp_path / "merged.json",
    )

    assert merged["engine"]["capture_errors"] == {"1": "missing engine block"}
    assert "engine provenance" in caplog.text


def test_merge_ignores_probe_filled_engine_fields(tmp_path):
    """Rank artifacts rewritten by earlier builds carry probe fields; they
    must not fail the merge."""
    probed = _engine_block(1)
    probed["resolved"] = {"attention_backends": {"layer.0": "FLASHINFER_MLA"}}
    probed["resolution"] = "worker_probe"
    probed["resolved_scope"] = "representative_worker"
    probed["worker_probe"] = {"responses": [{"dp_rank": 1}]}
    probed["attention"].update(
        backend_resolved="FLASHINFER_MLA",
        mla_prefill_backend_resolved="TrtllmRaggedMLAPrefill",
        resolution="worker_probe_partial",
    )

    merged = merge_benchmark_rank_results(
        [
            (0, tmp_path / "rank0.json", _engine_rank_payload(0, _engine_block(0))),
            (1, tmp_path / "rank1.json", _engine_rank_payload(1, probed)),
        ],
        tmp_path / "merged.json",
    )

    assert merged["engine"]["resolved"] is None


def test_merge_still_rejects_mismatch_with_one_degraded_rank_present(tmp_path):
    """One degraded rank must not switch the identity check off for the
    ranks that did capture: two clean ranks on different attention backends
    must still raise even though a third rank's capture failed."""
    with pytest.raises(RuntimeError, match="engine provenance mismatch"):
        merge_benchmark_rank_results(
            [
                (
                    0,
                    tmp_path / "rank0.json",
                    _engine_rank_payload_group(0, _engine_block(0, "FLASH_ATTN"), 3),
                ),
                (
                    1,
                    tmp_path / "rank1.json",
                    _engine_rank_payload_group(1, _engine_block(1, "FLASHINFER"), 3),
                ),
                (
                    2,
                    tmp_path / "rank2.json",
                    _engine_rank_payload_group(2, {"capture_error": "boom"}, 3),
                ),
            ],
            tmp_path / "merged.json",
        )


def test_merge_reseeds_engine_from_first_clean_rank_when_reference_degraded(tmp_path, caplog):
    """When the merge's reference rank (``rank_data[0]``) is itself
    degraded, the provenance another rank did capture must not be lost: the
    merged engine block is reseeded from the first rank whose capture
    succeeded, not just left as the degraded reference's own (missing or
    partial) block."""
    caplog.set_level(logging.WARNING)

    merged = merge_benchmark_rank_results(
        [
            (0, tmp_path / "rank0.json", _engine_rank_payload(0, None)),
            (1, tmp_path / "rank1.json", _engine_rank_payload(1, _engine_block(1))),
        ],
        tmp_path / "merged.json",
    )

    assert merged["engine"]["parallel"]["tensor_parallel_size"] == 4
    assert merged["engine"]["parallel"]["data_parallel_rank"] is None
    assert merged["engine"]["versions"] == {"vllm": "0.28.0"}
    assert merged["engine"]["capture_errors"] == {"0": "missing engine block"}
    assert "engine provenance" in caplog.text


def test_merge_without_engine_provenance_is_unchanged(tmp_path, caplog):
    """No rank capturing an ``engine`` block at all (e.g. a pre-Task-1
    artifact) is not a degraded run: the merge stays byte-for-byte backward
    compatible, with no ``engine`` key and no warning."""
    caplog.set_level(logging.WARNING)

    merged = merge_benchmark_rank_results(
        [
            (0, tmp_path / "rank0.json", _engine_rank_payload(0, None)),
            (1, tmp_path / "rank1.json", _engine_rank_payload(1, None)),
        ],
        tmp_path / "merged.json",
    )

    assert "engine" not in merged
    assert "measurement_protocol" not in merged
    assert "engine provenance" not in caplog.text


def _measurement_rank_payloads() -> list[dict]:
    """Two ranks retain distinct prompt hashes and their unreduced samples."""
    payloads = [_engine_rank_payload(rank, None) for rank in range(2)]
    for rank, payload in enumerate(payloads):
        payload["measurement_protocol"] = {
            "schema_version": 1,
            "content_identity": "coordinate_rank_slot_v1",
            "content_seed": "0",
            "synthetic_content": "random",
            "synthetic_pool_tag": "",
            "prompt_hash_encoding": "uint32_le",
            "independent_repetitions": 1,
            "timing_metric": "scheduler_wall_time",
            "input_evidence_scope": "injected_prompt_token_ids",
            "unobserved": [
                "sampled_continuation_token_ids",
                "kv_cache_tensors",
                "recurrent_state_tensors",
                "execution_history_equivalence",
            ],
            "preparation": {
                "warmup_iterations": 5,
                "prefill_real_seed": False,
                "decode_real_kv_warmup": True,
                "giant_kv_threshold": 1000000,
                "giant_kv_repeats": 3,
            },
        }
        group = payload["iteration_groups"][0]
        group["point"].update(point_type="decode", batch_size=2, total_kv_read_tokens=512)
        for rank_result in group["rank_results"]:
            result_rank = rank_result["dp_rank"]
            fpm = rank_result["fpms"][0]
            fpm["benchmark_measurement"] = {
                "schema_version": 1,
                "point_key": benchmark_content_point_key(group["point"]),
                "dp_rank": result_rank,
                "prompts": {
                    "status": "recorded",
                    "sha256": str(result_rank) * 64,
                    "requests": [
                        {
                            "slot": 0,
                            "num_tokens": 256,
                            "sha256": str(result_rank + 2) * 64,
                        }
                    ],
                },
                "preparation": {
                    "grid_digest": "grid-1",
                    "completed_points_before": 0,
                    "kv_seed_regime": "real_kv",
                },
                "expected_internal_samples": 4,
                "raw_fpms": [
                    {**fpm, "wall_time": wall_time}
                    for wall_time in (
                        0.05,
                        fpm["wall_time"] - 0.002,
                        fpm["wall_time"],
                        0.5,
                    )
                ],
                "estimate": {
                    "method": "adjacent_upper_median",
                    "raw_sample_indices": [1, 2, 3],
                },
            }
        payload["results"][0]["fpms"] = copy.deepcopy(group["rank_results"][rank]["fpms"])
    return payloads


def test_merge_preserves_rank_specific_inputs_and_all_raw_samples(tmp_path):
    payloads = _measurement_rank_payloads()
    merged = merge_benchmark_rank_results(
        [(rank, tmp_path / f"rank{rank}.json", data) for rank, data in enumerate(payloads)],
        tmp_path / "merged.json",
    )
    # Serialization and merging must preserve all internal timing samples.
    on_disk = json.loads(json.dumps(merged))
    assert on_disk["measurement_protocol"] == payloads[0]["measurement_protocol"]
    assert on_disk["iteration_groups"] == payloads[0]["iteration_groups"]
    for rank, source in enumerate(payloads):
        expected = source["results"][0]["fpms"][0]["benchmark_measurement"]
        actual = on_disk["results"][rank]["fpms"][0]["benchmark_measurement"]
        assert actual == expected
        assert actual["prompts"]["sha256"] == str(rank) * 64
        assert [sample["wall_time"] for sample in actual["raw_fpms"]][-1] == 0.5
    merged["results"][0]["fpms"][0]["benchmark_measurement"]["raw_fpms"].clear()
    assert len(payloads[0]["results"][0]["fpms"][0]["benchmark_measurement"]["raw_fpms"]) == 4


def test_merge_preserves_unavailable_prompt_evidence(tmp_path):
    payload = _measurement_rank_payloads()[0]
    evidence = payload["iteration_groups"][0]["rank_results"][1]["fpms"][0]["benchmark_measurement"]
    evidence["prompts"] = {"status": "unavailable", "sha256": None, "requests": []}
    merged = merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")
    assert merged["results"][1]["fpms"][0]["benchmark_measurement"] == evidence
    assert merged["measurement_protocol"]["unobserved"] == payload["measurement_protocol"]["unobserved"]


@pytest.mark.parametrize(
    ("field", "changed"),
    [("content_seed", "1"), ("timing_metric", "cuda_event"), ("schema_version", 2)],
)
def test_merge_rejects_different_measurement_protocols(tmp_path, field, changed):
    payloads = _measurement_rank_payloads()
    payloads[1]["measurement_protocol"][field] = changed
    with pytest.raises(RuntimeError, match="measurement protocol mismatch"):
        merge_benchmark_rank_results(
            [(rank, tmp_path / f"rank{rank}.json", data) for rank, data in enumerate(payloads)],
            tmp_path / "merged.json",
        )


@pytest.mark.parametrize("missing_rank", [0, 1])
def test_merge_rejects_mixed_legacy_and_protocol_artifacts(tmp_path, missing_rank):
    payloads = _measurement_rank_payloads()
    del payloads[missing_rank]["measurement_protocol"]
    with pytest.raises(RuntimeError, match="measurement protocol mismatch"):
        merge_benchmark_rank_results(
            [(rank, tmp_path / f"rank{rank}.json", data) for rank, data in enumerate(payloads)],
            tmp_path / "merged.json",
        )


@pytest.mark.parametrize("protocol", [None, {}, {"schema_version": 2}])
def test_merge_rejects_invalid_measurement_protocol(tmp_path, protocol):
    payloads = _measurement_rank_payloads()
    for payload in payloads:
        payload["measurement_protocol"] = protocol
    with pytest.raises(RuntimeError, match="invalid measurement protocol"):
        merge_benchmark_rank_results(
            [(rank, tmp_path / f"rank{rank}.json", data) for rank, data in enumerate(payloads)],
            tmp_path / "merged.json",
        )


def test_merge_rejects_measurement_evidence_without_protocol(tmp_path):
    payloads = _measurement_rank_payloads()
    for payload in payloads:
        del payload["measurement_protocol"]
    with pytest.raises(RuntimeError, match="measurement evidence has no shared protocol"):
        merge_benchmark_rank_results(
            [(rank, tmp_path / f"rank{rank}.json", data) for rank, data in enumerate(payloads)],
            tmp_path / "merged.json",
        )


def test_merge_rejects_missing_measurement_evidence_from_remote_rank(tmp_path):
    payload = _measurement_rank_payloads()[0]
    # A node-local merge still sees every global rank through its synchronized group.
    del payload["iteration_groups"][0]["rank_results"][1]["fpms"][0]["benchmark_measurement"]
    with pytest.raises(RuntimeError, match="measurement evidence missing or invalid"):
        merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")


@pytest.mark.parametrize("field", ["point_key", "dp_rank", "grid_digest"])
def test_merge_rejects_measurement_identity_mismatch(tmp_path, field):
    payload = _measurement_rank_payloads()[0]
    evidence = payload["iteration_groups"][0]["rank_results"][1]["fpms"][0]["benchmark_measurement"]
    if field == "grid_digest":
        evidence["preparation"][field] = "another-grid"
    else:
        evidence[field] = "another-point" if field == "point_key" else 0
    with pytest.raises(
        RuntimeError,
        match="measurement (identity mismatch|evidence missing or invalid)",
    ):
        merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")


def test_merge_rejects_changed_local_raw_measurements(tmp_path):
    payloads = _measurement_rank_payloads()
    evidence = payloads[1]["results"][0]["fpms"][0]["benchmark_measurement"]
    evidence["raw_fpms"][-1]["wall_time"] = 0.02
    with pytest.raises(RuntimeError, match="local result differs from synchronized group"):
        merge_benchmark_rank_results(
            [(rank, tmp_path / f"rank{rank}.json", data) for rank, data in enumerate(payloads)],
            tmp_path / "merged.json",
        )


def test_merge_rejects_stale_evidence_shared_by_every_rank(tmp_path):
    payload = _measurement_rank_payloads()[0]
    # Both ranks still agree on their old key, but it describes another point.
    payload["iteration_groups"][0]["point"]["total_kv_read_tokens"] = 1024
    with pytest.raises(RuntimeError, match="measurement identity mismatch"):
        merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")


def _execution_rank_payloads() -> list[dict]:
    payloads = _measurement_rank_payloads()
    for rank, payload in enumerate(payloads):
        payload["measurement_protocol"]["execution_evidence"] = {
            "schema_version": 1,
            "sample_field": "benchmark_sample",
            "warmup_field": "warmup_evidence",
            "forward_index_scope": "rank_process",
            "timing_clock": "process_local_monotonic",
            "cudagraph_source": "ModelRunnerOutput.cudagraph_stats",
        }
        payload["warmup_evidence"] = {
            "status": "recorded",
            "records": [
                {
                    "kind": "global",
                    "requested_shape": {"prompt_tokens": 32 + rank},
                    "status": "completed",
                    "validation": {"status": "not_performed", "reason": None},
                    "forward_index_start": 0,
                    "forward_index_end": 5,
                    "completed_points_before": 0,
                    "observed_forward_count": 5,
                    "first_scheduled_requests": None,
                    "last_scheduled_requests": None,
                }
            ],
        }
        group = payload["iteration_groups"][0]
        for result in group["rank_results"]:
            measurement = result["fpms"][0]["benchmark_measurement"]
            measurement["preparation"]["warmup_records_before"] = 1
            for index, raw in enumerate(measurement["raw_fpms"]):
                start = result["dp_rank"] * 1000.0 + index
                raw["benchmark_sample"] = {
                    "sample_index": index,
                    "forward_index": 10 + index,
                    "timing": {
                        "basis": "inter_output" if index else "schedule_to_output",
                        "start_monotonic": start,
                        "end_monotonic": start + raw["wall_time"],
                    },
                    "cudagraph": {
                        "status": "observed",
                        "runtime_mode": "CUDAGraphMode.FULL",
                        "num_unpadded_tokens": 2,
                        "num_padded_tokens": 4,
                        "num_paddings": 2,
                    },
                }
        payload["results"][0]["fpms"] = copy.deepcopy(group["rank_results"][rank]["fpms"])
    return payloads


def test_merge_preserves_execution_samples_and_each_ranks_warmup_ledger(tmp_path):
    payloads = _execution_rank_payloads()
    merged = merge_benchmark_rank_results(
        [(rank, tmp_path / f"rank{rank}.json", data) for rank, data in enumerate(payloads)],
        tmp_path / "merged.json",
    )

    on_disk = json.loads(json.dumps(merged))
    assert "warmup_evidence" not in on_disk
    for rank, source in enumerate(payloads):
        assert on_disk["rank_warmup_evidence"][str(rank)] == source["warmup_evidence"]
        actual = on_disk["results"][rank]["fpms"][0]["benchmark_measurement"]
        assert actual == source["results"][0]["fpms"][0]["benchmark_measurement"]
    on_disk["rank_warmup_evidence"]["0"]["records"].clear()
    assert payloads[0]["warmup_evidence"]["records"]


def test_merge_records_missing_remote_warmup_history_without_losing_raw_observations(
    tmp_path,
):
    payload = _execution_rank_payloads()[0]
    remote = payload["iteration_groups"][0]["rank_results"][1]["fpms"][0]
    sample = remote["benchmark_measurement"]["raw_fpms"][0]["benchmark_sample"]
    sample["cudagraph"] = {
        "status": "unavailable",
        "runtime_mode": None,
        "num_unpadded_tokens": None,
        "num_padded_tokens": None,
        "num_paddings": None,
    }
    sample["timing"]["start_monotonic"] = None

    merged = merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")

    assert merged["results"][1]["fpms"][0] == remote
    assert merged["rank_warmup_evidence"]["1"] == {
        "status": "unavailable",
        "records": [],
        "reason": "rank_artifact_not_loaded",
    }


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("dp_rank",), 0),
        (("counter_id",), 99),
        (("benchmark_sample", "sample_index"), 1),
        (("benchmark_sample", "forward_index"), -1),
        (("benchmark_sample", "timing", "end_monotonic"), 100.0),
        (("benchmark_sample", "timing", "basis"), "cuda_events"),
        (("benchmark_sample", "cudagraph", "status"), "unavailable"),
        (("benchmark_sample", "cudagraph", "num_padded_tokens"), 1),
        (("benchmark_sample", "cudagraph", "num_paddings"), 0),
    ],
)
def test_merge_rejects_contradictory_raw_execution_evidence(tmp_path, path, value):
    payload = _execution_rank_payloads()[0]
    raw = payload["iteration_groups"][0]["rank_results"][1]["fpms"][0]["benchmark_measurement"]["raw_fpms"][0]
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    with pytest.raises(RuntimeError, match="execution evidence is invalid"):
        merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")


@pytest.mark.parametrize("indices", [[1, 2, 99], [1, 1], [0, 1, 2, 3]])
def test_merge_rejects_contradictory_reduction_inputs(tmp_path, indices):
    payload = _execution_rank_payloads()[0]
    measurement = payload["iteration_groups"][0]["rank_results"][1]["fpms"][0]["benchmark_measurement"]
    measurement["estimate"]["raw_sample_indices"] = indices

    with pytest.raises(RuntimeError, match="execution evidence is invalid"):
        merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")


def test_merge_rejects_warmup_reference_beyond_recorded_history(tmp_path):
    payload = _execution_rank_payloads()[0]
    evidence = payload["iteration_groups"][0]["rank_results"][0]["fpms"][0]["benchmark_measurement"]
    evidence["preparation"]["warmup_records_before"] = 2

    with pytest.raises(RuntimeError, match="warmup reference is invalid"):
        merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")


def test_merge_rejects_warmup_history_that_completed_after_measurement(tmp_path):
    payload = _execution_rank_payloads()[0]
    payload["warmup_evidence"]["records"][0]["forward_index_end"] = 11
    payload["warmup_evidence"]["records"][0]["observed_forward_count"] = 11
    with pytest.raises(RuntimeError, match="warmup reference overlaps measurement"):
        merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")


@pytest.mark.parametrize("count", [4, 99, -1, True, 5.0])
def test_merge_rejects_contradictory_warmup_forward_count(tmp_path, count):
    payload = _execution_rank_payloads()[0]
    payload["warmup_evidence"]["records"][0]["observed_forward_count"] = count

    with pytest.raises(RuntimeError, match="warmup forward count is invalid"):
        merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")


@pytest.mark.parametrize("missing", ["forward_index_start", "observed_forward_count"])
def test_merge_preserves_unknown_warmup_forward_count_or_start(tmp_path, missing):
    payload = _execution_rank_payloads()[0]
    record = payload["warmup_evidence"]["records"][0]
    del record[missing]

    merged = merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")

    assert merged["rank_warmup_evidence"]["0"]["records"] == [record]


@pytest.mark.parametrize("ledger", [None, {"status": "unavailable", "records": [{}]}])
def test_merge_rejects_missing_or_contradictory_declared_warmup_ledger(tmp_path, ledger):
    payload = _execution_rank_payloads()[0]
    payload["warmup_evidence"] = ledger
    with pytest.raises(RuntimeError, match="warmup evidence is invalid"):
        merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")


def test_merge_rejects_execution_observations_without_declared_contract(tmp_path):
    payload = _execution_rank_payloads()[0]
    del payload["measurement_protocol"]["execution_evidence"]
    del payload["warmup_evidence"]
    with pytest.raises(RuntimeError, match="execution evidence has no declared contract"):
        merge_benchmark_rank_results([(0, tmp_path / "rank0.json", payload)], tmp_path / "merged.json")


def _merged_with_engine(
    tmp_path,
    rank_count: int = 1,
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    prefill_context_parallel_size: int = 1,
) -> dict:
    """A merged document plus the rank files it points at, all on disk."""
    rank_files = []
    for dp_rank in range(rank_count):
        path = tmp_path / f"rank{dp_rank}.json"
        engine = _engine_block(dp_rank)
        engine["parallel"].update(
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            prefill_context_parallel_size=prefill_context_parallel_size,
        )
        path.write_text(json.dumps({"engine": engine, "dp": {"rank": dp_rank, "size": rank_count}}))
        rank_files.append(str(path))
    merged_path = tmp_path / "merged.json"
    merged = {
        "run_id": "run-1",
        "engine": _engine_block(0),
        "rank_files": rank_files,
        "merged_output_path": str(merged_path),
        "dp": {
            "ranks": list(range(rank_count)),
            "source_ranks": list(range(rank_count)),
            "global_size": rank_count,
        },
    }
    merged["engine"]["parallel"]["data_parallel_rank"] = None
    merged["engine"]["parallel"].update(
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        prefill_context_parallel_size=prefill_context_parallel_size,
    )
    merged["worker_probe_path"] = str(benchmark_worker_probe_path(merged_path))
    merged_path.write_text(json.dumps(merged))
    return merged


def _read_probe_sidecar(tmp_path) -> dict:
    return json.loads((tmp_path / "merged_worker_probe.json").read_text())


def _worker_factory_warnings(caplog) -> list[logging.LogRecord]:
    """WARNING records of the launcher's own logger, oldest first."""
    launcher = [r for r in caplog.records if r.name == "vllmbench_artifact"]
    return [r for r in launcher if r.levelno >= logging.WARNING]


def _worker_probe_response(dp_rank=0, worker_rank=0, tp_rank=0, pp_rank=0, pcp_rank=0, backend="FLASHINFER_MLA"):
    return {
        "dp_rank": dp_rank,
        "worker_rank": worker_rank,
        "tp_rank": tp_rank,
        "pp_rank": pp_rank,
        "pcp_rank": pcp_rank,
        "attention_backends": {"model.layers.0.self_attn.attn": backend},
        "mla_prefill_backend": "TrtllmRaggedMLAPrefill",
        "cudagraph_mode_resolved": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes_resolved": [1, 2],
        "capture_errors": {},
    }


def test_attach_engine_resolved_updates_merged_in_memory_and_probe_sidecar(tmp_path):
    merged = _merged_with_engine(tmp_path, rank_count=2)
    # Worker ranks are local to their DP engines, not globally unique.
    replies = [_worker_probe_response(dp_rank=rank) for rank in (0, 1)]
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(return_value=replies))

    asyncio.run(attach_engine_resolved(merged, engine_client))

    # By name: vLLM's engine-core client refuses to carry a callable.
    engine_client.collective_rpc.assert_awaited_once_with("fpm_engine_probe", timeout=ENGINE_PROBE_TIMEOUT_SECONDS)
    # The in-memory document carries the answers too.
    assert merged["engine"]["resolved"] == replies[0]
    assert merged["engine"]["resolved_scope"] == "representative_worker"
    assert merged["engine"]["resolution"] == "worker_probe"
    assert merged["engine"]["attention"]["backend_resolved"] == "FLASHINFER_MLA"
    assert merged["engine"]["attention"]["mla_prefill_backend_resolved"] == "TrtllmRaggedMLAPrefill"
    assert merged["engine"]["attention"]["resolution"] == "worker_probe"
    sidecar = _read_probe_sidecar(tmp_path)
    assert sidecar["merged"]["resolved"] == replies[0]
    assert sidecar["merged"]["resolved_scope"] == "representative_worker"
    assert sidecar["merged"]["resolution"] == "worker_probe"
    assert sidecar["merged"]["attention"] == {
        "backend_resolved": "FLASHINFER_MLA",
        "mla_prefill_backend_resolved": "TrtllmRaggedMLAPrefill",
        "resolution": "worker_probe",
    }
    assert [entry["response"] for entry in sidecar["merged"]["worker_probe"]["responses"]] == replies
    assert sidecar["merged"]["worker_probe"]["coverage"]["complete"] is True
    for dp_rank in (0, 1):
        view = sidecar["ranks"][str(dp_rank)]
        assert view["rank_file"] == str(tmp_path / f"rank{dp_rank}.json")
        assert view["resolved"] == replies[dp_rank]
        assert view["resolution"] == "worker_probe"
        assert view["worker_probe"]["coverage"]["expected_dp_ranks"] == [dp_rank]
        # The artifact itself keeps its startup placeholders.
        rank_doc = json.loads((tmp_path / f"rank{dp_rank}.json").read_text())
        assert rank_doc["engine"]["resolution"] == "pending_worker_probe"


def test_attach_engine_resolved_marks_mixed_backends(tmp_path):
    merged = _merged_with_engine(tmp_path)
    engine_client = SimpleNamespace(
        collective_rpc=AsyncMock(
            return_value=[
                {
                    **_worker_probe_response(),
                    "attention_backends": {
                        "layer.0": "FLASHINFER_MLA",
                        "layer.1": "TRITON_ATTN",
                    },
                    "mla_prefill_backend": None,
                }
            ]
        )
    )

    asyncio.run(attach_engine_resolved(merged, engine_client))

    assert merged["engine"]["attention"]["backend_resolved"] is None
    assert merged["engine"]["attention"]["resolution"] == "worker_probe_mixed"
    assert merged["engine"]["resolved"]["attention_backends"]["layer.1"] == ("TRITON_ATTN")


def test_attach_engine_probe_does_not_copy_local_rpc_response_to_remote_rank(tmp_path):
    merged = _merged_with_engine(tmp_path, rank_count=2)
    reply = _worker_probe_response(dp_rank=1)
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(return_value=[reply]))

    asyncio.run(attach_engine_resolved(merged, engine_client))

    assert merged["engine"]["resolved"] == reply
    assert merged["engine"]["resolution"] == "worker_probe_partial"
    coverage = merged["engine"]["worker_probe"]["coverage"]
    assert coverage["expected_dp_ranks"] == [0, 1]
    assert coverage["missing_dp_ranks"] == [0]
    assert coverage["complete"] is False
    sidecar = _read_probe_sidecar(tmp_path)
    assert sidecar["merged"]["resolution"] == "worker_probe_partial"
    unobserved = sidecar["ranks"]["0"]
    assert unobserved["resolved"] is None
    assert unobserved["resolution"] == "worker_probe_unobserved"
    assert unobserved["attention"]["backend_resolved"] is None
    observed = sidecar["ranks"]["1"]
    assert observed["resolved"] == reply
    assert observed["resolution"] == "worker_probe"


def test_attach_engine_probe_reports_disagreements_without_losing_replies(tmp_path):
    merged = _merged_with_engine(tmp_path, rank_count=2)
    replies = [
        _worker_probe_response(dp_rank=0),
        _worker_probe_response(dp_rank=1, backend="FLASH_ATTN"),
    ]
    replies[1]["cudagraph_mode_resolved"] = "NONE"
    replies[1]["cudagraph_capture_sizes_resolved"] = []
    client = SimpleNamespace(collective_rpc=AsyncMock(return_value=replies))

    asyncio.run(attach_engine_resolved(merged, client))

    engine = merged["engine"]
    assert engine["resolution"] == "worker_probe_mixed"
    assert engine["worker_probe"]["coverage"]["complete"] is True
    assert engine["worker_probe"]["disagreements"] == [
        "attention_backends",
        "cudagraph_mode_resolved",
        "cudagraph_capture_sizes_resolved",
    ]
    assert engine["attention"]["backend_resolved"] is None
    sidecar = _read_probe_sidecar(tmp_path)
    for rank, response in enumerate(replies):
        local = sidecar["ranks"][str(rank)]
        assert local["resolved"] == response
        assert local["attention"]["backend_resolved"] == response["attention_backends"]["model.layers.0.self_attn.attn"]


def test_attach_engine_probe_keeps_different_pp_layer_sets(tmp_path):
    merged = _merged_with_engine(tmp_path, pipeline_parallel_size=2)
    replies = [
        _worker_probe_response(),
        _worker_probe_response(worker_rank=1, pp_rank=1),
    ]
    replies[1]["attention_backends"] = {"model.layers.4.self_attn.attn": "FLASHINFER_MLA"}
    client = SimpleNamespace(collective_rpc=AsyncMock(return_value=replies))

    asyncio.run(attach_engine_resolved(merged, client))

    snapshot = merged["engine"]["worker_probe"]
    assert snapshot["disagreements"] == []
    assert snapshot["coverage"]["expected_workers_per_dp"] == 2
    assert snapshot["coverage"]["complete"] is True
    assert [entry["response"] for entry in snapshot["responses"]] == replies


@pytest.mark.parametrize("pp_size, response_count", [(1, 1), (1, 2), (2, 3), (2, 4)])
def test_attach_engine_probe_counts_pcp_workers_and_preserves_pp_layer_sets(tmp_path, pp_size, response_count):
    merged = _merged_with_engine(tmp_path, pipeline_parallel_size=pp_size, prefill_context_parallel_size=2)
    replies = []
    for worker_rank in range(response_count):
        pp_rank, pcp_rank = divmod(worker_rank, 2)
        response = _worker_probe_response(worker_rank=worker_rank, pp_rank=pp_rank, pcp_rank=pcp_rank)
        # PP stages may legitimately choose different backends for disjoint layers.
        response["attention_backends"] = {
            f"model.layers.{pp_rank}.self_attn.attn": ("FLASHINFER_MLA" if pp_rank == 0 else "FLASH_ATTN")
        }
        replies.append(response)
    client = SimpleNamespace(collective_rpc=AsyncMock(return_value=replies))

    asyncio.run(attach_engine_resolved(merged, client))

    expected_workers = 2 * pp_size
    complete = response_count == expected_workers
    for engine in (merged["engine"], _read_probe_sidecar(tmp_path)["ranks"]["0"]):
        snapshot = engine["worker_probe"]
        assert snapshot["coverage"]["expected_workers_per_dp"] == expected_workers
        assert snapshot["coverage"]["complete"] is complete
        assert len(snapshot["coverage"]["observed_workers"]) == response_count
        assert [worker["pcp_rank"] for worker in snapshot["coverage"]["observed_workers"]] == [
            reply["pcp_rank"] for reply in replies
        ]
        assert [entry["response"] for entry in snapshot["responses"]] == replies
        assert all(not entry["issues"] for entry in snapshot["responses"])
        assert snapshot["disagreements"] == []
        assert engine["resolution"] == ("worker_probe" if complete else "worker_probe_partial")


def test_attach_engine_probe_rejects_duplicate_pcp_slot(tmp_path):
    merged = _merged_with_engine(tmp_path, prefill_context_parallel_size=2)
    replies = [
        _worker_probe_response(),
        _worker_probe_response(worker_rank=2),
    ]
    client = SimpleNamespace(collective_rpc=AsyncMock(return_value=replies))

    asyncio.run(attach_engine_resolved(merged, client))

    snapshot = merged["engine"]["worker_probe"]
    assert snapshot["coverage"]["complete"] is False
    assert snapshot["coverage"]["observed_workers"] == []
    assert all("duplicate (dp_rank, tp_rank, pcp_rank, pp_rank)" in entry["issues"] for entry in snapshot["responses"])


@pytest.mark.parametrize("invalid", [None, {}, {"attention_backends": []}, object()])
def test_attach_engine_probe_keeps_good_reply_when_another_is_malformed(tmp_path, invalid):
    merged = _merged_with_engine(tmp_path)
    good = _worker_probe_response()
    client = SimpleNamespace(collective_rpc=AsyncMock(return_value=[invalid, good]))

    asyncio.run(attach_engine_resolved(merged, client))

    engine = merged["engine"]
    assert engine["resolved"] == good
    assert engine["resolution"] == "worker_probe_partial"
    snapshot = engine["worker_probe"]
    assert len(snapshot["responses"]) == 2
    assert snapshot["responses"][0]["issues"]
    assert snapshot["responses"][1]["response"] == good
    assert snapshot["coverage"]["complete"] is False
    assert _read_probe_sidecar(tmp_path)["merged"]["worker_probe"] == snapshot


def test_attach_engine_probe_marks_duplicate_identities_instead_of_counting_them(
    tmp_path,
):
    merged = _merged_with_engine(tmp_path, rank_count=2)
    replies = [
        _worker_probe_response(),
        _worker_probe_response(),
        _worker_probe_response(dp_rank=1),
    ]
    client = SimpleNamespace(collective_rpc=AsyncMock(return_value=replies))

    asyncio.run(attach_engine_resolved(merged, client))

    engine = merged["engine"]
    assert engine["resolved"] == replies[2]
    snapshot = engine["worker_probe"]
    assert snapshot["coverage"]["complete"] is False
    assert snapshot["coverage"]["missing_dp_ranks"] == [0]
    assert all("duplicate (dp_rank, worker_rank)" in entry["issues"] for entry in snapshot["responses"][:2])
    assert len(snapshot["responses"]) == 3


@pytest.mark.parametrize(
    "identity",
    [
        {"tp_rank": 1},
        {"pp_rank": 1},
        {"pcp_rank": 1},
        {"pcp_rank": True},
        {"pcp_rank": None},
        {"dp_rank": True},
    ],
)
def test_attach_engine_probe_rejects_inconsistent_worker_labels(tmp_path, identity):
    merged = _merged_with_engine(tmp_path)
    reply = {**_worker_probe_response(), **identity}
    client = SimpleNamespace(collective_rpc=AsyncMock(return_value=[reply]))

    asyncio.run(attach_engine_resolved(merged, client))

    engine = merged["engine"]
    assert engine["resolved"] is None
    assert engine["worker_probe"]["coverage"]["complete"] is False
    assert engine["worker_probe"]["responses"][0]["issues"]


@pytest.mark.parametrize("size", ["pipeline_parallel_size", "prefill_context_parallel_size"])
def test_attach_engine_probe_does_not_claim_complete_when_topology_is_unknown(tmp_path, size):
    merged = _merged_with_engine(tmp_path)
    del merged["engine"]["parallel"][size]
    client = SimpleNamespace(collective_rpc=AsyncMock(return_value=[_worker_probe_response()]))

    asyncio.run(attach_engine_resolved(merged, client))

    assert merged["engine"]["resolution"] == "worker_probe_partial"
    assert merged["engine"]["worker_probe"]["coverage"]["expected_workers_per_dp"] is None


def test_attach_engine_resolved_records_probe_failure(tmp_path):
    merged = _merged_with_engine(tmp_path)
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(side_effect=RuntimeError("worker died")))

    asyncio.run(attach_engine_resolved(merged, engine_client))

    assert merged["engine"]["resolved"] is None
    assert merged["engine"]["resolution"] == "probe_failed: RuntimeError: worker died"
    assert merged["engine"]["attention"]["backend_resolved"] is None
    sidecar = _read_probe_sidecar(tmp_path)
    for view in (sidecar["merged"], sidecar["ranks"]["0"]):
        assert view["resolved"] is None
        assert view["resolution"] == "probe_failed: RuntimeError: worker died"
        assert view["worker_probe"]["responses"] == []
        assert view["worker_probe"]["error"] == view["resolution"]


def test_attach_engine_resolved_handles_an_empty_rpc_result(tmp_path):
    """No worker answered at all (e.g. zero ranks in this DP group's RPC
    fan-out); treated the same as a probe failure, not a crash."""
    merged = _merged_with_engine(tmp_path)
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(return_value=[]))

    asyncio.run(attach_engine_resolved(merged, engine_client))

    assert merged["engine"]["resolved"] is None
    assert merged["engine"]["resolution"].startswith("probe_failed:")
    assert merged["engine"]["attention"]["backend_resolved"] is None


def test_attach_engine_resolved_handles_a_non_dict_rpc_result(tmp_path):
    """A worker answered with something that isn't the probe's dict shape
    (e.g. it raised inside the RPC handler and vLLM surfaced ``None``);
    treated the same as a probe failure, not a crash."""
    merged = _merged_with_engine(tmp_path)
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(return_value=[None]))

    asyncio.run(attach_engine_resolved(merged, engine_client))

    assert merged["engine"]["resolved"] is None
    assert merged["engine"]["resolution"].startswith("probe_failed:")
    assert merged["engine"]["attention"]["backend_resolved"] is None


def test_attach_engine_resolved_survives_a_malformed_dict_shaped_result(tmp_path):
    """A dict-shaped RPC result whose ``attention_backends`` is not a
    ``dict[str, str]`` (a malformed or future-incompatible probe payload)
    used to raise ``AttributeError`` out of ``_apply_engine_resolved`` and
    escape the launcher: applying the result and writing it out now run
    inside the same fail-soft try as the RPC itself, so this is recorded as
    a probe failure instead."""
    merged = _merged_with_engine(tmp_path)
    engine_client = SimpleNamespace(
        collective_rpc=AsyncMock(return_value=[{"attention_backends": ["FLASH_ATTN"], "mla_prefill_backend": None}])
    )

    asyncio.run(attach_engine_resolved(merged, engine_client))  # must not raise

    assert merged["engine"]["resolved"] is None
    assert merged["engine"]["resolution"].startswith("probe_failed:")
    assert "invalid attention_backends" in merged["engine"]["worker_probe"]["responses"][0]["issues"]
    assert merged["engine"]["attention"]["backend_resolved"] is None
    sidecar = _read_probe_sidecar(tmp_path)
    assert sidecar["merged"]["resolution"] == merged["engine"]["resolution"]
    assert sidecar["ranks"]["0"]["resolution"] == merged["engine"]["resolution"]


def test_attach_engine_resolved_records_the_exception_type_on_a_timeout(monkeypatch, tmp_path):
    """``asyncio.wait_for`` raises a bare ``TimeoutError``, whose ``str()``
    is empty; the recorded reason must still name the exception type so a
    hung probe -- the single most likely production failure -- does not
    degrade into a useless, reason-free ``"probe_failed: "``."""
    monkeypatch.setattr("vllmbench_artifact.ENGINE_PROBE_TIMEOUT_SECONDS", 0.05)
    merged = _merged_with_engine(tmp_path)

    async def hangs(*_args, **_kwargs):
        await asyncio.sleep(2.0)
        return [{}]

    engine_client = SimpleNamespace(collective_rpc=hangs)

    asyncio.run(attach_engine_resolved(merged, engine_client))

    assert merged["engine"]["resolved"] is None
    assert merged["engine"]["resolution"] == "probe_failed: TimeoutError: "


def test_engine_probe_sidecar_is_the_only_file_the_probe_writes(tmp_path):
    """The probe must leave the measured artifacts alone: the rank and merged
    files stay byte-identical, and the sidecar is the one new file."""
    merged = _merged_with_engine(tmp_path, rank_count=2)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    replies = [_worker_probe_response(dp_rank=rank) for rank in (0, 1)]
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(return_value=replies))

    asyncio.run(attach_engine_resolved(merged, engine_client))

    after = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert sorted(after) == sorted([*before, "merged_worker_probe.json"])
    for name, content in before.items():
        assert after[name] == content, name
    sidecar = json.loads(after["merged_worker_probe.json"])
    assert sidecar["schema"] == "dynamo.fpm.benchmark_worker_probe"
    assert sidecar["schema_version"] == 1
    assert sidecar["run_id"] == "run-1"
    assert sidecar["merged_output_path"] == str(tmp_path / "merged.json")
    assert sidecar["rank_files"] == [
        str(tmp_path / "rank0.json"),
        str(tmp_path / "rank1.json"),
    ]
    assert sorted(sidecar["ranks"]) == ["0", "1"]
    assert merged["worker_probe_path"] == str(tmp_path / "merged_worker_probe.json")


def test_attach_engine_resolved_is_a_noop_without_an_engine_block():
    engine_client = SimpleNamespace(collective_rpc=AsyncMock())

    asyncio.run(attach_engine_resolved({"status": "complete"}, engine_client))

    engine_client.collective_rpc.assert_not_awaited()


def test_engine_probe_sidecar_does_not_read_the_artifacts(tmp_path, caplog):
    """Per-rank views come from the merged document in memory: the probe
    works, and recreates nothing, even when every artifact is gone."""
    merged = _merged_with_engine(tmp_path, rank_count=2)
    for name in ("rank0.json", "rank1.json", "merged.json"):
        (tmp_path / name).unlink()
    replies = [_worker_probe_response(dp_rank=rank) for rank in (0, 1)]
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(return_value=replies))
    caplog.set_level(logging.WARNING)

    asyncio.run(attach_engine_resolved(merged, engine_client))

    assert [path.name for path in tmp_path.iterdir()] == ["merged_worker_probe.json"]
    sidecar = _read_probe_sidecar(tmp_path)
    assert sidecar["ranks"]["1"]["resolved"] == replies[1]
    assert "Could not record engine provenance" not in caplog.text


def test_engine_probe_sidecar_write_failure_is_logged_not_raised(tmp_path, monkeypatch, caplog):
    merged = _merged_with_engine(tmp_path)

    def refuse(path, data):
        raise OSError("read-only file system")

    monkeypatch.setattr("vllmbench_artifact.write_json_atomic", refuse)
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(return_value=[_worker_probe_response()]))
    caplog.set_level(logging.WARNING)

    asyncio.run(attach_engine_resolved(merged, engine_client))  # must not raise

    # The served in-memory document still carries the probe result.
    assert merged["engine"]["resolution"] == "worker_probe"
    assert not (tmp_path / "merged_worker_probe.json").exists()
    warning = next(record for record in caplog.records if "Could not record engine provenance" in record.getMessage())
    assert warning.levelno == logging.WARNING
    assert warning.exc_info is not None
    assert "merged_worker_probe.json" in warning.getMessage()


def test_engine_probe_sidecar_path_failure_is_logged_not_raised(tmp_path, caplog):
    """A ``merged_output_path`` that is not a path costs only the sidecar:
    nothing escapes into the launcher, which still has to shut the engine
    down."""
    merged = _merged_with_engine(tmp_path)
    merged["merged_output_path"] = 12345  # truthy, but not a path
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(return_value=[_worker_probe_response()]))
    caplog.set_level(logging.WARNING)

    asyncio.run(attach_engine_resolved(merged, engine_client))  # must not raise

    assert merged["engine"]["resolution"] == "worker_probe"
    (warning,) = _worker_factory_warnings(caplog)
    assert warning.exc_info is not None
    assert "Could not record engine provenance" in warning.getMessage()
    assert "12345" in warning.getMessage()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "merged.json",
        "rank0.json",
    ]


def test_engine_probe_sidecar_path_failure_is_logged_not_raised_after_a_probe_failure(tmp_path, caplog):
    merged = _merged_with_engine(tmp_path)
    merged["merged_output_path"] = 12345  # truthy, but not a path
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(side_effect=RuntimeError("worker died")))
    caplog.set_level(logging.WARNING)

    asyncio.run(attach_engine_resolved(merged, engine_client))  # must not raise

    assert merged["engine"]["resolution"] == "probe_failed: RuntimeError: worker died"
    probe_failed, not_recorded = (record.getMessage() for record in _worker_factory_warnings(caplog))
    assert "Engine provenance probe failed" in probe_failed
    assert "Could not record engine provenance" in not_recorded
    assert "12345" in not_recorded


def test_attach_engine_resolved_never_raises_when_recording_the_failure_fails(tmp_path, caplog):
    """Whatever breaks while the probe result is recorded, the failure is
    logged and the launcher still gets to shut the engine down."""
    merged = _merged_with_engine(tmp_path)
    merged["engine"]["parallel"] = "not-a-mapping"  # _apply_engine_resolved raises
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(return_value=[_worker_probe_response()]))
    caplog.set_level(logging.WARNING)

    asyncio.run(attach_engine_resolved(merged, engine_client))  # must not raise

    probe_failed, not_recorded = _worker_factory_warnings(caplog)
    assert "Engine provenance probe failed" in probe_failed.getMessage()
    assert "Could not record the engine provenance probe failure" in not_recorded.getMessage()
    assert not_recorded.exc_info is not None
    assert not (tmp_path / "merged_worker_probe.json").exists()


def test_engine_probe_sidecar_view_never_claims_another_dp_ranks_replies(tmp_path):
    """A rank view stays scoped to its own DP rank even for a rank label the
    probe cannot compare: it observes nothing, instead of losing the filter
    and adopting every DP rank's replies."""
    merged = _merged_with_engine(tmp_path, rank_count=2)
    merged["dp"]["source_ranks"] = [0, None]
    replies = [_worker_probe_response(dp_rank=rank) for rank in (0, 1)]
    engine_client = SimpleNamespace(collective_rpc=AsyncMock(return_value=replies))

    asyncio.run(attach_engine_resolved(merged, engine_client))

    sidecar = _read_probe_sidecar(tmp_path)
    assert sidecar["ranks"]["0"]["resolved"] == replies[0]
    unlabelled = sidecar["ranks"]["None"]
    assert unlabelled["resolved"] is None
    assert unlabelled["resolution"] == "worker_probe_unobserved"
    assert unlabelled["worker_probe"]["coverage"]["observed_workers"] == []


def test_engine_probe_sidecar_path_is_a_top_level_merged_field(tmp_path):
    payloads = [_engine_rank_payload(rank, _engine_block(rank)) for rank in (0, 1)]
    merged_path = tmp_path / "bench_merged.json"

    merged = merge_benchmark_rank_results(
        [(rank, tmp_path / f"rank{rank}.json", payload) for rank, payload in enumerate(payloads)],
        merged_path,
    )

    sidecar_path = tmp_path / "bench_merged_worker_probe.json"
    assert benchmark_worker_probe_path(merged_path) == sidecar_path
    # Path bookkeeping sits next to merged_output_path, never in the engine block.
    assert merged["merged_output_path"] == str(merged_path)
    assert merged["worker_probe_path"] == str(sidecar_path)
    expected_engine = copy.deepcopy(payloads[0]["engine"])
    expected_engine["parallel"]["data_parallel_rank"] = None
    assert merged["engine"] == expected_engine
    # Rank documents never carry it either, so the cross-rank identity check
    # (which just passed for these two ranks) cannot see it.
    assert all("worker_probe_path" not in payload for payload in payloads)
    assert all("worker_probe_path" not in payload["engine"] for payload in payloads)


@pytest.mark.parametrize(
    "rank_engines, pointer_expected",
    [
        pytest.param(
            [{"capture_error": "boom"}, _engine_block(1)],
            True,
            id="reference_degraded_and_reseeded",
        ),
        pytest.param([{"capture_error": "boom"}, None], True, id="every_rank_degraded"),
        pytest.param([None, None], False, id="no_engine_block"),
    ],
)
def test_engine_probe_sidecar_path_follows_the_merged_engine_block(tmp_path, rank_engines, pointer_expected):
    """The pointer exists exactly when a probe sidecar can be written: the
    merged document has an ``engine`` block, degraded or not."""
    merged = merge_benchmark_rank_results(
        [
            (rank, tmp_path / f"rank{rank}.json", _engine_rank_payload(rank, engine))
            for rank, engine in enumerate(rank_engines)
        ],
        tmp_path / "merged.json",
    )

    assert isinstance(merged.get("engine"), dict) is pointer_expected
    assert ("worker_probe_path" in merged) is pointer_expected
    if pointer_expected:
        assert merged["worker_probe_path"] == str(tmp_path / "merged_worker_probe.json")
        assert "worker_probe_path" not in merged["engine"]


def test_engine_probe_sidecar_pointer_is_written_and_a_stale_sidecar_removed(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    monkeypatch.setattr("vllmbench_artifact.get_dp_range_for_worker", lambda _config: (0, 1))
    output_path = tmp_path / "benchmark.json"
    payload = _single_rank_benchmark_payload()
    payload["engine"] = _engine_block(0)
    output_path.write_text(json.dumps(payload))
    sidecar_path = tmp_path / "benchmark_merged_worker_probe.json"
    sidecar_path.write_text(json.dumps({"run_id": "an-earlier-run"}))

    merged = asyncio.run(wait_and_load_benchmark({"output_path": str(output_path), "timeout": 1}, Mock()))

    on_disk = json.loads((tmp_path / "benchmark_merged.json").read_text())
    assert on_disk["worker_probe_path"] == str(sidecar_path)
    assert merged["worker_probe_path"] == str(sidecar_path)
    assert "worker_probe_path" not in on_disk["engine"]
    # This run's probe has not run yet; an earlier run's sidecar is gone.
    assert not sidecar_path.exists()
    assert on_disk["engine"]["resolution"] == "pending_worker_probe"


def test_engine_probe_without_the_worker_extension_records_probe_failed(tmp_path, caplog):
    """The workers lack the probe method although the launcher expected it (vLLM
    did not load the extension class): the RPC fails, and the failure is
    recorded instead of raised."""
    merged = _merged_with_engine(tmp_path)
    engine_client = SimpleNamespace(
        collective_rpc=AsyncMock(
            # What the engine client raises when a worker lacks the method.
            side_effect=Exception(
                "Call to collective_rpc method failed: Worker failed with error "
                "''Worker' object has no attribute 'fpm_engine_probe''"
            )
        )
    )
    caplog.set_level(logging.WARNING)

    asyncio.run(attach_engine_resolved(merged, engine_client))  # must not raise

    resolution = merged["engine"]["resolution"]
    assert resolution.startswith("probe_failed: Exception: Call to collective_rpc")
    assert "fpm_engine_probe" in resolution
    assert _read_probe_sidecar(tmp_path)["merged"]["resolution"] == resolution
    assert "Engine provenance probe failed" in caplog.text


def test_attach_engine_resolved_skips_the_probe_under_a_users_worker_extension(tmp_path, caplog):
    """Under the user's own --worker-extension-cls the workers lack the probe
    method, and calling it makes every worker and engine core log an ERROR. The
    launcher skips the call, records why in the sidecar, and warns once."""
    merged = _merged_with_engine(tmp_path, rank_count=2)
    engine_client = SimpleNamespace(collective_rpc=AsyncMock())
    caplog.set_level(logging.WARNING)

    asyncio.run(
        attach_engine_resolved(
            merged,
            engine_client,
            worker_extension_installed=False,
            user_worker_extension_cls="user.Extension",
        )
    )  # must not raise

    engine_client.collective_rpc.assert_not_awaited()
    resolution = "probe_skipped: worker extension not installed (user.Extension)"
    assert merged["engine"]["resolved"] is None
    assert merged["engine"]["resolution"] == resolution
    assert merged["engine"]["attention"]["resolution"] == resolution
    sidecar = _read_probe_sidecar(tmp_path)
    for view in (sidecar["merged"], *sidecar["ranks"].values()):
        assert view["resolved"] is None
        assert view["resolution"] == resolution
        assert view["worker_probe"]["responses"] == []
        assert view["worker_probe"]["error"] == resolution
    (warning,) = _worker_factory_warnings(caplog)
    assert warning.exc_info is None
    assert "user.Extension" in warning.getMessage()


# ---------------------------------------------------------------------------------------------------------------
# GPU timing
# ---------------------------------------------------------------------------------------------------------------

FPM_EXEC = RUNTIME / "fpm_exec.sh"
# Exit statuses of the gate's checker (fpm_exec.sh: pending_status = 10, then 11, invalid() exits 20).
GATE_ACCEPT, GATE_INVALID = 0, 20


def _complete_gpu_block(requested: str = "auto") -> dict:
    return {
        "requested": requested,
        "status": "complete",
        "reason": None,
        "source": "vllm_iteration_record",
        "timing_scope": "model_step_cuda",
        "clock": "cuda_event",
        "span": "execute_model_start_to_sample_tokens_return",
    }


def _host_gpu_block(requested: str = "auto", status: str = "unavailable", reason: str = "gate:device_type") -> dict:
    return {
        "requested": requested,
        "status": status,
        "reason": reason,
        "source": "vllm_iteration_record",
        "timing_scope": "model_step_cuda",
        "clock": "cuda_event",
        "span": "execute_model_start_to_sample_tokens_return",
    }


def _gpu_rank_payloads() -> list[dict]:
    """Two ranks with execution evidence and complete GPU timing. Every GPU time is FAKE: 0.9 of the wall time."""
    payloads = _execution_rank_payloads()
    for rank, payload in enumerate(payloads):
        payload["gpu_timing"] = _complete_gpu_block()
        group = payload["iteration_groups"][0]
        for result in group["rank_results"]:
            fpm = result["fpms"][0]
            measurement = fpm["benchmark_measurement"]
            for index, raw in enumerate(measurement["raw_fpms"]):
                elapsed_ms = raw["wall_time"] * 900.0
                raw["gpu_time"] = elapsed_ms / 1000.0
                raw["benchmark_sample"]["gpu_timing"] = {
                    # Rank 1 ran a dummy batch between its samples: its indices have gaps and still rise.
                    "iteration_index": 20 + index * (1 + result["dp_rank"]),
                    "elapsed_ms": elapsed_ms,
                }
            reduced = sorted(
                measurement["raw_fpms"][index]["gpu_time"] for index in measurement["estimate"]["raw_sample_indices"]
            )
            fpm["gpu_time"] = reduced[len(reduced) // 2]
        group["gpu_time"] = max(result["fpms"][0]["gpu_time"] for result in group["rank_results"])
        payload["timing"]["measured_gpu_iteration_seconds"] = group["gpu_time"]
        payload["results"][0]["fpms"] = copy.deepcopy(group["rank_results"][rank]["fpms"])
    return payloads


def _merge(payloads: list[dict], tmp_path) -> dict:
    return merge_benchmark_rank_results(
        [(rank, tmp_path / f"rank{rank}.json", data) for rank, data in enumerate(payloads)],
        tmp_path / "merged.json",
    )


def _edit_everywhere(payloads: list[dict], edit) -> None:
    """Apply ``edit(fpm)`` to rank 1's retained FPM in every copy: both groups and rank 1's own row."""
    for payload in payloads:
        edit(payload["iteration_groups"][0]["rank_results"][1]["fpms"][0])
    edit(payloads[1]["results"][0]["fpms"][0])


def test_merge_carries_complete_gpu_timing_beside_the_wall_time(tmp_path):
    payloads = _gpu_rank_payloads()
    merged = _merge(payloads, tmp_path)

    group = merged["iteration_groups"][0]
    rank_gpu_times = [result["fpms"][0]["gpu_time"] for result in group["rank_results"]]
    assert rank_gpu_times == [pytest.approx(0.009), pytest.approx(0.018)]
    assert group["gpu_time"] == max(rank_gpu_times)
    assert group["wall_time"] == 0.02
    assert merged["gpu_timing"] == _complete_gpu_block()
    assert merged["timing"]["measured_gpu_iteration_seconds"] == group["gpu_time"]
    assert merged["timing"]["measured_iteration_seconds"] == 0.02
    assert [row["fpms"][0]["gpu_time"] for row in merged["results"]] == rank_gpu_times
    for row in merged["results"]:
        for raw in row["fpms"][0]["benchmark_measurement"]["raw_fpms"]:
            record = raw["benchmark_sample"]["gpu_timing"]
            assert raw["gpu_time"] == pytest.approx(record["elapsed_ms"] / 1000.0)
            # The host-clock interval of the same sample is kept as it was.
            timing = raw["benchmark_sample"]["timing"]
            assert timing["end_monotonic"] - timing["start_monotonic"] == pytest.approx(raw["wall_time"])


@pytest.mark.parametrize("status", ["unavailable", "invalid"])
def test_merge_accepts_a_host_clock_run_that_records_why_it_has_no_gpu_time(tmp_path, status):
    payloads = _execution_rank_payloads()
    for payload in payloads:
        payload["gpu_timing"] = _host_gpu_block(status=status)

    merged = _merge(payloads, tmp_path)

    assert merged["gpu_timing"]["status"] == status
    assert "measured_gpu_iteration_seconds" not in merged["timing"]
    assert "gpu_time" not in merged["iteration_groups"][0]
    assert all("gpu_time" not in row["fpms"][0] for row in merged["results"])


@pytest.mark.parametrize("gave_up", [0, 1], ids=["rank0_gave_gpu_timing_up", "rank1_gave_gpu_timing_up"])
def test_merge_accepts_ranks_that_have_no_gpu_timing_for_different_reasons(tmp_path, gave_up):
    """The files of an attention-DP group one rank of which had no GPU timing: the other rank gave its own up
    before its first step and names that rank. The statuses must agree; the reasons need not."""
    payloads = _execution_rank_payloads()
    reasons = ["gate:device_type", "gate:device_type"]
    reasons[gave_up] = f"rank {1 - gave_up}: gpu_timing_unavailable"
    for payload, reason in zip(payloads, reasons, strict=True):
        payload["gpu_timing"] = _host_gpu_block(reason=reason)
        assert vllmbench_artifact.gpu_timing_status(payload, "r") == "unavailable"

    merged = _merge(payloads, tmp_path)

    # The merged file keeps the block of the first rank of the merge.
    assert merged["gpu_timing"] == _host_gpu_block(reason=reasons[0])
    assert "measured_gpu_iteration_seconds" not in merged["timing"]
    assert '"gpu_time"' not in json.dumps(merged)
    assert "rank_gpu_timing_diagnostics" not in merged
    assert merged["dp"]["source_ranks"] == [0, 1]


def test_merge_keeps_the_gpu_timing_diagnostics_of_every_rank(tmp_path):
    payloads = _gpu_rank_payloads()
    for rank, payload in enumerate(payloads):
        payload["gpu_timing_diagnostics"] = {"counters": {"issued_steps": 10 + rank}, "flush": {"steps": rank}}

    merged = _merge(payloads, tmp_path)

    # A rank's counters are its own: the merged file holds them by rank, not those of the first rank alone.
    assert "gpu_timing_diagnostics" not in merged
    assert merged["rank_gpu_timing_diagnostics"] == {
        str(rank): {"counters": {"issued_steps": 10 + rank}, "flush": {"steps": rank}} for rank in range(len(payloads))
    }


def test_merge_of_artifacts_without_gpu_keys_adds_none(tmp_path):
    merged = _merge(_execution_rank_payloads(), tmp_path)

    assert "gpu_timing" not in merged
    assert "measured_gpu_iteration_seconds" not in merged["timing"]
    assert "gpu_time" not in json.dumps(merged)


@pytest.mark.parametrize("invalid_rank", [0, 1])
@pytest.mark.parametrize("reason", ["iteration_index_gap:expected=3,got=5", "rank {peer}: gpu_timing_unavailable"])
def test_merge_rejects_gpu_timing_status_that_differs_across_ranks(tmp_path, invalid_rank, reason):
    """A file that says ``invalid`` beside one that says ``unavailable`` is refused, whatever the reason says."""
    payloads = _execution_rank_payloads()
    payloads[1 - invalid_rank]["gpu_timing"] = _host_gpu_block(status="unavailable")
    payloads[invalid_rank]["gpu_timing"] = _host_gpu_block(
        status="invalid", reason=reason.format(peer=1 - invalid_rank)
    )
    expected, actual = ("invalid", "unavailable") if invalid_rank == 0 else ("unavailable", "invalid")

    with pytest.raises(RuntimeError, match=f"GPU timing status mismatch at .*: expected={expected} actual={actual}"):
        _merge(payloads, tmp_path)


@pytest.mark.parametrize("rank_with_block", [0, 1])
def test_merge_rejects_a_gpu_timing_block_on_one_rank_only(tmp_path, rank_with_block):
    payloads = _execution_rank_payloads()
    payloads[rank_with_block]["gpu_timing"] = _host_gpu_block()

    with pytest.raises(RuntimeError, match="GPU timing status mismatch"):
        _merge(payloads, tmp_path)


@pytest.mark.parametrize("value", [None, 0, 0.0, -0.001, float("nan"), float("inf"), True, "0.009"])
def test_merge_rejects_a_retained_fpm_without_a_valid_gpu_time(tmp_path, value):
    payloads = _gpu_rank_payloads()

    def edit(fpm: dict) -> None:
        if value is None:
            del fpm["gpu_time"]
        else:
            fpm["gpu_time"] = value

    _edit_everywhere(payloads, edit)

    with pytest.raises(RuntimeError, match="no valid gpu_time: rank=1 benchmark_id=1"):
        _merge(payloads, tmp_path)


@pytest.mark.parametrize("value", [None, 0.0, float("nan"), False])
def test_merge_rejects_a_raw_sample_without_a_valid_gpu_time(tmp_path, value):
    payloads = _gpu_rank_payloads()

    def edit(fpm: dict) -> None:
        raw = fpm["benchmark_measurement"]["raw_fpms"][2]
        if value is None:
            del raw["gpu_time"]
        else:
            raw["gpu_time"] = value

    _edit_everywhere(payloads, edit)

    with pytest.raises(RuntimeError, match="no valid gpu_time: rank=1 benchmark_id=1 raw sample 2"):
        _merge(payloads, tmp_path)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (None, "no iteration record"),
        ({"iteration_index": 22}, "contradicts its iteration record"),
        ({"iteration_index": 22, "elapsed_ms": 1.0}, "contradicts its iteration record"),
        ({"iteration_index": 22, "elapsed_ms": float("nan")}, "contradicts its iteration record"),
        ({"iteration_index": 20, "elapsed_ms": 16.2}, "iteration index out of order"),
        ({"iteration_index": True, "elapsed_ms": 16.2}, "iteration index out of order"),
    ],
)
def test_merge_rejects_a_raw_sample_that_contradicts_its_iteration_record(tmp_path, record, message):
    payloads = _gpu_rank_payloads()

    def edit(fpm: dict) -> None:
        sample = fpm["benchmark_measurement"]["raw_fpms"][1]["benchmark_sample"]
        if record is None:
            del sample["gpu_timing"]
        else:
            sample["gpu_timing"] = dict(record)

    _edit_everywhere(payloads, edit)

    with pytest.raises(RuntimeError, match=message):
        _merge(payloads, tmp_path)


def test_merge_rejects_a_retained_gpu_time_that_is_not_the_reduction_of_its_samples(tmp_path):
    payloads = _gpu_rank_payloads()
    # The time of the first sample, which the estimate does not name.
    _edit_everywhere(payloads, lambda fpm: fpm.update(gpu_time=0.045))
    for payload in payloads:
        payload["iteration_groups"][0]["gpu_time"] = 0.045
        payload["timing"]["measured_gpu_iteration_seconds"] = 0.045

    with pytest.raises(RuntimeError, match="retained gpu time contradicts the raw reduction inputs"):
        _merge(payloads, tmp_path)


def test_merge_rejects_a_group_gpu_time_that_is_not_the_slowest_rank(tmp_path):
    payloads = _gpu_rank_payloads()
    for payload in payloads:
        payload["iteration_groups"][0]["gpu_time"] = 0.009

    with pytest.raises(RuntimeError, match="iteration gpu time mismatch"):
        _merge(payloads, tmp_path)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (None, "measured GPU timing does not match"),
        (0.5, "measured GPU timing does not match"),
        ("0.018", "measured GPU timing does not match"),
    ],
)
def test_merge_rejects_measured_gpu_seconds_that_are_not_the_sum_of_the_groups(tmp_path, value, message):
    payloads = _gpu_rank_payloads()
    if value is None:
        del payloads[1]["timing"]["measured_gpu_iteration_seconds"]
    else:
        payloads[1]["timing"]["measured_gpu_iteration_seconds"] = value

    with pytest.raises(RuntimeError, match=message):
        _merge(payloads, tmp_path)


def test_merge_rejects_measured_gpu_seconds_above_the_elapsed_time(tmp_path):
    # FAKE GPU times of 1.5 times the wall time, in a run whose elapsed time is the measured wall time.
    payloads = _gpu_rank_payloads()
    for payload in payloads:
        payload["timing"]["benchmark_elapsed_seconds"] = 0.02
        for result in payload["iteration_groups"][0]["rank_results"]:
            fpm = result["fpms"][0]
            for raw in fpm["benchmark_measurement"]["raw_fpms"]:
                raw["gpu_time"] = raw["wall_time"] * 1.5
                raw["benchmark_sample"]["gpu_timing"]["elapsed_ms"] = raw["gpu_time"] * 1000.0
            fpm["gpu_time"] = fpm["wall_time"] * 1.5
        group = payload["iteration_groups"][0]
        group["gpu_time"] = max(result["fpms"][0]["gpu_time"] for result in group["rank_results"])
        payload["timing"]["measured_gpu_iteration_seconds"] = group["gpu_time"]
    for rank, payload in enumerate(payloads):
        payload["results"][0]["fpms"] = copy.deepcopy(payload["iteration_groups"][0]["rank_results"][rank]["fpms"])

    with pytest.raises(RuntimeError, match="measured GPU timing exceeds elapsed timing"):
        _merge(payloads, tmp_path)


@pytest.mark.parametrize("where", ["retained", "raw", "group", "timing"])
@pytest.mark.parametrize("block", [None, "unavailable", "invalid"])
def test_merge_rejects_gpu_time_without_complete_gpu_timing(tmp_path, where, block):
    payloads = _execution_rank_payloads()
    if block is not None:
        for payload in payloads:
            payload["gpu_timing"] = _host_gpu_block(status=block)
    if where == "retained":
        _edit_everywhere(payloads, lambda fpm: fpm.update(gpu_time=0.018))
        message = "gpu_time without complete GPU timing: rank=1 benchmark_id=1"
    elif where == "raw":
        _edit_everywhere(payloads, lambda fpm: fpm["benchmark_measurement"]["raw_fpms"][0].update(gpu_time=0.045))
        message = "gpu_time without complete GPU timing: rank=1 benchmark_id=1 raw sample 0"
    elif where == "group":
        for payload in payloads:
            payload["iteration_groups"][0]["gpu_time"] = 0.018
        message = "iteration group carries gpu_time without complete GPU timing"
    else:
        payloads[0]["timing"]["measured_gpu_iteration_seconds"] = 0.018
        message = "records measured GPU timing without complete GPU timing"

    with pytest.raises(RuntimeError, match=message):
        _merge(payloads, tmp_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"requested": "gpu"}, "requested='gpu'"),
        ({"status": "ok"}, "status='ok'"),
        ({"reason": "left over"}, "status complete with reason"),
        ({"timing_scope": "scheduler_wall_time"}, "timing_scope='scheduler_wall_time'"),
        ({"clock": "process_local_monotonic"}, "clock='process_local_monotonic'"),
        ({"source": None}, "source=None"),
        ({"span": "schedule_to_output"}, "span='schedule_to_output'"),
        ({"requested": "host"}, "although the host clock was requested"),
        ({"status": "unavailable", "reason": None}, "status unavailable without a reason"),
        ({"status": "invalid", "reason": ""}, "status invalid without a reason"),
        (
            {"requested": "cuda-event", "status": "unavailable", "reason": "vllm_version_below_0.35.0"},
            "although CUDA-event timing was required",
        ),
        (
            {"requested": "cuda-event", "status": "invalid", "reason": "flush_time_limit:ordinal=7,limit_s=4.0"},
            "although CUDA-event timing was required",
        ),
    ],
)
def test_gpu_timing_block_is_validated(tmp_path, change, message):
    payloads = _gpu_rank_payloads()
    for payload in payloads:
        payload["gpu_timing"].update(change)

    with pytest.raises(RuntimeError, match="GPU timing block is invalid") as raised:
        _merge(payloads, tmp_path)
    assert message in str(raised.value)


def test_gpu_timing_block_must_be_an_object(tmp_path):
    payloads = _gpu_rank_payloads()
    for payload in payloads:
        payload["gpu_timing"] = "complete"

    with pytest.raises(RuntimeError, match="GPU timing block is invalid.*not an object"):
        _merge(payloads, tmp_path)


def test_gpu_timing_status_reads_each_form():
    assert vllmbench_artifact.gpu_timing_status({}, "rank0.json") is None
    assert vllmbench_artifact.gpu_timing_status({"gpu_timing": _complete_gpu_block("cuda-event")}, "r") == "complete"
    assert vllmbench_artifact.gpu_timing_status(
        {"gpu_timing": _host_gpu_block("host", reason="disabled_by_flag")}, "r"
    ) == ("unavailable")
    assert vllmbench_artifact.gpu_timing_status({"gpu_timing": _host_gpu_block(status="invalid")}, "r") == "invalid"


def test_the_block_the_timing_module_builds_is_the_block_this_module_accepts():
    """``vllmbench_timing.gpu_timing_block`` is what the scheduler writes; both modules are standard library only."""
    import vllmbench_timing as timing

    available = timing.decide_timing_source("auto", "0.35.0", gpu_iteration_timing=True, collect_stats=True)
    complete = timing.gpu_timing_block(available)
    assert complete == _complete_gpu_block()
    assert vllmbench_artifact.gpu_timing_status({"gpu_timing": complete}, "r") == "complete"
    assert {
        key: complete[key] for key in vllmbench_artifact.GPU_TIMING_IDENTITY
    } == vllmbench_artifact.GPU_TIMING_IDENTITY
    assert tuple(timing.TIMING_SOURCES) == vllmbench_artifact.GPU_TIMING_REQUESTS
    assert (timing.STATUS_COMPLETE, timing.STATUS_UNAVAILABLE, timing.STATUS_INVALID) == (
        vllmbench_artifact.GPU_TIMING_STATUSES
    )

    invalid = timing.gpu_timing_block(available, invalid_reason="iteration_index_gap:expected=3,got=5")
    assert vllmbench_artifact.gpu_timing_status({"gpu_timing": invalid}, "r") == "invalid"
    for requested, version in (("host", "0.35.0"), ("auto", "0.34.0"), ("auto", "dev")):
        block = timing.gpu_timing_block(timing.decide_timing_source(requested, version))
        assert vllmbench_artifact.gpu_timing_status({"gpu_timing": block}, "r") == "unavailable"

    # A run that required GPU timing and did not get it must have failed: its block is no block of a result.
    required = timing.decide_timing_source("cuda-event", "0.34.0")
    assert timing.timing_failure(required) == "gpu_timing_unavailable:vllm_version_below_0.35.0"
    with pytest.raises(RuntimeError, match="although CUDA-event timing was required"):
        vllmbench_artifact.gpu_timing_status({"gpu_timing": timing.gpu_timing_block(required)}, "r")
    # The unit of a sample's gpu_time, as ``_validate_gpu_measurement`` holds it against its record.
    assert timing.gpu_time_seconds(16.2) == 16.2 / 1000.0


# ---------------------------------------------------------------------------------------------------------------
# Envelope
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("version", [1, 3, "2", None])
def test_merge_rejects_another_envelope_version(tmp_path, version):
    payloads = _execution_rank_payloads()
    payloads[1]["schema_version"] = version

    with pytest.raises(RuntimeError, match="schema_version=.*expected 2"):
        _merge(payloads, tmp_path)


def test_merge_rejects_an_fpm_with_a_power_block(tmp_path):
    payloads = _execution_rank_payloads()
    _edit_everywhere(payloads, lambda fpm: fpm.update(power={"status": "measured", "gpus": []}))

    with pytest.raises(RuntimeError, match="carries a power block.*rank=1 benchmark_id=1"):
        _merge(payloads, tmp_path)


# ---------------------------------------------------------------------------------------------------------------
# The wait: required GPU timing, the launcher's facts, an engine that ends, stale files
# ---------------------------------------------------------------------------------------------------------------


def _write_rank_files(base_path: Path, payloads: list[dict]) -> list[Path]:
    paths = [vllmbench_artifact.benchmark_rank_path(base_path, rank) for rank in range(len(payloads))]
    for path, payload in zip(paths, payloads, strict=True):
        path.write_text(json.dumps(payload))
    return paths


def _fake_vllm_config(*, size: int = 1, rank: int = 0, local: int = 1, external: bool = False, hybrid: bool = False):
    """A FAKE engine config with the parallel fields the module reads."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=size,
            data_parallel_rank=rank,
            data_parallel_size_local=local,
            data_parallel_external_lb=external,
            data_parallel_hybrid_lb=hybrid,
        )
    )


@pytest.mark.asyncio
async def test_wait_with_required_gpu_timing_refuses_a_host_clock_run_and_writes_no_merged_file(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    payloads = _execution_rank_payloads()
    for payload in payloads:
        payload["gpu_timing"] = _host_gpu_block()
    _write_rank_files(base_path, payloads)

    with pytest.raises(RuntimeError, match="no complete GPU timing although CUDA-event timing was required"):
        await wait_and_load_benchmark(
            {"output_path": str(base_path), "timeout": 1}, _fake_vllm_config(size=2), require_gpu_timing=True
        )

    assert not (tmp_path / "benchmark_merged.json").exists()


@pytest.mark.asyncio
async def test_wait_with_required_gpu_timing_refuses_an_artifact_without_the_block(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    _write_rank_files(base_path, _execution_rank_payloads())

    with pytest.raises(RuntimeError, match="gpu_timing=None"):
        await wait_and_load_benchmark(
            {"output_path": str(base_path), "timeout": 1}, _fake_vllm_config(size=2), require_gpu_timing=True
        )


@pytest.mark.asyncio
async def test_wait_with_required_gpu_timing_merges_a_complete_run_and_records_the_launcher(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    payloads = _gpu_rank_payloads()
    for payload in payloads:
        payload["gpu_timing"]["requested"] = "cuda-event"
    rank_paths = _write_rank_files(base_path, payloads)
    facts = {"vllm_version": "0.35.0", "timing": {"requested": "cuda-event", "enabled": True, "reason": None}}

    merged = await wait_and_load_benchmark(
        {"output_path": str(base_path), "timeout": 1},
        _fake_vllm_config(size=2),
        require_gpu_timing=True,
        launcher_facts=facts,
    )

    on_disk = json.loads((tmp_path / "benchmark_merged.json").read_text())
    assert on_disk == merged
    assert on_disk["launcher"] == facts
    assert on_disk["gpu_timing"]["status"] == "complete"
    assert on_disk["rank_files"] == [str(path) for path in rank_paths]
    # The launcher's dict is copied.
    facts["later"] = True
    assert "later" not in merged["launcher"]


@pytest.mark.asyncio
async def test_wait_without_launcher_facts_leaves_the_rank_files_as_the_scheduler_wrote_them(monkeypatch, tmp_path):
    """A caller that hands over no facts, as before the rank files had the entry: not a byte of them changes."""
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    rank_paths = _write_rank_files(base_path, _gpu_rank_payloads())
    before = [path.read_bytes() for path in rank_paths]

    merged = await wait_and_load_benchmark({"output_path": str(base_path), "timeout": 1}, _fake_vllm_config(size=2))

    assert [path.read_bytes() for path in rank_paths] == before
    assert "launcher" not in merged
    assert "launcher" not in json.loads((tmp_path / "benchmark_merged.json").read_text())


@pytest.mark.asyncio
async def test_wait_adds_the_launchers_entry_to_every_rank_file_it_accepted_and_changes_nothing_else(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    payloads = _gpu_rank_payloads()
    rank_paths = _write_rank_files(base_path, payloads)
    facts = {"engine": {"distributed_executor_backend": "mp", "distributed_executor_backend_defaulted": True}}
    written = []
    real_write = vllmbench_artifact.write_json_atomic

    def recording_write(path, data):
        written.append(path)
        real_write(path, data)

    monkeypatch.setattr(vllmbench_artifact, "write_json_atomic", recording_write)

    merged = await wait_and_load_benchmark(
        {"output_path": str(base_path), "timeout": 1}, _fake_vllm_config(size=2), launcher_facts=facts
    )

    for path, payload in zip(rank_paths, payloads, strict=True):
        on_disk = json.loads(path.read_text())
        assert on_disk.pop("launcher") == facts
        assert on_disk == payload
        # The entry is the last key, so the scheduler's keys keep their places.
        assert list(json.loads(path.read_text()))[-1] == "launcher"
    assert merged["launcher"] == facts
    # The rank files first: a reader who finds the merged file finds the entry in every file of the run.
    assert written == [*rank_paths, tmp_path / "benchmark_merged.json"]
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "benchmark.json",
        "benchmark_dp1.json",
        "benchmark_merged.json",
    ]
    # A rank file with the entry is accepted again, by the merge and by the gate's checker of rank files.
    again = [(rank, path, json.loads(path.read_text())) for rank, path in enumerate(rank_paths)]
    assert (
        vllmbench_artifact.merge_benchmark_rank_results(again, tmp_path / "benchmark_merged.json")["launcher"] == facts
    )


@pytest.mark.asyncio
async def test_wait_leaves_the_rank_files_of_a_run_it_does_not_accept(monkeypatch, tmp_path):
    """The scheduler's own account of a failed run is never rewritten, also with facts to record."""
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    payloads = _execution_rank_payloads()
    payloads[1].update(status="failed", valid=False, usable=False, error="benchmark point failed")
    rank_paths = _write_rank_files(base_path, payloads)
    before = [path.read_bytes() for path in rank_paths]

    with pytest.raises(RuntimeError, match="incomplete results.*status='failed'"):
        await wait_and_load_benchmark(
            {"output_path": str(base_path), "timeout": 1}, _fake_vllm_config(size=2), launcher_facts={"a": 1}
        )

    assert [path.read_bytes() for path in rank_paths] == before
    assert not (tmp_path / "benchmark_merged.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("ranks", [1, 2])
async def test_a_write_error_at_the_merged_file_leaves_accepted_rank_files_with_the_entry(monkeypatch, tmp_path, ranks):
    """The run was accepted and the launcher's files are being written when a write fails: the rank files
    already carry the entry, no merged file exists, and each rank file differs from the scheduler's by the
    entry alone. Nothing of the code under test is replaced: the merged file's temporary path is a directory."""
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    payloads = _execution_rank_payloads() if ranks == 2 else [_single_rank_benchmark_payload()]
    rank_paths = _write_rank_files(base_path, payloads)
    (tmp_path / "benchmark_merged.json.tmp").mkdir()

    with pytest.raises(IsADirectoryError):
        await wait_and_load_benchmark(
            {"output_path": str(base_path), "timeout": 1}, _fake_vllm_config(size=ranks), launcher_facts={"a": 1}
        )

    assert not (tmp_path / "benchmark_merged.json").exists()
    for path, payload in zip(rank_paths, payloads, strict=True):
        on_disk = json.loads(path.read_text())
        assert on_disk.pop("launcher") == {"a": 1}
        assert on_disk == payload


def test_the_block_is_missing_only_from_files_the_scheduler_of_this_producer_did_not_write(tmp_path):
    """``gpu_timing_status`` says None for a file without the block. The scheduler of this producer writes the
    block on every clock; the launcher's own failed artifact is the file of this producer that has none."""
    failed = vllmbench_artifact.build_failed_rank_artifact(
        mode="decode",
        run_id="r" * 32,
        dp_rank=0,
        dp_size=1,
        reason="engine_failed: the engine build raised RuntimeError",
        started_at="2026-01-01T00:00:00Z",
        completed_at="2026-01-01T00:00:01Z",
        elapsed_seconds=1.0,
    )
    assert failed["producer"]["name"] == vllmbench_artifact.PRODUCER_NAME
    assert failed["producer"]["written_by"] == "launcher"
    assert vllmbench_artifact.GPU_TIMING_KEY not in failed
    assert vllmbench_artifact.gpu_timing_status(failed, tmp_path / "benchmark.json") is None

    # A run of this producer that could not time on the GPU: the block is there and says why.
    host_clock = {
        vllmbench_artifact.GPU_TIMING_KEY: {
            "requested": "auto",
            "status": "unavailable",
            "reason": "vllm_version_below_0.35.0",
        }
    }
    assert vllmbench_artifact.gpu_timing_status(host_clock, tmp_path / "benchmark.json") == "unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[]", "are not a JSON object but list"),
        ("null", "are not a JSON object but NoneType"),
        ('"complete"', "are not a JSON object but str"),
    ],
)
async def test_wait_takes_a_rank_file_that_is_no_json_object_for_a_failed_run(monkeypatch, tmp_path, text, message):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    base_path.write_text(text)

    with pytest.raises(RuntimeError, match=message) as raised:
        await wait_and_load_benchmark({"output_path": str(base_path), "timeout": 1}, _fake_vllm_config())

    assert str(base_path) in str(raised.value)
    assert not (tmp_path / "benchmark_merged.json").exists()


def _dp_block_is_null(payload: dict) -> None:
    payload["dp"] = None


def _fpms_are_text(payload: dict) -> None:
    payload["results"][0]["fpms"] = "x"


def _group_point_is_null(payload: dict) -> None:
    payload["iteration_groups"][0]["point"] = None


def _group_fpm_is_null(payload: dict) -> None:
    payload["iteration_groups"][0]["rank_results"][0]["fpms"] = [None]


# JSON keeps an integer of any size, and no float holds these: a number check raises ``OverflowError`` on them.
def _elapsed_time_is_beyond_a_float(payload: dict) -> None:
    payload["timing"]["benchmark_elapsed_seconds"] = 10**400


def _dp_size_is_beyond_a_range(payload: dict) -> None:
    payload["dp"]["size"] = 10**400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage",
    [
        _dp_block_is_null,
        _fpms_are_text,
        _group_point_is_null,
        _group_fpm_is_null,
        _elapsed_time_is_beyond_a_float,
        _dp_size_is_beyond_a_range,
    ],
)
async def test_wait_takes_a_rank_file_of_another_form_for_a_failed_run(monkeypatch, tmp_path, damage):
    """JSON objects that pass the status and coverage checks and are no rank artifacts: the failure is the
    run's (``RuntimeError``, as for a file that does not validate), not an error of the launcher's own code."""
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    payload = _single_rank_benchmark_payload()
    damage(payload)
    base_path.write_text(json.dumps(payload))
    before = base_path.read_bytes()

    with pytest.raises(RuntimeError, match="do not have the form of a rank artifact: ") as raised:
        await wait_and_load_benchmark(
            {"output_path": str(base_path), "timeout": 1}, _fake_vllm_config(), launcher_facts={"a": 1}
        )

    # The kind of the error and where it was raised are in the one line.
    kinds = "|".join(kind.__name__ for kind in vllmbench_artifact._MALFORMED_ERRORS)
    assert re.search(rf": ({kinds}): .* \(\w+, line \d+\)$", str(raised.value))
    assert str(base_path) in str(raised.value)
    # The launcher tells this failure from one of a file that does not validate, and prints the cause.
    assert type(raised.value) is vllmbench_artifact.BenchmarkMalformedError
    assert isinstance(raised.value.__cause__, vllmbench_artifact._MALFORMED_ERRORS)
    assert raised.value.__cause__.__traceback__ is not None
    assert base_path.read_bytes() == before
    assert not (tmp_path / "benchmark_merged.json").exists()


@pytest.mark.asyncio
async def test_wait_gives_up_when_the_engine_ends_before_the_rank_files(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    asked = []

    def engine_failure():
        asked.append(len(asked))
        return None if len(asked) < 3 else "vLLM reports the engine as dead"

    async def no_wait(_delay):
        return None

    monkeypatch.setattr("vllmbench_artifact.asyncio.sleep", no_wait)

    with pytest.raises(vllmbench_artifact.BenchmarkEngineError, match="engine ended before.*engine as dead") as raised:
        await wait_and_load_benchmark(
            {"output_path": str(base_path), "timeout": 900}, _fake_vllm_config(), engine_failure=engine_failure
        )

    assert str(base_path) in str(raised.value)
    assert asked == [0, 1, 2]
    # No rank file is there, so the text ends with the missing paths.
    assert str(raised.value) == (
        "The engine ended before the self-benchmark published its results: vLLM reports the engine as dead. "
        f"Missing: {[base_path]}"
    )


@pytest.mark.asyncio
async def test_wait_names_the_error_of_a_failed_rank_file_when_the_engine_ended_with_others_missing(
    monkeypatch, tmp_path
):
    """Data-parallel ranks: the rank whose scheduler aborted wrote its failed file before its process ended, and
    vLLM then ended the other ranks before they wrote theirs. The file that is there holds the cause."""
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    cause = "gpu_timing_invalid:flush_steps_exhausted:point=3"
    (tmp_path / "benchmark_dp1.json").write_text(json.dumps({"status": "failed", "valid": False, "error": cause}))
    # Neither a rank file of a run that did not fail nor one that cannot be read adds to the text.
    (tmp_path / "benchmark_dp2.json").write_text(json.dumps(_single_rank_benchmark_payload()))
    (tmp_path / "benchmark_dp3.json").write_text("{not json")
    before = (tmp_path / "benchmark_dp1.json").read_bytes()

    with pytest.raises(vllmbench_artifact.BenchmarkEngineError) as raised:
        await wait_and_load_benchmark(
            {"output_path": str(base_path), "timeout": 900},
            _fake_vllm_config(size=4, local=4),
            engine_failure=lambda: "vLLM reports the engine as dead",
            launcher_facts={"a": 1},
        )

    assert str(raised.value) == (
        "The engine ended before the self-benchmark published its results: vLLM reports the engine as dead. "
        f"Missing: {[base_path]}. Failed rank files: benchmark_dp1.json: {cause}"
    )
    assert (tmp_path / "benchmark_dp1.json").read_bytes() == before
    assert not (tmp_path / "benchmark_merged.json").exists()


def test_failed_rank_file_errors_are_listed_in_the_order_of_the_ranks(tmp_path):
    paths = [tmp_path / name for name in ("benchmark.json", "benchmark_dp1.json", "benchmark_dp2.json", "gone.json")]
    paths[0].write_text(json.dumps({"status": "failed", "error": "first"}))
    paths[1].write_text(json.dumps({"status": "failed", "error": None}))
    paths[2].write_text(json.dumps({"status": "failed", "error": "third"}))

    assert vllmbench_artifact.failed_rank_file_errors(paths) == ["benchmark.json: first", "benchmark_dp2.json: third"]
    assert vllmbench_artifact.failed_rank_file_errors([]) == []


@pytest.mark.asyncio
async def test_wait_takes_rank_files_that_an_engine_wrote_just_before_it_ended(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"

    def engine_failure():
        # The scheduler's file lands between the poll that missed it and the question about the engine.
        base_path.write_text(json.dumps(_single_rank_benchmark_payload()))
        return "vLLM reports the engine as dead"

    merged = await wait_and_load_benchmark(
        {"output_path": str(base_path), "timeout": 900}, _fake_vllm_config(), engine_failure=engine_failure
    )

    assert merged["status"] == "complete"


@pytest.mark.asyncio
async def test_wait_does_not_ask_about_the_engine_once_the_files_are_there(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    base_path.write_text(json.dumps(_single_rank_benchmark_payload()))

    def engine_failure():
        raise AssertionError("the engine was asked although every rank file exists")

    merged = await wait_and_load_benchmark(
        {"output_path": str(base_path), "timeout": 900}, _fake_vllm_config(), engine_failure=engine_failure
    )

    assert merged["status"] == "complete"


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (_fake_vllm_config(), (0, 1)),
        (_fake_vllm_config(size=4, local=4), (0, 4)),
        (_fake_vllm_config(size=4, rank=2, local=1, external=True), (2, 1)),
        (_fake_vllm_config(size=4, rank=2, local=2, hybrid=True), (2, 2)),
    ],
)
def test_dp_range_follows_the_load_balancing_mode(config, expected):
    assert vllmbench_artifact.get_dp_range_for_worker(config) == expected


def test_output_paths_follow_the_dp_range_and_the_environment(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    cfg = {"output_path": str(tmp_path / "benchmark.json")}

    assert vllmbench_artifact.benchmark_output_paths(cfg, _fake_vllm_config()) == (
        [0],
        [tmp_path / "benchmark.json"],
        tmp_path / "benchmark_merged.json",
    )
    assert vllmbench_artifact.benchmark_output_paths(cfg, _fake_vllm_config(size=4, rank=2, local=2, hybrid=True)) == (
        [2, 3],
        [tmp_path / "benchmark_dp2.json", tmp_path / "benchmark_dp3.json"],
        tmp_path / "benchmark_dp2_merged.json",
    )
    assert benchmark_worker_probe_path(tmp_path / "benchmark_dp2_merged.json") == (
        tmp_path / "benchmark_dp2_merged_worker_probe.json"
    )

    monkeypatch.setenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, str(tmp_path / "other" / "benchmark_results.json"))
    assert vllmbench_artifact.benchmark_output_paths(cfg, _fake_vllm_config(size=2, local=2)) == (
        [0, 1],
        [tmp_path / "other" / "benchmark_results.json", tmp_path / "other" / "benchmark_results_dp1.json"],
        tmp_path / "other" / "benchmark_results_merged.json",
    )


def test_remove_stale_outputs_deletes_this_launchers_files_and_nothing_else(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    cfg = {"output_path": str(tmp_path / "benchmark.json")}
    own = [
        tmp_path / "benchmark.json",
        tmp_path / "benchmark_dp1.json",
        tmp_path / "benchmark_merged.json",
        tmp_path / "benchmark_merged_worker_probe.json",
    ]
    others = [
        tmp_path / "benchmark_dp2.json",  # the rank of another launcher
        tmp_path / "benchmark_dp2_merged.json",
        tmp_path / "benchmark-points.json",
        tmp_path / "resolved-config.json",
    ]
    for path in (*own[:2], *own[3:], *others):  # no merged file of this launcher was left
        path.write_text("{}")

    removed = vllmbench_artifact.remove_stale_outputs(cfg, _fake_vllm_config(size=4, local=2, hybrid=True))

    assert removed == [own[0], own[1], own[3]]
    assert not any(path.exists() for path in own)
    assert all(path.exists() for path in others)
    assert vllmbench_artifact.remove_stale_outputs(cfg, _fake_vllm_config(size=4, local=2, hybrid=True)) == []


# ---------------------------------------------------------------------------------------------------------------
# The launcher's failed rank artifact, and the gate's checker
# ---------------------------------------------------------------------------------------------------------------


def _gate(rank_paths, mode: str, *, start_rank: int = 0) -> subprocess.CompletedProcess:
    """Run the checker of fpm_exec.sh as the gate does: ``python3 - <start_rank> <mode> <schema> <rank paths...>``."""
    script = FPM_EXEC.read_text(encoding="utf-8")
    assert script.count("check_result_files() {") == 1
    source = script.split("check_result_files() {", 1)[1].split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    return subprocess.run(
        [sys.executable, "-", str(start_rank), mode, "2", *(str(path) for path in rank_paths)],
        input=source,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )


def _failed_artifact(**changes) -> dict:
    arguments = {
        "mode": "decode",
        "run_id": "0123456789abcdef0123456789abcdef",
        "dp_rank": 0,
        "dp_size": 1,
        "reason": "engine_failed: the engine build raised RuntimeError: Engine core initialization failed",
        "started_at": "2026-01-01T00:00:00Z",
        "completed_at": "2026-01-01T00:01:00Z",
        "elapsed_seconds": 60.0,
        "config": {"warmup_iterations": 5, "timeout": 900, "timing_source": "auto"},
        "producer": {"vllm_version": "0.35.0", "vllm_version_tested": True},
    }
    arguments.update(changes)
    return vllmbench_artifact.build_failed_rank_artifact(**arguments)


def test_failed_rank_artifact_says_who_wrote_it_and_why():
    payload = _failed_artifact()

    assert payload["schema_version"] == 2
    assert payload["artifact_type"] == "rank"
    assert (payload["status"], payload["valid"], payload["usable"]) == ("failed", False, False)
    assert payload["error"] == payload["errors"][0]
    assert payload["error"].startswith("engine_failed: ")
    assert payload["config"] == {"mode": "decode", "warmup_iterations": 5, "timeout": 900, "timing_source": "auto"}
    assert payload["coverage"] == {"expected_points": 0, "completed_points": 0, "skipped_points": 0}
    assert payload["dp"] == {"rank": 0, "size": 1}
    assert payload["results"] == payload["iteration_groups"] == payload["skipped_points"] == []
    assert payload["producer"] == {
        "name": "aisim_vllmbench",
        "artifact_format": 1,
        "written_by": "launcher",
        "vllm_version": "0.35.0",
        "vllm_version_tested": True,
    }
    assert "gpu_timing" not in payload
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload


def test_failed_rank_artifact_keeps_its_own_identity_keys():
    payload = _failed_artifact(
        config={"mode": "prefill", "timeout": 1}, producer={"name": "someone else", "written_by": "scheduler"}
    )

    assert payload["config"] == {"mode": "decode", "timeout": 1}
    assert payload["producer"] == {"name": "aisim_vllmbench", "artifact_format": 1, "written_by": "launcher"}


def test_failed_rank_artifact_is_refused_by_the_merge_and_by_the_gate(tmp_path):
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(_failed_artifact()))

    with pytest.raises(RuntimeError, match="incomplete results.*status='failed'") as raised:
        vllmbench_artifact.validate_benchmark_rank_payload(json.loads(path.read_text()), path)
    # The reason of the failed artifact is in the refusal, after the coverage Dynamo's message ends with.
    assert str(raised.value).endswith(
        "missing_phases=[] "
        "error='engine_failed: the engine build raised RuntimeError: Engine core initialization failed'"
    )
    done = _gate([path], "decode")
    assert done.returncode == GATE_INVALID
    assert "status='failed'" in done.stderr
    assert "engine_failed: the engine build raised" in done.stderr


def test_failed_rank_artifacts_never_replace_a_file_that_is_there(tmp_path):
    scheduler_file = tmp_path / "benchmark.json"
    scheduler_file.write_text('{"status": "failed", "error": "benchmark point failed"}')
    link = tmp_path / "benchmark_dp2.json"
    link.symlink_to(tmp_path / "nowhere.json")
    missing = tmp_path / "benchmark_dp1.json"

    written, kept = vllmbench_artifact.write_failed_rank_artifacts(
        [
            (scheduler_file, _failed_artifact()),
            (missing, _failed_artifact(dp_rank=1, dp_size=3)),
            (link, _failed_artifact(dp_rank=2, dp_size=3)),
        ]
    )

    assert (written, kept) == ([missing], [scheduler_file, link])
    assert json.loads(scheduler_file.read_text())["error"] == "benchmark point failed"
    assert json.loads(missing.read_text())["dp"] == {"rank": 1, "size": 3}
    assert link.is_symlink() and not (tmp_path / "nowhere.json").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "benchmark.json",
        "benchmark_dp1.json",
        "benchmark_dp2.json",
    ]


def _gate_ready_rank_payload(dp_rank: int, size: int, gpu: bool) -> dict:
    """A FAKE complete rank artifact with the keys the gate's checker reads, with or without GPU timing."""
    payload = (_gpu_rank_payloads() if gpu else _execution_rank_payloads())[dp_rank]
    assert size == 2
    payload.update(status="complete", usable=True, stop_reason=None, missing_phases=[], error=None)
    payload["config"] = {"mode": "decode", "timing_source": "auto"}
    payload["engine"] = _engine_block(dp_rank)
    payload["engine"]["parallel"].update(pipeline_parallel_size=1, prefill_context_parallel_size=1)
    payload["producer"] = {"name": "aisim_vllmbench", "artifact_format": 1, "written_by": "scheduler"}
    return payload


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu", [False, True])
async def test_the_gate_accepts_the_files_of_a_complete_run_once_the_sidecar_is_written(monkeypatch, tmp_path, gpu):
    monkeypatch.delenv(ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    base_path = tmp_path / "benchmark.json"
    rank_paths = _write_rank_files(base_path, [_gate_ready_rank_payload(rank, 2, gpu) for rank in range(2)])
    bench_cfg = {"output_path": str(base_path), "timeout": 1}

    merged = await wait_and_load_benchmark(bench_cfg, _fake_vllm_config(size=2, local=2), launcher_facts={"a": 1})

    # Rank files and the merged file are there; the merged file names a sidecar that is not written yet.
    waiting = _gate(rank_paths, "decode")
    assert waiting.returncode == 11, waiting.stderr
    responses = [
        _worker_probe_response(dp_rank=rank, worker_rank=worker, tp_rank=worker)
        for rank in range(2)
        for worker in range(4)
    ]
    await attach_engine_resolved(merged, SimpleNamespace(collective_rpc=AsyncMock(return_value=responses)))

    accepted = _gate(rank_paths, "decode")
    assert accepted.returncode == GATE_ACCEPT, accepted.stderr
    sidecar = json.loads((tmp_path / "benchmark_merged_worker_probe.json").read_text())
    assert sidecar["merged"]["resolution"] == "worker_probe"
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "benchmark.json",
        "benchmark_dp1.json",
        "benchmark_merged.json",
        "benchmark_merged_worker_probe.json",
    ]
    on_disk = json.loads((tmp_path / "benchmark_merged.json").read_text())
    assert ("gpu_timing" in on_disk) is gpu
    assert ("measured_gpu_iteration_seconds" in on_disk["timing"]) is gpu
