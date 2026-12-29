# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_vllm_instrumented_scheduler.py at
# 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.
# The FAKE engine loops and the FAKE worker timer of the GPU-timing tests follow vLLM v0.35.0 (Apache-2.0,
# copyright contributors to the vLLM project), vllm/v1/engine/core.py and vllm/v1/worker/iteration_timing.py:
# https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914
"""Unit tests of ``runtime/vllmbench_scheduler.py``, ``vllmbench_types.py`` and ``vllmbench_sync.py``.

They need vLLM and skip as a whole where it is not installed. The production scheduler is heavy to construct
(needs a real ``VllmConfig`` + ``KVCacheConfig`` + ``StructuredOutputManager``), so most tests invoke its methods
as unbound functions against a minimal stub built with ``object.__new__`` -- this exercises the real function
bodies without spinning up vLLM engine internals. No engine is started and no GPU is used.

The runtime modules are loaded flat from the runtime directory, as the pod loads them.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.unit.collector._real_vllm import require_real_vllm

require_real_vllm()

import torch
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.request import RequestStatus

try:
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, ManagerConfig

    _HAS_KV_CACHE_GROUPS = True
except ImportError:
    # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU); remove once they ship 0.35.
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheGroupSpec,
        SlidingWindowSpec,
    )

    _HAS_KV_CACHE_GROUPS = False


def _make_full_attention_group(
    layer_names: list[str],
    *,
    block_size: int = 16,
    num_kv_heads: int = 1,
    head_size: int = 8,
    dtype=torch.bfloat16,
):
    if _HAS_KV_CACHE_GROUPS:
        spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
        )
        return KVCacheGroup(
            kv_cache_specs=dict.fromkeys(layer_names, spec),
            manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
            block_size=block_size,
        )
    return KVCacheGroupSpec(
        layer_names=layer_names,
        kv_cache_spec=FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
        ),
    )


def _make_sliding_window_group(
    layer_names: list[str],
    *,
    sliding_window: int,
    block_size: int = 16,
    num_kv_heads: int = 1,
    head_size: int = 8,
    dtype=torch.bfloat16,
):
    if _HAS_KV_CACHE_GROUPS:
        spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
        )
        return KVCacheGroup(
            kv_cache_specs=dict.fromkeys(layer_names, spec),
            manager_config=ManagerConfig(
                SlidingWindowManager,
                SlidingWindowManager.Params(sliding_window=sliding_window),
            ),
            block_size=block_size,
        )
    return KVCacheGroupSpec(
        layer_names=layer_names,
        kv_cache_spec=SlidingWindowSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
            sliding_window=sliding_window,
        ),
    )


def _make_mamba_spec(*, block_size: int = 16, mamba_cache_mode: str = "align"):
    # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU) accept mamba_cache_mode on MambaSpec;
    # remove once they ship 0.35.
    extra = {"mamba_cache_mode": mamba_cache_mode} if "mamba_cache_mode" in MambaSpec.__dataclass_fields__ else {}
    return MambaSpec(block_size=block_size, shapes=(), dtypes=(), **extra)


@pytest.fixture(autouse=True)
def _isolate_synthetic_content_env(monkeypatch):
    """Synthetic-prompt content selection and the giant-KV repeat knobs read
    the process environment; tests that want a non-default path set it
    explicitly."""
    monkeypatch.delenv("DYN_BENCH_PREFILL_CONTENT", raising=False)
    monkeypatch.delenv("DYN_BENCH_POOL_TAG", raising=False)
    monkeypatch.delenv("DYN_BENCH_CONTENT_SEED", raising=False)
    monkeypatch.delenv("DYN_BENCH_PREFILL_REAL_SEED", raising=False)
    monkeypatch.delenv("DYN_BENCH_GIANT_KV_THRESHOLD", raising=False)
    monkeypatch.delenv("DYN_BENCH_GIANT_KV_REPEATS", raising=False)


RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_scheduler as scheduler_module
import vllmbench_types as types_module
from vllmbench_points import BenchmarkAdditionalConfig, get_benchmark_config
from vllmbench_scheduler import (
    BenchmarkConfig,
    BenchmarkPoint,
    VllmBenchScheduler,
    _BenchPhase,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _vllm_logs_reach_caplog(monkeypatch):
    """The runtime logs under vLLM's logger, which does not propagate; let ``caplog`` see its records."""
    monkeypatch.setattr(logging.getLogger("vllm"), "propagate", True)


STRUCTURED_OUTPUT_WAITING_STATUS = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR


def _benchmark_capacity(
    *,
    max_model_len: int = 256,
    max_num_scheduled_tokens: int = 10_000,
    max_num_running_reqs: int = 10_000,
    usable_blocks_without_watermark: int = 1_000,
    usable_blocks_with_watermark: int | None = None,
    grid_invariants_digest: str = "a" * 64,
):
    if usable_blocks_with_watermark is None:
        usable_blocks_with_watermark = usable_blocks_without_watermark
    return scheduler_module._BenchmarkCapacityEnvelope(
        max_model_len=max_model_len,
        max_num_scheduled_tokens=max_num_scheduled_tokens,
        max_num_running_reqs=max_num_running_reqs,
        usable_blocks_without_watermark=usable_blocks_without_watermark,
        usable_blocks_with_watermark=usable_blocks_with_watermark,
        grid_invariants_digest=grid_invariants_digest,
    )


def _install_test_capacity_preflight(stub, capacity=None):
    capacity = capacity or _benchmark_capacity()
    stub._bench_make_local_capacity = lambda: capacity
    stub._bench_synchronizer = None
    if getattr(stub, "kv_cache_manager", None) is None:
        # Keep a caller's manager: _bench_blocks_per_req reads its coordinator's
        # managers, not the groups installed here.
        stub.kv_cache_manager = SimpleNamespace(kv_cache_config=SimpleNamespace(kv_cache_groups=[]))
    # ``_bench_build_grid`` re-filters the decode capture list against the
    # negotiated request limit before generating the grid; stubs that don't
    # model captures still need the attribute to exist.
    if not hasattr(stub, "_bench_decode_capture_sizes"):
        stub._bench_decode_capture_sizes = []


def _make_request(status, num_tokens: int, num_computed_tokens: int = 0):
    """Build a minimal stand-in for ``vllm.v1.request.Request``.

    Only the three attributes read by ``_compute_queued`` are populated.
    """
    return SimpleNamespace(
        status=status,
        num_tokens=num_tokens,
        num_computed_tokens=num_computed_tokens,
    )


def _run_compute_queued(waiting, kv_holding_waiting):
    """Invoke the real ``VllmBenchScheduler._compute_queued`` on a stub.

    Bypasses ``__init__`` (which needs full vLLM config) and populates only
    the two attributes the method reads.
    """
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub.waiting = waiting
    stub.kv_holding_waiting = kv_holding_waiting
    return VllmBenchScheduler._compute_queued(stub)


class _CachedRequestStub:
    def __init__(self, req_ids=None, num_computed_tokens=None, context_phase_ids=None):
        self.req_ids = req_ids or []
        self.num_computed_tokens = num_computed_tokens or []
        self._context_phase_ids = set(context_phase_ids or [])

    def is_context_phase(self, req_id):
        return req_id in self._context_phase_ids


def _make_new_request(req_id: str, prompt_len: int, num_computed_tokens: int):
    return SimpleNamespace(
        req_id=req_id,
        prompt_token_ids=[0] * prompt_len,
        num_computed_tokens=num_computed_tokens,
    )


def _run_extract_scheduled(
    new_reqs,
    num_scheduled_tokens,
    *,
    cached=None,
    bench_decode_ids=None,
):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._prompt_len_per_req = {}
    stub._bench_active = bench_decode_ids is not None
    stub._bench_phase = _BenchPhase.DECODE_SWEEP if bench_decode_ids is not None else _BenchPhase.IDLE
    stub._bench_active_req_ids = set(bench_decode_ids or [])
    output = SimpleNamespace(
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=cached or _CachedRequestStub(),
        num_scheduled_tokens=num_scheduled_tokens,
    )
    return VllmBenchScheduler._extract_scheduled(stub, output)


# ---------------------------------------------------------------------------
# scheduled_requests classification
# ---------------------------------------------------------------------------


def test_extract_scheduled_counts_normal_new_requests_as_prefill():
    metrics = _run_extract_scheduled(
        [_make_new_request("req-1", prompt_len=128, num_computed_tokens=0)],
        {"req-1": 128},
    )

    assert metrics.num_prefill_requests == 1
    assert metrics.sum_prefill_tokens == 128
    assert metrics.sum_prefill_kv_tokens == 0
    assert metrics.num_decode_requests == 0
    assert metrics.sum_decode_kv_tokens == 0


def test_extract_scheduled_reports_prefill_kv_reads():
    metrics = _run_extract_scheduled(
        [_make_new_request("req-1", prompt_len=128, num_computed_tokens=32)],
        {"req-1": 96},
    )

    assert metrics.num_prefill_requests == 1
    assert metrics.sum_prefill_tokens == 96
    assert metrics.sum_prefill_kv_tokens == 32
    assert metrics.num_decode_requests == 0


def test_extract_scheduled_aggregates_batched_prefill_kv_reads():
    metrics = _run_extract_scheduled(
        [
            _make_new_request("req-1", prompt_len=128, num_computed_tokens=32),
            _make_new_request("req-2", prompt_len=128, num_computed_tokens=32),
            _make_new_request("req-3", prompt_len=128, num_computed_tokens=32),
        ],
        {"req-1": 96, "req-2": 96, "req-3": 96},
    )

    assert metrics.num_prefill_requests == 3
    assert metrics.sum_prefill_tokens == 288
    assert metrics.sum_prefill_kv_tokens == 96
    assert metrics.var_prefill_length == 0.0


def test_extract_scheduled_counts_benchmark_decode_new_requests_as_decode():
    metrics = _run_extract_scheduled(
        [
            _make_new_request("__bench_0", prompt_len=17, num_computed_tokens=16),
            _make_new_request("__bench_1", prompt_len=17, num_computed_tokens=16),
        ],
        {"__bench_0": 1, "__bench_1": 1},
        bench_decode_ids={"__bench_0", "__bench_1"},
    )

    assert metrics.num_prefill_requests == 0
    assert metrics.sum_prefill_tokens == 0
    assert metrics.sum_prefill_kv_tokens == 0
    assert metrics.num_decode_requests == 2
    assert metrics.sum_decode_kv_tokens == 32


@pytest.mark.parametrize(
    ("point_type", "num_prefill", "num_decode", "expected"),
    [
        ("prefill", 1, 0, True),
        ("prefill", 0, 1, False),
        ("decode", 0, 1, True),
        ("decode", 1, 0, False),
    ],
)
def test_benchmark_records_only_current_point_forward_pass_type(point_type, num_prefill, num_decode, expected):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_current_point = BenchmarkPoint(point_type=point_type)
    metrics = SimpleNamespace(
        scheduled_requests=SimpleNamespace(
            num_prefill_requests=num_prefill,
            num_decode_requests=num_decode,
        )
    )

    assert VllmBenchScheduler._bench_should_record_fpm(stub, metrics) is expected


def test_benchmark_wall_time_starts_at_post_go_schedule_timestamp():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._last_update_time = 10.0

    assert (
        VllmBenchScheduler._iteration_wall_time(
            stub,
            now=20.0,
            t_sched=19.0,
            is_benchmark_point=True,
        )
        == 1.0
    )
    assert (
        VllmBenchScheduler._iteration_wall_time(
            stub,
            now=20.0,
            t_sched=19.0,
            is_benchmark_point=False,
        )
        == 10.0
    )


def test_benchmark_timing_stops_before_vllm_state_update(monkeypatch):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._schedule_times = deque([10.0])
    stub._last_update_time = 0.0
    stub._bench_active = True
    stub._bench_current_point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    stub._extract_scheduled = MagicMock(return_value=scheduler_module.ScheduledRequestMetrics(num_decode_requests=1))
    stub._compute_queued = MagicMock(return_value=None)
    stub._extract_metrics = MagicMock(return_value="metrics")
    stub._bench_record_metrics = MagicMock()
    stub._cleanup_finished = MagicMock()
    clock = {"now": 20.0}

    def parent_update(_self, _scheduler_output, _model_runner_output):
        clock["now"] = 30.0
        return "parent-result"

    monkeypatch.setattr(
        scheduler_module.AsyncScheduler,
        "update_from_output",
        parent_update,
    )
    monkeypatch.setattr(
        scheduler_module.time,
        "monotonic",
        lambda: clock["now"],
    )
    output = SimpleNamespace(total_num_scheduled_tokens=1)

    result = VllmBenchScheduler.update_from_output(stub, output, object())

    assert result == "parent-result"
    assert stub._extract_metrics.call_args.args[2] == 10.0
    assert stub._last_update_time == 20.0


@pytest.mark.parametrize(
    ("phase", "steady", "expected_basis", "expected_start", "expected_wall"),
    [
        ("prefill", False, "schedule_to_output", 19.0, 1.0),
        ("decode", False, "schedule_to_output", 19.0, 1.0),
        ("decode", True, "inter_output", 18.0, 2.0),
    ],
)
@pytest.mark.parametrize("graph_observation", ["observed", "absent", "incomplete"])
@pytest.mark.parametrize("skip_drafts", [None, False, True])
def test_raw_benchmark_sample_observes_dispatch_and_actual_timing_branch(
    monkeypatch,
    phase,
    steady,
    expected_basis,
    expected_start,
    expected_wall,
    graph_observation,
    skip_drafts,
):
    point = BenchmarkPoint(
        phase,
        benchmark_id=7,
        batch_size=4,
        total_prefill_tokens=80,
        expected_cudagraph_mode="FULL",
        expected_capture_size=128,
    )
    stub = _benchmark_save_stub(point, [])
    stub._bench_active = True
    stub._bench_forward_index = 12
    stub._bench_expected_fpms = 2 if steady else 1
    if steady:
        stub._bench_current_fpms.append({"wall_time": 0.5})
    stub._schedule_times = deque([19.0])
    stub._last_update_time = 18.0
    scheduled = scheduler_module.ScheduledRequestMetrics(
        num_prefill_requests=4 if phase == "prefill" else 0,
        sum_prefill_tokens=80 if phase == "prefill" else 0,
        num_decode_requests=4 if phase == "decode" else 0,
    )
    stub._extract_scheduled = MagicMock(return_value=scheduled)
    stub._compute_queued = MagicMock(return_value=None)
    stub._cleanup_finished = MagicMock()
    model_output = SimpleNamespace()
    if graph_observation == "observed":
        model_output.cudagraph_stats = SimpleNamespace(
            runtime_mode="NONE",
            num_unpadded_tokens=80,
            num_padded_tokens=80,
            num_paddings=0,
        )
    elif graph_observation == "incomplete":
        model_output.cudagraph_stats = SimpleNamespace(runtime_mode="FULL")
    monkeypatch.setattr(
        scheduler_module.AsyncScheduler,
        "update_from_output",
        lambda *_: "parent-result",
    )
    monotonic = MagicMock(return_value=20.0)
    monkeypatch.setattr(scheduler_module.time, "monotonic", monotonic)

    scheduler_output = SimpleNamespace(total_num_scheduled_tokens=80)
    if skip_drafts is not None:
        scheduler_output.skip_drafts = skip_drafts
    result = stub.update_from_output(scheduler_output, model_output)

    assert result == "parent-result"
    raw = stub._bench_current_fpms[-1]
    assert raw["wall_time"] == expected_wall
    sample = raw["benchmark_sample"]
    assert sample["sample_index"] == int(steady)
    assert sample["forward_index"] == 12
    assert sample["scheduler_skip_drafts"] is skip_drafts
    assert sample["timing"] == {
        "basis": expected_basis,
        "start_monotonic": expected_start,
        "end_monotonic": 20.0,
    }
    assert sample["cudagraph"] == {
        "status": "observed" if graph_observation == "observed" else "unavailable",
        "runtime_mode": "NONE" if graph_observation == "observed" else None,
        "num_unpadded_tokens": 80 if graph_observation == "observed" else None,
        "num_padded_tokens": 80 if graph_observation == "observed" else None,
        "num_paddings": 0 if graph_observation == "observed" else None,
    }
    # Actual eager execution does not become the grid's expected FULL graph.
    assert point.expected_cudagraph_mode == "FULL"
    monotonic.assert_called_once_with()


def test_missing_schedule_timestamp_is_explicit_in_raw_sample(monkeypatch):
    stub = _benchmark_save_stub(BenchmarkPoint("prefill", benchmark_id=1), [])
    stub._bench_active = True
    stub._schedule_times = deque()
    stub._last_update_time = 0.0
    stub._extract_scheduled = MagicMock(
        return_value=scheduler_module.ScheduledRequestMetrics(num_prefill_requests=1, sum_prefill_tokens=4)
    )
    stub._compute_queued = MagicMock(return_value=None)
    stub._cleanup_finished = MagicMock()
    monkeypatch.setattr(
        scheduler_module.AsyncScheduler,
        "update_from_output",
        lambda *_: None,
    )
    monkeypatch.setattr(scheduler_module.time, "monotonic", lambda: 20.0)
    stub.update_from_output(SimpleNamespace(total_num_scheduled_tokens=4), object())
    raw = stub._bench_current_fpms[0]
    assert raw["wall_time"] == 0.0
    assert raw["benchmark_sample"]["timing"]["start_monotonic"] is None


# ---------------------------------------------------------------------------
# self.waiting classification (existing behaviour — regression coverage)
# ---------------------------------------------------------------------------


def test_waiting_new_requests_count_as_queued_prefill():
    q = _run_compute_queued(
        waiting=[
            _make_request(RequestStatus.WAITING, num_tokens=100),
            _make_request(RequestStatus.WAITING, num_tokens=200),
        ],
        kv_holding_waiting=[],
    )
    assert q.num_prefill_requests == 2
    assert q.sum_prefill_tokens == 300
    assert q.num_decode_requests == 0
    assert q.sum_decode_kv_tokens == 0


def test_waiting_preempted_requests_count_as_queued_decode():
    q = _run_compute_queued(
        waiting=[
            _make_request(RequestStatus.PREEMPTED, num_tokens=512, num_computed_tokens=480),
            _make_request(RequestStatus.PREEMPTED, num_tokens=256, num_computed_tokens=240),
        ],
        kv_holding_waiting=[],
    )
    assert q.num_prefill_requests == 0
    assert q.sum_prefill_tokens == 0
    assert q.num_decode_requests == 2
    # sum_decode_kv_tokens = sum of num_computed_tokens
    assert q.sum_decode_kv_tokens == 720


# ---------------------------------------------------------------------------
# self.kv_holding_waiting classification
# ---------------------------------------------------------------------------


def test_kv_holding_waiting_for_remote_kvs_counts_as_queued_decode():
    """Disagg decode-engine: request has KV being transferred; should count
    as queued decode, not queued prefill.
    """

    q = _run_compute_queued(
        waiting=[],
        kv_holding_waiting=[
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=1000,
                num_computed_tokens=1000,
            ),
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=500,
                num_computed_tokens=500,
            ),
        ],
    )
    # Must NOT be classified as prefill.
    assert q.num_prefill_requests == 0
    assert q.sum_prefill_tokens == 0
    # Classified as decode with KV = num_computed_tokens.
    assert q.num_decode_requests == 2
    assert q.sum_decode_kv_tokens == 1500


def test_kv_holding_waiting_for_structured_output_counts_as_queued_prefill():
    """Structured-output grammar compile wait has no KV computed yet; prefill."""

    q = _run_compute_queued(
        waiting=[],
        kv_holding_waiting=[
            _make_request(STRUCTURED_OUTPUT_WAITING_STATUS, num_tokens=128),
        ],
    )
    assert q.num_prefill_requests == 1
    assert q.sum_prefill_tokens == 128
    assert q.num_decode_requests == 0
    assert q.sum_decode_kv_tokens == 0


def test_kv_holding_waiting_for_streaming_req_counts_as_queued_prefill():
    q = _run_compute_queued(
        waiting=[],
        kv_holding_waiting=[
            _make_request(RequestStatus.WAITING_FOR_STREAMING_REQ, num_tokens=64),
        ],
    )
    assert q.num_prefill_requests == 1
    assert q.sum_prefill_tokens == 64
    assert q.num_decode_requests == 0


# ---------------------------------------------------------------------------
# Mixed scenarios -- the realistic disagg decode engine picture
# ---------------------------------------------------------------------------


def test_mixed_disagg_decode_engine_snapshot():
    """Realistic decode-engine snapshot: some local preempts in ``self.waiting``
    plus many ``WAITING_FOR_REMOTE_KVS`` in ``self.kv_holding_waiting``.
    """

    q = _run_compute_queued(
        waiting=[
            _make_request(RequestStatus.PREEMPTED, num_tokens=800, num_computed_tokens=780),
        ],
        kv_holding_waiting=[
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=1024,
                num_computed_tokens=1024,
            ),
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=2048,
                num_computed_tokens=2048,
            ),
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=512,
                num_computed_tokens=512,
            ),
        ],
    )
    # 0 queued prefill on the decode engine under healthy disagg.
    assert q.num_prefill_requests == 0
    assert q.sum_prefill_tokens == 0
    # 1 preempted (local decode evicted) + 3 remote-KV-waiting.
    assert q.num_decode_requests == 4
    assert q.sum_decode_kv_tokens == 780 + 1024 + 2048 + 512


def test_mixed_prefill_engine_snapshot():
    """Prefill engine side: all queued work is prefill across both queues."""

    q = _run_compute_queued(
        waiting=[
            _make_request(RequestStatus.WAITING, num_tokens=100),
            _make_request(RequestStatus.WAITING, num_tokens=200),
        ],
        kv_holding_waiting=[
            _make_request(STRUCTURED_OUTPUT_WAITING_STATUS, num_tokens=300),
        ],
    )
    assert q.num_prefill_requests == 3
    assert q.sum_prefill_tokens == 600
    assert q.num_decode_requests == 0


def test_empty_queues():
    q = _run_compute_queued(waiting=[], kv_holding_waiting=[])
    assert q.num_prefill_requests == 0
    assert q.sum_prefill_tokens == 0
    assert q.num_decode_requests == 0
    assert q.sum_decode_kv_tokens == 0
    assert q.var_prefill_length == 0.0
    assert q.var_decode_kv_tokens == 0.0


def test_kv_holding_waiting_counts_each_request_once():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub.waiting = [
        _make_request(STRUCTURED_OUTPUT_WAITING_STATUS, num_tokens=128),
    ]
    stub.kv_holding_waiting = [
        _make_request(RequestStatus.PREEMPTED, num_tokens=512, num_computed_tokens=480),
        _make_request(
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            num_tokens=1024,
            num_computed_tokens=1024,
        ),
    ]

    q = VllmBenchScheduler._compute_queued(stub)

    assert q.num_prefill_requests == 1
    assert q.sum_prefill_tokens == 128
    assert q.num_decode_requests == 2
    assert q.sum_decode_kv_tokens == 1504


# ---------------------------------------------------------------------------
# Variance correctness across both queues
# ---------------------------------------------------------------------------


def test_variance_spans_both_queues():
    """Variance is computed over the union of both queues, not each in
    isolation. Using lengths 100 and 300 → mean 200, var 10000 (population).
    """

    q = _run_compute_queued(
        waiting=[
            _make_request(RequestStatus.WAITING, num_tokens=100),
        ],
        kv_holding_waiting=[
            _make_request(STRUCTURED_OUTPUT_WAITING_STATUS, num_tokens=300),
        ],
    )
    assert q.num_prefill_requests == 2
    assert q.sum_prefill_tokens == 400
    # Population variance of [100, 300] = 10000.
    assert q.var_prefill_length == pytest.approx(10000.0)


def test_dp_rank_prefers_data_parallel_index():
    """External DP + dense model: vLLM resets ``data_parallel_rank`` to 0 in
    every child but keeps ``data_parallel_index`` as the true global rank.
    The resolver must prefer the index so each DP child gets its own port.
    """
    pc = SimpleNamespace(data_parallel_index=1, data_parallel_rank=0)
    assert VllmBenchScheduler._resolve_dp_rank(pc) == 1


def test_scheduler_without_benchmark_config_defers_to_the_parent(monkeypatch):
    """Without a benchmark config every override hands the call to ``AsyncScheduler``."""
    calls = []

    def parent(name, result):
        def method(self, *args, **kwargs):
            calls.append((name, args, kwargs))
            return result

        return method

    monkeypatch.setattr(AsyncScheduler, "__init__", lambda *a, **kw: None)
    monkeypatch.setattr(AsyncScheduler, "has_requests", parent("has_requests", "parent-has"))
    monkeypatch.setattr(AsyncScheduler, "schedule", parent("schedule", "parent-output"))
    monkeypatch.setattr(AsyncScheduler, "update_from_output", parent("update_from_output", "parent-update"))
    monkeypatch.setattr(AsyncScheduler, "shutdown", parent("shutdown", None))
    monkeypatch.setattr(AsyncScheduler, "finish_requests", parent("finish_requests", "parent-finished"))
    monkeypatch.setenv(scheduler_module.ENV_FPM_PORT, "not-a-port")  # never read without a benchmark

    for rank in (0, 1):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_index=rank,
                data_parallel_rank=0,
                data_parallel_size=2,
            ),
            additional_config={},
        )
        scheduler = VllmBenchScheduler(config, None, None, block_size=16)
        assert scheduler._fpm_dp_rank == rank
        assert scheduler._bench_active is False
        assert scheduler._bench_phase is _BenchPhase.IDLE
        assert scheduler._bench_synchronizer is None

    scheduler_output, runner_output = object(), object()
    assert scheduler.has_requests() == "parent-has"
    assert scheduler.schedule() == "parent-output"
    assert scheduler.schedule(True) == "parent-output"
    assert scheduler.update_from_output(scheduler_output, runner_output) == "parent-update"
    # A finish-all of the engine and a finish by name: neither finds a benchmark to end.
    assert scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED) == "parent-finished"
    assert scheduler.finish_requests(["request"], RequestStatus.FINISHED_ABORTED) == "parent-finished"
    scheduler.shutdown()

    assert calls == [
        ("has_requests", (), {}),
        ("schedule", (False,), {}),
        ("schedule", (True,), {}),
        ("update_from_output", (scheduler_output, runner_output), {}),
        ("finish_requests", (None, RequestStatus.FINISHED_ABORTED), {}),
        ("finish_requests", (["request"], RequestStatus.FINISHED_ABORTED), {}),
        ("shutdown", (), {}),
    ]
    # Nothing was stamped or recorded on the way.
    assert not scheduler._schedule_times
    assert scheduler._last_update_time == 0.0


def test_the_observing_schedulers_are_the_benchmark_scheduler_and_record_its_built_state(monkeypatch):
    import fpm_memory_vllmbench_scheduler as observing

    calls = []

    def built(self, vllm_config, kv_cache_config, *args, **kwargs):
        calls.append(("built", kv_cache_config, args, kwargs))
        self._fpm_dp_rank = 1

    monkeypatch.setattr(VllmBenchScheduler, "__init__", built)
    monkeypatch.setattr(observing, "observe_cpu", lambda kind, **facts: calls.append(("cpu", kind, facts)))
    monkeypatch.setattr(observing, "observe", lambda kind, owner, **facts: calls.append(("memory", kind, owner, facts)))
    cache = object()
    start = [("built", cache, ("manager",), {"block_size": 16}), ("cpu", "scheduler", {"dp_rank": 1})]

    execution = observing.FpmExecutionVllmBenchScheduler(None, cache, "manager", block_size=16)
    assert calls == start and isinstance(execution, VllmBenchScheduler)
    calls.clear()
    resource = observing.FpmResourceVllmBenchScheduler(None, cache, "manager", block_size=16)
    assert calls == [*start, ("memory", "scheduler", resource, {"dp_rank": 1, "cache_config": cache})]
    # They change nothing else of the scheduler that is measured.
    for observer in type(execution), type(resource):
        assert [name for name, member in vars(observer).items() if callable(member)] == ["__init__"]


def test_scheduler_overrides_only_the_six_entry_points():
    """Requests enter through the parent's own ``add_request``, and leave through its ``finish_requests``."""
    parent_api = {
        name
        for parent in AsyncScheduler.__mro__[:-1]
        for name, member in vars(parent).items()
        if callable(member) and not name.startswith("_")
    }
    assert {"add_request", "finish_requests", "has_requests", "schedule", "shutdown"} <= parent_api
    overridden = {name for name in vars(VllmBenchScheduler) if name in parent_api}
    # ``make_stats`` is overridden to keep the stats object for the GPU iteration tracker, and
    # ``finish_requests`` to end the benchmark when the engine finishes every request; it finishes none itself.
    assert overridden == {
        "finish_requests",
        "has_requests",
        "make_stats",
        "schedule",
        "shutdown",
        "update_from_output",
    }


def _finish_requests_stub(monkeypatch, *, active=True):
    """A scheduler stub whose parent ``finish_requests`` and whose own abort are recorded in call order."""
    calls = []
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_active = active

    def abort(error):
        calls.append(("abort", type(error), str(error)))
        stub._bench_active = False

    def parent_finish(self, request_ids, finished_status):
        calls.append(("parent", request_ids, finished_status, self._bench_active))
        return ["aborted-by-parent"]

    stub._bench_abort = abort
    monkeypatch.setattr(AsyncScheduler, "finish_requests", parent_finish)
    monkeypatch.setattr(AsyncScheduler, "has_requests", lambda self: "parent-has")
    return stub, calls


def test_a_finish_all_from_the_engine_ends_the_active_benchmark_first(monkeypatch):
    """EngineCore's shutdown finishes every request and then steps for as long as ``has_requests()`` is true."""
    stub, calls = _finish_requests_stub(monkeypatch)
    assert VllmBenchScheduler.has_requests(stub) is True

    result = VllmBenchScheduler.finish_requests(stub, None, RequestStatus.FINISHED_ABORTED)

    # The benchmark aborted before the parent finished anything, and the parent's result is handed back.
    assert calls == [
        ("abort", RuntimeError, "engine_shutdown: the engine finished every request during the benchmark"),
        ("parent", None, RequestStatus.FINISHED_ABORTED, False),
    ]
    assert result == ["aborted-by-parent"]
    # The engine's question whether it has work is the parent's again.
    assert VllmBenchScheduler.has_requests(stub) == "parent-has"


@pytest.mark.parametrize(
    ("active", "request_ids"),
    [(True, ["__bench_3"]), (True, "__bench_3"), (True, []), (False, None)],
    ids=["own_list", "own_name", "empty_list", "finish_all_without_a_benchmark"],
)
def test_a_finish_by_name_and_a_finish_all_without_a_benchmark_only_reach_the_parent(monkeypatch, active, request_ids):
    """The benchmark retires its own requests by name, through this very method: that must never abort it."""
    stub, calls = _finish_requests_stub(monkeypatch, active=active)

    result = VllmBenchScheduler.finish_requests(stub, request_ids, RequestStatus.FINISHED_ABORTED)

    assert calls == [("parent", request_ids, RequestStatus.FINISHED_ABORTED, active)]
    assert result == ["aborted-by-parent"]
    assert stub._bench_active is active


def test_an_abort_that_fails_at_engine_shutdown_still_lets_the_engine_leave_its_loop(monkeypatch, caplog):
    stub, calls = _finish_requests_stub(monkeypatch)

    def failing_abort(error):
        raise RuntimeError("self-benchmark aborted and synthetic prefix-cache cleanup failed")

    stub._bench_abort = failing_abort

    with caplog.at_level(logging.ERROR):
        result = VllmBenchScheduler.finish_requests(stub, None, RequestStatus.FINISHED_ABORTED)

    assert "Benchmark abort at engine shutdown failed" in caplog.text
    assert calls == [("parent", None, RequestStatus.FINISHED_ABORTED, False)]
    assert result == ["aborted-by-parent"]
    assert VllmBenchScheduler.has_requests(stub) == "parent-has"


def test_the_benchmarks_own_cleanup_does_not_end_it(monkeypatch):
    """``_bench_cleanup_requests`` goes through ``finish_requests`` with the ids of the point's requests."""
    stub, calls = _finish_requests_stub(monkeypatch)
    stub._bench_active_req_ids = {"__bench_3"}
    stub.requests = {"__bench_3": object()}
    stub._schedule_times = deque([1.0])

    VllmBenchScheduler._bench_cleanup_requests(stub)

    assert calls == [("parent", ["__bench_3"], RequestStatus.FINISHED_ABORTED, True)]
    assert stub._bench_active is True


def _parent_step_stub(monkeypatch, tokens):
    """A scheduler stub in the prefill sweep whose state machine hands the step to the parent's ``schedule()``."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_active = True
    stub._bench_phase = _BenchPhase.PREFILL_SWEEP
    stub._bench_current_point = BenchmarkPoint(point_type="prefill", benchmark_id=3)
    stub._bench_step = MagicMock(return_value=None)
    stub._bench_synchronize_output = MagicMock()
    stub._bench_abort = MagicMock()
    stub._schedule_times = deque()
    output = SimpleNamespace(total_num_scheduled_tokens=tokens)
    monkeypatch.setattr(AsyncScheduler, "schedule", lambda self, throttle_prefills=False: output)
    monkeypatch.setattr(scheduler_module.time, "monotonic", lambda: 5.0)
    return stub, output


def test_parent_built_benchmark_step_is_released_then_stamped(monkeypatch):
    stub, output = _parent_step_stub(monkeypatch, tokens=4)

    assert VllmBenchScheduler.schedule(stub) is output

    stub._bench_synchronize_output.assert_called_once_with(output)
    assert list(stub._schedule_times) == [5.0]
    stub._bench_abort.assert_not_called()


def test_empty_parent_built_step_is_neither_released_nor_stamped(monkeypatch):
    stub, output = _parent_step_stub(monkeypatch, tokens=0)

    assert VllmBenchScheduler.schedule(stub) is output

    stub._bench_synchronize_output.assert_not_called()
    assert not stub._schedule_times


def test_parent_built_step_after_the_benchmark_is_left_alone(monkeypatch):
    stub, output = _parent_step_stub(monkeypatch, tokens=4)
    # The DONE step deactivates the benchmark inside schedule(); the same call then runs the parent.
    stub._bench_step.side_effect = lambda: setattr(stub, "_bench_active", False)

    assert VllmBenchScheduler.schedule(stub) is output

    stub._bench_synchronize_output.assert_not_called()
    assert not stub._schedule_times


def test_failed_release_of_a_parent_built_step_aborts_the_benchmark(monkeypatch):
    stub, _ = _parent_step_stub(monkeypatch, tokens=4)
    error = RuntimeError("ranks disagree")
    stub._bench_synchronize_output.side_effect = error

    with pytest.raises(RuntimeError, match="ranks disagree"):
        VllmBenchScheduler.schedule(stub)

    stub._bench_abort.assert_called_once_with(error)
    assert not stub._schedule_times


def test_shutdown_cleans_up_an_interrupted_benchmark(monkeypatch):
    parent_shutdown = MagicMock()
    monkeypatch.setattr(AsyncScheduler, "shutdown", parent_shutdown)
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_active = True
    stub._bench_active_req_ids = {"__bench_0"}
    stub._bench_cleanup_requests = MagicMock()
    synchronizer = MagicMock()
    stub._bench_synchronizer = synchronizer

    VllmBenchScheduler.shutdown(stub)

    stub._bench_cleanup_requests.assert_called_once_with()
    synchronizer.close.assert_called_once_with()
    assert stub._bench_synchronizer is None
    parent_shutdown.assert_called_once_with()


def test_bench_deactivate_resets_the_state_and_stops_the_gc_policy(monkeypatch):
    import vllmbench_worker

    stopped = []
    monkeypatch.setattr(vllmbench_worker, "stop_gc_policy", lambda: stopped.append(True))
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    synchronizer = MagicMock()
    stub._bench_synchronizer = synchronizer
    stub._bench_active = True
    stub._bench_phase = _BenchPhase.DONE
    stub._bench_sync_pending = True
    stub._bench_extra_steps_left = 2
    stub._bench_expected_fpms = 3
    stub._schedule_times = deque([1.0])
    stub._last_update_time = 3.0
    stub._kvwarm_release_heavy_state = MagicMock()

    stub._bench_deactivate()

    synchronizer.close.assert_called_once_with()
    assert stub._bench_synchronizer is None
    assert stub._bench_active is False
    assert stub._bench_phase is _BenchPhase.IDLE
    assert stub._bench_sync_pending is False
    assert (stub._bench_extra_steps_left, stub._bench_expected_fpms) == (0, 1)
    assert not stub._schedule_times
    assert stub._last_update_time == 0.0
    stub._kvwarm_release_heavy_state.assert_called_once_with()
    assert stopped == [True]


def test_benchmark_synchronizer_aligns_point_and_shares_run_id():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=7,
        total_kv_read_tokens=128,
        batch_size=2,
    )
    follower_result = {}
    rank0_fpms = [{"counter_id": 7, "dp_rank": 0, "wall_time": 0.01}]
    rank1_fpms = [{"counter_id": 7, "dp_rank": 1, "wall_time": 0.02}]

    def synchronize_follower():
        follower_result["run_id"] = rank1.synchronize(point)
        follower_result["group"] = rank1.collect_result(point, rank1_fpms)

    follower = threading.Thread(target=synchronize_follower)
    follower.start()
    try:
        coordinator_run_id = rank0.synchronize(point)
        coordinator_group = rank0.collect_result(point, rank0_fpms)
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert follower_result["run_id"] == coordinator_run_id
        assert rank1.run_id == coordinator_run_id
        expected_rank_results = [
            {"dp_rank": 0, "fpms": rank0_fpms},
            {"dp_rank": 1, "fpms": rank1_fpms},
        ]
        assert coordinator_group.rank_results == expected_rank_results
        assert follower_result["group"].rank_results == expected_rank_results
        assert coordinator_group.stop_requested is False
        assert follower_result["group"].stop_requested is False
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_negotiates_minimum_capacity_and_grid():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank0_capacity = _benchmark_capacity(
        max_model_len=383_168,
        usable_blocks_without_watermark=23_944,
        usable_blocks_with_watermark=23_940,
    )
    rank1_capacity = _benchmark_capacity(
        max_model_len=351_104,
        max_num_scheduled_tokens=8_192,
        usable_blocks_without_watermark=21_940,
        usable_blocks_with_watermark=21_936,
    )
    follower_result = {}

    def run_follower():
        follower_result["capacity"] = rank1.negotiate_capacity(rank1_capacity)
        rank1.synchronize_grid(
            grid_digest="b" * 64,
            expected_points=1_368,
            missing_phases=[],
        )
        follower_result["grid_synchronized"] = True

    follower = threading.Thread(target=run_follower)
    follower.start()
    try:
        common = rank0.negotiate_capacity(rank0_capacity)
        rank0.synchronize_grid(
            grid_digest="b" * 64,
            expected_points=1_368,
            missing_phases=[],
        )
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert common == follower_result["capacity"]
        assert common.max_model_len == 351_104
        assert common.max_num_scheduled_tokens == 8_192
        assert common.usable_blocks_without_watermark == 21_940
        assert common.usable_blocks_with_watermark == 21_936
        assert follower_result["grid_synchronized"] is True
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_rejects_capacity_invariant_mismatch():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    follower_error = {}

    def run_follower():
        try:
            rank1.negotiate_capacity(_benchmark_capacity(grid_invariants_digest="b" * 64))
        except RuntimeError as error:
            follower_error["error"] = error

    follower = threading.Thread(target=run_follower)
    follower.start()
    try:
        with pytest.raises(RuntimeError, match="grid invariants differ"):
            rank0.negotiate_capacity(_benchmark_capacity())
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert "grid invariants differ" in str(follower_error["error"])
    finally:
        rank1.close()
        rank0.close()


def test_capacity_envelope_carries_whether_a_rank_times_on_the_gpu():
    envelope_type = scheduler_module._BenchmarkCapacityEnvelope
    # A report without the field, as a rank sends that does not say: it reads as unknown, refuses nothing and
    # takes GPU timing from no rank that has it.
    legacy = dataclasses.asdict(_benchmark_capacity())
    del legacy["gpu_timing_enabled"]
    del legacy["gpu_timing_off_rank"]
    unknown = envelope_type.from_dict(legacy)
    assert (unknown.gpu_timing_enabled, unknown.gpu_timing_off_rank) == (None, None)
    common = envelope_type.common([unknown, unknown])
    assert (common.gpu_timing_enabled, common.gpu_timing_off_rank) == (None, None)
    assert envelope_type.common([unknown, unknown], require_gpu_timing=True).gpu_timing_enabled is None
    assert envelope_type.from_dict({**legacy, "gpu_timing_enabled": None}).gpu_timing_enabled is None

    # The field, and its precedence over a rank that does not say.
    on = envelope_type.from_dict({**legacy, "gpu_timing_enabled": True})
    off = envelope_type.from_dict({**legacy, "gpu_timing_enabled": False})
    assert (on.gpu_timing_enabled, off.gpu_timing_enabled) == (True, False)
    assert (on.gpu_timing_off_rank, off.gpu_timing_off_rank) == (None, None)
    for ranks, enabled, off_rank in [
        ([on, on], True, None),
        ([unknown, on], True, None),
        ([on, unknown], True, None),
        ([off, off], False, 0),
        ([off, unknown], False, 0),
        ([unknown, off], False, 1),
    ]:
        for required in (False, True):
            common = envelope_type.common(ranks, require_gpu_timing=required)
            assert (common.gpu_timing_enabled, common.gpu_timing_off_rank) == (enabled, off_rank)
    # The common envelope goes back to every rank as a report of its own.
    assert envelope_type.from_dict(dataclasses.asdict(envelope_type.common([on, on]))).gpu_timing_enabled is True

    for value in ("yes", 1, 0):
        with pytest.raises(RuntimeError, match=f"capacity has invalid gpu_timing_enabled={value!r}"):
            envelope_type.from_dict({**legacy, "gpu_timing_enabled": value})


@pytest.mark.parametrize(
    ("ranks", "off_rank"),
    [((True, False), 1), ((False, True), 0), ((True, None, False), 2), ((True, False, False), 1)],
    ids=str,
)
def test_capacity_envelope_puts_ranks_that_differ_in_gpu_timing_on_the_host_clock(ranks, off_rank):
    """One rank without GPU timing takes it from the group, whichever rank it is: the common envelope says so
    and names the lowest such rank, by its place among the reports."""
    envelope_type = scheduler_module._BenchmarkCapacityEnvelope
    capacities = [dataclasses.replace(_benchmark_capacity(), gpu_timing_enabled=enabled) for enabled in ranks]

    common = envelope_type.common(capacities)

    assert (common.gpu_timing_enabled, common.gpu_timing_off_rank) == (False, off_rank)
    # Every rank reads the same from the common envelope it is sent.
    sent = dataclasses.asdict(common)
    assert envelope_type.from_dict(sent) == common
    # A common envelope that names no rank is still read; one that names something else is not.
    assert envelope_type.from_dict({**sent, "gpu_timing_off_rank": None}).gpu_timing_off_rank is None
    del sent["gpu_timing_off_rank"]
    assert envelope_type.from_dict(sent).gpu_timing_off_rank is None
    for value in ("1", True, -1, 1.0):
        with pytest.raises(RuntimeError, match="capacity has invalid gpu_timing_off_rank="):
            envelope_type.from_dict({**sent, "gpu_timing_off_rank": value})


@pytest.mark.parametrize("ranks", [(True, False), (False, True), (True, None, False)], ids=str)
def test_capacity_envelope_refuses_ranks_that_differ_in_gpu_timing_when_it_is_required(ranks):
    """A group that requires GPU timing cannot go to the host clock: refused by name, also when the digests
    are equal. On an engine this is a guard: a rank that requires GPU timing and has none fails when its
    scheduler is built and reports no capacity."""
    capacities = [dataclasses.replace(_benchmark_capacity(), gpu_timing_enabled=enabled) for enabled in ranks]
    assert len({capacity.grid_invariants_digest for capacity in capacities}) == 1

    with pytest.raises(RuntimeError) as refusal:
        scheduler_module._BenchmarkCapacityEnvelope.common(capacities, require_gpu_timing=True)

    assert str(refusal.value).startswith(
        "attention-DP benchmark ranks disagree on the timing source: GPU iteration timing is enabled on 1 of "
        f"{len(ranks)} ranks and unavailable on 1; every rank of a group must run on the same clock"
    )


def _negotiate_gpu_timing(ranks, *, require_gpu_timing=False, first=None):
    """Negotiate the capacity of a group whose ranks report ``ranks``; (results, errors) by rank.

    ``first`` is a follower whose report reaches rank 0 before the reports of the other followers.
    """
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    synchronizers = [
        scheduler_module._BenchmarkSynchronizer(
            dp_rank=dp_rank, dp_size=len(ranks), master_ip="unused", port=0, timeout=1, endpoint=endpoint
        )
        for dp_rank in range(len(ranks))
    ]
    results, errors = {}, {}

    def run(dp_rank):
        if dp_rank and first is not None and dp_rank != first:
            time.sleep(0.2)
        capacity = dataclasses.replace(_benchmark_capacity(), gpu_timing_enabled=ranks[dp_rank])
        try:
            results[dp_rank] = synchronizers[dp_rank].negotiate_capacity(
                capacity, require_gpu_timing=require_gpu_timing
            )
        except RuntimeError as error:
            errors[dp_rank] = error

    followers = [threading.Thread(target=run, args=(dp_rank,)) for dp_rank in range(1, len(ranks))]
    for follower in followers:
        follower.start()
    try:
        run(0)
        for follower in followers:
            follower.join(timeout=3)
        assert not any(follower.is_alive() for follower in followers)
    finally:
        for synchronizer in reversed(synchronizers):
            synchronizer.close()
    return results, errors


@pytest.mark.parametrize(
    ("ranks", "first", "off_rank"),
    [((True, False), None, 1), ((False, True), None, 0), ((True, False, True), 2, 1), ((True, True, False), 2, 2)],
    ids=str,
)
def test_benchmark_synchronizer_tells_every_rank_which_rank_has_no_gpu_timing(ranks, first, off_rank):
    """No rank is refused. Every rank gets one common envelope, and it names the rank by its number, whatever
    the order in which the reports reached rank 0."""
    results, errors = _negotiate_gpu_timing(ranks, first=first)

    assert errors == {}
    assert sorted(results) == list(range(len(ranks)))
    assert len({dataclasses.astuple(common) for common in results.values()}) == 1
    assert (results[0].gpu_timing_enabled, results[0].gpu_timing_off_rank) == (False, off_rank)


@pytest.mark.parametrize("ranks", [(True, False), (True, False, True)], ids=str)
def test_benchmark_synchronizer_refuses_ranks_that_differ_in_gpu_timing_when_it_is_required(ranks):
    """What rank 0 requires counts: it makes the common envelope."""
    started = time.monotonic()

    results, errors = _negotiate_gpu_timing(ranks, require_gpu_timing=True)

    # Every rank has the refusal at once, in the capacity phase, and no rank waits for a timeout.
    assert results == {}
    assert sorted(errors) == list(range(len(ranks)))
    assert all("ranks disagree on the timing source" in str(error) for error in errors.values())
    assert time.monotonic() - started < 1


def _synchronizer_pair(timeout: float):
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    ranks = []
    for dp_rank in (0, 1):
        ranks.append(
            scheduler_module._BenchmarkSynchronizer(
                dp_rank=dp_rank,
                dp_size=2,
                master_ip="unused",
                port=0,
                timeout=timeout,
                endpoint=endpoint,
            )
        )
    return ranks


@pytest.mark.parametrize("late_rank", [0, 1])
def test_benchmark_synchronizer_capacity_phase_outlasts_the_protocol_timeout(monkeypatch, late_rank):
    """A rank reports capacity only once its host-local warm-up probe is done,
    so the ranks' reports can be far apart; the capacity phase absorbs that
    skew, whichever rank is the late one, while the protocol timeout the
    later phases run on stays short."""
    Synchronizer = scheduler_module._BenchmarkSynchronizer  # noqa: N806
    monkeypatch.setattr(Synchronizer, "CAPACITY_TIMEOUT_SECONDS", 5)
    rank0, rank1 = _synchronizer_pair(timeout=0.2)
    assert rank0.timeout_seconds == 0.2
    assert rank0.capacity_timeout_seconds == 5.0
    delay = 0.6  # past the protocol timeout, inside the capacity budget
    result = {}

    def run(dp_rank, synchronizer):
        if dp_rank == late_rank:
            time.sleep(delay)
        result[dp_rank] = synchronizer.negotiate_capacity(_benchmark_capacity())

    follower = threading.Thread(target=run, args=(1, rank1))
    follower.start()
    try:
        run(0, rank0)
        follower.join(timeout=5)
        assert not follower.is_alive()
        assert result[0] == result[1] == _benchmark_capacity()
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_capacity_phase_is_still_bounded(monkeypatch):
    """The capacity budget never drops below the protocol timeout, and a rank
    whose peer never reports still fails at the budget instead of hanging."""
    Synchronizer = scheduler_module._BenchmarkSynchronizer  # noqa: N806
    monkeypatch.setattr(Synchronizer, "CAPACITY_TIMEOUT_SECONDS", 0)
    rank0, rank1 = _synchronizer_pair(timeout=0.2)
    try:
        assert rank0.capacity_timeout_seconds == 0.2
        with pytest.raises(TimeoutError, match="attention-DP ranks"):
            rank0.negotiate_capacity(_benchmark_capacity())
        with pytest.raises(TimeoutError, match="capacity_result"):
            rank1.negotiate_capacity(_benchmark_capacity())
    finally:
        rank1.close()
        rank0.close()


def _digest_stub(max_num_running_reqs: int):
    """Populate only the attributes ``_bench_grid_invariants_digest`` reads,
    mirroring the activation-time filtering of the decode capture sizes."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_config = BenchmarkConfig()
    stub._bench_vocab_size = 0
    stub.block_size = 16
    stub._bench_hash_block_size = 16
    stub.cache_config = SimpleNamespace(block_size=16, enable_prefix_caching=True)
    stub.max_num_running_reqs = max_num_running_reqs
    stub._bench_prefill_cudagraph_mode = "PIECEWISE"
    stub._bench_decode_cudagraph_mode = "FULL"
    stub._bench_cudagraph_capture_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    stub._bench_prefill_capture_sizes = list(stub._bench_cudagraph_capture_sizes)
    stub._bench_decode_capture_sizes = [
        size for size in stub._bench_cudagraph_capture_sizes if size <= max_num_running_reqs
    ]
    return stub


def test_capacity_digest_ignores_request_limit_filtered_capture_sizes():
    """Ranks that differ only in ``max_num_running_reqs`` filter different
    decode capture lists at activation. The invariants digest must hash the
    unfiltered configuration so ``common()`` negotiates the minimum instead
    of rejecting the ranks as structurally different."""
    small = _digest_stub(max_num_running_reqs=128)
    large = _digest_stub(max_num_running_reqs=256)
    assert small._bench_decode_capture_sizes != large._bench_decode_capture_sizes

    small_digest = VllmBenchScheduler._bench_grid_invariants_digest(small)
    large_digest = VllmBenchScheduler._bench_grid_invariants_digest(large)
    assert small_digest == large_digest

    common = scheduler_module._BenchmarkCapacityEnvelope.common(
        [
            _benchmark_capacity(max_num_running_reqs=128, grid_invariants_digest=small_digest),
            _benchmark_capacity(max_num_running_reqs=256, grid_invariants_digest=large_digest),
        ]
    )
    assert common.max_num_running_reqs == 128


def test_capacity_digest_tracks_admission_cap():
    stub = _digest_stub(max_num_running_reqs=128)
    manager = SimpleNamespace(block_size=16)
    stub.kv_cache_manager = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[manager]))
    manager.max_admission_blocks_per_request = 32
    initial_digest = stub._bench_grid_invariants_digest()

    manager.max_admission_blocks_per_request = 64

    assert stub._bench_grid_invariants_digest() != initial_digest


def test_benchmark_synchronizer_rejects_grid_mismatch_before_warmup():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    follower_error = {}

    def run_follower():
        try:
            rank1.synchronize_grid(
                grid_digest="b" * 64,
                expected_points=1_368,
                missing_phases=[],
            )
        except RuntimeError as error:
            follower_error["error"] = error

    follower = threading.Thread(target=run_follower)
    follower.start()
    try:
        with pytest.raises(RuntimeError, match="grid mismatch"):
            rank0.synchronize_grid(
                grid_digest="a" * 64,
                expected_points=1_368,
                missing_phases=[],
            )
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert "grid mismatch" in str(follower_error["error"])
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_shares_timeout_stop_decision():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    follower_result = {}

    def run_follower():
        rank1.synchronize(point)
        follower_result["group"] = rank1.collect_result(
            point,
            [{"counter_id": 1, "dp_rank": 1}],
            stop_deadline_monotonic=(scheduler_module.time.monotonic() - 1),
        )

    follower = threading.Thread(target=run_follower)
    follower.start()
    try:
        rank0.synchronize(point)
        coordinator_group = rank0.collect_result(
            point,
            [{"counter_id": 1, "dp_rank": 0}],
        )
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert coordinator_group.stop_requested is True
        assert follower_result["group"].stop_requested is True
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_coordinates_boundary_and_cleanup():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    follower_result = {}

    def run_follower():
        follower_result["stop"] = rank1.synchronize_boundary(
            2,
            False,
            stop_deadline_monotonic=(scheduler_module.time.monotonic() - 1),
        )
        rank1.synchronize_cleanup()
        follower_result["cleaned"] = True

    follower = threading.Thread(target=run_follower)
    follower.start()
    try:
        assert rank0.synchronize_boundary(2, False) is True
        rank0.synchronize_cleanup()
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert follower_result == {"stop": True, "cleaned": True}
        assert rank0._cleanup_complete is True
        assert rank1._cleanup_complete is True
    finally:
        rank1.close()
        rank0.close()


def _stage_pair(timeout=1):
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=timeout,
        endpoint=endpoint,
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=timeout,
        endpoint=endpoint,
    )
    return rank0, rank1


def _round(synchronizer, seq, batch, phase, ok):
    """Run one blocking round on a thread so both ranks can be driven from the test."""
    result = {}

    def run():
        try:
            result["view"] = synchronizer.stage_round(seq, batch, phase, ok)
        except Exception as error:
            result["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    return thread, result


def _join(thread, result, timeout=2.0):
    thread.join(timeout=timeout)
    assert not thread.is_alive(), "stage round did not complete"
    if "error" in result:
        raise result["error"]
    return result["view"]


def test_benchmark_synchronizer_stage_round_reports_building_until_every_rank_is_done():
    rank0, rank1 = _stage_pair()
    view_cls = types_module._BenchmarkStageRound
    try:
        t0, r0 = _round(rank0, 1, 8, "done", True)
        t1, r1 = _round(rank1, 1, 8, "building", None)
        assert _join(t0, r0) == view_cls(all_done=False, ok=None)
        assert _join(t1, r1) == view_cls(all_done=False, ok=None)
        t0, r0 = _round(rank0, 2, 8, "done", True)
        t1, r1 = _round(rank1, 2, 8, "done", True)
        assert _join(t0, r0) == view_cls(all_done=True, ok=True)
        assert _join(t1, r1) == view_cls(all_done=True, ok=True)
    finally:
        rank1.close()
        rank0.close()


@pytest.mark.parametrize("failing_rank", [0, 1])
def test_benchmark_synchronizer_stage_round_fails_the_group_with_one_rank(failing_rank):
    rank0, rank1 = _stage_pair()
    try:
        t0, r0 = _round(rank0, 1, 16, "done", failing_rank != 0)
        t1, r1 = _round(rank1, 1, 16, "done", failing_rank != 1)
        expected = types_module._BenchmarkStageRound(all_done=True, ok=False)
        assert _join(t0, r0) == expected
        assert _join(t1, r1) == expected
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_stage_round_blocks_the_follower_until_rank0_answers():
    """The follower's round returns only when the group view has arrived: a
    late broadcast delays the follower's step instead of letting it idle
    into the next collective while rank 0 has already moved on."""
    rank0, rank1 = _stage_pair()
    try:
        t1, r1 = _round(rank1, 1, 8, "done", True)
        time.sleep(0.2)
        assert t1.is_alive()  # rank 0 has not run its round yet: still blocked
        t0, r0 = _round(rank0, 1, 8, "done", True)
        view = _join(t1, r1)
        assert view.all_done is True and view.ok is True
        assert _join(t0, r0) == view
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_stage_round_times_out_without_a_peer():
    rank0, rank1 = _stage_pair(timeout=0.05)
    try:
        # The follower alone: rank 0 never runs its round.
        with pytest.raises(TimeoutError):
            rank1.stage_round(1, 8, "done", True)
    finally:
        rank1.close()
        rank0.close()
    rank0, rank1 = _stage_pair(timeout=0.05)
    try:
        # Rank 0 alone: the follower never reports.
        with pytest.raises(TimeoutError):
            rank0.stage_round(1, 8, "done", True)
    finally:
        rank1.close()
        rank0.close()


@pytest.mark.parametrize("field, value", [("seq", 2), ("batch", 4)])
def test_benchmark_synchronizer_stage_round_rejects_a_rank_out_of_lockstep(field, value):
    """A follower at another round or another rung is not waited for: the
    ranks have lost lockstep and the group aborts instead of hanging."""
    rank0, rank1 = _stage_pair()
    try:
        follower = {"seq": 1, "batch": 8}
        follower[field] = value
        t1, r1 = _round(rank1, follower["seq"], follower["batch"], "done", True)
        with pytest.raises(RuntimeError, match="not in lockstep"):
            rank0.stage_round(1, 8, "done", True)
        with pytest.raises(RuntimeError):
            _join(t1, r1)
    finally:
        rank1.close()
        rank0.close()


@pytest.mark.parametrize(
    "bad",
    [
        {"all_done": True, "ok": None},
        {"all_done": False, "ok": True},
        {"all_done": "yes", "ok": None},
        {"seq": 2, "all_done": True, "ok": True},
    ],
)
def test_benchmark_synchronizer_stage_round_follower_rejects_an_invalid_result(bad):
    """A malformed ``stage_round_result`` from rank 0 is a protocol error for
    the follower, never a hang: drive the follower directly so a raw reply
    can be substituted for rank 0's real one."""
    rank0, rank1 = _stage_pair()
    try:
        t1, r1 = _round(rank1, 1, 8, "done", True)
        ident, _ = rank0._read_router(0)
        rank0._send_to_all(
            {1: ident},
            {"type": "stage_round_result", "benchmark_id": 0, "seq": 1, **bad},
        )
        with pytest.raises(RuntimeError, match="invalid attention-DP warm-up stage round result"):
            _join(t1, r1)
    finally:
        rank1.close()
        rank0.close()


@pytest.mark.parametrize(
    "bad",
    [
        {"phase": "done", "ok": None},
        {"phase": "building", "ok": True},
        {"dp_rank": 5},
    ],
)
def test_benchmark_synchronizer_stage_round_rank0_rejects_a_malformed_status(bad):
    """A malformed raw ``stage_round`` status is rejected by rank 0 like any
    other protocol violation, and the follower is notified instead of being
    left to time out."""
    rank0, rank1 = _stage_pair()
    try:
        rank1._socket.send_json(
            {
                "type": "stage_round",
                "benchmark_id": 0,
                "dp_rank": 1,
                "seq": 1,
                "batch": 8,
                "phase": "done",
                "ok": True,
                **bad,
            }
        )
        with pytest.raises(RuntimeError, match="invalid attention-DP warm-up stage status"):
            rank0.stage_round(1, 8, "done", True)
        assert rank1._socket.poll(500)
        reply = rank1._socket.recv_json()
        assert reply["type"] == "error"
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_stage_round_rejects_an_invalid_phase():
    rank0, rank1 = _stage_pair()
    try:
        with pytest.raises(ValueError, match="invalid attention-DP warm-up stage phase"):
            rank0.stage_round(1, 8, "parked", None)
        with pytest.raises(ValueError, match="with outcome"):
            rank0.stage_round(1, 8, "done", None)
        with pytest.raises(ValueError, match="with outcome"):
            rank0.stage_round(1, 8, "building", True)
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_close_flushes_after_cleanup():
    synchronizer = scheduler_module._BenchmarkSynchronizer.__new__(scheduler_module._BenchmarkSynchronizer)
    synchronizer._socket = MagicMock()
    synchronizer._timeout_ms = 1_000
    synchronizer._cleanup_complete = False
    synchronizer._flush_on_close = False

    synchronizer.close()
    synchronizer._socket.close.assert_called_once_with(linger=0)

    synchronizer._socket.close.reset_mock()
    synchronizer._cleanup_complete = True
    synchronizer.close()
    synchronizer._socket.close.assert_called_once_with(linger=2_000)


def test_benchmark_synchronizer_commits_before_fast_rank_advances():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    synchronizers = [
        scheduler_module._BenchmarkSynchronizer(
            dp_rank=rank,
            dp_size=3,
            master_ip="unused",
            port=0,
            timeout=1,
            endpoint=endpoint,
        )
        for rank in range(3)
    ]
    rank0, rank1, rank2 = synchronizers
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    original_rank2_recv = rank2._recv_follower

    def delay_rank2_group_ack(deadline, benchmark_id, expected_type):
        reply = original_rank2_recv(deadline, benchmark_id, expected_type)
        if expected_type == "group":
            scheduler_module.time.sleep(0.05)
        return reply

    rank2._recv_follower = delay_rank2_group_ack
    follower_errors = []

    def run_follower(synchronizer, rank):
        try:
            synchronizer.synchronize(point)
            synchronizer.collect_result(
                point,
                [{"counter_id": 1, "dp_rank": rank}],
            )
            assert synchronizer.synchronize_boundary(2, False) is False
            synchronizer.synchronize_cleanup()
        except Exception as error:  # pragma: no cover - asserted below
            follower_errors.append(error)

    followers = [
        threading.Thread(target=run_follower, args=(rank1, 1)),
        threading.Thread(target=run_follower, args=(rank2, 2)),
    ]
    for follower in followers:
        follower.start()
    try:
        rank0.synchronize(point)
        rank0.collect_result(point, [{"counter_id": 1, "dp_rank": 0}])
        assert rank0.synchronize_boundary(2, False) is False
        rank0.synchronize_cleanup()
        for follower in followers:
            follower.join(timeout=2)
            assert not follower.is_alive()
        assert follower_errors == []
    finally:
        for synchronizer in reversed(synchronizers):
            synchronizer.close()


def test_benchmark_synchronizer_rejects_different_points():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    coordinator_point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    follower_point = BenchmarkPoint(point_type="decode", benchmark_id=1, total_kv_read_tokens=16)
    follower_error = {}

    def synchronize_follower():
        try:
            rank1.synchronize(follower_point)
        except RuntimeError as error:
            follower_error["error"] = error

    follower = threading.Thread(target=synchronize_follower)
    follower.start()
    try:
        with pytest.raises(RuntimeError, match="point mismatch"):
            rank0.synchronize(coordinator_point)
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert "point mismatch" in str(follower_error["error"])
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_propagates_rank_abort():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)

    def abort_follower():
        rank1.synchronize(point)
        rank1.abort("decode[0]: output update failed")

    follower = threading.Thread(target=abort_follower)
    follower.start()
    try:
        rank0.synchronize(point)
        with pytest.raises(RuntimeError, match=r"rank 1 aborted.*decode\[0\]"):
            rank0.collect_result(point, [{"counter_id": 1, "dp_rank": 0}])
        follower.join(timeout=2)
        assert not follower.is_alive()
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_does_not_release_stale_ready_rank():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=0.05,
        endpoint=endpoint,
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=0.05,
        endpoint=endpoint,
    )
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    try:
        with pytest.raises(TimeoutError, match="prepare"):
            rank1.synchronize(point)
        rank1.close()

        with pytest.raises((TimeoutError, scheduler_module.zmq.ZMQError)):
            rank0.synchronize(point)
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_gives_armed_rank_time_to_receive_go():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=0.05,
        endpoint=endpoint,
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=0.05,
        endpoint=endpoint,
    )
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    original_coordinate_phase = rank0._coordinate_phase

    def delayed_coordinate_phase(*args, **kwargs):
        original_coordinate_phase(*args, **kwargs)
        if kwargs["expected_type"] == "armed":
            scheduler_module.time.sleep(0.075)

    rank0._coordinate_phase = delayed_coordinate_phase
    follower_result = {}

    def synchronize_follower():
        follower_result["run_id"] = rank1.synchronize(point)

    follower = threading.Thread(target=synchronize_follower)
    follower.start()
    try:
        coordinator_run_id = rank0.synchronize(point)
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert follower_result["run_id"] == coordinator_run_id
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_fpm_uses_benchmark_id():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_active = True
    stub._bench_current_point = BenchmarkPoint(point_type="decode", benchmark_id=7)
    stub._bench_current_fpms = []
    metrics = scheduler_module.ForwardPassMetrics(
        dp_rank=1,
        scheduled_requests=scheduler_module.ScheduledRequestMetrics(
            num_decode_requests=2,
            sum_decode_kv_tokens=128,
        ),
    )

    VllmBenchScheduler._bench_record_metrics(stub, metrics)

    assert stub._bench_current_fpms[0]["counter_id"] == 7
    assert stub._bench_current_fpms[0]["dp_rank"] == 1
    assert stub._bench_current_fpms[0]["worker_id"] == ""


def test_benchmark_fpm_of_another_pass_type_is_not_recorded():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_active = True
    stub._bench_current_point = BenchmarkPoint(point_type="prefill", benchmark_id=7)
    stub._bench_current_fpms = []
    metrics = scheduler_module.ForwardPassMetrics(
        scheduled_requests=scheduler_module.ScheduledRequestMetrics(num_decode_requests=2),
    )

    VllmBenchScheduler._bench_record_metrics(stub, metrics)

    assert stub._bench_current_fpms == []


def test_benchmark_output_summary_must_match_point_before_go():
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=3,
        total_kv_read_tokens=128,
        batch_size=2,
    )
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    # The synchronized output is the admission step, which runs one token
    # short per request (the steady step reads the full 128 afterwards).
    stub._bench_admission_kv_tokens = 126
    matching = {
        "total_num_scheduled_tokens": 2,
        "num_prefill_requests": 0,
        "sum_prefill_tokens": 0,
        "sum_prefill_kv_tokens": 0,
        "num_decode_requests": 2,
        "sum_decode_kv_tokens": 126,
    }

    assert VllmBenchScheduler._bench_output_validation_error(stub, point, matching) is None

    mismatched = dict(matching, num_decode_requests=1)
    error = VllmBenchScheduler._bench_output_validation_error(stub, point, mismatched)
    assert "benchmark_id=3 SchedulerOutput does not match" in error

    full_context = dict(matching, sum_decode_kv_tokens=128)
    error = VllmBenchScheduler._bench_output_validation_error(stub, point, full_context)
    assert error is not None, "the admission step must run one token short"


def test_dp_rank_falls_back_to_rank_when_index_absent():
    pc = SimpleNamespace(data_parallel_rank=2)
    assert VllmBenchScheduler._resolve_dp_rank(pc) == 2


def test_dp_rank_handles_none_rank():
    pc = SimpleNamespace(data_parallel_index=None, data_parallel_rank=None)
    assert VllmBenchScheduler._resolve_dp_rank(pc) == 0


def test_dp_rank_default_zero():
    pc = SimpleNamespace()
    assert VllmBenchScheduler._resolve_dp_rank(pc) == 0


def test_dp_rank_multi_node_start_offset():
    """Multi-node: node 2 runs DP ranks 8..15 with ``--data-parallel-start-rank 8``.
    vLLM spawns each child engine with ``dp_rank = start_rank + local_index``
    (``vllm/v1/engine/utils.py``: ``global_index = start_index + index``) and
    sets ``parallel_config.data_parallel_index = dp_rank`` (``vllm/v1/engine/
    core.py``). The resolver must return the global rank so each child's ZMQ
    port offset matches the parent-side FPM relay subscription, which iterates
    the same global range.
    """
    for global_rank in (8, 9, 15):
        pc = SimpleNamespace(data_parallel_index=global_rank, data_parallel_rank=0)
        assert VllmBenchScheduler._resolve_dp_rank(pc) == global_rank


def test_decode_variance_spans_both_queues():
    """Decode variance mixes local-preempted (``self.waiting``) and
    remote-KV-waiting (``self.kv_holding_waiting``) into one accumulator.
    KV lengths 500 and 1500 → mean 1000, population variance 250000.
    """

    q = _run_compute_queued(
        waiting=[
            _make_request(RequestStatus.PREEMPTED, num_tokens=520, num_computed_tokens=500),
        ],
        kv_holding_waiting=[
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=1500,
                num_computed_tokens=1500,
            ),
        ],
    )
    assert q.num_decode_requests == 2
    assert q.sum_decode_kv_tokens == 2000
    assert q.var_decode_kv_tokens == pytest.approx(250000.0)


# ---------------------------------------------------------------------------
# kv_connector_metadata population on benchmark-built SchedulerOutputs
# ---------------------------------------------------------------------------
#
# When a KV connector is configured (e.g. NixlConnector for disagg),
# vLLM's worker-side ``_get_kv_connector_output`` asserts
# ``scheduler_output.kv_connector_metadata is not None`` before calling
# ``bind_connector_metadata``. The parent ``Scheduler.schedule()``
# satisfies that contract by calling ``connector.build_connector_meta(...)``
# on every SchedulerOutput it produces.
#
# ``VllmBenchScheduler`` builds two SchedulerOutputs from scratch
# during ``DYN_BENCHMARK_MODE=decode``:
#
#   1. The synthetic decode batch in ``_bench_inject_fake_decode``.
#   2. The empty drain frame in ``schedule()`` between decode points.
#
# Both must mirror the parent's connector hook or EngineCore dies with
# ``AssertionError`` on the first iteration of the decode sweep.
# (Repro: launching a vLLM disagg decode worker with
# ``--kv-transfer-config '{"kv_connector":"NixlConnector",...}'`` and
# ``DYN_BENCHMARK_MODE=decode`` -- assertion fires before the worker
# can register and the planner never receives ``get_perf_metrics``.)


def _make_decode_sweep_stub(connector, ec_connector=None):
    """Build the minimal stub needed to drive ``schedule()`` into the
    DECODE_SWEEP empty-frame branch without spinning up the parent
    scheduler's vLLM-side state.
    """
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_active = True
    stub._bench_phase = _BenchPhase.DECODE_SWEEP
    stub._bench_active_req_ids = {"__bench_0"}
    stub.kv_cache_manager = MagicMock()
    stub.kv_cache_manager.num_kv_cache_groups = 1
    stub.finished_req_ids = set()
    stub.connector = connector
    stub.ec_connector = ec_connector
    stub._update_after_schedule = MagicMock()
    # Force the empty-frame branch: ``_bench_step`` returns None, drain
    # path is selected because there are active req IDs.
    stub._bench_step = MagicMock(return_value=None)
    # Defensive: if the empty-frame branch isn't taken the test would
    # otherwise fall through to ``_schedule_and_record_time`` which
    # touches real parent state.
    stub._schedule_and_record_time = MagicMock(side_effect=AssertionError("empty-frame branch should have returned"))
    return stub


def test_decode_sweep_empty_frame_attaches_kv_connector_metadata():
    """Parent's ``build_connector_meta`` must be called on the empty drain
    frame; metadata is then attached to the returned SchedulerOutput.
    """
    sentinel = object()
    connector = MagicMock()
    connector.build_connector_meta = MagicMock(return_value=sentinel)

    stub = _make_decode_sweep_stub(connector=connector)
    out = VllmBenchScheduler.schedule(stub)

    assert out.kv_connector_metadata is sentinel
    connector.build_connector_meta.assert_called_once_with(out)
    # ec_connector is None on the stub; the ec field stays untouched.
    assert out.ec_connector_metadata is None


def test_decode_sweep_empty_frame_attaches_ec_connector_metadata_when_set():
    kv_meta = object()
    ec_meta = object()
    connector = MagicMock()
    connector.build_connector_meta = MagicMock(return_value=kv_meta)
    ec_connector = MagicMock()
    ec_connector.build_connector_meta = MagicMock(return_value=ec_meta)

    stub = _make_decode_sweep_stub(connector=connector, ec_connector=ec_connector)
    out = VllmBenchScheduler.schedule(stub)

    assert out.kv_connector_metadata is kv_meta
    assert out.ec_connector_metadata is ec_meta
    connector.build_connector_meta.assert_called_once_with(out)
    ec_connector.build_connector_meta.assert_called_once_with(out)


def test_decode_sweep_empty_frame_no_connector_leaves_metadata_none():
    """No connector configured (aggregated worker without
    --kv-transfer-config): the empty frame is returned with both
    metadata fields still None -- exercising the ``getattr(..., None)``
    guard in the fix.
    """
    stub = _make_decode_sweep_stub(connector=None)
    out = VllmBenchScheduler.schedule(stub)

    assert out.kv_connector_metadata is None
    assert out.ec_connector_metadata is None


# ---------------------------------------------------------------------------
# Prompt padding in _bench_inject_fake_decode (batch>1 OOB regression)
# ---------------------------------------------------------------------------
#
# vLLM's worker (gpu_model_runner._update_states_after_model_execute) writes
# a ``-1`` placeholder into ``token_ids_cpu[req_idx, num_tokens_no_spec]``
# after every async-scheduling sample, where ``num_tokens_no_spec`` equals
# the request's prompt length. If the synthetic decode prompt is exactly
# ``ctx_len`` long, the placeholder lands at position ``ctx_len`` -- the
# exact slot the next decode iteration's request reads as its input token
# when the InputBatch slot gets reused. The embedding lookup OOBs because
# -1 is out of vocab.
#
# Padding the synthetic prompt by +1 keeps the placeholder write at
# ``ctx_len + 1`` (out of the read range) and leaves position ``ctx_len``
# as a valid token id (0).


def test_bench_inject_fake_decode_pads_prompt_for_async_placeholder():
    """The injected NewRequestData must carry ``ctx_len + 1`` prompt tokens
    (not ``ctx_len``) and ``num_computed_tokens == ctx_len`` so the worker
    reads input at position ``ctx_len`` from a guaranteed-zero prompt slot.

    Bypasses ``Request`` construction by short-circuiting allocate_slots
    on the first iteration -- the function still builds and returns the
    SchedulerOutput when the batch was empty due to KV exhaustion.
    """
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_seq = 0
    stub._bench_active_req_ids = set()
    stub.requests = {}
    stub.running = []
    stub.finished_req_ids = set()
    stub._bench_block_hasher = None
    stub.kv_cache_manager = MagicMock()
    stub.kv_cache_manager.num_kv_cache_groups = 1
    stub.kv_cache_manager.take_new_block_ids = MagicMock(return_value=None)
    stub.connector = None
    stub.ec_connector = None

    captured_num_new_tokens: list[int] = []

    def _allocate_slots(req, num_new_tokens, **kwargs):
        captured_num_new_tokens.append(num_new_tokens)
        return None  # short-circuit the loop body before NewRequestData append

    stub.kv_cache_manager.allocate_slots = _allocate_slots

    VllmBenchScheduler._bench_inject_fake_decode(stub, context_lengths=[16])

    # Critical regression assertion: the +1 padding is applied.
    assert captured_num_new_tokens == [17], (
        f"Expected allocate_slots(req, ctx_len + 1 = 17, ...) to leave room "
        f"for the async-scheduler placeholder write at position ctx_len. "
        f"Got num_new_tokens={captured_num_new_tokens}."
    )


def _benchmark_save_stub(point: BenchmarkPoint, fpms: list[dict]):
    for fpm in fpms:
        fpm.setdefault("counter_id", point.benchmark_id)
        fpm.setdefault("dp_rank", 0)
        fpm.setdefault("wall_time", 0.01)
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_grid_digest = None
    stub._bench_current_point = point
    stub._bench_current_fpms = fpms
    stub._bench_expected_fpms = 1
    stub._bench_results = []
    stub._bench_iteration_groups = []
    stub._bench_skipped_points = []
    stub._bench_synchronizer = None
    stub._bench_dp_size = 1
    stub._fpm_dp_rank = 0
    return stub


# ---------------------------------------------------------------------------
# GPU iteration timing: the real scheduler and its state machine, driven by a FAKE engine and a FAKE worker
# ---------------------------------------------------------------------------
#
# These tests build the production scheduler from a real ``VllmConfig`` (a model config of a few fields in a
# temporary directory, no weights, no tokenizer) and drive it the way vLLM's EngineCore does, on the CPU. The
# FAKE engine is ``EngineCore.step_with_batch_queue`` with the queue of the config (two, or
# ``--async-scheduling-depth``), or ``EngineCore.step``. The FAKE worker samples one token for every request
# whose prompt is complete and numbers and delivers iteration records as vLLM's ``IterationTimer`` does; when the
# record of a step is ready is scripted.

# The installed version decides, with the rule the scheduler itself applies. From vLLM 0.35.0 on the record type
# is imported plainly and the tests run, so a type that vLLM moved or renamed is an error and never a skip.
_HAS_ITERATION_RECORDS = scheduler_module.bench_timing.supports_gpu_timing(scheduler_module.vllm.__version__)
if _HAS_ITERATION_RECORDS:
    from vllm.v1.metrics.stats import SchedulerIterationDetails

needs_iteration_records = pytest.mark.skipif(
    not _HAS_ITERATION_RECORDS, reason="vLLM before 0.35.0 has no GPU iteration records"
)

_GPU_POINTS = {
    "schema_version": 1,
    "prefill": [
        {"batch_size": 1, "total_prefill_tokens": 32, "total_kv_read_tokens": 0},
        {"batch_size": 2, "total_prefill_tokens": 64, "total_kv_read_tokens": 64},
    ],
    "decode": [
        {"batch_size": 2, "total_kv_read_tokens": 64},
        {"batch_size": 4, "total_kv_read_tokens": 256},
    ],
}


@pytest.fixture(scope="module")
def tiny_model_config(tmp_path_factory):
    """A real vLLM ``ModelConfig`` for a model that exists as a config file only."""
    import json

    from vllm.config import ModelConfig

    model_dir = tmp_path_factory.mktemp("tiny-model")
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "vocab_size": 1000,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "max_position_embeddings": 1024,
                "torch_dtype": "bfloat16",
                "hidden_act": "silu",
                "rms_norm_eps": 1e-06,
                "rope_theta": 1000000,
                "bos_token_id": 1,
                "eos_token_id": 2,
                "tie_word_embeddings": True,
            }
        )
    )
    return ModelConfig(model=str(model_dir), trust_remote_code=False, dtype="float16", seed=0, skip_tokenizer_init=True)


def _real_scheduler(
    model_config,
    output_path,
    *,
    timing_source="auto",
    iteration_details=True,
    async_scheduling=True,
    async_scheduling_depth=2,
    points=None,
    mode="agg",
    warmup_iterations=2,
):
    """The production scheduler, built as EngineCore builds it, for a benchmark of four explicit points."""
    from vllm.config import CacheConfig, ObservabilityConfig, SchedulerConfig, VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.structured_output import StructuredOutputManager

    cache_config = CacheConfig(
        block_size=16, gpu_memory_utilization=0.9, cache_dtype="auto", enable_prefix_caching=True
    )
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=16,
            max_num_batched_tokens=128,
            max_model_len=512,
            async_scheduling=async_scheduling,
            async_scheduling_depth=async_scheduling_depth,
            is_encoder_decoder=False,
        ),
        model_config=model_config,
        cache_config=cache_config,
        observability_config=ObservabilityConfig(enable_logging_iteration_details=iteration_details),
    )
    # As the launcher hands it over.
    vllm_config.additional_config = BenchmarkAdditionalConfig(
        {},
        {
            "mode": mode,
            "warmup_iterations": warmup_iterations,
            "output_path": str(output_path),
            "timeout": 60,
            "timing_source": timing_source,
            "points": _GPU_POINTS if points is None else points,
        },
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=2000, kv_cache_tensors=[], kv_cache_groups=[_make_full_attention_group(["layer"])]
    )
    cache_config.num_gpu_blocks = 2000
    return VllmBenchScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=16,
        collect_stats=True,
    )


class _FakeWorkerTimer:
    """FAKE of vLLM's ``IterationTimer`` (v1/worker/iteration_timing.py): the same numbering and delivery.

    A step with iteration details takes the next index when its ``sample_tokens`` returns. ``take_ready`` hands
    out the oldest records whose end event has completed, in order. Here a record is ready after
    ``ready_after(index)`` further calls of ``take_ready``: 0 puts it into its own step's output. An index in
    ``drop`` keeps its number and loses its record, as after a CUDA error. An index in ``corrupt`` echoes one
    count too many.
    """

    def __init__(self, ready_after=lambda index: 0, drop=(), corrupt=()):
        self.ready_after = ready_after
        self.drop = set(drop)
        self.corrupt = set(corrupt)
        self.next_index = 0
        self.calls = 0
        self.pending = deque()

    @staticmethod
    def elapsed_ms(index: int) -> float:
        # Microseconds: the times of a run must add up to less than the run itself took on this CPU.
        return 0.001 + 0.00025 * index

    def finish(self, details, is_dummy: bool = False) -> int | None:
        if details is None:
            # vLLM leaves a step without details untimed and gives it no index.
            return None
        index = self.next_index
        self.next_index += 1
        if index not in self.drop:
            self.pending.append((index, details, self.calls, is_dummy))
        return index

    def take_ready(self) -> list:
        records = []
        while self.pending:
            index, details, finished_at, is_dummy = self.pending[0]
            if self.calls - finished_at < self.ready_after(index):
                break
            self.pending.popleft()
            records.append(
                SchedulerIterationDetails(
                    iteration_index=index,
                    num_ctx_requests=details.num_ctx_requests,
                    num_ctx_tokens=details.num_ctx_tokens,
                    num_generation_requests=details.num_generation_requests,
                    num_generation_tokens=details.num_generation_tokens + (1 if index in self.corrupt else 0),
                    elapsed_ms=self.elapsed_ms(index),
                    num_encoder_inputs=details.num_encoder_inputs,
                    num_encoder_output_tokens=details.num_encoder_output_tokens,
                    is_dummy=is_dummy,
                    scheduled_workload=details.scheduled_workload,
                )
            )
        self.calls += 1
        return records


class _FakeEngineCore:
    """FAKE of one rank's EngineCore loop around the scheduler under test.

    ``batch_queue`` chooses ``step_with_batch_queue`` (async scheduling; the queue holds as many steps as the
    scheduler's config says, ``VllmConfig.max_concurrent_batches``) or ``step``. Both follow vLLM 0.35.0
    (v1/engine/core.py). With ``records_on_stats`` no step output carries records: they are set on the object
    ``make_stats()`` returned, after it returned, as ``EngineCoreProc.execute_dummy_batch`` does.
    """

    def __init__(self, scheduler, timer, *, batch_queue=True, records_on_stats=False, each_pass=None):
        self.scheduler = scheduler
        self.timer = timer
        self.batch_queue = batch_queue
        self.queue_depth = scheduler.vllm_config.max_concurrent_batches
        self.records_on_stats = records_on_stats
        self.each_pass = each_pass
        self.queue = deque()
        self.stash = []
        # (iteration index or None, the step) of every non-empty step, in the order the worker ran them.
        self.steps = []
        self.passes = 0

    def _execute(self, output):
        from vllm.v1.outputs import ModelRunnerOutput

        if output.total_num_scheduled_tokens == 0:
            return output, ModelRunnerOutput(req_ids=[])
        req_ids = list(output.num_scheduled_tokens)
        sampled = [[7] if not self.scheduler.requests[req_id].is_prefill_chunk else [] for req_id in req_ids]
        self.steps.append((self.timer.finish(output.iteration_details), output))
        records = self.timer.take_ready()
        model_runner_output = ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled)
        if self.records_on_stats:
            self.stash.extend(records)
        else:
            model_runner_output.iteration_records = records
        return output, model_runner_output

    def run_pass(self) -> None:
        self.passes += 1
        if self.each_pass is not None:
            self.each_pass(self)
        scheduler = self.scheduler
        if not self.batch_queue:
            if scheduler.has_requests():
                scheduler.update_from_output(*self._execute(scheduler.schedule()))
        else:
            if scheduler.should_schedule():
                # The worker runs a step when it is submitted, before the engine takes an older reply.
                entry = self._execute(scheduler.schedule())
                self.queue.appendleft(entry)
                executed = entry[0].total_num_scheduled_tokens > 0
                # vLLM's rule: no reply is taken in this pass while the queue has room and the step ran the
                # model or the scheduler has more to schedule.
                if len(self.queue) < self.queue_depth and (executed or scheduler.should_schedule()):
                    return
            if self.queue:
                scheduler.update_from_output(*self.queue.pop())
        if self.stash:
            stats = scheduler.make_stats()
            stats.iteration_records = self.stash
            self.stash = []

    def run(self, max_passes: int = 5000) -> None:
        while self.scheduler._bench_active:
            assert self.passes < max_passes, "the benchmark did not finish"
            self.run_pass()

    def flush_steps(self) -> list:
        return [
            (index, step)
            for index, step in self.steps
            if any(request.req_id.startswith("__bench_flush_") for request in step.scheduled_new_reqs)
        ]


def _gpu_run(model_config, tmp_path, *, timer=None, batch_queue=True, records_on_stats=False, each_pass=None, **config):
    import json

    tmp_path.mkdir(exist_ok=True)
    output_path = tmp_path / "benchmark.json"
    scheduler = _real_scheduler(model_config, output_path, async_scheduling=batch_queue, **config)
    engine = _FakeEngineCore(
        scheduler,
        timer or _FakeWorkerTimer(),
        batch_queue=batch_queue,
        records_on_stats=records_on_stats,
        each_pass=each_pass,
    )
    engine.run()
    return scheduler, engine, json.loads(output_path.read_text())


def _measured_step_indices(model_config, tmp_path) -> list[list[int]]:
    """The forward index of every recorded sample, per point, in a run whose records ride their own outputs.

    A run with scripted faults issues the same steps up to its first fault, so its indices are these.
    """
    _, _, artifact = _gpu_run(model_config, tmp_path / "reference")
    return [
        [raw["benchmark_sample"]["forward_index"] for raw in result["fpms"][0]["benchmark_measurement"]["raw_fpms"]]
        for result in artifact["results"]
    ]


def _raw_samples(artifact: dict) -> list[dict]:
    return [raw for result in artifact["results"] for raw in result["fpms"][0]["benchmark_measurement"]["raw_fpms"]]


def _merge_accepts(artifact: dict, tmp_path) -> dict:
    """The launcher's merge of the one rank file, which validates the host-clock and the GPU evidence."""
    import vllmbench_artifact

    return vllmbench_artifact.merge_benchmark_rank_results(
        [(0, tmp_path / "benchmark.json", artifact)], tmp_path / "benchmark_merged.json"
    )


@needs_iteration_records
@pytest.mark.parametrize("batch_queue", [True, False], ids=["batch_queue", "sync"])
@pytest.mark.parametrize("records_on_stats", [False, True], ids=["with_output", "on_stats_object"])
@pytest.mark.parametrize("lag", [0, 1, 2])
def test_every_recorded_sample_gets_the_record_of_its_own_step(
    tiny_model_config, tmp_path, lag, records_on_stats, batch_queue
):
    """Prefill and decode points, with records that ride their own step's output or arrive one or two
    steps late, with a step's output or on the stats object."""
    timer = _FakeWorkerTimer(ready_after=lambda index: lag)

    scheduler, engine, artifact = _gpu_run(
        tiny_model_config, tmp_path, timer=timer, batch_queue=batch_queue, records_on_stats=records_on_stats
    )

    assert (artifact["status"], artifact["valid"], artifact["usable"]) == ("complete", True, True)
    assert artifact["coverage"] == {"expected_points": 4, "completed_points": 4, "skipped_points": 0}
    assert artifact["gpu_timing"]["status"] == "complete"
    assert artifact["gpu_timing"]["reason"] is None
    # One sample for a prefill point, admission and steady step for a decode point: no flush step among them.
    assert [len(r["fpms"][0]["benchmark_measurement"]["raw_fpms"]) for r in artifact["results"]] == [1, 1, 2, 2]
    samples = _raw_samples(artifact)
    flush_indices = {index for index, _ in engine.flush_steps()}
    previous_index = -1
    for sample in samples:
        record = sample["benchmark_sample"]["gpu_timing"]
        # One rank and no dummy batch: the worker's index of a step is its ordinal among the non-empty steps.
        # The scheduler's forward index counts the same steps without the flush steps, so the two differ by
        # the number of flush steps that ran before the sample's step.
        assert record["iteration_index"] > previous_index
        previous_index = record["iteration_index"]
        earlier_flush_steps = sum(index < record["iteration_index"] for index in flush_indices)
        assert record["iteration_index"] - sample["benchmark_sample"]["forward_index"] == earlier_flush_steps
        assert record["elapsed_ms"] == _FakeWorkerTimer.elapsed_ms(record["iteration_index"])
        assert sample["gpu_time"] == record["elapsed_ms"] / 1000.0
        assert record["iteration_index"] not in flush_indices
    for result in artifact["results"]:
        fpm = result["fpms"][0]
        raw = fpm["benchmark_measurement"]["raw_fpms"]
        # A prefill point keeps its one step, a decode point its steady step: for both the last sample.
        assert fpm["gpu_time"] == raw[-1]["gpu_time"]
        assert "benchmark_sample" not in fpm
        assert scheduler_module._GPU_ORDINAL_KEY not in fpm
        assert all(scheduler_module._GPU_ORDINAL_KEY not in sample for sample in raw)
    groups = artifact["iteration_groups"]
    assert [group["gpu_time"] for group in groups] == [r["fpms"][0]["gpu_time"] for r in artifact["results"]]
    assert artifact["timing"]["measured_gpu_iteration_seconds"] == sum(group["gpu_time"] for group in groups)
    # A record that is ``lag`` steps late needs ``lag`` flush steps; none when it rides its own output.
    flush = artifact["gpu_timing_diagnostics"]["flush"]
    assert flush["steps_per_point"] == ({} if lag == 0 else {str(lag): 4})
    assert flush["steps"] == len(engine.flush_steps()) == 4 * lag
    counters = artifact["gpu_timing_diagnostics"]["counters"]
    assert counters["issued_steps"] == counters["completed_steps"] == len(engine.steps)
    # The records of the run's last steps, flush steps, are still on the worker when the benchmark ends.
    assert (counters["paired_steps"], counters["pending_steps"]) == (len(engine.steps) - lag, lag)
    merged = _merge_accepts(artifact, tmp_path)
    assert merged["gpu_timing"]["status"] == "complete"
    assert merged["timing"]["measured_gpu_iteration_seconds"] == artifact["timing"]["measured_gpu_iteration_seconds"]


def _forward_numbering(artifact: dict) -> tuple[list, list]:
    """The forward index of every recorded sample, per point, and the forward range of every warm-up record."""
    samples = [
        [raw["benchmark_sample"]["forward_index"] for raw in result["fpms"][0]["benchmark_measurement"]["raw_fpms"]]
        for result in artifact["results"]
    ]
    warmups = [
        (record["kind"], record["forward_index_start"], record["forward_index_end"], record["observed_forward_count"])
        for record in artifact["warmup_evidence"]["records"]
    ]
    return samples, warmups


@needs_iteration_records
@pytest.mark.parametrize("real_seed", ["off", "on"], ids=["fake_prefix", "real_seed_warmups_between_points"])
def test_the_forward_index_of_a_sample_does_not_depend_on_when_iteration_records_arrive(
    tiny_model_config, tmp_path, monkeypatch, real_seed
):
    """How many flush steps a point needs is a race on a real engine, and the host compares the forward index
    of every sample and the forward range of every warm-up record between repeated runs of one grid."""
    monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", real_seed)
    # Records that ride their own outputs, records one step late, and one late record in an otherwise prompt run
    # (the record of the first prefill point's step).
    first_measured = _forward_numbering(_gpu_run(tiny_model_config, tmp_path / "reference")[2])[0][0][0]
    arrivals = {
        "own_output": lambda index: 0,
        "one_step_late": lambda index: 1,
        "one_record_late": lambda index: 1 if index == first_measured else 0,
    }
    flush_steps, numbering = {}, {}
    for name, ready_after in arrivals.items():
        _, engine, artifact = _gpu_run(
            tiny_model_config, tmp_path / name, timer=_FakeWorkerTimer(ready_after=ready_after)
        )
        assert (artifact["status"], artifact["gpu_timing"]["status"]) == ("complete", "complete")
        flush_steps[name] = len(engine.flush_steps())
        numbering[name] = _forward_numbering(artifact)

    # The runs differ in their flush steps and in nothing that numbers a forward pass.
    assert flush_steps == {"own_output": 0, "one_step_late": 4, "one_record_late": 1}
    assert numbering["own_output"] == numbering["one_step_late"] == numbering["one_record_late"]
    samples, warmups = numbering["own_output"]
    # No forward index is taken twice, and a warm-up record counts exactly the forward passes of its range.
    flat = [index for point in samples for index in point]
    assert flat == sorted(set(flat))
    assert warmups and all(count == end - start for _, start, end, count in warmups)
    if real_seed == "on":
        # The second prefill point is seeded and warmed after the first point's flush step.
        assert any(start > samples[0][0] for _, start, _, _ in warmups)


def _stamp_windows(scheduler) -> dict:
    """Wrap ``schedule()``: id of a returned step -> the host-clock window in which the step left it.

    The scheduler stamps a non-empty step where it leaves ``schedule()``; a sample that is timed from its own
    step's stamp has its ``start_monotonic`` in this window.
    """
    windows = {}
    schedule = scheduler.schedule

    def stamped(*args, **kwargs):
        before = time.monotonic()
        output = schedule(*args, **kwargs)
        windows[id(output)] = (before, time.monotonic())
        return output

    scheduler.schedule = stamped
    return windows


_FLUSH_OUTPUT_POINTS = {
    "prefill": {
        "schema_version": 1,
        "prefill": [
            {"batch_size": 1, "total_prefill_tokens": 32, "total_kv_read_tokens": 0},
            {"batch_size": 2, "total_prefill_tokens": 64, "total_kv_read_tokens": 0},
            {"batch_size": 1, "total_prefill_tokens": 16, "total_kv_read_tokens": 0},
        ],
        "decode": [],
    },
    "decode": {
        "schema_version": 1,
        "prefill": [],
        "decode": [
            {"batch_size": 2, "total_kv_read_tokens": 64},
            {"batch_size": 4, "total_kv_read_tokens": 256},
            {"batch_size": 2, "total_kv_read_tokens": 128},
        ],
    },
}


@needs_iteration_records
@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("depth", [2, 3, 4])
def test_a_wait_that_gives_up_leaves_its_flush_output_to_no_later_point(
    tiny_model_config, tmp_path, monkeypatch, depth, mode
):
    """With ``--async-scheduling-depth`` above two a flush step is still queued in the engine when the wait of
    its point gives up. Its output must not be a sample of the next point, nor take that point's stamp."""
    monkeypatch.setattr(scheduler_module, "_GPU_FLUSH_TIME_LIMIT_S", 0.0)
    output_path = tmp_path / "benchmark.json"
    scheduler = _real_scheduler(
        tiny_model_config, output_path, async_scheduling_depth=depth, points=_FLUSH_OUTPUT_POINTS[mode], mode=mode
    )
    windows = _stamp_windows(scheduler)
    engine = _FakeEngineCore(scheduler, _FakeWorkerTimer(ready_after=lambda index: 1))
    assert engine.queue_depth == depth

    engine.run()

    import json

    artifact = json.loads(output_path.read_text())
    assert (artifact["status"], artifact["valid"], artifact["error"]) == ("complete", True, None)
    assert artifact["coverage"] == {"expected_points": 3, "completed_points": 3, "skipped_points": 0}
    # The first point's wait gave up; under ``auto`` the run went on, on the host clock.
    assert artifact["gpu_timing"]["status"] == "invalid"
    assert artifact["gpu_timing"]["reason"].startswith("flush_time_limit:ordinal=")
    assert len(engine.flush_steps()) == 1
    # The steps the forward index counts: every non-empty step but the flush step, in the order they ran.
    flush = {id(step) for _, step in engine.flush_steps()}
    counted = [step for _, step in engine.steps if id(step) not in flush]
    expected_samples = 1 if mode == "prefill" else 2
    for result in artifact["results"]:
        point, raw_fpms = result["point"], result["fpms"][0]["benchmark_measurement"]["raw_fpms"]
        assert len(raw_fpms) == expected_samples
        for raw in raw_fpms:
            scheduled, sample = raw["scheduled_requests"], raw["benchmark_sample"]
            # The sample is a step of its own point.
            step = counted[sample["forward_index"]]
            assert len(step.num_scheduled_tokens) == point["batch_size"]
            if mode == "prefill":
                assert scheduled["sum_prefill_tokens"] == point["total_prefill_tokens"]
            else:
                assert scheduled["num_decode_requests"] == point["batch_size"]
            assert raw["wall_time"] > 0
            if sample["timing"]["basis"] == "schedule_to_output":
                # ... timed from the stamp of that very step.
                before, after = windows[id(step)]
                assert before <= sample["timing"]["start_monotonic"] <= after
    _merge_accepts(artifact, tmp_path)


@needs_iteration_records
@pytest.mark.parametrize("depth", [3, 4])
@pytest.mark.parametrize("lag", [0, 1, 2])
def test_a_deeper_batch_queue_changes_nothing_of_a_gpu_timed_result(tiny_model_config, tmp_path, depth, lag):
    """``--async-scheduling-depth`` moves the pass in which an output comes back, also that of a flush step."""
    reference = _forward_numbering(_gpu_run(tiny_model_config, tmp_path / "depth2")[2])

    _, engine, artifact = _gpu_run(
        tiny_model_config,
        tmp_path,
        timer=_FakeWorkerTimer(ready_after=lambda index: lag),
        async_scheduling_depth=depth,
    )

    assert engine.queue_depth == depth
    assert (artifact["status"], artifact["valid"], artifact["usable"]) == ("complete", True, True)
    assert artifact["coverage"] == {"expected_points": 4, "completed_points": 4, "skipped_points": 0}
    assert artifact["gpu_timing"]["status"] == "complete"
    assert [len(r["fpms"][0]["benchmark_measurement"]["raw_fpms"]) for r in artifact["results"]] == [1, 1, 2, 2]
    # The same forward passes with the same numbers as with the queue of two; only flush steps come on top.
    assert _forward_numbering(artifact) == reference
    flush_indices = {index for index, _ in engine.flush_steps()}
    for sample in _raw_samples(artifact):
        record = sample["benchmark_sample"]["gpu_timing"]
        earlier_flush_steps = sum(index < record["iteration_index"] for index in flush_indices)
        assert record["iteration_index"] - sample["benchmark_sample"]["forward_index"] == earlier_flush_steps
        assert record["elapsed_ms"] == _FakeWorkerTimer.elapsed_ms(record["iteration_index"])
    counters = artifact["gpu_timing_diagnostics"]["counters"]
    assert counters["issued_steps"] == counters["completed_steps"] == len(engine.steps)
    assert _merge_accepts(artifact, tmp_path)["gpu_timing"]["status"] == "complete"


@needs_iteration_records
def test_a_flush_request_is_one_fixed_token_and_asks_for_no_synthetic_prompt(tiny_model_config, tmp_path, monkeypatch):
    salts = []
    synthetic = VllmBenchScheduler._bench_synthetic_token_ids

    def spy(self, salt, length):
        salts.append(salt)
        return synthetic(self, salt, length)

    monkeypatch.setattr(VllmBenchScheduler, "_bench_synthetic_token_ids", spy)

    _, engine, artifact = _gpu_run(tiny_model_config, tmp_path, timer=_FakeWorkerTimer(ready_after=lambda index: 1))

    assert artifact["gpu_timing"]["status"] == "complete"
    flush_steps = engine.flush_steps()
    assert len(flush_steps) == 4
    for _, step in flush_steps:
        (request,) = step.scheduled_new_reqs
        assert list(request.prompt_token_ids) == [scheduler_module._GPU_FLUSH_TOKEN_ID]
    # The measured prompts came from the content mode; no flush prompt did.
    assert salts and not any("flush" in salt for salt in salts)


@needs_iteration_records
@pytest.mark.parametrize(
    ("timing_source", "iteration_details", "enabled"),
    [("auto", True, True), ("cuda-event", True, True), ("host", True, False), ("auto", False, False)],
)
def test_a_rank_reports_with_its_capacity_whether_it_times_on_the_gpu(
    tiny_model_config, tmp_path, timing_source, iteration_details, enabled
):
    """What the rank's own vLLM and engine config made of the requested timing source, for the group to compare."""
    scheduler = _real_scheduler(
        tiny_model_config, tmp_path / "benchmark.json", timing_source=timing_source, iteration_details=iteration_details
    )
    try:
        capacity = scheduler._bench_make_local_capacity()

        assert capacity.gpu_timing_enabled is enabled
        assert (scheduler._bench_gpu is not None) is enabled
        # The digest covers what was requested, not what the engine offers: two ranks that both ask for
        # ``auto`` have one digest whether or not their engines time iterations.
        other = _real_scheduler(tiny_model_config, tmp_path / "other.json", timing_source=timing_source)
        try:
            assert capacity.grid_invariants_digest == other._bench_grid_invariants_digest()
        finally:
            other._bench_deactivate()
    finally:
        scheduler._bench_deactivate()


@needs_iteration_records
@pytest.mark.parametrize("vllm_version", [None, "0.34.0"], ids=["gate_closed", "release_without_gpu_timing"])
def test_a_scheduler_that_requires_gpu_timing_it_does_not_have_leaves_a_failed_file(
    tiny_model_config, tmp_path, monkeypatch, vllm_version
):
    """``cuda-event`` on a rank whose engine does not offer GPU timing. The launcher refuses such a run from
    its own facts before it builds the engine; this is the scheduler of an engine that got that far, as a
    rank on another node does. Its exception ends the engine start, where vLLM reports only that EngineCore
    failed, so the reason must be in the rank's result file."""
    import json

    if vllm_version is not None:
        monkeypatch.setattr(scheduler_module.vllm, "__version__", vllm_version)
    output_path = tmp_path / "benchmark.json"
    reason = "gate:enable_logging_iteration_details" if vllm_version is None else "vllm_version_below_0.35.0"

    with pytest.raises(ValueError) as refusal:
        _real_scheduler(tiny_model_config, output_path, timing_source="cuda-event", iteration_details=False)

    assert str(refusal.value) == f"gpu_timing_unavailable:{reason}"
    artifact = json.loads(output_path.read_text())
    assert (artifact["status"], artifact["valid"]) == ("failed", False)
    assert artifact["error"] == f"gpu_timing_unavailable:{reason}"
    assert artifact["gpu_timing"]["requested"] == "cuda-event"
    assert (artifact["gpu_timing"]["status"], artifact["gpu_timing"]["reason"]) == ("unavailable", reason)
    assert artifact["producer"]["written_by"] == "scheduler"
    assert artifact["results"] == [] and artifact["iteration_groups"] == []
    assert list(tmp_path.iterdir()) == [output_path]


class _FallingTimer(_FakeWorkerTimer):
    """Every step is faster than the one before it: within a point the admission step is the slowest."""

    @staticmethod
    def elapsed_ms(index: int) -> float:
        value = 0.2 - 0.001 * index
        assert value > 0
        return value


@needs_iteration_records
@pytest.mark.parametrize("repeats", [3, 2, 4])
@pytest.mark.parametrize("lag", [0, 1])
def test_a_repeated_steady_step_keeps_the_upper_median_of_the_steady_gpu_times(
    tiny_model_config, tmp_path, monkeypatch, repeats, lag
):
    """The decode reduction of ``gpu_time``: over the steady steps alone, and for an even number the upper one."""
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_THRESHOLD", "1")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", str(repeats))

    _, _, artifact = _gpu_run(tiny_model_config, tmp_path, timer=_FallingTimer(ready_after=lambda index: lag))

    assert (artifact["status"], artifact["valid"], artifact["usable"]) == ("complete", True, True)
    assert artifact["coverage"] == {"expected_points": 4, "completed_points": 4, "skipped_points": 0}
    assert artifact["gpu_timing"]["status"] == "complete"
    decode = [result for result in artifact["results"] if result["point"]["point_type"] == "decode"]
    assert len(decode) == 2
    for result in decode:
        fpm = result["fpms"][0]
        measurement = fpm["benchmark_measurement"]
        raw = [sample["gpu_time"] for sample in measurement["raw_fpms"]]
        # Admission and the repeated steady steps, every one with its own record.
        assert len(raw) == repeats + 1
        assert measurement["estimate"] == {
            "method": "adjacent_upper_median",
            "raw_sample_indices": list(range(1, repeats + 1)),
        }
        steady = sorted(raw[1:])
        assert fpm["gpu_time"] == steady[len(steady) // 2]
        # The inputs tell the reductions apart: not the minimum, not a median that counts the admission step,
        # and for an even number of steady steps not the lower median.
        assert raw[0] == max(raw)
        assert fpm["gpu_time"] != steady[0]
        if repeats % 2:
            assert fpm["gpu_time"] != sorted(raw)[len(raw) // 2]
        else:
            assert fpm["gpu_time"] != steady[(len(steady) - 1) // 2]
    groups = artifact["iteration_groups"]
    assert [group["gpu_time"] for group in groups] == [r["fpms"][0]["gpu_time"] for r in artifact["results"]]
    assert _merge_accepts(artifact, tmp_path)["gpu_timing"]["status"] == "complete"


@needs_iteration_records
def test_every_step_of_a_gpu_timed_benchmark_carries_iteration_details(tiny_model_config, tmp_path, monkeypatch):
    hand_built = []
    attach = VllmBenchScheduler._bench_attach_iteration_details

    def spy(self, output):
        was_missing = output.iteration_details is None
        attach(self, output)
        if was_missing and output.iteration_details is not None:
            hand_built.append(output)

    monkeypatch.setattr(VllmBenchScheduler, "_bench_attach_iteration_details", spy)

    _, engine, artifact = _gpu_run(tiny_model_config, tmp_path)

    assert artifact["gpu_timing"]["status"] == "complete"
    # Every step reached the worker with details, so every step took an index.
    assert [index for index, _ in engine.steps] == list(range(len(engine.steps)))
    # The four steps the scheduler builds by hand: admission and steady step of the two decode points.
    described = [
        (
            output.iteration_details.num_prefill_requests,
            output.iteration_details.num_prefill_tokens,
            output.iteration_details.num_decode_requests,
            output.iteration_details.num_decode_tokens,
            output.iteration_details.scheduled_workload.sum_decode_kv_tokens,
            output.iteration_details.scheduled_workload.sum_prefill_kv_tokens,
        )
        for output in hand_built
    ]
    assert described == [
        (0, 0, 2, 2, 62, 0),
        (0, 0, 2, 2, 64, 0),
        (0, 0, 4, 4, 252, 0),
        (0, 0, 4, 4, 256, 0),
    ]
    # The details describe the step as its FPM does.
    scheduled = [sample["scheduled_requests"] for sample in _raw_samples(artifact)]
    assert [entry["sum_decode_kv_tokens"] for entry in scheduled if entry["num_decode_requests"]] == [62, 64, 252, 256]


@needs_iteration_records
@pytest.mark.parametrize("iteration_details", [False, True])
def test_a_host_clock_run_tracks_nothing_and_issues_no_flush_step(tiny_model_config, tmp_path, iteration_details):
    scheduler, engine, artifact = _gpu_run(
        tiny_model_config, tmp_path, timing_source="host", iteration_details=iteration_details
    )
    _, timed_engine, _ = _gpu_run(tiny_model_config, tmp_path / "timed")

    assert scheduler._bench_gpu is None
    assert artifact["gpu_timing"]["status"] == "unavailable"
    assert artifact["gpu_timing"]["reason"] == "disabled_by_flag"
    assert "gpu_timing_diagnostics" not in artifact
    assert '"gpu_time"' not in (tmp_path / "benchmark.json").read_text().replace('"gpu_timing"', "")
    assert engine.flush_steps() == []
    # The same steps as a GPU-timed run whose records ride their own outputs: nothing is added or left out.
    assert len(engine.steps) == len(timed_engine.steps)
    # Without the engine flag no step carries details; with it the hand-built steps carry them like the
    # parent's, so that vLLM's untimed path finds details on every step.
    assert all((output.iteration_details is not None) is iteration_details for _, output in engine.steps)
    assert (artifact["status"], artifact["valid"]) == ("complete", True)
    _merge_accepts(artifact, tmp_path)


@needs_iteration_records
def test_a_record_that_never_arrives_ends_gpu_timing_and_the_run_goes_on_under_auto(tiny_model_config, tmp_path):
    # The record of the first decode point's steady step never becomes ready, so nothing after it is handed out.
    stuck = _measured_step_indices(tiny_model_config, tmp_path)[2][1]
    timer = _FakeWorkerTimer(ready_after=lambda index: 0 if index < stuck else 10**9)

    _, engine, artifact = _gpu_run(tiny_model_config, tmp_path, timer=timer)

    assert (artifact["status"], artifact["valid"], artifact["usable"]) == ("complete", True, True)
    assert artifact["coverage"]["completed_points"] == 4
    assert artifact["gpu_timing"]["status"] == "invalid"
    assert artifact["gpu_timing"]["reason"] == (
        f"flush_steps_exhausted:ordinal={stuck},flush_steps={scheduler_module._GPU_FLUSH_MAX_STEPS}"
    )
    # The waiting point issued its bound of flush steps; no later point waited at all.
    assert len(engine.flush_steps()) == scheduler_module._GPU_FLUSH_MAX_STEPS
    assert artifact["gpu_timing_diagnostics"]["flush"]["steps_per_point"] == {
        str(scheduler_module._GPU_FLUSH_MAX_STEPS): 1
    }
    # No GPU field is left, also not on the points that were saved with one before.
    text = (tmp_path / "benchmark.json").read_text()
    assert '"gpu_time"' not in text and '"elapsed_ms"' not in text
    assert "measured_gpu_iteration_seconds" not in artifact["timing"]
    assert all(sample["wall_time"] > 0 for sample in _raw_samples(artifact))
    merged = _merge_accepts(artifact, tmp_path)
    assert merged["gpu_timing"]["status"] == "invalid"


@needs_iteration_records
@pytest.mark.parametrize("fault", ["drop", "corrupt"])
def test_a_lost_or_foreign_record_ends_gpu_timing(tiny_model_config, tmp_path, fault):
    indices = _measured_step_indices(tiny_model_config, tmp_path)
    if fault == "drop":
        # The worker loses the record of the second prefill point's step and keeps its index.
        lost = indices[1][0]
        timer = _FakeWorkerTimer(drop=[lost])
        reason = f"iteration_index_gap:expected={lost},got={lost + 1}"
    else:
        # The record of the first decode point's steady step (two requests) echoes another step.
        foreign = indices[2][1]
        timer = _FakeWorkerTimer(corrupt=[foreign])
        reason = f"echo_mismatch:ordinal={foreign},index={foreign},num_generation_tokens=2!=3"

    _, _, artifact = _gpu_run(tiny_model_config, tmp_path, timer=timer)

    assert (artifact["status"], artifact["valid"]) == ("complete", True)
    assert (artifact["gpu_timing"]["status"], artifact["gpu_timing"]["reason"]) == ("invalid", reason)
    assert '"gpu_time"' not in (tmp_path / "benchmark.json").read_text()
    _merge_accepts(artifact, tmp_path)


@needs_iteration_records
@pytest.mark.parametrize("fault", ["never_ready", "drop"])
def test_a_run_that_requires_gpu_timing_fails_when_it_turns_invalid(tiny_model_config, tmp_path, fault):
    import json

    faulty = _measured_step_indices(tiny_model_config, tmp_path)[1][0]
    if fault == "never_ready":
        timer = _FakeWorkerTimer(ready_after=lambda index: 0 if index < faulty else 10**9)
        failure = f"gpu_timing_invalid:flush_steps_exhausted:ordinal={faulty}"
    else:
        timer = _FakeWorkerTimer(drop=[faulty])
        failure = f"gpu_timing_invalid:iteration_index_gap:expected={faulty},got={faulty + 1}"
    output_path = tmp_path / "benchmark.json"
    scheduler = _real_scheduler(tiny_model_config, output_path, timing_source="cuda-event")
    engine = _FakeEngineCore(scheduler, timer)

    with pytest.raises(RuntimeError, match=failure):
        engine.run()

    assert scheduler._bench_active is False
    artifact = json.loads(output_path.read_text())
    assert artifact["status"] == "failed"
    assert artifact["error"].startswith(failure)
    assert (artifact["gpu_timing"]["requested"], artifact["gpu_timing"]["status"]) == ("cuda-event", "invalid")
    assert '"gpu_time"' not in output_path.read_text()


@needs_iteration_records
def test_the_wait_for_records_is_bounded_in_time(tiny_model_config, tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler_module, "_GPU_FLUSH_TIME_LIMIT_S", 0.0)
    timer = _FakeWorkerTimer(ready_after=lambda index: 1)

    _, engine, artifact = _gpu_run(tiny_model_config, tmp_path, timer=timer)

    assert (artifact["status"], artifact["valid"]) == ("complete", True)
    assert artifact["gpu_timing"]["status"] == "invalid"
    assert artifact["gpu_timing"]["reason"].startswith("flush_time_limit:ordinal=")
    assert len(engine.flush_steps()) == 1


@needs_iteration_records
def test_flush_steps_take_nothing_from_the_point_deadline(tiny_model_config, tmp_path):
    """A point whose records need longer than the point deadline is still a measured point."""

    def slow_flush(engine):
        if engine.scheduler._bench_gpu_wait is not None:
            time.sleep(0.03)

    output_path = tmp_path / "benchmark.json"
    scheduler = _real_scheduler(tiny_model_config, output_path)
    # The deadline of a point's measured steps; every wait below outlasts it.
    scheduler._bench_point_result_timeout_seconds = 0.02
    engine = _FakeEngineCore(scheduler, _FakeWorkerTimer(ready_after=lambda index: 2), each_pass=slow_flush)

    engine.run()

    import json

    artifact = json.loads(output_path.read_text())
    assert artifact["coverage"] == {"expected_points": 4, "completed_points": 4, "skipped_points": 0}
    assert artifact["gpu_timing"]["status"] == "complete"
    assert artifact["gpu_timing_diagnostics"]["flush"]["steps_per_point"] == {"2": 4}


_STOP_AT = {
    "warmup": lambda s: s._bench_phase is _BenchPhase.WARMUP and bool(s._bench_active_req_ids),
    "prefill_point": lambda s: (
        s._bench_gpu_wait is None
        and s._bench_current_point is not None
        and s._bench_current_point.point_type == "prefill"
        and bool(s._bench_active_req_ids)
    ),
    "decode_point": lambda s: (
        s._bench_gpu_wait is None
        and s._bench_current_point is not None
        and s._bench_current_point.point_type == "decode"
        and len(s._bench_current_fpms) == 1
    ),
    "second_decode_point": lambda s: (
        s._bench_current_point is not None
        and s._bench_current_point.point_type == "decode"
        and len(s._bench_results) == 3
    ),
    "flush_wait": lambda s: s._bench_gpu_wait is not None,
}


@needs_iteration_records
@pytest.mark.parametrize(
    ("stop_at", "timing_source", "batch_queue"),
    [
        ("warmup", "auto", True),
        ("prefill_point", "auto", True),
        ("decode_point", "auto", True),
        ("second_decode_point", "auto", True),
        ("flush_wait", "auto", True),
        ("flush_wait", "cuda-event", True),
        ("decode_point", "host", True),
        ("decode_point", "auto", False),
        ("flush_wait", "auto", False),
    ],
)
def test_an_engine_shutdown_during_the_sweep_ends_the_benchmark_at_once(
    tiny_model_config, tmp_path, stop_at, timing_source, batch_queue
):
    """EngineCore under vLLM's own shutdown handling (``EngineCoreProc._handle_shutdown`` and ``has_work``, called
    on a stand-in for the engine). The signal is what vLLM's handler of SIGTERM and SIGINT does: it sets the
    state that the loop reads before its next pass."""
    import json

    from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState

    output_path = tmp_path / "benchmark.json"
    scheduler = _real_scheduler(
        tiny_model_config, output_path, timing_source=timing_source, async_scheduling=batch_queue
    )
    engine = _FakeEngineCore(scheduler, _FakeWorkerTimer(ready_after=lambda index: 1), batch_queue=batch_queue)
    aborted = []
    loop = SimpleNamespace(
        vllm_config=scheduler.vllm_config,
        scheduler=scheduler,
        shutdown_state=EngineShutdownState.RUNNING,
        engines_running=False,
        # The queue of steps in flight, which the FAKE engine changes in place.
        batch_queue=engine.queue,
        _send_abort_outputs=aborted.append,
    )
    loop.has_work = lambda: EngineCoreProc.has_work(loop)
    assert scheduler.vllm_config.shutdown_timeout == 0  # vLLM's default: a shutdown aborts and does not drain
    at_stop = {}

    # EngineCoreProc.run_busy_loop: ``while self._handle_shutdown(): <one pass>``.
    while EngineCoreProc._handle_shutdown(loop):
        assert engine.passes < 5000, "EngineCore did not leave its loop"
        if not at_stop:
            assert scheduler._bench_active, "the benchmark ended before the stop"
            if _STOP_AT[stop_at](scheduler):
                loop.shutdown_state = EngineShutdownState.REQUESTED
                at_stop.update(passes=engine.passes, steps=len(engine.steps), results=len(scheduler._bench_results))
                continue
        engine.run_pass()

    assert loop.shutdown_state is EngineShutdownState.SHUTTING_DOWN
    # The benchmark ended in the pass of the stop: not one more model step, and the loop left once the steps in
    # flight had handed their outputs back.
    assert scheduler._bench_active is False
    assert len(engine.steps) == at_stop["steps"]
    assert engine.passes - at_stop["passes"] <= engine.queue_depth + 1
    assert scheduler.requests == {} and not engine.queue
    assert AsyncScheduler.has_requests(scheduler) is False
    # vLLM's shutdown handler ran once. The benchmark retired its own requests before the parent's
    # ``finish_requests`` ran, so the handler was handed none and sends no abort output for them.
    assert aborted == [[]]
    artifact = json.loads(output_path.read_text())
    assert (artifact["status"], artifact["valid"], artifact["usable"]) == ("failed", False, False)
    assert artifact["error"] == "engine_shutdown: the engine finished every request during the benchmark"
    # The points saved before the stop are kept; the open one is not among them.
    assert len(artifact["results"]) == at_stop["results"] < 4
    assert artifact["coverage"]["expected_points"] == 4


@needs_iteration_records
@pytest.mark.parametrize("late", [0, 1], ids=["end_event_done_at_its_own_reply", "end_event_one_reply_late"])
def test_vllms_own_timer_hands_a_record_out_as_the_fake_timer_does(monkeypatch, late):
    """The delivery rule that the runtime's docstrings state and the FAKE timer follows, on vLLM's own
    ``IterationTimer`` and its two decorators, where only the CUDA event is a FAKE: a step's record is in the
    step's own output when its end event has completed by then, and otherwise in a later reply."""
    from vllm.v1.core.sched.output import IterationDetails
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
    from vllm.v1.worker import iteration_timing

    class FakeEvent:
        """FAKE of ``torch.Event``: ``query()`` answers False ``pending`` times, then True."""

        def __init__(self, pending: int) -> None:
            self.pending = pending

        def query(self) -> bool:
            if self.pending:
                self.pending -= 1
                return False
            return True

        def elapsed_time(self, end) -> float:
            return 1.25

    events = []

    def record_event():
        # The events of an iteration: its start event, complete at once, then its end event.
        events.append(FakeEvent(late if len(events) % 2 else 0))
        return events[-1]

    monkeypatch.setattr(iteration_timing, "_record_event", record_event)

    class Deferred(AsyncModelRunnerOutput):
        def get_output(self):
            return ModelRunnerOutput(req_ids=[])

        def get_kv_connector_output(self):
            return None

    class Worker:
        def __init__(self) -> None:
            self.iteration_timer = iteration_timing.IterationTimer()

        @iteration_timing.start_iteration_timing
        def execute_model(self, scheduler_output):
            return None

        @iteration_timing.finish_iteration_timing
        def sample_tokens(self, grammar_output):
            return Deferred()

    worker, fake = Worker(), _FakeWorkerTimer(ready_after=lambda index: late)
    tracker = scheduler_module.bench_timing.IterationTracker(allow_dummy=False)
    with_own_reply, fake_with_own_reply = [], []
    for _ in range(3):
        details = IterationDetails(num_decode_requests=1, num_decode_tokens=1)
        tracker.issue(details)
        worker.execute_model(SimpleNamespace(iteration_details=details))
        records = worker.sample_tokens(None).get_output().iteration_records
        with_own_reply.append([record.iteration_index for record in records])
        tracker.complete(records)
        fake.finish(details)
        fake_with_own_reply.append([record.iteration_index for record in fake.take_ready()])

    if late:
        assert with_own_reply == [[], [0], [1]]
        assert (tracker.delivery_lags(), tracker.pending()) == ({1: 2}, 1)
    else:
        assert with_own_reply == [[0], [1], [2]]
        assert (tracker.delivery_lags(), tracker.pending()) == ({0: 3}, 0)
    assert fake_with_own_reply == with_own_reply
    assert tracker.valid


def _gpu_wait_stub(dp_size: int, tracker):
    """A scheduler stub with one recorded sample of an open point, whose step the tracker knows as ordinal 0."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_dp_size = dp_size
    stub._bench_gpu = tracker
    stub._bench_gpu_decision = scheduler_module.bench_timing.TimingDecision(requested="auto", enabled=True)
    stub._bench_gpu_flush_steps = {}
    stub._bench_current_point = BenchmarkPoint(point_type="prefill", benchmark_id=1)
    stub._bench_current_fpms = [{scheduler_module._GPU_ORDINAL_KEY: 0}]
    stub._bench_block_hasher = None
    stub._bench_vocab_size = 1000
    stub.requests = {}
    stub.add_request = lambda request: stub.requests.__setitem__(request.request_id, request)
    stub._bench_finish_requests = lambda req_ids: [stub.requests.pop(req_id) for req_id in req_ids]
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_save_current_point = MagicMock()
    stub._bench_transition_to_timeout_done = MagicMock(return_value=False)
    stub._bench_drain_pending = False
    return stub


def _details(tokens: int = 1):
    return SimpleNamespace(
        num_ctx_requests=1,
        num_ctx_tokens=tokens,
        num_generation_requests=0,
        num_generation_tokens=0,
        num_encoder_inputs=0,
        num_encoder_output_tokens=0,
        scheduled_workload=None,
    )


def _record(index: int, tokens: int = 1):
    return SimpleNamespace(iteration_index=index, is_dummy=False, elapsed_ms=2.0, **vars(_details(tokens)))


def _issued_tracker(*, allow_dummy: bool, settled: bool):
    tracker = scheduler_module.bench_timing.IterationTracker(allow_dummy=allow_dummy)
    tracker.issue(_details())
    tracker.complete([_record(0)] if settled else [])
    return tracker


def test_one_rank_does_not_wait_for_records_it_has():
    stub = _gpu_wait_stub(1, _issued_tracker(allow_dummy=False, settled=True))

    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is False
    assert stub._bench_gpu_wait is None
    assert stub.requests == {}


def test_one_rank_waits_with_one_flush_request_for_a_record_it_lacks():
    stub = _gpu_wait_stub(1, _issued_tracker(allow_dummy=False, settled=False))

    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is True

    # The point's own requests were retired first; the flush request is a one-token prompt for one token.
    stub._bench_cleanup_requests.assert_called_once_with()
    (request,) = stub.requests.values()
    assert request.request_id == "__bench_flush_0"
    assert (request.num_prompt_tokens, request.max_tokens) == (1, 1)
    assert stub._bench_gpu_wait.flush_request_ids == ["__bench_flush_0"]


@pytest.mark.parametrize("content_mode", ["", "sharegpt", "sharegpt_chain"])
@pytest.mark.parametrize(("vocab_size", "token"), [(1000, 1), (0, 0)], ids=["known_vocabulary", "unknown_vocabulary"])
def test_a_flush_prompt_is_built_by_no_content_mode(monkeypatch, content_mode, vocab_size, token):
    """Under a dataset content mode a synthetic prompt costs a tokenizer pass or a cached chain per salt, and
    the time limit of the wait already runs when the flush request is built."""
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", content_mode)
    stub = _gpu_wait_stub(1, _issued_tracker(allow_dummy=False, settled=False))
    stub._bench_vocab_size = vocab_size

    def forbidden(*args, **kwargs):
        raise AssertionError("a flush prompt must not come from the content mode")

    for name in (
        "_bench_synthetic_token_ids",
        "_bench_content_pool_ids",
        "_kvwarm_chain_token_ids",
        "_kvwarm_load_texts",
        "_kvwarm_tokenizer",
    ):
        setattr(stub, name, forbidden)

    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is True

    (request,) = stub.requests.values()
    assert list(request.prompt_token_ids) == [token]
    # Nothing of the dataset modes was loaded or cached for it.
    assert not hasattr(stub, "_bench_prefill_pool")
    assert not getattr(stub, "_kvwarm_token_cache", None)


@pytest.mark.parametrize(
    "why",
    ["no_tracker", "invalid_tracker", "eager_warmup_replica", "no_sample", "sample_without_ordinal", "no_point"],
)
def test_nothing_waits_where_there_is_nothing_to_wait_for(why):
    stub = _gpu_wait_stub(1, _issued_tracker(allow_dummy=False, settled=False))
    if why == "no_tracker":
        stub._bench_gpu = None
    elif why == "invalid_tracker":
        stub._bench_gpu.invalidate("iteration_index_gap:expected=1,got=3")
    elif why == "eager_warmup_replica":
        stub._bench_current_point = BenchmarkPoint(
            point_type="prefill", benchmark_id=1, sample_reasons=[scheduler_module.EAGER_WARMUP_REASON]
        )
    elif why == "no_sample":
        stub._bench_current_fpms = []
    elif why == "sample_without_ordinal":
        stub._bench_current_fpms = [{}]
    else:
        stub._bench_current_point = None

    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is False
    assert stub.requests == {}
    stub._bench_cleanup_requests.assert_not_called()


@pytest.mark.parametrize("state", ["settled", "locally_invalid"])
def test_an_attention_dp_rank_takes_the_flush_step_of_its_peers_whatever_its_own_records_say(state):
    """A forward pass is a collective of all ranks: a rank that skipped the flush step would leave the others
    waiting for it, and a rank that proceeded to the result exchange would wait for them."""
    stub = _gpu_wait_stub(2, _issued_tracker(allow_dummy=True, settled=state == "settled"))
    if state == "locally_invalid":
        stub._bench_gpu.invalidate("echo_mismatch:ordinal=0,index=0,num_ctx_tokens=1!=2")

    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is True
    assert list(stub.requests) == ["__bench_flush_0"]

    # While the flush request is alive the pass is left to the parent's schedule(), which runs it.
    VllmBenchScheduler._bench_gpu_wait_step(stub)
    stub._bench_save_current_point.assert_not_called()
    assert list(stub.requests) == ["__bench_flush_0"]

    # Its output has come back: the point is saved in this pass, on every rank.
    stub._bench_gpu.issue(_details())
    stub._bench_gpu.complete([])
    stub.requests.clear()
    VllmBenchScheduler._bench_gpu_wait_step(stub)
    stub._bench_save_current_point.assert_called_once_with()
    assert stub._bench_gpu_wait is None
    assert stub._bench_drain_pending is True
    assert stub._bench_gpu.valid is (state == "settled")
    # Exactly one flush step, never a second one.
    assert stub._bench_gpu_flush_steps == {1: 1}


def test_an_attention_dp_rank_gives_up_after_its_one_flush_step():
    stub = _gpu_wait_stub(2, _issued_tracker(allow_dummy=True, settled=False))

    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is True
    stub._bench_gpu.issue(_details())
    stub._bench_gpu.complete([])
    stub.requests.clear()
    VllmBenchScheduler._bench_gpu_wait_step(stub)

    assert stub._bench_gpu.invalid_reason == "flush_steps_exhausted:ordinal=0,flush_steps=1"
    stub._bench_save_current_point.assert_called_once_with()
    assert stub.requests == {}


@pytest.mark.parametrize("fpms", [[], [{}]], ids=["no_sample", "sample_without_ordinal"])
def test_an_attention_dp_rank_without_a_sample_takes_the_flush_step_of_its_peers(fpms):
    """A rank that recorded nothing before the point deadline: its peers take a flush step for their samples,
    and a rank that went to the result exchange instead would leave them waiting in that forward pass."""
    stub = _gpu_wait_stub(2, _issued_tracker(allow_dummy=True, settled=True))
    stub._bench_current_fpms = fpms

    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is True
    stub._bench_cleanup_requests.assert_called_once_with()
    assert list(stub.requests) == ["__bench_flush_0"]

    VllmBenchScheduler._bench_gpu_wait_step(stub)
    stub._bench_save_current_point.assert_not_called()

    # The flush step's output has come back: this rank joins the result exchange in the pass of its peers.
    stub._bench_gpu.issue(_details())
    stub._bench_gpu.complete([])
    stub.requests.clear()
    VllmBenchScheduler._bench_gpu_wait_step(stub)
    stub._bench_save_current_point.assert_called_once_with()
    # A rank without a sample has no record to miss.
    assert stub._bench_gpu.valid
    assert stub._bench_gpu_flush_steps == {1: 1}


@pytest.mark.parametrize("settled", [True, False], ids=["records_there", "record_missing"])
def test_an_attention_dp_rank_does_not_leave_its_wait_by_its_own_clock(settled):
    """The ranks leave a wait in the same scheduler pass. A rank whose clock is past the time limit while its
    flush step is in flight stays; the limit only makes its own GPU timing invalid, which the group then
    learns through the result exchange."""
    stub = _gpu_wait_stub(2, _issued_tracker(allow_dummy=True, settled=settled))
    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is True
    # This rank's clock says the wait is ten seconds old.
    stub._bench_gpu_wait.started -= 10.0
    stub._bench_gpu_wait.budget._started -= 10.0

    VllmBenchScheduler._bench_gpu_wait_step(stub)

    stub._bench_save_current_point.assert_not_called()
    assert stub._bench_gpu_wait is not None
    assert list(stub.requests) == ["__bench_flush_0"]
    assert stub._bench_gpu.invalid_reason == (None if settled else "flush_time_limit:ordinal=0,limit_s=4")

    # It leaves in the pass after the flush step's output, as its peers do.
    stub._bench_gpu.issue(_details())
    stub._bench_gpu.complete([])
    stub.requests.clear()
    VllmBenchScheduler._bench_gpu_wait_step(stub)
    stub._bench_save_current_point.assert_called_once_with()
    assert stub._bench_gpu_wait is None


def test_an_attention_dp_rank_leaves_a_wait_whose_flush_step_never_runs_after_a_number_of_passes():
    """What bounds the wait of a rank whose flush request is never scheduled is a pass count, the same on every
    rank, and no clock."""
    stub = _gpu_wait_stub(2, _issued_tracker(allow_dummy=True, settled=False))
    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is True

    for _ in range(scheduler_module._GPU_FLUSH_MAX_WAIT_PASSES):
        VllmBenchScheduler._bench_gpu_wait_step(stub)
    stub._bench_save_current_point.assert_not_called()
    assert stub._bench_gpu.valid

    VllmBenchScheduler._bench_gpu_wait_step(stub)
    stub._bench_save_current_point.assert_called_once_with()
    assert stub._bench_gpu.invalid_reason == "flush_step_without_output"
    # The flush request that never ran is retired with the wait.
    assert stub.requests == {}
    assert stub._bench_gpu_wait is None


@pytest.mark.parametrize("gave_up", [False, True], ids=["records_there", "gave_up"])
def test_one_rank_ends_its_wait_only_after_the_steps_in_flight(monkeypatch, gave_up):
    """A step that was issued and has not handed its output back would land in the next point."""
    stub = _gpu_wait_stub(1, _issued_tracker(allow_dummy=False, settled=False))
    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is True
    # The flush step is issued and still in the engine's batch queue.
    stub._bench_gpu.issue(_details())
    if gave_up:
        stub._bench_gpu_wait.budget._started -= 10.0
    else:
        # The record of the measured step arrives meanwhile, as with a dummy batch or the stats object.
        stub._bench_gpu.ingest([_record(0)])

    VllmBenchScheduler._bench_gpu_wait_step(stub)

    stub._bench_save_current_point.assert_not_called()
    assert stub._bench_gpu_wait is not None
    assert stub._bench_gpu.valid is not gave_up

    # Its output has come back: now the wait is over and the point is saved.
    stub._bench_gpu.complete([])
    stub.requests.clear()
    VllmBenchScheduler._bench_gpu_wait_step(stub)
    stub._bench_save_current_point.assert_called_once_with()
    assert stub._bench_gpu_wait is None
    assert stub._bench_drain_pending is True


def test_one_rank_retires_a_flush_request_that_never_ran_once_its_records_are_there():
    stub = _gpu_wait_stub(1, _issued_tracker(allow_dummy=False, settled=False))
    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is True
    stub._bench_gpu.ingest([_record(0)])

    VllmBenchScheduler._bench_gpu_wait_step(stub)

    # No step is in flight: nothing to wait for, and the request that the parent never scheduled is retired.
    stub._bench_save_current_point.assert_called_once_with()
    assert stub.requests == {}
    assert stub._bench_gpu.valid


def test_no_attention_dp_rank_waits_once_the_group_knows_gpu_timing_is_invalid():
    stub = _gpu_wait_stub(2, _issued_tracker(allow_dummy=True, settled=False))

    VllmBenchScheduler._bench_gpu_peer_invalid(stub, "rank 1: iteration_index_gap:expected=2,got=4")

    assert stub._bench_gpu.invalid_reason == "rank 1: iteration_index_gap:expected=2,got=4"
    assert VllmBenchScheduler._bench_gpu_begin_wait(stub) is False
    assert stub.requests == {}


def test_a_rank_reports_its_own_invalid_reason_to_the_group_not_one_it_took_over():
    took_over = _gpu_wait_stub(2, _issued_tracker(allow_dummy=True, settled=True))
    VllmBenchScheduler._bench_gpu_peer_invalid(took_over, "rank 1: iteration_index_gap:expected=2,got=4")
    assert VllmBenchScheduler._bench_gpu_invalid_reason(took_over) == "rank 1: iteration_index_gap:expected=2,got=4"
    assert VllmBenchScheduler._bench_gpu_own_invalid_reason(took_over) is None

    own = _gpu_wait_stub(2, _issued_tracker(allow_dummy=True, settled=True))
    own._bench_gpu.invalidate("iteration_index_gap:expected=2,got=4")
    VllmBenchScheduler._bench_gpu_peer_invalid(own, "rank 1: iteration_index_gap:expected=2,got=4")
    assert VllmBenchScheduler._bench_gpu_own_invalid_reason(own) == "iteration_index_gap:expected=2,got=4"


def test_the_group_view_fails_a_rank_that_requires_gpu_timing():
    stub = _gpu_wait_stub(2, _issued_tracker(allow_dummy=True, settled=True))
    stub._bench_gpu_decision = scheduler_module.bench_timing.TimingDecision(requested="cuda-event", enabled=True)

    with pytest.raises(RuntimeError, match="gpu_timing_invalid:rank 1: iteration_index_gap:expected=2,got=4"):
        VllmBenchScheduler._bench_gpu_peer_invalid(stub, "rank 1: iteration_index_gap:expected=2,got=4")

    # A rank whose own timing is fine and whose group is fine takes nothing from the call.
    healthy = _gpu_wait_stub(2, _issued_tracker(allow_dummy=True, settled=True))
    VllmBenchScheduler._bench_gpu_peer_invalid(healthy, None)
    assert healthy._bench_gpu.valid and healthy._bench_gpu_group_invalid is False


def test_a_rank_gives_gpu_timing_up_when_the_common_capacity_says_a_rank_of_its_group_has_none(caplog):
    """What a rank does with the common envelope of the capacity exchange, before its first step."""
    bench_timing = scheduler_module.bench_timing
    common = _benchmark_capacity()
    enabled = bench_timing.TimingDecision(requested="auto", enabled=True)

    def with_gpu_timing():
        # As after ``_bench_init``: a tracker that has seen no step.
        stub = _gpu_wait_stub(2, bench_timing.IterationTracker(allow_dummy=True))
        stub._bench_results = []
        return stub

    def follow(stub, **gpu_timing):
        VllmBenchScheduler._bench_gpu_follow_group(stub, dataclasses.replace(common, **gpu_timing))
        return stub

    # A common envelope that does not say (every rank's report is without the field), and one that says yes.
    for said in (None, True):
        kept = follow(with_gpu_timing(), gpu_timing_enabled=said)
        assert kept._bench_gpu.valid and kept._bench_gpu_decision == enabled
    # A rank without GPU timing has nothing to give up, and keeps its own reason.
    own = bench_timing.TimingDecision(requested="auto", enabled=False, reason="gate:device_type")
    host_clock = _gpu_wait_stub(2, None)
    host_clock._bench_gpu_decision = own
    follow(host_clock, gpu_timing_enabled=False, gpu_timing_off_rank=0)
    assert host_clock._bench_gpu is None and host_clock._bench_gpu_decision == own

    # One rank of the group has none: this rank is now a rank that never timed on the GPU, and says who is why.
    with caplog.at_level(logging.WARNING):
        gave_up = follow(with_gpu_timing(), gpu_timing_enabled=False, gpu_timing_off_rank=1)
    assert "GPU iteration timing is given up for this run (rank 1: gpu_timing_unavailable)" in caplog.text
    given_up = bench_timing.TimingDecision(requested="auto", enabled=False, reason="rank 1: gpu_timing_unavailable")
    assert gave_up._bench_gpu is None
    assert gave_up._bench_gpu_decision == given_up
    # It holds no invalid state, of its own or of the group, and reports none.
    assert VllmBenchScheduler._bench_gpu_invalid_reason(gave_up) is None
    assert VllmBenchScheduler._bench_gpu_own_invalid_reason(gave_up) is None
    assert (gave_up._bench_gpu_group_invalid, gave_up._bench_gpu_invalid_from_group) == (False, False)
    # It takes no flush step.
    assert VllmBenchScheduler._bench_gpu_begin_wait(gave_up) is False
    assert gave_up.requests == {} and gave_up._bench_gpu_wait is None
    # No sample gets a GPU field.
    fpm = {scheduler_module._GPU_ORDINAL_KEY: None, "wall_time": 0.01, "benchmark_sample": {"forward_index": 3}}
    assert VllmBenchScheduler._bench_gpu_take_sample_times(gave_up, [fpm]) is None
    assert fpm == {"wall_time": 0.01, "benchmark_sample": {"forward_index": 3}}
    # The result file says "unavailable" and holds no diagnostics of a tracker.
    entries = VllmBenchScheduler._bench_gpu_finish(gave_up, [{"wall_time": 0.01}])
    assert list(entries) == ["top_level"] and list(entries["top_level"]) == ["gpu_timing"]
    block = entries["top_level"]["gpu_timing"]
    assert (block["requested"], block["status"], block["reason"]) == ("auto", "unavailable", given_up.reason)
    # A group view of invalid GPU timing that arrived later would change nothing: no rank of the group times.
    VllmBenchScheduler._bench_gpu_peer_invalid(gave_up, "rank 1: iteration_index_gap:expected=2,got=4")
    VllmBenchScheduler._bench_gpu_check(gave_up)
    assert gave_up._bench_gpu is None and gave_up._bench_gpu_decision == given_up
    assert gave_up._bench_gpu_group_invalid is False

    # A common envelope that names no rank.
    unnamed = follow(with_gpu_timing(), gpu_timing_enabled=False)
    assert unnamed._bench_gpu is None
    assert unnamed._bench_gpu_decision.reason == "a peer rank: gpu_timing_unavailable"

    # A rank that requires GPU timing fails. Rank 0 refuses such a group in the exchange; this is what stands
    # behind that refusal.
    required = with_gpu_timing()
    required._bench_gpu_decision = bench_timing.TimingDecision(requested="cuda-event", enabled=True)
    with pytest.raises(RuntimeError, match="^gpu_timing_unavailable:rank 1: gpu_timing_unavailable$"):
        follow(required, gpu_timing_enabled=False, gpu_timing_off_rank=1)
    # What a failed result file written after that says.
    failed = VllmBenchScheduler._bench_gpu_finish(required, [])["top_level"]
    assert list(failed) == ["gpu_timing"]
    assert (failed["gpu_timing"]["status"], failed["gpu_timing"]["reason"]) == (
        "unavailable",
        "rank 1: gpu_timing_unavailable",
    )


def test_no_sample_is_recorded_while_a_point_waits_for_its_records():
    stub = _gpu_wait_stub(1, _issued_tracker(allow_dummy=False, settled=False))
    scheduled = SimpleNamespace(num_prefill_requests=1, num_decode_requests=0)
    assert VllmBenchScheduler._bench_should_record_scheduled(stub, scheduled) is True

    VllmBenchScheduler._bench_gpu_begin_wait(stub)

    assert VllmBenchScheduler._bench_should_record_scheduled(stub, scheduled) is False
    flush_step = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="__bench_flush_0")])
    measured_step = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="__bench_7")])
    assert VllmBenchScheduler._bench_gpu_is_flush_step(stub, flush_step) is True
    assert VllmBenchScheduler._bench_gpu_is_flush_step(stub, measured_step) is False


def test_a_flush_step_takes_no_schedule_stamp(monkeypatch):
    stub, output = _parent_step_stub(monkeypatch, tokens=1)
    stub._bench_gpu = scheduler_module.bench_timing.IterationTracker(allow_dummy=False)
    output.iteration_details = _details()
    output.scheduled_new_reqs = [SimpleNamespace(req_id="__bench_flush_0")]

    assert VllmBenchScheduler.schedule(stub) is output

    # The tracker counts the step; the queue of schedule stamps, which pairs measured steps with outputs, not.
    assert stub._bench_gpu.issued_steps == 1
    assert not stub._schedule_times

    output.scheduled_new_reqs = [SimpleNamespace(req_id="__bench_7")]
    assert VllmBenchScheduler.schedule(stub) is output
    assert list(stub._schedule_times) == [5.0]


def test_a_late_flush_output_is_no_sample_and_takes_no_stamp_and_no_forward_index(monkeypatch):
    """The output of a flush step that comes back while the next prefill point is open, as a deeper batch
    queue can deliver it: whenever it arrives, a flush step is not a step of the sweep."""
    point = BenchmarkPoint("prefill", benchmark_id=8, batch_size=2, total_prefill_tokens=64)
    stub = _benchmark_save_stub(point, [])
    stub._bench_active = True
    stub._bench_gpu = scheduler_module.bench_timing.IterationTracker(allow_dummy=False)
    stub._bench_forward_index = 12
    stub._bench_observe_warmup = MagicMock()
    # The stamp of the open point's own step, taken when it left schedule().
    stub._schedule_times = deque([19.0])
    stub._last_update_time = 0.0
    stub._compute_queued = MagicMock(return_value=None)
    stub._cleanup_finished = MagicMock()
    monkeypatch.setattr(scheduler_module.AsyncScheduler, "update_from_output", lambda *_: "parent-result")
    monkeypatch.setattr(scheduler_module.time, "monotonic", MagicMock(return_value=20.0))
    # Issued in this order: the flush step of the point before, then the open point's step.
    stub._bench_gpu.issue(_details())
    stub._bench_gpu.issue(_details(64))

    flush_output = SimpleNamespace(
        total_num_scheduled_tokens=1, scheduled_new_reqs=[SimpleNamespace(req_id="__bench_flush_3")]
    )
    stub._extract_scheduled = MagicMock(
        return_value=scheduler_module.ScheduledRequestMetrics(num_prefill_requests=1, sum_prefill_tokens=1)
    )
    result = VllmBenchScheduler.update_from_output(stub, flush_output, SimpleNamespace(iteration_records=[]))

    assert result == "parent-result"
    assert stub._bench_current_fpms == []
    assert list(stub._schedule_times) == [19.0]
    assert stub._bench_forward_index == 12
    stub._bench_observe_warmup.assert_not_called()
    # The tracker saw the output, as it sees that of every non-empty step.
    assert stub._bench_gpu.completed_steps == 1

    point_output = SimpleNamespace(
        total_num_scheduled_tokens=64,
        scheduled_new_reqs=[SimpleNamespace(req_id="__bench_41"), SimpleNamespace(req_id="__bench_42")],
    )
    stub._extract_scheduled = MagicMock(
        return_value=scheduler_module.ScheduledRequestMetrics(num_prefill_requests=2, sum_prefill_tokens=64)
    )
    VllmBenchScheduler.update_from_output(stub, point_output, SimpleNamespace(iteration_records=[]))

    # The point's one sample is its own step, timed from its own stamp.
    (fpm,) = stub._bench_current_fpms
    assert fpm["scheduled_requests"]["sum_prefill_tokens"] == 64
    assert fpm["benchmark_sample"]["forward_index"] == 12
    assert fpm["benchmark_sample"]["timing"] == {
        "basis": "schedule_to_output",
        "start_monotonic": 19.0,
        "end_monotonic": 20.0,
    }
    assert fpm["wall_time"] == 1.0
    assert fpm[scheduler_module._GPU_ORDINAL_KEY] == 1
    stub._bench_observe_warmup.assert_called_once()


def _gpu_sync_pair():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    return tuple(
        scheduler_module._BenchmarkSynchronizer(
            dp_rank=rank, dp_size=2, master_ip="unused", port=0, timeout=1, endpoint=endpoint
        )
        for rank in (0, 1)
    )


@pytest.mark.parametrize(
    ("reasons", "group_view"),
    [
        ((None, None), None),
        ((None, "iteration_index_gap:expected=3,got=5"), "rank 1: iteration_index_gap:expected=3,got=5"),
        (("flush_steps_exhausted:ordinal=7", None), "rank 0: flush_steps_exhausted:ordinal=7"),
        (("first", "second"), "rank 0: first"),
    ],
)
def test_benchmark_synchronizer_gives_every_rank_one_view_of_gpu_timing(reasons, group_view):
    rank0, rank1 = _gpu_sync_pair()
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    follower = {}

    def run_follower():
        rank1.synchronize(point)
        follower["group"] = rank1.collect_result(
            point, [{"counter_id": 1, "dp_rank": 1}], gpu_timing_invalid=reasons[1]
        )
        follower["cleanup"] = rank1.synchronize_cleanup(reasons[1])

    thread = threading.Thread(target=run_follower)
    thread.start()
    try:
        rank0.synchronize(point)
        group = rank0.collect_result(point, [{"counter_id": 1, "dp_rank": 0}], gpu_timing_invalid=reasons[0])
        cleanup = rank0.synchronize_cleanup(reasons[0])
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert group.gpu_timing_invalid == follower["group"].gpu_timing_invalid == group_view
        assert cleanup == follower["cleanup"] == group_view
        assert group.rank_results == follower["group"].rank_results
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_rejects_a_malformed_gpu_timing_state():
    rank0, rank1 = _gpu_sync_pair()
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    errors = {}

    def run_follower():
        rank1.synchronize(point)
        try:
            rank1.collect_result(point, [{"counter_id": 1, "dp_rank": 1}], gpu_timing_invalid=7)
        except RuntimeError as error:
            errors["follower"] = str(error)

    thread = threading.Thread(target=run_follower)
    thread.start()
    try:
        rank0.synchronize(point)
        with pytest.raises(RuntimeError, match="rank 1 result has an invalid GPU timing state"):
            rank0.collect_result(point, [{"counter_id": 1, "dp_rank": 0}])
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert "invalid GPU timing state" in errors["follower"]
    finally:
        rank1.close()
        rank0.close()


# ---------------------------------------------------------------------------
# GPU iteration timing under attention DP: real schedulers, FAKE engine loops, collective forward passes
# ---------------------------------------------------------------------------
#
# Each rank runs its scheduler in its own thread, behind a FAKE of vLLM 0.35.0's
# ``DPEngineCoreProc.run_busy_loop``: a pass that executes no step runs a dummy batch while the wave lasts, and
# every 16th pass the ranks all-reduce whether one of them has unfinished requests. A forward pass, real or
# dummy, is a collective: the k-th of one rank completes only together with the k-th of every other. A rank that
# waits in the synchronizer while a peer needs a forward pass therefore breaks the barrier, and the test fails
# instead of hanging. Most tests run two ranks; the harness takes as many as it is given timers.

# The four engines of an attention-DP rank: where the engine thread waits for the worker, and how it schedules.
# The collector renders ``mp`` cells: decode with async scheduling, prefill without.
_DP_ENGINES = [("mp", True), ("uni", True), ("mp", False), ("uni", False)]
_DP_ENGINE_IDS = ["mp_async", "uni_async", "mp_sync", "uni_sync"]


class _Collective:
    def __init__(self, ranks: int = 2, timeout: float = 5.0) -> None:
        self.barrier = threading.Barrier(ranks, timeout=timeout)

    def join(self) -> None:
        self.barrier.wait()


class _PeerRankGone(RuntimeError):
    """The FAKE engine of a rank stops because the engine of its peer ended with an error."""


class _FakeDpEngineCore(threading.Thread):
    """FAKE of one attention-DP rank: the engine loop and a worker with a timer.

    The loop is ``DPEngineCoreProc.run_busy_loop`` around ``EngineCore.step_with_batch_queue`` (``batch_queue``,
    with the queue of the scheduler's config) or ``EngineCore.step``. The worker is a thread of its own that runs
    what the engine submits in the order it was submitted, as vLLM's worker does. ``executor`` says where the
    engine thread waits for it: ``"uni"`` where it submits a step, because ``UniProcExecutor`` runs every call in
    the engine thread, and ``"mp"`` where it takes the reply, as with ``MultiprocExecutor``. A dummy batch is a
    blocking call with both.
    """

    def __init__(self, scheduler, timer, forward, all_reduce, shared, rank, *, batch_queue=True, executor="mp"):
        from concurrent.futures import ThreadPoolExecutor

        super().__init__(daemon=True)
        self.scheduler = scheduler
        self.timer = timer
        self.forward = forward
        self.all_reduce = all_reduce
        self.shared = shared
        self.rank = rank
        self.batch_queue = batch_queue
        self.queue_depth = scheduler.vllm_config.max_concurrent_batches
        self.executor = executor
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"fake-dp-worker-{rank}")
        self.queue = deque()
        # (iteration index or None, the step) of every non-empty step, in the order the worker ran them, and
        # the iteration index of every dummy batch.
        self.steps = []
        self.dummy_indices = []
        self.error = None
        self.passes = 0
        self.engines_running = False
        self.step_counter = 0

    def _forward(self, output, sampled):
        """The worker's part of a step or of a dummy batch (``output`` None), with the records it returns."""
        from vllm.v1.core.sched.output import IterationDetails
        from vllm.v1.outputs import ModelRunnerOutput

        if output is not None and output.total_num_scheduled_tokens == 0:
            return ModelRunnerOutput(req_ids=[])
        self.forward.join()
        if output is None:
            self.dummy_indices.append(self.timer.finish(IterationDetails(), is_dummy=True))
            return self.timer.take_ready()
        self.steps.append((self.timer.finish(output.iteration_details), output))
        model_runner_output = ModelRunnerOutput(req_ids=list(output.num_scheduled_tokens), sampled_token_ids=sampled)
        model_runner_output.iteration_records = self.timer.take_ready()
        return model_runner_output

    def _submit(self, output):
        """Hand a step, or a dummy batch (None), to the worker; its reply as a future."""
        sampled = None
        if output is not None and output.total_num_scheduled_tokens > 0:
            requests = self.scheduler.requests
            sampled = [[7] if not requests[req_id].is_prefill_chunk else [] for req_id in output.num_scheduled_tokens]
        reply = self.worker.submit(self._forward, output, sampled)
        if self.executor == "uni" or output is None:
            reply.result()
        return reply

    def _step(self) -> bool:
        scheduler = self.scheduler
        if not self.batch_queue:
            # EngineCore.step
            if not scheduler.has_requests():
                return False
            output = scheduler.schedule()
            scheduler.update_from_output(output, self._submit(output).result())
            return output.total_num_scheduled_tokens > 0
        # EngineCore.step_with_batch_queue: the step goes to the worker before the engine takes an older reply,
        # and no reply is taken while the queue has room and the step ran the model or more can be scheduled.
        executed = False
        if scheduler.should_schedule():
            output = scheduler.schedule()
            executed = output.total_num_scheduled_tokens > 0
            self.queue.appendleft((output, self._submit(output)))
            if len(self.queue) < self.queue_depth and (executed or scheduler.should_schedule()):
                return executed
        if self.queue:
            output, reply = self.queue.pop()
            scheduler.update_from_output(output, reply.result())
        return executed

    def flush_steps(self) -> list:
        return [
            (index, step)
            for index, step in self.steps
            if any(request.req_id.startswith("__bench_flush_") for request in step.scheduled_new_reqs)
        ]

    def run(self) -> None:
        scheduler = self.scheduler
        try:
            while scheduler._bench_active:
                if self.shared.get("failed"):
                    # A real rank would hang in its next collective, or hear of the abort from the synchronizer.
                    raise _PeerRankGone(f"rank {self.rank} stops: its peer failed")
                self.passes += 1
                assert self.passes < 5000, "the benchmark did not finish"
                executed = self._step()
                local_unfinished = scheduler.has_unfinished_requests()
                if not executed:
                    if not local_unfinished and not self.engines_running:
                        time.sleep(0.0002)
                        continue
                    records = self._submit(None).result()
                    if records:
                        stats = scheduler.make_stats()
                        stats.iteration_records = records
                self.step_counter += 1
                if self.step_counter != 1 and self.step_counter % 16 != 0:
                    self.engines_running = True
                else:
                    self.shared[self.rank] = local_unfinished
                    self.all_reduce.join()
                    self.engines_running = any(self.shared[rank] for rank in range(scheduler._bench_dp_size))
                    self.all_reduce.join()
                if not self.engines_running:
                    self.step_counter = 0
        except BaseException as error:
            self.error = error
            self.shared["failed"] = True
            self.forward.barrier.abort()
            self.all_reduce.barrier.abort()
        finally:
            self.worker.shutdown(wait=False, cancel_futures=True)


def _dp_run(
    model_config,
    tmp_path,
    monkeypatch,
    timers,
    *,
    timing_source="auto",
    executor="mp",
    async_scheduling=True,
    iteration_details=None,
    vllm_versions=None,
    prepare=None,
    points=None,
):
    """Run the four-point benchmark on attention-DP ranks, one for each timer; (engines, rank artifacts or None).

    ``iteration_details`` and ``vllm_versions`` are per rank: the engine flag (on where nothing is given), and a
    vLLM version the rank's scheduler is built under when it is not the installed one. ``prepare`` gets the
    schedulers, by rank, before the engines start. ``points`` replaces the four points.
    """
    import json
    import socket

    ranks = range(len(timers))
    iteration_details = (True,) * len(ranks) if iteration_details is None else iteration_details
    vllm_versions = (None,) * len(ranks) if vllm_versions is None else vllm_versions
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        sync_port = probe.getsockname()[1]
    # The scheduler puts the synchronizer on the FPM base port plus the number of ranks.
    monkeypatch.setenv(scheduler_module.ENV_FPM_PORT, str(sync_port - len(ranks)))
    monkeypatch.setattr(scheduler_module, "_warn_if_sync_port_ephemeral", lambda port: None)
    output_path = tmp_path / "benchmark.json"
    schedulers = {}

    def build(rank):
        from vllm.config import CacheConfig, ObservabilityConfig, SchedulerConfig, VllmConfig
        from vllm.v1.kv_cache_interface import KVCacheConfig
        from vllm.v1.structured_output import StructuredOutputManager

        cache_config = CacheConfig(
            block_size=16, gpu_memory_utilization=0.9, cache_dtype="auto", enable_prefix_caching=True
        )
        vllm_config = VllmConfig(
            scheduler_config=SchedulerConfig(
                max_num_seqs=16,
                max_num_batched_tokens=128,
                max_model_len=512,
                async_scheduling=async_scheduling,
                is_encoder_decoder=False,
            ),
            model_config=model_config,
            cache_config=cache_config,
            observability_config=ObservabilityConfig(enable_logging_iteration_details=iteration_details[rank]),
        )
        # As the launcher hands it over.
        vllm_config.additional_config = BenchmarkAdditionalConfig(
            {},
            {
                "mode": "agg",
                "warmup_iterations": 2,
                "output_path": str(output_path),
                "timeout": 60,
                "timing_source": timing_source,
                "points": _GPU_POINTS if points is None else points,
            },
        )
        # Set after construction: vLLM's validation of a data-parallel config counts the GPUs of the node.
        parallel_config = vllm_config.parallel_config
        parallel_config.data_parallel_size = len(ranks)
        parallel_config.data_parallel_rank = rank
        parallel_config.data_parallel_index = rank
        parallel_config.data_parallel_master_ip = "127.0.0.1"
        kv_cache_config = KVCacheConfig(
            num_blocks=2000, kv_cache_tensors=[], kv_cache_groups=[_make_full_attention_group(["layer"])]
        )
        cache_config.num_gpu_blocks = 2000
        schedulers[rank] = VllmBenchScheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=16,
            collect_stats=True,
        )

    # Rank 0 binds the synchronizer and the other ranks connect to it; no constructor waits for another.
    for rank in ranks:
        with monkeypatch.context() as patch:
            if vllm_versions[rank] is not None:
                patch.setattr(scheduler_module.vllm, "__version__", vllm_versions[rank])
            build(rank)
    if prepare is not None:
        prepare(schedulers)
    forward, all_reduce, shared = _Collective(len(ranks)), _Collective(len(ranks)), {}
    engines = [
        _FakeDpEngineCore(
            schedulers[rank],
            timers[rank],
            forward,
            all_reduce,
            shared,
            rank,
            batch_queue=async_scheduling,
            executor=executor,
        )
        for rank in ranks
    ]
    for engine in engines:
        engine.start()
    for engine in engines:
        engine.join(timeout=60)
    assert not any(engine.is_alive() for engine in engines), "an attention-DP rank hangs"
    for scheduler in schedulers.values():
        if scheduler._bench_active:
            # A rank that stopped because its peer failed: close its synchronizer and end its GC policy.
            scheduler._bench_deactivate()
        elif scheduler._bench_synchronizer is not None:
            scheduler._bench_synchronizer.close()
    artifacts = []
    for path in _dp_rank_paths(tmp_path, len(ranks)):
        artifacts.append(json.loads(path.read_text()) if path.exists() else None)
    return engines, artifacts


def _dp_rank_paths(tmp_path, ranks: int = 2) -> list[Path]:
    """Where the ranks of ``_dp_run`` write their files."""
    return [tmp_path / ("benchmark.json" if rank == 0 else f"benchmark_dp{rank}.json") for rank in range(ranks)]


def _merge_two_ranks(artifacts: list, tmp_path) -> dict:
    """The launcher's merge of the two rank files."""
    import vllmbench_artifact

    return vllmbench_artifact.merge_benchmark_rank_results(
        [(0, tmp_path / "benchmark.json", artifacts[0]), (1, tmp_path / "benchmark_dp1.json", artifacts[1])],
        tmp_path / "benchmark_merged.json",
    )


@needs_iteration_records
@pytest.mark.parametrize(("executor", "async_scheduling"), _DP_ENGINES, ids=_DP_ENGINE_IDS)
@pytest.mark.parametrize("lags", [(0, 0), (1, 1), (0, 1)], ids=["own_output", "one_step_late", "ranks_differ"])
def test_attention_dp_ranks_stay_in_lockstep_and_end_gpu_timed(
    tiny_model_config, tmp_path, monkeypatch, lags, executor, async_scheduling
):
    timers = tuple(_FakeWorkerTimer(ready_after=lambda index, lag=lag: lag) for lag in lags)

    engines, artifacts = _dp_run(
        tiny_model_config, tmp_path, monkeypatch, timers, executor=executor, async_scheduling=async_scheduling
    )

    assert [engine.error for engine in engines] == [None, None]
    # Every rank took the same number of passes: no rank ran ahead of the other.
    assert engines[0].passes == engines[1].passes
    for rank, (engine, artifact) in enumerate(zip(engines, artifacts, strict=True)):
        assert (artifact["status"], artifact["valid"], artifact["dp"]) == ("complete", True, {"rank": rank, "size": 2})
        assert artifact["coverage"] == {"expected_points": 4, "completed_points": 4, "skipped_points": 0}
        assert artifact["gpu_timing"]["status"] == "complete"
        # Under attention DP every point takes exactly one flush step on every rank.
        assert artifact["gpu_timing_diagnostics"]["flush"]["steps_per_point"] == {"1": 4}
        assert len(engine.flush_steps()) == 4
        assert artifact["gpu_timing_diagnostics"]["counters"]["dummy_records"] > 0
        # A flush step takes an iteration index of the worker and no forward index of the scheduler: the two
        # grow apart by the flush steps and the dummy batches that ran before a sample's step.
        flush_indices = {index for index, _ in engine.flush_steps()}
        previous = -1
        for sample in _raw_samples(artifact):
            index = sample["benchmark_sample"]["gpu_timing"]["iteration_index"]
            assert index > previous and index not in flush_indices
            previous = index
            earlier_flush_steps = sum(flush_index < index for flush_index in flush_indices)
            earlier_dummy_batches = sum(dummy_index < index for dummy_index in engine.dummy_indices)
            assert index - sample["benchmark_sample"]["forward_index"] == earlier_flush_steps + earlier_dummy_batches
    # The ranks number their forward passes alike, whatever the arrival of their records.
    assert _forward_numbering(artifacts[0]) == _forward_numbering(artifacts[1])
    # The ranks agree on the exchanged groups, the GPU time of the slowest rank included.
    assert artifacts[0]["iteration_groups"] == artifacts[1]["iteration_groups"]
    for group in artifacts[0]["iteration_groups"]:
        assert group["gpu_time"] == max(result["fpms"][0]["gpu_time"] for result in group["rank_results"])
    merged = _merge_two_ranks(artifacts, tmp_path)
    assert merged["gpu_timing"]["status"] == "complete"
    assert merged["coverage"]["completed_points"] == 8


def _scaled_timer(factor: float) -> _FakeWorkerTimer:
    class _Scaled(_FakeWorkerTimer):
        @staticmethod
        def elapsed_ms(index: int) -> float:
            return factor * _FakeWorkerTimer.elapsed_ms(index)

    return _Scaled()


@needs_iteration_records
@pytest.mark.parametrize("factors", [(1.0, 3.0), (3.0, 1.0)], ids=["rank1_slower", "rank0_slower"])
def test_the_iteration_group_keeps_the_gpu_time_of_the_slowest_attention_dp_rank(
    tiny_model_config, tmp_path, monkeypatch, factors
):
    """The rank reduction of ``gpu_time``: the maximum, whichever rank holds it."""
    timers = tuple(_scaled_timer(factor) for factor in factors)

    engines, artifacts = _dp_run(tiny_model_config, tmp_path, monkeypatch, timers)

    assert [engine.error for engine in engines] == [None, None]
    for artifact in artifacts:
        assert (artifact["status"], artifact["valid"]) == ("complete", True)
        assert artifact["gpu_timing"]["status"] == "complete"
    assert artifacts[0]["iteration_groups"] == artifacts[1]["iteration_groups"]
    slow = factors.index(max(factors))
    for group in artifacts[0]["iteration_groups"]:
        rank_times = [result["fpms"][0]["gpu_time"] for result in group["rank_results"]]
        assert rank_times[0] != rank_times[1]
        assert group["gpu_time"] == max(rank_times) == rank_times[slow]
    assert _merge_two_ranks(artifacts, tmp_path)["gpu_timing"]["status"] == "complete"


@needs_iteration_records
@pytest.mark.parametrize(
    ("executor", "async_scheduling", "survives"),
    [("mp", True, True), ("uni", True, True), ("mp", False, False), ("uni", False, False)],
    ids=_DP_ENGINE_IDS,
)
def test_one_flush_step_is_all_an_attention_dp_rank_takes_for_a_late_record(
    tiny_model_config, tmp_path, monkeypatch, executor, async_scheduling, survives
):
    """A record that is two replies late on one rank. With async scheduling the dummy batches between the steps
    deliver it; without it the one flush step is the only reply before the result exchange, and GPU timing
    ends for the group, on the host clock under ``auto``."""
    timers = (_FakeWorkerTimer(), _FakeWorkerTimer(ready_after=lambda index: 2))

    engines, artifacts = _dp_run(
        tiny_model_config, tmp_path, monkeypatch, timers, executor=executor, async_scheduling=async_scheduling
    )

    assert [engine.error for engine in engines] == [None, None]
    assert engines[0].passes == engines[1].passes
    for artifact in artifacts:
        assert (artifact["status"], artifact["valid"]) == ("complete", True)
        assert artifact["coverage"]["completed_points"] == 4
        assert artifact["gpu_timing"]["status"] == ("complete" if survives else "invalid")
    if not survives:
        assert artifacts[1]["gpu_timing"]["reason"].startswith("flush_steps_exhausted:ordinal=")
        assert artifacts[1]["gpu_timing"]["reason"].endswith(",flush_steps=1")
        assert artifacts[0]["gpu_timing"]["reason"] == f"rank 1: {artifacts[1]['gpu_timing']['reason']}"
    assert _merge_two_ranks(artifacts, tmp_path)["gpu_timing"]["status"] == ("complete" if survives else "invalid")


@needs_iteration_records
@pytest.mark.parametrize("lag", [0, 2], ids=["records_there", "record_missing"])
def test_an_attention_dp_rank_whose_clock_is_ahead_leaves_the_wait_with_its_peer(
    tiny_model_config, tmp_path, monkeypatch, lag
):
    """Rank 1's clock puts every wait past the time limit while its flush step is in flight. It must still
    leave in the pass of rank 0; what the limit decides is whether rank 1's GPU timing is valid. A record that
    is two replies late rides the flush step's own output, which is not in when rank 1 first looks."""

    def prepare(schedulers):
        begin_wait = schedulers[1]._bench_gpu_begin_wait

        def begin_wait_long_ago():
            began = begin_wait()
            if began:
                schedulers[1]._bench_gpu_wait.started -= 10.0
                schedulers[1]._bench_gpu_wait.budget._started -= 10.0
            return began

        schedulers[1]._bench_gpu_begin_wait = begin_wait_long_ago

    timers = (_FakeWorkerTimer(), _FakeWorkerTimer(ready_after=lambda index: lag))

    engines, artifacts = _dp_run(tiny_model_config, tmp_path, monkeypatch, timers, prepare=prepare)

    assert [engine.error for engine in engines] == [None, None]
    assert engines[0].passes == engines[1].passes
    for artifact in artifacts:
        assert (artifact["status"], artifact["valid"]) == ("complete", True)
        assert artifact["coverage"] == {"expected_points": 4, "completed_points": 4, "skipped_points": 0}
    if lag:
        # The record was not there when rank 1 looked at its clock: invalid on rank 1, and so for the group.
        assert artifacts[1]["gpu_timing"]["reason"].startswith("flush_time_limit:ordinal=")
        assert artifacts[0]["gpu_timing"]["reason"] == f"rank 1: {artifacts[1]['gpu_timing']['reason']}"
    else:
        assert [artifact["gpu_timing"]["status"] for artifact in artifacts] == ["complete", "complete"]
    _merge_two_ranks(artifacts, tmp_path)


@needs_iteration_records
@pytest.mark.parametrize(("executor", "async_scheduling"), _DP_ENGINES, ids=_DP_ENGINE_IDS)
def test_an_attention_dp_rank_that_recorded_no_sample_stays_in_step_with_its_peer(
    tiny_model_config, tmp_path, monkeypatch, executor, async_scheduling
):
    """Rank 1 records no sample of the second prefill point. Rank 0 takes a flush step for its sample, and rank 1
    must take it too: the group then judges the point together, here as the failure of an explicit point,
    where a rank that went ahead to the result exchange would leave both waiting for a timeout."""

    def prepare(schedulers):
        record = schedulers[1]._bench_record_metrics

        def record_all_but_one_point(metrics, benchmark_sample=None, gpu_ordinal=None):
            point = schedulers[1]._bench_current_point
            if point is None or point.benchmark_id != 2:
                record(metrics, benchmark_sample, gpu_ordinal)

        schedulers[1]._bench_record_metrics = record_all_but_one_point

    started = time.monotonic()
    engines, artifacts = _dp_run(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        (_FakeWorkerTimer(), _FakeWorkerTimer()),
        executor=executor,
        async_scheduling=async_scheduling,
        prepare=prepare,
    )
    elapsed = time.monotonic() - started

    verdict = "benchmark_id=2: explicit benchmark point failed: no_fpm_before_deadline"
    # Both ranks have the group's verdict, and none ran into the timeout of a collective or of the synchronizer.
    assert [type(engine.error) for engine in engines] == [RuntimeError, RuntimeError]
    assert all(verdict in str(engine.error) for engine in engines)
    assert elapsed < 4
    for engine, artifact in zip(engines, artifacts, strict=True):
        assert artifact["status"] == "failed"
        assert verdict in artifact["error"]
        assert artifact["coverage"]["completed_points"] == 1
        # One flush step for each of the two points, on both ranks.
        assert len(engine.flush_steps()) == 2


# Four points whose shapes the harness's engine captures as CUDA graphs: no eager shape, so no warm-up replica
# runs, and with it no result exchange, before the first measured point.
_CAPTURED_GPU_POINTS = {
    "schema_version": 1,
    "prefill": [
        {"batch_size": 1, "total_prefill_tokens": 32, "total_kv_read_tokens": 0},
        {"batch_size": 2, "total_prefill_tokens": 32, "total_kv_read_tokens": 32},
    ],
    "decode": _GPU_POINTS["decode"],
}


def _report_without_gpu_timing_fields(capacity):
    """A capacity report that goes over the wire without the GPU-timing fields, as of an envelope without them."""
    names = [field.name for field in dataclasses.fields(capacity) if not field.name.startswith("gpu_timing_")]
    report = dataclasses.make_dataclass("_CapacityWithoutGpuTiming", names, frozen=True)
    return report(**{name: getattr(capacity, name) for name in names})


def _send_reports_without_gpu_timing_fields(schedulers, ranks) -> None:
    for rank in ranks:
        scheduler = schedulers[rank]
        scheduler._bench_make_local_capacity = (
            lambda make=scheduler._bench_make_local_capacity: _report_without_gpu_timing_fields(make())
        )


def _launcher_merge(engines: list) -> dict:
    """What the launcher that owns these ranks does once their rank files are there, with its own call: it
    validates every file, checks them against each other, merges them, writes its entry into each and writes
    the merged file. Returns the merged file as it is on the disk."""
    import asyncio
    import json

    import vllmbench_artifact

    vllm_config = engines[0].scheduler.vllm_config
    benchmark_config = get_benchmark_config(vllm_config.additional_config)
    # What the launcher of such a run knows of the clock: it asked the engine for GPU timing.
    launcher_facts = {"timing": {"requested": benchmark_config["timing_source"], "enabled": True, "reason": None}}
    merged = asyncio.run(
        vllmbench_artifact.wait_and_load_benchmark(benchmark_config, vllm_config, launcher_facts=launcher_facts)
    )
    dp_ranks, rank_paths, merged_path = vllmbench_artifact.benchmark_output_paths(benchmark_config, vllm_config)
    assert dp_ranks == list(range(len(engines)))
    assert json.loads(merged_path.read_text()) == merged
    for path in rank_paths:
        assert json.loads(path.read_text())["launcher"] == launcher_facts
    return merged


def _assert_never_timed_on_the_gpu(path: Path) -> None:
    """A result file of a run without GPU timing: its one GPU-timing key is the block that says so."""
    text = path.read_text()
    assert text.count('"gpu_timing"') == 1
    for absent in ('"gpu_time"', "measured_gpu_iteration_seconds", "gpu_timing_diagnostics"):
        assert absent not in text, absent
    assert scheduler_module._GPU_ORDINAL_KEY not in text


@needs_iteration_records
@pytest.mark.parametrize(
    "silent", [(0, 1), (1,), (0,)], ids=["no_rank_says", "rank1_does_not_say", "rank0_does_not_say"]
)
def test_attention_dp_ranks_whose_reports_have_no_gpu_timing_field_take_gpu_timing_from_no_rank(
    tiny_model_config, tmp_path, monkeypatch, silent
):
    """Capacity reports without ``gpu_timing_enabled``: the group is not refused and keeps its GPU timing."""
    engines, artifacts = _dp_run(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        (_FakeWorkerTimer(), _FakeWorkerTimer()),
        prepare=lambda schedulers: _send_reports_without_gpu_timing_fields(schedulers, silent),
    )

    assert [engine.error for engine in engines] == [None, None]
    for engine, artifact in zip(engines, artifacts, strict=True):
        assert (artifact["status"], artifact["valid"]) == ("complete", True)
        assert artifact["gpu_timing"]["status"] == "complete"
        common = artifact["capacity"]["common"]
        assert (common["gpu_timing_enabled"], common["gpu_timing_off_rank"]) == (
            (None, None) if silent == (0, 1) else (True, None)
        )
        assert len(engine.flush_steps()) == 4
    assert _launcher_merge(engines)["gpu_timing"]["status"] == "complete"


@needs_iteration_records
@pytest.mark.parametrize(("executor", "async_scheduling"), _DP_ENGINES, ids=_DP_ENGINE_IDS)
@pytest.mark.parametrize("gpu_rank", [0, 1], ids=["gpu_timing_on_rank0", "gpu_timing_on_rank1"])
@pytest.mark.parametrize("points", [None, _CAPTURED_GPU_POINTS], ids=["eager_replica_first", "captured_shapes_only"])
def test_attention_dp_ranks_that_differ_in_gpu_timing_run_on_the_host_clock(
    tiny_model_config, tmp_path, monkeypatch, executor, async_scheduling, gpu_rank, points
):
    """Both ranks ask for ``auto``; the engine of one does not offer GPU timing. The rank that has it gives it
    up at the capacity exchange, before the first step, and ends as its peer does, as a rank that never timed
    on the GPU: the group runs on the host clock, its rank files agree, and the launcher merges them.

    Without an eager replica the first result exchange is that of the first measured point: a rank that still
    tracked iteration records there would take a flush step, and its peer none.
    """
    host_rank = 1 - gpu_rank
    # What every rank told the group about invalid GPU timing, and what the group answered, in the result
    # exchanges and in the cleanup round.
    exchanged = []

    def prepare(schedulers):
        for scheduler in schedulers.values():
            synchronizer = scheduler._bench_synchronizer

            def collect_result(*args, _collect=synchronizer.collect_result, **kwargs):
                group = _collect(*args, **kwargs)
                exchanged.append((kwargs["gpu_timing_invalid"], group.gpu_timing_invalid))
                return group

            def synchronize_cleanup(reason, _cleanup=synchronizer.synchronize_cleanup):
                view = _cleanup(reason)
                exchanged.append((reason, view))
                return view

            synchronizer.collect_result = collect_result
            synchronizer.synchronize_cleanup = synchronize_cleanup

    engines, artifacts = _dp_run(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        (_FakeWorkerTimer(), _FakeWorkerTimer()),
        executor=executor,
        async_scheduling=async_scheduling,
        iteration_details=tuple(rank == gpu_rank for rank in (0, 1)),
        points=points,
        prepare=prepare,
    )

    assert [engine.error for engine in engines] == [None, None]
    assert engines[0].passes == engines[1].passes
    # Both ranks went through every exchange, and no rank reported or heard of an invalid state.
    assert len(exchanged) >= 2 * (4 + 1)
    assert set(exchanged) == {(None, None)}
    for engine, artifact, path in zip(engines, artifacts, _dp_rank_paths(tmp_path), strict=True):
        assert (artifact["status"], artifact["valid"]) == ("complete", True)
        assert artifact["coverage"] == {"expected_points": 4, "completed_points": 4, "skipped_points": 0}
        common = artifact["capacity"]["common"]
        assert (common["gpu_timing_enabled"], common["gpu_timing_off_rank"]) == (False, host_rank)
        assert engine.flush_steps() == []
        assert artifact["gpu_timing"]["status"] == "unavailable"
        _assert_never_timed_on_the_gpu(path)
        replicas = [record for record in artifact["warmup_evidence"]["records"] if record["kind"] == "eager_shape"]
        assert bool(replicas) is (points is None)
        # Neither rank tracks iteration records, and neither holds an invalid state.
        assert engine.scheduler._bench_gpu is None
        assert engine.scheduler._bench_gpu_group_invalid is False
    assert _forward_numbering(artifacts[0]) == _forward_numbering(artifacts[1])
    assert artifacts[0]["iteration_groups"] == artifacts[1]["iteration_groups"]
    # The rank that gave GPU timing up names its peer as the reason; the peer's file says why it had none.
    assert artifacts[gpu_rank]["gpu_timing"]["reason"] == f"rank {host_rank}: gpu_timing_unavailable"
    assert artifacts[host_rank]["gpu_timing"]["reason"] == "gate:enable_logging_iteration_details"
    # The launcher that owns both ranks accepts the two files together, and its merged file is on the host clock.
    merged = _launcher_merge(engines)
    assert (merged["status"], merged["valid"], merged["usable"]) == ("complete", True, True)
    assert merged["dp"]["source_ranks"] == [0, 1]
    assert merged["coverage"] == {"expected_points": 8, "completed_points": 8, "skipped_points": 0}
    assert merged["gpu_timing"] == artifacts[0]["gpu_timing"]
    _assert_never_timed_on_the_gpu(tmp_path / "benchmark_merged.json")
    for group in merged["iteration_groups"]:
        assert group["wall_time"] == max(result["fpms"][0]["wall_time"] for result in group["rank_results"]) > 0


@needs_iteration_records
@pytest.mark.parametrize(
    ("host_ranks", "silent_rank"),
    [((0,), None), ((1,), None), ((2,), None), ((0, 2), None), ((1, 2), None), ((2,), 0), ((0,), 2)],
    ids=[
        "host_clock_on_rank0",
        "host_clock_on_rank1",
        "host_clock_on_rank2",
        "host_clock_on_ranks_0_and_2",
        "host_clock_on_ranks_1_and_2",
        "host_clock_on_rank2_and_rank0_does_not_say",
        "host_clock_on_rank0_and_rank2_does_not_say",
    ],
)
def test_one_attention_dp_rank_without_gpu_timing_puts_three_ranks_on_the_host_clock(
    tiny_model_config, tmp_path, monkeypatch, host_ranks, silent_rank
):
    """One report that says no decides for the group, wherever the rank stands and whatever the other reports
    say or leave out: every rank that had GPU timing gives it up and names the lowest rank without it."""
    engines, artifacts = _dp_run(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        tuple(_FakeWorkerTimer() for _ in range(3)),
        iteration_details=tuple(rank not in host_ranks for rank in range(3)),
        prepare=lambda schedulers: _send_reports_without_gpu_timing_fields(
            schedulers, () if silent_rank is None else (silent_rank,)
        ),
    )

    assert [engine.error for engine in engines] == [None, None, None]
    assert len({engine.passes for engine in engines}) == 1
    named = min(host_ranks)
    for rank, (engine, artifact, path) in enumerate(zip(engines, artifacts, _dp_rank_paths(tmp_path, 3), strict=True)):
        assert (artifact["status"], artifact["valid"], artifact["dp"]) == ("complete", True, {"rank": rank, "size": 3})
        assert artifact["coverage"] == {"expected_points": 4, "completed_points": 4, "skipped_points": 0}
        common = artifact["capacity"]["common"]
        assert (common["gpu_timing_enabled"], common["gpu_timing_off_rank"]) == (False, named)
        assert engine.flush_steps() == []
        assert artifact["gpu_timing"]["status"] == "unavailable"
        assert artifact["gpu_timing"]["reason"] == (
            "gate:enable_logging_iteration_details" if rank in host_ranks else f"rank {named}: gpu_timing_unavailable"
        )
        _assert_never_timed_on_the_gpu(path)
        assert artifact["iteration_groups"] == artifacts[0]["iteration_groups"]
        assert engine.scheduler._bench_gpu is None
    merged = _launcher_merge(engines)
    assert (merged["status"], merged["valid"]) == ("complete", True)
    assert merged["dp"]["source_ranks"] == [0, 1, 2]
    assert merged["coverage"]["completed_points"] == 12
    assert merged["gpu_timing"] == artifacts[0]["gpu_timing"]
    _assert_never_timed_on_the_gpu(tmp_path / "benchmark_merged.json")


@needs_iteration_records
@pytest.mark.parametrize("gpu_rank", [0, 1], ids=["gpu_timing_on_rank0", "gpu_timing_on_rank1"])
@pytest.mark.parametrize("ending", ["explicit_point_fails", "soft_deadline"])
def test_a_rank_that_gave_gpu_timing_up_says_so_in_a_file_of_a_run_that_ends_early(
    tiny_model_config, tmp_path, monkeypatch, gpu_rank, ending
):
    """A failed and a partial rank file of the rank that gave GPU timing up say what a complete one says."""
    host_rank = 1 - gpu_rank

    def prepare(schedulers):
        scheduler = schedulers[gpu_rank]
        if ending == "explicit_point_fails":
            record = scheduler._bench_record_metrics

            def record_all_but_one_point(metrics, benchmark_sample=None, gpu_ordinal=None):
                point = scheduler._bench_current_point
                if point is None or point.benchmark_id != 2:
                    record(metrics, benchmark_sample, gpu_ordinal)

            scheduler._bench_record_metrics = record_all_but_one_point
        else:
            save = scheduler._bench_save_current_point

            def save_past_the_deadline():
                if len(scheduler._bench_results) == 1:
                    # The soft deadline of the run passes while the second point is measured.
                    scheduler._bench_deadline_monotonic = time.monotonic() - 1.0
                save()

            scheduler._bench_save_current_point = save_past_the_deadline

    engines, artifacts = _dp_run(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        (_FakeWorkerTimer(), _FakeWorkerTimer()),
        iteration_details=tuple(rank == gpu_rank for rank in (0, 1)),
        prepare=prepare,
    )

    if ending == "explicit_point_fails":
        verdict = "benchmark_id=2: explicit benchmark point failed: no_fpm_before_deadline"
        assert [type(engine.error) for engine in engines] == [RuntimeError, RuntimeError]
        assert all(verdict in artifact["error"] for artifact in artifacts)
        assert [artifact["status"] for artifact in artifacts] == ["failed", "failed"]
    else:
        assert [engine.error for engine in engines] == [None, None]
        assert [(artifact["status"], artifact["stop_reason"]) for artifact in artifacts] == [("partial", "timeout")] * 2
        assert [artifact["coverage"]["completed_points"] for artifact in artifacts] == [2, 2]
    for engine, path in zip(engines, _dp_rank_paths(tmp_path), strict=True):
        assert engine.flush_steps() == []
        _assert_never_timed_on_the_gpu(path)
    assert [artifact["gpu_timing"]["status"] for artifact in artifacts] == ["unavailable", "unavailable"]
    assert artifacts[gpu_rank]["gpu_timing"]["reason"] == f"rank {host_rank}: gpu_timing_unavailable"
    assert artifacts[host_rank]["gpu_timing"]["reason"] == "gate:enable_logging_iteration_details"
    if ending == "soft_deadline":
        # The launcher merges the two partial files as well.
        merged = _launcher_merge(engines)
        assert (merged["status"], merged["gpu_timing"]["status"]) == ("partial", "unavailable")
        _assert_never_timed_on_the_gpu(tmp_path / "benchmark_merged.json")


@needs_iteration_records
@pytest.mark.parametrize("host_rank", [0, 1], ids=["host_clock_on_rank0", "host_clock_on_rank1"])
def test_attention_dp_ranks_that_differ_in_gpu_timing_are_refused_when_it_is_required(
    tiny_model_config, tmp_path, monkeypatch, host_rank
):
    """``cuda-event``: the group cannot go to the host clock, so it is refused by name before the first point.

    The group is built by hand. A rank that requires GPU timing and has none never gets here: its scheduler
    fails when it is built (``test_a_scheduler_that_requires_gpu_timing_it_does_not_have_leaves_a_failed_file``).
    """

    def prepare(schedulers):
        scheduler = schedulers[host_rank]
        scheduler._bench_gpu = None
        scheduler._bench_gpu_decision = scheduler_module.bench_timing.TimingDecision(
            requested="cuda-event", enabled=False, reason="gate:enable_logging_iteration_details"
        )

    started = time.monotonic()
    engines, artifacts = _dp_run(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        (_FakeWorkerTimer(), _FakeWorkerTimer()),
        timing_source="cuda-event",
        prepare=prepare,
    )
    elapsed = time.monotonic() - started

    refusal = "attention-DP benchmark ranks disagree on the timing source: GPU iteration timing is enabled on 1 of 2"
    assert [type(engine.error) for engine in engines] == [RuntimeError, RuntimeError]
    assert all(refusal in str(engine.error) for engine in engines)
    assert elapsed < 4
    for engine, artifact in zip(engines, artifacts, strict=True):
        # No step ran, and each rank left a failed file that names the cause.
        assert engine.steps == []
        assert artifact["status"] == "failed"
        assert refusal in artifact["error"]
        assert artifact["results"] == []


@needs_iteration_records
def test_a_rank_that_requires_gpu_timing_fails_when_the_common_capacity_takes_it_away(
    tiny_model_config, tmp_path, monkeypatch
):
    """What stands behind the refusal in the exchange: a rank that requires GPU timing does not go to the host
    clock with its group.

    The group is built by hand, so that the exchange refuses nothing: rank 0, which makes the common envelope,
    has no GPU timing and does not require it. Ranks of one run are all asked for the same timing source.
    """

    def prepare(schedulers):
        schedulers[0]._bench_gpu = None
        schedulers[0]._bench_gpu_decision = scheduler_module.bench_timing.TimingDecision(
            requested="auto", enabled=False, reason="gate:enable_logging_iteration_details"
        )

    engines, artifacts = _dp_run(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        (_FakeWorkerTimer(), _FakeWorkerTimer()),
        timing_source="cuda-event",
        prepare=prepare,
    )

    failure = "gpu_timing_unavailable:rank 0: gpu_timing_unavailable"
    assert isinstance(engines[1].error, RuntimeError)
    assert str(engines[1].error) == failure
    assert engines[1].steps == []
    assert (artifacts[1]["status"], artifacts[1]["error"], artifacts[1]["results"]) == ("failed", failure, [])
    block = artifacts[1]["gpu_timing"]
    assert (block["requested"], block["status"], block["reason"]) == (
        "cuda-event",
        "unavailable",
        "rank 0: gpu_timing_unavailable",
    )
    assert "gpu_timing_diagnostics" not in artifacts[1]
    # Rank 0 does not finish either: its peer is gone.
    assert engines[0].error is not None
    assert artifacts[0] is None or artifacts[0]["status"] == "failed"


@needs_iteration_records
def test_attention_dp_ranks_on_the_host_clock_for_different_reasons_run_together(
    tiny_model_config, tmp_path, monkeypatch
):
    """What the group must agree on is the clock, not why a rank has no other."""
    engines, artifacts = _dp_run(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        (_FakeWorkerTimer(), _FakeWorkerTimer()),
        iteration_details=(False, True),
        vllm_versions=(None, "0.34.0"),
    )

    assert [engine.error for engine in engines] == [None, None]
    assert [artifact["gpu_timing"]["reason"] for artifact in artifacts] == [
        "gate:enable_logging_iteration_details",
        "vllm_version_below_0.35.0",
    ]
    for engine, artifact in zip(engines, artifacts, strict=True):
        assert (artifact["status"], artifact["valid"]) == ("complete", True)
        assert artifact["coverage"]["completed_points"] == 4
        assert artifact["gpu_timing"]["status"] == "unavailable"
        assert artifact["capacity"]["common"]["gpu_timing_enabled"] is False
        assert engine.flush_steps() == []


@needs_iteration_records
@pytest.mark.parametrize("fault", ["drop", "never_ready"])
def test_gpu_timing_that_turns_invalid_on_one_attention_dp_rank_ends_it_on_every_rank(
    tiny_model_config, tmp_path, monkeypatch, fault
):
    # Rank 1 loses a record of the warm-up, or never hands out the record of the first measured step.
    if fault == "drop":
        faulty = _FakeWorkerTimer(drop=[2])
        reason = "iteration_index_gap:expected=2,got=3"
    else:
        faulty = _FakeWorkerTimer(ready_after=lambda index: 0 if index < 4 else 10**9)
        reason = "flush_steps_exhausted:ordinal=4,flush_steps=1"

    engines, artifacts = _dp_run(tiny_model_config, tmp_path, monkeypatch, (_FakeWorkerTimer(), faulty))

    assert [engine.error for engine in engines] == [None, None]
    assert engines[0].passes == engines[1].passes
    for artifact in artifacts:
        assert (artifact["status"], artifact["valid"]) == ("complete", True)
        assert artifact["coverage"]["completed_points"] == 4
        assert artifact["gpu_timing"]["status"] == "invalid"
    # The rank that saw the violation keeps its own reason; its peer names the rank.
    assert artifacts[1]["gpu_timing"]["reason"] == reason
    assert artifacts[0]["gpu_timing"]["reason"] == f"rank 1: {reason}"
    for path in (tmp_path / "benchmark.json", tmp_path / "benchmark_dp1.json"):
        assert '"gpu_time"' not in path.read_text()
    # Once the group knows, no rank issues another flush step: at most the first exchanged point took one,
    # and it took one on both ranks.
    flushed = [artifact["gpu_timing_diagnostics"]["flush"]["points"] for artifact in artifacts]
    assert flushed[0] == flushed[1] <= 1
    merged = _launcher_merge(engines)
    assert merged["gpu_timing"] == artifacts[0]["gpu_timing"]
    assert sorted(merged["rank_gpu_timing_diagnostics"]) == ["0", "1"]


@needs_iteration_records
def test_a_rank_that_requires_gpu_timing_fails_the_attention_dp_run(tiny_model_config, tmp_path, monkeypatch):
    timers = (_FakeWorkerTimer(), _FakeWorkerTimer(drop=[2]))

    engines, artifacts = _dp_run(tiny_model_config, tmp_path, monkeypatch, timers, timing_source="cuda-event")

    assert isinstance(engines[1].error, RuntimeError)
    assert str(engines[1].error) == "gpu_timing_invalid:iteration_index_gap:expected=2,got=3"
    assert artifacts[1]["status"] == "failed"
    assert artifacts[1]["error"] == "gpu_timing_invalid:iteration_index_gap:expected=2,got=3"
    assert artifacts[1]["gpu_timing"]["status"] == "invalid"
    # Rank 0 does not finish either: its peer is gone.
    assert engines[0].error is not None
    assert artifacts[0] is None or artifacts[0]["status"] == "failed"
