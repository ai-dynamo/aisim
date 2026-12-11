# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_vllm_instrumented_scheduler.py at
# 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.
"""Unit tests of ``runtime/vllmbench_scheduler.py``: the benchmark grid, the prefill points and the point results.

The generated and explicit grids with their axis helpers, fake-prefix and real-seed prefill points, the result
envelope and the soft timeout, the save of a point, and the decode admission and steady steps. The stubs and
fixtures shared by the scheduler test modules come from ``test_fpm_vllmbench_scheduler.py``, where the way
these tests work is described. They need vLLM and skip as a whole where it is not installed.
"""

from __future__ import annotations

import json
import sys
import threading
import uuid
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from tests.unit.collector._real_vllm import require_real_vllm

require_real_vllm()

from vllm.config import CUDAGraphMode
from vllm.v1.kv_cache_interface import MambaSpec

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_scheduler as scheduler_module
import vllmbench_types as types_module
from vllmbench_points import (
    BenchmarkPoints,
    PrefillPointCandidate,
)
from vllmbench_scheduler import (
    EAGER_WARMUP_REASON,
    BenchmarkConfig,
    BenchmarkPoint,
    SkippedBenchmarkPoint,
    VllmBenchScheduler,
    _BenchPhase,
)

# The two autouse fixtures apply to the tests of this module once they are in its namespace.
from .test_fpm_vllmbench_scheduler import (
    _benchmark_capacity,
    _benchmark_save_stub,
    _install_test_capacity_preflight,
    _isolate_synthetic_content_env,  # noqa: F401
    _vllm_logs_reach_caplog,  # noqa: F401
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Decode-grid sizing must account for the +1-padded allocation
# ---------------------------------------------------------------------------
#
# ``_bench_inject_fake_decode`` allocates ``ctx_len + 1`` tokens per request
# (rounded UP to the next block boundary by the KV cache manager). If
# ``_bench_generate_decode_grid`` keeps sizing ``max_batch`` from a raw
# ``ctx_len`` token count it will under-count blocks per request and the
# allocator will silently truncate the batch on boundary points
# (``KV exhausted at ctx_len=...``). The benchmark would then record the
# point under the wrong (over-stated) batch size.


def _grid_stub_with_kv_capacity(num_gpu_blocks: int, block_size: int):
    """Bypass ``__init__`` and populate only the attributes
    ``_bench_generate_decode_grid`` reads."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_grid = []
    stub._bench_config = BenchmarkConfig()
    stub.cache_config = SimpleNamespace(
        num_gpu_blocks=num_gpu_blocks,
        enable_prefix_caching=True,
    )
    stub.block_size = block_size
    stub.max_model_len = 256
    stub.max_num_scheduled_tokens = 10_000
    # Generous so the KV cap (not max_num_running_reqs) drives the boundary.
    stub.max_num_running_reqs = 10_000
    stub._bench_decode_capture_sizes = [8]
    stub._bench_decode_cudagraph_mode = "FULL"
    stub._bench_feasible_max_decode_batch_size = 0
    return stub


def test_decode_grid_sizes_max_batch_from_padded_allocation():
    """Each emitted decode point's ``batch_size`` must be feasible at the
    actual per-request allocation size of
    ``ceil((ctx_len + 1) / block_size)`` blocks. A regression that sized
    the cap from raw ``ctx_len`` would emit batches that the allocator
    truncates -- e.g. ctx_len=block_size yields 2 blocks/req, but the
    old code would advertise ``num_gpu_blocks // 1`` requests.
    """
    block_size = 16
    num_gpu_blocks = 64
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks, block_size)

    VllmBenchScheduler._bench_generate_decode_grid(stub)

    assert len(stub._bench_grid) > 0, "decode grid should produce points"
    for point in stub._bench_grid:
        assert VllmBenchScheduler._bench_decode_point_feasible(stub, point.batch_size, point.total_kv_read_tokens), (
            f"point total_kv={point.total_kv_read_tokens} batch_size={point.batch_size} exceeds live KV capacity"
        )
    assert stub._bench_feasible_max_decode_batch_size == num_gpu_blocks - 1
    batch_sizes = {point.batch_size for point in stub._bench_grid}
    assert {8, 9, 16, 32, num_gpu_blocks - 1}.issubset(batch_sizes)


def test_decode_grid_first_ctx_yields_block_aligned_capacity():
    """At ``ctx_len == block_size`` the per-request allocation is exactly
    2 blocks (16 prompt + 1 placeholder = 17 tokens, rounded up). The
    grid's largest batch for this ctx must respect that.
    """
    block_size = 16
    num_gpu_blocks = 100
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks, block_size)

    # One of the 100 blocks is the null sentinel, leaving 99 // 2 == 49.
    assert VllmBenchScheduler._bench_decode_point_feasible(stub, 49, 49 * block_size)
    assert not VllmBenchScheduler._bench_decode_point_feasible(stub, 50, 50 * block_size)


def test_decode_grid_reserves_padding_and_sample_under_model_length():
    """The fake request adds one prompt-padding token and samples one token."""
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)
    stub.max_model_len = 8

    assert VllmBenchScheduler._bench_decode_point_feasible(stub, 1, 6)
    assert not VllmBenchScheduler._bench_decode_point_feasible(stub, 1, 7)
    assert VllmBenchScheduler._bench_max_decode_kv_read_tokens(stub, 1) == 6


def test_decode_grid_accounts_for_all_hybrid_kv_cache_groups():
    """Every KV-cache group allocates from the same physical block pool."""
    block_size = 16
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=100, block_size=block_size)
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=[
                SimpleNamespace(block_size=16),
                SimpleNamespace(block_size=32),
            ]
        )
    )

    # A 17-token allocation uses 2 + 1 blocks across the two groups.
    assert VllmBenchScheduler._bench_decode_point_feasible(stub, 33, 33 * block_size)
    assert not VllmBenchScheduler._bench_decode_point_feasible(stub, 34, 34 * block_size)


def test_decode_block_footprint_excludes_cross_attention_groups():
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=100, block_size=16)
    cross_attention_manager = object.__new__(scheduler_module.CrossAttentionManager)
    cross_attention_manager.block_size = 16
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=[
                SimpleNamespace(block_size=16),
                cross_attention_manager,
            ]
        )
    )

    # The 17 decoder tokens consume two self-attention blocks and zero
    # cross-attention blocks because the synthetic request has no encoder input.
    assert VllmBenchScheduler._bench_blocks_per_req(stub, 17) == 2


def test_decode_grid_leaves_kv_cache_watermark_free():
    block_size = 16
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=100, block_size=block_size)
    stub.kv_cache_manager = SimpleNamespace(watermark_blocks=3)

    # 100 total - 1 null - 3 watermark leaves 96 blocks, or 48 requests.
    assert VllmBenchScheduler._bench_decode_point_feasible(stub, 48, 48 * block_size)
    assert not VllmBenchScheduler._bench_decode_point_feasible(stub, 49, 49 * block_size)


def test_decode_grid_uses_live_free_block_count_after_manager_reservations():
    block_size = 16
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=100, block_size=block_size)
    stub.kv_cache_manager = SimpleNamespace(
        watermark_blocks=3,
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 90),
    )

    # The pool has already removed null/sink reservations: (90 - 3) // 2.
    assert VllmBenchScheduler._bench_decode_point_feasible(stub, 43, 43 * block_size)
    assert not VllmBenchScheduler._bench_decode_point_feasible(stub, 44, 44 * block_size)


def test_decode_grid_uses_common_attention_dp_capacity():
    # Regression for a DEP4 GLM-5.2 run where vLLM auto-fit two ranks to
    # 5,987 blocks / 383,168 tokens and two ranks to 5,486 blocks / 351,104
    # tokens. Independent grids had the same count but diverged at point 20:
    # 383,103 versus 351,039 total KV-read tokens.
    larger_rank = _grid_stub_with_kv_capacity(num_gpu_blocks=5_987, block_size=64)
    smaller_rank = _grid_stub_with_kv_capacity(num_gpu_blocks=5_486, block_size=64)
    larger_rank.max_model_len = 383_168
    smaller_rank.max_model_len = 351_104
    capture_sizes = [
        1,
        2,
        4,
        *range(8, 257, 8),
        *range(272, 513, 16),
    ]
    for stub in (larger_rank, smaller_rank):
        stub.max_num_scheduled_tokens = 8_192
        stub.max_num_running_reqs = 1_024
        stub._bench_decode_capture_sizes = capture_sizes
    common = _benchmark_capacity(
        max_model_len=351_104,
        max_num_scheduled_tokens=8_192,
        max_num_running_reqs=1_024,
        usable_blocks_without_watermark=5_485,
        usable_blocks_with_watermark=5_485,
    )
    larger_rank._bench_negotiated_capacity = common
    smaller_rank._bench_negotiated_capacity = common

    VllmBenchScheduler._bench_generate_decode_grid(larger_rank)
    VllmBenchScheduler._bench_generate_decode_grid(smaller_rank)

    larger_grid = [point.__dict__ for point in larger_rank._bench_grid]
    smaller_grid = [point.__dict__ for point in smaller_rank._bench_grid]
    assert larger_grid == smaller_grid
    # Steady-coordinate normalization merges each batch's sub-2B presets into
    # one point, so batch=1 keeps 19 ladder entries and its feasibility
    # boundary sits at index 18.
    assert len(larger_grid) == 1_266
    assert larger_rank._bench_grid[18].total_kv_read_tokens == 351_039

    # The common grid must remain feasible under each rank's original local
    # capacity when the conservative shared envelope is removed.
    for stub in (larger_rank, smaller_rank):
        stub._bench_negotiated_capacity = None
        assert all(
            VllmBenchScheduler._bench_decode_point_feasible(stub, point.batch_size, point.total_kv_read_tokens)
            for point in stub._bench_grid
        )


@pytest.mark.parametrize(
    ("mode", "prefill_points", "decode_points", "expected_missing_phases"),
    [
        ("prefill", 0, 0, ["prefill"]),
        ("decode", 0, 0, ["decode"]),
        ("agg", 0, 0, ["prefill", "decode"]),
        ("agg", 1, 0, ["decode"]),
        ("agg", 0, 1, ["prefill"]),
        ("agg", 1, 1, []),
    ],
)
def test_benchmark_grid_tracks_each_requested_empty_phase(mode, prefill_points, decode_points, expected_missing_phases):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_config = BenchmarkConfig(mode=mode)
    stub._bench_explicit_points = None
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    _install_test_capacity_preflight(stub)

    def generate_prefill_grid():
        stub._bench_grid.extend(BenchmarkPoint(point_type="prefill") for _ in range(prefill_points))

    def generate_decode_grid():
        stub._bench_grid.extend(BenchmarkPoint(point_type="decode") for _ in range(decode_points))

    stub._bench_generate_prefill_grid = generate_prefill_grid
    stub._bench_generate_decode_grid = generate_decode_grid

    VllmBenchScheduler._bench_build_grid(stub)

    assert stub._bench_expected_points == prefill_points + decode_points
    assert stub._bench_missing_phases == expected_missing_phases


def test_benchmark_grid_has_no_point_cap():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_config = BenchmarkConfig(mode="prefill")
    stub._bench_explicit_points = None
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_grid_error = None
    _install_test_capacity_preflight(stub)

    def generate_prefill_grid():
        stub._bench_grid.extend(
            BenchmarkPoint(point_type="prefill", total_prefill_tokens=index) for index in range(1, 4098)
        )

    stub._bench_generate_prefill_grid = generate_prefill_grid

    VllmBenchScheduler._bench_build_grid(stub)

    assert stub._bench_expected_points == 4097
    real_points = [point for point in stub._bench_grid if EAGER_WARMUP_REASON not in point.sample_reasons]
    assert len(real_points) == 4097
    assert [point.benchmark_id for point in real_points] == list(range(1, 4098))
    assert stub._bench_grid_error is None


def test_benchmark_grid_assigns_stable_contiguous_ids_and_digest():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_config = BenchmarkConfig(mode="prefill")
    stub._bench_explicit_points = None
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_grid_error = None
    _install_test_capacity_preflight(stub)

    def generate_prefill_grid():
        stub._bench_grid.extend(
            [
                BenchmarkPoint(point_type="prefill", total_prefill_tokens=8),
                BenchmarkPoint(point_type="prefill", total_prefill_tokens=16),
            ]
        )

    stub._bench_generate_prefill_grid = generate_prefill_grid

    VllmBenchScheduler._bench_build_grid(stub)

    real_points = [point for point in stub._bench_grid if EAGER_WARMUP_REASON not in point.sample_reasons]
    warmup_points = [point for point in stub._bench_grid if EAGER_WARMUP_REASON in point.sample_reasons]
    # Real points own the contiguous 1..N range (native-artifact contract);
    # discarded eager-warmup replicas take IDs after the real range even
    # though they execute first.
    assert [point.benchmark_id for point in real_points] == [1, 2]
    assert [point.benchmark_id for point in warmup_points] == [3, 4]
    assert len(stub._bench_grid_digest) == 64


def _explicit_grid_stub(mode="agg", points=None):
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=8)
    stub._bench_config = BenchmarkConfig(mode=mode)
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_hash_block_size = 8
    stub._bench_prefill_capture_sizes = [8, 16]
    stub._bench_prefill_cudagraph_mode = "PIECEWISE"
    stub.num_lookahead_tokens = 0
    stub.num_spec_tokens = 0
    stub._bench_skipped_points = []
    stub._bench_explicit_points = BenchmarkPoints.model_validate(
        points
        or {
            "schema_version": 1,
            "prefill": [
                {
                    "total_prefill_tokens": 8,
                    "total_kv_read_tokens": 0,
                    "batch_size": 1,
                }
            ],
            "decode": [{"total_kv_read_tokens": 16, "batch_size": 1}],
        }
    )
    _install_test_capacity_preflight(stub)
    return stub


@pytest.mark.parametrize(
    ("mode", "expected_points"),
    [
        ("prefill", [("prefill", 8, 0, 1)]),
        ("decode", [("decode", 0, 16, 1)]),
        ("agg", [("prefill", 8, 0, 1), ("decode", 0, 16, 1)]),
    ],
)
def test_explicit_points_replace_generated_grid(mode, expected_points):
    stub = _explicit_grid_stub(mode)

    VllmBenchScheduler._bench_build_grid(stub)

    assert [
        (
            point.point_type,
            point.total_prefill_tokens,
            point.total_kv_read_tokens,
            point.batch_size,
        )
        for point in stub._bench_grid
    ] == expected_points
    assert [point.benchmark_id for point in stub._bench_grid] == list(range(1, len(expected_points) + 1))
    assert all("explicit" in point.sample_reasons for point in stub._bench_grid)


def test_empty_explicit_points_are_a_noop():
    stub = _explicit_grid_stub(
        "agg",
        {"schema_version": 1, "prefill": [], "decode": []},
    )

    VllmBenchScheduler._bench_build_grid(stub)

    assert list(stub._bench_grid) == []
    assert stub._bench_expected_points == 0
    assert stub._bench_missing_phases == []


def test_explicit_infeasible_point_reports_source_index():
    stub = _explicit_grid_stub(
        "prefill",
        {
            "schema_version": 1,
            "prefill": [
                {
                    "total_prefill_tokens": 10_001,
                    "total_kv_read_tokens": 0,
                    "batch_size": 1,
                }
            ],
            "decode": [],
        },
    )

    with pytest.raises(ValueError, match=r"prefill\[0\].*infeasible"):
        VllmBenchScheduler._bench_build_grid(stub)


@pytest.mark.parametrize("kv_read_tokens", [0, 12288])
def test_prefill_feasibility_uses_native_split_with_local_prefix(kv_read_tokens):
    stub = _explicit_grid_stub("prefill")
    stub.need_mamba_block_aligned_split = True
    stub._mamba_block_aligned_split = MagicMock(return_value=128)

    scheduled = stub._bench_prefill_scheduled_tokens_per_req(kv_read_tokens + 192, kv_read_tokens)

    assert scheduled == 128
    (request, new_tokens), kwargs = stub._mamba_block_aligned_split.call_args
    assert new_tokens == 192
    assert request.num_computed_tokens == 0
    assert request.num_prompt_tokens == request.num_tokens == kv_read_tokens + 192
    assert request.shared_prefix_boundary == 0
    assert kwargs == {"num_new_local_computed_tokens": kv_read_tokens}


@pytest.mark.parametrize("generated", [False, True])
def test_prefill_grid_rejects_native_split_before_measurement(generated):
    # Plenty of capacity isolates the native KDA split from shared-pool
    # feasibility: four 192-token prompts first schedule four 128-token chunks.
    stub = _explicit_grid_stub("prefill")
    stub.cache_config.num_gpu_blocks = 1024
    stub.cache_config.block_size = 1536
    stub.need_mamba_block_aligned_split = True
    stub._mamba_block_aligned_split = MagicMock(return_value=128)
    candidate = PrefillPointCandidate(total_prefill_tokens=768, total_kv_read_tokens=0, batch_size=4)

    if generated:
        assert stub._bench_materialize_prefill_candidate(candidate, "prefill[273]", generated=True) is None
    else:
        with pytest.raises(ValueError, match=r"prefill\[273\].*infeasible"):
            stub._bench_materialize_prefill_candidate(candidate, "prefill[273]")

    supported = candidate.model_copy(update={"total_prefill_tokens": 512})
    point = stub._bench_materialize_prefill_candidate(supported, "prefill[272]", generated=generated)
    assert point is not None
    assert point.total_prefill_tokens == 512
    assert point.batch_size == 4


def test_explicit_decode_respects_scheduled_token_limit():
    stub = _explicit_grid_stub(
        "decode",
        {
            "schema_version": 1,
            "prefill": [],
            "decode": [{"total_kv_read_tokens": 2, "batch_size": 2}],
        },
    )
    # The limit is read through the negotiated capacity envelope, so the
    # constraint must be installed there rather than on the stub attribute.
    _install_test_capacity_preflight(stub, _benchmark_capacity(max_num_scheduled_tokens=1))

    with pytest.raises(ValueError, match=r"decode\[0\].*infeasible"):
        VllmBenchScheduler._bench_build_grid(stub)


def test_explicit_runtime_failure_is_not_silently_skipped():
    stub = _explicit_grid_stub("decode")
    VllmBenchScheduler._bench_build_grid(stub)
    point = stub._bench_grid[0]

    with pytest.raises(RuntimeError, match=r"benchmark_id=1.*injection_failed"):
        VllmBenchScheduler._bench_skip_point(stub, point, "injection_failed")


# ---------------------------------------------------------------------------
# Prefill KV-read grid and seed lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hash_lookahead", [None, 0, 1, 3])
def test_benchmark_hasher_uses_vllm_hash_granularity(monkeypatch, tmp_path, hash_lookahead):
    parent_init_args = {}

    def fake_parent_init(self, **kwargs):
        parent_init_args.update(kwargs)
        self.block_size = kwargs["block_size"]
        self.cache_config = SimpleNamespace(
            enable_prefix_caching=True,
            prefix_caching_hash_algo="builtin",
        )

    monkeypatch.setattr(
        scheduler_module.AsyncScheduler,
        "__init__",
        fake_parent_init,
    )
    caching_hash_fn = MagicMock()
    monkeypatch.setattr(
        scheduler_module,
        "get_hash_fn_by_name",
        MagicMock(return_value=caching_hash_fn),
    )
    monkeypatch.setattr(
        scheduler_module,
        "init_none_hash",
        MagicMock(),
    )
    block_hasher = MagicMock()
    block_hasher_factory = MagicMock(return_value=block_hasher)
    monkeypatch.setattr(
        scheduler_module,
        "get_request_block_hasher",
        block_hasher_factory,
    )
    monkeypatch.delenv(
        scheduler_module.ENV_FPM_BENCHMARK_OUTPUT_PATH,
        raising=False,
    )

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_master_ip="127.0.0.1",
        ),
        additional_config={"benchmark": {"output_path": str(tmp_path / "benchmark.json")}},
    )
    if hash_lookahead is not None:
        vllm_config.num_hash_lookahead_tokens = hash_lookahead
    scheduler = VllmBenchScheduler(
        vllm_config=vllm_config,
        kv_cache_config=object(),
        structured_output_manager=object(),
        block_size=32,
        hash_block_size=16,
    )

    assert parent_init_args["hash_block_size"] == 16
    assert scheduler._bench_hash_block_size == 16
    assert scheduler._bench_block_hasher is block_hasher
    expected_kwargs = {"num_hash_lookahead_tokens": hash_lookahead} if hash_lookahead else {}
    block_hasher_factory.assert_called_once_with(16, caching_hash_fn, **expected_kwargs)


def test_agg_resolves_piecewise_prefill_and_full_decode_capture_views(tmp_path):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._fpm_dp_rank = 0
    stub.max_num_running_reqs = 8
    stub._bench_hash_block_size = 16
    stub.cache_config = SimpleNamespace(enable_prefix_caching=False)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_master_ip="127.0.0.1",
        ),
        additional_config={"benchmark": {"mode": "agg", "output_path": str(tmp_path / "out.json")}},
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[1, 2, 4, 8, 16],
            max_cudagraph_capture_size=16,
        ),
        speculative_config=None,
    )

    VllmBenchScheduler._bench_init(stub, vllm_config)

    assert stub._bench_prefill_cudagraph_mode == "PIECEWISE"
    assert stub._bench_prefill_capture_sizes == [1, 2, 4, 8, 16]
    assert stub._bench_decode_cudagraph_mode == "FULL"
    assert stub._bench_decode_capture_sizes == [1, 2, 4, 8]
    assert stub._bench_max_cudagraph_capture_size == 16


def test_cudagraph_disabled_uses_geometric_fallback(tmp_path):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._fpm_dp_rank = 0
    stub.max_num_running_reqs = 8
    stub._bench_hash_block_size = 16
    stub.cache_config = SimpleNamespace(enable_prefix_caching=False)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_master_ip="127.0.0.1",
        ),
        additional_config={
            "benchmark": {
                "mode": "prefill",
                "output_path": str(tmp_path / "out.json"),
            }
        },
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=[],
            max_cudagraph_capture_size=0,
        ),
        speculative_config=None,
    )

    VllmBenchScheduler._bench_init(stub, vllm_config)

    assert stub._bench_prefill_cudagraph_mode == "NONE"
    assert stub._bench_decode_cudagraph_mode == "NONE"
    assert scheduler_module._cudagraph_axis_points([], 10) == [
        1,
        2,
        4,
        8,
        10,
    ]


def test_decode_benchmark_rejects_speculative_decoding(tmp_path):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._fpm_dp_rank = 0
    stub.max_num_running_reqs = 8
    stub._bench_hash_block_size = 16
    stub.cache_config = SimpleNamespace(enable_prefix_caching=False)
    vllm_config = SimpleNamespace(
        additional_config={
            "benchmark": {
                "mode": "decode",
                "output_path": str(tmp_path / "out.json"),
            }
        },
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=[],
            max_cudagraph_capture_size=0,
        ),
        speculative_config=object(),
    )

    with pytest.raises(ValueError, match="does not yet support speculative"):
        VllmBenchScheduler._bench_init(stub, vllm_config)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("prefill_max_new_token_samples", 1, "must be at least 2"),
        ("prefill_max_kv_read_token_samples", 1, "must be at least 2"),
        ("decode_max_kv_read_token_samples", 1, "must be at least 2"),
        ("decode_max_batch_size_samples", 1, "must be at least 2"),
        ("prefix_max_batch_size_samples", 0, "must be positive"),
    ],
)
def test_benchmark_rejects_invalid_sampling_limits(tmp_path, field, value, message):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    config = {"output_path": str(tmp_path / "out.json"), field: value}
    vllm_config = SimpleNamespace(additional_config={"benchmark": config})

    with pytest.raises(ValueError, match=message):
        VllmBenchScheduler._bench_init(stub, vllm_config)


def _prefill_grid_stub(
    *,
    block_size: int = 8,
    num_gpu_blocks: int = 64,
):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_grid = []
    stub._bench_config = BenchmarkConfig()
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.cache_config = SimpleNamespace(num_gpu_blocks=num_gpu_blocks)
    stub.block_size = block_size
    stub._bench_hash_block_size = block_size
    stub._bench_prefill_capture_sizes = [8, 16]
    stub._bench_prefill_cudagraph_mode = "PIECEWISE"
    stub.num_lookahead_tokens = 0
    stub.num_spec_tokens = 0
    _install_test_capacity_preflight(
        stub,
        _benchmark_capacity(
            max_model_len=stub.max_model_len,
            max_num_scheduled_tokens=stub.max_num_scheduled_tokens,
            max_num_running_reqs=stub.max_num_running_reqs,
            usable_blocks_without_watermark=num_gpu_blocks - 1,
        ),
    )
    return stub


def test_cudagraph_axis_keeps_all_boundaries_and_geometric_tail():
    assert scheduler_module._cudagraph_axis_points([1, 2, 4, 8], 32) == [
        1,
        2,
        3,
        4,
        5,
        8,
        9,
        16,
        32,
    ]


def test_uniform_axis_limit_retains_endpoints_and_evenly_removes_middle():
    values = list(range(10))

    assert scheduler_module._uniformly_limit_axis(values, 4) == [
        0,
        3,
        6,
        9,
    ]
    assert scheduler_module._uniformly_limit_axis(values, 10) == values
    with pytest.raises(ValueError, match="at least 2"):
        scheduler_module._uniformly_limit_axis(values, 1)


def test_cudagraph_axis_limit_preserves_eager_tail_below_twenty_percent():
    capture_sizes = list(range(1, 41))
    candidates = scheduler_module._cudagraph_axis_points(capture_sizes, 80)

    assert candidates == [*range(1, 42), 80]
    assert scheduler_module._limit_cudagraph_axis(candidates, capture_sizes, 4) == [1, 40, 41, 80]


def test_cudagraph_axis_limit_preserves_eager_tail_at_twenty_percent():
    capture_sizes = list(range(1, 9))
    candidates = scheduler_module._cudagraph_axis_points(capture_sizes, 10)

    assert candidates == list(range(1, 11))
    assert scheduler_module._limit_cudagraph_axis(candidates, capture_sizes, 5) == [1, 5, 8, 9, 10]


def test_cudagraph_axis_limit_uniformly_samples_tail_above_twenty_percent():
    capture_sizes = [8]
    candidates = scheduler_module._cudagraph_axis_points(capture_sizes, 64)

    assert candidates == [8, 9, 16, 32, 64]
    assert scheduler_module._limit_cudagraph_axis(candidates, capture_sizes, 3) == [8, 16, 64]


def test_cudagraph_axis_appends_exact_non_power_of_two_limit():
    assert scheduler_module._cudagraph_axis_points([256], 1000) == [
        256,
        257,
        512,
        1000,
    ]


def test_cudagraph_axis_does_not_add_eager_tail_below_larger_capture():
    assert scheduler_module._cudagraph_axis_points([8, 64], 32) == [
        8,
        9,
        32,
    ]


def test_iteration_totals_are_distributed_evenly_and_exactly():
    assert scheduler_module._balanced_partition(513, 4) == [
        129,
        128,
        128,
        128,
    ]
    assert scheduler_module._balanced_partition(40, 3, unit=8, minimum_units=1) == [16, 16, 8]
    assert VllmBenchScheduler._bench_decode_context_lengths(10, 3) == [4, 3, 3]


def test_prefill_grid_uses_total_tokens_and_piecewise_boundaries():
    stub = _prefill_grid_stub()

    VllmBenchScheduler._bench_generate_prefill_grid(stub)

    total_tokens = {point.total_prefill_tokens for point in stub._bench_grid}
    assert total_tokens == {8, 9, 16, 17, 32, 40}
    assert any(point.total_kv_read_tokens == 0 for point in stub._bench_grid)
    assert any(point.total_kv_read_tokens > 0 for point in stub._bench_grid)
    assert all(
        sum(VllmBenchScheduler._bench_prefill_new_token_lengths(point.total_prefill_tokens, point.batch_size))
        == point.total_prefill_tokens
        for point in stub._bench_grid
    )
    post_capture = next(
        point for point in stub._bench_grid if point.total_prefill_tokens == 9 and point.batch_size == 1
    )
    assert post_capture.expected_capture_size == 16
    assert post_capture.padding_tokens == 7
    assert post_capture.sample_reasons == ["post_capture"]
    eager_tail = next(point for point in stub._bench_grid if point.total_prefill_tokens == 32 and point.batch_size == 1)
    assert eager_tail.expected_capture_size is None
    assert eager_tail.expected_cudagraph_mode == "NONE"
    assert eager_tail.sample_reasons == ["eager_tail", "geometric_tail"]
    engine_limit = next(
        point for point in stub._bench_grid if point.total_prefill_tokens == 40 and point.batch_size == 1
    )
    assert engine_limit.sample_reasons == ["eager_tail", "engine_limit"]


def test_prefill_grid_applies_the_sample_limit_after_block_alignment():
    """Hybrid align mode adds whole-block totals to the new-token axis; the
    configured sample limit bounds the combined axis, so the aligned candidates
    cannot grow the grid past ``prefill_max_new_token_samples``."""
    stub = _prefill_grid_stub(num_gpu_blocks=512)
    stub.max_num_scheduled_tokens = 40
    stub._bench_prefill_capture_sizes = list(range(1, 41))
    stub._bench_config.prefill_max_new_token_samples = 4
    stub._bench_config.prefill_max_kv_read_token_samples = 3
    stub._bench_config.prefix_max_batch_size_samples = 1
    stub.need_mamba_block_aligned_split = True
    stub.cache_config.block_size = stub.block_size
    # whole-block chunks pass the align-mode split unchanged
    stub._mamba_block_aligned_split = lambda request, new_tokens, **_: new_tokens
    block_size = int(stub.block_size)
    aligned = list(range(2 * block_size, 41, block_size))
    assert aligned, "fixture must leave room for whole-block totals"
    assert VllmBenchScheduler._bench_block_aligned_prefill_axis(stub, [1, 40], 40) == sorted({1, 40, *aligned})

    VllmBenchScheduler._bench_generate_prefill_grid(stub)

    totals = sorted({point.total_prefill_tokens for point in stub._bench_grid})
    assert len(totals) <= 4


def test_prefill_grid_uniformly_limits_new_tokens_batch_and_kv_axes():
    stub = _prefill_grid_stub(num_gpu_blocks=512)
    stub.max_num_scheduled_tokens = 40
    stub._bench_prefill_capture_sizes = list(range(1, 41))
    stub._bench_config.prefill_max_new_token_samples = 4
    stub._bench_config.prefill_max_kv_read_token_samples = 3
    stub._bench_config.prefix_max_batch_size_samples = 1

    VllmBenchScheduler._bench_generate_prefill_grid(stub)

    assert sorted({point.total_prefill_tokens for point in stub._bench_grid}) == [
        1,
        14,
        27,
        40,
    ]
    assert {point.batch_size for point in stub._bench_grid} == {1}
    for total_tokens in (1, 14, 27, 40):
        points = [
            point.total_kv_read_tokens for point in stub._bench_grid if point.total_prefill_tokens == total_tokens
        ]
        assert len(points) <= 3
        assert points[0] == VllmBenchScheduler._bench_max_prefill_kv_read_tokens(stub, total_tokens, 1)
        assert points[-1] == 0


def test_prefill_grid_runs_larger_workload_coordinates_first():
    stub = _prefill_grid_stub(num_gpu_blocks=512)

    VllmBenchScheduler._bench_generate_prefill_grid(stub)

    coordinates = [
        (
            point.total_prefill_tokens,
            point.batch_size,
            point.total_kv_read_tokens,
        )
        for point in stub._bench_grid
    ]
    assert coordinates == sorted(coordinates, reverse=True)


def test_prefill_grid_uses_common_attention_dp_capacity():
    larger_rank = _prefill_grid_stub(num_gpu_blocks=64)
    smaller_rank = _prefill_grid_stub(num_gpu_blocks=48)
    common = _benchmark_capacity(
        max_model_len=96,
        max_num_scheduled_tokens=40,
        max_num_running_reqs=8,
        usable_blocks_without_watermark=47,
        usable_blocks_with_watermark=47,
    )
    larger_rank._bench_negotiated_capacity = common
    smaller_rank._bench_negotiated_capacity = common

    VllmBenchScheduler._bench_generate_prefill_grid(larger_rank)
    VllmBenchScheduler._bench_generate_prefill_grid(smaller_rank)

    larger_grid = [point.__dict__ for point in larger_rank._bench_grid]
    smaller_grid = [point.__dict__ for point in smaller_rank._bench_grid]
    assert larger_grid == smaller_grid

    for stub in (larger_rank, smaller_rank):
        stub._bench_negotiated_capacity = None
        assert all(
            VllmBenchScheduler._bench_prefill_point_feasible(
                stub,
                point.total_prefill_tokens,
                point.batch_size,
                point.total_kv_read_tokens,
            )
            for point in stub._bench_grid
        )


def test_explicit_prefill_point_uses_negotiated_scheduled_token_limit():
    """An explicit point at the negotiated ``max_num_scheduled_tokens`` must
    get identical cudagraph metadata on every rank regardless of the rank's
    local limit — otherwise ``sample_reasons`` (engine_limit vs
    geometric_tail) and therefore the per-point digests diverge."""
    at_limit_rank = _prefill_grid_stub()
    above_limit_rank = _prefill_grid_stub()
    above_limit_rank.max_num_scheduled_tokens = 48
    common = _benchmark_capacity(
        max_model_len=128,
        max_num_scheduled_tokens=40,
        max_num_running_reqs=8,
        usable_blocks_without_watermark=63,
    )
    candidate = PrefillPointCandidate(total_prefill_tokens=40, batch_size=1, total_kv_read_tokens=0)

    points = []
    for stub in (at_limit_rank, above_limit_rank):
        stub._bench_negotiated_capacity = common
        points.append(VllmBenchScheduler._bench_materialize_prefill_candidate(stub, candidate, "points[0]"))

    assert points[0] == points[1]
    assert "engine_limit" in points[0].sample_reasons
    assert "geometric_tail" not in points[1].sample_reasons


def test_agg_grid_contains_piecewise_prefill_then_full_decode_points():
    stub = _prefill_grid_stub()
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_grid_error = None
    stub._bench_feasible_max_decode_batch_size = 0
    stub._bench_config.mode = "agg"
    stub._bench_explicit_points = None
    stub._bench_decode_capture_sizes = [1, 2, 4, 8]
    stub._bench_decode_cudagraph_mode = "FULL"

    VllmBenchScheduler._bench_build_grid(stub)

    points = list(stub._bench_grid)
    point_types = [point.point_type for point in points]
    first_decode = point_types.index("decode")
    assert all(point_type == "prefill" for point_type in point_types[:first_decode])
    assert all(point_type == "decode" for point_type in point_types[first_decode:])
    assert {
        point.expected_cudagraph_mode
        for point in points
        if point.point_type == "prefill" and point.expected_capture_size is not None
    } == {"PIECEWISE"}
    assert {
        point.expected_cudagraph_mode
        for point in points
        if point.point_type == "prefill" and point.expected_capture_size is None
    } == {"NONE"}
    assert {point.expected_cudagraph_mode for point in points if point.point_type == "decode"} == {"FULL"}


def test_agg_eager_warmups_stay_contiguous_with_their_phase():
    """``_bench_pop_next()`` treats a type mismatch at the queue front as
    "phase complete", so eager warmups of both types prepended as a single
    run would end PREFILL_SWEEP at the first decode warmup and DECODE_SWEEP
    at the first real prefill point, silently dropping every real point."""
    stub = _prefill_grid_stub()
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_grid_error = None
    stub._bench_results = []
    stub._bench_feasible_max_decode_batch_size = 0
    stub._bench_config.mode = "agg"
    stub._bench_explicit_points = None
    # Captures end below the feasible max batch so decode also has eager
    # shapes; prefill already has them (max tokens 40 > largest capture 16).
    stub._bench_decode_capture_sizes = [1, 2, 4]
    stub._bench_decode_cudagraph_mode = "FULL"

    VllmBenchScheduler._bench_build_grid(stub)

    points = list(stub._bench_grid)
    warmup_types = {
        point.point_type for point in points if scheduler_module.EAGER_WARMUP_REASON in point.sample_reasons
    }
    assert warmup_types == {"prefill", "decode"}, "need warmups on both phases"

    # Drain the grid exactly as the phase machine does: prefill until the
    # front stops matching, then decode.
    drained = 0
    for phase in ("prefill", "decode"):
        while VllmBenchScheduler._bench_pop_next(stub, phase) is not None:
            drained += 1
    assert not stub._bench_grid, "phase transitions must consume every point"
    assert drained == len(points)


def test_prefill_kv_read_ladder_is_total_block_aligned():
    stub = _prefill_grid_stub(block_size=8)

    points = VllmBenchScheduler._bench_prefill_kv_read_points(stub, 16, 3)

    assert points == [0, 24, 32, 64, 128, 256, 360]
    assert all(total % stub._bench_hash_block_size == 0 for total in points)
    for total in points[1:]:
        per_request = VllmBenchScheduler._bench_prefill_kv_read_lengths(stub, total, 3)
        assert sum(per_request) == total
        assert max(per_request) - min(per_request) <= stub._bench_hash_block_size


def test_prefill_kv_read_ladder_is_uniformly_limited_with_endpoints():
    stub = _prefill_grid_stub(block_size=8)
    stub._bench_config.prefill_max_kv_read_token_samples = 4

    assert VllmBenchScheduler._bench_prefill_kv_read_points(stub, 16, 3) == [
        0,
        32,
        128,
        360,
    ]


def test_decode_kv_read_ladder_keeps_every_power_of_two_and_exact_maximum():
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)

    # Presets 9 (all ctx=1) and 16 (mixed ctx 1/2) both measure at 18 after
    # the admission clamp, so they normalize into a single steady coordinate;
    # every preset at or above 2 * batch_size keeps its exact value.
    assert VllmBenchScheduler._bench_decode_kv_read_points(stub, 9) == [
        18,
        32,
        64,
        128,
        256,
        512,
        999,
    ]


def test_decode_kv_read_points_are_normalized_steady_coordinates():
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)

    for batch_size in (1, 8, 24):
        points = VllmBenchScheduler._bench_decode_kv_read_points(stub, batch_size)
        assert points, f"batch_size={batch_size} produced an empty ladder"
        assert len(points) == len(set(points))
        assert points[0] == 2 * batch_size
        assert all(VllmBenchScheduler._bench_decode_steady_kv_tokens(batch_size, value) == value for value in points), (
            "normalization must be idempotent: labels equal measured coordinates"
        )


def test_decode_kv_read_points_merge_colliding_sub_2b_presets():
    # Non-power-of-two batch: presets 24 (all ctx=1) and 32 (8 ctx=2 +
    # 16 ctx=1) both measure at 48, a coordinate absent from the raw preset
    # ladder. They must collapse into one point instead of duplicating it.
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)

    assert VllmBenchScheduler._bench_decode_steady_kv_tokens(24, 24) == 48
    assert VllmBenchScheduler._bench_decode_steady_kv_tokens(24, 32) == 48

    points = VllmBenchScheduler._bench_decode_kv_read_points(stub, 24)
    assert 48 in points
    assert 24 not in points
    assert 32 not in points
    assert points.count(48) == 1


def test_decode_kv_read_ladder_boundaries_at_model_len_floor():
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)

    # max_model_len=4 bounds every request to ctx=2, so max_kv is exactly
    # 2 * batch_size and the ladder collapses to that single steady point.
    stub.max_model_len = 4
    assert VllmBenchScheduler._bench_decode_kv_read_points(stub, 4) == [8]

    # Below the two-step floor (ctx=2 needs max(ctx, 2) + 2 slots) no point
    # is feasible: the ladder must be empty rather than emit a normalized
    # coordinate above the validated maximum.
    stub.max_model_len = 3
    assert VllmBenchScheduler._bench_decode_kv_read_points(stub, 4) == []


def test_decode_grid_uniformly_limits_batch_and_kv_axes():
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)
    stub._bench_decode_capture_sizes = list(range(1, 64))
    stub._bench_config.decode_max_batch_size_samples = 4
    stub._bench_config.decode_max_kv_read_token_samples = 3

    VllmBenchScheduler._bench_generate_decode_grid(stub)

    assert sorted({point.batch_size for point in stub._bench_grid}) == [1, 22, 42, 63]
    for batch_size in (1, 22, 42, 63):
        sampled = [point.total_kv_read_tokens for point in stub._bench_grid if point.batch_size == batch_size]
        full_axis = VllmBenchScheduler._bench_decode_kv_read_points(stub, batch_size)
        assert len(sampled) <= 3
        assert sampled[0] == full_axis[0]
        assert sampled[-1] == full_axis[-1]


def test_prefill_kv_read_ladder_falls_back_to_miss_when_cache_is_disabled():
    stub = _prefill_grid_stub(block_size=8)
    stub.cache_config.enable_prefix_caching = False

    assert VllmBenchScheduler._bench_prefill_kv_read_points(stub, 16, 3) == [0]


def test_prefill_batch_axis_keeps_first_configured_number_of_samples():
    stub = _prefill_grid_stub(
        block_size=8,
        num_gpu_blocks=8,
    )

    assert VllmBenchScheduler._bench_prefill_batch_sizes(stub, 10) == [1, 2, 4]

    stub._bench_config.prefix_max_batch_size_samples = 4
    assert VllmBenchScheduler._bench_prefill_batch_sizes(stub, 10) == [
        1,
        2,
        4,
        7,
    ]


def test_prefill_batch_axis_filters_per_request_model_length():
    stub = _prefill_grid_stub()
    stub.max_model_len = 5

    assert not VllmBenchScheduler._bench_prefill_point_feasible(stub, 8, 1, 0)
    assert VllmBenchScheduler._bench_prefill_point_feasible(stub, 8, 2, 0)
    assert VllmBenchScheduler._bench_prefill_batch_sizes(stub, 8) == [2, 4, 8]


def test_prefill_batch_grid_uses_live_free_block_count_after_manager_reservations():
    stub = _prefill_grid_stub(
        block_size=8,
        num_gpu_blocks=100,
    )
    stub.kv_cache_manager = SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: 7))

    # The live pool, rather than configured capacity, determines the legal max.
    assert VllmBenchScheduler._bench_prefill_batch_sizes(stub, 10) == [1, 2, 4]


def test_prefill_kv_read_grid_accounts_for_eagle_cache_block_drop():
    stub = _prefill_grid_stub(block_size=8)
    stub.kv_cache_manager = SimpleNamespace(use_eagle=True)

    assert VllmBenchScheduler._bench_prefill_kv_read_points(stub, 8, 1) == [0]

    points = VllmBenchScheduler._bench_prefill_kv_read_points(stub, 40, 1)
    assert points[0] == 0
    assert all(point % 8 == 0 for point in points)
    assert VllmBenchScheduler._bench_seed_prompt_len(stub, 16) == 24

    # The extra seed block must also fit under max_model_len.
    assert VllmBenchScheduler._bench_prefill_kv_read_points(stub, 9, 1)[-1] == 112


def test_prefill_eagle_kv_read_requires_more_than_one_drop_block_per_request():
    stub = _prefill_grid_stub(block_size=8)
    stub.kv_cache_manager = SimpleNamespace(use_eagle=True)

    assert not VllmBenchScheduler._bench_prefill_point_feasible(stub, 17, 2, 16)
    assert VllmBenchScheduler._bench_prefill_point_feasible(stub, 18, 2, 16)


def test_prefill_eagle_partial_hash_hit_uses_hash_drop_granularity():
    stub = _prefill_grid_stub(block_size=16)
    stub._bench_hash_block_size = 8
    stub.kv_cache_manager = SimpleNamespace(
        use_eagle=True,
        coordinator=SimpleNamespace(enable_partial_hash_hits=True),
    )

    assert VllmBenchScheduler._bench_eagle_cache_drop_tokens(stub) == 8
    assert VllmBenchScheduler._bench_seed_prompt_len(stub, 16) == 24
    assert not VllmBenchScheduler._bench_prefill_point_feasible(stub, 8, 1, 8)
    assert VllmBenchScheduler._bench_prefill_point_feasible(stub, 9, 1, 8)


def test_prefill_fake_seed_feasibility_uses_uncapped_allocation():
    stub = _prefill_grid_stub(block_size=8)
    stub._bench_prefill_blocks_per_req = MagicMock(return_value=1)
    stub._bench_blocks_per_req = MagicMock(return_value=1)
    stub._bench_usable_blocks = MagicMock(return_value=8)

    assert VllmBenchScheduler._bench_prefill_point_feasible(stub, 8, 1, 8)

    stub._bench_blocks_per_req.assert_called_once_with(
        8,
        has_cache_hit=False,
        apply_admission_cap=False,
    )


def test_mamba_connector_uses_scheduler_per_group_cache_lookup():
    stub = _prefill_grid_stub(block_size=8)
    coordinator = SimpleNamespace(find_longest_cache_hit_per_group=MagicMock(return_value=(([], []), (16, 8))))
    stub.kv_cache_manager = SimpleNamespace(
        use_eagle=True,
        coordinator=coordinator,
        get_computed_blocks=MagicMock(side_effect=AssertionError("wrong lookup")),
    )
    stub.connector = object()
    stub.has_mamba_layers = True
    request = SimpleNamespace(block_hashes=[b"hash"], num_tokens=40)

    assert VllmBenchScheduler._bench_eagle_cache_drop_tokens(stub) == 0
    assert VllmBenchScheduler._bench_seed_prompt_len(stub, 16) == 16
    assert VllmBenchScheduler._bench_cached_kv_read_tokens(stub, request) == 16
    coordinator.find_longest_cache_hit_per_group.assert_called_once_with(request.block_hashes, request.num_tokens - 1)


def test_prefill_kv_read_validation_does_not_record_prefix_cache_stats():
    stub = _prefill_grid_stub(block_size=8)
    coordinator = SimpleNamespace(find_longest_cache_hit=MagicMock(return_value=(([],), 16, 0)))
    get_computed_blocks = MagicMock(side_effect=AssertionError("stats-recording lookup should not be used"))
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=coordinator,
        get_computed_blocks=get_computed_blocks,
    )
    stub.connector = None
    stub.has_mamba_layers = False
    request = SimpleNamespace(block_hashes=[b"hash"], num_tokens=40)

    assert VllmBenchScheduler._bench_cached_kv_read_tokens(stub, request) == 16
    coordinator.find_longest_cache_hit.assert_called_once_with(request.block_hashes, request.num_tokens - 1)
    get_computed_blocks.assert_not_called()


def test_prefill_kv_read_uses_fake_cache_and_measures_immediately():
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_grid = deque([point])
    stub._bench_config = SimpleNamespace(mode="prefill")
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub._bench_drain_pending = False
    stub._bench_seq = 7
    stub._bench_hash_block_size = 8
    stub._schedule_times = deque()
    stub.requests = {}
    stub._bench_sync_pending = False
    stub.kv_cache_manager = SimpleNamespace(new_step_starts=MagicMock())

    calls = []

    def inject(**kwargs):
        calls.append(kwargs)
        stub._bench_active_req_ids.add(f"request-{len(calls)}")
        return len(kwargs["prompt_lens"])

    stub._bench_inject_prefill = inject
    stub._bench_cache_fake_prefixes = MagicMock(return_value=True)

    VllmBenchScheduler._bench_step_prefill(stub)

    # The measured point carries the prefill provenance stamp.
    assert stub._bench_current_point == replace(point, sample_reasons=[*point.sample_reasons, "prefill_fake_prefix"])
    assert VllmBenchScheduler._kvwarm_seed_regime(stub, stub._bench_current_point) == "fake_prefix"
    seed_salts = stub._bench_cache_fake_prefixes.call_args.kwargs["cache_salts"]
    assert len(seed_salts) == point.batch_size
    assert len(set(seed_salts)) == point.batch_size
    stub._bench_cache_fake_prefixes.assert_called_once_with(
        prefix_lengths=[16, 16, 8],
        cache_salts=seed_salts,
        content_salts=stub._bench_cache_fake_prefixes.call_args.kwargs["content_salts"],
    )
    stub.kv_cache_manager.new_step_starts.assert_called_once_with()
    assert calls == [
        {
            "prompt_lens": [25, 24, 16],
            "max_tokens": 1,
            "cache_salts": seed_salts,
            "expected_kv_read_tokens": [16, 16, 8],
            "content_salts": stub._bench_cache_fake_prefixes.call_args.kwargs["content_salts"],
        }
    ]
    assert stub._bench_sync_pending is True


def _realseed_prefill_stub(point, monkeypatch, seq=0, drop=0, points=None):
    monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", "on")
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_grid = deque(points if points is not None else [point])
    stub._bench_config = SimpleNamespace(mode="prefill")
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub._bench_drain_pending = False
    stub._bench_seq = seq
    stub._bench_hash_block_size = 8
    stub._schedule_times = deque()
    stub._bench_skipped_points = []
    stub._bench_results = []
    stub._bench_sync_pending = False
    stub.requests = {}
    stub.kv_cache_manager = SimpleNamespace(new_step_starts=MagicMock())
    stub._bench_eagle_cache_drop_tokens = lambda: drop
    # Injective, prefix-consistent content: a fresh id per salt, repeated.
    ids: dict[str, int] = {}
    stub._salts_requested = []

    def synthetic(salt, n):
        stub._salts_requested.append(salt)
        return [ids.setdefault(salt, 100 + len(ids))] * n

    stub._bench_synthetic_token_ids = synthetic
    stub._bench_cache_fake_prefixes = MagicMock(
        side_effect=AssertionError("fake prefix path must not run under real-seed")
    )
    calls = []

    def inject(**kwargs):
        calls.append(kwargs)
        return len(kwargs["prompt_lens"])

    stub._bench_inject_prefill = inject
    return stub, calls


def _stamped(point, reason="prefill_real_seed"):
    return replace(point, sample_reasons=[*point.sample_reasons, reason])


def test_prefill_real_seed_stages_warms_then_measures(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)

    # Shot 1: staging computes the seeded prefixes (unbooked, one fixed salt
    # per slot); the stamped point is parked.
    VllmBenchScheduler._bench_step_prefill(stub)
    chain = stub._bench_rsc[3]
    assert chain["salts"] == [
        "__bench_rsc_bp3_slot0",
        "__bench_rsc_bp3_slot1",
        "__bench_rsc_bp3_slot2",
    ]
    assert calls == [{"prompt_lens": [16, 16, 8], "max_tokens": 1, "cache_salts": chain["salts"]}]
    assert stub._bench_current_point is None
    assert stub._bench_realseed_ready[0] == _stamped(point)
    assert stub._bench_sync_pending is False

    # Shot 2: same-shape warm pass, unbooked; chain depth recorded.
    VllmBenchScheduler._bench_step_prefill(stub)
    assert chain["depth"] == [16, 16, 8]
    warm = calls[1]
    assert warm["prompt_lens"] == [25, 24, 16]
    assert warm["cache_salts"] == chain["salts"]
    assert "expected_kv_read_tokens" not in warm
    prefix_ids = [stub._bench_synthetic_token_ids(s, 1)[0] for s in chain["salts"]]
    for slot, prompt in enumerate(warm["prompt_token_ids_list"]):
        kv = [16, 16, 8][slot]
        assert prompt[:kv] == [prefix_ids[slot]] * kv, "seeded prefix must lead"
        assert len(prompt) == warm["prompt_lens"][slot]
    assert stub._bench_current_point is None
    assert stub._bench_realseed_stage == "measure"

    # Shot 3: measured pass validates the hit; the fresh tail comes from a
    # different salt than the warm tail.
    VllmBenchScheduler._bench_step_prefill(stub)
    measured = calls[2]
    assert measured["prompt_lens"] == [25, 24, 16]
    assert measured["expected_kv_read_tokens"] == [16, 16, 8]
    assert measured["cache_salts"] == chain["salts"]
    assert [p[:8] for p in measured["prompt_token_ids_list"]] == [p[:8] for p in warm["prompt_token_ids_list"]]
    assert any("rswarm" in s for s in stub._salts_requested)
    assert any(":rsm:" in s for s in stub._salts_requested)
    assert measured["prompt_token_ids_list"][0][16:] != warm["prompt_token_ids_list"][0][16:]
    assert stub._bench_current_point == _stamped(point)
    assert VllmBenchScheduler._kvwarm_seed_regime(stub, stub._bench_current_point) == "real_prefix"
    assert stub._bench_sync_pending is True
    assert stub._bench_realseed_ready is None
    assert stub._bench_realseed_stage == "warm"
    stub._bench_cache_fake_prefixes.assert_not_called()
    # Seeded blocks have a producer (the staging/warm passes), so the fake
    # path's same-step hit guard must not be touched here.
    stub.kv_cache_manager.new_step_starts.assert_not_called()


def test_prefill_real_seed_measured_prompt_covers_eagle_drop_block(monkeypatch):
    """Under EAGLE/MTP the lookup drops the last matched block, so the chain
    holds kv+drop tokens and the measured prompt must reproduce all of them
    for the hit to come back as exactly kv."""
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=48,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch, drop=8)
    VllmBenchScheduler._bench_step_prefill(stub)  # staging
    assert calls[0]["prompt_lens"] == [24, 24, 16]
    VllmBenchScheduler._bench_step_prefill(stub)  # warm
    VllmBenchScheduler._bench_step_prefill(stub)  # measured
    measured = calls[2]
    chain = stub._bench_rsc[3]
    assert chain["depth"] == [24, 24, 16]
    # new tokens 48 -> [16, 16, 16]; kv 40 -> [16, 16, 8]; prompt = new + kv.
    assert measured["prompt_lens"] == [32, 32, 24]
    assert measured["expected_kv_read_tokens"] == [16, 16, 8]
    prefix_ids = [stub._bench_synthetic_token_ids(s, 1)[0] for s in chain["salts"]]
    for slot, (prompt, seed_len, total) in enumerate(
        zip(measured["prompt_token_ids_list"], [24, 24, 16], [32, 32, 24], strict=False)
    ):
        assert prompt[:seed_len] == [prefix_ids[slot]] * seed_len
        assert len(prompt) == total
        assert prompt[seed_len] != prefix_ids[slot], "tail is fresh content"


def test_prefill_real_seed_staging_skips_zero_kv_slots(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=32,
        batch_size=3,
        rows=[[9, 0], [8, 16], [8, 16]],
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    VllmBenchScheduler._bench_step_prefill(stub)  # staging
    chain = stub._bench_rsc[3]
    assert calls[0]["prompt_lens"] == [16, 16], "no empty prompt is injected"
    assert calls[0]["cache_salts"] == chain["salts"][1:]
    assert stub._bench_realseed_ready is not None
    VllmBenchScheduler._bench_step_prefill(stub)  # warm
    VllmBenchScheduler._bench_step_prefill(stub)  # measured
    measured = calls[2]
    assert measured["expected_kv_read_tokens"] == [0, 16, 16]
    assert measured["prompt_lens"] == [9, 24, 24]
    assert len(measured["prompt_token_ids_list"][0]) == 9
    assert stub._bench_sync_pending is True


def test_prefill_real_seed_skips_staging_when_chain_is_deep_enough(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    chain = VllmBenchScheduler._bench_realseed_chain(stub, 3)
    chain["depth"] = [64, 64, 64]

    VllmBenchScheduler._bench_step_prefill(stub)

    assert calls == [], "a chain deeper than the point computes nothing"
    assert stub._bench_realseed_ready[0] == _stamped(point)
    assert chain["depth"] == [64, 64, 64]
    assert stub._bench_realseed_staged is False


def test_prefill_real_seed_reuses_chain_across_points_of_same_batch(monkeypatch):
    a = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    b = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=80,
        batch_size=3,
    )
    c = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=24,
        batch_size=3,
    )
    d = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=20,
        total_kv_read_tokens=40,
        batch_size=2,
    )
    stub, calls = _realseed_prefill_stub(a, monkeypatch, points=[a, b, c, d])
    for _ in range(3):  # a: staging, warm, measured
        VllmBenchScheduler._bench_step_prefill(stub)
    stub._bench_current_point = None  # the measured requests have drained
    VllmBenchScheduler._bench_step_prefill(stub)  # b: staging with the same salts
    chain = stub._bench_rsc[3]
    assert calls[3]["prompt_lens"] == [32, 24, 24]
    assert calls[3]["cache_salts"] == chain["salts"]
    for _ in range(2):
        VllmBenchScheduler._bench_step_prefill(stub)
    assert chain["depth"] == [32, 24, 24]
    stub._bench_current_point = None
    n = len(calls)
    VllmBenchScheduler._bench_step_prefill(stub)  # c: shallower, no staging
    assert len(calls) == n and stub._bench_realseed_staged is False
    VllmBenchScheduler._bench_step_prefill(stub)  # c: warm
    VllmBenchScheduler._bench_step_prefill(stub)  # c: measured
    assert calls[-1]["expected_kv_read_tokens"] == [8, 8, 8]
    assert calls[-1]["cache_salts"] == chain["salts"]
    assert chain["depth"] == [32, 24, 24], "depth is never lowered"
    stub._bench_current_point = None
    VllmBenchScheduler._bench_step_prefill(stub)  # d: other batch size, own chain
    assert calls[-1]["cache_salts"] == [
        "__bench_rsc_bp2_slot0",
        "__bench_rsc_bp2_slot1",
    ]
    assert stub._bench_rsc[2]["depth"] == [0, 0]


def test_prefill_real_seed_staging_failure_skips_point(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    stub._bench_inject_prefill = MagicMock(return_value=0)

    VllmBenchScheduler._bench_step_prefill(stub)

    skipped = stub._bench_skipped_points[0]
    assert skipped.reason == "real_seed_injection_failed"
    assert VllmBenchScheduler._kvwarm_seed_regime(stub, skipped.point) == "real_prefix"
    assert getattr(stub, "_bench_realseed_ready", None) is None
    assert stub._bench_current_point is None


def test_prefill_real_seed_explicit_point_failure_raises(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
        sample_reasons=["explicit"],
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    stub._bench_inject_prefill = MagicMock(return_value=0)
    with pytest.raises(RuntimeError, match="real_seed_injection_failed"):
        VllmBenchScheduler._bench_step_prefill(stub)


def test_prefill_real_seed_validation_miss_restages_once_then_skips(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    VllmBenchScheduler._bench_step_prefill(stub)  # staging
    VllmBenchScheduler._bench_step_prefill(stub)  # warm
    chain = stub._bench_rsc[3]

    def miss(**kwargs):
        calls.append(kwargs)
        return 0 if "expected_kv_read_tokens" in kwargs else len(kwargs["prompt_lens"])

    stub._bench_inject_prefill = miss
    VllmBenchScheduler._bench_step_prefill(stub)  # measured: hit validation misses
    # Healed: the chain is forgotten and re-staged, the point is parked again.
    assert stub._bench_skipped_points == []
    assert calls[-1] == {
        "prompt_lens": [16, 16, 8],
        "max_tokens": 1,
        "cache_salts": chain["salts"],
    }
    assert stub._bench_realseed_ready[0] == _stamped(point)
    assert stub._bench_realseed_stage == "warm"
    VllmBenchScheduler._bench_step_prefill(stub)  # warm again
    VllmBenchScheduler._bench_step_prefill(stub)  # measured misses again -> skip
    assert stub._bench_skipped_points[0].reason == "real_seed_cache_validation_failed"
    assert VllmBenchScheduler._kvwarm_seed_regime(stub, stub._bench_skipped_points[0].point) == "real_prefix"
    assert stub._bench_current_point is None
    assert stub._bench_realseed_ready is None
    assert stub._bench_sync_pending is False


def test_prefill_real_seed_waits_for_each_shot_to_drain(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)

    def inject(**kwargs):
        calls.append(kwargs)
        for i in range(len(kwargs["prompt_lens"])):
            rid = f"req-{len(calls)}-{i}"
            stub._bench_active_req_ids.add(rid)
            stub.requests[rid] = object()
        return len(kwargs["prompt_lens"])

    stub._bench_inject_prefill = inject
    stub._bench_point_deadline = 0.0
    stub._bench_stop_requested = False
    stub._kvwarm_borrowed_ids = set()
    stub.finish_requests = MagicMock()
    stub._bench_transition_to_timeout_done = lambda: False

    VllmBenchScheduler._bench_step_prefill(stub)  # staging injected
    assert len(calls) == 1
    VllmBenchScheduler._bench_step_prefill(stub)  # requests alive: nothing new
    assert len(calls) == 1 and stub._bench_realseed_stage == "warm"
    stub.requests.clear()  # staging requests finished
    VllmBenchScheduler._bench_step_prefill(stub)  # cleanup + drain requested
    assert stub._bench_drain_pending is True and len(calls) == 1
    VllmBenchScheduler._bench_step_prefill(stub)  # drained: warm shot
    assert len(calls) == 2 and stub._bench_realseed_stage == "measure"


def test_prefill_real_seed_parked_point_finishes_before_stop_boundary(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    VllmBenchScheduler._bench_step_prefill(stub)  # staging, point parked
    stub._bench_stop_at_timeout_boundary = MagicMock(return_value=True)
    VllmBenchScheduler._bench_step_prefill(stub)  # warm still runs
    VllmBenchScheduler._bench_step_prefill(stub)  # measured still runs
    assert len(calls) == 3 and stub._bench_sync_pending is True
    stub._bench_stop_at_timeout_boundary.assert_not_called()


def test_prefill_real_seed_staging_content_is_measured_prefix(monkeypatch):
    """The staging prompt is built inside _bench_inject_prefill from the
    slot salt; the measured prefix is built in the pending step from the
    same salt. Both must agree token for token (per DP rank)."""
    for dp_rank in (0, 1):
        created = []

        class FakeRequest:
            def __init__(self, request_id, prompt_token_ids, cache_salt, **kwargs):
                self.request_id = request_id
                self.prompt_token_ids = list(prompt_token_ids)
                self.cache_salt = cache_salt
                created.append(self)

        monkeypatch.setattr(scheduler_module, "Request", FakeRequest)
        monkeypatch.setattr(scheduler_module, "SamplingParams", lambda **kwargs: object())
        point = BenchmarkPoint(
            point_type="prefill",
            total_prefill_tokens=25,
            total_kv_read_tokens=40,
            batch_size=3,
        )
        stub, _ = _realseed_prefill_stub(point, monkeypatch)
        del stub._bench_inject_prefill  # use the real one
        del stub._bench_synthetic_token_ids  # use the real generator
        stub._bench_vocab_size = 1000
        stub._fpm_dp_rank = dp_rank
        stub._bench_block_hasher = None
        stub.add_request = MagicMock()
        stub._bench_cached_kv_read_tokens = lambda req: (16 if len(req.prompt_token_ids) > 16 else 8)

        VllmBenchScheduler._bench_step_prefill(stub)  # staging
        staged = {r.cache_salt: r.prompt_token_ids for r in created}
        created.clear()
        stub._bench_active_req_ids.clear()  # staging requests finished
        VllmBenchScheduler._bench_step_prefill(stub)  # warm
        stub._bench_active_req_ids.clear()
        VllmBenchScheduler._bench_step_prefill(stub)  # measured
        measured = created[-3:]
        for req, kv, total in zip(measured, [16, 16, 8], [25, 24, 16], strict=False):
            assert req.prompt_token_ids[:kv] == staged[req.cache_salt][:kv]
            assert len(req.prompt_token_ids) == total
        assert stub._bench_sync_pending is True


def test_prefill_real_seed_switch_parsing(monkeypatch):
    monkeypatch.delenv("DYN_BENCH_PREFILL_REAL_SEED", raising=False)
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    assert VllmBenchScheduler._bench_realseed_on(stub) is False
    for value in ("on", "1", "true", "ON"):
        monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", value)
        assert VllmBenchScheduler._bench_realseed_on(stub) is True
    monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", "off")
    assert VllmBenchScheduler._bench_realseed_on(stub) is False


def _realseed_layout_stub(*specs):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub.kv_cache_manager = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=type(spec, (), {})() if isinstance(spec, str) else spec) for spec in specs
            ]
        )
    )
    return stub


@pytest.mark.parametrize("value", [None, "auto", "AUTO"])
def test_prefill_real_seed_auto_follows_recurrent_state_layout(monkeypatch, value):
    """Synthetic prefix blocks carry no recurrent state, so a hybrid layout
    never hits them; auto seeds real KV there and keeps fake seeding for
    attention-only layouts."""
    if value is None:
        monkeypatch.delenv("DYN_BENCH_PREFILL_REAL_SEED", raising=False)
    else:
        monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", value)
    state_subclass = type("GatedDeltaStateSpec", (MambaSpec,), {})
    hybrid = _realseed_layout_stub("FullAttentionSpec", "MambaSpec")
    hybrid_subclass = _realseed_layout_stub("FullAttentionSpec", state_subclass.__new__(state_subclass))
    dense = _realseed_layout_stub("FullAttentionSpec", "SlidingWindowSpec")
    assert VllmBenchScheduler._bench_realseed_on(hybrid) is True
    assert VllmBenchScheduler._bench_realseed_on(hybrid_subclass) is True
    assert VllmBenchScheduler._bench_realseed_on(dense) is False


@pytest.mark.parametrize(("value", "expected"), [("off", False), ("0", False), ("on", True)])
def test_prefill_real_seed_explicit_value_overrides_layout(monkeypatch, value, expected):
    monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", value)
    hybrid = _realseed_layout_stub("FullAttentionSpec", "MambaSpec")
    dense = _realseed_layout_stub("FullAttentionSpec")
    assert VllmBenchScheduler._bench_realseed_on(hybrid) is expected
    assert VllmBenchScheduler._bench_realseed_on(dense) is expected


@pytest.mark.parametrize(("value", "expected"), [("auto", False), ("on", True)])
def test_prefill_real_seed_auto_stays_off_under_attention_dp(monkeypatch, value, expected):
    monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", value)
    hybrid = _realseed_layout_stub("FullAttentionSpec", "MambaSpec")
    hybrid._bench_dp_size = 2
    assert VllmBenchScheduler._bench_realseed_on(hybrid) is expected


def test_seed_regime_for_prefill_rows():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    base = BenchmarkPoint(point_type="prefill", total_prefill_tokens=8, total_kv_read_tokens=16)
    assert VllmBenchScheduler._kvwarm_seed_regime(stub, base) == "not_applicable"
    real = replace(base, sample_reasons=["prefill_real_seed"])
    fake = replace(base, sample_reasons=["prefill_fake_prefix"])
    assert VllmBenchScheduler._kvwarm_seed_regime(stub, real) == "real_prefix"
    assert VllmBenchScheduler._kvwarm_seed_regime(stub, fake) == "fake_prefix"
    # The stamp is part of the point digest the DP READY handshake compares,
    # so ranks that disagree on the switch fail loudly instead of mixing.
    assert types_module._benchmark_point_digest(real) != types_module._benchmark_point_digest(base)


def test_bench_inject_prefill_uses_explicit_prompt_token_ids(monkeypatch):
    created = []

    class FakeRequest:
        def __init__(self, request_id, prompt_token_ids, cache_salt, **kwargs):
            self.request_id = request_id
            self.prompt_token_ids = prompt_token_ids
            self.cache_salt = cache_salt
            created.append(self)

    monkeypatch.setattr(scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(scheduler_module, "SamplingParams", lambda **kwargs: object())
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_seq = 4
    stub._bench_block_hasher = None
    stub._bench_active_req_ids = set()
    stub._bench_synthetic_token_ids = MagicMock(
        side_effect=AssertionError("explicit prompts must bypass salt generation")
    )
    stub.add_request = MagicMock()

    injected = VllmBenchScheduler._bench_inject_prefill(
        stub,
        prompt_lens=[3, 2],
        max_tokens=1,
        cache_salts=["seed-0", "seed-1"],
        prompt_token_ids_list=[(7, 7, 9), [5, 6]],
    )

    assert injected == 2
    assert [r.prompt_token_ids for r in created] == [[7, 7, 9], [5, 6]]
    assert [r.cache_salt for r in created] == ["seed-0", "seed-1"]
    with pytest.raises(ValueError, match="prompt_token_ids_list must match"):
        VllmBenchScheduler._bench_inject_prefill(stub, prompt_lens=[3], max_tokens=1, prompt_token_ids_list=[[1], [2]])
    with pytest.raises(ValueError, match="entry length"):
        VllmBenchScheduler._bench_inject_prefill(stub, prompt_lens=[3], max_tokens=1, prompt_token_ids_list=[[1, 2]])


def test_prefill_fake_cache_validation_miss_skips_measured_point():
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_grid = deque([point])
    stub._bench_config = SimpleNamespace(mode="prefill")
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub._bench_drain_pending = False
    stub._bench_seq = 0
    stub._bench_hash_block_size = 8
    stub._schedule_times = deque()
    stub._bench_skipped_points = []
    stub.kv_cache_manager = SimpleNamespace(new_step_starts=MagicMock())
    stub._bench_cache_fake_prefixes = MagicMock(return_value=True)
    stub._bench_inject_prefill = MagicMock(return_value=0)

    VllmBenchScheduler._bench_step_prefill(stub)

    assert stub._bench_current_point is None
    assert stub._bench_skipped_points[0].reason == "fake_prefix_cache_validation_failed"
    seed_salts = stub._bench_cache_fake_prefixes.call_args.kwargs["cache_salts"]
    stub._bench_inject_prefill.assert_called_once_with(
        prompt_lens=[25, 24, 16],
        max_tokens=1,
        cache_salts=seed_salts,
        expected_kv_read_tokens=[16, 16, 8],
        content_salts=stub._bench_cache_fake_prefixes.call_args.kwargs["content_salts"],
    )


def test_fake_prefix_cache_allocates_caches_and_releases_blocks(monkeypatch):
    created_requests = []

    class FakeRequest:
        def __init__(self, request_id, prompt_token_ids, cache_salt, **kwargs):
            self.request_id = request_id
            self.prompt_token_ids = prompt_token_ids
            self.cache_salt = cache_salt
            created_requests.append(self)

    monkeypatch.setattr(scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(scheduler_module, "SamplingParams", lambda **kwargs: object())
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_seq = 4
    stub._bench_block_hasher = None
    stub.kv_cache_manager = SimpleNamespace(
        allocate_slots=MagicMock(side_effect=[object(), object(), object()]),
        free=MagicMock(),
        reset_prefix_cache=MagicMock(return_value=True),
    )

    assert VllmBenchScheduler._bench_cache_fake_prefixes(
        stub,
        prefix_lengths=[16, 16, 8],
        cache_salts=["salt-0", "salt-1", "salt-2"],
    )

    assert [req.request_id for req in created_requests] == [
        "__bench_fake_prefix_4",
        "__bench_fake_prefix_5",
        "__bench_fake_prefix_6",
    ]
    assert [len(req.prompt_token_ids) for req in created_requests] == [16, 16, 8]
    assert stub.kv_cache_manager.allocate_slots.call_args_list == [
        call(
            created_requests[0],
            16,
            full_sequence_must_fit=True,
            has_scheduled_reqs=False,
        ),
        call(
            created_requests[1],
            16,
            full_sequence_must_fit=True,
            has_scheduled_reqs=True,
        ),
        call(
            created_requests[2],
            8,
            full_sequence_must_fit=True,
            has_scheduled_reqs=True,
        ),
    ]
    assert stub.kv_cache_manager.free.call_args_list == [
        call(created_requests[0]),
        call(created_requests[1]),
        call(created_requests[2]),
    ]
    stub.kv_cache_manager.reset_prefix_cache.assert_not_called()
    assert stub._bench_seq == 7


def test_fake_prefix_cache_rolls_back_partial_allocation(monkeypatch):
    class FakeRequest:
        def __init__(self, request_id, **kwargs):
            self.request_id = request_id

    monkeypatch.setattr(scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(scheduler_module, "SamplingParams", lambda **kwargs: object())
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_seq = 0
    stub._bench_block_hasher = None
    stub.kv_cache_manager = SimpleNamespace(
        allocate_slots=MagicMock(side_effect=[object(), None]),
        free=MagicMock(),
        reset_prefix_cache=MagicMock(return_value=True),
    )

    assert not VllmBenchScheduler._bench_cache_fake_prefixes(
        stub,
        prefix_lengths=[8, 8],
        cache_salts=["salt-0", "salt-1"],
    )

    assert stub.kv_cache_manager.free.call_count == 2
    stub.kv_cache_manager.reset_prefix_cache.assert_called_once_with()
    assert stub._bench_seq == 0


def test_fake_prefix_cache_rolls_back_after_allocation_exception(monkeypatch):
    class FakeRequest:
        def __init__(self, request_id, **kwargs):
            self.request_id = request_id

    monkeypatch.setattr(scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(scheduler_module, "SamplingParams", lambda **kwargs: object())
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_seq = 0
    stub._bench_block_hasher = None
    stub.kv_cache_manager = SimpleNamespace(
        allocate_slots=MagicMock(side_effect=[object(), RuntimeError("allocate")]),
        free=MagicMock(),
        reset_prefix_cache=MagicMock(return_value=True),
    )

    with pytest.raises(RuntimeError, match="allocate"):
        VllmBenchScheduler._bench_cache_fake_prefixes(
            stub,
            prefix_lengths=[8, 8],
            cache_salts=["salt-0", "salt-1"],
        )

    assert stub.kv_cache_manager.free.call_count == 2
    stub.kv_cache_manager.reset_prefix_cache.assert_called_once_with()
    assert stub._bench_seq == 0


def test_benchmark_clear_prefix_cache_is_required_and_idempotent():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_prefix_cache_cleared = False
    stub.kv_cache_manager = SimpleNamespace(reset_prefix_cache=MagicMock(return_value=True))
    stub.deferred_frees = deque()  # nothing fenced

    assert VllmBenchScheduler._bench_clear_prefix_cache(stub) is True
    assert VllmBenchScheduler._bench_clear_prefix_cache(stub) is True

    stub.kv_cache_manager.reset_prefix_cache.assert_called_once_with()
    assert stub._bench_prefix_cache_cleared is True

    failed = VllmBenchScheduler.__new__(VllmBenchScheduler)
    failed._bench_prefix_cache_cleared = False
    failed.deferred_frees = deque()  # nothing fenced
    failed.kv_cache_manager = SimpleNamespace(reset_prefix_cache=MagicMock(return_value=False))
    with pytest.raises(RuntimeError, match="failed to clear synthetic prefix cache"):
        VllmBenchScheduler._bench_clear_prefix_cache(failed)


def test_benchmark_abort_clears_synthetic_prefix_cache_before_deactivation():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_synchronizer = None
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_clear_prefix_cache = MagicMock()
    stub._bench_write_results = MagicMock()
    stub._bench_deactivate = MagicMock()

    VllmBenchScheduler._bench_abort(stub, RuntimeError("benchmark failed"))

    stub._bench_cleanup_requests.assert_called_once_with()
    # An abort has no later benchmark step to retry from, so it must attempt
    # the reset even while released blocks are still fenced.
    stub._bench_clear_prefix_cache.assert_called_once_with(allow_pending=True)
    stub._bench_write_results.assert_called_once_with()
    stub._bench_deactivate.assert_called_once_with()
    assert stub._bench_grid_error == "benchmark failed"


def test_benchmark_abort_is_fail_closed_when_prefix_cleanup_fails():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_synchronizer = None
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_clear_prefix_cache = MagicMock(side_effect=RuntimeError("cache still referenced"))
    stub._bench_write_results = MagicMock()
    stub._bench_deactivate = MagicMock()

    with pytest.raises(RuntimeError, match="synthetic prefix-cache cleanup failed"):
        VllmBenchScheduler._bench_abort(stub, RuntimeError("benchmark failed"))

    stub._bench_write_results.assert_called_once_with()
    stub._bench_deactivate.assert_called_once_with()
    assert "cache still referenced" in stub._bench_grid_error


def test_prefill_batch_validation_is_atomic(monkeypatch):
    created_cache_salts = []

    class FakeRequest:
        def __init__(self, request_id, cache_salt, **kwargs):
            self.request_id = request_id
            self.cache_salt = cache_salt
            created_cache_salts.append(cache_salt)

    monkeypatch.setattr(scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(scheduler_module, "SamplingParams", lambda **kwargs: object())
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_seq = 4
    stub._bench_block_hasher = None
    stub._bench_active_req_ids = set()
    stub._bench_cached_kv_read_tokens = MagicMock(side_effect=[16, 8, 16])
    stub.add_request = MagicMock()

    injected = VllmBenchScheduler._bench_inject_prefill(
        stub,
        prompt_lens=[40, 41, 42],
        max_tokens=1,
        cache_salts=["seed-0", "seed-1", "seed-2"],
        expected_kv_read_tokens=[16, 16, 16],
    )

    assert injected == 0
    assert created_cache_salts == ["seed-0", "seed-1"]
    assert stub._bench_seq == 4
    assert stub._bench_active_req_ids == set()
    stub.add_request.assert_not_called()


def test_benchmark_output_marks_skipped_kv_point_invalid(tmp_path):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=24,
        total_kv_read_tokens=16,
    )
    output_path = tmp_path / "benchmark.json"
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path))
    stub._bench_expected_points = 1
    stub._bench_results = []
    stub._bench_skipped_points = [SkippedBenchmarkPoint(point=point, reason="seed_cache_validation_failed")]
    stub._bench_missing_phases = []
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)

    VllmBenchScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert output["schema_version"] == 2
    assert output["valid"] is False
    assert output["coverage"] == {
        "expected_points": 1,
        "completed_points": 0,
        "skipped_points": 1,
    }
    assert output["skipped_points"] == [
        {
            "point": point.__dict__,
            "kv_seed_regime": "not_applicable",
            "reason": "seed_cache_validation_failed",
        }
    ]
    assert output["missing_phases"] == []


def test_benchmark_timing_excludes_engine_startup_and_sums_measured_groups(monkeypatch, tmp_path):
    timestamps = iter(["2026-07-10T12:00:00Z", "2026-07-10T12:00:09Z"])
    monotonic_times = iter([100.0, 109.0])
    monkeypatch.setattr(scheduler_module, "_utc_now_rfc3339", lambda: next(timestamps))
    monkeypatch.setattr(
        scheduler_module.time,
        "monotonic",
        lambda: next(monotonic_times),
    )

    output_path = tmp_path / "benchmark.json"
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path))
    stub._bench_start_monotonic = None
    stub._bench_started_at = None
    stub._bench_completed_at = None
    stub._bench_elapsed_seconds = None
    stub._bench_expected_points = 0
    stub._bench_results = []
    stub._bench_skipped_points = []
    stub._bench_missing_phases = ["prefill"]
    stub._bench_iteration_groups = [{"wall_time": 1.25}, {"wall_time": 2.5}]
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)

    VllmBenchScheduler._bench_start_timing(stub)
    VllmBenchScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert output["timing"] == {
        "started_at": "2026-07-10T12:00:00Z",
        "completed_at": "2026-07-10T12:00:09Z",
        "benchmark_elapsed_seconds": 9.0,
        "measured_iteration_seconds": 3.75,
    }


def test_benchmark_soft_timeout_stops_after_saving_current_point(monkeypatch):
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        total_kv_read_tokens=48,
        batch_size=3,
    )
    fpms = [
        {
            "scheduled_requests": {
                "num_decode_requests": 3,
                "sum_decode_kv_tokens": 48,
            }
        }
    ]
    stub = _benchmark_save_stub(point, fpms)
    stub._bench_config = BenchmarkConfig(timeout=1)
    stub._bench_start_monotonic = 0.0
    stub._bench_deadline_monotonic = 1.0
    stub._bench_expected_points = 2
    stub._bench_stop_requested = False
    stub._bench_stop_reason = None
    stub._bench_drain_pending = True
    stub._bench_phase = _BenchPhase.DECODE_SWEEP
    monkeypatch.setattr(scheduler_module.time, "monotonic", lambda: 2.0)

    VllmBenchScheduler._bench_save_current_point(stub)

    assert len(stub._bench_results) == 1
    assert stub._bench_stop_requested is True
    assert stub._bench_stop_reason == "timeout"
    assert VllmBenchScheduler._bench_transition_to_timeout_done(stub) is True
    assert stub._bench_phase == _BenchPhase.DONE
    assert stub._bench_drain_pending is False


def test_benchmark_soft_timeout_is_checked_before_next_point(monkeypatch):
    completed_point = BenchmarkPoint(point_type="decode", benchmark_id=1, batch_size=1)
    next_point = BenchmarkPoint(point_type="decode", benchmark_id=2, batch_size=2)
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_config = BenchmarkConfig(timeout=1)
    stub._bench_start_monotonic = 0.0
    stub._bench_deadline_monotonic = 1.0
    stub._bench_expected_points = 2
    stub._bench_results = [scheduler_module.BenchmarkPointResult(point=completed_point, fpms=[])]
    stub._bench_skipped_points = []
    stub._bench_grid = deque([next_point])
    stub._bench_synchronizer = None
    stub._bench_stop_requested = False
    stub._bench_stop_reason = None
    stub._bench_drain_pending = False
    stub._bench_phase = _BenchPhase.DECODE_SWEEP
    monkeypatch.setattr(scheduler_module.time, "monotonic", lambda: 2.0)

    assert VllmBenchScheduler._bench_stop_at_timeout_boundary(stub, "decode")

    assert list(stub._bench_grid) == [next_point]
    assert stub._bench_phase == _BenchPhase.DONE
    assert stub._bench_stop_reason == "timeout"


def test_benchmark_done_coordinates_cleanup_and_deactivates_before_publish():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_phase = _BenchPhase.DONE
    calls = MagicMock()
    stub._bench_start_timing = MagicMock()
    stub._bench_build_grid = MagicMock()
    stub._bench_clear_prefix_cache = MagicMock(return_value=True)  # nothing fenced
    stub._bench_synchronizer = MagicMock()
    stub._bench_finish_timing = MagicMock()
    stub._bench_deactivate = MagicMock()
    stub._bench_write_results = MagicMock()
    calls.attach_mock(stub._bench_clear_prefix_cache, "clear")
    calls.attach_mock(stub._bench_synchronizer.synchronize_cleanup, "sync_cleanup")
    calls.attach_mock(stub._bench_finish_timing, "finish")
    calls.attach_mock(stub._bench_deactivate, "deactivate")
    calls.attach_mock(stub._bench_write_results, "write")

    VllmBenchScheduler._bench_step(stub)

    assert calls.mock_calls == [
        call.clear(),
        # The cleanup round carries the state of GPU timing: None, it is not invalid on this rank.
        call.sync_cleanup(None),
        call.finish(),
        call.deactivate(),
        call.write(),
    ]


def test_benchmark_output_marks_timeout_result_partial_and_usable(tmp_path):
    point = BenchmarkPoint(point_type="decode", benchmark_id=1, batch_size=1)
    fpm = {"counter_id": 1, "dp_rank": 0, "wall_time": 0.25}
    output_path = tmp_path / "benchmark.json"
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path), timeout=1)
    stub._bench_expected_points = 2
    stub._bench_results = [scheduler_module.BenchmarkPointResult(point=point, fpms=[fpm])]
    stub._bench_iteration_groups = [
        {
            "benchmark_id": 1,
            "point": point.__dict__,
            "expected_dp_ranks": [0],
            "complete": True,
            "wall_time": 0.25,
            "rank_results": [{"dp_rank": 0, "fpms": [fpm]}],
        }
    ]
    stub._bench_skipped_points = []
    stub._bench_missing_phases = []
    stub._bench_stop_reason = "timeout"
    stub._bench_started_at = "2026-07-13T12:00:00Z"
    stub._bench_completed_at = "2026-07-13T12:00:01Z"
    stub._bench_start_monotonic = 0.0
    stub._bench_elapsed_seconds = 1.0
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)

    VllmBenchScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert output["status"] == "partial"
    assert output["valid"] is False
    assert output["usable"] is True
    assert output["stop_reason"] == "timeout"
    assert output["coverage"] == {
        "expected_points": 2,
        "completed_points": 1,
        "skipped_points": 0,
    }

    stub._bench_expected_points = 3
    stub._bench_skipped_points = [
        SkippedBenchmarkPoint(
            point=BenchmarkPoint(point_type="decode", benchmark_id=2),
            reason="shape mismatch",
        )
    ]
    VllmBenchScheduler._bench_write_results(stub)
    output_with_skip = json.loads(output_path.read_text())
    assert output_with_skip["status"] == "partial"
    assert output_with_skip["usable"] is False


def test_benchmark_output_marks_requested_empty_phase_invalid(tmp_path):
    output_path = tmp_path / "benchmark.json"
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(mode="decode", output_path=str(output_path))
    stub._bench_expected_points = 0
    stub._bench_results = []
    stub._bench_skipped_points = []
    stub._bench_missing_phases = ["decode"]
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 8
    stub.block_size = 16
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)

    VllmBenchScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert output["coverage"] == {
        "expected_points": 0,
        "completed_points": 0,
        "skipped_points": 0,
    }
    assert output["missing_phases"] == ["decode"]
    assert output["valid"] is False


def test_prefill_point_with_measured_kv_mismatch_is_skipped():
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=24,
        total_kv_read_tokens=16,
    )
    stub = _benchmark_save_stub(
        point,
        [
            {
                "scheduled_requests": {
                    "num_prefill_requests": 1,
                    "sum_prefill_tokens": 24,
                    "sum_prefill_kv_tokens": 8,
                }
            }
        ],
    )

    VllmBenchScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [SkippedBenchmarkPoint(point=point, reason="measured_kv_read_mismatch")]


def test_prefill_point_with_exact_batch_shape_is_saved():
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=24,
        total_kv_read_tokens=48,
        batch_size=3,
    )
    fpms = [
        {
            "scheduled_requests": {
                "num_prefill_requests": 3,
                "sum_prefill_tokens": 24,
                "sum_prefill_kv_tokens": 48,
            }
        }
    ]
    stub = _benchmark_save_stub(point, fpms)

    VllmBenchScheduler._bench_save_current_point(stub)

    assert stub._bench_results == [scheduler_module.BenchmarkPointResult(point=point, fpms=fpms)]
    assert stub._bench_skipped_points == []
    assert stub._bench_iteration_groups == [
        {
            "benchmark_id": 0,
            "point": point.__dict__,
            "expected_dp_ranks": [0],
            "complete": True,
            "wall_time": 0.01,
            "rank_results": [{"dp_rank": 0, "fpms": fpms}],
        }
    ]


def _decode_point_and_fpm():
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=4,
        total_kv_read_tokens=48,
        batch_size=3,
    )
    fpm = {
        "scheduled_requests": {
            "num_decode_requests": 3,
            "sum_decode_kv_tokens": 48,
        }
    }
    return point, fpm


def test_benchmark_point_rejects_multiple_fpms():
    # Two FPMs under one benchmark_id means the point isolation broke: abort.
    point, fpm = _decode_point_and_fpm()
    stub = _benchmark_save_stub(point, [fpm.copy() for _ in range(2)])

    with pytest.raises(RuntimeError, match="exactly one FPM"):
        VllmBenchScheduler._bench_save_current_point(stub)


def test_benchmark_point_with_no_fpm_is_skipped_not_aborted():
    # The deadline passed before a single FPM was recorded (first pass at a
    # fresh giant shape, kernel JIT): a group-synchronized skip, not a sweep abort.
    point, _ = _decode_point_and_fpm()
    stub = _benchmark_save_stub(point, [])

    VllmBenchScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [SkippedBenchmarkPoint(point=point, reason="no_fpm_before_deadline")]


def test_decode_point_with_no_fpm_stops_waiting_at_deadline(monkeypatch):
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=4,
        total_kv_read_tokens=48,
        batch_size=3,
    )
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_drain_if_pending = MagicMock(return_value=False)
    stub._bench_active_req_ids = {"request"}
    stub._bench_current_point = point
    stub._bench_current_fpms = []
    stub._bench_point_deadline = 1.0
    stub._bench_save_current_point = MagicMock(side_effect=RuntimeError("exactly one FPM"))
    monkeypatch.setattr(scheduler_module.time, "monotonic", lambda: 2.0)

    with pytest.raises(RuntimeError, match="exactly one FPM"):
        VllmBenchScheduler._bench_step_decode(stub)
    stub._bench_save_current_point.assert_called_once_with()


def _prefill_deadline_stub(monkeypatch, *, deadline: float, now: float):
    """A prefill point without a sample whose request is still alive, at host-clock time ``now``."""
    point = BenchmarkPoint(point_type="prefill", benchmark_id=4, total_prefill_tokens=16, total_kv_read_tokens=0)
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_drain_if_pending = MagicMock(return_value=False)
    stub._bench_active_req_ids = {"request"}
    stub.requests = {"request": object()}
    stub._bench_current_point = point
    stub._bench_current_fpms = []
    stub._bench_point_deadline = deadline
    stub._bench_cleanup_requests = MagicMock(side_effect=AssertionError("the request is alive: not reached"))

    def save():
        # What the save of a point without an FPM leaves behind.
        stub._bench_current_point = None
        stub._bench_current_fpms = []
        stub._bench_point_deadline = 0.0

    stub._bench_save_current_point = MagicMock(side_effect=save)
    monkeypatch.setattr(scheduler_module.time, "monotonic", lambda: now)
    return stub


def test_prefill_point_without_a_sample_is_saved_once_at_its_deadline_while_its_request_lives(monkeypatch):
    """The deadline of a prefill point is a group-synchronized skip, taken while the request is still alive."""
    stub = _prefill_deadline_stub(monkeypatch, deadline=1.0, now=2.0)

    assert VllmBenchScheduler._bench_step_prefill(stub) is None
    stub._bench_save_current_point.assert_called_once_with()

    # The request is still alive: nothing new is injected and the point is not saved a second time.
    assert VllmBenchScheduler._bench_step_prefill(stub) is None
    stub._bench_save_current_point.assert_called_once_with()
    assert stub._bench_active_req_ids == {"request"}


def test_prefill_point_without_a_sample_waits_before_its_deadline(monkeypatch):
    stub = _prefill_deadline_stub(monkeypatch, deadline=3.0, now=2.0)

    assert VllmBenchScheduler._bench_step_prefill(stub) is None

    stub._bench_save_current_point.assert_not_called()
    assert stub._bench_current_point is not None


def test_prefill_point_past_its_deadline_takes_the_flush_step_of_its_attention_dp_peers_first(monkeypatch):
    """With GPU timing under attention DP the ranks that have their sample take a flush step before the result
    exchange. A rank past the deadline without a sample takes it too, and is saved when that wait is over."""
    stub = _prefill_deadline_stub(monkeypatch, deadline=1.0, now=2.0)
    stub._bench_gpu_begin_wait = MagicMock(return_value=True)

    assert VllmBenchScheduler._bench_step_prefill(stub) is None

    stub._bench_gpu_begin_wait.assert_called_once_with()
    stub._bench_save_current_point.assert_not_called()


def test_an_empty_step_clears_the_previous_output_anchor(monkeypatch):
    """The steady sample of a decode point is timed from the previous output only when that output was the
    step before it: an empty step in between clears the anchor."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_active = True
    stub._last_update_time = 20.0
    stub._cleanup_finished = MagicMock()
    monkeypatch.setattr(scheduler_module.AsyncScheduler, "update_from_output", lambda *_: "parent-result")
    output = SimpleNamespace(total_num_scheduled_tokens=0)

    assert VllmBenchScheduler.update_from_output(stub, output, object()) == "parent-result"

    assert stub._last_update_time == 0.0
    stub._cleanup_finished.assert_called_once_with(output)
    # Without the anchor a steady decode sample falls back to the window from its own schedule stamp.
    stub._bench_current_point = BenchmarkPoint(point_type="decode")
    stub._bench_expected_fpms = 2
    stub._bench_current_fpms = [{"admission": True}]
    assert VllmBenchScheduler._bench_steady_fpm_expected(stub) is False
    stub._last_update_time = 20.0
    assert VllmBenchScheduler._bench_steady_fpm_expected(stub) is True


def test_prefill_point_with_measured_batch_size_mismatch_is_skipped():
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=48,
        total_kv_read_tokens=32,
        batch_size=3,
    )
    stub = _benchmark_save_stub(
        point,
        [
            {
                "scheduled_requests": {
                    "num_prefill_requests": 2,
                    "sum_prefill_tokens": 48,
                    "sum_prefill_kv_tokens": 32,
                }
            }
        ],
    )

    VllmBenchScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [SkippedBenchmarkPoint(point=point, reason="measured_batch_size_mismatch")]


def test_decode_point_with_exact_shape_is_saved():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=48, batch_size=3)
    fpms = [
        {
            "scheduled_requests": {
                "num_decode_requests": 3,
                "sum_decode_kv_tokens": 48,
            }
        }
    ]
    stub = _benchmark_save_stub(point, fpms)

    VllmBenchScheduler._bench_save_current_point(stub)

    assert stub._bench_results == [scheduler_module.BenchmarkPointResult(point=point, fpms=fpms)]
    assert stub._bench_skipped_points == []


def test_decode_point_with_measured_batch_size_mismatch_is_skipped():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=48, batch_size=3)
    stub = _benchmark_save_stub(
        point,
        [
            {
                "scheduled_requests": {
                    "num_decode_requests": 2,
                    "sum_decode_kv_tokens": 32,
                }
            }
        ],
    )

    VllmBenchScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [SkippedBenchmarkPoint(point=point, reason="measured_batch_size_mismatch")]


def test_decode_point_with_measured_context_mismatch_is_skipped():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=48, batch_size=3)
    stub = _benchmark_save_stub(
        point,
        [
            {
                "scheduled_requests": {
                    "num_decode_requests": 3,
                    "sum_decode_kv_tokens": 47,
                }
            }
        ],
    )

    VllmBenchScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [SkippedBenchmarkPoint(point=point, reason="measured_decode_context_mismatch")]


def test_zero_request_decode_injection_is_skipped_immediately():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=48, batch_size=3)
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_drain_if_pending = MagicMock(return_value=False)
    stub._bench_active_req_ids = set()
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub._bench_skipped_points = []
    stub.deferred_frees = deque()  # nothing fenced
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_inject_fake_decode = MagicMock(return_value=SimpleNamespace(total_num_scheduled_tokens=0))

    output = VllmBenchScheduler._bench_step_decode(stub)

    assert output is None
    assert stub._bench_current_point is None
    # The fake-injection path stamps the KV seed regime before skipping.
    expected_point = replace(point, sample_reasons=["kvwarm_fake_fallback"])
    assert stub._bench_skipped_points == [SkippedBenchmarkPoint(point=expected_point, reason="decode_injection_failed")]
    # The admission step is injected one token short of the coordinate.
    stub._bench_inject_fake_decode.assert_called_once_with([15, 15, 15])
    stub._bench_cleanup_requests.assert_called_once_with()


# ---------------------------------------------------------------------------
# Steady-state decode measurement (two-step points)
# ---------------------------------------------------------------------------


def _steady_injection_stub(point: BenchmarkPoint):
    """Populate only what the injection branch of ``_bench_step_decode``
    reads; the injection itself is captured."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_drain_pending = False
    stub._bench_active_req_ids = set()
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub.deferred_frees = deque()  # nothing fenced
    stub._bench_stop_at_timeout_boundary = MagicMock(return_value=False)
    stub._bench_inject_fake_decode = MagicMock(
        return_value=SimpleNamespace(total_num_scheduled_tokens=point.batch_size)
    )
    return stub


def test_decode_injection_admits_one_token_short():
    point = BenchmarkPoint(point_type="decode", benchmark_id=5, total_kv_read_tokens=128, batch_size=2)
    stub = _steady_injection_stub(point)

    output = VllmBenchScheduler._bench_step_decode(stub)

    assert output is not None
    stub._bench_inject_fake_decode.assert_called_once_with([63, 63])
    assert stub._bench_admission_kv_tokens == 126
    assert stub._bench_extra_steps_left == 1
    assert stub._bench_expected_fpms == 2
    # No clamping: the point keeps its grid coordinate.
    assert stub._bench_current_point.total_kv_read_tokens == 128
    assert "context_clamped" not in stub._bench_current_point.sample_reasons
    assert stub._bench_sync_pending is True


def test_decode_ctx1_point_is_clamped_and_recorded_at_measured_coordinate():
    # total_kv == batch_size means every request targets a 1-token context,
    # which cannot give up a token for the admission step.
    point = BenchmarkPoint(point_type="decode", benchmark_id=6, total_kv_read_tokens=4, batch_size=4)
    stub = _steady_injection_stub(point)

    output = VllmBenchScheduler._bench_step_decode(stub)

    assert output is not None
    stub._bench_inject_fake_decode.assert_called_once_with([1, 1, 1, 1])
    assert stub._bench_admission_kv_tokens == 4
    # The steady step reads ctx=2 per request; the point is recorded at the
    # coordinate it actually measures.
    assert stub._bench_current_point.total_kv_read_tokens == 8
    assert "context_clamped" in stub._bench_current_point.sample_reasons
    assert stub._bench_current_point.benchmark_id == 6


def test_steady_step_dispatch_then_wait_then_save():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_drain_pending = False
    stub._bench_active_req_ids = {"__bench_0"}
    stub._bench_current_fpms = []
    stub._bench_extra_steps_left = 1
    stub._bench_expected_fpms = 2
    stub._bench_point_deadline = 0.0
    steady_output = object()
    stub._bench_make_steady_step = MagicMock(return_value=steady_output)

    assert VllmBenchScheduler._bench_step_decode(stub) is steady_output
    assert stub._bench_extra_steps_left == 0

    # Only the admission FPM has arrived: keep waiting, no save.
    stub._bench_save_current_point = MagicMock()
    stub._bench_current_fpms = [{"admission": True}]
    assert VllmBenchScheduler._bench_step_decode(stub) is None
    stub._bench_save_current_point.assert_not_called()

    # Second (steady) FPM arrived: save and enter drain.
    stub._bench_current_fpms = [{"admission": True}, {"steady": True}]
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_transition_to_timeout_done = MagicMock(return_value=False)
    assert VllmBenchScheduler._bench_step_decode(stub) is None
    stub._bench_save_current_point.assert_called_once_with()
    assert stub._bench_drain_pending is True


def test_steady_step_unavailable_waits_out_the_deadline():
    import time

    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_drain_pending = False
    stub._bench_active_req_ids = {"__bench_0"}
    stub._bench_current_fpms = [{"admission": True}]
    stub._bench_extra_steps_left = 1
    stub._bench_expected_fpms = 2
    stub._bench_point_deadline = 0.0  # no deadline yet -> not timed out
    stub._bench_make_steady_step = MagicMock(return_value=None)
    stub._bench_save_current_point = MagicMock()

    # Builder failed: no dispatch, no save, state intact for a retry.
    assert VllmBenchScheduler._bench_step_decode(stub) is None
    stub._bench_save_current_point.assert_not_called()
    assert stub._bench_extra_steps_left == 1

    # Once the deadline passes, the point flows into the normal save path
    # (where the admission-only FPM fails shape validation and the group
    # skips together).
    stub._bench_point_deadline = time.monotonic() - 1.0
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_transition_to_timeout_done = MagicMock(return_value=False)
    assert VllmBenchScheduler._bench_step_decode(stub) is None
    stub._bench_save_current_point.assert_called_once_with()


def test_make_steady_step_builds_production_shaped_output():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    requests = [
        SimpleNamespace(
            request_id=f"__bench_{index}",
            num_computed_tokens=63 + index,
            num_output_tokens=0,
            num_output_placeholders=1,
            is_finished=lambda: False,
        )
        for index in range(2)
    ]
    stub.running = requests
    stub._bench_active_req_ids = {r.request_id for r in requests}
    blocks = MagicMock()
    blocks.get_block_ids.return_value = None
    kv = MagicMock()
    kv.allocate_slots.return_value = blocks
    kv.num_kv_cache_groups = 1
    stub.kv_cache_manager = kv
    stub.num_lookahead_tokens = 0
    stub.needs_kv_cache_zeroing = False
    stub.finished_req_ids = set()
    stub.connector = None
    stub.ec_connector = None

    output = VllmBenchScheduler._bench_make_steady_step(stub)

    assert output.scheduled_new_reqs == []
    cached = output.scheduled_cached_reqs
    assert cached.req_ids == ["__bench_0", "__bench_1"]
    assert cached.new_token_ids == []
    assert cached.num_computed_tokens == [63, 64]
    assert cached.num_output_tokens == [1, 1]
    assert output.total_num_scheduled_tokens == 2
    assert output.num_scheduled_tokens == {"__bench_0": 1, "__bench_1": 1}
    kv.allocate_slots.assert_any_call(requests[0], 1, num_lookahead_tokens=0, delay_cache_blocks=True)
    blocks.get_block_ids.assert_called_with(allow_none=True)


def test_make_steady_step_returns_none_when_kv_exhausted():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    request = SimpleNamespace(
        request_id="__bench_0",
        num_computed_tokens=63,
        num_output_tokens=0,
        num_output_placeholders=1,
        is_finished=lambda: False,
    )
    stub.running = [request]
    stub._bench_active_req_ids = {"__bench_0"}
    kv = MagicMock()
    kv.allocate_slots.return_value = None
    stub.kv_cache_manager = kv
    stub.num_lookahead_tokens = 0

    assert VllmBenchScheduler._bench_make_steady_step(stub) is None


def _steady_fpm(sum_kv: int, batch: int, bench_id: int = 1, rank: int = 0) -> dict:
    return {
        "counter_id": bench_id,
        "dp_rank": rank,
        "wall_time": 1.0,
        "scheduled_requests": {
            "num_decode_requests": batch,
            "sum_decode_kv_tokens": sum_kv,
        },
    }


def test_save_records_only_the_steady_fpm():
    point = BenchmarkPoint(point_type="decode", benchmark_id=1, total_kv_read_tokens=128, batch_size=2)
    admission = _steady_fpm(126, 2)
    steady = _steady_fpm(128, 2)
    stub = _benchmark_save_stub(point, [admission, steady])
    stub._bench_expected_fpms = 2

    VllmBenchScheduler._bench_save_current_point(stub)

    assert len(stub._bench_results) == 1
    # the kept sample is marked as a recorded steady step
    (fpm,) = stub._bench_results[0].fpms
    assert {k: v for k, v in fpm.items() if k != "benchmark_measurement"} == {
        **steady,
        "kvwarm_steady_sample": True,
    }
    assert fpm["benchmark_measurement"]["estimate"]["raw_sample_indices"] == [1]
    assert stub._bench_skipped_points == []


def test_save_admission_only_fpm_becomes_validation_skip():
    point = BenchmarkPoint(point_type="decode", benchmark_id=1, total_kv_read_tokens=128, batch_size=2)
    stub = _benchmark_save_stub(point, [_steady_fpm(126, 2)])
    stub._bench_expected_fpms = 2  # steady FPM never arrived

    VllmBenchScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [SkippedBenchmarkPoint(point=point, reason="measured_decode_context_mismatch")]


def test_two_step_group_skip_traverses_barrier_without_deadlock():
    """One rank misses its steady FPM while the other has both: the short
    rank must still enter collect_result so the whole group leaves the
    barrier together and skips the point consistently."""
    import time

    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=0, dp_size=2, master_ip="unused", port=0, timeout=5, endpoint=endpoint
    )
    rank1 = scheduler_module._BenchmarkSynchronizer(
        dp_rank=1, dp_size=2, master_ip="unused", port=0, timeout=5, endpoint=endpoint
    )
    point = BenchmarkPoint(point_type="decode", benchmark_id=1, total_kv_read_tokens=128, batch_size=2)

    def build(rank, synchronizer, fpms):
        stub = _benchmark_save_stub(point, fpms)
        stub._bench_expected_fpms = 2
        stub._bench_synchronizer = synchronizer
        stub._bench_dp_size = 2
        stub._fpm_dp_rank = rank
        stub._bench_deadline_monotonic = time.monotonic() + 30.0
        return stub

    # rank0 timed out with only the admission FPM; rank1 got both.
    stub0 = build(0, rank0, [_steady_fpm(126, 2, rank=0)])
    stub1 = build(1, rank1, [_steady_fpm(126, 2, rank=1), _steady_fpm(128, 2, rank=1)])

    errors: dict[int, Exception] = {}

    def save(rank, stub):
        try:
            VllmBenchScheduler._bench_save_current_point(stub)
        except Exception as error:  # pragma: no cover - failure diagnostics
            errors[rank] = error

    follower = threading.Thread(target=save, args=(1, stub1))
    follower.start()
    try:
        save(0, stub0)
        follower.join(timeout=10)
        assert not follower.is_alive(), "rank1 deadlocked in collect_result"
    finally:
        rank1.close()
        rank0.close()

    assert errors == {}
    for stub in (stub0, stub1):
        assert stub._bench_results == []
        assert [s.reason for s in stub._bench_skipped_points] == ["measured_decode_context_mismatch"]


def test_steady_fpm_gate_only_fires_for_two_step_decode_points():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._last_update_time = 100.0
    stub._bench_current_point = BenchmarkPoint(point_type="decode")
    stub._bench_expected_fpms = 2
    stub._bench_current_fpms = [{"admission": True}]
    assert VllmBenchScheduler._bench_steady_fpm_expected(stub) is True

    stub._bench_current_fpms = []  # admission FPM not recorded yet
    assert VllmBenchScheduler._bench_steady_fpm_expected(stub) is False

    stub._bench_current_fpms = [{"admission": True}]
    stub._bench_expected_fpms = 1  # single-step point
    assert VllmBenchScheduler._bench_steady_fpm_expected(stub) is False

    stub._bench_expected_fpms = 2
    stub._bench_current_point = BenchmarkPoint(point_type="prefill")
    assert VllmBenchScheduler._bench_steady_fpm_expected(stub) is False

    stub._bench_current_point = BenchmarkPoint(point_type="decode")
    stub._last_update_time = 0.0  # previous update was an empty step
    assert VllmBenchScheduler._bench_steady_fpm_expected(stub) is False
