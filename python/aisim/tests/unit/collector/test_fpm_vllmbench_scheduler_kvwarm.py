# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_vllm_instrumented_scheduler.py at
# 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.
"""Unit tests of ``runtime/vllmbench_scheduler.py``: synthetic prompt content and the real-content KV warm-up.

Synthetic token content, eager-shape warm-up replicas, the KV warm-up gate, its plan, its stages (borrowed
shadows and native prefills), their attention-DP rounds and the giant-KV save paths. The stubs and fixtures
shared by the scheduler test modules come from ``test_fpm_vllmbench_scheduler.py``, where the way these tests
work is described. They need vLLM and skip as a whole where it is not installed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from tests.unit.collector._real_vllm import require_real_vllm

require_real_vllm()

from vllm.sampling_params import SamplingParams
from vllm.v1.core import kv_cache_manager
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request, RequestStatus

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_scheduler as scheduler_module
import vllmbench_types as types_module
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
    _make_decode_sweep_stub,
    _make_full_attention_group,
    _make_mamba_spec,
    _make_sliding_window_group,
    _stage_pair,
    _vllm_logs_reach_caplog,  # noqa: F401
)
from .test_fpm_vllmbench_scheduler_grid import (
    _explicit_grid_stub,
    _grid_stub_with_kv_capacity,
    _realseed_prefill_stub,
    _steady_injection_stub,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Synthetic-prompt randomization (salt-paired random token ids)
# ---------------------------------------------------------------------------


def _vocab_stub(vocab_size: int, dp_rank: int = 0):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = vocab_size
    stub._fpm_dp_rank = dp_rank
    return stub


def test_synthetic_token_ids_are_salt_deterministic_and_in_vocab():
    stub = _vocab_stub(151_000)

    first = VllmBenchScheduler._bench_synthetic_token_ids(stub, "salt-a", 64)
    second = VllmBenchScheduler._bench_synthetic_token_ids(stub, "salt-a", 64)
    other = VllmBenchScheduler._bench_synthetic_token_ids(stub, "salt-b", 64)

    assert first == second, "same salt must reproduce the same sequence"
    assert first != other
    assert all(1 <= token < 151_000 for token in first)
    assert len(set(first)) > 1, "prompts must not be constant"


def test_synthetic_token_ids_prefix_stability_pairs_seed_with_request():
    """The fake prefix-cache pairing invariant: the seed request draws
    ``prefix_tokens`` ids and the measuring request draws its full prompt
    from the SAME salt, so the seed must be a strict prefix of the prompt --
    otherwise the block hashes cannot match and every kv>0 point dies with
    ``fake_prefix_cache_validation_failed``."""
    stub = _vocab_stub(151_000)

    seed = VllmBenchScheduler._bench_synthetic_token_ids(stub, "pair-salt", 48)
    prompt = VllmBenchScheduler._bench_synthetic_token_ids(stub, "pair-salt", 320)

    assert prompt[:48] == seed


def test_synthetic_token_ids_decorrelate_across_dp_ranks():
    """Lockstep keeps salts identical on every attention-DP rank; the rank
    must be mixed into the seed so DEP expert routing is not fed the same
    token stream N times over."""
    rank0 = _vocab_stub(151_000, dp_rank=0)
    rank1 = _vocab_stub(151_000, dp_rank=1)

    tokens0 = VllmBenchScheduler._bench_synthetic_token_ids(rank0, "same", 64)
    tokens1 = VllmBenchScheduler._bench_synthetic_token_ids(rank1, "same", 64)

    assert tokens0 != tokens1


def test_synthetic_token_ids_fall_back_to_zeros_without_vocab():
    for vocab_size in (0, 1):
        stub = _vocab_stub(vocab_size)
        tokens = VllmBenchScheduler._bench_synthetic_token_ids(stub, "s", 8)
        assert tokens == [0] * 8
    # Stubs without the attribute (legacy construction paths) also fall back.
    bare = VllmBenchScheduler.__new__(VllmBenchScheduler)
    assert VllmBenchScheduler._bench_synthetic_token_ids(bare, "s", 4) == [0] * 4


def test_seed_and_measuring_request_share_block_hashes():
    """End-to-end pairing through vLLM's real block hasher: the seeded
    prefix request and the (longer) measuring request must produce identical
    hashes for every full prefix block, with the same cache salt."""
    block_size = 16
    caching_hash_fn = scheduler_module.get_hash_fn_by_name("sha256")
    scheduler_module.init_none_hash(caching_hash_fn)
    hasher = scheduler_module.get_request_block_hasher(block_size, caching_hash_fn)
    stub = _vocab_stub(151_000)
    salt = "block-hash-salt"
    prefix_tokens = 64  # 4 full blocks
    prompt_len = 128

    seed_req = scheduler_module.Request(
        request_id="__bench_fake_prefix_0",
        prompt_token_ids=VllmBenchScheduler._bench_synthetic_token_ids(stub, salt, prefix_tokens),
        sampling_params=scheduler_module.SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
        cache_salt=salt,
    )
    measuring_req = scheduler_module.Request(
        request_id="__bench_0",
        prompt_token_ids=VllmBenchScheduler._bench_synthetic_token_ids(stub, salt, prompt_len),
        sampling_params=scheduler_module.SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
        cache_salt=salt,
    )

    seed_hashes = list(seed_req.block_hashes)
    measuring_hashes = list(measuring_req.block_hashes)
    assert len(seed_hashes) == prefix_tokens // block_size
    assert measuring_hashes[: len(seed_hashes)] == seed_hashes


def test_kvwarm_point_need_is_one_plus_repeats(monkeypatch):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    # Admission writes at the injected length, then one steady write per
    # repeated step: default repeats 3 -> need 4. The figure does not depend
    # on the point, because every real-KV point runs the repeats.
    assert VllmBenchScheduler._kvwarm_point_need(stub) == 4
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "5")
    assert VllmBenchScheduler._kvwarm_point_need(stub) == 6
    # Repeats floor at one steady step: two positions at minimum.
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "0")
    assert VllmBenchScheduler._kvwarm_point_need(stub) == 2


def test_kvwarm_covers_requires_ready_chains_deep_enough():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._kvwarm_plan = {2: 100}
    stub._kvwarm_building = False
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_chain_ids = ["c0", "c1"]
    stub._kvwarm_chain_prompts = {"c0": [1] * 50, "c1": [1] * 50}
    point = SimpleNamespace(batch_size=2, total_kv_read_tokens=10_000)
    # injected + need (1 + default repeats 3) must fit inside every chain's
    # prompt depth.
    assert VllmBenchScheduler._kvwarm_covers(stub, point, [46, 46])
    assert not VllmBenchScheduler._kvwarm_covers(stub, point, [47, 46])
    # A fleet still under construction never covers.
    stub._kvwarm_building = True
    assert not VllmBenchScheduler._kvwarm_covers(stub, point, [10, 10])
    stub._kvwarm_building = False
    # Fewer live chains than the point's batch never covers.
    wide = SimpleNamespace(batch_size=3, total_kv_read_tokens=10_000)
    assert not VllmBenchScheduler._kvwarm_covers(stub, wide, [10, 10, 10])


def _kvwarm_text_stub():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_grid_digest = "grid-digest"
    stub._fpm_dp_rank = 0
    stub._kvwarm_load_texts = lambda: ["alpha", "bravo", "charlie", "delta"]
    stub._kvwarm_tokenizer = lambda: SimpleNamespace(
        encode=lambda text, add_special_tokens=False: [ord(c) for c in text]
    )
    return stub


def test_kvwarm_chain_tokens_are_deterministic_and_extend_monotonically():
    first = VllmBenchScheduler._kvwarm_chain_token_ids(_kvwarm_text_stub(), 1, 6)
    again = VllmBenchScheduler._kvwarm_chain_token_ids(_kvwarm_text_stub(), 1, 6)
    assert first == again and len(first) >= 6
    # Deepening the same chain only extends: the shallow draw stays a strict
    # prefix (prefix-cache generational extension depends on this).
    stub = _kvwarm_text_stub()
    shallow = VllmBenchScheduler._kvwarm_chain_token_ids(stub, 2, 4)
    deep = VllmBenchScheduler._kvwarm_chain_token_ids(stub, 2, 12)
    assert deep[: len(shallow)] == shallow
    other = VllmBenchScheduler._kvwarm_chain_token_ids(_kvwarm_text_stub(), 3, 6)
    assert other != first


def test_synthetic_content_pool_windows_share_prefix_across_lengths(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", "sharegpt")
    monkeypatch.delenv("DYN_BENCH_POOL_TAG", raising=False)
    monkeypatch.delenv("DYN_BENCH_CONTENT_SEED", raising=False)
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 1_000
    stub._fpm_dp_rank = 0
    stub._bench_prefill_pool = list(range(1, 1_001))
    short = VllmBenchScheduler._bench_synthetic_token_ids(stub, "s", 48)
    long = VllmBenchScheduler._bench_synthetic_token_ids(stub, "s", 320)
    # Window start depends only on the seed: any two lengths are strict
    # prefixes -- the invariant the fake prefix-cache pairing relies on.
    assert long[:48] == short
    # Wrap-around past the pool end preserves both length and the invariant.
    wrapped = VllmBenchScheduler._bench_synthetic_token_ids(stub, "s", 1_500)
    assert len(wrapped) == 1_500 and wrapped[:320] == long


def test_synthetic_content_chain_mode_routes_through_kvwarm_chains(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", "sharegpt_chain")
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 1_000
    stub._fpm_dp_rank = 0
    seen = []
    stub._kvwarm_chain_token_ids = lambda idx, depth: (seen.append((idx, depth)) or [7] * depth)
    out = VllmBenchScheduler._bench_synthetic_token_ids(stub, "salt", 9)
    assert out == [7] * 9
    ((idx, depth),) = seen
    # Derived chain indices stay clear of the grid's own chain range and are
    # deterministic per seed.
    assert depth == 9 and 20_000_000 <= idx < 21_000_000
    VllmBenchScheduler._bench_synthetic_token_ids(stub, "salt", 9)
    assert seen[1] == (idx, 9)


def test_content_pool_is_built_once_and_guards_small_datasets(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", "sharegpt")
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 1_000
    stub._fpm_dp_rank = 0
    calls = []
    stub._kvwarm_load_texts = lambda: calls.append(1) or ["x" * 5_000]
    stub._kvwarm_tokenizer = lambda: SimpleNamespace(encode=lambda text, add_special_tokens=False: [1] * len(text))
    VllmBenchScheduler._bench_synthetic_token_ids(stub, "a", 16)
    VllmBenchScheduler._bench_synthetic_token_ids(stub, "b", 16)
    assert calls == [1]
    tiny = VllmBenchScheduler.__new__(VllmBenchScheduler)
    tiny._bench_vocab_size = 1_000
    tiny._fpm_dp_rank = 0
    tiny._kvwarm_load_texts = lambda: ["too small"]
    tiny._kvwarm_tokenizer = lambda: SimpleNamespace(encode=lambda text, add_special_tokens=False: [1] * len(text))
    with pytest.raises(RuntimeError, match="pool too small"):
        VllmBenchScheduler._bench_synthetic_token_ids(tiny, "a", 16)


def test_kvwarm_decode_reorder_pins_warmup_replicas_first():
    real = [
        BenchmarkPoint(point_type="decode", total_kv_read_tokens=kv, batch_size=b)
        for b, kv in ((8, 128), (8, 4096), (16, 256))
    ]
    replica = replace(real[0], sample_reasons=["eager_warmup"])
    ordered = VllmBenchScheduler._kvwarm_order_decode_points([*real, replica])
    assert ordered[0] is replica
    assert [(p.batch_size, p.total_kv_read_tokens) for p in ordered[1:]] == [
        (16, 256),
        (8, 4096),
        (8, 128),
    ]


def test_eager_warmup_points_dedupe_and_flag():
    EAGER_WARMUP_REASON = scheduler_module.EAGER_WARMUP_REASON  # noqa: N806
    grid = [
        BenchmarkPoint(
            point_type="decode",
            batch_size=513,
            total_kv_read_tokens=513,
            expected_capture_size=None,
        ),
        BenchmarkPoint(
            point_type="decode",
            batch_size=513,
            total_kv_read_tokens=2048,
            expected_capture_size=None,
        ),
        BenchmarkPoint(
            point_type="decode",
            batch_size=512,
            total_kv_read_tokens=512,
            expected_capture_size=512,
        ),
        BenchmarkPoint(
            point_type="prefill",
            batch_size=1,
            total_prefill_tokens=1024,
            total_kv_read_tokens=0,
            expected_capture_size=None,
        ),
        BenchmarkPoint(
            point_type="prefill",
            batch_size=2,
            total_prefill_tokens=1024,
            total_kv_read_tokens=4096,
            expected_capture_size=None,
        ),
        BenchmarkPoint(
            point_type="prefill",
            batch_size=1,
            total_prefill_tokens=256,
            total_kv_read_tokens=0,
            expected_capture_size=256,
        ),
    ]
    stub = SimpleNamespace(_bench_grid=grid)
    replicas = VllmBenchScheduler._bench_eager_warmup_points(stub)

    assert [(p.point_type, p.batch_size, p.total_prefill_tokens) for p in replicas] == [
        ("decode", 513, 0),
        ("prefill", 1, 1024),
    ]
    assert all(p.sample_reasons == [EAGER_WARMUP_REASON] for p in replicas)
    # originals untouched
    assert all(EAGER_WARMUP_REASON not in p.sample_reasons for p in grid)


def test_warmup_replica_with_failed_validation_is_discarded_not_skipped():
    """A warmup replica whose FPM fails shape validation must be discarded:
    recording it in skipped_points would mark the whole artifact unusable
    even though every real measurement succeeded."""
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=9,
        total_kv_read_tokens=48,
        batch_size=3,
        sample_reasons=[scheduler_module.EAGER_WARMUP_REASON],
    )
    stub = _benchmark_save_stub(
        point,
        [
            {
                "scheduled_requests": {
                    "num_decode_requests": 3,
                    "sum_decode_kv_tokens": 47,  # mismatch -> validation failure
                }
            }
        ],
    )

    VllmBenchScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == []
    assert stub._bench_current_point is None
    record = stub._bench_warmup_evidence[0]
    assert record.kind == "eager_shape"
    assert record.status == "failed"
    assert record.requested_shape["total_kv_read_tokens"] == 48
    assert record.validation == {
        "status": "failed",
        "reason": "measured_decode_context_mismatch",
        "scope": "attention_dp_group",
        "failed_dp_rank": 0,
    }


def test_warmup_replica_injection_failure_is_discarded_not_skipped():
    """A warmup replica that dies BEFORE producing an FPM (decode injection
    shortfall) must also stay out of skipped-point accounting: every
    ``_bench_skip_point`` caller shares the central warmup exemption."""
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=9,
        total_kv_read_tokens=48,
        batch_size=3,
        sample_reasons=[scheduler_module.EAGER_WARMUP_REASON],
    )
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_drain_if_pending = MagicMock(return_value=False)
    stub._bench_active_req_ids = set()
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub._bench_skipped_points = []
    stub._bench_results = []
    stub.deferred_frees = deque()  # nothing fenced
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_inject_fake_decode = MagicMock(return_value=SimpleNamespace(total_num_scheduled_tokens=0))

    output = VllmBenchScheduler._bench_step_decode(stub)

    assert output is None
    assert stub._bench_current_point is None
    assert stub._bench_skipped_points == []
    stub._bench_cleanup_requests.assert_called_once_with()
    record = stub._bench_warmup_evidence[0]
    assert record.status == "failed"
    assert record.validation == {
        "status": "not_performed",
        "reason": "decode_injection_failed",
    }


def test_skip_point_exempts_warmup_replicas_on_every_path():
    """The exemption lives in ``_bench_skip_point`` itself, so fake-prefix,
    injection, and validation failures are all covered; real points still
    book a skipped entry."""
    warmup = BenchmarkPoint(
        point_type="prefill",
        benchmark_id=1,
        total_prefill_tokens=64,
        batch_size=1,
        sample_reasons=[scheduler_module.EAGER_WARMUP_REASON],
    )
    real = BenchmarkPoint(
        point_type="prefill",
        benchmark_id=2,
        total_prefill_tokens=64,
        batch_size=1,
    )
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_skipped_points = []
    stub._bench_results = []

    for reason in (
        "fake_prefix_cache_allocation_failed",
        "prefill_injection_failed",
        "measured_batch_size_mismatch",
    ):
        VllmBenchScheduler._bench_skip_point(stub, warmup, reason)
    assert stub._bench_skipped_points == []

    VllmBenchScheduler._bench_skip_point(stub, real, "prefill_injection_failed")
    assert stub._bench_skipped_points == [SkippedBenchmarkPoint(point=real, reason="prefill_injection_failed")]


@pytest.mark.parametrize("injected", [0, 1])
def test_global_warmup_records_completion_without_claiming_configured_steps(injected):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_config = BenchmarkConfig(warmup_iterations=5)
    stub._bench_results = []
    stub._bench_active_req_ids = set()
    stub._bench_current_fpms = []
    stub._bench_cleanup_requests = MagicMock()
    stub.requests = {}

    def inject(**_kwargs):
        if injected:
            stub._bench_active_req_ids.add("warmup")
        return injected

    stub._bench_inject_prefill = inject
    stub._bench_step_warmup()
    record = stub._bench_warmup_evidence[0]
    assert record.requested_shape == {"prompt_lengths": [256], "max_tokens": 5}
    if injected:
        # One completed prefill can terminate on EOS; configured max_tokens=5
        # is not evidence of five decode forwards having run.
        scheduled = scheduler_module.ScheduledRequestMetrics(num_prefill_requests=1, sum_prefill_tokens=256)
        stub._bench_forward_index = 1
        stub._bench_observe_warmup(scheduled)
        stub._bench_step_warmup()
        assert record.status == "completed"
        assert record.observed_forward_count == 1
        assert record.first_scheduled_requests.sum_prefill_tokens == 256
        assert record.last_scheduled_requests.num_decode_requests == 0
        assert record.forward_index_end == 1
        assert record.validation == {"status": "not_performed", "reason": None}
    else:
        assert record.status == "failed"
        assert record.observed_forward_count == 0
        assert record.validation["reason"] == "warmup_injection_failed"


def test_real_prefix_preparation_records_attempt_order(monkeypatch):
    point = BenchmarkPoint("prefill", total_prefill_tokens=25, total_kv_read_tokens=40, batch_size=3)
    stub, _ = _realseed_prefill_stub(point, monkeypatch)
    for _ in range(3):
        stub._bench_step_prefill()
        stub._bench_forward_index += 1
    records = stub._bench_warmup_evidence
    assert [record.kind for record in records] == [
        "real_prefix_seed",
        "real_prefix_shape",
    ]
    assert [(record.forward_index_start, record.forward_index_end) for record in records] == [(0, 1), (1, 2)]
    assert all(record.status == "completed" for record in records)
    assert all(record.validation["status"] == "not_performed" for record in records)


# ---------------------------------------------------------------------------
# KV warm-up lifecycle hardening (review follow-ups)
# ---------------------------------------------------------------------------


def _kvwarm_no_dataset_resolution():
    raise AssertionError("the gate test must not resolve the real dataset")


def _kvwarm_gate_stub(*, state_groups=(), experts=8, ep=True, prefix=True):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_expert_parallel=ep),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(num_experts=experts), hf_text_config=None),
    )
    stub.cache_config = SimpleNamespace(enable_prefix_caching=prefix)
    groups = [SimpleNamespace(kv_cache_spec=type(name, (), {})()) for name in state_groups]
    stub.kv_cache_manager = SimpleNamespace(kv_cache_config=SimpleNamespace(kv_cache_groups=groups))
    # Host-local inputs the gate proves: a pool that holds one chain at the
    # depth cap (max_model_len - 4 = 60 tokens) and a tokenizer. The dataset
    # itself is never resolved here (that would download it); tests that
    # exercise the real loader point it at a temporary dump.
    stub.max_model_len = 64
    stub._kvwarm_resolve_dataset = _kvwarm_no_dataset_resolution
    stub._kvwarm_load_texts = lambda: ["alpha " * 20, "bravo " * 20]
    stub._kvwarm_tokenizer = lambda: SimpleNamespace(
        encode=lambda text, add_special_tokens=False: [ord(c) for c in text]
    )
    return stub


def _kvwarm_native_gate_stub(*, experts=8, ep=False, prefix=False):
    stub = _kvwarm_gate_stub(experts=experts, ep=ep, prefix=prefix)
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups = [
        _make_full_attention_group(["0"]),
        _make_sliding_window_group(["1"], sliding_window=512),
        _make_sliding_window_group(["2"], sliding_window=4, block_size=4),
    ]
    return stub


@pytest.mark.parametrize("experts,ep,prefix", [(8, False, False), (8, True, True)])
def test_kvwarm_sliding_window_uses_native_prefills_without_ep_or_prefix_cache(experts, ep, prefix):
    stub = _kvwarm_native_gate_stub(experts=experts, ep=ep, prefix=prefix)

    assert stub._kvwarm_warm_eligible()
    assert stub._kvwarm_native
    assert stub._kvwarm_meta["initialization_strategy"] == "native_exact_context"


def test_kvwarm_native_skips_dense_attention_only_layouts():
    # Dense attention-only models are content-insensitive: synthetic KV is
    # correct by construction, so native prefill would add cost and no fidelity.
    stub = _kvwarm_native_gate_stub(experts=0, ep=False, prefix=False)

    assert not stub._kvwarm_warm_eligible()
    assert not stub._kvwarm_native
    assert stub._kvwarm_meta["skip_reason"] == "dense_model_content_insensitive"
    assert "initialization_strategy" not in stub._kvwarm_meta


def test_kvwarm_native_reads_experts_from_the_text_config():
    # Inkling's HF config: no top-level expert keys, text_config.n_routed_experts.
    stub = _kvwarm_native_gate_stub(ep=False, prefix=False)
    stub.vllm_config.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(),
        hf_text_config=SimpleNamespace(n_routed_experts=256),
    )

    assert stub._kvwarm_warm_eligible()
    assert stub._kvwarm_native


def _with_state_group(stub):
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups.append(
        SimpleNamespace(kv_cache_spec=type("MambaSpec", (), {})())
    )
    return stub


@pytest.mark.parametrize("experts", [8, 0])
def test_kvwarm_native_admits_recurrent_state_layouts(experts):
    stub = _with_state_group(_kvwarm_native_gate_stub(experts=experts, ep=False))

    assert stub._kvwarm_warm_eligible()
    assert stub._kvwarm_native
    assert stub._kvwarm_meta["initialization_strategy"] == "native_exact_context"


def test_kvwarm_native_admits_full_attention_plus_state_without_windows():
    # GLM-5.3-Flash / Qwen3-Next shape: full (or MLA) attention + KDA/Mamba state.
    stub = _kvwarm_gate_stub(experts=8, ep=False, prefix=False)
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups = [
        _make_full_attention_group(["0"]),
        SimpleNamespace(kv_cache_spec=type("MambaSpec", (), {})()),
    ]

    assert stub._kvwarm_warm_eligible()
    assert stub._kvwarm_native


def test_kvwarm_random_kda_keeps_shared_chain_for_state_layouts():
    stub = _with_state_group(_kvwarm_native_gate_stub(experts=8, ep=True, prefix=True))
    stub._bench_random_kda = True

    stub._kvwarm_warm_eligible()

    assert not stub._kvwarm_native
    assert "initialization_strategy" not in stub._kvwarm_meta


def test_kvwarm_native_wins_over_hybrid_live_state(caplog):
    stub = _with_state_group(_kvwarm_native_gate_stub(experts=8, ep=True, prefix=True))
    stub._bench_hybrid_live_state = True

    with caplog.at_level(logging.INFO, logger=scheduler_module.logger.name):
        assert stub._kvwarm_warm_eligible()

    assert stub._kvwarm_native
    assert any("live-state" in record.getMessage() for record in caplog.records)


def test_kvwarm_native_rejects_unsupported_spec_with_state():
    stub = _with_state_group(_kvwarm_native_gate_stub(experts=8, ep=True, prefix=True))
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups.append(
        SimpleNamespace(kv_cache_spec=type("ChunkedLocalAttentionSpec", (), {})())
    )

    stub._kvwarm_warm_eligible()

    assert not stub._kvwarm_native


def test_kvwarm_native_stage_prefills_exact_heterogeneous_contexts():
    contexts = (513, 512)  # Admission lengths (ctx - 1) of contexts 514 and 513.
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._kvwarm_native = True
    stub._kvwarm_seq = 0
    stub._kvwarm_chain_ids = []
    stub._kvwarm_chain_prompts = {}
    stub._fpm_dp_rank = 0
    stub._bench_block_hasher = None
    stub._kvwarm_chain_token_ids = lambda index, depth: [index + 1] * depth
    stub.add_request = MagicMock()
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=5,
        batch_size=2,
        total_kv_read_tokens=sum(contexts) + 2,
    )

    stub._kvwarm_start_stage(2, max(contexts), point=point)

    requests = [call_.args[0] for call_ in stub.add_request.call_args_list]
    assert [len(request.prompt_token_ids) for request in requests] == list(contexts)
    assert [request.num_computed_tokens for request in requests] == [0, 0]
    assert len({request.cache_salt for request in requests}) == 2
    first_salts = {request.cache_salt for request in requests}
    stub._kvwarm_chain_ids = []
    stub._kvwarm_chain_prompts = {}
    stub.add_request.reset_mock()

    stub._kvwarm_start_stage(2, max(contexts), point=replace(point, benchmark_id=6))

    assert first_salts.isdisjoint(call_.args[0].cache_salt for call_ in stub.add_request.call_args_list)


def test_kvwarm_native_plan_prices_one_fleet_and_rebuilds_each_point():
    stub = _kvwarm_planner_stub(usable_blocks=4)
    stub._kvwarm_native = True
    points = [
        BenchmarkPoint(
            point_type="decode",
            benchmark_id=index,
            batch_size=2,
            total_kv_read_tokens=2 * context,
        )
        for index, context in enumerate((31, 17, 2), start=1)
    ]
    stub._bench_grid = deque(points)

    stub._kvwarm_prepare("decode")

    assert not stub._kvwarm_plan_covers(points[0])  # Six blocks including repeats.
    assert stub._kvwarm_plan_covers(points[1])  # Four native blocks, no shadows.
    assert stub._kvwarm_plan_covers(points[2])
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_soft_timeout_elapsed = lambda: False
    stub._bench_frees_pending = lambda: False
    stub._kvwarm_shed_chains = MagicMock()
    stub._kvwarm_start_stage = MagicMock()
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_stage_point = points[1]
    stub._kvwarm_chain_ids = []  # Previous point was promoted and retired.
    stub._bench_grid = deque([points[2]])

    assert stub._kvwarm_step_busy()
    stub._kvwarm_start_stage.assert_called_once_with(2, 1, point=points[2])


@pytest.mark.parametrize("fail_first_warmup", [False, True])
def test_kvwarm_native_grid_numbering_preserves_each_execution(monkeypatch, fail_first_warmup):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    points = {
        "schema_version": 1,
        "prefill": [],
        "decode": [
            {"batch_size": batch, "total_kv_read_tokens": context}
            for batch, context in ((1, 1), (2, 9), (1, 7), (20, 40), (2, 33), (1, 7))
        ],
    }
    stubs = []
    for rank, num_blocks in enumerate((64, 96)):
        stub = _explicit_grid_stub("decode", points)
        gate = _kvwarm_native_gate_stub()
        stub.vllm_config = gate.vllm_config
        stub._kvwarm_load_texts = gate._kvwarm_load_texts
        stub._kvwarm_tokenizer = gate._kvwarm_tokenizer
        stub._kvwarm_resolve_dataset = _kvwarm_no_dataset_resolution
        stub.max_model_len = 64
        stub.block_size = stub._bench_hash_block_size = 16
        stub.cache_config = SimpleNamespace(enable_prefix_caching=False, block_size=16)
        stub._bench_decode_capture_sizes = []
        stub._bench_decode_cudagraph_mode = "NONE"
        stub._bench_cudagraph_capture_sizes = []
        stub._bench_vocab_size = 0
        config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=list(gate.kv_cache_manager.kv_cache_config.kv_cache_groups),
        )
        stub.kv_cache_manager = kv_cache_manager.KVCacheManager(
            config,
            max_model_len=stub.max_model_len,
            scheduler_block_size=16,
            hash_block_size=16,
            max_in_flight_tokens=16,
            enable_caching=False,
        )
        # Exercise the real capacity/eligibility probe, preparation, numbering,
        # and dispatch. Only dataset/tokenizer I/O and engine execution are doubles.
        del stub._bench_make_local_capacity
        stub._fpm_dp_rank = rank
        stub._bench_active_req_ids = set()
        stub._bench_current_point = None
        stub._bench_results = []
        stub._bench_drain_pending = False
        stub._bench_phase = _BenchPhase.DECODE_SWEEP
        stub._bench_start_timing = lambda: None
        stub._bench_soft_timeout_elapsed = lambda: False
        stub._bench_stop_at_timeout_boundary = lambda phase: False
        stub._bench_inject_fake_decode = MagicMock(
            side_effect=AssertionError("numbered native point fell back to fake decode")
        )
        stub._bench_block_hasher = None
        stub._schedule_times = deque()
        stub.deferred_frees = deque()
        stub.requests = {}
        stub.running = []
        stub.finished_req_ids = set()
        # Read on vLLM 0.33 (CPU, XPU, enterprise images); remove once they ship 0.34.
        stub.use_v2_model_runner = True
        stub.needs_kv_cache_zeroing = False
        stub.connector = stub.ec_connector = None
        stub.sched_step_seq = 0
        stubs.append(stub)

    common = scheduler_module._BenchmarkCapacityEnvelope.common([stub._bench_make_local_capacity() for stub in stubs])
    histories = []
    for stub in stubs:
        sync = MagicMock()
        sync.negotiate_capacity.return_value = common
        sync.stage_round.side_effect = lambda seq, batch, phase, ok: SimpleNamespace(all_done=phase == "done", ok=ok)
        stub._bench_synchronizer = sync

        def add_request(request, stub=stub):
            stub.requests[request.request_id] = request
            stub.running.append(request)

        def finish_requests(req_ids, stub=stub):
            for req_id in req_ids:
                request = stub.requests.pop(req_id)
                stub.kv_cache_manager.free(request)
                if request in stub.running:
                    stub.running.remove(request)

        stub.add_request = add_request
        stub._bench_finish_requests = finish_requests
        stub._bench_build_grid()
        grid = list(stub._bench_grid)
        assert stub._kvwarm_meta["warm_eligible"]
        assert stub._kvwarm_meta["initialization_strategy"] == "native_exact_context"
        assert [(p.batch_size, p.total_kv_read_tokens) for p in grid] == [
            (1, 1),
            (2, 9),  # Eager replicas retain their original order.
            (2, 33),
            (2, 9),
            (1, 7),
            (1, 7),
            (1, 1),
            (20, 40),
            (20, 40),  # Warmup and real point cannot fit repeated native writes.
        ]
        assert [p.benchmark_id for p in grid] == [7, 8, 1, 2, 3, 4, 5, 9, 6]
        payload = json.dumps([asdict(point) for point in grid], sort_keys=True, separators=(",", ":")).encode()
        assert stub._bench_grid_digest == hashlib.sha256(payload).hexdigest()
        sync.synchronize_grid.assert_called_once_with(
            grid_digest=stub._bench_grid_digest, expected_points=6, missing_phases=[]
        )
        seen_requests = set()
        seen_salts = set()
        history = []
        for index, point in enumerate(grid):
            if point.batch_size == 20:
                # Planned fallbacks stay synthetic; this test only dispatches
                # the eligible points (fallback execution has separate coverage).
                assert not stub._kvwarm_plan_covers(point)
                assert not stub._kvwarm_step_busy()
                assert stub._bench_grid.popleft() is point
                continue
            # Start through the same state-machine entry as schedule(), without
            # preassigning IDs or mocking coverage/the native stage start.
            assert stub._bench_step() is None
            assert stub._kvwarm_building, "numbered point must start a native stage"
            assert stub._kvwarm_plan_covers(point)
            assert len(stub._kvwarm_plan) == len(grid)
            injected = [
                max(1, length - 1)
                for length in stub._bench_decode_context_lengths(point.total_kv_read_tokens, point.batch_size)
            ]
            requests = [stub.requests[req_id] for req_id in stub._kvwarm_chain_ids]
            assert [len(request.prompt_token_ids) for request in requests] == injected
            assert all(request.num_computed_tokens == 0 for request in requests)
            req_ids = {request.request_id for request in requests}
            salts = {request.cache_salt for request in requests}
            assert seen_requests.isdisjoint(req_ids)
            assert seen_salts.isdisjoint(salts)
            seen_requests.update(req_ids)
            seen_salts.update(salts)
            for request, length in zip(requests, injected, strict=False):
                assert stub.kv_cache_manager.allocate_slots(request, length) is not None
                request.num_computed_tokens = length
                request.append_output_token_ids(7)
                request.status = RequestStatus.RUNNING
            if fail_first_warmup and index == 0:
                # A failed replica must not demote the later measured execution
                # at identical coordinates, even though both began with ID zero.
                requests[0].num_computed_tokens += 1
                assert stub._bench_step() is None
                assert not stub._kvwarm_plan_covers(point)
                assert stub._kvwarm_plan_covers(grid[6])
                assert stub._bench_grid.popleft() is point
                continue
            assert stub._bench_step() is None  # Park and settle the real prefill.
            assert not stub._kvwarm_building
            output = stub._bench_step()
            assert output is not None
            assert output.scheduled_new_reqs == []
            assert output.scheduled_cached_reqs.num_computed_tokens == injected
            assert set(output.scheduled_cached_reqs.req_ids) == req_ids
            assert stub._kvwarm_seed_regime(stub._bench_current_point) == "real_kv"
            history.append((point.benchmark_id, injected))
            # Advance native state before retiring it: an independent repetition
            # must receive fresh prefills, never these already-advanced requests.
            for request in requests:
                request.num_computed_tokens += 1
                request.append_output_token_ids(7)
            stub._bench_cleanup_requests()
            stub._bench_current_point = None
        assert not stub.requests
        assert stub.kv_cache_manager.block_pool.get_num_free_blocks() == (
            stub.kv_cache_manager.kv_cache_config.num_blocks - 1
        )
        assert stub._kvwarm_meta["points_fake_fallback"] == 0
        assert stub._kvwarm_meta["capacity_fallbacks"] == [
            {
                "benchmark_id": benchmark_id,
                "batch": 20,
                "total_kv_read_tokens": 40,
                "depth": 1,
                "required_blocks": 80,
                "usable_blocks": 63,
            }
            for benchmark_id in (9, 6)
        ]
        histories.append((history, sync.stage_round.call_args_list))
    assert stubs[0]._bench_grid_digest == stubs[1]._bench_grid_digest
    assert stubs[0]._kvwarm_plan == stubs[1]._kvwarm_plan
    assert histories[0] == histories[1]


def _kvwarm_native_resume_stub():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._kvwarm_native = True
    stub._kvwarm_chain_ids = ["chain-a", "chain-b"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 3, "chain-b": [2] * 4}
    requests = [
        SimpleNamespace(
            request_id=req_id,
            num_computed_tokens=length,
            num_output_tokens=1,
            num_output_placeholders=0,
            all_token_ids=list(range(length + 1)),
            is_finished=lambda: False,
        )
        for req_id, length in (("chain-a", 3), ("chain-b", 4))
    ]
    stub.requests = {request.request_id: request for request in requests}
    stub.running = []
    stub._bench_active_req_ids = set()
    stub._bench_random_kda = False
    stub._kvwarm_borrowed_ids = set()
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([11], [21])
    kv = MagicMock()
    kv.allocate_slots.return_value = blocks
    kv.get_block_ids.side_effect = lambda req_id: (([1, 11], [2, 21]) if req_id == "chain-a" else ([3, 12], [4, 22]))
    kv.take_kv_cache_block_copies.return_value = ([(8, 9)], ["retained"])
    kv.num_kv_cache_groups = 2
    stub.kv_cache_manager = kv
    stub.sched_step_seq = 10
    stub._free_cow_retained_blocks = MagicMock()
    stub.num_lookahead_tokens = 0
    # Read on vLLM 0.33 (CPU, XPU, enterprise images); remove once they ship 0.34.
    stub.use_v2_model_runner = True
    stub.needs_kv_cache_zeroing = False
    stub.finished_req_ids = set()
    stub.connector = None
    stub.ec_connector = None
    return stub, requests


@pytest.mark.parametrize("with_state", [False, True])
def test_kvwarm_native_resume_continues_private_requests_and_preserves_runner_state(
    with_state,
):
    stub, requests = _kvwarm_native_resume_stub()
    delta = ([11], [21])
    if with_state:
        # Second group is a Mamba/KDA state group holding one live state block
        # per request; this decode step reuses it, so its delta is empty.
        delta = ([11], [])
        blocks = stub.kv_cache_manager.allocate_slots.return_value
        blocks.get_block_ids.return_value = delta

    output = stub._kvwarm_resume_native()

    assert output.total_num_scheduled_tokens == 2
    # Cached path only: runners rebuild request state just for new requests.
    assert output.scheduled_new_reqs == []
    assert stub.running == requests
    assert all(stub.requests[request.request_id] is request for request in requests)
    assert stub._bench_active_req_ids == {"chain-a", "chain-b"}
    assert stub._kvwarm_chain_ids == []
    assert stub._kvwarm_borrowed_ids == set()
    cached = output.scheduled_cached_reqs
    assert cached.num_computed_tokens == [3, 4]
    # The runner keeps the parked tables and accepts only the appended delta.
    assert cached.new_block_ids == [delta, delta]
    assert output.kv_cache_block_copies == [(8, 9)]
    stub._free_cow_retained_blocks.assert_called_once_with(["retained"], 11)
    assert stub._kvwarm_native_resume_ids == set()


def _kvwarm_native_build_stub():
    stub = _kvwarm_planner_stub(usable_blocks=100)
    stub._kvwarm_native = True
    point = BenchmarkPoint(point_type="decode", benchmark_id=1, batch_size=2, total_kv_read_tokens=9)
    next_point = replace(point, benchmark_id=2, total_kv_read_tokens=5)
    stub._bench_grid = deque([point, next_point])
    stub._kvwarm_prepare("decode")
    stub._kvwarm_meta_init()["stages"] = []
    stub._kvwarm_stage_point = point
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_building = True
    stub._kvwarm_stage_t0 = time.monotonic()
    stub._kvwarm_chain_ids = ["chain-a", "chain-b"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 4, "chain-b": [2] * 3}
    stub.requests = {
        req_id: SimpleNamespace(
            request_id=req_id,
            num_computed_tokens=len(tokens),
            num_output_placeholders=1,
        )
        for req_id, tokens in stub._kvwarm_chain_prompts.items()
    }
    stub.running = list(stub.requests.values())
    stub._kvwarm_native_pool_shortfall = MagicMock(return_value=0)
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_soft_timeout_elapsed = lambda: False
    stub._bench_frees_pending = lambda: False
    stub._bench_finish_requests = MagicMock()
    return stub, point, next_point


def test_kvwarm_native_parks_exact_contexts_until_all_async_outputs_drain():
    stub, point, _ = _kvwarm_native_build_stub()
    assert stub._kvwarm_step_busy()
    assert stub.running == []
    assert stub._kvwarm_building
    assert not stub._kvwarm_covers(point, [4, 3])
    stub._kvwarm_native_pool_shortfall.assert_not_called()

    stub.requests["chain-a"].num_output_placeholders = 0
    assert stub._kvwarm_step_busy()
    assert stub._kvwarm_building
    stub.requests["chain-b"].num_output_placeholders = 0
    assert stub._kvwarm_step_busy()
    assert not stub._kvwarm_building
    assert stub._kvwarm_covers(point, [4, 3])
    assert not stub._kvwarm_covers(point, [3, 3])
    assert not stub._kvwarm_step_busy()


@pytest.mark.parametrize("failure", ["overshoot", "vanished", "capacity", "timeout"])
def test_kvwarm_native_failure_releases_fleet_and_preserves_other_contexts(failure):
    stub, point, next_point = _kvwarm_native_build_stub()
    for request in stub.requests.values():
        request.num_output_placeholders = 0
    if failure == "overshoot":
        stub.requests["chain-a"].num_computed_tokens += 1
    elif failure == "vanished":
        del stub.requests["chain-a"]
    elif failure == "capacity":
        stub._kvwarm_native_pool_shortfall.return_value = 1
    else:
        stub._bench_soft_timeout_elapsed = lambda: True

    assert stub._kvwarm_step_busy()

    stub._bench_finish_requests.assert_called_once_with(["chain-a", "chain-b"])
    assert stub._kvwarm_chain_ids == []
    assert not stub._kvwarm_plan_covers(point)
    assert stub._kvwarm_plan_covers(next_point)
    assert stub._kvwarm_meta_init()["stages"][0]["failed"]
    assert stub._kvwarm_meta_init()["stages"][0]["benchmark_id"] == point.benchmark_id
    assert not stub._kvwarm_step_busy()  # The failed context is not rebuilt.


def test_kvwarm_native_dp_waits_for_peers_and_demotes_only_the_failed_context():
    stub, point, next_point = _kvwarm_native_build_stub()
    for request in stub.requests.values():
        request.num_output_placeholders = 0
    sync = MagicMock()
    stub._bench_synchronizer = sync
    sync.stage_round.side_effect = [
        SimpleNamespace(all_done=False),
        SimpleNamespace(all_done=True, ok=False),
        SimpleNamespace(all_done=False),
    ]

    assert stub._kvwarm_step_busy()  # Locally ready, still waiting for peer.
    assert stub._kvwarm_plan_covers(point)
    assert stub._kvwarm_stage_local[:2] == (2, True)
    assert stub._kvwarm_step_busy()  # Peer failed; group demotes this point.
    assert not stub._kvwarm_plan_covers(point)
    assert stub._kvwarm_plan_covers(next_point)
    assert stub._kvwarm_chain_ids == []
    assert not stub._kvwarm_step_busy()
    stub._bench_finish_requests.assert_called_once_with(["chain-a", "chain-b"])


def test_kvwarm_native_capacity_counts_resident_blocks_not_evicted_placeholders():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._kvwarm_chain_ids = ["chain"]
    stub._kvwarm_chain_prompts = {"chain": [1] * 8}
    stub._kvwarm_native_required_blocks = lambda contexts: 4
    group = SimpleNamespace(
        req_to_blocks={"chain": [SimpleNamespace(is_null=True)] * 20 + [SimpleNamespace(is_null=False)] * 2}
    )
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=[group]),
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 1),
    )

    assert stub._kvwarm_native_pool_shortfall() == 1


def test_kvwarm_native_capacity_uses_sliding_window_admission_caps():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub.max_model_len = 1024
    stub.num_lookahead_tokens = 0
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=[
                SimpleNamespace(block_size=16),
                SimpleNamespace(block_size=4, max_admission_blocks_per_request=4),
            ]
        )
    )

    # 511 prefilled tokens + admission + three steady writes; the full
    # group holds 33 blocks, while the native finite window needs only four.
    assert stub._kvwarm_native_required_blocks([511]) == 37


@pytest.mark.parametrize(
    "modes",
    [("none",), ("align",), ("align", "align")],
    ids=["none", "align", "two_align"],
)
def test_kvwarm_native_capacity_counts_mamba_state_blocks(modes):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    full = SimpleNamespace(block_size=16)
    # Three state blocks per request and state group in every mode: align holds
    # 2 + 0 speculative + 1 checkpoint; "none" (block size = max_model_len)
    # holds 1 + 2 speculative.
    states = [
        (
            SimpleNamespace(
                block_size=16,
                mamba_cache_mode="align",
                num_speculative_blocks=0,
                kv_cache_spec=SimpleNamespace(num_prefill_checkpoint_blocks=1),
            )
            if mode == "align"
            else SimpleNamespace(block_size=4096, mamba_cache_mode="none", num_speculative_blocks=2)
        )
        for mode in modes
    ]
    stub.kv_cache_manager = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[full, *states]))
    stub.block_size = 16
    stub.num_lookahead_tokens = 0
    stub._kvwarm_giant_repeats = lambda: 3
    stub._bench_capacity_limit = lambda name: 4096

    # Per request: ceil((ctx + 1 + 3) / 16) full-attention blocks + 3 state
    # blocks per state group. Each align group adds one block per stage: a
    # prefill ending on a hash boundary inside a Mamba block registers its own
    # partial tail, and the first decode's admission check asks that group for
    # one block more than it allocates; the coordinator sums the asks.
    state_blocks = 3 * len(modes)
    expected = (3 + state_blocks) + (1 + state_blocks) + modes.count("align")
    assert stub._kvwarm_native_required_blocks([31, 12]) == expected


@pytest.mark.parametrize("after_admission", [False, True])
@pytest.mark.parametrize("allocation_raises", [False, True])
def test_kvwarm_native_failed_resume_remains_owned_for_cleanup(allocation_raises, after_admission):
    stub, _ = _kvwarm_native_resume_stub()
    if after_admission:
        stub._kvwarm_resume_native()
    stub.kv_cache_manager.allocate_slots.return_value = None
    if allocation_raises:
        stub.kv_cache_manager.allocate_slots.side_effect = RuntimeError("allocation failed")
    stub._bench_finish_requests = MagicMock()
    stub._schedule_times = deque()
    with pytest.raises(RuntimeError, match="allocation failed"):
        if after_admission:
            stub._bench_make_steady_step()
        else:
            stub._kvwarm_resume_native()
    assert stub._bench_active_req_ids == {"chain-a", "chain-b"}
    stub.kv_cache_manager.block_pool.free_blocks.assert_called_once_with(["retained"])

    stub._bench_cleanup_requests()

    assert stub._bench_active_req_ids == set()
    assert stub._kvwarm_native_resume_ids == set()
    assert set(stub._bench_finish_requests.call_args.args[0]) == {"chain-a", "chain-b"}


@pytest.mark.parametrize("after_native", [False, True])
def test_kvwarm_synthetic_fallback_releases_copies_after_failed_steady_allocation(
    after_native,
):
    stub, requests = _kvwarm_native_resume_stub()
    if after_native:
        stub._kvwarm_resume_native()
        stub._bench_finish_requests = MagicMock()
        stub._schedule_times = deque()
        stub._bench_cleanup_requests()
    # The next fleet uses synthetic fallback, even on a native-capable layout.
    stub.running = requests
    stub._bench_active_req_ids = {request.request_id for request in requests}
    stub._free_cow_retained_blocks.reset_mock()
    blocks = stub.kv_cache_manager.allocate_slots.return_value
    stub.kv_cache_manager.allocate_slots.side_effect = [blocks, None]
    stub.kv_cache_manager.take_kv_cache_block_copies.return_value = (
        [(31, 32)],
        ["fallback-retained"],
    )

    assert stub._bench_make_steady_step() is None
    stub.kv_cache_manager.block_pool.free_blocks.assert_called_once_with(["fallback-retained"])
    stub._free_cow_retained_blocks.assert_not_called()
    assert stub._bench_active_req_ids == {request.request_id for request in requests}


def test_kvwarm_native_decode_dispatch_uses_real_continuation_and_provenance():
    stub, requests = _kvwarm_native_resume_stub()
    point = BenchmarkPoint(point_type="decode", benchmark_id=7, batch_size=2, total_kv_read_tokens=9)
    for request, context in zip(requests, (4, 3), strict=True):
        request.num_computed_tokens = context
        request.all_token_ids = list(range(context + 1))
        stub._kvwarm_chain_prompts[request.request_id] = list(range(context))
    stub._kvwarm_stage_point = point
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_building = False
    stub._kvwarm_plan = {stub._kvwarm_plan_key(point): 4}
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_drain_pending = False
    stub._bench_frees_pending = lambda: False
    stub._bench_stop_at_timeout_boundary = lambda phase: False
    stub.max_model_len = 8192

    output = stub._bench_step_decode()

    assert output.scheduled_new_reqs == []
    assert output.scheduled_cached_reqs.num_computed_tokens == [4, 3]
    assert stub._bench_admission_kv_tokens == 7
    assert stub._bench_expected_fpms == 4  # Discard admission, measure three steps.
    assert stub._kvwarm_seed_regime(stub._bench_current_point) == "real_kv"
    assert stub._kvwarm_meta["points_real_kv"] == 1


def test_kvwarm_native_decode_records_stage_prompt_evidence():
    stub, requests = _kvwarm_native_resume_stub()
    point = BenchmarkPoint(point_type="decode", benchmark_id=7, batch_size=2, total_kv_read_tokens=9)
    stage_prompts = []
    for request, context in zip(requests, (4, 3), strict=True):
        request.num_computed_tokens = context
        request.all_token_ids = list(range(context + 1))
        stage_prompts.append(list(range(10, 10 + context)))
        stub._kvwarm_chain_prompts[request.request_id] = stage_prompts[-1]
    stub._kvwarm_stage_point = point
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_building = False
    stub._kvwarm_plan = {stub._kvwarm_plan_key(point): 4}
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_drain_pending = False
    stub._bench_frees_pending = lambda: False
    stub._bench_stop_at_timeout_boundary = lambda phase: False
    stub.max_model_len = 8192

    assert stub._bench_step_decode() is not None

    # The stage prompts are the injected input. The admission token is a
    # sampled continuation, which prompt evidence does not cover.
    expected = VllmBenchScheduler.__new__(VllmBenchScheduler)
    expected._bench_record_prompt_evidence(stage_prompts)
    assert stub._bench_prompt_evidence == expected._bench_prompt_evidence
    assert stub._bench_prompt_evidence["status"] == "recorded"
    assert [row["num_tokens"] for row in stub._bench_prompt_evidence["requests"]] == [
        4,
        3,
    ]


def _kvwarm_uncovered_dispatch_stub(warm_eligible, skip_reason=None):
    """Native-layout decode dispatch of a point no warm-up stage covers."""
    stub, _ = _kvwarm_native_resume_stub()
    point = BenchmarkPoint(point_type="decode", benchmark_id=7, batch_size=2, total_kv_read_tokens=9)
    # The gate's verdict as ``_kvwarm_warm_eligible`` leaves it before dispatch.
    stub._kvwarm_meta_init().update(warm_eligible=warm_eligible, skip_reason=skip_reason)
    stub._kvwarm_eligible_cache = warm_eligible
    stub._kvwarm_covers = lambda point, lengths: False
    stub._bench_inject_fake_decode = MagicMock(
        return_value=SimpleNamespace(total_num_scheduled_tokens=point.batch_size)
    )
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_drain_pending = False
    stub._bench_frees_pending = lambda: False
    stub._bench_stop_at_timeout_boundary = lambda phase: False
    stub.max_model_len = 8192
    return stub


def test_kvwarm_gate_skipped_decode_point_records_skip_regime(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_uncovered_dispatch_stub(False, "dense_model_content_insensitive")

    assert stub._bench_step_decode() is not None

    point = stub._bench_current_point
    stub._bench_inject_fake_decode.assert_called_once_with([4, 3])
    assert "kvwarm_fake_fallback" not in point.sample_reasons
    assert "kvwarm_real_kv" not in point.sample_reasons
    assert stub._kvwarm_seed_regime(point) == "skip:dense_model_content_insensitive"
    assert stub._kvwarm_meta["points_gate_skipped"] == 1
    assert stub._kvwarm_meta["points_fake_fallback"] == 0


def test_kvwarm_eligible_capacity_fallback_still_records_fake_fallback(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_uncovered_dispatch_stub(True)
    # Capacity fallback: the planner zeroed the depth of a point the gate accepted.
    stub._kvwarm_plan = {stub._kvwarm_plan_key(stub._bench_grid[0]): 0}

    assert stub._bench_step_decode() is not None

    point = stub._bench_current_point
    stub._bench_inject_fake_decode.assert_called_once_with([4, 3])
    assert "kvwarm_fake_fallback" in point.sample_reasons
    assert stub._kvwarm_seed_regime(point) == "fake_fallback"
    assert stub._kvwarm_meta["points_fake_fallback"] == 1
    assert stub._kvwarm_meta["points_gate_skipped"] == 0


def test_kvwarm_group_skip_labels_decode_points_like_the_ineligible_rank(
    monkeypatch,
):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    # Attention-DP: rank 0's own gate failed and rank 1's passed; the
    # negotiated envelope carries the group verdict to both.
    ranks = [
        _kvwarm_uncovered_dispatch_stub(False, "dataset_empty"),
        _kvwarm_uncovered_dispatch_stub(True),
    ]
    points = []
    for stub in ranks:
        stub._bench_dp_size = 2
        stub._bench_negotiated_capacity = SimpleNamespace(kvwarm_eligible=False)
        stub._kvwarm_prepare("decode")

        assert stub._bench_step_decode() is not None

        points.append(stub._bench_current_point)
        assert stub._kvwarm_meta["points_gate_skipped"] == 1
        assert stub._kvwarm_meta["points_fake_fallback"] == 0
    # Ranks compare whole points: the READY/RESULT digests and the rank merge.
    assert points[0] == points[1]
    assert ranks[0]._kvwarm_seed_regime(points[0]) == "skip:dataset_empty"
    assert ranks[1]._kvwarm_seed_regime(points[1]) == "skip:peer_ineligible"


@pytest.mark.parametrize("context,repeats", [(124, 3), (125, 2), (126, 1)])
def test_kvwarm_native_dp_dispatch_caps_repeats_by_negotiated_model_length(context, repeats, monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    capacities = [_benchmark_capacity(max_model_len=limit) for limit in (128, 256)]
    negotiated = scheduler_module._BenchmarkCapacityEnvelope.common(capacities)
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        batch_size=2,
        total_kv_read_tokens=2 * context,
    )
    dispatches = []
    for capacity in capacities:
        stub, _ = _kvwarm_native_resume_stub()
        stub.max_model_len = capacity.max_model_len
        stub._bench_negotiated_capacity = negotiated
        stub.requests = {}
        for req_id in stub._kvwarm_chain_ids:
            tokens = [1] * (context - 1)
            request = Request(
                request_id=req_id,
                prompt_token_ids=tokens,
                sampling_params=SamplingParams(max_tokens=8, ignore_eos=True),
                pooling_params=None,
            )
            request.num_computed_tokens = len(tokens)
            request.append_output_token_ids(17)
            stub.requests[req_id] = request
            stub._kvwarm_chain_prompts[req_id] = tokens
        stub._kvwarm_stage_point = point
        stub._kvwarm_stage_batch = point.batch_size
        stub._kvwarm_building = False
        stub._kvwarm_plan = {stub._kvwarm_plan_key(point): context - 1}
        stub._bench_grid = deque([point])
        stub._bench_current_point = None
        stub._bench_drain_pending = False
        stub._bench_point_deadline = 0.0
        stub._bench_frees_pending = lambda: False
        stub._bench_stop_at_timeout_boundary = lambda phase: False
        stub._bench_save_current_point = MagicMock()
        stub._bench_finish_requests = MagicMock()
        stub._bench_transition_to_timeout_done = lambda: False
        stub._schedule_times = deque()

        forwards = []
        # Drive admission, steady forwards, and entry into result collection
        # with real vLLM Request and SchedulerOutput types, without GPU execution.
        for _ in range(5):
            output = stub._bench_step_decode()
            if output is None:
                stub._bench_save_current_point.assert_called_once_with()
                assert stub._bench_drain_pending
                break
            stub._bench_save_current_point.assert_not_called()
            assert output.total_num_scheduled_tokens == point.batch_size
            forwards.append(output.scheduled_cached_reqs.num_computed_tokens)
            for request in stub.running:
                request.num_computed_tokens += 1
                request.append_output_token_ids(17)
            stub._bench_current_fpms.append({})
        else:
            pytest.fail("decode point did not reach result collection")
        dispatches.append(forwards)

    expected = [[context - 1 + step] * point.batch_size for step in range(1 + repeats)]
    assert dispatches == [expected, expected]


def test_kvwarm_native_capacity_fallback_saves_available_steady_samples(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_THRESHOLD", "0")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    point = BenchmarkPoint(point_type="decode", benchmark_id=1, batch_size=1, total_kv_read_tokens=14)
    stub = _benchmark_save_stub(point, [])
    config = KVCacheConfig(
        num_blocks=3,  # The null block leaves two usable blocks.
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_full_attention_group(["0"]),
            _make_sliding_window_group(["1"], sliding_window=512),
        ],
    )
    stub.kv_cache_manager = kv_cache_manager.KVCacheManager(
        config,
        max_model_len=128,
        scheduler_block_size=16,
        hash_block_size=16,
        max_in_flight_tokens=16,
        enable_caching=False,
    )
    stub.max_model_len = 128
    stub.num_lookahead_tokens = 0
    stub.cache_config = SimpleNamespace(enable_prefix_caching=False, block_size=16)
    stub.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(num_experts=8)),
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
    )
    stub._kvwarm_probe_content = lambda: None
    stub._bench_random_kda = False
    stub._bench_grid = deque([point])
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_drain_pending = False
    stub.deferred_frees = deque()
    stub._bench_stop_at_timeout_boundary = lambda phase: False
    stub._bench_seq = 0
    stub._bench_block_hasher = None
    stub._bench_synthetic_token_ids = lambda salt, length: [1] * length
    stub.requests = {}
    stub.running = []
    stub.finished_req_ids = set()
    stub.connector = None
    stub.ec_connector = None
    # Read on vLLM 0.33 (CPU, XPU, enterprise images); remove once they ship 0.34.
    stub.use_v2_model_runner = True
    stub.needs_kv_cache_zeroing = False
    stub.sched_step_seq = 0
    stub._bench_point_deadline = 0.0
    stub._schedule_times = deque()
    stub._bench_transition_to_timeout_done = lambda: False

    def finish_requests(req_ids):
        for req_id in req_ids:
            stub.kv_cache_manager.free(stub.requests.pop(req_id))
        stub.running = []

    stub._bench_finish_requests = finish_requests
    stub._kvwarm_prepare("decode")
    assert stub._kvwarm_native
    assert not stub._kvwarm_plan_covers(point)

    # Real CPU allocator and request bookkeeping; only worker outputs are
    # supplied here. The final repeat crosses the 16-token block boundary.
    for context in (13, 14, 15):
        output = stub._bench_step_decode()
        assert output is not None
        contexts = (
            [request.num_computed_tokens for request in output.scheduled_new_reqs]
            if output.scheduled_new_reqs
            else output.scheduled_cached_reqs.num_computed_tokens
        )
        assert contexts == [context]
        for request in stub.running:
            request.num_computed_tokens += 1
            request.append_output_token_ids(7)
        stub._bench_current_fpms.append(
            {
                "counter_id": point.benchmark_id,
                "dp_rank": 0,
                "wall_time": 1.0,
                "scheduled_requests": {
                    "num_decode_requests": 1,
                    "sum_decode_kv_tokens": context,
                },
            }
        )

    assert stub._bench_expected_fpms == 4
    assert stub.kv_cache_manager.block_pool.get_num_free_blocks() == 0
    assert stub._bench_step_decode() is None
    assert stub._bench_results == []
    stub._bench_point_deadline = time.monotonic() - 1
    assert stub._bench_step_decode() is None
    assert len(stub._bench_results) == 1
    result = stub._bench_results[0]
    assert result.fpms[0]["kvwarm_giant_median_of"] == 2
    assert stub._kvwarm_seed_regime(result.point) == "fake_fallback"
    assert stub._bench_skipped_points == []
    assert stub._bench_active_req_ids == set()
    assert stub.requests == {}
    assert stub.kv_cache_manager.block_pool.get_num_free_blocks() == 2


def _kvwarm_sharegpt_file(tmp_path, bodies):
    """Write a ShareGPT-shaped dump whose conversations all land in the
    collection half of the hash split (``_kvwarm_load_texts`` keeps only
    bodies whose sha256 first byte is even)."""
    items = []
    for body in bodies:
        assert hashlib.sha256(body.encode()).digest()[0] % 2 == 0, body
        items.append({"conversations": [{"from": "human", "value": body}]})
    path = tmp_path / "sharegpt.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return str(path)


def _kvwarm_collection_bodies(count, length=80):
    bodies = []
    seed = 0
    while len(bodies) < count:
        body = (f"conversation {seed} " * length)[:length]
        seed += 1
        if hashlib.sha256(body.encode()).digest()[0] % 2 == 0:
            bodies.append(body)
    return bodies


def test_kvwarm_gate_rejects_state_layers_outside_native_layouts(monkeypatch):
    # A chunked-local group keeps this hybrid off the native path, and shared
    # chains cannot supply its recurrent state without random or live-state mode.
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_gate_stub(state_groups=("ChunkedLocalAttentionSpec", "MambaSpec"))
    assert VllmBenchScheduler._kvwarm_warm_eligible(stub) is False
    assert not stub._kvwarm_native
    assert stub._kvwarm_meta["skip_reason"] == "hybrid_state_layers_unsupported"


@pytest.mark.parametrize("ep", [True, False])
def test_kvwarm_gate_admits_pure_attention_moe(monkeypatch, ep):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_gate_stub(state_groups=("FullAttentionSpec",), ep=ep)
    assert VllmBenchScheduler._kvwarm_warm_eligible(stub) is True
    assert stub._kvwarm_native is False
    assert stub._kvwarm_meta["skip_reason"] is None


@pytest.mark.parametrize(
    "experts,prefix,reason",
    [
        (0, True, "dense_model_content_insensitive"),
        (8, False, "prefix_caching_disabled"),
    ],
)
def test_kvwarm_pure_tp_keeps_content_and_prefix_requirements(monkeypatch, experts, prefix, reason):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_gate_stub(state_groups=("FullAttentionSpec",), experts=experts, ep=False, prefix=prefix)
    assert VllmBenchScheduler._kvwarm_warm_eligible(stub) is False
    assert stub._kvwarm_meta["skip_reason"] == reason


def test_kvwarm_gate_disables_warmup_when_dataset_unavailable(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_gate_stub()

    def _boom():
        raise RuntimeError("no egress")

    stub._kvwarm_load_texts = _boom
    assert VllmBenchScheduler._kvwarm_warm_eligible(stub) is False
    assert stub._kvwarm_meta["skip_reason"] == "dataset_unavailable: no egress"


def test_kvwarm_gate_proves_every_host_local_input_up_front(monkeypatch):
    """Dataset content, tokenizer construction and pool depth are decided at
    eligibility time, where the verdict still travels in the capacity
    envelope, instead of surfacing as an exception from the first stage
    build on one rank."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    empty = _kvwarm_gate_stub()
    empty._kvwarm_load_texts = lambda: []
    assert VllmBenchScheduler._kvwarm_warm_eligible(empty) is False
    assert empty._kvwarm_meta["skip_reason"] == "dataset_empty"

    no_tokenizer = _kvwarm_gate_stub()

    def _missing():
        raise OSError("tokenizer files missing")

    no_tokenizer._kvwarm_tokenizer = _missing
    assert VllmBenchScheduler._kvwarm_warm_eligible(no_tokenizer) is False
    assert no_tokenizer._kvwarm_meta["skip_reason"] == ("tokenizer_unavailable: tokenizer files missing")

    # A chain draws every conversation at most once, so the pool must hold
    # one chain at the depth cap: 240 tokens cannot reach 1024 - 4.
    shallow = _kvwarm_gate_stub()
    shallow.max_model_len = 1024
    assert VllmBenchScheduler._kvwarm_warm_eligible(shallow) is False
    assert shallow._kvwarm_meta["skip_reason"] == ("content_too_shallow: 240 tokens < 1020")


def test_kvwarm_gate_probe_parses_once_and_stops_at_the_depth_cap(monkeypatch, tmp_path):
    """The gate parses the dataset through the real loader (cached for the
    stage builds, never parsed twice) and tokenizes only until the pool is
    shown to hold one chain at the cap."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    bodies = _kvwarm_collection_bodies(6)
    path = _kvwarm_sharegpt_file(tmp_path, bodies)
    stub = _kvwarm_gate_stub()
    stub.max_model_len = 4 + 2 * len(bodies[0]) + 1  # cap needs three bodies
    stub._kvwarm_resolve_dataset = lambda: path
    del stub._kvwarm_load_texts
    encoded = []

    def _encode(text, add_special_tokens=False):
        encoded.append(text)
        return [1] * len(text)

    stub._kvwarm_tokenizer = lambda: SimpleNamespace(encode=_encode)
    assert VllmBenchScheduler._kvwarm_warm_eligible(stub) is True
    assert encoded == bodies[:3]
    meta = stub._kvwarm_meta
    assert meta["skip_reason"] is None
    assert meta["dataset"]["conversations"] == len(bodies)
    assert meta["dataset"]["path"] == path
    # Cached: the stage builds reuse the parsed pool without touching the
    # file again.
    (tmp_path / "sharegpt.json").unlink()
    assert VllmBenchScheduler._kvwarm_load_texts(stub) == bodies
    assert stub._kvwarm_texts == bodies


def test_kvwarm_gate_reads_an_empty_dump_as_dataset_empty(monkeypatch, tmp_path):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    path = tmp_path / "empty.json"
    path.write_text("[]", encoding="utf-8")
    stub = _kvwarm_gate_stub()
    stub._kvwarm_resolve_dataset = lambda: str(path)
    del stub._kvwarm_load_texts
    assert VllmBenchScheduler._kvwarm_warm_eligible(stub) is False
    assert stub._kvwarm_meta["skip_reason"] == "dataset_empty"


@pytest.mark.parametrize("random_kda", [False, True])
def test_kvwarm_seed_regime_vocabulary(monkeypatch, random_kda):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_random_kda = random_kda
    stub._kvwarm_meta = {"warm_eligible": True, "skip_reason": None}
    decode = BenchmarkPoint(point_type="decode", total_kv_read_tokens=64, batch_size=2)
    prefill = BenchmarkPoint(point_type="prefill", total_prefill_tokens=64, batch_size=1)
    regime = VllmBenchScheduler._kvwarm_seed_regime
    assert regime(stub, prefill) == "not_applicable"
    assert regime(stub, decode) == "unstamped"
    assert regime(stub, replace(decode, sample_reasons=["kvwarm_real_kv"])) == (
        "real_attention_kv_random_kda" if random_kda else "real_kv"
    )
    assert regime(stub, replace(decode, sample_reasons=["kvwarm_fake_fallback"])) == (
        "fake_attention_kv_random_kda" if random_kda else "fake_fallback"
    )
    stub._kvwarm_meta = {
        "warm_eligible": False,
        "skip_reason": "prefix_caching_disabled",
    }
    assert regime(stub, decode) == "skip:prefix_caching_disabled"
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "off")
    assert regime(stub, decode) == "legacy"


def test_kvwarm_release_heavy_state_drops_benchmark_only_memory():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._kvwarm_chain_ids = []
    stub._kvwarm_texts = ["x"] * 10
    stub._kvwarm_tok = object()
    stub._kvwarm_token_cache = {1: ([1, 2], 0, [0])}
    stub._kvwarm_chain_prompts = {"c": [1]}
    stub._bench_prefill_pool = [1] * 100
    VllmBenchScheduler._kvwarm_release_heavy_state(stub)
    assert stub._kvwarm_texts is None
    assert stub._kvwarm_tok is None
    assert stub._kvwarm_token_cache is None
    assert stub._bench_prefill_pool is None


def test_kvwarm_partial_chain_loss_fails_the_stage():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._kvwarm_chain_ids = ["chain-a", "chain-b"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 8, "chain-b": [1] * 8}
    stub.requests = {"chain-b": SimpleNamespace(request_id="chain-b", num_computed_tokens=2)}
    stub.running = []
    stub._kvwarm_plan = {4: 64}
    stub._kvwarm_stage_batch = 4
    stub._kvwarm_building = True
    stub._bench_synchronizer = None
    meta = {"stages": []}
    stub._kvwarm_meta_init = lambda: meta
    stub._kvwarm_shed_chains = MagicMock()

    assert VllmBenchScheduler._kvwarm_monitor_build(stub) is True
    assert stub._kvwarm_plan[4] == 0
    stub._kvwarm_shed_chains.assert_called_once_with()
    assert meta["stages"] == [{"batch": 4, "failed": True, "vanished": 1}]


def test_capacity_envelope_folds_kvwarm_eligibility():
    Envelope = scheduler_module._BenchmarkCapacityEnvelope  # noqa: N806
    base = dict(
        max_model_len=1024,
        max_num_scheduled_tokens=512,
        max_num_running_reqs=64,
        usable_blocks_without_watermark=100,
        usable_blocks_with_watermark=90,
        grid_invariants_digest="0" * 64,
    )
    eligible = Envelope(**base, kvwarm_eligible=True)
    ineligible = Envelope(**base, kvwarm_eligible=False)
    assert Envelope.common([eligible, eligible]).kvwarm_eligible is True
    assert Envelope.common([eligible, ineligible]).kvwarm_eligible is False
    # Older peers that do not report the field are treated as eligible.
    assert Envelope.from_dict(base).kvwarm_eligible is True
    with pytest.raises(RuntimeError, match="kvwarm_eligible"):
        Envelope.from_dict({**base, "kvwarm_eligible": "yes"})


def test_kvwarm_prepare_follows_peer_ineligibility(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    meta = {"warm_eligible": True, "skip_reason": None}
    stub._kvwarm_meta_init = lambda: meta
    stub._kvwarm_warm_eligible = lambda: True
    stub._bench_negotiated_capacity = SimpleNamespace(kvwarm_eligible=False)
    stub._bench_grid = deque()
    VllmBenchScheduler._kvwarm_prepare(stub, "decode")
    assert meta["skip_reason"] == "peer_ineligible"
    assert stub._kvwarm_eligible_cache is False


def _kvwarm_planner_stub(usable_blocks, groups=1, block_size=16):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    meta = {"warm_eligible": True, "skip_reason": None}
    stub._kvwarm_meta_init = lambda: meta
    stub._kvwarm_warm_eligible = lambda: True
    stub._bench_synchronizer = None
    stub._bench_negotiated_capacity = None
    stub.max_model_len = 8192
    stub.num_lookahead_tokens = 0
    stub.cache_config = SimpleNamespace(block_size=block_size)
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=[SimpleNamespace(block_size=block_size) for _ in range(groups)]
        )
    )
    stub._bench_blocks_per_req = lambda depth, **_: groups * -(-depth // block_size)
    stub._bench_usable_blocks = lambda batch, reserve_watermark=False: usable_blocks
    return stub


def test_kvwarm_shadow_tail_blocks_worst_case():
    stub = _kvwarm_planner_stub(usable_blocks=0)
    # ctx one slot short of a boundary: 1 block for the admission write plus
    # ceil(headroom / block_size) for the steady steps.
    assert VllmBenchScheduler._kvwarm_shadow_tail_blocks(stub, 3) == 2
    assert VllmBenchScheduler._kvwarm_shadow_tail_blocks(stub, 1) == 2  # floor 2
    assert VllmBenchScheduler._kvwarm_shadow_tail_blocks(stub, 20) == 3
    two = _kvwarm_planner_stub(usable_blocks=0, groups=2)
    assert VllmBenchScheduler._kvwarm_shadow_tail_blocks(two, 3) == 4


def test_kvwarm_prepare_reserves_shadow_tail_blocks(monkeypatch):
    """A rung whose chains exactly fill the pool must leave room for the
    shadows' private tail blocks, or injection dies with
    "Cannot get N free blocks from the pool" (seen at batch=1024 on B200)."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    batch, ctx = 4, 1000
    want = ctx + 1 + 3  # max(ctx) + 1 + repeats of steady-write headroom
    chain_blocks = -(-want // 16) * batch  # 63 blocks per chain, 252 total
    stub = _kvwarm_planner_stub(usable_blocks=chain_blocks)
    stub._bench_grid = deque(
        [
            BenchmarkPoint(
                point_type="decode",
                total_kv_read_tokens=batch * ctx,
                batch_size=batch,
            )
        ]
    )
    VllmBenchScheduler._kvwarm_prepare(stub, "decode")
    depth = stub._kvwarm_plan[batch]
    tail = VllmBenchScheduler._kvwarm_shadow_tail_blocks(stub, 3)
    assert tail == 2
    assert depth > 8
    assert depth < want, "chains alone filling the pool must be trimmed"
    assert (stub._bench_blocks_per_req(depth) + tail) * batch <= chain_blocks
    # The trimmed stage can no longer serve the point: it falls back to fake
    # injection instead of crashing the run.
    point = stub._bench_grid[-1]
    assert not VllmBenchScheduler._kvwarm_plan_covers(stub, point)


@pytest.mark.parametrize("ctx", [2, 1000])
def test_kvwarm_does_not_build_a_stage_over_budget_at_the_depth_floor(ctx, monkeypatch):
    # Four one-block chains fit, but the private tail block each shadow takes
    # at these contexts (exact per-rung reserve, one block per group here)
    # raises the warmup bound to eight. Reaching depth 8 (or starting below
    # it) must not mark the short point as covered by real KV.
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_planner_stub(usable_blocks=7)
    short = BenchmarkPoint(point_type="decode", batch_size=4, total_kv_read_tokens=8)
    deepest = replace(short, total_kv_read_tokens=4 * ctx)
    stub._bench_grid = deque([deepest, short] if ctx > 2 else [short])
    original_points = list(stub._bench_grid)

    stub._kvwarm_prepare("decode")

    assert stub._kvwarm_plan[4] == 0
    assert not stub._kvwarm_plan_covers(short)
    assert list(stub._bench_grid) == original_points
    assert stub._kvwarm_meta_init()["capacity_fallbacks"] == [
        {
            "batch": 4,
            "depth": min(ctx + 4, 8),
            "required_blocks": 8,
            "usable_blocks": 7,
        }
    ]
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_synchronizer = None
    stub._bench_soft_timeout_elapsed = lambda: False
    stub._bench_frees_pending = lambda: False
    stub._kvwarm_start_stage = MagicMock()
    assert stub._kvwarm_step_busy() is False
    stub._kvwarm_start_stage.assert_not_called()

    fitted = _kvwarm_planner_stub(usable_blocks=12)
    fitted._bench_grid = deque([short])
    fitted._kvwarm_prepare("decode")
    assert fitted._kvwarm_plan_covers(short)
    assert "capacity_fallbacks" not in fitted._kvwarm_meta_init()


def test_kvwarm_plan_trims_depth_by_the_negotiated_pool(monkeypatch):
    """Every rank must derive the same plan, so the pool that trims a rung's
    depth is the group's negotiated figure, not this rank's own."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    batch, ctx = 4, 1000
    want = ctx + 1 + 3
    chain_blocks = -(-want // 16) * batch
    stub = _kvwarm_planner_stub(usable_blocks=10**6)  # this rank: plenty
    stub._bench_negotiated_capacity = _benchmark_capacity(
        max_model_len=8192,
        usable_blocks_without_watermark=chain_blocks,
        usable_blocks_with_watermark=chain_blocks,
    )
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=batch * ctx, batch_size=batch)
    stub._bench_grid = deque([point])
    VllmBenchScheduler._kvwarm_prepare(stub, "decode")
    depth = stub._kvwarm_plan[batch]
    tail = VllmBenchScheduler._kvwarm_shadow_tail_blocks(stub, 3)
    assert depth < want
    assert (stub._bench_blocks_per_req(depth) + tail) * batch <= chain_blocks
    # Without a negotiated envelope the local pool applies and the rung fits.
    local = _kvwarm_planner_stub(usable_blocks=10**6)
    local._bench_grid = deque([point])
    VllmBenchScheduler._kvwarm_prepare(local, "decode")
    assert local._kvwarm_plan[batch] == want


def test_kvwarm_plan_depth_cap_follows_the_negotiated_model_length(monkeypatch):
    """The plan caps chain depth by the group's model length, not this
    rank's, so every rank plans the same rungs; the gate's content probe
    uses the same cap (``_kvwarm_depth_cap``)."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_planner_stub(usable_blocks=10**6)
    stub.max_model_len = 8192
    stub._bench_negotiated_capacity = _benchmark_capacity(max_model_len=128)
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=1_000, batch_size=1)
    stub._bench_grid = deque([point])
    assert VllmBenchScheduler._kvwarm_depth_cap(stub) == 124
    VllmBenchScheduler._kvwarm_prepare(stub, "decode")
    assert stub._kvwarm_plan[1] == 124
    stub._bench_negotiated_capacity = None
    assert VllmBenchScheduler._kvwarm_depth_cap(stub) == 8188


@pytest.mark.parametrize("ctx", [12, 13, 14, 15])
def test_kvwarm_plan_depth_covers_the_shadow_span_at_block_boundaries(ctx):
    """The plan margin, ``_kvwarm_point_need`` and the block check in
    ``_kvwarm_register_shadow`` must reserve the same ``injected + 1 +
    repeats`` span for every real-KV point (all of them run the repeated
    steady steps). A plan that budgeted a single steady step for non-giant
    points let ``_kvwarm_covers`` accept the rung's deepest point while its
    shadow needed one block more than the chain held whenever the chain
    depth landed on a block boundary -- a fatal 'too shallow' mid-run."""
    block_size = 16
    stub = _kvwarm_planner_stub(usable_blocks=10**6, block_size=block_size)
    # Default (non-giant) settings from the autouse fixture: repeats 3.
    repeats = VllmBenchScheduler._kvwarm_giant_repeats(stub)
    assert repeats == 3
    # batch=1: the point's context is ctx + 1 and it is admitted at ctx.
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=ctx + 1, batch_size=1)
    stub._bench_grid = deque([point])
    VllmBenchScheduler._kvwarm_prepare(stub, "decode")
    depth = stub._kvwarm_plan[1]
    assert depth >= ctx + 1 + repeats
    assert VllmBenchScheduler._kvwarm_plan_covers(stub, point)
    # Live-chain coverage agrees with the plan for a chain of exactly that depth.
    stub._kvwarm_building = False
    stub._kvwarm_stage_batch = 1
    stub._kvwarm_chain_ids = ["chain"]
    stub._kvwarm_chain_prompts = {"chain": [1] * depth}
    assert VllmBenchScheduler._kvwarm_covers(stub, point, [ctx])
    # ...and so does the shadow's block check, with the headroom the point
    # will actually run (repeats steady steps) and a chain holding only the
    # blocks its prompt needs.
    chain = [_FakeBlock(i) for i in range(-(-depth // block_size))]
    mgr = _FakeManager(chain, cow=False)
    stub.kv_cache_manager = SimpleNamespace(
        block_pool=_FakePool(),
        coordinator=SimpleNamespace(single_type_managers=[mgr]),
    )
    table, _ = VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", ctx, repeats)
    assert len(table[0]) == -(-(ctx + 1 + repeats) // block_size)


def test_kvwarm_shadow_block_check_rejects_a_single_steady_step_margin():
    """The former non-giant plan built a 16-token chain (one block) for a rung
    whose deepest point is admitted at 13 tokens; a shadow that runs the
    default three steady steps writes positions 13..16, and position 16 needs
    a second block the chain never held."""
    stub, mgr, pool, chain = _shadow_stub(cow=False)
    mgr.req_to_blocks["chain"] = chain[:1]
    with pytest.raises(RuntimeError, match="too shallow"):
        VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 13, 3)


def _fenced_frees(*, pending: bool) -> deque:
    """``Scheduler.deferred_frees`` shape: ``(fence_seq, blocks)`` entries
    that ``update_from_output`` drains once the fenced step is processed."""
    return deque([(3, [])]) if pending else deque()


def _kvwarm_busy_stub(point: BenchmarkPoint, *, chains=("chain-a",)):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._kvwarm_plan = {4: 64, 2: 64}
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_grid = deque([point])
    stub._bench_deadline_monotonic = None
    stub._bench_stop_requested = False
    stub._kvwarm_chain_ids = list(chains)
    stub._kvwarm_building = False
    stub._bench_synchronizer = None
    stub._kvwarm_start_stage = MagicMock()
    stub.deferred_frees = _fenced_frees(pending=False)

    def shed():
        # Like ``_kvwarm_shed_chains``: only a fleet that still holds chains
        # can leave blocks behind the fence; an empty shed is a no-op.
        if stub._kvwarm_chain_ids:
            stub.deferred_frees = _fenced_frees(pending=True)
        stub._kvwarm_chain_ids = []
        stub._kvwarm_stage_batch = None

    stub._kvwarm_shed_chains = MagicMock(side_effect=shed)
    return stub


def test_kvwarm_step_busy_stops_building_after_soft_timeout():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=256, batch_size=4)
    stub = _kvwarm_busy_stub(point)
    stub._bench_deadline_monotonic = 0.0  # already elapsed
    stub._kvwarm_shed_chains = MagicMock()  # parked chains: freed at once
    assert VllmBenchScheduler._kvwarm_step_busy(stub) is False
    stub._kvwarm_shed_chains.assert_called_once_with()
    stub._kvwarm_start_stage.assert_not_called()


def test_kvwarm_step_busy_yields_one_idle_step_while_shed_blocks_are_fenced():
    """A shed whose blocks are still behind the deferred-free fence hands the
    step to the real scheduler (True) so the in-flight output can drain them;
    the fake-fallback point proceeds (False) once the fence is clear."""
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=4096, batch_size=4)
    stub = _kvwarm_busy_stub(point)
    stub._kvwarm_plan_covers = lambda pt: False  # fake-fallback point

    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    stub._kvwarm_shed_chains.assert_called_once_with()
    stub._kvwarm_start_stage.assert_not_called()

    stub.deferred_frees.clear()  # update_from_output drained the fence
    assert VllmBenchScheduler._kvwarm_step_busy(stub) is False
    stub._kvwarm_shed_chains.assert_called_once_with()


def test_kvwarm_stage_switch_waits_for_fenced_frees_before_building():
    """Switching rungs sheds the old fleet; the next fleet is launched only
    once the old fleet's blocks have actually returned to the pool."""
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=64, batch_size=2)
    stub = _kvwarm_busy_stub(point)
    stub._kvwarm_plan_covers = lambda pt: True
    stub._kvwarm_stage_batch = 4

    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    stub._kvwarm_start_stage.assert_not_called()

    stub.deferred_frees.clear()
    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    stub._kvwarm_start_stage.assert_called_once_with(2, 64)
    assert stub._kvwarm_shed_chains.call_count == 2


class _FakeBlock:
    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_cnt = 1
        self.is_null = False


class _FakePool:
    """``BlockPool`` reference semantics: ``touch`` is +1, ``get_new_blocks``
    hands out blocks at ref 1, ``free_blocks`` is -1 and a block joins the
    free queue only when it reaches 0 (a free past 0 is a double free)."""

    def __init__(self, next_id=1000):
        self.next_id = next_id
        self.touched = []
        self.freed = []
        self.free_queue = []

    def touch(self, blocks):
        self.touched.extend(blocks)
        for b in blocks:
            b.ref_cnt += 1

    def get_new_blocks(self, n):
        out = []
        for _ in range(n):
            out.append(_FakeBlock(self.next_id))
            self.next_id += 1
        return out

    def free_blocks(self, ordered_blocks):
        for b in ordered_blocks:
            assert b.ref_cnt > 0, f"double free of block {b.block_id}"
            b.ref_cnt -= 1
            self.freed.append(b)
            if b.ref_cnt == 0:
                self.free_queue.append(b)


class _FakeManager:
    """``SingleTypeKVCacheManager`` surface used by shadow registration.
    ``_apply_cow`` mirrors vLLM's: the table slot is redirected to the CoW
    block, which takes the retention ref, and the (source, cow) pair waits
    for ``take_pending_cow_copies``."""

    block_size = 16

    def __init__(self, chain_blocks, cow=True):
        self.req_to_blocks = {"chain": chain_blocks}
        self.num_cached_block = {}
        self.cows = []
        self._pending_cow_copies = []
        if cow:
            self._apply_cow = self._cow

    def _cow(self, req_id, idx, src, dst):
        assert self.req_to_blocks[req_id][idx] is src
        self.req_to_blocks[req_id][idx] = dst
        self._pending_cow_copies.append((src, dst))
        dst.ref_cnt += 1
        self.cows.append((src.block_id, dst.block_id))

    def take_pending_cow_copies(self):
        pending, self._pending_cow_copies = self._pending_cow_copies, []
        return pending

    def pop_blocks_for_free(self, req_id):
        self.num_cached_block.pop(req_id, None)
        return self.req_to_blocks.pop(req_id, [])


def _take_kv_cache_block_copies(manager):
    """``KVCacheManager.take_kv_cache_block_copies``: drain every manager's
    pending (source, cow) pairs into copy descriptors plus the retained
    endpoints (both blocks of every pair)."""
    pending = []
    for mgr in manager.coordinator.single_type_managers:
        pending.extend(mgr.take_pending_cow_copies())
    copies = [(src.block_id, dst.block_id) for src, dst in pending]
    return copies, [block for pair in pending for block in pair]


def _shadow_stub(cow=True):
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    chain = [_FakeBlock(i) for i in range(10)]  # 160 tokens
    mgr = _FakeManager(chain, cow=cow)
    pool = _FakePool()
    manager = SimpleNamespace(block_pool=pool, coordinator=SimpleNamespace(single_type_managers=[mgr]))
    if cow:
        # A vLLM whose managers fork with ``_apply_cow`` also drains the forks
        # at the manager level; older ones offer neither.
        manager.take_kv_cache_block_copies = lambda: _take_kv_cache_block_copies(manager)
    stub.kv_cache_manager = manager
    stub.cache_config = SimpleNamespace(block_size=16)
    return stub, mgr, pool, chain


def test_kvwarm_shadow_registration_shares_prefix_and_forks_tail_with_cow():
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    # ctx=40 -> 2 shared full blocks, writes at 40..43 land in block 2 only
    table, zero_ids = VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 40, 3)
    # Shared prefix takes the shadow's ref; the CoW source takes the hit-ref
    # that the retained release after the copy will consume (production
    # semantics: the source is a prefix-cache hit of the request).
    assert [b.block_id for b in pool.touched] == [0, 1, 2]
    assert all(chain[i].ref_cnt == 2 for i in range(3))
    assert mgr.cows == [(2, 1000)]
    assert table == ([0, 1, 1000],)
    assert zero_ids == []
    assert mgr.num_cached_block["shadow"] == 2


def test_kvwarm_shadow_registration_zero_fills_tail_without_cow():
    stub, mgr, pool, chain = _shadow_stub(cow=False)
    # ctx=47 with headroom 3 -> writes 47..50 span blocks 2 and 3
    table, zero_ids = VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 47, 3)
    assert table == ([0, 1, 1000, 1001],)
    assert zero_ids == [1000, 1001]
    assert [b.block_id for b in mgr.req_to_blocks["chain"]] == list(range(10))


def test_kvwarm_shadow_registration_takes_tail_before_touching_prefix():
    """A pool that cannot supply the private tail must fail before any chain
    block is over-referenced (a leaked ref breaks reset_prefix_cache)."""
    stub, mgr, pool, chain = _shadow_stub(cow=True)

    def exhausted(n):
        raise ValueError(f"Cannot get {n} free blocks from the pool")

    pool.get_new_blocks = exhausted
    with pytest.raises(ValueError, match="free blocks"):
        VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 40, 3)
    assert pool.touched == []
    assert all(b.ref_cnt == 1 for b in chain)
    assert "shadow" not in mgr.req_to_blocks


def test_kvwarm_shadow_pool_shortfall_matches_tail_arithmetic():
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    pool.get_num_free_blocks = lambda: 3
    # ctx=40 -> writes 40..43 need block 2 only (1 fresh); ctx=47 -> writes
    # 47..50 span blocks 2 and 3 (2 fresh): 3 fresh blocks in total.
    assert VllmBenchScheduler._kvwarm_shadow_pool_shortfall(stub, [40, 47], 3) == 0
    pool.get_num_free_blocks = lambda: 2
    assert VllmBenchScheduler._kvwarm_shadow_pool_shortfall(stub, [40, 47], 3) == 1
    # Without the pool API the check is skipped rather than guessed.
    del pool.get_num_free_blocks
    assert VllmBenchScheduler._kvwarm_shadow_pool_shortfall(stub, [40, 47], 3) == 0


def test_kvwarm_shadow_registration_keeps_positional_table_for_sliding_window():
    """An admission cap bounds resident blocks, not the positional table: a
    sliding-window group keeps absolute positions (null placeholders included),
    so the shadow at ctx=152 forks table index 9, never the last ``cap`` entries."""
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    mgr.max_admission_blocks_per_request = 4
    mgr.kv_cache_spec = SimpleNamespace(participates_in_prefix_caching=True)
    table, zero_ids = VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 152, 3)
    assert table == ([0, 1, 2, 3, 4, 5, 6, 7, 8, 1000],)
    assert mgr.cows == [(9, 1000)]
    assert zero_ids == []
    assert mgr.num_cached_block["shadow"] == 9


def test_kvwarm_shadow_registration_forks_circular_tail_table():
    """GLM5-Next's k-pool tail: one circularly reused block per request
    (admission cap 1, excluded from prefix caching). The chain holds a single
    block whatever its depth; the shadow shares nothing and forks that block."""
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    mgr.req_to_blocks["chain"] = chain[:1]
    mgr.block_size = 4
    mgr.max_admission_blocks_per_request = 1
    mgr.kv_cache_spec = SimpleNamespace(participates_in_prefix_caching=False)
    assert stub._bench_blocks_per_req(152, apply_admission_cap=True) == 1
    table, zero_ids = VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 152, 3)
    assert table == ([1000],)
    assert mgr.cows == [(0, 1000)]
    assert zero_ids == []
    assert mgr.num_cached_block["shadow"] == 0


class _FakeMambaSpec:
    """Spec whose class name carries "Mamba", the key of the recurrent-group checks."""


class MambaManager(_FakeManager):
    def __init__(self, chain_blocks, cow=True):
        super().__init__(chain_blocks, cow=cow)
        self.kv_cache_spec = _FakeMambaSpec()


def test_kvwarm_live_state_shadow_forks_the_recurrent_read_slot_at_a_boundary():
    """At an exact block boundary vLLM reads the previous state at
    ceil(ctx/bs)-1, one position below ctx//bs. The live-state fork must cover
    that read slot too (``recurrent_shadow_range``), or the shadow starts from a
    pruned checkpoint: ctx=32, bs=16 -> positions 1..2 forked from the live block 9."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    chain = [_FakeBlock(i) for i in range(10)]
    mgr = MambaManager(chain, cow=True)
    pool = _FakePool()
    stub.kv_cache_manager = SimpleNamespace(block_pool=pool, coordinator=SimpleNamespace(single_type_managers=[mgr]))
    stub.cache_config = SimpleNamespace(block_size=16)
    stub._bench_hybrid_live_state = True
    stub._bench_random_kda = False
    table, zero_ids = VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 32, 3)
    assert table == ([0, 1000, 1001],)
    assert mgr.cows == [(9, 1000), (9, 1001)]
    assert zero_ids == []
    assert mgr.num_cached_block["shadow"] == 1
    # the per-context reserve and the pool-shortfall mirror agree on the span
    assert VllmBenchScheduler._kvwarm_shadow_tail_blocks_for(stub, 32, 3) == 2
    assert VllmBenchScheduler._kvwarm_shadow_pool_shortfall(stub, [32], 3) == 0


class KpoolTailManager(_FakeManager):
    """Matches the circular-table predicate (admission cap, spec excluded from
    prefix caching); its ``SimpleNamespace`` spec is not a Mamba spec, so the
    live-state predicate does not match."""


def test_kvwarm_live_state_keeps_circular_kpool_geometry():
    """With live-state on, the k-pool tail (one circular block, admission cap 1,
    excluded from prefix caching) must keep its ring geometry: fork the single
    block, never walk ``recurrent_shadow_range`` positions (65 entries at ctx 255)."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    chain = [_FakeBlock(0)]
    mgr = KpoolTailManager(chain, cow=True)
    mgr.block_size = 4
    mgr.max_admission_blocks_per_request = 1
    mgr.kv_cache_spec = SimpleNamespace(participates_in_prefix_caching=False)
    pool = _FakePool()
    stub.kv_cache_manager = SimpleNamespace(block_pool=pool, coordinator=SimpleNamespace(single_type_managers=[mgr]))
    stub.cache_config = SimpleNamespace(block_size=16)
    stub._bench_hybrid_live_state = True
    stub._bench_random_kda = False
    table, zero_ids = VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 255, 3)
    assert table == ([1000],)
    assert mgr.cows == [(0, 1000)]
    assert zero_ids == []
    assert VllmBenchScheduler._kvwarm_shadow_tail_blocks_for(stub, 255, 3) == 1
    assert VllmBenchScheduler._kvwarm_shadow_pool_shortfall(stub, [255], 3) == 0
    assert VllmBenchScheduler._kvwarm_shadow_tail_blocks(stub, 3) == 2


def _newer_vllm_shadow_stub(manager_cls, chain_len, cap=None):
    """Shadow stub on newer vLLM: the manager has no kv_cache_spec, and its group,
    found through kv_cache_group_id, names the manager class."""
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    mgr.req_to_blocks["chain"] = chain[:chain_len]
    mgr.kv_cache_group_id = 0
    if cap is not None:
        mgr.max_admission_blocks_per_request = cap
    stub.kv_cache_manager.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_specs={"l0": object()},
                manager_cls=manager_cls,
                prefix_cacheable=False,
            )
        ]
    )
    return stub, mgr, pool, chain


def test_kvwarm_shadow_registration_forks_the_ring_block_on_newer_vllm():
    """CircularBufferManager claims one ring block per request and has no
    admission cap. Walking positions at ctx 64 with headroom 2 would need 5
    blocks of 16 tokens, so the shadow must fork the ring block instead."""
    stub, mgr, pool, chain = _newer_vllm_shadow_stub(CircularBufferManager, 1)
    table, zero_ids = VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 64, 2)
    assert table == ([1000],)
    assert mgr.cows == [(0, 1000)]
    assert zero_ids == []
    assert stub._kvwarm_circular_table_manager(mgr)
    assert VllmBenchScheduler._kvwarm_shadow_tail_blocks_for(stub, 64, 2) == 1
    assert stub._bench_blocks_per_req(152, apply_admission_cap=True) == 1


def test_kvwarm_recognizes_a_circular_buffer_manager_by_its_class_before_its_spec():
    """vLLM 0.34's ``CircularBufferManager`` carries a spec and no admission cap. Read by the cap, it would
    pass for a positional table, and a 64-token context would ask its one-block chain for several blocks.

    The check is the one of ai-dynamo/dynamo pull request 20187.
    """
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    ring = object.__new__(CircularBufferManager)
    ring.kv_cache_spec = SimpleNamespace(participates_in_prefix_caching=False)
    # The same spec on a manager of another class, without a cap: read as a positional table.
    positional = SimpleNamespace(kv_cache_spec=ring.kv_cache_spec, max_admission_blocks_per_request=None)

    assert stub._kvwarm_circular_table_manager(ring) is True
    assert stub._kvwarm_ring_blocks(ring) == 1
    assert stub._kvwarm_circular_table_manager(positional) is False


def test_kvwarm_bounded_replay_window_keeps_its_positional_table_on_newer_vllm():
    """A bounded-replay sliding window is left out of prefix caching like a
    ring, but its table stays positional: the shadow at ctx 40 shares blocks
    0 and 1 and forks block 2."""
    stub, mgr, pool, chain = _newer_vllm_shadow_stub(SlidingWindowManager, 4, cap=4)
    assert not stub._kvwarm_circular_table_manager(mgr)
    table, zero_ids = VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 40, 3)
    assert table == ([0, 1, 1000],)
    assert mgr.cows == [(2, 1000)]
    assert zero_ids == []
    assert VllmBenchScheduler._kvwarm_shadow_tail_blocks_for(stub, 40, 3) == 1


def test_kvwarm_plan_keeps_kimi_long_context_real_kv_coverage(monkeypatch):
    """Kimi K3 TP8/DCP8 layout (three align-mode recurrent groups, block 1536;
    one attention group, effective block 12288): a 1M-token batch-8 point must
    stay on real-KV warm-up. The resident recurrent estimate is the allocator's
    (align pair + prefill checkpoint), not a token-proportional retention term."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    stub = _kvwarm_planner_stub(usable_blocks=2144)
    del stub._bench_blocks_per_req  # exercise the real footprint arithmetic
    stub.max_model_len = 1048576
    stub.block_size = 12288
    stub.cache_config = SimpleNamespace(block_size=12288)
    managers = [
        SimpleNamespace(
            block_size=1536,
            mamba_cache_mode="align",
            num_speculative_blocks=0,
            kv_cache_spec=SimpleNamespace(num_prefill_checkpoint_blocks=1),
        )
        for _ in range(3)
    ]
    managers.append(SimpleNamespace(block_size=12288))
    stub.kv_cache_manager = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=managers))
    context = 1_000_000
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        batch_size=8,
        total_kv_read_tokens=8 * context,
    )
    stub._bench_grid = deque([point])
    stub._kvwarm_prepare("decode")
    assert stub._bench_blocks_per_req(context + 4, resident_chain=True) == 91
    assert stub._kvwarm_plan[8] == context + 4
    assert stub._kvwarm_plan_covers(point)


def test_kvwarm_reserve_uses_the_admission_context_at_a_block_boundary(monkeypatch):
    """The shadow is admitted at ctx-1 with ``repeats`` steady steps. At a block
    boundary the recurrent read slot moves one position down, so the reserve
    must be taken at that geometry: ctx 33 -> admission 32 needs 3 private
    blocks (1 attention + recurrent positions 1..2), not the 2 that
    ``(33, 1 + repeats)`` suggests. A pool that fits only the smaller reserve
    must NOT admit the warm stage at the measured depth."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    stub = _kvwarm_planner_stub(usable_blocks=37, groups=2)
    stub._bench_hybrid_live_state = True
    stub._bench_random_kda = False
    stub.kv_cache_manager.coordinator.single_type_managers[1].kv_cache_spec = _FakeMambaSpec()
    assert VllmBenchScheduler._kvwarm_shadow_tail_blocks_for(stub, 32, 3) == 3
    assert VllmBenchScheduler._kvwarm_shadow_tail_blocks_for(stub, 33, 4) == 2
    point = BenchmarkPoint(point_type="decode", benchmark_id=1, batch_size=4, total_kv_read_tokens=4 * 33)
    stub._bench_grid = deque([point])
    stub._kvwarm_prepare("decode")
    # depth 37 with the 3-block reserve needs (6 + 3) * 4 = 36 > 35 (0.95 pool):
    # the rung is trimmed below the point instead of admitting an underfunded stage
    assert stub._kvwarm_plan[4] < 37
    assert not stub._kvwarm_plan_covers(point)


def _dp_planner_stub(monkeypatch, points, usable_blocks=100):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_planner_stub(usable_blocks=usable_blocks)
    stub._bench_dp_size = 2
    stub._bench_expected_points = sum(EAGER_WARMUP_REASON not in p.sample_reasons for p in points)
    stub._bench_grid = deque(points)
    return stub


def test_kvwarm_dp_filter_rejects_uncovered_explicit_points(monkeypatch):
    covered = BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        batch_size=1,
        total_kv_read_tokens=16,
        sample_reasons=["explicit"],
    )
    deep = BenchmarkPoint(
        point_type="decode",
        benchmark_id=2,
        batch_size=3,
        total_kv_read_tokens=1500,
        sample_reasons=["explicit"],
    )
    stub = _dp_planner_stub(monkeypatch, [covered, deep])
    with pytest.raises(RuntimeError, match=r"explicit decode point.*batch=3, total_kv_read_tokens=1500"):
        stub._kvwarm_prepare("decode")


def test_kvwarm_dp_filter_counts_only_real_points(monkeypatch):
    covered = BenchmarkPoint(point_type="decode", benchmark_id=1, batch_size=1, total_kv_read_tokens=16)
    replica = replace(covered, benchmark_id=3, sample_reasons=[EAGER_WARMUP_REASON])
    deep = BenchmarkPoint(point_type="decode", benchmark_id=2, batch_size=3, total_kv_read_tokens=1500)
    stub = _dp_planner_stub(monkeypatch, [covered, deep, replica])
    stub._kvwarm_prepare("decode")
    kept = list(stub._bench_grid)
    assert [(p.batch_size, p.total_kv_read_tokens) for p in kept] == [(1, 16), (1, 16)]
    assert stub._bench_expected_points == 1
    # IDs are left to ``_bench_build_grid``, which numbers the final order.
    assert {p.benchmark_id for p in kept} == {1, 3}


def test_kvwarm_dp_filter_marks_decode_missing_when_nothing_is_covered(monkeypatch):
    """Attention-DP keeps real-KV decode points only. When the plan covers none of
    them the decode phase is gone, and the artifact must not report a complete,
    usable run with zero decode measurements."""
    deep = BenchmarkPoint(point_type="decode", benchmark_id=1, batch_size=3, total_kv_read_tokens=1500)
    stub = _dp_planner_stub(monkeypatch, [deep])
    stub._bench_missing_phases = []
    stub._kvwarm_prepare("decode")
    assert list(stub._bench_grid) == []
    assert stub._bench_expected_points == 0
    assert stub._bench_missing_phases == ["decode"]


def test_kvwarm_dp_filter_rebases_native_plan_without_dropped_points(monkeypatch):
    """Attention-DP removes the native points the plan cannot cover before
    ``_bench_build_grid`` assigns public IDs, so only the remaining executions
    keep plan entries, and a dropped point's capacity fallback has no ID."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    _install_test_capacity_preflight(stub, _benchmark_capacity(usable_blocks_without_watermark=4))
    stub._bench_config = BenchmarkConfig(mode="decode")
    stub._bench_explicit_points = None
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_dp_size = 2
    stub.num_lookahead_tokens = 0
    stub._bench_blocks_per_req = lambda tokens, **_: -(-tokens // 16)
    # No align-mode state group, so native stages need no extra headroom.
    stub.kv_cache_manager.coordinator = SimpleNamespace(single_type_managers=[])
    stub._kvwarm_warm_eligible = lambda: True
    stub._kvwarm_native = True
    points = [
        BenchmarkPoint(
            point_type="decode",
            benchmark_id=0,
            batch_size=2,
            total_kv_read_tokens=2 * context,
        )
        for context in (31, 17, 2)
    ]
    stub._bench_generate_decode_grid = lambda: stub._bench_grid.extend(points)
    stub._bench_eager_warmup_points = lambda: []

    stub._bench_build_grid()

    grid = list(stub._bench_grid)
    # Context 31 needs six blocks with its repeated writes; the pool has four.
    assert [(p.benchmark_id, p.total_kv_read_tokens) for p in grid] == [(1, 34), (2, 4)]
    assert stub._bench_expected_points == 2
    assert sorted(stub._kvwarm_plan) == [(1, 2, 34), (2, 2, 4)]
    assert all(stub._kvwarm_plan_covers(point) for point in grid)
    assert stub._kvwarm_meta["capacity_fallbacks"] == [
        {
            "benchmark_id": None,
            "batch": 2,
            "total_kv_read_tokens": 62,
            "depth": 30,
            "required_blocks": 6,
            "usable_blocks": 4,
        }
    ]


def test_giant_fake_off_by_batch_correction_requires_a_steady_sample():
    """The admission step also measures ``declared - batch``; only a recorded steady
    sample (``kvwarm_steady_sample``, set by both save paths) may be accepted at the
    measured coordinate. A giant fake point that reached its deadline with the
    admission FPM alone is a validation skip, not a decode measurement."""
    stub = SimpleNamespace(_kvwarm_giant_threshold=lambda: 1000, _kvwarm_flag_on=lambda: True)
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        batch_size=2,
        total_kv_read_tokens=2000,
        sample_reasons=["kvwarm_fake_fallback"],
    )
    scheduled = {"num_decode_requests": 2, "sum_decode_kv_tokens": 1998}
    admission_only = {"scheduled_requests": scheduled}
    assert (
        VllmBenchScheduler._bench_fpm_validation_failure(stub, point, admission_only)
        == "measured_decode_context_mismatch"
    )
    steady = {"scheduled_requests": scheduled, "kvwarm_steady_sample": True}
    assert VllmBenchScheduler._bench_fpm_validation_failure(stub, point, steady) is None
    # the median marker alone is not the steady evidence
    median_only = {"scheduled_requests": scheduled, "kvwarm_giant_median_of": 3}
    assert (
        VllmBenchScheduler._bench_fpm_validation_failure(stub, point, median_only) == "measured_decode_context_mismatch"
    )


def _giant_fake_point():
    return BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        batch_size=2,
        total_kv_read_tokens=2000,
        sample_reasons=["kvwarm_fake_fallback"],
    )


def test_two_fpm_save_path_records_the_steady_sample_at_the_measured_coordinate(
    monkeypatch,
):
    """`DYN_BENCH_GIANT_KV_REPEATS=1` (or a pool/model-length limit) reduces a giant
    fake point to admission plus one steady step. That path keeps the steady FPM
    and must mark it as recorded, so the off-by-batch correction accepts it and the
    point is saved at the measured coordinate."""
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_THRESHOLD", "1000")
    scheduled = {"num_decode_requests": 2, "sum_decode_kv_tokens": 1998}
    stub = _benchmark_save_stub(
        _giant_fake_point(),
        [
            {"scheduled_requests": dict(scheduled), "wall_time": 0.5},
            {"scheduled_requests": dict(scheduled), "wall_time": 0.02},
        ],
    )
    stub._bench_expected_fpms = 2

    VllmBenchScheduler._bench_save_current_point(stub)

    assert stub._bench_skipped_points == []
    (result,) = stub._bench_results
    assert result.point.total_kv_read_tokens == 1998
    assert "giant_fake_off_by_batch" in result.point.sample_reasons
    (fpm,) = result.fpms
    assert fpm["wall_time"] == 0.02, "the admission step is scaffolding"
    assert fpm["kvwarm_steady_sample"] is True


def test_off_by_batch_correction_rekeys_every_rank_measurement(monkeypatch):
    """Each rank keys its measurement evidence at the declared coordinate before
    the group exchange. The merge rejects a point_key that differs from the group
    point, so the correction must re-key every rank's evidence -- including the
    copies a follower receives from the coordinator."""
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_THRESHOLD", "1000")
    scheduled = {"num_decode_requests": 2, "sum_decode_kv_tokens": 1998}
    key = scheduler_module.benchmark_content_point_key
    declared = key(dataclasses.asdict(_giant_fake_point()))
    peer = {
        "counter_id": 1,
        "dp_rank": 0,
        "wall_time": 0.02,
        "scheduled_requests": dict(scheduled),
        "kvwarm_steady_sample": True,
        "benchmark_measurement": {"point_key": declared},
    }
    stub = _benchmark_save_stub(
        _giant_fake_point(),
        [
            {"scheduled_requests": dict(scheduled), "dp_rank": 1, "wall_time": 0.5},
            {"scheduled_requests": dict(scheduled), "dp_rank": 1, "wall_time": 0.02},
        ],
    )
    stub._bench_expected_fpms = 2
    stub._bench_dp_size = 2
    stub._fpm_dp_rank = 1
    stub._bench_deadline_monotonic = None
    stub._bench_synchronizer = SimpleNamespace(
        collect_result=lambda point, fpms, **_: (
            scheduler_module._BenchmarkGroupResult(
                rank_results=json.loads(json.dumps([{"dp_rank": 0, "fpms": [peer]}, {"dp_rank": 1, "fpms": fpms}])),
                stop_requested=False,
            )
        )
    )

    VllmBenchScheduler._bench_save_current_point(stub)

    (group,) = stub._bench_iteration_groups
    assert group["point"]["total_kv_read_tokens"] == 1998
    measured = key(group["point"])
    assert measured != declared
    assert [result["fpms"][0]["benchmark_measurement"]["point_key"] for result in group["rank_results"]] == [
        measured,
        measured,
    ]
    (fpm,) = stub._bench_results[0].fpms
    assert fpm["benchmark_measurement"]["point_key"] == measured


def test_two_fpm_save_path_skips_an_admission_only_giant_sample(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_THRESHOLD", "1000")
    scheduled = {"num_decode_requests": 2, "sum_decode_kv_tokens": 1998}
    stub = _benchmark_save_stub(_giant_fake_point(), [{"scheduled_requests": dict(scheduled)}])
    stub._bench_expected_fpms = 2

    VllmBenchScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert [s.reason for s in stub._bench_skipped_points] == ["measured_decode_context_mismatch"]


@pytest.mark.parametrize(
    "warmup,reasons,accepted",
    [
        ("on", ["kvwarm_fake_fallback"], True),
        ("on", [], True),
        ("on", ["kvwarm_real_kv"], False),
        ("off", [], False),
    ],
    ids=["fake_fallback", "gate_skipped", "real_kv", "legacy"],
)
def test_giant_off_by_batch_correction_accepts_every_synthetic_warmup_point(monkeypatch, warmup, reasons, accepted):
    """Gate-skipped points run the same synthetic injection and giant repeats as
    fake fallbacks but carry no stamp; the correction still accepts them, and
    still rejects real-KV and legacy points."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", warmup)
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_THRESHOLD", "1000")
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    point = replace(_giant_fake_point(), sample_reasons=reasons)
    steady = {
        "scheduled_requests": {"num_decode_requests": 2, "sum_decode_kv_tokens": 1998},
        "kvwarm_steady_sample": True,
    }

    assert stub._bench_fpm_validation_failure(point, steady) == (
        None if accepted else "measured_decode_context_mismatch"
    )


def test_kvwarm_shadow_registration_rejects_too_shallow_chain():
    stub, mgr, pool, chain = _shadow_stub()
    with pytest.raises(RuntimeError, match="too shallow"):
        VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 158, 3)


def test_kvwarm_chain_parks_only_after_in_flight_tokens_drain():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    chain = SimpleNamespace(request_id="chain-a", num_computed_tokens=8, num_output_placeholders=1)
    stub._kvwarm_chain_ids = ["chain-a"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 8}
    stub.requests = {"chain-a": chain}
    stub.running = [chain]
    stub._kvwarm_building = True
    stub._kvwarm_stage_batch = 1
    stub._bench_synchronizer = None
    stub._kvwarm_meta_init = lambda: {"stages": []}
    # In flight: parked at once (no new steps get scheduled) but the stage
    # stays pending until the in-flight token lands.
    assert VllmBenchScheduler._kvwarm_monitor_build(stub) is True
    assert stub.running == []
    assert stub._kvwarm_building is True
    # Drained: the stage completes.
    chain.num_output_placeholders = 0
    assert VllmBenchScheduler._kvwarm_monitor_build(stub) is True
    assert stub._kvwarm_building is False


# ---------------------------------------------------------------------------
# Attention-DP: a stage's verdict is the group's, never one rank's
# ---------------------------------------------------------------------------
#
# Under attention-DP every rank builds the same rung (the plan comes from the
# negotiated envelope) but a chain can vanish, or the pool can fall short of
# the shadows' tails, on one rank only. Zeroing the plan there alone would
# send that rank to fake injection while its peers inject real KV: READY
# summaries differ and the sweep aborts. The outcome is therefore settled
# through a round every rank runs at the same point of every idle
# decode-sweep step, before its forward: ranks block only together, and the
# group settles the rung in the same step everywhere.


def _kvwarm_group_stage_stub(*, chains=("chain-a", "chain-b"), synchronizer=None):
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=256, batch_size=4)
    stub = _kvwarm_busy_stub(point, chains=chains)
    stub._kvwarm_plan = {4: 128}  # covers the point: max(63) + 1 + 3 <= 128
    stub._bench_synchronizer = MagicMock() if synchronizer is None else synchronizer
    if synchronizer is None:
        stub._bench_synchronizer.timeout_seconds = 10.0
    stub._kvwarm_building = True
    stub._kvwarm_stage_batch = 4
    stub._kvwarm_stage_t0 = time.monotonic()
    stub._kvwarm_chain_prompts = {chain: [1] * 8 for chain in chains}
    stub.requests = {
        chain: SimpleNamespace(request_id=chain, num_computed_tokens=8, num_output_placeholders=0) for chain in chains
    }
    stub.running = []
    meta = {"stages": []}
    stub._kvwarm_meta_init = lambda: meta
    stub._kvwarm_stage_shadow_shortfall = lambda batch: 0
    return stub, meta


def _round_views(*views):
    """side_effect for a mocked ``stage_round``: one group view per step."""
    return [types_module._BenchmarkStageRound(*view) for view in views]


def test_kvwarm_stage_is_settled_by_the_group_round_in_the_same_step():
    stub, meta = _kvwarm_group_stage_stub()
    sync = stub._bench_synchronizer
    # Step 1: this rank's build completes while a peer is still building.
    # Step 2: every rank is done and the verdict is ok.
    sync.stage_round.side_effect = _round_views((False, None), (True, True))

    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    assert stub._kvwarm_building is False
    assert stub._kvwarm_stage_local[:2] == (4, True)
    assert meta["stages"] == []
    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    assert stub._kvwarm_stage_local is None
    assert [entry["batch"] for entry in meta["stages"]] == [4]
    assert meta["stages"][0]["depth"] == 8 and "failed" not in meta["stages"][0]
    assert sync.stage_round.call_args_list == [
        call(1, 4, "done", True),
        call(2, 4, "done", True),
    ]
    # Step 3: nothing pending; the point flow resumes from shared state, and
    # the round still runs (phase "none") so every rank stays in step.
    sync.stage_round.side_effect = _round_views((False, None))
    assert VllmBenchScheduler._kvwarm_step_busy(stub) is False
    assert sync.stage_round.call_args_list[-1] == call(3, 4, "none", None)
    assert stub._kvwarm_plan[4] == 128
    stub._kvwarm_shed_chains.assert_not_called()


def test_kvwarm_round_keeps_a_building_rank_in_step():
    """A rank still building reports "building" and hands the step to the
    real scheduler; the round runs on every step regardless."""
    stub, meta = _kvwarm_group_stage_stub()
    stub.requests["chain-a"].num_computed_tokens = 2  # still building
    sync = stub._bench_synchronizer
    sync.stage_round.side_effect = _round_views((False, None), (False, None))

    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    assert stub._kvwarm_building is True and stub._kvwarm_stage_local is None
    assert sync.stage_round.call_args_list == [
        call(1, 4, "building", None),
        call(2, 4, "building", None),
    ]
    assert meta["stages"] == []


def test_kvwarm_group_fallback_zeroes_the_plan_and_sheds_a_healthy_fleet():
    stub, meta = _kvwarm_group_stage_stub()
    sync = stub._bench_synchronizer
    sync.stage_round.side_effect = _round_views((False, None), (True, False))

    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True  # 1: done ok, peers pending
    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True  # 2: the group says no
    assert stub._kvwarm_plan[4] == 0
    stub._kvwarm_shed_chains.assert_called_once_with()
    (entry,) = meta["stages"]
    assert entry["batch"] == 4 and entry["failed"] is True
    assert entry["group_fallback"] is True
    # The rung's points now take fake injection: the shed blocks drain behind
    # the fence first, then the fake path proceeds; each step still rounds.
    sync.stage_round.side_effect = _round_views((False, None), (False, None))
    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True  # 3: fence
    stub.deferred_frees.clear()
    assert VllmBenchScheduler._kvwarm_step_busy(stub) is False  # 4: fake path
    assert sync.stage_round.call_args_list[-2:] == [
        call(3, None, "none", None),
        call(4, None, "none", None),
    ]
    stub._kvwarm_start_stage.assert_not_called()


def test_kvwarm_local_stage_failure_is_reported_done_and_not_ok():
    stub, meta = _kvwarm_group_stage_stub()
    del stub.requests["chain-a"]  # vanished during the build
    sync = stub._bench_synchronizer
    sync.stage_round.side_effect = _round_views((False, None), (True, False))

    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    # Survivors are released at once, but the plan waits for the group; the
    # status still names the rung the fleet was built for.
    stub._kvwarm_shed_chains.assert_called_once_with()
    assert stub._kvwarm_stage_local[:2] == (4, False)
    assert sync.stage_round.call_args_list == [call(1, 4, "done", False)]
    assert stub._kvwarm_plan[4] == 128 and meta["stages"] == []
    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    assert stub._kvwarm_plan[4] == 0
    assert meta["stages"] == [{"batch": 4, "failed": True, "vanished": 1, "group_fallback": True}]


def test_kvwarm_stage_pool_shortfall_fails_the_rung_for_the_group():
    """The per-point pool check of injection would skip a point on one rank
    alone; under attention-DP the rung's worst case is checked once the
    fleet is parked and goes into the group verdict through the round."""
    stub, meta = _kvwarm_group_stage_stub()
    stub._kvwarm_stage_shadow_shortfall = lambda batch: 3
    sync = stub._bench_synchronizer
    sync.stage_round.side_effect = _round_views((True, False))

    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    assert sync.stage_round.call_args_list == [call(1, 4, "done", False)]
    # Once for the local failure, once more when the group falls back.
    assert stub._kvwarm_shed_chains.call_count == 2
    assert meta["stages"] == [{"batch": 4, "failed": True, "pool_shortfall": 3, "group_fallback": True}]


def test_kvwarm_soft_timeout_mid_build_abandons_the_stage_through_the_round():
    """A rank that reaches the soft timeout while its fleet is still building
    closes the stage as failed and keeps rounding, so peers are never left
    waiting for a report that will not come."""
    stub, meta = _kvwarm_group_stage_stub()
    stub.requests["chain-a"].num_computed_tokens = 2  # still building
    stub._bench_deadline_monotonic = 0.0  # soft timeout elapsed
    sync = stub._bench_synchronizer
    sync.stage_round.side_effect = _round_views((True, False))

    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    assert sync.stage_round.call_args_list == [call(1, 4, "done", False)]
    assert meta["stages"] == [{"batch": 4, "failed": True, "soft_timeout": True, "group_fallback": True}]
    stub._kvwarm_start_stage.assert_not_called()


def test_kvwarm_stage_settles_locally_without_a_synchronizer():
    stub, meta = _kvwarm_group_stage_stub()
    stub._bench_synchronizer = None
    stub._kvwarm_stage_shadow_shortfall = MagicMock()

    assert VllmBenchScheduler._kvwarm_step_busy(stub) is True
    assert stub._kvwarm_stage_local is None
    assert [entry["batch"] for entry in meta["stages"]] == [4]
    stub._kvwarm_stage_shadow_shortfall.assert_not_called()
    assert VllmBenchScheduler._kvwarm_step_busy(stub) is False


def test_kvwarm_round_delays_the_follower_step_until_the_group_view_arrives():
    """The delayed-decision regression: rank 0's group view is broadcast
    later than any follower poll would have been. With a round the
    follower's step cannot complete until the view arrives, so both ranks
    settle the rung in the same step and resume the point flow on the same
    step; neither can idle into a collective the other has already left."""
    rank0, rank1 = _stage_pair(timeout=5)
    send_to_all = rank0._send_to_all

    def delayed_send(identities, message):
        time.sleep(0.3)
        send_to_all(identities, message)

    rank0._send_to_all = delayed_send
    stubs = [_kvwarm_group_stage_stub(synchronizer=sync)[0] for sync in (rank0, rank1)]
    sequences = {0: [], 1: []}
    finished = {0: [], 1: []}

    def drive(rank, stub):
        for _step in range(3):
            sequences[rank].append(VllmBenchScheduler._kvwarm_step_busy(stub))
            finished[rank].append(time.monotonic())

    threads = [threading.Thread(target=drive, args=(rank, stub)) for rank, stub in enumerate(stubs)]
    started = time.monotonic()
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            assert not thread.is_alive()
        # Step 1: both builds complete and the round settles the rung at once;
        # steps 2 and 3: nothing pending, the point flow resumes. Identical.
        assert sequences[0] == sequences[1] == [True, False, False]
        for stub in stubs:
            assert stub._kvwarm_stage_local is None and stub._kvwarm_plan[4] == 128
        # The follower's first step ended only after the delayed broadcast,
        # within the same instant as rank 0's.
        assert finished[1][0] - started >= 0.25
        assert abs(finished[1][0] - finished[0][0]) < 0.2
    finally:
        rank1.close()
        rank0.close()


def test_kvwarm_stage_shadow_shortfall_takes_the_rung_worst_case(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._kvwarm_plan = {4: 128, 2: 128}
    stub._bench_grid = deque(
        [
            BenchmarkPoint(point_type="decode", total_kv_read_tokens=256, batch_size=4),
            BenchmarkPoint(point_type="decode", total_kv_read_tokens=188, batch_size=4),
            BenchmarkPoint(point_type="decode", total_kv_read_tokens=64, batch_size=2),
        ]
    )
    seen = []

    def shortfall(injected, headroom):
        seen.append((list(injected), headroom))
        return 5 if injected[0] == 46 else 0

    stub._kvwarm_shadow_pool_shortfall = shortfall
    assert VllmBenchScheduler._kvwarm_stage_shadow_shortfall(stub, 4) == 5
    # Only this rung's covered points, with the full repeat count as headroom.
    assert seen == [([63] * 4, 3), ([46] * 4, 3)]


# ---------------------------------------------------------------------------
# Benchmark request retirement goes through the scheduler's abort path
# ---------------------------------------------------------------------------
#
# Chains and benchmark requests are retired with ``finish_requests`` +
# ``RequestStatus.FINISHED_ABORTED`` (vllm/v1/core/sched/scheduler.py): it
# drops them from the waiting, skipped and running queues and runs
# ``_free_request`` (KV-connector and encoder-cache callbacks,
# ``finished_req_ids`` for the worker, the deferred-free fence, the
# ``self.requests`` removal). Editing those structures by hand skipped every
# callback and left a chain still queued in ``waiting`` mid-build to be
# re-admitted against a ``self.requests`` entry that no longer existed.


def test_kvwarm_shed_chains_aborts_every_chain_through_finish_requests():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub.finish_requests = MagicMock()
    stub._kvwarm_chain_ids = ["chain-a", "chain-b"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 8, "chain-b": [1] * 8}
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_building = True

    VllmBenchScheduler._kvwarm_shed_chains(stub)

    stub.finish_requests.assert_called_once_with(["chain-a", "chain-b"], RequestStatus.FINISHED_ABORTED)
    assert stub._kvwarm_chain_ids == []
    assert stub._kvwarm_chain_prompts == {}
    assert stub._kvwarm_stage_batch is None
    assert stub._kvwarm_building is False

    # Nothing left to shed: the abort path is not entered at all.
    VllmBenchScheduler._kvwarm_shed_chains(stub)
    stub.finish_requests.assert_called_once()


def test_bench_cleanup_finishes_live_requests_and_forgets_borrowed_shadows():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub.finish_requests = MagicMock()
    stub._bench_active_req_ids = {"__bench_0", "__bench_1", "__bench_2"}
    # __bench_2 already left through vLLM's own finish path.
    stub.requests = {"__bench_0": object(), "__bench_1": object()}
    stub._kvwarm_borrowed_ids = {"__bench_1", "__bench_9"}
    stub._schedule_times = deque([1.0])
    stub._bench_extra_steps_left = 2

    VllmBenchScheduler._bench_cleanup_requests(stub)

    ids, status = stub.finish_requests.call_args.args
    assert sorted(ids) == ["__bench_0", "__bench_1"]
    assert status is RequestStatus.FINISHED_ABORTED
    assert stub._bench_active_req_ids == set()
    assert stub._kvwarm_borrowed_ids == {"__bench_9"}
    assert len(stub._schedule_times) == 0
    assert stub._bench_extra_steps_left == 0


# ---------------------------------------------------------------------------
# Deferred-free fence: nothing draws from the pool while released blocks
# are still owed to it
# ---------------------------------------------------------------------------
#
# With ``defer_block_free`` (async scheduling on a KV consumer) the parent's
# ``_free_request_blocks`` parks the blocks of a request whose last step is
# still in flight in ``deferred_frees``; ``update_from_output`` returns them
# to the pool once that step's output is processed. A shed or cleanup that
# lands in this window must yield one idle step instead of injecting into a
# pool that is short of those blocks, and the prefix-cache reset must wait
# for them (a block with ref_cnt > 0 makes ``reset_prefix_cache`` fail).


def test_bench_step_decode_waits_for_fenced_frees_before_injecting():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=48, batch_size=3)
    stub = _steady_injection_stub(point)
    stub.deferred_frees = _fenced_frees(pending=True)

    assert VllmBenchScheduler._bench_step_decode(stub) is None
    stub._bench_inject_fake_decode.assert_not_called()
    stub._bench_stop_at_timeout_boundary.assert_not_called()
    assert list(stub._bench_grid) == [point]

    stub.deferred_frees.clear()
    assert VllmBenchScheduler._bench_step_decode(stub) is not None
    stub._bench_inject_fake_decode.assert_called_once_with([15, 15, 15])


def test_bench_done_step_idles_until_fenced_frees_drain():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_phase = _BenchPhase.DONE
    stub._bench_start_timing = MagicMock()
    stub._bench_build_grid = MagicMock()
    stub._bench_clear_prefix_cache = MagicMock(return_value=False)
    stub._bench_synchronizer = MagicMock()
    stub._bench_finish_timing = MagicMock()
    stub._bench_deactivate = MagicMock()
    stub._bench_write_results = MagicMock()

    assert VllmBenchScheduler._bench_step(stub) is None

    stub._bench_clear_prefix_cache.assert_called_once_with()
    stub._bench_synchronizer.synchronize_cleanup.assert_not_called()
    stub._bench_finish_timing.assert_not_called()
    stub._bench_deactivate.assert_not_called()
    stub._bench_write_results.assert_not_called()
    assert stub._bench_phase == _BenchPhase.DONE


def test_clear_prefix_cache_waits_for_fenced_frees_and_tolerates_a_fenced_abort():
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_prefix_cache_cleared = False
    stub.kv_cache_manager = SimpleNamespace(reset_prefix_cache=MagicMock(return_value=False))
    stub.deferred_frees = _fenced_frees(pending=True)

    # DONE step: no attempt while blocks are fenced; the step idles instead.
    assert VllmBenchScheduler._bench_clear_prefix_cache(stub) is False
    stub.kv_cache_manager.reset_prefix_cache.assert_not_called()

    # Abort: try anyway; a failure with fenced blocks is reported, not fatal
    # (the abort re-raises its own error, which ends the engine core).
    assert VllmBenchScheduler._bench_clear_prefix_cache(stub, allow_pending=True) is False
    stub.kv_cache_manager.reset_prefix_cache.assert_called_once_with()
    assert stub._bench_prefix_cache_cleared is False

    # Nothing fenced and still failing: a leak, which raises.
    stub.deferred_frees.clear()
    with pytest.raises(RuntimeError, match="failed to clear"):
        VllmBenchScheduler._bench_clear_prefix_cache(stub, allow_pending=True)

    # Drained and the reset succeeds: cleared, and the flag keeps its meaning.
    stub.kv_cache_manager.reset_prefix_cache.return_value = True
    assert VllmBenchScheduler._bench_clear_prefix_cache(stub) is True
    assert stub._bench_prefix_cache_cleared is True


def test_schedule_advances_the_deferred_free_fence_for_benchmark_steps():
    """Benchmark-built outputs bypass the parent's ``schedule()``, which is
    where ``sched_step_seq`` advances for every non-empty step (matched by
    ``processed_step_seq`` in ``update_from_output``). Without the mirror a
    request retired while its benchmark step is still in flight compares as
    already processed and is freed at once instead of behind the fence."""
    stub = _make_decode_sweep_stub(connector=None)
    stub._bench_synchronize_output = MagicMock()
    stub._schedule_times = deque()
    stub.defer_block_free = True
    stub.sched_step_seq = 5

    stub._bench_step = MagicMock(return_value=SimpleNamespace(total_num_scheduled_tokens=3))
    VllmBenchScheduler.schedule(stub)
    assert stub.sched_step_seq == 6
    stub._update_after_schedule.assert_called_once()

    # An empty benchmark output (injection shortfall) advances nothing, like
    # the parent's 0-token steps.
    stub._bench_step = MagicMock(return_value=SimpleNamespace(total_num_scheduled_tokens=0))
    VllmBenchScheduler.schedule(stub)
    assert stub.sched_step_seq == 6

    # Without the fence the counter is never touched.
    stub.defer_block_free = False
    stub._bench_step = MagicMock(return_value=SimpleNamespace(total_num_scheduled_tokens=3))
    VllmBenchScheduler.schedule(stub)
    assert stub.sched_step_seq == 6


# ---------------------------------------------------------------------------
# Shadow registration: all-or-nothing across KV-cache groups, and the full
# reference lifecycle of one shadow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failure", ["pool_exhausted", "too_shallow"])
def test_kvwarm_shadow_registration_unwinds_earlier_groups_on_failure(failure):
    """Hybrid layouts register one shadow per KV-cache group. A failure in a
    later group must leave no trace of the earlier ones: their tails go back
    to the pool and their chain blocks keep exactly the chain's reference
    (an over-referenced chain block breaks reset_prefix_cache)."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    chain_a = [_FakeBlock(i) for i in range(10)]
    chain_b = [_FakeBlock(100 + i) for i in range(10)]
    mgr_a = _FakeManager(chain_a, cow=True)
    mgr_b = _FakeManager(chain_b, cow=True)
    pool = _FakePool()
    stub.kv_cache_manager = SimpleNamespace(
        block_pool=pool,
        coordinator=SimpleNamespace(single_type_managers=[mgr_a, mgr_b]),
    )
    stub.cache_config = SimpleNamespace(block_size=16)
    if failure == "pool_exhausted":
        take = pool.get_new_blocks

        def get_new_blocks(n):
            if pool.next_id > 1000:  # the first group's tail is already out
                raise ValueError(f"Cannot get {n} free blocks from the pool")
            return take(n)

        pool.get_new_blocks = get_new_blocks
        expected = pytest.raises(ValueError, match="free blocks")
    else:
        mgr_b.req_to_blocks["chain"] = chain_b[:2]
        expected = pytest.raises(RuntimeError, match="too shallow")

    with expected:
        VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 40, 3)

    # ctx=40, headroom 3: one private tail block per group. The first group's
    # tail was taken and is back in the pool; the second was never taken.
    assert [b.block_id for b in pool.freed] == [1000]
    assert pool.free_queue == pool.freed
    assert pool.touched == []
    assert all(b.ref_cnt == 1 for b in chain_a + chain_b)
    for mgr in (mgr_a, mgr_b):
        assert "shadow" not in mgr.req_to_blocks
        assert "shadow" not in mgr.num_cached_block
        assert mgr.cows == []
        assert mgr.take_pending_cow_copies() == []


@pytest.mark.parametrize("cow", [True, False])
def test_kvwarm_shadow_lifecycle_returns_every_reference(cow):
    """Reference accounting of one shadow from registration to chain release,
    step by step against vLLM 0.28:

    1. ``_kvwarm_register_shadow``: shared prefix +1 (``BlockPool.touch``);
       fresh tail block at ref 1 (``BlockPool.get_new_blocks``). With CoW the
       source tail block gets +1 (the hit-ref a partial prefix hit carries in
       production) and the fresh block +1 retention
       (``SingleTypeKVCacheManager._apply_cow``).
    2. Retention release (CoW only): ``_kvwarm_inject_borrowed`` drains
       ``KVCacheManager.take_kv_cache_block_copies`` right after registration
       and returns both endpoints through ``BlockPool.free_blocks`` (-1 each);
       the copies themselves ride on the admission step.
    3. Shadow release: ``finish_requests`` -> ``_free_request`` ->
       ``_free_request_blocks`` -> ``KVCacheManager.free`` ->
       ``SingleTypeKVCacheManager.free`` =
       ``free_blocks(reversed(pop_blocks_for_free(req_id)))``.
    4. Chain release: the same path for the chain.

    Afterwards every block sits at ref 0 exactly once: nothing was freed
    past 0 and nothing stays referenced (which would fail
    ``reset_prefix_cache``)."""
    stub, mgr, pool, chain = _shadow_stub(cow=cow)
    # ctx=40 -> blocks 0,1 shared; the shadow writes 40..43 in block 2 only.
    ctx, headroom = 40, 3

    # 1. registration
    table, zero_ids = VllmBenchScheduler._kvwarm_register_shadow(stub, "shadow", "chain", ctx, headroom)
    shadow_blocks = mgr.req_to_blocks["shadow"]
    src, fresh = chain[2], shadow_blocks[2]
    assert shadow_blocks[:2] == chain[:2] and fresh is not src
    assert table == ([0, 1, fresh.block_id],)
    assert [b.ref_cnt for b in chain[:2]] == [2, 2]
    if cow:
        assert (src.ref_cnt, fresh.ref_cnt) == (2, 2)
        assert zero_ids == []
        # 2. retention release
        copies = VllmBenchScheduler._kvwarm_take_cow_copies(stub)
        assert copies == [(src.block_id, fresh.block_id)]
        assert (src.ref_cnt, fresh.ref_cnt) == (1, 1)
        assert pool.free_queue == []
        assert mgr.take_pending_cow_copies() == []
    else:
        assert (src.ref_cnt, fresh.ref_cnt) == (1, 1)
        assert zero_ids == [fresh.block_id]

    # 3. shadow release
    pool.free_blocks(reversed(mgr.pop_blocks_for_free("shadow")))
    assert "shadow" not in mgr.num_cached_block
    assert fresh.ref_cnt == 0 and pool.free_queue == [fresh]
    assert [b.ref_cnt for b in chain] == [1] * len(chain)

    # 4. chain release
    pool.free_blocks(reversed(mgr.pop_blocks_for_free("chain")))
    assert all(b.ref_cnt == 0 for b in chain)
    assert mgr.req_to_blocks == {}
    assert sorted(b.block_id for b in pool.free_queue) == sorted(b.block_id for b in [*chain, fresh])
    assert len(pool.free_queue) == len(chain) + 1


def _kvwarm_injection_stub(chain_ids):
    """Everything ``_kvwarm_inject_borrowed`` reads, over the fake pool and a
    CoW manager; every chain owns ten blocks (160 tokens) at ref 1, parked."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    chains = {chain_id: [_FakeBlock(100 * index + i) for i in range(10)] for index, chain_id in enumerate(chain_ids)}
    mgr = _FakeManager(chains[chain_ids[0]], cow=True)
    mgr.req_to_blocks = dict(chains)
    pool = _FakePool()
    pool.get_num_free_blocks = lambda: 10
    manager = SimpleNamespace(
        block_pool=pool,
        coordinator=SimpleNamespace(single_type_managers=[mgr]),
        num_kv_cache_groups=1,
    )
    manager.take_kv_cache_block_copies = lambda: _take_kv_cache_block_copies(manager)
    stub.kv_cache_manager = manager
    stub.cache_config = SimpleNamespace(block_size=16)
    stub._kvwarm_chain_ids = list(chain_ids)
    stub._kvwarm_chain_prompts = {chain_id: list(range(160)) for chain_id in chain_ids}
    stub.requests = {chain_id: SimpleNamespace(request_id=chain_id) for chain_id in chain_ids}
    stub.running = []
    stub.finished_req_ids = set()
    stub._bench_seq = 0
    stub._bench_active_req_ids = set()
    stub._kvwarm_borrowed_ids = set()
    stub._bench_block_hasher = None
    stub._bench_extra_steps_left = 3
    stub.connector = None
    stub.ec_connector = None
    stub.defer_block_free = True
    stub.deferred_frees = deque()
    stub._free_cow_retained_blocks = MagicMock()
    return stub, mgr, pool, chains


def test_kvwarm_inject_borrowed_releases_cow_retentions_before_the_step_runs():
    """Under ``defer_block_free`` the parent's ``_free_cow_retained_blocks``
    would park the retention release behind the fence and drain it in the
    admission step's ``update_from_output`` -- inside the steady step's
    measured window. The injection releases it at once instead: the chain
    and the shadow's own table keep both endpoints alive until the point's
    untimed cleanup."""
    stub, mgr, pool, chains = _kvwarm_injection_stub(["chain-a"])
    chain = chains["chain-a"]

    output = VllmBenchScheduler._kvwarm_inject_borrowed(stub, [40])

    shadow = mgr.req_to_blocks["__bench_0"]
    src, cow = chain[2], shadow[2]
    assert output.total_num_scheduled_tokens == 1
    assert output.kv_cache_block_copies == [(src.block_id, cow.block_id)]
    assert output.scheduled_new_reqs[0].block_ids == ([0, 1, cow.block_id],)
    assert output.scheduled_new_reqs[0].num_computed_tokens == 40
    assert len(output.scheduled_new_reqs[0].prompt_token_ids) == 41
    # Retentions released here (-1 each); the chain still owns the source and
    # the shadow's table still owns the fork, so nothing reaches the pool.
    assert pool.freed == [src, cow]
    assert (src.ref_cnt, cow.ref_cnt) == (1, 1)
    assert pool.free_queue == []
    assert mgr.take_pending_cow_copies() == []
    assert list(stub.deferred_frees) == []
    stub._free_cow_retained_blocks.assert_not_called()
    assert stub._bench_active_req_ids == {"__bench_0"}
    assert stub._kvwarm_borrowed_ids == {"__bench_0"}
    assert stub.requests["__bench_0"].status == RequestStatus.RUNNING


def test_kvwarm_inject_borrowed_drops_queued_copies_when_a_later_shadow_fails():
    """A failure while registering the second shadow leaves the first one's
    fork queued in the manager. The step it would have ridden on is never
    built, so the injection drops the queue and releases the retentions;
    the abort path's cleanup then finds every block at exactly the chain's
    and the shadow's own references and the prefix-cache reset succeeds."""
    stub, mgr, pool, chains = _kvwarm_injection_stub(["chain-a", "chain-b"])
    chain_a, chain_b = chains["chain-a"], chains["chain-b"]
    take = pool.get_new_blocks

    def get_new_blocks(n):
        if pool.next_id > 1000:  # the first shadow's tail is already out
            raise ValueError(f"Cannot get {n} free blocks from the pool")
        return take(n)

    pool.get_new_blocks = get_new_blocks

    with pytest.raises(ValueError, match="free blocks"):
        VllmBenchScheduler._kvwarm_inject_borrowed(stub, [40, 40])

    cow = mgr.req_to_blocks["__bench_0"][2]
    assert mgr.take_pending_cow_copies() == []
    # First shadow: shared prefix +1, source hit-ref released, fork held by
    # the shadow's table only.
    assert [b.ref_cnt for b in chain_a] == [2, 2, 1] + [1] * 7
    assert cow.ref_cnt == 1
    # Second shadow: nothing registered, its chain untouched.
    assert "__bench_1" not in mgr.req_to_blocks
    assert all(b.ref_cnt == 1 for b in chain_b)
    assert stub._bench_active_req_ids == {"__bench_0"}

    # The abort path: finish the shadows, shed the chains, reset the cache.
    def finish_requests(req_ids, status):
        assert status is RequestStatus.FINISHED_ABORTED
        for req_id in req_ids:
            pool.free_blocks(reversed(mgr.pop_blocks_for_free(req_id)))
            stub.requests.pop(req_id, None)

    stub.finish_requests = finish_requests
    stub._schedule_times = deque()
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_building = False
    stub._bench_prefix_cache_cleared = False
    every_block = [*chain_a, *chain_b, cow]
    stub.kv_cache_manager.reset_prefix_cache = lambda: all(b.ref_cnt == 0 for b in every_block)

    VllmBenchScheduler._bench_cleanup_requests(stub)
    assert VllmBenchScheduler._bench_clear_prefix_cache(stub, allow_pending=True)
    assert stub._bench_prefix_cache_cleared is True
    assert sorted(b.block_id for b in pool.free_queue) == sorted(b.block_id for b in every_block)
    assert len(pool.free_queue) == len(every_block)


# ---------------------------------------------------------------------------
# Fake decode injection commits its blocks to the prefix cache in the
# untimed window
# ---------------------------------------------------------------------------


def test_bench_inject_fake_decode_caches_blocks_before_the_request_runs():
    """``allocate_slots(..., delay_cache_blocks=True)`` leaves the prefix-cache
    commit to the caller. The injection must do it right there, after the
    allocation and before the request joins ``running``: otherwise the async
    scheduler commits every block inside the admission step's
    ``update_from_output`` and that CPU loop is booked into the steady step's
    inter-update wall time."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_seq = 0
    stub._bench_active_req_ids = set()
    stub.requests = {}
    stub.finished_req_ids = set()
    stub._bench_block_hasher = None
    stub.connector = None
    stub.ec_connector = None
    stub.kv_cache_manager = MagicMock()
    stub.kv_cache_manager.num_kv_cache_groups = 1
    stub.kv_cache_manager.take_new_block_ids = MagicMock(return_value=None)

    order: list[str] = []

    class _Running(list):
        def append(self, req):
            order.append("running")
            super().append(req)

    stub.running = _Running()
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([0, 1],)

    def allocate_slots(req, num_new_tokens, **kwargs):
        order.append("allocate")
        assert kwargs.get("delay_cache_blocks") is True
        return blocks

    def cache_blocks(req, num_computed_tokens):
        order.append("cache")
        # The full context, not the padded prompt, is what the request has
        # computed and what its block hashes may be committed for.
        assert num_computed_tokens == req.num_computed_tokens == 16

    stub.kv_cache_manager.allocate_slots = allocate_slots
    stub.kv_cache_manager.cache_blocks = cache_blocks

    output = VllmBenchScheduler._bench_inject_fake_decode(stub, context_lengths=[16])

    assert order == ["allocate", "cache", "running"]
    assert output.total_num_scheduled_tokens == 1
    assert stub._bench_active_req_ids == {"__bench_0"}
    assert stub.requests["__bench_0"].status == RequestStatus.RUNNING


def test_hybrid_decode_capacity_reserves_state_turnover_and_prefill_checkpoints():
    """A long-context batch can fit MLA while exhausting the shared state pool."""
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=2145, block_size=12288)
    stub.max_model_len = 1048576
    stub.max_num_running_reqs = 32
    managers = [
        SimpleNamespace(
            block_size=1536,
            mamba_cache_mode="align",
            num_speculative_blocks=0,
            kv_cache_spec=SimpleNamespace(num_prefill_checkpoint_blocks=1),
        )
        for _ in range(3)
    ]
    managers.append(SimpleNamespace(block_size=12288))  # already DCP-resolved
    stub.kv_cache_manager = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=managers))
    context = 1048573
    assert stub._bench_blocks_per_req(context + 1) == 95  # 86 attention + 9 state
    assert stub._bench_decode_point_feasible(22, 22 * context)
    assert not stub._bench_decode_point_feasible(23, 23 * context)


@pytest.mark.parametrize("context", [1, 15, 16, 17, 40])
def test_random_kda_shadow_keeps_attention_prefix_but_owns_sparse_state(context):
    stub, attention, pool, chain = _shadow_stub(cow=True)
    stub._bench_random_kda = True
    state_chain = [_FakeBlock(900)]  # a deep chain retains one current state
    kda = _FakeManager(state_chain)
    kda.kv_cache_spec = _make_mamba_spec(block_size=16, mamba_cache_mode="align")
    pool.null_block = _FakeBlock(0)
    pool.null_block.is_null = True
    stub.kv_cache_manager.coordinator.single_type_managers.append(kda)
    table, zero_ids = stub._kvwarm_register_shadow("shadow", "chain", context, 3)
    first, end = scheduler_module.recurrent_shadow_range(context, 3, 16)
    assert table[1][:first] == [0] * first
    assert len(table[1]) == end
    assert table[1][first:] == zero_ids
    assert all(block_id >= 1000 for block_id in zero_ids)
    assert 900 not in table[1]
    assert state_chain[0].ref_cnt == 1
    assert kda.cows == []
    assert pool.null_block.ref_cnt == 1
    assert table[0][: context // 16] == [b.block_id for b in chain[: context // 16]]
    assert set(table[0]).isdisjoint(zero_ids)


def test_random_kda_state_manager_resolves_specs_through_group_binding():
    """Newer vLLM managers carry kv_cache_group_id and no kv_cache_spec; the
    random-state predicate must resolve them like the state-group detection."""
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_random_kda = True
    state = _make_mamba_spec(block_size=16, mamba_cache_mode="align")
    groups = [
        SimpleNamespace(kv_cache_specs={"mla": object()}, layer_names=["mla"]),
        SimpleNamespace(kv_cache_specs={"kda": state}, layer_names=["kda"]),
    ]
    attention = SimpleNamespace(kv_cache_group_id=0, block_size=16)
    kda = SimpleNamespace(kv_cache_group_id=1, block_size=16)
    stub.kv_cache_manager = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        coordinator=SimpleNamespace(single_type_managers=[attention, kda]),
    )
    assert not stub._kvwarm_random_state_manager(attention)
    assert stub._kvwarm_random_state_manager(kda)
    assert stub._kvwarm_random_state_resolved()
    # A state manager that cannot be bound to its group must not admit random mode.
    kda.kv_cache_group_id = None
    assert not stub._kvwarm_random_state_manager(kda)
    assert not stub._kvwarm_random_state_resolved()


@pytest.mark.parametrize(
    "manager_name,base,reach,policy",
    [
        ("FullAttentionManager", None, 0, "full"),
        ("RSWAManager", "full_base", 0, "full"),
        ("SinkFullAttentionManager", "full_base", 0, "full"),
        ("SlidingWindowManager", object, 127, "window"),
        ("DFlashSlidingWindowManager", object, 127, "window"),
        ("CircularBufferManager", object, 0, "other"),
    ],
)
def test_kv_group_policy_reads_the_manager_policy_on_newer_vllm(manager_name, base, reach, policy):
    """Newer vLLM groups carry no kv_cache_spec; the policy comes from the
    group's manager class (subclasses included) and its sliding-window reach."""
    full = FullAttentionManager
    if base is None:
        manager_cls = full
    else:
        manager_cls = type(manager_name, (full if base == "full_base" else base,), {})
    group = SimpleNamespace(
        kv_cache_specs={"l0": object()},
        manager_cls=manager_cls,
        sliding_window_reach=reach,
    )
    assert scheduler_module._kv_group_policy(group) == policy


def test_random_kda_allows_hybrid_warm_chains_without_expert_parallelism(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_gate_stub(state_groups=("FullAttentionSpec", "MambaSpec"), ep=False)
    # The random-state gate counts vLLM's single-type managers, one per group.
    stub.kv_cache_manager.coordinator = SimpleNamespace(
        single_type_managers=[
            SimpleNamespace(kv_cache_spec=group.kv_cache_spec)
            for group in stub.kv_cache_manager.kv_cache_config.kv_cache_groups
        ]
    )
    stub._bench_random_kda = True
    assert stub._kvwarm_warm_eligible()
    assert stub._kvwarm_meta["skip_reason"] is None
