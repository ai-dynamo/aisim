# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_vllm_instrumented_scheduler.py at
# 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.
"""Unit tests of ``runtime/vllmbench_scheduler.py``: synthetic prompt content and the real-content KV warm-up.

Synthetic token content, eager-shape warm-up replicas, the KV warm-up gate, its plan, its stages (borrowed
shadows and native prefills), their attention-DP rounds and the points with repeated steps. The stubs and fixtures
shared by the scheduler test modules come from ``test_fpm_vllmbench_scheduler.py``, where the way these tests
work is described. They need vLLM and skip as a whole where it is not installed.
"""

from __future__ import annotations

import copy
import sys
import threading
import time
from collections import deque
from dataclasses import replace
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
    BenchmarkPoint,
    VllmBenchScheduler,
    _BenchPhase,
)

# The autouse fixture applies to the tests of this module once it is in its namespace.
from .test_fpm_vllmbench_scheduler import (
    _GPU_POINTS,
    _bare_scheduler,
    _benchmark,
    _benchmark_capacity,
    _make_decode_sweep_stub,
    _make_full_attention_group,
    _make_mamba_group,
    _make_mamba_spec,
    _make_sliding_window_group,
    _model_config,
    _pass,
    _read_reports,
    _real_scheduler,
    _request,
    _stage_pair,
    _vllm_logs_reach_caplog,  # noqa: F401
)
from .test_fpm_vllmbench_scheduler_grid import (
    _steady_injection_stub,
)

pytestmark = pytest.mark.unit


def _give_plan(stub, *, covers=lambda batch, total: True, repeats=3, max_model_len=8192) -> None:
    """The parts of a plan that a stage and an injection read. ``covers`` is the coverage the plan decided."""
    managers = getattr(getattr(stub.kv_cache_manager, "coordinator", None), "single_type_managers", [])
    stub._bench_cache = {
        "block_tokens": 16,
        "cache_block_tokens": 16,
        "lookahead_tokens": 0,
        "managers": [stub._bench_manager_block(manager) for manager in managers],
    }
    stub._bench_repeats = repeats
    stub._bench_max_model_len = max_model_len
    stub._bench_plan = SimpleNamespace(
        covers=covers,
        inputs={
            "cache": stub._bench_cache,
            "limits": {"max_model_len": max_model_len},
            "workload": {"decode_repeats": repeats},
        },
    )


def test_kvwarm_chain_that_needs_more_than_the_pool_holds_ends_the_run():
    with pytest.raises(RuntimeError, match="^content_too_shallow: one chain of the dataset holds 22 tokens"):
        _kvwarm_text_stub()._kvwarm_chain_token_ids(1, 23)


def _strategy(stub):
    return stub._kvwarm_settle_strategy(stub.experts)


def _native_stub(num_blocks, capacity_blocks, *, max_model_len=64, small_window=False):
    """A scheduler with real CPU KV-cache managers of a native layout, planned from ``capacity_blocks``."""
    groups = [_make_full_attention_group(["0"]), _make_sliding_window_group(["1"], sliding_window=512)]
    if small_window:
        groups.append(_make_sliding_window_group(["2"], sliding_window=4, block_size=4))
    config = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups)
    stub = _bare_scheduler(
        _bench_strategy="native_exact_context",
        _kvwarm_native=True,
        _bench_phase=_BenchPhase.DECODE_SWEEP,
        _bench_phases=["decode"],
        block_size=16,
        _bench_hash_block_size=16,
        cache_config=SimpleNamespace(enable_prefix_caching=False, block_size=16),
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        need_mamba_block_aligned_split=False,
        max_model_len=max_model_len,
        max_num_scheduled_tokens=10_000,
        max_num_running_reqs=64,
        num_lookahead_tokens=0,
        num_spec_tokens=0,
        num_hash_lookahead_tokens=0,
        has_mamba_layers=False,
        _bench_graph={
            "mode": "NONE",
            "prefill_mode": "NONE",
            "decode_mode": "NONE",
            "prefill_capture_sizes": [],
            "decode_capture_sizes": [],
        },
        running=[],
        finished_req_ids=set(),
        deferred_frees=deque(),
        # Read on vLLM 0.33 (CPU, XPU, enterprise images); remove once they ship 0.34.
        use_v2_model_runner=True,
        needs_kv_cache_zeroing=False,
        connector=None,
        ec_connector=None,
        sched_step_seq=0,
    )
    stub.kv_cache_manager = kv_cache_manager.KVCacheManager(
        config,
        max_model_len=max_model_len,
        scheduler_block_size=16,
        hash_block_size=16,
        max_in_flight_tokens=16,
        enable_caching=False,
    )
    stub._bench_synthetic_token_ids = lambda salt, length: [1] * length
    stub._kvwarm_chain_token_ids = lambda index, depth: [index + 1] * depth

    def finish_requests(req_ids):
        for req_id in req_ids:
            request = stub.requests.pop(req_id)
            stub.kv_cache_manager.free(request)
            if request in stub.running:
                stub.running.remove(request)

    stub._bench_finish_requests = finish_requests
    stub.planning = stub._bench_planning_blocks()
    for name in ("usable_blocks_without_watermark", "usable_blocks_with_watermark"):
        stub.planning["limits"][name] = capacity_blocks
    return stub


def _native_dispatch_stub(*, prompts=(4, 3), covers=True):
    """A ready native stage in front of its point."""
    stub, requests = _kvwarm_native_resume_stub()
    point = BenchmarkPoint(point_type="decode", benchmark_id=7, batch_size=2, total_kv_read_tokens=9)
    for request, context in zip(requests, prompts, strict=True):
        request.num_computed_tokens = context
        request.all_token_ids = list(range(context + 1))
        stub._kvwarm_chain_prompts[request.request_id] = list(range(10, 10 + context))
    _give_plan(stub)
    stub._bench_strategy = "native_exact_context"
    stub._bench_expected_points = 1
    stub._kvwarm_stage_point = point
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_plan = {stub._kvwarm_plan_key(point): 4 if covers else 0}
    stub._bench_grid = deque([point])
    stub._bench_frees_pending = lambda: False
    stub._bench_inject_fake_decode = MagicMock(return_value=SimpleNamespace(total_num_scheduled_tokens=2))
    return stub


# ---------------------------------------------------------------------------
# Synthetic-prompt randomization (salt-paired random token ids)
# ---------------------------------------------------------------------------


def _vocab_stub(vocab_size: int, dp_rank: int = 0):
    return _bare_scheduler(_bench_vocab_size=vocab_size, _fpm_dp_rank=dp_rank)


def test_synthetic_token_ids_are_salt_deterministic_and_in_vocab():
    stub = _vocab_stub(151_000)

    first = stub._bench_synthetic_token_ids("salt-a", 64)
    second = stub._bench_synthetic_token_ids("salt-a", 64)
    other = stub._bench_synthetic_token_ids("salt-b", 64)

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

    seed = stub._bench_synthetic_token_ids("pair-salt", 48)
    prompt = stub._bench_synthetic_token_ids("pair-salt", 320)

    assert prompt[:48] == seed


def test_synthetic_token_ids_decorrelate_across_dp_ranks():
    """Lockstep keeps salts identical on every attention-DP rank; the rank
    must be mixed into the seed so DEP expert routing is not fed the same
    token stream N times over."""
    rank0 = _vocab_stub(151_000, dp_rank=0)
    rank1 = _vocab_stub(151_000, dp_rank=1)

    tokens0 = rank0._bench_synthetic_token_ids("same", 64)
    tokens1 = rank1._bench_synthetic_token_ids("same", 64)

    assert tokens0 != tokens1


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
        prompt_token_ids=stub._bench_synthetic_token_ids(salt, prefix_tokens),
        sampling_params=scheduler_module.SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
        cache_salt=salt,
    )
    measuring_req = scheduler_module.Request(
        request_id="__bench_0",
        prompt_token_ids=stub._bench_synthetic_token_ids(salt, prompt_len),
        sampling_params=scheduler_module.SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
        cache_salt=salt,
    )

    seed_hashes = list(seed_req.block_hashes)
    measuring_hashes = list(measuring_req.block_hashes)
    assert len(seed_hashes) == prefix_tokens // block_size
    assert measuring_hashes[: len(seed_hashes)] == seed_hashes


def test_kvwarm_point_need_is_one_plus_repeats():
    # Admission writes at the injected length, then one steady write per
    # repeated step. The figure does not depend on the point, because every
    # real-KV point runs the repeats.
    assert [_bare_scheduler(_bench_repeats=repeats)._kvwarm_point_need() for repeats in (1, 3, 5)] == [2, 4, 6]


def test_kvwarm_covers_requires_ready_chains_deep_enough():
    stub = _bare_scheduler()
    stub._kvwarm_plan = {2: 100}
    stub._kvwarm_building = False
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_chain_ids = ["c0", "c1"]
    stub._kvwarm_chain_prompts = {"c0": [1] * 50, "c1": [1] * 50}
    point = SimpleNamespace(batch_size=2, total_kv_read_tokens=10_000)
    # injected + need (1 + default repeats 3) must fit inside every chain's
    # prompt depth.
    assert stub._kvwarm_covers(point, [46, 46])
    assert not stub._kvwarm_covers(point, [47, 46])
    # A fleet still under construction never covers.
    stub._kvwarm_building = True
    assert not stub._kvwarm_covers(point, [10, 10])
    stub._kvwarm_building = False
    # Fewer live chains than the point's batch never covers.
    wide = SimpleNamespace(batch_size=3, total_kv_read_tokens=10_000)
    assert not stub._kvwarm_covers(wide, [10, 10, 10])


def _kvwarm_text_stub():
    stub = _bare_scheduler(_kvwarm_texts=["alpha", "bravo", "charlie", "delta"])
    stub._kvwarm_tok = SimpleNamespace(encode=lambda text, add_special_tokens=False: [ord(c) for c in text])
    return stub


def test_kvwarm_chain_tokens_are_deterministic_and_extend_monotonically():
    first = VllmBenchScheduler._kvwarm_chain_token_ids(_kvwarm_text_stub(), 1, 6)
    again = VllmBenchScheduler._kvwarm_chain_token_ids(_kvwarm_text_stub(), 1, 6)
    assert first == again and len(first) >= 6
    # Deepening the same chain only extends: the shallow draw stays a strict
    # prefix (prefix-cache generational extension depends on this).
    stub = _kvwarm_text_stub()
    shallow = stub._kvwarm_chain_token_ids(2, 4)
    deep = stub._kvwarm_chain_token_ids(2, 12)
    assert deep[: len(shallow)] == shallow
    other = VllmBenchScheduler._kvwarm_chain_token_ids(_kvwarm_text_stub(), 3, 6)
    assert other != first


def test_kvwarm_chain_content_depends_on_the_rank_and_the_seed_and_on_nothing_that_ran_before():
    def tokens(rank=0, seed="0", before=()):
        stub = _kvwarm_text_stub()
        stub._fpm_dp_rank, stub._bench_content_seed = rank, seed
        for chain, depth in before:
            stub._kvwarm_chain_token_ids(chain, depth)
        return stub._kvwarm_chain_token_ids(1, 20)

    reference = tokens()
    assert tokens(before=[(3, 6), (1, 7), (2, 22)]) == reference
    assert tokens(rank=1) != reference
    assert tokens(seed="1") != reference


def test_synthetic_content_chain_mode_routes_through_kvwarm_chains():
    stub = _vocab_stub(1_000)
    stub._bench_content_source = "dataset_text"
    seen = []
    stub._kvwarm_chain_token_ids = lambda idx, depth: seen.append((idx, depth)) or [7] * depth
    out = stub._bench_synthetic_token_ids("salt", 9)
    assert out == [7] * 9
    ((idx, depth),) = seen
    # Derived chain indices stay clear of the grid's own chain range and are
    # deterministic per seed.
    assert depth == 9 and 20_000_000 <= idx < 21_000_000
    stub._bench_synthetic_token_ids("salt", 9)
    assert seen[1] == (idx, 9)


@pytest.mark.parametrize("injected", [0, 1])
def test_global_warmup_records_completion_without_claiming_configured_steps(injected):
    stub = _bare_scheduler(_bench_phases=["prefill"], _bench_cleanup_requests=MagicMock())
    stub._bench_config = SimpleNamespace(request={"measurement": {"warmup_iterations": 5}})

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


# ---------------------------------------------------------------------------
# KV warm-up lifecycle hardening (review follow-ups)
# ---------------------------------------------------------------------------


def _kvwarm_gate_stub(*, state_groups=(), experts=True, prefix=True, decode_context="auto"):
    stub = _bare_scheduler(cache_config=SimpleNamespace(enable_prefix_caching=prefix), experts=experts)
    stub._bench_config = SimpleNamespace(
        request={"workload": {"phases": ["decode"]}, "state": {"decode_context": decode_context}}
    )
    groups = [SimpleNamespace(kv_cache_spec=type(name, (), {})()) for name in state_groups]
    stub.kv_cache_manager = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        # The random-state gate counts vLLM's single-type managers, one per group.
        coordinator=SimpleNamespace(
            single_type_managers=[SimpleNamespace(kv_cache_spec=group.kv_cache_spec) for group in groups]
        ),
    )
    return stub


def _kvwarm_native_gate_stub(*, experts=True, prefix=False, decode_context="auto"):
    stub = _kvwarm_gate_stub(experts=experts, prefix=prefix, decode_context=decode_context)
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups = [
        _make_full_attention_group(["0"]),
        _make_sliding_window_group(["1"], sliding_window=512),
        _make_sliding_window_group(["2"], sliding_window=4, block_size=4),
    ]
    return stub


def test_kvwarm_sliding_window_uses_native_prefills_with_and_without_prefix_cache():
    for prefix in (False, True):
        assert _strategy(_kvwarm_native_gate_stub(prefix=prefix)) == ("native_exact_context", None)


def test_kvwarm_native_skips_dense_attention_only_layouts():
    # Dense attention-only models are content-insensitive: synthetic KV is
    # correct by construction, so native prefill would add cost and no fidelity.
    assert _strategy(_kvwarm_native_gate_stub(experts=False)) == ("none", "dense_model_content_insensitive")


def test_kvwarm_a_request_for_synthetic_contexts_or_without_decode_warms_nothing():
    assert _strategy(_kvwarm_native_gate_stub(decode_context="synthetic")) == ("none", "flag_off")
    prefill = _kvwarm_native_gate_stub()
    prefill._bench_config.request["workload"]["phases"] = ["prefill"]
    assert _strategy(prefill) == ("none", None)


def _with_state_group(stub):
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups.append(
        SimpleNamespace(kv_cache_spec=type("MambaSpec", (), {})())
    )
    return stub


@pytest.mark.parametrize("experts", [True, False])
def test_kvwarm_native_admits_recurrent_state_layouts(experts):
    stub = _with_state_group(_kvwarm_native_gate_stub(experts=experts))

    assert _strategy(stub) == ("native_exact_context", None)


def test_kvwarm_native_admits_full_attention_plus_state_without_windows():
    # GLM-5.3-Flash / Qwen3-Next shape: full (or MLA) attention + KDA/Mamba state.
    stub = _kvwarm_gate_stub(prefix=False)
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups = [
        _make_full_attention_group(["0"]),
        SimpleNamespace(kv_cache_spec=type("MambaSpec", (), {})()),
    ]

    assert _strategy(stub) == ("native_exact_context", None)


def test_kvwarm_random_kda_keeps_shared_chain_for_state_layouts():
    stub = _kvwarm_gate_stub(state_groups=("FullAttentionSpec", "MambaSpec"))
    assert _strategy(stub)[0] != "shared_chains"
    stub._bench_random_kda = True

    assert _strategy(stub) == ("shared_chains", None)
    # A state manager that the random-state path does not recognize would share chain blocks.
    stub.kv_cache_manager.coordinator.single_type_managers.pop()
    assert _strategy(stub) == ("none", "random_state_manager_unresolved")


def test_kvwarm_native_wins_over_hybrid_live_state():
    stub = _with_state_group(_kvwarm_native_gate_stub(prefix=True))
    stub._bench_hybrid_live_state = True

    assert _strategy(stub) == ("native_exact_context", None)


@pytest.fixture(scope="module")
def tiny_moe_config(tmp_path_factory):
    """A model with expert layers that says so in its text config alone, as the config of a multimodal model does."""
    folder = tmp_path_factory.mktemp("tiny-moe-text-config")
    config = _model_config(folder)
    config.hf_text_config = copy.copy(config.hf_text_config)
    config.hf_text_config.n_routed_experts = 8
    assert not hasattr(config.hf_config, "n_routed_experts")
    return config


@pytest.mark.parametrize(
    ("recurrent_state", "strategy", "initialization", "live"),
    [
        ("native", None, "unchanged", False),
        # Native warm-up computes each state, so the option has no use there, and the record must not claim it.
        ("hybrid_live", None, "unchanged", False),
        ("hybrid_live", "shared_chains", "hybrid_live", True),
        ("hybrid_live", "none", "unchanged", False),
    ],
    ids=["native", "unused_with_native_warmup", "used_with_shared_chains", "unused_without_warmup"],
)
def test_the_facts_say_which_recurrent_states_took_effect(
    tiny_moe_config, tmp_path, caplog, monkeypatch, recurrent_state, strategy, initialization, live
):
    if strategy is not None:
        monkeypatch.setattr(VllmBenchScheduler, "_kvwarm_settle_strategy", lambda self, experts: (strategy, None))
    request = _request(
        tmp_path,
        phases=["decode"],
        points=_GPU_POINTS,
        experts=True,
        engine={"options": {"vllm": {"recurrent_state": recurrent_state}}},
    )
    groups = [_make_full_attention_group(["layer"]), _make_mamba_group(["state"])]

    with caplog.at_level("INFO"):
        scheduler = _real_scheduler(tiny_moe_config, tmp_path, benchmark=_benchmark(tmp_path, request), groups=groups)

    engine = _read_reports(scheduler).facts[0]["engine"]
    assert engine["recurrent_state"]["initialization"] == initialization
    assert scheduler._bench_hybrid_live_state is live
    assert ("hybrid_live is unused" in caplog.text) is (recurrent_state == "hybrid_live" and not live)
    # Experts are found in the text config, state layers in the layout.
    assert (engine["model"]["has_expert_layers"], engine["model"]["has_state_layers"]) == (True, True)
    if strategy is None:
        assert scheduler._bench_strategy == "native_exact_context"
    scheduler._bench_deactivate()


def test_kvwarm_native_rejects_unsupported_spec_with_state():
    stub = _with_state_group(_kvwarm_native_gate_stub(prefix=True))
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups.append(
        SimpleNamespace(kv_cache_spec=type("ChunkedLocalAttentionSpec", (), {})())
    )

    assert _strategy(stub) == ("none", "hybrid_state_layers_unsupported")
    # The live state of a chain serves such a layout.
    stub._bench_hybrid_live_state = True
    assert _strategy(stub) == ("shared_chains", None)


def test_kvwarm_native_stage_prefills_exact_heterogeneous_contexts():
    contexts = (513, 512)  # Admission lengths (ctx - 1) of contexts 514 and 513.
    stub = _bare_scheduler()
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


@pytest.mark.parametrize("fail_first_warmup", [False, True])
def test_kvwarm_native_stages_follow_each_execution_of_the_plan(tmp_path, fail_first_warmup):
    """Two ranks with different pools plan from the smaller one and build the same stages, one for each execution:
    a replica and the point at its coordinates have prefills of their own."""
    points = {
        "schema_version": 1,
        "prefill": [],
        "decode": [
            {"batch_size": batch, "total_kv_read_tokens": context}
            for batch, context in ((1, 2), (2, 9), (1, 7), (20, 40), (2, 33))
        ],
    }
    asked = _request(tmp_path, phases=["decode"], points=points, experts=True)
    histories = []
    for num_blocks in (64, 96):
        stub = _native_stub(num_blocks, capacity_blocks=63, small_window=True)
        stub._bench_config = SimpleNamespace(request=asked, deadline=float("inf"))
        stub._bench_take_plan(stub._bench_plan_points(stub.planning))
        sync = stub._bench_synchronizer = MagicMock()
        sync.stage_round.side_effect = lambda seq, batch, phase, ok: SimpleNamespace(all_done=phase == "done", ok=ok)
        sync.synchronize_boundary.return_value = False
        stub._bench_inject_fake_decode = MagicMock(side_effect=AssertionError("a covered point fell back"))

        def add_request(request, stub=stub):
            stub.requests[request.request_id] = request
            stub.running.append(request)

        stub.add_request = add_request
        grid = list(stub._bench_grid)
        assert [(p.batch_size, p.total_kv_read_tokens, p.benchmark_id) for p in grid] == [
            (1, 2, 6),
            (2, 9, 7),  # The eager replicas, from the smallest batch and context up.
            (2, 33, 1),
            (2, 9, 2),
            (1, 7, 3),
            (1, 2, 4),
            (20, 40, 8),
            (20, 40, 5),  # Neither replica nor point fits the repeated native writes.
        ]
        assert len(stub._kvwarm_plan) == len(grid)
        seen_requests, seen_salts, history = set(), set(), []
        for index, point in enumerate(grid):
            if point.batch_size == 20:
                assert not stub._kvwarm_plan_covers(point)
                assert not stub._kvwarm_step_busy()
                assert stub._bench_grid.popleft() is point
                continue
            assert stub._bench_step() is None
            assert stub._kvwarm_building, "a covered point must start a native stage"
            injected = stub._bench_injected_lengths(point)
            requests = [stub.requests[req_id] for req_id in stub._kvwarm_chain_ids]
            assert [len(request.prompt_token_ids) for request in requests] == injected
            req_ids = {request.request_id for request in requests}
            salts = {request.cache_salt for request in requests}
            assert seen_requests.isdisjoint(req_ids) and seen_salts.isdisjoint(salts)
            seen_requests |= req_ids
            seen_salts |= salts
            for request, length in zip(requests, injected, strict=True):
                assert stub.kv_cache_manager.allocate_slots(request, length) is not None
                request.num_computed_tokens = length
                request.append_output_token_ids(7)
                request.status = RequestStatus.RUNNING
            if fail_first_warmup and index == 0:
                # A failed replica must not demote the later measured execution at identical coordinates.
                requests[0].num_computed_tokens += 1
                assert stub._bench_step() is None
                assert not stub._kvwarm_plan_covers(point)
                assert stub._kvwarm_plan_covers(grid[5])
                assert stub._bench_grid.popleft() is point
                continue
            assert stub._bench_step() is None  # Park and settle the real prefill.
            assert not stub._kvwarm_building
            output = stub._bench_step()
            assert output is not None
            assert output.scheduled_new_reqs == []
            assert output.scheduled_cached_reqs.num_computed_tokens == injected
            assert set(output.scheduled_cached_reqs.req_ids) == req_ids
            assert stub._bench_current_point.sample_reasons[-1] == "kvwarm_real_kv"
            history.append((point.benchmark_id, injected))
            # Advance native state before retiring it: an independent repetition
            # must receive fresh prefills, never these already-advanced requests.
            for request in requests:
                request.num_computed_tokens += 1
                request.append_output_token_ids(7)
            stub._bench_cleanup_requests()
            stub._bench_close_point()
        assert not stub.requests
        assert stub.kv_cache_manager.block_pool.get_num_free_blocks() == num_blocks - 1
        assert stub._kvwarm_meta["points_fake_fallback"] == 0
        histories.append((history, sync.stage_round.call_args_list, stub._kvwarm_plan))
    assert histories[0] == histories[1]


def _kvwarm_native_resume_stub():
    stub = _bare_scheduler()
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
    point = BenchmarkPoint(point_type="decode", benchmark_id=1, batch_size=2, total_kv_read_tokens=9)
    next_point = replace(point, benchmark_id=2, total_kv_read_tokens=5)
    stub = _bare_scheduler(
        _kvwarm_native=True,
        _bench_grid=deque([point, next_point]),
        kv_cache_manager=SimpleNamespace(),
        _kvwarm_stage_point=point,
        _kvwarm_stage_batch=2,
        _kvwarm_building=True,
        _kvwarm_stage_t0=time.monotonic(),
        _kvwarm_chain_ids=["chain-a", "chain-b"],
        _kvwarm_chain_prompts={"chain-a": [1] * 4, "chain-b": [2] * 3},
        _kvwarm_native_pool_shortfall=MagicMock(return_value=0),
        _bench_frees_pending=lambda: False,
        _bench_finish_requests=MagicMock(),
    )
    _give_plan(stub)
    stub._kvwarm_plan = {stub._kvwarm_plan_key(point): 4, stub._kvwarm_plan_key(next_point): 2}
    stub.requests = {
        req_id: SimpleNamespace(request_id=req_id, num_computed_tokens=len(tokens), num_output_placeholders=1)
        for req_id, tokens in stub._kvwarm_chain_prompts.items()
    }
    stub.running = list(stub.requests.values())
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
    assert stub._kvwarm_meta["stages"][0]["failed"]
    assert stub._kvwarm_meta["stages"][0]["benchmark_id"] == point.benchmark_id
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
    stub = _bare_scheduler(_kvwarm_chain_ids=["chain"], _kvwarm_chain_prompts={"chain": [1] * 40})
    group = SimpleNamespace(
        block_size=16,
        req_to_blocks={"chain": [SimpleNamespace(is_null=True)] * 20 + [SimpleNamespace(is_null=False)] * 2},
    )
    stub.kv_cache_manager = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
        coordinator=SimpleNamespace(single_type_managers=[group]),
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 0),
    )
    # 40 tokens, the admission token and seven steps end in block 3 of 16 tokens; two blocks are resident.
    _give_plan(stub, repeats=7)

    assert stub._kvwarm_native_pool_shortfall() == 1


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
    stub = _native_dispatch_stub()

    output = stub._bench_step_decode()

    assert output.scheduled_new_reqs == []
    assert output.scheduled_cached_reqs.num_computed_tokens == [4, 3]
    assert stub._bench_admission_kv_tokens == 7
    assert stub._bench_expected_passes == 4  # Discard admission, measure three steps.
    assert stub._bench_current_point.sample_reasons == ["kvwarm_real_kv"]
    assert stub._kvwarm_meta["points_real_kv"] == 1
    # The stage prompts are the injected input. The admission token is a
    # sampled continuation, which prompt evidence does not cover.
    assert stub._bench_prompt_evidence == scheduler_module.bench_record.prompt_evidence(
        [[10, 11, 12, 13], [10, 11, 12]]
    )


def test_kvwarm_capacity_fallback_is_stamped_as_a_fallback():
    # The planner gave the point no depth: the run warms contexts, and this one is synthetic.
    stub = _native_dispatch_stub(covers=False)
    stub._kvwarm_chain_ids = []
    stub._kvwarm_stage_batch = None

    assert stub._bench_step_decode() is not None

    stub._bench_inject_fake_decode.assert_called_once_with([4, 3])
    assert stub._bench_current_point.sample_reasons == ["kvwarm_fake_fallback"]
    assert stub._kvwarm_meta["points_fake_fallback"] == 1
    assert stub._kvwarm_meta["points_gate_skipped"] == 0


@pytest.mark.parametrize("context,repeats", [(124, 3), (125, 2), (126, 1)])
def test_kvwarm_native_dp_dispatch_caps_repeats_by_negotiated_model_length(context, repeats):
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
        _give_plan(stub, max_model_len=negotiated.max_model_len)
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
            stub._bench_current_passes.append(({}, None))
        else:
            pytest.fail("decode point did not reach result collection")
        dispatches.append(forwards)

    expected = [[context - 1 + step] * point.batch_size for step in range(1 + repeats)]
    assert dispatches == [expected, expected]


def test_kvwarm_native_capacity_fallback_saves_available_steady_samples(tmp_path):
    """The pool holds two of three repeats: the point is saved with the passes that ran, once its deadline is over."""
    points = {"schema_version": 1, "prefill": [], "decode": [{"batch_size": 1, "total_kv_read_tokens": 14}]}
    request = _request(tmp_path, phases=["decode"], points=points, experts=True)
    stub = _native_stub(num_blocks=3, capacity_blocks=2, max_model_len=128)  # one of the three is the null block
    stub._bench_config = SimpleNamespace(request=request, deadline=float("inf"))
    stub._bench_repeat_threshold = 0
    stub._bench_take_plan(stub._bench_plan_points(stub.planning))
    # The replica of the shape would run the same steps first.
    stub._bench_grid.popleft()
    (point,) = stub._bench_grid
    assert not stub._kvwarm_plan_covers(point)

    # Real CPU allocator and request bookkeeping; only worker outputs are
    # supplied here. The final repeat crosses the 16-token block boundary.
    for index, context in enumerate((13, 14, 15)):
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
        stub._bench_current_passes.append(
            (_pass(num_decode=1, context=context, index=index, start=1.0 + 0.01 * index, steady=index > 0), None)
        )

    assert stub._bench_expected_passes == 4
    assert stub.kv_cache_manager.block_pool.get_num_free_blocks() == 0
    assert stub._bench_step_decode() is None
    assert stub.reported == []
    stub._bench_point_deadline = time.monotonic() - 1
    assert stub._bench_step_decode() is None
    ((kind, payload),) = stub.reported
    assert (kind, payload["state_method"]) == ("measured", "fake_fallback")
    record = payload["rank_fpms"][0]
    assert (record["estimate"]["method"], record["estimate"]["sample_indices"]) == ("upper_median", [1, 2])
    assert record["vllm"]["planned_samples"] == 4
    assert stub._bench_active_req_ids == set()
    assert stub.requests == {}
    assert stub.kv_cache_manager.block_pool.get_num_free_blocks() == 2


def test_kvwarm_gate_rejects_state_layers_outside_native_layouts():
    # A chunked-local group keeps this hybrid off the native path, and shared
    # chains cannot supply its recurrent state without random or live-state mode.
    stub = _kvwarm_gate_stub(state_groups=("ChunkedLocalAttentionSpec", "MambaSpec"))
    assert _strategy(stub) == ("none", "hybrid_state_layers_unsupported")


def test_kvwarm_gate_admits_pure_attention_moe():
    assert _strategy(_kvwarm_gate_stub(state_groups=("FullAttentionSpec",))) == ("shared_chains", None)


@pytest.mark.parametrize(
    "experts,prefix,reason",
    [(False, True, "dense_model_content_insensitive"), (True, False, "prefix_caching_disabled")],
)
def test_kvwarm_shared_chains_keep_content_and_prefix_requirements(experts, prefix, reason):
    stub = _kvwarm_gate_stub(state_groups=("FullAttentionSpec",), experts=experts, prefix=prefix)
    assert _strategy(stub) == ("none", reason)


def test_kvwarm_release_heavy_state_drops_benchmark_only_memory():
    stub = _bare_scheduler(_kvwarm_texts=["x"] * 10, _kvwarm_tok=object(), _kvwarm_token_cache={1: ([1, 2], 0, [0])})
    stub._kvwarm_release_heavy_state()
    assert (stub._kvwarm_texts, stub._kvwarm_tok, stub._kvwarm_token_cache) == (None, None, {})


def test_kvwarm_partial_chain_loss_fails_the_stage():
    stub = _bare_scheduler()
    stub._kvwarm_chain_ids = ["chain-a", "chain-b"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 8, "chain-b": [1] * 8}
    stub.requests = {"chain-b": SimpleNamespace(request_id="chain-b", num_computed_tokens=2)}
    stub.running = []
    stub._kvwarm_plan = {4: 64}
    stub._kvwarm_stage_batch = 4
    stub._kvwarm_building = True
    stub._bench_synchronizer = None
    meta = {"stages": []}
    stub._kvwarm_meta = meta
    stub._kvwarm_shed_chains = MagicMock()

    assert stub._kvwarm_monitor_build() is True
    assert stub._kvwarm_plan[4] == 0
    stub._kvwarm_shed_chains.assert_called_once_with()
    assert meta["stages"] == [{"batch": 4, "failed": True, "vanished": 1}]


@pytest.mark.parametrize("ctx", [12, 13, 14, 15])
def test_the_planned_depth_covers_the_blocks_a_borrowing_request_takes(tiny_moe_config, tmp_path, ctx):
    """The grid plans the depth of a chain, and the scheduler checks tokens and blocks when it borrows one. They must
    reserve the same span for every point, also where the depth lands on a block boundary: a chain that is one block
    short would end the run in the middle."""
    points = {"schema_version": 1, "prefill": [], "decode": [{"batch_size": 1, "total_kv_read_tokens": ctx + 1}]}
    request = _request(tmp_path, phases=["decode"], points=points, experts=True)
    scheduler = _real_scheduler(tiny_moe_config, tmp_path, benchmark=_benchmark(tmp_path, request))
    plan = scheduler._bench_plan_points(scheduler._bench_planning_blocks())
    scheduler._bench_deactivate()
    depth = plan.depth(1, ctx + 1)
    assert plan.inputs["warmup"]["strategy"] == "shared_chains" and plan.covers(1, ctx + 1)

    stub, mgr, _, chain = _shadow_stub()
    mgr.req_to_blocks["chain"] = chain[: -(-depth // 16)]
    stub._kvwarm_plan = {1: depth}
    stub._kvwarm_stage_batch = 1
    stub._kvwarm_chain_ids = ["chain"]
    stub._kvwarm_chain_prompts = {"chain": [1] * depth}

    # The point is admitted one token short of its context.
    assert stub._kvwarm_covers(BenchmarkPoint("decode", 1, 1, 0, ctx + 1), [ctx])
    table, _ = stub._kvwarm_register_shadow("shadow", "chain", ctx, 3)
    assert len(table[0]) == -(-(ctx + 1 + 3) // 16)


def test_kvwarm_shadow_block_check_rejects_a_single_steady_step_margin():
    """A plan with the margin of one steady step would build a 16-token chain
    (one block) for a rung whose deepest point is admitted at 13 tokens; a
    shadow that runs the default three steady steps writes positions 13..16,
    and position 16 needs a second block the chain never held."""
    stub, mgr, pool, chain = _shadow_stub(cow=False)
    mgr.req_to_blocks["chain"] = chain[:1]
    with pytest.raises(RuntimeError, match="too shallow"):
        stub._kvwarm_register_shadow("shadow", "chain", 13, 3)


def _fenced_frees(*, pending: bool) -> deque:
    """``Scheduler.deferred_frees`` shape: ``(fence_seq, blocks)`` entries
    that ``update_from_output`` drains once the fenced step is processed."""
    return deque([(3, [])]) if pending else deque()


def _kvwarm_busy_stub(point: BenchmarkPoint, *, chains=("chain-a",)):
    stub = _bare_scheduler()
    stub._kvwarm_plan = {4: 64, 2: 64}
    stub.kv_cache_manager = SimpleNamespace()
    _give_plan(stub)
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_grid = deque([point])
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
    stub._bench_config.deadline = 0.0  # already elapsed
    stub._kvwarm_shed_chains = MagicMock()  # parked chains: freed at once
    assert stub._kvwarm_step_busy() is False
    stub._kvwarm_shed_chains.assert_called_once_with()
    stub._kvwarm_start_stage.assert_not_called()


def test_kvwarm_step_busy_yields_one_idle_step_while_shed_blocks_are_fenced():
    """A shed whose blocks are still behind the deferred-free fence hands the
    step to the real scheduler (True) so the in-flight output can drain them;
    the fake-fallback point proceeds (False) once the fence is clear."""
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=4096, batch_size=4)
    stub = _kvwarm_busy_stub(point)
    stub._kvwarm_plan_covers = lambda pt: False  # fake-fallback point

    assert stub._kvwarm_step_busy() is True
    stub._kvwarm_shed_chains.assert_called_once_with()
    stub._kvwarm_start_stage.assert_not_called()

    stub.deferred_frees.clear()  # update_from_output drained the fence
    assert stub._kvwarm_step_busy() is False
    stub._kvwarm_shed_chains.assert_called_once_with()


def test_kvwarm_stage_switch_waits_for_fenced_frees_before_building():
    """Switching rungs sheds the old fleet; the next fleet is launched only
    once the old fleet's blocks have actually returned to the pool."""
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=64, batch_size=2)
    stub = _kvwarm_busy_stub(point)
    stub._kvwarm_plan_covers = lambda pt: True
    stub._kvwarm_stage_batch = 4

    assert stub._kvwarm_step_busy() is True
    stub._kvwarm_start_stage.assert_not_called()

    stub.deferred_frees.clear()
    assert stub._kvwarm_step_busy() is True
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
    stub = _bare_scheduler()
    chain = [_FakeBlock(i) for i in range(10)]  # 160 tokens
    mgr = _FakeManager(chain, cow=cow)
    pool = _FakePool()
    manager = SimpleNamespace(
        block_pool=pool,
        coordinator=SimpleNamespace(single_type_managers=[mgr]),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
    )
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
    table, zero_ids = stub._kvwarm_register_shadow("shadow", "chain", 40, 3)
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
    table, zero_ids = stub._kvwarm_register_shadow("shadow", "chain", 47, 3)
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
        stub._kvwarm_register_shadow("shadow", "chain", 40, 3)
    assert pool.touched == []
    assert all(b.ref_cnt == 1 for b in chain)
    assert "shadow" not in mgr.req_to_blocks


def test_kvwarm_shadow_pool_shortfall_matches_tail_arithmetic():
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    _give_plan(stub)
    pool.get_num_free_blocks = lambda: 3
    # ctx=40 -> writes 40..43 need block 2 only (1 fresh); ctx=47 -> writes
    # 47..50 span blocks 2 and 3 (2 fresh): 3 fresh blocks in total.
    assert stub._kvwarm_shadow_pool_shortfall([40, 47], 3) == 0
    pool.get_num_free_blocks = lambda: 2
    assert stub._kvwarm_shadow_pool_shortfall([40, 47], 3) == 1


def test_kvwarm_shadow_registration_keeps_positional_table_for_sliding_window():
    """An admission cap bounds resident blocks, not the positional table: a
    sliding-window group keeps absolute positions (null placeholders included),
    so the shadow at ctx=152 forks table index 9, never the last ``cap`` entries."""
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    mgr.max_admission_blocks_per_request = 4
    mgr.kv_cache_spec = SimpleNamespace(participates_in_prefix_caching=True)
    table, zero_ids = stub._kvwarm_register_shadow("shadow", "chain", 152, 3)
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
    _give_plan(stub)
    assert scheduler_module.bench_grid.blocks_per_request(stub._bench_cache, 152, admission_cap=True) == 1
    table, zero_ids = stub._kvwarm_register_shadow("shadow", "chain", 152, 3)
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
    stub = _bare_scheduler()
    chain = [_FakeBlock(i) for i in range(10)]
    mgr = MambaManager(chain, cow=True)
    pool = _FakePool()
    pool.get_num_free_blocks = lambda: 1000
    stub.kv_cache_manager = SimpleNamespace(
        block_pool=pool,
        coordinator=SimpleNamespace(single_type_managers=[mgr]),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
    )
    stub.cache_config = SimpleNamespace(block_size=16)
    stub._bench_hybrid_live_state = True
    stub._bench_random_kda = False
    _give_plan(stub)
    table, zero_ids = stub._kvwarm_register_shadow("shadow", "chain", 32, 3)
    assert table == ([0, 1000, 1001],)
    assert mgr.cows == [(9, 1000), (9, 1001)]
    assert zero_ids == []
    assert mgr.num_cached_block["shadow"] == 1
    # the per-context reserve and the pool-shortfall mirror agree on the span
    assert scheduler_module.bench_grid.shadow_tail_blocks(stub._bench_cache, 32, 3) == 2
    assert stub._kvwarm_shadow_pool_shortfall([32], 3) == 0


class KpoolTailManager(_FakeManager):
    """Matches the circular-table predicate (admission cap, spec excluded from
    prefix caching); its ``SimpleNamespace`` spec is not a Mamba spec, so the
    live-state predicate does not match."""


def test_kvwarm_live_state_keeps_circular_kpool_geometry():
    """With live-state on, the k-pool tail (one circular block, admission cap 1,
    excluded from prefix caching) must keep its ring geometry: fork the single
    block, never walk ``recurrent_shadow_range`` positions (65 entries at ctx 255)."""
    stub = _bare_scheduler()
    chain = [_FakeBlock(0)]
    mgr = KpoolTailManager(chain, cow=True)
    mgr.block_size = 4
    mgr.max_admission_blocks_per_request = 1
    mgr.kv_cache_spec = SimpleNamespace(participates_in_prefix_caching=False)
    pool = _FakePool()
    pool.get_num_free_blocks = lambda: 1000
    stub.kv_cache_manager = SimpleNamespace(
        block_pool=pool,
        coordinator=SimpleNamespace(single_type_managers=[mgr]),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
    )
    stub.cache_config = SimpleNamespace(block_size=16)
    stub._bench_hybrid_live_state = True
    stub._bench_random_kda = False
    _give_plan(stub)
    table, zero_ids = stub._kvwarm_register_shadow("shadow", "chain", 255, 3)
    assert table == ([1000],)
    assert mgr.cows == [(0, 1000)]
    assert zero_ids == []
    assert scheduler_module.bench_grid.shadow_tail_blocks(stub._bench_cache, 255, 3) == 1
    assert stub._kvwarm_shadow_pool_shortfall([255], 3) == 0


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
    _give_plan(stub)
    table, zero_ids = stub._kvwarm_register_shadow("shadow", "chain", 64, 2)
    assert table == ([1000],)
    assert mgr.cows == [(0, 1000)]
    assert zero_ids == []
    assert stub._kvwarm_circular_table_manager(mgr)
    assert scheduler_module.bench_grid.shadow_tail_blocks(stub._bench_cache, 64, 2) == 1
    assert scheduler_module.bench_grid.blocks_per_request(stub._bench_cache, 152, admission_cap=True) == 1


def test_kvwarm_recognizes_a_circular_buffer_manager_by_its_class_before_its_spec():
    """vLLM 0.34's ``CircularBufferManager`` carries a spec and no admission cap. Read by the cap, it would
    pass for a positional table, and a 64-token context would ask its one-block chain for several blocks.

    The check is the one of ai-dynamo/dynamo pull request 20187.
    """
    stub = _bare_scheduler()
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
    _give_plan(stub)
    table, zero_ids = stub._kvwarm_register_shadow("shadow", "chain", 40, 3)
    assert table == ([0, 1, 1000],)
    assert mgr.cows == [(2, 1000)]
    assert zero_ids == []
    assert scheduler_module.bench_grid.shadow_tail_blocks(stub._bench_cache, 40, 3) == 1


def test_kvwarm_shadow_registration_rejects_too_shallow_chain():
    stub, mgr, pool, chain = _shadow_stub()
    with pytest.raises(RuntimeError, match="too shallow"):
        stub._kvwarm_register_shadow("shadow", "chain", 158, 3)


def test_kvwarm_chain_parks_only_after_in_flight_tokens_drain():
    stub = _bare_scheduler()
    chain = SimpleNamespace(request_id="chain-a", num_computed_tokens=8, num_output_placeholders=1)
    stub._kvwarm_chain_ids = ["chain-a"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 8}
    stub.requests = {"chain-a": chain}
    stub.running = [chain]
    stub._kvwarm_building = True
    stub._kvwarm_stage_batch = 1
    stub._bench_synchronizer = None
    stub._kvwarm_stage_t0 = 0.0
    # In flight: parked at once (no new steps get scheduled) but the stage
    # stays pending until the in-flight token lands.
    assert stub._kvwarm_monitor_build() is True
    assert stub.running == []
    assert stub._kvwarm_building is True
    # Drained: the stage completes.
    chain.num_output_placeholders = 0
    assert stub._kvwarm_monitor_build() is True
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
    stub._kvwarm_meta = meta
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

    assert stub._kvwarm_step_busy() is True
    assert stub._kvwarm_building is False
    assert stub._kvwarm_stage_local[:2] == (4, True)
    assert meta["stages"] == []
    assert stub._kvwarm_step_busy() is True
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
    assert stub._kvwarm_step_busy() is False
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

    assert stub._kvwarm_step_busy() is True
    assert stub._kvwarm_step_busy() is True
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

    assert stub._kvwarm_step_busy() is True  # 1: done ok, peers pending
    assert stub._kvwarm_step_busy() is True  # 2: the group says no
    assert stub._kvwarm_plan[4] == 0
    stub._kvwarm_shed_chains.assert_called_once_with()
    (entry,) = meta["stages"]
    assert entry["batch"] == 4 and entry["failed"] is True
    assert entry["group_fallback"] is True
    # The rung's points now take fake injection: the shed blocks drain behind
    # the fence first, then the fake path proceeds; each step still rounds.
    sync.stage_round.side_effect = _round_views((False, None), (False, None))
    assert stub._kvwarm_step_busy() is True  # 3: fence
    stub.deferred_frees.clear()
    assert stub._kvwarm_step_busy() is False  # 4: fake path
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

    assert stub._kvwarm_step_busy() is True
    # Survivors are released at once, but the plan waits for the group; the
    # status still names the rung the fleet was built for.
    stub._kvwarm_shed_chains.assert_called_once_with()
    assert stub._kvwarm_stage_local[:2] == (4, False)
    assert sync.stage_round.call_args_list == [call(1, 4, "done", False)]
    assert stub._kvwarm_plan[4] == 128 and meta["stages"] == []
    assert stub._kvwarm_step_busy() is True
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

    assert stub._kvwarm_step_busy() is True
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
    stub._bench_config.deadline = 0.0  # soft timeout elapsed
    sync = stub._bench_synchronizer
    sync.stage_round.side_effect = _round_views((True, False))

    assert stub._kvwarm_step_busy() is True
    assert sync.stage_round.call_args_list == [call(1, 4, "done", False)]
    assert meta["stages"] == [{"batch": 4, "failed": True, "soft_timeout": True, "group_fallback": True}]
    stub._kvwarm_start_stage.assert_not_called()


def test_kvwarm_stage_settles_locally_without_a_synchronizer():
    stub, meta = _kvwarm_group_stage_stub()
    stub._bench_synchronizer = None
    stub._kvwarm_stage_shadow_shortfall = MagicMock()

    assert stub._kvwarm_step_busy() is True
    assert stub._kvwarm_stage_local is None
    assert [entry["batch"] for entry in meta["stages"]] == [4]
    stub._kvwarm_stage_shadow_shortfall.assert_not_called()
    assert stub._kvwarm_step_busy() is False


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
            sequences[rank].append(stub._kvwarm_step_busy())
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


def test_kvwarm_stage_shadow_shortfall_takes_the_rung_worst_case():
    stub = _bare_scheduler()
    stub.kv_cache_manager = SimpleNamespace()
    _give_plan(stub)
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
    assert stub._kvwarm_stage_shadow_shortfall(4) == 5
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
# ``self.requests`` removal). Editing those structures by hand would skip every
# callback, and a chain still queued in ``waiting`` mid-build would be admitted
# again although its ``self.requests`` entry is gone.


def test_kvwarm_shed_chains_aborts_every_chain_through_finish_requests():
    stub = _bare_scheduler()
    stub.finish_requests = MagicMock()
    stub._kvwarm_chain_ids = ["chain-a", "chain-b"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 8, "chain-b": [1] * 8}
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_building = True

    stub._kvwarm_shed_chains()

    stub.finish_requests.assert_called_once_with(["chain-a", "chain-b"], RequestStatus.FINISHED_ABORTED)
    assert stub._kvwarm_chain_ids == []
    assert stub._kvwarm_chain_prompts == {}
    assert stub._kvwarm_stage_batch is None
    assert stub._kvwarm_building is False

    # Nothing left to shed: the abort path is not entered at all.
    stub._kvwarm_shed_chains()
    stub.finish_requests.assert_called_once()


def test_bench_cleanup_finishes_live_requests_and_forgets_borrowed_shadows():
    stub = _bare_scheduler()
    stub.finish_requests = MagicMock()
    stub._bench_active_req_ids = {"__bench_0", "__bench_1", "__bench_2"}
    # __bench_2 already left through vLLM's own finish path.
    stub.requests = {"__bench_0": object(), "__bench_1": object()}
    stub._kvwarm_borrowed_ids = {"__bench_1", "__bench_9"}
    stub._schedule_times = deque([1.0])
    stub._bench_extra_steps_left = 2

    stub._bench_cleanup_requests()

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
    stub._bench_stop_at_timeout_boundary = MagicMock(return_value=False)
    stub.deferred_frees = _fenced_frees(pending=True)

    assert stub._bench_step_decode() is None
    stub._bench_inject_fake_decode.assert_not_called()
    stub._bench_stop_at_timeout_boundary.assert_not_called()
    assert list(stub._bench_grid) == [point]

    stub.deferred_frees.clear()
    assert stub._bench_step_decode() is not None
    stub._bench_inject_fake_decode.assert_called_once_with([15, 15, 15])


def test_bench_done_step_idles_until_fenced_frees_drain():
    stub = _bare_scheduler()
    stub._bench_phase = _BenchPhase.DONE
    stub._bench_clear_prefix_cache = MagicMock(return_value=False)
    stub._bench_synchronizer = MagicMock()
    stub._bench_deactivate = MagicMock()

    assert stub._bench_step() is None

    stub._bench_clear_prefix_cache.assert_called_once_with()
    stub._bench_synchronizer.synchronize_cleanup.assert_not_called()
    stub._bench_deactivate.assert_not_called()
    assert stub.reported == []
    assert stub._bench_phase == _BenchPhase.DONE


def test_clear_prefix_cache_waits_for_fenced_frees_and_tolerates_a_fenced_abort():
    stub = _bare_scheduler()
    stub._bench_prefix_cache_cleared = False
    stub.kv_cache_manager = SimpleNamespace(reset_prefix_cache=MagicMock(return_value=False))
    stub.deferred_frees = _fenced_frees(pending=True)

    # DONE step: no attempt while blocks are fenced; the step idles instead.
    assert stub._bench_clear_prefix_cache() is False
    stub.kv_cache_manager.reset_prefix_cache.assert_not_called()

    # Abort: try anyway; a failure with fenced blocks is reported, not fatal
    # (the abort re-raises its own error, which ends the engine core).
    assert stub._bench_clear_prefix_cache(allow_pending=True) is False
    stub.kv_cache_manager.reset_prefix_cache.assert_called_once_with()
    assert stub._bench_prefix_cache_cleared is False

    # Nothing fenced and still failing: a leak, which raises.
    stub.deferred_frees.clear()
    with pytest.raises(RuntimeError, match="failed to clear"):
        stub._bench_clear_prefix_cache(allow_pending=True)

    # Drained and the reset succeeds: cleared, and the flag keeps its meaning.
    stub.kv_cache_manager.reset_prefix_cache.return_value = True
    assert stub._bench_clear_prefix_cache() is True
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
    stub = _bare_scheduler()
    chain_a = [_FakeBlock(i) for i in range(10)]
    chain_b = [_FakeBlock(100 + i) for i in range(10)]
    mgr_a = _FakeManager(chain_a, cow=True)
    mgr_b = _FakeManager(chain_b, cow=True)
    pool = _FakePool()
    stub.kv_cache_manager = SimpleNamespace(
        block_pool=pool,
        coordinator=SimpleNamespace(single_type_managers=[mgr_a, mgr_b]),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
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
        stub._kvwarm_register_shadow("shadow", "chain", 40, 3)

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
    table, zero_ids = stub._kvwarm_register_shadow("shadow", "chain", ctx, headroom)
    shadow_blocks = mgr.req_to_blocks["shadow"]
    src, fresh = chain[2], shadow_blocks[2]
    assert shadow_blocks[:2] == chain[:2] and fresh is not src
    assert table == ([0, 1, fresh.block_id],)
    assert [b.ref_cnt for b in chain[:2]] == [2, 2]
    if cow:
        assert (src.ref_cnt, fresh.ref_cnt) == (2, 2)
        assert zero_ids == []
        # 2. retention release
        copies = stub._kvwarm_take_cow_copies()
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
    stub = _bare_scheduler()
    chains = {chain_id: [_FakeBlock(100 * index + i) for i in range(10)] for index, chain_id in enumerate(chain_ids)}
    mgr = _FakeManager(chains[chain_ids[0]], cow=True)
    mgr.req_to_blocks = dict(chains)
    pool = _FakePool()
    pool.get_num_free_blocks = lambda: 10
    manager = SimpleNamespace(
        block_pool=pool,
        coordinator=SimpleNamespace(single_type_managers=[mgr]),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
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
    _give_plan(stub)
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

    output = stub._kvwarm_inject_borrowed([40])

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
        stub._kvwarm_inject_borrowed([40, 40])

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

    stub._bench_cleanup_requests()
    assert stub._bench_clear_prefix_cache(allow_pending=True)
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
    stub = _bare_scheduler()
    stub._bench_seq = 0
    stub._bench_active_req_ids = set()
    stub.requests = {}
    stub.finished_req_ids = set()
    stub._bench_block_hasher = None
    stub.needs_kv_cache_zeroing = False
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

    output = stub._bench_inject_fake_decode(context_lengths=[16])

    assert order == ["allocate", "cache", "running"]
    assert output.total_num_scheduled_tokens == 1
    assert stub._bench_active_req_ids == {"__bench_0"}
    assert stub.requests["__bench_0"].status == RequestStatus.RUNNING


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
    stub = _bare_scheduler()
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
