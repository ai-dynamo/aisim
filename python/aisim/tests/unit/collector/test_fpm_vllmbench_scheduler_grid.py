# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_vllm_instrumented_scheduler.py at
# 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.
"""Unit tests of ``runtime/vllmbench_scheduler.py``: from the plan to the reported points.

What the scheduler gives to the planning and does with the plan, the hold, fake-prefix and real-seed prefill
points, the decode admission and steady steps, the save of a point, the time budget and the reports. The planning
itself is tested in ``test_fpm_vllmbench_grid.py``, without vLLM. The stubs, the FAKE engine and the fixtures shared
by the scheduler test modules come from ``test_fpm_vllmbench_scheduler.py``, where the way these tests work is
described. They need vLLM and skip as a whole where it is not installed.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from tests.unit.collector._real_vllm import require_real_vllm

require_real_vllm()

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import selfbench_contract as contract
import vllmbench_reports as reports_module
import vllmbench_rules as rules
import vllmbench_scheduler as scheduler_module
from vllmbench_points import BenchmarkAdditionalConfig
from vllmbench_scheduler import EAGER_WARMUP_REASON, BenchmarkPoint, _BenchPhase

# The autouse fixture applies to the tests of this module once it is in its namespace.
from .test_fpm_vllmbench_scheduler import (
    _GPU_POINTS,
    _bare_scheduler,
    _benchmark,
    _dp_run,
    _FakeEngineCore,
    _FakeWorkerTimer,
    _gpu_run,
    _make_full_attention_group,
    _make_mamba_group,
    _make_sliding_window_group,
    _model_config,
    _pass,
    _read_reports,
    _real_scheduler,
    _Reports,
    _request,
    _vllm_logs_reach_caplog,  # noqa: F401
    needs_iteration_records,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# What the engine start reports
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_model_config(tmp_path_factory):
    return _model_config(tmp_path_factory.mktemp("tiny-model"))


@pytest.fixture(scope="module")
def tiny_moe_model_config(tmp_path_factory):
    """The model of ``tiny_model_config`` with expert layers, whose decode contexts are warmed."""
    return _model_config(
        tmp_path_factory.mktemp("tiny-moe-model"),
        architectures=["Qwen3MoeForCausalLM"],
        model_type="qwen3_moe",
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        mlp_only_layers=[],
    )


def _with_dataset(benchmark, tmp_path, monkeypatch, *, conversations=400, words=60) -> dict:
    """The benchmark object with the dataset the launcher resolved, and a tokenizer of one token for each word."""
    path = tmp_path / "dataset.json"
    texts = [" ".join(f"word{index * step}" for step in range(1, words + 1)) for index in range(1, conversations + 1)]
    path.write_text(json.dumps([{"conversations": [{"value": text}]} for text in texts]))
    record = {
        "path": str(path),
        "sha256": contract.sha256_hex(path.read_bytes()),
        "url": "https://example.com/dataset.json",
        "downloaded": True,
        "cache_dir": str(tmp_path),
    }
    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens: [1 + sum(word.encode()) % 990 for word in text.split()]
    )
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: tokenizer)
    return {**benchmark, "dataset": record}


def _make_every_shape_eager(scheduler) -> None:
    """Before the plan: no graph is captured, so every shape runs a replica first."""
    empty = {"prefill_capture_sizes": [], "decode_capture_sizes": []}
    scheduler._bench_graph = {**scheduler._bench_graph, **empty, "prefill_mode": "NONE", "decode_mode": "NONE"}


def _moe_request(tmp_path, **changes) -> dict:
    return _request(tmp_path, **{"points": _GPU_POINTS, "experts": True, **changes})


@pytest.mark.parametrize("hash_lookahead", [None, 0, 1, 3])
def test_benchmark_hasher_uses_vllm_hash_granularity(monkeypatch, tmp_path, hash_lookahead):
    caching_hash_fn, block_hasher = MagicMock(), MagicMock()
    factory = MagicMock(return_value=block_hasher)
    monkeypatch.setattr(scheduler_module, "get_hash_fn_by_name", MagicMock(return_value=caching_hash_fn))
    monkeypatch.setattr(scheduler_module, "init_none_hash", MagicMock())
    monkeypatch.setattr(scheduler_module, "get_request_block_hasher", factory)
    stub = _bare_scheduler(
        _bench_hash_block_size=16,
        cache_config=SimpleNamespace(enable_prefix_caching=True, prefix_caching_hash_algo="builtin"),
        _bench_config=SimpleNamespace(
            request=_request(tmp_path),
            clock="host",
            clock_reason=None,
            gc={"policy": "default", "freeze_interval_seconds": 60.0},
        ),
        _bench_read_facts=MagicMock(return_value="facts"),
        _bench_graph={},
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1, pipeline_parallel_size=1), speculative_config=None
    )
    if hash_lookahead is not None:
        vllm_config.num_hash_lookahead_tokens = hash_lookahead

    assert stub._bench_start(vllm_config) == "facts"

    assert stub._bench_block_hasher is block_hasher
    expected_kwargs = {"num_hash_lookahead_tokens": hash_lookahead} if hash_lookahead else {}
    factory.assert_called_once_with(16, caching_hash_fn, **expected_kwargs)


def test_the_facts_say_what_the_engine_is_and_the_rules_read_them(tiny_model_config, tmp_path):
    scheduler = _real_scheduler(tiny_model_config, tmp_path)

    reports = _read_reports(scheduler)
    facts = reports.facts[0]
    assert reports.order() == ["facts"]
    assert facts["limits"] == {
        "max_model_len": 1024,
        "max_num_scheduled_tokens": 128,
        "max_num_running_reqs": 16,
        "num_gpu_blocks": 2000,
    }
    assert (facts["block_tokens"], facts["vocab_size"]) == (16, 1000)
    model = facts["engine"]["model"]
    assert (model["has_expert_layers"], model["has_state_layers"]) == (False, False)
    assert facts["engine"]["recurrent_state"]["initialization"] == "unchanged"
    # The planning takes the graphs from the same block, with the decode sizes as they are configured.
    graph = facts["engine"]["graph"]
    assert scheduler._bench_planning_blocks()["graphs"] == {
        "prefill_mode": graph["prefill_mode"],
        "decode_mode": graph["decode_mode"],
        "prefill_sizes": graph["prefill_capture_sizes"],
        "decode_sizes": graph["decode_capture_sizes"],
    }
    assert scheduler._bench_active is True and scheduler._bench_phase is _BenchPhase.HOLD
    scheduler._bench_deactivate()


@pytest.mark.parametrize(
    ("change", "reason", "text"),
    [
        (lambda c: setattr(c, "speculative_config", object()), "engine_refused", "does not yet support speculative"),
        (
            lambda c: setattr(c.parallel_config, "pipeline_parallel_size", 2),
            "engine_refused",
            "does not yet support pipeline",
        ),
        (
            lambda c: setattr(c.compilation_config, "cudagraph_capture_sizes", ["many"]),
            rules.REASON_ENGINE_FACTS_UNREADABLE,
            "ValueError: invalid literal",
        ),
    ],
    ids=["speculative_decoding", "pipeline_parallel", "a_fact_that_cannot_be_read"],
)
def test_an_engine_that_cannot_run_the_benchmark_reports_why_before_it_ends(
    tiny_model_config, tmp_path, change, reason, text
):
    built = _real_scheduler(tiny_model_config, tmp_path / "built")
    built._bench_deactivate()
    benchmark = _benchmark(tmp_path, _request(tmp_path, points=_GPU_POINTS))
    vllm_config = built.vllm_config
    change(vllm_config)
    vllm_config.additional_config = BenchmarkAdditionalConfig({}, benchmark)
    built._bench_active = False

    with pytest.raises((RuntimeError, ValueError), match=text):
        built._bench_init(vllm_config)

    assert built._bench_active is False
    reports = _Reports(benchmark)
    assert reports.order() == ["refused"]
    assert reports.refused[0]["reason"] == reason and text in reports.refused[0]["text"]


def test_the_launchers_reason_for_the_host_clock_replaces_the_schedulers(tiny_model_config, tmp_path):
    benchmark = _benchmark(
        tmp_path, _request(tmp_path, points=_GPU_POINTS), clock="host", clock_reason="record_order_hazard"
    )

    scheduler = _real_scheduler(tiny_model_config, tmp_path, benchmark=benchmark)

    assert _read_reports(scheduler).facts[0]["timing"] == {"enabled": False, "reason": "record_order_hazard"}
    scheduler._bench_deactivate()


@pytest.mark.parametrize(
    ("asked", "state_layers", "ranks", "expected"),
    [
        ("auto", False, 1, False),
        ("auto", True, 1, True),
        # A rank that misses would stage its prefix again while the others wait at the barrier.
        ("auto", True, 2, False),
        ("real", False, 1, True),
        ("synthetic", True, 1, False),
    ],
)
def test_whether_a_cached_prefix_is_computed_follows_the_request_and_the_layout(
    tiny_model_config, tmp_path, asked, state_layers, ranks, expected
):
    """Synthetic prefix blocks carry no recurrent state, so a hybrid layout never hits them."""
    groups = [_make_full_attention_group(["layer"])] + ([_make_mamba_group(["state"])] if state_layers else [])
    request = _request(tmp_path, phases=["prefill"], points=_GPU_POINTS, ranks=ranks, state={"prefill_prefix": asked})

    scheduler = _real_scheduler(tiny_model_config, tmp_path, benchmark=_benchmark(tmp_path, request), groups=groups)

    assert scheduler._bench_real_prefix is expected
    scheduler._bench_deactivate()


# ---------------------------------------------------------------------------
# The plan and the hold
# ---------------------------------------------------------------------------


def _planned_scheduler(model_config, tmp_path, **config):
    """A scheduler after its first pass: it has planned, reported the plan and waits."""
    scheduler = _real_scheduler(model_config, tmp_path, **config)
    assert scheduler._bench_step() is None
    return scheduler


def test_the_first_pass_plans_and_the_engine_holds_until_it_is_released(tiny_model_config, tmp_path):
    scheduler = _planned_scheduler(tiny_model_config, tmp_path)

    for _ in range(3):
        # An empty pass of the parent: ``schedule()`` returns, so the engine sees a shutdown.
        assert scheduler.schedule().total_num_scheduled_tokens == 0
    reports = _read_reports(scheduler)
    assert reports.order() == ["facts", "plan"]
    plan = reports.plan[0]
    assert (plan["expected_points"], plan["dataset"]) == (4, None)
    assert plan["planning"]["warmup"] == {"strategy": "none", "skip_reason": "dense_model_content_insensitive"}
    reports.hold()
    assert scheduler._bench_phase is _BenchPhase.HOLD and scheduler.requests == {}

    config = scheduler._bench_config
    reports_module.write_go(config.reports, config.run_id, plan["digest"])
    scheduler._bench_step()
    assert scheduler._bench_phase is _BenchPhase.WARMUP and len(scheduler.requests) == 1
    scheduler._bench_abort(RuntimeError("the test is over"))


def test_a_release_of_another_plan_ends_the_run(tiny_model_config, tmp_path):
    scheduler = _planned_scheduler(tiny_model_config, tmp_path)
    config = scheduler._bench_config
    reports_module.write_go(config.reports, config.run_id, "0" * 64)

    with pytest.raises(ValueError, match="go.json: digest is"):
        scheduler.schedule()

    failed = _read_reports(scheduler).failed[0]
    assert (failed["reason"], failed["benchmark_id"], failed["end"]) == ("vllm:benchmark_aborted", None, None)


@pytest.mark.parametrize(
    ("points", "text"),
    [
        (
            {
                "schema_version": 1,
                "prefill": _GPU_POINTS["prefill"],
                "decode": [{"batch_size": 17, "total_kv_read_tokens": 170}],
            },
            "decode[0]: explicit benchmark point is infeasible",
        ),
        (
            {
                "schema_version": 1,
                "prefill": _GPU_POINTS["prefill"],
                "decode": [{"batch_size": 2, "total_kv_read_tokens": n} for n in (2, 4)],
            },
            "decode[1]: measures the same coordinate as decode[0]",
        ),
    ],
    ids=["infeasible", "one_coordinate_twice"],
)
def test_a_points_file_the_engine_cannot_run_is_rejected_before_any_step(tiny_model_config, tmp_path, points, text):
    scheduler = _real_scheduler(tiny_model_config, tmp_path, points=points)

    with pytest.raises(RuntimeError, match="^rejected: decode"):
        scheduler.schedule()

    reports = _read_reports(scheduler)
    assert reports.order() == ["facts", "failed"]
    assert reports.failed[0]["reason"] == "rejected" and reports.failed[0]["detail"].startswith(text)


def test_the_queue_runs_the_planned_points_in_order_with_the_replicas_in_front_of_their_phase(
    tiny_model_config, tmp_path
):
    """``_bench_pop_next()`` treats a type mismatch at the queue front as "phase complete", so a replica that does
    not stand with its phase would drop every real point behind it."""
    scheduler = _real_scheduler(tiny_model_config, tmp_path, points=None)
    # Captures end below the largest token total and the largest batch, so both phases have eager shapes.
    scheduler._bench_graph = {
        **scheduler._bench_graph,
        "prefill_mode": "PIECEWISE",
        "decode_mode": "FULL",
        "prefill_capture_sizes": [8, 16],
        "decode_capture_sizes": [1, 2, 4],
    }
    scheduler._bench_step()

    queue, plan = list(scheduler._bench_grid), scheduler._bench_plan
    replicas = [point for point in queue if EAGER_WARMUP_REASON in point.sample_reasons]
    planned = [point for point in queue if point not in replicas]
    assert [asdict(point) for point in planned] == list(plan.points)
    assert [point.benchmark_id for point in planned] == list(range(1, len(planned) + 1))
    # Replicas take the ids behind the plan, though they run first.
    assert sorted(point.benchmark_id for point in replicas) == list(
        range(len(planned) + 1, len(planned) + len(replicas) + 1)
    )
    for phase, shape in (("prefill", "total_prefill_tokens"), ("decode", "batch_size")):
        of_phase = [getattr(point, shape) for point in replicas if point.point_type == phase]
        captured = 16 if phase == "prefill" else 4
        eager = {
            getattr(point, shape) for point in planned if point.point_type == phase and getattr(point, shape) > captured
        }
        # One replica for each eager shape, and no other.
        assert sorted(of_phase) == sorted(eager) and eager
        popped = []
        while (point := scheduler._bench_pop_next(phase)) is not None:
            popped.append(point)
        assert popped == [point for point in queue if point.point_type == phase]
        assert popped[: len(of_phase)] == [point for point in replicas if point.point_type == phase]
    assert not scheduler._bench_grid
    scheduler._bench_deactivate()


def test_warmed_points_and_their_replicas_run_before_the_others(tiny_moe_model_config, tmp_path, monkeypatch):
    request = _moe_request(tmp_path, phases=["decode"], points=None)
    benchmark = _with_dataset(_benchmark(tmp_path, request), tmp_path, monkeypatch)
    scheduler = _real_scheduler(tiny_moe_model_config, tmp_path, benchmark=benchmark)
    scheduler._bench_graph = {**scheduler._bench_graph, "decode_mode": "FULL", "decode_capture_sizes": [1]}
    scheduler._bench_step()

    plan = scheduler._bench_plan
    order = [
        (plan.covers(point.batch_size, point.total_kv_read_tokens), EAGER_WARMUP_REASON in point.sample_reasons)
        for point in scheduler._bench_grid
    ]
    # A stage needs a request slot for each chain and for each request that borrows it: batch 16 of 16 slots is
    # not warmed.
    assert {covered for covered, _ in order} == {True, False}
    assert order == sorted(order, reverse=True)
    # A replica has the smallest context of its shape, and a stage depth of its own is not needed: the rung's.
    for point in scheduler._bench_grid:
        if EAGER_WARMUP_REASON in point.sample_reasons:
            same = [p["total_kv_read_tokens"] for p in plan.points if p["batch_size"] == point.batch_size]
            assert point.total_kv_read_tokens == min(same)
    assert scheduler._kvwarm_plan == {batch: depth for (batch, _), depth in plan.depths.items()} | {
        point.batch_size: 0 for point in scheduler._bench_grid if (point.batch_size, None) not in plan.depths
    }
    scheduler._bench_deactivate()


@pytest.mark.parametrize("cached", [0, 12288])
def test_the_split_rule_is_asked_about_a_waiting_request_with_a_local_prefix(cached):
    stub = _bare_scheduler(_mamba_block_aligned_split=MagicMock(side_effect=[128, 192]))

    assert stub._bench_runs_whole(192, cached) is False
    assert stub._bench_runs_whole(192, cached) is True

    (request, new_tokens), kwargs = stub._mamba_block_aligned_split.call_args
    assert new_tokens == 192
    assert request.num_computed_tokens == 0
    assert request.num_prompt_tokens == request.num_tokens == cached + 192
    assert request.shared_prefix_boundary == 0
    assert kwargs == {"num_new_local_computed_tokens": cached}


def test_a_hybrid_layout_is_planned_again_from_the_recorded_answers_of_the_split_rule(tiny_model_config, tmp_path):
    groups = [_make_full_attention_group(["layer"]), _make_mamba_group(["state"])]
    asked = []
    scheduler = _real_scheduler(tiny_model_config, tmp_path, phases=["prefill"], points=None, groups=groups)
    split = scheduler._mamba_block_aligned_split

    def spy(request, new_tokens, **kwargs):
        asked.append((new_tokens, kwargs["num_new_local_computed_tokens"]))
        return split(request, new_tokens, **kwargs)

    scheduler._mamba_block_aligned_split = spy
    scheduler._bench_step()

    reports = _read_reports(scheduler)
    planning = reports.plan[0]["planning"]
    # Each question once, and every answer in the report: the launcher and the host plan the same points from it.
    assert [(new, cached) for new, cached, _ in planning["splits"]] == sorted(asked)
    assert {whole for _, _, whole in planning["splits"]} == {True, False}
    assert planning["cache"]["block_aligned_split"] is True
    managers = planning["cache"]["managers"]
    assert [(m["type"], m["mamba_mode"], m["state_role"]) for m in managers] == [
        ("FullAttentionManager", None, None),
        ("MambaManager", "align", None),
    ]
    reports.hold()
    scheduler._bench_deactivate()


@pytest.mark.parametrize("state", ["real", "synthetic"])
def test_cached_tokens_of_a_layout_with_several_groups_are_planned_in_the_unit_vllm_hits(
    tiny_model_config, tmp_path, state
):
    """Groups with blocks of 16 and of 4 tokens, as DeepSeek-V4 has them: vLLM hashes every 4 tokens, and its prefix
    cache hits whole blocks of 16 only."""
    groups = [
        _make_full_attention_group(["layer"]),
        _make_sliding_window_group(["window"], sliding_window=32, block_size=4),
    ]
    scheduler = _real_scheduler(
        tiny_model_config,
        tmp_path,
        phases=["prefill"],
        points=None,
        groups=groups,
        hash_block_size=4,
        state={"prefill_prefix": state},
    )
    _FakeEngineCore(scheduler, _FakeWorkerTimer()).run()

    reports = _read_reports(scheduler)
    reports.hold()
    cache = reports.plan[0]["planning"]["cache"]
    assert (cache["hash_block_tokens"], scheduler._bench_hash_block_size) == (16, 4)
    cached = [row["point"] for row in reports.measured if row["point"]["total_kv_read_tokens"]]
    assert len(reports.measured) == reports.plan[0]["expected_points"] > len(cached) > 3


def test_the_plan_leaves_the_watermark_free_and_keeps_a_token_for_the_drafter(tiny_model_config, tmp_path):
    scheduler = _real_scheduler(tiny_model_config, tmp_path, points=None)
    scheduler.kv_cache_manager.watermark_blocks = 3
    scheduler.num_spec_tokens = 1

    scheduler._bench_step()

    planning = _read_reports(scheduler).plan[0]["planning"]
    limits, cache = planning["limits"], planning["cache"]
    assert limits["usable_blocks_with_watermark"] == limits["usable_blocks_without_watermark"] - 3
    assert (cache["prefix_proof_tokens"], cache["minimum_tail_tokens"]) == (0, 1)
    scheduler._bench_deactivate()


def test_a_batch_above_the_last_graph_it_can_use_gets_a_replica(tiny_model_config, tmp_path):
    """The engine runs 16 requests. Its next graph is for 32, which no batch of the run reaches."""
    scheduler = _real_scheduler(tiny_model_config, tmp_path, phases=["decode"], points=None)
    graph = {"mode": "FULL_AND_PIECEWISE", "decode_mode": "FULL", "decode_capture_sizes": [1, 2, 4, 8, 32]}
    scheduler._bench_graph = {**scheduler._bench_graph, **graph}

    scheduler._bench_step()

    replicas = {point.batch_size for point in scheduler._bench_grid if EAGER_WARMUP_REASON in point.sample_reasons}
    assert 16 in replicas and not replicas & {1, 2, 4, 8}
    scheduler._bench_deactivate()


def test_a_rank_gives_a_point_up_before_its_peers_stop_waiting_for_it(tiny_model_config, tmp_path):
    scheduler = _real_scheduler(tiny_model_config, tmp_path)
    timeout = scheduler_module._BenchmarkSynchronizer.MAX_SYNC_TIMEOUT_SECONDS
    assert 0 < scheduler._bench_point_result_timeout_seconds < timeout
    scheduler._bench_deactivate()


def _lookup_stub(**attributes):
    return _bare_scheduler(
        block_size=16,
        _bench_hash_block_size=8,
        num_hash_lookahead_tokens=0,
        connector=None,
        has_mamba_layers=False,
        **attributes,
    )


@pytest.mark.parametrize(
    ("eagle", "partial_hits", "lookahead", "tokens"),
    [(False, False, 0, 0), (True, False, 0, 16), (True, True, 0, 8), (False, False, 3, 3)],
    ids=["none", "eagle_block", "eagle_hash_unit", "lookahead_hashes"],
)
def test_the_tokens_that_prove_a_cache_hit_go_into_the_plan_and_the_seed_prompt(eagle, partial_hits, lookahead, tokens):
    stub = _lookup_stub(
        kv_cache_manager=SimpleNamespace(
            use_eagle=eagle, coordinator=SimpleNamespace(enable_partial_hash_hits=partial_hits)
        )
    )
    stub.num_hash_lookahead_tokens = lookahead

    assert stub._bench_prefix_proof_tokens() == tokens
    assert stub._bench_seed_prompt_len(16) == 16 + tokens


def test_mamba_connector_uses_scheduler_per_group_cache_lookup():
    coordinator = SimpleNamespace(find_longest_cache_hit_per_group=MagicMock(return_value=(([], []), (16, 8))))
    stub = _lookup_stub(
        kv_cache_manager=SimpleNamespace(
            use_eagle=True,
            coordinator=coordinator,
            get_computed_blocks=MagicMock(side_effect=AssertionError("wrong lookup")),
        )
    )
    stub.connector, stub.has_mamba_layers = object(), True
    request = SimpleNamespace(block_hashes=[b"hash"], num_tokens=40)

    assert stub._bench_eagle_cache_drop_tokens() == 0
    assert stub._bench_seed_prompt_len(16) == 16
    assert stub._bench_cached_kv_read_tokens(request) == 16
    coordinator.find_longest_cache_hit_per_group.assert_called_once_with(request.block_hashes, request.num_tokens - 1)


def test_prefill_kv_read_validation_does_not_record_prefix_cache_stats():
    coordinator = SimpleNamespace(find_longest_cache_hit=MagicMock(return_value=(([],), 16, 0)))
    get_computed_blocks = MagicMock(side_effect=AssertionError("stats-recording lookup should not be used"))
    stub = _lookup_stub(
        kv_cache_manager=SimpleNamespace(coordinator=coordinator, get_computed_blocks=get_computed_blocks)
    )
    request = SimpleNamespace(block_hashes=[b"hash"], num_tokens=40)

    assert stub._bench_cached_kv_read_tokens(request) == 16
    coordinator.find_longest_cache_hit.assert_called_once_with(request.block_hashes, request.num_tokens - 1)
    get_computed_blocks.assert_not_called()


# ---------------------------------------------------------------------------
# The texts of the prompts
# ---------------------------------------------------------------------------


def test_the_plan_carries_the_dataset_record_of_the_launcher_and_what_was_read(
    tiny_moe_model_config, tmp_path, monkeypatch
):
    benchmark = _with_dataset(_benchmark(tmp_path, _moe_request(tmp_path)), tmp_path, monkeypatch)

    scheduler = _planned_scheduler(tiny_moe_model_config, tmp_path, benchmark=benchmark)

    plan = _read_reports(scheduler).plan[0]
    kept = plan["dataset"].pop("conversations")
    assert plan["dataset"] == {**benchmark["dataset"], "collection_pool": "conversation_sha256_even"}
    assert kept == len(scheduler._kvwarm_texts) > 0
    assert plan["planning"]["warmup"] == {"strategy": "shared_chains", "skip_reason": None}
    scheduler._bench_deactivate()
    # Nothing of the texts outlives the benchmark.
    assert scheduler._kvwarm_texts is None and scheduler._kvwarm_tok is None


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("no_dataset", "dataset_unavailable"),
        ("failed_fetch", "dataset_digest_mismatch"),
        ("changed_file", "dataset_digest_mismatch"),
        ("no_text", "dataset_empty"),
        ("no_tokenizer", "tokenizer_unavailable"),
        ("shallow", "content_too_shallow"),
    ],
)
def test_text_that_cannot_give_every_prompt_ends_the_run_before_the_plan_is_reported(
    tiny_moe_model_config, tmp_path, monkeypatch, case, reason
):
    benchmark = _benchmark(tmp_path, _moe_request(tmp_path, phases=["prefill"]))
    if case == "failed_fetch":
        benchmark["dataset_problem"] = {"reason": reason, "text": "the file has another digest"}
    elif case != "no_dataset":
        benchmark = _with_dataset(
            benchmark, tmp_path, monkeypatch, conversations={"shallow": 6}.get(case, 400), words=20
        )
    if case == "changed_file":
        (tmp_path / "dataset.json").write_text("[]")
    elif case == "no_text":
        (tmp_path / "dataset.json").write_text("[]")
        benchmark["dataset"]["sha256"] = contract.sha256_hex(b"[]")
    elif case == "no_tokenizer":
        monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", MagicMock(side_effect=OSError("no files")))
    scheduler = _real_scheduler(tiny_moe_model_config, tmp_path, benchmark=benchmark)

    with pytest.raises(Exception):  # noqa: B017 - the report below says which
        scheduler.schedule()

    reports = _read_reports(scheduler)
    assert reports.order() == ["facts", "failed"]
    failed = reports.failed[0]
    assert (failed["reason"], failed["origin"], failed["end"]) == (reason, "own", None)
    assert failed["detail"]


def test_a_dense_model_needs_no_dataset_and_ignores_a_failed_fetch(tiny_model_config, tmp_path):
    problem = {"reason": "dataset_unavailable", "text": "no network"}
    benchmark = _benchmark(tmp_path, _request(tmp_path, points=_GPU_POINTS), dataset_problem=problem)

    scheduler = _planned_scheduler(tiny_model_config, tmp_path, benchmark=benchmark)

    assert _read_reports(scheduler).plan[0]["dataset"] is None
    scheduler._bench_deactivate()


# ---------------------------------------------------------------------------
# Whole runs behind the FAKE engine
# ---------------------------------------------------------------------------


def test_a_generated_dense_run_reports_every_planned_point(tiny_model_config, tmp_path):
    _, _, reports = _gpu_run(tiny_model_config, tmp_path, points=None)

    assert len(reports.measured) == reports.plan[0]["expected_points"] > 10
    states = {(row["point"]["point_type"], row["state"], row["state_method"]) for row in reports.measured}
    assert states == {
        ("prefill", "not_applicable", None),
        ("prefill", "synthetic", "fake_prefix"),
        ("decode", "synthetic", "skip:dense_model_content_insensitive"),
    }
    end = reports.end[0]
    assert end["elapsed_seconds"] > 0
    assert end["kvwarm"]["stages"] == [] and end["kvwarm"]["points_gate_skipped"] >= 6
    # The ledger holds the global warm-up and one replica for each shape without a graph.
    kinds = [record["kind"] for record in end["warmup_records"]]
    assert kinds[0] == "global" and set(kinds[1:]) <= {"eager_shape"}
    assert {record["status"] for record in end["warmup_records"]} == {"completed"}


def test_a_warmed_run_measures_real_contexts_over_the_repeats(tiny_moe_model_config, tmp_path, monkeypatch):
    benchmark = _with_dataset(_benchmark(tmp_path, _moe_request(tmp_path, phases=["decode"])), tmp_path, monkeypatch)

    def without_graphs(engine):
        if engine.scheduler._bench_plan is None:
            _make_every_shape_eager(engine.scheduler)

    scheduler, _, reports = _gpu_run(tiny_moe_model_config, tmp_path, benchmark=benchmark, each_pass=without_graphs)

    # Batch 4 before batch 2: the order of the plan.
    assert [row["point"]["batch_size"] for row in reports.measured] == [4, 2]
    for row, record in zip(reports.measured, reports.records(), strict=True):
        assert (row["state"], row["state_method"]) == ("real", "real_kv")
        assert row["point"]["sample_reasons"][-1] == "kvwarm_real_kv"
        contexts = [counters["sum_decode_kv_tokens"] for counters in record["vllm"]["scheduled"]]
        total, batch = row["point"]["total_kv_read_tokens"], row["point"]["batch_size"]
        assert contexts == [total - batch, total, total + batch, total + 2 * batch]
    kvwarm = reports.end[0]["kvwarm"]
    # The replicas go from the small batch up, so the stage of batch 2 is built for them and again for its point.
    assert [stage["batch"] for stage in kvwarm["stages"]] == [2, 4, 2]
    assert (kvwarm["points_real_kv"], kvwarm["points_fake_fallback"]) == (4, 0)  # each point and its replica
    assert scheduler._kvwarm_chain_ids == []


@pytest.mark.parametrize(
    ("decode_context", "ends"), [("auto", False), ("real", True)], ids=["auto_falls_back", "real_ends_the_run"]
)
def test_a_stage_that_fails_during_the_run(tiny_moe_model_config, tmp_path, monkeypatch, decode_context, ends):
    """The chains of batch 4 are lost while they are built. Under ``auto`` its point falls back to a synthetic
    context; a request for real contexts cannot be answered with one."""
    request = _moe_request(tmp_path, phases=["decode"], state={"decode_context": decode_context})
    benchmark = _with_dataset(_benchmark(tmp_path, request), tmp_path, monkeypatch)
    scheduler = _real_scheduler(tiny_moe_model_config, tmp_path, benchmark=benchmark)
    _make_every_shape_eager(scheduler)
    monitor = scheduler._kvwarm_monitor_build

    def lose_batch_4():
        if scheduler._kvwarm_stage_batch == 4:
            return scheduler._kvwarm_stage_outcome(False, {"vanished": 1})
        return monitor()

    scheduler._kvwarm_monitor_build = lose_batch_4
    engine = _FakeEngineCore(scheduler, _FakeWorkerTimer())

    if not ends:
        engine.run()
        reports = _read_reports(scheduler)
        reports.hold()
        assert {row["point"]["batch_size"]: row["state_method"] for row in reports.measured} == {
            4: "fake_fallback",
            2: "real_kv",
        }
        return
    with pytest.raises(RuntimeError, match="^cached_state_unavailable: "):
        engine.run()
    reports = _read_reports(scheduler)
    failed = reports.failed[0]
    assert (failed["reason"], failed["benchmark_id"]) == ("cached_state_unavailable", 1)
    assert "'batch': 4, 'failed': True, 'vanished': 1" in failed["detail"]
    # The replica of the shape was discarded for the same reason before, and the ledger says so.
    assert failed["end"]["kvwarm"]["stages"][1:] == [{"batch": 4, "failed": True, "vanished": 1}]
    assert [r["validation"]["reason"] for r in failed["end"]["warmup_records"] if r["kind"] == "eager_shape"] == [
        None,
        "cached_state_unavailable",
    ]


# ---------------------------------------------------------------------------
# The time budget
# ---------------------------------------------------------------------------


def _expire(scheduler) -> None:
    config = scheduler._bench_config
    scheduler._bench_config = type(config)(**{**vars(config), "deadline": time.monotonic() - 1.0})


# Where the budget ends, by a look at the scheduler before a pass, and the rows that are there then.
_BUDGET_ENDS = {
    "before_the_first_point": (lambda s: s._bench_phase is _BenchPhase.WARMUP, 0),
    "during_an_eager_replica": (
        lambda s: s._bench_current_point is not None and EAGER_WARMUP_REASON in s._bench_current_point.sample_reasons,
        0,
    ),
    # The point that is measured when the budget ends is still a measured point.
    "during_a_point": (lambda s: s._bench_current_point is not None and s._bench_current_point.benchmark_id == 2, 2),
    "during_the_last_point": (
        lambda s: s._bench_current_point is not None and s._bench_current_point.benchmark_id == 4,
        4,
    ),
}


@pytest.mark.parametrize("when", _BUDGET_ENDS)
def test_the_budget_ends_a_run_of_one_rank(tiny_model_config, tmp_path, when):
    reached, rows = _BUDGET_ENDS[when]
    scheduler = _real_scheduler(tiny_model_config, tmp_path)
    expired = []

    def watch(engine):
        if not expired and reached(engine.scheduler):
            _expire(engine.scheduler)
            expired.append(True)

    _FakeEngineCore(scheduler, _FakeWorkerTimer(), each_pass=watch).run()

    reports = _read_reports(scheduler)
    assert expired and len(reports.measured) == rows
    reports.hold()
    budget = [] if rows == 4 else [{"next_benchmark_id": rows + 1, "completed_points": rows}]
    assert [{key: report[key] for key in reports_module.REPORT_KEYS["budget"]} for report in reports.budget] == budget
    assert reports.order()[-1] == "end"


@needs_iteration_records
@pytest.mark.parametrize("late_rank", [0, 1])
@pytest.mark.parametrize("when", _BUDGET_ENDS)
def test_the_budget_ends_a_run_of_two_ranks_when_it_ends_on_one(
    tiny_model_config, tmp_path, monkeypatch, when, late_rank
):
    """The ranks read their clocks on their own; one that is past the deadline stops the group."""
    reached, rows = _BUDGET_ENDS[when]

    def prepare(schedulers):
        scheduler = schedulers[late_rank]
        step = scheduler._bench_step

        def watched():
            if reached(scheduler):
                _expire(scheduler)
            return step()

        scheduler._bench_step = watched

    engines, reports = _dp_run(
        tiny_model_config, tmp_path, monkeypatch, (_FakeWorkerTimer(), _FakeWorkerTimer()), prepare=prepare
    )

    assert [engine.error for engine in engines] == [None, None]
    assert len(reports.measured) == rows
    # Rank 0 alone reports the budget, once.
    assert [report["rank"] for report in reports.budget] == [0] * (rows < 4)
    assert all(report["next_benchmark_id"] == rows + 1 for report in reports.budget)
    assert [reports.order(rank)[-1] for rank in (0, 1)] == ["end", "end"]


@needs_iteration_records
@pytest.mark.parametrize("ranks", [1, 2])
def test_a_budget_that_ends_while_a_stage_is_built_is_no_failure(tiny_moe_model_config, tmp_path, monkeypatch, ranks):
    request = _moe_request(tmp_path, phases=["decode"], ranks=ranks)
    benchmark = _with_dataset(_benchmark(tmp_path, request), tmp_path, monkeypatch)

    def watch(scheduler):
        step = scheduler._bench_step

        def watched():
            if scheduler._kvwarm_building and scheduler._bench_completed_points == 1:
                _expire(scheduler)
            return step()

        scheduler._bench_step = watched

    if ranks == 1:
        scheduler = _real_scheduler(tiny_moe_model_config, tmp_path, benchmark=benchmark)
        watch(scheduler)
        _FakeEngineCore(scheduler, _FakeWorkerTimer()).run()
        reports = _read_reports(scheduler)
    else:
        engines, reports = _dp_run(
            tiny_moe_model_config,
            tmp_path,
            monkeypatch,
            (_FakeWorkerTimer(), _FakeWorkerTimer()),
            benchmark=benchmark,
            prepare=lambda schedulers: watch(schedulers[1]),
        )
        assert [engine.error for engine in engines] == [None, None]

    assert len(reports.measured) == 1
    assert [report["next_benchmark_id"] for report in reports.budget] == [2]
    assert reports.end[ranks - 1]["kvwarm"]["stages"][-1]["soft_timeout"] is True
    assert reports.failed == {}


@needs_iteration_records
@pytest.mark.parametrize(("new_tokens", "replica"), [(32, False), (64, True)], ids=["point", "replica"])
@pytest.mark.parametrize("shot", ["warm", "measure"])
@pytest.mark.parametrize("ranks", [1, 2])
def test_a_budget_that_ends_while_a_prefix_is_computed_drops_the_point(
    tiny_model_config, tmp_path, monkeypatch, ranks, shot, new_tokens, replica
):
    """``shot`` is the one that waits: for the steps that compute the prefix, or for those that warm the shape.

    The second point reads 400 cached tokens in each request, which take 7 steps to compute. No graph is captured for
    64 new tokens, so a replica of that point runs before both.
    """
    points = {
        "schema_version": 1,
        "prefill": [
            {"batch_size": 1, "total_prefill_tokens": 32, "total_kv_read_tokens": 0},
            {"batch_size": 2, "total_prefill_tokens": new_tokens, "total_kv_read_tokens": 800},
        ],
        "decode": [],
    }
    request = _request(tmp_path, phases=["prefill"], points=points, ranks=ranks, state={"prefill_prefix": "real"})
    benchmark = _benchmark(tmp_path, request)
    steps = {}

    def watch(scheduler):
        step = scheduler._bench_step

        def watched():
            parked = scheduler._bench_realseed_ready
            if parked and scheduler._bench_realseed_stage == shot and scheduler._bench_active_req_ids and not steps:
                assert (EAGER_WARMUP_REASON in parked[0].sample_reasons) is replica
                steps["at"] = scheduler._bench_forward_index
                _expire(scheduler)
            return step()

        scheduler._bench_step = watched

    if ranks == 1:
        scheduler = _real_scheduler(tiny_model_config, tmp_path, benchmark=benchmark)
        watch(scheduler)
        _FakeEngineCore(scheduler, _FakeWorkerTimer()).run()
        reports, schedulers = _read_reports(scheduler), [scheduler]
    else:
        # The deadline passes on the follower alone.
        engines, reports = _dp_run(
            tiny_model_config,
            tmp_path,
            monkeypatch,
            (_FakeWorkerTimer(), _FakeWorkerTimer()),
            benchmark=benchmark,
            prepare=lambda group: watch(group[1]),
        )
        assert [engine.error for engine in engines] == [None, None]
        schedulers = [engine.scheduler for engine in engines]

    rows = 0 if replica else 1
    assert len(reports.measured) == rows and reports.failed == {}
    assert [report["next_benchmark_id"] for report in reports.budget] == [rows + 1]
    for rank, scheduler in enumerate(schedulers):
        assert reports.order(rank)[-1] == "end"
        assert scheduler._bench_open_point is None
        ledger = reports.end[rank]["warmup_records"]
        assert "running" not in {record["status"] for record in ledger}
        shots = [record for record in ledger if record["kind"] in ("real_prefix_seed", "real_prefix_shape")]
        assert [record["kind"] for record in shots] == ["real_prefix_seed", "real_prefix_shape"][
            : 1 if shot == "warm" else 2
        ]
        # One rank stops at once. Several ranks finish the shot, and none starts another.
        assert shots[-1]["validation"]["reason"] == ("time_budget" if ranks == 1 else None)
        if replica:
            assert [r["validation"]["reason"] for r in ledger if r["kind"] == "eager_shape"][-1] == "time_budget"
    if ranks == 1:
        assert schedulers[0]._bench_forward_index <= steps["at"] + 2


@pytest.mark.parametrize("killed_in", ["build", "hold", "sweep"])
def test_an_engine_whose_launcher_is_gone_ends(tiny_model_config, tmp_path, monkeypatch, killed_in):
    """vLLM does not look after the process that started it; a killed launcher would leave the engine on the GPU."""
    launcher = SimpleNamespace(pid=4711)
    monkeypatch.setattr(scheduler_module.multiprocessing, "parent_process", lambda: launcher)
    parent = {"pid": 1 if killed_in == "build" else launcher.pid}
    monkeypatch.setattr(scheduler_module.os, "getppid", lambda: parent["pid"])
    scheduler = _real_scheduler(tiny_model_config, tmp_path)
    if killed_in != "build":
        scheduler.schedule()
        assert scheduler._bench_phase is _BenchPhase.HOLD
    if killed_in == "sweep":
        plan = scheduler._bench_plan
        reports_module.write_go(scheduler._bench_config.reports, scheduler._bench_config.run_id, plan.digest)
        scheduler.schedule()
        assert scheduler._bench_phase is not _BenchPhase.HOLD

    parent["pid"] = 1
    with pytest.raises(RuntimeError, match="the launcher of the run has ended"):
        scheduler.schedule()

    assert scheduler._bench_active is False
    assert _read_reports(scheduler).order() == ["facts", *(["plan"] if killed_in != "build" else []), "failed"]


def test_an_engine_in_the_process_of_its_launcher_has_no_launcher_to_lose(tiny_model_config, tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler_module.multiprocessing, "parent_process", lambda: None)
    scheduler = _real_scheduler(tiny_model_config, tmp_path)
    monkeypatch.setattr(scheduler_module.os, "getppid", lambda: 1)

    scheduler.schedule()

    assert scheduler._bench_phase is _BenchPhase.HOLD


# ---------------------------------------------------------------------------
# Prefill points: synthetic and computed prefixes
# ---------------------------------------------------------------------------


def _prefill_stub(points, **attributes):
    """A scheduler in the prefill sweep whose injections are recorded and succeed."""
    calls = []
    stub = _bare_scheduler(
        _bench_grid=deque(points),
        _bench_phases=["prefill"],
        _bench_expected_points=len(points),
        _bench_cache={"hash_block_tokens": 8},
        _bench_prefix_proof_tokens=lambda: 0,
        num_hash_lookahead_tokens=0,
        kv_cache_manager=SimpleNamespace(new_step_starts=MagicMock()),
        **attributes,
    )

    def inject(**kwargs):
        calls.append(kwargs)
        return len(kwargs["prompt_lens"])

    stub._bench_inject_prefill = inject
    return stub, calls


def _prefill_point(new=25, cached=40, batch=3, benchmark_id=1, reasons=()):
    return BenchmarkPoint("prefill", benchmark_id, batch, new, cached, list(reasons))


def test_prefill_kv_read_uses_fake_cache_and_measures_immediately():
    stub, calls = _prefill_stub([_prefill_point()], _bench_seq=7)
    stub._bench_cache_fake_prefixes = MagicMock(return_value=True)

    assert stub._bench_step_prefill() is None

    # The measured point carries the prefill provenance stamp.
    assert stub._bench_current_point == _prefill_point(reasons=["prefill_fake_prefix"])
    seeded = stub._bench_cache_fake_prefixes.call_args.kwargs
    assert len(set(seeded["cache_salts"])) == len(set(seeded["content_salts"])) == 3
    assert seeded["prefix_lengths"] == [16, 16, 8]
    stub.kv_cache_manager.new_step_starts.assert_called_once_with()
    assert calls == [
        {
            "prompt_lens": [25, 24, 16],
            "max_tokens": 1,
            "cache_salts": seeded["cache_salts"],
            "expected_kv_read_tokens": [16, 16, 8],
            "content_salts": seeded["content_salts"],
        }
    ]
    assert stub._bench_sync_pending is True


@pytest.mark.parametrize(
    ("allocated", "cached", "reason"),
    [
        (False, 40, "cached_state_unavailable"),
        (True, 40, "cached_state_validation_failed"),
        (True, 0, "vllm:injection_failed"),
    ],
    ids=["pool_too_small", "cache_miss", "no_prefix"],
)
@pytest.mark.parametrize("replica", [False, True], ids=["point", "replica"])
def test_a_prefill_point_that_cannot_be_prepared_ends_the_run_and_a_replica_is_discarded(
    allocated, cached, reason, replica
):
    point = _prefill_point(cached=cached, reasons=[EAGER_WARMUP_REASON] if replica else ["capture"])
    stub, _ = _prefill_stub([point])
    stub._bench_cache_fake_prefixes = MagicMock(return_value=allocated)
    stub._bench_inject_prefill = MagicMock(return_value=0)

    if not replica:
        with pytest.raises(RuntimeError, match=f"^{reason}: ") as failure:
            stub._bench_step_prefill()
        report = stub._bench_failure_report(failure.value)
        assert (report["benchmark_id"], report["reason"], report["origin"]) == (1, reason, "own")
        return
    assert stub._bench_step_prefill() is None
    assert stub._bench_current_point is None and stub._bench_open_point is None
    (record,) = stub._bench_warmup_evidence
    assert (record.kind, record.status) == ("eager_shape", "failed")
    assert record.validation == {"status": "not_performed", "reason": reason}


def _realseed_prefill_stub(points, drop=0, **attributes):
    stub, calls = _prefill_stub(points, _bench_real_prefix=True, **attributes)
    stub._bench_prefix_proof_tokens = lambda: drop
    # Injective, prefix-consistent content: a fresh id per salt, repeated.
    ids: dict[str, int] = {}
    stub._salts_requested = []

    def synthetic(salt, n, *, keep=False):
        stub._salts_requested.append(salt)
        return [ids.setdefault(salt, 100 + len(ids))] * n

    stub._bench_synthetic_token_ids = synthetic
    stub._bench_cache_fake_prefixes = MagicMock(
        side_effect=AssertionError("fake prefix path must not run under real-seed")
    )
    return stub, calls


def _stamped(**point):
    return _prefill_point(reasons=["prefill_real_seed"], **point)


def test_prefill_real_seed_stages_warms_then_measures():
    stub, calls = _realseed_prefill_stub([_prefill_point()])

    # Shot 1: staging computes the seeded prefixes (unbooked, one fixed salt
    # per slot); the stamped point is parked.
    stub._bench_step_prefill()
    chain = stub._bench_rsc[3]
    assert chain["salts"] == ["__bench_rsc_bp3_slot0", "__bench_rsc_bp3_slot1", "__bench_rsc_bp3_slot2"]
    assert calls == [{"prompt_lens": [16, 16, 8], "max_tokens": 1, "cache_salts": chain["salts"]}]
    assert stub._bench_current_point is None
    assert stub._bench_realseed_ready[0] == _stamped()
    assert stub._bench_sync_pending is False

    # Shot 2: same-shape warm pass, unbooked; chain depth recorded.
    stub._bench_step_prefill()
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
    stub._bench_step_prefill()
    measured = calls[2]
    assert measured["prompt_lens"] == [25, 24, 16]
    assert measured["expected_kv_read_tokens"] == [16, 16, 8]
    assert measured["cache_salts"] == chain["salts"]
    assert [p[:8] for p in measured["prompt_token_ids_list"]] == [p[:8] for p in warm["prompt_token_ids_list"]]
    assert any("rswarm" in s for s in stub._salts_requested)
    assert any(":rsm:" in s for s in stub._salts_requested)
    assert measured["prompt_token_ids_list"][0][16:] != warm["prompt_token_ids_list"][0][16:]
    assert stub._bench_current_point == _stamped()
    assert stub._bench_sync_pending is True
    assert stub._bench_realseed_ready is None
    assert stub._bench_realseed_stage == "warm"
    stub._bench_cache_fake_prefixes.assert_not_called()
    # Seeded blocks have a producer (the staging/warm passes), so the fake
    # path's same-step hit guard must not be touched here.
    stub.kv_cache_manager.new_step_starts.assert_not_called()
    assert [(r.kind, r.status) for r in stub._bench_warmup_evidence] == [
        ("real_prefix_seed", "completed"),
        ("real_prefix_shape", "completed"),
    ]


def test_prefill_real_seed_measured_prompt_covers_eagle_drop_block():
    """Under EAGLE/MTP the lookup drops the last matched block, so the chain
    holds kv+drop tokens and the measured prompt must reproduce all of them
    for the hit to come back as exactly kv."""
    stub, calls = _realseed_prefill_stub([_prefill_point(new=48)], drop=8)
    stub._bench_step_prefill()  # staging
    assert calls[0]["prompt_lens"] == [24, 24, 16]
    stub._bench_step_prefill()  # warm
    stub._bench_step_prefill()  # measured
    measured = calls[2]
    chain = stub._bench_rsc[3]
    assert chain["depth"] == [24, 24, 16]
    # new tokens 48 -> [16, 16, 16]; kv 40 -> [16, 16, 8]; prompt = new + kv.
    assert measured["prompt_lens"] == [32, 32, 24]
    assert measured["expected_kv_read_tokens"] == [16, 16, 8]
    prefix_ids = [stub._bench_synthetic_token_ids(s, 1)[0] for s in chain["salts"]]
    for slot, (prompt, seed_len, total) in enumerate(
        zip(measured["prompt_token_ids_list"], [24, 24, 16], [32, 32, 24], strict=True)
    ):
        assert prompt[:seed_len] == [prefix_ids[slot]] * seed_len
        assert len(prompt) == total
        assert prompt[seed_len] != prefix_ids[slot], "tail is fresh content"


def test_prefill_real_seed_reuses_chain_across_points_of_same_batch():
    points = [
        _prefill_point(benchmark_id=1),
        _prefill_point(cached=80, benchmark_id=2),
        _prefill_point(cached=24, benchmark_id=3),
        _prefill_point(new=20, batch=2, benchmark_id=4),
    ]
    stub, calls = _realseed_prefill_stub(points)
    for _ in range(3):  # 1: staging, warm, measured
        stub._bench_step_prefill()
    stub._bench_step_prefill()  # 2: staging with the same salts
    chain = stub._bench_rsc[3]
    assert calls[3]["prompt_lens"] == [32, 24, 24]
    assert calls[3]["cache_salts"] == chain["salts"]
    for _ in range(2):
        stub._bench_step_prefill()
    assert chain["depth"] == [32, 24, 24]
    n = len(calls)
    stub._bench_step_prefill()  # 3: shallower, a chain deeper than the point computes nothing
    assert len(calls) == n and stub._bench_realseed_ready[0] == _stamped(cached=24, benchmark_id=3)
    stub._bench_step_prefill()  # 3: warm
    stub._bench_step_prefill()  # 3: measured
    assert calls[-1]["expected_kv_read_tokens"] == [8, 8, 8]
    assert calls[-1]["cache_salts"] == chain["salts"]
    assert chain["depth"] == [32, 24, 24], "depth is never lowered"
    stub._bench_step_prefill()  # 4: other batch size, own chain
    assert calls[-1]["cache_salts"] == ["__bench_rsc_bp2_slot0", "__bench_rsc_bp2_slot1"]
    assert stub._bench_rsc[2]["depth"] == [0, 0]


def test_prefill_real_seed_staging_that_cannot_be_injected_ends_the_run():
    stub, _ = _realseed_prefill_stub([_prefill_point()])
    stub._bench_inject_prefill = MagicMock(return_value=0)

    with pytest.raises(RuntimeError, match="^cached_state_unavailable: 0 of 3 requests"):
        stub._bench_step_prefill()

    assert stub._bench_open_point == _stamped()
    assert stub._bench_warmup_evidence[0].status == "failed"


def test_prefill_real_seed_validation_miss_restages_once_then_fails():
    stub, calls = _realseed_prefill_stub([_prefill_point()])
    stub._bench_step_prefill()  # staging
    stub._bench_step_prefill()  # warm
    chain = stub._bench_rsc[3]

    def miss(**kwargs):
        calls.append(kwargs)
        stub._bench_wrong_hit = (16, 8)
        return 0 if "expected_kv_read_tokens" in kwargs else len(kwargs["prompt_lens"])

    stub._bench_inject_prefill = miss
    stub._bench_step_prefill()  # measured: hit validation misses
    # Healed: the chain is forgotten and re-staged, the point is parked again.
    assert calls[-1] == {"prompt_lens": [16, 16, 8], "max_tokens": 1, "cache_salts": chain["salts"]}
    assert stub._bench_realseed_ready[0] == _stamped()
    assert stub._bench_realseed_stage == "warm"
    stub._bench_step_prefill()  # warm again
    with pytest.raises(RuntimeError, match="^cached_state_validation_failed: .* a request read 8 cached tokens, pl"):
        stub._bench_step_prefill()  # measured misses again
    assert stub._bench_open_point.benchmark_id == 1
    assert stub._bench_realseed_ready is None
    assert stub._bench_sync_pending is False


def test_prefill_real_seed_waits_for_each_shot_to_drain():
    stub, calls = _realseed_prefill_stub([_prefill_point()], finish_requests=MagicMock())

    def inject(**kwargs):
        calls.append(kwargs)
        for i in range(len(kwargs["prompt_lens"])):
            rid = f"req-{len(calls)}-{i}"
            stub._bench_active_req_ids.add(rid)
            stub.requests[rid] = object()
        return len(kwargs["prompt_lens"])

    stub._bench_inject_prefill = inject

    stub._bench_step_prefill()  # staging injected
    assert len(calls) == 1
    stub._bench_step_prefill()  # requests alive: nothing new
    assert len(calls) == 1 and stub._bench_realseed_stage == "warm"
    stub.requests.clear()  # staging requests finished
    stub._bench_step_prefill()  # cleanup + drain requested
    assert stub._bench_drain_pending is True and len(calls) == 1
    stub._bench_step_prefill()  # drained: warm shot
    assert len(calls) == 2 and stub._bench_realseed_stage == "measure"


def test_prefill_real_seed_parked_point_asks_the_stop_boundary_before_each_shot():
    points = [_prefill_point(), _prefill_point(benchmark_id=2)]
    stub, calls = _realseed_prefill_stub(points)
    asked = []

    def boundary(point_type):
        # The parked point stands in front of the queue, as the next one to start.
        asked.append((point_type, [point.benchmark_id for point in stub._bench_grid]))
        return False

    stub._bench_stop_at_timeout_boundary = boundary
    for _ in range(3):  # staging, warm, measured
        stub._bench_step_prefill()
    assert len(calls) == 3 and stub._bench_sync_pending is True
    assert asked == [("prefill", [1, 2])] * 3
    assert [point.benchmark_id for point in stub._bench_grid] == [2]


@pytest.mark.parametrize("dp_rank", [0, 1])
def test_prefill_real_seed_staging_content_is_measured_prefix(monkeypatch, dp_rank):
    """The staging prompt is built inside _bench_inject_prefill from the
    slot salt; the measured prefix is built in the pending step from the
    same salt. Both must agree token for token (per DP rank)."""
    created = []

    class FakeRequest:
        def __init__(self, request_id, prompt_token_ids, cache_salt, **kwargs):
            self.request_id = request_id
            self.prompt_token_ids = list(prompt_token_ids)
            self.cache_salt = cache_salt
            created.append(self)

    monkeypatch.setattr(scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(scheduler_module, "SamplingParams", lambda **kwargs: object())
    stub, _ = _realseed_prefill_stub([_prefill_point()], _fpm_dp_rank=dp_rank, add_request=MagicMock())
    del stub._bench_inject_prefill  # use the real one
    del stub._bench_synthetic_token_ids  # use the real generator
    stub._bench_cached_kv_read_tokens = lambda req: 16 if len(req.prompt_token_ids) > 16 else 8

    stub._bench_step_prefill()  # staging
    staged = {r.cache_salt: r.prompt_token_ids for r in created}
    stub._bench_active_req_ids.clear()  # staging requests finished
    stub._bench_step_prefill()  # warm
    stub._bench_active_req_ids.clear()
    stub._bench_step_prefill()  # measured
    for req, kv, total in zip(created[-3:], [16, 16, 8], [25, 24, 16], strict=True):
        assert req.prompt_token_ids[:kv] == staged[req.cache_salt][:kv]
        assert len(req.prompt_token_ids) == total
    assert stub._bench_sync_pending is True


# ---------------------------------------------------------------------------
# Injection and the prefix cache
# ---------------------------------------------------------------------------


@pytest.fixture
def created_requests(monkeypatch):
    """The requests the scheduler builds, as stand-ins that keep what they were given."""
    created = []

    class FakeRequest:
        def __init__(self, request_id, prompt_token_ids, cache_salt, **kwargs):
            self.request_id = request_id
            self.prompt_token_ids = prompt_token_ids
            self.cache_salt = cache_salt
            created.append(self)

    monkeypatch.setattr(scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(scheduler_module, "SamplingParams", lambda **kwargs: object())
    return created


def test_bench_inject_prefill_uses_explicit_prompt_token_ids(created_requests):
    stub = _bare_scheduler(
        _bench_seq=4,
        _bench_synthetic_token_ids=MagicMock(side_effect=AssertionError("explicit prompts bypass salt generation")),
        add_request=MagicMock(),
    )

    injected = stub._bench_inject_prefill(
        prompt_lens=[3, 2],
        max_tokens=1,
        cache_salts=["seed-0", "seed-1"],
        prompt_token_ids_list=[(7, 7, 9), [5, 6]],
    )

    assert injected == 2
    assert [r.prompt_token_ids for r in created_requests] == [[7, 7, 9], [5, 6]]
    assert [r.cache_salt for r in created_requests] == ["seed-0", "seed-1"]
    assert stub._bench_prompt_evidence == scheduler_module.bench_record.prompt_evidence([[7, 7, 9], [5, 6]])
    with pytest.raises(ValueError, match="prompt_token_ids_list must match"):
        stub._bench_inject_prefill(prompt_lens=[3], max_tokens=1, prompt_token_ids_list=[[1], [2]])
    with pytest.raises(ValueError, match="entry length"):
        stub._bench_inject_prefill(prompt_lens=[3], max_tokens=1, prompt_token_ids_list=[[1, 2]])


def test_prefill_batch_validation_is_atomic(created_requests):
    stub = _bare_scheduler(
        _bench_seq=4, _bench_cached_kv_read_tokens=MagicMock(side_effect=[16, 8, 16]), add_request=MagicMock()
    )

    injected = stub._bench_inject_prefill(
        prompt_lens=[40, 41, 42],
        max_tokens=1,
        cache_salts=["seed-0", "seed-1", "seed-2"],
        expected_kv_read_tokens=[16, 16, 16],
    )

    assert injected == 0
    assert [request.cache_salt for request in created_requests] == ["seed-0", "seed-1"]
    assert stub._bench_seq == 4
    assert stub._bench_active_req_ids == set()
    stub.add_request.assert_not_called()


def _prefix_cache_stub(allocations, **attributes):
    manager = SimpleNamespace(
        allocate_slots=MagicMock(side_effect=allocations),
        free=MagicMock(),
        reset_prefix_cache=MagicMock(return_value=True),
    )
    return _bare_scheduler(kv_cache_manager=manager, **attributes)


def test_fake_prefix_cache_allocates_caches_and_releases_blocks(created_requests):
    stub = _prefix_cache_stub([object(), object(), object()], _bench_seq=4)

    assert stub._bench_cache_fake_prefixes(prefix_lengths=[16, 16, 8], cache_salts=["salt-0", "salt-1", "salt-2"])

    assert [request.request_id for request in created_requests] == [f"__bench_fake_prefix_{i}" for i in (4, 5, 6)]
    assert [len(request.prompt_token_ids) for request in created_requests] == [16, 16, 8]
    assert stub.kv_cache_manager.allocate_slots.call_args_list == [
        call(request, tokens, full_sequence_must_fit=True, has_scheduled_reqs=index > 0)
        for index, (request, tokens) in enumerate(zip(created_requests, [16, 16, 8], strict=True))
    ]
    assert stub.kv_cache_manager.free.call_args_list == [call(request) for request in created_requests]
    stub.kv_cache_manager.reset_prefix_cache.assert_not_called()
    assert stub._bench_seq == 7


@pytest.mark.parametrize("second", [None, RuntimeError("allocation failed")], ids=["no_room", "error"])
def test_fake_prefix_cache_rolls_back_partial_allocation(created_requests, second):
    stub = _prefix_cache_stub([object(), second])
    prefixes = {"prefix_lengths": [8, 8], "cache_salts": ["salt-0", "salt-1"]}

    if second is None:
        assert stub._bench_cache_fake_prefixes(**prefixes) is False
    else:
        with pytest.raises(RuntimeError, match="allocation failed"):
            stub._bench_cache_fake_prefixes(**prefixes)

    assert stub.kv_cache_manager.free.call_count == 2
    stub.kv_cache_manager.reset_prefix_cache.assert_called_once_with()
    assert stub._bench_seq == 0


def test_benchmark_clear_prefix_cache_is_required_and_idempotent():
    stub = _prefix_cache_stub([], deferred_frees=deque())  # nothing fenced

    assert stub._bench_clear_prefix_cache() is True
    assert stub._bench_clear_prefix_cache() is True

    stub.kv_cache_manager.reset_prefix_cache.assert_called_once_with()
    assert stub._bench_prefix_cache_cleared is True

    failed = _prefix_cache_stub([], deferred_frees=deque())
    failed.kv_cache_manager.reset_prefix_cache.return_value = False
    with pytest.raises(RuntimeError, match="failed to clear synthetic prefix cache"):
        failed._bench_clear_prefix_cache()


# ---------------------------------------------------------------------------
# The end of a run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_benchmark_abort_clears_the_prefix_cache_then_reports_then_deactivates(cleanup_fails):
    calls = MagicMock()
    stub = _bare_scheduler(
        _bench_cleanup_requests=calls.cleanup,
        _bench_clear_prefix_cache=calls.clear,
        _bench_report=calls.report,
        _bench_deactivate=calls.deactivate,
    )
    failure = {
        "benchmark_id": None,
        "reason": "vllm:benchmark_aborted",
        "detail": "RuntimeError: boom",
        "origin": "own",
    }
    if cleanup_fails:
        calls.clear.side_effect = RuntimeError("cache still referenced")
        with pytest.raises(RuntimeError, match="synthetic prefix-cache cleanup failed"):
            stub._bench_abort(RuntimeError("boom"))
    else:
        stub._bench_abort(RuntimeError("boom"))

    assert calls.mock_calls == [
        call.cleanup(),
        # An abort has no later benchmark step to retry from, so it must attempt
        # the reset even while released blocks are still fenced.
        call.clear(allow_pending=True),
        # No ``end``: the launcher never released this run.
        call.report("failed", {**failure, "end": None}),
        call.deactivate(),
    ]


def test_a_failure_report_names_the_open_point_and_describes_a_replica():
    failure = scheduler_module._BenchmarkFailure("cached_state_unavailable", "no room")
    stub = _bare_scheduler(_bench_open_point=_prefill_point(benchmark_id=7), _bench_peer_failed=True)
    assert stub._bench_failure_report(failure) == {
        "benchmark_id": 7,
        "reason": "cached_state_unavailable",
        "detail": "no room",
        "origin": "peer",
    }

    # The id of a replica is no id of the plan.
    stub._bench_open_point = _prefill_point(benchmark_id=99, reasons=[EAGER_WARMUP_REASON])
    report = stub._bench_failure_report(failure)
    assert report["benchmark_id"] is None
    assert report["detail"] == (
        "eager warm-up replica (prefill, batch_size 3, total_prefill_tokens 25, total_kv_read_tokens 40): no room"
    )


def test_benchmark_done_clears_the_cache_and_agrees_with_the_group_before_it_reports_the_end():
    calls = MagicMock()
    calls.clear.return_value = True  # nothing fenced
    calls.sync.synchronize_cleanup.return_value = None
    stub = _bare_scheduler(
        _bench_phase=_BenchPhase.DONE,
        _bench_go_monotonic=0.0,
        _bench_clear_prefix_cache=calls.clear,
        _bench_synchronizer=calls.sync,
        _bench_end_payload=lambda: "payload",
        _bench_report=calls.report,
        _bench_deactivate=calls.deactivate,
    )

    assert stub._bench_step() is None

    assert calls.mock_calls == [
        call.clear(),
        # The cleanup round carries the state of GPU timing: None, it is not invalid on this rank.
        call.sync.synchronize_cleanup(None),
        call.report("end", "payload"),
        call.deactivate(),
    ]


# ---------------------------------------------------------------------------
# The save of a point
# ---------------------------------------------------------------------------


def _save_stub(point, passes, **attributes):
    """A scheduler whose current point has run ``passes``, on the host clock."""
    return _bare_scheduler(
        **{
            "_bench_open_point": point,
            "_bench_current_point": point,
            "_bench_current_passes": [(record, None) for record in passes],
            "_bench_expected_points": 2,
            "_bench_prompt_evidence": {"sha256": "0" * 64, "requests": point.batch_size},
            "_bench_skip_reason": "dense_model_content_insensitive",
            **attributes,
        }
    )


def _decode_point(total=48, batch=3, **values):
    return BenchmarkPoint("decode", **{"benchmark_id": 1, "batch_size": batch, "total_kv_read_tokens": total, **values})


def _steady_passes(*contexts, batch=3):
    """An admission pass and the steady ones after it, by their context totals."""
    return [
        _pass(num_decode=batch, context=context, index=index, start=1.0 + 0.01 * index, steady=index > 0)
        for index, context in enumerate(contexts)
    ]


@pytest.mark.parametrize(
    ("point", "passes", "planned", "reason"),
    [
        (_prefill_point(24, 48), [_pass(3, 24, 48)], 1, None),
        (_prefill_point(24, 48), [_pass(2, 24, 48)], 1, "measured_batch_size_mismatch"),
        (_prefill_point(24, 48), [_pass(3, 23, 48)], 1, "measured_prefill_tokens_mismatch"),
        (_prefill_point(24, 48), [_pass(3, 24, 40)], 1, "measured_kv_read_mismatch"),
        (_decode_point(), _steady_passes(45, 48), 2, None),
        (_decode_point(), _steady_passes(45, 48, 51, 54), 4, None),
        # Fewer repeats than planned still measure the coordinate.
        (_decode_point(), _steady_passes(45, 48), 4, None),
        (_decode_point(), _steady_passes(30, 32, batch=2), 2, "measured_batch_size_mismatch"),
        (_decode_point(), _steady_passes(45, 47), 2, "measured_decode_context_mismatch"),
        # The admission pass alone: the steady one never came before the deadline.
        (_decode_point(), _steady_passes(45), 2, "measured_decode_context_mismatch"),
        (_decode_point(), _steady_passes(45), 4, "measured_decode_context_mismatch"),
        (_decode_point(), [], 2, "no_step_record_before_deadline"),
        (_prefill_point(24, 48), [], 1, "no_step_record_before_deadline"),
    ],
)
def test_a_point_is_reported_when_its_kept_pass_is_the_planned_one_and_ends_the_run_otherwise(
    point, passes, planned, reason
):
    stub = _save_stub(point, passes, _bench_expected_passes=planned)

    if reason is not None:
        with pytest.raises(RuntimeError, match=f"^{reason}: rank 0 measured "):
            stub._bench_save_current_point()
        # The failure is about this point.
        assert stub._bench_open_point is point and stub.reported == []
        return
    stub._bench_save_current_point()

    ((kind, payload),) = stub.reported
    assert kind == "measured"
    assert payload["point"] == asdict(point)
    record = payload["rank_fpms"][0]
    assert record["vllm"]["planned_samples"] == planned and len(record["samples"]) == len(passes)
    assert record["vllm"]["preparation"] == {"completed_points_before": 0, "warmup_records_before": 0}
    if point.point_type == "decode":
        assert (payload["state"], payload["state_method"]) == ("synthetic", "skip:dense_model_content_insensitive")
        assert record["estimate"]["sample_indices"] == list(range(1, len(passes)))
    assert stub._bench_completed_points == 1
    assert stub._bench_open_point is None and stub._bench_current_point is None
    assert stub._bench_current_passes == [] and stub._bench_point_deadline == 0.0


@pytest.mark.parametrize("context", [48, 47], ids=["right_shape", "wrong_shape"])
def test_a_replica_is_discarded_whatever_it_measured(context):
    point = _decode_point(benchmark_id=9, sample_reasons=[EAGER_WARMUP_REASON])
    stub = _save_stub(point, _steady_passes(45, context), _bench_expected_passes=2)
    stub._bench_begin_warmup("eager_shape", asdict(point), eager=True)

    stub._bench_save_current_point()

    assert stub.reported == [] and stub._bench_completed_points == 0
    assert stub._bench_current_point is None and stub._bench_open_point is None
    (record,) = stub._bench_warmup_evidence
    passed = context == 48
    assert record.status == ("completed" if passed else "failed")
    assert record.validation == {
        "status": "passed" if passed else "failed",
        "reason": None if passed else "measured_decode_context_mismatch",
        "scope": "attention_dp_group",
        "failed_dp_rank": None if passed else 0,
    }


def test_records_of_other_ranks_or_points_are_a_fault_of_the_exchange():
    point = _decode_point()
    stub = _bare_scheduler(_bench_dp_size=2)
    good = [{"dp_rank": rank, "fpms": [{"counter_id": 1, "dp_rank": rank}]} for rank in (0, 1)]
    assert list(stub._bench_rank_records(point, good)) == [0, 1]
    with pytest.raises(RuntimeError, match="result ranks do not match"):
        stub._bench_rank_records(point, good[:1])
    for wrong in ([{"counter_id": 2, "dp_rank": 1}], [{"counter_id": 1, "dp_rank": 0}], good[1]["fpms"] * 2):
        with pytest.raises(RuntimeError, match="exactly one step record of the point: benchmark_id=1 rank=1"):
            stub._bench_rank_records(point, [good[0], {"dp_rank": 1, "fpms": wrong}])


def test_a_rank_that_misses_its_steady_pass_traverses_the_exchange_and_fails_the_point_with_its_peer():
    """The short rank must still enter ``collect_result``, so that the whole group leaves it together."""
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    synchronizers = [
        scheduler_module._BenchmarkSynchronizer(dp_rank=rank, dp_size=2, timeout=5, endpoint=endpoint, run_id="run")
        for rank in (0, 1)
    ]
    contexts = [(45,), (45, 48)]
    errors = {}

    def save(rank):
        stub = _save_stub(
            _decode_point(),
            _steady_passes(*contexts[rank]),
            _bench_expected_passes=2,
            _bench_synchronizer=synchronizers[rank],
            _bench_dp_size=2,
            _fpm_dp_rank=rank,
        )
        try:
            stub._bench_save_current_point()
        except RuntimeError as error:
            errors[rank] = (error.reason, stub._bench_peer_failed, stub.reported)

    follower = threading.Thread(target=save, args=(1,))
    follower.start()
    try:
        save(0)
        follower.join(timeout=10)
        assert not follower.is_alive(), "rank1 deadlocked in collect_result"
    finally:
        for synchronizer in reversed(synchronizers):
            synchronizer.close()

    # Both ranks judge the same records: each fails for the point, and neither because of its peer.
    assert errors == dict.fromkeys((0, 1), ("measured_decode_context_mismatch", False, []))


# ---------------------------------------------------------------------------
# Deadlines of a point
# ---------------------------------------------------------------------------


def test_decode_point_with_no_pass_stops_waiting_at_deadline(monkeypatch):
    stub = _save_stub(_decode_point(), [], _bench_active_req_ids={"request"}, _bench_point_deadline=1.0)
    stub._bench_save_current_point = MagicMock(side_effect=RuntimeError("no pass"))
    monkeypatch.setattr(scheduler_module.time, "monotonic", lambda: 2.0)

    with pytest.raises(RuntimeError, match="no pass"):
        stub._bench_step_decode()
    stub._bench_save_current_point.assert_called_once_with()


def _prefill_deadline_stub(monkeypatch, *, deadline: float, now: float, replica: bool = False):
    """A prefill point without a sample whose request is still alive, at host-clock time ``now``."""
    point = _prefill_point(16, 0, 1, benchmark_id=4, reasons=[EAGER_WARMUP_REASON] if replica else [])
    stub = _save_stub(
        point,
        [],
        _bench_active_req_ids={"request"},
        requests={"request": object()},
        _bench_point_deadline=deadline,
        _bench_cleanup_requests=MagicMock(side_effect=AssertionError("the request is alive: not reached")),
    )
    monkeypatch.setattr(scheduler_module.time, "monotonic", lambda: now)
    return stub


def test_a_prefill_replica_without_a_sample_is_discarded_once_at_its_deadline_while_its_request_lives(monkeypatch):
    stub = _prefill_deadline_stub(monkeypatch, deadline=1.0, now=2.0, replica=True)

    # The second pass finds the request still alive: nothing new is injected and nothing is saved again.
    for _ in range(2):
        assert stub._bench_step_prefill() is None
        assert len(stub._bench_warmup_evidence) == 1
    assert stub._bench_active_req_ids == {"request"}


def test_a_prefill_point_without_a_sample_ends_the_run_at_its_deadline_and_not_before(monkeypatch):
    waiting = _prefill_deadline_stub(monkeypatch, deadline=3.0, now=2.0)
    assert waiting._bench_step_prefill() is None
    assert waiting._bench_current_point is not None

    late = _prefill_deadline_stub(monkeypatch, deadline=1.0, now=2.0)
    with pytest.raises(RuntimeError, match="^no_step_record_before_deadline: rank 0 measured no pass"):
        late._bench_step_prefill()


def test_prefill_point_past_its_deadline_takes_the_flush_step_of_its_attention_dp_peers_first(monkeypatch):
    """With GPU timing under attention DP the ranks that have their sample take a flush step before the result
    exchange. A rank past the deadline without a sample takes it too, and is saved when that wait is over."""
    stub = _prefill_deadline_stub(monkeypatch, deadline=1.0, now=2.0)
    stub._bench_gpu_begin_wait = MagicMock(return_value=True)
    stub._bench_save_current_point = MagicMock()

    assert stub._bench_step_prefill() is None

    stub._bench_gpu_begin_wait.assert_called_once_with()
    stub._bench_save_current_point.assert_not_called()


def test_an_empty_step_clears_the_previous_output_anchor(monkeypatch):
    """The steady sample of a decode point is timed from the previous output only when that output was the
    step before it: an empty step in between clears the anchor."""
    stub = _save_stub(
        _decode_point(),
        _steady_passes(45),
        _bench_expected_passes=2,
        _last_update_time=20.0,
        _cleanup_finished=MagicMock(),
    )
    assert stub._bench_steady_pass_expected() is True
    monkeypatch.setattr(scheduler_module.AsyncScheduler, "update_from_output", lambda *_: "parent-result")
    output = SimpleNamespace(total_num_scheduled_tokens=0)

    assert stub.update_from_output(output, object()) == "parent-result"

    assert stub._last_update_time == 0.0
    stub._cleanup_finished.assert_called_once_with(output)
    # Without the anchor a steady decode sample falls back to the window from its own schedule stamp.
    assert stub._bench_steady_pass_expected() is False


def test_only_the_second_pass_of_a_decode_point_is_steady():
    def steady(point, passes, planned):
        stub = _save_stub(point, passes, _bench_expected_passes=planned, _last_update_time=100.0)
        return stub._bench_steady_pass_expected()

    assert steady(_decode_point(), _steady_passes(45), 2) is True
    assert steady(_decode_point(), [], 2) is False  # the admission pass itself
    assert steady(_decode_point(), _steady_passes(45), 1) is False
    assert steady(_prefill_point(), [_pass(3, 25, 40)], 2) is False


# ---------------------------------------------------------------------------
# Steady-state decode measurement (two-step points)
# ---------------------------------------------------------------------------


def _steady_injection_stub(point: BenchmarkPoint, **attributes):
    """A scheduler in front of one decode point; the injection itself is captured."""
    return _bare_scheduler(
        **{
            "_bench_grid": deque([point]),
            "_bench_expected_points": 1,
            "_bench_skip_reason": "dense_model_content_insensitive",
            "deferred_frees": deque(),  # nothing fenced
            "_bench_inject_fake_decode": MagicMock(
                return_value=SimpleNamespace(total_num_scheduled_tokens=point.batch_size)
            ),
            **attributes,
        }
    )


def test_decode_injection_admits_one_token_short():
    point = _decode_point(128, 2, benchmark_id=5)
    stub = _steady_injection_stub(point)

    output = stub._bench_step_decode()

    assert output is not None
    stub._bench_inject_fake_decode.assert_called_once_with([63, 63])
    assert stub._bench_admission_kv_tokens == 126
    assert stub._bench_extra_steps_left == 1
    assert stub._bench_expected_passes == 2
    # The point keeps the coordinate of the plan, and a point that no warm-up was planned for gets no stamp.
    assert stub._bench_current_point is point
    assert (point.total_kv_read_tokens, point.sample_reasons) == (128, [])
    assert stub._bench_sync_pending is True


def test_a_point_at_the_floor_admits_one_token_for_each_request():
    # The plan names the coordinate that the steady step measures: two tokens for each request.
    stub = _steady_injection_stub(_decode_point(8, 4))

    assert stub._bench_step_decode() is not None

    stub._bench_inject_fake_decode.assert_called_once_with([1, 1, 1, 1])
    assert stub._bench_admission_kv_tokens == 4


@pytest.mark.parametrize(
    ("total", "skip_reason", "max_model_len", "free_blocks", "watermark", "steps"),
    [
        (999, "dense_model_content_insensitive", 4096, 1000, 0, 1),
        (1000, "dense_model_content_insensitive", 4096, 1000, 0, 3),
        # A request for synthetic contexts is never repeated.
        (1000, "flag_off", 4096, 1000, 0, 1),
        # The model length leaves room for two steps: 500 tokens and two more, below 504.
        (1000, "dense_model_content_insensitive", 503, 1000, 0, 2),
        # The pool does not hold the repeats, or only without its watermark.
        (1000, "dense_model_content_insensitive", 4096, 60, 0, 1),
        (1000, "dense_model_content_insensitive", 4096, 65, 0, 3),
        (1000, "dense_model_content_insensitive", 4096, 65, 3, 1),
    ],
    ids=["below_the_threshold", "at_the_threshold", "flag_off", "model_length", "small_pool", "enough", "watermark"],
)
def test_a_synthetic_point_is_repeated_from_the_threshold_on(
    total, skip_reason, max_model_len, free_blocks, watermark, steps
):
    cache = {"block_tokens": 16, "managers": []}
    stub = _steady_injection_stub(
        _decode_point(total, 2),
        _bench_repeat_threshold=1000,
        _bench_skip_reason=skip_reason,
        _bench_max_model_len=max_model_len,
        _bench_cache=cache,
        kv_cache_manager=SimpleNamespace(
            watermark_blocks=watermark, block_pool=SimpleNamespace(get_num_free_blocks=lambda: free_blocks)
        ),
    )

    assert stub._bench_step_decode() is not None

    assert (stub._bench_extra_steps_left, stub._bench_expected_passes) == (steps, steps + 1)


def test_zero_request_decode_injection_ends_the_run_immediately():
    point = _decode_point()
    stub = _steady_injection_stub(
        point,
        _bench_cleanup_requests=MagicMock(),
        _bench_inject_fake_decode=MagicMock(return_value=SimpleNamespace(total_num_scheduled_tokens=0)),
    )

    with pytest.raises(RuntimeError, match="^vllm:injection_failed: 0 of 3 decode requests fit the pool"):
        stub._bench_step_decode()

    stub._bench_cleanup_requests.assert_called_once_with()
    assert stub._bench_open_point is point


def test_steady_step_dispatch_then_wait_then_save():
    stub = _bare_scheduler(_bench_active_req_ids={"__bench_0"}, _bench_extra_steps_left=1, _bench_expected_passes=2)
    steady_output = object()
    stub._bench_make_steady_step = MagicMock(return_value=steady_output)

    assert stub._bench_step_decode() is steady_output
    assert stub._bench_extra_steps_left == 0

    # Only the admission pass has arrived: keep waiting, no save.
    stub._bench_save_current_point = MagicMock()
    stub._bench_current_passes = [("admission", None)]
    assert stub._bench_step_decode() is None
    stub._bench_save_current_point.assert_not_called()

    # Second (steady) pass arrived: save and enter drain.
    stub._bench_current_passes = [("admission", None), ("steady", None)]
    stub._bench_cleanup_requests = MagicMock()
    assert stub._bench_step_decode() is None
    stub._bench_save_current_point.assert_called_once_with()
    assert stub._bench_drain_pending is True


def test_steady_step_unavailable_waits_out_the_deadline():
    stub = _bare_scheduler(
        _bench_active_req_ids={"__bench_0"},
        _bench_current_passes=[("admission", None)],
        _bench_extra_steps_left=1,
        _bench_expected_passes=2,
        _bench_make_steady_step=MagicMock(return_value=None),
        _bench_save_current_point=MagicMock(),
        _bench_cleanup_requests=MagicMock(),
    )

    # Builder failed: no dispatch, no save, state intact for a retry.
    assert stub._bench_step_decode() is None
    stub._bench_save_current_point.assert_not_called()
    assert stub._bench_extra_steps_left == 1

    # Once the deadline passes, the point flows into the normal save path
    # (where the admission pass alone fails shape validation).
    stub._bench_point_deadline = time.monotonic() - 1.0
    assert stub._bench_step_decode() is None
    stub._bench_save_current_point.assert_called_once_with()


def _running_request(index=0):
    return SimpleNamespace(
        request_id=f"__bench_{index}",
        num_computed_tokens=63 + index,
        num_output_tokens=0,
        num_output_placeholders=1,
        is_finished=lambda: False,
    )


def test_make_steady_step_builds_production_shaped_output():
    requests = [_running_request(index) for index in range(2)]
    blocks = MagicMock()
    blocks.get_block_ids.return_value = None
    kv = MagicMock()
    kv.allocate_slots.return_value = blocks
    kv.num_kv_cache_groups = 1
    stub = _bare_scheduler(
        running=requests,
        _bench_active_req_ids={request.request_id for request in requests},
        kv_cache_manager=kv,
        num_lookahead_tokens=0,
        needs_kv_cache_zeroing=False,
        finished_req_ids=set(),
        connector=None,
        ec_connector=None,
    )

    output = stub._bench_make_steady_step()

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
    kv = MagicMock()
    kv.allocate_slots.return_value = None
    stub = _bare_scheduler(
        running=[_running_request()], _bench_active_req_ids={"__bench_0"}, kv_cache_manager=kv, num_lookahead_tokens=0
    )

    assert stub._bench_make_steady_step() is None
