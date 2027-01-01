# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_vllm_instrumented_scheduler.py at
# 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.
"""Unit tests of ``runtime/vllmbench_scheduler.py``: what a run reports, from the start of the engine to every way
a run can fail, and the prompts of a run.

The first part drives the production scheduler with the FAKE engines of ``test_fpm_vllmbench_scheduler.py`` and reads
its report files as the launcher does. In the second part the content of a measured prompt depends on its point, its
rank and its slot, and on nothing that ran before; its prefix tests use vLLM's real KV-cache manager and block hashes
on the CPU. They need vLLM and skip as a whole where it is not installed.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import random
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.unit.collector._real_vllm import require_real_vllm

require_real_vllm()

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import KVCacheConfig

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import selfbench_contract as contract
import vllmbench_record as record_module
import vllmbench_reports as reports_module
import vllmbench_scheduler as scheduler_module
import vllmbench_worker as worker_module
from vllmbench_scheduler import EAGER_WARMUP_REASON, BenchmarkPoint, _BenchPhase

from . import test_fpm_vllmbench_scheduler as engines_module

# The autouse fixture applies to the tests of this module once it is in its namespace.
from .test_fpm_vllmbench_scheduler import (
    _CAPTURED_GPU_POINTS,
    _GPU_POINTS,
    _HAS_ITERATION_RECORDS,
    _bare_scheduler,
    _benchmark,
    _dp_run,
    _FakeEngineCore,
    _FakeWorkerTimer,
    _gpu_run,
    _make_full_attention_group,
    _model_config,
    _pass,
    _read_reports,
    _real_scheduler,
    _Reports,
    _request,
    _vllm_logs_reach_caplog,  # noqa: F401
    needs_iteration_records,
    tiny_model_config,  # noqa: F401
)
from .test_fpm_vllmbench_scheduler_grid import (
    _expire,
    _make_every_shape_eager,
    _moe_request,
    _with_dataset,
    tiny_moe_model_config,  # noqa: F401
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# The start of the engine: the clock, and a benchmark that is refused
# ---------------------------------------------------------------------------


def _decided(monkeypatch, *, clock, version="0.35.0", gate=True, collect_stats=True, clock_reason=None):
    """A scheduler that has decided its clock from FAKE facts of vLLM. ``gate`` gives the config the property
    ``gpu_iteration_timing``, which vLLM has from 0.35.0 on."""
    monkeypatch.setattr(scheduler_module.vllm, "__version__", version)
    stub = _bare_scheduler(collect_stats=collect_stats)
    stub._bench_config = SimpleNamespace(clock=clock, clock_reason=clock_reason)
    vllm_config = SimpleNamespace(observability_config=SimpleNamespace(enable_logging_iteration_details=True))
    if gate:
        vllm_config.gpu_iteration_timing = True
    stub._bench_gpu_decide(vllm_config)
    return stub


@pytest.mark.parametrize("clock", ["auto", "cuda-event"])
def test_a_rank_times_on_the_gpu_where_vllm_offers_it(monkeypatch, clock):
    stub = _decided(monkeypatch, clock=clock)

    assert (stub._bench_gpu_decision.requested, stub._bench_gpu_decision.enabled) == (clock, True)
    # The hand-built steps get iteration details under the parent's own conditions, where the installed vLLM has the
    # classes for them.
    has_details = scheduler_module.IterationDetails is not None
    assert (stub._bench_details_on, stub._bench_details_workload) == (has_details, True)


@pytest.mark.parametrize(
    ("facts", "reason"),
    [
        ({"clock": "host"}, "disabled_by_flag"),
        ({"clock": "host", "clock_reason": "gate:collect_stats"}, "gate:collect_stats"),
        ({"clock": "auto", "version": "0.34.0"}, "vllm_version_below_0.35.0"),
        ({"clock": "auto", "gate": False}, "gate:gpu_iteration_timing_missing"),
        ({"clock": "auto", "collect_stats": False}, "gate:collect_stats"),
        # What this engine finds itself is not replaced: the launcher chose no clock here.
        ({"clock": "auto", "version": "0.34.0", "clock_reason": "of the launcher"}, "vllm_version_below_0.35.0"),
    ],
)
def test_a_rank_stays_on_the_host_clock_and_says_why(monkeypatch, facts, reason):
    assert _decided(monkeypatch, **facts)._bench_timing_report() == {"enabled": False, "reason": reason}


@pytest.mark.parametrize("word", ["gpu", "cuda_event", 1])
def test_a_clock_word_that_is_not_of_the_timing_module_is_refused(monkeypatch, word):
    with pytest.raises(ValueError, match="timing source must be one of auto, cuda-event, host"):
        _decided(monkeypatch, clock=word)


@needs_iteration_records
def test_one_rank_takes_a_dummy_record_for_a_violation(tiny_model_config, tmp_path):  # noqa: F811
    """Only an engine with data-parallel ranks runs dummy batches."""
    scheduler = _real_scheduler(tiny_model_config, tmp_path)

    scheduler._bench_gpu.ingest([SimpleNamespace(iteration_index=0, is_dummy=True)])

    assert scheduler._bench_gpu.invalid_reason == "unexpected_dummy_record:index=0"
    scheduler._bench_deactivate()


_REFUSALS = {
    "the_gpu_clock_is_missing": (
        {"clock": "cuda-event"},
        "vllm:gpu_timing_unavailable",
        "vllm_version_below_0.35.0",
    ),
    "an_unknown_clock": (
        {"clock": "gpu"},
        "engine_refused",
        "ValueError: timing source must be one of auto, cuda-event, host",
    ),
    "random_states_without_their_worker": (
        {"options": {"recurrent_state": "random"}},
        "engine_refused",
        "ValueError: Random KDA benchmarking requires BenchmarkWorker on every rank",
    ),
    # No prompt could be drawn from it: the first token id is left out.
    "a_vocabulary_of_one_token": (
        {"vocab_size": 1},
        "vllm:engine_facts_unreadable",
        "ValueError: the model has a vocabulary of 1 tokens",
    ),
    "a_fact_that_raises": (
        {"snapshot": RuntimeError("no such field")},
        "vllm:engine_facts_unreadable",
        "RuntimeError: no such field",
    ),
    "a_fact_that_is_no_json": (
        {"snapshot": {"dtype": float("nan")}},
        "engine_refused",
        "ValueError: the report 'facts'",
    ),
}


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("case", _REFUSALS)
def test_a_rank_that_cannot_start_says_why_in_its_one_report(tmp_path, monkeypatch, case, rank):
    """The exception ends the engine start, where vLLM says only that EngineCore failed. The reason must be in the
    report of the rank, of every rank alike."""
    changes, reason, text = _REFUSALS[case]
    changes = dict(changes)
    monkeypatch.setattr(scheduler_module.vllm, "__version__", "0.34.0")
    (tmp_path / "model").mkdir()
    model_config = _model_config(tmp_path / "model", vocab_size=changes.pop("vocab_size", 1000))
    snapshot = changes.pop("snapshot", None)
    if snapshot is not None:
        fake = {"side_effect": snapshot} if isinstance(snapshot, Exception) else {"return_value": snapshot}
        monkeypatch.setattr(scheduler_module.bench_engine, "snapshot", MagicMock(**fake))
    request = _request(tmp_path, points=_GPU_POINTS, ranks=2, engine={"options": {"vllm": changes.pop("options", {})}})
    benchmark = _benchmark(tmp_path, request, **changes)

    # The report names the type of the exception too: the text of a KeyError is only the key.
    with pytest.raises(Exception, match=re.escape(text.removeprefix("ValueError: "))):
        _real_scheduler(model_config, tmp_path, benchmark=benchmark, rank=rank)

    reports = _Reports(benchmark, ranks=2)
    assert reports.order(rank) == ["refused"] and reports.order(1 - rank) == []
    assert reports.refused[rank]["reason"] == reason and text in reports.refused[rank]["text"]


def test_a_refused_rank_opened_no_socket_to_its_peers_and_started_no_gc_policy(
    tiny_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(scheduler_module.vllm, "__version__", "0.34.0")
    synchronizer, policy = MagicMock(), MagicMock()
    monkeypatch.setattr(scheduler_module, "_BenchmarkSynchronizer", synchronizer)
    monkeypatch.setattr(worker_module, "start_gc_policy", policy)
    benchmark = _benchmark(tmp_path, _request(tmp_path, points=_GPU_POINTS, ranks=2, clock="gpu"))

    with pytest.raises(RuntimeError, match="^vllm:gpu_timing_unavailable: "):
        _real_scheduler(tiny_model_config, tmp_path, benchmark=benchmark, rank=1)

    synchronizer.assert_not_called()
    policy.assert_not_called()


def test_a_refusal_that_cannot_be_reported_is_still_the_error_of_the_engine(
    tiny_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
    caplog,
):
    monkeypatch.setattr(scheduler_module.vllm, "__version__", "0.34.0")
    monkeypatch.setattr(reports_module.ReportWriter, "write", MagicMock(side_effect=OSError("read-only")))

    with caplog.at_level("ERROR"), pytest.raises(RuntimeError, match="vllm_version_below_0.35.0"):
        _real_scheduler(tiny_model_config, tmp_path, timing_source="cuda-event")

    assert "Failed to report why the benchmark does not start" in caplog.text


# ---------------------------------------------------------------------------
# The hold
# ---------------------------------------------------------------------------


def _run_ranks(model_config, tmp_path, monkeypatch, ranks, *, timers=None, prepare=None, batch_queue=True, **config):
    """A run of one or two ranks; (error of each rank, reports, timers). ``prepare`` gets the schedulers by rank."""
    timers = tuple(_FakeWorkerTimer() for _ in range(ranks)) if timers is None else timers
    if ranks > 1:
        if "benchmark" not in config:
            config["ranks"] = ranks
        engines, reports = _dp_run(
            model_config, tmp_path, monkeypatch, timers, prepare=prepare, async_scheduling=batch_queue, **config
        )
        return [engine.error for engine in engines], reports, timers
    scheduler = _real_scheduler(model_config, tmp_path, async_scheduling=batch_queue, **config)
    if prepare is not None:
        prepare({0: scheduler})
    error = None
    try:
        _FakeEngineCore(scheduler, timers[0], batch_queue=batch_queue).run()
    except Exception as raised:
        error = raised
    reports = _read_reports(scheduler)
    if error is None:
        reports.hold()
    return [error], reports, timers


@pytest.mark.parametrize("batch_queue", [True, False], ids=["batch_queue", "sync"])
@pytest.mark.parametrize("ranks", [1, 2])
def test_no_rank_runs_a_step_before_the_release(
    tiny_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
    ranks,
    batch_queue,
):
    """The launcher takes its time between the plan and the release. The engine goes on with empty passes, and its
    worker runs nothing at all: no step, no dummy batch and no request of the benchmark."""
    timers = tuple(_FakeWorkerTimer() for _ in range(ranks))
    schedulers, seen = {}, []
    release = engines_module._release

    def release_late(scheduler):
        if scheduler._bench_phase is _BenchPhase.HOLD and all(s._bench_plan for s in schedulers.values()):
            seen.append(
                [(s._bench_phase, s._bench_forward_index, len(s.requests)) for s in schedulers.values()]
                # ``calls`` counts the forward passes of the worker, real and dummy.
                + [timer.calls for timer in timers]
            )
            if len(seen) == 50:
                release(scheduler)

    monkeypatch.setattr(engines_module, "_release", release_late)

    errors, reports, _ = _run_ranks(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        ranks,
        timers=timers,
        prepare=schedulers.update,
        batch_queue=batch_queue,
    )

    assert errors == [None] * ranks
    held = [(_BenchPhase.HOLD, 0, 0)] * ranks + [0] * ranks
    assert len(seen) >= 50 and all(state == held for state in seen[:50])
    assert len(reports.measured) == 4
    for rank in range(ranks):
        # The time of the run starts with the release.
        assert reports.end[rank]["elapsed_seconds"] <= reports.end[rank]["at"] - reports.plan[rank]["at"]


def test_ranks_that_see_the_release_at_different_times_start_together(
    tiny_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """The release is a file, and each rank looks at it on its own. The rank that sees it first waits in the grid
    round and runs no step alone."""
    read_go = scheduler_module.read_go
    schedulers, released, at_start = {}, [], {}

    def late_on_rank_1(*args):
        if not read_go(*args):
            return False
        rank = threading.current_thread().rank
        released.append(time.monotonic())
        if rank == 1 and time.monotonic() < released[0] + 0.2:
            return False
        at_start.setdefault(rank, [(s._bench_phase, len(s.requests)) for s in schedulers.values()])
        return True

    monkeypatch.setattr(scheduler_module, "read_go", late_on_rank_1)

    errors, reports, _ = _run_ranks(tiny_model_config, tmp_path, monkeypatch, 2, prepare=schedulers.update)

    assert errors == [None, None] and len(reports.measured) == 4
    assert at_start == dict.fromkeys((0, 1), [(_BenchPhase.HOLD, 0)] * 2)


@pytest.mark.parametrize("wrong", ["run_id", "digest"])
@pytest.mark.parametrize("ranks", [1, 2])
def test_a_release_of_another_run_or_plan_ends_the_run_without_a_step(
    tiny_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
    ranks,
    wrong,
):
    def release_wrongly(scheduler):
        if scheduler._bench_phase is _BenchPhase.HOLD and scheduler._bench_plan is not None:
            config = scheduler._bench_config
            go = {"run_id": config.run_id, "digest": scheduler._bench_plan.digest, wrong: "f" * 64}
            reports_module.write_go(config.reports, go["run_id"], go["digest"])

    monkeypatch.setattr(engines_module, "_release", release_wrongly)

    errors, reports, timers = _run_ranks(tiny_model_config, tmp_path, monkeypatch, ranks)

    assert all(errors) and [timer.calls for timer in timers] == [0] * ranks
    # With two ranks one of them may be gone before it looks at the file.
    assert reports.failed
    for rank, failed in reports.failed.items():
        assert reports.order(rank) == ["facts", "plan", "failed"]
        assert (failed["reason"], failed["origin"]) == ("vllm:benchmark_aborted", "own")
        assert (failed["benchmark_id"], failed["end"]) == (None, None)
        assert f"go.json: {wrong} is " in failed["detail"]


def test_ranks_with_different_limits_plan_and_run_the_same_points(
    tiny_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """The limits of the plan are the smallest of the group, whichever rank has them."""

    def prepare(schedulers):
        # The token budget stays the same: a rank with a smaller one would cut the global warm-up into more steps.
        schedulers[1].max_model_len = 300
        schedulers[1].max_num_running_reqs = 6
        available = schedulers[0]._bench_available_blocks
        schedulers[0]._bench_available_blocks = lambda: available() - 500

    errors, reports, _ = _run_ranks(tiny_model_config, tmp_path, monkeypatch, 2, prepare=prepare, points=None)

    assert errors == [None, None]
    assert reports.plan[0]["planning"] == reports.plan[1]["planning"]
    assert reports.plan[0]["planning"]["limits"] == {
        "max_model_len": 300,
        "max_num_scheduled_tokens": 128,
        "max_num_running_reqs": 6,
        "usable_blocks_without_watermark": 1499,
        "usable_blocks_with_watermark": 1499,
    }
    assert len(reports.measured) == reports.plan[0]["expected_points"] > 10
    assert max(row["point"]["batch_size"] for row in reports.measured) == 6


# ---------------------------------------------------------------------------
# The order of the reports
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_queue", [True, False], ids=["batch_queue", "sync"])
@pytest.mark.parametrize("budget", [False, True], ids=["complete", "budget"])
@pytest.mark.parametrize("ranks", [1, 2])
def test_the_reports_of_a_run_and_their_order(
    tiny_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
    ranks,
    budget,
    batch_queue,
):
    def prepare(schedulers):
        scheduler = schedulers[0]
        step = scheduler._bench_step

        def watched():
            point = scheduler._bench_current_point
            if budget and point is not None and point.benchmark_id == 3:
                _expire(scheduler)
            return step()

        scheduler._bench_step = watched

    errors, reports, _ = _run_ranks(
        tiny_model_config, tmp_path, monkeypatch, ranks, prepare=prepare, batch_queue=batch_queue
    )

    assert errors == [None] * ranks
    rows = 3 if budget else 4
    assert reports.order(0) == ["facts", "plan", *["measured"] * rows, *["budget"] * budget, "end"]
    if ranks > 1:
        # The points and the budget are said once for the group.
        assert reports.order(1) == ["facts", "plan", "end"]
    assert [row["point"]["benchmark_id"] for row in reports.measured] == [1, 2, 3, 4][:rows]
    # A report is written between the points: after the last output of its point, and before the next one starts, so
    # that no measured interval holds a write.
    written = [row["at"] for row in reports.measured]
    for rank in range(ranks):
        records = reports.records(rank)
        assert reports.plan[rank]["at"] < records[0]["samples"][0]["start"]
        assert all(record["samples"][-1]["end"] < at for record, at in zip(records, written, strict=True))
        assert all(at < record["samples"][0]["start"] for record, at in zip(records[1:], written, strict=False))


@pytest.mark.parametrize("late_rank", [0, 1])
def test_the_wait_for_a_late_rank_is_in_no_measured_interval(
    tiny_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
    late_rank,
):
    """The first pass of a point is timed from the stamp of its step, taken once every rank has the step ready."""
    arrived = {}

    def prepare(schedulers):
        scheduler = schedulers[late_rank]
        synchronize = scheduler._bench_synchronize_output

        def late(output):
            point = scheduler._bench_current_point
            if scheduler._bench_sync_pending and point is not None and point.benchmark_id <= 4:
                time.sleep(0.05)
                arrived[point.benchmark_id] = time.monotonic()
            synchronize(output)

        scheduler._bench_synchronize_output = late

    errors, reports, _ = _run_ranks(tiny_model_config, tmp_path, monkeypatch, 2, prepare=prepare)

    assert errors == [None, None] and sorted(arrived) == [1, 2, 3, 4]
    for benchmark_id, at in arrived.items():
        for rank in (0, 1):
            assert reports.records(rank)[benchmark_id - 1]["samples"][0]["start"] > at


def test_the_ledger_of_the_preparation_of_a_computed_prefix(tiny_model_config, tmp_path):  # noqa: F811
    _, _, reports = _gpu_run(tiny_model_config, tmp_path, points=_CAPTURED_GPU_POINTS, state={"prefill_prefix": "real"})

    ledger = reports.end[0]["warmup_records"]
    assert [(record["kind"], record["completed_points_before"]) for record in ledger] == [
        ("global", 0),
        # The second point: its prefixes, then its shape.
        ("real_prefix_seed", 1),
        ("real_prefix_shape", 1),
    ]
    seed, shape = ledger[1:]
    for record in (seed, shape):
        assert record["status"] == "completed"
        # That the requests finished proves neither the cache hit nor the shape.
        assert record["validation"] == {"status": "not_performed", "reason": None}
        assert record["forward_index_end"] - record["forward_index_start"] == record["observed_forward_count"] == 1
    measured = reports.records()[1]["vllm"]
    assert seed["forward_index_end"] == shape["forward_index_start"]
    assert shape["forward_index_end"] == measured["forward_index"][0]
    assert measured["preparation"] == {"completed_points_before": 1, "warmup_records_before": 3}


# ---------------------------------------------------------------------------
# The texts of the prompts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("asked", "warmup_iterations", "need"),
    [
        # The prompt of the global warm-up is longer than that of any point.
        ({"phases": ["prefill"]}, 2, 256),
        # Without it, 64 new and 64 cached tokens for two requests.
        ({"phases": ["prefill"]}, 0, 64),
        # A synthetic context is drawn from the text too: 64 tokens for each request.
        ({"phases": ["decode"], "state": {"decode_context": "synthetic"}}, 0, 64),
        # A chain can be as deep as the model is long.
        ({"phases": ["decode"]}, 0, 1024),
        ({"phases": ["prefill", "decode"]}, 2, 1024),
    ],
    ids=["global_warmup", "prefill", "synthetic_decode", "warmed_decode", "both_phases"],
)
@pytest.mark.parametrize("short", [0, 1], ids=["just_enough", "one_token_short"])
def test_the_texts_are_counted_up_to_the_longest_prompt_of_the_run_and_read_once(
    tiny_moe_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
    asked,
    warmup_iterations,
    need,
    short,
):
    request = _moe_request(tmp_path, measurement={"warmup_iterations": warmup_iterations}, **asked)
    benchmark = _with_dataset(_benchmark(tmp_path, request), tmp_path, monkeypatch)
    # Conversations of 16 tokens that hold what is needed, less one token where the pool is too shallow. More of
    # them follow where it is not.
    texts = ["word " * 16] * (need // 16)
    if short:
        texts[-1] = "word " * 15
    else:
        texts += ["word"] * 5
    load = MagicMock(side_effect=lambda path, sha256, *_, **__: ({"path": path, "sha256": sha256}, texts))
    monkeypatch.setattr(scheduler_module.content, "load_dataset", load)
    encoded = []
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: encoded.append(text) or [1] * len(text.split()))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", MagicMock(return_value=tokenizer))
    scheduler = _real_scheduler(tiny_moe_model_config, tmp_path, benchmark=benchmark)

    if short:
        with pytest.raises(RuntimeError, match=f"^content_too_shallow: .* hold {need - 1} tokens, .* needs {need}$"):
            scheduler.schedule()
        assert _read_reports(scheduler).order() == ["facts", "failed"]
        return
    for _ in range(3):
        scheduler.schedule()
    assert _read_reports(scheduler).order() == ["facts", "plan"]
    # The count stops as soon as the bound is reached, and the texts stay for the prompts.
    assert len(encoded) == need // 16
    load.assert_called_once()
    assert scheduler._kvwarm_texts is texts
    scheduler._bench_deactivate()


# ---------------------------------------------------------------------------
# Every reason of a failed run
# ---------------------------------------------------------------------------
#
# The four points of ``_GPU_POINTS``: 1 prefill without and 2 prefill with cached tokens, 3 and 4 decode.


def _measures(benchmark_id, **counters):
    """The kept passes of a point measured something else."""

    def prepare(scheduler):
        save = scheduler._bench_save_current_point

        def tampered():
            point = scheduler._bench_current_point
            if point is not None and point.benchmark_id == benchmark_id:
                kept = scheduler._bench_current_passes[1 if point.point_type == "decode" else 0 :]
                for record, _ in kept:
                    for name, more in counters.items():
                        record["scheduled"][name] += more
            save()

        scheduler._bench_save_current_point = tampered

    return prepare


def _records_nothing(benchmark_id):
    def prepare(scheduler):
        should_record = scheduler._bench_should_record_scheduled

        def all_but_one_point(scheduled):
            point = scheduler._bench_current_point
            return (point is None or point.benchmark_id != benchmark_id) and should_record(scheduled)

        scheduler._bench_should_record_scheduled = all_but_one_point
        scheduler._bench_point_result_timeout_seconds = 0.05

    return prepare


def _replaces(name, replacement, *, at):
    """A method answers with ``replacement(*args)`` while the point ``at`` is open and with its own answer elsewhere.
    A ``replacement`` that returns None leaves the call alone."""

    def prepare(scheduler):
        original = getattr(scheduler, name)

        def replaced(*args, **kwargs):
            point = scheduler._bench_open_point
            if point is not None and point.benchmark_id == at:
                answer = replacement(*args, **kwargs)
                if answer is not None:
                    return answer
            return original(*args, **kwargs)

        setattr(scheduler, name, replaced)

    return prepare


def _raises(*_, **__):
    raise KeyError("a request is gone")


def _admits_off_by_one(scheduler):
    inject = scheduler._bench_inject_fake_decode

    def shifted(context_lengths):
        scheduler._bench_admission_kv_tokens += 1
        return inject(context_lengths)

    scheduler._bench_inject_fake_decode = shifted


def _pool_is_empty(scheduler):
    allocate = scheduler.kv_cache_manager.allocate_slots
    scheduler.kv_cache_manager.allocate_slots = lambda *args, **kwargs: (
        None if scheduler._bench_phase is _BenchPhase.DECODE_SWEEP else allocate(*args, **kwargs)
    )


def _shot(name):
    """The injection of one shot of a computed prefix fails: ``seed``, or ``warm`` with the prompts of the point."""
    return lambda **kwargs: (
        0
        if "expected_kv_read_tokens" not in kwargs and ("prompt_token_ids_list" in kwargs) is (name == "warm")
        else None
    )


_REAL_PREFIX = {"state": {"prefill_prefix": "real"}}
# Name: (request, what goes wrong, reason, point, text of the detail).
_FAILURES = {
    "batch_size": ({}, _measures(1, num_prefill_requests=1), "measured_batch_size_mismatch", 1, "rank 0 measured "),
    "prefill_tokens": (
        {},
        _measures(1, sum_prefill_tokens=1),
        "measured_prefill_tokens_mismatch",
        1,
        "rank 0 measured ",
    ),
    "kv_read": ({}, _measures(2, sum_prefill_kv_tokens=-16), "measured_kv_read_mismatch", 2, "rank 0 measured "),
    "decode_context": (
        {},
        _measures(3, sum_decode_kv_tokens=-2),
        "measured_decode_context_mismatch",
        3,
        "rank 0 measured ",
    ),
    "decode_context_of_a_repeated_point": (
        {"engine": {"options": {"vllm": {"repeat_threshold_tokens": 256}}}},
        _measures(4, sum_decode_kv_tokens=-4),
        "measured_decode_context_mismatch",
        4,
        "rank 0 measured ",
    ),
    "no_prefill_pass": ({}, _records_nothing(1), "no_step_record_before_deadline", 1, "rank 0 measured no pass for "),
    "no_decode_pass": ({}, _records_nothing(3), "no_step_record_before_deadline", 3, "rank 0 measured no pass for "),
    "synthetic_prefix_without_room": (
        {},
        _replaces("_bench_cache_fake_prefixes", lambda **_: False, at=2),
        "cached_state_unavailable",
        2,
        "the KV pool cannot hold its synthetic prefixes",
    ),
    "computed_prefix_not_seeded": (
        # No shape without a graph: a replica of the point would have computed its prefixes before it.
        {**_REAL_PREFIX, "points": _CAPTURED_GPU_POINTS},
        _replaces("_bench_inject_prefill", _shot("seed"), at=2),
        "cached_state_unavailable",
        2,
        "0 of 2 requests that compute its prefixes were injected",
    ),
    "computed_prefix_not_warmed": (
        _REAL_PREFIX,
        _replaces("_bench_inject_prefill", _shot("warm"), at=2),
        "cached_state_unavailable",
        2,
        "0 of 2 requests that warm its shape were injected",
    ),
    "synthetic_prefix_missed": (
        {},
        _replaces("_bench_cached_kv_read_tokens", lambda _: 0, at=2),
        "cached_state_validation_failed",
        2,
        "its synthetic prefixes missed the prefix cache",
    ),
    "computed_prefix_missed_twice": (
        _REAL_PREFIX,
        _replaces("_bench_cached_kv_read_tokens", lambda _: 0, at=2),
        "cached_state_validation_failed",
        2,
        "its computed prefixes missed the prefix cache twice",
    ),
    "computed_prefix_hit_too_much": (
        _REAL_PREFIX,
        _replaces("_bench_cached_kv_read_tokens", lambda _: 48, at=2),
        "cached_state_validation_failed",
        2,
        "its computed prefixes hit more in the prefix cache than planned: a request read 48 cached tokens, planned 32",
    ),
    "prefill_not_injected": (
        {},
        _replaces("_bench_inject_prefill", lambda **_: 0, at=1),
        "vllm:injection_failed",
        1,
        "0 of 1 prefill requests were injected",
    ),
    "decode_not_injected": (
        {},
        _pool_is_empty,
        "vllm:injection_failed",
        3,
        "0 of 2 decode requests fit the pool",
    ),
    "an_exception": (
        {},
        _replaces("_bench_make_steady_step", _raises, at=3),
        "vllm:benchmark_aborted",
        3,
        "KeyError: 'a request is gone'",
    ),
    "a_step_that_is_not_the_point": (
        {},
        _admits_off_by_one,
        "vllm:benchmark_aborted",
        3,
        "RuntimeError: benchmark_id=3 SchedulerOutput does not match the point: ",
    ),
}


@pytest.mark.parametrize("batch_queue", [True, False], ids=["batch_queue", "sync"])
@pytest.mark.parametrize("case", _FAILURES)
def test_a_run_that_fails_says_at_which_point_and_why(
    tiny_model_config,  # noqa: F811
    tmp_path,
    case,
    batch_queue,
):
    asked, prepare, reason, benchmark_id, detail = _FAILURES[case]
    scheduler = _real_scheduler(tiny_model_config, tmp_path, async_scheduling=batch_queue, **asked)
    free_blocks = scheduler._bench_available_blocks()
    prepare(scheduler)
    engine = _FakeEngineCore(scheduler, _FakeWorkerTimer(), batch_queue=batch_queue)

    with pytest.raises(Exception) as error:
        engine.run()

    reports = _read_reports(scheduler)
    # The points before the failed one stand; the run ends at once, with one report of the failure and no other.
    assert reports.order() == ["facts", "plan", *["measured"] * (benchmark_id - 1), "failed"]
    failed = reports.failed[0]
    assert (failed["reason"], failed["benchmark_id"], failed["origin"]) == (reason, benchmark_id, "own")
    assert failed["detail"].startswith(detail)
    if reason != "vllm:benchmark_aborted":
        # vLLM's log holds the exception, with the same two parts.
        assert str(error.value) == f"{reason}: {failed['detail']}"
    timing = failed["end"]["timing"]
    assert timing["status"] == ("complete" if _HAS_ITERATION_RECORDS else "unavailable")
    assert failed["end"]["warmup_records"][0]["status"] == "completed"
    # The engine is as it was before the benchmark.
    assert scheduler._bench_active is False and scheduler.requests == {} and scheduler.running == []
    if not engine.queue:
        assert scheduler._bench_available_blocks() == free_blocks


@pytest.mark.parametrize("fails", [True, False], ids=["an_exception", "a_wrong_shape"])
def test_a_replica_ends_the_run_by_an_exception_alone_and_has_no_id_of_the_plan(
    tiny_model_config,  # noqa: F811
    tmp_path,
    fails,
):
    """A replica that measured another shape is discarded. An exception is a fault of the engine wherever it comes."""
    scheduler = _real_scheduler(tiny_model_config, tmp_path, phases=["decode"])
    _make_every_shape_eager(scheduler)
    # The two points are 1 and 2, the replicas of their shapes 3 and 4, and they run first.
    (_replaces("_bench_make_steady_step", _raises, at=3) if fails else _measures(3, sum_decode_kv_tokens=-2))(scheduler)
    engine = _FakeEngineCore(scheduler, _FakeWorkerTimer())

    if not fails:
        engine.run()
        reports = _read_reports(scheduler)
        assert reports.order() == ["facts", "plan", "measured", "measured", "end"]
        replicas = [record for record in reports.end[0]["warmup_records"] if record["kind"] == "eager_shape"]
        assert [record["validation"]["reason"] for record in replicas] == ["measured_decode_context_mismatch", None]
        return
    with pytest.raises(KeyError):
        engine.run()
    reports = _read_reports(scheduler)
    assert reports.order() == ["facts", "plan", "failed"]
    failed = reports.failed[0]
    assert (failed["benchmark_id"], failed["reason"]) == (None, "vllm:benchmark_aborted")
    assert failed["detail"].startswith("eager warm-up replica (decode, batch_size 2, ")
    assert failed["end"]["warmup_records"][-1]["status"] == "failed"


# The reasons that other tests of the scheduler hold: texts and points files in the grid test module, GPU timing in
# that of the state machine, refusals above.
_HELD_ELSEWHERE = {
    "rejected",
    "engine_refused",
    "dataset_unavailable",
    "tokenizer_unavailable",
    "content_too_shallow",
    "vllm:gpu_timing_invalid",
    "vllm:gpu_timing_unavailable",
    "vllm:engine_facts_unreadable",
}


def test_every_reason_the_scheduler_can_give_has_a_case():
    """A new reason word in the scheduler or in the judgement of a point needs a run that ends with it."""
    scheduler = (RUNTIME / "vllmbench_scheduler.py").read_text()
    named = {
        getattr(getattr(scheduler_module, module), word)
        for module, word in re.findall(r"\b(contract|rules)\.(REASON_[A-Z_]+)", scheduler)
    }
    judged = {reason for _, reason in record_module._COUNTER_PROBLEMS} | {contract.REASON_NO_STEP_RECORD}

    assert named | judged == {reason for _, _, reason, _, _ in _FAILURES.values()} | _HELD_ELSEWHERE


# -- Several ranks ----------------------------------------------------------


@pytest.mark.parametrize("wrong_rank", [0, 1])
def test_a_pass_off_its_point_on_one_rank_is_the_verdict_of_every_rank(
    tiny_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
    wrong_rank,
):
    """The ranks judge the same records, so each fails for the point itself and none because of its peer."""
    _, reports, _ = _run_ranks(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        2,
        prepare=lambda schedulers: _measures(3, sum_decode_kv_tokens=-2)(schedulers[wrong_rank]),
    )

    assert len(reports.measured) == 2
    for rank in (0, 1):
        failed = reports.failed[rank]
        assert (failed["reason"], failed["benchmark_id"], failed["origin"]) == (
            "measured_decode_context_mismatch",
            3,
            "own",
        )
        assert failed["detail"].startswith(f"rank {wrong_rank} measured ")


@pytest.mark.parametrize("wrong_rank", [0, 1])
def test_a_step_that_is_not_the_point_is_the_fault_of_its_rank_and_a_peers_for_the_others(
    tiny_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
    wrong_rank,
):
    errors, reports, _ = _run_ranks(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        2,
        prepare=lambda schedulers: _admits_off_by_one(schedulers[wrong_rank]),
    )

    assert all(errors) and len(reports.measured) == 2
    for rank in (0, 1):
        failed = reports.failed[rank]
        assert (failed["reason"], failed["benchmark_id"]) == ("vllm:benchmark_aborted", 3)
        assert failed["origin"] == ("own" if rank == wrong_rank else "peer")
        assert "SchedulerOutput does not match the point" in failed["detail"]


@pytest.mark.parametrize("wrong_rank", [0, 1])
def test_a_hit_that_is_too_long_on_one_rank_is_the_cause_every_rank_gives(
    tiny_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
    wrong_rank,
):
    """No rank stages the prefix again, while the others would wait for it at the barrier of the point."""
    started = time.monotonic()
    _, reports, _ = _run_ranks(
        tiny_model_config,
        tmp_path,
        monkeypatch,
        2,
        prepare=lambda schedulers: _replaces("_bench_cached_kv_read_tokens", lambda _: 48, at=2)(
            schedulers[wrong_rank]
        ),
        **_REAL_PREFIX,
    )

    assert time.monotonic() - started < 5 and len(reports.measured) == 1
    own, peer = reports.failed[wrong_rank], reports.failed[1 - wrong_rank]
    assert (own["reason"], own["origin"]) == ("cached_state_validation_failed", "own")
    assert peer["origin"] == "peer"
    for failed in (own, peer):
        assert failed["benchmark_id"] == 2 and "a request read 48 cached tokens, planned 32" in failed["detail"]


@pytest.mark.parametrize("lost_rank", [None, 0, 1])
def test_several_ranks_measure_warmed_contexts_and_a_stage_that_one_loses_ends_the_run(
    tiny_moe_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
    lost_rank,
):
    """Synthetic contexts are not the same on every rank, so a group has no fallback."""
    request = _moe_request(tmp_path, phases=["decode"], ranks=2)
    benchmark = _with_dataset(_benchmark(tmp_path, request), tmp_path, monkeypatch)

    def prepare(schedulers):
        if lost_rank is None:
            return
        scheduler = schedulers[lost_rank]
        monitor = scheduler._kvwarm_monitor_build
        scheduler._kvwarm_monitor_build = lambda: (
            scheduler._kvwarm_stage_outcome(False, {"vanished": 1}) if scheduler._kvwarm_stage_batch == 2 else monitor()
        )

    errors, reports, _ = _run_ranks(
        tiny_moe_model_config, tmp_path, monkeypatch, 2, benchmark=benchmark, prepare=prepare
    )

    states = {(row["point"]["batch_size"], row["state_method"]) for row in reports.measured}
    if lost_rank is None:
        assert errors == [None, None]
        assert states == {(4, "real_kv"), (2, "real_kv")}
        # Each rank reads texts of its own order, so no two ranks run the same prompts.
        for row in reports.measured:
            assert row["rank_fpms"][0]["vllm"]["prompts"] != row["rank_fpms"][1]["vllm"]["prompts"]
        return
    assert all(errors) and states == {(4, "real_kv")}
    for rank in (0, 1):
        failed = reports.failed[rank]
        assert (failed["reason"], failed["benchmark_id"], failed["origin"]) == ("cached_state_unavailable", 2, "own")
        assert "'failed': True" in failed["detail"] and "'group_fallback': True" in failed["detail"]
        assert ("'vanished': 1" in failed["detail"]) is (rank == lost_rank)
        assert failed["end"]["kvwarm"]["points_real_kv"] == 1


def test_a_point_of_a_file_that_several_ranks_cannot_warm_is_rejected_on_every_rank(
    tiny_moe_model_config,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    # A stage takes a request slot for each chain and for each request that borrows it, and the engine has 16.
    points = {"schema_version": 1, "prefill": [], "decode": [{"batch_size": 16, "total_kv_read_tokens": 64}]}
    request = _moe_request(tmp_path, phases=["decode"], ranks=2, points=points)

    errors, reports, timers = _run_ranks(
        tiny_moe_model_config, tmp_path, monkeypatch, 2, benchmark=_benchmark(tmp_path, request)
    )

    assert all(errors) and [timer.calls for timer in timers] == [0, 0]
    assert reports.failed
    for rank, failed in reports.failed.items():
        # The plan comes before the texts, so the missing dataset is not what is said.
        assert reports.order(rank) == ["facts", "failed"]
        assert (failed["reason"], failed["origin"], failed["end"]) == ("rejected", "own", None)
        assert failed["detail"].startswith("decode[0]: ")


# ---------------------------------------------------------------------------
# Reproducible prompts
# ---------------------------------------------------------------------------


def _measurement_injection_stub(seq: int, dp_rank: int = 0):
    manager = MagicMock()
    manager.num_kv_cache_groups = 1
    manager.use_eagle = False
    manager.take_new_block_ids.return_value = None
    manager.allocate_slots.return_value.get_block_ids.return_value = ([0, 1],)
    return _bare_scheduler(
        _bench_vocab_size=4096,
        _fpm_dp_rank=dp_rank,
        _bench_seq=seq,
        running=[],
        finished_req_ids=set(),
        connector=None,
        ec_connector=None,
        needs_kv_cache_zeroing=False,
        has_mamba_layers=False,
        num_hash_lookahead_tokens=0,
        add_request=MagicMock(),
        kv_cache_manager=manager,
    )


def _inject_measurement_prompts(stub, phase):
    if phase == "prefill":
        stub._bench_inject_prefill(prompt_lens=[32, 31], max_tokens=1)
        return [args.args[0].prompt_token_ids for args in stub.add_request.call_args_list]
    output = stub._bench_inject_fake_decode(context_lengths=[16, 17])
    return [request.prompt_token_ids for request in output.scheduled_new_reqs]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_measured_prompt_content_is_independent_of_grid_and_request_history(phase):
    full_grid = _measurement_injection_stub(seq=500)
    subset = _measurement_injection_stub(seq=1)
    full_grid._bench_current_point = BenchmarkPoint(phase, benchmark_id=100)
    subset._bench_current_point = BenchmarkPoint(phase, benchmark_id=1)

    actual_full = _inject_measurement_prompts(full_grid, phase)
    actual_subset = _inject_measurement_prompts(subset, phase)

    # This checks real Request/NewRequestData content, not a proposed seed.
    assert actual_full == actual_subset
    assert full_grid._bench_prompt_evidence == subset._bench_prompt_evidence
    assert actual_full[0] != actual_full[1]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_measured_prompt_content_changes_with_rank_or_explicit_seed(phase):
    original = _measurement_injection_stub(seq=0)
    other_rank = _measurement_injection_stub(seq=0, dp_rank=1)
    other_seed = _measurement_injection_stub(seq=0)
    other_seed._bench_content_seed = "campaign-second-draw"

    actual = _inject_measurement_prompts(original, phase)
    assert actual != _inject_measurement_prompts(other_rank, phase)
    assert actual != _inject_measurement_prompts(other_seed, phase)


def _record_benchmark_content_salts(stub) -> list[str]:
    """Wrap the stub's real synthetic-prompt generator so every content salt
    it receives is recorded, in call order."""
    salts: list[str] = []
    generate = stub._bench_synthetic_token_ids

    def recording(salt, length):
        salts.append(salt)
        return generate(salt, length)

    stub._bench_synthetic_token_ids = recording
    return salts


def _inject_benchmark_batch(stub, phase, lengths) -> None:
    if phase == "prefill":
        stub._bench_inject_prefill(prompt_lens=lengths, max_tokens=1)
    else:
        stub._bench_inject_fake_decode(context_lengths=lengths)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_benchmark_seed_digest_keeps_slot_salts_fixed_length(phase):
    """Each slot's content salt carries one fixed-length digest of the batch
    shape. Embedding the shape itself made every salt O(B) long, so seeding a
    batch of B requests did O(B^2) work."""
    salts_by_batch = {}
    for batch in (4, 512):
        lengths = [1] * batch
        stub = _measurement_injection_stub(seq=0)
        salts = _record_benchmark_content_salts(stub)

        _inject_benchmark_batch(stub, phase, lengths)

        shape = json.dumps(lengths, separators=(",", ":"))
        digest = hashlib.sha256(shape.encode()).hexdigest()
        assert salts == [f"{phase}:{digest}:slot{index}" for index in range(batch)]
        salts_by_batch[batch] = salts
    # The same slot in a batch 128 times larger has a salt of the same length.
    assert len(salts_by_batch[512][3]) == len(salts_by_batch[4][3])


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_benchmark_seed_digest_is_deterministic_per_shape_and_slot(phase):
    def salts_for(lengths, seq):
        stub = _measurement_injection_stub(seq=seq)
        salts = _record_benchmark_content_salts(stub)
        _inject_benchmark_batch(stub, phase, lengths)
        return salts

    first = salts_for([32, 31, 30], seq=0)

    # The same shape after an unrelated request history: identical salts.
    assert salts_for([32, 31, 30], seq=500) == first
    # Every slot of a batch has its own salt.
    assert len(set(first)) == 3
    # A different shape changes every slot's salt, even where a length matches.
    other = salts_for([30, 31, 32], seq=0)
    assert all(mine != theirs for mine, theirs in zip(first, other, strict=True))


def test_benchmark_seed_digest_leaves_explicit_prefill_salts_alone():
    """Only the fallback salt carries the digest: explicit content salts (the
    fake-prefix pairing) and cache salts reach the generator unchanged."""
    stub = _measurement_injection_stub(seq=0)
    salts = _record_benchmark_content_salts(stub)

    stub._bench_inject_prefill(
        prompt_lens=[8, 8],
        max_tokens=1,
        cache_salts=["cache-0", "cache-1"],
        content_salts=["content-0", "content-1"],
    )
    stub._bench_inject_prefill(prompt_lens=[8, 8], max_tokens=1, cache_salts=["cache-2", "cache-3"])

    assert salts == ["content-0", "content-1", "cache-2", "cache-3"]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_benchmark_seed_digest_hashes_the_shape_once_per_batch(phase, monkeypatch):
    """The batch shape is digested once per batch, not once per slot. The salts
    come out the same either way, so count the SHA-256 calls over the shape."""
    lengths = [1] * 64
    shape_bytes = json.dumps(lengths, separators=(",", ":")).encode()
    real_sha256 = hashlib.sha256
    shape_hashes = []

    def counting_sha256(data=b"", *args, **kwargs):
        if data == shape_bytes:
            shape_hashes.append(1)
        return real_sha256(data, *args, **kwargs)

    monkeypatch.setattr(hashlib, "sha256", counting_sha256)
    _inject_benchmark_batch(_measurement_injection_stub(seq=0), phase, lengths)

    assert len(shape_hashes) == 1, "the shape is digested once per batch"


def test_prompt_evidence_covers_the_admitted_prompts_and_no_decode_continuation():
    stub = _measurement_injection_stub(seq=0)
    output = stub._bench_inject_fake_decode(context_lengths=[16, 17])
    evidence = dict(stub._bench_prompt_evidence)
    # vLLM's async CPU placeholders are not actual consumed GPU token IDs.
    for request in stub.requests.values():
        request._all_token_ids.append(-1)
    assert stub._bench_prompt_evidence == evidence and evidence["requests"] == 2
    assert [len(row.prompt_token_ids) for row in output.scheduled_new_reqs] == [17, 18]


def _prefill_point(new_tokens, kv_read_tokens, batch_size=1, reasons=()):
    return BenchmarkPoint("prefill", 1, batch_size, new_tokens, kv_read_tokens, list(reasons))


def test_fake_prefix_content_is_stable_and_matches_measured_request():
    prompts = []
    cache_salts = []
    for seq in (0, 500):
        stub = _measurement_injection_stub(seq)
        stub._bench_grid = deque([_prefill_point(25, 40, 3)])
        stub._bench_expected_points = 1
        stub._bench_cache = {"hash_block_tokens": 8}
        stub._bench_cached_kv_read_tokens = MagicMock(side_effect=[16, 16, 8])
        stub._bench_step_prefill()
        seeds = [args.args[0] for args in stub.kv_cache_manager.allocate_slots.call_args_list]
        measured = [args.args[0] for args in stub.add_request.call_args_list]
        assert len(seeds) == len(measured) == 3
        for seed, request, kv in zip(seeds, measured, [16, 16, 8], strict=True):
            assert seed.prompt_token_ids == request.prompt_token_ids[:kv]
            assert seed.cache_salt == request.cache_salt
        prompts.append([request.prompt_token_ids for request in measured])
        cache_salts.append([request.cache_salt for request in measured])
    assert prompts[0] == prompts[1]
    assert cache_salts[0] != cache_salts[1], "allocation identities stay independent"


# ---------------------------------------------------------------------------
# Computed prefixes in vLLM's prefix cache
# ---------------------------------------------------------------------------


@pytest.fixture
def prefix_cache(monkeypatch):
    """A scheduler in front of prefill points, on vLLM's real request hashes and cache metadata; no model and no
    KV tensors."""
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", sha256("test-root"), raising=False)

    def build(*points, real_prefix=True, drop=0, seq=0, block_size=32, hash_lookahead=0):
        hash_kwargs = {"num_hash_lookahead_tokens": hash_lookahead} if hash_lookahead else {}
        manager_kwargs = dict(hash_kwargs)
        # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU) accept use_eagle; vLLM 0.35
        # removed EAGLE block dropping (vllm-project/vllm#66234).
        if "use_eagle" in inspect.signature(KVCacheManager.__init__).parameters:
            manager_kwargs["use_eagle"] = bool(drop)
        elif drop:
            pytest.skip("EAGLE block dropping removed in vLLM 0.35+")
        manager = KVCacheManager(
            KVCacheConfig(
                num_blocks=2048,
                kv_cache_tensors=[],
                kv_cache_groups=[_make_full_attention_group(["layer"], block_size=block_size, head_size=1)],
            ),
            max_model_len=4096,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            enable_caching=True,
            **manager_kwargs,
        )
        stub = _bare_scheduler(
            _bench_grid=deque(points),
            _bench_phases=["prefill"],
            _bench_expected_points=len(points),
            _bench_real_prefix=real_prefix,
            _bench_vocab_size=4096,
            _bench_seq=seq,
            block_size=block_size,
            _bench_hash_block_size=block_size,
            _bench_cache={"hash_block_tokens": block_size},
            num_hash_lookahead_tokens=hash_lookahead,
            _bench_block_hasher=kv_cache_utils.get_request_block_hasher(block_size, sha256, **hash_kwargs),
            connector=None,
            has_mamba_layers=False,
            deferred_frees=deque(),
            kv_cache_manager=manager,
        )
        stub.add_request = lambda request: stub.requests.__setitem__(request.request_id, request)
        return stub

    return build


def _run_shot(stub):
    """One scheduler step that injects, and the bookkeeping of the forward pass that follows it."""
    assert stub._bench_step_prefill() is None
    manager = stub.kv_cache_manager
    requests = list(stub.requests.values())
    hits = []
    for request in requests:
        blocks, cached, _ = manager.get_computed_blocks(request)
        hits.append(cached)
        new_tokens = request.num_tokens - cached
        allocated = manager.allocate_slots(
            request, new_tokens, num_new_computed_tokens=cached, new_computed_blocks=blocks
        )
        assert allocated is not None
    for request in requests:
        manager.free(request)
    manager.new_step_starts()
    stub.requests.clear()
    stub._bench_active_req_ids.clear()
    if stub._bench_current_point is not None:
        new_tokens = sum(request.num_tokens for request in requests) - sum(hits)
        stub._bench_current_passes = [(_pass(len(requests), new_tokens, sum(hits)), None)]
        stub._bench_save_current_point()
    return requests, hits


@pytest.mark.parametrize(
    ("drop", "hash_lookahead", "new_tokens", "kv_read_tokens"),
    [
        (0, 0, 1, 16),
        (0, 0, 16, 64),
        (16, 0, 17, 16),
        (16, 0, 32, 1024),
        (0, 1, 2, 16),
        (0, 1, 16, 64),
        (0, 3, 4, 64),
        (0, 3, 32, 1024),
    ],
)
def test_a_computed_prefix_gives_exactly_the_planned_cached_tokens(
    prefix_cache, drop, hash_lookahead, new_tokens, kv_read_tokens
):
    stub = prefix_cache(
        _prefill_point(new_tokens, kv_read_tokens), drop=drop, block_size=16, hash_lookahead=hash_lookahead
    )
    seeded, _ = _run_shot(stub)
    seed_len = kv_read_tokens + drop + hash_lookahead
    assert [request.num_tokens for request in seeded] == [seed_len]

    shots = []
    for _ in ("warm", "measure"):
        requests, hits = _run_shot(stub)
        assert hits == [kv_read_tokens]
        assert requests[0].num_tokens - hits[0] == new_tokens
        assert requests[0].prompt_token_ids[:seed_len] == seeded[0].prompt_token_ids
        shots.append(requests[0].prompt_token_ids)
    if new_tokens > drop + hash_lookahead + 1:
        assert shots[0][seed_len:] != shots[1][seed_len:], "the measured tail is fresh"

    ((kind, payload),) = stub.reported
    assert (kind, payload["state"], payload["state_method"]) == ("measured", "real", "real_prefix")


@pytest.mark.parametrize("hash_lookahead", [0, 1, 3])
def test_a_synthetic_prefix_gives_exactly_the_planned_cached_tokens(prefix_cache, hash_lookahead):
    stub = prefix_cache(_prefill_point(48, 96, 2), real_prefix=False, block_size=16, hash_lookahead=hash_lookahead)

    requests, hits = _run_shot(stub)

    assert hits == [48, 48]
    assert [request.num_tokens - hit for request, hit in zip(requests, hits, strict=True)] == [24, 24]
    ((_, payload),) = stub.reported
    assert (payload["state"], payload["state_method"]) == ("synthetic", "fake_prefix")


def test_an_evicted_prefix_is_computed_again_once(prefix_cache):
    stub = prefix_cache(_prefill_point(64, 128, 2))
    _run_shot(stub)  # staging
    warm, warm_hits = _run_shot(stub)
    assert warm_hits == [64, 64]
    assert stub.kv_cache_manager.reset_prefix_cache()

    seeded, _ = _run_shot(stub)  # the measured shot misses and stages again
    assert stub._bench_realseed_retried is True and stub.reported == []
    assert [request.num_tokens for request in seeded] == [64, 64]
    again, _ = _run_shot(stub)
    assert [request.prompt_token_ids for request in warm] == [request.prompt_token_ids for request in again]
    _, hits = _run_shot(stub)

    assert hits == [64, 64]
    assert stub._bench_realseed_retried is False
    assert [kind for kind, _ in stub.reported] == ["measured"]


class _Words:
    """A tokenizer that gives every new word the next id."""

    def __init__(self):
        self.ids: dict[str, int] = {}
        self.encoded = 0

    def encode(self, text, add_special_tokens):
        self.encoded += 1
        return [self.ids.setdefault(word, len(self.ids) + 1) for word in text.split()]


def _with_texts(stub, texts):
    stub._bench_content_source = "dataset_text"
    stub._kvwarm_texts, stub._kvwarm_tok, stub._kvwarm_token_cache = texts, _Words(), {}
    return stub


def test_texts_that_start_alike_hit_no_more_than_the_computed_prefix(prefix_cache):
    """Every conversation opens with the same 40 words, so every tail would start with the same two blocks."""
    points = [
        BenchmarkPoint("prefill", benchmark_id, 2, new_tokens, 64, [])
        for benchmark_id, new_tokens in ((1, 128), (2, 96), (3, 128 - 2))
    ]
    stub = prefix_cache(*points, block_size=16)
    opening = " ".join(f"same{index}" for index in range(40))
    _with_texts(stub, [f"{opening} " + " ".join(f"{text}-{index}" for index in range(300)) for text in range(50)])

    prompts = []
    _run_shot(stub)  # the prefixes, once for all three points
    for point in points:
        if point is not points[0]:
            stub._bench_step_prefill()  # nothing to compute: the point is parked
        for _ in ("warm", "measured"):
            requests, hits = _run_shot(stub)
            assert hits == [32, 32], point
            prompts.append([request.prompt_token_ids for request in requests])

    assert [payload["point"]["benchmark_id"] for _, payload in stub.reported] == [1, 2, 3]
    # Each tail is its text from the first place on where no earlier tail of the slot starts.
    for slot in range(2):
        heads = [tuple(prompt[slot][32:48]) for prompt in prompts]
        assert len(set(heads)) == len(heads) == 6
        assert [head[0] for head in heads] == [stub._kvwarm_tok.ids[f"same{skipped}"] for skipped in range(6)]


def _alike(opening: int, words: int) -> list[str]:
    """Conversations of ``words`` words each, and the first ``opening`` of them are the same in every one."""
    shared = [f"same{index}" for index in range(opening)]
    return [" ".join(shared + [f"{text}-{index}" for index in range(words - opening)]) for text in range(50)]


def _run_points(stub, points) -> list[tuple[int, str, list[int]]]:
    """Every warming and measured shot of the points: the id of the point, the shot and what its requests hit."""
    shots = []
    for index, point in enumerate(points):
        needed = point.total_kv_read_tokens // point.batch_size + stub.num_hash_lookahead_tokens
        if index == 0 or needed > max(stub._bench_realseed_chain(point.batch_size)["depth"]):
            _run_shot(stub)  # the prefixes
        else:
            stub._bench_step_prefill()  # nothing to compute: the point is parked
        for shot in ("warm", "measured"):
            shots.append((point.benchmark_id, shot, _run_shot(stub)[1]))
    return shots


def test_a_tail_is_unlike_the_text_with_which_its_chain_goes_on(prefix_cache):
    """The prefix of 64 tokens ends 4 tokens into the second conversation of its chain, which opens as every tail
    does, and the first point has computed the chain deeper: the tail from the fifth word on is in the cache."""
    points = [
        BenchmarkPoint("prefill", benchmark_id, 1, 32, cached, [])
        for benchmark_id, cached in enumerate((128, 64, 64, 64, 64), start=1)
    ]
    stub = _with_texts(prefix_cache(*points, block_size=16), _alike(40, 60))

    shots = _run_points(stub, points)

    chain = stub._kvwarm_chain_token_ids(next(iter(stub._kvwarm_token_cache)), 128)
    assert chain[64:80] == [stub._kvwarm_tok.ids[f"same{index}"] for index in range(4, 20)]
    assert shots == [
        (point.benchmark_id, shot, [point.total_kv_read_tokens]) for point in points for shot in ("warm", "measured")
    ]
    assert [payload["point"]["benchmark_id"] for _, payload in stub.reported] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("hash_lookahead", [0, 1, 3])
@pytest.mark.parametrize("beyond", [-1, 0, 1, 2])
def test_tails_around_one_cache_unit_hit_no_more_than_the_computed_prefix(prefix_cache, hash_lookahead, beyond):
    """With lookahead hashing a tail of exactly one cache unit can hit, without it the last token is in the way."""
    new_tokens = 16 + hash_lookahead + beyond
    points = [BenchmarkPoint("prefill", benchmark_id, 1, new_tokens, 64, []) for benchmark_id in (1, 2, 3)]
    stub = _with_texts(prefix_cache(*points, block_size=16, hash_lookahead=hash_lookahead), _alike(40, 340))

    assert {tuple(hits) for _, _, hits in _run_points(stub, points)} == {(64,)}
    assert [kind for kind, _ in stub.reported] == ["measured"] * 3


def test_a_tail_that_starts_further_on_reads_its_text_once(prefix_cache):
    """A dataset whose conversations open alike gives hundreds of tails a later start; tokenizing takes the time."""
    points = [BenchmarkPoint("prefill", benchmark_id, 1, 128, 64, []) for benchmark_id in range(1, 11)]
    stub = _with_texts(prefix_cache(*points, block_size=16), _alike(40, 340))

    _run_points(stub, points)

    # One conversation holds the prefix, and one holds each of the 20 tails.
    assert stub._kvwarm_tok.encoded == 21
    assert len(stub._kvwarm_token_cache) == 1


@pytest.mark.parametrize("source", ["seeded_token_ids", "dataset_text"])
def test_a_tail_unlike_the_earlier_ones_is_the_text_of_its_salt(prefix_cache, source):
    stub = prefix_cache(_prefill_point(128, 64, 2), block_size=16)
    _with_texts(stub, [" ".join(f"{text}-{index}" for index in range(300)) for text in range(50)])
    stub._bench_content_source = source

    for _ in ("prefix", "warm", "measured"):
        requests, _ = _run_shot(stub)

    key = stub._bench_point_content_key(_prefill_point(128, 64, 2))
    assert [request.prompt_token_ids[32:] for request in requests] == [
        stub._bench_synthetic_token_ids(f"point:{key}:rsm:slot{slot}", 64) for slot in range(2)
    ]


def test_only_the_texts_of_computed_prefixes_are_kept(prefix_cache):
    """A sweep has tens of thousands of prompts that are used once, and each keeps the order of the whole dataset."""
    points = [_prefill_point(64, 0, 2), _prefill_point(128, 64, 2)]
    stub = prefix_cache(*points, block_size=16)
    texts = [" ".join(f"{text}-{index}" for index in range(30)) for text in range(50)]
    _with_texts(stub, texts)

    for _ in ("first point", "prefix", "warm", "measured"):
        _run_shot(stub)

    assert len(stub.reported) == 2
    kept = stub._kvwarm_token_cache
    assert len(kept) == 2, "one for each slot of the computed prefix"
    for index, (tokens, _cursor, order) in kept.items():
        shuffled = list(range(len(texts)))
        random.Random(f"content-v1:0:0:{index}").shuffle(shuffled)
        assert list(order) == shuffled and not isinstance(order, list)
        assert tokens[:30] == stub._kvwarm_tok.encode(texts[shuffled[0]], add_special_tokens=False)


def test_the_measured_tail_of_a_computed_prefix_is_fresh_for_a_replica_and_for_every_history(prefix_cache):
    def measured(seq=0, reasons=()):
        stub = prefix_cache(_prefill_point(64, 128, 2, reasons), seq=seq)
        for _ in range(3):
            requests, _ = _run_shot(stub)
        return [request.prompt_token_ids for request in requests]

    reference = measured()
    assert measured(seq=500) == reference
    # A replica runs before its point: it shares the prefix, and must not leave the measured tail in the cache.
    for prompt, replica in zip(reference, measured(reasons=[EAGER_WARMUP_REASON]), strict=True):
        assert prompt[:64] == replica[:64]
        assert prompt[64:] != replica[64:]
