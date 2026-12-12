# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_vllm_benchmark_worker.py, test_gc_policy.py and (the tests of the
# worker extension) test_vllm_worker_factory.py at 77723136624bbcb3270725443f9026dcd6f45d27, joined into one
# module. See THIRD_PARTY_NOTICES.md.
"""Unit tests of ``runtime/vllmbench_worker.py``: the benchmark worker, the GC policy and the worker extensions.

They need vLLM and skip as a whole where it is not installed. No engine is started and no GPU is used. The
runtime module is loaded flat from the runtime directory, as the pod loads it.

Benchmark worker: random recurrent state must not corrupt aliased attention/prefix storage.
"""

from __future__ import annotations

import gc
import importlib
import json
import os
import subprocess
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.unit.collector._real_vllm import require_real_vllm

require_real_vllm()

import torch
from vllm.v1.kv_cache_interface import MambaSpec

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_points
from vllmbench_points import RANDOM_KDA_BOUND, RANDOM_KDA_REQUEST_PREFIX
from vllmbench_worker import BenchmarkWorker, Worker, fill_recurrent_states

pytestmark = pytest.mark.unit


def test_random_state_is_finite_reproducible_and_preserves_rng_and_other_blocks():
    states = (
        torch.full((4, 3, 8), 7, dtype=torch.bfloat16),
        torch.full((4, 2, 4, 4), 7.0),
    )
    before = [tensor.clone() for tensor in states]
    rng = torch.random.get_rng_state()
    fill_recurrent_states(states, [2], request_id="request", layer_name="layer", rank=0)
    for state, original in zip(states, before, strict=False):
        assert torch.equal(state[[0, 1, 3]], original[[0, 1, 3]])
        assert torch.isfinite(state[2]).all()
        assert (state[2].abs() <= RANDOM_KDA_BOUND).all()
        assert torch.count_nonzero(state[2]) > 0
    assert torch.equal(rng, torch.random.get_rng_state())
    first = [tensor.clone() for tensor in states]
    fill_recurrent_states(states, [2], request_id="request", layer_name="layer", rank=0)
    assert all(torch.equal(a, b) for a, b in zip(states, first, strict=False))
    fill_recurrent_states(states, [2], request_id="request", layer_name="layer", rank=1)
    assert not torch.equal(states[1][2], first[1][2])


@pytest.mark.parametrize("block_id", [0, -1, 4])
def test_random_state_rejects_null_or_invalid_blocks(block_id):
    with pytest.raises(ValueError, match="Invalid synthetic"):
        fill_recurrent_states([torch.zeros(4, 2)], [block_id], request_id="r", layer_name="l", rank=0)


@pytest.mark.parametrize("runner_api", ["v1", "v2", "v2_lazy"])
def test_worker_initializes_only_private_kda_after_zeroing_and_disables_before_serving(
    monkeypatch,
    runner_api,
):
    # Different typed views share a pool, as in the hybrid allocator. Block 1
    # belongs to attention; block 2 to the source chain; only block 3 is KDA.
    pool = torch.full((6, 32), 7.0)
    states = (pool[:, :8].view(6, 2, 4), pool[:, 8:].view(6, 2, 3, 4))
    worker = BenchmarkWorker.__new__(BenchmarkWorker)
    worker.rank = 0
    worker.device = torch.device("cpu")
    events = []

    def zero(block_ids):
        events.append("zero")
        pool[block_ids] = 0

    if runner_api == "v1":
        worker.model_runner = SimpleNamespace(_zero_block_ids=zero)
    else:
        zeroer = SimpleNamespace(zero_block_ids=zero)
        worker.model_runner = SimpleNamespace(
            kv_block_zeroer=None if runner_api == "v2_lazy" else zeroer,
            _init_kv_zero_meta=Mock(side_effect=lambda: setattr(worker.model_runner, "kv_block_zeroer", zeroer)),
        )
    worker.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"kda": SimpleNamespace(kv_cache=states)})
    )
    # Newer vLLM moved mamba_cache_mode off MambaSpec.
    mode = {"mamba_cache_mode": "align"} if "mamba_cache_mode" in MambaSpec.__dataclass_fields__ else {}
    spec = MambaSpec(block_size=16, shapes=(), dtypes=(), **mode)
    cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=object(), layer_names=["mla"]),
            SimpleNamespace(kv_cache_spec=spec, layer_names=["kda"]),
        ]
    )
    monkeypatch.setattr(Worker, "initialize_from_config", lambda *_args: None)
    worker.initialize_from_config(cache_config)
    if runner_api != "v1":
        assert worker.model_runner._init_kv_zero_meta.call_count == (runner_api == "v2_lazy")
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _device: SimpleNamespace(synchronize=lambda: events.append("sync")),
    )
    request = SimpleNamespace(req_id=RANDOM_KDA_REQUEST_PREFIX + "0", block_ids=([1], [0, 3]))
    output = SimpleNamespace(scheduled_new_reqs=[request], new_block_ids_to_zero=[3])

    def execute(_worker, passed):
        events.append("execute")
        assert passed.new_block_ids_to_zero is None
        assert torch.count_nonzero(pool[3]) > 0
        return "result"

    monkeypatch.setattr(Worker, "execute_model", execute)
    assert worker.execute_model(output) == "result"
    assert events == ["zero", "sync", "execute"]
    assert output.new_block_ids_to_zero == [3]  # original scheduler record preserved
    assert torch.all(pool[[0, 1, 2, 4, 5]] == 7)

    native = Mock(return_value="steady")
    monkeypatch.setattr(Worker, "execute_model", native)
    before = pool.clone()
    steady = SimpleNamespace(scheduled_new_reqs=[])
    assert worker.execute_model(steady) == "steady"
    assert torch.equal(pool, before)
    worker.finish_benchmark_kda_state()
    worker.execute_model(output)
    assert torch.equal(pool, before)
    assert worker._benchmark_kda_layers == []


@pytest.mark.parametrize("kv_api", ["group_spec", "layer_specs"])
@pytest.mark.parametrize("has_zeroing_api", [True, False])
def test_worker_binds_only_recurrent_layers_from_runtime_cache_groups(monkeypatch, has_zeroing_api, kv_api):
    worker = BenchmarkWorker.__new__(BenchmarkWorker)
    state = (torch.zeros(4, 2, 4), torch.zeros(4, 2, 3, 4))
    worker.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context={
                "kda": SimpleNamespace(kv_cache=state),
                "mla": object(),
            }
        )
    )
    worker.model_runner = SimpleNamespace(_zero_block_ids=(lambda _ids: None) if has_zeroing_api else None)
    # Newer vLLM moved mamba_cache_mode off MambaSpec.
    mode = {"mamba_cache_mode": "align"} if "mamba_cache_mode" in MambaSpec.__dataclass_fields__ else {}
    spec = MambaSpec(block_size=16, shapes=(), dtypes=(), **mode)
    if kv_api == "group_spec":
        # Older vLLM: one kv_cache_spec per group.
        groups = [
            SimpleNamespace(kv_cache_spec=object(), layer_names=["mla"]),
            SimpleNamespace(kv_cache_spec=spec, layer_names=["kda"]),
        ]
    else:
        # Newer vLLM: per-layer kv_cache_specs, no group-level kv_cache_spec.
        groups = [
            SimpleNamespace(kv_cache_specs={"mla": object()}, layer_names=["mla"]),
            SimpleNamespace(kv_cache_specs={"kda": spec}, layer_names=["kda"]),
        ]
    cache_config = SimpleNamespace(kv_cache_groups=groups)
    monkeypatch.setattr(Worker, "initialize_from_config", lambda *_args: None)
    if not has_zeroing_api:
        with pytest.raises(ValueError, match="KV-zeroing API"):
            worker.initialize_from_config(cache_config)
        assert not worker._benchmark_kda_active
        return
    worker.initialize_from_config(cache_config)
    assert worker._benchmark_kda_layers == [(1, "kda", state)]
    assert worker._benchmark_kda_active


# ---------------------------------------------------------------------------
# GC policy
# ---------------------------------------------------------------------------


def _fresh_module(monkeypatch, policy: str | None):
    # Reload with the policy disabled: the module-tail autostart firing
    # during import/reload would rebuild the module globals and leak the
    # previously started daemon thread plus the disabled gen2 threshold
    # when a freeze test runs in isolation. Tests start the policy
    # explicitly after the reload.
    monkeypatch.delenv("DYN_FPM_GC_POLICY", raising=False)
    import vllmbench_worker as gc_policy

    gc_policy.stop_gc_policy()
    gc_policy = importlib.reload(gc_policy)
    if policy is not None:
        monkeypatch.setenv("DYN_FPM_GC_POLICY", policy)
    return gc_policy


def test_policy_off_by_default(monkeypatch):
    gc_policy = _fresh_module(monkeypatch, None)
    assert gc_policy.start_gc_policy() is False


def test_policy_starts_and_is_idempotent(monkeypatch):
    monkeypatch.setenv("DYN_FPM_GC_FREEZE_INTERVAL_S", "3600")
    thresholds = gc.get_threshold()
    gc_policy = _fresh_module(monkeypatch, "freeze")
    try:
        assert gc_policy.start_gc_policy() is True
        assert gc_policy.start_gc_policy() is True
        assert gc.get_threshold()[2] == 1 << 30, "auto gen2 must be disabled"
    finally:
        gc_policy.stop_gc_policy()
    assert gc.get_threshold() == thresholds, "stop must restore the thresholds"


def test_stop_is_idempotent_and_allows_restart(monkeypatch):
    monkeypatch.setenv("DYN_FPM_GC_FREEZE_INTERVAL_S", "3600")
    thresholds = gc.get_threshold()
    gc_policy = _fresh_module(monkeypatch, "freeze")
    try:
        assert gc_policy.start_gc_policy() is True
        gc_policy.stop_gc_policy()
        assert gc.get_threshold() == thresholds
        gc_policy.stop_gc_policy()  # no-op when already stopped
        assert gc.get_threshold() == thresholds
        assert gc_policy.start_gc_policy() is True, "restart after stop"
    finally:
        # An assertion failure above must not leak the daemon thread or the
        # disabled gen2 threshold into subsequent tests.
        gc_policy.stop_gc_policy()
    assert gc.get_threshold() == thresholds


def test_gc_maintain_reclaims_cycles_frozen_by_earlier_ticks(monkeypatch):
    gc_policy = _fresh_module(monkeypatch, None)

    class Node:
        pass

    gc.disable()
    try:
        node = Node()
        node.self_ref = node
        ref = weakref.ref(node)
        del node
        # Simulate a periodic tick freezing the still-uncollected cycle
        # into the permanent generation.
        gc.freeze()
        gc_policy.gc_maintain()
        assert ref() is None, "cycles frozen by a tick must still be reclaimed"
    finally:
        gc.enable()
        gc.unfreeze()


def test_worker_extension_methods(monkeypatch):
    gc_policy = _fresh_module(monkeypatch, None)
    ext = gc_policy.FpmGcWorkerExtension()
    assert ext.fpm_gc_start() is False
    gc.unfreeze()
    try:
        assert ext.fpm_gc_maintain() > 0
    finally:
        gc.unfreeze()


def _assert_gc_equivalent_to_never_benchmarked(gc_policy, thresholds):
    """The bar for both completion paths: a worker that ran the policy must
    be indistinguishable from one that never did."""
    assert gc.get_threshold() == thresholds
    assert gc.isenabled()
    assert gc_policy._started is False
    thread = gc_policy._freeze_thread
    assert thread is None or not thread.is_alive()

    class Node:
        pass

    node = Node()
    node.self_ref = node
    ref = weakref.ref(node)
    del node
    gc.collect()
    assert ref() is None, "cyclic garbage must be reclaimable again"


def test_worker_lifecycle_normal_completion_restores_gc(monkeypatch):
    """Normal completion path: the launcher's collective_rpc reaches
    ``FpmGcWorkerExtension.fpm_gc_stop`` in each worker; afterwards the
    worker must be GC-equivalent to one that never benchmarked, including
    reclamation of cycles frozen while the policy was active."""
    monkeypatch.setenv("DYN_FPM_GC_FREEZE_INTERVAL_S", "3600")
    thresholds = gc.get_threshold()
    gc_policy = _fresh_module(monkeypatch, "freeze")
    ext = gc_policy.FpmGcWorkerExtension()
    try:
        assert ext.fpm_gc_start() is True
        assert gc.get_threshold()[2] == 1 << 30

        class Node:
            pass

        node = Node()
        node.self_ref = node
        ref = weakref.ref(node)
        del node
        # A periodic tick freezes the uncollected cycle: with auto gen2
        # disabled it is now unreachable garbage that only stop() reclaims.
        with gc_policy._lock:
            gc.freeze()
        gc.collect()
        assert ref() is not None, "policy must pin the frozen cycle"

        ext.fpm_gc_stop()
        assert ref() is None, "stop must reclaim cycles frozen by ticks"
    finally:
        gc_policy.stop_gc_policy()
    _assert_gc_equivalent_to_never_benchmarked(gc_policy, thresholds)


def test_invalid_interval_falls_back(monkeypatch):
    monkeypatch.setenv("DYN_FPM_GC_FREEZE_INTERVAL_S", "not-a-number")
    gc_policy = _fresh_module(monkeypatch, None)
    assert gc_policy._interval_seconds() == 60.0


def test_non_finite_interval_falls_back(monkeypatch):
    gc_policy = _fresh_module(monkeypatch, None)
    for raw in ("inf", "-inf", "nan"):
        monkeypatch.setenv("DYN_FPM_GC_FREEZE_INTERVAL_S", raw)
        assert gc_policy._interval_seconds() == 60.0


def test_stop_reestablishes_vllm_serving_freeze(monkeypatch):
    """vLLM freezes the serving heap after startup/warmup (freeze_gc_heap)
    so gen2 never scans model, KV-cache, or CUDA-graph objects. Stopping
    the policy must reclaim benchmark garbage and then put that baseline
    freeze back, not leave the whole heap unfrozen."""
    monkeypatch.setenv("DYN_FPM_GC_FREEZE_INTERVAL_S", "3600")
    thresholds = gc.get_threshold()
    gc_policy = _fresh_module(monkeypatch, "freeze")
    ext = gc_policy.FpmGcWorkerExtension()
    try:
        # Worker ordering: the policy auto-starts on extension import, and
        # vLLM's post-warmup freeze lands afterwards.
        assert ext.fpm_gc_start() is True

        # A GC-tracked stand-in for a static serving object. Plain object()
        # instances and atomic-only dicts are untracked in CPython and would
        # make the visibility assertion below vacuous.
        class Static:
            pass

        sentinel = Static()
        assert gc.is_tracked(sentinel)
        gc.collect()
        gc.freeze()
        assert gc.get_freeze_count() > 0

        class Node:
            pass

        node = Node()
        node.self_ref = node
        ref = weakref.ref(node)
        del node
        with gc_policy._lock:
            gc.freeze()  # a tick pins the benchmark-era cycle

        ext.fpm_gc_stop()

        assert ref() is None, "benchmark garbage must be reclaimed"
        # gc.get_objects() walks generations 0-2 only, never the permanent
        # generation: a live baseline object that is absent from it has been
        # re-frozen. The pre-fix stop (unfreeze without re-freeze) leaves the
        # sentinel visible here.
        assert not any(obj is sentinel for obj in gc.get_objects()), "serving freeze was not re-established after stop"
    finally:
        gc_policy.stop_gc_policy()
        gc.unfreeze()  # do not leave the pytest heap frozen for later tests
    _assert_gc_equivalent_to_never_benchmarked(gc_policy, thresholds)


_LIFECYCLE_CHILD = r"""
import gc, json, os, sys, weakref
sys.path.append(sys.argv[1])  # the runtime directory
os.environ["DYN_FPM_GC_POLICY"] = "freeze"
os.environ["DYN_FPM_GC_FREEZE_INTERVAL_S"] = "3600"
baseline_thresholds = gc.get_threshold()

# Worker semantics: importing the extension module auto-starts the policy.
import vllmbench_worker as gc_policy
ext = gc_policy.FpmGcWorkerExtension()
thread = gc_policy._freeze_thread
assert thread is not None and thread.is_alive()

# vLLM's post-warmup serving freeze happens after the policy is already on.
class Static:
    pass

sentinel = Static()  # GC-tracked stand-in for model/KV/CUDA-graph objects
assert gc.is_tracked(sentinel)
gc.collect()
gc.freeze()
assert gc.get_freeze_count() > 0

class Node:
    pass

node = Node()
node.self_ref = node
bench_cycle = weakref.ref(node)
del node
with gc_policy._lock:
    gc.freeze()  # periodic tick pins the benchmark-era cycle

ext.fpm_gc_stop()  # what the launcher's collective_rpc("fpm_gc_stop") runs

probe = Node()
probe.self_ref = probe
new_cycle = weakref.ref(probe)
del probe
gc.collect()

print(json.dumps({
    "thresholds_restored": gc.get_threshold() == baseline_thresholds,
    "enabled": gc.isenabled(),
    "thread_dead": not thread.is_alive(),
    # permanent-generation membership: absent from gc.get_objects() == frozen
    "freeze_reestablished": not any(o is sentinel for o in gc.get_objects()),
    "benchmark_cycle_reclaimed": bench_cycle() is None,
    "new_cycle_collectible": new_cycle() is None,
    "policy_stopped": gc_policy._started is False,
}))
"""


def test_worker_process_gc_equivalent_after_stop():
    """Process-level equivalence check in a fresh interpreter mirroring a
    model worker (policy auto-started on import, vLLM serving freeze applied
    afterwards): after ``fpm_gc_stop`` the worker's GC state matches a process
    that never benchmarked (thresholds, enabled flag, dead freeze thread,
    serving freeze at least as large as the baseline) and both benchmark-era
    garbage and new cycles are collectible. The normal-vs-abort distinction
    lives in the launcher."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("DYN_FPM_GC")}
    result = subprocess.run(
        [sys.executable, "-c", _LIFECYCLE_CHILD, str(RUNTIME)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    failed = {k: v for k, v in report.items() if v is not True}
    assert not failed, failed


# ---------------------------------------------------------------------------
# The module as vLLM resolves it
# ---------------------------------------------------------------------------


def test_class_paths_resolve_to_this_module():
    """The class paths of ``vllmbench_points`` are what vLLM resolves in the processes it spawns."""
    import vllmbench_worker
    from vllm.utils.import_utils import resolve_obj_by_qualname

    assert resolve_obj_by_qualname(vllmbench_points.RANDOM_KDA_WORKER) is vllmbench_worker.BenchmarkWorker
    assert (
        resolve_obj_by_qualname(vllmbench_points.BENCHMARK_WORKER_EXTENSION)
        is vllmbench_worker.FpmBenchmarkWorkerExtension
    )
    assert resolve_obj_by_qualname(vllmbench_points.GC_WORKER_EXTENSION) is vllmbench_worker.FpmGcWorkerExtension
    assert issubclass(vllmbench_worker.FpmGcWorkerExtension, vllmbench_worker.FpmBenchmarkWorkerExtension)
    assert issubclass(vllmbench_worker.BenchmarkWorker, Worker)


def test_worker_extension_reports_what_the_worker_resolved():
    """The probe the launcher calls by name reads the layer registry and the parallel sizes of the worker."""
    import vllmbench_worker

    class Backend:
        @staticmethod
        def get_name():
            return "FLASH_ATTN"

    class Broken:
        def get_attn_backend(self):
            raise RuntimeError("no backend")

    worker = vllmbench_worker.FpmBenchmarkWorkerExtension()
    worker.rank = 5
    worker.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context={
                "attn": SimpleNamespace(get_attn_backend=lambda: Backend),
                "moe": object(),
                "broken": Broken(),
            },
            cudagraph_mode=None,
            cudagraph_capture_sizes=[1, 2, 4],
        ),
        parallel_config=SimpleNamespace(
            data_parallel_index=1,
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        observability_config=SimpleNamespace(cudagraph_metrics=True),
    )

    assert worker.fpm_engine_probe() == {
        "tp_rank": 1,
        "pp_rank": 0,
        "pcp_rank": 0,
        "worker_rank": 5,
        "dp_rank": 1,
        "attention_backends": {"attn": "FLASH_ATTN"},
        "mla_prefill_backend": None,
        "cudagraph_mode_resolved": None,
        "cudagraph_capture_sizes_resolved": [1, 2, 4],
        "capture_errors": {"broken": "RuntimeError: no backend"},
    }
    assert worker.fpm_disable_cudagraph_metrics() == {"cudagraph_metrics": False}
    assert worker.vllm_config.observability_config.cudagraph_metrics is False


# ---------------------------------------------------------------------------
# The worker extension: the engine probe and the cudagraph-metrics switch. Ported from Dynamo's
# test_vllm_worker_factory.py (the five test_engine_probe_* tests of the extension and
# test_engine_cudagraph_metrics_worker_extension_turns_the_option_off) at the revision the header names.
# ---------------------------------------------------------------------------


class _FakeAttentionBackend:
    def __init__(self, name: str) -> None:
        self._name = name

    def get_name(self) -> str:
        return self._name


class _FakePrefillBackend:
    """A stand-in prefill backend class. vLLM actually stores an *instance*
    of it on MLAAttention.prefill_backend, but the probe tolerates a bare
    class too -- see test_engine_probe_reads_backends_off_the_attention_layers."""


class _FakeAttentionLayer:
    def __init__(self, backend_name: str, prefill_backend=None) -> None:
        self._backend = _FakeAttentionBackend(backend_name)
        if prefill_backend is not None:
            self.prefill_backend = prefill_backend

    def get_attn_backend(self):
        return self._backend


def _fake_worker(
    layers: dict,
    capture_sizes=(1, 2, 8),
    rank: int = 2,
    data_parallel_rank=5,
    data_parallel_index=None,
    tensor_parallel_size=1,
    pipeline_parallel_size=1,
    prefill_context_parallel_size=1,
):
    """A stub worker. Like vLLM's ParallelConfig, its parallel config always has
    every field, and data_parallel_index starts out equal to data_parallel_rank."""
    if data_parallel_index is None:
        data_parallel_index = data_parallel_rank
    return SimpleNamespace(
        rank=rank,
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                static_forward_context=layers,
                cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY"),
                cudagraph_capture_sizes=list(capture_sizes),
            ),
            parallel_config=SimpleNamespace(
                data_parallel_rank=data_parallel_rank,
                data_parallel_index=data_parallel_index,
                tensor_parallel_size=tensor_parallel_size,
                pipeline_parallel_size=pipeline_parallel_size,
                prefill_context_parallel_size=prefill_context_parallel_size,
            ),
        ),
    )


def _engine_probe(worker) -> dict:
    """Run the worker-side engine probe on a stub worker, as vLLM does once
    it has mixed the extension class into the worker class."""
    import vllmbench_worker

    return vllmbench_worker.FpmBenchmarkWorkerExtension.fpm_engine_probe(worker)


class _ExplodingAttentionLayer:
    """A layer whose backend accessor raises, e.g. a half-initialised layer."""

    prefill_backend = _FakePrefillBackend

    def get_attn_backend(self):
        raise RuntimeError("backend selector exploded")


def test_engine_probe_reads_backends_off_the_attention_layers():
    layers = {
        # vLLM stores an *instance* on MLAAttention.prefill_backend (layer
        # 1); the probe must also tolerate a bare class (layer 0).
        "model.layers.0.self_attn.attn": _FakeAttentionLayer("FLASHINFER_MLA", _FakePrefillBackend),
        "model.layers.1.self_attn.attn": _FakeAttentionLayer("FLASHINFER_MLA", _FakePrefillBackend()),
        # A standard (non-MLA) attention layer: it has no prefill_backend
        # attribute at all, the same as real vLLM's non-MLA Attention layers.
        "model.layers.2.self_attn.attn": _FakeAttentionLayer("FLASH_ATTN"),
        # A half-initialised layer whose backend accessor raises: it must be
        # skipped entirely (no entry, no prefill contribution) and must not
        # fail the probe for the healthy layers.
        "model.layers.3.self_attn.attn": _ExplodingAttentionLayer(),
        "model.layers.1.mlp": SimpleNamespace(),
    }

    result = _engine_probe(_fake_worker(layers, rank=6, tensor_parallel_size=4, pipeline_parallel_size=2))

    assert result["attention_backends"] == {
        "model.layers.0.self_attn.attn": "FLASHINFER_MLA",
        "model.layers.1.self_attn.attn": "FLASHINFER_MLA",
        "model.layers.2.self_attn.attn": "FLASH_ATTN",
    }
    assert "model.layers.3.self_attn.attn" not in result["attention_backends"]
    assert result["capture_errors"] == {"model.layers.3.self_attn.attn": "RuntimeError: backend selector exploded"}
    # Only the MLA layers contribute a prefill backend; the standard layer
    # does not dilute or clear it, and the exploding layer never reaches its
    # own prefill_backend attribute. Both the class (layer 0) and the
    # instance (layer 1) resolve to the same name.
    assert result["mla_prefill_backend"] == "_FakePrefillBackend"
    assert result["cudagraph_mode_resolved"] == "FULL_DECODE_ONLY"
    assert result["cudagraph_capture_sizes_resolved"] == [1, 2, 8]
    assert result["dp_rank"] == 5
    assert result["worker_rank"] == 6
    # tp_rank is derived from worker_rank % tensor_parallel_size, never from
    # the raw global rank directly -- 6 % 4 == 2, distinct from both inputs,
    # so this cannot pass by coincidentally echoing one of them.
    assert result["tp_rank"] == 2
    assert result["pp_rank"] == 1
    assert result["pcp_rank"] == 0


@pytest.mark.parametrize(
    "tp_size, pp_size, worker_rank, tp_rank, pp_rank, pcp_rank",
    [
        (1, 1, 1, 0, 0, 1),
        (1, 2, 1, 0, 0, 1),
        (1, 2, 2, 0, 1, 0),
        (2, 2, 7, 1, 1, 1),
        (2, 2, 15, 1, 1, 1),
    ],
)
def test_engine_probe_derives_ranks_with_prefill_context_parallelism(
    tp_size, pp_size, worker_rank, tp_rank, pp_rank, pcp_rank
):
    worker = _fake_worker(
        {},
        rank=worker_rank,
        data_parallel_rank=0,
        data_parallel_index=3,
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=pp_size,
        prefill_context_parallel_size=2,
    )

    result = _engine_probe(worker)

    assert result["tp_rank"] == tp_rank
    assert result["pp_rank"] == pp_rank
    assert result["pcp_rank"] == pcp_rank
    assert result["dp_rank"] == 3


def test_engine_probe_prefers_data_parallel_index_over_zeroed_rank():
    """vLLM zeroes parallel_config.data_parallel_rank on every engine for a
    dense (non-MoE) model under external DP, keeping the true rank only in
    data_parallel_index -- the same trap the scheduler already
    routes around. The probe must not silently report dp_rank=0 here."""
    worker = _fake_worker({}, data_parallel_rank=0, data_parallel_index=3, tensor_parallel_size=4)

    result = _engine_probe(worker)

    assert result["dp_rank"] == 3


def test_engine_probe_reports_unresolved_graph_settings_as_none_and_empty():
    """vLLM leaves cudagraph_mode and cudagraph_capture_sizes None until it has
    resolved them; the probe reports that, not a made-up mode or size."""
    worker = _fake_worker({})
    compilation_config = worker.vllm_config.compilation_config
    compilation_config.cudagraph_mode = None
    compilation_config.cudagraph_capture_sizes = None

    result = _engine_probe(worker)

    assert result["cudagraph_mode_resolved"] is None
    assert result["cudagraph_capture_sizes_resolved"] == []


@pytest.mark.parametrize(
    "missing",
    [
        "data_parallel_index",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
    ],
)
def test_engine_probe_fails_the_call_when_the_parallel_config_lacks_a_field(missing):
    """No fallback reply: the call fails, which the launcher records as a
    failed probe, instead of answering with a guessed rank or the raw global
    rank in place of the TP-local one."""
    worker = _fake_worker({}, rank=7, tensor_parallel_size=4)
    delattr(worker.vllm_config.parallel_config, missing)

    with pytest.raises(AttributeError, match=missing):
        _engine_probe(worker)


def test_engine_cudagraph_metrics_worker_extension_turns_the_option_off(monkeypatch):
    monkeypatch.delenv("DYN_FPM_GC_POLICY", raising=False)
    # Local, after the delenv: importing the module starts the GC policy if it is set.
    from vllmbench_worker import FpmBenchmarkWorkerExtension, FpmGcWorkerExtension

    # vLLM takes one extension class; the GC one replaces the benchmark one
    # when DYN_FPM_GC_POLICY is set, so it must carry the method too.
    assert issubclass(FpmGcWorkerExtension, FpmBenchmarkWorkerExtension)

    class Worker(FpmBenchmarkWorkerExtension):
        """vLLM appends the extension to the worker class's bases."""

        def __init__(self, observability_config):
            self.vllm_config = SimpleNamespace(observability_config=observability_config)

    worker = Worker(SimpleNamespace(cudagraph_metrics=True))
    assert worker.fpm_disable_cudagraph_metrics() == {"cudagraph_metrics": False}
    assert worker.vllm_config.observability_config.cudagraph_metrics is False
    # No fallback reply: a worker without the config fails the call, which the
    # launcher reports, instead of answering as if the option had been turned off.
    with pytest.raises(AttributeError):
        Worker(None).fpm_disable_cudagraph_metrics()
