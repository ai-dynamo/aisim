# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/benchmark_worker_extension.py, gc_policy.py and benchmark_worker.py at
# 77723136624bbcb3270725443f9026dcd6f45d27, joined into one module. See THIRD_PARTY_NOTICES.md.

"""Model-worker side of AISim's vLLM self-benchmark: the worker extensions, the GC policy and the benchmark worker.

This module runs inside the vLLM pod, where AISim is not installed: standard library, ``torch``, vLLM and the
sibling modules ``vllmbench_points`` and ``vllmbench_kv_groups`` by flat name. vLLM resolves its three classes
by qualified name (``vllmbench_points`` holds the paths) in the processes it spawns.

Worker extensions
    ``AsyncLLM.collective_rpc`` reaches the model workers through the engine-core
    client, which encodes the RPC with msgpack and refuses a Python callable
    unless ``VLLM_ALLOW_INSECURE_SERIALIZATION=1``; a method name always goes
    through. vLLM adds the class named by ``--worker-extension-cls`` to every
    model worker's bases, so a method defined on ``FpmBenchmarkWorkerExtension``
    can be called as ``collective_rpc("<method name>")``. The launcher calls them
    by name after a self-benchmark.

GC pause mitigation
    CPython gen2 (full) collections walk every tracked object and trigger on
    the 25% long-lived-growth rule, so their pauses grow with the heap: over a
    30k-point benchmark sweep pauses were measured rising from ~0.4s to ~9s at
    geometrically spaced iteration indices (ratio ~1.23), inside the vLLM
    worker processes. Under TP/DP lockstep a single worker's pause stalls the
    whole forward pass, and with the scheduler's host-side wall_time it lands
    in the measured latency as a 3-200x outlier.

    ``gc.freeze()`` moves currently tracked objects into the permanent
    generation, excluding them from future collections: after a periodic
    freeze, gen2 only walks objects allocated since the previous tick, so the
    pause is bounded by the allocation rate instead of total heap size.
    The policy's only goal is keeping GC pauses out of measured wall_time:
    automatic gen2 collections are disabled entirely and the periodic tick
    only freezes (no traversal, no pause). Cyclic garbage is therefore NOT
    reclaimed while the policy is active - acceptable for benchmark sweeps;
    long-running processes can reclaim it by calling :func:`gc_maintain`
    from an untimed window.

    The policy is env-gated and off by default:

      DYN_FPM_GC_POLICY=freeze        enable the periodic freeze loop
      DYN_FPM_GC_FREEZE_INTERVAL_S=60 tick interval in seconds

    Coverage:
      * worker processes  - pass ``--worker-extension-cls
        vllmbench_worker.FpmGcWorkerExtension``; resolving the class
        imports this module inside every worker, which auto-starts the
        policy (no collective_rpc required). The RPC methods remain
        available for explicit control.
      * engine-core process - ``VllmBenchScheduler`` imports this module,
        calls :func:`start_gc_policy` when benchmarking starts, and
        :func:`stop_gc_policy` when it deactivates.

    Apart from that env-gated start, importing this module has no side effect.

Benchmark worker
    GPU-side initialization of private self-benchmark recurrent states. Only the
    opt-in benchmark worker (``--benchmark-randomize-kda-state``) uses
    ``BenchmarkWorker``. Real attention prefixes are untouched; random recurrent
    states are a synthetic performance input, not valid model history.
    Preparation finishes in the discarded admission step.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import logging
import math
import os
import threading
from collections.abc import Sequence
from typing import Any

import torch
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu_worker import Worker
from vllmbench_kv_groups import kv_group_is_state
from vllmbench_points import RANDOM_KDA_BOUND, RANDOM_KDA_REQUEST_PREFIX

# A child of vLLM's logger. vLLM configures only its own logger tree in the EngineCore and worker processes, so a
# logger outside that tree would drop every INFO line of the GC policy there.
logger = logging.getLogger(f"vllm.{__name__}")


# ---------------------------------------------------------------------------
# Worker extension: methods the launcher calls by name
# ---------------------------------------------------------------------------


class FpmBenchmarkWorkerExtension:
    """vLLM worker extension for the launcher's post-benchmark worker calls."""

    # Set by vLLM's WorkerBase. A bare annotation adds no class attribute, so it
    # cannot trip vLLM's check for names the worker class already has.
    vllm_config: Any
    rank: int

    def fpm_disable_cudagraph_metrics(self) -> dict[str, Any]:
        """Turn vLLM's ``cudagraph_metrics`` off in this worker.

        The model runner reads the option on every step, so the change takes
        effect from the next forward pass. The launcher calls this only when it
        found the option, so a worker without ``vllm_config`` or its
        ``observability_config`` fails the call.
        """
        self.vllm_config.observability_config.cudagraph_metrics = False
        return {"cudagraph_metrics": False}

    def fpm_engine_probe(self) -> dict[str, Any]:
        """Report what this worker resolved: attention backends and graphs.

        vLLM chooses the attention backend inside the worker
        (``Attention.__init__`` -> ``get_attn_backend``) and never writes the
        result back into ``VllmConfig``, so the layer registry in
        ``compilation_config.static_forward_context`` is the only place the
        resolved names exist. Same attribute names in vLLM 0.28.0 to 0.30.0.
        A worker whose config lacks one of the fields read here fails the call,
        which the launcher records as a failed probe.
        """
        compilation_config = self.vllm_config.compilation_config
        parallel_config = self.vllm_config.parallel_config
        backends: dict[str, str] = {}
        prefill_backends: list[str] = []
        capture_errors: dict[str, str] = {}
        for name, layer in compilation_config.static_forward_context.items():
            # Only attention layers define get_attn_backend; the registry also
            # holds other layers (MoE, for one).
            get_backend = getattr(layer, "get_attn_backend", None)
            if not callable(get_backend):
                continue
            try:
                backends[name] = get_backend().get_name()
            except Exception as error:
                # Not re-raised: the failed layer is kept in capture_errors and
                # the probe still reports the others.
                capture_errors[name] = f"{type(error).__name__}: {error}"
                continue
            # Only MLA layers have a prefill backend.
            prefill = getattr(layer, "prefill_backend", None)
            if prefill is not None:
                # MLA layers hold a backend instance; tolerate a bare class.
                prefill_class = prefill if isinstance(prefill, type) else type(prefill)
                prefill_backends.append(prefill_class.__name__)
        unique_prefill = sorted(set(prefill_backends))
        worker_rank = self.rank
        # vLLM zeroes parallel_config.data_parallel_rank on every engine for a
        # dense (non-MoE) model under external DP, keeping the true rank only
        # in data_parallel_index -- the same trap
        # VllmBenchScheduler._resolve_dp_rank already routes around, so
        # engine.resolved.dp_rank does not silently disagree with
        # engine.parallel.data_parallel_rank / dp.rank in the same artifact.
        dp_rank = parallel_config.data_parallel_index
        # No live process group is guaranteed where this method runs.
        # vLLM orders ranks as DP x PP x PCP x TP, so derive the model-parallel
        # ranks from the worker rank while keeping the explicit DP identity.
        tp_size = parallel_config.tensor_parallel_size
        pp_size = parallel_config.pipeline_parallel_size
        pcp_size = parallel_config.prefill_context_parallel_size
        cudagraph_mode = compilation_config.cudagraph_mode
        return {
            "tp_rank": worker_rank % tp_size,
            "pp_rank": (worker_rank // (tp_size * pcp_size)) % pp_size,
            "pcp_rank": (worker_rank // tp_size) % pcp_size,
            "worker_rank": worker_rank,
            "dp_rank": dp_rank,
            "attention_backends": backends,
            "mla_prefill_backend": (unique_prefill[0] if len(unique_prefill) == 1 else None),
            "cudagraph_mode_resolved": (None if cudagraph_mode is None else cudagraph_mode.name),
            "cudagraph_capture_sizes_resolved": [
                int(size) for size in compilation_config.cudagraph_capture_sizes or []
            ],
            "capture_errors": capture_errors,
        }


# ---------------------------------------------------------------------------
# GC policy: periodic gc.freeze() while benchmarking
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_started = False
_stop_event: threading.Event | None = None
_freeze_thread: threading.Thread | None = None
_saved_gen2_threshold: int | None = None


def _policy() -> str:
    return os.environ.get("DYN_FPM_GC_POLICY", "").strip().lower()


def _interval_seconds() -> float:
    raw = os.environ.get("DYN_FPM_GC_FREEZE_INTERVAL_S", "60")
    try:
        value = float(raw)
    except ValueError:
        logger.warning("invalid DYN_FPM_GC_FREEZE_INTERVAL_S=%r, using 60", raw)
        return 60.0
    if not math.isfinite(value):
        logger.warning("invalid DYN_FPM_GC_FREEZE_INTERVAL_S=%r, using 60", raw)
        return 60.0
    return max(1.0, value)


def gc_maintain() -> int:
    """Reclaim cyclic garbage from an untimed window, then re-freeze.

    Unfreeze first: the periodic ticks freeze unreachable-but-uncollected
    cycles into the permanent generation, which ``gc.collect()`` never
    scans. The full-heap walk this costs is why callers must be outside
    any measured window.
    """
    # Serialize with the periodic tick: a freeze fired between unfreeze()
    # and collect() would re-freeze the garbage this call is meant to
    # reclaim, silently turning the maintenance pass into a no-op.
    with _lock:
        gc.unfreeze()
        gc.collect()
        gc.freeze()
    return gc.get_freeze_count()


def _freeze_loop(interval: float, stop: threading.Event) -> None:
    while not stop.wait(interval):
        try:
            # freeze only: O(1) generation-list splice, no heap traversal,
            # no pause. Never collect on the timer (a periodic collect walks
            # the unfrozen heap) and never call gc.get_freeze_count() here
            # (it walks the whole permanent generation: measured 0.4-4s
            # pauses once millions of objects are frozen). Serialized with
            # gc_maintain() through _lock.
            with _lock:
                gc.freeze()
        except Exception:  # pragma: no cover - defensive
            logger.exception("fpm gc tick failed; freeze loop exiting")
            raise


def start_gc_policy() -> bool:
    """Idempotently start the env-gated freeze loop in this process."""
    global _started, _stop_event, _freeze_thread, _saved_gen2_threshold
    if _policy() != "freeze":
        return False
    with _lock:
        if _started:
            return True
        # One-time setup. Automatic full (gen2) collections are the pause
        # source: they walk every tracked object and grow with the heap
        # (measured 0.4s -> 9s over a sweep). Disable them outright; gen0/1
        # stay enabled and only walk objects younger than the last freeze.
        t0, t1, _saved_gen2_threshold = gc.get_threshold()
        gc.set_threshold(t0, t1, 1 << 30)
        gc.freeze()
        interval = _interval_seconds()
        _stop_event = threading.Event()
        _freeze_thread = threading.Thread(
            target=_freeze_loop,
            args=(interval, _stop_event),
            name="fpm-gc-freeze",
            daemon=True,
        )
        _freeze_thread.start()
        _started = True
    logger.info(
        "FPM GC policy active: auto-gen2 disabled, gc.freeze() every %.0fs (pid=%d)",
        interval,
        os.getpid(),
    )
    return True


def stop_gc_policy() -> None:
    """Restore the GC state of a process that never benchmarked once benchmarking ends.

    Stops the freeze loop, re-enables automatic gen2 collections, reclaims
    the benchmark-era garbage (including cycles the periodic ticks froze),
    and then re-establishes vLLM's own serving freeze. vLLM deliberately
    freezes the EngineCore startup heap and each GPU worker's post-warmup
    heap (``vllm.utils.gc_utils.freeze_gc_heap``: collect every generation,
    then ``gc.freeze()``) so gen2 never scans model weights, KV caches, or
    CUDA graphs during inference; a bare ``gc.unfreeze()`` here would strip
    that baseline and leave the process paying larger gen2 pauses than one
    that never benchmarked. Idempotent; no-op if the policy never started.
    """
    global _started, _stop_event, _freeze_thread, _saved_gen2_threshold
    with _lock:
        if not _started:
            return
        stop_event = _stop_event
        thread = _freeze_thread
        saved_gen2_threshold = _saved_gen2_threshold
        if stop_event is not None:
            stop_event.set()
        if saved_gen2_threshold is not None:
            t0, t1, _ = gc.get_threshold()
            gc.set_threshold(t0, t1, saved_gen2_threshold)
        _started = False
        _stop_event = None
        _freeze_thread = None
        _saved_gen2_threshold = None
    if thread is not None:
        thread.join(timeout=5.0)
    # Serialized like gc_maintain(): a late tick must not interleave with
    # the unfreeze/collect/freeze sequence.
    with _lock:
        gc.unfreeze()
        gc.collect()
        # Mirror freeze_gc_heap(): a full collection has already promoted
        # every survivor to the oldest generation, so freezing now pins the
        # static serving heap vLLM intended to exclude from collection plus
        # whatever benchmark-era objects are still alive at this point (a
        # small superset of the baseline; anything in it that dies later is
        # never reclaimed, which matches the behaviour of vLLM's own freeze
        # for long-lived startup objects).
        gc.freeze()
    logger.info(
        "FPM GC policy stopped: auto-gen2 restored, serving freeze re-established (pid=%d)",
        os.getpid(),
    )


class FpmGcWorkerExtension(FpmBenchmarkWorkerExtension):
    """vLLM worker extension exposing GC control inside worker processes.

    vLLM takes one extension class and this one replaces the benchmark
    extension when ``DYN_FPM_GC_POLICY`` is set, so it inherits its methods.
    """

    def fpm_gc_start(self) -> bool:
        return start_gc_policy()

    def fpm_gc_stop(self) -> None:
        return stop_gc_policy()

    def fpm_gc_maintain(self) -> int:
        return gc_maintain()


# ---------------------------------------------------------------------------
# Benchmark worker: random recurrent states for synthetic decode requests
# ---------------------------------------------------------------------------


def fill_recurrent_states(
    states: Sequence[torch.Tensor],
    block_ids: Sequence[int],
    *,
    request_id: str,
    layer_name: str,
    rank: int,
) -> None:
    """Fill only allocated state slots, without changing the model's RNG stream."""
    for tensor_index, state in enumerate(states):
        if not state.is_floating_point():
            raise ValueError("Random benchmark state requires floating-point cache tensors")
        seed_input = f"{request_id}:{layer_name}:{rank}:{tensor_index}".encode()
        seed = int.from_bytes(hashlib.blake2b(seed_input, digest_size=8).digest(), "little")
        generator = torch.Generator(device=state.device).manual_seed(seed)
        for block_id in block_ids:
            if not 0 < block_id < state.shape[0]:
                raise ValueError(f"Invalid synthetic recurrent-state block: {block_id}")
            state[block_id].uniform_(-RANDOM_KDA_BOUND, RANDOM_KDA_BOUND, generator=generator)


class BenchmarkWorker(Worker):
    """Standard vLLM GPU worker with opt-in synthetic KDA admission."""

    _benchmark_kda_active = False

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        super().initialize_from_config(kv_cache_config)
        self._benchmark_kda_layers = []
        context = self.vllm_config.compilation_config.static_forward_context
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            # Older vLLM: one kv_cache_spec per group; newer: per-layer specs.
            if kv_group_is_state(group):
                for name in group.layer_names:
                    self._benchmark_kda_layers.append((group_id, name, context[name].kv_cache))
        if not self._benchmark_kda_layers:
            raise ValueError("--benchmark-randomize-kda-state requires recurrent cache groups")
        # V1 wraps zeroing on the runner; V2 exposes the zeroer directly.
        # Native initialization can omit the V2 zeroer when the cache dtype
        # needs no automatic zeroing, but benchmark shadows still request it.
        zero_blocks = getattr(self.model_runner, "_zero_block_ids", None)
        if not callable(zero_blocks):
            zeroer = getattr(self.model_runner, "kv_block_zeroer", None)
            init_zeroer = getattr(self.model_runner, "_init_kv_zero_meta", None)
            if zeroer is None and callable(init_zeroer):
                init_zeroer()
                zeroer = getattr(self.model_runner, "kv_block_zeroer", None)
            zero_blocks = getattr(zeroer, "zero_block_ids", None)
        if not callable(zero_blocks):
            raise ValueError("Random KDA benchmarking requires a vLLM GPU runner KV-zeroing API")
        self._benchmark_zero_block_ids = zero_blocks
        self._benchmark_kda_active = True

    def finish_benchmark_kda_state(self) -> None:
        """Called by the launcher after the benchmark, including benchmark failure cleanup."""
        self._benchmark_kda_active = False
        self._benchmark_kda_layers = []

    @torch.inference_mode()
    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        if self._benchmark_kda_active:
            requests = [
                req for req in scheduler_output.scheduled_new_reqs if req.req_id.startswith(RANDOM_KDA_REQUEST_PREFIX)
            ]
            if requests:
                # Native zeroing normally runs inside execute_model. Do it now
                # and consume only this copy's zeroing list so it cannot erase
                # the random values before attention executes. In particular,
                # the typed KDA views alias the same backing pool as MLA.
                scheduler_output = copy.copy(scheduler_output)
                if scheduler_output.new_block_ids_to_zero:
                    self._benchmark_zero_block_ids(scheduler_output.new_block_ids_to_zero)
                    scheduler_output.new_block_ids_to_zero = None
                for req in requests:
                    for group_id, name, states in self._benchmark_kda_layers:
                        block_ids = sorted(set(req.block_ids[group_id]) - {0})
                        if not block_ids:
                            raise ValueError("Synthetic recurrent state must have a non-null block")
                        fill_recurrent_states(
                            states,
                            block_ids,
                            request_id=req.req_id,
                            layer_name=name,
                            rank=self.rank,
                        )
                # This work belongs to admission, never to the measured steady
                # steps, even when the runner returns asynchronous outputs.
                torch.cuda.current_stream(self.device).synchronize()
        return super().execute_model(scheduler_output)


# Auto-start when a worker process imports this module while resolving
# worker_extension_cls or worker_cls (vllmbench_points holds the class paths
# as literals for the same reason: importing this module starts the policy in
# the importing process). The engine-core process instead imports lazily and
# starts from VllmBenchScheduler._bench_init, so an engine without an active
# benchmark never runs the policy. No-op unless DYN_FPM_GC_POLICY is set.
start_gc_policy()
