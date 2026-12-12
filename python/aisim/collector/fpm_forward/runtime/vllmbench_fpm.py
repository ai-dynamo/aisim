# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/common/forward_pass_metrics.py at 77723136624bbcb3270725443f9026dcd6f45d27.
# See THIRD_PARTY_NOTICES.md.

"""
ForwardPassMetrics schema of AISim's vLLM self-benchmark: one record per scheduler iteration.

This module runs inside the vLLM pod, where AISim is not installed: standard library and ``msgspec`` only, and
no import of another ``vllmbench_*`` module.

The structs keep the fields, the defaults and the field order of Dynamo's ``ForwardPassMetrics``, so a record
written as JSON into a rank artifact has the keys AISim already reads from Dynamo's vLLM self-benchmark, and
``encode`` / ``decode`` keep its msgpack form. The self-benchmark scheduler builds one record per measured
forward pass and keeps it in the EngineCore process; nothing here is sent over a socket.
"""

from __future__ import annotations

import logging

import msgspec

logger = logging.getLogger(__name__)

FPM_VERSION: int = 1


class WelfordAccumulator:
    """Welford's online algorithm for count / sum / population-variance.

    Numerically stable single-pass computation -- avoids catastrophic
    cancellation that sum-of-squares can suffer with large values.

    Usage::

        acc = WelfordAccumulator()
        for v in values:
            acc.add(v)
        print(acc.n, acc.s, acc.variance())
    """

    __slots__ = ("_m2", "_mean", "n", "s")

    def __init__(self) -> None:
        self.n = 0
        self.s = 0
        self._mean = 0.0
        self._m2 = 0.0

    def add(self, v: int) -> None:
        self.n += 1
        self.s += v
        delta = v - self._mean
        self._mean += delta / self.n
        delta2 = v - self._mean
        self._m2 += delta * delta2

    def variance(self) -> float:
        if self.n == 0:
            return 0.0
        return self._m2 / self.n


class ScheduledRequestMetrics(
    msgspec.Struct,
    frozen=True,  # type: ignore[call-arg]
    gc=False,
):
    """Metrics for requests scheduled in this iteration"""

    # Number of prefill requests (new requests + chunked prefill continuations).
    num_prefill_requests: int = 0

    # Total tokens being freshly computed for prefill requests in this
    # iteration. Does NOT include prefix-cached or previously-chunked tokens
    # (those are in sum_prefill_kv_tokens). For chunked prefill, this is the
    # chunk size being computed this step.
    sum_prefill_tokens: int = 0

    # Population variance of total prompt lengths (not chunk sizes) across
    # prefill requests. A request with a 10k-token prompt counts as 10k even
    # if only a 2k chunk is computed this iteration.
    var_prefill_length: float = 0.0

    # Total KV cache tokens that must be read (not computed) for prefill
    # requests. Includes prefix cache hits for new requests and previously
    # computed chunks for chunked prefill continuations.
    sum_prefill_kv_tokens: int = 0

    # Number of decode requests (generating output tokens).
    num_decode_requests: int = 0

    # Total KV context length across all decode requests (prompt + generated
    # tokens so far). Reflects the memory pressure from decoding.
    sum_decode_kv_tokens: int = 0

    # Population variance of KV context lengths across decode requests.
    # High variance means a mix of short and long sequences decoding together.
    var_decode_kv_tokens: float = 0.0


class QueuedRequestMetrics(
    msgspec.Struct,
    frozen=True,  # type: ignore[call-arg]
    gc=False,
):
    """Metrics for requests waiting in the queue (not scheduled this iteration).

    All token counts here are raw totals -- prefix cache effects are unknown
    until a request is actually scheduled.
    """

    # Number of queued prefill requests (status=WAITING).
    num_prefill_requests: int = 0

    # Total prompt token count of queued prefill requests.
    sum_prefill_tokens: int = 0

    # Population variance of prompt lengths for queued prefill requests.
    var_prefill_length: float = 0.0

    # Number of queued decode requests (preempted -- were decoding but got
    # evicted back to the waiting queue due to memory pressure).
    num_decode_requests: int = 0

    # Total KV context length of queued decode (preempted) requests.
    sum_decode_kv_tokens: int = 0

    # Population variance of KV context lengths for queued decode requests.
    var_decode_kv_tokens: float = 0.0


class ForwardPassMetrics(
    msgspec.Struct,
    frozen=True,  # type: ignore[call-arg]
    gc=False,
):
    """Per-iteration metrics built by ``VllmBenchScheduler``.

    One record is built per scheduler iteration (one per forward pass). In
    Dynamo's serving path the same struct also carries heartbeats (wall_time=0,
    empty scheduled_requests); the self-benchmark builds none.
    """

    # Schema version. Consumers must check this before interpreting
    # the remaining fields. Bump when the schema changes incompatibly.
    version: int = FPM_VERSION

    # Unique worker identifier (Dynamo runtime connection_id). The
    # self-benchmark has none and leaves the default.
    worker_id: str = ""

    # Data parallel rank. Each DP rank has its own scheduler and ZMQ port.
    dp_rank: int = 0

    # Sequence number per (worker_id, dp_rank) in Dynamo's serving path. A
    # self-benchmark record carries the benchmark_id of its point here.
    counter_id: int = 0

    # Host-clock time of this iteration in seconds, as the scheduler measured
    # it (``vllmbench_scheduler``, "How samples are measured").
    wall_time: float = 0.0

    # Requests that were scheduled and executed in this iteration.
    scheduled_requests: ScheduledRequestMetrics = ScheduledRequestMetrics()

    # Requests that exist in the waiting queue but were not scheduled.
    queued_requests: QueuedRequestMetrics = QueuedRequestMetrics()

    # Id of the engine iteration that this message reports, for a worker whose
    # DP ranks step together: the messages of one iteration from all ranks
    # carry the same id, and the id rises with each iteration and never
    # repeats. None for heartbeats. Always None when the ranks of a worker
    # step on their own, even if each rank counts its steps: equal ids are
    # read as one iteration.
    iteration_id: int | None = None

    def is_idle(self) -> bool:
        """Whether both scheduled and queued work are empty."""
        return self.scheduled_requests == ScheduledRequestMetrics() and self.queued_requests == QueuedRequestMetrics()


_encoder = msgspec.msgpack.Encoder()
_decoder = msgspec.msgpack.Decoder(ForwardPassMetrics)


def encode(metrics: ForwardPassMetrics) -> bytes:
    return _encoder.encode(metrics)


class UnsupportedFpmVersionError(Exception):
    """Raised when a ForwardPassMetrics message has an unrecognised version."""


def decode(data: bytes) -> ForwardPassMetrics | None:
    """Decode a ForwardPassMetrics message, returning None for unknown versions.

    Returns None (and logs a warning) if the message cannot be decoded or
    carries a version this code does not understand, so callers can simply
    skip unsupported messages without crashing.
    """
    try:
        metrics = _decoder.decode(data)
    except Exception:
        logger.warning("Failed to decode ForwardPassMetrics message, skipping")
        return None
    if metrics.version != FPM_VERSION:
        logger.warning(
            "Unsupported ForwardPassMetrics version %d (expected %d), skipping",
            metrics.version,
            FPM_VERSION,
        )
        return None
    return metrics
