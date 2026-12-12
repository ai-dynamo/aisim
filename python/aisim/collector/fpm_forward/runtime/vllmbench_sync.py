# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/instrumented_scheduler.py at 77723136624bbcb3270725443f9026dcd6f45d27:
# ``_BenchmarkSynchronizer``. Its power-window rounds are removed. See THIRD_PARTY_NOTICES.md.

"""Attention-DP synchronizer of AISim's vLLM self-benchmark.

This module runs inside the vLLM pod, in the EngineCore process of every attention-DP rank, where AISim is not
installed: standard library, ``zmq`` and the sibling module ``vllmbench_types`` by flat name. It uses no vLLM
name itself and is used only when ``data_parallel_size`` is above 1.

Rank 0 binds a ROUTER socket on ``DYN_FORWARDPASS_METRIC_PORT + dp_size`` and every other rank connects a
DEALER socket to it. The messages are JSON. Every call blocks on the engine loop thread: capacity negotiation,
grid digest comparison, the KV warm-up stage rounds, the READY/PREPARE/ARM/GO barrier before the first forward
pass of a point, the result exchange, the soft-timeout boundary decision, cleanup and abort.

The capacity negotiation, the result exchange and the cleanup round also carry the state of GPU iteration
timing: a rank says with its capacity whether it times on the GPU, a rank whose timing became invalid reports
the reason, and every rank receives the same group view, so that all ranks of a run end on one clock.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict

import zmq
from vllmbench_types import (
    BenchmarkPoint,
    _benchmark_point_digest,
    _BenchmarkCapacityEnvelope,
    _BenchmarkGroupResult,
    _BenchmarkStageRound,
)

# A child of vLLM's logger; see ``vllmbench_types``.
logger = logging.getLogger(f"vllm.{__name__}")


class _BenchmarkSynchronizer:
    """Align one measured benchmark iteration across attention-DP ranks.

    Rank 0 owns a ROUTER socket and every other rank owns a DEALER socket. A
    scheduler first constructs its complete measured ``SchedulerOutput``, then
    blocks here until every rank reports the same benchmark point. Rank 0 uses
    a prepare/arm handshake before sending ``GO`` so a rank that disappeared
    after READY cannot release the remaining ranks into an ADP collective. The
    scheduler records its schedule timestamp after ``GO``, so barrier wait is
    excluded from the measured iteration wall time. Small post-GO delivery and
    model-runner launch skew can remain because this operates at scheduler level.

    The KV warm-up stage round (``stage_round``) is a blocking phase like the
    others, but every rank enters it at the same point of every idle step,
    before its forward pass, so no rank ever blocks here while a peer is
    still running the collective forward passes of its build.
    """

    MAX_SYNC_TIMEOUT_SECONDS = 10
    FINAL_GO_GRACE_SECONDS = 1
    # Wait budget of the capacity phase alone. A rank reports its capacity
    # only after proving the host-local inputs of the KV warm-up (dataset
    # download, hash and parse, tokenizer load, content probe), and that
    # work takes far longer on a cold host than the protocol timeout allows
    # between ranks. The phase precedes every measurement, so a long wait
    # costs startup time only.
    CAPACITY_TIMEOUT_SECONDS = 300
    # Stage status a rank reports in a warm-up round (``stage_round``).
    STAGE_PHASES = ("none", "building", "done")

    def __init__(
        self,
        *,
        dp_rank: int,
        dp_size: int,
        master_ip: str,
        port: int,
        timeout: float,
        endpoint: str | None = None,
    ) -> None:
        if dp_size < 2:
            raise ValueError("benchmark synchronization requires dp_size >= 2")
        if not 0 <= dp_rank < dp_size:
            raise ValueError(f"invalid dp_rank={dp_rank} for dp_size={dp_size}")

        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.port = port
        self._timeout_ms = max(
            1,
            min(int(timeout * 1000), self.MAX_SYNC_TIMEOUT_SECONDS * 1000),
        )
        self._run_id = uuid.uuid4().hex if dp_rank == 0 else None
        self._ctx = zmq.Context.instance()

        if dp_rank == 0:
            self._socket = self._ctx.socket(zmq.ROUTER)
            self._socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
            self._endpoint = endpoint or f"tcp://*:{port}"
            self._socket.bind(self._endpoint)
        else:
            self._socket = self._ctx.socket(zmq.DEALER)
            self._socket.setsockopt(zmq.IDENTITY, str(dp_rank).encode())
            self._endpoint = endpoint or f"tcp://{master_ip}:{port}"
            self._socket.connect(self._endpoint)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._cleanup_complete = False
        self._flush_on_close = False

    @property
    def run_id(self) -> str | None:
        return self._run_id

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_ms / 1000

    @property
    def capacity_timeout_seconds(self) -> float:
        return max(self.timeout_seconds, float(self.CAPACITY_TIMEOUT_SECONDS))

    def close(self) -> None:
        linger = (
            self._timeout_ms + int(self.FINAL_GO_GRACE_SECONDS * 1000)
            if self._cleanup_complete or self._flush_on_close
            else 0
        )
        self._socket.close(linger=linger)

    def negotiate_capacity(
        self, local_capacity: _BenchmarkCapacityEnvelope, *, require_gpu_timing: bool = False
    ) -> _BenchmarkCapacityEnvelope:
        """Agree on the minimum capacity that every attention-DP rank can run.

        The wait for the peers' reports (rank 0 for every follower's capacity,
        a follower for rank 0's result) runs on the capacity budget; the
        acknowledgement round after it keeps the protocol timeout.

        ``require_gpu_timing`` counts on rank 0, which makes the common
        envelope: a group that requires GPU timing is refused there when its
        ranks differ in it (``_BenchmarkCapacityEnvelope.common``)."""
        message = {
            "type": "capacity",
            "benchmark_id": 0,
            "dp_rank": self.dp_rank,
            "capacity": asdict(local_capacity),
        }
        if self.dp_rank == 0:
            return self._coordinate_capacity(message, require_gpu_timing=require_gpu_timing)

        deadline = time.monotonic() + self.capacity_timeout_seconds
        self._socket.send_json(message)
        reply = self._recv_follower(deadline, 0, "capacity_result")
        common_capacity = _BenchmarkCapacityEnvelope.from_dict(reply.get("capacity"))
        self._socket.send_json(
            {
                "type": "capacity_ack",
                "benchmark_id": 0,
                "dp_rank": self.dp_rank,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds
        self._recv_follower(deadline, 0, "capacity_commit")
        return common_capacity

    def synchronize_grid(
        self,
        *,
        grid_digest: str,
        expected_points: int,
        missing_phases: Sequence[str],
    ) -> None:
        """Verify that all ranks built the same complete grid before warmup."""
        message = {
            "type": "grid",
            "benchmark_id": 0,
            "dp_rank": self.dp_rank,
            "grid_digest": grid_digest,
            "expected_points": expected_points,
            "missing_phases": list(missing_phases),
        }
        if self.dp_rank == 0:
            self._coordinate_grid(message)
            return

        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(message)
        self._recv_follower(deadline, 0, "grid_prepare")
        self._socket.send_json(
            {
                "type": "grid_ack",
                "benchmark_id": 0,
                "dp_rank": self.dp_rank,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds
        self._recv_follower(deadline, 0, "grid_commit")

    def synchronize(
        self,
        point: BenchmarkPoint,
        output_summary: dict | None = None,
        validation_error: str | None = None,
    ) -> str:
        ready = {
            "type": "ready",
            "dp_rank": self.dp_rank,
            "benchmark_id": point.benchmark_id,
            "point_digest": _benchmark_point_digest(point),
            "output_summary": output_summary or {},
            "validation_error": validation_error,
        }
        if self.dp_rank == 0:
            return self._coordinate(ready)

        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(ready)
        self._follower_phase(deadline, point.benchmark_id, "prepare", "prepared")
        deadline = time.monotonic() + self.timeout_seconds
        self._follower_phase(deadline, point.benchmark_id, "arm", "armed")
        go_deadline = time.monotonic() + self.timeout_seconds + self.FINAL_GO_GRACE_SECONDS
        reply = self._recv_follower(go_deadline, point.benchmark_id, "go")
        run_id = reply.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise RuntimeError("attention-DP benchmark GO did not include run_id")
        if self._run_id is not None and self._run_id != run_id:
            raise RuntimeError(
                f"attention-DP benchmark run_id changed during the sweep: expected={self._run_id} actual={run_id}"
            )
        self._run_id = run_id
        return run_id

    def _coordinate_capacity(
        self, local_message: dict, *, require_gpu_timing: bool = False
    ) -> _BenchmarkCapacityEnvelope:
        capacities = {0: _BenchmarkCapacityEnvelope.from_dict(local_message.get("capacity"))}
        identities: dict[int, bytes] = {}
        seen_identities: set[bytes] = set()
        deadline = time.monotonic() + self.capacity_timeout_seconds
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, 0)
                seen_identities.add(identity)
                rank = message.get("dp_rank")
                if (
                    message.get("type") != "capacity"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                    or rank in identities
                    or identity != str(rank).encode()
                ):
                    raise RuntimeError(f"invalid attention-DP benchmark capacity: {message}")
                capacities[rank] = _BenchmarkCapacityEnvelope.from_dict(message.get("capacity"))
                identities[rank] = identity

            # In rank order, whatever the order of arrival: the common envelope names a rank by its place.
            common_capacity = _BenchmarkCapacityEnvelope.common(
                [capacities[rank] for rank in range(self.dp_size)], require_gpu_timing=require_gpu_timing
            )
            self._send_to_all(
                identities,
                {
                    "type": "capacity_result",
                    "benchmark_id": 0,
                    "capacity": asdict(common_capacity),
                },
            )
            self._coordinate_phase(
                identities,
                time.monotonic() + self.timeout_seconds,
                benchmark_id=0,
                expected_type="capacity_ack",
            )
            self._send_to_all(
                identities,
                {"type": "capacity_commit", "benchmark_id": 0},
            )
            return common_capacity
        except Exception as error:
            self._notify_error(seen_identities, str(error))
            raise

    def _coordinate_grid(self, local_message: dict) -> None:
        expected = {
            "grid_digest": local_message.get("grid_digest"),
            "expected_points": local_message.get("expected_points"),
            "missing_phases": local_message.get("missing_phases"),
        }
        identities: dict[int, bytes] = {}
        seen_identities: set[bytes] = set()
        mismatches: list[str] = []
        deadline = time.monotonic() + self.timeout_seconds
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, 0)
                seen_identities.add(identity)
                rank = message.get("dp_rank")
                if (
                    message.get("type") != "grid"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                    or rank in identities
                    or identity != str(rank).encode()
                ):
                    raise RuntimeError(f"invalid attention-DP benchmark grid report: {message}")
                actual = {
                    "grid_digest": message.get("grid_digest"),
                    "expected_points": message.get("expected_points"),
                    "missing_phases": message.get("missing_phases"),
                }
                if actual != expected:
                    mismatches.append(
                        f"attention-DP benchmark grid mismatch on rank {rank}: rank0={expected} rank{rank}={actual}"
                    )
                identities[rank] = identity

            if mismatches:
                raise RuntimeError("; ".join(mismatches))
            self._send_to_all(
                identities,
                {"type": "grid_prepare", "benchmark_id": 0},
            )
            self._coordinate_phase(
                identities,
                time.monotonic() + self.timeout_seconds,
                benchmark_id=0,
                expected_type="grid_ack",
            )
            self._send_to_all(
                identities,
                {"type": "grid_commit", "benchmark_id": 0},
            )
        except Exception as error:
            self._notify_error(seen_identities, str(error))
            raise

    @staticmethod
    def _group_gpu_timing_invalid(reasons: dict[int, object]) -> str | None:
        """The group view of GPU iteration timing: the reason of the lowest rank that reports one, with the rank."""
        for rank in sorted(reasons):
            reason = reasons[rank]
            if reason is not None:
                return f"rank {rank}: {reason}"
        return None

    @staticmethod
    def _read_gpu_timing_invalid(message: dict, what: str) -> str | None:
        reason = message.get("gpu_timing_invalid")
        if reason is not None and (not isinstance(reason, str) or not reason):
            raise RuntimeError(f"attention-DP benchmark {what} has an invalid GPU timing state")
        return reason

    def collect_result(
        self,
        point: BenchmarkPoint,
        fpms: list[dict],
        *,
        stop_requested: bool = False,
        stop_deadline_monotonic: float | None = None,
        gpu_timing_invalid: str | None = None,
    ) -> _BenchmarkGroupResult:
        """Gather one completed iteration and agree whether to stop the sweep.

        ``gpu_timing_invalid`` is why GPU iteration timing is invalid on this rank, or None. The group result
        names the lowest rank that reported a reason, the same on every rank.
        """
        result = {
            "type": "result",
            "dp_rank": self.dp_rank,
            "benchmark_id": point.benchmark_id,
            "point_digest": _benchmark_point_digest(point),
            "fpms": fpms,
            "stop_requested": stop_requested,
            "gpu_timing_invalid": gpu_timing_invalid,
        }
        if self.dp_rank == 0:
            return self._coordinate_results(result, stop_deadline_monotonic)

        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(result)
        self._recv_follower(deadline, point.benchmark_id, "group_prepare")
        stop_requested = stop_requested or self._deadline_elapsed(stop_deadline_monotonic)
        self._socket.send_json(
            {
                "type": "group_prepared",
                "dp_rank": self.dp_rank,
                "benchmark_id": point.benchmark_id,
                "stop_requested": stop_requested,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds
        reply = self._recv_follower(deadline, point.benchmark_id, "group")
        rank_results = reply.get("rank_results")
        if not isinstance(rank_results, list):
            raise RuntimeError("attention-DP benchmark group has no rank results")
        group_stop_requested = reply.get("stop_requested")
        if not isinstance(group_stop_requested, bool):
            raise RuntimeError("attention-DP benchmark group has invalid stop decision")
        group_gpu_timing_invalid = self._read_gpu_timing_invalid(reply, "group")
        self._socket.send_json(
            {
                "type": "group_ack",
                "dp_rank": self.dp_rank,
                "benchmark_id": point.benchmark_id,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds + self.FINAL_GO_GRACE_SECONDS
        self._recv_follower(deadline, point.benchmark_id, "group_commit")
        return _BenchmarkGroupResult(rank_results, group_stop_requested, group_gpu_timing_invalid)

    def abort(self, error: str) -> None:
        """Notify peers before local benchmark cleanup closes the socket."""
        if self.dp_rank == 0:
            self._notify_error(self._all_follower_identities(), f"rank 0: {error}")
            return
        self._socket.send_json({"type": "abort", "dp_rank": self.dp_rank, "error": error})
        self._flush_on_close = True

    def synchronize_boundary(
        self,
        benchmark_id: int,
        stop_requested: bool,
        *,
        stop_deadline_monotonic: float | None = None,
    ) -> bool:
        """Agree whether another benchmark point may start."""
        boundary = {
            "type": "boundary",
            "dp_rank": self.dp_rank,
            "benchmark_id": benchmark_id,
            "stop_requested": stop_requested,
        }
        if self.dp_rank == 0:
            return self._coordinate_boundary(boundary, stop_deadline_monotonic)

        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(boundary)
        self._recv_follower(deadline, benchmark_id, "boundary_prepare")
        stop_requested = stop_requested or self._deadline_elapsed(stop_deadline_monotonic)
        self._socket.send_json(
            {
                "type": "boundary_prepared",
                "dp_rank": self.dp_rank,
                "benchmark_id": benchmark_id,
                "stop_requested": stop_requested,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds
        reply = self._recv_follower(deadline, benchmark_id, "boundary_decision")
        group_stop_requested = reply.get("stop_requested")
        if not isinstance(group_stop_requested, bool):
            raise RuntimeError("attention-DP benchmark boundary has invalid decision")
        self._socket.send_json(
            {
                "type": "boundary_ack",
                "dp_rank": self.dp_rank,
                "benchmark_id": benchmark_id,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds + self.FINAL_GO_GRACE_SECONDS
        self._recv_follower(deadline, benchmark_id, "boundary_commit")
        return group_stop_requested

    def synchronize_cleanup(self, gpu_timing_invalid: str | None = None) -> str | None:
        """Confirm every rank cleared synthetic state before publishing results.

        ``gpu_timing_invalid`` is why GPU iteration timing is invalid on this rank, or None. Returns the group
        view, as ``collect_result`` does: the last word on the clock the ranks publish.
        """
        benchmark_id = 0
        ready = {
            "type": "cleanup_ready",
            "dp_rank": self.dp_rank,
            "benchmark_id": benchmark_id,
            "gpu_timing_invalid": gpu_timing_invalid,
        }
        if self.dp_rank == 0:
            group_gpu_timing_invalid = self._coordinate_cleanup(ready)
            self._cleanup_complete = True
            return group_gpu_timing_invalid

        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(ready)
        release = self._recv_follower(deadline, benchmark_id, "cleanup_release")
        group_gpu_timing_invalid = self._read_gpu_timing_invalid(release, "cleanup release")
        self._socket.send_json(
            {
                "type": "cleanup_ack",
                "dp_rank": self.dp_rank,
                "benchmark_id": benchmark_id,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds + self.FINAL_GO_GRACE_SECONDS
        self._recv_follower(deadline, benchmark_id, "cleanup_complete")
        self._cleanup_complete = True
        return group_gpu_timing_invalid

    def stage_round(self, seq: int, batch: int | None, phase: str, ok: bool | None) -> _BenchmarkStageRound:
        """Exchange this rank's warm-up stage status with the group; blocking.

        Every attention-DP rank calls this once per idle DECODE_SWEEP step, at
        the same point of the step and before its forward pass, so no rank
        ever waits here while a peer is still inside a collective. ``seq`` is
        this rank's count of rounds, ``phase`` is ``"none"`` (no stage
        active), ``"building"`` or ``"done"``, and ``ok`` is the local outcome
        once done. Rank 0 collects every follower's status and every rank
        receives the same group view in the same step: ``all_done`` once every
        rank is done, with the verdict ``ok`` = every local outcome ok. A
        follower whose ``seq`` or ``batch`` disagrees with rank 0 has fallen
        out of lockstep; that is a protocol error, never a wait. Past the
        protocol timeout it raises TimeoutError; a protocol violation or a
        peer abort raises RuntimeError, like the other phases.

        Isolation from the point protocol: rounds run only in the DECODE_SWEEP
        idle steps between a point's result commit (or the grid commit) and
        the next point's injection, so no other protocol message is in flight;
        the only traffic is stage_round/stage_round_result plus the
        abort/error notices every phase honours.
        """
        if phase not in self.STAGE_PHASES:
            raise ValueError(f"invalid attention-DP warm-up stage phase: {phase!r}")
        if (phase == "done") != isinstance(ok, bool):
            raise ValueError(f"attention-DP warm-up stage status {phase!r} with outcome {ok!r}")
        status = {
            "type": "stage_round",
            "benchmark_id": 0,
            "dp_rank": self.dp_rank,
            "seq": seq,
            "batch": batch,
            "phase": phase,
            "ok": ok,
        }
        if self.dp_rank == 0:
            return self._coordinate_stage_round(status)
        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(status)
        reply = self._recv_follower(deadline, 0, "stage_round_result")
        all_done = reply.get("all_done")
        verdict = reply.get("ok")
        if (
            reply.get("seq") != seq
            or not isinstance(all_done, bool)
            or (all_done and not isinstance(verdict, bool))
            or (not all_done and verdict is not None)
        ):
            raise RuntimeError(f"invalid attention-DP warm-up stage round result: {reply}")
        return _BenchmarkStageRound(all_done, verdict)

    def _coordinate_stage_round(self, local: dict) -> _BenchmarkStageRound:
        deadline = time.monotonic() + self.timeout_seconds
        statuses = {self.dp_rank: local}
        identities: dict[int, bytes] = {}
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, 0)
                rank = message.get("dp_rank")
                phase = message.get("phase")
                ok = message.get("ok")
                if (
                    message.get("type") != "stage_round"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                    or rank in identities
                    or identity != str(rank).encode()
                    or phase not in self.STAGE_PHASES
                    or (phase == "done" and not isinstance(ok, bool))
                    or (phase != "done" and ok is not None)
                ):
                    raise RuntimeError(f"invalid attention-DP warm-up stage status: {message}")
                if message.get("seq") != local["seq"] or message.get("batch") != local["batch"]:
                    raise RuntimeError(
                        "attention-DP warm-up ranks are not in lockstep: rank 0 is at "
                        f"round {local['seq']} batch={local['batch']}, rank {rank} at "
                        f"round {message.get('seq')} batch={message.get('batch')}"
                    )
                identities[rank] = identity
                statuses[rank] = message
            all_done = all(status["phase"] == "done" for status in statuses.values())
            verdict = all(status["ok"] for status in statuses.values()) if all_done else None
            self._send_to_all(
                identities,
                {
                    "type": "stage_round_result",
                    "benchmark_id": 0,
                    "seq": local["seq"],
                    "all_done": all_done,
                    "ok": verdict,
                },
            )
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise
        return _BenchmarkStageRound(all_done, verdict)

    @staticmethod
    def _deadline_elapsed(deadline: float | None) -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def _follower_phase(
        self,
        deadline: float,
        benchmark_id: int,
        receive_type: str,
        send_type: str,
    ) -> None:
        self._recv_follower(deadline, benchmark_id, receive_type)
        self._socket.send_json(
            {
                "type": send_type,
                "dp_rank": self.dp_rank,
                "benchmark_id": benchmark_id,
            }
        )

    def _recv_follower(self, deadline: float, benchmark_id: int, expected_type: str) -> dict:
        remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
        if time.monotonic() >= deadline or not self._socket.poll(remaining_ms, zmq.POLLIN):
            raise TimeoutError(
                f"timed out waiting for attention-DP benchmark {expected_type} for benchmark_id={benchmark_id}"
            )
        return self._read_follower(benchmark_id, expected_type)

    def _read_follower(self, benchmark_id: int, expected_type: str) -> dict:
        """Read and validate one reply that ``poll`` has already announced."""
        reply = self._socket.recv_json()
        if not isinstance(reply, dict):
            raise RuntimeError("invalid attention-DP benchmark reply")
        if reply.get("type") == "error":
            raise RuntimeError(f"attention-DP benchmark synchronization failed: {reply.get('error', reply)}")
        if reply.get("type") != expected_type:
            raise RuntimeError(
                f"attention-DP benchmark protocol mismatch: expected={expected_type} actual={reply.get('type')}"
            )
        if reply.get("benchmark_id") != benchmark_id:
            raise RuntimeError(
                "attention-DP benchmark message id mismatch: "
                f"expected={benchmark_id} actual={reply.get('benchmark_id')}"
            )
        return reply

    def _coordinate(self, local_ready: dict) -> str:
        expected_id = local_ready["benchmark_id"]
        expected_digest = local_ready["point_digest"]
        expected_summary = local_ready["output_summary"]
        identities: dict[int, bytes] = {}
        validation_errors = []
        if local_ready.get("validation_error"):
            validation_errors.append(f"rank 0: {local_ready['validation_error']}")
        deadline = time.monotonic() + self.timeout_seconds

        try:
            while len(identities) < self.dp_size - 1:
                remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
                if time.monotonic() >= deadline or not self._socket.poll(remaining_ms, zmq.POLLIN):
                    raise TimeoutError(
                        "timed out waiting for attention-DP benchmark ranks "
                        f"for benchmark_id={expected_id}; "
                        f"ready_ranks={[0, *sorted(identities)]}"
                    )
                frames = self._socket.recv_multipart()
                if len(frames) != 2:
                    raise RuntimeError("invalid attention-DP benchmark READY multipart message")
                identity, payload = frames
                message = json.loads(payload)
                if not isinstance(message, dict):
                    raise RuntimeError("invalid attention-DP benchmark READY message")
                self._raise_if_peer_aborted(identity, message)
                rank = message.get("dp_rank")
                if message.get("type") != "ready" or not isinstance(rank, int) or not 1 <= rank < self.dp_size:
                    raise RuntimeError(f"invalid attention-DP benchmark READY message: {message}")
                if rank in identities:
                    raise RuntimeError(f"duplicate attention-DP benchmark READY from rank {rank}")
                if identity != str(rank).encode():
                    raise RuntimeError(f"attention-DP benchmark identity mismatch for rank {rank}")
                if message.get("benchmark_id") != expected_id:
                    validation_errors.append(
                        "attention-DP benchmark id mismatch: "
                        f"rank0={expected_id} rank{rank}="
                        f"{message.get('benchmark_id')}"
                    )
                if message.get("point_digest") != expected_digest:
                    validation_errors.append(
                        f"attention-DP benchmark point mismatch for benchmark_id={expected_id} on rank {rank}"
                    )
                if message.get("output_summary") != expected_summary:
                    validation_errors.append(
                        f"attention-DP benchmark SchedulerOutput mismatch for benchmark_id={expected_id} on rank {rank}"
                    )
                if message.get("validation_error"):
                    validation_errors.append(f"rank {rank}: {message['validation_error']}")
                identities[rank] = identity
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise

        if validation_errors:
            validation_message = "; ".join(validation_errors)
            self._notify_error(identities.values(), validation_message)
            raise RuntimeError(validation_message)

        assert self._run_id is not None
        try:
            self._send_to_all(
                identities,
                {"type": "prepare", "benchmark_id": expected_id},
            )
            self._coordinate_phase(
                identities,
                deadline,
                benchmark_id=expected_id,
                expected_type="prepared",
            )
            self._send_to_all(
                identities,
                {"type": "arm", "benchmark_id": expected_id},
            )
            self._coordinate_phase(
                identities,
                deadline,
                benchmark_id=expected_id,
                expected_type="armed",
            )
            self._send_to_all(
                identities,
                {
                    "type": "go",
                    "benchmark_id": expected_id,
                    "run_id": self._run_id,
                },
            )
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise
        return self._run_id

    def _coordinate_phase(
        self,
        identities: dict[int, bytes],
        deadline: float,
        *,
        benchmark_id: int,
        expected_type: str,
    ) -> None:
        pending = set(identities)
        identity_to_rank = {identity: dp_rank for dp_rank, identity in identities.items()}
        while pending:
            identity, message = self._recv_router(deadline, benchmark_id)
            rank = identity_to_rank.get(identity)
            if rank is None or message.get("dp_rank") != rank:
                raise RuntimeError("attention-DP benchmark phase came from an unknown rank")
            if rank not in pending or message.get("type") != expected_type:
                raise RuntimeError(
                    "attention-DP benchmark phase mismatch: "
                    f"rank={rank} expected={expected_type} "
                    f"actual={message.get('type')}"
                )
            pending.remove(rank)

    def _coordinate_results(
        self,
        local_result: dict,
        stop_deadline_monotonic: float | None,
    ) -> _BenchmarkGroupResult:
        benchmark_id = local_result["benchmark_id"]
        point_digest = local_result["point_digest"]
        deadline = time.monotonic() + self.timeout_seconds
        identities: dict[int, bytes] = {}
        stop_requested = local_result["stop_requested"]
        rank_results = [
            {"dp_rank": 0, "fpms": local_result["fpms"]},
        ]
        gpu_timing_reasons: dict[int, object] = {0: local_result.get("gpu_timing_invalid")}
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, benchmark_id)
                rank = message.get("dp_rank")
                if message.get("type") != "result" or not isinstance(rank, int) or not 1 <= rank < self.dp_size:
                    raise RuntimeError(f"invalid attention-DP benchmark result: {message}")
                if rank in identities or identity != str(rank).encode():
                    raise RuntimeError(f"duplicate or mismatched result from ADP rank {rank}")
                if message.get("point_digest") != point_digest:
                    raise RuntimeError(
                        f"attention-DP benchmark result point mismatch for benchmark_id={benchmark_id} on rank {rank}"
                    )
                fpms = message.get("fpms")
                if not isinstance(fpms, list):
                    raise RuntimeError(f"attention-DP benchmark rank {rank} sent invalid FPMs")
                rank_stop_requested = message.get("stop_requested")
                if not isinstance(rank_stop_requested, bool):
                    raise RuntimeError(f"attention-DP benchmark rank {rank} sent invalid stop decision")
                stop_requested = stop_requested or rank_stop_requested
                gpu_timing_reasons[rank] = self._read_gpu_timing_invalid(message, f"rank {rank} result")
                identities[rank] = identity
                rank_results.append({"dp_rank": rank, "fpms": fpms})

            rank_results.sort(key=lambda result: result["dp_rank"])
            gpu_timing_invalid = self._group_gpu_timing_invalid(gpu_timing_reasons)
            self._send_to_all(
                identities,
                {
                    "type": "group_prepare",
                    "benchmark_id": benchmark_id,
                },
            )
            stop_requested = stop_requested or self._deadline_elapsed(stop_deadline_monotonic)
            stop_requested = self._coordinate_group_prepared(
                identities,
                benchmark_id,
                stop_requested,
            )
            self._send_to_all(
                identities,
                {
                    "type": "group",
                    "benchmark_id": benchmark_id,
                    "rank_results": rank_results,
                    "stop_requested": stop_requested,
                    "gpu_timing_invalid": gpu_timing_invalid,
                },
            )
            self._coordinate_phase(
                identities,
                time.monotonic() + self.timeout_seconds,
                benchmark_id=benchmark_id,
                expected_type="group_ack",
            )
            self._send_to_all(
                identities,
                {"type": "group_commit", "benchmark_id": benchmark_id},
            )
            return _BenchmarkGroupResult(rank_results, stop_requested, gpu_timing_invalid)
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise

    def _coordinate_group_prepared(
        self,
        identities: dict[int, bytes],
        benchmark_id: int,
        stop_requested: bool,
    ) -> bool:
        deadline = time.monotonic() + self.timeout_seconds
        pending = set(identities)
        identity_to_rank = {identity: dp_rank for dp_rank, identity in identities.items()}
        while pending:
            identity, message = self._recv_router(deadline, benchmark_id)
            rank = identity_to_rank.get(identity)
            if (
                rank is None
                or message.get("dp_rank") != rank
                or rank not in pending
                or message.get("type") != "group_prepared"
            ):
                raise RuntimeError("attention-DP benchmark group prepare phase mismatch")
            rank_stop_requested = message.get("stop_requested")
            if not isinstance(rank_stop_requested, bool):
                raise RuntimeError(f"attention-DP benchmark rank {rank} prepared an invalid stop decision")
            stop_requested = stop_requested or rank_stop_requested
            pending.remove(rank)
        return stop_requested

    def _coordinate_boundary(
        self,
        local_boundary: dict,
        stop_deadline_monotonic: float | None,
    ) -> bool:
        benchmark_id = local_boundary["benchmark_id"]
        stop_requested = local_boundary["stop_requested"]
        identities: dict[int, bytes] = {}
        deadline = time.monotonic() + self.timeout_seconds
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, benchmark_id)
                rank = message.get("dp_rank")
                rank_stop_requested = message.get("stop_requested")
                if (
                    message.get("type") != "boundary"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                    or not isinstance(rank_stop_requested, bool)
                    or rank in identities
                    or identity != str(rank).encode()
                ):
                    raise RuntimeError(f"invalid attention-DP benchmark boundary: {message}")
                identities[rank] = identity
                stop_requested = stop_requested or rank_stop_requested
            self._send_to_all(
                identities,
                {"type": "boundary_prepare", "benchmark_id": benchmark_id},
            )
            stop_requested = stop_requested or self._deadline_elapsed(stop_deadline_monotonic)
            stop_requested = self._coordinate_boundary_prepared(
                identities,
                benchmark_id,
                stop_requested,
            )
            # Re-sample rank 0 immediately before the decision broadcast so
            # time spent gathering prepared followers cannot release a point.
            stop_requested = stop_requested or self._deadline_elapsed(stop_deadline_monotonic)
            self._send_to_all(
                identities,
                {
                    "type": "boundary_decision",
                    "benchmark_id": benchmark_id,
                    "stop_requested": stop_requested,
                },
            )
            self._coordinate_phase(
                identities,
                time.monotonic() + self.timeout_seconds,
                benchmark_id=benchmark_id,
                expected_type="boundary_ack",
            )
            self._send_to_all(
                identities,
                {"type": "boundary_commit", "benchmark_id": benchmark_id},
            )
            return stop_requested
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise

    def _coordinate_boundary_prepared(
        self,
        identities: dict[int, bytes],
        benchmark_id: int,
        stop_requested: bool,
    ) -> bool:
        deadline = time.monotonic() + self.timeout_seconds
        pending = set(identities)
        identity_to_rank = {identity: dp_rank for dp_rank, identity in identities.items()}
        while pending:
            identity, message = self._recv_router(deadline, benchmark_id)
            rank = identity_to_rank.get(identity)
            if (
                rank is None
                or message.get("dp_rank") != rank
                or rank not in pending
                or message.get("type") != "boundary_prepared"
            ):
                raise RuntimeError("attention-DP benchmark boundary prepare phase mismatch")
            rank_stop_requested = message.get("stop_requested")
            if not isinstance(rank_stop_requested, bool):
                raise RuntimeError(f"attention-DP benchmark rank {rank} prepared an invalid boundary decision")
            stop_requested = stop_requested or rank_stop_requested
            pending.remove(rank)
        return stop_requested

    def _coordinate_cleanup(self, local_ready: dict) -> str | None:
        benchmark_id = local_ready["benchmark_id"]
        identities: dict[int, bytes] = {}
        gpu_timing_reasons: dict[int, object] = {0: local_ready.get("gpu_timing_invalid")}
        deadline = time.monotonic() + self.timeout_seconds
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, benchmark_id)
                rank = message.get("dp_rank")
                if (
                    message.get("type") != "cleanup_ready"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                    or rank in identities
                    or identity != str(rank).encode()
                ):
                    raise RuntimeError(f"invalid attention-DP benchmark cleanup ready: {message}")
                gpu_timing_reasons[rank] = self._read_gpu_timing_invalid(message, f"rank {rank} cleanup")
                identities[rank] = identity
            gpu_timing_invalid = self._group_gpu_timing_invalid(gpu_timing_reasons)
            self._send_to_all(
                identities,
                {
                    "type": "cleanup_release",
                    "benchmark_id": benchmark_id,
                    "gpu_timing_invalid": gpu_timing_invalid,
                },
            )
            self._coordinate_phase(
                identities,
                time.monotonic() + self.timeout_seconds,
                benchmark_id=benchmark_id,
                expected_type="cleanup_ack",
            )
            self._send_to_all(
                identities,
                {"type": "cleanup_complete", "benchmark_id": benchmark_id},
            )
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise
        return gpu_timing_invalid

    def _recv_router(self, deadline: float, benchmark_id: int) -> tuple[bytes, dict]:
        remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
        if time.monotonic() >= deadline or not self._socket.poll(remaining_ms, zmq.POLLIN):
            raise TimeoutError(f"timed out waiting for attention-DP ranks for benchmark_id={benchmark_id}")
        return self._read_router(benchmark_id)

    def _read_router(self, benchmark_id: int) -> tuple[bytes, dict]:
        """Read and validate one message that ``poll`` has already announced."""
        frames = self._socket.recv_multipart()
        if len(frames) != 2:
            raise RuntimeError("invalid attention-DP benchmark multipart message")
        identity, payload = frames
        message = json.loads(payload)
        if not isinstance(message, dict):
            raise RuntimeError("invalid attention-DP benchmark message")
        self._raise_if_peer_aborted(identity, message)
        if message.get("benchmark_id") != benchmark_id:
            raise RuntimeError(
                f"attention-DP benchmark id mismatch: expected={benchmark_id} actual={message.get('benchmark_id')}"
            )
        return identity, message

    def _all_follower_identities(self) -> tuple[bytes, ...]:
        return tuple(str(rank).encode() for rank in range(1, self.dp_size))

    def _raise_if_peer_aborted(self, identity: bytes, message: dict) -> None:
        if message.get("type") != "abort":
            return
        rank = message.get("dp_rank")
        error = message.get("error")
        if (
            not isinstance(rank, int)
            or not 1 <= rank < self.dp_size
            or identity != str(rank).encode()
            or not isinstance(error, str)
        ):
            raise RuntimeError(f"invalid attention-DP abort message: {message}")
        raise RuntimeError(f"attention-DP benchmark rank {rank} aborted: {error}")

    def _send_to_all(self, identities: dict[int, bytes], message: dict) -> None:
        payload = json.dumps(message).encode()
        for rank in sorted(identities):
            self._socket.send_multipart((identities[rank], payload))

    def _notify_error(self, identities, error: str) -> None:
        payload = json.dumps({"type": "error", "error": error}).encode()
        for identity in identities:
            try:
                self._socket.send_multipart((identity, payload))
                self._flush_on_close = True
            except zmq.ZMQError:
                logger.debug(
                    "Could not notify disconnected ADP benchmark rank",
                    exc_info=True,
                )
