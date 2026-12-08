# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Make one TRT-LLM process run as rank 0 of a k-rank layout on one GPU, with every other rank a copy of it.

``install(layout, audit)`` patches private TRT-LLM internals in the calling process, before the engine is built:

1. ``tensorrt_llm/llmapi/llm_args.py`` ``_ParallelConfig.to_mapping`` returns the layout's ``Mapping`` (world k,
   rank 0) while the LLM itself is built with one GPU, so TRT-LLM shards the weights and sizes every buffer as
   rank 0 of the layout does.
2. ``tensorrt_llm/_torch/distributed/communicator.py`` ``Distributed.get`` returns a ``FakeDist``: the executor's
   object exchanges see k identical ranks (gathers return k copies of rank 0's object, broadcasts return it,
   barriers return at once). ``tp_gather`` gives the other ranks empty containers, so rank 0 does not merge
   copies of its own per-request responses.
3. The collective ops of the ``trtllm`` torch library get the stand-ins of ``trtllm_fake_rank_collectives`` as
   CUDA kernels; collectives without a stand-in are refused when called. The all-reduce IPC workspace is not
   allocated (``ops.get_allreduce_workspace`` returns a one-element placeholder), MNNVL all-reduce is turned off
   (``MNNVLAllReduce.is_mnnvl``), and an ``AllReduce`` module that set up symmetric-memory or the TP2 fused-norm
   kernel is refused when it runs.
4. For attention DP, ``py_executor.py`` ``PyExecutor._pop_from_waiting_queue`` admits requests up to rank 0's own
   capacity and places all of them on rank 0. The gathered rank states are copies of rank 0's, so the stock
   router would place requests on ranks that do not exist in this process; with replicated collectives the step
   is an attention-DP step with k equally loaded ranks.
5. For attention DP with MoE expert parallelism, ``TRTLLM_FORCE_COMM_METHOD=ALLGATHER`` selects the MoE token
   exchange that has stand-ins (``moe/fused_moe/communication/communication_factory.py`` ``create_strategy``).

These are private internals, so a TRT-LLM release not in ``VERIFIED_TRTLLM`` is refused unless the caller allows
it explicitly; that run's provenance then says it is unverified. Symbols were read from TensorRT-LLM (Apache-2.0)
at 7a44720abe0f72f78f45a9db4cf95d1d443aec77; no TensorRT-LLM code is copied.

What a fake rank does not reproduce: collective time (stubbed, near zero), the wait for the slowest rank, and
load that differs between ranks (attention-DP request imbalance, skewed expert routing). Every rank is rank 0.

Imports TRT-LLM and torch only inside ``install``; the rest is standard library and testable without them.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from typing import Any

import trtllm_fake_rank_collectives as collectives
from trtllm_fake_rank_collectives import FakeRankRefusal, StubAudit
from trtllm_fake_rank_layout import FakeRankLayout

# TRT-LLM builds whose internals the patches below were checked against on GPU. The pilot of this shim (the same
# patches with a fixed layout table) ran every layout below on this build; the GPU smoke in
# docs/perf-model/fpm-self-service/implementation.md re-checks this module.
VERIFIED_TRTLLM: dict[str, dict[str, str]] = {
    "1.4.0rc6.dev202612040007": {
        "git_commit": "7a44720abe0f72f78f45a9db4cf95d1d443aec77",
        "image": (
            "nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc6.dev202612040007"
            "@sha256:fd6ded81b7a06f035b576fc8df58c450b4337190325c38ccf761cacb89fe8131"
        ),
        "checked_with": "nvidia/Qwen3.8-Flash-Next-NVFP4 on GB300: tp1, tp2, tep2, dep2, tp4, tep4, dep4",
    },
}

FORCE_COMM_ENV = "TRTLLM_FORCE_COMM_METHOD"
_LIBRARIES: list[Any] = []


def check_version(version: str, *, allow_unverified: bool) -> bool:
    """True for a verified build; False (allowed) or ``FakeRankRefusal`` for any other."""
    if version in VERIFIED_TRTLLM:
        return True
    if allow_unverified:
        return False
    raise FakeRankRefusal(
        f"TRT-LLM {version} is not a verified fake-rank runtime (verified: {sorted(VERIFIED_TRTLLM)}). The shim "
        "patches private internals; re-check them against this release, run the GPU smoke with "
        "--allow-unverified-trtllm, and add the build to VERIFIED_TRTLLM."
    )


def reduce_replicas(obj: Any, op: Any, ranks: int) -> Any:
    """The result of an executor-level all-reduce over ``ranks`` copies of ``obj``."""
    name = str(getattr(op, "name", op)).upper()
    if name in {"MIN", "MAX"}:
        return obj
    if name == "SUM" and isinstance(obj, int | float) and not isinstance(obj, bool):
        return obj * ranks
    raise FakeRankRefusal(f"executor all-reduce {name} of {type(obj).__name__} has no fake-rank stand-in")


def make_fake_dist_class(base: type, world: int, audit: StubAudit) -> type:
    """A ``Distributed`` subclass whose k ranks are copies of rank 0. ``base`` is TRT-LLM's ``Distributed``."""

    def _copies(name: str, obj: Any, n: int) -> list[Any]:
        audit.record(f"dist.{name}")
        return [obj for _ in range(n)]

    def _same(name: str, obj: Any) -> Any:
        audit.record(f"dist.{name}")
        return obj

    class FakeDist(base):  # type: ignore[misc,valid-type]
        def __init__(self, mapping: Any) -> None:
            self.mapping = mapping
            audit.record("dist.get")

        @property
        def rank(self) -> int:
            return 0

        @property
        def world_size(self) -> int:
            return world

        @property
        def local_world_size(self) -> int:
            return world

        def broadcast(self, obj, root=0, **kwargs):
            return _same("broadcast", obj)

        def tp_broadcast(self, obj, root=0, **kwargs):
            return _same("tp_broadcast", obj)

        def cp_broadcast(self, obj, root=0, **kwargs):
            return _same("cp_broadcast", obj)

        def tp_cp_broadcast(self, obj, root=0, **kwargs):
            return _same("tp_cp_broadcast", obj)

        def pp_broadcast(self, obj, root=0, **kwargs):
            return _same("pp_broadcast", obj)

        def allgather(self, obj, *args, **kwargs):
            return _copies("allgather", obj, world)

        def tp_allgather(self, obj, *args, **kwargs):
            return _copies("tp_allgather", obj, self.mapping.tp_size)

        def cp_allgather(self, obj, *args, **kwargs):
            return _copies("cp_allgather", obj, 1)

        def tp_cp_allgather(self, obj, *args, **kwargs):
            return _copies("tp_cp_allgather", obj, self.mapping.tp_size)

        def pp_allgather(self, obj, *args, **kwargs):
            return _copies("pp_allgather", obj, 1)

        def pp_gather(self, obj, *args, **kwargs):
            return _copies("pp_gather", obj, 1)

        def tp_gather(self, obj, root=0, **kwargs):
            # Per-rank payloads that rank 0 merges (attention-DP responses): the copies must not duplicate them.
            audit.record("dist.tp_gather")
            empty = type(obj)() if isinstance(obj, list | dict | tuple) else None
            return [obj] + [empty] * (self.mapping.tp_size - 1)

        def allreduce(self, obj, op=None):
            audit.record("dist.allreduce")
            return reduce_replicas(obj, "SUM" if op is None else op, world)

        def tp_allreduce(self, obj, op=None):
            audit.record("dist.tp_allreduce")
            return reduce_replicas(obj, "SUM" if op is None else op, self.mapping.tp_size)

        def barrier(self):
            audit.record("dist.barrier")

        def tp_barrier(self):
            audit.record("dist.tp_barrier")

        def __getattr__(self, name: str) -> Any:
            if name.startswith("__"):
                raise AttributeError(name)
            raise FakeRankRefusal(f"Distributed.{name} has no fake-rank stand-in")

    return FakeDist


def make_rank0_admission(get_from_waiting_queue: Callable[..., list[Any]], audit: StubAudit) -> Callable[..., Any]:
    """``PyExecutor._pop_from_waiting_queue`` for attention DP: admit up to rank 0's own capacity, all on rank 0."""

    def pop_from_waiting_queue(self, waiting_queue, total_num_active_requests, all_rank_states=None):
        audit.record("adp.admit_rank0")
        capacity = self.max_num_active_requests - len(self.active_requests)
        items = get_from_waiting_queue(
            waiting_queue,
            capacity,
            enable_attention_dp=False,
            max_num_active_requests=self.max_num_active_requests,
        )
        return items, {item.id: 0 for item in items}

    return pop_from_waiting_queue


def _attr(owner: Any, name: str) -> Any:
    try:
        return getattr(owner, name)
    except AttributeError as error:
        raise FakeRankRefusal(
            f"{getattr(owner, '__name__', owner)}.{name} is missing: this TRT-LLM's internals differ from the "
            "verified build"
        ) from error


def install(layout: FakeRankLayout, audit: StubAudit, *, allow_unverified: bool = False) -> dict[str, Any]:
    """Patch the TRT-LLM of this process for ``layout``. Call before the LLM is built. Returns what was done."""
    import tensorrt_llm

    version = str(tensorrt_llm.__version__)
    report: dict[str, Any] = {
        "trtllm_version": version,
        "trtllm_verified": check_version(version, allow_unverified=allow_unverified),
        "layout": layout.to_json(),
        "patches": [],
    }
    if layout.world_size == 1:
        # One rank: TRT-LLM calls no collective (AllReduce.forward returns its input at tp_size 1).
        return report

    import torch
    from tensorrt_llm._torch.distributed import communicator, ops
    from tensorrt_llm.llmapi import llm_args
    from tensorrt_llm.mapping import Mapping

    try:
        from tensorrt_llm._utils import mpi_disabled
    except ImportError:
        mpi_disabled = None
    if mpi_disabled is not None and mpi_disabled():
        raise FakeRankRefusal("fake-rank sessions need TRT-LLM's MPI-style ops; unset TLLM_DISABLE_MPI")

    def to_mapping(self):
        audit.record("mapping.to_mapping")
        return Mapping(**layout.trtllm_mapping_kwargs())

    _attr(llm_args._ParallelConfig, "to_mapping")
    llm_args._ParallelConfig.to_mapping = to_mapping
    report["patches"].append("llm_args._ParallelConfig.to_mapping")

    fake_dist = make_fake_dist_class(_attr(communicator, "Distributed"), layout.world_size, audit)
    communicator.Distributed.get = staticmethod(lambda mapping: fake_dist(mapping))
    report["patches"].append("communicator.Distributed.get")

    original_workspace = _attr(ops, "get_allreduce_workspace")

    def get_allreduce_workspace(mapping):
        audit.record("ops.get_allreduce_workspace")
        return torch.zeros(1, dtype=torch.long, device="cuda")

    # Modules that imported the function by name before this point hold the original.
    rebound = []
    for module_name, module in list(sys.modules.items()):
        if module_name.startswith("tensorrt_llm") and getattr(module, "get_allreduce_workspace", None) is (
            original_workspace
        ):
            module.get_allreduce_workspace = get_allreduce_workspace
            rebound.append(module_name)
    report["patches"].append(f"get_allreduce_workspace in {sorted(rebound)}")

    def no_lowprecision_workspace(mapping):
        raise FakeRankRefusal("the LOWPRECISION all-reduce strategy has no fake-rank stand-in")

    _attr(ops, "allocate_low_presicion_allreduce_workspace")
    ops.allocate_low_presicion_allreduce_workspace = no_lowprecision_workspace
    _attr(ops.MNNVLAllReduce, "is_mnnvl")
    ops.MNNVLAllReduce.is_mnnvl = staticmethod(lambda *args, **kwargs: False)
    report["patches"].append("ops.MNNVLAllReduce.is_mnnvl -> False")

    original_forward = _attr(ops.AllReduce, "forward")

    def forward(self, *args, **kwargs):
        for name in ("symm_mem_allreduce", "tp2_allreduce", "mnnvl_allreduce"):
            if getattr(self, name, None) is not None:
                raise FakeRankRefusal(f"AllReduce.{name} is set up; that path has no fake-rank stand-in")
        return original_forward(self, *args, **kwargs)

    ops.AllReduce.forward = forward
    report["patches"].append("ops.AllReduce.forward guard")

    library = torch.library.Library("trtllm", "IMPL")
    available = [name for name in torch._C._dispatch_get_all_op_names() if name.startswith("trtllm::")]
    report["collectives"] = collectives.install(library, audit, available, torch.cat)
    # The registrations live as long as the library object.
    _LIBRARIES.append(library)

    if layout.attention_dp:
        from tensorrt_llm._torch.pyexecutor import py_executor
        from tensorrt_llm._torch.pyexecutor.request_utils import get_from_waiting_queue

        _attr(py_executor.PyExecutor, "_pop_from_waiting_queue")
        py_executor.PyExecutor._pop_from_waiting_queue = make_rank0_admission(get_from_waiting_queue, audit)
        report["patches"].append("py_executor.PyExecutor._pop_from_waiting_queue")
        if layout.moe_ep > 1:
            forced = os.environ.get(FORCE_COMM_ENV)
            if forced is None:
                os.environ[FORCE_COMM_ENV] = "ALLGATHER"
            elif forced.upper() != "ALLGATHER":
                raise FakeRankRefusal(f"{FORCE_COMM_ENV}={forced}: only the ALLGATHER MoE exchange has stand-ins")
            report["patches"].append(f"{FORCE_COMM_ENV}=ALLGATHER")
    return report
