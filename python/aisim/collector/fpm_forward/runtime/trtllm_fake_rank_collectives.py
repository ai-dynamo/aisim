# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The TRT-LLM collective ops a fake-rank session replaces, the ones it refuses, and the audit of both.

A fake-rank session runs rank 0 of a k-rank layout alone. Every collective is replaced by a local stand-in that
returns a tensor of the shape the real collective returns, as if every other rank were a copy of rank 0:

- all-reduce (no fusion): the input itself. The sum over k identical ranks would be k x input; the value does not
  matter for timing and the shape is the same.
- all-gather: k copies of rank 0's rows (with per-rank ``sizes``, rank 0's rows cut or repeated to each size).
- reduce-scatter: rank 0's slice of the input (``sizes[0]`` rows, or ``rows / k``), unreduced.

A stand-in moves no data between GPUs and does no reduction, so its time is (close to) zero: **the measured step
excludes every collective**. The stand-ins are plain tensor views and concatenations, so they can be captured in
a CUDA graph.

Every op is one ``CollectiveStub`` entry: its name in the ``trtllm`` torch library, its argument names in the
order of the op's schema, and the semantics it maps to. A new collective (a MoE all-to-all, say) is one entry
here plus, if it needs new semantics, one function. An op that moves data and has no entry is refused when
called (``FakeRankRefusal``), never run: a real collective in a single process would hang or fail, and a silent
no-op of the wrong shape would mismeasure.

Schemas and names were read from TensorRT-LLM (Apache-2.0) at 7a44720abe0f72f78f45a9db4cf95d1d443aec77:
``cpp/tensorrt_llm/thop/{allreduceOp,allgatherOp,reducescatterOp,alltoallOp,dwdpFabricGatherOp}.cpp``,
``cpp/tensorrt_llm/thop/moe/communication/{moeAlltoAllOp,moeCommOp}.cpp`` and
``tensorrt_llm/_torch/custom_ops/torch_custom_ops.py`` (``tunable_allreduce``). No TensorRT-LLM code is copied.

Standard library only. The tensor functions take the concatenation function as an argument (``torch.cat`` in
the session), so their shape semantics are tested on CPU without torch.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# tensorrt_llm/functional.py AllReduceFusionOp.NONE: a plain all-reduce with no fused epilogue.
FUSION_NONE = 0

# Op names that look like a collective. An op matching this pattern with no entry below is refused when called.
COLLECTIVE_NAME = re.compile(
    r"all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|a2a|moe_comm|mnnvl|nccl|helix|ulysses|fabric|userbuffers"
)


class FakeRankRefusal(NotImplementedError):
    """The session reached something a fake rank cannot stand in for. Nothing was measured past this point."""


class StubAudit:
    """Thread-safe call counts of every stand-in and refusal, recorded in the session's provenance.

    A call is counted when it goes through the dispatcher. CUDA-graph replays do not call Python, so a captured
    stand-in is counted once per capture, not once per replay.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}

    def record(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counts[name] = self._counts.get(name, 0) + n

    def count(self, name: str) -> int:
        with self._lock:
            return self._counts.get(name, 0)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(sorted(self._counts.items()))


Cat = Callable[[Sequence[Any]], Any]


def rows_like(tensor: Any, rows: int, cat: Cat) -> Any:
    """``rows`` rows built from ``tensor``: its first rows, or the tensor repeated and cut."""
    have = int(tensor.shape[0])
    if rows < 0:
        raise FakeRankRefusal(f"negative row count {rows}")
    if rows <= have:
        return tensor[:rows]
    if have == 0:
        raise FakeRankRefusal(f"cannot build {rows} rows from an empty rank-0 tensor")
    return cat([tensor] * -(-rows // have))[:rows]


def allreduce_plain(tensor: Any, op: int) -> list[Any]:
    """All-reduce with no fused epilogue: rank 0's input, as a one-element list (the op returns ``Tensor[]``)."""
    if int(op) != FUSION_NONE:
        raise FakeRankRefusal(
            f"all-reduce with fusion op {int(op)} has no fake-rank stand-in: the fused epilogue (residual add, "
            "RMSNorm, quantization) is rank-local compute the step must keep. Add an entry to "
            "trtllm_fake_rank_collectives.STUBS that computes it, or run a configuration that does not fuse."
        )
    return [tensor]


def allgather_replicas(tensor: Any, sizes: Sequence[int] | None, group_size: int, cat: Cat) -> Any:
    """All-gather along dim 0 of k ranks that all hold rank 0's tensor."""
    if sizes is None:
        return cat([tensor] * group_size)
    if len(sizes) != group_size:
        raise FakeRankRefusal(f"all-gather sizes {list(sizes)} do not match the group of {group_size}")
    return cat([rows_like(tensor, int(size), cat) for size in sizes])


def reducescatter_rank0(tensor: Any, sizes: Sequence[int] | None, group_size: int) -> Any:
    """Reduce-scatter along dim 0: rank 0's slice of the input, not reduced."""
    rows = int(tensor.shape[0])
    if sizes is None:
        if rows % group_size:
            raise FakeRankRefusal(f"reduce-scatter of {rows} rows over {group_size} ranks without sizes")
        return tensor[: rows // group_size]
    if len(sizes) != group_size or sum(int(size) for size in sizes) != rows:
        raise FakeRankRefusal(f"reduce-scatter sizes {list(sizes)} do not split {rows} rows over {group_size} ranks")
    return tensor[: int(sizes[0])]


_SEMANTICS: dict[str, Callable[[Mapping[str, Any], Cat], Any]] = {
    "allreduce_plain": lambda a, cat: allreduce_plain(a["input"], a["op"]),
    "allgather_replicas": lambda a, cat: allgather_replicas(a["input"], a["sizes"], len(a["group"]), cat),
    "allgather_list_replicas": lambda a, cat: [
        allgather_replicas(x, a["sizes"], len(a["group"]), cat) for x in a["input_list"]
    ],
    "reducescatter_rank0": lambda a, cat: reducescatter_rank0(a["input"], a["sizes"], len(a["group"])),
    "reducescatter_list_rank0": lambda a, cat: [
        reducescatter_rank0(x, a["sizes"], len(a["group"])) for x in a["input_list"]
    ],
}


@dataclass(frozen=True)
class CollectiveStub:
    """One replaced op: ``trtllm::<name>``, its schema argument names in order, and its semantics."""

    name: str
    params: tuple[str, ...]
    semantics: str
    # True when a verified session (VERIFIED_TRTLLM in trtllm_fake_rank_shim.py) called it; False when only its
    # shape semantics are unit-tested.
    gpu_verified: bool = False

    def __post_init__(self) -> None:
        if self.semantics not in _SEMANTICS:
            raise ValueError(f"{self.name}: unknown semantics {self.semantics!r}")


_AR = ("input", "residual", "norm_weight", "scale", "bias", "workspace", "group")
_AR_TAIL = ("strategy", "op", "eps", "trigger_completion_at_end")

STUBS: tuple[CollectiveStub, ...] = (
    CollectiveStub("allreduce", (*_AR, *_AR_TAIL), "allreduce_plain", gpu_verified=True),
    CollectiveStub("allreduce_pg", (*_AR, "rank", "pg", *_AR_TAIL), "allreduce_plain"),
    CollectiveStub("allreduce_pg_by_name", (*_AR, "rank", "group_name", *_AR_TAIL), "allreduce_plain"),
    # AllReduce.forward calls this under AUTO strategy (tensorrt_llm/_torch/distributed/ops.py); its C++ kernel
    # calls the real all-reduce directly, not through the dispatcher, so the allreduce entry does not cover it.
    CollectiveStub("autotuned_allreduce", (*_AR, *_AR_TAIL), "allreduce_plain"),
    CollectiveStub("allgather", ("input", "sizes", "group"), "allgather_replicas", gpu_verified=True),
    CollectiveStub("allgather_pg", ("input", "sizes", "group", "process_group"), "allgather_replicas"),
    CollectiveStub("allgather_pg_by_name", ("input", "sizes", "group", "group_name"), "allgather_replicas"),
    CollectiveStub("allgather_list", ("input_list", "sizes", "group"), "allgather_list_replicas"),
    CollectiveStub("allgather_list_pg", ("input_list", "sizes", "group", "process_group"), "allgather_list_replicas"),
    CollectiveStub(
        "allgather_list_pg_by_name", ("input_list", "sizes", "group", "group_name"), "allgather_list_replicas"
    ),
    CollectiveStub("reducescatter", ("input", "sizes", "group"), "reducescatter_rank0", gpu_verified=True),
    CollectiveStub("reducescatter_pg", ("input", "sizes", "group", "process_group"), "reducescatter_rank0"),
    CollectiveStub(
        "reducescatter_pg_by_name", ("input", "sizes", "group", "rank", "group_name"), "reducescatter_rank0"
    ),
    CollectiveStub("reducescatter_list", ("input_list", "sizes", "group"), "reducescatter_list_rank0"),
    CollectiveStub(
        "reducescatter_list_pg", ("input_list", "sizes", "group", "process_group"), "reducescatter_list_rank0"
    ),
    CollectiveStub(
        "reducescatter_list_pg_by_name",
        ("input_list", "sizes", "group", "rank", "group_name"),
        "reducescatter_list_rank0",
    ),
)

_A2A = "MoE all-to-all has no stand-in; a fake-rank session forces TRT-LLM's all-gather/reduce-scatter MoE exchange"
_FUSED = "fused all-reduce epilogue (RMSNorm, MoE finalize) has no stand-in"
# Data-moving collectives with no stand-in: refused when called.
REFUSED: dict[str, str] = {
    "mnnvl_fusion_allreduce": "MNNVL all-reduce has no stand-in (the shim turns MNNVL all-reduce off)",
    "moe_allreduce": _FUSED,
    "moe_finalize_allreduce": _FUSED,
    "minimax_allreduce_rms": _FUSED,
    "minimax_allreduce_rms_qk": _FUSED,
    "allreduce_pg_warmup_by_name": "torch.distributed all-reduce warm-up has no stand-in",
    "allgather_into_tensor": "in-place all-gather has no stand-in",
    "userbuffers_allreduce_finalize": "user-buffer all-reduce has no stand-in",
    "initialize_static_lowprecision_buffers": "LOWPRECISION all-reduce has no stand-in",
    "preallocate_nccl_window_buffer": "NCCL symmetric-memory windows need a real NCCL communicator",
    "preallocate_nccl_window_buffer.bytes": "NCCL symmetric-memory windows need a real NCCL communicator",
    "alltoallv_tokens": "all-to-all has no stand-in",
    "alltoall_helix": "Helix context-parallel all-to-all has no stand-in",
    "alltoall_helix_native": "Helix context-parallel all-to-all has no stand-in",
    "initialize_helix_workspace": "Helix context-parallel all-to-all has no stand-in",
    "ulysses_a2a_async_barrier": "Ulysses context-parallel all-to-all has no stand-in",
    "moe_a2a_dispatch": _A2A,
    "moe_a2a_combine": _A2A,
    "moe_a2a_initialize": _A2A,
    "moe_a2a_sanitize_expert_ids": _A2A,
    "moe_comm": _A2A,
    "moe_initialize_workspace": _A2A,
    "mnnvl_moe_alltoallv_prepare_without_allgather": _A2A,
    "dwdp_fabric_gather": "fabric gather across GPUs has no stand-in",
}

# Ops whose names look like collectives but move no data between GPUs (host bookkeeping, sizes, rank-local
# compute), or that reach the GPU only through a stubbed op. They run unchanged.
PASSTHROUGH: dict[str, str] = {
    "tunable_allreduce": "Python op that runs trtllm::allreduce (stubbed) through AllReduceRunner",
    **dict.fromkeys(
        (
            "configure_allreduce_tuning_buckets",
            "get_allreduce_tuning_buckets",
            "map_to_allreduce_tuning_bucket",
            "clear_allreduce_tactic_cache",
            "register_allreduce_tactic",
        ),
        "all-reduce tactic bookkeeping",
    ),
    **dict.fromkeys(
        (
            "is_nccl_window_buffer",
            "begin_nccl_window_tensor_scope",
            "begin_nccl_window_tensor_scope.tracked",
            "end_nccl_window_tensor_scope",
            "end_nccl_window_tensor_scope.tracked",
            "set_nccl_window_graph_owner",
            "release_nccl_window_graph_owner",
            "set_nccl_window_allocation_suppressed",
            "get_nccl_window_buffer_release_epoch",
            "get_nccl_window_usage",
            "promote_nccl_window_buffer_releases",
        ),
        "NCCL window allocator bookkeeping (host side)",
    ),
    **dict.fromkeys(
        (
            "get_moe_commworkspace_size_per_rank",
            "get_moe_prepare_workspace_size_per_rank",
            "moe_a2a_get_timeout",
            "moe_a2a_set_timeout",
            "moe_a2a_sentinel_available",
            "moe_a2a_sentinel_row_geometry",
        ),
        "workspace size or timeout query",
    ),
    "helix_post_process": "rank-local compute",
    "ulysses_packed_qkv_post_unscatter": "rank-local compute",
}


def _check_registry() -> None:
    names = [stub.name for stub in STUBS]
    if len(names) != len(set(names)):
        raise ValueError("duplicate STUBS entry")
    overlap = (set(names) & set(REFUSED)) | (set(names) & set(PASSTHROUGH)) | (set(REFUSED) & set(PASSTHROUGH))
    if overlap:
        raise ValueError(f"op classified twice: {sorted(overlap)}")


_check_registry()


def op_name(qualified: str) -> str | None:
    """``trtllm::name[.overload]`` -> ``name[.overload]``; None for another namespace."""
    namespace, sep, name = qualified.partition("::")
    return name if sep and namespace == "trtllm" else None


def classify(names: Iterable[str]) -> dict[str, str]:
    """Class of every ``trtllm`` op name (with or without the namespace) that is a collective or looks like one:
    ``stub``, ``refuse``, ``passthrough`` or ``unclassified`` (refused when called)."""
    stubs = {stub.name for stub in STUBS}
    out: dict[str, str] = {}
    for qualified in names:
        name = op_name(qualified) if "::" in qualified else qualified
        if name is None:
            continue
        if name in stubs:
            out[name] = "stub"
        elif name in REFUSED:
            out[name] = "refuse"
        elif name in PASSTHROUGH:
            out[name] = "passthrough"
        elif COLLECTIVE_NAME.search(name.partition(".")[0]):
            out[name] = "unclassified"
    return dict(sorted(out.items()))


def bind(stub: CollectiveStub, audit: StubAudit, cat: Cat) -> Callable[..., Any]:
    """The kernel registered for ``trtllm::<stub.name>``: name the schema's arguments, count, run the semantics."""
    semantics = _SEMANTICS[stub.semantics]
    params = stub.params

    def kernel(*args: Any, **kwargs: Any) -> Any:
        if len(args) > len(params):
            raise FakeRankRefusal(f"trtllm::{stub.name} got {len(args)} arguments; its stub knows {len(params)}")
        bound = dict(zip(params, args, strict=False))
        bound.update(kwargs)
        audit.record(stub.name)
        return semantics(bound, cat)

    kernel.__name__ = f"fake_rank_{stub.name.replace('.', '_')}"
    return kernel


def refuser(name: str, reason: str, audit: StubAudit) -> Callable[..., Any]:
    """The kernel registered for a refused or unclassified op: count the call, then refuse it."""

    def kernel(*args: Any, **kwargs: Any) -> Any:
        audit.record(f"refused:{name}")
        raise FakeRankRefusal(
            f"trtllm::{name} was called in a fake-rank session: {reason}. Nothing after this point was measured. "
            "Add a stand-in to trtllm_fake_rank_collectives.STUBS, or classify the op in PASSTHROUGH if it moves "
            "no data between GPUs."
        )

    kernel.__name__ = f"fake_rank_refuse_{name.replace('.', '_')}"
    return kernel


def install(library: Any, audit: StubAudit, available: Iterable[str], cat: Cat) -> dict[str, list[str]]:
    """Register the stand-ins and refusals as CUDA kernels on ``library`` (a ``torch.library.Library("trtllm",
    "IMPL")``) for every op in ``available`` (the ``trtllm`` op names the runtime defines). Returns what was done."""
    classes = classify(available)
    report: dict[str, list[str]] = {"stubbed": [], "refused": [], "unclassified": [], "passthrough": [], "absent": []}
    for stub in STUBS:
        if classes.get(stub.name) != "stub":
            report["absent"].append(stub.name)
            continue
        library.impl(stub.name, bind(stub, audit, cat), "CUDA")
        report["stubbed"].append(stub.name)
    for name, cls in classes.items():
        if cls == "refuse":
            library.impl(name, refuser(name, REFUSED[name], audit), "CUDA")
            report["refused"].append(name)
        elif cls == "unclassified":
            library.impl(name, refuser(name, "it looks like a collective and has no registry entry", audit), "CUDA")
            report["unclassified"].append(name)
        elif cls == "passthrough":
            report["passthrough"].append(name)
    return report
