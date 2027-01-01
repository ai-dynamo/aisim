# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the readers of a collected campaign take from a cell of AISim's vLLM self-benchmark.

The functions have the signatures of ``Backend.execution_evidence_basis``, ``execution_evidence``,
``measurement_evidence`` and ``compare_measurements`` (selfbench_api.py).

The model workers of a vLLM cell write what they observed of themselves, so the execution evidence is that of
Dynamo's vLLM worker (execution_evidence.py), read against the engine that the result files record. A cell without
the files of its workers is incomplete.

The measurement evidence is the one of every backend of the registry (selfbench_evidence.py) with what the launcher
records beyond the contract: the KV pool, the graphs and the recurrent state of each rank, its scheduling mode, and
for each point the graph it was expected to run on, the prompts, the graph numbers of each pass and the forward
passes and warm-up steps that ran before it. The rules and their texts are those that a rank artifact of Dynamo's
worker is held to (measurement_evidence.py).

The caller validates the cell first. No time decides anything here.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import selfbench_evidence
from .runtime import selfbench_contract, vllmbench_rules
from .runtime.vllmbench_record import VLLM_KEY

if TYPE_CHECKING:
    from .native_artifact import NativeCollection
    from .planner import FPMCell, FPMCollectionPlan

# The word under ``source`` of the execution evidence that is read from the files of the model workers.
SOURCE_WORKER_OBSERVATIONS = "worker_observations"

# The one version of the measurement evidence. Version 1 is that of campaigns from before the producer existed.
EVIDENCE_VERSION = 2

# What the shared evidence lists as unobserved, and the execution evidence of a vLLM cell holds.
_OBSERVED_BY_THE_WORKERS = frozenset(("cpu_affinity", "worker_observations"))
# What no file of a vLLM cell records, whatever the evidence says (measurement_evidence.py).
_UNOBSERVED = frozenset(
    (
        "sampled_continuation_token_ids",
        "kv_cache_tensors",
        "recurrent_state_tensors",
        "execution_history_equivalence",
        "complete_cuda_graph_descriptor",
        "capture_versus_replay",
        "warmup_graph_kernel_and_cache_equivalence",
        "decode_real_kv_chain_warmup_history",
    )
)
_UNOBSERVED_GPU_TIME = "gpu_execution_time"

_WARMUP_KINDS = frozenset(("global", "eager_shape", "real_prefix_seed", "real_prefix_shape"))
_WARMUP_STATUSES = frozenset(("running", "completed", "failed"))
_WARMUP_VALIDATIONS = frozenset(("not_performed", "passed", "failed"))

_MEASUREMENT_SCOPE = (
    "recorded protocol, KV pool, scheduling mode and, for each rank of the point, the cached state, the prompts, the "
    "scheduled requests, the estimate, the graph of each pass and what ran before the point; the engine is compared "
    "by the observations of its workers"
)


# ---------------------------------------------------------------------------------------------------------------
# Execution evidence
# ---------------------------------------------------------------------------------------------------------------


def _release_warnings(release: str | None) -> list[str]:
    """The statement about a release that the self-benchmark was not tested with, or nothing."""
    tested = vllmbench_rules.TESTED_RELEASES
    if release is None or release in tested:
        return []
    known = f"tested: {', '.join(tested)}" if tested else "none is recorded yet"
    return [
        f"vLLM {release} is not a release AISim's vLLM self-benchmark was tested with ({known}); the rows carry "
        "that release"
    ]


def execution_evidence_basis(plan: FPMCollectionPlan) -> dict[str, Any]:
    """Where the execution evidence of the cells of ``plan`` comes from, and what it states of their release."""
    return {"source": SOURCE_WORKER_OBSERVATIONS, "warnings": _release_warnings(plan.runtime_backend_version)}


def execution_evidence(
    plan: FPMCollectionPlan,
    cell: FPMCell,
    raw_root: Path,
    collection: NativeCollection,
    *,
    evidence_version: int = EVIDENCE_VERSION,
) -> dict[str, Any]:
    """How a validated cell was executed: what its workers observed, held against the plan and the launch.

    The arguments of the engine and the graphs of each rank come from the result files, and so does the measurement
    evidence that the execution evidence takes its gaps from. The result has ``observed_workers`` and no
    ``identity``, so the reports compare two launches by each of their workers.
    """
    from .execution_evidence import file_evidence, inspect_execution_evidence

    measurements = measurement_evidence(cell, raw_root, collection, evidence_version=evidence_version)
    results = selfbench_evidence.rank_results(raw_root)
    evidence = inspect_execution_evidence(
        cell,
        raw_root,
        collection,
        plan=plan,
        evidence_version=evidence_version,
        engine_argv=results[0][1]["engine"]["argv"],
        native_graphs=[
            {
                "dp_rank": payload["engine"]["layout"]["dp_rank"],
                "config": payload["engine"]["native"]["graph"],
                "source": file_evidence(path),
            }
            for path, payload in results
        ],
        measurements=measurements,
    )
    for worker in evidence["scheduling"]["observed_workers"]:
        rank = str(worker["rank"][0])
        modes = (worker["async_scheduling"], measurements["scheduling"][rank]["async_scheduling"])
        if all(type(mode) is bool for mode in modes) and modes[0] != modes[1]:
            raise ValueError(f"rank {rank}: native scheduler and workers disagree on async_scheduling")
    return {
        **evidence,
        "source": SOURCE_WORKER_OBSERVATIONS,
        "warnings": _release_warnings(collection.backend_version),
    }


# ---------------------------------------------------------------------------------------------------------------
# Measurement evidence
# ---------------------------------------------------------------------------------------------------------------


def _is_count(value: Any) -> bool:
    return type(value) is int and value >= 0


def _check_warmup_records(records: Any, rows: int) -> None:
    """Hold the warm-up records of one rank, which no other check of the cell reads, for a run of ``rows`` points."""
    if not isinstance(records, list):
        raise ValueError("invalid warmup_evidence records")
    previous_completed = previous_start = 0
    for record in records:
        if (
            not isinstance(record, dict)
            or record.get("kind") not in _WARMUP_KINDS
            or record.get("status") not in _WARMUP_STATUSES
            or not isinstance(record.get("validation"), dict)
            or record["validation"].get("status") not in _WARMUP_VALIDATIONS
            or not _is_count(record.get("completed_points_before"))
        ):
            raise ValueError("malformed warmup_evidence record")
        start, end = record.get("forward_index_start"), record.get("forward_index_end")
        count = record.get("observed_forward_count")
        if (
            not _is_count(count)
            or any(value is not None and not _is_count(value) for value in (start, end))
            or (start is not None and end is not None and (end < start or count != end - start))
            or (record["status"] == "running") != (end is None)
            or (start is None and (record["kind"] != "eager_shape" or record["status"] != "failed" or count != 0))
            or (record["validation"]["status"] == "passed" and record["status"] != "completed")
            or (record["validation"]["status"] == "failed" and record["status"] != "failed")
        ):
            raise ValueError("warmup_evidence has contradictory completion or forward indices")
        completed = record["completed_points_before"]
        if (
            not previous_completed <= completed <= rows
            or (record["kind"] == "global" and completed != 0)
            or (start is not None and start < previous_start)
        ):
            raise ValueError("warmup_evidence has impossible preparation order")
        previous_completed = completed
        if start is not None:
            previous_start = start


def _preparation(record: dict[str, Any]) -> dict[str, Any]:
    """What ran before a point, without the number of its warm-up records: their digest stands for them."""
    return {key: value for key, value in record["preparation"].items() if key != "warmup_records_before"}


def _prefixes(rows: list[dict[str, Any]], records: list[dict[str, Any]]) -> Iterator[tuple[str, str | None]]:
    """For each row of one rank, in the order of the run, the digest of the points and the digest of the warm-up
    records before it. The second is None from the first point on that a record still running stands before.

    The records and the forward passes of a rank must tell one order. Each record is held once, against the first
    point after it: the forward index rises from point to point, so it is held for every later one as well.
    """
    from .measurement_evidence import _hash

    points, preparations = hashlib.sha256(), hashlib.sha256()
    taken, running, last_forward = 0, False, -1
    for row in rows:
        block = row["fpms"][0][VLLM_KEY]
        completed, held = block["preparation"]["completed_points_before"], taken
        while taken < len(records) and records[taken]["completed_points_before"] <= completed:
            taken += 1
        if block["preparation"]["warmup_records_before"] != taken:
            raise ValueError("measurement warmup_records_before contradicts preparation order")
        for record in records[held:taken]:
            indices = [record[key] for key in ("forward_index_start", "forward_index_end") if record[key] is not None]
            if any(value > block["forward_index"][0] for value in indices):
                raise ValueError("recorded preparation ends after its measurement")
            if any(value <= last_forward for value in indices):
                raise ValueError("recorded warmup preparation precedes its completed point count")
            running = running or record["status"] == "running"
            preparations.update(_hash(record).encode())
        yield points.hexdigest(), None if running else preparations.hexdigest()
        measured = {
            "point": row["point"],
            "state_method": row["state_method"],
            "prompts": block["prompts"],
            "preparation": _preparation(block),
        }
        points.update(_hash(measured).encode())
        last_forward = block["forward_index"][-1]


def _unobserved(shared: Iterable[str], *further: str) -> list[str]:
    """What the evidence of a vLLM cell does not observe, from what the shared evidence says of it."""
    return sorted({*shared, *further, *_UNOBSERVED} - _OBSERVED_BY_THE_WORKERS)


def measurement_evidence(
    cell: FPMCell, raw_root: Path, collection: NativeCollection, *, evidence_version: int = EVIDENCE_VERSION
) -> dict[str, Any]:
    """How the points of a validated cell were measured, from its result files.

    This is ``selfbench_evidence.measurement_evidence`` with:

    - by rank, ``runtime_identity`` (the limits with the size of the KV pool, the graphs and the recurrent state),
      ``scheduling`` and ``warmup_evidence``;
    - for each point ``regime``, the graph it was expected to run on;
    - for each rank of a point what the launcher records of it (``prompts``, ``preparation``, ``planned_samples``,
      ``forward_index``, ``graphs``), and the digests of the points and of the warm-up steps before it
      (``execution_prefix_sha256``, ``warmup_prefix_sha256``).

    A point with a pass whose graph vLLM did not report, or behind a warm-up step that never ended, is not
    established and says why. Records that contradict each other raise ``ValueError``.
    """
    if type(evidence_version) is not int or evidence_version != EVIDENCE_VERSION:
        raise ValueError(
            f"unsupported measurement evidence version {evidence_version!r}: a campaign of AISim's vLLM self-benchmark "
            f"has evidence of version {EVIDENCE_VERSION} only"
        )
    evidence = selfbench_evidence.measurement_evidence(raw_root, collection, evidence_version=evidence_version)
    results = selfbench_evidence.rank_results(raw_root)
    selected = {entry["point"]["benchmark_id"]: entry for entry in evidence["points"].values()}
    graph = results[0][1]["engine"]["native"]["graph"]
    for entry in selected.values():
        entry["regime"] = vllmbench_rules.expected_graph(entry["point"], graph)

    by_rank: dict[str, dict[str, Any]] = {"runtime_identity": {}, "scheduling": {}, "warmup_evidence": {}}
    for _path, payload in results:
        rank = payload["engine"]["layout"]["dp_rank"]
        native, name = payload["engine"]["native"], str(rank)
        own, mode = native["ranks"][rank], native["scheduler"]["async_scheduling"]
        if mode is not None and type(mode) is not bool:
            raise ValueError("observed async_scheduling must be Boolean")
        if mode is None:
            evidence["reasons"].append(f"rank {rank}: effective async_scheduling is unreported")
        if own["end"] is None:
            raise ValueError(f"rank {rank}: the result does not say how the rank ended its run")
        records = own["end"]["warmup_records"]
        by_rank["runtime_identity"][name] = {
            "limits": own["limits"],
            "graph": native["graph"],
            "recurrent_state": native["recurrent_state"],
        }
        by_rank["scheduling"][name] = {"async_scheduling": mode}
        try:
            _check_warmup_records(records, len(payload["results"]))
            prefixes = list(_prefixes(payload["results"], records))
        except ValueError as error:
            raise ValueError(f"rank {rank}: {error}") from None
        by_rank["warmup_evidence"][name] = {"status": "recorded", "records": len(records)}
        for row, (points_before, warmup_before) in zip(payload["results"], prefixes, strict=True):
            entry = selected.get(row["point"]["benchmark_id"])
            if entry is None:
                continue
            block = row["fpms"][0][VLLM_KEY]
            entry["ranks"][name] |= {
                key: block[key] for key in ("prompts", "preparation", "planned_samples", "forward_index", "graphs")
            }
            entry["ranks"][name] |= {
                "execution_prefix_sha256": points_before,
                "warmup_prefix_sha256": warmup_before,
            }
            if any(sample["graph"] is None for sample in entry["ranks"][name]["samples"]):
                entry["reasons"].append(f"rank {rank}: per-sample CUDA graph dispatch is unavailable")
            if warmup_before is None:
                entry["reasons"].append(f"rank {rank}: referenced warmup preparation is still running")
    if len({item["async_scheduling"] for item in by_rank["scheduling"].values()} - {None}) > 1:
        raise ValueError("native ranks disagree on effective async_scheduling")

    for entry in selected.values():
        entry["status"] = "unestablished" if entry["reasons"] else "recorded"
    established = not evidence["reasons"] and not any(entry["reasons"] for entry in selected.values())
    on_the_host_clock = collection.measurement_metric != selfbench_contract.METRIC_GPU_TIME
    return {
        **evidence,
        **by_rank,
        "unobserved": _unobserved(evidence["unobserved"], *([_UNOBSERVED_GPU_TIME] if on_the_host_clock else [])),
        "status": "recorded" if established else "unestablished",
    }


# ---------------------------------------------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------------------------------------------


def _without_graphs(evidence: dict[str, Any], point_key: str) -> dict[str, Any]:
    """``evidence`` of one point, with no graph in its samples.

    The shared comparison reads a graph that one launch did not record as another graph. Here it is unknown.
    """
    point = evidence.get("points", {}).get(point_key)
    if point is None:
        return evidence
    ranks = {
        rank: {**entry, "samples": [{**sample, "graph": None} for sample in entry["samples"]]}
        for rank, entry in point["ranks"].items()
    }
    return {**evidence, "points": {point_key: {**point, "ranks": ranks}}}


def _compare_rank(
    rank: str, left: dict[str, Any], right: dict[str, Any], *, same_context: bool
) -> tuple[list[str], list[str]]:
    """What the launches record differently of one rank of a point, and what of it is not established."""
    mismatches = [f"{key} differs" for key in ("prompts", "planned_samples") if left[key] != right[key]]
    missing = []
    # A pass that only one launch ran is a difference of the samples, which the shared comparison states.
    for index in range(min(len(left["samples"]), len(right["samples"]))):
        modes = [entry["samples"][index]["graph"] for entry in (left, right)]
        if None in modes:
            missing.append("observed graph dispatch comparison is unestablished")
        elif modes[0] != modes[1] or left["graphs"][index] != right["graphs"][index]:
            mismatches.append("observed graph dispatch differs")
    if same_context:
        # The order of the forward passes belongs to the preparation of a whole list of points.
        if left["forward_index"] != right["forward_index"]:
            mismatches.append("observed sample order differs")
        if _preparation(left) != _preparation(right):
            mismatches.append("preparation differs")
        if left["execution_prefix_sha256"] != right["execution_prefix_sha256"]:
            mismatches.append("execution_prefix_sha256 differs")
        if None in (left["warmup_prefix_sha256"], right["warmup_prefix_sha256"]):
            missing.append("observed warmup comparison is unestablished")
        elif left["warmup_prefix_sha256"] != right["warmup_prefix_sha256"]:
            mismatches.append("observed warmup preparation differs")
    return [f"rank {rank}: {text}" for text in mismatches], [f"rank {rank}: {text}" for text in missing]


def compare_measurements(
    reference: dict[str, Any], candidate: dict[str, Any], *, point_key: str, same_context: bool = True
) -> dict[str, Any]:
    """Whether two launches of a vLLM cell measured one point under the same recorded conditions.

    ``selfbench_evidence.compare_measurements`` compares what every backend records. Beside it are held the KV pool,
    the graphs and the recurrent state of each rank, the scheduling mode, the expected graph of the point, its
    prompts and the graph of each pass, and for two launches of the same list of points the order of the passes and
    what ran before the point. A graph or a warm-up step that is not established leaves the comparison
    unestablished.
    """
    shared = selfbench_evidence.compare_measurements(
        _without_graphs(reference, point_key),
        _without_graphs(candidate, point_key),
        point_key=point_key,
        same_context=same_context,
    )
    mismatches: list[str] = []
    missing: list[str] = []
    identities = [evidence.get("runtime_identity") for evidence in (reference, candidate)]
    if None not in identities and identities[0] != identities[1]:
        mismatches.append("runtime_identity differs")
    scheduling = [evidence.get("scheduling", {}) for evidence in (reference, candidate)]
    for rank in sorted(set(scheduling[0]) | set(scheduling[1])):
        modes = [ranks.get(rank, {}).get("async_scheduling") for ranks in scheduling]
        if None in modes:
            missing.append(f"rank {rank}: effective async_scheduling comparison is unestablished")
        elif modes[0] != modes[1]:
            mismatches.append(f"rank {rank}: effective async_scheduling differs")
    left, right = (evidence.get("points", {}).get(point_key) for evidence in (reference, candidate))
    if left is not None and right is not None:
        if left["regime"] != right["regime"]:
            mismatches.append("regime differs")
        for rank in sorted(set(left["ranks"]) & set(right["ranks"])):
            found = _compare_rank(rank, left["ranks"][rank], right["ranks"][rank], same_context=same_context)
            mismatches.extend(found[0])
            missing.extend(found[1])

    if mismatches or shared["identity_status"] == "mismatch":
        identity_status = "mismatch"
    elif missing or shared["identity_status"] == "unestablished":
        identity_status = "unestablished"
    else:
        identity_status = "comparable"
    return {
        **shared,
        "status": "unestablished" if not same_context and identity_status == "comparable" else identity_status,
        "identity_status": identity_status,
        "reasons": sorted({*shared["reasons"], *mismatches, *missing}),
        "unobserved": _unobserved(shared["unobserved"]),
        "scope": _MEASUREMENT_SCOPE,
    }
