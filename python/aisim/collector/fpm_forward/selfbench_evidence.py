# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the readers of a collected campaign take from the result files of a cell.

A result of the self-benchmark contract records the engine it measured (``engine``), the checks the pod ran
on it (``checks``), how it measured (``protocol``) and, for every point, the cached state, the requests the
scheduler saw, the estimate and each sample. The validation of a collected cell
(``selfbench_host.validate_collection``) holds the result files to the request file and to the record of the
launch of the cell folder. The functions below turn that record into the evidence the repeatability
comparison and the readiness check ask a backend for (selfbench_api.py ``Backend.execution_evidence_basis``,
``execution_evidence``, ``measurement_evidence`` and ``compare_measurements``).

They are for a backend whose runs write no observation of their workers. Such a backend returns what these
functions return, with the two sentences of its capability table that say what the record stands in for.
A backend whose workers write observations reads those in their place.

The caller validates the cell first. No time decides anything here: whether the times of two launches agree
is the caller's to say.
"""

from __future__ import annotations

import copy
import hashlib
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .runtime import selfbench_contract

if TYPE_CHECKING:
    from .native_artifact import NativeCollection
    from .planner import FPMCollectionPlan

# The word under ``source`` of the execution evidence that is read from the result files.
SOURCE_RESULT_RECORD = "result_record"

# The blocks of ``engine`` that two launches of one cell share: the engine, its arguments, the layout, the
# graphs it captured, the KV cache, the model, and the GPUs and the libraries of the machine. ``limits`` and
# ``native`` are what the engine reported at one launch (the size of the KV pool among them) and are not
# held equal.
_IDENTITY_BLOCKS = ("name", "version", "build", "argv", "layout", "graphs", "kv_cache", "model", "host")

_RESULT_SCHEMA = {"name": selfbench_contract.RESULT_SCHEMA, "version": selfbench_contract.RESULT_SCHEMA_VERSION}

# What no result file records, whatever the evidence says.
_UNOBSERVED = ["cpu_affinity", "worker_observations"]
# What the result files of a run do not record when no sample of a point names the graph it ran on.
_UNOBSERVED_GRAPH = "observed_per_call_graph_dispatch"

# What of the dataset record of a protocol says which text a run measured. The rest of the record is where
# the pod of one launch kept the file and whether that launch downloaded it.
_DATASET_IDENTITY = ("sha256", "collection_pool", "conversations", "url")

_MEASUREMENT_SCOPE = (
    "recorded protocol and, for each rank of the point, the cached state, the scheduled requests, the estimate "
    "and the basis of each sample, with the graph of a sample where the run records it; the engine is compared "
    "by the execution evidence"
)


def rank_results(raw_root: Path) -> list[tuple[Path, dict[str, Any]]]:
    """The rank results of a validated cell, in the order of their ranks, each with the path of its file.

    ``raw_root`` is the ``raw`` folder of the cell folder. The files are opened by the names the request
    file of the cell folder gives them, in the pod folder that holds the first one, as the validation opens
    them (``selfbench_host.validate_collection``), which has refused a cell with a rank file missing.
    """
    from . import selfbench_host

    request = selfbench_host._read_request_file(raw_root.parent)["request"]
    names, _merged = selfbench_host._result_names(request["run"]["output_path"], request["target"]["layout"]["dp"])
    for pod in sorted(path for path in raw_root.iterdir() if path.is_dir()):
        if (pod / names[0]).is_file():
            return [(pod / name, selfbench_host._read_result_file(pod / name)[0]) for name in names]
    raise ValueError(f"{raw_root}: no folder of a pod holds the result file {names[0]}")


def _cpu_policy(plan: FPMCollectionPlan) -> tuple[bool, dict[str, Any]]:
    """Whether ``plan`` carries a CPU policy for its cells, and what it asks for."""
    options = plan.options
    requested = getattr(options, "slurm_cpus_per_task", None)
    binding = getattr(options, "slurm_cpu_bind", None)
    required = getattr(options, "executor", None) == "slurm" and (requested is not None or binding is not None)
    return required, {"cpus_per_task": requested, "cpu_bind": binding}


def evidence_basis(
    plan: FPMCollectionPlan, *, worker_statement: str | None, cpu_statement: str | None
) -> dict[str, Any]:
    """What the execution evidence of every cell of ``plan`` states, whatever its files hold
    (``Backend.execution_evidence_basis``).

    ``worker_statement`` and ``cpu_statement`` are what the capability table of the backend says in the
    place of the observations of the workers and of the CPUs: the text of the row for a backend that
    requires neither, and None for one that requires the observation. A result file holds neither
    observation, so a required one is missing evidence: the workers' for every cell, the CPUs' for a cell
    of a plan with a CPU policy. A statement is stated as a warning and holds no cell back.

    Returns ``source``, ``warnings``, ``missing_evidence`` and ``cpu_missing`` (what of the missing evidence
    is the CPUs', in its own words).
    """
    missing: list[str] = []
    warnings: list[str] = []
    if worker_statement is None:
        missing.append("the observations of the workers are required, and the result files hold none")
    else:
        warnings.append(worker_statement)
    cpu_missing: list[str] = []
    if cpu_statement is None:
        if _cpu_policy(plan)[0]:
            cpu_missing.append("the observation of the CPUs is required, and the result files hold none")
            missing.extend(f"CPU affinity: {message}" for message in cpu_missing)
    else:
        warnings.append(f"CPU affinity: {cpu_statement}")
    return {
        "source": SOURCE_RESULT_RECORD,
        "warnings": warnings,
        "missing_evidence": sorted(set(missing)),
        "cpu_missing": cpu_missing,
    }


def execution_evidence(
    plan: FPMCollectionPlan,
    raw_root: Path,
    collection: NativeCollection,
    *,
    worker_statement: str | None,
    cpu_statement: str | None,
) -> dict[str, Any]:
    """The execution evidence of a validated cell from its result files (``Backend.execution_evidence``).

    The two statements are those of ``evidence_basis``, which says what is missing and what is stated.

    The identity of a launch is the engine of each rank (``_IDENTITY_BLOCKS``, the layout without the rank)
    and the verdict of each check of the pod. The validation has refused a passed result with a check that
    failed, so the evidence of a validated cell holds no failure of its own.
    """
    from .execution_evidence import file_evidence

    results = rank_results(raw_root)
    basis = evidence_basis(plan, worker_statement=worker_statement, cpu_statement=cpu_statement)
    policy_required, requested = _cpu_policy(plan)
    identity = []
    for _path, payload in results:
        engine = payload["engine"]
        layout = {key: value for key, value in engine["layout"].items() if key != "dp_rank"}
        identity.append(
            {
                "dp_rank": engine["layout"]["dp_rank"],
                "engine": {key: layout if key == "layout" else engine[key] for key in _IDENTITY_BLOCKS},
                "checks": {row["rule"]: row["verdict"] for row in payload["checks"]},
            }
        )
    regimes = Counter(measurement.kv_seed_regime or "unreported" for measurement in collection.points)
    statements = [statement for statement in (worker_statement, cpu_statement) if statement is not None]
    return {
        "status": "incomplete" if basis["missing_evidence"] else "qualified",
        "missing_evidence": basis["missing_evidence"],
        "failures": [],
        "warnings": basis["warnings"],
        "source": basis["source"],
        "identity": identity,
        "result_files": [file_evidence(path) for path, _payload in results],
        "kv_seed_regime_counts": dict(regimes),
        "cpu_affinity": {
            "status": "not_recorded",
            "policy_required": policy_required,
            "requested": requested,
            "missing_evidence": basis["cpu_missing"],
            "failures": [],
        },
        "scope": "; ".join(
            ["the engine block and the checks of each rank result, validated with the collection", *statements]
        ),
    }


def _resolved_protocol(protocol: dict[str, Any]) -> dict[str, Any]:
    """``protocol`` without the words its request asked with and without what is of one launch alone.

    A request that leaves a cached state or the clock to the run and a request that names what the run
    resolves ask for the same measurement, and the two record the same protocol but for that word. The
    deployment inputs a campaign archives name the cached state also where the campaign left it to the run,
    so a launch from the archive differs from its campaign in that word alone.

    The record of a dataset is kept by what says which text was measured (``_DATASET_IDENTITY``): two
    launches of one text differ in where the pod kept the file and in whether the launch downloaded it.
    """
    resolved = copy.deepcopy(protocol)
    for block in (resolved["timing"], *resolved["state"].values()):
        block.pop("requested", None)
    dataset = resolved["content"]["dataset"]
    if dataset is not None:
        resolved["content"]["dataset"] = {key: dataset[key] for key in _DATASET_IDENTITY if key in dataset}
    return resolved


def measurement_evidence(raw_root: Path, collection: NativeCollection, *, evidence_version: int = 2) -> dict[str, Any]:
    """How the points of a validated cell were measured, from its result files (``Backend.measurement_evidence``).

    The points are those the publication selects of the collection, by the key of their coordinates. Each
    holds its time (the slowest rank's), under the name of the time that the results publish
    (``wall_time_seconds`` or ``gpu_time_seconds``), and what its rank results record of how it was measured:
    the cached state and how it was made, and for each rank the requests the scheduler saw, the estimate (the
    method, the kept samples and the repeats) and the basis and the graph of every sample. A run that names no
    graph for a sample leaves the graph unobserved, and the evidence says so (``unobserved``).
    """
    from .measurement_evidence import _coordinates, _hash
    from .native_artifact import select_native_measurements

    results = rank_results(raw_root)
    first = results[0][1]
    # The rank results hold the same points in one order (``selfbench_contract.validate_rank_set``).
    index_of = {row["point"]["benchmark_id"]: index for index, row in enumerate(first["results"])}
    points = {}
    graphs = []
    for item in select_native_measurements(collection, cell_id="measurement evidence"):
        index = index_of[item.point["benchmark_id"]]
        ranks = {}
        for _path, payload in results:
            fpm = payload["results"][index]["fpms"][0]
            ranks[str(payload["engine"]["layout"]["dp_rank"])] = {
                "scheduled_requests": fpm["scheduled_requests"],
                "estimate": {key: fpm["estimate"][key] for key in ("method", "sample_indices", "repeats")},
                "samples": [
                    {"index": sample["index"], "basis": sample["basis"], "graph": sample["graph"]}
                    for sample in fpm["samples"]
                ],
            }
            graphs.extend(sample["graph"] for sample in fpm["samples"])
        points[_hash(_coordinates(item.point))] = {
            "point": item.point,
            "kv_seed_regime": item.kv_seed_regime,
            "state": first["results"][index]["state"],
            "state_method": first["results"][index]["state_method"],
            # ``rank_wall_times`` holds the published time of each rank, whichever clock it is of.
            f"{collection.measurement_metric}_seconds": max(value for _rank, value in item.rank_wall_times),
            "ranks": ranks,
            "reasons": [],
            "status": "recorded",
        }
    return {
        "schema_version": evidence_version,
        "result_schema": dict(_RESULT_SCHEMA),
        "backend_version": collection.backend_version,
        "collector_attempt_id": collection.collector_attempt_id,
        "runtime_run_id": collection.runtime_run_id,
        "runtime_grid_digest": collection.runtime_grid_digest,
        "measurement_metric": collection.measurement_metric,
        "measurement_protocol": _resolved_protocol(first["protocol"]),
        "points": points,
        "raw_files": [
            {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path, _payload in results
        ],
        "reasons": [],
        "unobserved": sorted([*_UNOBSERVED, *([_UNOBSERVED_GRAPH] if None in graphs else [])]),
        "status": "recorded",
    }


def compare_measurements(
    reference: dict[str, Any], candidate: dict[str, Any], *, point_key: str, same_context: bool = True
) -> dict[str, Any]:
    """Whether two launches measured one point under the same recorded conditions
    (``Backend.compare_measurements``).

    A mismatch is a recorded difference: the release, the time the results name, the protocol as the run
    resolved it, the state of the point or what a rank records of it, one run named twice, and for two
    launches of the same list of points another grid. Evidence that is not there leaves the comparison
    unestablished, and so does a comparison of a subset with the whole list.
    """
    missing: list[str] = []
    mismatches: list[str] = []
    for label, evidence in (("reference", reference), ("candidate", candidate)):
        missing.extend(f"{label}: {reason}" for reason in evidence.get("reasons", []))
        if evidence.get("result_schema") != _RESULT_SCHEMA or evidence.get("measurement_protocol") is None:
            missing.append(f"{label}: missing supported measurement evidence")
        if not evidence.get("runtime_run_id"):
            missing.append(f"{label}: missing independent runtime run identity")
    for key in ("backend_version", "measurement_metric", "measurement_protocol"):
        left_value, right_value = reference.get(key), candidate.get(key)
        if left_value is not None and right_value is not None and left_value != right_value:
            mismatches.append(f"{key} differs")
    if reference.get("runtime_run_id") and reference.get("runtime_run_id") == candidate.get("runtime_run_id"):
        mismatches.append("runtime_run_id is not an independent launch")
    left = reference.get("points", {}).get(point_key)
    right = candidate.get("points", {}).get(point_key)
    if left is None or right is None:
        missing.append("point is missing from reference or candidate")
    else:
        for label, point in (("reference", left), ("candidate", right)):
            missing.extend(f"{label}: {reason}" for reason in point.get("reasons", []))
        for key in ("kv_seed_regime", "state", "state_method"):
            if left.get(key) != right.get(key):
                mismatches.append(f"{key} differs")
        if set(left["ranks"]) != set(right["ranks"]):
            mismatches.append("DP rank set differs")
        for rank in sorted(set(left["ranks"]) & set(right["ranks"])):
            for key in ("scheduled_requests", "estimate", "samples"):
                if left["ranks"][rank][key] != right["ranks"][rank][key]:
                    mismatches.append(f"rank {rank}: {key} differs")
    if same_context:
        left_value, right_value = reference.get("runtime_grid_digest"), candidate.get("runtime_grid_digest")
        if left_value is not None and right_value is not None and left_value != right_value:
            mismatches.append("runtime_grid_digest differs")
    identity_status = "mismatch" if mismatches else "unestablished" if missing else "comparable"
    reasons = sorted({*mismatches, *missing})
    if not same_context:
        reasons.append("cross-context execution history equivalence has not been established")
    return {
        "status": "unestablished" if not same_context and identity_status == "comparable" else identity_status,
        "identity_status": identity_status,
        "reasons": reasons,
        "unobserved": sorted({*_UNOBSERVED, *reference.get("unobserved", []), *candidate.get("unobserved", [])}),
        "scope": _MEASUREMENT_SCOPE,
        "context": "matched_native_sweep" if same_context else "cross_context_unproven",
    }
