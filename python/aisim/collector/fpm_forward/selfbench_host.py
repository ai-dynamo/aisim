# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The host steps of a self-benchmark cell that are the same for every backend of the registry.

The request of a cell is made here in two steps. ``request_values`` derives what the request holds from the
plan, the cell and the deployment inputs of the campaign; it needs no attempt, so the values of a cell can be
asked for before an attempt of the cell exists. ``build_request`` makes the request document, its text and its
digest from those values and the attempt id.

The variables an operator sets under the names that a request replaces are read here, through the table of the
backend. ``check_plan_entries`` holds them to it when a plan is made (``Backend.check_plan_entries``): the
entries of the deployment inputs and, for a plan on Slurm, the names that the environment of the collector
holds. ``operator_entries`` reads the entries of the deployment inputs for one cell
(``Backend.read_cell_entries``): what they give the request of the cell, and the deployment inputs without the
entries whose value the request holds. Both hand the backend the keys of the command that the pod spec holds as
well (``selfbench_api.CHANNEL_POD_COMMAND``), each by its name and without what it holds.

The folder of a cell is written here as well. ``render_cell`` writes the folder from the request of the attempt
and from those inputs: the three files of the Generator for the launch that the backend declares, the frozen
request of the Generator, the environment of the gate, the request file and the record of the launch
(``write_cell_documents``). ``staged_files`` names what the backend stages into the pod.

The files a pod leaves of a cell are read here too. ``require_results`` is the check of the cell loop that a
result file was collected, ``timing_summary`` gives the record of a cell its rank timing,
``environment_summary`` gives it the retired names that reached its pod from outside the inputs of the plan, and
``validate_collection`` validates the result files of a cell against the contract, the request file, the
record of the launch, the cell and the plan, and returns the measurements that the publication reads. All
four open the result files by the names the request gives them. ``hold_measured_seconds`` and ``hold_points`` are
the checks that the evidence checks of the backends share (``Backend.validate_evidence``). ``refusal`` words every
refusal of that part.

The planner, the runner, the options module, the reader of rank artifacts and the Generator are imported inside
the functions that need them, so this module loads with the registry and the contract alone
(``selfbench_registry.py``).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import logging
import math
import re
import shlex
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from .runtime import selfbench_contract
from .selfbench_api import (
    ADAPTERS_WITHOUT_POWER,
    CHANNEL_COLLECTOR,
    CHANNEL_EXTRA_ENV,
    CHANNEL_POD_COMMAND,
    CHANNEL_POD_SPEC,
    POD_COMMAND_KEYS,
    REQUEST_FILENAME,
    CellEvidence,
    Infrastructure,
    Launch,
    OperatorEntry,
)
from .selfbench_registry import plan_backend

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .capabilities import ModelCapabilityProfile
    from .config import FPMCollectionOptions
    from .native_artifact import NativeCollection, SglangPointsSource
    from .planner import FPMCell, FPMCollectionPlan
    from .runtime.selfbench_contract import BackendRules
    from .selfbench_api import Backend, EntryReading

# A cell of a registry backend runs on one node: ``target.layout.nodes`` of its request, and the node its label
# names.
_NODES = 1

# The record of the launch of a cell, beside its request file in the folder of the cell on the host. It is
# not staged into the pod.
LAUNCH_FILENAME = "launch.json"

# The digest that the archived form of the deployment inputs holds for an entry whose value is 1
# (``_placeholder_base``).
_SWITCHED_ON_SHA256 = hashlib.sha256(b"1").hexdigest()

# The one retired name (``selfbench_contract.RETIRED_ENV_NAMES``) that ``collector-runtime-env.sh`` exports.
# It is a public control of the collector (config.py ``COLLECTION_CONTROL_NAMES``), which that file carries
# for a cell of every backend. The pod entry point of a registry backend does not read it and reports its name
# (``selfbench_contract.retired_names_set``).
_METRIC_PORT_ENV = "DYN_FORWARDPASS_METRIC_PORT"
# The variable that carries the versions of the result a launch may write. ``fpm_env.sh`` of a cell exports
# it with the two lifecycle names of a declared launch (``aisim.fpm_contract.FPM_LAUNCH_ENV_VARS``).
_RESULT_VERSION_ENV = "FPM_RESULT_SCHEMA_VERSION"
# The sentence that refuses a plan for an entry of the operator under one of those three names
# (``_launch_entry_problems``).
_LAUNCH_ENTRY = (
    "{channel} sets {name}: the launch of a cell sets this variable itself, and no entry changes its value. Remove it."
)
# What the mapping of a backend policy may hold for a cell of a registry backend, as a tree of its keys: the
# deployment block with whatever it holds (None), and the flags that the policy adds to the collector's argument
# list of the cell.
_POLICY_KEYS: dict[str, Any] = {"K8sConfig": None, "params": {"agg": {"extra_cli_args": None}}}


@dataclasses.dataclass(frozen=True)
class OperatorEntries:
    """What the entries of the deployment inputs give one cell (``operator_entries``)."""

    # What the entries give the request of the cell, by request field: ``entries`` of ``request_values``.
    request_values: dict[str, Any]
    # The deployment inputs that the request and the render of the cell work from: those of the campaign,
    # without the entries whose value the request holds.
    generator_overrides: dict[str, Any]
    # One line for the log of the cell loop, which names the entries that were found to have no effect in the
    # cell only after their variables were read. None where there is no such entry.
    notice: str | None = None


def _as_the_collectors_own(plan: FPMCollectionPlan) -> FPMCollectionPlan:
    """``plan`` under the backend that the collector's own functions derive the settings of a cell for.

    The collector writes the argument list, the environment and the points of a cell for Dynamo's vLLM worker
    (runner.py ``_cell_generator_overrides`` and ``_cell_points``), and takes another branch for a plan of a
    registry backend. The host reads what the request of a cell holds from those settings, so it hands the
    functions the plan under the backend they are written for. Nothing else of the plan is changed: a vLLM plan
    of a registry backend keeps its point source, for which none of these functions asks.
    """
    return dataclasses.replace(plan, backend="vllm")


def _placeholder_base(generator_overrides: dict[str, Any]) -> dict[str, Any]:
    """The deployment inputs of the campaign in their archived form, with a placeholder for each private entry.

    It is the base that runner.py ``_render_cell`` hands to ``_cell_generator_overrides`` when it renders
    without the caller's environment (``resolve_environment=False``), with one difference: an entry that the
    archive holds as a reference to a variable of the caller gets a value made of its name and the digest of
    its value. The base therefore needs no private value, and every process that holds the inputs builds the
    same one.

    The difference is the switch of an adapter that runs without a power window
    (``selfbench_api.ADAPTERS_WITHOUT_POWER``).
    The collector reads the value of such an entry: with the value 1 the cell gets no window. The digest of
    the archive says whether the value is 1, so such an entry gets the value 1 here and not the placeholder,
    and the settings of the cell are then those of the bound value.
    """
    from .config import archive_generator_overrides

    base = copy.deepcopy(archive_generator_overrides(generator_overrides))
    for item in base["K8sConfig"]["extra_env"]:
        if "value_from_env" in item:
            name, digest = item["name"], item["value_sha256"]
            item.clear()
            if name in ADAPTERS_WITHOUT_POWER and digest == _SWITCHED_ON_SHA256:
                item.update(name=name, value="1")
            else:
                item.update(name=name, value=f"/__aisimulate_environment_reference__/{name}/{digest}")
    return base


def _output_path(overrides: dict[str, Any]) -> str:
    """The result file of the cell, as the collector names it in the environment of the cell."""
    from aisim.fpm_contract import FPM_ENGINE_BENCHMARK_OUTPUT_ENV

    values = [
        item.get("value")
        for item in overrides["K8sConfig"]["extra_env"]
        if isinstance(item, dict) and item.get("name") == FPM_ENGINE_BENCHMARK_OUTPUT_ENV
    ]
    if len(values) != 1 or not isinstance(values[0], str):
        raise ValueError(
            f"the overrides of a cell must name its result file once, as {FPM_ENGINE_BENCHMARK_OUTPUT_ENV}"
        )
    return values[0]


def _set_keys(value: Any, name: str) -> list[str]:
    """The dotted names of what ``value`` sets under the key ``name``: a mapping with keys is read key by key,
    and every other value is the key itself."""
    if isinstance(value, dict) and value:
        return [inner for key, held in value.items() for inner in _set_keys(held, f"{name}.{key}")]
    return [name]


def _policy_keys_not_taken(value: Any, taken: dict[str, Any], name: str = "") -> list[str]:
    """The keys of the mapping of a backend policy that the request of a cell does not take, by dotted name.

    ``value`` is the mapping, or the part of it under the key ``name``, and ``taken`` the part of
    ``_POLICY_KEYS`` for the same place. A key of ``taken`` is followed into its mapping; where ``taken`` gives
    None for it, whatever it holds is taken. Every other key is named with what it sets (``_set_keys``), and a
    key of ``taken`` that holds no mapping is named itself. No value is read beyond its being a mapping.
    """
    if not isinstance(value, dict):
        return [name]
    not_taken: list[str] = []
    for key, held in value.items():
        dotted = f"{name}.{key}" if name else str(key)
        if key not in taken:
            not_taken += _set_keys(held, dotted)
        elif taken[key] is not None:
            not_taken += _policy_keys_not_taken(held, taken[key], dotted)
    return not_taken


def _take_power_window(cell: FPMCell, arguments: Sequence[Any]) -> tuple[list[str], float | None]:
    """Take the power window out of the collector's argument list of a cell.

    The collector decides from the plan whether a cell measures power, and for how long at least, and writes
    it as the flag ``aisim.fpm_contract.FPM_POWER_WINDOW_FLAG`` of Dynamo's vLLM worker with the length in
    seconds (runner.py ``_cell_generator_overrides``): for every cell of a plan that measures power, apart
    from a smoke start, which measures none, and from a cell whose deployment inputs switch on one of the two
    adapters of Dynamo's vLLM worker that have no power window. That length is
    ``measurement.power_window_seconds`` of the
    request of the cell for every backend, and no backend reads the flag: the list a backend is handed
    (``Backend.read_collector_flags``) is the list without it.

    Returns the list without the flag and the length, None for a list without the flag. Raises ``ValueError``
    for a flag that is given twice or whose value is no number of seconds above zero.
    """
    from aisim.fpm_contract import FPM_POWER_WINDOW_FLAG

    kept: list[str] = []
    found: list[str | None] = []
    words = [str(word) for word in arguments]
    position = 0
    while position < len(words):
        flag, joined, value = words[position].partition("=")
        position += 1
        if flag != FPM_POWER_WINDOW_FLAG:
            kept.append(words[position - 1])
            continue
        if not joined:
            value = None
            if position < len(words) and not words[position].startswith("--"):
                value = words[position]
                position += 1
        found.append(value)
    if not found:
        return kept, None
    if len(found) > 1:
        raise ValueError(f"cell {cell.cell_id}: the argument list of the cell gives {FPM_POWER_WINDOW_FLAG} twice")
    try:
        window = float("nan") if found[0] is None else float(found[0])
    except ValueError:
        window = float("nan")
    if not (0 < window < float("inf")):
        raise ValueError(
            f"cell {cell.cell_id}: {FPM_POWER_WINDOW_FLAG} of the argument list of the cell is {found[0]!r}, and a "
            "power window is a number of seconds above zero"
        )
    return kept, window


def _hold_policy_keys(backend: Backend, cell: FPMCell) -> None:
    """Refuse a backend policy of ``cell`` that sets a key the request of a cell does not take
    (``_POLICY_KEYS``), with every such key by its dotted name and no value."""
    policy = cell.backend_policy
    not_taken = sorted(_policy_keys_not_taken(policy.generator_overrides, _POLICY_KEYS))
    if not_taken:
        raise ValueError(
            f"cell {cell.cell_id}: the backend policy {policy.policy_id} sets {', '.join(not_taken)}. A "
            f"self-benchmark cell of the backend {backend.name} takes K8sConfig and params.agg.extra_cli_args from "
            "a backend policy and nothing else: the request of the cell holds what the plan and the cell give. "
            "Remove the key from the policy, and give the setting by an option of the collector where there is one"
        )


def request_values(
    plan: FPMCollectionPlan,
    cell: FPMCell,
    generator_overrides: dict[str, Any],
    *,
    smoke: bool,
    entries: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """What the request of ``cell`` holds, apart from its attempt: every field by its dotted name.

    The keys are the fields of a request below its blocks, such as ``run.cell_id`` and
    ``workload.points.caps.decode_batch_size_samples``; ``workload.phases``, ``engine.environment``,
    ``engine.options`` and ``content.dataset`` are fields here and hold their whole value. Every field of a
    request but its schema, its schema version and ``run.attempt_id`` is in the result, each with its value,
    so the document ``build_request`` makes from it writes every default out.

    ``generator_overrides`` are the deployment inputs of the campaign, as the cell loop of the runner holds
    them. The collector derives the settings of a cell of every backend as flags of Dynamo's vLLM worker
    (runner.py ``_cell_generator_overrides``), so this function calls it itself, with the plan's backend
    replaced by ``vllm`` for that call only: the phase, the warm-up iterations, the context length, the
    limits of one rank, the caps of the grid and whether the points come from a file are read from the
    argument list it returns (``read_collector_flags`` of the plan's backend), the model path from its
    ``ServiceConfig`` and the result file from its environment. The power window of the cell is read from
    that list here, for every backend, and is taken out of the list before the backend reads it
    (``_take_power_window``): a cell whose list holds none measures no power. The base of the call is the
    archived form of the inputs with a placeholder for each private entry (``_placeholder_base``), and not the
    inputs resolved from the caller's environment. Nothing that is read from the returned overrides depends
    on the value of a private entry beyond what that base keeps, so the values are those of the resolved
    inputs, and they are equal wherever they are derived: for the sampling record of a cell and for the
    refresh of that record on a resume, neither of which has the caller's values bound, and for both renders
    of a cell, the one that binds them and the one that does not. One private value is read, for the power
    window: the collector gives none to a cell whose inputs hold the switch of one of two adapters of
    Dynamo's vLLM worker with the value 1 (``selfbench_api.ADAPTERS_WITHOUT_POWER``). The base keeps that
    value, which the digest of the archive tells, so such a cell has no window in the request and in either
    render. A refusal of that call is raised as it is.

    A value comes from the first of these that gives one: what the backend decides by itself
    (``request_facts`` of the backend); the collector's argument list; a field of the plan that the operator
    set by an option (``FPMCollectionOptions.selfbench_request``); ``entries``; the backend's own default
    (``request_defaults`` of the backend, which gives the caps of the grid); the value written below.

    ``entries`` holds what the operator's entries of the deployment inputs give the request, by request
    field, for a caller that reads such entries; None and an empty mapping are the same. A field that an
    option of the plan and an entry both set must have one value: two different values are refused. Where
    the collector's list sets the field, the entry is not read.

    The backend policy of the cell is held before anything is derived. Its own mapping
    (``cell.backend_policy.generator_overrides``) may hold the deployment block ``K8sConfig`` and the flags
    ``params.agg.extra_cli_args`` (``_POLICY_KEYS``); the collector merges both into the settings of the
    cell. A request takes the layout and the KV-cache label from the cell and the memory share and the
    served name from the plan, and none of them from the merged settings, so a policy that sets one of them
    would change what the Generator is sent and not what the engine is started with. A policy with any
    other key is therefore refused, with every such key by its dotted name and no value. The merged
    settings are not asked: the collector itself writes the sizes and the memory share of every cell into
    them.

    Raises ``ValueError`` for a plan whose backend is not of the registry, for a backend policy that sets a
    key the request does not take, for a refusal of the backend and for a source that names no field of the
    result.
    """
    from . import runner
    from .config import SELFBENCH_PLAN_FIELDS, graph_policy_word

    backend = plan_backend(plan)
    if backend is None:
        raise ValueError(
            f"the request of a cell is built for a backend of the self-benchmark registry, not {plan.backend!r}"
        )
    _hold_policy_keys(backend, cell)
    as_vllm = _as_the_collectors_own(plan)
    overrides = runner._cell_generator_overrides(as_vllm, cell, _placeholder_base(generator_overrides), smoke=smoke)
    arguments, power_window = _take_power_window(cell, overrides["params"]["agg"]["extra_cli_args"])
    of_the_list = backend.read_collector_flags(arguments)
    of_the_list["measurement.power_window_seconds"] = power_window
    # The text the runner stages as the points file of the cell, and its digest (runner.py ``_stage_points_file``).
    points = runner._cell_points(as_vllm, cell, smoke=smoke)
    from_a_file = of_the_list["workload.points.source"] == selfbench_contract.POINTS_MANIFEST
    if from_a_file != (points is not None):
        raise ValueError(
            f"cell {cell.cell_id}: the argument list of the cell and its points file disagree about where its "
            "points come from"
        )
    topology = cell.topology
    values: dict[str, Any] = {
        "run.cell_id": cell.cell_id,
        "run.plan_sha256": plan.sha256,
        "run.output_path": _output_path(overrides),
        "run.time_budget_seconds": selfbench_contract.DEFAULT_TIME_BUDGET_SECONDS,
        "run.stop_grace_seconds": selfbench_contract.DEFAULT_STOP_GRACE_SECONDS,
        "run.label": f"{cell.cell_id}-node{_NODES - 1}",
        "target.backend": backend.name,
        "target.backend_version": plan.runtime_backend_version,
        # The path the engine loads the checkpoint from: the model as the plan names it, or its place in the
        # volume of the deployment inputs, which ``_cell_generator_overrides`` writes into the service.
        "target.model.path": overrides["ServiceConfig"].get("model_path", plan.model_path),
        "target.model.served_name": plan.model_path,
        "target.model.revision": None,
        "target.model.has_expert_layers": False,
        "target.layout.tp": topology.tp,
        "target.layout.pp": topology.pp,
        "target.layout.dp": topology.dp,
        "target.layout.cp": topology.cp,
        "target.layout.moe_tp": topology.moe_tp,
        "target.layout.moe_ep": topology.moe_ep,
        "target.layout.nodes": _NODES,
        "engine.limits.max_num_batched_tokens": None,
        "engine.limits.max_num_seqs": None,
        "engine.limits.context_length": None,
        "engine.memory_fraction": plan.options.gpu_memory_utilization,
        "engine.kv_cache_dtype": cell.kv_cache_dtype,
        "engine.environment": {},
        "engine.prefix_cache": True,
        "engine.graphs.policy": graph_policy_word(plan.options),
        "engine.graphs.decode_batch_sizes": None,
        "engine.graphs.prefill_token_sizes": None,
        "engine.options": {backend.name: {}},
        "workload.phases": [cell.workload_kind],
        "workload.points.source": selfbench_contract.POINTS_GENERATED,
        "workload.points.manifest": None if points is None else points[0],
        "workload.points.sha256": None if points is None else points[1],
        "workload.imbalanced": False,
        "content.source": selfbench_contract.AUTO,
        "content.seed": "0",
        "content.dataset": None,
        "state.prefill_prefix": selfbench_contract.AUTO,
        "state.decode_context": selfbench_contract.AUTO,
        "measurement.warmup_iterations": plan.options.warmup_iterations,
        "measurement.decode_repeats": None,
        "measurement.power_window_seconds": None,
        "measurement.gc_policy": "default",
        "measurement.clock": selfbench_contract.CLOCK_HOST,
        "measurement.point_timeout_seconds": None,
        "measurement.on_point_failure": "stop",
        "measurement.agreement.tolerance": None,
        "measurement.agreement.max_repeats": 0,
    }
    values.update(copy.deepcopy(backend.request_defaults()))
    of_the_plan = plan.options.selfbench_request()
    if "engine.options" in of_the_plan:
        # A request holds the options of each backend under the name of that backend.
        of_the_plan["engine.options"] = {backend.name: of_the_plan["engine.options"]}
    of_the_entries = dict(entries or {})
    if of_the_entries:
        options = {field: option for _name, field, option in SELFBENCH_PLAN_FIELDS}
        for field, value in of_the_entries.items():
            if field in of_the_plan and of_the_plan[field] != value:
                raise ValueError(
                    f"cell {cell.cell_id}: {options[field]} and an entry of the deployment inputs both set {field} "
                    "of the request, and the two values differ"
                )
    layers = {
        "the entries of the deployment inputs": of_the_entries,
        "the options of the plan": of_the_plan,
        "the argument list of the cell": of_the_list,
        "the facts of the backend": backend.request_facts(plan, cell),
    }
    for source, layer in layers.items():
        unknown = sorted(set(layer) - set(values))
        if unknown:
            raise ValueError(f"{source} name what is no field of the request values: {', '.join(unknown)}")
        values.update(copy.deepcopy(layer))
    return values


def build_request(
    plan: FPMCollectionPlan, cell: FPMCell, values: dict[str, Any], *, attempt_id: str
) -> tuple[dict[str, Any], str, str]:
    """The request of one attempt of ``cell``: the document, the text of its file and the digest of that text.

    ``values`` is what ``request_values`` returned for the cell. The document holds them under their blocks,
    with the schema, the schema version and ``run.attempt_id``. The text is the one form the contract gives
    a document (``selfbench_contract.request_text``), so the same values and the same attempt give the same
    bytes, and the digest is that of the bytes (``selfbench_contract.request_sha256``): ``run.request_sha256``
    of a result of the attempt.

    Raises ``ValueError`` for values of another cell or another plan, and the error of the request reader
    for values no request can hold.
    """
    held = (values.get("run.cell_id"), values.get("run.plan_sha256"))
    if held != (cell.cell_id, plan.sha256):
        raise ValueError(
            f"the request values are those of cell {held[0]} of plan {held[1]}, not of cell {cell.cell_id} of plan "
            f"{plan.sha256}"
        )
    document: dict[str, Any] = {
        "schema": selfbench_contract.REQUEST_SCHEMA,
        "schema_version": selfbench_contract.REQUEST_SCHEMA_VERSION,
    }
    for field, value in values.items():
        *blocks, key = field.split(".")
        block = document
        for name in blocks:
            block = block.setdefault(name, {})
        block[key] = copy.deepcopy(value)
    document["run"]["attempt_id"] = attempt_id
    text = selfbench_contract.request_text(document)
    return document, text, selfbench_contract.request_sha256(text)


def _entry_names(entries: Any) -> list[str]:
    """The names of a list of environment entries. What is no list of named entries gives no name here: the
    collector and the Generator refuse such a list themselves."""
    if not isinstance(entries, list):
        return []
    return [item["name"] for item in entries if isinstance(item, dict) and isinstance(item.get("name"), str)]


def _block(mapping: Any, key: str) -> dict[str, Any]:
    """The mapping under ``key``, or an empty one where there is none."""
    value = mapping.get(key) if isinstance(mapping, dict) else None
    return value if isinstance(value, dict) else {}


def _entries_of(overrides: Any, values: Mapping[str, str] | None = None, policy: bool = False) -> list[OperatorEntry]:
    """The entries of ``overrides`` under a retired name (``selfbench_contract.RETIRED_ENV_NAMES``): those of
    ``K8sConfig.extra_env``, then those of the environment of the worker's main container in
    ``K8sConfig.worker_extra_pod_spec``. Behind them stands one entry of ``CHANNEL_POD_COMMAND`` for each key of
    the command that this container holds, in the order of ``POD_COMMAND_KEYS``.

    ``overrides`` are the deployment inputs of the campaign, or the mapping of a backend policy (``policy``).
    An entry of ``K8sConfig.extra_env`` holds its literal text. A reference to a variable of the caller holds
    the text that ``values`` gives for its name, and no value without one. An entry of the pod spec holds no
    value. An entry under any other name is not among them, so its value is handed to nobody. A key of the
    command counts where the container holds it, whatever it holds, an empty list and null included: its entry
    is named by the key, and what the key holds is not read. Where the pod spec or the container is no mapping,
    no key is read.
    """
    retired = set(selfbench_contract.RETIRED_ENV_NAMES)
    deployment = _block(overrides, "K8sConfig")
    container = _block(_block(deployment, "worker_extra_pod_spec"), "mainContainer")
    extra_env = deployment.get("extra_env")
    entries = []
    for item in extra_env if isinstance(extra_env, list) else []:
        name = item.get("name") if isinstance(item, dict) else None
        if not isinstance(name, str) or name not in retired:
            continue
        value = (values or {}).get(name) if "value_from_env" in item else item.get("value")
        entries.append(OperatorEntry(CHANNEL_EXTRA_ENV, name, value if isinstance(value, str) else None, policy=policy))
    entries += [
        OperatorEntry(CHANNEL_POD_SPEC, name, None, policy=policy)
        for name in _entry_names(container.get("env"))
        if name in retired
    ]
    entries += [
        OperatorEntry(CHANNEL_POD_COMMAND, key, None, policy=policy) for key in POD_COMMAND_KEYS if key in container
    ]
    return entries


def _without_entries(overrides: dict[str, Any], names: Collection[str]) -> dict[str, Any]:
    """A copy of ``overrides`` without the entries of ``K8sConfig.extra_env`` under ``names``."""
    copied = copy.deepcopy(overrides)
    deployment = _block(copied, "K8sConfig")
    if isinstance(deployment.get("extra_env"), list):
        deployment["extra_env"] = [
            item
            for item in deployment["extra_env"]
            if not (isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"] in names)
        ]
    return copied


def _launch_entry_problems(overrides: Any) -> list[str]:
    """One sentence for each entry of ``overrides`` under a name that the launch of a cell sets itself.

    The names are the two lifecycle facts of a declared launch (``aisim.fpm_contract.FPM_LAUNCH_ENV_VARS``)
    and the versions of the result (``_RESULT_VERSION_ENV``). ``fpm_env.sh`` of a cell exports the value of
    the launch for each, so an entry under one changes nothing of the cell: an entry of
    ``K8sConfig.extra_env`` reaches the worker environment and is exported over, and the Generator refuses
    the render of a cell for an entry of the pod spec. The sentences stand in the order of the entries,
    those of ``K8sConfig.extra_env`` first, each once, and none holds a value.
    """
    from aisim.fpm_contract import FPM_LAUNCH_ENV_VARS

    names = (*FPM_LAUNCH_ENV_VARS, _RESULT_VERSION_ENV)
    deployment = _block(overrides, "K8sConfig")
    container = _block(_block(deployment, "worker_extra_pod_spec"), "mainContainer")
    found = [(CHANNEL_EXTRA_ENV, name) for name in _entry_names(deployment.get("extra_env")) if name in names]
    found += [(CHANNEL_POD_SPEC, name) for name in _entry_names(container.get("env")) if name in names]
    return [_LAUNCH_ENTRY.format(channel=channel, name=name) for channel, name in dict.fromkeys(found)]


def check_plan_entries(
    backend: Backend,
    *,
    options: FPMCollectionOptions,
    capability: ModelCapabilityProfile,
    generator_overrides: dict[str, Any] | None,
    environ: Mapping[str, str],
    smoke: bool,
) -> tuple[str, ...]:
    """Hold the variables an operator sets under the names that a request replaces to the backend, for a plan.

    ``planner.build_collection_plan`` calls this for a plan of a registry backend after every other check of
    the plan, with the options and the capability profile of the plan, the deployment inputs of the campaign,
    the environment of the collector process and whether the start is a smoke run.

    First, an entry of the deployment inputs under a name that the launch of a cell sets itself refuses the
    plan, for every backend (``_launch_entry_problems``): the cell would run with the value of the launch,
    and the operator would not be told. Then the backend is handed the variables below:

    - the entries of the deployment inputs under a retired name (``_entries_of``): a literal with its text, a
      reference to a variable of the caller without a value, which is not read for a plan;
    - for a plan of the Slurm executor, each retired name that ``environ`` holds
      (``selfbench_contract.retired_names_set``, an empty value counts) and that no entry of
      ``K8sConfig.extra_env`` gives. A cell on Slurm inherits the environment of the collector, so such a
      name would reach its pod; a name that an entry gives is the entry's, which the cell decides. Only the
      name is read, never the value. With the Kubernetes executor the environment of the collector reaches
      no pod and is not read.

    The keys of the command that the pod spec of the deployment inputs holds are handed to the backend with
    them (``_entries_of``), each by its name. The entries of a backend policy belong to a cell and are read
    with it (``operator_entries``).

    Returns the lines of the backend that name the entries without an effect (``Backend.check_plan_entries``),
    for the caller to print. Raises ``ValueError`` with the sentences of the first step, or else with the
    refusal of the backend; either names every refused entry by its channel and its name, and no value.
    """
    problems = _launch_entry_problems(generator_overrides or {})
    if problems:
        raise ValueError(" ".join(problems))
    entries = _entries_of(generator_overrides or {})
    if options.executor == "slurm":
        given = {entry.name for entry in entries if entry.channel == CHANNEL_EXTRA_ENV}
        entries += [
            OperatorEntry(CHANNEL_COLLECTOR, name, None)
            for name in selfbench_contract.retired_names_set(environ)
            if name not in given
        ]
    return backend.check_plan_entries(entries, options=options, capability=capability, smoke=smoke)


def operator_entries(
    backend: Backend,
    plan: FPMCollectionPlan,
    cell: FPMCell,
    generator_overrides: dict[str, Any],
    *,
    smoke: bool = False,
) -> OperatorEntries:
    """Read the operator's entries of the deployment inputs of ``cell`` under the names that a request replaces.

    The request of a cell replaces a set of variables (``selfbench_contract.RETIRED_ENV_NAMES``), and the pod
    entry point of a registry backend reads none of them. What an entry under such a name is for a cell is the
    backend's to say (``Backend.read_cell_entries``): its value goes into the request of the cell, it has no
    effect there, or the cell is refused for it. The entries are those of both lists of the deployment block,
    ``K8sConfig.extra_env`` and the environment of the worker's main container in
    ``K8sConfig.worker_extra_pod_spec``, each in the inputs of the campaign (``generator_overrides``) and in
    the backend policy of the cell (``_entries_of``). The keys of the command that the main container holds in
    either are handed to the backend with them, each by its name: the backend refuses the cell for one or
    leaves it alone.

    In this order:

    1. The backend policy of the cell and the deployment inputs are held as ``request_values`` holds them: the
       keys of the policy, and the inputs in their archived form (config.py ``archive_generator_overrides``),
       which refuses a list that is no list of entries with unique names and a state switch that is no
       literal of its six words. Both raise their own texts.
    2. The collector's argument list of the cell is derived as ``request_values`` derives it, from the inputs
       and the policy without their entries of ``K8sConfig.extra_env`` under a retired name. The list does
       not depend on those entries, and the backend reads from it which fields of the request the list sets.
       ``smoke`` is that of the run, whose cells get the caps of a smoke.
    3. The entries are read with what the inputs hold: a literal with its text, and a reference to a variable
       of the caller without a value. No variable of the caller is read for it, so a caller without those
       variables is served wherever the backend decides every entry without one.
    4. Where the backend names entries that it could not decide, the references among them are resolved by
       the resolver of the collector (config.py ``resolve_archived_generator_overrides``), on a copy of the
       inputs that holds only those entries, and the entries are read again with the values. The resolver
       raises its own texts: for a variable that is missing or changed, and for a public control whose value
       the collector takes for no backend. A backend that leaves an entry undecided in this reading, where
       every entry holds its value, is refused by the names of those entries.

    A reading that names one of the two warm-up names (config.py ``FPM_KV_WARMUP_DEFAULTS``) as without an
    effect is refused, in either pass: the render of a cell sends neither name to the pod, so an entry under
    one is taken into the request or the cell is refused for it (``Backend.read_cell_entries``).

    The result holds what the entries give the request (``entries`` of ``request_values``), and the
    deployment inputs that the request and the render of the cell work from: the given object where no entry
    is taken, and else a copy without the taken entries, so that no variable of the pod carries a value that
    the request holds. ``notice`` names the entries that the second reading found to be without an effect in
    this cell, and is None without one; an entry that is decided without a value is not named in it.

    The cell loop of the runner calls this for a cell before a launch, and again where it refreshes the record
    of a passed cell. Before a launch it calls it before it derives anything else of the cell from the
    deployment inputs, and hands the result to ``request_values`` and to ``render_cell``; the refresh hands it
    to ``request_values`` alone. The render never calls it.

    Raises ``ValueError`` with the refusals of those steps. The refusal of the backend names every refused
    entry by its channel and its name, and no value.
    """
    from . import runner
    from .config import FPM_KV_WARMUP_DEFAULTS, archive_generator_overrides, resolve_archived_generator_overrides
    from .planner import BackendPolicy

    _hold_policy_keys(backend, cell)
    archive_generator_overrides(generator_overrides)
    retired = set(selfbench_contract.RETIRED_ENV_NAMES)
    policy = cell.backend_policy
    of_the_policy = policy.generator_overrides
    of_the_cell = cell
    if retired.intersection(_entry_names(_block(of_the_policy, "K8sConfig").get("extra_env"))):
        without = BackendPolicy(
            policy.policy_id,
            _without_entries(of_the_policy, retired),
            policy.expected_markers,
            policy.aic_fields,
            policy.admission_reason,
        )
        of_the_cell = dataclasses.replace(cell, backend_policy=without)
    overrides = runner._cell_generator_overrides(
        _as_the_collectors_own(plan),
        of_the_cell,
        _placeholder_base(_without_entries(generator_overrides, retired)),
        smoke=smoke,
    )
    arguments, power_window = _take_power_window(cell, overrides["params"]["agg"]["extra_cli_args"])
    collector_fields = backend.read_collector_flags(arguments)
    collector_fields["measurement.power_window_seconds"] = power_window

    def read(values: Mapping[str, str] | None = None) -> EntryReading:
        entries = [*_entries_of(generator_overrides, values), *_entries_of(of_the_policy, policy=True)]
        reading = backend.read_cell_entries(entries, plan=plan, cell=cell, collector_fields=collector_fields)
        not_sent = sorted(set(FPM_KV_WARMUP_DEFAULTS).intersection(reading.ignored))
        if not_sent:
            # The render sends neither warm-up name to the pod, so an entry under one is taken or refused.
            raise ValueError(
                f"cell {cell.cell_id}: the backend {backend.name} reported "
                + ", ".join(not_sent)
                + f" of {CHANNEL_EXTRA_ENV} as without an effect, and the pod of a cell is sent neither warm-up "
                "name: a backend takes an entry under one or refuses the cell for it"
            )
        return reading

    reading = read()
    without_effect: list[str] = []
    if reading.undecided:
        undecided = reading.undecided
        references = [
            copy.deepcopy(item)
            for item in _block(generator_overrides, "K8sConfig").get("extra_env") or []
            if isinstance(item, dict) and "value_from_env" in item and item.get("name") in undecided
        ]
        resolved = resolve_archived_generator_overrides({"K8sConfig": {"extra_env": references}})
        values = {
            item["name"]: item["value"] for item in resolved["K8sConfig"]["extra_env"] if item["name"] in undecided
        }
        reading = read(values)
        if reading.undecided:
            # Every entry held its value in this reading, so the backend has to decide each one.
            raise ValueError(
                f"cell {cell.cell_id}: the backend {backend.name} left "
                + ", ".join(sorted(reading.undecided))
                + f" of {CHANNEL_EXTRA_ENV} undecided, although it was handed their values"
            )
        without_effect = [
            entry.name
            for entry in _entries_of(generator_overrides)
            if entry.name in undecided and entry.name in reading.ignored
        ]
    inputs = generator_overrides
    if reading.consumed:
        inputs = _without_entries(generator_overrides, reading.consumed)
    notice = None
    if without_effect:
        notice = backend.entries_notice(cell, CHANNEL_EXTRA_ENV, without_effect)
    return OperatorEntries(request_values=reading.request_values, generator_overrides=inputs, notice=notice)


def _hold_request_to_cell(
    backend: Backend,
    plan: FPMCollectionPlan,
    cell: FPMCell,
    request: dict[str, Any],
    overrides: dict[str, Any],
    arguments: list[str],
) -> None:
    """Refuse a request that does not hold what the collector gives the cell in this render.

    ``overrides`` and ``arguments`` are the overrides of the cell and the argument list taken out of them,
    as the render derived them. ``request_values`` reads the same three things of its own call of the
    collector: the argument list, with the power window of the cell, the model path of the service and the
    result file. Each must stand in ``request`` with the value this render got, so a request of another
    cell, of another plan, of other deployment inputs or of another smoke setting is not rendered.
    """
    held = selfbench_contract.read_request(request)
    arguments, power_window = _take_power_window(cell, arguments)
    given = backend.read_collector_flags(arguments)
    given["measurement.power_window_seconds"] = power_window
    given["run.cell_id"] = cell.cell_id
    given["run.plan_sha256"] = plan.sha256
    given["run.output_path"] = _output_path(overrides)
    given["target.model.path"] = overrides["ServiceConfig"].get("model_path", plan.model_path)
    for field, value in given.items():
        of_the_request: Any = held
        for key in field.split("."):
            of_the_request = of_the_request[key]
        if of_the_request != value:
            raise ValueError(
                f"cell {cell.cell_id}: the request handed to the render holds {field} = {of_the_request!r}, and the "
                f"settings of the cell give {value!r}"
            )


def _startup_environment(
    plan: FPMCollectionPlan,
    cell: FPMCell,
    out_dir: Path,
    *,
    expected_environment: list[dict[str, str]],
    declared: set[str],
    private: set[str],
    smoke: bool,
) -> list[dict[str, str]]:
    """The entries that the gate and the preflight of the cell start with, from the frozen request alone.

    It is the startup check of a cell outside the registry (runner.py ``_public_startup_overrides``), with
    two differences. The collector derives the entries again as those of a vLLM cell, as
    ``request_values`` does. And four entries that it derives are not looked for in the frozen request: the
    two warm-up defaults (config.py ``FPM_KV_WARMUP_DEFAULTS``), the result file of the cell
    (``aisim.fpm_contract.FPM_ENGINE_BENCHMARK_OUTPUT_ENV``) and the mark of a plan that measures power
    (runner.py ``POWER_WINDOW_REQUIRED_ENV``). ``render_cell`` takes them out of what the Generator is sent,
    so they are taken out of the derived entries here, and the result holds none of them: the gate reads the
    result file from ``fpm_env.sh``.

    Raises ``ValueError`` with the texts of that check: for a frozen request that changed after it was
    written, for a declared control that is archived by reference, and for a derived entry that the frozen
    request does not hold with its value or its digest.
    """
    from aisim.fpm_contract import FPM_ENGINE_BENCHMARK_OUTPUT_ENV

    from . import runner
    from .config import FPM_KV_WARMUP_DEFAULTS, archive_generator_overrides

    stored = json.loads((out_dir / "generator-request.json").read_bytes())["K8sConfig"]["extra_env"]
    if stored != expected_environment:
        raise ValueError("public startup environment changed after the generator request was archived")
    saved = {item["name"]: item for item in stored}
    controls = [item for name, item in saved.items() if name in declared and name not in private and "value" in item]
    public_deployment = {"K8sConfig": {"extra_env": controls}}
    validated = archive_generator_overrides(public_deployment)
    if any("value_from_env" in item for item in validated["K8sConfig"]["extra_env"]):
        raise ValueError("public startup contains a private deployment input")
    generated = runner._cell_generator_overrides(_as_the_collectors_own(plan), cell, public_deployment, smoke=smoke)
    exports = []
    for item in generated["K8sConfig"]["extra_env"]:
        name, value = item["name"], item["value"]
        if name in private or name in FPM_KV_WARMUP_DEFAULTS:
            continue
        if name in (FPM_ENGINE_BENCHMARK_OUTPUT_ENV, runner.POWER_WINDOW_REQUIRED_ENV):
            continue
        recorded = saved.get(name)
        if recorded is None or (
            recorded.get("value") != value
            and recorded.get("value_sha256") != hashlib.sha256(value.encode()).hexdigest()
        ):
            raise ValueError(f"public startup {name} disagrees with the frozen generator request")
        exports.append(item)
    return exports


def _write_runtime_environment(
    out_dir: Path, exports: list[dict[str, str]], preflight_command: tuple[str, ...]
) -> None:
    """Write ``collector-runtime-env.sh`` of a cell: what the gate sources before version detection and preflight.

    One export for each entry of ``exports`` whose name is no retired name
    (``selfbench_contract.RETIRED_ENV_NAMES``), and for the port of the metrics endpoint
    (``_METRIC_PORT_ENV``): the identity of the run, the readiness timeout and the public controls of the
    operator. The result file of the cell is not among ``exports`` (``_startup_environment`` leaves it out);
    the gate reads it from ``fpm_env.sh``. The last line is the preflight of the backend as the array
    ``fpm_preflight_command``, which the gate runs in the place of the Dynamo preflight (runtime/fpm_exec.sh):
    not exported, each word quoted, one blank between words.
    """
    from . import runner

    not_written = set(selfbench_contract.RETIRED_ENV_NAMES) - {_METRIC_PORT_ENV}
    lines = ["# Generated Collector deployment environment."]
    for item in exports:
        if item["name"] in not_written:
            continue
        value = item.get("value")
        if not isinstance(value, str):
            raise ValueError(f"Collector startup environment {item['name']} requires a literal string")
        lines.append(f"export {item['name']}={shlex.quote(value)}")
    lines.append(f"fpm_preflight_command=({' '.join(shlex.quote(word) for word in preflight_command)})")
    (out_dir / runner.RUNTIME_ENV_FILENAME).write_text("\n".join(lines) + "\n")


def write_cell_documents(folder: Path, launch: Launch) -> None:
    """Write the request file of a cell and the record of its launch into ``folder``.

    ``request.json`` holds exactly the bytes of ``launch.request_text``, the bytes whose digest a result of
    the attempt echoes. ``launch.json`` holds what the host compares a result with and waits by: the
    arguments of the engine (``engine_argv``), the whole command, the names of the staged files, the
    preflight command, the wait of the gate, the wait of the host and the digest of the request.
    """
    from . import runner

    (folder / REQUEST_FILENAME).write_bytes(launch.request_text.encode("utf-8"))
    runner._atomic_json(
        folder / LAUNCH_FILENAME,
        {
            "engine_argv": list(launch.engine_argv),
            "engine_command": list(launch.spec.engine_command),
            "staged_files": list(launch.staged_files),
            "preflight_command": list(launch.preflight_command),
            "wait_timeout_seconds": launch.spec.wait_timeout_seconds,
            "host_timeout_seconds": launch.host_timeout_seconds,
            "request_sha256": launch.request_sha256,
        },
    )


def staged_files(launch: Launch, folder: Path) -> list[Path]:
    """The files that the backend of a cell stages into the pod, as paths on the host, in the order of
    ``launch.staged_files``.

    The request file is the one in ``folder``, where the render of the cell wrote it; every other name is a
    file of the backend in the runtime folder of the collector. The files that carry a cell of any backend
    into the pod are not among them: the cell loop of the runner names those.
    """
    runtime = Path(__file__).resolve().parent / "runtime"
    return [(folder if name == REQUEST_FILENAME else runtime) / name for name in launch.staged_files]


def render_cell(
    plan: FPMCollectionPlan,
    cell: FPMCell,
    out_dir: Path,
    *,
    request: dict[str, Any],
    entries: OperatorEntries,
    smoke: bool = False,
    resolve_environment: bool = True,
    system_spec: dict[str, Any] | None = None,
    worker_environment: dict[str, str] | None = None,
) -> Launch:
    """Write the folder of one cell of a registry backend into ``out_dir`` and return its launch.

    ``request`` is the request document of the attempt (``build_request``) and ``entries`` what
    ``operator_entries`` returned for the cell: the render works from the deployment inputs it holds and
    never asks the rule itself. The backend makes the launch of the cell from the request alone
    (``Backend.render``), and the Generator's FPM target writes ``k8s_deploy.yaml``, ``fpm_env.sh`` and
    ``run.sh`` from that launch and from the deployment of the backend. The other arguments are those of the
    render of a cell outside the registry (runner.py ``_render_cell``): without ``resolve_environment`` a
    private entry of the inputs stands as a placeholder and no value of the caller is needed;
    ``worker_environment`` receives the private entries with their values; ``system_spec`` is the hardware
    of the system.

    The steps keep what that render protects. The deployment inputs are refused by the backend before
    anything is written. The collector derives the overrides of the cell as those of a vLLM cell, and the
    render takes out of them the argument list, which the request stands for, and four entries of the
    environment. Three are retired names that the pod does not read: the two warm-up defaults
    (config.py ``FPM_KV_WARMUP_DEFAULTS``) and the result file of the cell
    (``aisim.fpm_contract.FPM_ENGINE_BENCHMARK_OUTPUT_ENV``). So neither ``run.sh`` nor the frozen request
    of the Generator names the result file; the request and ``fpm_env.sh`` do, with the one path of the
    launch. The fourth is the mark the collector sets for every cell of a plan that measures power, a smoke
    start included (runner.py ``POWER_WINDOW_REQUIRED_ENV``): the backend is told of it
    (``Infrastructure.power_required``) and decides what its pod is given. The request must hold what the
    argument list gives and the path of that entry, which is read
    before the entry is taken out (``_hold_request_to_cell``). A private entry reaches no file: it
    is taken out before the Generator is called, and the ``run.sh`` the Generator wrote must not overwrite
    it. ``generator-request.json`` holds what the Generator was sent, with a digest reference for each
    private entry. The environment of the gate is derived again from that file alone
    (``_startup_environment``) and written by ``_write_runtime_environment``. The request file and the
    record of the launch are written last (``write_cell_documents``).

    Raises ``ValueError`` for a plan outside the registry and with every refusal of those steps.
    """
    from aisim.fpm_contract import FPM_ENGINE_BENCHMARK_OUTPUT_ENV, FPM_RUN_SCRIPT_FILENAME, FpmLayout
    from aisim.generator.api import generate_from_request
    from aisim.generator.naive import build_naive_generator_params
    from aisim.generator.request import from_legacy_params

    from . import runner
    from .config import FPM_KV_WARMUP_DEFAULTS, archive_generator_overrides, resolve_archived_generator_overrides

    backend = plan_backend(plan)
    if backend is None:
        raise ValueError(
            f"a cell is rendered from its request for a backend of the self-benchmark registry, not {plan.backend!r}"
        )
    generator_overrides = entries.generator_overrides
    backend.check_deployment(plan, cell, generator_overrides)

    archive = archive_generator_overrides(generator_overrides)
    references = {item["name"]: item for item in archive["K8sConfig"]["extra_env"] if "value_from_env" in item}
    rendering = (
        resolve_archived_generator_overrides(generator_overrides)
        if resolve_environment
        else _placeholder_base(generator_overrides)
    )
    overrides = runner._cell_generator_overrides(_as_the_collectors_own(plan), cell, rendering, smoke=smoke)
    arguments = overrides["params"]["agg"]["extra_cli_args"]
    # The Generator's FPM target takes no argument list beside a declared launch: the command of the launch is
    # the whole command.
    overrides["params"]["agg"]["extra_cli_args"] = []
    _hold_request_to_cell(backend, plan, cell, request, overrides, arguments)
    # Three entries are the collector's own here, and the Generator is sent none of them. The two warm-up
    # defaults: an on word of the operator under either name is taken into the request and out of the
    # deployment inputs, or left in them where the backend does not take it, and every other word is refused
    # (``operator_entries``), so the two names here are the collector's own.
    # The result file of the cell: the request and the launch carry its path, which
    # ``_hold_request_to_cell`` has read from the entry above, and ``operator_entries`` refuses an entry of
    # the operator under its name before the settings of the cell are derived. The mark of a plan that
    # measures power is the collector's own as well, which refuses an entry under its name: the render of the
    # backend is told that the plan measures power, and the pod gets what the backend's launch gives it.
    power_mark = runner.POWER_WINDOW_REQUIRED_ENV
    power_required = any(item["name"] == power_mark for item in overrides["K8sConfig"]["extra_env"])
    not_sent = {*FPM_KV_WARMUP_DEFAULTS, FPM_ENGINE_BENCHMARK_OUTPUT_ENV, power_mark}
    environment = [item for item in overrides["K8sConfig"]["extra_env"] if item["name"] not in not_sent]
    # Private entries are omitted before generating any Pod, script or staged file. Their values are kept
    # solely for the worker process.
    empty = (
        {item["name"] for item in environment if item["name"] in references and item.get("value") == ""}
        if resolve_environment
        else set()
    )
    if worker_environment is not None and resolve_environment:
        worker_environment.update({item["name"]: item["value"] for item in environment if item["name"] in references})
    overrides["K8sConfig"]["extra_env"] = [item for item in environment if item["name"] not in references]
    # A Dynamo release is provenance and no input of the deployment of the backend.
    overrides.pop("generator_dynamo_version", None)
    if system_spec is None:
        system_spec = getattr(plan, "system_spec", None)
    if system_spec is None and getattr(plan, "fpm_profile", None) is None:
        system_spec = runner._profile_free_system_spec(plan.system)

    topology = cell.topology
    layout = FpmLayout(
        tp=topology.tp,
        pp=topology.pp,
        dp=topology.dp,
        cp=topology.cp,
        moe_tp=topology.moe_tp,
        moe_ep=topology.moe_ep,
        nodes=_NODES,
    )
    executor = getattr(plan.options, "executor", "kubernetes")
    launch = backend.render(
        request,
        Infrastructure(
            staging_dir=runner.REMOTE_WORKDIR, layout=layout, executor=executor, power_required=power_required
        ),
    )
    # A backend of the registry writes results of the contract, and the gate reads them with the contract
    # module for a cell that declares the result version of the contract alone (runtime/fpm_exec.sh
    # ``check_result_files``). Beside another version the files would go to the gate's own program, which
    # cannot read them, so such a launch is refused before a file of the cell is written.
    declared = tuple(launch.spec.result_schema_versions)
    if declared != (selfbench_contract.RESULT_SCHEMA_VERSION,):
        raise ValueError(
            f"cell {cell.cell_id}: the launch of the backend {backend.name} declares the result versions "
            f"{', '.join(str(version) for version in declared)}; a backend of the registry declares version "
            f"{selfbench_contract.RESULT_SCHEMA_VERSION} alone"
        )

    # The Generator places the cell as the deployment of the backend that hosts it, with the engine limits
    # left to the image, and writes the command of the launch into ``run.sh`` token for token. A layout on
    # more than one node is refused there.
    #
    # Deviation note (the hardware environment of the Generator's render is kept), for an SGLang cell.
    # What differs: ``run.sh`` holds the environment the Generator renders for the hardware of the cell, for
    # example NCCL_CUMEM_ENABLE=1 on Hopper systems (src/aisim/generator/facts/hardware.yaml). SGLang chooses
    # that variable by itself only when it is unset, and then writes 0 unless symmetric memory is on
    # (python/sglang/srt/entrypoints/engine.py ``_set_envs_and_config``), so the cell runs with the
    # Generator's value where a plain SGLang start has SGLang's own. AISim's generated SGLang serving
    # deployment gets the same variables from the same hardware facts
    # (src/aisim/generator/builders/k8s_builder.py), so against that deployment the cell does not differ.
    # Direction of the error: not known against a plain SGLang start.
    # How to retire it: nothing to retire while the Generator gives its SGLang workers these variables.
    params = build_naive_generator_params(
        model_name=plan.model_path,
        total_gpus=topology.total_gpus,
        system_name=plan.system,
        backend_name=launch.spec.backend,
        mode="agg",
        generator_overrides=overrides,
        preserve_engine_limits=True,
        # Model metadata comes from the config the plan resolved, never from resolving the model path again.
        model_config=plan.capability.model_config.parsed_payload(),
        system_spec=system_spec,
    )
    generator_request = from_legacy_params(params, launch.spec.backend)
    generator_request = dataclasses.replace(
        generator_request,
        emit=dataclasses.replace(
            generator_request.emit, deployment_target="fpm", output_dir=str(out_dir), fpm_launch=launch.spec
        ),
        backend=dataclasses.replace(
            generator_request.backend, generated_config_version=overrides.get("generated_config_version")
        ),
    )
    errors = generator_request.validate()
    if errors:
        raise ValueError(f"invalid GeneratorRequest for {cell.cell_id}: {errors}")
    generate_from_request(generator_request, output_dir=str(out_dir))
    runner._reject_shadowed_worker_environment((out_dir / FPM_RUN_SCRIPT_FILENAME).read_text(), set(references), empty)

    # The archive adds the two warm-up defaults again; the frozen request holds what the Generator was sent.
    archived = archive_generator_overrides(params)
    frozen = [item for item in archived["K8sConfig"]["extra_env"] if item["name"] not in FPM_KV_WARMUP_DEFAULTS]
    if references:
        # A private entry stands in its place among the entries, as its reference.
        by_name = {item["name"]: item for item in frozen}
        by_name.update(references)
        ordered = [by_name.pop(item["name"]) for item in environment]
        frozen = [*ordered, *by_name.values()]
    archived["K8sConfig"]["extra_env"] = frozen
    runner._atomic_json(out_dir / "generator-request.json", archived)
    startup = _startup_environment(
        plan,
        cell,
        out_dir,
        expected_environment=frozen,
        declared={item["name"] for item in archive["K8sConfig"]["extra_env"]},
        private=set(references),
        smoke=smoke,
    )
    _write_runtime_environment(out_dir, startup, launch.preflight_command)
    write_cell_documents(out_dir, launch)
    return launch


# ---------------------------------------------------------------------------------------------------------------
# Validation of a collected cell
# ---------------------------------------------------------------------------------------------------------------

# The texts of the refusals below and of the evidence check of a backend (``Backend.validate_evidence``), by
# the name ``refusal`` takes.
_REFUSALS = {
    # The files of the cell folder.
    "no_result": (
        "integrated runtime emitted no benchmark results for {cell_id}: no pod folder of {raw_root} holds the "
        "result file {name}"
    ),
    "no_collected_result": (
        "FPM cell {cell_id} left no result file: none of {names} was collected from {pods}; what the pods left "
        "is kept in {raw_root}"
    ),
    "unreadable": "{path} cannot be read as a result file: {error}",
    "earlier_shape": (
        "{path} is not a result of the self-benchmark contract: it names the schema {schema!r} and the schema "
        "version {version!r}, and a result names {expected_schema!r} and {expected_version}. A rank file of "
        "another shape is what an earlier collector left of a cell, and it is not read here: collect the cell "
        "again in another output directory"
    ),
    "missing_document": "{path} is missing: the render of a cell writes it beside the raw folder of the cell",
    "unreadable_document": "{path} cannot be read: {error}",
    "launch_request": (
        "{launch} records the request digest {recorded!r}, and the bytes of {request} have {digest!r}: the two "
        "files are not of one render"
    ),
    "several_pods": (
        "the result files of cell {cell_id} lie in more than one pod folder of {raw_root}: {pods}; a cell of "
        "this backend runs on one node"
    ),
    "missing_rank": "{path} is missing: cell {cell_id} has {ranks} attention-DP ranks, and each writes a rank file",
    "stray_rank": "{path} is a rank file beyond the {ranks} attention-DP ranks of cell {cell_id}",
    "missing_merged": "{path} is missing: a complete run writes its merged file after its rank files",
    # What a result says of itself.
    "not_complete": (
        "invalid native terminal result envelope: {path}: status {status!r}, valid {valid!r}, errors {errors!r}"
    ),
    "skipped": "native result skipped work: {path}",
    "contract": "the result files of cell {cell_id} in {folder} are refused: {error}",
    "rank_of_file": "{path} holds the result of rank {found!r}, and its name is that of rank {expected}",
    # The evidence of a backend: its text is one of those below.
    "evidence": "the result files of cell {cell_id} in {folder} are not those of its launch: {error}",
    "execution_identity": (
        "the cell has an FPM execution identity, and a cell of this backend has no audited execution mode"
    ),
    "echo": ("rank result {rank}: the request it echoes is not the request of {request_file}; they differ in {fields}"),
    "request_digest": (
        "rank result {rank}: run.request_sha256 is {found!r}, and the bytes of {request_file} have {expected!r}"
    ),
    "argv": (
        "rank result {rank}: engine.argv is {found!r}, and the launch was rendered with {expected!r}: the "
        "engine was not started with the arguments of {launch_file}"
    ),
    "cell_id": "the request is that of cell {found!r}, and the cell is {expected!r}",
    "plan": "the request is that of plan {found!r}, and the plan is {expected!r}",
    "attempt": "the request is that of attempt {found!r}, and the attempt is {expected!r}",
    "phases": "the request measures {found}, and the cell is a {expected} cell",
    "layout": "the request has the layout {found}, and the cell has {expected}",
    "kv_label": "the request has the KV-cache label {found!r}, and the cell has {expected!r}",
    "release": (
        "rank result {rank}: engine.version is {found!r}, and the Collector provenance records {expected!r} as "
        "the installed release"
    ),
    "metric": "rank result {rank}: protocol.timing.metric is {found!r}, and the rows of a cell publish {expected!r}",
    "power_window": "the power windows of cell {cell_id} in {folder} are refused: {error}",
    "no_power_window": (
        "the plan measures power, and measurement.power_window_seconds of the request is null: the cell "
        "measured no power window"
    ),
    "measured_seconds": (
        "rank result {rank}: run.measured_seconds is {found!r}, and the largest rank time of each point sums to "
        "{expected!r}"
    ),
    "expert_layers": (
        "the plan is that of a model with expert layers, and target.model.has_expert_layers of the request is {found!r}"
    ),
    "points_source": (
        "the cell did not measure the points of its plan: the plan names {expected}, and workload.points of "
        "the request has the source {found_source!r} and the digest {found_digest!r}"
    ),
    "points_manifest": "manifest validation requires the frozen points, not only their digest",
    "points_coordinates": (
        "the measured points differ from the {phase} points of the frozen manifest (batch_size, "
        "total_prefill_tokens, total_kv_read_tokens): missing {missing}, unexpected {unexpected}"
    ),
    "limits_restated": (
        "rank result {rank}: the engine block of the result states a limit of the rank with two values: {differences}"
    ),
    "prompt_above_context": (
        "rank result {rank}: engine.native.limits.max_req_input_len of the result is {found}, which is not below "
        "engine.limits.context_length, {context}"
    ),
    "random_state": (
        "the recurrent state of the model was filled at random in this run, and no table holds rows of such a run"
    ),
    "planning_restated": (
        "rank result {rank}: engine.native.planning of the result, from which its grid was planned, contradicts the "
        "engine block: {differences}"
    ),
    "warm_up": (
        "rank result {rank}: engine.native.planning.warmup of the result is none of a run of the launcher: {problem}"
    ),
    "unplanned_context": (
        "rank result {rank}: the decode points with benchmark_id {points} say that their cached context was computed, "
        "and the warm-up that the run planned does not reach them"
    ),
    "no_planning": (
        "rank result {rank}: engine.native.planning of the result is null, so nothing says what its grid was planned "
        "from"
    ),
    "rank_end": (
        "rank result {rank}: the status of the GPU times of the data-parallel rank {dp_rank} at the end of its run is "
        "{status!r}"
    ),
    "step_records": "the step records of the results are not those of a run of the cell: {error}",
    "decode_context": (
        "a decode cell of the strategy {strategy} is published with a computed decode context, and the run resolved "
        "it to {found!r} (reason: {reason!r})"
    ),
    # The points of a result against the grid rules of the backend: its text is one of those below.
    "grid": "the result files of cell {cell_id} in {folder} do not hold the points of their grid: {error}",
    "grid_request": (
        "rank result {rank}: grid.inputs of the result is not what the request of the cell and "
        "engine.native.limits of the result give: they differ in {keys}"
    ),
    "grid_request_inputs": (
        "rank result {rank}: no grid inputs follow from the request of the cell and engine.native.limits of the "
        "result: {error}"
    ),
    "grid_planning": (
        "rank result {rank}: grid.inputs of the result is not what the request of the cell and "
        "engine.native.planning of the result give: they differ in {keys}"
    ),
    "grid_planning_inputs": (
        "rank result {rank}: no grid inputs follow from the request of the cell and engine.native.planning of the "
        "result: {error}"
    ),
    "grid_inputs": (
        "rank result {rank}: the grid rules {rules!r} version {version!r} plan no grid from grid.inputs of the "
        "result: {error}"
    ),
    "grid_rerun": (
        "rank result {rank}: grid.{key} is {found!r}, and the grid rules {rules!r} version {version!r} give "
        "{expected!r} for grid.inputs of the result"
    ),
    "grid_points": (
        "rank result {rank}: results[] does not hold the points that the grid rules {rules!r} version "
        "{version!r} plan from grid.inputs of the result: {problem}"
    ),
}

# How many differing fields a refusal names of a request echo that is not the request of the cell.
_SHOWN_FIELDS = 5
# The keys of the ``grid`` block of a result that the grid rules of a backend give again for the inputs of the
# block. The block also names its rule set, which the contract validator holds to the rules of the backend, and
# its inputs.
_GRID_KEYS = ("digest", "source", "expected_points", "missing_phases", "excluded")

# The word of ``NativePointMeasurement.kv_seed_regime`` for the state of a row, by the phase of its point.
# These are the words Dynamo's vLLM producer writes for the stamp that the contract ties to each state
# (native_artifact.py ``_validate_seed_regime``; ``selfbench_contract.STATE_STAMPS``).
_SEED_REGIMES = {
    (selfbench_contract.PHASE_PREFILL, selfbench_contract.STATE_REAL): "real_prefix",
    (selfbench_contract.PHASE_PREFILL, selfbench_contract.STATE_SYNTHETIC): "fake_prefix",
    (selfbench_contract.PHASE_DECODE, selfbench_contract.STATE_REAL): "real_kv",
    (selfbench_contract.PHASE_DECODE, selfbench_contract.STATE_SYNTHETIC): "fake_fallback",
}
_SEED_REGIME_NOT_APPLICABLE = "not_applicable"
# How a ``state_method`` starts that names the reason for which no cached state was prepared. The publication knows
# such a word as a seed regime of its own (database.py ``aggregate_cell``).
_SKIPPED_STATE = "skip:"


def _seed_regime(row: Mapping[str, Any]) -> str:
    """The word of ``NativePointMeasurement.kv_seed_regime`` for one row of a result."""
    method = row["state_method"]
    if method is not None and method.startswith(_SKIPPED_STATE):
        return method
    return _SEED_REGIMES.get((row["point"]["point_type"], row["state"]), _SEED_REGIME_NOT_APPLICABLE)


def refusal(name: str, /, **values: Any) -> str:
    """The text of one refusal of the validation of a collected cell.

    ``name`` is a key of ``_REFUSALS`` and ``values`` are what its text names; ``name`` is taken by position
    alone, so a text may name a value ``name`` of its own. Every refusal of
    ``validate_collection`` and ``require_results`` and of the evidence check of a backend is worded here, so
    two refusals of one cause have one text. ``validate_collection`` puts an evidence refusal into the text
    ``evidence``, a refusal of the contract validator into the text ``contract`` and a refusal of the points
    of a result (``hold_grid``) into the text ``grid``.
    """
    text = _REFUSALS.get(name)
    if text is None:
        raise ValueError(f"no refusal of the validation of a collected cell is named {name!r}")
    return text.format(**values)


def _pod_folders(raw_root: Path) -> list[Path]:
    """The folders of the collected pods: the folders directly under ``raw_root``, where both runners put what
    they collect of a pod (runner.py and slurm.py ``collect``)."""
    if not raw_root.is_dir():
        return []
    return sorted(path for path in raw_root.iterdir() if path.is_dir())


def _result_names(output_path: str, ranks: int) -> tuple[list[str], str]:
    """The names of the rank files of a cell of ``ranks`` ranks and of its merged file, without a folder.

    ``output_path`` is ``run.output_path`` of the request of the cell. A collected pod folder holds the
    files of the results folder of the pod under their own names, so only the last part of each path of
    ``selfbench_contract.result_paths`` is read here.
    """
    named = selfbench_contract.result_paths(output_path, ranks)
    return [PurePosixPath(path).name for path in named["rank_paths"]], PurePosixPath(named["merged_path"]).name


def _read_request_file(folder: Path) -> dict[str, Any]:
    """``selfbench_contract.parse_request`` of the request file of a cell folder.

    A folder without the file and a file that is no request raise ``ValueError`` with the path of the file.
    """
    path = folder / REQUEST_FILENAME
    if not path.is_file():
        raise ValueError(refusal("missing_document", path=path))
    try:
        return selfbench_contract.parse_request(path.read_bytes())
    except ValueError as error:
        raise ValueError(refusal("unreadable_document", path=path, error=error)) from error


def _read_launch_file(folder: Path) -> tuple[tuple[str, ...], str]:
    """The arguments of the engine and the digest of the request in the record of the launch of a cell folder
    (``write_cell_documents``). A folder without the file and a file that holds neither raise ``ValueError``
    with the path of the file."""
    path = folder / LAUNCH_FILENAME
    if not path.is_file():
        raise ValueError(refusal("missing_document", path=path))
    try:
        record = selfbench_contract.load_json(path.read_bytes().decode("utf-8"))
    except ValueError as error:
        raise ValueError(refusal("unreadable_document", path=path, error=error)) from error
    argv = record.get("engine_argv") if isinstance(record, dict) else None
    digest = record.get("request_sha256") if isinstance(record, dict) else None
    if not isinstance(argv, list) or not all(isinstance(word, str) for word in argv) or not isinstance(digest, str):
        problem = "it must hold engine_argv as a list of text and request_sha256 as text"
        raise ValueError(refusal("unreadable_document", path=path, error=problem))
    return tuple(argv), digest


def _read_result_file(path: Path) -> tuple[dict[str, Any], bytes]:
    """The JSON object of a result file and the bytes it was parsed from, which are read once.

    Bytes that are not UTF-8, text that is not JSON (``selfbench_contract.load_json``) and a document that is
    no object raise ``ValueError`` with the path of the file.
    """
    data = path.read_bytes()
    try:
        payload = selfbench_contract.load_json(data.decode("utf-8"))
    except ValueError as error:
        raise ValueError(refusal("unreadable", path=path, error=error)) from error
    if not isinstance(payload, dict):
        raise ValueError(refusal("unreadable", path=path, error="the top-level JSON value must be an object"))
    return payload, data


def require_results(cell: FPMCell, cell_dir: Path, raw_root: Path, pods: Sequence[str]) -> None:
    """Raise ``RuntimeError`` unless a result file of ``cell`` was collected from one of ``pods``.

    The check the cell loop makes after it has collected the pods of a cell of a registry backend, in the
    place of the one both runners make by the pattern of the result names (runner.py and slurm.py
    ``collect``, switched off there by ``require_benchmark=False``). A pattern also finds a file of another
    kind in the results folder whose name fits it, such as a dataset named ``benchmark_x.json``. The files
    are asked for here by the names that the request of the cell gives its ranks
    (``selfbench_contract.result_paths``): one of them must lie in the folder of a pod under ``raw_root``
    and hold something. ``cell_dir`` is the folder whose request file names them. What the files hold is
    left to ``validate_collection``.

    The text of the error names the ``raw`` folder of ``cell_dir``, where the collected files of a cell are
    kept, and not ``raw_root``: with a private delivery the runner collects into a folder of that delivery,
    which does not outlive the attempt.
    """
    output_path = _read_request_file(cell_dir)["request"]["run"]["output_path"]
    names, _merged = _result_names(output_path, cell.topology.dp)
    for pod in pods:
        for name in names:
            path = raw_root / pod / name
            if path.is_file() and path.stat().st_size > 0:
                return
    raise RuntimeError(
        refusal("no_collected_result", cell_id=cell.cell_id, names=names, pods=list(pods), raw_root=cell_dir / "raw")
    )


def _is_seconds(value: Any) -> bool:
    return type(value) in (int, float) and value >= 0


def timing_summary(cell: FPMCell, raw_root: Path) -> dict[str, int | float]:
    """The timing of the ranks of a collected cell of a registry backend, for its record in the checkpoint.

    The three keys that runner.py ``_runtime_timing_summary`` gives a cell outside the registry: the number
    of rank files, and the largest ``run.elapsed_seconds`` and the largest ``run.measured_seconds`` among
    them. The rank files are opened by the names that the request of the cell folder gives them, in every
    pod folder under ``raw_root``, so the merged file and a file of another kind are never read. A rank file
    without the two times is left out, and a folder without a request file or without a rank file gives an
    empty summary. A request file that is no request and a rank file that holds no JSON object raise
    ``ValueError``, and a file that cannot be opened raises ``OSError``.
    """
    folder = raw_root.parent
    if not (folder / REQUEST_FILENAME).is_file():
        return {}
    output_path = _read_request_file(folder)["request"]["run"]["output_path"]
    names, _merged = _result_names(output_path, cell.topology.dp)
    timings = []
    for pod in _pod_folders(raw_root):
        for name in names:
            path = pod / name
            if not path.is_file():
                continue
            run = _read_result_file(path)[0].get("run")
            if not isinstance(run, dict):
                continue
            elapsed, measured = run.get("elapsed_seconds"), run.get("measured_seconds")
            if _is_seconds(elapsed) and _is_seconds(measured):
                timings.append((float(elapsed), float(measured)))
    if not timings:
        return {}
    return {
        "runtime_rank_count": len(timings),
        "benchmark_elapsed_seconds": max(elapsed for elapsed, _measured in timings),
        "measured_iteration_seconds": max(measured for _elapsed, measured in timings),
    }


def _assigned_names(script: str) -> set[str]:
    """The retired names that a line of the shell text ``script`` assigns, with or without ``export``."""
    return {
        name
        for name in selfbench_contract.RETIRED_ENV_NAMES
        if re.search(rf"^\s*(export\s+)?{re.escape(name)}=", script, flags=re.MULTILINE)
    }


def environment_summary(cell: FPMCell, raw_root: Path, generator_overrides: Any) -> dict[str, list[str]]:
    """The retired names that reached the pod of a collected cell from outside the inputs of its plan, for its
    record.

    The result of every rank names the retired variables that were set in its pod
    (``environment.retired_set``, ``selfbench_contract.environment_record``); the pod entry point reads none
    of them. The rank files are opened as ``timing_summary`` opens them: by the names that the request of
    the cell folder gives them, in every pod folder under ``raw_root``. Of the names they report, two kinds are
    left out. Those that ``run.sh`` of the cell folder assigns (``_assigned_names``): the cell folder itself
    gives the pod these. And those that ``K8sConfig.extra_env`` of ``generator_overrides``, the deployment
    inputs of the campaign, holds an entry for, whatever the entry is for the cell and however it reaches the
    pod: such an entry is read with the plan or at its cell (``check_plan_entries``, ``operator_entries``),
    and one without an effect is named there. The cell loop hands the inputs in their archived form
    (config.py ``archive_generator_overrides``), which holds an entry for each of the two state switches
    whether or not one was written (``with_kv_warmup_defaults``), so the record of a cell is the same for
    the inputs as written and for their archive. What is left reached the pod from outside those inputs:
    from the image, or on Slurm from the environment of the collector.

    Returns the names that are left, sorted, under the key ``retired_names_reported``. The mapping is empty
    when no name is left and when the cell folder holds no request file or no ``run.sh``. A request file
    that is no request and a rank file that holds no JSON object raise ``ValueError``, and a file that cannot
    be opened raises ``OSError``.
    """
    from aisim.fpm_contract import FPM_RUN_SCRIPT_FILENAME

    folder = raw_root.parent
    script = folder / FPM_RUN_SCRIPT_FILENAME
    if not (folder / REQUEST_FILENAME).is_file() or not script.is_file():
        return {}
    output_path = _read_request_file(folder)["request"]["run"]["output_path"]
    names, _merged = _result_names(output_path, cell.topology.dp)
    retired = set(selfbench_contract.RETIRED_ENV_NAMES)
    reported: set[str] = set()
    for pod in _pod_folders(raw_root):
        for name in names:
            path = pod / name
            if not path.is_file():
                continue
            environment = _read_result_file(path)[0].get("environment")
            held = environment.get("retired_set") if isinstance(environment, dict) else None
            if isinstance(held, list):
                # Only a retired name is taken from a file, so the record holds nothing else that a file says.
                reported.update(item for item in held if isinstance(item, str) and item in retired)
    left_out = _assigned_names(script.read_text(encoding="utf-8"))
    left_out.update(_entry_names(_block(generator_overrides, "K8sConfig").get("extra_env")))
    left = sorted(reported - left_out)
    return {"retired_names_reported": left} if left else {}


def _differing_fields(left: Any, right: Any, path: str = "") -> list[str]:
    """The fields in which two request documents differ, by their dotted names, in sorted order.

    Two values are the same when their JSON text is, so 1 and 1.0 differ, as they do in the text of a
    request file (``selfbench_contract.request_text``). A block that only one document has is one field.
    """
    if isinstance(left, dict) and isinstance(right, dict):
        fields: list[str] = []
        for key in sorted(set(left) | set(right)):
            name = f"{path}.{key}" if path else str(key)
            if key not in left or key not in right:
                fields.append(name)
            else:
                fields.extend(_differing_fields(left[key], right[key], name))
        return fields
    same = json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)
    return [] if same else [path or "the whole document"]


def hold_evidence(evidence: CellEvidence, cell: FPMCell) -> None:
    """Refuse the results of a collected cell that are not those of the request and the launch of the cell.

    This is what a cell of every backend is held to, before the evidence check of its backend
    (``Backend.validate_evidence``). ``evidence`` holds rank results that the contract validator accepted
    with the rules of the backend, so every result agrees with the request it echoes. What is held, in this
    order, each with a text of ``refusal``:

    - Every rank result echoes the request file of the cell folder, and its ``run.request_sha256`` is the
      digest of the bytes of that file.
    - ``engine.argv`` of every rank result is the argument list in the record of the launch. Nothing else
      holds an argument of the engine that no fact rule of the backend reads.
    - The request is that of the cell, and that of the plan and of the attempt where the caller names them.
    - The request measures the phase of the cell, in the layout of the cell and under its KV-cache label.
      The rows of the cell are published under the cell's own layout and label.
    - ``engine.version`` of every rank result is the release that the provenance file of the pod records
      as installed.

    A result that is refused raises ``ValueError``; ``validate_collection`` puts its text into the text
    ``evidence``.
    """
    from .config import PARALLEL_AXES

    staged = evidence.request
    for rank, result in enumerate(evidence.rank_results):
        differing = _differing_fields(result["request"], staged)
        if differing:
            fields = ", ".join(differing[:_SHOWN_FIELDS]) + (" and more" if len(differing) > _SHOWN_FIELDS else "")
            raise ValueError(refusal("echo", rank=rank, request_file=REQUEST_FILENAME, fields=fields))
        found = result["run"]["request_sha256"]
        if found != evidence.request_sha256:
            raise ValueError(
                refusal(
                    "request_digest",
                    rank=rank,
                    found=found,
                    request_file=REQUEST_FILENAME,
                    expected=evidence.request_sha256,
                )
            )
    rendered = list(evidence.engine_argv)
    for rank, result in enumerate(evidence.rank_results):
        if result["engine"]["argv"] != rendered:
            raise ValueError(
                refusal(
                    "argv", rank=rank, found=result["engine"]["argv"], expected=rendered, launch_file=LAUNCH_FILENAME
                )
            )

    request = selfbench_contract.read_request(staged)
    run = request["run"]
    identity = (
        ("cell_id", run["cell_id"], cell.cell_id),
        ("plan", run["plan_sha256"], evidence.plan_sha256),
        ("attempt", run["attempt_id"], evidence.attempt_id),
    )
    for name, found, expected in identity:
        if expected is not None and found != expected:
            raise ValueError(refusal(name, found=found, expected=expected))
    phases = request["workload"]["phases"]
    if phases != [cell.workload_kind]:
        raise ValueError(refusal("phases", found=" and ".join(phases), expected=cell.workload_kind))
    layout = {axis: request["target"]["layout"][axis] for axis in PARALLEL_AXES}
    of_the_cell = {axis: getattr(cell.topology, axis) for axis in PARALLEL_AXES}
    if layout != of_the_cell:
        raise ValueError(refusal("layout", found=layout, expected=of_the_cell))
    if request["engine"]["kv_cache_dtype"] != cell.kv_cache_dtype:
        raise ValueError(refusal("kv_label", found=request["engine"]["kv_cache_dtype"], expected=cell.kv_cache_dtype))

    for rank, result in enumerate(evidence.rank_results):
        if result["engine"]["version"] != evidence.runtime_version:
            raise ValueError(
                refusal("release", rank=rank, found=result["engine"]["version"], expected=evidence.runtime_version)
            )


def hold_measured_seconds(rank_results: Sequence[Mapping[str, Any]]) -> None:
    """Refuse results whose ``run.measured_seconds`` is not what the pod writes there (runtime/selfbench_artifact.py
    ``build_rank_result``): the sum over the points, in the order of the rows, of the largest wall time that any rank
    took for the point, on either clock.

    The contract validator holds the number only to be at most the elapsed time. The tolerance is that of the same
    check on a rank artifact outside the registry (native_artifact.py ``validate_native_collection``).
    """
    wall_time = selfbench_contract.METRIC_WALL_TIME
    summed = 0.0
    for index in range(len(rank_results[0]["results"])):
        summed += max(result["results"][index]["fpms"][0][wall_time] for result in rank_results)
    for rank, result in enumerate(rank_results):
        measured = result["run"]["measured_seconds"]
        if not math.isclose(measured, summed, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(refusal("measured_seconds", rank=rank, found=measured, expected=summed))


def _coordinates(points: Any, measured_context: Callable[[int, int], int] | None = None) -> Counter:
    """How often each coordinate (batch size, new tokens, cached tokens) is among ``points``.

    ``points`` are the entries of one phase of a points file or the points of a result. A decode entry of a points file
    may name no new tokens, which a decode point of a result has as 0. ``measured_context`` gives for the batch size and
    the cached tokens of a decode entry those that its step measures. What is no list of entries counts as no point.
    """
    counted: Counter = Counter()
    for entry in points if isinstance(points, list) else []:
        if not isinstance(entry, dict):
            continue
        batch_size, cached = entry.get("batch_size"), entry.get("total_kv_read_tokens")
        new = entry.get("total_prefill_tokens", 0)
        if measured_context is not None and new == 0:
            cached = measured_context(batch_size, cached)
        counted[(batch_size, new, cached)] += 1
    return counted


def hold_points(
    evidence: CellEvidence, cell: FPMCell, *, measured_context: Callable[[int, int], int] | None = None
) -> None:
    """Refuse results whose points are not those of the plan (``native_artifact.plan_points_source``), where the caller
    names them: the generated grid, or the points file by its digest.

    For a points file the measured coordinates are also counted against those of the frozen file for the phase of the
    cell. A matching digest alone does not say which points ran, and the order of the rows is that of the run, so the
    coordinates are counted and not compared in order. ``measured_context`` is for a backend whose decode step
    measures other cached tokens than a file may name: it gives the cached tokens of the result for the batch size and
    the cached tokens of the file.
    """
    expected = evidence.points
    if expected is None:
        return
    manifest = selfbench_contract.POINTS_MANIFEST
    points = selfbench_contract.read_request(evidence.request)["workload"]["points"]
    if expected.source == manifest:
        wanted = f"the points file with the digest {expected.sha256!r}"
        matches = points["source"] == manifest and points["sha256"] == expected.sha256
    else:
        wanted = "the generated grid"
        matches = expected.source == points["source"] == selfbench_contract.POINTS_GENERATED
    if not matches:
        raise ValueError(
            refusal("points_source", expected=wanted, found_source=points["source"], found_digest=points["sha256"])
        )
    if expected.source != manifest:
        return
    if not isinstance(expected.manifest, dict):
        raise ValueError(refusal("points_manifest"))
    frozen = _coordinates(expected.manifest.get(cell.workload_kind), measured_context)
    found = _coordinates([row["point"] for row in evidence.rank_results[0]["results"]])
    if found != frozen:
        raise ValueError(
            refusal(
                "points_coordinates",
                phase=cell.workload_kind,
                missing=dict(frozen - found),
                unexpected=dict(found - frozen),
            )
        )


def differing_keys(found: Any, expected: Mapping[str, Any]) -> list[str]:
    """The keys in which ``found`` is not the mapping ``expected``, their values compared as JSON text.

    The keys of ``expected`` come first, in its order, and then those that ``found`` alone has. A key that
    one of the two lacks differs, and what is no mapping differs in every key of ``expected``.
    """
    if not isinstance(found, Mapping):
        return list(expected)
    differing = [
        key
        for key in expected
        if key not in found or json.dumps(found[key], sort_keys=True) != json.dumps(expected[key], sort_keys=True)
    ]
    return differing + sorted(str(key) for key in found if key not in expected)


def _planned_text(point: Mapping[str, Any]) -> str:
    """The JSON text of what the grid rules plan of a point: the point without the stamps of its cached state."""
    reasons = [reason for reason in point["sample_reasons"] if reason not in selfbench_contract.STATE_STAMPS]
    return json.dumps({**point, "sample_reasons": reasons}, sort_keys=True)


def hold_grid(rules: BackendRules, rank_results: Sequence[Mapping[str, Any]]) -> None:
    """Refuse rank results whose points are not those that the grid rules plan from the inputs they record.

    The pod plans the points of a run with the grid function of the rules of its backend and records the
    inputs of that call as ``grid.inputs`` (``selfbench_contract.BackendRules.grid``). The function is pure,
    so the host runs it again on those inputs, for every rank result. What is held, in this order, each with
    a text of ``refusal``:

    - The function plans a grid from the inputs. Whatever it raises refuses the result: the inputs are
      what a file says, and the class of an error of this validation says what a resume does with the cell.
    - The digest, the source, the number of points, the phases without a point and the regions left out
      that the function gives are those of the ``grid`` block, compared as JSON text.
    - Every row of ``results[]`` holds the planned point of its id, as JSON text, no id stands in two
      rows, and no planned point is without a row. The order of the rows is not held: it is that of the run.
      Neither are the stamps of the cached state of a point (``selfbench_contract.STATE_STAMPS`` among its
      ``sample_reasons``): they say how the run made that state, and the contract validator holds them
      against the state of the row.

    ``rank_results`` are complete results that the contract validator accepted with ``rules``, so the block
    names this rule set. Not held here: that the inputs are those of the request of the cell and of the
    limits the engine reported. How a request gives the inputs of a grid function is the backend's, so that
    is held by its evidence check, which runs before this one (``Backend.validate_evidence``; for SGLang,
    sglang_backend.py). A result that is refused raises ``ValueError``; ``validate_collection`` puts its text
    into the text ``grid``.
    """
    named = {"rules": rules.name, "version": rules.version}
    for rank, result in enumerate(rank_results):
        block = result["grid"]
        try:
            planned = rules.grid(copy.deepcopy(block["inputs"]))
            given = {key: json.dumps(planned[key], sort_keys=True) for key in _GRID_KEYS}
            points = {point["benchmark_id"]: _planned_text(point) for point in planned["points"]}
        except Exception as error:
            problem = str(error) if type(error) is ValueError else f"{type(error).__name__}: {error}"
            raise ValueError(refusal("grid_inputs", rank=rank, error=problem, **named)) from error
        for key in _GRID_KEYS:
            if json.dumps(block[key], sort_keys=True) != given[key]:
                raise ValueError(
                    refusal("grid_rerun", rank=rank, key=key, found=block[key], expected=planned[key], **named)
                )
        problem = None
        seen: set[Any] = set()
        for index, row in enumerate(result["results"]):
            point = row["point"]
            benchmark_id = point["benchmark_id"]
            if benchmark_id not in points:
                problem = f"results[{index}] has the id {benchmark_id!r}, and no planned point has it"
            elif benchmark_id in seen:
                problem = f"results[{index}] has the id {benchmark_id!r} of an earlier row"
            elif _planned_text(point) != points[benchmark_id]:
                problem = (
                    f"results[{index}] holds the point {_planned_text(point)}, and the planned point of its id "
                    f"is {points[benchmark_id]}"
                )
            if problem is not None:
                break
            seen.add(benchmark_id)
        if problem is None and len(seen) != len(points):
            missing = sorted(benchmark_id for benchmark_id in points if benchmark_id not in seen)
            problem = f"no row holds the planned points with the ids {missing}"
        if problem is not None:
            raise ValueError(refusal("grid_points", rank=rank, problem=problem, **named))


def validate_collection(
    backend: Backend,
    cell: FPMCell,
    raw_root: Path,
    *,
    expected_plan_sha256: str | None = None,
    expected_attempt_id: str | None = None,
    expected_moe: bool | None = None,
    expected_points: SglangPointsSource | None = None,
    expected_power: bool | None = None,
) -> NativeCollection:
    """Validate the collected result files of one cell of a registry backend and return its measurements.

    ``raw_root`` is the ``raw`` folder of the cell folder, and the other arguments are those of
    ``native_artifact.validate_native_collection``, which routes a plan of a registry backend here. The
    request file and the record of the launch are read from the cell folder, the parent of ``raw_root``,
    where the render of the cell wrote them (``write_cell_documents``).

    What is held, in this order:

    1. The provenance file of every pod folder, by the check and with the texts of a collection outside
       the registry (``native_artifact._validate_collector_provenance``): cell, plan, attempt and the
       backend the pod recorded.
    2. A pod folder holds a rank file of the cell. The files are opened by the names the request gives
       them (``selfbench_contract.result_paths``) and never by a pattern, so a file of another kind in
       the results folder is not read. Every rank of the cell has its file in that one folder.
    3. No rank file is of another shape than a result of the contract. Until here the names are those
       of the default result path of the contract when the cell folder has no readable request file, so
       a rank file of another shape is refused as what it is in a cell folder without a request file.
    4. The request file and the record of the launch are in the cell folder and are of one render.
    5. No rank file beyond the ranks of the cell lies beside the others. Every rank result is complete
       and has no skipped point, which is read before any block a result that did not complete may lack.
       The rank results are one run by the contract validator with the rules of the backend
       (``selfbench_contract.validate_rank_set``), each file holds the rank its name stands for, and the
       merged file is theirs (``validate_merged``, with the digest and the size of each rank file taken
       from the bytes that were parsed). A cell without its merged file is refused.
    6. The results against the request file, the record of the launch, the cell and what the caller holds
       of the plan: what a cell of every backend is held to (``hold_evidence``), and then the evidence check
       of the backend (``Backend.validate_evidence``).
    7. The points of every rank result against the grid rules of the backend, run again on the inputs that
       the result records (``hold_grid``).

    The class of the error says what a resume does with a passed cell (runner.py, the refresh of a passed cell). A
    file that is missing, that cannot be read as what it is (a result file that holds no JSON object, a request file
    that is no request, a record of a launch without its two fields) or that is a result of another shape than the
    contract's raises a plain ``ValueError``. The provenance reader raises its own errors: ``ValueError``, and
    ``TypeError`` for a provenance file that is no mapping. A file that cannot be opened raises ``OSError``, from
    the provenance reader and from the read of a result file, of the request file and of the record of the launch.
    With each of these the cell stays passed and the publication refuses later. Everything after them raises
    ``native_artifact._InvalidGlmMeasurement``: the files are there and contradict the cell, which fails the cell.

    The collection holds what a result has no key for, in the words the publication reads: the seed regime
    of each point from the state of its row and from a method that says why no state was prepared
    (``_seed_regime``), the points in the order of their ids, how many samples the time of each rank was reduced
    from, the warm-up record of a decode cell, no execution mode and
    no input provenance, and the release and the attempt of the provenance file. The time of each rank of
    a point is the one the results name (``protocol.timing.metric``, one name for the ranks of a run, which
    share a clock), and the collection carries that name (``measurement_metric``). The warm-up record is read
    from ``protocol.state.decode_context`` and holds the dataset record of ``protocol.content``: it is enabled
    unless the request asks for a synthetic context, its skip reason is the reason of the record, and the cell
    was eligible where there is none.

    8. The power of each point, for a cell whose request asks for a power window. The contract has held
       that every step record of such a cell holds a power block and that no step record of any other cell
       does, and it has refused a result whose block is not of the shape of the contract. It does not hold
       the step times of a block (``step_wall_times_s``): they are read here, as in a collection outside
       the registry. The blocks of all ranks of a point are then combined by the rules of every collection
       that measures power (``native_artifact._validate_power`` and ``_point_power_w``): a block is at
       least the shortest window the collector takes, the ranks together name each GPU of the cell once,
       they agree on the window, and a decode window holds its latency on every rank. A point whose window
       a rank reports as unavailable, whose decode latency drifted, or whose decode step times are no list
       of one time above zero for each step of the window keeps its latency and has no power
       (``latency_evidence_invalid``); the step times of a prefill point are not read. The collection
       says that it carries power (``NativeCollection.powered``), and ``power_w`` of each point is its mean
       power per GPU in watts or None. One line of the log says for how many points of the cell power was
       measured and why the others have none.
    """
    from .native_artifact import (
        COLLECTOR_PROVENANCE_FILENAME,
        NativeCollection,
        NativePointMeasurement,
        _InvalidGlmMeasurement,
        _point_power_w,
        _validate_collector_provenance,
        _validate_power,
    )

    contract = selfbench_contract
    cell_folder = raw_root.parent
    pods = _pod_folders(raw_root)
    backend_version, attempt_id = "", ""
    if pods:
        # The provenance check takes the pods from the paths it is handed and reads nothing else of them.
        backend_version, attempt_id, _plan_sha256 = _validate_collector_provenance(
            cell,
            raw_root,
            [(pod / COLLECTOR_PROVENANCE_FILENAME, {}) for pod in pods],
            expected_backend=backend.name,
            expected_plan_sha256=expected_plan_sha256,
            expected_attempt_id=expected_attempt_id,
        )

    # The request file gives the names. Its own refusal is raised in its place of the order, below.
    staged: dict[str, Any] | None = None
    staged_error: Exception | None = None
    try:
        staged = _read_request_file(cell_folder)
    except (OSError, ValueError) as error:
        staged_error = error
    output_path = contract.DEFAULT_OUTPUT_PATH if staged is None else staged["request"]["run"]["output_path"]
    ranks = cell.topology.dp
    rank_names, merged_name = _result_names(output_path, ranks)
    holders = [pod for pod in pods if any((pod / name).is_file() for name in rank_names)]
    if not holders:
        raise ValueError(refusal("no_result", cell_id=cell.cell_id, raw_root=raw_root, name=rank_names[0]))
    pod = holders[0]
    read: list[tuple[Path, dict[str, Any], bytes]] = []
    for name in rank_names:
        path = pod / name
        if not path.is_file():
            raise ValueError(refusal("missing_rank", path=path, cell_id=cell.cell_id, ranks=ranks))
        payload, data = _read_result_file(path)
        schema, version = payload.get("schema"), payload.get("schema_version")
        if schema != contract.RESULT_SCHEMA or version != contract.RESULT_SCHEMA_VERSION:
            raise ValueError(
                refusal(
                    "earlier_shape",
                    path=path,
                    schema=schema,
                    version=version,
                    expected_schema=contract.RESULT_SCHEMA,
                    expected_version=contract.RESULT_SCHEMA_VERSION,
                )
            )
        read.append((path, payload, data))

    if staged is None:
        assert staged_error is not None
        raise staged_error
    engine_argv, launch_digest = _read_launch_file(cell_folder)
    if launch_digest != staged["sha256"]:
        raise _InvalidGlmMeasurement(
            refusal(
                "launch_request",
                launch=cell_folder / LAUNCH_FILENAME,
                recorded=launch_digest,
                request=cell_folder / REQUEST_FILENAME,
                digest=staged["sha256"],
            )
        )

    if len(holders) > 1:
        names = [holder.name for holder in holders]
        raise _InvalidGlmMeasurement(refusal("several_pods", cell_id=cell.cell_id, raw_root=raw_root, pods=names))
    first = PurePosixPath(rank_names[0])
    further_rank = re.compile(re.escape(first.stem) + r"_dp[0-9]+" + re.escape(first.suffix))
    for name in sorted(path.name for path in pod.iterdir()):
        if further_rank.fullmatch(name) and name not in rank_names:
            raise _InvalidGlmMeasurement(refusal("stray_rank", path=pod / name, ranks=ranks, cell_id=cell.cell_id))
    for path, payload, _data in read:
        if payload.get("status") != contract.STATUS_COMPLETE or payload.get("valid") is not True:
            raise _InvalidGlmMeasurement(
                refusal(
                    "not_complete",
                    path=path,
                    status=payload.get("status"),
                    valid=payload.get("valid"),
                    errors=payload.get("errors"),
                )
            )
        coverage = payload.get("coverage")
        skipped = coverage.get("skipped_points") if isinstance(coverage, dict) else None
        if payload.get("skipped_points") != [] or type(skipped) is not int or skipped != 0:
            # The contract takes a complete result with a skipped point where the request says ``skip``; the
            # gate and the host take none.
            raise _InvalidGlmMeasurement(refusal("skipped", path=path))
    payloads = [payload for _path, payload, _data in read]
    try:
        contract.validate_rank_set(payloads, backend.rules)
    except ValueError as error:
        raise _InvalidGlmMeasurement(refusal("contract", cell_id=cell.cell_id, folder=pod, error=error)) from error
    for rank, (path, payload, _data) in enumerate(read):
        found = payload["engine"]["layout"]["dp_rank"]
        if found != rank:
            raise _InvalidGlmMeasurement(refusal("rank_of_file", path=path, found=found, expected=rank))
    merged_path = pod / merged_name
    if not merged_path.is_file():
        raise ValueError(refusal("missing_merged", path=merged_path))
    merged, _merged_data = _read_result_file(merged_path)
    files = [contract.file_entry(path.name, data) for path, _payload, data in read]
    try:
        contract.validate_merged(merged, payloads, files, backend.rules)
    except ValueError as error:
        raise _InvalidGlmMeasurement(refusal("contract", cell_id=cell.cell_id, folder=pod, error=error)) from error

    evidence = CellEvidence(
        rank_results=tuple(payloads),
        request=staged["document"],
        request_sha256=staged["sha256"],
        engine_argv=engine_argv,
        runtime_version=backend_version,
        plan_sha256=expected_plan_sha256,
        attempt_id=expected_attempt_id,
        has_expert_layers=expected_moe,
        points=expected_points,
        measures_power=expected_power,
    )
    try:
        hold_evidence(evidence, cell)
        backend.validate_evidence(evidence, cell)
    except ValueError as error:
        raise _InvalidGlmMeasurement(refusal("evidence", cell_id=cell.cell_id, folder=pod, error=error)) from error
    try:
        hold_grid(backend.rules, payloads)
    except ValueError as error:
        raise _InvalidGlmMeasurement(refusal("grid", cell_id=cell.cell_id, folder=pod, error=error)) from error

    # The rank results hold the same points with the same states in one order, and one clock, which names
    # the time they publish (``validate_rank_set``).
    rows = payloads[0]["results"]
    metric = payloads[0]["protocol"]["timing"]["metric"]
    power_window = staged["request"]["measurement"]["power_window_seconds"] is not None
    measurements = []
    power_statuses: Counter[str] = Counter()
    for index in sorted(range(len(rows)), key=lambda index: rows[index]["point"]["benchmark_id"]):
        point = rows[index]["point"]
        power_w = None
        if power_window:
            try:
                blocks = [
                    _validate_power(point, payload["results"][index]["fpms"][0].get("power")) for payload in payloads
                ]
                power_w, status = _point_power_w(cell, point, blocks)
            except ValueError as error:
                raise _InvalidGlmMeasurement(
                    refusal("power_window", cell_id=cell.cell_id, folder=pod, error=error)
                ) from error
            power_statuses[status] += 1
        measurements.append(
            NativePointMeasurement(
                point=dict(point),
                rank_wall_times=tuple(
                    (rank, float(payload["results"][index]["fpms"][0][metric])) for rank, payload in enumerate(payloads)
                ),
                kv_seed_regime=_seed_regime(rows[index]),
                power_w=power_w,
                rank_sample_counts=tuple(
                    (rank, len(payload["results"][index]["fpms"][0]["estimate"]["sample_indices"]))
                    for rank, payload in enumerate(payloads)
                ),
            )
        )
    if power_statuses:
        # The line of every collection that measures power (native_artifact.py ``validate_native_collection``).
        skipped = {status: count for status, count in sorted(power_statuses.items()) if status != "measured"}
        logger.info(
            "FPM %s: power measured for %d of %d points (without power: %s)",
            cell.cell_id,
            power_statuses.get("measured", 0),
            len(measurements),
            ", ".join(f"{count} {status}" for status, count in skipped.items()) or "none",
        )
    kvwarm_meta = None
    if cell.workload_kind == contract.PHASE_DECODE:
        protocol = payloads[0]["protocol"]
        context = protocol["state"]["decode_context"]
        kvwarm_meta = {
            "enabled": context["requested"] != contract.STATE_SYNTHETIC,
            "warm_eligible": context["reason"] is None,
            "skip_reason": context["reason"],
            "method": context["method"],
        }
        if protocol["content"]["dataset"] is not None:
            kvwarm_meta["dataset"] = copy.deepcopy(protocol["content"]["dataset"])
    return NativeCollection(
        points=tuple(measurements),
        rank_timings=tuple(
            (rank, float(payload["run"]["elapsed_seconds"]), float(payload["run"]["measured_seconds"]))
            for rank, payload in enumerate(payloads)
        ),
        backend_version=backend_version,
        collector_attempt_id=attempt_id,
        runtime_run_id=payloads[0]["run"]["run_id"],
        runtime_grid_digest=payloads[0]["grid"]["digest"],
        kvwarm_meta=kvwarm_meta,
        input_provenance=None,
        kvwarm_initialization_strategies=(None,) * len(payloads),
        artifact_schema_version=contract.RESULT_SCHEMA_VERSION,
        execution_mode=None,
        measurement_metric=metric,
        power_window=power_window,
    )
