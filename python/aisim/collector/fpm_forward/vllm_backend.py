# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vLLM backend of the self-benchmark on the collector host: what it tells the planner, and how it starts a cell.

A cell of AISim's vLLM producer (``--fpm-vllm-producer aisim``) starts ``runtime/vllmbench_launcher.py`` in a stock vLLM
image with no Dynamo worker. ``VllmBackend`` holds what the shared code of the collector asks about such a cell
(``selfbench_api.Backend``). The other producer of the name, Dynamo's vLLM worker, runs outside the contract and
reaches none of this (``selfbench_registry.py``); a refusal of something that only that worker serves names it and
what it needs.

A refusal that is a row of the capability table (``runtime/vllmbench_rules.py``) takes its text from the table, and a
rule of the pod that joins two fields is asked with a request of the plan (``_plan_requests``), so the planner and the
pod refuse with one text.

The SDK, the Generator, the runner and the publication are imported inside the functions that need them. Without them
the module loads with modules of the collector alone: the package's options module, ``selfbench_api``,
``selfbench_entries``, ``selfbench_flags``, ``types`` and, of ``runtime/``, the contract, the content module and vLLM's
rules, grid, records and timing.

Where the flag names come from
    The launcher hands every word after the separator to vLLM's parser as it is. The names were read from vLLM's
    engine arguments, ``vllm/engine/arg_utils.py`` of ``vllm-project/vllm`` (Apache-2.0) at v0.35.0
    (4cc0dd4cb95e7cbe783e2532778520cfda95b914). No vLLM code is copied.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import selfbench_entries, selfbench_flags
from .config import (
    DYNAMO_PRODUCER_NEEDS,
    PARALLEL_AXES,
    SELFBENCH_PLAN_FIELDS,
    TIMING_SOURCE_OPTION,
    USE_AISIM_PRODUCER,
    USE_DYNAMO_PRODUCER,
)
from .runtime import selfbench_contract, vllmbench_grid, vllmbench_record, vllmbench_rules, vllmbench_timing
from .selfbench_api import (
    ADAPTERS_WITHOUT_POWER,
    CHANNEL_EXTRA_ENV,
    CHANNEL_POD_SPEC,
    REQUEST_FILENAME,
    EntryReading,
    Infrastructure,
    Launch,
    OperatorEntry,
    PointGeneration,
    PublishedMeasurement,
)
from .selfbench_entries import Context, Decision, Entry, EntryTable
from .types import KVWARM_STRATEGIES

if TYPE_CHECKING:
    from .capabilities import ModelCapabilityProfile
    from .config import FPMCollectionOptions
    from .native_artifact import NativeCollection
    from .planner import FPMCell, FPMCollectionPlan
    from .selfbench_api import CellEvidence
    from .types import ParallelTopology

logger = logging.getLogger(__name__)

_PREFILL = selfbench_contract.PHASE_PREFILL
_DECODE = selfbench_contract.PHASE_DECODE

# The files of ``runtime/`` that a cell needs in the staging folder of the pod. Patterns and not lists of names, so a
# module added to the launcher is staged with it. The scheduler observers have a name of their own.
_RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"
_STAGED_PATTERNS = ("selfbench_*.py", "vllmbench_*.py")
_OBSERVER_FILENAME = "fpm_memory_vllmbench_scheduler.py"
_LAUNCHER_FILENAME = "vllmbench_launcher.py"
_PREFLIGHT_FILENAME = "vllmbench_preflight.py"
# The one form of the launcher's command line (runtime/vllmbench_launcher.py ``USAGE``). It is started by path: Python
# then puts the staging folder on ``sys.path``, where the launcher finds its sibling modules.
_REQUEST_FLAG = "--request"
_ARGUMENT_SEPARATOR = "--"

# The time budget of a run counts from the start of the launcher, so it holds the build of the engine: the 10,800 s
# that the collector gives the sweep of Dynamo's worker (runner.py ``DEFAULT_BENCHMARK_TIMEOUT_SECONDS``) and the 600 s
# that the gate gives that worker to start (src/aisim/generator/builders/fpm_builder.py).
_TIME_BUDGET_SECONDS = 10_800 + 600
# The gate waits for the result files on top of the budget: the point in flight when the budget ends, the shutdown of
# the engine and the writing of the files.
_WAIT_HEADROOM_SECONDS = 1200
# The host starts its clock before the preflight. It gives a cell the gate's wait plus an hour, and never less than
# four hours.
_HOST_MINIMUM_SECONDS = 4 * 3600
_HOST_LEAD_SECONDS = 3600

# The six caps of a generated grid where neither the collector's list nor the operator sets one. They are those of
# Dynamo's vLLM worker, so a cell of either producer has the same grid.
_DEFAULT_CAPS = {
    "prefill_new_token_samples": 64,
    "prefill_cached_token_samples": 16,
    "prefill_batch_size_samples": 3,
    "decode_context_token_samples": 128,
    "decode_batch_size_samples": 128,
    "decode_max_batch_size": None,
}

# The worker start of every cell, as the collector's list gives it and as the command of a cell holds it.
_EXECUTOR_BACKEND = "mp"
_DISTRIBUTED_TIMEOUT_SECONDS = "1800"

# How the version text of an installed vLLM starts: three numbers, and no ``v`` in front.
_REPORTED_VERSION = re.compile(r"\d+\.\d+\.\d+")

# The words of an option for an engine setting that pin nothing (planner.py ``_backend_policies``).
_NO_PIN = ("auto", "false")

# The clock of a request for each word of the plan (``FPMCollectionOptions.timing_source``).
_REQUEST_CLOCKS = {word: clock for clock, word in vllmbench_rules.CLOCK_WORDS.items()}
# The time that the rows of a cell publish, by the clock of its run.
_METRICS = {
    selfbench_contract.CLOCK_GPU: selfbench_contract.METRIC_GPU_TIME,
    selfbench_contract.CLOCK_HOST: selfbench_contract.METRIC_WALL_TIME,
}


# ---------------------------------------------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------------------------------------------


def _refuse(refusal: str | None) -> None:
    """Raise the refusal of a rule; nothing for a value the rule accepts."""
    if refusal is not None:
        raise ValueError(refusal)


def _with_its_option(refusal: str | None, asked: Mapping[str, Any]) -> str | None:
    """The refusal of a rule of the pod, which names a field of the request, with the option of the plan that set the
    field: whoever wrote the command gave the option and never saw the field."""
    for _name, field, option in SELFBENCH_PLAN_FIELDS:
        if refusal is not None and field in asked and refusal.startswith(field):
            return f"{refusal} (the field is set by {option})"
    return refusal


def _dynamo_serves(what: str, why: str) -> ValueError:
    """The refusal of a plan for something that Dynamo's vLLM worker serves. ``why`` names that producer."""
    return ValueError(f"{what} is not supported with {USE_AISIM_PRODUCER}: {why}. {DYNAMO_PRODUCER_NEEDS}")


def _refused(reason: str) -> ValueError:
    """The refusal of one cell, for what no row of the capability table can say."""
    if USE_DYNAMO_PRODUCER in reason:
        reason = f"{reason}. {DYNAMO_PRODUCER_NEEDS}"
    return ValueError(f"vLLM self-benchmark cell refused: {reason}")


# ---------------------------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------------------------


def _has_expert_layers(capability: ModelCapabilityProfile) -> bool:
    """Whether the model has expert layers by the rule the pod runs on the configuration that vLLM loaded: on the
    whole configuration and on the one of its text decoder."""
    config = capability.model_config
    return vllmbench_rules.has_expert_layers(config.payload, config.effective_payload)


def _full_attention_alone(capability: ModelCapabilityProfile) -> bool:
    """Whether the configuration shows a model without experts whose every layer keeps the whole context.

    Such a model has no layer with a recurrent state. The configuration of any other model does not say whether it
    has one, and the pod asks again with the model that vLLM loaded.
    """
    from aisim_core.decoder_config import decoder_config_key

    from .database import _full_attention_model_035

    source = capability.model_config.payload
    architectures, model_type = source.get("architectures"), source.get("model_type")
    if not isinstance(architectures, list) or not architectures or not isinstance(model_type, str):
        return False
    if _has_expert_layers(capability):
        return False
    return _full_attention_model_035(source, source.get(decoder_config_key(source)))


def _unknown_cache_layout(capability: ModelCapabilityProfile) -> bool:
    """Whether config.json does not describe the cache of the model, so no fabricated state can stand for it."""
    from .capabilities import GENERIC_RUNTIME_TEMPLATE_ID

    return capability.template_id == GENERIC_RUNTIME_TEMPLATE_ID


def _whole_context_alone(capability: ModelCapabilityProfile) -> bool:
    """Whether config.json shows that every layer of the model, with or without experts, keeps the whole context.

    vLLM then computes a decode context through its prefix cache alone. With a sliding window or a recurrent state
    beside full attention, each request can be continued from a prefill of its own.
    """
    from .database import _causal_full_attention

    config = capability.model_config.effective_payload
    layer_types = config.get("layer_types")
    return (
        not _unknown_cache_layout(capability)
        and _causal_full_attention(config)
        and config.get("sliding_window_size") is None
        and (layer_types is None or all(kind == "full_attention" for kind in layer_types))
    )


def fabricated_decode_reason(
    *, version: str | None, capability: ModelCapabilityProfile, strategies: Sequence[str]
) -> str | None:
    """Why decode cells of a plan are published with ``fake_fallback`` rows alone, which direct timing leaves out, and
    what to do instead. None when that is not known before they ran.

    ``strategies`` are those of the decode cells. The readiness check of a guided collection holds its campaign to
    rows that direct timing takes, so it gives this text too.
    """
    from .database import dense_decode_unqualified

    if _has_expert_layers(capability):
        if "single" not in strategies or not _whole_context_alone(capability):
            return None
        return (
            "a decode cell of this model on one GPU runs without prefix caching, so its contexts are fabricated, and "
            "the routing of its tokens to the experts depends on them. Every decode row of it is published as "
            "fake_fallback, which direct timing leaves out. Measure decode on two or more GPUs"
        )
    if (
        capability.attention_source != "dense_attention"
        or _unknown_cache_layout(capability)
        or not dense_decode_unqualified(version, capability.model_config.payload)
    ):
        return None
    others = "0.35.0, 0.34.0 or 0.33.0" if _full_attention_alone(capability) else "0.34.0 or 0.33.0"
    return (
        f"the decode contexts of a dense model are fabricated, and on vLLM {version} the collector cannot verify from "
        "config.json and the cache of the engine that this changes no time. Every decode row is published as "
        "fake_fallback, which direct timing leaves out. From 0.35.0 on it verifies release 0.35.0 alone, for llama, "
        "qwen3 and a config.json with is_causal: true and a layer_types entry full_attention for every layer. Use an "
        f"image of vLLM {others}"
    )


def fabricated_decode_cells(plan: FPMCollectionPlan) -> str | None:
    """``fabricated_decode_reason`` for the decode cells of a plan of this producer. None for a plan without decode
    cells, and for one that asks for fabricated contexts."""
    strategies = [cell.parallel_strategy for cell in plan.cells if cell.workload_kind == _DECODE]
    if not strategies or plan.options.state_decode_context == selfbench_contract.STATE_SYNTHETIC:
        return None
    return fabricated_decode_reason(
        version=plan.runtime_backend_version, capability=plan.capability, strategies=strategies
    )


def _refuse_dynamo_bound_model(capability: ModelCapabilityProfile, execution: tuple[str, ...]) -> None:
    """Refuse the models whose collection runs an adapter or a policy that is bound to Dynamo's worker."""
    from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY

    from .glm53flash_points import GLM_ARCHITECTURE

    adapters = {"DeepseekV41ForCausalLM": "DeepSeek-V4.1 real-KV", GLM_ARCHITECTURE: "GLM-5.3-Flash prefix-seed"}
    adapter = adapters.get(capability.architecture)
    if adapter is not None:
        raise _dynamo_serves(
            f"{capability.architecture} FPM collection",
            f"the {adapter} producer adapter replaces Dynamo's vLLM scheduler at a pinned Dynamo revision and has "
            f"not been ported to the launcher; collect with {USE_DYNAMO_PRODUCER}",
        )
    configs = (capability.model_config.payload, capability.model_config.effective_payload)
    k31 = "KimiK31ForConditionalGeneration"
    if capability.architecture == k31 or any(k31 in (config.get("architectures") or []) for config in configs):
        raise _dynamo_serves(
            "Kimi K3.1 FPM collection",
            "its policy needs the audited K3.1 instrumentation bundle and the native-state checks of Dynamo's "
            f"vLLM worker; collect with {USE_DYNAMO_PRODUCER}",
        )
    if execution != LEGACY_EXECUTION_IDENTITY:
        # A result of the contract has no key for the execution mode that such a cell is validated and published by.
        raise _dynamo_serves(
            f"a model with an FPM execution identity ({dict(zip(EXECUTION_COLUMNS, execution, strict=True))})",
            f"the launcher measures the full-text autoregressive identity only; collect with {USE_DYNAMO_PRODUCER}",
        )


def _check_topology(topology: ParallelTopology, *, is_moe: bool, has_expert_layers: bool) -> None:
    """Refuse a layout that vLLM would not run as the plan names it.

    The pod names the layout of its engine by ``vllmbench_rules.neutral_layout`` and holds it against the request, so
    the same function is asked here.
    """
    planned = {axis: getattr(topology, axis) for axis in PARALLEL_AXES}
    resolved = vllmbench_rules.neutral_layout(
        {
            "tensor_parallel_size": topology.tp,
            "pipeline_parallel_size": topology.pp,
            "data_parallel_size": topology.dp,
            "decode_context_parallel_size": topology.cp,
            "enable_expert_parallel": topology.moe_ep > 1,
        },
        has_expert_layers,
    )
    if planned == resolved:
        return
    why = f"vLLM runs these sizes as {resolved}"
    if has_expert_layers and not is_moe:
        why = (
            "the planner takes the model for one without expert layers, and vLLM finds them and runs the cell as "
            f"{resolved}; only a cell on one GPU is the same either way (--fpm-gpu-counts 1)"
        )
    raise ValueError(f"vLLM FPM collection does not support the topology {planned}: {why}")


# ---------------------------------------------------------------------------------------------------------------
# The collector's argument list
# ---------------------------------------------------------------------------------------------------------------


_positive_int = functools.partial(selfbench_flags.positive_int, _refused)
_whole_number = functools.partial(selfbench_flags.whole_number, _refused)
_phases = functools.partial(selfbench_flags.phases, _refused)


@dataclasses.dataclass(frozen=True)
class _Flag:
    """What one flag of the collector's argument list, or of a model default, gives the request of a cell."""

    # The request field that the value goes to, or the key of ``engine.options.vllm``. A flag with neither gives
    # nothing: it states what the command of every cell holds, or it is read by ``_request_parts``.
    field: str | None = None
    option: str | None = None
    takes_value: bool = True
    # Checks the text of the value and returns what the request holds.
    read: Callable[[str, str], Any] | None = None
    # What the request holds for a flag without a value.
    constant: Any = None
    # The one value that the flag may have.
    only: str | None = None


def _cap(name: str) -> _Flag:
    return _Flag(field=f"{selfbench_entries.CAP_PREFIX}{name}", read=_positive_int)


_MODE_FLAG = "--benchmark-mode"
_TIMEOUT_FLAG = "--benchmark-timeout"
_CONTEXT_FLAG = "--max-model-len"
_COMPILATION_FLAG = "--compilation-config"
_WORKER_FLAG = "--worker-cls"
_SCHEDULER_FLAG = "--scheduler-cls"

# Every flag that the argument list of a cell may hold: those the collector and a backend policy add
# (runner.py ``_cell_generator_overrides``) and those of the Generator's defaults for a model
# (src/aisim/generator/facts/models.yaml). A flag that is not here refuses the cell, so a flag that is added there never
# goes missing in the command of a cell unseen.
_FLAGS: dict[str, _Flag] = {
    _MODE_FLAG: _Flag(field="workload.phases", read=_phases),
    "--benchmark-warmup-iterations": _Flag(field="measurement.warmup_iterations", read=_whole_number),
    "--benchmark-points-file": _Flag(field="workload.points.source", read=selfbench_flags.manifest_source),
    # The time budget of a run is a field of its request and not this deadline, so the collector's own value gives
    # nothing, and another one is refused (``_request_parts``).
    _TIMEOUT_FLAG: _Flag(),
    "--prefill-max-new-token-samples": _cap("prefill_new_token_samples"),
    "--prefill-max-kv-read-token-samples": _cap("prefill_cached_token_samples"),
    "--prefix-max-batch-size-samples": _cap("prefill_batch_size_samples"),
    "--decode-max-kv-read-token-samples": _cap("decode_context_token_samples"),
    "--decode-max-batch-size-samples": _cap("decode_batch_size_samples"),
    "--max-num-batched-tokens": _Flag(field="engine.limits.max_num_batched_tokens", read=_positive_int),
    "--max-num-seqs": _Flag(field="engine.limits.max_num_seqs", read=_positive_int),
    "--no-enable-prefix-caching": _Flag(field="engine.prefix_cache", takes_value=False, constant=False),
    "--no-async-scheduling": _Flag(option="async_scheduling", takes_value=False, constant=False),
    "--trust-remote-code": _Flag(option="trust_remote_code", takes_value=False, constant=True),
    "--no-enable-flashinfer-autotune": _Flag(option="flashinfer_autotune", takes_value=False, constant=False),
    "--reasoning-parser": _Flag(option="reasoning_parser"),
    "--block-size": _Flag(option="block_size", read=_positive_int),
    "--moe-backend": _Flag(option="moe_backend"),
    # Read together, or into more than one place (``_request_parts``).
    _CONTEXT_FLAG: _Flag(),
    _COMPILATION_FLAG: _Flag(),
    _WORKER_FLAG: _Flag(),
    _SCHEDULER_FLAG: _Flag(),
    # What the command of every cell holds (``VllmBackend.render``).
    "--distributed-executor-backend": _Flag(only=_EXECUTOR_BACKEND),
    "--distributed-timeout-seconds": _Flag(only=_DISTRIBUTED_TIMEOUT_SECONDS),
    "--no-enable-log-requests": _Flag(takes_value=False),
}

# The observer that a pair of classes in the collector's list stands for. The list names the scheduler observers of
# Dynamo's worker; the launcher runs their counterparts, which subclass its own scheduler
# (``vllmbench_rules.OBSERVERS``).
_LISTED_OBSERVERS = {
    ("fpm_memory_worker.FpmExecutionWorker", "fpm_memory_scheduler.FpmExecutionInstrumentedScheduler"): "execution",
    ("fpm_memory_worker.FpmResourceWorker", "fpm_memory_scheduler.FpmResourceInstrumentedScheduler"): "memory",
}

# The keys of vLLM's ``--compilation-config`` that an option of the request holds beside the capture sizes.
_COMPILATION_KEYS = ("mode", "cudagraph_mode", "custom_ops", "pass_config")
_CAPTURE_SIZES = "cudagraph_capture_sizes"
_LARGEST_CAPTURE_SIZE = "max_cudagraph_capture_size"
# The request field with the capture sizes of a cell. vLLM has one list for both phases.
_SIZE_FIELDS = {_PREFILL: "engine.graphs.prefill_token_sizes", _DECODE: "engine.graphs.decode_batch_sizes"}


def _without_row(flag: str) -> str:
    return (
        f"the argument list of the cell holds {flag}, and the request of a cell has no field for it; collect with "
        f"{USE_DYNAMO_PRODUCER}"
    )


def _read_words(words: Sequence[Any]) -> dict[str, str | None]:
    """The flags of an argument list, each with the text of its value; None for a flag without one."""
    given: dict[str, str | None] = {}
    for flag, value in selfbench_flags.read_words(_refused, words, _FLAGS, without_row=_without_row):
        only = _FLAGS[flag].only
        if only is not None and value != only:
            raise _refused(f"{flag} {value}: every cell runs with {only}")
        given[flag] = value
    return given


def _read_compilation(text: str, phase: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """vLLM's ``--compilation-config`` as the request holds it: the fields of the graphs, and what of it is the option
    ``compilation``."""
    try:
        given = selfbench_contract.load_json(text)
    except ValueError as error:
        raise _refused(f"{_COMPILATION_FLAG} is no JSON text: {error}") from error
    if not isinstance(given, dict):
        raise _refused(f"{_COMPILATION_FLAG} must hold an object")
    unknown = sorted(set(given) - {*_COMPILATION_KEYS, _CAPTURE_SIZES, _LARGEST_CAPTURE_SIZE})
    if unknown:
        raise _refused(
            f"{_COMPILATION_FLAG} sets {', '.join(unknown)}, and the request of a cell has no field for it; collect "
            f"with {USE_DYNAMO_PRODUCER}"
        )
    option = {key: given[key] for key in _COMPILATION_KEYS if given.get(key) is not None}
    sizes, largest = given.get(_CAPTURE_SIZES), given.get(_LARGEST_CAPTURE_SIZE)
    if sizes is None:
        if largest is not None:
            option[_LARGEST_CAPTURE_SIZE] = largest
        return {}, option
    if not isinstance(sizes, list) or not sizes or any(type(size) is not int or size < 1 for size in sizes):
        raise _refused(f"{_COMPILATION_FLAG}: {_CAPTURE_SIZES} must be a list of sizes")
    if largest not in (None, max(sizes)):
        raise _refused(f"{_COMPILATION_FLAG}: {_LARGEST_CAPTURE_SIZE} is not the largest of {_CAPTURE_SIZES}")
    return {_SIZE_FIELDS[phase]: sizes}, option


def _request_parts(given: Mapping[str, str | None]) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the flags of a cell give its request: the neutral fields by their dotted names, and the options of
    ``engine.options.vllm``."""
    from . import runner

    fields: dict[str, Any] = {
        "workload.points.source": selfbench_contract.POINTS_GENERATED,
        "engine.prefix_cache": True,
    }
    options: dict[str, Any] = {}
    for flag, value in given.items():
        row = _FLAGS[flag]
        if row.field is None and row.option is None:
            continue
        held = row.constant if value is None else value if row.read is None else row.read(flag, value)
        if row.field is not None:
            fields[row.field] = held
        else:
            options[row.option] = held
    if _MODE_FLAG not in given:
        raise _refused(f"the argument list of the cell has no {_MODE_FLAG}")
    (phase,) = fields["workload.phases"]

    timeout = given.get(_TIMEOUT_FLAG)
    if timeout is not None and _positive_int(_TIMEOUT_FLAG, timeout) != runner.DEFAULT_BENCHMARK_TIMEOUT_SECONDS:
        raise _refused(f"{_TIMEOUT_FLAG} {timeout}: the time budget of a cell is given by --fpm-time-budget")
    context = given.get(_CONTEXT_FLAG)
    if context == "-1":
        fields["engine.limits.context_length"] = None
        options["context_length_auto_fit"] = True
    elif context is not None:
        fields["engine.limits.context_length"] = _positive_int(_CONTEXT_FLAG, context)

    of_the_graphs: dict[str, Any] = {}
    if given.get(_COMPILATION_FLAG) is not None:
        of_the_graphs, compilation = _read_compilation(given[_COMPILATION_FLAG], phase)
        if compilation:
            options["compilation"] = compilation
    # The word follows from the list and not from the plan: a plan with a list for prefill gives a decode cell none,
    # and generic sizes come with the policy runtime.
    policy = selfbench_contract.GRAPHS_EXPLICIT if of_the_graphs else selfbench_contract.GRAPHS_ENGINE
    fields.update({"engine.graphs.policy": policy, **of_the_graphs})

    observers = (given.get(_WORKER_FLAG), given.get(_SCHEDULER_FLAG))
    if observers != (None, None):
        observer = _LISTED_OBSERVERS.get(observers)
        if observer is None:
            raise _refused(
                f"{_WORKER_FLAG} {observers[0]} with {_SCHEDULER_FLAG} {observers[1]}: the launcher takes the memory "
                f"and execution observers of the collector alone; collect with {USE_DYNAMO_PRODUCER}"
            )
        options["observer"] = observer
    return fields, options


# ---------------------------------------------------------------------------------------------------------------
# The Generator's defaults for a model
# ---------------------------------------------------------------------------------------------------------------


def _model_profiles() -> dict[str, Any]:
    """The model profiles of the Generator's facts, by their id."""
    from importlib import resources

    import yaml

    text = resources.files("aisim.generator.facts").joinpath("models.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)["models"]


def _default_words(profile: Mapping[str, Any] | None, hardware: str | None) -> list[str]:
    from aisim.generator.facts.apply import apply_model_default_args

    words: list[str] = []
    # A cell is one aggregated worker, whichever phase it measures.
    apply_model_default_args(words, profile, backend=vllmbench_rules.BACKEND, system=hardware, role="agg", variant=None)
    return words


@functools.lru_cache(maxsize=256)
def _model_defaults(model_name: str, system: str, architecture: str | None) -> tuple[str, ...]:
    """The vLLM arguments that the Generator's facts give a model on a system, as the words of a command.

    The model is looked up by the name of the plan and not by the path of a volume, so a cell whose checkpoint lies on
    a volume gets the arguments of its model too. Two cases go on without some of them and say so, once in a process:
    a system without hardware facts gets the defaults that hold on every system, and a name that no profile matches
    gets none, although another name of the architecture has some.

    Deviation note (a cell on a volume, and a cell on a system without hardware facts).
    What differs: the Generator looks up the defaults for the command of Dynamo's vLLM worker by the path that the
    engine is given, and gives none on a system without hardware facts. Such a cell of that producer runs without the
    defaults of its model, and a cell of this one runs with them.
    Direction of the error: not known. No cell was measured with and without them.
    How to retire it: look the defaults up by the name of the model in the Generator.
    """
    from aisim.generator.facts.request_resolution import model_profile_for_path, resolve_facts_for_request

    asked = {"ServiceConfig": {"model_path": model_name}, "NodeConfig": {"system_name": system}}
    try:
        facts = resolve_facts_for_request(asked, vllmbench_rules.BACKEND, None)
        profile, hardware = facts.model, facts.hardware_key
    except KeyError:
        profile, hardware = _model_profiles().get(model_profile_for_path(model_name)), None
        if profile is not None:
            logger.warning(
                "The Generator has no hardware facts for the system %s: the vLLM cells of %s run without the engine "
                "arguments that depend on the system",
                system,
                model_name,
            )
    if profile is None and architecture is not None:
        for name, other in _model_profiles().items():
            words = _default_words(other, hardware)
            if words and architecture in ((other.get("match") or {}).get("architectures") or []):
                flags = [word for word in words if word.startswith("--")]
                logger.warning(
                    "The model name %s matches no model profile of the Generator, and its architecture %s is that of "
                    "the profile %s, which gives a vLLM engine %s: the cells run without them",
                    model_name,
                    architecture,
                    name,
                    ", ".join(flags),
                )
    return tuple(_default_words(profile, hardware))


# ---------------------------------------------------------------------------------------------------------------
# The variables of an operator under the names that a request replaces
# ---------------------------------------------------------------------------------------------------------------

_DECODE_CONTEXT_FIELD = "state.decode_context"
_GC_POLICY_NAME = "DYN_FPM_GC_POLICY"
_GC_FREEZE = "freeze"
_GC_INTERVAL_OPTION = "gc_freeze_interval_seconds"
_REPEAT_THRESHOLD_OPTION = "repeat_threshold_tokens"
_WARM_UP_NAME = "DYN_BENCH_KV_WARMUP"
_ENTRY_CARRIER = "it is given as an entry of K8sConfig.extra_env under the same name"


def _context_may_be_real(context: Context) -> bool:
    """Whether the cell may compute its decode contexts: a decode cell of a model whose step depends on the content of
    its context, unless a synthetic one is asked for."""
    return (
        context.kind.phase == _DECODE
        and (context.kind.expert_layers or context.kind.state_layers)
        and context.asked[_DECODE_CONTEXT_FIELD] != selfbench_contract.STATE_SYNTHETIC
    )


def _content_entry(name: str, row: Entry, value: str | None, context: Context) -> Decision:
    # A decode context that is computed is computed from text, so the entry for seeded token ids has no effect
    # there: the content stays with the launcher.
    decision = selfbench_entries.content_entry(name, row, value, context)
    if decision.value == selfbench_contract.CONTENT_SEEDED_TOKEN_IDS and _context_may_be_real(context):
        return selfbench_entries.IGNORED
    return decision


def _sends_text(context: Context) -> bool | None:
    """Whether the launcher may need the text dataset (``vllmbench_rules.dataset_needed``)."""
    if context.content is None:
        return None
    return (
        context.content == selfbench_contract.CONTENT_DATASET_TEXT
        or (context.content == selfbench_contract.AUTO and context.kind.expert_layers)
        or _context_may_be_real(context)
    )


def _refused_entry(_name: str, row: Entry, _value: str | None, _context: Context) -> Decision:
    return selfbench_entries.refused(row.why, row.way)


def _repeats_entry(_name: str, _row: Entry, value: str | None, context: Context) -> Decision:
    if value is None:
        return selfbench_entries.DEFERRED
    if not re.fullmatch(r"[0-9]+", value) or int(value) < 1:
        return selfbench_entries.refused(
            "its value is not a whole number of at least 1", "Give the number of steady steps, or remove it"
        )
    return selfbench_entries.taken(int(value)) if context.kind.phase == _DECODE else selfbench_entries.IGNORED


def _gc_policy(value: str) -> str | None:
    """The garbage-collection policy that a value of ``DYN_FPM_GC_POLICY`` names, or None."""
    word = value.strip().lower()
    return word if word in selfbench_contract.GC_POLICIES else None


def _gc_policy_entry(_name: str, _row: Entry, value: str | None, _context: Context) -> Decision:
    if value is None:
        return selfbench_entries.DEFERRED
    if not value.strip():
        return selfbench_entries.IGNORED
    policy = _gc_policy(value)
    if policy is None:
        words = ", ".join(selfbench_contract.GC_POLICIES)
        return selfbench_entries.refused(
            f"its value is no garbage-collection policy (accepted: {words})", "Give one of the words, or remove it"
        )
    return selfbench_entries.taken(policy)


def _state_row(field: str, on: str, rule: selfbench_entries.Rule = selfbench_entries.state_entry) -> Entry:
    # The archive of a campaign holds an entry with the word on for each switch, whether or not one was written
    # (config.py ``with_kv_warmup_defaults``). It gives way to ``--fpm-state``, so that a launch from the archive is
    # not refused for an option that the campaign was planned with.
    return Entry(
        rule,
        field=field,
        words={
            **dict.fromkeys(selfbench_entries.STATE_ON_WORDS, on),
            **dict.fromkeys(selfbench_entries.STATE_OFF_WORDS, selfbench_contract.STATE_SYNTHETIC),
        },
        why="its value is none of on, 1, true, off, 0 and false",
        way="Give one of these words, or remove it",
        gives_way=lambda value, _option: value == on,
    )


def _option_row(option: str) -> Entry:
    return Entry(
        _refused_entry,
        shell=selfbench_entries.SHELL_REFUSED,
        carrier=f"it is given by --fpm-engine-option {option}",
        why="the setting is an engine option of the launcher",
        way=f"Remove it, and give --fpm-engine-option {option}",
    )


# What a variable under each name that a request replaces is for a vLLM cell, in the order of the contract
# (``selfbench_contract.RETIRED_ENV_NAMES``; a test holds the keys to that list). The pod reads none of the names.
# ``selfbench_entries.py`` holds the rules and applies the table.
_REFUSED = selfbench_entries.SHELL_REFUSED
_UNEQUAL_REQUESTS = "the tokens of a point are split evenly over its requests"
_OPERATOR_ENTRIES: dict[str, Entry] = {
    "DYN_BENCHMARK_MODE": Entry(selfbench_entries.without_effect),
    "DYN_BENCHMARK_POINTS_FILE": Entry(
        _refused_entry,
        shell=_REFUSED,
        carrier="the points of a file are given by --fpm-benchmark-points-file",
        why="the points of a file are part of the plan",
        way="Remove it, and give the file by --fpm-benchmark-points-file",
    ),
    "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES": selfbench_entries.cap_row("prefill_new_token_samples", 2, _PREFILL),
    "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES": selfbench_entries.cap_row(
        "prefill_cached_token_samples", 2, _PREFILL, carrier=selfbench_entries.CAP_WITHOUT_EFFECT_CARRIER
    ),
    "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES": selfbench_entries.cap_row("prefill_batch_size_samples", 1, _PREFILL),
    "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES": selfbench_entries.cap_row("decode_context_token_samples", 2, _DECODE),
    "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES": selfbench_entries.cap_row("decode_batch_size_samples", 2, _DECODE),
    "DYN_BENCHMARK_MAX_BATCH_SIZE": selfbench_entries.cap_row("decode_max_batch_size", 1, _DECODE),
    "DYN_BENCHMARK_PREFILL_GRANULARITY": selfbench_entries.granularity_row("prefill_new_token_samples"),
    "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY": selfbench_entries.granularity_row("prefill_cached_token_samples"),
    "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY": selfbench_entries.granularity_row("prefill_batch_size_samples"),
    "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY": selfbench_entries.granularity_row("decode_context_token_samples"),
    "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY": selfbench_entries.granularity_row("decode_batch_size_samples"),
    "DYN_BENCHMARK_COLLECT_IMBALANCED": Entry(
        selfbench_entries.imbalanced_entry, shell=_REFUSED, why=_UNEQUAL_REQUESTS
    ),
    "DYN_FPM_BENCH_COLLECT_IMBALANCED": Entry(selfbench_entries.boolean_entry, shell=_REFUSED, why=_UNEQUAL_REQUESTS),
    "DYN_BENCHMARK_RANDOMIZE_KDA_STATE": Entry(
        selfbench_entries.switch_entry,
        shell=_REFUSED,
        why="no table takes rows whose recurrent state was filled at random",
    ),
    "DYN_BENCHMARK_HYBRID_LIVE_STATE": Entry(
        selfbench_entries.switch_entry,
        shell=_REFUSED,
        why="the collector plans no cell with this way to prepare a recurrent state",
    ),
    "DYN_BENCHMARK_WARMUP_ITERATIONS": Entry(selfbench_entries.without_effect),
    "DYN_BENCHMARK_OUTPUT_PATH": Entry(selfbench_entries.without_effect),
    "DYN_FPM_BENCHMARK_OUTPUT_PATH": Entry(selfbench_entries.result_file_entry),
    "DYN_BENCHMARK_TIMEOUT": Entry(selfbench_entries.without_effect),
    "DYN_BENCHMARK_POWER_WINDOW_S": Entry(selfbench_entries.power_window_entry, shell=_REFUSED),
    "DYN_BENCH_CONTENT_SEED": Entry(
        selfbench_entries.seed_entry, field="content.seed", shell=_REFUSED, carrier=selfbench_entries.SEED_CARRIER
    ),
    "DYN_BENCH_PREFILL_CONTENT": Entry(
        _content_entry,
        field=selfbench_entries.CONTENT_FIELD,
        shell=_REFUSED,
        carrier="the content is given by --fpm-content or as an entry of K8sConfig.extra_env under the same name",
    ),
    "DYN_BENCH_POOL_TAG": Entry(_refused_entry, shell=_REFUSED, why="it is not supported"),
    "DYN_BENCH_PREFILL_REAL_SEED": _state_row("state.prefill_prefix", selfbench_contract.STATE_REAL),
    _WARM_UP_NAME: _state_row(_DECODE_CONTEXT_FIELD, selfbench_contract.AUTO),
    "DYN_BENCH_KV_WARMUP_DATASET": selfbench_entries.dataset_row(selfbench_entries.dataset_address_entry, "uri"),
    "DYN_BENCH_KV_WARMUP_SHA256": selfbench_entries.dataset_row(selfbench_entries.dataset_digest_entry, "sha256"),
    "DYN_BENCH_KV_WARMUP_CACHE_DIR": selfbench_entries.dataset_row(selfbench_entries.dataset_folder_entry, "cache_dir"),
    "DYN_BENCH_GIANT_KV_REPEATS": Entry(
        _repeats_entry, field="measurement.decode_repeats", shell=_REFUSED, carrier=_ENTRY_CARRIER
    ),
    "DYN_BENCH_GIANT_KV_THRESHOLD": _option_row(_REPEAT_THRESHOLD_OPTION),
    _GC_POLICY_NAME: Entry(_gc_policy_entry, field="measurement.gc_policy", shell=_REFUSED, carrier=_ENTRY_CARRIER),
    "DYN_FPM_GC_FREEZE_INTERVAL_S": _option_row(_GC_INTERVAL_OPTION),
    "DYN_FPM_WORKER_ID": Entry(
        selfbench_entries.label_entry,
        field="run.label",
        shell=_REFUSED,
        carrier=selfbench_entries.LABEL_CARRIER,
    ),
    "DYN_FORWARDPASS_METRIC_PORT": Entry(selfbench_entries.port_entry),
    "DYN_BENCHMARK_TIMING_SOURCE": Entry(selfbench_entries.without_effect),
}

# What an operator does about a key of the command in the pod spec (``selfbench_api.CHANNEL_POD_COMMAND``).
_COMMAND_WAY = (
    "Remove it; a setting of the engine is given by an option of the collector where there is one, the share of "
    "GPU memory by --fpm-gpu-memory-utilization, and a variable of the pod as an entry of K8sConfig.extra_env"
)


def _collector_caps(*, new_token_cap: bool) -> dict[tuple[str, bool, bool], frozenset[str]]:
    """The caps that the collector's list of a cell sets, by phase, smoke and points file (runner.py
    ``_cell_generator_overrides``; a test holds the table to the lists). ``new_token_cap`` says whether the plan has a
    list of capture sizes for prefill, from which the collector takes the cap of the new-token axis."""
    formal = ("prefill_cached_token_samples", *(("prefill_new_token_samples",) if new_token_cap else ()))
    smoke = ("prefill_new_token_samples", "prefill_cached_token_samples", "prefill_batch_size_samples")
    return {
        (_PREFILL, False, False): selfbench_entries.caps(*formal),
        (_PREFILL, True, False): selfbench_entries.caps(*smoke),
        (_PREFILL, False, True): selfbench_entries.caps(*formal),
        (_DECODE, False, False): selfbench_entries.caps(),
        (_DECODE, True, False): selfbench_entries.caps("decode_context_token_samples", "decode_batch_size_samples"),
        (_DECODE, False, True): selfbench_entries.caps(),
    }


def _entry_table(*, new_token_cap: bool = True, needs_real_context: str | None = None) -> EntryTable:
    """The table of the names for one plan or one cell.

    ``new_token_cap`` is read for a plan alone (``_collector_caps``): a cell reads the caps of its own list.
    ``needs_real_context`` is why its decode cells cannot be published with a synthetic context, or None where they
    can: the warm-up switch is then refused for a word that switches it off, as ``--fpm-state synthetic`` is.
    """
    rows = _OPERATOR_ENTRIES
    if needs_real_context is not None:

        def warm_up_entry(name: str, row: Entry, value: str | None, context: Context) -> Decision:
            decision = selfbench_entries.state_entry(name, row, value, context)
            if decision.value == selfbench_contract.STATE_SYNTHETIC and context.kind.phase == _DECODE:
                return selfbench_entries.refused(needs_real_context, "Remove it, or set it to on")
            return decision

        rows = {**rows, _WARM_UP_NAME: dataclasses.replace(rows[_WARM_UP_NAME], rule=warm_up_entry)}
    return EntryTable(
        cell="a vLLM cell",
        rows=rows,
        collector_caps=_collector_caps(new_token_cap=new_token_cap),
        # The grid calls a cap as the request does.
        cap_names={name: name for name in _DEFAULT_CAPS},
        sends_text=_sends_text,
        command_way=_COMMAND_WAY,
        leading_fields=(_DECODE_CONTEXT_FIELD, selfbench_entries.CONTENT_FIELD),
    )


_EXPERT_CONTEXT = (
    "a decode cell of a model with expert layers on more than one GPU is published with a computed context alone: the "
    "routing of its tokens to the experts depends on the content"
)
_UNKNOWN_CACHE = (
    "config.json does not describe the cache of this model, and a fabricated state does not stand for a computed one"
)


def _needs_real_context(capability: ModelCapabilityProfile, strategies: Sequence[str]) -> str | None:
    """Why the decode cells of a plan need a computed context, or None. ``strategies`` are those of its cells."""
    if KVWARM_STRATEGIES.intersection(strategies):
        return _EXPERT_CONTEXT
    return _UNKNOWN_CACHE if _unknown_cache_layout(capability) else None


def _environment_lists(deployment: Mapping[str, Any]) -> Iterator[tuple[str, dict[Any, Any]]]:
    """The two lists of ``K8sConfig`` that give the worker its variables, each as name to value, with its channel."""
    container = (deployment.get("worker_extra_pod_spec") or {}).get("mainContainer") or {}
    for channel, items in (
        (CHANNEL_EXTRA_ENV, deployment.get("extra_env")),
        (CHANNEL_POD_SPEC, container.get("env")),
    ):
        yield channel, {item.get("name"): item.get("value") for item in items or [] if isinstance(item, dict)}


def _gc_interval_problem(options: FPMCollectionOptions, entries: Sequence[OperatorEntry]) -> str | None:
    """Why the option for the interval of the garbage collection has nothing to act on, or None.

    The pod holds the same rule (``vllmbench_rules.option_problem``). An entry that does not hold its value is left to
    the cell.
    """
    if (options.engine_options or {}).get(_GC_INTERVAL_OPTION) is None:
        return None
    given = [entry.value for entry in entries if entry.channel == CHANNEL_EXTRA_ENV and entry.name == _GC_POLICY_NAME]
    if any(value is None or _gc_policy(value) == _GC_FREEZE for value in given):
        return None
    return (
        f"--fpm-engine-option {_GC_INTERVAL_OPTION} is read only with the garbage-collection policy {_GC_FREEZE}: give "
        f"the entry {_GC_POLICY_NAME}={_GC_FREEZE} of {CHANNEL_EXTRA_ENV}, or leave the option out"
    )


# ---------------------------------------------------------------------------------------------------------------
# The results of a cell
# ---------------------------------------------------------------------------------------------------------------


# The words of the scheduler for why a run computes no decode context.
_SKIP_REASONS = (
    vllmbench_rules.SKIP_FLAG_OFF,
    vllmbench_rules.SKIP_DENSE_MODEL_CONTENT_INSENSITIVE,
    vllmbench_rules.SKIP_PREFIX_CACHING_DISABLED,
    vllmbench_rules.SKIP_HYBRID_STATE_LAYERS_UNSUPPORTED,
    vllmbench_rules.SKIP_RANDOM_STATE_MANAGER_UNRESOLVED,
)


def _warm_up_problem(planning: Mapping[str, Any]) -> str | None:
    """What the planned warm-up of a result says that no run of the launcher says, or None.

    How the decode rows are published follows from these words: another reason than those of the scheduler could make
    a fabricated context count as a measured one, and shared chains are computed through the prefix cache alone.
    """
    strategy, reason = planning["warmup"]["strategy"], planning["warmup"]["skip_reason"]
    if reason is not None and reason not in _SKIP_REASONS:
        return f"skip_reason is {reason!r}"
    if strategy == vllmbench_grid.STRATEGY_SHARED and planning["cache"]["prefix_caching"] is not True:
        return f"strategy is {strategy!r}, and the engine ran without prefix caching"
    return None


def _hold_warmed_points(result: Mapping[str, Any], rank: int) -> None:
    """Refuse a decode row that claims a computed context for a point whose context the run did not plan to compute.

    The reverse is no contradiction: a planned warm-up can fail, and its points are then measured on a synthetic
    context and say so.
    """
    from . import selfbench_host

    real = selfbench_contract.REAL_STATE_STAMPS[_DECODE]
    points = [row["point"] for row in result["results"] if real in row["point"]["sample_reasons"]]
    if not points:
        return
    try:
        plan = vllmbench_grid.plan(result["grid"]["inputs"])
    except ValueError as error:
        rules = vllmbench_rules.RULES
        raise ValueError(
            selfbench_host.refusal("grid_inputs", rank=rank, rules=rules.name, version=rules.version, error=error)
        ) from error
    unplanned = [
        point["benchmark_id"] for point in points if not plan.covers(point["batch_size"], point["total_kv_read_tokens"])
    ]
    if unplanned:
        raise ValueError(selfbench_host.refusal("unplanned_context", rank=rank, points=unplanned))


class VllmBackend:
    """vLLM, measured by the launcher of ``runtime/`` (``selfbench_api.Backend``)."""

    name = vllmbench_rules.BACKEND
    distribution = "vllm"
    rules = vllmbench_rules.RULES
    # A scheduler class of the launcher admits each point in the running engine, as Dynamo's scheduler does.
    point_generation = PointGeneration(
        owner="collector.fpm_forward.runtime.vllmbench_scheduler.VllmBenchScheduler",
        point_admission="vllmbench_live_scheduler",
        precondition="vllm_engine_initialized",
    )
    # Deviation note (no power window).
    # What differs: a plan of Dynamo's vLLM worker measures the GPU power of each point by default (--fpm-measure-power,
    # Dynamo's --benchmark-power-window-s). The launcher has no power window, so a plan of this producer measures none,
    # on every system: the option is off by default and refused when it is given (``check_plan_inputs``).
    # Direction of the error: none in a table. Its rows carry no power, as those of a campaign that was collected with
    # --no-fpm-measure-power.
    # Why refused and not ignored: a plan that held measure_power would say its rows carry power when they carry none.
    # How to retire it: give the launcher a power window that writes the power block of the contract.
    power_by_default = False
    power_measurement_policy = None
    # No plan of this producer runs without graphs, and the launcher dumps no resolved configuration. The key is the
    # one of Dynamo's worker, so a plan document reads the same for either producer.
    eager_marker = "config.engine_args.enforce_eager"
    # Without expert parallelism vLLM gives every tensor-parallel rank a slice of each expert, which is pure TP.
    moe_pure_tp = True

    def capabilities(self, version: str | None) -> dict[str, Any]:
        """vLLM's capability table at one release."""
        return vllmbench_rules.capabilities(version)

    def check_plan_inputs(
        self,
        *,
        options: FPMCollectionOptions,
        collector_config: dict[str, Any],
        fpm_profile: object,
        runtime_instrumentation: object,
        runtime_launch: object,
        runtime_configuration: str,
    ) -> None:
        """Refuse the inputs of a plan that a cell of the launcher cannot take, before the model is resolved.

        Whatever only Dynamo's vLLM worker serves is refused here by its option, with the producer that serves it. An
        FPM profile is taken; one with speculative decoding is refused by the planner for either producer. The clock of
        the plan is held against the release by ``FPMCollectionOptions.resolve_timing_source``, behind this check.
        """
        if options.measure_power:
            raise _dynamo_serves(
                "--fpm-measure-power",
                "AISim's vLLM launcher has no power window, so its plans measure no power and their rows carry no "
                f"power_w; leave the option out, or collect power with {USE_DYNAMO_PRODUCER}",
            )
        for flag, given in (
            ("--fpm-runtime-instrumentation", runtime_instrumentation is not None),
            ("--fpm-runtime-launch", runtime_launch is not None),
            ("--fpm-runtime-configuration", runtime_configuration != "collection"),
        ):
            if given:
                raise _dynamo_serves(
                    flag,
                    "the scheduler class of an instrumentation bundle is a subclass of Dynamo's vLLM scheduler, which "
                    f"the launcher does not run; collect with {USE_DYNAMO_PRODUCER}",
                )
        for flag, given in (
            ("--fpm-moe-backend", options.moe_backend not in _NO_PIN),
            ("--fpm-enable-eplb", options.enable_eplb not in _NO_PIN),
        ):
            if given:
                # The collector holds every pinned setting against that dump (database.py
                # ``_observed_backend_markers``), so the cell would run and then fail its publication.
                raise _dynamo_serves(
                    flag,
                    "the collector verifies a pinned engine setting against the resolved-config dump that Dynamo's "
                    f"vLLM worker writes, and the launcher writes none; collect with {USE_DYNAMO_PRODUCER}",
                )
        if options.attention_backend not in _NO_PIN:
            raise _dynamo_serves(
                "--fpm-attention-backend",
                "the collector pins an attention backend for Kimi K3.1 alone, whose collection needs Dynamo's vLLM "
                f"worker; leave the option out, or collect that model with {USE_DYNAMO_PRODUCER}",
            )
        if options.enable_wideep not in _NO_PIN:
            raise ValueError("--fpm-enable-wideep is not collectable on vLLM: wide EP is a setting of SGLang")
        if options.enforce_eager:
            raise _dynamo_serves(
                "--fpm-enforce-eager",
                "the launcher measures with CUDA graphs; leave the option out, or --fpm-graph-policy disabled, which "
                "stands for it. The one model that is collected without them, DeepSeek-V4.1, is collected with "
                f"{USE_DYNAMO_PRODUCER}",
            )
        if options.decoder_replay:
            raise _dynamo_serves(
                "--fpm-decoder-replay",
                f"the launcher measures autoregressive steps only; collect with {USE_DYNAMO_PRODUCER}",
            )

        # Deviation note (one launcher, several vLLM releases, none of them the operator pin).
        # What differs: the collector pins one release per backend and op, with one module for each
        # (framework_manifest.yaml). The launcher starts on every release from ``MIN_SUPPORTED_RELEASE`` on, with
        # branches for what differs between them, and warns on one that is not among its tested ones. A plan
        # therefore names its one release here: the release is part of the plan hash, and the pod refuses another
        # installed version before the engine starts, on every system.
        # Direction of the error: none in a table, whose rows carry the release that ran.
        # How to retire it: pin the launcher to the release of the operator tables.
        version = collector_config.get("runtime_backend_version")
        floor = ".".join(map(str, vllmbench_rules.MIN_SUPPORTED_RELEASE))
        if version is None:
            raise ValueError(
                f"{USE_AISIM_PRODUCER} requires --fpm-runtime-backend-version, the vLLM release of the image ({floor} "
                "or later)"
            )
        table = self.capabilities(version)
        refusal = selfbench_contract.capability_refusal(table, "target.backend_version", version)
        if refusal is not None and vllmbench_timing.parse_version(version) is None:
            raise ValueError(f"--fpm-runtime-backend-version: {refusal}")
        if refusal is not None:
            raise _dynamo_serves(
                f"vLLM {version}",
                f"AISim's vLLM launcher starts on vLLM {floor} or later; collect an older release with "
                f"{USE_DYNAMO_PRODUCER}",
            )
        if _REPORTED_VERSION.match(version) is None:
            # The pod compares the text with the one of the installed package, so every cell would end there.
            raise ValueError(
                f"--fpm-runtime-backend-version {version} is no version text of an installed vLLM: give it as "
                "vllm.__version__ prints it, for example 0.35.0"
            )
        if options.benchmark_points_json is not None:
            # The pod holds the file to the same rules before it builds an engine. Whether a point fits the engine is
            # decided there, once its limits are known.
            found = vllmbench_grid.manifest_refusal(options.benchmark_points_json, list(options.workload_kinds))
            _refuse(selfbench_contract.capability_refusal(table, vllmbench_rules.FEATURE_POINTS_FILE, found))

    def _plan_requests(
        self,
        *,
        backend_version: str | None,
        capability: ModelCapabilityProfile,
        topologies: Sequence[ParallelTopology],
        options: FPMCollectionOptions | None,
    ) -> Iterator[dict[str, Any]]:
        """A request for each kind of cell of a plan, with what the plan asks of it. No cell exists where a plan is
        checked, so the fields that only a cell has hold a stand-in, and no rule reads those."""
        asked = {} if options is None else options.selfbench_request()
        experts = _has_expert_layers(capability)
        for phase in selfbench_contract.PHASES if options is None else options.workload_kinds:
            for topology in topologies:
                for label in capability.dtype.kv_cache_dtypes:
                    document: dict[str, Any] = {
                        "schema": selfbench_contract.REQUEST_SCHEMA,
                        "schema_version": selfbench_contract.REQUEST_SCHEMA_VERSION,
                        "run": {"cell_id": "plan", "plan_sha256": "0" * 64, "attempt_id": "plan"},
                        "target": {
                            "backend": self.name,
                            "backend_version": backend_version or "unknown",
                            "model": {
                                "path": "model",
                                "served_name": "model",
                                "revision": None,
                                "has_expert_layers": experts,
                            },
                            "layout": {**{axis: getattr(topology, axis) for axis in PARALLEL_AXES}, "nodes": 1},
                        },
                        "engine": {"kv_cache_dtype": label},
                        "workload": {"phases": [phase]},
                        # The policy comes with an entry, which ``check_plan_entries`` holds against the option.
                        "measurement": {"gc_policy": _GC_FREEZE},
                    }
                    for field, value in asked.items():
                        block, key = field.split(".")
                        held = {self.name: value} if field == "engine.options" else value
                        document.setdefault(block, {})[key] = held
                    yield document

    def check_plan(
        self,
        *,
        backend_version: str | None,
        capability: ModelCapabilityProfile,
        execution: tuple[str, ...],
        topologies: tuple[ParallelTopology, ...],
        options: FPMCollectionOptions | None = None,
    ) -> None:
        """Refuse a model, a cell or an option that the launcher cannot measure, before a cell is built.

        In this order: the models that Dynamo's worker alone collects; a model for which the planner and vLLM do not
        agree about expert layers; a layout that vLLM would run as another one; the engine options that are not an
        operator's to set; a word of ``--fpm-state`` that does not fit the model and its cells; and then a request of
        every kind of cell against the capability table and the rules of the pod. A plan whose decode rows direct
        timing will leave out is made, with a warning.
        """
        from .topology import topology_strategy

        _refuse_dynamo_bound_model(capability, execution)
        experts = _has_expert_layers(capability)
        if capability.is_moe and not experts:
            raise ValueError(
                "vLLM FPM collection does not support a model that the planner takes for one with expert layers, by "
                "the operators of its model cases (--model-cases), and in which vLLM finds none: its configuration has "
                f"a value for none of {', '.join(vllmbench_rules.EXPERT_KEYS)}"
            )
        for topology in topologies:
            _check_topology(topology, is_moe=capability.is_moe, has_expert_layers=experts)

        asked = {} if options is None else options.selfbench_request()
        self._check_engine_options(asked.get("engine.options") or {})
        strategies = [topology_strategy(topology, is_moe=capability.is_moe) for topology in topologies]
        phases = selfbench_contract.PHASES if options is None else options.workload_kinds
        state = asked.get(_DECODE_CONTEXT_FIELD)
        reason = self._state_option_problem(state, capability, strategies, phases)
        if reason is not None:
            raise ValueError(f"--fpm-state {state} is refused for this plan: {reason}")

        table = self.capabilities(backend_version)
        state_layers = False if _full_attention_alone(capability) else None
        for request in self._plan_requests(
            backend_version=backend_version, capability=capability, topologies=topologies, options=options
        ):
            refusals = selfbench_contract.request_refusals(table, request)
            for refusal in (
                refusals[0]["message"] if refusals else None,
                vllmbench_rules.option_problem(request),
                vllmbench_rules.state_problem(request, has_expert_layers=experts, has_state_layers=state_layers),
            ):
                _refuse(_with_its_option(refusal, asked))

        if _DECODE in phases and state != selfbench_contract.STATE_SYNTHETIC:
            reason = fabricated_decode_reason(version=backend_version, capability=capability, strategies=strategies)
            if reason is not None:
                logger.warning("The decode rows of this plan: %s", reason)

    @staticmethod
    def _state_option_problem(
        state: str | None, capability: ModelCapabilityProfile, strategies: Sequence[str], phases: Sequence[str]
    ) -> str | None:
        """Why a word of ``--fpm-state`` does not fit the model and the cells of a plan, or None.

        The option gives both kinds of cached state one word, so the advice is to leave it out: each kind then gets
        the word that fits. The planner refuses the entry of the operator that asks for a synthetic prefix of an
        unknown cache (``_require_real_prefix_seeding``).
        """
        contract = selfbench_contract
        if state == contract.STATE_SYNTHETIC:
            reason = _needs_real_context(capability, strategies if _DECODE in phases else ())
            return None if reason is None else f"{reason}. Leave the option out"
        if state == contract.AUTO and _PREFILL in phases and _unknown_cache_layout(capability):
            # The word fabricates a prefix, except with one rank of a model with recurrent state.
            return f"{_UNKNOWN_CACHE}. Leave the option out: cached prefixes are then computed"
        if state != contract.STATE_REAL or _DECODE not in phases:
            return None
        if _full_attention_alone(capability):
            return (
                "a decode step of a dense model does not depend on the content of its context. Leave the option out: "
                "cached prefixes are then computed"
            )
        if _has_expert_layers(capability) and "single" in strategies and _whole_context_alone(capability):
            return (
                "a decode cell on one GPU runs without prefix caching, and no context of this model can be computed "
                "without it. Leave the option out, or plan larger cells alone with --fpm-gpu-counts"
            )
        return None

    def _check_engine_options(self, options: Mapping[str, Any]) -> None:
        """Refuse an engine option that is not an operator's to set, by its name."""
        others = sorted(set(options) - set(vllmbench_rules.OPERATOR_OPTIONS))
        own = [key for key in others if key in vllmbench_rules.OPTIONS]
        if own:
            why = "the collector sets it from the plan and the model"
        elif others:
            why = "the launcher has no such option"
        else:
            return
        raise ValueError(
            f"--fpm-engine-option {(own or others)[0]} is not supported with {USE_AISIM_PRODUCER}: {why}. The options "
            f"are {' and '.join(vllmbench_rules.OPERATOR_OPTIONS)}"
        )

    def check_plan_entries(
        self,
        entries: Sequence[OperatorEntry],
        *,
        options: FPMCollectionOptions,
        capability: ModelCapabilityProfile,
        smoke: bool,
    ) -> tuple[str, ...]:
        """Hold the variables an operator sets under retired names to the table of the names, for a whole plan
        (selfbench_entries.py ``check_plan_entries``), and the option that acts only beside one of them."""
        # A plan has a cell of a strategy that needs a computed context when its model has experts and it plans more
        # than one GPU. The topologies are not known here.
        strategies = tuple(KVWARM_STRATEGIES) if capability.is_moe and max(options.gpu_counts) > 1 else ()
        lines = selfbench_entries.check_plan_entries(
            _entry_table(
                new_token_cap=options.prefill_sampling.cudagraph_capture_sizes is not None,
                needs_real_context=_needs_real_context(capability, strategies),
            ),
            entries,
            options=options,
            smoke=smoke,
            expert_layers=_has_expert_layers(capability),
            state_layers=not _full_attention_alone(capability),
        )
        _refuse(_gc_interval_problem(options, entries))
        return lines

    def read_collector_flags(self, cli_args: Sequence[str]) -> dict[str, Any]:
        """What the collector's argument list of a cell gives the neutral fields of its request.

        The list is read flag by flag against the closed table ``_FLAGS``; a flag without a row and a flag that is
        given twice refuse the cell. The list also gives options of ``engine.options.vllm``. They are not returned:
        the host takes the whole value of a field from its last source, which is ``request_facts``, and that member
        reads the same list for them.
        """
        fields, _options = _request_parts(_read_words(cli_args))
        return fields

    def request_defaults(self) -> dict[str, Any]:
        """The fields of a request whose default is this backend's own.

        The cached prefix of a prefill point is computed, as the collector asks Dynamo's worker for it (config.py
        ``FPM_KV_WARMUP_DEFAULTS``).
        """
        return {
            **{f"{selfbench_entries.CAP_PREFIX}{name}": value for name, value in _DEFAULT_CAPS.items()},
            "run.time_budget_seconds": _TIME_BUDGET_SECONDS,
            "state.prefill_prefix": selfbench_contract.STATE_REAL,
        }

    def request_facts(self, plan: FPMCollectionPlan, cell: FPMCell) -> dict[str, Any]:
        """The fields of the request of a cell that no option of the plan, entry or default sets.

        ``engine.options.vllm`` is made whole here: the Generator's defaults for the model, the collector's argument
        list over them, flag by flag, and then what the operator gives. The list is that of a formal cell; a smoke
        differs in its caps and its token budget alone, which are no options.

        Deviation note (a prefill cell loses the compilation settings of its model).
        What differs: the collector gives a prefill cell with a list of capture sizes a ``--compilation-config`` of its
        own, which replaces that of the model's defaults whole. DeepSeek-V4 on GB200 has such defaults (mode, graph
        mode, custom operators and passes), so its prefill cells run with vLLM's own settings where AISim's serving
        deployment runs with the model's. Its decode cells keep them.
        Direction of the error: not known. Dynamo's worker is started in the same way, so the two producers agree.
        How to retire it: merge the two objects, after a comparison of both forms on the GPU.
        """
        from . import runner, selfbench_host

        clock = _REQUEST_CLOCKS.get(getattr(plan.options, "timing_source", None))
        if clock is None:
            raise _refused(f"the plan names no clock; plan again, or give {TIMING_SOURCE_OPTION}")
        overrides = runner._cell_generator_overrides(plan, cell, {}, smoke=False)
        listed = _read_words(overrides["params"]["agg"]["extra_cli_args"])
        defaults = _read_words(_model_defaults(plan.model_path, plan.system, plan.capability.architecture))
        fields, options = _request_parts({**defaults, **listed})
        lost = selfbench_host.differing_keys(fields, _request_parts(listed)[0])
        if lost:
            # Such a default would be left out of the command: the host reads these fields from the list alone.
            raise _refused(f"a default of the model {plan.model_path} sets {', '.join(lost)} of the request")
        options.update(plan.options.engine_options or {})
        return {
            "target.model.has_expert_layers": _has_expert_layers(plan.capability),
            "engine.options": {self.name: options},
            "measurement.clock": clock,
        }

    def read_cell_entries(
        self,
        entries: Sequence[OperatorEntry],
        *,
        plan: FPMCollectionPlan,
        cell: FPMCell,
        collector_fields: Mapping[str, Any],
    ) -> EntryReading:
        """What the variables an operator sets under retired names give ``cell``, by the table of the names
        (selfbench_entries.py ``read_cell_entries``)."""
        reading = selfbench_entries.read_cell_entries(
            _entry_table(needs_real_context=_needs_real_context(plan.capability, (cell.parallel_strategy,))),
            entries,
            plan=plan,
            cell=cell,
            collector_fields=collector_fields,
            expert_layers=_has_expert_layers(plan.capability),
            state_layers=not _full_attention_alone(plan.capability),
        )
        problem = _gc_interval_problem(plan.options, entries)
        if problem is not None:
            raise ValueError(f"cell {cell.cell_id}: {problem}")
        return reading

    def entries_notice(self, cell: FPMCell, channel: str, names: Sequence[str]) -> str:
        """The line for the entries ``names`` of ``channel`` that have no effect on ``cell``."""
        return selfbench_entries.cell_notice(_entry_table(), cell, channel, names)

    def sampling_facts(self, plan: FPMCollectionPlan, cell: FPMCell, *, generated: bool) -> dict[str, str]:
        """What the sampling record of a vLLM cell says beyond its request, under the keys of the other producer.

        A decode cell runs with prefix caching where its contexts are computed and without it elsewhere. The axis of
        a generated prefill grid follows the capture sizes, which the plan or the engine chooses.
        """
        from . import runner

        if cell.workload_kind == _DECODE:
            return {"decode_prefix_caching": runner._decode_prefix_caching_mode(plan, cell)}
        if generated:
            return {"prefill_cudagraph_policy": plan.options.prefill_sampling.cudagraph_policy}
        return {}

    def check_deployment(self, plan: FPMCollectionPlan, cell: FPMCell, generator_overrides: dict[str, Any]) -> None:
        """Refuse the deployment inputs of a cell that the launcher in a stock vLLM image cannot run with, before
        anything is rendered."""
        # The backend policy of a cell is merged over the inputs of the campaign.
        deployments = [
            source.get("K8sConfig") or {} for source in (cell.backend_policy.generator_overrides, generator_overrides)
        ]
        # On Slurm the image is --fpm-slurm-container-image and the manifest's is not used.
        if getattr(plan.options, "executor", "kubernetes") != "slurm" and not any(
            deployment.get("k8s_image") for deployment in deployments
        ):
            raise _refused(
                "K8sConfig.k8s_image must name the vLLM image of the cell (for example --generator-set "
                "K8sConfig.k8s_image=vllm/vllm-openai:v0.35.0); the Generator's default is a Dynamo vLLM image, which "
                f"is the image of {USE_DYNAMO_PRODUCER}"
            )
        for channel, entries in (found for deployment in deployments for found in _environment_lists(deployment)):
            for name in ADAPTERS_WITHOUT_POWER:
                if name in entries:
                    raise _refused(
                        f"{channel} holds {name}, the switch of an adapter of Dynamo's vLLM worker, which "
                        f"the launcher does not run; remove the entry, or collect with {USE_DYNAMO_PRODUCER}"
                    )
            # The pod holds the same rule before it builds the engine, and the request of a cell declares no variable.
            # An entry without a literal value, as one that stands for a variable of the caller, is left to the pod.
            stated = {name: value for name, value in entries.items() if isinstance(value, str)}
            refusals = vllmbench_rules.engine_variable_checks(stated, declared={})["messages"]
            if refusals:
                raise _refused(
                    f"the pod would refuse an entry of {channel}: {refusals[0]}. No option of the collector "
                    "declares a variable of the engine; remove the entry"
                )

    def render(self, request: dict[str, Any], infrastructure: Infrastructure) -> Launch:
        """The launch of one vLLM cell: the launcher's command with vLLM's arguments, and what the gate needs.

        Everything vLLM is started with is taken from ``request``, which is held against the capability table and the
        rules of the pod first, so a request that the pod would end before its first point is refused here with the
        same text. What the pod sets itself is not in the command: vLLM's iteration details, its CUDA graph metrics
        and the classes of the launcher.
        """
        from aisim.fpm_contract import FpmLaunchSpec

        text = selfbench_contract.request_text(request)
        read = selfbench_contract.read_request(request)
        target = read["target"]
        experts = target["model"]["has_expert_layers"]
        refusals = selfbench_contract.request_refusals(self.capabilities(target["backend_version"]), read)
        _refuse(refusals[0]["message"] if refusals else None)
        _refuse(vllmbench_rules.option_problem(read))
        _refuse(vllmbench_rules.state_problem(read, has_expert_layers=experts, has_state_layers=None))
        phases = read["workload"]["phases"]
        if len(phases) != 1:
            raise _refused(f"workload.phases {' and '.join(phases)}: a cell measures prefill or decode")
        layout = target["layout"]
        placed = {name: getattr(infrastructure.layout, name) for name in layout}
        if placed != layout:
            raise ValueError(
                f"the layout of the infrastructure, {placed}, is not target.layout of the request, {layout}"
            )

        argv = self._engine_argv(read)
        staging = infrastructure.staging_dir
        wait = read["run"]["time_budget_seconds"] + _WAIT_HEADROOM_SECONDS
        spec = FpmLaunchSpec(
            backend=self.name,
            phase=phases[0],
            output_path=read["run"]["output_path"],
            wait_timeout_seconds=wait,
            layout=infrastructure.layout,
            engine_command=(
                "python3",
                f"{staging}/{_LAUNCHER_FILENAME}",
                _REQUEST_FLAG,
                f"{staging}/{REQUEST_FILENAME}",
                _ARGUMENT_SEPARATOR,
                *argv,
            ),
            # The launcher ends by itself once its files are in place, and it runs on one node without etcd.
            exits_when_done=True,
            discovery="none",
            result_schema_versions=(selfbench_contract.RESULT_SCHEMA_VERSION,),
        )
        staged = [path.name for pattern in _STAGED_PATTERNS for path in sorted(_RUNTIME_DIR.glob(pattern))]
        return Launch(
            spec=spec,
            staged_files=(*staged, _OBSERVER_FILENAME, REQUEST_FILENAME),
            preflight_command=(
                "python3",
                f"{staging}/{_PREFLIGHT_FILENAME}",
                _REQUEST_FLAG,
                f"{staging}/{REQUEST_FILENAME}",
            ),
            host_timeout_seconds=max(_HOST_MINIMUM_SECONDS, wait + _HOST_LEAD_SECONDS),
            request_text=text,
            request_sha256=selfbench_contract.request_sha256(text),
            engine_argv=tuple(argv),
        )

    @staticmethod
    def _engine_argv(request: Mapping[str, Any]) -> list[str]:
        """vLLM's arguments for a request with its defaults, in one fixed order."""
        target, engine = request["target"], request["engine"]
        model, layout, limits = target["model"], target["layout"], engine["limits"]
        options = engine["options"].get(vllmbench_rules.BACKEND) or {}
        argv = ["--model", model["path"], "--served-model-name", model["served_name"]]
        argv += ["--tensor-parallel-size", str(layout["tp"])]
        if layout["dp"] > 1:
            # Without a backend vLLM looks for a Ray cluster in some setups.
            argv += ["--data-parallel-size", str(layout["dp"]), "--data-parallel-backend", _EXECUTOR_BACKEND]
        if layout["moe_ep"] > 1:
            argv += ["--enable-expert-parallel"]
        # Always given, so the pod can hold the label of the cell against the command.
        argv += ["--kv-cache-dtype", engine["kv_cache_dtype"]]
        if engine["memory_fraction"] is not None:
            argv += ["--gpu-memory-utilization", str(engine["memory_fraction"])]
        argv += ["--distributed-executor-backend", _EXECUTOR_BACKEND]
        argv += ["--distributed-timeout-seconds", _DISTRIBUTED_TIMEOUT_SECONDS, "--no-enable-log-requests"]
        if options.get("context_length_auto_fit"):
            argv += [_CONTEXT_FLAG, "-1"]
        elif limits["context_length"] is not None:
            argv += [_CONTEXT_FLAG, str(limits["context_length"])]
        if limits["max_num_batched_tokens"] is not None:
            argv += ["--max-num-batched-tokens", str(limits["max_num_batched_tokens"])]
        if limits["max_num_seqs"] is not None:
            argv += ["--max-num-seqs", str(limits["max_num_seqs"])]
        if not engine["prefix_cache"]:
            argv += ["--no-enable-prefix-caching"]
        if options.get("async_scheduling") is False:
            argv += ["--no-async-scheduling"]
        compilation = {key: value for key, value in (options.get("compilation") or {}).items() if value is not None}
        graphs = engine["graphs"]
        # ``option_problem`` has refused two lists that differ.
        sizes = graphs["prefill_token_sizes"] or graphs["decode_batch_sizes"]
        if sizes:
            compilation.update({_CAPTURE_SIZES: sizes, _LARGEST_CAPTURE_SIZE: max(sizes)})
        if compilation:
            argv += [_COMPILATION_FLAG, json.dumps(compilation, sort_keys=True, separators=(",", ":"))]
        if options.get("observer") is not None:
            worker, scheduler = vllmbench_rules.OBSERVERS[options["observer"]]
            argv += [_WORKER_FLAG, worker, _SCHEDULER_FLAG, scheduler]
        if options.get("trust_remote_code"):
            argv += ["--trust-remote-code"]
        for flag, key in (
            ("--reasoning-parser", "reasoning_parser"),
            ("--block-size", "block_size"),
            ("--moe-backend", "moe_backend"),
        ):
            if options.get(key) is not None:
                argv += [flag, str(options[key])]
        if options.get("flashinfer_autotune") is False:
            argv += ["--no-enable-flashinfer-autotune"]
        return argv

    def validate_evidence(self, evidence: CellEvidence, cell: FPMCell, plan: FPMCollectionPlan | None = None) -> None:
        """Refuse the results of a collected vLLM cell that are not what a cell of this producer publishes.

        The contract validator has accepted the rank results with vLLM's rules, and the host has held them to the
        request file, the record of the launch, the cell, the plan and the installed release (selfbench_host.py
        ``hold_evidence``). What is held here, in this order, each with a text of ``selfbench_host.refusal``:

        - The cell has no execution identity, and its recurrent state was not filled at random: no table takes the
          rows of either.
        - Every rank result publishes the time of the clock that the request asks for.
        - ``run.measured_seconds`` is the sum that the pod writes there (``selfbench_host.hold_measured_seconds``).
        - The request of a plan whose model the planner takes for one with expert layers says so, and the plan
          measures no power.
        - The points are those of the plan (``selfbench_host.hold_points``), each decode point of a file at the
          coordinate that its step measures.
        - Every rank says how its run ended, with complete GPU times where those are published.
        - ``grid.inputs`` is what the request and ``engine.native.planning`` give (``vllmbench_grid.grid_inputs``), and
          the planning says what the rest of the ``engine`` block says (``vllmbench_rules.planning_differences``) and
          plans a warm-up that the scheduler can plan (``_warm_up_problem``). The host then holds the rows to the grid
          of those inputs.
        - The step records are those of the launcher (``vllmbench_record.check_rows``), and the state of each row
          is the one that its stamp or the reason of the run gives. A synthetic decode row without either would be
          published as a row of an older producer. No row claims a computed context that the run did not plan.
        - A decode cell of a strategy whose contexts are computed (``KVWARM_STRATEGIES``) ran with computed ones.
        """
        from . import selfbench_host

        refusal = selfbench_host.refusal
        contract = selfbench_contract
        request = contract.read_request(evidence.request)
        results = evidence.rank_results
        if cell.execution_identity[0]:
            raise ValueError(refusal("execution_identity"))
        if (request["engine"]["options"].get(self.name) or {}).get("recurrent_state") == vllmbench_rules.STATE_RANDOM:
            raise ValueError(refusal("random_state"))

        clock = request["measurement"]["clock"]
        for rank, result in enumerate(results):
            timing = result["protocol"]["timing"]
            expected = _METRICS[timing["clock"] if clock == contract.AUTO else clock]
            if timing["metric"] != expected:
                raise ValueError(refusal("metric", rank=rank, found=timing["metric"], expected=expected))
        selfbench_host.hold_measured_seconds(results)

        experts = request["target"]["model"]["has_expert_layers"]
        if evidence.has_expert_layers is True and not experts:
            raise ValueError(refusal("expert_layers", found=experts))
        if evidence.measures_power is True:
            raise ValueError(refusal("no_power_window"))
        # A decode entry of a file stands for the coordinate that its step measures, which is the one a result holds.
        selfbench_host.hold_points(evidence, cell, measured_context=vllmbench_grid.steady_decode_tokens)

        gpu_time = results[0]["protocol"]["timing"]["metric"] == contract.METRIC_GPU_TIME
        for rank, result in enumerate(results):
            engine = result["engine"]
            planning = engine["native"]["planning"]
            if planning is None:
                raise ValueError(refusal("no_planning", rank=rank))
            for entry in engine["native"]["ranks"]:
                status = None if entry["end"] is None else entry["end"]["timing"]["status"]
                if status is None or (gpu_time and status != contract.TIMING_COMPLETE):
                    raise ValueError(refusal("rank_end", rank=rank, dp_rank=entry["dp_rank"], status=status))
            try:
                expected_inputs = vllmbench_grid.grid_inputs(request, planning)
            except (TypeError, ValueError) as error:
                raise ValueError(refusal("grid_planning_inputs", rank=rank, error=error)) from error
            differing = selfbench_host.differing_keys(result["grid"]["inputs"], expected_inputs)
            if differing:
                raise ValueError(refusal("grid_planning", rank=rank, keys=", ".join(differing)))
            differences = vllmbench_rules.planning_differences(engine)
            if differences:
                raise ValueError(refusal("planning_restated", rank=rank, differences="; ".join(differences)))
            problem = _warm_up_problem(planning)
            if problem is not None:
                raise ValueError(refusal("warm_up", rank=rank, problem=problem))

        context = results[0]["protocol"]["state"]["decode_context"]
        repeats = results[0]["grid"]["inputs"]["workload"]["decode_repeats"]
        try:
            rows = vllmbench_record.measurements_of(results)
            vllmbench_record.check_rows(rows, ranks=len(results), gpu_time=gpu_time, repeats=repeats)
            for row in rows:
                stated = (row["state"], row["state_method"])
                expected = vllmbench_record.row_state(row["point"], context["reason"])
                if stated != expected:
                    benchmark_id = row["point"]["benchmark_id"]
                    raise ValueError(f"benchmark_id={benchmark_id}: the state is {stated}, its point gives {expected}")
        except ValueError as error:
            raise ValueError(refusal("step_records", error=error)) from error
        for rank, result in enumerate(results):
            _hold_warmed_points(result, rank)
        if (
            cell.workload_kind == _DECODE
            and cell.parallel_strategy in KVWARM_STRATEGIES
            and context["resolved"] != contract.STATE_REAL
        ):
            raise ValueError(
                refusal(
                    "decode_context",
                    strategy=cell.parallel_strategy,
                    found=context["resolved"],
                    reason=context["reason"],
                )
            )

    def published_measurement(self, collection: NativeCollection) -> PublishedMeasurement:
        """How the rows of a vLLM cell publish its points: the GPU time of a step where vLLM timed it, else the wall
        time. Neither has a warm-up of its own or a repeat, and each policy has one clock."""
        from .database import SINGLE_SAMPLE_MEASUREMENT_POLICY, VLLM_SELFBENCH_CUDA_POLICY

        gpu_time = collection.measurement_metric == selfbench_contract.METRIC_GPU_TIME
        return PublishedMeasurement(
            metric=selfbench_contract.METRIC_GPU_TIME if gpu_time else selfbench_contract.METRIC_WALL_TIME,
            measurement_policy=VLLM_SELFBENCH_CUDA_POLICY if gpu_time else SINGLE_SAMPLE_MEASUREMENT_POLICY,
            warmup_repeats=0,
            measurement_repeats=1,
        )

    def check_campaign_reader(self, reader: str) -> None:
        """Refuse a reader of a collected campaign that does not read a vLLM campaign, with the text of the table."""
        table = self.capabilities(None)
        _refuse(selfbench_contract.capability_refusal(table, vllmbench_rules.FEATURE_CAMPAIGN_READER, reader))

    # The evidence of a cell is that of its workers and of its step records (vllm_evidence.py).

    def execution_evidence_basis(self, plan: FPMCollectionPlan) -> dict[str, Any]:
        from . import vllm_evidence

        return vllm_evidence.execution_evidence_basis(plan)

    def execution_evidence(
        self,
        plan: FPMCollectionPlan,
        cell: FPMCell,
        raw_root: Path,
        collection: NativeCollection,
        *,
        evidence_version: int = 2,
    ) -> dict[str, Any]:
        from . import vllm_evidence

        return vllm_evidence.execution_evidence(plan, cell, raw_root, collection, evidence_version=evidence_version)

    def measurement_evidence(
        self, cell: FPMCell, raw_root: Path, collection: NativeCollection, *, evidence_version: int = 2
    ) -> dict[str, Any]:
        from . import vllm_evidence

        return vllm_evidence.measurement_evidence(cell, raw_root, collection, evidence_version=evidence_version)

    def compare_measurements(
        self, reference: dict[str, Any], candidate: dict[str, Any], *, point_key: str, same_context: bool = True
    ) -> dict[str, Any]:
        from . import vllm_evidence

        return vllm_evidence.compare_measurements(reference, candidate, point_key=point_key, same_context=same_context)
