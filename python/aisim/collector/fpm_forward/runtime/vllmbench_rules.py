# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# The names and values of the engine options, the engine variables and what vLLM reads from them, and the way it
# cuts a list of capture sizes follow vLLM v0.35.0. See THIRD_PARTY_NOTICES.md.
# Source: https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914
# The test for expert layers with its four keys, the words of the skip reasons, the choice between a real and a
# synthetic prefill prefix and the capture size of a point follow ai-dynamo/dynamo (Apache-2.0,
# https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/instrumented_scheduler.py at
# 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.

"""vLLM's rules of AISim's self-benchmark: what a cell may ask for, what the engine must have resolved, what a
result must record.

This module runs inside the vLLM pod, where AISim is not installed, and on the collector host: standard library
only. It imports the contract module, ``vllmbench_grid`` and ``vllmbench_timing``, by their bare names in the pod
and as modules of this package on the host. It calls no vLLM and reads no environment variable and no file: every
value it decides on is handed to it.

Request
    ``capabilities`` is the table of what a vLLM cell refuses, in the form of the contract module, and
    ``OPTIONS`` its part for ``engine.options.vllm``. ``option_problem`` holds what a rule of one key cannot
    say. ``state_problem`` holds the state and the content of a request against the kind of its model.
What a run does with a request
    ``dataset_needed``, ``content_source`` and ``prefill_prefix`` settle the words that a request leaves open.
Engine
    ``fact_checks`` gives the rows of ``checks[]``, ``neutral_layout`` the six sizes of ``engine.layout``,
    ``engine_variable_checks`` the rows for the variables of the pod. ``validate_native`` holds the shape of
    ``engine.native``, and ``planning_differences`` its planning facts against the rest of the block.
Result
    ``protocol_refusal`` holds the ``protocol`` block against its request and its engine, and ``expected_graph``
    says which CUDA graph a point should run on.

``RULES`` puts these behind the names of ``selfbench_contract.BackendRules``. The grid itself and the name and
version of the rule set are those of ``vllmbench_grid``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping
from typing import Any

_SIBLINGS = ("selfbench_contract", "vllmbench_grid", "vllmbench_timing")
try:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import selfbench_contract as contract
    import vllmbench_grid
    import vllmbench_timing
except ModuleNotFoundError as error:
    # On the host this file is a module of a package. Only a sibling that is not found by its bare name leads
    # here; an import that fails inside a sibling is raised as it is.
    if not __package__ or error.name not in _SIBLINGS:
        raise
    from . import selfbench_contract as contract
    from . import vllmbench_grid, vllmbench_timing

# The backend's name: ``target.backend`` of a request, ``engine.name`` of a result and the key of its options.
BACKEND = "vllm"

# The oldest release the scheduler has branches for, as ``vllmbench_timing.parse_version`` reads a version.
MIN_SUPPORTED_RELEASE = (0, 33, 0)
# The releases that the benchmark was run on with a GPU, prefill and decode. Every other one from the floor on runs
# with a warning.
TESTED_RELEASES: tuple[str, ...] = ("0.33.0", "0.34.0", "0.35.0", "0.36.0")

# The clock words of a request and those of ``vllmbench_timing``, which the plan option and the scheduler use.
CLOCK_WORDS = {
    contract.AUTO: vllmbench_timing.TIMING_SOURCE_AUTO,
    contract.CLOCK_GPU: vllmbench_timing.TIMING_SOURCE_CUDA_EVENT,
    contract.CLOCK_HOST: vllmbench_timing.TIMING_SOURCE_HOST,
}

# A synthetic decode point with at least this many cached tokens is measured over the repeats of a warmed one.
DEFAULT_REPEAT_THRESHOLD_TOKENS = 1_000_000
# How often the garbage collection is frozen again under ``measurement.gc_policy`` = ``freeze``.
DEFAULT_GC_FREEZE_INTERVAL_SECONDS = 60.0

# Why a run warms no decode context (``warmup.skip_reason`` of the grid inputs).
SKIP_FLAG_OFF = "flag_off"  # the request asks for a synthetic decode context
SKIP_DENSE_MODEL_CONTENT_INSENSITIVE = "dense_model_content_insensitive"
SKIP_PREFIX_CACHING_DISABLED = "prefix_caching_disabled"
SKIP_HYBRID_STATE_LAYERS_UNSUPPORTED = "hybrid_state_layers_unsupported"
SKIP_RANDOM_STATE_MANAGER_UNRESOLVED = "random_state_manager_unresolved"

# The failure reasons of this backend beside those of the contract.
REASON_GPU_TIMING_INVALID = "vllm:gpu_timing_invalid"  # GPU timing was lost during the run
REASON_GPU_TIMING_UNAVAILABLE = "vllm:gpu_timing_unavailable"  # the request requires it, the engine has none
REASON_ENGINE_ENDED_EARLY = "vllm:engine_ended_early"
REASON_RANK_GRID_MISMATCH = "vllm:rank_grid_mismatch"
REASON_BENCHMARK_ABORTED = "vllm:benchmark_aborted"
REASON_NO_REPORT_BEFORE_LIMIT = "vllm:no_report_before_limit"
REASON_ENGINE_FACTS_UNREADABLE = "vllm:engine_facts_unreadable"
REASON_INJECTION_FAILED = "vllm:injection_failed"
REASON_STEP_RECORD_INVALID = "vllm:step_record_invalid"

# The class pair of each observer, worker and scheduler: the values of --worker-cls and --scheduler-cls.
OBSERVERS = {
    "execution": (
        "fpm_memory_worker.FpmExecutionWorker",
        "fpm_memory_vllmbench_scheduler.FpmExecutionVllmBenchScheduler",
    ),
    "memory": (
        "fpm_memory_worker.FpmResourceWorker",
        "fpm_memory_vllmbench_scheduler.FpmResourceVllmBenchScheduler",
    ),
}

# The words of ``engine.options.vllm.recurrent_state``.
STATE_NATIVE = "native"
STATE_RANDOM = "random"
STATE_HYBRID_LIVE = "hybrid_live"

# The config keys that say a model has expert layers.
EXPERT_KEYS = ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts")

# The keys of ``engine.native``. The first ten are what EngineCore says of itself, the others the launcher adds.
NATIVE_KEYS = (
    "scheduler",
    "parallel",
    "attention",
    "quantization",
    "kv_cache",
    "model",
    "graph",
    "speculative",
    "recurrent_state",
    "versions",
    "timing",
    "launcher",
    "planning",
    "ranks",
    "workers",
    "unobserved_ranks",
)
# The keys of ``engine.native.graph``. The guided checks of the host read some of them by these names.
GRAPH_KEYS = (
    "mode",
    "prefill_mode",
    "decode_mode",
    "max_capture_size",
    "capture_sizes",
    "prefill_capture_sizes",
    "decode_capture_sizes",
    "resolution",
)
# What ``engine.native.timing`` says of the GPU time of a run that has one.
TIMING_IDENTITY = {
    "source": vllmbench_timing.GPU_TIMING_SOURCE,
    "scope": vllmbench_timing.GPU_TIMING_SCOPE,
    "clock": vllmbench_timing.GPU_TIMING_CLOCK,
    "span": vllmbench_timing.GPU_TIMING_SPAN,
}
_TIMING_KEYS = ("requested", "enabled", "reason", *TIMING_IDENTITY)
_RANK_KEYS = ("dp_rank", "limits", "timing", "end")
_RANK_LIMIT_KEYS = ("max_model_len", "max_num_scheduled_tokens", "max_num_running_reqs", "num_gpu_blocks")
_RANK_TIMING_KEYS = ("enabled", "reason")
_END_KEYS = ("timing", "warmup_records", "kvwarm", "elapsed_seconds")
_END_TIMING_KEYS = ("status", "reason", "counters", "delivery_lag_steps", "flush")

_NO_GRAPH = "NONE"
_SHOWN_CHARACTERS = 200


def _shown(value: Any) -> str:
    """A value as a message shows it: JSON text, cut after 200 characters."""
    try:
        text = json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        text = type(value).__name__
    return text if len(text) <= _SHOWN_CHARACTERS else f"{text[:_SHOWN_CHARACTERS]}... ({len(text)} characters)"


def _is_size(value: Any) -> bool:
    """True for a whole number of at least 1. A bool is not a size although Python makes it an int."""
    return type(value) is int and value >= 1


def _phases(request: Mapping[str, Any]) -> list[str]:
    return request["workload"]["phases"]


def _own_options(request: Mapping[str, Any]) -> Mapping[str, Any]:
    return request["engine"]["options"].get(BACKEND) or {}


# ---------------------------------------------------------------------------------------------------------------
# Engine options
#
# ``engine.options.vllm``. Null and an absent key stand for vLLM's default. The table holds what a rule of the
# contract can say of one key; ``option_problem`` holds the types of the open keys and the rules that join two
# fields. "{field}", "{value}", "{key}" and "{reason}" are filled in by the contract module.
# ---------------------------------------------------------------------------------------------------------------

# The keys an operator may set with --fpm-engine-option. The collector sets the others from the plan.
OPERATOR_OPTIONS = ("repeat_threshold_tokens", "gc_freeze_interval_seconds")

_COMPILATION_MODES = [0, 1, 2, 3]
_CUDAGRAPH_MODES = [_NO_GRAPH, "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"]
_SWITCH_TEXT = "{field} must be true or false, got {value}"
_SIZE_TEXT = "{field} must be a whole number of at least 1, got {value}"


def _one_of_text(words: Any) -> str:
    return "{field} must be one of " + ", ".join(str(word) for word in words) + ", got {value}"


_COMPILATION = {
    "mode": {"values": [*_COMPILATION_MODES, None], "message": _one_of_text(_COMPILATION_MODES)},
    "cudagraph_mode": {"values": [*_CUDAGRAPH_MODES, None], "message": _one_of_text(_CUDAGRAPH_MODES)},
    "max_cudagraph_capture_size": {"minimum": 1, "message": _SIZE_TEXT},
    "custom_ops": {},
    "pass_config": {},
}
OPTIONS: dict[str, Any] = {
    "context_length_auto_fit": {"values": [True, False, None], "message": _SWITCH_TEXT},
    "block_size": {"minimum": 1, "message": _SIZE_TEXT},
    "trust_remote_code": {"values": [True, False, None], "message": _SWITCH_TEXT},
    "flashinfer_autotune": {
        "values": [False, None],
        "message": "{field} = {value} is not supported: false switches the autotuning off, and a cell that wants "
        "vLLM's default leaves the option out",
    },
    "moe_backend": {},
    "reasoning_parser": {},
    "compilation": [
        # A rule with "keys" refuses null like every other value that is no object, so an object is asked for.
        {
            "required_keys": [],
            "message": "{field} must be an object, got {value}; leave it out for vLLM's own settings",
        },
        {
            "keys": _COMPILATION,
            "message": "{field} does not accept the key {key}: the keys are " + ", ".join(_COMPILATION),
        },
    ],
    "async_scheduling": {
        "values": [False, None],
        "message": "{field} = {value} is not supported: false switches vLLM's async scheduling off, and a cell "
        "that wants vLLM's default leaves the option out",
    },
    "observer": {"values": [*OBSERVERS, None], "message": _one_of_text(OBSERVERS)},
    "recurrent_state": {
        "values": [STATE_NATIVE, STATE_RANDOM, STATE_HYBRID_LIVE, None],
        "message": _one_of_text((STATE_NATIVE, STATE_RANDOM, STATE_HYBRID_LIVE)),
    },
    "repeat_threshold_tokens": {
        "minimum": 0,
        "message": "{field} must be a whole number of at least 0, got {value}",
    },
    "gc_freeze_interval_seconds": {
        "minimum": 1,
        "message": "{field} must be a number of seconds of at least 1, got {value}",
    },
}


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _is_seconds(value: Any) -> bool:
    return type(value) in (int, float) and value >= 1


# The keys whose type no rule of the table can hold, each with its test and what it must be.
_OPTION_TYPES = {
    "block_size": (_is_size, "a whole number of at least 1"),
    "moe_backend": (_is_text, "a text that is not empty"),
    "reasoning_parser": (_is_text, "a text that is not empty"),
    "compilation": (lambda value: isinstance(value, Mapping), "an object"),
    "repeat_threshold_tokens": (lambda value: type(value) is int and value >= 0, "a whole number of at least 0"),
    "gc_freeze_interval_seconds": (_is_seconds, "a number of seconds of at least 1"),
}
_COMPILATION_TYPES = {
    "max_cudagraph_capture_size": (_is_size, "a whole number of at least 1"),
    "custom_ops": (lambda value: isinstance(value, list) and all(map(_is_text, value)), "a list of names"),
    "pass_config": (lambda value: isinstance(value, Mapping), "an object"),
}


def _type_problem(block: Mapping[str, Any], types: Mapping[str, Any], path: str) -> str | None:
    for key, (accepts, wanted) in types.items():
        value = block.get(key)
        if value is not None and not accepts(value):
            return f"{path}.{key} must be {wanted}, got {_shown(value)}"
    return None


def option_problem(request: Any) -> str | None:
    """What the capability table cannot say of ``engine.options.vllm`` and ``engine.graphs``, or None.

    The types of the keys come first, then the rules that join two fields. ``request`` is a request document,
    with or without its defaults.
    """
    request = contract.read_request(request)
    options, graphs = _own_options(request), request["engine"]["graphs"]
    path = f"engine.options.{BACKEND}"
    found = _type_problem(options, _OPTION_TYPES, path)
    if found is not None:
        return found
    compilation = options.get("compilation") or {}
    found = _type_problem(compilation, _COMPILATION_TYPES, f"{path}.compilation")
    if found is not None:
        return found

    lists = [graphs[key] for key in ("prefill_token_sizes", "decode_batch_sizes") if graphs[key] is not None]
    if len(lists) == 2 and set(lists[0]) != set(lists[1]):
        return (
            "engine.graphs: prefill_token_sizes and decode_batch_sizes differ, and a vLLM cell is started with one "
            "list, from which vLLM takes the capture sizes of both phases"
        )
    if lists and compilation.get("max_cudagraph_capture_size") is not None:
        return (
            f"{path}.compilation.max_cudagraph_capture_size: cannot be given beside a list of sizes in "
            "engine.graphs, whose largest size it is"
        )
    if options.get("context_length_auto_fit") and request["engine"]["limits"]["context_length"] is not None:
        return (
            f"{path}.context_length_auto_fit: cannot be given beside engine.limits.context_length: vLLM either "
            "takes the length or finds one that fits"
        )
    if options.get("gc_freeze_interval_seconds") is not None and request["measurement"]["gc_policy"] != "freeze":
        return f"{path}.gc_freeze_interval_seconds: is read only with measurement.gc_policy = freeze"
    state = options.get("recurrent_state")
    if state in (STATE_RANDOM, STATE_HYBRID_LIVE) and contract.PHASE_DECODE not in _phases(request):
        return f"{path}.recurrent_state: {state} prepares decode contexts, and the request has no decode phase"
    if state == STATE_RANDOM and options.get("observer") is not None:
        return (
            f"{path}.recurrent_state: {state} runs in a worker class of its own and cannot be combined with "
            f"{path}.observer, which sets another one"
        )
    return None


# ---------------------------------------------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------------------------------------------

# The names of the rules outside the request (``capabilities()["features"]``).
FEATURE_SPECULATIVE_DECODING = "speculative_decoding"  # whether the plan asks for speculative decoding
FEATURE_POINTS_FILE = "points_file"  # what ``vllmbench_grid.manifest_refusal`` says of the plan's points file
FEATURE_CAMPAIGN_READER = "campaign_reader"  # the name of the reader that loads the campaign
FEATURE_WORKER_OBSERVATION = "worker_observation"  # whether the observations of the workers are required
FEATURE_CPU_OBSERVATION = "cpu_observation"  # whether the observation of the CPUs of a cell is required

_KV_LABELS = ["auto", "bfloat16", "fp8"]
_FLOOR = ".".join(map(str, MIN_SUPPORTED_RELEASE))
_GPU_FLOOR = ".".join(map(str, vllmbench_timing.MIN_GPU_TIMING_VERSION))
_OLD_RELEASE_TEXT = f"vLLM {{value}} is not supported: the self-benchmark needs vLLM {_FLOOR} or later"
_NO_RELEASE_TEXT = (
    f"{{field}} = {{value}} is not the version of a vLLM release: the self-benchmark needs vLLM {_FLOOR} or later"
)
_GPU_CLOCK_TEXT = (
    f"{{field}} = {{value}} is not supported on this vLLM: its GPU iteration timing starts with release {_GPU_FLOOR}; "
    "ask for auto or host"
)
_CAP_TEXT = "{field} must be at least 2, got {value}: the axis needs its smallest and its largest value"
_AGREEMENT_TEXT = "{field} = {value} is not supported: a vLLM run measures every point once and has no agreement rule"

_FIELDS: dict[str, Any] = {
    "run.stop_grace_seconds": {
        "values": [contract.DEFAULT_STOP_GRACE_SECONDS],
        "message": "{field} = {value} is not supported: the gate of the pod gives a stopped engine "
        f"{contract.DEFAULT_STOP_GRACE_SECONDS} seconds, and that time is fixed",
    },
    "target.model.revision": {
        "values": [None],
        "message": "{field} = {value} is not supported: a vLLM run loads the checkpoint at the model path as it is",
    },
    "target.layout.pp": {"maximum": 1, "message": "pipeline parallelism is not supported ({field} = {value})"},
    "target.layout.cp": {"maximum": 1, "message": "context parallelism is not supported ({field} = {value})"},
    "target.layout.nodes": {
        "maximum": 1,
        "message": "more than one node is not supported ({field} = {value}): a vLLM run is one engine on one node",
    },
    "target.layout.dp": {
        "when": {"has_expert_layers": False},
        "maximum": 1,
        "message": "{field} = {value} is not supported for a model without expert layers: vLLM runs the "
        "data-parallel ranks of such a model as independent engines",
    },
    "engine.kv_cache_dtype": {
        "values": _KV_LABELS,
        "message": "{field} = {value} is not supported: the KV-cache labels of a vLLM cell are "
        + ", ".join(_KV_LABELS),
    },
    "engine.environment": {
        "keys": {
            "VLLM_BATCH_INVARIANT": {},
            "VLLM_USE_NCCL_SYMM_MEM": {"values": ["0", "1"], "message": "{field} must be 0 or 1, got {value}"},
            "VLLM_SSM_CONV_STATE_LAYOUT": {},
        },
        "message": "{field} declares {key}: a vLLM cell declares VLLM_BATCH_INVARIANT, VLLM_USE_NCCL_SYMM_MEM and "
        "VLLM_SSM_CONV_STATE_LAYOUT only",
    },
    "engine.graphs.policy": {
        "refused_values": [contract.GRAPHS_DISABLED],
        "message": "{field} = {value} is not supported: a vLLM run measures with CUDA graphs; leave "
        "--fpm-enforce-eager out",
    },
    "engine.options": {
        "keys": {
            BACKEND: {
                "keys": OPTIONS,
                "message": "{field} does not accept the option {key}: the options are " + ", ".join(OPTIONS),
            }
        },
        "message": "{field} holds options of {key}: a vLLM cell takes those of " + BACKEND + " only",
    },
    **{
        f"workload.points.caps.{name}": {"minimum": 2, "message": _CAP_TEXT}
        for name in (
            "prefill_new_token_samples",
            "prefill_cached_token_samples",
            "decode_context_token_samples",
            "decode_batch_size_samples",
        )
    },
    "workload.imbalanced": {
        "values": [False],
        "message": "{field} = {value} is not supported: the tokens of a point are split evenly over its requests",
    },
    "measurement.power_window_seconds": {
        "values": [None],
        "message": "{field} = {value} is not supported: a vLLM run has no power window; leave --fpm-measure-power out",
    },
    "measurement.point_timeout_seconds": {
        "values": [None],
        "message": "{field} = {value} is not supported: the time limits of a point are fixed in a vLLM run",
    },
    "measurement.on_point_failure": {
        "values": [contract.POINT_FAILURE_STOP],
        "message": "{field} = {value} is not supported: a vLLM run ends at the first point that fails and skips none",
    },
    "measurement.agreement.tolerance": {"values": [None], "message": _AGREEMENT_TEXT},
    "measurement.agreement.max_repeats": {"values": [0], "message": _AGREEMENT_TEXT},
}
_FEATURES: dict[str, Any] = {
    # Null says like false that the plan does not ask for it.
    FEATURE_SPECULATIVE_DECODING: {"values": [False, None], "message": "speculative decoding is not supported"},
    # The value is a sentence of the grid module, which bounds what it shows of the file.
    FEATURE_POINTS_FILE: {"values": [None], "message": "--fpm-benchmark-points-file cannot run on vLLM: {reason}"},
    FEATURE_CAMPAIGN_READER: {
        "values": ["onboard", "repeatability"],
        "message": "the {value} reader of a collected campaign does not read a campaign of the vLLM self-benchmark: "
        "check it with aisim onboard collect-fpm --check-readiness, and repeat its cells with "
        "--repeatability-source-campaign of python -m collector.fpm_forward",
    },
    # A vLLM cell always has the two observations. No reader asks for them yet.
    FEATURE_WORKER_OBSERVATION: {
        "values": [True],
        "message": "the execution evidence of a vLLM cell is the observation of its workers and cannot be left out",
    },
    FEATURE_CPU_OBSERVATION: {
        "values": [True],
        "message": "the execution evidence of a vLLM cell holds the CPUs of its processes and cannot leave them out",
    },
}


def capabilities(version: str | None = None) -> dict[str, Any]:
    """The capability table for one vLLM release (``selfbench_contract.check_capabilities``), a new copy each time.

    Two rows depend on the release: one refuses a release below ``MIN_SUPPORTED_RELEASE`` and a text that is no
    release, the other the GPU clock below the first release that times iterations, whose own pre-releases
    count as below. Without a version neither row is there.
    """
    fields = copy.deepcopy(_FIELDS)
    if version is not None:
        release = vllmbench_timing.parse_version(version)
        if release is None:
            fields["target.backend_version"] = {"values": [], "message": _NO_RELEASE_TEXT}
        elif release < MIN_SUPPORTED_RELEASE:
            fields["target.backend_version"] = {"values": [], "message": _OLD_RELEASE_TEXT}
        if not vllmbench_timing.supports_gpu_timing(version):
            fields["measurement.clock"] = {"refused_values": [contract.CLOCK_GPU], "message": _GPU_CLOCK_TEXT}
    return {"backend": BACKEND, "fields": fields, "features": copy.deepcopy(_FEATURES)}


# ---------------------------------------------------------------------------------------------------------------
# Model, content and state
# ---------------------------------------------------------------------------------------------------------------


def has_expert_layers(config: Any, text_config: Any = None) -> bool:
    """Whether one of ``EXPERT_KEYS`` is truthy on a model configuration or on its text configuration.

    Each of the two is a mapping, as a ``config.json`` is read, or an object, as vLLM holds it; None is passed
    over. A text configuration inside ``config`` is not looked for: the caller hands it over.
    """
    for part in (config, text_config):
        if part is None:
            continue
        if any(part.get(key) if isinstance(part, Mapping) else getattr(part, key, None) for key in EXPERT_KEYS):
            return True
    return False


def dataset_needed(request: Any, *, has_expert_layers: bool, has_state_layers: bool) -> bool:
    """Whether the launcher must fetch the dataset before the engine starts.

    True when the content is dataset text, by the request or because the model has expert layers, and when a
    decode context may be computed, which only the engine can settle (``content_source`` says what is then used).
    """
    request = contract.read_request(request)
    source = request["content"]["source"]
    if source == contract.CONTENT_DATASET_TEXT or (source == contract.AUTO and has_expert_layers):
        return True
    return (
        contract.PHASE_DECODE in _phases(request)
        and request["state"]["decode_context"] != contract.STATE_SYNTHETIC
        and (has_expert_layers or has_state_layers)
    )


def content_source(request: Any, *, has_expert_layers: bool, strategy: str) -> str:
    """The content of a run: the word of the request, or for ``auto`` the one that the model and the plan need.

    Dataset text where the routing of a token to its experts depends on it and where decode contexts are
    warmed (``strategy``, a word of ``vllmbench_grid``), else seeded token ids.
    """
    asked = contract.read_request(request)["content"]["source"]
    if asked != contract.AUTO:
        return asked
    if has_expert_layers or strategy != vllmbench_grid.STRATEGY_NONE:
        return contract.CONTENT_DATASET_TEXT
    return contract.CONTENT_SEEDED_TOKEN_IDS


def prefill_prefix(request: Any, *, has_state_layers: bool) -> str:
    """The state of the cached tokens of a prefill point: the word of the request, or what ``auto`` stands for.

    ``auto`` is real for a layout with recurrent state and one rank. A synthetic prefix carries no recurrent
    state, so the engine would report no hit on it. With several ranks it stays synthetic, because a rank that
    misses would stage its prefix again while the others wait at the barrier.
    """
    request = contract.read_request(request)
    asked = request["state"]["prefill_prefix"]
    if asked != contract.AUTO:
        return asked
    one_rank = request["target"]["layout"]["dp"] == 1
    return contract.STATE_REAL if has_state_layers and one_rank else contract.STATE_SYNTHETIC


def state_problem(request: Any, *, has_expert_layers: bool, has_state_layers: bool | None) -> str | None:
    """Why the decode context or the content of a request does not fit its model, or None.

    ``has_state_layers`` None says that the caller does not know: then nothing is refused that depends on it,
    and the pod asks again with the model that vLLM loaded.
    """
    request = contract.read_request(request)
    asked = request["state"]["decode_context"]
    if contract.PHASE_DECODE not in _phases(request) or asked == contract.STATE_SYNTHETIC:
        return None
    if asked == contract.STATE_REAL and not has_expert_layers and has_state_layers is False:
        return (
            "state.decode_context = real is not supported for a model without expert layers and without recurrent "
            "state: its decode step does not depend on the content of the context; ask for auto"
        )
    if request["content"]["source"] == contract.CONTENT_SEEDED_TOKEN_IDS and (has_expert_layers or has_state_layers):
        return (
            "content.source = seeded_token_ids cannot give the real decode context of this model, which is built "
            "from dataset text: ask for auto"
        )
    return None


# ---------------------------------------------------------------------------------------------------------------
# Layout and graphs
# ---------------------------------------------------------------------------------------------------------------


def neutral_layout(parallel: Mapping[str, Any], has_expert_layers: bool) -> dict[str, int]:
    """The six sizes of ``engine.layout``, in the terms of a request's layout, from ``engine.native.parallel``.

    vLLM names no size for its experts. A model without expert layers has the sizes 1 and 1. With expert
    parallelism the experts are spread over all ranks (``moe_ep`` = tp times dp), and without it every
    tensor-parallel rank holds a slice of each expert (``moe_tp`` = tp). Raises ``ValueError`` for a size that
    is no whole number of at least 1.
    """
    sizes = {}
    for name, key in (
        ("tp", "tensor_parallel_size"),
        ("pp", "pipeline_parallel_size"),
        ("dp", "data_parallel_size"),
        ("cp", "decode_context_parallel_size"),
    ):
        value = parallel.get(key)
        if not _is_size(value):
            raise ValueError(f"parallel.{key} must be a whole number of at least 1, got {_shown(value)}")
        sizes[name] = value
    if not has_expert_layers:
        return sizes | {"moe_tp": 1, "moe_ep": 1}
    if parallel.get("enable_expert_parallel"):
        return sizes | {"moe_tp": 1, "moe_ep": sizes["tp"] * sizes["dp"]}
    return sizes | {"moe_tp": sizes["tp"], "moe_ep": 1}


def expected_graph(point: Mapping[str, Any], graph: Mapping[str, Any]) -> dict[str, Any]:
    """The CUDA graph a planned point should run on, by ``engine.native.graph``.

    The size of a point is its new tokens for prefill and its batch size for decode. It runs on the smallest
    captured size that holds it, padded, and without a graph when there is none.

    One kind of prefill point runs on another graph than this says: with one new token behind a cached prefix in
    every request, vLLM takes the step for a decode step and runs it on a decode graph. And one kind of decode point:
    where one mode serves every step, a batch above the last decode size can run on a larger graph of a prefill size.
    The step record of a point says which graph ran.
    """
    phase = point["point_type"]
    if phase not in contract.PHASES:
        raise ValueError(f"point_type must be one of {contract.PHASES}, got {_shown(phase)}")
    size = point["total_prefill_tokens" if phase == contract.PHASE_PREFILL else "batch_size"]
    mode = graph[f"{phase}_mode"]
    fitting = [captured for captured in graph[f"{phase}_capture_sizes"] if captured >= size]
    if mode == _NO_GRAPH or not fitting:
        return {"expected_cudagraph_mode": _NO_GRAPH, "expected_capture_size": None, "padding_tokens": None}
    capture = min(fitting)
    return {"expected_cudagraph_mode": mode, "expected_capture_size": capture, "padding_tokens": capture - size}


def cut_decode_sizes(graph: Mapping[str, Any], max_num_seqs: int) -> dict[str, Any]:
    """``engine.native.graph`` with the decode sizes that a batch of at most ``max_num_seqs`` requests can run on.

    No decode batch holds more requests, so a larger graph of its own is never used. Where one mode serves every
    step, decode batches run on the graphs of the prefill sizes, and the largest ones are padded to the first size
    above the limit.
    """
    sizes = graph["decode_capture_sizes"]
    kept = sum(size <= max_num_seqs for size in sizes)
    if graph["decode_mode"] == graph["mode"] and max_num_seqs not in sizes:
        kept += 1
    return {**graph, "decode_capture_sizes": sizes[:kept]}


def added_capture_sizes(asked: Iterable[int], captured: Iterable[int], max_num_seqs: Any) -> set[int]:
    """The sizes vLLM captures although its list of sizes does not hold them, without the one it adds by rule.

    From 0.34.0 on vLLM makes the decode sizes from the list and cuts each one above ``max_num_seqs`` to that
    number, which then stands among the captured sizes too.
    """
    asked = set(asked)
    added = set(captured) - asked
    if _is_size(max_num_seqs) and max(asked, default=0) > max_num_seqs:
        added.discard(max_num_seqs)
    return added


# ---------------------------------------------------------------------------------------------------------------
# Fact rules
# ---------------------------------------------------------------------------------------------------------------


def _row(rule: str, verdict: str, requested: Any, resolved: Any, detail: str) -> dict[str, Any]:
    row = {"rule": rule, "verdict": verdict, "requested": requested, "resolved": resolved}
    return row if verdict == contract.VERDICT_PASS else row | {"detail": detail}


def _equal(rule: str, requested: Any, resolved: Any, detail: str) -> dict[str, Any]:
    # True is not 1 here, although Python compares them as equal.
    same = type(requested) is type(resolved) and requested == resolved
    return _row(rule, contract.VERDICT_PASS if same else contract.VERDICT_FAIL, requested, resolved, detail)


def _limit(rule: str, requested: int, resolved: Any) -> dict[str, Any]:
    if not _is_size(resolved):
        return _row(rule, contract.VERDICT_FAIL, requested, resolved, "vLLM resolved no limit of its own")
    if resolved > requested:
        return _row(rule, contract.VERDICT_FAIL, requested, resolved, "vLLM resolved a higher limit than was asked for")
    verdict = contract.VERDICT_PASS if resolved == requested else contract.VERDICT_ADJUSTED
    return _row(rule, verdict, requested, resolved, "vLLM resolved a lower limit; the grid ends at it")


def _graph_checks(
    request: Mapping[str, Any], graph: Mapping[str, Any], token_budget: Any, max_num_seqs: Any
) -> list[dict[str, Any]]:
    """The capture sizes of a request against those of vLLM, which drops the ones above its token budget."""
    rows = []
    if "capture_sizes" in graph:
        found = graph["capture_sizes"]
        for key in ("prefill_token_sizes", "decode_batch_sizes"):
            if request["engine"]["graphs"][key] is None:
                continue
            asked = sorted(set(request["engine"]["graphs"][key]))
            captured = set(found or ())
            missing, added = set(asked) - captured, added_capture_sizes(asked, captured, max_num_seqs)
            if added or not all(_is_size(token_budget) and size > token_budget for size in missing):
                verdict, detail = contract.VERDICT_FAIL, "vLLM captures other sizes than the request lists"
            else:
                verdict = contract.VERDICT_ADJUSTED if missing else contract.VERDICT_PASS
                detail = f"vLLM captures no size above its token budget of {token_budget}"
            rows.append(_row(f"graphs.{key}", verdict, asked, found, detail))
    asked = (_own_options(request).get("compilation") or {}).get("max_cudagraph_capture_size")
    if asked is not None and "max_capture_size" in graph:
        found = graph["max_capture_size"]
        if _is_size(found) and found < asked:
            verdict, detail = (
                contract.VERDICT_ADJUSTED,
                "vLLM cut the largest size to its token budget or its last size",
            )
        else:
            verdict = contract.VERDICT_PASS if found == asked else contract.VERDICT_FAIL
            detail = "vLLM resolved another largest capture size than was asked for"
        rows.append(_row("graphs.max_capture_size", verdict, asked, found, detail))
    return rows


def _clock_check(asked: str, timing: Mapping[str, Any]) -> dict[str, Any]:
    found = contract.CLOCK_GPU if timing["enabled"] else contract.CLOCK_HOST
    if asked == contract.CLOCK_GPU:
        detail = f"vLLM gives no GPU time for this run: {timing.get('reason')}"
    else:
        detail = "the request asks for the host clock, and the engine times its steps on the GPU"
    verdict = contract.VERDICT_PASS if asked in (contract.AUTO, found) else contract.VERDICT_FAIL
    return _row("measurement.clock", verdict, asked, found, detail)


def fact_checks(request: Any, engine: Any) -> list[dict[str, Any]]:
    """Hold what vLLM resolved against what the request asks for: the rows of ``checks[]``.

    ``engine`` is the ``engine`` block of a result as far as it is known: a rule whose resolved value is not a key
    of the block yet gives no row, and a key that is there with null is held like any other value. The rows are
    made again whenever a result is built and on the host, so they read only what is fixed before the first
    step: not the planning facts, not what a rank says at its end, and no protocol.
    """
    request = contract.read_request(request)
    target, asked = request["target"], request["engine"]
    native = engine.get("native") or {}
    model, kv_cache, limits = (engine.get(key) or {} for key in ("model", "kv_cache", "limits"))
    rows = []
    if "version" in engine:
        detail = "the installed vLLM is not the release that the cell is for"
        rows.append(_equal("release", target["backend_version"], engine["version"], detail))
    if "layout" in engine:
        sizes = ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep")
        requested, resolved = (
            {key: layout.get(key) for key in sizes} for layout in (target["layout"], engine["layout"])
        )
        rows.append(_equal("layout", requested, resolved, "vLLM runs another layout than that of the cell"))
    if "has_expert_layers" in model:
        detail = "the request and the model that vLLM loaded disagree about expert layers"
        requested, resolved = target["model"]["has_expert_layers"], model["has_expert_layers"]
        rows.append(_equal("model.has_expert_layers", requested, resolved, detail))
    if "argument" in kv_cache and asked["kv_cache_dtype"] != "auto":
        detail = "vLLM was given another KV cache dtype than the label of the cell"
        rows.append(_equal("kv_cache.argument", asked["kv_cache_dtype"], kv_cache["argument"], detail))
    if "prefix_cache" in kv_cache:
        detail = "the state of vLLM's prefix cache differs from the request"
        rows.append(_equal("kv_cache.prefix_cache", asked["prefix_cache"], kv_cache["prefix_cache"], detail))
    for key in ("max_num_batched_tokens", "max_num_seqs", "context_length"):
        if key in limits and asked["limits"][key] is not None:
            rows.append(_limit(f"limits.{key}", asked["limits"][key], limits[key]))
    scheduler = native.get("scheduler") or {}
    # Before the engine is built only the scheduler configuration says what the token budget is.
    budget = limits.get("max_num_batched_tokens", scheduler.get("max_num_batched_tokens"))
    rows.extend(_graph_checks(request, native.get("graph") or {}, budget, scheduler.get("max_num_seqs")))
    if _own_options(request).get("async_scheduling") is False and "async_scheduling" in scheduler:
        detail = "the cell is measured without vLLM's async scheduling"
        rows.append(_equal("scheduler.async_scheduling", False, scheduler["async_scheduling"], detail))
    launcher = native.get("launcher") or {}
    if "distributed_executor_backend" in launcher:
        detail = "the benchmark runs its model workers in processes of their own on this node"
        rows.append(_equal("executor", "mp", launcher["distributed_executor_backend"], detail))
    timing = native.get("timing") or {}
    if "enabled" in timing:
        rows.append(_clock_check(request["measurement"]["clock"], timing))
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Engine variables
# ---------------------------------------------------------------------------------------------------------------

# The variables of vLLM that can change a run. A result records their values as they are.
MEASUREMENT_ENV = (
    "VLLM_ENABLE_V1_MULTIPROCESSING",
    "VLLM_BATCH_INVARIANT",
    "VLLM_USE_NCCL_SYMM_MEM",
    "VLLM_SSM_CONV_STATE_LAYOUT",
)


def _variable_refusal(name: str, value: str | None, declared: bool) -> str | None:
    """Why the value of one variable of ``MEASUREMENT_ENV`` ends a run, or None. None is a variable that is not set."""
    if name not in MEASUREMENT_ENV:
        raise ValueError(f"{_shown(name)} is not a variable of {MEASUREMENT_ENV}")
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"the value of {name} must be text, got {type(value).__name__}")
    if name == "VLLM_ENABLE_V1_MULTIPROCESSING" and value != "1":
        return f"{name} must be 1 or unset, got {_shown(value)}: the benchmark needs the engine in its own process"
    if name == "VLLM_BATCH_INVARIANT" and value not in ("", "0") and not declared:
        return (
            f"{name} = {_shown(value)} changes how vLLM computes a step and is not declared: unset it, or declare it "
            "in engine.environment of the request"
        )
    if name == "VLLM_USE_NCCL_SYMM_MEM" and value not in ("0", "1"):
        return f"{name} must be 0, 1 or unset, got {_shown(value)}"
    return None


def engine_variable_checks(environment: Mapping[str, Any], declared: Mapping[str, Any]) -> dict[str, Any]:
    """Hold the variables of the pod against the rules of ``MEASUREMENT_ENV``.

    ``environment`` maps name to value, as the pod inherited it, and ``declared`` is ``engine.environment`` of the
    request. Returns ``{"checks": rows, "reason": word or None, "messages": texts}``: one row of ``checks[]`` named
    ``environment.<variable>`` for each variable that is set or declared, and with a refusal among them its text
    and the reason ``undeclared_engine_environment``, with which the run ends before the engine is built.
    """
    rows, messages = [], []
    for name in MEASUREMENT_ENV:
        if name not in environment and name not in declared:
            continue
        value = environment.get(name)
        refusal = _variable_refusal(name, value, name in declared)
        verdict = contract.VERDICT_PASS if refusal is None else contract.VERDICT_FAIL
        rows.append(_row(f"environment.{name}", verdict, declared.get(name), value, refusal or ""))
        if refusal is not None:
            messages.append(refusal)
    reason = contract.REASON_UNDECLARED_ENVIRONMENT if messages else None
    return {"checks": rows, "reason": reason, "messages": messages}


# ---------------------------------------------------------------------------------------------------------------
# The native block and the protocol
# ---------------------------------------------------------------------------------------------------------------


def _block(value: Any, path: str, keys: Any = None) -> Mapping[str, Any]:
    """``value`` as a mapping, with exactly ``keys`` when they are given."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{path}: must be an object, got {_shown(value)}")
    if keys is not None and set(value) != set(keys):
        missing = [key for key in keys if key not in value]
        unknown = sorted(str(key) for key in value if key not in keys)
        raise ValueError(f"{path}: must have exactly its keys; missing {_shown(missing)}, unknown {_shown(unknown)}")
    return value


def _items(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{path}: must be a list, got {_shown(value)}")
    return value


def _check_gate(timing: Mapping[str, Any], path: str) -> bool:
    """``enabled`` with the ``reason`` that stands exactly when it is false. Returns ``enabled``."""
    enabled, reason = timing["enabled"], timing["reason"]
    if type(enabled) is not bool:
        raise ValueError(f"{path}.enabled: must be true or false, got {_shown(enabled)}")
    if enabled != (reason is None) or not (reason is None or _is_text(reason)):
        raise ValueError(f"{path}.reason: must be a text exactly when no GPU time is taken, got {_shown(reason)}")
    return enabled


def _check_graph(graph: Any) -> None:
    block = _block(graph, "graph", GRAPH_KEYS)
    for key in ("mode", "prefill_mode", "decode_mode", "resolution"):
        if not _is_text(block[key]):
            raise ValueError(f"graph.{key}: must be text, got {_shown(block[key])}")
    if type(block["max_capture_size"]) is not int or block["max_capture_size"] < 0:
        raise ValueError(f"graph.max_capture_size: must be a whole number, got {_shown(block['max_capture_size'])}")
    for key in ("capture_sizes", "prefill_capture_sizes", "decode_capture_sizes"):
        if not all(map(_is_size, _items(block[key], f"graph.{key}"))):
            raise ValueError(f"graph.{key}: must be a list of sizes, got {_shown(block[key])}")


def _check_ranks(entries: Any, ranks: int) -> list[bool]:
    """The entries of ``ranks[]``. Returns for each rank whether it takes GPU times."""
    entries = _items(entries, "ranks")
    found = [entry.get("dp_rank") if isinstance(entry, Mapping) else None for entry in entries]
    if found != list(range(ranks)):
        raise ValueError(
            f"ranks: must hold one entry for each data-parallel rank, in order: {ranks} ranks, got {_shown(found)}"
        )
    enabled = []
    for rank, entry in enumerate(entries):
        path = f"ranks[{rank}]"
        _block(entry, path, _RANK_KEYS)
        for key, value in _block(entry["limits"], f"{path}.limits", _RANK_LIMIT_KEYS).items():
            if not _is_size(value):
                raise ValueError(f"{path}.limits.{key}: must be a whole number of at least 1, got {_shown(value)}")
        enabled.append(_check_gate(_block(entry["timing"], f"{path}.timing", _RANK_TIMING_KEYS), f"{path}.timing"))
        if entry["end"] is not None:
            end = _block(entry["end"], f"{path}.end", _END_KEYS)
            _block(end["timing"], f"{path}.end.timing", _END_TIMING_KEYS)
    return enabled


def _check_workers(workers: Any, unobserved: Any, ranks: int, per_rank: int) -> None:
    """Every rank has all its workers, in order, or is named as unobserved, and never both."""
    unobserved = _items(unobserved, "unobserved_ranks")
    if any(type(rank) is not int or not 0 <= rank < ranks for rank in unobserved) or unobserved != sorted(
        set(unobserved)
    ):
        raise ValueError(f"unobserved_ranks: must name data-parallel ranks, each once, in order: {_shown(unobserved)}")
    found: dict[int, list[Any]] = {rank: [] for rank in range(ranks)}
    for index, worker in enumerate(_items(workers, "workers")):
        rank = _block(worker, f"workers[{index}]").get("dp_rank")
        if type(rank) is not int or rank not in found:
            raise ValueError(f"workers[{index}].dp_rank: is {_shown(rank)}, outside the {ranks} ranks of the run")
        if any(found[later] for later in range(rank + 1, ranks)):
            raise ValueError(f"workers[{index}]: must be sorted by dp_rank")
        found[rank].append(worker.get("worker_rank"))
    for rank, answers in found.items():
        complete = answers == list(range(per_rank))
        if complete and rank in unobserved:
            raise ValueError(f"unobserved_ranks: names rank {rank}, whose {per_rank} workers all answered")
        if not complete and rank not in unobserved:
            raise ValueError(
                f"workers: rank {rank} has the workers {_shown(answers)} of {per_rank} and is not named in "
                "unobserved_ranks"
            )


def validate_native(native: Any) -> None:
    """Raise ``ValueError`` unless ``native`` has the shape of the ``engine.native`` block of a vLLM result.

    It is asked about failed results too, whose run can have ended at any point: ``planning`` is null until the
    ranks agreed on their grid, and ``end`` of a rank until the rank said how it ended.
    """
    if not isinstance(native, Mapping) or set(native) != set(NATIVE_KEYS):
        # Said without a path of its own: the contract module puts the place of the block in front.
        given = set(native) if isinstance(native, Mapping) else set()
        differing = sorted(str(key) for key in given ^ set(NATIVE_KEYS))
        raise ValueError(f"must have exactly the keys {', '.join(NATIVE_KEYS)}; differing: {_shown(differing)}")
    for key in ("scheduler", "parallel", "attention", "quantization", "kv_cache", "recurrent_state", "versions"):
        _block(native[key], key)
    _block(native["launcher"], "launcher")
    model = _block(native["model"], "model")
    for key in ("has_expert_layers", "has_state_layers"):
        if type(model.get(key)) is not bool:
            raise ValueError(f"model.{key}: must be true or false, got {_shown(model.get(key))}")
    if native["speculative"] is not None:
        _block(native["speculative"], "speculative")
    _check_graph(native["graph"])

    timing = _block(native["timing"], "timing", _TIMING_KEYS)
    enabled = _check_gate(timing, "timing")
    if not _is_text(timing["requested"]) or timing["requested"] not in CLOCK_WORDS:
        raise ValueError(
            f"timing.requested: must be one of {', '.join(CLOCK_WORDS)}, got {_shown(timing['requested'])}"
        )
    for key, word in TIMING_IDENTITY.items():
        expected = word if enabled else None
        if timing[key] != expected:
            raise ValueError(f"timing.{key}: must be {_shown(expected)}, got {_shown(timing[key])}")

    sizes = {}
    for key in ("data_parallel_size", "tensor_parallel_size", "pipeline_parallel_size"):
        sizes[key] = native["parallel"].get(key)
        if not _is_size(sizes[key]):
            raise ValueError(f"parallel.{key}: must be a whole number of at least 1, got {_shown(sizes[key])}")
    ranks = sizes["data_parallel_size"]
    if all(_check_ranks(native["ranks"], ranks)) != enabled:
        raise ValueError("timing.enabled: must be true exactly when every rank takes GPU times")
    per_rank = sizes["tensor_parallel_size"] * sizes["pipeline_parallel_size"]
    _check_workers(native["workers"], native["unobserved_ranks"], ranks, per_rank)
    if native["planning"] is not None:
        planning = _block(native["planning"], "planning", vllmbench_grid.PLANNING_KEYS)
        _block(planning["warmup"], "planning.warmup", ("strategy", "skip_reason"))


# The planning facts that restate another fact of the ``engine`` block, each with the place of that fact.
_RESTATED_FACTS = (
    ("limits.max_num_scheduled_tokens", "limits.max_num_batched_tokens"),
    ("limits.max_num_running_reqs", "limits.max_num_seqs"),
    ("limits.max_model_len", "limits.context_length"),
    ("cache.block_tokens", "limits.kv_block_tokens"),
    ("cache.prefix_caching", "native.kv_cache.enable_prefix_caching"),
    ("cache.long_prefill_token_threshold", "native.scheduler.long_prefill_token_threshold"),
    ("graphs.prefill_mode", "native.graph.prefill_mode"),
    ("graphs.decode_mode", "native.graph.decode_mode"),
    ("graphs.prefill_sizes", "native.graph.prefill_capture_sizes"),
    ("graphs.decode_sizes", "native.graph.decode_capture_sizes"),
)


def _at(block: Mapping[str, Any], path: str) -> Any:
    for key in path.split("."):
        block = block.get(key) if isinstance(block, Mapping) else None
    return block


def planning_differences(engine: Mapping[str, Any]) -> list[str]:
    """Where ``engine.native.planning`` contradicts the rest of the ``engine`` block, one text for each place.

    The host plans the grid of a result again from the planning facts. One that is wrong there gives another grid,
    and a result without most of its points would count as complete. ``engine`` has passed ``validate_native``, and
    its planning has the form that ``vllmbench_grid.grid_inputs`` holds.
    """
    native, planning = engine["native"], engine["native"]["planning"]
    limits, graphs = planning["limits"], planning["graphs"]
    # The planning lists every configured decode size, the graph block those that a batch of the run can use.
    graph = {**native["graph"], "decode_capture_sizes": graphs["decode_sizes"]}
    usable = cut_decode_sizes(graph, limits["max_num_running_reqs"])["decode_capture_sizes"]
    planned = {**planning, "graphs": {**graphs, "decode_sizes": usable}}
    texts = [
        f"engine.native.planning.{path} is {_shown(_at(planned, path))} and engine.{place} is "
        f"{_shown(_at(engine, place))}"
        for path, place in _RESTATED_FACTS
        if _at(planned, path) != _at(engine, place)
    ]
    for name, value in limits.items():
        # The usable blocks are what is free of a pool, the other limits are those of the smallest rank.
        source = name if name in _RANK_LIMIT_KEYS else "num_gpu_blocks"
        lowest = min(rank["limits"][source] for rank in native["ranks"])
        if value > lowest or (source == name and value != lowest):
            texts.append(
                f"engine.native.planning.limits.{name} is {value}, and the lowest {source} of a rank is {lowest}"
            )
    return texts


def protocol_refusal(request: Any, engine: Mapping[str, Any], protocol: Mapping[str, Any]) -> str | None:
    """Why the ``protocol`` block of a result contradicts its request and its ``engine`` block, or None.

    In this order: a request for the GPU clock got it; the clock of the rows is the one the engine reports; dataset
    text names its dataset; the real decode context of a model with expert or state layers was built from dataset
    text; and the record of the decode context gives the reason of the plan, which is there whenever no context is
    warmed.
    """
    request = contract.read_request(request)
    content, timing = protocol["content"], protocol["timing"]
    context = protocol["state"]["decode_context"]
    model, planning, clock = (engine["native"][key] for key in ("model", "planning", "timing"))
    if request["measurement"]["clock"] == contract.CLOCK_GPU and (timing["clock"], timing["status"]) != (
        contract.CLOCK_GPU,
        contract.TIMING_COMPLETE,
    ):
        return (
            "the request asks for the GPU clock, and protocol.timing records the clock "
            f"{_shown(timing['clock'])} with the status {_shown(timing['status'])}"
        )
    resolved = {
        "requested": clock["requested"],
        "clock": contract.CLOCK_GPU if clock["enabled"] else contract.CLOCK_HOST,
        "status": contract.TIMING_COMPLETE if clock["enabled"] else contract.TIMING_UNAVAILABLE,
        "reason": clock["reason"],
    }
    recorded = {key: timing[key] for key in resolved}
    if recorded != resolved:
        return f"protocol.timing records {_shown(recorded)}, and engine.native.timing gives {_shown(resolved)}"
    dataset_text = content["source"] == contract.CONTENT_DATASET_TEXT
    if dataset_text and content["dataset"] is None:
        return "protocol.content.source is dataset_text, and protocol.content.dataset does not say which dataset"
    if (
        (model["has_expert_layers"] or model["has_state_layers"])
        and context["resolved"] == contract.STATE_REAL
        and not dataset_text
    ):
        return (
            "the real decode context of a model with expert or recurrent-state layers is built from dataset text, "
            f"and protocol.content.source is {_shown(content['source'])}"
        )
    if contract.PHASE_DECODE in _phases(request) and planning is not None:
        warmup = planning["warmup"]
        if context["reason"] != warmup["skip_reason"]:
            return (
                f"protocol.state.decode_context.reason is {_shown(context['reason'])}, and the plan says "
                f"{_shown(warmup['skip_reason'])}"
            )
        if warmup["strategy"] == vllmbench_grid.STRATEGY_NONE and not warmup["skip_reason"]:
            return "the plan warms no decode context, and neither it nor protocol.state.decode_context says why"
    return None


# ---------------------------------------------------------------------------------------------------------------
# The rules as the shared code asks for them
# ---------------------------------------------------------------------------------------------------------------


class VllmRules(contract.BackendRules):
    """vLLM's rules behind the names of ``selfbench_contract.BackendRules``. Each method is a function above."""

    backend = BACKEND
    name = vllmbench_grid.RULES_NAME
    version = vllmbench_grid.RULES_VERSION
    environment_prefixes = ("VLLM_",)
    measurement_env = MEASUREMENT_ENV

    def capabilities(self, backend_version: str | None = None) -> dict[str, Any]:
        return capabilities(backend_version)

    def fact_checks(self, request: dict[str, Any], engine: dict[str, Any]) -> list[dict[str, Any]]:
        return fact_checks(request, engine)

    def grid(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return vllmbench_grid.grid(inputs)

    def engine_variable_refusal(self, name: str, value: str, facts: dict[str, Any]) -> str | None:
        # The facts of a cell do not say what its request declares, so this answers for a variable that is not
        # declared. The adapter asks ``engine_variable_checks``, which knows.
        return _variable_refusal(name, value, declared=False)

    def step_numbers(self, phase: str, request: dict[str, Any]) -> dict[str, Any] | None:
        if phase == contract.PHASE_PREFILL:
            return {"raw_samples": 1, "kept_indices": [0], "method": contract.ESTIMATE_SINGLE_SAMPLE}
        if phase == contract.PHASE_DECODE:
            # A decode point runs two passes or one more than the repeats, by its state, and both occur in one run.
            return None
        raise ValueError(f"phase must be one of {contract.PHASES}, got {_shown(phase)}")

    def validate_native(self, native: dict[str, Any]) -> None:
        validate_native(native)

    def protocol_refusal(self, request: dict[str, Any], engine: dict[str, Any], protocol: dict[str, Any]) -> str | None:
        return protocol_refusal(request, engine, protocol)


RULES = VllmRules()
