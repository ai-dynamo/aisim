# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed options for FPM self-benchmark campaigns.

A vLLM cell has one of two producers (``FPMCollectionOptions.vllm_producer``): AISim's own launcher in a stock vLLM
image, or Dynamo's vLLM worker in a Dynamo image. An SGLang cell always starts AISim's SGLang launcher.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FPM_FORWARD_OP = "fpm_forward"
FPM_WARMUP_ITERATIONS = 5
FPM_MEASUREMENT_REPEATS = 1
FPM_MAX_PREFILL_ISL = 8192
# Legacy standalone campaigns retain their extended-capture policy. Use
# --fpm-prefill-cudagraph-policy runtime to leave graph selection to vLLM.
FPM_MAX_PREFILL_CUDAGRAPH_SIZE = 2048
VLLM_AUTO_FIT_MAX_MODEL_LEN = -1
# Shared node-task pool, matching generator/config/deployment_config.yaml's
# SlurmConfig default. This is an editable starting point, not per-rank pinning.
FPM_SLURM_CPUS_PER_TASK = 16
FPM_SLURM_CPU_BIND = "cores"

# The producer of a vLLM cell. "aisim" starts runtime/vllmbench_launcher.py in a stock vLLM image, without a Dynamo
# worker and without etcd, and its cells run through the self-benchmark contract. "dynamo" starts Dynamo's vLLM
# worker (python3 -m dynamo.vllm --benchmark-mode) in a Dynamo image; it is the only producer of plans that were
# written before the option existed. The names are those of aisim.fpm_contract, which onboarding reads as well (a
# test compares them); they stand here again because this module loads without the package. Which of the two a new
# campaign takes is decided there alone (``default_vllm_producer``).
VLLM_PRODUCER_AISIM = "aisim"
VLLM_PRODUCER_DYNAMO = "dynamo"
VLLM_PRODUCERS = (VLLM_PRODUCER_AISIM, VLLM_PRODUCER_DYNAMO)
VLLM_PRODUCER_OPTION = "--fpm-vllm-producer"
# How a text names each producer to the operator who has to choose it.
USE_AISIM_PRODUCER = f"{VLLM_PRODUCER_OPTION} {VLLM_PRODUCER_AISIM}"
USE_DYNAMO_PRODUCER = f"{VLLM_PRODUCER_OPTION} {VLLM_PRODUCER_DYNAMO}"
# What the Dynamo producer needs. Every text that sends its reader to it says so: the producer starts Dynamo's
# vLLM worker with --benchmark-mode, so an image whose worker has no such flag runs no cell of it.
DYNAMO_PRODUCER_IMAGE = "a Dynamo vLLM runtime image whose worker has --benchmark-mode"
DYNAMO_PRODUCER_NEEDS = f"{USE_DYNAMO_PRODUCER} needs {DYNAMO_PRODUCER_IMAGE}"

# Who produces the points of a cell. The name is part of every cell id and of the plan hash, so two producers of
# one configuration never share a cell. A plan of SGLang and of TRT-LLM holds the first one: there it names no
# producer, and nothing reads it (selfbench_registry.py ``producer_backend``).
POINT_SOURCE_DYNAMO = "dynamo_native_self_benchmark"
POINT_SOURCE_AISIM_VLLM = "aisim_vllm_self_benchmark"
POINT_SOURCES = (POINT_SOURCE_DYNAMO, POINT_SOURCE_AISIM_VLLM)

# The clock of a plan of AISim's vLLM producer, by the words of runtime/vllmbench_timing.py (a test compares the
# two lists). One plan publishes on one clock, so a plan freezes one of the last two
# (``FPMCollectionOptions.resolve_timing_source``).
TIMING_SOURCE_AUTO = "auto"
TIMING_SOURCE_CUDA_EVENT = "cuda-event"
TIMING_SOURCE_HOST = "host"
TIMING_SOURCES = (TIMING_SOURCE_AUTO, TIMING_SOURCE_CUDA_EVENT, TIMING_SOURCE_HOST)
TIMING_SOURCE_OPTION = "--fpm-timing-source"


def default_vllm_producer() -> str:
    """The producer of a new vLLM campaign whose command names none, read when it is asked for."""
    from aisim import fpm_contract

    return fpm_contract.FPM_DEFAULT_VLLM_PRODUCER


def derived_timing_source(vllm_version: str | None) -> str:
    """The clock of a plan that names none, from the observed vLLM version of its image.

    ``cuda-event`` for a release with vLLM's GPU iteration timing (0.35.0 and later), where a cell that cannot be
    timed on the GPU fails instead of falling back, and ``host`` for every other version.
    """
    from .runtime import vllmbench_timing

    return TIMING_SOURCE_CUDA_EVENT if vllmbench_timing.supports_gpu_timing(vllm_version) else TIMING_SOURCE_HOST


def _checkpoint_path(checkpoint_dir: str | Path, smoke: bool) -> Path:
    return Path(checkpoint_dir).expanduser() / ("fpm_forward_smoke.json" if smoke else "fpm_forward.json")


def _archived_plan_options(
    checkpoint_path: Path, artifact_root: str | Path | None, *, smoke: bool, wanted: str
) -> dict[str, Any]:
    """The options of the plan a checkpoint was written for.

    Raises for an archived plan that is not there, does not verify or carries another hash than the checkpoint.
    ``wanted`` says what the caller reads in the options, for the text of the error.
    """
    from .runtime_memory import validate_saved_plan

    if not artifact_root:
        raise ValueError(f"{wanted} requires the artifact root of the campaign")
    digest = json.loads(checkpoint_path.read_text()).get("plan_sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"{wanted} requires a valid archived checkpoint plan hash")
    campaign = Path(artifact_root).expanduser() / digest[:16]
    if smoke:
        campaign /= "smoke"
    saved = json.loads((campaign / "collection-plan.json").read_text())
    validate_saved_plan(saved)
    if saved["sha256"] != digest:
        raise ValueError(f"archived {wanted} does not match the checkpoint")
    return saved["options"]


def resolve_vllm_producer(
    requested: str | None,
    *,
    resume: bool = False,
    checkpoint_dir: str | Path | None = None,
    artifact_root: str | Path | None = None,
    smoke: bool = False,
) -> str:
    """The producer of a vLLM plan: the one that is asked for, else the one of the campaign that is resumed.

    A campaign keeps its producer on resume. Its archived plan names it; a plan without the key was written
    before the option existed, or for Dynamo's worker since, and is a Dynamo-producer plan either way. Only a
    plan with no campaign to resume takes the default.

    A checkpoint whose archived plan cannot be read does not say who produced its campaign. The default is then
    planned, with a warning that says so: the runner refuses the checkpoint when the plan is not the one it was
    written for (runner.py ``_load_checkpoint``), and the option names the producer of such a campaign.
    """
    if requested is not None:
        return requested
    if resume and checkpoint_dir and _checkpoint_path(checkpoint_dir, smoke).exists():
        try:
            return _archived_plan_options(
                _checkpoint_path(checkpoint_dir, smoke), artifact_root, smoke=smoke, wanted="vLLM producer"
            ).get("vllm_producer", VLLM_PRODUCER_DYNAMO)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            logger.warning(
                "--resume: the plan archived for the checkpoint %s cannot be read under the artifact root %s, or "
                "does not verify, so the vLLM producer of its campaign is unknown. Planning for the default "
                "producer %r; give %s to name the producer of the campaign.",
                _checkpoint_path(checkpoint_dir, smoke),
                artifact_root,
                default_vllm_producer(),
                VLLM_PRODUCER_OPTION,
            )
    return default_vllm_producer()


def resolve_slurm_cpu_policy(
    cpus_per_task: int | None,
    cpu_bind: str | None,
    *,
    resume: bool = False,
    checkpoint_dir: str | Path | None = None,
    artifact_root: str | Path | None = None,
    smoke: bool = False,
) -> tuple[int | None, str | None]:
    """Freeze new defaults, or retain a verified archived policy on resume.

    An old plan with no CPU policy stays unverified. The execution transport
    rejects new workers for it, while compatible post-processing remains usable.
    """
    if (cpus_per_task is None or cpu_bind is None) and resume and checkpoint_dir and artifact_root:
        checkpoint_path = _checkpoint_path(checkpoint_dir, smoke)
        if checkpoint_path.exists():
            options = _archived_plan_options(checkpoint_path, artifact_root, smoke=smoke, wanted="Slurm CPU policy")
            return (
                options.get("slurm_cpus_per_task") if cpus_per_task is None else cpus_per_task,
                options.get("slurm_cpu_bind") if cpu_bind is None else cpu_bind,
            )
    return (
        FPM_SLURM_CPUS_PER_TASK if cpus_per_task is None else cpus_per_task,
        FPM_SLURM_CPU_BIND if cpu_bind is None else cpu_bind,
    )


# Dynamo 1.5.0: components/src/dynamo/vllm/instrumented_scheduler.py,
# _kvwarm_flag_on / _bench_realseed_on at b83b1d9304ebfc624709ac46db32b1b6f1ff1615:
# https://github.com/ai-dynamo/dynamo/blob/b83b1d9304ebfc624709ac46db32b1b6f1ff1615/components/src/dynamo/vllm/instrumented_scheduler.py
# Decode uses the runtime's eligibility gate; cached prefill has a separate
# real-prefix seeding switch. Dynamo retains ownership of point generation
# and feasibility.
FPM_KV_WARMUP_DEFAULTS = {"DYN_BENCH_KV_WARMUP": "on", "DYN_BENCH_PREFILL_REAL_SEED": "on"}

PARALLEL_AXES = ("tp", "pp", "dp", "moe_tp", "moe_ep", "cp")
PARALLEL_PRESETS = ("auto", "tp", "tep", "dep", "pure_tp")

# The words of --fpm-graph-policy, --fpm-content and --fpm-state. Each tuple holds a vocabulary of the
# self-benchmark request (runtime/selfbench_contract.py ``GRAPH_POLICIES``, ``CONTENT_SOURCES`` and
# ``STATE_REQUESTS``); the words are written out because this module loads without that one.
GRAPH_POLICIES = ("explicit", "engine", "disabled")
CONTENT_SOURCES = ("auto", "seeded_token_ids", "dataset_text")
STATE_REQUESTS = ("real", "synthetic", "auto")
# What FPMCollectionOptions.prefill_cudagraph_policy holds for a word of --fpm-graph-policy. The word disabled
# has no entry: a run without graphs is the field enforce_eager.
_GRAPH_POLICY_FIELD = {"explicit": "explicit", "engine": "runtime"}


def graph_policy_word(options: FPMCollectionOptions) -> str:
    """The word of ``GRAPH_POLICIES`` that the options of a plan stand for: ``engine.graphs.policy`` of a request.

    A run without graphs comes first: ``enforce_eager`` is ``disabled``, whatever the policy field holds. Then
    the policy field decides: ``runtime`` leaves the graphs to the engine, and every other policy asks for a list
    of capture sizes. The plan check of a backend of the self-benchmark registry and the builder of a request
    both ask this function, so a plan is refused for the word that the request of its cells would hold.
    """
    if options.enforce_eager:
        return "disabled"
    return "engine" if options.prefill_cudagraph_policy == _GRAPH_POLICY_FIELD["engine"] else "explicit"


# The fields of FPMCollectionOptions that ask something of the self-benchmark request: the field, the request
# field it stands for (runtime/selfbench_contract.py ``REQUEST_FIELDS``, in the order of a request) and the
# option that sets it.
SELFBENCH_PLAN_FIELDS = (
    ("time_budget_seconds", "run.time_budget_seconds", "--fpm-time-budget"),
    ("engine_options_json", "engine.options", "--fpm-engine-option"),
    ("content_source", "content.source", "--fpm-content"),
    ("content_seed", "content.seed", "--fpm-content-seed"),
    ("state_prefill_prefix", "state.prefill_prefix", "--fpm-state"),
    ("state_decode_context", "state.decode_context", "--fpm-state"),
)


def semantic_generator_overrides(overrides: dict[str, Any], *, archive_environment: bool = True) -> dict[str, Any]:
    """Freeze launch settings without treating declared versions as compatibility."""
    normalized = archive_generator_overrides(overrides) if archive_environment else with_kv_warmup_defaults(overrides)
    normalized.pop("generator_dynamo_version", None)
    return normalized


PREFILL_CONTENT_ENV = "DYN_BENCH_PREFILL_CONTENT"
TEXT_PREFILL_CONTENT = "sharegpt_chain"
COLLECTION_CONTROL_NAMES = {
    "DYN_BENCH_CONTENT_SEED",
    PREFILL_CONTENT_ENV,
    "DYN_BENCH_POOL_TAG",
    "DYN_BENCH_GIANT_KV_THRESHOLD",
    "DYN_BENCH_GIANT_KV_REPEATS",
    "DYN_FORWARDPASS_METRIC_PORT",
    "FPM_RESULT_WAIT_TIMEOUT_SECONDS",
    "FPM_FINALIZATION_TIMEOUT_SECONDS",
}
CONTENT_MODES = ("", "random", "sharegpt", TEXT_PREFILL_CONTENT)


def validate_collection_control(name, value):
    if not isinstance(value, str) or any(ord(char) < 32 for char in value):
        raise ValueError(f"collection control {name} requires one literal string value")
    if name == PREFILL_CONTENT_ENV and value not in CONTENT_MODES:
        raise ValueError(f"collection control {name} has an unsupported content mode")
    if name in {"DYN_BENCH_GIANT_KV_THRESHOLD", "DYN_BENCH_GIANT_KV_REPEATS"} and not re.fullmatch(
        r"0|[1-9][0-9]*", value
    ):
        raise ValueError(f"collection control {name} must be a nonnegative integer")
    if name in {"DYN_FORWARDPASS_METRIC_PORT", "FPM_RESULT_WAIT_TIMEOUT_SECONDS", "FPM_FINALIZATION_TIMEOUT_SECONDS"}:
        maximum = {
            "DYN_FORWARDPASS_METRIC_PORT": 65535,
            "FPM_RESULT_WAIT_TIMEOUT_SECONDS": 43200,
            "FPM_FINALIZATION_TIMEOUT_SECONDS": 3600,
        }[name]
        if not re.fullmatch(r"[1-9][0-9]*", value) or len(value) > len(str(maximum)) or int(value) > maximum:
            raise ValueError(f"collection control {name} must be an integer from 1 through {maximum}")


def archive_generator_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    """Archive environment references and digests instead of caller credentials.

    Validated public controls remain literal. Every other environment value is
    supplied again by name for replay; its digest freezes the original input.
    The same representation is used for plan hashing and artifact inspection,
    which do not require access to replay credentials.
    """
    archived = with_kv_warmup_defaults(overrides)
    environment = archived["K8sConfig"]["extra_env"]
    if not isinstance(environment, list):
        raise ValueError("archived environment must be a list")
    names = set()
    for item in environment:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("name"), str)
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item["name"])
            or item["name"] in names
        ):
            raise ValueError("archived environment requires unique valid names")
        names.add(item["name"])
        if "value_from_env" in item:
            if (
                set(item) != {"name", "value_from_env", "value_sha256"}
                or item["value_from_env"] != item["name"]
                or not isinstance(item["value_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", item["value_sha256"])
            ):
                raise ValueError("invalid archived environment reference")
        else:
            if set(item) != {"name", "value"} or not isinstance(item["value"], str):
                raise ValueError("archived environment requires literal string values")
            public = item["name"] in {
                *FPM_KV_WARMUP_DEFAULTS,
                "VLLM_SSM_CONV_STATE_LAYOUT",
                "FPM_READINESS_TIMEOUT_SECONDS",
            }
            if item["name"] in COLLECTION_CONTROL_NAMES:
                try:
                    validate_collection_control(item["name"], item["value"])
                except ValueError:
                    pass  # Retain invalid inputs as digests until binding rejects them.
                else:
                    public = True
            if not public:
                value = item.pop("value")
                item.update(value_from_env=item["name"], value_sha256=hashlib.sha256(value.encode()).hexdigest())
    return archived


def generator_environment_identity(entries: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Compare deployment inputs across archive versions without requiring their original literals."""
    archived = archive_generator_overrides({"K8sConfig": {"extra_env": entries}})
    return [
        (
            item["name"],
            item["value_sha256"] if "value_from_env" in item else hashlib.sha256(item["value"].encode()).hexdigest(),
        )
        for item in archived["K8sConfig"]["extra_env"]
    ]


_DELIVERY_ENVIRONMENT: ContextVar[dict[str, str] | None] = ContextVar("fpm_delivery_environment", default=None)


def delivery_environment_value(name: str) -> str | None:
    environment = _DELIVERY_ENVIRONMENT.get()
    return environment[name] if environment is not None and name in environment else os.environ.get(name)


@contextmanager
def bind_generator_environment(overrides: dict[str, Any], environment: dict[str, str]):
    """Verify delivery literals once while the runner retains the original deployment for hashing and archival."""
    resolved = resolve_archived_generator_overrides(overrides, environment=environment)
    token = _DELIVERY_ENVIRONMENT.set({item["name"]: item["value"] for item in resolved["K8sConfig"]["extra_env"]})
    try:
        yield
    finally:
        _DELIVERY_ENVIRONMENT.reset(token)


def resolve_archived_generator_overrides(
    overrides: dict[str, Any], *, environment: dict[str, str] | None = None
) -> dict[str, Any]:
    """Resolve archived references without revealing missing or changed values."""
    resolved = archive_generator_overrides(overrides)
    literals = {
        item["name"]: item["value"] for item in overrides.get("K8sConfig", {}).get("extra_env") or [] if "value" in item
    }
    for item in resolved["K8sConfig"]["extra_env"]:
        if "value_from_env" not in item:
            continue
        name = item["value_from_env"]
        value = literals.get(name, (environment or {}).get(name, delivery_environment_value(name)))
        if value is None or hashlib.sha256(value.encode()).hexdigest() != item["value_sha256"]:
            raise ValueError(f"archived environment {name} requires the original value in the caller's environment")
        if name in COLLECTION_CONTROL_NAMES:
            validate_collection_control(name, value)
        item.clear()
        item.update(name=name, value=value)
    return resolved


def with_kv_warmup_defaults(overrides: dict[str, Any]) -> dict[str, Any]:
    """Resolve declared warm-up switches without replacing explicit choices."""

    resolved = copy.deepcopy(overrides)
    if not isinstance(resolved, dict):
        raise ValueError("archived deployment inputs must be an object")
    k8s = resolved.setdefault("K8sConfig", {})
    if not isinstance(k8s, dict):
        raise ValueError("archived K8sConfig must be an object")
    environment = k8s.setdefault("extra_env", [])
    if environment is None:
        environment = k8s["extra_env"] = []
    if not isinstance(environment, list):
        raise ValueError("archived environment must be a list")
    declared = set()
    for item in environment:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ValueError("archived environment requires named entries")
        name = item["name"]
        if name == "VLLM_SSM_CONV_STATE_LAYOUT" and item.get("value") not in ("SD", "DS"):
            raise ValueError(f"{name} must be a literal SD or DS")
        if name == "FPM_READINESS_TIMEOUT_SECONDS":
            value = item.get("value")
            if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]{0,3}", value) or int(value) > 3600:
                raise ValueError(f"{name} must be an integer from 1 through 3600, supplied as a literal")
        if name in FPM_KV_WARMUP_DEFAULTS:
            value = item.get("value")
            if not isinstance(value, str) or value.lower() not in {"on", "1", "true", "off", "0", "false"}:
                raise ValueError(f"{name} must be a literal on/off, 1/0 or true/false string")
            declared.add(name)
    environment.extend(
        {"name": name, "value": value} for name, value in FPM_KV_WARMUP_DEFAULTS.items() if name not in declared
    )
    return resolved


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _positive_or_auto_int(value: str) -> int:
    parsed = int(value)
    if parsed != VLLM_AUTO_FIT_MAX_MODEL_LEN and parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive or -1 for runtime auto-fit")
    return parsed


def _at_least_two_int(value: str) -> int:
    parsed = int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError("value must be at least 2")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return parsed


def _memory_fraction(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0 < parsed <= 1:
        raise argparse.ArgumentTypeError("value must be finite and in (0, 1]")
    return parsed


def _optional_size_list(values: list[int] | None) -> tuple[int, ...] | None:
    if values is None:
        return None
    return tuple(sorted(set(values)))


def _flag(dest: str) -> str:
    """The option of a parser destination."""
    return "--" + dest.replace("_", "-")


def _typed(value: object) -> str:
    """The value of an option as the command line holds it, for a message."""
    return " ".join(str(item) for item in value) if isinstance(value, (list, tuple)) else str(value)


# The options below have no ``type`` on their parser action, so a value reaches from_args as the text the
# command line holds, and a refusal of it names the option that was typed. Each function also takes the value a
# caller put into the namespace itself.


def _positive_count(value: object, flag: str, *, what: str = "") -> int:
    """A positive integer, written in decimal digits alone. ``what`` ends the name of the value in a refusal."""
    if type(value) is int:
        parsed = value
    else:
        parsed = int(value) if isinstance(value, str) and re.fullmatch(r"[0-9]{1,18}", value) else 0
    if parsed < 1:
        raise ValueError(f"{flag} must be a positive integer{what}, got {_typed(value)!r}")
    return parsed


def _context_length_value(value: object, flag: str) -> int:
    """--fpm-context-length as --fpm-max-model-len holds it: the word auto is -1, the engine's own limit."""
    if value == "auto":
        return VLLM_AUTO_FIT_MAX_MODEL_LEN
    return _positive_count(value, flag, what=" or auto")


def _memory_fraction_value(value: object, flag: str) -> float:
    """--fpm-memory-fraction as --fpm-gpu-memory-utilization holds it: what ``_memory_fraction`` accepts."""
    if type(value) in (int, float):
        parsed = value
    else:
        try:
            parsed = float(value) if isinstance(value, str) else math.nan
        except ValueError:
            parsed = math.nan
    if not math.isfinite(parsed) or not 0 < parsed <= 1:
        raise ValueError(f"{flag} must be finite and in (0, 1], got {_typed(value)!r}")
    return parsed


def _graph_sizes_value(value: object, flag: str) -> list[int]:
    """--fpm-graph-sizes as --fpm-cudagraph-capture-sizes holds it: positive integers in the order given."""
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{flag} must be one or more positive integers, got {_typed(value)!r}")
    return [_positive_count(item, flag) for item in value]


def _one_setting(args: argparse.Namespace, dest: str, alias: str, read: Any, typed: dict[str, str]) -> Any:
    """The value of a setting that two options spell: the option of ``dest`` and its alias, the option ``alias``.

    The value of the alias comes back as its own parser action left it. The value of ``dest`` is read into
    that form by ``read``. Both options with two values are refused. ``typed`` is given the alias with the
    option that was typed in its place, for the refusals that name the alias (``_in_typed_spellings``).
    """
    given = getattr(args, dest, None)
    aliased = getattr(args, alias, None)
    if given is None:
        return aliased
    value = read(given, _flag(dest))
    if aliased is None:
        typed[_flag(alias)] = _flag(dest)
    elif (tuple(aliased) if isinstance(aliased, (list, tuple)) else aliased) != (
        tuple(value) if isinstance(value, list) else value
    ):
        raise ValueError(
            f"{_flag(dest)} {_typed(given)} and {_flag(alias)} {_typed(aliased)} give one setting two values; "
            "pass one of the two options"
        )
    return value


def _in_typed_spellings(text: str, typed: dict[str, str]) -> str:
    """A refusal that names options by their aliases, with each alias replaced by the option that was typed."""
    for alias, flag in typed.items():
        text = text.replace(alias, flag)
    # The engine's own graphs are the word runtime of the alias and the word engine of --fpm-graph-policy.
    return text.replace("--fpm-graph-policy runtime", "--fpm-graph-policy engine")


# The characters that open a list and an object of JSON text, each with the character that closes it.
_JSON_LEVELS = {"[": "]", "{": "}"}


def _start_of_deep_json(text: str, limit: int) -> str | None:
    """For a text that opens more than ``limit`` levels: its start, written as JSON text of ``limit`` levels.

    A level is a list or an object inside another, as the self-benchmark contract counts the levels of a value
    (runtime/selfbench_contract.py ``nesting``). The characters are read once and no call is made for a level:
    a bracket or a brace opens or closes a level, unless it stands in a text in double quotes. None is returned
    for a text that never has more than ``limit`` levels open.

    What is returned otherwise is ``text`` up to the character that opens the level above ``limit``, with a
    number in the place of that level and every level that is still open closed. It is JSON exactly when
    ``text`` is JSON as far as that character and a value may stand there. A reader that is given it therefore
    says whether ``text`` starts as JSON nested deeper than ``limit`` levels, and follows ``limit`` levels to
    say so, however many ``text`` opens.
    """
    closing: list[str] = []
    quoted = escaped = False
    for position, character in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
        elif character in _JSON_LEVELS:
            if len(closing) == limit:
                # The blank keeps the number apart from what stands before it.
                return text[:position] + " 0" + "".join(reversed(closing))
            closing.append(_JSON_LEVELS[character])
        elif closing and character in "]}":
            closing.pop()
    return None


def _engine_options_json(items: object) -> str:
    """The KEY=VALUE entries of --fpm-engine-option as the JSON text of one mapping, keys in sorted order.

    VALUE is JSON where it is JSON (true, false, null, a number, text in double quotes, a list, an object), and
    the text itself otherwise. A key is given once. The reader of the self-benchmark contract says what is JSON
    (runtime/selfbench_contract.py ``load_json``): a VALUE that reader refuses is the text itself.

    A VALUE that starts as JSON and is nested deeper than a request can hold it is refused, with a
    ``ValueError`` that names the option, the key and the number of levels. A request is nested no deeper than
    ``MAX_REQUEST_NESTING`` levels of that module, and the value of an engine option lies four levels inside
    it. Such a VALUE is not given to the reader whole (``_start_of_deep_json``), so the reader follows no VALUE
    deeper than a request holds one. A VALUE of any depth is therefore JSON, refused or the text itself by its
    characters alone, for every caller that has left the reader the stack of the interpreter for those levels.

    ``FPMCollectionOptions.engine_options`` reads the mapping back from the text that is returned here. A VALUE
    that is JSON and whose entry of the mapping cannot be written as text and read back is therefore refused
    too, with a ``ValueError`` that names the option and the key.
    """
    from .runtime.selfbench_contract import MAX_REQUEST_NESTING, load_json

    def written(mapping: dict[str, object]) -> str:
        return json.dumps(mapping, sort_keys=True, separators=(",", ":"))

    flag = "--fpm-engine-option"
    # The four levels above the value of an option in a request: the request, its engine block, the options of
    # every backend and the options of one backend.
    levels = MAX_REQUEST_NESTING - 4
    if isinstance(items, str) or not isinstance(items, (list, tuple)):
        items = [items]
    options: dict[str, object] = {}
    for item in items:
        key, separator, text = item.partition("=") if isinstance(item, str) else ("", "", "")
        if not key or not separator:
            raise ValueError(f"{flag} requires KEY=VALUE, got {_typed(item)!r}")
        if key in options:
            raise ValueError(f"{flag} gives the key {key!r} more than once")
        start = _start_of_deep_json(text, levels)
        try:
            value = load_json(text if start is None else start)
        except ValueError:
            # A text whose start is no JSON is no JSON as a whole.
            options[key] = text
            continue
        if start is not None:
            raise ValueError(
                f"{flag} gives the key {key!r} a value that is nested deeper than {levels} levels: a request "
                "holds the value of an engine option no deeper"
            )
        # The writer and the parser follow the nesting of a value with a call per level. The entry lies one
        # level deeper than the VALUE that was read alone, and the whole mapping no deeper than its deepest
        # entry, so the mapping is written below once each of its entries was written and read back here.
        try:
            load_json(written({key: value}))
        except (RecursionError, ValueError) as error:
            raise ValueError(
                f"{flag} gives the key {key!r} a value that is nested too deeply to be written as JSON text and "
                "read back"
            ) from error
        options[key] = value
    return written(options)


def _freeze_benchmark_points(path: str) -> tuple[str, str]:
    """Freeze validated coordinates; native Dynamo owns execution/row admission."""

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate benchmark-points field: {key}")
            result[key] = value
        return result

    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "prefill", "decode"}:
        raise ValueError("benchmark-points manifest requires schema_version, prefill and decode")
    if type(payload["schema_version"]) is not int or payload["schema_version"] not in (1, 2, 3):
        raise ValueError("benchmark-points schema_version must be 1, 2 or 3")
    for phase in ("prefill", "decode"):
        if not isinstance(payload[phase], list) or any(not isinstance(point, dict) for point in payload[phase]):
            raise ValueError(f"benchmark-points {phase} must be a list of point objects")
        for point in payload[phase]:
            required = {"batch_size": 1, "total_kv_read_tokens": 0}
            if phase == "prefill":
                required["total_prefill_tokens"] = 1
            elif "total_prefill_tokens" in point:
                required["total_prefill_tokens"] = 0
            for field, minimum in required.items():
                value = point.get(field)
                if type(value) is not int or value < minimum:
                    raise ValueError(f"benchmark-points {phase} {field} must be an integer >= {minimum}")
            token_field = "total_prefill_tokens" if phase == "prefill" else "total_kv_read_tokens"
            if point[token_field] < point["batch_size"]:
                raise ValueError(f"benchmark-points {phase} {token_field} must be >= batch_size")
            if phase == "decode" and point.get("total_prefill_tokens", 0) != 0:
                raise ValueError("benchmark-points decode total_prefill_tokens must be zero")
    if not payload["prefill"] and not payload["decode"]:
        raise ValueError("benchmark-points manifest must contain at least one point")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return canonical, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _powers_of_two_up_to(limit: int) -> tuple[int, ...]:
    values = []
    value = 1
    while value <= limit:
        values.append(value)
        value *= 2
    return tuple(values)


def _prefill_cudagraph_capture_sizes(max_isl: int, max_capture_size_limit: int) -> tuple[int, ...]:
    """Build the formal prefill capture axis for the FPM Scheduler sweep.

    Sizes through 512 mirror vLLM 0.24's balanced defaults. The 32-token
    stride above 512 is an explicit FPM collection policy that extends capture
    coverage to the configured limit (default 2048) without inheriting an
    unbounded runtime default.
    """

    max_capture_size = min(max_isl, max_capture_size_limit)
    sizes = [value for value in (1, 2, 4) if value <= max_capture_size]
    sizes.extend(range(8, min(max_capture_size + 1, 256), 8))
    if max_capture_size >= 256:
        sizes.extend(range(256, min(max_capture_size + 1, 513), 16))
    if max_capture_size > 512:
        sizes.extend(range(544, max_capture_size + 1, 32))
    # vLLM requires an explicitly supplied max capture size to equal the
    # largest explicit capture. Preserve an off-stride user endpoint exactly.
    sizes.append(max_capture_size)
    return tuple(sorted(set(sizes)))


def _dynamo_cudagraph_axis_points(capture_sizes: tuple[int, ...], limit: int) -> tuple[int, ...]:
    """Mirror PR11509's ``_cudagraph_axis_points`` candidate expansion."""

    configured = tuple(sorted({size for size in capture_sizes if size >= 1}))
    if not configured:
        return tuple(sorted({*_powers_of_two_up_to(limit), limit}))

    points: set[int] = set()
    for capture_size in configured:
        if capture_size > limit:
            continue
        points.add(capture_size)
        if capture_size < limit:
            points.add(capture_size + 1)

    if configured[-1] <= limit:
        value = configured[-1] * 2
        while value < limit:
            points.add(value)
            value *= 2
    points.add(limit)
    return tuple(sorted(points))


@dataclass(frozen=True, slots=True)
class PrefillSamplingProfile:
    """Collector-owned inputs to Dynamo's native prefill grid generator."""

    max_isl: int
    max_batch_size: int | None
    max_total_prefill_tokens: int
    cudagraph_capture_sizes: tuple[int, ...] | None
    max_cudagraph_capture_size: int | None
    new_token_axis_points: tuple[int, ...] | None
    max_new_token_samples: int | None
    max_kv_read_token_samples: int
    cudagraph_policy: str = "explicit"

    @classmethod
    def build(
        cls,
        *,
        max_isl: int,
        max_batch_size: int | None,
        max_cudagraph_capture_size: int | None = None,
        cudagraph_policy: str = "explicit",
    ) -> PrefillSamplingProfile:
        if max_isl < 2:
            raise ValueError("FPM max prefill ISL must be at least 2")
        if max_batch_size is not None and max_batch_size < 1:
            raise ValueError("FPM max prefill batch size must be positive")
        if cudagraph_policy not in {"explicit", "runtime"}:
            raise ValueError("FPM prefill CUDA-graph policy must be runtime or explicit")
        if cudagraph_policy == "runtime" and max_cudagraph_capture_size is not None:
            raise ValueError("runtime prefill CUDA-graph policy cannot specify a capture size")
        capture_sizes = None
        new_token_points = None
        if cudagraph_policy == "explicit":
            if max_cudagraph_capture_size is None:
                max_cudagraph_capture_size = FPM_MAX_PREFILL_CUDAGRAPH_SIZE
            if type(max_cudagraph_capture_size) is not int or max_cudagraph_capture_size < 1:
                raise ValueError("FPM max prefill CUDA-graph capture size must be positive")
            capture_sizes = _prefill_cudagraph_capture_sizes(max_isl, max_cudagraph_capture_size)
            new_token_points = _dynamo_cudagraph_axis_points(capture_sizes, max_isl)
        batch_upper_bound = min(max_isl, max_batch_size or max_isl)
        # PR11509's KV axis contains zero, a batch-aligned minimum, powers of
        # two in block units, and an exact maximum. This upper bound prevents
        # its uniform limiter from deleting any generated candidate.
        max_total_kv_tokens = max_isl * batch_upper_bound
        max_kv_read_samples = max_total_kv_tokens.bit_length() + 2
        return cls(
            max_isl=max_isl,
            max_batch_size=max_batch_size,
            max_total_prefill_tokens=max_isl,
            cudagraph_capture_sizes=capture_sizes,
            max_cudagraph_capture_size=capture_sizes[-1] if capture_sizes is not None else None,
            new_token_axis_points=new_token_points,
            max_new_token_samples=max(2, len(new_token_points)) if new_token_points is not None else None,
            max_kv_read_token_samples=max_kv_read_samples,
            cudagraph_policy=cudagraph_policy,
        )

    def to_dict(self) -> dict[str, object]:
        payload = {
            "max_isl": self.max_isl,
            "max_batch_size": self.max_batch_size,
            "max_total_prefill_tokens": self.max_total_prefill_tokens,
            "cudagraph_capture_sizes": list(self.cudagraph_capture_sizes)
            if self.cudagraph_capture_sizes is not None
            else None,
            "cudagraph_capture_size_count": len(self.cudagraph_capture_sizes)
            if self.cudagraph_capture_sizes is not None
            else None,
            "max_cudagraph_capture_size": self.max_cudagraph_capture_size,
            "new_token_axis_points": list(self.new_token_axis_points)
            if self.new_token_axis_points is not None
            else None,
            "new_token_axis_point_count": len(self.new_token_axis_points)
            if self.new_token_axis_points is not None
            else None,
            "prefill_max_new_token_samples": self.max_new_token_samples,
            "prefill_max_kv_read_token_samples": self.max_kv_read_token_samples,
        }
        # Keep legacy explicit-capture plan identity unchanged. Runtime-selected
        # graphs and their candidate axes cannot be known before initialization.
        if self.cudagraph_policy == "runtime":
            payload["cudagraph_policy"] = "runtime"
        return payload


def collection_phases(worker_type: str | None) -> tuple[str, ...]:
    """Preserve historical phase pairs unless an exact serving role is selected."""
    if worker_type in (None, "aggregated"):
        return ("prefill", "decode")
    if worker_type in ("prefill", "decode"):
        return (worker_type,)
    raise ValueError("worker_type must be prefill, decode or aggregated")


def model_requires_eager(architecture: str | None, collection) -> bool:
    """Resolve automatic execution from the checkpoint architecture and requested graph settings."""
    if architecture != "DeepseekV41ForCausalLM":
        return False
    if (
        collection.cudagraph_mode not in (None, "NONE")
        or collection.cudagraph_capture_sizes is not None
        or collection.max_cudagraph_capture_size is not None
        or collection.max_prefill_cudagraph_size is not None
        or collection.prefill_cudagraph_policy != "runtime"
    ):
        raise ValueError(
            "DeepSeek V4.1 requires eager execution; pass --fpm-enforce-eager, or use "
            "--fpm-prefill-cudagraph-policy runtime without CUDA graph capture flags "
            "(cudagraph_mode=NONE)"
        )
    return True


@dataclass(frozen=True, slots=True)
class FPMCollectionOptions:
    """Resolved FPM case-space controls.

    The options only narrow an AIC-declared/model-valid universe. They never
    grant support for a topology, quantization, or backend policy.
    """

    max_gpus: int
    gpu_counts: tuple[int, ...]
    parallel_presets: tuple[str, ...]
    parallel_axes: tuple[str, ...]
    # Explicit backend identity knobs (v6). The string backends use "auto"
    # (engine decides, row records "auto"); the two booleans have no auto -
    # they default to false and the row records a real boolean, so the
    # modeling-side str() normalization yields "False"/"True".
    moe_backend: str
    attention_backend: str
    enable_wideep: str
    enable_eplb: str
    weight_quantizations: tuple[str, ...]
    kv_cache_dtypes: tuple[str, ...]
    tp_sizes: tuple[int, ...] | None = None
    pp_sizes: tuple[int, ...] | None = None
    dp_sizes: tuple[int, ...] | None = None
    moe_tp_sizes: tuple[int, ...] | None = None
    moe_ep_sizes: tuple[int, ...] | None = None
    cp_sizes: tuple[int, ...] | None = None
    warmup_iterations: int = FPM_WARMUP_ITERATIONS
    # Keep the model context independent from the scheduled new-token budget.
    # vLLM 0.24 auto-fits this limit after model/CUDA-graph profiling, and
    # Dynamo records the resolved value in ``limits.max_model_len``.
    vllm_max_model_len: int = VLLM_AUTO_FIT_MAX_MODEL_LEN
    max_num_batched_tokens: int | None = None
    max_num_seqs: int | None = None
    max_prefill_isl: int | None = None
    max_prefill_batch_size: int | None = None
    max_prefill_cudagraph_size: int | None = None
    prefill_cudagraph_policy: str = "explicit"
    worker_type: str | None = None
    cudagraph_mode: str | None = None
    cudagraph_capture_sizes: tuple[int, ...] | None = None
    max_cudagraph_capture_size: int | None = None
    gpu_memory_utilization: float | None = None

    max_decode_batch_size: int | None = None
    decoder_replay: bool = False
    enforce_eager: bool = False
    # Request Dynamo's per-point power window (never rendered for smoke runs,
    # which share the formal plan). False preserves legacy saved-plan
    # identity; fresh CLI plans enable it unless --no-fpm-measure-power. For a
    # backend of the self-benchmark registry whose plans measure power only
    # when asked, the option must be given (from_args).
    measure_power: bool = False
    # The producer of a vLLM cell (VLLM_PRODUCERS). The default preserves legacy saved-plan identity: a plan
    # without the key is a Dynamo-producer plan. A fresh CLI plan of the vLLM backend takes the producer of
    # ``resolve_vllm_producer`` (from_args). A plan of another backend keeps the default, which then says
    # nothing.
    vllm_producer: str = VLLM_PRODUCER_DYNAMO
    # The clock of an AISim-producer plan (TIMING_SOURCES). None and "auto" on the command line mean "derive it";
    # the planner freezes one of the two clocks here (``resolve_timing_source``), so a saved plan always names its
    # clock. None for every other plan: Dynamo's worker times on the host clock, and a backend with one producer
    # says itself which clock its cells have.
    timing_source: str | None = None
    benchmark_points_json: str | None = None
    benchmark_points_sha256: str | None = None
    # Names the generator of a list that the planner froze. None for a user point file, which keeps its meaning.
    benchmark_points_origin: str | None = None
    # The points that each rule of that generator dropped, as JSON. None for a user point file.
    benchmark_points_dropped_json: str | None = None
    executor: str = "kubernetes"
    slurm_container_image: str = ""
    slurm_container_mounts: tuple[str, ...] = ()
    # None preserves legacy saved-plan identity; fresh CLI plans resolve both.
    slurm_cpus_per_task: int | None = None
    slurm_cpu_bind: str | None = None
    # Freeze the vLLM MoE fallback in the plan identity. Omit the field for legacy plans.
    default_prefill_content: str | None = None
    # What the operator asks of the self-benchmark request (``SELFBENCH_PLAN_FIELDS``). Each field is None
    # unless its option was given, and a field that is None is not written into the plan, so a plan without
    # these options keeps its form and its hash. No default of the request is filled in here: a plan shows what
    # the operator gave, and whoever builds a request applies the defaults. Only a backend of the self-benchmark
    # registry is given a request: planner.py (``build_collection_plan``) refuses a set field for every other
    # backend, and the backend refuses the values it cannot take (selfbench_api.py, ``Backend.check_plan``).
    # The engine options are the JSON text of one mapping, the options of the plan's backend by their keys.
    content_source: str | None = None
    content_seed: str | None = None
    state_prefill_prefix: str | None = None
    state_decode_context: str | None = None
    time_budget_seconds: int | None = None
    engine_options_json: str | None = None

    def resolve_model_execution(self, architecture: str | None) -> FPMCollectionOptions:
        if self.enforce_eager or not model_requires_eager(architecture, self):
            return self
        return replace(self, enforce_eager=True)

    @property
    def aisim_vllm_producer(self) -> bool:
        """Whether a vLLM plan with these options starts AISim's launcher. Says nothing about another backend."""
        return self.vllm_producer == VLLM_PRODUCER_AISIM

    @property
    def point_source(self) -> str:
        """The point source of the cells of a plan with these options, one of ``POINT_SOURCES``."""
        return POINT_SOURCE_AISIM_VLLM if self.aisim_vllm_producer else POINT_SOURCE_DYNAMO

    def resolve_timing_source(self, vllm_version: str | None) -> FPMCollectionOptions:
        """These options with the clock that a plan of AISim's vLLM producer freezes, ``cuda-event`` or ``host``.

        ``vllm_version`` is the observed package version of the image; the data label of a plan is no vLLM
        version and is not asked. A clock that the command names is held against it: the pod would refuse the
        GPU clock on a release without GPU iteration timing by the same rule (runtime/vllmbench_timing.py), for
        every cell and after each was scheduled. Nothing else of a plan bears on the clock: the conditions under
        which vLLM of such a release does not time a step are settings that the launcher fixes, and it looks at
        them in the pod.
        """
        if not self.aisim_vllm_producer:
            return self
        derived = derived_timing_source(vllm_version)
        if self.timing_source in (None, TIMING_SOURCE_AUTO):
            return replace(self, timing_source=derived)
        if self.timing_source == TIMING_SOURCE_CUDA_EVENT and derived != TIMING_SOURCE_CUDA_EVENT:
            from .runtime import vllmbench_timing

            first = ".".join(map(str, vllmbench_timing.MIN_GPU_TIMING_VERSION))
            raise ValueError(
                f"{TIMING_SOURCE_OPTION} {TIMING_SOURCE_CUDA_EVENT} is not supported on vLLM {vllm_version}: vLLM's "
                f"GPU iteration timing starts with release {first}, so every cell of the plan would fail in its pod; "
                f"leave {TIMING_SOURCE_OPTION} out, or give {TIMING_SOURCE_OPTION} {TIMING_SOURCE_HOST}"
            )
        return self

    def resolve_prefill_content(
        self, *, backend: str, is_moe: bool, generator_overrides: dict[str, Any]
    ) -> FPMCollectionOptions:
        from .selfbench_registry import producer_backend

        # The default is a variable of Dynamo's vLLM worker. A cell that runs from a request has the content of
        # its prompts in the request.
        if backend != "vllm" or not is_moe or producer_backend(backend, self.point_source) is not None:
            return self
        k8s = generator_overrides.get("K8sConfig", {})
        extra_env = k8s.get("extra_env") or []
        pod_spec = k8s.get("worker_extra_pod_spec") or {}
        pod_env = (pod_spec.get("mainContainer") or {}).get("env") or []
        if any(item["name"] == PREFILL_CONTENT_ENV for item in (*extra_env, *pod_env)):
            return self
        return replace(self, default_prefill_content=TEXT_PREFILL_CONTENT)

    def __post_init__(self) -> None:
        collection_phases(self.worker_type)
        if self.default_prefill_content not in (None, TEXT_PREFILL_CONTENT):
            raise ValueError(f"unsupported default prefill content {self.default_prefill_content!r}")
        if self.vllm_producer not in VLLM_PRODUCERS:
            raise ValueError(f"{VLLM_PRODUCER_OPTION} must be one of {', '.join(VLLM_PRODUCERS)}")
        if self.timing_source is not None:
            if self.timing_source not in TIMING_SOURCES:
                raise ValueError(f"{TIMING_SOURCE_OPTION} must be one of {', '.join(TIMING_SOURCES)}")
            if not self.aisim_vllm_producer:
                raise ValueError(
                    f"{TIMING_SOURCE_OPTION} selects the clock of AISim's vLLM producer and requires "
                    f"{USE_AISIM_PRODUCER}; Dynamo's vLLM worker times on the host clock"
                )
        graph_fields = (self.cudagraph_mode, self.cudagraph_capture_sizes, self.max_cudagraph_capture_size)
        if any(value is not None for value in graph_fields) and self.worker_type is None:
            raise ValueError("CUDA graph settings require an explicit --fpm-worker-type")
        if self.cudagraph_mode is not None and self.cudagraph_mode not in {
            "NONE",
            "PIECEWISE",
            "FULL",
            "FULL_DECODE_ONLY",
            "FULL_AND_PIECEWISE",
        }:
            raise ValueError("unsupported --fpm-cudagraph-mode")
        if self.cudagraph_capture_sizes is not None:
            sizes = self.cudagraph_capture_sizes
            if (
                not sizes
                or any(type(value) is not int or value < 1 for value in sizes)
                or tuple(sorted(set(sizes))) != sizes
            ):
                raise ValueError("--fpm-cudagraph-capture-sizes must be sorted unique positive integers")
            if self.max_cudagraph_capture_size is not None and self.max_cudagraph_capture_size != max(sizes):
                raise ValueError("--fpm-max-cudagraph-capture-size must equal the largest capture size")
        if self.max_cudagraph_capture_size is not None and (
            type(self.max_cudagraph_capture_size) is not int or self.max_cudagraph_capture_size < 1
        ):
            raise ValueError("--fpm-max-cudagraph-capture-size must be positive")
        if (self.cudagraph_capture_sizes is not None or self.max_cudagraph_capture_size is not None) and (
            self.prefill_cudagraph_policy != "runtime" or self.max_prefill_cudagraph_size is not None
        ):
            raise ValueError("generic CUDA graph captures require --fpm-prefill-cudagraph-policy runtime")
        if self.cudagraph_mode == "NONE" and (
            self.cudagraph_capture_sizes is not None
            or self.max_cudagraph_capture_size is not None
            or self.prefill_cudagraph_policy != "runtime"
        ):
            raise ValueError("CUDA graph mode NONE cannot declare capture sizes")
        maximum = self.max_cudagraph_capture_size or max(self.cudagraph_capture_sizes or (0,))
        if self.max_num_batched_tokens is not None and maximum > self.max_num_batched_tokens:
            raise ValueError("CUDA graph capture size exceeds max_num_batched_tokens")
        if (self.slurm_cpus_per_task is None) != (self.slurm_cpu_bind is None):
            raise ValueError("Slurm CPU policy requires both cpus-per-task and cpu-bind")
        if self.slurm_cpus_per_task is not None:
            if self.executor != "slurm":
                raise ValueError("Slurm CPU options require --fpm-executor slurm")
            if type(self.slurm_cpus_per_task) is not int or self.slurm_cpus_per_task < 1:
                raise ValueError("--fpm-slurm-cpus-per-task must be a positive integer")
            if self.slurm_cpu_bind not in {"cores", "none"}:
                raise ValueError("--fpm-slurm-cpu-bind must be cores or none")
        if self.prefill_cudagraph_policy not in {"runtime", "explicit"}:
            raise ValueError("--fpm-prefill-cudagraph-policy must be runtime or explicit")
        if self.prefill_cudagraph_policy == "runtime" and self.max_prefill_cudagraph_size is not None:
            raise ValueError("--fpm-prefill-cudagraph-policy runtime cannot use --fpm-max-prefill-cudagraph-size")
        if self.prefill_cudagraph_policy == "explicit" and self.max_prefill_cudagraph_size is None:
            object.__setattr__(self, "max_prefill_cudagraph_size", FPM_MAX_PREFILL_CUDAGRAPH_SIZE)
        if self.gpu_memory_utilization is not None and (
            type(self.gpu_memory_utilization) not in {int, float}
            or not math.isfinite(self.gpu_memory_utilization)
            or not 0 < self.gpu_memory_utilization <= 1
        ):
            raise ValueError("--fpm-gpu-memory-utilization must be finite and in (0, 1]")
        for name, value in (
            (
                "max-model-len",
                None if self.vllm_max_model_len == VLLM_AUTO_FIT_MAX_MODEL_LEN else self.vllm_max_model_len,
            ),
            ("max-num-batched-tokens", self.max_num_batched_tokens),
            ("max-num-seqs", self.max_num_seqs),
            ("max-decode-batch-size", self.max_decode_batch_size),
            ("max-prefill-cudagraph-size", self.max_prefill_cudagraph_size),
        ):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"--fpm-{name} must be a positive integer")
        if (
            self.max_prefill_isl is not None
            and self.max_num_batched_tokens is not None
            and self.max_prefill_isl > self.max_num_batched_tokens
        ):
            raise ValueError("--fpm-max-prefill-isl exceeds --fpm-max-num-batched-tokens")
        if (
            self.max_prefill_batch_size is not None
            and self.max_num_seqs is not None
            and self.max_prefill_batch_size > self.max_num_seqs
        ):
            raise ValueError("--fpm-max-prefill-batch-size exceeds --fpm-max-num-seqs")
        if (
            self.max_decode_batch_size is not None
            and self.max_num_seqs is not None
            and self.max_decode_batch_size > self.max_num_seqs
        ):
            raise ValueError("--fpm-max-decode-batch-size exceeds --fpm-max-num-seqs")
        self.validate_scheduler_limits()

    def validate_scheduler_limits(
        self, *, profile_max_num_tokens: int | None = None, profile_max_batch_size: int | None = None
    ) -> None:
        """Check known effective phase limits without inventing runtime defaults."""
        shared_tokens = self.max_num_batched_tokens or profile_max_num_tokens
        shared_sequences = self.max_num_seqs or profile_max_batch_size
        if self.worker_type == "aggregated" and (
            (shared_tokens is not None and self.max_prefill_isl not in (None, shared_tokens))
            or (
                shared_sequences is not None
                and (
                    self.max_prefill_batch_size not in (None, shared_sequences)
                    or self.max_decode_batch_size not in (None, shared_sequences)
                )
            )
        ):
            raise ValueError("aggregated serving requires shared prefill and decode scheduler limits")
        for phase, tokens, sequences in (
            ("decode", shared_tokens, self.max_decode_batch_size or shared_sequences),
            (
                "prefill",
                self.max_prefill_isl or shared_tokens or FPM_MAX_PREFILL_ISL,
                self.max_prefill_batch_size or shared_sequences,
            ),
        ):
            # vLLM v0.25.1 vllm/config/scheduler.py:286 rejects token budgets below
            # max_num_seqs: every scheduled sequence needs at least one token.
            if tokens is not None and sequences is not None and tokens < sequences:
                raise ValueError(
                    f"FPM {phase} max_num_batched_tokens ({tokens}) must be at least max_num_seqs ({sequences}); "
                    "edit the shared/prefill limits or profile bounds"
                )

    @property
    def workload_kinds(self) -> tuple[str, ...]:
        return collection_phases(self.worker_type)

    @property
    def compilation_config(self) -> dict[str, object]:
        result = {}
        if self.cudagraph_mode is not None:
            result["cudagraph_mode"] = self.cudagraph_mode
        if self.cudagraph_capture_sizes is not None:
            result["cudagraph_capture_sizes"] = list(self.cudagraph_capture_sizes)
        if self.max_cudagraph_capture_size is not None:
            result["max_cudagraph_capture_size"] = self.max_cudagraph_capture_size
        elif self.cudagraph_capture_sizes is not None:
            result["max_cudagraph_capture_size"] = max(self.cudagraph_capture_sizes)
        return result

    @property
    def prefill_sampling(self) -> PrefillSamplingProfile:
        return PrefillSamplingProfile.build(
            max_isl=self.max_prefill_isl
            if self.max_prefill_isl is not None
            else (self.max_num_batched_tokens or FPM_MAX_PREFILL_ISL),
            max_batch_size=self.max_prefill_batch_size
            if self.max_prefill_batch_size is not None
            else self.max_num_seqs,
            max_cudagraph_capture_size=self.max_prefill_cudagraph_size,
            cudagraph_policy=self.prefill_cudagraph_policy,
        )

    @property
    def engine_options(self) -> dict[str, Any] | None:
        """The engine options of the plan's backend by their keys; None when no option was given.

        The field holds the text from_args wrote, or what a caller of the options put there. It is read with
        the reader of the self-benchmark contract (runtime/selfbench_contract.py ``load_json``), and what that
        reader refuses raises ``ValueError`` that names the field, for example: text that is not JSON; NaN, an
        infinity or a number outside the range of a float; a key that is given twice in one object; text that
        is nested more deeply than the parser follows; a value that is neither text nor bytes. JSON that is
        not one mapping is refused in the same way.

        from_args writes the text of one mapping whose values are nested no deeper than a request holds them,
        and refuses the value of an option that it cannot write and read back itself
        (``_engine_options_json``). How deep the parser follows depends on the interpreter and on how much of
        its stack the caller has used, so a caller that has left the parser less than those levels is refused
        here.
        """
        if self.engine_options_json is None:
            return None
        from .runtime.selfbench_contract import load_json

        try:
            options = load_json(self.engine_options_json)
        except (TypeError, ValueError) as error:
            raise ValueError(f"engine_options_json must be the JSON text of one mapping: {error}") from error
        if not isinstance(options, dict):
            raise ValueError(
                f"engine_options_json must be the JSON text of one mapping, got {self.engine_options_json!r}"
            )
        return options

    def selfbench_request(self) -> dict[str, Any]:
        """The fields of the self-benchmark request that the options set, each with its value as JSON data.

        The keys are request fields in the order of a request. ``engine.options`` holds the options of the
        plan's backend alone; a request holds them under the name of that backend.
        """
        values = {}
        for name, request_field, _option in SELFBENCH_PLAN_FIELDS:
            value = self.engine_options if name == "engine_options_json" else getattr(self, name)
            if value is not None:
                values[request_field] = value
        return values

    def selfbench_flags(self) -> tuple[str, ...]:
        """The options that set a field of the self-benchmark request in these options, each named once."""
        return tuple(
            dict.fromkeys(option for name, _field, option in SELFBENCH_PLAN_FIELDS if getattr(self, name) is not None)
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> FPMCollectionOptions:
        max_gpus = getattr(args, "fpm_max_gpus", None)
        if max_gpus is None:
            raise ValueError("--fpm-max-gpus is required with --ops fpm_forward")

        requested_counts = getattr(args, "fpm_gpu_counts", None)
        if requested_counts is None:
            counts = []
            value = 1
            while value <= max_gpus:
                counts.append(value)
                value *= 2
            if counts[-1] != max_gpus:
                counts.append(max_gpus)
        else:
            counts = sorted(set(requested_counts))
        over_limit = [count for count in counts if count > max_gpus]
        if over_limit:
            raise ValueError(f"--fpm-gpu-counts values exceed --fpm-max-gpus={max_gpus}: {over_limit}")

        explicit_presets = getattr(args, "fpm_parallel_presets", None)
        requested_axes = tuple(dict.fromkeys(getattr(args, "fpm_parallel_axes", None) or ()))
        requested_presets = tuple(dict.fromkeys(explicit_presets or (() if requested_axes else ("auto",))))
        if explicit_presets is not None and requested_axes:
            raise ValueError("--fpm-parallel-presets and legacy --fpm-parallel-axes cannot be combined")
        if "auto" in requested_presets and len(requested_presets) > 1:
            raise ValueError("parallel preset 'auto' cannot be combined with explicit presets")

        pp_sizes = _optional_size_list(getattr(args, "fpm_pp_sizes", None))
        cp_sizes = _optional_size_list(getattr(args, "fpm_cp_sizes", None))
        if pp_sizes not in {None, (1,)} or cp_sizes not in {None, (1,)}:
            raise ValueError("FPM typical-matrix V1 fixes PP=1 and CP=1")
        if {"pp", "cp"}.intersection(requested_axes):
            raise ValueError("FPM typical-matrix V1 does not vary PP or CP")

        executor = getattr(args, "fpm_executor", None) or "kubernetes"
        image = getattr(args, "fpm_slurm_container_image", None) or ""
        mounts = tuple(getattr(args, "fpm_slurm_container_mount", None) or ())
        cpus = getattr(args, "fpm_slurm_cpus_per_task", None)
        cpu_bind = getattr(args, "fpm_slurm_cpu_bind", None)
        if executor == "slurm" and not image:
            raise ValueError("--fpm-executor slurm requires --fpm-slurm-container-image")
        if executor != "slurm" and (image or mounts or cpus is not None or cpu_bind is not None):
            raise ValueError("Slurm container/CPU options require --fpm-executor slurm")
        if executor == "slurm":
            cpus, cpu_bind = resolve_slurm_cpu_policy(
                cpus,
                cpu_bind,
                resume=bool(getattr(args, "resume", False)),
                checkpoint_dir=getattr(args, "checkpoint_dir", None),
                artifact_root=getattr(args, "fpm_artifact_root", None) or "fpm_forward_artifacts",
                smoke=bool(getattr(args, "smoke", False)),
            )

        # Five settings have two options each: the one of the name the self-benchmark request gives the setting,
        # and its alias, the option of the older name, whose parser action and whose values are its own. One
        # value comes out of the two, in the form of the alias, so the options and the plan are the same
        # whichever was typed.
        typed: dict[str, str] = {}
        model_len = _one_setting(args, "fpm_context_length", "fpm_max_model_len", _context_length_value, typed)
        if model_len is not None and model_len != -1 and model_len < 1:
            raise ValueError("--fpm-max-model-len must be positive or -1 for auto-fit")
        memory_fraction = _one_setting(
            args, "fpm_memory_fraction", "fpm_gpu_memory_utilization", _memory_fraction_value, typed
        )
        capture_sizes = _one_setting(args, "fpm_graph_sizes", "fpm_cudagraph_capture_sizes", _graph_sizes_value, typed)
        max_prefill_capture_size = _one_setting(
            args, "fpm_max_prefill_graph_size", "fpm_max_prefill_cudagraph_size", _positive_count, typed
        )
        # --fpm-graph-policy has a third word. disabled is a run without graphs, which the options hold as
        # enforce_eager with the policy field at its default; so it is --fpm-enforce-eager, and it cannot stand
        # beside --fpm-prefill-cudagraph-policy, which would name a policy for graphs that are not captured.
        graph_policy = getattr(args, "fpm_graph_policy", None)
        cudagraph_policy = getattr(args, "fpm_prefill_cudagraph_policy", None)
        enforce_eager = bool(getattr(args, "fpm_enforce_eager", False))
        if graph_policy is not None:
            if graph_policy not in GRAPH_POLICIES:
                raise ValueError(
                    f"--fpm-graph-policy must be one of {', '.join(GRAPH_POLICIES)}, got {_typed(graph_policy)!r}"
                )
            if graph_policy == "disabled":
                if cudagraph_policy is not None:
                    raise ValueError(
                        "--fpm-graph-policy disabled cannot be combined with --fpm-prefill-cudagraph-policy "
                        f"{_typed(cudagraph_policy)}: a run without graphs has no prefill graph policy"
                    )
                enforce_eager = True
                typed["--fpm-prefill-cudagraph-policy"] = "--fpm-graph-policy"
            else:
                cudagraph_policy = _one_setting(
                    args,
                    "fpm_graph_policy",
                    "fpm_prefill_cudagraph_policy",
                    lambda word, _option: _GRAPH_POLICY_FIELD[word],
                    typed,
                )

        points_path = getattr(args, "fpm_benchmark_points_file", None)
        points_json = points_sha256 = None
        if points_path is not None:
            if getattr(args, "smoke", False):
                raise ValueError("--fpm-benchmark-points-file cannot be combined with --smoke")
            points_json, points_sha256 = _freeze_benchmark_points(points_path)
        # The producer comes first: it says which backend of the self-benchmark registry the plan has, if any.
        backend = getattr(args, "backend", None)
        vllm_producer = getattr(args, "fpm_vllm_producer", None)
        timing_source = getattr(args, "fpm_timing_source", None)
        if backend not in (None, "vllm"):
            # A plan of another backend keeps the defaults of the two fields, so its saved form does not change.
            for option, given in ((VLLM_PRODUCER_OPTION, vllm_producer), (TIMING_SOURCE_OPTION, timing_source)):
                if given is not None:
                    raise ValueError(
                        f"{option} is an option of the vLLM backend and is not supported with --backend {backend}"
                    )
            vllm_producer = VLLM_PRODUCER_DYNAMO
        elif backend is None and vllm_producer is None:
            # Options that are built without a backend name no producer and keep the defaults of the fields.
            vllm_producer = VLLM_PRODUCER_DYNAMO
        else:
            vllm_producer = resolve_vllm_producer(
                vllm_producer,
                resume=bool(getattr(args, "resume", False)),
                checkpoint_dir=getattr(args, "checkpoint_dir", None),
                artifact_root=getattr(args, "fpm_artifact_root", None) or "fpm_forward_artifacts",
                smoke=bool(getattr(args, "smoke", False)),
            )

        measure_power = getattr(args, "fpm_measure_power", None)
        # On unless it is switched off, except for a backend of the self-benchmark registry whose plans measure
        # power only when asked (selfbench_api.py, ``Backend.power_by_default``). The backend decides which of
        # its plans may ask when the plan is made (``check_plan_inputs``, ``check_plan``).
        from .selfbench_registry import producer_backend

        selfbench = producer_backend(
            backend, POINT_SOURCE_AISIM_VLLM if vllm_producer == VLLM_PRODUCER_AISIM else POINT_SOURCE_DYNAMO
        )
        if selfbench is not None and not selfbench.power_by_default:
            measure_power = measure_power is True
        else:
            measure_power = measure_power is not False

        # The options that ask something of the self-benchmark request. Each field stays None unless its option
        # was given; --fpm-state names how both kinds of cached state come to exist.
        state = getattr(args, "fpm_state", None)
        time_budget = getattr(args, "fpm_time_budget", None)
        if time_budget is not None:
            time_budget = _positive_count(time_budget, "--fpm-time-budget", what=" of seconds")
        engine_options = getattr(args, "fpm_engine_option", None)
        if engine_options is not None:
            engine_options = _engine_options_json(engine_options)

        try:
            return cls(
                benchmark_points_json=points_json,
                benchmark_points_sha256=points_sha256,
                max_gpus=max_gpus,
                gpu_counts=tuple(counts),
                parallel_presets=requested_presets,
                parallel_axes=requested_axes,
                moe_backend=(getattr(args, "fpm_moe_backend", None) or "auto").strip(),
                attention_backend=(getattr(args, "fpm_attention_backend", None) or "auto").strip(),
                enable_wideep=(getattr(args, "fpm_enable_wideep", None) or "false").strip(),
                enable_eplb=(getattr(args, "fpm_enable_eplb", None) or "false").strip(),
                weight_quantizations=tuple(
                    dict.fromkeys(value.lower() for value in (getattr(args, "fpm_weight_quantizations", None) or ()))
                ),
                kv_cache_dtypes=tuple(dict.fromkeys(getattr(args, "fpm_kv_cache_dtypes", None) or ("auto",))),
                tp_sizes=_optional_size_list(getattr(args, "fpm_tp_sizes", None)),
                pp_sizes=pp_sizes,
                dp_sizes=_optional_size_list(getattr(args, "fpm_dp_sizes", None)),
                moe_tp_sizes=_optional_size_list(getattr(args, "fpm_moe_tp_sizes", None)),
                moe_ep_sizes=_optional_size_list(getattr(args, "fpm_moe_ep_sizes", None)),
                cp_sizes=cp_sizes,
                warmup_iterations=(
                    FPM_WARMUP_ITERATIONS
                    if getattr(args, "fpm_warmup_iterations", None) is None
                    else args.fpm_warmup_iterations
                ),
                vllm_max_model_len=VLLM_AUTO_FIT_MAX_MODEL_LEN if model_len is None else model_len,
                max_num_batched_tokens=getattr(args, "fpm_max_num_batched_tokens", None),
                max_num_seqs=getattr(args, "fpm_max_num_seqs", None),
                max_decode_batch_size=getattr(args, "fpm_max_decode_batch_size", None),
                max_prefill_isl=getattr(args, "fpm_max_prefill_isl", None),
                max_prefill_batch_size=getattr(args, "fpm_max_prefill_batch_size", None),
                max_prefill_cudagraph_size=max_prefill_capture_size,
                prefill_cudagraph_policy=cudagraph_policy or "explicit",
                worker_type=getattr(args, "fpm_worker_type", None),
                cudagraph_mode=getattr(args, "fpm_cudagraph_mode", None),
                cudagraph_capture_sizes=tuple(capture_sizes) if capture_sizes is not None else None,
                max_cudagraph_capture_size=getattr(args, "fpm_max_cudagraph_capture_size", None),
                gpu_memory_utilization=memory_fraction,
                decoder_replay=bool(getattr(args, "fpm_decoder_replay", False)),
                enforce_eager=enforce_eager,
                measure_power=measure_power,
                vllm_producer=vllm_producer,
                timing_source=timing_source,
                executor=executor,
                slurm_container_image=image,
                slurm_container_mounts=mounts,
                slurm_cpus_per_task=cpus,
                slurm_cpu_bind=cpu_bind,
                content_source=getattr(args, "fpm_content", None),
                content_seed=getattr(args, "fpm_content_seed", None),
                state_prefill_prefix=state,
                state_decode_context=state,
                time_budget_seconds=time_budget,
                engine_options_json=engine_options,
            )
        except ValueError as refused:
            # The checks of the options name a setting by its alias. Where the other option was typed, the
            # refusal names that one.
            if not typed:
                raise
            raise ValueError(_in_typed_spellings(str(refused), typed)) from refused

    def to_dict(self) -> dict[str, object]:
        result = {
            "decoder_replay": self.decoder_replay,
            "executor": self.executor,
            "slurm_container_image": self.slurm_container_image,
            "slurm_container_mounts": list(self.slurm_container_mounts),
            "max_gpus": self.max_gpus,
            "gpu_counts": list(self.gpu_counts),
            "parallel_presets": list(self.parallel_presets),
            "parallel_axes": list(self.parallel_axes),
            "moe_backend": self.moe_backend,
            "attention_backend": self.attention_backend,
            "enable_wideep": self.enable_wideep,
            "enable_eplb": self.enable_eplb,
            "weight_quantizations": list(self.weight_quantizations),
            "kv_cache_dtypes": list(self.kv_cache_dtypes),
            "tp_sizes": list(self.tp_sizes) if self.tp_sizes is not None else None,
            "pp_sizes": list(self.pp_sizes) if self.pp_sizes is not None else None,
            "dp_sizes": list(self.dp_sizes) if self.dp_sizes is not None else None,
            "moe_tp_sizes": list(self.moe_tp_sizes) if self.moe_tp_sizes is not None else None,
            "moe_ep_sizes": list(self.moe_ep_sizes) if self.moe_ep_sizes is not None else None,
            "cp_sizes": list(self.cp_sizes) if self.cp_sizes is not None else None,
            "global_warmup_iterations": self.warmup_iterations,
            "vllm_max_model_len": self.vllm_max_model_len,
            "max_decode_batch_size": self.max_decode_batch_size,
            "warmup_repeats": 0,
            "measurement_repeats": FPM_MEASUREMENT_REPEATS,
            "point_source": self.point_source,
            "prefill_sampling": self.prefill_sampling.to_dict(),
        }
        # The saved form of a plan of Dynamo's worker and of a plan of another backend holds neither key, as
        # before the producer option existed.
        if self.aisim_vllm_producer:
            result["vllm_producer"] = self.vllm_producer
            if self.timing_source is not None:
                result["timing_source"] = self.timing_source
        # Preserve the existing frozen-plan representation when the new shared
        # runtime limits are absent.
        if self.worker_type is not None:
            result["worker_type"] = self.worker_type
        if self.cudagraph_mode is not None:
            result["cudagraph_mode"] = self.cudagraph_mode
        if self.cudagraph_capture_sizes is not None:
            result["cudagraph_capture_sizes"] = list(self.cudagraph_capture_sizes)
        if self.max_cudagraph_capture_size is not None:
            result["max_cudagraph_capture_size"] = self.max_cudagraph_capture_size
        if self.slurm_cpus_per_task is not None:
            result["slurm_cpus_per_task"] = self.slurm_cpus_per_task
            result["slurm_cpu_bind"] = self.slurm_cpu_bind
        if self.max_num_batched_tokens is not None:
            result["max_num_batched_tokens"] = self.max_num_batched_tokens
        if self.max_num_seqs is not None:
            result["max_num_seqs"] = self.max_num_seqs
        if self.gpu_memory_utilization is not None:
            result["gpu_memory_utilization"] = self.gpu_memory_utilization
        if self.enforce_eager:
            result["enforce_eager"] = True
        if self.measure_power:
            result["measure_power"] = True
        if self.default_prefill_content is not None:
            result["default_prefill_content"] = self.default_prefill_content
        if self.benchmark_points_json is not None:
            result["benchmark_points"] = {
                "payload": json.loads(self.benchmark_points_json),
                "sha256": self.benchmark_points_sha256,
            }
            if self.benchmark_points_origin is not None:
                result["benchmark_points"]["origin"] = self.benchmark_points_origin
            if self.benchmark_points_dropped_json is not None:
                result["benchmark_points"]["dropped"] = json.loads(self.benchmark_points_dropped_json)
        # What the operator asked of the self-benchmark request, under the names of the request's blocks. A key
        # is written only for a field that is set, so the options of a plan without one read as they do above.
        content = {"source": self.content_source, "seed": self.content_seed}
        state = {"prefill_prefix": self.state_prefill_prefix, "decode_context": self.state_decode_context}
        for name, block in (("content", content), ("state", state)):
            given = {key: value for key, value in block.items() if value is not None}
            if given:
                result[name] = given
        if self.time_budget_seconds is not None:
            result["time_budget_seconds"] = self.time_budget_seconds
        if self.engine_options_json is not None:
            result["engine_options"] = self.engine_options
        return result


def add_fpm_arguments(parser: argparse.ArgumentParser) -> None:
    """Add FPM campaign controls to a collector or dedicated parser."""

    group = parser.add_argument_group(
        "FPM forward collection",
        "Whole-model forward-pass planning, execution, and publication.",
    )
    group.add_argument(
        "--fpm-worker-type",
        choices=("prefill", "decode", "aggregated"),
        default=None,
        help="Collect one serving role, or both phases of an aggregated engine.",
    )
    group.add_argument(
        "--fpm-cudagraph-mode",
        choices=("NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"),
        default=None,
    )
    group.add_argument("--fpm-cudagraph-capture-sizes", type=int, nargs="+", default=None)
    group.add_argument("--fpm-max-cudagraph-capture-size", type=int, default=None)
    group.add_argument(
        "--fpm-model-profile",
        default=None,
        metavar="PATH",
        help="JSON or YAML FPM model profile with exact deployment identities and rank-local resource bounds.",
    )
    group.add_argument(
        "--fpm-system-spec",
        default=None,
        metavar="PATH",
        help="Hardware YAML to freeze with --fpm-model-profile; onboard uses its saved campaign spec.",
    )
    group.add_argument(
        "--fpm-runtime-instrumentation",
        default=None,
        metavar="PATH",
        help="Frozen instrumentation manifest for verifying collection against accepted runtime observations.",
    )
    group.add_argument(
        "--fpm-runtime-launch",
        default=None,
        metavar="PATH",
        help="JSON launch facts from the accepted runtime probe; requires runtime instrumentation and configuration.",
    )
    group.add_argument(
        "--fpm-runtime-configuration",
        default=None,
        metavar="KEY",
        help="Checkpoint configuration key for runtime observations; requires instrumentation and launch facts.",
    )
    group.add_argument(
        "--fpm-enforce-eager",
        action="store_true",
        default=None,
        help=(
            "Freeze eager execution in the plan. vLLM uses worker --enforce-eager to disable CUDA graphs "
            "and torch.compile. SGLang uses --disable-cuda-graph for opt-in power collection. "
            f"vLLM: DeepSeek-V4.1 only, with {USE_DYNAMO_PRODUCER}."
        ),
    )
    # collect.py builds this parser for an operator collection as well, in images without the aisim package. So the
    # text holds the word of the default and does not ask ``default_vllm_producer`` (a test compares the two).
    group.add_argument(
        VLLM_PRODUCER_OPTION,
        choices=VLLM_PRODUCERS,
        default=None,
        help=(
            "Producer of a vLLM cell, included in the frozen plan. aisim starts AISim's own launcher in a stock vLLM "
            "image, without a Dynamo worker and without etcd; it needs --fpm-runtime-backend-version, measures no "
            f"power and runs no instrumentation bundle. dynamo starts Dynamo's vLLM worker, needs "
            f"{DYNAMO_PRODUCER_IMAGE}, and is the producer for power, runtime instrumentation, the GLM-5.3-Flash and "
            "DeepSeek-V4.1 adapters, Kimi K3.1 and a cell of several nodes. "
            f"A new campaign takes {VLLM_PRODUCER_AISIM}; --resume keeps the producer of the campaign it resumes. "
            "Only for --backend vllm."
        ),
    )
    group.add_argument(
        TIMING_SOURCE_OPTION,
        choices=TIMING_SOURCES,
        default=None,
        help=(
            f"Clock of every cell of a {USE_AISIM_PRODUCER} plan. auto, the default, takes it from the vLLM version "
            "of the image: cuda-event (vLLM's GPU iteration timing, or the cell fails) for 0.35.0 and later, host for "
            "an older release. The frozen plan holds cuda-event or host: one plan publishes on one clock."
        ),
    )
    group.add_argument(
        "--fpm-measure-power",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Measure each point's GPU power over a separate window after its latency sample (Dynamo "
            f"--benchmark-power-window-s); on by default with {USE_DYNAMO_PRODUCER}, included in the frozen plan, "
            f"never run by --smoke. Off with {USE_AISIM_PRODUCER}, whose launcher has no power window: the option is "
            "refused there, and --no-fpm-measure-power changes nothing. Opt-in with SGLang 0.5.23 for the eager TP2 "
            "pilot points."
        ),
    )
    group.add_argument(
        "--fpm-benchmark-points-file",
        metavar="PATH",
        default=None,
        help="Freeze a native point manifest into the plan; cannot be combined with --smoke.",
    )
    group.add_argument(
        "--fpm-decoder-replay",
        action="store_true",
        default=None,
        help=(
            "Use true bounded decoder replay; requires verified runtime support. "
            f"vLLM: DeepSeek-V4.1 only, with {USE_DYNAMO_PRODUCER}."
        ),
    )
    group.add_argument(
        "--fpm-max-model-len",
        type=_positive_or_auto_int,
        default=None,
        help="Maximum context length for both phases; defaults to the profile context or vLLM auto-fit (-1).",
    )
    group.add_argument(
        "--fpm-max-decode-batch-size",
        type=_positive_int,
        default=None,
        help="Optional native decode max-num-seqs bound.",
    )
    group.add_argument(
        "--fpm-max-gpus",
        type=_positive_int,
        default=None,
        help="Maximum GPUs used by one FPM deployment cell (required).",
    )
    group.add_argument(
        "--fpm-gpu-counts",
        nargs="+",
        type=_positive_int,
        default=None,
        help="Exact total-GPU counts to consider; defaults to powers of two up to the maximum.",
    )
    group.add_argument(
        "--fpm-parallel-presets",
        nargs="+",
        choices=PARALLEL_PRESETS,
        default=None,
        help="Typical deployment families: dense TP, MoE pure TP, TEP, or DEP.",
    )
    group.add_argument(
        "--fpm-parallel-axes",
        nargs="+",
        choices=PARALLEL_AXES,
        default=None,
        help="Deprecated compatibility filter; use --fpm-parallel-presets for new campaigns.",
    )
    group.add_argument(
        "--fpm-moe-backend",
        default=None,
        help=(
            "Engine MoE backend to pin (e.g. flashinfer_cutlass); default auto lets the engine decide. "
            f"For vLLM only with {USE_DYNAMO_PRODUCER}."
        ),
    )
    group.add_argument(
        "--fpm-attention-backend",
        default=None,
        help=(
            "Engine attention backend to pin; default auto lets the engine decide. "
            f"vLLM: Kimi K3.1 only, with {USE_DYNAMO_PRODUCER}."
        ),
    )
    group.add_argument(
        "--fpm-enable-wideep",
        choices=("true", "false"),
        default=None,
        help="Wide-EP on or off (boolean identity column; defaults to false).",
    )
    group.add_argument(
        "--fpm-enable-eplb",
        choices=("true", "false"),
        default=None,
        help=(
            "Expert-parallel load balancing on or off (boolean identity column; defaults to false). "
            f"For vLLM only with {USE_DYNAMO_PRODUCER}."
        ),
    )
    group.add_argument(
        "--fpm-weight-quantizations",
        nargs="+",
        default=None,
        help="Checkpoint-backed weight quantizations to retain; never changes checkpoint identity.",
    )
    group.add_argument(
        "--fpm-kv-cache-dtypes",
        nargs="+",
        default=None,
        help="Runtime KV-cache dtypes to collect; defaults to the generator/model setting.",
    )
    group.add_argument(
        "--fpm-model-config",
        default=None,
        metavar="PATH",
        help=(
            "Explicit local config.json (or directory containing it) for a model whose checkpoint is not "
            "locally accessible; the model remains identified by --model-path."
        ),
    )
    group.add_argument(
        "--fpm-warmup-iterations",
        type=_nonnegative_int,
        default=None,
        help=(
            "Global warmup decode iterations of the self-benchmark before the point sweep; "
            "does not repeat warmup for each point "
            f"(default: {FPM_WARMUP_ITERATIONS})."
        ),
    )
    group.add_argument(
        "--fpm-max-num-batched-tokens",
        type=_positive_int,
        default=None,
        help="Shared vLLM scheduled-token limit for prefill and decode; may be narrowed for prefill.",
    )
    group.add_argument(
        "--fpm-max-num-seqs",
        type=_positive_int,
        default=None,
        help="Shared vLLM sequence limit for prefill and decode; may be narrowed for prefill.",
    )
    group.add_argument(
        "--fpm-max-prefill-isl",
        dest="fpm_max_prefill_isl",
        type=_at_least_two_int,
        default=None,
        help=(
            "Maximum total scheduled prefill new-token axis; the batch=1 points also "
            "cover this per-request new-token length "
            "(defaults to the shared token limit, otherwise "
            f"{FPM_MAX_PREFILL_ISL} within supplied profile bounds)."
        ),
    )
    group.add_argument(
        "--fpm-max-prefill-batch-size",
        dest="fpm_max_prefill_batch_size",
        type=_positive_int,
        default=None,
        help="Optional narrower prefill max_num_seqs; defaults to shared/profile bounds or the Dynamo/vLLM value.",
    )
    group.add_argument(
        "--fpm-gpu-memory-utilization",
        type=_memory_fraction,
        default=None,
        help="vLLM fraction of total GPU memory for weights, runtime and KV cache; omitted uses the runtime default.",
    )
    group.add_argument(
        "--fpm-prefill-cudagraph-policy",
        choices=("runtime", "explicit"),
        default=None,
        help=(
            "Prefill graph policy: runtime leaves graph selection to vLLM; "
            "explicit retains the bounded capture axis (default)."
        ),
    )
    group.add_argument(
        "--fpm-max-prefill-cudagraph-size",
        dest="fpm_max_prefill_cudagraph_size",
        type=_positive_int,
        default=None,
        help=(
            "Largest prefill CUDA-graph capture size with the explicit policy; "
            f"defaults to {FPM_MAX_PREFILL_CUDAGRAPH_SIZE}. Cannot be combined with the runtime policy."
        ),
    )
    group.add_argument(
        "--fpm-artifact-root",
        default=None,
        help="Out-of-place root for generated artifacts, raw results, logs, and checkpoints.",
    )
    group.add_argument(
        "--fpm-database-root",
        default=None,
        help="Optional out-of-place systems/data root for formal database publication.",
    )
    group.add_argument(
        "--fpm-publish-partial",
        action="store_true",
        default=None,
        help="Publish rows from passed cells even when other cells failed (explicit opt-in; "
        "the checkpoint records exactly which cells are missing). Default keeps the "
        "all-cells-passed publication gate.",
    )
    for axis, option in (
        ("tp", "--fpm-tp-sizes"),
        ("pp", "--fpm-pp-sizes"),
        ("dp", "--fpm-dp-sizes"),
        ("moe_tp", "--fpm-moe-tp-sizes"),
        ("moe_ep", "--fpm-moe-ep-sizes"),
        ("cp", "--fpm-cp-sizes"),
    ):
        group.add_argument(
            option,
            nargs="+",
            type=_positive_int,
            default=None,
            help=f"Optional allowlist for the {axis} dimension.",
        )
    # The options below carry the names the self-benchmark request gives its fields. The first five are a second
    # spelling of an option above, their alias: each is an action of its own, with its own destination and no
    # ``type``, so the alias accepts what it accepts without them, and FPMCollectionOptions.from_args reads the
    # value, joins the two spellings and refuses two values for one setting.
    group.add_argument(
        "--fpm-context-length",
        default=None,
        metavar="TOKENS",
        help=(
            "Maximum context length for both phases: a positive number of tokens in decimal digits, or auto for "
            "the engine's own limit. Alias: --fpm-max-model-len, which takes -1 for auto; -1 is not a value of "
            "this option."
        ),
    )
    group.add_argument(
        "--fpm-memory-fraction",
        default=None,
        metavar="FRACTION",
        help=(
            "Fraction of total GPU memory for weights, runtime and KV cache, in (0, 1]; omitted uses the engine's "
            "default. Alias: --fpm-gpu-memory-utilization."
        ),
    )
    group.add_argument(
        "--fpm-graph-sizes",
        nargs="+",
        default=None,
        metavar="SIZE",
        help="Graph capture sizes the launch names for the engine. Alias: --fpm-cudagraph-capture-sizes.",
    )
    group.add_argument(
        "--fpm-max-prefill-graph-size",
        default=None,
        metavar="SIZE",
        help=(
            "Largest prefill graph capture size with the explicit policy; "
            f"defaults to {FPM_MAX_PREFILL_CUDAGRAPH_SIZE}. Alias: --fpm-max-prefill-cudagraph-size."
        ),
    )
    group.add_argument(
        "--fpm-graph-policy",
        choices=GRAPH_POLICIES,
        default=None,
        help=(
            "Graph policy: explicit retains the bounded capture axis (default), engine leaves graph selection to "
            "the engine, disabled runs without graphs. explicit and engine are --fpm-prefill-cudagraph-policy "
            "explicit and runtime (alias); disabled is --fpm-enforce-eager and cannot be combined with "
            "--fpm-prefill-cudagraph-policy."
        ),
    )
    # The five options below set a field of the request and nothing else. They are honoured for a backend that
    # is run through the request and refused for every other backend when the plan is made (planner.py,
    # ``build_collection_plan``).
    group.add_argument(
        "--fpm-content",
        choices=CONTENT_SOURCES,
        default=None,
        help=(
            "What the prompts of a point are made of (content.source of the self-benchmark request); auto lets "
            "the backend choose by the model. Only for a backend that is run through the request; refused for "
            "every other backend."
        ),
    )
    group.add_argument(
        "--fpm-content-seed",
        default=None,
        metavar="TEXT",
        help="Seed of every prompt, as text (content.seed). Only for a backend that is run through the request.",
    )
    group.add_argument(
        "--fpm-state",
        choices=STATE_REQUESTS,
        default=None,
        help=(
            "How the cached prefix of a prefill point and the context of a decode point come to exist "
            "(state.prefill_prefix and state.decode_context): computed by the engine (real), fabricated "
            "(synthetic), or the backend's choice (auto). Only for a backend that is run through the request."
        ),
    )
    group.add_argument(
        "--fpm-time-budget",
        default=None,
        metavar="SECONDS",
        help=(
            "Seconds after which a run starts no further point (run.time_budget_seconds). Only for a backend "
            "that is run through the request."
        ),
    )
    group.add_argument(
        "--fpm-engine-option",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Engine-specific option of the backend (engine.options); repeat for another key. VALUE is JSON "
            "where it is JSON (true, false, null, a number, text in double quotes) and plain text otherwise. "
            "Only for a backend that is run through the request."
        ),
    )


def add_fpm_generator_arguments(parser: argparse.ArgumentParser) -> None:
    """Expose deployment-only Generator inputs without importing its stack.

    Importing ``aisim.generator.api`` loads the rendering stack. That
    is appropriate during execution, but unnecessary for ``--plan-only`` and
    must not become a dependency of ordinary op-level collection.
    """

    group = parser.add_argument_group("FPM deployment inputs")
    group.add_argument(
        "--fpm-executor",
        choices=["kubernetes", "slurm"],
        default=None,
        help="Execution transport; Slurm runs inside an existing allocation.",
    )
    group.add_argument(
        "--fpm-slurm-container-image",
        default=None,
        help="Immutable Pyxis image reference or staged squashfs for Slurm.",
    )
    group.add_argument(
        "--fpm-slurm-container-mount",
        action="append",
        default=None,
        help="Pyxis SOURCE:TARGET mount; repeat for checkpoint/runtime/cache paths.",
    )
    group.add_argument(
        "--fpm-slurm-cpus-per-task",
        type=_positive_int,
        default=None,
        help="CPUs for each node's one-task Slurm step (new plans: 16); shared by local workers and schedulers.",
    )
    group.add_argument(
        "--fpm-slurm-cpu-bind",
        choices=["cores", "none"],
        default=None,
        help="Slurm node-task CPU binding (new plans: cores); no dedicated per-rank pinning.",
    )
    group.add_argument(
        "--generator-config",
        default=None,
        help="Deployment-only YAML containing supported K8sConfig fields.",
    )
    group.add_argument(
        "--generator-set",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Inline deployment-only K8sConfig override.",
    )
    group.add_argument(
        "--config-template-version",
        "--generated-config-version",
        dest="generated_config_version",
        default=None,
        help="Rejected for FPM; collection uses the default benchmark templates.",
    )
    group.add_argument(
        "--dynamo-version",
        "--generator-dynamo-version",
        dest="generator_dynamo_version",
        default=None,
        help="Optional Dynamo version provenance; does not select images or templates.",
    )
    group.add_argument(
        "--fpm-backend-version",
        default=None,
        help="Explicit backend data label; omitted labels use the observed runtime during publication.",
    )
    group.add_argument(
        "--fpm-runtime-backend-version",
        default=None,
        help=(
            "Observed backend package version, separate from the profile's custom data label; required for SGLang "
            "and for AISim's vLLM launcher (the default vLLM producer)."
        ),
    )
    group.add_argument("--namespace", default=None)
    group.add_argument("--model-cache", default=None, metavar="NAME[:MOUNT[:SUBPATH]]")
    group.add_argument("--transport", choices=["nvlink", "ib", "efa"], default=None)
    group.add_argument(
        "--fpm-orchestrator",
        choices=["lws", "grove"],
        default=None,
        help="Multi-node FPM resource orchestrator; defaults to lws.",
    )
    group.add_argument("--image-pull-secret", dest="image_pull_secret", default=None)


def reject_fpm_arguments_without_fpm(args: argparse.Namespace) -> None:
    """Fail when a user supplies FPM-only controls without selecting the op."""

    if FPM_FORWARD_OP in (args.ops or ()):
        return
    explicitly_set = []
    for name in (
        "fpm_max_gpus",
        "fpm_gpu_counts",
        "fpm_weight_quantizations",
        "fpm_kv_cache_dtypes",
        "fpm_model_config",
        "fpm_model_profile",
        "fpm_system_spec",
        "fpm_runtime_instrumentation",
        "fpm_runtime_launch",
        "fpm_runtime_configuration",
        "fpm_worker_type",
        "fpm_cudagraph_mode",
        "fpm_cudagraph_capture_sizes",
        "fpm_max_cudagraph_capture_size",
        "fpm_tp_sizes",
        "fpm_pp_sizes",
        "fpm_dp_sizes",
        "fpm_moe_tp_sizes",
        "fpm_moe_ep_sizes",
        "fpm_cp_sizes",
        "fpm_parallel_axes",
        "fpm_parallel_presets",
        "fpm_moe_backend",
        "fpm_attention_backend",
        "fpm_enable_wideep",
        "fpm_enable_eplb",
        "fpm_warmup_iterations",
        "fpm_max_model_len",
        "fpm_max_num_batched_tokens",
        "fpm_max_num_seqs",
        "fpm_gpu_memory_utilization",
        "fpm_prefill_cudagraph_policy",
        "fpm_max_prefill_isl",
        "fpm_max_prefill_batch_size",
        "fpm_max_prefill_cudagraph_size",
        "fpm_artifact_root",
        "fpm_max_decode_batch_size",
        "fpm_decoder_replay",
        "fpm_enforce_eager",
        "fpm_measure_power",
        "fpm_vllm_producer",
        "fpm_timing_source",
        "fpm_benchmark_points_file",
        "fpm_executor",
        "fpm_slurm_container_image",
        "fpm_slurm_container_mount",
        "fpm_slurm_cpus_per_task",
        "fpm_slurm_cpu_bind",
        "fpm_database_root",
        "fpm_publish_partial",
        "fpm_context_length",
        "fpm_memory_fraction",
        "fpm_graph_sizes",
        "fpm_max_prefill_graph_size",
        "fpm_graph_policy",
        "fpm_content",
        "fpm_content_seed",
        "fpm_state",
        "fpm_time_budget",
        "fpm_engine_option",
        # Deployment-only Generator inputs are registered unconditionally on
        # the collector CLI (an argv pre-scan cannot track argparse's own
        # abbreviation semantics), so the explicit-only discipline is enforced
        # here for them too.
        "generator_config",
        "generator_set",
        "generated_config_version",
        "generator_dynamo_version",
        "fpm_runtime_backend_version",
        "fpm_backend_version",
        "namespace",
        "model_cache",
        "transport",
        "fpm_orchestrator",
        "image_pull_secret",
    ):
        if getattr(args, name, None) is not None:
            explicitly_set.append("--" + name.replace("_", "-"))
    if explicitly_set:
        raise ValueError("FPM-only arguments require --ops fpm_forward: " + ", ".join(explicitly_set))
