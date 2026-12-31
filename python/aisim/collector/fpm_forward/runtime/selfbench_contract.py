# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The status rule of a result, the point checks, the counters of a step record, the checks of its samples and of
# its estimate, the id rule of a point, the agreement of the rank files of a run, the stamps of a point's cached
# state, the names of the rank files and of the merged file, the failure reasons of a point and the names of the
# variables that are retired here, but for the three named below, follow ai-dynamo/dynamo (Apache-2.0,
# https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/instrumented_scheduler.py, backend_args.py,
# benchmark_points.py and worker_factory.py and components/src/dynamo/common/forward_pass_metrics.py at
# b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md. Those files do not hold three of the
# retired names: DYN_BENCHMARK_POWER_WINDOW_S is the environment form of the flag --benchmark-power-window-s, as
# collector/fpm_forward/runner.py names it, DYN_BENCHMARK_TIMING_SOURCE is the environment form of the flag
# --benchmark-timing-source, and DYN_FPM_GC_FREEZE_INTERVAL_S is a variable with no flag. No upstream function or
# block of source is copied.

"""The self-benchmark contract: the request a pod is given, the result it writes, and the words both use.

This module runs inside the engine pod, where AISim is not installed, and on the collector host: standard
library only, and no import of another module of this folder. It names no engine. What an engine accepts,
checks and measures reaches it as data (a capability table) or as a ``BackendRules`` object.

One file, two module names
    The pod imports it flat (``import selfbench_contract``; the folder is on ``sys.path``) and the host as
    ``collector.fpm_forward.runtime.selfbench_contract``. A process that loads both has two copies of every
    class defined here. For that reason every function takes and returns JSON data (dict, list, str, int,
    float, bool, None), every refusal is a plain ``ValueError``, and no function tests the class of an object
    it is handed: a ``BackendRules`` object is used by its attributes and methods alone.

The request
    One JSON document per cell, ``aisim.selfbench.request`` version 1. ``read_request`` refuses an unknown
    key at every level of its closed part, refuses a missing required field, checks types and vocabularies,
    and returns the document with every default filled in. ``null`` always means the engine's default. Two
    parts are open: ``engine.options`` maps a backend name to a mapping of options, and ``engine.environment``
    maps variable names to text; the reader checks their shapes and a capability table decides their keys.
    ``request_text`` is the one text form of a document and ``request_sha256`` its digest. A result carries
    the digest of the request file as it was staged (``run.request_sha256``) and echoes the parsed document
    as it was read (``request``).

Nesting
    A request may be nested ``MAX_REQUEST_NESTING`` levels deep, which is 64, and a result, which holds its
    request, one level more (``MAX_RESULT_NESTING``); ``nesting`` says how the levels are counted.
    ``read_request``, ``validate_result``, ``validate_rank_set`` and ``validate_merged`` count the levels of
    what they are handed before any other check reads it, and a document above its number is a ``ValueError``
    like every other refusal: ``request: is nested deeper than 64 levels``, ``result: is nested deeper than
    65 levels``. The count makes no function call per level, so a document above its number is refused with
    that ``ValueError`` however deep it is, from every caller that has left the few frames of the
    interpreter's stack the refusal takes. A document within its number is then followed by checks that call
    a function per level and use up to about two frames of the stack for each level of the document; a
    caller that has left them less gets the interpreter's ``RecursionError``.

Capabilities
    A backend declares what it accepts as a table of rules, plain data (``check_capabilities`` gives the
    shape). ``capability_refusal`` decides one field from the table and returns the refusal text or None;
    ``request_refusals`` runs every field of a request through it. A planner calls the first with the values
    of a plan before a request exists, a pod calls the second, and both get the same text: the first reads
    its value through the request reader's check of the field, so both decide on the value as a request
    holds it.

The result
    ``aisim.selfbench.result`` version 4, one rank file per rank and one merged file. ``validate_result``
    checks one document, ``validate_rank_set`` the rank files of one node against each other, and
    ``validate_merged`` the merged file against them. Without a ``BackendRules`` object the engine's own
    numbers and blocks are checked as shapes only; with one, the request echo of a run that measured is held
    to the capability table, the fact rules are run again on the ``engine`` block, the ``protocol`` block is
    held to the request and the ``engine`` block, and the samples are held to the numbers the rules give for
    a step.

Statuses
    ``complete``  every planned point was measured or skipped with a reason. ``valid`` is true.
    ``partial``   the time budget ended the run once its grid, a grid with points, existed: before the first
                  point or between two points (stop reason ``timeout``).
    ``failed``    the run ended on a failure, with ``error.reason`` from the lists below, or on a stop
                  (reason ``stopped``): stop reason ``signal`` at any time, and ``timeout`` when the time
                  budget ended the run before its grid existed. A result that failed before the engine's
                  facts were read may lack ``engine``, and one that failed before its grid was built may
                  lack ``grid``.
    A grid without a point gives the time budget no result: a partial result leaves points unmeasured, and a
    failed result with the stop reason ``timeout`` has no grid.

Files
    ``result_paths`` gives the rank files and the merged file of ``run.output_path``, and
    ``resolved_arguments_path`` the dump of the engine's resolved arguments beside them. Readers open exactly
    these names.

Command line
    ``python3 selfbench_contract.py check-results <first rank> <mode> <versions> <rank file>...`` is the
    result check of the gate (``fpm_exec.sh``) for version 4 files, with the gate's exit statuses: 0 accepted,
    10 a rank file is pending, 11 the merged file is pending, 20 invalid. It has no rules object, so what
    needs one stays with the pod and the host (``check_results`` lists it).
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import math
import pathlib
import re
import sys
from typing import Any

# ---------------------------------------------------------------------------------------------------------------
# Names and versions
# ---------------------------------------------------------------------------------------------------------------

REQUEST_SCHEMA = "aisim.selfbench.request"
REQUEST_SCHEMA_VERSION = 1
RESULT_SCHEMA = "aisim.selfbench.result"
RESULT_SCHEMA_VERSION = 4

# How many levels of nesting a document may have, counted as ``nesting`` counts them. The closed parts of both
# documents are nested less than ten levels deep, so the numbers leave room for the open parts. Many checks
# follow the nesting of a document with a function call per level, and a document nested without a bound would
# end them where the interpreter's stack ends, at a depth that depends on the caller. ``read_request`` and
# the validators of a result therefore count the levels first and refuse a document above its number. A
# result holds its request, which is one level more.
MAX_REQUEST_NESTING = 64
MAX_RESULT_NESTING = MAX_REQUEST_NESTING + 1

ARTIFACT_RANK = "rank"
ARTIFACT_MERGED = "merged"
ARTIFACT_TYPES = (ARTIFACT_RANK, ARTIFACT_MERGED)

# ---------------------------------------------------------------------------------------------------------------
# Vocabularies. Each is defined here and nowhere else.
# ---------------------------------------------------------------------------------------------------------------

STATUS_COMPLETE = "complete"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"
STATUSES = (STATUS_COMPLETE, STATUS_PARTIAL, STATUS_FAILED)

STOP_REASON_TIMEOUT = "timeout"  # the time budget of the run passed
STOP_REASON_SIGNAL = "signal"  # the run was told to stop
STOP_REASONS = (STOP_REASON_TIMEOUT, STOP_REASON_SIGNAL)

# Why one point failed, for every backend.
REASON_BATCH_SIZE_MISMATCH = "measured_batch_size_mismatch"
REASON_PREFILL_TOKENS_MISMATCH = "measured_prefill_tokens_mismatch"
REASON_KV_READ_MISMATCH = "measured_kv_read_mismatch"
REASON_DECODE_CONTEXT_MISMATCH = "measured_decode_context_mismatch"
REASON_NO_STEP_RECORD = "no_step_record_before_deadline"
REASON_CACHED_STATE_INVALID = "cached_state_validation_failed"
REASON_CACHED_STATE_UNAVAILABLE = "cached_state_unavailable"
REASON_SAMPLES_DISAGREE = "samples_disagree"
POINT_FAILURE_REASONS = (
    REASON_BATCH_SIZE_MISMATCH,
    REASON_PREFILL_TOKENS_MISMATCH,
    REASON_KV_READ_MISMATCH,
    REASON_DECODE_CONTEXT_MISMATCH,
    REASON_NO_STEP_RECORD,
    REASON_CACHED_STATE_INVALID,
    REASON_CACHED_STATE_UNAVAILABLE,
    REASON_SAMPLES_DISAGREE,
)

# Why a run failed outside any point, for every backend.
REASON_REJECTED = "rejected"  # the request or an input of the run was refused; error.detail says what
REASON_FACTS_MISMATCH = "resolved_facts_mismatch"  # the engine resolved another value than the request asks for
REASON_UNDECLARED_ENVIRONMENT = "undeclared_engine_environment"  # an engine variable would change the run
REASON_ENGINE_REFUSED = "engine_refused"  # the engine refused to start; error.engine_message is its text
REASON_ENGINE_CALL_FAILED = "engine_call_failed"
REASON_DATASET_UNAVAILABLE = "dataset_unavailable"
REASON_DATASET_DIGEST_MISMATCH = "dataset_digest_mismatch"
REASON_DATASET_EMPTY = "dataset_empty"
REASON_TOKENIZER_UNAVAILABLE = "tokenizer_unavailable"
REASON_CONTENT_TOO_SHALLOW = "content_too_shallow"
REASON_STOPPED = "stopped"
REASON_INTERNAL = "internal_error"
RUN_FAILURE_REASONS = (
    REASON_REJECTED,
    REASON_FACTS_MISMATCH,
    REASON_UNDECLARED_ENVIRONMENT,
    REASON_ENGINE_REFUSED,
    REASON_ENGINE_CALL_FAILED,
    REASON_DATASET_UNAVAILABLE,
    REASON_DATASET_DIGEST_MISMATCH,
    REASON_DATASET_EMPTY,
    REASON_TOKENIZER_UNAVAILABLE,
    REASON_CONTENT_TOO_SHALLOW,
    REASON_STOPPED,
    REASON_INTERNAL,
)

# A reason that only one backend has is written with the backend's name in front: "<backend>:<word>".
BACKEND_REASON_SEPARATOR = ":"

# The sentence with which a failed result says that the time budget of its run had passed. A producer writes it
# at the end of ``error.detail`` of a failed result whose failure was recorded after the time budget had ended
# the sweep: after the detail of the failure and "; ", or alone for a failure without a detail. A sweep has a
# grid, and with a grid the stop reason ``timeout`` belongs to a partial result alone: the stop reason of such
# a failed result is ``signal`` for the reason ``stopped`` and null for every other reason, so this sentence
# is the one place where it tells of the time budget. No validator holds it.
DETAIL_TIME_BUDGET_PASSED = "the time budget of the run had passed"

# Why the grid rules left a region out before the run.
EXCLUSION_ABOVE_ENGINE_LIMIT = "above_engine_limit"
EXCLUSION_STATE_UNAVAILABLE = "state_preparation_unavailable"
EXCLUSION_NOT_SUPPORTED = "not_supported_by_engine"
GRID_EXCLUSION_REASONS = (EXCLUSION_ABOVE_ENGINE_LIMIT, EXCLUSION_STATE_UNAVAILABLE, EXCLUSION_NOT_SUPPORTED)

# Exit codes of the pod entry point. The gate uses 1, 2, 124, 130 and 143 itself and argparse exits 2, so these
# stay apart from them.
EXIT_COMPLETE = 0
EXIT_REJECTED = 64  # the run ended before its first point: the request, the environment or the facts check
EXIT_FAILED = 65
EXIT_TIME_BUDGET = 66  # the time budget ended the run; the result is partial
EXIT_INTERNAL = 70

# The exit code of a failed run, by its run reason. A refusal by the engine and an engine variable that changes
# the run end before the first point, like a refused request. A run that failed with a point reason or with a
# backend's own reason exits with EXIT_FAILED (``exit_code``).
RUN_REASON_EXIT_CODES = {
    REASON_REJECTED: EXIT_REJECTED,
    REASON_FACTS_MISMATCH: EXIT_REJECTED,
    REASON_UNDECLARED_ENVIRONMENT: EXIT_REJECTED,
    REASON_ENGINE_REFUSED: EXIT_REJECTED,
    REASON_ENGINE_CALL_FAILED: EXIT_FAILED,
    REASON_DATASET_UNAVAILABLE: EXIT_FAILED,
    REASON_DATASET_DIGEST_MISMATCH: EXIT_FAILED,
    REASON_DATASET_EMPTY: EXIT_FAILED,
    REASON_TOKENIZER_UNAVAILABLE: EXIT_FAILED,
    REASON_CONTENT_TOO_SHALLOW: EXIT_FAILED,
    REASON_STOPPED: EXIT_FAILED,
    REASON_INTERNAL: EXIT_INTERNAL,
}

# Words of the request.
PHASE_PREFILL = "prefill"
PHASE_DECODE = "decode"
PHASES = (PHASE_PREFILL, PHASE_DECODE)
POINTS_GENERATED = "generated"
POINTS_MANIFEST = "manifest"
POINTS_SOURCES = (POINTS_GENERATED, POINTS_MANIFEST)
AUTO = "auto"  # the backend chooses, and the result says what it chose
CONTENT_SEEDED_TOKEN_IDS = "seeded_token_ids"
CONTENT_DATASET_TEXT = "dataset_text"
CONTENT_SOURCES = (AUTO, CONTENT_SEEDED_TOKEN_IDS, CONTENT_DATASET_TEXT)
STATE_REAL = "real"  # the cached state was computed by the engine
STATE_SYNTHETIC = "synthetic"  # the cached state was fabricated
STATE_REQUESTS = (AUTO, STATE_REAL, STATE_SYNTHETIC)
GRAPHS_ENGINE = "engine"
GRAPHS_EXPLICIT = "explicit"
GRAPHS_DISABLED = "disabled"
GRAPH_POLICIES = (GRAPHS_ENGINE, GRAPHS_EXPLICIT, GRAPHS_DISABLED)
GC_POLICIES = ("default", "freeze")
CLOCK_HOST = "host"
CLOCK_GPU = "gpu"
CLOCKS = (AUTO, CLOCK_HOST, CLOCK_GPU)
POINT_FAILURE_STOP = "stop"
POINT_FAILURE_SKIP = "skip"
ON_POINT_FAILURE = (POINT_FAILURE_STOP, POINT_FAILURE_SKIP)

# Words of the result.
STATE_NOT_APPLICABLE = "not_applicable"  # a prefill point without cached tokens and without a stamp: no state
POINT_STATES = (STATE_REAL, STATE_SYNTHETIC, STATE_NOT_APPLICABLE)
METRIC_WALL_TIME = "wall_time"
METRIC_GPU_TIME = "gpu_time"
TIMING_METRICS = (METRIC_WALL_TIME, METRIC_GPU_TIME)
# What became of the engine's GPU time of a step: every sample has it, the run has none, or it was taken and
# cannot be trusted.
TIMING_COMPLETE = "complete"
TIMING_UNAVAILABLE = "unavailable"
TIMING_INVALID = "invalid"
TIMING_STATUSES = (TIMING_COMPLETE, TIMING_UNAVAILABLE, TIMING_INVALID)
LIMIT_SCOPES = ("identical", "common_minimum")
GRAPH_RESOLUTIONS = ("configured", "resolved")
RANK_ALIGNMENTS = ("barrier", "engine_blocker")

# Verdicts of a row of checks[]: the resolved value is what the request asks for; the engine resolved another
# value that the rule accepts and the run goes on with it; the two do not agree and the run ends.
VERDICT_PASS = "pass"
VERDICT_ADJUSTED = "adjusted"
VERDICT_FAIL = "fail"
CHECK_VERDICTS = (VERDICT_PASS, VERDICT_ADJUSTED, VERDICT_FAIL)

# How the kept samples of a point become its one value. A backend's own method carries the backend's name in
# front, like a reason ("<backend>:<word>"). Its value is not computed here, so it is checked as a word only.
ESTIMATE_SINGLE_SAMPLE = "single_sample"  # one sample is kept and is the value
ESTIMATE_UPPER_MEDIAN = "upper_median"  # the kept samples in ascending order, the one at index len // 2
ESTIMATE_METHODS = (ESTIMATE_SINGLE_SAMPLE, ESTIMATE_UPPER_MEDIAN)

# Entries of a point's "sample_reasons" that say how its cached state came to exist, by point type. A result
# row states the same in "state"; a row whose state disagrees with these stamps is refused.
REAL_STATE_STAMPS = {PHASE_PREFILL: "prefill_real_seed", PHASE_DECODE: "kvwarm_real_kv"}
SYNTHETIC_STATE_STAMPS = {PHASE_PREFILL: "prefill_fake_prefix", PHASE_DECODE: "kvwarm_fake_fallback"}
STATE_STAMPS = (*REAL_STATE_STAMPS.values(), *SYNTHETIC_STATE_STAMPS.values())

# The kind of the diagnostics[] entry that reports a retired variable found set in the pod. The entry holds
# the name and nothing else: {"kind": ..., "name": ...}.
DIAGNOSTIC_RETIRED_NAME = "retired_environment_name"

# The counters of one step record, in the order they are written.
SCHEDULED_REQUEST_KEYS = (
    "num_prefill_requests",
    "sum_prefill_tokens",
    "sum_prefill_kv_tokens",
    "num_decode_requests",
    "sum_decode_kv_tokens",
)

# ---------------------------------------------------------------------------------------------------------------
# Retired names
# ---------------------------------------------------------------------------------------------------------------

# Variables of the interface that the request replaces. The pod entry point never reads one of them: a row
# depends on the request, the engine's command line and the declared engine variables, and on nothing else
# that is set in the pod. One that is set is recorded by name (``retired_names_set``) and changes nothing.
# Each line names the request field that took the variable's place; a flag is listed by the name of its
# variable.
#
# Three of the names are not in the Dynamo files that the header of this module names.
# DYN_BENCHMARK_POWER_WINDOW_S is the environment form of the flag --benchmark-power-window-s, as
# ``collector/fpm_forward/runner.py`` names it (``POWER_WINDOW_ENV``). DYN_BENCHMARK_TIMING_SOURCE is the
# environment form of the flag --benchmark-timing-source, and DYN_FPM_GC_FREEZE_INTERVAL_S is a variable with no
# flag.
RETIRED_ENV_NAMES = (
    "DYN_BENCHMARK_MODE",  # workload.phases
    "DYN_BENCHMARK_POINTS_FILE",  # workload.points.manifest
    "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES",  # workload.points.caps.prefill_new_token_samples
    "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES",  # workload.points.caps.prefill_cached_token_samples
    "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES",  # workload.points.caps.prefill_batch_size_samples
    "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES",  # workload.points.caps.decode_context_token_samples
    "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES",  # workload.points.caps.decode_batch_size_samples
    "DYN_BENCHMARK_MAX_BATCH_SIZE",  # workload.points.caps.decode_max_batch_size
    # The five granularity settings have no field of their own: the vLLM producer sets a sample cap from each.
    "DYN_BENCHMARK_PREFILL_GRANULARITY",
    "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY",
    "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY",
    "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY",
    "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY",
    "DYN_BENCHMARK_COLLECT_IMBALANCED",  # workload.imbalanced
    "DYN_FPM_BENCH_COLLECT_IMBALANCED",  # workload.imbalanced
    "DYN_BENCHMARK_RANDOMIZE_KDA_STATE",  # an option under engine.options
    "DYN_BENCHMARK_HYBRID_LIVE_STATE",  # an option under engine.options
    "DYN_BENCHMARK_WARMUP_ITERATIONS",  # measurement.warmup_iterations
    "DYN_BENCHMARK_OUTPUT_PATH",  # run.output_path
    "DYN_FPM_BENCHMARK_OUTPUT_PATH",  # run.output_path
    "DYN_BENCHMARK_TIMEOUT",  # run.time_budget_seconds
    "DYN_BENCHMARK_POWER_WINDOW_S",  # measurement.power_window_seconds
    "DYN_BENCH_CONTENT_SEED",  # content.seed
    "DYN_BENCH_PREFILL_CONTENT",  # content.source
    "DYN_BENCH_POOL_TAG",  # an option under engine.options
    "DYN_BENCH_PREFILL_REAL_SEED",  # state.prefill_prefix
    "DYN_BENCH_KV_WARMUP",  # state.decode_context
    "DYN_BENCH_KV_WARMUP_DATASET",  # content.dataset.uri
    "DYN_BENCH_KV_WARMUP_SHA256",  # content.dataset.sha256
    "DYN_BENCH_KV_WARMUP_CACHE_DIR",  # content.dataset.cache_dir
    "DYN_BENCH_GIANT_KV_REPEATS",  # measurement.decode_repeats
    "DYN_BENCH_GIANT_KV_THRESHOLD",  # an option under engine.options
    "DYN_FPM_GC_POLICY",  # measurement.gc_policy
    "DYN_FPM_GC_FREEZE_INTERVAL_S",  # measurement.gc_policy
    "DYN_FPM_WORKER_ID",  # run.label
    "DYN_FORWARDPASS_METRIC_PORT",  # an option under engine.options
    "DYN_BENCHMARK_TIMING_SOURCE",  # measurement.clock
)


def retired_names_set(environment: Any) -> list[str]:
    """The retired names that ``environment`` (a mapping of name to value) holds, sorted.

    A name that is set to the empty string counts as set: the list says which names the pod was given,
    whatever they hold.
    """
    return sorted(name for name in RETIRED_ENV_NAMES if name in environment)


def retired_name_diagnostic(name: str) -> dict[str, Any]:
    """The diagnostics[] entry for a retired name that is set in the pod. It carries the name, never the value."""
    if name not in RETIRED_ENV_NAMES:
        raise ValueError(f"{name!r} is not a retired name")
    return {"kind": DIAGNOSTIC_RETIRED_NAME, "name": name}


def environment_record(
    environment: Any, declared: Any, clear_names: Any = (), engine_prefixes: Any = ()
) -> dict[str, Any]:
    """The ``environment`` block of a result, from the variables of the pod.

    environment
        A mapping of name to value: the variables as the pod entry point inherited them.
    declared
        The request's ``engine.environment``. It is copied into the block.
    clear_names
        Names of engine variables whose value is recorded as it is. The rules of a backend need these values
        to decide whether a variable changes a run.
    engine_prefixes
        The prefixes of the engine's own variables. Every variable under one of them is recorded, and so is
        every declared variable that is set.

    A variable in ``clear_names`` or in ``declared`` is recorded as ``{"value": text}``. Every other engine
    variable is recorded as ``{"sha256": digest of its value}``: result files are kept as they are written,
    and a value that reached the pod as a private input must not be readable in them. The digest is taken of
    the bytes the variable holds: Python hands a value that is not UTF-8 over with its stray bytes escaped as
    surrogates, and they are turned back into those bytes before they are hashed.
    """
    clear = set(clear_names) | set(declared)
    prefixes = tuple(engine_prefixes)
    engine = {}
    for name in sorted(environment):
        if name not in declared and not name.startswith(prefixes):
            continue
        value = environment[name]
        if name in clear:
            engine[name] = {"value": value}
        else:
            engine[name] = {"sha256": sha256_hex(value.encode("utf-8", "surrogateescape"))}
    return {"retired_set": retired_names_set(environment), "engine": engine, "declared": dict(declared)}


# ---------------------------------------------------------------------------------------------------------------
# Value checks. Nothing here repairs or coerces. Every refusal is a ValueError that starts with the key path.
# ---------------------------------------------------------------------------------------------------------------

SHA256_HEX_DIGITS = 64
LOWER_HEX_DIGITS = frozenset("0123456789abcdef")
_SHOWN_CHARACTERS = 200


def _shown(value: Any) -> str:
    """A rejected value for a message: its JSON text, cut after 200 characters.

    A value that is nested too deeply to be written is shown by the name of its type. Only a value that no
    reader held to a nesting limit can be one: an argument that is not a document, such as the value of a
    capability rule outside the request.
    """
    try:
        try:
            text = json.dumps(value, sort_keys=True)
        except (TypeError, ValueError):
            text = repr(value)
    except RecursionError:
        return f"a {type(value).__name__} that is nested too deeply to be shown"
    return _cut(text)


def _cut(text: str) -> str:
    """``text`` for a message: whole up to 200 characters, else its first 200 and then how long it is."""
    if len(text) <= _SHOWN_CHARACTERS:
        return text
    return f"{text[:_SHOWN_CHARACTERS]}... ({len(text)} characters)"


def _listed(values: Any) -> str:
    return ", ".join(_shown(value) for value in values)


def _fail(path: str, problem: str) -> None:
    raise ValueError(f"{path}: {problem}")


def nesting(value: Any, stop_above: int | None = None) -> int:
    """How many levels of containers ``value`` holds inside each other.

    A dict, a list and a tuple are containers. A value that is none of them has level 0. A container that
    holds no container has level 1, an empty one included, and each container inside another is one level
    more; so a document, which is a container itself, has level 1 when it is flat. Of a dict the values are
    followed and the keys are not: a key of JSON data is text.

    The levels are counted with a list of the containers still to visit and without a function call per
    level. The count therefore gives one answer from every caller, however deep ``value`` is and however much
    of the interpreter's stack the caller has used.

    With ``stop_above`` the count ends at the first container above that level and returns the level of that
    container, ``stop_above + 1``: enough to say that a limit is passed. It is also the one form that ends
    for a value that holds itself, which is not JSON data and has no level.
    """
    deepest = 0
    pending = [(value, 1)]
    while pending:
        item, level = pending.pop()
        if isinstance(item, dict):
            children: Any = item.values()
        elif isinstance(item, (list, tuple)):
            children = item
        else:
            continue
        if level > deepest:
            deepest = level
            if stop_above is not None and level > stop_above:
                return level
        pending.extend((child, level + 1) for child in children if isinstance(child, (dict, list, tuple)))
    return deepest


def _check_nesting(value: Any, path: str, limit: int, inside: int = 0) -> None:
    """Refuse the document named ``path`` when it is nested deeper than ``limit`` levels.

    ``value`` is the document, or a part of it that lies ``inside`` levels below the top of the document. A
    caller makes this check before any check that follows the nesting of ``value`` with function calls.
    """
    allowed = limit - inside
    if nesting(value, stop_above=allowed) > allowed:
        _fail(path, f"is nested deeper than {limit} levels")


def _has_utf8_form(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _utf8_data(value: Any, path: str) -> None:
    """Refuse a text that cannot be encoded as UTF-8, such as a lone surrogate, at any depth of ``value``.

    The texts are the values and the keys of ``value``. A request is held to this, because its file is hashed
    and staged as UTF-8. A result is not: it records what the pod was given and what the engine said, and a
    stray byte in one of those must not turn the record of a run into a file that no reader accepts.
    """
    if isinstance(value, str):
        if not _has_utf8_form(value):
            _fail(path, f"must be text that can be encoded as UTF-8, got {_shown(value)}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _utf8_data(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                continue  # the reader of the block refuses the key
            if not _has_utf8_form(key):
                _fail(path, f"keys must be text that can be encoded as UTF-8, got {_shown(key)}")
            _utf8_data(item, f"{path}.{key}")


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str):
        _fail(path, f"must be text, got {_shown(value)}")
    if not value:
        _fail(path, "must not be empty")
    return value


def _any_text(value: Any, path: str) -> str:
    if not isinstance(value, str):
        _fail(path, f"must be text, got {_shown(value)}")
    return value


def _int(value: Any, path: str, minimum: int | None = None) -> int:
    if type(value) is not int:  # a bool is not a count, and a float is not an int
        _fail(path, f"must be an integer, got {_shown(value)}")
    if minimum is not None and value < minimum:
        _fail(path, f"must be at least {minimum}, got {value}")
    return value


def _number(value: Any, path: str, minimum: float | None = None, above: float | None = None) -> Any:
    if type(value) not in (int, float) or not math.isfinite(value):
        _fail(path, f"must be a finite number, got {_shown(value)}")
    if minimum is not None and value < minimum:
        _fail(path, f"must be at least {minimum}, got {value}")
    if above is not None and value <= above:
        _fail(path, f"must be above {above}, got {value}")
    return value


def _seconds(value: Any, path: str) -> float:
    """A measured time: a float (not an int, not a bool), finite and above zero."""
    if type(value) is not float or not math.isfinite(value) or value <= 0:
        _fail(path, f"must be a float above zero, got {_shown(value)}")
    return value


def _bool(value: Any, path: str) -> bool:
    if type(value) is not bool:
        _fail(path, f"must be true or false, got {_shown(value)}")
    return value


def _word(value: Any, path: str, words: Any) -> str:
    if not isinstance(value, str) or value not in words:
        _fail(path, f"must be one of {_listed(words)}, got {_shown(value)}")
    return value


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(path, f"must be an object, got {_shown(value)}")
    for key in value:
        if not isinstance(key, str):
            _fail(path, f"keys must be text, got {_shown(key)}")
    return value


def _list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        _fail(path, f"must be a list, got {_shown(value)}")
    return value


def _keys(value: dict[str, Any], path: str, required: Any, optional: Any = ()) -> None:
    """Refuse a key that is neither required nor optional, then a required key that is missing."""
    unknown = sorted(key for key in value if key not in required and key not in optional)
    if unknown:
        _fail(path, f"unknown key {_listed(unknown)}")
    for key in required:
        if key not in value:
            _fail(f"{path}.{key}", "is required")


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or len(value) != SHA256_HEX_DIGITS or not set(value) <= LOWER_HEX_DIGITS:
        _fail(path, f"must be the 64 lower-case hexadecimal digits of a SHA-256, got {_shown(value)}")
    return value


def _json(value: Any, path: str) -> Any:
    """Refuse a value that is not JSON data: text keys at every depth, no NaN and no infinity."""
    if value is None or isinstance(value, (str, bool)) or type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            _fail(path, f"must be a finite number, got {value!r}")
        return value
    if isinstance(value, list):
        for index, item in enumerate(value):
            _json(item, f"{path}[{index}]")
        return value
    if isinstance(value, dict):
        for key, item in _mapping(value, path).items():
            _json(item, f"{path}.{key}")
        return value
    _fail(path, f"must be JSON data, got {type(value).__name__}")
    return None


def _same(left: Any, right: Any) -> bool:
    """Equality of JSON data in which true is not 1. A tuple counts as a list, so a table may be written with either."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) or isinstance(right, dict):
        if not (isinstance(left, dict) and isinstance(right, dict)) or left.keys() != right.keys():
            return False
        return all(_same(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not (isinstance(left, (list, tuple)) and isinstance(right, (list, tuple))) or len(left) != len(right):
            return False
        return all(_same(one, other) for one, other in zip(left, right, strict=True))
    return left == right


def sha256_hex(data: bytes) -> str:
    """The SHA-256 of ``data`` as 64 lower-case hexadecimal digits, the form of every digest in both documents."""
    return hashlib.sha256(data).hexdigest()


def _refuse_constant(name: str) -> None:
    raise ValueError(f"{name} is not a JSON value")


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"the key {key!r} is given twice in one object")
        result[key] = value
    return result


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"the number {_shown(text)} is outside the range of a float")
    return value


def load_json(text: str) -> Any:
    """Parse JSON text. Every refusal is a ``ValueError``.

    Invalid JSON raises ``json.JSONDecodeError``, which is a ``ValueError`` too. Refused beside it: NaN, an
    infinity, a number so large that it would be read as an infinity, a key given twice in one object, and
    text that is nested more deeply than the parser follows.
    """
    try:
        return json.loads(
            text, parse_constant=_refuse_constant, parse_float=_finite_float, object_pairs_hook=_strict_object
        )
    except RecursionError as error:
        raise ValueError("the text is nested too deeply") from error


# ---------------------------------------------------------------------------------------------------------------
# Result names
# ---------------------------------------------------------------------------------------------------------------

# The dump of the engine's resolved arguments, one per node, beside the result files.
RESOLVED_ARGUMENTS_NAME = "resolved-config-node{node_rank}.json"


def _file_path(path: Any, name: str) -> pathlib.PurePosixPath:
    """Parse a result path, refusing a form that has no file name.

    The gate's shell, the rank naming and the file write disagree about a path with a trailing slash, so such
    a path is refused before anything is derived from it.
    """
    if not isinstance(path, str) or not path:
        _fail(name, f"must name a file, got {_shown(path)}")
    parsed = pathlib.PurePosixPath(path)
    if path.endswith("/") or not parsed.name:
        _fail(name, f"must name a file, got {_shown(path)}")
    return parsed


def result_paths(output_path: str, rank_count: int, first_rank: int = 0) -> dict[str, Any]:
    """The result files of one node: ``{"rank_paths": [...], "merged_path": str}``.

    ``output_path`` is ``run.output_path`` of the request. Rank 0 writes that path unchanged; rank ``r``
    writes ``<stem>_dp<r><suffix>`` beside it. The merged file is named after the first rank file of the node,
    ``<stem>_merged<suffix>``. A node holds the ranks ``first_rank`` to ``first_rank + rank_count - 1``; a cell
    on one node holds all of them, from rank 0.

    These are the only names a reader opens. ``files[]`` of a merged file lists the rank files by the last
    component of these paths.
    """
    parsed = _file_path(output_path, "output_path")
    _int(rank_count, "rank_count", minimum=1)
    _int(first_rank, "first_rank", minimum=0)
    rank_paths = []
    for rank in range(first_rank, first_rank + rank_count):
        if rank == 0:
            rank_paths.append(output_path)
        else:
            rank_paths.append(str(parsed.with_name(f"{parsed.stem}_dp{rank}{parsed.suffix}")))
    first = pathlib.PurePosixPath(rank_paths[0])
    return {"rank_paths": rank_paths, "merged_path": str(first.with_name(f"{first.stem}_merged{first.suffix}"))}


def resolved_arguments_path(output_path: str, node_rank: int = 0) -> str:
    """The path of the dump of the engine's resolved arguments: in the folder of ``output_path``."""
    parsed = _file_path(output_path, "output_path")
    _int(node_rank, "node_rank", minimum=0)
    return str(parsed.with_name(RESOLVED_ARGUMENTS_NAME.format(node_rank=node_rank)))


def file_entry(name: str, data: bytes) -> dict[str, Any]:
    """The ``files[]`` entry of a rank file: its name without a folder, and the digest and size of its bytes."""
    return {"name": pathlib.PurePosixPath(name).name, "sha256": sha256_hex(data), "bytes": len(data)}


# ---------------------------------------------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------------------------------------------

_REQUIRED = object()  # the default of a field that has none
_ABSENT = object()

DEFAULT_OUTPUT_PATH = "/results/benchmark.json"
DEFAULT_TIME_BUDGET_SECONDS = 10200
DEFAULT_STOP_GRACE_SECONDS = 30


def _constant(expected: Any) -> Any:
    def check(value: Any, path: str) -> Any:
        if type(value) is not type(expected) or value != expected:
            _fail(path, f"must be {_shown(expected)}, got {_shown(value)}")
        return value

    return check


def _nullable(check: Any) -> Any:
    def checked(value: Any, path: str) -> Any:
        return None if value is None else check(value, path)

    return checked


def _at_least(minimum: int) -> Any:
    def check(value: Any, path: str) -> int:
        return _int(value, path, minimum=minimum)

    return check


def _one_of(words: Any) -> Any:
    def check(value: Any, path: str) -> str:
        return _word(value, path, words)

    return check


def _positive_number(value: Any, path: str) -> Any:
    return _number(value, path, above=0)


def _memory_fraction(value: Any, path: str) -> Any:
    _number(value, path, above=0)
    if value > 1:
        _fail(path, f"must be at most 1, got {value}")
    return value


def _output_path(value: Any, path: str) -> str:
    _file_path(value, path)
    return value


def _sizes(value: Any, path: str) -> list[int]:
    return [_int(item, f"{path}[{index}]", minimum=1) for index, item in enumerate(_list(value, path))]


def _phases(value: Any, path: str) -> list[str]:
    phases = [_word(item, f"{path}[{index}]", PHASES) for index, item in enumerate(_list(value, path))]
    # One entry per phase, prefill before decode: the order in which a run of both executes them.
    if not phases or phases != [phase for phase in PHASES if phase in phases]:
        _fail(path, f'must be ["prefill"], ["decode"] or ["prefill", "decode"], got {_shown(value)}')
    return phases


def _environment(value: Any, path: str) -> dict[str, str]:
    result = {}
    for name, text in _mapping(value, path).items():
        if not name:
            _fail(path, "a variable name must not be empty")
        result[name] = _any_text(text, f"{path}.{name}")
    return result


def _options(value: Any, path: str) -> dict[str, Any]:
    """Options by backend name. Which keys a backend takes is the business of its capability table."""
    result = {}
    for backend, options in _mapping(value, path).items():
        if not backend:
            _fail(path, "a backend name must not be empty")
        result[backend] = copy.deepcopy(_json(_mapping(options, f"{path}.{backend}"), f"{path}.{backend}"))
    return result


# The fields of the text dataset, each with its check. Null is the default of every one of them.
_DATASET_FIELDS = {"uri": _nullable(_text), "sha256": _nullable(_sha256), "cache_dir": _nullable(_text)}
_DATASET_DEFAULT = dict.fromkeys(_DATASET_FIELDS)


def _dataset(value: Any, path: str) -> dict[str, Any]:
    """The text dataset: where it is, the digest its file must have, and the folder it is cached in.

    Null stands for the default in each of the three places, and null for the whole record in all of them.
    A digest is optional for a dataset other than the default one; a given one binds the file.
    """
    record = {} if value is None else _mapping(value, path)
    _keys(record, path, (), tuple(_DATASET_FIELDS))
    return {key: check(record.get(key), f"{path}.{key}") for key, check in _DATASET_FIELDS.items()}


def _leaf(check: Any, default: Any = _REQUIRED) -> tuple[Any, Any]:
    return (check, default)


# The closed part of the request: every key, its check and its default. A nested dict is a block; a tuple is
# a field. ``None`` as a default stands for null, which always means the engine's default.
_REQUEST_TREE: dict[str, Any] = {
    "schema": _leaf(_constant(REQUEST_SCHEMA)),
    "schema_version": _leaf(_constant(REQUEST_SCHEMA_VERSION)),
    "run": {
        "cell_id": _leaf(_text),
        "plan_sha256": _leaf(_sha256),
        "attempt_id": _leaf(_text),
        "output_path": _leaf(_output_path, DEFAULT_OUTPUT_PATH),
        "time_budget_seconds": _leaf(_at_least(1), DEFAULT_TIME_BUDGET_SECONDS),
        "stop_grace_seconds": _leaf(_at_least(0), DEFAULT_STOP_GRACE_SECONDS),
        "label": _leaf(_any_text, ""),
    },
    "target": {
        "backend": _leaf(_text),
        "backend_version": _leaf(_text),
        "model": {
            "path": _leaf(_text),
            "served_name": _leaf(_text),
            "revision": _leaf(_nullable(_text)),  # required like the path; null is the checkpoint as it is stored
            "has_expert_layers": _leaf(_bool),
        },
        "layout": {
            "tp": _leaf(_at_least(1)),
            "pp": _leaf(_at_least(1)),
            "dp": _leaf(_at_least(1)),
            "cp": _leaf(_at_least(1)),
            "moe_tp": _leaf(_at_least(1)),
            "moe_ep": _leaf(_at_least(1)),
            "nodes": _leaf(_at_least(1)),
        },
    },
    "engine": {
        "limits": {
            "max_num_batched_tokens": _leaf(_nullable(_at_least(1)), None),
            "max_num_seqs": _leaf(_nullable(_at_least(1)), None),
            "context_length": _leaf(_nullable(_at_least(1)), None),
        },
        "memory_fraction": _leaf(_nullable(_memory_fraction), None),
        "kv_cache_dtype": _leaf(_text),
        "environment": _leaf(_environment, {}),
        "prefix_cache": _leaf(_bool, True),
        "graphs": {
            "policy": _leaf(_one_of(GRAPH_POLICIES), GRAPHS_ENGINE),
            "decode_batch_sizes": _leaf(_nullable(_sizes), None),
            "prefill_token_sizes": _leaf(_nullable(_sizes), None),
        },
        "options": _leaf(_options, {}),
    },
    "workload": {
        "phases": _leaf(_phases),
        "points": {
            "source": _leaf(_one_of(POINTS_SOURCES), POINTS_GENERATED),
            "caps": {
                "prefill_new_token_samples": _leaf(_at_least(1), 64),
                "prefill_cached_token_samples": _leaf(_at_least(1), 16),
                "prefill_batch_size_samples": _leaf(_at_least(1), 3),
                "decode_context_token_samples": _leaf(_at_least(1), 128),
                "decode_batch_size_samples": _leaf(_at_least(1), 128),
                "decode_max_batch_size": _leaf(_nullable(_at_least(1)), None),
            },
            "manifest": _leaf(_nullable(_text), None),
            "sha256": _leaf(_nullable(_sha256), None),
        },
        "imbalanced": _leaf(_bool, False),
    },
    "content": {
        "source": _leaf(_one_of(CONTENT_SOURCES), AUTO),
        "seed": _leaf(_text, "0"),
        "dataset": _leaf(_dataset, _DATASET_DEFAULT),
    },
    "state": {
        "prefill_prefix": _leaf(_one_of(STATE_REQUESTS), AUTO),
        "decode_context": _leaf(_one_of(STATE_REQUESTS), AUTO),
    },
    "measurement": {
        "warmup_iterations": _leaf(_at_least(0), 5),
        "decode_repeats": _leaf(_nullable(_at_least(1)), None),
        "power_window_seconds": _leaf(_nullable(_positive_number), None),
        "gc_policy": _leaf(_one_of(GC_POLICIES), "default"),
        "clock": _leaf(_one_of(CLOCKS), CLOCK_HOST),
        "point_timeout_seconds": _leaf(_nullable(_positive_number), None),
        "on_point_failure": _leaf(_one_of(ON_POINT_FAILURE), "stop"),
        "agreement": {
            "tolerance": _leaf(_nullable(_positive_number), None),
            "max_repeats": _leaf(_at_least(0), 0),
        },
    },
}


def _field_paths(tree: dict[str, Any], prefix: str = "") -> list[str]:
    paths = []
    for key, node in tree.items():
        path = f"{prefix}{key}"
        paths.append(path)
        if isinstance(node, dict):
            paths.extend(_field_paths(node, f"{path}."))
        elif node[0] is _dataset:
            paths.extend(f"{path}.{name}" for name in _DATASET_DEFAULT)
    return paths


# Every block and field of a request that a capability rule can name, in the order of the document.
REQUEST_FIELDS = tuple(path for path in _field_paths(_REQUEST_TREE) if path not in ("schema", "schema_version"))


def _read_block(value: Any, tree: dict[str, Any], path: str) -> dict[str, Any]:
    block = {} if value is _ABSENT else _mapping(value, path)
    unknown = sorted(key for key in block if key not in tree)
    if unknown:
        _fail(path, f"unknown key {_listed(unknown)}")
    result: dict[str, Any] = {}
    for key, node in tree.items():
        child = f"{path}.{key}"
        if isinstance(node, dict):
            result[key] = _read_block(block.get(key, _ABSENT), node, child)
            continue
        check, default = node
        if key in block:
            result[key] = check(block[key], child)
        elif default is _REQUIRED:
            _fail(child, "is required")
        else:
            result[key] = copy.deepcopy(default)
    return result


def _check_points(points: dict[str, Any], path: str) -> None:
    """The two rules that join fields of the points block.

    A manifest and its digest belong to the source ``manifest`` and to no other. The digest is then the
    SHA-256 of the UTF-8 bytes of the manifest text (``sha256_hex``): the manifest of a request is the text
    the run plans its points from, so a digest of anything else names another set of points. The collector
    takes the digest of a points file in the same way, of the UTF-8 bytes of the text it freezes
    (collector/fpm_forward/config.py ``_freeze_benchmark_points``).
    """
    for key in ("manifest", "sha256"):
        given = points[key] is not None
        if given != (points["source"] == POINTS_MANIFEST):
            _fail(
                f"{path}.{key}", f"must be given for the points source {POINTS_MANIFEST!r} and must be null otherwise"
            )
    if points["source"] == POINTS_MANIFEST:
        digest = sha256_hex(points["manifest"].encode("utf-8"))
        if points["sha256"] != digest:
            _fail(
                f"{path}.sha256",
                f"is {points['sha256']}, the SHA-256 of the UTF-8 bytes of the manifest is {digest}",
            )


def read_request(document: Any) -> dict[str, Any]:
    """Check a request document and return it with every default filled in.

    ``document`` is the parsed JSON of a request file. The return value is a new dict that shares nothing with
    it and holds every key of the closed part. An absent block whose fields all have defaults is filled in
    whole. ``content.dataset`` always comes back with its three fields; null in one of them, or for the whole
    record, stands for the default dataset, its digest and the backend's cache folder.

    Raises ``ValueError`` that starts with the key path, such as ``request.run.cell_id: is required``, for an
    unknown key at any level of the closed part, a missing required field, a value of the wrong type or a
    word outside its vocabulary. Two rules join fields: a points manifest and its digest are given exactly
    when the points source is ``manifest``, and the digest is then the SHA-256 of the UTF-8 bytes of the
    manifest text; a digest of anything else is refused at ``request.workload.points.sha256`` with a text
    that gives both digests. A text that cannot be encoded as UTF-8 is refused wherever it stands, the open
    parts included, as a value or as a key.

    A document that is nested deeper than ``MAX_REQUEST_NESTING`` levels (``nesting`` says how they are
    counted) is refused first, with ``request: is nested deeper than 64 levels``. Every check that follows
    the nesting of the document comes after that count, so a document above the number is answered with this
    ``ValueError`` however deep it is, from every caller that has left the reader the few frames of the
    interpreter's stack the refusal takes. A document within the number is followed with function calls, up
    to about two frames of the stack for each of its levels, and a caller that has left the reader less gets
    the interpreter's ``RecursionError``.

    What a backend refuses is not checked here; that is ``request_refusals``.
    """
    _check_nesting(document, "request", MAX_REQUEST_NESTING)
    _utf8_data(document, "request")
    request = _read_block(_mapping(document, "request"), _REQUEST_TREE, "request")
    _check_points(request["workload"]["points"], "request.workload.points")
    return request


def _request_form(field: str, value: Any) -> Any:
    """``value`` as a request holds it in ``field``, a name of ``REQUEST_FIELDS``.

    The value goes through the reader's own check of that field or block. A block comes back with its
    defaults filled in, and a value the reader refuses raises the reader's ``ValueError``, which starts with
    ``request.`` and the path of the field. A value that would nest a request deeper than
    ``MAX_REQUEST_NESTING`` levels raises the reader's text for such a request, which names the request and
    no field.
    """
    path = f"request.{field}"
    keys = field.split(".")
    # A field lies as many levels inside a request as its name has parts.
    _check_nesting(value, "request", MAX_REQUEST_NESTING, inside=len(keys))
    _utf8_data(value, path)
    node: Any = _REQUEST_TREE
    for key in keys:
        if not isinstance(node, dict):
            # The only names below a field are the three fields of the dataset record.
            return _DATASET_FIELDS[key](value, path)
        node = node[key]
    if not isinstance(node, dict):
        return node[0](value, path)
    block = _read_block(value, node, path)
    if field == "workload":
        _check_points(block["points"], f"{path}.points")
    elif field == "workload.points":
        _check_points(block, path)
    return block


def request_text(document: Any) -> str:
    """The text form of a request document: the bytes a request file holds.

    The document is checked first and is written as it is, without the defaults: keys in sorted order, two
    spaces of indentation, ASCII only, one line feed at the end. Two documents that are equal as JSON data,
    where 1 and 1.0 are different numbers, give the same text, so a cell that is rendered twice is staged
    with the same bytes and the same digest.
    """
    read_request(document)
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def request_sha256(data: Any) -> str:
    """The digest of a request file, from its bytes or its text: ``run.request_sha256`` of a result."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError(f"a request digest is taken of bytes or text, got {type(data).__name__}")
    return sha256_hex(bytes(data))


def parse_request(data: Any) -> dict[str, Any]:
    """Read a request from the bytes or the text of its file.

    Returns ``{"document": the parsed JSON as it was read, "request": the document with its defaults,
    "sha256": the digest of the bytes}``. A result echoes ``document`` and records ``sha256``. Bytes that are
    not UTF-8, text that is not JSON and a document that ``read_request`` refuses raise ``ValueError``. Text
    that is nested more deeply than the parser follows is not a JSON document here (``load_json``), and a
    document the parser read is held to ``MAX_REQUEST_NESTING`` by ``read_request``, so text that is nested
    deeper than that number is refused with a ``ValueError`` however deep it is, from every caller that has
    left a few frames of the interpreter's stack. Text within the number is read with function calls per
    level, as ``read_request`` says.
    """
    digest = request_sha256(data)
    try:
        text = data if isinstance(data, str) else bytes(data).decode("utf-8")
        document = load_json(text)
    except ValueError as error:
        raise ValueError(f"request: is not a JSON document: {error}") from error
    return {"document": document, "request": read_request(document), "sha256": digest}


def load_request(path: Any) -> dict[str, Any]:
    """``parse_request`` of the bytes of the file at ``path``. A file that cannot be read raises ``OSError``."""
    return parse_request(pathlib.Path(path).read_bytes())


def _field_value(request: dict[str, Any], field: str) -> Any:
    value: Any = request
    for key in field.split("."):
        value = value[key]
    return value


# ---------------------------------------------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------------------------------------------

# The keys a rule may hold.
#   "values"          the accepted values; null in the list accepts null, [null] alone is "null only"
#   "refused_values"  values that are refused, for a refusal with a text of its own
#   "minimum"         the smallest accepted number; null is not compared
#   "maximum"         the largest accepted number; null is not compared
#   "keys"            for a mapping: the accepted keys, each with the rule of its value; {} is "empty only"
#   "required_keys"   for a mapping: keys that must be there with a value that is not null, so that the rule
#                     gives one answer for a block as it is written and as the reader fills its defaults in
#   "excludes"        for text: pieces of text that must not occur in it
#   "when"            facts of the cell that must hold for the rule to apply: each name with true or false
#   "message"         the exact text of the refusal; "{field}", "{value}", "{key}" and "{reason}" are filled
#                     in. "{value}" and "{key}" are for what a caller typed, the value and the key as ``_plain``
#                     shows them, cut after 200 characters; a text value of an engine option is shown as JSON
#                     text (``_refusal``). "{reason}" is for a value that is a sentence the rules wrote, which
#                     its writer bounds: the value again, and a text of any length whole
RULE_KEYS = (
    "values",
    "refused_values",
    "minimum",
    "maximum",
    "keys",
    "required_keys",
    "excludes",
    "when",
    "message",
)

# The facts of a cell that a rule can ask for in "when". ``capability_facts`` builds them.
CAPABILITY_FACTS = ("multiple_ranks", "multiple_nodes", "has_expert_layers", "power_window")


def capability_facts(
    ranks: int = 1, nodes: int = 1, has_expert_layers: bool = False, power_window: bool = False
) -> dict[str, Any]:
    """The facts of a cell that a capability rule can depend on, from plan values.

    ``ranks`` is the number of data-parallel ranks of the cell (``target.layout.dp``), ``nodes`` its number of
    nodes, ``has_expert_layers`` the classification of its model, and ``power_window`` whether its request asks
    for a power window (``measurement.power_window_seconds`` is not null). With the last one a backend can say
    in its table which cells it measures power for: a rule of another field that holds only for a request
    with a window, or only for one without.
    """
    _int(ranks, "ranks", minimum=1)
    _int(nodes, "nodes", minimum=1)
    _bool(has_expert_layers, "has_expert_layers")
    _bool(power_window, "power_window")
    return {
        "multiple_ranks": ranks > 1,
        "multiple_nodes": nodes > 1,
        "has_expert_layers": has_expert_layers,
        "power_window": power_window,
    }


def request_facts(request: Any) -> dict[str, Any]:
    """``capability_facts`` of a request document."""
    read = read_request(request)
    target = read["target"]
    return capability_facts(
        ranks=target["layout"]["dp"],
        nodes=target["layout"]["nodes"],
        has_expert_layers=target["model"]["has_expert_layers"],
        power_window=read["measurement"]["power_window_seconds"] is not None,
    )


def _check_rule(rule: Any, path: str) -> None:
    alternatives = rule if isinstance(rule, (list, tuple)) else [rule]
    if not alternatives:
        _fail(path, "must hold at least one rule")
    for index, alternative in enumerate(alternatives):
        place = f"{path}[{index}]" if isinstance(rule, (list, tuple)) else path
        _keys(_mapping(alternative, place), place, (), RULE_KEYS)
        for name in ("values", "refused_values"):
            if name in alternative and not isinstance(alternative[name], (list, tuple)):
                _fail(f"{place}.{name}", "must be a list")
        for bound in ("minimum", "maximum"):
            if bound in alternative:
                _number(alternative[bound], f"{place}.{bound}")
        for key, nested in _mapping(alternative.get("keys", {}), f"{place}.keys").items():
            _check_rule(nested, f"{place}.keys.{key}")
        for name in ("required_keys", "excludes"):
            items = alternative.get(name, [])
            if not isinstance(items, (list, tuple)) or any(not isinstance(item, str) or not item for item in items):
                _fail(f"{place}.{name}", "must be a list of text")
        for fact, wanted in _mapping(alternative.get("when", {}), f"{place}.when").items():
            if fact not in CAPABILITY_FACTS:
                _fail(f"{place}.when", f"unknown fact {_shown(fact)}; the facts are {_listed(CAPABILITY_FACTS)}")
            # A fact is true or false. A rule that waits for another value would never apply.
            _bool(wanted, f"{place}.when.{fact}")
        if "message" in alternative:
            _text(alternative["message"], f"{place}.message")


def check_capabilities(capabilities: Any) -> None:
    """Raise ``ValueError`` unless ``capabilities`` is a capability table.

    A table is plain data::

        {
            "backend": "<name>",
            "fields": {"<request field>": <rule>, ...},
            "features": {"<name>": <rule>, ...},
        }

    ``fields`` holds a rule for each request field of which the backend refuses some value; its keys are
    names of ``REQUEST_FIELDS``. A field without a rule is accepted with every value the request reader
    allows. ``features`` is optional and holds rules for what a plan can ask of a backend outside the request
    (a kind of model, a kind of run). Its names are free, but none of them is a name of ``REQUEST_FIELDS``:
    the rule of a request field belongs to ``fields``, where ``request_refusals`` applies it too.

    A rule is a mapping with keys of ``RULE_KEYS``, or a list of such mappings. A rule accepts a value when
    every test it holds accepts it. Of a list, every rule whose ``when`` holds for the cell is applied, in
    the order of the list, and the first one that refuses gives the text; so each reason for a refusal can
    be a rule with a message of its own. A value that no rule refuses is accepted.
    """
    table = _mapping(capabilities, "capabilities")
    _keys(table, "capabilities", ("backend", "fields"), ("features",))
    _text(table["backend"], "capabilities.backend")
    for field, rule in _mapping(table["fields"], "capabilities.fields").items():
        if field not in REQUEST_FIELDS:
            _fail("capabilities.fields", f"{_shown(field)} is not a field of the request")
        _check_rule(rule, f"capabilities.fields.{field}")
    for name, rule in _mapping(table.get("features", {}), "capabilities.features").items():
        if name in REQUEST_FIELDS:
            _fail("capabilities.features", f'{_shown(name)} is a field of the request; its rule belongs to "fields"')
        _check_rule(rule, f"capabilities.features.{name}")


def _plain(value: Any) -> str:
    """A value or a key as a rule's own message shows it under ``{value}`` and ``{key}``.

    A text stands as it is, without quotes, up to 200 characters; a longer one is cut as ``_shown`` cuts what
    it shows, to its first 200 characters and then its length. Anything that is not a text is shown by
    ``_shown``: a key of a mapping outside the request need not be text. The one text that ``{value}`` does
    not show this way is the value of an engine option (``_refusal``).
    """
    return _cut(value) if isinstance(value, str) else _shown(value)


# The names a rule's message can ask for.
_MESSAGE_NAMES = re.compile(r"\{(field|value|key|reason)\}")


def _refusal(rule: dict[str, Any], default: str, field: str, value: Any, key: Any = "") -> str:
    """The text of a refusal: the rule's own message when it has one, else ``default``.

    The four names are filled in one pass over the message, so that what is filled in is not read again: a
    value that itself holds ``{key}`` stays as it is. ``{value}`` and ``{key}`` are for what a caller typed and
    are filled in as ``_plain`` shows the value and the key, a long text cut. ``{reason}`` is the value too,
    for a rule whose value is a sentence the rules wrote, which its writer bounds: a text is filled in as it
    stands, whole and without quotes, and a value that is not a text as ``_plain`` shows it.

    One text is not filled in under ``{value}`` as it stands: the value of an engine option, which is a
    value of a field under ``engine.options``. A caller types such a value as JSON, where the text false and
    the boolean are two values, so the text is filled in as ``_shown`` shows it: as JSON text in double
    quotes, the empty text as ``""``, a control character by its escape, so that the message stays one line,
    and a long text cut. ``{reason}`` and ``{key}`` are filled in for such a field as for every other.
    """
    template = rule.get("message")
    if template is None:
        return default
    shown = _plain(value)
    of_an_engine_option = isinstance(value, str) and (field + ".").startswith("engine.options.")
    filled = {
        "field": field,
        "value": _shown(value) if of_an_engine_option else shown,
        "key": _plain(key),
        "reason": value if isinstance(value, str) else shown,
    }
    return _MESSAGE_NAMES.sub(lambda found: filled[found.group(1)], template)


def _applies(rule: dict[str, Any], facts: dict[str, Any], field: str) -> bool:
    """Whether the facts a rule asks for in ``when`` hold for the cell."""
    for fact, wanted in rule.get("when", {}).items():
        if fact not in facts:
            raise ValueError(f"the rule of {field} depends on the fact {fact!r}, which was not given")
        if not _same(facts[fact], wanted):
            return False
    return True


def _rule_refusal(rule: Any, value: Any, backend: str, field: str, facts: dict[str, Any]) -> tuple[str, bool] | None:
    """The refusal of ``value`` by a rule or a list of rules: its text, and whether the text is a rule's own."""
    for one in rule if isinstance(rule, (list, tuple)) else [rule]:
        if not _applies(one, facts, field):
            continue
        found = _one_rule_refusal(one, value, backend, field, facts)
        if found is not None:
            return found
    return None


def _one_rule_refusal(
    rule: dict[str, Any], value: Any, backend: str, field: str, facts: dict[str, Any]
) -> tuple[str, bool] | None:
    def refused(reason: str, item: Any = value, key: Any = "") -> tuple[str, bool]:
        return _refusal(rule, reason, field, item, key), "message" in rule

    stated = f"{backend} does not accept {field} = {_shown(value)}"
    if "values" in rule and not any(_same(value, accepted) for accepted in rule["values"]):
        return refused(f"{stated}: the accepted values are {_listed(rule['values'])}")
    if any(_same(value, unwanted) for unwanted in rule.get("refused_values", ())):
        return refused(stated)
    if value is not None and type(value) in (int, float):
        if "minimum" in rule and value < rule["minimum"]:
            return refused(f"{stated}: the smallest accepted value is {rule['minimum']}")
        if "maximum" in rule and value > rule["maximum"]:
            return refused(f"{stated}: the largest accepted value is {rule['maximum']}")
    if isinstance(value, str):
        for piece in rule.get("excludes", ()):
            if piece in value:
                return refused(f"{stated}: it contains {_shown(piece)}")
    if "keys" in rule or "required_keys" in rule:
        if not isinstance(value, dict):
            return refused(f"{stated}: it must be a mapping")
        accepted = rule.get("keys")
        for key, item in value.items():
            if accepted is None:
                continue
            if key not in accepted:
                known = f"the accepted keys are {_listed(accepted)}" if accepted else "no key is accepted"
                return refused(f"{backend} does not accept the key {_shown(key)} in {field}: {known}", item, key)
            nested = _rule_refusal(accepted[key], item, backend, f"{field}.{key}", facts)
            if nested is not None:
                # The text of the entry's own rule is the more exact one. The text of this rule stands for
                # a refused entry whose rule has none.
                return nested if nested[1] else refused(nested[0], item, key)
        for key in rule.get("required_keys", ()):
            # A key with null counts as missing: the request reader fills an absent key of a block with null.
            if value.get(key) is None:
                return refused(f"{backend} requires the key {_shown(key)} in {field}", key=key)
    return None


def capability_refusal(capabilities: Any, field: str, value: Any, facts: Any = None) -> str | None:
    """Decide one field: the text of the refusal, or None when the backend accepts ``value``.

    capabilities
        The table of the backend (``check_capabilities``).
    field
        A name of ``REQUEST_FIELDS`` or of the table's ``features``. A request field without a rule is
        accepted. A name that is neither raises ``ValueError``: the caller asked about something the table
        was never written for.
    value
        The value as the request would hold it, as JSON data. For a block, the mapping. The value of a
        request field is first passed through the request reader's own check of that field or block, and
        the rule decides on what the reader returns: a block with its defaults filled in. A value the
        request cannot hold raises ``ValueError`` that starts with ``request.`` and the path of the field,
        as ``read_request`` raises it for a request with that value; it is not a refusal of the backend.
        That holds for nesting too: a value that would nest a request deeper than ``MAX_REQUEST_NESTING``
        levels raises ``request: is nested deeper than 64 levels`` before anything else reads it. The
        value of a rule of ``features`` is no part of a request and is held to no such number: a rule
        follows it only as far as the rule itself is nested, and a text shows a value that is nested too
        deeply to be written by the name of its type.
    facts
        The facts of the cell that a rule's ``when`` can ask for (``capability_facts``). A rule that asks for
        a fact that was not given raises ``ValueError`` and is never passed over in silence.

    The text is the rule's own ``message`` when it has one. A planner that calls this with the values of a
    plan and a pod that calls ``request_refusals`` therefore decide on the same value and refuse with one
    text.
    """
    _text(field, "field")
    table = _mapping(capabilities, "capabilities")
    backend = _text(table.get("backend"), "capabilities.backend")
    if field in REQUEST_FIELDS:
        value = _request_form(field, value)
    rule = _mapping(table.get("fields"), "capabilities.fields").get(field)
    if rule is None:
        rule = table.get("features", {}).get(field)
        where = f"capabilities.features.{field}"
    else:
        where = f"capabilities.fields.{field}"
    if rule is None:
        if field in REQUEST_FIELDS:
            return None
        raise ValueError(f"the capabilities of {backend} hold no rule named {field!r}")
    _check_rule(rule, where)
    found = _rule_refusal(rule, value, backend, field, dict(facts or {}))
    return None if found is None else found[0]


def request_refusals(capabilities: Any, request: Any) -> list[dict[str, str]]:
    """Run every field of a request through ``capability_refusal``.

    Returns the refusals in the order of ``REQUEST_FIELDS``, each ``{"field": name, "message": text}``; an
    empty list means the backend accepts the request. A request for another backend than the table's is
    refused first. ``request`` may be the document as it was read or the form with defaults; a document that
    the request reader refuses raises ``ValueError``.
    """
    check_capabilities(capabilities)
    document = read_request(request)
    backend = capabilities["backend"]
    if document["target"]["backend"] != backend:
        message = f"the request is for the backend {document['target']['backend']!r}, not for {backend!r}"
        return [{"field": "target.backend", "message": message}]
    facts = request_facts(document)
    refusals = []
    for field in REQUEST_FIELDS:
        if field not in capabilities["fields"]:
            continue
        message = capability_refusal(capabilities, field, _field_value(document, field), facts)
        if message is not None:
            refusals.append({"field": field, "message": message})
    return refusals


# ---------------------------------------------------------------------------------------------------------------
# What an engine's rules module provides
# ---------------------------------------------------------------------------------------------------------------


class BackendRules:
    """The base of the rules of one engine: what the shared code asks of an engine's rules module.

    A rules module is standard library only and is staged into the pod with this module, so the pod and the
    host run the same rules. Every method takes and returns JSON data. The shared code uses a rules object by
    the names below and never tests its class, because this module can be loaded under two names.

    Attributes
        backend              The backend's name: ``target.backend`` of a request it serves, the name of the
                             engine in a result, and the prefix of the backend's own reasons.
        name, version        The name and the version of the rule set. A result records them as
                             ``grid.rules``; a change of a rule that moves a grid or the verdict of a row of
                             checks is a new version.
        environment_prefixes The prefixes of the engine's own variables, such as ``("ENGINE_",)``. Every
                             inherited variable under one of them is recorded in ``environment.engine``.
        measurement_env      The names of the engine variables that can change a run. Their values are
                             recorded as they are, and ``engine_variable_refusal`` decides each of them.
    """

    backend = ""
    name = ""
    version = 0
    environment_prefixes: tuple[str, ...] = ()
    measurement_env: tuple[str, ...] = ()

    def capabilities(self, backend_version: str | None = None) -> dict[str, Any]:
        """The capability table of the backend, for one release where the releases differ.

        The shared code asks with the release that a request names before the request is held against the
        table (``request_refusals``), so the request may still be for another backend. The method therefore
        returns a table for every value, ``None`` and a release the backend does not know included, and
        raises for none. A backend that does not serve a release refuses it by a rule of the table for
        ``target.backend_version``.
        """
        raise NotImplementedError

    def fact_checks(self, request: dict[str, Any], engine: dict[str, Any]) -> list[dict[str, Any]]:
        """Hold what the engine resolved against what the request asks for.

        ``request`` is a request with its defaults and ``engine`` the ``engine`` block of a result, as far as
        it is known. The shared driver of a pod calls this once, when the session has read what the engine
        resolved; a backend's own pod code may call it before the engine is built, with the part it has
        resolved by then; a host calls it with the block of a finished result. A rule whose resolved value
        is not in the block yet gives no row.

        Returns the rows of ``checks[]``, each ``{"rule": name, "verdict": one of CHECK_VERDICTS,
        "requested": value, "resolved": value}`` and optionally ``"detail": text``. A row with the verdict
        ``fail`` ends the run with ``resolved_facts_mismatch`` before its first point.
        """
        raise NotImplementedError

    def grid(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """The points of a run, as a pure function of ``inputs``.

        ``inputs`` holds the workload of the request and the limits and facts the engine reported, in the
        rule set's own terms; a result records it as ``grid.inputs``, so that the function can be run again.
        Returns at least ``points`` (the ordered point dicts) and the keys of the ``grid`` block: ``digest``,
        ``source``, ``rules``, ``inputs``, ``expected_points``, ``missing_phases`` and ``excluded``.
        """
        raise NotImplementedError

    def engine_variable_refusal(self, name: str, value: str, facts: dict[str, Any]) -> str | None:
        """Why the value of an engine variable of ``measurement_env`` would change a run, or None.

        ``facts`` are the facts of the cell (``capability_facts``). A value that is refused ends the run with
        ``undeclared_engine_environment`` before the engine is built.
        """
        raise NotImplementedError

    def step_numbers(self, phase: str, request: dict[str, Any]) -> dict[str, Any] | None:
        """The numbers of one measured point of ``phase``.

        Returns ``{"raw_samples": how many samples a point records, "kept_indices": which of them the
        estimate keeps, "method": the estimate's method}``, or None when the numbers differ from point to
        point; a step record is then held to its own estimate and samples alone.
        """
        raise NotImplementedError

    def point_types(self, request: dict[str, Any]) -> list[str]:
        """The point types a result of this request may hold. By default the phases the request asks for.

        The validator asks this. The shared builder of a pod writes points of the two phases only
        (selfbench_artifact.py ``validate_point``), so a type beyond them is one the validator accepts and a
        pod cannot write.
        """
        return list(request["workload"]["phases"])

    def validate_native(self, native: dict[str, Any]) -> None:
        """Raise ``ValueError`` unless ``native`` is the ``engine.native`` block this backend writes."""
        raise NotImplementedError

    def protocol_refusal(self, request: dict[str, Any], engine: dict[str, Any], protocol: dict[str, Any]) -> str | None:
        """Why the protocol block of a result contradicts its request and its engine block, or None.

        ``request`` is a request with its defaults; ``engine`` and ``protocol`` are the two blocks of one
        result. A backend states here what its runs must record for what the engine resolved, such as the
        content that a kind of model is measured with. ``validate_result`` asks it about a result that is not
        failed. By default nothing is refused.
        """
        return None


# ---------------------------------------------------------------------------------------------------------------
# Samples and estimates
# ---------------------------------------------------------------------------------------------------------------


def estimate_value(method: str, kept: Any) -> float:
    """The one value of a point from its kept samples, by one of ``ESTIMATE_METHODS``.

    The value is one of the samples, unchanged; no arithmetic is done on it.
    """
    values = list(kept)
    if method == ESTIMATE_SINGLE_SAMPLE:
        if len(values) != 1:
            raise ValueError(f"the method {method!r} keeps exactly one sample, got {len(values)}")
        return values[0]
    if method == ESTIMATE_UPPER_MEDIAN:
        if not values:
            raise ValueError(f"the method {method!r} needs at least one kept sample")
        return sorted(values)[len(values) // 2]
    raise ValueError(f"unknown estimate method {method!r}")


def estimate_spread(kept: Any, estimate: float) -> float | None:
    """How far the kept samples of a point lie apart: (largest less smallest) divided by the estimate.

    None when one sample is kept: a single sample has no spread.
    """
    values = list(kept)
    if len(values) < 2:
        return None
    return (max(values) - min(values)) / estimate


def stamped_state(point: Any) -> str | None:
    """The state that the stamps in a point's ``sample_reasons`` stand for.

    ``real`` or ``synthetic`` for a point that carries the stamp of its point type, None for a point without
    a stamp. A point with both stamps, or with the stamp of another point type, raises ``ValueError``.
    """
    point_type = point["point_type"]
    found = sorted(set(point["sample_reasons"]) & set(STATE_STAMPS))
    real = REAL_STATE_STAMPS.get(point_type)
    synthetic = SYNTHETIC_STATE_STAMPS.get(point_type)
    if not found:
        return None
    if found == [real]:
        return STATE_REAL
    if found == [synthetic]:
        return STATE_SYNTHETIC
    raise ValueError(f"the stamps {_listed(found)} do not name one state of a {point_type} point")


# ---------------------------------------------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------------------------------------------

_RESULT_REQUIRED = (
    "schema",
    "schema_version",
    "artifact_type",
    "status",
    "valid",
    "stop_reason",
    "error",
    "errors",
    "run",
    "producer",
    "request",
    "environment",
    "checks",
    "coverage",
    "results",
    "skipped_points",
    "diagnostics",
)
# "files" belongs to a merged file. "engine", "protocol" and "grid" may be missing from a result that failed
# before they existed. The last two are not written by every backend.
_RESULT_OPTIONAL = ("files", "engine", "protocol", "grid", "iteration_groups", "warmup_evidence")

_RUN_KEYS = (
    "run_id",
    "cell_id",
    "plan_sha256",
    "attempt_id",
    "request_sha256",
    "started_at",
    "completed_at",
    "elapsed_seconds",
    "measured_seconds",
)
_ENGINE_KEYS = (
    "name",
    "version",
    "build",
    "argv",
    "layout",
    "limits",
    "graphs",
    "kv_cache",
    "model",
    "host",
    "native",
)
_LAYOUT_SIZES = ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep")
_LIMIT_KEYS = ("max_num_batched_tokens", "max_num_seqs", "context_length", "max_kv_tokens", "kv_block_tokens")
_POINT_INT_KEYS = ("benchmark_id", "batch_size", "total_prefill_tokens", "total_kv_read_tokens")
_POINT_KEYS = ("point_type", *_POINT_INT_KEYS, "sample_reasons")
# The two keys of a point whose requests differ from each other. They are carried, not interpreted here.
_POINT_SPLIT_KEYS = ("partition", "rows")
_SAMPLE_KEYS = ("index", "wall_time", "basis", "start", "end", "graph")


def _is_backend_word(value: str, backend: str) -> bool:
    """Whether ``value`` is a word of the backend's own: its name, the separator, and a word without white space."""
    prefix, separator, word = value.partition(BACKEND_REASON_SEPARATOR)
    return bool(separator and word) and prefix == backend and not any(character.isspace() for character in word)


def _check_reason(value: Any, path: str, backend: str, shared: Any) -> str:
    """A failure reason: a word of the shared lists, or the backend's own word with its name in front."""
    reason = _text(value, path)
    if reason in shared or _is_backend_word(reason, backend):
        return reason
    _fail(
        path,
        f"must be a shared reason ({_listed(shared)}) or a reason of the backend written as "
        f"{backend}{BACKEND_REASON_SEPARATOR}<word>, got {_shown(value)}",
    )
    return reason


def _check_status(result: dict[str, Any]) -> str:
    status = _word(result["status"], "result.status", STATUSES)
    if result["valid"] is not (status == STATUS_COMPLETE):
        _fail("result.valid", f"must be {_shown(status == STATUS_COMPLETE)} for the status {status!r}")
    stop_reason = result["stop_reason"]
    if stop_reason is not None:
        _word(stop_reason, "result.stop_reason", STOP_REASONS)
    errors = _list(result["errors"], "result.errors")
    for index, message in enumerate(errors):
        _text(message, f"result.errors[{index}]")
    error = result["error"]
    if status == STATUS_FAILED:
        _keys(_mapping(error, "result.error"), "result.error", ("reason", "detail", "engine_message"))
        _text(error["reason"], "result.error.reason")
        for key in ("detail", "engine_message"):
            if error[key] is not None:
                _text(error[key], f"result.error.{key}")
        # A run that was told to stop, or whose time budget passed, failed for that and for nothing else.
        if (error["reason"] == REASON_STOPPED) != (stop_reason is not None):
            _fail(
                "result.stop_reason",
                f"the reason {REASON_STOPPED!r} and a stop reason go together in a failed result, got the reason "
                f"{error['reason']!r} with the stop reason {_shown(stop_reason)}",
            )
        if error["reason"] == REASON_ENGINE_REFUSED and error["engine_message"] is None:
            _fail(
                "result.error.engine_message", f"must hold the engine's text for the reason {REASON_ENGINE_REFUSED!r}"
            )
    else:
        if error is not None:
            _fail("result.error", f"must be null for the status {status!r}")
        wanted = None if status == STATUS_COMPLETE else STOP_REASON_TIMEOUT
        if stop_reason != wanted:
            _fail(
                "result.stop_reason", f"must be {_shown(wanted)} for the status {status!r}, got {_shown(stop_reason)}"
            )
    if (status == STATUS_COMPLETE) != (not errors):
        _fail(
            "result.errors",
            f"must be empty for a complete result and must say why any other one is not, got {_shown(errors)}",
        )
    return status


def _instant(text: str) -> datetime.datetime | None:
    """The time that ``text`` names in ISO 8601, or None for a text that names none."""
    try:
        return datetime.datetime.fromisoformat(text)
    except ValueError:
        return None


def _check_run(run: Any, request: dict[str, Any]) -> None:
    _keys(_mapping(run, "result.run"), "result.run", _RUN_KEYS)
    _text(run["run_id"], "result.run.run_id")
    for key in ("cell_id", "plan_sha256", "attempt_id"):
        if run[key] != request["run"][key]:
            _fail(f"result.run.{key}", f"is {_shown(run[key])}, the request says {_shown(request['run'][key])}")
    _sha256(run["request_sha256"], "result.run.request_sha256")
    for key in ("started_at", "completed_at"):
        _text(run[key], f"result.run.{key}")
    started, completed = _instant(run["started_at"]), _instant(run["completed_at"])
    # Two instants are compared where both or neither name an offset.
    comparable = (
        started is not None and completed is not None and (started.tzinfo is None) == (completed.tzinfo is None)
    )
    if comparable and completed < started:
        _fail(
            "result.run.completed_at",
            f"is {_shown(run['completed_at'])}, before the start of the run, {_shown(run['started_at'])}",
        )
    elapsed = _number(run["elapsed_seconds"], "result.run.elapsed_seconds", minimum=0)
    measured = _number(run["measured_seconds"], "result.run.measured_seconds", minimum=0)
    if measured > elapsed:
        _fail("result.run.measured_seconds", f"is {measured!r}, more than the {elapsed!r} s the run took")


def _check_producer(producer: Any, request: dict[str, Any]) -> str:
    _keys(_mapping(producer, "result.producer"), "result.producer", ("name", "version", "backend", "variant"))
    _text(producer["name"], "result.producer.name")
    if type(producer["version"]) is not int:
        _text(producer["version"], "result.producer.version")
    if producer["backend"] != request["target"]["backend"]:
        _fail(
            "result.producer.backend",
            f"is {_shown(producer['backend'])}, the request is for {_shown(request['target']['backend'])}",
        )
    if producer["variant"] is not None:
        _text(producer["variant"], "result.producer.variant")
    return producer["backend"]


def _check_environment(environment: Any, request: dict[str, Any], rules: Any) -> list[str]:
    path = "result.environment"
    _keys(_mapping(environment, path), path, ("retired_set", "engine", "declared"))
    retired = _list(environment["retired_set"], f"{path}.retired_set")
    for index, name in enumerate(retired):
        # Names only: an entry that is not a retired name could be a value.
        if name not in RETIRED_ENV_NAMES:
            _fail(f"{path}.retired_set[{index}]", f"must be a retired name, got {_shown(name)}")
    if retired != sorted(set(retired)):
        _fail(f"{path}.retired_set", "must hold each name once, in sorted order")
    declared = environment["declared"]
    if not _same(declared, request["engine"]["environment"]):
        _fail(f"{path}.declared", "must equal engine.environment of the request")
    clear = set(declared) | set(rules.measurement_env if rules is not None else ())
    for name, entry in _mapping(environment["engine"], f"{path}.engine").items():
        place = f"{path}.engine.{name}"
        record = _mapping(entry, place)
        if set(record) == {"value"}:
            _any_text(record["value"], f"{place}.value")
        elif set(record) == {"sha256"}:
            _sha256(record["sha256"], f"{place}.sha256")
        else:
            _fail(place, f"must hold either the value or its SHA-256, got the keys {_listed(sorted(record))}")
        if rules is None:
            continue
        if name not in declared and not name.startswith(tuple(rules.environment_prefixes)):
            _fail(
                place,
                f"is neither declared by the request nor a variable of the engine "
                f"(prefixes {_listed(rules.environment_prefixes)})",
            )
        if ("value" in record) != (name in clear):
            _fail(
                place,
                "the value is recorded as it is for a variable the rules or the request name, and as its "
                "SHA-256 for every other one",
            )
    return retired


def _check_checks(checks: Any) -> bool:
    """The rows of the facts check. Returns whether one of them failed."""
    failed = False
    for index, row in enumerate(_list(checks, "result.checks")):
        path = f"result.checks[{index}]"
        _keys(_mapping(row, path), path, ("rule", "verdict", "requested", "resolved"), ("detail",))
        _text(row["rule"], f"{path}.rule")
        failed = _word(row["verdict"], f"{path}.verdict", CHECK_VERDICTS) == VERDICT_FAIL or failed
        _json(row["requested"], f"{path}.requested")
        _json(row["resolved"], f"{path}.resolved")
        if "detail" in row:
            _text(row["detail"], f"{path}.detail")
    return failed


def _optional(check: Any, value: Any, path: str) -> Any:
    return None if value is None else check(value, path)


def _check_engine(engine: Any, request: dict[str, Any], rules: Any, failed: bool) -> dict[str, Any]:
    """The engine block. ``failed`` says whether the result has the status ``failed``. Returns the layout."""
    path = "result.engine"
    _keys(_mapping(engine, path), path, _ENGINE_KEYS)
    if engine["name"] != request["target"]["backend"]:
        _fail(f"{path}.name", f"is {_shown(engine['name'])}, the request is for {_shown(request['target']['backend'])}")
    _text(engine["version"], f"{path}.version")
    _json(engine["build"], f"{path}.build")
    for index, argument in enumerate(_list(engine["argv"], f"{path}.argv")):
        _any_text(argument, f"{path}.argv[{index}]")

    layout = _mapping(engine["layout"], f"{path}.layout")
    for key in (*_LAYOUT_SIZES, "dp_rank", "dp_size"):
        if key not in layout:
            _fail(f"{path}.layout.{key}", "is required")
    for key, value in layout.items():
        # Other keys than the eight are those of a cell on more than one node; they are whole numbers too.
        _int(value, f"{path}.layout.{key}", minimum=1 if key in (*_LAYOUT_SIZES, "dp_size") else 0)
    if layout["dp_rank"] >= layout["dp_size"]:
        _fail(f"{path}.layout.dp_rank", f"is {layout['dp_rank']}, outside the {layout['dp_size']} ranks of the run")
    if not failed:
        # The rows of a run are published under the layout of its cell, so a run that measured resolved that
        # layout, on every backend. A failed result may show another one: a facts check that fails on the
        # layout ends the run, and the block then holds what the engine resolved. The host check of a
        # collection holds the number of ranks to the cell in the same way (``selfbench_host.py``,
        # ``validate_collection``: a rank file for each rank of the cell and none beyond them).
        cell = request["target"]["layout"]
        for key in _LAYOUT_SIZES:
            if layout[key] != cell[key]:
                _fail(f"{path}.layout.{key}", f"is {layout[key]}, the request says {cell[key]}")
        if layout["dp_size"] != cell["dp"]:
            _fail(
                f"{path}.layout.dp_size", f"is {layout['dp_size']}, the number of ranks of the request is {cell['dp']}"
            )

    limits = _mapping(engine["limits"], f"{path}.limits")
    _keys(limits, f"{path}.limits", (*_LIMIT_KEYS, "scope"))
    for key in _LIMIT_KEYS:
        _optional(_at_least(1), limits[key], f"{path}.limits.{key}")
    _word(limits["scope"], f"{path}.limits.scope", LIMIT_SCOPES)

    graphs = _mapping(engine["graphs"], f"{path}.graphs")
    _keys(graphs, f"{path}.graphs", ("decode_batch_sizes", "prefill_token_sizes", "resolution"))
    for key in ("decode_batch_sizes", "prefill_token_sizes"):
        _optional(_sizes, graphs[key], f"{path}.graphs.{key}")
    _word(graphs["resolution"], f"{path}.graphs.resolution", GRAPH_RESOLUTIONS)

    kv_cache = _mapping(engine["kv_cache"], f"{path}.kv_cache")
    _keys(kv_cache, f"{path}.kv_cache", ("dtype", "stored_dtype", "argument", "prefix_cache"))
    # "dtype" is the label the rows are published under, which is the request's; what the engine was given
    # and what it stores are the two keys beside it.
    if kv_cache["dtype"] != request["engine"]["kv_cache_dtype"]:
        _fail(
            f"{path}.kv_cache.dtype",
            f"is {_shown(kv_cache['dtype'])}, the request says {_shown(request['engine']['kv_cache_dtype'])}",
        )
    for key in ("stored_dtype", "argument"):
        _optional(_text, kv_cache[key], f"{path}.kv_cache.{key}")
    _bool(kv_cache["prefix_cache"], f"{path}.kv_cache.prefix_cache")

    model = _mapping(engine["model"], f"{path}.model")
    _keys(model, f"{path}.model", ("path", "architectures", "dtype", "has_expert_layers"))
    _text(model["path"], f"{path}.model.path")
    if model["architectures"] is not None:
        for index, name in enumerate(_list(model["architectures"], f"{path}.model.architectures")):
            _text(name, f"{path}.model.architectures[{index}]")
    _optional(_text, model["dtype"], f"{path}.model.dtype")
    _bool(model["has_expert_layers"], f"{path}.model.has_expert_layers")

    host = _mapping(engine["host"], f"{path}.host")
    _keys(host, f"{path}.host", ("gpu_model", "gpu_count", "torch", "cuda"))
    for key in ("gpu_model", "torch", "cuda"):
        _optional(_text, host[key], f"{path}.host.{key}")
    _optional(_at_least(1), host["gpu_count"], f"{path}.host.gpu_count")

    _json(_mapping(engine["native"], f"{path}.native"), f"{path}.native")
    if rules is not None:
        try:
            rules.validate_native(engine["native"])
        except ValueError as error:
            raise ValueError(f"{path}.native: {error}") from error
    return layout


def _check_state_record(record: Any, path: str, requested: str) -> None:
    _keys(_mapping(record, path), path, ("requested", "resolved", "method", "reason"))
    if record["requested"] != requested:
        _fail(f"{path}.requested", f"is {_shown(record['requested'])}, the request says {_shown(requested)}")
    # Null for a kind of state that no point of the run has.
    resolved = _optional(_one_of((STATE_REAL, STATE_SYNTHETIC)), record["resolved"], f"{path}.resolved")
    if resolved is not None and requested != AUTO and resolved != requested:
        _fail(f"{path}.resolved", f"is {resolved!r}, the request asks for {requested!r}")
    for key in ("method", "reason"):
        _optional(_text, record[key], f"{path}.{key}")


def _check_protocol(protocol: Any, request: dict[str, Any], rules: Any) -> dict[str, Any]:
    """The protocol block. Returns its timing record."""
    path = "result.protocol"
    block = _mapping(protocol, path)
    _keys(block, path, ("content", "state", "timing", "warmup"), ("prefill", "decode", "ranks"))

    content = _mapping(block["content"], f"{path}.content")
    _keys(content, f"{path}.content", ("source", "seed", "identity", "token_range", "dataset"))
    source = _word(content["source"], f"{path}.content.source", (CONTENT_SEEDED_TOKEN_IDS, CONTENT_DATASET_TEXT))
    asked = request["content"]["source"]
    if asked != AUTO and source != asked:
        _fail(f"{path}.content.source", f"is {source!r}, the request asks for {asked!r}")
    if content["seed"] != request["content"]["seed"]:
        _fail(
            f"{path}.content.seed",
            f"is {_shown(content['seed'])}, the request says {_shown(request['content']['seed'])}",
        )
    _optional(_text, content["identity"], f"{path}.content.identity")
    _json(content["token_range"], f"{path}.content.token_range")
    if content["dataset"] is not None:
        _json(_mapping(content["dataset"], f"{path}.content.dataset"), f"{path}.content.dataset")

    state = _mapping(block["state"], f"{path}.state")
    _keys(state, f"{path}.state", ("prefill_prefix", "decode_context"))
    for key in ("prefill_prefix", "decode_context"):
        _check_state_record(state[key], f"{path}.state.{key}", request["state"][key])

    timing = _mapping(block["timing"], f"{path}.timing")
    _keys(timing, f"{path}.timing", ("metric", "clock", "requested", "status", "reason"))
    metric = _word(timing["metric"], f"{path}.timing.metric", TIMING_METRICS)
    clock = _word(timing["clock"], f"{path}.timing.clock", (CLOCK_HOST, CLOCK_GPU))
    requested = request["measurement"]["clock"]
    if timing["requested"] != requested:
        _fail(f"{path}.timing.requested", f"is {_shown(timing['requested'])}, the request says {_shown(requested)}")
    if requested != AUTO and clock != requested:
        _fail(f"{path}.timing.clock", f"is {clock!r}, the request asks for {requested!r}")
    status = _word(timing["status"], f"{path}.timing.status", TIMING_STATUSES)
    # A run on the GPU clock publishes the GPU time, and it can do so only when every sample has one.
    if (metric == METRIC_GPU_TIME) != (clock == CLOCK_GPU):
        _fail(f"{path}.timing.metric", f"is {metric!r} on the clock {clock!r}")
    if clock == CLOCK_GPU and status != TIMING_COMPLETE:
        _fail(f"{path}.timing.status", f"is {status!r} for a run on the clock {CLOCK_GPU!r}")
    _optional(_text, timing["reason"], f"{path}.timing.reason")

    for phase in PHASES:
        asked_for = phase in request["workload"]["phases"]
        record = block.get(phase)
        if record is None:
            if asked_for:
                _fail(f"{path}.{phase}", "is required for a phase the request asks for")
            continue
        place = f"{path}.{phase}"
        numbers = rules.step_numbers(phase, request) if rules is not None else None
        if phase == PHASE_PREFILL:
            _keys(_mapping(record, place), place, ("samples", "basis"))
            _int(record["samples"], f"{place}.samples", minimum=1)
            stated = {"raw_samples": record["samples"]}
        else:
            _keys(_mapping(record, place), place, ("raw_steps", "kept_steps", "reduction", "basis"))
            raw = _int(record["raw_steps"], f"{place}.raw_steps", minimum=1)
            kept = [_int(item, f"{place}.kept_steps", minimum=0) for item in _list(record["kept_steps"], place)]
            if not kept or kept != sorted(set(kept)) or kept[-1] >= raw:
                _fail(f"{place}.kept_steps", f"must name steps of the {raw} raw ones, each once, in order")
            _text(record["reduction"], f"{place}.reduction")
            stated = {"raw_samples": raw, "kept_indices": kept, "method": record["reduction"]}
        _optional(_text, record["basis"], f"{place}.basis")
        for key, value in stated.items():
            if numbers is not None and not _same(numbers[key], value):
                _fail(place, f"states {key} = {_shown(value)}, the rules of the backend give {_shown(numbers[key])}")

    warmup = _mapping(block["warmup"], f"{path}.warmup")
    _keys(warmup, f"{path}.warmup", ("iterations", "prompt_tokens"))
    iterations = _int(warmup["iterations"], f"{path}.warmup.iterations", minimum=0)
    asked = request["measurement"]["warmup_iterations"]
    if iterations != asked:
        _fail(f"{path}.warmup.iterations", f"is {iterations}, the request asks for {asked}")
    _optional(_at_least(0), warmup["prompt_tokens"], f"{path}.warmup.prompt_tokens")

    ranks = block.get("ranks")
    if ranks is not None:
        # Two words are shared; what else a backend records about its ranks is its own.
        _json(_mapping(ranks, f"{path}.ranks"), f"{path}.ranks")
        if "alignment" not in ranks:
            _fail(f"{path}.ranks.alignment", "is required")
        _optional(_one_of(RANK_ALIGNMENTS), ranks["alignment"], f"{path}.ranks.alignment")
    return timing


def _check_grid(grid: Any, request: dict[str, Any], rules: Any) -> dict[str, Any]:
    path = "result.grid"
    block = _mapping(grid, path)
    _keys(block, path, ("digest", "source", "rules", "inputs", "expected_points", "missing_phases", "excluded"))
    _text(block["digest"], f"{path}.digest")
    source = _word(block["source"], f"{path}.source", POINTS_SOURCES)
    if source != request["workload"]["points"]["source"]:
        _fail(f"{path}.source", f"is {source!r}, the request says {request['workload']['points']['source']!r}")
    rule_set = _mapping(block["rules"], f"{path}.rules")
    _keys(rule_set, f"{path}.rules", ("name", "version"))
    _text(rule_set["name"], f"{path}.rules.name")
    if type(rule_set["version"]) is not int:
        _text(rule_set["version"], f"{path}.rules.version")
    if rules is not None and not _same(rule_set, {"name": rules.name, "version": rules.version}):
        _fail(
            f"{path}.rules",
            f"is {_shown(rule_set)}, the rules of the backend are {rules.name!r} version {rules.version!r}; a "
            "result of another rule set is not read, so collect the cell again",
        )
    _json(_mapping(block["inputs"], f"{path}.inputs"), f"{path}.inputs")
    _int(block["expected_points"], f"{path}.expected_points", minimum=0)
    phases = request["workload"]["phases"]
    missing = _list(block["missing_phases"], f"{path}.missing_phases")
    if missing != [phase for phase in phases if phase in missing]:
        _fail(f"{path}.missing_phases", f"must name phases of the request, each once, in order, got {_shown(missing)}")
    for index, entry in enumerate(_list(block["excluded"], f"{path}.excluded")):
        place = f"{path}.excluded[{index}]"
        _keys(_mapping(entry, place), place, ("phase", "reason", "count", "bounds"), ("detail",))
        _word(entry["phase"], f"{place}.phase", phases)
        _word(entry["reason"], f"{place}.reason", GRID_EXCLUSION_REASONS)
        _int(entry["count"], f"{place}.count", minimum=0)
        _json(entry["bounds"], f"{place}.bounds")
        if "detail" in entry:
            _text(entry["detail"], f"{place}.detail")
    return block


def _check_point(point: Any, path: str, point_types: Any) -> dict[str, Any]:
    record = _mapping(point, path)
    _keys(record, path, _POINT_KEYS, _POINT_SPLIT_KEYS)
    point_type = _word(record["point_type"], f"{path}.point_type", point_types)
    for key in _POINT_INT_KEYS:
        _int(record[key], f"{path}.{key}")
    batch, new_tokens, kv_tokens = (record[key] for key in _POINT_INT_KEYS[1:])
    _int(record["benchmark_id"], f"{path}.benchmark_id", minimum=1)
    _int(batch, f"{path}.batch_size", minimum=1)
    if point_type == PHASE_PREFILL:
        # Every prefill request computes at least one new token; cached tokens may be zero.
        _int(new_tokens, f"{path}.total_prefill_tokens", minimum=batch)
        _int(kv_tokens, f"{path}.total_kv_read_tokens", minimum=0)
    elif point_type == PHASE_DECODE:
        # A decode step computes no prompt tokens, and every request reads at least one past token.
        if new_tokens != 0:
            _fail(f"{path}.total_prefill_tokens", f"must be 0 for a decode point, got {new_tokens}")
        _int(kv_tokens, f"{path}.total_kv_read_tokens", minimum=batch)
    for index, reason in enumerate(_list(record["sample_reasons"], f"{path}.sample_reasons")):
        _text(reason, f"{path}.sample_reasons[{index}]")
    for key in _POINT_SPLIT_KEYS:
        if key in record:
            _json(record[key], f"{path}.{key}")
    return record


def _check_state(entry: dict[str, Any], path: str) -> None:
    """Hold the state of a row against its point: the stamps, and whether the point has cached state at all.

    A prefill point without cached tokens that carries no stamp has no state: ``not_applicable``, and no
    method. Such a point may carry the stamp of its type all the same, and its state is then what the stamp
    says: a producer can stamp a point before it looks whether there is anything to cache, so an uncached
    prefill can keep the provenance of a real prefix (the same is said in ``native_artifact.py``,
    ``_validate_seed_regime``).
    """
    point = entry["point"]
    state = _word(entry["state"], f"{path}.state", POINT_STATES)
    try:
        stamped = stamped_state(point)
    except ValueError as error:
        raise ValueError(f"{path}.point.sample_reasons: {error}") from error
    if stamped is not None and state != stamped:
        _fail(f"{path}.state", f"is {state!r}, the stamps of the point say {stamped!r}")
    if stamped is None and state == STATE_REAL:
        _fail(f"{path}.state", f"is {state!r}, and the point carries no stamp of a real state")
    stateless = stamped is None and point["point_type"] == PHASE_PREFILL and point["total_kv_read_tokens"] == 0
    if (state == STATE_NOT_APPLICABLE) != stateless:
        _fail(
            f"{path}.state",
            f"is {state!r}; {STATE_NOT_APPLICABLE!r} is the state of a prefill point without cached tokens "
            "that carries no stamp, and of no other point",
        )
    method = entry["state_method"]
    if (method is None) != (state == STATE_NOT_APPLICABLE):
        _fail(
            f"{path}.state_method",
            f"must name how the state came to exist, and must be null for the state {STATE_NOT_APPLICABLE!r} alone",
        )
    _optional(_text, method, f"{path}.state_method")


# The record of ``protocol.state`` that stands for the cached state of the points of a type.
_STATE_RECORDS = {PHASE_PREFILL: "prefill_prefix", PHASE_DECODE: "decode_context"}


def _check_state_resolved(entry: dict[str, Any], path: str, records: dict[str, Any]) -> None:
    """Hold the state of a row against what the run resolved for the cached state of its point type.

    ``records`` is ``protocol.state``. A row that has a state needs a record that is resolved, and a row
    whose state is real a record that is resolved to ``real``. A request that asks for a state by name gets
    rows of that state alone: no synthetic row where it says ``real`` and no real row where it says
    ``synthetic``. Only ``auto`` lets one run hold both, a synthetic row under a record that is resolved to
    ``real``: a run that stages real state where it can and fabricates the state of the other points.

    The word of the request is read from the record, which ``_check_state_record`` holds equal to the request.
    A real row under a request that says ``synthetic`` is refused before the rule of the named word is
    reached, by the record, which must be resolved to the word the request names: a real row needs a record
    that is resolved to ``real``. The rules are for the rows of measured points: a skipped point that carries
    a state is held to its stamps alone (``_check_state``).
    """
    state = entry["state"]
    kind = _STATE_RECORDS.get(entry["point"]["point_type"])
    if kind is None or state == STATE_NOT_APPLICABLE:
        return
    resolved = records[kind]["resolved"]
    if resolved is None:
        _fail(f"{path}.state", f"is {state!r}, and protocol.state.{kind}.resolved is null")
    if state == STATE_REAL and resolved != STATE_REAL:
        _fail(f"{path}.state", f"is {state!r}, and protocol.state.{kind} is resolved to {resolved!r}")
    requested = records[kind]["requested"]
    if requested != AUTO and state != requested:
        _fail(f"{path}.state", f"is {state!r}, the request asks for {requested!r} in state.{kind}")


def _check_point_id(point: dict[str, Any], path: str, seen: set[int], expected: int) -> None:
    """Hold the id of a measured or a skipped point to the points of the run: one of 1 to ``expected``, once.

    ``seen`` collects the ids of the rows and of the skipped points together. The order of the rows is free:
    a producer may write them in the order it ran them. The host check of a collection holds the set of ids
    in the same way and not their places in the file (``native_artifact.py``, ``validate_native_collection``).
    """
    identifier = point["benchmark_id"]
    if identifier > expected:
        _fail(f"{path}.benchmark_id", f"is {identifier}, the points of the run are 1 to {expected}")
    if identifier in seen:
        _fail(f"{path}.benchmark_id", f"{identifier} is listed twice")
    seen.add(identifier)


def expected_scheduled_requests(point: dict[str, Any]) -> dict[str, int]:
    """The counters one step of a point must show, from the point's own totals.

    A producer compares the counters the engine observed for the measured step with these before it writes
    the step record, and a reader compares the written record with them again. For decode,
    ``sum_decode_kv_tokens`` counts the tokens that are in the cache before the step.
    """
    batch = point["batch_size"]
    prefill = point["point_type"] == PHASE_PREFILL
    values = (
        (batch, point["total_prefill_tokens"], point["total_kv_read_tokens"], 0, 0)
        if prefill
        else (0, 0, 0, batch, point["total_kv_read_tokens"])
    )
    return dict(zip(SCHEDULED_REQUEST_KEYS, values, strict=True))


# The power block of a step record: what one rank measured in the power window of one point.
#
# A request asks for it with ``measurement.power_window_seconds``, the shortest window in seconds. Every
# step record of a result of such a request holds the block under ``power``, and no step record of any other
# result does, so whether a result carries power is read from its request alone. The window follows the
# latency samples of the point and adds none: ``wall_time``, ``samples`` and ``estimate`` say nothing of it.
#
#   status              ``measured`` or ``unavailable``. A point whose window could not be measured still has
#                       its latency; the block then says why it has no power.
#   unavailable_reason  null when measured, else a word of the backend for the cause.
#   gpu_energy          measured: one entry for each GPU this rank read, ``{"gpu_uuid": text, "energy_wms":
#                       number}``, the energy that GPU drew over the window in watt-milliseconds (millijoules),
#                       above zero, each GPU once. The ranks of a cell together name each of its GPUs once,
#                       which a reader of all ranks holds. Unavailable: an empty list.
#   window_s            measured: the length of the window in seconds, at least the length the request asks
#                       for. Unavailable: null.
#   window_iterations   measured: the number of steps the window covered, at least 1. Unavailable: null.
#   kv_drift_tokens     measured: by how many tokens the cached state grew over the window, 0 or more, and 0
#                       for a prefill point, whose repeats are equal requests. Unavailable: null.
#   step_wall_times_s   measured: the wall times in seconds of the steps of the window on this rank, or null
#                       where the backend records none. A reader decides from them whether the latency held
#                       over the window, and what they are is the reader's to judge: the form of this key
#                       is not held here, so a list that a reader cannot use costs the point its power and
#                       not its latency, and the result stands. Unavailable: null.
#
# The power of a point is not in the block: a reader computes it from the blocks of all ranks (the energy of
# all GPUs over the window and the number of GPUs).
POWER_MEASURED = "measured"
POWER_UNAVAILABLE = "unavailable"
POWER_STATUSES = (POWER_MEASURED, POWER_UNAVAILABLE)
POWER_KEYS = (
    "status",
    "unavailable_reason",
    "gpu_energy",
    "window_s",
    "window_iterations",
    "kv_drift_tokens",
    "step_wall_times_s",
)
_POWER_WINDOW_KEYS = ("window_s", "window_iterations", "kv_drift_tokens", "step_wall_times_s")


def _check_power(power: Any, path: str, point: dict[str, Any], window: float) -> None:
    """The power block of one step record. ``window`` is the window length the request asks for, in seconds."""
    block = _mapping(power, path)
    _keys(block, path, POWER_KEYS)
    status = _word(block["status"], f"{path}.status", POWER_STATUSES)
    if status == POWER_UNAVAILABLE:
        reason = _text(block["unavailable_reason"], f"{path}.unavailable_reason")
        if not reason.strip():
            _fail(f"{path}.unavailable_reason", "must not be blank")
        if block["gpu_energy"] != []:
            _fail(f"{path}.gpu_energy", "must be an empty list where the status is 'unavailable'")
        for key in _POWER_WINDOW_KEYS:
            if block[key] is not None:
                _fail(f"{path}.{key}", "must be null where the status is 'unavailable'")
        return
    if block["unavailable_reason"] is not None:
        _fail(f"{path}.unavailable_reason", "must be null where the status is 'measured'")
    energy = _list(block["gpu_energy"], f"{path}.gpu_energy")
    if not energy:
        _fail(f"{path}.gpu_energy", "must name at least one GPU where the status is 'measured'")
    seen: set[str] = set()
    for index, entry in enumerate(energy):
        place = f"{path}.gpu_energy[{index}]"
        _keys(_mapping(entry, place), place, ("gpu_uuid", "energy_wms"))
        uuid = _text(entry["gpu_uuid"], f"{place}.gpu_uuid")
        if uuid in seen:
            _fail(f"{place}.gpu_uuid", f"names the GPU {_shown(uuid)} a second time")
        seen.add(uuid)
        _number(entry["energy_wms"], f"{place}.energy_wms", above=0)
    _number(block["window_s"], f"{path}.window_s", minimum=window)
    _int(block["window_iterations"], f"{path}.window_iterations", minimum=1)
    drift = _int(block["kv_drift_tokens"], f"{path}.kv_drift_tokens", minimum=0)
    if point["point_type"] == PHASE_PREFILL and drift != 0:
        _fail(f"{path}.kv_drift_tokens", f"must be 0 for a prefill point, got {drift}")
    # ``step_wall_times_s`` of a measured block is not held: see the table above.


def _check_fpm(
    fpm: Any,
    path: str,
    point: dict[str, Any],
    timing: dict[str, Any],
    numbers: Any,
    backend: str,
    power_window: float | None = None,
) -> int:
    """One step record of one rank for one point. Returns its rank.

    Of the two times of the record, the one the run publishes (``timing["metric"]``) is held to the kept
    samples. The other one is checked as a time and is not held to them. ``power_window`` is the window
    length the request asks for: the record holds a power block exactly when it is not None.
    """
    record = _mapping(fpm, path)
    for key in ("counter_id", "dp_rank", "wall_time", "scheduled_requests", "estimate", "samples"):
        if key not in record:
            _fail(f"{path}.{key}", "is required")
    _json(record, path)
    if type(record["counter_id"]) is not int or record["counter_id"] != point["benchmark_id"]:
        _fail(f"{path}.counter_id", f"is {_shown(record['counter_id'])}, the point is {point['benchmark_id']}")
    rank = _int(record["dp_rank"], f"{path}.dp_rank", minimum=0)
    _seconds(record["wall_time"], f"{path}.wall_time")

    # The GPU time is on every sample and every record of a run whose timing status is complete, and on none
    # of any other run: a reader never has to guess which samples a GPU time stands for.
    with_gpu_time = timing["status"] == TIMING_COMPLETE
    metric = timing["metric"]

    def gpu_time(holder: dict[str, Any], place: str) -> None:
        if with_gpu_time:
            if holder.get("gpu_time") is None:
                _fail(f"{place}.gpu_time", f"is required: the timing status of the run is {TIMING_COMPLETE!r}")
            _seconds(holder["gpu_time"], f"{place}.gpu_time")
        elif holder.get("gpu_time") is not None:
            _fail(f"{place}.gpu_time", f"must not be there: the timing status of the run is {timing['status']!r}")

    gpu_time(record, path)

    scheduled = _mapping(record["scheduled_requests"], f"{path}.scheduled_requests")
    _keys(scheduled, f"{path}.scheduled_requests", SCHEDULED_REQUEST_KEYS)
    for key in SCHEDULED_REQUEST_KEYS:
        _int(scheduled[key], f"{path}.scheduled_requests.{key}", minimum=0)
    # A point whose requests differ is split over the ranks; its record is then not the point's totals. A
    # split key that is null names no split, as for the producers and the readers of a point.
    uniform = all(point.get(key) is None for key in _POINT_SPLIT_KEYS)
    if uniform and point["point_type"] in PHASES and scheduled != expected_scheduled_requests(point):
        _fail(
            f"{path}.scheduled_requests",
            f"is {_shown(scheduled)}, the point gives {_shown(expected_scheduled_requests(point))}",
        )

    samples = _list(record["samples"], f"{path}.samples")
    if not samples:
        _fail(f"{path}.samples", "must hold at least one sample")
    for index, sample in enumerate(samples):
        place = f"{path}.samples[{index}]"
        _keys(_mapping(sample, place), place, _SAMPLE_KEYS, ("gpu_time",))
        if type(sample["index"]) is not int or sample["index"] != index:
            _fail(f"{place}.index", f"must be {index}, the place of the sample, got {_shown(sample['index'])}")
        _seconds(sample["wall_time"], f"{place}.wall_time")
        gpu_time(sample, place)
        _optional(_text, sample["basis"], f"{place}.basis")
        for key in ("start", "end"):
            _optional(_number, sample[key], f"{place}.{key}")
        if sample["start"] is not None and sample["end"] is not None and sample["end"] < sample["start"]:
            _fail(f"{place}.end", f"is {sample['end']!r}, before the start {sample['start']!r}")
        if sample["graph"] is not None and type(sample["graph"]) is not int:
            _text(sample["graph"], f"{place}.graph")

    estimate = _mapping(record["estimate"], f"{path}.estimate")
    _keys(estimate, f"{path}.estimate", ("method", "sample_indices", "spread", "repeats"))
    method = _text(estimate["method"], f"{path}.estimate.method")
    # A method outside the shared ones is the backend's own and carries the name of the result's backend, in
    # the form of a backend's own failure reason. Under any other name nothing would hold the value.
    if method not in ESTIMATE_METHODS and not _is_backend_word(method, backend):
        _fail(
            f"{path}.estimate.method",
            f"must be one of {_listed(ESTIMATE_METHODS)} or a method of the backend written as "
            f"{backend}{BACKEND_REASON_SEPARATOR}<word>, got {_shown(method)}",
        )
    indices = [
        _int(item, f"{path}.estimate.sample_indices", minimum=0)
        for item in _list(estimate["sample_indices"], f"{path}.estimate.sample_indices")
    ]
    if not indices or indices != sorted(set(indices)) or indices[-1] >= len(samples):
        _fail(
            f"{path}.estimate.sample_indices", f"must name samples of the {len(samples)} recorded, each once, in order"
        )
    _int(estimate["repeats"], f"{path}.estimate.repeats", minimum=0)
    if numbers is not None:
        found = {"raw_samples": len(samples), "kept_indices": indices, "method": method}
        for key, value in found.items():
            if not _same(numbers[key], value):
                _fail(path, f"has {key} = {_shown(value)}, the rules of the backend give {_shown(numbers[key])}")
    kept = [samples[index][metric] for index in indices]
    # The value of a backend's own method is not computed here.
    if method in ESTIMATE_METHODS:
        try:
            value = estimate_value(method, kept)
        except ValueError as error:
            raise ValueError(f"{path}.estimate: {error}") from error
        if record[metric] != value:
            _fail(
                f"{path}.{metric}", f"is {record[metric]!r}, the method {method!r} gives {value!r} for the kept samples"
            )
    spread = estimate_spread(kept, record[metric])
    stated_spread = estimate["spread"]
    if spread is None:
        if stated_spread is not None:
            _fail(f"{path}.estimate.spread", "must be null where one sample is kept")
    else:
        _number(stated_spread, f"{path}.estimate.spread", minimum=0)
        if not math.isclose(stated_spread, spread, rel_tol=1e-9, abs_tol=1e-12):
            _fail(f"{path}.estimate.spread", f"is {stated_spread!r}, the kept samples give {spread!r}")
    if power_window is None:
        if "power" in record:
            _fail(f"{path}.power", "must not be there: the request asks for no power window")
    else:
        if "power" not in record:
            _fail(
                f"{path}.power",
                f"is required: the request asks for a power window of {power_window!r} seconds",
            )
        _check_power(record["power"], f"{path}.power", point, power_window)
    return rank


def _check_files(files: Any, request: dict[str, Any]) -> int:
    """The file list of a merged result. Returns the first rank it lists."""
    path = "result.files"
    entries = _list(files, path)
    if not entries:
        _fail(path, "must list at least one rank file")
    for index, entry in enumerate(entries):
        place = f"{path}[{index}]"
        _keys(_mapping(entry, place), place, ("name", "sha256", "bytes"))
        _text(entry["name"], f"{place}.name")
        _sha256(entry["sha256"], f"{place}.sha256")
        _int(entry["bytes"], f"{place}.bytes", minimum=1)
    ranks = request["target"]["layout"]["dp"]
    names = [
        pathlib.PurePosixPath(name).name for name in result_paths(request["run"]["output_path"], ranks)["rank_paths"]
    ]
    listed = [entry["name"] for entry in entries]
    first = names.index(listed[0]) if listed[0] in names else -1
    if first < 0 or listed != names[first : first + len(listed)]:
        _fail(path, f"must list rank files of the run by name, in rank order ({_listed(names)}), got {_listed(listed)}")
    if request["target"]["layout"]["nodes"] == 1 and listed != names:
        _fail(path, f"must list every rank file of a run on one node ({_listed(names)}), got {_listed(listed)}")
    return first


def validate_result(payload: Any, rules: Any = None) -> None:
    """Raise ``ValueError`` unless ``payload`` is a result of schema version 4.

    ``payload`` is the parsed JSON of one rank file or of one merged file. The message of a refusal starts
    with the key path, such as ``result.run.cell_id``.

    ``rules`` is the ``BackendRules`` object of the result's backend, or None. Without it the document is
    held to this contract alone, and the parts that belong to an engine are checked as shapes: the rows of
    ``checks[]``, the grid's rule set and inputs, the numbers of a step, ``engine.native``, and which engine
    variables are recorded in clear. With it:

    - the request echo of a result that is not failed must be one that the capability table of
      ``rules.capabilities`` accepts (a failed result may be the answer to a request the table refuses);
    - ``rules.fact_checks`` is run on the request echo and the ``engine`` block, and every row it gives must
      be a row of ``checks[]``;
    - ``rules.protocol_refusal`` is asked about a result that is not failed, which has a ``protocol`` and an
      ``engine`` block, and what it returns is the refusal;
    - ``grid.rules`` must name the rule set;
    - the ``protocol`` block and every step record must show the numbers of ``rules.step_numbers``;
    - ``rules.validate_native`` checks ``engine.native``;
    - an engine variable is recorded as its value exactly when it is one of ``rules.measurement_env`` or one
      the request declares, and it must carry one of ``rules.environment_prefixes``;
    - the point types are those of ``rules.point_types``.

    What it checks in every case: the envelope and its three identifying keys; the status rule, with
    ``valid`` derived from the status; the ``run`` block against the request echo, and its end against its
    start (``run.completed_at`` is not before ``run.started_at``, where both are ISO 8601 texts and both or
    neither name an offset; a text of another form is held as a text alone); ``producer``; the echo
    itself, through the request reader; ``environment``; ``checks[]``; ``files[]`` (required in the merged
    file of a complete run, never in a rank file); the ``engine`` block, which only a failed result may
    lack, with the six sizes of its layout and its number of ranks equal to the layout of the request in
    every result that is not failed; ``protocol``, which a result with points must have; ``grid``, which a
    result with points or with any status but ``failed`` must have, and which a failed result with the stop
    reason ``timeout`` must lack; ``coverage``, with its identity for a complete run (expected = measured +
    skipped, with at least one point measured) and with fewer points than expected in a partial one; no
    skipped point in a result that is not failed whose request says ``measurement.on_point_failure: stop``; every
    row with its point, its state against the stamps of the point and against ``protocol.state``, and its
    step records with their estimate and samples; the ids of the rows and of the skipped points together,
    each a whole number from 1 to ``coverage.expected_points`` and none of them twice, in any order; the
    rule that the GPU time is on every sample or on none; ``skipped_points[]`` and ``diagnostics[]``.

    Two things it holds less far than their names may suggest. Of the two times of a step record,
    ``wall_time`` and ``gpu_time``, the one of the clock the run publishes (``protocol.timing.metric``) is
    held to the kept samples: under a shared estimate method it is the value the method gives for them. The
    other time is checked as a time and is not held to the samples. ``run.measured_seconds`` is held only to
    be at most ``run.elapsed_seconds``; how it sums over the points and the ranks is a rule of the backend's
    host check.

    It does not compare the result with a staged request file, a plan or a rendered command: a reader that
    has them does that.

    A payload that is nested deeper than ``MAX_RESULT_NESTING`` levels (``nesting`` says how they are
    counted) is refused before anything else is read, with ``result: is nested deeper than 65 levels``. The
    request echo lies one level inside the result, which is why a result may be one level deeper than a
    request. A payload above the number is therefore refused with this ``ValueError`` however deep it is,
    from every caller that has left the validator the few frames of the interpreter's stack the refusal
    takes. A payload within the number is followed with function calls, up to about two frames of the stack
    for each of its levels, and a caller that has left the validator less gets the interpreter's
    ``RecursionError``.
    """
    _check_nesting(payload, "result", MAX_RESULT_NESTING)
    result = _mapping(payload, "result")
    _keys(result, "result", _RESULT_REQUIRED, _RESULT_OPTIONAL)
    _constant(RESULT_SCHEMA)(result["schema"], "result.schema")
    _constant(RESULT_SCHEMA_VERSION)(result["schema_version"], "result.schema_version")
    artifact_type = _word(result["artifact_type"], "result.artifact_type", ARTIFACT_TYPES)
    status = _check_status(result)
    try:
        request = read_request(result["request"])
    except ValueError as error:
        raise ValueError(f"result.{error}") from error
    _check_run(result["run"], request)
    backend = _check_producer(result["producer"], request)
    retired = _check_environment(result["environment"], request, rules)
    check_failed = _check_checks(result["checks"])

    if status == STATUS_FAILED:
        _check_reason(
            result["error"]["reason"], "result.error.reason", backend, (*RUN_FAILURE_REASONS, *POINT_FAILURE_REASONS)
        )
    # A failed row ends the run before its first point, and a run that ended on its facts shows the row.
    reason = result["error"]["reason"] if status == STATUS_FAILED else None
    if check_failed and reason not in (REASON_FACTS_MISMATCH, REASON_UNDECLARED_ENVIRONMENT):
        _fail(
            "result.checks",
            f"a row with the verdict {VERDICT_FAIL!r} belongs to a failed result with the reason "
            f"{REASON_FACTS_MISMATCH!r} or {REASON_UNDECLARED_ENVIRONMENT!r}",
        )
    if reason == REASON_FACTS_MISMATCH and not check_failed:
        _fail("result.checks", f"must hold the row that failed for the reason {REASON_FACTS_MISMATCH!r}")
    if rules is not None and status != STATUS_FAILED:
        # A run that measured answered a request the backend accepts. A refused request has a failed result.
        refusals = request_refusals(rules.capabilities(request["target"]["backend_version"]), request)
        if refusals:
            _fail("result.request", refusals[0]["message"])

    rows = _list(result["results"], "result.results")
    engine = result.get("engine")
    grid = result.get("grid")
    protocol = result.get("protocol")
    if engine is None and status != STATUS_FAILED:
        _fail("result.engine", "is required; only a result that failed before the engine's facts were read may lack it")
    if grid is None and (status != STATUS_FAILED or rows):
        _fail("result.grid", "is required; only a result that failed before the grid was built may lack it")
    if grid is not None and engine is None:
        _fail("result.engine", "is required once the grid exists")
    if grid is not None and status == STATUS_FAILED and result["stop_reason"] == STOP_REASON_TIMEOUT:
        # Once a grid with points exists, a run whose time budget passes keeps what it measured and is
        # partial. A grid without a point gives the time budget no result: the partial one is refused below.
        _fail(
            "result.stop_reason",
            f"{STOP_REASON_TIMEOUT!r} belongs to a failed result only before the grid exists; with a grid the "
            f"status is {STATUS_PARTIAL!r}",
        )
    if protocol is None and rows:
        _fail("result.protocol", "is required for a result with points")
    # Every run reason with the exit code of a rejection ends a run before its first point.
    if rows and RUN_REASON_EXIT_CODES.get(reason) == EXIT_REJECTED:
        _fail("result.results", f"must be empty: the reason {reason!r} ends a run before its first point")

    layout = _check_engine(engine, request, rules, status == STATUS_FAILED) if engine is not None else None
    timing = _check_protocol(protocol, request, rules) if protocol is not None else None
    grid_block = _check_grid(grid, request, rules) if grid is not None else None
    if rules is not None and engine is not None:
        for row in rules.fact_checks(request, engine):
            found = any(
                all(_same(row[key], written.get(key)) for key in ("rule", "verdict", "requested", "resolved"))
                for written in result["checks"]
            )
            if not found:
                _fail(
                    "result.checks", f"holds no row equal to {_shown(row)}, which the rules give for the engine block"
                )
        if protocol is not None and status != STATUS_FAILED:
            # A failed result is the record of what went wrong, which may be this very rule.
            refusal = rules.protocol_refusal(request, engine, protocol)
            if refusal is not None:
                _fail("result.protocol", refusal)

    # The ranks whose step records a row holds: a rank file its own, a merged file those of the rank files it
    # lists. None for a merged file without the list, which is then held to ascending ranks alone.
    ranks: list[int] | None = None
    if artifact_type == ARTIFACT_RANK:
        if "files" in result:
            _fail("result.files", "belongs to a merged file, not to a rank file")
        ranks = [layout["dp_rank"]] if layout is not None else []
    elif "files" in result:
        first_rank = _check_files(result["files"], request)
        ranks = list(range(first_rank, first_rank + len(result["files"])))
    elif status == STATUS_COMPLETE:
        _fail("result.files", "is required in the merged file of a complete run")

    coverage = _mapping(result["coverage"], "result.coverage")
    _keys(coverage, "result.coverage", ("expected_points", "completed_points", "skipped_points"))
    for key in coverage:
        _int(coverage[key], f"result.coverage.{key}", minimum=0)
    skipped = _list(result["skipped_points"], "result.skipped_points")
    expected = coverage["expected_points"]
    if grid_block is not None and expected != grid_block["expected_points"]:
        _fail("result.coverage.expected_points", f"is {expected}, the grid has {grid_block['expected_points']} points")
    if grid_block is None and expected != 0:
        _fail("result.coverage.expected_points", f"is {expected} in a result without a grid")
    if coverage["completed_points"] != len(rows):
        _fail(
            "result.coverage.completed_points", f"is {coverage['completed_points']}, the result holds {len(rows)} rows"
        )
    if coverage["skipped_points"] != len(skipped):
        _fail(
            "result.coverage.skipped_points",
            f"is {coverage['skipped_points']}, the result lists {len(skipped)} skipped points",
        )
    if len(rows) + len(skipped) > expected:
        _fail(
            "result.coverage",
            f"{len(rows)} measured and {len(skipped)} skipped points are more than the {expected} expected",
        )
    if skipped and status != STATUS_FAILED and request["measurement"]["on_point_failure"] == POINT_FAILURE_STOP:
        # Under ``stop`` the first point that fails ends the run, and its result is failed.
        _fail(
            "result.skipped_points",
            f"must be empty in a result with the status {_shown(status)}: the request says "
            f"measurement.on_point_failure {_shown(POINT_FAILURE_STOP)}, under which a point that fails ends the run",
        )
    if status == STATUS_PARTIAL and len(rows) + len(skipped) >= expected:
        # The time budget ends a run before its first point or between two points, so a grid with points is
        # what a partial run has. A run that reached its last point is complete.
        _fail(
            "result.coverage",
            f"a partial run leaves points unmeasured: {expected} expected, {len(rows)} measured, "
            f"{len(skipped)} skipped",
        )
    if status == STATUS_COMPLETE:
        # No point disappears: every point of the grid is a row or a skipped point with its reason.
        if len(rows) + len(skipped) != expected:
            _fail(
                "result.coverage",
                f"a complete run measures or skips every point: {expected} expected, {len(rows)} measured, "
                f"{len(skipped)} skipped",
            )
        if not rows:
            _fail("result.results", "a complete result holds at least one measured point")
        if grid_block["missing_phases"]:
            _fail("result.grid.missing_phases", "must be empty in a complete result")

    point_types = rules.point_types(request) if rules is not None else request["workload"]["phases"]
    # What one measured point of a phase looks like is the backend's to say. Without its rules a step record
    # is held to its own estimate and samples alone.
    numbers = {phase: rules.step_numbers(phase, request) for phase in PHASES} if rules is not None else {}
    # The ids of the rows and of the skipped points together. A complete result without a skipped point
    # therefore holds exactly the ids 1 to the number of expected points.
    seen: set[int] = set()
    for index, row in enumerate(rows):
        path = f"result.results[{index}]"
        _keys(_mapping(row, path), path, ("point", "state", "state_method", "fpms"))
        point = _check_point(row["point"], f"{path}.point", point_types)
        _check_state(row, path)
        _check_state_resolved(row, path, protocol["state"])
        _check_point_id(point, f"{path}.point", seen, expected)
        fpms = _list(row["fpms"], f"{path}.fpms")
        found = [
            _check_fpm(
                fpm,
                f"{path}.fpms[{position}]",
                point,
                timing,
                numbers.get(point["point_type"]),
                backend,
                request["measurement"]["power_window_seconds"],
            )
            for position, fpm in enumerate(fpms)
        ]
        if ranks is None and found and found == sorted(set(found)):
            continue
        if found != ranks:
            wanted = (
                "one step record per rank, in rank order" if ranks is None else f"one step record for each of {ranks}"
            )
            _fail(f"{path}.fpms", f"must hold {wanted}, got the ranks {found}")
    for index, entry in enumerate(skipped):
        path = f"result.skipped_points[{index}]"
        _keys(_mapping(entry, path), path, ("point", "reason"), ("state", "state_method", "detail"))
        point = _check_point(entry["point"], f"{path}.point", point_types)
        _check_reason(entry["reason"], f"{path}.reason", backend, POINT_FAILURE_REASONS)
        if "state" in entry or "state_method" in entry:
            _keys(entry, path, ("point", "reason", "state", "state_method"), ("detail",))
            _check_state(entry, path)
        if "detail" in entry:
            _text(entry["detail"], f"{path}.detail")
        _check_point_id(point, f"{path}.point", seen, expected)

    reported = []
    for index, entry in enumerate(_list(result["diagnostics"], "result.diagnostics")):
        path = f"result.diagnostics[{index}]"
        _json(_mapping(entry, path), path)
        if "kind" not in entry:
            _fail(f"{path}.kind", "is required")
        if _text(entry["kind"], f"{path}.kind") == DIAGNOSTIC_RETIRED_NAME:
            # The name and nothing else: the value of a retired variable is not an input and is not kept.
            _keys(entry, path, ("kind", "name"))
            reported.append(_text(entry["name"], f"{path}.name"))
    if sorted(reported) != retired:
        _fail(
            "result.diagnostics",
            f"must report each name of environment.retired_set once ({_listed(retired)}), "
            f"got {_listed(sorted(reported))}",
        )
    if "iteration_groups" in result:
        for index, group in enumerate(_list(result["iteration_groups"], "result.iteration_groups")):
            _json(_mapping(group, f"result.iteration_groups[{index}]"), f"result.iteration_groups[{index}]")
    if result.get("warmup_evidence") is not None:
        _json(_mapping(result["warmup_evidence"], "result.warmup_evidence"), "result.warmup_evidence")


def _run_identity(payload: dict[str, Any], measured: bool) -> dict[str, Any]:
    """What the files of one run share: the run itself and, for a run that measured, what it measured."""
    identity = {
        "run": {
            key: payload["run"][key] for key in ("run_id", "cell_id", "plan_sha256", "attempt_id", "request_sha256")
        },
        "request": payload["request"],
        "producer": payload["producer"],
    }
    if measured:
        # One run has one clock, one content and one way of producing its cached state. A partial result
        # without a point may lack the block.
        protocol = payload.get("protocol") or {}
        identity.update(
            {
                "status": payload["status"],
                "coverage": payload["coverage"],
                "grid": payload.get("grid"),
                "timing": protocol.get("timing"),
                "protocol.state": protocol.get("state"),
                "protocol.content": protocol.get("content"),
                "points": [{key: row[key] for key in ("point", "state", "state_method")} for row in payload["results"]],
                "skipped points": payload["skipped_points"],
            }
        )
    return identity


def validate_rank_set(rank_payloads: Any, rules: Any = None) -> None:
    """Raise ``ValueError`` unless the payloads are the rank files of one run on one node.

    ``rank_payloads`` are the parsed rank files in ascending rank order. Each one is checked with
    ``validate_result`` before anything else reads it, so a payload that is nested deeper than
    ``MAX_RESULT_NESTING`` levels is refused with ``rank results[<place>]: result: is nested deeper than 65
    levels`` and the comparisons below meet no deeper value.

    The payloads must then agree on the run (its id, cell, plan, attempt and request digest),
    the request echo and the producer. The rank files of a complete or partial run must also agree on the
    status, the coverage, the grid, the clock, the content and the cached state that the protocol block
    records (``protocol.content``, ``protocol.state``), the points with their states, in the same order, and
    the skipped points, and their ranks must follow each other without a gap. Each rank has its own step
    records and its own times.

    The rank files of one run are all failed or none of them is: a failed file beside one that is not failed
    is refused. The ranks of a failed run can have come differently far, so no more is asked of their files
    than the run, the request echo and the producer.

    A refusal that belongs to one rank result starts with ``rank results[<place>]``, its place in
    ``rank_payloads``.
    """
    payloads = _list(rank_payloads, "rank results")
    if not payloads:
        _fail("rank results", "there is no rank result")
    for index, payload in enumerate(payloads):
        try:
            validate_result(payload, rules)
        except ValueError as error:
            raise ValueError(f"rank results[{index}]: {error}") from error
        if payload["artifact_type"] != ARTIFACT_RANK:
            _fail(f"rank results[{index}]", f"result.artifact_type: must be {ARTIFACT_RANK!r}")
    measured = payloads[0]["status"] != STATUS_FAILED
    for index, payload in enumerate(payloads[1:], start=1):
        if (payload["status"] != STATUS_FAILED) != measured:
            _fail(
                f"rank results[{index}]",
                f"has the status {payload['status']!r} and the first rank result the status "
                f"{payloads[0]['status']!r}: the rank files of one run are all failed or none of them is",
            )
    first = _run_identity(payloads[0], measured)
    for index, payload in enumerate(payloads[1:], start=1):
        identity = _run_identity(payload, measured)
        for key, value in first.items():
            if not _same(identity[key], value):
                _fail(f"rank results[{index}]", f"differs from the first rank result in its {key}")
    ranks = [payload["engine"]["layout"]["dp_rank"] for payload in payloads if payload.get("engine") is not None]
    if measured and ranks != list(range(ranks[0], ranks[0] + len(ranks))):
        _fail("rank results", f"must be given in ascending rank order without a gap, got the ranks {ranks}")


def validate_merged(merged: Any, rank_payloads: Any, files: Any, rules: Any = None) -> None:
    """Raise ``ValueError`` unless ``merged`` is the merged file of the given rank files.

    ``rank_payloads`` are the parsed rank files of the node in ascending rank order and ``files`` their
    ``file_entry`` records in the same order, taken from the bytes that were parsed. The merged file must
    agree with them on what one run shares (``validate_rank_set``), and must hold, for every point, the step
    record of every rank as that rank's own file has it. Its ``files[]``, when it holds the list, must be
    exactly these files by name, digest and size. The merged file of a complete run always holds the list
    (``validate_result``); the merged file of a partial run may lack it and is then bound to the rank files
    by what the run shares and by the step records alone. A failed run has no merged file, so failed rank
    files are refused here.

    Every payload is held to ``MAX_RESULT_NESTING`` levels by ``validate_result`` before anything else reads
    it (``merged result: result: is nested deeper than 65 levels`` for the merged file), and ``files`` is
    held to the same number before it is compared (``files: is nested deeper than 65 levels``).
    """
    validate_rank_set(rank_payloads, rules)
    try:
        validate_result(merged, rules)
    except ValueError as error:
        raise ValueError(f"merged result: {error}") from error
    if merged["artifact_type"] != ARTIFACT_MERGED:
        _fail("merged result", f"result.artifact_type: must be {ARTIFACT_MERGED!r}")
    if any(payload["status"] == STATUS_FAILED for payload in rank_payloads) or merged["status"] == STATUS_FAILED:
        _fail("merged result", "a failed run has no merged file")
    if "files" in merged:
        entries = list(files)
        _check_nesting(entries, "files", MAX_RESULT_NESTING)
        if not _same(merged["files"], entries):
            _fail("merged result", f"result.files: is {_shown(merged['files'])}, the rank files are {_shown(entries)}")
    first = _run_identity(rank_payloads[0], True)
    identity = _run_identity(merged, True)
    for key, value in first.items():
        if not _same(identity[key], value):
            _fail("merged result", f"differs from the rank results in its {key}")
    for index, row in enumerate(merged["results"]):
        own = [payload["results"][index]["fpms"][0] for payload in rank_payloads]
        if not _same(row["fpms"], own):
            _fail("merged result", f"result.results[{index}].fpms: are not the step records of the rank files")


def exit_code(status: str, reason: str | None = None) -> int:
    """The exit code of a pod entry point whose run ended with this status and, when it failed, this reason.

    0 for a complete run and 66 for a partial one, which the time budget ended once its grid, a grid with
    points, existed. A failed run exits with the code of its run reason (``RUN_REASON_EXIT_CODES``) and with
    65 for a point reason or a backend's own reason; a run that the time budget ended before its grid
    existed is a failed run with the reason ``stopped``.
    """
    _word(status, "status", STATUSES)
    if status == STATUS_COMPLETE:
        return EXIT_COMPLETE
    if status == STATUS_PARTIAL:
        return EXIT_TIME_BUDGET
    return RUN_REASON_EXIT_CODES.get(reason, EXIT_FAILED)


# ---------------------------------------------------------------------------------------------------------------
# Command line: the result check of the gate
# ---------------------------------------------------------------------------------------------------------------

CHECK_ACCEPTED = 0
CHECK_RANK_PENDING = 10  # a rank file is not there yet
CHECK_MERGED_PENDING = 11  # the rank files are complete and the merged file is not there yet
CHECK_INVALID = 20
_USAGE_STATUS = 2

# The mode word of the gate for a run of both phases.
_MODE_BOTH = "agg"


class _Verdict(Exception):
    """Ends ``check_results`` with a status. It never leaves this module."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


def _invalid(path: pathlib.Path, message: str) -> None:
    print(f"Invalid FPM benchmark result {path}: {message}", file=sys.stderr)
    raise _Verdict(CHECK_INVALID)


def _read_result_file(path: pathlib.Path, pending_status: int) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink():
        _invalid(path, "result must not be a symlink")
    if not path.is_file() or path.stat().st_size == 0:
        raise _Verdict(pending_status)
    try:
        data = path.read_bytes()
        value = load_json(data.decode("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        # A file that is still being written reads as cut-off JSON.
        raise _Verdict(pending_status) from error
    except UnicodeDecodeError:
        _invalid(path, "result is not UTF-8 text")
    except ValueError as error:
        # NaN, an infinity, a key given twice, or nesting that the parser does not follow.
        _invalid(path, str(error))
    if not isinstance(value, dict):
        _invalid(path, f"top-level JSON must be an object, got {type(value).__name__}")
    try:
        # Before a key of the file is read or shown: the envelope is quoted in a refusal as it stands.
        _check_nesting(value, "result", MAX_RESULT_NESTING)
    except ValueError as error:
        _invalid(path, str(error))
    return value, data


def _mode_of(payload: dict[str, Any]) -> str:
    phases = payload["request"]["workload"]["phases"]
    return phases[0] if len(phases) == 1 else _MODE_BOTH


_RANK_RESULT_PLACE = re.compile(r"rank results\[(\d+)\]: ")


def _named_rank_path(paths: list[pathlib.Path], message: str) -> pathlib.Path:
    """The file that a refusal of ``validate_rank_set`` belongs to: the one whose place the message names.

    A refusal that names no rank result is about the set as a whole and is reported against the last file.
    """
    found = _RANK_RESULT_PLACE.match(message)
    return paths[int(found.group(1))] if found else paths[-1]


def check_results(start_rank: int, expected_mode: str, rank_paths: Any) -> int:
    """Check the result files of one node the way the gate asks, and return the gate's status.

    ``rank_paths`` are the paths the gate waits on, in rank order from ``start_rank``; ``expected_mode`` is
    the gate's mode word (``prefill``, ``decode``, or ``agg`` for both phases).

    Statuses, as the gate's wait loop reads them:
        0   every rank file and the merged file are complete, valid and bound to each other;
        10  a rank file is missing, empty or not readable as JSON yet;
        11  the rank files are accepted and the merged file is missing, empty or not readable yet;
        20  a file is there and is refused. One line on stderr says which file and why
            (``Invalid FPM benchmark result <path>: <reason>``). Nothing is written to stdout.

    What is checked, in this order. Each rank file: not a symlink; version 4, complete and valid; a result
    by ``validate_result``; a rank file whose path is the one ``result_paths`` gives for its request and its
    place, where a request that leaves ``run.output_path`` out names the default path; the phases of the
    gate's mode; every point measured and none skipped; step records of its own rank alone. The rank files
    together: one run, by ``validate_rank_set``; a rank file that differs from the first one is reported
    against its own path. The merged file, at the path ``result_paths`` gives: complete and valid, and bound
    to the rank files by ``validate_merged``, with the digest and the size of each rank file taken from the
    bytes that were just read. A file that is nested too deeply to be parsed, or deeper than
    ``MAX_RESULT_NESTING`` levels, is refused with status 20 as it is read, like any other file that is
    there and is not a result.

    What is left to the pod and to the host, which have the rules of the backend, the staged request and the
    plan: the capability table; the fact rules run again on the ``engine`` block; what the ``protocol``
    block must record for the request and the ``engine`` block (``BackendRules.protocol_refusal``); the
    rule set of the grid and its second run; the numbers of a step; ``engine.native``; which engine
    variables are in clear; the request echo and its digest against the staged request file; the cell, plan
    and attempt against the plan; the recorded engine command against the rendered one.
    ``run.measured_seconds`` is held here only to be at most ``run.elapsed_seconds``, as ``validate_result``
    holds it; how it sums over the points and the ranks is a rule of the backend's host check.
    """
    paths = [pathlib.Path(raw_path) for raw_path in rank_paths]
    if not paths:
        raise ValueError("check_results needs at least one rank file")
    payloads = []
    files = []
    named: dict[str, Any] = {}
    try:
        for offset, path in enumerate(paths):
            value, data = _read_result_file(path, CHECK_RANK_PENDING)
            if (
                value.get("schema_version") != RESULT_SCHEMA_VERSION
                or value.get("status") != STATUS_COMPLETE
                or value.get("valid") is not True
            ):
                _invalid(
                    path,
                    f"schema_version={value.get('schema_version')!r} "
                    f"status={value.get('status')!r} "
                    f"valid={value.get('valid')!r} errors={value.get('errors')!r}",
                )
            try:
                validate_result(value)
            except ValueError as error:
                _invalid(path, str(error))
            if value["artifact_type"] != ARTIFACT_RANK:
                _invalid(path, f"artifact type {value['artifact_type']!r} is not {ARTIFACT_RANK!r}")
            actual_mode = _mode_of(value)
            if actual_mode != expected_mode:
                _invalid(path, f"benchmark mode {actual_mode!r} != {expected_mode!r}")
            coverage = value["coverage"]
            if coverage["skipped_points"] != 0:
                _invalid(path, f"invalid coverage {coverage!r}")
            expected_rank = start_rank + offset
            rank = value["engine"]["layout"]["dp_rank"]
            if rank != expected_rank:
                _invalid(path, f"FPM dp_ranks [{rank}] != [{expected_rank}]")
            # The request as read: an echo that leaves the output path out names the default path.
            output_path = read_request(value["request"])["run"]["output_path"]
            named = result_paths(output_path, len(paths), start_rank)
            if str(path) != str(pathlib.Path(named["rank_paths"][offset])):
                _invalid(path, f"the request names {named['rank_paths'][offset]!r} as the file of rank {expected_rank}")
            payloads.append(value)
            files.append(file_entry(path.name, data))
        try:
            validate_rank_set(payloads)
        except ValueError as error:
            _invalid(_named_rank_path(paths, str(error)), f"local rank results do not agree: {error}")

        # The rank files are written before the merged file, so from here a missing file means that the
        # producer is still finalizing: the gate gives that its own deadline.
        merged_path = pathlib.Path(named["merged_path"])
        merged, _ = _read_result_file(merged_path, CHECK_MERGED_PENDING)
        if (
            merged.get("artifact_type") != ARTIFACT_MERGED
            or merged.get("schema_version") != RESULT_SCHEMA_VERSION
            or merged.get("status") != STATUS_COMPLETE
            or merged.get("valid") is not True
        ):
            _invalid(merged_path, "merged result is not complete and valid with the expected schema")
        try:
            validate_merged(merged, payloads, files)
        except ValueError as error:
            _invalid(merged_path, str(error))
    except _Verdict as verdict:
        return verdict.status
    return CHECK_ACCEPTED


def main(argv: Any = None) -> int:
    """``check-results <first rank> <mode> <versions> <rank file>...``: the arguments of the gate's own check."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    usage = "usage: selfbench_contract.py check-results <first rank> <mode> <versions> <rank file>..."
    if len(arguments) < 5 or arguments[0] != "check-results":
        print(usage, file=sys.stderr)
        return _USAGE_STATUS
    try:
        start_rank = int(arguments[1])
        versions = {int(value) for value in arguments[3].split(",")}
    except ValueError:
        print(usage, file=sys.stderr)
        return _USAGE_STATUS
    if versions != {RESULT_SCHEMA_VERSION}:
        # The gate calls this check for cells that declare version 4 alone. Any other list belongs to the
        # gate's own check, and answering it here would accept or refuse files by the wrong rules.
        print(f"check-results reads result version {RESULT_SCHEMA_VERSION} only, got {arguments[3]!r}", file=sys.stderr)
        return _USAGE_STATUS
    return check_results(start_rank, arguments[2], arguments[4:])


if __name__ == "__main__":
    sys.exit(main())
