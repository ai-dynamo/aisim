# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The expected result envelope follows ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/instrumented_scheduler.py and worker_factory.py at
# b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""The key map from a vLLM result file of version 2 or 3 to the shared result, held on built payloads.

A vLLM run writes one result file per rank. ``KEY_MAP`` says, key by key, where each key of such a file goes
in a result of ``runtime/selfbench_contract.py`` (schema version 4): one row per key, with a place in the
result, a named drop with its reason, or a listed gap. The table is written to be read as the description of
a vLLM adapter. ``ALSO`` lists the further places of the keys that have more than one. ``convert_result`` is
the short code that applies the rows, and ``contract.validate_result`` is asked whether the document it makes
is a result.

What the tests show. Every key of a rank file of version 2 or 3, in the shapes this file builds, has exactly
one row. The document made of the places of those rows, of the required fields that are bound because no
result file holds them (``BOUND_FIELDS``) and of the constants named in ``NOT_IN_A_RESULT_FILE`` is accepted
by the shared validator, without rules and with the stand-in rules below. A source that contradicts a row
that is held or the check of a row that is carried, or that carries a word outside a word table, is refused
with the name of its key.

What they do not show. That a vLLM producer can fill ``environment``, ``checks``, ``files``, ``engine.argv``,
``engine.host``, ``grid.inputs``, ``grid.excluded``, ``protocol.warmup.prompt_tokens``, or the samples of a
file that holds kept values only: those are stated constants here, and so is the sentence ``PARTIAL_ERROR``
that ``errors`` holds for a partial file. The validator does not hold ``protocol.prefill`` and
``protocol.decode`` against the step records for rules whose step numbers are None, so one test of this file
does. A key below a row of kind NATIVE or FIELD whose pattern ends in ``.*`` is carried, and looked at only
by a check of ``_CHECKS``, a key below the one such row of kind GAP is lost with its record, and a key below
a row of kind AS has the rows of the pattern that the row names; the patterns of those rows are pinned in a
test. ``NO_PLACE`` lists states of a source file that the result has no place for, each with the refusal it
meets; the list is not complete. The producer's two words for dataset text, ``sharegpt`` and
``sharegpt_chain``, are one content source here, so the echo and the result of a file do not say which
construction of the prompts the run used (``DATASET_WORDS_WITH_ONE_SOURCE``). A decode record that says its
time is the median of one pass is not built. A
request field with a default that no file states, three of the option keys among them, is what the caller
binds, and nothing holds it against the file. A failed file without an ``engine`` block gives a result
without one, and the keys whose place is inside that block (the ranks, the limits, everything under
``engine.native``) are then in no place. ``grid.inputs`` is the empty mapping: a result holds there what the
grid function of a backend's rules received, and no such function is here, so the smallest number of usable
KV blocks over the ranks, which the producer computes, stands under ``engine.native.capacity`` alone.

The names are this file's own. ``dynamo.vllm`` as the name of the producer and of the grid rules, the rules
version 1, the reason ``vllm:abort``, the method ``vllm:kept_value_only``, the word ``unknown`` for the
producer version of a file without ``engine`` or with a null version, every key under
``engine.options.vllm`` and every place under ``engine.native`` are chosen here. Nothing in this file says
what a vLLM producer or its rules module must call them. ``StandInRules`` exists so that the validator runs
its path with rules; it defines nothing of vLLM's rules.

The request echo. A file states some request fields, and the rows whose place starts with ``request.`` carry
them. ``request_from_result`` makes the request that states each of them as the file does: the most definite
request that gives the file. For the six fields of ``OPEN_FIELDS`` a file states what the producer resolved,
so a request that leaves one of them open gives the same file: the converter takes the pair, the result
holds the request as it was given, and the value of the file stands at the resolved place of the result or
under ``engine.native``. ``state.decode_context`` and ``measurement.clock`` cannot be left open: for them the
file holds the word that was asked (``kvwarm.enabled`` is the switch as the cell set it, and
``gpu_timing.requested`` the word that was asked), so ``auto`` in the request must meet ``auto`` in the file
like any stated word. A request that states another value than the file is refused. ``state.prefill_prefix``
of the echo is ``real`` or ``synthetic``, as the producer resolved its switch, and ``state.decode_context``
is ``auto`` for a warm-up that was switched on, which computes the context of a point where it can and
fabricates it otherwise, and ``synthetic`` for one that was switched off. A file without the evidence blocks
states fewer fields, and the echo then keeps the default of ``content.source``, ``content.seed`` and
``state.prefill_prefix`` and has no ``engine.options.vllm.content_pool_tag``. A file without ``gpu_timing``
keeps the default of ``measurement.clock``. A prefill file has no ``kvwarm`` block: its echo keeps the
default of ``state.decode_context`` and ``measurement.decode_repeats`` and has no
``engine.options.vllm.repeat_threshold_tokens``. A file of one rank has no
``engine.options.vllm.sync_port_base``. ``measurement.on_point_failure`` is ``skip`` for a grid that the
producer generated, where it goes on after a point it could not measure, and ``stop`` for the points of a
manifest, where it aborts the run at such a point. The two words say what the producer does at such a point.
They do not say that a collection takes a result with a skipped point: the reader of vLLM result files
rejects a rank file that holds one (``collector/fpm_forward/native_artifact.py``,
``validate_native_collection``), and this file does not settle whether such a result is published.

``protocol.decode`` has three readings. A file without a decode row gives the numbers of the producer's
policy word (``POLICY_NUMBERS``). A file without raw passes gives one step, the restated kept value, with
the method of its records. A file with raw passes gives the passes of its records and their method. The
echo's ``measurement.decode_repeats`` is the number of the ``kvwarm`` block in all three.

The GPU clock. The places of ``gpu_timing``, ``gpu_timing_diagnostics``, ``gpu_time`` and
``benchmark_sample.gpu_timing`` in a source file, and the words of ``gpu_timing.requested`` and
``gpu_timing.status``, are those of the vLLM launcher of the draft pull request ai-dynamo/aisim#1303 as read
on 2026-12-13. The producer source that the header of this file cites does not hold them, and no file with
those keys was held against this table: the values of the built payloads are made up, and so are the keys
inside ``gpu_timing_diagnostics`` and ``benchmark_sample.gpu_timing``.

Every payload in this file is built by the file, and every value in it is FAKE: no recorded engine output is
held in the repository. The tables of this file were held against the result files and the cell files of a
vLLM collection of 19 November 2026 by a check outside CI, last on 2026-12-20.
Among other things, the files of that collection hold no evidence block, no warm-up ledger, no power block,
no skipped point, no uneven split and no GPU clock; the rows for those keys were met by built payloads only.

The test of the request uses ``OPTION_KEYS``, ``OPTIONS_TABLE``, ``CONTENT_WORDS``, ``CLOCK_WORDS`` and
``PHASE_WORDS`` of this file. The other functions and tables without a leading underscore (the tables of the
key map, the converter, the builders of the payloads) are used by the check outside CI.
"""

from __future__ import annotations

import copy
import itertools
import pathlib
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest
from collector.fpm_forward.runtime import selfbench_contract as contract

pytestmark = pytest.mark.unit

BACKEND = "vllm"
PRODUCER_NAME = GRID_RULES_NAME = "dynamo.vllm"
GRID_RULES_VERSION = 1
ABORT_REASON = "vllm:abort"
KEPT_VALUE_ONLY = "vllm:kept_value_only"
UNKNOWN_VERSION = "unknown"
# What ``errors`` holds for a partial file: a sentence of this file, which no source file holds.
PARTIAL_ERROR = "the time budget ended the run before every point was measured"

# ---------------------------------------------------------------------------------------------------------------
# Key names
# ---------------------------------------------------------------------------------------------------------------

# The keys of the power block of a step record of version 3 (native_artifact.py, ``_POWER_KEYS``).
POWER_KEYS = (
    "status",
    "unavailable_reason",
    "gpu_energy",
    "window_s",
    "window_iterations",
    "kv_drift_tokens",
    "step_wall_times_s",
)
COUNTER_KEYS = contract.SCHEDULED_REQUEST_KEYS
VARIANCE_KEYS = ("var_prefill_length", "var_decode_kv_tokens")
SCHEDULED_KEYS = (
    "num_prefill_requests",
    "sum_prefill_tokens",
    "var_prefill_length",
    "sum_prefill_kv_tokens",
    "num_decode_requests",
    "sum_decode_kv_tokens",
    "var_decode_kv_tokens",
)
QUEUED_KEYS = (
    "num_prefill_requests",
    "sum_prefill_tokens",
    "var_prefill_length",
    "num_decode_requests",
    "sum_decode_kv_tokens",
    "var_decode_kv_tokens",
)
# The keys of a step record that every raw pass under ``benchmark_measurement.raw_fpms`` carries again. A key
# of a raw pass outside this tuple and outside the rows of its sample has no row.
STEP_RECORD_KEYS = (
    "version",
    "worker_id",
    "dp_rank",
    "counter_id",
    *(f"scheduled_requests.{key}" for key in SCHEDULED_KEYS),
    *(f"queued_requests.{key}" for key in QUEUED_KEYS),
)
WARMUP_RECORD_KEYS = (
    "kind",
    "forward_index_start",
    "forward_index_end",
    "completed_points_before",
    "status",
    "observed_forward_count",
)
LIMIT_KEYS = ("max_num_batched_tokens", "max_num_seqs", "context_length", "max_kv_tokens", "kv_block_tokens")

# ---------------------------------------------------------------------------------------------------------------
# Engine options and words: shared with the test of the request
# ---------------------------------------------------------------------------------------------------------------

# The keys of ``engine.options.vllm`` that a request made from a vLLM file or a vLLM cell holds.
OPTION_KEYS = (
    "async_scheduling",
    "content_pool_tag",
    "cudagraph_mode",
    "recurrent_state",
    "repeat_threshold_tokens",
    "scheduler_cls",
    "sync_port_base",
    "trust_remote_code",
    "worker_cls",
)
# The capability table of the stand-in rules: the option keys, and no rule on any other field.
OPTIONS_TABLE = {
    "backend": BACKEND,
    "fields": {"engine.options": {"keys": {BACKEND: {"keys": {key: {} for key in OPTION_KEYS}}}}},
    "features": {},
}
# The producer's word for the content of its prompts, and the content source of the request.
CONTENT_WORDS = {"random": "seeded_token_ids", "sharegpt": "dataset_text", "sharegpt_chain": "dataset_text"}
# A gap of the map. The two dataset words name two constructions of the prompts: for ``sharegpt`` the producer
# takes a window from a flat pool of the tokens of the dataset, and for ``sharegpt_chain`` it builds a chain of
# conversations (the producer source that the header of this file cites, instrumented_scheduler.py). Both are
# ``dataset_text`` in a request, and neither a field of a request nor a key of ``engine.options.vllm`` holds
# the word. A request made from a file or from a cell therefore does not say which of the two a run sent,
# and with one dataset and one seed the two can send different prompts, which the times of a model with
# expert layers depend on. A vLLM adapter needs a place for the word, such as a key of
# ``engine.options.vllm`` that is carried and held on conversion as ``content_pool_tag`` is, before a request
# says enough to repeat such a run. One test of this file pins the gap.
DATASET_WORDS_WITH_ONE_SOURCE = ("sharegpt", "sharegpt_chain")

# ---------------------------------------------------------------------------------------------------------------
# Word tables of the result side
# ---------------------------------------------------------------------------------------------------------------

# ``kv_seed_regime`` of a row, and the state of the row. ``legacy`` is the word of a decode row of a run whose
# warm-up was switched off: its context was not computed. A regime word outside the table names no state,
# unless it starts with ``GATE_REJECTED_PREFIX``.
STATE_WORDS = {
    "not_applicable": "not_applicable",
    "real_prefix": "real",
    "fake_prefix": "synthetic",
    "real_kv": "real",
    "fake_fallback": "synthetic",
    "real_attention_kv_random_kda": "real",
    "fake_attention_kv_random_kda": "synthetic",
    "legacy": "synthetic",
}
# A regime word that starts so is that of a decode row of a run whose warm-up the producer's gate rejected; the
# rest of the word is the gate's reason, which ``kvwarm.skip_reason`` holds too. The state is ``synthetic``.
GATE_REJECTED_PREFIX = "skip:"
# The regime word of a decode point that never reached injection: the warm-up was switched on, its gate did not
# reject it, and the point carries neither stamp. The word names no state. A skipped point that carries it has
# neither ``state`` nor ``state_method``, which the result lets a skipped point leave out
# (``selfbench_contract.validate_result``). A measured row that carries it is refused.
NO_STATE_WORD = "unstamped"
# ``benchmark_measurement.estimate.method``, and the estimate method of the result.
METHOD_WORDS = {"single_step": "single_sample", "last_step": "single_sample", "adjacent_upper_median": "upper_median"}
# The producer's reason for a skipped point, and the shared reason. Any other word stays the backend's own.
SKIP_REASONS = {
    "measured_batch_size_mismatch": "measured_batch_size_mismatch",
    "measured_prefill_tokens_mismatch": "measured_prefill_tokens_mismatch",
    "measured_kv_read_mismatch": "measured_kv_read_mismatch",
    "measured_decode_context_mismatch": "measured_decode_context_mismatch",
    "no_fpm_before_deadline": "no_step_record_before_deadline",
    "fake_prefix_cache_validation_failed": "cached_state_validation_failed",
    "real_seed_cache_validation_failed": "cached_state_validation_failed",
}
PROMPT_MODE_WORDS = {"salted_random": "seeded_token_ids"}
CLOCK_WORDS = {"auto": "auto", "cuda-event": "gpu", "host": "host"}
GRAPH_RESOLUTION_WORDS = {"pre_resolution": "configured"}
PHASE_WORDS = {"prefill": ["prefill"], "decode": ["decode"], "agg": ["prefill", "decode"]}
# The one word of ``measurement_policy`` for each phase, and what it says where a file has no record of the phase.
# The two words are held by the rows of ``measurement_policy``, so they are no word table of ``WORD_TABLES``.
POLICY_WORDS = {"prefill": "single_step", "decode": "steady_state_second_step"}
POLICY_NUMBERS = {
    "prefill": {"samples": 1, "basis": None},
    "decode": {"raw_steps": 2, "kept_steps": [1], "reduction": "single_sample", "basis": None},
}
WORD_TABLES = (
    "STATE_WORDS",
    "METHOD_WORDS",
    "CONTENT_WORDS",
    "PROMPT_MODE_WORDS",
    "CLOCK_WORDS",
    "GRAPH_RESOLUTION_WORDS",
    "PHASE_WORDS",
)
# ``measurement.on_point_failure`` of a request, by the source of its points: the producer goes on after a point
# of a grid it generated that it could not measure, and aborts the run at such a point of a manifest.
ON_POINT_FAILURE_WORDS = {contract.POINTS_GENERATED: "skip", contract.POINTS_MANIFEST: "stop"}

# ---------------------------------------------------------------------------------------------------------------
# The key map
# ---------------------------------------------------------------------------------------------------------------

# The kinds of a row.
#   FIELD   the target is a key path of the result (``request.`` is the echo). The note starts with ``same``
#           (the value is carried unchanged), ``translated`` (through the rule of ``_RULES``) or ``held`` (the
#           value is not carried: the source is refused unless the check of ``_HELD`` passes). A row that
#           is carried may have a check too (``_CHECKS``).
#   NATIVE  the target is the place under ``engine.native``: ``engine.native.`` and the source path without a
#           leading ``engine.``. A row whose pattern ends in ``.*`` carries the leaves below it that have no
#           row of their own.
#   DROP    no target; the note is the reason.
#   GAP     the key has no place. The target is a place it could get, the note says what is lost.
#   AS      the keys below the pattern are those of the target pattern and have its rows.
FIELD, NATIVE, DROP, GAP, AS = "field", "native", "drop", "gap", "as"

_POINT = "results[].point"
_RECORD = "results[].fpms[]"
_EVIDENCE = f"{_RECORD}.benchmark_measurement"
_RAW = f"{_EVIDENCE}.raw_fpms[]"
_SAMPLE = f"{_RECORD}.samples[]"
_WARMUP = "warmup_evidence.records[]"
_CAPS = "request.workload.points.caps"
_OPTIONS = f"request.engine.options.{BACKEND}"
_POINT_EVIDENCE = "engine.native.point_evidence"

# (source pattern, kind, target, note). A pattern is a key path of a rank file: keys joined by ".", a list
# level written "[]". A pattern that ends in ".*" stands for every key below it.
KEY_MAP: tuple[tuple[str, str, str | None, str], ...] = (
    # The envelope
    ("schema_version", FIELD, "schema_version", "translated: 2 and 3 give the version of the result schema"),
    ("artifact_type", FIELD, "artifact_type", "same"),
    ("status", FIELD, "status", "same"),
    ("stop_reason", FIELD, "stop_reason", "same"),
    ("valid", FIELD, "valid", "translated: true exactly when the status is complete"),
    ("usable", DROP, None, "the status and the skipped points say it"),
    ("timing_valid", DROP, None, "true in every file that converts: a file that says false is refused"),
    ("error", FIELD, "error", "translated: null stays null; a text is the detail of the reason vllm:abort"),
    ("run_id", FIELD, "run.run_id", "same"),
    ("grid_digest", FIELD, "grid.digest", "same: a null digest leaves the grid block out"),
    ("missing_phases", FIELD, "grid.missing_phases", "same"),
    ("timing.started_at", FIELD, "run.started_at", "same"),
    ("timing.completed_at", FIELD, "run.completed_at", "same"),
    ("timing.benchmark_elapsed_seconds", FIELD, "run.elapsed_seconds", "same"),
    ("timing.measured_iteration_seconds", FIELD, "run.measured_seconds", "same"),
    (
        "timing.measured_gpu_iteration_seconds",
        NATIVE,
        "engine.native.timing.measured_gpu_iteration_seconds",
        "the number beside timing.measured_iteration_seconds for the GPU clock, in a file whose GPU clock is complete",
    ),
    ("dp.rank", FIELD, "engine.layout.dp_rank", "same"),
    ("dp.size", FIELD, "engine.layout.dp_size", "same"),
    ("coverage.*", FIELD, "coverage", "same"),
    ("results", FIELD, "results", "same: the empty list of a file without a measured point"),
    ("iteration_groups", FIELD, "iteration_groups", "same: the empty list of a file without a measured point"),
    ("skipped_points", FIELD, "skipped_points", "same: the empty list of a file without a skipped point"),
    ("skipped_points[].point.*", AS, _POINT, "a skipped point is a point"),
    (
        "skipped_points[].kv_seed_regime",
        FIELD,
        "skipped_points[].state",
        "translated: STATE_WORDS, synthetic for a word that starts with GATE_REJECTED_PREFIX, no key for NO_STATE_WORD",
    ),
    ("skipped_points[].reason", FIELD, "skipped_points[].reason", "translated: SKIP_REASONS, else vllm: and the word"),
    # The configuration of the run, which is the request echo
    ("config.mode", FIELD, "request.workload.phases", "translated: PHASE_WORDS"),
    (
        "config.randomize_kda_state",
        FIELD,
        f"{_OPTIONS}.recurrent_state",
        "translated: true gives random, false leaves the key out; both switches at once are refused",
    ),
    (
        "config.hybrid_live_state",
        FIELD,
        f"{_OPTIONS}.recurrent_state",
        "translated: true gives hybrid_live, false leaves the key out; both switches at once are refused",
    ),
    ("config.warmup_iterations", FIELD, "request.measurement.warmup_iterations", "same"),
    (
        "config.output_path",
        FIELD,
        "request.run.output_path",
        "translated: the path of rank 0, which is the path of the file without its _dp<rank> ending",
    ),
    (
        "config.timeout",
        FIELD,
        "request.run.time_budget_seconds",
        "same: the number; the producer counts it from the first step of the run",
    ),
    ("config.prefill_max_new_token_samples", FIELD, f"{_CAPS}.prefill_new_token_samples", "same"),
    ("config.prefill_max_kv_read_token_samples", FIELD, f"{_CAPS}.prefill_cached_token_samples", "same"),
    ("config.prefix_max_batch_size_samples", FIELD, f"{_CAPS}.prefill_batch_size_samples", "same"),
    ("config.decode_max_kv_read_token_samples", FIELD, f"{_CAPS}.decode_context_token_samples", "same"),
    ("config.decode_max_batch_size_samples", FIELD, f"{_CAPS}.decode_batch_size_samples", "same"),
    ("config.max_batch_size", FIELD, f"{_CAPS}.decode_max_batch_size", "same"),
    ("config.collect_imbalanced", FIELD, "request.workload.imbalanced", "same"),
    ("config.power_window_s", FIELD, "request.measurement.power_window_seconds", "same: a key of version 3"),
    # The limits
    ("capacity.common.max_num_scheduled_tokens", FIELD, "engine.limits.max_num_batched_tokens", "same"),
    ("capacity.common.max_num_running_reqs", FIELD, "engine.limits.max_num_seqs", "same"),
    ("capacity.common.max_model_len", FIELD, "engine.limits.context_length", "same"),
    ("limits.block_size", FIELD, "engine.limits.kv_block_tokens", "same"),
    ("limits.num_gpu_blocks", FIELD, "engine.limits.max_kv_tokens", "translated: the blocks times limits.block_size"),
    (
        "limits.*",
        NATIVE,
        "engine.native.limits",
        "the rank's own three limits, none of them below the one all ranks agreed on, and its two batch size limits",
    ),
    (
        "capacity.*",
        NATIVE,
        "engine.native.capacity",
        "what the ranks agreed on besides the three limits: free blocks, a digest, a verdict; a null block stays null",
    ),
    # The graphs
    ("cudagraph.prefill_capture_sizes", FIELD, "engine.graphs.prefill_token_sizes", "same"),
    ("cudagraph.decode_capture_sizes", FIELD, "engine.graphs.decode_batch_sizes", "same"),
    (
        "cudagraph.*",
        NATIVE,
        "engine.native.cudagraph",
        "the graph mode of the engine and of each phase, the largest capture size, the configured sizes",
    ),
    ("engine.graph.resolution", FIELD, "engine.graphs.resolution", "translated: GRAPH_RESOLUTION_WORDS"),
    ("engine.graph.*", NATIVE, "engine.native.graph", "the configured graph mode and sizes a second time"),
    # The engine
    ("engine.versions.vllm", FIELD, "engine.version", "same"),
    ("engine.versions.vllm_build_commit", FIELD, "engine.build", "same"),
    ("engine.versions.dynamo", FIELD, "producer.version", "translated: a null version gives the word unknown"),
    ("engine.versions.python", NATIVE, "engine.native.versions.python", "the version of the interpreter"),
    ("engine.model.model", FIELD, "engine.model.path", "same"),
    ("engine.model.architectures", FIELD, "engine.model.architectures", "same"),
    ("engine.model.dtype", FIELD, "engine.model.dtype", "same"),
    ("engine.model.model_type", NATIVE, "engine.native.model.model_type", "the model type of the checkpoint"),
    ("engine.kv_cache.cache_dtype", FIELD, "engine.kv_cache.dtype", "same"),
    ("engine.kv_cache.enable_prefix_caching", FIELD, "engine.kv_cache.prefix_cache", "same"),
    (
        "engine.kv_cache.groups[].dtype",
        FIELD,
        "engine.kv_cache.stored_dtype",
        "translated: the one dtype of all groups; groups of different dtypes are refused",
    ),
    (
        "engine.kv_cache.block_size",
        DROP,
        None,
        "the block size a second time: limits.block_size is the one carried, and the two are not compared",
    ),
    ("engine.kv_cache.*", NATIVE, "engine.native.kv_cache", "the cache groups without their dtype, and the layout"),
    ("engine.parallel.tensor_parallel_size", FIELD, "engine.layout.tp", "same"),
    ("engine.parallel.pipeline_parallel_size", FIELD, "engine.layout.pp", "same"),
    ("engine.parallel.data_parallel_size", FIELD, "engine.layout.dp", "same"),
    # The ``cp`` of a cell is the decode size, and the prefill size of every vLLM cell is 1
    # (collector/fpm_forward/execution_evidence.py ``_inspect_config``, the expected ``parallel_config``). The
    # prefill size is carried under engine.native.parallel, and a check of ``_CHECKS`` holds it at 1.
    ("engine.parallel.decode_context_parallel_size", FIELD, "engine.layout.cp", "same"),
    ("engine.parallel.data_parallel_rank", FIELD, "engine.layout.dp_rank", "held: equal to dp.rank"),
    (
        "engine.parallel.enable_expert_parallel",
        FIELD,
        "engine.layout.moe_ep",
        "held: true exactly when moe_ep of the echo is above 1",
    ),
    (
        "engine.parallel.*",
        NATIVE,
        "engine.native.parallel",
        "the prefill context size, which is 1, the load balancing of the experts and the all-to-all backend",
    ),
    (
        "engine.attention.*",
        NATIVE,
        "engine.native.attention",
        "the attention backends as requested; the resolved ones are null in a rank file",
    ),
    ("engine.quantization.*", NATIVE, "engine.native.quantization", "the quantization of the checkpoint"),
    ("engine.scheduler.*", NATIVE, "engine.native.scheduler", "the configuration of the engine's scheduler"),
    ("engine.speculative", NATIVE, "engine.native.speculative", "null where the run has no draft model"),
    ("engine.speculative.*", NATIVE, "engine.native.speculative", "the draft model of a prefill run"),
    ("engine.resolved", NATIVE, "engine.native.resolved", "null in a rank file"),
    ("engine.resolved.*", NATIVE, "engine.native.resolved", "the answer of one worker, where a file holds it"),
    ("engine.resolution", NATIVE, "engine.native.resolution", "the word for the state of the worker probe"),
    (
        "engine.capture_error",
        NATIVE,
        "engine.native.capture_error",
        "the text of a failure while the block was read; a file whose block lacks a sub-block the rows read is refused",
    ),
    ("recurrent_state.*", NATIVE, "engine.native.recurrent_state", "how the recurrent state of a model was filled"),
    ("synchronization.enabled", FIELD, "protocol.ranks.alignment", "translated: true gives barrier, false null"),
    (
        "synchronization.port",
        FIELD,
        f"{_OPTIONS}.sync_port_base",
        "translated: the port less dp.size; the null port of one rank leaves the key out",
    ),
    ("synchronization.*", NATIVE, "engine.native.synchronization", "the rank that coordinates the others"),
    # The protocol
    (
        "measurement_policy.prefill",
        FIELD,
        "protocol.prefill",
        "held: the word of POLICY_WORDS; the block is written from the step records",
    ),
    (
        "measurement_policy.decode",
        FIELD,
        "protocol.decode",
        "held: the word of POLICY_WORDS; the block is written from the step records",
    ),
    (
        "synthetic_prompts.mode",
        FIELD,
        "protocol.content.source",
        "translated: PROMPT_MODE_WORDS; measurement_protocol.synthetic_content decides where a file has it",
    ),
    ("synthetic_prompts.vocab_size", FIELD, "protocol.content.token_range", "translated: {vocab_size: the number}"),
    ("measurement_protocol.content_seed", FIELD, "request.content.seed", "same"),
    ("measurement_protocol.content_identity", FIELD, "protocol.content.identity", "same"),
    ("measurement_protocol.synthetic_content", FIELD, "request.content.source", "translated: CONTENT_WORDS"),
    ("measurement_protocol.synthetic_pool_tag", FIELD, f"{_OPTIONS}.content_pool_tag", "same"),
    (
        "measurement_protocol.preparation.prefill_real_seed",
        FIELD,
        "request.state.prefill_prefix",
        "translated: the switch as the producer resolved it; true gives real, false synthetic",
    ),
    (
        "measurement_protocol.*",
        NATIVE,
        "engine.native.measurement_protocol",
        "the producer's statement of its protocol: constants, and the switches of the preparation",
    ),
    ("warmup_evidence.status", FIELD, "warmup_evidence.status", "same"),
    ("warmup_evidence.records", FIELD, "warmup_evidence.records", "same: the empty list of a ledger without a record"),
    *((f"{_WARMUP}.{key}", FIELD, f"{_WARMUP}.{key}", "same") for key in WARMUP_RECORD_KEYS),
    *(
        (f"{_WARMUP}.validation.{key}", FIELD, f"{_WARMUP}.validation.{key}", "same")
        for key in ("status", "reason", "scope", "failed_dp_rank")
    ),
    *(
        (f"{_WARMUP}.{end}_scheduled_requests{key}", FIELD, f"{_WARMUP}.{end}_scheduled_requests{key}", "same")
        for end in ("first", "last")
        for key in ("", *(f".{name}" for name in SCHEDULED_KEYS))
    ),
    (f"{_WARMUP}.requested_shape.prompt_lengths", FIELD, f"{_WARMUP}.requested_shape.prompt_lengths", "same"),
    (f"{_WARMUP}.requested_shape.max_tokens", FIELD, f"{_WARMUP}.requested_shape.max_tokens", "same"),
    (f"{_WARMUP}.requested_shape.point.*", AS, _POINT, "the point a prefix was prepared for is a point"),
    (f"{_WARMUP}.requested_shape.*", AS, _POINT, "the shape of a discarded replica is a point"),
    ("kvwarm.enabled", FIELD, "request.state.decode_context", "translated: true gives auto, false synthetic"),
    (
        "kvwarm.warm_eligible",
        FIELD,
        "protocol.state.decode_context.resolved",
        "held: a file whose verdict is not true has no row with a real context; the rows give the resolved word",
    ),
    ("kvwarm.skip_reason", FIELD, "protocol.state.decode_context.reason", "same"),
    ("kvwarm.dataset", FIELD, "protocol.content.dataset", "same: the null of a file without a dataset"),
    *(
        (f"kvwarm.dataset.{key}", FIELD, f"protocol.content.dataset.{key}", "same")
        for key in ("path", "sha256", "collection_pool", "conversations")
    ),
    *(
        (f"kvwarm.{key}", DROP, None, "a count that the states of the rows give")
        for key in ("points_real_kv", "points_fake_fallback", "points_gate_skipped")
    ),
    ("kvwarm.giant_kv_threshold", FIELD, f"{_OPTIONS}.repeat_threshold_tokens", "same"),
    ("kvwarm.giant_kv_repeats", FIELD, "request.measurement.decode_repeats", "same"),
    ("kvwarm.*", NATIVE, "engine.native.kvwarm", "the stages of the real context, and what else the block holds"),
    ("gpu_timing.requested", FIELD, "request.measurement.clock", "translated: CLOCK_WORDS"),
    ("gpu_timing.status", FIELD, "protocol.timing.status", "same"),
    ("gpu_timing.reason", FIELD, "protocol.timing.reason", "same"),
    *(
        (
            f"gpu_timing.{key}",
            NATIVE,
            f"engine.native.gpu_timing.{key}",
            "a word of the block beside the three keys with a place of their own; no table holds its words",
        )
        for key in ("source", "timing_scope", "clock", "span")
    ),
    ("gpu_timing_diagnostics", NATIVE, "engine.native.gpu_timing_diagnostics", "what the producer notes on the clock"),
    ("gpu_timing_diagnostics.*", NATIVE, "engine.native.gpu_timing_diagnostics", "the same, where it holds mappings"),
    # The rows: a point
    *(
        (f"{_POINT}.{key}", FIELD, f"{_POINT}.{key}", "same")
        for key in (
            "point_type",
            "benchmark_id",
            "batch_size",
            "total_prefill_tokens",
            "total_kv_read_tokens",
            "sample_reasons",
        )
    ),
    (f"{_POINT}.partition", FIELD, f"{_POINT}.partition", "translated: a null key is left out"),
    (f"{_POINT}.rows", FIELD, f"{_POINT}.rows", "translated: a null key is left out"),
    *(
        (f"{_POINT}.partition.{key}", FIELD, f"{_POINT}.partition.{key}", "same")
        for key in ("axis", "high_count", "fraction")
    ),
    *(
        (
            f"{_POINT}.{key}",
            DROP,
            None,
            "follows from engine.graphs and the graph mode of the phase under engine.native",
        )
        for key in ("expected_cudagraph_mode", "expected_capture_size", "padding_tokens")
    ),
    (
        "results[].kv_seed_regime",
        FIELD,
        "results[].state",
        "translated: STATE_WORDS, and synthetic for a word that starts with GATE_REJECTED_PREFIX",
    ),
    # The rows: a step record
    *(
        (f"{_RECORD}.{key}", FIELD, f"{_RECORD}.{key}", "same")
        for key in ("counter_id", "dp_rank", "wall_time", "gpu_time")
    ),
    *(
        (f"{_RECORD}.scheduled_requests.{key}", FIELD, f"{_RECORD}.scheduled_requests.{key}", "same")
        for key in COUNTER_KEYS
    ),
    *(
        (
            f"{_RECORD}.scheduled_requests.{key}",
            GAP,
            f"{_RECORD}.scheduled_requests.{key}",
            "zero for a point whose requests are equal; the variance of an uneven point is lost",
        )
        for key in VARIANCE_KEYS
    ),
    (f"{_RECORD}.version", DROP, None, "the version of the producer's record, a constant"),
    (f"{_RECORD}.worker_id", DROP, None, "an id of the producer's runtime; it is not the label a cell gives its run"),
    *(
        (f"{_RECORD}.queued_requests.{key}", DROP, None, "the waiting queue at the pass, which is no part of the point")
        for key in QUEUED_KEYS
    ),
    *((f"{_RECORD}.power.{key}", FIELD, f"{_RECORD}.power.{key}", "same") for key in POWER_KEYS),
    *(
        (f"{_RECORD}.power.gpu_energy[].{key}", FIELD, f"{_RECORD}.power.gpu_energy[].{key}", "same")
        for key in ("gpu_uuid", "energy_wms")
    ),
    (
        f"{_RECORD}.kvwarm_giant_median_of",
        GAP,
        f"{_RECORD}.estimate.kept_passes",
        "how many passes the kept time is the median of; lost where the file holds no raw pass (read for the method)",
    ),
    (
        f"{_RECORD}.kvwarm_steady_sample",
        FIELD,
        f"{_RECORD}.estimate.sample_indices",
        "held: true wherever a record carries it; the kept time of a decode point is that of a steady pass",
    ),
    # The rows: the evidence of a step record
    (f"{_EVIDENCE}.schema_version", DROP, None, "the version of the evidence block, a constant"),
    (f"{_EVIDENCE}.dp_rank", DROP, None, "the rank a second time; not compared with that of the record"),
    (f"{_EVIDENCE}.preparation.grid_digest", DROP, None, "the digest of the grid a second time; not compared"),
    (
        f"{_EVIDENCE}.preparation.kv_seed_regime",
        DROP,
        None,
        "the regime of the row a second time; not compared with that of the row",
    ),
    (f"{_EVIDENCE}.point_key", DROP, None, "a digest of the six keys of the point, which the point gives"),
    (
        f"{_EVIDENCE}.expected_internal_samples",
        DROP,
        None,
        "the number of passes the producer set out to run for the record; the passes that ran are carried, "
        "and the two are not compared",
    ),
    *(
        (
            f"{_EVIDENCE}.{key}",
            GAP,
            _POINT_EVIDENCE,
            "the evidence of the prompts and the preparation of one point is lost",
        )
        for key in (
            "prompts.status",
            "prompts.sha256",
            "prompts.requests",
            "prompts.requests[].slot",
            "prompts.requests[].num_tokens",
            "prompts.requests[].sha256",
            "preparation.completed_points_before",
            "preparation.warmup_records_before",
        )
    ),
    (f"{_EVIDENCE}.estimate.method", FIELD, f"{_RECORD}.estimate.method", "translated: METHOD_WORDS"),
    (f"{_EVIDENCE}.estimate.raw_sample_indices", FIELD, f"{_RECORD}.estimate.sample_indices", "same"),
    (f"{_RAW}.wall_time", FIELD, f"{_SAMPLE}.wall_time", "same"),
    (f"{_RAW}.gpu_time", FIELD, f"{_SAMPLE}.gpu_time", "same"),
    (f"{_RAW}.benchmark_sample.sample_index", FIELD, f"{_SAMPLE}.index", "same"),
    (f"{_RAW}.benchmark_sample.timing.basis", FIELD, f"{_SAMPLE}.basis", "same"),
    (f"{_RAW}.benchmark_sample.timing.start_monotonic", FIELD, f"{_SAMPLE}.start", "same"),
    (f"{_RAW}.benchmark_sample.timing.end_monotonic", FIELD, f"{_SAMPLE}.end", "same"),
    (f"{_RAW}.benchmark_sample.cudagraph.runtime_mode", FIELD, f"{_SAMPLE}.graph", "same"),
    (
        f"{_RAW}.benchmark_sample.forward_index",
        GAP,
        f"{_SAMPLE}.forward_index",
        "the count of forward passes of the rank at the sample is lost",
    ),
    *(
        (
            f"{_RAW}.benchmark_sample.cudagraph.{key}",
            GAP,
            f"{_SAMPLE}.graph_{key}",
            "what the engine observed of the graph of the pass, besides its mode, is lost",
        )
        for key in ("status", "num_unpadded_tokens", "num_padded_tokens", "num_paddings")
    ),
    (
        f"{_RAW}.benchmark_sample.gpu_timing.*",
        GAP,
        f"{_SAMPLE}.gpu_timing",
        "the record of the GPU clock for one pass is lost whole; the keys inside it are not listed here",
    ),
    *(
        (
            f"{_RAW}.scheduled_requests.{key}",
            GAP,
            f"{_SAMPLE}.scheduled_requests.{key}",
            "the counters of one pass are lost: the step record keeps those of the first steady pass, the "
            "admission pass of a decode point read less than that and every later steady pass more",
        )
        for key in SCHEDULED_KEYS
    ),
    *(
        (
            f"{_RAW}.{key}",
            DROP,
            None,
            "a raw pass carries the keys of a step record again; not compared with those of the record",
        )
        for key in STEP_RECORD_KEYS
        if not key.startswith("scheduled_requests.")
    ),
    # The groups of the ranks
    ("iteration_groups[].point.*", AS, _POINT, "the point of a group is a point"),
    ("iteration_groups[].rank_results[].fpms[].*", AS, _RECORD, "the record of a rank in a group is a step record"),
    *(
        (f"iteration_groups[].{key}", FIELD, f"iteration_groups[].{key}", "same")
        for key in ("benchmark_id", "expected_dp_ranks", "complete", "wall_time", "gpu_time")
    ),
    ("iteration_groups[].rank_results[].dp_rank", FIELD, "iteration_groups[].rank_results[].dp_rank", "same"),
)

# (source key, target, note): the further places of a key that has more than one. The note is ``same`` or
# ``translated`` as in a row of kind FIELD.
ALSO: tuple[tuple[str, str, str], ...] = (
    ("engine.versions.vllm", "request.target.backend_version", "same"),
    # The next row is how this file pairs a file with the request it is converted under, and no rule of an adapter:
    # SGLang's rules hold ``target.model.path`` against nothing (runtime/sglbench_rules.py, above ``CAPABILITIES``).
    ("engine.model.model", "request.target.model.path", "same"),
    ("engine.kv_cache.cache_dtype", "request.engine.kv_cache_dtype", "same"),
    ("engine.kv_cache.cache_dtype", "engine.kv_cache.argument", "same"),
    ("engine.kv_cache.enable_prefix_caching", "request.engine.prefix_cache", "same"),
    ("engine.parallel.tensor_parallel_size", "request.target.layout.tp", "same"),
    ("engine.parallel.pipeline_parallel_size", "request.target.layout.pp", "same"),
    ("engine.parallel.data_parallel_size", "request.target.layout.dp", "same"),
    ("engine.parallel.decode_context_parallel_size", "request.target.layout.cp", "same"),
    ("config.warmup_iterations", "protocol.warmup.iterations", "same"),
    ("coverage.expected_points", "grid.expected_points", "same"),
    ("results[].kv_seed_regime", "results[].state_method", "translated: the regime word; null for not_applicable"),
    (
        "skipped_points[].kv_seed_regime",
        "skipped_points[].state_method",
        "translated: the regime word; null for not_applicable, no key for NO_STATE_WORD",
    ),
    ("skipped_points[].reason", "skipped_points[].detail", "same"),
    # The five keys whose request field a request can leave open (``OPEN_FIELDS``) and whose value has no
    # resolved place in the result: the producer's own key, under engine.native by the rule of a NATIVE row.
    # The switch of the real prefix is one of them because the resolved state of a kind is that of the rows,
    # and a file without a prefill row that reads a cached prefix has the switch all the same.
    ("synchronization.port", "engine.native.synchronization.port", "same"),
    ("measurement_protocol.synthetic_pool_tag", "engine.native.measurement_protocol.synthetic_pool_tag", "same"),
    (
        "measurement_protocol.preparation.prefill_real_seed",
        "engine.native.measurement_protocol.preparation.prefill_real_seed",
        "same",
    ),
    ("kvwarm.giant_kv_threshold", "engine.native.kvwarm.giant_kv_threshold", "same"),
    ("kvwarm.giant_kv_repeats", "engine.native.kvwarm.giant_kv_repeats", "same"),
)

# The six request fields that a request can leave open, and how it says so: the key of ``engine.options.vllm``
# is ``absent``, the field is ``null``, or the field holds the word ``auto``. The producer then resolves the
# field, and the file says what it resolved: the pair converts, the request stays as it was given, and the
# file's value stands at the resolved place of the result (``protocol.content.source``,
# ``protocol.state.prefill_prefix.resolved``, ``protocol.decode``) or at its place of ``ALSO`` under
# ``engine.native``. A request that states another value than the file in one of these fields, and in every
# other field a file states, is refused. ``state.decode_context`` and ``measurement.clock`` have the word
# ``auto`` too and cannot be left open: the file holds the word that was asked (``kvwarm.enabled`` is the
# switch as the cell set it, ``gpu_timing.requested`` the word that was asked), so ``auto`` in the request must
# meet ``auto`` in the file like any stated word.
OPEN_FIELDS = {
    f"engine.options.{BACKEND}.sync_port_base": "absent",
    f"engine.options.{BACKEND}.repeat_threshold_tokens": "absent",
    f"engine.options.{BACKEND}.content_pool_tag": "absent",
    "measurement.decode_repeats": "null",
    "content.source": "auto",
    "state.prefill_prefix": "auto",
}

# The patterns of the rows of kind GAP.
GAPS = (
    f"{_RECORD}.scheduled_requests.var_prefill_length",
    f"{_RECORD}.scheduled_requests.var_decode_kv_tokens",
    f"{_RECORD}.kvwarm_giant_median_of",
    f"{_EVIDENCE}.prompts.status",
    f"{_EVIDENCE}.prompts.sha256",
    f"{_EVIDENCE}.prompts.requests",
    f"{_EVIDENCE}.prompts.requests[].slot",
    f"{_EVIDENCE}.prompts.requests[].num_tokens",
    f"{_EVIDENCE}.prompts.requests[].sha256",
    f"{_EVIDENCE}.preparation.completed_points_before",
    f"{_EVIDENCE}.preparation.warmup_records_before",
    f"{_RAW}.benchmark_sample.forward_index",
    f"{_RAW}.benchmark_sample.cudagraph.status",
    f"{_RAW}.benchmark_sample.cudagraph.num_unpadded_tokens",
    f"{_RAW}.benchmark_sample.cudagraph.num_padded_tokens",
    f"{_RAW}.benchmark_sample.cudagraph.num_paddings",
    f"{_RAW}.benchmark_sample.gpu_timing.*",
    *(f"{_RAW}.scheduled_requests.{key}" for key in SCHEDULED_KEYS),
)

# The rows whose pattern ends in ".*", with their kind. A key below a NATIVE row of them is carried, and
# looked at only by a check of ``_CHECKS``, and so is one below the FIELD row. A key below the GAP row is lost
# with the record it is part of, and a key below an AS row has the rows of the pattern that the row names.
WILDCARD_ROWS = (
    ("coverage.*", FIELD),
    ("skipped_points[].point.*", AS),
    ("limits.*", NATIVE),
    ("capacity.*", NATIVE),
    ("cudagraph.*", NATIVE),
    ("engine.graph.*", NATIVE),
    ("engine.kv_cache.*", NATIVE),
    ("engine.parallel.*", NATIVE),
    ("engine.attention.*", NATIVE),
    ("engine.quantization.*", NATIVE),
    ("engine.scheduler.*", NATIVE),
    ("engine.speculative.*", NATIVE),
    ("engine.resolved.*", NATIVE),
    ("recurrent_state.*", NATIVE),
    ("synchronization.*", NATIVE),
    ("measurement_protocol.*", NATIVE),
    (f"{_WARMUP}.requested_shape.point.*", AS),
    (f"{_WARMUP}.requested_shape.*", AS),
    ("kvwarm.*", NATIVE),
    ("gpu_timing_diagnostics.*", NATIVE),
    (f"{_RAW}.benchmark_sample.gpu_timing.*", GAP),
    ("iteration_groups[].point.*", AS),
    ("iteration_groups[].rank_results[].fpms[].*", AS),
)

# The required request fields that no result file holds. ``request_from_result`` takes them from its caller.
BOUND_FIELDS = (
    "run.cell_id",
    "run.plan_sha256",
    "run.attempt_id",
    "target.model.served_name",
    "target.model.revision",
    "target.model.has_expert_layers",
    "target.layout.moe_tp",
    "target.layout.moe_ep",
    "target.layout.nodes",
)

# What a converted file holds that no row gives, and where it comes from: ``bound`` (the request, through the
# caller), ``computed`` (from the file by a rule of the converter), ``constant``, ``argument``. A place
# stands for everything below it. ``files`` is not written: the converter makes rank files.
NOT_IN_A_RESULT_FILE = {
    "schema": "constant",
    "request": "bound",
    "run.cell_id": "bound",
    "run.plan_sha256": "bound",
    "run.attempt_id": "bound",
    "run.request_sha256": "computed",
    "producer.name": "constant",
    "producer.backend": "constant",
    "producer.variant": "constant",
    "producer.version": "constant",  # the word "unknown", in a file without the engine block alone
    "environment": "constant",
    "checks": "constant",
    "errors": "computed",
    "diagnostics": "constant",
    "engine.name": "constant",
    "engine.argv": "argument",
    "engine.host": "constant",
    "engine.layout.moe_tp": "bound",
    "engine.layout.moe_ep": "bound",
    "engine.limits": "computed",  # the scope, from the number of ranks; null for a limit the file does not hold
    "engine.model.has_expert_layers": "bound",
    "grid.source": "bound",
    "grid.rules": "constant",
    "grid.inputs": "constant",
    "grid.excluded": "constant",
    "protocol.content.seed": "bound",
    "protocol.content.identity": "constant",  # null in a file without the block that holds it
    "protocol.content.dataset": "constant",  # null in a file without the block that holds it
    "protocol.state": "computed",  # the requested word from the echo, the resolved one from the rows
    "protocol.timing": "computed",  # the clock and the metric from the status; the requested word from the echo
    "protocol.warmup.prompt_tokens": "constant",
    "protocol.prefill": "computed",
    "protocol.decode": "computed",
    f"{_RECORD}.samples": "computed",  # one sample that restates the kept value, in a file without raw passes
    f"{_RECORD}.estimate": "computed",
    "iteration_groups[].rank_results[].fpms[].samples": "computed",
    "iteration_groups[].rank_results[].fpms[].estimate": "computed",
}

# ---------------------------------------------------------------------------------------------------------------
# Key paths and rows
# ---------------------------------------------------------------------------------------------------------------


def _tokens(path: str) -> list[str]:
    """The keys and the list levels of a key path."""
    return re.findall(r"\[\]|[^.\[\]]+", path)


def _holds_mapping(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(value)
    return isinstance(value, list) and any(_holds_mapping(item) for item in value)


def _leaves(value: Any, path: str = "", where: tuple[Any, ...] = ()) -> Iterator[tuple[str, tuple[Any, ...], Any]]:
    """Every leaf of a payload: its key path, its keys and list indices, its value.

    A leaf is a value that holds no mapping: a scalar, null, an empty mapping, a list without mappings.
    """
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from _leaves(item, f"{path}.{key}" if path else key, (*where, key))
    elif isinstance(value, list) and _holds_mapping(value):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}[]", (*where, index))
    else:
        yield path, where, value


def leaf_paths(payload: Any) -> list[str]:
    """The key paths of the leaves of a payload, each once, a list level written ``[]``."""
    return list(dict.fromkeys(path for path, _, _ in _leaves(payload)))


def key_paths(payload: Any) -> list[str]:
    """Every key path of a payload, each once, containers included, a list level written ``[]``."""
    found: dict[str, None] = {}

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                child = f"{path}.{key}" if path else key
                found[child] = None
                walk(item, child)
        elif isinstance(value, list):
            for item in value:
                walk(item, f"{path}[]")

    walk(payload, "")
    return list(found)


def values_at(payload: Any, path: str) -> list[Any]:
    """The values at a key path, over every item of its list levels, in order. Empty where the path is not there."""
    found = [payload]
    for token in _tokens(path):
        if token == "[]":
            found = [item for holder in found if isinstance(holder, list) for item in holder]
        else:
            found = [holder[token] for holder in found if isinstance(holder, dict) and token in holder]
    return found


def _own_row(path: str) -> tuple[str, str, str | None, str] | None:
    """The row with exactly this pattern, else the row of the longest ``.*`` pattern above the path."""
    best = None
    for row in KEY_MAP:
        if row[0] == path:
            return row
        prefix = row[0][:-2]
        if row[0].endswith(".*") and path.startswith((f"{prefix}.", f"{prefix}[")):
            best = row if best is None or len(row[0]) > len(best[0]) else best
    return best


def row_of(path: str) -> tuple[str, str, str | None, str] | None:
    """The row of one leaf path, or None. A row of kind AS is followed to the row it stands for."""
    row = _own_row(path)
    for _ in range(4):
        if row is None or row[1] != AS:
            return row
        path = f"{row[2]}{path[len(row[0]) - 2 :]}"
        row = _own_row(path)
    return None


def _places(path: str) -> list[tuple[str, tuple[str, str]]]:
    """Where the value of a leaf path goes: each place with the (source, target) of the row that names it.

    The place of a key below an AS row is the place its row gives, under the pattern of the AS row. A row
    that is dropped, a gap or held gives no place.
    """
    current, swaps = path, []
    row = _own_row(current)
    while row is not None and row[1] == AS and len(swaps) < 4:
        swaps.append((row[0][:-2], row[2]))
        current = f"{row[2]}{current[len(row[0]) - 2 :]}"
        row = _own_row(current)
    if row is None or row[1] == AS:
        return []
    found = []
    if row[1] == NATIVE or (row[1] == FIELD and not row[3].startswith("held")):
        found.append((row[0], row[2]))
    found.extend((source, target) for source, target, _ in ALSO if source == current)
    places = []
    for source, target in found:
        place = f"{target}{current[len(source) - 2 :]}" if source.endswith(".*") else target
        for own, borrowed in reversed(swaps):
            if place.startswith(borrowed):
                place = f"{own}{place[len(borrowed) :]}"
        places.append((place, (source, target)))
    return places


# ---------------------------------------------------------------------------------------------------------------
# The rules of the rows that are translated or held
# ---------------------------------------------------------------------------------------------------------------

_LEFT_OUT = object()  # what a rule returns for a value that gives no key
_MISSING = object()


def _word(table: dict[str, Any], key: str) -> Callable[[Any, dict[str, Any]], Any]:
    def rule(value: Any, source: dict[str, Any]) -> Any:
        if not isinstance(value, str) or value not in table:
            raise ValueError(f"{key}: the word {value!r} has no place; the words with one are {sorted(table)}")
        return table[value]

    return rule


def _result_version(value: Any, source: dict[str, Any]) -> int:
    if value not in (2, 3):
        raise ValueError(f"schema_version: the rows are those of version 2 and 3, got {value!r}")
    return contract.RESULT_SCHEMA_VERSION


def _error(value: Any, source: dict[str, Any]) -> Any:
    return None if value is None else {"reason": ABORT_REASON, "detail": value, "engine_message": None}


def _state(key: str) -> Callable[[Any, dict[str, Any]], Any]:
    words = _word(STATE_WORDS, key)

    def rule(value: Any, source: dict[str, Any]) -> Any:
        if isinstance(value, str) and value.startswith(GATE_REJECTED_PREFIX):
            return contract.STATE_SYNTHETIC
        return words(value, source)

    return rule


def _state_method(value: Any, source: dict[str, Any]) -> Any:
    return None if STATE_WORDS.get(value) == contract.STATE_NOT_APPLICABLE else value


def _of_a_skipped_point(rule: Callable[[Any, dict[str, Any]], Any]) -> Callable[[Any, dict[str, Any]], Any]:
    """The rule of a row for the regime word of a skipped point: no key for ``NO_STATE_WORD``."""

    def skipped(value: Any, source: dict[str, Any]) -> Any:
        return _LEFT_OUT if value == NO_STATE_WORD else rule(value, source)

    return skipped


def _skip_reason(value: Any, source: dict[str, Any]) -> str:
    return SKIP_REASONS.get(value, f"{BACKEND}{contract.BACKEND_REASON_SEPARATOR}{value}")


def _recurrent_state(word: str) -> Callable[[Any, dict[str, Any]], Any]:
    def rule(value: Any, source: dict[str, Any]) -> Any:
        if source["config"]["randomize_kda_state"] and source["config"]["hybrid_live_state"]:
            raise ValueError(
                "config.randomize_kda_state: is on together with config.hybrid_live_state; one word names the state"
            )
        return word if value else _LEFT_OUT

    return rule


def _first_rank_path(value: Any, source: dict[str, Any]) -> str:
    """The output path of the run from the path of one rank file: rank 0 writes the path itself."""
    rank, size = source["dp"]["rank"], source["dp"]["size"]
    path = value
    if rank > 0:
        parsed, ending = pathlib.PurePosixPath(value), f"_dp{rank}"
        if not parsed.stem.endswith(ending):
            raise ValueError(
                f"config.output_path: {value!r} is not the path of rank {rank}: its stem does not end in {ending}"
            )
        path = str(parsed.with_name(f"{parsed.stem[: -len(ending)]}{parsed.suffix}"))
    if contract.result_paths(path, size)["rank_paths"][rank] != value:
        raise ValueError(
            f"config.output_path: {value!r} is not the file of rank {rank} of a run that writes to {path!r}"
        )
    return path


def _stored_dtype(value: Any, source: dict[str, Any]) -> Any:
    dtypes = sorted({str(group.get("dtype")) for group in source["engine"]["kv_cache"]["groups"]})
    if len(dtypes) > 1:
        raise ValueError(f"engine.kv_cache.groups[].dtype: the groups store {dtypes}, and the result holds one dtype")
    return value


def _content_source(value: Any, source: dict[str, Any]) -> str:
    content = (source.get("measurement_protocol") or {}).get("synthetic_content")
    if content is not None:
        return _word(CONTENT_WORDS, "measurement_protocol.synthetic_content")(content, source)
    return _word(PROMPT_MODE_WORDS, "synthetic_prompts.mode")(value, source)


def _prefill_prefix_request(value: Any, source: dict[str, Any]) -> str:
    # The switch of the file is the resolved one: on, the producer stages a real prefix for every cached point
    # and skips a point on a miss; off, it fabricates every prefix.
    return contract.STATE_REAL if value else contract.STATE_SYNTHETIC


def _decode_context_request(value: Any, source: dict[str, Any]) -> str:
    # The warm-up, switched on, computes the context of a point where it can and fabricates it otherwise.
    return contract.AUTO if value else contract.STATE_SYNTHETIC


def _unless_null(value: Any, source: dict[str, Any]) -> Any:
    return _LEFT_OUT if value is None else value


# (source, target) of a row whose note starts with ``translated``, and the rule: (value, source file) to the
# value of the target. A rule refuses with ``ValueError`` whose text starts with the source key.
_RULES: dict[tuple[str, str], Callable[[Any, dict[str, Any]], Any]] = {
    ("schema_version", "schema_version"): _result_version,
    ("valid", "valid"): lambda value, source: source["status"] == contract.STATUS_COMPLETE,
    ("error", "error"): _error,
    ("skipped_points[].kv_seed_regime", "skipped_points[].state"): _of_a_skipped_point(
        _state("skipped_points[].kv_seed_regime")
    ),
    ("skipped_points[].kv_seed_regime", "skipped_points[].state_method"): _of_a_skipped_point(_state_method),
    ("skipped_points[].reason", "skipped_points[].reason"): _skip_reason,
    ("config.mode", "request.workload.phases"): _word(PHASE_WORDS, "config.mode"),
    ("config.randomize_kda_state", f"{_OPTIONS}.recurrent_state"): _recurrent_state("random"),
    ("config.hybrid_live_state", f"{_OPTIONS}.recurrent_state"): _recurrent_state("hybrid_live"),
    ("config.output_path", "request.run.output_path"): _first_rank_path,
    ("limits.num_gpu_blocks", "engine.limits.max_kv_tokens"): lambda value, source: value
    * source["limits"]["block_size"],
    ("engine.graph.resolution", "engine.graphs.resolution"): _word(GRAPH_RESOLUTION_WORDS, "engine.graph.resolution"),
    ("engine.versions.dynamo", "producer.version"): lambda value, source: (UNKNOWN_VERSION if value is None else value),
    ("engine.kv_cache.groups[].dtype", "engine.kv_cache.stored_dtype"): _stored_dtype,
    ("synchronization.enabled", "protocol.ranks.alignment"): lambda value, source: "barrier" if value else None,
    ("synchronization.port", f"{_OPTIONS}.sync_port_base"): lambda value, source: (
        _LEFT_OUT if value is None else value - source["dp"]["size"]
    ),
    ("synthetic_prompts.mode", "protocol.content.source"): _content_source,
    ("synthetic_prompts.vocab_size", "protocol.content.token_range"): lambda value, source: {"vocab_size": value},
    ("measurement_protocol.synthetic_content", "request.content.source"): _word(
        CONTENT_WORDS, "measurement_protocol.synthetic_content"
    ),
    ("measurement_protocol.preparation.prefill_real_seed", "request.state.prefill_prefix"): _prefill_prefix_request,
    ("kvwarm.enabled", "request.state.decode_context"): _decode_context_request,
    ("gpu_timing.requested", "request.measurement.clock"): _word(CLOCK_WORDS, "gpu_timing.requested"),
    (f"{_POINT}.partition", f"{_POINT}.partition"): _unless_null,
    (f"{_POINT}.rows", f"{_POINT}.rows"): _unless_null,
    ("results[].kv_seed_regime", "results[].state"): _state("results[].kv_seed_regime"),
    ("results[].kv_seed_regime", "results[].state_method"): _state_method,
    (f"{_EVIDENCE}.estimate.method", f"{_RECORD}.estimate.method"): _word(METHOD_WORDS, f"{_EVIDENCE}.estimate.method"),
}


def _records(payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The step records of a file, source or converted: those of the rows, then those of the groups."""
    for row in payload.get("results", ()):
        yield from row["fpms"]
    for group in payload.get("iteration_groups", ()):
        for entry in group["rank_results"]:
            yield from entry["fpms"]


def _not_below_common(key: str) -> Callable[[dict[str, Any], dict[str, Any]], str | None]:
    def check(source: dict[str, Any], request: dict[str, Any]) -> str | None:
        common = source["capacity"]["common"]
        if common is None or source["limits"][key] >= common[key]:
            return None
        return f"is {source['limits'][key]!r}, below the {common[key]!r} that all ranks agreed on"

    return check


def _prefill_switch(source: dict[str, Any], request: dict[str, Any]) -> str | None:
    found = values_at(source, "measurement_protocol.preparation.prefill_real_seed")
    if not found:
        return None
    ruled_out = contract.STATE_SYNTHETIC if found[0] else contract.STATE_REAL
    for row in source["results"]:
        prefill = row["point"]["point_type"] == contract.PHASE_PREFILL
        if prefill and STATE_WORDS.get(row["kv_seed_regime"]) == ruled_out:
            return f"is {found[0]!r}, and a prefill row has the regime {row['kv_seed_regime']!r}"
    return None


def _stated_option(option: str, key: str) -> Callable[[dict[str, Any], dict[str, Any]], str | None]:
    def check(source: dict[str, Any], request: dict[str, Any]) -> str | None:
        found = values_at(source, key)
        stated = _field(request, f"engine.options.{BACKEND}.{option}")
        if not found or stated is _MISSING or stated == found[0]:
            return None
        return f"is {found[0]!r}, engine.options.{BACKEND}.{option} of the request is {stated!r}"

    return check


def _dataset_digest(source: dict[str, Any], request: dict[str, Any]) -> str | None:
    found = values_at(source, "kvwarm.dataset.sha256")
    stated = request["content"]["dataset"]["sha256"]
    if not found or stated is None or stated == found[0]:
        return None
    return f"is {found[0]!r}, content.dataset.sha256 of the request is {stated!r}"


def _own_rank(source: dict[str, Any], request: dict[str, Any]) -> str | None:
    if "engine" not in source or source["engine"]["parallel"]["data_parallel_rank"] == source["dp"]["rank"]:
        return None
    return f"is {source['engine']['parallel']['data_parallel_rank']!r}, dp.rank is {source['dp']['rank']!r}"


def _prefill_context_size(source: dict[str, Any], request: dict[str, Any]) -> str | None:
    found = values_at(source, "engine.parallel.prefill_context_parallel_size")
    if not found or found[0] == 1:
        return None
    return f"is {found[0]!r}, and the size of every cell is 1: the cp of a layout is the decode context size"


def _expert_parallel(source: dict[str, Any], request: dict[str, Any]) -> str | None:
    experts = request["target"]["layout"]["moe_ep"]
    if "engine" not in source:
        return None
    enabled = source["engine"]["parallel"]["enable_expert_parallel"]
    return None if enabled is (experts > 1) else f"is {enabled!r}, target.layout.moe_ep of the request is {experts}"


def _policy_word(phase: str) -> Callable[[dict[str, Any], dict[str, Any]], str | None]:
    def check(source: dict[str, Any], request: dict[str, Any]) -> str | None:
        word = source["measurement_policy"][phase]
        return None if word == POLICY_WORDS[phase] else f"is {word!r}, the word with a place is {POLICY_WORDS[phase]!r}"

    return check


def _warm_verdict(source: dict[str, Any], request: dict[str, Any]) -> str | None:
    block = source.get("kvwarm")
    if block is None or block["warm_eligible"] is True:
        return None
    real = [row["kv_seed_regime"] for row in source["results"] if STATE_WORDS.get(row["kv_seed_regime"]) == "real"]
    decode = [row for row in source["results"] if row["point"]["point_type"] == contract.PHASE_DECODE]
    if not decode or not real:
        return None
    return f"is {block['warm_eligible']!r}, and a decode row has the regime {real[0]!r}"


def _steady_sample(source: dict[str, Any], request: dict[str, Any]) -> str | None:
    if all(record.get("kvwarm_steady_sample", True) is True for record in _records(source)):
        return None
    return "must be true wherever a record carries it"


# The source key of a row whose note starts with ``held``, and its check: (source file, request with its
# defaults) to None or to what is wrong. A check passes where the file does not hold the key.
_HELD: dict[str, Callable[[dict[str, Any], dict[str, Any]], str | None]] = {
    "engine.parallel.data_parallel_rank": _own_rank,
    "engine.parallel.enable_expert_parallel": _expert_parallel,
    "measurement_policy.prefill": _policy_word("prefill"),
    "measurement_policy.decode": _policy_word("decode"),
    "kvwarm.warm_eligible": _warm_verdict,
    f"{_RECORD}.kvwarm_steady_sample": _steady_sample,
}

# The checks of a row that is carried: its source key and the check, in the form of ``_HELD``. The rank's own
# limit is not below the one all ranks agreed on. The prefill context size is 1. The resolved switch of the
# real prefix rules out prefill rows of the other state. A key that states what an option or the dataset
# digest of the request names is held to it where the request states one, and is not looked at where it
# states none.
_CHECKS: dict[str, Callable[[dict[str, Any], dict[str, Any]], str | None]] = {
    "limits.max_num_scheduled_tokens": _not_below_common("max_num_scheduled_tokens"),
    "limits.max_num_running_reqs": _not_below_common("max_num_running_reqs"),
    "limits.max_model_len": _not_below_common("max_model_len"),
    "engine.parallel.prefill_context_parallel_size": _prefill_context_size,
    "measurement_protocol.preparation.prefill_real_seed": _prefill_switch,
    "engine.scheduler.async_scheduling": _stated_option("async_scheduling", "engine.scheduler.async_scheduling"),
    "engine.graph.cudagraph_mode": _stated_option("cudagraph_mode", "engine.graph.cudagraph_mode"),
    "kvwarm.dataset.sha256": _dataset_digest,
}
# The sub-blocks of the engine block that a row of kind FIELD reads.
_ENGINE_BLOCKS_READ = tuple(
    dict.fromkeys(row[0].split(".")[1] for row in KEY_MAP if row[1] == FIELD and row[0].startswith("engine."))
)

# ---------------------------------------------------------------------------------------------------------------
# The converter
# ---------------------------------------------------------------------------------------------------------------


def planned_graph(point: dict[str, Any], cudagraph: dict[str, Any]) -> dict[str, Any]:
    """The three graph keys of a source point, from the capture sizes and the graph mode of its phase.

    The size is the smallest capture size that is not below the driver of the point: the total prefill tokens
    of a prefill point, the batch size of a decode point. Above the largest size the mode is ``NONE`` and the
    size and the padding are null. The three keys are dropped by the key map for this reason.
    """
    prefill = point["point_type"] == contract.PHASE_PREFILL
    driver = point["total_prefill_tokens"] if prefill else point["batch_size"]
    covering = [
        size for size in cudagraph["prefill_capture_sizes" if prefill else "decode_capture_sizes"] if size >= driver
    ]
    if not covering:
        return {"expected_cudagraph_mode": "NONE", "expected_capture_size": None, "padding_tokens": None}
    return {
        "expected_cudagraph_mode": cudagraph["prefill_mode" if prefill else "decode_mode"],
        "expected_capture_size": min(covering),
        "padding_tokens": min(covering) - driver,
    }


def _filled(tokens: Sequence[str], where: Sequence[Any]) -> list[Any]:
    """A key path with its list levels filled from the indices of a leaf, in order."""
    numbers = (step for step in where if isinstance(step, int))
    return [next(numbers) if token == "[]" else token for token in tokens]


def _put(holder: Any, steps: Sequence[Any], value: Any) -> None:
    """Write a copy of ``value`` at the keys and list indices ``steps``, making the containers on the way."""
    for step, following in itertools.pairwise(steps):
        fresh: Any = [] if isinstance(following, int) else {}
        if isinstance(step, int):
            while len(holder) <= step:
                holder.append(copy.copy(fresh))
            holder = holder[step]
        else:
            holder = holder.setdefault(step, fresh)
    last = steps[-1]
    if isinstance(last, int):
        while len(holder) <= last:
            holder.append(None)
    holder[last] = copy.deepcopy(value)


def _writes(source: dict[str, Any], *, request: bool) -> Iterator[tuple[str, str, list[Any], Any]]:
    """Apply the rows: each (place, source key of the row, keys and indices of the place, value to write).

    ``request`` selects the places inside the request echo or those outside it. The value is ``_LEFT_OUT``
    where the rule of the row gives no key.
    """
    for path, where, value in _leaves(source):
        for place, key in _places(path):
            if place.startswith("request.") != request:
                continue
            rule = _RULES.get(key)
            written = value if rule is None else rule(value, source)
            if key[0].endswith(".*"):
                depth = len(_tokens(key[0][:-2]))
                steps = [*_filled(_tokens(key[1]), where[:depth]), *where[depth:]]
            else:
                steps = _filled(_tokens(place), where)
            yield place, key[0], steps, written


def _request_fields(source: dict[str, Any]) -> dict[str, tuple[Any, str]]:
    """The request fields a file states: field to (value, source key). ``_LEFT_OUT`` for a key the file rules out."""
    fields: dict[str, tuple[Any, str]] = {}
    for place, key, _, written in _writes(source, request=True):
        field = place[len("request.") :]
        if field not in fields or (fields[field][0] is _LEFT_OUT and written is not _LEFT_OUT):
            fields[field] = (written, key)
    return fields


def _overlap(left: str, right: str) -> bool:
    return left == right or left.startswith(f"{right}.") or right.startswith(f"{left}.")


def request_from_result(source: dict[str, Any], bound: dict[str, Any]) -> dict[str, Any]:
    """The request document a rank file was produced under, as far as the file and ``bound`` say it.

    ``bound`` maps dotted request fields to values: what no result file holds. Every name of ``BOUND_FIELDS``
    must be in it, and any other field the file does not give may be. From the file come the fields of the
    rows whose place starts with ``request.``, each with the value the file states: this is the most
    definite request that gives the file, and a request that leaves a field of ``OPEN_FIELDS`` open gives it
    too. ``target.backend`` is a constant, and ``measurement.on_point_failure`` is the word of
    ``ON_POINT_FAILURE_WORDS`` for the source of the points, which is ``generated`` unless ``bound`` names
    another. Every other field keeps the default of the request. The document is returned without the
    defaults.

    Raises ``ValueError`` when ``bound`` lacks a name of ``BOUND_FIELDS``, names a field the file gives or one
    of the two that the converter states, or when a rule of a row refuses the file.
    """
    lacking = [name for name in BOUND_FIELDS if name not in bound]
    if lacking:
        raise ValueError(f"bound: lacks {lacking}, which no result file holds")
    given = {field: value for field, (value, _) in _request_fields(source).items() if value is not _LEFT_OUT}
    given["target.backend"] = BACKEND
    points_source = bound.get("workload.points.source", contract.POINTS_GENERATED)
    given["measurement.on_point_failure"] = ON_POINT_FAILURE_WORDS.get(points_source, "skip")
    twice = sorted(name for name in bound if any(_overlap(name, field) for field in given))
    if twice:
        raise ValueError(f"bound: names {twice}, which the file or a constant of the converter gives")
    document: dict[str, Any] = {"schema": contract.REQUEST_SCHEMA, "schema_version": contract.REQUEST_SCHEMA_VERSION}
    for field, value in {**given, **bound}.items():
        _put(document, field.split("."), value)
    return document


def _field(request: dict[str, Any], field: str) -> Any:
    value: Any = request
    for key in field.split("."):
        if not isinstance(value, dict) or key not in value:
            return _MISSING
        value = value[key]
    return value


def _left_open(field: str, held: Any) -> bool:
    """Whether a request leaves a field open, in the way ``OPEN_FIELDS`` names for it. ``held`` is its value."""
    how = OPEN_FIELDS.get(field)
    return (
        (how == "absent" and held is _MISSING)
        or (how == "null" and held is None)
        or (how == "auto" and held == contract.AUTO)
    )


def _refuse_unless_convertible(source: dict[str, Any], request: dict[str, Any]) -> None:
    """The refusals of the converter that are not those of one row's rule."""
    if source["timing_valid"] is not True:
        raise ValueError(
            "timing_valid: is not true; the result has no place for a run whose times contradict each other"
        )
    if "engine" not in source and source["status"] != contract.STATUS_FAILED:
        raise ValueError("engine: only a failed file may lack the block")
    cut = [name for name in _ENGINE_BLOCKS_READ if name not in source.get("engine", _ENGINE_BLOCKS_READ)]
    if cut and "capture_error" in source["engine"]:
        raise ValueError(
            f"engine.capture_error: the failure cut the engine block short; it lacks {cut}, which the rows read"
        )
    if request["target"]["backend"] != BACKEND:
        raise ValueError(f"request.target.backend: is {request['target']['backend']!r}, the file is one of {BACKEND!r}")
    points_source = request["workload"]["points"]["source"]
    if request["measurement"]["on_point_failure"] != ON_POINT_FAILURE_WORDS[points_source]:
        raise ValueError(
            f"request.measurement.on_point_failure: must be {ON_POINT_FAILURE_WORDS[points_source]!r} for points "
            f"that are {points_source}: the producer goes on after a point of a grid it generated that it could "
            "not measure, and aborts the run at such a point of a manifest"
        )
    for field, (value, key) in _request_fields(source).items():
        held = _field(request, field)
        if _left_open(field, held):
            continue
        if value is _LEFT_OUT and held is not _MISSING:
            raise ValueError(f"{key}: the file gives no {field}, the request says {held!r}")
        if value is not _LEFT_OUT and (held is _MISSING or held != value):
            said = "nothing" if held is _MISSING else repr(held)
            raise ValueError(f"{key}: the file says {value!r} for {field}, the request says {said}")
    for key, check in (*_HELD.items(), *_CHECKS.items()):
        problem = check(source, request)
        if problem is not None:
            raise ValueError(f"{key}: {problem}")


def _errors(source: dict[str, Any]) -> list[str]:
    if source["status"] == contract.STATUS_FAILED:
        return [str(source["error"])]
    return [PARTIAL_ERROR] if source["status"] == contract.STATUS_PARTIAL else []


def _finish_record(record: dict[str, Any], original: dict[str, Any], metric: str) -> None:
    """The samples and the estimate of one step record, as far as the rows did not write them.

    A record without raw passes gets one sample that restates its kept value. Its method is ``single_sample``,
    or the backend's own ``vllm:kept_value_only`` where the record says its time is the median of passes the
    file does not hold.
    """
    if "samples" not in record:
        sample = {
            "index": 0,
            "wall_time": record["wall_time"],
            "basis": None,
            "start": None,
            "end": None,
            "graph": None,
        }
        if "gpu_time" in record:
            sample["gpu_time"] = record["gpu_time"]
        record["samples"] = [sample]
        median = original.get("kvwarm_giant_median_of") not in (None, 0)
        record["estimate"] = {
            "method": KEPT_VALUE_ONLY if median else contract.ESTIMATE_SINGLE_SAMPLE,
            "sample_indices": [0],
        }
    for sample in record["samples"]:
        for key in ("basis", "start", "end", "graph"):
            sample.setdefault(key, None)
    kept = [record["samples"][index].get(metric) for index in record["estimate"]["sample_indices"]]
    whole = record.get(metric) is not None and all(value is not None for value in kept)
    record["estimate"]["spread"] = contract.estimate_spread(kept, record[metric]) if whole else None
    record["estimate"]["repeats"] = 0


def _phase_block(rows: list[dict[str, Any]], phase: str) -> dict[str, Any]:
    """``protocol.<phase>``: what the step records of the phase show, where they all show the same."""
    records = [record for row in rows if row["point"]["point_type"] == phase for record in row["fpms"]]
    numbers = {
        (len(record["samples"]), tuple(record["estimate"]["sample_indices"]), record["estimate"]["method"])
        for record in records
    }
    if len(numbers) > 1:
        raise ValueError(
            f"protocol.{phase}: the step records differ in their samples, kept samples or method "
            f"({sorted(numbers)}), and the block states them once for the phase"
        )
    if not numbers:
        return copy.deepcopy(POLICY_NUMBERS[phase])
    samples, kept, method = next(iter(numbers))
    bases = {record["samples"][index]["basis"] for record in records for index in kept}
    basis = next(iter(bases)) if len(bases) == 1 else None
    if phase == contract.PHASE_PREFILL:
        return {"samples": samples, "basis": basis}
    return {"raw_steps": samples, "kept_steps": list(kept), "reduction": method, "basis": basis}


def _finish_engine(
    engine: dict[str, Any], source: dict[str, Any], request: dict[str, Any], argv: Sequence[str]
) -> None:
    engine["name"] = BACKEND
    engine["argv"] = list(argv)
    for key in ("moe_tp", "moe_ep"):
        engine["layout"][key] = request["target"]["layout"][key]
    limits = engine.setdefault("limits", {})
    for key in LIMIT_KEYS:
        limits.setdefault(key, None)
    limits["scope"] = "common_minimum" if source["dp"]["size"] > 1 else "identical"
    engine["kv_cache"].setdefault("stored_dtype", None)
    engine["model"]["has_expert_layers"] = request["target"]["model"]["has_expert_layers"]
    engine["host"] = dict.fromkeys(("gpu_model", "gpu_count", "torch", "cuda"))
    engine.setdefault("native", {})


def _finish_protocol(result: dict[str, Any], request: dict[str, Any]) -> str:
    """The parts of the protocol block that no row gives, without the two phase blocks. Returns the metric."""
    protocol = result.setdefault("protocol", {})
    content = protocol.setdefault("content", {})
    content["seed"] = request["content"]["seed"]
    content.setdefault("identity", None)
    content.setdefault("dataset", None)
    timing = protocol.setdefault("timing", {})
    timing.setdefault("status", contract.TIMING_UNAVAILABLE)
    timing.setdefault("reason", None)
    on_gpu = timing["status"] == contract.TIMING_COMPLETE
    timing["metric"] = contract.METRIC_GPU_TIME if on_gpu else contract.METRIC_WALL_TIME
    timing["clock"] = contract.CLOCK_GPU if on_gpu else contract.CLOCK_HOST
    timing["requested"] = request["measurement"]["clock"]
    protocol.setdefault("warmup", {})["prompt_tokens"] = None
    states = protocol.setdefault("state", {})
    for phase, kind in ((contract.PHASE_PREFILL, "prefill_prefix"), (contract.PHASE_DECODE, "decode_context")):
        stated = [
            row["state"]
            for row in result["results"]
            if row["point"]["point_type"] == phase and row["state"] != contract.STATE_NOT_APPLICABLE
        ]
        resolved = None
        if stated:
            resolved = contract.STATE_REAL if contract.STATE_REAL in stated else contract.STATE_SYNTHETIC
        record = states.setdefault(kind, {})
        record.update(requested=request["state"][kind], resolved=resolved, method=None)
        record.setdefault("reason", None)
    return timing["metric"]


def convert_result(
    source: dict[str, Any], request_document: dict[str, Any], *, argv: Sequence[str] = ()
) -> dict[str, Any]:
    """A result of schema version 4 from a vLLM rank file of version 2 or 3 and the request it ran under.

    ``request_document`` is the request as a file holds it (``request_from_result`` makes one), and ``argv``
    the engine line of the cell where there is one. The rows of ``KEY_MAP`` and ``ALSO`` are applied, and
    what no row gives is added as ``NOT_IN_A_RESULT_FILE`` says. A source block that is absent or null leaves
    its block out: a file without ``engine`` gives a result without it, a null ``grid_digest`` one without
    ``grid``.

    Raises ``ValueError`` whose text starts with a key and ``": "``: the source key, for a file that
    contradicts a held row or the check of a carried one, carries a word outside a word table, says another
    value for a request field than a request that states the field, or is in a state the result has no place
    for; ``protocol.<phase>`` for step records that differ in their numbers; the key of the request for a
    document the request reader refuses, for another backend, and for a word of
    ``measurement.on_point_failure`` other than that of ``ON_POINT_FAILURE_WORDS``.
    """
    request = contract.read_request(request_document)
    _refuse_unless_convertible(source, request)
    result: dict[str, Any] = {"schema": contract.RESULT_SCHEMA}
    for _, _, steps, written in _writes(source, request=False):
        if written is not _LEFT_OUT:
            _put(result, steps, written)
    if "engine" not in source:
        result.pop("engine", None)
    if source["grid_digest"] is None:
        result.pop("grid", None)
    result["request"] = copy.deepcopy(request_document)
    result["run"].update(
        cell_id=request["run"]["cell_id"],
        plan_sha256=request["run"]["plan_sha256"],
        attempt_id=request["run"]["attempt_id"],
        request_sha256=contract.request_sha256(contract.request_text(request_document)),
    )
    version = result.get("producer", {}).get("version", UNKNOWN_VERSION)
    result["producer"] = {"name": PRODUCER_NAME, "version": version, "backend": BACKEND, "variant": None}
    result["environment"] = {
        "retired_set": [],
        "engine": {},
        "declared": copy.deepcopy(request["engine"]["environment"]),
    }
    result["checks"] = []
    result["errors"] = _errors(source)
    result["diagnostics"] = []
    if "engine" in result:
        _finish_engine(result["engine"], source, request, argv)
    if "grid" in result:
        result["grid"].update(
            source=request["workload"]["points"]["source"],
            rules={"name": GRID_RULES_NAME, "version": GRID_RULES_VERSION},
            inputs={},
            excluded=[],
        )
    metric = _finish_protocol(result, request)
    for record, original in zip(_records(result), _records(source), strict=True):
        _finish_record(record, original, metric)
    for phase in request["workload"]["phases"]:
        result["protocol"][phase] = _phase_block(result["results"], phase)
    return result


class StandInRules(contract.BackendRules):
    """Rules that let the validator run its path with a rules object on a converted vLLM file.

    They define nothing of vLLM's rules: no check of a shared block, no grid, no step numbers. The capability
    table accepts the option keys of ``OPTION_KEYS`` and has no rule on any other field, and the one check
    on ``engine.native`` is that each of its keys is the place of a row of kind NATIVE.
    """

    backend = BACKEND
    name = GRID_RULES_NAME
    version = GRID_RULES_VERSION

    def capabilities(self, backend_version: str | None = None) -> dict[str, Any]:
        return copy.deepcopy(OPTIONS_TABLE)

    def fact_checks(self, request: dict[str, Any], engine: dict[str, Any]) -> list[dict[str, Any]]:
        return []

    def step_numbers(self, phase: str, request: dict[str, Any]) -> dict[str, Any] | None:
        return None

    def validate_native(self, native: dict[str, Any]) -> None:
        places = {str(row[2]).split(".")[2] for row in KEY_MAP if row[1] == NATIVE}
        unknown = sorted(set(native) - places)
        if unknown:
            raise ValueError(f"unknown key {unknown}; the places of the rows are {sorted(places)}")


# ---------------------------------------------------------------------------------------------------------------
# Built payloads: rank files of version 2 and 3. Every value is FAKE.
# ---------------------------------------------------------------------------------------------------------------

MODEL_PATH = "example-org/fake-model"
OUTPUT_PATH = "/fake-results/fake-benchmark.json"
_CAPTURE_SIZES = (3, 7, 21, 63, 189)
_RUNNING_LIMIT = 77
_SYNC_PORT_BASE = 30303
_BLOCK_TOKENS = 13
_DATASET_DIGEST = "f00d" * 16
_MANIFEST = "fake manifest text"
# What is bound besides ``bound_for`` for a run whose points come from a manifest.
_MANIFEST_BOUND = {
    "workload.points.source": contract.POINTS_MANIFEST,
    "workload.points.manifest": _MANIFEST,
    "workload.points.sha256": contract.sha256_hex(_MANIFEST.encode("utf-8")),
}


def _cudagraph() -> dict[str, Any]:
    """The graph block. A prefill graph has every configured size, a decode graph those up to the running limit."""
    return {
        "mode": "FULL_AND_PIECEWISE",
        "prefill_mode": "PIECEWISE",
        "decode_mode": "FULL",
        "max_capture_size": max(_CAPTURE_SIZES),
        "capture_sizes": list(_CAPTURE_SIZES),
        "prefill_capture_sizes": list(_CAPTURE_SIZES),
        "decode_capture_sizes": [size for size in _CAPTURE_SIZES if size <= _RUNNING_LIMIT],
    }


def _point(
    point_type: str,
    identifier: int,
    batch: int,
    tokens: int,
    cached: int,
    reasons: Sequence[str],
    graph: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One point as a source file holds it. ``graph`` types the three graph keys; else ``planned_graph`` gives them."""
    point: dict[str, Any] = {
        "point_type": point_type,
        "benchmark_id": identifier,
        "total_prefill_tokens": tokens,
        "total_kv_read_tokens": cached,
        "batch_size": batch,
    }
    point.update(planned_graph(point, _cudagraph()) if graph is None else graph)
    point.update(sample_reasons=list(reasons), partition=None, rows=None)
    return point


def _points(phase: str) -> list[tuple[dict[str, Any], str]]:
    """The points of a built file, each with its regime word."""
    if phase == contract.PHASE_DECODE:
        return [(_point("decode", 1, 7, 0, 5005, ("capture", "kvwarm_real_kv")), "real_kv")]
    captured = {"expected_cudagraph_mode": "PIECEWISE", "expected_capture_size": 21, "padding_tokens": 0}
    uncaptured = {"expected_cudagraph_mode": "NONE", "expected_capture_size": None, "padding_tokens": None}
    return [
        (_point("prefill", 1, 1, 21, 0, ("capture",), captured), "not_applicable"),
        (_point("prefill", 2, 2, 22, 52, ("post_capture", "prefill_real_seed")), "real_prefix"),
        (_point("prefill", 3, 1, 190, 0, ("eager_tail",), uncaptured), "not_applicable"),
        (_point("prefill", 4, 3, 7, 117, ("capture", "engine_limit", "prefill_real_seed")), "real_prefix"),
    ]


def _record(point: dict[str, Any], rank: int) -> dict[str, Any]:
    """The step record of one rank for one point, without raw passes."""
    counters = contract.expected_scheduled_requests(point)
    record: dict[str, Any] = {
        "version": 1,
        "worker_id": "fake-worker",
        "dp_rank": rank,
        "counter_id": point["benchmark_id"],
        "wall_time": 0.0125 * point["benchmark_id"] + 0.0005 * rank,
        "scheduled_requests": {key: counters.get(key, 0.0) for key in SCHEDULED_KEYS},
        "queued_requests": {key: 0.0 if key in VARIANCE_KEYS else 0 for key in QUEUED_KEYS},
    }
    if point["point_type"] == contract.PHASE_DECODE:
        record.update(kvwarm_giant_median_of=3, kvwarm_steady_sample=True)
    return record


def _group(point: dict[str, Any], ranks: int) -> dict[str, Any]:
    entries = [{"dp_rank": rank, "fpms": [_record(point, rank)]} for rank in range(ranks)]
    return {
        "benchmark_id": point["benchmark_id"],
        "point": copy.deepcopy(point),
        "expected_dp_ranks": list(range(ranks)),
        "complete": True,
        "wall_time": max(entry["fpms"][0]["wall_time"] for entry in entries),
        "rank_results": entries,
    }


def _engine(rank: int, ranks: int) -> dict[str, Any]:
    return {
        "attention": {
            "backend_requested": None,
            "backend_per_kind": {},
            "mla_prefill_backend_requested": None,
            "flash_attn_version": None,
            "use_trtllm_attention": None,
            "indexer_kv_dtype": None,
            "indexer_kv_dtype_configured": "fake-indexer-dtype",
            "backend_resolved": None,
            "mla_prefill_backend_resolved": None,
            "resolution": "pending_worker_probe",
        },
        "kv_cache": {
            "cache_dtype": "auto",
            "block_size": _BLOCK_TOKENS,
            "enable_prefix_caching": True,
            "groups": [
                {
                    "type": "FakeAttentionSpec",
                    "dtype": "bfloat16",
                    "head_size": 17,
                    "num_kv_heads": 3,
                    "block_size": _BLOCK_TOKENS,
                    "kv_quant_mode": "fake-quant-mode",
                    "sliding_window": None,
                    "attention_chunk_size": None,
                    "non_causal": False,
                },
                {
                    "type": "FakeOtherAttentionSpec",
                    "dtype": "bfloat16",
                    "head_size": 19,
                    "num_kv_heads": 5,
                    "block_size": _BLOCK_TOKENS,
                    "kv_quant_mode": "fake-other-quant-mode",
                    "sliding_window": None,
                    "attention_chunk_size": None,
                    "non_causal": True,
                },
            ],
            "kv_cache_layout": "fake-layout",
        },
        "quantization": {"method": None, "checkpoint_config": None, "quant_config_class": None},
        "scheduler": {
            "max_num_batched_tokens": 7001,
            "max_num_seqs": _RUNNING_LIMIT,
            "async_scheduling": False,
            "enable_chunked_prefill": True,
            "long_prefill_token_threshold": 0,
        },
        "model": {
            "dtype": "float16",
            "model_type": "fake_model_type",
            "architectures": ["FakeModelForCausalLM"],
            "model": MODEL_PATH,
        },
        "parallel": {
            "data_parallel_size": ranks,
            "data_parallel_rank": rank,
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
            "prefill_context_parallel_size": 1,
            "decode_context_parallel_size": 1,
            "enable_expert_parallel": ranks > 1,
            "enable_eplb": False,
            "all2all_backend": "fake_all2all",
            "eplb_config": {
                "window_size": 1111,
                "step_interval": 3333,
                "num_redundant_experts": 0,
                "log_balancedness": False,
                "log_balancedness_interval": 111,
                "use_async": False,
                "policy": "fake_policy",
                "communicator": None,
            },
        },
        "speculative": None,
        "graph": {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": list(_CAPTURE_SIZES),
            "resolution": "pre_resolution",
        },
        "versions": {
            "vllm": "0.0.0+fake",
            "vllm_build_commit": "fake-commit",
            "dynamo": "0.0.0+fake.dynamo",
            "python": "3.99.0",
        },
        "resolved": None,
        "resolution": "pending_worker_probe",
    }


def built_result(phase: str, *, rank: int = 0, ranks: int = 2) -> dict[str, Any]:
    """A rank file of version 2 without the evidence blocks, for ``prefill`` or ``decode``. Every value is FAKE.

    A prefill file holds four points: a capture size without cached tokens, a cached point between two
    capture sizes, a point above the largest capture size, a cached point at a limit of the engine. A decode
    file holds one point with a real context. ``rank`` of ``ranks`` writes the file; the groups hold one
    record per rank.
    """
    points = _points(phase)
    groups = [_group(point, ranks) for point, _ in points]
    stem = pathlib.PurePosixPath(OUTPUT_PATH)
    payload: dict[str, Any] = {"schema_version": 2}
    if phase == contract.PHASE_DECODE:
        payload["kvwarm"] = {
            "enabled": True,
            "warm_eligible": True,
            "skip_reason": None,
            "dataset": {
                "path": "/fake-datasets/fake-conversations.jsonl",
                "sha256": _DATASET_DIGEST,
                "collection_pool": "conversation_sha256_even",
                "conversations": 321,
            },
            "stages": [
                {"batch": 7, "depth": 715, "build_seconds": 1.25},
                {"batch": 3, "depth": 1001, "build_seconds": 0.75},
            ],
            "points_real_kv": 1,
            "points_fake_fallback": 0,
            "giant_kv_threshold": 765432,
            "giant_kv_repeats": 3,
        }
    payload.update(
        artifact_type=contract.ARTIFACT_RANK,
        status=contract.STATUS_COMPLETE,
        valid=True,
        usable=True,
        stop_reason=None,
        timing_valid=True,
        run_id="fake-run-id-0001",
        grid_digest="fake-grid-digest",
        timing={
            "started_at": "1970-01-01T00:00:01Z",
            "completed_at": "1970-01-01T00:01:41Z",
            "benchmark_elapsed_seconds": 99.5,
            "measured_iteration_seconds": sum(group["wall_time"] for group in groups),
        },
        dp={"rank": rank, "size": ranks},
        synchronization={
            "enabled": ranks > 1,
            "coordinator_rank": 0,
            "port": _SYNC_PORT_BASE + ranks if ranks > 1 else None,
        },
        coverage={"expected_points": len(points), "completed_points": len(points), "skipped_points": 0},
        config={
            "mode": phase,
            "randomize_kda_state": False,
            "hybrid_live_state": False,
            "warmup_iterations": 7,
            "output_path": OUTPUT_PATH if rank == 0 else str(stem.with_name(f"{stem.stem}_dp{rank}{stem.suffix}")),
            "timeout": 4321,
            "prefill_max_new_token_samples": 61,
            "prefill_max_kv_read_token_samples": 17,
            "decode_max_kv_read_token_samples": 131,
            "decode_max_batch_size_samples": 127,
            "prefix_max_batch_size_samples": 5,
            "max_batch_size": None,
            "collect_imbalanced": False,
        },
        limits={
            "max_num_scheduled_tokens": 7001,
            "max_num_running_reqs": _RUNNING_LIMIT,
            "max_model_len": 9001,
            "block_size": _BLOCK_TOKENS,
            "num_gpu_blocks": 1009,
            "configured_max_batch_size": _RUNNING_LIMIT,
            "feasible_max_batch_size": _RUNNING_LIMIT,
        },
        recurrent_state={"initialization": "unchanged", "policy": None, "uniform_bound": None},
        measurement_policy={"decode": POLICY_WORDS["decode"], "prefill": POLICY_WORDS["prefill"]},
        synthetic_prompts={"mode": "salted_random", "vocab_size": 54321},
        capacity={
            "common": {
                "max_model_len": 9001,
                "max_num_scheduled_tokens": 7001,
                "max_num_running_reqs": _RUNNING_LIMIT,
                "usable_blocks_without_watermark": 1003,
                "usable_blocks_with_watermark": 997,
                "grid_invariants_digest": "fake-grid-invariants-digest",
                "kvwarm_eligible": True,
            }
        },
        cudagraph=_cudagraph(),
        engine=_engine(rank, ranks),
        results=[
            {
                "point": copy.deepcopy(point),
                "kv_seed_regime": regime,
                "fpms": copy.deepcopy(group["rank_results"][rank]["fpms"]),
            }
            for (point, regime), group in zip(points, groups, strict=True)
        ],
        iteration_groups=groups,
        skipped_points=[],
        missing_phases=[],
        error=None,
    )
    return payload


def bound_for(source: dict[str, Any], more: dict[str, Any] | None = None) -> dict[str, Any]:
    """The fields no result file holds, for a built payload: FAKE values, and expert sizes that fit the file."""
    bound = {
        "run.cell_id": "fake-cell-0001",
        "run.plan_sha256": "0123456789abcdef" * 4,
        "run.attempt_id": "fake-attempt-0001",
        "target.model.served_name": "fake-served-model",
        "target.model.revision": None,
        "target.model.has_expert_layers": True,
        "target.layout.moe_tp": 1,
        "target.layout.moe_ep": source["dp"]["size"],
        "target.layout.nodes": 1,
    }
    bound.update(more or {})
    return bound


def _all_points(payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for name in ("results", "iteration_groups", "skipped_points"):
        for entry in payload[name]:
            yield entry["point"]


def _keep_rows(payload: dict[str, Any], count: int) -> None:
    """Cut a payload to its first ``count`` measured points, with the counts and the sum that follow."""
    del payload["results"][count:]
    del payload["iteration_groups"][count:]
    payload["coverage"]["completed_points"] = count
    payload["timing"]["measured_iteration_seconds"] = sum(group["wall_time"] for group in payload["iteration_groups"])


def with_uneven_split(payload: dict[str, Any]) -> dict[str, Any]:
    """The second point of a prefill payload as a point whose requests differ: both split keys, and a variance."""
    payload["config"]["collect_imbalanced"] = True
    for point in _all_points(payload):
        if point["benchmark_id"] == 2:
            point.update(partition={"axis": "new", "high_count": 1, "fraction": 0.5}, rows=[[13, 26], [9, 26]])
    for record in _records(payload):
        if record["counter_id"] == 2:
            record["scheduled_requests"]["var_prefill_length"] = 4.0
    return payload


def with_synthetic_state(payload: dict[str, Any]) -> dict[str, Any]:
    """Every cached state of the payload as one that was fabricated: the stamps, the regimes, a plain decode record."""
    stamps = {"prefill_real_seed": "prefill_fake_prefix", "kvwarm_real_kv": "kvwarm_fake_fallback"}
    regimes = {"real_prefix": "fake_prefix", "real_kv": "fake_fallback"}
    for point in _all_points(payload):
        point["sample_reasons"] = [stamps.get(reason, reason) for reason in point["sample_reasons"]]
    for row in payload["results"]:
        row["kv_seed_regime"] = regimes.get(row["kv_seed_regime"], row["kv_seed_regime"])
    for record in _records(payload):
        record.pop("kvwarm_giant_median_of", None)
    if "kvwarm" in payload:
        payload["kvwarm"].update(points_real_kv=0, points_fake_fallback=len(payload["results"]))
    return payload


def with_skipped_point(payload: dict[str, Any], *, reason: str = "prefill_injection_failed") -> dict[str, Any]:
    """The last point of the payload as a skipped one. The file stays complete, and the producer calls it invalid."""
    row = payload["results"][-1]
    _keep_rows(payload, len(payload["results"]) - 1)
    payload["skipped_points"].append({"point": row["point"], "kv_seed_regime": row["kv_seed_regime"], "reason": reason})
    payload["coverage"]["skipped_points"] = 1
    payload.update(valid=False, usable=False)
    return payload


def with_recurrent_state(payload: dict[str, Any]) -> dict[str, Any]:
    """A run that fills the recurrent state at random: the switch, the block, and the regime word of a decode row.

    The producer refuses the switch unless the mode of the run is decode or agg, so the payload is that of a
    decode run.
    """
    regimes = {"real_kv": "real_attention_kv_random_kda", "fake_fallback": "fake_attention_kv_random_kda"}
    payload["config"]["randomize_kda_state"] = True
    payload["recurrent_state"] = {
        "initialization": "random",
        "policy": "uniform-request-layer-rank-v1",
        "uniform_bound": 0.01,
    }
    for row in payload["results"]:
        row["kv_seed_regime"] = regimes.get(row["kv_seed_regime"], row["kv_seed_regime"])
    return payload


def with_manifest_points(payload: dict[str, Any]) -> dict[str, Any]:
    """The points of the payload as those of an operator's manifest: each carries the producer's reason ``explicit``."""
    for point in _all_points(payload):
        stamps = [reason for reason in point["sample_reasons"] if reason in contract.STATE_STAMPS]
        point["sample_reasons"] = ["explicit", *stamps]
    return payload


def with_higher_rank_limits(payload: dict[str, Any]) -> dict[str, Any]:
    """A rank whose own three limits lie above those that all ranks agreed on."""
    payload["limits"].update(
        max_num_scheduled_tokens=7003, max_num_running_reqs=79, max_model_len=9011, configured_max_batch_size=79
    )
    return payload


def _without_computed_context(payload: dict[str, Any], regime: str) -> dict[str, Any]:
    """Every decode point of the payload as one that the warm-up did not reach: no stamp, a plain record."""
    for point in _all_points(payload):
        point["sample_reasons"] = [reason for reason in point["sample_reasons"] if reason != "kvwarm_real_kv"]
    for row in payload["results"]:
        row["kv_seed_regime"] = regime
    for record in _records(payload):
        record.pop("kvwarm_giant_median_of", None)
    payload["kvwarm"].update(warm_eligible=False, dataset=None, stages=[], points_real_kv=0)
    payload["capacity"]["common"]["kvwarm_eligible"] = False
    return payload


def with_warmup_off(payload: dict[str, Any]) -> dict[str, Any]:
    """A decode run whose warm-up was switched off: the verdict and its reason, and the regime ``legacy``."""
    payload["kvwarm"].update(enabled=False, skip_reason="flag_off")
    return _without_computed_context(payload, "legacy")


def with_gate_rejected(payload: dict[str, Any], *, reason: str = "moe_tp_balanced_by_construction") -> dict[str, Any]:
    """A decode run whose warm-up the producer's gate rejected: its reason, and the regime word that carries it."""
    payload["kvwarm"].update(skip_reason=reason, points_gate_skipped=len(payload["results"]))
    return _without_computed_context(payload, f"{GATE_REJECTED_PREFIX}{reason}")


def with_capture_error(payload: dict[str, Any], *, failed_at: str = "kv_cache") -> dict[str, Any]:
    """A run whose engine block could not be read to its end: the text of the failure, and what was read before.

    The producer reads the sub-blocks in the order in which ``_engine`` writes them, and a failure keeps
    those it had read: the block lacks ``failed_at`` and every sub-block after it.
    """
    engine = payload["engine"]
    names = list(engine)
    for name in names[names.index(failed_at) :]:
        del engine[name]
    engine["capture_error"] = "fake capture error"
    return payload


def with_power(payload: dict[str, Any], *, measured: bool = True) -> dict[str, Any]:
    """A file of version 3: the power window of the configuration, and a power block on every step record.

    A measured block names the GPUs of the rank of its record, as many as the tensor parallel size, and no
    GPU stands in the blocks of two ranks: the reader of vLLM result files asks for each GPU of the cell once
    over the ranks of a point (``collector/fpm_forward/native_artifact.py``, ``_point_power_w``).
    """
    gpus = payload["engine"]["parallel"]["tensor_parallel_size"]

    def block(rank: int) -> dict[str, Any]:
        if not measured:
            return {
                "status": "unavailable",
                "unavailable_reason": "fake_reason",
                "gpu_energy": [],
                "window_s": None,
                "window_iterations": None,
                "kv_drift_tokens": None,
                "step_wall_times_s": None,
            }
        return {
            "status": "measured",
            "unavailable_reason": None,
            "gpu_energy": [{"gpu_uuid": f"GPU-fake-{rank}-{index}", "energy_wms": 4321.5} for index in range(gpus)],
            "window_s": 2.5,
            "window_iterations": 3,
            "kv_drift_tokens": 0,
            "step_wall_times_s": [0.75, 0.75, 0.75],
        }

    payload["schema_version"] = 3
    payload["config"]["power_window_s"] = 2.5
    for row in payload["results"]:
        for record in row["fpms"]:
            record["power"] = block(payload["dp"]["rank"])
    for group in payload["iteration_groups"]:
        for entry in group["rank_results"]:
            for record in entry["fpms"]:
                record["power"] = block(entry["dp_rank"])
    return payload


def _measurement_protocol(payload: dict[str, Any]) -> dict[str, Any]:
    """The producer's statement of its protocol. The two switches of the preparation are the resolved ones.

    The switch of the real prefix is on where a row of the payload has one, and that of the warm-up is the
    one of the ``kvwarm`` block.
    """
    warm = payload.get("kvwarm", {})
    return {
        "schema_version": 1,
        "content_identity": "coordinate_rank_slot_v1",
        "content_seed": "17",
        "synthetic_content": "random",
        "synthetic_pool_tag": "fake-pool-tag",
        "prompt_hash_encoding": "uint32_le",
        "independent_repetitions": 1,
        "timing_metric": "scheduler_wall_time",
        "execution_evidence": {
            "schema_version": 1,
            "sample_field": "benchmark_sample",
            "warmup_field": "warmup_evidence",
            "forward_index_scope": "rank_process",
            "timing_clock": "process_local_monotonic",
            "cudagraph_source": "ModelRunnerOutput.cudagraph_stats",
            "warmup_scope": "request_completion_and_existing_shape_validation",
        },
        "input_evidence_scope": "injected_prompt_token_ids",
        "unobserved": ["sampled_continuation_token_ids", "kv_cache_tensors"],
        "preparation": {
            "warmup_iterations": payload["config"]["warmup_iterations"],
            "prefill_real_seed": any(row["kv_seed_regime"] == "real_prefix" for row in payload["results"]),
            "decode_real_kv_warmup": warm.get("enabled", True),
            "giant_kv_threshold": warm.get("giant_kv_threshold", 765432),
            "giant_kv_repeats": warm.get("giant_kv_repeats", 3),
        },
    }


def _warmup_ledger(payload: dict[str, Any]) -> dict[str, Any]:
    """The warm-up records of a prefill payload: the global request, a discarded replica, two for a real prefix.

    A payload whose prefixes are fabricated has no record of a real prefix.
    """
    cached, eager = (copy.deepcopy(payload["results"][index]["point"]) for index in (1, 2))
    eager["sample_reasons"].append("eager_warmup")
    counters = dict.fromkeys(SCHEDULED_KEYS, 0)
    counters.update(num_decode_requests=1, sum_decode_kv_tokens=9, var_prefill_length=0.0, var_decode_kv_tokens=0.0)

    def record(kind: str, shape: dict[str, Any], start: int, validation: dict[str, Any], seen: Any) -> dict[str, Any]:
        return {
            "kind": kind,
            "requested_shape": shape,
            "forward_index_start": start,
            "forward_index_end": start + 7,
            "completed_points_before": 0,
            "status": "completed",
            "validation": validation,
            "observed_forward_count": 7,
            "first_scheduled_requests": copy.deepcopy(seen),
            "last_scheduled_requests": copy.deepcopy(seen),
        }

    unchecked = {"status": "not_performed", "reason": None}
    passed = {"status": "passed", "reason": None, "scope": "attention_dp_group", "failed_dp_rank": None}
    prefix = {"point": cached, "prompt_lengths": [39, 35]}
    records = [
        record("global", {"prompt_lengths": [9], "max_tokens": 7}, 1, unchecked, counters),
        record("eager_shape", eager, 11, passed, None),
    ]
    if payload["results"][1]["kv_seed_regime"] == "real_prefix":
        records.append(record("real_prefix_seed", prefix, 21, unchecked, None))
        records.append(record("real_prefix_shape", copy.deepcopy(prefix), 31, unchecked, None))
    return {"status": "recorded", "records": records}


def _add_passes(record: dict[str, Any], row: dict[str, Any], digest: Any, gpu_time: bool, prompts: bool) -> None:
    """The evidence block of one step record: its raw passes, each with its sample, and the estimate over them.

    A prefill record holds one pass. A decode record holds the admission pass and the steady ones. Where the
    record says its time is a median, they are three and the kept time is their upper median, which is the
    time the record already has; else the one steady pass is the kept one. The admission pass has read one
    token less per request than the first steady pass, whose counters the record keeps, and each later
    steady pass one token more than the pass before it.
    """
    point = row["point"]
    decode = point["point_type"] == contract.PHASE_DECODE
    median = "kvwarm_giant_median_of" in record
    wall = record["wall_time"]
    walls = [wall]
    if decode:
        walls = [wall * 2, wall * 1.5, wall, wall * 0.5] if median else [wall * 2, wall]
    driver = point["batch_size"] if decode else point["total_prefill_tokens"]
    padding = point["padding_tokens"] or 0
    if gpu_time:
        record["gpu_time"] = wall * 0.75
    passes = []
    for index, value in enumerate(walls):
        raw = {key: copy.deepcopy(record[key]) for key in ("version", "worker_id", "dp_rank", "counter_id")}
        raw["wall_time"] = value
        if gpu_time:
            raw["gpu_time"] = value * 0.75
        raw["scheduled_requests"] = copy.deepcopy(record["scheduled_requests"])
        raw["queued_requests"] = copy.deepcopy(record["queued_requests"])
        if decode:
            raw["scheduled_requests"]["sum_decode_kv_tokens"] += (index - 1) * point["batch_size"]
        start = 1000.5 + 16 * record["counter_id"] + index
        raw["benchmark_sample"] = {
            "sample_index": index,
            "forward_index": 16 * record["counter_id"] + index,
            "timing": {
                "basis": "inter_output" if decode and index else "schedule_to_output",
                "start_monotonic": start,
                "end_monotonic": start + value,
            },
            "cudagraph": {
                "status": "observed",
                "runtime_mode": point["expected_cudagraph_mode"],
                "num_unpadded_tokens": driver,
                "num_padded_tokens": driver + padding,
                "num_paddings": padding,
            },
        }
        if gpu_time:
            raw["benchmark_sample"]["gpu_timing"] = {"fake_inner_key": value * 0.75}
        passes.append(raw)
    recorded = {
        "status": "recorded",
        "requests": [
            {"slot": slot, "num_tokens": 11 + slot, "sha256": f"fake-prompt-digest-{slot}"}
            for slot in range(point["batch_size"])
        ],
        "sha256": "fake-prompts-digest",
    }
    record["benchmark_measurement"] = {
        "schema_version": 1,
        "point_key": f"fake-point-key-{record['counter_id']}",
        "dp_rank": record["dp_rank"],
        "prompts": recorded if prompts else {"status": "unavailable", "sha256": None, "requests": []},
        "preparation": {
            "grid_digest": digest,
            "completed_points_before": record["counter_id"] - 1,
            "kv_seed_regime": row["kv_seed_regime"],
            "warmup_records_before": 4,
        },
        "expected_internal_samples": len(walls),
        "raw_fpms": passes,
        "estimate": {
            "method": ("adjacent_upper_median" if median else "last_step") if decode else "single_step",
            "raw_sample_indices": list(range(1, len(walls))) if decode else [0],
        },
    }


def with_evidence(payload: dict[str, Any], *, gpu_time: bool = False) -> dict[str, Any]:
    """The evidence blocks: the producer's protocol, the warm-up ledger, the raw passes of every step record.

    The ledger of a prefill payload holds records; that of a decode payload is the one without any. The
    prompts of the last point are the form the producer writes where it could not record them. With
    ``gpu_time`` the file also holds the keys of the GPU clock, in the places of the rows, which the module
    docstring gives the origin of. Their values are made up, and so are the key inside
    ``benchmark_sample.gpu_timing`` and the keys of the diagnostics, a mapping of mappings that is empty in a
    decode payload.
    """
    prefill = payload["config"]["mode"] == contract.PHASE_PREFILL
    payload["measurement_protocol"] = _measurement_protocol(payload)
    payload["warmup_evidence"] = _warmup_ledger(payload) if prefill else {"status": "unavailable", "records": []}
    if gpu_time:
        payload["gpu_timing"] = {
            "requested": "auto",
            "status": "complete",
            "reason": None,
            "source": "fake_source",
            "timing_scope": "fake_timing_scope",
            "clock": "fake_clock_name",
            "span": "fake_span",
        }
        groups = {"fake_group": {"fake_counter": 3, "fake_other_counter": 0}, "fake_other_group": {"fake_counter": 1}}
        payload["gpu_timing_diagnostics"] = groups if prefill else {}
        for group in payload["iteration_groups"]:
            group["gpu_time"] = group["wall_time"] * 0.75
        payload["timing"]["measured_gpu_iteration_seconds"] = sum(
            group["gpu_time"] for group in payload["iteration_groups"]
        )
    rows = {row["point"]["benchmark_id"]: row for row in payload["results"]}
    for record in _records(payload):
        last = record["counter_id"] == len(rows) and len(rows) > 1
        _add_passes(record, rows[record["counter_id"]], payload["grid_digest"], gpu_time, prompts=not last)
    return payload


def with_failure(payload: dict[str, Any], *, measured: int = 2) -> dict[str, Any]:
    """A run that was aborted after ``measured`` points: the status, the text of the abort, the rows it kept."""
    _keep_rows(payload, measured)
    payload.update(status=contract.STATUS_FAILED, valid=False, usable=False, error="fake abort: the engine went away")
    return payload


def with_time_budget_stop(payload: dict[str, Any], *, measured: int = 2) -> dict[str, Any]:
    """A run whose time budget ended after ``measured`` points."""
    _keep_rows(payload, measured)
    payload.update(status=contract.STATUS_PARTIAL, valid=False, usable=True, stop_reason=contract.STOP_REASON_TIMEOUT)
    return payload


def with_failure_before_the_grid(payload: dict[str, Any]) -> dict[str, Any]:
    """A run that was aborted before its grid existed: no engine block, no digest, no limits in common, no row."""
    _keep_rows(payload, 0)
    del payload["engine"]
    payload.update(
        status=contract.STATUS_FAILED,
        valid=False,
        usable=False,
        error="fake abort: no grid was built",
        grid_digest=None,
        capacity={"common": None},
        coverage={"expected_points": 0, "completed_points": 0, "skipped_points": 0},
    )
    if "kvwarm" in payload:
        payload["kvwarm"].update(warm_eligible=None, dataset=None, stages=[], points_real_kv=0)
    return payload


def with_optional_keys(payload: dict[str, Any]) -> dict[str, Any]:
    """The keys a producer writes in some runs only. Every value, and every key inside ``engine.resolved``, is FAKE.

    ``engine.resolved`` is null in a result file on disk: the reply of a worker to the launcher's probe is
    held in the launcher's own file beside the merged one and in the document it serves. It is a mapping here,
    with keys of such a reply, so that the row for a file that holds one is met. The version of the producer
    is the null of a run that could not read it.
    """
    engine = payload["engine"]
    engine["versions"]["dynamo"] = None
    engine["attention"]["indexer"] = {"index_topk": 11, "index_n_heads": 3, "index_head_dim": 17}
    engine["resolved"] = {
        "worker_rank": 0,
        "dp_rank": payload["dp"]["rank"],
        "attention_backends": {"fake_layer": "FAKE_BACKEND"},
        "capture_errors": {},
    }
    if "kvwarm" in payload:
        payload["kvwarm"].update(
            points_gate_skipped=0,
            initialization_strategy="native_exact_context",
            capacity_fallbacks=[{"batch": 7, "depth": 715, "required_blocks": 1013, "usable_blocks": 997}],
        )
    else:
        engine["speculative"] = {
            "method": "fake_method",
            "model": "example-org/fake-draft-model",
            "num_speculative_tokens": 3,
            "draft_tensor_parallel_size": 1,
        }
    return payload


def _add_decode_point(payload: dict[str, Any], *, median: bool) -> None:
    """A second decode point with a real context, beside the one whose record holds a median.

    Its record holds a median too, or the one steady pass of a point that had no room for more.
    """
    row, group = copy.deepcopy(payload["results"][0]), copy.deepcopy(payload["iteration_groups"][0])
    for point in (row["point"], group["point"]):
        point.update(benchmark_id=2, total_kv_read_tokens=5012)
    group["benchmark_id"] = 2
    for record in _records({"results": [row], "iteration_groups": [group]}):
        record["counter_id"] = 2
        record["scheduled_requests"]["sum_decode_kv_tokens"] = 5012
        if not median:
            del record["kvwarm_giant_median_of"]
    payload["results"].append(row)
    payload["iteration_groups"].append(group)
    payload["coverage"].update(expected_points=2, completed_points=2)
    payload["kvwarm"]["points_real_kv"] = 2
    payload["timing"]["measured_iteration_seconds"] = sum(group["wall_time"] for group in payload["iteration_groups"])


def with_fabricated_first_point(payload: dict[str, Any]) -> dict[str, Any]:
    """A decode payload of one rank whose first point ran on a fabricated context, before one with a real context.

    The producer fabricates the context of a point that its warm-up did not cover, on one rank alone. The
    point reads more tokens than the repeat threshold, and its record says a median of three passes.
    """
    _add_decode_point(payload, median=True)
    deep = payload["kvwarm"]["giant_kv_threshold"] + 4
    stamps = {"kvwarm_real_kv": "kvwarm_fake_fallback"}
    for name in ("results", "iteration_groups"):
        point = payload[name][0]["point"]
        point["total_kv_read_tokens"] = deep
        point["sample_reasons"] = [stamps.get(reason, reason) for reason in point["sample_reasons"]]
    payload["results"][0]["kv_seed_regime"] = "fake_fallback"
    for record in _records(payload):
        if record["counter_id"] == 1:
            record["scheduled_requests"]["sum_decode_kv_tokens"] = deep
    payload["kvwarm"].update(points_real_kv=1, points_fake_fallback=1)
    return payload


# The fields a file without the engine block does not give, with the values of the built payloads.
_WITHOUT_ENGINE = {
    "target.backend_version": "0.0.0+fake",
    "target.model.path": MODEL_PATH,
    "target.layout.tp": 2,
    "target.layout.pp": 1,
    "target.layout.dp": 2,
    "target.layout.cp": 1,
    "engine.kv_cache_dtype": "auto",
}

# The shapes: a name, the payload, and what is bound besides ``bound_for``.
SHAPES: dict[str, tuple[Callable[[], dict[str, Any]], dict[str, Any]]] = {
    "prefill": (lambda: built_result("prefill"), {}),
    "decode": (lambda: built_result("decode"), {}),
    "decode, one rank": (lambda: built_result("decode", ranks=1), {}),
    "prefill, third rank of four on two nodes": (
        lambda: with_higher_rank_limits(built_result("prefill", rank=2, ranks=4)),
        {"target.layout.nodes": 2},
    ),
    "prefill, points of a manifest": (lambda: with_manifest_points(built_result("prefill")), _MANIFEST_BOUND),
    "prefill, uneven split": (lambda: with_uneven_split(built_result("prefill")), {}),
    "prefill, synthetic state": (lambda: with_synthetic_state(built_result("prefill")), {}),
    "decode, synthetic state": (lambda: with_synthetic_state(built_result("decode")), {}),
    "decode, warm-up off, evidence": (lambda: with_evidence(with_warmup_off(built_result("decode"))), {}),
    "decode, gate rejected, one rank": (lambda: with_gate_rejected(built_result("decode", ranks=1)), {}),
    "prefill, skipped point": (lambda: with_skipped_point(built_result("prefill")), {}),
    "decode, recurrent state": (lambda: with_recurrent_state(built_result("decode")), {}),
    "decode, recurrent state, mixed states, one rank": (
        lambda: with_recurrent_state(with_fabricated_first_point(built_result("decode", ranks=1))),
        {},
    ),
    "prefill, power": (lambda: with_power(built_result("prefill")), {}),
    "decode, power unavailable": (lambda: with_power(built_result("decode"), measured=False), {}),
    "prefill, evidence": (lambda: with_evidence(built_result("prefill")), {}),
    "prefill, evidence, synthetic state": (lambda: with_evidence(with_synthetic_state(built_result("prefill"))), {}),
    "decode, evidence": (lambda: with_evidence(built_result("decode")), {}),
    "prefill, GPU time": (lambda: with_evidence(built_result("prefill"), gpu_time=True), {}),
    "decode, GPU time": (lambda: with_evidence(built_result("decode"), gpu_time=True), {}),
    "prefill, failed": (lambda: with_failure(built_result("prefill")), {}),
    "prefill, partial": (lambda: with_time_budget_stop(built_result("prefill")), {}),
    "decode, failed before the grid": (lambda: with_failure_before_the_grid(built_result("decode")), _WITHOUT_ENGINE),
    "prefill, optional keys": (lambda: with_optional_keys(built_result("prefill")), {}),
    "decode, optional keys": (lambda: with_optional_keys(built_result("decode")), {}),
}


def _converted(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """A shape and its converted file."""
    factory, more = SHAPES[name]
    source = factory()
    return source, convert_result(source, request_from_result(source, bound_for(source, more)))


def _refusal(source: dict[str, Any], more: dict[str, Any] | None = None) -> str:
    """The text with which the converter refuses a source."""
    with pytest.raises(ValueError) as refusal:
        convert_result(source, request_from_result(source, bound_for(source, more)))
    return str(refusal.value)


class _Bound(dict[str, Any]):
    """What an edit of a payload returns to have further request fields bound for the edited payload."""


def _edited(name: str, edit: Callable[[dict[str, Any]], Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A shape after an edit of its payload, and what is bound for it besides ``bound_for``."""
    factory, more = SHAPES[name]
    source = factory()
    further = edit(source)
    return source, {**more, **(further if isinstance(further, _Bound) else {})}


def _with_what_the_file_lacks(source: dict[str, Any], more: dict[str, Any]) -> dict[str, Any]:
    """``more`` and the fields of ``_WITHOUT_ENGINE`` that no key of the file states."""
    stated = {place for path in leaf_paths(source) for place, _ in _places(path)}
    lacking = {field: value for field, value in _WITHOUT_ENGINE.items() if f"request.{field}" not in stated}
    return {**lacking, **more}


def _without_field(document: dict[str, Any], field: str) -> None:
    *blocks, key = field.split(".")
    del values_at(document, ".".join(blocks))[0][key]


# ---------------------------------------------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------------------------------------------


def test_a_pattern_has_one_row_and_a_note_says_what_the_row_does() -> None:
    patterns = [row[0] for row in KEY_MAP]
    assert len(patterns) == len(set(patterns))
    for source, kind, target, note in KEY_MAP:
        assert kind in (FIELD, NATIVE, DROP, GAP, AS), source
        assert note, source
        assert (target is None) == (kind == DROP), source
        if kind == FIELD:
            assert note.split(":")[0] in ("same", "translated", "held"), source
    for source, target, note in ALSO:
        assert note.split(":")[0] in ("same", "translated"), (source, target)
        assert row_of(source) is not None, source


def test_every_translated_row_has_a_rule_and_every_held_row_a_check() -> None:
    translated = {(row[0], row[2]) for row in KEY_MAP if row[1] == FIELD and row[3].startswith("translated")}
    translated |= {(source, target) for source, target, note in ALSO if note.startswith("translated")}
    assert translated == set(_RULES)
    assert {row[0] for row in KEY_MAP if row[1] == FIELD and row[3].startswith("held")} == set(_HELD)
    # A check of a carried row is on a key that has a row, and that row is not a held one.
    assert all(row_of(key) is not None for key in _CHECKS) and set(_CHECKS).isdisjoint(_HELD)


@pytest.mark.parametrize("name", list(SHAPES))
def test_every_key_of_a_built_payload_has_one_row(name: str) -> None:
    without = [path for path in leaf_paths(SHAPES[name][0]()) if row_of(path) is None]
    assert without == []


def test_every_row_is_met_by_a_built_payload() -> None:
    paths = {path for factory, _ in SHAPES.values() for path in leaf_paths(factory())}
    met = {row_of(path)[0] for path in paths}
    for row in KEY_MAP:
        if row[1] == AS and any(path.startswith(row[0][:-2]) for path in paths):
            met.add(row[0])
    # The producer stops reading the engine block at a failure, so a file with ``engine.capture_error`` lacks
    # a sub-block that the rows read and is refused: the payload of the ``NO_PLACE`` case holds the key.
    assert sorted({row[0] for row in KEY_MAP} - met) == ["engine.capture_error"]
    assert "engine.capture_error" in leaf_paths(with_capture_error(built_result("prefill"), failed_at="versions"))
    assert {source for source, _, _ in ALSO} <= paths


def test_the_gaps_are_the_listed_ones() -> None:
    assert tuple(row[0] for row in KEY_MAP if row[1] == GAP) == GAPS


def test_the_rows_that_stand_for_every_key_below_them_are_the_listed_ones() -> None:
    assert sorted((row[0], row[1]) for row in KEY_MAP if row[0].endswith(".*")) == sorted(WILDCARD_ROWS)
    assert all(row[0].endswith(".*") for row in KEY_MAP if row[1] == AS)
    assert not [row[0] for row in KEY_MAP if row[1] == DROP and row[0].endswith(".*")]


def test_a_made_up_key_has_a_row_only_below_a_listed_pattern() -> None:
    assert row_of("made_up_key") is None
    carried = set()
    for factory, _ in SHAPES.values():
        for path in leaf_paths(factory()):
            tokens = _tokens(path)
            for cut in range(1, len(tokens)):
                if tokens[cut] == "[]":
                    continue
                made_up = re.sub(r"\.\[\]", "[]", ".".join((*tokens[:cut], "made_up_key")))
                row = row_of(made_up)
                if row is not None:
                    assert row[0].endswith(".*"), (made_up, row[0])
                    carried.add(row[0])
    assert carried == {pattern for pattern, kind in WILDCARD_ROWS if kind != AS}


def test_a_native_row_names_the_place_by_rule() -> None:
    for source, kind, target, _ in KEY_MAP:
        if kind == NATIVE:
            assert target == f"engine.native.{source.removesuffix('.*').removeprefix('engine.')}", source
    for source, target, _ in ALSO:
        if target.startswith("engine.native."):
            assert target == f"engine.native.{source.removeprefix('engine.')}", source


def test_the_power_keys_are_those_of_the_built_block() -> None:
    for measured in (True, False):
        payload = with_power(built_result("prefill"), measured=measured)
        assert all(tuple(record["power"]) == POWER_KEYS for record in _records(payload))
    assert payload["schema_version"] == 3


def test_the_built_base_payloads_hold_the_keys_their_builders_name() -> None:
    prefill, decode = built_result("prefill"), built_result("decode")
    assert set(key_paths(decode)) - set(key_paths(prefill)) == {
        "kvwarm",
        *(f"kvwarm.{key}" for key in ("enabled", "warm_eligible", "skip_reason", "dataset", "stages")),
        *(f"kvwarm.dataset.{key}" for key in ("path", "sha256", "collection_pool", "conversations")),
        *(f"kvwarm.stages[].{key}" for key in ("batch", "depth", "build_seconds")),
        *(
            f"kvwarm.{key}"
            for key in ("points_real_kv", "points_fake_fallback", "giant_kv_threshold", "giant_kv_repeats")
        ),
        *(f"{_RECORD}.{key}" for key in ("kvwarm_giant_median_of", "kvwarm_steady_sample")),
        *(
            f"iteration_groups[].rank_results[].fpms[].{key}"
            for key in ("kvwarm_giant_median_of", "kvwarm_steady_sample")
        ),
    }
    assert set(key_paths(prefill)) <= set(key_paths(decode))


# ---------------------------------------------------------------------------------------------------------------
# A converted file
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(SHAPES))
def test_a_converted_result_is_accepted(name: str) -> None:
    _, result = _converted(name)
    contract.validate_result(result)
    contract.validate_result(result, StandInRules())
    contract.read_request(result["request"])
    assert contract.request_refusals(OPTIONS_TABLE, result["request"]) == []


def _left_out(place: str, source: dict[str, Any]) -> bool:
    """Whether the block of a place is left out: a source block that is absent or null gives no block."""
    return (place.startswith("engine.") and "engine" not in source) or (
        place.startswith("grid.") and source["grid_digest"] is None
    )


# The rows whose rule gives no key for a value: a null, or a switch that is off. The regime word of a skipped
# point, whose rule gives no key for ``NO_STATE_WORD``, is not among them: no shape holds such a point.
NO_VALUE_ROWS = (
    "config.randomize_kda_state",
    "config.hybrid_live_state",
    "synchronization.port",
    f"{_POINT}.partition",
    f"{_POINT}.rows",
)


@pytest.mark.parametrize("name", list(SHAPES))
def test_a_converted_result_holds_what_the_rows_say(name: str) -> None:
    source, result = _converted(name)
    for path in leaf_paths(source):
        row = row_of(path)
        wanted = values_at(source, path)
        for place, (pattern, target) in _places(path):
            if _left_out(place, source):
                assert place.split(".")[0] not in result, path
                continue
            found = values_at(result, place)
            relation = {also[:2]: also[2] for also in ALSO}.get((pattern, target), row[3]).split(":")[0]
            if row[1] == NATIVE or relation == "same":
                assert found == wanted, (path, place)
            elif pattern in NO_VALUE_ROWS:
                switches = [source["config"][key] for key in ("randomize_kda_state", "hybrid_live_state")]
                given = switches if pattern.startswith("config.") else wanted
                count = min(1, sum(bool(value) for value in given)) if pattern.startswith("config.") else None
                assert len(found) == (count if count is not None else sum(value is not None for value in given)), path
            else:
                assert len(found) == (1 if "[]" not in place else len(wanted)), (path, place)
        if row[1] in (DROP, GAP) or (row[1] == FIELD and row[3].startswith("held")):
            # The value is in no place: not where the source has it, and not under engine.native.
            assert values_at(result, f"engine.native.{path.removeprefix('engine.')}") == [], path
            if path not in {place for other in leaf_paths(source) for place, _ in _places(other)}:
                assert values_at(result, path) == [], path


def test_what_no_row_gives_is_what_the_table_names() -> None:
    covered = set()
    for name in SHAPES:
        source, result = _converted(name)
        placed = {
            place for path in leaf_paths(source) for place, _ in _places(path) if not place.startswith("request.")
        }
        for leaf in leaf_paths(result):
            if any(leaf == place or leaf.startswith((f"{place}.", f"{place}[")) for place in placed):
                continue
            named = [
                place for place in NOT_IN_A_RESULT_FILE if leaf == place or leaf.startswith((f"{place}.", f"{place}["))
            ]
            assert named, (name, leaf)
            covered.update(named)
    assert covered == set(NOT_IN_A_RESULT_FILE)
    assert set(NOT_IN_A_RESULT_FILE.values()) == {"bound", "computed", "constant", "argument"}
    # Three of the origins, shown on two conversions of one file: a bound field follows the caller, the
    # argument is the engine line, and a constant is the same whatever the caller gives.
    source = built_result("prefill")
    plain = convert_result(source, request_from_result(source, bound_for(source)))
    other_bound = bound_for(source, {"run.cell_id": "fake-cell-0002"})
    other = convert_result(source, request_from_result(source, other_bound), argv=["fake-engine", "--fake-flag"])
    assert NOT_IN_A_RESULT_FILE["run.cell_id"] == "bound"
    assert (plain["run"]["cell_id"], other["run"]["cell_id"]) == ("fake-cell-0001", "fake-cell-0002")
    assert NOT_IN_A_RESULT_FILE["engine.argv"] == "argument"
    assert (plain["engine"]["argv"], other["engine"]["argv"]) == ([], ["fake-engine", "--fake-flag"])
    assert NOT_IN_A_RESULT_FILE["engine.host"] == "constant"
    assert (
        plain["engine"]["host"] == other["engine"]["host"] == dict.fromkeys(("gpu_model", "gpu_count", "torch", "cuda"))
    )


@pytest.mark.parametrize("name", list(SHAPES))
def test_the_protocol_block_of_a_phase_contradicts_no_record(name: str) -> None:
    _, result = _converted(name)
    for row in result["results"]:
        block = result["protocol"][row["point"]["point_type"]]
        for record in row["fpms"]:
            estimate = record["estimate"]
            if row["point"]["point_type"] == contract.PHASE_PREFILL:
                assert block["samples"] == len(record["samples"])
            else:
                shown = (block["raw_steps"], block["kept_steps"], block["reduction"])
                assert shown == (len(record["samples"]), estimate["sample_indices"], estimate["method"])
            assert block["basis"] in (
                None,
                *(record["samples"][index]["basis"] for index in estimate["sample_indices"]),
            )
    assert [phase for phase in contract.PHASES if phase in result["protocol"]] == result["request"]["workload"][
        "phases"
    ]


def test_the_planned_graph_keys_follow_from_the_capture_lists() -> None:
    # A point between two capture sizes is padded up to the next one; each phase has its own sizes and mode.
    sizes = _cudagraph()
    between = {"point_type": "prefill", "total_prefill_tokens": 23, "batch_size": 2}
    assert planned_graph(between, sizes) == {
        "expected_cudagraph_mode": "PIECEWISE",
        "expected_capture_size": 63,
        "padding_tokens": 40,
    }
    between = {"point_type": "decode", "total_prefill_tokens": 0, "batch_size": 5}
    assert planned_graph(between, sizes) == {
        "expected_cudagraph_mode": "FULL",
        "expected_capture_size": 7,
        "padding_tokens": 2,
    }
    # 64 lies above the largest decode size and below the largest prefill size.
    above = {"point_type": "decode", "total_prefill_tokens": 0, "batch_size": 64}
    assert planned_graph(above, sizes) == {
        "expected_cudagraph_mode": "NONE",
        "expected_capture_size": None,
        "padding_tokens": None,
    }
    below = {"point_type": "prefill", "total_prefill_tokens": 64, "batch_size": 1}
    assert planned_graph(below, sizes) == {
        "expected_cudagraph_mode": "PIECEWISE",
        "expected_capture_size": 189,
        "padding_tokens": 125,
    }
    for name in SHAPES:
        source, result = _converted(name)
        graph_keys = ("expected_cudagraph_mode", "expected_capture_size", "padding_tokens")
        for point in _all_points(source):
            assert planned_graph(point, source["cudagraph"]) == {key: point[key] for key in graph_keys}
        if "engine" not in result:
            continue
        # The dropped keys follow from the converted file too.
        kept = {
            "prefill_capture_sizes": result["engine"]["graphs"]["prefill_token_sizes"],
            "decode_capture_sizes": result["engine"]["graphs"]["decode_batch_sizes"],
            **{key: result["engine"]["native"]["cudagraph"][key] for key in ("prefill_mode", "decode_mode")},
        }
        for before, after in zip(source["results"], result["results"], strict=True):
            assert planned_graph(after["point"], kept) == {key: before["point"][key] for key in graph_keys}


def test_a_null_split_key_is_left_out() -> None:
    _, result = _converted("prefill")
    assert all("partition" not in point and "rows" not in point for point in _all_points(result))
    record = result["results"][0]["fpms"][0]
    record["scheduled_requests"]["sum_prefill_tokens"] += 1
    not_the_totals = r"^result\.results\[0\]\.fpms\[0\]\.scheduled_requests: "
    with pytest.raises(ValueError, match=not_the_totals):
        contract.validate_result(result)
    # A null split key names no split, as a key that is left out does: the counters of the record are held to
    # the totals of the point all the same.
    result["results"][0]["point"]["partition"] = None
    with pytest.raises(ValueError, match=not_the_totals):
        contract.validate_result(result)
    # A split key with a value says that the requests of the point differ, and the counters are then not held
    # to the totals.
    result["results"][0]["point"]["partition"] = [1]
    contract.validate_result(result)


# ---------------------------------------------------------------------------------------------------------------
# What each shape shows
# ---------------------------------------------------------------------------------------------------------------


def _restated(record: dict[str, Any], method: str) -> None:
    """A record of a file without raw passes: one sample that restates the kept value."""
    sample = {"index": 0, "wall_time": record["wall_time"], "basis": None, "start": None, "end": None, "graph": None}
    assert record["samples"] == [sample]
    assert record["estimate"] == {"method": method, "sample_indices": [0], "spread": None, "repeats": 0}


def _shows_prefill(source: dict[str, Any], result: dict[str, Any]) -> None:
    assert (result["schema"], result["schema_version"]) == (contract.RESULT_SCHEMA, 4)
    assert (result["valid"], result["error"], result["errors"]) == (True, None, [])
    assert result["request"]["workload"] == {
        "phases": ["prefill"],
        "imbalanced": False,
        "points": {
            "caps": {
                "prefill_new_token_samples": 61,
                "prefill_cached_token_samples": 17,
                "prefill_batch_size_samples": 5,
                "decode_context_token_samples": 131,
                "decode_batch_size_samples": 127,
                "decode_max_batch_size": None,
            }
        },
    }
    assert result["request"]["run"]["output_path"] == OUTPUT_PATH
    assert result["request"]["measurement"] == {"warmup_iterations": 7, "on_point_failure": "skip"}
    assert result["request"]["engine"]["options"] == {BACKEND: {"sync_port_base": _SYNC_PORT_BASE}}
    assert {"content", "state"}.isdisjoint(result["request"])
    assert (result["run"]["started_at"], result["run"]["completed_at"]) == (
        "1970-01-01T00:00:01Z",
        "1970-01-01T00:01:41Z",
    )
    assert result["run"]["elapsed_seconds"] == 99.5 > result["run"]["measured_seconds"] > 0
    assert result["producer"] == {
        "name": "dynamo.vllm",
        "version": "0.0.0+fake.dynamo",
        "backend": "vllm",
        "variant": None,
    }
    engine = result["engine"]
    assert (engine["name"], engine["version"], engine["build"]) == ("vllm", "0.0.0+fake", "fake-commit")
    assert engine["layout"] == {
        "tp": 2,
        "pp": 1,
        "dp": 2,
        "cp": 1,
        "moe_tp": 1,
        "moe_ep": 2,
        "dp_rank": 0,
        "dp_size": 2,
    }
    assert engine["limits"] == {
        "max_num_batched_tokens": 7001,
        "max_num_seqs": 77,
        "context_length": 9001,
        "max_kv_tokens": 1009 * 13,
        "kv_block_tokens": 13,
        "scope": "common_minimum",
    }
    assert engine["graphs"] == {
        "decode_batch_sizes": [3, 7, 21, 63],
        "prefill_token_sizes": [3, 7, 21, 63, 189],
        "resolution": "configured",
    }
    assert engine["model"]["dtype"] == "float16"
    assert engine["kv_cache"] == {"dtype": "auto", "stored_dtype": "bfloat16", "argument": "auto", "prefix_cache": True}
    native = engine["native"]
    assert native["limits"] == {
        "max_num_scheduled_tokens": 7001,
        "max_num_running_reqs": 77,
        "max_model_len": 9001,
        "configured_max_batch_size": 77,
        "feasible_max_batch_size": 77,
    }
    assert set(native["kv_cache"]) == {"groups", "kv_cache_layout"}
    assert native["kv_cache"]["groups"] == [
        {key: value for key, value in group.items() if key != "dtype"}
        for group in source["engine"]["kv_cache"]["groups"]
    ]
    assert [group["head_size"] for group in native["kv_cache"]["groups"]] == [17, 19]
    assert native["synchronization"] == {"coordinator_rank": 0, "port": 30305}
    assert result["grid"] == {
        "digest": "fake-grid-digest",
        "source": "generated",
        "rules": {"name": "dynamo.vllm", "version": 1},
        "inputs": {},
        "expected_points": 4,
        "missing_phases": [],
        "excluded": [],
    }
    protocol = result["protocol"]
    assert protocol["content"] == {
        "source": "seeded_token_ids",
        "seed": "0",
        "identity": None,
        "token_range": {"vocab_size": 54321},
        "dataset": None,
    }
    assert protocol["ranks"] == {"alignment": "barrier"}
    assert protocol["warmup"] == {"iterations": 7, "prompt_tokens": None}
    assert protocol["timing"] == {
        "metric": "wall_time",
        "clock": "host",
        "requested": "host",
        "status": "unavailable",
        "reason": None,
    }
    assert protocol["state"] == {
        "prefill_prefix": {"requested": "auto", "resolved": "real", "method": None, "reason": None},
        "decode_context": {"requested": "auto", "resolved": None, "method": None, "reason": None},
    }
    assert protocol["prefill"] == {"samples": 1, "basis": None}
    assert "decode" not in protocol
    states = [(row["state"], row["state_method"]) for row in result["results"]]
    assert states == [("not_applicable", None), ("real", "real_prefix")] * 2
    for record in _records(result):
        _restated(record, "single_sample")
    assert [group["wall_time"] for group in result["iteration_groups"]] == [
        group["wall_time"] for group in source["iteration_groups"]
    ]


def _shows_decode(source: dict[str, Any], result: dict[str, Any]) -> None:
    request = result["request"]
    assert request["workload"]["phases"] == ["decode"]
    assert request["state"] == {"decode_context": "auto"}
    assert request["measurement"]["decode_repeats"] == 3
    assert request["engine"]["options"] == {
        BACKEND: {"repeat_threshold_tokens": 765432, "sync_port_base": _SYNC_PORT_BASE}
    }
    assert [(row["state"], row["state_method"]) for row in result["results"]] == [("real", "real_kv")]
    state = result["protocol"]["state"]
    assert state["decode_context"] == {"requested": "auto", "resolved": "real", "method": None, "reason": None}
    assert state["prefill_prefix"]["resolved"] is None
    assert result["protocol"]["content"]["dataset"] == source["kvwarm"]["dataset"]
    assert result["engine"]["native"]["kvwarm"] == {
        "stages": [
            {"batch": 7, "depth": 715, "build_seconds": 1.25},
            {"batch": 3, "depth": 1001, "build_seconds": 0.75},
        ],
        "giant_kv_threshold": 765432,
        "giant_kv_repeats": 3,
    }
    # The record says its time is the median of three passes, and the file holds none of them.
    for record in _records(result):
        _restated(record, KEPT_VALUE_ONLY)
    assert result["protocol"]["decode"] == {
        "raw_steps": 1,
        "kept_steps": [0],
        "reduction": KEPT_VALUE_ONLY,
        "basis": None,
    }
    assert "prefill" not in result["protocol"]


def _shows_one_rank(source: dict[str, Any], result: dict[str, Any]) -> None:
    assert result["engine"]["limits"]["scope"] == "identical"
    assert result["engine"]["layout"]["dp_size"] == result["engine"]["layout"]["moe_ep"] == 1
    assert result["protocol"]["ranks"] == {"alignment": None}
    assert "sync_port_base" not in result["request"]["engine"]["options"][BACKEND]
    assert result["engine"]["native"]["synchronization"] == {"coordinator_rank": 0, "port": None}


def _shows_more_than_one_node(source: dict[str, Any], result: dict[str, Any]) -> None:
    assert source["config"]["output_path"] == "/fake-results/fake-benchmark_dp2.json"
    assert result["request"]["run"]["output_path"] == OUTPUT_PATH
    layout = result["engine"]["layout"]
    assert (layout["dp_rank"], layout["dp_size"], layout["dp"], layout["moe_ep"]) == (2, 4, 4, 4)
    assert result["request"]["target"]["layout"]["nodes"] == 2 and "nodes" not in layout
    assert all(record["dp_rank"] == 2 for row in result["results"] for record in row["fpms"])
    assert [entry["dp_rank"] for entry in result["iteration_groups"][0]["rank_results"]] == [0, 1, 2, 3]
    # The limits of the block are those that all ranks agreed on. The rank's own lie above them here.
    limits = result["engine"]["limits"]
    assert (limits["max_num_batched_tokens"], limits["max_num_seqs"], limits["context_length"]) == (7001, 77, 9001)
    assert result["engine"]["native"]["limits"] == {
        "max_num_scheduled_tokens": 7003,
        "max_num_running_reqs": 79,
        "max_model_len": 9011,
        "configured_max_batch_size": 79,
        "feasible_max_batch_size": 77,
    }


def _shows_manifest_points(source: dict[str, Any], result: dict[str, Any]) -> None:
    points = result["request"]["workload"]["points"]
    assert (points["source"], points["manifest"]) == ("manifest", "fake manifest text")
    assert result["grid"]["source"] == "manifest"
    # The producer aborts a run on the points of a manifest at the first point it cannot measure.
    assert result["request"]["measurement"]["on_point_failure"] == "stop"
    reasons = [row["point"]["sample_reasons"] for row in result["results"]]
    assert reasons == [["explicit"], ["explicit", "prefill_real_seed"]] * 2


def _shows_uneven_split(source: dict[str, Any], result: dict[str, Any]) -> None:
    point = result["results"][1]["point"]
    assert point["partition"] == {"axis": "new", "high_count": 1, "fraction": 0.5}
    assert point["rows"] == [[13, 26], [9, 26]]
    assert result["iteration_groups"][1]["point"] == point
    assert all("partition" not in row["point"] for row in result["results"] if row is not result["results"][1])
    assert result["request"]["workload"]["imbalanced"] is True
    # The variance of the uneven point is in the source and in no place of the converted file.
    assert source["results"][1]["fpms"][0]["scheduled_requests"]["var_prefill_length"] == 4.0
    assert all(tuple(record["scheduled_requests"]) == COUNTER_KEYS for record in _records(result))


def _shows_synthetic_prefill(source: dict[str, Any], result: dict[str, Any]) -> None:
    states = [(row["state"], row["state_method"]) for row in result["results"]]
    assert states == [("not_applicable", None), ("synthetic", "fake_prefix")] * 2
    assert result["protocol"]["state"]["prefill_prefix"]["resolved"] == "synthetic"
    # A request that asks for a real prefix by name is not answered by this file.
    asked = request_from_result(source, bound_for(source, {"state.prefill_prefix": "real"}))
    with pytest.raises(ValueError, match=r"^result\.protocol\.state\.prefill_prefix\.resolved: "):
        contract.validate_result(convert_result(source, asked))


def _shows_synthetic_decode(source: dict[str, Any], result: dict[str, Any]) -> None:
    assert [(row["state"], row["state_method"]) for row in result["results"]] == [("synthetic", "fake_fallback")]
    assert result["protocol"]["state"]["decode_context"]["resolved"] == "synthetic"
    for record in _records(result):
        _restated(record, "single_sample")
    assert result["protocol"]["decode"]["reduction"] == "single_sample"


def _shows_warmup_off(source: dict[str, Any], result: dict[str, Any]) -> None:
    assert result["request"]["state"] == {"prefill_prefix": "synthetic", "decode_context": "synthetic"}
    assert [(row["state"], row["state_method"]) for row in result["results"]] == [("synthetic", "legacy")]
    assert result["protocol"]["state"]["decode_context"] == {
        "requested": "synthetic",
        "resolved": "synthetic",
        "method": None,
        "reason": "flag_off",
    }
    assert result["protocol"]["content"]["dataset"] is None
    native = result["engine"]["native"]
    assert native["kvwarm"] == {"stages": [], "giant_kv_threshold": 765432, "giant_kv_repeats": 3}
    assert native["measurement_protocol"]["preparation"]["decode_real_kv_warmup"] is False
    # The record of the point holds the admission pass and one steady pass, and the steady pass is kept.
    assert result["protocol"]["decode"] == {
        "raw_steps": 2,
        "kept_steps": [1],
        "reduction": "single_sample",
        "basis": "inter_output",
    }
    record = result["results"][0]["fpms"][0]
    assert [sample["wall_time"] for sample in record["samples"]] == [record["wall_time"] * 2, record["wall_time"]]
    assert record["estimate"] == {"method": "single_sample", "sample_indices": [1], "spread": None, "repeats": 0}


def _shows_gate_rejected(source: dict[str, Any], result: dict[str, Any]) -> None:
    reason = "moe_tp_balanced_by_construction"
    # The warm-up was switched on and the producer's gate rejected it: the echo says the word that was asked.
    assert result["request"]["state"] == {"decode_context": "auto"}
    assert [(row["state"], row["state_method"]) for row in result["results"]] == [("synthetic", f"skip:{reason}")]
    assert result["protocol"]["state"]["decode_context"] == {
        "requested": "auto",
        "resolved": "synthetic",
        "method": None,
        "reason": reason,
    }
    assert result["protocol"]["content"]["dataset"] is None
    assert result["engine"]["native"]["kvwarm"] == {"stages": [], "giant_kv_threshold": 765432, "giant_kv_repeats": 3}
    for record in _records(result):
        _restated(record, "single_sample")


def _shows_skipped_point(source: dict[str, Any], result: dict[str, Any]) -> None:
    point = {
        key: value
        for key, value in source["skipped_points"][0]["point"].items()
        if row_of(f"{_POINT}.{key}")[1] == FIELD
    }
    del point["partition"], point["rows"]
    assert result["skipped_points"] == [
        {
            "point": point,
            "reason": "vllm:prefill_injection_failed",
            "detail": "prefill_injection_failed",
            "state": "real",
            "state_method": "real_prefix",
        }
    ]
    assert result["coverage"] == {"expected_points": 4, "completed_points": 3, "skipped_points": 1}
    # The producer calls a complete file with a skipped point invalid; the result ties the key to the status.
    assert (source["valid"], result["valid"], result["status"]) == (False, True, "complete")
    assert result["request"]["measurement"]["on_point_failure"] == "skip"


def _shows_recurrent_state(source: dict[str, Any], result: dict[str, Any]) -> None:
    assert result["request"]["engine"]["options"][BACKEND]["recurrent_state"] == "random"
    assert result["engine"]["native"]["recurrent_state"] == source["recurrent_state"]
    states = [(row["state"], row["state_method"]) for row in result["results"]]
    if len(source["results"]) == 1:
        assert states == [("real", "real_attention_kv_random_kda")]
    else:
        # The first point ran on a fabricated context and the second on a real one: the run resolved to real.
        assert states == [
            ("synthetic", "fake_attention_kv_random_kda"),
            ("real", "real_attention_kv_random_kda"),
        ]
    assert result["protocol"]["state"]["decode_context"]["resolved"] == "real"


def _shows_power(source: dict[str, Any], result: dict[str, Any]) -> None:
    assert source["schema_version"] == 3 and result["schema_version"] == 4
    assert result["request"]["measurement"]["power_window_seconds"] == 2.5
    assert [record["power"] for record in _records(result)] == [record["power"] for record in _records(source)]


def _shows_evidence(source: dict[str, Any], result: dict[str, Any]) -> None:
    request = result["request"]
    prefill = source["config"]["mode"] == contract.PHASE_PREFILL
    assert request["content"] == {"seed": "17", "source": "seeded_token_ids"}
    # The switch of the real prefix as the producer resolved it: on in the prefill payload, whose cached
    # points have a real prefix, and off in the decode payload.
    assert request["state"]["prefill_prefix"] == ("real" if prefill else "synthetic")
    assert request["engine"]["options"][BACKEND]["content_pool_tag"] == "fake-pool-tag"
    content = result["protocol"]["content"]
    assert (content["seed"], content["identity"]) == ("17", "coordinate_rank_slot_v1")
    native = result["engine"]["native"]["measurement_protocol"]
    assert native["execution_evidence"] == source["measurement_protocol"]["execution_evidence"]
    assert native["preparation"] == source["measurement_protocol"]["preparation"]
    for record, original in zip(_records(result), _records(source), strict=True):
        passes = original["benchmark_measurement"]["raw_fpms"]
        assert record["samples"] == [
            {
                "index": index,
                "wall_time": raw["wall_time"],
                "basis": raw["benchmark_sample"]["timing"]["basis"],
                "start": raw["benchmark_sample"]["timing"]["start_monotonic"],
                "end": raw["benchmark_sample"]["timing"]["end_monotonic"],
                "graph": raw["benchmark_sample"]["cudagraph"]["runtime_mode"],
                **({"gpu_time": raw["gpu_time"]} if "gpu_time" in raw else {}),
            }
            for index, raw in enumerate(passes)
        ]
        assert "benchmark_measurement" not in record
        assert all("scheduled_requests" not in sample for sample in record["samples"])
    if prefill:
        assert result["protocol"]["prefill"] == {"samples": 1, "basis": "schedule_to_output"}
        assert result["results"][0]["fpms"][0]["estimate"]["method"] == "single_sample"
        ledger = result["warmup_evidence"]
        assert [record["kind"] for record in ledger["records"]] == [
            "global",
            "eager_shape",
            "real_prefix_seed",
            "real_prefix_shape",
        ]
        assert ledger["records"][0] == source["warmup_evidence"]["records"][0]
        # A point inside the ledger is converted as a point is: without the graph keys and the null split keys.
        assert set(ledger["records"][1]["requested_shape"]) == set(result["results"][0]["point"])
        assert set(ledger["records"][2]["requested_shape"]) == {"point", "prompt_lengths"}
        assert set(ledger["records"][2]["requested_shape"]["point"]) == set(result["results"][0]["point"])
    else:
        assert result["warmup_evidence"] == {"status": "unavailable", "records": []}
        assert result["protocol"]["decode"] == {
            "raw_steps": 4,
            "kept_steps": [1, 2, 3],
            "reduction": "upper_median",
            "basis": "inter_output",
        }
        record = result["results"][0]["fpms"][0]
        # The counters of the record are those of the first steady pass. Those of the other passes, which
        # read less and more, are in the source and in no place of the converted file.
        passes = source["results"][0]["fpms"][0]["benchmark_measurement"]["raw_fpms"]
        assert [raw["scheduled_requests"]["sum_decode_kv_tokens"] for raw in passes] == [4998, 5005, 5012, 5019]
        assert record["scheduled_requests"]["sum_decode_kv_tokens"] == 5005
        metric = result["protocol"]["timing"]["metric"]
        kept = [sample[metric] for sample in record["samples"][1:]]
        assert record[metric] == sorted(kept)[1]
        assert record["estimate"] == {
            "method": "upper_median",
            "sample_indices": [1, 2, 3],
            "spread": contract.estimate_spread(kept, record[metric]),
            "repeats": 0,
        }
        assert record["estimate"]["spread"] == pytest.approx(1.0)


def _shows_synthetic_evidence(source: dict[str, Any], result: dict[str, Any]) -> None:
    assert result["request"]["state"] == {"prefill_prefix": "synthetic"}
    assert result["protocol"]["state"]["prefill_prefix"] == {
        "requested": "synthetic",
        "resolved": "synthetic",
        "method": None,
        "reason": None,
    }
    assert result["engine"]["native"]["measurement_protocol"]["preparation"] == {
        "warmup_iterations": 7,
        "prefill_real_seed": False,
        "decode_real_kv_warmup": True,
        "giant_kv_threshold": 765432,
        "giant_kv_repeats": 3,
    }
    # No prefix was staged, so the ledger has no record of one.
    assert [record["kind"] for record in result["warmup_evidence"]["records"]] == ["global", "eager_shape"]


def _shows_gpu_time(source: dict[str, Any], result: dict[str, Any]) -> None:
    _shows_evidence(source, result)
    assert result["request"]["measurement"]["clock"] == "auto"
    assert result["protocol"]["timing"] == {
        "metric": "gpu_time",
        "clock": "gpu",
        "requested": "auto",
        "status": "complete",
        "reason": None,
    }
    native = result["engine"]["native"]
    # The diagnostics are a mapping of mappings, which is empty in the decode payload.
    assert native["gpu_timing_diagnostics"] == source["gpu_timing_diagnostics"]
    assert all(isinstance(group, dict) for group in native["gpu_timing_diagnostics"].values())
    assert bool(native["gpu_timing_diagnostics"]) is (source["config"]["mode"] == contract.PHASE_PREFILL)
    # The four words of the block beside the three with a place of their own, and the number beside the
    # measured seconds, stand under engine.native. A group holds its GPU time beside its wall time.
    assert native["gpu_timing"] == {
        "source": "fake_source",
        "timing_scope": "fake_timing_scope",
        "clock": "fake_clock_name",
        "span": "fake_span",
    }
    assert native["timing"] == {"measured_gpu_iteration_seconds": source["timing"]["measured_gpu_iteration_seconds"]}
    assert [group["gpu_time"] for group in result["iteration_groups"]] == [
        group["wall_time"] * 0.75 for group in source["iteration_groups"]
    ]
    for record in _records(result):
        assert record["gpu_time"] == record["wall_time"] * 0.75
        assert all(sample["gpu_time"] == sample["wall_time"] * 0.75 for sample in record["samples"])
    # The GPU time is on every sample or on none.
    del result["results"][0]["fpms"][0]["samples"][0]["gpu_time"]
    with pytest.raises(ValueError, match=r"^result\.results\[0\]\.fpms\[0\]\.samples\[0\]\.gpu_time: "):
        contract.validate_result(result)


def _shows_failed(source: dict[str, Any], result: dict[str, Any]) -> None:
    text = "fake abort: the engine went away"
    assert result["error"] == {"reason": "vllm:abort", "detail": text, "engine_message": None}
    assert (result["status"], result["valid"], result["errors"]) == ("failed", False, [text])
    assert result["coverage"] == {"expected_points": 4, "completed_points": 2, "skipped_points": 0}
    assert contract.exit_code(result["status"], result["error"]["reason"]) == contract.EXIT_FAILED


def _shows_partial(source: dict[str, Any], result: dict[str, Any]) -> None:
    assert (result["status"], result["stop_reason"], result["valid"]) == ("partial", "timeout", False)
    assert (result["error"], result["errors"]) == (None, [PARTIAL_ERROR])
    assert len(result["results"]) == 2 < result["grid"]["expected_points"]


def _shows_failed_before_the_grid(source: dict[str, Any], result: dict[str, Any]) -> None:
    assert {"engine", "grid"}.isdisjoint(result)
    assert (result["results"], result["iteration_groups"], result["skipped_points"]) == ([], [], [])
    assert result["coverage"] == {"expected_points": 0, "completed_points": 0, "skipped_points": 0}
    assert result["producer"]["version"] == UNKNOWN_VERSION
    assert result["error"]["detail"] == "fake abort: no grid was built"
    assert result["protocol"]["content"]["dataset"] is None
    assert result["protocol"]["state"]["decode_context"]["resolved"] is None
    # No record says how a decode point was measured, so the block is what the producer's word says.
    assert result["protocol"]["decode"] == {
        "raw_steps": 2,
        "kept_steps": [1],
        "reduction": "single_sample",
        "basis": None,
    }


def _shows_optional_keys(source: dict[str, Any], result: dict[str, Any]) -> None:
    native = result["engine"]["native"]
    assert source["engine"]["versions"]["dynamo"] is None and result["producer"]["version"] == "unknown"
    assert native["resolved"] == source["engine"]["resolved"]
    assert native["attention"]["indexer"] == source["engine"]["attention"]["indexer"]
    if source["config"]["mode"] == contract.PHASE_PREFILL:
        assert native["speculative"] == source["engine"]["speculative"]
    else:
        kept = ("stages", "giant_kv_threshold", "giant_kv_repeats", "initialization_strategy", "capacity_fallbacks")
        assert native["kvwarm"] == {key: source["kvwarm"][key] for key in kept}


SHOWS: dict[str, Callable[[dict[str, Any], dict[str, Any]], None]] = {
    "prefill": _shows_prefill,
    "decode": _shows_decode,
    "decode, one rank": _shows_one_rank,
    "prefill, third rank of four on two nodes": _shows_more_than_one_node,
    "prefill, points of a manifest": _shows_manifest_points,
    "prefill, uneven split": _shows_uneven_split,
    "prefill, synthetic state": _shows_synthetic_prefill,
    "decode, synthetic state": _shows_synthetic_decode,
    "decode, warm-up off, evidence": _shows_warmup_off,
    "decode, gate rejected, one rank": _shows_gate_rejected,
    "prefill, skipped point": _shows_skipped_point,
    "decode, recurrent state": _shows_recurrent_state,
    "decode, recurrent state, mixed states, one rank": _shows_recurrent_state,
    "prefill, power": _shows_power,
    "decode, power unavailable": _shows_power,
    "prefill, evidence": _shows_evidence,
    "prefill, evidence, synthetic state": _shows_synthetic_evidence,
    "decode, evidence": _shows_evidence,
    "prefill, GPU time": _shows_gpu_time,
    "decode, GPU time": _shows_gpu_time,
    "prefill, failed": _shows_failed,
    "prefill, partial": _shows_partial,
    "decode, failed before the grid": _shows_failed_before_the_grid,
    "prefill, optional keys": _shows_optional_keys,
    "decode, optional keys": _shows_optional_keys,
}


@pytest.mark.parametrize("name", list(SHAPES))
def test_what_each_shape_shows(name: str) -> None:
    SHOWS[name](*_converted(name))


# The producer's reason for a skipped point, and the reason of the result: the seven words with a shared
# reason, and a word without one, which stays the backend's own.
SKIP_REASON_CASES = (
    ("measured_batch_size_mismatch", "measured_batch_size_mismatch"),
    ("measured_prefill_tokens_mismatch", "measured_prefill_tokens_mismatch"),
    ("measured_kv_read_mismatch", "measured_kv_read_mismatch"),
    ("measured_decode_context_mismatch", "measured_decode_context_mismatch"),
    ("no_fpm_before_deadline", "no_step_record_before_deadline"),
    ("fake_prefix_cache_validation_failed", "cached_state_validation_failed"),
    ("real_seed_cache_validation_failed", "cached_state_validation_failed"),
    ("fake_reason_of_the_producer", "vllm:fake_reason_of_the_producer"),
)


@pytest.mark.parametrize(("word", "reason"), SKIP_REASON_CASES, ids=[case[0] for case in SKIP_REASON_CASES])
def test_a_skip_reason_of_the_producer_gives_the_reason_of_the_result(word: str, reason: str) -> None:
    source = with_skipped_point(built_result("prefill"), reason=word)
    result = convert_result(source, request_from_result(source, bound_for(source)))
    assert [(skipped["reason"], skipped["detail"]) for skipped in result["skipped_points"]] == [(reason, word)]
    for rules in (None, StandInRules()):
        contract.validate_result(result, rules)
    assert [case[0] for case in SKIP_REASON_CASES[:-1]] == list(SKIP_REASONS)


def test_a_skipped_point_of_a_run_whose_warmup_the_gate_rejected_has_the_state_of_the_gate_word() -> None:
    # The producer gives a skipped point the regime word of a measured one: the gate's word in such a run.
    source = built_result("decode", ranks=1)
    _add_decode_point(source, median=False)
    source = with_skipped_point(with_gate_rejected(source), reason="no_fpm_before_deadline")
    result = convert_result(source, request_from_result(source, bound_for(source)))
    for rules in (None, StandInRules()):
        contract.validate_result(result, rules)
    word = "skip:moe_tp_balanced_by_construction"
    assert [(row["state"], row["state_method"]) for row in result["results"]] == [("synthetic", word)]
    assert [(point["state"], point["state_method"]) for point in result["skipped_points"]] == [("synthetic", word)]


def test_a_skipped_point_that_never_reached_injection_has_no_state() -> None:
    # Under more than one rank the producer skips a decode point whose real context was not staged, before it
    # stamps the point: the skipped point has neither stamp, and its regime word is ``NO_STATE_WORD``.
    source = built_result("decode")
    _add_decode_point(source, median=True)
    source = with_skipped_point(source, reason="stage_failed_under_attention_dp")
    skipped = source["skipped_points"][0]
    skipped["point"]["sample_reasons"].remove("kvwarm_real_kv")
    skipped["kv_seed_regime"] = NO_STATE_WORD
    source["kvwarm"]["points_real_kv"] = 1
    result = convert_result(source, request_from_result(source, bound_for(source)))
    for rules in (None, StandInRules()):
        contract.validate_result(result, rules)
    assert [(row["state"], row["state_method"]) for row in result["results"]] == [("real", "real_kv")]
    (point,) = result["skipped_points"]
    assert set(point) == {"point", "reason", "detail"}
    assert (point["reason"], point["detail"]) == (
        "vllm:stage_failed_under_attention_dp",
        "stage_failed_under_attention_dp",
    )
    assert set(point["point"]["sample_reasons"]).isdisjoint(contract.STATE_STAMPS)


# ---------------------------------------------------------------------------------------------------------------
# The request echo
# ---------------------------------------------------------------------------------------------------------------


def test_the_binding_is_the_required_fields_that_no_result_file_holds() -> None:
    source = built_result("prefill")
    whole = request_from_result(source, bound_for(source))
    contract.read_request(whole)
    for name in BOUND_FIELDS:
        bound = bound_for(source)
        del bound[name]
        with pytest.raises(ValueError, match=rf"^bound: lacks \['{re.escape(name)}'\]"):
            request_from_result(source, bound)
        # The field is one the request reader asks for, and the file does not give it.
        lacking = copy.deepcopy(whole)
        _without_field(lacking, name)
        with pytest.raises(ValueError, match=rf"^request\.{re.escape(name)}: is required"):
            contract.read_request(lacking)
    for name, value in (("run.output_path", OUTPUT_PATH), ("target.layout.dp", 2), ("engine.options", {})):
        with pytest.raises(ValueError, match=rf"^bound: names \['{re.escape(name)}'\]"):
            request_from_result(source, bound_for(source, {name: value}))
    # A field with a default that the file does not state may be bound.
    bound = bound_for(source, {"engine.memory_fraction": 0.5, "content.seed": "17"})
    assert request_from_result(source, bound)["engine"]["memory_fraction"] == 0.5


# A key of a file that states a request field: the shape, an edit of the payload, the field, its value.
REQUEST_ROW_CASES = (
    (
        "decode",
        lambda p: p["config"].update(hybrid_live_state=True),
        "engine.options.vllm.recurrent_state",
        "hybrid_live",
    ),
    ("prefill", lambda p: p["config"].update(mode="agg"), "workload.phases", ["prefill", "decode"]),
    ("decode", lambda p: None, "state.decode_context", "auto"),
    ("decode, warm-up off, evidence", lambda p: None, "state.decode_context", "synthetic"),
    ("decode", lambda p: p["kvwarm"].update(giant_kv_repeats=5), "measurement.decode_repeats", 5),
    ("decode", lambda p: None, "engine.options.vllm.repeat_threshold_tokens", 765432),
    ("decode", lambda p: None, "engine.options.vllm.sync_port_base", _SYNC_PORT_BASE),
    ("prefill, evidence", lambda p: None, "content.seed", "17"),
    ("prefill, evidence", lambda p: None, "engine.options.vllm.content_pool_tag", "fake-pool-tag"),
    (
        "prefill, evidence",
        lambda p: p["measurement_protocol"].update(synthetic_content="sharegpt_chain"),
        "content.source",
        "dataset_text",
    ),
    ("prefill, evidence", lambda p: None, "state.prefill_prefix", "real"),
    ("prefill, evidence, synthetic state", lambda p: None, "state.prefill_prefix", "synthetic"),
    ("prefill, GPU time", lambda p: p["gpu_timing"].update(requested="cuda-event"), "measurement.clock", "gpu"),
    ("prefill, GPU time", lambda p: p["gpu_timing"].update(requested="host"), "measurement.clock", "host"),
)


@pytest.mark.parametrize(
    ("name", "edit", "field", "value"), REQUEST_ROW_CASES, ids=[case[2] for case in REQUEST_ROW_CASES]
)
def test_a_key_that_states_a_request_field_reaches_the_echo(name: str, edit: Any, field: str, value: Any) -> None:
    source, more = _edited(name, edit)
    document = request_from_result(source, bound_for(source, more))
    assert _field(contract.read_request(document), field) == value
    with pytest.raises(ValueError, match=rf"^bound: names \['{re.escape(field)}'\]"):
        request_from_result(source, bound_for(source, {field: value}))


def test_the_two_dataset_words_give_one_request_and_one_result() -> None:
    # The gap that ``DATASET_WORDS_WITH_ONE_SOURCE`` names: a file that says ``sharegpt`` and one that says
    # ``sharegpt_chain`` differ in that word alone, and nothing of it is left in the echo or in the result.
    # An adapter that gives the word a place changes this test.
    assert {CONTENT_WORDS[word] for word in DATASET_WORDS_WITH_ONE_SOURCE} == {"dataset_text"}
    made = []
    for word in DATASET_WORDS_WITH_ONE_SOURCE:

        def edit(payload: dict[str, Any], word: str = word) -> None:
            payload["measurement_protocol"].update(synthetic_content=word)

        source, more = _edited("prefill, evidence", edit)
        assert source["measurement_protocol"]["synthetic_content"] == word
        document = request_from_result(source, bound_for(source, more))
        made.append((document, convert_result(source, document)))
    (first_request, first_result), (second_request, second_result) = made
    assert first_request == second_request and first_request["content"]["source"] == "dataset_text"
    assert first_result == second_result


def test_the_cp_of_the_layout_and_of_the_echo_is_the_decode_context_size() -> None:
    source = built_result("decode")
    source["engine"]["parallel"]["decode_context_parallel_size"] = 2
    result = convert_result(source, request_from_result(source, bound_for(source)))
    for rules in (None, StandInRules()):
        contract.validate_result(result, rules)
    assert result["engine"]["layout"]["cp"] == result["request"]["target"]["layout"]["cp"] == 2
    # The prefill size stays 1 and stands under engine.native. A size with a place in the layout does not.
    assert result["engine"]["native"]["parallel"]["prefill_context_parallel_size"] == 1
    assert {"decode_context_parallel_size", "tensor_parallel_size"}.isdisjoint(result["engine"]["native"]["parallel"])


def test_the_request_must_say_what_the_file_says() -> None:
    # A shape, and for a key of its file: the request field, and a definite value other than the file's.
    changes = {
        "decode": (
            ("config.timeout", "run.time_budget_seconds", 1234),
            ("config.mode", "workload.phases", ["prefill", "decode"]),
            ("kvwarm.enabled", "state.decode_context", "real"),
            ("kvwarm.giant_kv_repeats", "measurement.decode_repeats", 5),
            ("kvwarm.giant_kv_threshold", "engine.options.vllm.repeat_threshold_tokens", 765433),
            ("synchronization.port", "engine.options.vllm.sync_port_base", 30304),
            ("engine.versions.vllm", "target.backend_version", "0.0.1+fake"),
            ("config.randomize_kda_state", "engine.options.vllm.recurrent_state", "random"),
            ("request.measurement.on_point_failure", "measurement.on_point_failure", "stop"),
        ),
        "prefill, GPU time": (
            ("measurement_protocol.synthetic_content", "content.source", "dataset_text"),
            ("measurement_protocol.synthetic_pool_tag", "engine.options.vllm.content_pool_tag", "fake-other-tag"),
            ("measurement_protocol.preparation.prefill_real_seed", "state.prefill_prefix", "synthetic"),
            ("gpu_timing.requested", "measurement.clock", "host"),
        ),
        "prefill, points of a manifest": (
            ("request.measurement.on_point_failure", "measurement.on_point_failure", "skip"),
        ),
    }
    for name, fields in changes.items():
        factory, more = SHAPES[name]
        source = factory()
        document = request_from_result(source, bound_for(source, more))
        for key, field, value in fields:
            changed = copy.deepcopy(document)
            assert _field(changed, field) != value
            _put(changed, field.split("."), value)
            with pytest.raises(ValueError, match=rf"^{re.escape(key)}: "):
                convert_result(source, changed)
        # The word follows the source of the points, whatever a caller would bind.
        for word in contract.ON_POINT_FAILURE:
            with pytest.raises(ValueError, match=r"^bound: names \['measurement\.on_point_failure'\]"):
                request_from_result(source, bound_for(source, {**more, "measurement.on_point_failure": word}))


# The two request fields with the word ``auto`` for which the file holds the word that was asked: the field,
# the key of the file, a shape, an edit of the payload, the word the file says, and a word of the request that
# is refused for it. ``auto`` against another word is refused, and so is another word against ``auto``.
ASKED_WORD_CASES = (
    ("state.decode_context", "kvwarm.enabled", "decode, warm-up off, evidence", lambda p: None, "synthetic", "auto"),
    ("state.decode_context", "kvwarm.enabled", "decode", lambda p: None, "auto", "synthetic"),
    (
        "measurement.clock",
        "gpu_timing.requested",
        "prefill, GPU time",
        lambda p: p["gpu_timing"].update(requested="cuda-event"),
        "gpu",
        "auto",
    ),
    ("measurement.clock", "gpu_timing.requested", "prefill, GPU time", lambda p: None, "auto", "gpu"),
)


@pytest.mark.parametrize(
    ("field", "key", "name", "edit", "said", "asked"),
    ASKED_WORD_CASES,
    ids=[f"{case[0]}: {case[5]} against {case[4]}" for case in ASKED_WORD_CASES],
)
def test_auto_must_meet_auto_where_the_file_holds_the_word_that_was_asked(
    field: str, key: str, name: str, edit: Any, said: str, asked: str
) -> None:
    source, more = _edited(name, edit)
    document = request_from_result(source, bound_for(source, more))
    assert _field(contract.read_request(document), field) == said
    _put(document, field.split("."), asked)
    refusal = f"{key}: the file says {said!r} for {field}, the request says {asked!r}"
    with pytest.raises(ValueError, match=rf"^{re.escape(refusal)}$"):
        convert_result(source, document)


# A request that leaves a field of ``OPEN_FIELDS`` open: the field, a shape whose file states it, an edit of
# the payload, the open form of the field in the request (``_LEFT_OUT`` for a key that is absent), and the
# place of the result where the value of the file stands, with the value.
OPEN_CASES = (
    (
        "engine.options.vllm.sync_port_base",
        "prefill",
        lambda p: None,
        _LEFT_OUT,
        "engine.native.synchronization.port",
        30305,
    ),
    (
        "engine.options.vllm.repeat_threshold_tokens",
        "decode",
        lambda p: None,
        _LEFT_OUT,
        "engine.native.kvwarm.giant_kv_threshold",
        765432,
    ),
    (
        "engine.options.vllm.content_pool_tag",
        "prefill, evidence",
        lambda p: None,
        _LEFT_OUT,
        "engine.native.measurement_protocol.synthetic_pool_tag",
        "fake-pool-tag",
    ),
    ("measurement.decode_repeats", "decode", lambda p: None, None, "engine.native.kvwarm.giant_kv_repeats", 3),
    (
        "content.source",
        "prefill, evidence",
        lambda p: p["measurement_protocol"].update(synthetic_content="sharegpt"),
        "auto",
        "protocol.content.source",
        "dataset_text",
    ),
    (
        "state.prefill_prefix",
        "prefill, evidence",
        lambda p: None,
        "auto",
        "protocol.state.prefill_prefix.resolved",
        "real",
    ),
    (
        "state.prefill_prefix",
        "prefill, evidence, synthetic state",
        lambda p: None,
        "auto",
        "protocol.state.prefill_prefix.resolved",
        "synthetic",
    ),
)


@pytest.mark.parametrize(
    ("field", "name", "edit", "left", "place", "value"), OPEN_CASES, ids=[case[0] for case in OPEN_CASES]
)
def test_a_request_that_leaves_a_field_open_gives_the_file_too(
    field: str, name: str, edit: Any, left: Any, place: str, value: Any
) -> None:
    source, more = _edited(name, edit)
    document = request_from_result(source, bound_for(source, more))
    # The request made from the file states the field, with a definite value.
    assert not _left_open(field, _field(document, field))
    if left is _LEFT_OUT:
        _without_field(document, field)
    else:
        _put(document, field.split("."), left)
    result = convert_result(source, document)
    for rules in (None, StandInRules()):
        contract.validate_result(result, rules)
    # The request of the result is the one that was given, and the value of the file stands at its place.
    assert result["request"] == document
    held = _field(result["request"], field)
    assert (held is _MISSING) if left is _LEFT_OUT else (held == left)
    assert values_at(result, place) == [value]


def test_every_open_field_has_a_case() -> None:
    assert {case[0] for case in OPEN_CASES} == set(OPEN_FIELDS)


def test_the_switch_of_the_real_prefix_of_a_decode_file_stands_under_engine_native() -> None:
    # Two decode files with the evidence blocks that differ in the switch alone, under one request that leaves
    # the field open. No row resolves the state of a prefix, and the results differ at the place of ``ALSO``.
    off, on = (SHAPES["decode, evidence"][0]() for _ in range(2))
    on["measurement_protocol"]["preparation"]["prefill_real_seed"] = True
    document = request_from_result(off, bound_for(off))
    document["state"]["prefill_prefix"] = contract.AUTO
    results = [convert_result(source, document) for source in (off, on)]
    for result in results:
        contract.validate_result(result, StandInRules())
    assert [result["protocol"]["state"]["prefill_prefix"]["resolved"] for result in results] == [None, None]
    place = "engine.native.measurement_protocol.preparation.prefill_real_seed"
    assert [values_at(result, place) for result in results] == [[False], [True]]
    assert results[0] != results[1]


def test_the_stand_in_rules_hold_the_option_keys_and_the_native_places() -> None:
    source, result = _converted("decode, recurrent state")
    without = copy.deepcopy(OPTIONS_TABLE)
    without["fields"]["engine.options"]["keys"][BACKEND]["keys"] = {}
    assert [refusal["field"] for refusal in contract.request_refusals(without, result["request"])] == ["engine.options"]
    result["engine"]["native"]["made_up_block"] = {}
    contract.validate_result(result)
    with pytest.raises(ValueError, match=r"^result\.engine\.native: unknown key \['made_up_block'\]"):
        contract.validate_result(result, StandInRules())


# ---------------------------------------------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------------------------------------------


def _async_scheduling_on(payload: dict[str, Any]) -> _Bound:
    # The request states false, which the test of the request gives for ``--no-async-scheduling`` of a cell.
    payload["engine"]["scheduler"]["async_scheduling"] = True
    return _Bound({"engine.options.vllm.async_scheduling": False})


# A row that is held or checked: its source key, a shape, an edit that contradicts the row. The edit changes
# the payload, has the request state another value than the file, or does both.
HELD_CASES = (
    ("limits.max_num_scheduled_tokens", "prefill", lambda p: p["limits"].update(max_num_scheduled_tokens=6999)),
    ("limits.max_num_running_reqs", "prefill", lambda p: p["limits"].update(max_num_running_reqs=76)),
    ("limits.max_model_len", "prefill", lambda p: p["limits"].update(max_model_len=8999)),
    ("engine.parallel.data_parallel_rank", "prefill", lambda p: p["engine"]["parallel"].update(data_parallel_rank=1)),
    (
        "engine.parallel.enable_expert_parallel",
        "prefill",
        lambda p: p["engine"]["parallel"].update(enable_expert_parallel=False),
    ),
    (
        "engine.parallel.prefill_context_parallel_size",
        "prefill",
        lambda p: p["engine"]["parallel"].update(prefill_context_parallel_size=2),
    ),
    ("measurement_policy.prefill", "prefill", lambda p: p["measurement_policy"].update(prefill="fake_policy_word")),
    ("measurement_policy.decode", "decode", lambda p: p["measurement_policy"].update(decode="fake_policy_word")),
    ("kvwarm.warm_eligible", "decode", lambda p: p["kvwarm"].update(warm_eligible=False)),
    ("kvwarm.warm_eligible", "decode", lambda p: p["kvwarm"].update(warm_eligible=None)),
    (
        f"{_RECORD}.kvwarm_steady_sample",
        "decode",
        lambda p: p["iteration_groups"][0]["rank_results"][1]["fpms"][0].update(kvwarm_steady_sample=False),
    ),
    (
        "measurement_protocol.preparation.prefill_real_seed",
        "prefill, evidence",
        lambda p: p["measurement_protocol"]["preparation"].update(prefill_real_seed=False),
    ),
    (
        "measurement_protocol.preparation.prefill_real_seed",
        "prefill, evidence, synthetic state",
        lambda p: p["measurement_protocol"]["preparation"].update(prefill_real_seed=True),
    ),
    ("engine.scheduler.async_scheduling", "prefill", _async_scheduling_on),
    ("engine.scheduler.async_scheduling", "prefill", lambda p: _Bound({"engine.options.vllm.async_scheduling": True})),
    ("engine.graph.cudagraph_mode", "prefill", lambda p: _Bound({"engine.options.vllm.cudagraph_mode": "NONE"})),
    ("kvwarm.dataset.sha256", "decode", lambda p: _Bound({"content.dataset.sha256": "beef" * 16})),
)


@pytest.mark.parametrize(("key", "name", "edit"), HELD_CASES, ids=[case[0] for case in HELD_CASES])
def test_a_source_that_contradicts_a_held_row_is_refused(key: str, name: str, edit: Any) -> None:
    assert _refusal(*_edited(name, edit)).startswith(f"{key}: ")


def test_every_held_row_has_a_case() -> None:
    # And every check of a carried row.
    assert {case[0] for case in HELD_CASES} == set(_HELD) | set(_CHECKS)


def test_a_request_that_states_what_the_file_says_in_a_checked_key_converts() -> None:
    source = built_result("decode")
    stated = {
        "engine.options.vllm.async_scheduling": False,
        "engine.options.vllm.cudagraph_mode": "FULL_AND_PIECEWISE",
        "content.dataset.sha256": "f00d" * 16,
    }
    result = convert_result(source, request_from_result(source, bound_for(source, stated)))
    contract.validate_result(result, StandInRules())
    assert result["request"]["content"]["dataset"] == {"sha256": result["protocol"]["content"]["dataset"]["sha256"]}


def _first_evidence(payload: dict[str, Any]) -> dict[str, Any]:
    return payload["results"][0]["fpms"][0]["benchmark_measurement"]


# A word outside a word table: the table, the source key the refusal names, a shape, the edit.
WORD_CASES = (
    (
        "STATE_WORDS",
        "results[].kv_seed_regime",
        "prefill",
        lambda p: p["results"][1].update(kv_seed_regime="fake_regime"),
    ),
    (
        "METHOD_WORDS",
        f"{_EVIDENCE}.estimate.method",
        "prefill, evidence",
        lambda p: _first_evidence(p)["estimate"].update(method="fake_method"),
    ),
    (
        "CONTENT_WORDS",
        "measurement_protocol.synthetic_content",
        "prefill, evidence",
        lambda p: p["measurement_protocol"].update(synthetic_content="fake_content"),
    ),
    (
        "PROMPT_MODE_WORDS",
        "synthetic_prompts.mode",
        "prefill",
        lambda p: p["synthetic_prompts"].update(mode="fake_mode"),
    ),
    (
        "CLOCK_WORDS",
        "gpu_timing.requested",
        "prefill, GPU time",
        lambda p: p["gpu_timing"].update(requested="fake_clock"),
    ),
    (
        "GRAPH_RESOLUTION_WORDS",
        "engine.graph.resolution",
        "prefill",
        lambda p: p["engine"]["graph"].update(resolution="fake_resolution"),
    ),
    ("PHASE_WORDS", "config.mode", "prefill", lambda p: p["config"].update(mode="fake_mode")),
)


@pytest.mark.parametrize(("table", "key", "name", "edit"), WORD_CASES, ids=[case[0] for case in WORD_CASES])
def test_a_word_outside_a_word_table_is_refused(table: str, key: str, name: str, edit: Any) -> None:
    assert _refusal(*_edited(name, edit)).startswith(f"{key}: ")


def test_every_word_table_has_a_case() -> None:
    assert tuple(case[0] for case in WORD_CASES) == WORD_TABLES
    assert all(isinstance(globals()[table], dict) for table in WORD_TABLES)


def _missing_phase(payload: dict[str, Any]) -> None:
    payload["config"]["mode"] = "agg"
    payload["missing_phases"] = ["decode"]
    payload.update(valid=False, usable=False)


def _second_group_dtype(payload: dict[str, Any]) -> None:
    groups = payload["engine"]["kv_cache"]["groups"]
    groups.append({**groups[0], "dtype": "float16"})


def _clock_asked_and_unavailable(payload: dict[str, Any]) -> None:
    payload["gpu_timing"] = {"requested": "cuda-event", "status": "unavailable", "reason": "fake_reason"}


# States of a source file that the result has no place for: a name, a shape, the edit of the payload that
# makes the state, who refuses it (the converter, or the validator on the converted file), and the key the
# refusal starts with.
NO_PLACE = (
    (
        "times that contradict each other",
        "prefill",
        lambda p: p.update(timing_valid=False),
        "converter",
        "timing_valid",
    ),
    ("a complete file with a missing phase", "prefill", _missing_phase, "validator", "result.grid.missing_phases"),
    (
        "the regime word unstamped",
        "decode",
        lambda p: p["results"][0].update(kv_seed_regime="unstamped"),
        "converter",
        "results[].kv_seed_regime",
    ),
    (
        "decode records whose step numbers differ",
        "decode",
        lambda p: _add_decode_point(p, median=False),
        "converter",
        "protocol.decode",
    ),
    (
        "a word of synthetic_prompts.mode outside the table",
        "prefill",
        lambda p: p["synthetic_prompts"].update(mode="zeros"),
        "converter",
        "synthetic_prompts.mode",
    ),
    (
        "a word of synthetic_content outside the table",
        "prefill, evidence",
        lambda p: p["measurement_protocol"].update(synthetic_content="zeros"),
        "converter",
        "measurement_protocol.synthetic_content",
    ),
    (
        "a word of engine.graph.resolution other than pre_resolution",
        "prefill",
        lambda p: p["engine"]["graph"].update(resolution="worker_probe"),
        "converter",
        "engine.graph.resolution",
    ),
    (
        "KV cache groups of different dtypes",
        "prefill",
        _second_group_dtype,
        "converter",
        "engine.kv_cache.groups[].dtype",
    ),
    (
        "both recurrent switches at once",
        "prefill",
        lambda p: p["config"].update(randomize_kda_state=True, hybrid_live_state=True),
        "converter",
        "config.randomize_kda_state",
    ),
    (
        "a file that is not failed and has no engine block",
        "prefill",
        lambda p: p.pop("engine"),
        "converter",
        "engine",
    ),
    (
        # The smallest cut: ``versions`` is the last sub-block the producer reads, so every cut block lacks it.
        "an engine block that a failure cut short",
        "prefill",
        lambda p: with_capture_error(p, failed_at="versions"),
        "converter",
        "engine.capture_error",
    ),
    (
        "a file of a later rank whose path does not end in its rank",
        "prefill, third rank of four on two nodes",
        lambda p: p["config"].update(output_path=OUTPUT_PATH),
        "converter",
        "config.output_path",
    ),
    (
        "a complete file whose every point was skipped",
        "decode",
        lambda p: with_skipped_point(p, reason="no_fpm_before_deadline"),
        "validator",
        "result.results",
    ),
    (
        # The request of such a file says that a point that fails ends the run.
        "the points of a manifest, a skipped point and the status complete",
        "prefill, points of a manifest",
        with_skipped_point,
        "validator",
        "result.skipped_points",
    ),
    (
        "a GPU clock that was asked for and was not available",
        "prefill, evidence",
        _clock_asked_and_unavailable,
        "validator",
        "result.protocol.timing.clock",
    ),
    (
        "a file without the evidence blocks under a request for dataset text",
        "prefill",
        lambda p: _Bound({"content.source": "dataset_text"}),
        "validator",
        "result.protocol.content.source",
    ),
)


@pytest.mark.parametrize(("state", "name", "edit", "where", "key"), NO_PLACE, ids=[case[0] for case in NO_PLACE])
def test_a_source_state_without_a_place_is_refused(state: str, name: str, edit: Any, where: str, key: str) -> None:
    source, more = _edited(name, edit)
    more = _with_what_the_file_lacks(source, more)
    if where == "converter":
        assert _refusal(source, more).startswith(f"{key}: ")
        return
    assert where == "validator"
    result = convert_result(source, request_from_result(source, bound_for(source, more)))
    for rules in (None, StandInRules()):
        with pytest.raises(ValueError, match=rf"^{re.escape(key)}: "):
            contract.validate_result(result, rules)
