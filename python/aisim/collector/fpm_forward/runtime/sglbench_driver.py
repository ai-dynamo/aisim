# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# The batch-sequence checks follow SGLang's scheduler at v0.5.22 and v0.5.23; see THIRD_PARTY_NOTICES.md.
# Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d
# Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90
# The run lifecycle, the point procedures and seven failure reason strings are re-implemented from ai-dynamo/dynamo
# (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/instrumented_scheduler.py at
# b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""Driver of the SGLang self-benchmark: one run, from the recorder headers to the result files.

This module runs in the launcher's process inside the SGLang pod, where AISim is not installed. It uses the
standard library and the sibling modules ``selfbench_contract``, ``sglbench_rules``, ``sglbench_grid``,
``sglbench_content`` and ``sglbench_artifact``. It imports no SGLang and reads no environment variable. The
engine is an object the caller hands over: anything with ``generate(prompts, rids, max_new_tokens) ->
list[dict]`` and ``stop_requested() -> bool``. Every setting is an argument (``RunSettings``): the request
document of the run, from which the driver takes the phases, the caps, the points manifest, the time budget,
the label, the content seed, the warm-up and the number of attention-DP ranks, and what the launcher found
out about the engine before it built it. For a run whose prompts are dataset text the caller also hands over
the text pool (``sglbench_content.TextPool``) and the record of the dataset it was made from; the driver
reads no file and tokenizes nothing.

A run (``BenchmarkRun.execute``), in this order:

1. wait for one recorder header per scheduler process, check each one and find the leader of every
   attention-DP rank;
2. refuse engine settings the feasibility rules do not cover (as each scheduler process reports them);
3. build the limits record from a leader's header (every process must report the same limits, the same
   context length, the same state of its prefix cache and the same dtype of its KV pool), and from the
   headers and the launcher's parts the ``engine`` block of the result;
4. hold what the engine resolved against the request (``sglbench_rules.fact_checks``). The rows go into
   ``checks[]`` of the result behind the rows the launcher made before the build; a row that fails ends the
   run, and a limit SGLang lowered is a row and a ``diagnostics[]`` entry;
5. plan the grid from the request and the limits (``sglbench_rules.grid``);
6. check the two request caps against the largest batch of the grid;
7. compare the first tokens the run needs with the token range and, in a text run, the tokens of the text
   pool with the longest prompt of the grid; then build the content plan;
8. build one result without points, so that a value that cannot be written fails before any request;
9. run the self-test, then the global warm-up;
10. stage, check and record every point in grid order. Before each point a recorder fault fails the run and
    the soft deadline ends it as partial;
11. look for recorder faults once more, and for a batch that was written late for the last call. A run the
    soft deadline ended is looked at for such a batch as well, and fails on one.

The soft deadline is ``run.time_budget_seconds`` of the request, counted from the start of the launcher.
After every engine call the driver asks the engine object whether the run was told to stop
(``stop_requested``); a stop fails the run and keeps the points measured before it.

The first failure is recorded and ends the run; ``execute`` does not raise for it. ``BenchmarkRun.write``
writes one rank file for every attention-DP rank and, unless the run failed, the merged file.

A stage is one engine call: ``b`` prompts, ``b`` request ids and one output-token count. The batches the
scheduler formed for the call are read from the recorder logs by request id. The recorder is a subclass of
SGLang's ``Scheduler`` that writes one line per batch in every scheduler process; this module only reads its
files. The process that receives the requests is the leader, and all times come from its log.

Attention-DP ranks. ``D`` below is ``target.layout.dp`` of the request, which every recorder header must
report as SGLang's resolved ``attn_dp_size``. With ``D`` above 1
every rank has a leader, a prefix cache and a log of its own, and a point of batch size ``b`` is ``b`` requests
on EVERY rank. A stage is then still one engine call, a balanced one: ``D * b`` prompts and request ids, ordered
slot by slot and rank inside, so that item ``i`` is the prompt of rank ``i mod D`` (the deviation note at
``BenchmarkRun._stage`` says why that places them). Every call of the run is balanced, the warm-up and the
self-test included. Every check of a stage runs once per rank, against that rank's leader log and that rank's
request ids. The kept batches of the ranks are then held against each other by step number and token counts,
never by time: clocks of different scheduler processes are not compared. Each rank gets a forward-pass record
from its own log, and the run writes one rank file per rank. With ``D`` equal to 1 none of this applies: the
calls, the checks and the files are those of a run without DP attention.

Failure reasons. A reason is one word, ``error.reason`` of the result, with what is to be said about it
beside it in ``error.detail``. The words every backend shares are those of ``selfbench_contract``. Three of
the point reasons are the strings of Dynamo's vLLM self-benchmark, with the meaning they have here, and two
stand for a string of Dynamo's under the contract's word:

    measured_batch_size_mismatch       a timed batch does not hold exactly the planned requests
    measured_prefill_tokens_mismatch   a prompt count differs, a request was chunked, or the computed tokens differ
    measured_decode_context_mismatch   a decode run is not extend batches and then six decode batches
    cached_state_validation_failed     a request reported another cached count than planned, twice (Dynamo's
                                       ``real_seed_cache_validation_failed``)
    no_step_record_before_deadline     a log did not hold the batches of a stage in time (Dynamo's
                                       ``no_fpm_before_deadline``)

Four more are the verdicts of the content probe of Dynamo's vLLM self-benchmark (``_kvwarm_probe_content``). There
a verdict switches the real-text warm-up off and the run goes on with synthetic content; here each one fails
the run, because a text run has no other content to fall back to:

    dataset_unavailable                the dataset file cannot be had; the detail says why
    dataset_empty                     the dataset gives no text, or no token id of its texts is one the model
                                       counts
    tokenizer_unavailable              the served tokenizer could not turn the texts into token ids
    content_too_shallow                the text pool does not hold more tokens than the longest prompt needs

The driver itself gives the last one only. The other three are the launcher's to give, through
``record_failure``, as is the contract's ``dataset_digest_mismatch``, because the launcher is the module
that reads the dataset and calls the tokenizer.

The other shared words the driver gives are ``engine_call_failed``, ``rejected`` (the detail names what was
refused), ``resolved_facts_mismatch`` (a row of the facts check failed), ``stopped`` and ``internal_error``.
Seven words are SGLang's own and are written with the backend's name in front, ``sglang:<word>``:
``request_not_completed``, ``recorder_fault``, ``recorder_header_invalid``, ``self_test_failed``,
``token_range_too_small``, and two that only a run with several attention-DP ranks gives:

    sglang:dp_rank_placement_mismatch  a request ran on another rank than planned, or its response names no rank
    sglang:dp_ranks_out_of_step        the ranks did not run the kept batches of a stage in the same steps

The launcher adds the reasons of what happens outside ``execute`` through ``record_failure``: a refusal
before the engine is built, a stop it took itself, a failure of the dataset.

Checked against SGLang v0.5.22 (baa9befa381511cd4d56f83980951e5a45fffc6d) and
v0.5.23 (297e54fd105e974cdf401e5b4d20253a22c16f90) of ``sgl-project/sglang`` (Apache-2.0), by reading these
files under ``python/sglang``::

    srt/managers/scheduler.py                   Scheduler.run_batch (batch.forward_iter, batch.launch_ts),
                                                Scheduler.process_batch_result, Scheduler.event_loop_overlap,
                                                Scheduler._reqs_finishing_inflight,
                                                Scheduler.get_next_batch_to_run,
                                                Scheduler.handle_batch_generate_request,
                                                Scheduler.init_model_worker, Scheduler.init_chunked_prefill,
                                                Scheduler.init_schedule_policy,
                                                Scheduler.init_watch_dog_memory_saver_input_blocker,
                                                Scheduler._abort_on_queued_limit
    srt/managers/schedule_batch.py              ScheduleBatch.prepare_for_extend (extend_num_tokens,
                                                prefix_lens, extend_lens), ScheduleBatch.prepare_for_decode,
                                                ScheduleBatch.convert_decode_to_extend, ScheduleBatch.copy,
                                                FINISH_LENGTH, Req.retraction_count
    srt/model_executor/forward_batch_info.py    ForwardMode
    srt/managers/tokenizer_manager.py           TokenizerManager._send_batch_request,
                                                TokenizerManager._handle_batch_output (the ``meta_info`` keys),
                                                TokenizerManager._handle_batch_request,
                                                TokenizerManager._should_use_batch_tokenization
    srt/managers/scheduler_components/
        request_receiver.py                     SchedulerRequestReceiver.recv_requests
        recv_skipper.py                         SchedulerRecvSkipper.maybe_create
        metrics_reporter.py                     SchedulerMetricsReporter._build_scheduled_request_metrics
        dp_attn.py                              prepare_mlp_sync_batch_raw, _update_gather_batch,
                                                SchedulerDPAttnAdapter.maybe_convert_decode_to_extend,
                                                SchedulerDPAttnAdapter.get_idle_batch
        output_streamer.py                      SchedulerOutputStreamer._stream_output_generation (``dp_rank``)
    srt/managers/scheduler_input_blocker.py     SchedulerInputBlocker, input_blocker_guard_region
    srt/managers/data_parallel_controller.py    DataParallelController.round_robin_scheduler,
                                                DataParallelController.init_dispatcher
    srt/utils/poll_based_barrier.py             PollBasedBarrier
    srt/arg_groups/parallel_hook.py             handle_data_parallelism
    srt/managers/schedule_policy.py             _IS_HIP
    srt/runtime_context.py                      get_parallel
    srt/model_executor/model_runner.py          ModelRunner.configure_kv_cache_dtype
    srt/mem_cache/kv_cache_dtype.py             configure_kv_cache_dtype

Batch sequences that running engines showed are kept in
``benchmarks/evidence/collector/sglbench-engine-probe-20261113``: one header per scheduler process (check_1),
one call as one extend batch (check_2), the cached counts (check_3 and check_5), a seven-token call as one
extend batch and six decode batches (check_4), and a call above the chunk budget as several extend batches
(check_9). Overlap scheduling was on in every one of those runs. None of them had DP attention.

With DP attention this module ran on engines on 2026-11-18, through sglbench_launcher.py, with SGLang 0.5.22
and 0.5.23 on two H200 GPUs: two-rank DEP cells of one model with expert layers (``Qwen/Qwen1.5-MoE-A2.7B``,
``--tp-size 2 --ep-size 2 --attn-dp-size 2``, dataset text, page size 1). Each release ran a prefill cell of six
points and a decode cell of four points, a smoke grid, through AISim's collector, and all four cells passed with
no point staged again. With SGLang 0.5.23 the two cells also ran with
``--enable-dp-attention-local-control-broadcast``, started by the launcher's own command outside the collector.
In all of them every request ran on its planned rank, every batch line of one rank had a line of the other rank
with the same ``forward_iter``, the same mode, as many requests and the same ``global_num_tokens``, whose two
entries were equal, and no rank wrote an IDLE line. With SGLang 0.5.23 the two cells of the default grid ran
through the collector as well: 2,892 prefill points and 857 decode points, none staged again. There every batch
line of the prefill cell (its seed, warm and measured calls, 8,433 steps) and of the decode cell's runs (5,999
steps) had its line on the other rank as above. The seed calls of the decode cell did not run
alike on the two ranks, which nothing here requires: 534 seed steps held different numbers of requests, and in
281 steps one rank ran a seed batch while the other wrote an IDLE line. No IDLE line lay inside a run. The
docstrings below call all of these "the runs of 2026-11-18".

Not run on an engine under DP attention: more than four ranks, and four ranks in any cell but the prefill cell
of the default grid (the launcher's own command, not validated); any failure path (a request on another rank than
planned, ranks out of step, a cache miss on one rank and its re-stage on all ranks, a decode step that SGLang
runs as an extend batch, an IDLE batch inside a run); a page size other than 1; seeded token ids; local control
broadcast with SGLang 0.5.22; a model other than the one named. These rest on the source at both tags and on
the tests. What this module does about a decode step that runs as an extend batch (``_decode_steps_as_extend``)
was written after the runs. One more smoke of the two cells with SGLang 0.5.23 passed with it; no decode step
ran as an extend batch there, so that part has run in the tests only.

The dtype of the KV pool came with record format 3, after every run named above: the driver reads
``kv_cache_stored_dtype`` from each header and requires every scheduler process to report the same one. That
ran on engines on 2026-11-25, through sglbench_launcher.py and
AISim's collector, on H200 GPUs with one dense model (``Qwen/Qwen3-0.6B``): three prefill cells of a smoke
grid with SGLang 0.5.23 (one GPU with a bfloat16 and with an FP8 KV cache, and two GPUs at ``--tp-size 2``,
where both headers held the same dtype) and two decode cells of a smoke grid with SGLang 0.5.22 (one GPU,
one for each KV cache). All five passed. Headers that disagree and a value the recorder marked unreadable have
run in the tests only, as has format 3 under DP attention; a header without the key has run in no test.

Run in the tests only, on no engine: everything this module does for a result of the schema
``aisim.selfbench.result``. That is the settings taken from the request document; the header keys
``context_length`` and ``host``; the ``engine`` block built from the headers, the dtype of the KV pool as its
``kv_cache.stored_dtype`` and the state of the prefix cache as its ``kv_cache.prefix_cache``; the facts check
after the headers, a limit SGLang lowered among its rows; the grid planned through ``sglbench_rules.grid``;
the question about a stop after every engine call; and the samples of a step record with their two clock
readings. The engine runs named in this docstring wrote rank files of schema version 2, which hold the same
measurements under other keys.

A spike of the same day ran stock SGLang at both releases with the same model and layout, without this module:
a script of its own sent SGLang's public batch call with SGLANG_ENABLE_COLOCATED_BATCH_GEN set and read the logs
of an earlier recorder script. The docstrings below say "the spike of 2026-11-18" where a statement rests on it
alone, as the cost of the input blocker in a decode step, a call of one prompt and what a prompt finds cached
on the other rank do. The files of the runs and of the spike are not kept in this repository.

The lifecycle and the point procedures follow Dynamo's vLLM self-benchmark, in the file and at the revision the
header of this file names: the global warm-up of one 256-token prompt (``_bench_step_warmup``), seed, warm shot
and measured shot of a prefill point with one re-stage after a missed cache hit (``_bench_realseed_stage_point``,
``_bench_realseed_pending_step``), the soft deadline looked at between two points
(``_bench_stop_at_timeout_boundary``), the comparison of the scheduled counters with the point
(``_bench_fpm_validation_failure``) and the test that the dataset text is deep enough for the longest prompt
(``_kvwarm_probe_content``). One difference: Dynamo always runs its first point, because that
function does nothing while no point has completed; this driver also looks at the deadline before the first
point, because its clock starts with the launcher and not with the first benchmark step.

No upstream function or block of source is copied. What follows SGLang and Dynamo is named in the header of this
file and recorded in THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import json
import math
import os
import time
from collections.abc import Callable, Iterable

import selfbench_contract as contract
import sglbench_artifact as artifact
import sglbench_content as content
import sglbench_grid as grid
import sglbench_rules as rules

# ---------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------

# What the recorder writes, repeated here because this module imports only the sibling modules named in its
# docstring, and the recorder is not one of them. The end-to-end tests of
# tests/unit/collector/test_fpm_sglbench_launcher.py run this driver on the logs of the real recorder. The
# releases a run is taken for are not among these names: the list is ``sglbench_rules.TESTED_RELEASES``, and
# the facts check holds the release of the headers to it (``BenchmarkRun._check_facts``).
RECORD_FORMAT = 3
# The format of the recorder in a run that measures power: the same lines, with the GPU of each scheduler
# process in its header and the two boundary lines of every power window in the leader log
# (sglbench_recorder.py ``POWER_RECORD_FORMAT``).
POWER_RECORD_FORMAT = 4
# The points whose power window is measured, as (phase, batch size, new tokens and cached tokens of one
# request): the two points the window has run for (sglbench_rules.py, the note on power). The window of every
# other point is reported as unavailable, with the word ``unsupported_power_point``.
POWER_POINTS = frozenset({(grid.PREFILL, 4, 2048, 0), (grid.DECODE, 4, 0, 8192)})
# A window is planned this much longer than the length the request asks for, so that the time between its two
# boundary reads reaches that length.
POWER_WINDOW_MARGIN = 1.25
# The most engine steps one power window takes.
POWER_MAX_STEPS = 2000
RECORDER_CLASS_NAME = "SglbenchRecorderScheduler"
LOG_FILE_PREFIX = "sched-"
LOG_FILE_SUFFIX = ".jsonl"

# The global warm-up is one prompt of 256 tokens, as in Dynamo's vLLM self-benchmark (_bench_step_warmup).
WARMUP_PROMPT_TOKENS = 256

# What ``engine.native.staging`` of a result says about how a stage is sent: one batch call of ``b`` prompts
# without DP attention, one balanced batch call of ``b`` prompts for every attention-DP rank with it.
STAGING_ONE_BATCH_CALL = "one_batch_call"
STAGING_BALANCED_BATCH_CALL = "balanced_batch_call"

# Request ids carry the first characters of the run id only, which keeps the recorder lines short. The
# artifact carries the whole run id.
RUN_TAG_CHARACTERS = 8

# Seconds between two reads of the recorder logs while a header or a batch line is awaited.
POLL_SECONDS = 0.02

# SGLang: srt/model_executor/forward_batch_info.py ``ForwardMode``; the recorder writes ``forward_mode.name``.
MODE_EXTEND = "EXTEND"
MODE_DECODE = "DECODE"
MODE_IDLE = "IDLE"

# The reason words of a failed point (see the module docstring for what each means here). They are the
# contract's: three are the strings of Dynamo's vLLM self-benchmark, and the cached-state and the step-record
# word stand for its ``real_seed_cache_validation_failed`` and ``no_fpm_before_deadline``.
REASON_BATCH_SIZE = contract.REASON_BATCH_SIZE_MISMATCH
REASON_CACHE = contract.REASON_CACHED_STATE_INVALID
REASON_PREFILL_TOKENS = contract.REASON_PREFILL_TOKENS_MISMATCH
REASON_DECODE_CONTEXT = contract.REASON_DECODE_CONTEXT_MISMATCH
REASON_NO_BATCHES = contract.REASON_NO_STEP_RECORD
# The four verdicts of Dynamo's content probe (_kvwarm_probe_content), which fail a text run here, and the
# contract's word for a dataset whose digest is not the given one. The driver gives ``content_too_shallow``;
# the launcher gives the others and takes the words from here.
REASON_DATASET_UNAVAILABLE = contract.REASON_DATASET_UNAVAILABLE
REASON_DATASET_DIGEST = contract.REASON_DATASET_DIGEST_MISMATCH
REASON_DATASET_EMPTY = contract.REASON_DATASET_EMPTY
REASON_TOKENIZER_UNAVAILABLE = contract.REASON_TOKENIZER_UNAVAILABLE
REASON_CONTENT_TOO_SHALLOW = contract.REASON_CONTENT_TOO_SHALLOW
# The other words every backend shares. The driver gives the first five; the launcher gives the last two, for
# a refusal by SGLang before the engine exists and for an engine variable that would change the run.
REASON_ENGINE_CALL = contract.REASON_ENGINE_CALL_FAILED
REASON_REJECTED = contract.REASON_REJECTED
REASON_FACTS_MISMATCH = contract.REASON_FACTS_MISMATCH
REASON_STOPPED = contract.REASON_STOPPED
REASON_INTERNAL = contract.REASON_INTERNAL
REASON_ENGINE_REFUSED = contract.REASON_ENGINE_REFUSED
REASON_UNDECLARED_ENVIRONMENT = contract.REASON_UNDECLARED_ENVIRONMENT
# SGLang's own reason words, written with the name of the backend in front as the contract requires of a word
# that only one backend has.
_OWN = rules.BACKEND + contract.BACKEND_REASON_SEPARATOR
REASON_NOT_COMPLETED = _OWN + "request_not_completed"
REASON_RECORDER_FAULT = _OWN + "recorder_fault"
REASON_HEADER = _OWN + "recorder_header_invalid"
REASON_SELF_TEST = _OWN + "self_test_failed"
REASON_TOKEN_RANGE = _OWN + "token_range_too_small"
# Two more of SGLang's own, which only a run with several attention-DP ranks gives. A request ran on
# another rank than the one it was planned for; the ranks did not run the kept batches of a stage in the same
# scheduler steps. Neither is staged again.
REASON_DP_PLACEMENT = _OWN + "dp_rank_placement_mismatch"
REASON_DP_STEP = _OWN + "dp_ranks_out_of_step"

# What is put behind the detail of a failure that was recorded after the soft deadline had ended the sweep: a
# batch written late for the last call, a stop during the shutdown, a result that could not be written. Such
# a result is failed and has no stop reason of the deadline, so this sentence is where it says that the
# deadline had passed. The sentence is the contract's, which every backend writes for such a result.
DEADLINE_PASSED = contract.DETAIL_TIME_BUDGET_PASSED

# The kinds of the ``diagnostics[]`` entries the driver writes. A limit SGLang lowered: the kind and the keys
# of the row of the facts check that found it (``rule``, ``verdict``, ``requested``, ``resolved``,
# ``detail``). A value of the header's ``host`` that the recorder could not read: ``{"kind", "name",
# "error"}``. Blocks that were left out of a failed result because the result could not be written with
# them: ``{"kind", "blocks", "error"}``.
DIAGNOSTIC_LIMIT_REDUCED = "engine_limit_reduced"
DIAGNOSTIC_HOST_UNREADABLE = "host_value_unreadable"
DIAGNOSTIC_BLOCKS_OMITTED = "blocks_omitted"

# ``protocol.timing`` of every result: a step is timed on the monotonic clock of the scheduler process, which
# is a host clock, and SGLang offers no GPU time of a model step. The status therefore says ``unavailable``
# for every word a request can ask for (``host`` and ``auto``; the capability table refuses ``gpu``).
TIMING_REASON = "an SGLang step is timed on the monotonic clock of its scheduler process; no GPU time is taken"

# ``protocol.ranks.alignment`` of a result with several attention-DP ranks, one of
# ``selfbench_contract.RANK_ALIGNMENTS``: SGLang's input blocker makes the ranks of a stage step together (the
# deviation note at ``BenchmarkRun._stage`` says what that leaves open). One rank has nothing to align and
# writes null.
RANK_ALIGNMENT = "engine_blocker"

# The self-test sends pairs of requests, and single requests to an engine that runs one request at a time
# (``Driver._self_test_requests``).
SELF_TEST_REQUESTS = 2
SELF_TEST_CHECKS = ("batch_shape", "aligned_prefix", "unaligned_prompt", "seven_token_run")
# The self-test calls that take free prompts: the batch-shape check and the seven-token run.
_SELF_TEST_FREE_CALLS = 2
# The unaligned prompt of the self-test is this many tokens longer than two cached units, which are whole pages.
# It then ends inside a page at every page size but 1 and 7. At those two it ends on a page boundary, and the
# check still holds the engine to the count it must report: the prompt less its last page (at page size 1 its
# last token).
_UNALIGNED_EXTRA_TOKENS = 7

# Seeds and prefill shots ask for one output token. Each then stores its prompt and nothing after it, which
# the planned cached counts assume (sglbench_content.py, "Conditions on the caller").
_ONE_OUTPUT_TOKEN = grid.PREFILL_OUTPUT_TOKENS

# The keys the record of the dataset of a text run must have. They are the four keys Dynamo's vLLM
# self-benchmark writes about its dataset (_kvwarm_load_texts). The record may hold the three other keys the
# content module writes (sglbench_content.py ``load_dataset``) and none beside these seven; it goes into
# ``protocol.content.dataset`` of the result as it is.
_KVWARM_DATASET_KEYS = ("path", "sha256", "collection_pool", "conversations")
_DATASET_KEYS = (*_KVWARM_DATASET_KEYS, "url", "downloaded", "cache_dir")
# The form of the digest of the record: the one ``selfbench_contract.sha256_hex`` gives, which the reader of a
# request holds every digest to.
_SHA256_HEX_DIGITS = 64
_LOWER_HEX_DIGITS = frozenset("0123456789abcdef")

# How the message of the content plan begins when a text chain has used every conversation of the pool
# (sglbench_content.py). test_fpm_sglbench_content.py expects these words of the plan; no test compares this copy.
_POOL_EXHAUSTED = "text pool exhausted"

# The response keys of one request, as the engine object returns them.
_RESPONSE_INT_KEYS = ("prompt_tokens", "cached_tokens", "completion_tokens", "num_retractions")
# The response key that names the attention-DP rank a request ran on: ``dp_rank`` of the ``meta_info``
# (srt/managers/tokenizer_manager.py ``TokenizerManager._handle_batch_output`` copies it from the output of the
# scheduler that ran the request, srt/managers/scheduler_components/output_streamer.py
# ``SchedulerOutputStreamer._stream_output_generation``). The engine object hands it over as an int, or as
# ``None`` when SGLang reported none. It is read only in a run with several ranks.
_RESPONSE_RANK_KEY = "dp_rank"

# The six limits of a recorder header. Each is an attribute of SGLang's Scheduler (srt/managers/scheduler.py):
# ``page_size`` and ``chunked_prefill_size`` (``None`` when chunking is off, ``Scheduler.init_chunked_prefill``),
# and the four values ``Scheduler.init_model_worker`` unpacks from ``TpModelWorker.get_worker_info``
# (srt/managers/tp_worker.py). ``max_running_requests`` is the per-rank cap after SGLang's own clamp.
_LIMIT_NAMES = (
    "page_size",
    "max_req_input_len",
    "max_total_num_tokens",
    "max_running_requests",
    "max_prefill_tokens",
    "chunked_prefill_size",
)
# Captured graph sizes: ``ModelRunner.decode_cuda_graph_runner.capture_bs`` and
# ``ModelRunner.prefill_cuda_graph_runner.capture_num_tokens`` (srt/model_executor/model_runner.py), as the
# recorder reads them.
_GRAPH_NAMES = ("decode_graph_sizes", "prefill_graph_sizes")
# The dtype of the KV pool as text: ``str(ModelRunner.kv_cache_dtype)``, which
# ``ModelRunner.configure_kv_cache_dtype`` sets in every scheduler process once it has loaded the model
# (srt/model_executor/model_runner.py; srt/mem_cache/kv_cache_dtype.py ``configure_kv_cache_dtype``). With
# ``--kv-cache-dtype auto`` it is the dtype of the model, or an FP8 dtype for a model whose quantization
# config asks for an FP8 KV cache, so only the scheduler process can tell.
_KV_STORED_DTYPE_NAME = "kv_cache_stored_dtype"
# The context length the model worker of a scheduler process serves with (sglbench_recorder.py says where the
# recorder reads it). It is ``engine.limits.context_length`` of the result.
_CONTEXT_LENGTH_NAME = "context_length"
# The GPU and the torch build of a scheduler process, each value read on its own by the recorder. The values
# of the first leader are ``engine.host`` of the result.
_HOST_NAME = "host"
_HOST_VALUE_NAMES = ("gpu_model", "gpu_count", "torch", "cuda")
# ``Scheduler.disable_radix_cache`` (srt/managers/scheduler.py, set in ``Scheduler.__init__`` from the cache
# build), in the header's ``checks`` block. The driver refuses no value of it: negated, it is
# ``engine.kv_cache.prefix_cache`` of the result, which the facts check holds against the request
# (sglbench_rules.py ``prefix_cache_check``).
_RADIX_CACHE_OFF_NAME = "disable_radix_cache"

# Header values that every scheduler process must report alike.
_AGREED_VALUES = (
    ("sglang_version",),
    *(("limits", name) for name in _LIMIT_NAMES),
    (_CONTEXT_LENGTH_NAME,),
    *((name,) for name in _GRAPH_NAMES),
    ("ranks", "tp_size"),
    (_KV_STORED_DTYPE_NAME,),
    ("checks", _RADIX_CACHE_OFF_NAME),
)

# Scheduler facts of the header's ``checks`` block that must be the boolean False, with the text of the
# rejection. Each is a plain attribute of SGLang's Scheduler (srt/managers/scheduler.py), read at both tags:
# ``is_hybrid_swa``, ``is_hybrid_ssm`` (set in ``Scheduler.__init__`` from the cache
# build), ``enable_priority_scheduling`` (``Scheduler.__init__``), ``is_mixed_chunk``
# (``Scheduler.init_chunked_prefill``), ``prefill_delayer`` (``Scheduler.init_schedule_policy``),
# ``min_free_slots_delayer`` (``Scheduler.init_model_worker``) and ``recv_skipper``
# (``Scheduler.init_watch_dog_memory_saver_input_blocker``). The recorder writes the last three as
# ``attribute is not None``. ``is_hip`` is srt/managers/schedule_policy.py ``_IS_HIP``.
# Each of them changes how a batch is admitted, what is cached or what the timed step holds, and the
# feasibility rules of sglbench_grid.py assume all of them off.
_CHECKS_FALSE = (
    ("is_hybrid_swa", "hybrid SWA or state-space models are not supported ({name}={v})"),
    ("is_hybrid_ssm", "hybrid SWA or state-space models are not supported ({name}={v})"),
    ("is_mixed_chunk", "--enable-mixed-chunk is not supported ({name}={v})"),
    ("enable_priority_scheduling", "schedule policy must be fcfs without priority scheduling ({name}={v})"),
    ("prefill_delayer", "the prefill delayer is not supported (also check SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE)"),
    ("min_free_slots_delayer", "min_free_slots_delay must not be set (got {name}={v})"),
    # A receive skipper exists only when scheduler_recv_interval is above 1
    # (srt/managers/scheduler_components/recv_skipper.py ``SchedulerRecvSkipper.maybe_create``). Requests of
    # one call could then enter the scheduler in different steps.
    ("recv_skipper", "scheduler_recv_interval must be 1 (got {name}={v})"),
    ("is_hip", "only NVIDIA CUDA is supported ({name}={v}); SGLang has AMD-only admission rules"),
)

# ``checks.input_blocker`` is not in the list above: it must be False without DP attention and True with it.
# The recorder writes it as ``Scheduler.input_blocker is not None``, and SGLang builds that object in every
# scheduler process exactly when SGLANG_ENABLE_COLOCATED_BATCH_GEN is set
# (``Scheduler.init_watch_dog_memory_saver_input_blocker``; srt/managers/scheduler_input_blocker.py
# ``SchedulerInputBlocker``). Without DP attention it would hold the requests of a call back for nothing. With
# DP attention it is what releases the requests of a balanced call on every rank in one step.
_BLOCKER_WITHOUT_DP = "SGLANG_ENABLE_COLOCATED_BATCH_GEN must be unset without DP attention ({name}={v})"
_BLOCKER_WITH_DP = (
    "SGLANG_ENABLE_COLOCATED_BATCH_GEN must be set under DP attention ({name}={v}); the launcher sets it "
    "before it builds the engine"
)

# Which reason a difference in one of the five scheduled counters stands for, in the order they are compared.
# ``None`` is a wrong cached count: the point is staged once more. The reasons are those Dynamo's vLLM
# self-benchmark gives for the same counters (_bench_fpm_validation_failure); it has a string of its own for
# the cached prefill tokens, where this driver re-stages.
_COUNTER_REASONS = (
    ("num_prefill_requests", REASON_BATCH_SIZE),
    ("num_decode_requests", REASON_BATCH_SIZE),
    ("sum_prefill_kv_tokens", None),
    ("sum_prefill_tokens", REASON_PREFILL_TOKENS),
    ("sum_decode_kv_tokens", REASON_DECODE_CONTEXT),
)


class _Failure(Exception):
    """A failure of the run. ``reason`` is ``<word>`` or ``<word>: <detail>``; ``_reason_and_detail`` parts it."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _reason_and_detail(text: str) -> tuple[str, str | None]:
    """The reason word and the detail of ``<word>`` or ``<word>: <detail>``.

    No reason word holds a colon followed by a space: a shared word has no colon and a word of SGLang's own
    has the one that follows the name of the backend.
    """
    word, separator, detail = text.partition(": ")
    return word, (detail if separator else None)


def _is_reason(word: object) -> bool:
    """Whether ``word`` is a reason a result of this producer may carry (selfbench_contract.py, ``_check_reason``)."""
    if type(word) is not str:
        return False
    if word in contract.RUN_FAILURE_REASONS or word in contract.POINT_FAILURE_REASONS:
        return True
    own = word[len(_OWN) :] if word.startswith(_OWN) else ""
    return bool(own) and not any(character.isspace() for character in own)


def utc_now() -> str:
    """The wall-clock time as the text a result carries in ``run.started_at`` and ``run.completed_at``.

    ISO 8601 in UTC with seconds, for example ``2026-11-14T10:00:00+00:00``. The launcher takes one reading when
    it starts and hands it over as ``RunSettings.started_at_utc``.
    """
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


class _CacheMiss(Exception):
    """A request found another number of cached tokens than planned. A point is then staged once more."""


class _Stopped(Exception):
    """The engine object said, after an engine call, that the run was told to stop. ``detail`` says after which."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def pool_cut_diagnostic(lines: Iterable[str]) -> dict:
    """The ``diagnostics[]`` entry for the notice about what the KV pool takes from the prefill block.

    ``lines`` are the lines of the notice as the launcher prints them for ``BenchmarkRun.prefill_pool_cut``.
    The launcher hands the entry to ``BenchmarkRun.add_diagnostic``; the numbers behind the lines are in
    ``grid.excluded[]`` of the result, in the entry with the detail ``sglbench_rules.DETAIL_POOL_CUT``.
    ``TypeError`` for anything but one or more lines; one str is not taken for the lines of a notice.
    """
    texts = None if isinstance(lines, str) else list(lines)
    if not texts or any(type(text) is not str for text in texts):
        shown = lines if texts is None else texts
        raise TypeError(f"the lines of the pool-cut notice must be a list of str that is not empty, got {shown!r}")
    return {"kind": rules.DETAIL_POOL_CUT, "lines": texts}


def _shown(value: object) -> str:
    """A header value for a message: JSON spelling for true, false and null, plain text otherwise."""
    if value is None or isinstance(value, bool):
        return json.dumps(value)
    return str(value)


def _same_json(first: object, second: object) -> bool:
    """True when two values are written as the same JSON; ``true`` is not ``1``. ``TypeError`` for other data."""
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def _is_int(value: object) -> bool:
    """True for an ``int`` that is not a ``bool``."""
    return type(value) is int


def _is_int_list(value: object, length: int) -> bool:
    return isinstance(value, list) and len(value) == length and all(_is_int(item) for item in value)


def _check_dataset_record(dataset: object) -> None:
    """Raise ``TypeError`` unless ``dataset`` is the record of the dataset of a text run.

    The record is the one ``sglbench_content.load_dataset`` returns: a dict with the four keys of
    ``_KVWARM_DATASET_KEYS`` and no key beside the seven of ``_DATASET_KEYS``. Its ``path`` is the file the
    texts were read from, a text that is not empty, and its ``sha256`` the 64 lower-case hexadecimal digits
    of a SHA-256. Its ``collection_pool`` is the name under which the kept half of the conversations is
    recorded (sglbench_content.py ``COLLECTION_POOL``), a text that is not empty, and its ``conversations``
    the number of kept texts, a whole number of at least 1: a text run cannot have taken its text from no
    conversation. Each of the three other keys is held when the record has it: ``url`` is the address a file
    was fetched from and ``cache_dir`` the folder it is kept in, each None for a local file and else a text
    that is not empty, and ``downloaded`` says whether the file was fetched for this run, a bool.

    The record goes into the result as it is, and no validator of the result holds these values, so a record
    with another key or with a value of another form is a fault of the caller that made it and is raised, not
    recorded as a failure of the run. The forms are all that is held: neither that the path is the file the
    texts were read from, nor that the digest is the one of its bytes, nor that the pool name is the content
    module's is looked at.
    """
    if not isinstance(dataset, dict):
        raise TypeError(f"dataset must be a dict, got {type(dataset).__name__}")
    absent_keys = [key for key in _KVWARM_DATASET_KEYS if key not in dataset]
    if absent_keys:
        raise TypeError(f"dataset must have the keys {_KVWARM_DATASET_KEYS}, it has no {absent_keys}")
    other_keys = sorted((key for key in dataset if key not in _DATASET_KEYS), key=repr)
    if other_keys:
        raise TypeError(f"dataset may have the keys {_DATASET_KEYS} only, it has {other_keys}")
    path = dataset["path"]
    if type(path) is not str or not path:
        raise TypeError(f"dataset['path'] must be a text that is not empty, got {path!r}")
    digest = dataset["sha256"]
    if type(digest) is not str or len(digest) != _SHA256_HEX_DIGITS or not set(digest) <= _LOWER_HEX_DIGITS:
        raise TypeError(
            f"dataset['sha256'] must be the {_SHA256_HEX_DIGITS} lower-case hexadecimal digits of a SHA-256, "
            f"got {digest!r}"
        )
    pool = dataset["collection_pool"]
    if type(pool) is not str or not pool:
        raise TypeError(f"dataset['collection_pool'] must be a text that is not empty, got {pool!r}")
    conversations = dataset["conversations"]
    if not _is_int(conversations) or conversations < 1:
        raise TypeError(f"dataset['conversations'] must be a whole number of at least 1, got {conversations!r}")
    for key in ("url", "cache_dir"):
        value = dataset.get(key)
        if value is not None and (type(value) is not str or not value):
            raise TypeError(f"dataset[{key!r}] must be None or a text that is not empty, got {value!r}")
    if "downloaded" in dataset and type(dataset["downloaded"]) is not bool:
        raise TypeError(f"dataset['downloaded'] must be a bool, got {dataset['downloaded']!r}")


# ---------------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------------


# The keys of ``RunSettings.engine``: what the launcher knows of the ``engine`` block of a result. The driver
# writes the other keys of the block from the recorder headers and from the request.
_LAUNCHER_ENGINE_KEYS = ("build", "argv", "kv_cache", "model", "native")
# The keys of ``engine.native`` the driver writes beside the launcher's.
_DRIVER_NATIVE_KEYS = (
    "limits",
    "staging",
    "recorder_format",
    "scheduler_processes",
    "enable_overlap",
    "content",
    "restaged_points",
    "self_test",
    "first_token_need",
)


@dataclasses.dataclass(frozen=True)
class RunSettings:
    """What the launcher hands over about one run. The driver changes none of it.

    The run is described by ``request``. From the document, read with its defaults
    (``selfbench_contract.read_request``), the driver takes the phases, the caps and the points manifest of
    the grid, ``run.time_budget_seconds`` as the soft deadline, ``run.output_path``, ``run.label`` (stamped
    on every step record as ``worker_id``), ``content.seed``, ``measurement.warmup_iterations`` and
    ``target.layout.dp``, the number of attention-DP ranks. The words ``content.source``, ``state.*`` and
    ``measurement.clock`` are written into the ``protocol`` block beside what the run resolved for them.

    ``engine``, ``checks`` and ``diagnostics`` are read when a result is built, not when the run is created,
    so what the launcher adds to them before ``write`` is written too.
    """

    # The request document as it was read from the request file, without the defaults: ``document`` of
    # ``selfbench_contract.parse_request``. Every result echoes it whole.
    request: dict
    # The SHA-256 of the bytes of the request file: ``sha256`` of ``selfbench_contract.parse_request``.
    request_sha256: str
    # New for every launch. Request ids carry its first RUN_TAG_CHARACTERS characters.
    run_id: str
    # The wall-clock time at which the launcher started, as ``utc_now`` gives it: ``run.started_at``.
    started_at_utc: str
    # The ``environment`` block of every result: the record of ``selfbench_contract.environment_record``.
    environment: dict
    # How many scheduler processes must have written a recorder header: SGLang's resolved ``tp_size``, which
    # under DP attention is the width over all attention-DP ranks.
    expected_scheduler_processes: int
    # SGLang's resolved ``prefill_max_requests`` and ``max_queued_requests``; None means unset.
    prefill_max_requests: int | None
    max_queued_requests: int | None
    # What the launcher knows of the ``engine`` block, under the keys of ``_LAUNCHER_ENGINE_KEYS``:
    #   ``build``     JSON data about the installed SGLang;
    #   ``argv``      the engine arguments as the launcher received them, a list of str;
    #   ``kv_cache``  ``{"argument": SGLang's resolved kv_cache_dtype}``;
    #   ``model``     ``{"path", "architectures", "dtype", "has_expert_layers"}`` of the model SGLang loaded;
    #   ``native``    SGLang's resolved ``tp_size``, ``attn_dp_size`` and ``moe`` (null or a mapping with
    #                 ``ep_size``), and whatever else the launcher records under SGLang's own names. It may
    #                 hold none of ``_DRIVER_NATIVE_KEYS``.
    # ``execute`` needs all five. A run that failed before the engine was built is written without them.
    engine: dict = dataclasses.field(default_factory=dict)
    # The rows of the facts check the launcher made before it built the engine, in the order it made them.
    # The rows the driver makes from the recorder headers follow them in ``checks[]``.
    checks: list = dataclasses.field(default_factory=list)
    # ``diagnostics[]`` entries of the launcher, each a dict with a ``kind``. The driver adds one entry for
    # every name of ``environment["retired_set"]`` that the list does not hold, and its own.
    diagnostics: list = dataclasses.field(default_factory=list)
    # How long the logs of a stage may lag behind its engine call.
    log_wait_seconds: float = 30.0
    # How long the recorder headers may take to appear.
    header_wait_seconds: float = 60.0
    # Where the prompts of the run come from, as the launcher resolved it:
    # ``sglbench_content.CONTENT_SEEDED_IDS`` or ``CONTENT_TEXT_CHAINS``. ``execute`` goes by the text pool
    # it is given and requires the two to agree, so a text run that reaches it without its pool sends
    # nothing.
    content_source: str = content.CONTENT_SEEDED_IDS


def _require_setting_int(name: str, value: object, minimum: int) -> None:
    if not _is_int(value):
        raise TypeError(f"settings.{name} must be an int, got {type(value).__name__}: {value!r}")
    if value < minimum:
        raise ValueError(f"settings.{name} must be >= {minimum}, got {value}")


def _require_setting_seconds(name: str, value: object, *, positive: bool) -> None:
    if type(value) not in (int, float):
        raise TypeError(f"settings.{name} must be a number of seconds, got {type(value).__name__}: {value!r}")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"settings.{name} must be finite and {'> 0' if positive else '>= 0'}, got {value!r}")


# ---------------------------------------------------------------------------------------------------------------
# Token range
# ---------------------------------------------------------------------------------------------------------------


def ordinary_token_range(size: int, excluded: Iterable[int]) -> tuple[int, int]:
    """The longest run of token ids in ``[0, size)`` that holds no excluded id, as ``(low, high)``.

    ``high`` is exclusive, as ``sglbench_content.ContentPlan`` takes it. ``excluded`` holds the special and
    added token ids of the served tokenizer; an id outside ``[0, size)`` excludes nothing. Of two runs of the
    same length the lower one is returned. Nothing is converted: ``size`` and every id must be an ``int`` and
    not a ``bool``. ``ValueError`` when ``size`` is below 1 or every id is excluded.

    Whether the range is large enough for a run is decided by ``BenchmarkRun.execute``, which knows the grid.
    """
    if not _is_int(size):
        raise TypeError(f"size must be an int, got {type(size).__name__}: {size!r}")
    if size < 1:
        raise ValueError(f"size must be >= 1, got {size}")
    inside = set()
    for token in excluded:
        if not _is_int(token):
            raise TypeError(f"an excluded token id must be an int, got {type(token).__name__}: {token!r}")
        if 0 <= token < size:
            inside.add(token)
    best_low, best_high = 0, 0
    low = 0
    # ``size`` closes the last run. A strict comparison keeps the first of two runs of equal length.
    for token in [*sorted(inside), size]:
        if token - low > best_high - best_low:
            best_low, best_high = low, token
        low = token + 1
    if best_high == best_low:
        raise ValueError(f"every token id in [0, {size}) is excluded: there is no ordinary token")
    return best_low, best_high


# ---------------------------------------------------------------------------------------------------------------
# Recorder logs
# ---------------------------------------------------------------------------------------------------------------


class RecorderLogs:
    """Incremental reader of one recorder directory (record format 3).

    The directory holds one file per scheduler process, ``sched-<pid>.jsonl``: one JSON object per line, the
    header first, then one line per batch, and a fault line for every recorder step that raised. ``poll``
    reads what was appended since the last call. A line without its newline is kept back until the rest
    arrives.

    After a poll:

    - ``headers`` maps a file name to its header line;
    - ``batches(name)`` is the list of the batch lines of one file in file order, without the lines of mode
      ``IDLE`` that hold no request and without the lines read before the last ``forget()``;
    - ``faults`` lists the fault lines as ``{"file", "where", "error"}``.

    Anything that is not a line of the format is added to ``faults`` with ``where`` set to ``"reader"`` and
    never repaired: a line that is not a JSON object, an unknown line type, a header that is not the first
    line, a batch line before the header, a batch line without ``mode`` and ``rids``, and a ``seq`` that does
    not count the batch lines of its file from 1. Such a line is not kept. The caller fails the run on any
    entry. The format number itself is in the header, which the caller checks; the other keys of a batch line
    are checked where they are used.
    """

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = os.fspath(directory)
        self.headers: dict[str, dict] = {}
        self.faults: list[dict] = []
        self._batches: dict[str, list[dict]] = {}
        self._power_events: dict[str, list[dict]] = {}
        self._offsets: dict[str, int] = {}
        self._partial: dict[str, bytes] = {}
        self._lines: dict[str, int] = {}
        self._batch_lines: dict[str, int] = {}

    def poll(self) -> None:
        """Read the new complete lines of every log file. A directory that does not exist yet holds no file."""
        try:
            names = sorted(os.listdir(self.directory))
        except FileNotFoundError:
            return
        for name in names:
            if name.startswith(LOG_FILE_PREFIX) and name.endswith(LOG_FILE_SUFFIX):
                self._read(name)

    def batches(self, name: str) -> list[dict]:
        """The kept batch lines of one file, oldest first. The list grows with every poll; do not change it."""
        return self._batches.setdefault(name, [])

    def power_events(self, name: str) -> list[dict]:
        """The kept power boundary lines of one file, oldest first. Only a leader log of format 4 holds any."""
        return self._power_events.setdefault(name, [])

    def forget(self) -> None:
        """Drop the batch lines read so far, so that a long run does not hold every line of it in memory.

        The lines stay counted: ``seq`` goes on from where it was. Headers and faults are kept. The power
        boundary lines are dropped with the batch lines.
        """
        for lines in self._batches.values():
            lines.clear()
        for events in self._power_events.values():
            events.clear()

    def _read(self, name: str) -> None:
        offset = self._offsets.get(name, 0)
        with open(os.path.join(self.directory, name), "rb") as handle:
            handle.seek(offset)
            data = handle.read()
        if not data:
            return
        self._offsets[name] = offset + len(data)
        *lines, rest = (self._partial.pop(name, b"") + data).split(b"\n")
        if rest:
            self._partial[name] = rest
        for raw in lines:
            number = self._lines.get(name, 0) + 1
            self._lines[name] = number
            self._take(name, number, raw)

    def _reader_fault(self, name: str, number: int, error: str) -> None:
        self.faults.append({"file": name, "where": "reader", "error": f"line {number}: {error}"})

    def _take(self, name: str, number: int, raw: bytes) -> None:
        try:
            record = json.loads(raw.decode("utf-8"))
        except ValueError as error:  # UnicodeDecodeError and json.JSONDecodeError are both ValueErrors
            self._reader_fault(name, number, f"not a JSON line: {error}")
            return
        if not isinstance(record, dict):
            self._reader_fault(name, number, f"not a JSON object: {type(record).__name__}")
            return
        kind = record.get("type")
        if kind == "fault":
            self.faults.append({"file": name, "where": record.get("where"), "error": record.get("error")})
        elif kind == "header":
            if number == 1:
                self.headers[name] = record
            else:
                self._reader_fault(name, number, "a header that is not the first line of its file")
        elif kind == "batch":
            if name in self.headers:
                self._take_batch(name, number, record)
            else:
                self._reader_fault(name, number, "a batch line in a file without a header")
        elif kind == "power":
            header = self.headers.get(name, {})
            if header.get("format") == POWER_RECORD_FORMAT and header.get("leader") is True:
                self.power_events(name).append(record)
            else:
                self._reader_fault(name, number, "a power line in a file without a format 4 leader header")
        else:
            self._reader_fault(name, number, f"unknown line type {kind!r}")

    def _take_batch(self, name: str, number: int, record: dict) -> None:
        expected = self._batch_lines.get(name, 0) + 1
        seq, mode, rids = record.get("seq"), record.get("mode"), record.get("rids")
        self._batch_lines[name] = seq if _is_int(seq) else expected
        # ``seq`` counts the batch lines of a file from 1, so a gap is a line that was lost.
        if not _is_int(seq) or seq != expected:
            self._reader_fault(name, number, f"batch line with seq {seq!r}, expected {expected}")
            return
        if type(mode) is not str or not isinstance(rids, list) or any(type(rid) is not str for rid in rids):
            self._reader_fault(name, number, "batch line without a mode and a list of request ids")
            return
        # Under DP attention SGLang gives a rank that has nothing to run an idle batch without requests
        # (srt/managers/scheduler_components/dp_attn.py ``get_idle_batch``, which calls
        # ``ScheduleBatch.prepare_for_idle``). Such a line belongs to no stage. It still has its ``seq``, so
        # a caller sees from the ``seq`` of the lines it does get that one was left out between them. Idle
        # lines were seen in the spike of 2026-11-18, after a call of one prompt, and in the runs of that day
        # among the seed steps of the default grid's decode cell; none lay inside a run (module docstring).
        if mode == MODE_IDLE and not rids:
            return
        self.batches(name).append(record)


def _header_value(name: str, header: dict, *path: str) -> object:
    """One value of a header. A missing key is an invalid header; a value the recorder could not read rejects."""
    value: object = header
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise _Failure(f"{REASON_HEADER}: {name}: the header has no {'.'.join(path)}")
        value = value[key]
    # The recorder writes a value it could not read as {"unreadable": <repr of the error>}.
    if isinstance(value, dict) and "unreadable" in value:
        raise _Failure(
            f"{REASON_REJECTED}: the recorder could not read {'.'.join(path)} in {name}: {value['unreadable']}"
        )
    return value


def _holding(lines: list[dict], wanted: frozenset[str]) -> list[tuple[int, dict]]:
    """The lines that hold at least one wanted request id, each with its position in ``lines``."""
    return [(position, line) for position, line in enumerate(lines) if not wanted.isdisjoint(line["rids"])]


def _batch_key(line: dict) -> tuple[str, tuple[str, ...]]:
    return line["mode"], tuple(sorted(line["rids"]))


def _decode_steps_as_extend(lines: list[dict]) -> list[dict]:
    """The lines of mode EXTEND among ``lines`` whose requests had all been extended by an earlier one of them.

    ``lines`` are the batch lines of one attention-DP rank that hold requests of one call, in log order. Only
    a run with several attention-DP ranks asks for this. Under DP attention SGLang turns the decode batch of
    a rank into an extend batch when another rank runs an extend batch in the same step, no rank idles and
    every rank reports that its prefill graphs can replay the step
    (srt/managers/scheduler_components/dp_attn.py ``SchedulerDPAttnAdapter.maybe_convert_decode_to_extend``;
    the report is the vote in ``prepare_mlp_sync_batch_raw``). Whether a given step is converted therefore
    depends on the engine, and the callers take either. A converted batch keeps its requests and its token
    count of the step. Its mode becomes EXTEND, every request computes one token after everything it holds so
    far, and ``extend_num_tokens`` is the number of requests (srt/managers/schedule_batch.py
    ``ScheduleBatch.convert_decode_to_extend``). In the log of the rank that is a line of mode EXTEND whose
    requests an earlier extend batch of the call had already extended: a decode step of those requests under
    another mode.

    A request that is chunked, with no other request beside its later part, gives such a line as well. So a
    caller concludes nothing from one by itself: ``BenchmarkRun._missing_batches`` only ends its wait on it,
    and ``BenchmarkRun._run_sequence`` only words by it a failure that the modes have already caused.

    Read in the source at both tags. No engine showed such a line.
    """
    extended: set[str] = set()
    found = []
    for line in lines:
        if line["mode"] != MODE_EXTEND:
            continue
        if extended.issuperset(line["rids"]):
            found.append(line)
        extended.update(line["rids"])
    return found


def _compare_counters(expected: dict[str, int], observed: dict[str, int], where: str = "") -> None:
    """Fail unless the counters observed for the kept batch are the ones the artifact derives from the point.

    ``where`` names the attention-DP rank of the batch in a run with several ranks; it is empty otherwise.
    """
    for key, reason in _COUNTER_REASONS:
        if observed[key] != expected[key]:
            detail = f"{where}{key} is {observed[key]} in the kept batch, the point plans {expected[key]}"
            if reason is None:
                raise _CacheMiss(detail)
            raise _Failure(f"{reason}: {detail}")


@dataclasses.dataclass
class _RankCall:
    """The requests of one engine call that belong to one attention-DP rank, and what that rank's log holds."""

    rank: int
    # The file name of the rank's leader log.
    log: str
    rids: list[str]
    prompts: list[list[int]]
    responses: list[dict]
    # (position among the batch lines of ``log`` since the call, batch line) of every line that holds a
    # request of the rank.
    batches: list[tuple[int, dict]]


@dataclasses.dataclass
class _Stage:
    """One engine call: its output-token count and its part on every attention-DP rank, in rank order."""

    output_tokens: int
    ranks: list[_RankCall]


# ---------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------


# The phases of a request (``workload.phases``) as the mode word of the grid module.
_MODES = {
    (grid.PREFILL,): grid.PREFILL,
    (grid.DECODE,): grid.DECODE,
    (grid.PREFILL, grid.DECODE): grid.AGG,
}

# How much of a failed result is written when it cannot be written whole (``BenchmarkRun.write``): everything;
# without the rows of the measured points; also without the ``engine``, ``protocol`` and ``grid`` blocks;
# and, last, with nothing but the request, the environment, the retired names and the reason
# ``internal_error``. Every level but the first says what it left out in a ``diagnostics[]`` entry of the
# kind ``DIAGNOSTIC_BLOCKS_OMITTED``.
_WHOLE, _WITHOUT_ROWS, _WITHOUT_BLOCKS, _BARE = range(4)
_OMITTED_AT = {
    _WITHOUT_ROWS: ["results"],
    _WITHOUT_BLOCKS: ["results", "engine", "protocol", "grid"],
    _BARE: ["results", "engine", "protocol", "grid", "checks", "diagnostics"],
}


class BenchmarkRun:
    """One benchmark run: its settings, its state and its result.

    ``recorder_dir`` is the directory the recorder of this run writes to. ``started_at`` is a reading of
    ``clock`` taken when the launcher started: the soft deadline counts from it, so the engine build is
    inside the deadline. ``clock`` and ``sleep`` are ``time.monotonic`` and ``time.sleep``, and ``now`` is
    ``utc_now``, unless a test replaces them.

    The constructor raises for what not even a failed result can be written without: a request the
    contract's reader refuses (``ValueError`` that starts with the key path), an output path or a run id that
    no result file and no request id can carry, and a request digest, a start time or an environment record
    with which the barest failed result does not pass the contract validator. Every other setting is checked
    by ``execute``, which records a bad one as a failure.

    ``mode`` is the grid module's word for the phases of the request, ``dp_size`` the number of attention-DP
    ranks (``target.layout.dp``) and ``output_path`` the path of the rank 0 result file
    (``run.output_path``); rank ``r`` above 0 is written beside it, at
    ``sglbench_artifact.rank_output_path(output_path, r)``.

    ``status`` is ``None`` until ``execute`` has returned or a failure was recorded, then ``"complete"``,
    ``"partial"`` or ``"failed"``. ``reason`` is ``None``, ``"timeout"`` or the failure in one line
    (``sglbench_artifact.failure_text``), which is the entry of ``errors`` of the result. ``failure`` is the
    record behind that line, ``stop_reason`` the stop reason of the result and ``exit_code`` the exit code
    the launcher ends with for the outcome (``selfbench_contract.exit_code``).
    """

    def __init__(
        self,
        settings: RunSettings,
        recorder_dir: str | os.PathLike[str],
        *,
        started_at: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], object] = time.sleep,
        now: Callable[[], str] = utc_now,
    ) -> None:
        if not isinstance(settings, RunSettings):
            raise TypeError(f"settings must be a RunSettings record, got {type(settings).__name__}")
        if type(settings.run_id) is not str:
            raise TypeError(f"settings.run_id must be a str, got {type(settings.run_id).__name__}")
        if type(started_at) not in (int, float) or not math.isfinite(started_at):
            raise TypeError(f"started_at must be a finite reading of the clock, got {started_at!r}")
        # The request with its defaults. What the reader refuses is raised: without a request there is no
        # output path, and so no file a failure could be written to.
        self._request = contract.read_request(settings.request)
        run = self._request["run"]
        self._mode = _MODES[tuple(self._request["workload"]["phases"])]
        # The number of rank files, and of the ranks every stage is sent to.
        self._dp_size = self._request["target"]["layout"]["dp"]
        self._output_path = run["output_path"]
        # The soft deadline in seconds, counted from ``started_at``.
        self._timeout_seconds = run["time_budget_seconds"]
        # Written into every step record as ``worker_id``.
        self._label = run["label"]
        self._content_seed = self._request["content"]["seed"]
        # Output tokens of the global warm-up; 0 skips it.
        self._warmup_iterations = self._request["measurement"]["warmup_iterations"]
        # The length of the power window the request asks for, in seconds; None for a run without power.
        self._power_window = self._request["measurement"]["power_window_seconds"]
        # These raise for a value that no result file and no request id can carry, for every rank.
        for rank in range(self._dp_size):
            artifact.rank_output_path(self._output_path, rank)
        artifact.merged_output_path(artifact.rank_output_path(self._output_path, 0))
        self._run_tag = settings.run_id[:RUN_TAG_CHARACTERS]
        content.request_id(self._run_tag, 0, "free", 0, self._dp_size - 1, 0)

        self.settings = settings
        self.recorder_dir = os.fspath(recorder_dir)
        self.logs = RecorderLogs(self.recorder_dir)
        self._started_at = started_at
        self._clock = clock
        self._sleep = sleep
        self._now = now

        self._executed = False
        self._finished = False
        self._execute_started_at: float | None = None
        self._ended_at: float | None = None
        # The wall-clock time of ``run.completed_at``: taken when ``execute`` ends, or when the first result
        # of a run that was never executed is built.
        self._completed_at: str | None = None
        self._failure: dict | None = None
        # Whether the soft deadline ended the sweep. The result is then partial, unless a failure is recorded
        # as well: a failed result has no stop reason of the deadline and says ``DEADLINE_PASSED``.
        self._timed_out = False
        self._grid: grid.Grid | None = None
        # The ``grid`` block of the result: what ``sglbench_rules.grid`` returned, without its points.
        self._grid_block: dict | None = None
        # The caps of the request as the record of the grid module, None until the grid was planned.
        self._caps: grid.SampleCaps | None = None
        # The ``engine`` block of the result without its ``native`` block, None until the headers were
        # accepted; and the rows of the facts check made from it.
        self._engine: dict | None = None
        self._fact_rows: list[dict] = []
        # The ``diagnostics[]`` entries of the driver and those given to ``add_diagnostic``.
        self._diagnostics: list[dict] = []
        self._limits: grid.Limits | None = None
        self._plan: content.ContentPlan | None = None
        # The text pool and the record of its dataset, both None in a run with seeded token ids.
        self._text_pool: content.TextPool | None = None
        self._dataset: dict | None = None
        self._on_grid: Callable[[], object] | None = None
        # The leader log of every attention-DP rank, in rank order; empty until the headers were read. The
        # followers are the logs of the other scheduler processes, which exist only without DP attention.
        self._leaders: list[str] = []
        self._followers: list[str] = []
        self._enable_overlap: bool | None = None
        # The dtype of the KV pool that every scheduler process reported, None until the headers were checked.
        self._kv_cache_stored_dtype: str | None = None
        self._measurements: list[dict] = []
        self._restaged: list[int] = []
        self._current_point: dict | None = None
        self._free_calls = 0
        # The last call that was checked: its point, its output tokens and, for every rank, its request ids
        # and how many lines of the rank's leader log held them.
        self._checked: tuple[int, int, list[tuple[frozenset[str], int]]] | None = None
        self._self_test_passed: list[str] = []
        self._first_tokens: dict[str, int] | None = None
        self._spare_first_tokens = 0
        # How much of the result is written (``_WHOLE`` to ``_BARE``), and the entry that says what a level
        # below ``_WHOLE`` left out and why.
        self._level = _WHOLE
        self._omission: dict | None = None
        self._write_started = False
        self._written: dict | None = None
        # The barest failed result must be one the contract validator accepts, for every rank: the launcher
        # then always has a file to say a failure in. What the artifact module raises for the request digest,
        # the start time or the environment record is raised here.
        trial = {"point": None, "reason": REASON_INTERNAL, "detail": None, "engine_message": None}
        for rank in range(self._dp_size):
            self._payload(rank, level=_BARE, failure=trial, completed_at=settings.started_at_utc)

    # ------------------------------------------------------------------ outcome

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def dp_size(self) -> int:
        return self._dp_size

    @property
    def output_path(self) -> str:
        return self._output_path

    @property
    def status(self) -> str | None:
        if self._failure is not None:
            return artifact.STATUS_FAILED
        if not self._finished:
            return None
        if self._timed_out and len(self._measurements) < self._expected_points():
            return artifact.STATUS_PARTIAL
        return artifact.STATUS_COMPLETE

    @property
    def reason(self) -> str | None:
        status = self.status
        if status == artifact.STATUS_PARTIAL:
            return artifact.STOP_REASON_TIMEOUT
        if status != artifact.STATUS_FAILED:
            return None
        return artifact.failure_text(self._failure)

    @property
    def failure(self) -> dict | None:
        """``{"point", "reason", "detail", "engine_message"}`` of the failure that was recorded, or ``None``."""
        return copy.deepcopy(self._failure)

    @property
    def stop_reason(self) -> str | None:
        """``"timeout"`` for a partial run, ``"signal"`` for a run that failed as ``stopped``, else ``None``."""
        status = self.status
        if status == artifact.STATUS_PARTIAL:
            return artifact.STOP_REASON_TIMEOUT
        if status == artifact.STATUS_FAILED:
            return self._stop_reason_of(self._failure)
        return None

    @property
    def exit_code(self) -> int:
        """The exit code of the launcher for the outcome. ``RuntimeError`` while the run has none."""
        status = self.status
        if status is None:
            raise RuntimeError("the run has no outcome yet: execute has not returned and no failure was recorded")
        return contract.exit_code(status, None if self._failure is None else self._failure["reason"])

    def record_failure(self, reason: str, detail: str | None = None, engine_message: str | None = None) -> None:
        """Record a failure that belongs to no point. The first failure of a run is kept; later ones change nothing.

        ``reason`` is a reason word: one of the contract's shared words or one of SGLang's own
        (``sglang:<word>``). ``detail`` is what there is to say about it. ``engine_message`` is SGLang's own
        text; the reason ``engine_refused`` requires it. ``ValueError`` for a word that is no reason and for
        ``engine_refused`` without the engine's text, ``TypeError`` for a detail or a message that is not a
        str or is empty.

        Before ``execute`` the result then has no ``engine``, ``protocol`` or ``grid`` block. After it, a
        complete or partial run becomes failed and keeps the rows of the points that completed. The reason
        ``stopped`` gives the result the stop reason ``signal``; every other reason leaves it null, and a
        failure recorded after the soft deadline had ended the sweep has ``DEADLINE_PASSED`` at the end of
        its detail.
        """
        if not _is_reason(reason):
            raise ValueError(
                f"reason must be a shared reason word of the contract or {_OWN}<word>, got {reason!r}; the "
                "detail is another argument"
            )
        for name, text in (("detail", detail), ("engine_message", engine_message)):
            if text is not None and (type(text) is not str or not text):
                raise TypeError(f"{name} must be a str that is not empty, or None, got {text!r}")
        if reason == REASON_ENGINE_REFUSED and engine_message is None:
            raise ValueError(f"the reason {REASON_ENGINE_REFUSED!r} needs the engine's text as engine_message")
        self._fail(reason, detail, None, engine_message)

    def _fail(self, reason: str, detail: str | None, point: dict | None, engine_message: str | None = None) -> None:
        # Once the files are written the outcome is the one they carry: a later failure changes nothing.
        if self._failure is not None or self._written is not None:
            return
        if self._timed_out:
            detail = DEADLINE_PASSED if detail is None else f"{detail}; {DEADLINE_PASSED}"
        self._failure = {"point": point, "reason": reason, "detail": detail, "engine_message": engine_message}

    def _fail_as(self, text: str, point: dict | None) -> None:
        """Record the failure a ``_Failure`` carries: ``<word>`` or ``<word>: <detail>``."""
        reason, detail = _reason_and_detail(text)
        self._fail(reason, detail, point)

    @staticmethod
    def _stop_reason_of(failure: dict) -> str | None:
        """The stop reason of a failed result: ``signal`` exactly for the reason ``stopped``."""
        return artifact.STOP_REASON_SIGNAL if failure["reason"] == REASON_STOPPED else None

    def add_diagnostic(self, entry: dict) -> None:
        """Add one entry to ``diagnostics[]`` of the result.

        ``entry`` is a dict of JSON data with a ``kind`` that is a str, for example ``pool_cut_diagnostic``
        of the lines the launcher prints, or what the launcher has to say about the engine's shutdown. An
        entry that is the same JSON as one the run or the launcher's list already holds is written once
        (``_diagnostic_entries``), and nothing is added once the files are written. ``TypeError`` for
        another shape; ``ValueError`` for the kind of a retired name, whose entries the driver makes itself
        from the environment record.
        """
        if not isinstance(entry, dict) or type(entry.get("kind")) is not str or not entry["kind"]:
            raise TypeError(f"a diagnostics entry must be a dict with a kind that is a str, got {entry!r}")
        if entry["kind"] == contract.DIAGNOSTIC_RETIRED_NAME:
            raise ValueError("the entries of the retired names are made from the environment record")
        try:
            # The serialization the result is written with (sglbench_artifact.py): no NaN, and no key that
            # json would have to turn into text.
            copied = json.loads(json.dumps(entry, allow_nan=False, skipkeys=False))
        except (TypeError, ValueError) as error:
            raise TypeError(f"a diagnostics entry must be JSON data: {error}") from error
        if copied != entry:
            raise TypeError(f"a diagnostics entry must be JSON data with a str for every key, got {entry!r}")
        if self._written is None:
            self._diagnostics.append(copied)

    def prefill_pool_cut(self) -> grid.PoolCut | None:
        """What the KV pool takes from the generated prefill block of this run, or ``None``.

        ``None`` also before the grid exists, for a decode run and for a run with a points manifest: a manifest
        point that does not fit the pool is refused by name, and the decode block is not looked at
        (sglbench_grid.py, above ``PoolCut``, says why). The numbers of the record are in ``grid.excluded[]``
        of the result (sglbench_rules.py ``grid``); the launcher prints a notice from it and hands the lines
        of the notice over for ``diagnostics[]`` (``pool_cut_diagnostic``).
        """
        if self._limits is None or self._grid is None or self._grid.source != grid.SOURCE_GENERATED:
            return None
        if self._mode not in (grid.PREFILL, grid.AGG):
            return None
        return grid.prefill_pool_cut(self._limits, self._caps)

    # ------------------------------------------------------------------ execute

    def execute(
        self,
        engine: object,
        *,
        token_low: int,
        token_high: int,
        text_pool: content.TextPool | None = None,
        dataset: dict | None = None,
        on_grid: Callable[[], object] | None = None,
    ) -> None:
        """Run the benchmark against ``engine``. The ids the run makes up are in ``[token_low, token_high)``.

        Without ``text_pool`` the prompts are seeded token ids of that range. With it the run is a text run:
        every prompt is made of the pool's conversations, apart from the allocated first tokens, which come
        from that range (sglbench_content.py). The ids of a conversation are the pool's and can lie outside
        the range.
        ``dataset`` is then the record of the file the pool was made from, a dict with at least the keys
        ``path``, ``sha256``, ``collection_pool`` and ``conversations``. It is written as
        ``protocol.content.dataset`` of the result as it is. The two
        arguments are given together or not at all: ``TypeError`` otherwise, for a pool of another type and
        for a record that is not the one the content module writes (``_check_dataset_record``).

        ``engine`` offers two calls. ``generate(prompts, rids, max_new_tokens)`` sends one batch call and
        returns one response dict per request. ``stop_requested()`` returns True when the run was told to
        stop and False otherwise; the driver asks after every ``generate``, also after one that raised, and
        on True it sends nothing more: the run fails with the reason ``stopped``, the stop reason ``signal``
        and the points measured so far. The launcher answers it from SGLang's own flag
        (sglbench_compat.py ``stop_requested``) and from a stop signal that its own handler noted and an
        engine call kept from reaching it (sglbench_launcher.py ``_EngineAdapter``).

        ``on_grid`` is called once, without arguments, when the grid is planned and before any request is
        sent, also when the grid misses a phase and the run then fails. It is the caller's chance to say
        something about the grid while the run still has all its time before it (the launcher's lines about
        ``prefill_pool_cut``, which it also hands to ``add_diagnostic``). It is not called when no grid could
        be planned. An exception it raises is a failure of the run like any other.

        A failure of the run is recorded, not raised: see ``status`` and ``reason``. An exception that is not
        an ``Exception`` (``SystemExit``, ``KeyboardInterrupt``) passes through, for the caller to record as a
        stop. A second call raises ``RuntimeError``. A run that already holds a failure sends nothing.
        """
        if self._executed:
            raise RuntimeError("execute was already called for this run")
        if (text_pool is None) != (dataset is None):
            given, absent = ("text_pool", "dataset") if dataset is None else ("dataset", "text_pool")
            raise TypeError(f"text_pool and dataset must be given together: {given} was given without {absent}")
        if text_pool is not None:
            if not isinstance(text_pool, content.TextPool):
                raise TypeError(f"text_pool must be a TextPool, got {type(text_pool).__name__}")
            _check_dataset_record(dataset)
        self._executed = True
        self._text_pool, self._dataset = text_pool, dataset
        self._on_grid = on_grid
        if self._failure is not None:
            return
        self._execute_started_at = self._clock()
        try:
            self._run(engine, token_low, token_high)
            self._finished = True
        except _Failure as failure:
            self._fail_as(failure.reason, self._current_point)
        except _Stopped as stop:
            # A stop is no finding about the point that was being staged, so the failure names none; the
            # detail says which call the stop was found after.
            self._fail(REASON_STOPPED, stop.detail, None)
        except Exception as error:
            exhausted = isinstance(error, ValueError) and str(error).startswith(_POOL_EXHAUSTED)
            if self._text_pool is not None and exhausted:
                # A text chain used every conversation of the pool before a prompt was complete. That is a
                # finding about the dataset and about the point that asked for the prompt, not a fault of the
                # code. The check before the sweep is meant to make it impossible.
                self._fail(REASON_CONTENT_TOO_SHALLOW, str(error), self._current_point)
                return
            # An unexpected exception is not a finding about a point, so it names none in the result. The
            # point that was being staged is said in the text.
            point = self._current_point
            where = "" if point is None else f" (while staging benchmark_id={point['benchmark_id']})"
            self._fail(REASON_INTERNAL, f"{type(error).__name__}: {error}{where}", None)
        finally:
            self._ended_at = self._clock()
            self._completed_at = self._now()

    def _run(self, engine: object, token_low: int, token_high: int) -> None:
        self._check_settings()
        self._check_request()
        headers = self._wait_for_headers()
        self._check_headers(headers)
        self._limits = self._limits_of(headers)
        self._engine = self._engine_block(headers)
        self._check_facts()
        built = self._build_grid()
        if self._on_grid is not None:
            self._on_grid()
        if built.missing_phases:
            # The rows of a phase the request asks for cannot be measured on this engine at all.
            phases = ", ".join(built.missing_phases)
            raise _Failure(f"{REASON_REJECTED}: no feasible benchmark points for phase(s): {phases}")
        self._check_request_caps(headers)
        self._plan = self._content_plan(token_low, token_high)
        self._check_protocol()
        self._dry_build()
        self._require_no_fault()
        self._run_self_test(engine)
        self._warm_up(engine)
        for point in built.points:
            self._require_no_fault()
            # The soft deadline is looked at between two points only, and before the first one. A point that
            # has started is finished; a deadline that passes after the last point leaves the run complete.
            if self._clock() - self._started_at >= self._timeout_seconds:
                self._timed_out = True
                # No call follows the last one, so the look for a batch that was written late for it is made
                # here, as at the end of the sweep. The deadline is noted first: a late batch then fails the
                # run, and the failed result says in its detail that the deadline had passed
                # (``DEADLINE_PASSED``) and keeps the rows that completed.
                self._refuse_late_batches()
                return
            record = point.as_dict()
            self._current_point = record
            self._measurements.append(self._measure(engine, point, record))
            self._current_point = None
        self._require_no_fault()
        self._refuse_late_batches()

    def _check_settings(self) -> None:
        settings = self.settings
        _require_setting_int("expected_scheduler_processes", settings.expected_scheduler_processes, 1)
        _require_setting_seconds("log_wait_seconds", settings.log_wait_seconds, positive=False)
        _require_setting_seconds("header_wait_seconds", settings.header_wait_seconds, positive=False)
        sources = (content.CONTENT_SEEDED_IDS, content.CONTENT_TEXT_CHAINS)
        if settings.content_source not in sources:
            raise ValueError(f"settings.content_source must be one of {sources}, got {settings.content_source!r}")
        if settings.content_source == content.CONTENT_TEXT_CHAINS and self._text_pool is None:
            raise TypeError("settings.content_source names dataset text, and execute was given no text pool")
        if settings.content_source == content.CONTENT_SEEDED_IDS and self._text_pool is not None:
            raise TypeError("settings.content_source names seeded token ids, and execute was given a text pool")
        for name in ("checks", "diagnostics"):
            if not isinstance(getattr(settings, name), list):
                raise TypeError(f"settings.{name} must be a list, got {type(getattr(settings, name)).__name__}")
        # The launcher's parts of the ``engine`` block: all of them, and nothing the driver writes itself.
        parts = settings.engine
        if not isinstance(parts, dict):
            raise TypeError(f"settings.engine must be a dict, got {type(parts).__name__}")
        if set(parts) != set(_LAUNCHER_ENGINE_KEYS):
            raise ValueError(
                f"settings.engine must have exactly the keys {list(_LAUNCHER_ENGINE_KEYS)}, "
                f"got {sorted(parts, key=repr)}"
            )
        for name in ("kv_cache", "model", "native"):
            if not isinstance(parts[name], dict):
                raise TypeError(f"settings.engine[{name!r}] must be a dict, got {type(parts[name]).__name__}")
        if set(parts["kv_cache"]) != {"argument"}:
            raise ValueError(
                "settings.engine['kv_cache'] must have exactly the key 'argument', "
                f"got {sorted(parts['kv_cache'], key=repr)}"
            )
        clash = sorted(key for key in parts["native"] if key in _DRIVER_NATIVE_KEYS)
        if clash:
            raise ValueError(f"settings.engine['native'] may not contain {clash}: the driver writes these keys")

    def _check_request(self) -> None:
        """Refuse a request that no measured result could echo.

        The contract validator holds the request echo of every result that is not failed to SGLang's
        capability table (selfbench_contract.py ``validate_result``), and the launcher refuses such a request
        before it builds the engine. A request that reaches this point against the table would be measured
        and then lose its rows when the result is built, so it is refused here, before any request is sent.
        The content of the run is held to the word of the request in the same way.
        """
        refusals = contract.request_refusals(rules.capabilities(), self.settings.request)
        if refusals:
            raise _Failure(f"{REASON_REJECTED}: {refusals[0]['message']}")
        asked = self._request["content"]["source"]
        resolved = content.content_word(self.settings.content_source)
        if asked != contract.AUTO and asked != resolved:
            raise _Failure(
                f"{REASON_REJECTED}: the request asks for the content {asked!r} and the run was set up for {resolved!r}"
            )

    # ------------------------------------------------------------------ headers

    def _wait_for_headers(self) -> dict[str, dict]:
        """Wait for one valid header per scheduler process and find the leader of every attention-DP rank."""
        expected = self.settings.expected_scheduler_processes
        deadline = self._clock() + self.settings.header_wait_seconds
        while True:
            self.logs.poll()
            if len(self.logs.headers) >= expected:
                break
            if self._clock() >= deadline:
                faults = f"; recorder faults: {self.logs.faults}" if self.logs.faults else ""
                raise _Failure(
                    f"{REASON_HEADER}: {len(self.logs.headers)} of {expected} recorder header(s) in "
                    f"{self.recorder_dir} after {self.settings.header_wait_seconds} s{faults}"
                )
            self._sleep(POLL_SECONDS)
        headers = {name: self.logs.headers[name] for name in sorted(self.logs.headers)}
        if len(headers) != expected:
            raise _Failure(f"{REASON_HEADER}: {len(headers)} recorder headers, expected {expected}: {list(headers)}")
        leaders = []
        for name, header in headers.items():
            record_format = RECORD_FORMAT if self._power_window is None else POWER_RECORD_FORMAT
            if not _is_int(header.get("format")) or header["format"] != record_format:
                raise _Failure(f"{REASON_HEADER}: {name}: format {header.get('format')!r}, expected {record_format}")
            # A power window is measured on steps without a captured graph, launched by overlap scheduling:
            # the recorder says of each process that it reads the energy counters, that overlap is on and
            # that the engine captured no graph.
            if self._power_window is not None and (
                header.get("power_mode") is not True
                or header.get("enable_overlap") is not True
                or header.get("prefill_graph_sizes") != []
                or header.get("decode_graph_sizes") != []
            ):
                raise _Failure(f"{REASON_HEADER}: SGLang power requires eager mode with overlap on ({name})")
            # SGLang logs a class replacement that failed and builds the stock scheduler
            # (srt/plugins/hook_registry.py ``HookRegistry.apply_hooks``), and a plugin that registers later
            # displaces the recorder. The class name in the header is the only sign of either.
            if header.get("class") != RECORDER_CLASS_NAME:
                raise _Failure(
                    f"{REASON_HEADER}: {name}: class {header.get('class')!r}, expected {RECORDER_CLASS_NAME!r}"
                )
            # ``leader``: this process reads the tokenizer socket (srt/managers/scheduler.py
            # ``Scheduler.init_ipc_channels`` sets ``recv_from_tokenizer`` there and None elsewhere).
            leader = _header_value(name, header, "leader")
            if type(leader) is not bool:
                raise _Failure(f"{REASON_HEADER}: {name}: leader is {leader!r}, expected true or false")
            if leader:
                leaders.append(name)
        self._leaders = self._leaders_by_rank(headers, leaders)
        self._followers = [name for name in headers if name not in self._leaders]
        overlap = headers[self._leaders[0]].get("enable_overlap")
        self._enable_overlap = overlap if type(overlap) is bool else None
        return headers

    def _leaders_by_rank(self, headers: dict[str, dict], leaders: list[str]) -> list[str]:
        """The leader log of every attention-DP rank, in rank order, from the headers that say ``leader``.

        Without DP attention exactly one process is a leader. With it every rank must have exactly one: SGLang
        gives a request socket to every process whose ``attn_tp_rank`` is 0 (srt/managers/scheduler.py
        ``Scheduler.init_ipc_channels``), one per attention-DP rank, and the DP controller sends that process
        the requests of its rank. The rank is ``ranks.attn_dp_rank`` of the header (srt/runtime_context.py
        ``get_parallel``). In the runs of 2026-11-18 (module docstring) both scheduler processes of every
        engine were leaders, with ranks 0 and 1, and the requests whose responses named a rank were found in
        the log of that rank's leader. A rank without a leader, or with two, was not run on an engine.
        """
        size = self._dp_size
        if size == 1:
            if len(leaders) != 1:
                raise _Failure(f"{REASON_HEADER}: {len(leaders)} leader header(s), expected exactly one: {leaders}")
            return leaders
        by_rank: dict[int, list[str]] = {}
        for name in leaders:
            rank = _header_value(name, headers[name], "ranks", "attn_dp_rank")
            if not _is_int(rank) or not 0 <= rank < size:
                raise _Failure(
                    f"{REASON_HEADER}: {name}: attn_dp_rank is {_shown(rank)}, expected one of {list(range(size))}"
                )
            by_rank.setdefault(rank, []).append(name)
        for rank in sorted(by_rank):
            if len(by_rank[rank]) != 1:
                raise _Failure(
                    f"{REASON_HEADER}: {len(by_rank[rank])} leader headers for attention-DP rank {rank}, "
                    f"expected exactly one: {by_rank[rank]}"
                )
        missing = [rank for rank in range(size) if rank not in by_rank]
        if missing:
            raise _Failure(
                f"{REASON_HEADER}: no leader header for attention-DP rank(s) {missing}, expected exactly one "
                f"for each of {list(range(size))}: the leaders are {leaders}"
            )
        return [by_rank[rank][0] for rank in range(size)]

    def _check_headers(self, headers: dict[str, dict]) -> None:
        """Refuse what the feasibility rules and the timing do not cover, as every scheduler process reports it."""
        for name, header in headers.items():
            self._check_header(name, header)
        if self._dp_size > 1 and self._followers:
            # A scheduler process without a request socket is, under DP attention, a TP rank inside an
            # attention-DP rank (``attn_tp_size`` above 1). It would run the batches of its rank's leader. The
            # comparison of a follower with its leader (``_missing_batches``) was only seen on engines
            # without DP attention, so the layout is refused here as the launcher refuses it before the
            # engine is built.
            raise _Failure(
                f"{REASON_REJECTED}: attention TP above 1 inside an attention-DP rank is not supported: "
                f"{self._followers} hold no request socket"
            )
        for path in _AGREED_VALUES:
            values = [_header_value(name, header, *path) for name, header in headers.items()]
            if any(value != values[0] for value in values[1:]):
                raise _Failure(
                    f"{REASON_REJECTED}: scheduler processes disagree on {path[-1]}: {json.dumps(values, default=repr)}"
                )
        # Every scheduler process holds a KV pool of its own, and all of them have now reported the same
        # dtype, so the one of the first leader is the dtype of the run. It is held against the KV-cache
        # label of the request by the facts check (sglbench_rules.py ``kv_stored_dtype_check``).
        leader = self._leaders[0]
        self._kv_cache_stored_dtype = _header_value(leader, headers[leader], _KV_STORED_DTYPE_NAME)

    def _check_header(self, name: str, header: dict) -> None:
        def read(*path: str) -> object:
            return _header_value(name, header, *path)

        def reject(text: str) -> None:
            raise _Failure(f"{REASON_REJECTED}: {text}")

        # ``sglang.__version__``, as the scheduler process imports it: a text, which is ``engine.version`` of the
        # result. Which releases a run is taken for is a rule of the facts check (sglbench_rules.py
        # ``release_check``), so a header of another release ends the run there, with its row.
        version = read("sglang_version")
        if type(version) is not str or not version:
            raise _Failure(f"{REASON_HEADER}: {name}: sglang_version is {version!r}, expected a string")
        for limit in _LIMIT_NAMES:
            read("limits", limit)
        for graph in _GRAPH_NAMES:
            read(graph)
        # The recorder writes the text of a torch dtype, for example "torch.bfloat16", and marks a value that
        # is no torch dtype as one it could not read. Which dtypes a cell admits is a rule of the facts check.
        stored = read(_KV_STORED_DTYPE_NAME)
        if type(stored) is not str or not stored:
            raise _Failure(f"{REASON_HEADER}: {name}: {_KV_STORED_DTYPE_NAME} is {stored!r}, expected a string")
        context = read(_CONTEXT_LENGTH_NAME)
        if not _is_int(context) or context < 1:
            raise _Failure(
                f"{REASON_HEADER}: {name}: {_CONTEXT_LENGTH_NAME} is {context!r}, expected a whole number of at least 1"
            )
        # Whether the radix cache is off is a fact of the result and no refusal of the driver's; the facts
        # check decides (see ``_RADIX_CACHE_OFF_NAME``).
        radix_cache_off = read("checks", _RADIX_CACHE_OFF_NAME)
        if type(radix_cache_off) is not bool:
            raise _Failure(
                f"{REASON_HEADER}: {name}: {_RADIX_CACHE_OFF_NAME} is {radix_cache_off!r}, expected true or false"
            )
        # The four values of ``host`` are read one by one by the recorder, and each may be marked as one it
        # could not read; a header without one of the names is not a header of this format.
        host = header.get(_HOST_NAME)
        absent = [key for key in _HOST_VALUE_NAMES if not isinstance(host, dict) or key not in host]
        if absent:
            raise _Failure(f"{REASON_HEADER}: {name}: the header has no {_HOST_NAME} with {', '.join(absent)}")
        # With overlap scheduling off the result of a batch normally carries no copy event:
        # ``Scheduler.run_batch`` (srt/managers/scheduler.py) records one on its overlap path, and off it only
        # for the auxiliary output of a sampling observer (``Scheduler._copy_auxiliary_output_to_cpu``). The
        # recorder's output time could then lie before the end of the GPU work of the batch.
        overlap = read("enable_overlap")
        if overlap is not True:
            reject(
                f"overlap scheduling is off (enable_overlap={_shown(overlap)}); "
                "the output time of a batch would not follow its GPU work"
            )
        for key, text in _CHECKS_FALSE:
            value = read("checks", key)
            if value is not False:
                reject(text.format(name=key, v=_shown(value)))
        # ``Scheduler.schedule_policy``: every policy but fcfs reorders the waiting queue
        # (srt/managers/schedule_policy.py ``SchedulePolicy.calc_priority``).
        policy = read("checks", "schedule_policy")
        if policy != "fcfs":
            reject(f"schedule policy must be fcfs without priority scheduling (schedule_policy={_shown(policy)})")
        # After an extend batch SGLang admits no prefill for this many rounds (srt/managers/scheduler.py
        # ``Scheduler._should_defer_prefill``), so decode batches would run between the extend batches of one
        # call.
        interval = read("checks", "prefill_decode_interval")
        if interval is not None and not (_is_int(interval) and interval == 0):
            reject(
                f"prefill_decode_interval must be 0 (got {_shown(interval)}); SGLang sets 22 for some Qwen3-VL setups"
            )
        # ``Scheduler.max_new_tokens_limit`` is SGLANG_MAX_NEW_TOKENS_LIMIT; SGLang applies it when it is above
        # 0 (``Scheduler.init_req_max_new_tokens``). Below seven a decode run has fewer than six decode batches.
        limit = read("checks", "max_new_tokens_limit")
        if limit is not None and not (_is_int(limit) and (limit <= 0 or limit >= grid.DECODE_OUTPUT_TOKENS)):
            reject(
                f"SGLANG_MAX_NEW_TOKENS_LIMIT={_shown(limit)} is below the "
                f"{grid.DECODE_OUTPUT_TOKENS} output tokens of a decode run"
            )
        # The cap SGLang applies to running plus new requests is ``pp_max_micro_batch_size``
        # (``Scheduler.get_num_allocatable_reqs``). The grid uses ``max_running_requests``, so the two must be
        # the same number.
        micro_batch, running = read("checks", "pp_max_micro_batch_size"), read("limits", "max_running_requests")
        if not _is_int(micro_batch) or micro_batch != running:
            reject(f"pp_max_micro_batch_size {_shown(micro_batch)} differs from the running cap {_shown(running)}")
        # srt/runtime_context.py ``get_parallel``. The attention-DP layout must be the one the run was set up
        # for: the number of ranks of the request (``target.layout.dp``) decides how every stage is sent, how
        # it is checked and how many rank files are written. ``attn_dp_enabled`` is derived from the size and
        # must go with it. Pipeline parallelism runs another event loop.
        planned = self._dp_size
        dp_size, pp_size = read("ranks", "attn_dp_size"), read("ranks", "pp_size")
        enabled = read("ranks", "attn_dp_enabled")
        if not (_is_int(dp_size) and dp_size == planned) or enabled is not (planned > 1):
            reject(
                f"the scheduler reports attn_dp_size={_shown(dp_size)} and attn_dp_enabled={_shown(enabled)}, "
                f"the run was set up for {planned} attention-DP rank(s)"
            )
        if not (_is_int(pp_size) and pp_size == 1):
            reject(f"pipeline parallelism is not supported (pp_size={_shown(pp_size)})")
        read("ranks", "tp_size")
        read("checks", "max_queued_requests")
        # The input blocker: off without DP attention, on with it (see the comment at ``_BLOCKER_WITH_DP``).
        # It is looked at after the layout, so that a header of another layout is refused for its layout.
        blocker = read("checks", "input_blocker")
        if blocker is not (planned > 1):
            text = _BLOCKER_WITH_DP if planned > 1 else _BLOCKER_WITHOUT_DP
            reject(text.format(name="input_blocker", v=_shown(blocker)))

    def _limits_of(self, headers: dict[str, dict]) -> grid.Limits:
        """The limits record of the run, read from the header of the first leader.

        Every scheduler process must have reported the same limits and graph sizes by now
        (``_AGREED_VALUES``), so the record holds for every attention-DP rank: each rank has its own KV pool
        and admission, and a point is sent to all of them. What a scheduler reports is already its own share:
        SGLang divides the chunk budget by the number of ranks when it resolves its arguments
        (srt/arg_groups/parallel_hook.py ``handle_data_parallelism``; 4,096 of the default 8,192 on both
        ranks in the runs of 2026-11-18). Dynamo's vLLM self-benchmark takes the smallest value of each
        limit over the ranks instead (``_BenchmarkSynchronizer.negotiate_capacity``). Here ranks that differ
        reject the run, because a point is checked on every rank against one record.
        """
        leader = self._leaders[0]
        header = headers[leader]
        record = {name: _header_value(leader, header, "limits", name) for name in _LIMIT_NAMES}
        record.update({name: _header_value(leader, header, name) for name in _GRAPH_NAMES})
        try:
            return grid.Limits.from_mapping(record)
        except (TypeError, ValueError) as error:
            raise _Failure(f"{REASON_HEADER}: {leader}: limits: {error}") from error

    def _engine_block(self, headers: dict[str, dict]) -> dict:
        """The ``engine`` block of the result as far as it stays the same for the whole run.

        It is built once the headers were accepted, from the header of the first leader, the limits record
        and the launcher's parts (``RunSettings.engine``). Which header key gives which key of the block is
        listed in sglbench_recorder.py ("What a result file takes from a log"). Left out here: ``native``,
        which holds evidence that grows with the run (``_engine_now``), and the rank of ``layout``, which
        differs between the rank files (sglbench_artifact.py ``build_rank_artifact``).

        - ``version`` is the release every scheduler process reported.
        - ``layout`` holds the six sizes of a request's layout, from the sizes SGLang resolved
          (sglbench_rules.py ``neutral_layout``), and ``dp_size``, the number of ranks, which every header
          was held to (``_check_header``).
        - ``limits`` are those of one rank. Every rank reported the same ones (``_AGREED_VALUES``), hence
          the scope ``identical``. ``max_num_batched_tokens`` is the chunk size of a rank and null when
          chunking is off; SGLang's other budget for the new tokens of a step, ``max_prefill_tokens``,
          stays under its own name in ``native.limits``.
        - ``graphs`` are the captured sizes the scheduler processes reported: resolved, not configured.
        - ``kv_cache`` holds the label of the request, the dtype every KV pool reported, the argument
          SGLang resolved (the launcher's) and whether the radix cache is on.
        - ``host`` holds the four values of the first leader's process. A value the recorder could not read
          is null in the block and has a ``diagnostics[]`` entry.
        """
        leader = self._leaders[0]
        header = headers[leader]
        limits = self._limits.as_dict()
        parts = self.settings.engine
        expert_layers = self._request["target"]["model"]["has_expert_layers"]
        try:
            layout = rules.neutral_layout(parts["native"], expert_layers)
        except ValueError as error:
            raise _Failure(
                f"{REASON_REJECTED}: the sizes SGLang resolved are not the layout of a cell: {error}"
            ) from error
        host: dict[str, object] = {}
        for key in _HOST_VALUE_NAMES:
            value = header[_HOST_NAME][key]
            if isinstance(value, dict) and "unreadable" in value:
                entry = {"kind": DIAGNOSTIC_HOST_UNREADABLE, "name": key, "error": str(value["unreadable"])}
                self.add_diagnostic(entry)
                value = None
            wanted = _is_int(value) and value >= 1 if key == "gpu_count" else type(value) is str and bool(value)
            if value is not None and not wanted:
                raise _Failure(f"{REASON_HEADER}: {leader}: {_HOST_NAME}.{key} is {value!r}")
            host[key] = value
        return {
            "name": rules.BACKEND,
            "version": _header_value(leader, header, "sglang_version"),
            "build": parts["build"],
            "argv": parts["argv"],
            "layout": {**layout, "dp_size": self._dp_size},
            "limits": {
                "max_num_batched_tokens": limits["chunked_prefill_size"],
                "max_num_seqs": limits["max_running_requests"],
                "context_length": _header_value(leader, header, _CONTEXT_LENGTH_NAME),
                "max_kv_tokens": limits["max_total_num_tokens"],
                "kv_block_tokens": limits["page_size"],
                "scope": "identical",
            },
            "graphs": {
                "decode_batch_sizes": limits["decode_graph_sizes"],
                "prefill_token_sizes": limits["prefill_graph_sizes"],
                "resolution": "resolved",
            },
            "kv_cache": {
                "dtype": self._request["engine"]["kv_cache_dtype"],
                "stored_dtype": self._kv_cache_stored_dtype,
                "argument": parts["kv_cache"]["argument"],
                "prefix_cache": not _header_value(leader, header, "checks", _RADIX_CACHE_OFF_NAME),
            },
            "model": parts["model"],
            "host": host,
        }

    def _native_facts(self) -> dict:
        """What the driver knows about the run under SGLang's own names and its own: its keys of ``engine.native``.

        ``limits`` is the limits record every rank reported, under the names of ``sglbench_grid.Limits``;
        the fact rules read SGLang's token budget of a prefill step from it (sglbench_rules.py
        ``limit_checks``). The other keys have no reader in AISim: how a stage is sent, the format of the
        recorder and the number of its headers, whether overlap scheduling is on, what the content plan
        issued and, in a text run, the pool it drew from, the points that were staged a second time, the
        checks of the self-test that passed and the first tokens the run planned to take.

        The facts are those of the run, not of a rank: every rank file carries the same block.
        ``first_token_need`` is the need of one rank, and ``content.issued`` counts the prompts of all ranks.
        ``content.pool.id_range`` is the range of ids the pool keeps, ``[low, high)`` written as two numbers
        like ``protocol.content.token_range``. It holds that range and can be wider: the ids of a text are
        not held to the range of the ids the run makes up. ``dropped_tokens`` counts the ids of the texts
        outside it.
        """
        plan, pool = self._plan, self._text_pool
        pool_facts = None
        if pool is not None:
            pool_facts = {
                "id_range": [pool.token_low, pool.token_high],
                "conversations": pool.conversations,
                "tokens": pool.tokens,
                "dropped_tokens": pool.dropped_tokens,
                "dropped_conversations": pool.dropped_conversations,
            }
        return {
            "limits": self._limits.as_dict(),
            "staging": STAGING_ONE_BATCH_CALL if self._dp_size == 1 else STAGING_BALANCED_BATCH_CALL,
            "recorder_format": RECORD_FORMAT if self._power_window is None else POWER_RECORD_FORMAT,
            "scheduler_processes": len(self.logs.headers),
            "enable_overlap": self._enable_overlap,
            "content": {"issued": None if plan is None else plan.stats(), "pool": pool_facts},
            "restaged_points": list(self._restaged),
            "self_test": list(self._self_test_passed),
            "first_token_need": None if self._first_tokens is None else dict(self._first_tokens),
        }

    def _engine_now(self) -> dict | None:
        """The ``engine`` block for the state now, or ``None`` while the headers have not been accepted.

        ``native`` is read from the launcher's parts at this moment, so a fact the launcher adds there after
        ``execute`` is written too, and the driver's keys are put beside it.
        """
        if self._engine is None:
            return None
        launcher = self.settings.engine["native"]
        clash = sorted(key for key in launcher if key in _DRIVER_NATIVE_KEYS)
        if clash:
            raise ValueError(f"settings.engine['native'] may not contain {clash}: the driver writes these keys")
        return {**self._engine, "native": {**launcher, **self._native_facts()}}

    def _check_facts(self) -> None:
        """Hold what the engine resolved against the request, once the headers say it.

        The rows are those ``sglbench_rules.fact_checks`` gives for the request and the ``engine`` block:
        the release, the layout, the expert layers, the three facts of the KV cache (the stored dtype and
        the state of the prefix cache are known from the headers only) and the limits, which are held whole
        and together with SGLang's own. They go into ``checks[]`` behind the launcher's rows. A row with the
        verdict ``fail`` ends the run with the reason ``resolved_facts_mismatch`` before any request is sent;
        the result then holds the row and the ``engine`` block. A limit SGLang lowered (the verdict
        ``adjusted`` of a limit rule: the cap of running requests, which SGLang lowers to what the KV pool
        allows) is no mismatch: the run goes on with the lower cap, and the row is repeated as a
        ``diagnostics[]`` entry.

        The six sizes of ``engine.layout`` are held to the layout of the request as well, as the contract
        validator holds them in every result that is not failed. The layout rule of the fact rows compares
        SGLang's own sizes and leaves ``moe_tp`` out.
        """
        engine = self._engine_now()
        rows = rules.fact_checks(self.settings.request, engine)
        self._fact_rows = copy.deepcopy(rows)
        failed = []
        for row in rows:
            if row["verdict"] == contract.VERDICT_FAIL:
                failed.append(f"{row['rule']}: {row.get('detail') or 'the resolved value is not the requested one'}")
            elif row["verdict"] == contract.VERDICT_ADJUSTED and row["rule"].startswith("limits."):
                self.add_diagnostic({"kind": DIAGNOSTIC_LIMIT_REDUCED, **row})
        if failed:
            raise _Failure(f"{REASON_FACTS_MISMATCH}: {'; '.join(failed)}")
        resolved = {key: value for key, value in engine["layout"].items() if key != "dp_size"}
        cell = {key: self._request["target"]["layout"][key] for key in resolved}
        differing = sorted(key for key in resolved if resolved[key] != cell[key])
        if differing:
            raise _Failure(
                f"{REASON_REJECTED}: SGLang resolved the layout {resolved} and the request names {cell}; "
                f"they differ in {', '.join(differing)}"
            )

    def _build_grid(self) -> grid.Grid:
        """Plan the points of the run through the rule function, and keep its result as the ``grid`` block.

        ``sglbench_rules.grid`` plans from the phases, the source and the six caps of the request, the
        limits every rank reported and, for a request whose points come from a file, the parsed text of
        ``workload.points.manifest``. What it refuses rejects the run: a limit or a cap the grid module does
        not take, a manifest that cannot be parsed, a manifest point that does not fit. The points come back
        as the dicts a result carries; the driver stages from the records of the grid module, so each dict
        is turned back into its record and must give the same dict again.
        """
        points = self._request["workload"]["points"]
        try:
            manifest = None if points["manifest"] is None else grid.parse_points_manifest(points["manifest"])
            planned = rules.grid(rules.grid_inputs(self.settings.request, self._limits.as_dict(), manifest))
        except ValueError as error:
            raise _Failure(f"{REASON_REJECTED}: {error}") from error
        records = []
        for record in planned["points"]:
            batch = record["batch_size"]
            point = grid.Point(
                benchmark_id=record["benchmark_id"],
                phase=record["point_type"],
                batch_size=batch,
                new_tokens=record["total_prefill_tokens"] // batch,
                cached_tokens=record["total_kv_read_tokens"] // batch,
                explicit=grid.STAMP_EXPLICIT in record["sample_reasons"],
            )
            if point.as_dict() != record:
                raise RuntimeError(f"the planned point {record!r} is not a point of the grid module")
            records.append(point)
        caps = planned["inputs"]["caps"]
        self._caps = grid.SampleCaps(**{rules.CAP_FIELDS[name]: caps[name] for name in rules.CAP_FIELDS})
        self._grid_block = {key: value for key, value in planned.items() if key != "points"}
        self._grid = grid.Grid(tuple(records), planned["digest"], tuple(planned["missing_phases"]), planned["source"])
        return self._grid

    def _check_request_caps(self, headers: dict[str, dict]) -> None:
        """Both request caps must be unset or at least the largest batch of the grid.

        SGLang puts at most ``prefill_max_requests`` requests in an extend batch
        (srt/managers/schedule_policy.py ``PrefillAdder.add_one_req``) and aborts a request that would make
        the waiting queue longer than ``max_queued_requests`` (srt/managers/scheduler.py
        ``Scheduler._abort_on_queued_limit``). Both are caps of one scheduler, and the batch of a point is the
        batch of one attention-DP rank, so the comparison is the same with any number of ranks.
        """
        # The self-test sends its calls whatever the grid holds.
        largest = max(self._self_test_requests(), *(point.batch_size for point in self._grid.points))
        caps = [
            ("prefill_max_requests", self.settings.prefill_max_requests),
            ("max_queued_requests", self.settings.max_queued_requests),
        ]
        for name, header in headers.items():
            caps.append(("max_queued_requests", _header_value(name, header, "checks", "max_queued_requests")))
        for name, value in caps:
            if value is not None and not (_is_int(value) and value >= largest):
                raise _Failure(f"{REASON_REJECTED}: {name}={_shown(value)} is below the largest batch {largest}")

    # ------------------------------------------------------------------ content

    def _first_token_need(self) -> dict[str, int]:
        """First tokens the whole run takes from the token range, by what takes them.

        The content plan gives every slot sequence and every zero-cached prompt a first token of its own and
        never gives one back (sglbench_content.py, "First-token capacity"). A slot is taken by a prefill
        point with cached tokens, by a decode point and by the two prefix checks of the self-test. A
        zero-cached prompt is taken by each request of the warm and of the measured shot of a prefill point
        without cached tokens, by the warm-up and by each free prompt of the self-test. The reserve covers the
        re-stage of the largest such prefill point: two more prompts for each of its requests.

        In a text run the count is an upper bound. A prefill request of one new token and no cached tokens
        takes no first token there: its one token is text. A later zero-cached prompt passes over a first
        token that such a request was, at most one for each of them, so the two cancel at worst
        (sglbench_content.py, I3).

        Every number is the need of ONE attention-DP rank. The plan allocates the first tokens of each rank on
        their own from the whole token range, and every rank is sent the same stages, so the need of a rank
        is the need of the run whatever the number of ranks.
        """
        points = self._grid.points
        slot_batches = [point.batch_size for point in points if point.phase == grid.DECODE or point.cached_tokens]
        zero_cached = [point.batch_size for point in points if point.phase == grid.PREFILL and not point.cached_tokens]
        need = {
            "slots": max([self._self_test_requests(), *slot_batches]),
            "zero_cached_prefill_prompts": 2 * sum(zero_cached),
            "warmup_prompts": 1 if self._warmup_iterations else 0,
            "self_test_free_prompts": _SELF_TEST_FREE_CALLS * self._self_test_requests(),
            "restage_reserve": 2 * max(zero_cached, default=0),
        }
        need["total"] = sum(need.values())
        return need

    def _longest_prompt(self) -> int:
        """The length of the longest prompt the run sends: over the points, the self-test and the warm-up.

        A prefill shot has its cached and its new tokens, a decode prompt its context less the three tokens
        the run generates before the kept step, and the longest prompt of the self-test is the unaligned one.
        """
        lengths = [2 * grid.cached_unit(self._limits.page_size) + _UNALIGNED_EXTRA_TOKENS]
        if self._warmup_iterations:
            lengths.append(WARMUP_PROMPT_TOKENS)
        for point in self._grid.points:
            if point.phase == grid.PREFILL:
                lengths.append(point.cached_tokens + point.new_tokens)
            else:
                lengths.append(point.cached_tokens - grid.DECODE_PROMPT_LEAD)
        return max(lengths)

    def _require_deep_pool(self) -> None:
        """Fail a text run whose pool does not hold more tokens than the longest prompt needs.

        A prompt part is a chain of whole conversations, each used at most once, so one chain gives at most
        the tokens of the whole pool and never wraps (sglbench_content.py). The need is the longest prompt and
        one token more: a prefill shot makes the plan look at the slot's token after the cached prefix.
        Dynamo's vLLM self-benchmark proves the same before its sweep, one chain at its depth cap
        (``_kvwarm_probe_content``). There a shallow dataset switches the real text off; here it fails the
        run before any request.
        """
        need = self._longest_prompt() + 1
        tokens = self._text_pool.tokens
        if tokens <= need:
            raise _Failure(
                f"{REASON_CONTENT_TOO_SHALLOW}: the text pool holds {tokens} tokens and the longest prompt needs {need}"
            )

    def _content_plan(self, token_low: int, token_high: int) -> content.ContentPlan:
        """Build the one content plan of the run, after the token range was compared with the planned need.

        In a text run the pool is compared with the longest prompt as well, and the plan draws every prompt
        part from it. A run with seeded token ids builds its plan without a pool.
        """
        if not _is_int(token_low) or not _is_int(token_high):
            raise TypeError(f"token_low and token_high must be ints, got {token_low!r} and {token_high!r}")
        need = self._first_token_need()
        size = token_high - token_low
        if size < content.MIN_VOCAB_SIZE:
            raise _Failure(
                f"{REASON_TOKEN_RANGE}: the token range [{token_low}, {token_high}) holds {size} ids, "
                f"the content plan needs at least {content.MIN_VOCAB_SIZE}"
            )
        if need["total"] > size:
            raise _Failure(
                f"{REASON_TOKEN_RANGE}: the run needs {need['total']} first tokens ({need}) and the token range "
                f"[{token_low}, {token_high}) holds {size} ids"
            )
        self._first_tokens = need
        # What is left for re-stages of zero-cached points beyond the one the reserve covers.
        self._spare_first_tokens = size - need["total"] + need["restage_reserve"]
        if self._text_pool is None:
            return content.ContentPlan(self._content_seed, token_low, token_high)
        self._require_deep_pool()
        return content.ContentPlan(self._content_seed, token_low, token_high, pool=self._text_pool)

    def _take_spare_first_tokens(self, point: grid.Point) -> None:
        """Account for the zero-cached prompts a re-staged prefill point without cached tokens issues again."""
        if point.phase != grid.PREFILL or point.cached_tokens:
            return
        needed = 2 * point.batch_size
        if needed > self._spare_first_tokens:
            raise _Failure(
                f"{REASON_TOKEN_RANGE}: the re-stage needs {needed} more first tokens and "
                f"{self._spare_first_tokens} are left in [{self._plan.token_low}, {self._plan.token_high})"
            )
        self._spare_first_tokens -= needed

    def _check_protocol(self) -> None:
        """Refuse a run whose ``protocol`` block no measured result could carry, before any request is sent.

        The contract validator asks SGLang's rule about the block of every result that is not failed
        (sglbench_rules.py ``protocol_refusal``: a model with expert layers, named by the request or found by
        the pod, is measured with dataset text). The launcher decides the content before it builds the
        engine; asked here as well, a run that reaches this point against the rule ends before its first
        point and not when its rows are written.
        """
        refusal = rules.protocol_refusal(self.settings.request, self._engine_now(), self._protocol_block())
        if refusal is not None:
            raise _Failure(f"{REASON_REJECTED}: {refusal}")

    def _dry_build(self) -> None:
        """Build one result without points from the blocks of the run, for every rank.

        A value that cannot be written (a part of the launcher's that is not JSON data, a block the contract
        validator refuses) fails here, before any request, and not after the sweep. The result is built as a
        failed one, the only status a result without points can have. The run then fails with the reason
        ``internal_error``, and its result is written without the ``engine``, ``protocol`` and ``grid``
        blocks, which are what could not be written.
        """
        trial = {"point": None, "reason": REASON_INTERNAL, "detail": "dry build", "engine_message": None}
        try:
            for rank in range(self._dp_size):
                self._payload(rank, failure=trial, completed_at=self.settings.started_at_utc)
        except (TypeError, ValueError) as error:
            text = f"{type(error).__name__}: {error}"
            self._leave_out(_WITHOUT_BLOCKS, text)
            raise _Failure(f"{REASON_INTERNAL}: {text}") from error

    # ------------------------------------------------------------------ stages

    def _require_no_fault(self) -> None:
        """Read the logs and fail the run on any fault line: the recorder then missed or mangled a batch."""
        self.logs.poll()
        self._raise_on_fault()

    def _refuse_late_batches(self) -> None:
        """Fail when a leader wrote a batch for a call after that call had been checked.

        With overlap scheduling SGLang launches the next batch before it processes the result of the batch
        before it (srt/managers/scheduler.py ``Scheduler.event_loop_overlap``). A batch beyond the ones a call
        must have is therefore written after the response of the call, when the call has been checked. It is
        looked for here, among the lines read since the last call, before they are dropped: a line that holds
        requests of the last call beyond the lines that call was checked on, or requests of an earlier call.
        Every rank's leader log is looked at with the requests of that rank; a request of the run in the log
        of another rank than its own is found the same way.

        It runs before every call, and once after the last call of a run: at the end of the sweep, and at the
        soft deadline when that ends the run.
        """
        if self._checked is None:
            return
        benchmark_id, output_tokens, held = self._checked
        late = []
        for rank, (wanted, count) in enumerate(held):
            lines = self.logs.batches(self._leaders[rank])
            late.extend(
                (rank, line, benchmark_id, output_tokens > 1) for _position, line in _holding(lines, wanted)[count:]
            )
            for line in lines:
                for rid in line["rids"]:
                    parts = None if rid in wanted else content.parse_request_id(rid)
                    if parts is not None and parts["run_id"] == self._run_tag:
                        late.append((rank, line, parts["benchmark_id"], parts["stage"] == "run"))
                        break
        if not late:
            return
        rank, line, owner, decode_run = late[0]
        if self._current_point is not None and self._current_point["benchmark_id"] != owner:
            self._current_point = None  # the batch belongs to a call outside the point that is being staged
        raise _Failure(
            f"{REASON_DECODE_CONTEXT if decode_run else REASON_PREFILL_TOKENS}: {self._where(rank)}a "
            f"{line['mode']} batch (seq {line['seq']}) holds requests of a call that had already been checked"
        )

    def _where(self, rank: int) -> str:
        """The start of a detail that is about one attention-DP rank: empty in a run with one rank."""
        return "" if self._dp_size == 1 else f"rank {rank}: "

    def _raise_on_fault(self) -> None:
        faults = self.logs.faults
        if faults:
            first = faults[0]
            more = f" (and {len(faults) - 1} more)" if len(faults) > 1 else ""
            raise _Failure(f"{REASON_RECORDER_FAULT}: {first['file']}: {first['where']}: {first['error']}{more}")
        # A log file that appears after the headers were checked is a scheduler process nothing was checked for.
        expected = self.settings.expected_scheduler_processes
        if self._leaders and len(self.logs.headers) != expected:
            raise _Failure(
                f"{REASON_HEADER}: {len(self.logs.headers)} recorder headers after the run started, expected "
                f"{expected}: {sorted(self.logs.headers)}"
            )

    def _stage(
        self,
        engine: object,
        benchmark_id: int,
        stage: str,
        attempt: int,
        prompts: list[list[list[int]]],
        output_tokens: int,
        *,
        followers: bool,
        expected_cached: int | None = None,
    ) -> _Stage:
        """Send one engine call, check every response and collect the batches of the call from the logs.

        ``prompts`` holds one list of prompts for every attention-DP rank, in rank order, all of one length.

        ``expected_cached`` is given for the run of a decode point: the cached count every request of it must
        report. With one rank it changes nothing. With several ranks the responses are held against it before
        the logs are waited for. A response with another count means that a rank missed its cache and extends
        for longer than the others, so the ranks do not run the planned steps together: SGLang can run decode
        steps of the other ranks as extend batches meanwhile (``_decode_steps_as_extend``), and the log of a
        rank need not hold six lines of mode DECODE for the call. Nothing of such a call is kept, so only its
        extend batches are waited for. The caller's ``_require_cached`` finds the wrong count next, and the
        point is staged again on all ranks. A miss on one rank only was not run on an engine.

        Deviation note (one batch call per stage).
        What differs: serving receives requests one at a time and the scheduler batches what happens to
        wait. Here the ``b`` requests of a stage go out in one call, as one list of prompts. SGLang sends a
        pre-tokenized batch as one message (srt/managers/tokenizer_manager.py
        ``TokenizerManager._send_batch_request``) and queues every request of it in one receive step
        (srt/managers/scheduler.py ``Scheduler.handle_batch_generate_request``), so the next step forms one
        extend batch from them when they fit. The batch itself is formed and run by the stock scheduler.
        Direction of the error: none known for the timed batch. The batch sizes of a table are the planned
        ones and not a serving mix.
        Sources: read at both tags; seen on running engines:
        benchmarks/evidence/collector/sglbench-engine-probe-20261113 (check_2, check_9).
        How to retire it: nothing to retire; it is how a batch of a chosen size is staged.

        Deviation note (balanced batch call under DP attention).
        What differs: with ``D`` attention-DP ranks a stage is ``b`` requests on every rank, and they go out
        as one call of ``D * b`` prompts, ordered slot by slot and rank inside. Under DP attention SGLang does
        not send a list call as one message: it sends the items one by one (srt/managers/tokenizer_manager.py
        ``TokenizerManager._handle_batch_request``; ``TokenizerManager._should_use_batch_tokenization`` is
        false there unless the server field ``enable_tokenizer_batch_encode`` is on, which the launcher
        refuses for such a run). The DP controller deals requests that name no rank to the ranks in turn
        (srt/managers/data_parallel_controller.py ``DataParallelController.round_robin_scheduler``), so item
        ``i`` runs on rank ``i mod D`` as long as every call that reaches the engine holds a multiple of ``D``
        requests. That is why every call of the run is balanced, the warm-up and the self-test too. With
        SGLANG_ENABLE_COLOCATED_BATCH_GEN set, which the launcher does for such a run, SGLang puts a block
        and an unblock message of its own around those sends (srt/managers/scheduler_input_blocker.py
        ``input_blocker_guard_region``); the controller passes both to every rank
        (``DataParallelController.init_dispatcher``). Each rank's leader holds the requests back until the
        unblock has arrived on all ranks (``SchedulerInputBlocker``, srt/utils/poll_based_barrier.py
        ``PollBasedBarrier``), so every rank forms its batch from all its ``b`` requests in the same scheduler
        step. The driver sends no block message, names no rank in a request and uses no SGLang name beyond
        the batch call. Serving has no such blocker: requests arrive one at a time and every rank batches
        what happens to wait.
        Dynamo's vLLM self-benchmark has one driver inside each rank's scheduler and aligns the ranks with a
        barrier of its own (``_BenchmarkSynchronizer``), whose wait ends before the timed step starts. Here
        one driver stages all ranks and SGLang's blocker is the barrier.
        Direction of the error: for a prefill batch none known. For decode, the blocker asks all ranks
        whether a release is due in every scheduler step, for the whole life of the engine
        (``SchedulerInputBlocker.handle``), and serving does not. That lies inside every timed decode step
        and can only make it longer. Measured in the spike of 2026-11-18 on the model named in the module
        docstring, with free-running requests of 48 output tokens at context 1,024, the variable on and off:
        a steady decode step of 32 requests per rank took 6.45 to 6.60 ms in all eight launches, with no
        difference; one of 4 requests per rank took 3.32 to 3.50 ms, and 3.72 ms in one launch with the
        variable on.
        Sources: read at both tags. In the runs of 2026-11-18 (module docstring) every balanced call of this
        module placed item ``i`` on rank ``i mod 2``, up to 8,192 requests in one call, and both shots of
        every prefill point ran as one extend batch with exactly its ``b`` requests on each rank; either
        check would have failed the run otherwise. Seen in the spike only, without this module: calls of one
        prompt ran on the ranks in turn, and the cost above.
        How to retire it: the staging has nothing to retire. The cost in a decode step goes when SGLang
        releases a batch on all ranks without a question in every step.

        The engine object adds the request fields that are the same for every request (temperature 0,
        ``ignore_eos``, streaming). The driver chooses the three that differ: the prompts and the request
        ids, which become ``input_ids`` and ``rid`` of srt/managers/io_struct.py ``GenerateReqInput``, and
        the output-token count, ``max_new_tokens`` of srt/sampling/sampling_params.py ``SamplingParams``.

        After the call, whether it returned or raised, the engine object is asked whether the run was told
        to stop (``_require_no_stop``). A stop ends the run before the responses and the logs of the call are
        looked at: a call that a stop cut short says nothing about the engine.
        """
        size = self._dp_size
        batch = len(prompts[0]) if prompts else 0
        if len(prompts) != size or any(len(of_rank) != batch for of_rank in prompts):
            raise ValueError(
                f"a stage needs the same number of prompts for each of the {size} attention-DP rank(s), "
                f"got {[len(of_rank) for of_rank in prompts]}"
            )
        parts = [
            _RankCall(
                rank,
                self._leaders[rank],
                [content.request_id(self._run_tag, benchmark_id, stage, attempt, rank, slot) for slot in range(batch)],
                prompts[rank],
                [],
                [],
            )
            for rank in range(size)
        ]
        # The call: slot by slot and rank inside, so that item i is a request of rank i % size. With one rank
        # these are the prompts and the request ids of that rank, in slot order.
        call_rids = [parts[rank].rids[slot] for slot in range(batch) for rank in range(size)]
        call_prompts = [parts[rank].prompts[slot] for slot in range(batch) for rank in range(size)]
        # The lines of earlier calls are read and dropped: the request ids of this call are new, so its
        # batches can only be among the lines that follow. A fault line among them fails the run here,
        # before the call is sent: after it, the call's own failure would be reported in its place.
        self._require_no_fault()
        self._refuse_late_batches()
        self.logs.forget()
        what = f"the {stage} call" if benchmark_id == 0 else f"the {stage} call of benchmark_id={benchmark_id}"
        try:
            responses = engine.generate(call_prompts, call_rids, output_tokens)
        except Exception as error:
            raised = f"{type(error).__name__}: {error}"
            self._require_no_stop(engine, f"{what}, which raised {raised}")
            raise _Failure(f"{REASON_ENGINE_CALL}: {raised}") from error
        self._require_no_stop(engine, what)
        self._check_responses(call_rids, call_prompts, output_tokens, responses)
        for part in parts:
            part.responses = responses[part.rank :: size]
        # With several ranks, and only for a call that was given its planned cached count: a rank missed its
        # cache. The extend batches of the call are then waited for and no decode batch.
        missed = (
            size > 1
            and expected_cached is not None
            and any(response["cached_tokens"] != expected_cached for response in responses)
        )
        self._wait_for_batches(parts, _ONE_OUTPUT_TOKEN if missed else output_tokens, followers)
        self._checked = (benchmark_id, output_tokens, [(frozenset(part.rids), len(part.batches)) for part in parts])
        return _Stage(output_tokens, parts)

    def _require_no_stop(self, engine: object, what: str) -> None:
        """Ask the engine object whether the run was told to stop, and end the run when it was.

        ``what`` names the engine call that has just ended. The answer must be a bool. The launcher says
        true when SGLang took a stop signal for itself, after which SGLang ends its scheduler processes
        within seconds (sglbench_compat.py ``stop_requested``), and when its own handler noted a stop
        that the engine call kept from reaching it (sglbench_launcher.py ``_EngineAdapter``). Requests
        sent after either would fail one by one for a reason that is not theirs.
        """
        stopped = engine.stop_requested()
        if type(stopped) is not bool:
            raise TypeError(f"engine.stop_requested() must return a bool, got {stopped!r}")
        if stopped:
            raise _Stopped(f"the run was told to stop; the engine said so after {what}")

    def _check_responses(
        self, rids: list[str], prompts: list[list[int]], output_tokens: int, responses: object
    ) -> None:
        """Every request of every stage must have been taken whole and must have run to its last token.

        The keys are those of an output's ``meta_info`` (srt/managers/tokenizer_manager.py
        ``TokenizerManager._handle_batch_output``): ``prompt_tokens`` is the length of the prompt as the
        scheduler holds it, ``completion_tokens`` the output length, ``finish_type`` the type of the finish
        reason, which is ``"length"`` when the request stopped at its ``max_new_tokens``
        (srt/managers/schedule_batch.py ``FINISH_LENGTH``), and ``num_retractions`` counts how often the
        request was pushed out of a batch and run again (``Req.retraction_count``).

        In a run with several attention-DP ranks every request must also have run on its planned rank
        (``_check_placement``). That is looked at before the counts, which mean nothing on another rank.
        """
        if not isinstance(responses, list) or len(responses) != len(rids):
            raise _Failure(f"{REASON_ENGINE_CALL}: the call returned {responses!r:.200} for {len(rids)} request(s)")
        for rid, response in zip(rids, responses, strict=True):
            if not isinstance(response, dict) or response.get("rid") != rid or "finish_type" not in response:
                raise _Failure(f"{REASON_ENGINE_CALL}: {rid}: the response is {response!r:.200}")
            for key in _RESPONSE_INT_KEYS:
                if not _is_int(response.get(key)):
                    raise _Failure(f"{REASON_ENGINE_CALL}: {rid}: {key} is {response.get(key)!r}")
        if self._dp_size > 1:
            self._check_placement(rids, responses)
        for rid, prompt, response in zip(rids, prompts, responses, strict=True):
            if response["prompt_tokens"] != len(prompt):
                raise _Failure(
                    f"{REASON_PREFILL_TOKENS}: {rid}: the engine reports {response['prompt_tokens']} prompt "
                    f"tokens, the prompt has {len(prompt)}"
                )
            done = response["finish_type"] == "length" and response["completion_tokens"] == output_tokens
            if not done or response["num_retractions"] != 0:
                raise _Failure(
                    f"{REASON_NOT_COMPLETED}: {rid}: finish_type={response['finish_type']!r}, "
                    f"completion_tokens={response['completion_tokens']} of {output_tokens}, "
                    f"num_retractions={response['num_retractions']}"
                )

    def _check_placement(self, rids: list[str], responses: list[dict]) -> None:
        """In a run with several attention-DP ranks: item ``i`` of a call must have run on rank ``i mod D``.

        The call names no rank, so where a request runs rests on the order in which SGLang's DP controller
        deals requests out (see the deviation note at ``_stage``). The response says where it did run:
        ``dp_rank`` of the ``meta_info`` is the rank of the scheduler that sent the output. A request on
        another rank than its seed finds nothing cached there, and a point with another number of requests on
        a rank than planned is not the planned point, so a response that names another rank, or none, fails
        the run. The point is not staged again: the order of the controller does not come back by itself.
        In the runs of 2026-11-18 (module docstring) every response named its planned rank, so this module
        never saw a request on another rank. That a prompt finds nothing cached on the other rank was seen
        in the spike of 2026-11-18, which sent prompts to the rank that had not stored their prefix and got
        0 cached tokens.
        """
        size = self._dp_size
        for position, (rid, response) in enumerate(zip(rids, responses, strict=True)):
            planned = position % size
            ran_on = response.get(_RESPONSE_RANK_KEY)
            if not _is_int(ran_on) or ran_on != planned:
                found = "no dp_rank" if ran_on is None else f"dp_rank {ran_on!r}"
                raise _Failure(
                    f"{REASON_DP_PLACEMENT}: {rid}: the engine reports {found}, the request was planned for "
                    f"rank {planned}"
                )

    def _wait_for_batches(self, parts: list[_RankCall], output_tokens: int, followers: bool) -> None:
        """Read the logs until they hold the batches of a call on every rank; give up after ``log_wait_seconds``.

        The recorder writes a batch line before it lets the stock scheduler process the result
        (sglbench_recorder.py), and a leader sends the output of a batch from there. So the lines a leader
        wrote for a call are in its file when the engine call returns, on every rank. The other scheduler
        processes run the same batches and write from their own processes in no order with the call, so their
        files are waited for. A fault line that turns up meanwhile fails the run at once.

        The lines of each rank are left in ``batches`` of its part.
        """
        deadline = self._clock() + self.settings.log_wait_seconds
        while True:
            self.logs.poll()
            self._raise_on_fault()
            missing = None
            for part in parts:
                part.batches = _holding(self.logs.batches(part.log), frozenset(part.rids))
                missing = self._missing_batches(part, output_tokens, followers)
                if missing is not None:
                    break
            if missing is None:
                return
            if self._clock() >= deadline:
                raise _Failure(f"{REASON_NO_BATCHES}: {missing} after {self.settings.log_wait_seconds} s")
            self._sleep(POLL_SECONDS)

    def _missing_batches(self, part: _RankCall, output_tokens: int, followers: bool) -> str | None:
        """What the logs still lack for one rank of a call, or ``None`` when they hold every batch it must have.

        A follower log that holds a batch of the call which the leader's log does not is no lack: it fails the
        point (``_Failure``).

        A call of ``m`` output tokens must have an extend batch for every request, which yields the first
        token, and ``m - 1`` decode batches. With overlap scheduling on there is no decode batch beyond
        them: SGLang drops a request from the next decode batch when the result still in the queue will
        finish it (srt/managers/scheduler.py ``Scheduler._reqs_finishing_inflight``, switched on by
        ``Scheduler.event_loop_overlap``).

        With several attention-DP ranks a decode step that SGLang ran as an extend batch counts among the
        decode batches here (``_decode_steps_as_extend``). It is still a step of the call, so the logs lack
        nothing and the wait ends; what the ranks ran is then judged by the checks of the stage, which keep
        no such line: ``_one_extend_batch`` and ``_run_sequence`` take a request in two extend batches for a
        failure, and ``_run_sequence`` wants six lines of mode DECODE. A wait that went on to its deadline
        would report a run whose ranks were out of step as a log without its batches. With one rank the
        count is that of the DECODE lines alone, as it always was.
        """
        batches, wanted = part.batches, frozenset(part.rids)
        extended: set[str] = set()
        decodes = 0
        for _position, line in batches:
            if line["mode"] == MODE_EXTEND:
                extended.update(line["rids"])
            elif line["mode"] == MODE_DECODE:
                decodes += 1
        if self._dp_size > 1:
            decodes += len(_decode_steps_as_extend([line for _position, line in batches]))
        lacking = len(wanted - extended)
        if lacking:
            return f"{part.log} holds no extend batch for {lacking} of {len(wanted)} request(s)"
        if decodes < output_tokens - 1:
            return f"{part.log} holds {decodes} of the {output_tokens - 1} decode batch(es)"
        if followers:
            # With a TP size above 1 every TP rank runs every batch: rank 0 reads the tokenizer socket and
            # broadcasts each request to the other ranks, which schedule it the same way
            # (srt/managers/scheduler_components/request_receiver.py ``SchedulerRequestReceiver.recv_requests``,
            # read in the source at both tags). Seen on running engines on 2026-11-16, in two launches at
            # TP 2, one with SGLang 0.5.22 and one with 0.5.23: both ranks wrote the same batches and every
            # call passed this check. The files of those launches are not kept in this repository; the probe
            # driver kept in benchmarks/evidence/collector/sglbench-engine-probe-20261113 read the leader's
            # log only. Each of the leader's batches must be in every other log with the same mode and the
            # same requests, and a follower must hold no other batch of these requests: one that is still
            # missing is waited for, and one too many fails the point at once, since the TP ranks then did
            # not run the same steps. A batch that a follower writes after this look is not seen. A run with
            # several attention-DP ranks has no such log: ``_check_headers`` refuses one.
            needed = collections.Counter(_batch_key(line) for _position, line in batches)
            for name in self._followers:
                found = collections.Counter(
                    _batch_key(line) for _position, line in _holding(self.logs.batches(name), wanted)
                )
                short = needed - found
                if short:
                    return f"{name} lacks {sum(short.values())} of the {len(batches)} batch(es) of the call"
                extra = found - needed
                if extra:
                    reason = REASON_DECODE_CONTEXT if output_tokens > 1 else REASON_PREFILL_TOKENS
                    raise _Failure(
                        f"{reason}: {name} holds {sum(extra.values())} batch(es) of the call that {part.log} "
                        "does not hold"
                    )
        return None

    def _require_cached(self, call: _Stage, expected: int) -> None:
        """Every request must report the planned number of cached tokens (``cached_tokens`` of ``meta_info``).

        The requests of every attention-DP rank are looked at here, before any batch of the call is checked,
        so that a wrong count on any rank is found as such and the point is staged again on all ranks. A rank
        that missed its cache computes more than planned, and what the other ranks then log for the shared
        steps would otherwise be read as their own fault.

        The caller comes here from ``_stage``, which has by then waited for the batch lines of the call. For
        a one-token call those are its extend batches, which every request has whatever it found cached. For
        the run of a decode point with several ranks ``_stage`` is given the planned count and holds the
        responses against it before it waits: after a miss it waits for the extend batches only, so that
        the miss reaches this method and not the deadline of the log wait.
        """
        responses = [response for part in call.ranks for response in part.responses]
        wrong = [response for response in responses if response["cached_tokens"] != expected]
        if wrong:
            raise _CacheMiss(
                f"{len(wrong)} of {len(responses)} request(s) report another cached count than the planned "
                f"{expected}: {wrong[0]['rid']} reports {wrong[0]['cached_tokens']}"
            )

    def _one_extend_batch(self, part: _RankCall) -> dict:
        """The one extend batch of one rank of a one-token call, which must hold exactly the rank's requests."""
        where = self._where(part.rank)
        lines = [line for _position, line in part.batches]
        others = [line for line in lines if line["mode"] != MODE_EXTEND]
        if others:
            raise _Failure(
                f"{REASON_PREFILL_TOKENS}: {where}a {others[0]['mode']} batch (seq {others[0]['seq']}) holds "
                "requests of a one-token call"
            )
        counts = collections.Counter(rid for line in lines for rid in line["rids"])
        chunked = [rid for rid in part.rids if counts[rid] > 1]
        if chunked:
            raise _Failure(
                f"{REASON_PREFILL_TOKENS}: {where}{chunked[0]} is in {counts[chunked[0]]} extend batches: "
                "the request was chunked"
            )
        if len(lines) != 1:
            raise _Failure(
                f"{REASON_BATCH_SIZE}: {where}the call ran as {len(lines)} extend batches of "
                f"{[len(line['rids']) for line in lines]} requests, expected one of {len(part.rids)}"
            )
        if sorted(lines[0]["rids"]) != sorted(part.rids):
            foreign = sorted(set(lines[0]["rids"]) - set(part.rids))
            raise _Failure(
                f"{REASON_BATCH_SIZE}: {where}the extend batch (seq {lines[0]['seq']}) holds "
                f"{len(lines[0]['rids'])} request(s), {len(foreign)} of them foreign, expected exactly the "
                f"{len(part.rids)} of the call"
            )
        return lines[0]

    def _extend_counts(self, log: str, line: dict) -> tuple[list[int], list[int], int]:
        """``prefix_lens``, ``extend_lens`` and ``extend_num_tokens`` of an extend batch line.

        SGLang sets all three when it forms an extend batch (srt/managers/schedule_batch.py
        ``ScheduleBatch.prepare_for_extend``): per request the cached tokens and the tokens this batch
        computes, in the order of the requests, and the sum of the computed tokens.
        """
        size = len(line["rids"])
        prefix_lens, extend_lens, extend_tokens = (
            line.get(key) for key in ("prefix_lens", "extend_lens", "extend_num_tokens")
        )
        if not _is_int_list(prefix_lens, size) or not _is_int_list(extend_lens, size) or not _is_int(extend_tokens):
            raise _Failure(
                f"{REASON_RECORDER_FAULT}: {log}: extend batch seq {line['seq']} has no usable "
                "prefix_lens, extend_lens and extend_num_tokens"
            )
        return prefix_lens, extend_lens, extend_tokens

    def _output_time(self, log: str, line: dict) -> float:
        """``out_ts`` of a batch line of the leader log ``log``: the time its result was on the host.

        The recorder takes it after the copy event of the result (srt/managers/utils.py
        ``GenerationBatchResult.copy_done``) and before the stock ``Scheduler.process_batch_result`` runs. A
        line that says the result had no such event is not a time after the GPU work and is refused.

        All times are a leader's, on that process's monotonic clock. Without DP attention and with a TP size
        above 1 the other TP ranks run the same batches on clocks of their own; the leader is the process
        whose loop forms the batches and sends their output. With several attention-DP ranks each rank's
        times come from its own leader, and a time of one rank is never set against a time of another.
        """
        if line.get("copy_done") is not True:
            raise _Failure(
                f"{REASON_RECORDER_FAULT}: {log}: batch seq {line['seq']} was stamped without a copy "
                f"event (copy_done={line.get('copy_done')!r})"
            )
        return self._time(log, line, "out_ts")

    def _time(self, log: str, line: dict, key: str) -> float:
        value = line.get(key)
        if type(value) is not float or not math.isfinite(value):
            raise _Failure(f"{REASON_RECORDER_FAULT}: {log}: batch seq {line['seq']} has {key}={value!r}")
        return value

    def _seconds(self, log: str, value: float, what: str) -> float:
        if not value > 0:
            raise _Failure(f"{REASON_RECORDER_FAULT}: {log}: {what} took {value!r} s on the scheduler's clock")
        return value

    def _require_same_step(self, kept: list[list[dict]]) -> None:
        """In a run with several attention-DP ranks: the kept batches of a stage ran in the same steps on all.

        ``kept`` holds, for every rank in rank order, the batch lines of that rank that the stage is judged
        by: the one extend batch of a prefill shot, or every extend batch and the six decode batches of a
        decode run. Each of them has passed the checks of its own rank. They are compared line by line:

        - the ranks must hold the same number of them;
        - ``forward_iter`` must be equal on all ranks. It counts the batches a scheduler process ran, idle
          ones included, and under DP attention every rank runs one batch in every step in which any rank
          has tokens (srt/managers/scheduler_components/dp_attn.py ``prepare_mlp_sync_batch_raw``), so one
          step has one number on all ranks;
        - ``global_num_tokens`` must be the same list of plain integers on all ranks, with one entry per
          rank matching that rank's validated batch. SGLang writes into it what each rank runs in the step
          (``_update_gather_batch``): the computed tokens of an extend batch, the requests of a decode batch,
          0 for a rank that idles. Every rank is sent the same shapes, so the entries are equal when every
          rank runs the same part of the point in the step. Unequal entries mean that a rank ran something
          else in it, or nothing.

        Without this a rank that was released one step late would still show one batch with exactly its
        requests in its own log, and the timed step of the other ranks would have held only their own tokens
        in the layers that all ranks share. The same holds for a rank that still extends while the others
        decode: its batches of the run are then one step behind theirs.

        Deviation note (alignment is checked after the fact).
        What differs: Dynamo's vLLM self-benchmark lets a rank start its timed step only when all ranks have
        reported the same point (``_BenchmarkSynchronizer.synchronize``). Here SGLang's input blocker
        releases the ranks, and the driver reads from the logs afterwards whether they ran together.
        Direction of the error: none; a stage that was not aligned is not kept. A difference fails the point
        and it is not staged again. Times of different scheduler processes are not compared.
        Sources: read at both tags. In the runs of 2026-11-18 (module docstring) every stage passed this
        check: the kept batches of the two ranks carried the same ``forward_iter`` and the same
        ``global_num_tokens``, whose two entries were equal. A stage that fails it was not run on an engine.
        How to retire it: nothing to retire.
        """
        size = self._dp_size
        if size == 1:
            return
        counts = [len(lines) for lines in kept]
        if any(count != counts[0] for count in counts):
            raise _Failure(f"{REASON_DP_STEP}: the ranks ran the call as {counts} batches, one number per rank")
        for number in range(counts[0]):
            lines = [kept[rank][number] for rank in range(size)]
            steps = [line.get("forward_iter") for line in lines]
            for rank, step in enumerate(steps):
                if not _is_int(step):
                    raise _Failure(
                        f"{REASON_RECORDER_FAULT}: {self._leaders[rank]}: batch seq {lines[rank]['seq']} has "
                        f"forward_iter={step!r}"
                    )
            what = f"batch {number + 1} of {counts[0]} ({lines[0]['mode']})"
            if any(step != steps[0] for step in steps):
                raise _Failure(f"{REASON_DP_STEP}: {what} ran in the steps {steps}, one forward_iter per rank")
            tokens = [line.get("global_num_tokens") for line in lines]
            expected = [
                line.get("extend_num_tokens") if line["mode"] == MODE_EXTEND else len(line["rids"]) for line in lines
            ]
            if (
                not _is_int_list(expected, size)
                or len(set(expected)) != 1
                or any(not _is_int_list(vector, size) or vector != expected for vector in tokens)
            ):
                raise _Failure(
                    f"{REASON_DP_STEP}: {what} in step {steps[0]} has the global_num_tokens "
                    f"{json.dumps(tokens, default=repr)}, one list per rank; expected {expected}, the "
                    "validated batch counts, as plain integers on every rank"
                )

    # ------------------------------------------------------------------ self-test and warm-up

    def _for_every_rank(self, count: int, make: Callable[[int, int], list[int]]) -> list[list[list[int]]]:
        """``count`` prompts for every attention-DP rank: ``make(rank, slot)`` for each slot, rank by rank.

        The content plan keeps its counters per rank, so the order of the ranks here changes no prompt.
        """
        return [[make(rank, slot) for slot in range(count)] for rank in range(self._dp_size)]

    def _free_stage(
        self, engine: object, prompts: list[list[list[int]]], output_tokens: int, *, followers: bool
    ) -> _Stage:
        """A stage outside any point: benchmark id 0, stage ``free``, and a call number in place of the attempt."""
        call = self._free_calls
        self._free_calls += 1
        return self._stage(engine, 0, "free", call, prompts, output_tokens, followers=followers)

    def _run_self_test(self, engine: object) -> None:
        """Check, on this engine, the four behaviours the point procedures rely on.

        The checks use the content plan of the run: a second plan would issue the same zero-cached prompts
        again. The batch-shape check and the seven-token run use free prompts. The two prefix checks use
        slots 0 and 1 with one-token requests only, so no generated token follows a slot sequence in the
        cache before the prefill points run.

        Every check sends a pair of requests. An engine whose ``max_running_requests`` is 1 (a cell planned
        with ``--fpm-max-num-seqs 1``) puts no two requests into one batch, and its grid holds points of one
        request only. On such an engine every check sends one request (``_self_test_requests``): that is the
        only batch shape the sweep relies on there. Any other limit that does not admit a call of the
        self-test still fails it (``_require_shape``).

        With several attention-DP ranks every check sends its pair to every rank in one balanced call and
        holds on every rank: each rank has a prefix cache of its own, and a rank the self-test never reached
        would be measured without any of this known about it. The three checks that look at batches also
        hold the ranks against each other (``_require_same_step``), so an engine that does not release a
        balanced call on all ranks in one step fails here, before the sweep.

        Deviation note (requests before the first timed batch).
        What differs: the self-test and the warm-up leave their prompts in the prefix cache, and nothing is
        flushed before or between points. Serving also runs on a cache that earlier requests filled.
        Direction of the error: none known. For a prefill sample SGLang allocates and evicts while it forms
        the batch (srt/managers/scheduler.py ``Scheduler.get_next_batch_to_run``), before ``run_batch``
        starts the timed interval. A decode step is timed from output to output, so an eviction between two
        steps would lie inside it. On running engines the decode sample taken after more tokens of other
        prompts than the pool holds had been sent was within 0.05 percent of the sample after a flush:
        benchmarks/evidence/collector/sglbench-engine-probe-20261113 (check_8; Qwen3-8B, TP 1, both tags).
        How to retire it: nothing to retire.
        """
        unit = grid.cached_unit(self._limits.page_size)
        checks = (
            self._self_test_batch_shape,
            self._self_test_aligned_prefix,
            self._self_test_unaligned_prompt,
            self._self_test_seven_token_run,
        )
        for name, check in zip(SELF_TEST_CHECKS, checks, strict=True):
            try:
                check(engine, unit)
            except _Failure as failure:
                raise _Failure(f"{REASON_SELF_TEST}: {name}: {failure.reason}") from failure
            except _CacheMiss as miss:
                raise _Failure(f"{REASON_SELF_TEST}: {name}: {miss}") from miss
            self._self_test_passed.append(name)

    def _self_test_requests(self) -> int:
        """Requests one self-test call sends to a rank: ``SELF_TEST_REQUESTS``, or 1 on an engine that runs 1.

        Read after the limits of the engine are known. Run with the FAKE engine of the unit tests only: no
        engine with ``max_running_requests`` of 1 was started for it.
        """
        return min(SELF_TEST_REQUESTS, self._limits.max_running_requests)

    def _self_test_call(self) -> str:
        """The requests of one self-test call, in words, for the sentence of ``_require_shape``."""
        return "two requests" if self._self_test_requests() == SELF_TEST_REQUESTS else "one request"

    def _require_shape(self, what: str, reason: str | None, allowed: tuple[str, ...] = ()) -> None:
        """A self-test call must fit the limits of this engine; otherwise the check could not tell anything."""
        if reason is not None and reason not in allowed:
            raise _Failure(f"the limits of this engine do not admit {what}: {reason}")

    def _self_test_batch_shape(self, engine: object, unit: int) -> None:
        """One call of two requests gives one extend batch that holds both, and no other batch."""
        count = self._self_test_requests()
        self._require_shape(
            f"{self._self_test_call()} of {unit} tokens in one extend batch",
            grid.prefill_unfit_reason(self._limits, count, unit, 0),
        )
        prompts = self._for_every_rank(count, lambda rank, _slot: self._plan.free_prompt(rank, unit))
        call = self._free_stage(engine, prompts, _ONE_OUTPUT_TOKEN, followers=True)
        self._require_cached(call, 0)
        self._require_same_step([[self._one_extend_batch(part)] for part in call.ranks])

    def _self_test_aligned_prefix(self, engine: object, unit: int) -> None:
        """Two requests that continue a stored page-aligned prefix report exactly that prefix as cached."""
        count = self._self_test_requests()
        self._require_shape(
            f"{self._self_test_call()} of {unit} cached and {unit} new tokens in one extend batch",
            grid.prefill_unfit_reason(self._limits, count, unit, unit),
        )
        plan = self._plan
        seeds = self._for_every_rank(count, lambda rank, slot: plan.prefill_seed_prompt(rank, slot, unit))
        self._free_stage(engine, seeds, _ONE_OUTPUT_TOKEN, followers=False)
        shots = self._for_every_rank(count, lambda rank, slot: plan.prefill_prompt(rank, slot, unit, unit))
        call = self._free_stage(engine, shots, _ONE_OUTPUT_TOKEN, followers=True)
        self._require_cached(call, grid.expected_cached_tokens(grid.PREFILL, unit, self._limits.page_size))
        self._require_same_step([[self._one_extend_batch(part)] for part in call.ranks])

    def _self_test_unaligned_prompt(self, engine: object, unit: int) -> None:
        """A prompt that ends inside a page, sent a second time, reports the count rounded down to whole pages.

        This is the cached count a decode run relies on: its prompt is the one its seed stored, SGLang
        recomputes at least the last token and matches whole pages only. The expected count is the one the
        grid module derives for a decode point with this prompt.
        """
        length = 2 * unit + _UNALIGNED_EXTRA_TOKENS
        count = self._self_test_requests()
        self._require_shape(
            f"{self._self_test_call()} of {length} tokens",
            grid.prefill_unfit_reason(self._limits, count, length, 0),
            allowed=(grid.REASON_CHUNK_BUDGET, grid.REASON_PREFILL_TOKEN_BUDGET),
        )
        prompts = self._for_every_rank(count, lambda rank, slot: self._plan.prefill_seed_prompt(rank, slot, length))
        self._free_stage(engine, prompts, _ONE_OUTPUT_TOKEN, followers=False)
        call = self._free_stage(engine, prompts, _ONE_OUTPUT_TOKEN, followers=False)
        context = length + grid.DECODE_PROMPT_LEAD
        self._require_cached(call, grid.expected_cached_tokens(grid.DECODE, context, self._limits.page_size))

    def _self_test_seven_token_run(self, engine: object, unit: int) -> None:
        """A seven-token call of two requests gives one extend batch and then six decode batches of both."""
        context = unit + grid.DECODE_PROMPT_LEAD
        count = self._self_test_requests()
        self._require_shape(
            f"a seven-token run of {self._self_test_call()} of {unit} tokens",
            grid.prefill_unfit_reason(self._limits, count, unit, 0)
            or grid.decode_unfit_reason(self._limits, count, context),
        )
        prompts = self._for_every_rank(count, lambda rank, _slot: self._plan.free_prompt(rank, unit))
        call = self._free_stage(engine, prompts, grid.DECODE_OUTPUT_TOKENS, followers=True)
        self._require_cached(call, 0)
        kept = []
        for part in call.ranks:
            extends, decodes = self._run_sequence(part, unit, 0)
            if len(extends) != 1:
                raise _Failure(
                    f"{REASON_DECODE_CONTEXT}: {self._where(part.rank)}the run has {len(extends)} extend "
                    "batches, expected one"
                )
            kept.append([*extends, *decodes])
        self._require_same_step(kept)

    def _warm_up(self, engine: object) -> None:
        """The global warm-up: one free prompt of 256 tokens with ``warmup_iterations`` output tokens.

        Dynamo's vLLM self-benchmark sends the same request before its sweep and skips it at 0
        (``_bench_step_warmup``). Here the request also ignores EOS, as every request of the run does, so
        it always runs its full number of decode steps.

        With several attention-DP ranks the call holds one such prompt for every rank. In Dynamo's benchmark
        every rank has its own driver and so its own warm-up request; here one call reaches all ranks, and
        being balanced it leaves the placement of the calls after it as it was (see ``_stage``). A rank that
        got no warm-up would run its first points cold, and the published time of a point is the slowest
        rank's.
        """
        iterations = self._warmup_iterations
        if iterations == 0:
            return
        prompts = self._for_every_rank(1, lambda rank, _slot: self._plan.free_prompt(rank, WARMUP_PROMPT_TOKENS))
        self._free_stage(engine, prompts, iterations, followers=False)

    # ------------------------------------------------------------------ points

    def _measure(self, engine: object, point: grid.Point, record: dict) -> dict:
        """Stage one point and return its measurement; stage it a second time when a cached count was wrong.

        Only a wrong cached count is staged again, once, with attempt 1 in the request ids: an eviction can
        take a seeded prefix away, and the second attempt seeds it again. Every other failure ends the run.
        Dynamo's vLLM self-benchmark re-stages a seeded prefill point once in the same case
        (``_bench_realseed_pending_step``).

        With several attention-DP ranks a wrong cached count on ANY rank stages the point again on ALL
        ranks, seed included: the ranks share every step, so one rank cannot be staged alone. Any other
        failure on any rank ends the run. The measurement then holds one step record per rank, each from that
        rank's own leader log: its raw samples with the two clock readings each is the difference of, the
        counters observed for the kept batch, and the label of the run as ``worker_id``
        (sglbench_artifact.py ``build_fpm``, which also reduces the samples to the value of the record).

        Deviation note (a re-stage under DP attention).
        What differs: Dynamo's vLLM self-benchmark has one driver per rank and does not coordinate a
        re-stage between them; its default switches real-seed prefill off under DP attention for that reason
        (``_bench_realseed_on``). Here one driver stages all ranks, so the re-stage is one more balanced
        attempt.
        Direction of the error: none known; nothing of the first attempt is kept.
        Sources: this module and its tests. No point was staged again in the runs of 2026-11-18 (module
        docstring), so a re-stage under DP attention was not run on an engine.
        How to retire it: nothing to retire.
        """
        miss: _CacheMiss | None = None
        for attempt in (0, 1):
            if attempt:
                self._restaged.append(point.benchmark_id)
                self._take_spare_first_tokens(point)
            try:
                if point.phase == grid.PREFILL:
                    observed = self._prefill_attempt(engine, point, record, attempt)
                else:
                    observed = self._decode_attempt(engine, point, record, attempt)
            except _CacheMiss as error:
                miss = error
                continue
            rank_fpms = {
                rank: artifact.build_fpm(
                    record, rank, samples, scheduled_requests=counters, extra={"worker_id": self._label}
                )
                for rank, (samples, counters) in enumerate(observed)
            }
            if self._power_window is not None:
                # The window follows the latency samples of the point and adds none: each record is built
                # again from the same samples, with the power block and what was seen beside the window.
                power, diagnostics = self._measure_power(engine, point, record, rank_fpms[0]["wall_time"])
                extra = {"worker_id": self._label}
                if diagnostics:
                    extra["sglbench_power_window"] = diagnostics
                rank_fpms = {
                    rank: artifact.build_fpm(
                        record, rank, samples, scheduled_requests=counters, extra=extra, power=power
                    )
                    for rank, (samples, counters) in enumerate(observed)
                }
            return artifact.build_measurement(record, rank_fpms)
        raise _Failure(f"{REASON_CACHE}: {miss}")

    def _measure_power(self, engine: object, point: grid.Point, record: dict, latency: float) -> tuple[dict, dict]:
        """Run the power window of one point after its latency samples and return its power block.

        ``latency`` is the time the point was just measured with, from which the number of steps of the
        window is planned: enough for the length the request asks for and a margin
        (``POWER_WINDOW_MARGIN``), at most ``POWER_MAX_STEPS``. The recorder of the leader opens the window
        on the requests whose ids start with the tag of the window and closes it once the length has passed,
        reading the energy counter of every GPU at both ends (sglbench_recorder.py).

        A decode window is one call on four requests of the context of the point: a seed call stages the
        context, and the call of the window runs the steps on it. A prefill window is a row of calls, each of
        four fresh prompts of the point, until the leader has closed the window. The prompts of those calls
        take first tokens that the latency calls of the run do not need: the window spends what is left over
        the reserve for a re-stage, and a run that has none left reports the window as unavailable.

        Returns the block and what was seen beside the window (sglbench_artifact.py ``power_window``). Only
        the two points of ``POWER_POINTS`` are measured, in a run with one attention-DP rank; every other
        point gets a block that says unavailable. A failed engine call of the window is no failure of the
        run: the point keeps its latency, and its block says ``power_engine_call``.
        """
        if self._dp_size != 1:
            return artifact.unavailable_power("unsupported_power_layout"), {}
        if (point.phase, point.batch_size, point.new_tokens, point.cached_tokens) not in POWER_POINTS:
            return artifact.unavailable_power("unsupported_power_point"), {}
        decode = point.phase == grid.DECODE
        run = f"pw-{point.phase}-{self._run_tag}{point.benchmark_id}"
        leader = self._leaders[0]
        repeats = min(POWER_MAX_STEPS, math.ceil(self._power_window * POWER_WINDOW_MARGIN / latency))
        self._require_no_fault()
        self._refuse_late_batches()
        # The requests of the window are no call of the sweep: the check for late batches starts again
        # with the next call.
        self._checked = None
        self.logs.forget()

        def generate(prompts: list[list[int]], tag: str, outputs: int) -> list[dict]:
            rids = [f"{tag}-{index}" for index in range(len(prompts))]
            what = f"the power window of benchmark_id={point.benchmark_id}"
            try:
                responses = engine.generate(prompts, rids, outputs)
            except Exception as error:
                raised = f"{type(error).__name__}: {error}"
                self._require_no_stop(engine, f"{what}, which raised {raised}")
                raise _Failure(f"{REASON_ENGINE_CALL}: {raised}") from error
            self._require_no_stop(engine, what)
            self._check_responses(rids, prompts, outputs, responses)
            self.logs.poll()
            return responses

        outputs = None
        batch = point.batch_size
        try:
            if decode:
                # The seed call stages the context of the point as the latency call did. The call of the
                # window then runs the steps: the first ones, which the latency call also ran before its
                # kept steps, and one for each repeat.
                prompts = [self._plan.decode_prompt(0, slot, point.cached_tokens) for slot in range(batch)]
                generate(prompts, f"seed-{run}", _ONE_OUTPUT_TOKEN)
                outputs = 8 + max(artifact.POWER_GATE_MIN_STEPS, repeats)
                responses = generate(prompts, run, outputs)
                cached = grid.expected_cached_tokens(grid.DECODE, point.cached_tokens, self._limits.page_size)
                if any(response["cached_tokens"] != cached for response in responses):
                    return artifact.unavailable_power("decode_cache_mismatch"), {}
            else:
                # The leader opens its window after the third result of the tag, so three calls come
                # before the ones that fill the window.
                reserve = self._first_tokens["restage_reserve"]
                for shot in range(min(POWER_MAX_STEPS, repeats + 3)):
                    if self._spare_first_tokens - reserve < batch or self._plan.remaining_zero_cached(0) < batch:
                        return artifact.unavailable_power("token_range_too_small"), {}
                    self._spare_first_tokens -= batch
                    prompts = [self._plan.prefill_prompt(0, slot, 0, point.new_tokens) for slot in range(batch)]
                    generate(prompts, f"{run}-{shot}", _ONE_OUTPUT_TOKEN)
                    if any(
                        line.get("event") == "close" or line.get("error") for line in self.logs.power_events(leader)
                    ):
                        break

            events = self.logs.power_events(leader)
            closed = next((event for event in events if event.get("event") == "close"), None)
            if closed is not None:
                # A leader can answer a call before a follower has written the same step.
                deadline = self._clock() + self.settings.log_wait_seconds
                while (
                    any(
                        not (lines := self.logs.batches(name)) or lines[-1]["forward_iter"] < closed["forward_iter"]
                        for name in self._followers
                    )
                    and self._clock() < deadline
                ):
                    self._sleep(POLL_SECONDS)
                    self.logs.poll()
            return artifact.power_window(
                record,
                events,
                self.logs.headers,
                {name: self.logs.batches(name) for name in self.logs.headers},
                leader,
                run,
                minimum_seconds=self._power_window,
                decode_outputs=outputs,
            )
        except _Failure as error:
            return artifact.unavailable_power("power_engine_call"), {"error": str(error)}
        finally:
            self.logs.forget()

    @staticmethod
    def _sample(wall_time: float, start: float, end: float) -> dict:
        """One raw sample as ``sglbench_artifact.build_fpm`` takes it: the time and the two readings it lies between."""
        return {"wall_time": wall_time, "start": start, "end": end}

    def _prefill_attempt(
        self, engine: object, point: grid.Point, record: dict, attempt: int
    ) -> list[tuple[list[dict], dict]]:
        """Seed, warm shot and measured shot of a prefill point ``(b, n, k)``.

        Returns, for every attention-DP rank in rank order, the one sample of the rank and the counters
        observed for its measured batch. Every rank is sent the same three calls with its own prompts: ``b``
        requests on each rank in each call.

        The seed stores the first ``k`` tokens of every slot. It is not timed, may be chunked, and its
        cached count is not checked: it depends on what earlier points left in the cache. Each shot is ``b``
        prompts of the slot's prefix and ``n`` new tokens that no stored prompt continues with, so a shot can
        match the ``k`` seeded tokens and nothing more.

        Deviation note (warm shot).
        What differs: every prefill point runs once, as the warm shot, before the measured shot of the same
        shape is timed. Serving times a shape whether or not it ran before.
        Direction of the error: the sample leaves out what only the first batch of a shape pays, so it can be
        below a cold first batch in serving. Dynamo's vLLM self-benchmark warms a seeded prefill point the
        same way (``_bench_realseed_stage_point``).
        How to retire it: time the warm shot as a second sample if cold-shape cost is to be modelled.
        """
        batch, new, cached = point.batch_size, point.new_tokens, point.cached_tokens
        plan = self._plan
        expected_cached = grid.expected_cached_tokens(grid.PREFILL, cached, self._limits.page_size)
        if cached > 0:
            seeds = self._for_every_rank(batch, lambda rank, slot: plan.prefill_seed_prompt(rank, slot, cached))
            self._stage(engine, point.benchmark_id, "seed", attempt, seeds, _ONE_OUTPUT_TOKEN, followers=False)
        parts: list[_RankCall] = []
        lines: list[dict] = []
        for shot in ("warm", "meas"):
            prompts = self._for_every_rank(batch, lambda rank, slot: plan.prefill_prompt(rank, slot, cached, new))
            call = self._stage(engine, point.benchmark_id, shot, attempt, prompts, _ONE_OUTPUT_TOKEN, followers=True)
            self._require_cached(call, expected_cached)
            parts = call.ranks
            lines = [self._one_extend_batch(part) for part in parts]
            if shot == "warm":
                # Nothing of the warm shot is kept, but it is only the rehearsal of the measured shot when
                # the ranks ran it together as well.
                self._require_same_step([[line] for line in lines])

        # The measured shot. On every rank its one extend batch is the kept batch; its counters come from the
        # recorder line. They are compared before the ranks are held against each other, so that a kept batch
        # that missed the cache on one rank stages the point again and is not taken for ranks out of step.
        expected = artifact.scheduled_requests(record)
        counters = []
        for part, line in zip(parts, lines, strict=True):
            where = self._where(part.rank)
            prefix_lens, extend_lens, extend_tokens = self._extend_counts(part.log, line)
            if sum(extend_lens) != extend_tokens:
                raise _Failure(
                    f"{REASON_PREFILL_TOKENS}: {where}the extend batch (seq {line['seq']}) reports "
                    f"{extend_tokens} computed tokens and its requests sum to {sum(extend_lens)}"
                )
            observed = {
                "num_prefill_requests": len(line["rids"]),
                "sum_prefill_tokens": extend_tokens,
                "sum_prefill_kv_tokens": sum(prefix_lens),
                "num_decode_requests": 0,
                "sum_decode_kv_tokens": 0,
            }
            _compare_counters(expected, observed, where)
            counters.append(observed)
            # The sums can hold while two requests of the batch trade tokens: one that missed d tokens of its
            # prefix computes d more, and another makes up for it. Every request of a point has the same
            # shape, so each one is held to it. This comes after the sums, whose texts name the totals.
            uneven = [count for count in prefix_lens if count != expected_cached]
            if uneven:
                raise _CacheMiss(
                    f"{where}a request of the kept batch (seq {line['seq']}) has {uneven[0]} cached tokens, "
                    f"the point plans {expected_cached} for each"
                )
            uneven = [count for count in extend_lens if count != new]
            if uneven:
                raise _Failure(
                    f"{REASON_PREFILL_TOKENS}: {where}a request of the kept batch (seq {line['seq']}) computes "
                    f"{uneven[0]} tokens, the point plans {new} for each"
                )
        self._require_same_step([[line] for line in lines])
        # The sample of a rank: from ``batch.launch_ts``, which SGLang sets in ``Scheduler.run_batch`` once the
        # batch is formed (srt/managers/scheduler.py), to the result being on the host. Both are readings of
        # ``time.monotonic()`` in the process of the rank's leader. Forming the batch, with its KV allocation
        # and any eviction, is outside the interval. Inside it lies what the scheduler loop does between the
        # return of ``run_batch`` and the result call, as it does in serving. The two readings go into the
        # sample as its ``start`` and ``end``.
        observed = []
        for part, line, record_counters in zip(parts, lines, counters, strict=True):
            launched, output = self._time(part.log, line, "launch_ts"), self._output_time(part.log, line)
            wall_time = self._seconds(part.log, output - launched, f"extend batch seq {line['seq']}")
            observed.append(([self._sample(wall_time, launched, output)], record_counters))
        return observed

    def _decode_attempt(
        self, engine: object, point: grid.Point, record: dict, attempt: int
    ) -> list[tuple[list[dict], dict]]:
        """Seed and run of a decode point ``(b, k)``.

        Returns, for every attention-DP rank in rank order, the six samples of the rank and the counters
        observed for its middle kept batch. Each rank has its own six step times, from its own leader log,
        and its own value of them. The time of the point is the largest of the rank values
        (sglbench_artifact.py), as in Dynamo's vLLM self-benchmark, which reduces per rank and then takes the
        largest rank.

        Both calls send the same ``b`` prompts of ``k - 3`` tokens. The seed asks for one output token and
        stores the prompt. The run asks for seven: its extend batches compute only the part of the prompt
        that is not cached, and each of its six decode batches reads real KV. All six step times are handed
        over as the samples of the rank; the value of the point on the rank is the upper median of decode
        steps 3 to 5, and the deviation note for that choice is at ``DECODE_KEPT_STEP_INDICES`` in
        sglbench_artifact.py. A step is the time between the outputs of two successive batches, so it holds
        whatever the scheduler does between them, as a decode step in serving does.
        """
        batch, context = point.batch_size, point.cached_tokens
        page = self._limits.page_size
        prompts = self._for_every_rank(batch, lambda rank, slot: self._plan.decode_prompt(rank, slot, context))
        self._stage(engine, point.benchmark_id, "seed", attempt, prompts, _ONE_OUTPUT_TOKEN, followers=False)
        expected_cached = grid.expected_cached_tokens(grid.DECODE, context, page)
        # The run is given the planned cached count, so that a miss on one rank of several is staged again
        # whatever the other ranks logged for the steps they ran meanwhile (``_stage``).
        call = self._stage(
            engine,
            point.benchmark_id,
            "run",
            attempt,
            prompts,
            grid.DECODE_OUTPUT_TOKENS,
            followers=True,
            expected_cached=expected_cached,
        )
        self._require_cached(call, expected_cached)
        expected_extend = grid.expected_extend_tokens(grid.DECODE, 0, context, page)
        sequences = [self._run_sequence(part, expected_extend, expected_cached) for part in call.ranks]

        middle = artifact.DECODE_KEPT_STEP_INDICES[len(artifact.DECODE_KEPT_STEP_INDICES) // 2]
        expected = artifact.scheduled_requests(record)
        observed = []
        for part, (extends, decodes) in zip(call.ranks, sequences, strict=True):
            # Raw step i: output of decode batch i minus the output of the batch before it, which is the last
            # extend batch for step 1. Both are readings of the clock of the rank's leader, and they are the
            # ``start`` and the ``end`` of the sample of the step.
            steps = []
            previous = self._output_time(part.log, extends[-1])
            for number, line in enumerate(decodes, 1):
                output = self._output_time(part.log, line)
                wall_time = self._seconds(part.log, output - previous, f"decode step {number} (seq {line['seq']})")
                steps.append(self._sample(wall_time, previous, output))
                previous = output

            # The counters of the middle kept decode batch. The decode batch with zero-based index i reads
            # the prompt and the i output tokens that already have KV, so the middle kept one reads ``k`` per
            # request. SGLang's own decode counter is not used: it sums ``batch.seq_lens_cpu`` when the result
            # is processed (srt/managers/scheduler_components/metrics_reporter.py
            # ``SchedulerMetricsReporter._build_scheduled_request_metrics``), after the step has added one
            # token to every request, so it is higher by the batch size.
            kept = decodes[middle]
            prompt_tokens = {response["rid"]: response["prompt_tokens"] for response in part.responses}
            counters = {
                "num_prefill_requests": 0,
                "sum_prefill_tokens": 0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": len(kept["rids"]),
                "sum_decode_kv_tokens": sum(prompt_tokens[rid] + middle for rid in kept["rids"]),
            }
            _compare_counters(expected, counters, self._where(part.rank))
            observed.append((steps, counters))
        # Every extend batch and the six decode batches of the run, rank against rank.
        self._require_same_step([[*extends, *decodes] for extends, decodes in sequences])
        return observed

    def _run_sequence(
        self, part: _RankCall, expected_extend: int, expected_cached: int
    ) -> tuple[list[dict], list[dict]]:
        """The extend batches and the six decode batches of one rank of a seven-token call, after a check.

        The batches must be one or more extend batches and then exactly six decode batches, next to each
        other in the log of the rank's leader. The extend batches hold only requests of the rank, each
        request in exactly one of them, each computing ``expected_extend`` tokens over a prefix of
        ``expected_cached`` tokens; another prefix is a cache miss (``_CacheMiss``). Every decode batch
        holds exactly the requests of the rank. A call above the chunk budget takes several extend batches,
        and SGLang prefers prefill to decode (srt/managers/scheduler.py ``Scheduler.get_next_batch_to_run``),
        so no decode batch runs before the last of them.

        With several attention-DP ranks no idle batch may lie between them either. A rank is given an idle
        batch for a step in which it has nothing to run and another rank has (see ``RecorderLogs``); inside
        a run that means the rank dropped out of the steps the other ranks were timed in. The reader leaves
        idle lines out, so one shows as a gap in ``seq``.

        Under DP attention a rank that decodes while another one still extends can also have its decode
        steps run as extend batches of one token per request (``_decode_steps_as_extend``). That happens
        when the ranks are out of step: one was released a step late, or took one extend batch more. The
        wait of the stage ends on such a run (``_missing_batches``), and the run fails here, at the first
        rank whose log shows it. It then has fewer than six lines of mode DECODE, so the mode check below
        fails it, with the reason ``dp_ranks_out_of_step`` when it holds an extend batch of requests that
        were already extended. Such a line is never kept or counted as a decode batch of a point: the six
        kept decode batches must be of mode DECODE, and every request must be in exactly one extend batch,
        which also fails a run whose modes pass. Neither an idle batch inside a run nor a decode step run as
        an extend batch was seen on an engine.
        """
        where = self._where(part.rank)
        modes = [line["mode"] for _position, line in part.batches]
        extends = sum(1 for mode in modes if mode == MODE_EXTEND)
        if not extends or modes != [MODE_EXTEND] * extends + [MODE_DECODE] * artifact.DECODE_RAW_STEPS:
            found = ", ".join(f"{count} {mode}" for mode, count in _runs(modes))
            lines_of_run = [line for _position, line in part.batches]
            converted = _decode_steps_as_extend(lines_of_run) if self._dp_size > 1 else []
            if converted:
                raise _Failure(
                    f"{REASON_DP_STEP}: {where}the batches of the run are {found}; the EXTEND batch(es) with "
                    f"seq {[line['seq'] for line in converted]} hold only requests that an earlier batch of "
                    "the run had extended, which is how SGLang runs a decode step of a rank while another "
                    "rank extends"
                )
            raise _Failure(
                f"{REASON_DECODE_CONTEXT}: {where}the batches of the run are {found}, expected one or more "
                f"EXTEND and then {artifact.DECODE_RAW_STEPS} DECODE"
            )
        positions = [position for position, _line in part.batches]
        lines = [line for _position, line in part.batches]
        seqs = [line["seq"] for line in lines]
        if positions != list(range(positions[0], positions[0] + len(positions))):
            raise _Failure(
                f"{REASON_DECODE_CONTEXT}: {where}a batch of other requests lies between the batches of the "
                f"run (seq {seqs})"
            )
        if self._dp_size > 1 and seqs != list(range(seqs[0], seqs[0] + len(seqs))):
            raise _Failure(
                f"{REASON_DECODE_CONTEXT}: {where}an IDLE batch without requests lies between the batches of "
                f"the run (seq {seqs})"
            )
        extend_lines, decode_lines = lines[:extends], lines[extends:]
        wanted = set(part.rids)
        seen: collections.Counter[str] = collections.Counter()
        for line in extend_lines:
            if not wanted.issuperset(line["rids"]):
                raise _Failure(
                    f"{REASON_DECODE_CONTEXT}: {where}extend batch seq {line['seq']} holds a foreign request"
                )
            seen.update(line["rids"])
            prefix_lens, extend_lens, extend_tokens = self._extend_counts(part.log, line)
            if any(tokens != expected_extend for tokens in extend_lens) or sum(extend_lens) != extend_tokens:
                raise _Failure(
                    f"{REASON_DECODE_CONTEXT}: {where}extend batch seq {line['seq']} computes {extend_lens} "
                    f"tokens ({extend_tokens} in all), expected {expected_extend} for each request"
                )
            # The responses reported the planned cached count (``_require_cached``). The line of the batch
            # must say the same of every request, or the context of the point is not the recorded one.
            uneven = [count for count in prefix_lens if count != expected_cached]
            if uneven:
                raise _CacheMiss(
                    f"{where}a request of extend batch seq {line['seq']} has {uneven[0]} cached tokens, the "
                    f"point plans {expected_cached} for each"
                )
        split = [rid for rid in part.rids if seen[rid] != 1]
        if split:
            raise _Failure(
                f"{REASON_DECODE_CONTEXT}: {where}{split[0]} is in {seen[split[0]]} extend batches of the run"
            )
        for number, line in enumerate(decode_lines, 1):
            if sorted(line["rids"]) != sorted(part.rids):
                raise _Failure(
                    f"{REASON_BATCH_SIZE}: {where}decode batch {number} (seq {line['seq']}) holds "
                    f"{len(line['rids'])} request(s), expected exactly the {len(part.rids)} of the run"
                )
        return extend_lines, decode_lines

    # ------------------------------------------------------------------ result

    def _expected_points(self) -> int:
        return 0 if self._grid is None else len(self._grid.points)

    def _protocol_block(self) -> dict | None:
        """The ``protocol`` block for the state now, or ``None`` while the grid has not been planned.

        The block says how the points of the run are measured, in the words of the contract:

        - ``content``: the source of the prompts (the plan's, and before a plan exists what the run was
          started for), the seed of the request, ``sglbench_content.STREAM_DOMAIN`` as the identity of the
          streams the content module derives its ids from, the range of the ids the run makes up and, in a
          text run, the record of the dataset;
        - ``state``: for the cached prefix of a prefill point and for the context of a decode point, the
          word of the request and what the run resolved it to. Both kinds are real here: a seed request
          computes the state and the radix cache keeps it (``sglbench_artifact.STATE_METHOD``). A kind no
          point of the grid has resolves to null;
        - ``timing``: the wall time on the host clock, with the word of the request (``TIMING_REASON``);
        - ``prefill`` and ``decode``, each for a phase of the request: the numbers of one measured point of
          the phase (sglbench_rules.py ``step_numbers``) and what a sample is the difference of;
        - ``warmup``: the output tokens of the global warm-up and the length of its prompt, which is null
          when the run has no warm-up;
        - ``ranks``: how the ranks of a point are aligned. With several ranks that is SGLang's input blocker
          (the deviation note at ``_stage``); one rank has nothing to align.
        """
        built = self._grid
        if built is None:
            return None
        request, plan = self._request, self._plan
        if plan is not None:
            source = plan.source
        elif self._text_pool is not None:
            # Before a plan exists: the source this run was started for.
            source = content.CONTENT_TEXT_CHAINS
        else:
            source = self.settings.content_source
        real = {
            "prefill_prefix": any(point.phase == grid.PREFILL and point.cached_tokens > 0 for point in built.points),
            "decode_context": any(point.phase == grid.DECODE for point in built.points),
        }
        block = {
            "content": {
                "source": content.content_word(source),
                "seed": self._content_seed,
                "identity": content.STREAM_DOMAIN,
                "token_range": None if plan is None else [plan.token_low, plan.token_high],
                "dataset": None if self._dataset is None else dict(self._dataset),
            },
            "state": {
                kind: {
                    "requested": request["state"][kind],
                    "resolved": contract.STATE_REAL if has_points else None,
                    "method": artifact.STATE_METHOD if has_points else None,
                    "reason": None,
                }
                for kind, has_points in real.items()
            },
            "timing": {
                "metric": contract.METRIC_WALL_TIME,
                "clock": contract.CLOCK_HOST,
                "requested": request["measurement"]["clock"],
                "status": contract.TIMING_UNAVAILABLE,
                "reason": TIMING_REASON,
            },
            "warmup": {
                "iterations": self._warmup_iterations,
                "prompt_tokens": WARMUP_PROMPT_TOKENS if self._warmup_iterations else None,
            },
            "ranks": {"alignment": RANK_ALIGNMENT if self._dp_size > 1 else None},
        }
        phases = request["workload"]["phases"]
        if grid.PREFILL in phases:
            numbers = rules.step_numbers(grid.PREFILL)
            block["prefill"] = {"samples": numbers["raw_samples"], "basis": artifact.SAMPLE_BASIS[artifact.PREFILL]}
        if grid.DECODE in phases:
            numbers = rules.step_numbers(grid.DECODE)
            block["decode"] = {
                "raw_steps": numbers["raw_samples"],
                "kept_steps": numbers["kept_indices"],
                "reduction": numbers["method"],
                "basis": artifact.SAMPLE_BASIS[artifact.DECODE],
            }
        return block

    def _launcher_list(self, name: str) -> list:
        """The launcher's rows of ``checks[]`` or its ``diagnostics[]`` entries (``RunSettings``), as a new list.

        A value that is no list gives none: ``_check_settings`` refused it, and the failure of the run says
        so. An item that is not JSON data raises ``TypeError`` or ``ValueError`` with the name of the list in
        front, as the artifact module words it for a block.
        """
        given = getattr(self.settings, name)
        if not isinstance(given, list):
            return []
        try:
            json.dumps(given, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise type(error)(f"{name} is not JSON data: {error}") from error
        return list(given)

    def _checks(self, level: int) -> list:
        """``checks[]`` of the result: the launcher's rows, then the rows of the driver that are not among them."""
        if level >= _BARE:
            return []
        rows = self._launcher_list("checks")
        rows.extend(row for row in self._fact_rows if not any(_same_json(row, written) for written in rows))
        return rows

    def _diagnostic_entries(self, level: int) -> list:
        """``diagnostics[]`` of the result, each entry once.

        One entry for every retired name the environment record lists, as the contract validator requires
        (selfbench_contract.py ``validate_result``); then the launcher's entries and the driver's; then the
        entry that says what was left out of the result.
        """
        environment = self.settings.environment
        retired = environment.get("retired_set") if isinstance(environment, dict) else None
        entries = [contract.retired_name_diagnostic(name) for name in retired] if isinstance(retired, list) else []
        if level < _BARE:
            entries.extend(self._launcher_list("diagnostics"))
            entries.extend(self._diagnostics)
        if self._omission is not None:
            entries.append(self._omission)
        kept: list = []
        for entry in entries:
            if not any(_same_json(entry, earlier) for earlier in kept):
                kept.append(entry)
        return kept

    def _payload(
        self,
        rank: int = 0,
        *,
        level: int | None = None,
        failure: dict | None = None,
        completed_at: str | None = None,
    ) -> dict:
        """The result of one attention-DP rank for the state now.

        The ranks differ in the rank of ``engine.layout`` and in the step record each row holds; everything
        else is the same call. The ``engine`` block is there once the headers were accepted, and the
        ``protocol`` and the ``grid`` block once the grid was planned, so a result that failed earlier has
        none of them and a run that was told to stop after the build keeps its ``engine`` block and the rows
        of the facts check. ``level`` is how much of the result is written (``_WHOLE`` to ``_BARE``): the
        level of the run unless one is given. ``failure`` and ``completed_at`` replace the failure and the
        end time of the run for a trial build.

        The status follows from what is handed to the artifact module: a failure gives a failed result,
        whose stop reason is ``signal`` exactly for the reason ``stopped``; a sweep the soft deadline ended
        gives a partial one with the stop reason ``timeout``; anything else is complete.
        """
        level = self._level if level is None else level
        failure = self._failure if failure is None else failure
        blocks = level < _WITHOUT_BLOCKS
        if failure is not None:
            stop_reason = self._stop_reason_of(failure)
        elif self._timed_out and len(self._measurements) < self._expected_points():
            stop_reason = artifact.STOP_REASON_TIMEOUT
        else:
            stop_reason = None
        return artifact.build_rank_artifact(
            dp_rank=rank,
            request=self.settings.request,
            request_sha256=self.settings.request_sha256,
            run_id=self.settings.run_id,
            started_at=self.settings.started_at_utc,
            completed_at=self._completed_at if completed_at is None else completed_at,
            elapsed_seconds=self._elapsed(),
            environment=self.settings.environment,
            checks=self._checks(level),
            engine=self._engine_now() if blocks else None,
            protocol=self._protocol_block() if blocks else None,
            grid=self._grid_block if blocks else None,
            measurements=self._measurements,
            diagnostics=self._diagnostic_entries(level),
            stop_reason=stop_reason,
            failure=failure,
        )

    def _elapsed(self) -> float:
        """``run.elapsed_seconds``: from the start of ``execute`` to its end, on the clock of the deadline.

        It is 0.0 for a run that was never executed. The engine build lies before it, as the model load lies
        before the elapsed time of Dynamo's vLLM self-benchmark, which starts its clock at its first benchmark
        step (``_bench_start_timing``). The soft deadline is another matter: it counts from ``started_at``.
        """
        if self._execute_started_at is None:
            return 0.0
        ended = self._clock() if self._ended_at is None else self._ended_at
        return ended - self._execute_started_at

    def payloads(self) -> list[dict]:
        """The rank results of the run as it stands now: one per attention-DP rank, in rank order.

        Raises ``RuntimeError`` while the run has no outcome, and what
        ``sglbench_artifact.build_rank_artifact`` raises for a state it cannot write, the refusal of the
        contract validator among it.
        """
        if self.status is None:
            raise RuntimeError("the run has no outcome yet: execute has not returned and no failure was recorded")
        if self._completed_at is None:
            self._completed_at = self._now()
        return [self._payload(rank) for rank in range(self._dp_size)]

    def _leave_out(self, level: int, error: str) -> None:
        """Write less of the result from here on: ``level``, with ``error`` in the entry that says what is left out.

        From ``_WITHOUT_ROWS`` on the rows are dropped for good. Without rows a failed point is not the
        point after the last row, so the failure keeps its words and names its point in the detail, where
        the artifact module would have put it.
        """
        self._level = level
        self._omission = {"kind": DIAGNOSTIC_BLOCKS_OMITTED, "blocks": list(_OMITTED_AT[level]), "error": error}
        self._measurements = []
        failure = self._failure
        if failure is not None and failure["point"] is not None:
            place = f"benchmark_id={failure['point']['benchmark_id']}"
            detail = place if failure["detail"] is None else f"{place}: {failure['detail']}"
            self._failure = {**failure, "point": None, "detail": detail}

    def write(self) -> dict:
        """Write the result files once and return ``{"status": ..., "paths": [...]}``.

        A failed run writes the rank files only. A complete or partial run writes the rank files and then the
        merged file. ``paths`` lists the rank files in rank order and then the merged file. Rank 0 is at
        ``run.output_path`` of the request and rank ``r`` beside it (``sglbench_artifact.rank_output_path``).

        If the result cannot be built or written as it stands (``TypeError`` or ``ValueError`` of the
        artifact module, the refusal of the contract validator among them), the run becomes failed with the
        reason ``internal_error`` and that text, and the failed result is written instead. If that one cannot
        be built either, less is written, step by step, and a ``diagnostics[]`` entry of the kind
        ``DIAGNOSTIC_BLOCKS_OMITTED`` says what was left out and why: first the rows of the completed points
        (a sample longer than the run, for one), then the ``engine``, ``protocol`` and ``grid`` blocks as
        well, which hold the launcher's parts and the record of the dataset. Last, the launcher's rows of
        ``checks[]`` and its ``diagnostics[]`` entries go too; that result has the reason ``internal_error``
        and the failure of the run in its detail, so that the pod still holds a failed result with the
        reason. A run without an outcome is written as failed. Other errors, such as a missing directory, are
        raised.

        A second call returns the result of the first and touches no file. After a call that raised, a
        second call raises ``RuntimeError``: the files of a run are never written twice.
        """
        if self._written is not None:
            return {"status": self._written["status"], "paths": list(self._written["paths"])}
        if self._write_started:
            raise RuntimeError("write was already called for this run and did not finish")
        self._write_started = True
        if self.status is None:
            self._fail(REASON_INTERNAL, "the result files were written before the run had an outcome", None)
        while True:
            try:
                written = artifact.write_artifacts(self._output_path, self.payloads())
                break
            except (TypeError, ValueError) as error:
                text = f"{type(error).__name__}: {error}"
                failure = self._failure
                if failure is None:
                    # A complete or partial result that cannot be written: the run failed for that. The
                    # failed result is tried with everything the run holds.
                    self._fail(REASON_INTERNAL, text, None)
                elif self._level == _WHOLE and (self._measurements or failure["point"] is not None):
                    self._leave_out(_WITHOUT_ROWS, text)
                elif self._level < _WITHOUT_BLOCKS:
                    self._leave_out(_WITHOUT_BLOCKS, text)
                elif self._level < _BARE:
                    self._leave_out(_BARE, text)
                    self._failure = {
                        "point": None,
                        "reason": REASON_INTERNAL,
                        "detail": f"{text}; the run had failed with: {artifact.failure_text(self._failure)}",
                        "engine_message": failure["engine_message"],
                    }
                else:
                    raise
        paths = list(written["rank_files"])
        if written["merged_output_path"] is not None:
            paths.append(written["merged_output_path"])
        self._written = {"status": self.status, "paths": paths}
        return {"status": self._written["status"], "paths": list(paths)}


def _runs(modes: list[str]) -> list[tuple[str, int]]:
    """``modes`` as runs of equal neighbours: ``[("EXTEND", 1), ("DECODE", 5)]``."""
    runs: list[tuple[str, int]] = []
    for mode in modes:
        if runs and runs[-1][0] == mode:
            runs[-1] = (mode, runs[-1][1] + 1)
        else:
            runs.append((mode, 1))
    return runs
