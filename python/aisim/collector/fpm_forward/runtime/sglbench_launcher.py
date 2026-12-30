# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# The start-up checks read SGLang's resolved arguments at v0.5.22 and v0.5.23; see THIRD_PARTY_NOTICES.md.
# Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d
# Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90
# The download of the dataset of a text run and the form of the run id follow ai-dynamo/dynamo (Apache-2.0,
# https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/instrumented_scheduler.py at
# b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""Launcher of AISim's SGLang self-benchmark: request, start-up checks, engine, run, result files, exit code.

Where it runs
    As the main program of an SGLang pod, started by path:
    ``python3 <dir>/sglbench_launcher.py --request <dir>/request.json -- <SGLang arguments>``. AISim is not
    installed there. The module imports the standard library and its sibling modules, ``selfbench_contract``
    and the ``sglbench_*`` modules, which lie flat in the same directory. They are found because Python puts
    the directory of a script started by path on ``sys.path``. With ``-I``, ``-P``, ``PYTHONSAFEPATH`` or ``-m``
    it does not, and the start fails at the first sibling import, before any result can be written. SGLang is
    reached only through ``sglbench_compat``.

    SGLang starts its scheduler processes with ``spawn``, and each of them imports this file again as
    ``__mp_main__``. So nothing runs at import: everything is inside ``main``, behind the ``__main__`` guard.

What decides a run
    The request file (selfbench_contract.py ``load_request``) and SGLang's arguments, which follow ``--`` and
    go to SGLang's own parser as they are. The launcher has no other flag and no variable of its own. It
    reads none of the retired names of the contract (``selfbench_contract.RETIRED_ENV_NAMES``): one that is
    set in the pod is recorded by name, in ``environment.retired_set`` of every result and in a
    ``diagnostics[]`` entry, and decides nothing. Of the environment it reads ``HF_HOME`` and ``TMPDIR``, for
    the folder a fetched dataset is cached in (sglbench_content.py ``dataset_cache_folder``), and SGLang's own
    variables, which it records and holds against the rules (``_check_sglang_environment``). It sets the
    recorder's directory for the scheduler processes and, for a run with several attention-DP ranks, the
    variable the request declares (``_switch_on_input_blocker``).

What ``main`` does, in this order
    1. Reads the clock. The time budget counts from here, so the engine build is inside it.
    2. Reads the command line and the request file. The reader refuses an unknown key. Refuses a request
       that names another backend than SGLang, and one whose dataset address could carry a secret
       (``_dataset_address_problem``): every result holds its request, so no file is written for it.
    3. Records the environment of the pod as it was inherited, before SGLang is imported
       (selfbench_contract.py ``environment_record``). Makes the run id and the run object, so that every
       later failure can be written as a failed result.
    4. Installs its handlers for SIGTERM and SIGINT. Deletes its own old result files, the rank file of
       every attention-DP rank and the merged file, and nothing else.
    5. Refuses what SGLang's capability table refuses of the request (selfbench_contract.py
       ``request_refusals`` with sglbench_rules.py ``capabilities``), a points manifest the rules refuse
       without an engine (sglbench_rules.py ``points_file_refusal``) and a request whose dump would
       replace one of its files (``_request_problem``). Creates the recorder directory and names it to the
       scheduler processes.
    6. Holds the installed release against the request. Loads SGLang's plugins, parses SGLang's arguments,
       holds SGLang's variables against the rules and resolves the arguments. Holds the resolved KV-cache
       argument and the state of the prefix cache against the request, refuses every setup the feasibility
       rules do not cover (``_RESOLVED_CHECKS``), and holds SGLang's variables once more, because resolution
       can set one. Refuses a platform other than NVIDIA CUDA, reads the model config and holds its expert
       layers against the request. The expert keys decide where the prompts come from when the request
       leaves it open: dataset text for a model with expert layers, seeded token ids for any other
       (``_is_text_run``). Refuses an expert-parallel layout and a layout of DP attention that the benchmark
       does not cover, holds the sizes SGLang resolved against the layout of the request, and for a run with
       several attention-DP ranks sets the variable the request declares (``_switch_on_input_blocker``).
       Every comparison with the request is a row of ``checks[]`` (sglbench_rules.py ``fact_checks`` and
       ``engine_variable_checks``), and a row that fails ends the run.
    7. Writes the dump of the resolved arguments beside the result files (selfbench_contract.py
       ``resolved_arguments_path``).
    8. For a text run: finds the dataset file (a local file, the cached file or a download), hashes it, parses
       it and takes its texts (sglbench_content.py ``load_dataset``). This comes before the engine build, so a
       dataset that cannot be had costs seconds and no model load.
    9. Builds the engine with the recorder's scheduler entry.
    10. Takes the token range from the tokenizer. For a text run: reads how many token ids the model counts
        and turns texts into token ids with the served tokenizer until the text pool is large enough.
    11. Runs the benchmark (``sglbench_driver.BenchmarkRun.execute``): the recorder headers are held against
        the request, the grid is planned, the self-test runs and then the points. Once the grid is planned,
        says when the KV pool cut its generated prefill block (``_say_pool_cut``).
    12. Always, also after a failure or a stop: ends the engine and writes the result files, in the order
        ``_finish`` gives for how the run ended, says once more what the KV pool cut, prints the outcome, stays
        alive for ``FINAL_WAIT_SECONDS`` and returns the exit code.

Exit codes
    The contract's (selfbench_contract.py ``exit_code``): 0 complete; 64 a run that was refused before its
    first point, by the request, by the facts check, by one of SGLang's variables or by SGLang itself; 65
    failed run; 66 time budget (partial result); 70 internal error. No launch ends with the 2 of an argument
    parser. From item 4 on every failure leaves a failed rank result for every attention-DP rank the request
    names and one line ``[sglbench] FAILED: <reason>`` on stderr, unless the result cannot be written: a
    directory that cannot be made or written to. The write error is then printed after the reason.

    Before item 4 a launch that is refused ends with 64, the reason on stderr and no file written or deleted:
    a command line of another form than the one above; a request file that cannot be read or that the reader
    refuses, for an unknown key or a ``run.output_path`` that names no file among other things; a request
    that names another backend than SGLang, for which no result of this launcher would be valid
    (``_backend_problem``); and a request file or a dataset file (a local one, or the place of a fetched one
    in the cache folder) that is one of the result files of the run or a link to one, so that the file stays
    as it was. A dataset file elsewhere in the folder of the result files is rejected with a failed result,
    once the run turns out to be a text run.
    A launch whose run object cannot be made, because the driver refuses even the barest failed result of the
    request and the environment record, ends with 70, the reason on stderr and no file written or deleted.

    When standard error cannot be written to, as with a reader that has gone, the launcher's own lines are
    lost and the result is the same (``_say``). The exit code is the same too, unless the last flush of the
    Python process fails for another reason, which makes it 120: bytes left on a standard output that has no
    reader either, or a null device that cannot be opened (``_give_up_stderr``).

    A text run has no other content to fall back to. When its dataset cannot be had, has another digest than
    the request gives, gives no text, cannot be turned into token ids or is shorter than the longest prompt,
    the run fails with 65 and the reason ``dataset_unavailable``, ``dataset_digest_mismatch``,
    ``dataset_empty``, ``tokenizer_unavailable`` or ``content_too_shallow``.

    Not covered: a scheduler process that dies. SGLang then kills the launcher's process with SIGKILL
    (srt/utils/watchdog.py ``SubprocessWatchdog``; srt/entrypoints/engine.py ``launch_phase_sigquit_handler``;
    srt/managers/tokenizer_manager.py ``SignalHandler``; srt/utils/common.py ``kill_process_tree``). No
    launcher code runs after that and no result is written; the shell sees status 137. A refusal that SGLang
    raises inside a scheduler process ends in the same way or as a failed engine build, and not as
    ``engine_refused``: only what SGLang raises in the launcher's process carries its text into the result.

Stops
    A stop is recorded as the failure ``stopped``, with what stopped the run as its detail, and the result
    then has the stop reason ``signal`` and the points measured so far. That holds until the write of the
    result files starts. From then on SIGTERM and SIGINT are ignored where the launcher still owns the
    handler, because the gate of AISim's collector sends SIGTERM to the process group after it has accepted
    the files (collector/fpm_forward/runtime/fpm_exec.sh ``terminate_engine``). The comment at
    ``_StopRequested`` says how a stop arrives before and after SGLang takes SIGTERM over, and ``_finish``
    in which order the engine is ended and the files are written after one. Until the run object exists,
    which is the end of item 3, the launcher has no handler, and before the request file is read it has no
    output path either: a stop in that time ends the process, and the exit status is all there is.

Checked against SGLang v0.5.22 (baa9befa381511cd4d56f83980951e5a45fffc6d) and
v0.5.23 (297e54fd105e974cdf401e5b4d20253a22c16f90) of ``sgl-project/sglang`` (Apache-2.0), by reading these
files under ``python/sglang`` at both tags::

    launch_server.py                         the order load_plugins, prepare_server_args, resolve_once
    srt/server_args.py                       prepare_server_args, ServerArgs.resolve_once
    srt/arg_groups/model_override_base.py    ResolvingConfig.__getattr__, ep_scale_joiner_of
    srt/arg_groups/arg_utils.py              a bool field is a store_true flag
    srt/arg_groups/fields/parallel.py        Parallel
    srt/arg_groups/fields/schedule.py        Schedule
    srt/arg_groups/fields/memory.py          Memory
    srt/arg_groups/fields/serving.py         Serving
    srt/arg_groups/fields/exec_.py           ExecMoe, ExecDllm, ExecKernel
    srt/arg_groups/fields/spec.py            Spec
    srt/arg_groups/fields/disagg.py          Disagg
    srt/arg_groups/fields/device.py          Device
    srt/arg_groups/fields/model.py           Model (``kv_cache_dtype``)
    srt/arg_groups/parallel_hook.py          handle_context_parallelism, handle_deprecated_dp_attention,
                                             handle_data_parallelism, handle_dwdp, handle_elastic_ep,
                                             handle_eplb_and_dispatch
    srt/arg_groups/serving_hook.py           handle_load_balance_method
    srt/arg_groups/overrides.py              _a2a_ep_size, _data_parallelism_defaults
    srt/arg_groups/moe_hook.py               handle_a2a_moe
    srt/arg_groups/validation_hook.py        check_server_args
    srt/arg_groups/kv_cache_hook.py          the RuntimeError and NotImplementedError a resolution step raises
    srt/runtime_context.py                   attn_dp_enabled_of, PlatformContext, derive_parallel_widths,
                                             derive_attn_tp_size, derive_attention_ranks, num_dp_ranks_of
    srt/eplb/expert_location.py              ExpertLocationMetadata._init_common
    srt/layers/moe/fused_moe_triton/layer.py FusedMoE.__init__
    srt/environ.py                           EnvField.get, EnvBool.parse, EnvInt.parse and nine variables of
                                             Envs
    srt/utils/common.py                      get_bool_env_var, kill_process_tree, require_attn_tp_gather,
                                             require_mlp_sync
    srt/mem_cache/common.py                  match_kv_cache
    srt/utils/watchdog.py                    SubprocessWatchdog
    srt/entrypoints/engine.py                Engine.__init__, Engine._launch_scheduler_processes,
                                             Engine._launch_subprocesses, Engine.shutdown,
                                             _set_envs_and_config, _wait_for_scheduler_ready
    srt/managers/tokenizer_manager.py        TokenizerManager.__init__, auto_create_handle_loop,
                                             sigterm_watchdog, _handle_batch_request,
                                             _should_use_batch_tokenization, _send_batch_request,
                                             _coalesce_streaming_chunks, SignalHandler
    srt/managers/scheduler.py                Scheduler.__init__, init_ipc_channels, init_chunked_prefill,
                                             init_schedule_policy,
                                             init_req_max_new_tokens, init_watch_dog_memory_saver_input_blocker,
                                             maybe_init_scripted_scheduler_hook, update_running_batch,
                                             get_next_batch_to_run, get_num_allocatable_reqs,
                                             _should_defer_prefill, _dispatch_event_loop_once,
                                             event_loop_normal, event_loop_overlap
    srt/managers/schedule_policy.py          SchedulePolicy.calc_priority, SchedulePolicy._compute_prefix_matches,
                                             PrefillAdder._kv_shard_reserve_scratch
    srt/managers/scheduler_components/invariant_checker.py   SchedulerInvariantChecker.self_check_during_busy
    srt/managers/scheduler_components/request_receiver.py   recv_limit_reached
    srt/managers/min_free_slots_delayer.py   resolve_min_free_slots
    srt/managers/scheduler_components/recv_skipper.py   SchedulerRecvSkipper.maybe_create
    srt/managers/scheduler_components/output_streamer.py   _GenerationStreamAccumulator.accept
    srt/managers/scheduler_components/dp_attn.py   should_skip_scheduler_all_gather,
                                             prepare_mlp_sync_batch_raw, _update_gather_batch,
                                             SchedulerDPAttnAdapter.maybe_convert_decode_to_extend
    srt/managers/scheduler_input_blocker.py  SchedulerInputBlocker, input_blocker_guard_region
    srt/managers/data_parallel_controller.py DataParallelController.__init__, init_dispatcher,
                                             dispatch_batch_generate, round_robin_scheduler,
                                             run_scheduler_process_with_init_pipe
    srt/mem_cache/kv_cache_builder.py        build_kv_cache
    srt/mem_cache/registry.py                create_tree_cache
    srt/mem_cache/storage/seaweedfs/seaweedfs_store.py   SeaweedFSConfig

Seen on running engines: benchmarks/evidence/collector/sglbench-engine-probe-20261113 (check_1). The probe
driver kept in that folder parsed with ``prepare_server_args`` and built its engine with another scheduler
entry at SGLang 0.5.22 and 0.5.23, at TP 1 and TP 2. It called neither ``resolve_once`` before the build nor
any check of this module.

This launcher itself ran on engines on 2026-11-16, with SGLang 0.5.22 and 0.5.23 on H200 GPUs, in eight
launches. Four ran to a complete result (TP 1 and TP 2, page sizes 1 and 64, prefill and decode), and AISim's
validator and the gate's checker accepted their files. The other four: a forced cache mismatch (failed
artifact, exit code 65), a soft deadline (partial artifact, exit code 66), a killed scheduler process (SGLang
killed the launcher, status 137, no file) and a SIGTERM in the sweep (failed artifact, exit code 65). The files
of those launches are not kept in this repository. Every one of them served a model without expert layers and
sent seeded token ids.

Text runs ran on engines on 2026-11-17, on H200 GPUs. A model with expert layers (``Qwen/Qwen1.5-MoE-A2.7B``)
ran on one GPU with SGLang 0.5.22 and with ``--tp-size 2 --ep-size 2`` with SGLang 0.5.23, each as a prefill
cell and a decode cell of AISim's default grid. A model without expert layers ran as a text run, asked for by
name, with SGLang 0.5.23 in a smoke run. Every one of them ran to a
complete result that AISim's validator accepted, with the default dataset found in the cache folder. The files
are not kept in this repository. The texts of those runs gave no token id outside the token range: the pool
of every one of them dropped nothing while it still left such ids out, and held the same tokens in a smoke
run with SGLang 0.5.23 after it began to keep them. A prompt that holds such an id, a download of the
dataset, and every way in which a text run or the check of the expert-parallel layout fails, rest on the
source and on the tests.

With DP attention this launcher ran on engines on 2026-11-18, with SGLang 0.5.22 and 0.5.23 on two H200 GPUs:
two-rank DEP cells of ``Qwen/Qwen1.5-MoE-A2.7B`` (``--tp-size 2 --ep-size 2 --attn-dp-size 2``, dataset text, page
size 1, the launcher's defaults otherwise). Through AISim's collector each release ran a prefill cell and a
decode cell of a smoke grid, six and four points. All four ran to a complete result with no point staged again.
With SGLang 0.5.23 the two cells of the default grid ran through the collector as well, 2,892 and 857 points,
none staged again, and their rows were published.
The launcher admitted the layout and set SGLANG_ENABLE_COLOCATED_BATCH_GEN; both scheduler processes wrote a
header as the leader of their rank, with the input blocker; the self-test passed with a pair of requests on
each rank; and each cell left the file of rank 0, the file of rank 1 and the merged file, which the gate waited
for and AISim's validator accepted with the recorded sizes ``tp_size`` 2, ``moe.ep_size`` 2 and ``attn_dp_size``
2. With SGLang 0.5.23 the two cells also ran with ``--enable-dp-attention-local-control-broadcast`` on the
launcher's own command, outside the collector, which refuses the option that asks for it. Both ended with exit
code 0 and recorded ``local_control_broadcast: true``; their files were not put through the validator. The
comments below call these "the runs of 2026-11-18".

Not run on an engine under DP attention: more than four ranks, and four ranks in any cell but the prefill cell
of the default grid, which ran on this file's own command and whose files were not validated (collector README,
"DEP cells"); any refusal of such a setup
(``_check_dp_attention``, ``_check_dp_environment``, seeded token ids); any failure of such a run (a request on
another rank than planned, ranks out of step, a cache miss on one rank); a page size other than 1; a command
that sets SGLang's ``--max-running-requests`` or ``--context-length``; local control broadcast with SGLang
0.5.22; a model other than the one named. These rest on the source at both tags and on the tests. The test of
``enable_tokenizer_batch_encode`` in ``_check_dp_attention`` was added after the runs; one more smoke of the two
cells with SGLang 0.5.23 passed with it, the field being off.

A spike of the same day ran stock SGLang at both releases with the same model and layout, in a script of its
own that set SGLANG_ENABLE_COLOCATED_BATCH_GEN and sent SGLang's public batch call. The launcher did not run in
it. The comments below say "the spike of 2026-11-18" where they rest on it alone. The files of the runs and of
the spike are not kept in this repository.

Every run named above planned its prefill points with the new-token axis as it was until 2026-11-23: 1 and the
graph sizes, without the 2 that sglbench_grid.py ``prefill_new_token_axis`` puts on it now. The point counts
above are those of that grid. With the 2 on the axis the two cells of the default grid ran through the collector
once more on 2026-11-23, with SGLang 0.5.23: 3,347 and 857 points, none staged again, and
every batch of one request with two new tokens ran with a captured graph on both ranks.

Pure TP ran on engines on 2026-11-23, on two H200 GPUs, through AISim's collector: ``Qwen/Qwen1.5-MoE-A2.7B`` with
``--tp-size 2`` and no ``--ep-size``, for which SGLang resolved ``ep_size`` 1 and ``moe_dp_size`` 1 at both
releases. With SGLang 0.5.23 a prefill cell and a decode cell ran with a smoke grid (7 and 4 points) and with the
default grid (3,347 and 890 points), none staged again; with SGLang 0.5.22 the two cells ran with a smoke grid.
Each ran to a complete result with two scheduler processes, a leader and a follower, and AISim's validator
accepted its files with the recorded sizes ``tp_size`` 2, ``moe.ep_size`` 1 and ``attn_dp_size`` 1. The row
``moe_dp_size`` of ``_RESOLVED_CHECKS`` was added before these runs and passed in each of them, and in a smoke
run of the DEP and the TEP cells with SGLang 0.5.23; its refusal has run in the tests only. Not run on an
engine: pure TP on more than two GPUs or with another model. The files are not kept in this repository.

The form of the run id (``uuid4().hex``) and the download of the dataset of a text run (``urlopen`` with a
socket timeout, into a file that is created and never opened over another one) follow Dynamo's vLLM worker,
``instrumented_scheduler.py`` at the revision the header of this file names. Where the dataset file is looked
for, how it is cached and how it is verified is in sglbench_content.py.

The command line of this file, a request file and SGLang's arguments, has run in the tests only
(tests/unit/collector/test_fpm_sglbench_launcher.py); the launches on engines that this docstring and the
comments below name did not use it.

No upstream function or block of source is copied. What follows SGLang and Dynamo is named in the header of this
file and recorded in THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import secrets
import signal
import sys
import time
import traceback
import urllib.request
import uuid
from collections.abc import Callable, Mapping, MutableMapping, Sequence

import selfbench_contract as contract
import sglbench_artifact as artifact
import sglbench_compat as compat
import sglbench_content as content
import sglbench_driver as driver
import sglbench_grid as grid
import sglbench_recorder as recorder
import sglbench_rules as rules

# ---------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------

# The exit codes are the contract's (selfbench_contract.py ``exit_code``): 0 for a complete run, 64 for a run
# that was refused before its first point, 65 for a failed one, 66 for a run its time budget ended and 70 for
# an internal error. The gate of AISim's collector uses 1, 2, 124, 130 and 143 itself
# (collector/fpm_forward/runtime/fpm_exec.sh), and an argument parser exits 2, so the contract's codes stay
# apart from them. The gate reads the launcher's code only when the launcher ends before its files validate;
# the reason is therefore also printed. The names below are the launcher's names of the contract's numbers,
# for the code that stands in for the launcher (tests/unit/collector/test_fpm_sglbench_gate.py); the launcher
# itself asks ``contract.exit_code`` with the status and the reason of a run.
EXIT_COMPLETE = contract.EXIT_COMPLETE
EXIT_REJECTED = contract.EXIT_REJECTED
EXIT_FAILED = contract.EXIT_FAILED
EXIT_PARTIAL = contract.EXIT_TIME_BUDGET
EXIT_INTERNAL = contract.EXIT_INTERNAL

# The one form of the launcher's command line: the flag, the request file, the separator and then SGLang's
# arguments.
REQUEST_FLAG = "--request"
ARGUMENT_SEPARATOR = "--"
USAGE = "usage: sglbench_launcher.py --request <request file> -- <SGLang arguments>"

# Time limit of one engine call. An engine request has no limit of its own inside SGLang
# (sglbench_compat.py, ``generate_batch``).
ENGINE_CALL_TIMEOUT_SECONDS = 900.0

# How long the launcher stays alive after its last result file is in place. The gate polls every two seconds:
# one poll checks the files and then tests whether the launcher still lives. A launcher that ends between the
# two is reported as "Engine exited before writing all FPM benchmark outputs" although its files are complete
# (collector/fpm_forward/runtime/fpm_exec.sh, the wait loop). Five seconds cover one full poll with a wide
# margin, so the poll that accepts the files starts while the launcher lives.
FINAL_WAIT_SECONDS = 5.0

# The recorder logs go to <directory of the output path>/sglbench-recorder/<run id>/. No file in that tree may
# match benchmark*.json, resolved-config*.json or fpm-*.json: AISim's collector reads every such file under the
# results directory (sglbench_recorder.py names its files sched-<pid>.jsonl).
RECORDER_DIR_NAME = "sglbench-recorder"

# The two variables of the pod that say where a fetched dataset is cached when the request names no folder:
# the model cache of the launch and the folder for temporary files (sglbench_content.py
# ``dataset_cache_folder``). Neither is a retired name of the contract. An empty value counts as unset.
ENV_HF_HOME = "HF_HOME"
ENV_TEMP_ROOT = "TMPDIR"

# How much of what SGLang's argument parser writes to standard error is kept as SGLang's text in the result
# (``_parse_sglang_arguments``). A usage text and one message fit many times over.
PARSER_MESSAGE_CHARACTERS = 16_384

# SGLang's flag for the field ``incremental_streaming_output`` (srt/arg_groups/fields/serving.py ``Serving``).
# A bool field is a store_true flag (srt/arg_groups/arg_utils.py), so the flag can only switch it on.
#
# Deviation note (incremental streaming output is forced on).
# What differs: ``sglang serve`` runs with the field off unless the operator passes the flag. The benchmark
# always passes it. A stream chunk then holds only the tokens since the chunk before it, and chunks that queue
# up are joined; with the field off every chunk holds all tokens so far and queued chunks but the last are
# dropped (srt/managers/tokenizer_manager.py ``TokenizerManager._coalesce_streaming_chunks``).
# Direction of the error: none known for a timed batch. The field is read by the tokenizer manager, in the
# launcher's process (``TokenizerManager.__init__``). The scheduler process, whose batches are timed, does not
# read it.
# How to retire it: stop adding the flag when cumulative streaming is the path to measure.
STREAMING_FLAG = "--incremental-streaming-output"

# The three flags the launcher names in its lines about a prefill grid the KV pool cut (``_say_pool_cut``). It
# only names them: it does not look for them on the command.
# - SGLang's flag for the field ``mem_fraction_static`` (srt/arg_groups/fields/schedule.py): the share of a
#   GPU's memory that the weights and the KV pool take together. The pool is what that share leaves after the
#   weights (srt/mem_cache/kv_cache_configurator.py ``_profile_available_bytes``); without the flag SGLang
#   works the share out itself (srt/arg_groups/memory_hook.py ``handle_gpu_memory_settings``).
# - The plan flag from which AISim's collector writes the first (collector/fpm_forward/sglang_backend.py
#   ``SglangBackend.render``, from ``engine.memory_fraction`` of the request).
# - SGLang's flag for the field ``max_total_tokens`` (the same file of fields): a cap on the pool in tokens,
#   whatever the share (``_apply_token_constraints`` in kv_cache_configurator.py). A cell of the collector
#   never carries it; a command typed by hand can.
MEMORY_SHARE_FLAG = "--mem-fraction-static"
PLAN_MEMORY_SHARE_FLAG = "--fpm-gpu-memory-utilization"
POOL_TOKENS_FLAG = "--max-total-tokens"

# The socket timeout of a download of the dataset, with the value of Dynamo's ``_KVWARM_DOWNLOAD_TIMEOUT_S``
# (instrumented_scheduler.py at the revision in the header of this file). The default dataset, its pinned
# digest and the cache folders are constants of sglbench_content.py.
DATASET_DOWNLOAD_TIMEOUT_SECONDS = 60
# Collector rule "rows depend only on the pin and the plan, never on environment variables". The content word,
# the seed, the dataset, its digest and its cache folder are fields of the request, which the collector writes
# from the plan, and the default dataset and its digest are constants of the pinned code. The two variables
# above only choose the folder a fetched file is kept in; the digest of the file that was read is recorded.
# Not read at all: every FPM_* variable. They belong to the gate of AISim's collector.

# The text pool of a text run. Texts are turned into token ids in dataset order, POOL_ENCODE_BATCH texts in one
# tokenizer call, until the pool holds POOL_TOKEN_TARGET tokens or the texts run out. A prompt part is a chain
# of whole conversations, each used once, so it can give at most the tokens of the whole pool; the driver
# compares the pool with the longest prompt once the grid exists. The target is this module's own choice. It
# is about two hundred times an input limit of 40954 tokens, the limit in every recorder header of
# benchmarks/evidence/collector/sglbench-engine-probe-20261113, and at four bytes a token the pool then takes
# about 32 MB.
#
# Deviation note (the text of a run is the head of the dataset).
# What differs: serving sees whatever text its clients send. A text run takes its text from the first
# conversations of the dataset's collection half, in dataset order, as many as fill the pool; the rest of the
# file is parsed and not used. Dynamo's vLLM self-benchmark shuffles all kept conversations for every chain.
# Direction of the error: not measured. The pool decides which text a run can show to the expert layers, and a
# larger pool would show more of the dataset.
# How to retire it: raise POOL_TOKEN_TARGET, or draw the conversations of the pool from the whole file.
POOL_TOKEN_TARGET = 8_000_000
POOL_ENCODE_BATCH = 256
# A download is written in pieces of this size.
_FILE_PIECE_BYTES = 1 << 20

# Exceptions with which SGLang refuses a setup while it loads plugins, parses, resolves and reads the model
# config: its hooks raise all four (srt/arg_groups, for example validation_hook.py and kv_cache_hook.py).
_SGLANG_REFUSALS = (ValueError, AssertionError, NotImplementedError, RuntimeError)
# During the engine build the same holds for three of them: srt/arg_groups/validation_hook.py
# ``check_server_args`` asserts and raises ValueError, and srt/entrypoints/engine.py ``Engine.__init__`` raises
# ValueError. A RuntimeError of the build is a scheduler process that died or did not report ready
# (``_wait_for_scheduler_ready``): the engine failed, the setup was not refused.
_BUILD_REFUSALS = (ValueError, AssertionError, NotImplementedError)

_STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)


# ---------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------


class _Failed(Exception):
    """A step of the launcher failed.

    ``reason`` is the reason word of the result, ``detail`` what there is to say about it, and
    ``engine_message`` SGLang's own text when SGLang refused the setup: ``error.reason``, ``error.detail`` and
    ``error.engine_message`` of the failed result.
    """

    def __init__(self, reason: str, detail: str | None = None, engine_message: str | None = None) -> None:
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail
        self.engine_message = engine_message


def _rejected(text: str) -> _Failed:
    return _Failed(driver.REASON_REJECTED, text)


def _say(text: str) -> None:
    """Print one line of the launcher. SGLang resets the logging setup, so this does not go through logging.

    Raises no ``Exception``. Standard error can stop taking lines, as when its reader has gone
    (``BrokenPipeError``). A line that cannot be printed must change neither the outcome of the run nor its
    result files nor the exit code: the result files carry the outcome.
    """
    try:
        print(f"[sglbench] {text}", file=sys.stderr, flush=True)
    except Exception:
        _give_up_stderr()


def _say_traceback() -> None:
    """Print the traceback of the exception that is being handled. Raises no ``Exception``, as ``_say``."""
    try:
        traceback.print_exc(file=sys.stderr)
    except Exception:
        _give_up_stderr()


def _give_up_stderr() -> None:
    """Put a sink in the place of a standard error that a print has failed on. Raises no ``Exception``.

    Catching the error is not enough for the exit code. The stream keeps the bytes of the print that failed,
    and Python flushes ``sys.stderr`` once more when the process ends; a flush that fails there makes the exit
    status 120, whatever ``main`` returned (the Python documentation of ``sys.exit``; seen with CPython 3.12
    and a pipe whose reader was closed). With a sink under that name the last flush succeeds.

    The sink takes every later write to ``sys.stderr`` in this process, not only the launcher's lines: the
    message of SGLang's argument parser, Python warnings and the traceback of an unexpected error go there as
    well. The stream is not tried again, so this also holds when the failure was a passing one, as a pipe
    that was full for a moment; the result files still carry the outcome.
    """
    try:
        # Opened without a ``with``: the sink is the standard error of the process from here to its end.
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    except Exception:
        pass


def _shown(value: object) -> str:
    """A value for a message: JSON spelling for true, false and null, plain text otherwise."""
    if value is None or isinstance(value, bool):
        return json.dumps(value)
    return str(value)


def _one_line(error: BaseException) -> str:
    """The text of an exception on one line, so that a reason stays one line of a log."""
    return " ".join(str(error).split())


def _described(error: BaseException) -> str:
    return f"{type(error).__name__}: {_one_line(error)}"


# ---------------------------------------------------------------------------------------------------------------
# Stops
# ---------------------------------------------------------------------------------------------------------------


class _StopRequested(SystemExit):
    """Raised in the main thread by the launcher's handler of SIGTERM and SIGINT.

    It subclasses ``SystemExit`` on purpose. A signal can arrive while the engine's event loop runs a callback
    or a task step, and asyncio lets only ``SystemExit`` and ``KeyboardInterrupt`` leave the loop from there;
    any other exception is handed to the loop's exception handler or stored on the task, and the run would go
    on (CPython 3.12, asyncio/events.py ``Handle._run`` and asyncio/tasks.py ``Task.__step``). The driver and
    ``sglbench_compat.generate_batch`` let both pass. SGLang makes uvloop the event loop policy when its engine
    module is imported (srt/entrypoints/engine.py); uvloop's source was not read. The launch of 2026-11-16 with
    a SIGTERM in the sweep recorded the stop, but not whether the signal arrived inside an engine call, so that
    uvloop's loop treats the exception as asyncio's does is still not established.

    How a stop arrives:

    - before the first request, and for SIGINT always: this exception, from the handler below;
    - after the first request, for SIGTERM: SGLang puts a handler of its own on the event loop
      (srt/managers/tokenizer_manager.py ``TokenizerManager.auto_create_handle_loop``). It only sets a flag,
      and ``sigterm_watchdog`` acts on it only when it finds no request in flight; it runs only while the
      engine's loop runs, which here is inside an engine call. So the launcher takes the signal back after
      every engine call (``_SignalStops.reclaim``), and the stop arrives as this exception again. If SGLang
      does reach its ``sys.exit(0)``, that leaves the engine call as a plain ``SystemExit``. A SIGTERM during
      the very first engine call stays SGLang's. Run once on an engine, on 2026-11-16 with SGLang 0.5.22: a
      SIGTERM sent in the sweep, after the first request, ended the run as ``stopped: signal SIGTERM`` with
      exit code 65, and SGLang's own handler logged nothing. The first-call case and SGLang's ``sys.exit(0)``
      were read and not run;
    - a SIGTERM that SGLang's handler took during an engine call raises nothing. The driver asks after every
      engine call whether SGLang set its flag (``_EngineAdapter.stop_requested``) and then sends nothing
      more.

    Each is recorded as the failure ``stopped``, with what stopped the run as its detail.
    """

    def __init__(self, what: str) -> None:
        super().__init__(what)
        self.what = what


class _SignalStops:
    """The launcher's handling of SIGTERM and SIGINT.

    While armed, the first signal raises ``_StopRequested`` once; the handler disarms itself before it raises,
    so the code that handles the stop is not interrupted a second time. While disarmed, a signal is only
    noted in ``late``. ``ignore`` ends both: from the start of the final write a signal changes nothing.
    """

    def __init__(self) -> None:
        self._armed = False
        # The signal the handler raised a stop for, or None. It is kept because a stop can be lost on its way:
        # Python drops what a destructor raises, and library code may catch every exception.
        self.raised: str | None = None
        self.late: list[str] = []
        # One bound method object, kept so that ``signal.getsignal`` can be compared with it.
        self._handler = self._on_signal

    def install(self) -> None:
        self._armed = True
        for signum in _STOP_SIGNALS:
            signal.signal(signum, self._handler)

    def _on_signal(self, signum: int, _frame: object) -> None:
        name = signal.Signals(signum).name
        if self._armed:
            self._armed = False
            self.raised = name
            raise _StopRequested(f"signal {name}")
        self.late.append(name)

    def disarm(self) -> None:
        self._armed = False

    def reclaim(self) -> None:
        """Put the launcher's handler back on a signal that SGLang has taken over, while the handler is armed.

        SGLang's own SIGTERM handling does not stop a benchmark run: ``TokenizerManager.sigterm_watchdog``
        (srt/managers/tokenizer_manager.py) waits until no request is in flight, and it runs only while the
        engine's event loop runs, which here is inside an engine call, after ``generate_request`` has
        registered the requests of that call (``_init_req_state``). That was read in the source. What this
        method does was run once on an engine; see ``_StopRequested``.
        """
        if not self._armed:
            return
        for signum in _STOP_SIGNALS:
            if signal.getsignal(signum) is not self._handler:
                signal.signal(signum, self._handler)

    def ignore(self) -> None:
        """Ignore SIGTERM and SIGINT from now on, where the handler is still the launcher's.

        A handler that SGLang has put in the place of the launcher's is left alone: it does nothing while its
        event loop does not run.
        """
        for signum in _STOP_SIGNALS:
            if signal.getsignal(signum) is self._handler:
                signal.signal(signum, signal.SIG_IGN)


def _stop_text(error: BaseException) -> str:
    """What stopped the run, for an exception that is not an ``Exception``."""
    if isinstance(error, SystemExit):
        return f"SystemExit({error.code!r})"
    text = _one_line(error)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


# ---------------------------------------------------------------------------------------------------------------
# The command line and the request
# ---------------------------------------------------------------------------------------------------------------


# Why a launch that is refused before the request is known leaves no result file.
_NO_FILE_WITHOUT_REQUEST = "no result file was written: only a request that was read names the output path"
# Why a launch whose input file has the name of a result file leaves every file as it was.
_NO_FILE_OVER_AN_INPUT = "no result file was written or deleted: one of them is an input file of the run"
# Why a launch for a request that names another backend leaves every file as it was. The validator holds the
# backend of a result to the one its request names (selfbench_contract.py ``validate_result``, at
# ``producer.backend``), so not even a failed result of this launcher could be written for such a request.
_NO_FILE_FOR_ANOTHER_BACKEND = (
    "no result file was written or deleted: a result of this launcher is one of SGLang, "
    "which is not the backend of the request"
)


# Why a launch whose request names the dataset by an address that could carry a secret leaves every file as
# it was: not even a failed result could say so without the address.
_NO_FILE_WITH_THE_ADDRESS = (
    "no result file was written or deleted: every result holds the request it answers, "
    "and the address would stand in it in clear"
)
# What the launcher says of such an address, by its form (sglbench_rules.py ``dataset_address_secret``).
_ADDRESS_FORMS = {
    rules.ADDRESS_AFTER_WHITE_SPACE: "starts with white space, behind which an address with a scheme would be "
    "read as a path",
    rules.ADDRESS_WITH_QUERY: "carries a query string",
    rules.ADDRESS_WITH_USER: "carries user information before the host",
}


class _Refused(Exception):
    """The launch is refused before any file is written or deleted.

    ``reason`` is what is refused and ``note`` why no result file says so. The launcher prints both and ends
    with the exit code of a rejection.
    """

    def __init__(self, reason: str, note: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.note = note


def _read_command_line(argv: list[str]) -> tuple[str, list[str]]:
    """The path of the request file and SGLang's arguments, from a command line of the form ``USAGE`` gives.

    Everything after the separator is SGLang's and is not looked at here. It may be empty: SGLang's parser
    then says what it misses, and that is written as a failed result. In front of the separator stands the
    request and nothing else. The launcher has no other flag, and a word it does not know is not passed on
    to SGLang as if it had been meant for the engine.
    """
    if len(argv) < 3 or argv[0] != REQUEST_FLAG or not argv[1] or argv[2] != ARGUMENT_SEPARATOR:
        raise _Refused(f"the command line is not the launcher's; {USAGE}", _NO_FILE_WITHOUT_REQUEST)
    return argv[1], list(argv[3:])


def _read_request(path: str) -> dict:
    """Read the request file: ``{"document", "request", "sha256"}`` of selfbench_contract.py ``load_request``.

    ``document`` is the JSON as it was read, which every result echoes; ``request`` is the document with its
    defaults; ``sha256`` is the digest of the bytes of the file. A file that cannot be read and a document
    the reader refuses end the launch: an unknown key, a missing field, a value of another type, and a
    ``run.output_path`` that names no file among them. Without a request the launcher knows no output path,
    so no file could carry the failure.
    """
    try:
        return contract.load_request(path)
    except OSError as error:
        reason = f"the request file {path!r} cannot be read: {_described(error)}"
        raise _Refused(reason, _NO_FILE_WITHOUT_REQUEST) from error
    except ValueError as error:
        reason = f"the request file {path!r} is refused: {_one_line(error)}"
        raise _Refused(reason, _NO_FILE_WITHOUT_REQUEST) from error


def _result_paths(output_path: str) -> tuple[str, str]:
    """The file of attention-DP rank 0 and the merged file. Raises for a path that names none."""
    rank_path = artifact.rank_output_path(output_path, 0)
    return rank_path, artifact.merged_output_path(rank_path)


def _rank_file_frame(output_path: str) -> tuple[str, str]:
    """``(head, tail)``: the file of an attention-DP rank ``r`` above 0 is named ``<head><r><tail>``.

    Both parts are read off the names sglbench_artifact.py gives ranks 1 and 2, so that the rule for the name
    of a rank file stays in that module alone. The two names differ in the rank only: what they share in
    front of it is the head, and what follows it is the tail.
    """
    first, second = (os.path.basename(artifact.rank_output_path(output_path, rank)) for rank in (1, 2))
    head = os.path.commonprefix([first, second])
    return head, first[len(head) + 1 :]


def _is_rank_file_name(name: str, head: str, tail: str) -> bool:
    """Whether ``name`` is the canonical filename of some rank above 0 (no leading zeroes)."""
    digits = name[len(head) : len(name) - len(tail)]
    return name.startswith(head) and name.endswith(tail) and digits.isascii() and digits.isdigit() and digits[0] != "0"


def _is_result_file(output_path: str, path: str) -> bool:
    """Whether ``path`` is a result file of a run with this output path: a rank file of any rank or the merged file.

    An earlier run in the same directory may have had more attention-DP ranks than the request of this run
    names, and its files are deleted too (``_old_outputs``), so every name of the form of a rank file counts,
    whatever its rank.
    """
    if any(_same_file(path, own) for own in _result_paths(output_path)):
        return True
    # The two directories are compared as the places they are, not as they are spelt: under a link to the
    # results directory the name of a rank file is that rank file. The name is the writer's, so the file of
    # a rank need not exist yet.
    beside = _same_file(os.path.dirname(path) or os.curdir, os.path.dirname(output_path) or os.curdir)
    return beside and _is_rank_file_name(os.path.basename(path), *_rank_file_frame(output_path))


def _same_file(first: str, second: str) -> bool:
    """Whether two paths name one file: the file itself when both exist, else where the paths resolve to."""
    try:
        return os.path.samefile(first, second)
    except OSError:
        return os.path.realpath(first) == os.path.realpath(second)


def _inside(folder: str, path: str) -> bool:
    """Whether ``path`` is ``folder`` or lies below it, as the places the two resolve to."""
    folder, path = os.path.realpath(folder), os.path.realpath(path)
    try:
        return os.path.commonpath([folder, path]) == folder
    except ValueError:
        return False


def _input_files(request: dict, request_path: str, hf_home: str | None) -> list[tuple[str, str]]:
    """The input files of the run, each with what a message calls it: the request file and the dataset file.

    The dataset file is the one sglbench_content.py ``dataset_file`` gives for ``content.dataset`` of the
    request: the local file, or the place of a fetched one in the cache folder, where an earlier run may have
    left it and where a download would put it. Nothing is made, looked for or fetched. The file is listed
    whatever the content of the run turns out to be: that is known only once the model config was read.
    """
    dataset = request["content"]["dataset"]
    place = content.dataset_file(dataset["uri"], dataset["cache_dir"], hf_home)
    name = "the cached dataset file" if content.dataset_is_remote(dataset["uri"]) else "the dataset file"
    return [("the request file", request_path), (name, place)]


def _input_problem(request: dict, request_path: str, hf_home: str | None) -> str | None:
    """Why an input file of the run would be lost to its result files, or None.

    The launcher deletes the result files of an earlier run at its start and writes its own at its end, a
    failed one for a refused request too. An input file under one of those names, or a link to one, would be
    lost, so such a launch is refused before anything is deleted or written.
    """
    output_path = request["run"]["output_path"]
    try:
        result_files = _old_outputs(output_path)
    except OSError:
        result_files = list(_result_paths(output_path))
    for name, path in _input_files(request, request_path, hf_home):
        # The files that are there, and the names the writer will use: the file of a rank need not exist
        # yet, and a dataset that is fetched to such a name would be put where that rank's file goes.
        if _is_result_file(output_path, path) or any(_same_file(path, result) for result in result_files):
            return f"{name} {path!r} is one of the result files of the run"
    return None


def _backend_problem(request: dict, document: dict) -> str | None:
    """Why the request is not one for this launcher, or None: it names another backend than SGLang.

    The text is the contract's (selfbench_contract.py ``request_refusals``, which refuses such a request
    before it looks at any of its fields).
    """
    if request["target"]["backend"] == rules.BACKEND:
        return None
    return "; ".join(refusal["message"] for refusal in contract.request_refusals(rules.capabilities(), document))


def _dataset_address_problem(request: dict) -> str | None:
    """Why the address of the dataset is not taken, or None: it has a form that could carry a secret.

    The rule is the one the collector holds a campaign to (sglbench_rules.py ``dataset_address_secret``), so
    a request the collector wrote passes here. The text names the form and does not repeat the address.
    """
    form = rules.dataset_address_secret(request["content"]["dataset"]["uri"])
    if form is None:
        return None
    return (
        f"content.dataset.uri of the request {_ADDRESS_FORMS[form]}; put the file into the pod and give its "
        "path, or put it into the cache folder under its own name and give the address in a form without that"
    )


def _request_problem(request: dict, document: dict, request_path: str, hf_home: str | None) -> str | None:
    """Why the request cannot be run, or None. Such a request is answered with a failed result.

    - What SGLang's capability table refuses of it (selfbench_contract.py ``request_refusals`` with
      sglbench_rules.py ``capabilities``): the text of every refusal, in the order of the request's fields.
      The collector asks the same table when it plans a cell, so a request it wrote passes here.
    - A points manifest that the grid module cannot read, whose points are not the same for every request
      of a batch, or that holds no point for a phase of the request (sglbench_rules.py
      ``points_file_refusal``, through the table's rule for a points file). The collector holds the points
      file of a plan to the same rules (collector/fpm_forward/sglang_backend.py). They need no engine, so
      such a manifest is refused here and not when the grid is planned, after the engine was built. Whether
      a point fits the engine is decided there (sglbench_driver.py ``_build_grid``), which reads the manifest
      once more.
    - A dump of the resolved arguments that would take the place of a file of the run. The dump is written
      beside the result files under the name the contract gives it (``resolved_arguments_path``), before the
      dataset is read, so its name must be neither that of a result file nor that of an input file.
    """
    table = rules.capabilities()
    refusals = contract.request_refusals(table, document)
    if refusals:
        return "; ".join(refusal["message"] for refusal in refusals)
    workload = request["workload"]
    if workload["points"]["manifest"] is not None:
        found = rules.points_file_refusal(workload["points"]["manifest"], workload["phases"])
        refusal = contract.capability_refusal(table, rules.FEATURE_POINTS_FILE, found)
        if refusal is not None:
            return refusal
    output_path = request["run"]["output_path"]
    dump = contract.resolved_arguments_path(output_path)
    if _is_result_file(output_path, dump):
        return f"the dump of the resolved arguments {dump!r} would be one of the result files of the run"
    for name, path in _input_files(request, request_path, hf_home):
        if _same_file(path, dump):
            return f"the dump of the resolved arguments {dump!r} would replace {name} of the run"
    return None


# ---------------------------------------------------------------------------------------------------------------
# The rows of ``checks[]`` and the start-up checks on SGLang's environment variables
# ---------------------------------------------------------------------------------------------------------------


def _hold_rows(rows: list[dict], checks: list, reason: str, texts: list[str] | None = None) -> None:
    """Put ``rows`` into ``checks[]`` of the result, each once, and end the run when one of them failed.

    ``checks`` is the list the driver writes as the launcher's rows (sglbench_driver.py
    ``RunSettings.checks``). A row that is the same JSON as one the list holds is not added again: SGLang's
    variables are held twice, and most rows of the second time repeat the first. A row with the verdict
    ``fail`` ends the run with ``reason`` before the engine is built. The detail of that failure is
    ``texts`` joined, or without them the rule and the detail of every row that failed, as the driver words
    the rows it makes after the build (``BenchmarkRun._check_facts``). The result then holds the row: the
    contract validator accepts a row that failed in a result of these two reasons only, so nothing else is
    refused between the row and the end of the run.
    """
    for row in rows:
        text = json.dumps(row, sort_keys=True)
        if not any(json.dumps(held, sort_keys=True) == text for held in checks):
            checks.append(row)
    failed = [row for row in rows if row["verdict"] == contract.VERDICT_FAIL]
    if not failed:
        return
    if texts is None:
        texts = [
            f"{row['rule']}: {row.get('detail') or 'the resolved value is not the requested one'}" for row in failed
        ]
    raise _Failed(reason, "; ".join(texts))


def _hold_facts(document: dict, engine: dict, checks: list) -> None:
    """Hold a part of the ``engine`` block against the request, by the fact rules (sglbench_rules.py ``fact_checks``).

    ``engine`` holds only what is known by now, under the keys of the block: a rule gives its row when the
    key of its resolved value is there. A row that fails ends the run as ``resolved_facts_mismatch``. The
    driver makes the rows of the whole block once the recorder headers were read, and writes each row once.
    """
    _hold_rows(rules.fact_checks(document, engine), checks, driver.REASON_FACTS_MISMATCH)


# SGLang's variable that gives every scheduler process an input blocker.
# srt/managers/scheduler.py ``Scheduler.init_watch_dog_memory_saver_input_blocker`` reads it once, when the
# scheduler is built, and srt/managers/tokenizer_manager.py ``TokenizerManager._handle_batch_request`` reads
# it again in every batch call. Both read it with srt/utils/common.py ``get_bool_env_var``, which takes only
# true and 1 as true, in any letter case. The blocker asks all ranks in every scheduler step whether a release
# is due (srt/managers/scheduler_input_blocker.py ``SchedulerInputBlocker``).
ENV_INPUT_BLOCKER = rules.INPUT_BLOCKER_VARIABLE


def _check_sglang_environment(
    environ: Mapping[str, str], declared: Mapping[str, str], ranks: int, checks: list
) -> None:
    """Hold SGLang's variables in the live environment against the rules, and end the run on a harmful value.

    The rules are the rows of sglbench_rules.py ``ENGINE_VARIABLES``: the variables of SGLang that change
    admission, caching, the steps of a run or the time of a step, each with the values that do.
    ``engine_variable_checks`` gives one row of ``checks[]`` for every one of them that is set or that the
    request declares, with the live value, and the text of the refusal of a value that changes a run. Such a
    value ends the run as ``undeclared_engine_environment``, whether the request declares the variable or
    not. Every other value passes.

    Each variable is read in the scheduler processes, which inherit the launcher's environment, so the
    launcher can test them before it builds anything. The scheduler side of one of them is tested again from
    the recorder headers (``max_new_tokens_limit``, sglbench_driver.py).

    ``environ`` must be the live environment after SGLang was imported: the import rewrites variables under
    the legacy ``SGL_`` prefix (srt/environ.py ``_handle_deprecated_envs``). ``declared`` is
    ``engine.environment`` of the request. ``ranks`` is the number of attention-DP ranks the request names
    (``target.layout.dp``); SGLang's resolved number is held against it before the engine is built
    (``_check_layout``).

    How SGLang reads a variable (srt/environ.py): ``EnvBool.parse`` is true for true, 1, yes and y in any
    letter case, and any other value is false, either as one of SGLang's false words or because
    ``EnvField.get`` warns and takes the default, which is false for every flag here. ``EnvInt.parse`` is
    ``int(value)``; for a value that is not an integer ``EnvField.get`` warns and takes the default.

    Why a value of each variable changes a run of any number of ranks:

    - ``SGLANG_MAX_NEW_TOKENS_LIMIT``: srt/managers/scheduler.py ``Scheduler.__init__`` reads it and
      ``Scheduler.init_req_max_new_tokens`` applies it when it is above 0, with a warning and no error. A
      decode run asks for seven output tokens.
    - ``SGLANG_RADIX_FORCE_MISS``: srt/mem_cache/common.py ``match_kv_cache`` and
      srt/managers/schedule_policy.py ``SchedulePolicy._compute_prefix_matches`` turn every cache match into
      a miss.
    - ``SGLANG_TEST_RETRACT`` and ``SGLANG_TEST_SCRIPTED_RUNTIME`` (srt/managers/scheduler.py): the first
      forces retractions (``TEST_RETRACT``, used in ``Scheduler.update_running_batch``), the second installs
      a scripted test hook (``Scheduler.maybe_init_scripted_scheduler_hook``).
    - ``SGLANG_SCHEDULER_MAX_RECV_PER_POLL``: srt/managers/scheduler.py ``Scheduler.__init__`` reads it
      (``max_recv_per_poll``). At 0 or above it caps the messages taken in one poll
      (srt/managers/scheduler_components/request_receiver.py ``recv_limit_reached``); a negative value,
      SGLang's default, is no cap.
    - ``SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY``: srt/managers/scheduler.py
      ``Scheduler.event_loop_normal`` and ``Scheduler.event_loop_overlap`` read it at the end of every turn
      of the scheduler loop and, at any integer but 0, check the KV pools there
      (srt/managers/scheduler_components/invariant_checker.py
      ``SchedulerInvariantChecker.self_check_during_busy``). The check walks the requests that hold rows of
      the pool, logs every turn at a value above 1 and ends the scheduler process when it finds a leak. With
      overlap scheduling, which every run here has, the turn that launches a batch ends before the result of
      that batch is taken. So the check lies inside the time of every prefill batch, and between the outputs
      of two decode steps. SGLang's default is 0.

    The three variables whose meaning depends on the number of ranks are described at
    ``_check_dp_environment``.
    """
    found = rules.engine_variable_checks(environ, declared, ranks)
    _hold_rows(found["checks"], checks, driver.REASON_UNDECLARED_ENVIRONMENT, found["messages"])


def _check_dp_environment(environ: Mapping[str, str], declared: Mapping[str, str], ranks: int, checks: list) -> None:
    """Hold SGLang's variables once more, after resolution, which can set one of them itself.

    The rows and the refusals are those of ``_check_sglang_environment``; a row that repeats one of the first
    time is written once. Three of the variables mean something else with one attention-DP rank than with
    several, and are held by the number of ranks the request names:

    - One rank: ``ENV_INPUT_BLOCKER`` must not be on. Without DP attention the blocker would hold the
      requests of a call back for nothing and add its question to every scheduler step. The driver tests the
      scheduler side again from the recorder headers (``input_blocker``, sglbench_driver.py).
    - Several ranks: ``SGLANG_SCHEDULER_SKIP_ALL_GATHER`` and ``SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION``
      must not be on. Both are boolean variables of srt/environ.py ``Envs`` with the default false, and both
      change what the ranks do in a common scheduler step, which is what the driver holds the ranks against
      each other by (sglbench_driver.py ``BenchmarkRun._require_same_step``). The first makes a scheduler
      skip the exchange in which every rank tells the others what it runs in the step
      (srt/managers/scheduler_components/dp_attn.py ``should_skip_scheduler_all_gather``, used by
      ``prepare_mlp_sync_batch_raw``); SGLang sets it by itself for DWDP (srt/arg_groups/parallel_hook.py
      ``handle_dwdp``), which ``_RESOLVED_CHECKS`` refuses first. The second keeps a rank that decodes in
      its own mode while another rank extends (``SchedulerDPAttnAdapter.maybe_convert_decode_to_extend``
      returns at once), and has the token counts of a step adjusted afterwards by a plan of its own (the
      comment in ``_update_gather_batch``). It is named for speculative decoding, which is refused as well,
      but the first effect does not ask for it. Read in the source at both tags; neither was set in any run.
      ``ENV_INPUT_BLOCKER`` is not refused then, whatever it holds: the launcher sets it to the value the
      request declares before the engine is built (``_switch_on_input_blocker``).
    """
    _check_sglang_environment(environ, declared, ranks, checks)


# ---------------------------------------------------------------------------------------------------------------
# Start-up checks on SGLang's resolved arguments
# ---------------------------------------------------------------------------------------------------------------


def _only(*allowed: object) -> Callable[[object], bool]:
    """A test that accepts exactly the given values, each with its own type (``True`` is not ``1``)."""

    def accepts(value: object) -> bool:
        return any(type(value) is type(item) and value == item for item in allowed)

    return accepts


def _int_at_most(limit: int) -> Callable[[object], bool]:
    def accepts(value: object) -> bool:
        return type(value) is int and value <= limit

    return accepts


def _positive_int(value: object) -> bool:
    """A test that accepts an int of at least 1 (``True`` is not ``1``)."""
    return type(value) is int and value >= 1


# The resolved fields of the expert layers that are written as ``engine.native.moe`` of the result of a model
# with expert layers. ``moe_runner_backend`` is recorded and refuses nothing: which kernels run the expert
# layers is a serving choice (srt/arg_groups/fields/exec_.py ``ExecMoe``).
_MOE_RECORDED_FIELDS = ("ep_size", "moe_a2a_backend", "moe_runner_backend", "moe_dense_tp_size", "enable_eplb")

_CACHE_TIER_TEXT = "only the built-in in-GPU radix cache is supported ({name}={v})"
_ELASTIC_EP_TEXT = "elastic EP is not supported ({name}={v})"
_DISAGGREGATION_TEXT = "disaggregated serving is not supported ({name}={v})"
_POLICY_TEXT = "schedule policy must be fcfs without priority scheduling ({name}={v})"

# What the launcher refuses before it builds the engine: (field, the test a value must pass, the refusal).
# Every field is read from the resolved view of SGLang's arguments, which holds what SGLang decided and not
# only what the operator typed (sglbench_compat.py, ``resolve``). All fields exist under these names, with the
# defaults that pass, at both tags; a field that is missing is an error, never a pass. The feasibility rules
# of sglbench_grid.py and the batch checks of sglbench_driver.py assume every one of these settings.
_RESOLVED_CHECKS: tuple[tuple[str, Callable[[object], bool], str], ...] = (
    # srt/arg_groups/fields/parallel.py ``Parallel``. On a node rank above 0 the engine has no tokenizer
    # manager (srt/entrypoints/engine.py ``Engine._launch_subprocesses``).
    ("nnodes", _only(1), "more than one node is not supported ({name}={v})"),
    ("node_rank", _only(0), "more than one node is not supported ({name}={v})"),
    # ``Parallel``. The deprecated --enable-dp-attention is resolved into this field
    # (srt/arg_groups/parallel_hook.py ``handle_deprecated_dp_attention``). SGLang's own test,
    # srt/runtime_context.py ``attn_dp_enabled_of``, is ``attn_dp_size > 1 or ep_join_mode == "scale"``; the
    # second half is refused with elastic EP below. Only the type is tested here. Which layout a size above
    # 1 is admitted for is tested once the model config was read (``_check_dp_attention``).
    ("attn_dp_size", _positive_int, "attn_dp_size must be a positive int (got {v})"),
    # ``Parallel``. Replicas are whole copies of the model behind a controller that hands out the requests
    # of a batch one by one (srt/managers/data_parallel_controller.py
    # ``DataParallelController.dispatch_batch_generate``). SGLang itself refuses them together with DP
    # attention (srt/arg_groups/parallel_hook.py ``handle_data_parallelism``).
    ("dp_size", _only(1), "data-parallel replicas are not supported ({name}={v})"),
    # ``Parallel``. Pipeline parallelism runs another event loop (srt/managers/scheduler.py
    # ``_dispatch_event_loop_once``).
    ("pp_size", _only(1), "pipeline parallelism is not supported ({name}={v})"),
    # ``Parallel``. A prompt is then split over ranks, which the feasibility rules do not model.
    ("attn_cp_size", _only(1), "attention context parallelism is not supported ({name}={v})"),
    ("enable_prefill_cp", _only(False), "attention context parallelism is not supported ({name}={v})"),
    # ``Parallel``. The prefix cache then works in pages of page_size * dcp_size while the scheduler reports
    # the base page size (srt/mem_cache/kv_cache_builder.py ``build_kv_cache``).
    (
        "dcp_size",
        _only(1),
        "decode context parallelism is not supported ({name}={v}); it changes the cache page size",
    ),
    # ``Parallel``. DWDP forces DP attention on and CUDA graphs off (srt/arg_groups/parallel_hook.py
    # ``handle_dwdp``).
    ("dwdp_size", _int_at_most(1), "DWDP is not supported ({name}={v})"),
    # srt/arg_groups/fields/exec_.py ``ExecMoe`` and ``Parallel`` (``max_ep_size``). SGLang tests the backend
    # with ``is not None`` (srt/arg_groups/parallel_hook.py ``handle_elastic_ep``), so the text "none" counts
    # as set there and is refused here.
    ("elastic_ep_backend", _only(None), _ELASTIC_EP_TEXT),
    ("ep_join_mode", _only(None), _ELASTIC_EP_TEXT),
    ("max_ep_size", _only(None), _ELASTIC_EP_TEXT),
    ("enable_elastic_expert_backup", _only(False), _ELASTIC_EP_TEXT),
    # ``ExecMoe``. With any other backend SGLang sends a token to the one rank that holds its expert, and
    # resolution makes ``ep_size`` the TP size by itself (srt/arg_groups/overrides.py ``_a2a_ep_size``); three
    # of those backends also need DP attention (srt/arg_groups/moe_hook.py ``handle_a2a_moe``). The one
    # exception is "ascend_tp", which ``handle_a2a_moe`` resolves to "none" and which so passes here. With "none"
    # every EP rank runs the expert layers over the same tokens and the partial outputs are summed (the
    # comment in srt/arg_groups/parallel_hook.py ``handle_eplb_and_dispatch``).
    ("moe_a2a_backend", _only("none"), "only the MoE all-to-all backend none is supported ({name}={v})"),
    # ``Parallel``. Set, it gives the dense MLP layers a TP size of their own, and the scheduler then gathers
    # and synchronises across ranks (srt/utils/common.py ``require_attn_tp_gather`` and ``require_mlp_sync``).
    ("moe_dense_tp_size", _only(None), "moe_dense_tp_size must not be set (got {v})"),
    # ``Parallel``. SGLang derives the widths of the expert layers from three sizes,
    # ``moe_tp_size = tp_size // ep_size // moe_dp_size`` (srt/runtime_context.py ``derive_parallel_widths``),
    # and the result records the first two. Above 1, a run with ``ep_size`` 1 would give a TP rank a wider
    # slice of every expert than its TP size says, under the record of the pure TP layout. SGLang's resolution
    # refuses such a value with an assert while ``attn_cp_size`` is 1 (srt/arg_groups/parallel_hook.py
    # ``handle_context_parallelism``). An assert is gone when Python runs with ``-O``; this test is not.
    ("moe_dp_size", _only(1), "moe_dp_size must be 1 (got {v})"),
    # ``ExecMoe``. EPLB places the experts on the ranks anew every ``eplb_rebalance_num_iterations``
    # iterations (the help text of that field), and redundant experts add copies of experts to the ranks
    # (srt/eplb/expert_location.py ``ExpertLocationMetadata._init_common``). Where an expert runs would then
    # depend on the requests that came before.
    ("enable_eplb", _only(False), "EPLB is not supported ({name}={v})"),
    ("ep_num_redundant_experts", _only(0), "redundant experts are not supported ({name}={v})"),
    # srt/arg_groups/fields/spec.py ``Spec`` and srt/arg_groups/fields/disagg.py ``Disagg``. A speculative
    # step commits several tokens and runs draft batches.
    ("speculative_algorithm", _only(None), "speculative decoding is not supported ({name}={v})"),
    ("decoupled_spec_role", _only("null"), "speculative decoding is not supported ({name}={v})"),
    # ``Disagg``. Each of the three runs another event loop (srt/managers/scheduler.py
    # ``_dispatch_event_loop_once``).
    ("disaggregation_mode", _only("null"), _DISAGGREGATION_TEXT),
    ("enable_pdmux", _only(False), _DISAGGREGATION_TEXT),
    ("enable_pd_role_switch", _only(False), _DISAGGREGATION_TEXT),
    # srt/arg_groups/fields/exec_.py ``ExecDllm``. Batches are then formed by another function
    # (srt/managers/scheduler.py ``Scheduler.get_next_batch_to_run``).
    ("dllm_algorithm", _only(None), "diffusion models are not supported ({name}={v})"),
    # srt/arg_groups/fields/serving.py ``Serving``. With more workers the engine talks to a router and not
    # to the tokenizer manager (srt/entrypoints/engine.py ``Engine.__init__``).
    ("tokenizer_worker_num", _only(1), "more than one tokenizer worker is not supported ({name}={v})"),
    # ``Serving``. The token range of the prompts comes from the tokenizer.
    ("skip_tokenizer_init", _only(False), "--skip-tokenizer-init is not supported; the benchmark needs the tokenizer"),
    # srt/arg_groups/fields/memory.py ``Memory``. SGLang switches the cache off by itself for some models.
    # The scheduler's own value is tested again from the recorder headers. ``_check_kv_cache`` holds the same
    # field against ``engine.prefix_cache`` of the request before this list is gone through, so for a request
    # that asks for the prefix cache a value of true has ended the run by then, with the same sentence
    # (sglbench_rules.py ``prefix_cache_check``).
    (
        "disable_radix_cache",
        _only(False),
        "the radix cache is off ({name}={v}); SGLang may have disabled it for this model",
    ),
    # ``Memory``. enable_hierarchical_cache, enable_session_radix_cache and radix_cache_backend pick the
    # cache tree in srt/mem_cache/registry.py ``create_tree_cache``; enable_lmcache, enable_flexkv and
    # enable_unified_cache_external_linker pick it in ``default_radix_cache_factory`` of the same file.
    # hicache_storage_backend adds a storage tier outside the GPU, and enable_hisparse changes how a request
    # passes from prefill to decode (srt/managers/scheduler.py ``Scheduler.get_next_batch_to_run``). Each
    # changes admission or the cached counts.
    ("enable_hierarchical_cache", _only(False), _CACHE_TIER_TEXT),
    ("enable_lmcache", _only(False), _CACHE_TIER_TEXT),
    ("enable_flexkv", _only(False), _CACHE_TIER_TEXT),
    ("enable_unified_cache_external_linker", _only(False), _CACHE_TIER_TEXT),
    ("enable_session_radix_cache", _only(False), _CACHE_TIER_TEXT),
    ("enable_hisparse", _only(False), _CACHE_TIER_TEXT),
    ("radix_cache_backend", _only(None), _CACHE_TIER_TEXT),
    ("hicache_storage_backend", _only(None), _CACHE_TIER_TEXT),
    # srt/arg_groups/fields/schedule.py ``Schedule``. Running decode rows would be merged into the extend
    # batch (srt/managers/scheduler.py ``Scheduler.init_chunked_prefill``, ``is_mixed_chunk``).
    ("enable_mixed_chunk", _only(False), "--enable-mixed-chunk is not supported"),
    # ``Schedule``. Above 1 the scheduler skips receive steps
    # (srt/managers/scheduler_components/recv_skipper.py ``SchedulerRecvSkipper.maybe_create``).
    ("scheduler_recv_interval", _int_at_most(1), "scheduler_recv_interval must be 1 (got {v})"),
    # ``Schedule``. Every other policy reorders the waiting queue (srt/managers/schedule_policy.py
    # ``SchedulePolicy.calc_priority``), and priority scheduling sorts it and opens the preemption path.
    ("schedule_policy", _only("fcfs"), _POLICY_TEXT),
    ("enable_priority_scheduling", _only(False), _POLICY_TEXT),
    # ``Schedule``. Resolution turns None into 0. Above 0 no prefill is admitted for that many rounds after
    # an extend batch (srt/managers/scheduler.py ``Scheduler._should_defer_prefill``).
    (
        "prefill_decode_interval",
        _only(None, 0),
        "prefill_decode_interval must be 0 (got {v}); SGLang sets 22 for some Qwen3-VL setups",
    ),
    # ``Parallel``. It caps running plus new requests per step (srt/managers/scheduler.py
    # ``Scheduler.get_num_allocatable_reqs``). Unset, the scheduler fills in the running cap, which is what
    # the grid uses.
    ("pp_max_micro_batch_size", _only(None), "pp_max_micro_batch_size must not be set (got {v})"),
    # ``Schedule``. Prefill is held back while requests run (srt/managers/min_free_slots_delayer.py
    # ``resolve_min_free_slots``). The scheduler's own value is tested again from the recorder headers.
    ("min_free_slots_delay", _only(None), "min_free_slots_delay must not be set (got {v})"),
    # ``Schedule``. SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE switches it on in resolution; the scheduler then
    # builds a delayer that can veto admission (srt/managers/scheduler.py ``Scheduler.init_schedule_policy``).
    (
        "enable_prefill_delayer",
        _only(False),
        "the prefill delayer is not supported (also check SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE)",
    ),
    # ``Parallel``. Sharding reserves scratch pages for a request in admission
    # (srt/managers/schedule_policy.py ``PrefillAdder._kv_shard_reserve_scratch``).
    ("enable_kv_cache_sharding", _only(False), "KV cache sharding is not supported"),
    # ``Serving``. The first is forced by STREAMING_FLAG; this checks that SGLang took it. With a stream
    # interval of 1 the scheduler sends the output of a request after every step
    # (srt/managers/scheduler_components/output_streamer.py ``_GenerationStreamAccumulator.accept``), which is
    # the step that is timed.
    (
        "incremental_streaming_output",
        _only(True),
        "incremental_streaming_output must be on (got {v}); the launcher passes " + STREAMING_FLAG,
    ),
    ("stream_interval", _only(1), "stream_interval must be 1 (got {v})"),
    # ``Serving``. The tokenizer manager puts these settings under the sampling settings of every request
    # (srt/managers/tokenizer_manager.py ``TokenizerManager._create_tokenized_object``), and a request's own
    # ``stream_interval`` decides over the server's (``_GenerationStreamAccumulator.accept``).
    (
        "preferred_sampling_params",
        _only(None),
        "--preferred-sampling-params is not supported ({name}={v}); it adds sampling settings to every request",
    ),
)

# A field that only one of the two tested releases has, and the value written when the release has none. It
# is recorded in ``engine.native`` of the result and refuses nothing. ``enable_nvidia_megakernel``: v0.5.23 only
# (srt/arg_groups/fields/exec_.py ``ExecKernel``); it changes the kernels of a decode step, which is a serving
# choice. The resolved view raises ``AttributeError`` for a name that is not a field
# (srt/arg_groups/model_override_base.py ``ResolvingConfig.__getattr__``), so the default is taken at v0.5.22.
_ONE_RELEASE_FIELDS = (("enable_nvidia_megakernel", None),)


def _resolved(view: object, name: str) -> object:
    """One resolved field. A field SGLang does not have is an error that names it."""
    try:
        return getattr(view, name)
    except AttributeError as error:
        raise AttributeError(
            f"SGLang's resolved arguments have no field {name!r}; the start-up check that reads it cannot run"
        ) from error


def _check_resolved(view: object) -> None:
    """Refuse the first setting of ``_RESOLVED_CHECKS`` that does not pass."""
    for name, accepts, text in _RESOLVED_CHECKS:
        value = _resolved(view, name)
        if not accepts(value):
            raise _rejected(text.format(name=name, v=_shown(value)))


def _engine_refused(doing: str, error: BaseException) -> _Failed:
    """SGLang refused the setup while ``doing``: the failure ``engine_refused``, with SGLang's own text.

    The text of the exception is kept as SGLang wrote it and becomes ``error.engine_message`` of the result;
    an exception without a text gives the name of its class.
    """
    message = str(error).strip() or type(error).__name__
    return _Failed(driver.REASON_ENGINE_REFUSED, f"SGLang raised {type(error).__name__} while {doing}", message)


def _sglang_call(doing: str, call: Callable, *args: object):
    """Run one SGLang step; what SGLang raises to refuse a setup ends the run as ``engine_refused``."""
    try:
        return call(*args)
    except _SGLANG_REFUSALS as error:
        raise _engine_refused(doing, error) from error


class _StderrCopy:
    """Standard error for the time of SGLang's argument parse: every write goes on to the stream it stands for,
    and the first ``PARSER_MESSAGE_CHARACTERS`` characters are kept.

    SGLang's parser also sets up logging again (sglbench_compat.py ``parse_server_args``), and the handler it
    makes keeps the stream that was standard error at that moment, which is this object. So the object goes
    on passing writes through after the parse, when ``close`` has ended the keeping. A write the stream
    refuses is dropped and noted in ``failed``; it raises nothing, as ``_say`` raises nothing.
    """

    def __init__(self, stream: object) -> None:
        self._stream = stream
        self._kept: list[str] = []
        self._room = PARSER_MESSAGE_CHARACTERS
        self.failed = False

    def write(self, text: str) -> int:
        if self._room > 0:
            piece = text[: self._room]
            self._kept.append(piece)
            self._room -= len(piece)
        try:
            self._stream.write(text)
        except Exception:
            self.failed = True
        return len(text)

    def flush(self) -> None:
        try:
            self._stream.flush()
        except Exception:
            self.failed = True

    def close(self) -> str:
        """End the keeping and return what was kept, without the white space around it."""
        self._room = 0
        return "".join(self._kept).strip()

    def __getattr__(self, name: str) -> object:
        # Whatever else is asked of standard error (its encoding, whether it is a terminal) is the stream's.
        return getattr(self._stream, name)


# ``error.engine_message`` for an exit of SGLang's parser that wrote nothing to standard error.
_PARSER_SILENT_TEXT = "SGLang's argument parser ended the process and wrote no message to standard error"


def _parse_sglang_arguments(sglang_argv: list[str]) -> object:
    """SGLang's record of its arguments. An exit of SGLang's parser ends the run as ``engine_refused``.

    SGLang's parser ends the process for an unknown flag or a missing model path, after it has printed its
    usage and its message on standard error (``argparse``, which looks the stream up when it prints). For
    the time of the parse standard error is a ``_StderrCopy``, so the message still stands in the log of the
    pod and is also SGLang's text in the result (``error.engine_message``). A parser that exits without a
    word leaves ``_PARSER_SILENT_TEXT`` there. The run exists by now, so the exit is written as a failed
    result like every other refusal.
    """
    real = sys.stderr
    copy = _StderrCopy(real)
    sys.stderr = copy
    try:
        return _sglang_call("parsing its arguments", compat.parse_server_args, sglang_argv)
    except _StopRequested:
        raise
    except SystemExit as error:
        message = copy.close() or _PARSER_SILENT_TEXT
        detail = f"SGLang's argument parser exited with status {error.code!r}"
        raise _Failed(driver.REASON_ENGINE_REFUSED, detail, message) from error
    finally:
        copy.close()
        if sys.stderr is copy:
            sys.stderr = real
        if copy.failed:
            # The stream took no write during the parse: the launcher's own lines go the way ``_say`` takes.
            _give_up_stderr()


def _check_expert_parallel(view: object, experts: dict) -> None:
    """Refuse an expert-parallel size the benchmark does not cover.

    srt/arg_groups/fields/parallel.py ``Parallel``: ``ep_size`` is 1 unless the operator sets it. SGLang
    derives the widths of the expert layers from it, ``moe_tp_size = tp_size // ep_size // moe_dp_size``
    (srt/runtime_context.py ``derive_parallel_widths``). At 1 every TP rank holds a slice of every expert; at
    the TP size every rank holds whole experts, its share of them
    (srt/layers/moe/fused_moe_triton/layer.py ``FusedMoE.__init__``). Both keep one scheduler process for each
    TP rank (srt/entrypoints/engine.py ``Engine._launch_scheduler_processes``), which is the number the driver
    waits for. A size between the two mixes the layouts, and AISim plans no cell for it. A model without
    expert layers has nothing the flag could spread, so any size but 1 is a mistake in its command.

    Both statements above need ``moe_dp_size`` (``Parallel``) to be 1, which ``_RESOLVED_CHECKS`` has tested by
    now. An ``ep_size`` of 1 at a TP size above 1 is the pure TP cell of a model with expert layers, and an
    ``ep_size`` equal to the TP size is its TEP cell. This function is not told which of the two the cell is:
    the fact row of the layout holds the resolved size against the layout of the request
    (sglbench_rules.py ``layout_check``).
    """
    ep_size, tp_size = _resolved(view, "ep_size"), _resolved(view, "tp_size")
    if _only(1)(ep_size):
        return
    if not experts:
        raise _rejected(f"expert parallelism needs a model with expert layers (ep_size={_shown(ep_size)})")
    if type(ep_size) is not int or type(tp_size) is not int or ep_size != tp_size:
        raise _rejected(f"ep_size must be 1 or the TP size (ep_size={_shown(ep_size)}, tp_size={_shown(tp_size)})")


# The start of the refusal of a DP-attention layout the benchmark does not cover.
_DEP_ONLY_TEXT = (
    "attn_dp_size={v} is supported only as the DEP layout of a model with expert layers "
    "(tp_size == attn_dp_size and ep_size == tp_size)"
)


def _check_dp_attention(view: object, experts: dict) -> None:
    """Refuse DP attention in any layout but the one the benchmark covers, and three settings inside it.

    SGLang's ``attn_dp_size`` is the number of attention-DP ranks: data-parallel attention groups inside the
    TP group, each with a scheduler of its own, while the feed-forward layers stay tensor parallel (the help
    text of the field, srt/arg_groups/fields/parallel.py ``Parallel``). With a size of 1 there is no such
    layout and nothing is tested here.

    Above 1 the one layout that is admitted is the one AISim plans as ``dep`` for a model with expert layers:

    - the model has expert layers;
    - ``tp_size == attn_dp_size``. SGLang's ``tp_size`` counts the scheduler processes of all ranks together,
      and a rank has ``tp_size // attn_dp_size`` of them (srt/runtime_context.py ``derive_attn_tp_size``,
      with ``attn_cp_size`` 1, which ``_RESOLVED_CHECKS`` requires). So each rank is then one scheduler
      process, with attention-TP rank 0 (``derive_attention_ranks``), and that process receives the requests
      of its rank (srt/managers/scheduler.py ``Scheduler.init_ipc_channels``). A rank of several processes,
      attention TP inside a DP rank, is not built: the driver takes every scheduler process for the leader
      of a rank (sglbench_driver.py ``BenchmarkRun._check_headers``);
    - ``ep_size == tp_size``: every rank holds its share of whole experts (``_check_expert_parallel``).

    ``dp_size`` must be 1 as well, which ``_RESOLVED_CHECKS`` has tested by now. The refusal names every one
    of the three that failed.

    Inside that layout three more settings are tested:

    - ``load_balance_method`` must have resolved to ``round_robin``. The DP controller then gives every
      request that names no rank to the next rank in turn (srt/managers/data_parallel_controller.py
      ``DataParallelController.__init__`` and ``round_robin_scheduler``), which is what places the requests
      of a balanced call (sglbench_driver.py ``BenchmarkRun._stage``). ``auto``, the default, resolves to it
      outside disaggregated serving (srt/arg_groups/serving_hook.py ``handle_load_balance_method``); the
      other methods place a request by the load of the ranks or by a field of the request. The turn of a
      request also depends on every request before it, so the launcher sends none of its own: the token
      range and the text pool come from the tokenizer alone, and srt/entrypoints/engine.py holds no warm-up
      request (the first call of every engine was placed from rank 0 on in the runs of 2026-11-18);
    - ``enable_dp_lm_head`` must be False, its default (``Parallel``; srt/arg_groups/overrides.py
      ``_data_parallelism_defaults`` forces False only with one rank). On, the output head is split inside
      each rank and the gather across the ranks is left out (the help text of the field). The benchmark
      covers the default only, and no cell is planned with the field on;
    - ``enable_tokenizer_batch_encode`` must be False, its default (srt/arg_groups/fields/serving.py
      ``Serving``). On, the tokenizer manager sends a list call as ONE batch message under DP attention too
      (srt/managers/tokenizer_manager.py ``TokenizerManager._should_use_batch_tokenization`` and
      ``_send_batch_request``), and that branch of ``TokenizerManager._handle_batch_request`` lies outside
      the region in which SGLang puts its block and unblock messages around the requests of a call
      (srt/managers/scheduler_input_blocker.py ``input_blocker_guard_region``). The DP controller still
      deals the requests of the message to the ranks in turn
      (``DataParallelController.dispatch_batch_generate``), but nothing holds them back: a rank can form a
      batch from the requests it has got while the others are still on their way, and the ranks are not
      released together. The driver would find such a call out of step (sglbench_driver.py
      ``BenchmarkRun._require_same_step``); here the setup is refused by name before the model is loaded.
      AISim's collector does not write the flag.

    ``enable_dp_attention_local_control_broadcast`` is not tested: either value is accepted and recorded
    (``_switch_on_input_blocker``).

    Read in the source at both tags. In the runs of 2026-11-18 (module docstring) this function admitted
    the cells' ``--tp-size 2 --ep-size 2 --attn-dp-size 2`` with SGLang 0.5.22 and 0.5.23, and both
    scheduler processes were leaders of their rank. The spike of that day printed what SGLang resolves
    that command to: ``attn_dp_size`` 2, ``dp_size`` 1, ``ep_size`` 2, ``load_balance_method``
    ``round_robin`` and ``enable_dp_lm_head`` False. No refusal of this function was run on an engine, and
    the test of ``enable_tokenizer_batch_encode`` was added after those runs.
    """
    size = _resolved(view, "attn_dp_size")
    if _only(1)(size):
        return
    tp_size, ep_size = _resolved(view, "tp_size"), _resolved(view, "ep_size")
    problems = []
    if not experts:
        problems.append("the model has no expert layers")
    if not _only(size)(tp_size):
        problems.append(f"tp_size={_shown(tp_size)}")
    if not _only(tp_size)(ep_size):
        problems.append(f"ep_size={_shown(ep_size)}")
    if problems:
        raise _rejected(f"{_DEP_ONLY_TEXT.format(v=_shown(size))}: {'; '.join(problems)}")
    method = _resolved(view, "load_balance_method")
    if not _only("round_robin")(method):
        raise _rejected(
            f"load_balance_method must be round_robin under DP attention (got {_shown(method)}); the requests "
            "of a call are placed on the ranks in turn"
        )
    lm_head = _resolved(view, "enable_dp_lm_head")
    if lm_head is not False:
        raise _rejected(f"enable_dp_lm_head is not supported (enable_dp_lm_head={_shown(lm_head)})")
    batch_encode = _resolved(view, "enable_tokenizer_batch_encode")
    if batch_encode is not False:
        raise _rejected(
            f"enable_tokenizer_batch_encode must be off under DP attention (got {_shown(batch_encode)}); SGLang "
            "then sends a call as one batch message outside its block region, so the ranks are not released "
            "together"
        )


def _hold_to_the_experts_of_the_pod(request: dict, experts: dict, field: str, value: object) -> None:
    """Ask one row of the capability table once more with the expert layers the pod found, and end the run
    as rejected when the row refuses ``value``.

    The request was held to the table with the expert layers it names itself (``_request_problem``). A row
    that depends on them decides again here, for a model whose expert layers only the pod finds. The text of
    the refusal is the row's, with the expert keys of the model config.
    """
    layout = request["target"]["layout"]
    facts = contract.capability_facts(
        ranks=layout["dp"],
        nodes=layout["nodes"],
        has_expert_layers=bool(experts),
        power_window=request["measurement"]["power_window_seconds"] is not None,
    )
    refusal = contract.capability_refusal(rules.capabilities(), field, value, facts)
    if refusal is not None:
        found = ", ".join(f"{key}={_shown(value)}" for key, value in experts.items())
        raise _rejected(f"{refusal} (the pod found {found} in the model config)" if found else refusal)


def _is_text_run(request: dict, experts: dict) -> bool:
    """Whether the prompts of this run are dataset text.

    ``content.source`` of the request says it, with the expert keys the pod found in the model config:

    - ``auto``: dataset text when the model has expert layers, because the routing of a token to its experts
      depends on the content, and seeded token ids for every other model;
    - ``seeded_token_ids``: seeded token ids. The capability table refuses the word for a model with expert
      layers (sglbench_rules.py, the row ``content.source``). The request was held to the table with the
      expert layers it names itself (``_request_problem``); here the row is asked once more with what the
      pod found, so the word is refused as well for a model whose expert layers only the pod finds;
    - ``dataset_text``: dataset text for any model, one without expert layers included.

    In a text run every prompt is text: seeds, shots, prompts without cached tokens, the self-test and the
    warm-up. In Dynamo's vLLM self-benchmark the content word changes the prefill prompts only, and the
    decode contexts are text whenever its warm-up passes its gate.
    """
    word = request["content"]["source"]
    if word == contract.AUTO:
        return bool(experts)
    _hold_to_the_experts_of_the_pod(request, experts, "content.source", word)
    return word == contract.CONTENT_DATASET_TEXT


def _check_kv_cache(view: object, document: dict, parts: dict, checks: list) -> None:
    """Hold the resolved KV-cache argument and the state of the prefix cache against the request.

    The resolved ``kv_cache_dtype`` is the argument after SGLang's own overrides, one of the choices of the
    field and ``auto`` unless the command or an override named another (srt/arg_groups/fields/model.py
    ``Model``; srt/arg_groups/overrides.py turns ``auto`` into ``fp8_e4m3`` for some architectures). It is
    written as ``engine.kv_cache.argument`` and held against the argument the KV-cache label of the request
    is sent as (sglbench_rules.py ``kv_argument_check``). It is not the dtype the engine stores. With
    ``auto`` each scheduler process decides that once it has loaded the model, from the dtype of the model
    and its quantization config. The recorder reports the stored dtype from every scheduler process, and the
    driver holds it against the label after the build (``kv_stored_dtype_check``). For the label ``nvfp4``
    the rule of the argument requires the argument ``nvfp4``, because SGLang stores two FP4 recipes in one
    dtype and the stored dtype does not tell them apart (``KV_RESOLVED_ARGUMENTS``). Read in the
    source at both tags. In five smoke cells of a dense model on H200 GPUs on 2026-11-25, three with SGLang
    0.5.23 and two with 0.5.22, the resolved argument was ``auto`` for the cells that passed ``auto`` and
    ``fp8_e4m3`` for the cells that passed that. Not run on an engine: an argument that an override of
    SGLang changed, and the argument ``nvfp4``.

    The prefix cache is on unless the resolved ``disable_radix_cache`` is true (srt/arg_groups/fields/memory.py
    ``Memory``; SGLang switches the cache off by itself for some models). It is held against
    ``engine.prefix_cache`` of the request here and once more from the recorder headers, because SGLang can
    also switch it off when the scheduler is built (``prefix_cache_check``).
    """
    argument = _resolved(view, "kv_cache_dtype")
    if argument is not None and type(argument) is not str:
        raise TypeError(f"SGLang's resolved kv_cache_dtype is {argument!r}, not the name of a dtype")
    disabled = _resolved(view, "disable_radix_cache")
    parts["kv_cache"] = {"argument": argument}
    facts = {"argument": argument, "prefix_cache": (not disabled) if type(disabled) is bool else None}
    _hold_facts(document, {"kv_cache": facts}, checks)


def _start_up_checks(
    request: dict,
    document: dict,
    engine_argv: list[str],
    environ: Mapping[str, str],
    parts: dict,
    checks: list,
) -> tuple[object, object, dict, str]:
    """Parse and resolve SGLang's arguments, hold them against the request and refuse what the benchmark does
    not cover.

    Returns ``(server_args, view, experts, version)``: SGLang's record, the view of its resolved values, the
    expert keys of the model config and the installed release. ``main`` decides from the keys where the
    prompts come from (``_is_text_run``), tests the expert-parallel layout (``_check_expert_parallel``) and
    the layout of DP attention (``_check_dp_attention``) and holds the resolved sizes against the layout of
    the request. Nothing is built here, so a refused setup costs no model load. Resolution does probe the
    device and reads the model config.

    ``parts`` is the launcher's part of the ``engine`` block (sglbench_driver.py ``RunSettings.engine``); the
    keys ``build``, ``argv``, ``kv_cache`` and ``model`` are filled here. ``checks`` takes the rows of
    ``checks[]``. ``environ`` is the live environment of the process. It is read twice: before resolution
    and after it, because resolution can set one of SGLang's variables.
    """
    declared = request["engine"]["environment"]
    ranks = request["target"]["layout"]["dp"]
    # The release is held first, so that an untested one is refused by name and not by a field it lacks.
    version = compat.sglang_version()
    _hold_facts(document, {"version": version}, checks)
    parts["build"] = compat.build_facts()
    # ``engine.argv`` of the result is what the launcher received, without the value of an option that holds a
    # secret. SGLang gets the arguments as they are, and the streaming flag when it is not among them.
    parts["argv"] = _without_secret_values(engine_argv)
    sglang_argv = list(engine_argv)
    if STREAMING_FLAG not in sglang_argv:
        sglang_argv.append(STREAMING_FLAG)
    # The order of SGLang's own launcher (launch_server.py): plugins first, because a plugin may replace a
    # resolution step, then parse, then resolve before anything is started.
    _sglang_call("loading its plugins", compat.load_plugins)
    server_args = _parse_sglang_arguments(sglang_argv)
    _check_sglang_environment(environ, declared, ranks, checks)
    view = _sglang_call("resolving its arguments", compat.resolve, server_args)
    _check_kv_cache(view, document, parts, checks)
    _check_resolved(view)
    _check_dp_environment(environ, declared, ranks, checks)

    # srt/runtime_context.py ``PlatformContext`` and srt/arg_groups/fields/device.py ``Device``. A ROCm build
    # also names its device "cuda", and SGLang has admission rules for AMD only
    # (srt/managers/schedule_policy.py), so all three are tested.
    platform = compat.platform_facts()
    device = _resolved(view, "device")
    if platform["is_cuda"] is not True or platform["is_hip"] is not False or device != "cuda":
        raise _rejected(
            f"only NVIDIA CUDA is supported (device={_shown(device)}, is_cuda={_shown(platform['is_cuda'])}, "
            f"is_hip={_shown(platform['is_hip'])}); SGLang has AMD-only admission rules"
        )
    # Whether the model has expert layers decides where the prompts come from: in such a model the routing of
    # a token to its experts depends on the content, so rows measured with seeded ids would not stand for
    # served text. Only the model config is read for this, never the weights.
    experts = _sglang_call("reading the model config", compat.model_expert_keys, server_args)
    model = _sglang_call("reading the model config", compat.model_facts, server_args)
    if model["has_expert_layers"] is not bool(experts):
        raise RuntimeError(
            f"two readings of one model config disagree: the expert keys are {experts!r} and the model facts say "
            f"has_expert_layers={model['has_expert_layers']!r}"
        )
    parts["model"] = model
    _hold_facts(document, {"model": model}, checks)
    return server_args, view, experts, version


def _check_layout(request: dict, native: dict) -> None:
    """Refuse a run whose resolved sizes are not the layout of the request, in the terms of that layout.

    sglbench_rules.py ``neutral_layout`` turns SGLang's sizes into the six sizes of ``engine.layout``, and
    each must be the size ``target.layout`` of the request names. The fact row of the layout compares
    SGLang's own sizes and leaves ``moe_tp`` out; this holds the rest. The number of attention-DP ranks is
    among the six, so from here on the number the request names, by which SGLang's variables were held, is
    the number SGLang resolved. The driver holds the same once the recorder headers were read
    (sglbench_driver.py ``BenchmarkRun._check_facts``, whose two sentences these are), and the contract
    validator in every result that is not failed; here such a run ends before the model is loaded.
    """
    try:
        resolved = rules.neutral_layout(native, request["target"]["model"]["has_expert_layers"])
    except ValueError as error:
        raise _rejected(f"the sizes SGLang resolved are not the layout of a cell: {error}") from error
    cell = {key: request["target"]["layout"][key] for key in resolved}
    differing = sorted(key for key in resolved if resolved[key] != cell[key])
    if differing:
        raise _rejected(
            f"SGLang resolved the layout {resolved} and the request names {cell}; they differ in {', '.join(differing)}"
        )


def _resolved_settings(view: object, experts: dict) -> tuple[dict, dict]:
    """What only SGLang's resolved arguments give: ``(native, run_settings)``.

    ``native`` is the launcher's part of ``engine.native`` of the result, under SGLang's own names: the sizes
    ``tp_size`` and ``attn_dp_size``, the resolved fields of the expert layers (``moe``, None for a model
    without), the expert keys of the model config, how the output of a request is streamed, the time limit
    of an engine call and the fields of ``_ONE_RELEASE_FIELDS``. ``run_settings`` are three fields of
    sglbench_driver.py ``RunSettings``.

    srt/entrypoints/engine.py ``Engine._launch_scheduler_processes`` starts one scheduler process for each
    pipeline rank and each TP rank. Pipeline parallelism and data-parallel replicas are refused above, so the
    number of scheduler processes is ``tp_size``. That holds under DP attention too: ``tp_size`` is then the
    number of TP ranks over all attention-DP ranks, and the engine starts one process for each of them itself,
    through ``run_scheduler_process_with_init_pipe`` (srt/managers/data_parallel_controller.py), which calls
    the launcher's scheduler entry in that process with ten positional arguments. The DP controller is one
    more child process; it builds no scheduler, so it writes no recorder header and is not counted. Read in
    the source at both tags. In the runs of 2026-11-18 (module docstring) the recorder's entry took those
    ten arguments, and the driver found two headers at ``--tp-size 2 --ep-size 2 --attn-dp-size 2``, one from
    the leader of each rank.

    SGLang's resolved ``attn_dp_size`` is the number of ranks every stage is sent to and the number of rank
    files. The driver takes that number from the request (``target.layout.dp``); the fact row of the layout
    and ``_check_layout`` hold the resolved size against it, and the resolved ``tp_size`` against the cell
    (sglbench_rules.py ``layout_check``).

    The two request caps stay None in SGLang unless the operator sets them (srt/arg_groups/fields/schedule.py
    ``Schedule``); the driver compares them with the largest batch once the grid exists.

    How the output of a request is streamed: every request is sent with ``stream=True``
    (sglbench_compat.py, ``generate_batch``), and the two server settings are the resolved ones.
    """
    tp_size = _resolved(view, "tp_size")
    if type(tp_size) is not int or tp_size < 1:
        raise TypeError(f"SGLang's resolved tp_size is {tp_size!r}, not a positive int")
    attn_dp_size = _resolved(view, "attn_dp_size")
    if not _positive_int(attn_dp_size):
        raise TypeError(f"SGLang's resolved attn_dp_size is {attn_dp_size!r}, not a positive int")
    native = {
        "tp_size": tp_size,
        "attn_dp_size": attn_dp_size,
        "moe": {name: _resolved(view, name) for name in _MOE_RECORDED_FIELDS} if experts else None,
        "expert_keys": experts,
        "streaming": {
            "stream": True,
            "incremental_streaming_output": _resolved(view, "incremental_streaming_output"),
            "stream_interval": _resolved(view, "stream_interval"),
        },
        "engine_call_timeout_seconds": ENGINE_CALL_TIMEOUT_SECONDS,
    }
    for name, absent in _ONE_RELEASE_FIELDS:
        native[name] = getattr(view, name, absent)
    run_settings = {
        "expected_scheduler_processes": tp_size,
        "prefill_max_requests": _resolved(view, "prefill_max_requests"),
        "max_queued_requests": _resolved(view, "max_queued_requests"),
    }
    return _json_ready(native), run_settings


# What ``engine.native`` says about how the requests of a run with several attention-DP ranks reach their
# ranks: SGLang's DP controller deals them out in turn, and the driver checks from every response that each
# ran on its planned rank (sglbench_driver.py ``BenchmarkRun._check_placement``).
PLACEMENT_ROUND_ROBIN_CHECKED = "round_robin_checked"


def _switch_on_input_blocker(
    view: object, environ: MutableMapping[str, str], declared: Mapping[str, str], native: dict
) -> None:
    """For a run with several attention-DP ranks: set the variable the request declares and record the setup.

    ``declared`` is ``engine.environment`` of the request. For a cell with several ranks the capability
    table accepts exactly one entry there, ``ENV_INPUT_BLOCKER`` with the value ``1``, and refuses a request
    without it (sglbench_rules.py, the row ``engine.environment``). The launcher sets it in its own
    environment, whatever the variable was, after the environment of the pod was recorded and held against
    the rules and before the engine is built. The scheduler processes are started by the engine with
    ``spawn`` and inherit it, and each builds an input blocker when it finds it on. The tokenizer manager,
    in the launcher's process, reads it in every batch call and then puts a block and an unblock message
    around the requests of the call (srt/managers/tokenizer_manager.py
    ``TokenizerManager._handle_batch_request``, srt/managers/scheduler_input_blocker.py
    ``input_blocker_guard_region``). The driver tests from the recorder headers that every scheduler process
    has the blocker (``input_blocker``, sglbench_driver.py).

    Deviation note (SGLang's input blocker is switched on under DP attention).
    What differs: ``sglang serve`` with DP attention has no input blocker unless the operator sets the
    variable. Here it is always on, because it is what lets every rank form its batch from all its requests
    of a call in one scheduler step. Dynamo's vLLM self-benchmark sets no variable of the engine for that:
    each rank has a driver of its own inside its scheduler, and they meet at a barrier of that benchmark
    (instrumented_scheduler.py ``_BenchmarkSynchronizer``), whose wait lies outside the timed step.
    Direction of the error: none known for a prefill batch. A decode step can only get longer, by the
    question the blocker asks all ranks in every step. The measured sizes are in the deviation note at
    sglbench_driver.py ``BenchmarkRun._stage``, which is the home of this fact.
    Sources: read at both tags. In the runs of 2026-11-18 (module docstring) the launcher set the variable
    and both scheduler headers reported the blocker. That no header reports it without the variable was
    seen in the spike of that day only.
    How to retire it: when SGLang releases the requests of a call on all ranks in one step without a
    question in every step.

    ``enable_dp_attention_local_control_broadcast`` is recorded and decides nothing. On, SGLang sends
    control messages to the leader of every rank and broadcasts them inside a rank; off, it broadcasts them
    over all ranks in every scheduler step (the help text of the field, srt/arg_groups/fields/parallel.py
    ``Parallel``). The block and unblock messages go to every rank in both cases
    (srt/managers/data_parallel_controller.py ``DataParallelController.init_dispatcher``). The runs of
    2026-11-18 placed and released their calls alike with the field off and, with SGLang 0.5.23 only, with
    the field on. The spike of that day did so with stock SGLang at both releases.
    """
    broadcast = _resolved(view, "enable_dp_attention_local_control_broadcast")
    if type(broadcast) is not bool:
        raise TypeError(f"SGLang's resolved enable_dp_attention_local_control_broadcast is {broadcast!r}, not a bool")
    for name, value in declared.items():
        environ[name] = value
    native["dp_attention"] = {
        "local_control_broadcast": broadcast,
        # As SGLang reads the variable (``ENV_INPUT_BLOCKER``): true and 1 in any letter case.
        "input_blocker": environ.get(ENV_INPUT_BLOCKER, "").lower() in ("true", "1"),
        "placement": PLACEMENT_ROUND_ROBIN_CHECKED,
    }


# ---------------------------------------------------------------------------------------------------------------
# The dump of the resolved arguments
# ---------------------------------------------------------------------------------------------------------------


# Fields of SGLang's resolved arguments that hold a secret. SGLang itself hides the three watermark fields
# before it logs the record or serves it (srt/sampling/watermarking/core.py ``redact_watermark_secrets``, used
# by srt/entrypoints/engine.py ``_server_args_for_logging``); the two keys and the password of the TLS key
# file are in srt/arg_groups/fields/serving.py ``Serving``. The extra config of a storage backend
# (srt/arg_groups/fields/memory.py ``Memory``) is JSON text that can carry the access key and the secret key
# of an object store (srt/mem_cache/storage/seaweedfs/seaweedfs_store.py ``SeaweedFSConfig``), so it is
# hidden whole. The launcher refuses a storage backend, and SGLang takes the field without one. The field
# ``unified_cache_external_linker_config`` of the same class, which v0.5.23 adds, stays in the dump: no key
# of a credential was found in what SGLang's own linkers read from it. The dump is copied to the collector
# host.
_SECRET_FIELDS = (
    "api_key",
    "admin_api_key",
    "ssl_keyfile_password",
    "watermark_key",
    "watermark_key_b",
    "watermark_config",
    "hicache_storage_backend_extra_config",
)
# What stands in the place of such a value, in the dump and in ``engine.argv`` of the result.
_REDACTED = "<redacted>"
# SGLang's parser takes a shortened option name (``argparse`` with its default ``allow_abbrev``), so
# ``--api-k`` is ``--api-key``. Two options of SGLang have a whole name that begins the name of an option of
# ``_SECRET_FIELDS`` and hold no secret themselves (srt/arg_groups/fields/serving.py ``Serving.ssl_keyfile``,
# srt/arg_groups/fields/memory.py ``Memory.hicache_storage_backend``): these two are not shortened names.
_WHOLE_NAMES_THAT_BEGIN_A_SECRET_ONE = ("ssl_keyfile", "hicache_storage_backend")


def _is_a_secret_option(name: str) -> bool:
    """Whether ``name`` is an option of ``_SECRET_FIELDS``, written whole or shortened, with ``-`` or ``_``.

    A shortened name is one that begins the name of such an option. SGLang's parser takes it where no other
    option begins the same way and refuses it otherwise; this function does not know SGLang's other options
    and takes every such beginning as the secret option, so a value is hidden once too often and never once
    too rarely.
    """
    if not name.startswith("--") or name == "--":
        return False
    word = name[2:].replace("-", "_")
    if word in _WHOLE_NAMES_THAT_BEGIN_A_SECRET_ONE:
        return False
    return any(field.startswith(word) for field in _SECRET_FIELDS)


def _without_secret_values(argv: Sequence[str]) -> list[str]:
    """``argv`` with the value of each option of ``_SECRET_FIELDS`` replaced by ``_REDACTED``.

    ``engine.argv`` of the result is copied to the collector host, as the dump of the resolved arguments is.
    An option is known by its name, whole or shortened as SGLang's parser takes it, with dashes or with
    underscores (``--api-key``, ``--api_key``, ``--api-k``), and its value is the text behind ``=`` or the
    next argument. The arguments of a collector cell are derived from the values of its request and hold
    none of these options, so the host still finds the command it rendered.
    """
    shown: list[str] = []
    value_follows = False
    for argument in argv:
        name, assigned, _value = argument.partition("=")
        if value_follows:
            shown.append(_REDACTED)
            value_follows = False
        elif _is_a_secret_option(name) and assigned:
            shown.append(f"{name}={_REDACTED}")
        else:
            shown.append(argument)
            value_follows = _is_a_secret_option(name)
    return shown


def _json_ready(value: object) -> object:
    """``value`` as strict JSON data. What JSON cannot hold is written as its ``repr``.

    SGLang's resolved arguments are not all JSON: the record can hold callables and other objects
    (srt/server_args.py ``ServerArgs.resolved_dict``).
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, dict):
        return {
            key if isinstance(key, str) else f"<{type(key).__name__}> {key!r}": _json_ready(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return repr(value)


def _write_dump(path: str, payload: dict) -> None:
    """Write the dump so that the file appears complete or not at all.

    AISim's collector parses every ``resolved-config*.json`` under the results directory as one JSON object
    (collector/fpm_forward/database.py ``_validate_backend_markers``). The temporary file starts with a dot
    and ends in ``.tmp``, so it matches neither that pattern nor ``benchmark*.json``.
    """
    text = json.dumps(_json_ready(payload), sort_keys=True, allow_nan=False)
    directory, name = os.path.split(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = os.path.join(directory, f".{name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        with open(temporary, "x", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _dump_resolved_arguments(request: dict, sha256: str, run_id: str, version: str, server_args: object) -> str:
    """Write SGLang's resolved arguments and what the request asks of the benchmark; return the path of the file.

    The file lies beside the result files, under the name the contract gives the dump of a node
    (selfbench_contract.py ``resolved_arguments_path``). It is written after the arguments are resolved and
    before the engine is built, so a run that fails in the build still leaves it. A run that ends before this
    point writes none, and a dump an earlier run left under the name stays as it was. The dump never holds
    the environment: the file is copied to the collector host, which reads SGLang's values from it under
    ``config.server_args`` (collector/fpm_forward/database.py).
    """
    run, points = request["run"], request["workload"]["points"]
    path = contract.resolved_arguments_path(run["output_path"])
    benchmark = {
        "request_sha256": sha256,
        "phases": list(request["workload"]["phases"]),
        "points_source": points["source"],
        "points_sha256": points["sha256"],
        "caps": dict(points["caps"]),
        "warmup_iterations": request["measurement"]["warmup_iterations"],
        "time_budget_seconds": run["time_budget_seconds"],
        "output_path": run["output_path"],
        "content_source": request["content"]["source"],
        "content_seed": request["content"]["seed"],
        "label": run["label"],
        "run_id": run_id,
    }
    resolved = dict(compat.resolved_dict(server_args))
    for name in _SECRET_FIELDS:
        if resolved.get(name) is not None:
            resolved[name] = _REDACTED
    payload = {
        "producer": artifact.PRODUCER_NAME,
        "sglang_version": version,
        "config": {"server_args": resolved, "benchmark": benchmark},
    }
    try:
        _write_dump(path, payload)
    except OSError as error:
        detail = f"the dump of the resolved arguments {path!r} could not be written: {_described(error)}"
        raise _Failed(driver.REASON_INTERNAL, detail) from error
    return path


# ---------------------------------------------------------------------------------------------------------------
# The dataset and the text pool of a text run
# ---------------------------------------------------------------------------------------------------------------


def _download(url: str, target: str) -> None:
    """Write what ``url`` serves into the file ``target``.

    ``urllib.request.urlopen`` with a socket timeout, as Dynamo's ``_kvwarm_resolve_dataset`` calls it: an
    endpoint that stalls fails the download and does not hold the launcher. Nothing is tried a second time.
    ``urllib`` takes proxy settings from the process environment by itself. ``target`` must not exist: the file
    is created, never opened over another one.

    A body that ends before the length the server announced is an ``OSError`` here. ``http.client`` itself
    reports none for a read with a size: ``HTTPResponse.read(amt)`` returns an empty piece, as at the end of
    a whole body (CPython 3.12, http/client.py).
    """
    with urllib.request.urlopen(url, timeout=DATASET_DOWNLOAD_TIMEOUT_SECONDS) as response, open(target, "xb") as out:
        written = 0
        while True:
            piece = response.read(_FILE_PIECE_BYTES)
            if not piece:
                break
            out.write(piece)
            written += len(piece)
        headers = getattr(response, "headers", None)
        announced = None if headers is None else headers.get("Content-Length")
        if announced is not None and announced.strip().isdigit() and int(announced) != written:
            raise OSError(f"the transfer ended after {written} of the {announced.strip()} bytes the server announced")


def _fetch_dataset(url: str, target: str) -> None:
    """Download the dataset of a text run into the file ``target``, and say so first.

    It is the ``fetch`` of sglbench_content.py ``resolve_dataset``, which calls it at most once, with the whole
    address, for a dataset that is not in the cache folder. The line shows the address without its query
    string: a signed address carries its token there.
    """
    _say(f"downloading the dataset {content.shown_dataset_uri(url)}")
    _download(url, target)


def _refuse_dataset_in_results(output_path: str, place: str) -> None:
    """Reject a dataset file in the folder of the result files or below it.

    The inputs of a run lie outside that folder, which AISim's collector copies whole as what the run wrote.
    A dataset file that has the very name of a result file is refused earlier, before anything is deleted
    (``_input_problem``).
    """
    results = os.path.dirname(output_path) or os.curdir
    if _inside(results, place):
        raise _rejected(
            f"the dataset file {place!r} lies in the folder of the result files, {results!r}; the inputs of a "
            "run lie outside it"
        )


def _load_dataset(request: dict, environ: Mapping[str, str]) -> tuple[dict, list[str]]:
    """The record of the dataset of a text run and its texts. It runs before the engine is built.

    ``content.dataset`` of the request names the dataset, the digest its file must have and the folder a
    fetched file is cached in, each null for the default. sglbench_content.py ``load_dataset`` finds the
    file, fetches it when it is not in the cache folder, hashes it, parses it and takes its texts. Of the
    environment two variables are read, ``ENV_HF_HOME`` and ``ENV_TEMP_ROOT``, for the cache folder of a
    request that names none (``dataset_cache_folder``); an empty value counts as unset. The record says
    which folder was used (``cache_dir``), beside the path and the digest of the file that was read.

    A dataset in the folder of the result files is rejected (``_refuse_dataset_in_results``): before
    anything is fetched for the place the rule of the cache folder names first, and once more for the file
    that was read, which lies elsewhere when that folder could not be written.

    What the content module raises ends the run with its reason and its detail: ``dataset_unavailable``,
    ``dataset_digest_mismatch`` or ``dataset_empty``.
    """
    dataset = request["content"]["dataset"]
    output_path = request["run"]["output_path"]
    hf_home = environ.get(ENV_HF_HOME) or None
    _refuse_dataset_in_results(output_path, content.dataset_file(dataset["uri"], dataset["cache_dir"], hf_home))
    try:
        record, texts = content.load_dataset(
            dataset["uri"],
            dataset["sha256"],
            dataset["cache_dir"],
            hf_home=hf_home,
            temp_root=environ.get(ENV_TEMP_ROOT) or None,
            fetch=_fetch_dataset,
        )
    except content.DatasetError as error:
        raise _Failed(error.reason, error.detail) from error
    _refuse_dataset_in_results(output_path, record["path"])
    return record, texts


def _build_text_pool(engine: object, texts: list[str], id_limit: int) -> content.TextPool:
    """Turn texts into token ids with the served tokenizer until the text pool is large enough.

    The texts are taken in order, ``POOL_ENCODE_BATCH`` in one tokenizer call, until the pool holds
    ``POOL_TOKEN_TARGET`` tokens or no text is left. The pool keeps the ids of a text as the tokenizer returns
    them, the id of a special token included, which a tokenizer gives for the written form of that token
    inside a text. Dynamo's vLLM self-benchmark sends them in the same way (``_kvwarm_chain_token_ids``).
    The pool leaves out, and counts, only an id at or above ``id_limit``, the number of ids the served model
    counts: SGLang does not check input ids, and what the model does with such an id was not read. The
    tokenizer is the engine's own, in the launcher's process; the scheduler processes are idle meanwhile,
    because no request has been sent yet.

    Whatever the tokenizer raises fails the run with the reason ``tokenizer_unavailable`` and what was raised
    as its detail, and a pool that kept no conversation with ``dataset_empty``. An ``id_limit`` the pool
    refuses is ``sglang:token_range_too_small``, the reason the driver gives for a token range it refuses.
    """
    started = time.monotonic()
    try:
        pool = content.TextPool([], 0, id_limit)
    except ValueError as error:
        # The pool words its refusal for a token range. The range it was given here is the model's ids.
        detail = f"the model counts {id_limit} token ids, which a text pool refuses: {_one_line(error)}"
        raise _Failed(driver.REASON_TOKEN_RANGE, detail) from error
    encoded = 0
    try:
        tokenizer = compat.tokenizer_class(engine)
        while encoded < len(texts) and pool.tokens < POOL_TOKEN_TARGET:
            batch = texts[encoded : encoded + POOL_ENCODE_BATCH]
            pool.add(compat.encode_texts(engine, batch))
            encoded += len(batch)
    except Exception as error:
        raise _Failed(driver.REASON_TOKENIZER_UNAVAILABLE, _described(error)) from error
    _say(
        f"the text pool holds {pool.tokens} tokens in {pool.conversations} conversations: {encoded} of "
        f"{len(texts)} texts went through {tokenizer} in {time.monotonic() - started:.1f} s, and "
        f"{pool.dropped_tokens} token ids at or above {id_limit}, the number of ids the model counts, and "
        f"{pool.dropped_conversations} conversations without an id below it were dropped"
    )
    if pool.conversations == 0:
        detail = f"the text pool kept none of the {encoded} texts that went through the tokenizer"
        raise _Failed(driver.REASON_DATASET_EMPTY, detail)
    return pool


# ---------------------------------------------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------------------------------------------


class _EngineAdapter:
    """The engine as the driver sees it: one batch call, and whether the run was told to stop.

    ``generate(prompts, rids, max_new_tokens)`` is the same call with any number of attention-DP ranks. With
    several, the driver hands over the prompts of all ranks in one list, and each answer names the rank its
    request ran on (sglbench_compat.py ``generate_batch``).

    ``stop_requested()`` is asked by the driver after every ``generate``. It is true when SGLang took a stop
    signal for itself during the call (sglbench_compat.py ``stop_requested``), and when the launcher's own
    handler raised a stop that did not reach ``main``: Python drops what a destructor raises, and library
    code may catch every exception.
    """

    def __init__(self, engine: object, stops: _SignalStops) -> None:
        self._engine = engine
        self._stops = stops

    def generate(self, prompts: list[list[int]], rids: list[str], max_new_tokens: int) -> list[dict]:
        try:
            return compat.generate_batch(self._engine, prompts, rids, max_new_tokens, ENGINE_CALL_TIMEOUT_SECONDS)
        finally:
            # SGLang puts a handler of its own on SIGTERM in its first request; see ``_SignalStops.reclaim``.
            self._stops.reclaim()

    def stop_requested(self) -> bool:
        return self._stops.raised is not None or compat.stop_requested(self._engine)


def _build_engine(server_args: object) -> object:
    """Build SGLang's engine with the recorder's entry for its scheduler processes.

    The engine comes from SGLang's own parser and its own ``Engine`` class, so the model, the kernels and the
    scheduler are the ones ``sglang serve`` would run with these arguments. What SGLang raises to refuse the
    setup ends the run as ``engine_refused``, and any other exception of the build as a failed engine call.

    Deviation note (engine in the launcher's process, recorder in the scheduler processes).
    What differs: serving puts an HTTP server in front of the tokenizer manager; here the launcher calls the
    engine in its own process. Every scheduler process is started through ``sglbench_recorder.recorder_entry``
    in the place of SGLang's entry, which makes the scheduler a subclass that writes one line per batch.
    Direction of the error: none known from the missing HTTP server, which runs in another process than the
    scheduler in serving too. The recorder's own cost is described at its code (sglbench_recorder.py).
    How to retire it: nothing to retire; it is how the batches are observed.
    """
    try:
        return compat.build_engine(server_args, recorder.recorder_entry)
    except _BUILD_REFUSALS as error:
        raise _engine_refused("building the engine", error) from error
    except Exception as error:
        raise _Failed(driver.REASON_ENGINE_CALL, f"the engine build raised {_described(error)}") from error


def _token_range(engine: object) -> tuple[int, int]:
    """The ordinary token ids of the served tokenizer, as ``(low, high)`` with ``high`` exclusive.

    SGLang does not check input ids against the vocabulary, so the ids the benchmark makes up itself, the
    seeded ids and the allocated first tokens, are neither special nor added tokens. A tokenizer that cannot
    say which those are is refused. The ids of dataset text are not held to this range (``_text_id_limit``).
    """
    try:
        return driver.ordinary_token_range(**compat.vocabulary(engine))
    except Exception as error:
        raise _rejected(f"the token range cannot be taken from the tokenizer: {_described(error)}") from error


def _text_id_limit(engine: object) -> int:
    """The number of token ids the served model counts: the ids of a text must lie below it.

    A text keeps every id its tokenizer returned, as in Dynamo's vLLM self-benchmark. This is the one bound
    left: a tokenizer can hold more ids than the model counts.
    """
    try:
        return compat.model_vocabulary_size(engine)
    except Exception as error:
        raise _rejected(f"the vocabulary size cannot be taken from the model config: {_described(error)}") from error


# ---------------------------------------------------------------------------------------------------------------
# Result files, the final wait and the exit code
# ---------------------------------------------------------------------------------------------------------------


def _old_outputs(output_path: str) -> list[str]:
    """The result files an earlier run may have left: the file of rank 0, the merged file and, beside them,
    every file with the name of the file of a rank above 0.

    An earlier run in the same directory may have had more attention-DP ranks than the request of this run
    names. The directory is therefore listed and every name of the form ``_rank_file_frame`` describes is
    taken, whatever its rank.
    """
    paths = list(_result_paths(output_path))
    # The directory as the output path spells it, which is where the writer puts the files. An absolute
    # spelling with ``..`` collapsed names another directory when a part before the ``..`` is a link.
    directory = os.path.dirname(output_path) or os.curdir
    head, tail = _rank_file_frame(output_path)
    try:
        names = sorted(os.listdir(directory))
    except FileNotFoundError:
        names = []
    paths.extend(os.path.join(directory, name) for name in names if _is_rank_file_name(name, head, tail))
    return paths


def _remove_old_outputs(output_path: str) -> None:
    """Delete the rank files and the merged file of an earlier run, and nothing else.

    A rank file that was left behind would be read with the new ones: AISim's collector takes every
    ``benchmark*.json`` under the results directory for a rank file of the cell.

    The results directory also holds files of the collector and of its gate (the provenance file, the points
    receipt, logs), which are not the launcher's. Under the gate nothing is found here: it refuses to start
    when a result file exists (collector/fpm_forward/runtime/fpm_exec.sh).
    """
    for path in _old_outputs(output_path):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def _stay_alive(seconds: float) -> None:
    """Wait for ``seconds`` on the monotonic clock. A sleep that returns early is taken up again."""
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(remaining)


# What the launcher can say of a pool that is not above the model's context. The limits do not tell a pool
# below the context from one equal to it (``PoolCut.pool_sets_input_limit``), so the line says "if".
_POOL_NOT_ABOVE_CONTEXT = (
    "the pool is not above the model's context: if it is below the context, SGLang took the input limit from the "
    "pool, and a larger pool raises the input limit"
)


def _pool_cut_lines(cut: grid.PoolCut) -> list[str]:
    """The launcher's two lines for a prefill grid the KV pool cut: what it took, and where a pool comes from."""
    pool = f"the KV pool of one rank, {cut.pool_tokens} tokens,"
    if cut.dropped_pairs or cut.shortened_pairs:
        took = (
            f"{pool} cuts the prefill grid: of the {cut.pairs} pairs of new tokens and batch size planned without "
            f"the pool limit, pairs left out: {cut.dropped_pairs}, pairs that end at a shorter cached prefix: "
            f"{cut.shortened_pairs}"
        )
        if cut.pool_sets_input_limit:
            took += (
                f"; with the present input limit a pool of {cut.whole_grid_pool_tokens} tokens holds the whole "
                f"grid; {_POOL_NOT_ABOVE_CONTEXT} too, which can lengthen the grid"
            )
        else:
            took += f"; a pool of {cut.whole_grid_pool_tokens} tokens holds the whole grid"
    else:
        # Nothing but the input limit: the planned grid is the one the other limits give, and one of them may
        # be the pool itself.
        took = (
            f"{pool} cuts nothing from the prefill grid of the present input limit; {_POOL_NOT_ABOVE_CONTEXT}, "
            "which can lengthen the grid"
        )
    lever = (
        f"a larger pool needs a larger memory share (SGLang's {MEMORY_SHARE_FLAG}, which a plan of AISim's "
        f"collector gives as {PLAN_MEMORY_SHARE_FLAG}), or a larger {POOL_TOKENS_FLAG} where the command gives one"
    )
    return [took, lever]


def _say_pool_cut(run: driver.BenchmarkRun) -> None:
    """Say when the KV pool, and no other limit, ends axes of the generated prefill grid. Raises no ``Exception``.

    Such a run completes with a table that reaches less far than the other limits allow. It is said twice.
    Once when the grid is planned: the run then has all its time before it, and a reader who has only the
    start of the log still finds it. And once more just before the outcome, where a reader of the end of the
    log looks. The lines are for any generated prefill or agg grid, with or without DP attention. They also
    go into ``diagnostics[]`` of the result, once (sglbench_driver.py ``pool_cut_diagnostic``); the numbers
    behind them are in ``grid.excluded[]`` there (sglbench_grid.py, above ``PoolCut``).
    """
    try:
        cut = run.prefill_pool_cut()
        lines = [] if cut is None else _pool_cut_lines(cut)
        if lines:
            run.add_diagnostic(driver.pool_cut_diagnostic(lines))
    except Exception as error:
        # A note about the grid must not change the outcome of the run, and neither must a fault that cannot
        # be put into words.
        try:
            fault = _described(error)
        except Exception:
            fault = type(error).__name__
        lines = [f"what the KV pool takes from the prefill grid could not be worked out: {fault}"]
    for line in lines:
        try:
            _say(line)
        except Exception:
            return


# The kind of the ``diagnostics[]`` entry for an engine shutdown that raised in a run that ended by itself.
DIAGNOSTIC_SHUTDOWN_ERROR = "engine_shutdown_error"


def _shut_down(engine: object) -> str | None:
    """Shut the engine down; what the shutdown raised, as one line, or None.

    srt/entrypoints/engine.py ``Engine.shutdown`` raises RuntimeError when its child processes are not gone
    after 60 s. The line is printed here; the caller decides what else it changes.
    """
    try:
        compat.shutdown(engine)
    except BaseException as error:
        fault = _described(error)
        _say(f"the engine shutdown failed: {fault}")
        return fault
    return None


def _finish(run: driver.BenchmarkRun, engine: object | None, stops: _SignalStops) -> int:
    """End the engine, write the result files, print the outcome, wait, and return the exit code.

    The order depends on how the run ended.

    A run that ended by itself, complete, at its time budget or on a failure of its own: the shutdown comes
    first. It ends the scheduler processes, so the recorder logs do not change any more when the gate accepts
    the result files and the collector copies the results directory. The write does not depend on the
    shutdown having worked: what the shutdown raised is printed and written into ``diagnostics[]``, and a
    complete run stays complete.

    A run that was told to stop, by a signal or by an exit SGLang raised after it took the signal for itself:
    the write comes first. Whoever sent the stop waits a limited time for the process (the gate of AISim's
    collector waits ``run.stop_grace_seconds``), and SGLang's shutdown alone can take longer (sglbench_compat.py
    ``shutdown``). Before the write SGLang's watchdog of its child processes is stopped
    (sglbench_compat.py ``stop_subprocess_watchdog``): the stop reaches the scheduler processes too, and the
    watchdog answers the first of them that ends by killing this process within about a second. Then the
    engine is shut down. What the shutdown raises then goes to standard error only: the files are written,
    and the files of a run are written once.

    In both orders a signal changes nothing from the start of the write: the gate sends SIGTERM once it has
    accepted the files, and a second write would replace files it has already read.
    """
    told_to_stop = stops.raised is not None or bool(stops.late) or run.stop_reason == artifact.STOP_REASON_SIGNAL
    if engine is not None and told_to_stop:
        try:
            compat.stop_subprocess_watchdog(engine)
        except BaseException as error:
            _say(f"SGLang's watchdog of its child processes could not be stopped: {_described(error)}")
    elif engine is not None:
        fault = _shut_down(engine)
        if fault is not None:
            run.add_diagnostic({"kind": DIAGNOSTIC_SHUTDOWN_ERROR, "error": fault})

    stops.ignore()
    if stops.raised is not None:
        # Recorded already when the stop reached ``main``; this is for a stop that was lost on its way.
        run.record_failure(driver.REASON_STOPPED, f"signal {stops.raised}")
    if stops.late:
        run.record_failure(driver.REASON_STOPPED, f"signal {stops.late[0]} before the result files were written")

    write_error = None
    paths: list[str] = []
    try:
        paths = run.write()["paths"]
    except Exception as error:
        write_error = _described(error)
    status, reason, failure = run.status, run.reason, run.failure

    # Once more, and before the outcome, so that the outcome stays the last thing the launcher prints about
    # the run.
    _say_pool_cut(run)
    if write_error is None and status == artifact.STATUS_COMPLETE:
        code = run.exit_code
        _say(f"complete: wrote {', '.join(paths)}")
    elif write_error is None and status == artifact.STATUS_PARTIAL:
        code = run.exit_code
        _say(f"PARTIAL: the time budget ended the run ({reason}); wrote {', '.join(paths)}")
    elif status == artifact.STATUS_FAILED:
        code = run.exit_code
        _say(f"FAILED: {reason}")
        if failure is not None and failure["engine_message"] is not None:
            _say(f"SGLang's message: {' '.join(failure['engine_message'].split())}")
        if write_error is None:
            _say(f"wrote the failed result {', '.join(paths)}")
        else:
            _say(f"the failed result could not be written: {write_error}")
    else:
        # A run that measured, and whose files could not be written.
        code = contract.exit_code(artifact.STATUS_FAILED, driver.REASON_INTERNAL)
        _say(f"FAILED: {driver.REASON_INTERNAL}: the result files could not be written: {write_error}")

    if engine is not None and told_to_stop:
        _shut_down(engine)
    # Nothing is written during the wait and nothing can end the process: see FINAL_WAIT_SECONDS.
    _stay_alive(FINAL_WAIT_SECONDS)
    return code


# ---------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run one benchmark and return the exit code. The module docstring gives the order of the steps."""
    # The clock is read before anything else, and before SGLang is imported: the gate's own deadline counts
    # from the start of the process, so the time budget must count the engine build as well.
    started_at = time.monotonic()
    started_at_utc = driver.utc_now()
    hf_home = os.environ.get(ENV_HF_HOME) or None
    try:
        request_path, engine_argv = _read_command_line(sys.argv[1:] if argv is None else list(argv))
        read = _read_request(request_path)
        problem = _backend_problem(read["request"], read["document"])
        if problem is not None:
            raise _Refused(problem, _NO_FILE_FOR_ANOTHER_BACKEND)
        problem = _dataset_address_problem(read["request"])
        if problem is not None:
            raise _Refused(problem, _NO_FILE_WITH_THE_ADDRESS)
        problem = _input_problem(read["request"], request_path, hf_home)
        if problem is not None:
            raise _Refused(problem, _NO_FILE_OVER_AN_INPUT)
    except _Refused as refusal:
        _say(f"FAILED: {driver.REASON_REJECTED}: {refusal.reason}")
        _say(refusal.note)
        return contract.exit_code(artifact.STATUS_FAILED, driver.REASON_REJECTED)
    document, request = read["document"], read["request"]
    output_path = request["run"]["output_path"]
    declared = request["engine"]["environment"]
    ranks = request["target"]["layout"]["dp"]

    # The environment as the pod inherited it. SGLang is not imported yet: the import rewrites variables
    # under its legacy prefix, and the record is of what the pod was given. The values of SGLang's variables
    # that the rules name and of those the request declares are kept as they are, every other variable of
    # SGLang as the digest of its value, and a retired name of the contract by its name alone.
    environment = contract.environment_record(os.environ, declared, rules.MEASUREMENT_ENV, rules.ENVIRONMENT_PREFIXES)
    # One for every launch, as in Dynamo's vLLM benchmark: AISim refuses a run id it has seen before.
    run_id = uuid.uuid4().hex
    # The launcher's part of the ``engine`` block and its rows of ``checks[]``. Both are filled in as the run
    # goes on; the driver reads them when a result is built.
    parts: dict = {}
    checks: list = []
    settings = driver.RunSettings(
        request=document,
        request_sha256=read["sha256"],
        run_id=run_id,
        started_at_utc=started_at_utc,
        environment=environment,
        # Provisional: these three come from SGLang's resolved arguments and are replaced after the checks.
        expected_scheduler_processes=1,
        prefill_max_requests=None,
        max_queued_requests=None,
        engine=parts,
        checks=checks,
        # What the request asks for by name. With ``auto`` the model decides, once its config was read.
        content_source=(
            content.CONTENT_TEXT_CHAINS
            if request["content"]["source"] == contract.CONTENT_DATASET_TEXT
            else content.CONTENT_SEEDED_IDS
        ),
    )
    # The recorder directory is new for every run and absolute: the scheduler processes read its name from
    # the environment.
    recorder_dir = os.path.join(os.path.dirname(os.path.abspath(output_path)), RECORDER_DIR_NAME, run_id)

    def new_run(run_settings: driver.RunSettings) -> driver.BenchmarkRun:
        return driver.BenchmarkRun(
            run_settings, recorder_dir, started_at=started_at, clock=time.monotonic, sleep=time.sleep
        )

    try:
        run = new_run(settings)
    except (TypeError, ValueError) as error:
        # The driver builds the barest failed result of the request once, to know that a failure can be
        # written. A request or an environment record with which not even that passes leaves no file.
        _say(f"FAILED: {driver.REASON_INTERNAL}: no result can be written for this launch: {_described(error)}")
        _say("no result file was written or deleted")
        return contract.exit_code(artifact.STATUS_FAILED, driver.REASON_INTERNAL)
    stops = _SignalStops()
    engine = None
    try:
        try:
            stops.install()
            # The failed result of a refused request needs the directory too; the gate makes it, a shell does
            # not.
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            _remove_old_outputs(output_path)
            _say(
                f"run {run_id}: request {request_path} (SHA-256 {read['sha256']}), phases "
                f"{'+'.join(request['workload']['phases'])}, output {output_path}, recorder logs in {recorder_dir}"
            )
            if environment["retired_set"]:
                _say(
                    "set in the pod and not read, because the request decides: " + ", ".join(environment["retired_set"])
                )
            problem = _request_problem(request, document, request_path, hf_home)
            if problem is not None:
                raise _rejected(problem)
            os.makedirs(recorder_dir)
            os.environ[recorder.ENV_RECORDER_DIR] = recorder_dir
            # The recorder of every scheduler process reads the energy counters of the GPUs in a run whose
            # request asks for a power window, and in no other run, whatever the pod had set.
            if request["measurement"]["power_window_seconds"] is None:
                os.environ.pop(recorder.ENV_POWER, None)
            else:
                os.environ[recorder.ENV_POWER] = "1"

            server_args, view, experts, version = _start_up_checks(
                request, document, engine_argv, os.environ, parts, checks
            )
            # A power window is measured for a model without expert layers (sglbench_rules.py, the note on
            # power). The row decided on the request's own word for the model; it decides once more on what
            # the pod found, so a run with a window ends here for a model whose expert layers only the pod
            # finds.
            _hold_to_the_experts_of_the_pod(request, experts, "target.model.has_expert_layers", bool(experts))
            text_run = _is_text_run(request, experts)
            # From here on the run knows its content source, so that a text run that is refused for its layout
            # or fails on its dataset, before any prompt exists, is still written as a text run.
            source = content.CONTENT_TEXT_CHAINS if text_run else content.CONTENT_SEEDED_IDS
            settings = dataclasses.replace(settings, content_source=source)
            run = new_run(settings)
            _check_expert_parallel(view, experts)
            _check_dp_attention(view, experts)
            native, run_settings = _resolved_settings(view, experts)
            parts["native"] = native
            _hold_facts(document, {"native": native}, checks)
            _check_layout(request, native)
            settings = dataclasses.replace(settings, **run_settings)
            run = new_run(settings)
            if ranks > 1:
                _switch_on_input_blocker(view, os.environ, declared, native)
                _say(
                    f"DP attention with {ranks} ranks: {ENV_INPUT_BLOCKER} is set to "
                    f"{os.environ.get(ENV_INPUT_BLOCKER)} for the scheduler processes, as the request declares, "
                    "and every call carries the same number of prompts for every rank"
                )
            dump = _dump_resolved_arguments(request, read["sha256"], run_id, version, server_args)
            _say(f"SGLang's resolved arguments are in {dump}")

            dataset, texts, pool = None, None, None
            if text_run:
                # Before the engine is built: a dataset that cannot be had then costs seconds and no model load.
                dataset, texts = _load_dataset(request, os.environ)
                _say(
                    f"text run: the dataset {dataset['path']} (SHA-256 {dataset['sha256']}) gives "
                    f"{dataset['conversations']} texts"
                )
            _say(f"SGLang {version}: the start-up checks passed; building the engine")
            engine = _build_engine(server_args)
            token_low, token_high = _token_range(engine)
            if text_run:
                # Only the allocated first tokens come from the token range: a text keeps its own ids.
                _say(
                    "the engine is built; the first token of each prompt part comes from the token ids "
                    f"[{token_low}, {token_high}), the other tokens are dataset text"
                )
                pool = _build_text_pool(engine, texts, _text_id_limit(engine))
                # The pool holds the token ids; the texts are not needed again.
                texts = None
            else:
                _say(f"the engine is built; prompts use the token ids [{token_low}, {token_high})")
            run.execute(
                _EngineAdapter(engine, stops),
                token_low=token_low,
                token_high=token_high,
                text_pool=pool,
                dataset=dataset,
                # ``run`` is the run this call belongs to: the name is not bound again after this point.
                on_grid=lambda: _say_pool_cut(run),
            )
        finally:
            # From here on a signal is noted and not raised, so that what follows cannot be interrupted.
            stops.disarm()
    except _Failed as failure:
        run.record_failure(failure.reason, failure.detail or None, failure.engine_message or None)
    except _StopRequested as stop:
        run.record_failure(driver.REASON_STOPPED, stop.what)
    except Exception as error:
        # Not a failure the launcher knows: the traceback goes to stderr for whoever has to find the cause.
        _say_traceback()
        run.record_failure(driver.REASON_INTERNAL, _described(error))
    except BaseException as error:
        # SystemExit and KeyboardInterrupt that the launcher did not raise itself: see ``_StopRequested``.
        run.record_failure(driver.REASON_STOPPED, _stop_text(error))
    return _finish(run, engine, stops)


if __name__ == "__main__":
    sys.exit(main())
