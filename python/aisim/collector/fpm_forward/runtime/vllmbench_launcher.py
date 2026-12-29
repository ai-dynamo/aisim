# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/
# backend_args.py (the benchmark flags, their environment variables, defaults and value rules), args.py (what
# benchmark mode sets on vLLM's engine arguments), main.py (the refusal of data parallelism on a dense model, the
# engine construction), worker_factory.py (the engine shutdown window) and instrumented_scheduler.py (the
# refusals of ``_bench_init`` that the launcher repeats before the engine is built: speculative decoding and
# pipeline parallelism in a decode run, and a ``DYN_FPM_BENCH_COLLECT_IMBALANCED`` value that is not a boolean)
# at 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.

"""Launcher of AISim's vLLM self-benchmark: flags, start-up checks, engine, wait, merge, result files, exit code.

Where it runs
    As the main program of a stock vLLM pod, started by path: ``python3 <dir>/vllmbench_launcher.py <flags>``.
    AISim and Dynamo are not installed there. At import the module needs the standard library and its siblings
    ``vllmbench_artifact`` and ``vllmbench_timing``, which need no more; vLLM and the points manifest
    (``vllmbench_points``) are imported inside the functions that use them. The siblings lie flat in the same
    directory and are found because Python puts the directory of a script started by path on ``sys.path``.

    vLLM starts its EngineCore and worker processes with ``spawn`` (``VLLM_WORKER_MULTIPROC_METHOD``, which
    ``main`` sets), and each of them imports this file again as ``__mp_main__``. So nothing runs at import:
    everything is inside ``main``, behind the ``__main__`` guard. Those processes resolve the scheduler class,
    the worker extension and the worker class by qualified name (``SCHEDULER_CLS``,
    ``BENCHMARK_WORKER_EXTENSION``, ``GC_WORKER_EXTENSION``, ``RANDOM_KDA_WORKER``), so ``main`` puts this
    directory at the end of ``sys.path`` and of ``PYTHONPATH`` before the engine is built
    (``_make_importable``).

What ``main`` does, in this order
    1. Reads its own flags and variables (``_read_options``). Every other flag goes to vLLM's own engine
       argument parser unchanged.
    2. Makes the run id, installs its handlers for SIGTERM and SIGINT and creates the output directory.
    3. Reads the installed vLLM version, refuses one below ``MIN_SUPPORTED_VERSION`` (0.33.0) and says when it
       is not one of ``TESTED_VERSIONS`` (0.34.0 and 0.35.0; the benchmark was not run on 0.33). The run goes
       on, and ``vllm_version_tested`` of the ``launcher`` entry and of the rank files' ``producer`` block
       says false.
    4. Decides the timing source from the flag and the version (``_decide_timing``).
    5. Parses vLLM's arguments and sets what the benchmark needs on them (``_apply_benchmark_engine_args``):
       the scheduler class, a worker extension, the worker class of ``--benchmark-randomize-kda-state``,
       ``cudagraph_metrics``, the executor backend ``mp`` when the command names none and, when the timing
       source may be the GPU, ``enable_logging_iteration_details``.
    6. Builds vLLM's engine config, refuses the setups the benchmark does not cover (``_refuse_unsupported``),
       records the executor backend of the config and warns when it is an in-process one
       (``_record_executor_backend``), sets the config's ``shutdown_timeout`` to 0 and keeps the command's
       value as the time the engine processes get to exit (``_abort_at_shutdown``), decides the timing source
       again with the config's own gate, and puts the benchmark config beside the entries of the config's
       ``additional_config`` (``vllmbench_points.BenchmarkAdditionalConfig``).
    7. Deletes the result files an earlier run left at this launcher's own paths.
    8. Builds the engine in its own process: an in-process ``AsyncLLM`` with EngineCore in a subprocess
       (``_build_engine``). The scheduler in EngineCore runs the benchmark by itself and writes one rank file
       for every data-parallel rank.
    9. Waits for the rank files, validates and merges them, adds its ``launcher`` entry to every rank file,
       writes ``<stem>_merged.json`` with the same entry, asks the model workers what they resolved and
       writes the worker-probe sidecar (``vllmbench_artifact``).
    10. Always, also after a failure or a stop: shuts the engine down, writes a failed rank artifact where a
        failed run left no rank file, prints the outcome, stays alive for ``FINAL_WAIT_SECONDS`` and returns
        the exit code.

    The launcher registers and serves nothing. Dynamo's worker restores the model workers before it serves
    (random recurrent state, the GC policy, ``cudagraph_metrics``); this launcher ends the engine processes
    instead, so it restores nothing.

Timing source
    ``--benchmark-timing-source`` is ``auto`` (GPU iteration timing when vLLM offers it, else the host clock),
    ``cuda-event`` (GPU iteration timing or the run fails) or ``host``. The scheduler makes the same decision
    in EngineCore and records it in the rank files (``gpu_timing``); the launcher decides because the engine
    flags depend on it, and its decision is ``timing`` of the ``launcher`` entry. Under ``auto`` an
    attention-DP rank whose group holds a rank without GPU timing gives its own up before its first step: its
    ``gpu_timing`` then says ``unavailable`` with that rank as the reason, and ``timing`` of the ``launcher``
    entry keeps what the launcher decided.

    When the timing source may be the GPU, vLLM is asked for iteration details and the engine is built
    with a stat logger that drops what it is given, without vLLM's default loggers: vLLM's logging stat logger
    would print one INFO line for every iteration record. On the host clock the engine is built as Dynamo's
    worker builds it, and ``enable_logging_iteration_details`` is switched off even when the command set it:
    with the option on, vLLM either times the model steps with CUDA events or, where its own timing gate is
    off, makes an untimed record of every scheduler step (v1/engine/core.py ``_untimed_iteration_details``),
    and a host-clock run uses neither. With data-parallel ranks and a batch queue deeper than two the records
    can arrive out of order (``_record_order_hazard``): ``cuda-event`` is refused there, and ``auto`` goes on
    with a warning.

Executor backend
    A command without ``--distributed-executor-backend`` is run with ``mp``: every model worker in a process of
    its own, which is what every cell of AISim's collector passes. A backend the command names is kept. The
    backend of the config vLLM built is recorded as ``engine.distributed_executor_backend`` of the ``launcher``
    entry, with ``engine.distributed_executor_backend_defaulted``, in the merged file and in every rank file
    the launcher accepted; a failed artifact of the launcher holds the same in its ``producer`` block. When
    the executor of the config runs the model worker inside EngineCore (vLLM's ``UniProcExecutor`` or a
    subclass: the words ``uni`` and ``external_launcher``, and the import path of such a class), the launcher
    prints one warning: the host-clock ``wall_time`` of the last step of a decode point can then read short,
    and ``gpu_time``, where the run has it, is not affected (``_record_executor_backend``). The points, the
    steps and the step a point's time is taken from are the same with every backend.

    Because the backend is set before vLLM builds its config, vLLM's own choice for a command that names none
    does not run (config/parallel.py ``ParallelConfig.__post_init__``). A command whose tensor-parallel and
    pipeline-parallel workers outnumber the GPUs of the node is then not refused when the config is built: it
    fails at the engine build (``engine_failed``, exit code 65), with the cause in vLLM's own output. And
    vLLM does not pick its Ray executor by itself; a command that wants it names
    ``--distributed-executor-backend ray``.

Exit codes
    0 complete; 64 rejected; 65 failed run; 66 soft deadline (partial merged artifact); 70 internal error.
    ``argparse`` exits 2 for the launcher's own flags. From step 2 on every failure leaves one line
    ``[vllmbench] FAILED: <reason>`` on stderr and a failed rank artifact at every rank path of this launcher
    that holds no file: the scheduler's own rank file, which says more, is never replaced. Before the engine
    config exists the launcher knows only the output path, and writes the failed artifact there unless a
    file is there already. An unknown value of ``DYN_BENCHMARK_MODE`` is refused with 64 and no artifact,
    because an artifact needs the mode; so is an output path that names no file, and a points file that is
    one of the result files of the run.

Stops
    SIGTERM and SIGINT are recorded as the failure ``stopped: <what>`` until the merged file is written.
    From then on they are noted and change nothing: the gate of AISim's collector sends SIGTERM to the
    process group after it has accepted the files (collector/fpm_forward/runtime/fpm_exec.sh
    ``terminate_engine``).

Checked against vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914) of ``vllm-project/vllm`` (Apache-2.0),
by reading these files under ``vllm``::

    engine/arg_utils.py          AsyncEngineArgs.add_cli_args, from_cli_args, create_engine_config; the usage
                                 context decides the defaults of max_num_seqs and max_num_batched_tokens
    utils/argparse_utils.py      FlexibleArgumentParser
    usage/usage_lib.py           UsageContext
    config/vllm.py               VllmConfig.gpu_iteration_timing, additional_config, shutdown_timeout
    config/observability.py      cudagraph_metrics, enable_logging_iteration_details
    config/parallel.py           the data-parallel fields, worker_cls, worker_extension_cls,
                                 distributed_executor_backend and what ParallelConfig.__post_init__ makes of
                                 a command that names none
    config/scheduler.py          SchedulerConfig.get_scheduler_cls: the class is resolved in EngineCore only
    v1/executor/abstract.py      Executor.get_class: the executor of every backend
    v1/executor/uniproc_executor.py  UniProcExecutor.collective_rpc (the step runs in the calling thread),
                                 ExecutorWithExternalLauncher
    v1/engine/async_llm.py       AsyncLLM.__init__ (log_stats, collect_stats, the stat logger manager, the
                                 output handler that starts in a running event loop), from_vllm_config,
                                 collective_rpc, errored, shutdown
    v1/metrics/loggers.py        StatLoggerBase, StatLoggerManager, PerEngineStatLoggerAdapter,
                                 LoggingStatLogger.record and _log_iteration
    v1/engine/core.py            EngineCore.__init__ (the scheduler gets collect_stats),
                                 _untimed_iteration_details, step_with_batch_queue (the next step is
                                 submitted before the output of the step before it is taken),
                                 EngineCoreProc._handle_shutdown (abort with shutdown_timeout 0, else drain)
    v1/engine/core_client.py     BackgroundResources.engine_dead, the engine monitor of the MP client
    v1/engine/utils.py           get_engine_process_shutdown_timeout
    v1/worker/worker_base.py     worker_cls and worker_extension_cls are resolved in the worker process

The flags, their defaults and their ``DYN_*`` variables are those of Dynamo's vLLM worker, in the files and at
the revision the header of this file names, with two differences: ``--benchmark-power-window-s`` is refused,
because this producer measures no power, and ``--benchmark-timing-source`` is new. On vLLM's engine arguments
the launcher sets two things Dynamo's worker does not: the iteration details the timing source needs, and the
executor backend of a command that names none.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime
import hashlib
import importlib
import logging
import os
import re
import signal
import sys
import time
import traceback
import uuid
import warnings
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import vllmbench_artifact as artifact
import vllmbench_timing as timing_module

# ---------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------

# Exit codes. The gate of AISim's collector uses 1, 2, 124, 130 and 143 itself
# (collector/fpm_forward/runtime/fpm_exec.sh), and ``argparse`` exits 2, so these stay apart from them.
EXIT_COMPLETE = 0
EXIT_REJECTED = 64
EXIT_FAILED = 65
EXIT_PARTIAL = 66
EXIT_INTERNAL = 70

# The first word of a failure reason. ``_exit_code`` tells the failures apart by it.
REASON_REJECTED = "rejected"
REASON_INTERNAL = "internal_error"
REASON_STOPPED = "stopped"
REASON_ENGINE = "engine_failed"
REASON_BENCHMARK = "benchmark_failed"
REASON_TIMEOUT = "benchmark_timeout"

# How long the launcher stays alive after its last result file is in place. The gate polls every two seconds:
# one poll checks the files and then tests whether the launcher still lives. A launcher that ends between the
# two is reported as "Engine exited before writing all FPM benchmark outputs" although its files are complete
# (collector/fpm_forward/runtime/fpm_exec.sh, the wait loop).
FINAL_WAIT_SECONDS = 5.0

# vLLM releases the benchmark ran on with a real engine: 0.34.0 on the host clock and 0.35.0 with GPU iteration
# timing (``vllmbench_artifact.TESTED_VERSIONS``). Another release is run with a warning.
TESTED_VERSIONS = artifact.TESTED_VERSIONS
# The oldest release the scheduler has branches for: vLLM 0.33, whose cached request data still has the
# resume fields of Model Runner V1 and whose scheduler has no async_kv_waiting. An older one is refused. The
# benchmark was not run on 0.33 itself, so the floor is not one of the tested releases.
MIN_SUPPORTED_VERSION = (0, 33, 0)
# The first release whose worker times iterations with CUDA events.
MIN_GPU_TIMING_VERSION = timing_module.MIN_GPU_TIMING_VERSION

# The classes vLLM resolves by qualified name in its EngineCore and worker processes. Class path literals, not
# imports: importing the worker module can start the GC policy in the importing process, and this launcher
# process must stay untouched.
SCHEDULER_CLS = "vllmbench_scheduler.VllmBenchScheduler"
SCHEDULER_CLS_NAME = "VllmBenchScheduler"
BENCHMARK_WORKER_EXTENSION = "vllmbench_worker.FpmBenchmarkWorkerExtension"
GC_WORKER_EXTENSION = "vllmbench_worker.FpmGcWorkerExtension"
RANDOM_KDA_WORKER = "vllmbench_worker.BenchmarkWorker"

# The executor backend the engine is built with when the command names none: every model worker in a process
# of its own, as in every cell of AISim's collector (collector/fpm_forward/runner.py
# ``_FPM_VLLM_RUNTIME_ARGS``). Left to itself, vLLM runs an engine of one worker with its in-process executor
# (config/parallel.py ``ParallelConfig.__post_init__``).
DEFAULT_EXECUTOR_BACKEND = "mp"
# The backend words whose executor runs the model worker inside EngineCore's process (v1/executor/abstract.py
# ``Executor.get_class``; v1/executor/uniproc_executor.py ``UniProcExecutor`` and its subclass
# ``ExecutorWithExternalLauncher``). ``_runs_worker_in_engine_core`` asks the executor class itself and falls
# back on these words where it cannot.
IN_PROCESS_EXECUTOR_BACKENDS = ("uni", "external_launcher")

BENCHMARK_MODES = ("prefill", "decode", "agg")
DEFAULT_OUTPUT_PATH = "/tmp/benchmark_results.json"
DEFAULT_WARMUP_ITERATIONS = 5
DEFAULT_TIMEOUT_SECONDS = 900

TIMING_SOURCE_AUTO = artifact.GPU_TIMING_AUTO
TIMING_SOURCE_CUDA_EVENT = artifact.GPU_TIMING_CUDA_EVENT
TIMING_SOURCE_HOST = artifact.GPU_TIMING_HOST
TIMING_SOURCES = artifact.GPU_TIMING_REQUESTS

# The five sample caps: argparse destination -> default. Names, defaults and bounds are Dynamo's.
_CAP_DEFAULTS = {
    "prefill_max_new_token_samples": 64,
    "prefill_max_kv_read_token_samples": 16,
    "decode_max_kv_read_token_samples": 128,
    "decode_max_batch_size_samples": 128,
    "prefix_max_batch_size_samples": 3,
}
# The five deprecated granularity flags, each with the cap it is translated to.
_LEGACY_CAPS = {
    "benchmark_prefill_granularity": "prefill_max_new_token_samples",
    "benchmark_prefill_kv_read_granularity": "prefill_max_kv_read_token_samples",
    "benchmark_prefill_batch_granularity": "prefix_max_batch_size_samples",
    "benchmark_decode_length_granularity": "decode_max_kv_read_token_samples",
    "benchmark_decode_batch_granularity": "decode_max_batch_size_samples",
}

# The DYN_* variable that gives a flag its default when the flag is absent, by argparse destination. A flag
# decides over its variable. A variable that is set counts as given, also when it is empty.
_FLAG_VARIABLES = {
    "benchmark_mode": "DYN_BENCHMARK_MODE",
    "benchmark_points_file": "DYN_BENCHMARK_POINTS_FILE",
    "prefill_max_new_token_samples": "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES",
    "prefill_max_kv_read_token_samples": "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES",
    "decode_max_kv_read_token_samples": "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES",
    "decode_max_batch_size_samples": "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES",
    "prefix_max_batch_size_samples": "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES",
    "benchmark_prefill_granularity": "DYN_BENCHMARK_PREFILL_GRANULARITY",
    "benchmark_prefill_kv_read_granularity": "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY",
    "benchmark_prefill_batch_granularity": "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY",
    "benchmark_decode_length_granularity": "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY",
    "benchmark_decode_batch_granularity": "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY",
    "benchmark_randomize_kda_state": "DYN_BENCHMARK_RANDOMIZE_KDA_STATE",
    "benchmark_hybrid_live_state": "DYN_BENCHMARK_HYBRID_LIVE_STATE",
    "benchmark_warmup_iterations": "DYN_BENCHMARK_WARMUP_ITERATIONS",
    "benchmark_output_path": "DYN_BENCHMARK_OUTPUT_PATH",
    "benchmark_collect_imbalanced": "DYN_BENCHMARK_COLLECT_IMBALANCED",
    "benchmark_timeout": "DYN_BENCHMARK_TIMEOUT",
    "benchmark_max_batch_size": "DYN_BENCHMARK_MAX_BATCH_SIZE",
    "benchmark_power_window_s": "DYN_BENCHMARK_POWER_WINDOW_S",
    "benchmark_timing_source": "DYN_BENCHMARK_TIMING_SOURCE",
}
# The words a boolean variable switches its flag on with, after strip and lower. Any other value is off.
_TRUE_WORDS = ("true", "1", "yes", "on")
_FALSE_WORDS = ("false", "0", "no", "off")

# Variables the scheduler reads by itself. The launcher reads the first to know where the rank files go, and
# the second and third only to refuse a value before the engine is built that the scheduler would refuse
# inside EngineCore.
ENV_OUTPUT_PATH = artifact.ENV_FPM_BENCHMARK_OUTPUT_PATH
ENV_COLLECT_IMBALANCED_OVERRIDE = "DYN_FPM_BENCH_COLLECT_IMBALANCED"
ENV_GC_POLICY = "DYN_FPM_GC_POLICY"
# vLLM's own (vllm/v1/worker/startup_plan.py); off by default.
ENV_STARTUP_PLAN = "VLLM_ENABLE_STARTUP_PLAN"

POWER_FLAG = "--benchmark-power-window-s"
_POWER_REFUSAL = (
    "is not supported: this producer measures no power. Leave the power window out, or collect with "
    "Dynamo's producer (--fpm-vllm-producer dynamo of AISim's collector)"
)

# Exceptions with which vLLM refuses a setup while it parses its arguments and builds its config. ``OSError``
# is among them: a model that cannot be found or fetched ends there.
_VLLM_REFUSALS = (ValueError, AssertionError, NotImplementedError, RuntimeError, OSError)
# During the engine build a RuntimeError is an EngineCore that died or did not report ready: the engine
# failed, the setup was not refused.
_BUILD_REFUSALS = (ValueError, AssertionError, NotImplementedError)

_STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)

# Must outlast the executor's TP-worker shutdown (5 s, then SIGTERM and 4 s more)
# plus EngineCore's own teardown. vLLM uses the same value on ROCm.
_ENGINE_CLEANUP_WINDOW_S = 15.0

# The vLLM names this module reaches, for vllmbench_preflight.py: (module, name, kind). The kinds are those
# of that file. Rows that only a run with GPU iteration timing needs are in ``VLLM_GPU_TIMING_SEAM_NAMES``.
VLLM_SEAM_NAMES = (
    ("vllm", "__version__", "name"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs", "class"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.add_cli_args", "attribute"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.from_cli_args", "attribute"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.create_engine_config", "attribute"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.scheduler_cls", "field"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.worker_cls", "field"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.worker_extension_cls", "field"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.cudagraph_metrics", "field"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.distributed_executor_backend", "field"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.enable_log_requests", "field"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.disable_log_stats", "field"),
    ("vllm.utils.argparse_utils", "FlexibleArgumentParser", "class"),
    ("vllm.usage.usage_lib", "UsageContext.OPENAI_API_SERVER", "attribute"),
    ("vllm.config", "VllmConfig.additional_config", "field"),
    ("vllm.config", "VllmConfig.parallel_config", "field"),
    ("vllm.config", "VllmConfig.model_config", "field"),
    ("vllm.config", "VllmConfig.observability_config", "field"),
    ("vllm.config", "VllmConfig.speculative_config", "field"),
    ("vllm.config", "ModelConfig.is_moe", "attribute"),
    ("vllm.config", "ParallelConfig.data_parallel_size", "field"),
    ("vllm.config", "ParallelConfig.data_parallel_size_local", "field"),
    ("vllm.config", "ParallelConfig.data_parallel_rank", "field"),
    ("vllm.config", "ParallelConfig.data_parallel_external_lb", "field"),
    ("vllm.config", "ParallelConfig.data_parallel_hybrid_lb", "field"),
    ("vllm.config", "ParallelConfig.pipeline_parallel_size", "field"),
    ("vllm.config", "ParallelConfig.distributed_executor_backend", "field"),
    ("vllm.config", "ParallelConfig.worker_cls", "field"),
    ("vllm.config", "ParallelConfig.worker_extension_cls", "field"),
    ("vllm.v1.engine.async_llm", "AsyncLLM", "class"),
    ("vllm.v1.engine.async_llm", "AsyncLLM.from_vllm_config", "attribute"),
    ("vllm.v1.engine.async_llm", "AsyncLLM.collective_rpc", "attribute"),
    ("vllm.v1.engine.async_llm", "AsyncLLM.shutdown", "attribute"),
    ("vllm.v1.engine.async_llm", "AsyncLLM.errored", "attribute"),
)
VLLM_GPU_TIMING_SEAM_NAMES = (
    ("vllm.engine.arg_utils", "AsyncEngineArgs.enable_logging_iteration_details", "field"),
    ("vllm.config", "ObservabilityConfig.enable_logging_iteration_details", "field"),
    ("vllm.config", "VllmConfig.gpu_iteration_timing", "attribute"),
    ("vllm.config", "VllmConfig.max_concurrent_batches", "attribute"),
    ("vllm.v1.metrics.loggers", "StatLoggerBase", "class"),
)


# ---------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------


class _Failed(Exception):
    """A step of the launcher failed. ``reason`` is the whole failure text of the artifact."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _rejected(text: str) -> _Failed:
    return _Failed(f"{REASON_REJECTED}: {text}")


def _say(text: str) -> None:
    """Print one line of the launcher. vLLM configures logging for its own loggers, so this does not go
    through logging.

    Raises no ``Exception``. Standard error can stop taking lines, as when its reader has gone
    (``BrokenPipeError``). A line that cannot be printed must change neither the outcome of the run nor its
    result files nor the exit code: the result files carry the outcome.
    """
    try:
        print(f"[vllmbench] {text}", file=sys.stderr, flush=True)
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

    The stream keeps the bytes of the print that failed, and Python flushes ``sys.stderr`` once more when the
    process ends; a flush that fails there makes the exit status 120, whatever ``main`` returned. With a sink
    under that name the last flush succeeds.
    """
    try:
        # Opened without a ``with``: the sink is the standard error of the process from here to its end.
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    except Exception:
        pass


def _one_line(error: BaseException) -> str:
    """The text of an exception on one line, so that a reason stays one line of a log."""
    return " ".join(str(error).split())


def _described(error: BaseException) -> str:
    return f"{type(error).__name__}: {_one_line(error)}"


def _utc_now_rfc3339() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z")


class _SayHandler(logging.Handler):
    """Hands the log records of ``vllmbench_artifact`` to ``_say``, so that they carry the launcher's mark."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            _say(self.format(record))
        except Exception:
            pass


def _route_artifact_log() -> None:
    """Print what ``vllmbench_artifact`` logs, INFO and above. Without a handler Python drops its INFO lines."""
    if any(isinstance(handler, _SayHandler) for handler in artifact.logger.handlers):
        return
    artifact.logger.addHandler(_SayHandler())
    artifact.logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------------------------------------------
# Stops
# ---------------------------------------------------------------------------------------------------------------


class _StopRequested(SystemExit):
    """Raised in the main thread by the launcher's handler of SIGTERM and SIGINT.

    It subclasses ``SystemExit`` on purpose. The launcher waits for the rank files inside an asyncio event
    loop, and a signal can arrive while the loop runs a callback or a task step; asyncio lets only
    ``SystemExit`` and ``KeyboardInterrupt`` leave the loop from there, and hands any other exception to the
    loop's exception handler or stores it on the task (asyncio/events.py ``Handle._run``, asyncio/tasks.py
    ``Task.__step``). A stop is recorded as ``stopped: <what>``.
    """

    def __init__(self, what: str) -> None:
        super().__init__(what)
        self.what = what


class _SignalStops:
    """The launcher's handling of SIGTERM and SIGINT.

    While armed, the first signal raises ``_StopRequested`` once; the handler disarms itself before it raises,
    so the code that handles the stop is not interrupted a second time. While disarmed, a signal is only
    noted in ``late``. ``ignore`` ends both.
    """

    def __init__(self) -> None:
        self._armed = False
        # The signal the handler raised a stop for, or None. It is kept because a stop can be lost on its way:
        # library code may catch every exception.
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

    def ignore(self) -> None:
        """Ignore SIGTERM and SIGINT from now on, where the handler is still the launcher's."""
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
# Flags and variables of the launcher
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Options:
    """What the launcher's own flags and variables say. Nothing here comes from vLLM."""

    mode: str
    points_file: str | None
    points_sha256: str | None
    # The manifest as the scheduler re-parses it, or None for the generated grid.
    points: dict | None
    # The five sample caps after the deprecated granularity flags were translated.
    sample_caps: dict
    randomize_kda_state: bool
    hybrid_live_state: bool
    collect_imbalanced: bool
    warmup_iterations: int
    timeout: int
    max_batch_size: int | None
    timing_source: str
    # The value of --benchmark-output-path, which goes into the benchmark config.
    flag_output_path: str
    # Where the file of rank 0 goes: DYN_FPM_BENCHMARK_OUTPUT_PATH when it is set, else the value above.
    output_path: str
    # What goes to vLLM's own parser.
    vllm_argv: list[str]
    # The first bad value among the flags and variables, or None.
    rejection: str | None = None
    # Set when the output path names no file. No artifact can be written then.
    output_problem: str | None = None
    # Set when the points file is one of the result files of the run. Nothing is written then.
    input_problem: str | None = None
    # Deprecation notes of the granularity flags.
    notes: tuple[str, ...] = ()


def _build_parser() -> argparse.ArgumentParser:
    """The parser of the launcher's own flags. Abbreviations are off.

    With abbreviations on, a prefix of a launcher flag would be taken for it, and what was meant for vLLM
    would be swallowed here. Every flag has the default ``None``, which means "not given": the default then
    comes from the flag's variable, and after that from the constants of this module.
    """
    parser = argparse.ArgumentParser(
        prog="vllmbench_launcher.py",
        allow_abbrev=False,
        description=(
            "Run AISim's vLLM self-benchmark: build vLLM's engine, let the scheduler measure the benchmark "
            "points and write the result files. Every flag that is not listed here goes to vLLM's own engine "
            "argument parser."
        ),
        epilog=(
            "--scheduler-cls is a flag of vLLM; leave it out, the launcher sets the benchmark's scheduler "
            f"({SCHEDULER_CLS}). A value that does not name {SCHEDULER_CLS_NAME} is refused. One that does "
            "must be a subclass of that class, which the launcher cannot check, because it does not load the "
            "class: a class that is no subclass runs no benchmark and writes no rank file, and the run ends "
            f"with {REASON_TIMEOUT} (exit code {EXIT_FAILED}) once --benchmark-timeout and the "
            f"{artifact.BENCHMARK_SOFT_TIMEOUT_GRACE_SECONDS} s of grace after it have passed."
        ),
    )
    parser.add_argument(
        "--benchmark-mode",
        choices=BENCHMARK_MODES,
        default=None,
        help="required: prefill, decode or agg (the prefill points, then the decode points)",
    )
    parser.add_argument("--benchmark-points-file", default=None, help="points manifest; replaces the generated grid")
    for name, default in _CAP_DEFAULTS.items():
        parser.add_argument(
            f"--{name.replace('_', '-')}", type=int, default=None, help=f"sample cap, default {default}"
        )
    for name, replacement in _LEGACY_CAPS.items():
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            type=int,
            default=None,
            help=f"deprecated; use --{replacement.replace('_', '-')}",
        )
    parser.add_argument(
        "--benchmark-randomize-kda-state",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="initialize private KDA/Mamba decode benchmark states with bounded random values",
    )
    parser.add_argument(
        "--benchmark-hybrid-live-state",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="hybrid models: run the real-KV decode warm-up with recurrent-state groups forked from live state",
    )
    parser.add_argument(
        "--benchmark-collect-imbalanced",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="also measure the manifest's batches whose requests differ in length",
    )
    parser.add_argument(
        "--benchmark-warmup-iterations",
        type=int,
        default=None,
        help=f"warm-up iterations before the benchmark, default {DEFAULT_WARMUP_ITERATIONS}",
    )
    parser.add_argument("--benchmark-output-path", default=None, help=f"rank file, default {DEFAULT_OUTPUT_PATH}")
    parser.add_argument(
        "--benchmark-timeout",
        type=int,
        default=None,
        help=f"soft limit in seconds for the benchmark, default {DEFAULT_TIMEOUT_SECONDS}",
    )
    parser.add_argument(
        "--benchmark-max-batch-size",
        type=int,
        default=None,
        help="cap of the decode batch-size axis; the engine's own limits are not changed",
    )
    parser.add_argument(
        "--benchmark-timing-source",
        choices=TIMING_SOURCES,
        default=None,
        help=(
            f"{TIMING_SOURCE_AUTO} (default): vLLM's GPU iteration timing when it is available, else the host "
            f"clock; {TIMING_SOURCE_CUDA_EVENT}: GPU iteration timing or the run fails; {TIMING_SOURCE_HOST}: "
            "the host clock"
        ),
    )
    parser.add_argument(POWER_FLAG, type=float, default=None, help="not supported: this producer measures no power")
    return parser


def _load_explicit_benchmark_points(self: Any) -> None:
    self._benchmark_points = None
    if self.benchmark_points_file is None:
        return
    if self.benchmark_mode is None:
        raise ValueError("--benchmark-points-file requires --benchmark-mode")

    # The manifest schema needs pydantic, which a vLLM image has.
    points = importlib.import_module("vllmbench_points")
    self._benchmark_points = points.load_benchmark_points_file(self.benchmark_points_file)


def _resolve_legacy_benchmark_sampling(self: Any) -> None:
    if self.benchmark_mode is None or self._benchmark_points is not None:
        return

    mappings = (
        (
            "benchmark_prefill_granularity",
            "prefill_max_new_token_samples",
            64,
            True,
        ),
        (
            "benchmark_prefill_kv_read_granularity",
            "prefill_max_kv_read_token_samples",
            16,
            True,
        ),
        (
            "benchmark_prefill_batch_granularity",
            "prefix_max_batch_size_samples",
            3,
            False,
        ),
        (
            "benchmark_decode_length_granularity",
            "decode_max_kv_read_token_samples",
            128,
            True,
        ),
        (
            "benchmark_decode_batch_granularity",
            "decode_max_batch_size_samples",
            128,
            True,
        ),
    )
    for (
        legacy_name,
        replacement_name,
        replacement_default,
        needs_endpoints,
    ) in mappings:
        legacy_value = getattr(self, legacy_name)
        if legacy_value is None:
            continue
        if not 1 <= legacy_value <= 1024:
            raise ValueError(f"--{legacy_name.replace('_', '-')} must be between 1 and 1024")
        replacement_value = getattr(self, replacement_name)
        replacement_explicit = getattr(self, f"{replacement_name}_explicit", False)
        if replacement_explicit or replacement_value != replacement_default:
            raise ValueError(
                f"cannot combine --{legacy_name.replace('_', '-')} with --{replacement_name.replace('_', '-')}"
            )
        mapped_value = max(2, legacy_value) if needs_endpoints else legacy_value
        detail = (
            " Legacy value 1 maps to 2 so both axis endpoints are retained."
            if needs_endpoints and legacy_value == 1
            else ""
        )
        _warn_deprecated(
            self,
            f"--{legacy_name.replace('_', '-')} is deprecated; use "
            f"--{replacement_name.replace('_', '-')} instead.{detail}",
        )
        setattr(self, replacement_name, mapped_value)


def _validate_benchmark_sampling(self: Any) -> None:
    if self.benchmark_hybrid_live_state and self.benchmark_randomize_kda_state:
        raise ValueError("--benchmark-hybrid-live-state and --benchmark-randomize-kda-state are mutually exclusive")
    if self.benchmark_hybrid_live_state and self.benchmark_mode not in (
        "decode",
        "agg",
    ):
        raise ValueError("--benchmark-hybrid-live-state requires --benchmark-mode decode or agg")
    if self.benchmark_randomize_kda_state and self.benchmark_mode not in (
        "decode",
        "agg",
    ):
        raise ValueError("--benchmark-randomize-kda-state requires --benchmark-mode decode or agg")
    if self.benchmark_mode is None:
        return
    if self._benchmark_points is None:
        uniform_limits = (
            "prefill_max_new_token_samples",
            "prefill_max_kv_read_token_samples",
            "decode_max_kv_read_token_samples",
            "decode_max_batch_size_samples",
        )
        for name in uniform_limits:
            if getattr(self, name) < 2:
                raise ValueError(f"--{name.replace('_', '-')} must be at least 2")
        if self.prefix_max_batch_size_samples < 1:
            raise ValueError("--prefix-max-batch-size-samples must be positive")
    if self.benchmark_warmup_iterations < 0:
        raise ValueError("--benchmark-warmup-iterations must be non-negative")
    if self.benchmark_timeout <= 0:
        raise ValueError("--benchmark-timeout must be positive")


def _warn_deprecated(config: Any, message: str) -> None:
    config.notes.append(message)
    warnings.warn(message, DeprecationWarning, stacklevel=3)


def _same_file(first: str, second: str) -> bool:
    """Whether two paths name one file: the file itself when both exist, else where the paths resolve to."""
    try:
        return os.path.samefile(first, second)
    except OSError:
        return os.path.realpath(first) == os.path.realpath(second)


def _is_result_file(output_path: str, path: str) -> bool:
    """Whether ``path`` has the name of a result file of a run with this output path.

    The number of data-parallel ranks is known only once vLLM has built its config, so the rank file of every
    rank counts, with the merged file and the worker-probe sidecar that go with each first rank.
    """
    if _same_file(path, output_path):
        return True
    stem, extension = os.path.splitext(os.path.basename(output_path))
    name = re.compile(re.escape(stem) + r"(_dp[1-9][0-9]*)?(_merged(_worker_probe)?)?" + re.escape(extension))
    beside = _same_file(os.path.dirname(path) or os.curdir, os.path.dirname(output_path) or os.curdir)
    return beside and name.fullmatch(os.path.basename(path)) is not None


def _read_options(argv: list[str], environ: Mapping[str, str]) -> _Options:
    """Read the launcher's flags and variables. ``argparse`` errors exit 2; other bad values are kept as text.

    ``environ`` is the process environment; it is an argument so that the reading can be tested.
    """
    parser = _build_parser()
    flags, rest = parser.parse_known_args(argv)
    problems: list[str] = []

    def text_value(dest: str, default: str | None) -> str | None:
        value = getattr(flags, dest)
        if value is None:
            value = environ.get(_FLAG_VARIABLES[dest])
        return default if value is None else value

    def int_value(dest: str, default: int | None) -> int | None:
        value = getattr(flags, dest)
        variable = _FLAG_VARIABLES[dest]
        if value is None and variable in environ:
            try:
                value = int(environ[variable])
            except ValueError:
                problems.append(f"{variable}={environ[variable]!r} is not an integer")
        return default if value is None else value

    def switch_value(dest: str) -> bool:
        value = getattr(flags, dest)
        if value is None:
            value = environ.get(_FLAG_VARIABLES[dest], "").strip().lower() in _TRUE_WORDS
        return value

    def given(dest: str) -> bool:
        return getattr(flags, dest) is not None or _FLAG_VARIABLES[dest] in environ

    # The mode is required here; in Dynamo's vLLM worker it is optional, because that worker also serves.
    # Without a mode no artifact can be written. A missing mode ends as an argparse error does; an unknown
    # value of the variable, which argparse never sees, is refused with the launcher's own exit code.
    mode = text_value("benchmark_mode", None)
    if mode is None:
        parser.error(
            f"--benchmark-mode is required (or {_FLAG_VARIABLES['benchmark_mode']}): {', '.join(BENCHMARK_MODES)}"
        )
    if mode not in BENCHMARK_MODES:
        _say(
            f"FAILED: {REASON_REJECTED}: {_FLAG_VARIABLES['benchmark_mode']}={mode!r}: "
            f"choose from {', '.join(BENCHMARK_MODES)}"
        )
        _say("no result file was written: an artifact needs the mode")
        raise SystemExit(EXIT_REJECTED)

    # The power window: zero means off, as in Dynamo, and is accepted. Any other value asks for a
    # measurement this producer does not make.
    power_window = flags.benchmark_power_window_s
    power_source = POWER_FLAG
    if power_window is None and _FLAG_VARIABLES["benchmark_power_window_s"] in environ:
        power_source = _FLAG_VARIABLES["benchmark_power_window_s"]
        try:
            power_window = float(environ[power_source])
        except ValueError:
            problems.append(f"{power_source}={environ[power_source]!r} is not a number")
    if power_window is not None and power_window != 0:
        problems.append(f"{power_source} {_POWER_REFUSAL}")

    timing_source = flags.benchmark_timing_source
    if timing_source is None:
        variable = _FLAG_VARIABLES["benchmark_timing_source"]
        timing_source = environ.get(variable, "").strip().lower() or TIMING_SOURCE_AUTO
        if timing_source not in TIMING_SOURCES:
            problems.append(f"{variable}={environ[variable]!r}: choose from {', '.join(TIMING_SOURCES)}")
            timing_source = TIMING_SOURCE_AUTO

    override = environ.get(ENV_COLLECT_IMBALANCED_OVERRIDE)
    if override is not None and override.strip().lower() not in (*_TRUE_WORDS, *_FALSE_WORDS):
        # The scheduler lets this variable decide over the flag and refuses a value that is not a boolean
        # word; refused here, the refusal costs no model load.
        problems.append(f"{ENV_COLLECT_IMBALANCED_OVERRIDE}={override!r} is not a boolean")

    # DYN_FPM_BENCHMARK_OUTPUT_PATH wins over the flag and its own variable, in the scheduler and here.
    flag_output_path = text_value("benchmark_output_path", DEFAULT_OUTPUT_PATH)
    if ENV_OUTPUT_PATH in environ:
        output_path, output_source = environ[ENV_OUTPUT_PATH], ENV_OUTPUT_PATH
    else:
        output_path, output_source = flag_output_path, "--benchmark-output-path"
    output_problem = None
    if not output_path or output_path.endswith(("/", os.sep)) or not os.path.basename(output_path):
        output_problem = f"{output_source} {output_path!r} names no file"
    elif os.path.isdir(output_path):
        output_problem = f"{output_source} {output_path!r} is a directory"

    # The same three steps, in the same order, as the validation of Dynamo's worker configuration.
    config = SimpleNamespace(
        benchmark_mode=mode,
        benchmark_points_file=text_value("benchmark_points_file", None),
        _benchmark_points=None,
        benchmark_randomize_kda_state=switch_value("benchmark_randomize_kda_state"),
        benchmark_hybrid_live_state=switch_value("benchmark_hybrid_live_state"),
        benchmark_collect_imbalanced=switch_value("benchmark_collect_imbalanced"),
        benchmark_warmup_iterations=int_value("benchmark_warmup_iterations", DEFAULT_WARMUP_ITERATIONS),
        benchmark_timeout=int_value("benchmark_timeout", DEFAULT_TIMEOUT_SECONDS),
        benchmark_max_batch_size=int_value("benchmark_max_batch_size", None),
        notes=[],
    )
    for name, default in _CAP_DEFAULTS.items():
        setattr(config, name, int_value(name, default))
        setattr(config, f"{name}_explicit", given(name))
    for name in _LEGACY_CAPS:
        setattr(config, name, int_value(name, None))

    input_problem = None
    points_file = config.benchmark_points_file
    points_sha256 = None
    if points_file is not None and output_problem is None and _is_result_file(output_path, points_file):
        # The launcher deletes the result files of an earlier run and writes its own, a failed one for a
        # refused launch too. A points file under one of those names would be lost.
        input_problem = f"--benchmark-points-file {points_file!r} is one of the result files of the run"
    try:
        _load_explicit_benchmark_points(config)
        _resolve_legacy_benchmark_sampling(config)
        _validate_benchmark_sampling(config)
    except ValueError as error:
        problems.append(_one_line(error))
    except ImportError as error:
        problems.append(f"--benchmark-points-file {points_file!r} cannot be read: {_described(error)}")
    if config.benchmark_max_batch_size is not None and config.benchmark_max_batch_size < 1:
        # Dynamo's worker leaves this value to the scheduler, which refuses it inside EngineCore.
        problems.append("--benchmark-max-batch-size must be positive")
    points = None
    if config._benchmark_points is not None:
        # exclude_none so a v1 manifest round-trips as itself: the v3
        # optional fields (partition, rows) would otherwise be dumped as
        # nulls the operator never wrote, into a config the scheduler
        # re-parses.
        points = config._benchmark_points.model_dump(mode="json", exclude_none=True)
        try:
            points_sha256 = hashlib.sha256(Path(points_file).read_bytes()).hexdigest()
        except OSError as error:
            problems.append(f"--benchmark-points-file {points_file!r}: {_one_line(error)}")

    return _Options(
        mode=mode,
        points_file=points_file,
        points_sha256=points_sha256,
        points=points,
        sample_caps={name: getattr(config, name) for name in _CAP_DEFAULTS},
        randomize_kda_state=config.benchmark_randomize_kda_state,
        hybrid_live_state=config.benchmark_hybrid_live_state,
        collect_imbalanced=config.benchmark_collect_imbalanced,
        warmup_iterations=config.benchmark_warmup_iterations,
        timeout=config.benchmark_timeout,
        max_batch_size=config.benchmark_max_batch_size,
        timing_source=timing_source,
        flag_output_path=flag_output_path,
        output_path=output_path,
        vllm_argv=list(rest),
        rejection=problems[0] if problems else None,
        output_problem=output_problem,
        input_problem=input_problem,
        notes=tuple(config.notes),
    )


# ---------------------------------------------------------------------------------------------------------------
# vLLM: version, timing source, engine arguments, engine config
# ---------------------------------------------------------------------------------------------------------------

_RELEASE_NUMBERS = re.compile(r"^v?(\d+(?:\.\d+)*)")


def release_numbers(version: str) -> tuple[int, ...] | None:
    """The leading release numbers of a version text, at least three of them, or None when it has none."""
    match = _RELEASE_NUMBERS.match(version.strip())
    if match is None:
        return None
    numbers = tuple(int(part) for part in match.group(1).split("."))
    return numbers + (0,) * (3 - len(numbers))


def _vllm_version() -> str:
    import vllm

    return str(vllm.__version__)


def _check_version(version: str, facts: dict) -> None:
    """Refuse a vLLM release the scheduler has no branches for, and say when a release was not tested."""
    facts["vllm_version"] = version
    facts["tested_versions"] = list(TESTED_VERSIONS)
    facts["vllm_version_tested"] = version in TESTED_VERSIONS
    numbers = release_numbers(version)
    if numbers is not None and numbers < MIN_SUPPORTED_VERSION:
        floor = ".".join(str(part) for part in MIN_SUPPORTED_VERSION)
        raise _rejected(f"vLLM {version} is older than {floor}, the oldest release the benchmark supports")
    if version not in TESTED_VERSIONS:
        _say(f"vLLM {version} is not a tested version (tested: {', '.join(TESTED_VERSIONS)}); the run goes on")


@dataclasses.dataclass(frozen=True)
class _Timing:
    """Whether the launcher asks the engine for GPU iteration timing, and why not when it does not."""

    requested: str
    enabled: bool
    reason: str | None
    # What a run that requires GPU timing fails with, or None when it may go on.
    failure: str | None


def _decide_timing(requested: str, version: str, vllm_config: Any | None = None) -> _Timing:
    """Decide whether the engine is asked for GPU iteration timing.

    Called with the version alone before vLLM's config exists, and again with the config, whose own gate
    (``VllmConfig.gpu_iteration_timing``) then counts as well. The engine this launcher builds always
    collects stats. The decision is ``vllmbench_timing.decide_timing_source``, which the scheduler calls
    too, with the same facts.
    """
    facts = {} if vllm_config is None else {"collect_stats": True, **timing_module.gate_facts(vllm_config)}
    decision = timing_module.decide_timing_source(requested, version, **facts)
    return _Timing(requested, bool(decision.enabled), decision.reason, timing_module.timing_failure(decision))


def _parse_engine_args(vllm_argv: list[str]) -> Any:
    """vLLM's engine arguments for every flag that is not the launcher's, from vLLM's own parser."""
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    try:
        parser = FlexibleArgumentParser(prog="vllmbench_launcher.py", add_help=False)
        AsyncEngineArgs.add_cli_args(parser, async_args_only=False)
        return AsyncEngineArgs.from_cli_args(parser.parse_args(vllm_argv))
    except _StopRequested:
        raise
    except SystemExit as error:
        # vLLM's parser ends the process for an unknown flag, after it has printed its usage. The run exists
        # by now, so this is written as a failed artifact like every other refusal.
        raise _rejected(
            f"vLLM's argument parser exited with status {error.code!r}; its message is on stderr"
        ) from error
    except _VLLM_REFUSALS as error:
        raise _rejected(
            f"vLLM raised {type(error).__name__} while parsing its arguments: {_one_line(error)}"
        ) from error


def _apply_benchmark_engine_args(
    options: _Options, engine_config: Any, environ: Mapping[str, str], timing: _Timing, facts: dict
) -> dict:
    """Set what the benchmark needs on vLLM's engine arguments and return the benchmark config.

    The config travels to the scheduler with ``vllm_config.additional_config``. Its keys are the
    ones Dynamo's worker passes, without the power window and with ``timing_source``, the requested timing
    source.
    """
    defaults: dict[str, Any] = {"enable_log_requests": False}

    # vLLM attaches the observed dispatch to ModelRunnerOutput without GPU
    # timing or synchronization. Enable it before model workers are created,
    # unless the user already did. A vLLM without the option has nothing to enable.
    cudagraph_metrics_auto_enabled = hasattr(engine_config, "cudagraph_metrics") and not engine_config.cudagraph_metrics
    if cudagraph_metrics_auto_enabled:
        defaults["cudagraph_metrics"] = True
    existing_cls = getattr(engine_config, "scheduler_cls", None)
    if existing_cls is None:
        defaults["scheduler_cls"] = SCHEDULER_CLS
    elif SCHEDULER_CLS_NAME not in str(existing_cls):
        raise ValueError(
            f"--benchmark-mode requires {SCHEDULER_CLS_NAME} but "
            f"--scheduler-cls is set to '{existing_cls}'. Either remove "
            f"--scheduler-cls or use a subclass of {SCHEDULER_CLS_NAME}."
        )
    if environ.get(ENV_GC_POLICY, "").strip().lower() == "freeze":
        worker_extension_cls = GC_WORKER_EXTENSION
        existing_ext = getattr(engine_config, "worker_extension_cls", None)
        if not existing_ext:
            defaults["worker_extension_cls"] = worker_extension_cls
        elif str(existing_ext) != worker_extension_cls:
            raise ValueError(
                f"{ENV_GC_POLICY} requires "
                f"worker_extension_cls='{worker_extension_cls}' so model "
                f"workers apply the GC policy, but --worker-extension-cls "
                f"is set to '{existing_ext}'. Remove it or unset "
                f"{ENV_GC_POLICY}."
            )
    if not (defaults.get("worker_extension_cls") or getattr(engine_config, "worker_extension_cls", None)):
        # After the benchmark the launcher calls this class's engine probe in
        # every model worker by name: vLLM's engine-core client cannot carry
        # a callable. The GC extension above inherits it; another user
        # class is kept, and the launcher then skips the call.
        defaults["worker_extension_cls"] = BENCHMARK_WORKER_EXTENSION
    if options.randomize_kda_state:
        if engine_config.worker_cls not in ("auto", RANDOM_KDA_WORKER):
            raise ValueError("Random KDA benchmarking requires the standard --worker-cls auto")
        defaults["worker_cls"] = RANDOM_KDA_WORKER
    configured_extension = defaults.get("worker_extension_cls") or getattr(engine_config, "worker_extension_cls", None)
    worker_extension_installed = configured_extension in (
        BENCHMARK_WORKER_EXTENSION,
        GC_WORKER_EXTENSION,
    )

    # A command that names no executor backend gets the model worker in a process of its own, so that a
    # stand-alone run is measured as a cell of AISim's collector is (``_record_executor_backend`` says what
    # the in-process executor does to the host clock). The parsed argument is asked, not the command line:
    # vLLM's parser takes the flag abbreviated, with underscores and from a config file. A backend the
    # command names is kept.
    executor_backend_defaulted = (
        hasattr(engine_config, "distributed_executor_backend") and engine_config.distributed_executor_backend is None
    )
    if executor_backend_defaulted:
        defaults["distributed_executor_backend"] = DEFAULT_EXECUTOR_BACKEND

    # Iteration details are asked for exactly when the timing source may be the GPU. On the host clock the
    # option is switched off even when the command set it: with it vLLM times the model steps with CUDA
    # events or, where its timing gate is off, makes an untimed record of every scheduler step, and a
    # host-clock run uses neither.
    details_requested_by_command = bool(getattr(engine_config, "enable_logging_iteration_details", False))
    if hasattr(engine_config, "enable_logging_iteration_details"):
        defaults["enable_logging_iteration_details"] = timing.enabled
    if details_requested_by_command and not timing.enabled:
        _say(
            "--enable-logging-iteration-details is switched off: the benchmark runs on the host clock "
            f"({timing.reason})"
        )

    benchmark_config: dict[str, Any] = {
        "mode": options.mode,
        "randomize_kda_state": options.randomize_kda_state,
        "hybrid_live_state": options.hybrid_live_state,
        "warmup_iterations": options.warmup_iterations,
        "output_path": options.flag_output_path,
        "timeout": options.timeout,
        "max_batch_size": options.max_batch_size,
        "collect_imbalanced": options.collect_imbalanced,
        "timing_source": options.timing_source,
        # Not a field of the scheduler's benchmark config (the scheduler drops unknown keys): it
        # tells the launcher whether the model workers load one of the benchmark's
        # extension classes, the only kind it can call by name.
        "worker_extension_installed": worker_extension_installed,
    }
    if configured_extension and not worker_extension_installed:
        # So the launcher can name the user's class when it skips the call.
        benchmark_config["user_worker_extension_cls"] = configured_extension
    if cudagraph_metrics_auto_enabled:
        benchmark_config["cudagraph_metrics_auto_enabled"] = True
    if options.points is not None:
        benchmark_config["points"] = options.points
    else:
        benchmark_config.update(options.sample_caps)

    for key, value in defaults.items():
        if hasattr(engine_config, key):
            setattr(engine_config, key, value)
    facts["engine"] = {
        "scheduler_cls": str(getattr(engine_config, "scheduler_cls", None)),
        "worker_cls": str(getattr(engine_config, "worker_cls", None)),
        "worker_extension_cls": str(configured_extension) if configured_extension else None,
        "cudagraph_metrics_auto_enabled": cudagraph_metrics_auto_enabled,
        "iteration_details": bool(getattr(engine_config, "enable_logging_iteration_details", False)),
        # What the engine arguments ask for. ``_record_executor_backend`` puts the backend of the config vLLM
        # built in its place.
        "distributed_executor_backend": _backend_text(getattr(engine_config, "distributed_executor_backend", None)),
        "distributed_executor_backend_defaulted": executor_backend_defaulted,
    }
    return benchmark_config


def _backend_text(backend: object) -> str | None:
    """An executor backend as text: vLLM's word, or the path of an executor class."""
    if backend is None:
        return None
    if isinstance(backend, type):
        return f"{backend.__module__}.{backend.__qualname__}"
    return str(backend)


def _runs_worker_in_engine_core(vllm_config: Any, backend: str | None) -> bool:
    """Whether the executor of this config runs the model worker inside EngineCore's process.

    The class vLLM will use is asked (v1/executor/abstract.py ``Executor.get_class``, the lookup
    ``AsyncLLM.from_vllm_config`` makes in this process too): ``UniProcExecutor`` or a subclass of it, which
    is what ``uni``, ``external_launcher`` and the import path of such a class resolve to. Where the class
    cannot be looked up, the backend's word decides.
    """
    try:
        from vllm.v1.executor.abstract import Executor
        from vllm.v1.executor.uniproc_executor import UniProcExecutor

        return issubclass(Executor.get_class(vllm_config), UniProcExecutor)
    except Exception:
        return backend in IN_PROCESS_EXECUTOR_BACKENDS


def _record_executor_backend(vllm_config: Any, facts: dict) -> None:
    """Record the executor backend of the config vLLM built, and warn once when it is an in-process one.

    The warning is about the host clock only. The scheduler's host-clock time of a step is the interval
    between two model outputs. EngineCore schedules and submits the next step before it takes the output of
    the step before it (v1/engine/core.py ``EngineCore.step_with_batch_queue``), and the in-process executor
    runs a submitted step in the thread that submits it (v1/executor/uniproc_executor.py
    ``UniProcExecutor.collective_rpc``), so the interval of a step holds the submission of the step that
    follows it. Nothing follows the last step of a decode point, which is the step the point's ``wall_time``
    is taken from: its interval holds no submission and can read short, by no more than the host time that
    submits a step. ``gpu_time`` is measured in the worker between CUDA events and does not depend on the
    executor; whether the run has it is decided after this warning, and vLLM times no step under
    ``external_launcher``.
    """
    backend = _backend_text(getattr(vllm_config.parallel_config, "distributed_executor_backend", None))
    facts["engine"]["distributed_executor_backend"] = backend
    if _runs_worker_in_engine_core(vllm_config, backend):
        _say(
            f"WARNING: --distributed-executor-backend {backend} runs the model worker inside EngineCore. The "
            "host-clock wall_time of the last step of a decode point then holds no submission of a following "
            "step and can read short, by no more than the host time that submits a step; gpu_time, where the "
            f"run has it, is not affected. Without the flag the launcher uses {DEFAULT_EXECUTOR_BACKEND}, as "
            "AISim's collector does"
        )


def _create_engine_config(engine_args: Any) -> Any:
    """vLLM's engine config, with the usage context of ``vllm serve``.

    The usage context is not a label only: vLLM takes the defaults of ``max_num_seqs`` and
    ``max_num_batched_tokens`` from it (engine/arg_utils.py
    ``_set_default_max_num_seqs_and_batched_tokens_args``), and the benchmark's grid follows those limits.
    """
    from vllm.usage.usage_lib import UsageContext

    try:
        return engine_args.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
    except _VLLM_REFUSALS as error:
        raise _rejected(
            f"vLLM raised {type(error).__name__} while building its engine config: {_one_line(error)}"
        ) from error


def _refuse_unsupported(vllm_config: Any, mode: str) -> None:
    """Refuse the setups the benchmark does not cover, before the engine is built.

    The scheduler refuses the first two again in EngineCore, where a refusal ends the engine start with the
    reason in the engine's log only.
    """
    if mode in {"decode", "agg"} and getattr(vllm_config, "speculative_config", None) is not None:
        raise _rejected(
            "decode self-benchmarking does not yet support speculative "
            "decoding because its CUDA graph key also depends on the "
            "decode query length"
        )
    if mode in {"decode", "agg"} and getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1) > 1:
        raise _rejected(
            "decode self-benchmarking does not yet support pipeline "
            "parallelism: the steady-state step neither returns sampled "
            "tokens through new_token_ids (required by non-last PP "
            "stages) nor honors the pp_size decode cadence"
        )
    # Dense DP ranks are independent vLLM engines and cannot synchronize a
    # multi-rank self-benchmark. Reject before AsyncLLM starts those engines.
    if vllm_config.parallel_config.data_parallel_size > 1 and not vllm_config.model_config.is_moe:
        raise _rejected(
            "--benchmark-mode cannot be combined with --data-parallel-size "
            f"{vllm_config.parallel_config.data_parallel_size} on a dense "
            "(non-MoE) model. The attention-DP self-benchmark requires an MoE "
            "model because vLLM runs dense data-parallel ranks as independent "
            "engines. Use --data-parallel-size 1 or benchmark an MoE model."
        )


def _record_order_hazard(vllm_config: Any) -> str | None:
    """Why the iteration records of this engine can reach the scheduler out of order, or None.

    With data-parallel ranks, EngineCore runs a dummy batch in every pass of its loop that executed no step,
    and publishes the records that batch returns at once (v1/engine/core.py ``DPEngineCoreProc.run_busy_loop``,
    ``EngineCoreProc.execute_dummy_batch``). With a batch queue of two, such a pass has taken the reply of
    the earlier step from the queue before the dummy batch runs. With a deeper queue
    (``VllmConfig.max_concurrent_batches``: ``pipeline_parallel_size + async_scheduling_depth - 1``) a pass
    can return while that reply still waits in the queue (``EngineCore.step_with_batch_queue``), and the
    dummy batch's records, which are later ones, arrive first. The scheduler pairs records with steps in
    index order and takes a gap as a missing record, so GPU timing would turn invalid.
    """
    data_parallel_size = int(getattr(vllm_config.parallel_config, "data_parallel_size", 1) or 1)
    try:
        batches = int(vllm_config.max_concurrent_batches)
    except (AttributeError, TypeError, ValueError):
        return None
    if data_parallel_size > 1 and batches > 2:
        return (
            f"--data-parallel-size {data_parallel_size} with {batches} concurrent batches "
            "(--async-scheduling-depth above 2, or pipeline parallelism): the iteration records of a dummy "
            "batch can overtake those of an earlier step, and GPU iteration timing would turn invalid"
        )
    return None


def _make_importable(environ: MutableMapping[str, str]) -> str:
    """Let the processes vLLM starts import the benchmark's modules, and return their directory.

    vLLM resolves the scheduler class in EngineCore and the worker class and extension in every worker
    process, by qualified name. A process started with ``spawn`` gets the ``sys.path`` of its parent, and
    one started another way reads ``PYTHONPATH``; the directory goes to the END of both, so that it shadows
    nothing.
    """
    directory = os.path.dirname(os.path.abspath(__file__))
    if directory not in sys.path:
        sys.path.append(directory)
    entries = [entry for entry in environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    if directory not in entries:
        environ["PYTHONPATH"] = os.pathsep.join([*entries, directory])
    return directory


def _quiet_stat_logger_factory() -> Any:
    """A stat logger class that drops what it is given.

    vLLM's ``AsyncLLM`` makes the engine collect stats when it is built with stat logging or with a custom
    stat logger, and it adds its default loggers only for the former (v1/engine/async_llm.py
    ``AsyncLLM.__init__``). Its logging stat logger prints one INFO line for every iteration record
    (v1/metrics/loggers.py ``LoggingStatLogger._log_iteration``). Built with this class and without stat
    logging, the engine collects stats and prints none of those lines.
    """
    from vllm.v1.metrics.loggers import StatLoggerBase

    class QuietStatLogger(StatLoggerBase):
        def __init__(self, vllm_config: Any, engine_index: int = 0) -> None:
            self.engine_index = engine_index

        def record(self, *args: Any, **kwargs: Any) -> None:
            pass

        def log_engine_initialized(self) -> None:
            pass

    return QuietStatLogger


def _engine_kwargs(vllm_config: Any, timing: _Timing) -> dict:
    """The arguments ``AsyncLLM.from_vllm_config`` is called with, beside the config.

    On the host clock they are those of Dynamo's worker: stat logging on, which makes the scheduler collect
    stats, and no custom stat logger. With iteration details the default loggers are left out
    (``_quiet_stat_logger_factory``).
    """
    from vllm.usage.usage_lib import UsageContext

    kwargs: dict[str, Any] = {
        "vllm_config": vllm_config,
        "usage_context": UsageContext.OPENAI_API_SERVER,
        "enable_log_requests": False,
    }
    if timing.enabled:
        kwargs.update(stat_loggers=[_quiet_stat_logger_factory()], disable_log_stats=True)
    else:
        kwargs.update(stat_loggers=[], disable_log_stats=False)
    return kwargs


def _build_engine(vllm_config: Any, timing: _Timing) -> Any:
    """Build vLLM's engine in this process: an ``AsyncLLM`` whose EngineCore runs in a subprocess.

    Called inside a running event loop, so that the engine's output handler starts with it and takes what
    EngineCore sends while the scheduler runs the benchmark.
    """
    from vllm.v1.engine.async_llm import AsyncLLM

    try:
        return AsyncLLM.from_vllm_config(**_engine_kwargs(vllm_config, timing))
    except _BUILD_REFUSALS as error:
        raise _rejected(f"vLLM raised {type(error).__name__} while building the engine: {_one_line(error)}") from error
    except Exception as error:
        raise _Failed(f"{REASON_ENGINE}: the engine build raised {_described(error)}") from error


def _engine_shutdown_timeout(vllm_config: Any) -> float:
    """Seconds EngineCore gets to exit before vLLM force-kills it."""
    if getattr(vllm_config, "shutdown_timeout", 0) > 0:
        return float(vllm_config.shutdown_timeout)
    # Forwarding vLLM's default 0 would SIGKILL EngineCore and its TP workers at
    # once; VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS (or ROCm's 15 s) still wins.
    try:
        from vllm.v1.engine.utils import get_engine_process_shutdown_timeout
    except ImportError:
        return _ENGINE_CLEANUP_WINDOW_S
    window = get_engine_process_shutdown_timeout(0, 0)
    return window if window else _ENGINE_CLEANUP_WINDOW_S


def _abort_at_shutdown(run: _Run, vllm_config: Any) -> None:
    """Make EngineCore abort at a shutdown, and keep the command's ``--shutdown-timeout`` as the exit window.

    With a positive ``shutdown_timeout`` vLLM drains at a shutdown: EngineCore keeps stepping for as long as
    its scheduler has work and finishes no request (v1/engine/core.py ``EngineCoreProc._handle_shutdown``).
    This engine serves no request, and the benchmark's scheduler has work until its sweep is over, so a stop
    of the launcher would let the sweep run on and write a complete rank file after the launcher has reported
    the stop. With 0, vLLM finishes every request at once, and the scheduler ends the benchmark with a failed
    rank file. The seconds the engine processes get to exit are taken from the config first.
    """
    run.shutdown_window = _engine_shutdown_timeout(vllm_config)
    requested = getattr(vllm_config, "shutdown_timeout", 0)
    if requested:
        vllm_config.shutdown_timeout = 0
        _say(
            f"--shutdown-timeout {requested:g}: the engine has no request to drain, so EngineCore is told to "
            f"abort at a shutdown; its processes get {run.shutdown_window:g} s to exit"
        )


def _engine_failure(engine: Any) -> str | None:
    """None while the engine lives, else what vLLM says about it.

    ``AsyncLLM.errored`` is true when an EngineCore process ended or when the engine's output handler, the
    task that takes what EngineCore sends, is done. In the second case the exception of the task is the
    cause, and it is named.
    """
    try:
        errored = bool(engine.errored)
    except Exception as error:
        return f"the engine cannot be asked whether it lives: {_described(error)}"
    if not errored:
        return None
    try:
        handler = getattr(engine, "output_handler", None)
        if handler is not None and handler.done() and not handler.cancelled() and handler.exception() is not None:
            return f"the engine's output handler ended with {_described(handler.exception())}"
    except Exception:
        pass
    return "vLLM reports the engine as dead"


# ---------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class _Run:
    """What the launcher knows about the run so far, for the result files and the exit code."""

    options: _Options
    run_id: str
    started_at: str
    started_monotonic: float
    # Facts for the ``launcher`` entry of the merged file and for the producer block of a failed artifact.
    facts: dict = dataclasses.field(default_factory=dict)
    # The data-parallel ranks this launcher owns and their files. Until vLLM's config exists the launcher
    # knows the output path only.
    dp_ranks: list[int] = dataclasses.field(default_factory=lambda: [0])
    dp_size: int = 1
    rank_paths: list[Path] = dataclasses.field(default_factory=list)
    vllm_config: Any = None
    # Seconds the engine processes get to exit at the shutdown (``_abort_at_shutdown``), or None before the
    # engine config exists.
    shutdown_window: float | None = None
    engine: Any = None
    engine_down: bool = False
    merged: dict | None = None
    merged_path: Path | None = None
    reason: str | None = None

    def record_failure(self, reason: str) -> None:
        """Keep the first failure: what follows it is usually its consequence."""
        if self.reason is None:
            self.reason = reason


def _benchmark_config_block(options: _Options) -> dict:
    """The ``config`` block of a failed artifact the launcher writes: the settings the scheduler would record."""
    return {
        "randomize_kda_state": options.randomize_kda_state,
        "hybrid_live_state": options.hybrid_live_state,
        "warmup_iterations": options.warmup_iterations,
        "output_path": options.flag_output_path,
        "timeout": options.timeout,
        **options.sample_caps,
        "max_batch_size": options.max_batch_size,
        "collect_imbalanced": options.collect_imbalanced,
        "timing_source": options.timing_source,
    }


def _shutdown_engine(run: _Run) -> None:
    """Shut the engine down once. A failure of the shutdown is said and changes no outcome."""
    if run.engine is None or run.engine_down:
        return
    run.engine_down = True
    window = run.shutdown_window if run.shutdown_window is not None else _engine_shutdown_timeout(run.vllm_config)
    try:
        try:
            run.engine.shutdown(timeout=window)
        except TypeError:
            # A vLLM whose shutdown takes no timeout.
            run.engine.shutdown()
    except BaseException as error:
        run.facts["engine_shutdown_error"] = _described(error)
        _say(f"the engine shutdown failed: {_described(error)}")


async def _run_benchmark(run: _Run, benchmark_config: dict, timing: _Timing, stops: _SignalStops) -> None:
    """Build the engine, wait for the scheduler's rank files, merge them and probe the workers."""
    try:
        run.engine = _build_engine(run.vllm_config, timing)
    except _Failed as failure:
        # A scheduler that refuses to start leaves its failed rank file before EngineCore ends, and vLLM's
        # own text says only that the engine did not start. The files of an earlier run are deleted by now.
        failed = artifact.failed_rank_file_errors(run.rank_paths)
        if not failed:
            raise
        raise _Failed(f"{failure.reason}. Failed rank files: {'; '.join(failed)}") from failure
    _say("the engine is built; the scheduler runs the benchmark")
    try:
        try:
            run.merged = await artifact.wait_and_load_benchmark(
                benchmark_config,
                run.vllm_config,
                engine_failure=lambda: _engine_failure(run.engine),
                require_gpu_timing=timing.requested == TIMING_SOURCE_CUDA_EVENT,
                launcher_facts=run.facts,
            )
        except artifact.BenchmarkEngineError as error:
            raise _Failed(f"{REASON_ENGINE}: {_one_line(error)}") from error
        except TimeoutError as error:
            raise _Failed(f"{REASON_TIMEOUT}: {_one_line(error)}") from error
        except artifact.BenchmarkMalformedError as error:
            # A failed run like any rank file that is not valid. The traceback goes to stderr as well: a
            # mistake in the validation or the merge raises the same exception types as a malformed file,
            # and only the traceback of the cause tells the two apart.
            _say_traceback()
            raise _Failed(f"{REASON_BENCHMARK}: {_one_line(error)}") from error
        except (RuntimeError, ValueError, OSError) as error:
            # A rank file that is not valid, the scheduler's failed artifact among them, or one that cannot
            # be read.
            raise _Failed(f"{REASON_BENCHMARK}: {_one_line(error)}") from error
        # The merged file is written. From here on a signal is noted and no longer raised.
        stops.disarm()
        await artifact.attach_engine_resolved(
            run.merged,
            run.engine,
            worker_extension_installed=benchmark_config.get("worker_extension_installed", True),
            user_worker_extension_cls=benchmark_config.get("user_worker_extension_cls"),
        )
    finally:
        _shutdown_engine(run)


# ---------------------------------------------------------------------------------------------------------------
# Result files, the final wait and the exit code
# ---------------------------------------------------------------------------------------------------------------


def _stay_alive(seconds: float) -> None:
    """Wait for ``seconds`` on the monotonic clock. A sleep that returns early is taken up again."""
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(remaining)


def _exit_code(status: str | None, reason: str | None) -> int:
    """The exit code of a run with this outcome. A failure is told apart by the first word of its reason."""
    if status == artifact.STATUS_COMPLETE:
        return EXIT_COMPLETE
    if status == artifact.STATUS_PARTIAL:
        return EXIT_PARTIAL
    if reason is not None and reason.startswith(f"{REASON_REJECTED}: "):
        return EXIT_REJECTED
    if reason is not None and reason.startswith(f"{REASON_INTERNAL}: "):
        return EXIT_INTERNAL
    return EXIT_FAILED


def _write_failed_artifacts(run: _Run) -> tuple[list[Path], list[Path], str | None]:
    """Write the launcher's failed rank artifact where this launcher's rank paths hold no file."""
    options = run.options
    completed_at = _utc_now_rfc3339()
    elapsed_seconds = max(0.0, time.monotonic() - run.started_monotonic)
    rank_paths = run.rank_paths or [Path(options.output_path)]
    payloads = [
        (
            path,
            artifact.build_failed_rank_artifact(
                mode=options.mode,
                run_id=run.run_id,
                dp_rank=dp_rank,
                dp_size=run.dp_size,
                reason=run.reason or f"{REASON_INTERNAL}: the run failed without a reason",
                started_at=run.started_at,
                completed_at=completed_at,
                elapsed_seconds=elapsed_seconds,
                config=_benchmark_config_block(options),
                producer=run.facts,
            ),
        )
        for dp_rank, path in zip(run.dp_ranks, rank_paths, strict=False)
    ]
    try:
        written, kept = artifact.write_failed_rank_artifacts(payloads)
    except Exception as error:
        return [], [], _described(error)
    return written, kept, None


def _finish(run: _Run, stops: _SignalStops) -> int:
    """Shut the engine down, write what a failed run still lacks, print the outcome, wait, return the code."""
    _shutdown_engine(run)

    # From here on a signal changes nothing: the gate sends SIGTERM once it has accepted the files.
    stops.ignore()
    if run.merged is None:
        if stops.raised is not None:
            # Recorded already when the stop reached ``main``; this is for a stop that was lost on its way.
            run.record_failure(f"{REASON_STOPPED}: signal {stops.raised}")
        if stops.late:
            run.record_failure(f"{REASON_STOPPED}: signal {stops.late[0]} before the merged file was written")
    elif stops.late:
        _say(f"signal {stops.late[0]} arrived after the merged file was written and changes nothing")

    status = None
    if run.reason is None and run.merged is not None:
        status = run.merged.get("status")
    if status == artifact.STATUS_COMPLETE:
        _say(f"complete: wrote {run.merged_path}")
    elif status == artifact.STATUS_PARTIAL:
        _say(
            f"PARTIAL: the soft deadline ended the run (coverage {run.merged.get('coverage')}); wrote {run.merged_path}"
        )
    else:
        if run.reason is None:
            run.record_failure(f"{REASON_INTERNAL}: the run ended without a merged result")
        written, kept, write_error = _write_failed_artifacts(run)
        _say(f"FAILED: {run.reason}")
        if write_error is not None:
            _say(f"the failed artifact could not be written: {write_error}")
        if written:
            _say(f"wrote the failed artifact {', '.join(str(path) for path in written)}")
        if kept:
            _say(f"kept, not replaced by a failed artifact of the launcher: {', '.join(str(path) for path in kept)}")

    # Nothing is written during the wait and nothing can end the process: see FINAL_WAIT_SECONDS.
    _stay_alive(FINAL_WAIT_SECONDS)
    return _exit_code(status, run.reason)


# ---------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------


def _prepare(run: _Run, environ: MutableMapping[str, str]) -> tuple[dict, _Timing]:
    """Steps 3 to 7 of the module docstring: everything between the flags and the engine build."""
    options = run.options
    facts = run.facts
    if options.rejection is not None:
        raise _rejected(options.rejection)
    for note in options.notes:
        _say(note)

    # Avoid vLLM's usage-statistics requests, and start EngineCore and the workers with spawn, as Dynamo's
    # worker does.
    environ["VLLM_NO_USAGE_STATS"] = "1"
    if environ.get(ENV_STARTUP_PLAN, "0") != "0":
        # vLLM would give this engine the KV cache size that an earlier launch with the same key measured. The key
        # holds neither the benchmark nor --gpu-memory-utilization, and a set size is no observed capacity.
        _say(f"{ENV_STARTUP_PLAN} is switched off: every launch measures its own KV cache size")
        environ[ENV_STARTUP_PLAN] = "0"
    environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    _make_importable(environ)

    version = _vllm_version()
    _check_version(version, facts)
    timing = _decide_timing(options.timing_source, version)
    if timing.failure is not None:
        raise _rejected(timing.failure)

    engine_args = _parse_engine_args(options.vllm_argv)
    try:
        benchmark_config = _apply_benchmark_engine_args(options, engine_args, environ, timing, facts)
    except ValueError as error:
        raise _rejected(_one_line(error)) from error
    vllm_config = _create_engine_config(engine_args)
    run.vllm_config = vllm_config
    _refuse_unsupported(vllm_config, options.mode)
    _record_executor_backend(vllm_config, facts)
    _abort_at_shutdown(run, vllm_config)

    if timing.enabled:
        # Once more, now with the gate of the config vLLM built.
        timing = _decide_timing(options.timing_source, version, vllm_config)
        if timing.failure is not None:
            raise _rejected(timing.failure)
        if not timing.enabled:
            # The engine must not be asked for iteration details on a host-clock run; see
            # ``_apply_benchmark_engine_args``.
            vllm_config.observability_config.enable_logging_iteration_details = False
            facts["engine"]["iteration_details"] = False
    if timing.enabled:
        hazard = _record_order_hazard(vllm_config)
        if hazard is not None and timing.requested == TIMING_SOURCE_CUDA_EVENT:
            raise _rejected(f"{TIMING_SOURCE_CUDA_EVENT} timing cannot be kept with {hazard}")
        if hazard is not None:
            _say(f"WARNING: {hazard}; the run would then end on the host clock")
    facts["timing"] = {"requested": timing.requested, "enabled": timing.enabled, "reason": timing.reason}
    if timing.enabled:
        _say("timing source: vLLM's GPU iteration timing (CUDA events); the host clock is recorded beside it")
    else:
        _say(f"timing source: the host clock ({timing.reason})")
    facts["points_file"] = (
        None
        if options.points_file is None
        else {"name": os.path.basename(options.points_file), "sha256": options.points_sha256}
    )

    entries = dict(vllm_config.additional_config)
    parallel = vllm_config.parallel_config
    if getattr(parallel, "assigned_physical_gpu_ids", None) or (
        _backend_text(parallel.distributed_executor_backend) not in ("mp", "uni")
    ):
        # vLLM compiles the index of the GPU into the cached model (vllm/envs.py, VLLM_COMPILE_ON_ONE_RANK) and has
        # it in no key. Where --device-ids or an executor such as Ray picks the GPUs, a run keeps a model of its own.
        entries["benchmark_output_path"] = benchmark_config["output_path"]
    points = importlib.import_module("vllmbench_points")
    vllm_config.additional_config = points.BenchmarkAdditionalConfig(entries, benchmark_config)
    run.dp_ranks, run.rank_paths, run.merged_path = artifact.benchmark_output_paths(benchmark_config, vllm_config)
    run.dp_size = int(vllm_config.parallel_config.data_parallel_size)
    try:
        removed = artifact.remove_stale_outputs(benchmark_config, vllm_config)
    except OSError as error:
        # A result path that holds a directory, or a file that may not be deleted: the launcher cannot write
        # its files there, and it knows so before the engine is built.
        raise _rejected(f"a result file of an earlier run cannot be deleted: {_described(error)}") from error
    if removed:
        _say(f"deleted the result files of an earlier run: {', '.join(str(path) for path in removed)}")
    return benchmark_config, timing


def main(argv: list[str] | None = None) -> int:
    """Run one benchmark and return the exit code. The module docstring gives the order of the steps."""
    started_monotonic = time.monotonic()
    options = _read_options(sys.argv[1:] if argv is None else list(argv), os.environ)
    if options.output_problem is not None:
        _say(f"FAILED: {REASON_REJECTED}: {options.output_problem}")
        _say("no result file was written: the output path names no file")
        return EXIT_REJECTED
    if options.input_problem is not None:
        _say(f"FAILED: {REASON_REJECTED}: {options.input_problem}")
        _say("no result file was written or deleted: one of them is an input file of the run")
        return EXIT_REJECTED

    # New for every launch. The scheduler makes the run id of the rank files it writes; this one names the
    # launch in a failed artifact of the launcher.
    run = _Run(
        options=options,
        run_id=uuid.uuid4().hex,
        started_at=_utc_now_rfc3339(),
        started_monotonic=started_monotonic,
    )
    stops = _SignalStops()
    _route_artifact_log()
    try:
        try:
            stops.install()
            # The failed artifact of a refused flag needs the directory too; the gate makes it, a shell does not.
            try:
                os.makedirs(os.path.dirname(os.path.abspath(options.output_path)), exist_ok=True)
            except OSError as error:
                raise _rejected(f"the directory of the output path cannot be made: {_described(error)}") from error
            _say(f"launch {run.run_id}: mode {options.mode}, output {options.output_path}")
            benchmark_config, timing = _prepare(run, os.environ)
            _say(
                f"vLLM {run.facts['vllm_version']}: the start-up checks passed; building the engine "
                f"(rank files: {', '.join(str(path) for path in run.rank_paths)})"
            )
            asyncio.run(_run_benchmark(run, benchmark_config, timing, stops))
        finally:
            # From here on a signal is noted and no longer raised, so that what follows cannot be interrupted.
            stops.disarm()
    except _Failed as failure:
        run.record_failure(failure.reason)
    except _StopRequested as stop:
        run.record_failure(f"{REASON_STOPPED}: {stop.what}")
    except Exception as error:
        # Not a failure the launcher knows: the traceback goes to stderr for whoever has to find the cause.
        _say_traceback()
        run.record_failure(f"{REASON_INTERNAL}: {_described(error)}")
    except BaseException as error:
        # SystemExit and KeyboardInterrupt that the launcher did not raise itself: see ``_StopRequested``.
        run.record_failure(f"{REASON_STOPPED}: {_stop_text(error)}")
    return _finish(run, stops)


if __name__ == "__main__":
    sys.exit(main())
