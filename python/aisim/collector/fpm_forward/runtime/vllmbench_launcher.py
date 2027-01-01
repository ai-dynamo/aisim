# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/
# args.py (what benchmark mode sets on vLLM's engine arguments), main.py (the refusal of data parallelism on a dense
# model, the engine construction), worker_factory.py (the engine shutdown window) and instrumented_scheduler.py (the
# refusal of speculative decoding in a decode run, which the launcher repeats before the engine is built, and the
# time limit of a dataset download) at 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.

"""Launcher of AISim's vLLM self-benchmark: the vLLM side of the shared driver.

Where it runs
    As the main program of a stock vLLM pod, started by path:
    ``python3 <dir>/vllmbench_launcher.py --request <dir>/request.json -- <vLLM arguments>``. AISim is not installed
    there. The module imports the standard library and its sibling modules, which lie flat in the same directory and
    are found because Python puts the directory of a script started by path on ``sys.path``. vLLM is imported inside
    the functions that use it.

    vLLM starts its EngineCore and worker processes with ``spawn``, and each of them imports this file again as
    ``__mp_main__``. So nothing runs at import: everything is inside ``main``, behind the ``__main__`` guard. Those
    processes resolve the scheduler, the worker extension and the worker class by qualified name, so ``preflight``
    puts this directory at the end of ``sys.path`` and of ``PYTHONPATH``.

What decides a run
    The request file and vLLM's arguments, which follow ``--`` and go to vLLM's own parser. The launcher has no other
    flag and reads no variable that the request replaces. ``selfbench_driver.main`` owns the order of the run, the
    stop signals, the time budget, the result files and the exit code (selfbench_adapter.py describes them).
    ``VllmAdapter`` and ``VllmSession`` are what vLLM needs of it.

Who does what
    vLLM's EngineCore runs the benchmark by itself: ``vllmbench_scheduler`` plans the points, warms the engine up,
    measures and reports. The launcher starts the engine and reads the reports (vllmbench_reports.py):

    1. ``preflight`` decides what can be decided without an engine: the variables of the pod, the release, the clock,
       vLLM's arguments and the config vLLM makes of them, the dataset file. It hands the scheduler its settings as
       the attribute ``benchmark`` of vLLM's ``additional_config``.
    2. ``open`` builds an ``AsyncLLM`` in an event loop of the launcher. The loop runs only while the session waits.
    3. ``read_facts`` waits for the facts of every data-parallel rank and for the answers of the model workers.
    4. ``plan_points`` waits for the plan of every rank and plans the same points once more from the reported inputs.
    5. The engine holds until ``run`` writes ``go.json``: by then the driver has accepted facts, plan and protocol.
       The sweep then hands over one row after the other, each held to the rules of vllmbench_record.py before.
    6. ``close`` tells the engine to abort and ends its processes.

Clock
    ``measurement.clock`` is ``auto`` (vLLM's GPU iteration timing where it is available, else the host clock),
    ``gpu`` or ``host``. The launcher decides before the engine is built, because the engine flags depend on it, and
    the scheduler makes the same decision in EngineCore. On the GPU clock vLLM is asked for iteration details, and the
    engine gets a stat logger that drops what it is given: vLLM's own would print one line for every record. On the
    host clock the details are switched off, also when the command asked for them: vLLM would time or record every
    step for nothing. A run whose GPU timing turns out invalid fails; it never changes its clock.

Checked against vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914) of ``vllm-project/vllm`` (Apache-2.0), by
reading these files under ``vllm``::

    engine/arg_utils.py          AsyncEngineArgs.add_cli_args, from_cli_args, create_engine_config; the usage
                                 context decides the defaults of max_num_seqs and max_num_batched_tokens
    utils/argparse_utils.py      FlexibleArgumentParser: underscores in a flag, and a file named by --config
    config/parallel.py           the data-parallel fields, worker_cls, worker_extension_cls and what
                                 ParallelConfig.__post_init__ makes of a command without an executor backend
    v1/engine/async_llm.py       AsyncLLM.__init__ (the output handler starts in a running event loop),
                                 from_vllm_config, errored, shutdown
    v1/engine/core_client.py     call_utility_all_async (one answer per data-parallel engine), the engine monitor,
                                 BackgroundResources.__call__ (it closes its sockets inside the event loop)
    v1/engine/core.py            EngineCore.collective_rpc, EngineCoreProc._handle_shutdown (abort with a
                                 shutdown_timeout of 0, else drain), step_with_batch_queue
    v1/engine/utils.py           get_engine_process_shutdown_timeout
    v1/metrics/loggers.py        StatLoggerBase, LoggingStatLogger
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from typing import Any

import selfbench_adapter as core_adapter
import selfbench_content as core_content
import selfbench_contract as contract
import selfbench_driver as core_driver
import vllmbench_engine as engine_block
import vllmbench_grid as grid
import vllmbench_points as points_module
import vllmbench_record as record
import vllmbench_reports as reports
import vllmbench_rules as rules
import vllmbench_timing as timing

# ---------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------

LOG_NAME = "vllmbench"
TITLE = "vLLM"
USAGE = "usage: vllmbench_launcher.py --request <request file> -- <vLLM arguments>"

# The ``producer`` block of every result.
PRODUCER = {"name": "aisim_vllmbench", "version": 2, "backend": rules.BACKEND, "variant": None}

# How often a waiting session looks at the reports. The event loop of the engine runs in between.
POLL_SECONDS = 0.1
# How long a session waits for a better answer once the engine has ended or a rank has only passed on the failure of
# another one: for the stop signal that ended the engine too, or for the report of the rank that failed itself.
GRACE_SECONDS = 1.0
# How long after its time budget a run may still wait for the engine. The scheduler ends its sweep at the budget, but
# finishes the point it has started. An engine whose build took all of the budget gets the same time to answer: the
# run then ends as out of time, with the points it planned.
OVERTIME_SECONDS = 90.0

# How long the engine processes get to exit. It must outlast the executor's shutdown of its workers (5 s, then
# SIGTERM and 4 s more) and EngineCore's own teardown. vLLM uses the same value on ROCm.
ENGINE_CLEANUP_WINDOW_SECONDS = 15.0
# How long the tasks of the event loop get to end after they were cancelled.
LOOP_CLEANUP_SECONDS = 5.0

# The one executor backend of a run: every model worker in a process of its own on this node. Left to itself, vLLM
# runs an engine of one worker inside EngineCore, and the interval of a step on the host clock then holds the
# submission of the step that follows it.
EXECUTOR_BACKEND = "mp"
# What the name of a scheduler class must hold. The launcher cannot load the class, so it goes by the name.
SCHEDULER_CLASS_WORD = "VllmBenchScheduler"
WORKER_CLASS_DEFAULT = "auto"

# Why a run is on the host clock although vLLM could time it: ``_record_order_hazard``.
REASON_RECORD_ORDER_HAZARD = "record_order_hazard"

ENV_NO_USAGE_STATS = "VLLM_NO_USAGE_STATS"
ENV_WORKER_METHOD = "VLLM_WORKER_MULTIPROC_METHOD"
# With a startup plan vLLM gives an engine the KV cache size that an earlier launch with the same key measured. The
# key does not hold --gpu-memory-utilization, and a size that was set is no observed capacity.
ENV_STARTUP_PLAN = "VLLM_ENABLE_STARTUP_PLAN"

# The longest path of a Unix socket, without its closing zero byte (``sockaddr_un`` of Linux).
SOCKET_PATH_BYTES = 107

# The socket timeout of a download of the dataset, in seconds.
DATASET_DOWNLOAD_TIMEOUT_SECONDS = 60

# Flags of Dynamo's vLLM worker that a command written for it may still carry, each with the request field that took
# its place. None of them is a flag of vLLM.
_REPLACED_FLAG_PREFIXES = ("--benchmark-", "--prefill-max-", "--prefix-max-", "--decode-max-")
_CAPS = "workload.points.caps"
_REPLACED_FLAGS = {
    "--benchmark-mode": "workload.phases",
    "--benchmark-points-file": "workload.points.manifest",
    "--benchmark-output-path": "run.output_path",
    "--benchmark-timeout": "run.time_budget_seconds",
    "--benchmark-timing-source": "measurement.clock",
    "--benchmark-warmup-iterations": "measurement.warmup_iterations",
    "--benchmark-power-window-s": "measurement.power_window_seconds",
    "--benchmark-collect-imbalanced": "workload.imbalanced",
    "--benchmark-randomize-kda-state": "engine.options.vllm.recurrent_state",
    "--benchmark-hybrid-live-state": "engine.options.vllm.recurrent_state",
    "--benchmark-max-batch-size": f"{_CAPS}.decode_max_batch_size",
    "--benchmark-prefill-granularity": f"{_CAPS}.prefill_new_token_samples",
    "--benchmark-prefill-kv-read-granularity": f"{_CAPS}.prefill_cached_token_samples",
    "--benchmark-prefill-batch-granularity": f"{_CAPS}.prefill_batch_size_samples",
    "--benchmark-decode-length-granularity": f"{_CAPS}.decode_context_token_samples",
    "--benchmark-decode-batch-granularity": f"{_CAPS}.decode_batch_size_samples",
    "--prefill-max-new-token-samples": f"{_CAPS}.prefill_new_token_samples",
    "--prefill-max-kv-read-token-samples": f"{_CAPS}.prefill_cached_token_samples",
    "--prefix-max-batch-size-samples": f"{_CAPS}.prefill_batch_size_samples",
    "--decode-max-kv-read-token-samples": f"{_CAPS}.decode_context_token_samples",
    "--decode-max-batch-size-samples": f"{_CAPS}.decode_batch_size_samples",
}

# Exceptions with which vLLM refuses a setup while it parses its arguments and builds its config. ``OSError`` is
# among them: a model that cannot be found ends there.
_CONFIG_REFUSALS = (ValueError, AssertionError, NotImplementedError, RuntimeError, OSError)
# During the engine build a RuntimeError is an EngineCore that died or did not report ready: the engine failed, the
# setup was not refused.
_BUILD_REFUSALS = (ValueError, AssertionError, NotImplementedError)

# The call that asks the model workers of every data-parallel engine what they resolved: the method of EngineCore, and
# the method of the workers' extension class (vllmbench_worker.py).
PROBE_UTILITY = "collective_rpc"
PROBE_METHOD = "fpm_engine_probe"

# The vLLM names this module reaches, for vllmbench_preflight.py: (module, name, kind). The kinds are those of that
# file. Rows that only a run on the GPU clock needs are in ``VLLM_GPU_TIMING_SEAM_NAMES``. Some parts of the config that
# vllmbench_engine.py's ``partial_block`` reads have no row: ``_hold_facts`` reads them before the engine is built.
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
    ("vllm.engine.arg_utils", "AsyncEngineArgs.data_parallel_rank", "field"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.data_parallel_start_rank", "field"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.data_parallel_external_lb", "field"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.data_parallel_hybrid_lb", "field"),
    ("vllm.engine.arg_utils", "AsyncEngineArgs.enable_logging_iteration_details", "field"),
    ("vllm.utils.argparse_utils", "FlexibleArgumentParser", "class"),
    ("vllm.usage.usage_lib", "UsageContext.OPENAI_API_SERVER", "attribute"),
    ("vllm.config", "VllmConfig.additional_config", "field"),
    ("vllm.config", "VllmConfig.cache_config", "field"),
    ("vllm.config", "VllmConfig.compilation_config", "field"),
    ("vllm.config", "VllmConfig.model_config", "field"),
    ("vllm.config", "VllmConfig.observability_config", "field"),
    ("vllm.config", "VllmConfig.parallel_config", "field"),
    ("vllm.config", "VllmConfig.scheduler_config", "field"),
    ("vllm.config", "VllmConfig.shutdown_timeout", "field"),
    ("vllm.config", "VllmConfig.speculative_config", "field"),
    ("vllm.config", "ModelConfig.hf_config", "field"),
    ("vllm.config", "ModelConfig.hf_text_config", "field"),
    ("vllm.config", "ModelConfig.is_attention_free", "attribute"),
    ("vllm.config", "ModelConfig.is_hybrid", "attribute"),
    ("vllm.config", "ModelConfig.is_moe", "attribute"),
    ("vllm.config", "ObservabilityConfig.enable_logging_iteration_details", "field"),
    ("vllm.config", "ParallelConfig.assigned_physical_gpu_ids", "field"),
    ("vllm.config", "ParallelConfig.data_parallel_size", "field"),
    ("vllm.config", "ParallelConfig.data_parallel_size_local", "field"),
    ("vllm.config", "ParallelConfig.nnodes", "field"),
    ("vllm.config", "ParallelConfig.distributed_executor_backend", "field"),
    ("vllm.config", "ParallelConfig.worker_cls", "field"),
    ("vllm.config", "ParallelConfig.worker_extension_cls", "field"),
    ("vllm.config", "SchedulerConfig.scheduler_cls", "field"),
    ("vllm.v1.engine.async_llm", "AsyncLLM", "class"),
    ("vllm.v1.engine.async_llm", "AsyncLLM.from_vllm_config", "attribute"),
    ("vllm.v1.engine.async_llm", "AsyncLLM.engine_core", "instance_attribute"),
    ("vllm.v1.engine.async_llm", "AsyncLLM.shutdown", "attribute"),
    ("vllm.v1.engine.async_llm", "AsyncLLM.errored", "attribute"),
    ("vllm.v1.engine.core_client", "AsyncMPClient.call_utility_all_async", "attribute"),
    ("vllm.v1.engine.core", f"EngineCore.{PROBE_UTILITY}", "attribute"),
    ("vllm.v1.engine.utils", "get_engine_process_shutdown_timeout", "name"),
)
VLLM_GPU_TIMING_SEAM_NAMES = (
    ("vllm.config", "VllmConfig.gpu_iteration_timing", "attribute"),
    ("vllm.config", "VllmConfig.max_concurrent_batches", "attribute"),
    ("vllm.v1.metrics.loggers", "StatLoggerBase", "class"),
)

Failure = core_adapter.Failure


def _rejected(text: str) -> Failure:
    return Failure(contract.REASON_REJECTED, text)


def _say(text: str) -> None:
    core_driver.say(LOG_NAME, text)


def _on_one_line(text: str) -> str:
    """A text of the engine as one line of the log: an error of torch or pydantic has several."""
    return " ".join(text.split())


def _engine_refused(doing: str, message: str, *, no_point: bool = False) -> Failure:
    """vLLM refused the setup. Its own text becomes ``error.engine_message`` of the result."""
    text = message.strip() or "vLLM gave no message"
    return Failure(contract.REASON_ENGINE_REFUSED, f"vLLM refused {doing}", text, no_point=no_point)


# ---------------------------------------------------------------------------------------------------------------
# vLLM's arguments
# ---------------------------------------------------------------------------------------------------------------


def _argument_problem(argv: Sequence[str]) -> str | None:
    """What of the command is refused before vLLM's parser sees it, or None.

    The parser takes a flag with underscores as well, so the flags are compared with hyphens.
    """
    for argument in argv:
        if not argument.startswith("--"):
            continue
        flag = argument.split("=", 1)[0].replace("_", "-")
        if flag.startswith(_REPLACED_FLAG_PREFIXES):
            field = _REPLACED_FLAGS.get(flag)
            where = f"{field} of the request takes its place" if field else "the request decides the benchmark"
            return f"{flag} is no argument of a run: {where}"
        if flag == "--config":
            return "--config is not supported: the result records the command, and the file is not part of it"
    return None


class _KeptStderr:
    """Standard error for the time of vLLM's argument parse: every write goes on, and a copy is kept.

    A log handler that is made meanwhile keeps this object, so it goes on passing writes through afterwards. A write
    that the stream refuses is dropped: a lost line must not change the outcome of the run.
    """

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._kept: list[str] | None = []

    def write(self, text: str) -> int:
        if self._kept is not None:
            self._kept.append(text)
        with contextlib.suppress(Exception):
            self._stream.write(text)
        return len(text)

    def flush(self) -> None:
        with contextlib.suppress(Exception):
            self._stream.flush()

    def take(self) -> str:
        """What was written so far. Nothing is kept from here on."""
        kept, self._kept = self._kept or [], None
        return "".join(kept)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _parser_message(written: str) -> str:
    """The message of an argument parser that ended the process, without the usage text in front of it."""
    _usage, found, message = written.rpartition(": error: ")
    return message if found else written


def _parse_engine_args(argv: Sequence[str]) -> Any:
    """vLLM's engine arguments, from vLLM's own parser."""
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    stderr = _KeptStderr(sys.stderr)
    try:
        with contextlib.redirect_stderr(stderr):
            parser = FlexibleArgumentParser(prog="vllmbench_launcher.py", add_help=False)
            AsyncEngineArgs.add_cli_args(parser, async_args_only=False)
            return AsyncEngineArgs.from_cli_args(parser.parse_args(list(argv)))
    except core_driver.StopRequested:
        raise
    except SystemExit as error:
        # The parser ends the process for an unknown flag, after it has printed its usage and its message.
        raise _engine_refused("its arguments", _parser_message(stderr.take())) from error
    except _CONFIG_REFUSALS as error:
        raise _engine_refused("its arguments", core_driver.described(error)) from error
    finally:
        stderr.take()


def _apply_benchmark_engine_args(engine_args: Any, request: Mapping[str, Any], *, iteration_details: bool) -> bool:
    """Refuse what the benchmark cannot run with, and set what it needs. Returns whether CUDA graph metrics were off.

    The parsed values are looked at and not the command: vLLM's parser takes a flag abbreviated and in more than one
    spelling.
    """
    for name in ("data_parallel_rank", "data_parallel_start_rank"):
        if getattr(engine_args, name) is not None:
            flag = f"--{name.replace('_', '-')}"
            raise _rejected(f"{flag} is not supported: the launcher runs all data-parallel ranks of the engine")
    if engine_args.data_parallel_external_lb or engine_args.data_parallel_hybrid_lb:
        raise _rejected(
            "external and hybrid load balancing are not supported: the launcher runs all data-parallel ranks of the "
            "engine"
        )

    if engine_args.scheduler_cls is None:
        engine_args.scheduler_cls = points_module.BENCHMARK_SCHEDULER
    elif SCHEDULER_CLASS_WORD not in str(engine_args.scheduler_cls):
        raise _rejected(
            f"--scheduler-cls {engine_args.scheduler_cls} is not supported: the scheduler runs the benchmark. Leave "
            f"the flag out, or name a subclass of {points_module.BENCHMARK_SCHEDULER} whose name holds "
            f"{SCHEDULER_CLASS_WORD}"
        )

    if engine_args.worker_extension_cls:
        raise _rejected(
            f"--worker-extension-cls {engine_args.worker_extension_cls} is not supported: the launcher asks the model "
            "workers through an extension class of its own"
        )
    engine_args.worker_extension_cls = points_module.BENCHMARK_WORKER_EXTENSION

    if _option(request, "recurrent_state") == rules.STATE_RANDOM:
        if engine_args.worker_cls not in (WORKER_CLASS_DEFAULT, points_module.RANDOM_KDA_WORKER):
            raise _rejected(
                f"--worker-cls {engine_args.worker_cls} is not supported with engine.options.vllm.recurrent_state = "
                f"{rules.STATE_RANDOM}, which needs a worker class of its own"
            )
        engine_args.worker_cls = points_module.RANDOM_KDA_WORKER

    # Asked for whenever the command names none, so that a run by hand is measured as a cell of the collector is.
    backend = engine_args.distributed_executor_backend or EXECUTOR_BACKEND
    if backend != EXECUTOR_BACKEND:
        raise _rejected(
            f"--distributed-executor-backend {_class_text(backend)} is not supported: the benchmark runs its model "
            f"workers in processes of their own on this node ({EXECUTOR_BACKEND})"
        )
    engine_args.distributed_executor_backend = EXECUTOR_BACKEND

    # The observed graph dispatch then comes with every step, without a GPU synchronization.
    metrics_were_off = not engine_args.cudagraph_metrics
    engine_args.cudagraph_metrics = True
    engine_args.enable_logging_iteration_details = iteration_details
    return metrics_were_off


def _option(request: Mapping[str, Any], key: str) -> Any:
    """A value of ``engine.options.vllm``; None for a key that is not there."""
    return (request["engine"]["options"].get(rules.BACKEND) or {}).get(key)


def _class_text(value: Any) -> str | None:
    """A class path, a word of vLLM or a class, as text."""
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return None if value is None else str(value)


def _create_engine_config(engine_args: Any) -> Any:
    """vLLM's engine config, with the usage context of ``vllm serve``, from which vLLM takes the defaults of
    ``max_num_seqs`` and ``max_num_batched_tokens``. The grid follows those limits."""
    from vllm.usage.usage_lib import UsageContext

    try:
        return engine_args.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
    except _CONFIG_REFUSALS as error:
        raise _engine_refused("the engine config", core_driver.described(error)) from error


def _refuse_unsupported(vllm_config: Any, request: Mapping[str, Any]) -> None:
    """Refuse the setups the benchmark does not cover. The layout itself is held by the fact rules."""
    if vllm_config.speculative_config is not None and contract.PHASE_DECODE in request["workload"]["phases"]:
        raise _rejected(
            "speculative decoding is not supported in a run with a decode phase: the CUDA graph of a step then also "
            "depends on the number of drafted tokens"
        )
    parallel = vllm_config.parallel_config
    size = parallel.data_parallel_size
    if parallel.nnodes > 1 or parallel.data_parallel_size_local != size:
        raise _rejected("more than one node is not supported: a vLLM run is one engine on one node")
    if size > 1 and not vllm_config.model_config.is_moe:
        raise _rejected(
            f"--data-parallel-size {size} is not supported for a model without expert layers: vLLM runs the "
            "data-parallel ranks of such a model as independent engines, which cannot measure a point together"
        )


# ---------------------------------------------------------------------------------------------------------------
# The clock and the release
# ---------------------------------------------------------------------------------------------------------------


def _vllm_version() -> str:
    import vllm

    return str(vllm.__version__)


def _check_release(version: str) -> None:
    """Refuse a release the scheduler has no branches for, and say when a release was not tested."""
    floor = ".".join(map(str, rules.MIN_SUPPORTED_RELEASE))
    release = timing.parse_version(version)
    if release is None:
        raise _rejected(f"vLLM {version} is no release: the self-benchmark needs vLLM {floor} or later")
    if release < rules.MIN_SUPPORTED_RELEASE:
        raise _rejected(f"vLLM {version} is not supported: the self-benchmark needs vLLM {floor} or later")
    if version not in rules.TESTED_RELEASES:
        tested = f"tested: {', '.join(rules.TESTED_RELEASES)}" if rules.TESTED_RELEASES else "none is recorded yet"
        _say(f"vLLM {version} is not a tested release ({tested}); the run goes on")


def _decide_clock(request: Mapping[str, Any], version: str, vllm_config: Any = None) -> timing.TimingDecision:
    """Whether the engine is asked for GPU times: by the release alone, or with the gate of the config as well.

    The scheduler decides with the same function and the same facts. The engine always collects stats.
    """
    facts = {} if vllm_config is None else {"collect_stats": True, **timing.gate_facts(vllm_config)}
    asked = request["measurement"]["clock"]
    decision = timing.decide_timing_source(rules.CLOCK_WORDS[asked], version, **facts)
    if timing.timing_failure(decision) is not None:
        raise _rejected(f"measurement.clock = {asked}: vLLM gives no GPU time for this run: {decision.reason}")
    return decision


def _record_order_hazard(vllm_config: Any) -> str | None:
    """Why the iteration records of this engine can reach the scheduler out of order, or None.

    With data-parallel ranks, EngineCore runs a dummy batch in every pass of its loop that executed no step, and
    publishes the records that batch returns at once (v1/engine/core.py ``DPEngineCoreProc.run_busy_loop``,
    ``EngineCoreProc.execute_dummy_batch``). With a batch queue of two, such a pass has taken the reply of the earlier
    step from the queue before the dummy batch runs. With a deeper queue (``VllmConfig.max_concurrent_batches``) a
    pass can return while that reply still waits, and the dummy batch's records, which are later ones, arrive first.
    The scheduler pairs records with steps in index order and takes a gap as a missing record.
    """
    size, batches = vllm_config.parallel_config.data_parallel_size, vllm_config.max_concurrent_batches
    if size > 1 and batches > 2:
        return (
            f"--data-parallel-size {size} with {batches} concurrent batches (--async-scheduling-depth above 2): the "
            "iteration records of a dummy batch can overtake those of an earlier step"
        )
    return None


# ---------------------------------------------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------------------------------------------


def _fetch_dataset(url: str, target: str) -> None:
    """Write what ``url`` serves into the new file ``target`` (selfbench_content.py ``resolve_dataset``).

    A body that ends before the length the server announced is an ``OSError`` here: ``http.client`` reports none for
    a read with a size.
    """
    _say(f"downloading the dataset {core_content.shown_dataset_uri(url)}")
    with urllib.request.urlopen(url, timeout=DATASET_DOWNLOAD_TIMEOUT_SECONDS) as response, open(target, "xb") as out:
        written = 0
        while piece := response.read(core_content.FILE_PIECE_BYTES):
            out.write(piece)
            written += len(piece)
        announced = (response.headers.get("Content-Length") or "").strip()
        if announced.isdigit() and int(announced) != written:
            raise OSError(f"the transfer ended after {written} of the {announced} bytes the server announced")


def _refuse_dataset_in_results(output_path: str, place: str) -> None:
    results = os.path.dirname(output_path) or os.curdir
    if core_driver.inside(results, place):
        raise _rejected(
            f"the dataset file {place!r} lies in the folder of the result files, {results!r}; the inputs of a run lie "
            "outside it"
        )


def _resolve_dataset(request: Mapping[str, Any], environ: Mapping[str, str]) -> tuple[dict | None, dict | None]:
    """The record of the dataset file, or the reason and the text of why it cannot be had.

    Whether a problem ends the run is the caller's to say, or that of the scheduler for a run whose content only the
    engine settles.
    """
    dataset = request["content"]["dataset"]
    output_path = request["run"]["output_path"]
    hf_home = environ.get(core_driver.ENV_HF_HOME) or None
    _refuse_dataset_in_results(output_path, core_content.dataset_file(dataset["uri"], dataset["cache_dir"], hf_home))
    try:
        found = core_content.resolve_dataset(
            dataset["uri"],
            dataset["sha256"],
            dataset["cache_dir"],
            hf_home=hf_home,
            temp_root=environ.get(core_driver.ENV_TEMP_ROOT) or None,
            fetch=_fetch_dataset,
        )
    except core_content.DatasetError as error:
        _say(f"the dataset cannot be had: {error.reason}: {error.detail}")
        return None, {"reason": error.reason, "text": error.detail}
    _refuse_dataset_in_results(output_path, found["path"])
    _say(f"dataset {found['path']} (SHA-256 {found['sha256']})")
    return found, None


# ---------------------------------------------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------------------------------------------


def _make_importable(environ: MutableMapping[str, str]) -> None:
    """Let the processes vLLM starts import the benchmark's modules.

    A process started with ``spawn`` gets the ``sys.path`` of its parent, and one started another way reads
    ``PYTHONPATH``. The directory goes to the END of both, so that it shadows nothing.
    """
    directory = os.path.dirname(os.path.abspath(__file__))
    if directory not in sys.path:
        sys.path.append(directory)
    entries = [entry for entry in environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    if directory not in entries:
        environ["PYTHONPATH"] = os.pathsep.join([*entries, directory])


def _quiet_stat_logger() -> Any:
    """A stat logger class that drops what it is given.

    ``AsyncLLM`` makes the engine collect stats when it has stat logging or a custom stat logger, and adds its default
    loggers for the former only.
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


def _engine_kwargs(vllm_config: Any, *, iteration_details: bool) -> dict[str, Any]:
    """The arguments of ``AsyncLLM.from_vllm_config``. The scheduler collects stats on both clocks."""
    from vllm.usage.usage_lib import UsageContext

    return {
        "vllm_config": vllm_config,
        "usage_context": UsageContext.OPENAI_API_SERVER,
        "enable_log_requests": False,
        "stat_loggers": [_quiet_stat_logger()] if iteration_details else [],
        "disable_log_stats": iteration_details,
    }


async def _start_engine(vllm_config: Any, *, iteration_details: bool) -> Any:
    """vLLM's engine: an ``AsyncLLM`` in this process, with every EngineCore in a process of its own.

    It is a coroutine because the output handler of ``AsyncLLM`` starts with the engine only inside a running loop.
    """
    from vllm.v1.engine.async_llm import AsyncLLM

    return AsyncLLM.from_vllm_config(**_engine_kwargs(vllm_config, iteration_details=iteration_details))


def _shutdown_window(vllm_config: Any) -> float:
    """Seconds the engine processes get to exit: those of ``--shutdown-timeout``, of vLLM's own variable, or ours."""
    from vllm.v1.engine.utils import get_engine_process_shutdown_timeout

    # vLLM's default of 0 would kill EngineCore and its workers at once.
    window = vllm_config.shutdown_timeout or get_engine_process_shutdown_timeout(0, 0)
    return float(window or ENGINE_CLEANUP_WINDOW_SECONDS)


def _engine_failure(engine: Any) -> str | None:
    """None while the engine lives, else what there is to say about its end.

    ``AsyncLLM.errored`` is true when an EngineCore process has ended or when the task that takes what EngineCore
    sends is done; the exception of the task is then the cause.
    """
    if not engine.errored:
        return None
    handler = getattr(engine, "output_handler", None)
    if handler is not None and handler.done() and not handler.cancelled() and handler.exception() is not None:
        return f"vLLM's output handler ended with {core_driver.described(handler.exception())}"
    return "vLLM reports the engine as dead"


def _report_unhandled(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    """asyncio's report of an error that nobody asked for, without the stop signal.

    The signal is raised in whatever runs in the main thread, often in vLLM's output handler. The run has ended as
    stopped then, and the handler's task would be reported with a traceback as if something else had failed.
    """
    if not isinstance(context.get("exception"), core_driver.StopRequested):
        loop.default_exception_handler(context)


def _end_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Cancel what still runs in the loop, run what vLLM's shutdown has scheduled in it, and close it."""

    async def drain() -> None:
        tasks = asyncio.all_tasks() - {asyncio.current_task()}
        for task in tasks:
            task.cancel()
        if tasks:
            done, _pending = await asyncio.wait(tasks, timeout=LOOP_CLEANUP_SECONDS)
            for task in done:
                if not task.cancelled():
                    # Asked for, so that asyncio does not print it as never retrieved.
                    task.exception()

    try:
        loop.run_until_complete(drain())
    finally:
        loop.close()


def _socket_path(run_id: str) -> str:
    """The Unix socket over which the data-parallel ranks of the run keep in step."""
    path = os.path.join(tempfile.gettempdir(), f"vllmbench-{run_id[:12]}.sock")
    if len(os.fsencode(path)) > SOCKET_PATH_BYTES:
        raise _rejected(
            f"the socket of the data-parallel ranks, {path!r}, has a longer path than the {SOCKET_PATH_BYTES} bytes a "
            f"Unix socket can have: set {core_driver.ENV_TEMP_ROOT} to a shorter folder"
        )
    return path


def _remove_socket(path: str | None) -> None:
    if path is not None:
        with contextlib.suppress(OSError):
            os.unlink(path)


# ---------------------------------------------------------------------------------------------------------------
# The session
# ---------------------------------------------------------------------------------------------------------------


class VllmSession:
    """One engine that was started, as the shared driver asks for it (selfbench_adapter.py ``EngineSession``).

    Every wait is ``_wait``: it reads the reports, looks after the engine and lets the event loop of the engine run
    for a moment, so that a stop signal reaches the main thread. ``settled`` is None until the protocol is settled,
    and then what the rows of the run are held to.
    """

    def __init__(
        self,
        context: core_adapter.RunContext,
        engine: Any,
        loop: asyncio.AbstractEventLoop,
        *,
        folder: str,
        launcher: Mapping[str, Any],
        socket_path: str | None,
    ) -> None:
        self._context = context
        self._request = context.request
        self._engine = engine
        self._loop = loop
        self._folder = folder
        self._launcher = launcher
        self._socket_path = socket_path
        layout = self._request["target"]["layout"]
        self._ranks = layout["dp"]
        self._workers_per_rank = layout["tp"] * layout["pp"]
        # When the run stops waiting for the engine.
        budget_ends = context.started_at + self._request["run"]["time_budget_seconds"]
        self._limit = max(budget_ends, context.clock()) + OVERTIME_SECONDS
        self._reader = reports.ReportReader(folder, context.run_id, self._ranks)
        # What the reports have said so far: by rank, and the rows that were not handed over yet.
        self._facts: dict[int, dict] = {}
        self._plans: dict[int, dict] = {}
        self._ends: dict[int, dict] = {}
        self._rows: list[dict] = []
        self._budget = False
        # The reports ``refused``, ``failed`` and ``aborted``.
        self._troubles: list[dict] = []

        self._block: dict | None = None
        self._plan: grid.Plan | None = None
        self._protocol: dict | None = None
        self.settled: dict | None = None
        self._notes_said = False
        # The planned points without a row, by id, while the sweep runs.
        self._open: dict[int, Mapping[str, Any]] = {}
        self._sink: core_adapter.Sink | None = None
        self._stop: core_adapter.Stop | None = None
        self._checker: record.RowChecker | None = None

    # ------------------------------------------------------------------ waiting

    def _poll(self) -> None:
        """Take the new reports in."""
        for report in self._reader.poll():
            kind, rank = report["kind"], report["rank"]
            if kind == "facts":
                self._facts[rank] = report
            elif kind == "plan":
                self._plans[rank] = report
            elif kind == "measured":
                self._rows.append(report)
            elif kind == "budget":
                self._budget = True
            else:
                if kind == "end":
                    self._ends[rank] = report
                else:
                    self._troubles.append(report)
                if kind != "refused" and self._block is not None:
                    self._block = engine_block.with_end(self._block, [report])

    def _look(self) -> None:
        """Read the reports, hand the rows over, and raise for a rank that says why it failed itself.

        Rows come first: a follower can report a failure before the row that rank 0 wrote earlier was read.
        """
        self._poll()
        if self._sink is not None:
            while self._rows:
                self._hand_over(self._rows.pop(0))
        if self._budget and self._stop is not None:
            # Asked once, so that the run is marked as out of time before anything that follows fails it.
            self._budget = False
            self._stop.deadline_passed()
        for report in self._troubles:
            if report["kind"] == "refused" or (report["kind"] == "failed" and report["origin"] == "own"):
                raise self._failure(report)

    def _step(self) -> None:
        self._loop.run_until_complete(asyncio.sleep(POLL_SECONDS))

    def _linger(self) -> None:
        """Wait a moment longer for the stop signal or for the report that explains the end of the engine."""
        clock = self._context.clock
        until = clock() + GRACE_SECONDS
        while True:
            self._step()
            self._look()
            if clock() >= until:
                return

    def _wait(self, finished: Callable[[], bool], what: str) -> None:
        """Wait until ``finished()``. ``what`` names what the run waits for in the message of a wait that failed."""
        clock = self._context.clock
        budget = self._request["run"]["time_budget_seconds"]
        while True:
            self._look()
            if finished():
                return
            dead = _engine_failure(self._engine)
            if dead is not None or self._troubles:
                self._linger()
                if finished():
                    return
                raise self._last_word(dead, what)
            if clock() >= self._limit:
                if self._stop is not None:
                    self._stop.deadline_passed()
                text = (
                    f"the engine did not send {what} within {OVERTIME_SECONDS:g} s after the time budget of {budget} s"
                )
                raise Failure(rules.REASON_NO_REPORT_BEFORE_LIMIT, text, no_point=True)
            self._step()

    def _last_word(self, dead: str | None, what: str) -> Failure:
        """The failure of an engine that ended, once no rank has said that it failed itself."""
        for kind in ("failed", "aborted"):
            for report in self._troubles:
                if report["kind"] == kind:
                    return self._failure(report)
        texts = [f"the engine ended before it sent {what}: {dead}"]
        if self._open:
            # A model step that fails ends the engine outside the scheduler, and no report names its point. It can have
            # been a warm-up step, so the next point is named here and not failed.
            point, planned = next(iter(self._open.values())), len(self._plan.points)
            totals = ("batch_size", "total_prefill_tokens", "total_kv_read_tokens")
            shape = ", ".join(f"{key} {point[key]}" for key in totals)
            texts.append(
                f"{planned - len(self._open)} of {planned} points were measured, the next one is "
                f"benchmark_id={point['benchmark_id']} ({point['point_type']}, {shape}); the log of the run holds the "
                "error of the engine"
            )
        cut = self._reader.unfinished()
        if cut:
            texts.append(f"the last report is cut off for rank {', '.join(map(str, cut))}")
        return Failure(rules.REASON_ENGINE_ENDED_EARLY, "; ".join(texts), no_point=True)

    def _failure(self, report: Mapping[str, Any]) -> Failure:
        """A report ``refused``, ``failed`` or ``aborted`` as the failure of the run.

        It is the failure of a point when the report names a planned one without a row. A follower can fail after rank
        0 has reported the row, and a result cannot hold a point both as measured and as failed.
        """
        kind = report["kind"]
        words = [f"rank {report['rank']}"] if self._ranks > 1 else []
        point = None
        if kind == "failed":
            benchmark_id = report["benchmark_id"]
            point = self._open.get(benchmark_id)
            if point is None and benchmark_id is not None:
                words.append(f"benchmark_id={benchmark_id}")
        text = report["detail"] if kind == "failed" else report["text"]
        if text:
            words.append(_on_one_line(text))
        detail = ": ".join(words) or None
        if point is not None:
            self._sink.begin(point)
        if kind == "aborted":
            return Failure(rules.REASON_ENGINE_ENDED_EARLY, detail, no_point=True)
        if report["reason"] == contract.REASON_ENGINE_REFUSED:
            return _engine_refused("to start the engine", detail or "", no_point=True)
        return Failure(report["reason"], detail, no_point=point is None)

    # ------------------------------------------------------------------ before the sweep

    def prepare(self) -> None:
        """Nothing: the scheduler prepares itself, and what can fail there arrives as a report."""

    def read_facts(self) -> None:
        """Wait for the facts of every rank and for the answers of the model workers, and build the ``engine`` block.

        EngineCore answers the call only between two passes of its loop, and its first pass plans the points, which
        can take minutes with several ranks. So the call has no time limit of its own. The block is assigned last:
        the driver drops all blocks of a result that has one without its fact rows.
        """
        call = self._engine.engine_core.call_utility_all_async(PROBE_UTILITY, PROBE_METHOD, None, (), None)
        probe = self._loop.create_task(call)
        self._wait(lambda: len(self._facts) == self._ranks and probe.done(), "its facts")
        if probe.cancelled() or probe.exception() is not None:
            # An engine that has failed answers no call either: its own report says why.
            self._linger()
            if self._troubles:
                raise self._last_word(None, "its facts")
            error = "it was cancelled" if probe.cancelled() else core_driver.described(probe.exception())
            detail = f"the call {PROBE_METHOD} of the model workers: {error}"
            raise Failure(contract.REASON_ENGINE_CALL_FAILED, detail)
        answers = engine_block.worker_answers(probe.result(), ranks=self._ranks, per_rank=self._workers_per_rank)
        facts = [self._facts[rank] for rank in range(self._ranks)]
        try:
            block = engine_block.build_block(
                self._request, facts, answers, argv=self._context.engine_argv, launcher=self._launcher
            )
        except engine_block.RankMismatch as error:
            raise Failure(error.reason, str(error)) from error
        clock = block["native"]["timing"]
        if clock["enabled"]:
            _say("clock: vLLM's GPU iteration timing; the host clock is recorded beside it")
        else:
            _say(f"clock: the host clock ({clock['reason']})")
        self._block = block

    def engine(self) -> dict | None:
        return self._block

    def plan_points(self) -> dict:
        """Wait for the plan of every rank and plan the same points from the inputs they report."""
        self._wait(lambda: len(self._plans) == self._ranks, "its plan")
        first = self._plans[0]
        for rank, report in sorted(self._plans.items()):
            differing = [
                key for key in ("planning", "digest", "expected_points", "dataset") if report[key] != first[key]
            ]
            if differing:
                detail = f"rank {rank} planned with another {', '.join(differing)} than rank 0"
                raise Failure(rules.REASON_RANK_GRID_MISMATCH, detail)
            # The ranks settle their common clock before they plan. The one of the facts is recorded by now.
            if report["timing"]["enabled"] != self._block["native"]["timing"]["enabled"]:
                detail = f"rank {rank} changed its clock after it reported its facts: {report['timing']['reason']}"
                raise Failure(rules.REASON_GPU_TIMING_INVALID, detail)
        try:
            inputs = grid.grid_inputs(self._request, first["planning"])
            planned, block = grid.plan(inputs), rules.RULES.grid(inputs)
        except ValueError as error:
            detail = f"the reported planning gives no plan: {error}"
            raise Failure(rules.REASON_RANK_GRID_MISMATCH, detail) from error
        if (block["digest"], block["expected_points"]) != (first["digest"], first["expected_points"]):
            detail = f"the engine planned {first['expected_points']} points, its inputs give {block['expected_points']}"
            raise Failure(rules.REASON_RANK_GRID_MISMATCH, f"{detail}; the digests of the plans differ")
        self._block = engine_block.with_planning(self._block, first["planning"])
        differences = rules.planning_differences(self._block)
        if differences:
            raise Failure(rules.REASON_RANK_GRID_MISMATCH, "; ".join(differences))
        self._plan = planned
        return block

    def note_plan(self) -> None:
        """Say once how many points were planned, and which were left out or lost their cached state."""
        if self._plan is None or self._notes_said:
            return
        self._notes_said = True
        _say(f"planned {len(self._plan.points)} points")
        for entry in self._plan.excluded:
            _say(f"left out {entry['count']} {entry['phase']} points: {entry['reason']}: {entry['detail']}")
        if self._plan.fallbacks:
            _say(
                f"the KV cache cannot hold the full decode warm-up for {len(self._plan.fallbacks)} batch sizes or "
                f"points, for example {self._plan.fallbacks[0]}"
            )

    def settle_protocol(self) -> None:
        """Settle content, state and clock (the shape is the contract's; vllmbench_rules.py settles the words)."""
        request, native = self._request, self._block["native"]
        phases, measurement = request["workload"]["phases"], request["measurement"]
        warmup, model = native["planning"]["warmup"], native["model"]
        decode = contract.PHASE_DECODE in phases
        asked = request["state"]["decode_context"]
        if decode and asked == contract.STATE_REAL and warmup["skip_reason"] is not None:
            raise _rejected(f"state.decode_context = {asked}: this engine warms no context: {warmup['skip_reason']}")

        prefix = None
        if any(p["point_type"] == contract.PHASE_PREFILL and p["total_kv_read_tokens"] for p in self._plan.points):
            prefix = rules.prefill_prefix(request, has_state_layers=model["has_state_layers"])
        prefix_methods = {
            None: None,
            contract.STATE_REAL: record.METHOD_REAL_PREFIX,
            contract.STATE_SYNTHETIC: record.METHOD_FAKE_PREFIX,
        }
        context = None
        if decode:
            covered = any(
                point["point_type"] == contract.PHASE_DECODE
                and self._plan.covers(point["batch_size"], point["total_kv_read_tokens"])
                for point in self._plan.points
            )
            context = contract.STATE_REAL if covered else contract.STATE_SYNTHETIC

        source = rules.content_source(
            request, has_expert_layers=model["has_expert_layers"], strategy=warmup["strategy"]
        )
        gpu, repeats = native["timing"]["enabled"], self._plan.inputs["workload"]["decode_repeats"]
        protocol = {
            "content": {
                "source": source,
                "seed": request["content"]["seed"],
                "identity": "coordinate_rank_slot_v1",
                "token_range": {"vocab_size": self._facts[0]["vocab_size"]},
                "dataset": self._plans[0]["dataset"] if source == contract.CONTENT_DATASET_TEXT else None,
            },
            "state": {
                "prefill_prefix": {
                    "requested": request["state"]["prefill_prefix"],
                    "resolved": prefix,
                    "method": prefix_methods[prefix],
                    "reason": None,
                },
                "decode_context": {
                    "requested": asked,
                    "resolved": context,
                    "method": None if warmup["strategy"] == grid.STRATEGY_NONE else warmup["strategy"],
                    "reason": warmup["skip_reason"],
                },
            },
            "timing": {
                "metric": contract.METRIC_GPU_TIME if gpu else contract.METRIC_WALL_TIME,
                "clock": contract.CLOCK_GPU if gpu else contract.CLOCK_HOST,
                "requested": measurement["clock"],
                "status": contract.TIMING_COMPLETE if gpu else contract.TIMING_UNAVAILABLE,
                "reason": native["timing"]["reason"],
            },
            "warmup": {
                "iterations": measurement["warmup_iterations"],
                "prompt_tokens": points_module.GLOBAL_WARMUP_PROMPT_TOKENS
                if measurement["warmup_iterations"]
                else None,
            },
            "ranks": {"alignment": "barrier" if self._ranks > 1 else None},
        }
        if contract.PHASE_PREFILL in phases:
            protocol["prefill"] = {"samples": 1, "basis": record.BASIS_SCHEDULE_TO_OUTPUT}
        if decode:
            protocol["decode"] = {
                "raw_steps": 1 + repeats,
                "kept_steps": list(range(1, 1 + repeats)),
                "reduction": contract.ESTIMATE_UPPER_MEDIAN,
                "basis": record.BASIS_INTER_OUTPUT,
            }
        self.settled = {"gpu_time": gpu, "repeats": repeats}
        self._protocol = protocol

    def protocol(self) -> dict | None:
        return self._protocol

    # ------------------------------------------------------------------ the sweep

    def run(self, points: Sequence[Mapping[str, Any]], sink: core_adapter.Sink, stop: core_adapter.Stop) -> None:
        """Release the engine and hand its rows over until every rank has ended its run."""
        if stop.deadline_passed():
            return
        self._sink, self._stop = sink, stop
        self._open = {point["benchmark_id"]: point for point in points}
        self._checker = record.RowChecker(ranks=self._ranks, **self.settled)
        reports.write_go(self._folder, self._context.run_id, self._plan.digest)
        self._wait(lambda: len(self._ends) == self._ranks, "the end of its sweep")
        if self.settled["gpu_time"]:
            for rank, report in sorted(self._ends.items()):
                if report["timing"]["status"] != timing.STATUS_COMPLETE:
                    detail = f"rank {rank}: {report['timing']['status']}: {report['timing']['reason']}"
                    raise Failure(rules.REASON_GPU_TIMING_INVALID, detail, no_point=True)
        if self._open and not stop.deadline_passed():
            detail = f"the engine ended its sweep with {len(self._open)} of {len(points)} points left"
            raise Failure(rules.REASON_ENGINE_ENDED_EARLY, detail, no_point=True)

    def _hand_over(self, report: Mapping[str, Any]) -> None:
        """Hold one row to the plan and to the rules of vllmbench_record.py, and give it to the driver.

        The driver finds a wrong row only when it builds the result, and then drops all of them.
        """
        if not self._open:
            raise Failure(rules.REASON_STEP_RECORD_INVALID, "the engine reported more rows than points", no_point=True)
        planned = next(iter(self._open.values()))
        self._sink.begin(planned)
        row = {key: report[key] for key in ("point", "state", "state_method", "rank_fpms")}
        try:
            self._check_row(planned, row)
        except (KeyError, TypeError, ValueError) as error:
            raise Failure(rules.REASON_STEP_RECORD_INVALID, core_driver.one_line(error)) from error
        for rank, step in row["rank_fpms"].items():
            problem = record.point_problem(planned, step)
            if problem is not None:
                raise Failure(problem, f"rank {rank} ran {step['scheduled_requests']}")
        self._sink.completed(row)
        del self._open[planned["benchmark_id"]]

    def _check_row(self, planned: Mapping[str, Any], row: Mapping[str, Any]) -> None:
        phase = planned["point_type"]
        stamps = (contract.REAL_STATE_STAMPS[phase], contract.SYNTHETIC_STATE_STAMPS[phase])
        reasons = planned["sample_reasons"]
        accepted = [reasons, *([*reasons, stamp] for stamp in stamps)]
        if row["point"] not in ({**planned, "sample_reasons": listed} for listed in accepted):
            raise ValueError(f"the row is for the point {row['point']}, the next one of the plan is {dict(planned)}")
        if (
            phase == contract.PHASE_DECODE
            and contract.stamped_state(row["point"]) == contract.STATE_REAL
            and not self._plan.covers(planned["batch_size"], planned["total_kv_read_tokens"])
        ):
            raise ValueError("the row has a real decode context, and the plan warms none for its point")
        native = self._block["native"]
        expected = record.row_state(
            row["point"],
            native["planning"]["warmup"]["skip_reason"],
            random_state=native["recurrent_state"]["initialization"] == rules.STATE_RANDOM,
        )
        if (row["state"], row["state_method"]) != expected:
            raise ValueError(f"the row has the state {row['state']} ({row['state_method']}), its point says {expected}")
        self._checker.add(row)

    # ------------------------------------------------------------------ the end

    def prepare_stop(self) -> None:
        """Nothing: vLLM ends its own processes and never the launcher's."""

    def close(self) -> None:
        """End the engine and what belongs to it, whatever fails on the way.

        EngineCore finishes every request at once (``shutdown_timeout`` is 0), and the scheduler then reports
        ``aborted`` for a run that had not ended.
        """
        try:
            self._engine.shutdown(timeout=self._launcher["shutdown_window_seconds"])
        finally:
            try:
                if len(self._ends) < self._ranks:
                    # What the ranks say of an aborted run belongs into the failed result, if it is still to be written.
                    with contextlib.suppress(Exception):
                        self._poll()
            finally:
                _remove_socket(self._socket_path)
                _end_loop(self._loop)


# ---------------------------------------------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------------------------------------------


class VllmAdapter:
    """The launcher as the shared driver asks for it (selfbench_adapter.py ``EngineAdapter``), for one launch.

    One object serves one launch: ``preflight`` keeps what ``open`` builds the engine from.
    """

    name = rules.BACKEND
    title = TITLE
    log_name = LOG_NAME
    usage = USAGE
    rules = rules.RULES
    producer = PRODUCER

    def __init__(self) -> None:
        self._vllm_config: Any = None
        self._folder = ""
        self._socket_path: str | None = None
        # ``engine.native.launcher`` of the result.
        self._launcher: dict[str, Any] = {}
        self._session: VllmSession | None = None

    def request_problem(self, context: core_adapter.RunContext) -> str | None:
        """What needs neither an engine nor the model: joined options, the points file, and state against content."""
        request = context.request
        manifest = request["workload"]["points"]["manifest"]
        if manifest is not None:
            found = grid.manifest_refusal(manifest, request["workload"]["phases"])
            table = rules.capabilities(request["target"]["backend_version"])
            refusal = contract.capability_refusal(table, rules.FEATURE_POINTS_FILE, found)
            if refusal is not None:
                return refusal
        experts = request["target"]["model"]["has_expert_layers"]
        return (
            rules.option_problem(request)
            or rules.state_problem(request, has_expert_layers=experts, has_state_layers=None)
            or _argument_problem(context.engine_argv)
        )

    def run_note(self, context: core_adapter.RunContext) -> str:
        return f", reports in {_report_folder(context)}"

    def preflight(self, context: core_adapter.RunContext) -> None:
        """Everything that can be decided without an engine, and the config the engine is built from."""
        request, environ = context.request, context.environ
        self._prepare_environment(request, environ, context.checks)

        version = _vllm_version()
        _check_release(version)
        decision = _decide_clock(request, version)
        engine_args = _parse_engine_args(context.engine_argv)
        metrics_were_off = _apply_benchmark_engine_args(engine_args, request, iteration_details=decision.enabled)
        vllm_config = _create_engine_config(engine_args)
        _refuse_unsupported(vllm_config, request)
        if decision.enabled:
            decision = _decide_clock(request, version, vllm_config)
        if decision.enabled:
            decision = self._avoid_hazard(request, vllm_config, decision)
        # Once more, for a clock that only the config has settled.
        vllm_config.observability_config.enable_logging_iteration_details = decision.enabled

        self._launcher = {
            "scheduler_cls": _class_text(vllm_config.scheduler_config.scheduler_cls),
            "worker_cls": _class_text(vllm_config.parallel_config.worker_cls),
            "worker_extension_cls": _class_text(vllm_config.parallel_config.worker_extension_cls),
            "distributed_executor_backend": _class_text(vllm_config.parallel_config.distributed_executor_backend),
            "cudagraph_metrics_auto_enabled": metrics_were_off,
            "iteration_details": decision.enabled,
            "shutdown_window_seconds": _shutdown_window(vllm_config),
            "tested_releases": list(rules.TESTED_RELEASES),
            "release_tested": version in rules.TESTED_RELEASES,
        }
        # With a positive value EngineCore would drain at a shutdown and let the sweep run on. The seconds of the
        # command are the time its processes get to exit.
        vllm_config.shutdown_timeout = 0
        self._hold_facts(context, vllm_config, version)

        dataset, dataset_problem = self._dataset(context, vllm_config)
        ranks = request["target"]["layout"]["dp"]
        self._socket_path = _socket_path(context.run_id) if ranks > 1 else None
        self._folder = _report_folder(context)
        os.makedirs(self._folder)
        benchmark = {
            "run_id": context.run_id,
            "request": request,
            "deadline": context.started_at + request["run"]["time_budget_seconds"],
            "reports": self._folder,
            "clock": decision.requested if decision.enabled else timing.TIMING_SOURCE_HOST,
            "clock_reason": decision.reason,
            "dataset": dataset,
            "dataset_problem": dataset_problem,
            "sync_endpoint": None if self._socket_path is None else f"ipc://{self._socket_path}",
            "gc": _gc_settings(request),
        }
        entries = dict(vllm_config.additional_config)
        if vllm_config.parallel_config.assigned_physical_gpu_ids:
            # vLLM compiles the index of the GPU into the cached model and has it in no key. Where --device-ids picks
            # the GPUs, a run keeps a compiled model of its own.
            entries["benchmark_output_path"] = request["run"]["output_path"]
        vllm_config.additional_config = points_module.BenchmarkAdditionalConfig(entries, benchmark)
        self._vllm_config = vllm_config
        _say(f"vLLM {version}: the start-up checks passed; building the engine")

    @staticmethod
    def _prepare_environment(request: Mapping[str, Any], environ: MutableMapping[str, str], checks: list) -> None:
        """Hold the variables of the pod and set those of the processes vLLM starts."""
        declared = request["engine"]["environment"]
        held = rules.engine_variable_checks(environ, declared)
        checks.extend(held["checks"])
        if held["reason"] is not None:
            raise Failure(held["reason"], "; ".join(held["messages"]))
        environ.update(declared)
        environ[ENV_NO_USAGE_STATS] = "1"
        environ[ENV_WORKER_METHOD] = "spawn"
        environ[ENV_STARTUP_PLAN] = "0"
        settings = _gc_settings(request)
        environ[points_module.ENV_GC_POLICY] = settings["policy"]
        environ[points_module.ENV_GC_FREEZE_INTERVAL] = str(settings["freeze_interval_seconds"])
        _make_importable(environ)

    @staticmethod
    def _avoid_hazard(
        request: Mapping[str, Any], vllm_config: Any, decision: timing.TimingDecision
    ) -> timing.TimingDecision:
        hazard = _record_order_hazard(vllm_config)
        if hazard is None:
            return decision
        if request["measurement"]["clock"] == contract.CLOCK_GPU:
            raise _rejected(f"measurement.clock = {contract.CLOCK_GPU} is not supported with {hazard}")
        _say(f"the run uses the host clock: {hazard}")
        return timing.give_up_gpu_timing(decision, REASON_RECORD_ORDER_HAZARD)

    def _hold_facts(self, context: core_adapter.RunContext, vllm_config: Any, version: str) -> None:
        """Hold the config against the request before the engine costs its time.

        The rows are recorded only when one of them fails: the engine may still resolve another value, and the driver
        makes the rows of the whole block once it has.
        """
        try:
            block = engine_block.partial_block(
                context.request, vllm_config, version, context.engine_argv, self._launcher
            )
        except AttributeError as error:
            raise Failure(rules.REASON_ENGINE_FACTS_UNREADABLE, core_driver.described(error)) from error
        rows = rules.fact_checks(context.request, block)
        failed = [f"{row['rule']}: {row['detail']}" for row in rows if row["verdict"] == contract.VERDICT_FAIL]
        if failed:
            context.checks.extend(rows)
            raise Failure(contract.REASON_FACTS_MISMATCH, "; ".join(failed))

    @staticmethod
    def _dataset(context: core_adapter.RunContext, vllm_config: Any) -> tuple[dict | None, dict | None]:
        """Hold state and content against the model vLLM found, and get the dataset when the run may need it."""
        model = vllm_config.model_config
        kinds = {
            "has_expert_layers": rules.has_expert_layers(model.hf_config, model.hf_text_config),
            "has_state_layers": bool(model.is_hybrid or model.is_attention_free),
        }
        problem = rules.state_problem(context.request, **kinds)
        if problem is not None:
            raise _rejected(problem)
        if not rules.dataset_needed(context.request, **kinds):
            return None, None
        found, problem = _resolve_dataset(context.request, context.environ)
        source = rules.content_source(
            context.request, has_expert_layers=kinds["has_expert_layers"], strategy=grid.STRATEGY_NONE
        )
        if problem is not None and source == contract.CONTENT_DATASET_TEXT:
            raise Failure(problem["reason"], problem["text"])
        return found, problem

    def open(self, context: core_adapter.RunContext) -> VllmSession:
        """Build the engine and return its session at once, so that the engine is ended whatever fails next."""
        loop = asyncio.new_event_loop()
        loop.set_exception_handler(_report_unhandled)
        try:
            engine = loop.run_until_complete(
                _start_engine(self._vllm_config, iteration_details=self._launcher["iteration_details"])
            )
        except BaseException as error:
            _remove_socket(self._socket_path)
            _end_loop(loop)
            if isinstance(error, Exception):
                raise self._build_failure(context, error) from error
            raise
        self._session = VllmSession(
            context,
            engine,
            loop,
            folder=self._folder,
            launcher=self._launcher,
            socket_path=self._socket_path,
        )
        return self._session

    def _build_failure(self, context: core_adapter.RunContext, error: Exception) -> Failure:
        """Why the engine was not built. A scheduler that refused to start has said so; vLLM only says that it died."""
        ranks = context.request["target"]["layout"]["dp"]
        with contextlib.suppress(ValueError):
            for report in reports.ReportReader(self._folder, context.run_id, ranks).poll():
                if report["kind"] == "refused":
                    text = _on_one_line(report["text"])
                    if ranks > 1:
                        text = f"rank {report['rank']}: {text}"
                    if report["reason"] == contract.REASON_ENGINE_REFUSED:
                        return _engine_refused("to start the engine", text)
                    return Failure(report["reason"], text or None)
        if isinstance(error, _BUILD_REFUSALS):
            return _engine_refused("to build the engine", core_driver.described(error))
        detail = f"the engine build raised {core_driver.described(error)}"
        return Failure(contract.REASON_ENGINE_CALL_FAILED, detail)

    def check_rows(self, measurements: Sequence[Mapping[str, Any]], ranks: int, failure: object) -> None:
        """Hold the rows of a result to vllmbench_record.py. Without a settled protocol there are none."""
        settled = None if self._session is None else self._session.settled
        if settled is not None:
            record.check_rows(measurements, ranks=ranks, **settled)


def _report_folder(context: core_adapter.RunContext) -> str:
    return reports.report_folder(os.path.abspath(context.request["run"]["output_path"]), context.run_id)


def _gc_settings(request: Mapping[str, Any]) -> dict[str, Any]:
    interval = _option(request, "gc_freeze_interval_seconds")
    return {
        "policy": request["measurement"]["gc_policy"],
        "freeze_interval_seconds": float(rules.DEFAULT_GC_FREEZE_INTERVAL_SECONDS if interval is None else interval),
    }


# ---------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run one benchmark and return the exit code."""
    return core_driver.main(VllmAdapter(), argv)


if __name__ == "__main__":
    sys.exit(main())
