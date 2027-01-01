# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The rows of ``RUNTIME_SEAM_NAMES`` and ``RUNTIME_GPU_TIMING_SEAM_NAMES`` name what the benchmark's scheduler,
# worker and worker extension import and read from vLLM. The first list follows the imports of ai-dynamo/dynamo
# (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/instrumented_scheduler.py,
# benchmark_worker.py, benchmark_worker_extension.py and kv_groups.py, and the names its
# tests/test_vllm_api_contract.py pins, at 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.

"""Preflight of AISim's vLLM self-benchmark: fail before the model is loaded unless the launcher can run.

Where it runs
    In the vLLM pod, as a process of its own, started by path by the collector's gate in the place of
    preflight.py (collector/fpm_forward/runtime/fpm_exec.sh):
    ``python3 <dir>/vllmbench_preflight.py --request <dir>/request.json``. AISim is not installed there. At
    import the module needs the standard library only. The benchmark's modules lie flat in the same directory and
    are found because Python puts the directory of a script started by path on ``sys.path``.

What it checks
    1. Every module of ``REQUIRED_MODULES`` imports, and so does every other ``selfbench_*.py`` and
       ``vllmbench_*.py`` file beside this one. That proves the staging and the interpreter.
    2. The contract reads the request file. Two values of it decide what is looked up: ``measurement.clock`` and the
       observer among the engine options.
    3. The installed vLLM reports a version that is not below the oldest release the benchmark supports
       (vllmbench_rules.py). A release the benchmark was not tested on is said and recorded, and passes: the
       launcher says so too and runs it.
    4. Every row of ``REQUIRED_NAMES`` is there, with the two classes of the observer when the request names one: the
       names by which the launcher and vLLM reach the benchmark's own classes. So are the vLLM names the benchmark
       imports, the methods it calls and the fields of the objects it builds by hand: the rows of
       ``RUNTIME_SEAM_NAMES`` below for the scheduler, the worker and the worker extension, and the rows of
       ``VLLM_SEAM_NAMES`` in every benchmark module that has such a constant. Plain attributes that it only reads
       from vLLM's objects are mostly not among them. A row is
       ``(module, name, kind)``; its module must import and hold the name as the kind says. The kinds are a
       name of the module, a class, an attribute of a class, a field of a dataclass, a field of a dataclass
       that has a default (the benchmark builds the object without it), an attribute that the ``__init__`` of
       a class sets on its objects, and a dataclass that the benchmark builds by hand with the keyword
       arguments the row lists (every field without a default must be among them).
    5. GPU iteration timing: whether the installed vLLM offers it, decided as the launcher decides it before an
       engine config exists (``vllmbench_timing.decide_timing_source`` with the clock of the request and the
       version). When it does, the rows of ``RUNTIME_GPU_TIMING_SEAM_NAMES`` and of every module's
       ``VLLM_GPU_TIMING_SEAM_NAMES`` must be there too. When it does not, the preflight passes and says that
       the run will use the host clock, unless the request asks for the GPU clock.

    All five run to their end, so one start reports everything that is wrong with an image.

What it does not check
    The gate of vLLM's engine config (``VllmConfig.gpu_iteration_timing``): it needs the config of the model,
    which the launcher builds; a run that asks for the GPU clock can still be refused there. What only a built
    engine holds. It builds no engine and loads no model; it imports vLLM modules that the launcher's process,
    EngineCore or a worker import as well. Whether the request can be run is the launcher's to say, which leaves a
    result file for a refusal.

Result
    ``/results/runtime-preflight.json`` on every outcome: the modules, the version and whether it was tested,
    every row with whether it was found, GPU-timing availability with its reason, and every failure. One line
    on stdout when nothing failed, one line per failure on stderr otherwise. The exit status is 0 or 1. The
    gate runs under ``set -e``, so a failure ends the cell before the engine is started.
"""

from __future__ import annotations

import dataclasses
import dis
import importlib
import json
import sys
from pathlib import Path

_AUDIT_PATH = Path("/results/runtime-preflight.json")

AUDIT_SCHEMA_VERSION = 1
RUNTIME_CONTRACT = "vllmbench_launcher_seam_v2"

REQUEST_FLAG = "--request"

# The modules a run needs: those every backend shares, and vLLM's. The collector stages them flat beside this file. A
# file of the same two families that is not listed is imported as well.
REQUIRED_MODULES = (
    "selfbench_adapter",
    "selfbench_artifact",
    "selfbench_content",
    "selfbench_contract",
    "selfbench_driver",
    "selfbench_grid",
    "vllmbench_engine",
    "vllmbench_fpm",
    "vllmbench_grid",
    "vllmbench_kv_groups",
    "vllmbench_launcher",
    "vllmbench_points",
    "vllmbench_record",
    "vllmbench_reports",
    "vllmbench_rules",
    "vllmbench_scheduler",
    "vllmbench_sync",
    "vllmbench_timing",
    "vllmbench_types",
    "vllmbench_worker",
)
MODULE_PATTERNS = ("selfbench_*.py", "vllmbench_*.py")
CONTRACT_MODULE = "selfbench_contract"
RULES_MODULE = "vllmbench_rules"
TIMING_MODULE = "vllmbench_timing"

# What the launcher and vLLM look up in the benchmark's own modules: the scheduler class, the worker class of a
# random recurrent state, and the worker extension with the probe the launcher calls by name.
REQUIRED_NAMES = (
    ("vllmbench_scheduler", "VllmBenchScheduler", "class"),
    ("vllmbench_worker", "BenchmarkWorker", "class"),
    ("vllmbench_worker", "FpmBenchmarkWorkerExtension", "class"),
    ("vllmbench_worker", "FpmBenchmarkWorkerExtension.fpm_engine_probe", "attribute"),
)

# The constants of seam rows a benchmark module may hold.
SEAM_CONSTANT = "VLLM_SEAM_NAMES"
GPU_TIMING_SEAM_CONSTANT = "VLLM_GPU_TIMING_SEAM_NAMES"

# The vLLM names the scheduler, the worker and the worker extension import at module level or read while they
# run. They are kept here, not in those modules, so that the list exists and can fail on its own when one of
# those modules does not import. The scheduler's own ``VLLM_SEAM_NAMES`` holds one thing more, beside the code
# it describes: the keyword arguments of the steps the scheduler builds by hand.
RUNTIME_SEAM_NAMES = (
    # The scheduler: its imports.
    ("vllm.sampling_params", "SamplingParams", "class"),
    ("vllm.utils.hashing", "get_hash_fn_by_name", "name"),
    ("vllm.v1.core.kv_cache_utils", "get_request_block_hasher", "name"),
    ("vllm.v1.core.kv_cache_utils", "init_none_hash", "name"),
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler", "class"),
    ("vllm.v1.core.sched.output", "CachedRequestData", "class"),
    ("vllm.v1.core.sched.output", "NewRequestData", "class"),
    ("vllm.v1.core.sched.output", "SchedulerOutput", "class"),
    ("vllm.v1.core.single_type_kv_cache_manager", "CrossAttentionManager", "class"),
    ("vllm.v1.core.single_type_kv_cache_manager", "FullAttentionManager", "class"),
    ("vllm.v1.request", "Request", "class"),
    ("vllm.v1.request", "RequestStatus", "class"),
    # The scheduler: the methods of its parent it overrides or calls.
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler.schedule", "attribute"),
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler.update_from_output", "attribute"),
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler.has_requests", "attribute"),
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler.add_request", "attribute"),
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler.shutdown", "attribute"),
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler.finish_requests", "attribute"),
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler._update_after_schedule", "attribute"),
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler._mamba_block_aligned_split", "attribute"),
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler._free_cow_retained_blocks", "attribute"),
    # The scheduler: the fields of the scheduler steps it builds by hand.
    ("vllm.v1.core.sched.output", "NewRequestData.req_id", "field"),
    ("vllm.v1.core.sched.output", "NewRequestData.prompt_token_ids", "field"),
    ("vllm.v1.core.sched.output", "NewRequestData.mm_features", "field"),
    ("vllm.v1.core.sched.output", "NewRequestData.sampling_params", "field"),
    ("vllm.v1.core.sched.output", "NewRequestData.pooling_params", "field"),
    ("vllm.v1.core.sched.output", "NewRequestData.block_ids", "field"),
    ("vllm.v1.core.sched.output", "NewRequestData.num_computed_tokens", "field"),
    ("vllm.v1.core.sched.output", "NewRequestData.lora_request", "field"),
    ("vllm.v1.core.sched.output", "NewRequestData.prefill_token_ids", "field"),
    # The scheduler builds its steps without this field, so it must have a default.
    ("vllm.v1.core.sched.output", "SchedulerOutput.kv_connector_block_state", "optional_field"),
    # The scheduler passes this field in some of the steps it builds and leaves it out in the others, so it
    # must be there with a default. The worker of a random recurrent state reads it from a step.
    ("vllm.v1.core.sched.output", "SchedulerOutput.new_block_ids_to_zero", "optional_field"),
    # The scheduler: what it reads from a request for the ``prefill_token_ids`` of a step it builds by hand.
    ("vllm.v1.request", "Request._all_token_ids", "instance_attribute"),
    # The scheduler: what it calls on the KV cache manager, its block pool and the model config, and the unit of a
    # prefix-cache hit.
    ("vllm.v1.core.block_pool", "BlockPool.free_blocks", "attribute"),
    ("vllm.v1.core.block_pool", "BlockPool.get_new_blocks", "attribute"),
    ("vllm.v1.core.block_pool", "BlockPool.get_num_free_blocks", "attribute"),
    ("vllm.v1.core.block_pool", "BlockPool.touch", "attribute"),
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.allocate_slots", "attribute"),
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.cache_blocks", "attribute"),
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.free", "attribute"),
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.get_block_ids", "attribute"),
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.new_step_starts", "attribute"),
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.reset_prefix_cache", "attribute"),
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.take_kv_cache_block_copies", "attribute"),
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.take_new_block_ids", "attribute"),
    (
        "vllm.v1.core.single_type_kv_cache_manager",
        "SingleTypeKVCacheManager.cache_hit_alignment_tokens",
        "instance_attribute",
    ),
    ("vllm.config", "ModelConfig.get_vocab_size", "attribute"),
    # The scheduler: the CUDA graph dispatch a model step reports.
    ("vllm.config", "ObservabilityConfig.cudagraph_metrics", "field"),
    ("vllm.v1.outputs", "ModelRunnerOutput.cudagraph_stats", "field"),
    # The worker of a random recurrent state and the recurrent-state helper.
    ("vllm.v1.kv_cache_interface", "KVCacheConfig", "class"),
    ("vllm.v1.kv_cache_interface", "MambaSpec", "class"),
    ("vllm.v1.outputs", "AsyncModelRunnerOutput", "class"),
    ("vllm.v1.outputs", "ModelRunnerOutput", "class"),
    ("vllm.v1.worker.gpu_worker", "Worker", "class"),
    ("vllm.v1.worker.gpu_worker", "Worker.initialize_from_config", "attribute"),
    ("vllm.v1.worker.gpu_worker", "Worker.execute_model", "attribute"),
    # The worker extension: what its engine probe reads.
    ("vllm.config", "CompilationConfig.static_forward_context", "field"),
    ("vllm.config", "CompilationConfig.cudagraph_mode", "field"),
    ("vllm.config", "CompilationConfig.cudagraph_capture_sizes", "field"),
    ("vllm.config", "ParallelConfig.data_parallel_index", "field"),
    ("vllm.config", "ParallelConfig.tensor_parallel_size", "field"),
    ("vllm.config", "ParallelConfig.pipeline_parallel_size", "field"),
    ("vllm.config", "ParallelConfig.prefill_context_parallel_size", "field"),
)

# What only a run with GPU iteration timing needs: the iteration details the scheduler puts on the steps it
# builds by hand, and the records in which vLLM hands the times back.
RUNTIME_GPU_TIMING_SEAM_NAMES = (
    # The scheduler: the iteration details it puts on a hand-built step.
    ("vllm.v1.core.sched.output", "IterationDetails", "class"),
    ("vllm.v1.core.sched.output", "IterationDetails.num_prefill_requests", "field"),
    ("vllm.v1.core.sched.output", "IterationDetails.num_prefill_tokens", "field"),
    ("vllm.v1.core.sched.output", "IterationDetails.num_decode_requests", "field"),
    ("vllm.v1.core.sched.output", "IterationDetails.num_decode_tokens", "field"),
    ("vllm.v1.core.sched.output", "IterationDetails.num_encoder_inputs", "field"),
    ("vllm.v1.core.sched.output", "IterationDetails.num_encoder_output_tokens", "field"),
    ("vllm.v1.core.sched.output", "IterationDetails.scheduled_workload", "field"),
    ("vllm.v1.core.sched.output", "SchedulerOutput.iteration_details", "field"),
    ("vllm.v1.metrics.iteration_workload", "ScheduledWorkload", "class"),
    ("vllm.v1.metrics.iteration_workload", "ScheduledWorkload.sum_prefill_kv_tokens", "field"),
    ("vllm.v1.metrics.iteration_workload", "ScheduledWorkload.var_prefill_length", "field"),
    ("vllm.v1.metrics.iteration_workload", "ScheduledWorkload.sum_decode_kv_tokens", "field"),
    ("vllm.v1.metrics.iteration_workload", "ScheduledWorkload.var_decode_kv_tokens", "field"),
    # The timing module: what it reads from an iteration record, by attribute name.
    ("vllm.v1.metrics.stats", "SchedulerIterationDetails", "class"),
    ("vllm.v1.metrics.stats", "SchedulerIterationDetails.iteration_index", "field"),
    ("vllm.v1.metrics.stats", "SchedulerIterationDetails.is_dummy", "field"),
    ("vllm.v1.metrics.stats", "SchedulerIterationDetails.elapsed_ms", "field"),
    ("vllm.v1.metrics.stats", "SchedulerIterationDetails.num_ctx_requests", "field"),
    ("vllm.v1.metrics.stats", "SchedulerIterationDetails.num_ctx_tokens", "field"),
    ("vllm.v1.metrics.stats", "SchedulerIterationDetails.num_generation_requests", "field"),
    ("vllm.v1.metrics.stats", "SchedulerIterationDetails.num_generation_tokens", "field"),
    ("vllm.v1.metrics.stats", "SchedulerIterationDetails.num_encoder_inputs", "field"),
    ("vllm.v1.metrics.stats", "SchedulerIterationDetails.num_encoder_output_tokens", "field"),
    ("vllm.v1.metrics.stats", "SchedulerIterationDetails.scheduled_workload", "field"),
    # Where the records reach the scheduler: with a step's output, and on a stats object after a dummy batch.
    ("vllm.v1.metrics.stats", "SchedulerStats.iteration_records", "field"),
    ("vllm.v1.outputs", "ModelRunnerOutput.iteration_records", "field"),
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler.make_stats", "attribute"),
    # The conditions of vLLM's timing gate are not rows: the timing module reads them only to name the one
    # that closed the gate, and one it cannot read counts as holding.
)

# What an import or a lookup may raise and this file records as a failure. ``SystemExit`` is in it: a module
# that ends the interpreter while it is imported would otherwise end this process with ITS status, 0 included,
# before the audit is written, and the gate would take that for a preflight that passed.
_RECORDED_ERRORS = (Exception, SystemExit)


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _name_problem(module: object, name: str) -> str | None:
    return None if hasattr(module, name) else "is missing"


def _class_problem(module: object, name: str) -> str | None:
    if not hasattr(module, name):
        return "is missing"
    return None if isinstance(getattr(module, name), type) else "is not a class"


def _attribute_problem(module: object, name: str) -> str | None:
    owner_name, _, member = name.partition(".")
    if not member:
        return "does not have the form Owner.attribute"
    if not hasattr(module, owner_name):
        return f"is missing: the module has no {owner_name}"
    return None if hasattr(getattr(module, owner_name), member) else "is missing"


def _field_problem(module: object, name: str) -> str | None:
    owner_name, _, member = name.partition(".")
    if not member:
        return "does not have the form Owner.field"
    if not hasattr(module, owner_name):
        return f"is missing: the module has no {owner_name}"
    owner = getattr(module, owner_name)
    if not isinstance(owner, type) or not dataclasses.is_dataclass(owner):
        return f"cannot be looked up: {owner_name} is not a dataclass"
    # Not ``hasattr``: a field without a default is no attribute of its class.
    return None if member in {field.name for field in dataclasses.fields(owner)} else "is missing"


def _optional_field_problem(module: object, name: str) -> str | None:
    """A dataclass field the benchmark leaves out when it builds the object: it must be there with a default."""
    problem = _field_problem(module, name)
    if problem is not None:
        return problem
    owner_name, _, member = name.partition(".")
    field = next(field for field in dataclasses.fields(getattr(module, owner_name)) if field.name == member)
    if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
        return "has no default: the benchmark builds the object without it"
    return None


def _stores_on_first_parameter(code: object, member: str) -> bool:
    """Whether the compiled code of an ``__init__`` stores ``member`` on its first parameter, the new object.

    The instruction before a ``STORE_ATTR`` loads the object that gets the attribute. The first parameter is
    loaded as a local, or as a cell when a nested function reads it. An interpreter may join the load of a
    local with the instruction before it, the load or the store of another local; the object is then the
    last name of that instruction. A store on any other object does not count.
    """
    if not code.co_argcount:
        return False
    first = code.co_varnames[0]
    previous = None
    for instruction in dis.get_instructions(code):
        if instruction.opname == "EXTENDED_ARG":
            continue
        if instruction.opname == "STORE_ATTR" and instruction.argval == member and previous is not None:
            loaded = previous.argval[-1] if isinstance(previous.argval, tuple) else previous.argval
            # ``in``, not a prefix: a joined instruction that stores a local first ends in the load as well.
            if ("LOAD_FAST" in previous.opname or previous.opname.startswith("LOAD_DEREF")) and loaded == first:
                return True
        previous = instruction
    return False


def _instance_attribute_problem(module: object, name: str) -> str | None:
    """An attribute that the objects of a class hold and the class may not: ``__init__`` sets it.

    ``hasattr`` on the class does not find such a name. It is looked for among the attributes that the
    ``__init__`` of the class, or of a class it inherits from, stores on the new object: in the compiled code,
    so that an image without the source files gives the same answer. A name the class itself holds passes as
    well.
    """
    owner_name, _, member = name.partition(".")
    if not member:
        return "does not have the form Owner.attribute"
    if not hasattr(module, owner_name):
        return f"is missing: the module has no {owner_name}"
    owner = getattr(module, owner_name)
    if not isinstance(owner, type):
        return f"cannot be looked up: {owner_name} is not a class"
    if hasattr(owner, member):
        return None
    for base in owner.__mro__:
        code = getattr(vars(base).get("__init__"), "__code__", None)
        if code is not None and _stores_on_first_parameter(code, member):
            return None
    return f"is missing: no __init__ of {owner_name} or of a class it inherits from sets it"


def _hand_built_problem(module: object, name: str) -> str | None:
    """A dataclass the benchmark builds by hand: ``Owner(field, ...)`` lists the keyword arguments it passes.

    The list holds what every place that builds the class passes. A call with these arguments must be one
    the class takes: every listed name is a field of its constructor, and every such field without a default
    is listed. A vLLM that gives the class a new field without a default would otherwise fail the first
    hand-built step, after the model was loaded. A keyword that only some of the places pass is not in the
    list: it has an ``optional_field`` row of its own.
    """
    owner_name, opened, rest = name.partition("(")
    if not opened or not rest.endswith(")"):
        return "does not have the form Owner(field, ...)"
    passed = [part.strip() for part in rest[:-1].split(",") if part.strip()]
    if not hasattr(module, owner_name):
        return f"is missing: the module has no {owner_name}"
    owner = getattr(module, owner_name)
    if not isinstance(owner, type) or not dataclasses.is_dataclass(owner):
        return f"cannot be looked up: {owner_name} is not a dataclass"
    fields = [field for field in dataclasses.fields(owner) if field.init]
    unknown = [member for member in passed if member not in {field.name for field in fields}]
    if unknown:
        return f"cannot be built: {owner_name} takes no {', '.join(unknown)}"
    required = [
        field.name
        for field in fields
        if field.default is dataclasses.MISSING
        and field.default_factory is dataclasses.MISSING
        and field.name not in passed
    ]
    if required:
        return f"cannot be built: {owner_name} needs {', '.join(required)}, which the benchmark does not pass"
    return None


# The kinds a seam row may give, each with the test that returns what is wrong or None.
_KIND_PROBLEMS = {
    "name": _name_problem,
    "class": _class_problem,
    "attribute": _attribute_problem,
    "field": _field_problem,
    "optional_field": _optional_field_problem,
    "instance_attribute": _instance_attribute_problem,
    "hand_built": _hand_built_problem,
}


class _SeamLookup:
    """Looks seam rows up. A module is imported once, and a module or a row that fails is reported once."""

    def __init__(self, failures: list[str]):
        self._failures = failures
        self._modules: dict[str, object] = {}
        self._found: dict[tuple[str, str, str], bool] = {}

    def found(self, module_name: str, name: str, kind: str) -> bool:
        row = (module_name, name, kind)
        if row not in self._found:
            self._found[row] = self._look_up(*row)
        return self._found[row]

    def module(self, module_name: str) -> object:
        """The imported module, or None when its import failed."""
        if module_name not in self._modules:
            try:
                self._modules[module_name] = importlib.import_module(module_name)
            except _RECORDED_ERRORS as error:
                self._modules[module_name] = None
                self._failures.append(f"cannot import {module_name}: {_describe(error)}")
        return self._modules[module_name]

    def _look_up(self, module_name: str, name: str, kind: str) -> bool:
        module = self.module(module_name)
        if module is None:
            return False
        try:
            problem = _KIND_PROBLEMS[kind](module, name)
        except _RECORDED_ERRORS as error:
            problem = f"cannot be looked up: {_describe(error)}"
        if problem is not None:
            self._failures.append(f"{module_name}: {kind} {name} {problem}")
        return problem is None


def _runtime_module_names(directory: Path) -> list[str]:
    """The required modules, then every other file of the two families in the directory, without this file."""
    own = Path(__file__).stem
    staged = sorted(path.stem for pattern in MODULE_PATTERNS for path in directory.glob(pattern))
    return [*REQUIRED_MODULES, *(name for name in staged if name not in REQUIRED_MODULES and name != own)]


def _read_request(argv: list[str], contract: object | None, failures: list[str]) -> dict | None:
    """The request with its defaults, or None: it is not named, or it cannot be read."""
    if len(argv) != 2 or argv[0] != REQUEST_FLAG:
        failures.append(f"usage: vllmbench_preflight.py {REQUEST_FLAG} <request file>")
        return None
    if contract is None:
        # The contract module's own failure to import is among the failures already.
        return None
    try:
        return contract.load_request(argv[1])["request"]
    except _RECORDED_ERRORS as error:
        failures.append(f"cannot read the request {argv[1]}: {_describe(error)}")
        return None


def _check_rows(source: str, rows: object, lookup: _SeamLookup, failures: list[str]) -> list[dict]:
    """Look up every row of one constant and return what was looked up, in the order of the rows."""
    # A constant that is empty or of another form must not pass as "nothing to look up".
    if not isinstance(rows, tuple) or not rows:
        failures.append(f"{source} is not a tuple of rows")
        return []
    checked = []
    for row in rows:
        if not isinstance(row, tuple) or len(row) != 3 or not all(isinstance(part, str) and part for part in row):
            failures.append(f"{source} holds the row {row!r}, which is not (module, name, kind)")
            continue
        module_name, name, kind = row
        record = {"source": source, "module": module_name, "name": name, "kind": kind, "found": False}
        checked.append(record)
        if kind not in _KIND_PROBLEMS:
            failures.append(f"{source} gives {module_name} {name} the unknown kind {kind!r}")
            continue
        record["found"] = lookup.found(module_name, name, kind)
    return checked


def _check_version(rules: object | None, timing: object | None, failures: list[str]) -> dict:
    """Read the installed vLLM version and hold it against the oldest supported and the tested releases."""
    record: dict = {"vllm_version": None, "tested_versions": [], "vllm_version_tested": None, "minimum_version": None}
    try:
        import vllm

        version = str(vllm.__version__)
    except _RECORDED_ERRORS as error:
        failures.append(f"cannot read the vLLM version: {_describe(error)}")
        return record
    record["vllm_version"] = version
    if rules is None or timing is None:
        # Their own failures to import are among the failures already.
        return record
    try:
        tested, floor = list(rules.TESTED_RELEASES), rules.MIN_SUPPORTED_RELEASE
        release = timing.parse_version(version)
    except _RECORDED_ERRORS as error:
        failures.append(f"cannot hold vLLM {version} against the supported releases: {_describe(error)}")
        return record
    record.update(tested_versions=tested, vllm_version_tested=version in tested, minimum_version=_dotted(floor))
    if release is None:
        failures.append(f"vLLM {version} is no release: the benchmark needs {_dotted(floor)} or later")
    elif release < floor:
        failures.append(f"vLLM {version} is older than {_dotted(floor)}, the oldest release the benchmark supports")
    return record


def _dotted(numbers: tuple) -> str:
    return ".".join(map(str, numbers))


def _observer_rows(request: dict | None, rules: object | None) -> tuple:
    """The rows of the classes that observe the run for the collector, when the request names an observer."""
    if request is None or rules is None:
        return ()
    options = request["engine"]["options"].get(rules.BACKEND)
    word = options.get("observer") if isinstance(options, dict) else None
    # A word that is none of the table's is refused by the launcher.
    paths = rules.OBSERVERS.get(word, ()) if isinstance(word, str) else ()
    return tuple((*path.rpartition(".")[::2], "class") for path in paths)


def _check_gpu_timing(
    request: dict | None, version: str | None, modules: dict, lookup: _SeamLookup, failures: list[str]
) -> tuple[dict, list[dict]]:
    """Say whether the installed vLLM offers GPU iteration timing, and look its names up when it does."""
    clock = "auto" if request is None else request["measurement"]["clock"]
    record = {"requested": clock, "available": False, "reason": None}
    timing, rules = modules.get(TIMING_MODULE), modules.get(RULES_MODULE)
    if timing is None or rules is None or version is None:
        record["reason"] = "undecided: a module of the benchmark or the vLLM version is missing"
        return record, []
    try:
        decision = timing.decide_timing_source(rules.CLOCK_WORDS[clock], version)
        record["available"], record["reason"] = decision.enabled, decision.reason
        required = timing.timing_failure(decision) is not None
    except _RECORDED_ERRORS as error:
        failures.append(f"cannot decide the clock: {_describe(error)}")
        record["reason"] = "undecided: the decision raised"
        return record, []
    rows: list[dict] = []
    if record["available"]:
        before = len(failures)
        source = "vllmbench_preflight.RUNTIME_GPU_TIMING_SEAM_NAMES"
        rows.extend(_check_rows(source, RUNTIME_GPU_TIMING_SEAM_NAMES, lookup, failures))
        rows.extend(_module_rows(GPU_TIMING_SEAM_CONSTANT, modules, lookup, failures))
        if len(failures) > before:
            record["available"] = False
            record["reason"] = "names_missing"
    elif required:
        failures.append(f"the request asks for the {clock} clock, and vLLM {version} has none: {record['reason']}")
    return record, rows


def _module_rows(constant: str, modules: dict, lookup: _SeamLookup, failures: list[str]) -> list[dict]:
    """The rows of every benchmark module that has the constant."""
    rows: list[dict] = []
    for name, module in modules.items():
        if hasattr(module, constant):
            rows.extend(_check_rows(f"{name}.{constant}", getattr(module, constant), lookup, failures))
    return rows


def run_checks(argv: list[str]) -> dict:
    """Run the five checks and return the audit. Nothing is written here."""
    failures: list[str] = []
    lookup = _SeamLookup(failures)

    module_names = _runtime_module_names(Path(__file__).resolve().parent)
    modules = {name: lookup.module(name) for name in module_names}
    modules = {name: module for name, module in modules.items() if module is not None}

    request = _read_request(argv, modules.get(CONTRACT_MODULE), failures)
    version = _check_version(modules.get(RULES_MODULE), modules.get(TIMING_MODULE), failures)

    seam_names = _check_rows("vllmbench_preflight.REQUIRED_NAMES", REQUIRED_NAMES, lookup, failures)
    observers = _observer_rows(request, modules.get(RULES_MODULE))
    if observers:
        seam_names.extend(_check_rows("vllmbench_rules.OBSERVERS", observers, lookup, failures))
    seam_names.extend(_check_rows("vllmbench_preflight.RUNTIME_SEAM_NAMES", RUNTIME_SEAM_NAMES, lookup, failures))
    seam_names.extend(_module_rows(SEAM_CONSTANT, modules, lookup, failures))

    gpu_timing, gpu_rows = _check_gpu_timing(request, version["vllm_version"], modules, lookup, failures)
    seam_names.extend(gpu_rows)

    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "runtime_contract": RUNTIME_CONTRACT,
        "runtime_modules": module_names,
        **version,
        "gpu_timing": gpu_timing,
        "seam_names": seam_names,
        "failures": failures,
        "status": "failed" if failures else "passed",
    }


def _write_audit(audit: dict) -> None:
    _AUDIT_PATH.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    audit = run_checks(sys.argv[1:] if argv is None else list(argv))
    failures = list(audit["failures"])
    try:
        _write_audit(audit)
    except OSError as error:
        # The audit is the record of what this image was tested for, so a run without it does not pass.
        failures.append(f"cannot write {_AUDIT_PATH}: {_describe(error)}")
    if failures:
        for failure in failures:
            print(f"[vllmbench] preflight FAILED: {failure}", file=sys.stderr, flush=True)
        return 1
    timing = audit["gpu_timing"]
    if timing["available"]:
        clock = "GPU iteration timing is available"
    elif timing["requested"] == "host":
        clock = "the request asks for the host clock"
    else:
        clock = f"GPU iteration timing is not available ({timing['reason']}): the run uses the host clock"
    if audit["vllm_version_tested"] is False:
        tested = ", ".join(audit["tested_versions"]) or "none is recorded yet"
        print(f"[vllmbench] vLLM {audit['vllm_version']} is not a tested release (tested: {tested})", flush=True)
    print(
        f"[vllmbench] preflight passed: vLLM {audit['vllm_version']}, {len(audit['seam_names'])} names found; {clock}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
