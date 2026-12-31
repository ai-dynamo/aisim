# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SGLang backend of the self-benchmark on the collector host: what it tells the planner, and how it starts a
cell.

An SGLang cell starts ``runtime/sglbench_launcher.py`` in an SGLang image with no Dynamo worker. ``SglangBackend``
holds what the shared code of the collector asks about such a cell (``selfbench_api.Backend``): the words of
its plan document, two defaults of planning, the capability table, the two checks that
``planner.build_collection_plan`` runs for an SGLang plan, what the collector's argument list of a cell gives
the request of that cell (``read_collector_flags``), what the variables of an operator under the names that a
request replaces are for a plan and what they give a cell (``check_plan_entries`` and ``read_cell_entries``,
both by the table ``_OPERATOR_ENTRIES``, and both refuse for a key of the command that the pod spec holds),
the launch of a cell from its request (``render``), what the results of a collected cell are held against
beyond the contract (``validate_evidence``), and how the rows of a cell publish its points
(``published_measurement``).

A refusal that is a row of the capability table (``runtime/sglbench_rules.py`` ``CAPABILITIES``) takes its text
from the table through ``selfbench_contract.capability_refusal``, so the planner and the pod, which runs a
request through ``selfbench_contract.request_refusals``, refuse with one text. A refusal that no row of the
table can say stays code here, with its text.

The SDK, the Generator's launch records (``aisim.fpm_contract``) and the runner are imported inside the
functions that need them. The first two are installed beside the collector; without them the module loads
with modules of the collector alone: the package's options module, ``selfbench_api`` and, of ``runtime/``,
the contract, SGLang's rules and the modules the rules import.

Where the flag names come from
    The launcher takes one flag of its own, ``--request`` with the request file, and hands every word after
    the separator to SGLang's parser as it is (``runtime/sglbench_launcher.py`` ``USAGE``). The names of
    those words were read from SGLang's field declarations, ``python/sglang/srt/arg_groups/fields/*.py`` of
    ``sgl-project/sglang`` (Apache-2.0), at the two releases the launcher accepts::

        v0.5.22  https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d
        v0.5.23  https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90

    A field is the flag of its name with dashes (``python/sglang/srt/arg_groups/arg_utils.py``). The fields
    used here are ``model_path``, ``context_length`` and ``kv_cache_dtype`` (``model.py``), ``tp_size``,
    ``attn_dp_size`` and ``ep_size`` (``parallel.py``), ``mem_fraction_static``, ``max_running_requests``,
    ``chunked_prefill_size`` and ``max_prefill_tokens`` (``schedule.py``) and ``served_model_name``
    (``serving.py``). No SGLang code is copied.

The sizes of a cell with data-parallel ranks (DEP)
    A request counts tensor-parallel ranks inside one data-parallel rank (``target.layout``), as vLLM does,
    and SGLang counts every rank of the engine: its ``tp_size`` is the width over all attention-DP ranks, and
    the width of attention inside one rank is ``tp_size // attn_dp_size // attn_cp_size``
    (``python/sglang/srt/runtime_context.py`` ``derive_attn_tp_size``, read at both tags). So a layout with
    tensor-parallel size T and data-parallel size D above 1 becomes ``--tp-size T*D``, ``--attn-dp-size D``
    and, for a layout whose experts are spread over the ranks, ``--ep-size T*D``. With D of 1 no
    ``--attn-dp-size`` is written and the two other sizes are T. Planning admits only T of 1 for such a cell
    (``SglangBackend.check_plan``), and the launcher refuses any other layout under DP attention.

    The limits of one rank. A request gives every data-parallel rank the whole token budget and the whole
    request cap of the cell (``engine.limits``), as vLLM does, and SGLang divides its chunk size and its
    request cap by the attention-DP size. So for D above 1 a token budget B becomes
    ``--chunked-prefill-size B*D --max-prefill-tokens B``, and a request cap N becomes
    ``--max-running-requests N*D`` (the note on the limits of one rank in ``SglangBackend.render``, with what
    follows for the memory of the cell).

    What ran (the collector README, "DEP cells", has the whole account): on 2026-11-18 the engine arguments
    of the DEP cell of two ranks, ``--tp-size 2 --ep-size 2 --attn-dp-size 2`` and no token flag, ran through
    the launcher at SGLang 0.5.22 and 0.5.23 on two H200 GPUs (Qwen/Qwen1.5-MoE-A2.7B, smoke grids, one
    prefill and one decode cell per release). The cells of the default grid ran at 0.5.23 twice. The first
    time the prefill command carried ``--chunked-prefill-size 8192 --max-prefill-tokens 8192``, and both
    ranks reported a chunk size of 4,096. The second time it carried what the render writes,
    ``--chunked-prefill-size 16384 --max-prefill-tokens 8192``, and both ranks reported 8,192 for both. Not
    run on an engine: the arguments of a cell of more than two ranks, and ``--fpm-max-num-seqs`` or
    ``--fpm-max-model-len`` on such a cell. The flags of the prefill cell of four ranks ran on the launcher's
    own command, outside the collector (the deviation note on the static memory in ``SglangBackend.render``).

    On 2026-11-23 the engine arguments of the pure TP cell of two GPUs, ``--tp-size 2`` and no ``--ep-size``,
    ran through the launcher on two H200 GPUs with the same model: smoke grids at SGLang 0.5.22 and 0.5.23
    and the default grid at 0.5.23. Not run on an engine: the arguments of a pure TP cell of more than two
    GPUs.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from .runtime import selfbench_content, selfbench_contract, sglbench_rules
from .selfbench_api import (
    ADAPTERS_WITHOUT_POWER,
    CHANNEL_COLLECTOR,
    CHANNEL_EXTRA_ENV,
    CHANNEL_POD_COMMAND,
    CHANNEL_POD_SPEC,
    REQUEST_FILENAME,
    EntryReading,
    Infrastructure,
    Launch,
    OperatorEntry,
    PointGeneration,
    PublishedMeasurement,
)

if TYPE_CHECKING:
    from .capabilities import ModelCapabilityProfile
    from .config import FPMCollectionOptions
    from .native_artifact import NativeCollection
    from .planner import FPMCell, FPMCollectionPlan
    from .selfbench_api import CellEvidence
    from .types import ParallelTopology

# The architectures whose model ``SglangBackend.check_plan`` refuses when the plan is made
# (``_REFUSED_ARCHITECTURES``), each with the text its refusal gives behind the name. The reason in a text says
# what the code named here shows of the name and nothing else. The rows are of three kinds.
#
# 1. The collector's own flags: ``_VLLM_ONLY_MODEL_FLAGS``. The collector starts a cell of the architecture with
#    flags of Dynamo's vLLM worker that an SGLang cell has nothing to answer with; the table holds those flags,
#    each without its value (runner.py ``_cell_generator_overrides``). The table of the collector's flags has no
#    row for either (``_COLLECTOR_FLAGS``), so a cell that carries them is refused only when its request is
#    built, which is after ``--plan-only`` writes a plan.
#
# 2. What SGLang's source shows of the name at 0.5.22 and 0.5.23, the releases of
#    ``sglbench_rules.TESTED_RELEASES``.
#    - ``DeepseekV4ForCausalLM`` is in SGLang's set of hybrid sliding-window architectures
#      (srt/configs/model_config.py ``is_hybrid_swa_model``). The launcher refuses a hybrid model in the pod,
#      after the engine is built (runtime/sglbench_driver.py ``_CHECKS_FALSE``).
#    - ``MiniMaxM3SparseForConditionalGeneration`` and ``MiniMaxM3SparseForCausalLM`` are the two names of
#      ``is_minimax_sparse`` (srt/configs/model_config.py), and SGLang builds a KV pool of its own class for
#      them (srt/mem_cache/kv_cache_configurator.py ``_build_minimax_sparse_kv_pool``). The dtype of its sparse
#      index follows a rule of its own (srt/mem_cache/memory_pool.py ``get_minimax_sparse_index_dtype``), and
#      at 0.5.23 the pool of a model whose quantization is ``minimax_m3_nvfp4`` on a Blackwell GPU packs keys
#      and values as NVFP4 while the argument is ``fp8_e4m3``, which ``auto`` is set to and beside which every
#      other value is refused (srt/mem_cache/minimax_m3_nvfp4_pool.py ``MiniMaxM3Nvfp4KVPool``,
#      srt/arg_groups/model_overrides/minimax_m3.py). The pod reports one dtype, the one the model runner holds
#      (runtime/sglbench_recorder.py ``_kv_cache_stored_dtype``), and that alone is held against the KV-cache
#      label of the cell (runtime/sglbench_rules.py ``kv_stored_dtype_check``).
#
# 3. What SGLang's source does not hold. ``MiniMaxM3VLForConditionalGeneration`` and ``MiniMaxM3ForCausalLM``
#    occur nowhere in SGLang at either release, so SGLang has no model class of either name
#    (srt/models/registry.py). Both are names of MiniMax-M3: the Generator's facts list the first for that
#    model beside ``MiniMaxM3SparseForConditionalGeneration`` (src/aisim/generator/facts/models.yaml), and
#    config intake reads the second in the packaged configuration of MiniMaxAI/MiniMax-M3 and does not
#    recognize it (tests/unit/test_support_config_profile.py ``_UNRECOGNIZED``). A name SGLang has no class
#    for is not refused as such. These two are, so that MiniMax-M3 is not planned under the names the facts
#    and config intake give it.
#
# ``DeepseekV41ForCausalLM`` has no row: a model that names it is refused before the table is read, for its
# execution identity (``check_plan``) or because the list at the top of its config does not hold the name
# (planner.py ``build_collection_plan``).
#
# The table is not the list of what the launcher cannot measure. The rows of the kinds 2 and 3 are names of the
# two models that the Generator's facts give the vLLM worker engine arguments for and that have no execution
# identity (src/aisim/generator/facts/models.yaml, ``deepseek-v4`` and ``minimax-m3``): no architecture the
# facts list for such a model is planned for SGLang (tests/unit/collector/test_fpm_selfbench_registry.py reads
# the facts file). The set of ``is_hybrid_swa_model`` holds many more names than the one above, and for some
# of them the answer depends on the configuration. Every other model that SGLang takes for a hybrid one gets
# no refusal from the table: the launcher refuses it in the pod.
#
# The rows of the kinds 2 and 3 were read in SGLang's source at both releases. No cell of these architectures
# ran. Each of their reasons names the two releases, so a release added to ``TESTED_RELEASES`` needs the rows
# read in its source.
#
# Behind its reason the text of a row of the kinds 2 and 3 says that support for the model is separate work
# (``_SUPPORT_PLANNED``). No code stands for that sentence. The text of ``DeepseekV4ForCausalLM`` ends with the
# sentence that the vLLM backend plans the architecture (``_VLLM_PLANS``): planner.py ``build_collection_plan``
# makes the plan of such a model for the backend ``vllm``, the same one with and without this table
# (tests/unit/collector/test_fpm_selfbench_registry.py). That plan is of the collector's name of the model: where
# the list at the top of the config holds the name and the collector's name is another one
# (``_refused_architecture``), the vLLM plan is that of the other name. The sentence is about the plan alone. No
# vLLM cell of the architecture ran for it, and the engine arguments that the Generator's facts hold for DeepSeek V4
# reach a cell by the model path of the plan (src/aisim/generator/facts/models.yaml, ``deepseek-v4``). The rows of
# MiniMax-M3 have no such sentence: under two of its four names the vLLM plan is that of a generic MoE model and
# not of MiniMax-M3.
_VLLM_ONLY_MODEL_FLAGS = {"GlmMoeDsaForCausalLM": ("--trust-remote-code", "--reasoning-parser")}
_HYBRID_REASON = (
    "SGLang 0.5.22 and 0.5.23 hold that name in their set of hybrid sliding-window architectures, and the "
    "launcher refuses a hybrid model in the pod (is_hybrid_swa), after the engine is built, because its rules "
    "for which points of a cell are feasible assume a model that is not hybrid"
)
_SPARSE_POOL_REASON = (
    "SGLang 0.5.22 and 0.5.23 build a KV pool of a class of its own for that architecture, whose sparse index "
    "takes its dtype by a rule of its own and which at 0.5.23 can pack keys and values as NVFP4 under the "
    "argument fp8_e4m3 (MiniMaxM3Nvfp4KVPool), and the launcher holds one dtype against the KV-cache label of "
    "a cell, the one the model runner holds, so it cannot hold such a pool to the label"
)
_NO_MODEL_CLASS_REASON = (
    "SGLang 0.5.22 and 0.5.23 have no model class of that name, so they would not load the model as MiniMax-M3"
)
_SUPPORT_PLANNED = "Support for this model in SGLang FPM collection is planned as separate work"
_VLLM_PLANS = "The vLLM backend plans this architecture (--backend vllm)"


def _to_be_supported(reason: str, *more: str) -> str:
    """The text of a row of the kinds 2 and 3: its reason, ``_SUPPORT_PLANNED`` and the sentences of ``more``."""
    return "".join(f"{sentence}. " for sentence in (reason, _SUPPORT_PLANNED, *more)).rstrip()


_REFUSED_ARCHITECTURES: dict[str, str] = {
    **{
        architecture: (
            f"the collector starts a cell of that model with the vLLM flags {' and '.join(flags)}, and an SGLang "
            "cell has no translation for them"
        )
        for architecture, flags in _VLLM_ONLY_MODEL_FLAGS.items()
    },
    "DeepseekV4ForCausalLM": _to_be_supported(_HYBRID_REASON, _VLLM_PLANS),
    "MiniMaxM3SparseForConditionalGeneration": _to_be_supported(_SPARSE_POOL_REASON),
    "MiniMaxM3SparseForCausalLM": _to_be_supported(_SPARSE_POOL_REASON),
    "MiniMaxM3VLForConditionalGeneration": _to_be_supported(_NO_MODEL_CLASS_REASON),
    "MiniMaxM3ForCausalLM": _to_be_supported(_NO_MODEL_CLASS_REASON),
}


def _refused_architecture(capability: ModelCapabilityProfile) -> str | None:
    """The architecture that ``_REFUSED_ARCHITECTURES`` refuses the model of ``capability`` for, or None.

    A row of ``_VLLM_ONLY_MODEL_FLAGS`` is held against the collector's name of the architecture alone
    (``capability.architecture``), the name the runner adds the flags by, and before every other row.

    Every other row is held against each entry of the ``architectures`` list at the top of the checkpoint
    configuration, in the order of the list, and then against the collector's name. The list is what SGLang
    reads: its first entry for the KV pool (srt/configs/model_config.py ``is_deepseek_v4``,
    ``is_minimax_sparse``) and for the overrides of a model (srt/arg_groups/model_hook.py), the first entry it
    has a class for to load the model (srt/models/registry.py), and any entry for the hybrid test
    (``is_hybrid_swa_model``). The collector's name is another one where the text decoder of a wrapper names
    its own architecture (model_capability.py ``effective_payload``), or where the configuration holds no such
    list and names one under ``architecture`` or one is declared (capabilities.py ``_architecture``). SGLang
    does not read it there, and such a model is refused all the same, under the name the collector holds for
    it.
    """
    if capability.architecture in _VLLM_ONLY_MODEL_FLAGS:
        return capability.architecture
    listed = capability.model_config.payload.get("architectures")
    for name in (*(listed if isinstance(listed, list) else ()), capability.architecture):
        if isinstance(name, str) and name in _REFUSED_ARCHITECTURES and name not in _VLLM_ONLY_MODEL_FLAGS:
            return name
    return None


# The files of ``runtime/`` that a cell needs in the staging folder of the pod: the contract module, and the
# flat modules of the launcher with its preflight. Patterns and not lists of names, so a module added to the
# launcher is staged with it.
_RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"
_STAGED_PATTERNS = ("selfbench_*.py", "sglbench_*.py")
_LAUNCHER_FILENAME = "sglbench_launcher.py"
_PREFLIGHT_FILENAME = "sglbench_preflight.py"
# The one form of the launcher's command line: the flag, the request file, the separator and then SGLang's
# arguments (runtime/sglbench_launcher.py ``REQUEST_FLAG``, ``ARGUMENT_SEPARATOR`` and ``USAGE``; a test
# compares them). The launcher is started by path: Python then puts the staging folder on ``sys.path``,
# where the launcher finds its sibling modules. With ``-m`` it does not (the launcher's docstring, "Where it
# runs").
_REQUEST_FLAG = "--request"
_ARGUMENT_SEPARATOR = "--"

# How long the gate of the pod waits for the result files of a cell, counted from the start of ``run.sh``
# (``FpmLaunchSpec.wait_timeout_seconds``). The launcher admits points until the time budget of the request has
# passed, counted from its own start. On top of the budget come 1,200 s of headroom for startup skew, shutdown
# and writing artifacts, and the longest point that can be in flight when the budget ends: seed/warm/measure
# for prefill, seed/run for decode, with one full retry on a cache miss. Each call may spend 900 s generating
# and another 30 s waiting for recorder lines (runtime/sglbench_launcher.py ``ENGINE_CALL_TIMEOUT_SECONDS`` and
# runtime/sglbench_driver.py ``RunSettings.log_wait_seconds``; a test binds the two bounds to them). With the
# default budget of 10,200 s that is 16,980 s for a prefill cell and 15,120 s for a decode cell.
_WAIT_HEADROOM_SECONDS = 1200
_STAGE_BUDGET_SECONDS = 900 + 30
_FINAL_POINT_CALLS = {"prefill": 6, "decode": 4}
# The host starts its clock before the preflight. It gives a cell the gate's wait plus an hour for preflight
# and teardown, and never less than four hours.
_HOST_MINIMUM_SECONDS = 4 * 3600
_HOST_LEAD_SECONDS = 3600

_MODE_FLAG = "--benchmark-mode"
_POINTS_FILE_FLAG = "--benchmark-points-file"
_TOKEN_BUDGET_FLAG = "--max-num-batched-tokens"
# The cap of the prefill new-token axis. An SGLang plan has the engine's own graph policy, under which the
# collector's list carries no cap: the host has no list of the graph sizes, the launcher reads them from the
# engine. The default of 64 would then cut graph sizes off the axis (runtime/sglbench_grid.py ``SampleCaps``).
# The axis holds distinct integers from 1 to the largest prefill size, which is at most the chunk size
# (``largest_prefill_new_tokens``), and the cell sets the chunk size to the token budget. An axis that is not
# longer than its cap is not cut (``limit_graph_axis``). So the token budget as the cap cuts nothing, whatever
# sizes the engine captures. A cap below 2 is refused by ``SampleCaps``. Under DP attention the cell writes
# the chunk size as the token budget times the attention-DP size, and the chunk size a rank reports is the
# token budget again (the note on the limits of one rank in ``SglangBackend.render``), so the same holds for
# a DEP cell.
_NEW_TOKEN_CAP_FLAG = "--prefill-max-new-token-samples"
_NEW_TOKEN_CAP_FIELD = "workload.points.caps.prefill_new_token_samples"
_MIN_SAMPLE_CAP = 2

# The time of a step record that the rows of an SGLang cell publish (``SglangBackend.published_measurement``).
_PUBLISHED_METRIC = selfbench_contract.METRIC_WALL_TIME


def _refuse(refusal: str | None) -> None:
    """Raise the refusal of a capability rule; nothing for a value the table accepts."""
    if refusal is not None:
        raise ValueError(refusal)


def _differing_keys(found: Any, expected: Mapping[str, Any]) -> list[str]:
    """The keys in which ``found`` is not the mapping ``expected``, their values compared as JSON text.

    The keys of ``expected`` come first, in its order, and then those that ``found`` alone has. A key that
    one of the two lacks differs, and what is no mapping differs in every key of ``expected``.
    """
    if not isinstance(found, Mapping):
        return list(expected)
    differing = [
        key
        for key in expected
        if key not in found or json.dumps(found[key], sort_keys=True) != json.dumps(expected[key], sort_keys=True)
    ]
    return differing + sorted(str(key) for key in found if key not in expected)


def _restated_limit_differences(engine: Mapping[str, Any]) -> list[str]:
    """The limits that the ``engine`` block of a result states with two values, each as a text with both names.

    A key of ``engine.limits`` or ``engine.graphs`` and the key of ``engine.native.limits`` that it restates
    (runtime/sglbench_rules.py ``RESTATED_LIMITS``) are compared as JSON text. The text of a number holds
    both values and the text of a list of graph sizes the names alone. A block without a limits record
    states nothing twice and gives no text: no grid inputs follow from it, which is refused by itself.
    """
    record = engine["native"]["limits"]
    if not isinstance(record, Mapping):
        return []
    restated = sglbench_rules.restated_limits(record)
    differences = []
    for block, name, native_name in sglbench_rules.RESTATED_LIMITS:
        found, expected = engine[block][name], restated[block][name]
        if json.dumps(found, sort_keys=True) != json.dumps(expected, sort_keys=True):
            neutral, native = f"engine.{block}.{name}", f"engine.native.limits.{native_name}"
            if isinstance(found, list) or isinstance(expected, list):
                differences.append(f"{neutral} is not {native}")
            else:
                differences.append(f"{neutral} is {found!r} and {native} is {expected!r}")
    return differences


def _coordinates(points: Any) -> Counter:
    """How often each coordinate (batch size, new tokens, cached tokens) is among ``points``.

    ``points`` are the entries of one phase of a points file or the points of a result. A decode entry of a
    points file names no new tokens, which a decode point of a result has as 0. What is no list of entries
    counts as no point.
    """
    entries = points if isinstance(points, list) else []
    return Counter(
        (entry.get("batch_size"), entry.get("total_prefill_tokens", 0), entry.get("total_kv_read_tokens"))
        for entry in entries
        if isinstance(entry, dict)
    )


# The switches of the two adapters of Dynamo's vLLM worker that run without a power window, which a plan that
# measures power refuses (``SglangBackend.check_deployment``).
_ADAPTERS_WITHOUT_POWER = ADAPTERS_WITHOUT_POWER


def _refused(reason: str) -> ValueError:
    """The refusal of one cell, for what no row of the capability table can say."""
    return ValueError(f"SGLang self-benchmark cell refused: {reason}")


def _positive_int(flag: str, value: str) -> int:
    if not re.fullmatch(r"[0-9]+", value) or int(value) < 1:
        raise _refused(f"{flag} {value}: a positive integer is required")
    return int(value)


def _whole_number(flag: str, value: str) -> int:
    if not re.fullmatch(r"[0-9]+", value):
        raise _refused(f"{flag} {value}: a whole number of at least 0 is required")
    return int(value)


def _phases(flag: str, value: str) -> list[str]:
    if value not in selfbench_contract.PHASES:
        raise _refused(f"{flag} {value}: a cell measures prefill or decode")
    return [value]


def _context_length(flag: str, value: str) -> int | None:
    # Deviation note (no context length under vLLM's auto-fit).
    # What differs: --max-model-len -1, the default of a plan, lets vLLM fit the context to the memory it
    # has. SGLang has no such value, so the request holds no context length, no --context-length is written
    # and the limit of the model's own config applies (``context_length`` in ``fields/model.py``), on every
    # system.
    # Direction of the error: none known for a collected point. The limit bounds which contexts the grid
    # holds, so the largest context of the table can differ from the one of a vLLM table of the same cell.
    # How to retire it: give the plan a positive --fpm-max-model-len.
    if value == "-1":
        return None
    return _positive_int(flag, value)


def _manifest_source(flag: str, value: str) -> str:
    # The collector's list holds the points file exactly when the cell measures the points of one (runner.py
    # ``_cell_generator_overrides``). The value of the flag is where the vLLM worker reads the file in the
    # pod; the request of an SGLang cell carries the text of the file itself.
    return selfbench_contract.POINTS_MANIFEST


def _collector_timeout(flag: str, value: str) -> None:
    # The collector ends its list of a cell with the deadline of Dynamo's vLLM benchmark (runner.py
    # ``DEFAULT_BENCHMARK_TIMEOUT_SECONDS``). The time budget of an SGLang run is a field of its request and
    # is not derived from that number, so the collector's own value gives the request nothing. Any other
    # value is a deadline that a backend policy put into the list, and it is refused like a flag without a
    # row: nothing of it would reach the run.
    from . import runner

    if _positive_int(flag, value) != runner.DEFAULT_BENCHMARK_TIMEOUT_SECONDS:
        raise _refused(f"the vLLM flag {flag} has no SGLang translation")


@dataclasses.dataclass(frozen=True)
class _Row:
    """What one flag of the collector's vLLM argument list gives the request of an SGLang cell."""

    # The request field the value of the flag is written to. None: the flag gives the request nothing.
    field: str | None = None
    # Whether a value follows the flag.
    takes_value: bool = True
    # Checks the value and returns what the request field holds. A row without a field checks the value only.
    value: Callable[[str, str], Any] | None = None
    # What the request field holds when a flag without a value is given.
    constant: Any = None


def _cap(name: str) -> _Row:
    return _Row(field=f"workload.points.caps.{name}", value=_positive_int)


_DROPPED = _Row()
_DROPPED_SWITCH = _Row(takes_value=False)

# Every flag the collector's argument list of a cell may hold (``params.agg.extra_cli_args`` of the overrides
# that runner.py ``_cell_generator_overrides`` returns for the cell as a vLLM cell). A flag that is not here
# refuses the cell, so a flag the runner or a backend policy adds is never left out of the request unseen;
# --compilation-config is refused that way, because the launcher has nothing to answer it with, and so are the
# flags of a runtime observer and every MoE flag of a vLLM cell (--kernel-config, --enable-eplb). The power
# window of a cell is not in the list a backend reads: the host takes it into the request of the cell
# (selfbench_host.py ``_take_power_window``). The list never holds the model, the served name, a parallel
# size, the KV-cache dtype or the
# memory share: for a vLLM cell the Generator writes those from its own parameters, and the request of an
# SGLang cell takes them from the plan and the cell (selfbench_host.py ``request_values``).
_COLLECTOR_FLAGS: dict[str, _Row] = {
    _MODE_FLAG: _Row(field="workload.phases", value=_phases),
    "--benchmark-warmup-iterations": _Row(field="measurement.warmup_iterations", value=_whole_number),
    "--max-model-len": _Row(field="engine.limits.context_length", value=_context_length),
    _POINTS_FILE_FLAG: _Row(field="workload.points.source", value=_manifest_source),
    # A plan without graphs (--fpm-enforce-eager). The request says it with the word of the plan's options
    # (config.py ``graph_policy_word``), which is the same word, and ``render`` writes SGLang's own switch.
    "--enforce-eager": _Row(
        field="engine.graphs.policy", takes_value=False, constant=selfbench_contract.GRAPHS_DISABLED
    ),
    # The five caps the collector can write. The sixth cap of a request, the end of the decode batch axis
    # (``decode_max_batch_size``), has no flag in the list: the cell bounds the batch on the engine.
    _NEW_TOKEN_CAP_FLAG: _cap("prefill_new_token_samples"),
    "--prefill-max-kv-read-token-samples": _cap("prefill_cached_token_samples"),
    "--prefix-max-batch-size-samples": _cap("prefill_batch_size_samples"),
    "--decode-max-kv-read-token-samples": _cap("decode_context_token_samples"),
    "--decode-max-batch-size-samples": _cap("decode_batch_size_samples"),
    # vLLM's token budget of one step and its request cap, each of one data-parallel rank, as the request
    # holds them (``SglangBackend.render`` has what SGLang is given for them).
    _TOKEN_BUDGET_FLAG: _Row(field="engine.limits.max_num_batched_tokens", value=_positive_int),
    "--max-num-seqs": _Row(field="engine.limits.max_num_seqs", value=_positive_int),
    "--benchmark-timeout": _Row(value=_collector_timeout),
    # vLLM's worker start-up and request log. SGLang logs no request unless it is asked to.
    "--distributed-executor-backend": _DROPPED,
    "--distributed-timeout-seconds": _DROPPED,
    "--no-enable-log-requests": _DROPPED_SWITCH,
    # Never --disable-overlap-schedule: the launcher refuses a run without overlap scheduling
    # (runtime/sglbench_driver.py, the recorder headers).
    "--no-async-scheduling": _DROPPED_SWITCH,
    # Never --disable-radix-cache: the launcher refuses a run without the radix cache
    # (runtime/sglbench_launcher.py ``_RESOLVED_CHECKS``), because every cached context of a point is real
    # state in it. The request says the same with ``engine.prefix_cache``.
    "--no-enable-prefix-caching": _DROPPED_SWITCH,
}


# ---------------------------------------------------------------------------------------------------------------
# The variables of an operator under the names that a request replaces
# ---------------------------------------------------------------------------------------------------------------

_CAP_PREFIX = "workload.points.caps."
_CONTENT_FIELD = "content.source"
_DATASET_FIELD = "content.dataset"
# The keys of the text dataset of a request (runtime/selfbench_contract.py ``_DATASET_FIELDS``).
_DATASET_KEYS = ("uri", "sha256", "cache_dir")
# What a switch says after the blanks at its ends are dropped, in lower case.
_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off"})
# What a state switch says, in lower case. The collector takes no other word of either switch when it loads
# the deployment inputs (config.py ``with_kv_warmup_defaults``).
_STATE_ON_WORDS = frozenset({"on", "1", "true"})
# The two content words of an entry and the content of a request that each one is.
_CONTENT_WORDS = {
    "random": selfbench_contract.CONTENT_SEEDED_TOKEN_IDS,
    "sharegpt_chain": selfbench_contract.CONTENT_DATASET_TEXT,
}
# The digest of a file as a request holds it (runtime/selfbench_contract.py ``_sha256``).
_SHA256 = re.compile(r"[0-9a-f]{64}")
# The one name of the two that ask for unequal requests of a point which decides when both are set.
_IMBALANCED_NAME = "DYN_FPM_BENCH_COLLECT_IMBALANCED"

_SHELL_REFUSED = "refused"
_SHELL_NOTICE = "notice"
# How a setting is given that the environment of the collector must not carry, by the words that end the
# refusal of such a variable. A cap that a kind of cell takes from an entry has ``_CAP_CARRIER``. The two
# prefill token caps have ``_CAP_WITHOUT_EFFECT_CARRIER``: no kind of cell takes an entry under either name
# (``_cap_entry``), so their words send the operator to no entry.
_NO_SETTING = "an SGLang cell has no such setting"
_CAP_CARRIER = "the cap is given as an entry of K8sConfig.extra_env under the same name"
_CAP_WITHOUT_EFFECT_CARRIER = "an entry of K8sConfig.extra_env under the same name has no effect on an SGLang cell"
_SEED_CARRIER = "the seed is given by --fpm-content-seed or as an entry of K8sConfig.extra_env under the same name"
_DATASET_CARRIER = (
    "the dataset of a cell that sends dataset text is given by entries of K8sConfig.extra_env under the same names"
)
_LABEL_CARRIER = "the label is given as an entry of K8sConfig.extra_env under the same name"

_TAKEN = "taken"
_IGNORED_OUTCOME = "ignored"
_REFUSED_OUTCOME = "refused"
_DEFERRED_OUTCOME = "deferred"


class _Decision(NamedTuple):
    """What the rule of a row says of one entry of ``K8sConfig.extra_env``."""

    outcome: str
    # Taken: what the request field of the row holds.
    value: Any = None
    # Refused: why, and what the operator does about it. Neither holds the value of the entry.
    reason: str = ""
    way: str = ""


# The entry has no effect in the cell and stays in the deployment inputs.
_IGNORED = _Decision(_IGNORED_OUTCOME)
# The rule needs the value of the entry, and the entry holds none.
_DEFERRED = _Decision(_DEFERRED_OUTCOME)


def _taken(value: Any) -> _Decision:
    return _Decision(_TAKEN, value=value)


def _entry_refused(reason: str, way: str = "Remove it") -> _Decision:
    return _Decision(_REFUSED_OUTCOME, reason=reason, way=way)


class _Kind(NamedTuple):
    """The kind of a cell, as far as the rule of an entry depends on it."""

    # The one phase of the cell.
    phase: str
    # The caps that the collector's argument list of the cell sets, by request field.
    collector_caps: frozenset[str]
    # Whether the cell measures the points of a points file.
    points_from_file: bool
    # Whether the model has expert layers, by SGLang's rule (``SglangBackend.request_facts``).
    expert_layers: bool


class _Context(NamedTuple):
    """What the rule of a row reads beside the entry."""

    kind: _Kind
    # The content of the prompts of the cell as far as an option of the plan or the content entry says it:
    # a content of a request, ``auto`` where neither says one, None where it is not known because the content
    # entry holds no value or is refused.
    content: str | None
    # The names of the entries of ``K8sConfig.extra_env``.
    extra_env: frozenset[str]


@dataclasses.dataclass(frozen=True)
class _Entry:
    """What a variable under one retired name is for an SGLang cell (``_OPERATOR_ENTRIES``)."""

    # Decides an entry of ``K8sConfig.extra_env`` under the name: from the name, this row, the value of the
    # entry (None where it holds none) and the context of the cell.
    rule: Callable[[str, _Entry, str | None, _Context], _Decision]
    # The request field that a taken value is written to. None: no value of the name reaches a request.
    field: str | None = None
    # The name in the environment of the collector, which a cell on Slurm inherits: refused, or without an
    # effect and named in a notice.
    shell: str = _SHELL_NOTICE
    # The words that end the refusal of the name in the environment of the collector.
    carrier: str = _NO_SETTING
    # A cap: the smallest value the grid takes (runtime/sglbench_grid.py ``SampleCaps``), and the phase whose
    # grid it bounds.
    minimum: int | None = None
    phase: str | None = None
    # A granularity name: the cap of ``workload.points.caps`` that bounds the same axis.
    cap: str | None = None
    # A switch: why an SGLang cell cannot be run with it switched on.
    why: str | None = None


def _without_effect(_name: str, _row: _Entry, _value: str | None, _context: _Context) -> _Decision:
    # The request, the collector's argument list or the launcher decides what the name stood for, and nothing
    # in an SGLang pod reads it.
    return _IGNORED


def _cap_entry(_name: str, row: _Entry, value: str | None, context: _Context) -> _Decision:
    # A cap that the collector's list sets is the list's: the entry is not read. Every other cap is read as
    # Python reads an integer and held to the minimum of the grid. It reaches the request where the grid of
    # the cell uses it, which is a generated grid of the phase of the cap; elsewhere the request holds the
    # default of the cap.
    kind = context.kind
    if row.field in kind.collector_caps:
        return _IGNORED
    if value is None:
        return _DEFERRED
    way = f"Give a whole number of at least {row.minimum}, or remove it"
    try:
        number = int(value)
    except ValueError:
        return _entry_refused("its value is not an integer", way)
    if number < row.minimum:
        record_field = sglbench_rules.CAP_FIELDS[row.field.removeprefix(_CAP_PREFIX)]
        return _entry_refused(f"sample caps: {record_field} must be >= {row.minimum}", way)
    if kind.points_from_file or row.phase != kind.phase:
        return _IGNORED
    return _taken(number)


def _granularity_entry(_name: str, row: _Entry, _value: str | None, _context: _Context) -> _Decision:
    return _entry_refused(
        f"it is not supported: an SGLang cell is given the number of samples of an axis ({row.cap}) and not its step"
    )


def _switch_entry(_name: str, row: _Entry, value: str | None, _context: _Context) -> _Decision:
    # Only a word that switches it on asks for something; every other value, the empty one too, is off.
    if value is None:
        return _DEFERRED
    if value.strip().lower() in _TRUE_WORDS:
        return _entry_refused(f"it is not supported: {row.why}", "Remove it, or set it to 0")
    return _IGNORED


def _imbalanced_entry(name: str, row: _Entry, value: str | None, context: _Context) -> _Decision:
    # Beside an entry of the other name for unequal requests, that entry decides and this one is not read.
    if _IMBALANCED_NAME in context.extra_env:
        return _IGNORED
    return _switch_entry(name, row, value, context)


def _boolean_entry(_name: str, row: _Entry, value: str | None, _context: _Context) -> _Decision:
    if value is None:
        return _DEFERRED
    word = value.strip().lower()
    if word in _TRUE_WORDS:
        return _entry_refused(f"it is not supported: {row.why}", "Remove it, or set it to 0")
    if word in _FALSE_WORDS:
        return _IGNORED
    return _entry_refused(
        "its value is not a boolean (1, true, yes, on, 0, false, no, off)", "Remove it, or set it to 0"
    )


def _result_file_entry(name: str, _row: _Entry, _value: str | None, _context: _Context) -> _Decision:
    # The words of the collector for a cell of every backend (runner.py ``_cell_generator_overrides``).
    return _entry_refused(
        f"conflicting FPM environment value for {name}", "Remove it; the collector names the result file of a cell"
    )


def _power_window_entry(_name: str, _row: _Entry, _value: str | None, _context: _Context) -> _Decision:
    # The words of the collector for a cell of every backend (runner.py ``_cell_generator_overrides``).
    return _entry_refused(
        "the power window must be supplied through --fpm-measure-power",
        "Remove it; --fpm-measure-power of the plan decides whether a cell measures power",
    )


def _seed_entry(name: str, _row: _Entry, value: str | None, _context: _Context) -> _Decision:
    # The seed is text and is taken as it is given. A request holds no empty seed and no text without a UTF-8
    # form. Every other seed is held to the collector's check of that control, whose words the second refusal
    # has (config.py ``validate_collection_control``): the collector takes no control character in the seed of
    # any backend.
    if value is None:
        return _DEFERRED
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        encodable = False
    else:
        encodable = True
    if not value or not encodable:
        return _entry_refused("the seed must be a non-empty UTF-8 string", "Give a seed, or remove it for the seed 0")
    from .config import validate_collection_control

    try:
        validate_collection_control(name, value)
    except ValueError as error:
        return _entry_refused(str(error), "Give a seed without a control character")
    return _taken(value)


def _content_entry(_name: str, _row: _Entry, value: str | None, context: _Context) -> _Decision:
    # The two words are read exactly as they are written. The row of the capability table on seeded token ids
    # refuses that content for a model with expert layers (runtime/sglbench_rules.py ``CAPABILITIES``).
    if value is None:
        return _DEFERRED
    if not value:
        return _IGNORED
    source = _CONTENT_WORDS.get(value)
    if source is None:
        return _entry_refused(
            "the launcher does not support its value (accepted: " + ", ".join(_CONTENT_WORDS) + ")",
            "Give one of the two words, or --fpm-content",
        )
    if source == selfbench_contract.CONTENT_SEEDED_TOKEN_IDS and context.kind.expert_layers:
        return _entry_refused(
            "the launcher does not support seeded token ids for a model with expert layers, whose cells send "
            "dataset text"
        )
    return _taken(source)


def _pool_tag_entry(_name: str, _row: _Entry, value: str | None, _context: _Context) -> _Decision:
    if value is None:
        return _DEFERRED
    return _entry_refused("it is not supported") if value else _IGNORED


def _unsupported_entry(_name: str, _row: _Entry, _value: str | None, _context: _Context) -> _Decision:
    return _entry_refused("it is not supported")


def _state_entry(_name: str, _row: _Entry, value: str | None, _context: _Context) -> _Decision:
    # A word that switches real cached state on asks for what the request calls real. Every other word is
    # refused: the launcher stages no other state (the rows of ``state`` in ``sglbench_rules.CAPABILITIES``).
    if value is None:
        return _DEFERRED
    if value.lower() in _STATE_ON_WORDS:
        return _taken(selfbench_contract.STATE_REAL)
    return _entry_refused(
        "the launcher stages real cached state only (accepted: on, 1, true)", "Remove it, or set it to on"
    )


def _dataset_value(value: str | None, context: _Context) -> _Decision | None:
    """What holds for each of the three dataset names before its value is read; None for a value to read.

    Only a cell that sends dataset text reads the dataset: one whose content is dataset text, or whose content
    is left to the backend and whose model has expert layers. In every other cell the entry has no effect and
    its value is not looked at. An empty value sets nothing. A value that holds a NUL character is refused:
    the pod could not open a path with one, and no variable could carry it.
    """
    if context.content is None:
        return _DEFERRED
    sends_text = context.content == selfbench_contract.CONTENT_DATASET_TEXT or (
        context.content == selfbench_contract.AUTO and context.kind.expert_layers
    )
    if not sends_text:
        return _IGNORED
    if value is None:
        return _DEFERRED
    if not value:
        return _IGNORED
    if "\x00" in value:
        return _entry_refused("its value holds a NUL character", "Give the value without it")
    return None


def _dataset_address_entry(_name: str, _row: _Entry, value: str | None, context: _Context) -> _Decision:
    # The address is taken as it is given, and the request of every cell holds it in clear. So it is refused
    # in the forms that could carry a secret (runtime/selfbench_content.py ``dataset_address_secret``, which
    # says what they are; the launch in the pod holds its request to the same rule).
    decided = _dataset_value(value, context)
    if decided is not None:
        return decided
    form = selfbench_content.dataset_address_secret(value)
    way = "Put the file into the pod and give its path, or put it into the cache folder under its own name and "
    if form == selfbench_content.ADDRESS_AFTER_WHITE_SPACE:
        return _entry_refused(
            "the address of the dataset starts with white space, behind which an address with a scheme would be "
            "read as a path",
            "Give the value without the white space in front of it",
        )
    if form == selfbench_content.ADDRESS_WITH_QUERY:
        return _entry_refused(
            "the address of the dataset carries a query string, which the request of every cell would hold in clear",
            way + "give the address without the query string",
        )
    if form == selfbench_content.ADDRESS_WITH_USER:
        return _entry_refused(
            "the address of the dataset carries user information before the host, which the request of every "
            "cell would hold in clear",
            way + "give the address without the user information",
        )
    return _taken(value)


def _dataset_digest_entry(_name: str, _row: _Entry, value: str | None, context: _Context) -> _Decision:
    decided = _dataset_value(value, context)
    if decided is not None:
        return decided
    if _SHA256.fullmatch(value) is None:
        return _entry_refused(
            "its value is not a SHA-256 as a request holds it: 64 hexadecimal digits in lower case",
            "Give the digest in that form, or remove it",
        )
    return _taken(value)


def _dataset_folder_entry(_name: str, _row: _Entry, value: str | None, context: _Context) -> _Decision:
    return _dataset_value(value, context) or _taken(value)


def _label_entry(_name: str, _row: _Entry, value: str | None, _context: _Context) -> _Decision:
    if value is None:
        return _DEFERRED
    if not value:
        return _entry_refused("its value is empty", "Give a label, or remove it")
    return _taken(value)


def _port_entry(name: str, _row: _Entry, value: str | None, _context: _Context) -> _Decision:
    # The port of the metrics endpoint is a public control of the collector, which the gate exports for a cell
    # of every backend (selfbench_host.py ``_write_runtime_environment``). Nothing of an SGLang cell reads it.
    # A value that the entry holds is held to the collector's check of that control, whose words the refusal
    # has (config.py ``validate_collection_control``): the collector starts no cell of any backend with
    # another port. A reference holds no value here, and the same check meets its variable when the collector
    # reads it for a cell (config.py ``resolve_archived_generator_overrides``).
    if value is not None:
        from .config import validate_collection_control

        try:
            validate_collection_control(name, value)
        except ValueError as error:
            return _entry_refused(str(error), "Give a port from 1 through 65535, or remove it")
    return _IGNORED


def _cap_row(name: str, minimum: int, phase: str, *, carrier: str = _CAP_CARRIER) -> _Entry:
    return _Entry(
        _cap_entry,
        field=_CAP_PREFIX + name,
        shell=_SHELL_REFUSED,
        carrier=carrier,
        minimum=minimum,
        phase=phase,
    )


def _granularity_row(cap: str) -> _Entry:
    return _Entry(_granularity_entry, shell=_SHELL_REFUSED, cap=cap)


def _dataset_row(rule: Callable[[str, _Entry, str | None, _Context], _Decision], key: str) -> _Entry:
    return _Entry(rule, field=f"{_DATASET_FIELD}.{key}", shell=_SHELL_REFUSED, carrier=_DATASET_CARRIER)


_PREFILL = selfbench_contract.PHASE_PREFILL
_DECODE = selfbench_contract.PHASE_DECODE
_UNEQUAL_REQUESTS = "every request of a point is the same here"

# What a variable under each name that a request replaces is for an SGLang cell, in the order of the contract
# (``selfbench_contract.RETIRED_ENV_NAMES``; a test holds the keys to that list). The launcher in the pod reads
# none of the names. A value that an SGLang cell takes goes into the request of the cell, and the entry is
# taken out of the deployment inputs; an entry without an effect stays there, and the pod records its name
# (``selfbench_contract.retired_names_set``); every other entry refuses the cell. ``_read_entries`` applies the
# table.
_OPERATOR_ENTRIES: dict[str, _Entry] = {
    "DYN_BENCHMARK_MODE": _Entry(_without_effect),
    "DYN_BENCHMARK_POINTS_FILE": _Entry(_without_effect),
    "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES": _cap_row(
        "prefill_new_token_samples", 2, _PREFILL, carrier=_CAP_WITHOUT_EFFECT_CARRIER
    ),
    "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES": _cap_row(
        "prefill_cached_token_samples", 2, _PREFILL, carrier=_CAP_WITHOUT_EFFECT_CARRIER
    ),
    "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES": _cap_row("prefill_batch_size_samples", 1, _PREFILL),
    "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES": _cap_row("decode_context_token_samples", 2, _DECODE),
    "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES": _cap_row("decode_batch_size_samples", 2, _DECODE),
    "DYN_BENCHMARK_MAX_BATCH_SIZE": _cap_row("decode_max_batch_size", 1, _DECODE),
    "DYN_BENCHMARK_PREFILL_GRANULARITY": _granularity_row("prefill_new_token_samples"),
    "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY": _granularity_row("prefill_cached_token_samples"),
    "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY": _granularity_row("prefill_batch_size_samples"),
    "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY": _granularity_row("decode_context_token_samples"),
    "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY": _granularity_row("decode_batch_size_samples"),
    "DYN_BENCHMARK_COLLECT_IMBALANCED": _Entry(_imbalanced_entry, shell=_SHELL_REFUSED, why=_UNEQUAL_REQUESTS),
    _IMBALANCED_NAME: _Entry(_boolean_entry, shell=_SHELL_REFUSED, why=_UNEQUAL_REQUESTS),
    "DYN_BENCHMARK_RANDOMIZE_KDA_STATE": _Entry(
        _switch_entry, shell=_SHELL_REFUSED, why="every decode context here is computed by real requests"
    ),
    "DYN_BENCHMARK_HYBRID_LIVE_STATE": _Entry(
        _switch_entry, shell=_SHELL_REFUSED, why="models with a recurrent state are refused"
    ),
    "DYN_BENCHMARK_WARMUP_ITERATIONS": _Entry(_without_effect),
    "DYN_BENCHMARK_OUTPUT_PATH": _Entry(_without_effect),
    "DYN_FPM_BENCHMARK_OUTPUT_PATH": _Entry(_result_file_entry),
    "DYN_BENCHMARK_TIMEOUT": _Entry(_without_effect),
    "DYN_BENCHMARK_POWER_WINDOW_S": _Entry(_power_window_entry),
    "DYN_BENCH_CONTENT_SEED": _Entry(_seed_entry, field="content.seed", shell=_SHELL_REFUSED, carrier=_SEED_CARRIER),
    "DYN_BENCH_PREFILL_CONTENT": _Entry(_content_entry, field=_CONTENT_FIELD),
    "DYN_BENCH_POOL_TAG": _Entry(_pool_tag_entry, shell=_SHELL_REFUSED),
    "DYN_BENCH_PREFILL_REAL_SEED": _Entry(_state_entry, field="state.prefill_prefix"),
    "DYN_BENCH_KV_WARMUP": _Entry(_state_entry, field="state.decode_context"),
    "DYN_BENCH_KV_WARMUP_DATASET": _dataset_row(_dataset_address_entry, "uri"),
    "DYN_BENCH_KV_WARMUP_SHA256": _dataset_row(_dataset_digest_entry, "sha256"),
    "DYN_BENCH_KV_WARMUP_CACHE_DIR": _dataset_row(_dataset_folder_entry, "cache_dir"),
    "DYN_BENCH_GIANT_KV_REPEATS": _Entry(_unsupported_entry, shell=_SHELL_REFUSED),
    "DYN_BENCH_GIANT_KV_THRESHOLD": _Entry(_unsupported_entry, shell=_SHELL_REFUSED),
    "DYN_FPM_GC_POLICY": _Entry(_without_effect),
    "DYN_FPM_GC_FREEZE_INTERVAL_S": _Entry(_without_effect),
    "DYN_FPM_WORKER_ID": _Entry(_label_entry, field="run.label", shell=_SHELL_REFUSED, carrier=_LABEL_CARRIER),
    "DYN_FORWARDPASS_METRIC_PORT": _Entry(_port_entry),
    "DYN_BENCHMARK_TIMING_SOURCE": _Entry(_without_effect),
}

# The sentence of a key of the command in the pod spec (``CHANNEL_POD_COMMAND``): why the key is refused, and
# what to do. The command of an SGLang cell is rendered from its request alone (``SglangBackend.render``), so
# a cell that was rendered with such a key would run the command of the cell without it.
# The key is refused for being there, whatever its list asks for, so the sentence is the same for every list.
# It names four of the settings for which such a list can ask for a value that no option of the collector
# gives, and the collector README says under "SGLang cells" what a cell runs with for each: the name of the
# file of the resolved arguments (runtime/selfbench_contract.py ``RESOLVED_ARGUMENTS_NAME``), the served name
# (selfbench_host.py ``request_values``, ``target.model.served_name``), the cap of the new-token axis of a
# prefill cell (``read_collector_flags``, ``_NEW_TOKEN_CAP_FIELD``) and the points of a points file, which
# travel in the request (selfbench_host.py ``request_values``, ``workload.points``).
_COMMAND_REASON = (
    "the collector writes the whole command of an SGLang cell from the request of the cell, and "
    "takes no word of it from the pod spec"
)
_COMMAND_WAY = (
    "Remove it; a setting of the engine is given by an option of the collector where there is one, the share of "
    "GPU memory by --fpm-gpu-memory-utilization, and a variable of the pod as an entry of K8sConfig.extra_env. "
    "No option gives another name for the file of the engine's resolved arguments, a served name other than the "
    "model of the plan, a cap on the new-token samples of a formal prefill cell other than its token budget, or "
    "a points file at a path of the image or of a volume; a cell runs with what the collector sets for each, "
    'which python/aisim/collector/README.md gives under "SGLang cells"'
)


class _Outcome(NamedTuple):
    """What ``_read_entries`` found of the entries of one kind of cell."""

    # What the taken entries give a request, by request field.
    taken: dict[str, Any]
    # The names of the taken entries.
    consumed: tuple[str, ...]
    # The entries without an effect, and those whose rule needs a value that they do not hold.
    ignored: tuple[OperatorEntry, ...]
    undecided: tuple[OperatorEntry, ...]
    # One sentence for each refused entry, in the order they were found, each once.
    problems: tuple[str, ...]


def _problem(channel: str, name: str, reason: str, way: str) -> str:
    return f"{channel} sets {name}: {reason}. {way}."


def _read_entries(entries: Sequence[OperatorEntry], kind: _Kind, option_values: Mapping[str, Any]) -> _Outcome:
    """Read the variables an operator sets under retired names for a cell of ``kind``, by ``_OPERATOR_ENTRIES``,
    and the keys of the command that the pod spec holds.

    ``option_values`` is what the options of the plan ask of the request
    (``FPMCollectionOptions.selfbench_request``). A variable under a name without a row is not read. In this
    order:

    1. Every entry of the pod spec and every entry of a backend policy is refused by its name, in the order the
       entries stand in: a variable under a retired name, and a key of the command (``CHANNEL_POD_COMMAND``),
       whose sentence gives the same reason in the inputs of the campaign and in a backend policy. An SGLang
       cell takes a setting from ``K8sConfig.extra_env`` of the campaign and from the options alone, and its
       command from its request.
    2. A variable of the collector's environment is refused by its name where the row says so, and has no
       effect otherwise.
    3. The content of the cell is the option where one is given, else what the content entry says, else the
       backend's choice.
    4. Every entry of ``K8sConfig.extra_env`` is decided by the rule of its row: its value is taken for the
       request field of the row, it has no effect, it is refused, or it is left undecided because the rule
       needs a value that the entry does not hold.
    5. A taken value and an option of the plan that set one request field must be equal. An entry that switches
       real state on is not taken beside ``--fpm-state auto``: the option leaves the state to the run, the entry
       asks for the state this run stages, and the request keeps the word of the option. The archive of a
       campaign holds such an entry for each switch whether or not one was written (config.py
       ``with_kv_warmup_defaults``), so a launch from the archive could not hold it against the option.
    6. The three dataset names give the one field ``content.dataset``.

    No sentence of ``problems`` holds the value of an entry.
    """
    from .config import SELFBENCH_PLAN_FIELDS

    known = [(entry, _OPERATOR_ENTRIES[entry.name]) for entry in entries if entry.name in _OPERATOR_ENTRIES]
    problems: list[str] = []
    ignored: list[OperatorEntry] = []
    undecided: list[OperatorEntry] = []
    for entry in entries:
        if entry.channel == CHANNEL_POD_COMMAND:
            channel = f"{entry.channel} of the backend policy" if entry.policy else entry.channel
            problems.append(_problem(channel, entry.name, _COMMAND_REASON, _COMMAND_WAY))
        elif entry.name not in _OPERATOR_ENTRIES:
            continue
        elif entry.policy:
            problems.append(
                _problem(
                    f"{entry.channel} of the backend policy",
                    entry.name,
                    "the backend policy of a cell sets no variable that the request of the cell replaces",
                    "Remove it",
                )
            )
        elif entry.channel == CHANNEL_POD_SPEC:
            problems.append(
                _problem(
                    entry.channel,
                    entry.name,
                    "an SGLang cell takes no setting from the pod spec",
                    "Remove it; a setting that an SGLang cell takes is given as an entry of K8sConfig.extra_env or "
                    "by --fpm-content, --fpm-content-seed or --fpm-state",
                )
            )
    for entry, row in known:
        if entry.policy or entry.channel != CHANNEL_COLLECTOR:
            continue
        if row.shell == _SHELL_REFUSED:
            problems.append(
                _problem(
                    entry.channel,
                    entry.name,
                    "a cell on Slurm inherits it, and an SGLang cell reads no such variable",
                    f"Unset it before the collector is started; {row.carrier}",
                )
            )
        else:
            ignored.append(entry)

    of_extra_env = [(entry, row) for entry, row in known if not entry.policy and entry.channel == CHANNEL_EXTRA_ENV]
    names = frozenset(entry.name for entry, _row in of_extra_env)
    content: str | None = option_values.get(_CONTENT_FIELD, selfbench_contract.AUTO)
    if _CONTENT_FIELD not in option_values:
        for entry, row in of_extra_env:
            if row.field == _CONTENT_FIELD:
                said = row.rule(entry.name, row, entry.value, _Context(kind, None, names))
                content = {_TAKEN: said.value, _IGNORED_OUTCOME: selfbench_contract.AUTO}.get(said.outcome)
    context = _Context(kind, content, names)

    taken: dict[str, tuple[OperatorEntry, Any]] = {}
    for entry, row in of_extra_env:
        decision = row.rule(entry.name, row, entry.value, context)
        if decision.outcome == _TAKEN:
            if row.rule is _state_entry and option_values.get(row.field) == selfbench_contract.AUTO:
                continue
            taken[row.field] = (entry, decision.value)
        elif decision.outcome == _IGNORED_OUTCOME:
            ignored.append(entry)
        elif decision.outcome == _DEFERRED_OUTCOME:
            undecided.append(entry)
        else:
            problems.append(_problem(entry.channel, entry.name, decision.reason, decision.way))

    options = {field: option for _name, field, option in SELFBENCH_PLAN_FIELDS}
    for field, (entry, value) in taken.items():
        if field in option_values and option_values[field] != value:
            problems.append(
                f"{entry.channel} sets {entry.name}, and {options[field]} gives {field} of the request another "
                "value. Give the setting once."
            )

    values = {field: value for field, (_entry, value) in taken.items()}
    dataset = {key: values.pop(f"{_DATASET_FIELD}.{key}", None) for key in _DATASET_KEYS}
    if any(value is not None for value in dataset.values()):
        values[_DATASET_FIELD] = dataset
    return _Outcome(
        taken=values,
        consumed=tuple(entry.name for entry, _value in taken.values()),
        ignored=tuple(ignored),
        undecided=tuple(undecided),
        problems=tuple(dict.fromkeys(problems)),
    )


def _caps(*names: str) -> frozenset[str]:
    return frozenset(_CAP_PREFIX + name for name in names)


# The caps of ``workload.points.caps`` that the collector's argument list of a cell sets, by the phase of the
# cell, whether the run is a smoke run and whether the cell measures the points of a points file. The list of
# a cell is written by runner.py ``_cell_generator_overrides`` and read by ``SglangBackend.read_collector_flags``,
# which also gives a prefill cell of a generated grid its new-token cap from the token budget.
# ``SglangBackend.check_plan_entries`` reads the table where no cell exists yet; a cell reads the caps of its
# own list (``SglangBackend.read_cell_entries``), and a test holds the table to the list of a cell of each
# kind. A smoke run takes no points file (config.py ``FPMCollectionOptions.from_args``), so the pair has no
# key.
_COLLECTOR_CAPS: dict[tuple[str, bool, bool], frozenset[str]] = {
    (_PREFILL, False, False): _caps("prefill_new_token_samples", "prefill_cached_token_samples"),
    (_PREFILL, True, False): _caps(
        "prefill_new_token_samples", "prefill_cached_token_samples", "prefill_batch_size_samples"
    ),
    (_PREFILL, False, True): _caps("prefill_cached_token_samples"),
    (_DECODE, False, False): _caps(),
    (_DECODE, True, False): _caps("decode_context_token_samples", "decode_batch_size_samples"),
    (_DECODE, False, True): _caps(),
}

# The line of ``SglangBackend.check_plan_entries`` for the entries of one channel that have no effect: the
# channel and the names, joined by a comma and a blank. A name that has no effect in the cells of one phase
# only is followed by the words of that phase.
_PLAN_NOTICE = (
    "fpm_forward: no effect on an SGLang cell: {channel} sets {names}. An SGLang cell reads none of them, and the "
    "result of a cell names each one its pod held."
)
_PHASE_WORDS = {_PREFILL: " (in a prefill cell)", _DECODE: " (in a decode cell)"}
# The line of ``SglangBackend.entries_notice`` for the entries of one channel that have no effect on a cell: the
# cell, the channel and the names, joined by a comma and a blank.
_CELL_NOTICE = (
    "cell {cell_id}: no effect on this cell: {channel} sets {names}. An SGLang cell reads none of them, and its "
    "result names each one its pod held."
)


class SglangBackend:
    """SGLang, measured by the launcher of ``runtime/`` (``selfbench_api.Backend``)."""

    name = sglbench_rules.BACKEND
    distribution = "sglang"
    rules = sglbench_rules.RULES
    # An SGLang cell has no Dynamo scheduler: the launcher's grid admits a point by its feasibility rules over
    # the limits the engine reports (runtime/sglbench_grid.py).
    point_generation = PointGeneration(
        owner="collector.fpm_forward.runtime.sglbench_launcher",
        point_admission="sglbench_feasibility_rules",
        precondition="sglang_engine_initialized",
    )
    # An SGLang plan measures power only when the operator asks for it (--fpm-measure-power): the launcher
    # measures the power window of two points of one layout at one release, with graphs off (the note on power
    # at runtime/sglbench_rules.py ``POWER_RELEASE``), and the capability table refuses the option for every
    # other plan.
    power_by_default = False
    # The policy of rows with power. AISim's reader of a published table holds the name for this backend
    # (crates/core/src/perfmodel/perf_database/fpm_forward.rs).
    power_measurement_policy = "sglbench_single_sample_power_window_v1"
    # SGLang's resolved argument for a run without graphs, in the dump the launcher writes
    # (runtime/sglbench_launcher.py ``_dump_resolved_arguments``).
    eager_marker = "config.server_args.disable_cuda_graph"
    # SGLang has the pure TP layout: with its default expert-parallel size of 1 every tensor-parallel rank holds
    # a slice of every expert, so --tp-size N alone is pure TP (``render``, the note on the expert-parallel
    # size). The DeepSeek-V4.1 profile of capabilities.py (``resolve_model_capability``)
    # keeps the vLLM-only form: no SGLang plan is made for that model, which ``check_plan`` refuses for its
    # execution identity ("does not support a model with an FPM execution identity").
    moe_pure_tp = True

    def capabilities(self, version: str | None) -> dict[str, Any]:
        """SGLang's capability table. It is the same for every tested release."""
        return sglbench_rules.capabilities()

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
        """Refuse the inputs an SGLang plan must give and may not give, before anything is resolved.

        An SGLang cell starts ``runtime/sglbench_launcher.py`` in an SGLang image with no Dynamo worker. Whatever
        only Dynamo's vLLM worker implements is refused here by its option, not later in the pod.
        """
        tested = ", ".join(sglbench_rules.TESTED_RELEASES)
        # Deviation note (two SGLang releases, neither of them the operator pin).
        # What differs: the collector pins one release per backend and op (framework_manifest.yaml; 0.5.21 for the
        # SGLang operators). The launcher accepts the two releases of sglbench_compat.TESTED_VERSIONS, and the
        # formal FPM path consults that manifest for no backend. A plan therefore names its one release here: the
        # release is part of the plan hash, and the pod refuses another installed version before the engine starts
        # (runner.py, _attempt_provenance_command), on every system.
        # Direction of the error: none in a table, whose rows carry the release that ran. The operator tables of
        # the same system describe another SGLang release.
        # How to retire it: test the launcher at the operator pin, or move that pin to a release it accepts.
        runtime_version = collector_config.get("runtime_backend_version")
        if runtime_version is None:
            raise ValueError(
                "SGLang FPM collection requires --fpm-runtime-backend-version, the SGLang release of the image "
                f"({tested})"
            )
        if runtime_version not in sglbench_rules.TESTED_RELEASES:
            raise ValueError(
                f"--fpm-runtime-backend-version {runtime_version!r} is not an SGLang release the launcher was tested "
                f"with ({tested})"
            )
        if collector_config.get("aic_database_version") is None:
            # Without the label the plan takes the newest curated SGLang version as its database version
            # (capability.aic_database_version, which is in the plan hash and in every published row) and checks
            # precision against that version's operator tables. The rows and the table directory would still carry
            # the release the pod reports. With the label, precision comes from the checkpoint and one name stands
            # in the plan, the rows and the directory.
            raise ValueError(
                "SGLang FPM collection requires --fpm-backend-version: without it the plan's database version would "
                "be the newest curated SGLang version, and precision would be checked against that version's operator "
                "tables instead of the checkpoint"
            )
        if fpm_profile is not None:
            # A profile is the one input through which a plan can ask for speculative decoding. The table has a
            # row for that (runtime/sglbench_rules.py ``FEATURE_SPECULATIVE_DECODING``), which nothing asks
            # about while every profile is refused here. Code that admits a profile to an SGLang plan has to ask
            # that row with what the profile says.
            raise ValueError(
                "--fpm-model-profile is not supported with --backend sglang: an FPM profile describes vLLM deployments"
            )
        for flag, given in (
            ("--fpm-runtime-instrumentation", runtime_instrumentation is not None),
            ("--fpm-runtime-launch", runtime_launch is not None),
            ("--fpm-runtime-configuration", runtime_configuration != "collection"),
        ):
            if given:
                raise ValueError(f"{flag} is not supported with --backend sglang: runtime observation is vLLM only")
        from .config import graph_policy_word

        table = self.capabilities(runtime_version)
        # The rows of the table that depend on whether a cell measures power are asked with what the plan
        # says of it (the note on power at runtime/sglbench_rules.py).
        power = bool(options.measure_power)
        facts = selfbench_contract.capability_facts(power_window=power)
        # An explicit capture list is a vLLM list, and SGLang captures its own sizes, which the launcher reads
        # from the engine: a plan must ask for the engine's own graphs with --fpm-prefill-cudagraph-policy runtime.
        # The word is the one the request of the plan's cells would hold (config.py ``graph_policy_word``):
        # ``disabled`` for a plan without graphs (--fpm-enforce-eager), whatever its policy field holds. A
        # plan that measures power must hold that word and no other plan may, which the same row says: no
        # SGLang run without graphs has been held against a run with them, and a row says nothing of the
        # graphs it was measured with.
        graphs = graph_policy_word(options)
        _refuse(selfbench_contract.capability_refusal(table, "engine.graphs.policy", graphs, facts))
        for flag, given in (
            ("--fpm-cudagraph-mode", options.cudagraph_mode is not None),
            ("--fpm-cudagraph-capture-sizes", options.cudagraph_capture_sizes is not None),
            ("--fpm-max-cudagraph-capture-size", options.max_cudagraph_capture_size is not None),
            ("--fpm-decoder-replay", options.decoder_replay),
        ):
            if given:
                raise ValueError(f"{flag} is a vLLM engine setting and is not supported with --backend sglang")
        # Deviation note (power is measured for two points of one layout, and only when asked for).
        # What differs: a vLLM plan measures the GPU power of each point by default (--fpm-measure-power, Dynamo's
        # --benchmark-power-window-s). An SGLang plan measures none unless the option is given (``power_by_default``
        # above), and with the option it must be a plan without graphs and with a points file, of a dense model
        # on two GPUs at one release (``check_plan`` holds the model, the layout and the release). The launcher
        # measures the power window of two points of that file and reports the window of every other point
        # as unavailable, so those rows carry a latency and no power.
        # Direction of the error: none in a table. A row carries the power the launcher measured or none.
        # Why refused and not ignored outside that scope: a plan that held measure_power would say its rows
        # carry power when they carry none.
        # How to retire it: run the power window for another layout, release or point, and add it to the rows
        # of the capability table (runtime/sglbench_rules.py, the note on power).
        source = (
            selfbench_contract.POINTS_GENERATED
            if options.benchmark_points_json is None
            else selfbench_contract.POINTS_MANIFEST
        )
        _refuse(selfbench_contract.capability_refusal(table, "workload.points.source", source, facts))
        if options.benchmark_points_json is not None:
            # A points file is read as the launcher reads it in the pod, and held against the two rules that need
            # no engine (runtime/sglbench_rules.py ``points_file_refusal``): every request of a point is the
            # same, so the totals of a point divide by its batch size (runtime/sglbench_grid.py
            # ``require_uniform_points``), and the file holds a point for every phase that runs. The launcher
            # holds the manifest of a request to the same rules before it touches SGLang
            # (runtime/sglbench_launcher.py ``_request_problem``); a file that breaks one of them would cost a
            # GPU allocation per cell to say what the file alone says. Only the phases the plan runs are held
            # against them, as in the pod. Whether a point fits the engine is decided in the pod, once the
            # model is loaded and its limits are known.
            found = sglbench_rules.points_file_refusal(options.benchmark_points_json, list(options.workload_kinds))
            _refuse(selfbench_contract.capability_refusal(table, sglbench_rules.FEATURE_POINTS_FILE, found))
        # --fpm-max-model-len -1, vLLM's auto-fit and the default, is allowed: the request of a cell then holds
        # no context length, ``render`` writes no --context-length and the model's own limit applies.

    def check_plan(
        self,
        *,
        backend_version: str | None,
        capability: ModelCapabilityProfile,
        execution: tuple[str, ...],
        topologies: tuple[ParallelTopology, ...],
        options: FPMCollectionOptions | None = None,
    ) -> None:
        """Refuse every model and every cell the SGLang launcher cannot measure.

        The launcher runs one engine with one pipeline stage. It measures four layouts: a dense model under
        tensor parallelism; a model with expert layers where every tensor-parallel rank holds a slice of every
        expert (pure TP); such a model whose experts are spread over the tensor-parallel ranks (TEP); and such a
        model under DP attention with one GPU per attention-DP rank and one expert-parallel rank on each (DEP).
        Each cell of a plan gets ``execution``, one of ``topologies``, the strategy of that topology and one of
        the KV-cache labels of ``capability``, so these arguments cover the cells before any is built. With
        ``options``, after the model and the cells, a model is refused that the planner takes for one with
        expert layers and in whose configuration SGLang's own rule finds none, and what the options ask of the
        self-benchmark request is held against the capability table.

        What ran (the collector README, "DEP cells", has the whole account): on 2026-11-18 the DEP cells of two
        ranks of one MoE model (Qwen/Qwen1.5-MoE-A2.7B) were planned with the ``dep`` preset and collected on two
        H200 GPUs, with smoke grids at SGLang 0.5.22 and 0.5.23 and with the default grid at 0.5.23. No DEP cell of
        more than two ranks has been collected, and no DEP cell of another model; with four ranks only the launcher
        command of a prefill cell ran, outside the collector. On 2026-11-23 the pure TP cells of two GPUs of the same
        model were planned under the default preset and under the ``pure_tp`` preset and ran on two H200 GPUs, with
        smoke grids at both releases and with the default grid at 0.5.23 (the collector README, "MoE cells"). No
        pure TP cell of more than two GPUs or of another model has run.
        """
        from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY

        from .config import PARALLEL_AXES

        power = options is not None and bool(options.measure_power)
        if power:
            # What a plan that measures power may hold, before any other refusal of its cells: the release,
            # a model without expert layers by the planner's rule and by SGLang's, and two GPUs under tensor
            # parallelism with one attention-DP rank (the note on power at runtime/sglbench_rules.py). The
            # pod holds the request of a cell against the same rows.
            table = self.capabilities(backend_version)
            experts = capability.is_moe or sglbench_rules.has_expert_layers(capability.model_config.payload)
            for topology in topologies:
                facts = selfbench_contract.capability_facts(
                    ranks=topology.dp, has_expert_layers=experts, power_window=True
                )
                for field, value in (
                    ("target.backend_version", backend_version),
                    ("target.model.has_expert_layers", experts),
                    ("target.layout.tp", topology.tp),
                    ("target.layout.dp", topology.dp),
                ):
                    _refuse(selfbench_contract.capability_refusal(table, field, value, facts))
        if execution != LEGACY_EXECUTION_IDENTITY:
            # A result of the contract has no key for the execution mode that a cell with an execution identity
            # (DeepSeek V4.1 and GLM-5.3-Flash) is validated and published by, and the collection of an SGLang
            # cell holds none (selfbench_host.py ``validate_collection``).
            raise ValueError(
                "SGLang FPM collection does not support a model with an FPM execution identity "
                f"({dict(zip(EXECUTION_COLUMNS, execution, strict=True))})"
            )
        for topology in topologies:
            if not capability.is_moe:
                # The TP preset of a dense model: strategy "tp", or "single" for its one-GPU cell (topology.py,
                # topology_strategy).
                if any(getattr(topology, axis) != 1 for axis in PARALLEL_AXES if axis != "tp"):
                    raise ValueError(
                        "SGLang FPM collection supports tensor-parallel cells only (pp, dp, cp and the MoE sizes must "
                        f"be 1); got topology {topology.to_dict()}"
                    )
                continue
            if topology.dp > 1:
                # The DEP preset, which the default preset "auto" plans for a MoE model beside pure TP and TEP:
                # strategy "dep" with one GPU and one expert-parallel rank per data-parallel rank. AISim's
                # generated SGLang serving deployment runs it with DP attention
                # (src/aisim/generator/rule_plugin/sglang.rule, ``enable_attention_dp``), and so does the cell:
                # ``render`` writes the data-parallel size as SGLang's attention-DP size, and the launcher
                # writes one rank file per attention-DP rank. The launcher admits DP attention
                # only with one scheduler process per rank, so a cell with tensor parallelism inside a
                # data-parallel rank is refused here: that layout is not built.
                fixed_sizes = (topology.tp, topology.pp, topology.cp, topology.moe_tp)
                if any(size != 1 for size in fixed_sizes) or topology.moe_ep != topology.dp:
                    raise ValueError(
                        "SGLang FPM collection supports DP attention for the DEP cells of a MoE model only (tp, pp, "
                        "cp and moe_tp must be 1, and moe_ep must equal dp; attention TP inside a DP rank is not "
                        f"built); got topology {topology.to_dict()}"
                    )
                continue
            # What is left for a MoE model are the two layouts of one engine without DP attention, and "single" for
            # its one-GPU cell, where every size is 1 and which is both. The TEP preset: strategy "tep" with one
            # expert-parallel rank per tensor-parallel rank (moe_ep equal to tp, moe_tp 1). ``render`` writes
            # that expert-parallel size as --ep-size. The pure TP preset: strategy
            # "pure_tp", where every tensor-parallel rank holds a slice of every expert (moe_tp equal to tp, moe_ep
            # 1). Its command has no --ep-size, and SGLang's default of 1 is that layout. The launcher refuses a
            # resolved ``ep_size`` that is neither 1 nor the tensor-parallel size. The size it recorded is held
            # against the layout of the request by the fact rule (runtime/sglbench_rules.py ``layout_check``),
            # and the layout of the request against the cell by ``validate_evidence``, which is what tells a
            # result of the one layout from a result of the other. A layout with both expert sizes above 1 is not
            # built.
            is_tep = topology.moe_tp == 1 and topology.moe_ep == topology.tp
            is_pure_tp = topology.moe_ep == 1 and topology.moe_tp == topology.tp
            if topology.pp != 1 or topology.cp != 1 or not (is_tep or is_pure_tp):
                raise ValueError(
                    "SGLang FPM collection supports the TEP, the pure TP and the DEP cells of a MoE model only; a cell "
                    "without DP attention must have pp and cp of 1 and either moe_tp of 1 with moe_ep equal to tp "
                    f"(TEP) or moe_ep of 1 with moe_tp equal to tp (pure TP); got topology {topology.to_dict()}"
                )
        # What follows is found only after ``--plan-only`` writes a plan, or by no check of the collector, so
        # the plan is refused for it here: a KV-cache label that the capability table refuses when the request
        # of a cell is rendered (``render``), and an architecture of ``_REFUSED_ARCHITECTURES``, with the text
        # its row gives. They stand behind the refusals above, and every label of the plan before the
        # architecture.
        #
        # Every cell is published under its KV-cache label, and the pod holds the dtype the engine stored
        # against it. A label the table has no rule for, such as int8, is refused with the text the pod gives a
        # request that carries it.
        table = self.capabilities(backend_version)
        for label in capability.dtype.kv_cache_dtypes:
            _refuse(selfbench_contract.capability_refusal(table, "engine.kv_cache_dtype", label))
        refused = _refused_architecture(capability)
        if refused is not None:
            raise ValueError(
                f"SGLang FPM collection does not support the architecture {refused}: {_REFUSED_ARCHITECTURES[refused]}"
            )
        if options is None:
            return
        # Whether the model has expert layers is asked twice of one configuration, and the two answers must not
        # stand against each other in one direction. The planner asks for an expert count above 1 in the
        # decoder part it resolves, or for the DSA pair among the selected ops (capabilities.py
        # ``resolve_model_capability``), and plans the layouts of the cells by its answer. The request of a
        # cell carries SGLang's own answer on the configuration the planner resolved (runtime/sglbench_rules.py
        # ``has_expert_layers``: a truthy value of one of six keys, on the top of the configuration and in
        # the text part SGLang chooses), and the pod runs the same rule on the configuration the engine
        # loaded. A model the planner takes for one with expert layers and in which SGLang's rule finds none
        # would be planned with the layouts of expert layers and published as such a model, while the pod
        # runs it as a dense one: the layout is held as that of a tensor-parallel cell
        # (``sglbench_rules.layout_check``), and the prompts are those of a dense model, seeded token ids
        # unless the request names dataset text. Such a plan is refused here, behind the refusals above.
        #
        # In the other direction a model the planner plans as a dense one can have expert layers by SGLang's
        # rule. Its one-GPU cell is planned, and the row on seeded token ids refuses that word for it below
        # as in the pod. A cell with tensor parallelism is refused: the planner gives it the layout of a dense
        # model (moe_tp 1), the request names expert layers, and the pod lays a cell out as the kind of model
        # its request names (``sglbench_rules.neutral_layout``), which for these sizes is a slice of every
        # expert on every rank (moe_tp equal to tp). The launcher would refuse such a cell for its layout
        # after the pod was started (sglbench_launcher.py ``_check_layout``).
        has_expert_layers = sglbench_rules.has_expert_layers(capability.model_config.payload)
        if capability.is_moe and not has_expert_layers:
            raise ValueError(
                "SGLang FPM collection does not support a model that the planner takes for one with expert layers "
                "and in which SGLang finds none: the planner found an expert count above 1 in the decoder "
                "configuration it resolved, or the DSA operators among the selected ones, and SGLang's rule finds a "
                f"value for none of {', '.join(sglbench_rules.EXPERT_KEYS)} in the configuration of the model"
            )
        if has_expert_layers and not capability.is_moe:
            for topology in topologies:
                if topology.tp > 1:
                    found = sglbench_rules.expert_layer_keys(capability.model_config.payload)
                    raise ValueError(
                        "SGLang FPM collection does not support tensor parallelism for a model that the planner "
                        "takes for one without expert layers and in which SGLang finds them: the planner gives "
                        "the cell the layout of a dense model (moe_tp 1), and SGLang runs it with a slice of every "
                        f"expert on every rank (moe_tp {topology.tp}), so the pod would refuse the cell for its "
                        f"layout; SGLang's rule finds a value for {', '.join(found)} in the configuration of the "
                        f"model; got topology {topology.to_dict()}"
                    )
        # What the options ask of the request itself (config.py, ``SELFBENCH_PLAN_FIELDS``): the time budget, the
        # engine options, the content of the prompts and how cached state comes to exist. The pod runs the
        # request of a cell through the table with the facts of that cell
        # (``selfbench_contract.request_refusals``), so each value is held against the table here with the facts
        # of every cell the plan can hold: the attention-DP ranks of a topology, its one node, and whether the
        # model has expert layers, by SGLang's rule and not by the planner's ``is_moe``. One fault of a plan
        # and of a request is thus refused with one text. With several faults a plan names the first field of
        # the request that has one, where the pod reads the whole request before it asks the table about any
        # field. A field the table has no rule for is still read as a request holds it, and a value no request
        # can hold raises the error of the request reader, which is no refusal of SGLang. These refusals stand
        # behind every other one of this check.
        #
        # A content word and a state switch can also be given as entries of K8sConfig.extra_env. The launcher
        # in the pod reads none of those names: each is a retired name of the contract
        # (``selfbench_contract.RETIRED_ENV_NAMES``), and the request decides the content and the state of a
        # run. The word of such an entry goes into the request of each cell by the table of the names
        # (``_OPERATOR_ENTRIES``), which holds it against the option of the same field.
        requested = options.selfbench_request()
        if "engine.options" in requested:
            # A request holds the options of each backend under the name of that backend.
            requested["engine.options"] = {self.name: requested["engine.options"]}
        # A plan without a topology has no cell; its request fields are still held, as those of one rank.
        rank_counts = sorted({topology.dp for topology in topologies}) or [1]
        for field, value in requested.items():
            for ranks in rank_counts:
                facts = selfbench_contract.capability_facts(
                    ranks=ranks, has_expert_layers=has_expert_layers, power_window=power
                )
                _refuse(selfbench_contract.capability_refusal(table, field, value, facts))

    def check_plan_entries(
        self,
        entries: Sequence[OperatorEntry],
        *,
        options: FPMCollectionOptions,
        capability: ModelCapabilityProfile,
        smoke: bool,
    ) -> tuple[str, ...]:
        """Hold the variables an operator sets under retired names to the table of the names, for a whole plan.

        ``entries`` are those variables, each with its channel; a reference to a variable of the caller and a
        variable of the collector's environment hold no value. A key of the command that the pod spec holds
        (``CHANNEL_POD_COMMAND``) comes with them and refuses the plan. They are read by ``_read_entries`` once for
        each kind of cell that the plan can hold: one for each phase of the options, with the caps that the
        collector's list of such a cell sets (``_COLLECTOR_CAPS``, by ``smoke`` and by whether the options
        hold a points file) and with SGLang's answer on the expert layers of the model, as
        ``read_cell_entries`` reads them for one cell. The plan is refused for an entry that any of those
        kinds refuses, whichever cells a start then runs. An entry whose rule needs a value that it does not
        hold is neither refused nor named here: its cell decides it.

        Returns one line for each channel with an entry that has no effect in the cells of at least one phase,
        which names those entries; a name without an effect in one phase only is followed by that phase.
        Raises ``ValueError`` with one sentence for each refused entry, each once and in the order in which
        the kinds found them; a sentence names the channel and the name of its entry and never its value.
        A smoke run with a points file raises the text of the options for that pair.
        """
        points_from_file = options.benchmark_points_json is not None
        if smoke and points_from_file:
            raise ValueError("--fpm-benchmark-points-file cannot be combined with --smoke")
        expert_layers = sglbench_rules.has_expert_layers(capability.model_config.payload)
        option_values = options.selfbench_request()
        phases = options.workload_kinds
        problems: list[str] = []
        # The phases in whose cells an entry has no effect, by the channel and the name of the entry.
        without_effect: dict[tuple[str, str], set[str]] = {}
        for phase in phases:
            kind = _Kind(
                phase=phase,
                collector_caps=_COLLECTOR_CAPS[(phase, smoke, points_from_file)],
                points_from_file=points_from_file,
                expert_layers=expert_layers,
            )
            outcome = _read_entries(entries, kind, option_values)
            problems += outcome.problems
            for entry in outcome.ignored:
                without_effect.setdefault((entry.channel, entry.name), set()).add(phase)
        if problems:
            raise ValueError(" ".join(dict.fromkeys(problems)))
        # The channels and their names in the order in which the entries were given.
        named: dict[str, list[str]] = {}
        for entry in entries:
            found = without_effect.pop((entry.channel, entry.name), None)
            if found is None:
                continue
            words = ""
            if len(found) < len(phases):
                words = "".join(_PHASE_WORDS[phase] for phase in phases if phase in found)
            named.setdefault(entry.channel, []).append(entry.name + words)
        return tuple(_PLAN_NOTICE.format(channel=channel, names=", ".join(names)) for channel, names in named.items())

    def read_collector_flags(self, cli_args: Sequence[str]) -> dict[str, Any]:
        """What the collector's vLLM argument list of a cell gives the request of that cell.

        ``cli_args`` is ``params.agg.extra_cli_args`` of the overrides that runner.py
        ``_cell_generator_overrides`` returns for the cell as a vLLM cell: the flags of Dynamo's vLLM worker
        that the collector, and a backend policy of the cell, add to the command the Generator writes. The
        list is read flag by flag against the closed table ``_COLLECTOR_FLAGS``. A flag may carry its value as
        the next word or after ``=``. A flag without a row refuses the cell by its name, and so does a flag
        that is given twice: the parsers that take such a list each read the last one, and this function
        would have to guess the same.

        Returns request fields by their dotted names, each with the value a request holds:
        ``workload.phases`` (the one phase of the cell) and ``workload.points.source`` always;
        ``measurement.warmup_iterations``, ``engine.limits.context_length`` (None for vLLM's auto-fit),
        ``engine.limits.max_num_batched_tokens``, ``engine.limits.max_num_seqs`` and the caps of
        ``workload.points.caps`` for the flags the list holds. A prefill cell of a generated grid whose list
        holds no cap of the new-token axis gets that cap from its token budget (the note at
        ``_NEW_TOKEN_CAP_FLAG``). Raises ``ValueError`` with the refusal of the cell.
        """
        tokens = [str(token) for token in cli_args]
        given: dict[str, str | None] = {}
        values: dict[str, Any] = {}
        position = 0
        while position < len(tokens):
            flag, joined, value = tokens[position].partition("=")
            position += 1
            row = _COLLECTOR_FLAGS.get(flag)
            if row is None:
                raise _refused(f"the vLLM flag {flag} has no SGLang translation")
            if flag in given:
                raise _refused(f"{flag} is given twice")
            if not row.takes_value:
                if joined:
                    raise _refused(f"{flag} takes no value, got {value!r}")
                given[flag] = None
                if row.field is not None:
                    values[row.field] = row.constant
                continue
            if not joined:
                if position == len(tokens) or tokens[position].startswith("--"):
                    raise _refused(f"{flag} has no value")
                value = tokens[position]
                position += 1
            given[flag] = value
            held = value if row.value is None else row.value(flag, value)
            if row.field is not None:
                values[row.field] = held

        if _MODE_FLAG not in given:
            raise _refused(f"the command has no {_MODE_FLAG}")
        values.setdefault("workload.points.source", selfbench_contract.POINTS_GENERATED)
        if (
            values["workload.phases"] == [selfbench_contract.PHASE_PREFILL]
            and _POINTS_FILE_FLAG not in given
            and _NEW_TOKEN_CAP_FLAG not in given
        ):
            budget = values.get("engine.limits.max_num_batched_tokens")
            if budget is None:
                raise _refused(
                    f"a prefill cell without {_NEW_TOKEN_CAP_FLAG} needs {_TOKEN_BUDGET_FLAG}, which bounds its "
                    "new-token axis"
                )
            values[_NEW_TOKEN_CAP_FIELD] = max(_MIN_SAMPLE_CAP, budget)
        return values

    def request_defaults(self) -> dict[str, Any]:
        """The fields of a request whose default is SGLang's own: the six caps of the generated grid.

        Request fields by their dotted names. The values are the defaults of the launcher's grid
        (runtime/sglbench_grid.py ``SampleCaps``), so a cap that neither the collector's list nor the operator
        sets is written into the request with the value the grid would take without it.
        """
        caps = sglbench_rules.sglbench_grid.SampleCaps()
        return {
            f"workload.points.caps.{name}": getattr(caps, field) for name, field in sglbench_rules.CAP_FIELDS.items()
        }

    def request_facts(self, plan: FPMCollectionPlan, cell: FPMCell) -> dict[str, Any]:
        """The fields of the request of a cell that SGLang decides, and no option, entry or default.

        Request fields by their dotted names. Whether the model has expert layers is SGLang's own rule on the
        configuration the planner resolved (runtime/sglbench_rules.py ``has_expert_layers``), as
        ``check_plan`` asks it, and not the planner's ``is_moe``. A cell with more than one attention-DP rank
        declares SGLang's variable that gives every scheduler process an input blocker
        (``sglbench_rules.INPUT_BLOCKER_VARIABLE``); the capability table demands it of such a cell and
        refuses it for a cell of one rank.
        """
        environment = {sglbench_rules.INPUT_BLOCKER_VARIABLE: "1"} if cell.topology.dp > 1 else {}
        return {
            "target.model.has_expert_layers": sglbench_rules.has_expert_layers(plan.capability.model_config.payload),
            "engine.environment": environment,
        }

    def read_cell_entries(
        self,
        entries: Sequence[OperatorEntry],
        *,
        plan: FPMCollectionPlan,
        cell: FPMCell,
        collector_fields: Mapping[str, Any],
    ) -> EntryReading:
        """What the variables an operator sets under retired names give ``cell``, by the table of the names.

        ``entries`` are those variables and the keys of the command that the pod spec holds, each with its
        channel, and ``collector_fields`` what ``read_collector_flags`` returned for the cell. The kind of the
        cell is its phase, the caps that the collector's list sets, whether its points come from a points file
        and whether the model has expert layers (``request_facts``); the entries are read for that kind by
        ``_read_entries``, which refuses the cell for a key of the command.

        Returns the request fields of the taken entries, the names of those entries, the names of the entries
        of ``K8sConfig.extra_env`` without an effect in this cell, and the names of those whose rule needs a
        value that the entry does not hold. Raises ``ValueError`` with the cell and one sentence for each
        refused entry, which names its channel and its name and never its value.
        """
        kind = _Kind(
            phase=cell.workload_kind,
            collector_caps=frozenset(field for field in collector_fields if field.startswith(_CAP_PREFIX)),
            points_from_file=collector_fields["workload.points.source"] == selfbench_contract.POINTS_MANIFEST,
            expert_layers=self.request_facts(plan, cell)["target.model.has_expert_layers"],
        )
        outcome = _read_entries(entries, kind, plan.options.selfbench_request())
        if outcome.problems:
            raise ValueError(f"cell {cell.cell_id}: " + " ".join(outcome.problems))
        return EntryReading(
            request_values=outcome.taken,
            consumed=frozenset(outcome.consumed),
            ignored=frozenset(entry.name for entry in outcome.ignored if entry.channel == CHANNEL_EXTRA_ENV),
            undecided=frozenset(entry.name for entry in outcome.undecided),
        )

    def entries_notice(self, cell: FPMCell, channel: str, names: Sequence[str]) -> str:
        """The line for the entries ``names`` of ``channel`` that have no effect on ``cell``."""
        return _CELL_NOTICE.format(cell_id=cell.cell_id, channel=channel, names=", ".join(names))

    def sampling_facts(self, plan: FPMCollectionPlan, cell: FPMCell, *, generated: bool) -> dict[str, str]:
        """What the sampling record of an SGLang cell says beyond its request. Nothing of it depends on the plan.

        The launcher seeds every decode context through SGLang's radix cache and refuses a run without it, and
        the command of a cell never switches it off. An SGLang engine captures its own CUDA graph sizes and
        the launcher reads them from it, so the new-token axis of a generated prefill grid comes from the
        engine, and the record holds no capture count and no host-side axis count.
        """
        if cell.workload_kind != _PREFILL:
            return {"decode_radix_cache": "enabled"}
        if generated:
            return {"prefill_new_token_axis_source": "sglang_engine_cuda_graph_sizes"}
        return {}

    def check_deployment(self, plan: FPMCollectionPlan, cell: FPMCell, generator_overrides: dict[str, Any]) -> None:
        """Refuse the deployment inputs of a cell that cannot start an SGLang image, before anything is rendered.

        ``generator_overrides`` are the deployment inputs of the campaign. Raises ``ValueError`` with the
        refusal of the cell.
        """
        # The backend policy of a cell is merged over the inputs of the campaign (runner.py
        # ``_cell_generator_overrides``).
        deployments = [
            source.get("K8sConfig") or {} for source in (cell.backend_policy.generator_overrides, generator_overrides)
        ]
        # On Slurm the image is --fpm-slurm-container-image and the manifest's is not used.
        if getattr(plan.options, "executor", "kubernetes") != "slurm" and not any(
            deployment.get("k8s_image") for deployment in deployments
        ):
            raise _refused(
                "K8sConfig.k8s_image must name the SGLang image; the Generator's default is a runtime image of Dynamo"
            )
        # The collector gives no power window to a cell whose inputs switch one of these adapters on, by the
        # value of the entry (runner.py ``_cell_generator_overrides``), and the request of such a cell then
        # asks for none. A plan that measures power needs the window in every cell, and an SGLang cell runs
        # neither adapter, so the entry is refused by its name, whatever its value.
        if getattr(plan.options, "measure_power", False):
            held = {
                item.get("name")
                for deployment in deployments
                for item in deployment.get("extra_env") or []
                if isinstance(item, dict)
            }
            for name in _ADAPTERS_WITHOUT_POWER:
                if name in held:
                    raise _refused(
                        f"K8sConfig.extra_env holds {name}, the switch of an adapter of Dynamo's vLLM worker "
                        "that measures no power, and the plan measures power; remove the entry, which has no "
                        "effect on an SGLang cell"
                    )

    def render(self, request: dict[str, Any], infrastructure: Infrastructure) -> Launch:
        """The launch of one SGLang cell: the launcher's command with SGLang's arguments, and what the gate needs.

        Everything SGLang is started with is taken from ``request``. The request is held against the
        capability table first, as the pod holds it (``selfbench_contract.request_refusals``), so a request
        the pod would end before its first point is refused here with the same text. A request of both
        phases is refused: a cell measures one. ``infrastructure`` gives the folder of the pod the command
        names its files in, and the layout the Generator places, which must be ``target.layout`` of the
        request. The executor is not read: the command of an SGLang cell is the same on both.

        The engine arguments do not hold ``--incremental-streaming-output``: the launcher adds that flag
        itself after it has recorded the arguments it was given (runtime/sglbench_launcher.py
        ``STREAMING_FLAG``), so ``engine.argv`` of a result is ``engine_argv`` of this launch.
        """
        from aisim.fpm_contract import FpmLaunchSpec

        text = selfbench_contract.request_text(request)
        read = selfbench_contract.read_request(request)
        refusals = selfbench_contract.request_refusals(self.capabilities(read["target"]["backend_version"]), read)
        if refusals:
            raise ValueError(refusals[0]["message"])
        phases = read["workload"]["phases"]
        if len(phases) != 1:
            raise _refused(f"workload.phases {' and '.join(phases)}: a cell measures prefill or decode")
        (phase,) = phases
        layout = read["target"]["layout"]
        placed = {name: getattr(infrastructure.layout, name) for name in layout}
        if placed != layout:
            raise ValueError(
                f"the layout of the infrastructure, {placed}, is not target.layout of the request, {layout}"
            )
        model, engine, limits = read["target"]["model"], read["engine"], read["engine"]["limits"]
        tensor_parallel, data_parallel, expert_parallel = layout["tp"], layout["dp"], layout["moe_ep"]
        # SGLang's ``tp_size`` is the width over all attention-DP ranks (module docstring).
        ranks = tensor_parallel * data_parallel
        if data_parallel > 1 and expert_parallel == 1:
            # More than one data-parallel rank without expert parallelism is a set of whole replicas of the
            # model. No plan holds such a cell (a dense model has no data-parallel preset, and the DEP preset
            # spreads the experts; ``check_plan``), and the launcher admits DP attention only with one
            # expert-parallel rank on each attention-DP rank.
            raise _refused(
                f"target.layout.dp {data_parallel} with target.layout.moe_ep 1: the launcher runs data-parallel "
                "ranks only as DP attention with one expert-parallel rank on each"
            )
        if expert_parallel not in (1, ranks):
            # Every layout that ``check_plan`` admits has one expert-parallel rank on every rank of the
            # engine or none: TEP and DEP the first, pure TP, a dense cell and a one-GPU cell the second. A
            # layout between the two is no cell the launcher measures.
            raise _refused(
                f"target.layout.moe_ep {expert_parallel}: the expert-parallel size of a cell is 1 or the number "
                f"of its ranks, {ranks} (tp {tensor_parallel} times dp {data_parallel})"
            )

        # The words of the engine arguments, in one fixed order.
        #
        # Deviation note (mixed chunk and the decode graph sizes are SGLang's defaults).
        # What differs: AISim's generated SGLang serving deployment passes --enable-mixed-chunk and its own
        # --cuda-graph-bs-decode list (src/aisim/generator/rule_plugin/sglang.rule). The cell passes neither: the
        # launcher refuses mixed chunk (runtime/sglbench_launcher.py ``_RESOLVED_CHECKS``), and no graph list is
        # written. The table is measured with mixed chunk off and with the decode graph sizes SGLang captures by
        # itself, on every system. That is the scope of its decode rows (collector README, "SGLang cells"): they
        # are exact for an engine with SGLang's own sizes. Between those sizes the generated deployment replays
        # another graph than the one the row was measured on: with SGLang's defaults a batch of 5 runs on the
        # graph of 8, and the deployment captures a graph of 5. The reader does not compare the two lists: the
        # identity it matches a cell by holds no graph list (src/aisim_core/sdk/operations/fpm_forward.py
        # ``_CELL_MATCH_COLUMNS``).
        # Direction of the error: not known.
        # How to retire it: a launcher that covers mixed chunk, and a plan option that carries the serving graph
        # list.
        #
        # The limits of one rank under DP attention (the token budget and the request cap of a DEP cell).
        # vLLM gives every data-parallel rank of a DEP cell the whole --max-num-batched-tokens B and the whole
        # --max-num-seqs N, because each rank has its own scheduler with these limits, and a request holds the
        # two numbers in the same way, for one rank (``engine.limits``). Under DP attention SGLang divides two
        # of its numbers by the attention-DP size D, on every system: the chunk of one prefill batch of a rank
        # becomes ``chunked_prefill_size // D`` (``python/sglang/srt/arg_groups/parallel_hook.py``
        # ``handle_data_parallelism``), and the running requests of one rank become ``max_running_requests // D``
        # (``python/sglang/srt/mem_cache/kv_cache_configurator.py`` ``resolve_max_num_reqs``; v0.5.23 keeps at
        # least 1). Both were read at both tags. So for D above 1 the cell writes B * D and N * D, and each rank
        # gets B as its chunk and asks for N running requests, as a vLLM rank does. SGLang then lowers the
        # request cap of a rank to half the tokens of its KV pool when that is smaller (the same function),
        # whatever was written. The other token bound of a prefill batch, --max-prefill-tokens, is not divided
        # and is written as B. The chunk bounds the new tokens of a rank's batch summed over its requests, not
        # those of one request (runtime/sglbench_grid.py ``prefill_unfit_reason``, the chunk budget). The
        # launcher plans the grid of a cell from the limits its schedulers report and never reads the written
        # numbers back.
        # Run on H200 (the collector README, "DEP cells"): with ``--chunked-prefill-size 16384
        # --max-prefill-tokens 8192`` both ranks of a two-rank engine reported 8,192 for both in the launcher's
        # run of the default grid on 2026-11-18, and the prefill table reached 8,192 new tokens for a rank.
        # Before that, with 8,192 written and with SGLang's default of 8,192, both ranks reported a chunk size
        # of 4,096, in the launcher's runs and with stock SGLang outside the launcher; there, four requests of
        # 1,024 new tokens per rank ran as one extend batch per rank, and with 1,025 each both ranks split
        # alike into 4,096 and 4 tokens. The request cap of a rank was not run with --max-running-requests set.
        #
        # Deviation note (SGLang sizes the static memory of a DEP cell for D times the token budget).
        # What differs: when no --mem-fraction-static is given, SGLang sets that share from the chunk size as it
        # is written, before it divides it: ``handle_gpu_memory_settings`` (``python/sglang/srt/arg_groups/
        # memory_hook.py``) comes before ``handle_data_parallelism`` in the order of ``python/sglang/srt/
        # arg_groups/pipeline.py``. It keeps memory of each GPU free in proportion to the chunk it sees, 1.5 MiB
        # for each token, and, with SGLang's defaults, never less than 10,240 MiB in all on a GPU of more than
        # 60 GiB. Read at both tags. For a DEP cell that chunk is B * D. With the default B of 8,192 the share
        # for the weights and the KV pool is then smaller than with B written, and smaller still with more
        # ranks. Where all that SGLang keeps free for B * D is still under the 10,240 MiB, the share is the same
        # as with B written: by the formula on H200, at two ranks for a B of 2,048 or less, and at four ranks
        # for no B. Only a cell whose request holds a token budget is affected; a decode cell holds one only
        # when the plan gives it.
        # Measured on H200 on 2026-11-18 (Qwen/Qwen1.5-MoE-A2.7B, SGLang 0.5.23, B of 8,192; the collector
        # README, "DEP cells"; GB of 2^30 bytes, as SGLang prints them). With two ranks SGLang chose a share of
        # 0.805 and the KV pool of a rank held 529,112 tokens, against 0.892 and 594,583 tokens with B written
        # as it is. With four ranks it chose 0.574, and 389,686 tokens; SGLang's own reserve for decode graphs,
        # larger at four ranks, is part of that fall. Of the memory left after weights and pool a GPU used 3.8
        # of 26.7 GB at its sampled peak at two ranks and 6.0 of 58.6 GB at four. The peak was while SGLang
        # captured its graphs. While the benchmark ran, the used memory rose by under 0.1 GB, and every prefill
        # batch above one token ran a captured graph. The 1.5 MiB for each token are room for a prefill forward
        # without a graph, and no run held one of more than one token. With a share given on the command the
        # same grid ran: 0.95 at two ranks, and 0.90 at four ranks with a pool of 635,112 tokens and 7.5 GB of
        # each GPU left at the peak.
        # Direction of the error: none expected for a collected point, because the pool size does not enter a
        # forward; not measured. The pool bounds the cached and new tokens a rank's batch may hold, so a prefill
        # grid that reaches the pool ends earlier: pairs of new tokens and batch size are left out or end at a
        # shorter cached prefix, and the run still completes. The grid of those runs did not reach it: its
        # largest batch held 32,740 tokens, and a pool of 32,749 tokens holds the whole grid. With more ranks
        # and larger weights the share can leave the pool no memory at all; SGLang then refuses to start (read
        # in ``python/sglang/srt/mem_cache/kv_cache_configurator.py`` and
        # ``python/sglang/srt/model_executor/pool_configurator.py``, not run).
        # How it shows: the launcher prints two lines when the pool cut the generated prefill grid of a cell,
        # DEP or not (runtime/sglbench_launcher.py ``_say_pool_cut``; run in the unit tests only), and SGLang's
        # refusal names --mem-fraction-static itself.
        # How to retire it: give the plan --fpm-gpu-memory-utilization, which is written as
        # --mem-fraction-static and takes the place of SGLang's own sizing. The cell writes a share only when
        # the plan gives one. The runs above are of one small model, and too large a share leaves a larger
        # model no room for its graphs.
        argv = ["--model-path", model["path"], "--served-model-name", model["served_name"], "--tp-size", str(ranks)]
        if expert_parallel > 1:
            # The experts of the model are spread over the ranks of the engine, which are its tensor-parallel
            # ranks times its data-parallel ranks. SGLang takes the size (``ep_size`` in ``fields/parallel.py``,
            # default 1). AISim's generated SGLang serving deployment passes the same size under the alias
            # --expert-parallel-size (backend_config_mapping.yaml, ``moe_expert_parallel_size``). A one-GPU cell
            # and a pure TP cell write no --ep-size and run with SGLang's default. For a pure TP cell that
            # default is the layout: SGLang cuts every expert over ``tp_size // ep_size // moe_dp_size`` ranks
            # (its ``moe_tp_size``; ``python/sglang/srt/runtime_context.py`` ``derive_parallel_widths``, read at
            # both tags), so --tp-size N alone gives every rank a slice of every expert. The serving deployment
            # writes the same as --expert-parallel-size 1.
            argv += ["--ep-size", str(expert_parallel)]
        if data_parallel > 1:
            # The data-parallel ranks of a DEP cell are SGLang's DP attention: ``attn_dp_size`` attention groups
            # inside one engine, one scheduler each, while the layers after attention stay parallel over all
            # ranks (the help text of the field). SGLang's own ``--data-parallel-size`` is an alias of
            # ``dp_size``, the number of whole replicas of the model (``fields/parallel.py``), which the launcher
            # refuses above 1; it is never written. AISim's generated SGLang serving deployment asks for the
            # same layout with the deprecated pair ``--data-parallel-size D --enable-dp-attention``
            # (src/aisim/generator/rule_plugin/sglang.rule, backend_config_mapping.yaml), which SGLang turns into
            # ``attn_dp_size = D`` and ``dp_size = 1`` at both tags (``python/sglang/srt/arg_groups/
            # parallel_hook.py`` ``handle_deprecated_dp_attention``) and marks for removal
            # (``python/sglang/srt/server_args.py``, the registration of ``--enable-dp-attention``). The cell
            # writes the current flag. One rank writes nothing, so SGLang's default of 1 applies.
            argv += ["--attn-dp-size", str(data_parallel)]
        if engine["memory_fraction"] is not None:
            # The same pair as the Generator's (backend_config_mapping.yaml,
            # ``kv_cache_free_gpu_memory_fraction``). The number is passed as it is. In SGLang it is the share
            # of the memory that the weights and the KV pool get (``fields/schedule.py``).
            argv += ["--mem-fraction-static", str(engine["memory_fraction"])]
        # The argument a KV-cache label is sent as is the Generator's own translation for SGLang
        # (runtime/sglbench_rules.py ``KV_ARGUMENTS``), so a cell passes what AISim's generated SGLang serving
        # deployment passes for the same dtype. The capability table has refused a label that is no choice of
        # SGLang above.
        argv += ["--kv-cache-dtype", sglbench_rules.kv_argument(engine["kv_cache_dtype"])]
        if limits["context_length"] is not None:
            # A request without a context length leaves the limit of the model's own config in place (the
            # deviation note at ``_context_length``).
            argv += ["--context-length", str(limits["context_length"])]
        if limits["max_num_batched_tokens"] is not None:
            # The token budget of one step. SGLang has two bounds for it: the chunk of one prefill batch and
            # the new tokens of one prefill batch. Under DP attention SGLang divides the first by the
            # attention-DP size and not the second, so only the chunk is multiplied by that size (the note on
            # the limits of one rank above).
            budget = limits["max_num_batched_tokens"]
            argv += ["--chunked-prefill-size", str(budget * data_parallel), "--max-prefill-tokens", str(budget)]
        if limits["max_num_seqs"] is not None:
            # The request cap of one data-parallel rank. SGLang divides its own by the attention-DP size (the
            # same note), so it is multiplied by that size. That keeps the cap a rank asks for, not the one
            # SGLang resolves.
            argv += ["--max-running-requests", str(limits["max_num_seqs"] * data_parallel)]
        if engine["graphs"]["policy"] == selfbench_contract.GRAPHS_DISABLED:
            # A run without graphs: SGLang captures none for prefill or decode. The launcher holds the
            # recorder headers of a run with a power window to it (runtime/sglbench_driver.py).
            argv += ["--disable-cuda-graph"]

        staging = infrastructure.staging_dir
        engine_command = (
            "python3",
            f"{staging}/{_LAUNCHER_FILENAME}",
            _REQUEST_FLAG,
            f"{staging}/{REQUEST_FILENAME}",
            _ARGUMENT_SEPARATOR,
            *argv,
        )
        wait = (
            read["run"]["time_budget_seconds"]
            + _WAIT_HEADROOM_SECONDS
            + _FINAL_POINT_CALLS[phase] * _STAGE_BUDGET_SECONDS
        )
        spec = FpmLaunchSpec(
            backend=self.name,
            phase=phase,
            # The folder of this path is where the launcher writes its rank files, its merged file and the
            # dump of SGLang's resolved arguments (``selfbench_contract.result_paths`` and
            # ``resolved_arguments_path``): the command names none of them.
            output_path=read["run"]["output_path"],
            wait_timeout_seconds=wait,
            layout=infrastructure.layout,
            engine_command=engine_command,
            # The launcher ends by itself once its files are in place, and it runs on one node without etcd.
            exits_when_done=True,
            discovery="none",
            result_schema_versions=(selfbench_contract.RESULT_SCHEMA_VERSION,),
        )
        staged = [path.name for pattern in _STAGED_PATTERNS for path in sorted(_RUNTIME_DIR.glob(pattern))]
        return Launch(
            spec=spec,
            staged_files=(*staged, REQUEST_FILENAME),
            preflight_command=("python3", f"{staging}/{_PREFLIGHT_FILENAME}"),
            host_timeout_seconds=max(_HOST_MINIMUM_SECONDS, wait + _HOST_LEAD_SECONDS),
            request_text=text,
            request_sha256=selfbench_contract.request_sha256(text),
            engine_argv=tuple(argv),
        )

    def validate_evidence(self, evidence: CellEvidence, cell: FPMCell, plan: FPMCollectionPlan | None = None) -> None:
        """Refuse the results of a collected SGLang cell that are not what an SGLang cell publishes.

        ``evidence`` holds rank results that the contract validator accepted with SGLang's rules, so every
        result agrees with the request it echoes: the layout and the KV-cache label of its ``engine`` block
        are those of the echo, and the fact rules hold what SGLang resolved and stored against it
        (runtime/sglbench_rules.py ``fact_checks``). The host has held the results to the request file, the
        record of the launch, the cell, the plan, the attempt and the installed release
        (selfbench_host.py ``hold_evidence``). What is held here, in this order, each with a text of
        ``selfbench_host.refusal``:

        - The cell has no execution identity. A result of the contract has no key for the execution mode that
          such a cell is validated and published by, and the collection of an SGLang cell holds none.
          ``check_plan`` refuses such a model when the plan is made; a caller with a cell of its own making
          is refused here.
        - Every rank result names the time that the rows of the cell publish (``published_measurement``).
        - Nothing is held of the power blocks here. The contract validator holds that the step records of
          a result carry a power block exactly when its request asks for a power window, and the host
          combines the blocks of the ranks (selfbench_host.py ``validate_collection``).
        - ``run.measured_seconds`` of every rank result is the sum over the points, in the order of the rows,
          of the largest time any rank took for the point, as the pod writes it
          (runtime/selfbench_artifact.py ``build_rank_result``). The contract validator holds the number only
          to be at most the elapsed time. The tolerance is that of the same check on a rank artifact outside
          the registry (native_artifact.py ``validate_native_collection``).
        - The request of a plan whose model the planner takes for one with expert layers says that the model
          has them. The other direction is not held: ``check_plan`` admits a model that the planner plans as
          a dense one and in which SGLang finds expert layers, and its request says so.
        - The request of a plan that measures power asks for a power window. Every cell of such an SGLang
          plan measures one: the plan has a points file, so it has no smoke start. Without this a request
          file that lost its window would publish the latency of a run without graphs as rows without power.
        - The points are those of the plan (``native_artifact.plan_points_source``): the generated grid, or
          the points file by its digest. For a points file the measured coordinates are also counted against
          those of the frozen file for the phase of the cell. A matching digest alone does not say which
          points ran, and the order of the rows is that of the run, so the coordinates are counted and not
          compared in order.
        - The limits record of every rank result (``engine.native.limits``) holds the values that
          ``engine.limits`` and ``engine.graphs`` restate of it (runtime/sglbench_rules.py
          ``RESTATED_LIMITS``). The pod writes both from one record. The fact rules hold the request against
          ``engine.limits`` and the grid is planned from the record, so without this a result could keep the
          cap of running requests of its request in the one and plan a grid with larger batches from the other.
        - ``max_req_input_len`` of that record, the longest prompt a rank admits, has no other name in a
          result. It is below ``engine.limits.context_length``, which the fact rules hold to a context length
          that the request sets: SGLang takes it from the context length and the pool and keeps tokens of the
          context for itself (runtime/sglbench_recorder.py, ``context_length``). How many it keeps is SGLang's
          and is not held, so the record plans no prompt beyond the context and is not held to one value.
        - ``grid.inputs`` of every rank result is what the pod plans from (runtime/sglbench_rules.py
          ``grid_inputs``): the phases, the source, the caps and the points file of the request of the cell,
          and the limits record of the rank, in the form the grid function returns them. The host then holds
          the rows to the grid of those inputs (selfbench_host.py ``hold_grid``). Without this a result could
          record other inputs than its request, a smaller cap among them, and its fewer rows would be the
          whole grid of those.

        ``plan`` is not read: every caller of the host hands over the values above, with or without a plan.
        """
        from . import selfbench_host

        refusal = selfbench_host.refusal
        if cell.execution_identity[0]:
            raise ValueError(refusal("execution_identity"))
        request = selfbench_contract.read_request(evidence.request)
        results = evidence.rank_results
        for rank, result in enumerate(results):
            metric = result["protocol"]["timing"]["metric"]
            if metric != _PUBLISHED_METRIC:
                raise ValueError(refusal("metric", rank=rank, found=metric, expected=_PUBLISHED_METRIC))
        summed = 0.0
        for index in range(len(results[0]["results"])):
            summed += max(result["results"][index]["fpms"][0][_PUBLISHED_METRIC] for result in results)
        for rank, result in enumerate(results):
            measured = result["run"]["measured_seconds"]
            if not math.isclose(measured, summed, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(refusal("measured_seconds", rank=rank, found=measured, expected=summed))

        if evidence.has_expert_layers is True and not request["target"]["model"]["has_expert_layers"]:
            raise ValueError(refusal("expert_layers", found=request["target"]["model"]["has_expert_layers"]))
        if evidence.measures_power is True and request["measurement"]["power_window_seconds"] is None:
            raise ValueError(refusal("no_power_window"))
        points = request["workload"]["points"]
        expected_points = evidence.points
        if expected_points is not None:
            if expected_points.source == selfbench_contract.POINTS_MANIFEST:
                wanted = f"the points file with the digest {expected_points.sha256!r}"
                matches = points["source"] == selfbench_contract.POINTS_MANIFEST and (
                    points["sha256"] == expected_points.sha256
                )
            else:
                wanted = "the generated grid"
                matches = expected_points.source == points["source"] == selfbench_contract.POINTS_GENERATED
            if not matches:
                raise ValueError(
                    refusal(
                        "points_source",
                        expected=wanted,
                        found_source=points["source"],
                        found_digest=points["sha256"],
                    )
                )
            if expected_points.source == selfbench_contract.POINTS_MANIFEST:
                frozen = expected_points.manifest
                if not isinstance(frozen, dict):
                    raise ValueError(refusal("points_manifest"))
                wanted_points = _coordinates(frozen.get(cell.workload_kind))
                found_points = _coordinates([row["point"] for row in results[0]["results"]])
                if found_points != wanted_points:
                    raise ValueError(
                        refusal(
                            "points_coordinates",
                            phase=cell.workload_kind,
                            missing=dict(wanted_points - found_points),
                            unexpected=dict(found_points - wanted_points),
                        )
                    )

        for rank, result in enumerate(results):
            engine = result["engine"]
            differences = _restated_limit_differences(engine)
            if differences:
                raise ValueError(refusal("limits_restated", rank=rank, differences="; ".join(differences)))
            record, context = engine["native"]["limits"], engine["limits"]["context_length"]
            if isinstance(record, Mapping) and context is not None and record["max_req_input_len"] >= context:
                raise ValueError(
                    refusal("prompt_above_context", rank=rank, found=record["max_req_input_len"], context=context)
                )
            try:
                manifest = points["manifest"]
                if manifest is not None:
                    manifest = sglbench_rules.sglbench_grid.parse_points_manifest(manifest)
                given = sglbench_rules.grid_inputs(evidence.request, result["engine"]["native"]["limits"], manifest)
                expected_inputs = sglbench_rules.grid(given)["inputs"]
            except (TypeError, ValueError) as error:
                raise ValueError(refusal("grid_request_inputs", rank=rank, error=error)) from error
            differing = _differing_keys(result["grid"]["inputs"], expected_inputs)
            if differing:
                raise ValueError(refusal("grid_request", rank=rank, keys=", ".join(differing)))

    def published_measurement(self, collection: NativeCollection) -> PublishedMeasurement:
        """How the rows of an SGLang cell publish its points: one sample of the wall time, with no repeat.

        The name of the published time is a constant of this backend, ``wall_time``. It is not read from
        the name the collection carries (``measurement_metric``, the time its results name): the two are
        one for a collected cell, since ``validate_evidence`` holds every rank result to this name before
        the collection exists, and the capability table admits no clock but the host's, whose time it is.

        The policy and the two repeat counts are those the sidecar of a publication states for rows that
        carry neither a power window nor a median (database.py ``write_formal_database``). The sidecar
        computes them without asking a backend, so no other policy can be returned here while that holds.
        The rows of a collection with power carry the power policy of this backend
        (``power_measurement_policy``), which the sidecar of such a publication holds, with the same counts:
        the power window adds no latency sample.
        """
        from .database import SINGLE_SAMPLE_MEASUREMENT_POLICY

        return PublishedMeasurement(
            metric=_PUBLISHED_METRIC,
            measurement_policy=(
                self.power_measurement_policy if collection.powered else SINGLE_SAMPLE_MEASUREMENT_POLICY
            ),
            warmup_repeats=0,
            measurement_repeats=1,
        )

    def check_campaign_reader(self, reader: str) -> None:
        """Refuse a reader of a collected campaign that does not read an SGLang campaign.

        The repeatability comparison and the readiness check of the collector's command read one. The guided
        route does not: it reads the workspace and the profile that it wrote for the campaign itself, and
        neither exists for an SGLang campaign. The row of the capability table names the readers and says
        what to run.
        """
        table = self.capabilities(None)
        _refuse(selfbench_contract.capability_refusal(table, sglbench_rules.FEATURE_CAMPAIGN_READER, reader))

    def _observation_statements(self, version: str | None) -> dict[str, str | None]:
        """What the capability table of release ``version`` says in the place of the observations of the
        workers and of the CPUs: the text of the row for an observation that is not required, and None for
        one that is."""
        table = self.capabilities(version)
        return {
            "worker_statement": selfbench_contract.capability_refusal(
                table, sglbench_rules.FEATURE_WORKER_OBSERVATION, True
            ),
            "cpu_statement": selfbench_contract.capability_refusal(table, sglbench_rules.FEATURE_CPU_OBSERVATION, True),
        }

    def execution_evidence_basis(self, plan: FPMCollectionPlan) -> dict[str, Any]:
        """Where the execution evidence of an SGLang cell comes from and what it states, from the capability
        table alone (selfbench_evidence.py ``evidence_basis``)."""
        from . import selfbench_evidence

        basis = selfbench_evidence.evidence_basis(plan, **self._observation_statements(plan.backend_version))
        return {"source": basis["source"], "warnings": basis["warnings"]}

    def execution_evidence(
        self,
        plan: FPMCollectionPlan,
        cell: FPMCell,
        raw_root: Path,
        collection: NativeCollection,
        *,
        evidence_version: int = 2,
    ) -> dict[str, Any]:
        """The execution evidence of an SGLang cell: the record of its result files.

        An SGLang run writes no observation of its workers and none of the CPUs its processes ran on. The
        capability table says so in two rows, and their texts are what the evidence states in the place of
        the observations: the cell is held back for neither. A table that required an observation would
        leave the cell incomplete, since the result files hold none (selfbench_evidence.py).
        """
        from . import selfbench_evidence

        statements = self._observation_statements(collection.backend_version)
        return selfbench_evidence.execution_evidence(plan, raw_root, collection, **statements)

    def measurement_evidence(
        self, cell: FPMCell, raw_root: Path, collection: NativeCollection, *, evidence_version: int = 2
    ) -> dict[str, Any]:
        """How the points of an SGLang cell were measured, from its result files (selfbench_evidence.py)."""
        from . import selfbench_evidence

        return selfbench_evidence.measurement_evidence(raw_root, collection, evidence_version=evidence_version)

    def compare_measurements(
        self, reference: dict[str, Any], candidate: dict[str, Any], *, point_key: str, same_context: bool = True
    ) -> dict[str, Any]:
        """Whether two launches of an SGLang cell measured one point alike (selfbench_evidence.py)."""
        from . import selfbench_evidence

        return selfbench_evidence.compare_measurements(
            reference, candidate, point_key=point_key, same_context=same_context
        )
