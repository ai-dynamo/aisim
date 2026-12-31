# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# The engine variables and how SGLang reads them, the dtypes of its KV pool, the choices of its KV-cache argument,
# its choice of the text config and its derivation of the tensor-parallel widths follow SGLang v0.5.22 and
# v0.5.23; see THIRD_PARTY_NOTICES.md.
# Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d
# Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90
# The names of the six sample caps are those of the flags of ai-dynamo/dynamo (Apache-2.0,
# https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/backend_args.py at
# b20fe6fe94021b854597965c7305931175e8f482; the rule that four of them need at least two values (backend_args.py),
# the form of the test for expert layers and four of its six keys (instrumented_scheduler.py) follow the same
# source. See THIRD_PARTY_NOTICES.md.
# No upstream function or block of source is copied.

"""SGLang's rules of AISim's self-benchmark: what a cell may ask for, what the engine must have resolved, which
points a run measures and how a step is counted.

This module runs inside the SGLang pod, where AISim is not installed, and on the collector host: standard
library only. It imports the contract module and three ``sglbench_*`` modules of this folder, by their bare
names in the pod and as modules of this package on the host. It calls no SGLang and reads no environment
variable and no file: every value it decides on is handed to it. Every public function takes and returns JSON
data (dict, list, str, int, float, bool, None), so the pod and the host run one rule on the same data.

Capabilities
    ``CAPABILITIES`` is the table of what an SGLang cell refuses, in the form the contract module evaluates
    (``selfbench_contract.check_capabilities``). A planner asks ``selfbench_contract.capability_refusal`` about
    one value and the pod runs a whole request through ``selfbench_contract.request_refusals``; both get the
    text of the table. ``points_file_refusal`` gives the value of the one row that needs a file to be read.

Fact rules
    One function per rule holds a value SGLang resolved against the value the request asks for and returns a
    row of ``checks[]``: ``release_check``, ``layout_check``, ``expert_layers_check``, ``kv_argument_check``,
    ``kv_stored_dtype_check``, ``prefix_cache_check`` and ``limit_checks``. ``fact_checks`` runs them on a
    request and an ``engine`` block. The pod calls it before the engine is built, with the part of the block
    that SGLang's resolved arguments give, and again after the build, with the values of the recorder headers;
    the host calls it on the block of a finished result. A rule whose resolved value is not a key of the block
    yet gives no row. ``expert_layer_keys`` and ``has_expert_layers`` are the test for expert layers on a model
    configuration. ``neutral_layout`` gives the six sizes of ``engine.layout`` from the sizes SGLang resolved,
    and ``protocol_refusal`` holds the ``protocol`` block of a result against its request and its ``engine``
    block.

Engine variables
    ``ENGINE_VARIABLES`` names the variables of SGLang that can change a run, each with the values that do.
    ``engine_variable_checks`` holds the live environment against them and says whether the run must end.
    ``engine_environment`` renders the variables of the pod for a result.

Grid
    ``grid`` plans the points of a run from JSON inputs with ``sglbench_grid.build_grid`` and says which engine
    limit ended each axis. ``grid_inputs`` builds the inputs from a request and SGLang's limits.

Steps
    ``step_numbers`` gives how many samples a point of a phase records and which of them count, and
    ``step_estimate`` reduces the samples of one point.

``SglangRules`` puts these behind the names the shared code asks of an engine's rules
(``selfbench_contract.BackendRules``), and ``RULES`` is one object of it. ``validate_native`` checks the shape
of the ``engine.native`` block of an SGLang result, and ``restated_limits`` gives the values of
``engine.limits`` and ``engine.graphs`` that restate its limits record.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Mapping
from typing import Any

_SIBLINGS = ("selfbench_contract", "sglbench_artifact", "sglbench_compat", "sglbench_grid")
try:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import selfbench_contract as contract
    import sglbench_artifact
    import sglbench_compat
    import sglbench_grid
except ModuleNotFoundError as error:
    # On the host this file is a module of a package. Only a sibling that is not found by its bare name leads
    # here; an import that fails inside a sibling is raised as it is.
    if not __package__ or error.name not in _SIBLINGS:
        raise
    from . import selfbench_contract as contract
    from . import sglbench_artifact, sglbench_compat, sglbench_grid

# The backend's name: ``target.backend`` of a request these rules serve and ``engine.name`` of its result.
BACKEND = sglbench_artifact.BACKEND
# The name and the version of this rule set, which a result records as ``grid.rules``. A change of a rule that
# moves a grid or the verdict of a row of checks is a new version. A result is read under the rule set it names
# and under no other (selfbench_contract.py ``_check_grid``): after a new version every reader refuses the
# results collected under the earlier one, publication, readiness and repeatability among them, and their cells
# are collected again.
RULES_NAME = "sglbench_rules"
RULES_VERSION = 1

# The SGLang releases a run is accepted for (``sglbench_compat.TESTED_VERSIONS`` says how they were tested).
TESTED_RELEASES = tuple(sglbench_compat.TESTED_VERSIONS)
# The config keys that say a model has expert layers (``sglbench_compat.EXPERT_KEYS`` says where SGLang reads
# each of them).
EXPERT_KEYS = tuple(sglbench_compat.EXPERT_KEYS)

_PASS = contract.VERDICT_PASS
_ADJUSTED = contract.VERDICT_ADJUSTED
_FAIL = contract.VERDICT_FAIL

# ---------------------------------------------------------------------------------------------------------------
# The KV cache of a cell
#
# A cell carries a KV-cache label, every row of the cell is published under it, and AISim's reader matches it
# exactly. The three tables below say what a label means for SGLang. The collector host reads the argument of
# a label from this module where it renders a cell (collector/fpm_forward/sglang_backend.py
# ``SglangBackend.render``), and where it validates a result it runs the rules of this module, which read the
# tables, through the contract validator (collector/fpm_forward/selfbench_host.py ``validate_collection``).
# ---------------------------------------------------------------------------------------------------------------

# The dtypes of the engine's KV pool that each label stands for, as the recorder writes them: the text of a
# torch dtype. A label without an entry cannot be held against a pool, so a cell with it is refused.
KV_STORED_DTYPES = {
    "bfloat16": ["torch.bfloat16"],
    "fp8": ["torch.float8_e4m3fn"],
    "nvfp4": ["torch.float4_e2m1fn_x2"],
}
# The value of SGLang's ``--kv-cache-dtype`` that a label is sent as. A label without an entry is sent as it is.
# ``auto`` is the model's dtype in the plain case only: SGLang stores FP8 for a checkpoint whose quantization
# config asks for it and for some architectures, which is why the stored dtype is held against the label.
KV_ARGUMENTS = {"fp8": "fp8_e4m3", "bfloat16": "auto"}
# The argument SGLang must have resolved, for a label whose stored dtype does not say which KV cache it is:
# SGLang stores its two FP4 recipes in one torch dtype.
KV_RESOLVED_ARGUMENTS = {"nvfp4": "nvfp4"}
# The choices of SGLang's ``kv_cache_dtype`` field, the same at both releases.
KV_ARGUMENT_CHOICES = ("auto", "fp8_e5m2", "fp8_e4m3", "mxfp8", "bf16", "bfloat16", "nvfp4", "fp4_mx_block16")
# Labels that have a stored dtype and are refused all the same: no cell with an NVFP4 KV cache has run on an
# engine, and SGLang accepts the argument on one GPU generation only.
KV_UNPLANNED_LABELS = ("nvfp4",)
# The labels a cell may carry.
KV_LABELS = tuple(label for label in KV_STORED_DTYPES if label not in KV_UNPLANNED_LABELS)

# ---------------------------------------------------------------------------------------------------------------
# Engine variables
# ---------------------------------------------------------------------------------------------------------------

# The prefixes of SGLang's own variables. SGLang rewrites a variable under the second one to the first when
# it is imported (srt/environ.py ``_handle_deprecated_envs``).
ENVIRONMENT_PREFIXES = ("SGLANG_", "SGL_")

# SGLang's variable that gives every scheduler process an input blocker. A run with several attention-DP ranks
# needs it, and a run with one rank must not have it.
INPUT_BLOCKER_VARIABLE = "SGLANG_ENABLE_COLOCATED_BATCH_GEN"

# How SGLang reads a variable.
READS_FLAG = "flag"  # srt/environ.py ``EnvBool.parse``: true for true, 1, yes and y in any letter case
READS_SWITCH = "switch"  # srt/utils/common.py ``get_bool_env_var``: true for true and 1 in any letter case
READS_INTEGER = "integer"  # srt/environ.py ``EnvInt.parse``: ``int(value)``; any other text is SGLang's default
_TRUE_WORDS = {READS_FLAG: ("true", "1", "yes", "y"), READS_SWITCH: ("true", "1")}

# The runs a row applies to, by their number of attention-DP ranks.
RANKS_ANY = "any"
RANKS_ONE = "one"
RANKS_SEVERAL = "several"

# The variables of SGLang that can change admission, caching, the steps of a run or the time of a step, each
# with the values that do. The launcher's start-up checks give the reason for every row
# (sglbench_launcher.py ``_check_sglang_environment`` and ``_check_dp_environment``), and ``message`` is the
# text of their refusal.
#   "name"          the variable
#   "reads"         how SGLang reads it (above)
#   "ranks"         the runs in which a harmful value is refused
#   "harmful_from", "harmful_to", "harmless"
#                   for an integer: the harmful values are those from the first bound to the second, both
#                   included and each without a limit when it is absent, less the values listed as harmless.
#                   A flag or a switch is harmful when SGLang reads it as true.
#   "message"       the refusal; "{name}" and "{value}" are filled in, the value as SGLang reads it
ENGINE_VARIABLES = (
    {
        # Applied by the scheduler when it is above 0. A decode run asks for seven output tokens.
        "name": "SGLANG_MAX_NEW_TOKENS_LIMIT",
        "reads": READS_INTEGER,
        "ranks": RANKS_ANY,
        "harmful_from": 1,
        "harmful_to": sglbench_grid.DECODE_OUTPUT_TOKENS - 1,
        "message": "{name}={value} is below the "
        + str(sglbench_grid.DECODE_OUTPUT_TOKENS)
        + " output tokens of a decode run",
    },
    {
        "name": "SGLANG_RADIX_FORCE_MISS",
        "reads": READS_FLAG,
        "ranks": RANKS_ANY,
        "message": "{name} disables every cache hit",
    },
    {
        "name": "SGLANG_TEST_RETRACT",
        "reads": READS_FLAG,
        "ranks": RANKS_ANY,
        "message": "{name} is a test switch and must be unset",
    },
    {
        "name": "SGLANG_TEST_SCRIPTED_RUNTIME",
        "reads": READS_FLAG,
        "ranks": RANKS_ANY,
        "message": "{name} is a test switch and must be unset",
    },
    {
        # At 0 or above it caps the messages a scheduler takes in one poll; a negative value is no cap.
        "name": "SGLANG_SCHEDULER_MAX_RECV_PER_POLL",
        "reads": READS_INTEGER,
        "ranks": RANKS_ANY,
        "harmful_from": 0,
        "message": "{name} must be unset (got {value})",
    },
    {
        "name": "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY",
        "reads": READS_INTEGER,
        "ranks": RANKS_ANY,
        "harmless": (0,),
        "message": "{name} must be unset or 0 (got {value}): SGLang would check its KV pools inside every timed step",
    },
    {
        # With several ranks the pod sets it from the request, whatever it was, so no value is refused there.
        "name": INPUT_BLOCKER_VARIABLE,
        "reads": READS_SWITCH,
        "ranks": RANKS_ONE,
        "message": "{name} must be unset without DP attention",
    },
    {
        "name": "SGLANG_SCHEDULER_SKIP_ALL_GATHER",
        "reads": READS_FLAG,
        "ranks": RANKS_SEVERAL,
        "message": "{name} must be unset under DP attention: the ranks would not tell each other what they run "
        "in a step",
    },
    {
        "name": "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION",
        "reads": READS_FLAG,
        "ranks": RANKS_SEVERAL,
        "message": "{name} must be unset under DP attention: it changes what a rank runs in a step in which "
        "another rank extends",
    },
)
# The names of the rows above. A result records their values as they are.
MEASUREMENT_ENV = tuple(variable["name"] for variable in ENGINE_VARIABLES)

# ---------------------------------------------------------------------------------------------------------------
# Capabilities
#
# Each text below is the refusal of one row of the table. Where the collector or the launcher refuses the same
# thing already, the comment names the place. The text is then theirs, unless the comment says that the wording
# is this module's own. "{field}", "{value}", "{key}" and "{reason}" are filled in by the contract module.
# ---------------------------------------------------------------------------------------------------------------

# The time budget of a run is the soft deadline of the driver, which is counted from the start of the launcher
# (sglbench_driver.py), so the build of the engine is inside it. The host has no floor of its own beside this
# row: it renders a cell only from a request that the table accepts (collector/fpm_forward/sglang_backend.py
# ``SglangBackend.render``). The wording here is this module's own.
TIME_BUDGET_MINIMUM_SECONDS = 60
_TIME_BUDGET_TEXT = (
    "{field} = {value} is not supported: the time budget of an SGLang run is counted from the start of the "
    "launcher and holds the build of the engine, so the smallest accepted value is "
    + str(TIME_BUDGET_MINIMUM_SECONDS)
    + " seconds"
)
# The gate of the pod forwards a stop to the engine's processes and waits a fixed time before it kills them
# (fpm_exec.sh ``engine_shutdown_grace_seconds``).
_STOP_GRACE_TEXT = (
    "{field} = {value} is not supported: the gate of the pod gives a stopped engine "
    + str(contract.DEFAULT_STOP_GRACE_SECONDS)
    + " seconds, and that time is fixed"
)
_REVISION_TEXT = "{field} = {value} is not supported: an SGLang run loads the checkpoint at the model path as it is"
# sglbench_launcher.py ``_RESOLVED_CHECKS``, the rows of ``pp_size``, ``attn_cp_size`` and ``nnodes``.
_PIPELINE_TEXT = "pipeline parallelism is not supported (pp_size={value})"
_CONTEXT_PARALLEL_TEXT = "attention context parallelism is not supported (attn_cp_size={value})"
_NODES_TEXT = "more than one node is not supported (nnodes={value})"
# Planning refuses the same label with another text, as a value of --fpm-kv-cache-dtypes that it does not know
# (collector/fpm_forward/capabilities.py ``_normalize_kv_dtype``). The wording here is this module's own.
_NVFP4_TEXT = "{field} = {value} is not supported: no SGLang cell with an NVFP4 KV cache has run on an engine"
# A value that is no choice of SGLang and is not sent as one. The text names the collector's flag for the
# label, --fpm-kv-cache-dtypes: planning and the render of a cell refuse the label with the text of this row
# (collector/fpm_forward/sglang_backend.py ``check_plan`` and ``SglangBackend.render``). The wording here is
# this module's own.
_KV_ARGUMENT_TEXT = "SGLang self-benchmark cell refused: --fpm-kv-cache-dtypes {value}: SGLang accepts " + ", ".join(
    KV_ARGUMENT_CHOICES
)
_KV_SENDABLE = (*KV_ARGUMENT_CHOICES, *(label for label in KV_ARGUMENTS if label not in KV_ARGUMENT_CHOICES))
# A choice of SGLang that is not the label of a cell: ``kv_stored_dtype_check`` could not hold its pool.
_KV_LABEL_TEXT = (
    "{field} = {value} is not supported: no rule says which stored dtype of SGLang's KV pool the label stands "
    "for (the labels of a cell: " + ", ".join(KV_LABELS) + ")"
)
# sglbench_launcher.py ``_check_dp_environment``.
_BLOCKER_ONE_RANK_TEXT = INPUT_BLOCKER_VARIABLE + " must be unset without DP attention"
_BLOCKER_REQUIRED_TEXT = (
    "{field} must declare " + INPUT_BLOCKER_VARIABLE + "=1 for a cell with more than one attention-DP rank"
)
_BLOCKER_VALUE_TEXT = (
    INPUT_BLOCKER_VARIABLE + " must be declared as 1 for a cell with more than one attention-DP rank, got {value}"
)
_VARIABLE_TEXT = (
    "{field} declares {key}: an SGLang cell declares no engine variable but "
    + INPUT_BLOCKER_VARIABLE
    + ", and that one only with more than one attention-DP rank"
)
_PREFIX_CACHE_TEXT = (
    "{field} = {value} is not supported: an SGLang run stages every cached prefix and every decode context "
    "through SGLang's radix cache"
)
# A plan is refused with this text as well (collector/fpm_forward/sglang_backend.py ``check_plan_inputs``).
_GRAPH_POLICY_EXPLICIT_TEXT = (
    "SGLang FPM collection requires --fpm-prefill-cudagraph-policy runtime: an explicit capture list is a vLLM "
    "list, and SGLang captures its own sizes, which the launcher reads from the engine"
)
# Planning meets the same things (collector/fpm_forward/sglang_backend.py ``check_plan_inputs``). A list of
# sizes is refused there with another text, by the vLLM option that gives it, --fpm-cudagraph-capture-sizes
# ("<option> is a vLLM engine setting and is not supported with --backend sglang"). A run without graphs is
# --fpm-enforce-eager in the options of a plan: its word is ``disabled`` whatever the policy field holds
# (collector/fpm_forward/config.py ``graph_policy_word``). It is the run of a plan that measures power, and of
# no other plan (``_EAGER_WITHOUT_POWER_TEXT``, ``_POWER_EAGER_TEXT``).
_GRAPH_SIZES_TEXT = (
    "{field} = {value} is not supported: SGLang captures its own sizes, which the launcher reads from the engine"
)
_OPTION_TEXT = "{field} does not accept the option {key}: an SGLang cell takes local_control_broadcast only"
# The reasons are those of the comment at the row of the option in the table below, which also says what
# accepting true takes. The wording is this module's own. The row refuses every value but false and null, and
# "{value}" shows the value as JSON text: true for the boolean, 1 for the number, the text yes in double quotes.
# A number is shown as it was read, -0 as 0.
_BROADCAST_TEXT = (
    "{field} = {value} is not supported: only false, SGLang's default, is accepted for now, because a published "
    "row has no column for this mode and the cell id does not cover it, so rows measured with local control "
    "broadcast on would carry the same cell id and row labels as rows measured with it off, and because no cell "
    "with it on has been collected and validated through the collector (see DEP cells in the collector README)"
)
# The six caps of a request (``workload.points.caps``) and the field of ``sglbench_grid.SampleCaps`` each one is.
CAP_FIELDS = {
    "prefill_new_token_samples": "prefill_max_new_token_samples",
    "prefill_cached_token_samples": "prefill_max_kv_read_token_samples",
    "prefill_batch_size_samples": "prefix_max_batch_size_samples",
    "decode_context_token_samples": "decode_max_kv_read_token_samples",
    "decode_batch_size_samples": "decode_max_batch_size_samples",
    "decode_max_batch_size": "benchmark_max_batch_size",
}
# The four caps of which the grid needs at least two values: ``sglbench_grid.SampleCaps`` raises for a smaller
# one and names its own field. Each text is what the record raises with "sample caps: " in front, so it names
# the field of the record and not the cap of the request. The words in front are this module's own, and no other
# code writes them: ``grid`` below builds the record from the caps of a request and puts the name of the cap in
# the request in front of what the record raises (``_sample_caps``), and the driver builds the record from the
# caps of a planned grid as it is (sglbench_driver.py ``_build_grid``).
_CAP_MINIMUM = 2
_CAP_TEXTS = {
    name: "sample caps: " + CAP_FIELDS[name] + " must be >= " + str(_CAP_MINIMUM) + ", got {value}"
    for name in (
        "prefill_new_token_samples",
        "prefill_cached_token_samples",
        "decode_context_token_samples",
        "decode_batch_size_samples",
    )
}
# No other code refuses the field, and the wording is this module's own. The grid module plans every point as
# requests that are all the same and refuses a manifest whose totals do not divide by the batch size
# (sglbench_grid.py ``_uniform_point``).
_IMBALANCED_TEXT = "{field} = {value} is not supported: every request of a point is the same here"
# The launcher asks the row of this text a second time, with the expert layers the pod found in the model
# (sglbench_launcher.py ``_is_text_run``), and then adds, in parentheses, the expert keys it found; those keys
# are not part of this text.
_SEEDED_CONTENT_TEXT = (
    "{field} = {value} is not supported for a model with expert layers: the routing of a token to its experts "
    "depends on the content"
)
# The host reads an entry of the deployment inputs under either state switch of the vLLM worker by the table
# of the backend (collector/fpm_forward/sglang_backend.py ``_OPERATOR_ENTRIES``): a word that switches real
# state on is written into the request as the word for real state, and a word that switches it off refuses the
# cell there. The launcher reads neither switch: both are retired names of the contract, which a pod records by
# name (``selfbench_contract.RETIRED_ENV_NAMES``). The wording here, with the request field and its words, is
# this module's own.
_STATE_TEXT = (
    "{field} = {value} is not supported: the benchmark stages real cached state only (accepted: "
    + ", ".join((contract.AUTO, contract.STATE_REAL))
    + ")"
)
_DECODE_REPEATS_TEXT = (
    "{field} = {value} is not supported: a decode point of an SGLang run is one run of "
    + str(sglbench_artifact.DECODE_RAW_STEPS)
    + " decode steps, of which "
    + str(len(sglbench_artifact.DECODE_KEPT_STEP_INDICES))
    + " are kept"
)
# Power. An SGLang run measures the power of a point in a window that follows the latency samples of the point
# (sglbench_driver.py ``_measure_power``). The window has run for one layout at one release, with graphs off and
# with the points of a file, and the table opens it for that and for nothing else:
#   - SGLang 0.5.23 (``POWER_RELEASE``);
#   - a model without expert layers on two GPUs under tensor parallelism, with one attention-DP rank
#     (``POWER_TENSOR_PARALLEL_SIZE``);
#   - CUDA graphs off, which is --fpm-enforce-eager in the options of a plan and ``engine.graphs.policy`` =
#     ``disabled`` in a request;
#   - the points of a points file, of which the launcher measures the power of two and reports the window of
#     every other one as unavailable (sglbench_driver.py ``POWER_POINTS``);
#   - a window of ``POWER_WINDOW_SECONDS`` seconds, the length the collector asks of every backend.
# Each row below holds for a cell whose request asks for a power window (the fact ``power_window``). A plan is
# refused with the same texts (collector/fpm_forward/sglang_backend.py ``check_plan_inputs`` and
# ``check_plan``), and each text says how the plan is made without power.
#
# A run without graphs and without a power window is refused, as a request and as a plan: no SGLang run
# without graphs has been held against a run with them, and a row says nothing of the graphs it was measured
# with. A plan that measures power has no smoke start that could ask for such a run, because its points are
# those of a file, which a smoke start refuses (collector/fpm_forward/runner.py ``_cell_points``).
POWER_RELEASE = "0.5.23"
POWER_TENSOR_PARALLEL_SIZE = 2
POWER_WINDOW_SECONDS = 2.0
_WITHOUT_POWER = "leave --fpm-measure-power out to collect the cell without power"
_POWER_SCOPE_TEXT = (
    "SGLang FPM power requires v0.5.23 and dense TP2/DP1: {field} = {value} is outside what the power window "
    "was measured for; " + _WITHOUT_POWER
)
_POWER_EAGER_TEXT = (
    "SGLang FPM power requires --fpm-enforce-eager and an explicit points file: {field} = {value}; give both "
    "options, or " + _WITHOUT_POWER
)
_EAGER_WITHOUT_POWER_TEXT = (
    "SGLang FPM eager collection is supported only with --fpm-measure-power: a plan without CUDA graphs is "
    "the plan of a power collection; leave --fpm-enforce-eager out, or give --fpm-measure-power with a points "
    "file"
)
_POWER_WINDOW_TEXT = (
    "{field} = {value} is not supported: an SGLang run measures power in a window of "
    + str(POWER_WINDOW_SECONDS)
    + " seconds, the length the collector asks for with --fpm-measure-power"
)
_WITH_POWER = {"power_window": True}
_WITHOUT_POWER_WINDOW = {"power_window": False}
_GC_TEXT = "{field} = {value} is not supported: an SGLang run leaves the garbage collection of the engine as it is"
_CLOCK_TEXT = "{field} = {value} is not supported: an SGLang run times a step on the clock of the scheduler process"
_POINT_TIMEOUT_TEXT = "{field} = {value} is not supported: the time limits of an engine call are fixed in an SGLang run"
_SKIP_TEXT = "{field} = {value} is not supported: an SGLang run ends at the first point that fails and skips none"
_AGREEMENT_TEXT = (
    "{field} = {value} is not supported: an SGLang run measures every point once and has no agreement rule"
)
# sglbench_launcher.py ``_RESOLVED_CHECKS``, the row of ``speculative_algorithm``, without the argument.
_SPECULATIVE_TEXT = "speculative decoding is not supported"
# A plan is refused with this text (collector/fpm_forward/sglang_backend.py ``check_plan_inputs``), and so is
# the request of a pod that carries a points manifest (sglbench_launcher.py ``_request_problem``). The value of
# this row is what ``points_file_refusal`` says of the file: the words of the grid module, or the text below.
# It is a sentence of the rules and nothing a caller typed, so the row asks for "{reason}", which the contract
# module fills in whole, and not for "{value}", which it cuts after 200 characters. The grid module bounds its
# own sentences: it cuts a value of the file it shows and counts the unknown keys of a point beyond the first
# eight (sglbench_grid.py ``parse_points_manifest``).
_POINTS_FILE_TEXT = "--fpm-benchmark-points-file is not supported with --backend sglang as it is: {reason}"
# What ``points_file_refusal`` says of a file that holds no point for a phase that runs. That function fills in
# "{phase}", the phase without a point, and "{other}", the other phase, which the collector plans alone with
# --fpm-worker-type. The second text follows the first only for a file that a plan of the other phase alone
# would pass with: it holds a point for that phase, and the points of that phase pass the uniform rule of the
# grid module. Such a plan would otherwise be refused as well. The wording is this module's own. The driver
# refuses a grid without a point for a phase in other words, once the grid is planned and so after the engine
# was built (selfbench_driver.py ``Run._run``); a generated grid is refused there alone.
_NO_POINT_TEXT = "{phase}: the file holds no point for a phase that runs: add {phase} points to the file"
_NO_POINT_OTHER_PHASE_TEXT = ", or plan the {other} phase alone with --fpm-worker-type {other}"

# What the readers of a collected campaign are told (collector/fpm_forward/sglang_backend.py
# ``check_campaign_reader`` and ``execution_evidence``). The value of the first row is the name of the reader
# that asks (collector/fpm_forward/selfbench_api.py ``READER_*``). The other two say what a reader may require
# of a collected cell: their texts are what the reports of the repeatability comparison and of the readiness
# check state of a cell, which is held back for neither.
_CAMPAIGN_READER_TEXT = (
    "the {value} reader of a collected campaign does not read a campaign of --backend sglang: repeat its cells "
    "with --repeatability-source-campaign and check them with --readiness-source-campaign, both options of "
    "python -m collector.fpm_forward"
)
_WORKER_OBSERVATION_TEXT = (
    "the execution evidence is the record of the result files: an SGLang run writes no observation of its "
    "workers, and the reports read the engine block and the checks that each rank result records"
)
_CPU_OBSERVATION_TEXT = (
    "the CPUs the processes of the cell ran on were not recorded: an SGLang run writes no observation of its "
    "CPU affinity; for a cell on Slurm the count of CPUs allocated on each node is recorded and checked against "
    "--fpm-slurm-cpus-per-task before the cell starts, so a CPU policy of the plan is what the job asked of "
    "Slurm and nothing shows that the binding held"
)

# The names of the rules outside the request. A planner asks about the points file with the values of a plan,
# and a reader of a collected campaign about the last three. Nothing asks about the first.
FEATURE_SPECULATIVE_DECODING = "speculative_decoding"  # whether the plan asks for speculative decoding
FEATURE_POINTS_FILE = "points_file"  # the value of ``points_file_refusal`` for the plan's points file
FEATURE_CAMPAIGN_READER = "campaign_reader"  # the name of the reader that loads the campaign
FEATURE_WORKER_OBSERVATION = "worker_observation"  # whether the observations of the workers are required
FEATURE_CPU_OBSERVATION = "cpu_observation"  # whether the observation of the CPUs of a cell is required

_ENVIRONMENT_KEYS = {INPUT_BLOCKER_VARIABLE: {"values": ["1"], "message": _BLOCKER_VALUE_TEXT}}

# What an SGLang cell refuses, as far as the value of one field decides it. A request field without a rule here
# is not refused by the table, which does not say that a run accepts every value of it. Both phases in one run
# are accepted: the launcher then runs the prefill block and the decode block.
#
# These refusals are not rows of the table, and other code holds them:
#   - a layout whose tensor-parallel, data-parallel and expert-parallel sizes do not form one of the cells the
#     launcher measures, which no rule of one field can say. Planning refuses it for the cell
#     (collector/fpm_forward/sglang_backend.py ``check_plan``), and in the pod the launcher's
#     checks of the resolved expert-parallel and DP-attention sizes refuse it (sglbench_launcher.py
#     ``_check_expert_parallel`` and ``_check_dp_attention``). ``layout_check`` holds what SGLang resolved
#     against what was asked;
#   - an SGLang release that was not tested: ``release_check`` here, and planning (``check_plan_inputs`` of
#     that module);
#   - a model with an execution identity, and a model whose cells the collector starts with flags of the vLLM
#     worker alone: planning (``check_plan``);
#   - runtime observers: planning (``check_plan_inputs``).
#
# ``target.model.path``, ``target.model.served_name`` and ``engine.memory_fraction`` have no row here and no
# fact rule (``fact_checks``): the model and the memory share of a run are those of the engine's arguments,
# which a result records as ``engine.argv``.
CAPABILITIES: dict[str, Any] = {
    "backend": BACKEND,
    "fields": {
        "run.time_budget_seconds": {"minimum": TIME_BUDGET_MINIMUM_SECONDS, "message": _TIME_BUDGET_TEXT},
        "run.stop_grace_seconds": {"values": [contract.DEFAULT_STOP_GRACE_SECONDS], "message": _STOP_GRACE_TEXT},
        "target.backend_version": {"when": _WITH_POWER, "values": [POWER_RELEASE], "message": _POWER_SCOPE_TEXT},
        "target.model.revision": {"values": [None], "message": _REVISION_TEXT},
        "target.model.has_expert_layers": {"when": _WITH_POWER, "values": [False], "message": _POWER_SCOPE_TEXT},
        "target.layout.tp": {
            "when": _WITH_POWER,
            "values": [POWER_TENSOR_PARALLEL_SIZE],
            "message": _POWER_SCOPE_TEXT,
        },
        "target.layout.dp": {"when": _WITH_POWER, "values": [1], "message": _POWER_SCOPE_TEXT},
        "target.layout.pp": {"maximum": 1, "message": _PIPELINE_TEXT},
        "target.layout.cp": {"maximum": 1, "message": _CONTEXT_PARALLEL_TEXT},
        "target.layout.nodes": {"maximum": 1, "message": _NODES_TEXT},
        "engine.kv_cache_dtype": [
            {"refused_values": list(KV_UNPLANNED_LABELS), "message": _NVFP4_TEXT},
            {"values": list(_KV_SENDABLE), "message": _KV_ARGUMENT_TEXT},
            {"values": list(KV_LABELS), "message": _KV_LABEL_TEXT},
        ],
        "engine.environment": [
            # One rank: nothing may be declared, the input blocker least of all.
            {
                "when": {"multiple_ranks": False},
                "keys": {INPUT_BLOCKER_VARIABLE: {"values": [], "message": _BLOCKER_ONE_RANK_TEXT}},
                "message": _VARIABLE_TEXT,
            },
            # Several ranks: the input blocker must be declared, as 1, and nothing else may be.
            {
                "when": {"multiple_ranks": True},
                "required_keys": [INPUT_BLOCKER_VARIABLE],
                "message": _BLOCKER_REQUIRED_TEXT,
            },
            {"when": {"multiple_ranks": True}, "keys": _ENVIRONMENT_KEYS, "message": _VARIABLE_TEXT},
        ],
        "engine.prefix_cache": {"values": [True], "message": _PREFIX_CACHE_TEXT},
        # The row of a cell with a power window comes first: a plan that measures power under any other
        # policy is told what such a plan needs, and not to ask for the graphs of the engine.
        "engine.graphs.policy": [
            {"when": _WITH_POWER, "values": [contract.GRAPHS_DISABLED], "message": _POWER_EAGER_TEXT},
            {"refused_values": [contract.GRAPHS_EXPLICIT], "message": _GRAPH_POLICY_EXPLICIT_TEXT},
            {
                "when": _WITHOUT_POWER_WINDOW,
                "refused_values": [contract.GRAPHS_DISABLED],
                "message": _EAGER_WITHOUT_POWER_TEXT,
            },
        ],
        "engine.graphs.decode_batch_sizes": {"values": [None], "message": _GRAPH_SIZES_TEXT},
        "engine.graphs.prefill_token_sizes": {"values": [None], "message": _GRAPH_SIZES_TEXT},
        # ``local_control_broadcast`` is SGLang's --enable-dp-attention-local-control-broadcast, which SGLang
        # reads only under DP attention. The key exists so that a request can state the mode and a refusal can
        # name it. Only false, the default of SGLang's flag, and null, which asks for the default, are accepted,
        # and both write nothing on SGLang's command: the host writes the arguments of the engine from the
        # request and reads no engine option (collector/fpm_forward/sglang_backend.py ``SglangBackend.render``),
        # and it holds the arguments a result of a collected cell records to the ones it wrote
        # (``SglangBackend.validate_evidence``). No fact rule holds what SGLang resolved against the key
        # (``fact_checks``). True is refused for three reasons.
        #   1. Nothing that is published says which mode a row was measured with. A row and the sidecar of a
        #      table have no column or key for it (collector/fpm_forward/database.py ``aggregate_cell`` and
        #      ``write_formal_database``), and the cell id covers no engine option (collector/fpm_forward/
        #      planner.py ``_cell_id``). Rows measured with it on would carry the cell id and the row labels of
        #      rows measured with it off, and AISim's reader could not tell which it got.
        #   2. No cell with it on has run through the collector, and no file of a run with it on was put through
        #      the validator. It has run through the launcher on the launcher's own command only, with one SGLang
        #      release (sglbench_launcher.py, the module docstring; the collector README, "DEP cells").
        #   3. AISim's Generator has no key for the mode and writes no such flag, so an SGLang serving deployment
        #      as it is rendered runs with SGLang's default unless the operator adds an argument or a variable
        #      that turns the mode on. In this one setting rows measured with it off match that deployment.
        # To accept true:
        #   (a) write the flag among the arguments of the engine when the option is true
        #       (``SglangBackend.render``);
        #   (b) add True to "values" for a cell with DP attention only. The options of a plan go into the request
        #       of every cell of it (collector/fpm_forward/selfbench_host.py ``request_values``), and planning
        #       holds them with the facts of every rank count of the plan (``SglangBackend.check_plan``), so
        #       this needs a rule for a plan that also holds a cell of one rank;
        #   (c) add the fact rule that holds the resolved value against the request (``fact_checks``), record the
        #       resolved value for every cell the key is accepted for (the launcher records it for a run with
        #       several attention-DP ranks alone, as ``engine.native.dp_attention``: sglbench_launcher.py
        #       ``_switch_on_input_blocker``), and raise ``RULES_VERSION``, because the validator runs the rules
        #       again on a finished result;
        #   (d) give the rows a label that tells them apart: a column of the row, of the row key (database.py
        #       ``_ROW_KEY``), of the cell id and of the columns a reader matches a cell by, as the four backend
        #       identity columns are (planner.py ``backend_identity_columns``);
        #   (e) collect and validate a DEP cell with it on through the collector at each release, before the
        #       change is merged.
        # While "values" lacks True, planning refuses the plan, the pod refuses the request, and the validator
        # refuses a result whose request holds true unless the result is a failed one (selfbench_contract.py
        # ``validate_result``). So the cell of (e) runs on code that holds (a) to (d).
        "engine.options": {
            "keys": {
                BACKEND: {
                    "keys": {"local_control_broadcast": {"values": [False, None], "message": _BROADCAST_TEXT}},
                    "message": _OPTION_TEXT,
                }
            }
        },
        **{
            f"workload.points.caps.{name}": {"minimum": _CAP_MINIMUM, "message": text}
            for name, text in _CAP_TEXTS.items()
        },
        "workload.points.source": {
            "when": _WITH_POWER,
            "values": [contract.POINTS_MANIFEST],
            "message": _POWER_EAGER_TEXT,
        },
        "workload.imbalanced": {"values": [False], "message": _IMBALANCED_TEXT},
        "content.source": {
            "when": {"has_expert_layers": True},
            "refused_values": [contract.CONTENT_SEEDED_TOKEN_IDS],
            "message": _SEEDED_CONTENT_TEXT,
        },
        "state.prefill_prefix": {"values": [contract.AUTO, contract.STATE_REAL], "message": _STATE_TEXT},
        "state.decode_context": {"values": [contract.AUTO, contract.STATE_REAL], "message": _STATE_TEXT},
        "measurement.decode_repeats": {"values": [None], "message": _DECODE_REPEATS_TEXT},
        "measurement.power_window_seconds": {"values": [None, POWER_WINDOW_SECONDS], "message": _POWER_WINDOW_TEXT},
        "measurement.gc_policy": {"values": ["default"], "message": _GC_TEXT},
        "measurement.clock": {"refused_values": [contract.CLOCK_GPU], "message": _CLOCK_TEXT},
        "measurement.point_timeout_seconds": {"values": [None], "message": _POINT_TIMEOUT_TEXT},
        "measurement.on_point_failure": {"values": ["stop"], "message": _SKIP_TEXT},
        "measurement.agreement.tolerance": {"values": [None], "message": _AGREEMENT_TEXT},
        "measurement.agreement.max_repeats": {"values": [0], "message": _AGREEMENT_TEXT},
    },
    "features": {
        # Null says like false that the plan does not ask for it.
        #
        # Nothing asks about the first row. A plan can ask for speculative decoding only through a model
        # profile, and planning refuses every profile of an SGLang plan before it looks at a feature
        # (collector/fpm_forward/sglang_backend.py ``check_plan_inputs``). A request has no field for it, so
        # ``request_refusals`` of the contract module, which walks the fields, does not come here either. In
        # the pod the launcher refuses it by the argument SGLang resolved (sglbench_launcher.py
        # ``_RESOLVED_CHECKS``, the row of ``speculative_algorithm``). The row holds the text for the code
        # that admits a profile.
        FEATURE_SPECULATIVE_DECODING: {"values": [False, None], "message": _SPECULATIVE_TEXT},
        FEATURE_POINTS_FILE: {"values": [None], "message": _POINTS_FILE_TEXT},
        FEATURE_CAMPAIGN_READER: {"values": ["repeatability", "readiness"], "message": _CAMPAIGN_READER_TEXT},
        # False says that nothing is required. A reader of a collected cell asks with True, and the text is
        # what it states in the place of the observation.
        FEATURE_WORKER_OBSERVATION: {"values": [False], "message": _WORKER_OBSERVATION_TEXT},
        FEATURE_CPU_OBSERVATION: {"values": [False], "message": _CPU_OBSERVATION_TEXT},
    },
}


def capabilities() -> dict[str, Any]:
    """A copy of ``CAPABILITIES``. The table is the same for every tested release."""
    return copy.deepcopy(CAPABILITIES)


def points_file_refusal(manifest_text: str, phases: Any) -> str | None:
    """Why SGLang cannot run the points of a points file as they are, or None when it can.

    ``manifest_text`` is the text of the file and ``phases`` the phases the plan runs. The file is read as the
    pod reads it (``sglbench_grid.parse_points_manifest``) and held against the two rules that need no engine,
    in this order:

    - every request of a point is the same, so the totals of a point divide by its batch size
      (``sglbench_grid.require_uniform_points``, for the points of the phases that run). The text is the grid
      module's and names the row, as the text for a file the parser refuses is the grid module's;
    - the file holds a point for every phase that runs. The phases are looked at in the order prefill, decode,
      and the text names the first one without a point and the ways on: points for that phase in the file, or
      a plan of the other phase alone. The second way is named only where such a plan would pass both rules:
      the file holds a point for the other phase, and the points of that phase pass the first rule, whether
      that phase runs or not.

    Whether a point fits the engine is decided in the pod alone, and so is whether the generated grid of a run
    without a points file has a point for every phase (selfbench_driver.py ``Run._run``).

    The result is the value of the rule ``FEATURE_POINTS_FILE``::

        capability_refusal(CAPABILITIES, FEATURE_POINTS_FILE, points_file_refusal(text, phases))
    """
    try:
        manifest = sglbench_grid.parse_points_manifest(manifest_text)
        phases = tuple(phases)
        sglbench_grid.require_uniform_points(manifest, phases)
    except ValueError as refused:
        return str(refused)
    for phase, other in ((sglbench_grid.PREFILL, sglbench_grid.DECODE), (sglbench_grid.DECODE, sglbench_grid.PREFILL)):
        if phase in phases and not manifest[phase]:
            text = _NO_POINT_TEXT.format(phase=phase)
            if manifest[other] and _uniform(manifest, other):
                text += _NO_POINT_OTHER_PHASE_TEXT.format(other=other)
            return text
    return None


def _uniform(manifest: Mapping[str, Any], phase: str) -> bool:
    """Whether the points a parsed manifest holds for ``phase`` pass the uniform rule of the grid module."""
    try:
        sglbench_grid.require_uniform_points(manifest, (phase,))
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------------------------------------------
# Expert layers
# ---------------------------------------------------------------------------------------------------------------


def _text_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """The language-model part of a model configuration, or the configuration itself when it has none.

    SGLang's choice (srt/utils/hf_transformers/common.py ``get_hf_text_config``, the same at both releases): a
    Llava model keeps its top config; otherwise the first of ``thinker_config`` (its own ``text_config`` when
    it has one), ``llm_config``, ``language_config`` and ``text_config`` that the configuration has.
    """
    architectures = config.get("architectures")
    first = architectures[0] if isinstance(architectures, list | tuple) and architectures else None
    if isinstance(first, str) and first.startswith("Llava") and first.endswith("ForCausalLM"):
        return config
    part: Any = None
    if "thinker_config" in config:
        thinker = config["thinker_config"]
        part = thinker.get("text_config", thinker) if isinstance(thinker, Mapping) else None
    else:
        for key in ("llm_config", "language_config", "text_config"):
            if key in config:
                part = config[key]
                break
    return part if isinstance(part, Mapping) else config


def expert_layer_keys(config: Any, text_config: Any = None) -> dict[str, Any]:
    """The truthy expert keys of a model configuration, ``{}`` for a model without expert layers.

    ``config`` is the configuration of the checkpoint as a mapping, and ``text_config`` its language-model
    part; without the second argument that part is looked for inside ``config`` as SGLang chooses it. Each key
    of ``EXPERT_KEYS`` is looked up on the configuration and then on its text part, and the result maps a key
    to its first truthy value, in the order of ``EXPERT_KEYS``. It is the test the pod makes on the objects
    SGLang loads (``sglbench_compat.model_expert_keys``), on data.

    A mapping read from a checkpoint's ``config.json`` holds the keys the file stores. A value that only the
    configuration class supplies is not in it, so the pod can find expert layers where this function finds
    none; ``expert_layers_check`` says what then happens.
    """
    if not isinstance(config, Mapping):
        raise ValueError(f"a model configuration must be a mapping, got {type(config).__name__}")
    if text_config is not None and not isinstance(text_config, Mapping):
        raise ValueError(f"a text configuration must be a mapping, got {type(text_config).__name__}")
    parts = (config, _text_config(config) if text_config is None else text_config)
    found: dict[str, Any] = {}
    for key in EXPERT_KEYS:
        for part in parts:
            value = part.get(key)
            if value:
                found[key] = value
                break
    return found


def has_expert_layers(config: Any, text_config: Any = None) -> bool:
    """Whether a model configuration shows expert layers: ``expert_layer_keys`` finds a key."""
    return bool(expert_layer_keys(config, text_config))


# ---------------------------------------------------------------------------------------------------------------
# Fact rules
# ---------------------------------------------------------------------------------------------------------------


def _row(rule: str, verdict: str, requested: Any, resolved: Any, detail: str | None = None) -> dict[str, Any]:
    row = {"rule": rule, "verdict": verdict, "requested": requested, "resolved": resolved}
    if detail is not None:
        row["detail"] = detail
    return row


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _is_size(value: Any) -> bool:
    """True for a whole number of at least 1. A bool is not a size although Python makes it an int."""
    return type(value) is int and value >= 1


def release_check(requested: Any, resolved: Any) -> dict[str, Any]:
    """The installed SGLang release against the release the request names.

    ``requested`` is ``target.backend_version`` and ``resolved`` the version SGLang reports. The run goes on
    only for a tested release (``TESTED_RELEASES``) that is the one the request names: the rows of a cell are
    published under that release.
    """
    if resolved not in TESTED_RELEASES:
        detail = f"SGLang {resolved} is not a tested version (tested: {', '.join(TESTED_RELEASES)})"
        return _row("release", _FAIL, requested, resolved, detail)
    if resolved != requested:
        return _row(
            "release", _FAIL, requested, resolved, f"SGLang {resolved} is installed, the cell is for {requested}"
        )
    return _row("release", _PASS, requested, resolved)


def layout_check(layout: Any, sizes: Any, expert_layers: bool) -> dict[str, Any]:
    """The sizes SGLang resolved against the layout of the cell.

    ``layout`` is ``target.layout`` of the request and ``expert_layers`` its ``target.model.has_expert_layers``.
    ``sizes`` holds what SGLang resolved, under SGLang's names: ``tp_size``, ``attn_dp_size`` and ``moe``, which
    is null for a model in which the pod found no expert layers and else a mapping with ``ep_size``.

    The sizes are held by the kind of the cell. The pod holds them so, and the collector host runs this rule
    over every result it validates (collector/fpm_forward/selfbench_host.py ``validate_collection``):

    - a cell of a model with expert layers. SGLang's ``tp_size`` counts every scheduler process, so it must be
      the cell's ``tp`` times its ``dp``; ``attn_dp_size`` must be the cell's ``dp``; and ``moe.ep_size`` must
      be the cell's ``moe_ep``. The last tells a run in which every rank holds a slice of every expert from a
      run in which the experts are spread over the ranks;
    - a cell of a model without. Such a cell is a tensor-parallel cell with one data-parallel rank, whatever
      ``dp`` and ``moe_ep`` its layout names: ``tp_size`` must be the cell's ``tp``, ``attn_dp_size`` must be
      1, and ``moe`` must be null or a block whose ``ep_size`` is 1. The pod's test for expert layers can find
      them where the plan's did not, and with an expert-parallel size of 1 that run is tensor parallelism
      alone, which is the layout of the cell.

    The rule holds what SGLang resolved against what was asked. Whether the sizes that were asked for form a
    cell the launcher measures is decided elsewhere; the comment above ``CAPABILITIES`` names the places. The
    cell's ``moe_tp`` is shown in the row and held against nothing: SGLang has no size of its own for it. Each
    size must be a whole number, and a bool is not one.
    """
    layout = _mapping(layout, "layout")
    sizes = _mapping(sizes, "sizes")
    requested = {key: layout[key] for key in ("tp", "dp", "moe_tp", "moe_ep")}
    moe = sizes.get("moe")
    ep_size = moe.get("ep_size") if isinstance(moe, Mapping) else None
    resolved = {"tp_size": sizes.get("tp_size"), "attn_dp_size": sizes.get("attn_dp_size"), "ep_size": ep_size}
    if expert_layers:
        expected = {"tp_size": layout["tp"] * layout["dp"], "attn_dp_size": layout["dp"], "ep_size": layout["moe_ep"]}
    else:
        expected = {"tp_size": layout["tp"], "attn_dp_size": 1, "ep_size": 1}
    problems = [
        f"{name} must be {expected[name]}, SGLang resolved {resolved[name]!r}"
        for name in ("tp_size", "attn_dp_size")
        if not _is_size(resolved[name]) or resolved[name] != expected[name]
    ]
    if "moe" not in sizes:
        problems.append("the expert-parallel size of the run was not recorded")
    elif moe is None:
        if expert_layers:
            problems.append(f"ep_size must be {expected['ep_size']}, and the pod found no expert layers in the model")
    elif not _is_size(ep_size) or ep_size != expected["ep_size"]:
        problems.append(f"ep_size must be {expected['ep_size']}, SGLang resolved {ep_size!r}")
    if problems:
        return _row("layout", _FAIL, requested, resolved, "; ".join(problems))
    return _row("layout", _PASS, requested, resolved)


def expert_layers_check(requested: Any, resolved: Any) -> dict[str, Any]:
    """Whether the pod found expert layers in the model, against what the request says.

    ``requested`` is ``target.model.has_expert_layers`` and ``resolved`` the result of the same test on the
    configuration SGLang loaded. A cell of a model with expert layers needs them in the pod: its rows are
    published as rows of such a model, and its prompts are dataset text because of them. Expert layers that
    only the pod finds do not end the run by this rule: the verdict is ``adjusted``, and ``layout_check``
    accepts the run when its expert-parallel size is 1.

    A pod that finds expert layers the request did not name has the content left to decide. It asks the
    ``content.source`` row of ``CAPABILITIES`` again, with
    ``selfbench_contract.capability_facts(has_expert_layers=<what the pod found>)``, and ends the run as
    rejected when that refuses: seeded token ids are refused for a model with expert layers, whoever found
    them. ``protocol_refusal`` holds a result to the same.
    """
    rule = "model.has_expert_layers"
    if type(resolved) is not bool:
        return _row(rule, _FAIL, requested, resolved, "the pod recorded no test for expert layers")
    if resolved == requested:
        return _row(rule, _PASS, requested, resolved)
    if requested:
        detail = "the cell is for a model with expert layers, and the pod found none in the model it loaded"
        return _row(rule, _FAIL, requested, resolved, detail)
    detail = "the pod found expert layers in the model it loaded; the layout rule holds their expert-parallel size"
    return _row(rule, _ADJUSTED, requested, resolved, detail)


def kv_argument(label: str) -> str:
    """The value of SGLang's ``--kv-cache-dtype`` that a cell with the KV-cache label ``label`` is sent with."""
    return KV_ARGUMENTS.get(label, label)


def kv_argument_check(label: Any, resolved: Any) -> dict[str, Any]:
    """The KV-cache argument SGLang resolved against the one the cell's label is sent as.

    ``label`` is ``engine.kv_cache_dtype`` of the request and ``resolved`` SGLang's resolved ``kv_cache_dtype``.
    The row shows the argument the label is sent as (``kv_argument``) as the requested value. SGLang can
    resolve another one, by a rule of its own for the model; the verdict is then ``adjusted``, because what
    decides is the dtype the pool stores (``kv_stored_dtype_check``). Only a label of
    ``KV_RESOLVED_ARGUMENTS`` needs its argument, since its stored dtype does not say which KV cache it is.
    A resolved argument that is null or empty fails for every label, as the launcher's own test of the
    resolved argument does (sglbench_launcher.py ``_resolved_settings``).
    """
    rule = "kv_cache.argument"
    sent = kv_argument(label)
    if not isinstance(resolved, str) or not resolved:
        return _row(rule, _FAIL, sent, resolved, "SGLang's resolved kv_cache_dtype is not the name of a dtype")
    needed = KV_RESOLVED_ARGUMENTS.get(label)
    if needed is not None and resolved != needed:
        detail = f"the label {label!r} stands for a KV cache that SGLang builds for the argument {needed!r} only"
        return _row(rule, _FAIL, sent, resolved, detail)
    if resolved != sent:
        detail = "SGLang resolved another argument than the cell was sent with; the stored dtype decides"
        return _row(rule, _ADJUSTED, sent, resolved, detail)
    return _row(rule, _PASS, sent, resolved)


def kv_stored_dtype_check(label: Any, resolved: Any) -> dict[str, Any]:
    """The dtype of the engine's KV pool against the cell's KV-cache label.

    ``label`` is ``engine.kv_cache_dtype`` of the request and ``resolved`` the text of the torch dtype that
    every scheduler process stored. The label must have an entry in ``KV_STORED_DTYPES`` and the dtype must be
    one of that entry: the rows of the cell are published under the label.
    """
    rule = "kv_cache.stored_dtype"
    allowed = KV_STORED_DTYPES.get(label) if isinstance(label, str) else None
    if allowed is None:
        return _row(rule, _FAIL, label, resolved, f"no rule says which stored dtype the label {label!r} stands for")
    if not isinstance(resolved, str) or resolved not in allowed:
        stands_for = " or ".join(repr(name) for name in allowed)
        return _row(rule, _FAIL, label, resolved, f"the label {label!r} stands for the stored dtype {stands_for}")
    return _row(rule, _PASS, label, resolved)


def prefix_cache_check(requested: Any, resolved: Any) -> dict[str, Any]:
    """Whether SGLang's prefix cache is on, against ``engine.prefix_cache`` of the request.

    Before the engine is built ``resolved`` comes from SGLang's resolved arguments, and after it from the
    recorder headers: SGLang can switch the cache off for a model when it builds the scheduler.
    """
    rule = "kv_cache.prefix_cache"
    if type(resolved) is bool and resolved == requested:
        return _row(rule, _PASS, requested, resolved)
    if resolved is False:
        # The sentence of the launcher's start-up check (sglbench_launcher.py ``_RESOLVED_CHECKS``).
        detail = "the radix cache is off (disable_radix_cache=true); SGLang may have disabled it for this model"
        return _row(rule, _FAIL, requested, resolved, detail)
    return _row(rule, _FAIL, requested, resolved, "the state of SGLang's radix cache differs from the request")


def limit_checks(requested: Any, resolved: Any, native_limits: Any = None) -> list[dict[str, Any]]:
    """The limits one rank reported against the limits the request sets. A limit the request leaves null has no row.

    ``requested`` is ``engine.limits`` of the request, ``resolved`` the ``limits`` block of the result's
    ``engine`` block and ``native_limits`` the limits record under SGLang's own names (``engine.native.limits``).
    Every value is the value of one attention-DP rank. The two resolved blocks are given whole and together,
    after the engine is built: a key that ``resolved`` lacks is held like a null value, and so is the token
    budget without ``native_limits``, so a part of the limits gives failing rows.

    - ``context_length``: equal.
    - ``max_num_seqs``: the rank's running requests may be fewer than requested, never more. SGLang lowers an
      explicit cap to what the KV pool allows; the run then goes on with a shorter decode batch axis and the
      row has the verdict ``adjusted``.
    - ``max_num_batched_tokens``: two rows, because SGLang has two budgets for the new tokens of a step and
      the cell sets both to the one value. ``limits.max_num_batched_tokens`` holds the chunk size of the rank
      (null when chunking is off, which then fails) and ``limits.prefill_token_budget`` holds SGLang's
      ``max_prefill_tokens``.
    """
    requested = _mapping(requested, "requested limits")
    resolved = _mapping(resolved, "resolved limits")
    rows = []
    context = requested.get("context_length")
    if context is not None:
        rows.append(_equal_limit("limits.context_length", context, resolved.get("context_length")))
    seqs = requested.get("max_num_seqs")
    if seqs is not None:
        rule, found = "limits.max_num_seqs", resolved.get("max_num_seqs")
        if not _is_size(found) or found > seqs:
            rows.append(_row(rule, _FAIL, seqs, found, "a rank must run at most the requested number of requests"))
        elif found < seqs:
            detail = "SGLang lowered the cap of running requests; the decode batch axis ends at the lower cap"
            rows.append(_row(rule, _ADJUSTED, seqs, found, detail))
        else:
            rows.append(_row(rule, _PASS, seqs, found))
    tokens = requested.get("max_num_batched_tokens")
    if tokens is not None:
        rows.append(_equal_limit("limits.max_num_batched_tokens", tokens, resolved.get("max_num_batched_tokens")))
        budget = native_limits.get("max_prefill_tokens") if isinstance(native_limits, Mapping) else None
        rows.append(_equal_limit("limits.prefill_token_budget", tokens, budget))
    return rows


def _equal_limit(rule: str, requested: int, resolved: Any) -> dict[str, Any]:
    if type(resolved) is int and resolved == requested:
        return _row(rule, _PASS, requested, resolved)
    return _row(rule, _FAIL, requested, resolved, "the value of a rank must equal the requested one")


# The keys of ``engine.native`` that hold the sizes SGLang resolved.
_NATIVE_SIZE_KEYS = ("tp_size", "attn_dp_size", "moe")


def fact_checks(request: Any, engine: Any) -> list[dict[str, Any]]:
    """Hold what SGLang resolved against what the request asks for: the rows of ``checks[]``.

    ``request`` is a request document, with or without its defaults, and ``engine`` the ``engine`` block of a
    result as far as it is known. A rule gives its row when the key of its resolved value is in the block, so
    a block that is being filled must leave out what is not known yet; a key that is there with null is held
    like any other value. Read from the block:

    - ``version``: ``release_check``;
    - ``native.tp_size``, ``native.attn_dp_size`` and ``native.moe``, the row as soon as one of them is
      there: ``layout_check``;
    - ``model.has_expert_layers``: ``expert_layers_check``;
    - ``kv_cache.argument``, ``kv_cache.prefix_cache`` and ``kv_cache.stored_dtype``: the three KV rules;
    - ``limits``, with ``native.limits``: ``limit_checks``. The two are given whole and together, after the
      engine is built, and are left out before: a ``limits`` block with a part of its keys, or one without
      ``native.limits`` beside it, gives failing rows.

    The neutral integers of ``layout`` are not read here. The shared validator holds them against the layout
    of the request (``selfbench_contract.validate_result``), and ``neutral_layout`` gives them from SGLang's
    sizes. A row with the verdict ``fail`` ends the run before its first point.
    """
    request = contract.read_request(request)
    engine = _mapping(engine, "engine")
    target, asked = request["target"], request["engine"]
    expert_layers = target["model"]["has_expert_layers"]
    label = asked["kv_cache_dtype"]
    rows = []
    if "version" in engine:
        rows.append(release_check(target["backend_version"], engine["version"]))
    native = engine.get("native")
    if isinstance(native, Mapping) and any(key in native for key in _NATIVE_SIZE_KEYS):
        rows.append(layout_check(target["layout"], native, expert_layers))
    model = engine.get("model")
    if isinstance(model, Mapping) and "has_expert_layers" in model:
        rows.append(expert_layers_check(expert_layers, model["has_expert_layers"]))
    kv_cache = engine.get("kv_cache")
    if isinstance(kv_cache, Mapping):
        if "argument" in kv_cache:
            rows.append(kv_argument_check(label, kv_cache["argument"]))
        if "prefix_cache" in kv_cache:
            rows.append(prefix_cache_check(asked["prefix_cache"], kv_cache["prefix_cache"]))
        if "stored_dtype" in kv_cache:
            rows.append(kv_stored_dtype_check(label, kv_cache["stored_dtype"]))
    limits = engine.get("limits")
    if isinstance(limits, Mapping):
        native_limits = native.get("limits") if isinstance(native, Mapping) else None
        rows.extend(limit_checks(asked["limits"], limits, native_limits))
    return rows


def _resolved_size(value: Any, name: str) -> int:
    if not _is_size(value):
        raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")
    return value


def _tp_size_divided(tp_size: int, parts: int, name: str) -> int:
    if tp_size % parts:
        raise ValueError(f"tp_size {tp_size} is not a multiple of {name} {parts}")
    return tp_size // parts


def neutral_layout(native: Any, has_expert_layers: bool) -> dict[str, int]:
    """The six sizes of ``engine.layout``, in the terms of a request's layout, from the sizes SGLang resolved.

    ``native`` holds SGLang's sizes under the keys of ``engine.native``: ``tp_size``, ``attn_dp_size`` and
    ``moe``. ``has_expert_layers`` is ``target.model.has_expert_layers`` of the request, because a cell is
    laid out as the kind of model its request names:

    - ``dp`` is ``attn_dp_size``, and ``tp`` is ``tp_size`` divided by it: SGLang's ``tp_size`` counts the
      scheduler processes of all attention-DP ranks together;
    - ``pp`` and ``cp`` are 1. The launcher refuses another pipeline or context-parallel size before the
      engine is built (sglbench_launcher.py ``_RESOLVED_CHECKS``);
    - for a model with expert layers ``moe_ep`` is ``moe.ep_size``, and 1 when ``moe`` is null, and ``moe_tp``
      is ``tp_size`` divided by that expert-parallel size;
    - for a model without, ``moe_tp`` and ``moe_ep`` are 1 and ``moe`` is not read.

    For the cells the planner admits these are the sizes of the request's layout, which is what the shared
    validator holds ``engine.layout`` to. Raises ``ValueError`` for a size that is not a whole number of at
    least 1 and for a division that leaves a remainder.
    """
    sizes = _mapping(native, "native")
    tp_size = _resolved_size(sizes.get("tp_size"), "tp_size")
    attn_dp_size = _resolved_size(sizes.get("attn_dp_size"), "attn_dp_size")
    layout = {"tp": _tp_size_divided(tp_size, attn_dp_size, "attn_dp_size"), "pp": 1, "dp": attn_dp_size, "cp": 1}
    if not has_expert_layers:
        return layout | {"moe_tp": 1, "moe_ep": 1}
    moe = sizes.get("moe")
    ep_size = 1 if moe is None else _resolved_size(_mapping(moe, "moe").get("ep_size"), "moe.ep_size")
    return layout | {"moe_tp": _tp_size_divided(tp_size, ep_size, "moe.ep_size"), "moe_ep": ep_size}


# The sentence of ``protocol_refusal`` for the result of a model with expert layers that did not send dataset
# text. The pod ends such a run with it, and the collector host refuses such a result with it
# (collector/fpm_forward/selfbench_host.py ``validate_collection``, through the contract validator). The key is
# ``content.source`` of the ``protocol`` block of a result. "{expected}" and "{found}" are the content word
# such a result must hold and the one it holds.
_NOT_DATASET_TEXT = (
    "native SGLang rank artifact of a MoE plan did not send dataset text: expected protocol.content.source "
    "{expected!r}, found {found!r}"
)


def protocol_refusal(request: Any, engine: Any, protocol: Any) -> str | None:
    """Why the ``protocol`` block of a result contradicts its request and its ``engine`` block, or None.

    ``request`` is a request document, with or without its defaults; ``engine`` and ``protocol`` are the two
    blocks of one result. One rule is held: a model with expert layers is measured with dataset text, because
    the routing of a token to its experts depends on the content. When ``target.model.has_expert_layers`` of
    the request or ``model.has_expert_layers`` of the ``engine`` block is true, ``content.source`` of the
    ``protocol`` block must be ``dataset_text``.

    The capability table refuses a request that asks such a model for seeded token ids. This rule holds what
    the run recorded, also for a request that leaves the content to the backend and for expert layers that
    only the pod found.
    """
    request = contract.read_request(request)
    model = _mapping(engine, "engine").get("model")
    found_by_pod = isinstance(model, Mapping) and model.get("has_expert_layers") is True
    if not (request["target"]["model"]["has_expert_layers"] or found_by_pod):
        return None
    content = _mapping(protocol, "protocol").get("content")
    source = content.get("source") if isinstance(content, Mapping) else None
    if source == contract.CONTENT_DATASET_TEXT:
        return None
    return _NOT_DATASET_TEXT.format(expected=contract.CONTENT_DATASET_TEXT, found=source)


def validate_native(native: Any) -> None:
    """Raise ``ValueError`` unless ``native`` has the shape of the ``engine.native`` block of an SGLang result.

    The block is open: it holds what the launcher records about the engine under SGLang's own names. Four keys
    are required, because the fact rules read them:

    - ``tp_size`` and ``attn_dp_size``: whole numbers of at least 1;
    - ``moe``: null, or a mapping whose ``ep_size`` is a whole number of at least 1;
    - ``limits``: null, or the limits record of one rank with exactly the keys of ``sglbench_grid.Limits``.
    """
    block = _mapping(native, "native")
    for key in (*_NATIVE_SIZE_KEYS, "limits"):
        if key not in block:
            raise ValueError(f"{key} is required")
    for key in ("tp_size", "attn_dp_size"):
        if not _is_size(block[key]):
            raise ValueError(f"{key} must be a whole number of at least 1, got {block[key]!r}")
    moe = block["moe"]
    if moe is not None and not (isinstance(moe, Mapping) and _is_size(moe.get("ep_size"))):
        raise ValueError("moe must be null or a mapping whose ep_size is a whole number of at least 1")
    if block["limits"] is not None:
        try:
            sglbench_grid.Limits.from_mapping(block["limits"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"limits: {error}") from error


# What a result states twice: a key of ``engine.limits`` or of ``engine.graphs``, under the name every backend
# uses, and the key of the limits record of a rank (``engine.native.limits``) that it restates. The fact rules
# hold the first against the request (``limit_checks``) and the grid is planned from the second
# (``grid_inputs``), so a result in which the two differ was held to one limit and measured the grid of another.
RESTATED_LIMITS = (
    ("limits", "max_num_batched_tokens", "chunked_prefill_size"),
    ("limits", "max_num_seqs", "max_running_requests"),
    ("limits", "max_kv_tokens", "max_total_num_tokens"),
    ("limits", "kv_block_tokens", "page_size"),
    ("graphs", "decode_batch_sizes", "decode_graph_sizes"),
    ("graphs", "prefill_token_sizes", "prefill_graph_sizes"),
)


def restated_limits(native_limits: Any) -> dict[str, dict[str, Any]]:
    """The keys of ``engine.limits`` and of ``engine.graphs`` that restate the limits record of a rank.

    ``native_limits`` is the record under SGLang's own names (``engine.native.limits``). The driver writes the
    two blocks of a result from it and the host holds them to it (sglang_backend.py ``validate_evidence``), both
    by ``RESTATED_LIMITS``. The other keys of the two blocks restate nothing of the record: the context length
    is read from the engine by itself, and the scope and the resolution are words. Two keys of the record
    have no other name in a result: ``max_prefill_tokens``, which ``limit_checks`` holds to the token budget
    of the request, and ``max_req_input_len``, which the host holds to be below the context length.
    """
    record = _mapping(native_limits, "native limits")
    restated: dict[str, dict[str, Any]] = {"limits": {}, "graphs": {}}
    for block, name, native_name in RESTATED_LIMITS:
        if native_name not in record:
            raise ValueError(f"native limits: {native_name} is required")
        restated[block][name] = record[native_name]
    return restated


# ---------------------------------------------------------------------------------------------------------------
# Engine variables
# ---------------------------------------------------------------------------------------------------------------


def _variable_refusal(variable: Mapping[str, Any], value: Any, several_ranks: bool) -> str | None:
    """The refusal of one value of one row of ``ENGINE_VARIABLES``, or None for a value that changes nothing."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"the value of {variable['name']} must be text, got {type(value).__name__}")
    if variable["ranks"] == (RANKS_ONE if several_ranks else RANKS_SEVERAL):
        return None
    if variable["reads"] == READS_INTEGER:
        try:
            read: Any = int(value)
        except ValueError:
            return None
        low, high = variable.get("harmful_from"), variable.get("harmful_to")
        if (
            read in variable.get("harmless", ())
            or (low is not None and read < low)
            or (high is not None and read > high)
        ):
            return None
    elif value.lower() in _TRUE_WORDS[variable["reads"]]:
        read = value
    else:
        return None
    return variable["message"].format(name=variable["name"], value=read)


def _rank_count(ranks: Any) -> int:
    """The number of attention-DP ranks of a run: a whole number of at least 1."""
    if not _is_size(ranks):
        raise ValueError(f"ranks must be a whole number of at least 1, got {ranks!r}")
    return ranks


def engine_variable_refusal(name: str, value: Any, ranks: int) -> str | None:
    """Why the value of one variable of ``MEASUREMENT_ENV`` would change a run of ``ranks`` ranks, or None.

    ``value`` is the text of the variable in the live environment, or None when it is not set. A name that is
    not one of ``MEASUREMENT_ENV`` raises ``ValueError``: no rule was written for it. So does a value that is
    not text, and a number of ranks that is not a whole number of at least 1.
    """
    _rank_count(ranks)
    for variable in ENGINE_VARIABLES:
        if variable["name"] == name:
            return _variable_refusal(variable, value, ranks > 1)
    raise ValueError(f"{name!r} is not a variable of {MEASUREMENT_ENV}")


def engine_variable_checks(environment: Any, declared: Any, ranks: int) -> dict[str, Any]:
    """Hold the live environment against ``ENGINE_VARIABLES``.

    environment
        A mapping of name to value: the variables of the process as they stand. It must be read after SGLang
        was imported, because the import rewrites a variable under the ``SGL_`` prefix to its ``SGLANG_`` name,
        and again after SGLang resolved its arguments, because resolution can set one of the variables. A
        variable that is still named with the ``SGL_`` prefix alone is not looked at here.
    declared
        ``engine.environment`` of the request.
    ranks
        The number of attention-DP ranks of the run: a whole number of at least 1. Any other value raises
        ``ValueError``, also when no variable is set or declared.

    Returns ``{"checks": rows, "reason": word or None, "messages": texts}``. ``checks`` holds one row of
    ``checks[]`` for every variable of ``MEASUREMENT_ENV`` that is set or declared, named
    ``environment.<variable>``, with the declared value as the requested one and the live value as the resolved
    one, each null when there is none. A value that changes a run gives the verdict ``fail`` and its text in
    ``messages``, whether the request declares the variable or not; ``reason`` is then
    ``undeclared_engine_environment`` and the run must end before the engine is built. Every other value
    passes: it changes nothing, or it is the one the pod sets from the request before the build.
    """
    _rank_count(ranks)
    environment = _mapping(environment, "environment")
    declared = _mapping(declared, "declared")
    rows, messages = [], []
    for variable in ENGINE_VARIABLES:
        name = variable["name"]
        if name not in environment and name not in declared:
            continue
        value = environment.get(name)
        refusal = engine_variable_refusal(name, value, ranks)
        rows.append(
            _row(f"environment.{name}", _PASS if refusal is None else _FAIL, declared.get(name), value, refusal)
        )
        if refusal is not None:
            messages.append(refusal)
    reason = contract.REASON_UNDECLARED_ENVIRONMENT if messages else None
    return {"checks": rows, "reason": reason, "messages": messages}


def engine_environment(environment: Any, declared: Any) -> dict[str, Any]:
    """The ``environment.engine`` block of a result, from the variables of the pod.

    ``environment`` maps name to value, as the pod inherited them, and ``declared`` is ``engine.environment`` of
    the request. A variable of ``MEASUREMENT_ENV`` or of ``declared`` is recorded as ``{"value": text}``. Every
    other variable under ``ENVIRONMENT_PREFIXES`` is recorded as ``{"sha256": digest of its value}``: its value
    can be a private input of the pod, and a result file is kept as it is written.
    """
    return contract.environment_record(environment, declared, MEASUREMENT_ENV, ENVIRONMENT_PREFIXES)["engine"]


# ---------------------------------------------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------------------------------------------

# The keys of the inputs of ``grid``. The caps are the six of ``CAP_FIELDS``, which stands with the capability
# rules of the caps.
GRID_INPUT_KEYS = ("phases", "source", "limits", "caps", "manifest")

# The detail of the ``excluded[]`` entry for what the KV pool takes from the prefill block. The entries of the
# axis ends carry a reason word of ``sglbench_grid`` there.
DETAIL_POOL_CUT = "kv_pool_cut"
# The reason words of ``sglbench_grid`` that are rules of the shape of a point and never end an axis.
_SHAPE_REASONS = (
    sglbench_grid.REASON_INVALID_SHAPE,
    sglbench_grid.REASON_CACHED_NOT_PAGE_ALIGNED,
    sglbench_grid.REASON_CONTEXT_BELOW_MINIMUM,
)
_MODES = {
    (sglbench_grid.PREFILL,): sglbench_grid.PREFILL,
    (sglbench_grid.DECODE,): sglbench_grid.DECODE,
    (sglbench_grid.PREFILL, sglbench_grid.DECODE): sglbench_grid.AGG,
}


def grid_inputs(request: Any, limits: Any, manifest: Any = None) -> dict[str, Any]:
    """The inputs of ``grid`` for a request.

    ``limits`` is the limits record every rank reported, with the keys of ``sglbench_grid.Limits``.
    ``manifest`` is the parsed points file (``sglbench_grid.parse_points_manifest``) of a request whose points
    come from a file, and None for the generated grid.
    """
    workload = contract.read_request(request)["workload"]
    return {
        "phases": list(workload["phases"]),
        "source": workload["points"]["source"],
        "limits": limits,
        "caps": dict(workload["points"]["caps"]),
        "manifest": manifest,
    }


def grid(inputs: Any) -> dict[str, Any]:
    """Plan the points of a run: a pure function of ``inputs``.

    inputs
        ``phases``    the phases of the run, as ``workload.phases`` of a request
        ``source``    ``generated`` or ``manifest``
        ``limits``    what one rank admits, under SGLang's names: the eight keys of ``sglbench_grid.Limits``,
                      the two lists of captured graph sizes among them
        ``caps``      the six caps of ``CAP_FIELDS``, under the names of a request
        ``manifest``  the parsed points file for the source ``manifest``, else null

    Returns ``points``, the point dicts in the order of the run, and the keys of a result's ``grid`` block:
    ``digest``, ``source``, ``rules`` (``RULES_NAME`` and ``RULES_VERSION``), ``inputs`` (as given, with the
    graph sizes sorted and the manifest as lists, so that the function can be run on it again),
    ``expected_points``, ``missing_phases`` and ``excluded``. Points and digest are those of
    ``sglbench_grid.build_grid``; a manifest point that does not fit raises ``ValueError`` there. A limit or a
    cap that the grid module refuses, for its type or for its value, raises ``ValueError`` that starts with
    ``limits`` or with the cap under its name in a request (``caps.<name>``), in front of that module's text.

    ``excluded`` says where the generated grid ends at a limit of the engine. The grid never tests a point and
    leaves it out: every axis is built up to the largest value that fits. So an entry counts axis ends. For
    each axis whose largest fitting value is planned, the next value of the axis is the first that did not
    fit, and the rule that refuses it is the rule that ended the axis. The axes: for prefill, the new tokens
    of one request, the batch size for each planned count of new tokens, and the cached tokens for each
    planned pair of the two; for decode, the batch size, and the context for each planned batch size. An
    axis that a cap ended below its largest fitting value has no end here. Every axis and every bound is in
    the grid's own terms, per request.

    There is one entry per phase and rule, ``{"phase", "reason": "above_engine_limit", "detail": the reason
    word of sglbench_grid, "count": the number of axis ends, "bounds": {axis: [lowest, highest]}}``, where the
    bounds are the lowest and the highest first value that did not fit, for each axis the rule ended. A prefill
    block of which the KV pool left out or shortened at least one pair of new tokens and batch size has one
    more entry, with the detail ``DETAIL_POOL_CUT``, the number of those pairs as its count, and the record of
    ``sglbench_grid.prefill_pool_cut`` as its bounds. A pool that takes no pair has no such entry, also when
    the grid module gives a record for it because the pool sets the input limit. The three rules of the shape
    of a point end no axis and have no entry. A grid from a manifest has no entry: a point of it that does not
    fit is refused.
    """
    inputs = _mapping(inputs, "inputs")
    if set(inputs) != set(GRID_INPUT_KEYS):
        raise ValueError(f"inputs must have exactly the keys {list(GRID_INPUT_KEYS)}, got {sorted(inputs)}")
    phases = list(inputs["phases"]) if isinstance(inputs["phases"], list | tuple) else None
    mode = _MODES.get(tuple(phases)) if phases is not None and all(isinstance(phase, str) for phase in phases) else None
    if mode is None:
        raise ValueError(f'phases must be ["prefill"], ["decode"] or ["prefill", "decode"], got {inputs["phases"]!r}')
    source, manifest = inputs["source"], inputs["manifest"]
    if source not in contract.POINTS_SOURCES:
        raise ValueError(f"source must be one of {contract.POINTS_SOURCES}, got {source!r}")
    if (source == contract.POINTS_MANIFEST) != (manifest is not None):
        raise ValueError("a manifest is given exactly when the source is 'manifest'")
    limits_given = _mapping(inputs["limits"], "limits")
    try:
        limits = sglbench_grid.Limits.from_mapping(limits_given)
    except (TypeError, ValueError) as error:
        raise ValueError(f"limits: {error}") from error
    caps_given = _mapping(inputs["caps"], "caps")
    if set(caps_given) != set(CAP_FIELDS):
        raise ValueError(f"caps must have exactly the keys {list(CAP_FIELDS)}, got {sorted(caps_given)}")
    caps = _sample_caps(caps_given)

    built = sglbench_grid.build_grid(mode, limits, caps, manifest)
    if manifest is None:
        excluded = _excluded(phases, limits, caps, built.points)
    else:
        excluded = []
        manifest = {
            "schema_version": manifest["schema_version"],
            **{
                phase: [list(entry) for entry in manifest[phase]]
                for phase in (sglbench_grid.PREFILL, sglbench_grid.DECODE)
            },
        }
    points = built.point_dicts()
    return {
        "points": points,
        "digest": built.digest,
        "source": built.source,
        "rules": {"name": RULES_NAME, "version": RULES_VERSION},
        "inputs": {
            "phases": phases,
            "source": source,
            "limits": limits.as_dict(),
            "caps": {name: caps_given[name] for name in CAP_FIELDS},
            "manifest": manifest,
        },
        "expected_points": len(points),
        "missing_phases": list(built.missing_phases),
        "excluded": excluded,
    }


def _sample_caps(given: Mapping[str, Any]) -> Any:
    """The caps record of ``sglbench_grid`` from the six caps of a request.

    The bounds of a cap have one home, the record itself, which names its own fields. No bound joins two
    caps, so each cap is given to the record alone, and what the record raises for it becomes a ``ValueError``
    with the cap's name in a request in front.
    """
    fields = {}
    for name, field in CAP_FIELDS.items():
        try:
            sglbench_grid.SampleCaps(**{field: given[name]})
        except (TypeError, ValueError) as error:
            raise ValueError(f"caps.{name}: {error}") from error
        fields[field] = given[name]
    return sglbench_grid.SampleCaps(**fields)


def _axis_end(axis: str, value: int, reason: str | None) -> tuple[str, int, str]:
    """One axis end: the axis, the first value that did not fit and the rule that refused it."""
    if reason is None or reason in _SHAPE_REASONS:
        # The grid module proved that the largest value fits and the next one does not, with the reason
        # function used here, so this is a fault of the arithmetic and never a point to leave out.
        raise RuntimeError(
            f"the first value beyond the {axis} axis ({value}) has the reason {reason!r}; "
            "this is a bug in the grid arithmetic"
        )
    return axis, value, reason


def _prefill_axis_ends(limits: Any, points: Any) -> list[tuple[str, int, str]]:
    """The ends of the prefill axes of a generated grid. ``points`` are the planned points of the phase."""

    def reason(batch: int, new: int, cached: int) -> str | None:
        return sglbench_grid.prefill_unfit_reason(limits, batch, new, cached)

    # The axis of new tokens always holds its largest value. Without one, the first value did not fit.
    n_limit = sglbench_grid.largest_prefill_new_tokens(limits)
    first = 1 if n_limit is None else n_limit + 1
    ends = [_axis_end("new_tokens", first, reason(1, first, 0))]
    planned: dict[int, set[int]] = {}
    for point in points:
        planned.setdefault(point.new_tokens, set()).add(point.batch_size)
    unit = sglbench_grid.cached_unit(limits.page_size)
    for new in sorted(planned):
        # The batch axis keeps its first values, so its largest value is planned only when it is among them.
        b_max = sglbench_grid.largest_prefill_batch(limits, new)
        if b_max in planned[new]:
            ends.append(_axis_end("batch_size", b_max + 1, reason(b_max + 1, new, 0)))
        for batch in sorted(planned[new]):
            # The cached axis of a planned pair always holds its longest prefix.
            beyond = sglbench_grid.largest_prefill_cached(limits, batch, new) + unit
            ends.append(_axis_end("cached_tokens", beyond, reason(batch, new, beyond)))
    return ends


def _decode_axis_ends(limits: Any, points: Any) -> list[tuple[str, int, str]]:
    """The ends of the decode axes of a generated grid. ``points`` are the planned points of the phase."""

    def reason(batch: int, context: int) -> str | None:
        return sglbench_grid.decode_unfit_reason(limits, batch, context)

    lowest = sglbench_grid.MIN_DECODE_CONTEXT
    batches = sorted({point.batch_size for point in points})
    ends = []
    # A cap on the batch size can end the batch axis below the largest batch that fits.
    b_limit = sglbench_grid.largest_decode_batch(limits)
    if b_limit is None:
        ends.append(_axis_end("batch_size", 1, reason(1, lowest)))
    elif b_limit in batches:
        ends.append(_axis_end("batch_size", b_limit + 1, reason(b_limit + 1, lowest)))
    for batch in batches:
        # The context axis of a planned batch size always holds its longest context.
        beyond = sglbench_grid.largest_decode_context(limits, batch) + 1
        ends.append(_axis_end("context_tokens", beyond, reason(batch, beyond)))
    return ends


def _excluded(phases: list[str], limits: Any, caps: Any, points: Any) -> list[dict[str, Any]]:
    """The ``excluded[]`` entries of a generated grid, prefill before decode."""
    entries = []
    for phase in phases:
        planned = [point for point in points if point.phase == phase]
        prefill = phase == sglbench_grid.PREFILL
        ends = _prefill_axis_ends(limits, planned) if prefill else _decode_axis_ends(limits, planned)
        by_reason: dict[str, dict[str, Any]] = {}
        for axis, value, reason in ends:
            entry = by_reason.setdefault(
                reason,
                {
                    "phase": phase,
                    "reason": contract.EXCLUSION_ABOVE_ENGINE_LIMIT,
                    "detail": reason,
                    "count": 0,
                    "bounds": {},
                },
            )
            entry["count"] += 1
            low, high = entry["bounds"].get(axis, (value, value))
            entry["bounds"][axis] = [min(low, value), max(high, value)]
        entries.extend(by_reason.values())
        cut = sglbench_grid.prefill_pool_cut(limits, caps) if prefill else None
        # The grid module also gives a record for a pool that sets the input limit and takes no pair.
        pairs_cut = 0 if cut is None else cut.dropped_pairs + cut.shortened_pairs
        if pairs_cut:
            entries.append(
                {
                    "phase": phase,
                    "reason": contract.EXCLUSION_ABOVE_ENGINE_LIMIT,
                    "detail": DETAIL_POOL_CUT,
                    "count": pairs_cut,
                    "bounds": dataclasses.asdict(cut),
                }
            )
    return entries


# ---------------------------------------------------------------------------------------------------------------
# The numbers of a step
# ---------------------------------------------------------------------------------------------------------------

# What one measured point of each phase records. A prefill point is one extend batch and its one time is the
# value. A decode point is one run of six decode steps; the steps at the kept indices, counted from 0, are
# reduced to their upper median (``sglbench_artifact.DECODE_KEPT_STEP_INDICES`` says why these three).
STEP_NUMBERS = {
    contract.PHASE_PREFILL: {"raw_samples": 1, "kept_indices": [0], "method": contract.ESTIMATE_SINGLE_SAMPLE},
    contract.PHASE_DECODE: {
        "raw_samples": sglbench_artifact.DECODE_RAW_STEPS,
        "kept_indices": list(sglbench_artifact.DECODE_KEPT_STEP_INDICES),
        "method": contract.ESTIMATE_UPPER_MEDIAN,
    },
}


def step_numbers(phase: str) -> dict[str, Any]:
    """``{"raw_samples", "kept_indices", "method"}`` of one measured point of ``phase``. The numbers are fixed."""
    if phase not in STEP_NUMBERS:
        raise ValueError(f"phase must be one of {tuple(STEP_NUMBERS)}, got {phase!r}")
    return copy.deepcopy(STEP_NUMBERS[phase])


def step_estimate(phase: str, samples: Any) -> dict[str, Any]:
    """Reduce the samples of one point of ``phase`` to its value.

    ``samples`` are the times of the point in the order they were taken: one for prefill, the six decode steps
    for decode. Returns ``{"value", "method", "sample_indices", "spread"}``. The value is one of the samples,
    unchanged. The spread is the largest kept sample less the smallest, divided by the value, and null where
    one sample is kept, which is every prefill point.

    Every sample is checked before any is reduced, the ones that are not kept as well: each must be a float,
    finite and above zero, which is what ``sglbench_artifact`` requires of a wall time (``decode_wall_time``).
    Any other sample raises ``ValueError``, and so does another number of samples than the phase records.
    """
    numbers = step_numbers(phase)
    values = list(samples)
    if len(values) != numbers["raw_samples"]:
        raise ValueError(f"a {phase} point has exactly {numbers['raw_samples']} samples, got {len(values)}")
    for index, sample in enumerate(values):
        # A bool and an int are not times, although Python can compare them with one.
        if type(sample) is not float or not math.isfinite(sample) or sample <= 0:
            raise ValueError(f"samples[{index}] must be a float in seconds, finite and above zero, got {sample!r}")
    kept = [values[index] for index in numbers["kept_indices"]]
    value = contract.estimate_value(numbers["method"], kept)
    return {
        "value": value,
        "method": numbers["method"],
        "sample_indices": numbers["kept_indices"],
        "spread": contract.estimate_spread(kept, value),
    }


# ---------------------------------------------------------------------------------------------------------------
# The rules as the shared code asks for them
# ---------------------------------------------------------------------------------------------------------------


class SglangRules(contract.BackendRules):
    """SGLang's rules behind the names of ``selfbench_contract.BackendRules``. Each method is a function above."""

    backend = BACKEND
    name = RULES_NAME
    version = RULES_VERSION
    environment_prefixes = ENVIRONMENT_PREFIXES
    measurement_env = MEASUREMENT_ENV

    def capabilities(self, backend_version: str | None = None) -> dict[str, Any]:
        return capabilities()

    def fact_checks(self, request: dict[str, Any], engine: dict[str, Any]) -> list[dict[str, Any]]:
        return fact_checks(request, engine)

    def grid(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return grid(inputs)

    def engine_variable_refusal(self, name: str, value: str, facts: dict[str, Any]) -> str | None:
        return engine_variable_refusal(name, value, 2 if facts["multiple_ranks"] else 1)

    def step_numbers(self, phase: str, request: dict[str, Any]) -> dict[str, Any] | None:
        return step_numbers(phase)

    def validate_native(self, native: dict[str, Any]) -> None:
        validate_native(native)

    def protocol_refusal(self, request: dict[str, Any], engine: dict[str, Any], protocol: dict[str, Any]) -> str | None:
        return protocol_refusal(request, engine, protocol)


RULES = SglangRules()
