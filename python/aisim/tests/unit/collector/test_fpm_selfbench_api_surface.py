# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The names a backend of the self-benchmark is written against.

A backend is two objects. The collector host calls one (``selfbench_api.Backend``) and the launcher of the pod
calls the other (``runtime/selfbench_adapter.py`` ``EngineAdapter``, with the session it opens). Both are
written against the names of this file: the members of the protocols, the fields of the values that pass
between a backend and the shared code, the versions, the exit codes and the words of the contract, and the
names of the shared modules.

A backend that exists stops working when one of them is renamed, removed or given other parameters, and
nothing of the backend says so before it runs. Every such name is therefore typed in here, and a change of
the code that touches one fails here first. A name may be added to a shared module without a change of this
file. A member added to a protocol is a change of every backend, and it fails here.

Nothing is run: no engine, no request and no result.
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import inspect
import subprocess
import sys

import pytest
from collector.fpm_forward import (
    readiness,
    selfbench_api,
    selfbench_evidence,
    selfbench_host,
    selfbench_registry,
)
from collector.fpm_forward.runtime import (
    selfbench_adapter,
    selfbench_artifact,
    selfbench_content,
    selfbench_driver,
    selfbench_grid,
)
from collector.fpm_forward.runtime import selfbench_contract as contract

from .test_fpm_selfbench_contract import AISIM_ROOT

FPM_FORWARD = AISIM_ROOT / "collector/fpm_forward"
RUNTIME = FPM_FORWARD / "runtime"
TESTS = AISIM_ROOT / "tests/unit/collector"

# ---------------------------------------------------------------------------------------------------------------
# The protocols
# ---------------------------------------------------------------------------------------------------------------

# Each protocol: the attributes it holds, and its methods with the names of their parameters behind ``self``.
PROTOCOLS = {
    selfbench_api.Backend: (
        (
            "name",
            "distribution",
            "rules",
            "point_generation",
            "power_by_default",
            "power_measurement_policy",
            "eager_marker",
            "moe_pure_tp",
        ),
        {
            "capabilities": ("version",),
            "check_plan_inputs": (
                "options",
                "collector_config",
                "fpm_profile",
                "runtime_instrumentation",
                "runtime_launch",
                "runtime_configuration",
            ),
            "check_plan": ("backend_version", "capability", "execution", "topologies", "options"),
            "check_plan_entries": ("entries", "options", "capability", "smoke"),
            "read_collector_flags": ("cli_args",),
            "request_defaults": (),
            "request_facts": ("plan", "cell"),
            "read_cell_entries": ("entries", "plan", "cell", "collector_fields"),
            "entries_notice": ("cell", "channel", "names"),
            "sampling_facts": ("plan", "cell", "generated"),
            "check_deployment": ("plan", "cell", "generator_overrides"),
            "render": ("request", "infrastructure"),
            "validate_evidence": ("evidence", "cell", "plan"),
            "published_measurement": ("collection",),
            "check_campaign_reader": ("reader",),
            "execution_evidence_basis": ("plan",),
            "execution_evidence": ("plan", "cell", "raw_root", "collection", "evidence_version"),
            "measurement_evidence": ("cell", "raw_root", "collection", "evidence_version"),
            "compare_measurements": ("reference", "candidate", "point_key", "same_context"),
        },
    ),
    contract.BackendRules: (
        ("backend", "name", "version", "environment_prefixes", "measurement_env"),
        {
            "capabilities": ("backend_version",),
            "fact_checks": ("request", "engine"),
            "grid": ("inputs",),
            "engine_variable_refusal": ("name", "value", "facts"),
            "step_numbers": ("phase", "request"),
            "point_types": ("request",),
            "validate_native": ("native",),
            "protocol_refusal": ("request", "engine", "protocol"),
        },
    ),
    selfbench_adapter.EngineAdapter: (
        ("name", "title", "log_name", "usage", "rules", "producer"),
        {
            "request_problem": ("context",),
            "run_note": ("context",),
            "preflight": ("context",),
            "open": ("context",),
            "check_rows": ("measurements", "ranks", "failure"),
        },
    ),
    selfbench_adapter.EngineSession: (
        (),
        {
            "prepare": (),
            "read_facts": (),
            "engine": (),
            "plan_points": (),
            "note_plan": (),
            "settle_protocol": (),
            "protocol": (),
            "run": ("points", "sink", "stop"),
            "prepare_stop": (),
            "close": (),
        },
    ),
    selfbench_adapter.Sink: ((), {"begin": ("point",), "completed": ("measurement",), "skipped": ("skipped",)}),
    selfbench_adapter.Stop: ((), {"deadline_passed": ()}),
    selfbench_adapter.Stops: (("raised",), {"reclaim": ()}),
    selfbench_adapter.RunView: (("status", "reason", "failure"), {"add_diagnostic": ("entry",)}),
    selfbench_adapter.StepwiseEngine: (
        (),
        {"generate": ("prompts", "request_ids", "output_tokens"), "stop_requested": ()},
    ),
}


def _members(protocol: type) -> tuple[set[str], dict[str, tuple[str, ...]]]:
    """The attributes of ``protocol`` and its methods with their parameters, as the class itself holds them."""
    own = {name: member for name, member in vars(protocol).items() if not name.startswith("_")}
    methods = {
        name: tuple(inspect.signature(member).parameters)[1:]
        for name, member in own.items()
        if inspect.isfunction(member)
    }
    attributes = set(vars(protocol).get("__annotations__", {})) | set(own) - set(methods)
    return attributes, methods


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=lambda protocol: protocol.__name__)
def test_a_protocol_holds_the_members_a_backend_is_written_against(protocol):
    attributes, methods = PROTOCOLS[protocol]

    assert _members(protocol) == (set(attributes), methods)


def test_the_backend_of_the_host_holds_eight_attributes_and_nineteen_methods():
    attributes, methods = _members(selfbench_api.Backend)

    assert (len(attributes), len(methods)) == (8, 19)
    # A backend of the registry is one: the check of the protocol finds no member missing on it.
    assert all(isinstance(backend, selfbench_api.Backend) for backend in selfbench_registry.BACKENDS.values())


# ---------------------------------------------------------------------------------------------------------------
# The values between a backend and the shared code
# ---------------------------------------------------------------------------------------------------------------

VALUES = {
    selfbench_api.OperatorEntry: ("channel", "name", "value", "policy"),
    selfbench_api.EntryReading: ("request_values", "consumed", "ignored", "undecided"),
    selfbench_api.PointGeneration: ("owner", "point_admission", "precondition"),
    selfbench_api.Infrastructure: ("staging_dir", "layout", "executor", "power_required"),
    selfbench_api.Launch: (
        "spec",
        "staged_files",
        "preflight_command",
        "host_timeout_seconds",
        "request_text",
        "request_sha256",
        "engine_argv",
    ),
    selfbench_api.CellEvidence: (
        "rank_results",
        "request",
        "request_sha256",
        "engine_argv",
        "runtime_version",
        "plan_sha256",
        "attempt_id",
        "has_expert_layers",
        "points",
        "measures_power",
    ),
    selfbench_api.PublishedMeasurement: ("metric", "measurement_policy", "warmup_repeats", "measurement_repeats"),
}

RUN_CONTEXT = (
    "request",
    "document",
    "request_path",
    "request_sha256",
    "run_id",
    "engine_argv",
    "environ",
    "environment",
    "started_at",
    "started_at_utc",
    "clock",
    "sleep",
    "checks",
    "run",
    "say",
    "stops",
)


@pytest.mark.parametrize("value", VALUES, ids=lambda value: value.__name__)
def test_a_value_of_the_host_holds_its_fields_in_their_order(value):
    assert value._fields == VALUES[value]


def test_the_values_of_the_pod_hold_their_fields():
    assert tuple(field.name for field in dataclasses.fields(selfbench_adapter.RunContext)) == RUN_CONTEXT
    # What an adapter raises: a failure with its reason, and a stop.
    failure = inspect.signature(selfbench_adapter.Failure)
    assert tuple(failure.parameters) == ("reason", "detail", "engine_message", "no_point")
    assert failure.parameters["no_point"].kind is inspect.Parameter.KEYWORD_ONLY
    assert tuple(inspect.signature(selfbench_adapter.Stopped).parameters) == ("detail",)


def test_the_words_between_a_backend_and_the_host_are_these():
    words = {name for name in vars(selfbench_api) if name.isupper() and name != "TYPE_CHECKING"}

    # The channels an entry of an operator arrives by, the keys of a pod command, the readers of a campaign and
    # the switches of the adapters that run without a power window.
    assert words == {
        "REQUEST_FILENAME",
        "CHANNEL_EXTRA_ENV",
        "CHANNEL_POD_SPEC",
        "CHANNEL_COLLECTOR",
        "CHANNEL_POD_COMMAND",
        "POD_COMMAND_KEYS",
        "READER_REPEATABILITY",
        "READER_READINESS",
        "READER_ONBOARD",
        "ADAPTERS_WITHOUT_POWER",
    }
    assert selfbench_api.REQUEST_FILENAME == "request.json"
    assert selfbench_api.POD_COMMAND_KEYS == ("args", "command")
    readers = (selfbench_api.READER_REPEATABILITY, selfbench_api.READER_READINESS, selfbench_api.READER_ONBOARD)
    assert readers == ("repeatability", "readiness", "onboard")


# ---------------------------------------------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------------------------------------------

REQUEST_FIELDS = """
    run run.cell_id run.plan_sha256 run.attempt_id run.output_path run.time_budget_seconds
    run.stop_grace_seconds run.label
    target target.backend target.backend_version target.model target.model.path target.model.served_name
    target.model.revision target.model.has_expert_layers target.layout target.layout.tp target.layout.pp
    target.layout.dp target.layout.cp target.layout.moe_tp target.layout.moe_ep target.layout.nodes
    engine engine.limits engine.limits.max_num_batched_tokens engine.limits.max_num_seqs
    engine.limits.context_length engine.memory_fraction engine.kv_cache_dtype engine.environment
    engine.prefix_cache engine.graphs engine.graphs.policy engine.graphs.decode_batch_sizes
    engine.graphs.prefill_token_sizes engine.options
    workload workload.phases workload.points workload.points.source workload.points.caps
    workload.points.caps.prefill_new_token_samples workload.points.caps.prefill_cached_token_samples
    workload.points.caps.prefill_batch_size_samples workload.points.caps.decode_context_token_samples
    workload.points.caps.decode_batch_size_samples workload.points.caps.decode_max_batch_size
    workload.points.manifest workload.points.sha256 workload.imbalanced
    content content.source content.seed content.dataset content.dataset.uri content.dataset.sha256
    content.dataset.cache_dir
    state state.prefill_prefix state.decode_context
    measurement measurement.warmup_iterations measurement.decode_repeats measurement.power_window_seconds
    measurement.gc_policy measurement.clock measurement.point_timeout_seconds measurement.on_point_failure
    measurement.agreement measurement.agreement.tolerance measurement.agreement.max_repeats
"""


def test_the_request_and_the_result_carry_these_names_and_versions():
    assert (contract.REQUEST_SCHEMA, contract.REQUEST_SCHEMA_VERSION) == ("aisim.selfbench.request", 1)
    assert (contract.RESULT_SCHEMA, contract.RESULT_SCHEMA_VERSION) == ("aisim.selfbench.result", 4)


def test_a_request_holds_these_fields_in_this_order():
    assert tuple(REQUEST_FIELDS.split()) == contract.REQUEST_FIELDS


def test_a_run_ends_with_one_of_five_exit_codes():
    codes = {name: getattr(contract, name) for name in vars(contract) if name.startswith("EXIT_")}

    assert codes == {
        "EXIT_COMPLETE": 0,
        "EXIT_REJECTED": 64,
        "EXIT_FAILED": 65,
        "EXIT_TIME_BUDGET": 66,
        "EXIT_INTERNAL": 70,
    }
    # The code of a failed run by its reason: 64 for a run that ended before its first point.
    assert contract.RUN_REASON_EXIT_CODES == {
        "rejected": 64,
        "resolved_facts_mismatch": 64,
        "undeclared_engine_environment": 64,
        "engine_refused": 64,
        "engine_call_failed": 65,
        "dataset_unavailable": 65,
        "dataset_digest_mismatch": 65,
        "dataset_empty": 65,
        "tokenizer_unavailable": 65,
        "content_too_shallow": 65,
        "stopped": 65,
        "internal_error": 70,
    }
    assert set(contract.RUN_FAILURE_REASONS) == set(contract.RUN_REASON_EXIT_CODES)
    # The answers of the check a pod runs on its result files.
    checks = (contract.CHECK_ACCEPTED, contract.CHECK_RANK_PENDING, contract.CHECK_MERGED_PENDING)
    assert (*checks, contract.CHECK_INVALID) == (0, 10, 11, 20)


# The lists of words that a request, a result and a capability table are held to.
WORDS = {
    "ARTIFACT_TYPES": ("rank", "merged"),
    "STATUSES": ("complete", "partial", "failed"),
    "STOP_REASONS": ("timeout", "signal"),
    "POINT_FAILURE_REASONS": (
        "measured_batch_size_mismatch",
        "measured_prefill_tokens_mismatch",
        "measured_kv_read_mismatch",
        "measured_decode_context_mismatch",
        "no_step_record_before_deadline",
        "cached_state_validation_failed",
        "cached_state_unavailable",
        "samples_disagree",
    ),
    "GRID_EXCLUSION_REASONS": ("above_engine_limit", "state_preparation_unavailable", "not_supported_by_engine"),
    "PHASES": ("prefill", "decode"),
    "POINTS_SOURCES": ("generated", "manifest"),
    "CONTENT_SOURCES": ("auto", "seeded_token_ids", "dataset_text"),
    "STATE_REQUESTS": ("auto", "real", "synthetic"),
    "GRAPH_POLICIES": ("engine", "explicit", "disabled"),
    "GC_POLICIES": ("default", "freeze"),
    "CLOCKS": ("auto", "host", "gpu"),
    "ON_POINT_FAILURE": ("stop", "skip"),
    "POINT_STATES": ("real", "synthetic", "not_applicable"),
    "TIMING_METRICS": ("wall_time", "gpu_time"),
    "TIMING_STATUSES": ("complete", "unavailable", "invalid"),
    "LIMIT_SCOPES": ("identical", "common_minimum"),
    "GRAPH_RESOLUTIONS": ("configured", "resolved"),
    "RANK_ALIGNMENTS": ("barrier", "engine_blocker"),
    "CHECK_VERDICTS": ("pass", "adjusted", "fail"),
    "ESTIMATE_METHODS": ("single_sample", "upper_median"),
    "POWER_STATUSES": ("measured", "unavailable"),
    "POWER_KEYS": (
        "status",
        "unavailable_reason",
        "gpu_energy",
        "window_s",
        "window_iterations",
        "kv_drift_tokens",
        "step_wall_times_s",
    ),
    "SCHEDULED_REQUEST_KEYS": (
        "num_prefill_requests",
        "sum_prefill_tokens",
        "sum_prefill_kv_tokens",
        "num_decode_requests",
        "sum_decode_kv_tokens",
    ),
    "RULE_KEYS": (
        "values",
        "refused_values",
        "minimum",
        "maximum",
        "keys",
        "required_keys",
        "excludes",
        "when",
        "message",
    ),
    "CAPABILITY_FACTS": ("multiple_ranks", "multiple_nodes", "has_expert_layers", "power_window"),
}


@pytest.mark.parametrize("name", WORDS)
def test_a_list_of_words_of_the_contract_holds_these_words(name):
    assert getattr(contract, name) == WORDS[name]


def test_the_facts_of_a_cell_are_those_a_rule_of_a_table_may_ask_for():
    assert tuple(contract.capability_facts()) == contract.CAPABILITY_FACTS
    assert tuple(inspect.signature(contract.capability_facts).parameters) == (
        "ranks",
        "nodes",
        "has_expert_layers",
        "power_window",
    )
    # The separator of a reason that is a backend's own, and the stamps of a cached state.
    assert contract.BACKEND_REASON_SEPARATOR == ":"
    assert contract.REAL_STATE_STAMPS == {"prefill": "prefill_real_seed", "decode": "kvwarm_real_kv"}
    assert contract.SYNTHETIC_STATE_STAMPS == {"prefill": "prefill_fake_prefix", "decode": "kvwarm_fake_fallback"}


# ---------------------------------------------------------------------------------------------------------------
# The functions of the shared modules
# ---------------------------------------------------------------------------------------------------------------

# What the host calls on a cell of a backend and what a backend calls of the host, of the evidence module and of
# the registry, and the one function the launcher of a backend calls. Each with the names of its parameters.

SHARED_FUNCTIONS = {
    selfbench_host.request_values: ("plan", "cell", "generator_overrides", "smoke", "entries"),
    selfbench_host.build_request: ("plan", "cell", "values", "attempt_id"),
    selfbench_host.check_plan_entries: ("backend", "options", "capability", "generator_overrides", "environ", "smoke"),
    selfbench_host.operator_entries: ("backend", "plan", "cell", "generator_overrides", "smoke"),
    selfbench_host.write_cell_documents: ("folder", "launch"),
    selfbench_host.staged_files: ("launch", "folder"),
    selfbench_host.render_cell: (
        "plan",
        "cell",
        "out_dir",
        "request",
        "entries",
        "smoke",
        "resolve_environment",
        "system_spec",
        "worker_environment",
    ),
    selfbench_host.refusal: ("name", "values"),
    selfbench_host.require_results: ("cell", "cell_dir", "raw_root", "pods"),
    selfbench_host.timing_summary: ("cell", "raw_root"),
    selfbench_host.environment_summary: ("cell", "raw_root", "generator_overrides"),
    selfbench_host.hold_evidence: ("evidence", "cell"),
    selfbench_host.hold_grid: ("rules", "rank_results"),
    selfbench_host.validate_collection: (
        "backend",
        "cell",
        "raw_root",
        "expected_plan_sha256",
        "expected_attempt_id",
        "expected_moe",
        "expected_points",
        "expected_power",
    ),
    selfbench_evidence.rank_results: ("raw_root",),
    selfbench_evidence.evidence_basis: ("plan", "worker_statement", "cpu_statement"),
    selfbench_evidence.execution_evidence: ("plan", "raw_root", "collection", "worker_statement", "cpu_statement"),
    selfbench_evidence.measurement_evidence: ("raw_root", "collection", "evidence_version"),
    selfbench_evidence.compare_measurements: ("reference", "candidate", "point_key", "same_context"),
    readiness.cell_report: ("plan", "backend", "cell", "campaign", "entry", "statements"),
    readiness.assess_campaign: ("source_campaign_dir", "source_checkpoint_path"),
    selfbench_registry.selfbench_backend: ("name",),
    selfbench_registry.selfbench_backend_names: (),
    selfbench_driver.main: ("adapter", "argv"),
}


@pytest.mark.parametrize(
    "function", SHARED_FUNCTIONS, ids=lambda function: f"{function.__module__.rpartition('.')[2]}.{function.__name__}"
)
def test_a_shared_function_takes_these_parameters(function):
    assert tuple(inspect.signature(function).parameters) == SHARED_FUNCTIONS[function]


def test_the_registry_names_the_backends_with_a_self_benchmark():
    # A backend joins ``BACKENDS`` and leaves ``OUTSIDE_THE_CONTRACT``: the names stay those of the two lists.
    assert selfbench_registry.selfbench_backend_names() == ("sglang", "vllm")
    assert set(selfbench_registry.BACKENDS) | set(selfbench_registry.OUTSIDE_THE_CONTRACT) == {"sglang", "vllm"}
    assert selfbench_host.LAUNCH_FILENAME == "launch.json"
    assert selfbench_evidence.SOURCE_RESULT_RECORD == "result_record"


# ---------------------------------------------------------------------------------------------------------------
# The names of the shared modules
# ---------------------------------------------------------------------------------------------------------------

# The names that the backends take from each shared module. Each stays, under this name.
SHARED_NAMES = {
    selfbench_adapter: """
        EngineAdapter EngineSession Failure RunContext RunView Sink StepwiseEngine Stop Stopped Stops
    """,
    selfbench_api: """
        ADAPTERS_WITHOUT_POWER Backend CHANNEL_COLLECTOR CHANNEL_EXTRA_ENV CHANNEL_POD_COMMAND
        CHANNEL_POD_SPEC CellEvidence EntryReading Infrastructure Launch OperatorEntry POD_COMMAND_KEYS
        PointGeneration PublishedMeasurement READER_ONBOARD READER_READINESS READER_REPEATABILITY
        REQUEST_FILENAME
    """,
    selfbench_artifact: """
        build_merged_result build_rank_result merged_output_path rank_output_path require_json
        require_mapping require_sequence require_text validate_point write_results
    """,
    selfbench_content: """
        DatasetError FILE_PIECE_BYTES POOL_EXHAUSTED SlotSequence TextChain TextPool TokenStream
        check_chain_tokens check_token_range dataset_file load_dataset shown_dataset_uri stream_key
    """,
    contract: """
        AUTO BACKEND_REASON_SEPARATOR BackendRules CLOCK_GPU CLOCK_HOST CONTENT_DATASET_TEXT
        CONTENT_SEEDED_TOKEN_IDS DEFAULT_STOP_GRACE_SECONDS DETAIL_TIME_BUDGET_PASSED ESTIMATE_SINGLE_SAMPLE
        ESTIMATE_UPPER_MEDIAN EXCLUSION_ABOVE_ENGINE_LIMIT EXIT_COMPLETE EXIT_FAILED EXIT_INTERNAL
        EXIT_REJECTED EXIT_TIME_BUDGET GRAPHS_DISABLED GRAPHS_EXPLICIT LOWER_HEX_DIGITS METRIC_GPU_TIME
        METRIC_WALL_TIME PHASES PHASE_DECODE PHASE_PREFILL POINTS_GENERATED POINTS_MANIFEST POINTS_SOURCES
        POINT_FAILURE_SKIP POINT_FAILURE_STOP POWER_MEASURED POWER_UNAVAILABLE REAL_STATE_STAMPS
        REASON_BATCH_SIZE_MISMATCH REASON_CACHED_STATE_INVALID REASON_CONTENT_TOO_SHALLOW
        REASON_DATASET_DIGEST_MISMATCH REASON_DATASET_EMPTY REASON_DATASET_UNAVAILABLE
        REASON_DECODE_CONTEXT_MISMATCH REASON_ENGINE_CALL_FAILED REASON_ENGINE_REFUSED REASON_FACTS_MISMATCH
        REASON_INTERNAL REASON_NO_STEP_RECORD REASON_PREFILL_TOKENS_MISMATCH REASON_REJECTED REASON_STOPPED
        REASON_TOKENIZER_UNAVAILABLE REASON_UNDECLARED_ENVIRONMENT RESULT_SCHEMA_VERSION SHA256_HEX_DIGITS
        STATE_NOT_APPLICABLE STATE_REAL STATE_STAMPS STATE_SYNTHETIC STATUS_COMPLETE STATUS_FAILED
        STATUS_PARTIAL STOP_REASON_SIGNAL STOP_REASON_TIMEOUT SYNTHETIC_STATE_STAMPS TIMING_COMPLETE
        TIMING_METRICS TIMING_UNAVAILABLE VERDICT_ADJUSTED VERDICT_FAIL VERDICT_PASS capability_facts
        capability_refusal check_capabilities check_results environment_record estimate_spread estimate_value
        exit_code expected_scheduled_requests file_entry load_json load_request parse_request read_request
        request_facts request_refusals request_sha256 request_text resolved_arguments_path result_paths
        sha256_hex validate_merged validate_rank_set validate_result
    """,
    selfbench_driver: """
        ARGUMENT_SEPARATOR DIAGNOSTIC_BLOCKS_OMITTED ENV_HF_HOME ENV_TEMP_ROOT FINAL_WAIT_SECONDS
        REQUEST_FLAG Run SignalStops StopRequested described engine_call give_up_stderr input_files inside
        is_result_file main one_line same_file say utc_now
    """,
    selfbench_evidence: """
        compare_measurements evidence_basis execution_evidence measurement_evidence rank_results
    """,
    selfbench_grid: """
        DECODE PREFILL checked_manifest doubling graph_axis grid_digest limit_graph_axis limit_uniform
        parse_points_manifest
    """,
    selfbench_host: """
        LAUNCH_FILENAME build_request check_plan_entries environment_summary hold_evidence hold_grid
        operator_entries refusal render_cell request_values require_results staged_files timing_summary
        validate_collection write_cell_documents
    """,
    selfbench_registry: """
        BACKENDS OUTSIDE_THE_CONTRACT selfbench_backend selfbench_backend_names
    """,
}

# The files of the backends: the host backend of the registry and its modules of the pod, and the stand-in of
# the tests, which is written against the same names.
BACKEND_FILES = (
    FPM_FORWARD / "sglang_backend.py",
    *sorted(RUNTIME.glob("sglbench_*.py")),
    TESTS / "selfbench_standin.py",
)


def _taken(source: str, modules: set[str]) -> dict[str, set[str]]:
    """The names that ``source`` takes from each module of ``modules``: imported from it, or read on it."""
    tree = ast.parse(source)
    held, taken = {}, collections.defaultdict(set)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                last = alias.name.rpartition(".")[2]
                if last in modules:
                    held[alias.asname or last] = last
        elif isinstance(node, ast.ImportFrom):
            source_module = (node.module or "").rpartition(".")[2]
            for alias in node.names:
                if alias.name in modules:
                    held[alias.asname or alias.name] = alias.name
                elif source_module in modules:
                    taken[source_module].add(alias.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in held:
            taken[held[node.value.id]].add(node.attr)
    return taken


_TAKES = """\
import selfbench_driver as core
from . import selfbench_host
from .runtime import selfbench_contract as contract
from .selfbench_api import Launch, CellEvidence as Evidence
import json

def render(request):
    core.main(None, [])
    return selfbench_host.refusal("x"), contract.EXIT_FAILED, json.dumps(request), Launch, request.cell
"""


def test_every_name_a_backend_takes_from_a_shared_module_is_one_of_the_listed_names():
    names = {module.__name__.rpartition(".")[2]: set(listed.split()) for module, listed in SHARED_NAMES.items()}
    # The reader finds a name imported from a module and a name read on a module, under the name it is held by.
    assert _taken(_TAKES, set(names)) == {
        "selfbench_driver": {"main"},
        "selfbench_host": {"refusal"},
        "selfbench_contract": {"EXIT_FAILED"},
        "selfbench_api": {"Launch", "CellEvidence"},
    }

    # Each listed name is there.
    missing = {
        module.__name__: sorted(name for name in listed.split() if not hasattr(module, name))
        for module, listed in SHARED_NAMES.items()
    }
    assert missing == {module.__name__: [] for module in SHARED_NAMES}

    # No backend takes another name, and none takes a name that starts with an underscore.
    beside = {}
    for path in BACKEND_FILES:
        for module, taken in _taken(path.read_text(), set(names)).items():
            if taken - names[module]:
                beside[(path.name, module)] = sorted(taken - names[module])
    assert beside == {}
    assert not any(name.startswith("_") for listed in names.values() for name in listed)


# ---------------------------------------------------------------------------------------------------------------
# The shared modules of the pod
# ---------------------------------------------------------------------------------------------------------------

# The modules of ``runtime/`` that every backend shares, with the shared modules each imports.
POD_MODULES = {
    "selfbench_adapter": [],
    "selfbench_artifact": ["selfbench_contract"],
    "selfbench_content": ["selfbench_contract"],
    "selfbench_contract": [],
    "selfbench_driver": ["selfbench_adapter", "selfbench_artifact", "selfbench_content", "selfbench_contract"],
    "selfbench_grid": ["selfbench_contract"],
}


def test_the_shared_modules_of_the_pod_are_the_selfbench_files_of_the_runtime_folder():
    assert sorted(path.stem for path in RUNTIME.glob("selfbench_*.py")) == sorted(POD_MODULES)


def _engine_words(source: str, words: tuple[str, ...]) -> list[tuple[int, str]]:
    """The names and the texts of the code of ``source`` that hold one of ``words``, with their lines.

    A docstring and a comment are no code: they may say where a rule comes from.
    """
    tree = ast.parse(source)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            text = node.value
        elif isinstance(node, ast.Name):
            text = node.id
        elif isinstance(node, ast.Attribute):
            text = node.attr
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.alias):
            text = node.name
        elif isinstance(node, ast.arg):
            text = node.arg
        else:
            continue
        if any(word in text.lower() for word in words):
            found.append((node.lineno, text))
    return sorted(found)


_ENGINE_WORDS = '''\
"""A module that tells of vLLM in its docstring."""
import sglbench_rules
BACKEND = "sglang"  # and of SGLang in a comment

def as_vllm(plan):
    """What vLLM does."""
    return plan.backend == BACKEND, plan.sglang_version
'''


def test_no_shared_module_of_the_pod_names_an_engine_in_its_code():
    words = (*selfbench_registry.selfbench_backend_names(), "sglbench", "trtllm", "tensorrt")
    # The reader finds a module, a text, a function, an attribute and no docstring and no comment.
    found = _engine_words(_ENGINE_WORDS, words)
    assert found == [(2, "sglbench_rules"), (3, "sglang"), (5, "as_vllm"), (7, "sglang_version")]

    named = {module: _engine_words((RUNTIME / f"{module}.py").read_text(), words) for module in POD_MODULES}

    assert named == {module: [] for module in POD_MODULES}


def test_the_shared_modules_of_the_host_name_a_backend_of_the_registry_in_one_type_name_only():
    # The backends of the registry by name: the host asks the registry and compares no name. The one name
    # that holds such a word is the type of the points source of a plan, which is the collector's.
    words = tuple(selfbench_registry.BACKENDS)
    modules = ("selfbench_api", "selfbench_host", "selfbench_evidence", "readiness")

    named = {
        module: {text for _line, text in _engine_words((FPM_FORWARD / f"{module}.py").read_text(), words)}
        for module in modules
    }

    assert named == {
        "selfbench_api": {"SglangPointsSource"},
        "selfbench_host": {"SglangPointsSource"},
        "selfbench_evidence": set(),
        "readiness": set(),
    }


_LOADED = """
import sys
before = set(sys.modules)
sys.path.insert(0, {path!r})
import {module}
loaded = sorted(set(sys.modules) - before)
print("\\n".join(name for name in loaded if name.partition(".")[0] not in sys.stdlib_module_names))
"""


@pytest.mark.parametrize("module", POD_MODULES)
@pytest.mark.parametrize("flat", [True, False], ids=["flat, as in the pod", "package module, as on the host"])
def test_a_shared_module_of_the_pod_loads_with_the_standard_library_and_its_shared_siblings(module, flat):
    package = "collector.fpm_forward.runtime."
    path, name = (RUNTIME, module) if flat else (AISIM_ROOT, package + module)
    code = _LOADED.format(path=str(path), module=name)

    # -I and -S: no site-packages, no user folder and no variable of this process reach the interpreter.
    command = [sys.executable, "-I", "-S", "-B", "-c", code]
    done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)

    assert done.returncode == 0, done.stderr
    outside = done.stdout.split()
    expected = sorted([module, *POD_MODULES[module]])
    if flat:
        # The module and its shared siblings by their bare names: no module of a backend and no package.
        assert outside == expected
    else:
        # The parent packages load with it, and each sibling once, as a module of the package.
        assert all(loaded == "collector" or loaded.startswith("collector.") for loaded in outside)
        assert [loaded for loaded in outside if loaded.startswith(package)] == [package + each for each in expected]
