# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The options of an FPM collection that carry the names of the self-benchmark request, and what they set.

Five of them are a second spelling of an option the collector has under another name, their alias. Five set a
field of the request and nothing else: such a field stands in the options of a plan only where its option was
given, a plan of a backend outside the self-benchmark registry refuses it, and a backend of the registry holds
its value against its capability table.

No SGLang, no GPU and no cluster are involved. The vLLM and SGLang plans are those of ``test_fpm_sglang_host``:
a FAKE dense model and a FAKE model with expert layers, each given by its config file. The TRT-LLM plan is the
one of the pilot (``trtllm_plan.build_plan``): its pinned model, system and points with the bundled manifest.
"""

from __future__ import annotations

import argparse
import dataclasses
import json

import pytest
from collector.fpm_forward import cli, config, planner, trtllm_plan
from collector.fpm_forward.config import (
    SELFBENCH_PLAN_FIELDS,
    FPMCollectionOptions,
    reject_fpm_arguments_without_fpm,
)
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_rules as rules
from collector.fpm_forward.runtime_instrumentation import canonical_json, load_instrumentation
from collector.fpm_forward.runtime_memory import saved_plan_identity, validate_saved_plan
from collector.fpm_forward.selfbench_registry import BACKENDS, selfbench_backend

from .test_fpm_selfbench_contract import request_document
from .test_fpm_sglang_host import (
    DENSE_CONFIG,
    MODEL,
    VLLM_CELL_IDS,
    VLLM_PLAN_SHA256,
    _cli_argv,
    _moe_plan_inputs,
    _options,
    _plan_inputs,
)

pytestmark = pytest.mark.unit

# The hash of the SGLang plan of ``_plan_inputs`` under the fixture below, with options that set no field of
# the request. ``VLLM_PLAN_SHA256`` is the same for the vLLM plan of those inputs.
SGLANG_PLAN_SHA256 = "fbfc9f90a10a6a1c339cb2cf90ba985fcf9b1af5612877013adefee688782004"

# Each option that spells a setting a second time, and its alias: the option of the older name.
ALIAS_OF = {
    "--fpm-context-length": "--fpm-max-model-len",
    "--fpm-memory-fraction": "--fpm-gpu-memory-utilization",
    "--fpm-graph-sizes": "--fpm-cudagraph-capture-sizes",
    "--fpm-max-prefill-graph-size": "--fpm-max-prefill-cudagraph-size",
    "--fpm-graph-policy": "--fpm-prefill-cudagraph-policy",
}
# The options that set a field of the request and nothing else.
REQUEST_OPTIONS = (
    "--fpm-content",
    "--fpm-content-seed",
    "--fpm-state",
    "--fpm-time-budget",
    "--fpm-engine-option",
)
# The keys those options add to the options of a plan.
PLAN_KEYS = ("content", "state", "time_budget_seconds", "engine_options")
# Every request option with a value that the SGLang table accepts for the FAKE dense model.
ACCEPTED = (
    *("--fpm-content", "dataset_text", "--fpm-content-seed", "s1", "--fpm-state", "real"),
    *("--fpm-time-budget", "600", "--fpm-engine-option", "local_control_broadcast=false"),
)
# The text with which the SGLang table refuses a value of its one engine option, around the value as shown.
BROADCAST_REFUSAL = (
    "engine.options.sglang.local_control_broadcast = {shown} is not supported: only false, SGLang's default, is "
    "accepted for now, because a published row has no column for this mode and the cell id does not cover it, so "
    "rows measured with local control broadcast on would carry the same cell id and row labels as rows measured "
    "with it off, and because no cell with it on has been collected and validated through the collector (see DEP "
    "cells in the collector README)"
)


@pytest.fixture(autouse=True)
def _hermetic_plans(monkeypatch):
    """Plan without a git checkout and without a memory estimate, as ``test_fpm_sglang_host`` does."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)


def _dest(option: str) -> str:
    return option.removeprefix("--").replace("-", "_")


def _args(*argv: str) -> argparse.Namespace:
    """What the parser of ``python -m collector.fpm_forward`` reads from ``argv``, for two GPUs at most."""
    return cli._parser().parse_args(["--fpm-max-gpus", "2", *argv])


def _made(*argv: str) -> FPMCollectionOptions:
    """The options of the command line ``argv``."""
    return FPMCollectionOptions.from_args(_args(*argv))


def _refused(*argv: str) -> str:
    """The text with which ``FPMCollectionOptions.from_args`` refuses the command line ``argv``."""
    with pytest.raises(ValueError) as refused:
        _made(*argv)
    return str(refused.value)


def _sglang_options(*argv: str) -> FPMCollectionOptions:
    """The options of an SGLang command line: the engine's own graphs, which an SGLang plan must ask for."""
    return _made("--backend", "sglang", "--fpm-graph-policy", "engine", *argv)


def _plan(tmp_path, *argv: str, inputs_of=_plan_inputs, **inputs):
    """The SGLang plan of the command line ``argv`` for the FAKE dense model, or for ``inputs_of``."""
    return build_collection_plan(**inputs_of(tmp_path, options=_sglang_options(*argv), **inputs))


def _plan_refusal(tmp_path, *argv: str, **inputs) -> str:
    """The text with which ``build_collection_plan`` refuses the plan of ``_plan``."""
    with pytest.raises(ValueError) as refused:
        _plan(tmp_path, *argv, **inputs)
    return str(refused.value)


def _sglang_table() -> dict:
    return selfbench_backend("sglang").capabilities("0.5.23")


def _sglang_request(has_expert_layers: bool = False) -> dict:
    """A request for an SGLang cell that the table accepts."""
    document = request_document()
    document["target"].update(backend="sglang", backend_version="0.5.23")
    document["target"]["model"]["has_expert_layers"] = has_expert_layers
    document["engine"] = {"kv_cache_dtype": "bfloat16"}
    return document


def _request_refusals(document: dict) -> list[str]:
    return [refusal["message"] for refusal in contract.request_refusals(_sglang_table(), document)]


# ---------------------------------------------------------------------------------------------------------------
# The words of the options
# ---------------------------------------------------------------------------------------------------------------


def test_the_words_of_the_options_are_the_vocabularies_of_the_request():
    # config.py loads without the contract and writes the words out; they are the same words.
    assert sorted(config.GRAPH_POLICIES) == sorted(contract.GRAPH_POLICIES)
    assert sorted(config.CONTENT_SOURCES) == sorted(contract.CONTENT_SOURCES)
    assert sorted(config.STATE_REQUESTS) == sorted(contract.STATE_REQUESTS)


# ---------------------------------------------------------------------------------------------------------------
# The options that have an alias
# ---------------------------------------------------------------------------------------------------------------

# An option with a value, the same value as its alias takes it, another value of the alias, what else the
# command line needs for the setting, and the field of the options with what it holds.
_GRAPH_LIST = ("--fpm-worker-type", "decode", "--fpm-prefill-cudagraph-policy", "runtime")
ALIASED = [
    pytest.param("--fpm-context-length", ["4096"], ["4096"], ["2048"], (), ("vllm_max_model_len", 4096), id="tokens"),
    pytest.param("--fpm-context-length", ["auto"], ["-1"], ["4096"], (), ("vllm_max_model_len", -1), id="auto"),
    pytest.param(
        "--fpm-memory-fraction", ["0.9"], ["0.90"], ["0.8"], (), ("gpu_memory_utilization", 0.9), id="memory fraction"
    ),
    pytest.param(
        *("--fpm-graph-sizes", ["1", "2", "4"], ["1", "2", "4"], ["1", "2"], _GRAPH_LIST),
        ("cudagraph_capture_sizes", (1, 2, 4)),
        id="graph sizes",
    ),
    pytest.param(
        *("--fpm-max-prefill-graph-size", ["512"], ["512"], ["256"], ()),
        ("max_prefill_cudagraph_size", 512),
        id="largest prefill graph",
    ),
    pytest.param(
        *("--fpm-graph-policy", ["engine"], ["runtime"], ["explicit"], ()),
        ("prefill_cudagraph_policy", "runtime"),
        id="engine policy",
    ),
    pytest.param(
        *("--fpm-graph-policy", ["explicit"], ["explicit"], ["runtime"], ()),
        ("prefill_cudagraph_policy", "explicit"),
        id="explicit policy",
    ),
]


@pytest.mark.parametrize(("option", "value", "same", "other", "context", "held"), ALIASED)
def test_an_option_and_its_alias_give_the_same_options(option, value, same, other, context, held):
    alias = ALIAS_OF[option]
    field, stored = held

    with_the_alias = _made(*context, alias, *same)
    with_the_option = _made(*context, option, *value)

    assert getattr(with_the_option, field) == stored
    assert type(getattr(with_the_option, field)) is type(stored)
    # The whole options and their form in a plan, whichever of the two was typed, and with both.
    assert with_the_option == with_the_alias
    assert with_the_option.to_dict() == with_the_alias.to_dict()
    assert _made(*context, option, *value, alias, *same) == with_the_alias
    assert _made(*context, alias, *same, option, *value) == with_the_alias


@pytest.mark.parametrize(("option", "value", "same", "other", "context", "held"), ALIASED)
def test_an_option_and_its_alias_with_two_values_are_refused(option, value, same, other, context, held):
    alias = ALIAS_OF[option]

    both = f"{option} {' '.join(value)} and {alias} {' '.join(other)}"
    text = f"{both} give one setting two values; pass one of the two options"

    assert _refused(*context, option, *value, alias, *other) == text
    assert _refused(*context, alias, *other, option, *value) == text
    # The other value alone is one the alias takes.
    assert _made(*context, alias, *other) != _made(*context, alias, *same)


# A command line that from_args refuses, and the text: it names each option as it was typed.
REFUSED_VALUES = [
    (("--fpm-context-length", "0"), "--fpm-context-length must be a positive integer or auto, got '0'"),
    (("--fpm-context-length", "Auto"), "--fpm-context-length must be a positive integer or auto, got 'Auto'"),
    # -1 is the word of the alias for auto, and no value of this option.
    (("--fpm-context-length", "-1"), "--fpm-context-length must be a positive integer or auto, got '-1'"),
    (("--fpm-memory-fraction", "0"), "--fpm-memory-fraction must be finite and in (0, 1], got '0'"),
    (("--fpm-memory-fraction", "nan"), "--fpm-memory-fraction must be finite and in (0, 1], got 'nan'"),
    (("--fpm-memory-fraction", "most"), "--fpm-memory-fraction must be finite and in (0, 1], got 'most'"),
    ((*_GRAPH_LIST, "--fpm-graph-sizes", "1", "x"), "--fpm-graph-sizes must be a positive integer, got 'x'"),
    # The checks of the options themselves name a setting by its alias; the text names what was typed.
    ((*_GRAPH_LIST, "--fpm-graph-sizes", "2", "1"), "--fpm-graph-sizes must be sorted unique positive integers"),
    (("--fpm-max-prefill-graph-size", "0"), "--fpm-max-prefill-graph-size must be a positive integer, got '0'"),
    (
        ("--fpm-graph-policy", "engine", "--fpm-max-prefill-graph-size", "512"),
        "--fpm-graph-policy engine cannot use --fpm-max-prefill-graph-size",
    ),
    (
        ("--fpm-prefill-cudagraph-policy", "runtime", "--fpm-max-prefill-graph-size", "512"),
        "--fpm-prefill-cudagraph-policy runtime cannot use --fpm-max-prefill-graph-size",
    ),
    (
        ("--fpm-worker-type", "decode", "--fpm-graph-policy", "explicit", "--fpm-graph-sizes", "1", "2"),
        "generic CUDA graph captures require --fpm-graph-policy engine",
    ),
    # No option of the policy was typed, so the policy is named as the check of the options names it.
    (
        ("--fpm-worker-type", "decode", "--fpm-graph-sizes", "1", "2"),
        "generic CUDA graph captures require --fpm-prefill-cudagraph-policy runtime",
    ),
    (("--fpm-graph-sizes", "1", "2"), "CUDA graph settings require an explicit --fpm-worker-type"),
    # The time budget is a positive number of whole seconds.
    (("--fpm-time-budget", "0"), "--fpm-time-budget must be a positive integer of seconds, got '0'"),
    (("--fpm-time-budget", "ten"), "--fpm-time-budget must be a positive integer of seconds, got 'ten'"),
]


@pytest.mark.parametrize(("argv", "text"), REFUSED_VALUES, ids=[" ".join(argv) for argv, _text in REFUSED_VALUES])
def test_a_refusal_names_the_option_that_was_typed(argv, text):
    assert _refused(*argv) == text


def test_a_caller_may_give_an_option_the_value_its_alias_holds():
    def made(**values) -> FPMCollectionOptions:
        return FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=2, **values))

    assert made(fpm_context_length=4096) == made(fpm_max_model_len=4096)
    assert made(fpm_memory_fraction=0.9) == made(fpm_gpu_memory_utilization=0.9)
    assert made(fpm_memory_fraction=1) == made(fpm_gpu_memory_utilization=1)
    graphs = {"fpm_worker_type": "decode", "fpm_graph_policy": "engine"}
    assert made(fpm_graph_sizes=(1, 2), **graphs) == made(fpm_cudagraph_capture_sizes=[1, 2], **graphs)
    assert made(fpm_max_prefill_graph_size=512) == made(fpm_max_prefill_cudagraph_size=512)
    assert made(fpm_time_budget=600).time_budget_seconds == 600

    # What no command line can give is refused: no graph size at all, and the word of the alias for the policy.
    for values in ({"fpm_graph_sizes": []}, {"fpm_graph_policy": "runtime"}):
        option = "--" + next(iter(values)).replace("_", "-")
        with pytest.raises(ValueError, match=f"^{option} must be "):
            made(**values)


# ---------------------------------------------------------------------------------------------------------------
# The graph policy
# ---------------------------------------------------------------------------------------------------------------


def test_the_policy_disabled_is_a_run_without_graphs():
    disabled = _made("--fpm-graph-policy", "disabled")

    # The options hold it as --fpm-enforce-eager does, with the policy field at its default.
    assert (disabled.enforce_eager, disabled.prefill_cudagraph_policy) == (True, "explicit")
    assert disabled == _made("--fpm-enforce-eager")
    assert disabled == _made("--fpm-graph-policy", "disabled", "--fpm-enforce-eager")
    assert disabled.to_dict() == _made("--fpm-enforce-eager").to_dict()
    assert dataclasses.replace(disabled, enforce_eager=False) == _made()
    # The two other words leave it off, and --fpm-enforce-eager stands beside each of them.
    assert not _made("--fpm-graph-policy", "explicit").enforce_eager
    assert not _made("--fpm-graph-policy", "engine").enforce_eager
    assert _made("--fpm-graph-policy", "engine", "--fpm-enforce-eager") == _made(
        "--fpm-prefill-cudagraph-policy", "runtime", "--fpm-enforce-eager"
    )


def test_the_policy_disabled_is_refused_beside_the_alias_of_the_policy():
    assert _refused("--fpm-graph-policy", "disabled", "--fpm-prefill-cudagraph-policy", "runtime") == (
        "--fpm-graph-policy disabled cannot be combined with --fpm-prefill-cudagraph-policy runtime: a run "
        "without graphs has no prefill graph policy"
    )


# ---------------------------------------------------------------------------------------------------------------
# The options that set a field of the request
# ---------------------------------------------------------------------------------------------------------------


def test_the_request_options_set_their_fields_and_nothing_else():
    made = _made(*ACCEPTED)

    # What the planner and the backend read: the fields in the order of a request, with one word for both kinds
    # of cached state, and the options that set them.
    assert list(made.selfbench_request().items()) == [
        ("run.time_budget_seconds", 600),
        ("engine.options", {"local_control_broadcast": False}),
        ("content.source", "dataset_text"),
        ("content.seed", "s1"),
        ("state.prefill_prefix", "real"),
        ("state.decode_context", "real"),
    ]
    assert made.selfbench_flags() == (
        "--fpm-time-budget",
        "--fpm-engine-option",
        "--fpm-content",
        "--fpm-content-seed",
        "--fpm-state",
    )


# The VALUE of ``--fpm-engine-option KEY=VALUE`` and what the options hold for it.
ENGINE_OPTION_VALUES = [
    ("true", True),
    ("false", False),
    ("null", None),
    ("7", 7),
    ('"7"', "7"),
    # What is no JSON is the text itself.
    ("text", "text"),
]


@pytest.mark.parametrize(
    ("text", "value"), ENGINE_OPTION_VALUES, ids=[repr(text) for text, _value in ENGINE_OPTION_VALUES]
)
def test_the_value_of_an_engine_option_is_json_where_it_is_json_and_text_otherwise(text, value):
    made = _made("--fpm-engine-option", f"key={text}")

    assert made.engine_options == {"key": value}
    assert type(made.engine_options["key"]) is type(value)
    assert made.to_dict()["engine_options"] == {"key": value}


def test_engine_options_are_one_mapping_whatever_the_order_they_are_given_in():
    made = _made("--fpm-engine-option", "b=1", "--fpm-engine-option", "a=two")

    assert made.engine_options_json == '{"a":"two","b":1}'
    assert made == _made("--fpm-engine-option", "a=two", "--fpm-engine-option", "b=1")
    assert made != _made("--fpm-engine-option", "a=two")
    # A caller may give one entry as text, or a list of them.
    one = FPMCollectionOptions.from_args(argparse.Namespace(backend="vllm", fpm_max_gpus=2, fpm_engine_option="a=two"))
    assert one == _made("--fpm-engine-option", "a=two")


@pytest.mark.parametrize(
    ("entries", "text"),
    [
        (["key"], "--fpm-engine-option requires KEY=VALUE, got 'key'"),
        # Otherwise the last value would win silently.
        (["a=1", "a=1"], "--fpm-engine-option gives the key 'a' more than once"),
    ],
)
def test_an_engine_option_without_a_key_or_with_a_key_given_twice_is_refused(entries, text):
    assert _refused(*(argument for entry in entries for argument in ("--fpm-engine-option", entry))) == text


# The refusal of a VALUE that starts as JSON and opens more levels than a request holds for an engine option.
NESTED_DEEPER_THAN_A_REQUEST_HOLDS = (
    "--fpm-engine-option gives the key {key!r} a value that is nested deeper than 60 levels: a request holds the "
    "value of an engine option no deeper"
)
# The levels a request holds for the value of an engine option: its own, less the four above that value (the
# request, its engine block, the options of every backend, the options of one backend).
OPTION_LEVELS = contract.MAX_REQUEST_NESTING - 4


def _with_a_key_beside(value: str) -> FPMCollectionOptions:
    """The options from_args makes of the entries ``first=1`` and ``key=value``."""
    return FPMCollectionOptions.from_args(
        argparse.Namespace(fpm_max_gpus=2, fpm_engine_option=["first=1", f"key={value}"])
    )


def test_a_json_value_of_an_engine_option_is_taken_as_deep_as_a_request_holds_it_and_refused_beyond():
    def nested(depth: int) -> str:
        """A VALUE that is JSON at every depth of nesting: a list in lists."""
        return "[" * depth + "]" * depth

    assert OPTION_LEVELS == 60
    for depth in (1, OPTION_LEVELS):
        value = nested(depth)
        made = _with_a_key_beside(value)
        # What from_args returned is read back as the value that was given.
        assert made.engine_options_json == f'{{"first":1,"key":{value}}}'
        assert made.engine_options == {"first": 1, "key": json.loads(value)}
        assert contract.nesting(made.engine_options["key"]) == depth
        assert made.to_dict()["engine_options"] == made.selfbench_request()["engine.options"] == made.engine_options

    # One level more is refused, and so is a depth far beyond the one at which the parser of the interpreter
    # stops, with the same text and no RecursionError. The text names the key whose value is too deep, and not
    # the key beside it.
    for depth in (OPTION_LEVELS + 1, 100_000):
        with pytest.raises(ValueError) as refused:
            _with_a_key_beside(nested(depth))
        assert str(refused.value) == NESTED_DEEPER_THAN_A_REQUEST_HOLDS.format(key="key")


@pytest.mark.parametrize("option", [*ALIAS_OF, *REQUEST_OPTIONS])
def test_each_option_is_refused_when_the_fpm_op_is_not_selected(option):
    value = {"--fpm-graph-sizes": ["1"], "--fpm-engine-option": ["a=1"]}.get(option, "1")
    args = argparse.Namespace(ops=["gemm"], **{_dest(option): value})

    with pytest.raises(ValueError) as refused:
        reject_fpm_arguments_without_fpm(args)

    assert str(refused.value) == f"FPM-only arguments require --ops fpm_forward: {option}"
    reject_fpm_arguments_without_fpm(argparse.Namespace(ops=["gemm"], **{_dest(option): None}))
    reject_fpm_arguments_without_fpm(argparse.Namespace(ops=["fpm_forward"], **{_dest(option): value}))


def _trtllm_options(*argv: str) -> FPMCollectionOptions:
    """The options of the pilot's plan: its points and its power measurement, with ``argv`` beside them."""
    points = {"schema_version": 1, **{phase: [point] for phase, point in trtllm_plan.POINTS.items()}}
    return dataclasses.replace(
        _made("--backend", "trtllm", *argv),
        measure_power=True,
        benchmark_points_json=canonical_json(points),
        benchmark_points_sha256="grid",
    )


def _trtllm_plan(options: FPMCollectionOptions) -> trtllm_plan.TrtllmPlan:
    bundle = load_instrumentation(trtllm_plan.BUNDLED_MANIFEST, framework="trtllm")
    return trtllm_plan.build_plan(
        trtllm_plan.MODEL, trtllm_plan.SYSTEM, options, bundle, "revision", trtllm_plan.IMAGE_SHA256
    )


def _trtllm_refusal(options: FPMCollectionOptions) -> str:
    with pytest.raises(ValueError) as refused:
        _trtllm_plan(options)
    return str(refused.value)


def test_the_trtllm_plan_names_every_refused_option_once_in_the_order_of_their_names():
    # Every field of the request is set, and one more option the pilot pins; the two fields of the cached
    # state share one option.
    options = _trtllm_options(*ACCEPTED, "--fpm-tp-sizes", "1")
    assert all(getattr(options, name) is not None for name, _field, _option in SELFBENCH_PLAN_FIELDS)

    assert _trtllm_refusal(options) == (
        "TRT-LLM FPM pins these options; remove --fpm-content, --fpm-content-seed, --fpm-engine-option, "
        "--fpm-state, --fpm-time-budget, --fpm-tp-sizes"
    )


# ---------------------------------------------------------------------------------------------------------------
# Abbreviations
# ---------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------
# The options of a plan
# ---------------------------------------------------------------------------------------------------------------


def test_a_plan_without_the_options_keeps_its_hash_and_its_cells(tmp_path):
    # The options as the parser makes them, each of the options of this file among them with no value.
    parsed = _made("--backend", "sglang", "--fpm-prefill-cudagraph-policy", "runtime")
    assert parsed == _options() == _sglang_options()

    for options in (parsed, _sglang_options()):
        vllm = build_collection_plan(**_plan_inputs(tmp_path, backend="vllm", options=options))
        assert vllm.sha256 == VLLM_PLAN_SHA256
        assert [cell.cell_id for cell in vllm.cells] == VLLM_CELL_IDS
        assert not set(PLAN_KEYS) & set(vllm.to_dict()["options"])

        sglang = build_collection_plan(**_plan_inputs(tmp_path, options=options))
        assert sglang.sha256 == SGLANG_PLAN_SHA256
        assert sglang.to_dict()["schema_version"] == 11
        assert not set(PLAN_KEYS) & set(sglang.to_dict()["options"])


def test_a_plan_holds_what_the_options_ask_of_the_request_and_is_read_back(tmp_path):
    plain = _plan(tmp_path)
    plan = _plan(tmp_path, *ACCEPTED)
    saved = json.loads(json.dumps(plan.to_dict()))

    # The schema of the plan is the one of a plan without them, and the fields are part of what the hash covers.
    assert (saved["schema_name"], saved["schema_version"]) == ("aic_fpm_collection_plan", 11)
    assert plan.sha256 != plain.sha256 == SGLANG_PLAN_SHA256
    assert {key: saved["options"][key] for key in PLAN_KEYS} == {
        "content": {"source": "dataset_text", "seed": "s1"},
        "state": {"prefill_prefix": "real", "decode_context": "real"},
        "time_budget_seconds": 600,
        "engine_options": {"local_control_broadcast": False},
    }
    without = {key: value for key, value in saved["options"].items() if key not in PLAN_KEYS}
    assert without == plain.to_dict()["options"]
    # They are of the plan and of no cell: the cells are those of the plan without them.
    assert [cell.cell_id for cell in plan.cells] == [cell.cell_id for cell in plain.cells]
    assert plan.cells == plain.cells

    validate_saved_plan(saved)
    identity = saved_plan_identity(saved)
    assert (identity.backend, identity.sha256) == ("sglang", plan.sha256)
    assert identity.cells == plan.cells
    # A saved plan without them is read as well, and a plan with a changed field is not the plan that was saved.
    assert saved_plan_identity(json.loads(json.dumps(plain.to_dict()))).sha256 == SGLANG_PLAN_SHA256
    saved["options"]["time_budget_seconds"] = 601
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        validate_saved_plan(saved)


def test_the_cli_plans_with_the_options_under_the_names_of_the_request(tmp_path, monkeypatch, capsys):
    # main() sets this variable; registering it here restores the environment after the test.
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", MODEL)
    versions = ("--fpm-backend-version", "0.5.23", "--fpm-runtime-backend-version", "0.5.23")

    assert cli.main(_cli_argv(tmp_path, "--fpm-prefill-cudagraph-policy", "runtime", *versions)) == 0
    with_the_alias = json.loads(capsys.readouterr().out)
    assert cli.main(_cli_argv(tmp_path, "--fpm-graph-policy", "engine", *versions)) == 0
    assert json.loads(capsys.readouterr().out) == with_the_alias

    assert cli.main(_cli_argv(tmp_path, "--fpm-graph-policy", "engine", *versions, *ACCEPTED)) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["options"]["time_budget_seconds"] == 600
    assert printed["options"]["state"] == {"prefill_prefix": "real", "decode_context": "real"}
    assert printed["sha256"] != with_the_alias["sha256"]
    assert saved_plan_identity(printed).backend == "sglang"


# ---------------------------------------------------------------------------------------------------------------
# A backend outside the registry
# ---------------------------------------------------------------------------------------------------------------


# A field is set when its option was given, whatever the value. A vLLM plan that took the empty seed for no seed
# would hold it in its options and get another hash than the plan without the option.
@pytest.mark.parametrize(
    ("option", "value"), [*zip(ACCEPTED[::2], ACCEPTED[1::2], strict=True), ("--fpm-content-seed", "")]
)
def test_a_plan_of_dynamos_worker_refuses_each_option_that_sets_a_field_of_the_request(
    tmp_path, monkeypatch, option, value
):
    # A STUB stands for the backend of the name's other producer, which is run through the request. A plan of
    # Dynamo's worker does not reach it.
    monkeypatch.setitem(BACKENDS, "vllm", object())
    assert list(BACKENDS) == ["sglang", "vllm"]
    inputs = _plan_inputs(tmp_path, backend="vllm", options=_sglang_options(option, value))

    with pytest.raises(ValueError) as refused:
        build_collection_plan(**inputs)

    assert str(refused.value) == (
        f"{option} is not supported with --backend vllm and --fpm-vllm-producer dynamo: only the cells of a backend "
        "that is run through the self-benchmark request (sglang, vllm with --fpm-vllm-producer aisim) read what it "
        "sets"
    )


# ---------------------------------------------------------------------------------------------------------------
# A backend of the registry: SGLang
# ---------------------------------------------------------------------------------------------------------------

# A command line that the SGLang table refuses, whether the model has expert layers, the rule with its value,
# and the request that asks the pod for the same thing: its block, its key and the value.
TABLE_REFUSALS = [
    pytest.param(
        ("--fpm-time-budget", "59"),
        False,
        ("run.time_budget_seconds", 59),
        ("run", {"time_budget_seconds": 59}),
        id="a time budget under the floor",
    ),
    pytest.param(
        ("--fpm-state", "synthetic"),
        False,
        ("state.prefill_prefix", "synthetic"),
        ("state", {"prefill_prefix": "synthetic"}),
        id="synthetic state",
    ),
    pytest.param(
        ("--fpm-content", "seeded_token_ids"),
        True,
        ("content.source", "seeded_token_ids"),
        ("content", {"source": "seeded_token_ids"}),
        id="seeded token ids for a model with expert layers",
    ),
    pytest.param(
        ("--fpm-engine-option", "local_control_broadcast=true"),
        False,
        ("engine.options", {"sglang": {"local_control_broadcast": True}}),
        ("engine", {"options": {"sglang": {"local_control_broadcast": True}}}),
        id="local control broadcast",
    ),
    pytest.param(
        ("--fpm-engine-option", "numa_bind=true"),
        False,
        ("engine.options", {"sglang": {"numa_bind": True}}),
        ("engine", {"options": {"sglang": {"numa_bind": True}}}),
        id="another engine option",
    ),
]


@pytest.mark.parametrize(("argv", "expert_layers", "rule", "requested"), TABLE_REFUSALS)
def test_a_refusal_of_the_table_has_one_text_for_a_plan_and_for_a_request(
    tmp_path, argv, expert_layers, rule, requested
):
    facts = contract.capability_facts(has_expert_layers=expert_layers)
    text = contract.capability_refusal(_sglang_table(), *rule, facts)
    assert text is not None

    if expert_layers:
        inputs = _moe_plan_inputs(tmp_path, options=_sglang_options("--fpm-parallel-presets", "tep", *argv))
    else:
        inputs = _plan_inputs(tmp_path, options=_sglang_options(*argv))
    with pytest.raises(ValueError) as refused:
        build_collection_plan(**inputs)
    assert str(refused.value) == text

    document = _sglang_request(expert_layers)
    assert _request_refusals(document) == []
    block, values = requested
    document.setdefault(block, {}).update(values)
    assert _request_refusals(document) == [text]


@pytest.mark.parametrize(
    "argv",
    [
        ("--fpm-state", "auto"),
        # Seeded token ids are refused for a model with expert layers alone.
        ("--fpm-content", "seeded_token_ids"),
        # The smallest time budget the table accepts.
        ("--fpm-time-budget", "60"),
    ],
    ids=" ".join,
)
def test_an_sglang_plan_takes_what_the_table_accepts(tmp_path, argv):
    plan = _plan(tmp_path, *argv)

    assert plan.sha256 != SGLANG_PLAN_SHA256
    assert plan.options.selfbench_flags() == (argv[0],)


@pytest.mark.parametrize("word", ["auto", "dataset_text"])
def test_an_sglang_plan_of_a_model_with_expert_layers_takes_text_content(tmp_path, word):
    plan = _plan(tmp_path, "--fpm-parallel-presets", "tep", "--fpm-content", word, inputs_of=_moe_plan_inputs)

    assert plan.capability.is_moe
    assert plan.to_dict()["options"]["content"] == {"source": word}


# A FAKE model between the two tests for expert layers: the planner plans it as a dense model, and SGLang's rule
# finds an expert key in its config. The planner asks for an expert count above 1 in the decoder part it
# resolves; SGLang takes any truthy expert key, on the top of the config and in the text part it chooses, which
# holds the key here.
BETWEEN_THE_TWO_TESTS = {**DENSE_CONFIG, "language_config": {"num_local_experts": 8}}


def test_the_expert_layers_of_a_model_are_what_sglangs_own_rule_finds_in_its_config(tmp_path):
    # The planner plans the model as a dense one, and the table is asked as the pod asks it, for a model with
    # expert layers.
    path = tmp_path / "between.json"
    path.write_text(json.dumps(BETWEEN_THE_TWO_TESTS))
    model = {"model_config_path": str(path)}
    # On one GPU: a cell with tensor parallelism of such a model is refused when the plan is made.
    one_gpu = ("--fpm-gpu-counts", "1")

    plan = _plan(tmp_path, *one_gpu, **model)
    assert not plan.capability.is_moe
    assert {cell.parallel_strategy for cell in plan.cells} == {"single"}
    assert rules.has_expert_layers(plan.capability.model_config.payload)

    facts = contract.capability_facts(has_expert_layers=True)
    text = contract.capability_refusal(_sglang_table(), "content.source", "seeded_token_ids", facts)
    assert text.startswith("content.source = seeded_token_ids is not supported for a model with expert layers")
    assert _plan_refusal(tmp_path, *one_gpu, "--fpm-content", "seeded_token_ids", **model) == text
    assert _plan(tmp_path, *one_gpu, "--fpm-content", "dataset_text", **model).cells
    assert _plan_refusal(tmp_path, **model).startswith(
        "SGLang FPM collection does not support tensor parallelism for a model that the planner takes for one "
        "without expert layers and in which SGLang finds them"
    )


def test_an_sglang_plan_takes_the_default_of_its_one_engine_option_and_nothing_else(tmp_path):
    # The one option of an SGLang cell is accepted at SGLang's default, as the word and as no value.
    for text, value in (("false", False), ("null", None)):
        plan = _plan(tmp_path, "--fpm-engine-option", f"local_control_broadcast={text}")
        assert plan.to_dict()["options"]["engine_options"] == {"local_control_broadcast": value}


# What is typed behind ``local_control_broadcast=`` and how the refusal of the table shows it. A value of JSON is
# shown as its JSON text. So a text is shown in double quotes: one that is typed as JSON text in double quotes,
# and one that is no JSON and is therefore the text itself. The empty text is shown as two double quotes, and a
# line break in a text by its escape, so the refusal is one line. A number is shown as it was read: -0 as 0.
VALUES_AS_SHOWN = [
    pytest.param("true", "true", id="the boolean"),
    pytest.param("1", "1", id="1"),
    pytest.param("yes", '"yes"', id="yes"),
    pytest.param('"false"', '"false"', id="the text false in double quotes"),
    pytest.param("False", '"False"', id="the text False"),
    pytest.param('""', '""', id="the empty text in double quotes"),
    pytest.param('"a\\nb"', '"a\\nb"', id="a text with a line break"),
    pytest.param("-0", "0", id="minus zero"),
]


@pytest.mark.parametrize(("typed", "shown"), VALUES_AS_SHOWN)
def test_the_refusal_of_local_control_broadcast_shows_the_value_as_json_text(tmp_path, typed, shown):
    refused = _plan_refusal(tmp_path, "--fpm-engine-option", f"local_control_broadcast={typed}")

    # The refusal is one line, whatever the value holds.
    assert refused.splitlines() == [refused]
    assert refused == BROADCAST_REFUSAL.format(shown=shown)
    # The pod gives a request with the value the same text.
    value = _sglang_options("--fpm-engine-option", f"local_control_broadcast={typed}").engine_options
    document = _sglang_request()
    document["engine"]["options"] = {"sglang": value}
    assert _request_refusals(document) == [refused]


def test_a_value_no_request_can_hold_is_the_error_of_the_reader_and_no_refusal_of_the_backend(tmp_path):
    # The empty seed, which a command line can give and no request can hold. A plan that took it would fail
    # every cell in the pod on its request.
    document = _sglang_request()
    document["content"] = {"seed": ""}
    with pytest.raises(ValueError) as unreadable:
        contract.read_request(document)
    assert str(unreadable.value).startswith("request.content.seed: ")

    with pytest.raises(ValueError) as refused:
        build_collection_plan(**_plan_inputs(tmp_path, options=_options(fpm_content_seed="")))

    assert str(refused.value) == str(unreadable.value)


def test_an_sglang_plan_asks_for_the_engines_own_graphs_under_either_name(tmp_path):
    without_power = contract.capability_facts()
    table_text = contract.capability_refusal(_sglang_table(), "engine.graphs.policy", "explicit", without_power)

    def refusal(*argv: str) -> str:
        with pytest.raises(ValueError) as refused:
            build_collection_plan(**_plan_inputs(tmp_path, options=_made("--backend", "sglang", *argv)))
        return str(refused.value)

    # The default of the option is explicit for SGLang as for every backend, and the table refuses it.
    assert refusal() == refusal("--fpm-graph-policy", "explicit") == table_text
    # A plan without graphs that measures no power is refused by the same rule, with the text of the table
    # for the word a request of its cells would hold.
    without_graphs = contract.capability_refusal(_sglang_table(), "engine.graphs.policy", "disabled", without_power)
    assert without_graphs.startswith("SGLang FPM eager collection is supported only with --fpm-measure-power")
    assert without_graphs != table_text
    assert refusal("--fpm-graph-policy", "disabled") == refusal("--fpm-enforce-eager") == without_graphs
