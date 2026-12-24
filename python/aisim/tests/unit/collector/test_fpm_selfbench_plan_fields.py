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
import sys

import pytest
from collector.fpm_forward import cli, config, planner, sglang_backend, trtllm_plan, trtllm_runner
from collector.fpm_forward.config import (
    SELFBENCH_PLAN_FIELDS,
    FPMCollectionOptions,
    add_fpm_arguments,
    reject_fpm_arguments_without_fpm,
)
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_rules as rules
from collector.fpm_forward.runtime_instrumentation import canonical_json, load_instrumentation
from collector.fpm_forward.runtime_memory import saved_plan_identity, validate_saved_plan
from collector.fpm_forward.selfbench_registry import BACKENDS, selfbench_backend

from aisim_core.sdk.fpm_identity import LEGACY_EXECUTION_IDENTITY

from .test_fpm_selfbench_contract import request_document
from .test_fpm_selfbench_registry import _glm_plan_inputs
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
# The parser actions
# ---------------------------------------------------------------------------------------------------------------


def _fpm_parsers() -> dict[str, argparse.ArgumentParser]:
    """The parser of ``python -m collector.fpm_forward`` and a parser with the FPM options alone."""
    alone = argparse.ArgumentParser()
    add_fpm_arguments(alone)
    return {"dedicated": cli._parser(), "options alone": alone}


@pytest.mark.parametrize("parser", list(_fpm_parsers().values()), ids=list(_fpm_parsers()))
def test_each_option_is_an_action_of_its_own_that_stores_text_and_defaults_to_none(parser):
    actions = parser._option_string_actions

    for option in (*ALIAS_OF, *REQUEST_OPTIONS):
        action = actions[option]
        assert (action.option_strings, action.dest) == ([option], _dest(option))
        # No ``type``: the text of the command line reaches from_args, which reads it.
        assert (action.default, action.type, action.required) == (None, None, False)
    for option, alias in ALIAS_OF.items():
        assert actions[alias] is not actions[option]
        assert actions[alias].option_strings == [alias]
        assert actions[alias].default is None

    parsed = parser.parse_args([])
    assert {getattr(parsed, _dest(option)) for option in (*ALIAS_OF, *REQUEST_OPTIONS)} == {None}


def test_the_alias_of_an_option_keeps_its_own_action_with_its_own_check():
    actions = cli._parser()._option_string_actions

    assert actions["--fpm-max-model-len"].type is config._positive_or_auto_int
    assert actions["--fpm-gpu-memory-utilization"].type is config._memory_fraction
    assert (actions["--fpm-cudagraph-capture-sizes"].type, actions["--fpm-cudagraph-capture-sizes"].nargs) == (int, "+")
    assert actions["--fpm-max-prefill-cudagraph-size"].type is config._positive_int
    assert actions["--fpm-prefill-cudagraph-policy"].choices == ("runtime", "explicit")
    # The options that have one spelling.
    for option in ("--fpm-max-cudagraph-capture-size", "--fpm-attention-backend", "--fpm-enable-wideep"):
        assert actions[option].option_strings == [option]
    for option in ("--fpm-cudagraph-mode", "--fpm-enforce-eager", "--fpm-decoder-replay", "--fpm-enable-eplb"):
        assert actions[option].option_strings == [option]


def test_the_words_of_the_options_are_the_vocabularies_of_the_request():
    actions = cli._parser()._option_string_actions

    # config.py loads without the contract and writes the words out; they are the same words.
    assert sorted(config.GRAPH_POLICIES) == sorted(contract.GRAPH_POLICIES)
    assert sorted(config.CONTENT_SOURCES) == sorted(contract.CONTENT_SOURCES)
    assert sorted(config.STATE_REQUESTS) == sorted(contract.STATE_REQUESTS)
    assert actions["--fpm-graph-policy"].choices == config.GRAPH_POLICIES == ("explicit", "engine", "disabled")
    assert actions["--fpm-content"].choices == config.CONTENT_SOURCES
    assert actions["--fpm-state"].choices == config.STATE_REQUESTS
    assert actions["--fpm-engine-option"].nargs is None
    assert type(actions["--fpm-engine-option"]).__name__ == "_AppendAction"
    assert actions["--fpm-graph-sizes"].nargs == "+"


@pytest.mark.parametrize("option", ["--fpm-graph-policy", "--fpm-content", "--fpm-state"])
def test_a_word_outside_the_vocabulary_is_refused_by_the_parser(option, capsys):
    with pytest.raises(SystemExit) as error:
        _args(option, "runtime")

    assert error.value.code == 2
    assert f"argument {option}: invalid choice: 'runtime'" in capsys.readouterr().err


def test_the_fields_of_the_request_that_options_set_are_named_in_the_order_of_a_request():
    names = [name for name, _field, _option in SELFBENCH_PLAN_FIELDS]
    request_fields = [field for _name, field, _option in SELFBENCH_PLAN_FIELDS]
    defaults = {field.name: field.default for field in dataclasses.fields(FPMCollectionOptions)}

    assert request_fields == [field for field in contract.REQUEST_FIELDS if field in request_fields]
    assert len(set(request_fields)) == len(request_fields) == 6
    # Each is a field of the options that is None unless its option was given, behind every other field.
    assert sorted(names) == sorted(list(defaults)[-len(names) :])
    assert {defaults[name] for name in names} == {None}
    assert {option for _name, _field, option in SELFBENCH_PLAN_FIELDS} == set(REQUEST_OPTIONS)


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


def test_the_two_spellings_of_a_list_are_compared_in_the_order_they_were_given():
    # The same sizes in another order are another value, and the refusal is that of two values.
    argv = (*_GRAPH_LIST, "--fpm-graph-sizes", "2", "1", "--fpm-cudagraph-capture-sizes", "1", "2")

    assert _refused(*argv) == (
        "--fpm-graph-sizes 2 1 and --fpm-cudagraph-capture-sizes 1 2 give one setting two values; pass one of the "
        "two options"
    )


def test_the_word_auto_is_the_context_length_and_minus_one_is_its_alias():
    assert _made("--fpm-context-length", "auto") == _made("--fpm-max-model-len", "-1") == _made()
    assert _made("--fpm-max-model-len", "-1").vllm_max_model_len == -1

    assert _refused("--fpm-context-length", "-1") == "--fpm-context-length must be a positive integer or auto, got '-1'"
    assert _refused("--fpm-context-length", "4096", "--fpm-max-model-len", "-1") == (
        "--fpm-context-length 4096 and --fpm-max-model-len -1 give one setting two values; pass one of the two options"
    )
    assert _refused("--fpm-context-length", "auto", "--fpm-max-model-len", "4096") == (
        "--fpm-context-length auto and --fpm-max-model-len 4096 give one setting two values; pass one of the two "
        "options"
    )


# A command line that from_args refuses, and the text: it names each option as it was typed.
REFUSED_VALUES = [
    (("--fpm-context-length", "0"), "--fpm-context-length must be a positive integer or auto, got '0'"),
    (("--fpm-context-length", "4096.0"), "--fpm-context-length must be a positive integer or auto, got '4096.0'"),
    (("--fpm-context-length", "+4096"), "--fpm-context-length must be a positive integer or auto, got '+4096'"),
    (("--fpm-context-length", "Auto"), "--fpm-context-length must be a positive integer or auto, got 'Auto'"),
    (("--fpm-context-length", ""), "--fpm-context-length must be a positive integer or auto, got ''"),
    (("--fpm-memory-fraction", "0"), "--fpm-memory-fraction must be finite and in (0, 1], got '0'"),
    (("--fpm-memory-fraction", "1.5"), "--fpm-memory-fraction must be finite and in (0, 1], got '1.5'"),
    (("--fpm-memory-fraction", "nan"), "--fpm-memory-fraction must be finite and in (0, 1], got 'nan'"),
    (("--fpm-memory-fraction", "most"), "--fpm-memory-fraction must be finite and in (0, 1], got 'most'"),
    ((*_GRAPH_LIST, "--fpm-graph-sizes", "1", "x"), "--fpm-graph-sizes must be a positive integer, got 'x'"),
    ((*_GRAPH_LIST, "--fpm-graph-sizes", "0", "1"), "--fpm-graph-sizes must be a positive integer, got '0'"),
    # The checks of the options themselves name a setting by its alias; the text names what was typed.
    ((*_GRAPH_LIST, "--fpm-graph-sizes", "2", "1"), "--fpm-graph-sizes must be sorted unique positive integers"),
    ((*_GRAPH_LIST, "--fpm-graph-sizes", "1", "1"), "--fpm-graph-sizes must be sorted unique positive integers"),
    (
        (*_GRAPH_LIST, "--fpm-cudagraph-capture-sizes", "2", "1"),
        "--fpm-cudagraph-capture-sizes must be sorted unique positive integers",
    ),
    (("--fpm-max-prefill-graph-size", "0"), "--fpm-max-prefill-graph-size must be a positive integer, got '0'"),
    (("--fpm-max-prefill-graph-size", "2k"), "--fpm-max-prefill-graph-size must be a positive integer, got '2k'"),
    (
        ("--fpm-graph-policy", "engine", "--fpm-max-prefill-graph-size", "512"),
        "--fpm-graph-policy engine cannot use --fpm-max-prefill-graph-size",
    ),
    (
        ("--fpm-graph-policy", "engine", "--fpm-max-prefill-cudagraph-size", "512"),
        "--fpm-graph-policy engine cannot use --fpm-max-prefill-cudagraph-size",
    ),
    (
        ("--fpm-prefill-cudagraph-policy", "runtime", "--fpm-max-prefill-graph-size", "512"),
        "--fpm-prefill-cudagraph-policy runtime cannot use --fpm-max-prefill-graph-size",
    ),
    (
        ("--fpm-prefill-cudagraph-policy", "runtime", "--fpm-max-prefill-cudagraph-size", "512"),
        "--fpm-prefill-cudagraph-policy runtime cannot use --fpm-max-prefill-cudagraph-size",
    ),
    (
        ("--fpm-worker-type", "decode", "--fpm-graph-policy", "explicit", "--fpm-graph-sizes", "1", "2"),
        "generic CUDA graph captures require --fpm-graph-policy engine",
    ),
    (
        ("--fpm-worker-type", "decode", "--fpm-graph-policy", "disabled", "--fpm-graph-sizes", "1", "2"),
        "generic CUDA graph captures require --fpm-graph-policy engine",
    ),
    # No option of the policy was typed, so the policy is named as the check of the options names it.
    (
        ("--fpm-worker-type", "decode", "--fpm-graph-sizes", "1", "2"),
        "generic CUDA graph captures require --fpm-prefill-cudagraph-policy runtime",
    ),
    (("--fpm-graph-sizes", "1", "2"), "CUDA graph settings require an explicit --fpm-worker-type"),
]


@pytest.mark.parametrize(("argv", "text"), REFUSED_VALUES, ids=[" ".join(argv) for argv, _text in REFUSED_VALUES])
def test_a_refusal_names_the_option_that_was_typed(argv, text):
    assert _refused(*argv) == text


# The four options whose value is a whole number: what else the command line needs for the option, the words
# that end the name of the value in a refusal, and the field of the options that holds the value.
WHOLE_NUMBER_OPTIONS = [
    ("--fpm-context-length", (), " or auto", lambda made: made.vllm_max_model_len),
    ("--fpm-graph-sizes", _GRAPH_LIST, "", lambda made: made.cudagraph_capture_sizes[0]),
    ("--fpm-max-prefill-graph-size", (), "", lambda made: made.max_prefill_cudagraph_size),
    ("--fpm-time-budget", (), " of seconds", lambda made: made.time_budget_seconds),
]


@pytest.mark.parametrize(
    ("option", "context", "what", "held"), WHOLE_NUMBER_OPTIONS, ids=[row[0] for row in WHOLE_NUMBER_OPTIONS]
)
def test_a_whole_number_is_one_to_eighteen_decimal_digits_of_ascii(option, context, what, held):
    # Nineteen digits; fullwidth digits and Arabic-Indic digits, which int() reads as 4096; a line feed
    # behind the digits.
    for value in ("1" + "0" * 18, "\uff14\uff10\uff19\uff16", "\u0664\u0660\u0669\u0666", "600\n"):
        assert int(value) > 0
        assert _refused(*context, option, value) == f"{option} must be a positive integer{what}, got {value!r}"

    largest = "9" * 18
    assert held(_made(*context, option, largest)) == int(largest)


def test_the_help_of_the_context_length_says_which_of_the_two_options_takes_minus_one():
    for parser in _fpm_parsers().values():
        said = parser._option_string_actions["--fpm-context-length"].help

        assert said.endswith("Alias: --fpm-max-model-len, which takes -1 for auto; -1 is not a value of this option.")


def test_the_alias_refuses_a_value_at_the_parser_and_the_option_when_the_options_are_made(capsys):
    for alias, value in (
        ("--fpm-max-model-len", "0"),
        ("--fpm-gpu-memory-utilization", "1.5"),
        ("--fpm-cudagraph-capture-sizes", "x"),
        ("--fpm-max-prefill-cudagraph-size", "0"),
        ("--fpm-prefill-cudagraph-policy", "engine"),
    ):
        with pytest.raises(SystemExit) as error:
            _args(alias, value)
        assert error.value.code == 2
        assert f"argument {alias}: " in capsys.readouterr().err

    # The same values under the names of the request are parsed, and from_args refuses them.
    for option, value in (
        ("--fpm-context-length", "0"),
        ("--fpm-memory-fraction", "1.5"),
        ("--fpm-graph-sizes", "x"),
        ("--fpm-max-prefill-graph-size", "0"),
    ):
        assert getattr(_args(option, value), _dest(option)) in (value, [value])
        assert _refused(*_GRAPH_LIST, option, value).startswith(f"{option} must be ")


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

    # What is neither the text of a command line nor the value of the alias is refused, a bool among them.
    for values in (
        {"fpm_context_length": True},
        {"fpm_context_length": 4096.0},
        {"fpm_memory_fraction": True},
        {"fpm_memory_fraction": [0.9]},
        {"fpm_graph_sizes": []},
        {"fpm_graph_sizes": "12", **graphs},
        {"fpm_graph_sizes": [1, True], **graphs},
        {"fpm_max_prefill_graph_size": 512.0},
        {"fpm_time_budget": 600.0},
        {"fpm_time_budget": True},
        {"fpm_graph_policy": "runtime"},
        {"fpm_graph_policy": ["engine"]},
    ):
        option = "--" + next(iter(values)).replace("_", "-")
        with pytest.raises(ValueError, match=f"^{option} must be "):
            made(**values)


# ---------------------------------------------------------------------------------------------------------------
# The graph policy
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm", None])
def test_the_graph_policy_is_explicit_for_every_backend_unless_one_is_given(backend):
    def made(**values) -> FPMCollectionOptions:
        return FPMCollectionOptions.from_args(argparse.Namespace(backend=backend, fpm_max_gpus=2, **values))

    assert (made().prefill_cudagraph_policy, made().enforce_eager) == ("explicit", False)
    assert made(fpm_graph_policy="explicit") == made()
    assert made(fpm_graph_policy="engine").prefill_cudagraph_policy == "runtime"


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


@pytest.mark.parametrize("policy", ["explicit", "runtime"])
def test_the_policy_disabled_is_refused_beside_the_alias_of_the_policy(policy):
    text = (
        f"--fpm-graph-policy disabled cannot be combined with --fpm-prefill-cudagraph-policy {policy}: a run "
        "without graphs has no prefill graph policy"
    )

    assert _refused("--fpm-graph-policy", "disabled", "--fpm-prefill-cudagraph-policy", policy) == text
    assert (
        _refused("--fpm-prefill-cudagraph-policy", policy, "--fpm-enforce-eager", "--fpm-graph-policy", "disabled")
        == text
    )


def test_the_policy_disabled_stands_beside_every_other_option():
    beside = (
        *("--fpm-enforce-eager", "--fpm-max-prefill-graph-size", "512", "--fpm-context-length", "4096"),
        *("--fpm-memory-fraction", "0.9", "--fpm-worker-type", "decode", "--fpm-cudagraph-mode", "PIECEWISE"),
        *("--fpm-decoder-replay", "--fpm-kv-cache-dtypes", "fp8", "--fpm-max-num-seqs", "8", *ACCEPTED),
    )

    assert _made("--fpm-graph-policy", "disabled", *beside) == _made(*beside)


# ---------------------------------------------------------------------------------------------------------------
# The options that set a field of the request
# ---------------------------------------------------------------------------------------------------------------


def test_the_request_options_set_their_fields_and_nothing_else():
    made = _made(*ACCEPTED)

    assert (made.content_source, made.content_seed) == ("dataset_text", "s1")
    # One word for both kinds of cached state.
    assert (made.state_prefill_prefix, made.state_decode_context) == ("real", "real")
    assert (made.time_budget_seconds, type(made.time_budget_seconds)) == (600, int)
    assert made.engine_options_json == '{"local_control_broadcast":false}'
    assert made.engine_options == {"local_control_broadcast": False}

    without = {name: None for name, _field, _option in SELFBENCH_PLAN_FIELDS}
    assert dataclasses.replace(made, **without) == _made()
    assert hash(made) != hash(_made())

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


def test_no_field_of_the_request_is_set_and_no_default_is_filled_in_without_its_option():
    made = _made()

    assert [getattr(made, name) for name, _field, _option in SELFBENCH_PLAN_FIELDS] == [None] * 6
    assert made.engine_options is None
    assert (made.selfbench_request(), made.selfbench_flags()) == ({}, ())
    # One option sets its field alone; the time budget is no default of the contract.
    budget = _made("--fpm-time-budget", "600")
    assert budget.selfbench_request() == {"run.time_budget_seconds": 600}
    assert contract.DEFAULT_TIME_BUDGET_SECONDS not in dataclasses.astuple(made)
    assert _made("--fpm-content-seed", "s1").selfbench_request() == {"content.seed": "s1"}
    assert _made("--fpm-state", "auto").selfbench_request() == {
        "state.prefill_prefix": "auto",
        "state.decode_context": "auto",
    }


# The VALUE of ``--fpm-engine-option KEY=VALUE`` and what the options hold for it.
ENGINE_OPTION_VALUES = [
    ("true", True),
    ("false", False),
    ("null", None),
    ("7", 7),
    ("1.5", 1.5),
    ('"7"', "7"),
    ("[1, 2]", [1, 2]),
    ('{"a": 1}', {"a": 1}),
    # What is no JSON is the text itself.
    ("text", "text"),
    ("", ""),
    ("True", "True"),
    ("NaN", "NaN"),
    ("a=b", "a=b"),
    ('{"a": 1, "a": 2}', '{"a": 1, "a": 2}'),
    # So is a text with a bracket or a brace that closes a level while none is open.
    ("]", "]"),
    ("a]", "a]"),
    ('{"a":1}}', '{"a":1}}'),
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
    one = FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=2, fpm_engine_option="a=two"))
    assert one == _made("--fpm-engine-option", "a=two")
    # A key is kept as it was typed, blanks included.
    assert _made("--fpm-engine-option", " a =1", "--fpm-engine-option", "a=2").engine_options == {" a ": 1, "a": 2}


@pytest.mark.parametrize(
    ("entries", "text"),
    [
        (["key"], "--fpm-engine-option requires KEY=VALUE, got 'key'"),
        (["=value"], "--fpm-engine-option requires KEY=VALUE, got '=value'"),
        ([""], "--fpm-engine-option requires KEY=VALUE, got ''"),
        (["a=1", "b"], "--fpm-engine-option requires KEY=VALUE, got 'b'"),
        (["a=1", "a=1"], "--fpm-engine-option gives the key 'a' more than once"),
        (["a=1", "b=2", "a=3"], "--fpm-engine-option gives the key 'a' more than once"),
    ],
)
def test_an_engine_option_without_a_key_or_with_a_key_given_twice_is_refused(entries, text):
    assert _refused(*(argument for entry in entries for argument in ("--fpm-engine-option", entry))) == text


def test_an_engine_option_that_is_no_text_is_refused():
    with pytest.raises(ValueError, match="^--fpm-engine-option requires KEY=VALUE, got '7'$"):
        FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=2, fpm_engine_option=[7]))


# The refusal of a VALUE that is read as JSON alone and whose entry of the mapping is not written and read back.
NESTED_TOO_DEEPLY = (
    "--fpm-engine-option gives the key {key!r} a value that is nested too deeply to be written as JSON text and "
    "read back"
)
# The refusal of a VALUE that starts as JSON and opens more levels than a request holds for an engine option.
NESTED_DEEPER_THAN_A_REQUEST_HOLDS = (
    "--fpm-engine-option gives the key {key!r} a value that is nested deeper than 60 levels: a request holds the "
    "value of an engine option no deeper"
)
# The levels a request holds for the value of an engine option: its own, less the four above that value (the
# request, its engine block, the options of every backend, the options of one backend).
OPTION_LEVELS = contract.MAX_REQUEST_NESTING - 4


def _in_turn(depth: int) -> str:
    """A list in an object in a list, and so on, ``depth`` levels deep."""
    outer = range(depth - 1)
    opened = "".join("[" if level % 2 == 0 else '{"a":' for level in outer)
    return opened + "[]" + "".join("]" if level % 2 == 0 else "}" for level in reversed(outer))


# A VALUE that is JSON at every depth of nesting: a list in lists, an object in objects, and the two in turn.
NESTED_VALUES = {
    "lists": lambda depth: "[" * depth + "]" * depth,
    "objects": lambda depth: '{"a":' * (depth - 1) + "{}" + "}" * (depth - 1),
    "lists and objects in turn": _in_turn,
}


def _with_a_key_beside(value: str) -> FPMCollectionOptions:
    """The options from_args makes of the entries ``first=1`` and ``key=value``."""
    return FPMCollectionOptions.from_args(
        argparse.Namespace(fpm_max_gpus=2, fpm_engine_option=["first=1", f"key={value}"])
    )


@pytest.mark.parametrize("nested", list(NESTED_VALUES.values()), ids=list(NESTED_VALUES))
def test_a_json_value_of_an_engine_option_is_taken_as_deep_as_a_request_holds_it_and_refused_beyond(nested):
    assert OPTION_LEVELS == 60
    for depth in (1, 2, OPTION_LEVELS - 1, OPTION_LEVELS):
        value = nested(depth)
        made = _with_a_key_beside(value)
        # What from_args returned is read back as the value that was given.
        assert made.engine_options_json == f'{{"first":1,"key":{value}}}'
        assert made.engine_options == {"first": 1, "key": json.loads(value)}
        assert contract.nesting(made.engine_options["key"]) == depth
        assert made.to_dict()["engine_options"] == made.selfbench_request()["engine.options"] == made.engine_options

    # One level more is refused, and so is every depth beyond it with the same text: the depths the parser of
    # the interpreter follows, the depths around the one at which it stops, and a depth far beyond that. The
    # text names the key whose value is too deep, and not the key beside it.
    for depth in (OPTION_LEVELS + 1, OPTION_LEVELS + 2, 64, 1_000, 9_996, 9_997, 9_998, 100_000):
        with pytest.raises(ValueError) as refused:
            _with_a_key_beside(nested(depth))
        assert str(refused.value) == NESTED_DEEPER_THAN_A_REQUEST_HOLDS.format(key="key")


def test_the_deepest_value_of_an_engine_option_is_the_deepest_that_a_request_holds(tmp_path):
    deepest = NESTED_VALUES["lists"](OPTION_LEVELS)
    option = "local_control_broadcast"
    value = _made("--fpm-engine-option", f"{option}={deepest}").engine_options[option]

    # The request reader takes the value where a request holds it, and the table of the backend decides on it.
    table = _sglang_table()
    refusal = contract.capability_refusal(table, "engine.options", {"sglang": {option: value}})
    assert refusal == BROADCAST_REFUSAL.format(shown=deepest)
    assert _plan_refusal(tmp_path, "--fpm-engine-option", f"{option}={deepest}") == refusal
    # One level more is more than a request holds. The reader says so of the request and names no option; the
    # options say it of the option and the key, so no plan comes that far.
    with pytest.raises(ValueError, match="^request: is nested deeper than 64 levels$"):
        contract.capability_refusal(table, "engine.options", {"sglang": {option: [value]}})
    one_more = _refused("--backend", "sglang", "--fpm-engine-option", f"{option}=[{deepest}]")
    assert one_more == NESTED_DEEPER_THAN_A_REQUEST_HOLDS.format(key=option)


# As many lists inside each other as a request holds for the value of an engine option, open and closed.
_OPEN = "[" * OPTION_LEVELS
_CLOSED = "]" * OPTION_LEVELS
# A VALUE with more brackets than a request holds levels, and what it becomes. Where it opens one level more
# inside the others, it is refused when it is JSON as far as that level and the level stands where a value may
# stand, whatever follows, and it is the text itself when it is no JSON before that level or the level stands
# where no value may stand. A bracket in a text in double quotes opens no level, and neither does one more
# level beside the others.
STARTS_OF_DEEP_VALUES = [
    pytest.param(f"{_OPEN}[", "refused", id="lists that are not closed"),
    pytest.param(f"{_OPEN}[no json]{_CLOSED}", "refused", id="no JSON inside the level above the limit"),
    pytest.param(f'[1, "a]", {_OPEN[1:]}[]{_CLOSED[1:]}]', "refused", id="behind other values of a list"),
    pytest.param(f'{_OPEN[1:]}{{"a":[]}}{_CLOSED[1:]}', "refused", id="as the value of a key"),
    pytest.param(f"no json {_OPEN}[]{_CLOSED}", "text", id="no JSON before the first level"),
    # A bracket that closes a level while none is open is no JSON, and there is nothing for it to close.
    pytest.param(f"]{_OPEN}[]{_CLOSED}", "text", id="behind a bracket that closes a level while none is open"),
    pytest.param(f"{_OPEN}1 []{_CLOSED}", "text", id="where a comma must stand"),
    pytest.param(f"{_OPEN}1[]{_CLOSED}", "text", id="directly behind a number"),
    pytest.param(f"{_OPEN}-[]{_CLOSED}", "text", id="directly behind a minus sign"),
    pytest.param(f"{_OPEN[1:]}{{[]}}{_CLOSED[1:]}", "text", id="where a key must stand"),
    pytest.param(f"[}}{_OPEN}[]{_CLOSED}", "text", id="behind a level that is closed as another kind"),
    pytest.param(f'{{"a":1,"a":{_OPEN[1:]}[]{_CLOSED[1:]}}}', "text", id="behind a key that is given twice"),
    pytest.param(f"[NaN,{_OPEN[1:]}[]{_CLOSED}", "text", id="behind NaN"),
    pytest.param(f'"{_OPEN}["', "json", id="brackets in a text"),
    pytest.param(f'["a\\"{_OPEN}["]', "json", id="brackets in a text behind an escaped quote"),
    pytest.param(f'{_OPEN}"[[[["{_CLOSED}', "json", id="brackets in a text at the deepest level"),
    # A level that is closed is open no more: the levels beside each other are not counted together.
    pytest.param(f"[{','.join(['[[]]'] * OPTION_LEVELS)}]", "json", id="many levels beside each other"),
    pytest.param(f"{_OPEN[1:]}[],[]{_CLOSED[1:]}", "json", id="two levels beside each other at the deepest level"),
]


@pytest.mark.parametrize(("value", "outcome"), STARTS_OF_DEEP_VALUES)
def test_a_value_that_opens_more_levels_than_a_request_holds_is_refused_where_it_starts_as_json(value, outcome):
    if outcome == "refused":
        with pytest.raises(ValueError) as refused:
            _with_a_key_beside(value)
        assert str(refused.value) == NESTED_DEEPER_THAN_A_REQUEST_HOLDS.format(key="key")
        return
    options = _with_a_key_beside(value).engine_options
    assert options == {"first": 1, "key": value if outcome == "text" else json.loads(value)}
    assert type(options["key"]) is (str if outcome == "text" or value.startswith('"') else list)


def test_a_deep_value_of_an_engine_option_has_one_outcome_from_every_caller():
    def from_a_caller(frames: int, value: str) -> str:
        """What from_args does with ``value`` when ``frames`` more calls lie above the one that makes it."""
        if frames:
            return from_a_caller(frames - 1, value)
        try:
            return _with_a_key_beside(value).engine_options_json
        except ValueError as refused:
            return str(refused)

    lists = NESTED_VALUES["lists"]
    refused = NESTED_DEEPER_THAN_A_REQUEST_HOLDS.format(key="key")
    taken = f'{{"first":1,"key":{lists(OPTION_LEVELS)}}}'
    # How deep the parser of the interpreter follows a text depends on the interpreter and on the calls above
    # the one that reads the text. A VALUE of the depths around ten thousand levels is not given to it whole,
    # so the calls above make no difference to what the VALUE becomes.
    for depth in range(9_990, 10_003):
        assert {from_a_caller(frames, lists(depth)) for frames in (0, 1, 2, 3, 7, 50)} == {refused}
    for frames in (0, 1, 2, 3, 7, 50, 300):
        assert from_a_caller(frames, lists(OPTION_LEVELS)) == taken
        assert from_a_caller(frames, lists(OPTION_LEVELS + 1)) == refused


def test_a_json_value_of_an_engine_option_is_read_back_from_its_entry_of_the_mapping(monkeypatch):
    load_json = contract.load_json
    read = []

    def recorded(text):
        read.append(text)
        return load_json(text)

    monkeypatch.setattr(contract, "load_json", recorded)
    made = _made("--fpm-engine-option", "b=[1, 2]", "--fpm-engine-option", "a=two")
    # The VALUE alone, then its entry as it is written. A VALUE that is no JSON is read once.
    assert read == ["[1, 2]", '{"b":[1,2]}', "two"]
    assert made.engine_options_json == '{"a":"two","b":[1,2]}'

    def entry_refused(text):
        if text == '{"b":[1,2]}':
            raise ValueError("the text is nested too deeply")
        return load_json(text)

    # A reader that takes the VALUE alone and not its entry: the option is refused by its name and the key.
    monkeypatch.setattr(contract, "load_json", entry_refused)
    refused = _refused("--fpm-engine-option", "a=two", "--fpm-engine-option", "b=[1, 2]")
    assert refused == NESTED_TOO_DEEPLY.format(key="b")


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("not json", "engine_options_json must be the JSON text of one mapping: "),
        # A key that is given twice is refused, and not read as its last value.
        ('{"a": 1, "a": 2}', "engine_options_json must be the JSON text of one mapping: "),
        ("[1]", "engine_options_json must be the JSON text of one mapping, got '[1]'"),
        ("7", "engine_options_json must be the JSON text of one mapping, got '7'"),
        # NaN and an infinity are no values of JSON, also inside a mapping.
        ('{"a": NaN}', "engine_options_json must be the JSON text of one mapping: NaN is not a JSON value"),
        ('{"a": Infinity}', "engine_options_json must be the JSON text of one mapping: Infinity is not a JSON value"),
        # A value that is no text: the error of the reader is a refusal by the name of the field as well.
        ({"a": 1}, "engine_options_json must be the JSON text of one mapping: "),
        # A mapping that is nested deeper than the parser of the interpreter follows: the words of the reader,
        # and not the error of that parser.
        (
            '{"a": ' + "[" * 100_000 + "]" * 100_000 + "}",
            "engine_options_json must be the JSON text of one mapping: the text is nested too deeply",
        ),
    ],
    ids=["no JSON", "a key twice", "a list", "a number", "NaN", "an infinity", "no text", "100,000 levels"],
)
def test_engine_options_that_are_not_the_text_of_one_mapping_are_refused_by_the_name_of_the_field(tmp_path, text, said):
    # from_args writes the text itself; this is the text a caller of the options put there.
    options = dataclasses.replace(_sglang_options(), engine_options_json=text)

    for read in (
        lambda: options.engine_options,
        options.to_dict,
        options.selfbench_request,
        lambda: build_collection_plan(**_plan_inputs(tmp_path, options=options)),
    ):
        with pytest.raises(ValueError) as refused:
            read()
        assert str(refused.value).startswith(said)


@pytest.mark.parametrize("value", ["0", "-5", "1.5", "ten", "", "1e3", " 600"])
def test_the_time_budget_is_a_positive_number_of_whole_seconds(value):
    # A value that begins with a dash is given with the equals sign, as argparse requires.
    assert (
        _refused(f"--fpm-time-budget={value}")
        == f"--fpm-time-budget must be a positive integer of seconds, got {value!r}"
    )
    assert _made("--fpm-time-budget", "1").time_budget_seconds == 1


@pytest.mark.parametrize("option", [*ALIAS_OF, *REQUEST_OPTIONS])
def test_each_option_is_refused_when_the_fpm_op_is_not_selected(option):
    value = {"--fpm-graph-sizes": ["1"], "--fpm-engine-option": ["a=1"]}.get(option, "1")
    args = argparse.Namespace(ops=["gemm"], **{_dest(option): value})

    with pytest.raises(ValueError) as refused:
        reject_fpm_arguments_without_fpm(args)

    assert str(refused.value) == f"FPM-only arguments require --ops fpm_forward: {option}"
    reject_fpm_arguments_without_fpm(argparse.Namespace(ops=["gemm"], **{_dest(option): None}))
    reject_fpm_arguments_without_fpm(argparse.Namespace(ops=["fpm_forward"], **{_dest(option): value}))


def test_the_trtllm_pilot_honors_none_of_the_options():
    # Its command line therefore refuses each of them by its name, as it refuses every option it does not use
    # (test_fpm_trtllm_campaign.py, ``test_cli_rejects_every_other_supplied_fpm_flag``).
    assert not {_dest(option) for option in (*ALIAS_OF, *REQUEST_OPTIONS)} & trtllm_runner._HONORED_DESTS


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


@pytest.mark.parametrize(
    ("name", "option"),
    [(name, option) for name, _field, option in SELFBENCH_PLAN_FIELDS],
    ids=[name for name, _field, _option in SELFBENCH_PLAN_FIELDS],
)
def test_the_trtllm_plan_refuses_each_field_of_the_request_by_the_option_of_the_command_line(name, option):
    # ``trtllm_plan.build_plan`` names each option that its caller set and the pilot pins. For a field of the
    # request that is the option SELFBENCH_PLAN_FIELDS holds, and the parser of the command line has it.
    assert option in cli._parser()._option_string_actions
    pilot = _trtllm_options()
    # Without an option that sets a field of the request the same options make the pilot's plan.
    assert [getattr(pilot, field) for field, _request_field, _option in SELFBENCH_PLAN_FIELDS] == [None] * 6
    assert [cell.workload_kind for cell in _trtllm_plan(pilot).cells] == ["prefill", "decode"]
    given = _trtllm_options(option, dict(zip(ACCEPTED[::2], ACCEPTED[1::2], strict=True))[option])
    assert getattr(given, name) is not None

    # The field alone, as a caller of the options sets it, and the command line, where one option may set two
    # fields: the option is named, and it is named once.
    alone = dataclasses.replace(pilot, **{name: getattr(given, name)})
    assert _trtllm_refusal(alone) == f"TRT-LLM FPM pins these options; remove {option}"
    assert _trtllm_refusal(given) == f"TRT-LLM FPM pins these options; remove {option}"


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


def _ambiguous(parse, capsys) -> str:
    """What argparse says when ``parse`` ends on an abbreviation that names several options."""
    with pytest.raises(SystemExit) as error:
        parse()
    assert error.value.code == 2
    return capsys.readouterr().err.rpartition("error: ")[2].strip()


def test_two_abbreviations_name_two_options_on_the_dedicated_parser(capsys):
    said = _ambiguous(lambda: _args("--fpm-me"), capsys)
    assert said == "ambiguous option: --fpm-me could match --fpm-measure-power, --fpm-memory-fraction"
    said = _ambiguous(lambda: _args("--fpm-t", "1"), capsys)
    # This parser has the three --fpm-trtllm options, which the abbreviation names beside the TP sizes and the
    # time budget.
    assert said == (
        "ambiguous option: --fpm-t could match --fpm-trtllm-model-snapshot, --fpm-trtllm-bindings, "
        "--fpm-trtllm-sidecar-python, --fpm-tp-sizes, --fpm-time-budget"
    )

    # One letter more names one option.
    assert _args("--fpm-mea").fpm_measure_power is True
    assert _args("--fpm-mem", "0.9").fpm_memory_fraction == "0.9"
    assert _args("--fpm-tp", "1").fpm_tp_sizes == [1]
    assert _args("--fpm-ti", "600").fpm_time_budget == "600"


def _collect_py(monkeypatch, capsys, *argv: str) -> str:
    """What ``collect.py`` says when it refuses the command line ``argv`` before it collects anything."""
    from collector import collect

    monkeypatch.setattr(sys, "argv", ["collect.py", *argv])
    return _ambiguous(collect.main, capsys)


def test_two_abbreviations_name_two_options_on_the_parser_of_collect_py(monkeypatch, capsys):
    said = _collect_py(monkeypatch, capsys, "--fpm-me")
    assert said == "ambiguous option: --fpm-me could match --fpm-measure-power, --fpm-memory-fraction"
    # That parser has no --fpm-trtllm option, so the time budget alone stands beside the TP sizes.
    said = _collect_py(monkeypatch, capsys, "--fpm-t", "1")
    assert said == "ambiguous option: --fpm-t could match --fpm-tp-sizes, --fpm-time-budget"

    # The options reach that parser, which refuses them without the FPM op.
    said = _collect_py(monkeypatch, capsys, "--ops", "gemm", "--fpm-ti", "600", "--fpm-state", "real")
    assert said == "FPM-only arguments require --ops fpm_forward: --fpm-state, --fpm-time-budget"


# ---------------------------------------------------------------------------------------------------------------
# The options of a plan
# ---------------------------------------------------------------------------------------------------------------


def test_the_options_of_a_plan_hold_a_request_field_only_where_its_option_was_given():
    plain = _made().to_dict()
    assert not set(PLAN_KEYS) & set(plain)

    for argv, added in (
        (("--fpm-content", "auto"), {"content": {"source": "auto"}}),
        (("--fpm-content-seed", "s1"), {"content": {"seed": "s1"}}),
        (
            ("--fpm-content", "seeded_token_ids", "--fpm-content-seed", "s1"),
            {"content": {"source": "seeded_token_ids", "seed": "s1"}},
        ),
        (("--fpm-state", "synthetic"), {"state": {"prefill_prefix": "synthetic", "decode_context": "synthetic"}}),
        (("--fpm-time-budget", "600"), {"time_budget_seconds": 600}),
        (("--fpm-engine-option", "key=null"), {"engine_options": {"key": None}}),
    ):
        assert _made(*argv).to_dict() == {**plain, **added}

    assert {key: _made(*ACCEPTED).to_dict()[key] for key in PLAN_KEYS} == {
        "content": {"source": "dataset_text", "seed": "s1"},
        "state": {"prefill_prefix": "real", "decode_context": "real"},
        "time_budget_seconds": 600,
        "engine_options": {"local_control_broadcast": False},
    }
    # One kind of cached state alone, as a caller of the options can set it.
    assert dataclasses.replace(_made(), state_decode_context="real").to_dict() == {
        **plain,
        "state": {"decode_context": "real"},
    }


def test_the_context_length_keeps_its_key_in_the_options_of_a_plan():
    saved = _made("--fpm-context-length", "4096").to_dict()

    assert saved == _made("--fpm-max-model-len", "4096").to_dict()
    assert saved["vllm_max_model_len"] == 4096
    assert not {"context_length", "max_model_len", "graph_policy", "memory_fraction"} & set(saved)
    # The policy stands where a plan holds it, under the word of the alias.
    assert _made("--fpm-graph-policy", "engine").to_dict()["prefill_sampling"]["cudagraph_policy"] == "runtime"
    assert _made("--fpm-memory-fraction", "0.9").to_dict()["gpu_memory_utilization"] == 0.9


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


# The key that each request option adds to the options of a plan.
PLAN_KEY_OF = {
    "--fpm-content": "content",
    "--fpm-content-seed": "content",
    "--fpm-state": "state",
    "--fpm-time-budget": "time_budget_seconds",
    "--fpm-engine-option": "engine_options",
}


@pytest.mark.parametrize(("option", "value"), list(zip(ACCEPTED[::2], ACCEPTED[1::2], strict=True)))
def test_a_request_option_changes_the_options_of_a_plan_and_its_hash_and_nothing_else(tmp_path, option, value):
    plan, plain = _plan(tmp_path, option, value), _plan(tmp_path)

    assert plan.sha256 != plain.sha256 == SGLANG_PLAN_SHA256
    assert plan.options == _sglang_options(option, value)
    assert plan.cells == plain.cells
    saved, plain_saved = plan.to_dict(), plain.to_dict()
    assert set(saved["options"]) - set(plain_saved["options"]) == {PLAN_KEY_OF[option]}
    # The time budget, like each of the others, is that one key: no part of the plan outside its options moves.
    for document in (saved, plain_saved):
        del document["sha256"], document["options"]
    assert saved == plain_saved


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

    # A refusal of the plan ends the command with its text.
    with pytest.raises(SystemExit) as error:
        cli.main(_cli_argv(tmp_path, "--fpm-graph-policy", "engine", *versions, "--fpm-state", "synthetic"))
    assert error.value.code == 2
    assert "state.prefill_prefix = synthetic is not supported" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------------------
# A backend outside the registry
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("option", "value"), list(zip(ACCEPTED[::2], ACCEPTED[1::2], strict=True)))
def test_a_vllm_plan_refuses_each_option_that_sets_a_field_of_the_request(tmp_path, option, value):
    assert list(BACKENDS) == ["sglang"]
    inputs = _plan_inputs(tmp_path, backend="vllm", options=_sglang_options(option, value))

    with pytest.raises(ValueError) as refused:
        build_collection_plan(**inputs)

    assert str(refused.value) == (
        f"{option} is not supported with --backend vllm: only the cells of a backend that is run through the "
        "self-benchmark request (sglang) read what it sets"
    )


@pytest.mark.parametrize(
    ("name", "field", "option"), SELFBENCH_PLAN_FIELDS, ids=[row[0] for row in SELFBENCH_PLAN_FIELDS]
)
def test_a_vllm_plan_refuses_each_field_of_the_request_that_is_set_in_its_options(tmp_path, name, field, option):
    value = {"time_budget_seconds": 600, "engine_options_json": "{}"}.get(name, "auto")
    options = dataclasses.replace(_options(), **{name: value})

    with pytest.raises(ValueError, match=f"^{option} is not supported with --backend vllm: "):
        build_collection_plan(**_plan_inputs(tmp_path, backend="vllm", options=options))
    # The same options make a plan of a backend of the registry, which reads the field.
    assert build_collection_plan(**_plan_inputs(tmp_path, options=options)).options.selfbench_request() == {
        field: {} if name == "engine_options_json" else value
    }


def test_a_vllm_plan_refuses_a_field_that_is_set_to_an_empty_value(tmp_path):
    # A field is set when its option was given, whatever the value. A vLLM plan that took the empty seed for no
    # seed would hold it in its options and get another hash than the plan without the option.
    for options in (_sglang_options("--fpm-content-seed", ""), dataclasses.replace(_options(), content_seed="")):
        assert options.selfbench_flags() == ("--fpm-content-seed",)
        assert options.to_dict()["content"] == {"seed": ""}
        with pytest.raises(ValueError, match="^--fpm-content-seed is not supported with --backend vllm: "):
            build_collection_plan(**_plan_inputs(tmp_path, backend="vllm", options=options))

    empty = dataclasses.replace(_options(), time_budget_seconds=0, state_prefill_prefix="")
    assert empty.selfbench_flags() == ("--fpm-time-budget", "--fpm-state")
    assert empty.selfbench_request() == {"run.time_budget_seconds": 0, "state.prefill_prefix": ""}


def test_a_vllm_plan_names_every_refused_option_once(tmp_path):
    # --fpm-state sets two fields of the request and is named once.
    options = _sglang_options("--fpm-state", "real", "--fpm-content", "auto", "--fpm-time-budget", "600")

    with pytest.raises(ValueError) as refused:
        build_collection_plan(**_plan_inputs(tmp_path, backend="vllm", options=options))

    assert str(refused.value) == (
        "--fpm-time-budget, --fpm-content, --fpm-state are not supported with --backend vllm: only the cells of a "
        "backend that is run through the self-benchmark request (sglang) read what they set"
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


def test_the_texts_of_the_refused_request_fields_are_those_of_the_sglang_rules(tmp_path):
    assert _plan_refusal(tmp_path, "--fpm-time-budget", "59") == (
        "run.time_budget_seconds = 59 is not supported: the time budget of an SGLang run is counted from the start "
        "of the launcher and holds the build of the engine, so the smallest accepted value is 60 seconds"
    )
    assert _plan_refusal(tmp_path, "--fpm-state", "synthetic") == (
        "state.prefill_prefix = synthetic is not supported: the benchmark stages real cached state only "
        "(accepted: auto, real)"
    )
    assert _plan_refusal(tmp_path, "--fpm-engine-option", "numa_bind=true") == (
        "engine.options.sglang does not accept the option numa_bind: an SGLang cell takes local_control_broadcast only"
    )
    assert _plan_refusal(tmp_path, "--fpm-engine-option", "local_control_broadcast=true") == (
        "engine.options.sglang.local_control_broadcast = true is not supported: only false, SGLang's default, is "
        "accepted for now, because a published row has no column for this mode and the cell id does not cover it, "
        "so rows measured with local control broadcast on would carry the same cell id and row labels as rows "
        "measured with it off, and because no cell with it on has been collected and validated through the "
        "collector (see DEP cells in the collector README)"
    )


def test_each_kind_of_cached_state_is_held_against_its_own_rule(tmp_path):
    table = _sglang_table()
    for name, field in (
        ("state_prefill_prefix", "state.prefill_prefix"),
        ("state_decode_context", "state.decode_context"),
    ):
        options = dataclasses.replace(_sglang_options(), **{name: "synthetic"})

        with pytest.raises(ValueError) as refused:
            build_collection_plan(**_plan_inputs(tmp_path, options=options))

        assert str(refused.value) == contract.capability_refusal(table, field, "synthetic")
        assert str(refused.value).startswith(f"{field} = synthetic is not supported")


@pytest.mark.parametrize(
    "argv",
    [
        ("--fpm-state", "real"),
        ("--fpm-state", "auto"),
        ("--fpm-content", "auto"),
        ("--fpm-content", "dataset_text"),
        # Seeded token ids are refused for a model with expert layers alone.
        ("--fpm-content", "seeded_token_ids"),
        ("--fpm-content-seed", "s1"),
        # The smallest time budget the table accepts, and budgets above it.
        ("--fpm-time-budget", "60"),
        ("--fpm-time-budget", "600"),
        ("--fpm-time-budget", str(contract.DEFAULT_TIME_BUDGET_SECONDS + 1)),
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


# FAKE models between the two tests for expert layers: the planner plans each as a dense model, and SGLang's
# rule finds an expert key in its config. The planner asks for an expert count above 1 in the decoder part it
# resolves; SGLang takes any truthy expert key, on the top of the config and in the text part it chooses.
_DENSE_DECODER = {key: value for key, value in DENSE_CONFIG.items() if key != "architectures"}
BETWEEN_THE_TWO_TESTS = {
    "a truthy key that is no count": {**DENSE_CONFIG, "moe_intermediate_size": 1024},
    "an expert count of 1": {**DENSE_CONFIG, "num_experts": 1},
    "a key inside language_config": {**DENSE_CONFIG, "language_config": {"num_local_experts": 8}},
    "a key inside thinker_config.text_config": {**DENSE_CONFIG, "thinker_config": {"text_config": {"num_experts": 8}}},
    "a key on top of a dense text_config": {
        "architectures": DENSE_CONFIG["architectures"],
        "num_experts": 4,
        "text_config": _DENSE_DECODER,
    },
}


@pytest.mark.parametrize("document", list(BETWEEN_THE_TWO_TESTS.values()), ids=list(BETWEEN_THE_TWO_TESTS))
def test_the_expert_layers_of_a_model_are_what_sglangs_own_rule_finds_in_its_config(tmp_path, document):
    # The planner plans the model as a dense one, and the table is asked as the pod asks it, for a model with
    # expert layers.
    path = tmp_path / "between.json"
    path.write_text(json.dumps(document))
    model = {"model_config_path": str(path)}

    plan = _plan(tmp_path, **model)
    assert not plan.capability.is_moe
    assert {cell.parallel_strategy for cell in plan.cells} == {"single", "tp"}
    assert rules.has_expert_layers(plan.capability.model_config.payload)

    facts = contract.capability_facts(has_expert_layers=True)
    text = contract.capability_refusal(_sglang_table(), "content.source", "seeded_token_ids", facts)
    assert text.startswith("content.source = seeded_token_ids is not supported for a model with expert layers")
    assert _plan_refusal(tmp_path, "--fpm-content", "seeded_token_ids", **model) == text
    assert _plan(tmp_path, "--fpm-content", "dataset_text", **model).cells


def test_an_sglang_plan_takes_the_default_of_its_one_engine_option_and_nothing_else(tmp_path):
    # The one option of an SGLang cell is accepted at SGLang's default, as the word and as no value.
    for text, value in (("false", False), ("null", None)):
        plan = _plan(tmp_path, "--fpm-engine-option", f"local_control_broadcast={text}")
        assert plan.to_dict()["options"]["engine_options"] == {"local_control_broadcast": value}

    broadcast = contract.capability_refusal(
        _sglang_table(), "engine.options", {"sglang": {"local_control_broadcast": True}}
    )
    assert "only false, SGLang's default, is accepted" in broadcast
    assert _plan_refusal(tmp_path, "--fpm-engine-option", "local_control_broadcast=true") == broadcast
    for text in ("1", "yes", '"false"', "0"):
        refused = _plan_refusal(tmp_path, "--fpm-engine-option", f"local_control_broadcast={text}")
        assert refused.startswith("engine.options.sglang.local_control_broadcast = ")
        assert refused.endswith(broadcast.partition(" is not supported: ")[2])
    # Every other key, beside the one or alone.
    for entries in (("numa_bind=true",), ("local_control_broadcast=false", "numa_bind=true")):
        argv = [argument for entry in entries for argument in ("--fpm-engine-option", entry)]
        assert _plan_refusal(tmp_path, *argv).startswith("engine.options.sglang does not accept the option numa_bind")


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


# What no request can hold, as a caller of the options can give it, and the field the reader names.
UNREADABLE = [
    ({"fpm_state": "fabricated"}, "state.prefill_prefix"),
    ({"fpm_content": "words"}, "content.source"),
    ({"fpm_content_seed": ""}, "content.seed"),
    ({"fpm_content_seed": 7}, "content.seed"),
]


@pytest.mark.parametrize(("values", "field"), UNREADABLE, ids=[field for _values, field in UNREADABLE])
def test_a_value_no_request_can_hold_is_the_error_of_the_reader_and_no_refusal_of_the_backend(tmp_path, values, field):
    block, _dot, key = field.partition(".")
    document = _sglang_request()
    document[block] = {key: next(iter(values.values()))}
    with pytest.raises(ValueError) as unreadable:
        contract.read_request(document)
    assert str(unreadable.value).startswith(f"request.{field}: ")

    with pytest.raises(ValueError) as refused:
        build_collection_plan(**_plan_inputs(tmp_path, options=_options(**values)))

    assert str(refused.value) == str(unreadable.value)


def test_a_time_budget_no_request_can_hold_is_the_error_of_the_reader(tmp_path):
    options = dataclasses.replace(_sglang_options(), time_budget_seconds=0)

    with pytest.raises(ValueError, match=r"^request\.run\.time_budget_seconds: "):
        build_collection_plan(**_plan_inputs(tmp_path, options=options))


def test_what_the_options_ask_of_the_request_is_refused_behind_the_model_and_the_cells(tmp_path):
    asked = ("--fpm-state", "synthetic")

    # A KV-cache label the table refuses stands before it, and so does what the options themselves lack.
    assert "--fpm-kv-cache-dtypes int8" in _plan_refusal(tmp_path, *asked, "--fpm-kv-cache-dtypes", "int8")
    with pytest.raises(ValueError, match="requires --fpm-prefill-cudagraph-policy runtime"):
        build_collection_plan(**_plan_inputs(tmp_path, options=_made("--backend", "sglang", *asked)))
    assert _plan_refusal(tmp_path, *asked).startswith("state.prefill_prefix = synthetic")
    # So does the architecture the backend refuses, the last refusal of a model.
    presets = ("--fpm-parallel-presets", "tep")
    refused = _plan_refusal(tmp_path, *presets, *asked, inputs_of=_glm_plan_inputs)
    assert refused.startswith("SGLang FPM collection does not support the architecture GlmMoeDsaForCausalLM")


def test_a_plan_with_several_refused_request_fields_names_the_first_field_of_a_request(tmp_path):
    engine_option, state = ("--fpm-engine-option", "numa_bind=true"), ("--fpm-state", "synthetic")
    content, presets = ("--fpm-content", "seeded_token_ids"), ("--fpm-parallel-presets", "tep")

    # The fields are held in the order a request names them, whatever the order of the command line: the
    # engine options, the content, the cached state of a prefill point, that of a decode point.
    for argv in ((*engine_option, *state), (*state, *engine_option)):
        assert _plan_refusal(tmp_path, *argv).startswith("engine.options.sglang does not accept the option numa_bind")
    refused = _plan_refusal(tmp_path, *presets, *state, *content, inputs_of=_moe_plan_inputs)
    assert refused.startswith("content.source = seeded_token_ids is not supported for a model with expert layers")
    assert _plan_refusal(tmp_path, *state).startswith("state.prefill_prefix = synthetic is not supported")


def test_the_request_fields_are_held_against_the_table_with_the_facts_of_every_cell(tmp_path, monkeypatch):
    asked = []
    facts_of = contract.capability_facts

    def recorded(**facts):
        asked.append(facts)
        return facts_of(**facts)

    monkeypatch.setattr(sglang_backend.selfbench_contract, "capability_facts", recorded)

    # The default presets of a model with expert layers plan cells of one rank and DEP cells of two.
    plan = _plan(tmp_path, "--fpm-time-budget", "600", "--fpm-content", "dataset_text", inputs_of=_moe_plan_inputs)
    assert sorted({cell.topology.dp for cell in plan.cells}) == [1, 2]
    # The first question of every plan is that of its graphs and its points, whose rows depend on whether the
    # plan measures power alone.
    of_the_options = {"power_window": False}
    assert asked == [
        of_the_options,
        *(
            {"ranks": ranks, "has_expert_layers": True, "power_window": False}
            for _field in range(2)
            for ranks in (1, 2)
        ),
    ]

    asked.clear()
    _plan(tmp_path, "--fpm-content-seed", "s1")
    assert asked == [of_the_options, {"ranks": 1, "has_expert_layers": False, "power_window": False}]
    # Options that ask nothing of the request ask the table nothing more.
    asked.clear()
    _plan(tmp_path)
    assert asked == [of_the_options]


def test_the_backend_checks_a_plan_without_options_as_it_does_with_options_that_ask_nothing(tmp_path):
    plan = _plan(tmp_path)
    checked = {
        "backend_version": "0.5.23",
        "capability": plan.capability,
        "execution": LEGACY_EXECUTION_IDENTITY,
        "topologies": tuple(cell.topology for cell in plan.cells),
    }
    backend = selfbench_backend("sglang")

    assert backend.check_plan(**checked) is None
    assert backend.check_plan(options=_sglang_options(), **checked) is None
    with pytest.raises(ValueError, match="^state.prefill_prefix = synthetic is not supported"):
        backend.check_plan(options=_sglang_options("--fpm-state", "synthetic"), **checked)
    # A plan without a topology has no cell, and what its options ask of the request is held all the same.
    with pytest.raises(ValueError, match="^state.prefill_prefix = synthetic is not supported"):
        backend.check_plan(options=_sglang_options("--fpm-state", "synthetic"), **{**checked, "topologies": ()})


def test_an_sglang_plan_asks_for_the_engines_own_graphs_under_either_name(tmp_path):
    without_power = contract.capability_facts()
    table_text = contract.capability_refusal(_sglang_table(), "engine.graphs.policy", "explicit", without_power)

    def refusal(*argv: str) -> str:
        with pytest.raises(ValueError) as refused:
            build_collection_plan(**_plan_inputs(tmp_path, options=_made("--backend", "sglang", *argv)))
        return str(refused.value)

    # The default of the option is explicit for SGLang as for every backend, and the table refuses it.
    assert refusal() == refusal("--fpm-graph-policy", "explicit") == table_text
    with_the_alias = build_collection_plan(
        **_plan_inputs(tmp_path, options=_made("--backend", "sglang", "--fpm-prefill-cudagraph-policy", "runtime"))
    )
    assert _plan(tmp_path).sha256 == with_the_alias.sha256 == SGLANG_PLAN_SHA256
    # A plan without graphs that measures no power is refused by the same rule, with the text of the table
    # for the word a request of its cells would hold, whatever the policy field of the options holds.
    without_graphs = contract.capability_refusal(_sglang_table(), "engine.graphs.policy", "disabled", without_power)
    assert without_graphs.startswith("SGLang FPM eager collection is supported only with --fpm-measure-power")
    assert without_graphs != table_text
    assert refusal("--fpm-graph-policy", "disabled") == refusal("--fpm-enforce-eager") == without_graphs
    assert refusal("--fpm-graph-policy", "engine", "--fpm-enforce-eager") == without_graphs
