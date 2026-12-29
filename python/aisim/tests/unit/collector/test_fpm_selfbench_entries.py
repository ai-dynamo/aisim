# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of what a variable of an operator under a name that a request replaces is for an SGLang plan and for
one SGLang cell. No SGLang, no GPU, no pod.

``selfbench_host.operator_entries`` reads the entries of the deployment inputs of a cell under those names
(``selfbench_contract.RETIRED_ENV_NAMES``) and asks the backend what each one is for the cell
(``SglangBackend.read_cell_entries``, by the table ``sglang_backend._OPERATOR_ENTRIES``): its value goes into the
request of the cell and the entry out of the deployment inputs, it has no effect and stays there, or the cell is
refused for it. The tests hold that for every name, for the six kinds of a cell and for the values of each kind
of entry, and they hold every refusal text whole.

``planner.build_collection_plan`` holds the same variables to the same table when a plan is made
(``selfbench_host.check_plan_entries`` and ``SglangBackend.check_plan_entries``): the entries of the deployment
inputs and, for a plan on Slurm, the names that the environment of the collector holds. The tests hold which
plan is refused, which lines name the variables without an effect and where they are printed, and that a plan
of a backend outside the registry reaches none of it. The two keys of the command that the pod spec can hold
(``selfbench_api.CHANNEL_POD_COMMAND``) are handed to the backend with the variables, and the tests hold which
plan and which cell is refused for one. ``selfbench_host.environment_summary`` gives the record of
a collected cell the retired names that reached its pod from outside the inputs of the plan.

What a name is expected to be is typed in here (``TABLE`` and the names beside it) and is not read from the
table of the backend. Every cell comes from a real collection plan of the backend ``sglang``, made by the
helpers of ``test_fpm_sglang_backend`` and ``test_fpm_sglang_host``: the models, the image name and the limits
of an engine are FAKE there, and named so. A plan is made without the entry that a test is about, and the entry
is handed to ``operator_entries`` or to the cell loop of the runner; where a test hands the cell loop such an
entry, the plan gets the digest of the inputs with it (``_planned_with``). The cluster of the cell loop is the
double of ``test_fpm_selfbench_validation``. No dataset is fetched: an address is text here.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

import pytest
from collector.fpm_forward import cli, config, entry, planner, runner, selfbench_api, selfbench_host, sglang_backend
from collector.fpm_forward.planner import BackendPolicy, build_collection_plan
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_artifact as artifact
from collector.fpm_forward.selfbench_api import EntryReading, OperatorEntry
from collector.model_cases import build_collection_case_plan

from .test_fpm_selfbench_host import _derive, _exports, _files, _planned_with, _render, _start_run_script
from .test_fpm_selfbench_validation import (
    POD,
    PROVENANCE_FILENAME,
    _campaign,
    _cell_folder,
    _edit_file,
    _evidence,
    _files_that_hold,
    _forget,
    _read_from_the_files,
)
from .test_fpm_sglang_backend import (
    BACKEND,
    CELL_CAPS,
    DEPLOYMENT,
    FAKE_IMAGE,
    FAKE_MODEL_CONFIG,
    MODEL,
    POINTS,
    _cell,
    _changed,
    _dep_plan,
    _moe_plan,
    _plan,
    _policy,
    _sglang_plan,
    _with_environment,
    _with_worker_environment,
)
from .test_fpm_sglang_host import MOE_CONFIG, _cli_argv, _moe_plan_inputs, _options, _plan_inputs

pytestmark = pytest.mark.unit

# The three places an operator can set a variable of the pod in, by the words a refusal names them with.
EXTRA_ENV = "K8sConfig.extra_env"
POD_SPEC = "K8sConfig.worker_extra_pod_spec.mainContainer.env"
COLLECTOR = "the environment of the collector"

# The main container of the worker in the pod spec, by the words a refusal names it with, and its two keys that
# give the command of the pod, in the order in which a refusal names them.
POD_COMMAND = "K8sConfig.worker_extra_pod_spec.mainContainer"
COMMAND_KEYS = ("args", "command")

# A value that stands in no text of a refusal, and a whole number that stands in no other text.
MARKER = "zq7marker"
CAP_MARKER = "987654321"


# ---------------------------------------------------------------------------------------------------------------
# What each name is for a cell, typed in here
# ---------------------------------------------------------------------------------------------------------------

# The names that a request replaces, in the order of the contract.
NAMES = (
    "DYN_BENCHMARK_MODE",
    "DYN_BENCHMARK_POINTS_FILE",
    "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES",
    "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES",
    "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES",
    "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES",
    "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES",
    "DYN_BENCHMARK_MAX_BATCH_SIZE",
    "DYN_BENCHMARK_PREFILL_GRANULARITY",
    "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY",
    "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY",
    "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY",
    "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY",
    "DYN_BENCHMARK_COLLECT_IMBALANCED",
    "DYN_FPM_BENCH_COLLECT_IMBALANCED",
    "DYN_BENCHMARK_RANDOMIZE_KDA_STATE",
    "DYN_BENCHMARK_HYBRID_LIVE_STATE",
    "DYN_BENCHMARK_WARMUP_ITERATIONS",
    "DYN_BENCHMARK_OUTPUT_PATH",
    "DYN_FPM_BENCHMARK_OUTPUT_PATH",
    "DYN_BENCHMARK_TIMEOUT",
    "DYN_BENCHMARK_POWER_WINDOW_S",
    "DYN_BENCH_CONTENT_SEED",
    "DYN_BENCH_PREFILL_CONTENT",
    "DYN_BENCH_POOL_TAG",
    "DYN_BENCH_PREFILL_REAL_SEED",
    "DYN_BENCH_KV_WARMUP",
    "DYN_BENCH_KV_WARMUP_DATASET",
    "DYN_BENCH_KV_WARMUP_SHA256",
    "DYN_BENCH_KV_WARMUP_CACHE_DIR",
    "DYN_BENCH_GIANT_KV_REPEATS",
    "DYN_BENCH_GIANT_KV_THRESHOLD",
    "DYN_FPM_GC_POLICY",
    "DYN_FPM_GC_FREEZE_INTERVAL_S",
    "DYN_FPM_WORKER_ID",
    "DYN_FORWARDPASS_METRIC_PORT",
    "DYN_BENCHMARK_TIMING_SOURCE",
)

# The kinds of a cell: the points of a formal run, of a smoke or of a points file, for the prefill or the decode
# phase. A points file has no smoke.
KINDS = ("FP", "SP", "FD", "SD", "PP", "PD")
# The two FAKE models: one without and one with expert layers.
DENSE, MOE = "dense", "moe"
MODELS = (DENSE, MOE)


class Taken(NamedTuple):
    """The value of the entry goes into the request, and the entry out of the deployment inputs."""

    field: str
    value: Any


class Refused(NamedTuple):
    """The cell is refused, with one sentence that names the entry, the reason and what to do."""

    reason: str
    way: str = "Remove it"


class RefusedAtLoad(NamedTuple):
    """The deployment inputs are refused as the collector loads them for a cell of every backend, with this text."""

    text: str


# The entry has no effect in the cell and stays in the deployment inputs.
IGNORED = "ignored"


class Line(NamedTuple):
    """What an entry of ``K8sConfig.extra_env`` under ``name`` with ``value`` is, for some kinds and models."""

    name: str
    value: str
    outcome: Any
    kinds: tuple[str, ...] = KINDS
    models: tuple[str, ...] = MODELS


TABLE: list[Line] = []


def _lines(names, values, outcome, *, kinds=KINDS, models=MODELS) -> None:
    for name in names:
        for value in values:
            TABLE.append(Line(name, value, outcome, tuple(kinds), tuple(models)))


# Nothing of an SGLang cell reads these names: the request, the collector's argument list or the launcher
# decides what each one stood for. No value is looked at.
WITHOUT_EFFECT = (
    "DYN_BENCHMARK_MODE",
    "DYN_BENCHMARK_POINTS_FILE",
    "DYN_BENCHMARK_WARMUP_ITERATIONS",
    "DYN_BENCHMARK_OUTPUT_PATH",
    "DYN_BENCHMARK_TIMEOUT",
    "DYN_FPM_GC_POLICY",
    "DYN_FPM_GC_FREEZE_INTERVAL_S",
    "DYN_BENCHMARK_TIMING_SOURCE",
)
_lines(WITHOUT_EFFECT, ("abc", "-1", ""), IGNORED)

# The six caps: the cap of ``workload.points.caps``, its minimum, its name in a refusal, and what the entry is
# in each kind of ``KINDS``, in that order. L: the collector's argument list sets the cap, and the entry is not
# looked at. V: the value is held to the rule of a cap, and the cell does not use it. T: the value is the cap.
CAPS = {
    "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES": ("prefill_new_token_samples", 2, "prefill_max_new_token_samples", "LLVVVV"),
    "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES": (
        "prefill_cached_token_samples",
        2,
        "prefill_max_kv_read_token_samples",
        "LLVVLV",
    ),
    "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES": ("prefill_batch_size_samples", 1, "prefix_max_batch_size_samples", "TLVVVV"),
    "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES": (
        "decode_context_token_samples",
        2,
        "decode_max_kv_read_token_samples",
        "VVTLVV",
    ),
    "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES": ("decode_batch_size_samples", 2, "decode_max_batch_size_samples", "VVTLVV"),
    "DYN_BENCHMARK_MAX_BATCH_SIZE": ("decode_max_batch_size", 1, "benchmark_max_batch_size", "VVTTVV"),
}
# Every spelling that Python reads as an integer, with the integer; the last one is a digit of another script.
WHOLE_NUMBERS = (("5", 5), ("+5", 5), (" 5 ", 5), ("05", 5), ("5_0", 50), ("\u0665", 5))
NO_WHOLE_NUMBERS = ("5.0", "abc", "0x10", "")
for _name, (_cap, _minimum, _record, _by_kind) in CAPS.items():
    _way = f"Give a whole number of at least {_minimum}, or remove it"
    for _kind_of_cell, _letter in zip(KINDS, _by_kind, strict=True):
        if _letter == "L":
            _lines([_name], ("abc", "0", "5"), IGNORED, kinds=[_kind_of_cell])
            continue
        for _text, _number in (*WHOLE_NUMBERS, (str(_minimum), _minimum)):
            _outcome = Taken(f"workload.points.caps.{_cap}", _number) if _letter == "T" else IGNORED
            _lines([_name], [_text], _outcome, kinds=[_kind_of_cell])
        _lines([_name], NO_WHOLE_NUMBERS, Refused("its value is not an integer", _way), kinds=[_kind_of_cell])
        _lines(
            [_name],
            sorted({str(_minimum - 1), "0", "-3"}),
            Refused(f"sample caps: {_record} must be >= {_minimum}", _way),
            kinds=[_kind_of_cell],
        )

# The step of an axis is not a setting of an SGLang cell, whatever the value: the cap of the same axis is.
GRANULARITY = {
    "DYN_BENCHMARK_PREFILL_GRANULARITY": "prefill_new_token_samples",
    "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY": "prefill_cached_token_samples",
    "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY": "prefill_batch_size_samples",
    "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY": "decode_context_token_samples",
    "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY": "decode_batch_size_samples",
}


def _no_step(cap: str) -> Refused:
    return Refused(
        f"it is not supported: an SGLang cell is given the number of samples of an axis ({cap}) and not its step"
    )


for _name, _cap in GRANULARITY.items():
    _lines([_name], ("64", MARKER, ""), _no_step(_cap))

# The switches. A word is read without the blanks at its ends and in lower case.
TRUE_WORDS = ("1", "true", " Yes ", "ON")
FALSE_WORDS = ("0", "false", "no", " Off ")
NO_BOOLEANS = ("", "maybe", "2")
SWITCH_WAY = "Remove it, or set it to 0"
UNEQUAL_REQUESTS = "every request of a point is the same here"
# Three switches ask for something only with a word that switches them on; every other value is off.
SWITCHES = {
    "DYN_BENCHMARK_COLLECT_IMBALANCED": UNEQUAL_REQUESTS,
    "DYN_BENCHMARK_RANDOMIZE_KDA_STATE": "every decode context here is computed by real requests",
    "DYN_BENCHMARK_HYBRID_LIVE_STATE": "models with a recurrent state are refused",
}
for _name, _why in SWITCHES.items():
    _lines([_name], TRUE_WORDS, Refused(f"it is not supported: {_why}", SWITCH_WAY))
    _lines([_name], (*FALSE_WORDS, *NO_BOOLEANS), IGNORED)
# The fourth takes a boolean and nothing else.
NO_BOOLEAN = "its value is not a boolean (1, true, yes, on, 0, false, no, off)"
_lines(
    ["DYN_FPM_BENCH_COLLECT_IMBALANCED"], TRUE_WORDS, Refused(f"it is not supported: {UNEQUAL_REQUESTS}", SWITCH_WAY)
)
_lines(["DYN_FPM_BENCH_COLLECT_IMBALANCED"], FALSE_WORDS, IGNORED)
_lines(["DYN_FPM_BENCH_COLLECT_IMBALANCED"], NO_BOOLEANS, Refused(NO_BOOLEAN, SWITCH_WAY))

# The collector names the result file of a cell, and no entry does: not with the collector's own path either.
RESULT_FILE = Refused(
    "conflicting FPM environment value for DYN_FPM_BENCHMARK_OUTPUT_PATH",
    "Remove it; the collector names the result file of a cell",
)
_lines(["DYN_FPM_BENCHMARK_OUTPUT_PATH"], ("/results/benchmark.json", "/elsewhere/benchmark.json", ""), RESULT_FILE)
POWER_WINDOW = Refused(
    "the power window must be supplied through --fpm-measure-power",
    "Remove it; --fpm-measure-power of the plan decides whether a cell measures power",
)
_lines(["DYN_BENCHMARK_POWER_WINDOW_S"], ("5", ""), POWER_WINDOW)

# The seed is text and is taken as it is given.
for _seed in ("7", "0", " a b "):
    _lines(["DYN_BENCH_CONTENT_SEED"], [_seed], Taken("content.seed", _seed))
_lines(
    ["DYN_BENCH_CONTENT_SEED"],
    # The second value has no UTF-8 form.
    ("", "a\udcffb"),
    Refused("the seed must be a non-empty UTF-8 string", "Give a seed, or remove it for the seed 0"),
)
_lines(
    ["DYN_BENCH_CONTENT_SEED"],
    # A tab, a line feed, a carriage return, and the last character below the blank.
    ("a\tb", "a\nb", "a\rb", "a\x1fb"),
    Refused(
        "collection control DYN_BENCH_CONTENT_SEED requires one literal string value",
        "Give a seed without a control character",
    ),
)

# The content word: two words, each read exactly as it is written.
NO_SEEDED_IDS_WITH_EXPERT_LAYERS = Refused(
    "the launcher does not support seeded token ids for a model with expert layers, whose cells send dataset text"
)
_lines(["DYN_BENCH_PREFILL_CONTENT"], ["random"], Taken("content.source", "seeded_token_ids"), models=[DENSE])
_lines(["DYN_BENCH_PREFILL_CONTENT"], ["random"], NO_SEEDED_IDS_WITH_EXPERT_LAYERS, models=[MOE])
_lines(["DYN_BENCH_PREFILL_CONTENT"], ["sharegpt_chain"], Taken("content.source", "dataset_text"))
_lines(["DYN_BENCH_PREFILL_CONTENT"], [""], IGNORED)
_lines(
    ["DYN_BENCH_PREFILL_CONTENT"],
    ("sharegpt", "RANDOM", " random ", "auto", MARKER),
    Refused(
        "the launcher does not support its value (accepted: random, sharegpt_chain)",
        "Give one of the two words, or --fpm-content",
    ),
)

NOT_SUPPORTED = Refused("it is not supported")
_lines(["DYN_BENCH_POOL_TAG"], [""], IGNORED)
_lines(["DYN_BENCH_POOL_TAG"], ["tag", MARKER], NOT_SUPPORTED)
_lines(["DYN_BENCH_GIANT_KV_REPEATS", "DYN_BENCH_GIANT_KV_THRESHOLD"], ("3", "x", ""), NOT_SUPPORTED)

# The two state switches: a word that switches real cached state on is the word ``real`` of the request, a word
# that switches it off refuses the cell, and the collector loads no other word for a cell of any backend.
STATE = {"DYN_BENCH_PREFILL_REAL_SEED": "state.prefill_prefix", "DYN_BENCH_KV_WARMUP": "state.decode_context"}
for _name, _field in STATE.items():
    _lines([_name], ("on", "1", "true", "ON", "True"), Taken(_field, "real"))
    _lines(
        [_name],
        ("off", "0", "false", "OFF"),
        Refused("the launcher stages real cached state only (accepted: on, 1, true)", "Remove it, or set it to on"),
    )
    _lines(
        [_name],
        ("auto", "yes", " on ", ""),
        RefusedAtLoad(f"{_name} must be a literal on/off, 1/0 or true/false string"),
    )

# The three names of the text dataset. A cell of the model without expert layers sends seeded token ids unless
# something asks for dataset text, and reads no dataset: no value is looked at.
DIGEST = "ab" * 32
_lines(
    ["DYN_BENCH_KV_WARMUP_DATASET"],
    (f"https://user:pw@host.invalid/f.json?sig={MARKER}", "/data/f.json", ""),
    IGNORED,
    models=[DENSE],
)
_lines(["DYN_BENCH_KV_WARMUP_SHA256"], ("ABC", DIGEST, ""), IGNORED, models=[DENSE])
_lines(["DYN_BENCH_KV_WARMUP_CACHE_DIR"], ("relative/cache", ""), IGNORED, models=[DENSE])


def _dataset(**given: str) -> Taken:
    return Taken("content.dataset", {"uri": None, "sha256": None, "cache_dir": None, **given})


# A cell of the model with expert layers sends dataset text. An empty value sets nothing.
QUERY_STRING = Refused(
    "the address of the dataset carries a query string, which the request of every cell would hold in clear",
    "Put the file into the pod and give its path, or put it into the cache folder under its own name and give the "
    "address without the query string",
)
USER_INFORMATION = Refused(
    "the address of the dataset carries user information before the host, which the request of every cell would "
    "hold in clear",
    "Put the file into the pod and give its path, or put it into the cache folder under its own name and give the "
    "address without the user information",
)
NO_DIGEST = Refused(
    "its value is not a SHA-256 as a request holds it: 64 hexadecimal digits in lower case",
    "Give the digest in that form, or remove it",
)
_lines(["DYN_BENCH_KV_WARMUP_DATASET"], ["/data/f.json"], _dataset(uri="/data/f.json"), models=[MOE])
_lines(["DYN_BENCH_KV_WARMUP_DATASET"], [f"https://host.invalid/f.json?sig={MARKER}"], QUERY_STRING, models=[MOE])
_lines(["DYN_BENCH_KV_WARMUP_DATASET"], [f"https://{MARKER}:pw@host.invalid/f.json"], USER_INFORMATION, models=[MOE])
_lines(["DYN_BENCH_KV_WARMUP_SHA256"], [DIGEST], _dataset(sha256=DIGEST), models=[MOE])
# What is no digest in that form: upper case, 62 digits, a blank before the digits, 65 digits, and another text.
_lines(
    ["DYN_BENCH_KV_WARMUP_SHA256"],
    (DIGEST.upper(), DIGEST[:-2], f" {DIGEST}", f"{DIGEST}0", MARKER),
    NO_DIGEST,
    models=[MOE],
)
# The folder is taken as it is given, with the blanks at its ends.
for _folder in ("/cache", "relative/cache", " /cache "):
    _lines(["DYN_BENCH_KV_WARMUP_CACHE_DIR"], [_folder], _dataset(cache_dir=_folder), models=[MOE])
_lines(
    ["DYN_BENCH_KV_WARMUP_DATASET", "DYN_BENCH_KV_WARMUP_SHA256", "DYN_BENCH_KV_WARMUP_CACHE_DIR"],
    [""],
    IGNORED,
    models=[MOE],
)

# The label is text and is taken as it is given, blanks and tabs too.
for _label in ("label-of-the-operator", " a\tb "):
    _lines(["DYN_FPM_WORKER_ID"], [_label], Taken("run.label", _label))
_lines(["DYN_FPM_WORKER_ID"], [""], Refused("its value is empty", "Give a label, or remove it"))

# The port of the metrics endpoint is a public control of the collector, and nothing of an SGLang cell reads it.
# The collector starts no cell of any backend with a value that is no port, and says so with its own words.
PORT_WAY = "Give a port from 1 through 65535, or remove it"
NO_PORT = Refused("collection control DYN_FORWARDPASS_METRIC_PORT must be an integer from 1 through 65535", PORT_WAY)
_lines(["DYN_FORWARDPASS_METRIC_PORT"], ("9123", "1", "65535"), IGNORED)
_lines(["DYN_FORWARDPASS_METRIC_PORT"], ("0", "65536", "09123", " 9123", "abc", MARKER, ""), NO_PORT)
_lines(
    ["DYN_FORWARDPASS_METRIC_PORT"],
    ["91\t23"],
    Refused("collection control DYN_FORWARDPASS_METRIC_PORT requires one literal string value", PORT_WAY),
)

# A variable of the collector's environment under one of these names is refused, with the words that say how
# the setting is given; under every other name it has no effect. The words of a cap send the operator to an
# entry where some kind of cell takes the entry as the cap (a T among the letters of ``CAPS``), and say that an
# entry has no effect where no kind of cell does.
NO_SUCH_SETTING = "an SGLang cell has no such setting"
CAP_CARRIER = "the cap is given as an entry of K8sConfig.extra_env under the same name"
CAP_WITHOUT_EFFECT_CARRIER = "an entry of K8sConfig.extra_env under the same name has no effect on an SGLang cell"
DATASET_CARRIER = (
    "the dataset of a cell that sends dataset text is given by entries of K8sConfig.extra_env under the same names"
)
REFUSED_IN_THE_COLLECTOR = {
    **{
        name: CAP_CARRIER if "T" in by_kind else CAP_WITHOUT_EFFECT_CARRIER
        for name, (_cap, _minimum, _record, by_kind) in CAPS.items()
    },
    **dict.fromkeys(GRANULARITY, NO_SUCH_SETTING),
    **dict.fromkeys(SWITCHES, NO_SUCH_SETTING),
    "DYN_FPM_BENCH_COLLECT_IMBALANCED": NO_SUCH_SETTING,
    "DYN_BENCH_CONTENT_SEED": (
        "the seed is given by --fpm-content-seed or as an entry of K8sConfig.extra_env under the same name"
    ),
    "DYN_BENCH_POOL_TAG": NO_SUCH_SETTING,
    "DYN_BENCH_GIANT_KV_REPEATS": NO_SUCH_SETTING,
    "DYN_BENCH_GIANT_KV_THRESHOLD": NO_SUCH_SETTING,
    "DYN_BENCH_KV_WARMUP_DATASET": DATASET_CARRIER,
    "DYN_BENCH_KV_WARMUP_SHA256": DATASET_CARRIER,
    "DYN_BENCH_KV_WARMUP_CACHE_DIR": DATASET_CARRIER,
    "DYN_FPM_WORKER_ID": "the label is given as an entry of K8sConfig.extra_env under the same name",
}
WITHOUT_EFFECT_IN_THE_COLLECTOR = (
    *WITHOUT_EFFECT,
    "DYN_FPM_BENCHMARK_OUTPUT_PATH",
    "DYN_BENCHMARK_POWER_WINDOW_S",
    "DYN_BENCH_PREFILL_CONTENT",
    "DYN_BENCH_PREFILL_REAL_SEED",
    "DYN_BENCH_KV_WARMUP",
    "DYN_FORWARDPASS_METRIC_PORT",
)

POD_SPEC_REASON = "an SGLang cell takes no setting from the pod spec"
POD_SPEC_WAY = (
    "Remove it; a setting that an SGLang cell takes is given as an entry of K8sConfig.extra_env or by --fpm-content, "
    "--fpm-content-seed or --fpm-state"
)
POLICY_REASON = "the backend policy of a cell sets no variable that the request of the cell replaces"
COMMAND_REASON = (
    "the collector writes the whole command of an SGLang cell from the request of the cell, and takes "
    "no word of it from the pod spec"
)
COMMAND_WAY = (
    "Remove it; a setting of the engine is given by an option of the collector where there is one, the share of GPU "
    "memory by --fpm-gpu-memory-utilization, and a variable of the pod as an entry of K8sConfig.extra_env. No "
    "option gives another name for the file of the engine's resolved arguments, a served name other than the model "
    "of the plan, a cap on the new-token samples of a formal prefill cell other than its token budget, or a points "
    "file at a path of the image or of a volume; a cell runs with what the collector sets for each, which "
    'python/aisim/collector/README.md gives under "SGLang cells"'
)
NO_EFFECT_NOTICE = (
    "cell {cell_id}: no effect on this cell: K8sConfig.extra_env sets {names}. An SGLang cell reads none of them, "
    "and its result names each one its pod held."
)


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _hermetic_plans(monkeypatch):
    """Plan without a git checkout and without a memory estimate, so a plan depends on its inputs alone."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)


@pytest.fixture(autouse=True)
def _no_retired_name_in_the_environment(monkeypatch):
    """Take the names that a request replaces out of the environment of a test. A plan of the Slurm executor is
    refused for such a name in the environment of the collector, so no test here depends on the shell that runs
    it; a test that is about such a variable sets it."""
    for name in contract.RETIRED_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _sentence(channel: str, name: str, reason: str, way: str = "Remove it") -> str:
    """The one sentence of a refusal for one entry."""
    return f"{channel} sets {name}: {reason}. {way}."


def _refusal(cell, *sentences: str) -> str:
    """The whole text with which a cell is refused for its entries."""
    return f"cell {cell.cell_id}: " + " ".join(sentences)


def _kind(tmp_path, monkeypatch, kind: str, model: str = DENSE, **options):
    """A plan of ``model`` made without an entry, its cell of ``kind``, and whether the cell is one of a smoke."""
    if kind[0] == "P":
        points = tmp_path / "points.json"
        points.write_text(json.dumps(POINTS))
        options["fpm_benchmark_points_file"] = str(points)
    plan = (_plan if model == DENSE else _moe_plan)(tmp_path, monkeypatch, **options)
    return plan, _cell(plan, {"P": "prefill", "D": "decode"}[kind[1]]), kind[0] == "S"


def _campaign_plan(tmp_path, overrides: dict):
    """The dense plan of the host test on one GPU, a prefill and a decode cell, made without an entry and handed
    to the cell loop as a plan of ``overrides``."""
    folder = tmp_path / "plan"
    folder.mkdir(exist_ok=True)
    plan = build_collection_plan(**_plan_inputs(folder, options=_options(fpm_max_gpus=1)))
    assert [cell.workload_kind for cell in plan.cells] == ["prefill", "decode"]
    return _planned_with(plan, overrides)


def _reference(name: str, value: str) -> dict:
    """An entry as the archive of the deployment inputs holds a private one: the name of a variable of the caller
    and the digest of its value."""
    return {"name": name, "value_from_env": name, "value_sha256": hashlib.sha256(value.encode()).hexdigest()}


def _with_references(monkeypatch, *entries: tuple[str, str]) -> dict:
    """Deployment inputs whose entries are references, with the variable of each one set to its value."""
    for name, value in entries:
        monkeypatch.setenv(name, value)
    return {"K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": [_reference(name, value) for name, value in entries]}}


class _Watched:
    """The backend of the tests, which keeps what ``read_cell_entries`` was handed and what it returned."""

    def __init__(self):
        self.handed: list[list[OperatorEntry]] = []
        self.collector_fields: dict[str, Any] = {}
        self.readings: list[EntryReading] = []

    def __getattr__(self, name: str):
        return getattr(BACKEND, name)

    def read_cell_entries(self, entries, *, plan, cell, collector_fields):
        self.handed.append(list(entries))
        self.collector_fields = dict(collector_fields)
        reading = BACKEND.read_cell_entries(entries, plan=plan, cell=cell, collector_fields=collector_fields)
        self.readings.append(reading)
        return reading


def _read(plan, cell, overrides: dict, *, smoke: bool = False):
    """What ``operator_entries`` returns for ``cell``, and the backend it asked: one reading for each pass."""
    watched = _Watched()
    return selfbench_host.operator_entries(watched, plan, cell, overrides, smoke=smoke), watched


def _refused(plan, cell, overrides: dict, *, smoke: bool = False) -> str:
    """The text with which ``operator_entries`` refuses ``cell``. No error is chained to the refusal, so whoever
    prints it prints this text alone."""
    with pytest.raises(ValueError) as refused:
        selfbench_host.operator_entries(BACKEND, plan, cell, overrides, smoke=smoke)
    assert refused.value.__cause__ is None and refused.value.__context__ is None
    return str(refused.value)


def _found(plan, cell, name: str, value: str, smoke: bool, without: dict):
    """What a literal entry of ``K8sConfig.extra_env`` is for ``cell``, in the form of ``TABLE``.

    ``without`` is the request of the cell without an entry. A ``Taken`` is returned where the backend took the
    value for one field, the entry is gone from the inputs that the request and the render work from, and the
    request is ``without`` with that field; ``IGNORED`` where the backend names the entry as one without an
    effect, the inputs are the given object, and the request is ``without``; the whole text of a refusal; and
    else a text that says what was found.
    """
    overrides = _with_environment((name, value))
    try:
        entries, watched = _read(plan, cell, overrides, smoke=smoke)
    except ValueError as refused:
        return str(refused)
    reading = watched.readings[0]
    request = _derive(plan, cell, overrides, smoke=smoke)[1]
    left = [item["name"] for item in entries.generator_overrides["K8sConfig"]["extra_env"]]
    one_reading_without_a_notice = len(watched.readings) == 1 and entries.notice is None
    if one_reading_without_a_notice and len(entries.request_values) == 1:
        ((field, taken),) = entries.request_values.items()
        as_taken = EntryReading({field: taken}, frozenset({name}), frozenset(), frozenset())
        if reading == as_taken and left == [] and request == _changed(without, field, taken):
            return Taken(field, taken)
    as_ignored = EntryReading({}, frozenset(), frozenset({name}), frozenset())
    kept = entries.generator_overrides is overrides and left == [name]
    if one_reading_without_a_notice and reading == as_ignored and kept and request == without:
        return IGNORED
    return f"neither taken nor without an effect: {reading}, {entries}"


def _expected(line: Line, cell):
    """The outcome of ``line`` in the form that ``_found`` returns."""
    if isinstance(line.outcome, Refused):
        return _refusal(cell, _sentence(EXTRA_ENV, line.name, *line.outcome))
    if isinstance(line.outcome, RefusedAtLoad):
        return line.outcome.text
    return line.outcome


# ---------------------------------------------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------------------------------------------


def test_the_table_has_one_row_for_each_retired_name():
    assert NAMES == contract.RETIRED_ENV_NAMES
    assert tuple(sglang_backend._OPERATOR_ENTRIES) == NAMES
    assert (selfbench_api.CHANNEL_EXTRA_ENV, selfbench_api.CHANNEL_POD_SPEC, selfbench_api.CHANNEL_COLLECTOR) == (
        EXTRA_ENV,
        POD_SPEC,
        COLLECTOR,
    )


def test_every_retired_name_has_one_outcome_for_every_kind_of_cell():
    # An entry of K8sConfig.extra_env: every name has a line for every kind of cell of both models, and one
    # name with one value has one outcome there.
    for kind in KINDS:
        for model in MODELS:
            named = {line.name for line in TABLE if kind in line.kinds and model in line.models}
            assert named == set(NAMES), (kind, model)
    met = Counter(
        (line.name, line.value, kind, model) for line in TABLE for kind in line.kinds for model in line.models
    )
    assert [key for key, count in met.items() if count != 1] == []
    # Each outcome is one of three: the value is taken into the request, the cell is refused, or the entry has
    # no effect. Every name has a value that is not refused but the nine that are refused whatever they hold.
    assert {type(line.outcome) for line in TABLE} == {Taken, Refused, RefusedAtLoad, str}
    assert {line.outcome for line in TABLE if isinstance(line.outcome, str)} == {IGNORED}
    always_refused = {line.name for line in TABLE} - {
        line.name for line in TABLE if not isinstance(line.outcome, (Refused, RefusedAtLoad))
    }
    assert always_refused == {
        *GRANULARITY,
        "DYN_FPM_BENCHMARK_OUTPUT_PATH",
        "DYN_BENCHMARK_POWER_WINDOW_S",
        "DYN_BENCH_GIANT_KV_REPEATS",
        "DYN_BENCH_GIANT_KV_THRESHOLD",
    }
    # A variable of the collector's environment: every name is refused or without an effect, and none is both.
    assert sorted([*REFUSED_IN_THE_COLLECTOR, *WITHOUT_EFFECT_IN_THE_COLLECTOR]) == sorted(NAMES)
    assert (len(REFUSED_IN_THE_COLLECTOR), len(WITHOUT_EFFECT_IN_THE_COLLECTOR)) == (23, 14)


def test_the_words_for_the_shell_name_an_entry_as_the_way_where_some_kind_of_cell_takes_the_entry():
    # The names whose entry the table takes into the request of at least one kind of cell of a model.
    taken = {line.name for line in TABLE if isinstance(line.outcome, Taken)}
    by_words: dict[str, set[str]] = {}
    for name, words in REFUSED_IN_THE_COLLECTOR.items():
        by_words.setdefault(words, set()).add(name)

    # Two texts name no entry as the way: the name is no setting of an SGLang cell, or an entry under it has no
    # effect. Every other text sends the operator to an entry of K8sConfig.extra_env under the same name, and
    # those are the names that are taken somewhere.
    names_no_entry = by_words[NO_SUCH_SETTING] | by_words[CAP_WITHOUT_EFFECT_CARRIER]
    assert set(REFUSED_IN_THE_COLLECTOR) - names_no_entry == taken & set(REFUSED_IN_THE_COLLECTOR)
    # The caps that a kind of cell takes, and the three names of the dataset.
    assert by_words[CAP_CARRIER] == {
        "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES",
        "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES",
        "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES",
        "DYN_BENCHMARK_MAX_BATCH_SIZE",
    }
    assert by_words[DATASET_CARRIER] == {
        "DYN_BENCH_KV_WARMUP_DATASET",
        "DYN_BENCH_KV_WARMUP_SHA256",
        "DYN_BENCH_KV_WARMUP_CACHE_DIR",
    }
    # No kind of cell takes an entry under one of the two prefill token caps, and their words say so.
    assert by_words[CAP_WITHOUT_EFFECT_CARRIER] == {
        "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES",
        "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES",
    }


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("kind", KINDS)
def test_an_entry_has_the_outcome_of_the_table(tmp_path, monkeypatch, kind, model):
    plan, cell, smoke = _kind(tmp_path, monkeypatch, kind, model)
    without = _derive(plan, cell, DEPLOYMENT, smoke=smoke)[1]
    lines = [line for line in TABLE if kind in line.kinds and model in line.models]
    assert len(lines) > 150

    # One sentence for each line whose outcome is another than the table says, with both.
    wrong = []
    for line in lines:
        found, expected = _found(plan, cell, line.name, line.value, smoke, without), _expected(line, cell)
        if found != expected:
            wrong.append(f"{line.name}={line.value!r}: found {found!r}, the table says {expected!r}")

    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("kind", KINDS)
def test_a_cap_comes_from_the_list_then_the_entry_then_the_default(tmp_path, monkeypatch, kind):
    plan, cell, smoke = _kind(tmp_path, monkeypatch, kind)
    without = _derive(plan, cell, DEPLOYMENT, smoke=smoke)[1]["workload"]["points"]["caps"]
    if kind[0] != "P":
        # The caps of a generated grid without an entry: those of the collector's list, and the defaults.
        assert without == CELL_CAPS[(smoke, cell.workload_kind)]
    numbers = {name: 11 + index for index, name in enumerate(CAPS)}
    # The caps of the collector's list hold a value that no cap can have: nobody looks at it.
    given = {
        name: "abc" if CAPS[name][3][KINDS.index(kind)] == "L" else str(number) for name, number in numbers.items()
    }
    overrides = _with_environment(*given.items())

    entries, watched = _read(plan, cell, overrides, smoke=smoke)
    caps = _derive(plan, cell, overrides, smoke=smoke)[1]["workload"]["points"]["caps"]

    # What the entries give the caps, typed in for each kind. Every other cap is that of the list or the default.
    of_the_entries = {
        "FP": {"prefill_batch_size_samples": 13},
        "SP": {},
        "FD": {"decode_context_token_samples": 14, "decode_batch_size_samples": 15, "decode_max_batch_size": 16},
        "SD": {"decode_max_batch_size": 16},
        "PP": {},
        "PD": {},
    }[kind]
    assert caps == {**without, **of_the_entries}
    assert entries.request_values == {f"workload.points.caps.{cap}": number for cap, number in of_the_entries.items()}
    # No entry gives a field that the list sets, and the entries that give nothing stay in the inputs.
    assert not set(entries.request_values) & set(watched.collector_fields)
    taken = {name for name in CAPS if CAPS[name][0] in of_the_entries}
    assert watched.readings == [
        EntryReading(entries.request_values, frozenset(taken), frozenset(CAPS) - taken, frozenset())
    ]
    assert [item["name"] for item in entries.generator_overrides["K8sConfig"]["extra_env"]] == [
        name for name in CAPS if name not in taken
    ]


# ---------------------------------------------------------------------------------------------------------------
# The pod spec, the backend policy and the environment of the collector
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_a_retired_name_in_the_pod_spec_is_refused_by_its_name(tmp_path, monkeypatch, name):
    plan = _plan(tmp_path, monkeypatch)
    text = _sentence(POD_SPEC, name, POD_SPEC_REASON, POD_SPEC_WAY)

    for cell in plan.cells:
        refused = _refused(plan, cell, _with_worker_environment((name, MARKER)))
        assert refused == _refusal(cell, text)
        assert MARKER not in refused


@pytest.mark.parametrize(("name", "value"), [("DYN_BENCH_CONTENT_SEED", "7"), ("DYN_BENCHMARK_MODE", "abc")])
def test_a_retired_name_in_the_pod_spec_is_refused_beside_an_entry_of_the_same_name(tmp_path, monkeypatch, name, value):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    # The entry of K8sConfig.extra_env is one that a cell takes, or one without an effect.
    both = _with_worker_environment((name, value))
    both["K8sConfig"]["extra_env"] = [{"name": name, "value": value}]

    assert _refused(plan, cell, both) == _refusal(cell, _sentence(POD_SPEC, name, POD_SPEC_REASON, POD_SPEC_WAY))


@pytest.mark.parametrize("name", NAMES)
def test_a_retired_name_in_the_backend_policy_of_a_cell_is_refused_by_its_name(tmp_path, monkeypatch, name):
    plan = _plan(tmp_path, monkeypatch)
    entry = [{"name": name, "value": MARKER}]
    # The backend policy of a cell holds a deployment block of its own, with both lists.
    of_the_policy = {
        EXTRA_ENV: _policy(extra_env=entry),
        POD_SPEC: _policy(worker_extra_pod_spec={"mainContainer": {"env": entry}}),
    }

    for cell in plan.cells:
        for channel, policy in of_the_policy.items():
            with_the_policy = dataclasses.replace(cell, backend_policy=policy)
            text = _sentence(f"{channel} of the backend policy", name, POLICY_REASON)
            assert _refused(plan, with_the_policy, DEPLOYMENT) == _refusal(cell, text)


def test_every_refused_entry_is_named_once_in_one_order(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    entry = [{"name": "DYN_BENCH_CONTENT_SEED", "value": MARKER}]
    policy = _policy(extra_env=entry, worker_extra_pod_spec={"mainContainer": {"env": entry}})
    overrides = _with_environment(
        ("DYN_BENCH_POOL_TAG", MARKER),
        ("DYN_BENCHMARK_MODE", MARKER),
        ("DYN_BENCH_CONTENT_SEED", MARKER),
        ("DYN_BENCHMARK_PREFILL_GRANULARITY", MARKER),
    )
    label = {"name": "DYN_FPM_WORKER_ID", "value": MARKER}
    # The list of the pod spec holds one name twice.
    overrides["K8sConfig"]["worker_extra_pod_spec"] = {"mainContainer": {"env": [label, *entry, label]}}

    text = _refused(plan, dataclasses.replace(cell, backend_policy=policy), overrides)

    # The pod spec and the backend policy first, in the order the entries stand in, the inputs of the campaign
    # before the policy; then the entries of K8sConfig.extra_env that are refused, in their order. The sentences
    # are joined by one blank, and each stands once. An entry that is taken or without an effect is not named.
    assert text == _refusal(
        cell,
        _sentence(POD_SPEC, "DYN_FPM_WORKER_ID", POD_SPEC_REASON, POD_SPEC_WAY),
        _sentence(POD_SPEC, "DYN_BENCH_CONTENT_SEED", POD_SPEC_REASON, POD_SPEC_WAY),
        _sentence(f"{EXTRA_ENV} of the backend policy", "DYN_BENCH_CONTENT_SEED", POLICY_REASON),
        _sentence(f"{POD_SPEC} of the backend policy", "DYN_BENCH_CONTENT_SEED", POLICY_REASON),
        _sentence(EXTRA_ENV, "DYN_BENCH_POOL_TAG", *NOT_SUPPORTED),
        _sentence(EXTRA_ENV, "DYN_BENCHMARK_PREFILL_GRANULARITY", *_no_step("prefill_new_token_samples")),
    )
    assert MARKER not in text


def test_the_backend_policy_is_held_to_its_keys_before_the_entries_are_read(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    # A policy that sets the memory share, which a request takes from the plan, beside an entry that is refused.
    of_the_policy = {
        "params": {"agg": {"kv_cache_free_gpu_memory_fraction": 0.4321}},
        "K8sConfig": {"extra_env": [{"name": "DYN_BENCH_POOL_TAG", "value": MARKER}]},
    }
    policy = BackendPolicy("custom", of_the_policy, {})

    assert _refused(plan, dataclasses.replace(cell, backend_policy=policy), DEPLOYMENT) == (
        f"cell {cell.cell_id}: the backend policy custom sets params.agg.kv_cache_free_gpu_memory_fraction. A "
        "self-benchmark cell of the backend sglang takes K8sConfig and params.agg.extra_cli_args from a backend "
        "policy and nothing else: the request of the cell holds what the plan and the cell give. Remove the key "
        "from the policy, and give the setting by an option of the collector where there is one"
    )


def test_an_entry_under_a_name_that_no_request_replaces_is_handed_to_nobody(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    secret = "synthetic-private-setting"
    overrides = _with_environment(("SGLANG_PRIVATE_SETTING", secret), ("DYN_BENCHMARK_MODE", "abc"))
    overrides["K8sConfig"]["worker_extra_pod_spec"] = {
        "mainContainer": {"env": [{"name": "SGLANG_OTHER_SETTING", "value": secret}]}
    }

    entries, watched = _read(plan, cell, overrides)

    # The backend is handed the entries under the names of the contract, and no other entry with its value.
    assert watched.handed == [[OperatorEntry(EXTRA_ENV, "DYN_BENCHMARK_MODE", "abc")]]
    assert entries == selfbench_host.OperatorEntries(request_values={}, generator_overrides=overrides)
    assert entries.generator_overrides is overrides


@pytest.mark.parametrize("name", NAMES)
def test_a_variable_of_the_collector_is_refused_or_without_an_effect_by_its_row(tmp_path, monkeypatch, name):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode")
    collector_fields = _read(plan, cell, DEPLOYMENT)[1].collector_fields
    # A variable of the environment that a cell inherits is handed to the backend by its name, without a value.
    entries = [OperatorEntry(COLLECTOR, name, None)]

    def read():
        return BACKEND.read_cell_entries(entries, plan=plan, cell=cell, collector_fields=collector_fields)

    if name in WITHOUT_EFFECT_IN_THE_COLLECTOR:
        # Nothing is given to the request, and the names of the reading are those of K8sConfig.extra_env alone.
        assert read() == EntryReading({}, frozenset(), frozenset(), frozenset())
        return
    with pytest.raises(ValueError) as refused:
        read()
    assert str(refused.value) == _refusal(
        cell,
        _sentence(
            COLLECTOR,
            name,
            "a cell on Slurm inherits it, and an SGLang cell reads no such variable",
            f"Unset it before the collector is started; {REFUSED_IN_THE_COLLECTOR[name]}",
        ),
    )


# ---------------------------------------------------------------------------------------------------------------
# The values of an entry
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("address", "refused"),
    [
        # A value without a scheme is a path, and a question mark in it is part of a name.
        ("/data/conversations.json", None),
        ("relative/what?.json", None),
        ("/data/user@host/what?.json", None),
        # An address with a scheme, with neither a query string nor user information.
        ("https://host.invalid/conversations.json", None),
        ("https://host.invalid:8443/a@b/conversations.json", None),
        # Every scheme is held to the two forms, in whatever case it is written.
        ("https://host.invalid/conversations.json?signature=1", QUERY_STRING),
        ("HTTPS://host.invalid/conversations.json?signature=1", QUERY_STRING),
        ("s3://bucket/conversations.json?versionId=1", QUERY_STRING),
        ("https://user:password@host.invalid/conversations.json", USER_INFORMATION),
        ("file://user@host.invalid/conversations.json", USER_INFORMATION),
        # With both, the query string is named.
        ("https://user:password@host.invalid/conversations.json?signature=1", QUERY_STRING),
        # Three forms pass: a fragment, user information that holds a slash, and a blank before the scheme.
        ("https://host.invalid/conversations.json#part", None),
        ("https://us/er:password@host.invalid/conversations.json", None),
        (" https://user:password@host.invalid/conversations.json?signature=1", None),
        # A scheme may hold a plus sign, a dot and a hyphen behind its first letter.
        ("git+ssh://user:pw@host.invalid/f.json", USER_INFORMATION),
        ("a.b://u@host.invalid/f", USER_INFORMATION),
        ("a-b://host.invalid/f?x=1", QUERY_STRING),
        # The authority ends at a fragment as well: an at sign behind it is no user information.
        ("https://host.invalid#@fragment", None),
    ],
)
def test_what_counts_as_an_address(tmp_path, monkeypatch, address, refused):
    plan = _moe_plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode", "tep")
    overrides = _with_environment(("DYN_BENCH_KV_WARMUP_DATASET", address))

    if refused is None:
        # The address is taken as it is given.
        request = _derive(plan, cell, overrides)[1]
        assert request["content"]["dataset"] == {"uri": address, "sha256": None, "cache_dir": None}
        return
    assert _refused(plan, cell, overrides) == _refusal(
        cell, _sentence(EXTRA_ENV, "DYN_BENCH_KV_WARMUP_DATASET", *refused)
    )


# The entries that are refused for what they hold, each with a value that holds the marker, and the model whose
# cell reads the entry.
VALUES_THAT_ARE_REFUSED = [
    (DENSE, "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES", MARKER),
    (DENSE, "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES", "-987654321"),
    (DENSE, "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY", MARKER),
    (DENSE, "DYN_FPM_BENCH_COLLECT_IMBALANCED", MARKER),
    (DENSE, "DYN_FPM_BENCHMARK_OUTPUT_PATH", f"/{MARKER}/benchmark.json"),
    (DENSE, "DYN_BENCHMARK_POWER_WINDOW_S", MARKER),
    (DENSE, "DYN_BENCH_CONTENT_SEED", f"{MARKER}\t"),
    (DENSE, "DYN_BENCH_PREFILL_CONTENT", MARKER),
    (DENSE, "DYN_BENCH_POOL_TAG", MARKER),
    (DENSE, "DYN_BENCH_GIANT_KV_REPEATS", MARKER),
    (DENSE, "DYN_BENCH_GIANT_KV_THRESHOLD", MARKER),
    (DENSE, "DYN_BENCH_KV_WARMUP", MARKER),
    (MOE, "DYN_BENCH_KV_WARMUP_DATASET", f"https://{MARKER}.invalid/{MARKER}.json?{MARKER}={MARKER}"),
    (MOE, "DYN_BENCH_KV_WARMUP_DATASET", f"https://{MARKER}:{MARKER}@{MARKER}.invalid/{MARKER}.json"),
    (MOE, "DYN_BENCH_KV_WARMUP_SHA256", MARKER),
]


@pytest.mark.parametrize(("model", "name", "value"), VALUES_THAT_ARE_REFUSED)
def test_a_refusal_never_prints_a_value(tmp_path, monkeypatch, caplog, model, name, value):
    marker = "987654321" if value.startswith("-") else MARKER
    plan, cell, _smoke = _kind(tmp_path, monkeypatch, "FP", model)
    # Every logger is heard, at every level.
    caplog.set_level(logging.DEBUG)

    # Given as a literal, and given as a reference to a variable of the caller that holds the value.
    for overrides in (_with_environment((name, value)), _with_references(monkeypatch, (name, value))):
        text = _refused(plan, cell, overrides)
        assert name in text
        assert marker not in text.replace(cell.cell_id, "")
    # The same literal where a plan is made of it: the refusal of the plan holds the sentence of the cell.
    with pytest.raises(ValueError) as refused:
        selfbench_host.check_plan_entries(
            BACKEND,
            options=plan.options,
            capability=plan.capability,
            generator_overrides=_with_environment((name, value)),
            environ={name: value},
            smoke=False,
        )
    assert name in str(refused.value)
    assert marker not in str(refused.value)
    assert refused.value.__cause__ is None and refused.value.__context__ is None
    # No line of a log holds the value either.
    assert marker not in caplog.text.replace(cell.cell_id, "")


# What a rule refuses a value for, as a reference to a variable of the caller: the entry, its value, the model
# and the kind of the cell that reads it, and the refusal.
NO_WHOLE_NUMBER = Refused("its value is not an integer", "Give a whole number of at least 1, or remove it")
UNDER_THE_MINIMUM = Refused(
    "sample caps: decode_max_batch_size_samples must be >= 2", "Give a whole number of at least 2, or remove it"
)
RECURRENT_STATE = Refused("it is not supported: models with a recurrent state are refused", SWITCH_WAY)
REFERENCES_THAT_ARE_REFUSED = [
    ("DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES", "abc", DENSE, "FP", NO_WHOLE_NUMBER),
    ("DYN_DECODE_MAX_BATCH_SIZE_SAMPLES", "1", DENSE, "FP", UNDER_THE_MINIMUM),
    ("DYN_BENCHMARK_HYBRID_LIVE_STATE", "true", DENSE, "FD", RECURRENT_STATE),
    ("DYN_FPM_WORKER_ID", "", DENSE, "FD", Refused("its value is empty", "Give a label, or remove it")),
    ("DYN_BENCH_KV_WARMUP_SHA256", DIGEST.upper(), MOE, "FD", NO_DIGEST),
    ("DYN_BENCH_POOL_TAG", "tag", DENSE, "FP", NOT_SUPPORTED),
]


@pytest.mark.parametrize(("name", "value", "model", "kind", "refusal"), REFERENCES_THAT_ARE_REFUSED)
def test_a_reference_is_held_to_the_rule_of_its_value_when_its_cell_is_derived(
    tmp_path, monkeypatch, name, value, model, kind, refusal
):
    overrides = _with_references(monkeypatch, (name, value))
    # A plan is made of inputs with such an entry: the plan holds the digest of the value and not the value.
    planned = (_plan if model == DENSE else _moe_plan)(tmp_path, monkeypatch, generator_overrides=overrides)
    assert planned.cells
    plan, cell, smoke = _kind(tmp_path, monkeypatch, kind, model)

    text = _refused(plan, cell, overrides, smoke=smoke)

    assert text == _refusal(cell, _sentence(EXTRA_ENV, name, *refusal))
    # Without the variable the rule cannot be asked, and the collector says which variable it needs.
    monkeypatch.delenv(name)
    assert _refused(plan, cell, overrides, smoke=smoke) == (
        f"archived environment {name} requires the original value in the caller's environment"
    )


# References that are decided by the name alone, in a prefill cell of a formal run of the model without expert
# layers: each with what it is there.
DECIDED_BY_THE_NAME = [
    *((name, IGNORED) for name in WITHOUT_EFFECT),
    ("DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES", IGNORED),
    ("DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES", IGNORED),
    ("DYN_BENCH_KV_WARMUP_DATASET", IGNORED),
    ("DYN_BENCH_KV_WARMUP_SHA256", IGNORED),
    ("DYN_BENCH_KV_WARMUP_CACHE_DIR", IGNORED),
    ("DYN_FORWARDPASS_METRIC_PORT", IGNORED),
    *((name, _no_step(cap)) for name, cap in GRANULARITY.items()),
    ("DYN_FPM_BENCHMARK_OUTPUT_PATH", RESULT_FILE),
    ("DYN_BENCHMARK_POWER_WINDOW_S", POWER_WINDOW),
    ("DYN_BENCH_GIANT_KV_REPEATS", NOT_SUPPORTED),
    ("DYN_BENCH_GIANT_KV_THRESHOLD", NOT_SUPPORTED),
]


@pytest.mark.parametrize(("name", "outcome"), DECIDED_BY_THE_NAME)
def test_a_reference_that_is_decided_by_its_name_needs_no_variable_of_the_caller(tmp_path, monkeypatch, name, outcome):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": [_reference(name, MARKER)]}}
    monkeypatch.delenv(name, raising=False)

    def unreachable(*_arguments, **_keywords):
        raise AssertionError("a variable of the caller was asked for")

    monkeypatch.setattr(config, "resolve_archived_generator_overrides", unreachable)

    if outcome != IGNORED:
        assert _refused(plan, cell, overrides) == _refusal(cell, _sentence(EXTRA_ENV, name, *outcome))
        return
    entries, watched = _read(plan, cell, overrides)
    # One reading, which names the entry as one without an effect. The inputs are handed on as they were
    # given, and the entry is in no notice: it was decided without its value.
    assert watched.readings == [EntryReading({}, frozenset(), frozenset({name}), frozenset())]
    assert watched.handed == [[OperatorEntry(EXTRA_ENV, name, None)]]
    assert entries == selfbench_host.OperatorEntries(request_values={}, generator_overrides=overrides)
    assert entries.generator_overrides is overrides and entries.notice is None


@pytest.mark.parametrize("name", STATE)
def test_a_state_switch_given_as_a_reference_is_refused_as_the_inputs_are_loaded(tmp_path, monkeypatch, name):
    plan = _plan(tmp_path, monkeypatch)
    overrides = _with_references(monkeypatch, (name, "on"))

    # The collector loads a state switch for a cell of every backend as a literal of its six words.
    for cell in plan.cells:
        assert _refused(plan, cell, overrides) == f"{name} must be a literal on/off, 1/0 or true/false string"


@pytest.mark.parametrize("first", ["DYN_BENCHMARK_COLLECT_IMBALANCED", "DYN_FPM_BENCH_COLLECT_IMBALANCED"])
def test_the_two_names_for_unequal_requests_together(tmp_path, monkeypatch, first):
    yields, decides = "DYN_BENCHMARK_COLLECT_IMBALANCED", "DYN_FPM_BENCH_COLLECT_IMBALANCED"
    order = [yields, decides] if first == yields else [decides, yields]
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode")
    both = frozenset(order)

    # Where both names are set, the second one decides and the first one is not read: a word that switches the
    # first on beside a word that switches the second off asks for nothing.
    values = {yields: "true", decides: "off"}
    literals = _with_environment(*((name, values[name]) for name in order))
    entries, watched = _read(plan, cell, literals)
    assert watched.readings == [EntryReading({}, frozenset(), both, frozenset())]
    assert entries.generator_overrides is literals and entries.notice is None

    # As references: the value of the second is read, and the variable of the first is not needed.
    references = _with_references(monkeypatch, *((name, values[name]) for name in order))
    monkeypatch.delenv(yields)
    entries, watched = _read(plan, cell, references)
    assert watched.readings == [
        EntryReading({}, frozenset(), frozenset({yields}), frozenset({decides})),
        EntryReading({}, frozenset(), both, frozenset()),
    ]
    assert entries.generator_overrides is references
    assert entries.notice == NO_EFFECT_NOTICE.format(cell_id=cell.cell_id, names=decides)

    # The line is the backend's: the host hands it the cell, the channel and the names, and takes its words.
    class Worded(_Watched):
        def entries_notice(self, cell, channel, names):
            return f"FAKE notice: {cell.cell_id}, {channel}, {list(names)}"

    worded = selfbench_host.operator_entries(Worded(), plan, cell, references)
    assert worded.notice == f"FAKE notice: {cell.cell_id}, K8sConfig.extra_env, {[decides]}"

    # A word that switches the second on refuses the cell, whatever the first holds.
    refused = _with_environment(*((name, {yields: "0", decides: "1"}[name]) for name in order))
    assert _refused(plan, cell, refused) == _refusal(
        cell, _sentence(EXTRA_ENV, decides, f"it is not supported: {UNEQUAL_REQUESTS}", SWITCH_WAY)
    )


def test_the_dataset_names_are_read_in_a_cell_that_sends_dataset_text(tmp_path, monkeypatch):
    address, folder = "/data/conversations.json", "/cache/of/datasets"
    dataset = (
        ("DYN_BENCH_KV_WARMUP_DATASET", address),
        ("DYN_BENCH_KV_WARMUP_SHA256", DIGEST),
        ("DYN_BENCH_KV_WARMUP_CACHE_DIR", folder),
    )
    names = frozenset(name for name, _value in dataset)
    held = {"uri": address, "sha256": DIGEST, "cache_dir": folder}
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode")
    without = _derive(plan, cell, DEPLOYMENT)[1]
    assert (without["target"]["model"]["has_expert_layers"], without["content"]["dataset"]) == (False, None)

    # A cell of the model without expert layers sends dataset text where the content entry asks for it. The
    # three names give the one field of the request.
    by_the_entry = _with_environment(("DYN_BENCH_PREFILL_CONTENT", "sharegpt_chain"), *dataset)
    entries, request = _derive(plan, cell, by_the_entry)
    assert entries.request_values == {"content.source": "dataset_text", "content.dataset": held}
    assert request == _changed(_changed(without, "content.source", "dataset_text"), "content.dataset", held)
    assert entries.generator_overrides == {"K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": []}}

    # And where the option of the plan asks for it.
    asked = _plan(tmp_path, monkeypatch, fpm_content="dataset_text")
    of_the_asked = _cell(asked, "decode")
    entries, request = _derive(asked, of_the_asked, _with_environment(*dataset))
    assert entries.request_values == {"content.dataset": held}
    assert (request["content"]["source"], request["content"]["dataset"]) == ("dataset_text", held)

    # A content word given as a reference: what a dataset name is cannot be said before the word is read, so
    # the first reading leaves the word and the three names undecided, and the second one takes all four.
    word = _reference("DYN_BENCH_PREFILL_CONTENT", "sharegpt_chain")
    literals = [{"name": name, "value": value} for name, value in dataset]
    by_a_reference = {"K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": [word, *literals]}}
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", "sharegpt_chain")
    entries, watched = _read(plan, cell, by_a_reference)
    everything = names | {"DYN_BENCH_PREFILL_CONTENT"}
    assert watched.readings == [
        EntryReading({}, frozenset(), frozenset(), everything),
        EntryReading({"content.source": "dataset_text", "content.dataset": held}, everything, frozenset(), frozenset()),
    ]
    assert entries.notice is None
    assert entries.generator_overrides["K8sConfig"]["extra_env"] == []

    # With the word for seeded token ids behind the reference, the three names have no effect: they stay in the
    # inputs, and the notice of the cell names them, since they were not decided before the word was read.
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", "random")
    seeded = {
        "K8sConfig": {
            "k8s_image": FAKE_IMAGE,
            "extra_env": [_reference("DYN_BENCH_PREFILL_CONTENT", "random"), *literals],
        }
    }
    entries, watched = _read(plan, cell, seeded)
    assert watched.readings[1] == EntryReading(
        {"content.source": "seeded_token_ids"}, frozenset({"DYN_BENCH_PREFILL_CONTENT"}), names, frozenset()
    )
    assert entries.generator_overrides["K8sConfig"]["extra_env"] == literals
    assert entries.notice == NO_EFFECT_NOTICE.format(
        cell_id=cell.cell_id,
        names="DYN_BENCH_KV_WARMUP_DATASET, DYN_BENCH_KV_WARMUP_SHA256, DYN_BENCH_KV_WARMUP_CACHE_DIR",
    )


def test_an_entry_is_judged_by_the_expert_layers_that_sglang_finds_in_a_model_the_planner_plans_as_dense(
    tmp_path, monkeypatch
):
    # A FAKE configuration with one expert. The planner plans it as a model without expert layers, and the rule
    # of SGLang finds expert layers in it (runtime/sglbench_rules.py ``has_expert_layers``).
    one_expert = {**FAKE_MODEL_CONFIG, "architectures": ["PrivateOneExpertForCausalLM"], "num_experts": 1}
    word, address = "DYN_BENCH_PREFILL_CONTENT", "DYN_BENCH_KV_WARMUP_DATASET"
    seeded = _with_environment((word, "random"))
    with_a_dataset = _with_environment((address, "/data/f.json"))
    held = {"uri": "/data/f.json", "sha256": None, "cache_dir": None}

    def planned(overrides=None):
        options = {"fpm_gpu_counts": [2], "generator_overrides": overrides}
        return _sglang_plan(tmp_path, monkeypatch, MODEL, one_expert, **options)

    plan = planned()
    assert plan.capability.is_moe is False
    assert [cell.workload_kind for cell in plan.cells] == ["prefill", "decode"]

    # The word for seeded token ids is refused where the plan is made and at each cell, with the text of a
    # model with expert layers.
    sentence = _sentence(EXTRA_ENV, word, *NO_SEEDED_IDS_WITH_EXPERT_LAYERS)
    with pytest.raises(ValueError) as refused:
        planned(seeded)
    assert str(refused.value) == sentence
    for cell in plan.cells:
        assert _derive(plan, cell, DEPLOYMENT)[1]["target"]["model"]["has_expert_layers"] is True
        assert _refused(plan, cell, seeded) == _refusal(cell, sentence)
        # A cell of such a model sends dataset text, so the address of the dataset is taken.
        entries, request = _derive(plan, cell, with_a_dataset)
        assert entries.request_values == {"content.dataset": held}
        assert request["content"]["dataset"] == held


# ---------------------------------------------------------------------------------------------------------------
# An entry beside an option of the plan
# ---------------------------------------------------------------------------------------------------------------

# An option of the plan and an entry that give one field of the request: the option as an attribute of the
# parsed arguments with its value, the entry with its value, the option as it is typed, and the field.
ONE_FIELD_TWICE = [
    (
        {"fpm_content_seed": f"{MARKER}-a"},
        "DYN_BENCH_CONTENT_SEED",
        f"{MARKER}-b",
        "--fpm-content-seed",
        "content.seed",
    ),
    ({"fpm_content": "dataset_text"}, "DYN_BENCH_PREFILL_CONTENT", "random", "--fpm-content", "content.source"),
    # The word that leaves the choice to the backend is a value of the request like every other.
    ({"fpm_content": "auto"}, "DYN_BENCH_PREFILL_CONTENT", "random", "--fpm-content", "content.source"),
    ({"fpm_state": "auto"}, "DYN_BENCH_KV_WARMUP", "on", "--fpm-state", "state.decode_context"),
    ({"fpm_state": "auto"}, "DYN_BENCH_PREFILL_REAL_SEED", "1", "--fpm-state", "state.prefill_prefix"),
]


@pytest.mark.parametrize(("option", "name", "value", "typed", "field"), ONE_FIELD_TWICE)
def test_an_option_and_an_entry_that_disagree_are_refused(tmp_path, monkeypatch, option, name, value, typed, field):
    plan = _plan(tmp_path, monkeypatch, **option)
    text = f"{EXTRA_ENV} sets {name}, and {typed} gives {field} of the request another value. Give the setting once."
    forms = [_with_environment((name, value))]
    if name not in STATE:
        # A state switch is loaded as a literal alone.
        forms.append(_with_references(monkeypatch, (name, value)))

    for cell in plan.cells:
        for overrides in forms:
            refused = _refused(plan, cell, overrides)
            assert refused == _refusal(cell, text)
            assert MARKER not in refused


@pytest.mark.parametrize(
    ("option", "name", "value", "field", "held"),
    [
        ({"fpm_content_seed": "seed-a"}, "DYN_BENCH_CONTENT_SEED", "seed-a", "content.seed", "seed-a"),
        (
            {"fpm_content": "dataset_text"},
            "DYN_BENCH_PREFILL_CONTENT",
            "sharegpt_chain",
            "content.source",
            "dataset_text",
        ),
        ({"fpm_state": "real"}, "DYN_BENCH_KV_WARMUP", "on", "state.decode_context", "real"),
        ({"fpm_state": "real"}, "DYN_BENCH_PREFILL_REAL_SEED", "TRUE", "state.prefill_prefix", "real"),
    ],
)
def test_an_option_and_an_entry_that_agree_give_the_field_once(tmp_path, monkeypatch, option, name, value, field, held):
    plan = _plan(tmp_path, monkeypatch, **option)
    overrides = _with_environment((name, value))

    for cell in plan.cells:
        entries, request = _derive(plan, cell, overrides)
        # The entry is taken like one beside no option, and the request is the one the option alone gives.
        assert entries.request_values == {field: held}
        assert entries.generator_overrides["K8sConfig"]["extra_env"] == []
        assert request == _derive(plan, cell, DEPLOYMENT)[1]
        assert plan.options.selfbench_request()[field] == held


@pytest.mark.parametrize(
    ("name", "value", "field", "held"),
    [
        ("DYN_BENCH_KV_WARMUP", "on", "state.decode_context", "real"),
        ("DYN_BENCH_PREFILL_REAL_SEED", "on", "state.prefill_prefix", "real"),
        ("DYN_BENCH_PREFILL_CONTENT", "random", "content.source", "seeded_token_ids"),
        ("DYN_BENCH_PREFILL_CONTENT", "sharegpt_chain", "content.source", "dataset_text"),
        ("DYN_BENCH_CONTENT_SEED", "7", "content.seed", "7"),
    ],
)
def test_an_entry_alone_is_taken_where_no_option_is_typed(tmp_path, monkeypatch, name, value, field, held):
    overrides = _with_environment((name, value))
    # The plan is made of the inputs with the entry, and no option of the plan asks anything of a request.
    plan = _plan(tmp_path, monkeypatch, generator_overrides=overrides)
    assert plan.options.selfbench_request() == {}

    for cell in plan.cells:
        entries, request = _derive(plan, cell, overrides)
        assert entries.request_values == {field: held}
        assert request == _changed(_derive(plan, cell, DEPLOYMENT)[1], field, held)
        # The cell is rendered with that request, and the variable is in no file of its folder.
        folder = tmp_path / cell.cell_id
        _render(plan, cell, folder, overrides)
        assert json.loads((folder / "request.json").read_text()) == request
        assert not [file for file, text in _files(folder).items() if name in text]


# ---------------------------------------------------------------------------------------------------------------
# The folder and the pod of a cell
# ---------------------------------------------------------------------------------------------------------------


def _other_files(folder) -> dict[str, str]:
    """The files of the folder of a cell but the request file and the record of the launch, which holds its digest."""
    return {name: text for name, text in _files(folder).items() if name not in ("request.json", "launch.json")}


def test_a_taken_entry_reaches_the_request_and_no_variable_of_the_pod(tmp_path, monkeypatch):
    seed, address = "seed-of-the-operator", "/data/of/the/operator.json"
    taken = {
        "DYN_BENCH_CONTENT_SEED": seed,
        "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES": "5",
        "DYN_BENCH_KV_WARMUP_DATASET": address,
    }
    overrides = _with_environment(*taken.items())
    plan = _moe_plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill", "tep")
    environment = {}

    _render(plan, cell, tmp_path / "cell", overrides, worker_environment=environment)
    _render(plan, cell, tmp_path / "without", DEPLOYMENT)

    request = json.loads((tmp_path / "cell" / "request.json").read_text())
    assert request["content"]["seed"] == seed
    assert request["content"]["dataset"] == {"uri": address, "sha256": None, "cache_dir": None}
    assert request["workload"]["points"]["caps"]["prefill_batch_size_samples"] == 5
    # No name is in a file of the folder, no value is handed to the runner for the environment of the pod, and
    # the command that run.sh starts inherits none of the names. Every file but the request file and the record
    # of the launch is the one of the cell without the entries.
    files = _files(tmp_path / "cell")
    assert not [(file, name) for file, text in files.items() for name in taken if name in text]
    assert [file for file, text in files.items() if seed in text or address in text] == ["request.json"]
    assert environment == {}
    assert _other_files(tmp_path / "cell") == _other_files(tmp_path / "without")
    started = _start_run_script(tmp_path, tmp_path / "cell", **environment)
    assert contract.retired_names_set(started["environ"]) == []


def test_the_label_and_the_cache_folder_of_an_entry_reach_the_request_and_no_variable_of_the_pod(tmp_path, monkeypatch):
    label, cache = "label-of-the-operator", "/cache/of/the/operator"
    overrides = _with_environment(("DYN_FPM_WORKER_ID", label), ("DYN_BENCH_KV_WARMUP_CACHE_DIR", cache))
    plan = _moe_plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode", "tep")
    environment = {}

    _render(plan, cell, tmp_path / "cell", overrides, worker_environment=environment)
    _render(plan, cell, tmp_path / "without", DEPLOYMENT)

    request = json.loads((tmp_path / "cell" / "request.json").read_text())
    assert request["run"]["label"] == label
    assert request["content"]["dataset"] == {"uri": None, "sha256": None, "cache_dir": cache}
    # Neither value stands in another file of the folder, and the command that run.sh starts inherits neither
    # name: the launcher reads the label and the folder from the request.
    files = _files(tmp_path / "cell")
    assert [file for file, text in files.items() if label in text or cache in text] == ["request.json"]
    assert environment == {}
    assert _other_files(tmp_path / "cell") == _other_files(tmp_path / "without")
    started = _start_run_script(tmp_path, tmp_path / "cell", **environment)
    assert contract.retired_names_set(started["environ"]) == []


def test_an_entry_without_an_effect_reaches_the_pod_as_it_is_given(tmp_path, monkeypatch):
    # A cap that the collector's list sets, a name that nothing reads, a switch that is off, and the port.
    private = {
        "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES": "abc",
        "DYN_BENCHMARK_MODE": "decode",
        "DYN_BENCHMARK_HYBRID_LIVE_STATE": "0",
    }
    overrides = _with_environment(*private.items(), ("DYN_FORWARDPASS_METRIC_PORT", "9123"))
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    environment = {}

    _render(plan, cell, tmp_path / "cell", overrides, worker_environment=environment)

    # The entries stay in the deployment inputs: the pod holds each variable, and its result names it.
    assert environment == private
    request = json.loads((tmp_path / "cell" / "request.json").read_text())
    assert request == _derive(plan, cell, DEPLOYMENT)[1]
    started = _start_run_script(tmp_path, tmp_path / "cell", **environment)
    assert contract.retired_names_set(started["environ"]) == sorted([*private, "DYN_FORWARDPASS_METRIC_PORT"])
    assert {name: started["environ"][name] for name in private} == private


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_the_environment_of_the_gate_assigns_no_retired_name_of_an_entry_but_the_port(tmp_path, monkeypatch, phase):
    # Three public controls of the collector under retired names: a pool tag and a content word that are empty,
    # which have no effect in an SGLang cell, and the port of the metrics endpoint.
    public = {"DYN_BENCH_POOL_TAG": "", "DYN_BENCH_PREFILL_CONTENT": "", "DYN_FORWARDPASS_METRIC_PORT": "9123"}
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, phase)

    _render(plan, cell, tmp_path / "cell", _with_environment(*public.items()))

    def assigned(file: str) -> list[str]:
        """The retired names that the ``export`` lines of ``file`` assign, in the order of the lines."""
        lines = _exports((tmp_path / "cell" / file).read_text())
        names = [line.removeprefix("export ").split("=", 1)[0] for line in lines]
        return [name for name in names if name in NAMES]

    # ``run.sh`` of the cell exports the three, in the order of the entries. The file that the gate sources
    # before the preflight assigns the port, and neither other name.
    assert assigned("run.sh") == list(public)
    assert assigned("collector-runtime-env.sh") == ["DYN_FORWARDPASS_METRIC_PORT"]


def test_a_private_dataset_and_a_private_cap_give_one_request_in_both_renders(tmp_path, monkeypatch):
    address = "/data/private/conversations.json"
    names = ("DYN_BENCH_KV_WARMUP_DATASET", "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES")
    overrides = _with_references(monkeypatch, (names[0], address), (names[1], "7"))
    plan = _moe_plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode", "tep")

    # The values of the two variables are read once, for the request of the attempt.
    entries, request = _derive(plan, cell, overrides)
    assert entries.request_values == {
        "content.dataset": {"uri": address, "sha256": None, "cache_dir": None},
        "workload.points.caps.decode_batch_size_samples": 7,
    }
    for name in names:
        monkeypatch.delenv(name)

    # The two renders of a cell under private delivery: the retained folder without the values of the caller,
    # the folder of the worker with them. Neither reads a variable: the request holds both values.
    retained, worker = tmp_path / "retained", tmp_path / "worker"
    for folder, resolve in ((retained, False), (worker, True)):
        folder.mkdir()
        environment = {}
        selfbench_host.render_cell(
            plan,
            cell,
            folder,
            request=request,
            entries=entries,
            resolve_environment=resolve,
            worker_environment=environment,
        )
        assert environment == {}
        assert [file for file, text in _files(folder).items() if address in text] == ["request.json"]
    assert (retained / "request.json").read_bytes() == (worker / "request.json").read_bytes()
    held = json.loads((worker / "request.json").read_text())
    assert held == request
    assert held["content"]["dataset"]["uri"] == address
    assert held["workload"]["points"]["caps"]["decode_batch_size_samples"] == 7
    assert _files(retained) == _files(worker)


# ---------------------------------------------------------------------------------------------------------------
# The cell loop of the runner
# ---------------------------------------------------------------------------------------------------------------


def _notices(caplog) -> list[str]:
    return [message for message in caplog.messages if "no effect on this cell" in message]


def _skipped(caplog) -> list[str]:
    return [message for message in caplog.messages if message.startswith("Skipping metadata refresh")]


def test_a_reference_without_an_effect_is_named_when_its_cell_is_rendered(tmp_path, monkeypatch, caplog):
    # Three references. Nothing reads the first, whatever it holds. The switch is off, which only its value
    # says. The cap of the decode grid is checked in a prefill cell and is the cap of a decode cell; its value
    # is a number that stands in no other text.
    overrides = _with_references(
        monkeypatch,
        ("DYN_BENCHMARK_MODE", MARKER),
        ("DYN_BENCHMARK_RANDOMIZE_KDA_STATE", "0"),
        ("DYN_DECODE_MAX_BATCH_SIZE_SAMPLES", CAP_MARKER),
    )
    plan = _campaign_plan(tmp_path, overrides)
    prefill, decode = plan.cells
    expected = {
        prefill.cell_id: NO_EFFECT_NOTICE.format(
            cell_id=prefill.cell_id, names="DYN_BENCHMARK_RANDOMIZE_KDA_STATE, DYN_DECODE_MAX_BATCH_SIZE_SAMPLES"
        ),
        decode.cell_id: NO_EFFECT_NOTICE.format(cell_id=decode.cell_id, names="DYN_BENCHMARK_RANDOMIZE_KDA_STATE"),
    }
    for cell in plan.cells:
        assert selfbench_host.operator_entries(BACKEND, plan, cell, overrides).notice == expected[cell.cell_id]

    # Every logger is heard, at every level.
    with caplog.at_level(logging.DEBUG):
        errors, records, pods = _campaign(monkeypatch, tmp_path, plan, overrides)

    # One line for each cell, at warning level, which names the references that only their value showed to be
    # without an effect. The first reference is in neither line. No line of the log holds the value of the
    # first reference, which no rule reads, or the value of the cap, which a rule reads.
    assert errors == []
    assert [pod.cell for pod in pods] == list(plan.cells)
    assert _notices(caplog) == [expected[prefill.cell_id], expected[decode.cell_id]]
    assert MARKER not in caplog.text and CAP_MARKER not in caplog.text
    assert {record.levelno for record in caplog.records if "no effect on this cell" in record.getMessage()} == {
        logging.WARNING
    }
    assert pods[1].request["workload"]["points"]["caps"]["decode_batch_size_samples"] == int(CAP_MARKER)
    assert {record["status"] for record in records.values()} == {"passed"}

    # A resume reads the record of a passed cell again and names nothing.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=runner.logger.name):
        errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True)
    assert (errors, started) == ([], [])
    assert _notices(caplog) == [] and _skipped(caplog) == []


def test_the_refresh_of_a_passed_cell_skips_when_an_entry_is_refused(tmp_path, monkeypatch, caplog):
    # A cap of the decode grid: its value is checked in a prefill cell and is the cap of a decode cell. The
    # value is a number that stands in no other text.
    overrides = _with_references(monkeypatch, ("DYN_DECODE_MAX_BATCH_SIZE_SAMPLES", CAP_MARKER))
    plan = _campaign_plan(tmp_path, overrides)
    # Every logger is heard, at every level, in the run and in its resume.
    caplog.set_level(logging.DEBUG)
    errors, records, pods = _campaign(monkeypatch, tmp_path, plan, overrides)
    assert errors == []
    assert pods[1].request["workload"]["points"]["caps"]["decode_batch_size_samples"] == int(CAP_MARKER)
    assert {record["status"] for record in records.values()} == {"passed"}

    # The variable of the first reference is gone, and the record of each cell lacks what a refresh reads from
    # its files.
    monkeypatch.delenv("DYN_DECODE_MAX_BATCH_SIZE_SAMPLES")
    _forget(tmp_path, *_read_from_the_files(plan.cells[0]))
    before = json.loads((tmp_path / "checkpoints" / "fpm_forward.json").read_text())["cells"]
    errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True)

    # The rule of the cap needs its value, so the entries of a cell cannot be read without the variable. The
    # refresh of each cell is skipped with one line that names the variable; the cell stays passed, its record
    # is the one it had, and no pod is started.
    assert (errors, started) == ([], [])
    assert _skipped(caplog) == [
        f"Skipping metadata refresh for passed FPM cell {cell.cell_id}: archived environment "
        "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES requires the original value in the caller's environment"
        for cell in plan.cells
    ]
    assert records == before
    assert {record["status"] for record in records.values()} == {"passed"}
    # No line of the log of the run or of its resume holds the value of the cap.
    assert CAP_MARKER not in caplog.text


@pytest.mark.parametrize("publish", [False, True], ids=["a resume", "a resume that publishes"])
def test_the_refresh_of_a_passed_cell_fails_a_cell_whose_files_contradict_it_where_an_entry_cannot_be_read(
    tmp_path, monkeypatch, caplog, publish
):
    # A cap of the decode grid, given as a reference: the rule of a cap needs its value in a cell of either
    # phase. The value is a number that stands in no other text.
    name = "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES"
    overrides = _with_references(monkeypatch, (name, CAP_MARKER))
    plan = _campaign_plan(tmp_path, overrides)
    prefill, decode = plan.cells
    # Every logger is heard, at every level, in the run and in its resume.
    caplog.set_level(logging.DEBUG)
    errors, records, _pods = _campaign(monkeypatch, tmp_path, plan, overrides)
    assert errors == []
    assert {record["status"] for record in records.values()} == {"passed"}

    # The provenance file of the decode cell names another installed release than the results of its run, and
    # the variable of the reference is gone.
    decode_pod = _cell_folder(tmp_path, plan, decode) / "raw" / POD
    _edit_file(decode_pod / PROVENANCE_FILENAME, lambda document: document["runtime"].update(backend_version="0.5.22"))
    monkeypatch.delenv(name)
    before = json.loads((tmp_path / "checkpoints" / "fpm_forward.json").read_text())["cells"]
    errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True, publish=publish)

    # The entries of neither cell can be read without the variable, and the retained files of each cell are
    # held to the check of the refresh all the same. No pod is started, and the resume reports a campaign with
    # a cell that is not passed.
    assert started == []
    assert [(error["error_type"], error["classification"]) for error in errors] == [
        ("IncompleteCampaign", "campaign_incomplete")
    ]
    # Files that contradict the cell fail it, with the text of the contradiction.
    release = _evidence(decode, decode_pod, "release", rank=0, found="0.5.23", expected="0.5.22")
    assert records[decode.cell_id] == {
        **before[decode.cell_id],
        "status": "failed",
        "error_type": "_InvalidGlmMeasurement",
        "error": release,
    }
    # The files of the prefill cell are in order: it stays passed with the record it had. One line for each
    # cell says why its record was not read again, and the line of the prefill cell names the variable.
    assert records[prefill.cell_id] == before[prefill.cell_id]
    assert _skipped(caplog) == [
        f"Skipping metadata refresh for passed FPM cell {prefill.cell_id}: archived environment {name} requires "
        "the original value in the caller's environment",
        f"Skipping metadata refresh for passed FPM cell {decode.cell_id}: {release}",
    ]
    # Nothing is published, and no line of the log of the run or of its resume holds the value of the cap.
    assert not (tmp_path / "systems").exists()
    assert CAP_MARKER not in caplog.text


@pytest.mark.parametrize("error", [OSError, TypeError, ValueError])
@pytest.mark.parametrize("reading", ["operator_entries", "request_values"])
def test_the_refresh_of_a_passed_cell_checks_its_files_whatever_error_the_reading_of_its_entries_raises(
    tmp_path, monkeypatch, reading, error
):
    overrides = _with_references(monkeypatch, ("DYN_DECODE_MAX_BATCH_SIZE_SAMPLES", CAP_MARKER))
    plan = _campaign_plan(tmp_path, overrides)
    prefill, decode = plan.cells
    errors, records, _pods = _campaign(monkeypatch, tmp_path, plan, overrides)
    assert errors == []
    assert {record["status"] for record in records.values()} == {"passed"}

    # The provenance file of the decode cell names another installed release than the results of its run, and
    # one of the two readings of a refresh raises an error of a class that skips the refresh of a cell.
    decode_pod = _cell_folder(tmp_path, plan, decode) / "raw" / POD
    _edit_file(decode_pod / PROVENANCE_FILENAME, lambda document: document["runtime"].update(backend_version="0.5.22"))

    def fails(*_arguments, **_keywords):
        raise error("the reading failed")

    monkeypatch.setattr(selfbench_host, reading, fails)
    errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True)

    # The retained files of each cell are held to the check of the refresh all the same: the decode cell fails
    # for its files, the prefill cell stays passed, and no pod is started.
    assert started == []
    assert [(item["error_type"], item["classification"]) for item in errors] == [
        ("IncompleteCampaign", "campaign_incomplete")
    ]
    assert (records[decode.cell_id]["status"], records[decode.cell_id]["error_type"]) == (
        "failed",
        "_InvalidGlmMeasurement",
    )
    assert records[prefill.cell_id]["status"] == "passed"


def test_the_refresh_of_a_passed_cell_needs_no_variable_that_no_rule_reads(tmp_path, monkeypatch, caplog):
    # A reference under a name that no request replaces, and one under a name that nothing reads.
    overrides = _with_references(
        monkeypatch, ("SGLANG_PRIVATE_SETTING", "synthetic-private-setting"), ("DYN_BENCHMARK_MODE", "abc")
    )
    plan = _campaign_plan(tmp_path, overrides)
    errors, records, pods = _campaign(monkeypatch, tmp_path, plan, overrides)
    assert errors == []
    assert {record["status"] for record in records.values()} == {"passed"}
    requests = {pod.cell.cell_id: pod.request for pod in pods}

    monkeypatch.delenv("SGLANG_PRIVATE_SETTING")
    monkeypatch.delenv("DYN_BENCHMARK_MODE")
    _forget(tmp_path, *_read_from_the_files(plan.cells[0]))
    with caplog.at_level(logging.WARNING, logger=runner.logger.name):
        errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True)

    # Neither variable is needed to read the entries of a cell: the record of each cell is read from its files
    # again, and nothing is logged.
    assert (errors, started) == ([], [])
    assert _skipped(caplog) == [] and _notices(caplog) == []
    for cell in plan.cells:
        record = records[cell.cell_id]
        assert record["status"] == "passed"
        of_the_run = _read_from_the_files(cell, requests[cell.cell_id])
        assert {key: record[key] for key in of_the_run} == of_the_run


def test_both_calls_of_the_runner_read_the_entries_with_the_smoke_of_the_run(tmp_path, monkeypatch):
    # The cap of the batch axis of a prefill grid is the entry's in a formal run, and the collector's list sets
    # it in a smoke.
    overrides = _with_environment(("DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES", "5"))
    plan = _campaign_plan(tmp_path, overrides)
    field = "workload.points.caps.prefill_batch_size_samples"
    read = []
    operator_entries = selfbench_host.operator_entries

    def watched(backend, plan, cell, generator_overrides, **keywords):
        entries = operator_entries(backend, plan, cell, generator_overrides, **keywords)
        read.append((cell.workload_kind, keywords, entries.request_values))
        return entries

    monkeypatch.setattr(selfbench_host, "operator_entries", watched)
    of_a_smoke = [("prefill", {"smoke": True}, {}), ("decode", {"smoke": True}, {})]
    of_a_formal_run = [("prefill", {"smoke": False}, {field: 5}), ("decode", {"smoke": False}, {})]

    # The call before a launch, then the call of the refresh of a passed cell on a resume.
    for root in ("smoke", "formal"):
        (tmp_path / root).mkdir()
    errors, _records, pods = _campaign(monkeypatch, tmp_path / "smoke", plan, overrides, smoke=True)
    assert errors == []
    assert read == of_a_smoke
    assert pods[0].request["workload"]["points"]["caps"]["prefill_batch_size_samples"] == 1
    read.clear()
    errors, _records, started = _campaign(monkeypatch, tmp_path / "smoke", plan, overrides, smoke=True, resume=True)
    assert (errors, started) == ([], [])
    assert read == of_a_smoke

    read.clear()
    errors, _records, pods = _campaign(monkeypatch, tmp_path / "formal", plan, overrides)
    assert errors == []
    assert read == of_a_formal_run
    assert pods[0].request["workload"]["points"]["caps"]["prefill_batch_size_samples"] == 5
    read.clear()
    errors, _records, started = _campaign(monkeypatch, tmp_path / "formal", plan, overrides, resume=True)
    assert (errors, started) == ([], [])
    assert read == of_a_formal_run


def test_a_reference_with_a_content_word_that_the_collector_takes_for_no_backend_gets_the_shared_text(
    tmp_path, monkeypatch
):
    overrides = _with_references(monkeypatch, ("DYN_BENCH_PREFILL_CONTENT", MARKER))
    plan = _campaign_plan(tmp_path, overrides)
    # The words of the check that the collector holds a public control to, for a cell of every backend.
    shared = "collection control DYN_BENCH_PREFILL_CONTENT has an unsupported content mode"

    # A direct call: the word is read by the resolver of the collector, which refuses it.
    for cell in plan.cells:
        assert _refused(plan, cell, overrides) == shared

    # The cell loop: the collector holds the values of the caller to the same check before it reads the entries
    # of a cell, so the run ends with that text and no cell is started.
    with pytest.raises(ValueError, match=f"^{re.escape(shared)}$"):
        _campaign(monkeypatch, tmp_path, plan, overrides)


# ---------------------------------------------------------------------------------------------------------------
# Where a plan is made
# ---------------------------------------------------------------------------------------------------------------

# The line that names the variables of one channel that have no effect in the cells of a plan.
PLAN_NOTICE = (
    "fpm_forward: no effect on an SGLang cell: {channel} sets {names}. An SGLang cell reads none of them, and the "
    "result of a cell names each one its pod held."
)
# The options of a plan of the Slurm executor.
SLURM = {"fpm_executor": "slurm", "fpm_slurm_container_image": FAKE_IMAGE}
# The kinds of the cells of a start of both phases: a formal run, a smoke, and a run of the points of a points
# file.
STARTS = {"formal": ("FP", "FD"), "smoke": ("SP", "SD"), "points file": ("PP", "PD")}
PHASE_WORDS = {"P": " (in a prefill cell)", "D": " (in a decode cell)"}
# What the collector is started with beside ``_cli_argv``: the graph policy and the two releases of an SGLang plan.
SGLANG_START = (
    *("--fpm-prefill-cudagraph-policy", "runtime"),
    *("--fpm-backend-version", "0.5.23", "--fpm-runtime-backend-version", "0.5.23"),
)


def _inputs(tmp_path, overrides=None, *, model: str = DENSE, **options) -> dict:
    """The inputs of a plan of ``model`` with the deployment inputs ``overrides``. ``options`` are attributes of
    the parsed arguments."""
    folder = tmp_path / "plan"
    folder.mkdir(exist_ok=True)
    if model == MOE:
        options = {"fpm_parallel_presets": ["tep"], **options}
        return _moe_plan_inputs(folder, options=_options(**options), generator_overrides=overrides)
    return _plan_inputs(folder, options=_options(**options), generator_overrides=overrides)


def _planned(tmp_path, overrides=None, *, smoke: bool = False, **keywords):
    """The plan that ``build_collection_plan`` makes of ``_inputs`` for a start that is a smoke run or none."""
    return build_collection_plan(**_inputs(tmp_path, overrides, **keywords), smoke=smoke)


def _plan_refused(tmp_path, overrides=None, **keywords) -> str:
    """The text with which no plan is made of ``_inputs``. No error is chained to the refusal."""
    with pytest.raises(ValueError) as refused:
        _planned(tmp_path, overrides, **keywords)
    assert refused.value.__cause__ is None and refused.value.__context__ is None
    return str(refused.value)


def _printed(capsys) -> list[str]:
    """The lines that were written to stderr since the last call. Nothing was written to stdout."""
    captured = capsys.readouterr()
    assert captured.out == ""
    return captured.err.splitlines()


def _of_the_shell(name: str) -> str:
    """The sentence that refuses a plan on Slurm for ``name`` in the environment of the collector."""
    return _sentence(
        COLLECTOR,
        name,
        "a cell on Slurm inherits it, and an SGLang cell reads no such variable",
        f"Unset it before the collector is started; {REFUSED_IN_THE_COLLECTOR[name]}",
    )


def _points_option(tmp_path) -> dict:
    """The option of a plan that measures the points of a points file with one point for each phase."""
    points = tmp_path / "points.json"
    points.write_text(json.dumps(POINTS))
    return {"fpm_benchmark_points_file": str(points)}


def _arguments(tmp_path, *extra: str):
    """The parsed arguments of a start that runs the dense SGLang collection, and its case plan."""
    argv = [word for word in _cli_argv(tmp_path, *SGLANG_START, *extra) if word != "--plan-only"]
    args = cli._parser().parse_args(argv)
    cases = build_collection_case_plan(
        backend=args.backend,
        model_path=args.model_path,
        model_architecture=args.model_architecture,
        gpu_type=args.gpu,
        sm_version=args.sm,
        model_cases_path=args.model_cases,
    )
    return args, cases


def _typed(*entries: tuple[str, str]) -> tuple[str, ...]:
    """The arguments that give the FAKE image and ``entries`` as literals of ``K8sConfig.extra_env``."""
    items = json.dumps([{"name": name, "value": value} for name, value in entries])
    return ("--generator-set", f"K8sConfig.k8s_image={FAKE_IMAGE}", "--generator-set", f"K8sConfig.extra_env={items}")


def test_no_test_of_this_file_inherits_a_retired_name():
    # The fixture of this file took them out, whatever the shell that runs the tests exports.
    assert contract.retired_names_set(os.environ) == []


def test_the_planner_hands_the_host_the_plan_and_the_environment_and_prints_what_it_returns(
    tmp_path, monkeypatch, capsys
):
    overrides = _with_environment(("DYN_BENCHMARK_MODE", "abc"))
    handed = []

    def check_plan_entries(backend, **keywords):
        handed.append((backend, keywords))
        return ("the first line", "the second line")

    monkeypatch.setattr(selfbench_host, "check_plan_entries", check_plan_entries)

    plan = _planned(tmp_path, overrides, smoke=True)

    # One call, with the backend of the registry, the options and the capability profile of the plan, the
    # deployment inputs as they were given, the environment of the process and the smoke of the start.
    ((backend, keywords),) = handed
    assert backend is BACKEND
    assert sorted(keywords) == ["capability", "environ", "generator_overrides", "options", "smoke"]
    assert (keywords["options"], keywords["capability"]) == (plan.options, plan.capability)
    assert keywords["generator_overrides"] is overrides
    assert keywords["environ"] is os.environ
    assert keywords["smoke"] is True
    # Each returned line is one line of stderr, in their order.
    assert _printed(capsys) == ["the first line", "the second line"]

    # The keyword of the planner has the default of a start that is no smoke run.
    handed.clear()
    build_collection_plan(**_inputs(tmp_path, overrides))
    assert handed[0][1]["smoke"] is False


def test_a_plan_is_refused_for_every_retired_name_in_the_pod_spec(tmp_path, capsys):
    overrides = _with_worker_environment(*((name, MARKER) for name in NAMES))

    for options in ({}, SLURM):
        text = _plan_refused(tmp_path, overrides, **options)
        # One sentence for each name in the order of the list. The cells of both phases refuse a name, and its
        # sentence stands once.
        assert text == " ".join(_sentence(POD_SPEC, name, POD_SPEC_REASON, POD_SPEC_WAY) for name in NAMES)
        assert MARKER not in text

    # Beside an entry of K8sConfig.extra_env under the same name, which a cell takes.
    both = _with_worker_environment(("DYN_BENCH_CONTENT_SEED", "7"))
    both["K8sConfig"]["extra_env"] = [{"name": "DYN_BENCH_CONTENT_SEED", "value": "7"}]
    assert _plan_refused(tmp_path, both) == _sentence(POD_SPEC, "DYN_BENCH_CONTENT_SEED", POD_SPEC_REASON, POD_SPEC_WAY)
    assert _printed(capsys) == []


@pytest.mark.parametrize(
    ("address", "refused"),
    [
        (f"https://{MARKER}.invalid/{MARKER}.json?{MARKER}={MARKER}", QUERY_STRING),
        (f"https://{MARKER}:{MARKER}@{MARKER}.invalid/{MARKER}.json", USER_INFORMATION),
    ],
)
def test_the_two_refused_forms_of_a_dataset_address_where_a_plan_is_made(
    tmp_path, monkeypatch, capsys, address, refused
):
    name = "DYN_BENCH_KV_WARMUP_DATASET"
    sentence = _sentence(EXTRA_ENV, name, *refused)

    # A literal refuses the plan of the model whose cells send dataset text. No part of the address is in the
    # text.
    text = _plan_refused(tmp_path, _with_environment((name, address)), model=MOE)
    assert text == sentence
    assert MARKER not in text
    assert _printed(capsys) == []

    # A reference holds no address where the plan is made: the plan is made, the entry is neither refused nor
    # named, and each cell refuses the address when it is derived.
    references = _with_references(monkeypatch, (name, address))
    plan = _planned(tmp_path, references, model=MOE)
    assert _printed(capsys) == []
    for cell in plan.cells:
        assert _refused(plan, cell, references) == _refusal(cell, sentence)

    # The cells of the model without expert layers send seeded token ids and read no dataset: in both forms
    # the entry has no effect there, whatever it holds, and the plan names it.
    for overrides in (_with_environment((name, address)), references):
        _planned(tmp_path, overrides)
        assert _printed(capsys) == [PLAN_NOTICE.format(channel=EXTRA_ENV, names=name)]


@pytest.mark.parametrize(
    ("name", "key"), [("DYN_BENCH_KV_WARMUP_DATASET", "uri"), ("DYN_BENCH_KV_WARMUP_CACHE_DIR", "cache_dir")]
)
def test_a_dataset_path_with_a_nul_character_refuses_the_plan_and_one_with_a_tab_is_taken(tmp_path, capsys, name, key):
    # A literal can hold a NUL character. No pod can open a path with one, and no variable can hold it.
    with_a_nul = f"/data/{MARKER}\x00{MARKER}.json"
    text = _plan_refused(tmp_path, _with_environment((name, with_a_nul)), model=MOE)
    assert text == _sentence(EXTRA_ENV, name, "its value holds a NUL character", "Give the value without it")
    assert MARKER not in text
    assert _printed(capsys) == []

    # A tab is a character of a path like every other: the value is taken as it is given.
    with_a_tab = "/data/a\tb.json"
    overrides = _with_environment((name, with_a_tab))
    plan = _planned(tmp_path, overrides, model=MOE)
    assert _printed(capsys) == []
    for cell in plan.cells:
        dataset = _derive(plan, cell, overrides)[1]["content"]["dataset"]
        assert dataset == {"uri": None, "sha256": None, "cache_dir": None, key: with_a_tab}


@pytest.mark.parametrize(
    "name", ["DYN_BENCH_KV_WARMUP_DATASET", "DYN_BENCH_KV_WARMUP_SHA256", "DYN_BENCH_KV_WARMUP_CACHE_DIR"]
)
def test_a_nul_character_in_a_dataset_entry_has_no_effect_where_no_cell_sends_dataset_text(tmp_path, capsys, name):
    # The cells of the model without expert layers read no dataset: the value of the entry is not looked at.
    _planned(tmp_path, _with_environment((name, f"/data/{MARKER}\x00.json")), model=DENSE)
    assert _printed(capsys) == [PLAN_NOTICE.format(channel=EXTRA_ENV, names=name)]


def test_a_digest_with_a_nul_character_is_refused_for_the_character(tmp_path):
    # The character is looked for before the form of a digest is read.
    name = "DYN_BENCH_KV_WARMUP_SHA256"
    text = _plan_refused(tmp_path, _with_environment((name, "ab" * 31 + "a\x00")), model=MOE)
    assert text == _sentence(EXTRA_ENV, name, "its value holds a NUL character", "Give the value without it")


@pytest.mark.parametrize(
    ("model", "option", "sends_dataset_text"),
    [
        pytest.param(DENSE, {"fpm_content": "dataset_text"}, True, id="the option asks for dataset text"),
        pytest.param(DENSE, {}, False, id="no option, a model without expert layers"),
        pytest.param(MOE, {}, True, id="no option, a model with expert layers"),
    ],
)
def test_an_empty_content_entry_beside_a_dataset_address_leaves_the_content_to_the_option_and_the_model(
    tmp_path, capsys, model, option, sends_dataset_text
):
    word, address = "DYN_BENCH_PREFILL_CONTENT", "DYN_BENCH_KV_WARMUP_DATASET"
    overrides = _with_environment((word, ""), (address, "/data/f.json"))
    held = {"uri": "/data/f.json", "sha256": None, "cache_dir": None}

    plan = _planned(tmp_path, overrides, model=model, **option)

    # An empty content word says no content and has no effect. The content of a cell is that of the option,
    # and without an option the choice of the backend: dataset text for a model with expert layers. Where the
    # cells send dataset text the address is taken, and where they send seeded token ids it has no effect.
    without_effect = [word] if sends_dataset_text else [word, address]
    assert _printed(capsys) == [PLAN_NOTICE.format(channel=EXTRA_ENV, names=", ".join(without_effect))]
    for cell in plan.cells:
        without = _derive(plan, cell, DEPLOYMENT)[1]
        entries, watched = _read(plan, cell, overrides)
        request = _derive(plan, cell, overrides)[1]
        assert entries.notice is None
        assert [item["name"] for item in entries.generator_overrides["K8sConfig"]["extra_env"]] == without_effect
        if sends_dataset_text:
            taken = EntryReading({"content.dataset": held}, frozenset({address}), frozenset({word}), frozenset())
            assert watched.readings == [taken]
            assert request == _changed(without, "content.dataset", held)
        else:
            assert watched.readings == [EntryReading({}, frozenset(), frozenset({word, address}), frozenset())]
            assert entries.generator_overrides is overrides
            assert request == without


@pytest.mark.parametrize(("option", "name", "value", "typed", "field"), ONE_FIELD_TWICE)
def test_a_plan_is_refused_for_an_option_and_an_entry_that_disagree(
    tmp_path, monkeypatch, capsys, option, name, value, typed, field
):
    text = f"{EXTRA_ENV} sets {name}, and {typed} gives {field} of the request another value. Give the setting once."

    # The cells of both phases refuse the pair, and the sentence stands once.
    refused = _plan_refused(tmp_path, _with_environment((name, value)), **option)
    assert refused == text
    assert MARKER not in refused
    assert _printed(capsys) == []
    if name in STATE:
        # A state switch is loaded as a literal alone.
        return
    # A reference holds no value where the plan is made, so the pair is left to the cell.
    assert _planned(tmp_path, _with_references(monkeypatch, (name, value)), **option).cells
    assert _printed(capsys) == []


@pytest.mark.parametrize(
    ("option", "name", "value"),
    [
        ({"fpm_content_seed": "seed-a"}, "DYN_BENCH_CONTENT_SEED", "seed-a"),
        ({"fpm_content": "dataset_text"}, "DYN_BENCH_PREFILL_CONTENT", "sharegpt_chain"),
        ({"fpm_state": "real"}, "DYN_BENCH_KV_WARMUP", "on"),
        ({"fpm_state": "real"}, "DYN_BENCH_PREFILL_REAL_SEED", "TRUE"),
    ],
)
def test_a_plan_is_made_of_an_option_and_an_entry_that_agree(tmp_path, capsys, option, name, value):
    # The entry is taken by the cells of both phases, and an entry that is taken is not named.
    assert _planned(tmp_path, _with_environment((name, value)), **option).cells
    assert _printed(capsys) == []


def test_a_literal_port_is_held_to_the_check_of_the_collector_where_a_plan_is_made(tmp_path, monkeypatch, capsys):
    name = "DYN_FORWARDPASS_METRIC_PORT"
    # The words of the check that the collector holds the control to, for a cell of every backend.
    shared = "collection control DYN_FORWARDPASS_METRIC_PORT must be an integer from 1 through 65535"

    # A literal that is no port refuses the plan, with those words as the reason.
    for value in ("0", "65536", MARKER):
        text = _plan_refused(tmp_path, _with_environment((name, value)), fpm_max_gpus=1)
        assert text == _sentence(EXTRA_ENV, name, shared, PORT_WAY)
        assert MARKER not in text
    assert _printed(capsys) == []

    # A port has no effect in an SGLang cell and is named.
    named = [PLAN_NOTICE.format(channel=EXTRA_ENV, names=name)]
    _planned(tmp_path, _with_environment((name, "9123")), fpm_max_gpus=1)
    assert _printed(capsys) == named

    # A reference holds no value where the plan is made, and is named like a port. The collector holds the
    # variable of the caller to its check before it reads the entries of the first cell, so the run ends with
    # the words of the check alone and no cell is started.
    references = _with_references(monkeypatch, (name, "0"))
    plan = _planned(tmp_path, references, fpm_max_gpus=1)
    assert _printed(capsys) == named
    with pytest.raises(ValueError, match=f"^{re.escape(shared)}$"):
        _campaign(monkeypatch, tmp_path, plan, references)


@pytest.mark.parametrize("variant", ["dense", "expert layers", "two ranks", "points file", "slurm"])
def test_the_caps_planned_for_a_kind_of_cell_are_those_of_the_list_of_such_a_cell(tmp_path, monkeypatch, variant):
    points_from_file = variant == "points file"
    options = {"points file": _points_option(tmp_path), "slurm": SLURM}.get(variant, {})
    plan = {"expert layers": _moe_plan, "two ranks": _dep_plan}.get(variant, _plan)(tmp_path, monkeypatch, **options)
    prefix = "workload.points.caps."

    # The caps that the collector's argument list of each cell of the plan sets, as the backend reads the list.
    for smoke in (False,) if points_from_file else (False, True):
        for cell in plan.cells:
            fields = _read(plan, cell, DEPLOYMENT, smoke=smoke)[1].collector_fields
            caps = frozenset(field for field in fields if field.startswith(prefix))
            assert caps == sglang_backend._COLLECTOR_CAPS[(cell.workload_kind, smoke, points_from_file)]
            # No list holds a cap of the grid of the other phase.
            assert all(field.startswith(f"{prefix}{cell.workload_kind}_") for field in caps)


def test_the_caps_planned_for_a_kind_of_cell_are_those_of_the_table_of_this_file(tmp_path, monkeypatch):
    planned = {}
    for kind in KINDS:
        of_the_list = {cap for cap, _minimum, _record, letters in CAPS.values() if letters[KINDS.index(kind)] == "L"}
        key = ({"P": "prefill", "D": "decode"}[kind[1]], kind[0] == "S", kind[0] == "P")
        planned[key] = frozenset(f"workload.points.caps.{cap}" for cap in of_the_list)

    # One key for each kind of cell, and none for a smoke run of a points file.
    assert planned == sglang_backend._COLLECTOR_CAPS

    # The options refuse that pair before a plan is made, and the backend refuses it with the same text when
    # it is asked about it all the same.
    plan = _plan(tmp_path, monkeypatch, **_points_option(tmp_path))
    text = "--fpm-benchmark-points-file cannot be combined with --smoke"
    with pytest.raises(ValueError, match=f"^{re.escape(text)}$"):
        BACKEND.check_plan_entries([], options=plan.options, capability=plan.capability, smoke=True)
    with pytest.raises(ValueError, match=f"^{re.escape(text)}$"):
        _options(smoke=True, **_points_option(tmp_path))


@pytest.mark.parametrize("name", NAMES)
def test_a_retired_name_of_the_shell_is_refused_or_named_for_a_plan_on_slurm(tmp_path, monkeypatch, capsys, name):
    monkeypatch.setenv(name, MARKER)

    if name in WITHOUT_EFFECT_IN_THE_COLLECTOR:
        assert _planned(tmp_path, **SLURM).cells
        assert _printed(capsys) == [PLAN_NOTICE.format(channel=COLLECTOR, names=name)]
        return
    text = _plan_refused(tmp_path, **SLURM)
    assert text == _of_the_shell(name)
    assert MARKER not in text
    assert _printed(capsys) == []


def test_the_names_of_the_shell_are_refused_and_named_together(tmp_path, monkeypatch, capsys):
    for name in NAMES:
        monkeypatch.setenv(name, MARKER)

    # One sentence for each refused name, in the order of the sorted names.
    text = _plan_refused(tmp_path, **SLURM)
    assert text == " ".join(_of_the_shell(name) for name in sorted(REFUSED_IN_THE_COLLECTOR))
    assert MARKER not in text
    assert _printed(capsys) == []

    # Without them the plan is made, and one line names the others.
    for name in REFUSED_IN_THE_COLLECTOR:
        monkeypatch.delenv(name)
    assert _planned(tmp_path, **SLURM).cells
    printed = _printed(capsys)
    assert printed == [PLAN_NOTICE.format(channel=COLLECTOR, names=", ".join(sorted(WITHOUT_EFFECT_IN_THE_COLLECTOR)))]
    assert MARKER not in printed[0]


def test_a_plan_on_slurm_is_refused_for_the_pod_spec_then_the_shell_then_the_entries(tmp_path, monkeypatch):
    # Three variables that each refuse the plan: the pool tag in the environment of the collector, a label in
    # the pod spec, and an entry of K8sConfig.extra_env that is not supported.
    monkeypatch.setenv("DYN_BENCH_POOL_TAG", MARKER)
    overrides = _with_worker_environment(("DYN_FPM_WORKER_ID", MARKER))
    overrides["K8sConfig"]["extra_env"] = [{"name": "DYN_BENCH_GIANT_KV_REPEATS", "value": "3"}]

    text = _plan_refused(tmp_path, overrides, **SLURM)

    # One sentence for each, joined by one blank: the pod spec, then the shell, then the entries.
    assert text == " ".join(
        [
            _sentence(POD_SPEC, "DYN_FPM_WORKER_ID", POD_SPEC_REASON, POD_SPEC_WAY),
            _of_the_shell("DYN_BENCH_POOL_TAG"),
            _sentence(EXTRA_ENV, "DYN_BENCH_GIANT_KV_REPEATS", *NOT_SUPPORTED),
        ]
    )
    assert MARKER not in text


def test_a_name_in_the_pod_spec_and_in_the_shell_is_refused_for_both(tmp_path, monkeypatch):
    name = "DYN_BENCH_POOL_TAG"
    monkeypatch.setenv(name, MARKER)

    text = _plan_refused(tmp_path, _with_worker_environment((name, MARKER)), **SLURM)

    # Only an entry of K8sConfig.extra_env makes a name of the shell the entry's. An entry of the pod spec
    # under the name leaves the variable of the shell to be refused, behind the sentence of the pod spec.
    assert text == " ".join([_sentence(POD_SPEC, name, POD_SPEC_REASON, POD_SPEC_WAY), _of_the_shell(name)])
    assert MARKER not in text


def test_a_name_of_the_shell_with_an_empty_value_counts_as_set(tmp_path, monkeypatch, capsys):
    # An entry of K8sConfig.extra_env with an empty pool tag has no effect. The shell is held by the name.
    monkeypatch.setenv("DYN_BENCH_POOL_TAG", "")
    assert _plan_refused(tmp_path, **SLURM) == _of_the_shell("DYN_BENCH_POOL_TAG")

    monkeypatch.delenv("DYN_BENCH_POOL_TAG")
    monkeypatch.setenv("DYN_BENCHMARK_MODE", "")
    assert _planned(tmp_path, **SLURM).cells
    assert _printed(capsys) == [PLAN_NOTICE.format(channel=COLLECTOR, names="DYN_BENCHMARK_MODE")]


def test_the_host_hands_a_backend_the_names_of_the_shell_and_none_of_their_values(tmp_path):
    plan = _planned(tmp_path, **SLURM)
    handed = []

    class Recording:
        def check_plan_entries(self, entries, **keywords):
            handed.append((list(entries), keywords))
            return ("a line",)

    overrides = _with_environment(("DYN_BENCH_CONTENT_SEED", "7"))
    overrides["K8sConfig"]["worker_extra_pod_spec"] = {
        "mainContainer": {"env": [{"name": "DYN_FPM_GC_POLICY", "value": MARKER}]}
    }
    # Two retired names with a value, one that an entry gives, one with an empty value, and another variable.
    environ = {
        "DYN_BENCH_POOL_TAG": MARKER,
        "DYN_BENCH_CONTENT_SEED": MARKER,
        "DYN_BENCHMARK_MODE": "",
        "PATH": MARKER,
    }

    lines = selfbench_host.check_plan_entries(
        Recording(),
        options=plan.options,
        capability=plan.capability,
        generator_overrides=overrides,
        environ=environ,
        smoke=True,
    )

    # The entries of the inputs as they are read for a cell, then the names of the shell in their sorted order,
    # each without a value. The lines of the backend are returned as they are.
    ((entries, keywords),) = handed
    assert entries == [
        OperatorEntry(EXTRA_ENV, "DYN_BENCH_CONTENT_SEED", "7"),
        OperatorEntry(POD_SPEC, "DYN_FPM_GC_POLICY", None),
        OperatorEntry(COLLECTOR, "DYN_BENCHMARK_MODE", None),
        OperatorEntry(COLLECTOR, "DYN_BENCH_POOL_TAG", None),
    ]
    assert MARKER not in repr(entries)
    assert keywords == {"options": plan.options, "capability": plan.capability, "smoke": True}
    assert lines == ("a line",)


# The names that the launch of a cell sets itself: fpm_env.sh of a cell exports the value of the launch for each.
LAUNCH_NAMES = ("FPM_EXITS_WHEN_DONE", "FPM_DISCOVERY", "FPM_RESULT_SCHEMA_VERSION")


def _of_the_launch(channel: str, name: str) -> str:
    """The sentence that refuses a plan for an entry of ``channel`` under a name that the launch sets itself."""
    return (
        f"{channel} sets {name}: the launch of a cell sets this variable itself, and no entry changes its value. "
        "Remove it."
    )


@pytest.mark.parametrize("name", LAUNCH_NAMES)
def test_a_plan_is_refused_for_an_entry_under_a_name_that_the_launch_of_a_cell_sets_itself(tmp_path, name):
    # Such an entry would change nothing of the cell, and the operator would not be told: the plan is refused
    # for it by its channel and its name, in either list of the deployment inputs, and its value is not named.
    assert _plan_refused(tmp_path, _with_environment((name, MARKER))) == _of_the_launch(EXTRA_ENV, name)
    assert _plan_refused(tmp_path, _with_worker_environment((name, MARKER))) == _of_the_launch(POD_SPEC, name)


def test_the_host_refuses_such_an_entry_for_every_backend_before_the_backend_is_asked(tmp_path):
    plan = _planned(tmp_path)
    asked = []

    class Recording:
        def check_plan_entries(self, entries, **_keywords):
            asked.append(list(entries))
            return ("a line",)

    def check(overrides):
        return selfbench_host.check_plan_entries(
            Recording(),
            options=plan.options,
            capability=plan.capability,
            generator_overrides=overrides,
            environ={},
            smoke=False,
        )

    first, second, third = LAUNCH_NAMES
    overrides = _with_environment((second, MARKER), (first, MARKER))
    overrides["K8sConfig"]["worker_extra_pod_spec"] = {"mainContainer": {"env": [{"name": third, "value": MARKER}]}}

    # FAKE: a backend that takes every entry. The refusal is the host's: one sentence for each entry in the
    # order of the entries, those of K8sConfig.extra_env first, and the backend is not asked.
    with pytest.raises(ValueError) as refused:
        check(overrides)
    assert str(refused.value) == " ".join(
        [_of_the_launch(EXTRA_ENV, second), _of_the_launch(EXTRA_ENV, first), _of_the_launch(POD_SPEC, third)]
    )
    assert asked == []

    # Another name that fpm_env.sh exports is not among the three: the host hands the plan to the backend.
    assert check(_with_environment(("FPM_NODE_COUNT", "2"))) == ("a line",)
    assert asked == [[]]


@pytest.mark.parametrize("form", ["literal", "reference"])
def test_a_name_of_the_shell_may_stand_when_an_entry_gives_it(tmp_path, monkeypatch, capsys, form):
    # A cap and the seed, neither of which the shell alone may set.
    given = (("DYN_DECODE_MAX_BATCH_SIZE_SAMPLES", "7"), ("DYN_BENCH_CONTENT_SEED", "seed-a"))
    for name, value in given:
        monkeypatch.setenv(name, value)
    overrides = _with_environment(*given) if form == "literal" else _with_references(monkeypatch, *given)

    assert _planned(tmp_path, overrides, **SLURM).cells

    # The name is the entry's, and no line names it as a variable of the shell. A literal is decided with what
    # it holds: the cap is the cap of a decode cell and has no effect in a prefill cell, and the seed is taken.
    # A reference is left to its cell.
    in_a_prefill_cell = PLAN_NOTICE.format(
        channel=EXTRA_ENV, names="DYN_DECODE_MAX_BATCH_SIZE_SAMPLES (in a prefill cell)"
    )
    assert _printed(capsys) == ([in_a_prefill_cell] if form == "literal" else [])

    # Without the entries the plan is refused for both names.
    assert _plan_refused(tmp_path, **SLURM) == " ".join(
        _of_the_shell(name) for name in ("DYN_BENCH_CONTENT_SEED", "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES")
    )


def test_the_shell_is_read_for_a_plan_of_the_registry_on_slurm_alone(tmp_path, monkeypatch, capsys):
    vllm_on_slurm = {"fpm_executor": "slurm", "fpm_slurm_container_image": "example/vllm:test"}

    def plans() -> list:
        # An SGLang plan of the Kubernetes executor, and a vLLM plan of the Slurm executor.
        of_sglang = _planned(tmp_path)
        of_vllm = _plan_inputs(tmp_path / "plan", backend="vllm", options=_options(**vllm_on_slurm))
        return [of_sglang, build_collection_plan(**of_vllm), build_collection_plan(**of_vllm, smoke=True)]

    without = [(plan.to_dict(), plan.sha256) for plan in plans()]
    assert _printed(capsys) == []

    def unreachable(_environment):
        raise AssertionError("the environment of the collector was read for a plan whose cells do not inherit it")

    monkeypatch.setattr(contract, "retired_names_set", unreachable)
    for name in NAMES:
        monkeypatch.setenv(name, MARKER)

    # Every retired name is in the environment: the plans are those made without them, and nothing is printed.
    assert [(plan.to_dict(), plan.sha256) for plan in plans()] == without
    assert _printed(capsys) == []


def test_the_shell_is_held_on_every_start(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DYN_BENCH_POOL_TAG", MARKER)
    slurm = ("--fpm-executor", "slurm", "--fpm-slurm-container-image", FAKE_IMAGE)
    folders = ("--checkpoint-dir", str(tmp_path / "checkpoints"), "--fpm-artifact-root", str(tmp_path / "artifacts"))
    text = _of_the_shell("DYN_BENCH_POOL_TAG")

    # A start that runs cells: a formal run, its resume, a smoke, and a smoke of one cell.
    for extra in ((), ("--resume",), ("--smoke",), ("--smoke", "--limit", "1")):
        args, cases = _arguments(tmp_path, *slurm, *folders, *extra)
        with pytest.raises(ValueError) as refused:
            entry.resolve_run_inputs(args, cases)
        assert str(refused.value) == text
    assert not (tmp_path / "checkpoints").exists() and not (tmp_path / "artifacts").exists()

    # A start that prints its plan ends with the refusal as the error of its arguments, and prints no plan.
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "restored after the test")
    with pytest.raises(SystemExit) as stopped:
        cli.main(_cli_argv(tmp_path, *SGLANG_START, *slurm))
    captured = capsys.readouterr()
    assert stopped.value.code == 2
    assert captured.out == ""
    assert captured.err.endswith(f"error: {text}\n")
    assert MARKER not in captured.err


def test_a_plan_judges_the_cells_of_both_phases_whichever_cells_its_start_runs(tmp_path):
    # The cap of the batch axis of a prefill grid. In a smoke the collector's list sets it in a prefill cell,
    # which does not read the entry, and a decode cell holds its value to the rule of a cap.
    name = "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES"
    text = _sentence(EXTRA_ENV, name, *NO_WHOLE_NUMBER)

    # A smoke of one cell runs the first prefill cell alone. The plan is refused all the same.
    args, cases = _arguments(tmp_path, "--smoke", "--limit", "1", *_typed((name, "abc")))
    with pytest.raises(ValueError) as refused:
        entry.resolve_run_inputs(args, cases)
    assert str(refused.value) == text

    # A plan of prefill cells alone holds no cell that reads the entry in a smoke, and is made. In a formal
    # run the entry is the cap of its cells, and the plan is refused.
    prefill_cells = ("--fpm-worker-type", "prefill")
    args, cases = _arguments(tmp_path, "--smoke", "--limit", "1", *prefill_cells, *_typed((name, "abc")))
    plan, _overrides = entry.resolve_run_inputs(args, cases)
    assert {cell.workload_kind for cell in plan.cells} == {"prefill"}
    args, cases = _arguments(tmp_path, *prefill_cells, *_typed((name, "abc")))
    with pytest.raises(ValueError) as refused:
        entry.resolve_run_inputs(args, cases)
    assert str(refused.value) == text


def test_a_refused_plan_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpoints, artifacts = tmp_path / "checkpoints", tmp_path / "artifacts"
    checkpoints.mkdir()
    artifacts.mkdir()
    folders = ("--checkpoint-dir", str(checkpoints), "--fpm-artifact-root", str(artifacts))
    in_the_pod_spec = json.dumps({"mainContainer": {"env": [{"name": "DYN_BENCH_CONTENT_SEED", "value": MARKER}]}})
    refused_for = {
        # A retired name in the pod spec, and a literal of K8sConfig.extra_env that a cell is refused for.
        ("--generator-set", f"K8sConfig.worker_extra_pod_spec={in_the_pod_spec}"): _sentence(
            POD_SPEC, "DYN_BENCH_CONTENT_SEED", POD_SPEC_REASON, POD_SPEC_WAY
        ),
        _typed(("DYN_BENCH_POOL_TAG", MARKER)): _sentence(EXTRA_ENV, "DYN_BENCH_POOL_TAG", *NOT_SUPPORTED),
    }

    for typed, text in refused_for.items():
        for start in ((), ("--resume",)):
            args, cases = _arguments(tmp_path, *folders, *typed, *start)
            with pytest.raises(ValueError) as refused:
                entry.resolve_run_inputs(args, cases)
            assert str(refused.value) == text

    # Neither folder holds a file, so no archive of the deployment inputs holds the value: no file under the
    # folder of the test does.
    assert list(checkpoints.iterdir()) == [] and list(artifacts.iterdir()) == []
    assert _files_that_hold(tmp_path, MARKER) == []


def test_the_notice_goes_to_stderr_and_a_start_that_prints_its_plan_prints_the_plan_alone(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "restored after the test")
    # An entry that nothing reads, the cap of the batch axis of a prefill grid, and the seed.
    typed = _typed(
        ("DYN_BENCHMARK_MODE", MARKER), ("DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES", "5"), ("DYN_BENCH_CONTENT_SEED", "7")
    )

    assert cli.main(_cli_argv(tmp_path, *SGLANG_START, *typed)) == 0

    # stdout is the plan and nothing else. One line of stderr names the entries without an effect: in a formal
    # run the cap is the cap of a prefill cell and has no effect in a decode cell. The seed is taken.
    captured = capsys.readouterr()
    printed = json.loads(captured.out)
    assert (printed["backend"], len(printed["cells"])) == ("sglang", 4)
    assert captured.err.splitlines() == [
        PLAN_NOTICE.format(
            channel=EXTRA_ENV, names="DYN_BENCHMARK_MODE, DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES (in a decode cell)"
        )
    ]
    assert MARKER not in captured.err

    # In a smoke the collector's list sets that cap in a prefill cell, so the entry has no effect in any cell
    # and is named without a phase. The plan is the same.
    assert cli.main(_cli_argv(tmp_path, *SGLANG_START, *typed, "--smoke")) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == printed
    assert captured.err.splitlines() == [
        PLAN_NOTICE.format(channel=EXTRA_ENV, names="DYN_BENCHMARK_MODE, DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES")
    ]


def test_the_notice_has_one_line_for_each_channel_with_the_names_in_the_order_they_are_given(
    tmp_path, monkeypatch, capsys
):
    for name in ("DYN_BENCHMARK_TIMEOUT", "DYN_BENCHMARK_MODE", "DYN_FPM_GC_POLICY"):
        monkeypatch.setenv(name, MARKER)
    overrides = _with_environment(
        # A name that the shell holds too: it is the entry's.
        ("DYN_FPM_GC_POLICY", MARKER),
        # The seed is taken, and an entry that is taken is not named.
        ("DYN_BENCH_CONTENT_SEED", "7"),
        # A cap of the decode grid has no effect in a prefill cell.
        ("DYN_DECODE_MAX_BATCH_SIZE_SAMPLES", "7"),
        ("DYN_BENCHMARK_OUTPUT_PATH", MARKER),
    )

    assert _planned(tmp_path, overrides, **SLURM).cells

    # The entries of the deployment inputs in their order, then the names of the shell, sorted.
    assert _printed(capsys) == [
        PLAN_NOTICE.format(
            channel=EXTRA_ENV,
            names="DYN_FPM_GC_POLICY, DYN_DECODE_MAX_BATCH_SIZE_SAMPLES (in a prefill cell), DYN_BENCHMARK_OUTPUT_PATH",
        ),
        PLAN_NOTICE.format(channel=COLLECTOR, names="DYN_BENCHMARK_MODE, DYN_BENCHMARK_TIMEOUT"),
    ]

    # A plan of prefill cells alone has one phase, and no name is followed by a phase. The shell is not read
    # for the Kubernetes executor.
    assert _planned(tmp_path, overrides, fpm_worker_type="prefill").cells
    assert _printed(capsys) == [
        PLAN_NOTICE.format(
            channel=EXTRA_ENV, names="DYN_FPM_GC_POLICY, DYN_DECODE_MAX_BATCH_SIZE_SAMPLES, DYN_BENCHMARK_OUTPUT_PATH"
        )
    ]


def _where_a_plan_is_made(name: str, value: str, start: str, model: str):
    """What a literal entry is where a plan of both phases is made, from ``TABLE``: the text of the refusal, the
    lines that name it as an entry without an effect, or None where the collector refuses the entry as it loads
    the inputs.

    A plan is refused for an entry that the cells of either phase refuse, with each sentence once. An entry
    that is taken or without an effect in both is named where it has no effect, with the phase when that is
    one of the two. A cap that the collector's list of a kind sets has no line for every value there: the
    entry is not read, whatever it holds.
    """
    outcomes = {}
    for kind in STARTS[start]:
        found = [
            line.outcome
            for line in TABLE
            if (line.name, line.value) == (name, value) and kind in line.kinds and model in line.models
        ]
        if not found and name in CAPS and CAPS[name][3][KINDS.index(kind)] == "L":
            found = [IGNORED]
        (outcomes[kind],) = found
    if any(isinstance(outcome, RefusedAtLoad) for outcome in outcomes.values()):
        return None
    refused = [_sentence(EXTRA_ENV, name, *outcome) for outcome in outcomes.values() if isinstance(outcome, Refused)]
    if refused:
        return " ".join(dict.fromkeys(refused))
    without_effect = [kind for kind, outcome in outcomes.items() if outcome == IGNORED]
    if not without_effect:
        return ()
    words = PHASE_WORDS[without_effect[0][1]] if len(without_effect) == 1 else ""
    return (PLAN_NOTICE.format(channel=EXTRA_ENV, names=name + words),)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("start", STARTS)
def test_a_literal_has_the_outcome_of_the_table_where_a_plan_is_made(tmp_path, monkeypatch, start, model):
    plan = _kind(tmp_path, monkeypatch, STARTS[start][0], model)[0]
    assert plan.options.workload_kinds == ("prefill", "decode")
    pairs = dict.fromkeys((line.name, line.value) for line in TABLE if model in line.models)
    assert len(pairs) > 150 and {name for name, _value in pairs} == set(NAMES)

    # One sentence for each pair whose outcome is another than the table says, with both.
    wrong, loaded = [], 0
    for name, value in pairs:
        expected = _where_a_plan_is_made(name, value, start, model)
        if expected is None:
            loaded += 1
            continue
        try:
            found = selfbench_host.check_plan_entries(
                BACKEND,
                options=plan.options,
                capability=plan.capability,
                generator_overrides=_with_environment((name, value)),
                environ={},
                smoke=start == "smoke",
            )
        except ValueError as refused:
            found = str(refused)
        if found != expected:
            wrong.append(f"{name}={value!r}: found {found!r}, the table says {expected!r}")

    assert not wrong, "\n".join(wrong)
    # The words of a state switch that the collector loads for no backend are left to the test below.
    assert loaded == 8


@pytest.mark.parametrize("name", STATE)
def test_a_state_switch_that_is_none_of_its_words_is_refused_with_the_text_of_the_collector(tmp_path, name):
    # The collector loads a state switch for a plan of every backend as a literal of its six words, and its
    # text stands before the rule of the entry.
    for word in ("auto", "yes", " on ", ""):
        with pytest.raises(ValueError, match=f"^{name} must be a literal on/off, 1/0 or true/false string$"):
            _planned(tmp_path, _with_environment((name, word)))


UNDER_TWO_CONTEXT_SAMPLES = Refused(
    "sample caps: decode_max_kv_read_token_samples must be >= 2", "Give a whole number of at least 2, or remove it"
)
SEED_WITH_A_CONTROL_CHARACTER = Refused(
    "collection control DYN_BENCH_CONTENT_SEED requires one literal string value",
    "Give a seed without a control character",
)
NO_CONTENT_WORD = Refused(
    "the launcher does not support its value (accepted: random, sharegpt_chain)",
    "Give one of the two words, or --fpm-content",
)


@pytest.mark.parametrize(
    ("start", "name", "value", "expected"),
    [
        # In a formal run the cap of the batch axis of a prefill grid is the cap of a prefill cell. With a
        # points file no cell uses it; with a smoke the collector's list sets it in a prefill cell.
        ("formal", "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES", "5", " (in a decode cell)"),
        ("points file", "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES", "5", ""),
        ("smoke", "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES", "5", ""),
        # A value that is no whole number is refused where a cell holds the entry to the rule of a cap: by the
        # prefill cell of a formal run, and by the decode cell of the two other starts.
        ("formal", "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES", "abc", NO_WHOLE_NUMBER),
        ("points file", "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES", "abc", NO_WHOLE_NUMBER),
        ("smoke", "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES", "abc", NO_WHOLE_NUMBER),
        # The collector's list of every prefill cell of a generated grid sets the cap of the new-token axis,
        # so only a decode cell reads the entry; with a points file every cell does.
        ("formal", "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES", "5", ""),
        ("smoke", "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES", "5", ""),
        ("points file", "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES", "5", ""),
        # A cap of the decode grid is the cap of a decode cell of a formal run alone.
        ("formal", "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES", "5", " (in a prefill cell)"),
        ("smoke", "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES", "5", ""),
        ("points file", "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES", "5", ""),
        # In a smoke its value is held to the rule of a cap by a prefill cell alone.
        ("smoke", "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES", "1", UNDER_TWO_CONTEXT_SAMPLES),
        # The two texts that hold the words of a check of the collector as their reason.
        ("formal", "DYN_BENCH_CONTENT_SEED", "a\tb", SEED_WITH_A_CONTROL_CHARACTER),
        ("formal", "DYN_BENCH_PREFILL_CONTENT", "sharegpt", NO_CONTENT_WORD),
        # What a start of every kind refuses, and what it takes.
        ("formal", "DYN_BENCH_POOL_TAG", "tag", NOT_SUPPORTED),
        ("smoke", "DYN_BENCHMARK_HYBRID_LIVE_STATE", "true", RECURRENT_STATE),
        ("points file", "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY", "64", _no_step("decode_batch_size_samples")),
        ("smoke", "DYN_FPM_WORKER_ID", "label-of-the-operator", None),
    ],
)
def test_a_literal_is_refused_or_named_by_the_plan_of_each_kind_of_start(
    tmp_path, capsys, start, name, value, expected
):
    options = _points_option(tmp_path) if start == "points file" else {}
    overrides = _with_environment((name, value))

    if isinstance(expected, Refused):
        text = _plan_refused(tmp_path, overrides, smoke=start == "smoke", **options)
        assert text == _sentence(EXTRA_ENV, name, *expected)
        assert _printed(capsys) == []
        return
    assert _planned(tmp_path, overrides, smoke=start == "smoke", **options).cells
    named = [] if expected is None else [PLAN_NOTICE.format(channel=EXTRA_ENV, names=name + expected)]
    assert _printed(capsys) == named


def test_a_smoke_run_of_a_points_file_is_refused_where_the_plan_is_made(tmp_path):
    # The options refuse the pair where the arguments are read; a caller of the planner gets the same text.
    with pytest.raises(ValueError, match="^--fpm-benchmark-points-file cannot be combined with --smoke$"):
        _planned(tmp_path, smoke=True, **_points_option(tmp_path))


def test_an_entry_of_a_backend_policy_is_refused_by_its_name_where_a_plan_is_asked_about_it(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)

    # The planner hands the backend the entries of the campaign: the backend policy of a cell is read with its
    # cell. An entry that is marked as one of a policy is refused by its name all the same, in both channels
    # and without the prefix of a cell.
    for name in NAMES:
        entries = [
            OperatorEntry(EXTRA_ENV, name, MARKER, policy=True),
            OperatorEntry(POD_SPEC, name, None, policy=True),
        ]
        with pytest.raises(ValueError) as refused:
            BACKEND.check_plan_entries(entries, options=plan.options, capability=plan.capability, smoke=False)
        assert str(refused.value) == " ".join(
            _sentence(f"{channel} of the backend policy", name, POLICY_REASON) for channel in (EXTRA_ENV, POD_SPEC)
        )


def test_a_plan_does_not_depend_on_the_smoke_of_its_start(tmp_path, capsys):
    with_entries = _with_environment(
        ("DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES", "5"), ("DYN_BENCH_CONTENT_SEED", "7"), ("DYN_BENCHMARK_MODE", "abc")
    )

    for overrides in (None, with_entries):
        formal = _planned(tmp_path, overrides)
        of_a_smoke = _planned(tmp_path, overrides, smoke=True)
        # The keyword of the planner has the default of a formal run.
        by_default = build_collection_plan(**_inputs(tmp_path, overrides))

        assert of_a_smoke.to_dict() == formal.to_dict() == by_default.to_dict()
        assert of_a_smoke.sha256 == formal.sha256 == by_default.sha256
    # What the two starts print of the entries differs: the cap has no effect in a prefill cell of a smoke.
    lines = _printed(capsys)
    assert len(lines) == 3 and lines[0] == lines[2] != lines[1]


@pytest.mark.parametrize("word", ["off", "0", "false"])
def test_an_off_word_for_a_cache_layout_that_needs_real_prefixes_gets_the_text_of_the_planner(tmp_path, word):
    name = "DYN_BENCH_PREFILL_REAL_SEED"
    overrides = _with_environment((name, word))
    # A FAKE model whose layers are of two kinds, which gets the runtime template of a cache layout that the
    # configuration cannot describe.
    layers = ["linear_attention", "full_attention"] * (MOE_CONFIG["num_hidden_layers"] // 2)
    folder = tmp_path / "two kinds of layers"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({**MOE_CONFIG, "layer_types": layers}))
    inputs = _moe_plan_inputs(folder, model_config_path=str(folder / "config.json"), generator_overrides=overrides)

    # The planner refuses the word for a plan of every backend before it asks a backend anything, with its own
    # text, which names the word.
    with pytest.raises(ValueError) as refused:
        build_collection_plan(**inputs)
    assert str(refused.value) == (
        f"{name}={word} is not allowed for this cache layout (layer_types linear_attention x2). "
        "Its cached prefill needs real prefix seeding. Remove the override."
    )

    # For a model of another template the word is left to the rule of the entry.
    assert _plan_refused(tmp_path, overrides, model=MOE) == _sentence(
        EXTRA_ENV,
        name,
        "the launcher stages real cached state only (accepted: on, 1, true)",
        "Remove it, or set it to on",
    )


# ---------------------------------------------------------------------------------------------------------------
# The keys of the command in the pod spec
# ---------------------------------------------------------------------------------------------------------------

# What a key of the command can hold in the deployment inputs. The key counts as given with each of them, the
# command that a vLLM cell takes included.
COMMAND_VALUES = {
    "a list": [MARKER, "--flag"],
    "an empty list": [],
    "a text": MARKER,
    "an empty text": "",
    "null": None,
    "zero": 0,
    "false": False,
    "a mapping": {MARKER: MARKER},
    "the command of Dynamo's vLLM worker": ["python3", "-m", "dynamo.vllm"],
}


def _pod_spec(value) -> dict:
    """Deployment inputs with the FAKE image and ``value`` as the pod spec of the worker."""
    return {"K8sConfig": {"k8s_image": FAKE_IMAGE, "worker_extra_pod_spec": value}}


def _with_container(**keys) -> dict:
    """Deployment inputs whose pod spec gives the main container of the worker ``keys``."""
    return _pod_spec({"mainContainer": keys})


def _of_the_command(*keys: str, policy: bool = False) -> str:
    """The sentences that refuse a plan or a cell for ``keys`` of the command in the pod spec, joined by a blank."""
    channel = f"{POD_COMMAND} of the backend policy" if policy else POD_COMMAND
    return " ".join(_sentence(channel, key, COMMAND_REASON, COMMAND_WAY) for key in keys)


@pytest.mark.parametrize("key", COMMAND_KEYS)
def test_a_plan_is_refused_for_a_key_of_the_command_whatever_the_key_holds(tmp_path, capsys, key):
    for form, value in COMMAND_VALUES.items():
        for options in ({}, SLURM):
            text = _plan_refused(tmp_path, _with_container(**{key: value}), **options)
            # One sentence, which stands once although the cells of both phases refuse the key, and which
            # holds nothing of what the key holds.
            assert text == _of_the_command(key), form
            assert MARKER not in text
    # A refused key is named in no line of a notice.
    assert _printed(capsys) == []


def test_the_keys_of_the_command_stand_behind_the_variables_of_the_pod_spec_and_before_the_shell(tmp_path, monkeypatch):
    # Everything that refuses a plan on Slurm at once: the pool tag in the environment of the collector, both
    # keys of the command and two variables in the pod spec, and an entry of K8sConfig.extra_env that is not
    # supported. The mapping of the main container holds the key command first and the variables last.
    monkeypatch.setenv("DYN_BENCH_POOL_TAG", MARKER)
    variables = [{"name": name, "value": MARKER} for name in ("DYN_FPM_WORKER_ID", "DYN_BENCH_CONTENT_SEED")]
    overrides = _with_container(command=[MARKER], args=[MARKER], env=variables)
    overrides["K8sConfig"]["extra_env"] = [{"name": "DYN_BENCH_GIANT_KV_REPEATS", "value": "3"}]

    text = _plan_refused(tmp_path, overrides, **SLURM)

    # One refusal with one sentence for each, joined by one blank: the variables of the pod spec in the order of
    # their list, the two keys in their own order, the shell, the entries.
    assert text == " ".join(
        [
            _sentence(POD_SPEC, "DYN_FPM_WORKER_ID", POD_SPEC_REASON, POD_SPEC_WAY),
            _sentence(POD_SPEC, "DYN_BENCH_CONTENT_SEED", POD_SPEC_REASON, POD_SPEC_WAY),
            _of_the_command("args", "command"),
            _of_the_shell("DYN_BENCH_POOL_TAG"),
            _sentence(EXTRA_ENV, "DYN_BENCH_GIANT_KV_REPEATS", *NOT_SUPPORTED),
        ]
    )
    assert MARKER not in text


def test_a_key_of_the_command_refuses_every_start_and_a_start_that_prints_its_plan_prints_none(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    checkpoints, artifacts = tmp_path / "checkpoints", tmp_path / "artifacts"
    checkpoints.mkdir()
    artifacts.mkdir()
    folders = ("--checkpoint-dir", str(checkpoints), "--fpm-artifact-root", str(artifacts))
    as_json = json.dumps({"mainContainer": {"args": [MARKER], "command": [MARKER]}})
    both = ("--generator-set", f"K8sConfig.worker_extra_pod_spec={as_json}")

    # A start that runs cells makes the plan first: a formal run, its resume, a smoke, and a smoke of one cell.
    for start in ((), ("--resume",), ("--smoke",), ("--smoke", "--limit", "1")):
        args, cases = _arguments(tmp_path, *folders, *both, *start)
        with pytest.raises(ValueError) as refused:
            entry.resolve_run_inputs(args, cases)
        assert str(refused.value) == _of_the_command(*COMMAND_KEYS)
    # Neither folder holds a file, so no archive of the deployment inputs holds what the keys held.
    assert list(checkpoints.iterdir()) == [] and list(artifacts.iterdir()) == []
    assert _files_that_hold(tmp_path, MARKER) == []

    # A start that prints its plan ends with the refusal as the error of its arguments, and prints no plan: for
    # a key that is typed by its dotted name, for one with nothing behind the equals sign, which is null, and
    # for the pod spec as JSON.
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "restored after the test")
    typed = {
        ("--generator-set", f'K8sConfig.worker_extra_pod_spec.mainContainer.args=["{MARKER}"]'): ("args",),
        ("--generator-set", "K8sConfig.worker_extra_pod_spec.mainContainer.command="): ("command",),
        both: COMMAND_KEYS,
    }
    for words, keys in typed.items():
        with pytest.raises(SystemExit) as stopped:
            cli.main(_cli_argv(tmp_path, *SGLANG_START, *words))
        captured = capsys.readouterr()
        assert stopped.value.code == 2
        assert captured.out == ""
        assert captured.err.endswith(f"error: {_of_the_command(*keys)}\n")
        assert MARKER not in captured.err
    # Every option that the sentence names is one of this parser.
    named = re.findall(r"--fpm-[a-z-]+", COMMAND_WAY)
    listed = cli._parser().format_usage()
    assert named and all(option in listed for option in named)


def test_the_readme_of_the_collector_holds_the_sentence_of_a_key_of_the_command_and_the_section_it_names():
    path = Path(sglang_backend.__file__).resolve().parents[1] / "README.md"
    readme = path.read_text()
    # The sentence names the README by its path in the repository and the section by its heading.
    (named,) = re.findall(r"which (\S+) gives under", COMMAND_WAY)
    assert path.as_posix().endswith(f"/{named}")
    (section,) = re.findall(r'under "([^"]+)"', COMMAND_WAY)
    assert f"\n### {section}\n" in readme
    # The README quotes the sentence whole, over the ends of its lines.
    assert f"`{_of_the_command('args')}`" in " ".join(readme.split())


@pytest.mark.parametrize("key", COMMAND_KEYS)
def test_a_key_of_the_command_refuses_a_cell_in_the_inputs_of_the_campaign_and_in_its_backend_policy(
    tmp_path, monkeypatch, key
):
    # The plan is made without the key, as one that is handed to the cell loop from elsewhere.
    plan = _plan(tmp_path, monkeypatch)

    for value in COMMAND_VALUES.values():
        policy = _policy(worker_extra_pod_spec={"mainContainer": {key: value}})
        for cell in plan.cells:
            of_the_campaign = _refused(plan, cell, _with_container(**{key: value}))
            assert of_the_campaign == _refusal(cell, _of_the_command(key))
            # The backend policy of a cell holds a deployment block of its own.
            of_the_policy = _refused(plan, dataclasses.replace(cell, backend_policy=policy), DEPLOYMENT)
            assert of_the_policy == _refusal(cell, _of_the_command(key, policy=True))
            assert MARKER not in of_the_campaign + of_the_policy


def test_the_keys_of_the_command_of_the_campaign_are_named_before_those_of_a_backend_policy(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    variable = [{"name": "DYN_BENCH_CONTENT_SEED", "value": MARKER}]
    # The inputs of the campaign and the policy of the cell hold both keys, the key command first, and a
    # variable in the pod spec. The policy holds the variable as an entry as well, and the campaign an entry
    # that is not supported.
    policy = _policy(
        extra_env=variable, worker_extra_pod_spec={"mainContainer": {"command": [MARKER], "env": variable, "args": []}}
    )
    overrides = _with_container(command=[MARKER], args=[], env=[{"name": "DYN_FPM_WORKER_ID", "value": MARKER}])
    overrides["K8sConfig"]["extra_env"] = [{"name": "DYN_BENCH_POOL_TAG", "value": MARKER}]

    text = _refused(plan, dataclasses.replace(cell, backend_policy=policy), overrides)

    # The pod spec and the backend policy first, the inputs of the campaign before the policy, and in each the
    # variables before the keys; then the entry of K8sConfig.extra_env. Each sentence stands once.
    assert text == _refusal(
        cell,
        _sentence(POD_SPEC, "DYN_FPM_WORKER_ID", POD_SPEC_REASON, POD_SPEC_WAY),
        _of_the_command("args", "command"),
        _sentence(f"{EXTRA_ENV} of the backend policy", "DYN_BENCH_CONTENT_SEED", POLICY_REASON),
        _sentence(f"{POD_SPEC} of the backend policy", "DYN_BENCH_CONTENT_SEED", POLICY_REASON),
        _of_the_command("args", "command", policy=True),
        _sentence(EXTRA_ENV, "DYN_BENCH_POOL_TAG", *NOT_SUPPORTED),
    )
    assert MARKER not in text

    # The planner hands the backend the entries of the campaign. An entry that is marked as one of a policy is
    # refused all the same, without the prefix of a cell.
    marked = [OperatorEntry(POD_COMMAND, key, None, policy=True) for key in COMMAND_KEYS]
    with pytest.raises(ValueError) as refused:
        BACKEND.check_plan_entries(marked, options=plan.options, capability=plan.capability, smoke=False)
    assert str(refused.value) == _of_the_command("args", "command", policy=True)


def test_the_host_hands_a_backend_the_keys_of_the_command_by_their_names_alone(tmp_path):
    assert (selfbench_api.CHANNEL_POD_COMMAND, selfbench_api.POD_COMMAND_KEYS) == (POD_COMMAND, COMMAND_KEYS)
    plan = _planned(tmp_path)
    handed = []

    class Recording:
        def check_plan_entries(self, entries, **_keywords):
            handed.append(list(entries))
            return ()

    # The key command stands first in the mapping and holds null.
    overrides = _with_container(command=None, args=[MARKER], env=[{"name": "DYN_FPM_GC_POLICY", "value": MARKER}])
    overrides["K8sConfig"]["extra_env"] = [{"name": "DYN_BENCH_CONTENT_SEED", "value": "7"}]

    selfbench_host.check_plan_entries(
        Recording(),
        options=plan.options,
        capability=plan.capability,
        generator_overrides=overrides,
        environ={},
        smoke=False,
    )

    # The variables first, then one entry for each key in the order of the two keys, without what the key holds.
    assert handed == [
        [
            OperatorEntry(EXTRA_ENV, "DYN_BENCH_CONTENT_SEED", "7"),
            OperatorEntry(POD_SPEC, "DYN_FPM_GC_POLICY", None),
            OperatorEntry(POD_COMMAND, "args", None),
            OperatorEntry(POD_COMMAND, "command", None),
        ]
    ]
    assert MARKER not in repr(handed)
    # The entries of a backend policy are the same, each marked as one of a policy.
    assert selfbench_host._entries_of(overrides, policy=True) == [item._replace(policy=True) for item in handed[0]]


# Deployment inputs that hold no key of the command in the main container of the worker.
NO_KEY_OF_THE_COMMAND = {
    "other keys of the container and a node selector": _pod_spec(
        {
            "nodeSelector": {"pool": "a"},
            "mainContainer": {
                "resources": {"requests": {"memory": "8Gi"}},
                "workingDir": MARKER,
                "image": FAKE_IMAGE,
                "securityContext": {"runAsUser": 0},
                "volumeMounts": [{"name": MARKER, "mountPath": "/data"}],
            },
        }
    ),
    "the two words beside the main container": _pod_spec({"args": [MARKER], "command": [MARKER]}),
    "a probe and a hook with a command of their own": _with_container(
        livenessProbe={"exec": {"command": [MARKER]}}, lifecycle={"preStop": {"exec": {"command": [MARKER]}}}
    ),
    "the two words in other letters": _with_container(Args=[MARKER], COMMAND=[MARKER]),
    "variables under the two words": {
        "K8sConfig": {
            "k8s_image": FAKE_IMAGE,
            "extra_env": [{"name": "args", "value": MARKER}, {"name": "command", "value": MARKER}],
            "worker_extra_pod_spec": {"mainContainer": {"env": [{"name": "args", "value": MARKER}]}},
        }
    },
    "a main container that is a text": _pod_spec({"mainContainer": "args command"}),
    "a main container that is a list": _pod_spec({"mainContainer": ["args", "command"]}),
    "a pod spec that is a text": _pod_spec("args"),
}


@pytest.mark.parametrize("inputs", NO_KEY_OF_THE_COMMAND)
def test_what_is_no_key_of_the_command_of_the_main_container_refuses_nothing(tmp_path, monkeypatch, capsys, inputs):
    overrides = NO_KEY_OF_THE_COMMAND[inputs]

    assert selfbench_host._entries_of(overrides) == []
    # The plan is made of these inputs and nothing is printed.
    assert _planned(tmp_path, overrides).cells
    assert _printed(capsys) == []
    # A cell hands the backend no entry, and the inputs are handed on as they were given.
    plan = _plan(tmp_path, monkeypatch)
    for cell in plan.cells:
        entries, watched = _read(plan, cell, overrides)
        assert watched.handed == [[]]
        assert entries == selfbench_host.OperatorEntries(request_values={}, generator_overrides=overrides)
        assert entries.generator_overrides is overrides


# ---------------------------------------------------------------------------------------------------------------
# The retired names that the pod of a cell held
# ---------------------------------------------------------------------------------------------------------------

# A public control that ``run.sh`` of a cell exports, a private entry that the cell folder holds in no file, and a
# name that no input of a plan gives.
PORT, PRIVATE, FROM_ELSEWHERE = "DYN_FORWARDPASS_METRIC_PORT", "DYN_BENCHMARK_MODE", "DYN_BENCHMARK_TIMEOUT"


def test_a_name_counts_as_given_by_the_script_of_a_cell_where_a_line_assigns_it():
    assigned = selfbench_host._assigned_names
    name, other = "DYN_BENCH_POOL_TAG", "DYN_BENCHMARK_MODE"

    for line in (
        f"export {name}=tag",
        f"{name}=tag",
        f"  export   {name}=",
        f"\t{name}='a b'",
        f"first\nexport {name}=tag\nlast",
    ):
        assert assigned(line) == {name}
    for line in (
        "",
        f"# export {name}=tag",
        f"echo {name}=tag",
        f"export X_{name}=tag",
        f"export {name}_MORE=tag",
        f"export {name}",
        f"unset {name}",
        f'if [ -z "${{{name}:-}}" ]; then',
    ):
        assert assigned(line) == set()
    assert assigned(f"export {name}=1\n{other}=2\nexport OTHER=3") == {name, other}
    # A name that begins with another retired name is not that name.
    assert assigned("export DYN_BENCH_KV_WARMUP_DATASET=/data/f.json") == {"DYN_BENCH_KV_WARMUP_DATASET"}


def test_the_summary_of_the_environment_names_what_reached_the_pods_from_outside_the_inputs_of_the_plan(
    tmp_path, monkeypatch
):
    overrides = _with_environment((PORT, "9123"), (PRIVATE, "abc"))
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode")
    folder = tmp_path / "cell"
    _render(plan, cell, folder, overrides, worker_environment={})
    # ``run.sh`` of the cell exports the port, which is a public control, and holds neither other name.
    script = (folder / "run.sh").read_text()
    assert f"export {PORT}=9123" in script.splitlines()
    assert PRIVATE not in script and FROM_ELSEWHERE not in script
    request = json.loads((folder / "request.json").read_text())
    named = contract.result_paths(request["run"]["output_path"], cell.topology.dp)
    (rank_file,) = (PurePosixPath(path).name for path in named["rank_paths"])
    raw = folder / "raw"

    def reports(pod: str, held, name: str = rank_file) -> None:
        (raw / pod).mkdir(parents=True, exist_ok=True)
        (raw / pod / name).write_text(json.dumps({"environment": {"retired_set": held}}))

    def summary(inputs: Any = overrides) -> dict:
        return selfbench_host.environment_summary(cell, raw, inputs)

    # Without a collected pod nothing is named.
    assert summary() == {}
    # A pod that held the three names. The script gives it the port and the inputs hold an entry under the
    # private name, so the third alone is named.
    reports("pod-0", [PORT, FROM_ELSEWHERE, PRIVATE])
    assert summary() == {"retired_names_reported": [FROM_ELSEWHERE]}
    # The entry of the inputs is what leaves the private name out: beside inputs that hold no entry under it,
    # or no list of entries, the name is named too, sorted. A reference under the name leaves it out as well.
    for inputs in (_with_environment((PORT, "9123")), DEPLOYMENT, {}, None, {"K8sConfig": {"extra_env": PRIVATE}}):
        assert summary(inputs) == {"retired_names_reported": [PRIVATE, FROM_ELSEWHERE]}
    by_reference = {"K8sConfig": {"extra_env": [_reference(PRIVATE, "abc")]}}
    assert summary(by_reference) == {"retired_names_reported": [FROM_ELSEWHERE]}
    # The names of every pod folder are named, each once.
    reports("pod-1", [FROM_ELSEWHERE, "DYN_BENCH_POOL_TAG"])
    assert summary() == {"retired_names_reported": [FROM_ELSEWHERE, "DYN_BENCH_POOL_TAG"]}
    # Only a retired name is taken from a file: no other text, and nothing that is no text.
    reports("pod-1", [FROM_ELSEWHERE, "SGLANG_PRIVATE_SETTING", MARKER, 7, None, [PORT]])
    assert summary() == {"retired_names_reported": [FROM_ELSEWHERE]}
    # Neither the merged file nor a file of another name is opened.
    (raw / "pod-1" / rank_file).unlink()
    reports("pod-1", ["DYN_BENCH_POOL_TAG"], PurePosixPath(named["merged_path"]).name)
    reports("pod-1", ["DYN_BENCH_POOL_TAG"], "benchmark_x.json")
    assert summary() == {"retired_names_reported": [FROM_ELSEWHERE]}
    # A pod that held the port and the private name alone leaves no name, and the summary has no key.
    reports("pod-0", [PORT, PRIVATE])
    assert summary() == {}
    # A rank file without the block, or with one of another shape, names nothing: a block that is a list, empty
    # or not, and a set of names that is a text or a mapping. The refresh of a passed cell reads the summary
    # before it holds the files of the cell to the contract (runner.py), so a file of any shape reaches it.
    for document in (
        {},
        {"environment": []},
        {"environment": [FROM_ELSEWHERE]},
        {"environment": {"retired_set": FROM_ELSEWHERE}},
        {"environment": {"retired_set": {FROM_ELSEWHERE: 1}}},
    ):
        (raw / "pod-0" / rank_file).write_text(json.dumps(document))
        assert summary() == {}
    # A cell folder without its script or without its request file gives no summary.
    reports("pod-0", [FROM_ELSEWHERE])
    assert summary() == {"retired_names_reported": [FROM_ELSEWHERE]}
    for name in ("run.sh", "request.json"):
        kept = (folder / name).read_text()
        (folder / name).unlink()
        assert summary() == {}
        (folder / name).write_text(kept)
    assert summary() == {"retired_names_reported": [FROM_ELSEWHERE]}


def test_the_summary_of_the_environment_names_what_every_rank_of_a_pod_held(tmp_path, monkeypatch):
    plan = _dep_plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode", "dep")
    folder = tmp_path / "cell"
    _render(plan, cell, folder, DEPLOYMENT, worker_environment={})
    request = json.loads((folder / "request.json").read_text())
    # A cell of two ranks: its pod leaves one rank file for each.
    named = contract.result_paths(request["run"]["output_path"], cell.topology.dp)
    first, second = (PurePosixPath(path).name for path in named["rank_paths"])
    pod = folder / "raw" / "pod-0"
    pod.mkdir(parents=True)

    # Each rank file names a variable that the other one does not. The summary names both.
    (pod / first).write_text(json.dumps({"environment": {"retired_set": [FROM_ELSEWHERE]}}))
    (pod / second).write_text(json.dumps({"environment": {"retired_set": [PRIVATE]}}))

    assert selfbench_host.environment_summary(cell, folder / "raw", DEPLOYMENT) == {
        "retired_names_reported": [PRIVATE, FROM_ELSEWHERE]
    }


def _reporting_pods(monkeypatch) -> list[str]:
    """Let every rank result of the cluster double name retired variables that its pod held, each with the entry
    of the diagnostics that a result holds for it. Returns the list of those names, which a test fills."""
    names: list[str] = []
    build = artifact.build_rank_artifact

    def reporting(**keywords):
        held = sorted(names)
        keywords["environment"] = {**keywords["environment"], "retired_set": held}
        keywords["diagnostics"] = [*keywords["diagnostics"], *map(contract.retired_name_diagnostic, held)]
        return build(**keywords)

    monkeypatch.setattr(artifact, "build_rank_artifact", reporting)
    return names


def _held(caplog) -> list[str]:
    return [message for message in caplog.messages if ": the pod held " in message]


def test_the_record_of_a_passed_cell_names_what_its_pod_held_and_the_log_says_it_once(tmp_path, monkeypatch, caplog):
    label = "DYN_FPM_WORKER_ID"
    overrides = _with_environment((PORT, "9123"), (PRIVATE, MARKER), (label, "label-1"))
    plan = _planned(tmp_path, overrides, fpm_max_gpus=1)
    assert [cell.workload_kind for cell in plan.cells] == ["prefill", "decode"]
    reported = _reporting_pods(monkeypatch)
    reported[:] = [PORT, PRIVATE, label, FROM_ELSEWHERE, "DYN_BENCH_POOL_TAG"]
    # Every logger is heard, at every level, in the run and in its resume.
    caplog.set_level(logging.DEBUG)

    errors, records, pods = _campaign(monkeypatch, tmp_path, plan, overrides)

    # The pod of each cell held the five names. ``run.sh`` of the cell gives it the port, and the inputs hold an
    # entry under the private name and one under the label, which the request of the cell takes and the cell
    # folder does not hand on. So the record of the cell names the two others, and one line of the log says so
    # at warning level.
    assert errors == []
    assert [pod.cell for pod in pods] == list(plan.cells)
    left = [FROM_ELSEWHERE, "DYN_BENCH_POOL_TAG"]
    for cell in plan.cells:
        assert records[cell.cell_id]["status"] == "passed"
        assert records[cell.cell_id]["retired_names_reported"] == left
    assert _held(caplog) == [
        f"cell {cell.cell_id}: the pod held {FROM_ELSEWHERE}, DYN_BENCH_POOL_TAG, which no cell of the backend "
        "sglang reads"
        for cell in plan.cells
    ]
    lines = [record for record in caplog.records if ": the pod held " in record.getMessage()]
    assert {(record.name, record.levelno) for record in lines} == {(runner.logger.name, logging.WARNING)}
    # The value of the private entry is in no line of the log.
    assert MARKER not in caplog.text

    # A resume reads the record of a passed cell from its files again: a record that lost the key gains it,
    # no pod is started, and the log does not say it again.
    _forget(tmp_path, "retired_names_reported")
    caplog.clear()
    errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True)
    assert (errors, started) == ([], [])
    for cell in plan.cells:
        assert records[cell.cell_id]["retired_names_reported"] == left
    assert _held(caplog) == [] and _skipped(caplog) == []
    assert MARKER not in caplog.text

    # The rows of a campaign whose records hold the key are published.
    database = tmp_path / "systems"
    assert not database.exists()
    errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True, publish=True)
    assert (errors, started) == ([], [])
    for cell in plan.cells:
        assert records[cell.cell_id]["retired_names_reported"] == left
    assert any(path.is_file() for path in database.rglob("*"))


def test_the_record_of_a_passed_cell_is_the_same_for_the_inputs_as_written_and_for_their_archive(tmp_path, monkeypatch):
    overrides = _with_environment((PORT, "9123"))
    plan = _planned(tmp_path, overrides, fpm_max_gpus=1)
    reported = _reporting_pods(monkeypatch)
    # The two switches that the archive of the inputs holds an entry for whether or not one was written
    # (config.py ``with_kv_warmup_defaults``), and a name from elsewhere.
    reported[:] = [PORT, FROM_ELSEWHERE, *config.FPM_KV_WARMUP_DEFAULTS]

    errors, records, _pods = _campaign(monkeypatch, tmp_path, plan, overrides)

    assert errors == []
    left = {cell.cell_id: records[cell.cell_id]["retired_names_reported"] for cell in plan.cells}
    assert set(map(tuple, left.values())) == {(FROM_ELSEWHERE,)}
    # A resume with the archive that the run left in its folder reads the same record from the files of the cell.
    (archive,) = tmp_path.rglob("generator-overrides.json")
    errors, records, started = _campaign(monkeypatch, tmp_path, plan, json.loads(archive.read_text()), resume=True)
    assert (errors, started) == ([], [])
    assert {cell.cell_id: records[cell.cell_id]["retired_names_reported"] for cell in plan.cells} == left


def test_the_record_of_a_cell_whose_pod_held_nothing_beyond_its_script_has_no_key(tmp_path, monkeypatch, caplog):
    overrides = _with_environment((PORT, "9123"))
    plan = _planned(tmp_path, overrides, fpm_max_gpus=1)
    reported = _reporting_pods(monkeypatch)
    caplog.set_level(logging.DEBUG)

    # A pod that held no retired name, and one that held the port its own script exports.
    for root, held in (("nothing", []), ("the port", [PORT])):
        (tmp_path / root).mkdir()
        reported[:] = held
        errors, records, _pods = _campaign(monkeypatch, tmp_path / root, plan, overrides)
        assert errors == []
        for cell in plan.cells:
            assert records[cell.cell_id]["status"] == "passed"
            assert "retired_names_reported" not in records[cell.cell_id]
    assert _held(caplog) == []


def test_a_backend_that_leaves_an_entry_undecided_whose_value_it_was_handed_is_refused(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    overrides = _with_references(monkeypatch, ("DYN_BENCH_CONTENT_SEED", MARKER), ("DYN_FPM_WORKER_ID", MARKER))

    class Undecided(_Watched):
        """A backend that decides no entry of ``K8sConfig.extra_env``, whatever it is handed."""

        def read_cell_entries(self, entries, *, plan, cell, collector_fields):
            self.handed.append(list(entries))
            return EntryReading({}, frozenset(), frozenset(), frozenset(entry.name for entry in entries))

    backend = Undecided()
    with pytest.raises(ValueError) as refused:
        selfbench_host.operator_entries(backend, plan, cell, overrides)

    # The backend was handed the entries without a value and then with the values of the caller. The host
    # derives nothing of the cell from a reading that still leaves an entry open, and names the entries.
    assert [[entry.value for entry in handed] for handed in backend.handed] == [[None, None], [MARKER, MARKER]]
    assert str(refused.value) == (
        f"cell {cell.cell_id}: the backend sglang left DYN_BENCH_CONTENT_SEED, DYN_FPM_WORKER_ID of "
        "K8sConfig.extra_env undecided, although it was handed their values"
    )


@pytest.mark.parametrize("name", sorted(STATE))
def test_a_backend_that_reports_a_warm_up_name_as_without_an_effect_is_refused(tmp_path, monkeypatch, name):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode")
    overrides = _with_environment((name, "on"), ("DYN_BENCH_KV_WARMUP_SHA256", ""))

    class Ignoring(_Watched):
        """A backend for which no entry of ``K8sConfig.extra_env`` has an effect."""

        def read_cell_entries(self, entries, *, plan, cell, collector_fields):
            self.handed.append(list(entries))
            return EntryReading({}, frozenset(), frozenset(entry.name for entry in entries), frozenset())

    # SGLang takes the entry: its value is the state the request asks for.
    taken, _watched = _read(plan, cell, overrides)
    assert taken.request_values == {STATE[name]: "real"}

    backend = Ignoring()
    with pytest.raises(ValueError) as refused:
        selfbench_host.operator_entries(backend, plan, cell, overrides)

    # The render of a cell sends neither warm-up name to the pod, so the host derives nothing of the cell from
    # such a reading. An entry under another name may be without an effect.
    assert len(backend.handed) == 1
    assert str(refused.value) == (
        f"cell {cell.cell_id}: the backend sglang reported {name} of K8sConfig.extra_env as without an effect, "
        "and the pod of a cell is sent neither warm-up name: a backend takes an entry under one or refuses the "
        "cell for it"
    )


@pytest.mark.parametrize("name", sorted(STATE))
def test_a_warm_up_name_reported_as_without_an_effect_once_the_values_are_handed_is_refused(
    tmp_path, monkeypatch, name
):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode")
    overrides = _with_references(monkeypatch, ("DYN_BENCH_CONTENT_SEED", MARKER))
    overrides["K8sConfig"]["extra_env"].append({"name": name, "value": "on"})

    class IgnoringOnceHandedTheValues(_Watched):
        """A backend that decides no entry while one holds no value, and then reports each as without an effect."""

        def read_cell_entries(self, entries, *, plan, cell, collector_fields):
            self.handed.append(list(entries))
            names = frozenset(entry.name for entry in entries)
            if any(entry.value is None for entry in entries):
                return EntryReading({}, frozenset(), frozenset(), names)
            return EntryReading({}, frozenset(), names, frozenset())

    backend = IgnoringOnceHandedTheValues()
    with pytest.raises(ValueError) as refused:
        selfbench_host.operator_entries(backend, plan, cell, overrides)

    # The reading that held every value named the warm-up entry as without an effect: it is refused as the
    # first reading is.
    assert [[entry.value for entry in handed] for handed in backend.handed] == [[None, "on"], [MARKER, "on"]]
    assert str(refused.value) == (
        f"cell {cell.cell_id}: the backend sglang reported {name} of K8sConfig.extra_env as without an effect, "
        "and the pod of a cell is sent neither warm-up name: a backend takes an entry under one or refuses the "
        "cell for it"
    )


# ---------------------------------------------------------------------------------------------------------------
# A cell of a backend outside the registry
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("executor", ["kubernetes", "slurm"])
def test_a_vllm_plan_does_not_reach_the_rule(tmp_path, monkeypatch, capsys, executor):
    def unreachable(*_arguments, **_keywords):
        raise AssertionError("a plan or a cell of a backend outside the registry reached the rule on the entries")

    for member in ("check_plan_entries", "read_cell_entries"):
        monkeypatch.setattr(type(BACKEND), member, unreachable)
    for function in ("check_plan_entries", "operator_entries", "environment_summary"):
        monkeypatch.setattr(selfbench_host, function, unreachable)
    slurm = {"fpm_executor": "slurm", "fpm_slurm_container_image": "example/vllm:test"} if executor == "slurm" else {}
    # A cap, a step of an axis, the seed and the pool tag in K8sConfig.extra_env, and a cap in the pod spec.
    private = {"DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES": "5", "DYN_BENCHMARK_PREFILL_GRANULARITY": "64"}
    public = {"DYN_BENCH_CONTENT_SEED": "7", "DYN_BENCH_POOL_TAG": "tag"}
    overrides = _with_environment(*private.items(), *public.items())
    overrides["K8sConfig"]["worker_extra_pod_spec"] = {
        "mainContainer": {"env": [{"name": "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES", "value": "9"}]}
    }

    def planned(**keywords):
        inputs = _plan_inputs(
            tmp_path, backend="vllm", options=_options(fpm_max_gpus=1, **slurm), generator_overrides=overrides
        )
        return build_collection_plan(**inputs, **keywords)

    without_the_names = planned()
    # Every retired name in the environment of the collector, which a cell on Slurm inherits.
    for name in NAMES:
        monkeypatch.setenv(name, MARKER)
    plan, of_a_smoke = planned(), planned(smoke=True)

    # The plan is made of these inputs, it is the plan that is made without the names, the smoke of the start
    # changes nothing of it, and nothing is printed.
    assert plan.to_dict() == of_a_smoke.to_dict() == without_the_names.to_dict()
    assert plan.sha256 == of_a_smoke.sha256 == without_the_names.sha256
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")
    cell = plan.cells[0]
    environment = {}
    (tmp_path / "cell").mkdir()

    runner._render_cell(plan, cell, tmp_path / "cell", overrides, worker_environment=environment)

    # Every entry reaches the pod as it is given: the private ones through the environment that the runner is
    # handed, the public controls and the entry of the pod spec as exports of run.sh.
    assert environment == private
    script = (tmp_path / "cell" / "run.sh").read_text().splitlines()
    for name, value in {**public, "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES": "9"}.items():
        assert f"export {name}={value}" in script
    # The two names that the collector refuses for a cell of every backend are refused with its own words.
    for name, text in (
        ("DYN_FPM_BENCHMARK_OUTPUT_PATH", "conflicting FPM environment value for DYN_FPM_BENCHMARK_OUTPUT_PATH"),
        ("DYN_BENCHMARK_POWER_WINDOW_S", "the power window must be supplied through --fpm-measure-power"),
    ):
        (tmp_path / name).mkdir()
        with pytest.raises(ValueError, match=f"^{re.escape(text)}$"):
            runner._render_cell(plan, cell, tmp_path / name, _with_environment((name, "5")))
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


@pytest.mark.parametrize("executor", ["kubernetes", "slurm"])
def test_a_vllm_plan_with_the_keys_of_the_command_is_the_plan_that_is_made_without_the_rule(
    tmp_path, monkeypatch, capsys, executor
):
    slurm = {"fpm_executor": "slurm", "fpm_slurm_container_image": "example/vllm:test"} if executor == "slurm" else {}
    # The command of Dynamo's vLLM worker and an argument list of the operator's own.
    operator = ["--model", MODEL, "--served-model-name", MODEL, "--trust-remote-code"]
    overrides = _with_container(command=["python3", "-m", "dynamo.vllm"], args=operator)

    def planned(deployment=overrides, **keywords):
        inputs = _plan_inputs(
            tmp_path, backend="vllm", options=_options(fpm_max_gpus=1, **slurm), generator_overrides=deployment
        )
        return build_collection_plan(**inputs, **keywords)

    with_the_rule = planned()

    def unreachable(*_arguments, **_keywords):
        raise AssertionError("a plan or a cell of a backend outside the registry reached the rule on the entries")

    for member in ("check_plan_entries", "read_cell_entries"):
        monkeypatch.setattr(type(BACKEND), member, unreachable)
    for function in ("_entries_of", "check_plan_entries", "operator_entries"):
        monkeypatch.setattr(selfbench_host, function, unreachable)
    monkeypatch.setattr(sglang_backend, "_read_entries", unreachable)
    without_it, of_a_smoke = planned(), planned(smoke=True)

    # The plan is made of these inputs, it is the plan that is made where nothing of the rule can be reached,
    # and nothing is printed. The keys are deployment inputs, which the hash of a plan covers: the plan without
    # them has the same cells and another hash.
    assert with_the_rule.to_dict() == without_it.to_dict() == of_a_smoke.to_dict()
    assert with_the_rule.sha256 == without_it.sha256 == of_a_smoke.sha256
    without_the_keys = planned(DEPLOYMENT)
    assert [cell.cell_id for cell in without_the_keys.cells] == [cell.cell_id for cell in with_the_rule.cells]
    assert without_the_keys.sha256 != with_the_rule.sha256
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")
    cell = with_the_rule.cells[0]
    (tmp_path / "cell").mkdir()

    runner._render_cell(with_the_rule, cell, tmp_path / "cell", overrides)

    # The cell takes the command and the argument list of the pod spec: the operator's list stands in the place
    # of the Generator's own, in front of the collector's.
    script = (tmp_path / "cell" / "run.sh").read_text().splitlines()
    (command,) = [line for line in script if line.startswith("engine_command=")]
    assert command.startswith("engine_command=(python3 -m dynamo.vllm " + " ".join(operator) + " ")
    assert "--tensor-parallel-size" not in command
