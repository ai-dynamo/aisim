# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a variable of an operator under a name that a request replaces is for a vLLM plan and for one vLLM cell.

The launcher in the pod reads none of the 37 names. The vLLM backend says what each one is
(``vllm_backend._OPERATOR_ENTRIES``, applied by ``selfbench_entries.py``): its value goes into the request, the plan is
refused for it, or it has no effect and is named to the operator. What a name is expected to be is typed in here.

The plans are those of ``test_fpm_vllm_backend.py``: made by the real planner from FAKE models. No vLLM, no GPU and no
pod is involved, and no dataset is fetched: an address is text here.
"""

from __future__ import annotations

import copy
import re
from typing import Any

import pytest
from collector.fpm_forward import planner, selfbench_host, vllm_backend
from collector.fpm_forward.config import PREFILL_CONTENT_ENV, archive_generator_overrides
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.selfbench_api import CHANNEL_COLLECTOR, CHANNEL_EXTRA_ENV, OperatorEntry

from .test_fpm_vllm_backend import (
    BACKEND,
    DEPLOYMENT,
    POINTS,
    RUNTIME_GRAPHS,
    UNKNOWN_CONFIG,
    _cell,
    _derive,
    _hermetic_plans,  # noqa: F401  (the fixture that every plan here needs)
    _moe_plan,
    _options,
    _plan,
    _points_plan,
)

pytestmark = pytest.mark.unit

NAMES = contract.RETIRED_ENV_NAMES
WARM_UP = "DYN_BENCH_KV_WARMUP"
REAL_SEED = "DYN_BENCH_PREFILL_REAL_SEED"
CONTENT = PREFILL_CONTENT_ENV
REPEATS = "DYN_BENCH_GIANT_KV_REPEATS"
GC_POLICY = "DYN_FPM_GC_POLICY"
DATASET = ("DYN_BENCH_KV_WARMUP_DATASET", "DYN_BENCH_KV_WARMUP_SHA256", "DYN_BENCH_KV_WARMUP_CACHE_DIR")
CAPS = {
    "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES": "prefill_new_token_samples",
    "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES": "prefill_cached_token_samples",
    "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES": "prefill_batch_size_samples",
    "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES": "decode_context_token_samples",
    "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES": "decode_batch_size_samples",
    "DYN_BENCHMARK_MAX_BATCH_SIZE": "decode_max_batch_size",
}
# The value of an entry that stands in no text of a refusal.
MARKER = "zq7marker"


def _with(*entries: tuple[str, str]) -> dict:
    """The deployment inputs with entries of ``K8sConfig.extra_env``."""
    overrides = copy.deepcopy(DEPLOYMENT)
    overrides["K8sConfig"]["extra_env"] = [{"name": name, "value": value} for name, value in entries]
    return overrides


def _read(plan, cell, *entries: tuple[str, str], smoke: bool = False) -> dict[str, Any]:
    """What the entries give the request of ``cell``, by request field."""
    return dict(selfbench_host.operator_entries(BACKEND, plan, cell, _with(*entries), smoke=smoke).request_values)


def _check(options, *entries: tuple[str, str], plan=None, smoke: bool = False) -> tuple[str, ...]:
    """The lines of the plan check for the entries, which are read as the planner reads them."""
    return selfbench_host.check_plan_entries(
        BACKEND,
        options=options,
        capability=plan.capability,
        generator_overrides=_with(*entries),
        environ={},
        smoke=smoke,
    )


@pytest.fixture
def dense(tmp_path):
    return _plan(tmp_path, options=_options(**RUNTIME_GRAPHS))


@pytest.fixture
def moe(tmp_path):
    return _moe_plan(tmp_path)


# ---------------------------------------------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------------------------------------------

TAKEN = {
    *CAPS,
    "DYN_BENCH_CONTENT_SEED",
    CONTENT,
    REAL_SEED,
    WARM_UP,
    *DATASET,
    REPEATS,
    GC_POLICY,
    "DYN_FPM_WORKER_ID",
}
WITHOUT_EFFECT = {
    "DYN_BENCHMARK_MODE",
    "DYN_BENCHMARK_WARMUP_ITERATIONS",
    "DYN_BENCHMARK_OUTPUT_PATH",
    "DYN_BENCHMARK_TIMEOUT",
    "DYN_BENCHMARK_TIMING_SOURCE",
    "DYN_FORWARDPASS_METRIC_PORT",
}
# A name that refuses the plan, with a value that asks for something, and the two parts of the sentence.
REFUSED = {
    "DYN_BENCHMARK_POINTS_FILE": (
        "/points.json",
        "the points of a file are part of the plan. Remove it, and give the file by --fpm-benchmark-points-file.",
    ),
    **{
        name: (
            "128",
            f"it is not supported: a vLLM cell is given the number of samples of an axis ({cap}) and not its step. "
            "Remove it.",
        )
        for name, cap in (
            ("DYN_BENCHMARK_PREFILL_GRANULARITY", "prefill_new_token_samples"),
            ("DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY", "prefill_cached_token_samples"),
            ("DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY", "prefill_batch_size_samples"),
            ("DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY", "decode_context_token_samples"),
            ("DYN_BENCHMARK_DECODE_BATCH_GRANULARITY", "decode_batch_size_samples"),
        )
    },
    **dict.fromkeys(
        ("DYN_BENCHMARK_COLLECT_IMBALANCED", "DYN_FPM_BENCH_COLLECT_IMBALANCED"),
        (
            "1",
            "it is not supported: the tokens of a point are split evenly over its requests. Remove it, or set it to 0.",
        ),
    ),
    "DYN_BENCHMARK_RANDOMIZE_KDA_STATE": (
        "true",
        "it is not supported: no table takes rows whose recurrent state was filled at random. Remove it, or set it to "
        "0.",
    ),
    "DYN_BENCHMARK_HYBRID_LIVE_STATE": (
        "on",
        "it is not supported: the collector plans no cell with this way to prepare a recurrent state. Remove it, or "
        "set it to 0.",
    ),
    "DYN_FPM_BENCHMARK_OUTPUT_PATH": (
        "/elsewhere/benchmark.json",
        "conflicting FPM environment value for DYN_FPM_BENCHMARK_OUTPUT_PATH. Remove it; the collector names the "
        "result file of a cell.",
    ),
    "DYN_BENCHMARK_POWER_WINDOW_S": (
        "2.0",
        "the power window must be supplied through --fpm-measure-power. Remove it; --fpm-measure-power of the plan "
        "decides whether a cell measures power.",
    ),
    "DYN_BENCH_POOL_TAG": ("tag", "it is not supported. Remove it."),
    "DYN_BENCH_GIANT_KV_THRESHOLD": (
        "1000",
        "the setting is an engine option of the launcher. Remove it, and give --fpm-engine-option "
        "repeat_threshold_tokens.",
    ),
    "DYN_FPM_GC_FREEZE_INTERVAL_S": (
        "30",
        "the setting is an engine option of the launcher. Remove it, and give --fpm-engine-option "
        "gc_freeze_interval_seconds.",
    ),
}


def test_every_name_has_one_place():
    assert tuple(vllm_backend._OPERATOR_ENTRIES) == NAMES
    assert (len(TAKEN), len(REFUSED), len(WITHOUT_EFFECT)) == (16, 15, 6)
    assert TAKEN | set(REFUSED) | WITHOUT_EFFECT == set(NAMES)


@pytest.mark.parametrize("name", list(REFUSED))
def test_a_name_that_a_cell_has_no_setting_for_refuses_the_plan_and_the_cell(dense, name):
    value, sentence = REFUSED[name]
    expected = f"K8sConfig.extra_env sets {name}: {sentence}"

    with pytest.raises(ValueError) as of_the_plan:
        _check(dense.options, (name, value), plan=dense)
    assert str(of_the_plan.value) == expected

    for cell in dense.cells:
        with pytest.raises(ValueError) as of_the_cell:
            _read(dense, cell, (name, value))
        assert str(of_the_cell.value) == f"cell {cell.cell_id}: {expected}"


SWITCHES = [
    *("DYN_BENCHMARK_COLLECT_IMBALANCED", "DYN_FPM_BENCH_COLLECT_IMBALANCED"),
    *("DYN_BENCHMARK_RANDOMIZE_KDA_STATE", "DYN_BENCHMARK_HYBRID_LIVE_STATE"),
]


@pytest.mark.parametrize("name", [*sorted(WITHOUT_EFFECT), *SWITCHES])
def test_a_name_without_an_effect_stays_in_the_inputs_and_is_named(dense, name):
    value = "20380" if name == "DYN_FORWARDPASS_METRIC_PORT" else "0"

    (line,) = _check(dense.options, (name, value), plan=dense)

    assert line == (
        f"fpm_forward: no effect on a vLLM cell: K8sConfig.extra_env sets {name}. A vLLM cell reads none of them, and "
        "the result of a cell names each one its pod held."
    )
    for cell in dense.cells:
        overrides = _with((name, value))
        entries = selfbench_host.operator_entries(BACKEND, dense, cell, overrides)
        assert entries.request_values == {} and entries.generator_overrides is overrides


def test_the_line_of_a_cell_names_the_cell_and_no_value(dense):
    cell = dense.cells[0]
    assert BACKEND.entries_notice(cell, CHANNEL_EXTRA_ENV, ["DYN_BENCHMARK_MODE", GC_POLICY]) == (
        f"cell {cell.cell_id}: no effect on this cell: K8sConfig.extra_env sets DYN_BENCHMARK_MODE, {GC_POLICY}. A "
        "vLLM cell reads none of them, and its result names each one its pod held."
    )


# ---------------------------------------------------------------------------------------------------------------
# The values that a request takes
# ---------------------------------------------------------------------------------------------------------------


PREFILL_CAPS = {name for name in CAPS if name.startswith("DYN_PREFI")}
DECODE_CAPS = set(CAPS) - PREFILL_CAPS


@pytest.mark.parametrize(
    ("kind", "phase", "taken"),
    [
        # The collector's list always sets the cap of the cached axis, and that of the new-token axis where the plan
        # has a list of capture sizes.
        ("runtime", "prefill", {"DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES", "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES"}),
        ("explicit", "prefill", {"DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES"}),
        ("smoke", "prefill", set()),
        ("points", "prefill", set()),
        ("runtime", "decode", DECODE_CAPS),
        ("explicit", "decode", DECODE_CAPS),
        ("smoke", "decode", {"DYN_BENCHMARK_MAX_BATCH_SIZE"}),
        ("points", "decode", set()),
    ],
)
def test_a_cap_reaches_the_grid_that_uses_it(tmp_path, kind, phase, taken):
    plan = {
        "runtime": lambda: _plan(tmp_path, options=_options(**RUNTIME_GRAPHS)),
        "explicit": lambda: _plan(tmp_path),
        "smoke": lambda: _plan(tmp_path),
        "points": lambda: _points_plan(tmp_path, POINTS),
    }[kind]()
    entries = [(name, str(5 + index)) for index, name in enumerate(CAPS)]
    cell, smoke = _cell(plan, phase), kind == "smoke"

    given = _read(plan, cell, *entries, smoke=smoke)

    values = {name: 5 + index for index, name in enumerate(CAPS)}
    assert given == {f"workload.points.caps.{CAPS[name]}": values[name] for name in taken}
    # The plan check knows the same: it names an entry without an effect in the cells of a phase.
    lines = " ".join(_check(plan.options, *entries, plan=plan, smoke=smoke))
    word = f"(in a {phase} cell)"
    assert {name for name in CAPS if f"{name} {word}" in lines or re.search(rf"{name}[,.]", lines)} == set(CAPS) - taken


def test_a_cap_below_the_minimum_of_its_axis_is_refused(dense):
    for name, cap in CAPS.items():
        minimum = 1 if cap in ("prefill_batch_size_samples", "decode_max_batch_size") else 2
        with pytest.raises(ValueError, match=f"sample caps: {cap} must be >= {minimum}"):
            _check(dense.options, (name, str(minimum - 1)), plan=dense)
        _check(dense.options, (name, str(minimum)), plan=dense)


@pytest.mark.parametrize(
    ("name", "value", "field", "held"),
    [
        ("DYN_BENCH_CONTENT_SEED", "7", "content.seed", "7"),
        ("DYN_FPM_WORKER_ID", "node-3", "run.label", "node-3"),
        (CONTENT, "sharegpt_chain", "content.source", "dataset_text"),
        (REAL_SEED, "on", "state.prefill_prefix", "real"),
        (REAL_SEED, "FALSE", "state.prefill_prefix", "synthetic"),
        (WARM_UP, "on", "state.decode_context", "auto"),
        (WARM_UP, "0", "state.decode_context", "synthetic"),
        (GC_POLICY, "freeze", "measurement.gc_policy", "freeze"),
        (GC_POLICY, " Default ", "measurement.gc_policy", "default"),
    ],
)
def test_an_entry_gives_its_value_to_the_request_and_leaves_the_pod(dense, name, value, field, held):
    for cell in dense.cells:
        entries, request = _derive(dense, cell, _with((name, value)))
        assert entries.request_values == {field: held}
        block, key = field.split(".")
        assert request[block][key] == held
        assert entries.generator_overrides["K8sConfig"]["extra_env"] == []


@pytest.mark.parametrize(
    ("name", "value", "sentence"),
    [
        (CONTENT, "sharegpt", "the launcher does not support its value (accepted: random, sharegpt_chain)"),
        (REPEATS, "0", "its value is not a whole number of at least 1. Give the number of steady steps, or remove it."),
        (REPEATS, "many", "its value is not a whole number of at least 1"),
        (GC_POLICY, "off", "its value is no garbage-collection policy (accepted: default, freeze)"),
        ("DYN_BENCH_CONTENT_SEED", "", "the seed must be a non-empty UTF-8 string"),
        ("DYN_FPM_WORKER_ID", "", "its value is empty"),
        ("DYN_FORWARDPASS_METRIC_PORT", "70000", "must be an integer from 1 through 65535"),
    ],
)
def test_a_value_that_no_request_can_hold_refuses_the_plan(dense, name, value, sentence):
    with pytest.raises(ValueError, match=re.escape(sentence)):
        _check(dense.options, (name, value), plan=dense)


def test_the_repeats_are_those_of_a_decode_cell(dense):
    for number in (1, 5):
        given = _read(dense, _cell(dense, "decode"), (REPEATS, str(number)))
        assert given == {"measurement.decode_repeats": number}
    assert _read(dense, _cell(dense, "prefill"), (REPEATS, "5")) == {}
    (line,) = _check(dense.options, (REPEATS, "5"), plan=dense)
    assert f"{REPEATS} (in a prefill cell)" in line
    # An empty policy asks for nothing.
    assert _read(dense, _cell(dense, "decode"), (GC_POLICY, "")) == {}


# ---------------------------------------------------------------------------------------------------------------
# The content and the dataset
# ---------------------------------------------------------------------------------------------------------------


def test_seeded_token_ids_have_no_effect_where_the_context_is_computed_from_text(moe, dense, tmp_path):
    prefill, decode = _cell(moe, "prefill", "tep"), _cell(moe, "decode", "tep")
    assert _read(moe, prefill, (CONTENT, "random")) == {"content.source": "seeded_token_ids"}
    assert _read(moe, decode, (CONTENT, "random")) == {}
    (line,) = _check(moe.options, (CONTENT, "random"), plan=moe)
    assert f"{CONTENT} (in a decode cell)" in line
    # A dense decode step does not depend on the content, and neither does one whose context is fabricated.
    assert _read(dense, _cell(dense, "decode"), (CONTENT, "random")) == {"content.source": "seeded_token_ids"}
    one_gpu = _moe_plan(tmp_path, _options(fpm_gpu_counts=[1]))
    synthetic = _read(one_gpu, _cell(one_gpu, "decode"), (CONTENT, "random"), (WARM_UP, "off"))
    assert synthetic == {"content.source": "seeded_token_ids", "state.decode_context": "synthetic"}


def test_a_model_that_may_have_a_recurrent_state_is_treated_as_one(tmp_path):
    """The host cannot tell such a model from a dense one. The entry for the content is left out, which changes nothing
    for a dense model: the launcher then takes seeded token ids by itself."""
    plan = _plan(tmp_path, UNKNOWN_CONFIG)
    decode = _cell(plan, "decode")
    assert _read(plan, decode, (CONTENT, "random")) == {}
    given = _read(plan, decode, ("DYN_BENCH_KV_WARMUP_DATASET", "/data/text.json"))
    assert given == {"content.dataset": {"uri": "/data/text.json", "sha256": None, "cache_dir": None}}


def test_the_dataset_is_taken_by_the_cells_that_may_send_text(moe, dense):
    digest = "a" * 64
    entries = tuple(zip(DATASET, ("https://example.invalid/text.json", digest, "/cache"), strict=True))
    record = {"uri": "https://example.invalid/text.json", "sha256": digest, "cache_dir": "/cache"}
    for cell in moe.cells:
        assert _read(moe, cell, *entries) == {"content.dataset": record}
    for cell in dense.cells:
        assert _read(dense, cell, *entries) == {}
        text = _read(dense, cell, *entries, (CONTENT, "sharegpt_chain"))
        assert text == {"content.dataset": record, "content.source": "dataset_text"}
    # A prefill cell that sends seeded token ids reads no dataset; a decode cell of the same plan does.
    seeded = (*entries, (CONTENT, "random"))
    assert _read(moe, _cell(moe, "prefill", "dep"), *seeded) == {"content.source": "seeded_token_ids"}
    assert _read(moe, _cell(moe, "decode", "dep"), *seeded) == {"content.dataset": record}


def test_an_address_that_could_carry_a_secret_is_refused_without_its_value(moe):
    with pytest.raises(ValueError, match="the address of the dataset carries a query string") as refusal:
        _check(moe.options, (DATASET[0], f"https://example.invalid/text.json?token={MARKER}"), plan=moe)
    assert MARKER not in str(refusal.value)


# ---------------------------------------------------------------------------------------------------------------
# The switches of the cached state
# ---------------------------------------------------------------------------------------------------------------


def test_a_context_that_must_be_computed_cannot_be_switched_off(moe, tmp_path):
    sentence = (
        f"K8sConfig.extra_env sets {WARM_UP}: a decode cell of a model with expert layers on more than one GPU is "
        "published with a computed context alone: the routing of its tokens to the experts depends on the content. "
        "Remove it, or set it to on."
    )
    with pytest.raises(ValueError) as refusal:
        _check(moe.options, (WARM_UP, "off"), plan=moe)
    assert str(refusal.value) == sentence
    for strategy in ("tep", "dep", "pure_tp"):
        cell = _cell(moe, "decode", strategy)
        with pytest.raises(ValueError) as refusal:
            _read(moe, cell, (WARM_UP, "off"))
        assert str(refusal.value) == f"cell {cell.cell_id}: {sentence}"
        assert _read(moe, cell, (WARM_UP, "on")) == {"state.decode_context": "auto"}
    # The state of a decode context is nothing to a prefill cell, and the cells of one GPU are published with either.
    assert _read(moe, _cell(moe, "prefill"), (WARM_UP, "off")) == {"state.decode_context": "synthetic"}
    for options in ({"fpm_gpu_counts": [1]}, {"fpm_worker_type": "prefill"}):
        plan = _moe_plan(tmp_path, _options(**options))
        assert _check(plan.options, (WARM_UP, "off"), plan=plan) == ()


def test_a_cache_that_the_config_does_not_describe_cannot_be_fabricated(dense, monkeypatch):
    monkeypatch.setattr(vllm_backend, "_unknown_cache_layout", lambda _capability: True)
    with pytest.raises(ValueError, match=f"{WARM_UP}: config.json does not describe the cache of this model"):
        _check(dense.options, (WARM_UP, "off"), plan=dense)
    with pytest.raises(ValueError, match=f"{WARM_UP}: config.json does not describe the cache of this model"):
        _read(dense, _cell(dense, "decode"), (WARM_UP, "0"))


@pytest.mark.parametrize("state", ["real", "synthetic", "auto"])
def test_a_switch_that_is_on_gives_way_to_the_option(tmp_path, state):
    """The archive of a campaign holds both switches with the word on, whether or not one was written, and a launch
    from the archive has the options of the campaign."""
    plan = _plan(tmp_path, UNKNOWN_CONFIG, options=_options(fpm_state=state))
    archived = archive_generator_overrides(DEPLOYMENT)
    assert {item["name"]: item["value"] for item in archived["K8sConfig"]["extra_env"]} == {
        WARM_UP: "on",
        REAL_SEED: "on",
    }
    for cell in plan.cells:
        entries, request = _derive(plan, cell, archived)
        assert request["state"] == {"prefill_prefix": state, "decode_context": state}
        assert entries.request_values == {}


def test_a_switch_that_is_off_and_an_option_with_another_word_are_refused(tmp_path):
    plan = _plan(tmp_path, options=_options(fpm_state="auto"))
    for name, field in ((WARM_UP, "decode_context"), (REAL_SEED, "prefill_prefix")):
        message = f"sets {name}, and --fpm-state gives state.{field} of the request another value"
        with pytest.raises(ValueError, match=re.escape(message)):
            _check(plan.options, (name, "off"), plan=plan)
    same = _plan(tmp_path, options=_options(fpm_state="synthetic"))
    assert _check(same.options, (WARM_UP, "off"), (REAL_SEED, "off"), plan=same) == ()


# ---------------------------------------------------------------------------------------------------------------
# The option that acts only beside an entry
# ---------------------------------------------------------------------------------------------------------------


def test_the_interval_of_the_garbage_collection_needs_its_policy(tmp_path):
    plan = _plan(
        tmp_path,
        options=_options(fpm_engine_option=["gc_freeze_interval_seconds=30"]),
        generator_overrides=(_with((GC_POLICY, "freeze"))),
    )
    message = (
        "--fpm-engine-option gc_freeze_interval_seconds is read only with the garbage-collection policy freeze: give "
        "the entry DYN_FPM_GC_POLICY=freeze of K8sConfig.extra_env, or leave the option out"
    )
    for entries in ((), ((GC_POLICY, "default"),)):
        with pytest.raises(ValueError) as refusal:
            _check(plan.options, *entries, plan=plan)
        assert str(refusal.value) == message
        with pytest.raises(ValueError) as refusal:
            _read(plan, plan.cells[0], *entries)
        assert str(refusal.value) == f"cell {plan.cells[0].cell_id}: {message}"

    _entries, request = _derive(plan, plan.cells[0], _with((GC_POLICY, "freeze")))
    assert request["measurement"]["gc_policy"] == "freeze"
    assert request["engine"]["options"]["vllm"]["gc_freeze_interval_seconds"] == 30
    # A reference holds no value where a plan is made, so its cell decides.
    reference = OperatorEntry(CHANNEL_EXTRA_ENV, GC_POLICY, None)
    capability = plan.capability
    assert BACKEND.check_plan_entries([reference], options=plan.options, capability=capability, smoke=False) == ()


# ---------------------------------------------------------------------------------------------------------------
# The other channels
# ---------------------------------------------------------------------------------------------------------------


def test_the_pod_spec_gives_no_setting_and_no_command(dense):
    container = {"env": [{"name": name, "value": MARKER} for name in NAMES], "args": [MARKER], "command": [MARKER]}
    overrides = copy.deepcopy(DEPLOYMENT)
    overrides["K8sConfig"]["worker_extra_pod_spec"] = {"mainContainer": container}

    with pytest.raises(ValueError) as refusal:
        selfbench_host.check_plan_entries(
            BACKEND,
            options=dense.options,
            capability=dense.capability,
            generator_overrides=overrides,
            environ={},
            smoke=False,
        )

    message = str(refusal.value)
    assert MARKER not in message
    channel = "K8sConfig.worker_extra_pod_spec.mainContainer"
    for name in NAMES:
        assert f"{channel}.env sets {name}: a vLLM cell takes no setting from the pod spec. " in message
    for key in ("args", "command"):
        assert (
            f"{channel} sets {key}: the collector writes the whole command of a vLLM cell from the request of the cell"
        ) in message
    assert len(re.findall(r" sets \w+: ", message)) == len(NAMES) + 2


REPORTED_IN_A_SHELL = {*WITHOUT_EFFECT, "DYN_FPM_BENCHMARK_OUTPUT_PATH", WARM_UP, REAL_SEED}


def test_a_name_in_the_environment_of_the_collector_is_refused_or_reported(dense):
    assert (len(NAMES) - len(REPORTED_IN_A_SHELL), len(REPORTED_IN_A_SHELL)) == (28, 9)

    def check(*names: str) -> tuple[str, ...]:
        entries = [OperatorEntry(CHANNEL_COLLECTOR, name, None) for name in names]
        return BACKEND.check_plan_entries(entries, options=dense.options, capability=dense.capability, smoke=False)

    reported = [name for name in NAMES if name in REPORTED_IN_A_SHELL]
    (line,) = check(*reported)
    assert f"the environment of the collector sets {', '.join(reported)}. " in line
    for name in NAMES:
        if name in REPORTED_IN_A_SHELL:
            continue
        with pytest.raises(ValueError) as refusal:
            check(name)
        start = f"the environment of the collector sets {name}: a cell on Slurm inherits it, and a vLLM cell reads no "
        assert str(refusal.value).startswith(start)
        assert "Unset it before the collector is started; " in str(refusal.value)


def test_a_plan_on_slurm_is_held_to_the_shell_and_a_plan_on_kubernetes_is_not(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(CONTENT, "random")
    assert _plan(tmp_path).cells
    slurm = {"fpm_executor": "slurm", "fpm_slurm_container_image": "vllm/vllm-openai:test"}
    with pytest.raises(ValueError, match=f"the environment of the collector sets {CONTENT}: "):
        _plan(tmp_path, options=_options(**slurm))
    # An entry of the deployment inputs under the name decides instead of the shell.
    assert _plan(tmp_path, options=_options(**slurm), generator_overrides=_with((CONTENT, "random"))).cells
    monkeypatch.delenv(CONTENT)
    monkeypatch.setenv("DYN_BENCHMARK_MODE", "agg")
    capsys.readouterr()
    assert _plan(tmp_path, options=_options(**slurm)).cells
    assert (
        "no effect on a vLLM cell: the environment of the collector sets DYN_BENCHMARK_MODE." in capsys.readouterr().err
    )


def test_a_plan_of_dynamos_worker_reaches_none_of_it(tmp_path):
    overrides = _with(("DYN_BENCH_GIANT_KV_THRESHOLD", "1000"), (WARM_UP, "off"))
    plan = _plan(tmp_path, options=_options(fpm_vllm_producer="dynamo"), generator_overrides=overrides)
    assert plan.cells and isinstance(plan, planner.FPMCollectionPlan)


def test_the_caps_of_the_table_are_those_of_the_collectors_lists(tmp_path):
    """``check_plan_entries`` knows no cell, so the table states which caps the list of each kind of cell sets."""
    from collector.fpm_forward import runner

    for plan, explicit in (
        (_plan(tmp_path), True),
        (_plan(tmp_path, options=_options(**RUNTIME_GRAPHS)), False),
        (_points_plan(tmp_path, POINTS), False),
    ):
        table = vllm_backend._collector_caps(new_token_cap=explicit)
        from_a_file = plan.options.benchmark_points_json is not None
        for phase in ("prefill", "decode"):
            for smoke in (False,) if from_a_file else (False, True):
                overrides = runner._cell_generator_overrides(plan, _cell(plan, phase), DEPLOYMENT, smoke=smoke)
                fields = BACKEND.read_collector_flags(overrides["params"]["agg"]["extra_cli_args"])
                found = {field for field in fields if field.startswith("workload.points.caps.")}
                assert found == table[(phase, smoke, from_a_file)], (phase, smoke, from_a_file)
