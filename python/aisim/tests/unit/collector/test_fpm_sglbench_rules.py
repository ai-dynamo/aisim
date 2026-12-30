# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of ``runtime/sglbench_rules.py``: the capabilities, the fact rules, the engine variables, the
grid and the numbers of a step.

No engine and no GPU are involved. The requests and results are those of ``test_fpm_selfbench_contract`` with
SGLang's values in them, and every time value is FAKE: it was typed in to exercise the checks and was never
measured.

Where the rules module says that a rule is that of other code, a test asks that code: the grid module, the
artifact module and the planning check of the cells (``sglang_backend.py``). None of them imports SGLang for
what is called here. A refusal that planning gives with the text of the table is not asked of the planner here:
it reads this table.
"""

from __future__ import annotations

import hashlib
import json
import sys
import types

import pytest
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_artifact as artifact
from collector.fpm_forward.runtime import sglbench_grid
from collector.fpm_forward.runtime import sglbench_rules as rules

from .test_fpm_selfbench_contract import (
    DECODE_TIMES,
    RUNTIME,
    drop,
    engine_block,
    put,
    rank_result,
    request_document,
)

# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))


pytestmark = pytest.mark.unit

BLOCKER = rules.INPUT_BLOCKER_VARIABLE
LAYOUT_SIZES = ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep")

# What one rank reports, under SGLang's names. The values agree with ``engine_block`` of the contract tests.
RANK_LIMITS = {
    "page_size": 1,
    "max_req_input_len": 4090,
    "max_total_num_tokens": 100000,
    "max_running_requests": 64,
    "max_prefill_tokens": 8192,
    "chunked_prefill_size": 8192,
    "decode_graph_sizes": [1, 2, 4],
    "prefill_graph_sizes": [],
}
REQUESTED_LIMITS = {"max_num_batched_tokens": 8192, "max_num_seqs": 64, "context_length": 4096}


def sglang_request(dp=1, phases=("prefill", "decode")):
    """A request for an SGLang cell that leaves every default to the reader, but for the three limits.

    One rank is a cell of a model without expert layers. More ranks are a cell of a model with them, its experts
    spread over the ranks, and such a cell declares the input blocker.
    """
    document = request_document(phases=phases, dp=dp)
    document["target"].update(backend=rules.BACKEND, backend_version="0.5.23")
    document["engine"] = {"kv_cache_dtype": "bfloat16", "limits": dict(REQUESTED_LIMITS)}
    if dp > 1:
        document["target"]["model"]["has_expert_layers"] = True
        document["target"]["layout"]["moe_ep"] = dp
        document["engine"]["environment"] = {BLOCKER: "1"}
    return document


def sglang_engine(document, dp_rank=0):
    """The ``engine`` block of a run that resolved what ``document`` asks for.

    The sizes of ``layout`` are written from SGLang's own, as a pod writes them.
    """
    layout, model = document["target"]["layout"], document["target"]["model"]
    block = engine_block(document, dp_rank)
    block.update(name=rules.BACKEND, version="0.5.23")
    block["kv_cache"] = {
        "dtype": "bfloat16",
        "stored_dtype": "torch.bfloat16",
        "argument": "auto",
        "prefix_cache": True,
    }
    block["model"]["has_expert_layers"] = model["has_expert_layers"]
    block["native"] = {
        "tp_size": layout["tp"] * layout["dp"],
        "attn_dp_size": layout["dp"],
        "moe": {"ep_size": layout["moe_ep"]} if model["has_expert_layers"] else None,
        "limits": dict(RANK_LIMITS),
    }
    sizes = rules.neutral_layout(block["native"], model["has_expert_layers"])
    block["layout"] = sizes | {"dp_rank": dp_rank, "dp_size": block["native"]["attn_dp_size"]}
    return block


def sglang_result(document, source="seeded_token_ids"):
    """The rank file of a complete run of ``document`` that sent its prompts from ``source``."""
    payload = rank_result(document)
    payload["producer"]["backend"] = rules.BACKEND
    payload["environment"]["declared"] = dict(document["engine"].get("environment", {}))
    payload["engine"] = sglang_engine(document)
    payload["checks"] = rules.fact_checks(document, payload["engine"])
    payload["protocol"]["content"]["source"] = source
    payload["grid"]["rules"] = {"name": rules.RULES_NAME, "version": rules.RULES_VERSION}
    return payload


def _verdicts(rows):
    return {row["rule"]: row["verdict"] for row in rows}


def _points_file(prefill_tokens):
    """The text of a points file with one prefill point of two requests."""
    prefill = {"batch_size": 2, "total_prefill_tokens": prefill_tokens, "total_kv_read_tokens": 0}
    return json.dumps({"schema_version": 1, "prefill": [prefill], "decode": []})


# FAKE points of a points file, each of two requests: for each phase one whose totals divide over the requests,
# and a prefill point whose totals do not.
PREFILL_POINT = {"batch_size": 2, "total_prefill_tokens": 8, "total_kv_read_tokens": 0}
UNEVEN_PREFILL_POINT = {"batch_size": 2, "total_prefill_tokens": 7, "total_kv_read_tokens": 0}
DECODE_POINT = {"batch_size": 2, "total_kv_read_tokens": 8}


def _points(prefill=(), decode=()):
    """The text of a points file with these points of each phase."""
    return json.dumps({"schema_version": 1, "prefill": list(prefill), "decode": list(decode)})


# -----------------------------------------------------------------------------------------------------------------
# Capabilities
# -----------------------------------------------------------------------------------------------------------------

ONE_RANK = contract.capability_facts(ranks=1)
EXPERTS = contract.capability_facts(ranks=1, has_expert_layers=True)
RANKS = contract.capability_facts(ranks=2, has_expert_layers=True)

# The facts of a cell whose request asks for a power window: the one layout it is measured for, and two others.
POWER = contract.capability_facts(ranks=1, power_window=True)
POWER_EXPERTS = contract.capability_facts(ranks=1, has_expert_layers=True, power_window=True)
POWER_RANKS = contract.capability_facts(ranks=2, power_window=True)

# A points file whose one point does not divide over its two requests, and what the grid module says to it.
UNEVEN_POINTS = _points_file(7)
UNEVEN_REFUSAL = rules.points_file_refusal(UNEVEN_POINTS, ["prefill", "decode"])
# What the rules say to a points file with a prefill point alone when both phases run.
NO_DECODE_POINT_REFUSAL = rules.points_file_refusal(_points(prefill=[PREFILL_POINT]), ["prefill", "decode"])

# The four caps of which the grid needs at least two values, each with the field of the grid module's caps
# record that the text of the refusal names.
CAPS_OF_TWO_OR_MORE = {
    "prefill_new_token_samples": "prefill_max_new_token_samples",
    "prefill_cached_token_samples": "prefill_max_kv_read_token_samples",
    "decode_context_token_samples": "decode_max_kv_read_token_samples",
    "decode_batch_size_samples": "decode_max_batch_size_samples",
}
# The rule outside the request whose value says whether a plan asks for something.
FEATURES_A_PLAN_ASKS_FOR = (rules.FEATURE_SPECULATIVE_DECODING,)

# The refusals of the table: a value of each field and of each rule outside the request that is refused, the
# facts of its cell, and a piece of the text that says what is refused.
TEXTS_OF_THE_TABLE = [
    ("run.time_budget_seconds", 59, ONE_RANK, "run.time_budget_seconds = 59 is not supported"),
    ("run.stop_grace_seconds", 10, ONE_RANK, "run.stop_grace_seconds = 10 is not supported"),
    ("target.model.revision", "main", ONE_RANK, "loads the checkpoint at the model path as it is"),
    # The layout, under the names of SGLang's own sizes.
    ("target.layout.pp", 2, ONE_RANK, "pp_size=2"),
    ("target.layout.cp", 2, ONE_RANK, "attn_cp_size=2"),
    ("target.layout.nodes", 2, ONE_RANK, "nnodes=2"),
    # A cell with a power window: the release, the model, the layout, the graphs and the points.
    ("target.backend_version", "0.5.22", POWER, "requires v0.5.23 and dense TP2/DP1"),
    ("target.model.has_expert_layers", True, POWER_EXPERTS, "requires v0.5.23 and dense TP2/DP1"),
    ("target.layout.tp", 4, POWER, "requires v0.5.23 and dense TP2/DP1"),
    ("target.layout.dp", 2, POWER_RANKS, "requires v0.5.23 and dense TP2/DP1"),
    ("engine.graphs.policy", "engine", POWER, "requires --fpm-enforce-eager and an explicit points file"),
    ("workload.points.source", "generated", POWER, "requires --fpm-enforce-eager and an explicit points file"),
    # A capture list, and a cell without graphs that measures no power.
    ("engine.graphs.policy", "explicit", ONE_RANK, "requires --fpm-prefill-cudagraph-policy runtime"),
    ("engine.graphs.policy", "disabled", ONE_RANK, "supported only with --fpm-measure-power"),
    ("engine.kv_cache_dtype", "int8", ONE_RANK, "--fpm-kv-cache-dtypes int8"),
    ("engine.kv_cache_dtype", "nvfp4", ONE_RANK, "no SGLang cell with an NVFP4 KV cache has run on an engine"),
    # A choice of SGLang's argument that is not the label of a cell.
    ("engine.kv_cache_dtype", "bf16", ONE_RANK, "no rule says which stored dtype of SGLang's KV pool the label"),
    ("engine.environment", {"SGLANG_TEST_RETRACT": "0"}, ONE_RANK, "engine.environment declares SGLANG_TEST_RETRACT"),
    ("engine.environment", {BLOCKER: "1"}, ONE_RANK, f"{BLOCKER} must be unset without DP attention"),
    ("engine.environment", {}, RANKS, f"engine.environment must declare {BLOCKER}=1"),
    ("engine.environment", {BLOCKER: "true"}, RANKS, f"{BLOCKER} must be declared as 1"),
    ("engine.environment", {BLOCKER: "1", "OTHER": "x"}, RANKS, "engine.environment declares OTHER"),
    ("engine.prefix_cache", False, ONE_RANK, "engine.prefix_cache = false is not supported"),
    ("engine.graphs.decode_batch_sizes", [1, 2], ONE_RANK, "engine.graphs.decode_batch_sizes = [1, 2] is not"),
    ("engine.graphs.prefill_token_sizes", [16], ONE_RANK, "engine.graphs.prefill_token_sizes = [16] is not"),
    (
        "engine.options",
        {"sglang": {"local_control_broadcast": True}},
        ONE_RANK,
        "engine.options.sglang.local_control_broadcast = true is not supported",
    ),
    ("engine.options", {"sglang": {"other": 1}}, ONE_RANK, "engine.options.sglang does not accept the option other"),
    ("engine.options", {"vllm": {}}, ONE_RANK, 'sglang does not accept the key "vllm" in engine.options'),
    ("workload.imbalanced", True, ONE_RANK, "every request of a point is the same here"),
    # A cap of one value where the grid needs two, under the name of the grid module's caps record.
    *(
        (f"workload.points.caps.{cap}", 1, ONE_RANK, f"{field} must be >= 2, got 1")
        for cap, field in CAPS_OF_TWO_OR_MORE.items()
    ),
    ("content.source", "seeded_token_ids", EXPERTS, "is not supported for a model with expert layers"),
    ("state.prefill_prefix", "synthetic", ONE_RANK, "stages real cached state only (accepted: auto, real)"),
    ("state.decode_context", "synthetic", ONE_RANK, "stages real cached state only (accepted: auto, real)"),
    ("measurement.decode_repeats", 3, ONE_RANK, "one run of 6 decode steps, of which 3 are kept"),
    ("measurement.power_window_seconds", 1.5, ONE_RANK, "measures power in a window of 2.0 seconds"),
    ("measurement.power_window_seconds", 3.0, POWER, "measurement.power_window_seconds = 3.0 is not supported"),
    ("measurement.gc_policy", "freeze", ONE_RANK, "measurement.gc_policy = freeze is not supported"),
    ("measurement.clock", "gpu", ONE_RANK, "times a step on the clock of the scheduler process"),
    ("measurement.point_timeout_seconds", 30, ONE_RANK, "measurement.point_timeout_seconds = 30 is not supported"),
    ("measurement.on_point_failure", "skip", ONE_RANK, "ends at the first point that fails and skips none"),
    ("measurement.agreement.tolerance", 0.1, ONE_RANK, "has no agreement rule"),
    ("measurement.agreement.max_repeats", 2, ONE_RANK, "has no agreement rule"),
    (rules.FEATURE_SPECULATIVE_DECODING, True, ONE_RANK, "speculative decoding is not supported"),
    # A points file that the grid module refuses, and one without a point for a phase that runs.
    (rules.FEATURE_POINTS_FILE, UNEVEN_REFUSAL, ONE_RANK, "uniform requests only"),
    (rules.FEATURE_POINTS_FILE, NO_DECODE_POINT_REFUSAL, ONE_RANK, "the file holds no point for a phase that runs"),
    # The readers of a collected campaign: the guided route is not one of them.
    (rules.FEATURE_CAMPAIGN_READER, "onboard", ONE_RANK, "the onboard reader of a collected campaign does not read"),
    # What a reader states in the place of an observation that an SGLang run does not write.
    (rules.FEATURE_WORKER_OBSERVATION, True, ONE_RANK, "an SGLang run writes no observation of its workers"),
    (rules.FEATURE_CPU_OBSERVATION, True, ONE_RANK, "an SGLang run writes no observation of its CPU affinity"),
]


def test_the_table_is_a_capability_table_and_every_row_of_it_is_refused_below():
    contract.check_capabilities(rules.CAPABILITIES)
    assert rules.RULES.capabilities() == rules.CAPABILITIES
    assert rules.capabilities() is not rules.CAPABILITIES

    refused = {field for field, _, _, _ in TEXTS_OF_THE_TABLE}
    assert refused == set(rules.CAPABILITIES["fields"]) | set(rules.CAPABILITIES["features"])


@pytest.mark.parametrize(("field", "value", "facts", "piece"), TEXTS_OF_THE_TABLE)
def test_a_refusal_of_the_table_says_what_is_refused(field, value, facts, piece):
    assert piece in contract.capability_refusal(rules.CAPABILITIES, field, value, facts)


@pytest.mark.parametrize(
    ("field", "value", "facts"),
    [
        # The floor of the time budget itself, and the default of a request that leaves the field out.
        ("run.time_budget_seconds", 60, ONE_RANK),
        ("run.time_budget_seconds", contract.DEFAULT_TIME_BUDGET_SECONDS, ONE_RANK),
        ("engine.kv_cache_dtype", "fp8", ONE_RANK),
        ("engine.environment", {BLOCKER: "1"}, RANKS),
        ("engine.options", {"sglang": {"local_control_broadcast": False}}, ONE_RANK),
        ("workload.phases", ["prefill", "decode"], ONE_RANK),
        # Seeded token ids are refused for a model with expert layers only.
        ("content.source", "seeded_token_ids", ONE_RANK),
        ("content.source", "dataset_text", EXPERTS),
        ("state.decode_context", "real", ONE_RANK),
        ("measurement.clock", "auto", ONE_RANK),
        # Two values are enough for an axis of the grid, and the two other caps have no rule here.
        *((f"workload.points.caps.{cap}", 2, ONE_RANK) for cap in CAPS_OF_TWO_OR_MORE),
        ("workload.points.caps.prefill_batch_size_samples", 1, ONE_RANK),
        ("workload.points.caps.decode_max_batch_size", 1, ONE_RANK),
        (rules.FEATURE_POINTS_FILE, None, ONE_RANK),
        # What a cell with a power window holds: the one release, a dense model on two GPUs with one rank,
        # no graphs, the points of a file and a window of two seconds.
        ("target.backend_version", "0.5.23", POWER),
        ("target.model.has_expert_layers", False, POWER),
        ("target.layout.tp", 2, POWER),
        ("target.layout.dp", 1, POWER),
        ("engine.graphs.policy", "disabled", POWER),
        ("workload.points.source", "manifest", POWER),
        ("measurement.power_window_seconds", 2.0, POWER),
        # The same rows hold nothing of a cell without a power window.
        ("target.backend_version", "0.5.22", ONE_RANK),
        ("target.model.has_expert_layers", True, EXPERTS),
        ("target.layout.tp", 4, ONE_RANK),
        ("target.layout.dp", 2, RANKS),
        ("workload.points.source", "generated", ONE_RANK),
        ("measurement.power_window_seconds", None, ONE_RANK),
        ("engine.graphs.policy", "engine", ONE_RANK),
        # A plan that does not ask for a feature says so with false or with null.
        *((feature, value, ONE_RANK) for feature in FEATURES_A_PLAN_ASKS_FOR for value in (False, None)),
    ],
)
def test_the_table_accepts(field, value, facts):
    assert contract.capability_refusal(rules.CAPABILITIES, field, value, facts) is None


@pytest.mark.parametrize("dp", [1, 2], ids=["one rank", "two ranks"])
def test_the_default_request_of_a_cell_is_accepted(dp):
    assert contract.request_refusals(rules.CAPABILITIES, sglang_request(dp)) == []


def test_points_file_refusal_is_the_rule_of_the_grid_module_for_the_phases_of_the_plan():
    assert rules.points_file_refusal(_points_file(8), ["prefill"]) is None
    # Seven new tokens do not divide over two requests.
    refusal = rules.points_file_refusal(UNEVEN_POINTS, ["prefill"])
    assert refusal == UNEVEN_REFUSAL and refusal.startswith("prefill[0]: ")
    # The points of a phase that does not run are not held to the rule.
    assert rules.points_file_refusal(_points(prefill=[UNEVEN_PREFILL_POINT], decode=[DECODE_POINT]), ["decode"]) is None
    assert rules.points_file_refusal("{", ["prefill"]).startswith("benchmark points manifest is not valid JSON")


# The points files of ``_points`` without a point for a phase that runs: (what the file holds and what runs,
# the points of each phase, the phases that run, the phase the refusal names, whether it names the other way).
FILES_WITHOUT_A_POINT = [
    ("prefill points for both phases", [PREFILL_POINT], [], ["prefill", "decode"], "decode", True),
    ("decode points for prefill alone", [], [DECODE_POINT], ["prefill"], "prefill", True),
    # A file without any point: prefill is looked at first, and a plan of the other phase alone would be refused
    # as well.
    ("no point for both phases", [], [], ["prefill", "decode"], "prefill", False),
    # A file whose points of the other phase do not divide over their requests: a plan of that phase alone would
    # be refused by the grid module, so it is not named as a way on.
    ("uneven prefill points for decode alone", [UNEVEN_PREFILL_POINT], [], ["decode"], "decode", False),
]


@pytest.mark.parametrize(
    ("prefill", "decode", "phases", "named", "other_way"),
    [row[1:] for row in FILES_WITHOUT_A_POINT],
    ids=[row[0] for row in FILES_WITHOUT_A_POINT],
)
def test_a_points_file_without_a_point_for_a_phase_that_runs_is_refused(prefill, decode, phases, named, other_way):
    other = {"prefill": "decode", "decode": "prefill"}[named]
    text = f"{named}: the file holds no point for a phase that runs: add {named} points to the file"
    if other_way:
        text += f", or plan the {other} phase alone with --fpm-worker-type {other}"

    found = rules.points_file_refusal(_points(prefill=prefill, decode=decode), phases)

    assert found == text
    # The phases may come as any iterable: they are read once.
    assert rules.points_file_refusal(_points(prefill=prefill, decode=decode), iter(phases)) == text
    # The sentence of the table holds the text whole.
    assert contract.capability_refusal(rules.CAPABILITIES, rules.FEATURE_POINTS_FILE, found) == (
        f"--fpm-benchmark-points-file is not supported with --backend sglang as it is: {text}"
    )


@pytest.mark.parametrize(
    ("prefill", "decode", "phases"),
    [
        ([PREFILL_POINT], [DECODE_POINT], ["prefill", "decode"]),
        # The phase that does not run needs no point.
        ([PREFILL_POINT], [], ["prefill"]),
    ],
    ids=["both phases", "prefill alone without a decode point"],
)
def test_a_points_file_with_a_point_for_every_phase_that_runs_is_accepted(prefill, decode, phases):
    found = rules.points_file_refusal(_points(prefill=prefill, decode=decode), phases)

    assert found is None
    assert contract.capability_refusal(rules.CAPABILITIES, rules.FEATURE_POINTS_FILE, found) is None


# -----------------------------------------------------------------------------------------------------------------
# Fact rules
# -----------------------------------------------------------------------------------------------------------------

FACT_RULES = [
    "release",
    "layout",
    "model.has_expert_layers",
    "kv_cache.argument",
    "kv_cache.prefix_cache",
    "kv_cache.stored_dtype",
    "limits.context_length",
    "limits.max_num_seqs",
    "limits.max_num_batched_tokens",
    "limits.prefill_token_budget",
]


@pytest.mark.parametrize("dp", [1, 2], ids=["one rank", "two ranks"])
def test_fact_checks_pass_for_an_engine_that_resolved_what_the_request_asks_for(dp):
    document = sglang_request(dp)

    rows = rules.fact_checks(document, sglang_engine(document))

    assert [row["rule"] for row in rows] == FACT_RULES
    assert all(row["verdict"] == "pass" and "detail" not in row for row in rows)
    assert rules.RULES.fact_checks(contract.read_request(document), sglang_engine(document)) == rows


# Each case changes one resolved value of a cell with two ranks, whose model has expert layers.
@pytest.mark.parametrize(
    ("change", "rule", "verdict", "detail"),
    [
        (put("version", "0.5.21"), "release", "fail", "SGLang 0.5.21 is not a tested version (tested: 0.5.22, 0.5.23)"),
        (put("version", "0.5.22"), "release", "fail", "SGLang 0.5.22 is installed, the cell is for 0.5.23"),
        # SGLang's tp_size counts every scheduler process: one GPU per rank and two ranks.
        (put("native", "tp_size", 4), "layout", "fail", "tp_size must be 2, SGLang resolved 4"),
        (put("native", "attn_dp_size", 1), "layout", "fail", "attn_dp_size must be 2, SGLang resolved 1"),
        (put("native", "moe", {"ep_size": 1}), "layout", "fail", "ep_size must be 2, SGLang resolved 1"),
        (put("native", "moe", None), "layout", "fail", "the pod found no expert layers in the model"),
        (drop("native", "moe"), "layout", "fail", "the expert-parallel size of the run was not recorded"),
        (put("model", "has_expert_layers", False), "model.has_expert_layers", "fail", "the pod found none"),
        (put("kv_cache", "argument", "bf16"), "kv_cache.argument", "adjusted", "the stored dtype decides"),
        (
            put("kv_cache", "stored_dtype", "torch.float8_e4m3fn"),
            "kv_cache.stored_dtype",
            "fail",
            "the label 'bfloat16' stands for the stored dtype 'torch.bfloat16'",
        ),
        (
            put("kv_cache", "prefix_cache", False),
            "kv_cache.prefix_cache",
            "fail",
            "the radix cache is off (disable_radix_cache=true); SGLang may have disabled it for this model",
        ),
        (put("limits", "context_length", 2048), "limits.context_length", "fail", "must equal the requested one"),
        # SGLang lowers an explicit cap of running requests to what its KV pool allows, and the run goes on.
        (put("limits", "max_num_seqs", 48), "limits.max_num_seqs", "adjusted", "SGLang lowered the cap"),
        (put("limits", "max_num_seqs", 65), "limits.max_num_seqs", "fail", "at most the requested number"),
        # Chunking off leaves one of SGLang's two budgets for the new tokens of a step without a value.
        (put("limits", "max_num_batched_tokens", None), "limits.max_num_batched_tokens", "fail", "must equal"),
        (put("native", "limits", "max_prefill_tokens", 16384), "limits.prefill_token_budget", "fail", "must equal"),
    ],
)
def test_fact_checks_hold_one_resolved_value(change, rule, verdict, detail):
    document = sglang_request(dp=2)
    engine = sglang_engine(document)
    change(engine)

    rows = {row["rule"]: row for row in rules.fact_checks(document, engine)}

    assert rows[rule]["verdict"] == verdict and detail in rows[rule]["detail"]
    assert {name for name, row in rows.items() if row["verdict"] != "pass"} == {rule}


def test_a_dense_cell_of_a_model_in_which_the_pod_finds_expert_layers():
    # The plan found no expert layers and asks for two GPUs of tensor parallelism; the pod finds experts.
    document = sglang_request()
    document["target"]["layout"]["tp"] = 2
    engine = sglang_engine(document)
    engine["model"]["has_expert_layers"] = True
    engine["native"]["moe"] = {"ep_size": 1}

    verdicts = _verdicts(rules.fact_checks(document, engine))

    # With an expert-parallel size of 1 every rank holds a slice of every expert: the layout of the cell.
    assert verdicts.pop("model.has_expert_layers") == "adjusted"
    assert set(verdicts.values()) == {"pass"}

    engine["native"]["moe"] = {"ep_size": 2}
    assert _verdicts(rules.fact_checks(document, engine))["layout"] == "fail"

    # A bool is not a size, although True equals 1.
    layout = {"tp": 1, "dp": 1, "moe_tp": 1, "moe_ep": 1}
    assert rules.layout_check(layout, {"tp_size": 1, "attn_dp_size": 1, "moe": None}, False)["verdict"] == "pass"
    assert rules.layout_check(layout, {"tp_size": True, "attn_dp_size": 1, "moe": None}, False)["verdict"] == "fail"


def test_a_cell_of_a_model_without_expert_layers_is_tensor_parallelism_with_one_rank():
    # The request names two data-parallel ranks of two GPUs each for a model without expert layers, and SGLang
    # resolved the sizes of that layout: four scheduler processes over two attention-DP ranks.
    document = sglang_request()
    document["target"]["layout"].update(tp=2, dp=2)
    engine = sglang_engine(document)
    assert (engine["native"]["tp_size"], engine["native"]["attn_dp_size"], engine["native"]["moe"]) == (4, 2, None)

    rows = {row["rule"]: row for row in rules.fact_checks(document, engine)}

    assert rows["layout"]["verdict"] == "fail"
    assert rows["layout"]["detail"] == "tp_size must be 2, SGLang resolved 4; attn_dp_size must be 1, SGLang resolved 2"
    assert rows["layout"]["requested"] == {"tp": 2, "dp": 2, "moe_tp": 1, "moe_ep": 1}


def test_the_kv_rules_of_the_other_labels():
    assert [rules.kv_argument(label) for label in ("bfloat16", "fp8", "nvfp4")] == ["auto", "fp8_e4m3", "nvfp4"]
    assert rules.kv_argument_check("fp8", "fp8_e4m3")["verdict"] == "pass"
    assert rules.kv_stored_dtype_check("fp8", "torch.float8_e4m3fn")["verdict"] == "pass"

    # SGLang stores its two FP4 recipes in one dtype, so this label needs its argument.
    assert rules.kv_stored_dtype_check("nvfp4", "torch.float4_e2m1fn_x2")["verdict"] == "pass"
    assert rules.kv_argument_check("nvfp4", "nvfp4")["verdict"] == "pass"
    assert rules.kv_argument_check("nvfp4", "fp4_mx_block16")["verdict"] == "fail"

    unknown = rules.kv_stored_dtype_check("bf16", "torch.bfloat16")
    assert unknown["verdict"] == "fail" and "no rule says which stored dtype" in unknown["detail"]


@pytest.mark.parametrize(("label", "resolved"), [("bfloat16", None), ("fp8", "")], ids=["bfloat16, null", "fp8, empty"])
def test_a_resolved_kv_argument_that_names_no_dtype_fails_for_every_label(label, resolved):
    row = rules.kv_argument_check(label, resolved)

    assert row == {
        "rule": "kv_cache.argument",
        "verdict": "fail",
        "requested": rules.kv_argument(label),
        "resolved": resolved,
        "detail": "SGLang's resolved kv_cache_dtype is not the name of a dtype",
    }


def test_prefix_cache_check_holds_a_bool_against_the_request():
    assert rules.prefix_cache_check(True, True)["verdict"] == "pass"
    assert "the radix cache is off" in rules.prefix_cache_check(True, False)["detail"]

    # A value that is no bool is not the state of the cache, although 1 equals True and 0 equals False.
    for resolved in (1, 0, "true", None):
        row = rules.prefix_cache_check(True, resolved)
        assert row["verdict"] == "fail" and row["resolved"] == resolved
        assert row["detail"] == "the state of SGLang's radix cache differs from the request"


def test_a_part_of_the_limits_gives_failing_rows():
    document = sglang_request()
    whole = sglang_engine(document)
    names = ("context_length", "max_num_seqs", "max_num_batched_tokens", "prefill_token_budget")

    def verdicts(engine):
        found = _verdicts(rules.fact_checks(document, engine))
        return tuple(found[f"limits.{name}"] for name in names)

    assert verdicts(whole) == ("pass", "pass", "pass", "pass")
    # The limits without the limits record under SGLang's names beside them: the token budget has no value.
    assert verdicts({"limits": whole["limits"]}) == ("pass", "pass", "pass", "fail")
    # One key of the limits: each other limit that the request sets is held like a null value.
    part = {"limits": {"context_length": 4096}, "native": {"limits": dict(RANK_LIMITS)}}
    assert verdicts(part) == ("pass", "fail", "fail", "pass")
    assert rules.limit_checks(REQUESTED_LIMITS, {}) == rules.limit_checks(
        REQUESTED_LIMITS, dict.fromkeys(REQUESTED_LIMITS), {"max_prefill_tokens": None}
    )


# The cells the planner admits for the launcher: the sizes of the layout that are not 1, whether the model has
# expert layers, and what SGLang resolves for such a cell as tp_size, attn_dp_size and ep_size. A model without
# expert layers has no expert-parallel size.
CELL_SHAPES = [
    pytest.param({}, False, (1, 1, None), id="one GPU"),
    pytest.param({"tp": 2}, False, (2, 1, None), id="tensor parallelism without expert layers"),
    pytest.param({"dp": 2, "moe_ep": 2}, True, (2, 2, 2), id="experts spread over attention-DP ranks"),
    pytest.param({"tp": 2, "moe_ep": 2}, True, (2, 1, 2), id="experts spread over tensor-parallel ranks"),
    pytest.param({"tp": 2, "moe_tp": 2}, True, (2, 1, 1), id="a slice of every expert on every rank"),
]


@pytest.mark.parametrize(("sizes", "expert_layers", "resolved"), CELL_SHAPES)
def test_neutral_layout_gives_the_layout_of_the_request_for_a_cell_the_planner_admits(sizes, expert_layers, resolved):
    from collector.fpm_forward.selfbench_registry import selfbench_backend
    from collector.fpm_forward.types import ParallelTopology

    from aisim_core.sdk.fpm_identity import LEGACY_EXECUTION_IDENTITY

    layout = dict.fromkeys(LAYOUT_SIZES, 1) | sizes
    # The check of the cells of a plan (sglang_backend.py, ``SglangBackend.check_plan``) raises for a cell it
    # does not admit.
    selfbench_backend(rules.BACKEND).check_plan(
        backend_version="0.5.23",
        capability=types.SimpleNamespace(
            architecture="AnyForCausalLM",
            is_moe=expert_layers,
            model_config=types.SimpleNamespace(payload={"architectures": ["AnyForCausalLM"]}),
            dtype=types.SimpleNamespace(kv_cache_dtypes=("bfloat16",)),
        ),
        execution=LEGACY_EXECUTION_IDENTITY,
        topologies=(ParallelTopology(**layout),),
    )
    tp_size, attn_dp_size, ep_size = resolved
    moe = {"ep_size": ep_size} if expert_layers else None
    native = {"tp_size": tp_size, "attn_dp_size": attn_dp_size, "moe": moe}

    assert rules.neutral_layout(native, expert_layers) == layout
    assert rules.layout_check(layout, native, expert_layers)["verdict"] == "pass"

    # A result of the cell with these sizes in its engine block passes the shared validator.
    document = sglang_request(dp=layout["dp"])
    document["target"]["model"]["has_expert_layers"] = expert_layers
    document["target"]["layout"].update(layout)
    payload = sglang_result(document, "dataset_text" if expert_layers else "seeded_token_ids")
    assert {key: payload["engine"]["native"][key] for key in native} == native
    contract.validate_result(payload, rules.RULES)


def test_neutral_layout_of_a_dense_cell_in_which_the_pod_finds_expert_layers():
    # Two GPUs of tensor parallelism; the pod finds experts and SGLang resolves an expert-parallel size of 1.
    native = {"tp_size": 2, "attn_dp_size": 1, "moe": {"ep_size": 1}}
    dense = {"tp": 2, "pp": 1, "dp": 1, "cp": 1, "moe_tp": 1, "moe_ep": 1}

    # The request names no expert layers, so the cell is laid out without them.
    assert rules.neutral_layout(native, False) == dense
    # For a request that names them the same sizes are a slice of every expert on every rank.
    assert rules.neutral_layout(native, True) == dense | {"moe_tp": 2}


@pytest.mark.parametrize(
    ("native", "expert_layers", "message"),
    [
        ({"tp_size": 3, "attn_dp_size": 2, "moe": None}, False, "tp_size 3 is not a multiple of attn_dp_size 2"),
        ({"tp_size": 3, "attn_dp_size": 1, "moe": {"ep_size": 2}}, True, "tp_size 3 is not a multiple of moe.ep_size"),
        ({"tp_size": 0, "attn_dp_size": 1, "moe": None}, False, "tp_size must be a whole number of at least 1, got 0"),
    ],
)
def test_neutral_layout_refuses_sizes_that_give_no_layout(native, expert_layers, message):
    with pytest.raises(ValueError, match=message):
        rules.neutral_layout(native, expert_layers)


def test_fact_checks_gives_a_row_for_each_value_that_the_block_holds():
    document = sglang_request()

    # Before the engine is built the block holds what the resolved arguments give.
    assert rules.fact_checks(document, {}) == []
    before = {"version": "0.5.23", "kv_cache": {"argument": "auto", "prefix_cache": True}}
    assert _verdicts(rules.fact_checks(document, before)) == {
        "release": "pass",
        "kv_cache.argument": "pass",
        "kv_cache.prefix_cache": "pass",
    }

    # A key that is there with null is a resolved value like any other.
    assert _verdicts(rules.fact_checks(document, {"kv_cache": {"stored_dtype": None}})) == {
        "kv_cache.stored_dtype": "fail"
    }

    # A limit that the request leaves to the engine has no row.
    del document["engine"]["limits"]
    assert not [row for row in rules.fact_checks(document, sglang_engine(document)) if row["rule"].startswith("limits")]


@pytest.mark.parametrize(
    ("config", "text_config", "found"),
    [
        ({"hidden_size": 8, "num_experts": 0}, None, {}),
        ({"n_routed_experts": 256, "hidden_size": 8}, None, {"n_routed_experts": 256}),
        # The language-model part is looked for as SGLang chooses it.
        ({"text_config": {"num_local_experts": 8}}, None, {"num_local_experts": 8}),
        ({"thinker_config": {"text_config": {"num_experts": 4}}}, None, {"num_experts": 4}),
        ({"architectures": ["LlavaFakeForCausalLM"], "text_config": {"num_experts": 4}}, None, {}),
        # A key of the configuration comes before the same key of its text part.
        (
            {"num_experts": 2},
            {"num_experts": 4, "num_experts_per_tok": 1},
            {"num_experts": 2, "num_experts_per_tok": 1},
        ),
    ],
)
def test_expert_layer_keys_reads_a_model_configuration(config, text_config, found):
    assert rules.expert_layer_keys(config, text_config) == found
    assert rules.has_expert_layers(config, text_config) is bool(found)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (drop("moe"), "moe is required"),
        (put("tp_size", True), "tp_size must be a whole number of at least 1, got True"),
        (put("moe", {"ep_size": 0}), "moe must be null or a mapping whose ep_size is a whole number"),
        (put("limits", "page_size", 0), "limits: "),
    ],
)
def test_validate_native_refuses(change, message):
    native = sglang_engine(sglang_request())["native"]
    rules.validate_native(native | {"header": {"version": 1}, "limits": None})

    change(native)
    with pytest.raises(ValueError, match=message):
        rules.validate_native(native)


def test_the_contract_validates_a_result_with_these_rules():
    payload = sglang_result(sglang_request())

    contract.validate_result(payload, rules.RULES)
    assert rules.RULES.point_types(contract.read_request(payload["request"])) == ["prefill", "decode"]
    assert rules.RULES.point_types(contract.read_request(sglang_request(phases=("decode",)))) == ["decode"]

    # The host runs the fact rules again on the engine block and finds a row the pod did not write.
    payload["engine"]["kv_cache"]["stored_dtype"] = "torch.float8_e4m3fn"
    with pytest.raises(ValueError, match="result.checks: holds no row equal to"):
        contract.validate_result(payload, rules.RULES)
    del payload["engine"]["native"]["tp_size"]
    with pytest.raises(ValueError, match="result.engine.native: tp_size is required"):
        contract.validate_result(payload, rules.RULES)


def _expert_request():
    """A request for the one-GPU cell of a model with expert layers."""
    document = sglang_request()
    document["target"]["model"]["has_expert_layers"] = True
    return document


NOT_DATASET_TEXT = (
    "native SGLang rank artifact of a MoE plan did not send dataset text: expected protocol.content.source "
    "'dataset_text', found 'seeded_token_ids'"
)


# The collector host has no sentence of its own for this: it reads a collected result with the contract
# validator and these rules, and its refusal carries the sentence above
# (test_fpm_selfbench_validation.py, the result of a model with expert layers that sent seeded token ids).


def test_a_result_of_a_model_with_expert_layers_sent_dataset_text():
    document = _expert_request()

    contract.validate_result(sglang_result(document, "dataset_text"), rules.RULES)
    with pytest.raises(ValueError, match=f"^result.protocol: {NOT_DATASET_TEXT}$"):
        contract.validate_result(sglang_result(document), rules.RULES)

    # A request that asks such a model for seeded token ids is refused, so no result that measured echoes it.
    document["content"] = {"source": "seeded_token_ids"}
    asked = "result.request: content.source = seeded_token_ids is not supported for a model with expert layers"
    with pytest.raises(ValueError, match=asked):
        contract.validate_result(sglang_result(document), rules.RULES)


def test_a_result_of_a_model_in_which_only_the_pod_found_expert_layers_sent_dataset_text():
    document = sglang_request()

    def result(source):
        payload = sglang_result(document, source)
        payload["engine"]["model"]["has_expert_layers"] = True
        payload["engine"]["native"]["moe"] = {"ep_size": 1}
        payload["checks"] = rules.fact_checks(document, payload["engine"])
        return payload

    assert _verdicts(result("dataset_text")["checks"])["model.has_expert_layers"] == "adjusted"
    contract.validate_result(result("dataset_text"), rules.RULES)
    with pytest.raises(ValueError, match=f"^result.protocol: {NOT_DATASET_TEXT}$"):
        contract.validate_result(result("seeded_token_ids"), rules.RULES)


# -----------------------------------------------------------------------------------------------------------------
# Engine variables
# -----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "value", "ranks", "refusal"),
    [
        ("SGLANG_RADIX_FORCE_MISS", "Yes", 1, "SGLANG_RADIX_FORCE_MISS disables every cache hit"),
        ("SGLANG_RADIX_FORCE_MISS", "0", 1, None),
        ("SGLANG_TEST_RETRACT", None, 2, None),
        # A decode run asks for seven output tokens; SGLang applies the limit when it is above 0.
        (
            "SGLANG_MAX_NEW_TOKENS_LIMIT",
            "6",
            1,
            "SGLANG_MAX_NEW_TOKENS_LIMIT=6 is below the 7 output tokens of a decode run",
        ),
        ("SGLANG_MAX_NEW_TOKENS_LIMIT", "7", 1, None),
        ("SGLANG_MAX_NEW_TOKENS_LIMIT", "0", 2, None),
        ("SGLANG_MAX_NEW_TOKENS_LIMIT", "six", 1, None),
        ("SGLANG_SCHEDULER_MAX_RECV_PER_POLL", "0", 2, "SGLANG_SCHEDULER_MAX_RECV_PER_POLL must be unset (got 0)"),
        ("SGLANG_SCHEDULER_MAX_RECV_PER_POLL", "-1", 2, None),
        (
            "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY",
            "2",
            1,
            "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY must be unset or 0 (got 2): SGLang would check its KV pools "
            "inside every timed step",
        ),
        ("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY", "0", 1, None),
        # The input blocker belongs to a run with several ranks alone. SGLang reads it as true for true and 1.
        (BLOCKER, "1", 1, f"{BLOCKER} must be unset without DP attention"),
        (BLOCKER, "yes", 1, None),
        (BLOCKER, "1", 2, None),
        # Two variables change a run only when ranks coordinate.
        (
            "SGLANG_SCHEDULER_SKIP_ALL_GATHER",
            "true",
            2,
            "SGLANG_SCHEDULER_SKIP_ALL_GATHER must be unset under DP attention: the ranks would not tell each other "
            "what they run in a step",
        ),
        ("SGLANG_SCHEDULER_SKIP_ALL_GATHER", "true", 1, None),
        ("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION", "1", 1, None),
    ],
)
def test_engine_variable_refusal_holds_one_value(name, value, ranks, refusal):
    assert rules.engine_variable_refusal(name, value, ranks) == refusal
    assert rules.RULES.engine_variable_refusal(name, value, contract.capability_facts(ranks=ranks)) == refusal


def test_engine_variable_checks_of_a_run_with_one_rank():
    harmful = "SGLANG_RADIX_FORCE_MISS disables every cache hit"
    environment = {
        "SGLANG_RADIX_FORCE_MISS": "1",  # harmful
        "SGLANG_TEST_RETRACT": "false",  # harmless
        "SGLANG_OTHER": "1",  # no rule
        "PATH": "/usr/bin",
    }

    assert rules.engine_variable_checks(environment, {}, 1) == {
        "checks": [
            {
                "rule": "environment.SGLANG_RADIX_FORCE_MISS",
                "verdict": "fail",
                "requested": None,
                "resolved": "1",
                "detail": harmful,
            },
            {"rule": "environment.SGLANG_TEST_RETRACT", "verdict": "pass", "requested": None, "resolved": "false"},
        ],
        "reason": "undeclared_engine_environment",
        "messages": [harmful],
    }

    # A request that declares the variable does not make the value harmless.
    declared = rules.engine_variable_checks(environment, {"SGLANG_RADIX_FORCE_MISS": "1"}, 1)
    assert declared["reason"] == "undeclared_engine_environment" and declared["checks"][0]["requested"] == "1"

    # A variable that is named with the SGL_ prefix alone is out of scope: SGLang renames it at its import.
    assert rules.engine_variable_checks({"SGL_RADIX_FORCE_MISS": "1"}, {}, 1) == {
        "checks": [],
        "reason": None,
        "messages": [],
    }


def test_engine_variable_checks_of_a_run_with_several_ranks():
    row = {"rule": f"environment.{BLOCKER}", "verdict": "pass", "requested": "1", "resolved": "1"}

    # The request declares the input blocker, and the pod sets it before the engine is built.
    assert rules.engine_variable_checks({}, {BLOCKER: "1"}, 2)["checks"] == [row | {"resolved": None}]
    assert rules.engine_variable_checks({BLOCKER: "1"}, {BLOCKER: "1"}, 2) == {
        "checks": [row],
        "reason": None,
        "messages": [],
    }

    # The same variable ends a run with one rank, and a variable of coordination ends this one.
    assert rules.engine_variable_checks({BLOCKER: "1"}, {BLOCKER: "1"}, 1)["reason"] == "undeclared_engine_environment"
    coordination = {BLOCKER: "1", "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION": "1"}
    assert _verdicts(rules.engine_variable_checks(coordination, {BLOCKER: "1"}, 2)["checks"]) == {
        f"environment.{BLOCKER}": "pass",
        "environment.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION": "fail",
    }
    assert rules.engine_variable_checks(coordination, {BLOCKER: "1"}, 1)["messages"] == [
        f"{BLOCKER} must be unset without DP attention"
    ]


def test_engine_environment_keeps_private_values_out_of_the_result():
    def digest(value):
        return {"sha256": hashlib.sha256(value.encode()).hexdigest()}

    environment = {
        "SGLANG_RADIX_FORCE_MISS": "0",  # one of the nine
        "DECLARED": "x",
        "SGLANG_TOKEN": "private",
        "SGL_OTHER": "private too",
        "PATH": "/usr/bin",
    }

    assert rules.engine_environment(environment, {"DECLARED": "x"}) == {
        "SGLANG_RADIX_FORCE_MISS": {"value": "0"},
        "DECLARED": {"value": "x"},
        "SGLANG_TOKEN": digest("private"),
        "SGL_OTHER": digest("private too"),
    }


# -----------------------------------------------------------------------------------------------------------------
# Grid
# -----------------------------------------------------------------------------------------------------------------

GRID_LIMITS = {
    "page_size": 16,
    "max_req_input_len": 1500,
    "max_total_num_tokens": 40000,
    "max_running_requests": 40,
    "max_prefill_tokens": 1024,
    "chunked_prefill_size": 592,
    "decode_graph_sizes": [1, 2, 4, 8, 12, 16, 24],
    "prefill_graph_sizes": [4, 8, 16, 32, 64, 128, 256, 512],
}
# Six caps that differ, so that a cap that reached the wrong field of the grid module would move the grid.
CAPS = {
    "prefill_new_token_samples": 5,
    "prefill_cached_token_samples": 3,
    "prefill_batch_size_samples": 2,
    "decode_context_token_samples": 4,
    "decode_batch_size_samples": 6,
    "decode_max_batch_size": 8,
}
SAMPLE_CAPS = sglbench_grid.SampleCaps(
    prefill_max_new_token_samples=5,
    prefill_max_kv_read_token_samples=3,
    prefix_max_batch_size_samples=2,
    decode_max_kv_read_token_samples=4,
    decode_max_batch_size_samples=6,
    benchmark_max_batch_size=8,
)

# A grid small enough to work out by hand: a page of one token, prompts below 20 tokens, a pool of 36 tokens,
# two running requests, a prefill budget that never binds and no chunking.
SMALL_LIMITS = {
    "page_size": 1,
    "max_req_input_len": 20,
    "max_total_num_tokens": 36,
    "max_running_requests": 2,
    "max_prefill_tokens": 1000,
    "chunked_prefill_size": None,
    "decode_graph_sizes": [],
    "prefill_graph_sizes": [],
}
NO_CAPS = dict.fromkeys(CAPS, 10_000) | {"decode_max_batch_size": None}


def _inputs(phases, limits, caps=None, source="generated", manifest=None):
    return {"phases": list(phases), "source": source, "limits": limits, "caps": caps or NO_CAPS, "manifest": manifest}


def _is_json(value):
    return json.loads(json.dumps(value, allow_nan=False)) == value


@pytest.mark.parametrize(
    ("phases", "mode"),
    [(["prefill"], "prefill"), (["decode"], "decode"), (["prefill", "decode"], "agg")],
    ids=["prefill", "decode", "both phases"],
)
def test_grid_plans_the_points_of_build_grid(phases, mode):
    document = sglang_request(phases=phases)
    document["workload"]["points"] = {"caps": dict(CAPS)}
    inputs = rules.grid_inputs(document, dict(GRID_LIMITS))
    assert inputs == _inputs(phases, GRID_LIMITS, CAPS)

    planned = rules.grid(inputs)

    built = sglbench_grid.build_grid(mode, sglbench_grid.Limits.from_mapping(GRID_LIMITS), SAMPLE_CAPS)
    assert planned["points"] == built.point_dicts() and planned["points"]
    assert planned["digest"] == built.digest
    assert {key: planned[key] for key in ("source", "rules", "expected_points", "missing_phases")} == {
        "source": "generated",
        "rules": {"name": "sglbench_rules", "version": 1},
        "expected_points": len(built.points),
        "missing_phases": [],
    }
    # The output is data, and the inputs it records give it again.
    assert _is_json(planned)
    assert rules.grid(planned["inputs"]) == planned
    assert rules.RULES.grid(inputs) == planned


def test_grid_says_which_engine_limit_ended_each_axis():
    def entry(phase, detail, count, bounds):
        return {"phase": phase, "reason": "above_engine_limit", "detail": detail, "count": count, "bounds": bounds}

    planned = rules.grid(_inputs(["prefill", "decode"], SMALL_LIMITS))

    assert planned["excluded"] == [
        # Twenty new tokens are a prompt too long, and so is each longest prefix with one page more.
        entry("prefill", "input_too_long", 9, {"new_tokens": [20, 20], "cached_tokens": [16, 32]}),
        # A third request is beyond the two that run at once.
        entry("prefill", "running_limit", 4, {"batch_size": [3, 3]}),
        # The pool ends the batch axis of the longer prompts at one request and their prefix at none.
        entry("prefill", "kv_pool", 4, {"cached_tokens": [16, 16], "batch_size": [2, 2]}),
        # What the pool takes from the prefill block as a whole: two pairs left out and two shortened.
        entry(
            "prefill",
            "kv_pool_cut",
            4,
            {
                "pool_tokens": 36,
                "pairs": 12,
                "dropped_pairs": 2,
                "shortened_pairs": 2,
                "whole_grid_pool_tokens": 43,
                "pool_sets_input_limit": False,
            },
        ),
        entry("decode", "running_limit", 1, {"batch_size": [3, 3]}),
        # One request can hold 20 tokens of context, two can hold 12 each in the pool.
        entry("decode", "input_too_long", 1, {"context_tokens": [21, 21]}),
        entry("decode", "kv_pool", 1, {"context_tokens": [13, 13]}),
    ]
    assert _is_json(planned)

    # A pool that holds the whole prefill block takes nothing from it.
    roomy = rules.grid(_inputs(["prefill"], SMALL_LIMITS | {"max_total_num_tokens": 1_000_000}))
    assert [found["detail"] for found in roomy["excluded"]] == ["input_too_long", "running_limit"]

    # A phase in which nothing fits is missing.
    empty = rules.grid(_inputs(["prefill", "decode"], SMALL_LIMITS | {"max_total_num_tokens": 3}))
    assert empty["points"] == [] and empty["missing_phases"] == ["prefill", "decode"]


def test_grid_of_a_points_file_is_the_grid_of_build_grid_and_excludes_nothing():
    text = json.dumps(
        {
            "schema_version": 1,
            "prefill": [{"batch_size": 2, "total_prefill_tokens": 8, "total_kv_read_tokens": 0}],
            "decode": [{"batch_size": 2, "total_kv_read_tokens": 16}],
        }
    )
    manifest = sglbench_grid.parse_points_manifest(text)
    document = sglang_request()
    digest = contract.sha256_hex(text.encode("utf-8"))
    document["workload"]["points"] = {"source": "manifest", "manifest": text, "sha256": digest}

    planned = rules.grid(rules.grid_inputs(document, dict(SMALL_LIMITS), manifest))

    built = sglbench_grid.build_grid("agg", sglbench_grid.Limits.from_mapping(SMALL_LIMITS), None, manifest)
    assert planned["points"] == built.point_dicts() and len(planned["points"]) == 2
    assert (planned["digest"], planned["source"], planned["excluded"]) == (built.digest, "manifest", [])
    assert planned["inputs"]["manifest"] == {"schema_version": 1, "prefill": [[2, 8, 0]], "decode": [[2, 16]]}
    assert _is_json(planned)
    assert rules.grid(planned["inputs"]) == planned


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (drop("caps"), "inputs must have exactly the keys"),
        (put("manifest", {"schema_version": 1, "prefill": [], "decode": []}), "a manifest is given exactly when"),
        (put("limits", [16]), "^limits must be a mapping, got list$"),
        # What the grid module refuses in a limit or in a cap is refused under the name of the input: "limits",
        # or the cap as a request names it.
        (put("limits", "page_size", 0), "^limits: page_size "),
        (
            put("caps", "prefill_new_token_samples", 1),
            "^caps.prefill_new_token_samples: prefill_max_new_token_samples must be >= 2, got 1$",
        ),
    ],
)
def test_grid_refuses_inputs_that_are_not_its_inputs(change, message):
    inputs = _inputs(["prefill"], dict(SMALL_LIMITS), dict(NO_CAPS))
    change(inputs)
    with pytest.raises(ValueError, match=message):
        rules.grid(inputs)


# -----------------------------------------------------------------------------------------------------------------
# The numbers of a step
# -----------------------------------------------------------------------------------------------------------------


def test_step_numbers_and_the_estimate_of_a_point():
    assert rules.step_numbers("prefill") == {"raw_samples": 1, "kept_indices": [0], "method": "single_sample"}
    assert rules.step_numbers("decode") == {"raw_samples": 6, "kept_indices": [2, 3, 4], "method": "upper_median"}
    assert rules.RULES.step_numbers("decode", sglang_request()) == rules.step_numbers("decode")
    with pytest.raises(ValueError, match="phase must be one of"):
        rules.step_numbers("agg")

    # FAKE times. The third to the fifth step are kept; their upper median is the value of the point.
    decode = rules.step_estimate("decode", DECODE_TIMES)
    assert decode == {
        "value": 0.05,
        "method": "upper_median",
        "sample_indices": [2, 3, 4],
        "spread": pytest.approx((0.06 - 0.04) / 0.05),
    }
    assert decode["value"] == artifact.decode_wall_time(DECODE_TIMES)
    assert rules.step_estimate("prefill", [0.25]) == {
        "value": 0.25,
        "method": "single_sample",
        "sample_indices": [0],
        "spread": None,
    }
    with pytest.raises(ValueError, match="a decode point has exactly 6 samples, got 1"):
        rules.step_estimate("decode", [0.25])


@pytest.mark.parametrize(
    "sample",
    [0.0, -0.05, float("nan"), float("inf"), 1, True, "0.05", None],
    ids=["zero", "negative", "NaN", "infinite", "an int", "a bool", "text", "null"],
)
def test_step_estimate_takes_no_sample_that_is_not_a_time(sample):
    message = r"^samples\[{index}\] must be a float in seconds, finite and above zero, got "

    with pytest.raises(ValueError, match=message.format(index=0)):
        rules.step_estimate("prefill", [sample])
    # The second decode step is not kept, and it is checked like the kept ones.
    times = list(DECODE_TIMES)
    times[1] = sample
    with pytest.raises(ValueError, match=message.format(index=1)):
        rules.step_estimate("decode", times)
