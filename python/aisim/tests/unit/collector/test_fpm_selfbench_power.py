# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of power under the self-benchmark API, on results no engine wrote.

The backend of every payload is ``fakeengine``, which does not exist, and every time, energy and power value
in this file is FAKE: it was typed in to exercise the checks and was never measured.
"""

from __future__ import annotations

import copy

import pytest
from collector.fpm_forward.runtime import selfbench_contract as contract

from .test_fpm_selfbench_contract import (
    BACKEND,
    FakeRules,
    decode_point,
    merged_result,
    prefill_point,
    rank_result,
    request_document,
)

pytestmark = pytest.mark.unit

WINDOW = 2.0  # the window length the requests of this file ask for, in seconds
GPUS = ("GPU-aaaaaaaa", "GPU-bbbbbbbb", "GPU-cccccccc", "GPU-dddddddd")


# -----------------------------------------------------------------------------------------------------------------
# Builders
# -----------------------------------------------------------------------------------------------------------------


def power_request(dp=1, window=WINDOW, **kwargs):
    """A request that asks for a power window."""
    document = request_document(dp=dp, **kwargs)
    document["measurement"] = {"power_window_seconds": window}
    return document


def measured_power(point, gpus=GPUS[:2], window_s=2.5, iterations=50, step_time=0.05, energy_wms=750_000.0):
    """The block of a rank that measured the window of ``point``: FAKE energy of 300 W per GPU over 2.5 s."""
    decode = point["point_type"] == "decode"
    return {
        "status": "measured",
        "unavailable_reason": None,
        "gpu_energy": [{"gpu_uuid": gpu, "energy_wms": energy_wms} for gpu in gpus],
        "window_s": window_s,
        "window_iterations": iterations,
        "kv_drift_tokens": iterations * point["batch_size"] if decode else 0,
        "step_wall_times_s": [step_time] * iterations if decode else None,
    }


def unavailable_power(reason="window_short"):
    """The block of a rank that could not measure the window of a point."""
    return {
        "status": "unavailable",
        "unavailable_reason": reason,
        "gpu_energy": [],
        "window_s": None,
        "window_iterations": None,
        "kv_drift_tokens": None,
        "step_wall_times_s": None,
    }


def powered_rank(document=None, dp_rank=0, gpus=GPUS[:2], points=None, unavailable=()):
    """The file of one rank of a run with a power window.

    ``unavailable`` names the benchmark ids of the points whose window the rank could not measure.
    """
    document = power_request() if document is None else document
    payload = rank_result(document, dp_rank, points)
    for row in payload["results"]:
        point = row["point"]
        missed = point["benchmark_id"] in unavailable
        row["fpms"][0]["power"] = unavailable_power() if missed else measured_power(point, gpus)
    return payload


def powered_node(dp=2, gpus_per_rank=1, unavailable=()):
    """The rank files of a run with a power window on ``dp`` ranks, and their merged file."""
    document = power_request(dp=dp)
    ranks = [
        powered_rank(document, rank, GPUS[rank * gpus_per_rank : (rank + 1) * gpus_per_rank], unavailable=unavailable)
        for rank in range(dp)
    ]
    return ranks, merged_result(ranks)


def _block(payload, row=0, rank=0):
    return payload["results"][row]["fpms"][rank]["power"]


def _with(row=0, **entries):
    """A change of the power block of the first rank of a row."""

    def change(payload):
        _block(payload, row).update(entries)

    return change


def _without(key, row=0):
    def change(payload):
        del _block(payload, row)[key]

    return change


def _whole(value, row=0):
    def change(payload):
        payload["results"][row]["fpms"][0]["power"] = value

    return change


def _no_block(payload):
    del payload["results"][1]["fpms"][0]["power"]


# -----------------------------------------------------------------------------------------------------------------
# The power block of the result contract
# -----------------------------------------------------------------------------------------------------------------

PREFILL, CACHED, DECODE = 0, 1, 2  # the rows of a default result


@pytest.mark.parametrize("rules", [None, FakeRules()], ids=["without rules", "with rules"])
@pytest.mark.parametrize(
    "build",
    [
        pytest.param(powered_rank, id="one rank on two GPUs"),
        pytest.param(lambda: powered_node()[1], id="merged file of two ranks"),
        pytest.param(lambda: powered_rank(unavailable=(1, 2, 3)), id="every block says unavailable"),
        pytest.param(lambda: powered_rank(unavailable=(2,)), id="measured and unavailable points in one run"),
        pytest.param(lambda: powered_node(unavailable=(3,))[1], id="merged file with an unavailable point"),
        pytest.param(
            lambda: powered_rank(power_request(window=0.5), points=[prefill_point(1)]),
            id="a window longer than the request asks for",
        ),
    ],
)
def test_a_result_of_a_request_with_a_power_window_holds_a_power_block_in_every_step_record(build, rules):
    payload = build()

    contract.validate_result(payload, rules)

    blocks = [fpm["power"] for row in payload["results"] for fpm in row["fpms"]]
    assert blocks and all(set(block) == set(contract.POWER_KEYS) for block in blocks)


def test_the_power_block_names_seven_keys_and_two_states():
    assert contract.POWER_KEYS == (
        "status",
        "unavailable_reason",
        "gpu_energy",
        "window_s",
        "window_iterations",
        "kv_drift_tokens",
        "step_wall_times_s",
    )
    assert contract.POWER_STATUSES == ("measured", "unavailable")
    assert set(measured_power(decode_point(1))) == set(unavailable_power()) == set(contract.POWER_KEYS)


POWER = "result.results[0].fpms[0].power"
DECODE_POWER = "result.results[2].fpms[0].power"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        # The block and the request go together, in both directions.
        (_no_block, "result.results[1].fpms[0].power: is required: the request asks for a power window of 2.0"),
        (_whole(None), f"{POWER}: must be an object"),
        (_whole([]), f"{POWER}: must be an object"),
        # Exactly the seven keys.
        *[(_without(key), f"{POWER}.{key}: is required") for key in contract.POWER_KEYS],
        (_with(power_w=300.0), f'{POWER}: unknown key "power_w"'),
        (_with(status="ok"), f'{POWER}.status: must be one of "measured", "unavailable"'),
        (_with(status=None), f"{POWER}.status: must be one of"),
        # A measured block.
        (_with(unavailable_reason="window_short"), f"{POWER}.unavailable_reason: must be null where the status is"),
        (_with(gpu_energy=[]), f"{POWER}.gpu_energy: must name at least one GPU"),
        (_with(gpu_energy=None), f"{POWER}.gpu_energy: must be a list"),
        (_with(gpu_energy=[{"gpu_uuid": GPUS[0]}]), f"{POWER}.gpu_energy[0].energy_wms: is required"),
        (
            _with(gpu_energy=[{"gpu_uuid": GPUS[0], "energy_wms": 1.0, "index": 0}]),
            f'{POWER}.gpu_energy[0]: unknown key "index"',
        ),
        (_with(gpu_energy=[{"gpu_uuid": 0, "energy_wms": 1.0}]), f"{POWER}.gpu_energy[0].gpu_uuid: must be text"),
        (
            _with(gpu_energy=[{"gpu_uuid": GPUS[0], "energy_wms": 1.0}] * 2),
            f'{POWER}.gpu_energy[1].gpu_uuid: names the GPU "{GPUS[0]}" a second time',
        ),
        (_with(gpu_energy=[{"gpu_uuid": GPUS[0], "energy_wms": 0}]), f"{POWER}.gpu_energy[0].energy_wms: must be"),
        (_with(gpu_energy=[{"gpu_uuid": GPUS[0], "energy_wms": -1.0}]), f"{POWER}.gpu_energy[0].energy_wms: must be"),
        (_with(gpu_energy=[{"gpu_uuid": GPUS[0], "energy_wms": "9"}]), f"{POWER}.gpu_energy[0].energy_wms: must be"),
        (_with(gpu_energy=[{"gpu_uuid": GPUS[0], "energy_wms": True}]), f"{POWER}.gpu_energy[0].energy_wms: must be"),
        # The window is at least as long as the request asks for.
        (_with(window_s=1.999), f"{POWER}.window_s: must be"),
        (_with(window_s=None), f"{POWER}.window_s: must be"),
        (_with(window_iterations=0), f"{POWER}.window_iterations: must be"),
        (_with(window_iterations=2.0), f"{POWER}.window_iterations: must be"),
        (_with(kv_drift_tokens=-1), f"{POWER}.kv_drift_tokens: must be"),
        (_with(kv_drift_tokens=None), f"{POWER}.kv_drift_tokens: must be"),
        (_with(kv_drift_tokens=8), f"{POWER}.kv_drift_tokens: must be 0 for a prefill point, got 8"),
    ],
)
def test_validate_result_refuses_a_power_block_that_does_not_follow_the_contract(change, message):
    payload = powered_rank()
    change(payload)

    with pytest.raises(ValueError) as caught:
        contract.validate_result(payload)

    assert str(caught.value).startswith(message), str(caught.value)


@pytest.mark.parametrize("row", [PREFILL, DECODE], ids=["prefill", "decode"])
@pytest.mark.parametrize(
    "times",
    [0.05, None, "0.05", {}, [], [0.05, "0.05"], [0.05, None], [0.05, True], [0.05, 0.0], [0.05, -0.05], [0.05] * 99],
    ids=repr,
)
def test_the_contract_does_not_hold_the_step_times_of_a_measured_power_block(times, row):
    """The reader of the power decides what a list it cannot use costs: the point's power, not its latency."""
    payload = powered_rank()
    _with(row, step_wall_times_s=times)(payload)

    contract.validate_result(payload)

    assert payload["results"][row]["fpms"][0]["power"]["step_wall_times_s"] == times


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_with(unavailable_reason=None), f"{POWER}.unavailable_reason: must be text"),
        (_with(unavailable_reason=" "), f"{POWER}.unavailable_reason: must not be blank"),
        (
            _with(gpu_energy=[{"gpu_uuid": GPUS[0], "energy_wms": 1.0}]),
            f"{POWER}.gpu_energy: must be an empty list where the status is 'unavailable'",
        ),
        (_with(gpu_energy=None), f"{POWER}.gpu_energy: must be an empty list where the status is 'unavailable'"),
        *[
            (_with(**{key: value}), f"{POWER}.{key}: must be null where the status is 'unavailable'")
            for key, value in (
                ("window_s", 2.5),
                ("window_iterations", 50),
                ("kv_drift_tokens", 0),
                ("step_wall_times_s", []),
            )
        ],
    ],
)
def test_validate_result_refuses_an_unavailable_power_block_that_holds_a_measurement(change, message):
    payload = powered_rank(unavailable=(1,))
    change(payload)

    with pytest.raises(ValueError) as caught:
        contract.validate_result(payload)

    assert str(caught.value).startswith(message), str(caught.value)


@pytest.mark.parametrize(
    "block", [measured_power(prefill_point(1)), unavailable_power(), {}], ids=["measured", "unavailable", "empty"]
)
def test_validate_result_refuses_a_power_block_in_a_result_whose_request_asks_for_no_window(block):
    payload = rank_result()
    payload["results"][0]["fpms"][0]["power"] = block

    with pytest.raises(ValueError) as caught:
        contract.validate_result(payload)

    assert str(caught.value) == f"{POWER}: must not be there: the request asks for no power window"


def test_validate_result_reads_the_window_from_the_echo_of_the_request():
    """The same blocks are held to the length each request asks for."""
    short = powered_rank(power_request(window=2.5))
    long = powered_rank(power_request(window=2.6))

    contract.validate_result(short)
    with pytest.raises(ValueError) as caught:
        contract.validate_result(long)

    assert str(caught.value).startswith(f"{POWER}.window_s: must be")
    assert _block(short) == _block(long)


def test_validate_result_reads_the_power_block_of_every_rank_of_a_merged_file():
    ranks, merged = powered_node()
    assert [fpm["dp_rank"] for fpm in merged["results"][0]["fpms"]] == [0, 1]
    contract.validate_result(merged)

    broken = copy.deepcopy(merged)
    del broken["results"][0]["fpms"][1]["power"]["window_s"]
    with pytest.raises(ValueError) as caught:
        contract.validate_result(broken)
    assert str(caught.value) == "result.results[0].fpms[1].power.window_s: is required"

    # A rank may say unavailable where another one measured: the reader of all ranks decides on the point.
    mixed = copy.deepcopy(merged)
    mixed["results"][0]["fpms"][1]["power"] = unavailable_power("nvml_error")
    contract.validate_result(mixed)


# -----------------------------------------------------------------------------------------------------------------
# The fact of a cell that says whether its request asks for a power window
# -----------------------------------------------------------------------------------------------------------------


def test_the_power_window_is_a_fact_a_capability_rule_can_depend_on():
    assert "power_window" in contract.CAPABILITY_FACTS
    assert contract.capability_facts()["power_window"] is False
    assert contract.capability_facts(power_window=True)["power_window"] is True
    assert contract.request_facts(request_document())["power_window"] is False
    assert contract.request_facts(power_request())["power_window"] is True
    with pytest.raises(ValueError, match="power_window"):
        contract.capability_facts(power_window=1)


# A made-up table: this backend measures power only for one rank, with graphs off and a window of 2 seconds.
POWER_TABLE = {
    "backend": BACKEND,
    "fields": {
        "measurement.power_window_seconds": {"values": [None, 2.0]},
        "target.layout.dp": {
            "when": {"power_window": True},
            "values": [1],
            "message": "fakeengine measures power on one rank",
        },
        "engine.graphs.policy": [
            {"when": {"power_window": True}, "values": ["disabled"], "message": "power needs graphs off"},
            {"when": {"power_window": False}, "refused_values": ["disabled"], "message": "graphs off needs power"},
        ],
    },
    "features": {},
}


@pytest.mark.parametrize(
    ("window", "dp", "graphs", "refused"),
    [
        (None, 1, "engine", []),
        (None, 2, "engine", []),
        (2.0, 1, "disabled", []),
        (2.0, 2, "disabled", [("target.layout.dp", "fakeengine measures power on one rank")]),
        (2.0, 1, "engine", [("engine.graphs.policy", "power needs graphs off")]),
        (None, 1, "disabled", [("engine.graphs.policy", "graphs off needs power")]),
        (3.0, 1, "disabled", [("measurement.power_window_seconds", None)]),
    ],
)
def test_a_capability_table_says_which_cells_a_backend_measures_power_for(window, dp, graphs, refused):
    document = power_request(dp=dp, window=window)
    document["engine"]["graphs"] = {"policy": graphs}

    refusals = contract.request_refusals(POWER_TABLE, document)

    assert [refusal["field"] for refusal in refusals] == [field for field, _text in refused]
    for refusal, (_field, text) in zip(refusals, refused, strict=True):
        if text is not None:
            assert refusal["message"] == text
    # The planner's question about one field gives the same answer from plan values.
    facts = contract.capability_facts(ranks=dp, power_window=window is not None)
    asked = contract.capability_refusal(POWER_TABLE, "target.layout.dp", dp, facts)
    assert (asked is not None) == any(field == "target.layout.dp" for field, _text in refused)
