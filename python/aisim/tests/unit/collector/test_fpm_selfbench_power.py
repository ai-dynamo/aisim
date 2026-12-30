# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of power under the self-benchmark API, on results no engine wrote.

The backend of every payload is ``fakeengine``, which does not exist, and every time, energy and power value
in this file is FAKE: it was typed in to exercise the checks and was never measured.
"""

from __future__ import annotations

import pytest
from collector.fpm_forward.runtime import selfbench_contract as contract

from .test_fpm_selfbench_contract import (
    prefill_point,
    rank_result,
    request_document,
)

pytestmark = pytest.mark.unit

WINDOW = 2.0  # the window length the requests of this file ask for, in seconds
GPUS = ("GPU-aaaaaaaa", "GPU-bbbbbbbb", "GPU-cccccccc", "GPU-dddddddd")
# FAKE: what each GPU spent in a window, in W ms. No two GPUs spent the same, so the mean over the GPUs of a
# cell is the reading of none of them.
ENERGY_WMS = dict(zip(GPUS, (700_000.0, 850_000.0, 900_000.0, 1_000_000.0), strict=True))


# -----------------------------------------------------------------------------------------------------------------
# Builders
# -----------------------------------------------------------------------------------------------------------------


def power_request(dp=1, window=WINDOW, **kwargs):
    """A request that asks for a power window."""
    document = request_document(dp=dp, **kwargs)
    document["measurement"] = {"power_window_seconds": window}
    return document


def measured_power(point, gpus=GPUS[:2], window_s=2.5, iterations=50, step_time=0.05):
    """The block of a rank that measured the window of ``point``: FAKE energy of ``ENERGY_WMS`` over 2.5 s.

    The first two GPUs spent 700 J and 850 J, which is 280 W and 340 W, and 310 W as the mean of the two.
    """
    decode = point["point_type"] == "decode"
    return {
        "status": "measured",
        "unavailable_reason": None,
        "gpu_energy": [{"gpu_uuid": gpu, "energy_wms": ENERGY_WMS[gpu]} for gpu in gpus],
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


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(powered_rank, id="one rank on two GPUs"),
        pytest.param(lambda: powered_rank(unavailable=(2,)), id="measured and unavailable points in one run"),
    ],
)
def test_a_result_of_a_request_with_a_power_window_holds_a_power_block_in_every_step_record(build):
    payload = build()

    contract.validate_result(payload)

    blocks = [fpm["power"] for row in payload["results"] for fpm in row["fpms"]]
    assert blocks and all(set(block) == set(contract.POWER_KEYS) for block in blocks)


POWER = "result.results[0].fpms[0].power"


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


# -----------------------------------------------------------------------------------------------------------------
# The fact of a cell that says whether its request asks for a power window
# -----------------------------------------------------------------------------------------------------------------


def test_the_power_window_is_a_fact_a_capability_rule_can_depend_on():
    assert contract.request_facts(request_document())["power_window"] is False
    assert contract.request_facts(power_request())["power_window"] is True
    with pytest.raises(ValueError, match="power_window"):
        contract.capability_facts(power_window=1)
