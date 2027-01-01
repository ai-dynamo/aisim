# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of ``selfbench_entries`` with the table of a second backend, which is FAKE and named so.

The table of SGLang and every text of it are held by ``test_fpm_selfbench_entries``. The table here asks for what
SGLang does not use: a state switch with two words, a value that gives way to every option, a second leading field,
a rule that reads what is asked of the state, and the layers with a recurrent state.
"""

from __future__ import annotations

import argparse

import pytest
from collector.fpm_forward import selfbench_entries as entries
from collector.fpm_forward.config import FPMCollectionOptions
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.selfbench_api import (
    CHANNEL_COLLECTOR,
    CHANNEL_EXTRA_ENV,
    CHANNEL_POD_COMMAND,
    CHANNEL_POD_SPEC,
    OperatorEntry,
)

pytestmark = pytest.mark.unit

STATE = "state.decode_context"
CONTENT = entries.CONTENT_FIELD
PREFILL, DECODE = contract.PHASE_PREFILL, contract.PHASE_DECODE
WARMUP, WORD, ADDRESS = "DYN_BENCH_KV_WARMUP", "DYN_BENCH_PREFILL_CONTENT", "DYN_BENCH_KV_WARMUP_DATASET"
CAP, MODE = "DYN_BENCHMARK_MAX_BATCH_SIZE", "DYN_BENCHMARK_MODE"


def _real_context(context: entries.Context) -> bool | None:
    """Whether the decode contexts of the cell can be real, None where the switch holds no value."""
    kind = context.kind
    if kind.phase != DECODE or not (kind.expert_layers or kind.state_layers):
        return False
    asked = context.asked[STATE]
    return None if asked is None else asked != contract.STATE_SYNTHETIC


def _content(name, row, value, context):
    decision = entries.content_entry(name, row, value, context)
    if decision.value == contract.CONTENT_SEEDED_TOKEN_IDS and _real_context(context):
        return entries.IGNORED
    return decision


def _sends_text(context):
    if context.content == contract.CONTENT_DATASET_TEXT:
        return True
    return _real_context(context)


TABLE = entries.EntryTable(
    cell="a FAKE cell",
    rows={
        MODE: entries.Entry(entries.without_effect),
        CAP: entries.cap_row("decode_max_batch_size", 2, DECODE, carrier=entries.CAP_WITHOUT_EFFECT_CARRIER),
        WORD: entries.Entry(_content, field=CONTENT),
        WARMUP: entries.Entry(
            entries.state_entry,
            field=STATE,
            words=dict.fromkeys(entries.STATE_ON_WORDS, contract.AUTO)
            | dict.fromkeys(entries.STATE_OFF_WORDS, contract.STATE_SYNTHETIC),
            why="its value is no word of the switch",
            way="Set it to on or off",
            gives_way=lambda value, _option: value == contract.AUTO,
        ),
        ADDRESS: entries.dataset_row(entries.dataset_address_entry, "uri"),
    },
    collector_caps={(phase, smoke, False): entries.caps() for phase in (PREFILL, DECODE) for smoke in (False, True)},
    cap_names={"decode_max_batch_size": "FAKE_batch"},
    sends_text=_sends_text,
    command_way="Remove the FAKE key",
    options="--fpm-content or --fpm-engine-option",
    leading_fields=(STATE, CONTENT),
)


def _read(given: dict[str, str | None], option_values=None, *, phase=DECODE, expert=False, state=False):
    kind = entries.Kind(phase, entries.caps(), False, expert, state)
    listed = [OperatorEntry(CHANNEL_EXTRA_ENV, name, value) for name, value in given.items()]
    return entries.read_entries(TABLE, listed, kind, option_values or {})


@pytest.mark.parametrize(
    ("word", "option", "taken", "problems"),
    [
        ("on", None, {STATE: contract.AUTO}, 0),
        ("OFF", None, {STATE: contract.STATE_SYNTHETIC}, 0),
        ("on", contract.STATE_REAL, {}, 0),
        ("on", contract.STATE_SYNTHETIC, {}, 0),
        ("off", contract.STATE_SYNTHETIC, {STATE: contract.STATE_SYNTHETIC}, 0),
        ("off", contract.STATE_REAL, {STATE: contract.STATE_SYNTHETIC}, 1),
    ],
)
def test_a_value_gives_way_to_an_option_where_its_row_says_so(word, option, taken, problems):
    found = _read({WARMUP: word}, {} if option is None else {STATE: option})

    assert (found.taken, len(found.problems)) == (taken, problems)
    # An entry that gives way is not taken, and it is not named as one without an effect either.
    assert found.ignored == ()
    assert found.consumed == ((WARMUP,) if taken else ())


def test_a_state_word_that_the_row_does_not_hold_is_refused_with_the_texts_of_the_row():
    assert _read({WARMUP: "maybe"}).problems == (
        f"{CHANNEL_EXTRA_ENV} sets {WARMUP}: its value is no word of the switch. Set it to on or off.",
    )


@pytest.mark.parametrize("model", ["expert", "state"])
def test_a_rule_reads_what_is_asked_of_the_leading_fields_before_its_own(model):
    seeded = {CONTENT: contract.CONTENT_SEEDED_TOKEN_IDS}
    # The order of the entries is not the order of the fields.
    on, off = {WORD: "random", WARMUP: "on"}, {WORD: "random", WARMUP: "off"}

    found = _read(on, **{model: True})
    assert found.taken == {STATE: contract.AUTO}
    assert [entry.name for entry in found.ignored] == [WORD]
    assert _read(off, **{model: True}).taken == {STATE: contract.STATE_SYNTHETIC, **seeded}
    assert _read(on, phase=PREFILL, **{model: True}).taken == {STATE: contract.AUTO, **seeded}
    assert _read(on).taken == {STATE: contract.AUTO, **seeded}
    # An option decides before the entry of its field.
    assert _read(on, {STATE: contract.STATE_SYNTHETIC}, **{model: True}).taken == seeded


def test_the_dataset_is_read_by_the_answer_of_the_table():
    dataset = {entries.DATASET_FIELD: {"uri": "/FAKE/text.json", "sha256": None, "cache_dir": None}}
    address = {ADDRESS: "/FAKE/text.json"}

    assert _read(address, expert=True).taken == dataset
    assert _read(address, state=True).taken == dataset
    assert [entry.name for entry in _read(address).ignored] == [ADDRESS]
    assert _read(address, {STATE: contract.STATE_SYNTHETIC}, expert=True).taken == {}
    # The switch holds no value, so nothing is known of the dataset.
    undecided = _read(address | {WARMUP: None}, expert=True).undecided
    assert [entry.name for entry in undecided] == [ADDRESS, WARMUP]


def test_the_texts_name_the_cells_of_the_table():
    kind = entries.Kind(DECODE, entries.caps(), False, False)
    listed = [
        OperatorEntry(CHANNEL_POD_COMMAND, "args", None),
        OperatorEntry(CHANNEL_POD_SPEC, MODE, None),
        OperatorEntry(CHANNEL_COLLECTOR, CAP, None),
        OperatorEntry(CHANNEL_EXTRA_ENV, CAP, "1"),
    ]

    assert entries.read_entries(TABLE, listed, kind, {}).problems == (
        f"{CHANNEL_POD_COMMAND} sets args: the collector writes the whole command of a FAKE cell from the request of "
        "the cell, and takes no word of it from the pod spec. Remove the FAKE key.",
        f"{CHANNEL_POD_SPEC} sets {MODE}: a FAKE cell takes no setting from the pod spec. Remove it; a setting that "
        "a FAKE cell takes is given as an entry of K8sConfig.extra_env or by --fpm-content or --fpm-engine-option.",
        f"{CHANNEL_COLLECTOR} sets {CAP}: a cell on Slurm inherits it, and a FAKE cell reads no such variable. Unset "
        "it before the collector is started; an entry of K8sConfig.extra_env under the same name has no effect on "
        "a FAKE cell.",
        f"{CHANNEL_EXTRA_ENV} sets {CAP}: sample caps: FAKE_batch must be >= 2. Give a whole number of at least 2, "
        "or remove it.",
    )


def test_a_plan_names_the_entries_without_an_effect_with_the_cells_of_the_table():
    listed = [OperatorEntry(CHANNEL_EXTRA_ENV, MODE, "agg"), OperatorEntry(CHANNEL_EXTRA_ENV, CAP, "4")]
    options = FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=1))

    assert entries.check_plan_entries(TABLE, listed, options=options, smoke=False, expert_layers=False) == (
        f"fpm_forward: no effect on a FAKE cell: {CHANNEL_EXTRA_ENV} sets {MODE}, {CAP} (in a prefill cell). A FAKE "
        "cell reads none of them, and the result of a cell names each one its pod held.",
    )
