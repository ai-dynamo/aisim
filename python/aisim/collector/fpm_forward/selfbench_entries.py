# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How a backend of the self-benchmark reads what an operator sets under the names that a request replaces.

The launcher in the pod reads none of the variables of ``selfbench_contract.RETIRED_ENV_NAMES``: the request of
a cell holds what they stood for. A backend says what each name is for its cells in a table of its own
(``EntryTable``), with one row (``Entry``) for each name: the value goes into the request, the entry has no
effect, or it refuses the cell. This module applies the table to a whole plan (``check_plan_entries``) and to
one cell (``read_cell_entries``) and holds the texts and the rules that the tables have in common. A rule that
only one backend has stays with that backend, as a function of the same form.

The module loads with the collector alone: ``selfbench_api``, the contract and the content module of
``runtime/``.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

from .runtime import selfbench_content, selfbench_contract
from .selfbench_api import (
    CHANNEL_COLLECTOR,
    CHANNEL_EXTRA_ENV,
    CHANNEL_POD_COMMAND,
    CHANNEL_POD_SPEC,
    EntryReading,
    OperatorEntry,
)

if TYPE_CHECKING:
    from .config import FPMCollectionOptions
    from .planner import FPMCell, FPMCollectionPlan

CAP_PREFIX = "workload.points.caps."
CONTENT_FIELD = "content.source"
DATASET_FIELD = "content.dataset"
# The keys of the text dataset of a request (runtime/selfbench_contract.py ``_DATASET_FIELDS``).
_DATASET_KEYS = ("uri", "sha256", "cache_dir")
# What a switch says after the blanks at its ends are dropped, in lower case.
_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off"})
# What a state switch says, in lower case. The collector takes no other word of either switch when it loads
# the deployment inputs (config.py ``with_kv_warmup_defaults``).
STATE_ON_WORDS = ("on", "1", "true")
STATE_OFF_WORDS = ("off", "0", "false")
# The two content words of an entry and the content of a request that each one is.
CONTENT_WORDS = {
    "random": selfbench_contract.CONTENT_SEEDED_TOKEN_IDS,
    "sharegpt_chain": selfbench_contract.CONTENT_DATASET_TEXT,
}
# The digest of a file as a request holds it (runtime/selfbench_contract.py ``_sha256``).
_SHA256 = re.compile(r"[0-9a-f]{64}")
# The one name of the two that ask for unequal requests of a point which decides when both are set.
_IMBALANCED_NAME = "DYN_FPM_BENCH_COLLECT_IMBALANCED"

SHELL_REFUSED = "refused"
SHELL_NOTICE = "notice"
# How a setting is given that the environment of the collector must not carry, by the words that end the
# refusal of such a variable; ``{cell}`` stands for the cells of the table (``EntryTable.cell``). A cap that a
# kind of cell takes from an entry has ``CAP_CARRIER``. A cap that no kind of cell takes from an entry has
# ``CAP_WITHOUT_EFFECT_CARRIER``, whose words send the operator to no entry.
NO_SETTING = "{cell} has no such setting"
CAP_CARRIER = "the cap is given as an entry of K8sConfig.extra_env under the same name"
CAP_WITHOUT_EFFECT_CARRIER = "an entry of K8sConfig.extra_env under the same name has no effect on {cell}"
SEED_CARRIER = "the seed is given by --fpm-content-seed or as an entry of K8sConfig.extra_env under the same name"
DATASET_CARRIER = (
    "the dataset of a cell that sends dataset text is given by entries of K8sConfig.extra_env under the same names"
)
LABEL_CARRIER = "the label is given as an entry of K8sConfig.extra_env under the same name"

_TAKEN = "taken"
_IGNORED_OUTCOME = "ignored"
_REFUSED_OUTCOME = "refused"
_DEFERRED_OUTCOME = "deferred"


class Decision(NamedTuple):
    """What the rule of a row says of one entry of ``K8sConfig.extra_env``."""

    outcome: str
    # Taken: what the request field of the row holds.
    value: Any = None
    # Refused: why, and what the operator does about it. Neither holds the value of the entry.
    reason: str = ""
    way: str = ""


# The entry has no effect in the cell and stays in the deployment inputs.
IGNORED = Decision(_IGNORED_OUTCOME)
# The rule needs the value of the entry, and the entry holds none.
DEFERRED = Decision(_DEFERRED_OUTCOME)


def taken(value: Any) -> Decision:
    return Decision(_TAKEN, value=value)


def refused(reason: str, way: str = "Remove it") -> Decision:
    return Decision(_REFUSED_OUTCOME, reason=reason, way=way)


class Kind(NamedTuple):
    """The kind of a cell, as far as the rule of an entry depends on it."""

    # The one phase of the cell.
    phase: str
    # The caps that the collector's argument list of the cell sets, by request field.
    collector_caps: frozenset[str]
    # Whether the cell measures the points of a points file.
    points_from_file: bool
    # Whether the model has expert layers, by the rule of the backend (``Backend.request_facts``).
    expert_layers: bool
    # Whether the model has layers with a recurrent state, for a backend whose rules ask it.
    state_layers: bool = False


class Context(NamedTuple):
    """What the rule of a row reads beside the entry."""

    table: EntryTable
    kind: Kind
    # What an option of the plan or an entry asks of each leading field of the table
    # (``EntryTable.leading_fields``): a value of the request, ``auto`` where neither says one, None where it is
    # not known because the entry holds no value or is refused, or because the field is not read yet.
    asked: Mapping[str, Any]
    # The names of the entries of ``K8sConfig.extra_env``.
    extra_env: frozenset[str]

    @property
    def content(self) -> str | None:
        """What is asked of the content of the prompts of the cell."""
        return self.asked[CONTENT_FIELD]


# Decides an entry of ``K8sConfig.extra_env``: from its name, its row, its value (None where it holds none) and
# the context of the cell.
Rule = Callable[[str, "Entry", "str | None", Context], Decision]


@dataclasses.dataclass(frozen=True)
class Entry:
    """What a variable under one retired name is for a cell of the backend (``EntryTable.rows``)."""

    # Decides an entry of ``K8sConfig.extra_env`` under the name.
    rule: Rule
    # The request field that a taken value is written to. None: no value of the name reaches a request.
    field: str | None = None
    # The name in the environment of the collector, which a cell on Slurm inherits: refused, or without an
    # effect and named in a notice.
    shell: str = SHELL_NOTICE
    # The words that end the refusal of the name in the environment of the collector.
    carrier: str = NO_SETTING
    # A cap: the smallest value the grid of the backend takes, and the phase whose grid it bounds.
    minimum: int | None = None
    phase: str | None = None
    # A granularity name: the cap of ``workload.points.caps`` that bounds the same axis.
    cap: str | None = None
    # A state switch: what the request holds for each word of it, in lower case.
    words: Mapping[str, Any] = MappingProxyType({})
    # Why the entry is refused, for a switch that a cell cannot be run with and for a word that is none of
    # ``words``, and what the operator does about such a word.
    why: str | None = None
    way: str = "Remove it"
    # Whether a taken value is left out beside an option of the plan that sets the same field, from the taken
    # value and the value of the option. None: the two must be equal.
    gives_way: Callable[[Any, Any], bool] | None = None


@dataclasses.dataclass(frozen=True)
class EntryTable:
    """What the retired names are for the cells of one backend, and the words its texts say it with."""

    # The cells of the backend with their article, as they stand inside a sentence: "an SGLang cell".
    cell: str
    # One row for each retired name, in the order of the contract. A name without a row is not read.
    rows: Mapping[str, Entry]
    # The caps of ``workload.points.caps`` that the collector's argument list of a cell sets, by the phase of the
    # cell, whether the run is a smoke run and whether the cell measures the points of a points file. A smoke
    # run takes no points file (config.py ``FPMCollectionOptions.from_args``), so the pair has no key.
    collector_caps: Mapping[tuple[str, bool, bool], frozenset[str]]
    # The name by which the grid of the backend calls each cap of ``workload.points.caps``.
    cap_names: Mapping[str, str]
    # Whether a cell reads the text dataset, from the context of the cell; None where that is not known.
    sends_text: Callable[[Context], bool | None]
    # What the operator does about a key of the command in the pod spec.
    command_way: str
    # The options that give a setting which an entry of the pod spec cannot give.
    options: str = "--fpm-content, --fpm-content-seed or --fpm-state"
    # The request fields that the rules of other rows depend on (``Context.asked``), in the order in which they
    # are read: the rule of a field sees what is asked of the fields before it. The content is always one.
    leading_fields: tuple[str, ...] = (CONTENT_FIELD,)

    @property
    def cell_at_the_start(self) -> str:
        """``cell`` as the first words of a sentence."""
        return self.cell[0].upper() + self.cell[1:]


def without_effect(_name: str, _row: Entry, _value: str | None, _context: Context) -> Decision:
    # The request, the collector's argument list or the launcher decides what the name stood for, and nothing
    # in the pod reads it.
    return IGNORED


def cap_entry(_name: str, row: Entry, value: str | None, context: Context) -> Decision:
    # A cap that the collector's list sets is the list's: the entry is not read. Every other cap is read as
    # Python reads an integer and held to the minimum of the grid. It reaches the request where the grid of
    # the cell uses it, which is a generated grid of the phase of the cap; elsewhere the request holds the
    # default of the cap.
    kind = context.kind
    if row.field in kind.collector_caps:
        return IGNORED
    if value is None:
        return DEFERRED
    way = f"Give a whole number of at least {row.minimum}, or remove it"
    try:
        number = int(value)
    except ValueError:
        return refused("its value is not an integer", way)
    if number < row.minimum:
        record_field = context.table.cap_names[row.field.removeprefix(CAP_PREFIX)]
        return refused(f"sample caps: {record_field} must be >= {row.minimum}", way)
    if kind.points_from_file or row.phase != kind.phase:
        return IGNORED
    return taken(number)


def granularity_entry(_name: str, row: Entry, _value: str | None, context: Context) -> Decision:
    return refused(
        f"it is not supported: {context.table.cell} is given the number of samples of an axis ({row.cap}) and not "
        "its step"
    )


def switch_entry(_name: str, row: Entry, value: str | None, _context: Context) -> Decision:
    # Only a word that switches it on asks for something; every other value, the empty one too, is off.
    if value is None:
        return DEFERRED
    if value.strip().lower() in _TRUE_WORDS:
        return refused(f"it is not supported: {row.why}", "Remove it, or set it to 0")
    return IGNORED


def imbalanced_entry(name: str, row: Entry, value: str | None, context: Context) -> Decision:
    # Beside an entry of the other name for unequal requests, that entry decides and this one is not read.
    if _IMBALANCED_NAME in context.extra_env:
        return IGNORED
    return switch_entry(name, row, value, context)


def boolean_entry(_name: str, row: Entry, value: str | None, _context: Context) -> Decision:
    if value is None:
        return DEFERRED
    word = value.strip().lower()
    if word in _TRUE_WORDS:
        return refused(f"it is not supported: {row.why}", "Remove it, or set it to 0")
    if word in _FALSE_WORDS:
        return IGNORED
    return refused("its value is not a boolean (1, true, yes, on, 0, false, no, off)", "Remove it, or set it to 0")


def result_file_entry(name: str, _row: Entry, _value: str | None, _context: Context) -> Decision:
    # The words of the collector for a cell of every backend (runner.py ``_cell_generator_overrides``).
    return refused(
        f"conflicting FPM environment value for {name}", "Remove it; the collector names the result file of a cell"
    )


def power_window_entry(_name: str, _row: Entry, _value: str | None, _context: Context) -> Decision:
    # The words of the collector for a cell of every backend (runner.py ``_cell_generator_overrides``).
    return refused(
        "the power window must be supplied through --fpm-measure-power",
        "Remove it; --fpm-measure-power of the plan decides whether a cell measures power",
    )


def seed_entry(name: str, _row: Entry, value: str | None, _context: Context) -> Decision:
    # The seed is text and is taken as it is given. A request holds no empty seed and no text without a UTF-8
    # form. Every other seed is held to the collector's check of that control, whose words the second refusal
    # has (config.py ``validate_collection_control``): the collector takes no control character in the seed of
    # any backend.
    if value is None:
        return DEFERRED
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        encodable = False
    else:
        encodable = True
    if not value or not encodable:
        return refused("the seed must be a non-empty UTF-8 string", "Give a seed, or remove it for the seed 0")
    from .config import validate_collection_control

    try:
        validate_collection_control(name, value)
    except ValueError as error:
        return refused(str(error), "Give a seed without a control character")
    return taken(value)


def content_entry(_name: str, _row: Entry, value: str | None, _context: Context) -> Decision:
    # The two words are read exactly as they are written.
    if value is None:
        return DEFERRED
    if not value:
        return IGNORED
    source = CONTENT_WORDS.get(value)
    if source is None:
        return refused(
            "the launcher does not support its value (accepted: " + ", ".join(CONTENT_WORDS) + ")",
            "Give one of the two words, or --fpm-content",
        )
    return taken(source)


def pool_tag_entry(_name: str, _row: Entry, value: str | None, _context: Context) -> Decision:
    if value is None:
        return DEFERRED
    return refused("it is not supported") if value else IGNORED


def unsupported_entry(_name: str, _row: Entry, _value: str | None, _context: Context) -> Decision:
    return refused("it is not supported")


def state_entry(_name: str, row: Entry, value: str | None, _context: Context) -> Decision:
    # The words of the row are read in lower case, and every other word is refused with the texts of the row.
    if value is None:
        return DEFERRED
    word = value.lower()
    if word in row.words:
        return taken(row.words[word])
    return refused(row.why, row.way)


def _dataset_value(value: str | None, context: Context) -> Decision | None:
    """What holds for each of the three dataset names before its value is read; None for a value to read.

    Only a cell that sends dataset text reads the dataset (``EntryTable.sends_text``). In every other cell the
    entry has no effect and its value is not looked at. An empty value sets nothing. A value that holds a NUL
    character is refused: the pod could not open a path with one, and no variable could carry it.
    """
    sends_text = context.table.sends_text(context)
    if sends_text is None:
        return DEFERRED
    if not sends_text:
        return IGNORED
    if value is None:
        return DEFERRED
    if not value:
        return IGNORED
    if "\x00" in value:
        return refused("its value holds a NUL character", "Give the value without it")
    return None


def dataset_address_entry(_name: str, _row: Entry, value: str | None, context: Context) -> Decision:
    # The address is taken as it is given, and the request of every cell holds it in clear. So it is refused
    # in the forms that could carry a secret (runtime/selfbench_content.py ``dataset_address_secret``, which
    # says what they are; the launch in the pod holds its request to the same rule).
    decided = _dataset_value(value, context)
    if decided is not None:
        return decided
    form = selfbench_content.dataset_address_secret(value)
    way = "Put the file into the pod and give its path, or put it into the cache folder under its own name and "
    if form == selfbench_content.ADDRESS_AFTER_WHITE_SPACE:
        return refused(
            "the address of the dataset starts with white space, behind which an address with a scheme would be "
            "read as a path",
            "Give the value without the white space in front of it",
        )
    if form == selfbench_content.ADDRESS_WITH_QUERY:
        return refused(
            "the address of the dataset carries a query string, which the request of every cell would hold in clear",
            way + "give the address without the query string",
        )
    if form == selfbench_content.ADDRESS_WITH_USER:
        return refused(
            "the address of the dataset carries user information before the host, which the request of every "
            "cell would hold in clear",
            way + "give the address without the user information",
        )
    return taken(value)


def dataset_digest_entry(_name: str, _row: Entry, value: str | None, context: Context) -> Decision:
    decided = _dataset_value(value, context)
    if decided is not None:
        return decided
    if _SHA256.fullmatch(value) is None:
        return refused(
            "its value is not a SHA-256 as a request holds it: 64 hexadecimal digits in lower case",
            "Give the digest in that form, or remove it",
        )
    return taken(value)


def dataset_folder_entry(_name: str, _row: Entry, value: str | None, context: Context) -> Decision:
    return _dataset_value(value, context) or taken(value)


def label_entry(_name: str, _row: Entry, value: str | None, _context: Context) -> Decision:
    if value is None:
        return DEFERRED
    if not value:
        return refused("its value is empty", "Give a label, or remove it")
    return taken(value)


def port_entry(name: str, _row: Entry, value: str | None, _context: Context) -> Decision:
    # The port of the metrics endpoint is a public control of the collector, which the gate exports for a cell
    # of every backend (selfbench_host.py ``_write_runtime_environment``). Nothing in the pod reads it.
    # A value that the entry holds is held to the collector's check of that control, whose words the refusal
    # has (config.py ``validate_collection_control``): the collector starts no cell of any backend with
    # another port. A reference holds no value here, and the same check meets its variable when the collector
    # reads it for a cell (config.py ``resolve_archived_generator_overrides``).
    if value is not None:
        from .config import validate_collection_control

        try:
            validate_collection_control(name, value)
        except ValueError as error:
            return refused(str(error), "Give a port from 1 through 65535, or remove it")
    return IGNORED


def cap_row(name: str, minimum: int, phase: str, *, carrier: str = CAP_CARRIER) -> Entry:
    return Entry(
        cap_entry,
        field=CAP_PREFIX + name,
        shell=SHELL_REFUSED,
        carrier=carrier,
        minimum=minimum,
        phase=phase,
    )


def granularity_row(cap: str) -> Entry:
    return Entry(granularity_entry, shell=SHELL_REFUSED, cap=cap)


def dataset_row(rule: Rule, key: str) -> Entry:
    return Entry(rule, field=f"{DATASET_FIELD}.{key}", shell=SHELL_REFUSED, carrier=DATASET_CARRIER)


def caps(*names: str) -> frozenset[str]:
    """The request fields of the caps ``names``, as ``EntryTable.collector_caps`` holds them."""
    return frozenset(CAP_PREFIX + name for name in names)


# Why a key of the command in the pod spec is refused (``CHANNEL_POD_COMMAND``). The command of a cell is rendered
# from its request alone (``Backend.render``), so a cell that was rendered with such a key would run the command
# of the cell without it. The key is refused for being there, whatever its list asks for, so the sentence is the
# same for every list.
_COMMAND_REASON = (
    "the collector writes the whole command of {cell} from the request of the cell, and "
    "takes no word of it from the pod spec"
)

# The line of ``check_plan_entries`` for the entries of one channel that have no effect: the channel and the
# names, joined by a comma and a blank. A name that has no effect in the cells of one phase only is followed by
# the words of that phase.
_PLAN_NOTICE = (
    "fpm_forward: no effect on {cell}: {channel} sets {names}. {start} reads none of them, and the "
    "result of a cell names each one its pod held."
)
_PHASE_WORDS = {
    selfbench_contract.PHASE_PREFILL: " (in a prefill cell)",
    selfbench_contract.PHASE_DECODE: " (in a decode cell)",
}
# The line of ``cell_notice`` for the entries of one channel that have no effect on a cell: the cell, the channel
# and the names, joined by a comma and a blank.
_CELL_NOTICE = (
    "cell {cell_id}: no effect on this cell: {channel} sets {names}. {start} reads none of them, and its "
    "result names each one its pod held."
)


class Outcome(NamedTuple):
    """What ``read_entries`` found of the entries of one kind of cell."""

    # What the taken entries give a request, by request field.
    taken: dict[str, Any]
    # The names of the taken entries.
    consumed: tuple[str, ...]
    # The entries without an effect, and those whose rule needs a value that they do not hold.
    ignored: tuple[OperatorEntry, ...]
    undecided: tuple[OperatorEntry, ...]
    # One sentence for each refused entry, in the order they were found, each once.
    problems: tuple[str, ...]


def _problem(channel: str, name: str, reason: str, way: str) -> str:
    return f"{channel} sets {name}: {reason}. {way}."


def read_entries(
    table: EntryTable, entries: Sequence[OperatorEntry], kind: Kind, option_values: Mapping[str, Any]
) -> Outcome:
    """Read the variables an operator sets under retired names for a cell of ``kind``, by ``table``, and the keys
    of the command that the pod spec holds.

    ``option_values`` is what the options of the plan ask of the request
    (``FPMCollectionOptions.selfbench_request``). A variable under a name without a row is not read. In this
    order:

    1. Every entry of the pod spec and every entry of a backend policy is refused by its name, in the order the
       entries stand in: a variable under a retired name, and a key of the command (``CHANNEL_POD_COMMAND``),
       whose sentence gives the same reason in the inputs of the campaign and in a backend policy. A cell takes
       a setting from ``K8sConfig.extra_env`` of the campaign and from the options alone, and its command from
       its request.
    2. A variable of the collector's environment is refused by its name where the row says so, and has no
       effect otherwise.
    3. Each leading field of the table, the content of the cell among them, is the option where one is given,
       else what the entry of the field says, else the backend's choice.
    4. Every entry of ``K8sConfig.extra_env`` is decided by the rule of its row: its value is taken for the
       request field of the row, it has no effect, it is refused, or it is left undecided because the rule
       needs a value that the entry does not hold.
    5. A taken value and an option of the plan that set one request field must be equal, except where the row
       says that the value gives way to the option (``Entry.gives_way``): the entry is then not taken, and the
       request keeps the word of the option.
    6. The three dataset names give the one field ``content.dataset``.

    No sentence of ``problems`` holds the value of an entry.
    """
    from .config import SELFBENCH_PLAN_FIELDS

    cell = table.cell
    known = [(entry, table.rows[entry.name]) for entry in entries if entry.name in table.rows]
    problems: list[str] = []
    ignored: list[OperatorEntry] = []
    undecided: list[OperatorEntry] = []
    for entry in entries:
        if entry.channel == CHANNEL_POD_COMMAND:
            channel = f"{entry.channel} of the backend policy" if entry.policy else entry.channel
            problems.append(_problem(channel, entry.name, _COMMAND_REASON.format(cell=cell), table.command_way))
        elif entry.name not in table.rows:
            continue
        elif entry.policy:
            problems.append(
                _problem(
                    f"{entry.channel} of the backend policy",
                    entry.name,
                    "the backend policy of a cell sets no variable that the request of the cell replaces",
                    "Remove it",
                )
            )
        elif entry.channel == CHANNEL_POD_SPEC:
            problems.append(
                _problem(
                    entry.channel,
                    entry.name,
                    f"{cell} takes no setting from the pod spec",
                    f"Remove it; a setting that {cell} takes is given as an entry of K8sConfig.extra_env or by "
                    f"{table.options}",
                )
            )
    for entry, row in known:
        if entry.policy or entry.channel != CHANNEL_COLLECTOR:
            continue
        if row.shell == SHELL_REFUSED:
            problems.append(
                _problem(
                    entry.channel,
                    entry.name,
                    f"a cell on Slurm inherits it, and {cell} reads no such variable",
                    f"Unset it before the collector is started; {row.carrier.format(cell=cell)}",
                )
            )
        else:
            ignored.append(entry)

    of_extra_env = [(entry, row) for entry, row in known if not entry.policy and entry.channel == CHANNEL_EXTRA_ENV]
    names = frozenset(entry.name for entry, _row in of_extra_env)
    asked: dict[str, Any] = dict.fromkeys(table.leading_fields)
    for field in table.leading_fields:
        # A rule reads what is asked of the fields before its own, and nothing of its own yet.
        context = Context(table, kind, dict(asked), names)
        asked[field] = option_values.get(field, selfbench_contract.AUTO)
        if field in option_values:
            continue
        for entry, row in of_extra_env:
            if row.field == field:
                said = row.rule(entry.name, row, entry.value, context)
                asked[field] = {_TAKEN: said.value, _IGNORED_OUTCOME: selfbench_contract.AUTO}.get(said.outcome)
    context = Context(table, kind, asked, names)

    given: dict[str, tuple[OperatorEntry, Any]] = {}
    for entry, row in of_extra_env:
        decision = row.rule(entry.name, row, entry.value, context)
        if decision.outcome == _TAKEN:
            if (
                row.gives_way is not None
                and row.field in option_values
                and row.gives_way(decision.value, option_values[row.field])
            ):
                continue
            given[row.field] = (entry, decision.value)
        elif decision.outcome == _IGNORED_OUTCOME:
            ignored.append(entry)
        elif decision.outcome == _DEFERRED_OUTCOME:
            undecided.append(entry)
        else:
            problems.append(_problem(entry.channel, entry.name, decision.reason, decision.way))

    options = {field: option for _name, field, option in SELFBENCH_PLAN_FIELDS}
    for field, (entry, value) in given.items():
        if field in option_values and option_values[field] != value:
            problems.append(
                f"{entry.channel} sets {entry.name}, and {options[field]} gives {field} of the request another "
                "value. Give the setting once."
            )

    values = {field: value for field, (_entry, value) in given.items()}
    dataset = {key: values.pop(f"{DATASET_FIELD}.{key}", None) for key in _DATASET_KEYS}
    if any(value is not None for value in dataset.values()):
        values[DATASET_FIELD] = dataset
    return Outcome(
        taken=values,
        consumed=tuple(entry.name for entry, _value in given.values()),
        ignored=tuple(ignored),
        undecided=tuple(undecided),
        problems=tuple(dict.fromkeys(problems)),
    )


def check_plan_entries(
    table: EntryTable,
    entries: Sequence[OperatorEntry],
    *,
    options: FPMCollectionOptions,
    smoke: bool,
    expert_layers: bool,
    state_layers: bool = False,
) -> tuple[str, ...]:
    """Hold the variables an operator sets under retired names to ``table``, for a whole plan.

    ``entries`` are those variables, each with its channel; a reference to a variable of the caller and a
    variable of the collector's environment hold no value. A key of the command that the pod spec holds
    (``CHANNEL_POD_COMMAND``) comes with them and refuses the plan. They are read by ``read_entries`` once for
    each kind of cell that the plan can hold: one for each phase of the options, with the caps that the
    collector's list of such a cell sets (``EntryTable.collector_caps``, by ``smoke`` and by whether the options
    hold a points file) and with the backend's answers on the layers of the model, as ``read_cell_entries``
    reads them for one cell. The plan is refused for an entry that any of those kinds refuses, whichever cells
    a start then runs. An entry whose rule needs a value that it does not hold is neither refused nor named
    here: its cell decides it.

    Returns one line for each channel with an entry that has no effect in the cells of at least one phase,
    which names those entries; a name without an effect in one phase only is followed by that phase.
    Raises ``ValueError`` with one sentence for each refused entry, each once and in the order in which
    the kinds found them; a sentence names the channel and the name of its entry and never its value.
    A smoke run with a points file raises the text of the options for that pair.
    """
    points_from_file = options.benchmark_points_json is not None
    if smoke and points_from_file:
        raise ValueError("--fpm-benchmark-points-file cannot be combined with --smoke")
    option_values = options.selfbench_request()
    phases = options.workload_kinds
    problems: list[str] = []
    # The phases in whose cells an entry has no effect, by the channel and the name of the entry.
    no_effect: dict[tuple[str, str], set[str]] = {}
    for phase in phases:
        kind = Kind(
            phase=phase,
            collector_caps=table.collector_caps[(phase, smoke, points_from_file)],
            points_from_file=points_from_file,
            expert_layers=expert_layers,
            state_layers=state_layers,
        )
        outcome = read_entries(table, entries, kind, option_values)
        problems += outcome.problems
        for entry in outcome.ignored:
            no_effect.setdefault((entry.channel, entry.name), set()).add(phase)
    if problems:
        raise ValueError(" ".join(dict.fromkeys(problems)))
    # The channels and their names in the order in which the entries were given.
    named: dict[str, list[str]] = {}
    for entry in entries:
        found = no_effect.pop((entry.channel, entry.name), None)
        if found is None:
            continue
        words = ""
        if len(found) < len(phases):
            words = "".join(_PHASE_WORDS[phase] for phase in phases if phase in found)
        named.setdefault(entry.channel, []).append(entry.name + words)
    return tuple(
        _PLAN_NOTICE.format(cell=table.cell, start=table.cell_at_the_start, channel=channel, names=", ".join(names))
        for channel, names in named.items()
    )


def read_cell_entries(
    table: EntryTable,
    entries: Sequence[OperatorEntry],
    *,
    plan: FPMCollectionPlan,
    cell: FPMCell,
    collector_fields: Mapping[str, Any],
    expert_layers: bool,
    state_layers: bool = False,
) -> EntryReading:
    """What the variables an operator sets under retired names give ``cell``, by ``table``.

    ``entries`` are those variables and the keys of the command that the pod spec holds, each with its
    channel, and ``collector_fields`` what ``Backend.read_collector_flags`` returned for the cell. The kind of
    the cell is its phase, the caps that the collector's list sets, whether its points come from a points file
    and the backend's answers on the layers of the model; the entries are read for that kind by
    ``read_entries``, which refuses the cell for a key of the command.

    Returns the request fields of the taken entries, the names of those entries, the names of the entries
    of ``K8sConfig.extra_env`` without an effect in this cell, and the names of those whose rule needs a
    value that the entry does not hold. Raises ``ValueError`` with the cell and one sentence for each
    refused entry, which names its channel and its name and never its value.
    """
    kind = Kind(
        phase=cell.workload_kind,
        collector_caps=frozenset(field for field in collector_fields if field.startswith(CAP_PREFIX)),
        points_from_file=collector_fields["workload.points.source"] == selfbench_contract.POINTS_MANIFEST,
        expert_layers=expert_layers,
        state_layers=state_layers,
    )
    outcome = read_entries(table, entries, kind, plan.options.selfbench_request())
    if outcome.problems:
        raise ValueError(f"cell {cell.cell_id}: " + " ".join(outcome.problems))
    return EntryReading(
        request_values=outcome.taken,
        consumed=frozenset(outcome.consumed),
        ignored=frozenset(entry.name for entry in outcome.ignored if entry.channel == CHANNEL_EXTRA_ENV),
        undecided=frozenset(entry.name for entry in outcome.undecided),
    )


def cell_notice(table: EntryTable, cell: FPMCell, channel: str, names: Sequence[str]) -> str:
    """The line for the entries ``names`` of ``channel`` that have no effect on ``cell``."""
    return _CELL_NOTICE.format(
        start=table.cell_at_the_start, cell_id=cell.cell_id, channel=channel, names=", ".join(names)
    )
