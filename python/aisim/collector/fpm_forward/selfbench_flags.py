# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the backends of the self-benchmark registry share when they read the collector's argument list of a cell.

The collector writes one list for a cell, in the flags of a vLLM worker (runner.py ``_cell_generator_overrides``), and
each backend reads it against a closed table of its own (``Backend.read_collector_flags``). Taking the list apart and
the checks of a value that every table needs are here. Each function takes ``refused`` first: how the backend words
the refusal of a cell.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Protocol

from .runtime import selfbench_contract

Refused = Callable[[str], ValueError]


class FlagRow(Protocol):
    """What a row of a table says about the form of its flag."""

    @property
    def takes_value(self) -> bool: ...


def read_words(
    refused: Refused, words: Sequence[Any], rows: Mapping[str, FlagRow], *, without_row: Callable[[str], str]
) -> Iterator[tuple[str, str | None]]:
    """The flags of an argument list in its order, each with the text of its value; None for a flag without one.

    A flag may carry its value as the next word or after ``=``. A flag without a row refuses the cell, with the reason
    that ``without_row`` gives for it, so a flag that is added to the list never goes missing unseen. So does a flag
    that is given twice: the parsers that take such a list each read the last one, and a backend would have to guess
    the same.
    """
    tokens = [str(word) for word in words]
    given: set[str] = set()
    position = 0
    while position < len(tokens):
        flag, joined, value = tokens[position].partition("=")
        position += 1
        row = rows.get(flag)
        if row is None:
            raise refused(without_row(flag))
        if flag in given:
            raise refused(f"{flag} is given twice")
        given.add(flag)
        if not row.takes_value:
            if joined:
                raise refused(f"{flag} takes no value, got {value!r}")
            yield flag, None
            continue
        if not joined:
            if position == len(tokens) or tokens[position].startswith("--"):
                raise refused(f"{flag} has no value")
            value = tokens[position]
            position += 1
        yield flag, value


def positive_int(refused: Refused, flag: str, value: str) -> int:
    if not re.fullmatch(r"[0-9]+", value) or int(value) < 1:
        raise refused(f"{flag} {value}: a positive integer is required")
    return int(value)


def whole_number(refused: Refused, flag: str, value: str) -> int:
    if not re.fullmatch(r"[0-9]+", value):
        raise refused(f"{flag} {value}: a whole number of at least 0 is required")
    return int(value)


def phases(refused: Refused, flag: str, value: str) -> list[str]:
    """``workload.phases`` of a cell, which measures one phase."""
    if value not in selfbench_contract.PHASES:
        raise refused(f"{flag} {value}: a cell measures prefill or decode")
    return [value]


def manifest_source(_flag: str, _value: str) -> str:
    """``workload.points.source`` of a cell whose list names a points file. The collector's list does so exactly when
    the cell measures the points of one. The value is where Dynamo's vLLM worker reads the file in the pod, and the
    request carries the text of the file itself."""
    return selfbench_contract.POINTS_MANIFEST
