# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The backends of the self-benchmark contract, and the functions that choose the path of a plan.

Shared code of the collector asks one of them for the backend and takes the path of the contract when it gets
one; for every other plan it runs the path outside the contract. No shared module chooses that path by
comparing a name. What both producers of vLLM share, and what belongs to Dynamo's worker, still goes by the
name ``vllm``.

One name can have two producers: its cells are planned and run through the contract by one of them and outside
it by the other. Such a name stands in ``BACKENDS`` and in ``OUTSIDE_THE_CONTRACT``, and the name alone does not
choose the path of its plans. The point source of the plan and of each of its cells does
(``FPMCell.point_source``), so a caller asks with what it holds: a plan (``plan_backend``), a cell
(``cell_backend``), the document of a saved plan (``saved_plan_backend``), or a name with a point source
(``producer_backend``). ``selfbench_backend`` asks by the name alone and is for a question whose answer is the
same for both producers of a name.
"""

from __future__ import annotations

from collections.abc import Mapping

from .config import POINT_SOURCE_AISIM_VLLM
from .selfbench_api import Backend
from .sglang_backend import SglangBackend
from .vllm_backend import VllmBackend

# The engines whose cells are planned and run through the contract, by the name a plan gives its backend.
BACKENDS: dict[str, Backend] = {"sglang": SglangBackend(), "vllm": VllmBackend()}

# The engines that have a self-benchmark and whose cells are planned and run outside the contract. A name that
# is in ``BACKENDS`` as well has a producer on either side.
OUTSIDE_THE_CONTRACT: tuple[str, ...] = ("vllm",)

# For a name with a producer on either side, the point source of the cells that run through the contract. A
# name of ``BACKENDS`` alone has no entry: every cell of it runs through the contract, whatever point source
# it holds.
CONTRACT_POINT_SOURCES: dict[str, str] = {"vllm": POINT_SOURCE_AISIM_VLLM}


def selfbench_backend(name: object) -> Backend | None:
    """The backend of ``BACKENDS`` that ``name`` names, or None.

    None stands for the path outside the contract: ``vllm``, ``trtllm``, no backend at all and a name nobody
    knows. Nothing is refused here and nothing is raised; a caller that must refuse an unknown backend does so
    itself, with its own text.

    A name of ``OUTSIDE_THE_CONTRACT`` gives None even where ``BACKENDS`` holds it, since the name does not say
    who produces the points. A caller that holds a plan, a cell or a point source asks with that instead.
    """
    return producer_backend(name, None)


def producer_backend(name: object, point_source: object) -> Backend | None:
    """The backend that ``name`` names for the cells of ``point_source``, or None for the path outside the
    contract.

    The name is asked first. The point source counts for a name of ``OUTSIDE_THE_CONTRACT`` alone: a cell of
    another backend can hold the point source of Dynamo's vLLM worker, and it says nothing there.
    """
    if not isinstance(name, str):
        return None
    if name in OUTSIDE_THE_CONTRACT and (point_source is None or point_source != CONTRACT_POINT_SOURCES.get(name)):
        return None
    return BACKENDS.get(name)


def plan_backend(plan: object) -> Backend | None:
    """The backend that the cells of ``plan`` run through, or None for the path outside the contract.

    The options of a plan name its point source. The identity that is read back of a saved plan keeps a few
    options only (runtime_memory.py ``saved_plan_identity``), so its cells answer: every cell of a plan has the
    same point source. A plan that names none, as a stand-in does, is one of the path outside the contract
    where its name has a producer there.
    """
    point_source = getattr(getattr(plan, "options", None), "point_source", None)
    if point_source is None:
        cells = getattr(plan, "cells", None) or ()
        point_source = next((getattr(cell, "point_source", None) for cell in cells), None)
    return producer_backend(getattr(plan, "backend", None), point_source)


def cell_backend(name: object, cell: object) -> Backend | None:
    """The backend that ``cell`` of a plan of the backend ``name`` runs through, or None for the path outside
    the contract. A cell does not hold the name of its backend."""
    return producer_backend(name, getattr(cell, "point_source", None))


def saved_plan_backend(saved: object) -> Backend | None:
    """``plan_backend`` for the document of a saved plan (``FPMCollectionPlan.to_dict``).

    Nothing of the document is validated here, so a document of any shape gives an answer.
    """
    if not isinstance(saved, Mapping):
        return None
    options = saved.get("options")
    point_source = options.get("point_source") if isinstance(options, Mapping) else None
    return producer_backend(saved.get("backend"), point_source)


def selfbench_backend_names() -> tuple[str, ...]:
    """The name of every backend that has a self-benchmark, sorted: ``BACKENDS`` and ``OUTSIDE_THE_CONTRACT``.

    A text that tells an operator which backends an FPM collection takes builds its list here, and so does a
    check that refuses every other backend: a backend that joins ``BACKENDS`` is then named and accepted with
    no edit of the text or of the check.
    """
    return tuple(sorted({*BACKENDS, *OUTSIDE_THE_CONTRACT}))
