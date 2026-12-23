# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The backends of the self-benchmark contract, and the one function that chooses the path of a plan.

Shared code of the collector asks ``selfbench_backend`` for the backend of a plan and takes the path of the
contract when it gets one; for every other name it runs the path outside the contract. No shared module
compares the name of a backend of this registry.
"""

from __future__ import annotations

from .selfbench_api import Backend
from .sglang_backend import SglangBackend

# The engines whose cells are planned and run through the contract, by the name a plan gives its backend.
BACKENDS: dict[str, Backend] = {"sglang": SglangBackend()}

# The engines that have a self-benchmark and whose cells are planned and run outside the contract.
OUTSIDE_THE_CONTRACT: tuple[str, ...] = ("vllm",)


def selfbench_backend(name: object) -> Backend | None:
    """The backend of ``BACKENDS`` that ``name`` names, or None.

    None stands for the path outside the contract: ``vllm``, ``trtllm``, no backend at all and a name nobody
    knows. Nothing is refused here and nothing is raised; a caller that must refuse an unknown backend does so
    itself, with its own text.
    """
    return BACKENDS.get(name) if isinstance(name, str) else None


def selfbench_backend_names() -> tuple[str, ...]:
    """The name of every backend that has a self-benchmark, sorted: ``BACKENDS`` and ``OUTSIDE_THE_CONTRACT``.

    A text that tells an operator which backends an FPM collection takes builds its list here, and so does a
    check that refuses every other backend: a backend that joins ``BACKENDS`` is then named and accepted with
    no edit of the text or of the check.
    """
    return tuple(sorted({*BACKENDS, *OUTSIDE_THE_CONTRACT}))
