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


def selfbench_backend(name: object) -> Backend | None:
    """The backend of ``BACKENDS`` that ``name`` names, or None.

    None stands for the path outside the contract: ``vllm``, ``trtllm``, no backend at all and a name nobody
    knows. Nothing is refused here and nothing is raised; a caller that must refuse an unknown backend does so
    itself, with its own text.
    """
    return BACKENDS.get(name) if isinstance(name, str) else None
