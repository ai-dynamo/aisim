# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command identity shared by the canonical CLI and its compatibility alias."""

from __future__ import annotations

import os
import sys

DISTRIBUTION = "aisim"
COMMANDS = ("aisim", "aisimulate")
# Console scripts have a recognizable argv[0]; private worker modules do not.
PROGRAM_ENVIRONMENT = "_AISIM_PROG"


def program_name(argv0: str | None = None) -> str:
    """Preserve console/module invocation names across supervised workers."""
    raw = sys.argv[0] if argv0 is None else argv0
    path = (raw or "").replace("\\", "/").split("/")
    name = path[-1]
    for suffix in ("-script.py", ".exe"):
        name = name.removesuffix(suffix)
    if name in COMMANDS:
        return name
    # `python -m aisim` is its own invocation: it does not take the command
    # name that a parent process was started with.
    main = sys.modules.get("__main__")
    spec = getattr(main, "__spec__", None)
    module_name = getattr(spec, "name", "") or ""
    prefix, _, suffix = module_name.partition(".")
    if prefix == DISTRIBUTION and suffix in {"__main__", "main", "supervision"}:
        return DISTRIBUTION
    inherited = os.environ.get(PROGRAM_ENVIRONMENT)
    if inherited in COMMANDS:
        return inherited
    return DISTRIBUTION
