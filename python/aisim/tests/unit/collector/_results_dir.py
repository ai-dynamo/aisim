# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Name a folder of a test as the results folder of a pod, in every module that holds the name."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

# The modules that hold ``FPM_RESULTS_DIR``. ``aisim.fpm_contract`` defines it; the runner of the collector and the
# Generator's builder of the FPM target each copy it when they are imported.
_HOLDERS = ("aisim.fpm_contract", "collector.fpm_forward.runner", "aisim.generator.builders.fpm_builder")


def redirect_results_dir(monkeypatch: pytest.MonkeyPatch, folder: Path | str) -> None:
    """Make ``folder`` the results folder of a pod until ``monkeypatch`` is undone.

    Every holder is imported before the name is set in any of them, and the name is set in each. A module that
    copies the name when it is imported would otherwise copy the folder of the test at a first import inside
    the redirect and keep it for the rest of the process, because ``monkeypatch`` restores only what it set.
    A render in a later test would then be held to the folder of this one.
    """
    holders = [importlib.import_module(name) for name in _HOLDERS]
    for holder in holders:
        monkeypatch.setattr(holder, "FPM_RESULTS_DIR", str(folder))
