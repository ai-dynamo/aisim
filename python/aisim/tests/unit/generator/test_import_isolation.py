# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generator imports without the legacy task module or the legacy command."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

# Runs in a fresh interpreter: this test session has already loaded the legacy
# modules, because tests/conftest.py imports aisim.legacy_cli.main.
_PROBE = """
import importlib
import json
import sys

for name in sys.argv[1:]:
    importlib.import_module(name)
print(json.dumps(sorted(sys.modules)))
"""


def _modules_loaded_by(*names: str) -> set[str]:
    result = subprocess.run([sys.executable, "-c", _PROBE, *names], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return set(json.loads(result.stdout.splitlines()[-1]))


def _legacy_modules(loaded: set[str]) -> list[str]:
    return sorted(
        name
        for name in loaded
        if name == "aisim.sdk.task_v2" or name == "aisim.legacy_cli" or name.startswith("aisim.legacy_cli.")
    )


@pytest.mark.parametrize(
    "module",
    [
        "aisim.generator.enumerate",
        "aisim.generator.module_bridge",
        "aisim.generator.api",
        "aisim.generator.naive",
    ],
)
def test_generator_module_imports_without_legacy_task_or_command(module: str) -> None:
    loaded = _modules_loaded_by(module)

    assert module in loaded
    assert _legacy_modules(loaded) == []


def test_legacy_task_module_still_exports_the_parallel_list_builder() -> None:
    """The old import path keeps working until the legacy SDK is removed."""
    from aisim.sdk import task_v2
    from aisim_core.sdk import parallel_lists

    assert task_v2.build_disagg_parallel_lists is parallel_lists.build_disagg_parallel_lists
