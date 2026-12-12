# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The self-service guides start the native-capture helpers in a form that runs from a virtual environment."""

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GUIDES = sorted((REPO / "docs/perf-model/fpm-self-service").glob("*.md"))


def _guide_text() -> str:
    return "\n".join(path.read_text(encoding="utf-8") for path in GUIDES)


def test_guides_do_not_run_the_helpers_as_files():
    # As a file, the helper's own directory leads sys.path and scripts/fpm_accuracy/types shadows the standard
    # library's types, which a virtual environment's interpreter has not imported yet at startup.
    as_files = re.findall(r"python3? \S*scripts/fpm_accuracy/\w+\.py", _guide_text())
    assert as_files == []


def test_the_helper_modules_the_guides_name_start(tmp_path):
    modules = sorted(set(re.findall(r"python3? -m (scripts\.fpm_accuracy\.\w+)", _guide_text())))
    assert {"scripts.fpm_accuracy.prepare_native_training", "scripts.fpm_accuracy.validate_native_capture"} <= set(
        modules
    )
    for module in modules:
        # -S: no site hook imports types before the helper runs, as in a virtual environment.
        subprocess.run(
            [sys.executable, "-S", "-m", module, "--help"],
            cwd=tmp_path,
            env={"PYTHONPATH": str(REPO)},
            check=True,
            capture_output=True,
        )
