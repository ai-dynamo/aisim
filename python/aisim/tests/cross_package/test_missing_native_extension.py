# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An install without the compiled extension fails with the fix, not with a bare import error."""

import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit


def test_a_missing_compiled_extension_names_the_install_fix():
    # Every aisim command imports the estimators first, so --help shows what such an install sees.
    program = "import sys; sys.modules['aisim._runtime'] = None; from aisim.main import main; main(['--help'])"
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)

    assert result.returncode != 0
    last = result.stderr.strip().splitlines()[-1]
    assert last.startswith("ImportError: AISim's compiled extension aisim._runtime cannot be imported.")
    assert "docs/getting-started/installation.md#use-current-source" in last
