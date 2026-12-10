# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The installed-layout verifier rejects an installation that still provides removed names."""

from __future__ import annotations

from importlib.metadata import PackagePath
from types import SimpleNamespace

import pytest
from tools import verify_installed_package_layers as verifier

pytestmark = pytest.mark.unit

# AISim 0.15.0 is the last release that ships the `aisimulate` and `aisimulate_core` import aliases.
ALIAS_PACKAGES = ["aisimulate", "aisimulate_core"]


@pytest.mark.parametrize("package", ALIAS_PACKAGES)
def test_installed_verifier_rejects_alias_package_files(monkeypatch, package):
    files = [PackagePath("aisim/__init__.py"), PackagePath(f"{package}/__init__.py")]
    monkeypatch.setattr(verifier, "_require_distribution_files", lambda name, required: None)
    monkeypatch.setattr(verifier.importlib.metadata, "distribution", lambda name: SimpleNamespace(files=files))

    with pytest.raises(RuntimeError, match=r"forbidden files") as error:
        verifier._verify_payload()
    assert f"{package}/__init__.py" in str(error.value)
    assert "aisim/__init__.py" not in str(error.value).replace(f"{package}/__init__.py", "")


@pytest.mark.parametrize("package", ALIAS_PACKAGES)
def test_installed_verifier_rejects_an_importable_alias_namespace(monkeypatch, tmp_path, package):
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))

    with pytest.raises(RuntimeError, match=f"removed legacy import namespace is still installed: {package}$"):
        verifier._verify_imports()
