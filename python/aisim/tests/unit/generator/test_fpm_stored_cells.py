# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A vLLM FPM cell renders, and is written, as its stored copy, byte for byte.

``test_fpm_artifacts.py`` asserts values of a cell. It does not fix the set of lines: an added export in
``run.sh``, a dropped toleration or a dropped engine flag such as ``--trust-remote-code`` passes it. The
stored copy under ``tests/golden/generator/fpm`` does, for the single-node request of that file. The README
there says what the copy covers and how it changes.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from aisim.generator import api
from aisim.generator.request import from_legacy_params

from .test_fpm_artifacts import _ARTIFACT_TRIO, _BACKEND_VERSION, _params, _render

pytestmark = pytest.mark.unit

_GOLDEN = Path(__file__).resolve().parents[2] / "golden/generator/fpm"


def _stored() -> dict[str, str]:
    stored = yaml.safe_load((_GOLDEN / "vllm" / _BACKEND_VERSION / "single-node.yaml").read_text(encoding="utf-8"))
    assert stored.keys() == _ARTIFACT_TRIO
    return stored


def test_vllm_single_node_cell_renders_as_stored():
    stored = _stored()

    artifacts = _render(_params())

    assert artifacts.keys() == stored.keys()
    for name in sorted(stored):
        # Whole texts: every line, comment and blank line of the cell, and nothing besides them.
        assert artifacts[name] == stored[name], name


def test_vllm_single_node_cell_is_written_as_stored(tmp_path):
    """A typed request with no template version, as a collection sends it, and the files the writer leaves.

    A collection cannot name a version, so its cells come from the unversioned argument template, which this
    test holds; the first test holds the template of the named version. The request stays the fixture's: the
    Generator writes its engine limits and ``--block-size``, and writes none of them in a collection (the
    README says what that leaves unheld).
    """
    stored = _stored()
    request = from_legacy_params(_params(), "vllm")
    request = replace(request, emit=replace(request.emit, deployment_target="fpm"))
    assert request.backend.generated_config_version is None
    assert request.validate() == []

    artifacts = api.generate_from_request(request, output_dir=str(tmp_path))

    assert artifacts.keys() == stored.keys()
    assert {path.name for path in tmp_path.iterdir()} == stored.keys()
    for name in sorted(stored):
        assert artifacts[name] == stored[name], name
        # Bytes, so that a writer that changes line ends or rewrites a file after writing it is noticed.
        assert (tmp_path / name).read_bytes() == stored[name].encode(), name
