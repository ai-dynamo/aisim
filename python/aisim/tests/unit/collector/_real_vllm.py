# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The one guard of the tests that need a real vLLM.

``import vllm`` succeeding does not show that vLLM is installed. The op-level collector puts
``python/aisim/collector`` on ``sys.path``, where the directory ``collector/vllm`` is then importable as a
namespace package named ``vllm``, and several collector tests leave a stand-in for ``vllm`` in ``sys.modules``.
Neither changes the metadata of the installed distributions, which is what the guard reads.

A test that passed the guard imports what it needs from vLLM with plain imports. In an environment that has
vLLM, a vLLM name that is gone is therefore an error and never a skip.

An environment that is meant to have vLLM sets ``AISIM_REQUIRE_REAL_VLLM=1``. Without the distribution the guard
then fails the calling test, or the collection of the calling module, where it would skip: a run that was set up
to exercise the tests of the real vLLM cannot pass by skipping all of them.
"""

from __future__ import annotations

import importlib.metadata
import os

import pytest

# The reason of a module-level skip must contain the text that .github/application-test-inventory.json holds for
# the module under optional_collection_skips.
REAL_VLLM_REQUIRED = "real vLLM required: no vllm distribution is installed for this interpreter"

# Set to one of ``_TRUE_WORDS`` where vLLM must be installed: the guard then fails where it would skip.
ENV_REQUIRE_REAL_VLLM = "AISIM_REQUIRE_REAL_VLLM"
_TRUE_WORDS = ("1", "true", "yes", "on")


def real_vllm_version() -> str | None:
    """The version of the vLLM distribution installed for this interpreter, or None when there is none."""
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None


def real_vllm_is_demanded() -> bool:
    """Whether this environment says that vLLM must be installed (``AISIM_REQUIRE_REAL_VLLM``)."""
    return os.environ.get(ENV_REQUIRE_REAL_VLLM, "").strip().lower() in _TRUE_WORDS


def require_real_vllm() -> str:
    """Skip the calling test, or the calling module at import time, unless vLLM is installed.

    Where ``AISIM_REQUIRE_REAL_VLLM`` demands vLLM, a missing distribution is a failure and no skip. Returns
    the version of the installed distribution.
    """
    version = real_vllm_version()
    if version is None:
        if real_vllm_is_demanded():
            pytest.fail(f"{REAL_VLLM_REQUIRED}, and {ENV_REQUIRE_REAL_VLLM} demands one", pytrace=False)
        pytest.skip(REAL_VLLM_REQUIRED, allow_module_level=True)
    return version
