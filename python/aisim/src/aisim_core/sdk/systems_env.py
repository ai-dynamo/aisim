# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The data root named by the environment.

``AISIM_SYSTEMS_PATH`` names a ``systems/`` root that is used when ``systems_paths`` is unset.
``AICONFIGURATOR_SYSTEMS_PATH`` is the name it replaced. AISim 0.16 is the last release that reads the old name:

* only the old name set: its root is used and one ``FutureWarning`` per process names the new variable,
* both set to the same value: that root, without a warning (an environment prepared for old and new readers),
* both set to different values: :class:`ConflictingSystemsPathError`, never a silent choice.

Every reader calls :func:`systems_path_from_env`; the native reader applies the same rule
(``crates/core/src/perfmodel/common/systems_env.rs``). This module imports only the standard library, so
scripts that run before the native extension is built can use it.
"""

from __future__ import annotations

import os
import threading
import warnings
from collections.abc import MutableMapping

SYSTEMS_PATH_ENV = "AISIM_SYSTEMS_PATH"
DEPRECATED_SYSTEMS_PATH_ENV = "AICONFIGURATOR_SYSTEMS_PATH"

_warned = False
_warning_lock = threading.Lock()


class ConflictingSystemsPathError(ValueError):
    """``AISIM_SYSTEMS_PATH`` and the deprecated ``AICONFIGURATOR_SYSTEMS_PATH`` name different data roots."""


def systems_path_from_env() -> str | None:
    """The data root the environment names, as written, or ``None`` when neither variable is set.

    An empty value is a set value, as it was for the old name: callers decide what it means.
    """
    root = os.environ.get(SYSTEMS_PATH_ENV)
    deprecated = os.environ.get(DEPRECATED_SYSTEMS_PATH_ENV)
    if root is None:
        if deprecated is not None:
            warn_deprecated_name()
        return deprecated
    if deprecated is not None and deprecated != root:
        raise ConflictingSystemsPathError(
            f"{SYSTEMS_PATH_ENV} ({root!r}) and the deprecated {DEPRECATED_SYSTEMS_PATH_ENV} ({deprecated!r}) "
            f"name different data roots; unset {DEPRECATED_SYSTEMS_PATH_ENV}"
        )
    return root


def warn_deprecated_name() -> None:
    """Warn, once per process, that the deprecated name supplied the data root. The native reader calls this too."""
    global _warned
    if _warned:
        return
    with _warning_lock:
        if _warned:
            return
        # A filter that turns the warning into an error raises here, so every read fails, not only the first.
        warnings.warn(
            f"{DEPRECATED_SYSTEMS_PATH_ENV} is deprecated: AISim 0.16 is the last release that reads it; "
            f"set {SYSTEMS_PATH_ENV} instead",
            FutureWarning,
            stacklevel=3,
        )
        _warned = True


def set_systems_path(environment: MutableMapping[str, str], root: str | os.PathLike[str]) -> None:
    """Name ``root`` as the data root in ``environment``: ``os.environ`` or the environment of a child process.

    The deprecated name is dropped. A copy of this process's environment may carry it with another root, and the
    reader refuses two names that disagree.
    """
    environment[SYSTEMS_PATH_ENV] = os.fspath(root)
    environment.pop(DEPRECATED_SYSTEMS_PATH_ENV, None)
