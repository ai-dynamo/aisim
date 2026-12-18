# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discovery of plugins registered under the former ``aisimulate.*`` entry-point groups."""

from __future__ import annotations

import importlib.metadata


def plugin_entry_points(group: str) -> list[importlib.metadata.EntryPoint]:
    """Discover canonical and legacy plugin groups without importing plugins."""
    installed = importlib.metadata.entry_points()
    legacy = group.replace("aisim.", "aisimulate.", 1)
    canonical = list(installed.select(group=group))
    # Only collapse the same provider registered in both namespaces. Duplicate
    # providers inside one namespace still reach the resolver's conflict check.
    identities = {(entry.name, entry.value) for entry in canonical}
    return canonical + [
        entry for entry in installed.select(group=legacy) if (entry.name, entry.value) not in identities
    ]
