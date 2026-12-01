# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang linear-attention kernel lanes in deployment rendering.

A Task or Sweeper candidate predicted with ``linear_attention_prefill_backend``
or ``linear_attention_decode_backend`` must launch with the matching SGLang
``--linear-attn-prefill-backend`` / ``--linear-attn-decode-backend``. Both entry
points (the SDK result bridge and the Sweeper candidate request) validate the
lane values here, and rendering checks that the launch template it actually
selected emitted each set lane, so a lane is never dropped silently.

# Guard: the check runs at render time, against the template the generated
# config version resolves to (``--generated-config-version``, the Dynamo
# version matrix, ``render-artifacts --version``), not against the
# performance-data version a prediction used: the two can differ.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from aisim.sdk.config import normalize_linear_attention_backend

LINEAR_ATTENTION_FIELDS = ("linear_attention_prefill_backend", "linear_attention_decode_backend")
_SGLANG_FLAGS = {
    "linear_attention_prefill_backend": "--linear-attn-prefill-backend",
    "linear_attention_decode_backend": "--linear-attn-decode-backend",
}


def linear_attention_params(*, backend: str, **lanes: Any) -> dict[str, str]:
    """Per-worker generator params for the set lanes; unset lanes are omitted.

    Raises ``ValueError`` for an unknown lane name or a backend without the
    selector. Whether the rendered SGLang version has the flags is checked when
    the launch template is rendered (:func:`require_rendered_lanes`).
    """
    params: dict[str, str] = {}
    for field in LINEAR_ATTENTION_FIELDS:
        value = lanes.get(field)
        if value is None:
            continue
        value = normalize_linear_attention_backend(value, field)
        if backend != "sglang":
            raise ValueError(f"{field}={value!r} requires the SGLang backend; {backend} has no such launch flag")
        params[field] = value
    return params


def require_rendered_lanes(
    *,
    backend: str,
    version: str | None,
    template: str | None,
    worker: str,
    worker_params: Mapping[str, Any],
    cli_args: Sequence[str],
) -> None:
    """Fail when a worker's set lane did not reach its rendered launch arguments."""
    for field, flag in _SGLANG_FLAGS.items():
        lane = worker_params.get(field)
        if lane is None:
            continue
        if backend != "sglang":
            raise ValueError(
                f"{worker} worker: {field}={lane!r} requires the SGLang backend; {backend} has no such launch flag"
            )
        rendered = [cli_args[i + 1] for i, token in enumerate(cli_args[:-1]) if token == flag]
        if rendered != [str(lane)]:
            raise ValueError(
                f"{worker} worker: {field}={lane!r} was not rendered as {flag}: the SGLang "
                f"{version or 'default'} launch template {template or '(mapping fallback)'} has no such flag "
                "(the generator renders it from SGLang 0.5.11 on); generate for a newer SGLang version "
                "or unset the lane"
            )


__all__ = ["LINEAR_ATTENTION_FIELDS", "linear_attention_params", "require_rendered_lanes"]
