# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang prefill CUDA-graph backend in deployment rendering.

A Task or Sweeper candidate predicted with ``cuda_graph_backend_prefill``
(``breakable``, ``full`` or ``disabled``) must launch with the matching SGLang
``--cuda-graph-backend-prefill``: the value selects the priced prefill host
launch cost. Both entry points (the SDK result bridge and the Sweeper candidate
request) validate the value here, and rendering checks that the launch template
it actually selected emitted it, so the value is never dropped silently. Unset
renders nothing (SGLang's own default).

The value is engine-wide, but only the workers that run prefill get it: an
aggregated worker and a PD prefill worker. A PD decode worker runs no prefill
forward and AISim prices none there; SGLang v0.5.23
``apply_cuda_graph_disaggregation_roles`` (srt/arg_groups/cuda_graph_hook.py)
disables a decode server's prefill graph unless the flag is set, so the flag
would only add a capture there. An explicit decode-worker override still
renders.

# Guard: the check runs at render time, against the template the generated
# config version resolves to (``--generated-config-version``, the Dynamo
# version matrix, ``render-artifacts --version``), not against the
# performance-data version a prediction used: the two can differ.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from aisim.sdk.config import normalize_cuda_graph_backend_prefill

CUDA_GRAPH_BACKEND_PREFILL_FIELD = "cuda_graph_backend_prefill"
_FLAG = "--cuda-graph-backend-prefill"
# SGLang has the flag from v0.5.14, which lacks the "full" value; every value
# AISim accepts launches from v0.5.15 (model_executor/cuda_graph_config.py
# ALLOWED_BACKENDS_PER_PHASE), the first template that renders it.
_FIRST_RELEASE = "0.5.15"


def worker_prefill_cuda_graph(role: str, value: Any) -> dict[str, Any]:
    """The engine-wide ``value`` a ``role`` worker launches with; empty when unset or on a decode worker.

    Validation is :func:`prefill_cuda_graph_params`.
    """
    if value is None or role == "decode":
        return {}
    return {CUDA_GRAPH_BACKEND_PREFILL_FIELD: value}


def prefill_cuda_graph_params(*, backend: str, cuda_graph_backend_prefill: Any = None) -> dict[str, Any]:
    """Per-worker generator params for a set ``cuda_graph_backend_prefill``; empty when unset.

    Raises ``ValueError`` for a value AISim does not price or a backend without
    the flag. Whether the rendered SGLang version has the flag is checked when
    the launch template is rendered (:func:`require_rendered_prefill_cuda_graph`).
    """
    value = normalize_cuda_graph_backend_prefill(cuda_graph_backend_prefill)
    if value is None:
        return {}
    if backend != "sglang":
        raise ValueError(_backend_error(value, backend))
    return {CUDA_GRAPH_BACKEND_PREFILL_FIELD: value}


def _backend_error(value: Any, backend: str) -> str:
    return (
        f"{CUDA_GRAPH_BACKEND_PREFILL_FIELD}={value!r} requires the SGLang backend; {backend} has no such launch flag"
    )


def require_rendered_prefill_cuda_graph(
    *,
    backend: str,
    version: str | None,
    template: str | None,
    worker: str,
    worker_params: Mapping[str, Any],
    cli_args: Sequence[str],
) -> None:
    """Fail when a worker's set prefill graph backend did not reach its rendered launch arguments."""
    value = worker_params.get(CUDA_GRAPH_BACKEND_PREFILL_FIELD)
    if value is None:
        return
    if backend != "sglang":
        raise ValueError(f"{worker} worker: {_backend_error(value, backend)}")
    rendered = [cli_args[i + 1] for i, token in enumerate(cli_args[:-1]) if token == _FLAG]
    if rendered != [str(value)]:
        raise ValueError(
            f"{worker} worker: {CUDA_GRAPH_BACKEND_PREFILL_FIELD}={value!r} was not rendered as {_FLAG}: the SGLang "
            f"{version or 'default'} launch template {template or '(mapping fallback)'} has no such flag "
            f"(the generator renders it from SGLang {_FIRST_RELEASE} on); generate for a newer SGLang version "
            f"or unset {CUDA_GRAPH_BACKEND_PREFILL_FIELD}"
        )


__all__ = [
    "CUDA_GRAPH_BACKEND_PREFILL_FIELD",
    "prefill_cuda_graph_params",
    "require_rendered_prefill_cuda_graph",
    "worker_prefill_cuda_graph",
]
