# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang linear-attention kernel lanes in deployment rendering.

A Task or Sweeper candidate predicted with ``linear_attention_prefill_backend``,
``linear_attention_decode_backend``, ``linear_attention_verify_backend`` or
``linear_attention_replayssm_spec`` must launch with the matching SGLang
``--linear-attn-prefill-backend``, ``--linear-attn-decode-backend``,
``--linear-attn-verify-backend`` or ``--enable-linear-replayssm-spec``. Both
entry points (the SDK result bridge and the Sweeper candidate request) validate
the values here, and rendering checks that the launch template it actually
selected emitted each set value, so a lane is never dropped silently.

The values are engine-wide. :func:`worker_lanes` gives every worker the
lanes the predicted engine used, except that ``--enable-linear-replayssm-spec``
goes only to the workers that run MTP verification: SGLang v0.5.23
``handle_linear_attn_backend`` (srt/arg_groups/attention_hook.py) refuses it on
a PD prefill server, which never verifies. An explicit prefill-worker override
that sets it fails instead.

# Guard: the check runs at render time, against the template the generated
# config version resolves to (``--generated-config-version``, the Dynamo
# version matrix, ``render-artifacts --version``), not against the
# performance-data version a prediction used: the two can differ.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from aisim.sdk.config import normalize_linear_attention_backend, normalize_linear_attention_replayssm_spec

_REPLAYSSM_SPEC = "linear_attention_replayssm_spec"
# field -> (SGLang launch flag, first SGLang release whose template renders it)
_SGLANG_FLAGS = {
    "linear_attention_prefill_backend": ("--linear-attn-prefill-backend", "0.5.11"),
    "linear_attention_decode_backend": ("--linear-attn-decode-backend", "0.5.11"),
    "linear_attention_verify_backend": ("--linear-attn-verify-backend", "0.5.17"),
    _REPLAYSSM_SPEC: ("--enable-linear-replayssm-spec", "0.5.17"),
}
LINEAR_ATTENTION_FIELDS = tuple(_SGLANG_FLAGS)


def worker_lanes(role: str, lanes: Mapping[str, Any]) -> dict[str, Any]:
    """The engine-wide ``lanes`` a ``role`` worker launches with; unset values are omitted.

    A prefill worker of a disaggregated deployment leaves the ReplaySSM switch
    out. Validation is :func:`linear_attention_params`.
    """
    return {
        field: value
        for field, value in lanes.items()
        if value is not None and value is not False and not (field == _REPLAYSSM_SPEC and role == "prefill")
    }


def linear_attention_params(*, backend: str, role: str, **lanes: Any) -> dict[str, Any]:
    """Per-worker generator params for the set lanes of a ``role`` worker; unset lanes are omitted.

    Raises ``ValueError`` for an unknown lane name, a non-boolean ReplaySSM
    switch, a backend without the selector or ReplaySSM verification on a
    prefill worker. Whether the rendered SGLang version has the flags is checked
    when the launch template is rendered (:func:`require_rendered_lanes`).
    """
    params: dict[str, Any] = {}
    for field in LINEAR_ATTENTION_FIELDS:
        value = lanes.get(field)
        if value is None:
            continue
        if field == _REPLAYSSM_SPEC:
            if not normalize_linear_attention_replayssm_spec(value):
                continue
        else:
            value = normalize_linear_attention_backend(value, field)
        if backend != "sglang":
            raise ValueError(f"{field}={value!r} requires the SGLang backend; {backend} has no such launch flag")
        if field == _REPLAYSSM_SPEC and role == "prefill":
            raise ValueError(_prefill_replayssm_error())
        params[field] = value
    return params


def _prefill_replayssm_error() -> str:
    flag = _SGLANG_FLAGS[_REPLAYSSM_SPEC][0]
    return (
        f"prefill worker: {_REPLAYSSM_SPEC}=True renders {flag}, which SGLang refuses on a PD prefill server; "
        "set it on the decode worker only"
    )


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
    for field, (flag, first_release) in _SGLANG_FLAGS.items():
        lane = worker_params.get(field)
        if lane is None or lane is False:
            continue
        if backend != "sglang":
            raise ValueError(
                f"{worker} worker: {field}={lane!r} requires the SGLang backend; {backend} has no such launch flag"
            )
        if field == _REPLAYSSM_SPEC:
            if worker == "prefill":
                raise ValueError(_prefill_replayssm_error())
            rendered_ok = list(cli_args).count(flag) == 1
        else:
            rendered_ok = [cli_args[i + 1] for i, token in enumerate(cli_args[:-1]) if token == flag] == [str(lane)]
        if not rendered_ok:
            raise ValueError(
                f"{worker} worker: {field}={lane!r} was not rendered as {flag}: the SGLang "
                f"{version or 'default'} launch template {template or '(mapping fallback)'} has no such flag "
                f"(the generator renders it from SGLang {first_release} on); generate for a newer SGLang version "
                "or unset the lane"
            )


__all__ = ["LINEAR_ATTENTION_FIELDS", "linear_attention_params", "require_rendered_lanes", "worker_lanes"]
