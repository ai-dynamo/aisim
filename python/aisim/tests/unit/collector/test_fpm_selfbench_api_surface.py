# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The members of the protocols a backend of the self-benchmark is written against.

A backend is two objects. The collector host calls one (``selfbench_api.Backend``) and the launcher of the pod
calls the other (``runtime/selfbench_adapter.py`` ``EngineAdapter``, with the session it opens). Both are
written against the nine protocols of this file: the attributes each holds, and its methods with the names of
their parameters.

A backend that exists stops working when a member is renamed, removed or given other parameters, and nothing
of the backend says so before it runs. Every member is therefore typed in here, and a change of the code that
touches one fails here first. A member added to a protocol is a change of every backend, and it fails here too.

Nothing is run: no engine, no request and no result.
"""

from __future__ import annotations

import inspect

import pytest
from collector.fpm_forward import selfbench_api
from collector.fpm_forward.runtime import selfbench_adapter
from collector.fpm_forward.runtime import selfbench_contract as contract

pytestmark = pytest.mark.unit

# Each protocol: the attributes it holds, and its methods with the names of their parameters behind ``self``.
PROTOCOLS = {
    selfbench_api.Backend: (
        (
            "name",
            "distribution",
            "rules",
            "point_generation",
            "power_by_default",
            "power_measurement_policy",
            "eager_marker",
            "moe_pure_tp",
        ),
        {
            "capabilities": ("version",),
            "check_plan_inputs": (
                "options",
                "collector_config",
                "fpm_profile",
                "runtime_instrumentation",
                "runtime_launch",
                "runtime_configuration",
            ),
            "check_plan": ("backend_version", "capability", "execution", "topologies", "options"),
            "check_plan_entries": ("entries", "options", "capability", "smoke"),
            "read_collector_flags": ("cli_args",),
            "request_defaults": (),
            "request_facts": ("plan", "cell"),
            "read_cell_entries": ("entries", "plan", "cell", "collector_fields"),
            "entries_notice": ("cell", "channel", "names"),
            "sampling_facts": ("plan", "cell", "generated"),
            "check_deployment": ("plan", "cell", "generator_overrides"),
            "render": ("request", "infrastructure"),
            "validate_evidence": ("evidence", "cell", "plan"),
            "published_measurement": ("collection",),
            "check_campaign_reader": ("reader",),
            "execution_evidence_basis": ("plan",),
            "execution_evidence": ("plan", "cell", "raw_root", "collection", "evidence_version"),
            "measurement_evidence": ("cell", "raw_root", "collection", "evidence_version"),
            "compare_measurements": ("reference", "candidate", "point_key", "same_context"),
        },
    ),
    contract.BackendRules: (
        ("backend", "name", "version", "environment_prefixes", "measurement_env"),
        {
            "capabilities": ("backend_version",),
            "fact_checks": ("request", "engine"),
            "grid": ("inputs",),
            "engine_variable_refusal": ("name", "value", "facts"),
            "step_numbers": ("phase", "request"),
            "point_types": ("request",),
            "validate_native": ("native",),
            "protocol_refusal": ("request", "engine", "protocol"),
        },
    ),
    selfbench_adapter.EngineAdapter: (
        ("name", "title", "log_name", "usage", "rules", "producer"),
        {
            "request_problem": ("context",),
            "run_note": ("context",),
            "preflight": ("context",),
            "open": ("context",),
            "check_rows": ("measurements", "ranks", "failure"),
        },
    ),
    selfbench_adapter.EngineSession: (
        (),
        {
            "prepare": (),
            "read_facts": (),
            "engine": (),
            "plan_points": (),
            "note_plan": (),
            "settle_protocol": (),
            "protocol": (),
            "run": ("points", "sink", "stop"),
            "prepare_stop": (),
            "close": (),
        },
    ),
    selfbench_adapter.Sink: ((), {"begin": ("point",), "completed": ("measurement",), "skipped": ("skipped",)}),
    selfbench_adapter.Stop: ((), {"deadline_passed": ()}),
    selfbench_adapter.Stops: (("raised",), {"reclaim": ()}),
    selfbench_adapter.RunView: (("status", "reason", "failure"), {"add_diagnostic": ("entry",)}),
    selfbench_adapter.StepwiseEngine: (
        (),
        {"generate": ("prompts", "request_ids", "output_tokens"), "stop_requested": ()},
    ),
}


def _members(protocol: type) -> tuple[set[str], dict[str, tuple[str, ...]]]:
    """The attributes of ``protocol`` and its methods with their parameters, as the class itself holds them."""
    own = {name: member for name, member in vars(protocol).items() if not name.startswith("_")}
    methods = {
        name: tuple(inspect.signature(member).parameters)[1:]
        for name, member in own.items()
        if inspect.isfunction(member)
    }
    attributes = set(vars(protocol).get("__annotations__", {})) | set(own) - set(methods)
    return attributes, methods


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=lambda protocol: protocol.__name__)
def test_a_protocol_holds_the_members_a_backend_is_written_against(protocol):
    attributes, methods = PROTOCOLS[protocol]

    assert _members(protocol) == (set(attributes), methods)
