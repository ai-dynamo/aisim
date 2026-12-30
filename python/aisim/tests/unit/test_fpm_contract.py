# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct unit tests for the shared FPM contract functions.

Both sides of the Generator/collector boundary replicate these conventions
(in shell and in Python); the vectors here pin the reference implementation
that those replicas are contract-tested against.
"""

from __future__ import annotations

import dataclasses
import enum

import pytest

from aisim.fpm_contract import (
    FPM_RESOLVED_CONFIG_GLOB,
    FPM_RESOLVED_CONFIG_TEMPLATE,
    FpmLaunchSpec,
    FpmLayout,
    fpm_benchmark_result_name,
    fpm_expected_result_paths,
    fpm_resolved_config_name,
    fpm_result_schema_version_text,
    fpm_validate_benchmark_output_path,
    fpm_validate_resolved_config_path,
    fpm_workload_node_count,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("output_path", "dp_rank", "expected"),
    [
        pytest.param("run.v1/metrics.final.json", 0, "run.v1/metrics.final.json", id="rank0-dotted-passthrough"),
        pytest.param("run.v1/metrics.final.json", 1, "run.v1/metrics.final_dp1.json", id="dotted-nonzero-rank"),
        pytest.param("plain-noext", 3, "plain-noext_dp3", id="extensionless"),
        # Hidden files follow the engine's Path.stem/.suffix primitive: the
        # whole dotted name is the stem, so the rank suffix lands at the end.
        pytest.param("/results/.json", 1, "/results/.json_dp1", id="hidden-file-json-basename"),
        pytest.param("a/b/c/benchmark.json", 2, "a/b/c/benchmark_dp2.json", id="nested-directory"),
        pytest.param("/results/benchmark.smoke.json", 1, "/results/benchmark.smoke_dp1.json", id="multi-dot"),
    ],
)
def test_fpm_benchmark_result_name(output_path, dp_rank, expected):
    assert fpm_benchmark_result_name(output_path, dp_rank) == expected


@pytest.mark.parametrize("dp_rank", [-1, True, 1.5, "1"], ids=["negative", "bool", "float", "string"])
def test_fpm_benchmark_result_name_rejects_invalid_ranks(dp_rank):
    with pytest.raises(ValueError, match="dp_rank must be a non-negative integer"):
        fpm_benchmark_result_name("/results/benchmark.json", dp_rank)


@pytest.mark.parametrize(
    "output_path",
    [
        pytest.param("/results/benchmark.json", id="default"),
        pytest.param("/results/benchmark_smoke.json", id="custom-conforming"),
        pytest.param("/results/benchmark.smoke.json", id="multi-dot-conforming"),
        # Subdirectories stay discoverable: the pod-side manifest, the
        # transfer, and every discovery sweep are all recursive.
        pytest.param("/results/run1/benchmark.json", id="subdirectory"),
    ],
)
def test_fpm_validate_benchmark_output_path_accepts_discoverable_paths(output_path):
    fpm_validate_benchmark_output_path(output_path)


@pytest.mark.parametrize(
    ("output_path", "match"),
    [
        pytest.param("/results/custom.json", "basename must match", id="glob-mismatch"),
        pytest.param("/tmp/benchmark.json", "must live under /results", id="outside-results"),
        pytest.param("/results/../etc/benchmark.json", "without '.' or '..'", id="traversal"),
        pytest.param("relative/benchmark.json", "must be absolute", id="relative"),
        pytest.param("/results/benchmark", "basename must match", id="extensionless"),
        pytest.param("/results", "must live under /results", id="results-dir-itself"),
        pytest.param("/results/benchmark_merged.json", "reserved for merged", id="merged-default"),
        pytest.param("/results/benchmark.smoke_merged.json", "reserved for merged", id="merged-multi-dot"),
    ],
)
def test_fpm_validate_benchmark_output_path_rejects_undiscoverable_paths(output_path, match):
    with pytest.raises(ValueError, match=match):
        fpm_validate_benchmark_output_path(output_path)


def test_every_gate_accepted_path_is_discoverable_by_every_glob_consumer():
    # Cross-boundary invariant (per review): any output path the render
    # validator accepts must yield per-rank result names that every
    # glob-driven collector discovery site can find under FPM_RESULTS_DIR.
    import fnmatch
    from pathlib import PurePosixPath

    from aisim.fpm_contract import FPM_BENCHMARK_RESULT_GLOB, FPM_RESULTS_DIR

    accepted = [
        "/results/benchmark.json",
        "/results/benchmark_smoke.json",
        "/results/benchmark.v2.json",
        "/results/run1/benchmark.json",
    ]
    for base in accepted:
        fpm_validate_benchmark_output_path(base)
        for dp_rank in range(0, 5):
            name = PurePosixPath(fpm_benchmark_result_name(base, dp_rank))
            assert fnmatch.fnmatch(name.name, FPM_BENCHMARK_RESULT_GLOB), name
            assert PurePosixPath(FPM_RESULTS_DIR) in name.parents, name


def test_fpm_resolved_config_name_matches_the_shared_glob():
    # Both sides import the convention; the name must stay discoverable by
    # the glob the collector sweeps for expected-marker validation.
    import fnmatch

    for node_rank in range(0, 4):
        name = fpm_resolved_config_name(node_rank)
        assert name == f"resolved-config-node{node_rank}.json"
        assert name == FPM_RESOLVED_CONFIG_TEMPLATE.format(node_rank=node_rank)
        assert fnmatch.fnmatch(name, FPM_RESOLVED_CONFIG_GLOB), name


@pytest.mark.parametrize("node_rank", [-1, True, 1.5, "0"], ids=["negative", "bool", "float", "string"])
def test_fpm_resolved_config_name_rejects_invalid_ranks(node_rank):
    with pytest.raises(ValueError, match="node_rank must be a non-negative integer"):
        fpm_resolved_config_name(node_rank)


@pytest.mark.parametrize(
    "output_path",
    [
        pytest.param("/results/resolved-config-node0.json", id="default-single-node"),
        pytest.param("/results/resolved-config.json", id="custom-conforming"),
        pytest.param("/results/run1/resolved-config-node{node_rank}.json", id="nested-placeholder"),
    ],
)
def test_fpm_validate_resolved_config_path_accepts_discoverable_paths(output_path):
    fpm_validate_resolved_config_path(output_path)


@pytest.mark.parametrize(
    ("output_path", "match"),
    [
        pytest.param("/results/custom-config.json", "basename must match", id="glob-mismatch"),
        pytest.param("/tmp/resolved-config-node0.json", "must live under /results", id="outside-results"),
        pytest.param("/results/../tmp/resolved-config.json", "without '.' or '..'", id="traversal"),
        pytest.param("relative/resolved-config.json", "must be absolute", id="relative"),
        pytest.param("/results/resolved-config", "basename must match", id="extensionless"),
        pytest.param("/results", "must live under /results", id="results-dir-itself"),
    ],
)
def test_fpm_validate_resolved_config_path_rejects_undiscoverable_paths(output_path, match):
    with pytest.raises(ValueError, match=match):
        fpm_validate_resolved_config_path(output_path)


def test_fpm_expected_result_paths_window_covers_the_node_local_rank_range():
    # Global rank zero keeps the unsuffixed benchmark.json.
    assert fpm_expected_result_paths("/results/benchmark.json", 0, 2) == [
        "/results/benchmark.json",
        "/results/benchmark_dp1.json",
    ]
    assert fpm_expected_result_paths("/results/benchmark.json", 1, 2) == [
        "/results/benchmark_dp2.json",
        "/results/benchmark_dp3.json",
    ]


@pytest.mark.parametrize(
    ("node_rank", "local_data_parallel_size"),
    [
        pytest.param(-1, 2, id="negative-node-rank"),
        pytest.param(0, 0, id="local-size-below-one"),
        pytest.param(True, 2, id="bool-node-rank"),
        pytest.param(False, 2, id="false-node-rank"),
        pytest.param(0, True, id="bool-local-size"),
        pytest.param(1.0, 2, id="float-node-rank"),
        pytest.param(0, 2.0, id="float-local-size"),
    ],
)
def test_fpm_expected_result_paths_rejects_invalid_window(node_rank, local_data_parallel_size):
    with pytest.raises(ValueError, match="node_rank must be a non-negative integer"):
        fpm_expected_result_paths("/results/benchmark.json", node_rank, local_data_parallel_size)


def _podcliqueset(spec: object) -> dict:
    return {"kind": "PodCliqueSet", "spec": spec}


@pytest.mark.parametrize(
    ("workload", "expected"),
    [
        pytest.param({"kind": "Pod"}, 1, id="pod-is-one-node"),
        pytest.param(
            {"kind": "LeaderWorkerSet", "spec": {"replicas": 1, "leaderWorkerTemplate": {"size": 4}}},
            4,
            id="lws-size",
        ),
        pytest.param(
            _podcliqueset(
                {
                    "replicas": 1,
                    "template": {
                        "cliques": [
                            {"name": "leader", "spec": {"replicas": 1}},
                            {"name": "worker", "spec": {"replicas": 3}},
                        ]
                    },
                }
            ),
            4,
            id="pcs-sums-clique-replicas",
        ),
    ],
)
def test_fpm_workload_node_count(workload, expected):
    assert fpm_workload_node_count(workload) == expected


@pytest.mark.parametrize(
    "replicas",
    [pytest.param(2, id="multiple"), pytest.param(True, id="boolean")],
)
def test_fpm_workload_node_count_rejects_podcliqueset_replicas_other_than_one(replicas):
    workload = _podcliqueset(
        {
            "replicas": replicas,
            "template": {"cliques": [{"name": "worker", "spec": {"replicas": 1}}]},
        }
    )

    with pytest.raises(ValueError, match=r"PodCliqueSet spec\.replicas must be 1"):
        fpm_workload_node_count(workload)


@pytest.mark.parametrize(
    "template",
    [pytest.param({}, id="missing-cliques"), pytest.param({"cliques": []}, id="empty-cliques")],
)
def test_fpm_workload_node_count_requires_at_least_one_clique(template):
    workload = _podcliqueset({"replicas": 1, "template": template})

    with pytest.raises(ValueError, match="requires at least one clique"):
        fpm_workload_node_count(workload)


@pytest.mark.parametrize(
    "clique",
    [
        pytest.param("worker", id="non-mapping-clique"),
        pytest.param({"name": "worker", "spec": "x"}, id="non-mapping-spec"),
    ],
)
def test_fpm_workload_node_count_rejects_non_mapping_clique_spec(clique):
    workload = _podcliqueset({"replicas": 1, "template": {"cliques": [clique]}})

    with pytest.raises(TypeError, match="cliques must be mappings with spec"):
        fpm_workload_node_count(workload)


@pytest.mark.parametrize(
    "replicas",
    [
        pytest.param(2, id="multiple"),
        pytest.param(True, id="bool"),
        pytest.param(0, id="zero"),
        pytest.param(-1, id="negative"),
        pytest.param("1", id="string"),
        pytest.param(None, id="missing"),
    ],
)
def test_fpm_workload_node_count_rejects_lws_replicas_other_than_one(replicas):
    workload = {
        "kind": "LeaderWorkerSet",
        "spec": {"replicas": replicas, "leaderWorkerTemplate": {"size": 4}},
    }

    with pytest.raises(ValueError, match=r"LeaderWorkerSet spec\.replicas must be 1"):
        fpm_workload_node_count(workload)


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        pytest.param("invalid", "spec must be a mapping", id="non-mapping-spec"),
        pytest.param(
            {"replicas": 1, "leaderWorkerTemplate": "invalid"},
            "leaderWorkerTemplate must be a mapping",
            id="non-mapping-template",
        ),
    ],
)
def test_fpm_workload_node_count_rejects_malformed_lws_structure(spec, match):
    with pytest.raises(ValueError, match=match):
        fpm_workload_node_count({"kind": "LeaderWorkerSet", "spec": spec})


@pytest.mark.parametrize(
    "size",
    [
        pytest.param(True, id="bool"),
        pytest.param(0, id="zero"),
        pytest.param(-2, id="negative"),
        pytest.param("4", id="string"),
        pytest.param(4.0, id="float"),
    ],
)
def test_fpm_workload_node_count_rejects_non_strict_lws_size(size):
    workload = {"kind": "LeaderWorkerSet", "spec": {"replicas": 1, "leaderWorkerTemplate": {"size": size}}}

    with pytest.raises(ValueError, match=r"leaderWorkerTemplate\.size must be a positive integer"):
        fpm_workload_node_count(workload)


def test_fpm_workload_node_count_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unsupported generated FPM workload kind: Deployment"):
        fpm_workload_node_count({"kind": "Deployment"})


# --- The launch description -------------------------------------------------------------------------------------


class _Word(str, enum.Enum):
    SGLANG = "sglang"
    PREFILL = "prefill"
    NONE = "none"
    PATH = "/results/benchmark.json"


class _Number(int, enum.Enum):
    TWO = 2


def _layout(**sizes):
    return FpmLayout(**{"tp": 1, "pp": 1, "dp": 1, "cp": 1, "moe_tp": 1, "moe_ep": 1, "nodes": 1, **sizes})


def _launch_fields(**fields):
    return {
        "backend": "sglang",
        "phase": "prefill",
        "output_path": "/results/benchmark.json",
        "wait_timeout_seconds": 16980,
        "layout": _layout(tp=4),
        "engine_command": ["python3", "/tmp/fpm-bench/launcher.py", "--tp-size", "4"],
        "exits_when_done": True,
        "discovery": "none",
        "result_schema_versions": [2],
        **fields,
    }


def test_launch_description_is_an_immutable_value():
    launch = FpmLaunchSpec(**_launch_fields(result_schema_versions={3, 2}))

    # A list or a set is taken as a tuple and the versions in ascending order, so the description cannot change
    # after the check and two descriptions of the same launch are equal.
    assert launch.engine_command == ("python3", "/tmp/fpm-bench/launcher.py", "--tp-size", "4")
    assert launch.result_schema_versions == (2, 3)
    assert launch == FpmLaunchSpec(
        **_launch_fields(engine_command=launch.engine_command, result_schema_versions=frozenset({2, 3}))
    )
    assert hash(launch) == hash(FpmLaunchSpec(**_launch_fields(result_schema_versions=(2, 3))))
    with pytest.raises(dataclasses.FrozenInstanceError):
        launch.phase = "decode"
    # A changed copy is checked again.
    with pytest.raises(ValueError, match="launch phase"):
        dataclasses.replace(launch, phase="warmup")
    # Every field is named and none has a default: a backend states its whole launch.
    with pytest.raises(TypeError):
        FpmLaunchSpec(*_launch_fields().values())
    for missing in _launch_fields():
        with pytest.raises(TypeError, match=missing):
            FpmLaunchSpec(**{name: value for name, value in _launch_fields().items() if name != missing})


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        # vLLM keeps the argv path; the Generator target names the reason. The whole text holds the allow-list.
        pytest.param({"backend": "vllm"}, "launch backend must be one of: sglang; got 'vllm'", id="backend-vllm"),
        pytest.param({"phase": "warmup"}, "launch phase must be one of: agg, prefill, decode", id="phase"),
        # An enum member that is also a str passes a membership test and is written by its member name.
        pytest.param({"backend": _Word.SGLANG}, "launch backend must be one of", id="backend-str-subclass"),
        pytest.param({"phase": _Word.PREFILL}, "launch phase must be one of", id="phase-str-subclass"),
        pytest.param({"discovery": _Word.NONE}, "launch discovery must be one of", id="discovery-str-subclass"),
        pytest.param({"output_path": _Word.PATH}, "launch output_path must be a string", id="output-str-subclass"),
        pytest.param({"output_path": 5}, "launch output_path must be a string", id="output-path-type"),
        pytest.param({"output_path": "/results/out.json"}, "benchmark output basename", id="output-path-name"),
        # The shared check accepts these three; with a trailing slash the shell and the Python naming of the
        # rank files disagree.
        pytest.param({"output_path": "/results/benchmark.json/"}, "normalized path on one line", id="output-slash"),
        pytest.param({"output_path": "/results//benchmark.json"}, "normalized path on one line", id="output-doubled"),
        pytest.param({"output_path": "/results/benchmark\n.json"}, "normalized path on one line", id="output-nl"),
        pytest.param({"output_path": "/results/a\0b/benchmark.json"}, "normalized path on one line", id="output-nul"),
        # The rules of a positive integer are tested once, on the layout sizes.
        pytest.param({"wait_timeout_seconds": 0}, "wait_timeout_seconds must be a positive integer", id="wait-zero"),
        pytest.param({"layout": {"tp": 4}}, "launch layout must be an FpmLayout", id="layout-mapping"),
        pytest.param({"engine_command": []}, "non-empty list or tuple of strings", id="command-empty"),
        pytest.param({"engine_command": "python3 launcher.py"}, "non-empty list or tuple of strings", id="command-str"),
        pytest.param({"engine_command": ["python3", 4]}, "tokens must be strings without line breaks", id="token-int"),
        pytest.param(
            {"engine_command": ["python3", "a\rb"]}, "tokens must be strings without line breaks", id="token-cr"
        ),
        pytest.param(
            {"engine_command": ["python3", "a\0b"]}, "tokens must be strings without line breaks", id="token-nul"
        ),
        pytest.param(
            {"engine_command": ["python3", _Word.SGLANG]},
            "tokens must be strings without line breaks",
            id="token-str-subclass",
        ),
        pytest.param({"engine_command": ["", "--flag"]}, "must start with the program to run", id="program-empty"),
        pytest.param({"exits_when_done": 1}, "launch exits_when_done must be a bool", id="exits-int"),
        pytest.param({"discovery": "nats"}, "launch discovery must be one of: etcd, none", id="discovery"),
        pytest.param({"result_schema_versions": []}, "non-empty collection of integers", id="versions-empty"),
        pytest.param({"result_schema_versions": "2"}, "non-empty collection of integers", id="versions-str"),
        pytest.param({"result_schema_versions": [2, "3"]}, "entries must be a positive integer", id="version-str"),
        pytest.param({"result_schema_versions": [2, 2]}, "must not repeat a version", id="version-repeated"),
    ],
)
def test_launch_description_rejects(fields, match):
    with pytest.raises(ValueError, match=match):
        FpmLaunchSpec(**_launch_fields(**fields))


def test_launch_layout_counts_the_gpus_of_the_cell():
    # tp, pp, dp and cp multiply to the GPUs; the MoE widths split those GPUs and add none.
    assert _layout(tp=4, moe_ep=4).total_gpus == 4
    assert _layout(dp=2, moe_ep=2).total_gpus == 2
    assert _layout(tp=2, pp=2, dp=2, cp=2, nodes=2).total_gpus == 16
    # Several nodes are a layout the description can state when the cell has a discovery service: followers
    # take the leader's discovery service as its liveness, so no service means one node.
    assert FpmLaunchSpec(**_launch_fields(layout=_layout(tp=16, nodes=2), discovery="etcd")).layout.nodes == 2
    with pytest.raises(ValueError, match="discovery 'none' is for one node only"):
        FpmLaunchSpec(**_launch_fields(layout=_layout(tp=16, nodes=2)))


@pytest.mark.parametrize(
    ("name", "value"),
    [(name, 0) for name in ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep", "nodes")]
    # An enum member that is also an int is written by its member name.
    + [("tp", value) for value in (-1, True, 2.0, "2", None, _Number.TWO)],
)
def test_launch_layout_rejects_sizes_that_are_not_positive_integers(name, value):
    with pytest.raises(ValueError, match=rf"layout\.{name} must be a positive integer"):
        _layout(**{name: value})


def test_launch_layout_states_every_size():
    sizes = dataclasses.asdict(_layout())
    with pytest.raises(TypeError):
        FpmLayout(*sizes.values())
    for missing in sizes:
        with pytest.raises(TypeError, match=missing):
            FpmLayout(**{name: value for name, value in sizes.items() if name != missing})


@pytest.mark.parametrize(
    ("versions", "text"),
    [
        pytest.param((3, 2), "2,3", id="sorted"),
        pytest.param(frozenset({2, 3}), "2,3", id="the-contract-constant"),
    ],
)
def test_fpm_result_schema_version_text(versions, text):
    assert fpm_result_schema_version_text(versions) == text
