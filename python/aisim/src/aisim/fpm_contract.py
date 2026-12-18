# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared contract between the Generator FPM target and the FPM collector.

This module is the single home for every fact the Generator's FPM deployment
target (``src/aisim/generator/builders/fpm_builder.py``) and the FPM
collector (``collector/fpm_forward/``) must agree on. Neither side may spell
one of these facts locally; both import it from here, so a change is visible
to both owners in review.

The complete coupling surface between the two modules is:

1. **Render call** -- the collector invokes the public Generator API once per
   cell with the declared deployment-input schema (``deployment_config.yaml``
   keys plus ``params.<role>``); the Generator returns the artifacts named
   below.
2. **Rendered artifacts** -- ``k8s_deploy.yaml`` (only the resource kinds
   below, every pod template carrying the collector's identity label),
   ``fpm_env.sh`` (exports exactly :data:`FPM_ENV_EXPORTED_VARS`, plus
   :data:`FPM_BARRIER_TIMEOUT_ENV` when the operator supplies it through
   ``extra_env``, plus :data:`FPM_LAUNCH_ENV_VARS` when the cell was
   rendered from a launch description), and ``run.sh`` (launches the engine
   in its own session via ``setsid`` and exits with the engine's exit code;
   contains no collection logic).
3. **This constants table.**
4. **The engine's result-file convention** -- Dynamo's native self-benchmark
   names per-DP-rank outputs by suffixing the configured output path
   (:func:`fpm_benchmark_result_name`). That convention belongs to the
   engine; both sides only replicate it.
5. **The launch description** -- :class:`FpmLaunchSpec`, the one structure a
   self-benchmark backend hands the Generator when it declares a cell's
   engine command, layout and lifecycle itself instead of leaving them to be
   read from the worker's argv. The Generator owns the infrastructure (Pod,
   GPUs, mounts, environment, the ``run.sh`` wrapper); the backend owns the
   measurement. Without a description the target renders a vLLM cell from
   the worker's argv.

In-pod consumers (``fpm_env.sh``, ``run.sh``, and the collector's staged
``fpm_exec.sh``) cannot import this module because the deployed image does
not ship ``aiconfigurator``. Their replicas of these facts are pinned by
contract tests on both sides instead:

* generator tests assert the rendered ``fpm_env.sh`` exports exactly
  :data:`FPM_ENV_EXPORTED_VARS` (plus the forwarded barrier tunable when
  supplied, plus :data:`FPM_LAUNCH_ENV_VARS` for a declared launch) and
  that ``run.sh`` consumes no ``FPM_*`` variables beyond
  :data:`FPM_ENV_EXPORTED_VARS` and :data:`FPM_RUN_ID_ENV`;
* collector tests assert ``fpm_exec.sh`` consumes only
  :data:`FPM_ENV_EXPORTED_VARS` (plus the :data:`FPM_BARRIER_TIMEOUT_ENV`
  tunable it defaults in-script and Collector-owned startup settings) and
  that its result-naming shell function matches
  :func:`fpm_benchmark_result_name` on a shared vector set. Generated-path
  tests verify :data:`FPM_FINALIZATION_TIMEOUT_ENV` reaches the parent
  runtime through the Collector's staged ``collector-runtime-env.sh`` in
  both Kubernetes and Slurm, before the child ``run.sh`` executes.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

# Kubernetes limits the whole DNS subdomain and the name part of a label key.
_KUBERNETES_DNS_COMPONENT = r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?"
FPM_K8S_DNS_SUBDOMAIN = rf"{_KUBERNETES_DNS_COMPONENT}(?:\.{_KUBERNETES_DNS_COMPONENT})*"
FPM_K8S_DNS_SUBDOMAIN_MAX_LENGTH = 253
FPM_K8S_LABEL_KEY = rf"(?:{FPM_K8S_DNS_SUBDOMAIN}/)?[A-Za-z0-9](?:[-A-Za-z0-9_.]{{0,61}}[A-Za-z0-9])?"
FPM_K8S_PLACEMENT_FIELDS = ("compute_domain_claim_template", "nvlink_clique_label")


def validate_fpm_k8s_placement(fields: dict[str, Any], *, executor: str, prefix: str = "") -> None:
    """Validate placement in probe launch facts or prefixed generator inputs."""
    template, clique = (prefix + name for name in FPM_K8S_PLACEMENT_FIELDS)
    if executor == "slurm":
        incompatible = [name for name in (template, clique) if fields.get(name) is not None]
        if incompatible:
            raise ValueError(f"Slurm FPM rejects Kubernetes placement fields: {', '.join(incompatible)}")
        return

    name = fields.get(template)
    if name is not None and (
        not isinstance(name, str)
        or len(name) > FPM_K8S_DNS_SUBDOMAIN_MAX_LENGTH
        or not re.fullmatch(FPM_K8S_DNS_SUBDOMAIN, name)
    ):
        raise ValueError(f"{template} must be a Kubernetes resource name")
    label = fields.get(clique)
    if label is not None and (
        not isinstance(label, str)
        or len(label.rpartition("/")[0]) > FPM_K8S_DNS_SUBDOMAIN_MAX_LENGTH
        or not re.fullmatch(FPM_K8S_LABEL_KEY, label)
    ):
        raise ValueError(f"{clique} must be a Kubernetes label key")


# Schema versions of the native benchmark result envelope written by Dynamo's
# InstrumentedScheduler (PR 11509). Schema 2 is the latency-only envelope.
# Schema 3 adds a ``power`` block to every FPM and is written only when the
# power window is enabled, including a window that reports ``unavailable``.
# The collector's validator accepts exactly these versions, and so does the
# staged runtime's completion checker for a cell rendered without a launch
# description: the Generator exports them comma-separated for such a cell. A
# declared launch names its own accepted versions
# (:attr:`FpmLaunchSpec.result_schema_versions`) and the Generator exports
# those instead, so this set is not widened for a backend that writes another
# envelope.
FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSIONS = frozenset({2, 3})
FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION = 3
# The latency-only envelope version, under its pre-power name.
FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSION = 2

# Power-window contract shared with Dynamo's self-benchmark (AISIM-1973).
# The engine flag that enables the window, and the shortest window that may be
# reported as measured, in seconds. The collector requests exactly this
# window; it must equal Dynamo's FPM_POWER_MIN_WINDOW_S. NVML counter
# calibration (2026-11-06) found a 100 ms update period on H200 and B200, so
# the minimum is max(1.0, 20 x 100 ms) = 2.0 s.
FPM_POWER_WINDOW_FLAG = "--benchmark-power-window-s"
FPM_POWER_MIN_WINDOW_S = 2.0
# Relative agreement required between the ranks' measured window lengths.
FPM_POWER_WINDOW_REL_TOL = 1e-3
# Decode power gate (AISIM-2375): on every rank, the median of the window's
# last FPM_POWER_LATENCY_GATE_EDGE_STEPS step wall times (``step_wall_times_s``)
# may differ from the median of its first ones by at most this fraction of the
# first (inclusive), over at least FPM_POWER_LATENCY_GATE_MIN_STEPS steps;
# otherwise the point keeps latency without power. The window's KV growth
# (``kv_drift_tokens``) is a diagnostic only.
FPM_POWER_MAX_LATENCY_DRIFT_FRAC = 0.10
FPM_POWER_LATENCY_GATE_EDGE_STEPS = 5
FPM_POWER_LATENCY_GATE_MIN_STEPS = 10

# Artifact names the Generator FPM target emits and the collector stages into
# every pod's working directory.
FPM_MANIFEST_FILENAME = "k8s_deploy.yaml"
FPM_RUN_SCRIPT_FILENAME = "run.sh"
FPM_ENV_FILENAME = "fpm_env.sh"

# Resource kinds a generated FPM manifest may contain. The collector applies
# the manifest blind and verifies each document individually; any other kind
# fails closed on both sides.
FPM_WORKLOAD_KINDS = frozenset({"Pod", "LeaderWorkerSet", "PodCliqueSet"})
FPM_AUXILIARY_KINDS = frozenset({"ComputeDomain"})

# Collector-owned pod identity label. The collector passes it (valued with the
# cell id) through ``K8sConfig.fpm_resource_labels``; the Generator must apply
# workload metadata labels to every pod template of every workload kind, and
# the collector selects pods exclusively through this label -- it never
# depends on Generator-chosen labels or on the workload kind.
FPM_CELL_LABEL = "aiconfigurator.nvidia.com/cell"

# Environment variables exported by the rendered ``fpm_env.sh``. Everything
# the collector's in-pod runtime needs from the Generator travels through
# these exports; the runtime consumes no other render-time fact.
#
# FPM_NODE_RANK / FPM_MASTER_ADDR are derived from the orchestrator's pod
# environment (LWS_WORKER_INDEX / LWS_LEADER_ADDRESS for LeaderWorkerSet,
# GROVE_PCLQ_POD_INDEX / GROVE_PCLQ_NAME + GROVE_HEADLESS_SERVICE for Grove).
# Pre-set FPM_NODE_RANK / FPM_MASTER_ADDR values take priority over both, so
# an operator-less environment can inject them explicitly. Discovery fails
# closed (exit 2) on a multinode cell whose environment yields no complete
# rank + leader answer, and on a non-numeric or out-of-range rank.
FPM_ENV_EXPORTED_VARS = (
    "FPM_NODE_COUNT",
    "FPM_DATA_PARALLEL_SIZE",
    "FPM_LOCAL_DATA_PARALLEL_SIZE",
    "FPM_BENCHMARK_MODE",
    "FPM_BENCHMARK_OUTPUT_PATH",
    "FPM_WAIT_TIMEOUT_SECONDS",
    "FPM_RESULT_SCHEMA_VERSION",
    "FPM_NODE_RANK",
    "FPM_MASTER_ADDR",
)

# Values of FPM_BENCHMARK_MODE: the phase one cell measures. ``agg`` runs
# prefill and decode points in one launch.
FPM_BENCHMARK_MODES = ("agg", "prefill", "decode")

# Lifecycle facts of a declared launch (:class:`FpmLaunchSpec`). The Generator
# exports both names through ``fpm_env.sh`` for every cell rendered from a
# launch description, whatever the value, and for no other cell: a cell
# without a description exports neither. That is why they are not members of
# :data:`FPM_ENV_EXPORTED_VARS`. Both names are reserved in ``extra_env`` of a
# declared cell, like the names of that tuple.
#
# FPM_EXITS_WHEN_DONE is "1" when the engine process ends by itself after its
# last point and "0" when it runs until it is stopped.
# FPM_DISCOVERY names the discovery service the engine needs before it
# starts: "etcd", or "none". It is not the rank and leader discovery of
# ``fpm_env.sh`` and not the collector's discovery of result files.
FPM_EXITS_WHEN_DONE_ENV = "FPM_EXITS_WHEN_DONE"
FPM_DISCOVERY_ENV = "FPM_DISCOVERY"
FPM_LAUNCH_ENV_VARS = (FPM_EXITS_WHEN_DONE_ENV, FPM_DISCOVERY_ENV)
FPM_DISCOVERY_MODES = ("etcd", "none")

# Backends whose self-benchmark may declare a launch. The Generator FPM target
# says why it takes no description for its other backends.
FPM_LAUNCH_BACKENDS = ("sglang",)

# Cross-boundary environment names the collector injects through the declared
# ``K8sConfig.extra_env`` input and the rendered scripts consume.
FPM_RUN_ID_ENV = "FPM_RUN_ID"
FPM_ENGINE_BENCHMARK_OUTPUT_ENV = "DYN_FPM_BENCHMARK_OUTPUT_PATH"

# Operator-tunable override for the DP completion barrier deadlines. Not a
# render fact: the collection runtime defaults it in-script. When supplied
# through ``K8sConfig.extra_env`` the Generator forwards it via ``fpm_env.sh``
# (never ``run.sh``) so it reaches the runtime that owns the barrier. Every
# other name in :data:`FPM_ENV_EXPORTED_VARS` is rejected in ``extra_env``:
# an export in ``run.sh`` would shadow the contract values for the engine
# while the collection runtime keeps the originals.
FPM_BARRIER_TIMEOUT_ENV = "FPM_COMPLETION_BARRIER_TIMEOUT_SECONDS"

# Collector-owned finalization deadline, supplied through K8sConfig.extra_env.
# Unlike the Generator-owned barrier export, the Collector forwards this in
# collector-runtime-env.sh so the parent runtime sees it before engine launch.
# fpm_exec.sh defaults to 120 seconds and rejects values outside 1..3600.
FPM_FINALIZATION_TIMEOUT_ENV = "FPM_FINALIZATION_TIMEOUT_SECONDS"

# In-pod results directory: the Generator mounts it and defaults the engine's
# benchmark output under it; the collector's runtime and transfer own its
# contents. Shell/in-pod replicas of this path are pinned by tests.
FPM_RESULTS_DIR = "/results"

# Result files the engine writes under /results. The exact per-rank names come
# from :func:`fpm_benchmark_result_name`; this glob is the documented sweep
# pattern for sites that scan a results tree (the engine may also emit merged
# artifacts such as ``benchmark_merged.json`` alongside the per-rank files).
FPM_BENCHMARK_RESULT_GLOB = "benchmark*.json"

# Resolved engine-config snapshots the rendered run script writes under
# /results, one per node. The Generator renders the template (its ``run.sh``
# substitutes ``{node_rank}`` at runtime); the collector's expected-marker
# validation sweeps the glob over the collected results tree. Both sides
# import the convention from here so it is spelled exactly once.
FPM_RESOLVED_CONFIG_TEMPLATE = "resolved-config-node{node_rank}.json"
FPM_RESOLVED_CONFIG_GLOB = "resolved-config*.json"


def fpm_resolved_config_name(node_rank: int) -> str:
    """Return the resolved-config snapshot filename for one node."""

    if not isinstance(node_rank, int) or isinstance(node_rank, bool) or node_rank < 0:
        raise ValueError("node_rank must be a non-negative integer")
    return FPM_RESOLVED_CONFIG_TEMPLATE.format(node_rank=node_rank)


def fpm_validate_resolved_config_path(output_path: str) -> None:
    """Reject resolved-config paths the collector's marker sweep cannot find.

    A Generator override may retain the ``{node_rank}`` placeholder that
    ``run.sh`` substitutes at runtime. The surrounding path and basename must
    still remain inside the collector's recursive discovery surface.
    """

    path = PurePosixPath(output_path)
    if not path.is_absolute() or any(part in (".", "..") for part in path.parts):
        raise ValueError(f"resolved-config path must be absolute without '.' or '..' segments: {output_path!r}")
    if PurePosixPath(FPM_RESULTS_DIR) not in path.parents:
        raise ValueError(f"resolved-config path must live under {FPM_RESULTS_DIR}: {output_path!r}")
    if not fnmatch.fnmatch(path.name, FPM_RESOLVED_CONFIG_GLOB):
        raise ValueError(
            f"resolved-config basename must match {FPM_RESOLVED_CONFIG_GLOB!r} "
            f"so collector marker discovery can find it: {output_path!r}"
        )


def fpm_validate_benchmark_output_path(output_path: str) -> None:
    """Reject benchmark output paths the collector could never discover.

    The in-pod completion gate waits on the configured path itself, but every
    collector discovery site (transfer observation, timing summary, native
    validation) sweeps :data:`FPM_BENCHMARK_RESULT_GLOB` under
    :data:`FPM_RESULTS_DIR`. A path outside that surface renders and passes
    the gate, then burns the whole measurement before failing at collection
    -- so the render must fail closed instead.

    Subdirectories under :data:`FPM_RESULTS_DIR` are permitted: the pod-side
    manifest enumerates ``/results`` recursively, the transfer recreates the
    relative directory layout, and every discovery sweep matches the glob
    recursively (``**/``) -- so a nested path stays discoverable end to end.
    """

    path = PurePosixPath(output_path)
    if not path.is_absolute() or any(part in (".", "..") for part in path.parts):
        raise ValueError(f"benchmark output path must be absolute without '.' or '..' segments: {output_path!r}")
    if PurePosixPath(FPM_RESULTS_DIR) not in path.parents:
        raise ValueError(f"benchmark output path must live under {FPM_RESULTS_DIR}: {output_path!r}")
    if not fnmatch.fnmatch(path.name, FPM_BENCHMARK_RESULT_GLOB):
        raise ValueError(
            f"benchmark output basename must match {FPM_BENCHMARK_RESULT_GLOB!r} "
            f"so collector discovery can find it: {output_path!r}"
        )
    if path.stem.endswith("_merged"):
        raise ValueError(f"benchmark output basename is reserved for merged artifacts: {output_path!r}")


def fpm_benchmark_result_name(output_path: str, dp_rank: int) -> str:
    """Return the engine's result path for one data-parallel rank.

    Mirrors Dynamo's native self-benchmark naming primitive (``Path.stem`` /
    ``Path.suffix``): rank 0 writes the configured output path unchanged;
    every other rank suffixes the file's stem with ``_dp<rank>`` before the
    suffix. Using the same primitive keeps edge inputs (hidden files,
    multi-dot names) byte-identical to the engine.
    """

    if not isinstance(dp_rank, int) or isinstance(dp_rank, bool) or dp_rank < 0:
        raise ValueError("dp_rank must be a non-negative integer")
    if dp_rank == 0:
        return output_path
    path = PurePosixPath(output_path)
    return str(path.with_name(f"{path.stem}_dp{dp_rank}{path.suffix}"))


def fpm_expected_result_paths(
    output_path: str,
    node_rank: int,
    local_data_parallel_size: int,
) -> list[str]:
    """Return the result paths for a node that hosts whole DP ranks.

    Node ``k`` hosts data-parallel ranks ``[k * local, (k + 1) * local)``.
    For a rank spanning nodes, the shell gate assigns results only to its leader.
    """

    if (
        not isinstance(node_rank, int)
        or isinstance(node_rank, bool)
        or not isinstance(local_data_parallel_size, int)
        or isinstance(local_data_parallel_size, bool)
        or node_rank < 0
        or local_data_parallel_size < 1
    ):
        raise ValueError("node_rank must be a non-negative integer and local_data_parallel_size a positive integer")
    start = node_rank * local_data_parallel_size
    return [
        fpm_benchmark_result_name(output_path, dp_rank) for dp_rank in range(start, start + local_data_parallel_size)
    ]


def fpm_workload_node_count(workload: dict[str, Any]) -> int:
    """Return the pod count a generated FPM workload document schedules.

    This enumerates the only manifest-internal fields the collector may read:
    ``spec.replicas`` (pinned to 1) and
    ``spec.leaderWorkerTemplate.size`` for a LeaderWorkerSet, and
    ``spec.replicas`` (also pinned to 1) plus the clique ``spec.replicas`` sum
    for a PodCliqueSet. Everything else inside the manifest is opaque to the
    collector.
    """

    kind = workload.get("kind")
    if kind == "Pod":
        return 1
    if kind == "LeaderWorkerSet":
        spec = workload.get("spec") or {}
        if not isinstance(spec, dict):
            raise ValueError("FPM LeaderWorkerSet spec must be a mapping")
        replicas = spec.get("replicas")
        if not isinstance(replicas, int) or isinstance(replicas, bool) or replicas != 1:
            raise ValueError("FPM LeaderWorkerSet spec.replicas must be 1")
        template = spec.get("leaderWorkerTemplate") or {}
        if not isinstance(template, dict):
            raise ValueError("FPM LeaderWorkerSet spec.leaderWorkerTemplate must be a mapping")
        size = template.get("size")
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise ValueError(f"FPM LeaderWorkerSet leaderWorkerTemplate.size must be a positive integer: {size!r}")
        return size
    if kind == "PodCliqueSet":
        spec = workload.get("spec") or {}
        if not isinstance(spec, dict):
            raise ValueError("FPM PodCliqueSet spec must be a mapping")
        replicas = spec.get("replicas")
        if not isinstance(replicas, int) or isinstance(replicas, bool) or replicas != 1:
            raise ValueError("FPM PodCliqueSet spec.replicas must be 1")
        template = spec.get("template") or {}
        if not isinstance(template, dict):
            raise ValueError("FPM PodCliqueSet spec.template must be a mapping")
        cliques = template.get("cliques") or []
        if not isinstance(cliques, list) or not cliques:
            raise ValueError("FPM PodCliqueSet requires at least one clique")
        total = 0
        for clique in cliques:
            if not isinstance(clique, dict) or not isinstance(clique.get("spec"), dict):
                raise TypeError("FPM PodCliqueSet cliques must be mappings with spec")
            clique_replicas = clique["spec"].get("replicas")
            if not isinstance(clique_replicas, int) or isinstance(clique_replicas, bool) or clique_replicas < 1:
                raise ValueError("FPM PodCliqueSet clique replicas must be positive integers")
            total += clique_replicas
        return total
    raise ValueError(f"unsupported generated FPM workload kind: {kind}")


def fpm_result_schema_version_text(versions: tuple[int, ...] | frozenset[int]) -> str:
    """Return the text of ``FPM_RESULT_SCHEMA_VERSION`` for accepted versions.

    Ascending and comma-separated: the form the staged completion checker
    splits into a set of integers.
    """

    return ",".join(str(version) for version in sorted(versions))


def _require_positive_int(name: str, value: object) -> None:
    # A plain int: the scripts are written from the text of the value, and a
    # subclass (bool, an enum member) may format differently.
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer: {value!r}")


@dataclass(frozen=True, kw_only=True)
class FpmLayout:
    """Parallel layout of one declared cell, in engine-neutral integers.

    ``tp`` is the attention tensor-parallel width of one data-parallel rank,
    ``pp`` the pipeline depth, ``dp`` the number of data-parallel ranks,
    ``cp`` the context-parallel width, ``moe_tp`` and ``moe_ep`` the tensor
    and expert widths of the MoE layers (1 and 1 for a dense model), and
    ``nodes`` the number of nodes the cell spans. Every size is that of the
    whole deployment, not of one node. No size is an engine flag: the backend
    that declares the launch translates them into its command.

    The Generator FPM target compares :attr:`total_gpus` with the GPUs of the
    worker it places and exports ``dp``. It reads neither ``moe_tp`` nor
    ``moe_ep``.
    """

    tp: int
    pp: int
    dp: int
    cp: int
    moe_tp: int
    moe_ep: int
    nodes: int

    def __post_init__(self) -> None:
        for name in ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep", "nodes"):
            _require_positive_int(f"layout.{name}", getattr(self, name))

    @property
    def total_gpus(self) -> int:
        """GPUs the cell occupies on all its nodes: ``tp * pp * dp * cp``."""

        return self.tp * self.pp * self.dp * self.cp


@dataclass(frozen=True, kw_only=True)
class FpmLaunchSpec:
    """What a self-benchmark backend declares about one cell's launch.

    The Generator FPM target places the cell and writes its three artifacts
    from this description and the backend's own deployment (image, resources,
    volumes, environment). It reads no engine flag: ``engine_command`` goes
    into ``run.sh`` token for token, and every collection fact in
    ``fpm_env.sh`` comes from a field here.

    * ``backend`` -- the Generator backend whose deployment hosts the cell;
      one of :data:`FPM_LAUNCH_BACKENDS`.
    * ``phase`` -- the value of ``FPM_BENCHMARK_MODE``.
    * ``output_path`` -- the value of ``FPM_BENCHMARK_OUTPUT_PATH``: where
      data-parallel rank 0 writes its result.
    * ``wait_timeout_seconds`` -- the value of ``FPM_WAIT_TIMEOUT_SECONDS``:
      the whole time the collection runtime waits for the results, counted
      from the start of ``run.sh``. Nothing is added to it.
    * ``layout`` -- the parallel layout; its GPU count must equal the GPUs
      of the worker.
    * ``engine_command`` -- the complete command, program first.
    * ``exits_when_done`` -- the value of ``FPM_EXITS_WHEN_DONE``.
    * ``discovery`` -- the value of ``FPM_DISCOVERY``. ``none`` is for one
      node only.
    * ``result_schema_versions`` -- the result envelope versions the
      completion checker accepts for this cell, exported as
      ``FPM_RESULT_SCHEMA_VERSION``; kept in ascending order.

    The words are plain ``str`` values and the integers plain ``int``
    values: a subclass such as an enum member is refused, because the scripts
    are written from the text of the value and a subclass may format
    differently.
    """

    backend: str
    phase: str
    output_path: str
    wait_timeout_seconds: int
    layout: FpmLayout
    engine_command: tuple[str, ...]
    exits_when_done: bool
    discovery: str
    result_schema_versions: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.backend) is not str or self.backend not in FPM_LAUNCH_BACKENDS:
            raise ValueError(f"launch backend must be one of: {', '.join(FPM_LAUNCH_BACKENDS)}; got {self.backend!r}")
        if type(self.phase) is not str or self.phase not in FPM_BENCHMARK_MODES:
            raise ValueError(f"launch phase must be one of: {', '.join(FPM_BENCHMARK_MODES)}; got {self.phase!r}")

        path = self.output_path
        if type(path) is not str:
            raise ValueError(f"launch output_path must be a string: {path!r}")
        fpm_validate_benchmark_output_path(path)
        # A trailing or doubled slash passes the shared check, and with a
        # trailing slash the shell and the Python naming of the rank files
        # disagree, so a description is held to the one spelling both sides
        # name alike.
        if "\0" in path or path.splitlines() != [path] or str(PurePosixPath(path)) != path:
            raise ValueError(f"launch output_path must be a normalized path on one line: {path!r}")

        _require_positive_int("launch wait_timeout_seconds", self.wait_timeout_seconds)
        if not isinstance(self.layout, FpmLayout):
            raise ValueError(f"launch layout must be an FpmLayout: {self.layout!r}")

        command = self.engine_command
        if not isinstance(command, (list, tuple)) or not command:
            raise ValueError("launch engine_command must be a non-empty list or tuple of strings")
        for token in command:
            # run.sh keeps the command on one line, and its readers split the
            # script with str.splitlines(), which also breaks at a carriage
            # return and at the other line boundaries of that method.
            if type(token) is not str or "\0" in token or (token and token.splitlines() != [token]):
                raise ValueError(f"launch engine_command tokens must be strings without line breaks: {token!r}")
        if not command[0]:
            raise ValueError("launch engine_command must start with the program to run")
        object.__setattr__(self, "engine_command", tuple(command))

        if not isinstance(self.exits_when_done, bool):
            raise ValueError(f"launch exits_when_done must be a bool: {self.exits_when_done!r}")
        if type(self.discovery) is not str or self.discovery not in FPM_DISCOVERY_MODES:
            raise ValueError(
                f"launch discovery must be one of: {', '.join(FPM_DISCOVERY_MODES)}; got {self.discovery!r}"
            )
        # The followers of a cell on several nodes take the leader's discovery
        # service as its liveness, so a cell without one has no form on more
        # than one node. The rule holds as long as that is the liveness signal.
        if self.discovery == "none" and self.layout.nodes != 1:
            raise ValueError(f"launch discovery 'none' is for one node only: layout.nodes={self.layout.nodes}")

        versions = self.result_schema_versions
        if not isinstance(versions, (list, tuple, set, frozenset)) or not versions:
            raise ValueError("launch result_schema_versions must be a non-empty collection of integers")
        for version in versions:
            _require_positive_int("launch result_schema_versions entries", version)
        if len(set(versions)) != len(versions):
            raise ValueError(f"launch result_schema_versions must not repeat a version: {list(versions)!r}")
        object.__setattr__(self, "result_schema_versions", tuple(sorted(versions)))
