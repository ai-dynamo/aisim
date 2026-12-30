# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the collector host asks of a self-benchmark backend.

A backend is one engine whose cells are planned and run through the self-benchmark contract
(``runtime/selfbench_contract.py``). ``selfbench_registry.py`` holds the backends by name, and shared code of the
collector asks it for the backend of a plan instead of comparing the name of an engine.

This module imports nothing of the collector when it is loaded, so the registry, a backend and the shared
modules can each import it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from aisim.fpm_contract import FpmLaunchSpec, FpmLayout

    from .capabilities import ModelCapabilityProfile
    from .config import FPMCollectionOptions
    from .native_artifact import NativeCollection, SglangPointsSource
    from .planner import FPMCell, FPMCollectionPlan
    from .runtime.selfbench_contract import BackendRules
    from .types import ParallelTopology

# The name of the request file of a cell, in the folder of the cell on the host and in the staging folder of
# the pod.
REQUEST_FILENAME = "request.json"

# The places from which a variable of an operator can reach the pod of a cell, each by the words a refusal names
# it with: the two lists of the deployment inputs, and the environment of the collector process, which a cell
# on Slurm inherits.
CHANNEL_EXTRA_ENV = "K8sConfig.extra_env"
CHANNEL_POD_SPEC = "K8sConfig.worker_extra_pod_spec.mainContainer.env"
CHANNEL_COLLECTOR = "the environment of the collector"
# The main container of the worker in the pod spec, by the words a refusal names it with, and the two keys of it
# that give the command of the pod. The host makes one entry of this channel for each of the two keys that the
# container holds, whatever the key holds: the entry is named by the key and has no value.
CHANNEL_POD_COMMAND = "K8sConfig.worker_extra_pod_spec.mainContainer"
POD_COMMAND_KEYS = ("args", "command")

# The readers of a collected campaign, by the names a backend is asked about them (``check_campaign_reader``).
# The repeatability comparison and the readiness check of the collector's command name themselves. A caller
# that names none is taken for the guided route (``aisim onboard``), whose workspace and profile it reads.
READER_REPEATABILITY = "repeatability"
READER_READINESS = "readiness"
READER_ONBOARD = "onboard"

# The switches of the two adapters of Dynamo's vLLM worker that run without a power window. The collector gives
# a cell no window where its inputs hold one of them with the value 1 (runner.py ``_cell_generator_overrides``),
# and the request of such a cell asks for none (selfbench_host.py ``_placeholder_base``). A backend whose
# plans measure power in every cell refuses such an entry by its name (``Backend.check_deployment``).
ADAPTERS_WITHOUT_POWER = ("DYN_FPM_DSV41_REAL_KV", "DYN_FPM_GLM53FLASH_REAL_KV")


class OperatorEntry(NamedTuple):
    """One variable that an operator sets for the pod of a cell, or one key of the command that the pod spec
    holds (``CHANNEL_POD_COMMAND``), as ``Backend.read_cell_entries`` reads it."""

    # One of the four channels above.
    channel: str
    # The name of the variable; for an entry of ``CHANNEL_POD_COMMAND`` the key, one of ``POD_COMMAND_KEYS``.
    name: str
    # The text of the entry. None where the reader holds no value: an entry of the pod spec, a variable of the
    # collector's environment, and an entry of ``K8sConfig.extra_env`` that is a reference whose variable was
    # not read.
    value: str | None
    # An entry of the backend policy of a cell, and not of the deployment inputs of the campaign.
    policy: bool = False


class EntryReading(NamedTuple):
    """What the entries of an operator give one cell: what ``Backend.read_cell_entries`` returns."""

    # What the entries give the request of the cell, by request field.
    request_values: dict[str, Any]
    # The names of the entries of ``K8sConfig.extra_env`` whose value the request holds. The host takes them
    # out of the deployment inputs of the cell, so the pod holds no variable of them.
    consumed: frozenset[str]
    # The names of the entries of ``K8sConfig.extra_env`` that have no effect in this cell. They stay in the
    # deployment inputs.
    ignored: frozenset[str]
    # The names of the entries of ``K8sConfig.extra_env`` whose rule needs a value that the entry does not
    # hold. Nothing is decided for them.
    undecided: frozenset[str]


class PointGeneration(NamedTuple):
    """The words of ``point_generation`` in a plan document that depend on the backend."""

    # The module or class that plans the points of a cell.
    owner: str
    # The rule by which a planned point is admitted to a run.
    point_admission: str
    # What must hold before the points of a cell are planned.
    precondition: str


class Infrastructure(NamedTuple):
    """Where a cell runs, as far as the render of a backend needs it (``Backend.render``)."""

    # The folder of the pod in which every staged file of the cell lies, the request among them.
    staging_dir: str
    # The parallel layout of the cell, as the Generator places it.
    layout: FpmLayout
    # The executor of the plan: ``kubernetes`` or ``slurm``.
    executor: str
    # Whether the plan of the cell measures power. It is true for every cell of such a plan, also for a smoke
    # start, whose request asks for no power window. The one cell it is false for is a cell whose deployment
    # inputs switch on an adapter of Dynamo's vLLM worker that has no power window. The field is for a backend
    # whose image must be able to measure the window and that holds its pod to that in the preflight of every
    # start. No backend reads it yet: SGLang's preflight has no such check, and an SGLang point whose energy
    # cannot be read keeps its latency and has no power, which one line of the host's log counts
    # (selfbench_host.py ``validate_collection``, step 7).
    power_required: bool = False


class Launch(NamedTuple):
    """How a backend starts one cell: what ``Backend.render`` returns."""

    # The launch description for the Generator's FPM target. Its engine command is the whole command of the
    # cell, program first.
    spec: FpmLaunchSpec
    # The names of the files the backend needs in the staging folder of the pod, the request among them
    # (``REQUEST_FILENAME``). The files that carry a cell of any backend into the pod are not named here.
    staged_files: tuple[str, ...]
    # The command the gate runs before it starts the engine command.
    preflight_command: tuple[str, ...]
    # How long the host waits for the cell, counted from before the preflight.
    host_timeout_seconds: int
    # The request file of the cell: the bytes to stage, and their digest (``run.request_sha256`` of a result).
    request_text: str
    request_sha256: str
    # The arguments of the engine itself: the words of the engine command that the backend's own entry point
    # hands on to the engine.
    engine_argv: tuple[str, ...]


class CellEvidence(NamedTuple):
    """What the host read of one collected cell, for ``Backend.validate_evidence``."""

    # The rank results of the cell in rank order, as their files hold them. Each is complete, has no skipped
    # point and was accepted by the contract validator with the rules of the backend
    # (``selfbench_contract.validate_rank_set``).
    rank_results: tuple[dict[str, Any], ...]
    # The request file of the cell folder: its document as the file holds it, and the digest of its bytes.
    request: dict[str, Any]
    request_sha256: str
    # The arguments of the engine in the record of the launch (``Launch.engine_argv``).
    engine_argv: tuple[str, ...]
    # The release of the backend's distribution that the provenance file of the pod records as installed.
    runtime_version: str
    # What the caller holds of the plan of the cell. None stands for what a caller without a plan cannot say:
    # the hash of the plan, the attempt, whether the planner takes the model for one with expert layers,
    # where the points of a cell come from (``native_artifact.plan_points_source``), and whether the plan
    # measures power.
    plan_sha256: str | None
    attempt_id: str | None
    has_expert_layers: bool | None
    points: SglangPointsSource | None
    measures_power: bool | None = None


class PublishedMeasurement(NamedTuple):
    """What the rows of a cell say of how a point was measured: what ``Backend.published_measurement`` returns."""

    # The time of a step record that a row publishes, by its name in a result (``protocol.timing.metric``).
    metric: str
    # The measurement policy of the rows, and the two repeat counts that belong to it.
    measurement_policy: str
    warmup_repeats: int
    measurement_repeats: int


@runtime_checkable
class Backend(Protocol):
    """One engine of the self-benchmark, as the collector host uses it."""

    # The name of the backend: the backend of a plan and ``target.backend`` of a request.
    name: str
    # The package whose installed version is the runtime identity of a cell.
    distribution: str
    # The rules the host and the pod both run: standard library only and staged into the pod.
    rules: BackendRules
    # The words a plan document carries about the points of its cells.
    point_generation: PointGeneration
    # Whether a plan measures the power of each point when the operator does not say.
    power_by_default: bool
    # The measurement policy of the rows of a publication that carries power: the one name every row and the
    # sidecar of such a publication hold, and the name ``published_measurement`` gives for a collection that
    # carries power (``NativeCollection.powered``). None for a backend that measures no power, whose
    # collections with power are refused when they are published.
    power_measurement_policy: str | None
    # The key of the resolved configuration of a cell that holds True for an engine that ran without graphs, by
    # its dotted path (database.py ``_observed_backend_markers``). A plan without graphs (--fpm-enforce-eager)
    # expects it in the configuration every cell leaves.
    eager_marker: str
    # Whether the pure TP layout is planned for a model with expert layers.
    moe_pure_tp: bool

    def capabilities(self, version: str | None) -> dict[str, Any]:
        """The capability table of the backend at one release (``selfbench_contract.check_capabilities``).

        The table is the backend's own: its checks and its render read it, and nothing outside the backend does.
        """
        ...

    def check_plan_inputs(
        self,
        *,
        options: FPMCollectionOptions,
        collector_config: dict[str, Any],
        fpm_profile: object,
        runtime_instrumentation: object,
        runtime_launch: object,
        runtime_configuration: str,
    ) -> None:
        """Refuse the inputs of a plan that the backend cannot take, before the model is resolved.

        The arguments are those of ``planner.build_collection_plan``. Raises ``ValueError`` with the refusal.
        """
        ...

    def check_plan(
        self,
        *,
        backend_version: str | None,
        capability: ModelCapabilityProfile,
        execution: tuple[str, ...],
        topologies: tuple[ParallelTopology, ...],
        options: FPMCollectionOptions | None = None,
    ) -> None:
        """Refuse a model or a cell that the backend cannot measure, before a cell of the plan is built.

        ``backend_version`` is the release of the engine that the plan names, ``capability`` what the planner
        resolved of the model, ``execution`` the execution identity every cell gets, and ``topologies`` the
        candidate topologies, one per cell and phase. ``options`` are the options of the plan: what they ask of
        the self-benchmark request (``FPMCollectionOptions.selfbench_request``) is refused here, where the
        facts of the model and of the cells that a capability rule can depend on are known. Without them only
        the model and the cells are checked. Raises ``ValueError`` with the refusal.
        """
        ...

    def check_plan_entries(
        self,
        entries: Sequence[OperatorEntry],
        *,
        options: FPMCollectionOptions,
        capability: ModelCapabilityProfile,
        smoke: bool,
    ) -> tuple[str, ...]:
        """Refuse the variables of an operator that a cell of the plan would be refused for, when the plan is made.

        ``entries`` are the variables under the names that a request replaces
        (``selfbench_contract.RETIRED_ENV_NAMES``), each with its channel: those of the deployment inputs of
        the campaign, a reference to a variable of the caller without a value, and those of the collector's
        environment that a cell would inherit. With those of the deployment inputs comes one entry of
        ``CHANNEL_POD_COMMAND`` for each key of ``POD_COMMAND_KEYS`` that the main container of the worker holds
        in the pod spec: it is named by the key, stands under no retired name and holds no value. What such an
        entry is for a plan is the backend's to say: a backend that writes the command of its cells itself
        refuses the plan for it. ``options`` and ``capability`` are those of the plan, and
        ``smoke`` says whether the cells of this start are those of a smoke run. The backend decides each
        entry as ``read_cell_entries`` decides it, for every kind of cell that the options plan, and leaves an
        entry whose rule needs a value that it does not hold to the cell. No cell exists where a plan is made,
        so the backend has to know which caps the collector's own argument list sets in each kind of cell
        (runner.py ``_cell_generator_overrides``).

        Returns the lines that tell the operator which entries have no effect, for the caller to print. Each
        returned line is printed as it is and names the program.
        Raises ``ValueError`` that names every refused entry by its channel and its name, and no value.
        """
        ...

    def read_collector_flags(self, cli_args: Sequence[str]) -> dict[str, Any]:
        """What the collector's argument list of a cell gives the request of that cell, by request field.

        The mapping holds ``workload.points.source`` for every list, also for one that names no points file:
        the host reads it to hold the list against the points file of the cell
        (``selfbench_host.request_values``).
        """
        ...

    def request_defaults(self) -> dict[str, Any]:
        """The fields of a request whose default is the backend's own, by request field."""
        ...

    def request_facts(self, plan: FPMCollectionPlan, cell: FPMCell) -> dict[str, Any]:
        """The fields of the request of ``cell`` that the backend decides and no option, entry or default sets."""
        ...

    def read_cell_entries(
        self,
        entries: Sequence[OperatorEntry],
        *,
        plan: FPMCollectionPlan,
        cell: FPMCell,
        collector_fields: Mapping[str, Any],
    ) -> EntryReading:
        """What the variables an operator sets give ``cell``, and which of them the backend refuses.

        ``entries`` are the variables under the names that a request replaces
        (``selfbench_contract.RETIRED_ENV_NAMES``) and the keys of the command that the pod spec holds
        (``CHANNEL_POD_COMMAND``, as ``check_plan_entries`` is handed them), each with its channel, and
        ``collector_fields`` is what ``read_collector_flags`` returned for the cell. An entry of
        ``CHANNEL_POD_COMMAND`` gives the request nothing and is named in nothing that is returned: the backend
        refuses the cell for it or leaves it alone. The backend decides for each other entry whether its value
        goes into the request of the cell, whether it has no effect there, or whether the cell is refused for
        it. An entry without a value is decided where the rule of its name needs none, and is named as
        undecided otherwise. An entry with ``policy=True`` is refused or has no effect; the host takes a
        consumed name out of the deployment inputs of the campaign only. An entry under one of the two warm-up
        names (config.py ``FPM_KV_WARMUP_DEFAULTS``) is taken or refused: the host sends neither name to the
        pod.

        Raises ``ValueError`` that names every refused entry by its channel and its name, and no value. The
        refusal starts with ``cell <cell id>: ``.
        """
        ...

    def entries_notice(self, cell: FPMCell, channel: str, names: Sequence[str]) -> str:
        """The line that tells the operator that entries have no effect on ``cell``.

        ``names`` are the names of the entries of ``channel`` that ``read_cell_entries`` reported as without
        an effect, in the order of the deployment inputs. The host logs the line as it is, once for the cell
        (``selfbench_host.OperatorEntries.notice``). It names the cell, the channel and every name, and no
        value: the backend words it, as it words the lines of ``check_plan_entries`` for the plan.
        """
        ...

    def sampling_facts(self, plan: FPMCollectionPlan, cell: FPMCell, *, generated: bool) -> dict[str, str]:
        """What the sampling record of ``cell`` says of the backend's own way to sample, by the key of the record.

        The collector writes the record of a cell (runner.py ``_selfbench_sampling_metadata``): the points
        file of a plan with one, and the caps that the request of a generated prefill grid holds. What the
        backend returns here is added after them: facts of its engine or of its launcher that no request
        field holds, read from the plan and the cell. ``generated`` says whether the points of the cell are
        generated; they are those of a points file otherwise. A backend with nothing to add returns an empty
        mapping.
        """
        ...

    def check_deployment(self, plan: FPMCollectionPlan, cell: FPMCell, generator_overrides: dict[str, Any]) -> None:
        """Refuse the deployment inputs of ``cell`` that cannot start the backend, before anything is rendered."""
        ...

    def render(self, request: dict[str, Any], infrastructure: Infrastructure) -> Launch:
        """The launch of one cell, from its request and from where it runs.

        ``request`` is the request document of the cell (``selfbench_host.build_request``). Everything the
        engine is started with comes from it, so the request a result echoes says what was run. Nothing is
        written and nothing is read from a file of the cell: the same request and the same infrastructure give
        the same launch. Raises ``ValueError`` for a request the backend cannot start.
        """
        ...

    def validate_evidence(self, evidence: CellEvidence, cell: FPMCell, plan: FPMCollectionPlan | None = None) -> None:
        """Refuse the results of a collected cell that are not what a cell of this backend publishes.

        ``evidence`` is what the host read of the cell (``selfbench_host.validate_collection``): results that
        the contract validator accepted, the request file and the record of the launch of the cell folder,
        the release the provenance file records, and what the caller holds of the plan. The contract
        validator compares a result with nothing outside it. Every check runs on the evidence and the cell,
        so a caller with a plan and one without hold the same things; ``plan`` is the plan object where a
        caller has it, and None otherwise.

        The host has held the following before this call, for a cell of every backend
        (``selfbench_host.hold_evidence``), so no backend holds them again:

        - every rank result echoes the request file of the cell folder (``evidence.request``), and its
          ``run.request_sha256`` is the digest of the bytes of that file (``evidence.request_sha256``);
        - ``engine.argv`` of every rank result is the argument list in the record of the launch
          (``evidence.engine_argv``);
        - the request is that of ``cell`` (``run.cell_id``), and that of the plan and of the attempt where the
          caller names them (``evidence.plan_sha256`` and ``evidence.attempt_id``);
        - the request measures the phase of ``cell``, in the layout of ``cell`` and under its KV-cache label,
          which the rows of the cell are published under;
        - ``engine.version`` of every rank result is the release that the provenance file of the pod records
          as installed (``evidence.runtime_version``).

        After this call the host holds the points of every rank result to the grid rules of the backend
        (``selfbench_host.hold_grid``). What a backend holds here is its own: what its rows publish and what
        the caller holds of the plan beyond its hash (``evidence.has_expert_layers``, ``evidence.points``,
        ``evidence.measures_power``). Raises ``ValueError`` with the refusal.
        """
        ...

    def published_measurement(self, collection: NativeCollection) -> PublishedMeasurement:
        """How the rows of a cell publish the points of ``collection``: the time, the policy and its repeats.

        ``collection`` is the validated collection of the cell, as ``database.aggregate_cell`` holds it.
        """
        ...

    def check_campaign_reader(self, reader: str) -> None:
        """Refuse a reader of a collected campaign that cannot read a campaign of the backend.

        ``reader`` is one of the names above (``READER_REPEATABILITY``, ``READER_READINESS``,
        ``READER_ONBOARD``). Raises ``ValueError`` with the refusal, which says what to run instead.
        """
        ...

    def execution_evidence_basis(self, plan: FPMCollectionPlan) -> dict[str, Any]:
        """Where the execution evidence of the cells of ``plan`` comes from, before a file of a cell is read.

        Returns ``source`` and ``warnings`` as ``execution_evidence`` returns them for a cell of the plan.
        A report states both for every cell and once for the campaign, also for a cell whose files could
        not be read.
        """
        ...

    def execution_evidence(
        self,
        plan: FPMCollectionPlan,
        cell: FPMCell,
        raw_root: Path,
        collection: NativeCollection,
        *,
        evidence_version: int = 2,
    ) -> dict[str, Any]:
        """What shows how a collected cell was executed, for the readiness and the repeatability reports.

        ``raw_root`` is the ``raw`` folder of the cell folder and ``collection`` its validated collection:
        the caller validates first. Where the evidence comes from is the backend's to say: the observations
        its workers wrote, or the record its results hold of the engine. So is whether a cell is held back
        for an observation that it lacks, the one of the CPUs its processes ran on among them.

        Returns a mapping with these keys:

        - ``status``: ``qualified``, ``incomplete`` (evidence is missing) or ``failed`` (evidence contradicts
          the plan). Only a qualified cell is ready, and only qualified launches are compared.
        - ``missing_evidence`` and ``failures``: the sentences behind the other two statuses.
        - ``source`` and ``scope``: where the evidence comes from, as a word and as a sentence for the
          operator.
        - ``cpu_affinity``: a mapping with ``status``, ``policy_required``, ``missing_evidence`` and
          ``failures``. What it lacks is in ``missing_evidence`` above as well where the backend holds a
          cell back for it, and in ``warnings`` where it does not.
        - ``warnings``: what the operator is told and no cell is held back for.
        - ``identity``: what two launches of the cell must share to be compared, as JSON data. A backend
          whose evidence is the observations of its workers returns them under ``observed_workers`` in its
          place, and the reports compare the identity fields of those.
        """
        ...

    def measurement_evidence(
        self, cell: FPMCell, raw_root: Path, collection: NativeCollection, *, evidence_version: int = 2
    ) -> dict[str, Any]:
        """How the points of a collected cell were measured, as ``compare_measurements`` compares it.

        Returns a mapping with ``schema_version`` (``evidence_version``), ``runtime_run_id``, ``reasons`` (why
        the evidence of the cell is not established; empty when it is), ``status`` and ``points``: by the key
        of its coordinates (repeatability.py ``_point_key``), each point with ``status`` (``recorded`` or
        ``unestablished``) and ``reasons``. Everything else in it is the backend's own and is read by its
        comparison alone.
        """
        ...

    def compare_measurements(
        self, reference: dict[str, Any], candidate: dict[str, Any], *, point_key: str, same_context: bool = True
    ) -> dict[str, Any]:
        """Whether two launches measured one point under the same recorded conditions.

        ``reference`` and ``candidate`` are what ``measurement_evidence`` returned for the two launches.
        ``same_context`` says that both ran the same list of points; a point of a subset is not held to be
        the point of the whole list. Returns ``status`` (``comparable``, ``unestablished`` or ``mismatch``)
        and ``reasons``. The times are not read: whether they agree is the caller's to say.
        """
        ...
