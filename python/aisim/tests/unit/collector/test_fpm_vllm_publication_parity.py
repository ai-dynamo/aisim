# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The same measurement gives the same published rows through the self-benchmark contract as it gave without it.

``fixtures/vllmbench_published_rows/rows.json`` holds the rows and the sidecar that an earlier form of AISim's vLLM
producer published from files it had recorded on real engines, in result version 2 (its README says how). Here the
launcher of today gets the recorded run as its engine: the facts, the plan and the passes of ``_RecordedCore`` are
those of the file, and everything behind them is real. That is the request and the command of the rendered cell, the
report files, the launcher with the shared driver, the validation of the host, the rows, the published pair and its
check.

Compared are all columns and the sidecar. Three columns name the producer and its plan and cannot be the same
(``OF_THE_PRODUCER``). A latency that matches says little alone: the faults that would stay unseen are in the columns
beside it, which say how the cached state of a row was made and which time it holds.

No engine is started. Only the recorded files hold real times.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from collector.fpm_forward import database, planner, runner, selfbench_host, vllm_backend
from collector.fpm_forward.native_artifact import COLLECTOR_PROVENANCE_FILENAME
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.selfbench_api import REQUEST_FILENAME
from collector.fpm_forward.selfbench_registry import plan_backend

import aisim_core
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel, fpm_profile

from . import _fake_vllm_engine as fake
from ._results_dir import redirect_results_dir
from .test_fpm_vllm_host_path import driver, launch, plan_of_command, pod_process

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).parent / "fixtures"
PUBLISHED = json.loads((FIXTURES / "vllmbench_published_rows" / "rows.json").read_text())
ATTEMPT = "recorded-run"
PHASES = ("prefill", "decode")
# The column with the tokens that a step of a phase without cached prefill tokens is priced by.
TOKENS = {"prefill": "total_prefill_tokens", "decode": "total_kv_read_tokens"}
# The columns that name the producer of a row or its plan: the id of a cell holds the name of its producer.
OF_THE_PRODUCER = ("cell_id", "source_plan_sha256", "runtime_grid_digest")
GRAPH_NUMBERS = {
    "unpadded_tokens": "num_unpadded_tokens",
    "padded_tokens": "num_padded_tokens",
    "paddings": "num_paddings",
}
# The caps of a generated grid, by their name in a recorded file, with the entry that sets each for a cell.
CAP_ENTRIES = {
    "decode_max_kv_read_token_samples": "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES",
    "decode_max_batch_size_samples": "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES",
}


# ---------------------------------------------------------------------------------------------------------------
# A recorded run as the engine of a launch
# ---------------------------------------------------------------------------------------------------------------


class _RecordedCore(fake.Core):
    """The FAKE engine with the facts, the plan and the passes of a recorded run.

    ``world.recording`` holds the rank files of the run, in result version 2. What the producer writes today and did
    not then is made of what the files say.
    """

    def __init__(self, world, config) -> None:
        super().__init__(world, config)
        self.recording = world.recording
        assert len(self.recording) == self.ranks
        self.measured = [
            {row["point"]["benchmark_id"]: row for row in payload["results"]} for payload in self.recording
        ]

    def facts(self) -> None:
        for rank, payload in enumerate(self.recording):
            engine, graph = payload["engine"], payload["cudagraph"]
            snapshot = {
                **{
                    key: engine[key]
                    for key in ("scheduler", "attention", "quantization", "kv_cache", "speculative", "versions")
                },
                "parallel": {key: value for key, value in engine["parallel"].items() if key != "data_parallel_rank"},
                "model": {**engine["model"], "has_expert_layers": self.world.experts, "has_state_layers": False},
                "graph": {**graph, "resolution": "pre_resolution"},
                "recurrent_state": payload["recurrent_state"],
            }
            limits = ("max_model_len", "max_num_scheduled_tokens", "max_num_running_reqs", "num_gpu_blocks")
            self.write(
                "facts",
                rank,
                limits={key: payload["limits"][key] for key in limits},
                block_tokens=payload["limits"]["block_size"],
                vocab_size=payload["synthetic_prompts"]["vocab_size"],
                engine=copy.deepcopy(snapshot),
                timing=self.timing(),
            )

    def planning(self) -> dict:
        first = self.recording[0]
        common, cache, graph = first["capacity"]["common"], first["engine"]["kv_cache"], first["cudagraph"]
        warmed, block = first.get("kvwarm") or {}, first["limits"]["block_size"]
        usable = ("usable_blocks_without_watermark", "usable_blocks_with_watermark")
        manager = {
            "cross_attention": False,
            "admission_cap": None,
            "ring_blocks": None,
            "mamba_mode": None,
            "checkpoint_blocks": 0,
            "speculative_blocks": 0,
            "state_role": None,
        }
        groups = cache["groups"]
        return {
            "limits": {
                key: common[key]
                for key in ("max_model_len", "max_num_scheduled_tokens", "max_num_running_reqs", *usable)
            },
            "cache": {
                "block_tokens": block,
                "hash_block_tokens": block,
                "cache_block_tokens": cache["block_size"],
                "prefix_caching": cache["enable_prefix_caching"],
                "lookahead_tokens": 0,
                "prefix_proof_tokens": 0,
                "minimum_tail_tokens": 0,
                "long_prefill_token_threshold": 0,
                "block_aligned_split": False,
                "managers": [
                    {"type": group.get("manager", group["type"]), "block_tokens": group["block_size"], **manager}
                    for group in groups
                ],
            },
            "graphs": {
                "prefill_mode": graph["prefill_mode"],
                "decode_mode": graph["decode_mode"],
                "prefill_sizes": graph["prefill_capture_sizes"],
                "decode_sizes": graph["capture_sizes"],
            },
            "splits": None,
            "warmup": {
                "strategy": "shared_chains" if warmed.get("warm_eligible") else "none",
                "skip_reason": warmed.get("skip_reason"),
            },
        }

    def _step_record(self, rank: int, benchmark_id: int) -> dict:
        (fpm,) = self.measured[rank][benchmark_id]["fpms"]
        measurement = fpm["benchmark_measurement"]
        passes, iterations = [], []
        for raw in measurement["raw_fpms"]:
            sample, seen = raw["benchmark_sample"], raw["benchmark_sample"]["cudagraph"]
            graph = None
            if seen["status"] == "observed":
                graph = {"mode": seen["runtime_mode"], **{key: seen[name] for key, name in GRAPH_NUMBERS.items()}}
            passes.append(
                fake.record.pass_record(
                    start=sample["timing"]["start_monotonic"],
                    end=sample["timing"]["end_monotonic"],
                    basis=sample["timing"]["basis"],
                    forward_index=sample["forward_index"],
                    scheduled=raw["scheduled_requests"],
                    graph=graph,
                )
            )
            if self.gpu:
                timed = sample["gpu_timing"]
                iterations.append((timed["iteration_index"], timed["elapsed_ms"]))
        prompts = measurement["prompts"]
        return fake.record.step_record(
            benchmark_id=benchmark_id,
            dp_rank=rank,
            passes=passes,
            iterations=iterations if self.gpu else None,
            planned_samples=measurement["expected_internal_samples"],
            prompts={"sha256": prompts["sha256"], "requests": len(prompts["requests"])},
            preparation=measurement["preparation"],
        )

    def report_row(self, point: dict) -> None:
        if not self.rows:
            # The steps of the recorded run must fit into the time of this one.
            self.world.skip(max(payload["timing"]["benchmark_elapsed_seconds"] for payload in self.recording))
        recorded = self.measured[0][point["benchmark_id"]]
        keys = ("point_type", "batch_size", "total_prefill_tokens", "total_kv_read_tokens")
        assert [point[key] for key in keys] == [recorded["point"][key] for key in keys]
        stamps = [reason for reason in recorded["point"]["sample_reasons"] if reason in contract.STATE_STAMPS]
        stamped = {**point, "sample_reasons": [*point["sample_reasons"], *stamps]}
        state, method = fake.record.row_state(stamped, self.plan.inputs["warmup"]["skip_reason"])
        steps = {rank: self._step_record(rank, point["benchmark_id"]) for rank in range(self.ranks)}
        self.write("measured", point=stamped, state=state, state_method=method, rank_fpms=steps)
        self.rows += 1

    def end_payload(self) -> dict:
        payload = super().end_payload()
        # The warm-up of the ranks is the same in every recorded run.
        warmed = self.recording[0].get("kvwarm") or {}
        points = ("points_real_kv", "points_fake_fallback", "points_gate_skipped")
        return {
            **payload,
            "warmup_records": self.recording[0]["warmup_evidence"]["records"],
            "kvwarm": {"stages": warmed.get("stages", []), **{key: warmed.get(key, 0) for key in points}},
        }


def _recorded_world(recording: list[dict], experts: bool) -> fake.World:
    """A FAKE vLLM whose engine is the recorded run, and whose config says what the recorded engine ran with."""
    first = recording[0]
    world = fake.World(version=first["engine"]["versions"]["vllm"], experts=experts)
    world.recording = recording

    def edit(config) -> None:
        graph = first["cudagraph"]
        config.compilation_config = SimpleNamespace(
            cudagraph_mode=fake._mode(graph["mode"]),
            cudagraph_capture_sizes=graph["capture_sizes"],
            max_cudagraph_capture_size=graph["max_capture_size"],
        )
        config.cache_config.block_size = first["engine"]["kv_cache"]["block_size"]
        config.scheduler_config.async_scheduling = first["engine"]["scheduler"]["async_scheduling"]

    world.edit_config = edit
    return world


def collect(plan, cell, overrides: dict, folder: Path, recording: list[dict], *, change=None) -> Path:
    """Render ``cell``, run its launcher on the recorded run and keep the files as the cell loop keeps them.

    ``change`` edits the request of the cell before it is rendered. Returns the folder of the cell.
    """
    cell_dir, results = folder / "cells" / cell.cell_id, folder / "results"
    cell_dir.mkdir(parents=True)
    (folder / "generator-overrides.json").write_text(json.dumps(overrides))
    with pytest.MonkeyPatch.context() as patch:
        redirect_results_dir(patch, results)
        entries = selfbench_host.operator_entries(plan_backend(plan), plan, cell, overrides, smoke=False)
        values = selfbench_host.request_values(
            plan, cell, entries.generator_overrides, smoke=False, entries=entries.request_values
        )
        request = selfbench_host.build_request(plan, cell, values, attempt_id=ATTEMPT)[0]
        if change is not None:
            change(request)
        rendered = selfbench_host.render_cell(plan, cell, cell_dir, request=request, entries=entries)
    with pod_process() as process:
        process.setattr(fake, "Core", _RecordedCore)
        # The rows of both forms name the run that the engine made.
        named = SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=recording[0]["run_id"]))
        process.setattr(driver, "uuid", named)
        world = _recorded_world(recording, request["target"]["model"]["has_expert_layers"])
        code = launch(process, world, cell_dir / REQUEST_FILENAME, list(rendered.engine_argv))
    (cell_dir / "raw").mkdir()
    results.rename(cell_dir / "raw" / "pod-0")
    version = plan.runtime_backend_version
    provenance = {
        "schema_name": "aic_fpm_collector_provenance",
        "schema_version": 1,
        "cell_id": cell.cell_id,
        "plan_sha256": plan.sha256,
        "attempt_id": ATTEMPT,
        "backend_version": version,
        "runtime": {"backend": "vllm", "backend_version": version},
    }
    (cell_dir / "raw" / "pod-0" / COLLECTOR_PROVENANCE_FILENAME).write_text(json.dumps(provenance))
    assert code == 0, json.loads((cell_dir / "raw" / "pod-0" / "benchmark.json").read_text())["error"]
    return cell_dir


# ---------------------------------------------------------------------------------------------------------------
# The published campaigns
# ---------------------------------------------------------------------------------------------------------------


def _recording(name: str) -> list[dict]:
    """The rank files of a recorded run. A fixture with several ranks holds them under ``ranks``."""
    document = json.loads((FIXTURES / name).read_text())
    return document.get("ranks", [document])


def _planned(arguments: list[str], recordings: dict[str, list[dict]], data: Path):
    """The plan of a published campaign for AISim's producer of today, and its deployment inputs."""
    plan, overrides = plan_of_command([word.format(fixtures=FIXTURES) for word in arguments])
    entries = {}
    for recording in recordings.values():
        if plan.options.benchmark_points_json is None:
            entries |= {entry: str(recording[0]["config"][cap]) for cap, entry in CAP_ENTRIES.items()}
    if plan.capability.is_moe:
        # The texts of the recorded run. The launcher reads the file, and the recorded passes do not depend on it.
        data.write_text(json.dumps([{"conversations": [{"value": "FAKE text " * 20}]}]))
        entries["DYN_BENCH_KV_WARMUP_DATASET"] = str(data)
    overrides = copy.deepcopy(overrides)
    overrides["K8sConfig"]["extra_env"] = [{"name": name, "value": value} for name, value in entries.items()]
    return plan, overrides


@dataclasses.dataclass
class Publication:
    """A campaign of today that published the recorded runs of a case."""

    plan: object
    cells: dict
    folders: dict
    rows: dict
    table: list[dict]
    columns: dict
    sidecar: dict
    systems: Path


def _publish(case: str, folder: Path, *, systems: Path | None = None) -> Publication:
    frozen = PUBLISHED[case]
    recordings = {phase: _recording(name) for phase, name in frozen["recordings"].items()}
    plan, overrides = _planned(frozen["arguments"], recordings, folder / "conversations.json")
    cells = {phase: next(cell for cell in plan.cells if cell.workload_kind == phase) for phase in recordings}
    with pytest.MonkeyPatch.context() as patch:
        if case == "one GPU with experts, GPU clock":
            # The collector switches prefix caching off for a decode cell on one GPU. The recorded run was started by
            # hand with it, so that one GPU shows a cell with computed and with synthetic contexts.
            patch.setattr(runner, "_decode_prefix_caching_mode", lambda *_arguments, **_keywords: "enabled")
        folders = {phase: collect(plan, cells[phase], overrides, folder / phase, recordings[phase]) for phase in cells}
    rows = {
        phase: database.aggregate_cell(plan, cells[phase], folders[phase], expected_attempt_id=ATTEMPT)
        for phase in cells
    }
    systems = folder / "systems" if systems is None else systems
    parquet, metadata, skipped = database.write_formal_database(
        plan, [row for phase in rows for row in rows[phase]], systems_root=systems / "data"
    )
    assert skipped == ()
    database.validate_formal_database_commit(parquet, metadata, plan, required_cells=tuple(cells.values()))
    table = pq.read_table(parquet)
    columns = {field.name: str(field.type) for field in table.schema}
    sidecar = json.loads(metadata.read_text())
    return Publication(plan, cells, folders, rows, table.to_pylist(), columns, sidecar, systems)


@pytest.fixture(scope="module", autouse=True)
def _hermetic_plans():
    """Plan without a git checkout and without a memory estimate."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(planner, "_git_revision", lambda: "recorded-revision")
        patch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)
        for name in contract.RETIRED_ENV_NAMES:
            patch.delenv(name, raising=False)
        vllm_backend._model_defaults.cache_clear()
        yield


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    """Each case published once, by its name."""
    made: dict[str, Publication] = {}

    def of(case: str) -> Publication:
        if case not in made:
            made[case] = _publish(case, tmp_path_factory.mktemp("published"))
        return made[case]

    return of


@pytest.mark.parametrize("case", PUBLISHED)
def test_the_published_rows_are_those_of_the_earlier_form(published, case):
    frozen, found = PUBLISHED[case], published(case)

    assert found.columns == frozen["columns"]
    assert [{key: value for key, value in row.items() if key not in OF_THE_PRODUCER} for row in found.table] == [
        {**frozen["every_row"], **row} for row in frozen["rows"]
    ]
    for row in found.table:
        assert row["cell_id"] == found.cells[row["workload_kind"]].cell_id
        assert row["source_plan_sha256"] == found.plan.sha256


@pytest.mark.parametrize("case", PUBLISHED)
def test_the_sidecar_is_that_of_the_earlier_form(published, case):
    frozen, found = PUBLISHED[case], published(case)
    sidecar = dict(found.sidecar)

    assert sidecar.pop("source_plan_sha256") == [found.plan.sha256]
    digests = {row["runtime_grid_digest"] for row in found.table}
    assert sidecar.pop("runtime_grid_digests") == sorted(digests)
    assert re.fullmatch("[0-9a-f]{64}", sidecar.pop("parquet_sha256"))
    classified = sidecar.pop("kv_seed_classification", None)
    assert sidecar == frozen["sidecar"]
    if frozen["dense_cells"] is None:
        assert classified is None
    else:
        # The readers of a pair take the regime of a dense decode row from this list of cells.
        assert frozen["dense_cells"] == {"policy": classified["policy"], "cells": 1}
        assert classified["cells"] == [found.cells["decode"].cell_id]


def test_the_cases_hold_what_a_latency_does_not_show():
    """What the frozen rows are good for: both clocks, every seed regime of a cell that vLLM measures, and both
    reductions. A case that is lost from the fixture would otherwise leave no trace."""

    def held(column: str) -> dict[str, set]:
        return {
            case: {{**frozen["every_row"], **row}.get(column) for row in frozen["rows"]}
            for case, frozen in PUBLISHED.items()
        }

    dense = {"n/a", "skip:dense_model_content_insensitive"}
    assert held("kv_seed_regime") == {
        "dense, GPU clock": dense,
        "dense, host clock": dense,
        "two ranks, GPU clock": {"real_kv"},
        "two ranks, host clock": {"real_kv"},
        "one GPU with experts, GPU clock": {"real_kv", "fake_fallback"},
    }
    assert held("source_sample_count") == {
        "dense, GPU clock": {1},
        "dense, host clock": {None},
        "two ranks, GPU clock": {3},
        "two ranks, host clock": {None},
        "one GPU with experts, GPU clock": {1, 3},
    }
    assert {case: frozen["sidecar"]["measurement_policy"] for case, frozen in PUBLISHED.items()} == {
        case: database.VLLM_SELFBENCH_CUDA_POLICY if "GPU clock" in case else database.SINGLE_SAMPLE_MEASUREMENT_POLICY
        for case in PUBLISHED
    }


# ---------------------------------------------------------------------------------------------------------------
# The published pair
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("first", "second"), [("GPU", "host"), ("host", "GPU")])
def test_rows_of_the_other_clock_are_not_merged_into_a_published_pair(published, tmp_path, first, second):
    systems = tmp_path / "systems"
    shutil.copytree(published(f"dense, {first} clock").systems, systems)
    found = published(f"dense, {second} clock")
    before = sorted((path.name, path.read_bytes()) for path in systems.rglob("fpm_forward_perf.*"))
    with pytest.raises(ValueError, match="^cannot mix GPU-timed and host-clock FPM rows in one database: "):
        database.write_formal_database(
            found.plan, [row for phase in PHASES for row in found.rows[phase]], systems_root=systems / "data"
        )
    assert sorted((path.name, path.read_bytes()) for path in systems.rglob("fpm_forward_perf.*")) == before


def test_a_plan_on_the_host_clock_refuses_the_files_of_a_gpu_timed_cell(published):
    """A plan freezes its clock, and the clock is part of its hash. So the files of a run on the other clock are those
    of another plan, which the request in them names; with the plan of the files the rows would name the host clock."""
    on_the_gpu, on_the_host = published("dense, GPU clock"), published("dense, host clock")
    assert on_the_gpu.plan.sha256 != on_the_host.plan.sha256
    for phase in PHASES:
        with pytest.raises(ValueError, match="^Collector provenance plan mismatch: "):
            database.aggregate_cell(
                on_the_host.plan, on_the_host.cells[phase], on_the_gpu.folders[phase], expected_attempt_id=ATTEMPT
            )


def test_a_dense_row_keeps_its_regime_only_when_the_engine_ran_the_checkpoint_of_the_plan(published, tmp_path):
    """The engine of the recorded run names the folder of the snapshot that it loaded. Another snapshot than the one
    that the plan pins is another model, and the synthetic contexts of its rows then stand for nothing."""
    found, frozen = published("dense, GPU clock"), PUBLISHED["dense, GPU clock"]
    recording = _recording(frozen["recordings"]["decode"])
    model = recording[0]["engine"]["model"]
    assert found.plan.fpm_profile.model_revision in model["model"]
    model["model"] = model["model"].replace(found.plan.fpm_profile.model_revision, "d" * 40)
    _plan, overrides = _planned(frozen["arguments"], {"decode": recording}, tmp_path / "conversations.json")
    folder = collect(found.plan, found.cells["decode"], overrides, tmp_path / "another", recording)

    rows = database.aggregate_cell(found.plan, found.cells["decode"], folder, expected_attempt_id=ATTEMPT)

    assert {row["kv_seed_regime"] for row in rows} == {"fake_fallback"}
    assert [row["latency_ms"] for row in rows] == [row["latency_ms"] for row in found.rows["decode"]]


def test_a_recorded_file_itself_is_no_result_of_a_cell(published, tmp_path):
    """The collector has no reader for the earlier form, and a cell that holds one says what it found."""
    found = published("dense, GPU clock")
    folder = tmp_path / "cell"
    shutil.copytree(found.folders["decode"], folder)
    recorded = FIXTURES / PUBLISHED["dense, GPU clock"]["recordings"]["decode"]
    shutil.copy(recorded, folder / "raw" / "pod-0" / "benchmark.json")
    with pytest.raises(ValueError, match="names the schema None and the schema version 2, and a result names .* and 4"):
        database.aggregate_cell(found.plan, found.cells["decode"], folder, expected_attempt_id=ATTEMPT)


@pytest.mark.parametrize("case", PUBLISHED)
def test_the_native_loader_prices_the_rows_of_every_case(published, tmp_path, monkeypatch, case):
    engine = pytest.importorskip("aisim_core.sdk.engine", reason="the native extension is not built")
    from aisim_core.sdk.operations.fpm_forward import _CELL_MATCH_COLUMNS, _norm_identity
    from aisim_core.sdk.perf_database import PerfDatabase

    found = published(case)
    systems = tmp_path / "systems"
    shutil.copytree(found.systems, systems)
    shutil.copy(Path(aisim_core.__file__).parent / "systems" / f"{found.plan.system}.yaml", systems)
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "1")
    read = PerfDatabase(found.plan.system, "vllm", found.plan.runtime_backend_version, systems_root=str(systems))
    handle = engine.EngineHandle.for_database(read, systems_path=str(systems))

    def priced(row: dict) -> float:
        phase, batch = row["workload_kind"], row["batch_size"]
        operation = {
            "name": f"fpm_forward_{phase}",
            "phase": phase,
            "model_path": row["model_path"],
            "match_identity": [_norm_identity(row[key]) for key in _CELL_MATCH_COLUMNS],
            "sol_ops": [],
            "interpolation": "direct",
        }
        ((_name, latency, *_more),) = handle.evaluate_ops_json(
            json.dumps([{"FpmForward": operation}]),
            is_context=phase == "prefill",
            batch_size=batch,
            s=row[TOKENS[phase]] // batch,
        )
        return latency

    # Left out: a prefill row with cached tokens, which another operation asks for; a decode row whose context is a
    # stand-in for a computed one, which the table does not price; and a point whose tokens are not the same number
    # for each request, which this call cannot name.
    direct = [
        row
        for row in found.table
        if row["kv_seed_regime"] != "fake_fallback"
        and not (row["workload_kind"] == "prefill" and row["total_kv_read_tokens"])
        and row[TOKENS[row["workload_kind"]]] % row["batch_size"] == 0
    ]
    assert len(direct) >= 3
    assert [priced(row) for row in direct] == pytest.approx([row["latency_ms"] for row in direct], rel=1e-9)


@pytest.mark.parametrize("case", ["dense, GPU clock", "dense, host clock"])
def test_the_rust_loader_prices_every_row_with_its_time(published, tmp_path, monkeypatch, case):
    # The loader checks the architecture of the profile against the pinned checkpoint, which a test does not fetch.
    pinned = json.loads((FIXTURES / "vllmbench_published_rows" / "qwen3-config.json").read_text())
    monkeypatch.setattr(fpm_profile, "_load_pinned_checkpoint_config", lambda *_: pinned)
    found = published(case)
    systems = tmp_path / "systems"
    shutil.copytree(found.systems, systems)
    shutil.copy(Path(aisim_core.__file__).parent / "systems" / f"{found.plan.system}.yaml", systems)
    profile = json.loads((FIXTURES / "vllmbench_qwen3_06b_vllm_0350" / "fpm-model-profile.json").read_text())
    (deployment,) = profile["deployments"]
    model = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=found.plan.model_path,
            system=found.plan.system,
            backend="vllm",
            backend_version=found.plan.runtime_backend_version,
            worker_type="aggregated",
            tp=deployment["tp"],
            pp=deployment["pp"],
            attention_dp=deployment["dp"],
            moe_tp_size=deployment["moe_tp"],
            moe_ep_size=deployment["moe_ep"],
            fpm_profile=profile,
            systems_paths=(str(systems),),
            estimation_mode="fpm_interpolation",
            fallback_policy="deny",
            estimator_config={"fpm_interpolation": {"method": "direct"}, "correction": {"enabled": False}},
        )
    )
    try:
        for row in found.table:
            batch, cached = row["batch_size"], row["total_kv_read_tokens"]
            scheduled = (
                {"num_decode_requests": batch, "sum_decode_kv_tokens": cached}
                if row["workload_kind"] == "decode"
                else {
                    "num_prefill_requests": batch,
                    "sum_prefill_tokens": row["total_prefill_tokens"],
                    "sum_prefill_kv_tokens": cached,
                }
            )
            priced = model.estimate_forward_pass_time_ms([{"version": 1, "scheduled_requests": scheduled}])
            assert priced == pytest.approx(row["latency_ms"], rel=1e-9)
    finally:
        model.close()


# ---------------------------------------------------------------------------------------------------------------
# The evidence of a published cell
# ---------------------------------------------------------------------------------------------------------------


def _change_prompts(recording: list[dict]) -> None:
    recording[0]["results"][0]["fpms"][0]["benchmark_measurement"]["prompts"]["sha256"] = "b" * 64


def _change_pool(recording: list[dict]) -> None:
    recording[0]["limits"]["num_gpu_blocks"] += 1


def _change_nothing(_recording: list[dict]) -> None:
    pass


def _evidence(found: Publication, phase: str, cell_dir: Path) -> dict:
    """The measurement evidence of a validated cell folder, and that it has none of its workers."""
    backend, cell, raw = plan_backend(found.plan), found.cells[phase], cell_dir / "raw"
    collection = selfbench_host.validate_collection(backend, cell, raw, expected_plan_sha256=found.plan.sha256)
    execution = backend.execution_evidence(found.plan, cell, raw, collection)
    # A recorded run holds no observation of its workers, and a result never stands in for one.
    assert (execution["status"], execution["observed_workers"]) == ("incomplete", [])
    assert "worker execution observations missing for ranks [(0, 0, 0)]" in execution["missing_evidence"]
    return backend.measurement_evidence(cell, raw, collection)


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize(
    ("change", "status", "reason"),
    [
        (_change_nothing, "comparable", None),
        (_change_prompts, "mismatch", "rank 0: prompts differs"),
        (_change_pool, "mismatch", "runtime_identity differs"),
    ],
    ids=["nothing", "prompts", "KV pool"],
)
def test_a_second_launch_is_compared_by_what_it_ran_on(published, tmp_path, phase, change, status, reason):
    found = published("dense, GPU clock")
    frozen = PUBLISHED["dense, GPU clock"]
    recording = _recording(frozen["recordings"][phase])
    recording[0]["run_id"] = "c" * 32
    change(recording)
    _plan, overrides = _planned(frozen["arguments"], {phase: recording}, tmp_path / "conversations.json")
    again = collect(found.plan, found.cells[phase], overrides, tmp_path / "again", recording)

    first, second = (_evidence(found, phase, folder) for folder in (found.folders[phase], again))

    key = next(key for key, entry in first["points"].items() if entry["point"]["benchmark_id"] == 1)
    compared = plan_backend(found.plan).compare_measurements(first, second, point_key=key)
    assert compared["status"] == status, compared["reasons"]
    assert compared["reasons"] == ([] if reason is None else [reason])
