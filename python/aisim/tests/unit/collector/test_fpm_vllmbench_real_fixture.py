# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result files that AISim's vLLM self-benchmark wrote on a real engine, from the reader to the Rust loader.

The other tests of the reader type their rank artifacts in. The files of ``fixtures/vllmbench_qwen3_06b_vllm_0350``
were written by the launcher itself, in a prefill cell and a decode cell that the collector rendered and started
with vLLM 0.35.0 and GPU iteration timing (its README says where, when and from which runtime files). They are
never regenerated here, so this module needs no vLLM: it holds the producer's real output against the reader,
the publication and the consumer of whatever tree it runs in.

A collector cell is a prefill cell or a decode cell, and the reader refuses a file of another mode, so the
fixture holds one launcher run per phase, both on the same points manifest.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

# The reader, the publication and the loader are AISim's. An interpreter that holds vLLM and no AISim package, as
# the one the scheduler tests of the launcher run in, skips this module.
pytest.importorskip("aisim_core")

from collector.fpm_forward import cli, planner
from collector.fpm_forward.database import (
    VLLM_SELFBENCH_CUDA_POLICY,
    aggregate_cell,
    validate_formal_database_commit,
    write_formal_database,
)
from collector.fpm_forward.entry import resolve_inputs
from collector.fpm_forward.native_artifact import VLLMBENCH_PRODUCER_NAME, validate_native_collection
from collector.fpm_forward.runner import _render_cell
from collector.model_cases import build_collection_case_plan

import aisim_core
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

pytestmark = pytest.mark.unit

pytest.importorskip("pyarrow")

FIXTURE = Path(__file__).parent / "fixtures" / "vllmbench_qwen3_06b_vllm_0350"
PHASES = ("prefill", "decode")
RESULT_FILES = ("benchmark.json", "benchmark_merged.json", "benchmark_merged_worker_probe.json")
MODEL = "Qwen/Qwen3-0.6B"
SYSTEM = "l40s"
VLLM_VERSION = "0.35.0"
ATTEMPT = "frozen-fixture"
# What a file of the fixture may not hold: a path of the machine that made it.
PRIVATE_PATHS = ("/home/", "/Users/", "/dev/shm/")
# A line of the README's list: the sha256 of a file, two spaces, its path in the fixture.
SHA256_LINE = re.compile(r"[0-9a-f]{64}  \S+").fullmatch


def _manifest() -> dict:
    return json.loads((FIXTURE / "benchmark-points.json").read_text())


def _rank_file(phase: str) -> dict:
    return json.loads((FIXTURE / phase / "benchmark.json").read_text())


def _coordinates(point: dict) -> tuple[int, int, int]:
    return point["batch_size"], point.get("total_prefill_tokens", 0), point["total_kv_read_tokens"]


def _retained(phase: str) -> dict[tuple[int, int, int], dict]:
    """The retained FPM of every point of a rank file of the fixture, by the coordinates of the point."""
    return {_coordinates(row["point"]): row["fpms"][0] for row in _rank_file(phase)["results"]}


def _plan(*flags: str):
    """The plan of the campaign that made the fixture, from the collector's own command line.

    The flags are those of that campaign which the plan depends on; the Slurm transport of the campaign is left
    out, and an image stands in, because nothing is started here.
    """
    arguments = cli._parser().parse_args(
        [
            *("--backend", "vllm", "--model-path", MODEL, "--model-architecture", "Qwen3ForCausalLM"),
            *("--gpu", SYSTEM, "--fpm-max-gpus", "1", "--fpm-gpu-counts", "1", "--fpm-parallel-presets", "tp"),
            *("--fpm-max-model-len", "1024", "--fpm-max-num-batched-tokens", "256", "--fpm-max-num-seqs", "16"),
            *("--fpm-max-prefill-isl", "256", "--fpm-max-prefill-batch-size", "16"),
            *("--fpm-backend-version", VLLM_VERSION, "--fpm-runtime-backend-version", VLLM_VERSION),
            *("--fpm-worker-type", "aggregated", "--fpm-prefill-cudagraph-policy", "runtime"),
            *("--fpm-gpu-memory-utilization", "0.45"),
            *("--fpm-weight-quantizations", "bfloat16", "--fpm-kv-cache-dtypes", "bfloat16"),
            *("--fpm-attention-backend", "auto", "--fpm-moe-backend", "auto"),
            *("--fpm-model-profile", str(FIXTURE / "fpm-model-profile.json")),
            *("--fpm-benchmark-points-file", str(FIXTURE / "benchmark-points.json")),
            *("--generator-set", "K8sConfig.k8s_image=example.invalid/vllm:test"),
            *flags,
        ]
    )
    case_plan = build_collection_case_plan(
        backend=arguments.backend,
        model_path=arguments.model_path,
        model_architecture=arguments.model_architecture,
        gpu_type=arguments.gpu,
        sm_version=arguments.sm,
        model_cases_path=arguments.model_cases,
    )
    return resolve_inputs(arguments, case_plan)


def _campaign(root: Path, *flags: str):
    """A campaign folder of the plan with the result files of the fixture in the place of each cell's pod.

    The cells are rendered by the collector, and the provenance file is the one it writes before it starts a
    cell. Returns the plan and the folder of each cell by its phase.
    """
    plan, overrides = _plan(*flags)
    root.mkdir(parents=True)
    (root / "generator-overrides.json").write_text(json.dumps(overrides))
    cells = {}
    for cell in plan.cells:
        cell_dir = root / "cells" / cell.cell_id
        raw = cell_dir / "raw" / "pod-0"
        raw.mkdir(parents=True)
        _render_cell(plan, cell, cell_dir, overrides)
        for name in RESULT_FILES:
            shutil.copy(FIXTURE / cell.workload_kind / name, raw / name)
        provenance = {
            "schema_name": "aic_fpm_collector_provenance",
            "schema_version": 1,
            "cell_id": cell.cell_id,
            "plan_sha256": plan.sha256,
            "attempt_id": ATTEMPT,
            "backend_version": VLLM_VERSION,
            "runtime": {"backend": "vllm", "backend_version": VLLM_VERSION},
        }
        (raw / "collector-provenance.json").write_text(json.dumps(provenance, sort_keys=True) + "\n")
        cells[cell.workload_kind] = (cell, cell_dir)
    assert sorted(cells) == sorted(PHASES)
    return plan, cells


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    """The fixture read and published once: the plan, the rows of each phase, and the published pair."""
    root = tmp_path_factory.mktemp("frozen-vllmbench")

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    with pytest.MonkeyPatch.context() as patch:
        # Plan without a git checkout and without a memory estimate, as test_fpm_vllm_producer.py does.
        patch.setattr(planner, "_git_revision", lambda: "frozen-fixture-revision")
        patch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)
        plan, cells = _campaign(root / "campaign")
        collections, rows = {}, {}
        for phase, (cell, cell_dir) in cells.items():
            collections[phase] = validate_native_collection(
                cell,
                cell_dir / "raw",
                expected_plan_sha256=plan.sha256,
                expected_attempt_id=ATTEMPT,
                expected_backend="vllm",
                expected_moe=False,
            )
            rows[phase] = aggregate_cell(plan, cell, cell_dir, expected_attempt_id=ATTEMPT)
        systems = root / "systems"
        parquet, metadata, skipped = write_formal_database(
            plan, [row for phase in PHASES for row in rows[phase]], systems_root=systems / "data"
        )
        assert skipped == ()
        committed = validate_formal_database_commit(
            parquet, metadata, plan, required_cells=tuple(cell for cell, _cell_dir in cells.values())
        )
    shutil.copy(Path(aisim_core.__file__).parent / "systems" / f"{SYSTEM}.yaml", systems)
    return {
        "plan": plan,
        "cells": cells,
        "collections": collections,
        "rows": rows,
        "sidecar": json.loads(metadata.read_text()),
        "committed": committed,
        "systems": systems,
    }


def test_the_fixture_is_what_the_launcher_wrote_in_a_gpu_timed_cell():
    manifest = _manifest()
    size = 0
    files = {}
    for path in sorted(FIXTURE.rglob("*")):
        if path.is_file():
            size += path.stat().st_size
            text = path.read_text(encoding="utf-8")
            assert not any(private in text for private in PRIVATE_PATHS), path.name
            files[path.relative_to(FIXTURE).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert size < 400_000
    # The files are the bytes the launcher wrote: the README of the fixture lists the sha256 of each.
    listed = dict(
        reversed(line.split("  ", 1)) for line in (FIXTURE / "README.md").read_text().splitlines() if SHA256_LINE(line)
    )
    files.pop("README.md")
    assert listed == files
    for phase in PHASES:
        rank = _rank_file(phase)
        assert rank["producer"]["name"] == VLLMBENCH_PRODUCER_NAME
        assert rank["producer"]["written_by"] == "scheduler"
        assert rank["producer"]["vllm_version"] == rank["engine"]["versions"]["vllm"] == VLLM_VERSION
        assert (rank["status"], rank["valid"], rank["usable"]) == ("complete", True, True)
        assert rank["config"]["mode"] == phase
        assert (rank["gpu_timing"]["requested"], rank["gpu_timing"]["status"]) == ("cuda-event", "complete")
        # The points of the run are those of the manifest, and every recorded step has its GPU time.
        assert sorted(_retained(phase)) == sorted(_coordinates(point) for point in manifest[phase])
        for fpm in _retained(phase).values():
            assert fpm["gpu_time"] > 0 and fpm["wall_time"] > 0
            for raw in fpm["benchmark_measurement"]["raw_fpms"]:
                assert raw["gpu_time"] * 1000 == pytest.approx(raw["benchmark_sample"]["gpu_timing"]["elapsed_ms"])
        # A collector cell names the executor backend, and the launcher records the one the engine ran with.
        engine = rank["launcher"]["engine"]
        assert (engine["distributed_executor_backend"], engine["distributed_executor_backend_defaulted"]) == (
            "mp",
            False,
        )
        merged = json.loads((FIXTURE / phase / "benchmark_merged.json").read_text())
        assert merged["launcher"] == rank["launcher"]
        assert len(merged["results"]) == len(manifest[phase])
        assert json.loads((FIXTURE / phase / "benchmark_merged_worker_probe.json").read_text())


def test_the_reader_takes_the_gpu_time_of_every_point_of_both_cells(published):
    manifest = _manifest()
    for phase in PHASES:
        collection = published["collections"][phase]
        assert collection.gpu_timed is True
        assert collection.gpu_timing["status"] == "complete"
        assert len(collection.points) == len(manifest[phase])
        retained = _retained(phase)
        rows = published["rows"][phase]
        assert sorted(_coordinates(row) for row in rows) == sorted(retained)
        for row in rows:
            fpm = retained[_coordinates(row)]
            assert row["workload_kind"] == phase
            assert row["measurement_policy"] == VLLM_SELFBENCH_CUDA_POLICY == "vllm_selfbench_ar_model_step_cuda_v1"
            assert row["timing_scope"] == "model_step_cuda"
            assert (row["measurement_reduction"], row["source_sample_count"]) == ("single_sample", 1)
            # The row holds the GPU time of the step, not the host-clock interval beside it.
            assert row["latency_ms"] == pytest.approx(fpm["gpu_time"] * 1000, rel=1e-12)
            assert row["latency_ms"] != pytest.approx(fpm["wall_time"] * 1000, rel=1e-6)
    # A dense model whose engine names the Hub snapshot it loaded offline: the decode rows keep the regime of the
    # self-benchmark. A prefill row carries no regime; the rank file says that the prefix of the one cached
    # point was seeded by real forward passes.
    assert {row["kv_seed_regime"] for row in published["rows"]["decode"]} == {"skip:dense_model_content_insensitive"}
    assert {row["kv_seed_regime"] for row in published["rows"]["prefill"]} == {"n/a"}
    assert sorted(row["kv_seed_regime"] for row in _rank_file("prefill")["results"]) == [
        "not_applicable",
        "not_applicable",
        "real_prefix",
    ]


def test_the_published_pair_carries_the_policy_of_the_gpu_time(published):
    sidecar = published["sidecar"]
    assert sidecar["measurement_policy"] == VLLM_SELFBENCH_CUDA_POLICY
    assert sidecar["timing_scope"] == "model_step_cuda"
    assert sidecar["schema_version"] == 7
    # The commit holds the rows of both cells and of no other.
    assert sorted(published["committed"]["cell_rows"]) == sorted(
        published["cells"][phase][0].cell_id for phase in PHASES
    )


def test_the_rust_loader_prices_every_row_with_the_gpu_time_of_its_step(published):
    profile = json.loads((FIXTURE / "fpm-model-profile.json").read_text())
    (deployment,) = profile["deployments"]
    model = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=MODEL,
            system=SYSTEM,
            backend="vllm",
            backend_version=VLLM_VERSION,
            worker_type="aggregated",
            tp=deployment["tp"],
            pp=deployment["pp"],
            attention_dp=deployment["dp"],
            moe_tp_size=deployment["moe_tp"],
            moe_ep_size=deployment["moe_ep"],
            fpm_profile=profile,
            systems_paths=(str(published["systems"]),),
            estimation_mode="fpm_interpolation",
            fallback_policy="deny",
            estimator_config={"fpm_interpolation": {"method": "direct"}, "correction": {"enabled": False}},
        )
    )
    try:
        for phase in PHASES:
            retained = _retained(phase)
            for row in published["rows"][phase]:
                batch, new_tokens, kv_tokens = _coordinates(row)
                if phase == "prefill":
                    scheduled = {
                        "num_prefill_requests": batch,
                        "sum_prefill_tokens": new_tokens,
                        "sum_prefill_kv_tokens": kv_tokens,
                    }
                else:
                    scheduled = {"num_decode_requests": batch, "sum_decode_kv_tokens": kv_tokens}
                # One entry per attention-DP rank; the cells of the fixture have one rank.
                priced = model.estimate_forward_pass_time_ms([{"version": 1, "scheduled_requests": scheduled}])
                assert priced == pytest.approx(retained[_coordinates(row)]["gpu_time"] * 1000, rel=1e-9)
    finally:
        model.close()


def test_a_plan_on_the_host_clock_refuses_the_gpu_timed_files(tmp_path, monkeypatch):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "frozen-fixture-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)
    plan, cells = _campaign(tmp_path / "campaign", "--fpm-timing-source", "host")
    for cell, cell_dir in cells.values():
        with pytest.raises(ValueError, match="does not match the clock of its plan"):
            aggregate_cell(plan, cell, cell_dir, expected_attempt_id=ATTEMPT)
