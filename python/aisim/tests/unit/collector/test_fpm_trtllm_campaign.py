# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import pytest
from collector.fpm_forward.cli import _parser
from collector.fpm_forward.config import FPMCollectionOptions
from collector.fpm_forward.runtime_instrumentation import canonical_json, freeze_instrumentation, load_instrumentation
from collector.fpm_forward.trtllm_plan import BUNDLED_MANIFEST, IMAGE_SHA256, MODEL, POINTS, SYSTEM, build_plan
from collector.fpm_forward.trtllm_runner import (
    _cell_context,
    _validate_clock,
    publish_campaign,
    query_published_profile,
)

from . import test_fpm_trtllm_observer as simulated

pytestmark = pytest.mark.unit


def _plan():
    options = replace(
        FPMCollectionOptions.from_args(_parser().parse_args(["--fpm-max-gpus", "2"])),
        measure_power=True,
        benchmark_points_json=canonical_json({"schema_version": 1, **{key: [point] for key, point in POINTS.items()}}),
        benchmark_points_sha256="grid",
    )
    return build_plan(MODEL, SYSTEM, options, load_instrumentation(BUNDLED_MANIFEST), "revision", IMAGE_SHA256)


def test_frozen_trtllm_plan_binds_observer_and_points(tmp_path):
    plan = _plan()
    frozen = freeze_instrumentation(plan.runtime_instrumentation, tmp_path / "bundle")
    assert frozen.sha256 == plan.to_dict()["bundle_sha256"]
    assert [cell.workload_kind for cell in plan.cells] == ["prefill", "decode"]
    with pytest.raises(ValueError, match="explicit points"):
        build_plan(MODEL, SYSTEM, replace(plan.options, benchmark_points_json=None), frozen, "revision", IMAGE_SHA256)


@pytest.mark.parametrize(
    ("baseline_power", "shutdown", "shifted_reads"),
    [
        (200.5, True, ()),
        (None, True, ()),
        (200.5, False, ()),
        (200.5, True, ("energy_start", "energy_end")),
        (200.5, True, ("energy_end",)),
    ],
)
def test_observed_campaign_publishes_both_points(tmp_path, monkeypatch, baseline_power, shutdown, shifted_reads):
    plan = _plan()
    arms = []
    receipt = {
        "gpu_uuids": ["GPU-0", "GPU-1"],
        "mean_w_per_gpu": 200.5,
        "serving_frames_s": 100,
        "arm_finished_s": 5.0,
    }
    for cell in plan.cells:
        with monkeypatch.context() as patch:
            out = tmp_path / cell.workload_kind
            raw = out / "raw" / "node-0"
            ctx = _cell_context(plan, cell, cell.cell_id, "1")
            patch.setattr(simulated, "context", lambda _: ctx)
            simulated.run(
                raw, patch, phase=cell.workload_kind, read_cost=0.005, count=16 if shutdown else 6, shutdown=shutdown
            )
            arms.append((cell, cell.cell_id, out, receipt | {"mean_w_per_gpu": baseline_power}, receipt))
            if shutdown:
                (leader_path,) = raw.glob("trtllm-*/rank-0.json")
                leader = json.loads(leader_path.read_text())
                for read in shifted_reads:
                    for bound in ("before_s", "after_s"):
                        leader[read][bound] += 30
                if shifted_reads:
                    leader_path.write_text(json.dumps(leader))
                reason, clock = _validate_clock(raw, {"GPU-0", "GPU-1"}, arm_finished_s=receipt["arm_finished_s"])
                if shifted_reads:
                    assert reason == "ambiguous_energy_boundaries"
                    assert clock["boundary_displacement_s"] == pytest.approx(30.005)
                else:
                    assert reason is None
                    assert clock["boundary_displacement_s"] == pytest.approx(0.005)
                    assert clock["common_energy_window_s"] == pytest.approx(2.095)
            else:
                assert not any(raw.glob("trtllm-*/published.json"))

    parquet, rows, summary = publish_campaign(plan, arms, tmp_path / "systems")
    assert parquet.is_file()
    assert {row["workload_kind"] for row in rows} == {"prefill", "decode"}
    assert all(row["latency_ms"] == pytest.approx(210) for row in rows)
    expected = pytest.approx(620 / 2.1) if shutdown and baseline_power is not None and not shifted_reads else None
    if shifted_reads:
        assert all(entry["power_unavailable_reason"] == "ambiguous_energy_boundaries" for entry in summary.values())
    assert all(row["power_w"] == expected for row in rows)
    assert all(entry["serving_rate_change_pct"] == 0 for entry in summary.values())
    # Use the compiled profile query on the same schema-8 file just published.
    query = query_published_profile(plan, parquet, rows)
    assert all(point["power_w"] == expected for point in query.values())


def _rank(rank, anchor, completions, outside=0.0, **extra):
    steps = [{"completed_s": stamp, "outside_s": outside} for stamp in completions]
    return {"rank": rank, "anchor": {"completed_s": anchor}, "steps": steps, **extra}


def _clock_files(tmp_path, *, leader=None, peer=None, start=(1.0, 1.001), end=(3.21, 3.211)):
    """Write two rank records for a 10-step 0.22 s window with a 1 ms NVML read at each end."""
    scope = tmp_path / "trtllm-scope"
    scope.mkdir()
    energy = {"GPU-0": 1, "GPU-1": 2}
    reads = [{"before_s": before, "after_s": after, "energy_mj": energy} for before, after in (start, end)]
    records = (
        _rank(0, 1.0, [1.0 + 0.22 * i for i in range(1, 11)], outside=0.002)
        | {"energy_start": reads[0], "energy_end": reads[1]}
        | (leader or {}),
        _rank(1, 1.0, [1.0 + 0.22 * i for i in range(1, 12)], outside=0.002) | (peer or {}),
    )
    for index, record in enumerate(records):
        (scope / f"rank-{index}.json").write_text(json.dumps(record))
    return tmp_path


def test_direct_rank_records_pass_the_clock_check(tmp_path):
    reason, details = _validate_clock(_clock_files(tmp_path), {"GPU-0", "GPU-1"}, arm_finished_s=10.0)
    assert reason is None
    assert details["nvml_read_s"] == pytest.approx(0.002)
    assert details["common_energy_window_s"] == pytest.approx(2.209)


@pytest.mark.parametrize(
    "peer",
    [
        # Rank 1 completes its anchor 0.5 s after the opening read returns.
        _rank(1, 1.5, [1.0 + 0.22 * i for i in range(1, 12)], outside=0.002),
        # Rank 1 completes the final window step 0.8 s after the closing read returns.
        _rank(1, 1.0, [*(1.0 + 0.22 * i for i in range(1, 10)), 4.0, 4.1], outside=0.002),
        # Rank 1 schedules the first window step before the opening read returns.
        _rank(1, 1.0, [1.0 + 0.22 * i for i in range(1, 12)], outside=0.0005),
    ],
    ids=["late_anchor", "late_closing", "early_schedule"],
)
def test_peer_boundary_violations_are_ambiguous(tmp_path, peer):
    reason, details = _validate_clock(_clock_files(tmp_path, peer=peer), {"GPU-0", "GPU-1"}, arm_finished_s=10.0)
    assert reason == "ambiguous_energy_boundaries"
    assert details is not None


def test_rank_records_must_be_ranks_zero_and_one(tmp_path):
    root = _clock_files(tmp_path, peer={"rank": 0})
    assert _validate_clock(root, {"GPU-0", "GPU-1"}, arm_finished_s=10.0) == ("rank_boundary_mismatch", None)


def test_rank_zero_nvml_stall_is_bounded(tmp_path):
    # A 1 s opening read still precedes rank 0's next schedule, so only its duration exposes the stall.
    leader = _rank(0, 1.0, [2.0 + 0.22 * i for i in range(1, 11)], outside=1.002)
    peer = _rank(1, 1.0, [2.0 + 0.22 * i for i in range(1, 12)], outside=1.002)
    root = _clock_files(tmp_path, leader=leader, peer=peer, start=(1.0, 2.0), end=(4.21, 4.211))
    reason, details = _validate_clock(root, {"GPU-0", "GPU-1"}, arm_finished_s=10.0)
    assert reason == "ambiguous_energy_boundaries"
    assert details["nvml_read_s"] == pytest.approx(1.001)


def test_terminal_window_is_bounded_by_the_drive(tmp_path):
    peer = _rank(1, 1.0, [1.0 + 0.22 * i for i in range(1, 11)], outside=0.002)
    root = _clock_files(tmp_path, peer=peer)
    assert _validate_clock(root, {"GPU-0", "GPU-1"}, arm_finished_s=10.0)[0] is None
    assert _validate_clock(root, {"GPU-0", "GPU-1"}, arm_finished_s=3.2)[0] == "ambiguous_energy_boundaries"


def test_shared_node_allocation_is_allowed(monkeypatch):
    from types import SimpleNamespace

    from collector.fpm_forward import trtllm_runner

    monkeypatch.setenv("SLURM_JOB_ID", "646")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "pilot-node")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.setattr(trtllm_runner.socket, "gethostname", lambda: "pilot-node")
    monkeypatch.setattr(trtllm_runner.subprocess, "check_output", lambda *a, **kw: "pilot-node\n")
    monkeypatch.setattr(
        trtllm_runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="646\n647\n")
    )
    assert trtllm_runner._require_allocation() == {"job_id": "646", "node": "pilot-node", "other_jobs_at_start": 1}
