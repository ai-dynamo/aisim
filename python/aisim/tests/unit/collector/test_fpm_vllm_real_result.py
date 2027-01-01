# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The host reads the result files that AISim's vLLM self-benchmark wrote on a real engine.

``fixtures/vllmbench_result_vllm_0350`` holds a prefill cell and a decode cell of vLLM 0.35.0 (its README says where
and when). Everywhere else the results come from a FAKE engine, which says of itself what the readers expect. No
engine is started here.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest
from collector.fpm_forward import database, planner

from .test_fpm_vllm_host_path import plan_of_command

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE = FIXTURES / "vllmbench_result_vllm_0350"
PUBLISHED = json.loads((FIXTURES / "vllmbench_published_rows" / "rows.json").read_text())
ARGUMENTS = PUBLISHED["dense, GPU clock"]["arguments"]
# The published rows by phase: batch size, new tokens, cached tokens, the GPU time in ms and the seed regime.
# The times are typed from the files.
ROWS = {
    "prefill": [
        (1, 128, 0, 11.361280441284179, "n/a"),
        (2, 256, 0, 11.368512153625488, "n/a"),
        (1, 64, 192, 11.22713565826416, "n/a"),
    ],
    "decode": [
        (1, 0, 64, 2.2353920936584474, "skip:dense_model_content_insensitive"),
        (2, 0, 512, 2.531327962875366, "skip:dense_model_content_insensitive"),
        (8, 0, 2048, 4.126719951629639, "skip:dense_model_content_insensitive"),
    ],
}


@pytest.fixture
def collected(monkeypatch, tmp_path):
    """The plan of the campaign, and of a phase its cell, a copy of its folder and its attempt.

    The id of a cell and the hash of a plan follow from more than the command (the git revision is one part), so the
    plan of today takes those that the files name.
    """

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "recorded-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)
    plan, overrides = plan_of_command([word.format(fixtures=FIXTURES) for word in ARGUMENTS])

    def of(phase: str):
        folder = tmp_path / "cells" / phase
        shutil.copytree(FIXTURE / phase, folder)
        # What the readers look up of the launch that the Generator wrote, which the fixture leaves out.
        (tmp_path / "generator-overrides.json").write_text(json.dumps(overrides))
        service = {"ServiceConfig": {"model_path": plan.model_path}}
        (folder / "generator-request.json").write_text(json.dumps(service))
        for name in ("fpm_env.sh", "collector-runtime-env.sh"):
            (folder / name).write_text("")
        run = json.loads((folder / "request.json").read_text())["run"]
        (cell,) = (cell for cell in plan.cells if cell.workload_kind == phase)
        cell = dataclasses.replace(cell, cell_id=run["cell_id"])
        return dataclasses.replace(plan, sha256=run["plan_sha256"], cells=(cell,)), cell, folder, run["attempt_id"]

    return of


def test_the_files_are_those_of_the_run():
    listed = dict(
        reversed(line.split("  "))
        for line in (FIXTURE / "README.md").read_text().splitlines()
        if re.fullmatch(r"[0-9a-f]{64}  \S+", line)
    )
    files = {str(path.relative_to(FIXTURE)): path.read_bytes() for path in FIXTURE.rglob("*") if path.is_file()}
    del files["README.md"]
    assert {name: hashlib.sha256(content).hexdigest() for name, content in files.items()} == listed
    assert not [name for name, content in files.items() if re.search(rb"/home/|/Users/|/dev/shm/", content)]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_the_rows_of_a_real_cell(collected, phase):
    plan, cell, folder, attempt = collected(phase)

    rows = database.aggregate_cell(plan, cell, folder, expected_attempt_id=attempt)

    columns = ("batch_size", "total_prefill_tokens", "total_kv_read_tokens", "latency_ms", "kv_seed_regime")
    assert [tuple(row[name] for name in columns) for row in rows] == [
        (*row[:3], pytest.approx(row[3], abs=1e-9), row[4]) for row in ROWS[phase]
    ]
    policies = {(row["measurement_policy"], row["timing_scope"], row["measurement_reduction"]) for row in rows}
    assert policies == {("vllm_selfbench_ar_model_step_cuda_v1", "model_step_cuda", "single_sample")}


def test_a_real_result_of_another_plan_is_refused(collected):
    plan, cell, folder, attempt = collected("decode")
    with pytest.raises(ValueError, match="^Collector provenance plan mismatch"):
        database.aggregate_cell(dataclasses.replace(plan, sha256="0" * 64), cell, folder, expected_attempt_id=attempt)
