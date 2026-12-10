# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SiliconRow:
    """One InferenceX (config, benchmark_row) pair joined on config_id.

    A single row corresponds to one measured (config_id, isl, osl, conc)
    tuple at one (date, image) point. After dedupe + coherence, exactly
    one SiliconRow remains per (config_id, isl, osl, conc).
    """

    # joined key
    # HF API observations use a local content ID; dumps retain upstream numeric IDs.
    config_id: int | str
    isl: int
    osl: int
    conc: int

    # config fields
    hardware: str
    framework: str
    silicon_model: str
    precision: str
    spec_method: str
    disagg: bool
    is_multinode: bool
    prefill_tp: int
    prefill_ep: int
    prefill_dp_attention: bool
    prefill_num_workers: int
    decode_tp: int
    decode_ep: int
    decode_dp_attention: bool
    decode_num_workers: int
    num_prefill_gpu: int
    num_decode_gpu: int

    # benchmark fields
    bench_id: str
    workflow_run_id: str
    date: str
    image: str | None
    metrics: dict[str, float]
    benchmark_type: str = "single_turn"
    server_log_id: str | None = None
    recipe_fingerprint: str | None = None

    # workflow_runs join. These fields identify the immutable InferenceX
    # source revision that produced the benchmark.
    github_run_id: str | None = None
    run_started_at: str | None = None
    run_attempt: int | None = None
    head_sha: str | None = None
    head_branch: str | None = None
    workflow_url: str | None = None
    infx_config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DropRecord:
    """A row dropped at some pipeline stage; aggregated into coverage.json."""

    stage: str
    reason: str
    config_id: int | str
    isl: int | None = None
    osl: int | None = None
    conc: int | None = None
