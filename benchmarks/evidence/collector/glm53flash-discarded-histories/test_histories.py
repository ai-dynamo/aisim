# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from collector.fpm_forward import database
from replay import prefill_record, publish
from tests.unit.collector import test_fpm_glm53flash_native_collection as fixtures


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("variance", "valid"), [(1218816, True), (1254400, False)])
def test_other_completed_requests_cannot_change_a_block_aligned_prefill_history(tmp_path, reverse, variance, valid):
    # The first pair at offset zero must contain one 6528 and one 6560. Only its 6560
    # can later accompany the 8768 prompt, giving (8768 - 6560)**2 / 4 = 1218816.
    prompts = [6528, 6528, 6560, 8768] + [4] * 6
    seeds = [4352, 4352, 6528, 8704] + [0] * 6
    chunks = [
        [[0, 2176], [0, 2176]],
        [[0, 6528]],
        [[6528, 2176]],
        [[0, 4352]],
        [[2176, 4352], [4352, 2176]],
        [[2176, 2176], [8704, 64]],
        [[4352, 2176]],
        [[6528, 32]],
        [[0, 4]] * 6,
    ]
    if reverse:
        prompts.reverse()
        seeds.reverse()
        chunks = [list(reversed(step)) for step in chunks]
    template = prefill_record(tmp_path, fixtures, {"prompts": prompts, "seeds": seeds, "dispatch_chunks": chunks})
    template[-1]["seed"]["prefill_chunks"] = [[[0, 4352]], [[0, 4352]], [[0, 6528]], [[0, 6528]], [[6528, 2176]]]
    result = publish(
        tmp_path,
        fixtures,
        database,
        template,
        {"prefill_length_variances": [256, 0, 0, 0, 0, variance, 0, 0, 0]},
        tmp_path / "publication",
    )
    if valid:
        assert result["latency_ms"] == 10.1 and result["columns"] == 52
    else:
        assert result == {"reject": "GLM rejected prefill variances cannot match one chunk history per request"}


def test_pinned_scheduler_prefill_can_be_published(tmp_path):
    control = json.loads(Path(__file__).with_name("scheduler-prefill.json").read_bytes())
    template = prefill_record(tmp_path, fixtures, control["scene"])
    template[-1]["seed"]["prefill_chunks"] = control["seed_chunks"]
    result = publish(tmp_path, fixtures, database, template, control, tmp_path / "publication")
    assert result["latency_ms"] == 10.1 and result["columns"] == 52
