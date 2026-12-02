# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import statistics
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


def test_discarded_prefill_requires_enough_requests_at_the_cached_offset(tmp_path):
    prompts = [2320, 2352, 2704, 3600, 2212, 2216, 2220]
    seeds = [2176, 2176, 0, 0, 2176, 2176, 2176]
    pair = [[2176, 32]] * 2
    chunks = [
        [[0, 2176]],
        pair,
        [[0, 2176]],
        [[0, 2176]],
        pair,
        [[2176, 32]],
        [[2176, 32]],
        [[2176, 32]],
        [[2208, p - 2208] for p in prompts],
    ]
    template = prefill_record(tmp_path, fixtures, {"prompts": prompts, "seeds": seeds, "dispatch_chunks": chunks})
    template[-1]["seed"]["prefill_chunks"] = [[[0, s]] for s in seeds if s]
    # Only one cold request reached the first pair. Its variance cannot require both 2704 and 3600.
    seeded_variance = statistics.pvariance(prompts[:2])
    cold_variance = statistics.pvariance(prompts[2:4])
    variances = [0, cold_variance, 0, 0, seeded_variance, 0, 0, 0, statistics.pvariance(prompts)]
    case = {"prefill_length_variances": variances}
    assert publish(tmp_path, fixtures, database, template, case, tmp_path / "invalid") == {
        "reject": "GLM rejected prefill variances cannot match the recorded cached prefixes"
    }
    variances[1], variances[4] = seeded_variance, cold_variance
    assert publish(tmp_path, fixtures, database, template, case, tmp_path / "valid") == {
        "row_sha256": "900b55193d0a316ee8b1c5bea92bf48292b048d184c7c51d219f2c00a89ce8f8",
        "latency_ms": 10.1,
        "columns": 52,
    }
