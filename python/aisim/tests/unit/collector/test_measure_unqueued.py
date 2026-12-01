# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SCRIPT = (
    Path(__file__).resolve().parents[5]
    / ".agents"
    / "skills"
    / "aisim-cpu-overhead-collect"
    / "scripts"
    / "measure_unqueued.py"
)


@pytest.fixture(scope="module")
def measure():
    spec = importlib.util.spec_from_file_location("measure_unqueued", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(start_s, end_s, ttft_ms, tokens, *, phase="profiling", cancelled=False):
    return {
        "metadata": {
            "benchmark_phase": phase,
            "was_cancelled": cancelled,
            "request_start_ns": int(start_s * 1e9),
            "request_end_ns": int(end_s * 1e9),
        },
        "metrics": {
            "time_to_first_token": {"value": ttft_ms * 1e3},
            "input_sequence_length": {"value": tokens},
        },
    }


def _write(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def test_requests_overlapping_another_in_flight_request_are_dropped_and_counted(measure, tmp_path):
    client = _write(
        tmp_path / "export.jsonl",
        [
            _record(0.0, 5.0, 400, 50_000),  # alone
            _record(10.0, 20.0, 400, 60_000),  # overlaps the next
            _record(12.0, 18.0, 400, 70_000),
            _record(30.0, 33.0, 400, 80_000),  # alone, though a warm-up request ran before it
            _record(25.0, 31.0, 400, 5_000, phase="warmup"),  # overlaps the previous: counted as in flight
            _record(40.0, 45.0, 400, 90_000, cancelled=True),  # cancelled: never a row
        ],
    )
    rows, dropped = measure.client_requests(client, "profiling")
    assert dropped == 3 and [tokens for _, _, tokens in rows] == [50_000]
    rows, dropped = measure.client_requests(client, "profiling", isolated=False)
    assert dropped == 0 and [tokens for _, _, tokens in rows] == [50_000, 60_000, 70_000, 80_000]


def test_the_fit_recovers_a_linear_outside_time_from_isolated_requests_only(measure, tmp_path):
    base_ms, us_per_token = 20.0, 1.5
    records, steps, clock = [], [], 0.0
    for index in range(40):
        tokens = 20_000 + 3_000 * index
        before_ms = base_ms + us_per_token * tokens / 1e3
        start = clock
        scheduled = start + before_ms / 1e3
        emitted = scheduled + 0.2
        ttft = (emitted - start) * 1e3  # nothing after the engine
        records.append(_record(start, emitted + 1.0, ttft, tokens))
        steps.append((scheduled, emitted))
        clock += 5.0
    # A request queued behind its neighbour waits seconds before its prefill step: it overlaps and must not be fit.
    records.append(_record(clock, clock + 8.0, 4000, 30_000))
    records.append(_record(clock + 1.0, clock + 6.0, 4000, 30_000))
    steps.append((clock + 4.0, clock + 4.2))
    steps.append((clock + 5.0, clock + 5.2))
    client = _write(tmp_path / "export.jsonl", records)
    fpm = tmp_path / "fpm.jsonl"
    fpm.write_text(
        "".join(
            json.dumps(
                {
                    "received_unix_s": 100.0,
                    "received_monotonic_s": 0.0,
                    "fpm": {
                        "scheduled_requests": {
                            "num_prefill_requests": 1,
                            "host_scheduled_at_s": scheduled,
                            "host_emitted_at_s": emitted,
                        }
                    },
                }
            )
            + "\n"
            for scheduled, emitted in ((a - 100.0, b - 100.0) for a, b in steps)
        )
    )
    rows, _ = measure.client_requests(client, "profiling")
    prefill = measure.prefill_steps(fpm)
    outside = []
    for start, ttft, tokens in rows:
        inside = prefill[(prefill[:, 0] >= start) & (prefill[:, 0] <= start + ttft)]
        outside.append((tokens / 1e3, (inside[:, 0].min() - start) * 1e3))
    import numpy as np

    result = measure.fit(np.asarray([x for x, _ in outside]), np.asarray([y for _, y in outside]))
    assert len(rows) == 40
    assert result["base_ms"] == pytest.approx(base_ms, abs=0.5) and result["us_per_token"] == pytest.approx(
        us_per_token, abs=0.01
    )
    assert result["r2"] > 0.999
