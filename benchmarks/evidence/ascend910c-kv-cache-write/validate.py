# SPDX-License-Identifier: Apache-2.0

"""Verify the published measurements and reproduce the benchmark-only timing fit."""

import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


def interpolate(points, rows):
    (low_rows, low_ms), (high_rows, high_ms) = points
    if not low_rows <= rows <= high_rows:
        raise ValueError("Destination is outside the measured interval")
    return low_ms + (rows - low_rows) / (high_rows - low_rows) * (high_ms - low_ms)


def main():
    cases = json.loads(Path(__file__).with_name("measurements.json").read_text())["cases"]
    assert [case["case"] for case in cases] == [
        "calibration-small",
        "calibration-large",
        "verification-large",
    ]
    latencies = []
    for case, count in zip(cases, (32, 64, 64), strict=True):
        assert (case["update_rows"], case["kv_heads_per_rank"], case["head_dim"]) == (49152, 1, 128)
        assert case["input_data_types"] == ["DT_BF16;INT64;DT_BF16"]
        ranks = case["ranks"]
        assert len(ranks) == count
        for rank in ranks:
            assert rank["calls"] == 188
            assert isfinite(rank["duration_us"]) and rank["duration_us"] > 0
            digest = rank["source_sha256"]
            assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
        latency = median(rank["duration_us"] for rank in ranks) / 1000
        assert isclose(latency, case["rank_total_median_ms"], abs_tol=1e-9)
        latencies.append(latency)

    assert [case["destination_rows"] for case in cases] == [131712, 526464, 526464]
    points = [(case["destination_rows"], ms) for case, ms in zip(cases[:2], latencies[:2], strict=True)]
    # The exact midpoint of the two pool sizes has the arithmetic mean of
    # the two measured kernel totals under the stated linear hypothesis.
    assert isclose(interpolate(points, 329088), 256.20159875, abs_tol=1e-9)
    for outside in (131711, 526465):
        try:
            interpolate(points, outside)
        except ValueError:
            pass
        else:
            raise AssertionError("Unexpected extrapolation")
    predicted = interpolate(points, cases[2]["destination_rows"])
    measured = latencies[2]
    # The verification total comes from a second trace at the large-pool
    # geometry, and no verification timing enters the two-point fit.
    assert isclose(measured, 404.6757105, abs_tol=1e-9)
    assert abs(predicted - measured) < 1.0
    print(f"160 die measurements validated. Verification: {predicted:.3f} ms estimated, {measured:.3f} ms measured.")


if __name__ == "__main__":
    main()
