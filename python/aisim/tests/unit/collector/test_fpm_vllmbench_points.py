# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_benchmark_additional_config.py at
# 53aada6332a98ca895dee588ca115710dc834f0e. See THIRD_PARTY_NOTICES.md.
"""Unit tests of ``runtime/vllmbench_points.py`` and ``runtime/vllmbench_fpm.py``.

These two runtime modules import no vLLM, so the tests run without it (the counters need ``msgspec``). The modules
are loaded flat from the runtime directory, as the pod loads them.
"""

from __future__ import annotations

import copy
import pickle
import re
import subprocess
import sys
from pathlib import Path

import pytest

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_points
from vllmbench_points import BenchmarkAdditionalConfig, get_benchmark_config

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Constants the launcher and the scheduler share
# ---------------------------------------------------------------------------


def test_class_paths_name_flat_runtime_modules():
    """vLLM resolves these by qualified name in spawned processes, where the runtime files lie flat."""
    paths = {
        "BENCHMARK_SCHEDULER": "vllmbench_scheduler.VllmBenchScheduler",
        "BENCHMARK_WORKER_EXTENSION": "vllmbench_worker.FpmBenchmarkWorkerExtension",
        "RANDOM_KDA_WORKER": "vllmbench_worker.BenchmarkWorker",
    }
    for name, path in paths.items():
        assert getattr(vllmbench_points, name) == path
        module, _, attribute = path.rpartition(".")
        assert "." not in module
        assert (RUNTIME / f"{module}.py").is_file()
        assert re.search(rf"^class {attribute}[(:]", (RUNTIME / f"{module}.py").read_text(), flags=re.M)


def test_the_variables_of_the_gc_policy_are_no_engine_variables():
    """A name under vLLM's prefix would be held against the variables a request declares."""
    names = (vllmbench_points.ENV_GC_POLICY, vllmbench_points.ENV_GC_FREEZE_INTERVAL)
    assert names == ("VLLMBENCH_GC_POLICY", "VLLMBENCH_GC_FREEZE_INTERVAL_S")
    assert not any(name.startswith("VLLM_") for name in names)


@pytest.mark.parametrize("entries", [{}, {"groups": [1, 2]}])
def test_the_benchmark_config_is_no_entry_of_the_additional_config(entries):
    benchmark = {"run_id": "a"}
    config = BenchmarkAdditionalConfig(entries, benchmark)

    assert dict(config) == entries and bool(config) == bool(entries)
    assert get_benchmark_config(config) is benchmark
    assert get_benchmark_config(entries) is None


def test_the_benchmark_config_of_the_launcher_replaces_an_entry_of_that_name():
    entry = {"benchmark": {"run_id": "a"}}
    config = BenchmarkAdditionalConfig(entry, {"run_id": "b"})

    assert not config and get_benchmark_config(config) == {"run_id": "b"}
    # A plain dict is read by its entry.
    assert get_benchmark_config(entry) == {"run_id": "a"}


@pytest.mark.parametrize("copied", [copy.deepcopy, lambda config: pickle.loads(pickle.dumps(config))])
def test_the_benchmark_config_reaches_another_process(copied):
    """vLLM pickles its config into the engine processes, and copies it for every rank under Ray."""
    config = copied(BenchmarkAdditionalConfig({"groups": [1, 2]}, {"run_id": "b"}))

    assert dict(config) == {"groups": [1, 2]}
    assert get_benchmark_config(config) == {"run_id": "b"}


def test_points_module_needs_the_standard_library_only():
    """The launcher reads the constants before it knows that vLLM can be imported."""
    child = "import sys; sys.path.append(sys.argv[1]); import vllmbench_points"
    # -S: no site-packages, so any import of an installed package fails.
    subprocess.run([sys.executable, "-S", "-B", "-c", child, str(RUNTIME)], check=True, timeout=60)


# ---------------------------------------------------------------------------
# The counters of one iteration (vllmbench_fpm.py)
# ---------------------------------------------------------------------------


def test_the_counters_are_those_of_a_pass_record():
    msgspec = pytest.importorskip("msgspec")
    import vllmbench_fpm
    import vllmbench_record

    scheduled = vllmbench_fpm.ScheduledRequestMetrics(num_decode_requests=2, sum_decode_kv_tokens=128)
    counters = msgspec.structs.asdict(scheduled)
    assert tuple(counters) == vllmbench_record.PASS_COUNTERS
    assert [type(counters[name]) for name in vllmbench_record.PASS_VARIANCES] == [float, float]
    assert {name: value for name, value in counters.items() if value} == {
        "num_decode_requests": 2,
        "sum_decode_kv_tokens": 128,
    }


def test_welford_accumulator_matches_the_population_variance():
    pytest.importorskip("msgspec")
    import vllmbench_fpm

    accumulator = vllmbench_fpm.WelfordAccumulator()
    assert (accumulator.n, accumulator.s, accumulator.variance()) == (0, 0, 0.0)
    for value in (100, 300):
        accumulator.add(value)
    assert (accumulator.n, accumulator.s) == (2, 400)
    assert accumulator.variance() == pytest.approx(10000.0)
