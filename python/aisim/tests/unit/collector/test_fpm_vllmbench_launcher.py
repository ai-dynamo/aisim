# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The cases of the flag layer and of the engine arguments, and their expected values, follow the tests of
# ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/tests/
# test_vllm_backend_args.py (``TestExplicitBenchmarkPoints``) and test_vllm_unit.py (``TestBenchmarkConfig`` and
# the worker-extension and cudagraph_metrics cases) at 77723136624bbcb3270725443f9026dcd6f45d27. See
# THIRD_PARTY_NOTICES.md.

"""Tests of ``runtime/vllmbench_launcher.py``. No GPU and no engine are involved.

The launcher and the artifact module are the real ones, loaded flat from the runtime directory as the pod loads
them. The file has two parts.

Without vLLM
    The flag layer, the engine arguments, the refusals, the timing-source decision, the exit codes and ``main``
    from start to finish. Everything that stands in for vLLM is FAKE and is named so: ``_fake_engine_args`` and
    ``_fake_vllm_config`` carry the attributes the launcher reads, and ``_FakeEngine`` stands in for vLLM's
    ``AsyncLLM``. Its FAKE scheduler is one line: when the engine is built it writes the rank files a scheduler
    would write at the end of its sweep, from FAKE payloads whose times were typed in and never measured. The
    launcher then waits, validates, merges, probes and writes its files with its real code.

With vLLM
    Guarded with ``require_real_vllm()``; they run in an environment where vLLM is installed (they were run on
    0.34.0 and 0.35.0). The launcher's flags against vLLM's real engine argument parser, the engine config vLLM
    builds for the benchmark up to but not including the engine start, the stat loggers vLLM makes for the
    launcher's engine arguments, and the launcher's class paths against the benchmark's modules. A config test
    needs the model ``Qwen/Qwen3-0.6B`` in the local Hugging Face cache and is skipped without it.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit.collector._real_vllm import require_real_vllm

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
MODULE_PATH = RUNTIME / "vllmbench_launcher.py"
# The pod holds the runtime files flat in one directory and imports them by their plain names. The directory
# goes to the END of the path so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_artifact as artifact
import vllmbench_launcher as launcher
import vllmbench_timing as timing
from vllmbench_points import get_benchmark_config

pytestmark = pytest.mark.unit

MODEL = "Qwen/Qwen3-0.6B"
BENCHMARK_VARIABLES = (
    *launcher._FLAG_VARIABLES.values(),
    launcher.ENV_OUTPUT_PATH,
    launcher.ENV_COLLECT_IMBALANCED_OVERRIDE,
    launcher.ENV_GC_POLICY,
)


@pytest.fixture(autouse=True)
def _clean_benchmark_environment(monkeypatch):
    """No test reads a benchmark variable of the session it runs in."""
    for name in BENCHMARK_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def no_final_wait(monkeypatch):
    """No gate polls the files of these tests, so the launcher need not stay alive for it."""
    monkeypatch.setattr(launcher, "FINAL_WAIT_SECONDS", 0.0)


@pytest.fixture
def own_signal_handlers():
    """Put back the handlers of SIGTERM and SIGINT that ``main`` replaces."""
    saved = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    yield
    for signum, handler in saved.items():
        signal.signal(signum, handler)


def _options(*flags: str, environ: dict | None = None) -> launcher._Options:
    return launcher._read_options(["--benchmark-mode", "agg", *flags], environ or {})


# ---------------------------------------------------------------------------------------------------------------
# The flag layer
# ---------------------------------------------------------------------------------------------------------------


def test_defaults_are_those_of_dynamos_worker():
    options = launcher._read_options(["--benchmark-mode", "prefill", "--model", MODEL], {})

    assert options.mode == "prefill"
    assert options.points_file is None and options.points is None
    assert options.sample_caps == {
        "prefill_max_new_token_samples": 64,
        "prefill_max_kv_read_token_samples": 16,
        "decode_max_kv_read_token_samples": 128,
        "decode_max_batch_size_samples": 128,
        "prefix_max_batch_size_samples": 3,
    }
    assert (options.randomize_kda_state, options.hybrid_live_state, options.collect_imbalanced) == (False, False, False)
    assert options.warmup_iterations == 5
    assert options.timeout == 900
    assert options.max_batch_size is None
    assert options.timing_source == "auto"
    assert options.output_path == options.flag_output_path == "/tmp/benchmark_results.json"
    assert options.vllm_argv == ["--model", MODEL]
    assert (options.rejection, options.output_problem, options.input_problem, options.notes) == (None, None, None, ())


def test_every_flag_has_a_variable_and_the_flag_decides():
    environ = {
        "DYN_BENCHMARK_MODE": "decode",
        "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES": "12",
        "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES": "6",
        "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES": "24",
        "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES": "20",
        "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES": "2",
        "DYN_BENCHMARK_RANDOMIZE_KDA_STATE": " TRUE ",
        "DYN_BENCHMARK_HYBRID_LIVE_STATE": "0",
        "DYN_BENCHMARK_COLLECT_IMBALANCED": "on",
        "DYN_BENCHMARK_WARMUP_ITERATIONS": "2",
        "DYN_BENCHMARK_OUTPUT_PATH": "/results/benchmark.json",
        "DYN_BENCHMARK_TIMEOUT": "300",
        "DYN_BENCHMARK_MAX_BATCH_SIZE": "32",
        "DYN_BENCHMARK_POWER_WINDOW_S": "0",
        "DYN_BENCHMARK_TIMING_SOURCE": " Cuda-Event ",
    }

    from_variables = launcher._read_options(["--model", MODEL], environ)

    assert from_variables.mode == "decode"
    assert list(from_variables.sample_caps.values()) == [12, 6, 24, 20, 2]
    assert from_variables.randomize_kda_state is True
    assert from_variables.hybrid_live_state is False
    assert from_variables.collect_imbalanced is True
    assert (from_variables.warmup_iterations, from_variables.timeout, from_variables.max_batch_size) == (2, 300, 32)
    assert from_variables.output_path == from_variables.flag_output_path == "/results/benchmark.json"
    assert from_variables.timing_source == "cuda-event"
    assert from_variables.rejection is None

    from_flags = launcher._read_options(
        [
            "--benchmark-mode=agg",
            "--prefill-max-new-token-samples=30",
            "--no-benchmark-randomize-kda-state",
            "--benchmark-hybrid-live-state",
            "--no-benchmark-collect-imbalanced",
            "--benchmark-warmup-iterations",
            "0",
            "--benchmark-output-path",
            "/scratch/b.json",
            "--benchmark-timeout",
            "60",
            "--benchmark-max-batch-size",
            "8",
            "--benchmark-timing-source",
            "host",
        ],
        environ,
    )

    assert from_flags.mode == "agg"
    assert list(from_flags.sample_caps.values()) == [30, 6, 24, 20, 2]
    assert (from_flags.randomize_kda_state, from_flags.hybrid_live_state, from_flags.collect_imbalanced) == (
        False,
        True,
        False,
    )
    assert (from_flags.warmup_iterations, from_flags.timeout, from_flags.max_batch_size) == (0, 60, 8)
    assert from_flags.output_path == "/scratch/b.json"
    assert from_flags.timing_source == "host"
    assert from_flags.rejection is None


@pytest.mark.parametrize("word", ["yes", "1", "On", "true"])
def test_a_boolean_variable_switches_on_with_dynamos_words_only(word):
    assert _options(environ={"DYN_BENCHMARK_COLLECT_IMBALANCED": word}).collect_imbalanced is True
    assert _options(environ={"DYN_BENCHMARK_COLLECT_IMBALANCED": f"{word}!"}).collect_imbalanced is False


def test_the_variable_names_are_dynamos():
    assert launcher._FLAG_VARIABLES == {
        "benchmark_mode": "DYN_BENCHMARK_MODE",
        "benchmark_points_file": "DYN_BENCHMARK_POINTS_FILE",
        "prefill_max_new_token_samples": "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES",
        "prefill_max_kv_read_token_samples": "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES",
        "decode_max_kv_read_token_samples": "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES",
        "decode_max_batch_size_samples": "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES",
        "prefix_max_batch_size_samples": "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES",
        "benchmark_prefill_granularity": "DYN_BENCHMARK_PREFILL_GRANULARITY",
        "benchmark_prefill_kv_read_granularity": "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY",
        "benchmark_prefill_batch_granularity": "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY",
        "benchmark_decode_length_granularity": "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY",
        "benchmark_decode_batch_granularity": "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY",
        "benchmark_randomize_kda_state": "DYN_BENCHMARK_RANDOMIZE_KDA_STATE",
        "benchmark_hybrid_live_state": "DYN_BENCHMARK_HYBRID_LIVE_STATE",
        "benchmark_warmup_iterations": "DYN_BENCHMARK_WARMUP_ITERATIONS",
        "benchmark_output_path": "DYN_BENCHMARK_OUTPUT_PATH",
        "benchmark_collect_imbalanced": "DYN_BENCHMARK_COLLECT_IMBALANCED",
        "benchmark_timeout": "DYN_BENCHMARK_TIMEOUT",
        "benchmark_max_batch_size": "DYN_BENCHMARK_MAX_BATCH_SIZE",
        "benchmark_power_window_s": "DYN_BENCHMARK_POWER_WINDOW_S",
        "benchmark_timing_source": "DYN_BENCHMARK_TIMING_SOURCE",
    }
    # Every flag of the parser has a variable, and every variable a flag.
    flags = {action.dest for action in launcher._build_parser()._actions if action.dest != "help"}
    assert flags == set(launcher._FLAG_VARIABLES)


def test_flags_of_vllm_pass_through_in_their_order_and_no_prefix_is_taken_for_a_launcher_flag():
    options = _options(
        "--model",
        MODEL,
        "--benchmark-timeout",
        "60",
        "--max-num-seqs",
        "8",
        "--benchmark",
        "x",
        "--enable-prefix-caching",
    )

    assert options.timeout == 60
    assert options.vllm_argv == ["--model", MODEL, "--max-num-seqs", "8", "--benchmark", "x", "--enable-prefix-caching"]


def test_a_missing_mode_ends_as_an_argparse_error(capsys):
    with pytest.raises(SystemExit) as raised:
        launcher._read_options(["--model", MODEL], {})

    assert raised.value.code == 2
    assert "--benchmark-mode is required (or DYN_BENCHMARK_MODE): prefill, decode, agg" in capsys.readouterr().err


def test_an_unknown_mode_of_the_variable_is_refused_without_an_artifact(capsys):
    with pytest.raises(SystemExit) as raised:
        launcher._read_options([], {"DYN_BENCHMARK_MODE": "both"})

    assert raised.value.code == launcher.EXIT_REJECTED
    error = capsys.readouterr().err
    assert "[vllmbench] FAILED: rejected: DYN_BENCHMARK_MODE='both': choose from prefill, decode, agg" in error
    assert "no result file was written" in error


@pytest.mark.parametrize(
    ("flags", "environ", "rejection"),
    [
        (["--benchmark-warmup-iterations", "-1"], {}, "--benchmark-warmup-iterations must be non-negative"),
        (["--benchmark-timeout", "0"], {}, "--benchmark-timeout must be positive"),
        ([], {"DYN_BENCHMARK_TIMEOUT": "soon"}, "DYN_BENCHMARK_TIMEOUT='soon' is not an integer"),
        (["--prefill-max-new-token-samples", "1"], {}, "--prefill-max-new-token-samples must be at least 2"),
        (["--prefill-max-kv-read-token-samples", "1"], {}, "--prefill-max-kv-read-token-samples must be at least 2"),
        (["--decode-max-kv-read-token-samples", "0"], {}, "--decode-max-kv-read-token-samples must be at least 2"),
        (["--decode-max-batch-size-samples", "1"], {}, "--decode-max-batch-size-samples must be at least 2"),
        (["--prefix-max-batch-size-samples", "0"], {}, "--prefix-max-batch-size-samples must be positive"),
        (["--benchmark-max-batch-size", "0"], {}, "--benchmark-max-batch-size must be positive"),
        ([], {"DYN_BENCHMARK_MAX_BATCH_SIZE": "-4"}, "--benchmark-max-batch-size must be positive"),
        (
            ["--benchmark-hybrid-live-state", "--benchmark-randomize-kda-state"],
            {},
            "--benchmark-hybrid-live-state and --benchmark-randomize-kda-state are mutually exclusive",
        ),
        (
            [],
            {"DYN_BENCHMARK_TIMING_SOURCE": "gpu"},
            "DYN_BENCHMARK_TIMING_SOURCE='gpu': choose from auto, cuda-event, host",
        ),
        (
            [],
            {"DYN_FPM_BENCH_COLLECT_IMBALANCED": "maybe"},
            "DYN_FPM_BENCH_COLLECT_IMBALANCED='maybe' is not a boolean",
        ),
    ],
)
def test_a_bad_value_is_kept_as_the_rejection(flags, environ, rejection):
    assert _options(*flags, environ=environ).rejection == rejection


@pytest.mark.parametrize("switch", ["--benchmark-randomize-kda-state", "--benchmark-hybrid-live-state"])
def test_the_recurrent_state_switches_require_a_decode_phase(switch):
    rejected = launcher._read_options(["--benchmark-mode", "prefill", switch], {})

    assert rejected.rejection == f"{switch} requires --benchmark-mode decode or agg"
    assert launcher._read_options(["--benchmark-mode", "decode", switch], {}).rejection is None


@pytest.mark.parametrize(
    ("flags", "environ", "source"),
    [
        (["--benchmark-power-window-s", "2.5"], {}, "--benchmark-power-window-s"),
        (["--benchmark-power-window-s=2"], {}, "--benchmark-power-window-s"),
        ([], {"DYN_BENCHMARK_POWER_WINDOW_S": "2.0"}, "DYN_BENCHMARK_POWER_WINDOW_S"),
    ],
)
def test_the_power_window_is_refused_with_a_message_that_names_the_way_out(flags, environ, source):
    rejection = _options(*flags, environ=environ).rejection

    assert rejection.startswith(f"{source} is not supported: this producer measures no power.")
    assert "--fpm-vllm-producer dynamo" in rejection


@pytest.mark.parametrize(
    ("flags", "environ"),
    [(["--benchmark-power-window-s", "0"], {}), ([], {"DYN_BENCHMARK_POWER_WINDOW_S": "0.0"}), ([], {})],
)
def test_a_power_window_of_zero_means_off_and_is_accepted(flags, environ):
    assert _options(*flags, environ=environ).rejection is None


def test_a_power_window_that_is_no_number_is_refused():
    assert _options(environ={"DYN_BENCHMARK_POWER_WINDOW_S": "long"}).rejection == (
        "DYN_BENCHMARK_POWER_WINDOW_S='long' is not a number"
    )


@pytest.mark.parametrize(
    ("legacy_flag", "replacement_name", "legacy_value", "expected"),
    [
        ("--benchmark-prefill-granularity", "prefill_max_new_token_samples", 1, 2),
        ("--benchmark-prefill-kv-read-granularity", "prefill_max_kv_read_token_samples", 6, 6),
        ("--benchmark-prefill-batch-granularity", "prefix_max_batch_size_samples", 1, 1),
        ("--benchmark-decode-length-granularity", "decode_max_kv_read_token_samples", 1, 2),
        ("--benchmark-decode-batch-granularity", "decode_max_batch_size_samples", 7, 7),
    ],
)
def test_legacy_benchmark_sampling_flags_are_mapped(legacy_flag, replacement_name, legacy_value, expected):
    with pytest.warns(DeprecationWarning):
        options = _options(legacy_flag, str(legacy_value))

    assert options.rejection is None
    assert options.sample_caps[replacement_name] == expected
    (note,) = options.notes
    assert note.startswith(f"{legacy_flag} is deprecated; use --{replacement_name.replace('_', '-')} instead.")


@pytest.mark.parametrize(
    ("legacy_env", "replacement_name", "expected"),
    [
        ("DYN_BENCHMARK_PREFILL_GRANULARITY", "prefill_max_new_token_samples", 2),
        ("DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY", "prefill_max_kv_read_token_samples", 5),
        ("DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY", "prefix_max_batch_size_samples", 1),
        ("DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY", "decode_max_kv_read_token_samples", 2),
        ("DYN_BENCHMARK_DECODE_BATCH_GRANULARITY", "decode_max_batch_size_samples", 9),
    ],
)
def test_legacy_benchmark_sampling_env_vars_are_mapped(legacy_env, replacement_name, expected):
    with pytest.warns(DeprecationWarning):
        options = _options(environ={legacy_env: str(expected)})

    assert options.sample_caps[replacement_name] == expected
    assert isinstance(options.sample_caps[replacement_name], int)


@pytest.mark.parametrize(
    ("flags", "environ"),
    [
        (["--benchmark-prefill-granularity", "12", "--prefill-max-new-token-samples", "20"], {}),
        # The new option given with its own default value still counts as given.
        (["--benchmark-prefill-granularity", "12", "--prefill-max-new-token-samples", "64"], {}),
        ([], {"DYN_BENCHMARK_PREFILL_GRANULARITY": "12", "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES": "64"}),
    ],
)
def test_legacy_and_new_benchmark_sampling_conflict(flags, environ):
    options = launcher._read_options(["--benchmark-mode", "prefill", *flags], environ)

    assert options.rejection == "cannot combine --benchmark-prefill-granularity with --prefill-max-new-token-samples"


@pytest.mark.parametrize("value", [0, 1025])
def test_legacy_benchmark_sampling_range_is_validated(value):
    options = launcher._read_options(["--benchmark-mode", "prefill", "--benchmark-prefill-granularity", str(value)], {})

    assert options.rejection == "--benchmark-prefill-granularity must be between 1 and 1024"


def test_the_output_path_variable_of_the_scheduler_decides_where_the_files_go():
    options = _options(
        "--benchmark-output-path",
        "/tmp/flag.json",
        environ={"DYN_FPM_BENCHMARK_OUTPUT_PATH": "/results/benchmark.json"},
    )

    # The flag's value still travels in the benchmark config, as in Dynamo; the scheduler reads the variable too.
    assert options.flag_output_path == "/tmp/flag.json"
    assert options.output_path == "/results/benchmark.json"


@pytest.mark.parametrize(
    ("flags", "environ", "problem"),
    [
        (["--benchmark-output-path", ""], {}, "--benchmark-output-path '' names no file"),
        (["--benchmark-output-path", "/results/"], {}, "--benchmark-output-path '/results/' names no file"),
        ([], {"DYN_FPM_BENCHMARK_OUTPUT_PATH": "out/"}, "DYN_FPM_BENCHMARK_OUTPUT_PATH 'out/' names no file"),
    ],
)
def test_an_output_path_without_a_file_name_is_a_problem_of_its_own(flags, environ, problem):
    assert _options(*flags, environ=environ).output_problem == problem


def test_an_output_path_that_is_a_directory_is_a_problem(tmp_path):
    assert _options("--benchmark-output-path", str(tmp_path)).output_problem == (
        f"--benchmark-output-path {str(tmp_path)!r} is a directory"
    )


# ---------------------------------------------------------------------------------------------------------------
# The points manifest (needs pydantic, as vllmbench_points.py does)
# ---------------------------------------------------------------------------------------------------------------


def write_benchmark_points(tmp_path):
    path = tmp_path / "points.json"
    points = {
        "schema_version": 1,
        "prefill": [
            {
                "total_prefill_tokens": 8,
                "total_kv_read_tokens": 0,
                "batch_size": 1,
            }
        ],
        "decode": [{"total_kv_read_tokens": 32, "batch_size": 2}],
    }
    path.write_text(json.dumps(points), encoding="utf-8")
    return path, points


class TestExplicitBenchmarkPoints:
    @pytest.fixture(autouse=True)
    def _needs_pydantic(self):
        pytest.importorskip("pydantic")

    def test_file_is_loaded_before_workers_start(self, tmp_path):
        path, points = write_benchmark_points(tmp_path)

        options = _options("--benchmark-points-file", str(path), "--benchmark-output-path", str(tmp_path / "b.json"))

        assert options.rejection is None
        # exclude_none: the v3 optional fields (partition, rows) are absent
        # from a v1 file and must not appear in what it round-trips to.
        assert options.points == points
        assert options.points_file == str(path)
        assert len(options.points_sha256) == 64

    def test_file_comes_from_the_variable_too(self, tmp_path):
        path, points = write_benchmark_points(tmp_path)

        assert _options(environ={"DYN_BENCHMARK_POINTS_FILE": str(path)}).points == points

    def test_file_overrides_grid_controls(self, tmp_path):
        path, points = write_benchmark_points(tmp_path)

        options = _options(
            "--benchmark-points-file",
            str(path),
            "--prefill-max-new-token-samples",
            "1",
            "--benchmark-decode-length-granularity",
            "0",
        )

        assert options.rejection is None
        assert options.points == points
        assert options.notes == ()

    @pytest.mark.parametrize(
        ("content", "fragment"),
        [
            ("{", "--benchmark-points-file"),
            (json.dumps({"schema_version": 1, "prefill": [], "decode": [], "extra": 1}), "extra"),
            (json.dumps({"schema_version": 9, "prefill": [], "decode": []}), "schema_version"),
        ],
    )
    def test_a_manifest_that_does_not_validate_is_the_rejection(self, tmp_path, content, fragment):
        path = tmp_path / "points.json"
        path.write_text(content)

        rejection = _options("--benchmark-points-file", str(path)).rejection

        assert rejection.startswith(f"--benchmark-points-file {str(path)!r}: ")
        assert fragment in rejection
        assert "\n" not in rejection

    def test_a_missing_file_is_the_rejection(self, tmp_path):
        rejection = _options("--benchmark-points-file", str(tmp_path / "nowhere.json")).rejection

        assert rejection.startswith("--benchmark-points-file ")
        assert "nowhere.json" in rejection

    @pytest.mark.parametrize(
        "name",
        ["benchmark.json", "benchmark_dp3.json", "benchmark_merged.json", "benchmark_dp2_merged_worker_probe.json"],
    )
    def test_a_points_file_that_is_a_result_file_of_the_run_is_an_input_problem(self, tmp_path, name):
        path, _ = write_benchmark_points(tmp_path)
        path.rename(tmp_path / name)

        options = _options(
            "--benchmark-points-file", str(tmp_path / name), "--benchmark-output-path", str(tmp_path / "benchmark.json")
        )

        assert options.input_problem == (
            f"--benchmark-points-file {str(tmp_path / name)!r} is one of the result files of the run"
        )

    @pytest.mark.parametrize(
        "name", ["benchmark-points.json", "benchmark_dp0.json", "benchmark_dpx.json", "points.json"]
    )
    def test_a_points_file_beside_the_result_files_is_no_problem(self, tmp_path, name):
        path, _ = write_benchmark_points(tmp_path)
        path.rename(tmp_path / name)

        options = _options(
            "--benchmark-points-file", str(tmp_path / name), "--benchmark-output-path", str(tmp_path / "benchmark.json")
        )

        assert (options.input_problem, options.rejection) == (None, None)

    def test_a_link_to_the_output_file_is_an_input_problem(self, tmp_path):
        path, _ = write_benchmark_points(tmp_path)
        output = tmp_path / "results" / "benchmark.json"
        output.parent.mkdir()
        path.rename(output)
        (tmp_path / "points.json").symlink_to(output)

        options = _options(
            "--benchmark-points-file", str(tmp_path / "points.json"), "--benchmark-output-path", str(output)
        )

        assert options.input_problem is not None


# ---------------------------------------------------------------------------------------------------------------
# vLLM's engine arguments (FAKE objects with the attributes the launcher reads)
# ---------------------------------------------------------------------------------------------------------------


def _fake_engine_args(**overrides) -> SimpleNamespace:
    """A FAKE of vLLM's ``AsyncEngineArgs`` as its parser leaves it for a command without the fields below."""
    fields = {
        "scheduler_cls": None,
        "worker_cls": "auto",
        "worker_extension_cls": "",
        "cudagraph_metrics": False,
        "distributed_executor_backend": None,
        "enable_logging_iteration_details": False,
        "enable_log_requests": True,
        "disable_log_stats": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _timing(requested: str = "auto", enabled: bool = True, reason: str | None = None) -> launcher._Timing:
    return launcher._Timing(requested, enabled, reason, None)


def _apply(options: launcher._Options, engine_args: SimpleNamespace, environ: dict | None = None, **timing_fields):
    facts: dict = {}
    config = launcher._apply_benchmark_engine_args(options, engine_args, environ or {}, _timing(**timing_fields), facts)
    return config, facts


def test_benchmark_operational_controls_reach_scheduler_config(tmp_path):
    output = tmp_path / "benchmark.json"
    options = launcher._read_options(
        [
            "--model",
            MODEL,
            "--benchmark-mode",
            "prefill",
            "--benchmark-warmup-iterations",
            "2",
            "--benchmark-output-path",
            str(output),
        ],
        {},
    )
    engine_args = _fake_engine_args()

    config, facts = _apply(options, engine_args)

    # The keys Dynamo's worker passes, without power_window_s and with timing_source.
    assert config == {
        "mode": "prefill",
        "randomize_kda_state": False,
        "hybrid_live_state": False,
        "warmup_iterations": 2,
        "output_path": str(output),
        "timeout": 900,
        "max_batch_size": None,
        "prefill_max_new_token_samples": 64,
        "prefill_max_kv_read_token_samples": 16,
        "decode_max_kv_read_token_samples": 128,
        "decode_max_batch_size_samples": 128,
        "prefix_max_batch_size_samples": 3,
        "collect_imbalanced": False,
        "timing_source": "auto",
        "worker_extension_installed": True,
        "cudagraph_metrics_auto_enabled": True,
    }
    assert engine_args.scheduler_cls == "vllmbench_scheduler.VllmBenchScheduler"
    assert engine_args.worker_extension_cls == "vllmbench_worker.FpmBenchmarkWorkerExtension"
    assert engine_args.worker_cls == "auto"
    assert engine_args.cudagraph_metrics is True
    assert engine_args.distributed_executor_backend == "mp"
    assert engine_args.enable_logging_iteration_details is True
    assert engine_args.enable_log_requests is False
    assert facts["engine"] == {
        "scheduler_cls": "vllmbench_scheduler.VllmBenchScheduler",
        "worker_cls": "auto",
        "worker_extension_cls": "vllmbench_worker.FpmBenchmarkWorkerExtension",
        "cudagraph_metrics_auto_enabled": True,
        "iteration_details": True,
        "distributed_executor_backend": "mp",
        "distributed_executor_backend_defaulted": True,
    }
    json.dumps(config)


def test_benchmark_sampling_controls_reach_scheduler_config():
    options = _options(
        "--prefill-max-new-token-samples",
        "12",
        "--prefill-max-kv-read-token-samples",
        "6",
        "--decode-max-kv-read-token-samples",
        "24",
        "--decode-max-batch-size-samples",
        "20",
        "--prefix-max-batch-size-samples",
        "2",
    )

    config, _ = _apply(options, _fake_engine_args())

    assert config["prefill_max_new_token_samples"] == 12
    assert config["prefill_max_kv_read_token_samples"] == 6
    assert config["decode_max_kv_read_token_samples"] == 24
    assert config["decode_max_batch_size_samples"] == 20
    assert config["prefix_max_batch_size_samples"] == 2


def test_benchmark_points_file_is_embedded_in_benchmark_config(tmp_path):
    pytest.importorskip("pydantic")
    path, points = write_benchmark_points(tmp_path)

    config, _ = _apply(_options("--benchmark-points-file", str(path)), _fake_engine_args())

    assert config["points"] == points
    assert "benchmark_points_file" not in config
    assert not any(key.endswith("_samples") for key in config)


@pytest.mark.parametrize("requested", ["auto", "cuda-event", "host"])
def test_the_requested_timing_source_travels_to_the_scheduler_unchanged(requested):
    options = _options("--benchmark-timing-source", requested)

    # Whatever the launcher decided for the engine flags: the scheduler decides for itself from the request.
    for enabled in (True, False):
        config, _ = _apply(options, _fake_engine_args(), requested=requested, enabled=enabled, reason=None)
        assert config["timing_source"] == requested


def test_random_kda_config_selects_worker_and_reaches_scheduler():
    options = launcher._read_options(["--benchmark-mode", "decode", "--benchmark-randomize-kda-state"], {})
    engine_args = _fake_engine_args()

    config, _ = _apply(options, engine_args)

    assert engine_args.worker_cls == "vllmbench_worker.BenchmarkWorker"
    assert config["randomize_kda_state"] is True


def test_random_kda_rejects_custom_worker():
    options = launcher._read_options(["--benchmark-mode", "decode", "--benchmark-randomize-kda-state"], {})

    with pytest.raises(ValueError, match="standard --worker-cls"):
        _apply(options, _fake_engine_args(worker_cls="custom.Worker"))


@pytest.mark.parametrize(
    ("scheduler_cls", "accepted"),
    [
        (None, True),
        ("vllmbench_scheduler.VllmBenchScheduler", True),
        ("adapter.DeepseekVllmBenchScheduler", True),
        ("vllm.v1.core.sched.scheduler.Scheduler", False),
        ("dynamo.vllm.instrumented_scheduler.InstrumentedScheduler", False),
    ],
)
def test_the_scheduler_is_the_benchmarks_or_a_subclass_by_its_name(scheduler_cls, accepted):
    engine_args = _fake_engine_args(scheduler_cls=scheduler_cls)

    if not accepted:
        with pytest.raises(ValueError, match="--benchmark-mode requires VllmBenchScheduler but --scheduler-cls is set"):
            _apply(_options(), engine_args)
        return
    _apply(_options(), engine_args)
    assert engine_args.scheduler_cls == (scheduler_cls or "vllmbench_scheduler.VllmBenchScheduler")


@pytest.mark.parametrize("initial_metrics", [False, True])
def test_cuda_graph_dispatch_metrics_are_enabled_and_the_launchers_part_is_recorded(initial_metrics):
    engine_args = _fake_engine_args(cudagraph_metrics=initial_metrics)

    config, facts = _apply(_options(), engine_args)

    assert engine_args.cudagraph_metrics is True
    assert config.get("cudagraph_metrics_auto_enabled") is (None if initial_metrics else True)
    assert facts["engine"]["cudagraph_metrics_auto_enabled"] is not initial_metrics


def test_benchmark_cudagraph_metrics_absent_option_is_not_recorded():
    """A vLLM without the option: nothing is enabled."""
    engine_args = _fake_engine_args()
    del engine_args.cudagraph_metrics

    config, _ = _apply(_options(), engine_args)

    assert not hasattr(engine_args, "cudagraph_metrics")
    assert "cudagraph_metrics_auto_enabled" not in config


@pytest.mark.parametrize(
    "gc_policy, configured, expected, installed, user_class",
    [
        pytest.param(
            None, "", "vllmbench_worker.FpmBenchmarkWorkerExtension", True, None, id="benchmark-extension-injected"
        ),
        pytest.param("freeze", "", "vllmbench_worker.FpmGcWorkerExtension", True, None, id="gc-extension-injected"),
        pytest.param(" Freeze ", "", "vllmbench_worker.FpmGcWorkerExtension", True, None, id="gc-policy-is-normalized"),
        pytest.param(None, "user.Extension", "user.Extension", False, "user.Extension", id="users-own-class"),
        pytest.param(
            None,
            "vllmbench_worker.FpmBenchmarkWorkerExtension",
            "vllmbench_worker.FpmBenchmarkWorkerExtension",
            True,
            None,
            id="benchmark-extension-named-by-the-user",
        ),
        pytest.param(
            "freeze",
            "vllmbench_worker.FpmGcWorkerExtension",
            "vllmbench_worker.FpmGcWorkerExtension",
            True,
            None,
            id="gc-extension-named-by-the-user",
        ),
    ],
)
def test_the_worker_extension_is_chosen_and_whether_the_launcher_can_call_it_is_recorded(
    gc_policy, configured, expected, installed, user_class
):
    """The launcher calls the model workers by name only when the class they load is one of the benchmark's;
    for a user's own class it records which one."""
    environ = {} if gc_policy is None else {"DYN_FPM_GC_POLICY": gc_policy}
    engine_args = _fake_engine_args(worker_extension_cls=configured)

    config, _ = _apply(_options(), engine_args, environ)

    assert engine_args.worker_extension_cls == expected
    assert config["worker_extension_installed"] is installed
    assert config.get("user_worker_extension_cls") == user_class


def test_the_gc_policy_refuses_a_users_worker_extension():
    with pytest.raises(ValueError, match="DYN_FPM_GC_POLICY requires worker_extension_cls="):
        _apply(_options(), _fake_engine_args(worker_extension_cls="user.Extension"), {"DYN_FPM_GC_POLICY": "freeze"})


@pytest.mark.parametrize(
    ("set_by_command", "enabled", "expected", "said"),
    [(False, True, True, False), (True, True, True, False), (False, False, False, False), (True, False, False, True)],
)
def test_iteration_details_are_asked_for_exactly_when_the_timing_source_may_be_the_gpu(
    capsys, set_by_command, enabled, expected, said
):
    engine_args = _fake_engine_args(enable_logging_iteration_details=set_by_command)

    _, facts = _apply(
        _options(), engine_args, requested="auto", enabled=enabled, reason=None if enabled else "gate:device_type"
    )

    assert engine_args.enable_logging_iteration_details is expected
    assert facts["engine"]["iteration_details"] is expected
    line = "--enable-logging-iteration-details is switched off: the benchmark runs on the host clock (gate:device_type)"
    assert (line in capsys.readouterr().err) is said


def test_a_vllm_without_iteration_details_is_left_alone():
    engine_args = _fake_engine_args()
    del engine_args.enable_logging_iteration_details

    _, facts = _apply(_options(), engine_args, requested="auto", enabled=False, reason="vllm_version_below_0.35.0")

    assert not hasattr(engine_args, "enable_logging_iteration_details")
    assert facts["engine"]["iteration_details"] is False


@pytest.mark.parametrize(
    ("named", "expected", "defaulted"),
    [
        pytest.param(None, "mp", True, id="no-backend-on-the-command"),
        pytest.param("mp", "mp", False, id="mp-on-the-command"),
        pytest.param("uni", "uni", False, id="uni-on-the-command"),
        pytest.param("ray", "ray", False, id="ray-on-the-command"),
        pytest.param("external_launcher", "external_launcher", False, id="external-launcher-on-the-command"),
    ],
)
def test_a_command_without_an_executor_backend_gets_mp_and_a_named_backend_is_kept(named, expected, defaulted):
    """``named`` is what vLLM's parser leaves on its engine arguments: None for a command without the flag."""
    engine_args = _fake_engine_args(distributed_executor_backend=named)

    config, facts = _apply(_options(), engine_args)

    assert engine_args.distributed_executor_backend == expected
    assert facts["engine"]["distributed_executor_backend"] == expected
    assert facts["engine"]["distributed_executor_backend_defaulted"] is defaulted
    # The backend is the engine's business: the scheduler's benchmark config does not carry it.
    assert not any("executor" in key for key in config)


def test_a_vllm_without_the_executor_backend_argument_is_left_alone():
    engine_args = _fake_engine_args()
    del engine_args.distributed_executor_backend

    _, facts = _apply(_options(), engine_args)

    assert not hasattr(engine_args, "distributed_executor_backend")
    assert facts["engine"]["distributed_executor_backend"] is None
    assert facts["engine"]["distributed_executor_backend_defaulted"] is False


def test_the_help_says_what_a_scheduler_class_that_is_no_subclass_ends_in(capsys):
    """``--scheduler-cls`` is vLLM's flag, so it has no line among the launcher's own; the launcher admits a
    class by its name alone and cannot tell a class that is no subclass of the benchmark's scheduler."""
    with pytest.raises(SystemExit) as stop:
        launcher._read_options(["--help"], {})

    assert stop.value.code == 0
    # argparse wraps the text, also after the hyphens of a flag.
    text = " ".join(capsys.readouterr().out.split()).replace("- ", "-")
    assert "--scheduler-cls is a flag of vLLM; leave it out" in text
    assert "vllmbench_scheduler.VllmBenchScheduler" in text
    assert "A value that does not name VllmBenchScheduler is refused." in text
    assert (
        "a class that is no subclass runs no benchmark and writes no rank file, and the run ends with "
        "benchmark_timeout (exit code 65) once --benchmark-timeout and the 90 s of grace after it have passed."
    ) in text
    # No flag of the launcher's own parser: the value still goes to vLLM's parser.
    assert "--scheduler-cls" not in {
        option for action in launcher._build_parser()._actions for option in action.option_strings
    }
    assert launcher._read_options(["--benchmark-mode", "decode", "--scheduler-cls", "x.Y"], {}).vllm_argv == [
        "--scheduler-cls",
        "x.Y",
    ]


def test_the_default_executor_backend_is_the_one_every_collector_cell_passes():
    # The runner is read, not imported: it imports AISim, which a pod does not have.
    tree = ast.parse((RUNTIME.parent / "runner.py").read_text(encoding="utf-8"))
    values = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_FPM_VLLM_RUNTIME_ARGS" for target in node.targets)
    ]
    assert len(values) == 1, "runner.py no longer assigns _FPM_VLLM_RUNTIME_ARGS once at module level"
    try:
        runtime_args = list(ast.literal_eval(values[0]))
    except ValueError as error:
        raise AssertionError("_FPM_VLLM_RUNTIME_ARGS of runner.py is no longer a literal of plain texts") from error

    assert launcher.DEFAULT_EXECUTOR_BACKEND == "mp"
    assert runtime_args.count("--distributed-executor-backend") == 1
    following = runtime_args[runtime_args.index("--distributed-executor-backend") + 1]
    assert following == launcher.DEFAULT_EXECUTOR_BACKEND
    assert launcher.DEFAULT_EXECUTOR_BACKEND not in launcher.IN_PROCESS_EXECUTOR_BACKENDS


class _FakeExecutor:
    """A FAKE executor class, for a backend that is a class and no word."""


@pytest.mark.parametrize(
    ("backend", "recorded", "warned"),
    [
        ("mp", "mp", False),
        ("ray", "ray", False),
        ("uni", "uni", True),
        ("external_launcher", "external_launcher", True),
        (_FakeExecutor, f"{__name__}._FakeExecutor", False),
        (None, None, False),
    ],
)
def test_the_executor_backend_of_the_built_config_is_recorded_and_an_in_process_one_is_warned_of_once(
    capsys, backend, recorded, warned
):
    config = _fake_vllm_config()
    config.parallel_config.distributed_executor_backend = backend
    # What ``_apply_benchmark_engine_args`` left: the backend the engine arguments ask for.
    facts = {"engine": {"distributed_executor_backend": "as the arguments asked", "iteration_details": True}}

    launcher._record_executor_backend(config, facts)

    assert facts["engine"] == {"distributed_executor_backend": recorded, "iteration_details": True}
    json.dumps(facts)
    lines = [line for line in capsys.readouterr().err.splitlines() if "WARNING" in line]
    assert len(lines) == (1 if warned else 0)
    if warned:
        assert lines[0].startswith(
            f"[vllmbench] WARNING: --distributed-executor-backend {backend} runs the model worker inside EngineCore."
        )
        # What is short, and what is not.
        assert "The host-clock wall_time of the last step of a decode point" in lines[0]
        assert "can read short" in lines[0]
        # Whether the run has a gpu_time is not decided yet, so the line promises none.
        assert "gpu_time, where the run has it, is not affected" in lines[0]
        assert "Without the flag the launcher uses mp" in lines[0]


# ---------------------------------------------------------------------------------------------------------------
# vLLM's engine config: refusals, the timing-source decision, the version
# ---------------------------------------------------------------------------------------------------------------


def _fake_vllm_config(
    *,
    gate: bool = True,
    device_type: str = "cuda",
    is_moe: bool = False,
    data_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    speculative_config: object = None,
    details: bool = True,
) -> SimpleNamespace:
    """A FAKE of vLLM's ``VllmConfig`` with the attributes the launcher, the artifact module and
    ``vllmbench_timing.gate_facts`` read. ``gpu_iteration_timing`` is a plain attribute here; in vLLM it is a
    property over the other fields."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=data_parallel_size,
            data_parallel_size_local=data_parallel_size,
            data_parallel_rank=0,
            data_parallel_external_lb=False,
            data_parallel_hybrid_lb=False,
            pipeline_parallel_size=pipeline_parallel_size,
            distributed_executor_backend="mp",
            _api_process_count=1,
        ),
        model_config=SimpleNamespace(is_moe=is_moe, runner_type="generate"),
        observability_config=SimpleNamespace(enable_logging_iteration_details=details),
        device_config=SimpleNamespace(device_type=device_type),
        is_mm_encoder_only=False,
        speculative_config=speculative_config,
        gpu_iteration_timing=gate,
        additional_config={},
        shutdown_timeout=0,
    )


@pytest.mark.parametrize("mode", ["decode", "agg"])
def test_speculative_decoding_is_refused_for_a_decode_phase(mode):
    config = _fake_vllm_config(speculative_config=SimpleNamespace(num_speculative_tokens=3))

    with pytest.raises(launcher._Failed) as raised:
        launcher._refuse_unsupported(config, mode)

    assert raised.value.reason == (
        "rejected: decode self-benchmarking does not yet support speculative decoding because its CUDA graph key "
        "also depends on the decode query length"
    )
    launcher._refuse_unsupported(config, "prefill")


@pytest.mark.parametrize("mode", ["decode", "agg"])
def test_pipeline_parallelism_is_refused_for_a_decode_phase(mode):
    config = _fake_vllm_config(pipeline_parallel_size=2)

    with pytest.raises(launcher._Failed) as raised:
        launcher._refuse_unsupported(config, mode)

    assert raised.value.reason.startswith(
        "rejected: decode self-benchmarking does not yet support pipeline parallelism: "
    )
    launcher._refuse_unsupported(config, "prefill")


@pytest.mark.parametrize("mode", ["prefill", "decode", "agg"])
def test_data_parallelism_is_refused_on_a_model_without_expert_layers(mode):
    with pytest.raises(launcher._Failed) as raised:
        launcher._refuse_unsupported(_fake_vllm_config(data_parallel_size=2), mode)

    assert raised.value.reason.startswith(
        "rejected: --benchmark-mode cannot be combined with --data-parallel-size 2 on a dense (non-MoE) model."
    )
    launcher._refuse_unsupported(_fake_vllm_config(data_parallel_size=2, is_moe=True), mode)
    launcher._refuse_unsupported(_fake_vllm_config(), mode)


@pytest.mark.parametrize(
    ("requested", "version", "config", "expected"),
    [
        ("auto", "0.35.0", None, (True, None, None)),
        ("cuda-event", "0.35.1.dev7+g1a2b3c4", None, (True, None, None)),
        ("host", "0.35.0", None, (False, "disabled_by_flag", None)),
        ("auto", "0.34.0", None, (False, "vllm_version_below_0.35.0", None)),
        ("auto", "0.35.0rc1", None, (False, "vllm_version_below_0.35.0", None)),
        ("auto", "dev", None, (False, "vllm_version_unparsed", None)),
        (
            "cuda-event",
            "0.34.0",
            None,
            (False, "vllm_version_below_0.35.0", "gpu_timing_unavailable:vllm_version_below_0.35.0"),
        ),
        ("auto", "0.35.0", _fake_vllm_config(), (True, None, None)),
        ("auto", "0.35.0", _fake_vllm_config(gate=False, device_type="cpu"), (False, "gate:device_type", None)),
        (
            "cuda-event",
            "0.35.0",
            _fake_vllm_config(gate=False, device_type="cpu"),
            (False, "gate:device_type", "gpu_timing_unavailable:gate:device_type"),
        ),
        (
            "auto",
            "0.35.0",
            _fake_vllm_config(gate=False, details=False),
            (False, "gate:enable_logging_iteration_details", None),
        ),
    ],
)
def test_the_timing_source_is_decided_as_the_scheduler_decides_it(requested, version, config, expected):
    decision = launcher._decide_timing(requested, version, config)

    assert (decision.enabled, decision.reason, decision.failure) == expected
    assert decision.requested == requested
    # The same function with the same facts, which is what the scheduler calls in EngineCore.
    facts = {} if config is None else {"collect_stats": True, **timing.gate_facts(config)}
    theirs = timing.decide_timing_source(requested, version, **facts)
    assert (decision.enabled, decision.reason) == (theirs.enabled, theirs.reason)


def test_the_version_constants_have_one_home():
    # The timing module decides for the launcher and the scheduler; the launcher keeps no copy of its rule.
    assert launcher.timing_module is timing
    assert launcher.MIN_GPU_TIMING_VERSION is timing.MIN_GPU_TIMING_VERSION
    assert launcher.TESTED_VERSIONS is artifact.TESTED_VERSIONS
    assert not hasattr(launcher, "_timing_module")


@pytest.mark.parametrize(
    ("data_parallel_size", "batches", "hazard"),
    [
        (1, 2, False),
        (1, 4, False),
        (2, 2, False),
        (2, 3, True),
        (4, 5, True),
    ],
)
def test_record_order_hazard_needs_data_parallel_ranks_and_a_batch_queue_deeper_than_two(
    data_parallel_size, batches, hazard
):
    config = _fake_vllm_config(data_parallel_size=data_parallel_size, is_moe=True)
    config.max_concurrent_batches = batches

    reason = launcher._record_order_hazard(config)

    assert (reason is not None) is hazard
    if hazard:
        assert f"--data-parallel-size {data_parallel_size} with {batches} concurrent batches" in reason


def test_record_order_hazard_is_unknown_without_the_batch_count():
    # A vLLM whose config has no such property: nothing is said.
    assert launcher._record_order_hazard(_fake_vllm_config(data_parallel_size=2, is_moe=True)) is None


@pytest.mark.parametrize(
    ("version", "tested", "refused", "said"),
    [
        ("0.35.0", True, False, False),
        ("0.34.0", True, False, False),
        ("0.35.1", False, False, True),
        ("0.34.1", False, False, True),
        ("0.36.0", False, False, True),
        # The floor: admitted, and not a release the benchmark was run on.
        ("0.33.0", False, False, True),
        ("0.33.0rc2", False, False, True),
        ("dev", False, False, True),
        ("0.32.9", False, True, False),
        ("0.9", False, True, False),
    ],
)
def test_the_version_is_recorded_an_untested_one_is_said_and_one_below_the_floor_is_refused(
    capsys, version, tested, refused, said
):
    facts: dict = {}

    if refused:
        with pytest.raises(launcher._Failed) as raised:
            launcher._check_version(version, facts)
        assert raised.value.reason == (
            f"rejected: vLLM {version} is older than 0.33.0, the oldest release the benchmark supports"
        )
    else:
        launcher._check_version(version, facts)

    assert facts == {"vllm_version": version, "tested_versions": ["0.34.0", "0.35.0"], "vllm_version_tested": tested}
    line = f"[vllmbench] vLLM {version} is not a tested version (tested: 0.34.0, 0.35.0); the run goes on"
    assert (line in capsys.readouterr().err) is said


def test_the_tested_versions_are_the_two_releases_the_benchmark_ran_on_and_the_floor_is_not_one_of_them():
    assert launcher.TESTED_VERSIONS == ("0.34.0", "0.35.0")
    assert launcher.MIN_SUPPORTED_VERSION == (0, 33, 0)
    tested = [launcher.release_numbers(version) for version in launcher.TESTED_VERSIONS]
    assert all(numbers > launcher.MIN_SUPPORTED_VERSION for numbers in tested)
    # One tested release for each clock: the first with GPU iteration timing, and one before it.
    assert [numbers >= launcher.MIN_GPU_TIMING_VERSION for numbers in tested] == [False, True]


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("0.35.0", (0, 35, 0)),
        ("v0.35", (0, 35, 0)),
        ("0.35.1.dev7+g1a2", (0, 35, 1)),
        ("1.2.3.4", (1, 2, 3, 4)),
        ("dev", None),
    ],
)
def test_release_numbers(text, numbers):
    assert launcher.release_numbers(text) == numbers


def test_make_importable_puts_the_directory_last_on_both_paths_once(monkeypatch):
    monkeypatch.setattr(sys, "path", ["/first"])
    environ = {"PYTHONPATH": os.pathsep.join(["/opt/a", "/opt/b"])}

    directory = launcher._make_importable(environ)
    launcher._make_importable(environ)

    assert directory == str(RUNTIME)
    assert sys.path == ["/first", str(RUNTIME)]
    assert environ["PYTHONPATH"] == os.pathsep.join(["/opt/a", "/opt/b", str(RUNTIME)])
    assert launcher._make_importable({}) == str(RUNTIME)


def test_a_process_with_that_python_path_imports_the_benchmarks_modules(tmp_path):
    environ = {"PATH": os.environ.get("PATH", "")}
    if "LD_LIBRARY_PATH" in os.environ:
        environ["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
    launcher._make_importable(environ)

    done = subprocess.run(
        [sys.executable, "-S", "-c", "import vllmbench_artifact, vllmbench_launcher, vllmbench_timing; print('ok')"],
        cwd=tmp_path,
        env=environ,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert (done.returncode, done.stdout.strip(), done.stderr) == (0, "ok", "")


def test_nothing_runs_at_import_and_the_import_needs_no_vllm(tmp_path):
    """EngineCore and every worker import the launcher again as ``__mp_main__``. ``-I -S`` leaves the
    interpreter without site-packages, so neither vLLM nor pydantic is there."""
    program = (
        "import sys; sys.path.append(sys.argv[1]); import signal; before = signal.getsignal(signal.SIGTERM); "
        "import vllmbench_launcher; assert signal.getsignal(signal.SIGTERM) is before; "
        "assert 'vllm' not in sys.modules and 'vllmbench_points' not in sys.modules; print('imported')"
    )

    done = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", program, str(RUNTIME)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert (done.returncode, done.stdout.strip(), done.stderr) == (0, "imported", "")
    assert list(tmp_path.iterdir()) == []


def test_a_spawned_process_imports_the_launcher_again_and_nothing_runs(tmp_path):
    """``multiprocessing`` imports the main module of the parent in every process it spawns, under the name
    ``__mp_main__`` (``multiprocessing.spawn.import_main_path``). This is that import, in a bare interpreter."""
    program = (
        "import signal, sys; sys.path.append(sys.argv[2]); before = signal.getsignal(signal.SIGTERM); "
        "import multiprocessing.spawn as spawn; spawn.import_main_path(sys.argv[1]); "
        "main = sys.modules['__mp_main__']; assert main.__file__ == sys.argv[1] and callable(main.main); "
        "assert signal.getsignal(signal.SIGTERM) is before; assert 'vllm' not in sys.modules; print('spawned')"
    )

    done = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", program, str(MODULE_PATH), str(RUNTIME)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert (done.returncode, done.stdout.strip(), done.stderr) == (0, "spawned", "")
    assert list(tmp_path.iterdir()) == []


def test_started_by_path_the_launcher_finds_its_siblings_and_argparse_exits_2_without_a_mode(tmp_path):
    done = subprocess.run(
        [sys.executable, "-S", "-B", str(MODULE_PATH), "--model", MODEL],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 2
    assert "--benchmark-mode is required" in done.stderr
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------------------------------------------
# The exit code
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "reason", "code"),
    [
        ("complete", None, 0),
        ("partial", None, 66),
        (None, "rejected: --benchmark-timeout must be positive", 64),
        (None, "internal_error: KeyError: 'x'", 70),
        (None, "engine_failed: the engine build raised RuntimeError: died", 65),
        (None, "benchmark_failed: Self-benchmark produced incomplete results", 65),
        (None, "benchmark_timeout: Self-benchmark did not publish results", 65),
        (None, "stopped: signal SIGTERM", 65),
        (None, "rejected", 65),
        (None, None, 65),
    ],
)
def test_exit_code(status, reason, code):
    assert launcher._exit_code(status, reason) == code


def test_the_exit_codes_stay_apart_from_those_of_the_gate_and_of_argparse():
    codes = [
        launcher.EXIT_COMPLETE,
        launcher.EXIT_REJECTED,
        launcher.EXIT_FAILED,
        launcher.EXIT_PARTIAL,
        launcher.EXIT_INTERNAL,
    ]
    assert codes == [0, 64, 65, 66, 70]
    assert not set(codes) & {1, 2, 124, 130, 143}


# ---------------------------------------------------------------------------------------------------------------
# main, from start to finish, with a FAKE engine
# ---------------------------------------------------------------------------------------------------------------


def _fake_rank_payload(dp_rank: int, dp_size: int, *, mode: str = "decode", status: str = "complete") -> dict:
    """A FAKE rank artifact as a scheduler writes it at the end of a sweep of one point. The times were typed in."""
    point = {"benchmark_id": 1, "point_type": "decode", "batch_size": 2, "total_kv_read_tokens": 64}
    rank_results = [
        {"dp_rank": rank, "fpms": [{"counter_id": 1, "dp_rank": rank, "wall_time": 0.01 * (rank + 1)}]}
        for rank in range(dp_size)
    ]
    wall_time = 0.01 * dp_size
    partial = status == "partial"
    payload = {
        "schema_version": 2,
        "artifact_type": "rank",
        "status": status,
        "valid": status == "complete",
        "usable": status != "failed",
        "stop_reason": "timeout" if partial else None,
        "run_id": "scheduler-run",
        "grid_digest": "grid-1",
        "timing": {
            "started_at": "2026-01-01T00:00:00Z",
            "completed_at": "2026-01-01T00:00:10Z",
            "benchmark_elapsed_seconds": 10.0,
            "measured_iteration_seconds": wall_time,
        },
        "dp": {"rank": dp_rank, "size": dp_size},
        "coverage": {"expected_points": 2 if partial else 1, "completed_points": 1, "skipped_points": 0},
        "config": {"mode": mode, "timing_source": "auto"},
        "engine": {
            "attention": {"backend_requested": None, "backend_resolved": None, "resolution": "pending_worker_probe"},
            "parallel": {
                "data_parallel_rank": dp_rank,
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "prefill_context_parallel_size": 1,
            },
            "versions": {"vllm": "0.35.0"},
            "resolved": None,
            "resolution": "pending_worker_probe",
        },
        "producer": {"name": "aisim_vllmbench", "artifact_format": 1, "written_by": "scheduler"},
        "results": [{"point": point, "kv_seed_regime": "real_kv", "fpms": rank_results[dp_rank]["fpms"]}],
        "iteration_groups": [
            {
                "benchmark_id": 1,
                "point": point,
                "expected_dp_ranks": list(range(dp_size)),
                "complete": True,
                "wall_time": wall_time,
                "rank_results": rank_results,
            }
        ],
        "skipped_points": [],
        "missing_phases": [],
        "error": None,
    }
    if status == "failed":
        payload.update(
            usable=False,
            error="benchmark_id=1: benchmark point failed: measured_decode_context_mismatch",
            results=[],
            iteration_groups=[],
        )
        payload["coverage"] = {"expected_points": 1, "completed_points": 0, "skipped_points": 0}
    return payload


def _probe_reply(dp_rank: int) -> dict:
    """A FAKE answer of one model worker to the engine probe."""
    return {
        "tp_rank": 0,
        "pp_rank": 0,
        "pcp_rank": 0,
        "worker_rank": 0,
        "dp_rank": dp_rank,
        "attention_backends": {"model.layers.0.self_attn.attn": "FLASH_ATTN"},
        "mla_prefill_backend": None,
        "cudagraph_mode_resolved": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes_resolved": [1, 2, 4],
        "capture_errors": {},
    }


@dataclasses.dataclass
class _FakeWorld:
    """What the FAKE vLLM of one ``main`` call is and does, and what it was asked."""

    version: str = "0.35.0"
    config: SimpleNamespace = dataclasses.field(default_factory=lambda: _fake_vllm_config())
    engine_args: SimpleNamespace = dataclasses.field(default_factory=_fake_engine_args)
    # What the FAKE scheduler leaves when the engine is built: "complete", "partial", "failed" or None (nothing).
    scheduler: str | None = "complete"
    # In the place of the above, one entry for every rank: a payload, a text to write as it is, or None for a
    # rank that leaves no file.
    scheduler_payloads: list | None = None
    build_error: BaseException | None = None
    # The engine reports itself dead from the first question on.
    engine_dead: bool = False
    # Sent to this process once, from a timer, while the launcher waits for the rank files.
    signal_during_wait: int | None = None
    calls: list = dataclasses.field(default_factory=list)
    engine: object = None
    benchmark_config: dict | None = None
    timing_at_build: object = None
    output_handler_started: bool = False


class _FakeEngine:
    """A FAKE of vLLM's ``AsyncLLM``: ``collective_rpc``, ``errored`` and ``shutdown``, and nothing else."""

    def __init__(self, world: _FakeWorld) -> None:
        self._world = world
        self.shutdown_calls: list = []
        self.rpc_calls: list = []

    @property
    def errored(self) -> bool:
        return self._world.engine_dead

    async def collective_rpc(self, method: str, timeout: float | None = None) -> list:
        self.rpc_calls.append((method, timeout))
        size = self._world.config.parallel_config.data_parallel_size
        return [_probe_reply(rank) for rank in range(size)]

    def shutdown(self, timeout: float | None = None) -> None:
        self.shutdown_calls.append(timeout)
        self._world.calls.append("shutdown")


def _install_fake_vllm(monkeypatch, world: _FakeWorld) -> None:
    """Put FAKE functions in the place of the four that reach vLLM."""

    def fake_parse(vllm_argv):
        world.calls.append(("parse", list(vllm_argv)))
        return world.engine_args

    def fake_create(engine_args):
        world.calls.append("create_engine_config")
        assert engine_args is world.engine_args
        return world.config

    def fake_build(vllm_config, decided):
        world.calls.append("build_engine")
        world.timing_at_build = decided
        world.benchmark_config = get_benchmark_config(vllm_config.additional_config)
        # vLLM's AsyncLLM starts its output handler only inside a running event loop.
        world.output_handler_started = asyncio.get_running_loop().is_running()
        if world.build_error is not None:
            raise world.build_error
        _, rank_paths, _ = artifact.benchmark_output_paths(world.benchmark_config, vllm_config)
        size = vllm_config.parallel_config.data_parallel_size
        payloads = world.scheduler_payloads
        if payloads is None and world.scheduler is not None:
            mode = world.benchmark_config["mode"]
            payloads = [_fake_rank_payload(rank, size, mode=mode, status=world.scheduler) for rank in range(size)]
        for path, payload in zip(rank_paths, payloads or [], strict=False):
            # None: this rank leaves no file. A text is written as it is, for a file that is no rank artifact.
            if payload is not None:
                path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
        if world.signal_during_wait is not None:
            threading.Timer(0.3, signal.raise_signal, [world.signal_during_wait]).start()
        world.engine = _FakeEngine(world)
        return world.engine

    monkeypatch.setattr(launcher, "_vllm_version", lambda: world.version)
    monkeypatch.setattr(launcher, "_parse_engine_args", fake_parse)
    monkeypatch.setattr(launcher, "_create_engine_config", fake_create)
    monkeypatch.setattr(launcher, "_build_engine", fake_build)


@pytest.fixture
def world(monkeypatch, no_final_wait, own_signal_handlers):
    """A FAKE vLLM for ``main``. ``os.environ`` is put back after the test: ``main`` sets variables in it."""
    fake = _FakeWorld()
    _install_fake_vllm(monkeypatch, fake)
    for name in ("VLLM_NO_USAGE_STATS", "VLLM_WORKER_MULTIPROC_METHOD", "PYTHONPATH"):
        if name in os.environ:
            monkeypatch.setenv(name, os.environ[name])
        else:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return fake


def _main(tmp_path, *flags: str, mode: str = "decode") -> tuple[int, Path]:
    output = tmp_path / "results" / "benchmark.json"
    code = launcher.main(["--benchmark-mode", mode, "--benchmark-output-path", str(output), "--model", MODEL, *flags])
    return code, output


def _names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir()) if directory.exists() else []


def test_a_complete_run_leaves_rank_file_merged_file_and_sidecar_and_exits_0(tmp_path, world, capsys):
    code, output = _main(tmp_path, "--max-num-seqs", "8")

    assert code == 0
    assert _names(output.parent) == ["benchmark.json", "benchmark_merged.json", "benchmark_merged_worker_probe.json"]
    merged = json.loads((output.parent / "benchmark_merged.json").read_text())
    assert (merged["artifact_type"], merged["status"], merged["valid"]) == ("merged", "complete", True)
    assert merged["run_id"] == "scheduler-run"
    assert merged["rank_files"] == [str(output)]
    assert merged["worker_probe_path"] == str(output.parent / "benchmark_merged_worker_probe.json")
    assert merged["producer"] == {"name": "aisim_vllmbench", "artifact_format": 1, "written_by": "scheduler"}
    assert merged["launcher"] == {
        "vllm_version": "0.35.0",
        "tested_versions": ["0.34.0", "0.35.0"],
        "vllm_version_tested": True,
        "engine": {
            "scheduler_cls": "vllmbench_scheduler.VllmBenchScheduler",
            "worker_cls": "auto",
            "worker_extension_cls": "vllmbench_worker.FpmBenchmarkWorkerExtension",
            "cudagraph_metrics_auto_enabled": True,
            "iteration_details": True,
            "distributed_executor_backend": "mp",
            "distributed_executor_backend_defaulted": True,
        },
        "timing": {"requested": "auto", "enabled": True, "reason": None},
        "points_file": None,
    }
    sidecar = json.loads((output.parent / "benchmark_merged_worker_probe.json").read_text())
    assert sidecar["schema"] == "dynamo.fpm.benchmark_worker_probe"
    assert sidecar["run_id"] == "scheduler-run"
    assert sidecar["merged"]["resolution"] == "worker_probe"
    # The rank file is the scheduler's with the launcher's entry added, and nothing else in it was touched.
    assert json.loads(output.read_text()) == {**_fake_rank_payload(0, 1), "launcher": merged["launcher"]}
    # The command named no executor backend: the engine arguments got mp, and nothing warned of it.
    assert world.engine_args.distributed_executor_backend == "mp"

    # What vLLM was asked, and in which order.
    assert world.calls == [
        ("parse", ["--model", MODEL, "--max-num-seqs", "8"]),
        "create_engine_config",
        "build_engine",
        "shutdown",
    ]
    assert world.output_handler_started is True
    assert world.engine.rpc_calls == [("fpm_engine_probe", artifact.ENGINE_PROBE_TIMEOUT_SECONDS)]
    assert world.engine.shutdown_calls == [15.0]
    # vLLM keys its compile cache by the entries, so the benchmark config is none of them.
    assert world.config.additional_config == {}
    assert world.benchmark_config["mode"] == "decode"
    assert world.benchmark_config["timing_source"] == "auto"
    assert world.benchmark_config["output_path"] == str(output)
    assert world.timing_at_build == launcher._Timing("auto", True, None, None)
    assert os.environ["VLLM_NO_USAGE_STATS"] == "1"
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert os.environ["PYTHONPATH"].split(os.pathsep)[-1] == str(RUNTIME)

    lines = capsys.readouterr().err.splitlines()
    assert lines[-1] == f"[vllmbench] complete: wrote {output.parent / 'benchmark_merged.json'}"
    assert any(line.startswith("[vllmbench] Waiting for benchmark to complete") for line in lines)
    assert (
        "[vllmbench] timing source: vLLM's GPU iteration timing (CUDA events); the host clock is recorded beside it"
        in lines
    )
    assert not any("WARNING" in line for line in lines)


def test_a_run_on_the_in_process_executor_is_warned_of_once_and_recorded_in_every_file(tmp_path, world, capsys):
    """The command names ``uni``: vLLM's parser leaves it on the engine arguments and builds the config with it."""
    world.engine_args = _fake_engine_args(distributed_executor_backend="uni")
    world.config = _fake_vllm_config(data_parallel_size=2, is_moe=True)
    world.config.parallel_config.distributed_executor_backend = "uni"

    code, output = _main(tmp_path, "--distributed-executor-backend", "uni", "--benchmark-timing-source", "host")

    assert code == 0
    assert world.engine_args.distributed_executor_backend == "uni"
    lines = capsys.readouterr().err.splitlines()
    warnings = [line for line in lines if "WARNING" in line]
    assert len(warnings) == 1
    assert warnings[0].startswith(
        "[vllmbench] WARNING: --distributed-executor-backend uni runs the model worker inside EngineCore."
    )
    assert "gpu_time, where the run has it, is not affected" in warnings[0]
    # Said before the engine is built.
    assert lines.index(warnings[0]) < next(index for index, line in enumerate(lines) if "building the engine" in line)
    merged = json.loads((output.parent / "benchmark_merged.json").read_text())
    for name in ("benchmark.json", "benchmark_dp1.json", "benchmark_merged.json"):
        entry = json.loads((output.parent / name).read_text())["launcher"]
        assert entry == merged["launcher"]
        assert entry["engine"]["distributed_executor_backend"] == "uni"
        assert entry["engine"]["distributed_executor_backend_defaulted"] is False
    for rank, name in enumerate(["benchmark.json", "benchmark_dp1.json"]):
        on_disk = json.loads((output.parent / name).read_text())
        del on_disk["launcher"]
        assert on_disk == _fake_rank_payload(rank, 2)


def test_a_setup_that_is_refused_is_not_warned_of_its_executor_backend(tmp_path, world, capsys):
    world.config = _fake_vllm_config(data_parallel_size=2)
    world.config.parallel_config.distributed_executor_backend = "uni"

    code, _ = _main(tmp_path)

    assert code == 64
    assert "WARNING" not in capsys.readouterr().err


def test_cuda_event_timing_is_refused_where_dummy_batch_records_can_overtake(tmp_path, world, capsys):
    world.config = _fake_vllm_config(data_parallel_size=2, is_moe=True)
    world.config.max_concurrent_batches = 3

    code, output = _main(tmp_path, "--benchmark-timing-source", "cuda-event")

    assert code == launcher.EXIT_REJECTED
    assert "build_engine" not in world.calls
    lines = capsys.readouterr().err.splitlines()
    assert any(
        line.startswith(
            "[vllmbench] FAILED: rejected: cuda-event timing cannot be kept with --data-parallel-size 2 with 3 "
            "concurrent batches"
        )
        for line in lines
    )
    failed = json.loads(output.read_text())
    assert (failed["status"], failed["producer"]["written_by"]) == ("failed", "launcher")


def test_auto_timing_goes_on_with_a_warning_where_dummy_batch_records_can_overtake(tmp_path, world, capsys):
    world.config = _fake_vllm_config(data_parallel_size=2, is_moe=True)
    world.config.max_concurrent_batches = 3

    code, _ = _main(tmp_path)

    assert code == 0
    assert world.timing_at_build == launcher._Timing("auto", True, None, None)
    lines = capsys.readouterr().err.splitlines()
    assert any(
        line.startswith("[vllmbench] WARNING: --data-parallel-size 2 with 3 concurrent batches") for line in lines
    )


def test_a_run_of_several_ranks_merges_every_rank_file(tmp_path, world):
    world.config = _fake_vllm_config(data_parallel_size=2, is_moe=True)

    code, output = _main(tmp_path)

    assert code == 0
    assert _names(output.parent) == [
        "benchmark.json",
        "benchmark_dp1.json",
        "benchmark_merged.json",
        "benchmark_merged_worker_probe.json",
    ]
    merged = json.loads((output.parent / "benchmark_merged.json").read_text())
    assert merged["dp"] == {"ranks": [0, 1], "source_ranks": [0, 1], "managed_size": 2, "global_size": 2}
    assert merged["rank_files"] == [str(output), str(output.parent / "benchmark_dp1.json")]
    assert [row["point"]["dp_rank"] for row in merged["results"]] == [0, 1]
    assert merged["iteration_groups"][0]["wall_time"] == 0.02
    sidecar = json.loads((output.parent / "benchmark_merged_worker_probe.json").read_text())
    assert sorted(sidecar["ranks"]) == ["0", "1"]


def _fake_gpu_timing_block(status: str, reason: str) -> dict:
    """A FAKE ``gpu_timing`` block of a rank file whose run did not end GPU-timed."""
    return {
        "requested": "auto",
        "status": status,
        "reason": reason,
        "source": "vllm_iteration_record",
        "timing_scope": "model_step_cuda",
        "clock": "cuda_event",
        "span": "execute_model_start_to_sample_tokens_return",
    }


@pytest.mark.parametrize("gave_up", [0, 1], ids=["rank0_gave_gpu_timing_up", "rank1_gave_gpu_timing_up"])
def test_ranks_that_have_no_gpu_timing_for_different_reasons_are_merged_and_the_run_exits_0(
    tmp_path, world, capsys, gave_up
):
    """One rank of the launcher's group had no GPU timing, and the other gave its own up before its first step:
    both files say ``unavailable``, each with its own reason. The launcher asked the engine for GPU timing."""
    world.config = _fake_vllm_config(data_parallel_size=2, is_moe=True)
    reasons = ["gate:device_type", "gate:device_type"]
    reasons[gave_up] = f"rank {1 - gave_up}: gpu_timing_unavailable"
    world.scheduler_payloads = [
        {**_fake_rank_payload(rank, 2), "gpu_timing": _fake_gpu_timing_block("unavailable", reasons[rank])}
        for rank in range(2)
    ]

    code, output = _main(tmp_path)

    assert code == 0
    assert _names(output.parent) == [
        "benchmark.json",
        "benchmark_dp1.json",
        "benchmark_merged.json",
        "benchmark_merged_worker_probe.json",
    ]
    merged_text = (output.parent / "benchmark_merged.json").read_text()
    merged = json.loads(merged_text)
    assert (merged["status"], merged["valid"]) == ("complete", True)
    assert merged["dp"]["source_ranks"] == [0, 1]
    # The block of the first rank; every rank file keeps its own.
    assert merged["gpu_timing"] == _fake_gpu_timing_block("unavailable", reasons[0])
    for rank, name in enumerate(["benchmark.json", "benchmark_dp1.json"]):
        on_disk = json.loads((output.parent / name).read_text())
        assert on_disk["gpu_timing"] == _fake_gpu_timing_block("unavailable", reasons[rank])
    # The merged file is on the host clock.
    assert '"gpu_time"' not in merged_text
    assert "measured_gpu_iteration_seconds" not in merged["timing"]
    assert merged["iteration_groups"][0]["wall_time"] == 0.02
    # What the launcher decided before the engine was built stands beside what the run did.
    assert merged["launcher"]["timing"] == {"requested": "auto", "enabled": True, "reason": None}
    assert capsys.readouterr().err.splitlines()[-1] == (
        f"[vllmbench] complete: wrote {output.parent / 'benchmark_merged.json'}"
    )


def _docstring_section(title: str) -> str:
    """The section of the launcher's module docstring under ``title``, as one line."""
    lines = launcher.__doc__.splitlines()
    body = []
    for line in lines[lines.index(title) + 1 :]:
        if line and not line.startswith(" "):
            break
        body.append(line.strip())
    return " ".join(part for part in body if part)


@pytest.mark.parametrize("gave_up", [0, 1], ids=["rank0_gave_gpu_timing_up", "rank1_gave_gpu_timing_up"])
def test_the_docstring_names_the_fields_of_the_launchers_decision_and_of_what_a_rank_did(tmp_path, world, gave_up):
    """The section "Timing source" of the module docstring sends a reader to ``timing`` of the ``launcher``
    entry for what the launcher decided and to ``gpu_timing`` for what a rank did, and says where the two part:
    at a rank that gave GPU timing up for its group. The section is held to those names, not to its wording,
    and the files of such a run are held to the section: each carries both fields, and they say different
    things."""
    section = _docstring_section("Timing source")
    for name in (
        f"``timing`` of the ``{artifact.LAUNCHER_KEY}`` entry",
        f"``{artifact.GPU_TIMING_KEY}``",
        f"``{artifact.GPU_TIMING_UNAVAILABLE}``",
    ):
        assert name in section, name

    world.config = _fake_vllm_config(data_parallel_size=2, is_moe=True)
    reasons = ["gate:collect_stats", "gate:collect_stats"]
    reasons[gave_up] = f"rank {1 - gave_up}: gpu_timing_unavailable"
    world.scheduler_payloads = [
        {**_fake_rank_payload(rank, 2), "gpu_timing": _fake_gpu_timing_block("unavailable", reasons[rank])}
        for rank in range(2)
    ]

    code, output = _main(tmp_path)

    assert code == 0
    # The launcher asked the engine for GPU timing, and its entry says so in every file of the run.
    assert world.timing_at_build == launcher._Timing("auto", True, None, None)
    files = ["benchmark.json", "benchmark_dp1.json", "benchmark_merged.json"]
    for name in files:
        data = json.loads((output.parent / name).read_text())
        assert data[artifact.LAUNCHER_KEY]["timing"] == {"requested": "auto", "enabled": True, "reason": None}, name
        assert data[artifact.GPU_TIMING_KEY]["status"] == artifact.GPU_TIMING_UNAVAILABLE, name
    # The file of the rank that gave GPU timing up names its peer.
    gave_up_file = json.loads((output.parent / files[gave_up]).read_text())
    assert gave_up_file[artifact.GPU_TIMING_KEY]["reason"] == f"rank {1 - gave_up}: gpu_timing_unavailable"


@pytest.mark.parametrize("invalid_rank", [0, 1])
def test_rank_files_that_differ_in_their_gpu_timing_status_fail_the_run(tmp_path, world, capsys, invalid_rank):
    """One clock for the ranks of a merge: ``invalid`` beside ``unavailable`` is refused, and no merged file is
    written."""
    world.config = _fake_vllm_config(data_parallel_size=2, is_moe=True)
    blocks = [_fake_gpu_timing_block("unavailable", "gate:device_type") for _ in range(2)]
    blocks[invalid_rank] = _fake_gpu_timing_block("invalid", f"rank {1 - invalid_rank}: gpu_timing_unavailable")
    world.scheduler_payloads = [{**_fake_rank_payload(rank, 2), "gpu_timing": blocks[rank]} for rank in range(2)]

    code, output = _main(tmp_path)

    assert code == 65
    assert _names(output.parent) == ["benchmark.json", "benchmark_dp1.json"]
    for rank, name in enumerate(["benchmark.json", "benchmark_dp1.json"]):
        assert json.loads((output.parent / name).read_text()) == world.scheduler_payloads[rank]
    error = capsys.readouterr().err
    assert "[vllmbench] FAILED: benchmark_failed: Self-benchmark GPU timing status mismatch at" in error


def test_the_host_clock_run_asks_the_engine_for_no_iteration_details(tmp_path, world, capsys):
    world.engine_args = _fake_engine_args(enable_logging_iteration_details=True)

    code, output = _main(tmp_path, "--benchmark-timing-source", "host")

    assert code == 0
    assert world.engine_args.enable_logging_iteration_details is False
    assert world.benchmark_config["timing_source"] == "host"
    assert world.timing_at_build == launcher._Timing("host", False, "disabled_by_flag", None)
    merged = json.loads((output.parent / "benchmark_merged.json").read_text())
    assert merged["launcher"]["timing"] == {"requested": "host", "enabled": False, "reason": "disabled_by_flag"}
    assert merged["launcher"]["engine"]["iteration_details"] is False
    assert "[vllmbench] timing source: the host clock (disabled_by_flag)" in capsys.readouterr().err


def test_an_older_vllm_runs_on_the_host_clock_and_the_reason_is_recorded(tmp_path, world, capsys):
    world.version = "0.34.0"

    code, output = _main(tmp_path)

    assert code == 0
    assert world.engine_args.enable_logging_iteration_details is False
    assert world.benchmark_config["timing_source"] == "auto"
    merged = json.loads((output.parent / "benchmark_merged.json").read_text())
    assert merged["launcher"]["timing"] == {
        "requested": "auto",
        "enabled": False,
        "reason": "vllm_version_below_0.35.0",
    }
    # 0.34.0 is a release the benchmark ran on, on this clock.
    assert merged["launcher"]["vllm_version_tested"] is True
    error = capsys.readouterr().err
    assert "is not a tested version" not in error
    assert "[vllmbench] timing source: the host clock (vllm_version_below_0.35.0)" in error


@pytest.mark.parametrize("version", ["0.33.0", "0.36.0"])
def test_a_release_the_benchmark_was_not_run_on_goes_on_with_a_line_and_is_recorded_in_every_file(
    tmp_path, world, capsys, version
):
    world.version = version

    code, output = _main(tmp_path)

    assert code == 0
    for name in ("benchmark.json", "benchmark_merged.json"):
        entry = json.loads((output.parent / name).read_text())["launcher"]
        assert (entry["vllm_version"], entry["vllm_version_tested"]) == (version, False)
        assert entry["tested_versions"] == ["0.34.0", "0.35.0"]
    line = f"[vllmbench] vLLM {version} is not a tested version (tested: 0.34.0, 0.35.0); the run goes on"
    assert capsys.readouterr().err.splitlines().count(line) == 1


def test_a_config_whose_gate_is_off_runs_on_the_host_clock_and_the_engine_flag_is_taken_back(tmp_path, world, capsys):
    world.config = _fake_vllm_config(gate=False, device_type="cpu")

    code, output = _main(tmp_path)

    assert code == 0
    # Asked for on the engine arguments, before the config existed, and switched off on the config vLLM built.
    assert world.engine_args.enable_logging_iteration_details is True
    assert world.config.observability_config.enable_logging_iteration_details is False
    assert world.timing_at_build == launcher._Timing("auto", False, "gate:device_type", None)
    merged = json.loads((output.parent / "benchmark_merged.json").read_text())
    assert merged["launcher"]["timing"] == {"requested": "auto", "enabled": False, "reason": "gate:device_type"}
    assert merged["launcher"]["engine"]["iteration_details"] is False
    assert "[vllmbench] timing source: the host clock (gate:device_type)" in capsys.readouterr().err
    # The scheduler decides again in EngineCore, on the config the launcher handed over, and writes its reason
    # into the rank file as ``gpu_timing.reason``: it names the condition the launcher named, not the option
    # the launcher switched off.
    schedulers = timing.decide_timing_source(
        "auto", world.version, collect_stats=True, **timing.gate_facts(world.config)
    )
    assert timing.gpu_timing_block(schedulers)["reason"] == merged["launcher"]["timing"]["reason"]


@pytest.mark.parametrize(
    ("version", "config", "reason"),
    [
        ("0.34.0", _fake_vllm_config(), "rejected: gpu_timing_unavailable:vllm_version_below_0.35.0"),
        (
            "0.35.0",
            _fake_vllm_config(gate=False, device_type="cpu"),
            "rejected: gpu_timing_unavailable:gate:device_type",
        ),
    ],
)
def test_required_gpu_timing_that_cannot_be_had_is_refused_before_the_engine_is_built(
    tmp_path, world, capsys, version, config, reason
):
    world.version, world.config = version, config

    code, output = _main(tmp_path, "--benchmark-timing-source", "cuda-event")

    assert code == 64
    assert "build_engine" not in world.calls
    assert _names(output.parent) == ["benchmark.json"]
    failed = json.loads(output.read_text())
    assert (failed["status"], failed["error"]) == ("failed", reason)
    assert f"[vllmbench] FAILED: {reason}" in capsys.readouterr().err


def test_required_gpu_timing_fails_the_run_when_the_rank_files_have_none(tmp_path, world, capsys):
    """The FAKE scheduler's files carry no ``gpu_timing`` block although the launcher asked for CUDA events."""
    code, output = _main(tmp_path, "--benchmark-timing-source", "cuda-event")

    assert code == 65
    assert _names(output.parent) == ["benchmark.json"]
    assert json.loads(output.read_text()) == _fake_rank_payload(0, 1)
    error = capsys.readouterr().err
    assert "[vllmbench] FAILED: benchmark_failed: Self-benchmark results at" in error
    assert "carry no complete GPU timing although CUDA-event timing was required" in error
    assert world.engine.shutdown_calls == [15.0]


def test_a_partial_run_writes_the_merged_file_and_exits_66(tmp_path, world, capsys):
    world.scheduler = "partial"

    code, output = _main(tmp_path)

    assert code == 66
    assert _names(output.parent) == ["benchmark.json", "benchmark_merged.json", "benchmark_merged_worker_probe.json"]
    merged = json.loads((output.parent / "benchmark_merged.json").read_text())
    assert (merged["status"], merged["valid"], merged["stop_reason"]) == ("partial", False, "timeout")
    last = capsys.readouterr().err.splitlines()[-1]
    assert last.startswith("[vllmbench] PARTIAL: the soft deadline ended the run (coverage ")


def test_the_schedulers_failed_artifact_is_kept_and_the_run_exits_65(tmp_path, world, capsys):
    world.scheduler = "failed"

    code, output = _main(tmp_path)

    assert code == 65
    assert _names(output.parent) == ["benchmark.json"]
    assert json.loads(output.read_text()) == _fake_rank_payload(0, 1, status="failed")
    lines = capsys.readouterr().err.splitlines()
    assert any(
        line.startswith("[vllmbench] FAILED: benchmark_failed: Self-benchmark produced incomplete results at")
        and "status='failed'" in line
        # The scheduler's own reason is in the launcher's line.
        and "error='benchmark_id=1: benchmark point failed: measured_decode_context_mismatch'" in line
        for line in lines
    )
    assert f"[vllmbench] kept, not replaced by a failed artifact of the launcher: {output}" in lines
    assert world.engine.rpc_calls == []
    assert world.engine.shutdown_calls == [15.0]


def test_an_engine_that_dies_leaves_the_launchers_failed_artifact_for_every_rank(tmp_path, world, capsys):
    world.config = _fake_vllm_config(data_parallel_size=2, is_moe=True)
    world.scheduler = None
    world.engine_dead = True

    code, output = _main(tmp_path)

    assert code == 65
    assert _names(output.parent) == ["benchmark.json", "benchmark_dp1.json"]
    for rank, name in enumerate(["benchmark.json", "benchmark_dp1.json"]):
        failed = json.loads((output.parent / name).read_text())
        assert (failed["status"], failed["valid"]) == ("failed", False)
        assert failed["dp"] == {"rank": rank, "size": 2}
        assert failed["config"]["mode"] == "decode"
        assert failed["error"].startswith(
            "engine_failed: The engine ended before the self-benchmark published its results: vLLM reports the "
            "engine as dead. Missing: "
        )
        assert failed["producer"]["written_by"] == "launcher"
        assert failed["producer"]["vllm_version"] == "0.35.0"
        assert failed["producer"]["timing"] == {"requested": "auto", "enabled": True, "reason": None}
        # The launch has its own run id: the scheduler's never reached a file.
        assert failed["run_id"] != "scheduler-run" and len(failed["run_id"]) == 32
    lines = capsys.readouterr().err.splitlines()
    assert sum(line.startswith("[vllmbench] FAILED: engine_failed: ") for line in lines) == 1
    assert world.engine.shutdown_calls == [15.0]


def test_a_rank_file_that_is_missing_for_one_rank_only_is_written_and_the_other_is_kept(tmp_path, world):
    world.config = _fake_vllm_config(data_parallel_size=2, is_moe=True)
    world.scheduler_payloads = [_fake_rank_payload(0, 2)]
    world.engine_dead = True

    code, output = _main(tmp_path)

    assert code == 65
    assert json.loads(output.read_text()) == _fake_rank_payload(0, 2)
    assert json.loads((output.parent / "benchmark_dp1.json").read_text())["producer"]["written_by"] == "launcher"


def test_the_reason_of_a_rank_that_failed_is_in_the_launchers_line_when_the_engine_ended(tmp_path, world, capsys):
    """Data-parallel ranks: the scheduler of rank 1 aborted and wrote its failed file, and vLLM ended the engine
    before rank 0 wrote one. The launcher's line and its failed artifact for rank 0 name what rank 1 recorded."""
    world.config = _fake_vllm_config(data_parallel_size=2, is_moe=True)
    failed_rank = _fake_rank_payload(1, 2, status="failed")
    failed_rank["error"] = "gpu_timing_invalid:flush_steps_exhausted"
    world.scheduler_payloads = [None, failed_rank]
    world.engine_dead = True

    code, output = _main(tmp_path)

    assert code == 65
    reason = (
        "engine_failed: The engine ended before the self-benchmark published its results: vLLM reports the engine "
        f"as dead. Missing: [PosixPath('{output}')]. Failed rank files: benchmark_dp1.json: "
        "gpu_timing_invalid:flush_steps_exhausted"
    )
    assert f"[vllmbench] FAILED: {reason}" in capsys.readouterr().err.splitlines()
    written = json.loads(output.read_text())
    assert (written["producer"]["written_by"], written["error"]) == ("launcher", reason)
    # The scheduler's own file is kept as it is.
    assert json.loads((output.parent / "benchmark_dp1.json").read_text()) == failed_rank


@pytest.mark.parametrize(
    "text",
    ["[]", "null"],
    ids=["a-list", "null"],
)
def test_a_rank_file_that_is_no_json_object_is_a_failed_run_not_an_internal_error(tmp_path, world, capsys, text):
    world.scheduler_payloads = [text]

    code, output = _main(tmp_path)

    assert code == 65
    assert _names(output.parent) == ["benchmark.json"]
    assert output.read_text() == text
    error = capsys.readouterr().err
    assert "[vllmbench] FAILED: benchmark_failed: Self-benchmark results at " in error
    # The launcher's own check found it: there is no cause to show.
    assert "Traceback (most recent call last)" not in error
    assert f"[vllmbench] kept, not replaced by a failed artifact of the launcher: {output}" in error.splitlines()
    assert world.engine.shutdown_calls == [15.0]


def test_a_write_error_at_the_merged_file_leaves_the_rank_file_with_the_entry_and_exits_65(tmp_path, world, capsys):
    """The run was accepted, and the merged file cannot be written: its temporary path is a directory. The rank
    file was written back with the launcher's entry before that, so the launcher says that it kept the file,
    not that the file is as the scheduler left it."""
    output = tmp_path / "results" / "benchmark.json"
    (output.parent / "benchmark_merged.json.tmp").mkdir(parents=True)

    code, _ = _main(tmp_path)

    assert code == 65
    assert _names(output.parent) == ["benchmark.json", "benchmark_merged.json.tmp"]
    on_disk = json.loads(output.read_text())
    assert on_disk.pop("launcher")["engine"]["distributed_executor_backend"] == "mp"
    assert on_disk == _fake_rank_payload(0, 1)
    lines = capsys.readouterr().err.splitlines()
    assert any(line.startswith("[vllmbench] FAILED: benchmark_failed: [Errno 21] Is a directory") for line in lines)
    assert f"[vllmbench] kept, not replaced by a failed artifact of the launcher: {output}" in lines
    assert not any("left as it was" in line for line in lines)
    assert world.engine.shutdown_calls == [15.0]


def _with_huge_elapsed_time() -> str:
    payload = _fake_rank_payload(0, 1)
    # JSON keeps an integer of any size; no float holds this one.
    payload["timing"]["benchmark_elapsed_seconds"] = 10**400
    return json.dumps(payload)


@pytest.mark.parametrize(
    ("text", "cause"),
    [
        (json.dumps({**_fake_rank_payload(0, 1), "dp": None}), "AttributeError"),
        (_with_huge_elapsed_time(), "OverflowError"),
    ],
    ids=["no-dp-block", "an-integer-no-float-holds"],
)
def test_a_rank_file_of_another_form_is_a_failed_run_with_the_traceback_of_what_it_broke(
    tmp_path, world, capsys, text, cause
):
    """An exception of the validation or the merge code itself: a failed run, exit code 65, and the traceback
    on stderr, because a mistake in that code would raise the same and only the traceback tells the two apart."""
    world.scheduler_payloads = [text]

    code, output = _main(tmp_path)

    assert code == 65
    assert _names(output.parent) == ["benchmark.json"]
    assert output.read_text() == text
    error = capsys.readouterr().err
    lines = error.splitlines()
    failed = [line for line in lines if line.startswith("[vllmbench] FAILED: ")]
    assert len(failed) == 1
    assert failed[0].startswith("[vllmbench] FAILED: benchmark_failed: Self-benchmark results at ")
    assert f"do not have the form of a rank artifact: {cause}: " in failed[0]
    # Both tracebacks, the cause first, and before the outcome line.
    assert error.count("Traceback (most recent call last)") == 2
    assert "The above exception was the direct cause of the following exception:" in error
    assert any(line.startswith(f"{cause}: ") for line in lines)
    assert any(line.startswith("vllmbench_artifact.BenchmarkMalformedError: ") for line in lines)
    assert error.index("Traceback (most recent call last)") < error.index("[vllmbench] FAILED: ")
    assert f"[vllmbench] kept, not replaced by a failed artifact of the launcher: {output}" in lines
    written = _names(output.parent)
    assert "benchmark_merged.json" not in written
    assert world.engine.shutdown_calls == [15.0]


def test_a_result_path_that_cannot_be_cleared_is_refused_before_the_engine_is_built(tmp_path, world, capsys):
    """A directory where the merged file goes: nothing the launcher could write its result to."""
    output = tmp_path / "results" / "benchmark.json"
    (output.parent / "benchmark_merged.json").mkdir(parents=True)

    code, _ = _main(tmp_path)

    assert code == 64
    assert "build_engine" not in world.calls
    error = capsys.readouterr().err
    assert "[vllmbench] FAILED: rejected: a result file of an earlier run cannot be deleted: " in error
    assert "Traceback (most recent call last)" not in error
    failed = json.loads(output.read_text())
    assert (failed["status"], failed["producer"]["written_by"]) == ("failed", "launcher")
    assert (output.parent / "benchmark_merged.json").is_dir()


@pytest.mark.parametrize(
    ("error", "code", "reason"),
    [
        (
            launcher._Failed("engine_failed: the engine build raised RuntimeError: Engine core initialization failed"),
            65,
            "engine_failed: the engine build raised RuntimeError: Engine core initialization failed",
        ),
        (
            launcher._Failed("rejected: vLLM raised ValueError while building the engine: no"),
            64,
            "rejected: vLLM raised",
        ),
        (KeyError("surprise"), 70, "internal_error: KeyError: 'surprise'"),
    ],
)
def test_a_failed_engine_build_leaves_a_failed_artifact(tmp_path, world, capsys, error, code, reason):
    world.build_error = error

    got, output = _main(tmp_path)

    assert got == code
    assert _names(output.parent) == ["benchmark.json"]
    failed = json.loads(output.read_text())
    assert failed["status"] == "failed"
    assert failed["error"].startswith(reason)
    assert f"[vllmbench] wrote the failed artifact {output}" in capsys.readouterr().err.splitlines()


@pytest.mark.parametrize(
    ("flags", "reason"),
    [
        (["--benchmark-timeout", "0"], "rejected: --benchmark-timeout must be positive"),
        (
            ["--benchmark-power-window-s", "2"],
            "rejected: --benchmark-power-window-s is not supported: this producer measures no power.",
        ),
    ],
)
def test_a_refused_flag_leaves_a_failed_artifact_and_reaches_no_vllm(tmp_path, world, capsys, flags, reason):
    code, output = _main(tmp_path, *flags)

    assert code == 64
    assert world.calls == []
    assert _names(output.parent) == ["benchmark.json"]
    failed = json.loads(output.read_text())
    assert failed["status"] == "failed"
    assert failed["error"].startswith(reason)
    assert failed["config"]["mode"] == "decode"
    assert failed["producer"] == {"name": "aisim_vllmbench", "artifact_format": 1, "written_by": "launcher"}
    assert f"[vllmbench] FAILED: {failed['error']}" in capsys.readouterr().err.splitlines()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            {"speculative_config": SimpleNamespace()},
            "rejected: decode self-benchmarking does not yet support speculative",
        ),
        ({"pipeline_parallel_size": 2}, "rejected: decode self-benchmarking does not yet support pipeline"),
        ({"data_parallel_size": 2}, "rejected: --benchmark-mode cannot be combined with --data-parallel-size 2"),
    ],
)
def test_a_setup_the_benchmark_does_not_cover_is_refused_before_the_engine_is_built(tmp_path, world, change, reason):
    world.config = _fake_vllm_config(**change)

    code, output = _main(tmp_path)

    assert code == 64
    assert "build_engine" not in world.calls
    assert json.loads(output.read_text())["error"].startswith(reason)
    # Refused before the number of ranks was taken over: one file, at the output path.
    assert _names(output.parent) == ["benchmark.json"]


def test_a_vllm_below_the_floor_is_refused(tmp_path, world):
    world.version = "0.32.0"

    code, output = _main(tmp_path)

    assert code == 64
    assert world.calls == []
    assert json.loads(output.read_text())["error"] == (
        "rejected: vLLM 0.32.0 is older than 0.33.0, the oldest release the benchmark supports"
    )


def test_a_scheduler_class_that_is_not_the_benchmarks_is_refused(tmp_path, world):
    world.engine_args = _fake_engine_args(scheduler_cls="vllm.v1.core.sched.scheduler.Scheduler")

    code, output = _main(tmp_path)

    assert code == 64
    assert "create_engine_config" not in world.calls
    assert json.loads(output.read_text())["error"].startswith("rejected: --benchmark-mode requires VllmBenchScheduler")


def test_the_result_files_of_an_earlier_run_are_deleted_before_the_engine_is_built(tmp_path, world, capsys):
    output = tmp_path / "results" / "benchmark.json"
    output.parent.mkdir()
    stale = [output, output.parent / "benchmark_merged.json", output.parent / "benchmark_merged_worker_probe.json"]
    for path in stale:
        path.write_text('{"run_id": "earlier"}')
    others = [output.parent / "benchmark_dp1.json", output.parent / "benchmark-points.json"]
    for path in others:
        path.write_text('{"run_id": "not this launcher"}')

    code, _ = _main(tmp_path)

    assert code == 0
    assert json.loads(output.read_text())["run_id"] == "scheduler-run"
    assert json.loads((output.parent / "benchmark_merged.json").read_text())["run_id"] == "scheduler-run"
    assert all(json.loads(path.read_text())["run_id"] == "not this launcher" for path in others)
    assert "[vllmbench] deleted the result files of an earlier run: " in capsys.readouterr().err


def test_a_refused_launch_does_not_replace_the_result_of_an_earlier_run(tmp_path, world, capsys):
    output = tmp_path / "results" / "benchmark.json"
    output.parent.mkdir()
    output.write_text('{"run_id": "earlier", "status": "complete"}')

    code, _ = _main(tmp_path, "--benchmark-timeout", "0")

    assert code == 64
    assert json.loads(output.read_text()) == {"run_id": "earlier", "status": "complete"}
    lines = capsys.readouterr().err.splitlines()
    assert "[vllmbench] FAILED: rejected: --benchmark-timeout must be positive" in lines
    assert f"[vllmbench] kept, not replaced by a failed artifact of the launcher: {output}" in lines


def test_an_output_path_that_names_no_file_is_refused_without_an_artifact(tmp_path, world, capsys):
    code = launcher.main(["--benchmark-mode", "decode", "--benchmark-output-path", f"{tmp_path}/results/"])

    assert code == 64
    assert world.calls == []
    assert _names(tmp_path) == []
    error = capsys.readouterr().err
    assert "[vllmbench] FAILED: rejected: --benchmark-output-path" in error
    assert "no result file was written: the output path names no file" in error


def test_a_points_file_under_the_name_of_a_result_file_is_refused_and_kept(tmp_path, world, capsys):
    pytest.importorskip("pydantic")
    path, points = write_benchmark_points(tmp_path)
    output = tmp_path / "benchmark.json"
    path.rename(output)

    code = launcher.main(
        ["--benchmark-mode", "agg", "--benchmark-output-path", str(output), "--benchmark-points-file", str(output)]
    )

    assert code == 64
    assert world.calls == []
    assert json.loads(output.read_text()) == points
    assert "no result file was written or deleted: one of them is an input file of the run" in capsys.readouterr().err


def test_a_stop_while_waiting_is_recorded_and_the_engine_is_shut_down(tmp_path, world, capsys):
    world.scheduler = None
    world.signal_during_wait = signal.SIGTERM

    started = time.monotonic()
    code, output = _main(tmp_path)

    assert code == 65
    assert time.monotonic() - started < 30
    failed = json.loads(output.read_text())
    assert failed["error"] == "stopped: signal SIGTERM"
    assert world.engine.shutdown_calls == [15.0]
    assert "[vllmbench] FAILED: stopped: signal SIGTERM" in capsys.readouterr().err.splitlines()
    # From the final write on the launcher ignores the signal, where the handler is still its own.
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN


def test_a_stop_after_the_merged_file_changes_nothing(tmp_path, world, capsys, monkeypatch):
    real_attach = artifact.attach_engine_resolved

    async def attach_then_signal(merged, engine, **kwargs):
        # The gate sends SIGTERM once it has accepted the files; here it arrives during the probe.
        signal.raise_signal(signal.SIGTERM)
        await real_attach(merged, engine, **kwargs)

    monkeypatch.setattr(artifact, "attach_engine_resolved", attach_then_signal)

    code, output = _main(tmp_path)

    assert code == 0
    assert _names(output.parent) == ["benchmark.json", "benchmark_merged.json", "benchmark_merged_worker_probe.json"]
    lines = capsys.readouterr().err.splitlines()
    assert "[vllmbench] signal SIGTERM arrived after the merged file was written and changes nothing" in lines
    assert lines[-1].startswith("[vllmbench] complete: wrote ")


def test_a_failed_engine_shutdown_is_said_and_a_complete_run_stays_complete(tmp_path, world, capsys, monkeypatch):
    def refuse(self, timeout=None):
        raise RuntimeError("EngineCore did not exit")

    monkeypatch.setattr(_FakeEngine, "shutdown", refuse)

    code, output = _main(tmp_path)

    assert code == 0
    assert "[vllmbench] the engine shutdown failed: RuntimeError: EngineCore did not exit" in capsys.readouterr().err
    assert json.loads((output.parent / "benchmark_merged.json").read_text())["status"] == "complete"


def test_a_shutdown_that_takes_no_timeout_is_called_without_one(tmp_path, world, monkeypatch):
    calls = []

    def old_shutdown(self):
        calls.append("shutdown()")

    monkeypatch.setattr(_FakeEngine, "shutdown", old_shutdown)

    code, _ = _main(tmp_path)

    assert code == 0
    assert calls == ["shutdown()"]


def test_the_engine_gets_the_shutdown_window_the_config_names_and_is_told_to_abort(
    tmp_path, world, monkeypatch, capsys
):
    """``--shutdown-timeout 42``: vLLM would drain at a shutdown, which for this engine means that the sweep runs
    on after a stop. EngineCore is built with 0, vLLM's abort mode, and the 42 seconds stay the time its
    processes get to exit."""
    world.config.shutdown_timeout = 42
    build, at_build = launcher._build_engine, []

    def build_and_note(vllm_config, decided):
        at_build.append(vllm_config.shutdown_timeout)
        return build(vllm_config, decided)

    monkeypatch.setattr(launcher, "_build_engine", build_and_note)

    code, _ = _main(tmp_path)

    assert code == 0
    assert at_build == [0]
    assert world.engine.shutdown_calls == [42.0]
    assert (
        "[vllmbench] --shutdown-timeout 42: the engine has no request to drain, so EngineCore is told to abort at "
        "a shutdown; its processes get 42 s to exit"
    ) in capsys.readouterr().err.splitlines()


def test_a_command_without_a_shutdown_timeout_says_nothing_about_it(tmp_path, world, capsys):
    code, _ = _main(tmp_path)

    assert code == 0
    assert world.config.shutdown_timeout == 0
    assert world.engine.shutdown_calls == [15.0]
    assert "--shutdown-timeout" not in capsys.readouterr().err


def test_a_stop_before_the_engine_config_exists_shuts_no_engine_down(tmp_path, world, capsys):
    """Refused before vLLM built a config: no engine, and nothing asks for a shutdown window."""
    code, _ = _main(tmp_path, "--benchmark-timeout", "0")

    assert code == 64
    assert world.engine is None
    assert "the engine shutdown failed" not in capsys.readouterr().err


def test_a_scheduler_that_refused_to_start_is_named_in_the_engine_build_failure(tmp_path, world, monkeypatch, capsys):
    """The scheduler of rank 1 failed when EngineCore built it and left its failed rank file; vLLM then says only
    that the engine did not start. The launcher's line and its failed artifact for rank 0 name what rank 1
    recorded."""
    world.config = _fake_vllm_config(data_parallel_size=2, is_moe=True)
    failed_rank = _fake_rank_payload(1, 2, status="failed")
    failed_rank["error"] = "gpu_timing_unavailable:gate:collect_stats"
    vllm_text = (
        "engine_failed: the engine build raised RuntimeError: Engine core initialization failed. See root cause "
        "above. Failed core proc(s): {}"
    )

    def build_that_fails(vllm_config, decided):
        benchmark_config = get_benchmark_config(vllm_config.additional_config)
        _, rank_paths, _ = artifact.benchmark_output_paths(benchmark_config, vllm_config)
        rank_paths[1].write_text(json.dumps(failed_rank))
        raise launcher._Failed(vllm_text)

    monkeypatch.setattr(launcher, "_build_engine", build_that_fails)

    code, output = _main(tmp_path)

    assert code == 65
    reason = f"{vllm_text}. Failed rank files: benchmark_dp1.json: gpu_timing_unavailable:gate:collect_stats"
    lines = capsys.readouterr().err.splitlines()
    assert f"[vllmbench] FAILED: {reason}" in lines
    written = json.loads(output.read_text())
    assert (written["producer"]["written_by"], written["error"]) == ("launcher", reason)
    # The scheduler's own file is kept as it is.
    assert json.loads((output.parent / "benchmark_dp1.json").read_text()) == failed_rank
    assert (
        f"[vllmbench] kept, not replaced by a failed artifact of the launcher: {output.parent / 'benchmark_dp1.json'}"
    ) in lines


def test_a_start_without_vllm_is_an_internal_error_with_a_failed_artifact(
    tmp_path, no_final_wait, own_signal_handlers, monkeypatch, capsys
):
    def no_vllm():
        raise ImportError("No module named 'vllm'")

    monkeypatch.setattr(launcher, "_vllm_version", no_vllm)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("VLLM_NO_USAGE_STATS", "VLLM_WORKER_MULTIPROC_METHOD", "PYTHONPATH"):
        monkeypatch.setenv(name, os.environ.get(name, ""))

    code, output = _main(tmp_path)

    assert code == 70
    assert json.loads(output.read_text())["error"] == "internal_error: ImportError: No module named 'vllm'"
    error = capsys.readouterr().err
    assert "Traceback (most recent call last)" in error
    assert "[vllmbench] FAILED: internal_error: ImportError: No module named 'vllm'" in error


# ---------------------------------------------------------------------------------------------------------------
# With vLLM
# ---------------------------------------------------------------------------------------------------------------


def _vllm() -> None:
    """Skip the calling test unless vLLM is installed; the name ``vllm`` being importable is not enough."""
    require_real_vllm()


def _cached_model_or_skip() -> None:
    """The config tests read the model config of ``MODEL`` from the local Hugging Face cache and never the hub."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if not (hub / f"models--{MODEL.replace('/', '--')}").is_dir():
        pytest.skip(f"{MODEL} is not in the local Hugging Face cache")


@pytest.fixture
def vllm_environment(monkeypatch):
    """What ``_prepare`` sets in ``os.environ`` is put back, and nothing is fetched from the hub."""
    _vllm()
    for name in ("VLLM_NO_USAGE_STATS", "VLLM_WORKER_MULTIPROC_METHOD", "PYTHONPATH"):
        if name in os.environ:
            monkeypatch.setenv(name, os.environ[name])
        else:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(sys, "path", list(sys.path))


def test_the_launchers_names_are_those_of_the_benchmarks_modules():
    _vllm()
    import vllmbench_points
    import vllmbench_scheduler
    import vllmbench_types
    import vllmbench_worker

    module, _, name = launcher.SCHEDULER_CLS.rpartition(".")
    assert (module, name) == ("vllmbench_scheduler", launcher.SCHEDULER_CLS_NAME)
    assert isinstance(getattr(vllmbench_scheduler, name), type)
    for path in (launcher.BENCHMARK_WORKER_EXTENSION, launcher.GC_WORKER_EXTENSION, launcher.RANDOM_KDA_WORKER):
        module, _, name = path.rpartition(".")
        assert module == "vllmbench_worker"
        assert isinstance(getattr(vllmbench_worker, name), type)
    assert issubclass(vllmbench_worker.FpmGcWorkerExtension, vllmbench_worker.FpmBenchmarkWorkerExtension)
    assert callable(vllmbench_worker.FpmBenchmarkWorkerExtension.fpm_engine_probe)
    # The scheduler compares the worker class of the config with its own constant.
    assert vllmbench_points.RANDOM_KDA_WORKER == launcher.RANDOM_KDA_WORKER
    assert tuple(vllmbench_points.BENCHMARK_MODES) == launcher.BENCHMARK_MODES
    assert tuple(vllmbench_types.TESTED_VERSIONS) == launcher.TESTED_VERSIONS
    assert vllmbench_types.PRODUCER_NAME == artifact.PRODUCER_NAME
    assert vllmbench_types.ENV_FPM_BENCHMARK_OUTPUT_PATH == launcher.ENV_OUTPUT_PATH
    assert vllmbench_types.ENV_FPM_BENCH_COLLECT_IMBALANCED == launcher.ENV_COLLECT_IMBALANCED_OVERRIDE
    assert vllmbench_types.benchmark_content_point_key is not artifact.benchmark_content_point_key
    point = {"point_type": "prefill", "batch_size": 2, "total_prefill_tokens": 64, "total_kv_read_tokens": 32}
    assert vllmbench_types.benchmark_content_point_key(point) == artifact.benchmark_content_point_key(point)


_RESOLVE_IN_A_SPAWNED_PROCESS = """
import multiprocessing
import os
import queue as queue_module
import sys
import time


def resolve(names, queue):
    from vllm.utils.import_utils import resolve_obj_by_qualname

    queue.put([resolve_obj_by_qualname(name).__name__ for name in names])


if __name__ == "__main__":
    sys.path.append(sys.argv[1])
    import vllmbench_launcher as launcher

    sys.path.remove(sys.argv[1])
    # The launcher's own step: from here on its directory is where a spawned process looks for modules.
    launcher._make_importable(os.environ)
    names = [
        # Further names of the command line, for a child that cannot resolve what it is given. They come first,
        # so that such a child fails before it imports the modules of the names that follow.
        *sys.argv[2:],
        launcher.SCHEDULER_CLS,
        launcher.BENCHMARK_WORKER_EXTENSION,
        launcher.GC_WORKER_EXTENSION,
        launcher.RANDOM_KDA_WORKER,
    ]
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    child = context.Process(target=resolve, args=(names, queue))
    child.start()
    deadline = time.monotonic() + 300
    resolved = None
    while resolved is None:
        try:
            resolved = queue.get(timeout=0.5)
        except queue_module.Empty:
            if child.exitcode is not None:
                # The child has ended. An answer it sent before is in the pipe by now; without one it could not
                # import or resolve, and its traceback is on the standard error it shares with this program.
                try:
                    resolved = queue.get(timeout=0.5)
                except queue_module.Empty:
                    sys.exit(f"the spawned process ended with status {child.exitcode} and resolved nothing")
            elif time.monotonic() > deadline:
                child.terminate()
                sys.exit("the spawned process resolved nothing within 300 seconds")
    print(resolved)
    child.join(60)
    sys.exit(child.exitcode)
"""


def test_a_spawned_process_resolves_the_benchmarks_classes_by_the_names_the_launcher_hands_vllm(tmp_path):
    """vLLM resolves the scheduler class in EngineCore and the worker classes in every worker process, with the
    function this child calls. The child is spawned by a program in another directory, so nothing but the
    launcher's ``_make_importable`` tells it where the benchmark's modules are. No engine is started."""
    _vllm()
    script = tmp_path / "program" / "resolve_in_a_spawned_process.py"
    script.parent.mkdir()
    script.write_text(_RESOLVE_IN_A_SPAWNED_PROCESS)
    environ = {name: value for name, value in os.environ.items() if name not in ("PYTHONPATH", "DYN_FPM_GC_POLICY")}

    done = subprocess.run(
        [sys.executable, str(script), str(RUNTIME)],
        cwd=tmp_path,
        env=environ,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == str(
        ["VllmBenchScheduler", "FpmBenchmarkWorkerExtension", "FpmGcWorkerExtension", "BenchmarkWorker"]
    )


def test_a_spawned_process_that_cannot_resolve_a_class_fails_the_program_at_once_with_its_traceback(tmp_path):
    """The program of the test above, with one more name that no module holds. The child ends without an
    answer; the program must end with it, not wait out the time it gives a child that still imports, and the
    child's traceback must be what the test shows. This guards the helper program of the two tests, which
    would otherwise sit out its 300 seconds when the test above fails; no runtime code is behind it."""
    _vllm()
    script = tmp_path / "program" / "resolve_in_a_spawned_process.py"
    script.parent.mkdir()
    script.write_text(_RESOLVE_IN_A_SPAWNED_PROCESS)
    environ = {name: value for name, value in os.environ.items() if name not in ("PYTHONPATH", "DYN_FPM_GC_POLICY")}

    started = time.monotonic()
    done = subprocess.run(
        [sys.executable, str(script), str(RUNTIME), "vllmbench_no_such_module.NoSuchClass"],
        cwd=tmp_path,
        env=environ,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert done.returncode == 1, done.stderr
    # Well inside the 300 seconds the program waits for a child that is still running.
    assert time.monotonic() - started < 240
    assert "ModuleNotFoundError: No module named 'vllmbench_no_such_module'" in done.stderr
    assert done.stderr.strip().splitlines()[-1] == "the spawned process ended with status 1 and resolved nothing"
    assert "VllmBenchScheduler" not in done.stdout


def test_every_field_of_the_schedulers_benchmark_config_comes_from_the_launcher():
    _vllm()
    import vllmbench_types

    config, _ = _apply(_options(), _fake_engine_args())
    fields = {field.name for field in dataclasses.fields(vllmbench_types.BenchmarkConfig)}

    # What the launcher sends beside them tells the launcher itself how to treat the workers.
    assert set(config) - fields == {"worker_extension_installed", "cudagraph_metrics_auto_enabled"}
    assert fields - set(config) == set()


def test_vllms_own_parser_takes_every_flag_the_launcher_leaves(vllm_environment):
    options = _options(
        "--model", MODEL, "--max-num-seqs", "8", "--gpu-memory-utilization", "0.5", "--no-enable-prefix-caching"
    )

    engine_args = launcher._parse_engine_args(options.vllm_argv)

    # Offline, vLLM replaces the model id by the path of its snapshot in the cache.
    assert engine_args.model == MODEL or MODEL.replace("/", "--") in engine_args.model
    assert engine_args.max_num_seqs == 8
    assert engine_args.gpu_memory_utilization == 0.5
    assert engine_args.enable_prefix_caching is False
    # The fields the launcher sets exist on vLLM's record, with the defaults the launcher expects.
    assert engine_args.scheduler_cls is None
    assert engine_args.worker_cls == "auto"
    assert not engine_args.worker_extension_cls
    assert engine_args.cudagraph_metrics is False
    assert engine_args.enable_logging_iteration_details is False
    # None is how the launcher knows that the command named no executor backend.
    assert engine_args.distributed_executor_backend is None


@pytest.mark.parametrize(
    ("flags", "parsed", "expected", "defaulted"),
    [
        pytest.param([], None, "mp", True, id="absent"),
        pytest.param(["--distributed-executor-backend", "mp"], "mp", "mp", False, id="mp"),
        pytest.param(["--distributed-executor-backend", "uni"], "uni", "uni", False, id="uni"),
        pytest.param(["--distributed-executor-backend=uni"], "uni", "uni", False, id="equals-spelling"),
        # Spellings vLLM's parser takes and a search of the command line for the flag would miss.
        pytest.param(["--distributed_executor_backend", "uni"], "uni", "uni", False, id="underscores"),
        pytest.param(["--distributed-executor", "uni"], "uni", "uni", False, id="abbreviated"),
    ],
)
def test_vllms_own_parser_takes_the_command_and_the_launcher_adds_mp_only_where_no_backend_was_named(
    vllm_environment, flags, parsed, expected, defaulted
):
    options = _options("--model", MODEL, "--max-num-seqs", "8", *flags)

    # The launcher hands vLLM the command as it was written: it adds no flag to it.
    assert options.vllm_argv == ["--model", MODEL, "--max-num-seqs", "8", *flags]
    engine_args = launcher._parse_engine_args(options.vllm_argv)
    assert engine_args.distributed_executor_backend == parsed

    _, facts = _apply(options, engine_args)

    assert engine_args.distributed_executor_backend == expected
    assert facts["engine"]["distributed_executor_backend"] == expected
    assert facts["engine"]["distributed_executor_backend_defaulted"] is defaulted


def test_the_in_process_backends_are_those_vllm_runs_with_its_in_process_executor(vllm_environment):
    from vllm.v1.executor.abstract import Executor
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    def executor_of(backend: str) -> type:
        return Executor.get_class(
            SimpleNamespace(parallel_config=SimpleNamespace(distributed_executor_backend=backend))
        )

    for backend in launcher.IN_PROCESS_EXECUTOR_BACKENDS:
        assert issubclass(executor_of(backend), UniProcExecutor)
    default = executor_of(launcher.DEFAULT_EXECUTOR_BACKEND)
    assert default is MultiprocExecutor and not issubclass(default, UniProcExecutor)


class _NoExecutor:
    """Not an executor of vLLM: ``Executor.get_class`` refuses it."""


def test_the_executor_class_decides_whether_the_worker_runs_inside_engine_core(vllm_environment):
    """vLLM takes a word or an executor class for the backend, a class also by its import path. What counts is
    the executor the engine will use, so the path of an in-process executor is one as its word is."""
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.executor.uniproc_executor import ExecutorWithExternalLauncher, UniProcExecutor

    class OwnInProcessExecutor(UniProcExecutor):
        pass

    def path(executor: type) -> str:
        return f"{executor.__module__}.{executor.__qualname__}"

    def in_engine_core(backend: object) -> bool:
        config = SimpleNamespace(parallel_config=SimpleNamespace(distributed_executor_backend=backend))
        return launcher._runs_worker_in_engine_core(config, launcher._backend_text(backend))

    for backend in ("uni", "external_launcher", UniProcExecutor, ExecutorWithExternalLauncher, OwnInProcessExecutor):
        assert in_engine_core(backend) is True, backend
    assert in_engine_core(path(UniProcExecutor)) is True
    assert in_engine_core(path(ExecutorWithExternalLauncher)) is True
    for backend in ("mp", MultiprocExecutor, path(MultiprocExecutor)):
        assert in_engine_core(backend) is False, backend
    # What vLLM cannot turn into an executor class: the word decides, and these are none of the two words.
    for backend in (None, _NoExecutor, f"{__name__}._NoExecutor", "no_such_module.NoSuchExecutor"):
        assert in_engine_core(backend) is False, backend


@pytest.mark.parametrize(
    ("flags", "backend", "defaulted", "warned"),
    [
        pytest.param([], "mp", True, False, id="absent"),
        pytest.param(["--distributed-executor-backend", "mp"], "mp", False, False, id="mp"),
        pytest.param(["--distributed-executor-backend", "uni"], "uni", False, True, id="uni"),
        pytest.param(["--distributed-executor-backend=uni"], "uni", False, True, id="equals-spelling"),
        pytest.param(
            ["--distributed-executor-backend", "vllm.v1.executor.uniproc_executor.UniProcExecutor"],
            "vllm.v1.executor.uniproc_executor.UniProcExecutor",
            False,
            True,
            id="path-of-the-in-process-executor",
        ),
        pytest.param(
            ["--distributed-executor-backend", "vllm.v1.executor.multiproc_executor.MultiprocExecutor"],
            "vllm.v1.executor.multiproc_executor.MultiprocExecutor",
            False,
            False,
            id="path-of-the-multiprocess-executor",
        ),
    ],
)
def test_vllm_builds_the_engine_config_with_the_executor_backend_the_launcher_records(
    vllm_environment, tmp_path, capsys, flags, backend, defaulted, warned
):
    """``_prepare`` against the installed vLLM, on the host clock so that no CUDA device is needed."""
    _cached_model_or_skip()

    run, _, _ = _prepared(tmp_path, "--benchmark-timing-source", "host", *flags, mode="decode")

    assert launcher._backend_text(run.vllm_config.parallel_config.distributed_executor_backend) == backend
    assert run.facts["engine"]["distributed_executor_backend"] == backend
    assert run.facts["engine"]["distributed_executor_backend_defaulted"] is defaulted
    json.dumps(run.facts)
    warnings = [line for line in capsys.readouterr().err.splitlines() if "[vllmbench] WARNING" in line]
    assert len(warnings) == (1 if warned else 0)
    if warned:
        assert f"--distributed-executor-backend {backend} runs the model worker inside EngineCore" in warnings[0]


def test_the_settings_of_the_benchmark_are_in_none_of_vllms_cache_keys(vllm_environment, tmp_path):
    """Two runs that differ in the benchmark alone, and an engine without a benchmark, share the compiled model."""
    _cached_model_or_skip()
    import pickle

    from vllm.config.utils import hash_config, replace

    points = tmp_path / "points.json"
    points.write_text(
        json.dumps({"schema_version": 1, "prefill": [], "decode": [{"batch_size": 1, "total_kv_read_tokens": 8}]})
    )
    runs = [
        _prepared(tmp_path / name, "--benchmark-timing-source", "host", *flags, mode=mode)[0].vllm_config
        for name, mode, flags in (
            ("one", "decode", ()),
            ("two", "prefill", ("--benchmark-warmup-iterations", "2", "--benchmark-timeout", "77")),
            ("three", "decode", ("--benchmark-points-file", str(points))),
        )
    ]
    configs = [get_benchmark_config(config.additional_config) for config in runs]
    assert [config["mode"] for config in configs] == ["decode", "prefill", "decode"]
    assert len({config["output_path"] for config in configs}) == 3 and "points" in configs[2]

    keys = {hash_config(config) for config in runs}
    # vLLM builds the key of its FlashInfer autotune cache from a copy that ``replace`` made.
    autotune = {hash_config(replace(config, cache_config=config.cache_config)) for config in runs}
    without = pickle.loads(pickle.dumps(runs[0]))
    assert get_benchmark_config(without.additional_config) == configs[0]
    without.additional_config = {}
    assert keys == autotune == {hash_config(without)}


def test_a_run_whose_gpus_the_command_picks_keeps_a_compiled_model_of_its_own(vllm_environment, tmp_path, monkeypatch):
    """vLLM compiles the index of the GPU into the cached model and has the GPUs of --device-ids in no key."""
    _cached_model_or_skip()
    from vllm.config.utils import hash_config

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def key(name, *flags):
        config = _prepared(tmp_path / name, "--benchmark-timing-source", "host", *flags, mode="decode")[0].vllm_config
        assert config.parallel_config.assigned_physical_gpu_ids == ([int(flags[1])] if flags else None)
        return hash_config(config)

    assert key("one") == key("two")
    assert len({key("one"), key("three", "--device-ids", "0"), key("four", "--device-ids", "1")}) == 3


@pytest.mark.parametrize(
    ("backend", "device_ids", "own"),
    [("mp", None, False), ("uni", None, False), ("mp", [1], True), ("ray", None, True)],
)
def test_the_output_path_is_an_entry_only_where_the_gpu_is_not_the_default(tmp_path, world, backend, device_ids, own):
    world.config.parallel_config.distributed_executor_backend = backend
    world.config.parallel_config.assigned_physical_gpu_ids = device_ids

    code, output = _main(tmp_path)

    assert code == 0
    assert world.config.additional_config == ({"benchmark_output_path": str(output)} if own else {})


@pytest.mark.parametrize(("given", "switched_off"), [(None, False), ("0", False), ("1", True)])
def test_the_kv_cache_size_of_an_earlier_launch_is_not_taken(tmp_path, world, monkeypatch, capsys, given, switched_off):
    """vLLM's startup plan would hand one launch the KV cache size that another one measured."""
    if given is None:
        monkeypatch.delenv(launcher.ENV_STARTUP_PLAN, raising=False)
    else:
        monkeypatch.setenv(launcher.ENV_STARTUP_PLAN, given)

    code, _output = _main(tmp_path)

    assert code == 0
    assert os.environ.get(launcher.ENV_STARTUP_PLAN) == ("0" if switched_off else given)
    assert (f"{launcher.ENV_STARTUP_PLAN} is switched off" in capsys.readouterr().err) is switched_off


@pytest.mark.parametrize(
    ("flags", "window", "said"),
    [
        pytest.param([], None, False, id="absent"),
        pytest.param(["--shutdown-timeout", "25"], 25.0, True, id="25-seconds"),
    ],
)
def test_vllms_engine_config_is_built_to_abort_at_a_shutdown(vllm_environment, tmp_path, capsys, flags, window, said):
    """``--shutdown-timeout`` is vLLM's flag and reaches its config. The config EngineCore gets says 0, the value
    with which ``EngineCoreProc._handle_shutdown`` aborts, and the command's seconds are kept for the shutdown."""
    _cached_model_or_skip()
    from vllm.v1.engine.utils import get_engine_process_shutdown_timeout

    run, _, _ = _prepared(tmp_path, "--benchmark-timing-source", "host", *flags, mode="decode")

    assert run.vllm_config.shutdown_timeout == 0
    assert run.shutdown_window == (window if window is not None else launcher._engine_shutdown_timeout(run.vllm_config))
    assert run.shutdown_window > 0
    # What vLLM's client makes of the two when the launcher shuts the engine down: the window is kept.
    assert get_engine_process_shutdown_timeout(run.vllm_config.shutdown_timeout, run.shutdown_window) >= (
        run.shutdown_window
    )
    assert ("--shutdown-timeout" in capsys.readouterr().err) is said


def test_no_launcher_flag_is_a_flag_of_vllms_parser(vllm_environment):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser(add_help=False)
    AsyncEngineArgs.add_cli_args(parser, async_args_only=False)
    theirs = {option for action in parser._actions for option in action.option_strings}
    ours = {option for action in launcher._build_parser()._actions for option in action.option_strings}

    assert not (ours - {"-h", "--help"}) & theirs


def test_a_flag_vllm_does_not_know_is_a_rejection_not_an_exit(vllm_environment, capsys):
    with pytest.raises(launcher._Failed) as raised:
        launcher._parse_engine_args(["--model", MODEL, "--no-such-flag-of-vllm"])

    assert raised.value.reason == "rejected: vLLM's argument parser exited with status 2; its message is on stderr"
    assert "--no-such-flag-of-vllm" in capsys.readouterr().err


def _prepared(tmp_path, *flags: str, mode: str = "agg"):
    options = launcher._read_options(
        [
            "--benchmark-mode",
            mode,
            "--benchmark-output-path",
            str(tmp_path / "benchmark.json"),
            "--model",
            MODEL,
            "--max-num-seqs",
            "8",
            *flags,
        ],
        {},
    )
    run = launcher._Run(options=options, run_id="r" * 32, started_at="t", started_monotonic=time.monotonic())
    benchmark_config, decided = launcher._prepare(run, os.environ)
    return run, benchmark_config, decided


@pytest.mark.parametrize(
    ("requested", "enabled", "reason"),
    [("auto", True, None), ("cuda-event", True, None), ("host", False, "disabled_by_flag")],
)
def test_vllm_builds_the_engine_config_the_benchmark_needs(vllm_environment, tmp_path, requested, enabled, reason):
    """The whole of ``_prepare`` against the installed vLLM, up to but not including the engine start."""
    import vllm

    if launcher.release_numbers(vllm.__version__) < launcher.MIN_GPU_TIMING_VERSION:
        pytest.skip("the installed vLLM has no GPU iteration timing")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("vLLM's timing gate needs a CUDA device")
    _cached_model_or_skip()

    run, benchmark_config, decided = _prepared(tmp_path, "--benchmark-timing-source", requested)

    config = run.vllm_config
    assert (decided.requested, decided.enabled, decided.reason, decided.failure) == (requested, enabled, reason, None)
    assert get_benchmark_config(config.additional_config) is benchmark_config
    assert benchmark_config["timing_source"] == requested
    assert config.scheduler_config.scheduler_cls == launcher.SCHEDULER_CLS
    assert config.parallel_config.worker_extension_cls == launcher.BENCHMARK_WORKER_EXTENSION
    assert config.observability_config.cudagraph_metrics is True
    assert config.observability_config.enable_logging_iteration_details is enabled
    assert config.gpu_iteration_timing is enabled
    # vLLM resolves the scheduler class in EngineCore only: building the config imported no scheduler.
    assert (run.dp_ranks, run.dp_size) == ([0], 1)
    assert run.rank_paths == [tmp_path / "benchmark.json"]
    assert run.merged_path == tmp_path / "benchmark_merged.json"
    assert run.facts["timing"] == {"requested": requested, "enabled": enabled, "reason": reason}
    assert run.facts["vllm_version"] == vllm.__version__
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    json.dumps(run.facts)
    json.dumps(benchmark_config)

    kwargs = launcher._engine_kwargs(config, decided)
    assert kwargs["vllm_config"] is config
    assert str(kwargs["usage_context"]) == "OPENAI_API_SERVER"
    assert kwargs["enable_log_requests"] is False
    assert kwargs["disable_log_stats"] is enabled
    assert len(kwargs["stat_loggers"]) == (1 if enabled else 0)


def test_the_usage_context_of_vllm_serve_decides_the_default_batch_limits(vllm_environment, tmp_path):
    _cached_model_or_skip()
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.usage.usage_lib import UsageContext

    options = launcher._read_options(["--benchmark-mode", "agg", "--model", MODEL], {})
    ours = launcher._create_engine_config(launcher._parse_engine_args(options.vllm_argv))
    serve = AsyncEngineArgs(model=MODEL).create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)

    assert ours.scheduler_config.max_num_seqs == serve.scheduler_config.max_num_seqs
    assert ours.scheduler_config.max_num_batched_tokens == serve.scheduler_config.max_num_batched_tokens


def test_vllm_refuses_data_parallelism_on_the_dense_model_through_the_launcher(vllm_environment, tmp_path):
    """The command names no executor backend, so the launcher builds the config with ``mp``. vLLM then does not
    choose a backend itself, which is where it counts the visible CUDA devices and refuses a node that has
    fewer than the engine needs (config/parallel.py ``ParallelConfig.__post_init__``): the launcher's own
    refusal is reached on a machine with any number of visible devices, none included."""
    _cached_model_or_skip()

    with pytest.raises(launcher._Failed) as raised:
        _prepared(tmp_path, "--data-parallel-size", "2")

    assert raised.value.reason.startswith(
        "rejected: --benchmark-mode cannot be combined with --data-parallel-size 2 on a dense (non-MoE) model."
    )
    assert list(tmp_path.iterdir()) == []


def test_vllm_counts_the_devices_only_for_a_backend_it_chooses_itself(vllm_environment):
    """What the test above rests on, on the engine arguments alone: with no backend named and data-parallel ranks,
    vLLM refuses a CUDA node that shows no device, and with ``mp`` named it builds the config."""
    _cached_model_or_skip()
    from vllm.platforms import current_platform

    engine_args = launcher._parse_engine_args(["--model", MODEL, "--max-num-seqs", "8", "--data-parallel-size", "2"])
    engine_args.distributed_executor_backend = "mp"
    assert launcher._create_engine_config(engine_args).parallel_config.distributed_executor_backend == "mp"

    if not (current_platform.is_cuda() and current_platform.device_count() < 1):
        pytest.skip("this machine shows vLLM a CUDA device, so vLLM does not refuse the backend it chooses")
    engine_args = launcher._parse_engine_args(["--model", MODEL, "--max-num-seqs", "8", "--data-parallel-size", "2"])
    with pytest.raises(launcher._Failed, match="is larger than the number of available GPUs"):
        launcher._create_engine_config(engine_args)


def test_a_model_vllm_cannot_find_is_a_rejection(vllm_environment, tmp_path):
    options = launcher._read_options(
        [
            "--benchmark-mode",
            "agg",
            "--model",
            str(tmp_path / "no-such-model"),
            "--benchmark-output-path",
            str(tmp_path / "b.json"),
        ],
        {},
    )
    run = launcher._Run(options=options, run_id="r" * 32, started_at="t", started_monotonic=time.monotonic())

    with pytest.raises(launcher._Failed) as raised:
        launcher._prepare(run, os.environ)

    # vLLM looks for the model while it parses its arguments when it is offline, and when it builds its config
    # otherwise.
    assert raised.value.reason.startswith("rejected: vLLM raised ")
    assert (
        "while parsing its arguments" in raised.value.reason
        or "while building its engine config" in raised.value.reason
    )
    assert "\n" not in raised.value.reason


@pytest.mark.parametrize("enabled", [True, False])
def test_the_stat_loggers_vllm_makes_for_the_launchers_engine_arguments(
    vllm_environment, tmp_path, monkeypatch, enabled
):
    """vLLM's own ``AsyncLLM.__init__`` runs with the launcher's arguments, with a FAKE in the place of the one
    call that starts EngineCore. It shows what the engine would be told and which stat loggers the launcher's
    process would hold; no engine and no model worker is started."""
    import vllm

    if launcher.release_numbers(vllm.__version__) < launcher.MIN_GPU_TIMING_VERSION:
        pytest.skip("written against the stat logger manager of vLLM 0.35.0")
    _cached_model_or_skip()
    from vllm.v1.engine import async_llm
    from vllm.v1.metrics.loggers import LoggingStatLogger, PerEngineStatLoggerAdapter

    run, _, decided = _prepared(tmp_path, "--benchmark-timing-source", "auto" if enabled else "host")
    if decided.enabled is not enabled:
        pytest.skip("vLLM's timing gate is off on this machine")
    started = {}

    def fake_engine_core_client(**kwargs):
        started.update(kwargs)
        return SimpleNamespace(
            engine_ranks_managed=[0], shutdown=lambda timeout=None: None, resources=SimpleNamespace(engine_dead=False)
        )

    monkeypatch.setattr(async_llm.EngineCoreClient, "make_async_mp_client", staticmethod(fake_engine_core_client))

    engine = async_llm.AsyncLLM.from_vllm_config(**launcher._engine_kwargs(run.vllm_config, decided))
    try:
        # The scheduler collects stats on both clocks, as it does under Dynamo's worker.
        assert started["collect_stats"] is True
        assert started["vllm_config"] is run.vllm_config
        loggers = engine.logger_manager.stat_loggers
        per_engine = [logger for logger in loggers if isinstance(logger, PerEngineStatLoggerAdapter)]
        logging_loggers = [
            inner
            for logger in per_engine
            for inner in logger.per_engine_stat_loggers.values()
            if isinstance(inner, LoggingStatLogger)
        ]
        quiet = [
            inner
            for logger in per_engine
            for inner in logger.per_engine_stat_loggers.values()
            if type(inner).__name__ == "QuietStatLogger"
        ]
        # With iteration details vLLM's logging stat logger would print one INFO line per iteration record.
        assert (len(logging_loggers), len(quiet)) == ((0, 1) if enabled else (1, 0))
        record = SimpleNamespace(iteration_records=[object()])
        for inner in quiet:
            inner.record(record, None, mm_cache_stats=None, engine_idx=0)
            inner.log_engine_initialized()
            inner.log()
    finally:
        engine.shutdown()
