# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AgentX E2E eval records: one record per metric, per-case rows, host costs, official counts and validation."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# The Pages job installs no AISim package; these tests need its data layer.
pq = pytest.importorskip("pyarrow.parquet")
writer = pytest.importorskip("scripts.fpm_accuracy.write_e2e_eval_records")
eval_data = pytest.importorskip("aisim_core.data.eval")
systems = pytest.importorskip("aisim_core.data.systems")
agentx_convert = pytest.importorskip("aisim_core.data.agentx_convert")
from scripts.e2e_accuracy.agentx_contract import score
from scripts.e2e_accuracy.agentx_metrics import request_metrics
from scripts.e2e_accuracy.run_agentx_accuracy import normalize_native

REPO = Path(__file__).resolve().parents[2]
SHA = "ab" * 20
OP_PIN = json.dumps({"repo_id": "example/op-data", "revision": SHA}).encode()
HOST_PIN = json.dumps({"repo_id": "example/host-cost", "revision": "cd" * 20}).encode()
SPEC = systems.PACKAGED_SYSTEMS_DIR / "b300_sxm.yaml"
NAMESPACE = "trace:0000000000000001:request:outer"


def key(n):
    return f"{NAMESPACE}:{n}"


def silicon_row(n, ttft, tpot, out, *, phase="profile", status="completed", cached=None):
    return {
        "key": key(n),
        "identity_valid": True,
        "phase": phase,
        "status": status,
        "failure_reason": None if status == "completed" else "measurement_failed",
        "start_ms": 1000.0 * n,
        "end_ms": 1000.0 * n + 900.0,
        "input_length": 1000 + n,
        "output_length": out,
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "e2e_ms": 900.0,
        "cached_tokens": cached,
    }


# Silicon: one preparation request, then the official cohort of seven profile requests.
SILICON = [
    silicon_row(0, 90.0, 9.0, 10, phase="preparation"),
    silicon_row(1, 200.0, 10.0, 11, cached=64),
    silicon_row(2, 400.0, 20.0, 21),
    silicon_row(3, 300.0, None, 1),  # one output token: no TPOT
    silicon_row(4, 100.0, 0.5, 5),  # burst delivery: TPOT under 1 ms
    silicon_row(5, None, None, 0, status="failed"),
    silicon_row(6, 150.0, 8.0, 9),  # the replay has no such request
    silicon_row(7, 250.0, 12.0, 7),  # the replay generated another output length
]
# Replay: (request, TTFT, ITL, output length).
REPLAY = [(0, 95.0, 9.5, 10), (1, 220.0, 11.0, 11), (2, 380.0, 21.0, 21), (3, 330.0, None, 1), (4, 110.0, 0.0, 5)]
REPLAY += [(7, 260.0, 13.0, 8)]


def bundle(root, lanes=4, *, rows=SILICON, measured=7, speculation=None, g2="disabled", acceptance=None):
    path = root / f"bundle-l{lanes}"
    path.mkdir(parents=True)
    manifest = {
        "schema": agentx_convert.BUNDLE_SCHEMA,
        "id": f"synthetic-l{lanes}",
        "category": "agentx",
        "model": "example-org/example-model",
        "hardware": "B300",
        "backend": "sglang",
        "measured_backend_version": "0.5.0",
        "precision": "FP8",
        "tensor_parallel": 2,
        "lanes": lanes,
        "corpus_id": "synthetic-corpus",
        "measured_requests": measured,
        "boundary": "successful_profile_span",
    }
    configuration = {
        "identity": {},
        "evidence_gaps": [],
        "implementation_identity": {"image_sha256": "a" * 64, "framework_commit": "b" * 40},
        "effective": [],
    }
    silicon = {}
    if acceptance is not None:
        silicon = {
            "metric_definitions": {"acceptance": {"kind": "gauge", "unit": "tokens/forward"}},
            "phases": {
                "profile": {
                    "duration_s": 100.0,
                    "series": {"acceptance": [{"start": 0.0, "end": 100.0, "value": acceptance, "coverage": 1.0}]},
                }
            },
        }
    workload = {
        "variant": {"lanes": lanes},
        "silicon_reference": {
            "reference": [
                {"key": row["key"], "conversation_id": "conversation-0", "source_outer_idx": i}
                for i, row in enumerate(rows)
            ],
            "silicon": silicon,
        },
    }
    spec = speculation or {"state": "disabled", "parameters": []}
    features = {
        "features": [
            {"id": "speculation", **spec},
            {"id": "cache.g2", "state": g2, "parameters": []},
            {"id": "cache.g3", "state": "disabled", "parameters": []},
        ]
    }
    for name, value in (
        ("manifest.json", manifest),
        ("configuration.json", configuration),
        ("workload.json", workload),
        ("observations.json", rows),
        ("features.json", features),
    ):
        (path / name).write_text(json.dumps(value))
    return path


def replay(root, lanes=4, *, rows=REPLAY, timing=None, engine=None, deployment=None, outcome=None, native=None):
    path = root / f"replay-l{lanes}"
    path.mkdir(parents=True)
    requests = [
        {
            "request_id": key(n),
            "phase": "profile",
            "terminal_status": "completed",
            "arrival_time_ms": 1000.0 * n,
            "first_admit_ms": 1000.0 * n + 5.0,
            "terminal_time_ms": 1000.0 * n + 900.0,
            "input_length": 1000 + n,
            "output_length": out,
            "ttft_ms": ttft,
            "itl_ms": itl,
            "first_admission_reused_input_tokens": 32 * n,
        }
        for n, ttft, itl, out in rows
    ]
    config = {
        "engine": {
            "mode": "aggregated",
            "backend": "sglang",
            "hardware": "b300_sxm",
            "workers": {"aggregated": {"parallelism": {"tensor": 2}}},
            **(engine or {}),
        },
        "traffic": {
            "source": {"type": "trace", "paths": [str(root / "gone" / "traces.jsonl")]},
            "load": {"agentic_lanes": lanes},
        },
    }
    compiled = {
        "backend_deployment": {
            "tokenization": None,
            "extra_cpu_overhead": None,
            "detokenization": None,
            "agg_engine_args": {
                "timing_model": {
                    "type": "external",
                    "provider": "aic",
                    "config": {
                        "estimation_mode": "op_level",
                        "fallback_policy": "deny",
                        "database_mode": "SILICON",
                        "backend_version": "0.5.0",
                        "system": "b300_sxm",
                        "tp": 2,
                        "nextn": 0,
                        "speculation": None,
                        **(timing or {}),
                    },
                }
            },
            **(deployment or {}),
        }
    }
    files = {
        "native.json": native or {"telemetry": {"completion_status": "completed", "requests": requests}},
        "compiled-replay.json": compiled,
        "config.json": config,
        "outcome.json": {"outcome": "completed", "reason": None, "wall_seconds": 12.5, **(outcome or {})},
    }
    for name, value in files.items():
        (path / name).write_text(json.dumps(value))
    return path


def build(tmp_path, points=None, **kwargs):
    """``[(record, sidecars)]`` from ``points`` (``[(bundle, replay)]``, default one ``l4`` point)."""
    points = points or [(bundle(tmp_path), replay(tmp_path))]
    configuration, silicon = writer.load_silicon([b for b, _ in points])
    replays = {p["label"]: writer.load_replay(r) for p, (_, r) in zip(silicon, points, strict=True)}
    options = {
        "code_version": SHA,
        "op_latency_pin_bytes": OP_PIN,
        "spec": writer.read_system_spec(SPEC),
        "evaluator_revision": SHA,
        "producer_name": "test-producer",
        "created_at": "2026-12-01T00:00:00Z",
        **kwargs,
    }
    return writer.build_records(silicon, replays, configuration, **options)


def by_metric(records):
    return {assumption(record, "metric").value: (record, sidecars) for record, sidecars in records}


def assumption(record, name):
    (found,) = [a for a in record.assumptions if a.name == name]
    return found


def tables(record, sidecars):
    truth = pq.read_table(pa_buffer(sidecars[record.truth.artifacts[0].path])).to_pylist()
    cases = pq.read_table(pa_buffer(sidecars[record.findings[0].path])).to_pylist()
    return truth, cases


def pa_buffer(data):
    import pyarrow as pa

    return pa.BufferReader(data)


def command(tmp_path, points, root, *extra):
    args = ["--code-version", SHA, "--evaluator-revision", SHA, "--producer-name", "test-producer"]
    pin = tmp_path / "op_latency_pin.json"
    pin.write_bytes(OP_PIN)
    args += ["--op-latency-pin", str(pin), "--system-spec", str(SPEC), "--root", str(root)]
    for silicon, predicted in points:
        args += ["--point", str(silicon), str(predicted)]
    return [*args, *extra]


def test_one_record_per_metric_for_one_cell(tmp_path):
    records = by_metric(build(tmp_path))
    assert set(records) == {"ttft_ms", "tpot_ms"}
    (ttft, _), (tpot, _) = records["ttft_ms"], records["tpot_ms"]
    assert ttft.truth.identity == tpot.truth.identity and ttft.prediction == tpot.prediction
    assert (ttft.truth.layer, ttft.prediction.code_path, ttft.tier, ttft.status) == (
        "e2e",
        "engine_replay",
        "submitted",
        "complete",
    )
    identity = ttft.truth.identity
    assert (identity.hardware, identity.framework) == ("b300_sxm", "sglang")
    assert identity.model == "example-org/example-model"
    assert identity.parallelism == {"aggregated": {"tp": 2}} and identity.offload_mode == "off"
    assert identity.precision == {"weights": "fp8"}
    assert assumption(ttft, "timing_boundary").value == "client"
    assert assumption(ttft, "implementation").value == {"image_sha256": "a" * 64, "framework_commit": "b" * 40}
    assert ttft.prediction.data_pins["op"] == hashlib.sha256(OP_PIN).hexdigest()
    assert set(ttft.prediction.data_pins) == {"op", "replay_config"}
    assert ttft.gpu_time.authority == "unknown" and ttft.simulation_cost.wall_seconds == 12.5


def test_cases_are_requests_with_their_predictions_and_inputs(tmp_path):
    (record, sidecars) = by_metric(build(tmp_path))["ttft_ms"]
    truth, cases = tables(record, sidecars)
    ids = [f"l4:{key(n)}" for n in (1, 2, 3, 4, 6, 7)]
    assert [row["case_id"] for row in truth] == ids == [row["case_id"] for row in cases]
    assert list(cases[0]) == list(writer.PER_CASE_COLUMNS)
    assert json.loads(truth[0]["inputs_json"]) == {
        "point": "l4",
        "request_id": key(1),
        "conversation_id": "conversation-0",
        "turn_index": 1,
        "input_tokens": 1001,
        "output_tokens": 11,
        "cached_tokens": 64,
        "queue_ms": None,
    }
    assert [row["truth_value"] for row in truth] == [200.0, 400.0, 300.0, 100.0, 150.0, 250.0]
    assert [row["predicted"] for row in cases] == [220.0, 380.0, 330.0, 110.0, None, None]
    assert cases[0]["predicted_cached_tokens"] == 32 and cases[0]["predicted_queue_ms"] == 5.0
    assert {e.case_id: e.reason for e in record.results.exclusions} == {
        f"l4:{key(6)}": "prediction_error:missing_prediction",
        f"l4:{key(7)}": "prediction_error:output_length_mismatch",
    }
    assert (record.results.n_total, record.results.n_scored) == (6, 4)


def test_tpot_keeps_burst_delivery_in_truth_and_counts_what_has_no_truth(tmp_path):
    (record, sidecars) = by_metric(build(tmp_path))["tpot_ms"]
    truth, cases = tables(record, sidecars)
    assert [row["case_id"].rsplit(":", 1)[1] for row in truth] == ["1", "2", "4", "6", "7"]
    assert [row["predicted"] for row in cases] == [11.0, 21.0, 0.0, None, None]  # a zero replay ITL is kept
    assert assumption(record, "truth_drops").value == {
        "measurement_failed": 1,
        "preparation": 1,
        "silicon_tpot_ms_unavailable": 1,
    }


def test_official_counts_every_profile_request_and_drops_none_silently(tmp_path):
    for record, _ in build(tmp_path):
        drops = assumption(record, "truth_drops").value
        official = sum(p["official_requests"] for p in assumption(record, "silicon_points").value.values())
        assert official == 7
        assert record.results.n_total + sum(n for reason, n in drops.items() if reason != "preparation") == official
        # a request the replay lacks is an exclusion with a reason, not a dropped case
        assert f"l4:{key(6)}" in {e.case_id for e in record.results.exclusions}
    with pytest.raises(ValueError, match="official count"):
        build(tmp_path / "short", [(bundle(tmp_path / "short", measured=6), replay(tmp_path / "short"))])


def test_the_agentx_metrics_are_the_scorers_own(tmp_path):
    point = bundle(tmp_path)
    records = by_metric(build(tmp_path, [(point, replay(tmp_path))]))
    observations = json.loads((point / "observations.json").read_text())
    native = json.loads((tmp_path / "replay-l4" / "native.json").read_text())
    scores = score(observations, normalize_native(native, observations, "agentx"), "successful_profile_span")
    expected = request_metrics(scores["pairs"])
    for metric, (record, _) in records.items():
        coverage = record.results.replay_coverage["points"]["l4"]
        assert coverage["agentx_metrics"] == expected[metric] and coverage["requests"] == scores["coverage"]
    assert records["tpot_ms"][0].results.replay_coverage["points"]["l4"]["agentx_metrics"]["excluded"] == 1


def test_points_of_one_cell_share_the_records_and_keep_their_lane_labels(tmp_path):
    rows = SILICON[:3]
    points = [
        (bundle(tmp_path), replay(tmp_path)),
        (bundle(tmp_path, 8, rows=rows, measured=2), replay(tmp_path, 8, rows=REPLAY[:3])),
    ]
    record, sidecars = by_metric(build(tmp_path, points))["ttft_ms"]
    truth, _ = tables(record, sidecars)
    assert {row["case_id"].split(":", 1)[0] for row in truth} == {"l4", "l8"}
    assert set(record.results.replay_coverage["points"]) == {"l4", "l8"}
    assert assumption(record, "silicon_points").value["l8"]["benchmark_id"] == "synthetic-l8"
    with pytest.raises(ValueError, match="ran 4 lanes"):
        build(tmp_path / "swap", [(bundle(tmp_path / "swap", 8, rows=rows, measured=2), replay(tmp_path / "swap"))])


def test_no_host_cost_is_stated_as_none(tmp_path):
    record, _ = by_metric(build(tmp_path))["ttft_ms"]
    values = {name: assumption(record, name) for name in ("host_cost_path", "host_cost_source", "serving_cpu")}
    assert {name: a.value for name, a in values.items()} == {
        "host_cost_path": "none",
        "host_cost_source": "none",
        "serving_cpu": None,
    }
    for stage in ("tokenization", "extra_cpu_overhead", "detokenization"):
        stated = assumption(record, f"engine.{stage}")
        assert (stated.value, stated.status, stated.kind) == (None, "estimated", "calibration")


def test_measured_host_costs_name_their_data_and_the_serving_cpu(tmp_path):
    priced = {
        "tokenization": {"workers": 4, "base_ms": 1.5, "per_input_token_ms": 0.002},
        "extra_cpu_overhead": {"base_ms": 3.0, "per_input_token_ms": 0.0004},
    }
    used = {"serving_host_cpu": "Example CPU 9000", "from_lookup": ["tokenization", "extra_cpu_overhead"]}
    point = [(bundle(tmp_path), replay(tmp_path, deployment=priced, outcome={"host_cost": used}))]
    with pytest.raises(ValueError, match="--host-cost-pin"):
        build(tmp_path, point)
    record, _ = by_metric(build(tmp_path, point, host_cost_pin_bytes=HOST_PIN))["ttft_ms"]
    tokenization = assumption(record, "engine.tokenization")
    assert (tokenization.value, tokenization.status) == (
        {"workers": 4, "base_ms": 1.5, "per_input_token_us": 2.0},
        "verified",
    )
    assert assumption(record, "engine.extra_cpu_overhead").value == {"base_ms": 3.0, "per_input_token_us": 0.4}
    assert assumption(record, "host_cost_path").value == "engine"
    assert assumption(record, "host_cost_source").value == f"example/host-cost@{'cd' * 20}"
    assert assumption(record, "serving_cpu").value == "Example CPU 9000"
    assert record.prediction.data_pins["host_cost"] == hashlib.sha256(HOST_PIN).hexdigest()


def test_hand_entered_host_costs_are_estimated_and_change_the_replay_pin(tmp_path):
    plain, _ = by_metric(build(tmp_path / "plain"))["ttft_ms"]
    engine = {"extra_cpu_overhead": {"base_ms": 2.0, "per_input_token_us": 0.0}}
    priced = {"extra_cpu_overhead": {"base_ms": 2.0, "per_input_token_ms": 0.0}}
    point = [(bundle(tmp_path), replay(tmp_path, engine=engine, deployment=priced))]
    record, _ = by_metric(build(tmp_path, point))["ttft_ms"]
    stated = assumption(record, "engine.extra_cpu_overhead")
    assert (stated.value, stated.status) == ({"base_ms": 2.0, "per_input_token_us": 0.0}, "estimated")
    assert assumption(record, "host_cost_source").value == "hand-entered"
    assert "host_cost" not in record.prediction.data_pins
    assert record.prediction.data_pins["replay_config"] != plain.prediction.data_pins["replay_config"]


def test_a_static_estimate_or_another_estimator_is_not_an_engine_replay(tmp_path):
    estimate = tmp_path / "estimate"
    estimate.mkdir()
    (estimate / "estimate.json").write_text(json.dumps({"ttft": 120.0, "tpot": 8.0, "mode": "cli_estimate"}))
    with pytest.raises(ValueError, match="not an engine replay result"):
        writer.load_replay(estimate)
    summary = replay(tmp_path / "summary", native={"latency": {"ttft": {"mean_ms": 120.0}}})
    with pytest.raises(ValueError, match="per-request rows"):
        writer.load_replay(summary)
    learned = replay(tmp_path / "learned", timing={"estimation_mode": "fpm_learned"})
    with pytest.raises(ValueError, match="not the op-level model"):
        writer.load_replay(learned)
    fallback = replay(tmp_path / "fallback", timing={"fallback_policy": "allow"})
    with pytest.raises(ValueError, match="fallback"):
        writer.load_replay(fallback)
    failed = replay(tmp_path / "failed", outcome={"outcome": "failed", "reason": "replay_timeout"})
    with pytest.raises(ValueError, match="did not complete"):
        writer.load_replay(failed)


def test_the_replay_must_run_the_silicon_deployment(tmp_path):
    with pytest.raises(ValueError, match="tp 2"):
        build(tmp_path, [(bundle(tmp_path), replay(tmp_path, timing={"tp": 4}))])
    with pytest.raises(ValueError, match="b300_sxm"):
        build(tmp_path / "h", [(bundle(tmp_path / "h"), replay(tmp_path / "h", timing={"system": "h200_sxm"}))])


def test_a_speculating_cell_names_its_depth_and_records_accept_lengths(tmp_path):
    speculation = {
        "state": "enabled",
        "parameters": [
            {"name": "method", "value": "mtp"},
            {"name": "algorithm", "value": "NEXTN"},
            {"name": "draft_length", "value": 3},
        ],
    }
    point = [
        (
            bundle(tmp_path, speculation=speculation, g2="enabled", acceptance=2.75),
            replay(tmp_path, timing={"nextn": 3}, engine={"nextn": 3, "nextn_accepted": 1.5}),
        )
    ]
    with pytest.raises(ValueError, match="speculative_num_steps"):
        build(tmp_path, point)
    with pytest.raises(ValueError, match="replay depth 3"):
        build(tmp_path, point, identity_settings={"speculative_num_steps": 2})
    records = by_metric(build(tmp_path, point, identity_settings={"speculative_num_steps": 3}))
    record, sidecars = records["tpot_ms"]
    identity = record.truth.identity
    assert identity.offload_mode == "on"
    assert identity.effective_settings["speculative_algorithm"] == "NEXTN"
    assert identity.effective_settings["speculative_num_steps"] == 3
    truth, cases = tables(record, sidecars)
    assert json.loads(truth[0]["inputs_json"])["accept_len"] == 2.75
    assert cases[0]["predicted_accept_len"] == 2.5
    ttft_truth, ttft_cases = tables(*records["ttft_ms"])
    assert "accept_len" not in json.loads(ttft_truth[0]["inputs_json"])
    assert ttft_cases[0]["predicted_accept_len"] is None
    plain = [(bundle(tmp_path / "plain"), replay(tmp_path / "plain", timing={"nextn": 3}))]
    with pytest.raises(ValueError, match="does not speculate"):
        build(tmp_path / "plain", plain)


def test_the_written_records_pass_the_repository_validators(tmp_path):
    root = tmp_path / "dataset"
    points = [(bundle(tmp_path), replay(tmp_path))]
    gpu_time = tmp_path / "gpu-time.json"
    gpu_time.write_text(
        json.dumps(
            {
                "gpu_time": {
                    "schema": "aisim-gpu-time/v1",
                    "authority": "measured",
                    "gpu_type": "B300",
                    "gpu_count": 2,
                    "wall_seconds": 3600.0,
                    "source": {"source": "slurm", "job_ids": "1"},
                },
                "findings": {},
            }
        )
    )
    assert writer.main(command(tmp_path, points, root, "--gpu-time", str(gpu_time), "--frontend", "none")) == 0
    paths = sorted(root.rglob("eval/**/*.json"))
    assert len(paths) == 2
    schema = json.loads(pytest.importorskip("aisim_core.data.schemas").render_snapshot("aisim-eval/v1"))
    jsonschema = pytest.importorskip("jsonschema")
    for path in paths:
        record = eval_data.load_record(path)  # the file name is the content hash
        assert record.gpu_time.gpu_seconds == 7200.0 and assumption(record, "frontend").value == "none"
        jsonschema.validate(json.loads(path.read_text()), schema)
    mirror = pytest.importorskip("aisim_core.data.mirror")
    report = mirror.validate_tree(root, profile="mirror", allow_empty=True)
    assert report.eval_records == 2 and not [f for f in report.errors if f.code.startswith("eval-")]
    # The benchmark skill's record checker, wherever the skill keeps it.
    checkers = sorted(REPO.glob(".agents/skills/**/check_eval_record.py"))
    if not checkers:
        pytest.skip("no check_eval_record.py in this checkout")
    for path in paths:
        result = subprocess.run(
            [sys.executable, str(checkers[0]), str(path)], capture_output=True, text=True, env=os.environ, check=False
        )
        assert result.returncode == 0, result.stderr
        checked = json.loads(result.stdout)
        assert checked["n_total"] == eval_data.load_record(path).results.n_total
        assert checked["gpu_time_findings"]["qualification"] == []


def test_the_command_refuses_malformed_options(tmp_path):
    points = [(bundle(tmp_path), replay(tmp_path))]
    with pytest.raises(SystemExit, match="NAME=VALUE"):
        writer.main(command(tmp_path, points, tmp_path / "out", "--identity-setting", "speculative_num_steps"))
    with pytest.raises(SystemExit, match="twice"):
        writer.main(command(tmp_path, points, tmp_path / "out", "--assumption", "a=x", "--assumption", "a=y"))
    with pytest.raises(ValueError, match="40-hex"):
        build(tmp_path, points, code_version="abc123")
    with pytest.raises(ValueError, match="records: \\['metric'\\]"):
        build(tmp_path, points, notes=[("metric", "e2el_ms")])
    record, _ = build(tmp_path, points, notes=[("caveat", "nightly build")])[0]
    assert (assumption(record, "caveat").value, assumption(record, "caveat").status) == ("nightly build", "estimated")
