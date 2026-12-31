# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Onboarding validates actual replay lookups, including failed and partial runs."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest
import yaml

from aisim import main as cli
from aisim import supervision
from aisim.config.common import ResourceConfig
from aisim.resources import discover_host, resolve_budget
from aisim.support.plan import create_plan
from aisim.support.schema import SupportRequest

pytestmark = pytest.mark.unit


@pytest.fixture
def validation_case(tmp_path, monkeypatch, request):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.sdk import engine

    def reject_graph(*_args, **_kwargs):
        raise AssertionError("FPM replay must not construct an analytical model")

    monkeypatch.setattr(engine, "get_model", reject_graph)
    monkeypatch.setattr(engine, "build_model_config", reject_graph)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"architectures": ["UnregisteredDecoderForCausalLM"]}))
    profile = {
        "schema_version": 1,
        "model": str(checkpoint),
        "model_revision": "synthetic-v1",
        "architecture": "UnregisteredDecoderForCausalLM",
        "context_length": 512,
        "num_experts": 0,
        "provenance": "Synthetic test metadata; not silicon qualification.",
        "deployments": [
            {
                "system": "h200_sxm",
                "backend": "vllm",
                "backend_version": "0.25.1",
                "tp": 2,
                "dp": 1,
                "moe_tp": 1,
                "moe_ep": 1,
                "gemm_quant_mode": "fp8",
                "moe_quant_mode": "fp8",
                "fmha_quant_mode": "bfloat16",
                "comm_quant_mode": "half",
                "kv_cache_dtype": "fp8",
                "resources": {
                    "weights_bytes": 100,
                    "activations_bytes": 20,
                    "runtime_overhead_bytes": 30,
                    "comm_overhead_bytes": 50,
                    "kv_bytes_per_token": 10,
                    "cache_layout": "linear",
                    "max_num_tokens": 128,
                    "max_batch_size": 2,
                    "provenance": "Declared synthetic rank-local bounds.",
                },
            }
        ],
    }
    topology = getattr(request, "param", "tp")
    plan_root = tmp_path
    if topology == "partitioned-tp":
        topology = "tp"
        plan_root = tmp_path / "tp=2"
    parallel = {"tensor_parallel": 2, "context_length": 512}
    if topology in {"dep", "tep"}:
        profile["num_experts"] = 4
        profile["deployments"][0].update(tp=1 if topology == "dep" else 2, dp=2 if topology == "dep" else 1, moe_ep=2)
        parallel.update(
            tensor_parallel=profile["deployments"][0]["tp"],
            attention_data_parallel=profile["deployments"][0]["dp"],
            moe_tensor_parallel=1,
            moe_expert_parallel=2,
        )
    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": profile["model"],
                "model_revision": profile["model_revision"],
                "model_kind": "dense" if topology == "tp" else "moe",
                "framework_version": "0.25.1",
                "gpu": "h200_sxm",
                "interconnect": "nvswitch",
            },
            "search": parallel,
            "collection": {"max_num_tokens": 128, "max_batch_size": 2, "gpu_memory_utilization": 0.73},
            "workload": {"input_tokens": 64, "output_tokens": 3, "request_count": 1},
            "fpm_profile": profile,
        }
    )
    plan = plan_root / "collection"
    create_plan(request, plan)
    deployment = request.profile_deployment().model_dump(mode="json", exclude={"resources"})
    rows = []
    for batch in (1, 2):
        for phase, tokens, kv_values in (
            ("prefill", (1, 64, 128, 256), (0, 64, 128, 512)),
            ("decode", (0,), (1, 2, 64, 128, 1024)),
        ):
            for tokens_in_batch in tokens:
                for kv in kv_values:
                    rows.append(
                        {
                            **deployment,
                            "model_path": profile["model"],
                            "cell_id": f"synthetic-{phase}",
                            "weight_quantization": "synthetic",
                            "workload_kind": phase,
                            "partition_policy": "balanced_v1",
                            "batch_size": batch,
                            "total_prefill_tokens": tokens_in_batch,
                            "total_kv_read_tokens": kv,
                            "latency_ms": 1 + batch + tokens_in_batch / 128 + kv / 1024,
                            "kv_seed_regime": "real_kv",
                        }
                    )
    table = plan / "systems/data/h200_sxm/vllm/0.25.1/fpm_forward_perf.parquet"
    table.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), table)
    metadata = {
        "schema_name": "aic_fpm_forward_perf",
        "schema_version": 6,
        "coordinate_system": "iteration_totals_balanced_v1",
        "measurement_policy": "dynamo_native_single_sample_v1",
        "system": "h200_sxm",
        "backend": "vllm",
        "backend_version": "0.25.1",
        "row_count": len(rows),
        "parquet_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
    }
    table.with_suffix(".metadata.json").write_text(json.dumps(metadata))
    trace = tmp_path / "trace.jsonl"
    play = {
        "id": "synthetic-play",
        "models": ["trace/source-model"],
        "block_size": 64,
        "hash_id_scope": "local",
        "requests": [
            {"t": 0.0, "type": "s", "model": "trace/source-model", "in": 64, "out": 3, "hash_ids": [1]},
            {
                "t": 0.1,
                "type": "s",
                "model": "trace/source-model",
                "in": 128,
                "out": 3,
                "hash_ids": [1, 2],
            },
        ],
    }
    trace.write_text(json.dumps(play) + "\n")
    output = tmp_path / "validation"
    args = [
        "onboard",
        "validate-fpm",
        "--config",
        str(plan / "request.yaml"),
        "--output-dir",
        str(plan),
        "--trace",
        str(trace),
        "--validation-output-dir",
        str(output),
    ]
    # Exercise the public CLI compiler/runner/native runtime in-process so the
    # no-analytical-graph assertion above also covers estimator construction.
    # Model the supervisor's budget for the derived Agentic Mooncake replay.
    # Runtime memory monitoring and cleanup are covered by supervision tests.
    budget = resolve_budget(ResourceConfig(), discover_host())
    budget.update(
        supervisor_pid=os.getpid(),
        events_path=str(tmp_path / "execution-events.jsonl"),
        ready_path=str(tmp_path / "execution-ready"),
    )
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", json.dumps(budget))
    monkeypatch.setattr(supervision, "main", cli.main)
    return args, request, plan, trace, output


@pytest.mark.parametrize("validation_case", ["tp"], indirect=True)
def test_onboard_validation_writes_the_report_when_the_timing_table_is_truncated(validation_case, capsys):
    args, _request, plan, _trace, output = validation_case
    table = plan / "systems/data/h200_sxm/vllm/0.25.1/fpm_forward_perf.parquet"
    table.write_bytes(table.read_bytes()[:64])

    try:
        status = cli.main(args)
    except SystemExit as error:
        status = error.code
    validation = json.loads((output / "validation.json").read_text())

    assert status != 0
    assert validation["status"] != "covered"
    assert validation["prediction_exit_code"] != 0
    assert "replay has not completed" not in validation["issues"]
    assert any("replay coverage is incomplete" in issue for issue in validation["issues"])
    assert validation["context_extent"]["unavailable"].startswith("the published FPM rows could not be read: ")
    assert "FPM context extent: the context extent is unavailable" in capsys.readouterr().out


@pytest.mark.parametrize("validation_case", ["partitioned-tp"], indirect=True)
def test_onboard_validation_reads_timing_table_under_partition_like_path(validation_case):
    args, _request, _plan, _trace, output = validation_case

    assert cli.main(args) == 0
    validation = json.loads((output / "validation.json").read_text())
    assert validation["status"] == "covered"
    assert validation["context_extent"]["decode"]["max_request_context_tokens"] == 1024


@pytest.mark.parametrize("matching_digest", [True, False], ids=["matching_digest", "stale_digest"])
def test_onboard_validation_checks_timing_table_digest(validation_case, matching_digest):
    args, _request, plan, _trace, output = validation_case
    if not matching_digest:
        sidecar_path = plan / "systems/data/h200_sxm/vllm/0.25.1/fpm_forward_perf.metadata.json"
        sidecar = json.loads(sidecar_path.read_text())
        sidecar["parquet_sha256"] = "0" * 64
        sidecar_path.write_text(json.dumps(sidecar))

    status = cli.main(args)
    validation = json.loads((output / "validation.json").read_text())
    extent = validation["context_extent"]
    if matching_digest:
        assert status == 0
        assert extent["decode"]["max_request_context_tokens"] == 1024
    else:
        assert status != 0
        assert validation["prediction_exit_code"] != 0
        assert extent["unavailable"] == "the published FPM timing table does not match its sidecar digest"
        assert extent["decode"]["max_request_context_tokens"] is None


def test_onboard_validation_rejects_non_native_coordinate_type(validation_case):
    import pyarrow as pa
    import pyarrow.parquet as pq

    args, _request, plan, _trace, output = validation_case
    path = plan / "systems/data/h200_sxm/vllm/0.25.1/fpm_forward_perf.parquet"
    table = pq.ParquetFile(path).read()
    index = table.schema.get_field_index("batch_size")
    table = table.set_column(index, "batch_size", table[index].cast(pa.int32()))
    pq.write_table(table, path)
    metadata_path = path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    metadata["parquet_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata_path.write_text(json.dumps(metadata))

    assert cli.main(args) != 0
    validation = json.loads((output / "validation.json").read_text())
    assert validation["status"] == "incomplete"
    assert (
        validation["context_extent"]["unavailable"] == "the published FPM timing table has an invalid batch_size column"
    )


@pytest.mark.parametrize(
    ("variant", "missing_power_column"),
    [
        ("missing", None),
        ("execution_profile", None),
        ("model_path", None),
        ("workload_kind", None),
        ("null_digest", None),
        ("power_window", None),
        ("power_window", "power_w"),
        ("power_window", "measurement_policy"),
        ("wrong_backend_policy", None),
        ("settled_tgp", None),
        ("orphan_tgp", None),
    ],
)
def test_onboard_validation_uses_timing_table_schema(validation_case, variant, missing_power_column):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from collector.fpm_forward.database import POWER_WINDOW_MEASUREMENT_POLICY, TGP_MEASUREMENT_POLICY

    args, _request, plan, _trace, output = validation_case
    path = plan / "systems/data/h200_sxm/vllm/0.25.1/fpm_forward_perf.parquet"
    metadata_path = path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    cap_aware = variant in ("settled_tgp", "orphan_tgp")
    powered = cap_aware or variant in ("power_window", "wrong_backend_policy")
    metadata["schema_version"] = 8 if powered else 7
    if variant != "missing":
        table = pq.ParquetFile(path).read()
        profile = pa.array(["full"] * table.num_rows)
        digest = pa.nulls(table.num_rows) if variant == "null_digest" else pa.array([""] * table.num_rows)
        for name, column in (
            ("model_config_sha256", digest),
            ("execution_profile", profile),
            ("engram_residency", pa.array(["none"] * table.num_rows)),
            ("input_modality", pa.array(["text"] * table.num_rows)),
        ):
            table = table.append_column(name, column)
        if powered:
            policy = {
                "wrong_backend_policy": "sglbench_single_sample_power_window_v1",
                "settled_tgp": TGP_MEASUREMENT_POLICY,
                "orphan_tgp": TGP_MEASUREMENT_POLICY,
            }.get(variant, POWER_WINDOW_MEASUREMENT_POLICY)
            metadata["measurement_policy"] = policy
            table = table.append_column("measurement_policy", pa.array([policy] * table.num_rows))
            power = [250.0 if phase == "decode" else None for phase in table["workload_kind"].to_pylist()]
            table = table.append_column("power_w", pa.array(power, type=pa.float64()))
            if cap_aware:
                metadata["tgp_limits"] = {
                    "default_mw": 700_000,
                    "min_mw": 475_000,
                    "max_mw": 700_000,
                    "increment_mw": 1_000,
                }
                for name in ("enforced_tgp_cap_mw", "nominal_tier_bps"):
                    table = table.append_column(name, pa.nulls(table.num_rows, type=pa.int32()))
                capped = table.slice(table.num_rows - 1).to_pylist()[0]
                capped.update(enforced_tgp_cap_mw=475_000, model_config_sha256=None)
                if variant == "orphan_tgp":
                    capped.update(batch_size=1, total_kv_read_tokens=4096)
                table = pa.concat_tables([table, pa.Table.from_pylist([capped], schema=table.schema)])
                metadata["row_count"] = table.num_rows
            if missing_power_column is not None:
                table = table.drop([missing_power_column])
        elif variant != "null_digest":
            index = table.schema.get_field_index(variant)
            table = table.set_column(index, variant, table[index].dictionary_encode())
        pq.write_table(table, path)
        metadata["parquet_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata_path.write_text(json.dumps(metadata))

    status = cli.main(args)
    validation = json.loads((output / "validation.json").read_text())
    assert "replay has not completed" not in validation["issues"]
    invalid_column = {
        "missing": "model_config_sha256",
        "wrong_backend_policy": "measurement_policy",
    }.get(variant, missing_power_column)
    if variant == "orphan_tgp":
        assert status != 0
        assert validation["prediction_exit_code"] != 0
        assert "matching baseline rows" in validation["context_extent"]["unavailable"]
    elif invalid_column is not None:
        assert status != 0
        assert validation["prediction_exit_code"] != 0
        assert validation["context_extent"]["unavailable"] == (
            f"the published FPM timing table has an invalid {invalid_column} column"
        )
    else:
        assert validation["context_extent"]["prefill"]["max_request_context_tokens"] == 768
        assert validation["context_extent"]["decode"]["max_request_context_tokens"] == 1024
        assert status == 0
        assert validation["status"] == "covered"


@pytest.mark.parametrize("validation_case", ["tp", "dep", "tep"], indirect=True)
def test_onboard_validation_replays_profile_without_graph_and_preserves_timing(validation_case, tmp_path):
    args, request, plan, _trace, output = validation_case
    saved_inputs = {path: path.read_bytes() for path in plan.rglob("*") if path.is_file()}
    assert cli.main(args) == 0
    validation = json.loads((output / "validation.json").read_text())
    covered = json.loads((output / "prediction/prediction.json").read_text())
    assert validation["status"] == "covered"
    assert validation["accuracy"] == "not_assessed"
    assert validation["fpm_query_coverage"]["queries"]["measured"] > 0
    assert validation["fpm_query_coverage"]["queries"]["interpolated"] > 0
    assert validation["fpm_query_coverage"]["queries"]["unsupported"] == 0
    assert covered["completed_requests"] == 2
    assert covered["agentic_model_projection"]["target_model"] == request.identity.model
    assert covered["agentic_graph"]["source_models"] == ["trace/source-model"]
    prediction = yaml.safe_load((output / "predict.yaml").read_text())
    engine = prediction["engine"]
    assert engine["fpm_profile"] == request.fpm_profile.model_dump(mode="json")
    assert engine["workers"]["aggregated"]["scheduler"] == request.scheduler_limits()
    assert engine["workers"]["aggregated"]["kv_cache"]["capacity"]["memory_fraction"] == 0.73
    assert saved_inputs == {path: path.read_bytes() for path in saved_inputs}

    # Coverage is diagnostic only: cold/warm prefix behavior and every native
    # request output remain identical when collection is disabled.
    ordinary = copy.deepcopy(prediction)
    ordinary["engine"]["workers"]["aggregated"]["timing"]["estimator_config"]["fpm_interpolation"].pop(
        "collect_coverage"
    )
    ordinary_path = tmp_path / "ordinary.yaml"
    ordinary_path.write_text(yaml.safe_dump(ordinary))
    ordinary_output = tmp_path / "ordinary"
    assert (
        cli.main(
            ["predict", "--config", str(ordinary_path), "--output-dir", str(ordinary_output), "--capture-per-request"]
        )
        == 0
    )
    uncollected = json.loads((ordinary_output / "prediction.json").read_text())
    assert "fpm_query_coverage" not in uncollected
    for key in ("per_request", "agentic_graph", "agentic_play_outcomes", "prefix_cache_reused_ratio"):
        assert covered[key] == uncollected[key]


def test_onboard_validation_keeps_missing_query_evidence_on_native_failure(validation_case):
    import pyarrow as pa
    import pyarrow.parquet as pq

    args, _request, plan, trace, output = validation_case
    play = json.loads(trace.read_text())
    play["requests"][0]["in"] = 384
    play["requests"][0]["hash_ids"] = list(range(6))
    trace.write_text(json.dumps(play) + "\n")
    table = plan / "systems/data/h200_sxm/vllm/0.25.1/fpm_forward_perf.parquet"
    rows = [
        row
        for row in pq.read_table(table).to_pylist()
        if row["workload_kind"] != "prefill" or row["total_kv_read_tokens"] <= 128
    ]
    pq.write_table(pa.Table.from_pylist(rows), table)
    metadata_path = table.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    metadata.update(row_count=len(rows), parquet_sha256=hashlib.sha256(table.read_bytes()).hexdigest())
    metadata_path.write_text(json.dumps(metadata))
    # The third prefill chunk needs a longer KV bracket than this table has.
    assert cli.main(args) != 0
    validation = json.loads((output / "validation.json").read_text())
    assert validation["status"] == "incomplete"
    assert validation["issues"]
    assert validation["prediction_exit_code"] != 0
    coverage = validation["fpm_query_coverage"]
    assert coverage["queries"]["unsupported"] > 0
    assert coverage["queries"]["measured"] > 0
    assert coverage["roles"][0]["coverage"]["gaps"][0]["coordinates"]["total_kv_read_tokens"] == 256


def test_onboard_validation_rejects_changed_collection_identity_before_replay(validation_case, monkeypatch):
    args, _request, plan, _trace, output = validation_case
    config = yaml.safe_load((plan / "request.yaml").read_text())
    config["identity"]["model_revision"] = "different-revision"
    supplied = plan.parent / "different.yaml"
    supplied.write_text(yaml.safe_dump(config))
    args[args.index("--config") + 1] = str(supplied)
    monkeypatch.setattr(supervision, "main", lambda _args: pytest.fail("replay must not start"))
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("flag", ["--trace", "--config"])
def test_validation_overwrite_preserves_inputs_in_output_directory(validation_case, flag):
    args, _request, _plan, _trace, output = validation_case
    source = Path(args[args.index(flag) + 1])
    before = source.read_bytes()
    output.mkdir()
    input_path = output / "prediction.json"
    input_path.write_bytes(before)
    args[args.index(flag) + 1] = str(input_path)
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--overwrite"])
    assert error.value.code == 2
    assert input_path.read_bytes() == before


@pytest.mark.parametrize("failure", ["failed_request", "incomplete_play", "truncated_output", "zero_queries"])
def test_validation_never_accepts_partial_replay(validation_case, monkeypatch, failure):
    args, _request, _plan, _trace, output = validation_case

    def partial_prediction(command):
        assert command[0] == "predict"
        assert json.loads((output / "validation.json").read_text())["status"] == "incomplete"
        report = {
            "num_requests": 1,
            "completed_requests": 1,
            "agentic_graph": {"node_count": 1, "play_count": 1},
            "per_request": [{"terminal_status": "completed", "output_length": 2, "requested_output_length": 2}],
            "agentic_play_outcomes": [{"status": "completed", "settled_at_ms": 5}],
        }
        coverage = {"status": "covered", "queries": {"measured": 1, "interpolated": 0, "unsupported": 0}}
        if failure == "failed_request":
            report["per_request"][0]["terminal_status"] = "failed"
        elif failure == "incomplete_play":
            report["agentic_play_outcomes"][0]["status"] = "incomplete"
        elif failure == "truncated_output":
            report["per_request"][0]["output_length"] = 1
        else:
            coverage.update(status="incomplete", queries={"measured": 0, "interpolated": 0, "unsupported": 0})
        destination = Path(command[command.index("--output-dir") + 1])
        (destination / "prediction.json").write_text(json.dumps(report))
        (destination / "fpm-coverage.json").write_text(json.dumps(coverage))
        return 0

    monkeypatch.setattr(supervision, "main", partial_prediction)
    assert cli.main(args) == 1
    report = json.loads((output / "validation.json").read_text())
    assert report["status"] == "incomplete"
    assert report["issues"]


def test_validation_persists_incomplete_status_before_interrupted_prediction(validation_case, monkeypatch):
    args, _request, _plan, _trace, output = validation_case

    def interrupt(_command):
        assert json.loads((output / "validation.json").read_text())["status"] == "incomplete"
        raise KeyboardInterrupt

    monkeypatch.setattr(supervision, "main", interrupt)
    assert cli.main(args) == 130
    report = json.loads((output / "validation.json").read_text())
    assert report["status"] == "incomplete"
    assert "interrupted" in report["issues"][0]
