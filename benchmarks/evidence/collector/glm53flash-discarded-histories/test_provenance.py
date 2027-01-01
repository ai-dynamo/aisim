# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import py_compile
import subprocess
import sys
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import replay
import scheduler_prefill
from replay import archive_gpu_allocation, archive_provenance, assemble, check_provenance, digest, native_source_digest


@pytest.fixture
def manifest():
    return {
        f"{role}_{name}_sha256": digest(f"{role}-{name}".encode())
        for role in ("base", "source")
        for name in ("validator", "database", "native_source")
    } | {"release_wheel_sha256": digest(b"release wheel")}


@pytest.mark.parametrize(
    ("member", "name"),
    [
        ("vllm/v1/request.py", "vllm.v1.request"),
        ("vllm/config/scheduler.py", "vllm.config.scheduler"),
    ],
)
def test_scheduler_snapshot_excludes_timestamp_valid_bytecode(tmp_path, monkeypatch, member, name):
    checkout = tmp_path / "source"
    files = [
        checkout / relative
        for relative in (
            "vllm/config/__init__.py",
            "vllm/config/scheduler.py",
            "vllm/v1/request.py",
            "vllm/v1/kv_cache_interface.py",
            "vllm/v1/outputs.py",
        )
    ]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (checkout / "vllm/__init__.py").touch()
    (checkout / "vllm/v1/__init__.py").touch()
    source = checkout / member
    source.write_bytes(b"length = 64\n")
    stamp = source.stat().st_mtime_ns
    py_compile.compile(
        str(source),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
    )
    source.write_bytes(b"length = 96\n")
    os.utime(source, ns=(stamp, stamp))

    def imported_length(path):
        spec = spec_from_file_location("fixture", path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.length

    assert imported_length(source) == 64
    pin = hashlib.sha256()
    for path in sorted(files):
        pin.update(path.relative_to(checkout).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    monkeypatch.setattr(scheduler_prefill, "SCHEDULER_CACHE_SOURCES_SHA256", pin.hexdigest())

    def load_verified_module(pinned):
        module = import_module(name)
        assert Path(module.__file__) == pinned[name]
        return module.length

    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(scheduler_prefill, "run_scheduler", load_verified_module)
    with patch.dict(sys.modules):
        for module in list(sys.modules):
            if module == "vllm" or module.startswith("vllm."):
                del sys.modules[module]
        assert scheduler_prefill.generate(checkout) == 96
        with pytest.raises(ValueError, match="from outside the verified vLLM snapshot"):
            scheduler_prefill.generate(checkout)
    source.write_bytes(b"length = 32\n")
    with pytest.raises(ValueError, match="expected the vLLM"):
        scheduler_prefill.snapshot_scheduler_sources(checkout, tmp_path / "changed")


@pytest.mark.parametrize("installed", [False, True])
def test_replay_imports_writer_and_validator_from_source_with_stale_bytecode(tmp_path, monkeypatch, installed):
    package = tmp_path / ("site" if installed else "python/aisim")
    forward = package / "collector/fpm_forward"
    forward.mkdir(parents=True)
    (forward.parent / "__init__.py").touch()
    (forward / "__init__.py").touch()
    cache = str(tmp_path / "shared-cache")
    monkeypatch.setattr(sys, "pycache_prefix", cache)
    for name in ("database", "native_artifact"):
        source = forward / f"{name}.py"
        source.write_bytes(b"limit = 11\n")
        stamp = source.stat().st_mtime_ns
        py_compile.compile(str(source), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
        source.write_bytes(b"limit = 10\n")
        os.utime(source, ns=(stamp, stamp))

    env = {
        **os.environ,
        "PYTHONPYCACHEPREFIX": cache,
        "PYTHONPATH": os.pathsep.join(map(str, (package, Path(replay.__file__).parent))),
    }
    plain = "from collector.fpm_forward import database, native_artifact; print(database.limit, native_artifact.limit)"
    assert (
        subprocess.check_output([sys.executable, "-B", "-c", plain], cwd=tmp_path, env=env, text=True).strip()
        == "11 11"
    )
    observe = """
import replay
def observe(package, database, validator, **kwargs):
    print(database.limit, validator.limit)
    raise SystemExit(0)
replay.run_provenance = observe
replay.main()
"""
    args = [sys.executable, "-B", "-c", observe, "--checkout", str(tmp_path)]
    if installed:
        args.append("--installed")
    assert subprocess.check_output(args, cwd=tmp_path, env=env, text=True).strip() == "10 10"


def test_source_report_cannot_replace_the_wheel_run(tmp_path, manifest):
    reports = []
    for label in ("base", "source"):
        path = tmp_path / f"{label}.json"
        path.write_text(
            json.dumps(
                {
                    "mode": "source",
                    "validator_sha256": manifest[f"{label}_validator_sha256"],
                    "database_sha256": manifest[f"{label}_database_sha256"],
                    "native_source_sha256": manifest[f"{label}_native_source_sha256"],
                }
            )
        )
        reports.append(path)
    output = tmp_path / "comparison.json"
    with pytest.raises(ValueError, match="wheel comparison requires installed mode"):
        assemble(manifest, [*reports, reports[1]], output)
    assert not output.exists()


def test_recorded_source_validator_sha256_matches_checkout():
    comparison = Path(__file__).resolve().with_name("comparison.json")
    validator = comparison.parents[4] / "python/aisim/collector/fpm_forward/native_artifact.py"
    assert json.loads(comparison.read_bytes())["source_validator_sha256"] == digest(validator.read_bytes())


def test_portable_wheel_comparison_checks_the_implementation_and_assembly_checks_the_archive(manifest):
    run = {
        "mode": "installed",
        "validator_sha256": manifest["source_validator_sha256"],
        "database_sha256": manifest["source_database_sha256"],
        "native_source_sha256": manifest["source_native_source_sha256"],
    }
    check_provenance(manifest, "wheel", run)
    with pytest.raises(ValueError, match="matching --wheel-file"):
        check_provenance(manifest, "wheel", run, assemble=True)
    with pytest.raises(ValueError, match="validator differs"):
        check_provenance(manifest, "wheel", {**run, "validator_sha256": manifest["base_validator_sha256"]})
    with pytest.raises(ValueError, match="native_source differs"):
        check_provenance(manifest, "wheel", {**run, "native_source_sha256": manifest["base_native_source_sha256"]})


@pytest.mark.parametrize("role", ["base", "source", "wheel"])
@pytest.mark.parametrize("expected", ["accept", "reject"])
def test_assemble_checks_each_recorded_case_outcome(tmp_path, manifest, role, expected):
    row = {"row_sha256": digest(b"row"), "columns": 52, "latency_ms": 10.1}
    reject = {"reject": "GLM rejected prefill variances cannot match one chunk history per request"}
    correct, opposite = (row, reject) if expected == "accept" else (reject, row)
    manifest.update(
        cases=[{"id": "control", "expected": expected, "source": "recorded"}],
        archives=[],
        outcomes={"recorded": correct},
    )
    files = []
    for label in ("base", "source", "wheel"):
        revision = "base" if label == "base" else "source"
        path = tmp_path / f"{label}.json"
        report = {
            "mode": "installed" if label == "wheel" else "source",
            **{
                key: manifest[f"{revision}_{key}"]
                for key in ("validator_sha256", "database_sha256", "native_source_sha256")
            },
            "wheel_sha256": manifest["release_wheel_sha256"],
            "cases": {"control": opposite if label == role else correct},
            "archives": {},
        }
        path.write_text(json.dumps(report))
        files.append(path)
    output = tmp_path / "comparison.json"
    if role == "base":
        assemble(manifest, files, output)
        generated = json.loads(output.read_bytes())
        assert generated["outcomes"][generated["cases"][0]["base"]] == opposite
    else:
        with pytest.raises(ValueError, match=f"{role} case control expected {expected}"):
            assemble(manifest, files, output)
        assert not output.exists()


@pytest.mark.parametrize("role", ["source", "wheel"])
def test_unrecorded_control_cannot_borrow_another_rejection(role):
    case = {"id": "unrecorded-prompt-ownership", "expected": "reject"}
    borrowed = {"reject": "GLM rejected prefill variances require the same prompt twice at one offset"}
    assert borrowed in replay.review_inputs()["outcomes"].values()
    with pytest.raises(ValueError, match="unrecorded-prompt-ownership has no recorded rejection"):
        replay.check_case_outcome(role, case, borrowed)


@pytest.mark.parametrize("installed", [False, True])
@pytest.mark.parametrize(
    "fault", ["published-row", "missing-manifest", "reason-in-filename", "unrelated-suffix", "wrong-history"]
)
def test_replay_without_compare_refuses_an_unexpected_case_result(tmp_path, monkeypatch, installed, fault):
    from collector.fpm_forward import database

    controls = replay.review_inputs()
    case = next(c for c in controls["cases"] if c["id"] == "third-copy-missing")
    scene = case["scenario"]
    controls.update(cases=[case], scenarios={scene: controls["scenarios"][scene]})
    (tmp_path / "comparison.json").write_text('{"cases": [], "scenarios": {}}')
    output = tmp_path / "report.json"
    args = ["replay", "--checkout", str(Path(__file__).resolve().parents[4]), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args + (["--installed"] if installed else []))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(replay, "__file__", str(tmp_path / "replay.py"))
    monkeypatch.setattr(replay, "run_provenance", lambda *args, **kwargs: {})
    monkeypatch.setattr(replay, "review_inputs", lambda: controls)
    recorded = replay.historical_outcomes(controls, "corrected")[case["id"]]["reject"]
    other = next(
        row["reject"] for row in controls["outcomes"].values() if "reject" in row and row["reject"] != recorded
    )
    errors = {
        "missing-manifest": "collection manifest missing",
        "reason-in-filename": f"collection manifest missing: /absent/{recorded}.json",
        "unrelated-suffix": f"{recorded}: failed to open an unrelated manifest",
        "wrong-history": other,
    }
    if fault == "published-row":
        monkeypatch.setattr(replay, "publish", lambda *args: {"row_sha256": digest(b"row")})
    else:

        def fail_import(*args, **kwargs):
            raise ValueError(errors[fault])

        monkeypatch.setattr(database, "aggregate_cell", fail_import)
    role = "wheel" if installed else "source"
    with pytest.raises(ValueError, match=f"{role} case {case['id']} expected") as error:
        replay.main()
    if fault in errors:
        assert errors[fault] in str(error.value)
    assert not output.exists()


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("hash_block", [2176, 16])
def test_archive_writer_uses_the_saved_deployments_hash_block(tmp_path, monkeypatch, phase, hash_block):
    from collector.fpm_forward import database, native_artifact
    from tests.unit.collector import test_fpm_glm53flash_native_collection as fixtures
    from tests.unit.collector import test_runtime_observations as observations
    from tests.unit.collector.test_fpm_runtime_memory import _glm_plan, _glm_user_points

    # This model is collected with Dynamo's vLLM worker, and the plan names no producer.
    monkeypatch.setattr("aisim.fpm_contract.FPM_DEFAULT_VLLM_PRODUCER", "dynamo")
    groups = observations.glm_tp4_cache_groups()
    for group in groups:
        if group["prefix_cacheable"]:
            group["block_size_tokens"] = hash_block
    monkeypatch.setattr(observations, "glm_tp4_cache_groups", lambda: groups)
    plan = _glm_plan(tmp_path, hash_block_size_tokens=hash_block, worker_type=phase, **_glm_user_points(tmp_path))
    (tmp_path / "collection-plan.json").write_text(json.dumps(plan.to_dict()))
    cell = next(c for c in plan.cells if c.workload_kind == phase)
    pod = fixtures._pod(tmp_path / "cells" / cell.cell_id, cell)
    receipt = pod / "collector-provenance.json"
    receipt.write_text(json.dumps({**json.loads(receipt.read_bytes()), "plan_sha256": plan.sha256}))
    payload = fixtures.glm_native_payload(
        phase, points=[fixtures.PREFILL_COLD if phase == "prefill" else fixtures.DECODE_POINTS[0]]
    )
    payload["execution_identity"] = dict(zip(fixtures.EXECUTION_COLUMNS, cell.execution_identity, strict=True))
    payload["engine"] = {"versions": {"dynamo": "test"}}
    payload["producer"]["runtime_source_manifest_sha256"] = "0" * 64
    fixtures._glm_producer_shape(tmp_path)(phase, payload)
    path = fixtures.write_glm_rank(pod, payload)
    reference = {
        "rank_sha256": digest(path.read_bytes()),
        "sidecar_sha256": digest(path.with_suffix(".repetitions.jsonl").read_bytes()),
    }
    monkeypatch.setattr(replay, "archive_provenance", lambda *_: (fixtures.ATTEMPT_ID, {"dynamo_version": "test"}))

    report = replay.replay_archives(tmp_path, [reference], database, native_artifact)[reference["rank_sha256"]]
    reason = report["aggregate_cell"]["reject"]
    if hash_block == 2176:
        assert reason == (
            "native GLM-5.3-Flash result lacks valid producer.runtime_source_manifest_sha256: "
            f"expected '{cell.glm_producer_digests.runtime_source_manifest_sha256}', found '{'0' * 64}'"
        )
    else:
        assert reason == (
            "native GLM-5.3-Flash serving_config.hash_block_size differs from the accepted deployment: "
            "expected 16, found 2176"
        )


def test_archive_gpu_count_uses_the_cells_slurm_allocation(tmp_path):
    run = tmp_path / "run"
    cell = run / "cell"
    cell.mkdir(parents=True)
    assert archive_gpu_allocation(cell, run)["gpu_count"] is None
    (cell / "slurm-cpu-allocation.json").write_text('{"job_id":"123"}')
    snapshot = tmp_path / "logs/run-smoke-123/allocation.txt"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("JobId=123 ReqTRES=gres/gpu=4 AllocTRES=node=1,gres/gpu=8 RunTime=00:00:15")
    result = archive_gpu_allocation(cell, run)
    assert result["gpu_count"] == 8 and result["slurm_allocation_sha256"] == digest(snapshot.read_bytes())
    assert result["gpu_wall_seconds"] is None and result["gpu_seconds"] is None
    snapshot.write_text("JobId=123 ReqTRES=gres/gpu=4")
    assert archive_gpu_allocation(cell, run)["gpu_count"] is None
    snapshot.write_text("JobId=124 AllocTRES=gres/gpu=8")
    with pytest.raises(ValueError, match="job ID"):
        archive_gpu_allocation(cell, run)


@pytest.mark.parametrize("change", ["modify", "add", "remove", "add_linked_directory", "unreadable_linked_directory"])
def test_source_native_inventory_matches_all_build_inputs(tmp_path, monkeypatch, change):
    built = {}
    for name in (
        "Cargo.toml",
        "Cargo.lock",
        "crates/core/Cargo.toml",
        "crates/core/build.rs",
        "crates/core/src/lib.rs",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        built[name] = digest(name.encode())
    runtime = SimpleNamespace(_build_source_files_json=lambda: json.dumps(built))
    assert native_source_digest(runtime, tmp_path) == digest(json.dumps(built, sort_keys=True).encode())

    library = tmp_path / "crates/core/src/lib.rs"
    error = pytest.raises(ValueError, match="built from different sources")
    if change == "modify":
        library.write_text("different source")
    elif change == "add":
        library.with_name("new.rs").touch()
    elif change == "remove":
        library.unlink()
    else:
        external = tmp_path / "more"
        external.mkdir()
        (external / "new.rs").touch()
        link = library.with_name("more")
        try:
            link.symlink_to(external, target_is_directory=True)
        except OSError:
            pytest.skip("creating directory symlinks is unavailable")
        if change == "unreadable_linked_directory":
            scandir = os.scandir

            def deny_link(path):
                if os.fspath(path) == str(link):
                    raise PermissionError("cannot scan linked directory")
                return scandir(path)

            monkeypatch.setattr(os, "scandir", deny_link)
            error = pytest.raises(PermissionError, match="cannot scan linked directory")
    with error:
        native_source_digest(runtime, tmp_path)


def _archive_reports(tmp_path, manifest):
    original = json.loads(Path(__file__).with_name("comparison.json").read_bytes())
    archive = original["archives"][0]
    rank = archive["rank_sha256"]
    manifest.update(cases=[], archives=[archive], outcomes=original["outcomes"])
    files = []
    for label in ("base", "source", "wheel"):
        version = "base" if label == "base" else "source"
        points = [
            {"benchmark_id": p["benchmark_id"], "phase": p["phase"], "seconds": p[label + "_seconds"]}
            for p in reversed(archive["points"])
        ]
        report = {
            "mode": "installed" if label == "wheel" else "source",
            **{
                f"{name}_sha256": manifest[f"{version}_{name}_sha256"]
                for name in ("database", "validator", "native_source")
            },
            "wheel_sha256": manifest["release_wheel_sha256"],
            "cases": {},
            "archives": {
                rank: {
                    **archive,
                    "aggregate_cell": original["outcomes"][archive["aggregate_cell"][label]],
                    "points": points,
                }
            },
        }
        path = tmp_path / (label + ".json")
        path.write_text(json.dumps(report))
        files.append(path)
    return archive, files


@pytest.mark.parametrize(
    ("roles", "cell", "error"),
    [
        (("base",), {"rows": 1}, "base aggregate_cell"),
        (("source",), {"rows": 1}, "^source aggregate_cell"),
        (("wheel",), {"rows": 1}, "^wheel aggregate_cell"),
        (("source", "wheel"), {"rows": True}, "invalid source"),
        (("source", "wheel"), {"rows": 1}, "^source aggregate_cell"),
        (("source", "wheel"), {"reject": "different producer failure"}, "^source aggregate_cell"),
        ((), None, None),
    ],
)
def test_assemble_checks_archived_publication_results(tmp_path, manifest, roles, cell, error):
    archive, files = _archive_reports(tmp_path, manifest)
    original = manifest["outcomes"][archive["aggregate_cell"]["base"]]
    for role in roles:
        path = tmp_path / (role + ".json")
        report = json.loads(path.read_bytes())
        report["archives"][archive["rank_sha256"]]["aggregate_cell"] = cell
        path.write_text(json.dumps(report))
    output = tmp_path / "comparison.json"
    if error:
        with pytest.raises(ValueError, match=error):
            assemble(manifest, files, output)
        assert not output.exists()
    else:
        assemble(manifest, files, output)
        result = json.loads(output.read_bytes())
        cells = result["archives"][0]["aggregate_cell"]
        assert result["outcomes"][cells["base"]] == original
        assert result["outcomes"][cells["source"]] == result["outcomes"][cells["wheel"]] == original


@pytest.mark.parametrize("role", ["base", "source", "wheel", "reference"])
@pytest.mark.parametrize("change", ["missing", "extra", "duplicate", "phase", "time", "boolean_id"])
def test_assemble_requires_each_archived_median_once_in_every_role(tmp_path, manifest, role, change):
    archive, files = _archive_reports(tmp_path, manifest)
    rank = archive["rank_sha256"]
    if role == "reference":
        points = archive["points"]
        seconds_key = "base_seconds"
    else:
        path = tmp_path / (role + ".json")
        report = json.loads(path.read_bytes())
        points = report["archives"][rank]["points"]
        seconds_key = "seconds"
    if change == "missing":
        points.pop()
    elif change == "extra":
        points.append(dict(points[0], benchmark_id=123))
    elif change == "duplicate":
        points.append(dict(points[0], **{seconds_key: 123.456}))
    elif change == "phase":
        points[0]["phase"] = "decode" if points[0]["phase"] == "prefill" else "prefill"
    elif change == "time":
        points[0][seconds_key] = 123.456
    else:
        points[0]["benchmark_id"] = bool(points[0]["benchmark_id"])
    if role != "reference":
        path.write_text(json.dumps(report))
    output = tmp_path / "comparison.json"
    with pytest.raises(ValueError, match="benchmark IDs, phases or medians"):
        assemble(manifest, files, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("file", "field"),
    [
        ("glm53flash_prefix_scheduler.py", "overlay_sha256"),
        ("runtime-source-sha256.json", "runtime_source_manifest_sha256"),
    ],
)
@pytest.mark.parametrize("missing", [False, True])
def test_archive_requires_both_staged_producer_files(tmp_path, file, field, missing):
    cell = tmp_path / "cells" / "test"
    rank = cell / "raw/node0000/benchmark.json"
    stage = cell / "slurm-runtime"
    stage.mkdir(parents=True)
    for name in ("glm53flash_prefix_scheduler.py", "runtime-source-sha256.json"):
        (stage / name).write_text(name)
    producer = {
        "overlay_sha256": digest(b"glm53flash_prefix_scheduler.py"),
        "runtime_source_manifest_sha256": digest(b"runtime-source-sha256.json"),
    }
    if missing:
        (stage / file).unlink()
        with pytest.raises(FileNotFoundError, match=file):
            archive_provenance(rank, {}, producer)
    else:
        producer[field] = digest(b"different")
        with pytest.raises(ValueError, match="staged GLM producer differs"):
            archive_provenance(rank, {}, producer)


@pytest.mark.parametrize("case", replay.review_inputs()["cases"], ids=lambda case: case["id"])
def test_review_histories_have_the_labelled_request_assignment(case):
    scene = replay.review_inputs()["scenarios"][case["scenario"]]
    assert replay.review_oracle(scene, case["prefill_length_variances"]) == (case["expected"] == "accept")


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("", ""),
        ("different-inputs", "does not measure"),
        ("changed-original-variances", "original inputs differ from the historical reference"),
        ("changed-original-scenario", "original inputs differ from the historical reference"),
        ("different-original-report", "wheel report does not measure the original inputs"),
        ("missing-original-report", "base report does not measure the original inputs"),
        ("missing-wheel-case", "missing, repeated or unexpected"),
        ("wrong-original-base", "original cases differ from the measured base"),
        ("wrong-old-result", "historical base"),
        ("source-only-rejection", "source and installed wheel results differ"),
        ("false-publication", "expected reject"),
        ("wrong-rejection", "expected recorded rejection"),
        ("invented-variance-rejection", "expected recorded rejection"),
        ("altered-valid-row", "changed its retained timing row"),
        ("unexplained-original-change", "needs an explanation"),
        ("stale-original-diagnostic", "differs from its recorded continuation rejection"),
        ("stale-review-diagnostic", "expected recorded rejection"),
    ],
)
def test_golden_diff_binds_measured_results_and_labels(fault, error):
    controls = replay.review_inputs()
    original = {name: controls["outcomes"][key] for name, key in controls["reference_cases"].items()}
    manifest = json.loads(Path(replay.__file__).with_name("comparison.json").read_bytes())
    original_base = {case["id"]: manifest["outcomes"][case["base"]] for case in manifest["cases"]}
    before = replay.historical_outcomes(controls, "base")
    older = replay.historical_outcomes(controls, "corrected")
    after = {name: replay.current_outcome(controls, name, row) for name, row in older.items()}
    current = {name: replay.current_outcome(controls, name, row) for name, row in original.items()}
    runs = {
        role: {
            "cases": (original_base if role == "base" else current).copy(),
            "review_cases": rows.copy(),
            "review_inputs_sha256": controls["measured_inputs_sha256"],
            "original_inputs_sha256": controls["original_inputs_sha256"],
        }
        for role, rows in (("base", before), ("source", after), ("wheel", after))
    }
    impossible = "third-copy-missing"
    feasible = "third-copy-present"
    if fault == "different-inputs":
        runs["source"]["review_inputs_sha256"] = "0" * 64
    elif fault == "changed-original-variances":
        case = manifest["cases"][0]
        case["prefill_length_variances"] = manifest["cases"][1]["prefill_length_variances"]
        assert replay.oracle(manifest["scenarios"][case["scenario"]], case["prefill_length_variances"])
    elif fault == "changed-original-scenario":
        manifest["scenarios"]["parked-0-unique"]["seeds"][0] = 16
    elif fault == "different-original-report":
        runs["wheel"]["original_inputs_sha256"] = "0" * 64
    elif fault == "missing-original-report":
        del runs["base"]["original_inputs_sha256"]
    elif fault == "missing-wheel-case":
        del runs["wheel"]["review_cases"][impossible]
    elif fault == "wrong-original-base":
        runs["base"]["cases"][next(iter(original))] = {"reject": "unmeasured historical result"}
    elif fault == "wrong-old-result":
        runs["base"]["review_cases"][impossible] = after[impossible]
    elif fault == "source-only-rejection":
        runs["source"]["review_cases"][impossible] = before[impossible]
    elif fault:
        for role in ("source", "wheel"):
            rows = runs[role]["review_cases"]
            if fault == "false-publication":
                rows[impossible] = before[impossible]
            elif fault == "wrong-rejection":
                rows[impossible] = {"reject": "manifest missing"}
            elif fault == "invented-variance-rejection":
                rows[impossible] = {"reject": "GLM rejected prefill variance with an unmeasured diagnostic"}
            elif fault == "altered-valid-row":
                rows[feasible] = {**before[feasible], "row_sha256": "0" * 64}
            elif fault == "unexplained-original-change":
                runs[role]["cases"][next(iter(original))] = {"reject": "changed"}
            elif fault == "stale-original-diagnostic":
                name = next(name for name in original if current[name] != original[name])
                runs[role]["cases"][name] = original[name]
            elif fault == "stale-review-diagnostic":
                rows["single-slot-256-256"] = older["single-slot-256-256"]

    if error:
        with pytest.raises(ValueError, match=error):
            replay.golden_diff(manifest, controls, runs, lambda row: row)
    else:
        report = replay.golden_diff(manifest, controls, runs, lambda row: row)
        assert report["original_cases"] == 112
        changes = report["changed_cases"]
        assert len(changes) == 5
        assert all(c["reference"] == original[c["id"]] and c["source"] == current[c["id"]] for c in changes)
        revised = [row for row in report["review_cases"] if "diagnostic_change" in row]
        assert {row["id"] for row in revised} == {"single-slot-256-256", "later-160-256-256"}
        assert all(row["corrected"] == older[row["id"]] and row["source"] == after[row["id"]] for row in revised)
        assert len(report["review_cases"]) == 15
        entry = next(row for row in report["review_cases"] if row["id"] == impossible)
        assert "row_sha256" in entry["public"]
        assert entry["source"] == entry["wheel"] == after[impossible]
