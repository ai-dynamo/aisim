# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import time
import zipfile
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.e2e_accuracy.fetch_accuracy_measurements as fetch
import scripts.e2e_accuracy.run_e2e_accuracy as campaign
import scripts.pages.build_pages_site as pages
import scripts.pages.prepare_e2e_accuracy_pages as publish


def legacy_manifest():
    return {
        "max_age_days": 180,
        "minimum_free_bytes": 35000000000,
        "parts": [
            {
                "name": "inferencex-2026-09-14.dump.zst.part00",
                "sha256": "6cd2b2e7e8cd1386d59717a45f8a30af2ff6c21fd975185b5d713cb073720c9a",
                "size": 1992294400,
            }
        ],
        "release_tag": "db-dump/2026-09-14",
        "schema_version": 1,
        "selection_policy": "gym-resolved-config-v2",
    }


def copy_fixture():
    return "\n".join(
        [
            "SELECT malicious_function();",  # Parser never evaluates SQL.
            'COPY public.configs (id, model, disagg, "precision") FROM stdin;',
            "1\tname\\twith\\nwhitespace\\\\end\tf\tfp8",
            r"\.",
            "COPY public.benchmark_results (id, metrics, error) FROM stdin;",
            '1\t{"mean_ttft": 0.1}\t\\N',
            r"\.",
            "COPY public.workflow_runs (id, date) FROM stdin;",
            "1\t2026-09-13",
            r"\.",
            "",
        ]
    )


def test_copy_reader_decodes_data_without_executing_sql():
    data = fetch.read_copy(io.StringIO(copy_fixture()))
    assert data["configs"][0] == {
        "id": 1,
        "model": "name\twith\nwhitespace\\end",
        "disagg": False,
        "precision": "fp8",
    }
    assert data["benchmark_results"][0]["error"] is None
    assert data["benchmark_results"][0]["metrics"] == {"mean_ttft": 0.1}


@pytest.mark.parametrize(
    "text",
    [
        copy_fixture().rsplit(r"\.", 1)[0],
        copy_fixture().replace("model, disagg", "model, model"),
        copy_fixture().replace("\tf\tfp8", "\tunknown\tfp8"),
        copy_fixture().replace("public.configs", "public.private_table"),
        copy_fixture().replace('"precision"', '"id"'),
        copy_fixture().replace('"precision"', '"unsupported,column"'),
    ],
)
def test_copy_reader_rejects_incomplete_or_ambiguous_data(text):
    with pytest.raises(ValueError):
        fetch.read_copy(io.StringIO(text))


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": 2},
        {"schema_version": True},
        {"schema_version": None},
        {"unexpected": 1},
        {"selection_policy": "unknown"},
        # The retired policy selected whole runs for the legacy estimate adapter.
        {"selection_policy": "latest-complete-config-run-v1"},
        {"release_tag": "../other"},
        {"max_age_days": -1},
        {"max_age_days": True},
        {"minimum_free_bytes": 0},
        {"parts": []},
        {"parts": {}},
    ],
)
def test_manifest_rejected_before_downloading_or_loading_runtime(tmp_path, change):
    manifest = legacy_manifest()
    manifest.update(change)
    output = tmp_path / "download"
    with pytest.raises(ValueError):
        fetch.fetch(manifest, output)
    assert not output.exists()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        campaign.campaign(SimpleNamespace(branch="main", commit="a" * 40, workers=1, manifest=path))


@pytest.mark.parametrize("change", [{"name": "../other"}, {"sha256": "bad"}, {"size": True}, {"size": -1}])
def test_manifest_validates_every_part_before_starting_downloads(tmp_path, change):
    manifest = legacy_manifest()
    manifest["parts"][-1].update(change)
    with pytest.raises(ValueError, match="pinned dump part"):
        fetch.fetch(manifest, tmp_path / "download")
    assert not (tmp_path / "download").exists()


def test_fetch_verifies_pinned_bytes_and_extracts_only_measurement_tables(tmp_path, monkeypatch):
    manifest = legacy_manifest()
    payload = b"pinned compressed fixture"
    manifest["parts"] = [dict(manifest["parts"][0], size=len(payload), sha256=hashlib.sha256(payload).hexdigest())]
    manifest["minimum_free_bytes"] = 1
    calls = []

    def download(url, *, timeout):
        calls.append(url)
        return io.BytesIO(payload)

    class Decompressor:
        def __init__(self, command, **kwargs):
            assert command == ["zstd", "-dc", str(tmp_path / "measurements.dump.zst")]
            self.stdout = io.BytesIO(b"archive fixture")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return 0

    def restore(command, **kwargs):
        assert command[:4] == ["pg_restore", "--data-only", "--no-owner", "--no-privileges"]
        assert command[4:-2] == [flag for table in sorted(fetch.TABLES) for flag in ("--table", table)]
        assert kwargs["check"] is True
        Path(command[-1]).write_text(
            "".join(f"COPY public.{table} (id) FROM stdin;\n1\n\\.\n" for table in sorted(fetch.TABLES))
        )

    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    monkeypatch.setattr(fetch.subprocess, "Popen", Decompressor)
    monkeypatch.setattr(fetch.subprocess, "run", restore)
    result = fetch.fetch(manifest, tmp_path)
    assert json.loads(result.read_text()) == {table: [{"id": 1}] for table in fetch.TABLES}
    assert calls == [fetch.RELEASE_ROOT + manifest["release_tag"] + "/" + manifest["parts"][0]["name"]]
    assert not (tmp_path / "measurements.dump.zst").exists()
    assert not (tmp_path / "measurements.copy").exists()


def test_missing_overlapping_and_crashed_points_fail_qualification():
    points = [{"id": "a"}, {"id": "b"}]
    success = {
        "id": "a",
        "outcome": "evaluated",
        "row": {"aisimulate_status": "success"},
    }
    failed = {"id": "b", "outcome": "evaluated", "row": {"aisimulate_status": "failed"}}
    assert len(campaign.qualify_results(points, [success, failed])) == 2
    for outcomes in (
        [success],
        [success, success],
        [success, {"id": "b", "outcome": "worker_failed"}],
        [
            {"id": "a", "outcome": "unsupported"},
            {"id": "b", "outcome": "baseline_failed"},
        ],
    ):
        with pytest.raises(ValueError):
            campaign.qualify_results(points, outcomes)


def test_point_timeout_remains_an_explicit_incomplete_campaign(monkeypatch):
    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired("point", 5)

    monkeypatch.setattr(campaign.subprocess, "run", timed_out)
    assert campaign.run_child({"id": "a"}, 5) == {
        "id": "a",
        "outcome": "worker_failed",
        "reason": "worker_failed",
    }


STORED_SUMMARY = ROOT / "tests/fixtures/e2e_accuracy_aic_summary.json"
# The packages and console entry point a stored summary records for each wheel
# layout whose legacy estimate the campaign once ran.
STORED_LAYOUTS = {
    "aisim": ({"aisim": "0.14.0"}, "aisim.legacy_cli.entrypoint:main"),
    "aisimulate": ({"aisimulate": "0.12.0"}, "aisimulate.legacy_cli.entrypoint:main"),
    "aiconfigurator": ({"aisimulate": "0.12.0"}, "aiconfigurator.main:main"),
}


def workflow_run():
    return {
        "id": 123,
        "run_attempt": 1,
        "status": "completed",
        "head_sha": "a" * 40,
        "event": "schedule",
        "head_branch": "main",
        "path": publish.WORKFLOW,
        "conclusion": "success",
        "repository": {"full_name": publish.REPO},
        "head_repository": {"full_name": publish.REPO},
    }


@pytest.fixture(params=list(STORED_LAYOUTS))
def artifact(request):
    """A summary published while the campaign still ran the legacy estimate, and its workflow run.

    The campaign no longer writes AIC results, but retained artifacts and committed
    snapshots hold them, so Pages preparation and the site builder must keep reading
    this form. The file is the output of that campaign for two fixture points.
    """
    summary = json.loads(STORED_SUMMARY.read_text())
    packages, entry_point = STORED_LAYOUTS[request.param]
    summary["snapshot"]["aisim_packages"] = packages
    summary["snapshot"]["aic_source"]["cli_entry_point"] = entry_point
    return summary, workflow_run()


def archive(summary, *, qualification=None, extra=None):
    data = campaign.encoded(summary)
    q = qualification or {
        **summary["snapshot"]["campaign"],
        "summary_sha256": hashlib.sha256(data).hexdigest(),
    }
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("summary.json", data)
        z.writestr("qualification.json", campaign.encoded(q))
        if extra:
            z.writestr(extra, "private")
    return stream.getvalue()


def test_campaign_hash_includes_nested_source_manifests(stub_campaign, tmp_path, monkeypatch):
    campaign.campaign(stub_campaign())
    before = json.loads((tmp_path / "public/summary.json").read_text())
    original_digest = campaign.digest
    monkeypatch.setattr(
        campaign, "digest", lambda path: "0" * 64 if path.parent.name == "manifests" else original_digest(path)
    )
    output = tmp_path / "changed-manifests"
    campaign.campaign(stub_campaign(output=output))
    after = json.loads((output / "summary.json").read_text())
    assert after["snapshot"]["campaign"]["driver_sha256"] != before["snapshot"]["campaign"]["driver_sha256"]


def test_pr_preview_records_actual_branch_and_cannot_publish(stub_campaign, tmp_path):
    output = tmp_path / "pr-preview"
    args = stub_campaign(output=output, branch="feature/preview", preview=True)
    campaign.campaign(args)
    text = (output / "summary.json").read_text()
    summary = pages._accuracy_summary(text, allow_preview=True)
    assert summary["snapshot"]["evaluated_revision"] == {"branch": args.branch, "commit_sha": args.commit}
    assert summary["scope"]["preview"] is True
    assert summary["snapshot"]["campaign"]["preview"] is True
    with pytest.raises(pages.PagesBuildError, match="preview is not publishable"):
        pages._accuracy_summary(text)
    with pytest.raises(ValueError):
        publish.public_contract(summary)
    with pytest.raises(ValueError):
        publish.validate_artifact(archive(summary), workflow_run())
    args.preview = False
    with pytest.raises(ValueError, match="main or release"):
        campaign.campaign(args)


def test_complete_artifact_contains_only_derived_accuracy_and_provenance(artifact):
    summary, run = artifact
    assert publish.validate_artifact(archive(summary), run) == summary
    serialized = json.dumps(summary)
    assert "silicon_ttft_ms" not in serialized
    assert "workflow_run_id" not in serialized
    assert "opaque" not in serialized
    assert summary["snapshot"]["campaign"]["selected"] == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("event", "pull_request"),
        ("head_branch", "feature"),
        ("conclusion", "failure"),
        ("path", ".github/workflows/other.yml"),
        ("run_attempt", 2),
        ("head_repository", {"full_name": "other/repo"}),
    ],
)
def test_untrusted_wrong_attempt_or_failed_producer_rejected(artifact, field, value):
    summary, run = artifact
    run[field] = value
    with pytest.raises(ValueError):
        publish.validate_artifact(archive(summary), run)


def test_publisher_accepts_public_infx_run_ids_and_rejects_invalid_links(artifact):
    summary, run = artifact
    point = summary["models"][0]["workloads"][0]["gpus"][0]["topologies"][0]["points"][0]
    point["infx_run_id"] = "26696231118"
    assert publish.validate_artifact(archive(summary), run) == summary
    for invalid in ("../123", "0", "<script>", 123):
        point["infx_run_id"] = invalid
        with pytest.raises(ValueError, match="InferenceX GitHub run ID"):
            publish.validate_artifact(archive(summary), run)


@pytest.mark.parametrize(
    "change",
    [
        "raw",
        "raw_nested",
        "incomplete",
        "mixed_revision",
        "unknown_outcome",
        "digest",
        "extra_file",
    ],
)
def test_unqualified_or_unsanitized_artifact_rejected(artifact, change):
    summary, run = artifact
    extra = None
    q = None
    if change == "raw":
        summary["raw_predictions"] = [1]
    elif change == "raw_nested":
        summary["models"][0]["workloads"][0]["gpus"][0]["topologies"][0]["points"][0]["measured"]["raw_ms"] = 42
    elif change == "incomplete":
        summary["snapshot"]["campaign"]["selected"] += 1
    elif change == "mixed_revision":
        summary["snapshot"]["campaign"]["commit_sha"] = "e" * 40
    elif change == "unknown_outcome":
        summary["snapshot"]["campaign"]["outcomes"]["worker_failed"] = 0
    elif change == "digest":
        q = {**summary["snapshot"]["campaign"], "summary_sha256": "0" * 64}
    else:
        extra = "../raw.json"
    with pytest.raises(ValueError):
        publish.validate_artifact(archive(summary, qualification=q, extra=extra), run)


@pytest.mark.parametrize("text", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'])
def test_ambiguous_json_rejected(text):
    with pytest.raises(ValueError):
        publish.strict_json(text)


def test_qualified_main_updates_catalog_and_legacy_download_together(artifact, tmp_path):
    summary, _ = artifact
    artifacts = tmp_path / "qualified"
    artifacts.mkdir()
    key = hashlib.sha256(b"main").hexdigest()[:16]
    (artifacts / (key + ".json")).write_bytes(campaign.encoded(summary))
    output = tmp_path / "site"
    fpe = tmp_path / "qualified-fpe"
    fpe.mkdir()
    fpe_index = {"files": ["example.csv"], "snapshot": {"source_sha": "a" * 40}}
    fpe_catalog = {
        "schema_version": 1,
        "default": "main",
        "branches": [{"name": "main", "path": ".", "status": "available"}],
    }
    (fpe / "index.json").write_text(json.dumps(fpe_index))
    (fpe / "branches.json").write_text(json.dumps(fpe_catalog))
    (fpe / "example.csv").write_text("System,Status\nh200_sxm,PASS\n")
    pages.build_site(ROOT, output, fpe_data_dir=fpe, accuracy_artifacts=artifacts)
    published_fpe = output / "data/fpe-support-matrix"
    assert json.loads((published_fpe / "index.json").read_text()) == fpe_index
    assert json.loads((published_fpe / "branches.json").read_text()) == fpe_catalog
    assert (published_fpe / "example.csv").read_bytes() == (fpe / "example.csv").read_bytes()
    assert json.loads((output / "e2e-accuracy/summary.json").read_text()) == summary
    catalog = json.loads((output / "e2e-accuracy/branches.json").read_text())
    entry = catalog["branches"][0]
    assert entry["status"] == "evaluated"
    assert entry["published_from_commit"] is None
    assert entry["evaluated_revision"] == summary["snapshot"]["evaluated_revision"]
    assert json.loads((output / "e2e-accuracy" / entry["summary_path"]).read_text()) == summary


@pytest.mark.parametrize("dangling", [False, True])
def test_qualified_artifact_symlinks_never_fall_back_to_committed_data(tmp_path, dangling):
    artifacts = tmp_path / "qualified"
    artifacts.mkdir()
    target = tmp_path / "target.json"
    if not dangling:
        target.write_text("{}")
    (artifacts / (publish.artifact_key("main") + ".json")).symlink_to(target)
    with pytest.raises(pages.PagesBuildError, match="qualified accuracy summary cannot be a symlink"):
        pages.build_site(ROOT, tmp_path / "site", accuracy_artifacts=artifacts)


@pytest.mark.parametrize("content", ["not-json", "{}", "directory", "bad-models"])
def test_invalid_qualified_artifacts_use_pages_error_contract(artifact, tmp_path, content):
    summary, _ = artifact
    artifacts = tmp_path / "qualified"
    artifacts.mkdir()
    path = artifacts / (publish.artifact_key("main") + ".json")
    if content == "directory":
        path.mkdir()
    else:
        if content == "bad-models":
            summary["models"] = None
            content = json.dumps(summary)
        path.write_text(content)
    with pytest.raises(pages.PagesBuildError, match="invalid qualified accuracy artifact") as caught:
        pages.build_site(ROOT, tmp_path / "site", accuracy_artifacts=artifacts)
    assert isinstance(caught.value.__cause__, (OSError, ValueError, KeyError, TypeError))


def test_invalid_gpu_count_exclusions_survive_publication_validation(artifact):
    summary, run = artifact
    summary["snapshot"]["campaign"]["measurement_filter_counts"]["invalid_gpu_count"] = 2
    summary["snapshot"]["campaign"]["exclusion_reasons"]["adapter_topology_mismatch"] = 0
    assert publish.validate_artifact(archive(summary), run) == summary


def test_nightly_accuracy_is_independent_from_release_staging_and_keeps_preview_artifacts_separate():
    workflow = yaml.load(
        (ROOT / ".github/workflows/e2e-accuracy.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    assert workflow["on"]["schedule"] == [{"cron": "17 10 * * *"}]
    assert "workflow_run" not in workflow["on"]
    assert "pull_request" not in workflow["on"]
    matrix = workflow["jobs"]["branches"]
    assert matrix["strategy"]["fail-fast"] == "false"
    assert matrix["strategy"]["max-parallel"] == "2"
    assert matrix["strategy"]["matrix"] == "${{ fromJSON(needs.resolve.outputs.matrix) }}"
    assert matrix["uses"] == "./.github/workflows/e2e-accuracy-branch.yml"
    workflow = yaml.load((ROOT / matrix["uses"]).read_text(), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"workflow_call"}
    assert workflow["permissions"] == {"contents": "read", "actions": "read"}
    for job in workflow["jobs"].values():
        assert job.get("permissions", workflow["permissions"]) == {"contents": "read", "actions": "read"}
    assert "continue-on-error" not in workflow["jobs"]["campaign"]
    assert workflow["jobs"]["campaign"]["needs"] == ["wheel", "shards"]
    shards = workflow["jobs"]["shards"]
    assert shards["needs"] == ["wheel", "measurements"]
    assert shards["strategy"] == {"fail-fast": "false", "max-parallel": "4", "matrix": {"shard": ["0", "1", "2", "3"]}}
    assert "continue-on-error" not in shards
    predictor = next(
        step for step in shards["steps"] if step.get("name") == "Run the replay predictions for this shard"
    )
    prepare_op_data = next(step for step in shards["steps"] if step.get("id") == "op_latency")
    assert shards["steps"].index(prepare_op_data) < shards["steps"].index(predictor)
    assert prepare_op_data["env"]["AISIM_DATA_OFFLINE"] == "1"
    assert predictor["env"]["AISIM_E2E_SYSTEMS_ROOT"] == "${{ steps.op_latency.outputs.systems_root }}"
    assert '--shard-index "${SHARD_INDEX}" --shard-count 4' in predictor["run"]
    assert "--workers 2" in predictor["run"]
    assert any(step.get("run", "").startswith("test -s ") for step in shards["steps"])
    assert not any("fetch_accuracy_measurements.py" in step.get("run", "") for step in shards["steps"])
    assert any(
        "fetch_accuracy_measurements.py" in step.get("run", "") for step in workflow["jobs"]["measurements"]["steps"]
    )
    assert workflow["jobs"]["campaign"]["name"] == "Qualify E2E accuracy (${{ inputs.artifact_key }})"
    uploads = [s for s in workflow["jobs"]["campaign"]["steps"] if "upload-artifact@" in s.get("uses", "")]
    assert len(uploads) == 1 and "if" not in uploads[0]
    assert uploads[0]["with"]["overwrite"] == "true"
    assert (
        uploads[0]["with"]["name"]
        == "${{ inputs.preview && 'e2e-accuracy-preview' || 'e2e-accuracy-web' }}-${{ inputs.artifact_key }}"
    )
    shard_uploads = [step for step in shards["steps"] if "upload-artifact@" in step.get("uses", "")]
    assert len(shard_uploads) == 3
    assert all("-encrypted/" in step["with"]["path"] for step in shard_uploads)
    measurement_uploads = [
        s for s in workflow["jobs"]["measurements"]["steps"] if "upload-artifact@" in s.get("uses", "")
    ]
    assert len(measurement_uploads) == 1
    assert measurement_uploads[0]["with"]["path"].endswith("accuracy-measurements-encrypted/")
    assert matrix["secrets"]["HF_READ_AISIM_INFX_CACHE"] == "${{ secrets.HF_READ_AISIM_INFX_CACHE }}"
    assert workflow["on"]["workflow_call"]["secrets"]["HF_READ_AISIM_INFX_CACHE"]["required"] == "true"
    assert (
        shard_uploads[0]["with"]["name"] == "e2e-accuracy-results-${{ inputs.artifact_key }}-shard-${{ matrix.shard }}"
    )
    assert all(step["with"]["overwrite"] == "true" for step in shard_uploads)
    assert shard_uploads[1]["if"] == "always()"
    assert shard_uploads[1]["with"]["path"] == "${{ runner.temp }}/accuracy-evidence-encrypted/results.jsonl.enc"
    assert shard_uploads[2]["if"] == "always() && inputs.preview"
    assert (
        shard_uploads[2]["with"]["name"]
        == "e2e-accuracy-preview-evidence-${{ inputs.artifact_key }}-shard-${{ matrix.shard }}"
    )
    assert shard_uploads[2]["with"]["path"] == "${{ runner.temp }}/accuracy-evidence-encrypted/"
    wheel_upload = next(
        s
        for s in workflow["jobs"]["wheel"]["steps"]
        if s.get("uses", "").endswith("/wheel-storage") and s["with"]["mode"] == "upload"
    )
    assert wheel_upload["with"]["mode"] == "upload"
    assert wheel_upload["with"]["name"] == "e2e-accuracy-wheel-${{ inputs.artifact_key }}"
    # The container hook remaps one directory, not multiline absolute paths.
    assert uploads[0]["with"]["path"] == "${{ runner.temp }}/accuracy-public/"
    assert "actions: write" not in (ROOT / ".github/workflows/e2e-accuracy.yml").read_text()
    pages_workflow = yaml.load((ROOT / ".github/workflows/pages.yml").read_text(), Loader=yaml.BaseLoader)
    assert set(pages_workflow["on"]["workflow_run"]["workflows"]) == {
        "FPE Support Matrix",
        "Main branch nightly CI",
        "Release branch nightly CI",
        "Nightly CI",
        "E2E Accuracy Matrix",
        "FPM Accuracy Matrix",
    }
    deploy_build = next(s for s in pages_workflow["jobs"]["build"]["steps"] if "--fpe-data-dir" in s.get("run", ""))
    assert "--accuracy-artifacts" in deploy_build["run"]
    assert deploy_build["if"] == "github.event_name != 'pull_request'"
    checkout = pages_workflow["jobs"]["build"]["steps"][0]
    assert "'main'" in checkout["with"]["ref"]


@pytest.mark.parametrize(
    "previous_time,current_time,should_publish",
    [
        ("2026-09-15T09:00:00Z", "2026-09-15T09:00:00.500000+00:00", True),
        ("2026-09-15T09:00:00.500000+00:00", "2026-09-15T09:00:00Z", False),
        ("2026-09-15T11:00:00+02:00", "2026-09-15T09:00:00.500000+00:00", True),
        ("2026-09-15T09:00:00.000000+00:00", "2026-09-15T09:00:00+00:00", False),
        (None, "2026-09-15T09:00:00+00:00", True),
        ("2026-09-15", "2026-09-15T09:00:00+00:00", False),
        ("2026-09-15T09:00:00", "2026-09-15T09:00:00+00:00", False),
        ("not-a-date", "2026-09-15T09:00:00+00:00", False),
        ("", "2026-09-15T09:00:00+00:00", False),
    ],
)
def test_same_commit_publication_compares_completion_times(
    artifact,
    tmp_path,
    monkeypatch,
    previous_time,
    current_time,
    should_publish,
):
    summary, run = artifact
    run["head_sha"] = "a" * 40
    summary["snapshot"]["campaign"]["completed_at"] = current_time
    summary["snapshot"]["aisim_completed_at"] = current_time
    previous = deepcopy(summary)
    previous["snapshot"]["aisim_completed_at"] = previous_time
    responses = {
        "actions/workflows/e2e-accuracy.yml/runs?status=completed&branch=main&per_page=100": {"workflow_runs": [run]},
        "actions/runs/123": run,
        "actions/runs/123/artifacts?per_page=100&page=1": {
            "artifacts": [{"id": 7, "name": "e2e-accuracy-web", "expired": False}]
        },
        "actions/artifacts/7/zip": archive(summary),
    }
    monkeypatch.setattr(publish, "api", lambda path, **kwargs: responses[path])
    monkeypatch.setattr(publish, "ancestor", lambda *args: True)
    monkeypatch.setattr(publish.subprocess, "check_output", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        publish, "committed_accuracy", lambda *args: (json.dumps(previous), "pages/e2e-accuracy/summary.json")
    )
    output = tmp_path / "prepared"
    publish.prepare(ROOT, output)
    files = list(output.glob("*.json"))
    assert bool(files) == should_publish
    if should_publish:
        assert json.loads(files[0].read_text()) == summary


def branch_snapshot(summary, branch, commit, *, attempt=1):
    result = deepcopy(summary)
    snapshot = result["snapshot"]
    revision = {"branch": branch, "commit_sha": commit}
    snapshot["evaluated_revision"] = revision
    snapshot["aic_source"].update(revision)
    snapshot["aic_commit_sha"] = commit
    snapshot["campaign"].update(revision, run_attempt=str(attempt))
    return result


def qualification_job(run, branch, **changes):
    return {
        "name": f"E2E accuracy ({branch}) / Qualify E2E accuracy ({publish.artifact_key(branch)})",
        "run_id": run["id"],
        "head_sha": run["head_sha"],
        "status": "completed",
        "conclusion": "success",
        **changes,
    }


def publication_api(monkeypatch, run, snapshots, *, jobs=None, earlier=None):
    artifacts = [
        {
            "id": index,
            "name": "e2e-accuracy-web-" + publish.artifact_key(s["snapshot"]["campaign"]["branch"]),
            "expired": False,
        }
        for index, s in enumerate(snapshots, 1)
    ]
    responses = {
        "actions/workflows/e2e-accuracy.yml/runs?status=completed&branch=main&per_page=100": {"workflow_runs": [run]},
        f"actions/runs/{run['id']}": run,
        f"actions/runs/{run['id']}/artifacts?per_page=100&page=1": {"artifacts": artifacts},
    }
    responses.update({f"actions/artifacts/{index}/zip": archive(s) for index, s in enumerate(snapshots, 1)})
    attempts = {str(run["run_attempt"]): run, **(earlier or {})}
    for number, attempt in attempts.items():
        path = f"actions/runs/{run['id']}/attempts/{number}"
        responses[path] = attempt
        responses[path + "/jobs?per_page=100&page=1"] = {
            "jobs": (
                jobs[number]
                if jobs is not None
                else [
                    qualification_job(run, s["snapshot"]["campaign"]["branch"])
                    for s in snapshots
                    if s["snapshot"]["campaign"]["run_attempt"] == number
                ]
            )
        }
    monkeypatch.setattr(publish, "api", lambda path, **kwargs: responses[path])
    monkeypatch.setattr(publish, "ancestor", lambda *args: True)
    monkeypatch.setattr(publish.subprocess, "check_output", lambda *args, **kwargs: "release/0.12.0\n")
    monkeypatch.setattr(publish, "committed_accuracy", lambda *args: None)
    return responses


def prepared_snapshots(tmp_path):
    return {s["snapshot"]["campaign"]["branch"]: s for p in tmp_path.glob("*.json") if (s := json.loads(p.read_text()))}


@pytest.mark.parametrize("missing_ref", [False, True])
def test_committed_summary_distinguishes_absent_path_from_broken_ref(artifact, tmp_path, monkeypatch, missing_ref):
    summary, run = artifact
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.test",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--allow-empty",
            "--signoff",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    if not missing_ref:
        subprocess.run(["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", "HEAD"], check=True)
    real_check_output = subprocess.check_output
    real_committed_accuracy = publish.committed_accuracy
    publication_api(monkeypatch, run, [summary])
    monkeypatch.setattr(publish.subprocess, "check_output", real_check_output)
    monkeypatch.setattr(publish, "committed_accuracy", real_committed_accuracy)
    output = tmp_path / "prepared"
    if missing_ref:
        with pytest.raises(pages.PagesBuildError, match="cannot read accuracy branch evidence"):
            publish.prepare(repo, output)
        assert not list(output.glob("*.json"))
    else:
        publish.prepare(repo, output)
        assert prepared_snapshots(output) == {"main": summary}


def test_one_run_publishes_main_and_release_independently(artifact, tmp_path, monkeypatch):
    summary, run = artifact
    release = branch_snapshot(summary, "release/0.12.0", "e" * 40)
    output = tmp_path / "prepared"
    with monkeypatch.context() as scoped:
        publication_api(scoped, run, [summary, release])
        publish.prepare(ROOT, output)
    expected = {"main": summary, "release/0.12.0": release}
    assert prepared_snapshots(output) == expected
    original_git = pages._git
    monkeypatch.setattr(
        pages,
        "_git",
        lambda repo, *args: (
            "refs/remotes/origin/release/0.12.0" if args[0] == "for-each-ref" else original_git(repo, *args)
        ),
    )
    site = tmp_path / "site"
    pages.build_site(ROOT, site, accuracy_refs=True, accuracy_artifacts=output)
    catalog = json.loads((site / "e2e-accuracy/branches.json").read_text())
    assert {entry["branch"] for entry in catalog["branches"]} == set(expected)
    for entry in catalog["branches"]:
        assert entry["status"] == "evaluated"
        assert entry["published_from_commit"] is None
        published = json.loads((site / "e2e-accuracy" / entry["summary_path"]).read_text())
        assert published == expected[entry["branch"]]
    assert json.loads((site / "e2e-accuracy/summary.json").read_text()) == summary


def test_failed_release_does_not_block_successful_main_publication(artifact, tmp_path, monkeypatch):
    summary, run = artifact
    run["conclusion"] = "failure"
    jobs = {"1": [qualification_job(run, "main"), qualification_job(run, "release/0.12.0", conclusion="failure")]}
    publication_api(monkeypatch, run, [summary], jobs=jobs)
    output = tmp_path / "prepared"
    publish.prepare(ROOT, output)
    assert prepared_snapshots(output) == {"main": summary}


@pytest.mark.parametrize("previous_time", ["not-a-date", "2026-09-15T09:00:00"])
def test_invalid_committed_timestamp_does_not_block_other_branches(artifact, tmp_path, monkeypatch, previous_time):
    summary, run = artifact
    release = branch_snapshot(summary, "release/0.12.0", "e" * 40)
    publication_api(monkeypatch, run, [summary, release])
    previous = deepcopy(summary)
    previous["snapshot"]["aisim_completed_at"] = previous_time
    monkeypatch.setattr(
        publish,
        "committed_accuracy",
        lambda repo, ref: (json.dumps(previous), "pages/e2e-accuracy/summary.json") if ref == "origin/main" else None,
    )
    output = tmp_path / "prepared"
    publish.prepare(ROOT, output)
    assert prepared_snapshots(output) == {"release/0.12.0": release}


def test_failed_job_retry_preserves_successful_prior_attempt_with_exact_provenance(artifact, tmp_path, monkeypatch):
    summary, run = artifact
    earlier = {**run, "conclusion": "failure"}
    run["run_attempt"] = 2
    release = branch_snapshot(summary, "release/0.12.0", "e" * 40, attempt=2)
    publication_api(monkeypatch, run, [summary, release], earlier={"1": earlier})
    output = tmp_path / "prepared"
    publish.prepare(ROOT, output)
    assert prepared_snapshots(output) == {"main": summary, "release/0.12.0": release}
    assert prepared_snapshots(output)["main"]["snapshot"]["campaign"]["run_attempt"] == "1"


@pytest.mark.parametrize("change", ["failed", "missing", "duplicate", "wrong_run", "wrong_sha", "in_progress"])
def test_artifact_requires_its_own_successful_qualification_job(artifact, tmp_path, monkeypatch, change):
    summary, run = artifact
    job = qualification_job(run, "main")
    jobs = [job]
    if change == "failed":
        job["conclusion"] = "failure"
    elif change == "missing":
        jobs = [qualification_job(run, "release/0.12.0")]
    elif change == "duplicate":
        jobs.append(deepcopy(job))
    elif change == "wrong_run":
        job["run_id"] = 999
    elif change == "wrong_sha":
        job["head_sha"] = "f" * 40
    else:
        job["status"] = "in_progress"
    publication_api(monkeypatch, run, [summary], jobs={"1": jobs})
    output = tmp_path / "prepared"
    publish.prepare(ROOT, output)
    assert prepared_snapshots(output) == {}


@pytest.mark.parametrize(
    "change", ["branch_name", "duplicate_branch", "future_attempt", "wrong_run", "wrong_attempt_source"]
)
def test_matrix_artifacts_reject_ambiguous_or_misattributed_provenance(artifact, tmp_path, monkeypatch, change):
    summary, run = artifact
    if change == "future_attempt":
        summary["snapshot"]["campaign"]["run_attempt"] = "2"
    elif change == "wrong_run":
        summary["snapshot"]["campaign"]["run_id"] = "999"
    elif change == "wrong_attempt_source":
        run["run_attempt"] = 2
    responses = publication_api(
        monkeypatch, run, [summary], earlier={"1": {**run, "run_attempt": 1, "head_sha": "f" * 40}}
    )
    artifacts = responses["actions/runs/123/artifacts?per_page=100&page=1"]["artifacts"]
    if change == "branch_name":
        artifacts[0]["name"] = "e2e-accuracy-web-" + publish.artifact_key("release/0.12.0")
    elif change == "duplicate_branch":
        artifacts.append(deepcopy(artifacts[0]))
    with pytest.raises(ValueError):
        publish.prepare(ROOT, tmp_path / "prepared")


def test_matrix_publication_paginates_artifacts_and_attempt_jobs(artifact, tmp_path, monkeypatch):
    summary, run = artifact
    responses = publication_api(monkeypatch, run, [summary])
    artifacts = "actions/runs/123/artifacts?per_page=100&page="
    jobs = "actions/runs/123/attempts/1/jobs?per_page=100&page="
    responses[artifacts + "2"] = responses[artifacts + "1"]
    responses[artifacts + "1"] = {"artifacts": [{"name": "unrelated", "expired": False}] * 100}
    responses[jobs + "2"] = responses[jobs + "1"]
    responses[jobs + "1"] = {"jobs": [{"name": "unrelated"}] * 100}
    output = tmp_path / "prepared"
    publish.prepare(ROOT, output)
    assert prepared_snapshots(output) == {"main": summary}


def test_failed_prior_attempt_requires_that_attempts_successful_branch_job(artifact, tmp_path, monkeypatch):
    summary, run = artifact
    earlier = {**run, "conclusion": "failure"}
    run["run_attempt"] = 2
    publication_api(
        monkeypatch,
        run,
        [summary],
        earlier={"1": earlier},
        jobs={"1": [qualification_job(run, "main", conclusion="failure")], "2": [qualification_job(run, "main")]},
    )
    output = tmp_path / "prepared"
    publish.prepare(ROOT, output)
    assert prepared_snapshots(output) == {}


@pytest.mark.parametrize("reverse", [False, True])
def test_same_commit_campaign_selection_uses_completion_time_not_run_order(artifact, tmp_path, monkeypatch, reverse):
    summary, run = artifact
    summary["snapshot"]["campaign"]["completed_at"] = "2026-09-15T09:00:00Z"
    summary["snapshot"]["aisim_completed_at"] = "2026-09-15T09:00:00Z"
    newer = deepcopy(summary)
    newer["snapshot"]["campaign"].update(run_id="124", completed_at="2026-09-15T11:00:00.500000+02:00")
    newer["snapshot"]["aisim_completed_at"] = newer["snapshot"]["campaign"]["completed_at"]
    newer_run = {**run, "id": 124}
    responses = publication_api(monkeypatch, run, [summary])
    runs = [run, newer_run]
    responses["actions/workflows/e2e-accuracy.yml/runs?status=completed&branch=main&per_page=100"]["workflow_runs"] = (
        runs[::-1] if reverse else runs
    )
    responses.update(
        {
            "actions/runs/124": newer_run,
            "actions/runs/124/artifacts?per_page=100&page=1": {
                "artifacts": [{"id": 2, "name": "e2e-accuracy-web-" + publish.artifact_key("main"), "expired": False}],
            },
            "actions/artifacts/2/zip": archive(newer),
            "actions/runs/124/attempts/1/jobs?per_page=100&page=1": {"jobs": [qualification_job(newer_run, "main")]},
        }
    )
    output = tmp_path / "prepared"
    publish.prepare(ROOT, output)
    assert prepared_snapshots(output) == {"main": newer}


@pytest.mark.parametrize(
    "counts", [[], {"adapter_unsupported": -1}, {"adapter_unsupported": "1"}, {"adapter_unsupported": True}]
)
def test_invalid_exclusion_counts_cannot_publish(artifact, counts):
    summary, run = artifact
    summary["snapshot"]["campaign"]["exclusion_reasons"] = counts
    with pytest.raises(ValueError):
        publish.validate_artifact(archive(summary), run)


@pytest.fixture
def latest_dump(monkeypatch):
    template = legacy_manifest()
    tag = "db-dump/2026-09-28"
    name = "inferencex-2026-09-28.dump.zst.part00"
    checksum = "a" * 64
    payload = f"{checksum}  {name}\n".encode()
    releases = [
        {"id": 1, "tag_name": template["release_tag"]},
        {"id": 2, "tag_name": tag},
        {"id": 3, "tag_name": "inferencex-skills-v1.0.0"},
        {"id": 4, "tag_name": "db-dump/2026-09-30", "draft": True},
        {"id": 5, "tag_name": "db-dump/2026-09-29", "prerelease": True},
    ]
    assets = [
        {"name": name, "size": 40_000_000_000, "digest": "sha256:" + checksum, "state": "uploaded"},
        {
            "name": "SHA256SUMS",
            "size": len(payload),
            "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
            "state": "uploaded",
        },
    ]

    def items(path):
        if path == "releases":
            return releases
        assert path == "releases/2/assets"
        return assets

    def download(url, timeout):
        assert url == fetch.RELEASE_ROOT + tag + "/SHA256SUMS"
        assert timeout == 120
        return io.BytesIO(payload)

    monkeypatch.setattr(fetch, "release_items", items)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    return template, releases, assets


def test_latest_dump_freezes_dated_release_checksums_and_disk_budget(latest_dump):
    template, _, _ = latest_dump
    original = deepcopy(template)
    manifest = fetch.resolve_latest_manifest(template)
    assert template == original
    assert manifest["release_tag"] == "db-dump/2026-09-28"
    assert manifest["parts"] == [
        {"name": "inferencex-2026-09-28.dump.zst.part00", "size": 40_000_000_000, "sha256": "a" * 64}
    ]
    assert manifest["minimum_free_bytes"] == 50_000_000_000
    assert manifest["selection_policy"] == template["selection_policy"]
    assert manifest["max_age_days"] == template["max_age_days"]


@pytest.mark.parametrize(
    "damage",
    ["missing_part", "missing_checksums", "digest", "checksum_digest", "uploading", "extra_part", "duplicate", "gap"],
)
def test_incomplete_latest_dump_fails_without_falling_back(latest_dump, damage):
    template, _, assets = latest_dump
    if damage == "missing_part":
        assets.pop(0)
    elif damage == "missing_checksums":
        assets.pop()
    elif damage == "digest":
        assets[0]["digest"] = None
    elif damage == "checksum_digest":
        assets[1]["digest"] = "sha256:" + "b" * 64
    elif damage == "uploading":
        assets[0]["state"] = "new"
    elif damage == "extra_part":
        assets.append({**assets[0], "name": assets[0]["name"].replace("part00", "part01")})
    elif damage == "duplicate":
        assets.append(assets[0])
    else:
        assets[0]["name"] = assets[0]["name"].replace("part00", "part01")
    with pytest.raises(ValueError):
        fetch.resolve_latest_manifest(template)


def test_latest_dump_requires_a_published_database_release(latest_dump):
    template, releases, _ = latest_dump
    releases[:] = [release for release in releases if release["id"] > 2]
    with pytest.raises(ValueError, match="no published database dump"):
        fetch.resolve_latest_manifest(template)


def test_release_metadata_paginates_and_authenticates_only_api_requests(monkeypatch):
    requests = []
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    def download(request, timeout):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer test-token"
        assert request.full_url.startswith("https://api.github.com/repos/SemiAnalysisAI/InferenceX-app/releases?")
        assert timeout == 120
        return io.BytesIO(json.dumps([{"id": 1}] * 100 if len(requests) == 1 else [{"id": 2}]).encode())

    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    assert len(fetch.release_items("releases")) == 101
    assert requests[0].full_url.endswith("page=1")
    assert requests[1].full_url.endswith("page=2")


@pytest.mark.parametrize("first", [b"short", b"broken", OSError("connection reset")])
def test_dump_part_retry_preserves_previous_parts(monkeypatch, first):
    payload = b"valid!"
    part = {"name": "part00", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    responses = iter([first, payload])

    def download(url, timeout):
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return io.BytesIO(value)

    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    target = io.BytesIO(b"previous part")
    target.seek(0, 2)
    fetch.download_part("https://example.invalid/part", part, target)
    assert target.getvalue() == b"previous part" + payload


def test_dump_part_retry_fails_closed_after_three_attempts(monkeypatch):
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(b"corrupt")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    target = io.BytesIO(b"previous part")
    target.seek(0, 2)
    with pytest.raises(ValueError, match="received 7/7 bytes"):
        fetch.download_part("https://example.invalid/part", {"name": "part00", "size": 7, "sha256": "a" * 64}, target)
    assert len(calls) == 3
    assert target.getvalue() == b"previous part"


@pytest.mark.parametrize(
    "application,other_files",
    [
        ("aisim", ["aisim_core/__init__.py"]),
        # Released wheels also ship the legacy command and its adapter.
        ("aisim", ["aisim/legacy_cli/api.py", "aisim/sdk/config_adapter/__init__.py"]),
        ("aisimulate", ["aisimulate/legacy_cli/api.py", "aisimulate/sdk/config_adapter/__init__.py"]),
        ("aisimulate", ["aiconfigurator/cli/api.py", "aiconfigurator/sdk/config_adapter/__init__.py"]),
    ],
)
def test_wheel_identity_checks_runtime_bytes_and_imports(tmp_path, monkeypatch, application, other_files):
    members = {f"{application}/_runtime.py": b"runtime", f"{application}/runner.py": b"runner"}
    members.update(dict.fromkeys(other_files, b"packaged"))
    wheel = tmp_path / "test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    dist = SimpleNamespace(locate_file=lambda name: tmp_path / name, version="test", metadata={"Name": application})
    monkeypatch.setattr(campaign, "installed_distribution", lambda: dist)
    imported = []
    outside = []

    def load(name):
        imported.append(name)
        root = tmp_path.parent if name in outside else tmp_path
        return SimpleNamespace(__file__=str(root / (name.replace(".", "/") + ".py")))

    monkeypatch.setattr(campaign.importlib, "import_module", load)
    # The identity is the wheel and its package; only the replay runtime is imported.
    assert campaign.wheel_identity(wheel) == {
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "packages": {application: "test"},
    }
    assert imported == [f"{application}._runtime", f"{application}.runner"]
    # Every packaged file is compared, including files the campaign never imports.
    for name, content in members.items():
        (tmp_path / name).write_bytes(b"tampered")
        with pytest.raises(ValueError, match="differs from qualified wheel"):
            campaign.wheel_identity(wheel)
        (tmp_path / name).write_bytes(content)
    for name in imported[:2]:
        outside[:] = [name]
        with pytest.raises(ValueError, match="resolved outside installed wheel"):
            campaign.wheel_identity(wheel)


@pytest.mark.parametrize("systems_root", [None, "", "composed"])
def test_point_mode_applies_systems_root_before_prediction(tmp_path, monkeypatch, systems_root):
    pytest.importorskip("aisim._runtime")
    pytest.importorskip("aisim_core.sdk.perf_database")
    original_root = tmp_path / "original"
    original_root.mkdir()
    composed_root = tmp_path / "composed"
    composed_root.mkdir()
    if systems_root is None:
        monkeypatch.delenv("AISIM_E2E_SYSTEMS_ROOT", raising=False)
    else:
        monkeypatch.setenv("AISIM_E2E_SYSTEMS_ROOT", str(composed_root) if systems_root else "")

    # Point mode redirects native stdout/stderr descriptors. Isolate that in a
    # child process while exercising the installed database's real path setter.
    program = """
import os
import sys
from aisim_core.sdk import perf_database
from scripts.e2e_accuracy import run_e2e_accuracy as campaign

original_root = sys.argv[1]
systems_root = os.environ.get("AISIM_E2E_SYSTEMS_ROOT")
perf_database.set_systems_paths([original_root])
set_paths = perf_database.set_systems_paths
calls = []

def record_paths(paths):
    calls.append(paths)
    set_paths(paths)

def predict(point):
    assert point == {"id": "test-point"}
    assert calls == ([[systems_root]] if systems_root else [])
    assert perf_database.get_systems_paths() == [systems_root or original_root]
    print("private predictor diagnostics")
    return {"id": point["id"], "outcome": "success"}

perf_database.set_systems_paths = record_paths
campaign.predict_resolved_point = predict
sys.argv = ["run_e2e_accuracy.py", "point"]
campaign.main()
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(original_root)],
        cwd=ROOT,
        input=json.dumps({"id": "test-point"}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == campaign.encoded({"id": "test-point", "outcome": "success"}).decode()
    assert result.stderr == ""


def test_publication_rejects_unknown_baseline_entry_point(artifact):
    summary, run = artifact
    summary["snapshot"]["aic_source"]["cli_entry_point"] = "foreign.main:main"
    with pytest.raises(ValueError, match="baseline entry point"):
        publish.validate_artifact(archive(summary), run)


@pytest.mark.parametrize("status", ["failed", "unsupported"])
def test_publication_checks_aic_success_count_against_point_statuses(artifact, status):
    summary, _ = artifact
    model = summary["models"][0]
    workload = model["workloads"][0]
    gpu = workload["gpus"][0]
    topology = gpu["topologies"][0]
    point = topology["points"][0]
    point["aic_status"] = status
    point["aic"] = dict.fromkeys(point["aic"])
    point["aic"]["unavailable_metrics"] = dict.fromkeys(
        ("ttft_ms", "tpot_ms", "e2e_ms", "output_per_gpu", "total_per_gpu", "interactivity_tok_s"),
        "prediction_failed",
    )
    with pytest.raises(pages.PagesBuildError, match="AIC point count"):
        pages._accuracy_summary(json.dumps(summary))
    for item in (summary["totals"], model, workload, gpu, topology):
        item["aic"]["points"] -= 1
    summary["totals"]["by_configuration_quality"]["not_recorded"]["aic"]["points"] -= 1
    assert pages._accuracy_summary(json.dumps(summary)) == summary


@pytest.mark.parametrize("output", [None, 0, -1, float("nan"), 400])
def test_campaign_does_not_infer_measured_output_from_total(monkeypatch, source_package, output):
    stub_wheel(monkeypatch)
    point = resolved_point()
    point["benchmark"]["metrics"].update(tput_per_gpu=300, output_throughput=output)
    row = campaign.predict_resolved_point(point)["row"]
    assert row["aisimulate_total_gpus"] == 4
    assert row["silicon_total_per_gpu"] == 300
    assert row["silicon_output_per_gpu"] == (100 if output == 400 else None)


def test_publication_accepts_failure_details_but_rejects_success_errors(artifact):
    summary, run = artifact
    model = summary["models"][0]
    workload = model["workloads"][0]
    gpu = workload["gpus"][0]
    topology = gpu["topologies"][0]
    failed = topology["points"][0]
    failed["status"] = "failed"
    failed["aisim"] = dict.fromkeys(failed["aisim"])
    failed["aisim"]["unavailable_metrics"] = dict.fromkeys(
        ("ttft_ms", "tpot_ms", "e2e_ms", "output_per_gpu", "total_per_gpu", "interactivity_tok_s"), "prediction_failed"
    )
    for item in (summary["totals"], model, workload, gpu, topology):
        item["aisim"]["points"] -= 1
        item["aisim"]["status_counts"]["success"] -= 1
        item["aisim"]["status_counts"]["failed"] += 1
    summary["totals"]["by_configuration_quality"]["not_recorded"]["aisim"]["points"] -= 1
    failed["aisim_error"] = "ValueError: no KV budget"
    assert publish.validate_artifact(archive(summary), run) == summary
    success = topology["points"][1]
    success["aisim_error"] = "stale failure"
    with pytest.raises(pages.PagesBuildError, match="AISim error detail"):
        publish.validate_artifact(archive(summary), run)
    del success["aisim_error"]
    for invalid in (42, "", "x" * 2049):
        failed["aisim_error"] = invalid
        with pytest.raises(pages.PagesBuildError, match="AISim error detail"):
            publish.validate_artifact(archive(summary), run)


@pytest.mark.parametrize(
    "entry", ["aiconfigurator.main:main", "aisim.legacy_cli.entrypoint:main", None, "foreign.main:main", 42]
)
def test_site_builder_validates_baseline_entry_point(artifact, tmp_path, entry):
    summary, _ = artifact
    summary["snapshot"]["aic_source"]["cli_entry_point"] = entry
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary))
    if entry in ("aiconfigurator.main:main", "aisim.legacy_cli.entrypoint:main"):
        pages._accuracy_summary(path.read_text())
    else:
        with pytest.raises(pages.PagesBuildError, match="legacy AIC CLI source"):
            pages._accuracy_summary(path.read_text())
    del summary["snapshot"]["aic_source"]["cli_entry_point"]
    path.write_text(json.dumps(summary))
    pages._accuracy_summary(path.read_text())


def expert_parallel_point():
    return {
        "id": "ep-point",
        "config": {
            "id": 202,
            "hardware": "b200",
            "framework": "vllm",
            "model": "dsr1",
            "precision": "fp4",
            "spec_method": "none",
            "disagg": False,
            "is_multinode": False,
            "decode_tp": 4,
            "decode_ep": 4,
            "decode_dp_attention": False,
            "decode_num_workers": 0,
            "num_decode_gpu": 16,
        },
        "benchmark": {
            "id": 1,
            "isl": 1024,
            "osl": 128,
            "conc": 64,
            "metrics": {"mean_ttft": 0.5, "mean_tpot": 0.02},
        },
    }


@pytest.fixture
def source_package(monkeypatch):
    # Pages installs only its pinned Python dependencies, not an AISim wheel.
    # The replay contracts are pure Python; the runner is stubbed below.
    existing_modules = set(sys.modules)
    monkeypatch.syspath_prepend(str(ROOT / "python" / "aisim" / "src"))
    try:
        yield
    finally:
        # Do not make later Pages tests mistake source imports for an installed
        # wheel with a native runtime, after monkeypatch restores sys.path.
        for name in set(sys.modules) - existing_modules:
            if name.split(".")[0] in {"aisim", "aisimulate", "aisim_core", "aisimulate_core"}:
                sys.modules.pop(name, None)


def resolved_point(framework="vllm", disagg=False):
    point = expert_parallel_point()
    point["config"].update(framework=framework, disagg=disagg)
    backend = "trtllm" if framework == "trt" else framework
    memory_key = {
        "vllm": "gpu_memory_utilization",
        "sglang": "mem_fraction_static",
        "trtllm": "free_gpu_memory_fraction",
    }[backend]
    role = {
        "framework_version": "source-1.0",
        "topology": {"tp": 4, "pp": 1, "attention_dp": 1, "moe_tp": 1, "moe_ep": 4, "workers": 1},
        "args": {
            "block_size": 16,
            "max_num_seqs": 48,
            "max_num_batched_tokens": 16384,
            memory_key: 0.85,
            "enable_prefix_caching": True,
            "enable_chunked_prefill": False,
            "max_model_len": 32768,
            "kv_cache_dtype": "fp8_e4m3",
        },
        "quantization": {"gemm": "nvfp4", "moe": "nvfp4", "evidence": {"gemm_profile_is_explicit": True}},
    }
    point["source_row"] = {"head_sha": "a" * 40}
    point["deployment"] = {
        "schema_version": "resolved-deployment/1",
        "configuration_quality": "verified",
        "backend": backend,
        "system": "b200_sxm",
        "model_path": "source/checkpoint",
        "roles": {"prefill": deepcopy(role), "decode": role} if disagg else {"aggregated": role},
        "workload": {
            "isl": 1024,
            "osl": 128,
            "concurrency": 64,
            "request_count": 192,
            "random_range_ratio": 0.5,
            "benchmark_controls": {"seed": 47},
        },
    }
    return point


def resolved_tables():
    point = resolved_point()
    config = point["config"]
    config.update(prefill_tp=1, prefill_ep=1, prefill_dp_attention=False, prefill_num_workers=0, num_prefill_gpu=0)
    bench = point["benchmark"]
    bench.update(
        config_id=config["id"], workflow_run_id=1, date="2026-09-28", image="source-image", benchmark_type="single_turn"
    )
    return {
        "configs": [config],
        "benchmark_results": [bench],
        "workflow_runs": [{"id": 1, "head_sha": "a" * 40, "github_run_id": 100, "run_attempt": 2}],
    }


@pytest.mark.parametrize("resolution_stage", [None, "checkpoint_revision", "mtp_acceptance_missing"])
def test_resolved_campaign_publishes_replay_and_counts_unresolved_points(stub_campaign, monkeypatch, resolution_stage):
    data = resolved_tables()
    if resolution_stage:
        data["benchmark_results"].append({**data["benchmark_results"][0], "id": 2, "conc": 128})
        if resolution_stage == "mtp_acceptance_missing":
            data["configs"].append({**data["configs"][0], "id": "hf:mtp", "spec_method": "mtp"})
            data["benchmark_results"][-1]["config_id"] = "hf:mtp"
    args = stub_campaign()
    args.tables.write_text(json.dumps(data))
    monkeypatch.setattr(
        campaign,
        "resolve_points",
        lambda points, *_, **kwargs: [
            {
                **point,
                "deployment": resolved_point()["deployment"],
                "evidence": {"recipe_sha256": "f" * 64},
                **(
                    {"resolution_error": [{"stage": resolution_stage, "message": "missing evidence"}]}
                    if resolution_stage and point["benchmark"]["id"] == 2
                    else {}
                ),
            }
            for point in points
        ],
    )
    campaign.campaign(args)
    summary = json.loads((args.output / "summary.json").read_text())
    assert publish.validate_artifact(archive(summary), workflow_run()) == summary
    hf_manifest = json.loads(args.manifest.read_text())
    assert summary["snapshot"]["measurement_source_url"] == (
        "https://huggingface.co/datasets/ai-dynamo/aisim-infx-cache/tree/" + hf_manifest["revision"]
    )
    assert summary["snapshot"]["campaign"]["selection_policy"] == "hf-current-view-config-v2"
    resolved = json.loads((args.evidence / "resolved-points.json").read_text())
    qualification = json.loads((args.output / "qualification.json").read_text())
    assert qualification["cohort_sha256"] == campaign.sha(
        [
            {"id": point["id"], "source_row": point["source_row"], "deployment": point.get("deployment")}
            for point in resolved
        ]
    )
    results = json.loads((args.evidence / "results.json").read_text())
    evaluated = [result for result in results if result["outcome"] == "evaluated"]
    assert [result["row"]["aic_status"] for result in evaluated] == ["unsupported"]
    assert qualification["outcomes"] == {"evaluated": 1, **({"unsupported": 1} if resolution_stage else {})}
    if resolution_stage:
        assert qualification["exclusion_reasons"] == {"source_unresolved": 1}
        unresolved = next(point for point in resolved if point.get("resolution_error"))
        assert unresolved["resolution_error"][0]["stage"] == resolution_stage
    assert summary["totals"]["rows"] == 1
    assert summary["totals"]["aic"]["status_counts"]["unsupported"] == 1
    assert summary["totals"]["aic"]["coverage_pct"] == 0
    assert summary["totals"]["by_configuration_quality"]["verified"]["aisim"]["points"] == 1


def test_resolved_cohort_joins_provenance_and_accounts_for_every_row():
    from scripts.e2e_accuracy.source.cohort import select_points

    data = resolved_tables()
    config = data["configs"][0]
    config.update(disagg=True, is_multinode=True)
    bench = data["benchmark_results"][0]
    data["configs"].append({**config, "id": 300})
    data["benchmark_results"].extend(
        [
            {**bench, "id": 2, "date": "2026-09-27"},
            {**bench, "id": 3, "conc": 128, "image": "old", "date": "2026-09-27"},
            {**bench, "id": 4, "config_id": 300, "date": "2026-01-01"},
            {**bench, "id": 5, "config_id": 999},
            {**bench, "id": 6, "benchmark_type": "multi_turn"},
        ]
    )
    points, stats = select_points(data)
    assert [point["benchmark"]["id"] for point in points] == [1]
    assert points[0]["source_row"]["head_sha"] == "a" * 40
    assert points[0]["source_row"]["run_attempt"] == 2
    assert stats["excluded"] == {
        "orphaned_measurement": 1,
        "source_filter": 1,
        "stale": 1,
        "superseded_image": 1,
        "superseded_row": 1,
    }
    assert len(points) + sum(stats["excluded"].values()) == len(data["benchmark_results"])


@pytest.mark.parametrize("framework", ["vllm", "sglang", "trt"])
@pytest.mark.parametrize("disagg", [False, True])
@pytest.mark.parametrize("replay_fails", [False, True])
@pytest.mark.parametrize("mtp", [False, True])
def test_source_resolved_prediction_preserves_settings_and_records_replay_only(
    monkeypatch, source_package, framework, disagg, replay_fails, mtp
):
    from scripts.e2e_accuracy.build_e2e_accuracy_overview import _is_multinode

    point = resolved_point(framework, disagg)
    point["source_row"]["github_run_id"] = "28196140241"
    point["benchmark"]["metrics"].update(mean_e2el=2.5, tput_per_gpu=600, output_tput_per_gpu=250)
    if mtp:
        point["config"]["spec_method"] = "mtp"
        for role in point["deployment"]["roles"].values():
            role["mtp"] = dict(depth=2, accepted_draft_tokens=1.25, kind="observed_counters")
    memory_fields = {
        "vllm": "gpu_memory_utilization",
        "sglang": "mem_fraction_static",
        "trt": "free_gpu_memory_fraction",
    }

    def check(spec):
        deployment = spec.backend_deployment
        args = deployment.decode_engine_args if disagg else deployment.agg_engine_args
        if mtp:
            assert args["aic_nextn"] == 2
            assert args["aic_nextn_accepted"] == 1.25
            assert args["aic_forward_model"] == "op_level"
            if disagg:
                assert deployment.prefill_engine_args["aic_nextn"] == 2
        else:
            assert "aic_nextn" not in args
        # The expert-parallel worker keeps its physical topology: four GPUs, not TP * EP.
        assert args["aic_tp_size"] == 4
        assert args["aic_attention_dp_size"] == 1
        assert args["aic_moe_ep_size"] == 4
        assert args["max_num_seqs"] == 48
        assert args["max_num_batched_tokens"] == 16384
        assert args["enable_prefix_caching"] is True
        assert args["enable_chunked_prefill"] is False
        assert args["max_model_len"] == 32768
        # Only the evaluated framework's memory limit reaches the engine.
        assert {field: args[field] for field in memory_fields.values() if field in args} == {
            memory_fields[framework]: 0.85
        }
        assert args["aic_backend_version"] == "database-2.0"
        assert args["aic_kv_cache_dtype"] == "fp8"
        assert spec.workload["length_sampler"] == "numpy_random_state"
        assert spec.workload["random_range_ratio"] == 0.5
        assert spec.workload["random_seed"] == 47
        assert spec.workload["request_count"] == 192
        if replay_fails:
            raise ValueError("missing performance data")

    calls = stub_wheel(monkeypatch, check=check)
    result = campaign.predict_resolved_point(point)
    assert {key: result[key] for key in ("outcome", "backend_version")} == {
        "outcome": "evaluated",
        "backend_version": "database-2.0",
    }
    # A failed replay still closes its runner.
    assert calls == ["replay", "close"]
    row = result["row"]
    # No legacy estimate is run, with or without MTP: the AIC half holds a status and no value.
    assert {key: value for key, value in row.items() if key.startswith("aic_")} == {
        "aic_status": "unsupported",
        "aic_ttft_ms": None,
        "aic_tpot_ms": None,
        "aic_error": "the campaign does not run the legacy estimate",
    }
    gpus = 8 if disagg else 4
    assert row["aisimulate_total_gpus"] == gpus
    assert not _is_multinode(row)
    assert point["config"]["num_decode_gpu"] == 16
    if replay_fails:
        assert row["aisimulate_status"] == "failed"
        assert (row["aisimulate_error_type"], row["aisimulate_error"]) == ("ValueError", "missing performance data")
        assert not any(key.startswith("dynamo_") for key in row)
    else:
        assert row["aisimulate_status"] == "success"
        assert (row["dynamo_ttft_ms"], row["dynamo_tpot_ms"]) == (510, 21)
        assert row["dynamo_output_per_gpu"] == 2400 / gpus
        assert row["dynamo_total_per_gpu"] == 21000 / gpus
        assert row["dynamo_e2e_ms"] == 3200
    assert row["silicon_github_run_id"] == "28196140241"
    assert (row["silicon_ttft_ms"], row["silicon_tpot_ms"]) == (500, 20)
    assert row["silicon_e2e_ms"] == 2500
    assert row["silicon_total_per_gpu"] == 600
    assert row["silicon_output_per_gpu"] == 250
    expected_config = {"backend_version": "database-2.0", "forward_model": "op_level"}
    if mtp:
        expected_config.update(mtp_depth=2, mtp_accepted_draft_tokens=1.25, mtp_acceptance_source="observed_counters")
    assert row["configuration"] == expected_config


@pytest.mark.parametrize("layout", ["aisimulate", "aiconfigurator"])
def test_released_wheel_layouts_predict_the_same_replay_row(monkeypatch, source_package, layout):
    def predict(layout):
        with monkeypatch.context() as patch:
            calls = stub_wheel(patch, layout)
            return campaign.predict_resolved_point(resolved_point()), calls

    result, calls = predict(layout)
    assert calls == ["replay", "close"]
    assert result["backend_version"] == "database-2.0"
    assert result["row"]["aisimulate_status"] == "success"
    assert result == predict("aisim")[0]


def test_point_without_performance_data_is_unsupported(monkeypatch, source_package):
    calls = stub_wheel(monkeypatch)
    monkeypatch.setattr(DATABASE, "get_latest_database_version", lambda **_: None)
    assert campaign.predict_resolved_point(resolved_point()) == {
        "id": "ep-point",
        "outcome": "unsupported",
        "reason": "database_unavailable",
    }
    assert calls == []


DATABASE = SimpleNamespace(get_latest_database_version=lambda **_: "database-2.0")
WHEEL_IDENTITY = {"wheel_sha256": "a" * 64, "packages": {"aisim": "0.15.0"}}
REPLAY_METRICS = {
    "completed_requests": 192,
    "mean_ttft_ms": 510,
    "mean_tpot_ms": 21,
    "mean_e2e_latency_ms": 3200,
    "output_throughput_tok_s": 2400,
    "total_throughput_tok_s": 21000,
}
# The package that holds the replay runner and the module that holds the performance
# database in each evaluated wheel layout. 0.12 wheels use the aisimulate namespace
# and keep the database under aiconfigurator only.
WHEEL_LAYOUTS = {
    "aisim": ("aisim", "aisim_core.sdk.perf_database"),
    "aisimulate": ("aisimulate", "aisimulate_core.sdk.perf_database"),
    "aiconfigurator": ("aisimulate", "aiconfigurator.sdk.perf_database"),
}


def stub_wheel(monkeypatch, layout="aisim", check=None):
    """Make one wheel layout importable, with a fake replay runner and performance database.

    ``check`` receives each replay spec before the runner reports its metrics.
    """
    calls = []

    class Runner:
        def run(self, spec):
            calls.append("replay")
            if check:
                check(spec)
            return SimpleNamespace(metrics=dict(REPLAY_METRICS))

        def close(self):
            calls.append("close")

    application, database = WHEEL_LAYOUTS[layout]
    original_import = campaign.importlib.import_module
    modules = {
        f"{application}.runner": SimpleNamespace(
            EngineReplayRunnerFactory=lambda: SimpleNamespace(create=lambda _: Runner())
        ),
        f"{application}.sweeper.replay": original_import("aisim.sweeper.replay"),
        database: DATABASE,
    }
    # What a released wheel reports as missing for each module the driver asks for.
    absent = {}
    if application == "aisimulate":
        absent.update({"aisim.runner": "aisim", "aisim.sweeper.replay": "aisim"})
        absent["aisim_core.sdk.perf_database"] = "aisim_core"
    if layout == "aiconfigurator":
        absent["aisimulate_core.sdk.perf_database"] = "aisimulate_core.sdk.perf_database"

    def import_from_wheel(name, *args, **kwargs):
        if name in absent:
            raise ModuleNotFoundError(f"No module named {absent[name]!r}", name=absent[name])
        return modules[name] if name in modules else original_import(name, *args, **kwargs)

    monkeypatch.setattr(campaign.importlib, "import_module", import_from_wheel)
    return calls


@pytest.fixture
def stub_campaign(tmp_path, monkeypatch, source_package):
    """Arguments for a campaign that predicts in-process with a stubbed wheel.

    The measurements are two concurrencies of one resolved configuration under the
    pinned dataset manifest. Points are predicted by the real driver code over a
    fake replay runner and performance database.
    """
    data = resolved_tables()
    data["benchmark_results"].append({**data["benchmark_results"][0], "id": 2, "conc": 128})
    (tmp_path / "tables.json").write_text(json.dumps(data))
    (tmp_path / "manifest.json").write_text((ROOT / ".github/e2e-accuracy-dataset.json").read_text())
    stub_wheel(monkeypatch)
    monkeypatch.setattr(campaign, "wheel_identity", lambda path: deepcopy(WHEEL_IDENTITY))
    monkeypatch.setattr(campaign, "run_child", lambda point, timeout: campaign.predict_resolved_point(point))

    def resolve(point):
        deployment = resolved_point()["deployment"]
        deployment["workload"]["concurrency"] = point["benchmark"]["conc"]
        return {**point, "deployment": deployment, "evidence": {"recipe_sha256": "f" * 64}}

    monkeypatch.setattr(campaign, "resolve_points", lambda points, *_, **kwargs: [resolve(point) for point in points])

    def arguments(**changes):
        values = dict(
            tables=tmp_path / "tables.json",
            manifest=tmp_path / "manifest.json",
            wheel=tmp_path / "wheel.whl",
            output=tmp_path / "public",
            evidence=tmp_path / "evidence",
            source_cache=tmp_path / "source-cache",
            branch="main",
            commit="d" * 40,
            run_id="123",
            run_attempt="1",
            workers=2,
            point_timeout=10,
        )
        return SimpleNamespace(**{**values, **changes})

    return arguments


def test_campaign_publishes_replay_only_through_preparation_and_site_builder(stub_campaign):
    args = stub_campaign()
    campaign.campaign(args)
    summary = json.loads((args.output / "summary.json").read_text())
    run = workflow_run()

    # The public source keeps the evaluated revision and states no entry point.
    snapshot = summary["snapshot"]
    assert snapshot["aic_source"] == {"repository": campaign.REPOSITORY, "branch": "main", "commit_sha": "d" * 40}
    assert snapshot["evaluated_revision"] == {"branch": "main", "commit_sha": "d" * 40}
    assert snapshot["aisim_packages"] == {"aisim": "0.15.0"}
    totals = summary["totals"]
    assert (totals["rows"], totals["aisim"]["points"], totals["aic"]["points"]) == (2, 2, 0)
    assert totals["aic"]["status_counts"] == {"success": 0, "unsupported": 2, "failed": 0, "unknown": 0}
    assert totals["aic"]["coverage_pct"] == 0
    assert totals["aisim"]["tpot_mape_pct"] is not None and totals["aic"]["tpot_mape_pct"] is None
    points = [
        point
        for model in summary["models"]
        for workload in model["workloads"]
        for gpu in workload["gpus"]
        for topology in gpu["topologies"]
        for point in topology["points"]
    ]
    assert [(point["status"], point["aic_status"]) for point in points] == [("success", "unsupported")] * 2
    for point in points:
        assert point["aisim"]["ttft_ms"] == 510
        metrics = ("ttft_ms", "tpot_ms", "e2e_ms", "output_per_gpu", "total_per_gpu", "interactivity_tok_s")
        assert point["aic"]["unavailable_metrics"] == dict.fromkeys(metrics, "prediction_failed")
        assert all(point["aic"][field] is None for field in metrics)

    # Pages preparation and the site builder accept exactly what the campaign wrote.
    assert publish.validate_artifact(archive(summary), run) == summary
    assert pages._accuracy_summary(json.dumps(summary)) == summary

    # What they reject today stays rejected: a stated entry point must be a known legacy CLI.
    for entry in (None, "foreign.main:main"):
        invalid = deepcopy(summary)
        invalid["snapshot"]["aic_source"]["cli_entry_point"] = entry
        with pytest.raises(ValueError, match="baseline entry point"):
            publish.validate_artifact(archive(invalid), run)
        with pytest.raises(pages.PagesBuildError, match="legacy AIC CLI source"):
            pages._accuracy_summary(json.dumps(invalid))
    invalid = deepcopy(summary)
    del invalid["snapshot"]["aic_source"]
    with pytest.raises(KeyError, match="aic_source"):
        publish.validate_artifact(archive(invalid), run)
    with pytest.raises(pages.PagesBuildError, match="legacy AIC CLI source"):
        pages._accuracy_summary(json.dumps(invalid))


def test_campaign_cannot_publish_an_aic_result(stub_campaign, monkeypatch):
    def predict(point, timeout):
        # A child that reports a legacy estimate anyway, as an older driver would.
        result = campaign.predict_resolved_point(point)
        result["row"].update(aic_status="success", aic_ttft_ms=500, aic_tpot_ms=20)
        return result

    monkeypatch.setattr(campaign, "run_child", predict)
    args = stub_campaign()
    with pytest.raises(ValueError, match="must record every AIC result as unsupported"):
        campaign.campaign(args)
    assert not args.output.exists()


def test_configuration_quality_is_public_and_counts_are_checked(artifact):
    summary, run = artifact
    counts = Counter()
    for model in summary["models"]:
        for workload in model["workloads"]:
            for gpu in workload["gpus"]:
                for topology in gpu["topologies"]:
                    for index, point in enumerate(topology["points"]):
                        quality = "estimated" if index % 2 == 0 else "verified"
                        point["configuration_quality"] = quality
                        counts[quality] += 1
    summary["snapshot"]["campaign"]["configuration"] = {"profile": "coverage-experiment/1", "counts": dict(counts)}
    assert publish.validate_artifact(archive(summary), run) == summary
    summary["snapshot"]["campaign"]["configuration"]["counts"]["estimated"] += 1
    with pytest.raises(pages.PagesBuildError, match="configuration counts"):
        publish.validate_artifact(archive(summary), run)


@pytest.mark.parametrize("conclusion", ["failure", "timed_out", "cancelled", "skipped"])
def test_failed_campaign_without_artifact_keeps_failure_status(artifact, tmp_path, monkeypatch, conclusion):
    _, run = artifact
    run["conclusion"] = "failure"
    publication_api(monkeypatch, run, [], jobs={"1": [qualification_job(run, "main", conclusion=conclusion)]})
    output = tmp_path / "prepared"
    publish.prepare(ROOT, output)
    assert prepared_snapshots(output) == {}
    updates = json.loads((output / "status/updates.json").read_text())
    if conclusion in {"failure", "timed_out"}:
        assert updates["main"] == {"status": "failed", "run_id": str(run["id"])}
    else:
        assert updates == {}


@pytest.mark.parametrize(
    "name,field",
    [
        (name, field)
        for name in ("aic", "aisim")
        for field in (
            "ttft_ms",
            "tpot_ms",
            "e2e_ms",
            "output_per_gpu",
            "interactivity_tok_s",
        )
    ]
    + [("aisim", "total_per_gpu")],
)
def test_serving_metric_contract_rejects_missing_success_metrics(artifact, name, field):
    summary, run = artifact
    assert summary["snapshot"]["campaign"]["metric_contract"] == "serving-metrics-v1"
    point = summary["models"][0]["workloads"][0]["gpus"][0]["topologies"][0]["points"][0]
    point[name][field] = None
    point[name]["unavailable_metrics"][field] = "not_recorded"
    with pytest.raises(pages.PagesBuildError, match="required serving metric"):
        publish.validate_artifact(archive(summary), run)


def test_serving_metrics_survive_qualification_and_explain_unavailable(artifact):
    summary, run = artifact
    validated = publish.validate_artifact(archive(summary), run)
    point = validated["models"][0]["workloads"][0]["gpus"][0]["topologies"][0]["points"][0]
    assert point["aisim"]["output_per_gpu"] == 760
    assert point["aisim"]["total_per_gpu"] == 1520
    assert point["aisim"]["e2e_ms"] == 1300
    assert point["aisim"]["interactivity_tok_s"] == 1000 / 12
    assert point["aic"]["total_per_gpu"] is None
    assert point["aic"]["unavailable_metrics"] == {"total_per_gpu": "unsupported_by_predictor"}
    assert point["measured"]["unavailable_metrics"]["e2e_ms"] == "not_recorded"


def test_measurement_metrics_preserve_recorded_rates_and_units():
    assert campaign.measurement_chart_metrics(
        {"mean_e2el": 2.5, "total_token_throughput": 12000, "output_throughput": 3200},
        4,
    ) == {
        "silicon_e2e_ms": 2500,
        "silicon_total_per_gpu": 3000,
        "silicon_output_per_gpu": 800,
    }
    metrics = campaign.measurement_chart_metrics({"tput_per_gpu": 1200}, 4)
    assert metrics["silicon_output_per_gpu"] is None
    assert metrics["silicon_total_per_gpu"] == 1200


@pytest.mark.parametrize("bad", [0, -1, True, float("nan"), float("inf")])
def test_serving_metrics_reject_invalid_values(artifact, bad):
    summary, run = artifact
    point = summary["models"][0]["workloads"][0]["gpus"][0]["topologies"][0]["points"][0]
    point["aisim"]["output_per_gpu"] = bad
    with pytest.raises((pages.PagesBuildError, ValueError)):
        publish.validate_artifact(archive(summary), run)


def test_serving_metrics_check_interactivity_definition(artifact):
    summary, run = artifact
    point = summary["models"][0]["workloads"][0]["gpus"][0]["topologies"][0]["points"][0]
    point["aisim"]["interactivity_tok_s"] = 12
    with pytest.raises(pages.PagesBuildError, match="interactivity definition"):
        publish.validate_artifact(archive(summary), run)


@pytest.fixture
def shard_campaign(stub_campaign, tmp_path):
    merged_download = tmp_path / "shards"
    merged_download.mkdir()
    for index in range(4):
        args = stub_campaign(
            output=tmp_path / f"shard-job-{index}",
            evidence=tmp_path / f"evidence-{index}",
            shard_count=4,
            shard_index=index,
        )
        campaign.campaign(args)
        (args.output / f"shard-{index}.json").rename(merged_download / f"shard-{index}.json")
    return SimpleNamespace(
        shards=merged_download,
        output=tmp_path / "merged",
        manifest=args.manifest,
        branch=args.branch,
        commit=args.commit,
        run_id=args.run_id,
        run_attempt="2",
        shard_count=4,
        wheel_sha256="a" * 64,
        configuration_mode="verified",
        preview=False,
    )


def test_shards_reuse_successful_attempts_and_preserve_all_serving_metrics(stub_campaign, shard_campaign):
    # Only shard 0 was rerun; the others still carry attempt 1 (including empty shards).
    path = shard_campaign.shards / "shard-0.json"
    bundle = json.loads(path.read_text())
    bundle["run_attempt"] = "2"
    path.write_bytes(campaign.encoded(bundle))
    campaign.merge_shards(shard_campaign)
    summary = json.loads((shard_campaign.output / "summary.json").read_text())
    unsharded = stub_campaign()
    campaign.campaign(unsharded)
    original = json.loads((unsharded.output / "summary.json").read_text())
    assert summary["totals"] == original["totals"]
    assert summary["models"] == original["models"]
    assert summary["snapshot"]["campaign"]["selected"] == original["snapshot"]["campaign"]["selected"] == 2
    assert summary["snapshot"]["campaign"]["run_attempt"] == "2"
    publish.validate_artifact(archive(summary), {**workflow_run(), "run_attempt": 2})


@pytest.mark.parametrize(
    "change",
    [
        "missing_shard",
        "wrong_run",
        "wrong_commit",
        "wrong_wheel",
        "wrong_driver",
        "wrong_measurements",
        "wrong_dataset",
        "wrong_mode",
        "wrong_partition",
        "missing_point",
        "duplicate_point",
        "worker_failed",
        "future_attempt",
        "wrong_count",
    ],
)
def test_merge_rejects_incomplete_or_mixed_shards(shard_campaign, change):
    path = shard_campaign.shards / "shard-0.json"
    bundle = json.loads(path.read_text())
    if change == "missing_shard":
        path.unlink()
    else:
        if change == "wrong_run":
            bundle["metadata"]["run_id"] = "124"
        elif change == "wrong_commit":
            bundle["metadata"]["commit"] = "e" * 40
        elif change == "wrong_wheel":
            bundle["metadata"]["identity"]["wheel_sha256"] = "b" * 64
        elif change == "wrong_driver":
            bundle["metadata"]["driver_sha256"] = "b" * 64
        elif change == "wrong_measurements":
            bundle["metadata"]["measurement_sha256"] = "b" * 64
        elif change == "wrong_dataset":
            bundle["metadata"]["dataset_sha256"] = "b" * 64
        elif change == "wrong_mode":
            bundle["metadata"]["configuration_mode"] = "estimated"
        elif change == "wrong_partition":
            bundle["results"][0]["id"] = bundle["metadata"]["point_ids"][1]
        elif change == "missing_point":
            bundle["results"] = []
        elif change == "duplicate_point":
            bundle["results"] *= 2
        elif change == "worker_failed":
            bundle["results"][0]["outcome"] = "worker_failed"
        elif change == "future_attempt":
            bundle["run_attempt"] = "3"
        elif change == "wrong_count":
            bundle["shard_count"] = 3
        path.write_bytes(campaign.encoded(bundle))
    with pytest.raises(ValueError):
        campaign.merge_shards(shard_campaign)
    assert not shard_campaign.output.exists()


def test_checkpoint_is_flushed_before_another_worker_crashes(stub_campaign, tmp_path, monkeypatch):
    predictor = campaign.run_child
    evidence = tmp_path / "interrupted"
    checkpoint = evidence / "results.jsonl"
    completed = []

    def fail_after_checkpoint(point, timeout):
        if point["benchmark"]["id"] == 1:
            completed.append(point["id"])
            return predictor(point, timeout)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if checkpoint.exists() and checkpoint.stat().st_size:
                raise RuntimeError("simulated worker crash after persisted progress")
            time.sleep(0.01)
        raise AssertionError("completed point was not checkpointed while another worker ran")

    monkeypatch.setattr(campaign, "run_child", fail_after_checkpoint)
    output = tmp_path / "incomplete"
    with pytest.raises(RuntimeError, match="simulated worker crash"):
        campaign.campaign(stub_campaign(output=output, evidence=evidence))
    saved = [json.loads(line) for line in checkpoint.read_text().splitlines()]
    assert len(completed) == 1 and [result["id"] for result in saved] == completed
    assert not output.exists()


def test_resolved_shards_partition_before_resolution(stub_campaign, tmp_path, monkeypatch):
    resolve_points = campaign.resolve_points
    resolved_ids = []

    def resolve(points, *args, **kwargs):
        # Four partitions of the two selected fixture points: at most one each.
        assert len(points) <= 1
        resolved_ids.extend(point["id"] for point in points)
        return resolve_points(points, *args, **kwargs)

    monkeypatch.setattr(campaign, "resolve_points", resolve)
    # A pinned database dump selects points with the same resolved policy.
    manifest_path = tmp_path / "resolved-manifest.json"
    manifest_path.write_bytes(campaign.encoded({**legacy_manifest(), "selection_policy": fetch.RESOLVED_POLICY}))
    shards = tmp_path / "resolved-shards"
    shards.mkdir()
    for index in range(4):
        args = stub_campaign(
            manifest=manifest_path,
            output=tmp_path / f"resolved-job-{index}",
            evidence=tmp_path / f"resolved-evidence-{index}",
            shard_index=index,
            shard_count=4,
        )
        campaign.campaign(args)
        (args.output / f"shard-{index}.json").rename(shards / f"shard-{index}.json")
    assert len(resolved_ids) == len(set(resolved_ids)) == 2
    output = tmp_path / "resolved-merged"
    campaign.merge_shards(
        SimpleNamespace(
            shards=shards,
            output=output,
            manifest=manifest_path,
            branch="main",
            commit="d" * 40,
            run_id="123",
            run_attempt="1",
            shard_count=4,
            wheel_sha256="a" * 64,
            configuration_mode="verified",
            preview=False,
        )
    )
    qualification = json.loads((output / "qualification.json").read_text())
    assert qualification["selected"] == 2
    assert qualification["selection_policy"] == fetch.RESOLVED_POLICY
    assert qualification["configuration"] == {"profile": "verified", "counts": {"verified": 2}}
    assert qualification["cohort_sha256"] == campaign.sha(
        [
            campaign.sha(
                [
                    {"id": point["id"], "source_row": point["source_row"], "deployment": point.get("deployment")}
                    for point in json.loads(
                        (tmp_path / f"resolved-evidence-{index}" / "resolved-points.json").read_text()
                    )
                ]
            )
            for index in range(4)
        ]
    )


@pytest.mark.parametrize("run_id", ["28196140241", None, "", "0", "12/3", "https://example.com", True, 123])
def test_public_artifact_validates_inferencex_run_links(artifact, run_id):
    summary, run = artifact
    point = summary["models"][0]["workloads"][0]["gpus"][0]["topologies"][0]["points"][0]
    point["infx_run_id"] = run_id
    if run_id is None or run_id == "28196140241":
        publish.validate_artifact(archive(summary), run)
        pages._accuracy_summary(json.dumps(summary))
    else:
        with pytest.raises((ValueError, pages.PagesBuildError), match="InferenceX GitHub run ID"):
            publish.validate_artifact(archive(summary), run)
        with pytest.raises(pages.PagesBuildError, match="InferenceX GitHub run ID"):
            pages._accuracy_summary(json.dumps(summary))


@pytest.mark.parametrize("reverse", [False, True])
def test_same_day_freshness_uses_run_timestamp_not_dump_order(reverse):
    from scripts.e2e_accuracy.source.cohort import select_points

    data = resolved_tables()
    run = data["workflow_runs"][0]
    run["run_started_at"] = "2026-09-28T08:00:00Z"
    data["workflow_runs"].append({**run, "id": 2, "github_run_id": 101, "run_started_at": "2026-09-28T09:00:00Z"})
    bench = data["benchmark_results"][0]
    data["benchmark_results"].extend(
        [
            {**bench, "id": 2, "workflow_run_id": 2, "image": "new"},
            {**bench, "id": 3, "conc": 128},
        ]
    )
    if reverse:
        data["benchmark_results"].reverse()
    points, stats = select_points(data)
    assert [point["benchmark"]["id"] for point in points] == [2]
    assert points[0]["source_row"]["run_started_at"] == "2026-09-28T09:00:00Z"
    assert stats["excluded"] == {"superseded_row": 1, "superseded_image": 1}


@pytest.mark.parametrize("method", ["mtp", "nextn", "eagle", "unknown"])
def test_unmodeled_speculation_is_excluded(method):
    from scripts.e2e_accuracy.source.cohort import select_points

    data = resolved_tables()
    data["configs"][0]["spec_method"] = method
    points, stats = select_points(data)
    assert points == []
    assert stats["excluded"] == {"source_filter": 1}


@pytest.mark.parametrize("pinned,estimated", [(False, False), (False, True), (True, False)])
def test_checkpoint_revision_controls_configuration_quality(monkeypatch, pinned, estimated):
    from scripts.e2e_accuracy.source import deployment as resolver
    from scripts.e2e_accuracy.source.cohort import select_points
    from scripts.e2e_accuracy.source.schema import SiliconRow

    point = resolved_point("sglang")
    role = point["deployment"]["roles"]["aggregated"]
    args = role["args"] | ({"revision": "a" * 40} if pinned else {})
    row = SiliconRow(**select_points(resolved_tables())[0][0]["source_row"])
    monkeypatch.setattr(resolver, "verified_defaults", lambda *a, **kw: ({}, []))
    monkeypatch.setattr(resolver, "_checkpoint_config", lambda *a: ({}, "digest", "a" * 40))
    monkeypatch.setattr(resolver, "_pinned_checkpoint_config", lambda *a: ({}, "digest", "a" * 40))
    monkeypatch.setattr(resolver, "apply_framework_defaults", lambda args, *a, **kw: (args, []))
    monkeypatch.setattr(resolver, "apply_additional_sglang_defaults", lambda args, *a, **kw: (args, []))
    monkeypatch.setattr(resolver, "role_topology", lambda *a: role["topology"])
    monkeypatch.setattr(resolver, "resolve_quantization", lambda *a, **kw: role["quantization"])
    monkeypatch.setattr(resolver, "resolve_workload_defaults", lambda value, *a: (value, []))
    parsed = (
        "source/checkpoint",
        {"aggregated": args},
        "1.0",
        "sglang",
        {"random_range_ratio": 1, "num_prompts_mult": 1},
        {},
    )
    deployment, _, issues = resolver.inspect_deployment(
        row,
        SimpleNamespace(read_text=lambda *a: ""),
        parsed=parsed,
        allow_estimated_defaults=estimated,
    )
    if not pinned and not estimated:
        assert deployment is None
        assert any(issue["stage"] == "checkpoint_revision" for issue in issues)
    else:
        assert not issues
        assert deployment["configuration_quality"] == ("verified" if pinned else "estimated")
    parsed[1]["aggregated"]["speculative_algorithm"] = "EAGLE"
    deployment, _, issues = resolver.inspect_deployment(
        row,
        SimpleNamespace(read_text=lambda *a: ""),
        parsed=parsed,
        allow_estimated_defaults=True,
    )
    assert deployment is None
    assert any(issue["stage"] == "speculation" for issue in issues)


def test_mtp_cohort_preserves_stp_freshness_and_counts_shared_logs_before_sharding():
    from scripts.e2e_accuracy.source.cohort import select_points

    data = resolved_tables()
    stp, _ = select_points(data)
    data["configs"].append({**data["configs"][0], "id": 2, "spec_method": "mtp"})
    bench = data["benchmark_results"][0]
    data["benchmark_results"].extend(
        [
            {**bench, "id": 10, "config_id": 2, "date": "2027-09-28", "server_log_id": 7},
            {**bench, "id": 11, "config_id": 2, "date": "2027-09-27", "server_log_id": 7},
        ]
    )
    points, stats = select_points(data, include_mtp=True)
    assert [p for p in points if p["config"]["spec_method"] == "none"] == stp
    assert [p["benchmark"]["id"] for p in points] == [1, 10]
    assert points[1]["server_log_uses"] == 2  # Includes the superseded benchmark.
    assert len(points) + sum(stats["excluded"].values()) == 3


def test_publication_accepts_mtp_configuration_and_v3_policy(artifact):
    summary, run = artifact
    summary["snapshot"]["campaign"]["selection_policy"] = fetch.MTP_POLICY
    for model in summary["models"]:
        for workload in model["workloads"]:
            for gpu in workload["gpus"]:
                for topology in gpu["topologies"]:
                    topology["spec_method"] = "mtp"
                    for point in topology["points"]:
                        point["configuration"].update(
                            mtp_depth=2, mtp_accepted_draft_tokens=1.25, mtp_acceptance_source="observed_counters"
                        )
    assert publish.validate_artifact(archive(summary), run) == summary


@pytest.mark.parametrize(
    "shared,synthetic,missing", [(False, False, False), (True, False, False), (True, True, False), (False, False, True)]
)
def test_mtp_resolution_requires_point_acceptance_and_keeps_provenance(
    monkeypatch, tmp_path, shared, synthetic, missing
):
    from scripts.e2e_accuracy.source import deployment, mtp
    from scripts.e2e_accuracy.source.cohort import select_points

    data = resolved_tables()
    data["configs"][0]["spec_method"] = "mtp"
    data["benchmark_results"][0]["server_log_id"] = 42
    point = select_points(data, include_mtp=True)[0][0]
    point["server_log_uses"] = 2 if shared else 1
    spec = {"method": "mtp", "num_speculative_tokens": 2}
    if synthetic:
        spec.update(rejection_sample_method="synthetic", synthetic_acceptance_length=2.5)
    log = "non-default args: " + repr({"model": "org/model", "speculative_config": spec})
    if not missing:
        log += "\nAccepted: 3 tokens, Drafted: 4 tokens"
    proof = {"url": "https://example.com/log", "sha256": "a" * 64}
    monkeypatch.setattr(mtp, "log_files", lambda *_: {"aggregated": [(log, proof)]})
    monkeypatch.setattr(
        deployment, "read_deployment_recipe", lambda *_: ("org/model", {"aggregated": {}}, "1.0", "vllm", {}, {})
    )
    calls = []

    def inspect(row, source, **kwargs):
        calls.append(kwargs)
        assert kwargs["mtp_by_role"]["aggregated"]["accepted_draft_tokens"] == 1.5
        assert kwargs["parsed"][-1]["mtp_runtime_logs"]["aggregated"] == [proof]
        return {"roles": {}}, kwargs["parsed"][-1], []

    monkeypatch.setattr(deployment, "inspect_deployment", inspect)
    result = campaign.resolve_points([point], tmp_path, 1)[0]
    assert result["evidence"]["mtp_runtime_logs"]["aggregated"] == [proof]
    if missing:
        assert result["resolution_error"][0]["stage"] == "mtp_acceptance_missing"
    elif shared and not synthetic:
        assert "acceptance window unresolved" in result["resolution_error"][0]["message"]
    else:
        assert not result["resolution_error"]
        assert calls


def test_mtp_staleness_uses_current_cohort_without_changing_stp():
    from scripts.e2e_accuracy.source.cohort import select_points

    data = resolved_tables()
    stp, _ = select_points(data)
    data["configs"].append({**data["configs"][0], "id": 2, "spec_method": "mtp"})
    data["benchmark_results"].append({**data["benchmark_results"][0], "id": 2, "config_id": 2, "date": "2026-01-01"})
    points, stats = select_points(data, include_mtp=True)
    assert points == stp
    assert stats["excluded"] == {"stale": 1}
    assert len(points) + sum(stats["excluded"].values()) == 2


@pytest.mark.parametrize("version", [1, 2])
def test_publisher_and_digest_accept_both_public_summary_versions(artifact, version):
    from test_e2e_accuracy_overview import _legacy_public_summary

    from scripts.notifications.accuracy_digest import e2e_snapshot

    current, _ = artifact
    summary = _legacy_public_summary(current) if version == 1 else current
    original = deepcopy(summary)
    normalized = publish.unpack_artifact(archive(summary))
    assert normalized == current
    assert summary == original
    assert normalized["snapshot"]["campaign"]["schema_version"] == 1
    assert e2e_snapshot(summary, "rules", "url") == e2e_snapshot(current, "rules", "url")


@pytest.mark.parametrize("version", [1, 2])
def test_publisher_checks_source_bytes_before_summary_normalization(artifact, version):
    from test_e2e_accuracy_overview import _legacy_public_summary

    current, _ = artifact
    summary = _legacy_public_summary(current) if version == 1 else current
    qualification = {**summary["snapshot"]["campaign"], "summary_sha256": "0" * 64}
    # A schema/field error must not precede verification of the source bytes.
    summary["schema_version"] = 999
    with pytest.raises(ValueError, match="summary checksum mismatch"):
        publish.unpack_artifact(archive(summary, qualification=qualification))


@pytest.mark.parametrize("wrong_checksum", [False, True])
def test_v1_artifact_is_verified_before_normalizing_to_canonical_ui_v2(artifact, wrong_checksum):
    from scripts.e2e_accuracy.summary_contract import normalize_summary

    original, run = artifact
    legacy = normalize_summary(original, target_version=1)
    assert legacy["schema_version"] == 1
    assert "aisimulate" in legacy["totals"] and "aisim" not in legacy["totals"]
    before = deepcopy(legacy)
    qualification = None
    if wrong_checksum:
        qualification = {
            **original["snapshot"]["campaign"],
            "summary_sha256": hashlib.sha256(campaign.encoded(original)).hexdigest(),
        }
    payload = archive(legacy, qualification=qualification)
    if wrong_checksum:
        with pytest.raises(ValueError, match="summary checksum mismatch"):
            publish.validate_artifact(payload, run)
    else:
        normalized = publish.validate_artifact(payload, run)
        assert normalized == original
        assert normalized["snapshot"]["campaign"]["schema_version"] == 1
    assert legacy == before
