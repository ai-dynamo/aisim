# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise exact visual CUDA measurement readback with synthetic data."""

import json
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aisim_core.data.visual_measurements import read_visual_forward_measurement

pytestmark = pytest.mark.unit


def _phase_rows():
    return [
        {
            "phase": phase,
            "event_ordinal": event,
            "forward_ordinal": forward,
            "computed_tokens": computed,
            "scheduled_tokens": scheduled,
            "image_scheduled": image,
            "graph_mode": graph,
            "stock_image_method": method,
            "cuda_elapsed_ms": elapsed,
        }
        for event, (phase, forward, computed, scheduled, image, graph, method, elapsed) in enumerate(
            [
                ("image_encoder", 0, None, None, None, None, "encode_image", 0.25),
                ("prefill", 0, 0, 16, True, "piecewise", None, 0.5),
                ("decode", 1, 16, 1, False, "full", None, 1.0),
                ("decode", 2, 17, 1, False, "full", None, 2.0),
            ]
        )
    ]


def _entry(path, role, file_format):
    payload = path.read_bytes()
    return {
        "measurement_file_id": role,
        "path": path.name,
        "role": role,
        "format": file_format,
        "sha256": sha256(payload).hexdigest(),
        "bytes": len(payload),
    }


def _write_manifest(path, content):
    payload = json.dumps(content).encode()
    path.write_bytes(payload)
    return path, sha256(payload).hexdigest()


def _fixture(tmp_path, *, metadata_overrides=None, omit_metadata=(), rows=None):
    truth = tmp_path / "trace.parquet"
    pq.write_table(pa.Table.from_pylist(_phase_rows() if rows is None else rows), truth)
    trace = _entry(truth, "truth", "parquet")
    metadata = {
        "schema_name": "synthetic_visual_intervals",
        "schema_version": 1,
        "model_paths": ["example/model"],
        "checkpoint_revision": "a" * 40,
        "backend": "example-backend",
        "backend_version": "1.0",
        "system": "example-gpu",
        "input_modality": "image_and_text",
        "tp": 1,
        "batch_size": 1,
        "measured_gpu_count": 1,
        "cache_regime": "cold",
        "cached_input_tokens": 0,
        "image_count": 1,
        "image_width": 32,
        "image_height": 64,
        "encoded_image_tokens": 4,
        "image_embedding_width": 8,
        "input_tokens": 16,
        "output_tokens": 3,
        "image_encoder_boundary": "encoder on CUDA stream",
        "language_forward_boundary": "language forward on CUDA stream",
        "image_encoder_included_in_language_prefill": False,
        "row_count": 4,
        "phase_counts": {"image_encoder": 1, "prefill": 1, "decode": 2},
        "parquet_sha256": trace["sha256"],
    }
    config = tmp_path / "configuration.json"
    configuration = metadata | (metadata_overrides or {})
    for field in omit_metadata:
        del configuration[field]
    config.write_text(json.dumps(configuration))
    return _write_manifest(
        tmp_path / "manifest.json",
        {
            "manifest_version": 5,
            "measurement_artifact_id": "synthetic-measurement",
            "measurement_protocol_id": "synthetic-visual/v1",
            "model_id": metadata["model_paths"][0],
            "model_revision": metadata["checkpoint_revision"],
            "framework": metadata["backend"],
            "framework_version": metadata["backend_version"],
            "system": metadata["system"],
            "parallelism": "TP1",
            "files": [trace, _entry(config, "configuration", "json")],
        },
    )


def test_reads_exact_phase_and_preserves_clock_boundaries(tmp_path):
    path, digest = _fixture(tmp_path)
    measurement = read_visual_forward_measurement(path, manifest_sha256=digest)

    assert measurement.manifest_sha256 == digest
    assert measurement.measurement_artifact_id == "synthetic-measurement"
    assert measurement.identity.image_height == 64
    assert measurement.image_encoder_boundary == "encoder on CUDA stream"
    assert measurement.language_forward_boundary == "language forward on CUDA stream"
    assert measurement.phase("image_encoder").stock_image_method == "encode_image"
    assert measurement.phase("prefill", before_kv_tokens=0).graph_mode == "piecewise"
    assert measurement.phase("decode", before_kv_tokens=17).cuda_elapsed_ms == 2.0
    assert measurement.gpu_forward_cuda_ms == 3.75
    with pytest.raises(ValueError, match="were not measured"):
        measurement.phase("decode", before_kv_tokens=18)
    with pytest.raises(ValueError, match="expected workload identity"):
        read_visual_forward_measurement(
            path, manifest_sha256=digest, expected_identity=measurement.identity.model_copy(update={"image_height": 65})
        )


@pytest.mark.parametrize(("file", "match"), [("manifest.json", "manifest SHA-256"), ("trace.parquet", "file size")])
def test_rejects_changed_bytes(tmp_path, file, match):
    path, digest = _fixture(tmp_path)
    changed = tmp_path / file
    payload = changed.read_bytes()
    changed.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
    with pytest.raises(ValueError, match=match):
        read_visual_forward_measurement(path, manifest_sha256=digest)


def test_rejects_files_outside_manifest_directory(tmp_path):
    path, _ = _fixture(tmp_path)
    manifest = json.loads(path.read_bytes())
    (tmp_path / "nested").mkdir()
    for entry in manifest["files"]:
        entry["path"] = "../" + entry["path"]
    escaped, digest = _write_manifest(tmp_path / "nested" / "manifest.json", manifest)
    with pytest.raises(ValueError, match="repository-relative"):
        read_visual_forward_measurement(escaped, manifest_sha256=digest)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"image_encoder_included_in_language_prefill": True}, "separate encoder clock"),
        ({"cache_regime": "warm"}, "cache_regime"),
        ({"batch_size": 2}, "single-request"),
        ({"checkpoint_revision": "b" * 40}, "does not match its manifest"),
        ({"row_count": 3}, "phase counts"),
    ],
)
def test_rejects_incompatible_configuration(tmp_path, overrides, match):
    path, digest = _fixture(tmp_path, metadata_overrides=overrides)
    with pytest.raises(ValueError, match=match):
        read_visual_forward_measurement(path, manifest_sha256=digest)


def test_expected_identity_does_not_fill_missing_measured_geometry(tmp_path):
    path, digest = _fixture(tmp_path)
    reference = read_visual_forward_measurement(path, manifest_sha256=digest)
    incomplete, incomplete_digest = _fixture(
        tmp_path, omit_metadata=("encoded_image_tokens", "image_embedding_width", "measured_gpu_count")
    )
    with pytest.raises(ValueError, match="encoded_image_tokens"):
        read_visual_forward_measurement(
            incomplete, manifest_sha256=incomplete_digest, expected_identity=reference.identity
        )


@pytest.mark.parametrize(
    ("index", "overrides", "match"),
    [
        (0, {"stock_image_method": None}, "encoder interval"),
        (1, {"image_scheduled": False}, "cold image-and-text prefill"),
        (2, {"graph_mode": None}, "KV history"),
        (2, {"computed_tokens": 17}, "KV history"),
        (2, {"cuda_elapsed_ms": float("nan")}, "finite number"),
        (2, {"event_ordinal": 1}, "event order"),
    ],
)
def test_rejects_invalid_phase_rows(tmp_path, index, overrides, match):
    rows = _phase_rows()
    rows[index].update(overrides)
    path, digest = _fixture(tmp_path, rows=rows)
    with pytest.raises(ValueError, match=match):
        read_visual_forward_measurement(path, manifest_sha256=digest)
