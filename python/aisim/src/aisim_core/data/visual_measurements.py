# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read exact, separately recorded visual CUDA phases from a v5 measurement.

This is an offline measurement reader. It does not select a serving estimator
or use text FPM data to fill missing visual measurements.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import fsum
from pathlib import Path
from typing import Annotated, Literal

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StrictBool

from aisim_core.data import _relative
from aisim_core.data.fpm_library import FpmMeasurementFile, FpmMeasurementManifest

VisualPhase = Literal["image_encoder", "prefill", "decode"]
_NonEmpty = Annotated[str, Field(min_length=1)]
_NonNegative = Annotated[int, Field(ge=0)]


class VisualMeasurementIdentity(BaseModel):
    """The model, runtime, and exact visual workload in the measurement."""

    model_config = ConfigDict(strict=True, frozen=True)

    model: _NonEmpty
    checkpoint_revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    system: _NonEmpty
    backend: _NonEmpty
    backend_version: _NonEmpty
    tp: PositiveInt
    batch_size: PositiveInt
    cache_regime: Literal["cold"]
    image_count: PositiveInt
    image_width: PositiveInt
    image_height: PositiveInt
    encoded_image_tokens: PositiveInt
    image_embedding_width: PositiveInt
    input_tokens: PositiveInt
    output_tokens: PositiveInt


class VisualPhaseMeasurement(BaseModel):
    """One measured CUDA interval with its observed execution facts."""

    model_config = ConfigDict(strict=True, frozen=True)

    phase: VisualPhase
    event_ordinal: _NonNegative
    forward_ordinal: _NonNegative
    computed_tokens: _NonNegative | None
    scheduled_tokens: PositiveInt | None
    image_scheduled: StrictBool | None
    graph_mode: _NonEmpty | None
    stock_image_method: _NonEmpty | None
    cuda_elapsed_ms: Annotated[float, Field(gt=0, allow_inf_nan=False)]


@dataclass(frozen=True)
class VisualForwardMeasurement:
    """A SHA-pinned single-request trace with separate encoder and language clocks."""

    identity: VisualMeasurementIdentity
    manifest_sha256: str
    measurement_artifact_id: str
    measurement_protocol_id: str
    image_encoder_boundary: str
    language_forward_boundary: str
    phases: tuple[VisualPhaseMeasurement, ...]

    def phase(self, phase: VisualPhase, *, before_kv_tokens: int | None = None) -> VisualPhaseMeasurement:
        """Return an exact observed phase and KV history, with no interpolation."""
        if before_kv_tokens is not None and type(before_kv_tokens) is not int:
            raise ValueError("before_kv_tokens must be an integer")
        for measured in self.phases:
            if measured.phase == phase and measured.computed_tokens == before_kv_tokens:
                return measured
        raise ValueError("the requested phase and KV history were not measured")

    @property
    def gpu_forward_cuda_ms(self) -> float:
        """Sum the recorded encoder and language CUDA intervals for this request."""
        return fsum(phase.cuda_elapsed_ms for phase in self.phases)


class _VisualMetadata(VisualMeasurementIdentity):
    schema_name: _NonEmpty
    schema_version: Annotated[int, Field(ge=1, le=1)]
    input_modality: Literal["image_and_text"]
    cached_input_tokens: Annotated[int, Field(ge=0, le=0)]
    measured_gpu_count: Annotated[int, Field(ge=1, le=1)]
    model_paths: list[str]
    parquet_sha256: str
    row_count: PositiveInt
    phase_counts: dict[VisualPhase, _NonNegative]
    image_encoder_boundary: _NonEmpty
    language_forward_boundary: _NonEmpty
    image_encoder_included_in_language_prefill: StrictBool


def _read_verified(directory: Path, entry: FpmMeasurementFile) -> bytes:
    path = (directory / _relative(entry.path)).resolve(strict=True)
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError("measurement files must stay inside the manifest directory")
    payload = path.read_bytes()
    if len(payload) != entry.bytes or sha256(payload).hexdigest() != entry.sha256:
        raise ValueError(f"measurement file size or SHA-256 differs: {entry.role}")
    return payload


def _validate_phases(metadata: _VisualMetadata, table_bytes: bytes) -> tuple[VisualPhaseMeasurement, ...]:
    expected_counts = {"image_encoder": 1, "prefill": 1, "decode": metadata.output_tokens - 1}
    table = pq.read_table(BytesIO(table_bytes), columns=list(VisualPhaseMeasurement.model_fields))
    if (
        table.num_rows != metadata.output_tokens + 1
        or metadata.row_count != table.num_rows
        or metadata.phase_counts != expected_counts
    ):
        raise ValueError("visual measurement has the wrong phase counts")

    phases = tuple(VisualPhaseMeasurement.model_validate(row) for row in table.to_pylist())
    encoder, prefill, *decode = phases
    if (
        (encoder.phase, encoder.forward_ordinal) != ("image_encoder", 0)
        or encoder.stock_image_method is None
        or any(
            value is not None
            for value in (
                encoder.computed_tokens,
                encoder.scheduled_tokens,
                encoder.image_scheduled,
                encoder.graph_mode,
            )
        )
    ):
        raise ValueError("a separate CUDA image-encoder interval is required")
    if (
        (prefill.phase, prefill.forward_ordinal, prefill.computed_tokens, prefill.scheduled_tokens)
        != ("prefill", 0, 0, metadata.input_tokens)
        or not prefill.image_scheduled
        or prefill.graph_mode is None
        or prefill.stock_image_method is not None
    ):
        raise ValueError("the cold image-and-text prefill does not match the measured workload")
    for index, phase in enumerate(decode):
        if (
            (phase.phase, phase.forward_ordinal, phase.computed_tokens, phase.scheduled_tokens)
            != ("decode", index + 1, metadata.input_tokens + index, 1)
            or phase.image_scheduled is not False
            or phase.graph_mode is None
            or phase.stock_image_method is not None
        ):
            raise ValueError("the decode trace does not match the measured KV history")
    if any(phase.event_ordinal != index for index, phase in enumerate(phases)):
        raise ValueError("visual measurement event order differs")
    return phases


def read_visual_forward_measurement(
    manifest_path: str | Path,
    *,
    manifest_sha256: str,
    expected_identity: VisualMeasurementIdentity | None = None,
) -> VisualForwardMeasurement:
    """Read a local v5 manifest and its verified cold, single-GPU visual trace.

    Supply the trusted digest of the exact manifest. The manifest identifies
    the benchmark artifact, and the configuration binds the workload and both
    CUDA boundaries. An optional expected identity guards selection when the
    caller already knows the model and visual workload it intends to examine.

    Example::

        from aisim_core.data.visual_measurements import read_visual_forward_measurement

        measurement = read_visual_forward_measurement(
            manifest_path, manifest_sha256=trusted_manifest_sha256
        )
        prefill = measurement.phase("prefill", before_kv_tokens=0)
        total = measurement.gpu_forward_cuda_ms
    """
    path = Path(manifest_path).resolve(strict=True)
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != manifest_sha256:
        raise ValueError("visual measurement manifest SHA-256 differs")
    manifest = FpmMeasurementManifest.model_validate_json(payload)
    truth = [entry for entry in manifest.files if entry.role == "truth"]
    configuration = [entry for entry in manifest.files if entry.role == "configuration"]
    if len(truth) != 1 or len(configuration) != 1:
        raise ValueError("visual measurement requires one truth file and one configuration file")
    if truth[0].format != "parquet" or configuration[0].format != "json":
        raise ValueError("visual measurement requires Parquet truth and JSON configuration")

    raw_metadata = json.loads(_read_verified(path.parent, configuration[0]))
    if not isinstance(raw_metadata, dict):
        raise ValueError("visual measurement configuration must be a JSON object")
    metadata = _VisualMetadata.model_validate({**raw_metadata, "model": manifest.model_id})
    if (
        metadata.model_paths != [manifest.model_id]
        or (metadata.checkpoint_revision, metadata.system, metadata.backend, metadata.backend_version)
        != (manifest.model_revision, manifest.system, manifest.framework, manifest.framework_version)
        or (manifest.parallelism or "").casefold() != f"tp{metadata.tp}"
        or metadata.parquet_sha256 != truth[0].sha256
    ):
        raise ValueError("visual measurement configuration does not match its manifest")
    if metadata.batch_size != 1 or metadata.tp != 1 or metadata.image_encoder_included_in_language_prefill:
        raise ValueError("visual measurement requires a separate encoder clock and a single-request, single-GPU trace")

    identity = VisualMeasurementIdentity.model_validate(
        metadata.model_dump(include=set(VisualMeasurementIdentity.model_fields))
    )
    if expected_identity is not None and identity != expected_identity:
        raise ValueError("visual measurement does not match the expected workload identity")
    phases = _validate_phases(metadata, _read_verified(path.parent, truth[0]))
    return VisualForwardMeasurement(
        identity=identity,
        manifest_sha256=manifest_sha256,
        measurement_artifact_id=manifest.measurement_artifact_id,
        measurement_protocol_id=manifest.measurement_protocol_id,
        image_encoder_boundary=metadata.image_encoder_boundary,
        language_forward_boundary=metadata.language_forward_boundary,
        phases=phases,
    )
