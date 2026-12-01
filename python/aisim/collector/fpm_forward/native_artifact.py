# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict reader for Dynamo PR11509 native self-benchmark rank artifacts."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aisim.fpm_contract import (
    FPM_BENCHMARK_RESULT_GLOB,
    FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION,
    FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSION,
    FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSIONS,
    FPM_POWER_LATENCY_GATE_EDGE_STEPS,
    FPM_POWER_LATENCY_GATE_MIN_STEPS,
    FPM_POWER_MAX_LATENCY_DRIFT_FRAC,
    FPM_POWER_MIN_WINDOW_S,
    FPM_POWER_WINDOW_REL_TOL,
)
from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS
from collector.glm53flash_runtime_identity import BASELINE_VERSIONS

from .planner import FPMCell
from .types import KVWARM_STRATEGIES

logger = logging.getLogger(__name__)

COLLECTOR_PROVENANCE_FILENAME = "collector-provenance.json"


@dataclass(frozen=True, slots=True)
class NativePointMeasurement:
    point: dict[str, Any]
    rank_wall_times: tuple[tuple[int, float], ...]
    # Keep native row provenance for diagnostics, without reinterpreting the
    # formal database's historical prefill kv_seed_regime contract.
    kv_seed_regime: str | None = None
    # Mean power per GPU (W) over the point's power window; None when the
    # window is unavailable, gated, or absent (schema-2 artifacts).
    power_w: float | None = None


# Distinguishes "no artifact seen yet" from a legitimately absent (legacy)
# kvwarm block during cross-rank consistency checking.
_KVWARM_UNSEEN = object()
# The value of a rank whose serving configuration holds no checkpoint evidence, so that it differs from any record.
_NO_CHECKPOINT_EVIDENCE = object()
# What the SGLang launcher writes as ``producer.content.source`` when every prompt of the run was dataset text
# (runtime/sglbench_content.py, CONTENT_TEXT_CHAINS). The runtime modules are staged into the pod and are not
# imported here; a test holds the two values together.
_SGLANG_TEXT_CONTENT_SOURCE = "dataset_text_chains"


def _validate_seed_regime(row: dict[str, Any], path: Path) -> str | None:
    regime = row.get("kv_seed_regime")
    if regime is None:
        return None  # Historical artifacts did not report a row-level regime.
    if not isinstance(regime, str) or not regime:
        raise ValueError(f"native kv_seed_regime must be a non-empty string: {path}")
    # Dynamo's _kvwarm_seed_regime reports these point-injection stamps:
    # https://github.com/ai-dynamo/dynamo/blob/b83b1d9304ebfc624709ac46db32b1b6f1ff1615/components/src/dynamo/vllm/instrumented_scheduler.py#L4721
    stamps = {
        "real_prefix": "prefill_real_seed",
        "fake_prefix": "prefill_fake_prefix",
        "real_kv": "kvwarm_real_kv",
        "fake_fallback": "kvwarm_fake_fallback",
    }
    reasons = set(row["point"].get("sample_reasons") or [])
    observed_stamps = reasons.intersection(stamps.values())
    if regime in stamps and observed_stamps != {stamps[regime]}:
        raise ValueError(f"native kv_seed_regime disagrees with point injection stamps: {path}")
    if regime in {"real_prefix", "fake_prefix"} and row["point"]["point_type"] != "prefill":
        raise ValueError(f"native prefix seed regime requires prefill: {path}")
    # Real-seed staging stamps the path before checking whether any KV needs
    # seeding; an uncached prefill can therefore retain real_prefix provenance.
    # https://github.com/ai-dynamo/dynamo/blob/b83b1d9304ebfc624709ac46db32b1b6f1ff1615/components/src/dynamo/vllm/instrumented_scheduler.py#L4298
    if regime == "fake_prefix" and row["point"]["total_kv_read_tokens"] <= 0:
        raise ValueError(f"native fake prefix seed regime requires cached prefill: {path}")
    if regime not in stamps and observed_stamps:
        raise ValueError(f"native kv_seed_regime disagrees with point injection stamps: {path}")
    return regime


def _validate_kvwarm_contract(cell: FPMCell, kvwarm: object, path: Path) -> dict[str, Any] | None:
    """Validate that engine protocol evidence matches the rendered strategy."""

    if cell.workload_kind != "decode":
        if kvwarm is not None and not isinstance(kvwarm, dict):
            raise TypeError(f"native kvwarm block is not a mapping: {path}")
        return kvwarm
    requires_warm = cell.parallel_strategy in KVWARM_STRATEGIES
    if kvwarm is None:
        if requires_warm:
            raise ValueError(
                f"native decode result lacks required KV warm-up metadata for strategy "
                f"{cell.parallel_strategy!r}: {path}"
            )
        return None
    if not isinstance(kvwarm, dict):
        raise TypeError(f"native kvwarm block is not a mapping: {path}")
    enabled = kvwarm.get("enabled")
    warm_eligible = kvwarm.get("warm_eligible")
    skip_reason = kvwarm.get("skip_reason")
    if not isinstance(enabled, bool):
        raise TypeError(f"native kvwarm.enabled must be a boolean: {path}")
    if not isinstance(warm_eligible, bool):
        raise TypeError(f"native kvwarm.warm_eligible must be a boolean: {path}")
    if warm_eligible and skip_reason is not None:
        raise ValueError(f"native warm-eligible result must not declare kvwarm.skip_reason: {path}")
    if not warm_eligible and (not isinstance(skip_reason, str) or not skip_reason):
        raise ValueError(f"native warm-ineligible result must declare a non-empty kvwarm.skip_reason: {path}")
    if requires_warm and (not enabled or not warm_eligible):
        raise ValueError(
            f"native KV warm-up protocol mismatch for strategy {cell.parallel_strategy!r}: "
            f"enabled={enabled!r}, skip_reason={skip_reason!r}: {path}"
        )
    return kvwarm


@dataclass(frozen=True, slots=True)
class NativeCollection:
    points: tuple[NativePointMeasurement, ...]
    rank_timings: tuple[tuple[int, float, float], ...]
    backend_version: str
    collector_attempt_id: str
    runtime_run_id: str
    runtime_grid_digest: str
    # Engine-reported KV warm-up envelope (warm_eligible/skip_reason/...);
    # None only for artifacts predating the kvwarm-enabled runtime.
    kvwarm_meta: dict[str, Any] | None = None
    input_provenance: dict[str, Any] | None = None
    # Envelope schema shared by every rank artifact; 3 carries power blocks.
    artifact_schema_version: int = FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSION
    # The execution mode of the producer contract that the frozen cell selected: "eager" for DeepSeek V4.1,
    # "native_graph_policy" for GLM-5.3-Flash, None for a cell without an execution identity. Readers of the
    # measurement records apply the contract's rules by this value, never by the artifact's own fields.
    execution_mode: str | None = None


def _zero_kv_prefill_sample(measurements: list[NativePointMeasurement]) -> NativePointMeasurement | None:
    """Prefer the unique ordinary sample over equivalent real-prefix path samples."""
    ordinary = [m for m in measurements if m.kv_seed_regime == "not_applicable"]
    if len(ordinary) != 1:
        return None
    sample = ordinary[0]
    if sample.point["point_type"] != "prefill" or sample.point["total_kv_read_tokens"] != 0:
        return None
    expected = {key: value for key, value in sample.point.items() if key != "benchmark_id"}
    expected["sample_reasons"] = list(expected.get("sample_reasons") or [])
    for measurement in measurements:
        if measurement is sample:
            continue
        if measurement.kv_seed_regime != "real_prefix":
            return None
        point = {key: value for key, value in measurement.point.items() if key != "benchmark_id"}
        point["sample_reasons"] = [
            reason for reason in (point.get("sample_reasons") or []) if reason != "prefill_real_seed"
        ]
        if point != expected:
            return None
    return sample


def select_native_measurements(collection: NativeCollection, *, cell_id: str) -> list[NativePointMeasurement]:
    """Select the formal per-coordinate samples from one validated attempt.

    Used by publication and by repeatability source selection, so the original
    reference timing is identical. Never combine independent repeat attempts.
    """
    # The steady-state decode policy clamps every per-sequence context below
    # the measurable minimum up to it, so several requested plan points can
    # collapse onto one achieved physical coordinate (e.g. batch=3 with
    # requested total-kv 3/4/5/6 all measure total-kv 6). Repeated samples of
    # one coordinate would violate the database's unique-key contract, so keep
    # exactly one per coordinate: the native (unclamped) sample when present,
    # otherwise the clamped sample with the lowest benchmark_id.
    # Real-prefix staging can also emit zero-KV prefill samples beside the
    # ordinary sample of the same work. Only this provenance difference is
    # consolidatable: keep the unique ordinary sample with identical remaining
    # point metadata. Other native collisions remain a hard error. Raw samples
    # stay intact; neither reduction averages timings nor selects by latency.
    grouped: dict[tuple[str, int, int, int], list[NativePointMeasurement]] = {}
    for measurement in collection.points:
        point = measurement.point
        key = (
            str(point["point_type"]),
            int(point["batch_size"]),
            int(point["total_prefill_tokens"]),
            int(point["total_kv_read_tokens"]),
        )
        grouped.setdefault(key, []).append(measurement)
    selected: list[NativePointMeasurement] = []
    dropped_clamped = 0
    dropped_zero_kv = 0
    for key, measurements in grouped.items():
        natives = [m for m in measurements if "context_clamped" not in (m.point.get("sample_reasons") or ())]
        if len(natives) > 1:
            sample = _zero_kv_prefill_sample(measurements)
            if sample is not None:
                selected.append(sample)
                dropped_zero_kv += len(measurements) - 1
                continue
            raise ValueError(
                f"conflicting FPM measurements for physical coordinate {key} in "
                f"{cell_id}: {len(natives)} unclamped samples share one key"
            )
        if natives:
            selected.append(natives[0])
        else:
            selected.append(min(measurements, key=lambda m: int(m.point["benchmark_id"])))
        dropped_clamped += len(measurements) - 1
    if dropped_clamped:
        logger.info(
            "FPM %s: consolidated %d context-clamped duplicate sample(s) onto their achieved physical coordinates",
            cell_id,
            dropped_clamped,
        )
    if dropped_zero_kv:
        logger.info(
            "FPM %s: consolidated %d zero-KV prefill provenance duplicate sample(s) onto their ordinary samples",
            cell_id,
            dropped_zero_kv,
        )

    return selected


def _validate_execution_provenance(cell: FPMCell, payload: dict[str, Any], path: Path) -> dict[str, Any] | None:
    """Config-bound curves require engine evidence for execution and real input.

    The frozen cell selects the producer contract, never the artifact. The planner computes the cell's execution
    identity from the model configuration, and the cell ID and the plan hash cover it. A DeepSeek V4.1 cell accepts
    only the ``eager`` mode of its producer and a GLM-5.3-Flash cell only ``native_graph_policy``. A mode that no
    contract audits is refused, never read as one of them.
    """
    if not cell.execution_identity[0]:
        return None
    # The execution mode of each contract, by the Engram residency of the cell's execution identity.
    # aisim_core.sdk.fpm_identity.execution_identity gives DeepSeek V4.1 "hbm_tp_sharded" and GLM-5.3-Flash
    # "none", and every other model the legacy identity, which has no configuration hash and returned above.
    contract_modes = {"hbm_tp_sharded": "eager", "none": "native_graph_policy"}
    mode = payload.get("execution_mode")
    if mode not in contract_modes.values():
        raise ValueError(f"native execution identity cell has an unaudited execution mode: {mode!r}: {path}")
    residency = dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True))["engram_residency"]
    expected_mode = contract_modes.get(residency)
    if expected_mode is None:
        raise ValueError(f"native execution identity cell has no audited producer contract: {residency!r}: {path}")
    if mode != expected_mode:
        raise ValueError(
            f"native execution identity cell expects execution mode {expected_mode!r}, found {mode!r}: {path}"
        )
    if mode == "native_graph_policy":
        return _validate_glm_provenance(cell, payload, path)
    expected = dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True))
    if payload.get("execution_identity") != expected:
        raise ValueError(f"native execution identity differs from the frozen V4.1 cell: {path}")
    evidence = payload.get("input_provenance")
    if not isinstance(evidence, dict) or evidence.get("source") != "tokenizer_text":
        raise ValueError(f"V4.1 native result requires tokenizer-generated text provenance: {path}")
    for field in ("text_sha256", "token_ids_sha256"):
        value = evidence.get(field)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"V4.1 native result has invalid {field}: {path}")
    if cell.input_text_sha256 and evidence["text_sha256"] != cell.input_text_sha256:
        raise ValueError(f"V4.1 native input text differs from the frozen corpus: {path}")
    if not isinstance(evidence.get("tokenizer_revision"), str) or not evidence["tokenizer_revision"]:
        raise ValueError(f"V4.1 native result has no tokenizer revision: {path}")
    counts = [evidence.get(field) for field in ("token_count", "unique_token_count")]
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 2 for value in counts):
        raise ValueError(f"V4.1 native input corpus must contain multiple tokenizer-generated tokens: {path}")
    if counts[1] > counts[0]:
        raise ValueError(f"V4.1 native input corpus token counts are inconsistent: {path}")
    return evidence


def _same(value: object, expected: object) -> bool:
    """Equality that does not let 1, 1.0 and True stand in for one another."""
    return type(value) is type(expected) and value == expected


def _is_hex(value: object, digits: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{digits}}}", value) is not None


_GLM_RUNTIME = Path(__file__).parent / "runtime" / "glm53flash"


@functools.cache
def _glm_producer_record() -> dict[str, Any]:
    """The ``producer`` record that the supported GLM-5.3-Flash vLLM producer writes.

    The producer (``_glm_enrich`` of runtime/glm53flash/glm53flash_prefix_scheduler.py) imports Dynamo and vLLM, so the
    reader cannot import its constants. The reader keeps them here, and a test keeps them equal to the record that the
    producer writes. The vLLM version is the exact supported runtime. The two digests are those of the pin manifest and
    of the producer file that this collector ships and that a launch of this collector mounts; the producer computes
    both the same way. A campaign of another producer revision is therefore refused.
    """
    return {
        "instrumentation_revision": "54960177085413259859c88bd34ed0734d4c2ea9",
        "runtime_scheduler_revision": "9abd2ef0d908c4bb323e1b8956ea76a5772a1d41",
        "runtime_distribution": "ai-dynamo 1.7.0.dev20261109",
        "real_seed_port_source": (
            "ai-dynamo/dynamo@99dae1f53e5a0534c274223ff9daa97f0b1fc2ea instrumented_scheduler._bench_realseed_*"
        ),
        "queued_metrics_port_source": (
            "ai-dynamo/dynamo@9abd2ef0d908c4bb323e1b8956ea76a5772a1d41 instrumented_scheduler._compute_queued"
        ),
        "vllm_package_version": BASELINE_VERSIONS["vllm"],
        "reviewed_scheduler_api_revision": "4ba787ec9959e566d3b587a796dff07673324da5",
        "runtime_source_manifest_sha256": hashlib.sha256(
            (_GLM_RUNTIME / "runtime-source-sha256.json").read_bytes()
        ).hexdigest(),
        "overlay_sha256": hashlib.sha256((_GLM_RUNTIME / "glm53flash_prefix_scheduler.py").read_bytes()).hexdigest(),
        "context_policy_version": 1,
        "warmup_repeats": 5,
        "measurement_repeats": 10,
    }


def _validate_glm_provenance(cell: FPMCell, payload: dict[str, Any], path: Path) -> dict[str, Any]:
    """Require the evidence that the GLM-5.3-Flash vLLM producer writes beside its graph-timed measurements.

    The producer builds every prefix and decode state from seeded tokens through vLLM's own scheduler, repeats each
    point and keeps the evidence of the repetitions in a sidecar file next to the artifact. Its ``producer`` record
    must equal the record of the supported producer (``_glm_producer_record``). A refusal names the first item that is
    absent or malformed. The caller has already checked that the rows are mappings with mapping points.
    """

    def lacks(field: str) -> ValueError:
        return ValueError(f"native GLM-5.3-Flash result lacks valid {field}: {path}")

    if payload.get("execution_identity") != dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True)):
        raise lacks("execution_identity")
    evidence = payload.get("input_provenance")
    if not isinstance(evidence, dict):
        raise lacks("input_provenance")
    if not _same(evidence.get("source"), "seeded_tokens"):
        raise lacks("input_provenance.source")
    for key in ("generator", "sampling"):
        if not isinstance(evidence.get(key), str) or not evidence[key]:
            raise lacks(f"input_provenance.{key}")
    # The generator version is an integer in the producer's record, like the seed and the token count.
    for key in ("generator_version", "seed", "count"):
        if type(evidence.get(key)) is not int:
            raise lacks(f"input_provenance.{key}")
    # The producer draws a nonempty token stream, so a count below 1 contradicts the input that it records.
    if evidence["count"] < 1:
        raise lacks("input_provenance.count")
    # The generator encodes the seed with int(seed).to_bytes(8, "big") (collector/glm53flash_attention_tokens.py:72), so
    # an unsigned 64-bit integer is the only seed that can have drawn the stream.
    if not 0 <= evidence["seed"] < 2**64:
        raise lacks("input_provenance.seed")
    # The generator draws ids from the half-open range [vocab_low, vocab_high_exclusive). It requires
    # 0 <= vocab_low < vocab_high_exclusive and at most 2**63 ids in the range
    # (collector/glm53flash_attention_tokens.py:68, 80), so the range holds vocab_high_exclusive - vocab_low ids. The
    # producer records both bounds in every artifact.
    low, high = evidence.get("vocab_low"), evidence.get("vocab_high_exclusive")
    if type(low) is not int or low < 0:
        raise lacks("input_provenance.vocab_low")
    if type(high) is not int or not 0 < high - low <= 2**63:
        raise lacks("input_provenance.vocab_high_exclusive")
    # A stream holds at most as many distinct tokens as tokens and as ids to draw from, and a nonempty one holds at
    # least one. The producer records this number in every artifact, so a record without it is refused like any other
    # absent item.
    unique = evidence.get("unique_token_count")
    if type(unique) is not int or not 1 <= unique <= min(evidence["count"], high - low):
        raise lacks("input_provenance.unique_token_count")
    for key in ("tokenizer_json_sha256", "token_ids_sha256"):
        if not _is_hex(evidence.get(key), 64):
            raise lacks(f"input_provenance.{key}")
    if not _is_hex(evidence.get("tokenizer_revision"), 40):
        raise lacks("input_provenance.tokenizer_revision")
    if not _same(evidence.get("chunk_start_alignment"), 4):
        raise lacks("input_provenance.chunk_start_alignment")

    # The sidecar is bound by its name, its digest and its record count, one record per measured point.
    sidecar = path.with_name(f"{path.stem}.repetitions.jsonl")
    manifest = evidence.get("repetition_evidence_manifest")
    raw = sidecar.read_bytes() if sidecar.is_file() else None
    if (
        not isinstance(manifest, dict)
        or raw is None
        or not _same(manifest.get("schema_version"), 1)
        or manifest.get("file") != sidecar.name
        or manifest.get("sha256") != hashlib.sha256(raw).hexdigest()
        or manifest.get("records") != len(raw.splitlines())
        or manifest.get("records") != len(payload["results"])
    ):
        raise lacks("repetition_evidence_manifest")

    kvwarm = payload.get("kvwarm")
    kvwarm = kvwarm if isinstance(kvwarm, dict) else {}
    expected_kvwarm = (
        ("enabled", True),
        ("warm_eligible", True),
        ("skip_reason", None),
        ("method", "native_prefix_cache_real_seed"),
        ("state_protocol", "glm53flash_prefix_cache_real_seed_v1"),
    )
    if any(not _same(kvwarm.get(key), value) for key, value in expected_kvwarm):
        raise lacks("kvwarm")
    if not _same(payload.get("timing_boundary"), "dynamo_vllm_instrumented_scheduler_fpm_wall_time"):
        raise lacks("timing_boundary")
    serving = payload.get("serving_config")
    serving = serving if isinstance(serving, dict) else {}
    for key, value in (("enable_prefix_caching", True), ("async_scheduling", False)):
        if not _same(serving.get(key), value):
            raise lacks(f"serving_config.{key}")
    # The producer record must be the one that the supported producer writes, field by field and with the same JSON
    # types. A field that the record lacks or adds is refused too.
    producer = payload.get("producer")
    if not isinstance(producer, dict):
        raise ValueError(
            f"native GLM-5.3-Flash result lacks valid producer: expected a mapping, found {producer!r}: {path}"
        )
    expected_producer = _glm_producer_record()
    for key, value in expected_producer.items():
        if not _same(producer.get(key), value):
            raise ValueError(
                f"native GLM-5.3-Flash result lacks valid producer.{key}: expected {value!r}, "
                f"found {producer.get(key)!r}: {path}"
            )
    added = sorted(set(producer) - set(expected_producer))
    if added:
        raise ValueError(
            f"native GLM-5.3-Flash result lacks valid producer.{added[0]}: expected no such field, "
            f"found {producer[added[0]]!r}: {path}"
        )

    for row in payload["results"]:
        point = row["point"]
        if not _is_hex(row.get("repetition_evidence_sha256"), 64):
            raise lacks("repetition_evidence_sha256")
        if point.get("point_type") == "decode":
            regime = "real_kv"
        elif _require_int(point, "total_kv_read_tokens") > 0:
            regime = "real_prefix"
        else:
            regime = "not_applicable"
        if row.get("kv_seed_regime") != regime:
            raise lacks("kv_seed_regime")
    return evidence


def _validate_token_streams(payload: dict[str, Any], path: Path) -> None:
    """Verify archived real request histories and completed-forward witnesses."""
    manifest = payload["input_provenance"].get("token_stream_manifest")
    if not isinstance(manifest, dict):
        raise ValueError(f"V4.1 native result lacks token-stream manifest: {path}")
    name = manifest.get("file")
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".token-streams.jsonl"):
        raise ValueError(f"V4.1 token-stream path must be an adjacent JSONL file: {path}")
    raw = path.with_name(name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.get("sha256"):
        raise ValueError(f"V4.1 token-stream manifest SHA mismatch: {path}")
    lines = raw.splitlines()
    schema = manifest.get("schema_version", 1)
    if type(schema) is not int or schema not in (1, 2):
        raise ValueError(f"V4.1 token-stream schema is unsupported: {path}")
    warmups = payload.get("warmup_results", [])
    if not isinstance(warmups, list) or (schema == 1 and warmups):
        raise ValueError(f"V4.1 warmup histories require token-stream schema 2: {path}")
    measured = payload["results"]
    if any(
        not isinstance(row, dict)
        or not isinstance(row.get("point"), dict)
        or type(row["point"].get("benchmark_id")) is not int
        or row["point"].get("point_type") not in ("prefill", "decode")
        or not isinstance(row["point"].get("sample_reasons", []), list)
        for row in measured + warmups
    ):
        raise ValueError(f"V4.1 native result has malformed token-stream points: {path}")
    warmup_ids = set()
    for row in warmups:
        point = row.get("point", {})
        benchmark_id = point.get("benchmark_id")
        if (
            type(benchmark_id) is not int
            or benchmark_id <= len(measured)
            or benchmark_id in warmup_ids
            or "eager_warmup" not in point.get("sample_reasons", [])
        ):
            raise ValueError(f"V4.1 warmup point is not a distinct native eager replica: {path}")
        warmup_ids.add(benchmark_id)
    if schema == 2 and manifest.get("warmup_benchmark_ids") != sorted(warmup_ids):
        raise ValueError(f"V4.1 native eager warmup coverage mismatch: {path}")
    if any("eager_warmup" in row["point"].get("sample_reasons", []) for row in measured):
        raise ValueError(f"V4.1 warmup timing cannot enter measured results: {path}")
    all_results = measured + warmups
    if manifest.get("records") != len(lines) or len(lines) != len(all_results):
        raise ValueError(f"V4.1 token-stream coverage mismatch: {path}")
    streams = {}
    for line in lines:
        stream = json.loads(line)
        if not isinstance(stream, dict):
            raise ValueError(f"V4.1 token-stream record must be an object: {path}")
        benchmark_id = stream.get("benchmark_id")
        if type(benchmark_id) is not int or benchmark_id in streams:
            raise ValueError(f"V4.1 token-stream benchmark ID is invalid or duplicated: {path}")
        expected_role = "warmup" if benchmark_id in warmup_ids else "measurement"
        if schema == 2 and stream.get("sampling_role") != expected_role:
            raise ValueError(f"V4.1 token-stream sampling role mismatch: {path}")
        streams[benchmark_id] = (stream, hashlib.sha256(line).hexdigest())
    if set(streams) != {row["point"]["benchmark_id"] for row in all_results}:
        raise ValueError(f"V4.1 token-stream point identity coverage mismatch: {path}")
    for row in all_results:
        point = row["point"]
        witness = row.get("real_kv_witness")
        stream, digest = streams.get(point["benchmark_id"], ({}, None))
        batch = _require_int(point, "batch_size")
        decode = point["point_type"] == "decode"
        expected_seed = _require_int(point, "total_kv_read_tokens") - (batch if decode else 0)
        if (
            not isinstance(witness, dict)
            or witness.get("same_request") is not True
            or witness.get("allocated_fake_tokens") != 0
            or witness.get("completed_seed_tokens") != expected_seed
            or witness.get("token_stream_sha256") != digest
        ):
            raise ValueError(f"V4.1 native result has invalid completed real-KV witness: {path}")
        requests = stream.get("requests")
        if not isinstance(requests, list) or len(requests) != batch:
            raise ValueError(f"V4.1 token-stream request count mismatch: {path}")
        prompt_total = 0
        for index, request in enumerate(requests):
            if not isinstance(request, dict) or request.get("request_index") != index:
                raise ValueError(f"V4.1 token-stream request order mismatch: {path}")
            for field in ("prompt_token_ids", "output_token_ids"):
                ids = request.get(field)
                if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
                    raise ValueError(f"V4.1 token-stream has invalid real token IDs: {path}")
            prompt_length = len(request["prompt_token_ids"])
            prompt_total += prompt_length
            if request.get("computed_tokens") != prompt_length + (2 if decode else 0):
                raise ValueError(f"V4.1 token-stream computed-token witness mismatch: {path}")
        expected_prompt = expected_seed + (0 if decode else _require_int(point, "total_prefill_tokens"))
        if prompt_total != expected_prompt:
            raise ValueError(f"V4.1 token-stream prompt history differs from the measured point: {path}")


def _without_sidecar_names(evidence: dict[str, Any]) -> dict[str, Any]:
    """Input evidence without the file names of its sidecar manifests, which differ per rank.

    The rest of each manifest, such as its digest and its record count, still has to agree across ranks.
    """
    sidecar_manifests = ("token_stream_manifest", "repetition_evidence_manifest")
    return {
        key: {name: item for name, item in value.items() if name != "file"} if key in sidecar_manifests else value
        for key, value in evidence.items()
    }


def _validate_collector_provenance(
    cell: FPMCell,
    raw_root: Path,
    rank_payloads: list[tuple[Path, dict[str, Any]]],
    *,
    expected_plan_sha256: str | None,
    expected_attempt_id: str | None,
    expected_backend: str = "vllm",
) -> tuple[str, str]:
    pod_names = set()
    for path, _payload in rank_payloads:
        relative = path.relative_to(raw_root)
        if len(relative.parts) < 2:
            raise ValueError(f"native rank artifact is not scoped to a collected pod: {path}")
        pod_names.add(relative.parts[0])

    canonical: dict[str, Any] | None = None
    for pod_name in sorted(pod_names):
        path = raw_root / pod_name / COLLECTOR_PROVENANCE_FILENAME
        if not path.is_file():
            raise ValueError(f"native result is missing Collector provenance: {path}")
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict):
            raise TypeError(f"Collector provenance must be a mapping: {path}")
        if payload.get("schema_name") != "aic_fpm_collector_provenance" or payload.get("schema_version") != 1:
            raise ValueError(f"unsupported Collector provenance schema: {path}")
        if payload.get("cell_id") != cell.cell_id:
            raise ValueError(
                f"Collector provenance cell mismatch: actual={payload.get('cell_id')!r} expected={cell.cell_id!r}"
            )
        plan_sha256 = payload.get("plan_sha256")
        attempt_id = payload.get("attempt_id")
        if not isinstance(plan_sha256, str) or not plan_sha256:
            raise ValueError(f"Collector provenance has no plan identity: {path}")
        if not isinstance(attempt_id, str) or not attempt_id:
            raise ValueError(f"Collector provenance has no attempt identity: {path}")
        if expected_plan_sha256 is not None and plan_sha256 != expected_plan_sha256:
            raise ValueError(
                f"Collector provenance plan mismatch: actual={plan_sha256!r} expected={expected_plan_sha256!r}"
            )
        if expected_attempt_id is not None and attempt_id != expected_attempt_id:
            raise ValueError(
                f"Collector provenance attempt mismatch: actual={attempt_id!r} expected={expected_attempt_id!r}"
            )
        runtime = payload.get("runtime")
        if (
            not isinstance(runtime, dict)
            or runtime.get("backend") != expected_backend
            or not isinstance(runtime.get("backend_version"), str)
            or not runtime["backend_version"]
        ):
            raise ValueError(f"Collector provenance has invalid runtime identity: {path}")
        # Dynamo package/release strings are provenance only. Backend identity
        # and every attempt binding still have to agree across all ranks.
        comparable = {
            **{key: value for key, value in payload.items() if key != "dynamo_version"},
            "runtime": {key: value for key, value in runtime.items() if key != "dynamo_version"},
        }
        if canonical is None:
            canonical = comparable
        elif comparable != canonical:
            raise ValueError(f"Collector provenance differs across pods: {path}")

    assert canonical is not None
    return str(canonical["runtime"]["backend_version"]), str(canonical["attempt_id"])


def _require_int(point: dict[str, Any], key: str) -> int:
    """Native grid coordinates are integers by contract (PR11509 declares int
    fields); a float or bool here means a noncompliant engine build or a
    tampered artifact, and silent truncation would publish a wrong-coordinate
    database row."""

    value = point.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        # ValueError, matching the module's other point-contract violations.
        raise ValueError(f"native point field {key!r} must be an integer, got {value!r}")
    return value


def _expected_scheduled(point: dict[str, Any]) -> dict[str, int]:
    phase = str(point["point_type"])
    batch = _require_int(point, "batch_size")
    total_prefill = _require_int(point, "total_prefill_tokens")
    total_kv = _require_int(point, "total_kv_read_tokens")
    if batch < 1 or min(total_prefill, total_kv) < 0:
        raise ValueError(f"native point has invalid totals: {point}")
    if phase == "prefill":
        # Every scheduled prefill request contributes at least one token, so a
        # total below the request count is a physically impossible coordinate.
        if total_prefill < batch:
            raise ValueError(f"native prefill point schedules fewer tokens than requests: {point}")
        return {
            "num_prefill_requests": batch,
            "sum_prefill_tokens": total_prefill,
            "sum_prefill_kv_tokens": total_kv,
            "num_decode_requests": 0,
            "sum_decode_kv_tokens": 0,
        }
    if phase == "decode":
        if total_prefill != 0:
            raise ValueError(f"native decode point carries prefill tokens: {point}")
        # Every decode request reads at least one KV token of context.
        if total_kv < batch:
            raise ValueError(f"native decode point reads fewer KV tokens than requests: {point}")
        return {
            "num_prefill_requests": 0,
            "sum_prefill_tokens": 0,
            "sum_prefill_kv_tokens": 0,
            "num_decode_requests": batch,
            "sum_decode_kv_tokens": total_kv,
        }
    raise ValueError(f"unknown native point type: {phase!r}")


_POWER_KEYS = frozenset(
    {
        "status",
        "unavailable_reason",
        "gpu_energy",
        "window_s",
        "window_iterations",
        "kv_drift_tokens",
        "step_wall_times_s",
    }
)


def _validate_power(point: dict[str, Any], power: object) -> dict[str, Any] | None:
    """Validate one rank's schema-3 power block; None is a well-formed failure report.

    The step timings are checked by the decode latency gate, which leaves the
    point unpowered instead of failing the cell.
    """
    if not isinstance(power, dict) or set(power) != _POWER_KEYS:
        raise ValueError(f"native FPM power block must have exactly the keys {sorted(_POWER_KEYS)}: {power!r}")
    window = (power["window_s"], power["window_iterations"], power["kv_drift_tokens"], power["step_wall_times_s"])
    if power["status"] == "unavailable":
        reason = power["unavailable_reason"]
        if not isinstance(reason, str) or not reason.strip() or power["gpu_energy"] != [] or window != (None,) * 4:
            raise ValueError(f"native FPM power block is a malformed unavailable report: {power!r}")
        return None
    if power["status"] != "measured" or power["unavailable_reason"] is not None:
        raise ValueError(f"native FPM power block has an invalid status: {power!r}")
    energy = power["gpu_energy"]
    if not isinstance(energy, list) or not energy:
        raise ValueError(f"native FPM measured power has no GPU energy: {power!r}")
    for entry in energy:
        value = entry.get("energy_wms") if isinstance(entry, dict) else None
        if (
            not isinstance(entry, dict)
            or set(entry) != {"gpu_uuid", "energy_wms"}
            or not isinstance(entry["gpu_uuid"], str)
            or not entry["gpu_uuid"]
            or isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"native FPM power has an invalid GPU energy entry: {entry!r}")
    window_s, iterations, drift, _step_wall_times = window
    if (
        isinstance(window_s, bool)
        or not isinstance(window_s, int | float)
        or not math.isfinite(window_s)
        or window_s < FPM_POWER_MIN_WINDOW_S
    ):
        raise ValueError(f"native FPM measured power window must be at least {FPM_POWER_MIN_WINDOW_S}s: {power!r}")
    if type(iterations) is not int or iterations < 1:
        raise ValueError(f"native FPM power window_iterations must be a positive integer: {power!r}")
    if type(drift) is not int or drift < 0 or (point["point_type"] == "prefill" and drift != 0):
        raise ValueError(f"native FPM power kv_drift_tokens is invalid for {point['point_type']}: {power!r}")
    return power


def _decode_latency_gate(step_wall_times: object, window_iterations: int) -> str | None:
    """Decode power gate on one rank's window step wall times.

    Accepts (None) when the median of the last FPM_POWER_LATENCY_GATE_EDGE_STEPS
    steps is within FPM_POWER_MAX_LATENCY_DRIFT_FRAC of the median of the first
    ones, inclusive; otherwise returns why the point keeps latency without
    power. A decode window completes one step per repeat, so a list whose
    length differs from ``window_iterations`` is invalid evidence. Latency
    stability is a proxy: a power change at constant latency, or an excursion
    that recovers before the window ends, is not detected.
    """
    if (
        not isinstance(step_wall_times, list)
        or len(step_wall_times) != window_iterations
        or any(
            isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0
            for value in step_wall_times
        )
    ):
        return "latency_evidence_invalid"
    if len(step_wall_times) < FPM_POWER_LATENCY_GATE_MIN_STEPS:
        return "latency_evidence_insufficient"
    first = statistics.median(step_wall_times[:FPM_POWER_LATENCY_GATE_EDGE_STEPS])
    last = statistics.median(step_wall_times[-FPM_POWER_LATENCY_GATE_EDGE_STEPS:])
    change, bound = abs(last - first), FPM_POWER_MAX_LATENCY_DRIFT_FRAC * first
    # Exactly the bound passes; isclose keeps that true under float rounding.
    if change > bound and not math.isclose(change, bound, rel_tol=1e-9):
        return "latency_drift"
    return None


def _point_power_w(
    cell: FPMCell, point: dict[str, Any], powers: list[dict[str, Any] | None]
) -> tuple[float | None, str]:
    """Combine every rank's power block of one synchronized point.

    Returns ``(power_w, status)``: W per GPU averaged over all GPUs, or None
    with the reason. Malformed cross-rank evidence raises.
    """
    benchmark_id = point["benchmark_id"]
    measured = [power for power in powers if power is not None]
    if len(measured) < len(powers):
        if measured:
            logger.warning(
                "FPM %s benchmark_id=%s: %d of %d ranks measured power; the point has no power",
                cell.cell_id,
                benchmark_id,
                len(measured),
                len(powers),
            )
        return None, "unavailable"
    uuids = [entry["gpu_uuid"] for power in measured for entry in power["gpu_energy"]]
    if len(set(uuids)) != len(uuids):
        raise ValueError(f"native power reports a GPU twice for benchmark_id={benchmark_id}: {sorted(uuids)}")
    if len(uuids) != cell.topology.total_gpus:
        raise ValueError(
            f"native power covers {len(uuids)} GPUs, expected {cell.topology.total_gpus} "
            f"for benchmark_id={benchmark_id}"
        )
    # Every rank ran the same synchronized window (D1); disagreement is a
    # broken contract, never averaged away.
    if len({power["window_iterations"] for power in measured}) != 1:
        raise ValueError(f"native power window_iterations differ across ranks for benchmark_id={benchmark_id}")
    window_s = max(power["window_s"] for power in measured)
    if any(not math.isclose(power["window_s"], window_s, rel_tol=FPM_POWER_WINDOW_REL_TOL) for power in measured):
        raise ValueError(f"native power window_s differs across ranks for benchmark_id={benchmark_id}")
    # Decode repeats append KV (D2); the window qualifies by its measured step
    # latency on every rank, and the KV growth stays a diagnostic. Prefill
    # repeats are identical requests.
    if point["point_type"] == "decode":
        for power in measured:
            reason = _decode_latency_gate(power["step_wall_times_s"], power["window_iterations"])
            if reason is not None:
                return None, reason
    energy_wms = sum(entry["energy_wms"] for power in measured for entry in power["gpu_energy"])
    return energy_wms / cell.topology.total_gpus / (window_s * 1000.0), "measured"


def _validate_fpm(
    point: dict[str, Any], fpm: object, *, rank: int, schema_version: int
) -> tuple[float, dict[str, Any] | None]:
    """Return the FPM's wall time and, for schema 3, its measured power block."""
    if not isinstance(fpm, dict):
        raise TypeError("native FPM sample must be a mapping")
    benchmark_id = _require_int(point, "benchmark_id")
    if int(fpm.get("counter_id", -1)) != benchmark_id:
        raise ValueError(
            f"native FPM counter mismatch: counter_id={fpm.get('counter_id')!r}, benchmark_id={benchmark_id}"
        )
    if int(fpm.get("dp_rank", -1)) != rank:
        raise ValueError(f"native FPM rank mismatch: fpm={fpm.get('dp_rank')!r}, artifact={rank}")
    wall_time = float(fpm.get("wall_time", 0.0))
    if not math.isfinite(wall_time) or wall_time <= 0:
        raise ValueError(f"native FPM has invalid wall_time={wall_time}")
    scheduled = fpm.get("scheduled_requests")
    if not isinstance(scheduled, dict):
        raise TypeError("native FPM scheduled_requests must be a mapping")
    expected = _expected_scheduled(point)
    mismatches = {key: (scheduled.get(key), value) for key, value in expected.items() if scheduled.get(key) != value}
    if mismatches:
        raise ValueError(f"native FPM workload mismatch: {mismatches}")
    if schema_version != FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION:
        if "power" in fpm:
            raise ValueError(f"native FPM carries power in a schema-{schema_version} artifact")
        return wall_time, None
    if "power" not in fpm:
        raise ValueError("native FPM lacks its power block in a schema-3 artifact")
    return wall_time, _validate_power(point, fpm["power"])


def _rank_artifacts(raw_root: Path) -> list[tuple[Path, dict[str, Any]]]:
    artifacts = []
    for path in sorted(raw_root.glob(f"**/{FPM_BENCHMARK_RESULT_GLOB}")):
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict):
            raise TypeError(f"native benchmark artifact is not a mapping: {path}")
        if path.stem.endswith("_merged_worker_probe"):
            # Dynamo retains post-run RPC evidence separately from timing rows.
            if payload.get("schema") != "dynamo.fpm.benchmark_worker_probe" or payload.get("schema_version") != 1:
                raise ValueError(f"unsupported native worker probe sidecar: {path}")
            continue
        if payload.get("artifact_type") == "merged" or path.stem.endswith("_merged"):
            continue
        artifacts.append((path, payload))
    return artifacts


def plan_is_moe(plan: object) -> bool | None:
    """Whether the model of ``plan`` has expert layers, for ``expected_moe`` of ``validate_native_collection``.

    None for a plan that does not say: the capability record of a plan is optional for the callers that hand
    over a stand-in.
    """
    is_moe = getattr(getattr(plan, "capability", None), "is_moe", None)
    return is_moe if isinstance(is_moe, bool) else None


def plan_points_source(plan: object) -> tuple[str, str | None] | None:
    """Where the points of an SGLang cell of ``plan`` come from, for ``expected_points`` of the validator.

    ``("manifest", sha256)`` for a plan with a frozen points file, where the digest is that of the file the
    runner stages (runner.py ``_stage_points_file``), and ``("generated", None)`` for a plan without one. This
    holds for every cell of an SGLang plan and for a smoke of it: a plan with a points file runs no smoke
    (runner.py ``_cell_points``), and the list a plan generates for itself belongs to a vLLM architecture.

    None for a plan of another backend, whose rank files are not held against it, and for a plan that does
    not say: the options of a plan are optional for the callers that hand over a stand-in.

    A saved plan keeps the points and not their digest (runtime_memory.py ``saved_plan_identity``). The
    digest is then made here as the freezer makes it (config.py ``_freeze_benchmark_points``): of the
    canonical text of the points, which is the text the runner stages.
    """
    options = getattr(plan, "options", None)
    if getattr(plan, "backend", None) != "sglang" or not hasattr(options, "benchmark_points_json"):
        return None
    points_json = options.benchmark_points_json
    if points_json is None:
        return ("generated", None)
    digest = getattr(options, "benchmark_points_sha256", None)
    if not isinstance(digest, str) or not digest:
        canonical = json.dumps(
            json.loads(points_json), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return ("manifest", digest)


def _validate_sglang_points_source(expected: tuple[str, str | None], payload: dict, path: Path) -> None:
    """Refuse an SGLang rank artifact whose pod did not measure the points its plan names.

    The points of a cell are those of its plan: the launcher's generated grid, or the points file the plan
    froze. The cell says which in its command (sglang_fpm_builder.py ``_POINTS_SOURCE_FLAG``), and the
    launcher then reads no points file from its environment. A launcher that was started without the flag
    reads ``DYN_BENCHMARK_POINTS_FILE``, which a pod can inherit: with a valid one-point file in it, a cell
    of a plan without a points file runs that one point, completes, and passes every other rule of this
    module, which count the points a file says it expected. Its one row would be published as the cell.

    The launcher records what it measured in every rank file: ``config.points_source``, ``generated`` or
    ``manifest`` (runtime/sglbench_launcher.py ``_benchmark_config``), and ``producer.points_file``, None or
    the name and the SHA256 of the file it read. Both are held against ``expected``, which is
    ``plan_points_source`` of the plan. The name of the file is not compared: it is a place in the pod.

    Run in the unit tests only, on the files the launcher writes there with a FAKE in the place of SGLang.
    """
    source, digest = expected
    config = payload.get("config")
    producer = payload.get("producer")
    found_source = config.get("points_source") if isinstance(config, dict) else None
    found_file = producer.get("points_file") if isinstance(producer, dict) else None
    found_digest = found_file.get("sha256") if isinstance(found_file, dict) else None
    if source == "generated":
        wanted = "the generated grid (config.points_source 'generated', producer.points_file None)"
        matches = found_source == "generated" and found_file is None
    else:
        wanted = (
            f"the points file of the plan (config.points_source 'manifest', producer.points_file.sha256 {digest!r})"
        )
        matches = found_source == "manifest" and found_digest == digest
    if not matches:
        raise ValueError(
            f"native SGLang rank artifact did not measure the points of its plan: the plan names {wanted}, "
            f"found config.points_source {found_source!r} and producer.points_file {found_file!r}: {path}"
        )


# The dtypes of the engine's KV pool that each KV-cache label of an SGLang cell stands for, as the pod records
# them: the text of a torch dtype. ``_validate_sglang_kv_cache_dtype`` says why each is there and which label
# has no entry.
_SGLANG_STORED_KV_DTYPES = {
    "bfloat16": ("torch.bfloat16",),
    "fp8": ("torch.float8_e4m3fn",),
    "nvfp4": ("torch.float4_e2m1fn_x2",),
}
# The argument SGLang must have resolved, for a label whose stored dtype does not say which KV cache it is.
# SGLang stores its two FP4 recipes, ``nvfp4`` and ``fp4_mx_block16``, in one torch dtype, and the pool of a
# model without MLA attention takes its recipe from the argument. ``fp8`` has no entry, although SGLang stores
# its ``mxfp8`` pool in the dtype of ``fp8_e4m3`` as well: ``_validate_sglang_kv_cache_dtype`` says so.
_SGLANG_KV_CACHE_ARGUMENTS = {"nvfp4": "nvfp4"}


def _validate_sglang_kv_cache_dtype(cell: FPMCell, producer: object, path: Path) -> None:
    """Refuse an SGLang rank artifact whose engine did not store the KV cache its cell is labelled with.

    Every row of a cell carries the cell's ``kv_cache_dtype`` as its KV-cache mode, and AISim's reader matches
    that label exactly. The cell builder writes the label ``bfloat16`` as ``--kv-cache-dtype auto`` and the
    label ``fp8`` as ``fp8_e4m3`` (sglang_fpm_builder.py, ``_KV_CACHE_DTYPES``). SGLang makes its own choice
    of ``auto``, at two moments (read in its source at v0.5.22 and v0.5.23, under ``python/sglang/srt``; the
    collector README, "KV cache of a bfloat16 cell", names the rules):

    - when it resolves its arguments, where its overrides turn ``auto`` into ``fp8_e4m3`` for some
      architectures (``arg_groups/overrides.py``). The launcher records what resolution left as
      ``producer.kv_cache_dtype`` (runtime/sglbench_launcher.py, ``_resolved_settings``);
    - when the engine is built, in every scheduler process once it has loaded the model: with ``auto`` the
      pool gets the dtype of the model, or an FP8 dtype when the quantization config of the model asks for an
      FP8 KV cache (``mem_cache/kv_cache_dtype.py``, ``configure_kv_cache_dtype``). The recorder reads the
      dtype the pool was built with, ``ModelRunner.kv_cache_dtype`` (``model_executor/model_runner.py``), in
      every scheduler process, the driver requires all of them to report the same one, and writes its text
      as ``producer.kv_cache_stored_dtype`` (runtime/sglbench_recorder.py, runtime/sglbench_driver.py).

    A ``bfloat16`` cell of such a checkpoint completes and passes every other rule of this module, and its
    times, measured with an FP8 KV cache, would be published under the label ``bfloat16``. This rule holds
    the stored dtype against the label, for every rank file of every SGLang cell, whatever the plan says of
    expert layers and also for a caller without a plan.

    AISim has four KV-cache labels: the three that ``--fpm-kv-cache-dtypes`` can name (capabilities.py,
    ``_normalize_kv_dtype``: ``bfloat16``, ``fp8`` and ``int8``), and ``nvfp4``, which it infers for a
    checkpoint whose quantization config declares an NVFP4 KV cache. A plan made today carries one of the
    first three. Planning refuses a checkpoint whose own KV cache is NVFP4, unless the option names another
    dtype for its cells (capabilities.py, ``checkpoint_fmha_quant_mode``, with the text ``unsupported FPM
    KV-cache dtype 'nvfp4'``). The rule of ``nvfp4`` is there for a caller that hands this function a cell
    with that label, and for a plan once planning admits it. What each label stands for:

    - ``bfloat16`` stands for ``torch.bfloat16`` only. A float16 pool is refused, although its values are
      as wide: AISim has no KV-cache mode for float16, so its rows would carry ``bfloat16`` as their
      KV-cache mode and as their attention mode, and a lookup for a bfloat16 engine would match a time
      measured with a float16 pool. SGLang loads many checkpoints in float16: one whose config names
      float16, and one whose config names float32 or no dtype unless the model is a Gemma
      (``configs/model_config.py``, ``_get_and_verify_dtype``). A ``bfloat16`` cell of such a checkpoint
      runs to the end in its pod and publishes no row, until the writer and the reader carry a mode of
      their own for float16;
    - ``fp8`` stands for ``torch.float8_e4m3fn`` only, the dtype SGLang stores for ``fp8_e4m3`` on an NVIDIA
      GPU. Its other FP8 dtypes are the one of ``fp8_e5m2``, which no cell asks for, and the one of an AMD
      GPU, which the launcher refuses. SGLang stores ``torch.float8_e4m3fn`` for its argument ``mxfp8`` as
      well, which builds another pool. No cell asks for that argument and no override of SGLang read at
      either tag gives it, and the argument of an ``fp8`` cell is not compared: the files of a pod that ran
      ``mxfp8`` would pass for an ``fp8`` cell;
    - ``nvfp4`` stands for ``torch.float4_e2m1fn_x2`` together with a resolved argument of ``nvfp4``. The
      cell builder passes the label on to SGLang under the same name, and SGLang stores that dtype for it
      (``mem_cache/kv_cache_dtype.py``). It stores the same dtype for its other FP4 recipe, the argument
      ``fp4_mx_block16``. For a model without MLA attention the pool takes its recipe from the argument:
      SGLang's resolver of the recipe takes the argument and refuses the dtype, which names no recipe
      (``layers/quantization/fp4_kv_cache_quant_method.py``, ``resolve_kv_cache_quant``). So for this label
      ``producer.kv_cache_dtype`` is compared as well, and a block without it is refused. For a model with
      MLA attention SGLang builds no engine with ``nvfp4``: the argument makes ``trtllm_mha`` the decode
      backend (``arg_groups/kv_cache_hook.py``), and that backend refuses such a model
      (``layers/attention/attention_registry.py``);
    - ``int8``, which only ``--fpm-kv-cache-dtypes`` gives, has no rule. The cell builder refuses such a cell
      when it is rendered, so no pod writes a file for it.

    A label without a rule is refused, whatever the file records, so that no row is published with a
    KV-cache mode that nothing compared.

    ``producer.kv_cache_stored_dtype`` must be there as a string: a file without the key, or with another
    value, is refused. For the labels ``bfloat16`` and ``fp8``, ``producer.kv_cache_dtype`` is named in the
    refusal and compared with nothing: the resolved argument is not the stored dtype, and a block without it
    is not refused for that. The launcher writes its key before it builds the engine, and the driver writes
    the stored dtype once every recorder header was accepted, so the result files of every run that
    completed hold both. A launcher of an earlier revision wrote neither. Its result files belong to a plan
    of that source revision, and the revision is part of the plan hash (planner.py, ``aic_revision``), so
    under a plan made from this source such a file is refused for its plan before this rule
    (``_validate_collector_provenance``). Where ``FPM_COLLECTOR_SOURCE_REVISION`` holds the revision at one
    value, such a file reaches this rule and is refused by it for the missing key.

    Not covered: a pool whose dtype is not the model runner's. The unified KV pool of DeepSeek V4, which
    ``SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton`` selects on an AMD GPU, does not follow
    ``--kv-cache-dtype`` in either direction: it stores bfloat16, and FP8 under
    ``SGLANG_DSV4_UNIFIED_KV_FP8`` (``model_executor/pool_configurator.py``, ``DSV4PoolConfigurator``), so
    the recorded dtype would not be that pool's. The launcher refuses an AMD GPU, and the cells of DeepSeek
    V4 are refused today, when they are rendered or in the pod. The README section named above says where
    the two variables take effect. And at v0.5.23 the pool of a MiniMax-M3 checkpoint with NVFP4 packed
    experts, on a Blackwell GPU, packs its keys and values as NVFP4 while the argument must be ``fp8_e4m3``
    and the runner holds the FP8 dtype (``mem_cache/minimax_m3_nvfp4_pool.py``, ``MiniMaxM3Nvfp4KVPool``),
    so an ``fp8`` cell of such a checkpoint would pass over an NVFP4 pool. The cells of MiniMax-M3 are
    refused when they are rendered.

    What ran: on 2026-11-25 this rule accepted the rank files of five smoke cells of a dense model
    (``Qwen/Qwen3-0.6B``) that the launcher wrote on H200 GPUs, collected through AISim's collector. With
    SGLang 0.5.23: a prefill cell on one GPU for each of the labels ``bfloat16`` and ``fp8``, and a
    ``bfloat16`` prefill cell at a tensor-parallel size of 2. With SGLang 0.5.22: a decode cell on one GPU
    for each of the two labels. The ``bfloat16`` cells recorded the stored dtype ``torch.bfloat16`` and the
    resolved argument ``auto``, the ``fp8`` cells ``torch.float8_e4m3fn`` and ``fp8_e4m3``. The files of
    each cell were then held against every other label, by a call of ``validate_native_collection`` with
    the label of the cell replaced, and each was refused with a text of this rule (``nvfp4`` had no rule
    then). The files of the runs are not kept in this repository.

    Not run on an engine: a checkpoint for which SGLang makes an FP8 pool of ``auto``, which is the case
    this rule is there for; a model that SGLang loads in float16; a cell of a MoE plan and a cell under DP
    attention with the two keys; a refusal inside a collection; a cell labelled ``nvfp4``. These have run
    in the tests only, on typed-in files and on the files the launcher writes there with a FAKE in the
    place of SGLang, whose FAKE scheduler holds a FAKE dtype. The rule of ``nvfp4`` was read in SGLang's
    source at v0.5.22 and v0.5.23: no model config packaged with AISim gives a cell that label, and SGLang
    accepts the argument on a Blackwell GPU only (``arg_groups/kv_cache_hook.py``,
    ``handle_kv4_compatibility``).
    """
    label = cell.kv_cache_dtype
    block = producer if isinstance(producer, dict) else {}
    resolved = block.get("kv_cache_dtype")
    if "kv_cache_stored_dtype" in block:
        stored = block["kv_cache_stored_dtype"]
        found = repr(stored)
    else:
        stored = None
        found = "no producer.kv_cache_stored_dtype"
    allowed = _SGLANG_STORED_KV_DTYPES.get(label)
    if allowed is None:
        raise ValueError(
            "native SGLang rank artifact cannot be held against the KV cache of its cell: no rule says which "
            f"producer.kv_cache_stored_dtype the cell's kv_cache_dtype {label!r} stands for, found {found} "
            f"(producer.kv_cache_dtype {resolved!r}): {path}"
        )
    stands_for = " or ".join(repr(name) for name in allowed)
    argument = _SGLANG_KV_CACHE_ARGUMENTS.get(label)
    if argument is not None:
        stands_for += f" with producer.kv_cache_dtype {argument!r}"
    if not isinstance(stored, str) or stored not in allowed or (argument is not None and resolved != argument):
        raise ValueError(
            "native SGLang rank artifact did not store the KV cache of its cell: the cell's kv_cache_dtype "
            f"{label!r} stands for producer.kv_cache_stored_dtype {stands_for}, "
            f"found {found} (producer.kv_cache_dtype {resolved!r}): {path}"
        )


def _validate_sglang_moe_producer(cell: FPMCell, producer: object, path: Path) -> None:
    """Refuse an SGLang rank artifact whose pod did not run a MoE cell the way its plan describes it.

    The rows of a cell take their labels from the plan: the parallel strategy and the tensor-parallel,
    data-parallel and expert-parallel sizes are the cell's. The pod decides two things by itself
    (runtime/sglbench_launcher.py) and records them in the producer block: the sizes SGLang resolved
    (``tp_size``, ``attn_dp_size`` and the ``moe`` block) are written by the launcher, ``content`` by
    runtime/sglbench_driver.py, ``_own_producer_facts``:

    - the content. Without a content word the launcher sends dataset text only when the model config it loaded
      shows expert layers. A pod that finds none sends seeded token ids, whose routing to the experts is not
      that of text;
    - the layout. Without DP attention the launcher accepts two expert-parallel sizes at any tensor-parallel
      size: 1, and the tensor-parallel size itself. The first is the layout of a pure TP cell, where every
      rank holds a slice of every expert, and the second that of a TEP cell. The launcher is not told
      which of the two its cell is, so a command whose ``--ep-size`` does not fit the cell (a TEP command that
      reached the pod without the flag, a pure TP command with it) runs the other layout. (Under DP attention
      the launcher requires ``ep_size == tp_size``.)

    Each such run completes and passes every other rule of this module. This rule holds them against the cell:
    the content source must be dataset text, and the three recorded sizes must be the ones SGLang resolves for
    the cell. A pod that found no expert layers records no ``moe`` block and is refused here as well.

    The mapping, for the cells planning admits for this backend (planner.py,
    ``_require_sglang_launcher_cells``). SGLang's ``tp_size`` counts every rank of the engine, so it is the
    cell's ``tp`` times its ``dp``; its ``ep_size`` is the cell's ``moe_ep``; its ``attn_dp_size`` is the
    cell's ``dp``. For the one-GPU cell, a pure TP cell and a TEP cell that is ``tp``, ``moe_ep`` and 1: N, 1
    and 1 for a pure TP cell of N GPUs and N, N and 1 for its TEP cell, so the second size alone tells the
    two apart. For a DEP cell of D ranks it is D, D and D.

    A pod that ran a DEP cell without ``--attn-dp-size``, or with the sizes of another GPU count, writes
    another number of rank files and is refused before this rule, by the ``dp`` block rule of
    ``validate_native_collection`` (``native DP metadata mismatch``). The third size is compared all the same,
    so that the labels the launcher writes itself are not the only evidence: the ``dp`` block and the rank of
    every forward-pass record are such labels, a pod that ran two tensor-parallel ranks under the labels of two
    data-parallel ranks would pass every other rule, and ``attn_dp_size`` is what SGLang resolved.

    Each of the three sizes must be there as an int, and a bool is not one. A producer block without
    ``attn_dp_size`` is refused like a block without one of the other two sizes. The launcher writes the key
    before it builds the engine, with 1 for a run without DP attention (runtime/sglbench_launcher.py,
    ``_resolved_settings``), so the result files of every run that completed hold it. The launcher wrote no such
    key before it ran DP attention. A result file of that time belongs to a plan of that source revision. The
    revision is part of the plan hash (planner.py, ``aic_revision``), so under a plan made from this source such
    a file is refused for its plan before this rule (``_validate_collector_provenance``). Where
    ``FPM_COLLECTOR_SOURCE_REVISION`` holds the revision at one value, such a file gets past that rule. It
    holds no ``kv_cache_stored_dtype`` either, so the KV-cache rule, which is made for every rank file before
    this one, refuses it (``_validate_sglang_kv_cache_dtype``). A block that holds the KV-cache keys and no
    ``attn_dp_size`` is refused by this rule.

    What ran (the collector README, "DEP cells", has the whole account): the mapping was read in SGLang's
    source at v0.5.22 and v0.5.23 (``python/sglang/srt/runtime_context.py``, ``derive_attn_tp_size`` and
    ``num_dp_ranks_of``). On 2026-11-18 this rule accepted the rank files of the DEP cells of two ranks that
    the launcher wrote on H200 GPUs, the cells of a smoke grid at each release and the cells of the default
    grid at v0.5.23, with the recorded sizes 2, 2 and 2. On 2026-11-23 it accepted the rank files of the pure TP
    cells of two GPUs with the recorded sizes 2, 1 and 1: the cells of a smoke grid at each release and the cells
    of the default grid at v0.5.23. Inside a collection its refusals have run in the tests only, on typed-in
    files. Called by hand on the rank files of one smoke campaign of the default preset at v0.5.23, it refused
    each of the DEP, pure TP and TEP results for the cells of the other two layouts.
    """
    content = producer.get("content") if isinstance(producer, dict) else None
    source = content.get("source") if isinstance(content, dict) else None
    if source != _SGLANG_TEXT_CONTENT_SOURCE:
        raise ValueError(
            "native SGLang rank artifact of a MoE plan did not send dataset text: "
            f"expected producer.content.source {_SGLANG_TEXT_CONTENT_SOURCE!r}, found {source!r}: {path}"
        )
    moe = producer.get("moe")
    found = (
        producer.get("tp_size"),
        moe.get("ep_size") if isinstance(moe, dict) else None,
        producer.get("attn_dp_size"),
    )
    expected = (cell.topology.tp * cell.topology.dp, cell.topology.moe_ep, cell.topology.dp)
    # ``type`` and not ``isinstance``: True equals 1, and a size is never a bool.
    if any(type(size) is not int for size in found) or found != expected:
        raise ValueError(
            "native SGLang rank artifact of a MoE plan did not run the layout of its cell: "
            f"expected producer.tp_size {expected[0]}, producer.moe.ep_size {expected[1]} and "
            f"producer.attn_dp_size {expected[2]}, found {found[0]!r}, {found[1]!r} and {found[2]!r}: {path}"
        )


def _validate_sglang_dense_producer(cell: FPMCell, producer: object, path: Path) -> None:
    """Refuse an SGLang rank artifact whose pod did not run a cell of a dense plan in the layout of the cell.

    The plan of a model without expert layers holds tensor-parallel cells only (planner.py,
    ``_require_sglang_launcher_cells``): the one-GPU cell and a cell for each larger tensor-parallel size,
    each with one data-parallel rank. The rows of a cell take the tensor-parallel size from the plan. The
    launcher is not told it (runtime/sglbench_launcher.py): it records the ``tp_size`` SGLang resolved and
    has the driver wait for that many scheduler processes (``_resolved_settings``). So a command that reached
    the pod with another ``--tp-size``, or without one, runs, completes and passes every other rule of this
    module, and its times would be published under the tensor-parallel size of the cell.

    This rule holds three keys of the producer block against the cell:

    - ``tp_size`` must be the cell's ``tp``;
    - ``attn_dp_size`` must be 1, for the one data-parallel rank of the cell. The launcher admits DP attention
      only for a model in which it finds expert layers (``_check_dp_attention``). Such a run writes a rank
      file for each of its ranks and is refused before this rule for their number, by the ``dp`` block rule
      of ``validate_native_collection`` (``native DP metadata mismatch``). The size is compared all the same,
      for the reason ``_validate_sglang_moe_producer`` gives;
    - ``moe`` must be null or a block whose ``ep_size`` is 1. The launcher's test for expert layers
      (runtime/sglbench_compat.py, ``EXPERT_KEYS``: a truthy value of one of six config keys) is wider than
      the plan's (capabilities.py, ``_is_moe``: a count above 1 in one of three of them), so a model the plan
      takes for dense can be one the launcher takes for a MoE model. For such a model the launcher records a
      ``moe`` block and accepts two expert-parallel sizes (``_check_expert_parallel``). With 1 every
      tensor-parallel rank holds a slice of every expert, which is tensor parallelism alone and the layout
      of the cell, so that block is accepted. With the tensor-parallel size every rank holds whole experts,
      the TEP layout, which no cell of a dense plan describes, so that block is refused. For a model in
      which the launcher finds no expert layers it records null and refuses every expert-parallel size but
      1.

    Each of the two sizes must be there as an int, and a bool is not one; so must the ``ep_size`` of a
    ``moe`` block. A producer block without the ``moe`` key is refused like a block without one of the two
    sizes: it is no record of a model without expert layers. The launcher writes all three keys before it
    builds the engine (``_start_up_checks`` writes ``moe``, ``_resolved_settings`` the two sizes), so the
    result files of every run that completed hold them. A launcher of an earlier revision wrote no
    ``attn_dp_size``, and one before it no ``moe`` either. Its files are refused before this rule, for
    their plan or for the dtype of the KV pool, which they do not hold (``_validate_sglang_moe_producer`` has
    the account). A block that holds the KV-cache keys and lacks one of the three keys is refused by this
    rule.

    The content source is not compared. The rows of a dense cell say nothing of the content, and a pod of
    such a cell sends seeded token ids or dataset text: text when it is asked for by name, and when the
    launcher finds expert layers in the model (the collector README, "MoE cells").

    What ran: on 2026-11-25 this rule accepted the rank files of five smoke cells of a dense model
    (``Qwen/Qwen3-0.6B``) that the launcher wrote on H200 GPUs, collected through AISim's collector: with
    SGLang 0.5.23 two prefill cells on one GPU and a prefill cell at a tensor-parallel size of 2, with SGLang
    0.5.22 two decode cells on one GPU. Each recorded the ``tp_size`` of its cell, an ``attn_dp_size`` of 1
    and a null ``moe``. Called by hand on those files, the rule refused the files of the one-GPU cell for
    the cell of two GPUs and the reverse. The files of the runs are not kept in this repository.

    Not run on an engine: a tensor-parallel size above 2, which no test runs either; a model in which the
    launcher finds expert layers and the plan none, so a ``moe`` block under this rule; a refusal inside a
    collection. The last two have run in the tests only, on typed-in files and on the files the launcher
    writes there with a FAKE in the place of SGLang.
    """
    block = producer if isinstance(producer, dict) else {}
    found = (block.get("tp_size"), block.get("attn_dp_size"))
    expected = (cell.topology.tp, 1)
    # ``type`` and not ``isinstance``: True equals 1, and a size is never a bool.
    if any(type(size) is not int for size in found) or found != expected:
        raise ValueError(
            "native SGLang rank artifact of a dense plan did not run the layout of its cell: "
            f"expected producer.tp_size {expected[0]} and producer.attn_dp_size {expected[1]}, "
            f"found {found[0]!r} and {found[1]!r}: {path}"
        )
    if "moe" not in block:
        found_moe = "no producer.moe"
    elif block["moe"] is None:
        return
    else:
        moe = block["moe"]
        ep_size = moe.get("ep_size") if isinstance(moe, dict) else None
        if type(ep_size) is int and ep_size == 1:
            return
        found_moe = f"producer.moe.ep_size {ep_size!r}"
    raise ValueError(
        "native SGLang rank artifact of a dense plan did not run the layout of its cell: "
        f"expected producer.moe null or producer.moe.ep_size 1, found {found_moe}: {path}"
    )


def validate_native_collection(
    cell: FPMCell,
    raw_root: Path,
    *,
    expected_plan_sha256: str | None = None,
    expected_attempt_id: str | None = None,
    expected_backend: str = "vllm",
    expected_moe: bool | None = None,
    expected_points: tuple[str, str | None] | None = None,
) -> NativeCollection:
    """Validate a complete native rank set and return synchronized measurements.

    ``expected_backend`` is the backend of the plan the cell belongs to. A cell carries none, so a caller without
    a plan validates a vLLM collection.

    ``expected_moe`` says whether the model of that plan has expert layers (``plan_is_moe``). A cell does not
    carry that either: the one-GPU cell of a plan has the strategy ``single`` for a dense and for a MoE model.
    When the backend is ``sglang``, what the pod recorded is held against the cell: for True the content and the
    layout (``_validate_sglang_moe_producer``), for False the layout (``_validate_sglang_dense_producer``). A
    caller without a plan passes nothing, and neither comparison is then made.

    ``expected_points`` says where the points of the cell come from under that plan (``plan_points_source``):
    the launcher's generated grid, or the points file the plan froze. When the backend is ``sglang``, what
    every rank file records about its points is held against it (``_validate_sglang_points_source``). A caller
    without a plan passes nothing, and the comparison is then not made.

    Two comparisons are made for every rank file of the backend ``sglang``, with or without a plan: the release
    the launcher checked against the pod's provenance file, and the dtype of the engine's KV pool against the
    KV-cache label of the cell (``_validate_sglang_kv_cache_dtype``).
    """

    rank_payloads = _rank_artifacts(raw_root)
    if not rank_payloads:
        raise ValueError(f"integrated runtime emitted no benchmark results for {cell.cell_id}")
    backend_version, collector_attempt_id = _validate_collector_provenance(
        cell,
        raw_root,
        rank_payloads,
        expected_plan_sha256=expected_plan_sha256,
        expected_attempt_id=expected_attempt_id,
        expected_backend=expected_backend,
    )
    expected_ranks = list(range(cell.topology.dp))
    seen_ranks: set[int] = set()
    canonical_points: list[dict[str, Any]] | None = None
    canonical_groups: list[dict[str, Any]] | None = None
    run_identity: tuple[str, str] | None = None
    kvwarm_meta: dict[str, Any] | None = None
    kvwarm_seen: object = _KVWARM_UNSEEN
    checkpoint_evidence: list[object] = []
    input_provenance: dict[str, Any] | None = None
    execution_mode: str | None = None
    local_fpms: dict[tuple[int, int], dict[str, Any]] = {}
    seed_regimes: dict[int, str | None] = {}
    rank_timings: list[tuple[int, float, float]] = []
    schema_version: int | None = None

    for path, payload in rank_payloads:
        version = payload.get("schema_version")
        if (
            type(version) is not int
            or version not in FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSIONS
            or payload.get("artifact_type") != "rank"
        ):
            raise ValueError(f"result is not a PR11509 native rank artifact: {path}")
        if schema_version is None:
            schema_version = version
        elif version != schema_version:
            raise ValueError(f"native DP ranks have different artifact schema versions: {path}")
        if (
            payload.get("status") != "complete"
            or payload.get("valid") is not True
            or payload.get("usable") is not True
            or payload.get("timing_valid") is not True
            or payload.get("stop_reason") is not None
            or payload.get("error") is not None
        ):
            raise ValueError(f"invalid native terminal result envelope: {path}")
        if payload.get("skipped_points") != [] or payload.get("missing_phases") != []:
            raise ValueError(f"native result skipped work: {path}")

        config = payload.get("config")
        if not isinstance(config, dict) or config.get("mode") != cell.workload_kind:
            raise ValueError(f"native benchmark mode mismatch: {path}")
        coverage = payload.get("coverage")
        rows = payload.get("results")
        groups = payload.get("iteration_groups")
        if not isinstance(coverage, dict) or not isinstance(rows, list) or not isinstance(groups, list):
            raise ValueError(f"native result is missing coverage/results/iteration_groups: {path}")
        if any(not isinstance(row, dict) or not isinstance(row.get("point"), dict) for row in rows):
            raise ValueError(f"native result has malformed result points: {path}")
        evidence = _validate_execution_provenance(cell, payload, path)
        # The validation above has proven that the artifact's mode is the mode of the cell's contract.
        execution_mode = payload.get("execution_mode") if evidence is not None else None
        if execution_mode == "eager":
            _validate_token_streams(payload, path)
        elif execution_mode == "native_graph_policy" and payload["producer"]["vllm_package_version"] != backend_version:
            # The producer reports the vLLM that it ran on. The Collector provenance binds the launch to its runtime.
            raise ValueError(
                "native GLM-5.3-Flash producer.vllm_package_version differs from the Collector provenance runtime: "
                f"expected {backend_version!r}, found {payload['producer']['vllm_package_version']!r}: {path}"
            )
        if expected_backend == "sglang":
            # The launcher writes the release it checked, sglang.__version__, into the producer block of every rank
            # artifact (runtime/sglbench_launcher.py, _start_up_checks). The Collector provenance holds the version
            # of the installed sglang distribution. A pod where the two differ did not run the release the plan
            # names.
            producer = payload.get("producer")
            launcher_version = producer.get("sglang_version") if isinstance(producer, dict) else None
            if not isinstance(launcher_version, str) or not launcher_version:
                raise ValueError(f"native SGLang rank artifact has no producer.sglang_version: {path}")
            if launcher_version != backend_version:
                raise ValueError(
                    "native SGLang producer.sglang_version differs from the Collector provenance runtime: "
                    f"expected {backend_version!r}, found {launcher_version!r}: {path}"
                )
            # The rows of the cell carry its KV-cache label, and SGLang chooses the dtype of an ``auto`` pool
            # itself. The pod records the dtype every scheduler process stored.
            _validate_sglang_kv_cache_dtype(cell, producer, path)
            if expected_points is not None:
                _validate_sglang_points_source(expected_points, payload, path)
        if input_provenance is None:
            input_provenance = evidence
        elif _without_sidecar_names(evidence) != _without_sidecar_names(input_provenance):
            raise ValueError(f"native DP ranks disagree on input provenance: {path}")
        # One launch shares one scheduler configuration, so the ranks must agree on the checkpoint evidence of it.
        serving = payload.get("serving_config")
        checkpoint = (
            serving.get("mamba_prefill_checkpoint", _NO_CHECKPOINT_EVIDENCE)
            if isinstance(serving, dict)
            else _NO_CHECKPOINT_EVIDENCE
        )
        checkpoint_evidence.append(checkpoint)
        if checkpoint != checkpoint_evidence[0]:
            raise ValueError(f"native ranks disagree on serving_config.mamba_prefill_checkpoint: {path}")
        expected = coverage.get("expected_points")
        if (
            not isinstance(expected, int)
            or expected < 1
            or coverage.get("completed_points") != expected
            or coverage.get("skipped_points") != 0
            or len(rows) != expected
            or len(groups) != expected
        ):
            raise ValueError(f"native benchmark coverage is incomplete: {path}")

        dp = payload.get("dp")
        if not isinstance(dp, dict) or dp.get("size") != cell.topology.dp or not isinstance(dp.get("rank"), int):
            raise ValueError(f"native DP metadata mismatch: {path}")
        rank = int(dp["rank"])
        if rank in seen_ranks:
            raise ValueError(f"duplicate native dp_rank={rank}: {path}")
        seen_ranks.add(rank)

        identity = (payload.get("run_id"), payload.get("grid_digest"))
        if not all(isinstance(value, str) and value for value in identity):
            raise ValueError(f"native run identity is missing: {path}")
        typed_identity = (str(identity[0]), str(identity[1]))
        if run_identity is None:
            run_identity = typed_identity
        elif typed_identity != run_identity:
            raise ValueError(f"native DP ranks have different run identities: {path}")

        # Engine-reported KV warm-up envelope. Absent on artifacts predating
        # the kvwarm-enabled runtime (legacy); when present, the regime facts
        # (warm_eligible/skip_reason) must agree across DP ranks -- they
        # describe one shared measurement protocol, not per-rank state.
        kvwarm = _validate_kvwarm_contract(cell, payload.get("kvwarm"), path)
        kvwarm_regime = (
            None if kvwarm is None else (kvwarm.get("enabled"), kvwarm.get("warm_eligible"), kvwarm.get("skip_reason"))
        )
        if kvwarm_seen is _KVWARM_UNSEEN:
            kvwarm_seen = kvwarm_regime
            kvwarm_meta = kvwarm
        elif kvwarm_regime != kvwarm_seen:
            raise ValueError(f"native DP ranks disagree on the KV warm-up regime (warm_eligible/skip_reason): {path}")

        timing = payload.get("timing")
        if not isinstance(timing, dict):
            raise TypeError(f"native result has no timing object: {path}")
        elapsed = float(timing.get("benchmark_elapsed_seconds", -1))
        measured = float(timing.get("measured_iteration_seconds", -1))
        if (
            not math.isfinite(elapsed)
            or not math.isfinite(measured)
            or min(elapsed, measured) < 0
            or measured > elapsed + 1e-12
        ):
            raise ValueError(f"native result has invalid timing: {path}")
        rank_timings.append((rank, elapsed, measured))

        points = []
        seen_ids = set()
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("point"), dict):
                raise TypeError(f"native result entry is malformed: {path}")
            point = row["point"]
            required = {
                "point_type",
                "benchmark_id",
                "total_prefill_tokens",
                "total_kv_read_tokens",
                "batch_size",
            }
            if not required.issubset(point) or point["point_type"] != cell.workload_kind:
                raise ValueError(f"native point contract mismatch: {point}")
            benchmark_id = int(point["benchmark_id"])
            if benchmark_id in seen_ids:
                raise ValueError(f"native benchmark IDs are duplicated: {path}")
            seen_ids.add(benchmark_id)
            _expected_scheduled(point)
            fpms = row.get("fpms")
            if not isinstance(fpms, list) or len(fpms) != 1:
                raise ValueError(f"native point must contain exactly one local FPM: {path}")
            _validate_fpm(point, fpms[0], rank=rank, schema_version=version)
            seed_regime = _validate_seed_regime(row, path)
            if (
                seed_regime == "real_kv"
                and cell.workload_kind == "decode"
                and kvwarm is not None
                and (not kvwarm["enabled"] or not kvwarm["warm_eligible"])
            ):
                raise ValueError(f"native real KV seed regime disagrees with warm-up eligibility: {path}")
            if benchmark_id in seed_regimes and seed_regimes[benchmark_id] != seed_regime:
                raise ValueError(f"native DP ranks disagree on per-point KV seed regime: {path}")
            seed_regimes[benchmark_id] = seed_regime
            local_fpms[(benchmark_id, rank)] = fpms[0]
            points.append(point)
        # The engine writes results in execution order, and KV warm-up's
        # point reordering (batch/kv-depth descending for warm-chain reuse,
        # fake points last) deliberately decouples that order from
        # benchmark_id -- so validate the ID set, not file positions, then
        # canonicalize by ID.
        if seen_ids != set(range(1, expected + 1)):
            raise ValueError(f"native benchmark IDs are not contiguous: {path}")
        points.sort(key=lambda item: int(item["benchmark_id"]))
        if canonical_points is None:
            canonical_points = points
        elif points != canonical_points:
            raise ValueError(f"native DP ranks generated different grids: {path}")
        if canonical_groups is None:
            canonical_groups = groups
        elif groups != canonical_groups:
            raise ValueError(f"native DP ranks have different synchronized iteration groups: {path}")

    if seen_ranks != set(expected_ranks):
        raise ValueError(f"native DP rank set mismatch: actual={sorted(seen_ranks)} expected={expected_ranks}")
    assert canonical_points is not None and canonical_groups is not None and run_identity is not None
    assert schema_version is not None

    measurements = []
    measured_iteration_seconds = 0.0
    power_statuses: dict[str, int] = {}
    # iteration_groups are written in execution order too; canonicalize by
    # benchmark_id so the positional pairing with the ID-sorted points holds.
    for group in canonical_groups:
        if not isinstance(group, dict):
            raise TypeError("native iteration group is not a mapping")
    try:
        canonical_groups = sorted(canonical_groups, key=lambda group: int(group["benchmark_id"]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"native iteration group benchmark_id is invalid: {error}") from error
    for benchmark_id, (point, group) in enumerate(zip(canonical_points, canonical_groups, strict=True), start=1):
        if (
            group.get("benchmark_id") != benchmark_id
            or group.get("point") != point
            or group.get("expected_dp_ranks") != expected_ranks
            or group.get("complete") is not True
        ):
            raise ValueError(f"native iteration group contract mismatch for benchmark_id={benchmark_id}")
        rank_results = group.get("rank_results")
        if (
            not isinstance(rank_results, list)
            or not all(isinstance(item, dict) for item in rank_results)
            or [item.get("dp_rank") for item in rank_results] != expected_ranks
        ):
            raise ValueError(f"native iteration group rank mismatch for benchmark_id={benchmark_id}")
        wall_times = []
        powers = []
        for rank_result in rank_results:
            rank = int(rank_result["dp_rank"])
            fpms = rank_result.get("fpms")
            if not isinstance(fpms, list) or len(fpms) != 1:
                raise ValueError(f"native iteration group has invalid FPM count for rank={rank}")
            wall_time, power = _validate_fpm(point, fpms[0], rank=rank, schema_version=schema_version)
            if fpms[0] != local_fpms[(benchmark_id, rank)]:
                raise ValueError(f"native local result differs from synchronized group for rank={rank}")
            wall_times.append((rank, wall_time))
            powers.append(power)
        power_w = None
        if schema_version == FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION:
            power_w, power_status = _point_power_w(cell, point, powers)
            power_statuses[power_status] = power_statuses.get(power_status, 0) + 1
        group_wall_time = float(group.get("wall_time", -1))
        expected_wall_time = max(value for _, value in wall_times)
        if not math.isfinite(group_wall_time) or not math.isclose(
            group_wall_time, expected_wall_time, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(f"native iteration wall_time mismatch for benchmark_id={benchmark_id}")
        measured_iteration_seconds += group_wall_time
        measurements.append(
            NativePointMeasurement(
                point=dict(point),
                rank_wall_times=tuple(wall_times),
                kv_seed_regime=seed_regimes[benchmark_id],
                power_w=power_w,
            )
        )

    # Power-window iterations are not latency samples: each rank's measured
    # time must still be exactly the sum of the latency-sample group walls.
    for rank, _elapsed, measured in rank_timings:
        if not math.isclose(measured, measured_iteration_seconds, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"native measured timing mismatch for rank={rank}")
    if expected_backend == "sglang" and expected_moe is True:
        # The last rule, so that a file set another rule refuses keeps the refusal it had.
        for path, payload in rank_payloads:
            _validate_sglang_moe_producer(cell, payload.get("producer"), path)
    if expected_backend == "sglang" and expected_moe is False:
        # In the place of the rule above, for the plan of a model without expert layers.
        for path, payload in rank_payloads:
            _validate_sglang_dense_producer(cell, payload.get("producer"), path)
    if power_statuses:
        skipped = {status: count for status, count in sorted(power_statuses.items()) if status != "measured"}
        logger.info(
            "FPM %s: power measured for %d of %d points (without power: %s)",
            cell.cell_id,
            power_statuses.get("measured", 0),
            len(measurements),
            ", ".join(f"{count} {status}" for status, count in skipped.items()) or "none",
        )
    return NativeCollection(
        points=tuple(measurements),
        rank_timings=tuple(sorted(rank_timings)),
        backend_version=backend_version,
        collector_attempt_id=collector_attempt_id,
        runtime_run_id=run_identity[0],
        runtime_grid_digest=run_identity[1],
        kvwarm_meta=kvwarm_meta,
        input_provenance=input_provenance,
        artifact_schema_version=schema_version,
        execution_mode=execution_mode,
    )
