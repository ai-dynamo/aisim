# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write one ``aisim-eval/v1`` record per AgentX request metric (TTFT, TPOT) of one serving configuration.

Each point is an AgentX benchmark bundle (the run export ``aisim_core.data.agentx_convert`` reads) and the engine
replay of it (the output directory of
``scripts/e2e_accuracy/agentx_predict.py``, as ``agentx_cache_points.py run`` and ``run_agentx_accuracy.py run``
write it). The points are paired and scored by the AgentX scorer (``agentx_contract.score``) and its metrics
(``agentx_metrics.request_metrics``): every request of a point's official cohort (its profile phase, the bundle's
``measured_requests``) is either a case or a counted truth drop, and a case has a prediction only when the AgentX
scorer matched it. A record holds one case per request (``<point>:<request_id>``, the point being ``l<lanes>``), a
per-case Parquet of predictions, the AgentX mean and quantile errors of each point, and the host CPU costs the replay
priced. Only an op-level engine replay is accepted; a static estimate (``cli_estimate``) has no per-request
predictions and is refused.

Usage::

    python -m scripts.fpm_accuracy.write_e2e_eval_records \\
        --point SILICON_BUNDLE REPLAY_DIR [--point SILICON_BUNDLE REPLAY_DIR ...] \\
        --code-version <aisim commit> --op-latency-pin op_latency_pin.json [--host-cost-pin host_cost_pin.json] \\
        --system-spec <system>.yaml --evaluator-revision <commit> --producer-name <name> --root <dir> \\
        [--gpu-time gpu-time.json] [--snapshot-id ID] [--frontend none|dynamo] \\
        [--identity-setting NAME=VALUE ...] [--assumption NAME=TEXT ...]
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa

from aisim_core.data import Artifact, Identity
from aisim_core.data.agentx_convert import agentx_bundles_to_configurations
from aisim_core.data.eval import (
    Assumption,
    EvalRecord,
    Exclusion,
    GpuTime,
    PredictionIdentity,
    Producer,
    SimulationCost,
    TruthIdentity,
    compute_results,
    write_record,
    write_truth_table,
)
from aisim_core.data.parquet import write_parquet
from scripts.e2e_accuracy.agentx_contract import native_completion_qualified, score
from scripts.e2e_accuracy.agentx_inputs import series_acceptance
from scripts.e2e_accuracy.agentx_metrics import request_metrics
from scripts.e2e_accuracy.run_agentx_accuracy import normalize_native
from scripts.fpm_accuracy.write_step_eval_records import (
    PER_CASE_COLUMNS,
    PER_CASE_SCHEMA,
    check_system_spec,
    read_system_spec,
)

CODE_PATH = "engine_replay"
METRICS = ("ttft_ms", "tpot_ms")
FRONTENDS = ("none", "dynamo")
# Scorer statuses that leave a measured request without a usable truth value; every other one is a prediction error.
TRUTH_STATUSES = frozenset(
    {
        "measurement_failed",
        "context_overflow",
        "measurement_metrics_unavailable",
        "measurement_cancelled",
        "missing_measurement_identity",
        "ambiguous_measurement",
    }
)
ROLE_ARGS = (("aggregated", "agg_engine_args"), ("prefill", "prefill_engine_args"), ("decode", "decode_engine_args"))
HOST_STAGES = ("tokenization", "extra_cpu_overhead", "detokenization")
# The compiled replay prices host stages in ms; the records state them in the engine configuration's units.
STAGE_FIELDS = {
    "tokenization": (("workers", 1), ("base_ms", 1), ("per_input_token_ms", 1000)),
    "extra_cpu_overhead": (("base_ms", 1), ("per_input_token_ms", 1000)),
    "detokenization": (("workers", 1), ("base_ms", 1), ("per_output_ms", 1000)),
}
FULL_SHA = re.compile(r"[0-9a-f]{40}")


def _read(path):
    return json.loads(Path(path).read_bytes())


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def dataset_pin(pin_bytes, name):
    """``(SHA-256 of the file, "<repo>@<revision>")`` of a dataset pin file as it is at the record's code version."""
    pin = json.loads(pin_bytes)
    revision, repo = pin.get("revision"), pin.get("repo_id")
    if not isinstance(revision, str) or not FULL_SHA.fullmatch(revision) or not isinstance(repo, str) or not repo:
        raise ValueError(f"{name} must name a repo_id and a full 40-hex revision, got {pin!r}")
    return hashlib.sha256(pin_bytes).hexdigest(), f"{repo}@{revision}"


# --- silicon -----------------------------------------------------------------


def _features(bundle):
    path = Path(bundle) / "features.json"
    return _read(path) if path.is_file() else {"features": []}


def offload_mode(features):
    """``"on"`` when host or storage KV offload is enabled, ``"off"`` when both are off, else None (not reported)."""
    states = {row.get("id"): row.get("state") for row in features.get("features", [])}
    tiers = [states.get("cache.g2"), states.get("cache.g3")]
    if "enabled" in tiers:
        return "on"
    if all(state in ("disabled", "not_applicable") for state in tiers):
        return "off"
    return None


def load_silicon(bundles):
    """``(configuration, points)`` of AgentX bundles that are one serving configuration.

    AISim's converter checks the bundles and their identity; the scorer reads the raw observation rows, which the
    converter's request rows follow one to one (they add the conversation lineage).
    """
    configurations = agentx_bundles_to_configurations(bundles)
    if len(configurations) != 1:
        ids = sorted(c.body.configuration_id() for c in configurations)
        raise ValueError(f"the silicon points are {len(ids)} serving configurations, not one: {ids}")
    configuration = configurations[0]
    lineage = defaultdict(list)
    for request in configuration.requests:
        lineage[request.observation_id].append(request)
    sha256 = {o.observation_id: o.record_sha256 for o in configuration.observations}
    points = []
    for bundle in bundles:
        bundle = Path(bundle)
        manifest = _read(bundle / "manifest.json")
        observations = _read(bundle / "observations.json")
        lanes, official = manifest.get("lanes"), manifest.get("measured_requests")
        if type(lanes) is not int or lanes < 1:
            raise ValueError(f"{bundle}: the bundle records no lane count")
        profile = sum(row.get("phase") == "profile" for row in observations)
        if type(official) is not int or profile != official:
            raise ValueError(
                f"{bundle}: {profile} profile requests, but the official count (measured_requests) is {official!r}"
            )
        requests = lineage[manifest["id"]]
        if len(requests) != len(observations):
            raise ValueError(f"{bundle}: the bundle is listed twice or its requests do not convert one to one")
        workload = _read(bundle / "workload.json")
        points.append(
            {
                "bundle": bundle,
                "label": f"l{lanes}",
                "manifest": manifest,
                "observations": observations,
                "lineage": requests,
                "workload": workload,
                "features": _features(bundle),
                "boundary": manifest.get("boundary") or (workload.get("variant") or {}).get("boundary"),
                "bundle_sha256": sha256[manifest["id"]],
            }
        )
    labels = Counter(point["label"] for point in points)
    if any(count > 1 for count in labels.values()):
        raise ValueError(f"several points share a lane count {sorted(labels)}; write each repeat as its own records")
    return configuration, points


# --- replay ------------------------------------------------------------------


def native_rows(native):
    """Per-request rows of an engine replay's native report, where ``normalize_native`` reads them."""
    return native.get("telemetry", {}).get("requests", native.get("per_request"))


def load_replay(directory):
    """The engine replay of one point. Anything else, such as a static ``cli_estimate`` result, is refused."""
    directory = Path(directory)
    native_path, compiled_path = directory / "native.json", directory / "compiled-replay.json"
    if not native_path.is_file() or not compiled_path.is_file():
        raise ValueError(
            f"{directory} is not an engine replay result (no native.json and compiled-replay.json); a static "
            "estimate such as cli_estimate has no per-request predictions and cannot become an E2E record"
        )
    native, compiled = _read(native_path), _read(compiled_path)
    rows = native_rows(native) if isinstance(native, dict) else None
    deployment = compiled.get("backend_deployment") if isinstance(compiled, dict) else None
    if not isinstance(rows, list) or not rows or not isinstance(deployment, dict):
        raise ValueError(f"{directory}: native.json is not an engine replay report with per-request rows")
    missing = [name for name in ("outcome.json", "config.json") if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"{directory}: the replay output lacks {missing}")
    outcome = _read(directory / "outcome.json")
    if outcome.get("outcome") != "completed":
        status = f"{outcome.get('outcome')}: {outcome.get('reason')}"
        raise ValueError(f"{directory}: the replay did not complete ({status})")
    timing = {}
    for role, field in ROLE_ARGS:
        model = (deployment.get(field) or {}).get("timing_model")
        if model is None:
            continue
        config = model.get("config") or {}
        if model.get("provider") != "aic" or config.get("estimation_mode") != "op_level":
            raise ValueError(
                f"{directory}: the {role} workers were priced by {config.get('estimation_mode') or model.get('type')!r}"
                ", not the op-level model the record's data pins name"
            )
        if config.get("fallback_policy") != "deny":
            raise ValueError(
                f"{directory}: the {role} timing allows a fallback estimator, so the op-level model may not have "
                "priced it; replay with fallback_policy 'deny'"
            )
        timing[role] = {
            key: config.get(key)
            for key in (
                "estimation_mode",
                "fallback_policy",
                "database_mode",
                "backend_version",
                "system",
                "tp",
                "nextn",
                "speculation",
            )
        }
    if not timing:
        raise ValueError(f"{directory}: the compiled replay names no worker timing")
    config = _read(directory / "config.json")
    result = directory / "result.json"
    return {
        "directory": directory,
        "native": native,
        "deployment": deployment,
        "outcome": outcome,
        "timing": timing,
        "config": config,
        "recorded_corpus": ((_read(result).get("replay_corpus") or {}) if result.is_file() else {}).get(
            "corpus_sha256"
        ),
    }


def replay_queue_ms(native):
    """Request arrival to first admission in the replay (any modeled tokenization included), by request ID."""
    queue = {}
    for row in native_rows(native):
        key = row.get("request_id") or (row.get("agentic") or {}).get("request_id")
        admit, arrival = row.get("first_admit_ms"), row.get("arrival_time_ms")
        if all(type(v) in (int, float) and math.isfinite(v) for v in (admit, arrival)):
            queue[key] = float(admit - arrival)
    return queue


def corpus_identity(replay):
    """``(paths replaced by corpus identities, verified)``: a recorded or computed SHA-256, else the file name only."""
    identities, verified = [], True
    paths = ((replay["config"].get("traffic") or {}).get("source") or {}).get("paths") or []
    for path in paths:
        if len(paths) == 1 and replay["recorded_corpus"]:
            identities.append({"sha256": replay["recorded_corpus"]})
        elif Path(path).is_file():
            with Path(path).open("rb") as stream:
                identities.append({"sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
        else:
            identities.append({"name": Path(path).name})
            verified = False
    return identities, verified


def pinned_config(replay, corpus):
    """The replay configuration with machine-local corpus paths replaced by the corpus identities."""
    config = json.loads(json.dumps(replay["config"]))
    source = (config.get("traffic") or {}).get("source")
    if source and "paths" in source:
        source["paths"] = corpus
    host_cost = replay["outcome"].get("host_cost") or {}
    if host_cost.get("serving_host_cpu") is not None:
        config["serving_host_cpu"] = host_cost["serving_host_cpu"]  # the measured host cost is keyed by it
    return config


def engine_units(stage, priced):
    """A compiled host stage (ms) in the units of its ``engine.<stage>`` configuration (``per_*_us``)."""
    found = {}
    for name, scale in STAGE_FIELDS[stage]:
        value = priced.get(name)
        if scale != 1:
            name = name.removesuffix("_ms") + "_us"
            value = None if value is None else round(value * scale, 9)
        found[name] = value
    return found


def host_costs(replay):
    """``{stage: (engine-unit value or None, source)}`` of the host CPU stages the replay priced.

    The source is ``hand-entered`` (the replay configuration set it) or ``lookup`` (the measured host-cost data filled
    it for the stated serving CPU); an unpriced stage has none.
    """
    engine = replay["config"].get("engine") or {}
    looked_up = set((replay["outcome"].get("host_cost") or {}).get("from_lookup") or [])
    found = {}
    for stage in HOST_STAGES:
        priced = replay["deployment"].get(stage)
        if priced is None:
            found[stage] = (None, None)
            continue
        source = "hand-entered" if engine.get(stage) is not None else "lookup" if stage in looked_up else None
        if source is None:
            raise ValueError(
                f"{replay['directory']}: the replay priced {stage}, but neither its configuration nor the host-cost "
                "lookup set it"
            )
        found[stage] = (engine_units(stage, priced), source)
    return found


def host_cost_path(replay, stages):
    workers = ((replay["config"].get("engine") or {}).get("workers") or {}).values()
    if any((worker or {}).get("frontend") is not None for worker in workers):
        return "frontend"
    if any((worker or {}).get("host_profile") is not None for worker in workers):
        return "host_profile"
    return "engine" if any(value is not None for value, _ in stages.values()) else "none"


def _same(points, name, read):
    """The one value ``read`` gives for every point; a record states one."""
    values = [read(point) for point in points]
    if any(value != values[0] for value in values[1:]):
        raise ValueError(f"the points differ in {name}: {values}; a record states one")
    return values[0]


# --- cases -------------------------------------------------------------------


def score_point(point, replay):
    """One point through the AgentX scorer: its pairs and coverage, replay rows by key, queue times, request metrics."""
    observations = point["observations"]
    native = replay["native"]
    if not native_completion_qualified(native, point["boundary"]):
        raise ValueError(f"{replay['directory']}: the replay did not complete its profile phase")
    normalized = normalize_native(native, observations, point["manifest"]["category"], point["boundary"])
    scores = score(observations, normalized, point["boundary"])
    by_key = defaultdict(list)
    for row in normalized:
        if row["phase"] == "profile":
            by_key[row["key"]].append(row)
    return {
        "scores": scores,
        "replayed": by_key,
        "queue_ms": replay_queue_ms(native),
        "metrics": request_metrics(scores["pairs"]),
    }


def build_cases(metric, points, scored, *, accept):
    """``(truth rows, per-case rows, exclusions, truth drops)`` of one metric over the points.

    ``scored`` is ``score_point`` by point label. ``accept`` maps a point label to ``(measured accept length or None,
    predicted accept length or None)`` when the replay drafts tokens.
    """
    truth, per_case, exclusions, drops = [], [], [], Counter()
    for point in points:
        label = point["label"]
        scores, predictions, queue = (scored[label][key] for key in ("scores", "replayed", "queue_ms"))
        references = [
            (row, request)
            for row, request in zip(point["observations"], point["lineage"], strict=True)
            if row.get("phase") == "profile"
        ]
        drops["preparation"] += len(point["observations"]) - len(references)
        for (row, request), pair in zip(references, scores["pairs"], strict=True):
            value = row.get(metric)
            if pair["status"] in TRUTH_STATUSES:
                drops[pair["status"]] += 1
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                drops[f"silicon_{metric}_unavailable"] += 1
                continue
            if value <= 0:
                drops[f"silicon_{metric}_non_positive"] += 1
                continue
            key = row["key"]
            case_id = f"{label}:{key}"
            inputs = {
                "point": label,
                "request_id": key,
                "conversation_id": request.conversation_id,
                "turn_index": request.source_outer_idx,
                "input_tokens": row.get("input_length"),
                "output_tokens": row.get("output_length"),
                "cached_tokens": row.get("cached_tokens"),
                "queue_ms": None,
            }
            measured_accept, predicted_accept = accept.get(label, (None, None))
            if metric == "tpot_ms" and label in accept:
                inputs["accept_len"] = measured_accept
            truth.append((case_id, inputs, float(value)))
            predicted = pair["predicted_" + metric]
            if pair["status"] != "matched":
                reason = f"prediction_error:{pair['status']}"
            elif type(predicted) not in (int, float) or not math.isfinite(predicted) or predicted < 0:
                reason = f"prediction_error:replay_no_{metric}"
            else:
                reason = None
            if reason is not None:
                exclusions.append(Exclusion(case_id=case_id, reason=reason))
                per_case.append((case_id, None, None, None, None))
                continue
            (replayed,) = predictions[key]  # a matched pair has exactly one replay request
            cached = replayed.get("cached_tokens")
            per_case.append(
                (
                    case_id,
                    float(predicted),
                    None if cached is None else int(cached),
                    queue.get(key),
                    predicted_accept if metric == "tpot_ms" else None,
                )
            )
    official = sum(point["manifest"]["measured_requests"] for point in points)
    if len(truth) + sum(n for reason, n in drops.items() if reason != "preparation") != official:
        raise AssertionError(f"{metric}: cases and truth drops do not add up to the {official} official requests")
    return truth, per_case, exclusions, dict(sorted((k, v) for k, v in drops.items() if v))


def per_case_table(per_case, path):
    """The per-case findings Parquet and its bytes."""
    columns = list(zip(*per_case, strict=True)) if per_case else [[]] * len(PER_CASE_COLUMNS)
    types = (pa.string(), pa.float64(), pa.int64(), pa.float64(), pa.float64())
    arrays = zip(PER_CASE_COLUMNS, columns, types, strict=True)
    table = pa.table({name: pa.array(list(values), kind) for name, values, kind in arrays})
    return write_parquet(table, path, PER_CASE_SCHEMA).read_bytes()


# --- record ------------------------------------------------------------------


def cell_identity(configuration, points, replays, identity_settings):
    """The truth identity: AISim's AgentX configuration identity, its KV offload mode and the stated settings.

    ``identity_settings`` adds effective settings the bundles do not name (for example ``speculative_num_steps``);
    one that contradicts a bundle setting is refused. The replay must run the silicon's backend, hardware, tensor
    parallel size and lanes, and speculate when the silicon did. A cell whose replay drafts ``nextn`` tokens must name
    ``speculative_algorithm`` (taken from the bundle's speculation ``algorithm`` when it reports one) and
    ``speculative_num_steps``, which must be that depth.
    """
    identity = configuration.body.identity()
    effective = dict(identity.effective_settings)
    mode = _same(points, "KV offload (features cache.g2 and cache.g3)", lambda p: offload_mode(p["features"]))
    speculative = effective.get("spec_method") not in (None, "none")
    if speculative and "spec_algorithm" in effective:
        effective.setdefault("speculative_algorithm", effective["spec_algorithm"])
    for name, value in identity_settings.items():
        if name in effective and effective[name] != value:
            raise ValueError(f"--identity-setting {name}={value!r} contradicts the bundles' {effective[name]!r}")
        effective[name] = value
    roles = [role for label in sorted(replays) for role in replays[label]["timing"].values()]
    depth = _same(roles, "speculative depth (nextn)", lambda role: role.get("nextn") or 0)
    if speculative != (depth > 0 or any(role.get("speculation") for role in roles)):
        raise ValueError(f"the silicon {'speculates' if speculative else 'does not speculate'}, the replay does not")
    if depth > 0:
        missing = [k for k in ("speculative_algorithm", "speculative_num_steps") if k not in effective]
        if missing:
            raise ValueError(f"a speculating cell must name {missing}; pass --identity-setting NAME=VALUE")
        if effective["speculative_num_steps"] != depth:
            raise ValueError(
                f"speculative_num_steps {effective['speculative_num_steps']!r} is not the replay depth {depth}"
            )
    identity = Identity.model_validate(
        {**identity.model_dump(), "effective_settings": dict(sorted(effective.items())), "offload_mode": mode}
    )
    tp = (identity.parallelism or {}).get("aggregated", {}).get("tp", 1)
    for label, replay in replays.items():
        engine = replay["config"].get("engine") or {}
        ran = {(role.get("system"), role.get("tp")) for role in replay["timing"].values()}
        if ran != {(identity.hardware, tp)} or engine.get("backend") != identity.framework:
            raise ValueError(
                f"the replay of {label} ran {engine.get('backend')!r} as (system, tp) {sorted(map(str, ran))}, but "
                f"the silicon is {identity.framework!r} on {identity.hardware!r} with tp {tp}"
            )
        lanes = ((replay["config"].get("traffic") or {}).get("load") or {}).get("agentic_lanes")
        if lanes is not None and f"l{lanes}" != label:
            raise ValueError(f"the replay paired with {label} ran {lanes} lanes")
    return identity, depth


def acceptance(points, replays, depth):
    """``{label: (measured accept length or None, predicted accept length or None)}`` of a speculating cell.

    The measured one is the profile-phase mean of the bundle's acceptance series (AgentX records none per request);
    the predicted one is the replay's configured expected accepted length. Both count the bonus token.
    """
    found = {}
    for point in points:
        measured = series_acceptance(point["workload"], depth)
        accepted = (replays[point["label"]]["config"].get("engine") or {}).get("nextn_accepted")
        found[point["label"]] = (
            None if measured is None else round(1 + measured, 9),
            round(1 + accepted, 9) if type(accepted) in (int, float) else None,
        )
    return found


def _assumption(name, value, status, kind):
    return Assumption(name=name, value=value, status=status, kind=kind)


def host_cost_assumptions(points, replays, host_cost_source):
    """Which host CPU costs the replay priced and where each came from; every point must price the same."""
    stages = _same(points, "host CPU costs", lambda p: host_costs(replays[p["label"]]))
    path = _same(points, "host cost path", lambda p: host_cost_path(replays[p["label"]], stages))
    cpu = _same(
        points,
        "serving host CPU",
        lambda p: (replays[p["label"]]["outcome"].get("host_cost") or {}).get("serving_host_cpu"),
    )
    priced = {stage: origin for stage, (value, origin) in stages.items() if value is not None}
    origins = set(priced.values())
    if "lookup" in origins and host_cost_source is None:
        raise ValueError("the replay priced host costs from the measured host-cost data; pass --host-cost-pin")
    named = {"hand-entered": "hand-entered", "lookup": host_cost_source}
    if not origins:
        source = "none"
    elif len(origins) == 1:
        source = named[next(iter(origins))]
    else:
        source = {f"engine.{stage}": named[origin] for stage, origin in priced.items()}
    # A cost is measured on the serving CPU only when the host-cost data, keyed by the stated CPU, supplied it.
    measured = origins == {"lookup"}
    assumptions = [_assumption("host_cost_path", path, "verified" if measured else "estimated", "calibration")]
    for stage, (value, origin) in stages.items():
        status = "verified" if origin == "lookup" else "estimated"
        assumptions.append(_assumption(f"engine.{stage}", value, status, "calibration"))
    assumptions.append(_assumption("host_cost_source", source, "verified" if measured else "estimated", "calibration"))
    return assumptions, cpu, "lookup" in origins


def build_records(
    points,
    replays,
    configuration,
    *,
    code_version,
    op_latency_pin_bytes,
    spec,
    evaluator_revision,
    producer_name,
    host_cost_pin_bytes=None,
    gpu_time=None,
    snapshot_id=None,
    frontend=None,
    identity_settings=None,
    notes=(),
    created_at=None,
):
    """``[(EvalRecord, sidecars)]``, one per metric of ``METRICS``. ``spec`` is ``(mapping, SHA-256)``."""
    if not FULL_SHA.fullmatch(code_version or ""):
        raise ValueError(f"--code-version must be the full 40-hex AISim commit, got {code_version!r}")
    identity, depth = cell_identity(configuration, points, replays, identity_settings or {})
    check_system_spec({"system": identity.hardware}, spec[0])
    op_pin, _ = dataset_pin(op_latency_pin_bytes, "--op-latency-pin")
    host_pin, host_source = dataset_pin(host_cost_pin_bytes, "--host-cost-pin") if host_cost_pin_bytes else (None, None)
    host_assumptions, serving_cpu, looked_up = host_cost_assumptions(points, replays, host_source)
    timing = _same(points, "worker timing", lambda p: replays[p["label"]]["timing"])
    corpora = {p["label"]: corpus_identity(replays[p["label"]]) for p in points}
    pins = {
        "op": op_pin,
        "replay_config": _digest({label: pinned_config(replays[label], corpora[label][0]) for label in replays}),
    }
    if looked_up:
        pins["host_cost"] = host_pin
    prediction = PredictionIdentity.build(CODE_PATH, pins, spec[1], code_version)
    scored = {p["label"]: score_point(p, replays[p["label"]]) for p in points}
    accept = acceptance(points, replays, depth) if depth > 0 else {}
    walls = [replays[label]["outcome"].get("wall_seconds") for label in replays]
    wall = round(sum(walls), 3) if all(type(w) in (int, float) and math.isfinite(w) and w >= 0 for w in walls) else None
    implementation = configuration.body.implementation
    silicon = {
        p["label"]: {
            "benchmark_id": p["manifest"]["id"],
            "lanes": p["manifest"]["lanes"],
            "official_requests": p["manifest"]["measured_requests"],
            "bundle_sha256": p["bundle_sha256"],
        }
        for p in points
    }
    records = []
    with tempfile.TemporaryDirectory(prefix="e2e-record-") as scratch:
        for metric in METRICS:
            truth, per_case, exclusions, drops = build_cases(metric, points, scored, accept=accept)
            if not truth:
                raise ValueError(f"no {metric} case has a usable measurement")
            work = Path(scratch) / metric
            truth_artifact = write_truth_table(work / "truth.parquet", truth)
            truth_bytes = (work / "truth.parquet").read_bytes()
            truth_artifact = truth_artifact.model_copy(update={"path": f"truth/{truth_artifact.sha256}.parquet"})
            per_case_bytes = per_case_table(per_case, work / "per-case.parquet")
            per_case_sha = hashlib.sha256(per_case_bytes).hexdigest()
            per_case_artifact = Artifact(
                artifact_id="per-case",
                path=f"cases/{per_case_sha}.parquet",
                role="per-case",
                format="parquet",
                schema=PER_CASE_SCHEMA,
                sha256=per_case_sha,
                bytes=len(per_case_bytes),
                rows=len(per_case),
            )
            coverage = {
                "points": {
                    label: {
                        "requests": scored[label]["scores"]["coverage"],
                        "agentx_metrics": scored[label]["metrics"][metric],
                    }
                    for label in sorted(scored)
                }
            }
            cases = [(c, t, p[1]) for (c, _, t), p in zip(truth, per_case, strict=True)]
            assumptions = [
                _assumption("metric", metric, "verified", "truth"),
                _assumption("timing_boundary", "client", "verified", "truth"),
                _assumption("truth_drops", drops, "verified", "truth"),
                _assumption("silicon_points", silicon, "verified", "truth"),
                _assumption("implementation", implementation, "verified" if implementation else "estimated", "truth"),
                _assumption("serving_cpu", serving_cpu, "verified" if serving_cpu else "estimated", "truth"),
                _assumption("frontend", frontend, "verified" if frontend else "estimated", "truth"),
                *host_assumptions,
                _assumption("timing", timing, "verified", "calibration"),
                _assumption(
                    "replay_corpus",
                    {label: corpora[label][0] for label in sorted(corpora)},
                    "verified" if all(v for _, v in corpora.values()) else "estimated",
                    "calibration",
                ),
                _assumption(
                    "code_version_check",
                    "asserted by the producer: the replay output does not name the AISim revision",
                    "estimated",
                    "calibration",
                ),
                *(_assumption(name, text, "estimated", "calibration") for name, text in notes),
            ]
            if metric == "tpot_ms" and accept:
                assumptions.append(
                    _assumption(
                        "accept_len_source",
                        "inputs accept_len: the profile-phase mean of the point's acceptance series (no per-request "
                        "acceptance is recorded); predicted_accept_len: the replay's configured expected accepted "
                        "length; both count the bonus token",
                        "verified",
                        "truth",
                    )
                )
            shadowed = sorted(name for name, n in Counter(a.name for a in assumptions).items() if n > 1)
            if shadowed:
                raise ValueError(f"--assumption names an assumption the writer records: {shadowed}")
            record = EvalRecord(
                schema_version="aisim-eval/v1",
                prediction=prediction,
                truth=TruthIdentity(
                    layer="e2e",
                    snapshot_id=snapshot_id,
                    configuration_ids=[configuration.body.configuration_id()],
                    identity=identity,
                    artifacts=[truth_artifact],
                    truth_table_artifact_id="truth-table",
                ),
                results=compute_results(cases, exclusions, replay_coverage=coverage),
                assumptions=assumptions,
                gpu_time=gpu_time if gpu_time is not None else GpuTime.unknown(),
                simulation_cost=SimulationCost(wall_seconds=wall, gpu_seconds=0.0),
                producer=Producer(
                    kind="agent", name=producer_name, skill="aisim-eval", evaluator_revision=evaluator_revision
                ),
                tier="submitted",
                created_at=created_at or dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                findings=[per_case_artifact],
            )
            records.append((record, {truth_artifact.path: truth_bytes, per_case_artifact.path: per_case_bytes}))
    return records


def read_gpu_time(path):
    """A ``GpuTime`` document, bare or as the ``gpu_time`` member of the collect skill's helper output."""
    document = _read(path)
    return GpuTime.model_validate(document.get("gpu_time", document) if isinstance(document, dict) else document)


def _pairs(items, option, parse):
    found = {}
    for item in items:
        name, sep, text = item.partition("=")
        if not sep or not name or not text:
            raise SystemExit(f"{option} expects NAME=VALUE, got {item!r}")
        if name in found:
            raise SystemExit(f"{option} {name} is given twice")
        found[name] = parse(text)
    return found


def _json_or_text(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--point",
        nargs=2,
        action="append",
        required=True,
        metavar=("SILICON_BUNDLE", "REPLAY_DIR"),
        help="an AgentX bundle directory and the engine replay output directory of the same point; repeatable",
    )
    parser.add_argument("--code-version", required=True, help="full AISim commit SHA the replay ran at")
    parser.add_argument(
        "--op-latency-pin", required=True, type=Path, help="op_latency_pin.json as it is at --code-version"
    )
    parser.add_argument(
        "--host-cost-pin",
        type=Path,
        help="host_cost_pin.json as it is at --code-version; required when the replay used the measured host costs",
    )
    parser.add_argument("--system-spec", required=True, type=Path, help="system spec YAML of the cell's hardware")
    parser.add_argument("--evaluator-revision", required=True, help="commit of this writer")
    parser.add_argument("--producer-name", required=True, help="producer name recorded on the records")
    parser.add_argument("--root", required=True, type=Path, help="dataset root; the records go under eval/")
    parser.add_argument("--gpu-time", type=Path, help="aisim-gpu-time/v1 JSON of the silicon collection")
    parser.add_argument("--snapshot-id", help="dataset snapshot the silicon bundles came from")
    parser.add_argument("--frontend", choices=FRONTENDS, help="serving frontend of the silicon run, when known")
    parser.add_argument(
        "--identity-setting",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="identity effective setting the bundles do not name (VALUE is JSON, else text); repeatable",
    )
    parser.add_argument(
        "--assumption", action="append", default=[], metavar="NAME=TEXT", help="estimated calibration note"
    )
    args = parser.parse_args(argv)
    started = time.monotonic()
    identity_settings = _pairs(args.identity_setting, "--identity-setting", _json_or_text)
    notes = list(_pairs(args.assumption, "--assumption", str).items())
    configuration, points = load_silicon([bundle for bundle, _ in args.point])
    replays = {point["label"]: load_replay(replay) for point, (_, replay) in zip(points, args.point, strict=True)}
    records = build_records(
        points,
        replays,
        configuration,
        code_version=args.code_version,
        op_latency_pin_bytes=args.op_latency_pin.read_bytes(),
        host_cost_pin_bytes=args.host_cost_pin.read_bytes() if args.host_cost_pin else None,
        spec=read_system_spec(args.system_spec),
        evaluator_revision=args.evaluator_revision,
        producer_name=args.producer_name,
        gpu_time=read_gpu_time(args.gpu_time) if args.gpu_time else None,
        snapshot_id=args.snapshot_id,
        frontend=args.frontend,
        identity_settings=identity_settings,
        notes=notes,
    )
    for record, sidecars in records:
        path = write_record(args.root, record, sidecars=sidecars)
        metric = next(a.value for a in record.assumptions if a.name == "metric")
        print(f"{path}: {metric} {record.results.n_scored}/{record.results.n_total} cases scored")
    print(f"{len(records)} records ({time.monotonic() - started:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
