# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The expected result envelope follows ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/instrumented_scheduler.py and worker_factory.py at
# b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""CPU-only checks of ``runtime/selfbench_contract.py``: the request, the capabilities, the result, the names.

No engine and no GPU are involved. The backend of every payload is ``fakeengine``, which does not exist, and
every time value in this file is FAKE: it was typed in to exercise the checks and was never measured.

The functions without a leading underscore build requests and results. Other test files import them.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest
from collector.fpm_forward.runtime import selfbench_artifact as core_artifact
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_artifact as artifact

from aisim.fpm_contract import FPM_RESOLVED_CONFIG_TEMPLATE

pytestmark = pytest.mark.unit

AISIM_ROOT = Path(__file__).resolve().parents[3]
RUNTIME = AISIM_ROOT / "collector/fpm_forward/runtime"

BACKEND = "fakeengine"
PLAN_SHA256 = "5" * 64

# FAKE times of one point, in seconds. A decode point records six steps and keeps the third to the fifth.
PREFILL_TIMES = (0.25,)
DECODE_TIMES = (0.9, 0.05, 0.04, 0.06, 0.05, 0.02)
DECODE_KEPT = (2, 3, 4)


# -----------------------------------------------------------------------------------------------------------------
# Builders
# -----------------------------------------------------------------------------------------------------------------


def request_document(output_path="/results/benchmark.json", phases=("prefill", "decode"), dp=1):
    """A request that gives the required fields and the output path, and leaves every default to the reader."""
    return {
        "schema": "aisim.selfbench.request",
        "schema_version": 1,
        "run": {
            "cell_id": "cell-0001",
            "plan_sha256": PLAN_SHA256,
            "attempt_id": "attempt-0001",
            "output_path": output_path,
        },
        "target": {
            "backend": BACKEND,
            "backend_version": "1.0",
            "model": {"path": "/models/fake", "served_name": "fake", "revision": None, "has_expert_layers": False},
            "layout": {"tp": 1, "pp": 1, "dp": dp, "cp": 1, "moe_tp": 1, "moe_ep": 1, "nodes": 1},
        },
        "engine": {"kv_cache_dtype": "bf16"},
        "workload": {"phases": list(phases)},
    }


def prefill_point(benchmark_id, cached_tokens=0, stamps=()):
    return {
        "point_type": "prefill",
        "benchmark_id": benchmark_id,
        "batch_size": 2,
        "total_prefill_tokens": 64,
        "total_kv_read_tokens": cached_tokens,
        "sample_reasons": ["uniform", *stamps],
    }


def decode_point(benchmark_id, stamps=("kvwarm_real_kv",)):
    return {
        "point_type": "decode",
        "benchmark_id": benchmark_id,
        "batch_size": 2,
        "total_prefill_tokens": 0,
        "total_kv_read_tokens": 256,
        "sample_reasons": ["uniform", *stamps],
    }


def default_points(document):
    """A prefill point without cached tokens, one with a real prefix, and a decode point on a real context."""
    points = []
    if "prefill" in document["workload"]["phases"]:
        points += [prefill_point(1), prefill_point(2, cached_tokens=128, stamps=("prefill_real_seed",))]
    if "decode" in document["workload"]["phases"]:
        points.append(decode_point(len(points) + 1))
    return points


def step_record(point, dp_rank=0, with_gpu_time=False):
    """The step record of one rank for one point, with FAKE times. The GPU time is half the wall time."""
    decode = point["point_type"] == "decode"
    times = DECODE_TIMES if decode else PREFILL_TIMES
    kept = list(DECODE_KEPT) if decode else [0]
    kept_times = sorted(times[index] for index in kept)
    value = kept_times[len(kept_times) // 2]
    batch, new_tokens, cached = point["batch_size"], point["total_prefill_tokens"], point["total_kv_read_tokens"]
    record = {
        "counter_id": point["benchmark_id"],
        "dp_rank": dp_rank,
        "wall_time": value,
        "scheduled_requests": {
            "num_prefill_requests": 0 if decode else batch,
            "sum_prefill_tokens": new_tokens,
            "sum_prefill_kv_tokens": 0 if decode else cached,
            "num_decode_requests": batch if decode else 0,
            "sum_decode_kv_tokens": cached if decode else 0,
        },
        "estimate": {
            "method": "upper_median" if decode else "single_sample",
            "sample_indices": kept,
            "spread": (kept_times[-1] - kept_times[0]) / value if decode else None,
            "repeats": 0,
        },
        "samples": [
            {"index": index, "wall_time": time, "basis": "engine_step", "start": 100.0 + index, "end": 101.0 + index}
            | {"graph": 2 if decode else None}
            for index, time in enumerate(times)
        ],
    }
    if with_gpu_time:
        record["gpu_time"] = value / 2
        for sample in record["samples"]:
            sample["gpu_time"] = sample["wall_time"] / 2
    return record


def result_row(point, ranks=(0,), with_gpu_time=False):
    """One row of results[]: the point, its state as its stamps say, and one step record per rank.

    A prefill point without cached tokens and without a stamp has no state. Any other point without a stamp
    has a fabricated one.
    """
    stamps = set(point["sample_reasons"])
    stateless = point["point_type"] == "prefill" and point["total_kv_read_tokens"] == 0
    if stamps & {"prefill_real_seed", "kvwarm_real_kv"}:
        state, method = "real", "seed_request"
    elif stamps & {"prefill_fake_prefix", "kvwarm_fake_fallback"} or not stateless:
        state, method = "synthetic", "fabricated"
    else:
        state, method = "not_applicable", None
    return {
        "point": point,
        "state": state,
        "state_method": method,
        "fpms": [step_record(point, rank, with_gpu_time) for rank in ranks],
    }


def engine_block(document, dp_rank=0):
    layout = document["target"]["layout"]
    return {
        "name": BACKEND,
        "version": "1.0",
        "build": None,
        "argv": ["--model-path", "/models/fake"],
        "layout": {key: layout[key] for key in ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep")}
        | {"dp_rank": dp_rank, "dp_size": layout["dp"]},
        "limits": {
            "max_num_batched_tokens": 8192,
            "max_num_seqs": 64,
            "context_length": 4096,
            "max_kv_tokens": 100000,
            "kv_block_tokens": None,
            "scope": "identical",
        },
        "graphs": {"decode_batch_sizes": [1, 2, 4], "prefill_token_sizes": None, "resolution": "resolved"},
        "kv_cache": {"dtype": "bf16", "stored_dtype": "bfloat16", "argument": None, "prefix_cache": True},
        "model": {
            "path": "/models/fake",
            "architectures": ["FakeForCausalLM"],
            "dtype": "bfloat16",
            "has_expert_layers": False,
        },
        "host": {"gpu_model": "FAKE", "gpu_count": 1, "torch": None, "cuda": None},
        "native": {"header": {"version": 1}},
    }


def protocol_block(document, with_gpu_time=False):
    clock = document.get("measurement", {}).get("clock", "host")
    state = {"requested": "auto", "resolved": "real", "method": "seed_request", "reason": None}
    block = {
        "content": {"source": "seeded_token_ids", "seed": "0", "identity": None, "token_range": [1000, 2000]}
        | {"dataset": None},
        "state": {"prefill_prefix": dict(state), "decode_context": dict(state)},
        "timing": {
            "metric": "gpu_time" if clock == "gpu" else "wall_time",
            "clock": "gpu" if clock == "gpu" else "host",
            "requested": clock,
            "status": "complete" if with_gpu_time else "unavailable",
            "reason": None,
        },
        "warmup": {"iterations": 5, "prompt_tokens": 16},
        "ranks": None,
    }
    if "prefill" in document["workload"]["phases"]:
        block["prefill"] = {"samples": len(PREFILL_TIMES), "basis": "engine_step"}
    if "decode" in document["workload"]["phases"]:
        block["decode"] = {"raw_steps": len(DECODE_TIMES), "kept_steps": list(DECODE_KEPT)}
        block["decode"] |= {"reduction": "upper_median", "basis": "engine_step"}
    return block


def grid_block(document, expected_points):
    excluded = {"phase": document["workload"]["phases"][-1], "reason": "above_engine_limit", "count": 2}
    return {
        "digest": "grid-0001",
        "source": "generated",
        "rules": {"name": "fakeengine-grid", "version": 1},
        "inputs": {"max_num_seqs": 64},
        "expected_points": expected_points,
        "missing_phases": [],
        "excluded": [excluded | {"bounds": {"batch_size": [65, 128]}}],
    }


def rank_result(document=None, dp_rank=0, points=None, with_gpu_time=False):
    """The file of one rank of a complete run."""
    document = request_document() if document is None else document
    points = default_points(document) if points is None else points
    return {
        "schema": "aisim.selfbench.result",
        "schema_version": 4,
        "artifact_type": "rank",
        "status": "complete",
        "valid": True,
        "stop_reason": None,
        "error": None,
        "errors": [],
        "run": {
            "run_id": "run-0001",
            "cell_id": document["run"]["cell_id"],
            "plan_sha256": document["run"]["plan_sha256"],
            "attempt_id": document["run"]["attempt_id"],
            "request_sha256": contract.request_sha256(contract.request_text(document)),
            "started_at": "2026-01-01T00:00:00+00:00",
            "completed_at": "2026-01-01T00:10:00+00:00",
            "elapsed_seconds": 600.0,
            "measured_seconds": 480.0,
        },
        "producer": {"name": "fake-producer", "version": 1, "backend": BACKEND, "variant": None},
        "request": copy.deepcopy(document),
        "environment": {"retired_set": [], "engine": {}, "declared": {}},
        "checks": [{"rule": "kv_cache_dtype", "verdict": "pass", "requested": "bf16", "resolved": "bfloat16"}],
        "engine": engine_block(document, dp_rank),
        "protocol": protocol_block(document, with_gpu_time),
        "grid": grid_block(document, len(points)),
        "coverage": {"expected_points": len(points), "completed_points": len(points), "skipped_points": 0},
        "results": [result_row(copy.deepcopy(point), (dp_rank,), with_gpu_time) for point in points],
        "skipped_points": [],
        "diagnostics": [],
    }


def partial_result(document=None, dp_rank=0):
    """The file of one rank of a run that its time budget ended after the first point."""
    payload = rank_result(document, dp_rank)
    payload.update(status="partial", valid=False, stop_reason="timeout")
    payload["errors"] = ["the time budget ended the run after 1 of 3 points"]
    del payload["results"][1:]
    payload["coverage"]["completed_points"] = 1
    return payload


def failed_before_build_result(document=None, reason="rejected", detail="the request was refused", message=None):
    """The file of a run that failed before the engine was built: no engine, no protocol, no grid, no points."""
    payload = rank_result(document)
    for key in ("engine", "protocol", "grid"):
        del payload[key]
    payload.update(status="failed", valid=False, checks=[], results=[], errors=[f"{reason}: {detail}"])
    payload["error"] = {"reason": reason, "detail": detail, "engine_message": message}
    payload["coverage"] = {"expected_points": 0, "completed_points": 0, "skipped_points": 0}
    return payload


def result_bytes(payload):
    """The bytes of a result file."""
    return json.dumps(payload, allow_nan=False).encode("utf-8")


def rank_file_entries(rank_payloads):
    """The files[] entries of the rank files of one node, from the bytes ``result_bytes`` gives."""
    document = rank_payloads[0]["request"]
    first_rank = rank_payloads[0]["engine"]["layout"]["dp_rank"]
    names = contract.result_paths(document["run"]["output_path"], len(rank_payloads), first_rank)["rank_paths"]
    return [
        contract.file_entry(name, result_bytes(payload)) for name, payload in zip(names, rank_payloads, strict=True)
    ]


def merged_result(rank_payloads):
    """The merged file of the given rank files: the first one's blocks, and every rank's step record per point."""
    merged = copy.deepcopy(rank_payloads[0])
    merged["artifact_type"] = "merged"
    for index, row in enumerate(merged["results"]):
        row["fpms"] = [copy.deepcopy(payload["results"][index]["fpms"][0]) for payload in rank_payloads]
    merged["files"] = rank_file_entries(rank_payloads)
    return merged


def node_results(document=None):
    """The rank results of every rank of a complete run on one node, and their merged result."""
    document = request_document(dp=2) if document is None else document
    ranks = [rank_result(document, rank) for rank in range(document["target"]["layout"]["dp"])]
    return ranks, merged_result(ranks)


def write_result_files(folder, dp=2):
    """Write the result files of a complete run into ``folder``. Returns the rank paths and the merged path."""
    ranks, merged = node_results(request_document(output_path=str(folder / "benchmark.json"), dp=dp))
    paths = contract.result_paths(str(folder / "benchmark.json"), dp)
    for path, payload in zip(paths["rank_paths"], ranks, strict=True):
        Path(path).write_bytes(result_bytes(payload))
    Path(paths["merged_path"]).write_bytes(result_bytes(merged))
    return [Path(path) for path in paths["rank_paths"]], Path(paths["merged_path"])


class FakeRules(contract.BackendRules):
    """The rules of the backend that does not exist.

    One refused request value, one fact rule, one rule for the protocol block, fixed step numbers and one
    native key.
    """

    backend = BACKEND
    name = "fakeengine-grid"
    version = 1
    environment_prefixes = ("FAKE_",)
    measurement_env = ("FAKE_GRAPHS",)

    def capabilities(self, backend_version=None):
        return {"backend": BACKEND, "fields": {"measurement.gc_policy": {"values": ["default"]}}}

    def protocol_refusal(self, request, engine, protocol):
        if engine["model"]["has_expert_layers"] and protocol["content"]["source"] != "dataset_text":
            return "a model with expert layers is measured with dataset text"
        return None

    def fact_checks(self, request, engine):
        stored = engine["kv_cache"]["stored_dtype"]
        verdict = "pass" if stored == "bfloat16" else "fail"
        requested = request["engine"]["kv_cache_dtype"]
        return [{"rule": "kv_cache_dtype", "verdict": verdict, "requested": requested, "resolved": stored}]

    def step_numbers(self, phase, request):
        if phase == "decode":
            return {"raw_samples": 6, "kept_indices": [2, 3, 4], "method": "upper_median"}
        return {"raw_samples": 1, "kept_indices": [0], "method": "single_sample"}

    def validate_native(self, native):
        if "header" not in native:
            raise ValueError("header is required")


def _at(value, path):
    for key in path:
        value = value[key]
    return value


def put(*path_and_value):
    """A change that sets the value at a key path: ``put("run", "cell_id", "other")``."""
    *path, value = path_and_value

    def change(payload):
        _at(payload, path[:-1])[path[-1]] = value

    return change


def drop(*path):
    def change(payload):
        del _at(payload, path[:-1])[path[-1]]

    return change


def both(*changes):
    def change(payload):
        for one in changes:
            one(payload)

    return change


def _changed(build, change):
    payload = build()
    change(payload)
    return payload


def _nested_list(levels):
    """A list that is ``levels`` levels deep, as ``contract.nesting`` counts them. No call is made per level."""
    value = []
    for _ in range(levels - 1):
        value = [value]
    return value


# -----------------------------------------------------------------------------------------------------------------
# The request
# -----------------------------------------------------------------------------------------------------------------


def test_read_request_fills_every_default():
    document = _changed(request_document, drop("run", "output_path"))
    given = copy.deepcopy(document)

    assert contract.read_request(document) == {
        "schema": "aisim.selfbench.request",
        "schema_version": 1,
        "run": {
            "cell_id": "cell-0001",
            "plan_sha256": PLAN_SHA256,
            "attempt_id": "attempt-0001",
            "output_path": "/results/benchmark.json",
            "time_budget_seconds": 10200,
            "stop_grace_seconds": 30,
            "label": "",
        },
        "target": given["target"],
        "engine": {
            "limits": {"max_num_batched_tokens": None, "max_num_seqs": None, "context_length": None},
            "memory_fraction": None,
            "kv_cache_dtype": "bf16",
            "environment": {},
            "prefix_cache": True,
            "graphs": {"policy": "engine", "decode_batch_sizes": None, "prefill_token_sizes": None},
            "options": {},
        },
        "workload": {
            "phases": ["prefill", "decode"],
            "points": {
                "source": "generated",
                "caps": {
                    "prefill_new_token_samples": 64,
                    "prefill_cached_token_samples": 16,
                    "prefill_batch_size_samples": 3,
                    "decode_context_token_samples": 128,
                    "decode_batch_size_samples": 128,
                    "decode_max_batch_size": None,
                },
                "manifest": None,
                "sha256": None,
            },
            "imbalanced": False,
        },
        "content": {"source": "auto", "seed": "0", "dataset": {"uri": None, "sha256": None, "cache_dir": None}},
        "state": {"prefill_prefix": "auto", "decode_context": "auto"},
        "measurement": {
            "warmup_iterations": 5,
            "decode_repeats": None,
            "power_window_seconds": None,
            "gc_policy": "default",
            "clock": "host",
            "point_timeout_seconds": None,
            "on_point_failure": "stop",
            "agreement": {"tolerance": None, "max_repeats": 0},
        },
    }
    assert document == given  # the reader returns a new document and leaves the one it was given alone

    # A cap that is given is kept, beside the defaults of the other caps.
    document["workload"]["points"] = {"caps": {"decode_max_batch_size": 64}}
    caps = contract.read_request(document)["workload"]["points"]["caps"]
    assert (caps["decode_max_batch_size"], caps["decode_batch_size_samples"]) == (64, 128)


@pytest.mark.parametrize(
    "block",
    [
        (),
        ("run",),
        ("target",),
        ("target", "model"),
        ("target", "layout"),
        ("engine",),
        ("engine", "limits"),
        ("engine", "graphs"),
        ("workload",),
        ("workload", "points"),
        ("workload", "points", "caps"),
        ("content",),
        ("content", "dataset"),
        ("state",),
        ("measurement",),
        ("measurement", "agreement"),
    ],
    ids=lambda block: ".".join(("request", *block)),
)
def test_read_request_refuses_an_unknown_key_at_every_level(block):
    document = request_document()
    for depth in range(len(block)):
        _at(document, block[:depth]).setdefault(block[depth], {})
    _at(document, block)["surprise"] = 1

    with pytest.raises(ValueError, match=re.escape(".".join(("request", *block)) + ': unknown key "surprise"')):
        contract.read_request(document)


@pytest.mark.parametrize(
    "field",
    [
        ("schema",),
        ("schema_version",),
        ("run", "cell_id"),
        ("run", "plan_sha256"),
        ("run", "attempt_id"),
        ("target", "backend"),
        ("target", "backend_version"),
        ("target", "model", "path"),
        ("target", "model", "served_name"),
        ("target", "model", "revision"),
        ("target", "model", "has_expert_layers"),
        *(("target", "layout", key) for key in ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep", "nodes")),
        ("engine", "kv_cache_dtype"),
        ("workload", "phases"),
    ],
    ids=".".join,
)
def test_read_request_refuses_a_missing_required_field(field):
    document = _changed(request_document, drop(*field))

    with pytest.raises(ValueError, match=re.escape(".".join(("request", *field)) + ": is required")):
        contract.read_request(document)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        # Words outside a closed vocabulary.
        (put("workload", "phases", ["decode", "prefill"]), "request.workload.phases: must be"),
        (put("workload", "phases", ["mixed"]), 'request.workload.phases[0]: must be one of "prefill", "decode"'),
        (put("workload", "points", {"source": "file"}), "request.workload.points.source: must be one of"),
        (put("content", {"source": "random"}), "request.content.source: must be one of"),
        (put("state", {"decode_context": "fake"}), "request.state.decode_context: must be one of"),
        (put("engine", "graphs", {"policy": "off"}), "request.engine.graphs.policy: must be one of"),
        (put("measurement", {"gc_policy": "never"}), "request.measurement.gc_policy: must be one of"),
        (put("measurement", {"clock": "wall"}), "request.measurement.clock: must be one of"),
        (put("measurement", {"on_point_failure": "retry"}), "request.measurement.on_point_failure: must be one of"),
        # Values of the wrong type or outside their range.
        (put("schema", "aisim.selfbench.result"), 'request.schema: must be "aisim.selfbench.request", got'),
        (put("schema_version", 2), "request.schema_version: must be 1, got 2"),
        (put("target", "layout", "tp", True), "request.target.layout.tp: must be an integer"),
        (put("target", "layout", "dp", 0), "request.target.layout.dp: must be at least 1"),
        (put("run", "time_budget_seconds", "600"), "request.run.time_budget_seconds: must be an integer"),
        (put("run", "plan_sha256", "AB" * 32), "request.run.plan_sha256: must be the 64 lower-case"),
        (put("run", "output_path", "/results/"), "request.run.output_path: must name a file"),
        (put("engine", "memory_fraction", 1.5), "request.engine.memory_fraction: must be at most 1"),
        (put("engine", "prefix_cache", 1), "request.engine.prefix_cache: must be true or false"),
        (put("content", {"dataset": {"sha256": "abc"}}), "request.content.dataset.sha256: must be the 64"),
        (
            put("workload", "points", {"caps": {"decode_max_batch_size": 0}}),
            "request.workload.points.caps.decode_max_batch_size: must be at least 1",
        ),
        # Text that has no UTF-8 form cannot be hashed or staged: a lone surrogate.
        (put("content", {"seed": "\ud800"}), "request.content.seed: must be text that can be encoded as UTF-8"),
        (put("run", "label", "\udcff"), "request.run.label: must be text that can be encoded as UTF-8"),
        (put("run", "output_path", "/results/\udcff.json"), "request.run.output_path: must be text that can be"),
        (
            put("engine", "environment", {"FAKE_\udcff": "1"}),
            "request.engine.environment: keys must be text that can be encoded as UTF-8",
        ),
        (
            put("engine", "options", {BACKEND: {"tags": ["plain", "\udcff"]}}),
            f"request.engine.options.{BACKEND}.tags[1]: must be text that can be encoded as UTF-8",
        ),
        # The two open parts are checked as shapes.
        (put("engine", "environment", {"FAKE_FLAG": 1}), "request.engine.environment.FAKE_FLAG: must be text"),
        (put("engine", "options", {BACKEND: ["fast"]}), f"request.engine.options.{BACKEND}: must be an object"),
        # A manifest and its digest belong to the points source "manifest" and to no other.
        (put("workload", "points", {"source": "manifest"}), "request.workload.points.manifest: must be given"),
        (put("workload", "points", {"sha256": "0" * 64}), "request.workload.points.sha256: must be given"),
    ],
)
def test_read_request_refuses_a_bad_value(change, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        contract.read_request(_changed(request_document, change))


def test_read_request_leaves_the_keys_of_the_two_open_parts_to_the_backend():
    document = request_document()
    document["engine"] |= {"environment": {"ANY_NAME": ""}, "options": {"anyengine": {"any": {"key": [1, None]}}}}

    request = contract.read_request(document)

    assert request["engine"]["environment"] == {"ANY_NAME": ""}
    assert request["engine"]["options"] == {"anyengine": {"any": {"key": [1, None]}}}


def test_request_text_is_one_form_and_the_digest_is_of_the_staged_bytes(tmp_path):
    document = request_document()
    reordered = dict(reversed(document.items())) | {"run": dict(reversed(document["run"].items()))}

    text = contract.request_text(document)
    assert text == contract.request_text(reordered)  # two renders of one cell are the same bytes
    assert text.endswith("}\n") and text.isascii()

    staged = tmp_path / "request.json"
    staged.write_text(text, encoding="utf-8")
    parsed = contract.load_request(staged)
    assert parsed["document"] == document  # what a result echoes: the document as it was read
    assert parsed["request"] == contract.read_request(document)
    assert parsed["sha256"] == hashlib.sha256(text.encode()).hexdigest() == contract.request_sha256(text)

    # Another spelling of the same document is another file: the digest follows the bytes, not the meaning.
    compact = json.dumps(document).encode()
    assert contract.parse_request(compact)["document"] == document
    assert contract.parse_request(compact)["sha256"] == hashlib.sha256(compact).hexdigest() != parsed["sha256"]


def test_request_text_carries_text_outside_ascii_in_ascii():
    document = request_document()
    document["run"]["label"] = "caf\u00e9 \u2615 \U0001f600"
    document["engine"]["environment"] = {"\u00dcBER": "stra\u00dfe"}

    text = contract.request_text(document)

    assert text.isascii() and "\\u00e9" in text
    assert contract.parse_request(text)["document"] == document
    assert contract.parse_request(text.encode("ascii"))["request"]["run"]["label"] == document["run"]["label"]


def test_request_text_tells_a_whole_number_from_a_fraction():
    # 1 and 1.0 are equal in Python and are two numbers in JSON: two files, two digests.
    whole, fraction = request_document(), request_document()
    whole["engine"]["memory_fraction"] = 1
    fraction["engine"]["memory_fraction"] = 1.0

    assert whole == fraction
    assert contract.request_text(whole) != contract.request_text(fraction)


@pytest.mark.parametrize(
    "text",
    ['{"schema": NaN}', '{"schema": 1e400}', '{"schema": 1, "schema": 2}', "{", b"\xff", "[" * 100_000 + "]" * 100_000],
    ids=["nan", "number that overflows", "key given twice", "cut off", "not UTF-8", "nested too deeply to parse"],
)
def test_parse_request_refuses_text_that_is_not_one_json_document(text):
    with pytest.raises(ValueError, match="request: is not a JSON document"):
        contract.parse_request(text)


def test_load_json_refuses_what_is_not_a_finite_number_and_what_is_nested_too_deeply():
    assert contract.load_json('{"x": 1e308, "y": -2.5, "z": 10}') == {"x": 1e308, "y": -2.5, "z": 10}
    for text in ('{"x": 1e400}', '{"x": -1e400}', "[1.0, 123456789e999]"):
        with pytest.raises(ValueError, match="is outside the range of a float"):
            contract.load_json(text)
    for text in ('{"x": Infinity}', '{"x": -Infinity}', '{"x": NaN}'):
        with pytest.raises(ValueError, match="is not a JSON value"):
            contract.load_json(text)

    # Nesting that the parser does not follow is a refusal like any other, not a RecursionError.
    with pytest.raises(ValueError, match="nested too deeply"):
        contract.load_json("[" * 100_000 + "]" * 100_000)


def _request_text_with_a_nested_option(depth):
    """The text of a request with an option of the backend that is ``depth`` lists inside each other.

    Four containers lie around the option: the request, its engine block, the options and those of the backend.
    """
    text = contract.request_text(request_document())
    deep = "[" * depth + "]" * depth
    nested = text.replace('"kv_cache_dtype"', f'"options": {{"fakeengine": {{"deep": {deep}}}}}, "kv_cache_dtype"')
    assert nested != text
    return nested


@pytest.mark.parametrize(
    ("depth", "message"),
    [
        (61, "request: is nested deeper than 64 levels"),
        (2_000, "request: is nested deeper than 64 levels"),
        (100_000, "request: is not a JSON document: the text is nested too deeply"),
    ],
    ids=["one level above the limit", "far above the limit", "too deep to parse"],
)
def test_parse_request_refuses_a_document_that_is_nested_too_deeply(depth, message):
    # Text that the parser follows is held to the nesting limit of a request by the reader, and text that it
    # does not follow is no JSON document. Both ends are a ValueError.
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        contract.parse_request(_request_text_with_a_nested_option(depth))


def test_parse_request_reads_a_document_at_the_nesting_limit():
    parsed = contract.parse_request(_request_text_with_a_nested_option(60))

    assert contract.nesting(parsed["document"]) == contract.MAX_REQUEST_NESTING == 64
    assert parsed["request"]["engine"]["options"] == parsed["document"]["engine"]["options"]


def test_nesting_counts_the_containers_that_lie_inside_each_other():
    assert contract.nesting(None) == contract.nesting("text") == contract.nesting(7) == 0
    assert contract.nesting({}) == contract.nesting([]) == contract.nesting(()) == 1
    assert contract.nesting({"a": 1, "b": "text"}) == 1
    assert contract.nesting({"a": [1, (2, {"b": None})], "c": {}}) == 4
    assert contract.nesting({("a", ("b",)): 1}) == 1  # a key is not followed
    assert contract.nesting(((((),),),)) == 4  # a tuple inside a tuple is followed like a list inside a list
    assert contract.nesting(_nested_list(20_000)) == 20_000

    # The closed parts of both documents leave the levels of the limits to the open parts.
    assert contract.nesting(contract.read_request(request_document())) < 10
    assert contract.nesting(node_results()[1]) < 10
    assert (contract.MAX_REQUEST_NESTING, contract.MAX_RESULT_NESTING) == (64, 65)

    # With a stop the count ends at the first container above it, and for a value that holds itself too.
    assert contract.nesting(_nested_list(64), stop_above=64) == 64
    assert contract.nesting(_nested_list(20_000), stop_above=64) == 65
    loop = []
    loop.append(loop)
    assert contract.nesting(loop, stop_above=64) == 65


# A table that takes the option ``deep`` of the backend with any value.
DEEP_OPTION_TABLE = {"backend": BACKEND, "fields": {"engine.options": {"keys": {BACKEND: {"keys": {"deep": {}}}}}}}


def _nested_request(part, levels):
    """A request that is ``levels`` levels deep, with the field and the value that make it so.

    In the open part the deepest value is an option of the backend, around which four containers lie. In the
    closed part it stands where the ``state`` block belongs, inside the request alone.
    """
    document = request_document()
    if part == "open part":
        field, value = "engine.options", {BACKEND: {"deep": _nested_list(levels - 4)}}
        document["engine"]["options"] = value
    else:
        field, value = "state", _nested_list(levels - 1)
        document["state"] = value
    assert contract.nesting(document) == levels
    return document, field, value


def test_a_request_may_be_nested_as_deep_as_the_limit():
    document, field, value = _nested_request("open part", contract.MAX_REQUEST_NESTING)

    assert contract.read_request(document)["engine"]["options"] == value
    assert contract.parse_request(contract.request_text(document))["document"] == document
    assert contract.request_facts(document) == ONE_RANK
    assert contract.request_refusals(DEEP_OPTION_TABLE, document) == []
    assert contract.capability_refusal(DEEP_OPTION_TABLE, field, value) is None

    # In the closed part a value at the limit is answered by the reader's check of the block it stands for.
    document, field, value = _nested_request("closed part", contract.MAX_REQUEST_NESTING)
    for read in (
        contract.read_request,
        lambda document: contract.request_refusals(DEEP_OPTION_TABLE, document),
        lambda document: contract.capability_refusal(DEEP_OPTION_TABLE, field, value),
    ):
        with pytest.raises(ValueError, match=r"^request\.state: must be an object, got \[\["):
            read(document)


@pytest.mark.parametrize("levels", [65, 2_000, 20_000])
@pytest.mark.parametrize("part", ["open part", "closed part"])
def test_a_request_that_is_nested_deeper_than_the_limit_is_refused_with_one_text_at_every_depth(part, levels):
    document, field, value = _nested_request(part, levels)

    for read in (
        contract.read_request,
        contract.request_text,
        contract.request_facts,
        lambda document: contract.request_refusals(DEEP_OPTION_TABLE, document),
        # A planner that asks about the one field gets the text of a request that holds the value.
        lambda document: contract.capability_refusal(DEEP_OPTION_TABLE, field, value),
        lambda document: contract.capability_refusal(CAPABILITIES, field, value, ONE_RANK),
    ):
        with pytest.raises(ValueError, match="^request: is nested deeper than 64 levels$"):
            read(document)


def test_parse_request_holds_the_parsed_document_to_the_nesting_limit():
    document, _, _ = _nested_request("closed part", contract.MAX_REQUEST_NESTING + 1)

    with pytest.raises(ValueError, match="^request: is nested deeper than 64 levels$"):
        contract.parse_request(json.dumps(document))


def test_a_value_that_is_nested_too_deeply_to_be_written_is_shown_by_the_name_of_its_type():
    deep = _nested_list(20_000)

    assert contract._shown(deep) == "a list that is nested too deeply to be shown"
    assert contract._shown({"deep": deep}) == "a dict that is nested too deeply to be shown"
    assert contract._shown(_nested_list(64)) == "[" * 64 + "]" * 64
    # A dict whose keys cannot be sorted has no JSON text here and is shown as Python writes it, which follows
    # the nesting too.
    assert contract._shown({1: [], "a": 0}) == "{1: [], 'a': 0}"
    assert contract._shown({1: deep, "a": 0}) == "a dict that is nested too deeply to be shown"

    # The value of a rule outside the request is held to no limit. A text shows it by its type, with the
    # default text of the function and with a rule's own, and a rule for a mapping follows it one key down.
    shown = "a list that is nested too deeply to be shown"
    assert contract.capability_refusal(CAPABILITIES, "power", deep) == (
        f"{BACKEND} does not accept power = {shown}: the accepted values are false"
    )
    own = {"backend": BACKEND, "fields": {}, "features": {"probe": {"values": [None], "message": "got {value}"}}}
    assert contract.capability_refusal(own, "probe", deep) == f"got {shown}"
    assert contract.capability_refusal(CAPABILITIES, "probe", {"sidecar": deep}) == (
        f"{BACKEND} does not accept probe.sidecar = {shown}: the accepted values are false"
    )


def test_request_text_refuses_a_document_the_reader_refuses():
    with pytest.raises(ValueError, match="request.run.cell_id: is required"):
        contract.request_text(_changed(request_document, drop("run", "cell_id")))


def test_the_digest_of_a_points_manifest_is_the_digest_of_its_utf8_bytes():
    # The reader does not parse the manifest: any text has a digest. This one holds text outside ASCII.
    text = '{"schema_version": 1, "decode": [[2, 16]], "note": "caf\u00e9 \u2615"}'
    assert not text.isascii()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    document = request_document()
    document["workload"]["points"] = {"source": "manifest", "manifest": text, "sha256": digest}
    block = "workload.points"

    assert contract.sha256_hex(text.encode("utf-8")) == digest
    assert contract.read_request(document)["workload"]["points"] == document["workload"]["points"] | {
        "caps": contract.read_request(request_document())["workload"]["points"]["caps"]
    }
    assert contract.parse_request(contract.request_text(document))["document"] == document
    assert contract.request_refusals(CAPABILITIES, document) == []
    assert contract.capability_refusal(CAPABILITIES, "workload", document["workload"]) is None
    assert contract.capability_refusal(CAPABILITIES, block, document["workload"]["points"]) is None

    # The digest of another text, of the same text in other bytes, and a digest that is one of nothing.
    others = (hashlib.sha256(b"{}").hexdigest(), hashlib.sha256(text.encode("utf-16")).hexdigest(), "0" * 64)
    for other in others:
        document["workload"]["points"]["sha256"] = other
        message = re.escape(
            f"request.workload.points.sha256: is {other}, the SHA-256 of the UTF-8 bytes of the manifest is {digest}"
        )
        for read in (
            contract.read_request,
            contract.request_text,
            contract.request_facts,
            lambda document: contract.parse_request(json.dumps(document)),
            lambda document: contract.request_refusals(CAPABILITIES, document),
            lambda document: contract.capability_refusal(CAPABILITIES, "workload", document["workload"]),
            lambda document: contract.capability_refusal(CAPABILITIES, block, document["workload"]["points"]),
        ):
            with pytest.raises(ValueError, match=f"^{message}$"):
                read(document)
        # The echo of a result is a request, and is read as one.
        payload = _changed(rank_result, put("request", "workload", "points", dict(document["workload"]["points"])))
        with pytest.raises(ValueError, match=f"^result\\.{message}$"):
            contract.validate_result(payload)


@pytest.mark.parametrize(
    ("manifest", "tidy"),
    [
        # A manifest text, and what a reader that tidies text makes of it before it takes a digest.
        pytest.param('\ufeff{"decode": [[2, 16]]}', lambda text: text.removeprefix("\ufeff"), id="byte order mark"),
        pytest.param('{\r\n  "decode": [[2, 16]]\r\n}', lambda text: text.replace("\r\n", "\n"), id="CRLF line ends"),
        pytest.param('{"decode": [[2, 16]]}\n', str.strip, id="trailing newline"),
        pytest.param(
            '{"decode": [[2, 16]], "note": "cafe\u0301"}',
            lambda text: unicodedata.normalize("NFC", text),
            id="decomposed accent",
        ),
    ],
)
def test_the_digest_of_a_points_manifest_is_of_its_bytes_as_they_stand(manifest, tidy):
    # The digest is of the UTF-8 bytes of the manifest text exactly as the request holds it. The digest of the
    # tidied text is the digest of another text, and is refused like one.
    exact = hashlib.sha256(manifest.encode("utf-8")).hexdigest()
    tidied = hashlib.sha256(tidy(manifest).encode("utf-8")).hexdigest()
    assert tidy(manifest) != manifest and tidied != exact
    document = request_document()
    points = document["workload"]["points"] = {"source": "manifest", "manifest": manifest, "sha256": exact}

    assert contract.read_request(document)["workload"]["points"]["manifest"] == manifest
    assert contract.capability_refusal(CAPABILITIES, "workload.points", points) is None

    points["sha256"] = tidied
    message = re.escape(
        f"request.workload.points.sha256: is {tidied}, the SHA-256 of the UTF-8 bytes of the manifest is {exact}"
    )
    with pytest.raises(ValueError, match=f"^{message}$"):
        contract.read_request(document)
    with pytest.raises(ValueError, match=f"^{message}$"):
        contract.capability_refusal(CAPABILITIES, "workload.points", points)


# -----------------------------------------------------------------------------------------------------------------
# Capabilities
# -----------------------------------------------------------------------------------------------------------------

REVISION_MESSAGE = "fakeengine loads a checkpoint as it is stored; {field} = {value} cannot be asked for"
CAPABILITIES = {
    "backend": BACKEND,
    "fields": {
        "run.stop_grace_seconds": {"values": [30]},
        "target.model.revision": {"values": [None], "message": REVISION_MESSAGE},
        "target.layout.nodes": {"maximum": 1},
        "engine.prefix_cache": {"values": [True]},
        "engine.graphs.decode_batch_sizes": {"values": [None]},
        "engine.kv_cache_dtype": [
            {"refused_values": ["nvfp4"], "message": "fakeengine cannot store {value} yet"},
            {"values": ["bf16", "fp8"]},
        ],
        "engine.environment": [
            {"when": {"multiple_ranks": True}, "keys": {"FAKE_COLOCATE": {"values": ["1"]}}}
            | {"required_keys": ["FAKE_COLOCATE"]},
            {"when": {"multiple_ranks": False}, "keys": {}}
            | {"message": "fakeengine takes no engine variable for one rank, got {key}"},
        ],
        "engine.options": {"keys": {BACKEND: {"keys": {"broadcast": {"values": ["default"]}}}}},
        "content.dataset.uri": {"excludes": ["?"]},
        "state.decode_context": {"values": ["auto", "real"]},
    },
    "features": {
        "model_kind": {"values": ["dense"]},
        "power": {"values": [False]},
        "probe": {"keys": {"sidecar": {"values": [False]}}},
    },
}
ONE_RANK = contract.capability_facts(ranks=1)
TWO_RANKS = contract.capability_facts(ranks=2)


@pytest.mark.parametrize(
    ("field", "value", "facts", "refusal"),
    [
        # A list of accepted values, with the text the function writes itself.
        ("run.stop_grace_seconds", 30, None, None),
        ("run.stop_grace_seconds", 10, None, f"{BACKEND} does not accept run.stop_grace_seconds = 10: "),
        ("engine.prefix_cache", False, None, f"{BACKEND} does not accept engine.prefix_cache = false: "),
        ("power", 0, None, f"{BACKEND} does not accept power = 0: "),  # 0 is not false
        # Null only, with the backend's own text.
        ("target.model.revision", None, None, None),
        ("target.model.revision", "v2", None, REVISION_MESSAGE.format(field="target.model.revision", value="v2")),
        ("engine.graphs.decode_batch_sizes", [1, 2], None, "the accepted values are null"),
        # Two reasons to refuse one field, each a rule of the list, one of them with its own text.
        ("engine.kv_cache_dtype", "fp8", None, None),
        ("engine.kv_cache_dtype", "nvfp4", None, "fakeengine cannot store nvfp4 yet"),
        ("engine.kv_cache_dtype", "int8", None, 'the accepted values are "bf16", "fp8"'),
        # A maximum.
        ("target.layout.nodes", 1, None, None),
        ("target.layout.nodes", 2, None, "the largest accepted value is 1"),
        # Allowed only when the cell has more than one rank, and then required with its one value.
        ("engine.environment", {}, ONE_RANK, None),
        ("engine.environment", {"FAKE_COLOCATE": "1"}, ONE_RANK, "takes no engine variable for one rank, got FAKE_"),
        ("engine.environment", {"FAKE_COLOCATE": "1"}, TWO_RANKS, None),
        ("engine.environment", {}, TWO_RANKS, f'{BACKEND} requires the key "FAKE_COLOCATE" in engine.environment'),
        ("engine.environment", {"FAKE_COLOCATE": "0"}, TWO_RANKS, 'engine.environment.FAKE_COLOCATE = "0"'),
        ("engine.environment", {"FAKE_COLOCATE": "1", "X": "1"}, TWO_RANKS, 'does not accept the key "X"'),
        # Allowed keys with their allowed values, two levels down.
        ("engine.options", {}, None, None),
        ("engine.options", {BACKEND: {"broadcast": "default"}}, None, None),
        ("engine.options", {BACKEND: {"broadcast": "fast"}}, None, f'engine.options.{BACKEND}.broadcast = "fast"'),
        ("engine.options", {BACKEND: {"other": 1}}, None, f'the key "other" in engine.options.{BACKEND}'),
        ("engine.options", {"otherengine": {}}, None, 'the key "otherengine" in engine.options'),
        # Text that must not hold a piece.
        ("content.dataset.uri", "https://example.invalid/data.json", None, None),
        ("content.dataset.uri", "https://example.invalid/data.json?token=1", None, 'it contains "?"'),
        ("content.dataset.uri", None, None, None),
        # A rule outside the request, and a request field the table has no rule for.
        ("model_kind", "recurrent", None, f'{BACKEND} does not accept model_kind = "recurrent"'),
        ("workload.imbalanced", True, None, None),
        # A rule for a mapping is handed something else.
        ("probe", {"sidecar": False}, None, None),
        ("probe", None, None, f"{BACKEND} does not accept probe = null: it must be a mapping"),
        # A value that itself holds a name of the message is filled in as it is and is not read again.
        ("target.model.revision", "v{key}", None, "target.model.revision = v{key} cannot be asked for"),
        ("target.model.revision", "{field}{value}", None, "target.model.revision = {field}{value} cannot be asked"),
    ],
)
def test_capability_refusal_decides_one_field(field, value, facts, refusal):
    found = contract.capability_refusal(CAPABILITIES, field, value, facts)

    assert found is None if refusal is None else refusal in found


def test_capability_refusal_writes_one_default_text():
    assert contract.capability_refusal(CAPABILITIES, "state.decode_context", "synthetic") == (
        'fakeengine does not accept state.decode_context = "synthetic": the accepted values are "auto", "real"'
    )


# A table whose rules write their own texts: for an option of the backend with a value it does not take, for an
# option it does not take, and for a key of a mapping outside the request.
OWN_TEXTS = {
    "backend": BACKEND,
    "fields": {
        "engine.options": {
            "keys": {
                BACKEND: {
                    "keys": {"broadcast": {"values": ["default"], "message": "{field} = {value} is not taken"}},
                    "message": "{field} does not take the option {key}",
                }
            }
        }
    },
    "features": {"probe": {"keys": {"sidecar": {}}, "message": "{field} does not take the key {key} = {value}"}},
}


def _option_refusal(options):
    """The refusal of the options of the backend, which is one text for a planner's question and for a request."""
    value = {BACKEND: options}
    document = request_document()
    document["engine"]["options"] = value
    text = contract.capability_refusal(OWN_TEXTS, "engine.options", value)
    assert contract.request_refusals(OWN_TEXTS, document) == [{"field": "engine.options", "message": text}]
    return text


def test_a_long_text_value_is_cut_in_the_text_of_a_rule():
    field = f"engine.options.{BACKEND}.broadcast"
    # A text value of an engine option stands in the text of a rule as JSON text, in double quotes: whole up
    # to 200 characters of that text.
    whole = "v" * 197 + "w"
    assert _option_refusal({"broadcast": whole}) == f'{field} = "{whole}" is not taken'

    # A longer one is cut: the first 200 characters of its JSON text, then the length of that text.
    assert _option_refusal({"broadcast": whole + "x"}) == f'{field} = "{whole}x... (201 characters) is not taken'
    long = whole + "x" * 4_801
    assert _option_refusal({"broadcast": long}) == f'{field} = "{whole}x... (5001 characters) is not taken'
    # A value that is not text is cut at the same length with the same mark, as its JSON text.
    assert _option_refusal({"broadcast": [long]}) == f'{field} = ["{whole}... (5003 characters) is not taken'


def test_a_long_key_is_cut_in_the_text_of_a_rule():
    field = f"engine.options.{BACKEND}"
    whole = "k" * 199 + "l"
    assert _option_refusal({whole: 1}) == f"{field} does not take the option {whole}"

    assert _option_refusal({whole + "m": 1}) == f"{field} does not take the option {whole}... (201 characters)"
    long = whole + "m" * 4_801
    assert _option_refusal({long: 1}) == f"{field} does not take the option {whole}... (5001 characters)"


# A rule outside the request whose text asks for its value under both names: as something a caller typed, and
# as a sentence the rules wrote.
BOTH_NAMES = {
    "backend": BACKEND,
    "fields": {},
    "features": {"probe": {"values": [None], "message": "{field} is refused: {value} | {reason}"}},
}


def test_a_text_value_stands_whole_under_the_name_reason_where_the_name_value_cuts_it():
    def said(value):
        return contract.capability_refusal(BOTH_NAMES, "probe", value)

    assert said(None) is None
    # Up to 200 characters a text stands under both names as it is, without quotes.
    whole = "s" * 199 + "t"
    assert said(whole) == f"probe is refused: {whole} | {whole}"

    # A longer one is cut under {value} and stands whole under {reason}.
    assert said(whole + "u") == f"probe is refused: {whole}... (201 characters) | {whole}u"
    long = whole + "u" * 4_801
    assert said(long) == f"probe is refused: {whole}... (5001 characters) | {long}"

    # A value that is not text is shown under both names in one way: as its JSON text, cut at the same length.
    assert said(["a", 1]) == 'probe is refused: ["a", 1] | ["a", 1]'
    assert said(7) == "probe is refused: 7 | 7"
    cut = f'["{whole[:198]}... (5005 characters)'
    assert said([long]) == f"probe is refused: {cut} | {cut}"

    # A value that itself holds a name of the message is filled in as it is and is not read again.
    names = "{key} of {field}: {value} and {reason}"
    assert said(names) == f"probe is refused: {names} | {names}"


# A table whose rules refuse every text with one message of their own, in five places: as the value of an
# option of the backend, of a variable of the engine, of a field of the engine block beside those two, of a
# field of another block, and of a rule outside the request.
EVERY_TEXT_REFUSED = {"values": [None], "message": "{field} = {value} is not taken | {reason}"}
TEXT_IN_FIVE_PLACES = {
    "backend": BACKEND,
    "fields": {
        "engine.options": {"keys": {BACKEND: {"keys": {"broadcast": EVERY_TEXT_REFUSED}}}},
        "engine.environment": {"keys": {"FAKE_COLOCATE": EVERY_TEXT_REFUSED}},
        "engine.kv_cache_dtype": EVERY_TEXT_REFUSED,
        "target.model.revision": EVERY_TEXT_REFUSED,
    },
    "features": {"probe": EVERY_TEXT_REFUSED},
}
# A text of 201 characters, and the two ways in which {value} shows the text false and that text: as JSON text,
# in double quotes and cut after 200 characters of the JSON text, and as the text stands, cut after 200
# characters of its own.
LONG_TEXT = "v" * 199 + "wx"
AS_JSON_TEXT = ('"false"', f'"{"v" * 199}... (203 characters)')
AS_IT_STANDS = ("false", f"{'v' * 199}w... (201 characters)")
# Each place with the field that is asked, the value that holds a text there, the field that the message names
# and the way in which {value} shows a text there.
PLACES_OF_A_TEXT = [
    pytest.param(
        "engine.options",
        lambda text: {BACKEND: {"broadcast": text}},
        f"engine.options.{BACKEND}.broadcast",
        AS_JSON_TEXT,
        id="an option of the backend",
    ),
    pytest.param(
        "engine.environment",
        lambda text: {"FAKE_COLOCATE": text},
        "engine.environment.FAKE_COLOCATE",
        AS_IT_STANDS,
        id="a variable of the engine",
    ),
    pytest.param(
        "engine.kv_cache_dtype",
        lambda text: text,
        "engine.kv_cache_dtype",
        AS_IT_STANDS,
        id="a field of the engine block beside its options",
    ),
    pytest.param(
        "target.model.revision",
        lambda text: text,
        "target.model.revision",
        AS_IT_STANDS,
        id="a field of another block",
    ),
    pytest.param("probe", lambda text: text, "probe", AS_IT_STANDS, id="a rule outside the request"),
]


@pytest.mark.parametrize(("asked", "holding", "field", "shown"), PLACES_OF_A_TEXT)
def test_a_text_value_is_shown_as_json_text_for_an_engine_option_and_as_it_stands_in_every_other_place(
    asked, holding, field, shown
):
    def said(text):
        return contract.capability_refusal(TEXT_IN_FIVE_PLACES, asked, holding(text))

    short, cut = shown
    # {reason} holds the text as it stands, whole and without quotes, in every place.
    assert said("false") == f"{field} = {short} is not taken | false"
    assert said(LONG_TEXT) == f"{field} = {cut} is not taken | {LONG_TEXT}"


def test_a_key_that_is_not_text_is_shown_in_the_text_of_a_rule():
    # The value of a rule outside the request does not pass the request reader, so a key of it need not be
    # text. Such a key is shown the way a value that is not text is: as its JSON text.
    assert contract.capability_refusal(OWN_TEXTS, "probe", {1: 2}) == "probe does not take the key 1 = 2"
    assert contract.capability_refusal(OWN_TEXTS, "probe", {(1, "a"): []}) == (
        'probe does not take the key [1, "a"] = []'
    )
    # A key that is text stands as it is.
    assert contract.capability_refusal(OWN_TEXTS, "probe", {"other": 2}) == "probe does not take the key other = 2"

    # The text the function writes itself shows either kind of key as its JSON text.
    default = {"backend": BACKEND, "fields": {}, "features": {"probe": {"keys": {"sidecar": {}}}}}
    known = 'in probe: the accepted keys are "sidecar"'
    assert contract.capability_refusal(default, "probe", {1: 2}) == f"{BACKEND} does not accept the key 1 {known}"
    assert contract.capability_refusal(default, "probe", {"other": 2}) == (
        f'{BACKEND} does not accept the key "other" {known}'
    )


@pytest.mark.parametrize(
    ("field", "value", "facts", "message"),
    [
        ("no_such_rule", 1, None, "hold no rule named 'no_such_rule'"),
        ("engine.environment", {}, None, "depends on the fact 'multiple_ranks', which was not given"),
    ],
)
def test_capability_refusal_does_not_guess(field, value, facts, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        contract.capability_refusal(CAPABILITIES, field, value, facts)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        # With a rule: a text where a number belongs is not compared with the bound, it is not a value.
        ("target.layout.nodes", "2", 'request.target.layout.nodes: must be an integer, got "2"'),
        ("engine.prefix_cache", 1, "request.engine.prefix_cache: must be true or false, got 1"),
        ("state.decode_context", "REAL", "request.state.decode_context: must be one of"),
        ("engine.options", None, "request.engine.options: must be an object, got null"),
        ("content.dataset.uri", 7, "request.content.dataset.uri: must be text, got 7"),
        # Without a rule the reader's check is the same.
        ("target.layout.pp", True, "request.target.layout.pp: must be an integer, got true"),
        ("measurement.clock", "GPU", "request.measurement.clock: must be one of"),
        # A block is read as a block: its required fields, its unknown keys and the rule that joins fields.
        ("target.layout", {"tp": 1}, "request.target.layout.pp: is required"),
        ("measurement", {"surprise": 1}, 'request.measurement: unknown key "surprise"'),
        ("workload.points", {"source": "manifest"}, "request.workload.points.manifest: must be given"),
        (
            "workload.points",
            {"source": "manifest", "manifest": "{}", "sha256": "0" * 64},
            f"request.workload.points.sha256: is {'0' * 64}, the SHA-256 of the UTF-8 bytes of the manifest is "
            + hashlib.sha256(b"{}").hexdigest(),
        ),
        # Text without a UTF-8 form, as a value and as a key of an open part.
        ("run.label", "\udcff", "request.run.label: must be text that can be encoded as UTF-8"),
        (
            "engine.environment",
            {"FAKE_\udcff": "1"},
            "request.engine.environment: keys must be text that can be encoded as UTF-8",
        ),
    ],
)
def test_capability_refusal_reads_a_request_field_the_way_the_request_reader_does(field, value, message):
    # A value the request cannot hold is not a refusal of the backend: the planner is told what is wrong
    # with the value in the words the reader has for a request that holds it.
    with pytest.raises(ValueError, match=re.escape(message)):
        contract.capability_refusal(CAPABILITIES, field, value, ONE_RANK)

    path = field.split(".")
    document = request_document()
    for depth in range(len(path) - 1):
        _at(document, path[:depth]).setdefault(path[depth], {})
    _at(document, path[:-1])[path[-1]] = value
    with pytest.raises(ValueError, match=re.escape(message)):
        contract.request_refusals(CAPABILITIES, document)


def test_required_keys_give_one_answer_before_and_after_the_reader_fills_a_block():
    table = {"backend": BACKEND, "fields": {"content.dataset": {"required_keys": ["sha256"]}}}
    text = f'{BACKEND} requires the key "sha256" in content.dataset'

    def answers(dataset):
        document = request_document()
        document["content"] = {"dataset": dataset}
        refusals = contract.request_refusals(table, document)
        return contract.capability_refusal(table, "content.dataset", dataset), [item["message"] for item in refusals]

    # The reader fills the three keys of the record with null, so a key with null counts as missing.
    uri = "https://example.invalid/data.json"
    assert answers({"uri": uri}) == (text, [text])
    assert answers({"uri": uri, "sha256": None}) == (text, [text])
    assert answers(None) == (text, [text])
    assert answers({"uri": uri, "sha256": "0" * 64}) == (None, [])


def test_request_refusals_runs_every_field_and_gives_the_text_of_the_one_field_function():
    document = request_document(dp=2)
    document["run"]["stop_grace_seconds"] = 10
    document["target"]["model"]["revision"] = "v2"
    document["state"] = {"decode_context": "synthetic"}

    refusals = contract.request_refusals(CAPABILITIES, document)

    # In the order of the request. The cell has two ranks and declares no variable, which is the third refusal.
    assert [refusal["field"] for refusal in refusals] == [
        "run.stop_grace_seconds",
        "target.model.revision",
        "engine.environment",
        "state.decode_context",
    ]
    facts = contract.request_facts(document)
    assert facts == {
        "multiple_ranks": True,
        "multiple_nodes": False,
        "has_expert_layers": False,
        "power_window": False,
    }
    values = {"run.stop_grace_seconds": 10, "target.model.revision": "v2", "engine.environment": {}}
    values["state.decode_context"] = "synthetic"
    assert refusals == [
        {"field": field, "message": contract.capability_refusal(CAPABILITIES, field, value, facts)}
        for field, value in values.items()
    ]

    accepted = request_document(dp=2)
    accepted["engine"]["environment"] = {"FAKE_COLOCATE": "1"}
    assert contract.request_refusals(CAPABILITIES, accepted) == []
    other = contract.request_refusals(CAPABILITIES | {"backend": "otherengine"}, accepted)
    assert [refusal["field"] for refusal in other] == ["target.backend"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (drop("backend"), "capabilities.backend: is required"),
        (put("fields", "run.no_such_field", {"values": [1]}), '"run.no_such_field" is not a field of the request'),
        (put("fields", "run.label", {"pattern": "x"}), 'capabilities.fields.run.label: unknown key "pattern"'),
        (put("fields", "run.label", {"when": {"gpus": 8}}), 'capabilities.fields.run.label.when: unknown fact "gpus"'),
        # A fact is true or false; a rule that waits for another value would never apply.
        (
            put("fields", "run.label", {"when": {"multiple_ranks": "yes"}}),
            'capabilities.fields.run.label.when.multiple_ranks: must be true or false, got "yes"',
        ),
        (put("fields", "run.label", []), "capabilities.fields.run.label: must hold at least one rule"),
        (put("features", "model_kind", {"values": "dense"}), "capabilities.features.model_kind.values: must be a list"),
        # The rule of a request field belongs to "fields", where a whole request is run through it too.
        (
            put("features", "run.attempt_id", {"values": ["attempt-0001"]}),
            'capabilities.features: "run.attempt_id" is a field of the request',
        ),
    ],
)
def test_check_capabilities_refuses_a_table_that_is_not_one(change, message):
    contract.check_capabilities(CAPABILITIES)

    with pytest.raises(ValueError, match=re.escape(message)):
        contract.check_capabilities(_changed(lambda: copy.deepcopy(CAPABILITIES), change))


# -----------------------------------------------------------------------------------------------------------------
# The result
# -----------------------------------------------------------------------------------------------------------------


def _gpu_clock_result():
    document = request_document()
    document["measurement"] = {"clock": "gpu"}
    return rank_result(document, with_gpu_time=True)


def _failed_after_points():
    payload = partial_result()
    payload.update(status="failed", stop_reason=None, errors=["fakeengine:recorder_fault: the recorder stopped"])
    payload["error"] = {"reason": "fakeengine:recorder_fault", "detail": "the recorder stopped"}
    payload["error"]["engine_message"] = None
    return payload


def _failed_facts_check_after_points():
    payload = _failed_after_points()
    payload["error"]["reason"] = "resolved_facts_mismatch"
    payload["checks"][0]["verdict"] = "fail"
    return payload


def _failed_facts_check():
    payload = failed_before_build_result(reason="resolved_facts_mismatch", detail="kv_cache_dtype")
    payload["engine"] = engine_block(payload["request"])
    payload["checks"] = [{"rule": "kv_cache_dtype", "verdict": "fail", "requested": "bf16", "resolved": "float8"}]
    return payload


def _under_skip(payload):
    """The request of the result says that a point that fails is skipped, where it said nothing: a result that
    is not failed holds a skipped point under such a request only."""
    payload["request"]["measurement"] = {"on_point_failure": "skip"}
    payload["run"]["request_sha256"] = contract.request_sha256(contract.request_text(payload["request"]))


def _skip_last_point(reason, with_state=False):
    def change(payload):
        row = payload["results"].pop()
        skipped = {"point": row["point"], "reason": reason}
        if with_state:
            skipped |= {"state": row["state"], "state_method": row["state_method"], "detail": "three tries"}
        payload["skipped_points"].append(skipped)
        payload["coverage"] |= {"completed_points": 2, "skipped_points": 1}
        _under_skip(payload)

    return change


def _partial_with_a_skipped_point():
    """A run that its time budget ended after it measured its first point and skipped its second."""
    payload = partial_result()
    payload["skipped_points"].append({"point": rank_result()["results"][1]["point"], "reason": "samples_disagree"})
    payload["coverage"]["skipped_points"] = 1
    _under_skip(payload)
    return payload


def _retired_name_set(payload):
    payload["environment"]["retired_set"] = ["DYN_BENCHMARK_MODE"]
    payload["diagnostics"] = [{"kind": "retired_environment_name", "name": "DYN_BENCHMARK_MODE"}]


def _blocks_of_another_backend(payload):
    """What only another backend writes is carried: its keys are checked as shapes and not interpreted."""
    payload["engine"]["layout"]["node_rank"] = 0
    payload["protocol"]["ranks"] = {"alignment": "barrier", "release_timeout_seconds": 5}
    payload["results"][0]["point"]["partition"] = [1, 1]
    payload["results"][0]["fpms"][0]["scheduled_requests"]["num_prefill_requests"] = 1
    payload["results"][0]["fpms"][0] |= {"kv_usage": {"blocks": 300.0}, "worker_id": "cell-0001-node0"}
    payload |= {"iteration_groups": [{"group": 1}], "warmup_evidence": {"steps": 5}}


def _swap_first_rows(payload):
    payload["results"][:2] = reversed(payload["results"][:2])


def _uncached_prefill(stamp, state, method):
    """A change of the prefill point without cached tokens: its stamp (or none), its state and its method."""

    def change(payload):
        row = payload["results"][0]
        row["point"]["sample_reasons"] = ["uniform", *([stamp] if stamp else [])]
        row.update(state=state, state_method=method)

    return change


def _synthetic_decode_row(payload):
    row = payload["results"][2]
    row["point"]["sample_reasons"] = ["uniform", "kvwarm_fake_fallback"]
    row.update(state="synthetic", state_method="fabricated")


def _synthetic_prefix_row(payload):
    row = payload["results"][1]
    row["point"]["sample_reasons"] = ["uniform", "prefill_fake_prefix"]
    row.update(state="synthetic", state_method="fabricated")


def _state_by_name(kind, word, synthetic_decode_row=False):
    """A complete rank file of a request that asks for the cached state ``kind`` by name.

    The run resolved the state to that word. With ``synthetic_decode_row`` the decode row of the file is a
    synthetic one, with the stamp and the method that belong to it.
    """

    def build():
        document = request_document()
        document["state"] = {kind: word}
        payload = rank_result(document)
        payload["protocol"]["state"][kind] |= {"requested": word, "resolved": word}
        if synthetic_decode_row:
            _synthetic_decode_row(payload)
        return payload

    return build


def _no_cached_prefix_under_a_named_state():
    """A run whose one prefill point has no cached tokens, of a request that asks for a real prefix."""
    document = request_document()
    document["state"] = {"prefill_prefix": "real"}
    payload = rank_result(document, points=[prefill_point(1), decode_point(2)])
    payload["protocol"]["state"]["prefill_prefix"] |= {"requested": "real", "resolved": None, "method": None}
    return payload


def _resolved_against_the_request():
    """A prefill run of a request that asks for a real decode context, whose record says synthetic."""
    document = request_document(phases=("prefill",))
    document["state"] = {"decode_context": "real"}
    payload = rank_result(document)
    payload["protocol"]["state"]["decode_context"] |= {"requested": "real", "resolved": "synthetic"}
    return payload


def _stopped(stop_reason):
    return both(put("error", "reason", "stopped"), put("stop_reason", stop_reason))


def _time_budget_passed_after_the_build(with_protocol=False):
    """A run that its time budget ended after the engine was built and before the grid existed.

    The facts were checked on the engine block, so the result holds the rows ``FakeRules`` gives for it.
    """

    def build():
        payload = failed_before_build_result(reason="stopped")
        payload["stop_reason"] = "timeout"
        payload["engine"] = engine_block(payload["request"])
        payload["checks"] = FakeRules().fact_checks(contract.read_request(payload["request"]), payload["engine"])
        if with_protocol:
            payload["protocol"] = protocol_block(payload["request"])
        return payload

    return build


def _partial_without_a_row(with_protocol=True):
    """The file of a rank of a run that its time budget ended once the grid existed, before the first point."""

    def build(document=None, dp_rank=0):
        payload = partial_result(document, dp_rank)
        payload["results"] = []
        payload["coverage"]["completed_points"] = 0
        payload["errors"] = ["the time budget ended the run before the first of 3 points"]
        if not with_protocol:
            del payload["protocol"]
        return payload

    return build


def _skipped_decode_point_that_is_synthetic_under_a_request_for_real_state():
    """A request that asks for a real decode context, and a run that skipped its decode point as a synthetic one."""
    payload = _state_by_name("decode_context", "real", synthetic_decode_row=True)()
    _skip_last_point("samples_disagree", with_state=True)(payload)
    return payload


def _skipped_point_with_a_state_in_a_stopped_run_without_a_protocol_block():
    """A run that was stopped in its sweep with its one visited point skipped, written without the protocol block."""
    payload = _changed(_failed_after_points, _stopped("signal"))
    payload["results"] = []
    skipped = {"point": decode_point(3), "reason": "samples_disagree", "state": "real", "state_method": "seed_request"}
    payload["skipped_points"] = [skipped]
    payload["coverage"] |= {"completed_points": 0, "skipped_points": 1}
    del payload["protocol"]
    return payload


def _grid_without_a_point(payload):
    payload["grid"]["expected_points"] = 0
    payload["results"] = []
    payload["coverage"] = {"expected_points": 0, "completed_points": 0, "skipped_points": 0}


def _own_estimate_method(payload):
    record = payload["results"][2]["fpms"][0]
    # FAKE, and not one of the samples: the value of a backend's own method is not computed by the contract.
    record["wall_time"] = 0.045
    record["estimate"] |= {"method": "fakeengine:trimmed_mean", "spread": (0.06 - 0.04) / 0.045}


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(rank_result, id="complete rank file"),
        pytest.param(lambda: rank_result(request_document(phases=("decode",))), id="one phase"),
        pytest.param(lambda: node_results()[1], id="merged file of two ranks"),
        pytest.param(partial_result, id="partial"),
        # The time budget can end a run between the grid and the first point, with the protocol resolved or not.
        pytest.param(_partial_without_a_row(), id="partial with a grid and no row"),
        pytest.param(_partial_without_a_row(with_protocol=False), id="partial with a grid, no row and no protocol"),
        pytest.param(
            lambda: _changed(lambda: merged_result([partial_result(request_document(dp=2), 0)]), drop("files")),
            id="merged file of a partial run without its file list",
        ),
        pytest.param(failed_before_build_result, id="failed before the build, without engine and grid"),
        pytest.param(
            lambda: failed_before_build_result(reason="engine_refused", message="FAKE: unsupported layout"),
            id="refused by the engine",
        ),
        pytest.param(
            lambda: _changed(lambda: failed_before_build_result(reason="stopped"), put("stop_reason", "signal")),
            id="stopped",
        ),
        pytest.param(
            lambda: _changed(_failed_after_points, _stopped("signal")),
            id="stopped in the sweep, with the points measured so far",
        ),
        # A time budget that passes before the grid exists cannot be a partial result, which needs a grid.
        pytest.param(
            lambda: _changed(lambda: failed_before_build_result(reason="stopped"), put("stop_reason", "timeout")),
            id="time budget passed before the grid existed",
        ),
        # What counts is the grid: the engine and the protocol block may be there.
        pytest.param(_time_budget_passed_after_the_build(), id="time budget passed after the build, without a grid"),
        pytest.param(
            _time_budget_passed_after_the_build(with_protocol=True),
            id="time budget passed with the protocol resolved, without a grid",
        ),
        pytest.param(_failed_facts_check, id="failed facts check"),
        pytest.param(_failed_after_points, id="failed on the backend's own reason, with its prefix"),
        pytest.param(lambda: rank_result(with_gpu_time=True), id="GPU time on every sample"),
        pytest.param(_gpu_clock_result, id="GPU clock"),
        pytest.param(lambda: _changed(rank_result, _skip_last_point("samples_disagree", True)), id="skipped point"),
        pytest.param(_partial_with_a_skipped_point, id="skipped point in a partial result"),
        # The two times of a run are held to their order where both name an instant of one kind.
        pytest.param(
            lambda: _changed(rank_result, put("run", "completed_at", "2026-01-01T00:00:00+00:00")),
            id="a run that ends at the instant it starts",
        ),
        pytest.param(
            lambda: _changed(rank_result, put("run", "completed_at", "2025-12-31T23:10:00-01:00")),
            id="an end after the start under another offset",
        ),
        pytest.param(
            lambda: _changed(rank_result, put("run", "completed_at", "FAKE: no time")),
            id="an end that names no instant",
        ),
        pytest.param(
            lambda: _changed(rank_result, put("run", "completed_at", "2025-12-31T00:00:00")),
            id="an end without an offset beside a start with one",
        ),
        pytest.param(
            lambda: _changed(
                rank_result,
                both(
                    put("run", "started_at", "2026-01-01T00:00:00"),
                    put("run", "completed_at", "2026-01-01T00:00:05"),
                ),
            ),
            id="two times without an offset, the end after the start",
        ),
        pytest.param(
            lambda: _changed(rank_result, _skip_last_point("fakeengine:recorder_fault")),
            id="skipped on the backend's own reason",
        ),
        # A skipped point that carries a state is held to its stamps alone: not to the word of the request, not
        # to the record of its kind of state, and not to a protocol block.
        pytest.param(
            _skipped_decode_point_that_is_synthetic_under_a_request_for_real_state,
            id="skipped point with a synthetic state under a request that asks for real state",
        ),
        pytest.param(
            lambda: _changed(
                rank_result,
                both(
                    _skip_last_point("samples_disagree", True),
                    put("protocol", "state", "decode_context", "resolved", None),
                ),
            ),
            id="skipped point with a state whose kind of state is resolved to null",
        ),
        pytest.param(
            _skipped_point_with_a_state_in_a_stopped_run_without_a_protocol_block,
            id="skipped point with a state in a failed result with a grid and no protocol block",
        ),
        pytest.param(lambda: _changed(rank_result, _retired_name_set), id="retired name reported by name"),
        pytest.param(lambda: _changed(rank_result, _blocks_of_another_backend), id="blocks of another backend"),
        # The order of the rows is free: here the ids 2, 1, 3.
        pytest.param(lambda: _changed(rank_result, _swap_first_rows), id="rows in another order than their ids"),
        # A prefill point without cached tokens can keep the stamp of its type, and its state is then the stamp's.
        pytest.param(
            lambda: _changed(rank_result, _uncached_prefill("prefill_real_seed", "real", "seed_request")),
            id="uncached prefill with the real stamp",
        ),
        pytest.param(
            lambda: _changed(rank_result, _uncached_prefill("prefill_fake_prefix", "synthetic", "fabricated")),
            id="uncached prefill with the synthetic stamp",
        ),
        pytest.param(
            lambda: _changed(rank_result, _synthetic_decode_row),
            id="synthetic row in a run that resolved real state",
        ),
        pytest.param(
            lambda: _changed(
                rank_result,
                both(_synthetic_decode_row, put("protocol", "state", "decode_context", "resolved", "synthetic")),
            ),
            id="synthetic row in a run that resolved synthetic state",
        ),
        pytest.param(_state_by_name("decode_context", "real"), id="real state asked by name, every row real"),
        pytest.param(
            _state_by_name("decode_context", "synthetic", synthetic_decode_row=True),
            id="synthetic state asked by name, the row synthetic",
        ),
        pytest.param(
            lambda: _changed(
                _state_by_name("prefill_prefix", "real"),
                _uncached_prefill("prefill_real_seed", "real", "seed_request"),
            ),
            id="real prefix asked by name, the uncached prefill with the real stamp",
        ),
        # A point without cached state is under no word of the request, and its kind of state may be unresolved.
        pytest.param(_no_cached_prefix_under_a_named_state, id="real prefix asked by name, no point with a prefix"),
        pytest.param(lambda: _changed(rank_result, _own_estimate_method), id="estimate by the backend's own method"),
        # A failed result shows the layout the engine resolved, which is why the facts check failed.
        pytest.param(
            lambda: _changed(_failed_facts_check, put("engine", "layout", "tp", 8)),
            id="failed facts check with another layout than the request",
        ),
    ],
)
def test_validate_result_accepts(build):
    contract.validate_result(build())


def _four_expected(payload):
    payload["coverage"]["expected_points"] = payload["grid"]["expected_points"] = 4


def _two_expected(payload):
    payload["coverage"]["expected_points"] = payload["grid"]["expected_points"] = 2


def _two_step_records(payload):
    payload["results"][0]["fpms"] *= 2


def _skip_every_point(payload):
    payload["skipped_points"] = [{"point": row["point"], "reason": "samples_disagree"} for row in payload["results"]]
    payload["results"] = []
    payload["coverage"] |= {"completed_points": 0, "skipped_points": 3}
    _under_skip(payload)


def _first_point_also_skipped(payload):
    _four_expected(payload)
    point = copy.deepcopy(payload["results"][0]["point"])
    payload["skipped_points"].append({"point": point, "reason": "samples_disagree"})
    payload["coverage"]["skipped_points"] = 1
    _under_skip(payload)


def _second_retired_name_is_not_text(payload):
    _retired_name_set(payload)
    payload["diagnostics"].append({"kind": "retired_environment_name", "name": 5})


def _partial_with_every_point():
    payload = rank_result()
    payload.update(status="partial", valid=False, stop_reason="timeout", errors=["the time budget ended the run"])
    return payload


def _refused_by_the_engine(payload):
    payload["error"] |= {"reason": "engine_refused", "engine_message": "FAKE: unsupported layout"}


def _decode_point_in_a_prefill_run():
    payload = rank_result(request_document(phases=("prefill",)))
    payload["results"][1]["point"] = decode_point(2)
    return payload


def _one_level_too_deep_under_another_version(payload):
    payload["schema_version"] = 3
    payload["engine"]["native"]["deep"] = _nested_list(contract.MAX_RESULT_NESTING - 2)
    assert contract.nesting(payload) == contract.MAX_RESULT_NESTING + 1 == 66


def _merged():
    return node_results()[1]


ROW = ("results", 0)  # a prefill point without cached tokens
CACHED = ("results", 1)  # a prefill point with a real prefix
DECODE = ("results", 2)  # a decode point on a real context
FPM = ("fpms", 0)


@pytest.mark.parametrize(
    ("build", "change", "message"),
    [
        # The envelope and the status rule.
        (rank_result, put("surprise", 1), 'result: unknown key "surprise"'),
        (rank_result, drop("diagnostics"), "result.diagnostics: is required"),
        (rank_result, put("schema_version", 3), "result.schema_version: must be 4, got 3"),
        # The levels are counted before the envelope is read: a payload of 66 levels under another version.
        (rank_result, _one_level_too_deep_under_another_version, "result: is nested deeper than 65 levels"),
        (rank_result, put("artifact_type", "node"), 'result.artifact_type: must be one of "rank", "merged"'),
        (partial_result, put("valid", True), "result.valid: must be false for the status 'partial'"),
        (rank_result, put("stop_reason", "timeout"), "result.stop_reason: must be null for the status 'complete'"),
        (rank_result, put("errors", ["late"]), "result.errors: must be empty for a complete result"),
        (failed_before_build_result, put("error", None), "result.error: must be an object"),
        (failed_before_build_result, put("error", "reason", "stopped"), "result.stop_reason: the reason 'stopped'"),
        # A stop reason on a failed result says why it failed: the reason is 'stopped', for either stop reason.
        (
            failed_before_build_result,
            put("stop_reason", "timeout"),
            "result.stop_reason: the reason 'stopped' and a stop reason go together in a failed result, got the "
            "reason 'rejected' with the stop reason \"timeout\"",
        ),
        (failed_before_build_result, put("stop_reason", "signal"), "got the reason 'rejected' with the stop reason"),
        (_failed_after_points, put("stop_reason", "timeout"), "got the reason 'fakeengine:recorder_fault' with"),
        # With a grid, a time budget that passes leaves a partial result.
        (
            _failed_after_points,
            _stopped("timeout"),
            "result.stop_reason: 'timeout' belongs to a failed result only before the grid exists; with a grid the "
            "status is 'partial'",
        ),
        # The grid decides, also when no point was measured yet.
        (
            _failed_after_points,
            both(_stopped("timeout"), put("results", []), put("coverage", "completed_points", 0)),
            "result.stop_reason: 'timeout' belongs to a failed result only before the grid exists",
        ),
        # A grid without a point: the failed result with the time budget is refused for its grid, and the
        # partial one below for leaving no point unmeasured.
        (
            _failed_after_points,
            both(_stopped("timeout"), _grid_without_a_point),
            "result.stop_reason: 'timeout' belongs to a failed result only before the grid exists",
        ),
        (failed_before_build_result, put("error", "reason", "engine_refused"), "result.error.engine_message: must"),
        # A reason is a shared word or the backend's own word behind the backend's name.
        (failed_before_build_result, put("error", "reason", "recorder_fault"), "result.error.reason: must be a shared"),
        (_failed_after_points, put("error", "reason", "otherengine:recorder_fault"), "result.error.reason: must be"),
        (
            lambda: _changed(rank_result, _skip_last_point("engine_call_failed")),
            lambda payload: None,
            "result.skipped_points[0].reason: must be a shared reason",
        ),
        # The run, the producer and the echo.
        (rank_result, put("run", "cell_id", "other"), 'result.run.cell_id: is "other", the request says "cell-0001"'),
        (rank_result, put("run", "request_sha256", "abc"), "result.run.request_sha256: must be the 64"),
        (rank_result, put("producer", "backend", "otherengine"), 'result.producer.backend: is "otherengine"'),
        (rank_result, put("request", "run", "surprise", 1), 'result.request.run: unknown key "surprise"'),
        # The environment: names only for what is retired, and one form per engine variable.
        (rank_result, put("environment", "declared", {"FAKE_X": "1"}), "result.environment.declared: must equal"),
        (rank_result, put("environment", "retired_set", ["/a/path"]), "retired_set[0]: must be a retired name"),
        (rank_result, put("environment", "retired_set", ["DYN_BENCHMARK_MODE"]), "result.diagnostics: must report"),
        (
            rank_result,
            both(_retired_name_set, put("diagnostics", 0, "value", "prefill")),
            'result.diagnostics[0]: unknown key "value"',
        ),
        (rank_result, _second_retired_name_is_not_text, "result.diagnostics[1].name: must be text, got 5"),
        (
            rank_result,
            put("environment", "engine", {"FAKE_X": {"value": "1", "sha256": "0" * 64}}),
            "result.environment.engine.FAKE_X: must hold either the value or its SHA-256",
        ),
        # The facts check.
        (rank_result, put("checks", 0, "verdict", "maybe"), "result.checks[0].verdict: must be one of"),
        (rank_result, put("checks", 0, "verdict", "fail"), "result.checks: a row with the verdict 'fail'"),
        (_failed_facts_check, put("checks", []), "result.checks: must hold the row that failed"),
        # Every reason with the exit code of a rejection ends a run before its first point.
        (_failed_facts_check_after_points, lambda payload: None, "result.results: must be empty: the reason"),
        (_failed_after_points, put("error", "reason", "rejected"), "must be empty: the reason 'rejected'"),
        (_failed_after_points, _refused_by_the_engine, "must be empty: the reason 'engine_refused'"),
        (
            _failed_after_points,
            put("error", "reason", "undeclared_engine_environment"),
            "must be empty: the reason 'undeclared_engine_environment'",
        ),
        # The file list belongs to the merged file.
        (rank_result, put("files", []), "result.files: belongs to a merged file"),
        (_merged, drop("files"), "result.files: is required in the merged file of a complete run"),
        (_merged, put("files", 0, "name", "other.json"), "result.files: must list rank files of the run by name"),
        (_merged, drop("files", 1), "result.files: must list every rank file of a run on one node"),
        (_merged, put("files", 0, "bytes", 0), "result.files[0].bytes: must be at least 1"),
        # Which blocks a result must have.
        (
            rank_result,
            drop("engine"),
            "result.engine: is required; only a result that failed before the engine's facts were read may lack it",
        ),
        (rank_result, drop("protocol"), "result.protocol: is required for a result with points"),
        (partial_result, drop("grid"), "result.grid: is required"),
        (rank_result, put("engine", "kv_cache", "dtype", "fp8"), 'result.engine.kv_cache.dtype: is "fp8"'),
        (rank_result, put("grid", "excluded", 0, "reason", "too_slow"), "result.grid.excluded[0].reason: must be"),
        # The layout of a run that measured is the layout of its request.
        (rank_result, put("engine", "layout", "tp", 8), "result.engine.layout.tp: is 8, the request says 1"),
        (rank_result, put("engine", "layout", "pp", 3), "result.engine.layout.pp: is 3, the request says 1"),
        (rank_result, put("engine", "layout", "cp", 2), "result.engine.layout.cp: is 2, the request says 1"),
        (rank_result, put("engine", "layout", "moe_tp", 2), "result.engine.layout.moe_tp: is 2, the request says 1"),
        (rank_result, put("engine", "layout", "moe_ep", 4), "result.engine.layout.moe_ep: is 4, the request says 1"),
        (
            rank_result,
            both(put("engine", "layout", "dp", 4), put("engine", "layout", "dp_size", 4)),
            "result.engine.layout.dp: is 4, the request says 1",
        ),
        (
            rank_result,
            put("engine", "layout", "dp_size", 4),
            "result.engine.layout.dp_size: is 4, the number of ranks of the request is 1",
        ),
        (partial_result, put("engine", "layout", "tp", 8), "result.engine.layout.tp: is 8, the request says 1"),
        # Coverage: a complete run measures or skips every point, and a partial one leaves some.
        (rank_result, _four_expected, "a complete run measures or skips every point: 4 expected, 3 measured"),
        (rank_result, put("coverage", "completed_points", 2), "result.coverage.completed_points: is 2"),
        (rank_result, _two_expected, "result.coverage: 3 measured and 0 skipped points are more than the 2 expected"),
        (rank_result, _skip_every_point, "result.results: a complete result holds at least one measured point"),
        # Under ``stop`` a point that fails ends the run, so only a failed result holds a skipped point. A
        # request that says nothing says ``stop``.
        (
            rank_result,
            both(_skip_last_point("samples_disagree"), put("request", "measurement", "on_point_failure", "stop")),
            'result.skipped_points: must be empty in a result with the status "complete": the request says '
            'measurement.on_point_failure "stop", under which a point that fails ends the run',
        ),
        (
            _partial_with_a_skipped_point,
            drop("request", "measurement"),
            'result.skipped_points: must be empty in a result with the status "partial": the request says',
        ),
        # The end of a run is not before its start: the two times are compared as instants.
        (
            rank_result,
            put("run", "completed_at", "2026-01-01T01:59:59+02:00"),
            'result.run.completed_at: is "2026-01-01T01:59:59+02:00", before the start of the run, '
            '"2026-01-01T00:00:00+00:00"',
        ),
        # Two times that name no offset are compared as well.
        (
            rank_result,
            both(put("run", "started_at", "2026-01-01T00:00:00"), put("run", "completed_at", "2025-12-31T23:59:59")),
            'result.run.completed_at: is "2025-12-31T23:59:59", before the start of the run, "2026-01-01T00:00:00"',
        ),
        (
            rank_result,
            put("grid", "missing_phases", ["decode"]),
            "result.grid.missing_phases: must be empty in a complete result",
        ),
        (
            _partial_with_every_point,
            lambda payload: None,
            "result.coverage: a partial run leaves points unmeasured: 3 expected, 3 measured, 0 skipped",
        ),
        (
            partial_result,
            _grid_without_a_point,
            "result.coverage: a partial run leaves points unmeasured: 0 expected, 0 measured, 0 skipped",
        ),
        # The state of a row against the stamps of its point.
        (rank_result, put(*CACHED, "state", "synthetic"), "result.results[1].state: is 'synthetic', the stamps"),
        (rank_result, put(*DECODE, "point", "sample_reasons", []), "carries no stamp of a real state"),
        (rank_result, put(*ROW, "state", "synthetic"), "result.results[0].state: is 'synthetic'; 'not_applicable'"),
        (rank_result, put(*CACHED, "state_method", None), "result.results[1].state_method: must name"),
        # A prefill point without cached tokens: no state without a stamp, and the state of its stamp with one.
        (
            rank_result,
            _uncached_prefill(None, "real", "seed_request"),
            "result.results[0].state: is 'real', and the point carries no stamp of a real state",
        ),
        (
            rank_result,
            _uncached_prefill("prefill_real_seed", "not_applicable", None),
            "result.results[0].state: is 'not_applicable', the stamps of the point say 'real'",
        ),
        (
            rank_result,
            _uncached_prefill("prefill_fake_prefix", "not_applicable", None),
            "result.results[0].state: is 'not_applicable', the stamps of the point say 'synthetic'",
        ),
        (
            rank_result,
            _uncached_prefill("prefill_real_seed", "real", None),
            "result.results[0].state_method: must name how the state came to exist",
        ),
        (
            rank_result,
            _uncached_prefill(None, "not_applicable", "seed_request"),
            "result.results[0].state_method: must name how the state came to exist, and must be null for the state",
        ),
        # The state of a row against what the run resolved for the cached state of its point type.
        (
            rank_result,
            put("protocol", "state", "decode_context", "resolved", None),
            "result.results[2].state: is 'real', and protocol.state.decode_context.resolved is null",
        ),
        (
            rank_result,
            put("protocol", "state", "decode_context", "resolved", "synthetic"),
            "result.results[2].state: is 'real', and protocol.state.decode_context is resolved to 'synthetic'",
        ),
        (
            rank_result,
            put("protocol", "state", "prefill_prefix", "resolved", "synthetic"),
            "result.results[1].state: is 'real', and protocol.state.prefill_prefix is resolved to 'synthetic'",
        ),
        (
            rank_result,
            both(_synthetic_decode_row, put("protocol", "state", "decode_context", "resolved", None)),
            "result.results[2].state: is 'synthetic', and protocol.state.decode_context.resolved is null",
        ),
        # A state asked by name: rows of that state alone. Only 'auto' lets a run hold both.
        (
            _state_by_name("decode_context", "real", synthetic_decode_row=True),
            lambda payload: None,
            "result.results[2].state: is 'synthetic', the request asks for 'real' in state.decode_context",
        ),
        (
            _state_by_name("prefill_prefix", "real"),
            _synthetic_prefix_row,
            "result.results[1].state: is 'synthetic', the request asks for 'real' in state.prefill_prefix",
        ),
        (
            _state_by_name("prefill_prefix", "real"),
            _uncached_prefill("prefill_fake_prefix", "synthetic", "fabricated"),
            "result.results[0].state: is 'synthetic', the request asks for 'real' in state.prefill_prefix",
        ),
        # The record of a kind of state echoes the word of the request and is resolved to it.
        (
            _state_by_name("decode_context", "real", synthetic_decode_row=True),
            put("protocol", "state", "decode_context", "requested", "auto"),
            'result.protocol.state.decode_context.requested: is "auto", the request says "real"',
        ),
        (
            rank_result,
            put("protocol", "state", "decode_context", "requested", "real"),
            'result.protocol.state.decode_context.requested: is "real", the request says "auto"',
        ),
        (
            _resolved_against_the_request,
            lambda payload: None,
            "result.protocol.state.decode_context.resolved: is 'synthetic', the request asks for 'real'",
        ),
        (
            _state_by_name("decode_context", "synthetic", synthetic_decode_row=True),
            put("protocol", "state", "decode_context", "resolved", "real"),
            "result.protocol.state.decode_context.resolved: is 'real', the request asks for 'synthetic'",
        ),
        (
            _state_by_name("decode_context", "synthetic"),
            lambda payload: None,
            "result.results[2].state: is 'real', and protocol.state.decode_context is resolved to 'synthetic'",
        ),
        (
            _state_by_name("prefill_prefix", "synthetic"),
            lambda payload: None,
            "result.results[1].state: is 'real', and protocol.state.prefill_prefix is resolved to 'synthetic'",
        ),
        (
            rank_result,
            put(*CACHED, "point", "sample_reasons", ["prefill_real_seed", "prefill_fake_prefix"]),
            "result.results[1].point.sample_reasons: the stamps",
        ),
        (
            rank_result,
            put(*CACHED, "point", "sample_reasons", ["kvwarm_real_kv"]),
            "do not name one state of a prefill point",
        ),
        # The points.
        (_decode_point_in_a_prefill_run, lambda payload: None, 'point.point_type: must be one of "prefill", got'),
        (rank_result, put(*DECODE, "point", "total_prefill_tokens", 8), "total_prefill_tokens: must be 0 for a decode"),
        # The ids of the rows and of the skipped points: each one of 1 to the expected number, and none twice.
        (
            rank_result,
            both(put(*DECODE, "point", "benchmark_id", 9), put(*DECODE, *FPM, "counter_id", 9)),
            "result.results[2].point.benchmark_id: is 9, the points of the run are 1 to 3",
        ),
        (rank_result, put(*CACHED, "point", "benchmark_id", 1), "result.results[1].point.benchmark_id: 1 is listed"),
        (rank_result, _first_point_also_skipped, "result.skipped_points[0].point.benchmark_id: 1 is listed twice"),
        # One step record per rank, with the counters of its point.
        (rank_result, _two_step_records, "result.results[0].fpms: must hold one step record for each of [0]"),
        (rank_result, put(*ROW, *FPM, "dp_rank", 1), "must hold one step record for each of [0], got the ranks [1]"),
        (rank_result, put(*ROW, *FPM, "counter_id", 7), "result.results[0].fpms[0].counter_id: is 7"),
        (rank_result, put(*ROW, *FPM, "wall_time", 1), "fpms[0].wall_time: must be a float above zero"),
        (rank_result, put(*ROW, *FPM, "scheduled_requests", "sum_prefill_tokens", 1), "fpms[0].scheduled_requests: is"),
        # The estimate against the samples it names.
        (rank_result, put(*DECODE, *FPM, "wall_time", 0.06), "is 0.06, the method 'upper_median' gives 0.05"),
        (rank_result, put(*DECODE, *FPM, "estimate", "spread", 0.9), "fpms[0].estimate.spread: is 0.9"),
        (rank_result, put(*ROW, *FPM, "estimate", "spread", 0.0), "spread: must be null where one sample is kept"),
        (rank_result, put(*DECODE, *FPM, "estimate", "sample_indices", [4, 6]), "sample_indices: must name samples"),
        (rank_result, put(*DECODE, *FPM, "estimate", "method", "mean"), "estimate.method: must be one of"),
        # A method of a backend's own carries the name of the result's backend and is one word.
        (
            rank_result,
            both(_own_estimate_method, put(*DECODE, *FPM, "estimate", "method", "otherengine:trimmed_mean")),
            "estimate.method: must be one of",
        ),
        (
            rank_result,
            both(_own_estimate_method, put(*DECODE, *FPM, "estimate", "method", "fakeengine:trimmed mean")),
            f"or a method of the backend written as {BACKEND}:<word>",
        ),
        (rank_result, put(*DECODE, *FPM, "samples", 1, "index", 5), "fpms[0].samples[1].index: must be 1"),
        # The GPU time is on every sample of a run whose timing status is complete, and on none otherwise.
        (
            lambda: rank_result(with_gpu_time=True),
            drop(*DECODE, *FPM, "samples", 3, "gpu_time"),
            "result.results[2].fpms[0].samples[3].gpu_time: is required",
        ),
        (
            rank_result,
            put(*ROW, *FPM, "samples", 0, "gpu_time", 0.1),
            "result.results[0].fpms[0].samples[0].gpu_time: must not be there",
        ),
        (rank_result, put("protocol", "timing", "metric", "gpu_time"), "timing.metric: is 'gpu_time' on the clock"),
        (rank_result, put("protocol", "timing", "status", "later"), "result.protocol.timing.status: must be one of"),
    ],
)
def test_validate_result_refuses(build, change, message):
    payload = _changed(build, change)

    with pytest.raises(ValueError, match=re.escape(message)):
        contract.validate_result(payload)


def test_validate_result_refuses_a_request_echo_that_is_nested_deeper_than_the_limit():
    payload = _changed(rank_result, put("request", "state", _nested_list(2_000)))

    with pytest.raises(ValueError, match="^result: is nested deeper than 65 levels$"):
        contract.validate_result(payload)

    # The echo lies one level inside the result. One that is a level deeper than a request may be is within
    # the limit of the result and is refused as the request it is.
    payload["request"]["state"] = _nested_list(contract.MAX_REQUEST_NESTING)
    assert contract.nesting(payload) == contract.MAX_RESULT_NESTING + 1
    with pytest.raises(ValueError, match="^result: is nested deeper than 65 levels$"):
        contract.validate_result(payload)
    payload["request"]["state"] = _nested_list(contract.MAX_REQUEST_NESTING - 1)
    assert contract.nesting(payload) == contract.MAX_RESULT_NESTING
    with pytest.raises(ValueError, match=r"^result\.request\.state: must be an object, got "):
        contract.validate_result(payload)


def _deep_option_of_the_echo(payload, value):
    payload["request"]["engine"]["options"] = {BACKEND: {"deep": value}}


def _deep_native_key(payload, value):
    payload["engine"]["native"]["deep"] = value


def _deep_requested_value_of_a_check(payload, value):
    payload["checks"].append({"rule": "note", "verdict": "pass", "requested": value, "resolved": None})


def _deep_diagnostic(payload, value):
    payload["diagnostics"].append({"kind": "note", "deep": value})


def _deep_grid_input(payload, value):
    payload["grid"]["inputs"]["deep"] = value


def _deep_key_of_a_step_record(payload, value):
    payload["results"][0]["fpms"][0]["kv_usage"] = {"deep": value}


@pytest.mark.parametrize("rules", [None, FakeRules()], ids=["without rules", "with rules"])
@pytest.mark.parametrize(
    ("place", "around"),
    [
        # A change that puts a value into a block of a result, and how many containers lie around the value.
        pytest.param(_deep_option_of_the_echo, 5, id="request echo"),
        pytest.param(_deep_native_key, 3, id="engine.native"),
        pytest.param(_deep_requested_value_of_a_check, 3, id="checks[].requested"),
        pytest.param(_deep_diagnostic, 3, id="diagnostics[]"),
        pytest.param(_deep_grid_input, 3, id="grid.inputs"),
        pytest.param(_deep_key_of_a_step_record, 6, id="step record"),
    ],
)
def test_a_result_may_be_nested_as_deep_as_the_limit_and_is_refused_with_one_text_above_it(place, around, rules):
    limit = contract.MAX_RESULT_NESTING
    document = request_document(dp=2)

    def rank_results(levels, changed):
        ranks = [rank_result(document, rank) for rank in range(2)]
        for rank in changed:
            place(ranks[rank], _nested_list(levels - around))
            assert contract.nesting(ranks[rank]) == levels
        return ranks

    # At the limit, in every rank file and so in the merged file: one result, one rank set, one merged file.
    ranks = rank_results(limit, changed=(0, 1))
    merged = merged_result(ranks)
    assert contract.nesting(merged) == limit
    contract.validate_result(ranks[1], rules)
    contract.validate_result(merged, rules)
    contract.validate_rank_set(ranks, rules)
    contract.validate_merged(merged, ranks, rank_file_entries(ranks), rules)

    # Above it: the same text one level above and far above, for the file alone, in a rank set and beside a
    # merged file, and for a merged file that is too deep itself.
    text = "result: is nested deeper than 65 levels"
    plain_ranks, plain_merged = node_results(document)
    files = rank_file_entries(plain_ranks)
    for levels in (limit + 1, 2_000, 20_000):
        ranks = rank_results(levels, changed=(1,))
        with pytest.raises(ValueError, match=f"^{text}$"):
            contract.validate_result(ranks[1], rules)
        with pytest.raises(ValueError, match=rf"^rank results\[1\]: {text}$"):
            contract.validate_rank_set(ranks, rules)
        with pytest.raises(ValueError, match=rf"^rank results\[1\]: {text}$"):
            contract.validate_merged(plain_merged, ranks, files, rules)
        deep_merged = copy.deepcopy(plain_merged)
        place(deep_merged, _nested_list(levels - around))
        with pytest.raises(ValueError, match=f"^merged result: {text}$"):
            contract.validate_merged(deep_merged, plain_ranks, files, rules)


@pytest.mark.parametrize("levels", [66, 2_000, 20_000])
def test_validate_merged_holds_the_file_records_it_is_handed_to_the_nesting_limit(levels):
    ranks, merged = node_results()

    with pytest.raises(ValueError, match="^files: is nested deeper than 65 levels$"):
        contract.validate_merged(merged, ranks, _nested_list(levels))
    # At the limit the records are compared, and are not those of the rank files.
    with pytest.raises(ValueError, match=r"^merged result: result\.files: is \[\{"):
        contract.validate_merged(merged, ranks, _nested_list(contract.MAX_RESULT_NESTING))


@pytest.mark.parametrize("rules", [None, FakeRules()], ids=["without rules", "with rules"])
@pytest.mark.parametrize("with_protocol", [True, False], ids=["with the protocol block", "without it"])
def test_the_rank_files_of_a_partial_run_without_a_measured_point_are_one_rank_set(with_protocol, rules):
    document = request_document(dp=2)
    ranks = [_partial_without_a_row(with_protocol)(document, rank) for rank in range(2)]

    for payload in ranks:
        assert (payload["status"], payload["results"], "protocol" in payload) == ("partial", [], with_protocol)
        assert payload["grid"]["expected_points"] == 3
        contract.validate_result(payload, rules)
    contract.validate_rank_set(ranks, rules)


@pytest.mark.parametrize("with_protocol", [False, True], ids=["without the protocol block", "with it"])
def test_a_time_budget_that_passed_after_the_build_is_a_failed_result_under_the_rules_of_a_backend(with_protocol):
    payload = _time_budget_passed_after_the_build(with_protocol)()

    assert (payload["status"], payload["stop_reason"], "grid" in payload) == ("failed", "timeout", False)
    assert ("engine" in payload, "protocol" in payload) == (True, with_protocol)
    # The rows the rules give for the engine block are rows of the result, which the validator asks for.
    assert payload["checks"] == [
        {"rule": "kv_cache_dtype", "verdict": "pass", "requested": "bf16", "resolved": "bfloat16"}
    ]
    contract.validate_result(payload, FakeRules())
    payload["checks"] = []
    with pytest.raises(ValueError, match=r"^result\.checks: holds no row equal to "):
        contract.validate_result(payload, FakeRules())


def test_the_text_of_a_failure_that_was_recorded_after_the_time_budget_had_passed():
    assert contract.DETAIL_TIME_BUDGET_PASSED == "the time budget of the run had passed"

    # A producer writes it at the end of the detail of a failed result. No rule of the validator reads it.
    payload = _failed_after_points()
    payload["error"]["detail"] = f"the recorder stopped; {contract.DETAIL_TIME_BUDGET_PASSED}"
    contract.validate_result(payload, FakeRules())


def _engine_variables(entries):
    return put("environment", "engine", entries)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda payload: None, None),
        (_engine_variables({"FAKE_GRAPHS": {"value": "1"}, "FAKE_CACHE": {"sha256": "0" * 64}}), None),
        (_engine_variables({"FAKE_GRAPHS": {"sha256": "0" * 64}}), "FAKE_GRAPHS: the value is recorded as it is"),
        (_engine_variables({"FAKE_CACHE": {"value": "/private"}}), "FAKE_CACHE: the value is recorded as it is"),
        (_engine_variables({"HOME": {"sha256": "0" * 64}}), "result.environment.engine.HOME: is neither declared"),
        (put("grid", "rules", "version", 2), "result.grid.rules: is"),
        (put("checks", 0, "resolved", "float8"), "result.checks: holds no row equal to"),
        (put("engine", "kv_cache", "stored_dtype", "float8"), "result.checks: holds no row equal to"),
        (put("engine", "native", {}), "result.engine.native: header is required"),
        (put("protocol", "decode", "kept_steps", [1, 2, 3]), "result.protocol.decode: states kept_indices = [1, 2, 3]"),
        (
            put(*DECODE, *FPM, "estimate", "sample_indices", [1, 2, 3]),
            "has kept_indices = [1, 2, 3], the rules of the backend give [2, 3, 4]",
        ),
        (drop(*DECODE, *FPM, "samples", 5), "has raw_samples = 5, the rules of the backend give 6"),
        (_own_estimate_method, 'has method = "fakeengine:trimmed_mean", the rules of the backend give'),
        # The request echo of a run that measured is one the capability table of the backend accepts.
        (
            put("request", "measurement", {"gc_policy": "freeze"}),
            'result.request: fakeengine does not accept measurement.gc_policy = "freeze"',
        ),
        # The protocol block against the request and the engine block.
        (
            put("engine", "model", "has_expert_layers", True),
            "result.protocol: a model with expert layers is measured with dataset text",
        ),
        (
            both(
                put("engine", "model", "has_expert_layers", True), put("protocol", "content", "source", "dataset_text")
            ),
            None,
        ),
    ],
)
def test_validate_result_holds_the_backend_parts_to_its_rules(change, message):
    payload = _changed(rank_result, change)
    contract.validate_result(payload)  # without the rules of the backend these parts are shapes

    if message is None:
        contract.validate_result(payload, FakeRules())
    else:
        with pytest.raises(ValueError, match=re.escape(message)):
            contract.validate_result(payload, FakeRules())


def test_a_failed_result_may_answer_a_request_that_the_backend_refuses():
    document = request_document()
    document["measurement"] = {"gc_policy": "freeze"}
    refusals = contract.request_refusals(FakeRules().capabilities("1.0"), document)
    assert [refusal["field"] for refusal in refusals] == ["measurement.gc_policy"]

    # The pod answers a refused request with a failed result, which echoes that request.
    contract.validate_result(failed_before_build_result(document, detail=refusals[0]["message"]), FakeRules())
    with pytest.raises(ValueError) as refused:
        contract.validate_result(rank_result(document), FakeRules())
    assert str(refused.value) == f"result.request: {refusals[0]['message']}"


def test_the_protocol_rule_of_a_backend_is_not_asked_about_a_failed_result():
    # A failed result records what went wrong, and a run can fail on the very thing the rule holds.
    rules = FakeRules()
    with_blocks = _changed(_failed_after_points, put("engine", "model", "has_expert_layers", True))
    without_protocol = _changed(
        _failed_facts_check,
        both(put("engine", "kv_cache", "stored_dtype", "float8"), put("engine", "model", "has_expert_layers", True)),
    )

    assert rules.protocol_refusal(None, with_blocks["engine"], with_blocks["protocol"]) is not None
    contract.validate_result(with_blocks, rules)
    contract.validate_result(without_protocol, rules)
    assert contract.BackendRules().protocol_refusal(contract.read_request(request_document()), {}, {}) is None


@pytest.mark.parametrize("rules", [None, FakeRules()], ids=["without rules", "with rules"])
def test_an_estimate_method_under_the_name_of_another_backend_is_refused(rules):
    payload = _changed(rank_result, _own_estimate_method)
    payload["results"][2]["fpms"][0]["estimate"]["method"] = "otherengine:trimmed_mean"

    with pytest.raises(ValueError, match=re.escape("fpms[0].estimate.method: must be one of")):
        contract.validate_result(payload, rules)


def test_backend_rules_base_names_what_a_backend_provides():
    base = contract.BackendRules()
    request = contract.read_request(request_document())

    assert base.point_types(request) == ["prefill", "decode"]
    for call in (
        base.capabilities,
        lambda: base.fact_checks(request, {}),
        lambda: base.grid({}),
        lambda: base.engine_variable_refusal("FAKE_GRAPHS", "1", ONE_RANK),
        lambda: base.step_numbers("decode", request),
        lambda: base.validate_native({}),
    ):
        with pytest.raises(NotImplementedError):
            call()


def test_environment_record_keeps_private_values_out_of_the_result():
    document = request_document()
    document["engine"]["environment"] = {"DECLARED": "1"}
    variables = {"FAKE_GRAPHS": "1", "FAKE_CACHE": "/private/folder", "DECLARED": "1", "PATH": "/bin"}
    variables |= {"DYN_BENCH_POOL_TAG": "", "DYN_BENCH_KV_WARMUP_CACHE_DIR": "/private/cache"}

    record = contract.environment_record(variables, {"DECLARED": "1"}, ("FAKE_GRAPHS",), ("FAKE_",))

    assert record == {
        "retired_set": ["DYN_BENCH_KV_WARMUP_CACHE_DIR", "DYN_BENCH_POOL_TAG"],
        "engine": {
            "DECLARED": {"value": "1"},
            "FAKE_CACHE": {"sha256": hashlib.sha256(b"/private/folder").hexdigest()},
            "FAKE_GRAPHS": {"value": "1"},
        },
        "declared": {"DECLARED": "1"},
    }
    assert "/private" not in json.dumps(record)
    payload = rank_result(document)
    payload["environment"] = record
    payload["diagnostics"] = [contract.retired_name_diagnostic(name) for name in record["retired_set"]]
    contract.validate_result(payload, FakeRules())


def test_environment_record_takes_the_digest_of_a_value_that_is_not_utf8():
    # Python hands a variable whose bytes are not UTF-8 over with the stray byte escaped as a surrogate.
    stray = b"/cache/\xff".decode("utf-8", "surrogateescape")

    record = contract.environment_record({"FAKE_CACHE": stray, "FAKE_PLAIN": "1"}, {}, (), ("FAKE_",))

    assert record["engine"] == {
        "FAKE_CACHE": {"sha256": hashlib.sha256(b"/cache/\xff").hexdigest()},
        "FAKE_PLAIN": {"sha256": hashlib.sha256(b"1").hexdigest()},
    }
    payload = rank_result()
    payload["environment"] = record
    contract.validate_result(payload, FakeRules())


def test_a_result_may_record_text_of_the_pod_that_is_not_utf8():
    # The value of a variable in clear, an argument of the engine and the engine's own message are records of
    # what the pod held. The same text in the request echo is refused, as it is in a request.
    stray = b"1\xff".decode("utf-8", "surrogateescape")
    payload = rank_result()
    payload["environment"] = contract.environment_record({"FAKE_GRAPHS": stray}, {}, ("FAKE_GRAPHS",), ("FAKE_",))
    payload["engine"]["argv"] = [*payload["engine"]["argv"], stray]
    contract.validate_result(payload, FakeRules())
    assert json.loads(json.dumps(payload)) == payload

    failed = failed_before_build_result(reason="engine_refused", message=stray)
    contract.validate_result(failed, FakeRules())

    payload["request"]["run"]["label"] = stray
    with pytest.raises(ValueError, match="^result.request.run.label: must be text that can be encoded as UTF-8"):
        contract.validate_result(payload, FakeRules())


def test_validate_merged_binds_the_merged_file_to_its_rank_files():
    ranks, merged = node_results()

    contract.validate_rank_set(ranks)
    contract.validate_merged(merged, ranks, rank_file_entries(ranks))


def test_validate_merged_of_a_partial_run_reads_the_file_list_when_the_merged_file_holds_it():
    document = request_document(dp=2)
    ranks = [partial_result(document, rank) for rank in range(2)]
    merged = merged_result(ranks)
    files = rank_file_entries(ranks)

    contract.validate_merged(merged, ranks, files)
    with pytest.raises(ValueError, match=re.escape("merged result: result.files: is")):
        contract.validate_merged(merged, ranks, [files[0], contract.file_entry(files[1]["name"], b"other bytes")])

    # Without the list the merged file is bound by what the run shares and by the step records.
    del merged["files"]
    contract.validate_merged(merged, ranks, files)
    merged["results"][0]["fpms"][1]["samples"][0]["start"] = 0.5
    with pytest.raises(ValueError, match="are not the step records of the rank files"):
        contract.validate_merged(merged, ranks, files)

    # The merged file of a complete run always holds the list.
    complete_ranks, complete = node_results()
    del complete["files"]
    with pytest.raises(ValueError, match="merged result: result.files: is required in the merged file of a complete"):
        contract.validate_merged(complete, complete_ranks, rank_file_entries(complete_ranks))


def _other_time_in_the_merged_file(ranks, merged, files):
    record = merged["results"][0]["fpms"][1]
    record["wall_time"] = record["samples"][0]["wall_time"] = 0.5


def _other_run(ranks, merged, files):
    ranks[1]["run"]["run_id"] = "run-0002"


def _other_bytes(ranks, merged, files):
    files[1] = contract.file_entry(files[1]["name"], b"other bytes")


def _failed_ranks(ranks, merged, files):
    ranks[:] = [failed_before_build_result(ranks[0]["request"]) for _ in ranks]


def _one_failed_rank(ranks, merged, files):
    ranks[1] = failed_before_build_result(ranks[0]["request"])


def _other_request(ranks, merged, files):
    ranks[1]["request"]["run"]["label"] = "another label"


def _other_state_record(ranks, merged, files):
    ranks[1]["protocol"]["state"]["decode_context"]["method"] = "another method"


def _other_content(ranks, merged, files):
    ranks[1]["protocol"]["content"] |= {"source": "dataset_text", "dataset": {"sha256": "0" * 64}}


def _other_content_in_the_merged_file(ranks, merged, files):
    merged["protocol"]["content"]["token_range"] = [0, 10]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_other_run, "rank results[1]: differs from the first rank result in its run"),
        (_other_request, "rank results[1]: differs from the first rank result in its request"),
        (_other_state_record, "rank results[1]: differs from the first rank result in its protocol.state"),
        (_other_content, "rank results[1]: differs from the first rank result in its protocol.content"),
        (
            _one_failed_rank,
            "rank results[1]: has the status 'failed' and the first rank result the status 'complete': the rank "
            "files of one run are all failed or none of them is",
        ),
        (lambda ranks, merged, files: ranks.reverse(), "must be given in ascending rank order without a gap"),
        (lambda ranks, merged, files: ranks.__setitem__(1, merged), "rank results[1]: result.artifact_type"),
        (_other_time_in_the_merged_file, "result.results[0].fpms: are not the step records of the rank files"),
        (_other_content_in_the_merged_file, "merged result: differs from the rank results in its protocol.content"),
        (_other_bytes, "merged result: result.files: is"),
        (_failed_ranks, "merged result: a failed run has no merged file"),
    ],
)
def test_validate_merged_refuses_files_that_do_not_belong_together(change, message):
    ranks, merged = node_results()
    files = rank_file_entries(ranks)
    change(ranks, merged, files)

    with pytest.raises(ValueError, match=re.escape(message)):
        contract.validate_merged(merged, ranks, files)


# -----------------------------------------------------------------------------------------------------------------
# Vocabularies, exit codes, names
# -----------------------------------------------------------------------------------------------------------------


def test_names_versions_and_vocabularies():
    assert (contract.REQUEST_SCHEMA, contract.REQUEST_SCHEMA_VERSION) == ("aisim.selfbench.request", 1)
    assert (contract.RESULT_SCHEMA, contract.RESULT_SCHEMA_VERSION) == ("aisim.selfbench.result", 4)
    assert contract.ARTIFACT_TYPES == ("rank", "merged")
    assert contract.STATUSES == ("complete", "partial", "failed")
    assert contract.STOP_REASONS == ("timeout", "signal")
    assert contract.POINT_FAILURE_REASONS == (
        "measured_batch_size_mismatch",
        "measured_prefill_tokens_mismatch",
        "measured_kv_read_mismatch",
        "measured_decode_context_mismatch",
        "no_step_record_before_deadline",
        "cached_state_validation_failed",
        "cached_state_unavailable",
        "samples_disagree",
    )
    assert contract.RUN_FAILURE_REASONS == (
        "rejected",
        "resolved_facts_mismatch",
        "undeclared_engine_environment",
        "engine_refused",
        "engine_call_failed",
        "dataset_unavailable",
        "dataset_digest_mismatch",
        "dataset_empty",
        "tokenizer_unavailable",
        "content_too_shallow",
        "stopped",
        "internal_error",
    )
    assert contract.GRID_EXCLUSION_REASONS == (
        "above_engine_limit",
        "state_preparation_unavailable",
        "not_supported_by_engine",
    )
    assert contract.TIMING_STATUSES == ("complete", "unavailable", "invalid")
    assert contract.CHECK_VERDICTS == ("pass", "adjusted", "fail")
    assert contract.CONTENT_SOURCES == ("auto", "seeded_token_ids", "dataset_text")
    assert contract.POINT_STATES == ("real", "synthetic", "not_applicable")
    # The stamps of a point's cached state are the artifact module's.
    assert set(contract.STATE_STAMPS) == artifact.REGIME_STAMPS
    assert contract.REAL_STATE_STAMPS == {
        "prefill": artifact.STAMP_PREFILL_REAL_SEED,
        "decode": artifact.STAMP_DECODE_REAL_KV,
    }


@pytest.mark.parametrize(
    ("status", "reason", "code"),
    [
        ("complete", None, 0),
        ("partial", None, 66),
        ("failed", "rejected", 64),
        ("failed", "resolved_facts_mismatch", 64),
        ("failed", "undeclared_engine_environment", 64),
        ("failed", "engine_refused", 64),
        ("failed", "engine_call_failed", 65),
        ("failed", "dataset_unavailable", 65),
        ("failed", "dataset_digest_mismatch", 65),
        ("failed", "dataset_empty", 65),
        ("failed", "tokenizer_unavailable", 65),
        ("failed", "content_too_shallow", 65),
        ("failed", "stopped", 65),
        ("failed", "internal_error", 70),
        ("failed", "samples_disagree", 65),  # a point reason
        ("failed", "fakeengine:recorder_fault", 65),  # a backend's own reason
    ],
)
def test_exit_code_of_every_outcome(status, reason, code):
    assert contract.exit_code(status, reason) == code
    assert set(contract.RUN_REASON_EXIT_CODES) == set(contract.RUN_FAILURE_REASONS)


@pytest.mark.parametrize(
    "output_path",
    [
        "/results/benchmark.json",
        "run.v1/metrics.final.json",
        "plain-noext",
        "sub/../benchmark.json",
        "nested//name.json",
    ],
)
def test_result_names_are_the_artifact_module_names(output_path):
    names = contract.result_paths(output_path, 3)
    assert names["rank_paths"] == [core_artifact.rank_output_path(output_path, rank) for rank in range(3)]
    assert names["merged_path"] == core_artifact.merged_output_path(output_path)

    # The files of another node's ranks: the merged file is named after the first rank file of the node.
    shard = contract.result_paths(output_path, 2, first_rank=2)
    assert shard["rank_paths"] == [core_artifact.rank_output_path(output_path, rank) for rank in (2, 3)]
    assert shard["merged_path"] == core_artifact.merged_output_path(shard["rank_paths"][0])

    dump = Path(contract.resolved_arguments_path(output_path))
    assert dump.parent == Path(output_path).parent
    assert dump.name == FPM_RESOLVED_CONFIG_TEMPLATE.format(node_rank=0)


def test_result_names_of_the_default_output_path():
    assert contract.result_paths(contract.DEFAULT_OUTPUT_PATH, 2) == {
        "rank_paths": ["/results/benchmark.json", "/results/benchmark_dp1.json"],
        "merged_path": "/results/benchmark_merged.json",
    }
    assert contract.resolved_arguments_path(contract.DEFAULT_OUTPUT_PATH) == "/results/resolved-config-node0.json"
    assert contract.file_entry("/results/benchmark_dp1.json", b"{}") == {
        "name": "benchmark_dp1.json",
        "sha256": hashlib.sha256(b"{}").hexdigest(),
        "bytes": 2,
    }


@pytest.mark.parametrize("output_path", ["", "/results/", "/", None])
def test_result_names_refuse_a_path_without_a_file_name(output_path):
    with pytest.raises(ValueError, match="output_path: must name a file"):
        contract.result_paths(output_path, 1)
    with pytest.raises((ValueError, TypeError)):
        core_artifact.rank_output_path(output_path, 0)


def test_retired_names():
    names = contract.RETIRED_ENV_NAMES
    assert len(names) == len(set(names)) == 37
    assert all(name.startswith("DYN_") for name in names)
    # Every variable the launcher's file names is retired, and so are five names it does not read.
    launcher = (RUNTIME / "sglbench_launcher.py").read_text(encoding="utf-8")
    assert set(re.findall(r"DYN_[A-Z0-9]+(?:_[A-Z0-9]+)+", launcher)) <= set(names)
    assert {
        "DYN_BENCHMARK_POWER_WINDOW_S",
        "DYN_FPM_GC_POLICY",
        "DYN_FPM_GC_FREEZE_INTERVAL_S",
        "DYN_FORWARDPASS_METRIC_PORT",
        "DYN_BENCHMARK_TIMING_SOURCE",
    } <= set(names)

    # A name set to the empty string is set. The answer is sorted and holds names, never values.
    variables = {"PATH": "/bin", "DYN_FPM_WORKER_ID": "", "DYN_BENCHMARK_MODE": "prefill", "DYN_OTHER": "1"}
    assert contract.retired_names_set(variables) == ["DYN_BENCHMARK_MODE", "DYN_FPM_WORKER_ID"]
    assert contract.retired_names_set({}) == []


# -----------------------------------------------------------------------------------------------------------------
# The result check of the gate
# -----------------------------------------------------------------------------------------------------------------

ACCEPTED, RANK_PENDING, MERGED_PENDING, INVALID = 0, 10, 11, 20


def _check_results(rank_paths, mode="agg", start_rank=0, versions="4"):
    command = [sys.executable, str(RUNTIME / "selfbench_contract.py"), "check-results", str(start_rank), mode, versions]
    return subprocess.run([*command, *map(str, rank_paths)], capture_output=True, text=True, check=False, timeout=60)


def _rewrite(path, change):
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_bytes(result_bytes(payload))


def test_check_results_accepts_the_files_of_a_complete_node(tmp_path):
    rank_paths, _ = write_result_files(tmp_path)

    done = _check_results(rank_paths)

    assert (done.returncode, done.stdout, done.stderr) == (ACCEPTED, "", "")
    assert (contract.CHECK_ACCEPTED, contract.CHECK_RANK_PENDING) == (ACCEPTED, RANK_PENDING)
    assert (contract.CHECK_MERGED_PENDING, contract.CHECK_INVALID) == (MERGED_PENDING, INVALID)


@pytest.mark.parametrize("state", ["missing", "empty", "cut off"])
@pytest.mark.parametrize(("which", "status"), [("rank", RANK_PENDING), ("merged", MERGED_PENDING)])
def test_check_results_waits_for_a_file_that_is_not_written_yet(tmp_path, which, status, state):
    rank_paths, merged_path = write_result_files(tmp_path)
    path = rank_paths[1] if which == "rank" else merged_path
    if state == "missing":
        path.unlink()
    else:
        path.write_bytes(b"" if state == "empty" else path.read_bytes()[:200])

    done = _check_results(rank_paths)

    assert (done.returncode, done.stdout, done.stderr) == (status, "", "")


def _partial(rank_paths, merged_path):
    payload = partial_result(json.loads(rank_paths[0].read_text(encoding="utf-8"))["request"])
    rank_paths[0].write_bytes(result_bytes(payload))


def _symlink(rank_paths, merged_path):
    target = rank_paths[1].with_name("elsewhere.json")
    rank_paths[1].rename(target)
    rank_paths[1].symlink_to(target)


def _merged_is_a_rank_file(rank_paths, merged_path):
    merged_path.write_bytes(rank_paths[0].read_bytes())


def _failed(rank_paths, merged_path):
    request = json.loads(rank_paths[0].read_text(encoding="utf-8"))["request"]
    rank_paths[0].write_bytes(result_bytes(failed_before_build_result(request)))


def _retype(old, new):
    """A change of the text of the first rank file: ``old``, which the file holds once, becomes ``new``."""

    def change(rank_paths, merged_path):
        text = rank_paths[0].read_text(encoding="utf-8")
        assert text.count(old) == 1
        rank_paths[0].write_text(text.replace(old, new), encoding="utf-8")

    return change


ELAPSED = '"elapsed_seconds": 600.0'
NATIVE = '"native": {"header": {"version": 1}}'
ENVELOPE = '"valid": true, "stop_reason": null, "error": null, "errors": []'
ENVELOPE_NOT_VALID_AND_DEEP = ENVELOPE.replace("true", "false").replace("[]", "[" * 100 + "]" * 100)


def _nested(depth):
    return _retype(NATIVE, '"native": {"header": ' + "[" * depth + "]" * depth + "}")


@pytest.mark.parametrize(
    ("change", "arguments", "file", "message"),
    [
        (_partial, {}, 0, "schema_version=4 status='partial' valid=False errors=['the time budget ended"),
        (_failed, {}, 0, "schema_version=4 status='failed' valid=False errors=['rejected: the request was refused']"),
        (_symlink, {}, 1, "result must not be a symlink"),
        (lambda ranks, merged: ranks[0].write_text("[]"), {}, 0, "top-level JSON must be an object, got list"),
        (lambda ranks, merged: ranks[0].write_bytes(b"\xff\xfe"), {}, 0, "result is not UTF-8 text"),
        # A file that is whole and is not JSON data is refused; only a file that is cut off is waited for.
        (_retype(ELAPSED, '"elapsed_seconds": NaN'), {}, 0, "NaN is not a JSON value"),
        (_retype(ELAPSED, '"elapsed_seconds": 1e400'), {}, 0, 'the number "1e400" is outside the range of a float'),
        (_retype(ELAPSED, f"{ELAPSED}, {ELAPSED}"), {}, 0, "the key 'elapsed_seconds' is given twice in one object"),
        # A file the parser follows is held to the nesting limit of a result as it is read.
        (_nested(63), {}, 0, "result: is nested deeper than 65 levels"),
        (_nested(2_000), {}, 0, "result: is nested deeper than 65 levels"),
        (_nested(100_000), {}, 0, "the text is nested too deeply"),
        # The limit comes before the envelope is quoted: a file that is not valid and is too deep.
        (_retype(ENVELOPE, ENVELOPE_NOT_VALID_AND_DEEP), {}, 0, "result: is nested deeper than 65 levels"),
        (lambda ranks, merged: _rewrite(ranks[1], put("surprise", 1)), {}, 1, 'result: unknown key "surprise"'),
        # A skipped point that the contract takes, under a request that says so in every file of the run.
        (
            lambda ranks, merged: (
                _rewrite(ranks[1], _under_skip),
                _rewrite(ranks[0], _skip_last_point("samples_disagree")),
            ),
            {},
            0,
            "invalid coverage {'expected_points': 3, 'completed_points': 2, 'skipped_points': 1}",
        ),
        # A request that leaves the output path out names the default path, where this file is not.
        (
            lambda ranks, merged: _rewrite(ranks[0], drop("request", "run", "output_path")),
            {},
            0,
            "the request names '/results/benchmark.json' as the file of rank 0",
        ),
        (lambda ranks, merged: None, {"mode": "prefill"}, 0, "benchmark mode 'agg' != 'prefill'"),
        (lambda ranks, merged: None, {"start_rank": 1}, 0, "FPM dp_ranks [0] != [1]"),
        (lambda ranks, merged: _rewrite(ranks[1], put("run", "run_id", "run-0002")), {}, 1, "do not agree"),
        (_merged_is_a_rank_file, {}, "merged", "merged result is not complete and valid with the expected schema"),
        (lambda ranks, merged: _rewrite(merged, put("files", 1, "sha256", "0" * 64)), {}, "merged", "result.files: is"),
        (lambda ranks, merged: _rewrite(merged, put("results", 0, "state", "real")), {}, "merged", "results[0].state"),
    ],
)
def test_check_results_refuses_a_file_and_says_why(tmp_path, change, arguments, file, message):
    rank_paths, merged_path = write_result_files(tmp_path)
    change(rank_paths, merged_path)

    done = _check_results(rank_paths, **arguments)

    path = merged_path if file == "merged" else rank_paths[file]
    assert (done.returncode, done.stdout) == (INVALID, "")
    assert done.stderr.startswith(f"Invalid FPM benchmark result {path}: ")
    assert message in done.stderr and done.stderr.count("\n") == 1


def test_check_results_accepts_files_that_are_nested_as_deep_as_the_limit(tmp_path):
    document = request_document(output_path=str(tmp_path / "benchmark.json"), dp=2)
    ranks = [rank_result(document, rank) for rank in range(2)]
    for payload in ranks:
        payload["engine"]["native"]["deep"] = _nested_list(contract.MAX_RESULT_NESTING - 3)
        assert contract.nesting(payload) == contract.MAX_RESULT_NESTING
    paths = contract.result_paths(document["run"]["output_path"], 2)
    for path, payload in zip(paths["rank_paths"], ranks, strict=True):
        Path(path).write_bytes(result_bytes(payload))
    Path(paths["merged_path"]).write_bytes(result_bytes(merged_result(ranks)))

    done = _check_results(paths["rank_paths"])

    assert (done.returncode, done.stdout, done.stderr) == (ACCEPTED, "", "")


def test_check_results_refuses_files_that_are_not_where_their_request_names_them(tmp_path):
    rank_paths, merged_path = write_result_files(tmp_path)
    moved = tmp_path / "moved"
    moved.mkdir()
    for path in (*rank_paths, merged_path):
        path.rename(moved / path.name)

    done = _check_results([moved / path.name for path in rank_paths])

    assert done.returncode == INVALID
    assert f"the request names {str(rank_paths[0])!r} as the file of rank 0" in done.stderr


def test_check_results_reports_a_rank_file_that_differs_against_its_own_path(tmp_path):
    rank_paths, _ = write_result_files(tmp_path, dp=3)
    _rewrite(rank_paths[1], put("run", "run_id", "run-0002"))

    done = _check_results(rank_paths)

    # The middle one of three rank files differs, and it is the one that is named.
    assert (done.returncode, done.stdout) == (INVALID, "")
    assert done.stderr == (
        f"Invalid FPM benchmark result {rank_paths[1]}: local rank results do not agree: rank results[1]: "
        "differs from the first rank result in its run\n"
    )


def test_check_results_accepts_the_files_of_a_later_node(tmp_path):
    # A cell of four ranks on two nodes: the second node holds the ranks 2 and 3, and its merged file is named
    # after its first rank file.
    document = request_document(output_path=str(tmp_path / "benchmark.json"), dp=4)
    document["target"]["layout"]["nodes"] = 2
    ranks = [rank_result(document, rank) for rank in (2, 3)]
    paths = contract.result_paths(document["run"]["output_path"], 2, first_rank=2)
    for path, payload in zip(paths["rank_paths"], ranks, strict=True):
        Path(path).write_bytes(result_bytes(payload))
    Path(paths["merged_path"]).write_bytes(result_bytes(merged_result(ranks)))
    assert [Path(path).name for path in paths["rank_paths"]] == ["benchmark_dp2.json", "benchmark_dp3.json"]
    assert Path(paths["merged_path"]).name == "benchmark_dp2_merged.json"

    done = _check_results(paths["rank_paths"], start_rank=2)

    assert (done.returncode, done.stdout, done.stderr) == (ACCEPTED, "", "")
    assert _check_results(paths["rank_paths"], start_rank=0).returncode == INVALID


@pytest.mark.parametrize("versions", ["2", "2,4", "four"])
def test_check_results_reads_version_4_alone(tmp_path, versions):
    rank_paths, _ = write_result_files(tmp_path)

    done = _check_results(rank_paths, versions=versions)

    # Not one of the gate's four statuses: the gate reports a broken checker and fails the pod.
    assert done.returncode == 2 and done.stdout == ""


# -----------------------------------------------------------------------------------------------------------------
# The module alone
# -----------------------------------------------------------------------------------------------------------------

_IMPORT_ALONE = """
import sys
before = set(sys.modules)
sys.path.insert(0, {path!r})
assert {runtime!r} not in sys.path or {flat}
import {module} as contract
assert contract.RESULT_SCHEMA_VERSION == 4
loaded = sorted(set(sys.modules) - before)
print("\\n".join(name for name in loaded if name.partition(".")[0] not in sys.stdlib_module_names))
"""


@pytest.mark.parametrize(
    ("path", "module"),
    [(RUNTIME, "selfbench_contract"), (AISIM_ROOT, "collector.fpm_forward.runtime.selfbench_contract")],
    ids=["flat, as in the pod", "package module, as on the host"],
)
def test_the_module_imports_alone_with_the_standard_library(path, module):
    flat = path == RUNTIME
    code = _IMPORT_ALONE.format(path=str(path), runtime=str(RUNTIME), flat=flat, module=module)

    # -I and -S: no site-packages, no user folder and no variable of this process reach the interpreter.
    command = [sys.executable, "-I", "-S", "-B", "-c", code]
    done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)

    assert done.returncode == 0, done.stderr
    outside = done.stdout.split()
    if flat:
        assert outside == [module]
    else:
        # The parent packages load with it; nothing else of this folder does, and nothing outside the package.
        assert module in outside
        assert all(name == "collector" or name.startswith("collector.") for name in outside)
        assert [name for name in outside if name.startswith("collector.fpm_forward.runtime.")] == [module]


def test_two_copies_of_the_module_work_on_each_others_data():
    # A process that imports the module flat and as a package module holds it twice.
    spec = importlib.util.spec_from_file_location("selfbench_contract_flat_copy", RUNTIME / "selfbench_contract.py")
    flat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flat)
    assert flat.BackendRules is not contract.BackendRules

    # Data crosses between the copies, a rules object of one copy serves the other, and a refusal of either
    # is the same ValueError.
    ranks, merged = node_results()
    flat.validate_merged(merged, ranks, rank_file_entries(ranks), FakeRules())
    assert flat.read_request(request_document()) == contract.read_request(request_document())
    with pytest.raises(ValueError, match="result.grid.rules"):
        flat.validate_result(_changed(rank_result, put("grid", "rules", "version", 2)), FakeRules())
