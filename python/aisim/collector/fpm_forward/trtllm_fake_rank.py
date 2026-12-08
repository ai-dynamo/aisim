# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whole-step FPM tables from TRT-LLM fake-rank sessions: rank 0 of a k-GPU layout, measured on one GPU.

A session (``runtime/trtllm_fake_rank_session.py``, run in a TRT-LLM image) logs TRT-LLM's ``print_iter_log``
lines between ``[bench]`` workload markers. This module turns one or more session logs of the same layout and
engine settings into the ``aic_fpm_forward_perf`` schema-7 pair that AISim's FPM loader reads
(``crates/core/src/perfmodel/perf_database/fpm_forward.rs``):

    python -m collector.fpm_forward.trtllm_fake_rank parse --log session.log --out steps.jsonl
    python -m collector.fpm_forward.trtllm_fake_rank build --log session.log ... --out DIR

What a row is
    One executor loop's device time: ``prev_device_step_time`` of the next loop (TRT-LLM reports each loop's
    device time one loop later; the pairing is checked by ``loop_sequence``). Rows are rank 0's per-rank
    iteration totals (``iteration_totals_balanced_v1``), at the coordinates of its own scheduled batch:

    - prefill: ``batch_size`` = context requests, ``total_prefill_tokens`` = context tokens,
      ``total_kv_read_tokens`` = tokens of those requests already in the cache. TRT-LLM logs only the step's
      total cached tokens, so the prefix of each chunk is rebuilt per workload instance from the known prompt
      lengths in first-come order (``reconstruct``); an instance whose chunks do not close exactly gives no
      prefill rows.
    - decode: ``batch_size`` = requests (generation tokens / (draft tokens + 1)), ``total_kv_read_tokens`` =
      cached tokens. TRT-LLM logs the states of the CUDA-graph batch, padding included.
    - mixed steps (prefill and decode in one loop) are extracted into ``rows.jsonl`` but not written to the table:
      the loader on this revision reads prefill and decode rows only.

    Per coordinate the row keeps one real sample, the upper median (``measurement_reduction`` and
    ``source_sample_count`` say so), after dropping warm-up, unmarked and idle loops, the first decode steps of
    each workload instance, loops whose device time includes waiting for a request, and outliers.

What a row is not
    Every collective of the layout was a local stand-in, so ``latency_ms`` excludes collective time, the wait for
    the slowest rank and any imbalance between ranks: every rank was a copy of rank 0. The sidecar's
    ``fake_rank`` block records this, the layout, the stub registry and each session's stub audit. A consumer
    that needs collective time adds it separately.

Refusals
    A session whose TRT-LLM build was not verified, that did not finish, whose audit shows no stubbed collective
    (a multi-rank layout run outside the shim) or a refused one, or that used speculative decoding: this
    revision's loader admits speculative-round rows only for vLLM, so a TRT-LLM speculative table would be
    mislabeled. ``--rows-only`` still extracts the rows of such a session for inspection, without a table.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .database import SINGLE_SAMPLE_MEASUREMENT_POLICY
from .runtime import trtllm_fake_rank_collectives as collectives
from .runtime.trtllm_fake_rank_layout import FakeRankLayout

METHOD = "trtllm_fake_rank_v1"
BACKEND = "trtllm"
SCHEMA_NAME = "aic_fpm_forward_perf"
SCHEMA_VERSION = 7
COORDINATE_SYSTEM = "iteration_totals_balanced_v1"
PARTITION_POLICY = "balanced_v1"
PARQUET_NAME = "fpm_forward_perf.parquet"
METADATA_NAME = "fpm_forward_perf.metadata.json"

ITER = re.compile(
    r"\[metrics\](?:\[RANK \d+\])? iter = (\d+), .*?num_scheduled_requests = (\d+), adp_dummy_ctx_tokens = (\d+), "
    r"adp_dummy_gen_tokens = (\d+), kv_cache_util = ([^,]+), .*?host_step_time = ([0-9.]+)ms, "
    r"prev_device_step_time = (N/A|[0-9.]+ms), timestamp = ([^,]+), states = (\{.*?\}), "
    r"num_active = (\d+), num_fetched = (\d+), num_dummy = (\d+), num_unscheduled = (\d+), "
    r"loop_sequence = (\d+)"
)
MARKER = re.compile(r"^\[bench\] (\{.*\})\s*$")

# Eager steps (prefill, mixed) are judged against the samples whose target rows (prefill tokens + decode requests
# x (draft tokens + 1)) are within this factor of their own; a band with fewer samples widens upward.
EAGER_BAND = 1.25
EAGER_MIN_NEIGHBOURS = 8


class FakeRankBuildError(ValueError):
    """The sessions cannot give a table AISim may load."""


# ----------------------------------------------------------------------------------------------- parsing


@dataclass
class ParsedSession:
    """One session log: its step records and its markers."""

    steps: list[dict[str, Any]]
    engine_start: dict[str, Any] | None
    engine_up: dict[str, Any] | None
    done: dict[str, Any] | None
    errors: list[dict[str, Any]]
    log_sha256: str


def parse_log(lines: Iterable[str], *, session: int = 0, log_sha256: str = "") -> ParsedSession:
    """Step records in log order, each with the last workload ``begin`` marker (``wl``, ``begin_index``), the last
    ``inject`` marker since it (``inj``), ``warmup`` (before ``engine_up``) and ``dev_ms_next``: the device time
    the next loop reports for this one, when the next loop is this one's successor."""
    steps: list[dict[str, Any]] = []
    markers: dict[str, dict[str, Any] | None] = {"engine_start": None, "engine_up": None, "done": None}
    errors: list[dict[str, Any]] = []
    workload: dict[str, Any] | None = None
    inject: dict[str, Any] | None = None
    inject_index = begin_index = -1
    engine_up = False
    for line in lines:
        marker = MARKER.match(line)
        if marker:
            event = json.loads(marker.group(1))
            phase = event.get("phase")
            fields = {k: v for k, v in event.items() if k not in ("phase", "t")}
            if phase in markers:
                markers[phase] = event
                engine_up = engine_up or phase == "engine_up"
            elif phase == "begin":
                workload, inject, inject_index = fields, None, -1
                begin_index += 1
            elif phase == "inject":
                inject_index += 1
                inject = {**fields, "inj_index": inject_index}
            elif phase in ("error", "inject_error"):
                errors.append(event)
            continue
        match = ITER.search(line)
        if not match:
            continue
        g = match.groups()
        steps.append(
            {
                "session": session,
                "seq": len(steps),
                "iter": int(g[0]),
                "num_scheduled": int(g[1]),
                "adp_dummy_ctx_tokens": int(g[2]),
                "adp_dummy_gen_tokens": int(g[3]),
                "kv_util": None if g[4] == "N/A" else float(g[4]),
                "host_ms": float(g[5]),
                "prev_dev_ms": None if g[6] == "N/A" else float(g[6][:-2]),
                "ts": g[7],
                "states": ast.literal_eval(g[8]),
                "num_active": int(g[9]),
                "num_fetched": int(g[10]),
                "num_dummy": int(g[11]),
                "num_unscheduled": int(g[12]),
                "loop_sequence": int(g[13]),
                "wl": workload,
                "begin_index": begin_index if workload is not None else None,
                "inj": inject,
                "warmup": not engine_up,
            }
        )
    for this, after in itertools.pairwise(steps):
        this["dev_ms_next"] = after["prev_dev_ms"] if after["loop_sequence"] == this["loop_sequence"] + 1 else None
    if steps:
        steps[-1]["dev_ms_next"] = None
    return ParsedSession(steps, markers["engine_start"], markers["engine_up"], markers["done"], errors, log_sha256)


def read_session(path: Path, session: int = 0) -> ParsedSession:
    data = path.read_bytes()
    text = data.decode(errors="replace").splitlines()
    return parse_log(text, session=session, log_sha256=hashlib.sha256(data).hexdigest())


# -------------------------------------------------------------------------------------------- row extraction


def instance_requests(workload: dict[str, Any]) -> list[int] | None:
    """Prompt lengths queued when a workload instance begins (None: unknown kind)."""
    kind = workload.get("kind")
    if kind == "batch":
        return [int(workload["isl"])] * int(workload["batch"])
    if kind == "closed":
        return [int(workload["isl"])] * int(workload["requests"])
    if kind == "mixed":
        return [int(workload["isl"])] * int(workload["g"])
    return None


def reconstruct(steps: Sequence[dict[str, Any]], report: Counter) -> None:
    """Set ``prefill_kv`` on the context steps of every workload instance whose chunks close exactly.

    The instance's requests form one first-come queue of known prompt lengths (each ``inject`` marker adds its
    prompt, or a pair of halves). A step's ``num_ctx_requests`` / ``num_ctx_tokens`` take the first unfinished
    requests in order: all but the last finish, the last takes the rest. Its prefill KV read is the tokens its
    requests had already computed."""
    instances: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for rec in steps:
        if rec.get("wl") is not None:
            instances[(rec.get("session"), rec.get("begin_index"))].append(rec)
    for recs in instances.values():
        queue = instance_requests(recs[0]["wl"])
        if queue is None:
            report["instances_unknown_kind"] += 1
            continue
        remaining, done = list(queue), [0] * len(queue)
        head, last_inject, ok, kvs = 0, None, True, []
        for rec in recs:
            inject = rec.get("inj")
            if inject is not None and inject.get("inj_index") != last_inject:
                last_inject = inject.get("inj_index")
                lengths = [int(inject["p"]) // 2] * 2 if inject.get("pair") else [int(inject["p"])]
                remaining += lengths
                done += [0] * len(lengths)
            states = rec.get("states") or {}
            n, tokens = int(states.get("num_ctx_requests", 0)), int(states.get("num_ctx_tokens", 0))
            if tokens <= 0 or not rec.get("num_scheduled"):
                continue  # a loop that schedules nothing reprints the previous loop's states
            scheduled = list(range(head, head + n))
            if n < 1 or scheduled[-1] >= len(remaining):
                ok = False
                break
            last = tokens - sum(remaining[i] for i in scheduled[:-1])
            if not 0 < last <= remaining[scheduled[-1]]:
                ok = False
                break
            kvs.append((rec, sum(done[i] for i in scheduled)))
            for i in scheduled[:-1]:
                done[i] += remaining[i]
                remaining[i] = 0
            done[scheduled[-1]] += last
            remaining[scheduled[-1]] -= last
            while head < len(remaining) and remaining[head] == 0:
                head += 1
        if ok and head == len(remaining):
            report["instances_reconstructed"] += 1
            for rec, kv in kvs:
                rec["prefill_kv"] = kv
        else:
            report["instances_not_closed"] += 1


def classify(rec: dict[str, Any], rows_per_request: int) -> tuple[str, tuple[int, ...] | None]:
    """(kind, (batch, prefill tokens, KV read, decode requests, decode KV read)) of one step."""
    states = rec.get("states") or {}
    ctx_requests, ctx_tokens = int(states.get("num_ctx_requests", 0)), int(states.get("num_ctx_tokens", 0))
    gen_tokens, cached = int(states.get("num_generation_tokens", 0)), int(states.get("cached_kv_tokens", 0))
    requests = math.ceil(gen_tokens / rows_per_request)
    if ctx_tokens > 0:
        prefill_kv = rec.get("prefill_kv")
        if prefill_kv is None or cached < prefill_kv:
            return "unreconstructed", None
        if gen_tokens > 0:
            return "mixed", (ctx_requests, ctx_tokens, prefill_kv, requests, cached - prefill_kv)
        return "prefill", (ctx_requests, ctx_tokens, prefill_kv, 0, 0)
    if gen_tokens > 0:
        return "decode", (requests, 0, cached, 0, 0)
    return "idle", None


def extract_rows(
    steps: Sequence[dict[str, Any]],
    *,
    draft_tokens: int,
    skip_first: int = 3,
    outlier_factor: float = 3.0,
    idle_start_factor: float = 1.25,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """One row per measured coordinate (prefill, decode and mixed) from the steps of one or more sessions."""
    rows_per_request = draft_tokens + 1
    report: Counter = Counter()
    reconstruct(steps, report)
    seen: Counter = Counter()
    groups: dict[tuple, list[tuple[float, bool]]] = defaultdict(list)
    for index, rec in enumerate(steps):
        if rec.get("warmup") or rec.get("wl") is None:
            report["dropped_warmup_or_unmarked"] += 1
            continue
        if not rec.get("num_scheduled"):
            report["dropped_zero_work"] += 1
            continue
        after = steps[index + 1] if index + 1 < len(steps) else {}
        if after.get("session") != rec.get("session") or not (after.get("num_active") or after.get("num_scheduled")):
            # The lagged device time of a step that leaves the engine idle spans the wait for the next request.
            report["dropped_idle_after"] += 1
            continue
        kind, coords = classify(rec, rows_per_request)
        if kind == "decode":
            # A workload's first decode steps settle in; prefill and mixed steps are each their own measurement.
            key = (rec.get("session"), rec.get("begin_index"))
            seen[key] += 1
            if seen[key] <= skip_first:
                report["dropped_first_steps"] += 1
                continue
        if kind == "idle":
            report["dropped_zero_work"] += 1
            continue
        if kind == "unreconstructed":
            report["dropped_unreconstructed_prefill"] += 1
            continue
        device_ms = rec.get("dev_ms_next")
        if device_ms is None or not device_ms > 0:
            report["dropped_no_device_time"] += 1
            continue
        states = rec.get("states") or {}
        if int(states.get("num_generation_tokens", 0)) % rows_per_request:
            report[f"{kind}_steps_with_partial_drafts"] += 1
        # A loop that started with no request in flight can include the wait for one in its device time.
        idle_start = int(rec.get("num_fetched") or 0) > 0 and rec.get("num_active") == rec.get("num_fetched")
        groups[(kind, *coords)].append((float(device_ms), idle_start))

    def target(prefill: int, decode_requests: int) -> int:
        return prefill + decode_requests * rows_per_request

    eager = sorted(
        (target(key[2], key[4]), sample)
        for key, samples in groups.items()
        if key[0] != "decode"
        for sample, _ in samples
    )
    eager_targets = [t for t, _ in eager]

    def neighbourhood_median(t: int) -> float:
        lo = bisect.bisect_left(eager_targets, t / EAGER_BAND)
        hi = bisect.bisect_right(eager_targets, t * EAGER_BAND)
        hi = min(max(hi, lo + EAGER_MIN_NEIGHBOURS), len(eager))
        return statistics.median(sample for _, sample in eager[lo:hi])

    rows = []
    for (kind, batch, prefill, kv, decode_requests, decode_kv), samples in sorted(groups.items()):
        fastest = min(sample for sample, _ in samples)
        clean = [sample for sample, idle in samples if not idle or sample <= idle_start_factor * fastest]
        report["dropped_idle_start"] += len(samples) - len(clean)
        median = (
            statistics.median(clean) if kind == "decode" else neighbourhood_median(target(prefill, decode_requests))
        )
        kept = sorted(sample for sample in clean if sample <= outlier_factor * median)
        report["dropped_outliers"] += len(clean) - len(kept)
        if not kept:
            continue
        rows.append(
            {
                "kind": kind,
                "batch": batch,
                "prefill": prefill,
                "kv": kv,
                "decode_requests": decode_requests,
                "decode_kv": decode_kv,
                "latency_ms": kept[len(kept) // 2],  # the upper median: a real sample at these coordinates
                "samples": len(kept),
            }
        )
    # A prefill cannot cost more than a longer one at the same batch and KV read: such a row carries a wait that
    # every one of its samples had.
    curves: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["kind"] == "prefill":
            curves[(row["batch"], row["kv"])].append(row)
    dropped = set()
    for curve in curves.values():
        cheapest_longer = math.inf
        for row in sorted(curve, key=lambda r: -r["prefill"]):
            if row["latency_ms"] > idle_start_factor * cheapest_longer:
                dropped.add(id(row))
            cheapest_longer = min(cheapest_longer, row["latency_ms"])
    report["dropped_prefill_above_longer_prefill"] += len(dropped)
    rows = [row for row in rows if id(row) not in dropped]
    for kind in ("prefill", "decode", "mixed"):
        report[f"rows_{kind}"] = sum(row["kind"] == kind for row in rows)
    return rows, dict(sorted(report.items()))


# ---------------------------------------------------------------------------------------------- sessions


def draft_tokens_of(engine_config: dict[str, Any]) -> int:
    """Draft tokens per decode request and step from the engine's ``speculative_config`` (0 without)."""
    spec = engine_config.get("speculative_config")
    if not spec:
        return 0
    for key in ("max_draft_len", "num_nextn_predict_layers"):
        if isinstance(spec.get(key), int) and spec[key] >= 0:
            return spec[key]
    raise FakeRankBuildError(f"speculative_config without a draft length: {spec}")


@dataclass(frozen=True)
class SessionSet:
    layout: FakeRankLayout
    engine_config: dict[str, Any]
    draft_tokens: int
    steps: list[dict[str, Any]]
    provenance: list[dict[str, Any]]
    audit: dict[str, int]


def combine_sessions(sessions: Sequence[ParsedSession], *, require_audit: bool, allow_unverified: bool) -> SessionSet:
    """Check that the sessions share one layout and engine configuration, and that each one may give a table."""
    if not sessions:
        raise FakeRankBuildError("no session")
    layouts, configs, provenance, steps = set(), set(), [], []
    audit: Counter = Counter()
    for index, session in enumerate(sessions):
        start = session.engine_start
        if start is None or "layout" not in start or "cfg" not in start:
            raise FakeRankBuildError(f"session {index} has no engine_start marker with layout and cfg")
        layout = FakeRankLayout.from_json(start["layout"])
        layouts.add(layout)
        configs.add(json.dumps(start["cfg"], sort_keys=True))
        done = session.done or {}
        entry = {
            "log_sha256": session.log_sha256,
            "session_id": start.get("session_id"),
            "model": start.get("model"),
            "trtllm_version": start.get("trtllm_version"),
            "trtllm_verified": start.get("trtllm_verified"),
            "plan_sha256": start.get("plan_sha256"),
            "kv_capacity": (session.engine_up or {}).get("kv_capacity"),
            "status": done.get("status"),
            "workload_errors": len(session.errors),
            "stub_audit": done.get("stub_audit"),
        }
        provenance.append(entry)
        if require_audit:
            if entry["status"] != "done" or not isinstance(entry["stub_audit"], dict):
                raise FakeRankBuildError(f"session {index} did not finish with an audited done marker")
            if entry["trtllm_verified"] is not True and not allow_unverified:
                raise FakeRankBuildError(
                    f"session {index} ran TRT-LLM {entry['trtllm_version']}, not a verified build; pass "
                    "--allow-unverified-trtllm only to inspect a verification run"
                )
            refused = sorted(name for name in entry["stub_audit"] if name.startswith("refused:"))
            if refused:
                raise FakeRankBuildError(f"session {index} called collectives without a stand-in: {refused}")
            stub_names = {stub.name for stub in collectives.STUBS}
            if layout.world_size > 1 and not any(entry["stub_audit"].get(name) for name in stub_names):
                raise FakeRankBuildError(f"session {index}: no collective went through a stand-in")
            audit.update(entry["stub_audit"])
        steps.extend({**step, "session": index} for step in session.steps)
    if len(layouts) != 1 or len(configs) != 1:
        raise FakeRankBuildError("sessions differ in layout or engine configuration; build them separately")
    engine_config = json.loads(next(iter(configs)))
    return SessionSet(
        layout=next(iter(layouts)),
        engine_config=engine_config,
        draft_tokens=draft_tokens_of(engine_config),
        steps=steps,
        provenance=provenance,
        audit=dict(sorted(audit.items())),
    )


# ------------------------------------------------------------------------------------------------ table


@dataclass(frozen=True)
class TableIdentity:
    """The identity columns of the rows; they must equal what the prediction's model configuration queries."""

    model_path: str
    system: str
    backend_version: str
    gemm_quant_mode: str
    moe_quant_mode: str
    fmha_quant_mode: str
    comm_quant_mode: str
    kv_cache_dtype: str
    execution: tuple[str, str, str, str]
    moe_backend: str = "auto"
    attention_backend: str = "auto"

    def __post_init__(self) -> None:
        for name in ("model_path", "system", "backend_version", "gemm_quant_mode", "kv_cache_dtype"):
            if not getattr(self, name):
                raise FakeRankBuildError(f"{name} must be non-empty")
        version = self.backend_version
        if version in {".", ".."} or any(c.isspace() or c in "/\\\x00" for c in version):
            raise FakeRankBuildError(f"backend_version {version!r} is not a safe directory name")


def execution_identity_for(model_config: dict[str, Any]) -> tuple[str, str, str, str]:
    """The execution columns AISim derives from the model config for a TRT-LLM text query."""
    from aisim_core.sdk.fpm_identity import execution_identity

    try:
        return tuple(execution_identity(model_config, backend=BACKEND, input_modality="text"))  # type: ignore[return-value]
    except ValueError as error:
        raise FakeRankBuildError(f"no fake-rank execution identity for this model: {error}") from error


def table_rows(rows: Sequence[dict[str, Any]], layout: FakeRankLayout, identity: TableIdentity, run_id: str):
    """The parquet rows of the prefill and decode coordinates (mixed rows are not loadable here)."""
    from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS

    topology = layout.aisim_identity()
    out = []
    for row in rows:
        if row["kind"] not in ("prefill", "decode"):
            continue
        out.append(
            {
                "cell_id": f"{METHOD}:{layout.name}:rank{layout.rank}",
                "model_path": identity.model_path,
                "system": identity.system,
                "backend": BACKEND,
                "backend_version": identity.backend_version,
                "weight_quantization": identity.gemm_quant_mode,
                "gemm_quant_mode": identity.gemm_quant_mode,
                # "" when the prediction records none; the loader reads a null cell as "".
                "moe_quant_mode": identity.moe_quant_mode,
                "fmha_quant_mode": identity.fmha_quant_mode,
                "comm_quant_mode": identity.comm_quant_mode,
                "kv_cache_dtype": identity.kv_cache_dtype,
                **topology,
                "moe_backend": identity.moe_backend,
                "attention_backend": identity.attention_backend,
                "enable_wideep": False,
                "enable_eplb": False,
                **dict(zip(EXECUTION_COLUMNS, identity.execution, strict=True)),
                "workload_kind": row["kind"],
                "batch_size": row["batch"],
                "total_prefill_tokens": row["prefill"],
                "total_kv_read_tokens": row["kv"],
                "partition_policy": PARTITION_POLICY,
                "latency_ms": float(row["latency_ms"]),
                "measurement_policy": SINGLE_SAMPLE_MEASUREMENT_POLICY,
                # Decode and cached-prefill KV was written by real prefill of the same requests.
                "kv_seed_regime": "real_kv" if row["kind"] == "decode" or row["kv"] > 0 else "n/a",
                "measurement_reduction": "single_sample" if row["samples"] == 1 else "actual_upper_median",
                "source_sample_count": row["samples"],
                "runtime_run_id": run_id,
            }
        )
    return out


_INT_COLUMNS = frozenset(
    {"tp", "pp", "dp", "moe_tp", "moe_ep", "cp", "batch_size", "total_prefill_tokens", "total_kv_read_tokens"}
    | {"source_sample_count"}
)


def write_table(out: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]) -> tuple[Path, Path]:
    """Write the parquet and its sidecar (the commit record, written last) into ``out``, never over a pair."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        raise FakeRankBuildError("no prefill or decode row survived; nothing to write")
    parquet, sidecar = out / PARQUET_NAME, out / METADATA_NAME
    if parquet.exists() or sidecar.exists():
        raise FakeRankBuildError(f"{out} already holds an FPM pair; build into a new directory")
    columns = list(rows[0])

    def kind(name: str) -> pa.DataType:
        if name in _INT_COLUMNS:
            return pa.int64()
        if name in ("enable_wideep", "enable_eplb"):
            return pa.bool_()
        if name == "latency_ms":
            return pa.float64()
        return pa.string()

    table = pa.table({name: pa.array([row[name] for row in rows], type=kind(name)) for name in columns})
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet, compression="zstd")
    metadata = {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "coordinate_system": COORDINATE_SYSTEM,
        "measurement_policy": SINGLE_SAMPLE_MEASUREMENT_POLICY,
        "warmup_repeats": 0,
        "measurement_repeats": 1,
        "row_count": len(rows),
        "parquet_sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(),
        **metadata,
    }
    sidecar.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return parquet, sidecar


def fake_rank_provenance(sessions: SessionSet) -> dict[str, Any]:
    stub_names = [stub.name for stub in collectives.STUBS]
    return {
        "method": METHOD,
        "layout": sessions.layout.to_json(),
        "measured_rank": sessions.layout.rank,
        "collectives_in_latency": False,
        "latency": (
            "rank 0's executor-loop device time (TRT-LLM print_iter_log prev_device_step_time, reported by the next "
            "loop) with every collective replaced by a local stand-in. It excludes collective time, the wait for the "
            "slowest rank and load differences between ranks: every other rank was a copy of rank 0."
        ),
        "row_reduction": (
            "per coordinate, the upper-median sample (one real observation, its count in source_sample_count) after "
            "the filters counted in build_report"
        ),
        "stub_registry": {
            "stubbed": stub_names,
            "refused": sorted(collectives.REFUSED),
            "gpu_verified": [stub.name for stub in collectives.STUBS if stub.gpu_verified],
        },
        "stub_audit": sessions.audit,
        "stubbed_collectives_called": sorted(name for name in sessions.audit if name in set(stub_names)),
        "draft_tokens": sessions.draft_tokens,
        "engine_config": sessions.engine_config,
        "sessions": sessions.provenance,
    }


# ------------------------------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m collector.fpm_forward.trtllm_fake_rank",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    parse = sub.add_parser("parse", help="session log -> steps.jsonl (one record per executor loop)")
    parse.add_argument("--log", type=Path, required=True)
    parse.add_argument("--out", type=Path, required=True)
    build = sub.add_parser("build", help="session logs -> FPM table pair")
    build.add_argument("--log", type=Path, nargs="+", required=True, help="session logs of one layout and config")
    build.add_argument("--out", type=Path, required=True, help="new directory for the pair and the build report")
    build.add_argument("--rows-only", action="store_true", help="write rows.jsonl and the report, no table")
    build.add_argument("--model-path", help="model_path the prediction queries (exact match)")
    build.add_argument("--model-config", type=Path, help="the checkpoint's config.json (execution identity)")
    build.add_argument("--system", help="AISim system name, e.g. gb300")
    build.add_argument("--backend-version", help="dataset version label (default: the sessions' TRT-LLM version)")
    for name in ("gemm-quant-mode", "kv-cache-dtype"):
        build.add_argument(f"--{name}")
    for name in ("moe-quant-mode", "fmha-quant-mode", "comm-quant-mode"):
        build.add_argument(f"--{name}", help="empty string when the prediction records none")
    build.add_argument("--moe-backend", default="auto")
    build.add_argument("--attention-backend", default="auto")
    build.add_argument("--skip-first", type=int, default=3, help="decode steps dropped at each workload start")
    build.add_argument("--outlier-factor", type=float, default=3.0)
    build.add_argument("--idle-start-factor", type=float, default=1.25)
    build.add_argument("--allow-unverified-trtllm", action="store_true")
    return parser


def _build(args: argparse.Namespace) -> int:
    if not args.rows_only and ((args.out / PARQUET_NAME).exists() or (args.out / METADATA_NAME).exists()):
        raise FakeRankBuildError(f"{args.out} already holds an FPM pair; build into a new directory")
    sessions = combine_sessions(
        [read_session(path, index) for index, path in enumerate(args.log)],
        require_audit=not args.rows_only,
        allow_unverified=args.allow_unverified_trtllm,
    )
    rows, report = extract_rows(
        sessions.steps,
        draft_tokens=sessions.draft_tokens,
        skip_first=args.skip_first,
        outlier_factor=args.outlier_factor,
        idle_start_factor=args.idle_start_factor,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    build_report = {"layout": sessions.layout.to_json(), "draft_tokens": sessions.draft_tokens, **report}
    (args.out / "build-report.json").write_text(json.dumps(build_report, indent=1) + "\n")
    if args.rows_only:
        print(json.dumps(build_report, indent=1))
        return 0
    if sessions.draft_tokens:
        raise FakeRankBuildError(
            f"the sessions used speculative decoding ({sessions.draft_tokens} draft tokens); this revision's FPM "
            "loader admits speculative-round rows only for vLLM, so no table is written. --rows-only extracts them."
        )
    required = ("model_path", "model_config", "system", "gemm_quant_mode", "kv_cache_dtype")
    required += ("moe_quant_mode", "fmha_quant_mode", "comm_quant_mode")
    missing = [f"--{name.replace('_', '-')}" for name in required if getattr(args, name) is None]
    if missing:
        raise FakeRankBuildError(f"a table needs {missing}")
    config_path = args.model_config / "config.json" if args.model_config.is_dir() else args.model_config
    versions = {entry["trtllm_version"] for entry in sessions.provenance}
    identity = TableIdentity(
        model_path=args.model_path,
        system=args.system,
        backend_version=args.backend_version or (versions.pop() if len(versions) == 1 else ""),
        gemm_quant_mode=args.gemm_quant_mode,
        moe_quant_mode=args.moe_quant_mode,
        fmha_quant_mode=args.fmha_quant_mode,
        comm_quant_mode=args.comm_quant_mode,
        kv_cache_dtype=args.kv_cache_dtype,
        execution=execution_identity_for(json.loads(config_path.read_text())),
        moe_backend=args.moe_backend,
        attention_backend=args.attention_backend,
    )
    run_id = hashlib.sha256("".join(e["log_sha256"] for e in sessions.provenance).encode()).hexdigest()[:16]
    parquet_rows = table_rows(rows, sessions.layout, identity, run_id)
    report["rows_mixed_not_written"] = report.get("rows_mixed", 0)
    parquet, sidecar = write_table(
        args.out,
        parquet_rows,
        {
            "system": identity.system,
            "backend": BACKEND,
            "backend_version": identity.backend_version,
            "model_paths": [identity.model_path],
            "fake_rank": fake_rank_provenance(sessions),
            "build_report": report,
        },
    )
    print(f"wrote {len(parquet_rows)} rows: {parquet} and {sidecar}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "parse":
            session = read_session(args.log)
            args.out.write_text("".join(json.dumps(step) + "\n" for step in session.steps))
            print(f"{len(session.steps)} steps -> {args.out}", file=sys.stderr)
            return 0
        return _build(args)
    except FakeRankBuildError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
