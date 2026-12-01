# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split SGLang step-capture runs into ``step-capture/seed<S>/c<C>/{warmup,profiling}.jsonl.gz`` shards.

A capture run directory holds the FPM recording (``fpm.jsonl``), ``tiers.jsonl`` and, per load tier, the AgentX
client log ``s<seed>/benchmark.log``. The client's profiling window is its ``PhaseRecordsStats`` start and end; the
warm-up window starts when its ``Credit phase start: warmup`` line was logged, measured as a wall-clock offset from
the profiling start. Records outside both windows (server start, drain between tiers) are not written. Idle
heartbeats (no scheduled work) are dropped and counted, as are busy records outside both windows; a busy record
with a non-positive ``wall_time`` is kept so the scorer reports it as invalid. Each record keeps the recorder's
receive time. A shard is never overwritten: write each run to its own ``--out``.

``--manifest`` lists every shard with its seed, concurrency, window, time range, record count and SHA-256, and
every window of every tier with its record count (``windows``, a warm-up window may hold none). A tier directory
without a client log, a tier whose log has no finished profiling window, two directories for one seed and concurrency,
and a profiling window without a busy record are errors, so a manifest never hides a missing tier.
"""

import argparse
import bisect
import contextlib
import datetime as dt
import gzip
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HMS = re.compile(r"^(\d\d):(\d\d):(\d\d\.\d+)")
SCHEMA = "aisim.sglang-step-shards/v1"


def _clock_seconds(line):
    match = HMS.match(line)
    if match is None:
        raise ValueError(f"AgentX client log line does not start with HH:MM:SS.fff: {line[:80]!r}")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def client_windows(log):
    """``(warmup_start, profiling_start, profiling_end)`` in unix seconds from one AgentX client log, or None."""
    lines = Path(log).read_text(encoding="utf-8", errors="replace").splitlines()
    stats = [line for line in lines if "PhaseRecordsStats(" in line and "phase_name='profiling'" in line]
    warm = [line for line in lines if "Credit phase start: warmup" in line]
    prof = [line for line in lines if "Credit phase start: profiling" in line]
    if not (stats and warm and prof):
        return None
    start = int(re.search(r"start_ns=(\d+)", stats[-1]).group(1)) / 1e9
    end = int(re.search(r"requests_end_ns=(\d+)", stats[-1]).group(1)) / 1e9
    offset = _clock_seconds(prof[-1]) - _clock_seconds(warm[-1])
    if offset < 0:
        offset += 86400  # the two log lines straddle midnight
    return start - offset, start, end


def run_identity(run):
    text = (run / "point.sh").read_text(encoding="utf-8") if (run / "point.sh").is_file() else ""
    values = dict(re.findall(r"^([A-Z_]+)=(\S+)$", text, flags=re.MULTILINE))
    return {key.lower(): values.get(key) for key in ("POINT_ID", "SKU", "TP", "EP", "GPUS", "CONC")}


def tiers(run, identity):
    """``{(seed, conc): windows}`` of the client logs of a run; every tier directory must hold a finished log.

    Tier directories are ``c<conc>-s<seed>``. A directory ``s<seed>`` (an earlier layout, one tier per seed) takes its
    concurrency from ``point.sh``. Directories are found first, so a tier without a ``benchmark.log``, a log without a
    finished profiling window (a crashed or still running tier) and two directories for one seed and concurrency
    (``c08-s7`` and ``c8-s7``) are errors: the shards and manifest would otherwise look complete while one tier is
    missing.
    """
    found = {}
    for directory in sorted(path for path in run.iterdir() if path.is_dir()):
        tier = re.fullmatch(r"c(\d+)-s(\d+)", directory.name)
        legacy = re.fullmatch(r"s(\d+)", directory.name)
        if tier is None and legacy is None:
            continue
        log = directory / "benchmark.log"
        if not log.is_file():
            raise ValueError(f"Tier directory {directory} has no benchmark.log")
        if tier is not None:
            key = (int(tier.group(2)), int(tier.group(1)))
        else:
            if identity["conc"] is None:
                raise ValueError(f"{run}/point.sh does not define CONC")
            key = (int(legacy.group(1)), int(identity["conc"]))
        windows = client_windows(log)
        if windows is None:
            raise ValueError(f"No finished AgentX profiling window in {log}")
        if key in found:
            raise ValueError(f"{run} has two tier directories for seed {key[0]} at concurrency {key[1]}")
        found[key] = windows
    return found


def shard_path(out, seed, conc, name):
    return out / "step-capture" / f"seed{seed}" / f"c{conc}" / f"{name}.jsonl.gz"


def build(run, out):
    run, out = Path(run), Path(out)
    identity = run_identity(run)
    found = tiers(run, identity)
    if not found:
        raise ValueError(f"No finished AgentX profiling window in {run}")
    spans = sorted(
        (start, end, seed, conc, name)
        for (seed, conc), (warm, start_, end_) in found.items()
        for name, start, end in (("warmup", warm, start_), ("profiling", start_, end_))
    )
    for earlier, later in itertools.pairwise(spans):
        if later[0] < earlier[1]:
            raise ValueError(
                f"Tier windows overlap in {run}: seed {earlier[2]} c{earlier[3]} {earlier[4]} ends after "
                f"seed {later[2]} c{later[3]} {later[4]} starts"
            )
    starts = [span[0] for span in spans]
    handles, counts, idle, outside = {}, {}, 0, 0
    # Shards are written outside the discoverable tree and moved in only once every window has passed validation, so a
    # rejected capture leaves nothing a scorer could find (or a retry could trip over).
    root = out / "step-capture"
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    try:
        with contextlib.ExitStack() as stack, (run / "fpm.jsonl").open(encoding="utf-8") as recording:
            for line in recording:
                record = json.loads(line)
                scheduled = record["fpm"].get("scheduled_requests") or {}
                if not (scheduled.get("num_prefill_requests") or scheduled.get("num_decode_requests")):
                    idle += 1  # idle heartbeat: no scheduled work
                    continue
                t = record["received_unix_s"]
                if isinstance(t, bool) or not isinstance(t, int | float) or not math.isfinite(t):
                    raise ValueError(f"A busy record of {run} has no finite receive time: {t!r}")
                index = bisect.bisect_right(starts, t) - 1
                if index < 0 or t > spans[index][1]:
                    outside += 1  # server start, drain between tiers
                    continue
                _, _, seed, conc, name = spans[index]
                key = (seed, conc, name)
                if key not in handles:
                    final = shard_path(out, seed, conc, name)
                    if final.exists():
                        raise FileExistsError(f"{final} exists; write each run to its own --out directory")
                    path = staging / final.relative_to(root)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    handles[key] = stack.enter_context(gzip.open(path, "wt", encoding="utf-8"))
                handles[key].write(line)
                counts[key] = counts.get(key, 0) + 1
        windows, entries = [], []
        for start, end, seed, conc, name in spans:
            records = counts.get((seed, conc, name), 0)
            windows.append({"seed": seed, "concurrency": conc, "window": name, "records": records})
            if name == "profiling" and not records:
                raise ValueError(
                    f"The profiling window of seed {seed} at concurrency {conc} holds no busy record in {run}"
                )
            if records:
                final = shard_path(out, seed, conc, name)
                staged = staging / final.relative_to(root)
                entries.append(
                    {
                        "path": final.relative_to(out).as_posix(),
                        "seed": seed,
                        "concurrency": conc,
                        "window": name,
                        "start_unix_s": start,
                        "end_unix_s": end,
                        "records": records,
                        "sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
                    }
                )
        for entry in entries:
            final = out / entry["path"]
            if final.exists():
                raise FileExistsError(f"{final} exists; write each run to its own --out directory")
            final.parent.mkdir(parents=True, exist_ok=True)
            staged = staging / final.relative_to(root)
            try:
                os.link(staged, final)  # fails if another builder created the shard meanwhile: never overwrites
            except FileExistsError:
                raise FileExistsError(f"{final} exists; write each run to its own --out directory") from None
            except OSError:  # a file system without hard links
                if final.exists():
                    raise FileExistsError(f"{final} exists; write each run to its own --out directory") from None
                os.rename(staged, final)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {
        "run": run.name,
        **identity,
        "idle_records_dropped": idle,
        "busy_records_outside_windows": outside,
        "windows": windows,
        "shards": entries,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="one capture run directory")
    parser.add_argument("--out", required=True, type=Path, help="directory that will hold step-capture/")
    parser.add_argument("--manifest", type=Path, help="default: <out>/step-capture/manifest-<run>.json")
    args = parser.parse_args(argv)
    summary = build(args.run, args.out)
    manifest = args.manifest or args.out / "step-capture" / f"manifest-{args.run.name}.json"
    manifest.write_text(
        json.dumps({"schema": SCHEMA, "created": dt.datetime.now(dt.UTC).isoformat(), **summary}, indent=1),
        encoding="utf-8",
    )
    for item in summary["shards"]:
        print(f"seed{item['seed']} c{item['concurrency']} {item['window']:9} {item['records']:7d} records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
