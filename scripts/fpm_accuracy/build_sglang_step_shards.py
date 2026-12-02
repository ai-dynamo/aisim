# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split SGLang step-capture runs into ``step-capture/seed<S>/c<C>/{warmup,profiling}.jsonl.gz`` shards.

A capture run directory holds the FPM recording (``fpm.jsonl``), ``tiers.jsonl`` and, per load tier, the AgentX
client log ``s<seed>/benchmark.log``. The client's profiling window is its ``PhaseRecordsStats`` start and end; the
warm-up window starts when its ``Credit phase start: warmup`` line was logged, measured as a wall-clock offset from
the profiling start. Records outside both windows (server start, drain between tiers) are not written. Idle
heartbeats (no scheduled work) are dropped and counted, as are busy records outside both windows; a busy record
with a non-positive ``wall_time`` is kept so the scorer reports it as invalid. Each record keeps the recorder's
receive time. Shards are gzip files with no time or name in their header, so a rebuild is byte-identical. They and
the manifest are staged outside ``step-capture/seed*`` and installed by hard link (the manifest first, so a scorer that
looks mid-installation finds a listed shard missing and stops) only after every window has passed; if an installation
fails or is interrupted the files this attempt linked are removed again, and an existing shard or manifest is never
overwritten or removed:
write each run to its own ``--out``, on a file system with hard links.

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
import io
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
    stats = [i for i, line in enumerate(lines) if "PhaseRecordsStats(" in line and "phase_name='profiling'" in line]
    warm = [i for i, line in enumerate(lines) if "Credit phase start: warmup" in line]
    prof = [i for i, line in enumerate(lines) if "Credit phase start: profiling" in line]
    if not (stats and warm and prof):
        return None
    if not warm[-1] < prof[-1] < stats[-1]:
        return None  # a later attempt began (its markers come after the last stats) but did not finish
    if len(stats) > 1 and warm[-1] < stats[-2]:
        return None  # the last attempt has no warm-up marker of its own: that one belongs to an earlier attempt
    if sum(1 for marker in prof if marker > warm[-1]) != 1:
        return None  # two profiling markers follow the warm-up marker: an interrupted attempt and its retry are mixed
    start = int(re.search(r"start_ns=(\d+)", lines[stats[-1]]).group(1)) / 1e9
    end = int(re.search(r"requests_end_ns=(\d+)", lines[stats[-1]]).group(1)) / 1e9
    offset = _clock_seconds(lines[prof[-1]]) - _clock_seconds(lines[warm[-1]])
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


def _open_shard(stack, path):
    """A UTF-8 text writer for a gzip shard with no time or name in its header, so a rebuild is byte-identical."""
    raw = stack.enter_context(path.open("wb"))
    compressed = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0))
    return stack.enter_context(io.TextIOWrapper(compressed, encoding="utf-8"))


def _install(source, target):
    """Make ``source`` appear at ``target`` atomically, without ever replacing a file that is already there.

    A hard link is both: it fails if the target exists and the target is complete the moment it exists. A file system
    without hard links cannot publish that way, and a copy could be seen half written, so it is an error.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except FileExistsError:
        raise FileExistsError(f"{target} exists; write each run to its own --out directory") from None
    except OSError as error:
        raise OSError(
            f"Cannot publish {target}: installing a shard needs hard links on one file system ({error}); "
            "build into a directory on a file system that has them"
        ) from error


def check_manifest_path(out, manifest_path):
    """Refuse a manifest that the scorer would not find (it reads ``step-capture/manifest*.json`` under ``out``).

    Elsewhere the scorer would read the shards without checking a hash, so the build would look verified and not be.
    """
    discovered = (Path(out) / "step-capture").resolve()
    manifest_path = Path(manifest_path)
    if manifest_path.resolve().parent != discovered or not re.fullmatch(r"manifest.*\.json", manifest_path.name):
        raise ValueError(
            f"The manifest must be a manifest*.json file directly under {discovered}, where the scorer looks"
        )


def build(run, out, manifest_path=None):
    """Split one capture run into shards under ``out`` and install them with their manifest; returns the summary.

    The manifest goes to ``manifest_path`` (default ``<out>/step-capture/manifest-<run>.json``, where the scorer looks;
    another location is refused): a build is never published without one, so a scorer that meets it half installed
    finds listed shards missing.
    """
    run, out = Path(run), Path(out)
    if manifest_path is None:
        manifest_path = out / "step-capture" / f"manifest-{run.name}.json"
    check_manifest_path(out, manifest_path)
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
    # Shards and the manifest are written outside the discoverable tree and installed only once every window has passed
    # validation (the manifest first, then the shards); if an installation fails, the files this attempt installed are
    # removed again. The staging directory exists until the end, which a scorer reads as "a build is in progress".
    root = out / "step-capture"
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    attempted = []  # (staged file, target) of every install this attempt began, recorded before the link is made
    keep_staging = False
    try:
        with contextlib.ExitStack() as stack, (run / "fpm.jsonl").open(encoding="utf-8") as recording:
            for number, line in enumerate(recording, 1):
                record = json.loads(line)
                scheduled = (record.get("fpm") or {}).get("scheduled_requests")
                requests = [(scheduled or {}).get(key) for key in ("num_prefill_requests", "num_decode_requests")]
                if not isinstance(scheduled, dict) or any(
                    isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in requests
                ):
                    # a row without its schedule is not an idle heartbeat: it must not vanish into the idle count
                    raise ValueError(f"Line {number} of {run / 'fpm.jsonl'} has no valid scheduled_requests counts")
                if not any(requests):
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
                    handles[key] = _open_shard(stack, path)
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
        summary = {
            "run": run.name,
            **identity,
            "idle_records_dropped": idle,
            "busy_records_outside_windows": outside,
            "windows": windows,
            "shards": entries,
        }
        # The manifest goes first: a scorer that looks while shards are still being installed finds a listed shard
        # missing and stops, instead of scoring a part of the capture without noticing.
        document = {"schema": SCHEMA, "created": dt.datetime.now(dt.UTC).isoformat(), **summary}
        staged_manifest = staging / "manifest.json"
        staged_manifest.write_text(json.dumps(document, indent=1), encoding="utf-8")
        installs = [(staged_manifest, Path(manifest_path))]
        installs += [(staging / (out / entry["path"]).relative_to(root), out / entry["path"]) for entry in entries]
        for source, target in installs:
            attempted.append((source, target))  # before the link: an interrupt right after it must still be undone
            _install(source, target)
    except BaseException as error:
        # until every link made by this attempt is gone the staging marker stays, even if the rollback is interrupted
        keep_staging = True
        remaining = []
        for source, target in reversed(attempted):  # the shards first, the manifest (the first installed) last
            try:
                at_target = os.lstat(target)
            except FileNotFoundError:
                continue  # nothing is at the target
            except OSError:
                remaining.append(target)  # whether the link exists is not known
                continue
            try:
                # only a link of this attempt's staged file is removed: a target another builder created is not ours
                if os.path.samestat(os.lstat(source), at_target):
                    target.unlink(missing_ok=True)
            except OSError:
                remaining.append(target)
        keep_staging = bool(remaining)
        if remaining:
            # shards that stay without their manifest would read as an unverified capture; the staging directory is the
            # marker that makes a scorer refuse the tree, so it stays until the files are removed by hand
            # the install error stays the error (its type and message), with the recovery steps attached to it
            error.add_note(
                f"The rollback could not remove {[str(p) for p in remaining]}; the staging marker {staging} stays, so "
                "a scorer refuses this tree. Confirm that no builder is running and build into a fresh --out."
            )
        raise
    finally:
        if not keep_staging:
            active = sys.exc_info()[1]  # the install error that is propagating, if any (not the handler's own)
            try:
                shutil.rmtree(staging)
            except OSError as cleanup_error:
                note = (
                    f"the staging directory {staging} could not be removed ({cleanup_error}), so a scorer refuses this "
                    "tree. Confirm that no builder is running, then remove it or build into a fresh --out."
                )
                if active is None:
                    raise RuntimeError(f"The shards and their manifest are published, but {note}") from cleanup_error
                active.add_note(note[0].upper() + note[1:])  # the install error stays the error
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="one capture run directory")
    parser.add_argument("--out", required=True, type=Path, help="directory that will hold step-capture/")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="manifest*.json directly under <out>/step-capture (default manifest-<run>.json; never overwritten)",
    )
    args = parser.parse_args(argv)
    manifest = args.manifest or args.out / "step-capture" / f"manifest-{args.run.name}.json"
    try:
        check_manifest_path(args.out, manifest)
    except ValueError as error:
        parser.error(f"--manifest: {error}")
    summary = build(args.run, args.out, manifest)
    for item in summary["shards"]:
        print(f"seed{item['seed']} c{item['concurrency']} {item['window']:9} {item['records']:7d} records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
