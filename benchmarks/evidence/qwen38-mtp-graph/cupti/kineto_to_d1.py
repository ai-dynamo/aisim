#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert one torch-profiler (Kineto) chrome trace of SGLang serving into the three CSVs the D1 nsys tools read.

Usage: kineto_to_d1.py TRACE.json[.gz] OUT_PREFIX [--check]
Writes OUT_PREFIX_cuda_gpu_trace.csv, OUT_PREFIX_cuda_api_trace.csv and OUT_PREFIX_nvtx_pushpop_trace.csv with the
columns nsys_steps.Capture reads, so d1_analyze / mtp_constants / verify_constants run unchanged:
- GPU rows: Kineto `kernel`, `gpu_memcpy`, `gpu_memset` events (ts/dur us -> ns; args.correlation -> CorrId,
  args.stream -> Strm, args.device -> Device). Copies and sets are named `[CUDA memcpy ...]` / `[CUDA memset]` as in nsys.
- API rows: `cuda_runtime` and `cuda_driver` events (name, pid, tid, args.correlation).
- Range rows: `user_annotation` events (SGLang's record_function step spans: scheduler.run_batch, step[VERIFY bs=..],
  draft, draft_extend, ...), with the nesting level per thread that nsys reports as Lvl.
--check prints the structure the D1 tools depend on and exits 1 if it is missing: kernels correlated to graph launches,
and the step spans.
"""
import csv
import gzip
import json
import re
import sys
from collections import Counter, defaultdict

GPU_CATS = {"kernel": "kernel", "gpu_memcpy": "memcpy", "gpu_memset": "memset"}
API_CATS = ("cuda_runtime", "cuda_driver")
GRAPH_LAUNCH = ("cudaGraphLaunch", "cuGraphLaunch")


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        trace = json.load(f)
    return trace["traceEvents"] if isinstance(trace, dict) else trace


def ns(us):
    return int(round(float(us) * 1000.0))


def gpu_name(ev, kind):
    name = ev.get("name", "")
    if kind == "memcpy":
        return name if name.startswith("[CUDA") else f"[CUDA memcpy {name}]"
    if kind == "memset":
        return name if name.startswith("[CUDA") else "[CUDA memset]"
    return name


def convert(events):
    gpu, api, ranges = [], [], []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat, args = ev.get("cat", ""), ev.get("args") or {}
        if cat in GPU_CATS:
            kind = GPU_CATS[cat]
            gpu.append({"Start (ns)": ns(ev["ts"]), "Duration (ns)": ns(ev.get("dur", 0)), "CorrId": int(args.get("correlation", 0) or 0),
                        "Strm": args.get("stream", ev.get("tid", "")), "Device": args.get("device", ev.get("pid", "")),
                        "Name": gpu_name(ev, kind), "Bytes (MB)": float(args.get("bytes", 0) or 0) / 1e6})
        elif cat in API_CATS:
            name = re.sub(r"_v\d+$", "", ev.get("name", ""))  # cudaGraphLaunch_v10000 -> cudaGraphLaunch
            api.append({"Start (ns)": ns(ev["ts"]), "Duration (ns)": ns(ev.get("dur", 0)), "Name": name,
                        "Pid": ev.get("pid", ""), "Tid": ev.get("tid", ""), "CorrID": int(args.get("correlation", 0) or 0)})
        elif cat == "user_annotation":
            ranges.append({"Start (ns)": ns(ev["ts"]), "End (ns)": ns(ev["ts"]) + ns(ev.get("dur", 0)), "Name": ev.get("name", ""),
                           "PID": ev.get("pid", ""), "TID": ev.get("tid", "")})
    # nesting level per thread, as nsys reports it (outermost 0)
    by_thread = defaultdict(list)
    for r in ranges:
        by_thread[(r["PID"], r["TID"])].append(r)
    for rows in by_thread.values():
        rows.sort(key=lambda r: (r["Start (ns)"], -r["End (ns)"]))
        stack = []
        for r in rows:
            while stack and stack[-1] <= r["Start (ns)"]:
                stack.pop()
            r["Lvl"] = len(stack)
            stack.append(r["End (ns)"])
    gpu.sort(key=lambda r: r["Start (ns)"]); api.sort(key=lambda r: r["Start (ns)"]); ranges.sort(key=lambda r: r["Start (ns)"])
    return gpu, api, ranges


def write(rows, path, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def check(gpu, api, ranges):
    graph_corr = {a["CorrID"] for a in api if a["Name"] in GRAPH_LAUNCH}
    in_graph = sum(1 for g in gpu if g["CorrId"] in graph_corr)
    names = Counter(re.sub(r"[\[ ].*", "", r["Name"]) for r in ranges)
    report = {"gpu_rows": len(gpu), "api_rows": len(api), "range_rows": len(ranges), "graph_launches": len(graph_corr),
              "gpu_rows_in_graph_launches": in_graph, "uncorrelated_gpu_rows": sum(1 for g in gpu if not g["CorrId"]),
              "step_spans": {k: names.get(k, 0) for k in ("scheduler.run_batch", "step", "draft", "draft_extend")}}
    ok = in_graph > 0 and report["step_spans"]["step"] > 0 and report["step_spans"]["draft_extend"] > 0
    return ok, report


def main(argv):
    trace, prefix = argv[1], argv[2]
    gpu, api, ranges = convert(load(trace))
    write(gpu, prefix + "_cuda_gpu_trace.csv", ["Start (ns)", "Duration (ns)", "CorrId", "Strm", "Device", "Name", "Bytes (MB)"])
    write(api, prefix + "_cuda_api_trace.csv", ["Start (ns)", "Duration (ns)", "Name", "Pid", "Tid", "CorrID"])
    write(ranges, prefix + "_nvtx_pushpop_trace.csv", ["Start (ns)", "End (ns)", "Name", "PID", "TID", "Lvl"])
    ok, report = check(gpu, api, ranges)
    print(json.dumps(report))
    if "--check" in argv and not ok:
        print("structure check FAILED: no kernels under graph launches or no step spans", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
