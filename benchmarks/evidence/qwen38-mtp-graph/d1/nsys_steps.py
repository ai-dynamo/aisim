#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Group the GPU kernels of an Nsight Systems capture of SGLang v0.5.23 MTP serving into forward passes.

Usage:
  nsys_steps.py PREFIX [PREFIX ...] [--fpm-ref REF.json] [--show N] [--families] [--json OUT.json]
  nsys_steps.py --gpu G.csv --api A.csv [--nvtx N.csv]            # explicit files

PREFIX names the exports written by the capture job: PREFIX_cuda_gpu_trace.csv, PREFIX_cuda_api_trace.csv and
PREFIX_nvtx_pushpop_trace.csv (`nsys stats -r cuda_gpu_trace -r cuda_api_trace -r nvtx_pushpop_trace --format csv -o PREFIX`).
Stdlib only; columns are read by header name.

How the grouping works (rules implemented here; numbers are from the B200 TP1 Qwen3.8-Flash-Next MTP capture, bs 2-5)
  1. launch  = every GPU row that shares one CorrId. `--cuda-graph-trace=node` traces each node of a CUDA graph replay as
               its own kernel row, all carrying the CorrId of that cudaGraphLaunch call; an eager kernel is a launch of one row.
  2. orphans = the draft graph's kernel rows come out with CorrId 0 (no API correlation) while its cudaGraphLaunch call sits in
               the API trace without any GPU row. The rows are cut into replays where the GPU idles >= ORPHAN_GAP_US and each
               replay is paired with the latest unused row-less cudaGraphLaunch call issued before the call of the next
               correlated graph (the verify graph runs right after the draft graph). Pairing "in order" shifts by one whenever
               the first replay's call predates the capture window.
  3. context = CorrId -> cuda_api_trace row (start, thread) -> NVTX push/pop ranges on that thread. The NVTX spans come from
               nsys_hooks/sitecustomize.py (SGLang emits them only to the torch profiler by default): `scheduler.run_batch`
               (one scheduler iteration), `step[EXTEND bs= toks=]`, `step[VERIFY bs=]`, `step[DRAFT bs= toks=]`, `draft`,
               `draft_extend`.
  4. pass    = one `scheduler.run_batch` range. Decode round = draft -> verify -> draft_extend; prefill pass = step[EXTEND] (target
               extend, breakable CUDA graph segments + eager attention) -> draft_extend (draft prefill). The first and last
               run_batch of a capture range are cut by the window; such a pass is still complete when every stage span of its
               kind is present. Eager kernels outside the stage spans are labelled by position: pre, verify_post (accept /
               mamba-state commit), extend_post, post.
  5. NVTX-free (`--no-nvtx`): the replay with the most kernels is the target verify graph, the replay right before it the draft
               graph (CorrId 0), the one right after draft_extend; a run of >= 8 equal-sized replays on separate streams is
               the breakable-graph body of a prefill. `--check` cross-tabulates this rule against the NVTX labels.
  Phase durations are printed twice: graph replay only (first to last node of the stage's graph) and the whole stage span (eager
  prep + graph + eager post), next to the FPM DeviceTimer medians when --fpm-ref is given (nsys_fpm_ref.py).
"""
import argparse
import bisect
import collections
import csv
import gzip
import json
import os
import re
import statistics
import sys

ORPHAN_GAP_US = 100.0
STAGE_RE = re.compile(r"^(step\[|draft$|draft_extend$)")
BS_RE = re.compile(r"bs=(\d+)")
TOKS_RE = re.compile(r"toks=(\d+)")


# ----------------------------------------------------------------------------------------------- input
def exists(path):
    return bool(path) and (os.path.exists(path) or os.path.exists(path + ".gz"))


def read_csv(path):
    opener = gzip.open if not os.path.exists(path) and os.path.exists(path + ".gz") else open
    path = path if opener is open else path + ".gz"
    with opener(path, "rt", newline="") as f:
        lines = f.read().splitlines()
    i = next((k for k, l in enumerate(lines) if l.lstrip('"').startswith("Start (ns)")), None)
    if i is None:
        raise SystemExit(f"{path}: no 'Start (ns)' header (is it an nsys stats CSV?)")
    return list(csv.DictReader(lines[i:]))


def fnum(r, *names, default=0.0):
    for n in names:
        v = r.get(n)
        if v not in (None, ""):
            try:
                return float(v)
            except ValueError:
                pass
    return default


def load_nvtx(prefix):
    """NVTX rows of a capture: the nsys stats export, or nsys_nvtx_export.py's PREFIX_nvtx_ranges.csv when that report failed (empty)."""
    for suffix in ("_nvtx_pushpop_trace.csv", "_nvtx_ranges.csv"):
        if exists(prefix + suffix):
            try:
                rows = read_csv(prefix + suffix)
            except SystemExit:
                rows = []
            if rows:
                return rows
    return []


class Capture:
    """One report's rows joined into launches with their CPU-side context."""

    def __init__(self, gpu_rows, api_rows, nvtx_rows):
        # Multi-GPU captures hold every rank's process and device. Rank 0 is the process that called cuProfilerStart (SGLang starts the
        # profiler only on the base GPU's rank); its device is the one its cudaGraphLaunch correlation ids resolve to.
        self.pid = None
        self.device = None
        starts = [a for a in api_rows if a["Name"] in ("cuProfilerStart", "cudaProfilerStart")]
        launches = collections.Counter(a.get("Pid") for a in api_rows if a["Name"] in ("cudaGraphLaunch", "cuGraphLaunch"))
        if starts:
            self.pid = starts[0].get("Pid")
        elif launches:
            self.pid = launches.most_common(1)[0][0]
        if self.pid is not None:
            api_rows = [a for a in api_rows if a.get("Pid") == self.pid]
            nvtx_rows = [r for r in nvtx_rows if r.get("PID", self.pid) == self.pid]
            graph_corr = {int(fnum(a, "CorrID", "CorrId")) for a in api_rows if a["Name"] in ("cudaGraphLaunch", "cuGraphLaunch")}
            votes = collections.Counter(r.get("Device", "") for r in gpu_rows if int(fnum(r, "CorrId", "CorrID")) in graph_corr)
            if votes:
                self.device = votes.most_common(1)[0][0]
                gpu_rows = [r for r in gpu_rows if r.get("Device", "") == self.device]
        self.api = {}
        self.graph_calls = []
        for a in api_rows:
            c = int(fnum(a, "CorrID", "CorrId"))
            rec = {"name": a["Name"], "start": fnum(a, "Start (ns)"), "tid": a.get("Tid", ""), "corr": c}
            self.api[c] = rec
            if rec["name"] in ("cudaGraphLaunch", "cuGraphLaunch"):
                self.graph_calls.append(rec)
        self.rows = []
        for r in gpu_rows:
            name = r["Name"]
            kind = "kernel" if not name.startswith("[CUDA") else ("memcpy" if "memcpy" in name else "memset")
            self.rows.append({"start": fnum(r, "Start (ns)"), "dur": fnum(r, "Duration (ns)"), "corr": int(fnum(r, "CorrId", "CorrID")),
                              "strm": r.get("Strm", ""), "name": name, "kind": kind, "device": r.get("Device", ""), "bytes_mb": fnum(r, "Bytes (MB)")})
        self.rows.sort(key=lambda x: x["start"])
        self.ranges = collections.defaultdict(list)    # tid -> [(start, end, name, lvl)]
        for r in nvtx_rows:
            self.ranges[r["TID"]].append((fnum(r, "Start (ns)"), fnum(r, "End (ns)"), r["Name"].lstrip(":"), int(fnum(r, "Lvl"))))
        for v in self.ranges.values():
            v.sort()
        self.range_starts = {t: [x[0] for x in v] for t, v in self.ranges.items()}
        self.has_nvtx = bool(self.ranges)
        self._attach_api()

    def chain(self, tid, t):
        """NVTX ranges on thread tid that contain time t, outermost first."""
        v = self.ranges.get(tid, [])
        i = bisect.bisect_right(self.range_starts.get(tid, []), t)
        hit = [x for x in v[max(0, i - 600):i] if x[0] <= t <= x[1]]
        return [x[2] for x in sorted(hit, key=lambda x: x[3])]

    def _attach_api(self):
        by_corr = collections.defaultdict(list)
        for r in self.rows:
            by_corr[r["corr"]].append(r)
        # orphan rows: CorrId 0 or a CorrId without an API row
        orphans = sorted([r for r in self.rows if r["corr"] == 0 or r["corr"] not in self.api], key=lambda x: x["start"])
        groups, cur = [], []
        for r in orphans:
            if cur and r["start"] - max(x["start"] + x["dur"] for x in cur) > ORPHAN_GAP_US * 1e3:
                groups.append(cur)
                cur = []
            cur.append(r)
        if cur:
            groups.append(cur)
        # A graph call that left no correlated GPU row is the call of an orphan replay. The GPU runs the replays in launch order and the
        # orphan (draft) graph runs right before the next correlated graph (verify), so pair each orphan group with the latest unused
        # such call issued before that next graph's own call. (Pairing "in order" shifts by one whenever the first replay's call
        # predates the capture window.)
        unmatched = sorted([c for c in self.graph_calls if c["corr"] not in by_corr], key=lambda c: c["start"])
        anchors = sorted([(rows[0]["start"], self.api[c]["start"]) for c, rows in by_corr.items()
                          if c in self.api and self.api[c]["name"] in ("cudaGraphLaunch", "cuGraphLaunch")])
        anchor_starts = [x[0] for x in anchors]
        for g in groups:
            g_end = max(x["start"] + x["dur"] for x in g)
            k = bisect.bisect_left(anchor_starts, g_end - 1)
            limit = anchors[k][1] if k < len(anchors) else float("inf")
            cand = [c for c in unmatched if c["start"] < limit]
            if not cand:
                continue
            call = cand[-1]
            unmatched.remove(call)
            for r in g:
                r["corr"] = call["corr"]
                r["orphan"] = True
        by_corr = collections.defaultdict(list)
        for r in self.rows:
            by_corr[r["corr"]].append(r)
        self.launches = []
        for c, rows in by_corr.items():
            call = self.api.get(c)
            rows.sort(key=lambda x: x["start"])
            L = {"corr": c, "rows": rows, "n": len(rows), "start": rows[0]["start"], "end": max(x["start"] + x["dur"] for x in rows),
                 "api": call["name"] if call else "", "api_start": call["start"] if call else None,
                 "tid": call["tid"] if call else "", "graph": bool(call) and call["name"] in ("cudaGraphLaunch", "cuGraphLaunch"),
                 "orphan": any(x.get("orphan") for x in rows)}
            L["chain"] = self.chain(L["tid"], L["api_start"]) if call and self.has_nvtx else []
            self.launches.append(L)
        self.launches.sort(key=lambda x: x["start"])


def union(iv):
    iv = sorted(iv)
    tot, cs, ce = 0.0, None, None
    for s, e in iv:
        if ce is None or s > ce:
            if ce is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return tot + (ce - cs if ce is not None else 0.0)


def stage_of(chain):
    """Innermost forward-stage span in an NVTX chain: step[..], draft, draft_extend (draft_extend wins over its inner step[DRAFT])."""
    names = [c for c in chain if STAGE_RE.match(c)]
    if not names:
        return ""
    if "draft_extend" in names:
        return "draft_extend"
    return names[-1]


def stage_key(label):
    if label.startswith("step[VERIFY"):
        return "verify"
    if label.startswith("step[EXTEND"):
        return "extend"
    if label.startswith("step[DRAFT"):
        return "draft_extend"
    return label


# ----------------------------------------------------------------------------------------------- kernel families
FAMILIES = [
    # trtllm-gen fused MoE (NVFP4 bmm), routing and finalize kernels
    ("moe", r"^bmm_E2m1|^bmm_Bfloat16_E2m1|moe::dev::(finalize|routing)|routingIndices|moe_.*(align|sum|topk)|grouped_gemm(?!a)"),
    # RMSNorm / layernorm kernels, mHC hyper-connection combine kernels (checked before the GEMM family: "grouped_gemma_rmsnorm" is a norm)
    ("norm_hc", r"hc_combine|rmsnorm|layer_norm|rms_norm|fused_add_rms|norm_kernel|grouped_gemma_rmsnorm|flashinfernorm|normkern|triton_poi_fused_mean_mul_sigmoid"),
    # dense projections: cuBLAS/nvjet, SGLang CUTLASS split-K dense GEMM, TGV GEMM, trtllm-gen dense bmm
    ("gemm_dense", r"^bmm_|nvjet|dense_bf16_gemm|TgvGemm|splitKreduce|cutlass_kernel_.*gemm|gemv|Gemm"),
    # full-attention layers: trtllm fmha (decode/verify), triton sparse GQA/QSA prefill, top-k selection, KV prep/store;
    # the unnamed CuTe-DSL `kernel_kernel` shows up once per full-attention layer
    ("attn_full", r"fmha|_sparse_gqa|fast_topk|_qsa_|_pack_qsa|fused_qk_rmsnorm_rope|flash_attn|FlashAttn|decode_attention|extend_attention|^kernel_kernel$|store_kvcache|_compact_kv|_fa2_valid"),
    # gated-delta-net (linear attention) layers: flashinfer GDN decode/chunk kernels, causal conv, state commit/replay
    ("gdn_linear_attn", r"gdn|gated_delta|chunked|causal_conv1d|fused_qkvzba|mamba|_fused_recurrent|l2norm|delta|fused_sigmoid_gating|conv_depthwise2d|_qwen4_verify_conv|replay_state"),
    ("act_quant", r"act_and_mul|silu|NVFP4Quantize|quantiz|fp4|swiglu|_fused_gate_sigmoid|sigmoid_mul"),
    ("spec_sampling_logits", r"Speculative|speculative|_simulated_accept|_verify_commit|build_chain_tree|_prepare_draft|assign_draft|draft_graph_metadata|_draft_topk1|top_?k_?top_?p|sampling|argmax|SoftMax|softmax|softcap|_qwen4_ngram"),
    ("allreduce_comm", r"allreduce|nccl|oneshot|twoshot|multimem"),
    ("copy_index_misc", r"elementwise|index|Index|gather|scatter|copy|fill|Cat|embedding|_small_copy|cub::|CUDA mem|reduce_kernel|scan|compute_position|alloc_extend|write_req"),
]


def family(name):
    for fam, pat in FAMILIES:
        if re.search(pat, name):
            return fam
    return "other"


# ----------------------------------------------------------------------------------------------- iterations
def iterations(cap):
    """List of scheduler iterations: complete run_batch ranges plus the cut leading/trailing parts of a capture range."""
    sched_tid = max(cap.ranges, key=lambda t: sum(1 for x in cap.ranges[t] if x[2] == "scheduler.run_batch"), default=None)
    rbs = sorted(x for x in cap.ranges.get(sched_tid, []) if x[2] == "scheduler.run_batch") if sched_tid else []
    its = [{"start": s, "end": e, "partial": False, "tid": sched_tid} for s, e, _, _ in rbs]
    t_min = min([l["start"] for l in cap.launches] + [l["api_start"] for l in cap.launches if l["api_start"]] or [0])
    t_max = max([l["end"] for l in cap.launches] or [0])
    if rbs:
        its.insert(0, {"start": t_min - 1, "end": rbs[0][0], "partial": True, "tid": sched_tid})
        its.append({"start": rbs[-1][1], "end": t_max + 1, "partial": True, "tid": sched_tid})
    return its


def assign(cap, its):
    starts = [i["start"] for i in its]
    for i in its:
        i["launches"] = []
    other = []
    for l in cap.launches:
        t = l["api_start"] if l["api_start"] is not None else l["start"]
        k = bisect.bisect_right(starts, t) - 1
        if 0 <= k < len(its) and t <= its[k]["end"] and l["tid"] in (its[k]["tid"], ""):
            its[k]["launches"].append(l)
        else:
            other.append(l)
    return other


def describe(it):
    """Kind and sizes of an iteration from its NVTX stage labels."""
    labels = [stage_of(l["chain"]) for l in it["launches"]]
    labels = [x for x in labels if x]
    kinds = {stage_key(x) for x in labels}
    bs = toks = None
    for x in labels:
        if x.startswith("step[VERIFY") or x.startswith("step[EXTEND"):
            m = BS_RE.search(x)
            bs = int(m.group(1)) if m else bs
            m = TOKS_RE.search(x)
            toks = int(m.group(1)) if m else toks
    if "extend" in kinds:
        kind = "prefill"
    elif "verify" in kinds:
        kind = "decode"
    elif kinds:
        kind = "partial-" + "+".join(sorted(kinds))
    else:
        kind = "none"
    return kind, bs, toks


def positional_label(it):
    """Label eager launches that sit outside every stage span by their position between the stage launches of the same pass:
    before the first stage = 'pre', after verify = 'verify_post' (accept/commit/mamba-state scatter), after extend = 'extend_post',
    after draft_extend = 'post'."""
    order = sorted(it["launches"], key=lambda x: x["start"])
    last = ""
    for l in order:
        lab = stage_key(stage_of(l["chain"])) if l["chain"] else ""
        if lab:
            last = lab
            l["label"] = lab
        else:
            l["label"] = {"": "pre", "verify": "verify_post", "extend": "extend_post", "draft_extend": "post", "draft": "between_stages"}.get(last, "post")
    return order


def segments(it):
    """Consecutive launches of one iteration with the same label -> list of groups in GPU order."""
    out = []
    for l in positional_label(it):
        if out and out[-1]["label"] == l["label"]:
            out[-1]["launches"].append(l)
        else:
            out.append({"label": l["label"], "launches": [l]})
    for g in out:
        rows = [r for l in g["launches"] for r in l["rows"]]
        g["rows"] = rows
        g["n"] = len(rows)
        g["graphs"] = [l for l in g["launches"] if l["graph"]]
        g["start"] = min(r["start"] for r in rows)
        g["end"] = max(r["start"] + r["dur"] for r in rows)
        g["busy"] = union([(r["start"], r["start"] + r["dur"]) for r in rows])
    return out


def stage_totals(it):
    """Per label: GPU span (first kernel start -> last kernel end), busy time, rows, graph rows and graph replay span."""
    positional_label(it)
    by = collections.defaultdict(lambda: {"rows": [], "graph_rows": []})
    for l in it["launches"]:
        by[l["label"]]["rows"] += l["rows"]
        if l["graph"]:
            by[l["label"]]["graph_rows"] += l["rows"]
        if l["label"] in ("verify", "verify_post"):
            by["verify+post"]["rows"] += l["rows"]
    out = {}
    for lab, d in by.items():
        r = d["rows"]
        out[lab] = {"n": len(r), "span_ms": (max(x["start"] + x["dur"] for x in r) - min(x["start"] for x in r)) / 1e6,
                    "busy_ms": union([(x["start"], x["start"] + x["dur"]) for x in r]) / 1e6,
                    "graph_n": len(d["graph_rows"]),
                    "graph_span_ms": ((max(x["start"] + x["dur"] for x in d["graph_rows"]) - min(x["start"] for x in d["graph_rows"])) / 1e6) if d["graph_rows"] else 0.0}
    return out


EXPECTED = {"decode": {"draft", "verify", "draft_extend"}, "prefill": {"extend", "draft_extend"}}


def is_complete(it, kind):
    """A capture range cuts the first and last scheduler iteration: its run_batch range is then incomplete. The pass is still usable
    when every stage span of its kind is present and its graph replays carry their full kernel counts (checked by the caller)."""
    present = {stage_key(stage_of(l["chain"])) for l in it["launches"] if l["chain"]}
    return kind in EXPECTED and EXPECTED[kind] <= present


# ----------------------------------------------------------------------------------------------- NVTX-free classification
def classify_no_nvtx(cap):
    """Label each graph replay without NVTX: verify = the biggest replay, draft = the replay right before it, draft_extend = right after,
    prefill segment = a replay in a run of >= 8 replays of equal size on different streams."""
    graphs = [l for l in cap.launches if l["graph"]]
    if not graphs:
        return {}
    big = max(l["n"] for l in graphs)
    lab = {}
    for i, l in enumerate(graphs):
        if l["n"] >= 0.8 * big and big >= 200:
            lab[l["corr"]] = "verify"
            if i > 0 and l["corr"] != graphs[i - 1]["corr"]:
                lab.setdefault(graphs[i - 1]["corr"], "draft")
            if i + 1 < len(graphs):
                lab.setdefault(graphs[i + 1]["corr"], "draft_extend")
    sizes = collections.Counter(l["n"] for l in graphs if l["corr"] not in lab)
    for l in graphs:
        if l["corr"] not in lab and sizes[l["n"]] >= 8:
            lab[l["corr"]] = "prefill_segment"
    return lab


# ----------------------------------------------------------------------------------------------- output
def fmt(ns):
    return f"{ns / 1e6:8.3f}"


def short(n, w=64):
    n = re.sub(r"\s+", " ", n)
    return n if len(n) <= w else n[: w - 1] + "~"


def print_iteration(idx, it, show_families):
    kind, bs, toks = describe(it)
    segs = segments(it)
    rows = [r for l in it["launches"] for r in l["rows"]]
    if not rows:
        return
    span = max(r["start"] + r["dur"] for r in rows) - min(r["start"] for r in rows)
    busy = union([(r["start"], r["start"] + r["dur"]) for r in rows])
    print(f"\n[{idx}] {kind}{' (run_batch cut by the capture window)' if it['partial'] else ''}  bs={bs} toks={toks}  GPU span {fmt(span)} ms  busy {fmt(busy)} ms  "
          f"{len(rows)} rows in {len(it['launches'])} launches ({sum(1 for l in it['launches'] if l['graph'])} graph replays)")
    for g in segs:
        if len(g["graphs"]) <= 3:
            gr = ", ".join(f"graph n={l['n']}{' (orphan CorrId 0)' if l['orphan'] else ''} {fmt(l['end'] - l['start']).strip()} ms" for l in g["graphs"])
        else:
            hist = collections.Counter(l["n"] for l in g["graphs"])
            gr = f"{len(g['graphs'])} graph replays (" + ", ".join(f"{c}x n={n}" for n, c in sorted(hist.items(), key=lambda kv: -kv[1])[:5]) + ")"
        kern = [r for r in g["rows"] if r["kind"] == "kernel"]
        first = "; ".join(short(r["name"], 34) for r in kern[:3])
        print(f"    {g['label']:<22} rows={g['n']:5d} span={fmt(g['end'] - g['start'])} busy={fmt(g['busy'])} ms  {gr or 'eager'}  | {first}")
    if show_families:
        fam = collections.defaultdict(lambda: [0, 0.0])
        for r in rows:
            f = family(r["name"])
            fam[f][0] += 1
            fam[f][1] += r["dur"]
        print("    families: " + ", ".join(f"{k}={v[0]}x/{v[1] / 1e6:.3f}ms" for k, v in sorted(fam.items(), key=lambda kv: -kv[1][1])))


def report_no_nvtx(cap, show):
    """Forward passes from the graph replays alone (no NVTX): decode round = [draft, verify, draft_extend] replays in GPU order;
    prefill pass = a run of equal-sized breakable-graph segments (closed by a GPU gap > 2 ms or by the next verify graph)."""
    lab = classify_no_nvtx(cap)
    graphs = sorted([l for l in cap.launches if l["graph"]], key=lambda l: l["start"])
    ms = lambda l: (l["end"] - l["start"]) / 1e6 if l else float("nan")
    rounds = []
    for i, l in enumerate(graphs):
        if lab.get(l["corr"]) == "verify":
            d = graphs[i - 1] if i > 0 and lab.get(graphs[i - 1]["corr"]) == "draft" else None
            e = graphs[i + 1] if i + 1 < len(graphs) and lab.get(graphs[i + 1]["corr"]) == "draft_extend" else None
            rounds.append((d, l, e))
    print(f"  {len(rounds)} decode rounds from graph order alone; graph replay ms (kernel rows):")
    for d, v, e in rounds[:show]:
        print(f"    draft {ms(d):6.3f} ({d['n'] if d else 0:3d})   verify {ms(v):7.3f} ({v['n']:4d})   draft_extend {ms(e):6.3f} ({e['n'] if e else 0:3d})   "
              f"round span {(max(x['end'] for x in (d, v, e) if x) - min(x['start'] for x in (d, v, e) if x)) / 1e6:7.3f} ms")
    if rounds:
        med = lambda xs: statistics.median(x for x in xs if x == x)
        print(f"    medians: draft {med([ms(d) for d, _, _ in rounds]):.3f}  verify {med([ms(v) for _, v, _ in rounds]):.3f}  draft_extend {med([ms(e) for _, _, e in rounds]):.3f} ms")
    passes, cur = [], []
    for l in graphs:
        if lab.get(l["corr"]) == "prefill_segment":
            if cur and l["start"] - cur[-1]["end"] > 2e6:
                passes.append(cur)
                cur = []
            cur.append(l)
        elif cur:
            passes.append(cur)
            cur = []
    if cur:
        passes.append(cur)
    small = [p for p in passes if len(p) < 8]
    passes = [p for p in passes if len(p) >= 8]
    print(f"  {len(passes)} prefill passes (runs of >= 8 equal-sized breakable-graph segments; {len(small)} shorter runs = draft-prefill segments):")
    for p in passes[:show]:
        print(f"    {len(p)} segments x {statistics.mode(l['n'] for l in p)} kernels, span {(p[-1]['end'] - p[0]['start']) / 1e6:.3f} ms, segments' own GPU time {sum(l['end'] - l['start'] for l in p) / 1e6:.3f} ms")


def check_rules(cap):
    """Cross-tab of the NVTX stage label of every graph replay against the NVTX-free size/order rule."""
    rule = classify_no_nvtx(cap)
    tab = collections.Counter()
    for l in cap.launches:
        if l["graph"]:
            tab[(stage_key(stage_of(l["chain"])) or "(no span)", rule.get(l["corr"], "?"))] += 1
    print("  NVTX stage label  ->  size/order rule : replays")
    for (nv, r), c in sorted(tab.items()):
        print(f"    {nv:<14} -> {r:<16} : {c}")


def load_fpm_ref(path):
    ref = json.load(open(path))
    return ref


def fpm_decode(ref, bs, cat):
    d = ref.get("decode_by_bs", {}).get(str(bs), {}).get(cat)
    return d["median"] if d else None


def fpm_prefill(ref, bs, toks, k=15):
    """Median FPM `extend` of the k records with the closest token count (batch size ignored: the time follows the tokens)."""
    recs = list(ref.get("prefill_records", []))
    if not recs or toks is None:
        return None
    recs.sort(key=lambda r: abs(r[1] - toks))
    near = recs[:k]
    return statistics.median(r[3] for r in near), statistics.median(r[1] for r in near)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", nargs="*", help="export prefix(es), for example .../nsys/report.1")
    ap.add_argument("--gpu"), ap.add_argument("--api"), ap.add_argument("--nvtx")
    ap.add_argument("--show", type=int, default=3, help="iterations of each kind to print in detail (default 3)")
    ap.add_argument("--families", action="store_true", help="also print the kernel-family totals per printed iteration")
    ap.add_argument("--fpm-ref", help="JSON from nsys_fpm_ref.py (per-bs phase medians of the FPM stream) for the comparison table")
    ap.add_argument("--no-nvtx", action="store_true", help="ignore the NVTX export and classify graph replays by size/order")
    ap.add_argument("--check", action="store_true", help="cross-tab NVTX stage labels against the NVTX-free size/order rule")
    ap.add_argument("--json", help="write the per-iteration stage table to this file")
    args = ap.parse_args()

    sources = [(p, f"{p}_cuda_gpu_trace.csv", f"{p}_cuda_api_trace.csv", f"{p}_nvtx_pushpop_trace.csv") for p in args.prefix]
    if args.gpu:
        sources.append((args.gpu, args.gpu, args.api, args.nvtx))
    ref = load_fpm_ref(args.fpm_ref) if args.fpm_ref else None
    table = []
    for name, g, a, n in sources:
        cap = Capture(read_csv(g), read_csv(a), [] if args.no_nvtx else (read_csv(n) if (name == g and exists(n)) else [] if name == g else load_nvtx(name)))
        kernels = sum(1 for r in cap.rows if r["kind"] == "kernel")
        if cap.pid is not None:
            print(f"\n(rank 0 = process {cap.pid}, device {cap.device!r}: only that process's API/NVTX rows and that device's GPU rows are used)")
        print(f"\n=== {name}: {len(cap.rows)} GPU rows ({kernels} kernels), {len(cap.launches)} launches, "
              f"{sum(1 for l in cap.launches if l['graph'])} graph replays, {sum(1 for l in cap.launches if l['orphan'])} orphan (CorrId 0) replays, "
              f"NVTX={'yes' if cap.has_nvtx else 'no'}")
        if not cap.has_nvtx:
            report_no_nvtx(cap, args.show)
            continue
        if args.check:
            check_rules(cap)
        its = iterations(cap)
        other = assign(cap, its)
        its = [i for i in its if i["launches"]]
        shown = collections.Counter()
        for idx, it in enumerate(its):
            kind, bs, toks = describe(it)
            if shown[kind] < args.show:
                print_iteration(idx, it, args.families)
                shown[kind] += 1
            st = stage_totals(it)
            fam = collections.defaultdict(lambda: [0, 0.0])
            for l in it["launches"]:
                for r in l["rows"]:
                    f = family(r["name"])
                    fam[f][0] += 1
                    fam[f][1] += r["dur"] / 1e6
            allrows = [r for l in it["launches"] for r in l["rows"]]
            table.append({"gpu_start_ns": min(r["start"] for r in allrows), "gpu_end_ns": max(r["start"] + r["dur"] for r in allrows),
                          "busy_ms": round(union([(r["start"], r["start"] + r["dur"]) for r in allrows]) / 1e6, 4),
                          "report": name, "idx": idx, "kind": kind, "families": {k: {"rows": v[0], "ms": round(v[1], 4)} for k, v in fam.items()}, "partial": not (not it["partial"] or is_complete(it, kind)), "bs": bs, "toks": toks, "stages": st,
                          "run_batch_cut": it["partial"]})
        oth_rows = sum(l["n"] for l in other)
        print(f"\n  {oth_rows} GPU rows outside any scheduler.run_batch iteration (get_next_batch_to_run / process_batch_result copies etc.)")

    if not table:
        return
    complete = [t for t in table if not t["partial"]]
    dec = [t for t in complete if t["kind"] == "decode"]
    pre = [t for t in complete if t["kind"] == "prefill"]
    print("\n=== decode rounds (complete iterations), GPU ms per stage: graph-only | whole stage span (eager prep + graph + eager post)")
    print(f"{'bs':>3} {'n':>3}  {'draft graph':>11} {'draft span':>11} | {'verify graph':>12} {'verify span':>12} {'verify+post':>12} | {'dext graph':>10} {'dext span':>10}" +
          ("  || FPM draft / verify / dext (median ms)" if ref else ""))
    by_bs = collections.defaultdict(list)
    for t in dec:
        by_bs[t["bs"]].append(t)
    for bs, ts in sorted(by_bs.items(), key=lambda kv: (kv[0] is None, kv[0])):
        def med(stage, key):
            v = [t["stages"][stage][key] for t in ts if stage in t["stages"]]
            return statistics.median(v) if v else float("nan")
        line = (f"{bs!s:>3} {len(ts):>3}  {med('draft', 'graph_span_ms'):11.3f} {med('draft', 'span_ms'):11.3f} | {med('verify', 'graph_span_ms'):12.3f} "
                f"{med('verify', 'span_ms'):12.3f} {med('verify+post', 'span_ms'):12.3f} | {med('draft_extend', 'graph_span_ms'):10.3f} {med('draft_extend', 'span_ms'):10.3f}")
        if ref:
            line += f"  || {fpm_decode(ref, bs, 'eagle_draft')} / {fpm_decode(ref, bs, 'target_verify')} / {fpm_decode(ref, bs, 'eagle_draft_extend')}"
        print(line)
    ordered = sorted((t for t in table if t["kind"] in ("decode", "prefill")), key=lambda t: (t["report"], t["gpu_start_ns"]))
    gaps = [b["gpu_start_ns"] - a["gpu_end_ns"] for a, b in zip(ordered, ordered[1:]) if a["report"] == b["report"]]
    if gaps:
        print(f"\n  GPU idle between consecutive forward passes: median {statistics.median(gaps) / 1e3:.0f} us, p90 {sorted(gaps)[int(0.9 * len(gaps))] / 1e3:.0f} us "
              f"(negative = the next pass's first kernel overlaps the previous pass's tail: overlap scheduler)")
    if pre:
        print("\n=== prefill passes (complete iterations): step[EXTEND] (target) and draft_extend (draft prefill), GPU ms")
        for t in pre:
            s = t["stages"]
            tot = (max(s.get("extend", {}).get("span_ms", 0), 0), s.get("draft_extend", {}).get("span_ms", 0))
            ex = s.get("extend", {})
            line = (f"  bs={t['bs']} toks={t['toks']}: extend span {tot[0]:8.3f} ms, kernels busy {ex.get('busy_ms', 0):7.3f} ms "
                    f"({ex.get('n', 0)} rows, {ex.get('graph_n', 0)} inside graph segments); draft prefill span {tot[1]:7.3f} ms, busy {s.get('draft_extend', {}).get('busy_ms', 0):6.3f} ms")
            if tot[0] > 1.5 * max(ex.get("busy_ms", 0), 1e-9):
                line += "  [launch-bound under nsys: use busy, not span]"
            if ref:
                f = fpm_prefill(ref, t["bs"], t["toks"])
                if f:
                    line += f"  || FPM extend {f[0]:.3f} ms (median of the 15 nearest records, {f[1]:.0f} tokens)"
            print(line)
    if args.families:
        def fam_table(items, title):
            if not items:
                return
            names = sorted({f for t in items for f in t["families"]}, key=lambda f: -statistics.median(t["families"].get(f, {"ms": 0})["ms"] for t in items))
            print(f"\n=== {title}: kernel family -> rows, summed kernel time ms (median over {len(items)} passes)")
            tot = statistics.median(sum(v["ms"] for v in t["families"].values()) for t in items)
            for f in names:
                rows = statistics.median(t["families"].get(f, {"rows": 0})["rows"] for t in items)
                ms = statistics.median(t["families"].get(f, {"ms": 0})["ms"] for t in items)
                print(f"    {f:<22} rows={rows:7.0f}  {ms:9.3f} ms  {100 * ms / tot:5.1f}%")
            print(f"    {'total':<22} {'':>12}  {tot:9.3f} ms")
        for bs in sorted({t['bs'] for t in dec}, key=lambda x: (x is None, x)):
            fam_table([t for t in dec if t["bs"] == bs], f"decode rounds bs={bs}")
        fam_table(pre, "prefill passes")
    if args.json:
        json.dump(table, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
