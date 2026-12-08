# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One TRT-LLM fake-rank step-time session on one GPU: rank 0 of a k-GPU layout, collectives stubbed.

Where it runs
    In a TRT-LLM image, started by path: ``python3 <dir>/trtllm_fake_rank_session.py <flags> 2>&1 | tee LOG``.
    AISim is not installed there. The module imports the standard library, TRT-LLM and its sibling
    ``trtllm_fake_rank_*`` modules, found because Python puts the directory of a script started by path on
    ``sys.path`` (not with ``-I``, ``-P`` or ``-m``).

What it does
    1. Reads the layout (``--layout tep4``, or ``--world-size``, ``--attention``, ``--moe-tp``, ``--moe-ep``), the
       engine settings (``--engine-config``: the keyword arguments of ``tensorrt_llm.LLM``, YAML or JSON, without
       parallel sizes) and the plan (``--plan``: the workloads, JSON).
    2. Sets ``TLLM_WORKER_USE_SINGLE_PROCESS=1`` (the executor must run in this process, where the shim is) and
       ``TLLM_LOG_LEVEL=INFO`` (``print_iter_log`` lines are INFO), refusing contrary values, and turns
       ``print_iter_log`` on.
    3. Installs the shim (``trtllm_fake_rank_shim.install``), builds the LLM and runs the workloads.
    4. Prints a ``[bench] {json}`` marker at every workload boundary, interleaved with TRT-LLM's
       ``[metrics] iter = ...`` lines on the same output, so steps are attributed to workloads by log order.
       ``events.jsonl`` mirrors the markers; ``session-manifest.json`` records the layout, the TRT-LLM build, the
       engine settings, the plan and the stub audit.

Workloads (``{"workloads": [...]}``):
    ``batch``   ``{"kind": "batch", "batches": [...], "isl": N, "osl": M}``: b requests at once, awaited.
    ``closed``  ``{"kind": "closed", "concurrency": C, "requests": N, "isl": N, "osl": M}``: a closed loop.
    ``mixed``   ``{"kind": "mixed", "g": [...], "p": [...], "reps": R, "isl_dec": N, "osl_dec": M, "pair_isl": N2,
                "pair_reps": R2}``: per g, g background decoders, then single prompts of each length P (one output
                token) injected one at a time, giving steps of one prefill beside g decodes; then pairs of
                ``pair_isl`` prompts; the decoders are aborted at the end. ``settle_s`` (default 3 + 0.12 g) is the
                wait for the decoders' own prefill.
    ``profile`` ``{"kind": "profile", "on": true}``: cudaProfilerStart/Stop for ``nsys --capture-range``.
Prompts are random token ids from ``--token-id-range`` (default: 1000 up to the config's vocabulary size), seeded.

Exit codes: 0 done and audited, 2 refused before the engine ran, 3 refused or failed audit after it started.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import secrets
import socket
import sys
import time
from pathlib import Path
from typing import Any

import trtllm_fake_rank_collectives as collectives
import trtllm_fake_rank_shim as shim
from trtllm_fake_rank_collectives import FakeRankRefusal, StubAudit
from trtllm_fake_rank_layout import FakeRankLayout, LayoutError

MARKER = "[bench] "
# LLM keyword arguments that would contradict the layout given on the command line.
PARALLEL_KEYS = frozenset(
    {
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "context_parallel_size",
        "moe_tensor_parallel_size",
        "moe_expert_parallel_size",
        "moe_cluster_parallel_size",
        "enable_attention_dp",
        "gpus_per_node",
    }
)
INFO_LEVELS = frozenset({"INFO", "DEBUG", "VERBOSE", "TRACE"})
WORKLOAD_KEYS = {
    "batch": ("batches", "isl", "osl"),
    "closed": ("concurrency", "requests", "isl", "osl"),
    "mixed": ("g", "p", "reps", "isl_dec", "osl_dec"),
    "profile": ("on",),
}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint directory (or Hugging Face id)")
    parser.add_argument("--engine-config", required=True, type=Path, help="tensorrt_llm.LLM keyword arguments")
    parser.add_argument("--plan", required=True, type=Path, help='{"workloads": [...]}')
    parser.add_argument("--out", required=True, type=Path, help="new or empty output directory")
    parser.add_argument("--layout", help="tp<k>, tep<k> or dep<k>; or give the four sizes below")
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--attention", choices=("tp", "dp"))
    parser.add_argument("--moe-tp", type=int)
    parser.add_argument("--moe-ep", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--token-id-range", type=int, nargs=2, metavar=("LOW", "HIGH"))
    parser.add_argument(
        "--allow-unverified-trtllm",
        action="store_true",
        help="run on a TRT-LLM build not in VERIFIED_TRTLLM (to verify it); the provenance records it",
    )
    return parser.parse_args(argv)


def layout_from_args(args: argparse.Namespace) -> FakeRankLayout:
    sizes = (args.world_size, args.attention, args.moe_tp, args.moe_ep)
    if args.layout is not None:
        if any(value is not None for value in sizes):
            raise LayoutError("give --layout or the sizes, not both")
        return FakeRankLayout.from_name(args.layout)
    if any(value is None for value in sizes):
        raise LayoutError("give --layout, or all of --world-size, --attention, --moe-tp and --moe-ep")
    return FakeRankLayout(
        world_size=args.world_size, attention_dp=args.attention == "dp", moe_tp=args.moe_tp, moe_ep=args.moe_ep
    )


def load_mapping(path: Path) -> dict[str, Any]:
    text = path.read_text()
    if path.suffix == ".json":
        value = json.loads(text)
    else:
        import yaml

        value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a mapping")
    return value


def check_engine_config(config: dict[str, Any]) -> dict[str, Any]:
    clash = sorted(PARALLEL_KEYS & set(config))
    if clash:
        raise LayoutError(f"the engine config sets {clash}; the layout comes from the command line")
    if config.get("print_iter_log") is False:
        raise ValueError("print_iter_log must stay on: the step times are its lines")
    return {**config, "print_iter_log": True}


def check_plan(plan: dict[str, Any]) -> list[dict[str, Any]]:
    workloads = plan.get("workloads")
    if not isinstance(workloads, list) or not workloads:
        raise ValueError("the plan needs a non-empty workloads list")
    for index, workload in enumerate(workloads):
        kind = workload.get("kind") if isinstance(workload, dict) else None
        if kind not in WORKLOAD_KEYS:
            raise ValueError(f"workload {index}: unknown kind {kind!r}")
        missing = [key for key in WORKLOAD_KEYS[kind] if key not in workload]
        if missing:
            raise ValueError(f"workload {index} ({kind}) lacks {missing}")
    return workloads


def set_environment(env: dict[str, str]) -> None:
    """Set the variables the session needs in ``env``, refusing contrary values. Before TRT-LLM is imported."""
    single = env.setdefault("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    if single != "1":
        raise ValueError(f"TLLM_WORKER_USE_SINGLE_PROCESS={single}: the executor must run in this process")
    level = env.setdefault("TLLM_LOG_LEVEL", "INFO")
    if level.upper() not in INFO_LEVELS:
        raise ValueError(f"TLLM_LOG_LEVEL={level} hides the print_iter_log lines")


def vocabulary_range(model: str) -> tuple[int, int]:
    config_path = Path(model) / "config.json"
    if not config_path.is_file():
        raise ValueError(f"{config_path} not found: give --token-id-range")
    config = json.loads(config_path.read_text())
    vocab = config.get("vocab_size") or (config.get("text_config") or {}).get("vocab_size")
    if not isinstance(vocab, int) or vocab < 2:
        raise ValueError(f"{config_path} has no vocab_size: give --token-id-range")
    return (min(1000, vocab // 2), vocab)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Session:
    def __init__(self, out: Path, audit: StubAudit) -> None:
        self.out = out
        self.audit = audit
        self.events = (out / "events.jsonl").open("x")

    def mark(self, **fields: Any) -> None:
        fields["t"] = time.time()
        line = json.dumps(fields, default=str)
        self.events.write(line + "\n")
        self.events.flush()
        print(MARKER + line, flush=True)


async def run_workloads(llm: Any, session: Session, workloads: list[dict[str, Any]], prompt, sampling) -> None:
    async def one(n_in: int, n_out: int) -> int:
        result = await llm.generate_async(prompt(n_in), sampling(n_out))
        return len(result.outputs[0].token_ids)

    def refused() -> bool:
        return any(name.startswith("refused:") for name in session.audit.snapshot())

    for index, w in enumerate(workloads):
        kind = w["kind"]
        try:
            if kind == "batch":
                for b in w["batches"]:
                    session.mark(phase="begin", wl=index, kind="batch", batch=b, isl=w["isl"], osl=w["osl"])
                    tokens = await asyncio.gather(*[one(w["isl"], w["osl"]) for _ in range(b)])
                    session.mark(phase="end", wl=index, kind="batch", batch=b, tokens=sum(tokens))
            elif kind == "closed":
                session.mark(
                    phase="begin", wl=index, kind="closed", concurrency=w["concurrency"], requests=w["requests"],
                    isl=w["isl"], osl=w["osl"],
                )  # fmt: skip
                issued = done = 0

                async def lane() -> None:
                    nonlocal issued, done
                    while issued < w["requests"]:
                        issued += 1
                        await one(w["isl"], w["osl"])
                        done += 1

                await asyncio.gather(*[lane() for _ in range(w["concurrency"])])
                session.mark(phase="end", wl=index, kind="closed", done=done)
            elif kind == "mixed":
                await run_mixed(llm, session, index, w, one, prompt, sampling)
            else:
                import torch

                cudart = torch.cuda.cudart()
                (cudart.cudaProfilerStart if w["on"] else cudart.cudaProfilerStop)()
                session.mark(phase="profile", wl=index, on=w["on"])
        except Exception as error:
            session.mark(phase="error", wl=index, err=repr(error)[:2000])
        if refused():
            raise FakeRankRefusal(f"a collective without a stand-in was called: {session.audit.snapshot()}")
        await asyncio.sleep(2.0)  # an idle gap separates workloads in the iteration log


async def run_mixed(llm, session, index, w, one, prompt, sampling) -> None:
    for g in w["g"]:
        session.mark(phase="begin", wl=index, kind="mixed", g=g, isl=w["isl_dec"], osl=w["osl_dec"])
        handles = [llm.generate_async(prompt(w["isl_dec"]), sampling(w["osl_dec"])) for _ in range(g)]
        await asyncio.sleep(w.get("settle_s", 3.0 + 0.12 * g))
        for p in w["p"]:
            for rep in range(w["reps"]):
                session.mark(phase="inject", wl=index, g=g, p=p, rep=rep)
                try:
                    await one(p, 1)
                except Exception as error:
                    session.mark(phase="inject_error", wl=index, g=g, p=p, err=repr(error)[:2000])
                await asyncio.sleep(0.15)
        for rep in range(w.get("pair_reps", 0)):
            session.mark(phase="inject", wl=index, g=g, p=2 * w["pair_isl"], rep=rep, pair=True)
            await asyncio.gather(one(w["pair_isl"], 1), one(w["pair_isl"], 1))
            await asyncio.sleep(0.15)
        for handle in handles:
            handle.abort()
        for handle in handles:
            try:
                await asyncio.wait_for(handle.aresult(), 120)
            except Exception:
                pass
        session.mark(phase="end", wl=index, kind="mixed", g=g)
        await asyncio.sleep(2.0)


def stubbed_calls(audit: dict[str, int]) -> int:
    names = {stub.name for stub in collectives.STUBS}
    return sum(count for name, count in audit.items() if name in names)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        layout = layout_from_args(args)
        engine_config = check_engine_config(load_mapping(args.engine_config))
        plan_bytes = args.plan.read_bytes()
        workloads = check_plan(json.loads(plan_bytes))
        low, high = args.token_id_range or vocabulary_range(args.model)
        if not 0 <= low < high:
            raise ValueError(f"empty token id range [{low}, {high})")
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            raise ValueError(f"{args.out} is not empty: every session writes a fresh directory")
        set_environment(os.environ)
    except (LayoutError, ValueError, OSError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2

    audit = StubAudit()
    session = Session(args.out, audit)
    manifest: dict[str, Any] = {
        "schema": "aisim-trtllm-fake-rank-session/v1",
        "session_id": secrets.token_hex(8),
        "host": socket.gethostname(),
        "model": args.model,
        "layout": layout.to_json(),
        "engine_config": engine_config,
        "plan_sha256": sha256_bytes(plan_bytes),
        "seed": args.seed,
        "token_id_range": [low, high],
        "environment": {k: v for k, v in os.environ.items() if k.startswith(("TLLM", "TRTLLM", "NCCL", "CUDA_VIS"))},
        "started": time.time(),
    }

    def finish(status: str, code: int) -> int:
        manifest.update(status=status, finished=time.time(), stub_audit=audit.snapshot())
        session.mark(phase="done", status=status, stub_audit=manifest["stub_audit"])
        (args.out / "session-manifest.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")
        return code

    try:
        install = shim.install(layout, audit, allow_unverified=args.allow_unverified_trtllm)
    except FakeRankRefusal as error:
        print(f"refused: {error}", file=sys.stderr)
        return finish(f"refused: {error}", 2)
    manifest["install"] = install
    manifest["trtllm_version"] = install["trtllm_version"]
    manifest["trtllm_verified"] = install["trtllm_verified"]
    session.mark(
        phase="engine_start",
        model=args.model,
        layout=layout.to_json(),
        cfg=engine_config,
        trtllm_version=install["trtllm_version"],
        trtllm_verified=install["trtllm_verified"],
        session_id=manifest["session_id"],
        plan_sha256=manifest["plan_sha256"],
    )

    from tensorrt_llm import LLM, SamplingParams

    started = time.time()
    llm = LLM(model=args.model, **engine_config)
    try:
        try:
            capacity = str(llm.get_kv_cache_capacity())
        except Exception as error:
            capacity = repr(error)
        session.mark(phase="engine_up", seconds=round(time.time() - started, 1), kv_capacity=capacity)
        manifest["kv_capacity"] = capacity
        if layout.world_size > 1 and audit.count("dist.get") == 0:
            return finish("refused: the executor did not use the fake distributed layer (built in another process?)", 3)

        rng = random.Random(args.seed)

        def prompt(n: int) -> dict[str, list[int]]:
            return {"prompt_token_ids": [rng.randrange(low, high) for _ in range(n)]}

        def sampling(n: int) -> Any:
            return SamplingParams(max_tokens=n, ignore_eos=True, temperature=0.0)

        try:
            asyncio.run(run_workloads(llm, session, workloads, prompt, sampling))
        except FakeRankRefusal as error:
            print(f"refused: {error}", file=sys.stderr)
            return finish(f"refused: {error}", 3)
        if layout.world_size > 1 and stubbed_calls(audit.snapshot()) == 0:
            return finish("refused: no collective went through a stand-in; the steps did not run under the shim", 3)
        return finish("done", 0)
    finally:
        llm.shutdown()


if __name__ == "__main__":
    sys.exit(main())
