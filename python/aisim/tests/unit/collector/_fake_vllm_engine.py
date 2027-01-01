# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A FAKE vLLM for the tests of the vLLM launcher. No vLLM, no GPU and no process is involved.

``install`` puts a FAKE package ``vllm`` into ``sys.modules`` with the names the launcher imports: the argument parser,
the engine arguments, the config made of them and ``AsyncLLM``. The engine is a task in the event loop of the launcher,
so it runs only while the launcher waits, and one test is always one order of events.

What the engine says goes through the real ``vllmbench_reports.ReportWriter``. Its facts are read from the config the
launcher built, its plan is the one of ``vllmbench_grid`` and its rows are those of ``vllmbench_record``. Every limit
and every time in them is FAKE: typed in, and never measured.

A test steers it through ``World``: ``at`` runs a function at a named moment, ``change`` edits a report before it is
written, and the clock of the driver can be put forward (``World.skip``).
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import enum
import json
import sys
import time
import types
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# The pod holds the runtime files flat in one directory and imports them by their plain names. The directory goes to
# the END of the path so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import selfbench_contract as contract
import vllmbench_engine as engine_block
import vllmbench_grid as grid
import vllmbench_points as points_module
import vllmbench_record as record
import vllmbench_reports as reports
import vllmbench_rules as rules
import vllmbench_timing

VOCAB_SIZE = 1000
BLOCK_TOKENS = 16
# How long a FAKE step takes, in seconds. The steps of a run must fit into the time the run took.
STEP_SECONDS = 2e-6

# The moments of a run, in their order. The engine calls ``World.at[moment]`` with itself, when there is one.
MOMENTS = (
    "parse",
    "config",
    "build",
    "facts",
    "planning",
    "planned",
    "hold",
    "warmup",
    "point:<id>",
    "row:<id>",
    "cleanup",
    "shutdown",
)


class CoreDied(Exception):
    """The FAKE EngineCore ends here."""


@dataclasses.dataclass
class World:
    """What the FAKE vLLM of one launch is and does, and what it was asked."""

    version: str = "0.35.0"
    experts: bool = False
    hybrid: bool = False
    # What ``VllmConfig.gpu_iteration_timing`` says when the iteration details are on.
    gate: bool = True
    # ``VllmConfig.max_concurrent_batches``.
    batches: int = 2
    # Attributes that replace those of the parsed arguments, after the parse.
    arguments: dict[str, Any] = dataclasses.field(default_factory=dict)
    # Run with the config before the launcher gets it.
    edit_config: Callable[[Any], None] | None = None
    at: dict[str, Callable[[Any], None]] = dataclasses.field(default_factory=dict)
    # By kind of report: a function of the rank and the payload that edits the payload.
    change: dict[str, Callable[[int, dict], None]] = dataclasses.field(default_factory=dict)
    # The answers of the model workers, or a function that is called for them: ``None`` for the usual ones.
    probe: Callable[[Any], Any] | None = None

    calls: list = dataclasses.field(default_factory=list)
    engine_args: Any = None
    config: Any = None
    kwargs: dict | None = None
    benchmark: dict | None = None
    engine: Any = None
    # How far the clock of the driver is put forward, in seconds.
    skipped: float = 0.0
    # How often the launcher has read the reports and let the loop run on. The test counts it.
    turns: int = 0

    def moment(self, name: str, core: Any = None) -> None:
        self.calls.append(name)
        if name in self.at:
            self.at[name](core)

    def skip(self, seconds: float) -> None:
        self.skipped += seconds

    def monotonic(self) -> float:
        return time.monotonic() + self.skipped


# ---------------------------------------------------------------------------------------------------------------
# The FAKE arguments and the FAKE config
# ---------------------------------------------------------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    """A FAKE of ``FlexibleArgumentParser``: a flag may be written with underscores."""

    def parse_args(self, args=None, namespace=None):
        return super().parse_args([a.replace("_", "-") if a.startswith("--") else a for a in args], namespace)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    text = (
        ("--model", None),
        ("--served-model-name", None),
        ("--kv-cache-dtype", "auto"),
        ("--compilation-config", "{}"),
        ("--distributed-executor-backend", None),
        ("--data-parallel-backend", "mp"),
        ("--scheduler-cls", None),
        ("--worker-cls", "auto"),
        ("--worker-extension-cls", ""),
        ("--speculative-config", None),
        ("--moe-backend", None),
        ("--reasoning-parser", None),
    )
    for flag, default in text:
        parser.add_argument(flag, default=default)
    numbers = (
        ("--tensor-parallel-size", 1),
        ("--pipeline-parallel-size", 1),
        ("--data-parallel-size", 1),
        ("--data-parallel-size-local", None),
        ("--data-parallel-rank", None),
        ("--data-parallel-start-rank", None),
        ("--nnodes", 1),
        ("--max-model-len", None),
        ("--max-num-batched-tokens", None),
        ("--max-num-seqs", None),
        ("--block-size", None),
        ("--distributed-timeout-seconds", None),
        ("--shutdown-timeout", 0),
    )
    for flag, default in numbers:
        parser.add_argument(flag, type=int, default=default)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--device-ids", type=int, nargs="+", default=None)
    switches = (
        ("--enable-expert-parallel", False),
        ("--enable-prefix-caching", True),
        ("--async-scheduling", True),
        ("--enable-log-requests", True),
        ("--cudagraph-metrics", False),
        ("--enable-logging-iteration-details", False),
        ("--data-parallel-external-lb", False),
        ("--data-parallel-hybrid-lb", False),
        ("--trust-remote-code", False),
    )
    for flag, default in switches:
        parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)


def _mode(name: str) -> SimpleNamespace:
    """A FAKE of vLLM's ``CUDAGraphMode``: a name and what it means for the two phases."""
    parts = {
        "NONE": ("NONE", "NONE"),
        "FULL": ("FULL", "FULL"),
        "PIECEWISE": ("PIECEWISE", "PIECEWISE"),
        "FULL_DECODE_ONLY": ("NONE", "FULL"),
        "FULL_AND_PIECEWISE": ("PIECEWISE", "FULL"),
    }
    prefill, decode = (SimpleNamespace(name=part) for part in parts[name])
    return SimpleNamespace(name=name, mixed_mode=lambda: prefill, decode_mode=lambda: decode)


class _Config(SimpleNamespace):
    """A FAKE of ``VllmConfig``."""

    @property
    def gpu_iteration_timing(self) -> bool:
        return self.fake_world.gate and self.observability_config.enable_logging_iteration_details

    @property
    def max_concurrent_batches(self) -> int:
        return self.fake_world.batches


def _config(world: World, args: Any) -> _Config:
    compilation = json.loads(args.compilation_config)
    sizes = compilation.get("cudagraph_capture_sizes", [1, 2, 4, 8, 16, 32])
    max_num_seqs = args.max_num_seqs or 8
    release = vllmbench_timing.parse_version(world.version) or ()
    if release >= (0, 34, 0) and max(sizes, default=0) > max_num_seqs:
        # vLLM cuts the decode sizes to this number and adds it to the list.
        sizes = sorted({*sizes, max_num_seqs})
    hf_config = SimpleNamespace(model_type="fake", **({"num_experts": 8} if world.experts else {}))
    return _Config(
        fake_world=world,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=args.max_num_batched_tokens or 128,
            max_num_seqs=max_num_seqs,
            async_scheduling=args.async_scheduling,
            enable_chunked_prefill=True,
            long_prefill_token_threshold=0,
            scheduler_cls=args.scheduler_cls,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=args.data_parallel_size,
            data_parallel_size_local=args.data_parallel_size_local or args.data_parallel_size,
            tensor_parallel_size=args.tensor_parallel_size,
            pipeline_parallel_size=args.pipeline_parallel_size,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            nnodes=args.nnodes,
            enable_expert_parallel=args.enable_expert_parallel,
            enable_eplb=False,
            all2all_backend="allgather_reducescatter",
            eplb_config=None,
            distributed_executor_backend=args.distributed_executor_backend,
            worker_cls=args.worker_cls,
            worker_extension_cls=args.worker_extension_cls,
            assigned_physical_gpu_ids=args.device_ids,
            _api_process_count=1,
        ),
        model_config=SimpleNamespace(
            model=args.model,
            architectures=["FakeForCausalLM"],
            dtype="bfloat16",
            max_model_len=args.max_model_len or 512,
            hf_config=hf_config,
            hf_text_config=hf_config,
            is_moe=world.experts,
            is_hybrid=world.hybrid,
            is_attention_free=False,
            runner_type="generate",
            model_arch_config=SimpleNamespace(),
            quantization=None,
        ),
        attention_config=SimpleNamespace(
            backend=None,
            backend_per_kind=None,
            mla_prefill_backend=None,
            flash_attn_version=None,
            use_trtllm_attention=False,
            indexer_kv_dtype="auto",
        ),
        quant_config=None,
        cache_config=SimpleNamespace(
            cache_dtype=args.kv_cache_dtype,
            block_size=args.block_size or BLOCK_TOKENS,
            enable_prefix_caching=args.enable_prefix_caching,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=_mode(compilation.get("cudagraph_mode", "FULL_AND_PIECEWISE")),
            cudagraph_capture_sizes=sizes,
            max_cudagraph_capture_size=max(sizes, default=0),
        ),
        observability_config=SimpleNamespace(
            cudagraph_metrics=args.cudagraph_metrics,
            enable_logging_iteration_details=args.enable_logging_iteration_details,
        ),
        device_config=SimpleNamespace(device_type="cuda"),
        is_mm_encoder_only=False,
        speculative_config=args.speculative_config,
        additional_config={},
        shutdown_timeout=args.shutdown_timeout,
    )


def _engine_args(world: World) -> type:
    class AsyncEngineArgs(SimpleNamespace):
        @staticmethod
        def add_cli_args(parser, async_args_only):
            assert async_args_only is False
            _add_arguments(parser)

        @classmethod
        def from_cli_args(cls, namespace):
            world.moment("parse")
            world.engine_args = cls(**{**vars(namespace), **world.arguments})
            return world.engine_args

        def create_engine_config(self, usage_context):
            assert usage_context.name == "OPENAI_API_SERVER"
            world.moment("config")
            world.config = _config(world, self)
            if world.edit_config is not None:
                world.edit_config(world.config)
            return world.config

    return AsyncEngineArgs


# ---------------------------------------------------------------------------------------------------------------
# The FAKE engine
# ---------------------------------------------------------------------------------------------------------------


class Core:
    """The FAKE EngineCore processes of one engine: every data-parallel rank with its scheduler."""

    def __init__(self, world: World, config: Any) -> None:
        self.world = world
        self.config = config
        self.benchmark = points_module.get_benchmark_config(config.additional_config)
        self.request = self.benchmark["request"]
        self.ranks = config.parallel_config.data_parallel_size
        self.writers = [
            reports.ReportWriter(self.benchmark["reports"], self.benchmark["run_id"], rank)
            for rank in range(self.ranks)
        ]
        self.gpu = self.benchmark["clock"] != "host"
        self.plan: grid.Plan | None = None
        self.rows = 0
        self.forward = 0
        self.ended = False
        # Set by a test: the engine lives and says nothing more.
        self.hung = False

    # What a test may call from one of its functions.

    def write(self, kind: str, rank: int = 0, **payload: Any) -> None:
        if kind in self.world.change:
            self.world.change[kind](rank, payload)
        self.writers[rank].write(kind, payload)

    def fail(
        self,
        reason: str,
        detail: str | None = "FAKE detail",
        *,
        rank: int = 0,
        benchmark_id: int | None = None,
        origin: str = "own",
        end: bool = False,
    ) -> None:
        """One rank reports its failure, as a scheduler does before it raises."""
        payload = self.end_payload() if end else None
        self.write("failed", rank, benchmark_id=benchmark_id, reason=reason, detail=detail, origin=origin, end=payload)

    def abort(self, text: str = "FAKE: every request was finished") -> None:
        for rank in range(self.ranks):
            self.write("aborted", rank, text=text, end=self.end_payload() if self.plan else None)

    def die(self, text: str = "FAKE: EngineCore died") -> None:
        raise CoreDied(text)

    def pass_the_budget(self) -> None:
        self.world.skip(self.request["run"]["time_budget_seconds"])

    # The reports of a run in which nothing goes wrong.

    def facts(self) -> None:
        config, model = self.config, self.config.model_config
        spec = {"type": "AttentionSpec", "dtype": "bfloat16", "block_size": BLOCK_TOKENS}
        recurrent = (self.request["engine"]["options"].get("vllm") or {}).get("recurrent_state") or "native"
        engine = {
            "scheduler": engine_block._picked(config.scheduler_config, engine_block._SCHEDULER_FIELDS),
            "parallel": engine_block._picked(config.parallel_config, engine_block._PARALLEL_FIELDS),
            "attention": engine_block._attention(config.attention_config, model.hf_config),
            "quantization": engine_block._quantization(config),
            "kv_cache": {
                "cache_dtype": config.cache_config.cache_dtype,
                "block_size": config.cache_config.block_size,
                "enable_prefix_caching": config.cache_config.enable_prefix_caching,
                "num_hash_lookahead_tokens": 0,
                "groups": [spec],
            },
            "model": {
                "model": model.model,
                "model_type": "fake",
                "architectures": model.architectures,
                "dtype": model.dtype,
                "has_expert_layers": self.world.experts,
                "has_state_layers": self.world.hybrid,
            },
            "graph": engine_block.graph_block(config.compilation_config),
            "speculative": None,
            "recurrent_state": engine_block.recurrent_state_block(recurrent),
            "versions": {"vllm": self.world.version, "vllm_build_commit": "FAKE", "python": "3.12.3"},
        }
        limits = {
            "max_model_len": model.max_model_len,
            "max_num_scheduled_tokens": config.scheduler_config.max_num_batched_tokens,
            "max_num_running_reqs": config.scheduler_config.max_num_seqs,
        }
        for rank in range(self.ranks):
            self.write(
                "facts",
                rank,
                limits={**limits, "num_gpu_blocks": 401 + rank},
                block_tokens=BLOCK_TOKENS,
                vocab_size=VOCAB_SIZE,
                engine=json.loads(json.dumps(engine)),
                timing=self.timing(),
            )

    def timing(self) -> dict:
        return {"enabled": self.gpu, "reason": None if self.gpu else self.benchmark["clock_reason"]}

    def planning(self) -> dict:
        config, graph = self.config, engine_block.graph_block(self.config.compilation_config)
        strategy, reason = grid.STRATEGY_NONE, None
        if "decode" in self.request["workload"]["phases"]:
            if self.request["state"]["decode_context"] == "synthetic":
                reason = rules.SKIP_FLAG_OFF
            elif self.world.hybrid:
                strategy = grid.STRATEGY_NATIVE
            elif self.world.experts and config.cache_config.enable_prefix_caching:
                strategy = grid.STRATEGY_SHARED
            elif self.world.experts:
                reason = rules.SKIP_PREFIX_CACHING_DISABLED
            else:
                reason = rules.SKIP_DENSE_MODEL_CONTENT_INSENSITIVE
        manager = {
            "type": "FullAttentionManager",
            "block_tokens": BLOCK_TOKENS,
            "cross_attention": False,
            "admission_cap": None,
            "ring_blocks": None,
            "mamba_mode": None,
            "checkpoint_blocks": 0,
            "speculative_blocks": 0,
            "state_role": None,
        }
        return {
            "limits": {
                "max_model_len": config.model_config.max_model_len,
                "max_num_scheduled_tokens": config.scheduler_config.max_num_batched_tokens,
                "max_num_running_reqs": config.scheduler_config.max_num_seqs,
                "usable_blocks_without_watermark": 400,
                "usable_blocks_with_watermark": 400,
            },
            "cache": {
                "block_tokens": BLOCK_TOKENS,
                "hash_block_tokens": BLOCK_TOKENS,
                "cache_block_tokens": BLOCK_TOKENS,
                "prefix_caching": config.cache_config.enable_prefix_caching,
                "lookahead_tokens": 0,
                "prefix_proof_tokens": 0,
                "minimum_tail_tokens": 0,
                "long_prefill_token_threshold": 0,
                "block_aligned_split": False,
                "managers": [manager],
            },
            "graphs": {
                "prefill_mode": graph["prefill_mode"],
                "decode_mode": graph["decode_mode"],
                "prefill_sizes": graph["prefill_capture_sizes"],
                "decode_sizes": graph["decode_capture_sizes"],
            },
            "splits": None,
            "warmup": {"strategy": strategy, "skip_reason": reason},
        }

    def report_plan(self) -> None:
        planning = self.planning()
        self.plan = grid.plan(grid.grid_inputs(self.request, planning))
        source = rules.content_source(
            self.request, has_expert_layers=self.world.experts, strategy=planning["warmup"]["strategy"]
        )
        dataset = None
        if source == contract.CONTENT_DATASET_TEXT:
            dataset = {**self.benchmark["dataset"], "collection_pool": "conversation_sha256_even", "conversations": 3}
        for rank in range(self.ranks):
            self.write(
                "plan",
                rank,
                planning=json.loads(json.dumps(planning)),
                digest=self.plan.digest,
                expected_points=len(self.plan.points),
                dataset=dataset,
                timing=self.timing(),
            )

    def report_row(self, point: dict) -> None:
        decode = point["point_type"] == "decode"
        batch, cached, stamps, repeats = point["batch_size"], point["total_kv_read_tokens"], [], 1
        if decode and self.plan.inputs["warmup"]["strategy"] != grid.STRATEGY_NONE:
            covered = self.plan.covers(batch, cached)
            stamps = [(contract.REAL_STATE_STAMPS if covered else contract.SYNTHETIC_STATE_STAMPS)["decode"]]
            repeats = self.plan.inputs["workload"]["decode_repeats"] if covered else 1
        elif not decode and cached:
            real = rules.prefill_prefix(self.request, has_state_layers=self.world.hybrid) == "real"
            stamps = [(contract.REAL_STATE_STAMPS if real else contract.SYNTHETIC_STATE_STAMPS)["prefill"]]
        planned = 1 + repeats if decode else 1
        start, passes = time.monotonic(), []
        for index in range(planned):
            end = start + STEP_SECONDS * (1 + index % 2)
            scheduled = dict.fromkeys(record.PASS_COUNTERS, 0) | dict.fromkeys(record.PASS_VARIANCES, 0.0)
            if decode:
                scheduled |= {"num_decode_requests": batch, "sum_decode_kv_tokens": cached + (index - 1) * batch}
            else:
                scheduled |= {
                    "num_prefill_requests": batch,
                    "sum_prefill_tokens": point["total_prefill_tokens"],
                    "sum_prefill_kv_tokens": cached,
                }
            tokens = batch if decode else point["total_prefill_tokens"]
            passes.append(
                record.pass_record(
                    start=start,
                    end=end,
                    basis="inter_output" if index else "schedule_to_output",
                    forward_index=self.forward + index,
                    scheduled=scheduled,
                    graph={"mode": "FULL", "unpadded_tokens": tokens, "padded_tokens": tokens, "paddings": 0},
                )
            )
            start = end
        iterations = [(self.forward + i, p["wall_time"] * 900.0) for i, p in enumerate(passes)] if self.gpu else None
        self.forward += planned
        steps = {
            rank: record.step_record(
                benchmark_id=point["benchmark_id"],
                dp_rank=rank,
                passes=passes,
                iterations=iterations,
                planned_samples=planned,
                prompts=record.prompt_evidence([[1, 2, 3]] * batch),
                preparation={"completed_points_before": self.rows, "warmup_records_before": 1},
            )
            for rank in range(self.ranks)
        }
        stamped = {**point, "sample_reasons": [*point["sample_reasons"], *stamps]}
        state, method = record.row_state(stamped, self.plan.inputs["warmup"]["skip_reason"])
        self.write("measured", point=stamped, state=state, state_method=method, rank_fpms=steps)
        self.rows += 1

    def end_payload(self) -> dict:
        counters = {"issued_steps": self.forward} if self.gpu else None
        return {
            "timing": {
                "status": "complete" if self.gpu else "unavailable",
                "reason": None if self.gpu else self.benchmark["clock_reason"],
                "counters": counters,
                "delivery_lag_steps": {"0": self.forward} if self.gpu else None,
                "flush": {"points": self.rows, "steps": 0, "steps_per_point": {}, "seconds": 0.0} if self.gpu else None,
            },
            "warmup_records": [{"kind": "global", "completed_points_before": 0, "status": "completed"}],
            "kvwarm": {"stages": [], "points_real_kv": 0, "points_fake_fallback": 0, "points_gate_skipped": 0},
            "elapsed_seconds": 0.5,
        }

    async def turn(self) -> None:
        """Wait until the launcher has read everything that was reported so far."""
        seen = self.world.turns
        while self.world.turns == seen:
            await asyncio.sleep(0)

    async def moment(self, name: str) -> None:
        self.world.moment(name, self)
        if self.hung:
            await asyncio.Event().wait()

    async def run(self) -> None:
        """The run of the engine behind its build, in the place of vLLM's output handler."""
        world = self.world
        await self.turn()
        await self.moment("planning")
        self.report_plan()
        await self.moment("planned")
        while not reports.read_go(self.benchmark["reports"], self.benchmark["run_id"], self.plan.digest):
            await asyncio.sleep(0)
            if "hold" not in world.calls:
                await self.moment("hold")
        await self.moment("warmup")
        for point in self.plan.points:
            if world.monotonic() >= self.benchmark["deadline"]:
                self.write("budget", next_benchmark_id=point["benchmark_id"], completed_points=self.rows)
                break
            await self.turn()
            await self.moment(f"point:{point['benchmark_id']}")
            self.report_row(point)
            await self.moment(f"row:{point['benchmark_id']}")
        await self.turn()
        await self.moment("cleanup")
        for rank in range(self.ranks):
            self.write("end", rank, **self.end_payload())
        self.ended = True
        # A vLLM engine without work stays there until it is shut down.
        await asyncio.Event().wait()


def worker_answer(dp_rank: int, worker_rank: int = 0) -> dict:
    return {
        "dp_rank": dp_rank,
        "worker_rank": worker_rank,
        "tp_rank": worker_rank,
        "pp_rank": 0,
        "pcp_rank": 0,
        "attention_backends": {"model.layers.0.self_attn.attn": "FLASH_ATTN"},
        "mla_prefill_backend": None,
        "cudagraph_mode_resolved": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes_resolved": [1, 2, 4],
        "capture_errors": {},
        "host": {"gpu_model": "FAKE GPU", "torch": "2.13.0", "cuda": "13.0"},
    }


def _async_llm(world: World) -> type:
    class AsyncLLM:
        def __init__(self, core: Core) -> None:
            self.core = core
            self.engine_core = self
            self.engine_dead = False
            self.shutdowns: list = []
            self.output_handler = asyncio.get_running_loop().create_task(core.run())

        @classmethod
        def from_vllm_config(cls, vllm_config, **kwargs):
            world.kwargs = kwargs
            benchmark = points_module.get_benchmark_config(vllm_config.additional_config)
            # The config travels to EngineCore pickled; what the launcher adds to it is plain data.
            world.benchmark = json.loads(json.dumps(benchmark))
            assert world.benchmark == benchmark
            core = Core(world, vllm_config)
            world.moment("build", core)
            core.facts()
            world.moment("facts", core)
            world.engine = cls(core)
            return world.engine

        @property
        def errored(self) -> bool:
            return self.engine_dead or self.output_handler.done()

        async def call_utility_all_async(self, method, *args):
            world.calls.append((method, args))
            if world.probe is not None:
                answers = world.probe(self.core)
                return await answers if asyncio.iscoroutine(answers) else answers
            size = self.core.config.parallel_config.tensor_parallel_size
            return [[worker_answer(rank, worker) for worker in range(size)] for rank in range(self.core.ranks)]

        def shutdown(self, timeout=None):
            self.shutdowns.append(timeout)
            handler = self.output_handler
            if not self.core.ended and not handler.done():
                self.core.abort("FAKE: the engine was shut down")
            self.engine_dead = True
            if not handler.done():
                handler.get_loop().call_soon_threadsafe(handler.cancel)
            world.moment("shutdown", self.core)

    return AsyncLLM


class _UsageContext(enum.Enum):
    OPENAI_API_SERVER = "FAKE"


class _StatLoggerBase:
    pass


def install(monkeypatch: Any, world: World) -> None:
    """Put the FAKE package into ``sys.modules`` for one test, in the place of an installed vLLM as well."""
    contents = {
        "vllm": {"__version__": world.version},
        "vllm.envs": {"VLLM_BUILD_COMMIT": "FAKE"},
        "vllm.engine.arg_utils": {"AsyncEngineArgs": _engine_args(world)},
        "vllm.utils.argparse_utils": {"FlexibleArgumentParser": _Parser},
        "vllm.usage.usage_lib": {"UsageContext": _UsageContext},
        "vllm.v1.engine.async_llm": {"AsyncLLM": _async_llm(world)},
        "vllm.v1.engine.utils": {"get_engine_process_shutdown_timeout": lambda request, process: None},
        "vllm.v1.metrics.loggers": {"StatLoggerBase": _StatLoggerBase},
    }
    names = {".".join(name.split(".")[:depth]) for name in contents for depth in range(1, 5)}
    for name in sorted(names):
        module = types.ModuleType(name)
        module.__path__ = []
        vars(module).update(contents.get(name, {}))
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, leaf = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], leaf, module)
