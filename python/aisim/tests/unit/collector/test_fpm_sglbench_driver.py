# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# The fake engine and the batch-sequence checks follow SGLang's scheduler at v0.5.22 and v0.5.23; see
# THIRD_PARTY_NOTICES.md.
# Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d
# Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90
# The run lifecycle, the point procedures and four failure reason strings are re-implemented from ai-dynamo/dynamo
# (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/instrumented_scheduler.py at
# b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""CPU-only test of ``runtime/sglbench_driver.py`` against a FAKE engine and the two real checkers of a result.

No SGLang and no GPU are involved. Everything that stands in for an engine is FAKE and is named so:

- ``_FakeEngine`` answers ``generate`` with cached-token counts from ``PageCacheModel`` (the model of SGLang's
  prefix cache written in ``test_fpm_sglbench_content.py``) and appends the batch lines of each call to FAKE
  recorder files. It writes those files itself, to record format 3; ``sglbench_recorder.py`` is not used here.
  Its batches follow a FAKE scheduler: extend batches filled up to the chunk budget, then one decode batch for
  every further output token. It answers ``stop_requested`` with False until a fault makes it an engine that
  was told to stop.
- With ``dp_size`` above 1 the fake engine stands in for an engine with DP attention: one FAKE scheduler
  process, one prefix-cache model and one log per attention-DP rank. A request that names no rank is dealt to
  the ranks in turn by a FAKE counter that never resets, as SGLang's DP controller deals them, and the response
  says where it ran (``dp_rank``). Every rank forms the batches of its own requests, and the ranks then run
  in FAKE lockstep: in each step every rank writes one line, an ``IDLE`` line without requests when it has
  nothing left, all with the same ``forward_iter`` and the same ``global_num_tokens``. A rank that decodes in a
  step in which another rank extends, and no rank idles, writes its line as SGLang writes a decode batch it
  has turned into an extend batch: mode ``EXTEND`` and one computed token per request
  (``_FakeEngine._fake_decode_to_extend``). SGLang does that only when the prefill graphs of every rank can
  replay the step; a test can make the fake an engine whose graphs cannot, which then leaves the decode batch
  as it is. No SGLang input blocker is modelled: the fake releases every call on all ranks in one step unless
  a fault says otherwise.
- Every time is FAKE. ``_FakeClock`` counts whole ticks of 2**-20 s and moves only when the fake engine runs a
  batch or the driver sleeps. The durations come from ``FAKE_*`` constants. They were typed in to exercise the
  arithmetic and were never measured. The results say so in ``engine.build``, among the parts of the launcher;
  the few tests that make the driver leave those parts out hold no other claim about the times either.
- A fault is something the fake engine does on purpose to one call: a wrong batch line, a wrong response, a
  dropped cache, a stop.
- The request, the environment record and the launcher's parts of the ``engine`` block are FAKE: typed here for
  the cell the fake engine stands in for (``_request_document``, ``_engine_parts``). No request file is read.
- The text of a text run is FAKE. ``_fake_conversations`` types in lists of token ids in the place of tokenized
  conversations, and ``FAKE_DATASET`` is a record of a dataset file that does not exist. No tokenizer and no
  dataset are involved.

The driver, the contract, SGLang's rules, the grid, the content plan and the artifact module are the real ones,
loaded flat from the runtime directory as the pod loads them. The two checkers are used as shipped, through the
helpers of ``test_fpm_sglbench_artifact.py``: the contract validator with SGLang's rules, run on the files as
they are read back from disk (``_contract``), and the result check of the gate, the command ``check-results``
of ``runtime/selfbench_contract.py`` (``_gate``). The collector host does not read a file here.
"""

from __future__ import annotations

import collections
import dataclasses
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from .test_fpm_sglbench_artifact import GATE_ACCEPT, GATE_INVALID, POD_SGLANG_VERSION, _contract, _gate
from .test_fpm_sglbench_content import PageCacheModel

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import selfbench_contract as contract
import sglbench_artifact as artifact
import sglbench_content as content
import sglbench_driver as driver
import sglbench_grid as grid
import sglbench_recorder as recorder
import sglbench_rules as rules

pytestmark = pytest.mark.unit

# FAKE run inputs.
TOKEN_LOW, TOKEN_HIGH = 1000, 51_000
FAKE_RUN_ID = "fa4e0123456789abcdef0123456789ab"
FAKE_RUN_TAG = "fa4e0123"  # the first eight characters of the run id
FAKE_WORKER_ID = "fake-cell-node0"
FAKE_FIRST_PID = 4100
LEADER_LOG = "sched-4100.jsonl"
FAKE_FOREIGN_RID = "fake-foreign-request"
FAKE_TIMEOUT_SECONDS = 10_800.0
# FAKE wall-clock times: the launcher's start, and what the FAKE wall clock of the driver says at every reading.
FAKE_STARTED_AT = "2026-11-14T10:00:00+00:00"
FAKE_COMPLETED_AT = "2026-11-14T10:00:13+00:00"

# FAKE timings, in clock ticks of 2**-20 s. An extend batch takes a base and one tick per computed token. Decode
# batch i of a call takes (base + requests) * tenths[i]: a short first step, a short last step and unsorted kept
# steps. Decode steps 3 to 5 are the items 2, 3 and 4, and their upper median is the item 4, ten tenths.
TICKS_PER_SECOND = 1 << 20
FAKE_EXTEND_BASE_TICKS = 4096
FAKE_DECODE_BASE_TICKS = 300
FAKE_DECODE_STEP_TENTHS = (6, 15, 12, 9, 10, 3)
# FAKE overlap: every batch of a call but its first is launched this long before the batch ahead of it has
# delivered its output, as overlap scheduling does. The time from the launch of such a batch to its output is
# then longer than the step between two outputs.
FAKE_OVERLAP_LEAD_TICKS = 250
# FAKE: the extend batch of a warm shot takes this much longer than that of the measured shot of the same shape,
# so a sample taken from the wrong shot would show.
FAKE_WARM_SHOT_EXTRA_TICKS = 500
# The driver never sleeps this often in a test; a wait without end fails the test instead of hanging it.
FAKE_SLEEP_LIMIT = 10_000

# The launcher's parts of the ``engine`` block that do not depend on the cell: what it knows about the installed
# SGLang, and the engine arguments it was started with.
FAKE_BUILD = {
    "timing_source": "FAKE: typed into test_fpm_sglbench_driver.py, never measured",
    "engine": "FAKE: a page-cache model and hand-written recorder lines, no SGLang",
}
FAKE_ARGV = ["--model-path", "/fake/models/FAKE"]
FAKE_MODEL = {"path": "/fake/models/FAKE", "architectures": ["FakeForCausalLM"], "dtype": "bfloat16"}
# What SGLang resolves for the command of an fp8 cell, which the request of these tests asks for.
FAKE_KV_ARGUMENT = "fp8_e4m3"
# The dtype of the KV pool every FAKE scheduler process reports in its header, as the recorder writes it: the
# text of the torch dtype SGLang stores for ``fp8_e4m3``. The facts check holds it against the KV-cache label
# of the request.
FAKE_KV_STORED_DTYPE = "torch.float8_e4m3fn"
# What every FAKE scheduler process reports about its host.
FAKE_HOST = {"gpu_model": "FAKE GPU", "gpu_count": 1, "torch": "FAKE-torch", "cuda": "FAKE-cuda"}
FAKE_PLAN_SHA256 = "5" * 64

# Few values on every axis: most tests need a run, not a dense grid.
SMALL_CAPS = grid.SampleCaps(
    prefill_max_new_token_samples=3,
    prefill_max_kv_read_token_samples=3,
    decode_max_kv_read_token_samples=3,
    decode_max_batch_size_samples=3,
    prefix_max_batch_size_samples=2,
)

# FAKE text of a text run. Every id of a FAKE conversation lies in a narrow band of the token range, so that a
# token that came from the pool can be told from an allocated first token and from a seeded id.
FAKE_TEXT_LOW, FAKE_TEXT_HIGH = 20_000, 20_050
# FAKE record of the dataset file, with six of the seven keys the content module writes (``cache_dir`` is left
# out). No such file exists.
FAKE_DATASET = {
    "path": "/fake/datasets/FAKE_conversations.json",
    "sha256": "0123456789abcdef" * 4,
    "collection_pool": "conversation_sha256_even",
    "conversations": 67,
    "url": None,
    "downloaded": False,
}

# The order of the calls outside any point, which the request ids carry in place of the attempt.
FREE_BATCH_SHAPE, FREE_ALIGNED_SEED, FREE_ALIGNED_SHOTS, FREE_UNALIGNED_SEED, FREE_UNALIGNED_AGAIN = range(5)
FREE_SEVEN_TOKEN_RUN, FREE_WARMUP = 5, 6


def _limits(page_size: int, **overrides) -> grid.Limits:
    """Small FAKE limits that grow with the page size and admit the 256-token warm-up prompt.

    Page 1: I = 428, S = 1184, R = 9, M = 80, C = 96. Page 64: I = 812, S = 2304, R = 9, M = 320, C = 384.
    """
    unit = grid.cached_unit(page_size)
    record = {
        "page_size": page_size,
        "max_req_input_len": 8 * unit + 300,
        "max_total_num_tokens": grid.floor_pages(24 * unit + 800, page_size),
        "max_running_requests": 9,
        "max_prefill_tokens": 5 * unit,
        "chunked_prefill_size": 6 * unit,
        "decode_graph_sizes": (1, 2, 4, 8),
        "prefill_graph_sizes": (4, 8, 16, 32, 64),
    }
    record.update(overrides)
    return grid.Limits(**record)


def _fake_context_length(limits: grid.Limits) -> int:
    """The FAKE context length a scheduler process reports beside its limits: six tokens above the input limit.

    The number is typed here so that the headers and the request of a test name one value. It says nothing
    about how SGLang derives one from the other.
    """
    return limits.max_req_input_len + 6


def _fake_conversations(count: int = 64) -> list[list[int]]:
    """FAKE tokenized conversations, repetitive on purpose: all start with the same five ids of a 50-id band.

    Three ids lie outside the token range of the run and one conversation holds nothing else, as the ids of a
    special token written inside a text would. A pool over the token range drops them and counts them; a
    wider pool, as the launcher builds it over the ids the model counts, keeps them.
    """
    band = FAKE_TEXT_HIGH - FAKE_TEXT_LOW
    rows = []
    for index in range(count):
        length = 24 + (index * 7) % 40
        row = [FAKE_TEXT_LOW + step for step in range(5)]
        row += [FAKE_TEXT_LOW + (index * 13 + step * step) % band for step in range(length - 5)]
        rows.append(row)
    rows[3] = [*rows[3][:9], 5, *rows[3][9:], TOKEN_HIGH]
    rows.insert(7, [TOKEN_HIGH + 7])
    return rows


def _fake_pool(conversations: list[list[int]] | None = None, tokens: tuple[int, int] = (TOKEN_LOW, TOKEN_HIGH)):
    """A real text pool over FAKE conversations."""
    return content.TextPool(_fake_conversations() if conversations is None else conversations, *tokens)


def _is_fake_text(tokens: list[int]) -> bool:
    return all(FAKE_TEXT_LOW <= token < FAKE_TEXT_HIGH for token in tokens)


# ---------------------------------------------------------------------------------------------------------------
# Fake clock, fake recorder files, fake engine
# ---------------------------------------------------------------------------------------------------------------


class _FakeClock:
    """A FAKE monotonic clock in whole ticks of 2**-20 s, so the difference of two readings is exact."""

    def __init__(self) -> None:
        self.ticks = 5000 * TICKS_PER_SECOND
        self.sleeps = 0
        self.on_sleep: list = []

    def read(self) -> float:
        return self.ticks / TICKS_PER_SECOND

    def advance(self, ticks: int) -> None:
        self.ticks += ticks

    def sleep(self, seconds: float) -> None:
        """FAKE sleep: nothing waits, the fake clock moves and late writers get their turn."""
        self.sleeps += 1
        assert self.sleeps <= FAKE_SLEEP_LIMIT, "the driver waits without end"
        self.ticks += max(1, round(seconds * TICKS_PER_SECOND))
        for hook in list(self.on_sleep):
            hook()


def _fake_header(
    pid: int, tp_rank: int, limits: grid.Limits, processes: int, *, dp_size: int = 1, dp_rank: int = 0
) -> dict:
    """A FAKE recorder header of format 3, typed here key by key.

    Without DP attention the process with TP rank 0 is the leader. With ``dp_size`` above 1 the header is that
    of a process of attention-DP rank ``dp_rank`` in an engine with SGLang's input blocker.
    """
    record = limits.as_dict()
    return {
        "type": "header",
        "format": 3,
        "pid": pid,
        "class": "SglbenchRecorderScheduler",
        "mro": ["SglbenchRecorderScheduler", "Scheduler", "object"],
        "sglang_version": "0.5.23",
        "leader": tp_rank == 0,
        "ranks": {
            "tp_size": processes,
            "pp_size": 1,
            "attn_dp_size": dp_size,
            "attn_dp_enabled": dp_size > 1,
            "attn_tp_rank": tp_rank,
            "attn_cp_rank": 0,
            "attn_dp_rank": dp_rank,
            "pp_rank": 0,
        },
        "limits": {
            "page_size": record["page_size"],
            "max_req_input_len": record["max_req_input_len"],
            "max_total_num_tokens": record["max_total_num_tokens"],
            "max_running_requests": record["max_running_requests"],
            "max_prefill_tokens": record["max_prefill_tokens"],
            "chunked_prefill_size": record["chunked_prefill_size"],
        },
        "context_length": _fake_context_length(limits),
        "decode_graph_sizes": record["decode_graph_sizes"],
        "prefill_graph_sizes": record["prefill_graph_sizes"],
        "enable_overlap": True,
        "kv_cache_stored_dtype": FAKE_KV_STORED_DTYPE,
        "host": dict(FAKE_HOST),
        "checks": {
            "disable_radix_cache": False,
            "is_hybrid_swa": False,
            "is_hybrid_ssm": False,
            "max_queued_requests": None,
            "max_new_tokens_limit": None,
            "schedule_policy": "fcfs",
            "enable_priority_scheduling": False,
            "is_mixed_chunk": False,
            "prefill_decode_interval": 0,
            "prefill_delayer": False,
            "min_free_slots_delayer": False,
            "recv_skipper": False,
            "input_blocker": dp_size > 1,
            "pp_max_micro_batch_size": record["max_running_requests"],
            "is_hip": False,
        },
    }


def _edit(path: str, value, *, process: int | None = None):
    """A header edit: set ``header[a][b] = value`` for ``path`` "a.b", in every process or in one."""

    def edit(index: int, header: dict) -> dict:
        if process is None or process == index:
            *parents, last = path.split(".")
            target = header
            for key in parents:
                target = target[key]
            target[last] = value
        return header

    return edit


class _FakeLog:
    """One FAKE recorder file of one FAKE scheduler process."""

    def __init__(self, path: Path, clock_offset_ticks: int, slower_ticks: int) -> None:
        self.path = path
        self.clock_offset_ticks = clock_offset_ticks
        self.slower_ticks = slower_ticks
        self.seq = 0
        self.forward_iter = 0

    def write(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")

    def batch(self, batch: dict, start_ticks: int) -> None:
        """Append the batch line of one FAKE batch that started at ``start_ticks`` of the fake clock."""
        self.seq += 1
        self.forward_iter += 1
        launch = start_ticks + self.clock_offset_ticks - batch.get("lead_ticks", 0)
        out = start_ticks + self.clock_offset_ticks + batch["ticks"] + self.slower_ticks
        extend = batch["mode"] == "EXTEND"
        self.write(
            {
                "type": "batch",
                "seq": self.seq,
                # The count of the lines of this FAKE process, idle ones included, unless a fault spoils it.
                "forward_iter": batch.get("forward_iter", self.forward_iter),
                "mode": batch["mode"],
                "launch_ts": batch.get("launch_ts", launch / TICKS_PER_SECOND),
                "run_return_ts": (launch + 1) / TICKS_PER_SECOND,
                "out_ts": batch.get("out_ts", out / TICKS_PER_SECOND),
                "copy_done": batch.get("copy_done", True),
                "rids": batch["rids"],
                "extend_num_tokens": batch["extend_num_tokens"] if extend else None,
                "prefix_lens": batch["prefix_lens"] if extend else None,
                "extend_lens": batch["extend_lens"] if extend else None,
                # Null without DP attention, as on a batch SGLang wrote no counts on.
                "global_num_tokens": batch.get("global_num_tokens"),
            }
        )


@dataclasses.dataclass
class _FakeCall:
    """One call the driver made to the fake engine."""

    prompts: list[list[int]]
    rids: list[str]
    max_new_tokens: int
    extra: tuple  # positional and keyword arguments beyond the three of the call; the driver sends none
    modes: list[str]  # the modes of the FAKE batches rank 0 wrote for the call, faults included
    # Under DP attention: the rank each request ran on, and the modes of the lines each rank wrote for the call.
    ranks: list[int] = dataclasses.field(default_factory=list)
    rank_modes: list[list[str]] = dataclasses.field(default_factory=list)

    @property
    def key(self) -> tuple[int, str, int]:
        rid = self.rids[0]
        if rid.startswith(("pw-", "seed-pw-")):
            # A call of a power window: its seed call, or a call of the window itself.
            tag = rid.removeprefix("seed-")
            benchmark_id = int(tag.split("-")[2][len(FAKE_RUN_TAG) :])
            return benchmark_id, "power_seed" if rid.startswith("seed-") else "power", 0
        parts = content.parse_request_id(self.rids[0])
        return parts["benchmark_id"], parts["stage"], parts["attempt"]


def _extend_batch(rids=(), prefix_lens=(), extend_lens=()) -> dict:
    return {"mode": "EXTEND", "rids": list(rids), "prefix_lens": list(prefix_lens), "extend_lens": list(extend_lens)}


def _idle_batch() -> dict:
    """A FAKE idle batch: what a rank with nothing to run writes for a step in which another rank runs."""
    return {"mode": "IDLE", "rids": []}


def _fake_step_tokens(batch: dict) -> int:
    """What SGLang counts for one rank in one step: computed tokens, decoding requests, or 0 for an idle rank."""
    if batch["mode"] == "EXTEND":
        return batch["extend_num_tokens"]
    return len(batch["rids"]) if batch["mode"] == "DECODE" else 0


# The key of a FAKE batch that marks a decode step the FAKE engine ran as an extend batch. It is no field of a
# recorder line.
FAKE_DECODE_STEP = "fake_decode_step"


def _is_fake_decode_step(batch: dict) -> bool:
    """Whether a FAKE batch is a decode step of its requests: a decode batch, or one that was run as an extend."""
    return batch["mode"] == "DECODE" or batch.get(FAKE_DECODE_STEP, False)


class _FakeEngine:
    """Stands in for an SGLang engine and its scheduler processes. Everything it reports is FAKE.

    ``faults`` maps ``(benchmark_id, stage, attempt)`` of a call to the name of what goes wrong in it. Under DP
    attention a fault that is about one rank can name it, ``"split_extend@1"``; without a name it is rank 0.
    ``evictions`` maps a benchmark id to a number of attempts: the cache is dropped just before the measured
    call (``meas`` or ``run``) of that many attempts of the point, on every rank or on ``eviction_ranks``.

    Three faults are about the question the driver asks after every call (``stop_requested``). With ``stop``
    the engine was told to stop while the call ran and the call still returned; with ``stop_raise`` the call
    raised. With ``stop_answer`` the engine object answers with something that is no bool.

    ``dp_size`` above 1 makes it an engine with DP attention; the module docstring says what that fakes.
    ``prefill_graphs_replay`` says whether the FAKE prefill graphs of every rank can replay any step, which
    is what lets SGLang turn a decode batch into an extend batch (``_fake_decode_to_extend``).
    """

    def __init__(
        self,
        recorder_dir: Path,
        limits: grid.Limits,
        clock: _FakeClock,
        *,
        processes: int = 1,
        dp_size: int = 1,
        faults: dict | None = None,
        evictions: dict | None = None,
        eviction_ranks: tuple[int, ...] | None = None,
        edit_header=None,
        headers: bool = True,
        prefill_graphs_replay: bool = True,
    ) -> None:
        assert dp_size == 1 or processes == dp_size, "FAKE DP attention: one scheduler process per rank"
        self.limits = limits
        self.clock = clock
        self.processes = processes
        self.dp_size = dp_size
        self.prefill_graphs_replay = prefill_graphs_replay
        self.faults = dict(faults or {})
        self.evictions = dict(evictions or {})
        self.eviction_ranks = eviction_ranks
        self.edit_header = edit_header
        # One FAKE prefix cache per attention-DP rank.
        self.caches = [PageCacheModel(limits.page_size) for _rank in range(dp_size)]
        # FAKE of the counter of SGLang's DP controller: the rank the next request without a rank goes to.
        self.round_robin = 0
        self.calls: list[_FakeCall] = []
        self.late: list = []  # writes of a late follower, done after a few FAKE sleeps
        self.pending: list = []  # (rank, FAKE batch) of a call, written when the next call starts
        # What ``stop_requested`` answers, and how often it was asked.
        self.stopped: object = False
        self.stop_questions = 0
        # Every FAKE process has its own clock origin and the later ones are a little slower, as the monotonic
        # clocks of real processes are unrelated. A driver that mixed the logs up would show it in its samples.
        self.logs = [
            _FakeLog(recorder_dir / f"sched-{FAKE_FIRST_PID + index}.jsonl", index * 1000 * TICKS_PER_SECOND, index * 7)
            for index in range(processes)
        ]
        if headers:
            self.write_headers()

    def write_headers(self) -> None:
        for index, log in enumerate(self.logs):
            if self.dp_size > 1:
                # FAKE DP attention: process ``index`` is the one scheduler process, and so the leader, of rank
                # ``index``.
                header = _fake_header(
                    FAKE_FIRST_PID + index, 0, self.limits, self.processes, dp_size=self.dp_size, dp_rank=index
                )
            else:
                header = _fake_header(FAKE_FIRST_PID + index, index, self.limits, self.processes)
            if self.edit_header is not None:
                header = self.edit_header(index, header)
            log.write(header)

    def fake_eviction(self, ranks: tuple[int, ...] | None = None) -> None:
        """FAKE fault: the engine needed room and dropped every unlocked cache entry, on all ranks or on some."""
        for rank in range(self.dp_size) if ranks is None else ranks:
            self.caches[rank] = PageCacheModel(self.limits.page_size)

    def _rank_logs(self, rank: int) -> list[_FakeLog]:
        """The FAKE logs that hold the batches of one rank: every process without DP attention, else its own."""
        return self.logs if self.dp_size == 1 else [self.logs[rank]]

    # -- the FAKE scheduler

    def _fake_batches(self, rids: list[str], prompts: list[list[int]], cached: list[int], output_tokens: int) -> list:
        """Extend batches filled up to the chunk budget, then one decode batch for every further output token.

        A request is charged its uncached tokens rounded up to whole pages. One that does not fit what is left
        of the budget is cut: the part that fits goes into this batch and the rest into the next ones. A rank
        that got no request of a call forms no batch.
        """
        page, chunk = self.limits.page_size, self.limits.chunked_prefill_size
        batches = []
        current = _extend_batch()
        left_in_batch = chunk
        for rid, prompt, hit in zip(rids, prompts, cached, strict=True):
            done = hit
            while True:
                remaining = len(prompt) - done
                if chunk is None or grid.ceil_pages(remaining, page) <= left_in_batch:
                    part = remaining
                else:
                    part = grid.floor_pages(left_in_batch, page)
                if part:
                    current["rids"].append(rid)
                    current["prefix_lens"].append(done)
                    current["extend_lens"].append(part)
                    done += part
                    if chunk is not None:
                        left_in_batch -= grid.ceil_pages(part, page)
                if done == len(prompt):
                    break
                batches.append(current)
                current = _extend_batch()
                left_in_batch = chunk
        if current["rids"]:
            batches.append(current)
        if rids:
            batches.extend({"mode": "DECODE", "rids": list(rids)} for _step in range(output_tokens - 1))
        return batches

    @staticmethod
    def _fake_fault_in_batches(fault: str | None, batches: list, rids: list[str], prompts: list[list[int]]) -> None:
        """Apply a FAKE fault that changes the batch lines of one rank of a call."""
        decodes = [index for index, batch in enumerate(batches) if batch["mode"] == "DECODE"]
        first = batches[0]
        if fault == "foreign_id":
            first["rids"].append(FAKE_FOREIGN_RID)
            first["prefix_lens"].append(0)
            first["extend_lens"].append(1)
        elif fault == "split_extend":
            half = len(first["rids"]) // 2
            assert half, "a split needs two requests"
            batches[0:1] = [
                _extend_batch(first["rids"][:half], first["prefix_lens"][:half], first["extend_lens"][:half]),
                _extend_batch(first["rids"][half:], first["prefix_lens"][half:], first["extend_lens"][half:]),
            ]
        elif fault == "chunked":
            # The last token of the first request is computed in a second extend batch.
            first["extend_lens"][0] -= 1
            assert first["extend_lens"][0] > 0, "a chunk needs two tokens"
            batches.insert(1, _extend_batch(rids[:1], [len(prompts[0]) - 1], [1]))
        elif fault == "decode_follows":
            batches.append({"mode": "DECODE", "rids": list(rids)})
        elif fault == "decode_missing_id":
            assert len(rids) > 1, "a missing id needs two requests"
            batches[decodes[3]]["rids"] = list(rids[:-1])
        elif fault == "decode_foreign_id":
            batches[decodes[3]]["rids"] = [*rids, FAKE_FOREIGN_RID]
        elif fault == "five_decode":
            del batches[decodes[-1]]
        elif fault == "seven_decode":
            batches.append({"mode": "DECODE", "rids": list(rids)})
        elif fault == "foreign_between":
            batches.insert(decodes[2], _extend_batch([FAKE_FOREIGN_RID], [0], [1]))
        elif fault == "idle_between":
            batches.insert(decodes[2], _idle_batch())
        elif fault == "extend_after_decode":
            batches.insert(1, batches.pop(0))
        elif fault == "second_extend_of_one_request":
            batches.insert(1, _extend_batch(rids[:1], first["prefix_lens"][:1], first["extend_lens"][:1]))
        elif fault == "wrong_extend_lens":
            first["extend_lens"][0] += 1
        elif fault == "wrong_prefix_lens":
            first["prefix_lens"][0] += 1
        elif fault == "tokens_traded":
            # FAKE: the first request has one cached token fewer and computes one more; the second makes up
            # for it. Both sums of the line stay the planned ones.
            assert len(rids) > 1 and first["extend_lens"][1] > 1, "a trade needs two requests of two new tokens"
            first["prefix_lens"][0] -= 1
            first["extend_lens"][0] += 1
            first["prefix_lens"][1] += 1
            first["extend_lens"][1] -= 1
        elif fault == "uneven_extend_lens":
            # FAKE: one request computes a token more and another a token fewer. The sum stays the planned one.
            assert len(rids) > 1 and first["extend_lens"][1] > 1, "this needs two requests of two new tokens"
            first["extend_lens"][0] += 1
            first["extend_lens"][1] -= 1
        elif fault == "line_missed_the_cache":
            first["extend_lens"] = [len(prompt) for prompt in prompts]
            first["prefix_lens"] = [0] * len(prompts)
        elif fault == "no_lens":
            first["prefix_lens"] = None
        elif fault == "copy_done_false":
            first["copy_done"] = False
        elif fault == "no_out_ts":
            first["out_ts"] = None
        elif fault == "whole_number_launch_ts":
            first["launch_ts"] = 5000
        elif fault == "decode_copy_done_false":
            batches[decodes[3]]["copy_done"] = False
        elif fault == "late":
            # FAKE: the rank was released one step after the others. It idles while they run their first batch.
            batches.insert(0, _idle_batch())
        elif fault == "no_forward_iter":
            first["forward_iter"] = None
        elif fault == "decode_as_extend":
            # FAKE: the first decode step of the rank ran as an extend batch of one token per request, with
            # the fields SGLang gives a decode batch it turns into an extend batch.
            batches[decodes[0]] = {
                "mode": "EXTEND",
                "rids": list(rids),
                "prefix_lens": [len(prompt) for prompt in prompts],
                "extend_lens": [1] * len(rids),
                "extend_num_tokens": len(rids),
                FAKE_DECODE_STEP: True,
            }

    def _fake_decode_to_extend(self, rank_batches: list[list[dict]], prompt_tokens: dict[str, int]) -> None:
        """FAKE of what SGLang does to a rank that decodes in a step in which another rank extends.

        Under DP attention SGLang turns such a decode batch into an extend batch, unless a rank idles in the
        step (srt/managers/scheduler_components/dp_attn.py
        ``SchedulerDPAttnAdapter.maybe_convert_decode_to_extend``). The batch keeps its requests and its token
        count of the step. Its mode becomes ``EXTEND``, every request computes one token after everything it
        holds so far, and ``extend_num_tokens`` is the number of requests (srt/managers/schedule_batch.py
        ``ScheduleBatch.convert_decode_to_extend``). SGLang does it only when every rank reports that its
        prefill graphs can replay the step (the vote in ``prepare_mlp_sync_batch_raw``); FAKE: the ranks
        report what ``prefill_graphs_replay`` says, for every step alike. Read in the source at both tags;
        no engine showed such a batch.

        The batches are changed in place, after the faults of the call, so that the modes a test reads off a
        call are the ones the logs hold. Without DP attention nothing is changed.
        """
        if self.dp_size == 1 or not self.prefill_graphs_replay:
            return
        for step in range(max(len(batches) for batches in rank_batches)):
            row = [batches[step] if step < len(batches) else _idle_batch() for batches in rank_batches]
            modes = {batch["mode"] for batch in row}
            if "EXTEND" not in modes or "IDLE" in modes:
                continue
            for batches, batch in zip(rank_batches, row, strict=True):
                if batch["mode"] != "DECODE":
                    continue
                # The decode step with zero-based index i reads the prompt and the i output tokens before it.
                done = sum(1 for earlier in batches[:step] if _is_fake_decode_step(earlier))
                rids = list(batch["rids"])
                batches[step] = {
                    **batch,
                    "mode": "EXTEND",
                    # FAKE: a request the call does not hold has no prompt here.
                    "prefix_lens": [prompt_tokens.get(rid, 0) + done for rid in rids],
                    "extend_lens": [1] * len(rids),
                    "extend_num_tokens": len(rids),
                    FAKE_DECODE_STEP: True,
                }

    def _fake_global_tokens(self, fault: str | None, target: int, rank: int, tokens: list[int]) -> list | None:
        """What one rank writes as ``global_num_tokens`` for a step in which the ranks ran ``tokens``."""
        if fault == "wrong_tokens":
            return [count + 1 for count in tokens]
        if fault == "uneven_tokens":
            # FAKE: every rank holds the same list, and the list says that one rank ran one token more.
            return [count + (1 if index == target else 0) for index, count in enumerate(tokens)]
        if fault == "own_tokens_only":
            # FAKE: every rank holds its own count alone, which is what SGLang writes on a batch when it does
            # not keep the counts of all ranks (srt/managers/scheduler_components/dp_attn.py
            # ``_update_gather_batch`` without ``require_mlp_tp_gather``).
            return [tokens[rank]]
        if rank == target:
            if fault == "float_tokens":
                return [float(count) for count in tokens]
            if fault == "unequal_tokens":
                return [*tokens[:-1], tokens[-1] + 1]
            if fault == "no_global_tokens":
                return None
        return list(tokens)

    def _write_step(self, fault: str | None, target: int, row: list[dict], start: int) -> None:
        """Write the FAKE batches of one step, one per rank, to the logs of their ranks.

        Under DP attention every line of the step gets the same ``global_num_tokens``. Every log counts its
        own lines, so the lines of one step also carry the same ``forward_iter``.
        """
        tokens = [_fake_step_tokens(batch) for batch in row] if self.dp_size > 1 else None
        for rank, batch in enumerate(row):
            if tokens is not None:
                token_fault = fault
                if fault in ("wrong_decode_tokens", "float_decode_tokens"):
                    token_fault = fault.replace("_decode", "") if batch["mode"] == "DECODE" else None
                batch = {**batch, "global_num_tokens": self._fake_global_tokens(token_fault, target, rank, tokens)}
            for index, log in enumerate(self._rank_logs(rank)):
                if index and fault == "follower_missing":
                    continue
                if index and fault == "follower_other_ids":
                    log.batch({**batch, "rids": [*batch["rids"][:-1], FAKE_FOREIGN_RID]}, start)
                elif index and fault == "follower_other_mode":
                    log.batch({**batch, "mode": "MIXED"}, start)
                elif index and fault == "follower_late":
                    self.late.append((log, batch, start))
                else:
                    log.batch(batch, start)

    def _write_batches(self, fault: str | None, target: int, rank_batches: list[list[dict]], stage: str) -> None:
        """Run the FAKE batches of a call: step by step, every rank its next batch, or an idle one."""
        if fault == "silent":
            return
        for step in range(max(len(batches) for batches in rank_batches)):
            row = []
            for rank, batches in enumerate(rank_batches):
                batch = batches[step] if step < len(batches) else _idle_batch()
                faulty = fault if rank == target else None
                if batch["mode"] == "EXTEND":
                    computed = sum(batch["extend_lens"])
                    batch.setdefault("extend_num_tokens", computed + (1 if faulty == "wrong_extend_tokens" else 0))
                    batch["ticks"] = FAKE_EXTEND_BASE_TICKS + computed
                    if stage == "warm":
                        batch["ticks"] += FAKE_WARM_SHOT_EXTRA_TICKS
                elif batch["mode"] == "DECODE":
                    decode_step = sum(1 for earlier in batches[:step] if _is_fake_decode_step(earlier))
                    tenths = FAKE_DECODE_STEP_TENTHS[decode_step % len(FAKE_DECODE_STEP_TENTHS)]
                    batch["ticks"] = (FAKE_DECODE_BASE_TICKS + len(batch["rids"])) * tenths
                else:
                    batch["ticks"] = 0  # a FAKE idle batch takes no time
                if faulty == "zero_duration":
                    batch["ticks"] = 0
                if step:
                    batch["lead_ticks"] = FAKE_OVERLAP_LEAD_TICKS
                row.append(batch)
            start = self.clock.ticks
            # The ranks run a step together: it takes as long as the slowest of them.
            self.clock.advance(max(batch["ticks"] for batch in row))
            self._write_step(fault, target, row, start)
        if fault == "follower_extra":
            # FAKE: every other scheduler process of the rank writes the last batch of the call a second time.
            for log in self._rank_logs(target)[1:]:
                log.batch(dict(rank_batches[target][-1]), self.clock.ticks)
        if fault == "follower_late":
            sleeps_then = self.clock.sleeps

            def write_late() -> None:
                if self.clock.sleeps >= sleeps_then + 3:
                    for log, batch, start in self.late:
                        log.batch(batch, start)
                    self.late.clear()
                    self.clock.on_sleep.remove(write_late)

            self.clock.on_sleep.append(write_late)

    # -- the call

    def generate(self, prompts, rids, max_new_tokens, *args, **kwargs) -> list[dict]:
        """Answer one call as the engine object of the launcher would: one dict per request, in input order."""
        call = _FakeCall([list(prompt) for prompt in prompts], list(rids), max_new_tokens, (args, kwargs), [])
        self.calls.append(call)
        benchmark_id, stage, attempt = call.key
        fault, _, named_rank = self.faults.get(call.key, "").partition("@")
        fault = fault or None
        target = int(named_rank) if named_rank else 0
        if stage in ("meas", "run") and self.evictions.get(benchmark_id, 0) > attempt:
            self.fake_eviction(self.eviction_ranks)
        if fault == "evict":
            self.fake_eviction((target,) if named_rank else None)
        # FAKE: a batch the scheduler launched for the call before reaches the log only now. Under DP attention
        # the other ranks idle in that step.
        for rank, batch in self.pending:
            row = [batch if index == rank else {**_idle_batch(), "ticks": 0} for index in range(self.dp_size)]
            self._write_step(None, 0, row, self.clock.ticks)
        self.pending.clear()
        if fault == "raise":
            raise RuntimeError("FAKE engine failure")
        if fault == "stop_raise":
            # FAKE: the engine was told to stop while the call ran, and the call raised.
            self.stopped = True
            raise RuntimeError("FAKE engine failure during a stop")
        if fault == "system_exit":
            raise SystemExit(0)
        if fault == "keyboard_interrupt":
            raise KeyboardInterrupt

        # FAKE placement. The call names no rank, so each request goes to the next rank in turn, from where
        # the request before it left off, whatever call that one belonged to. Without DP attention that is
        # rank 0 for all.
        size = self.dp_size
        call.ranks = [(self.round_robin + index) % size for index in range(len(call.rids))]
        self.round_robin = (self.round_robin + len(call.rids)) % size
        if fault == "misplaced":
            # FAKE: the first two requests of the call ran on each other's rank.
            call.ranks[0], call.ranks[1] = call.ranks[1], call.ranks[0]
        # A call is one batch of arrivals: every request is matched against the cache of its rank before any
        # is stored.
        cached = [self.caches[rank].cached(prompt) for rank, prompt in zip(call.ranks, call.prompts, strict=True)]
        rank_batches = []
        mine: list[list[int]] = []
        for rank in range(size):
            mine.append([index for index, ran_on in enumerate(call.ranks) if ran_on == rank])
            rank_rids = [call.rids[index] for index in mine[rank]]
            rank_prompts = [call.prompts[index] for index in mine[rank]]
            batches = self._fake_batches(
                rank_rids, rank_prompts, [cached[index] for index in mine[rank]], max_new_tokens
            )
            if rank == target and batches:
                self._fake_fault_in_batches(fault, batches, rank_rids, rank_prompts)
            rank_batches.append(batches)
        self._fake_decode_to_extend(
            rank_batches, {rid: len(prompt) for rid, prompt in zip(call.rids, call.prompts, strict=True)}
        )
        call.modes.extend(batch["mode"] for batch in rank_batches[0])
        call.rank_modes = [[batch["mode"] for batch in batches] for batches in rank_batches]
        self._write_batches(fault, target, rank_batches, stage)
        if fault == "fault_line":
            record = {"type": "fault", "where": "process_batch_result", "error": "FAKE recorder fault"}
            self._rank_logs(target)[0].write(record)
        if fault == "follower_fault_line":
            self.logs[-1].write({"type": "fault", "where": "process_batch_result", "error": "FAKE recorder fault"})
        if fault == "late_decode":
            late_rids = [call.rids[index] for index in mine[target]]
            self.pending.append((target, {"mode": "DECODE", "rids": late_rids, "ticks": FAKE_DECODE_BASE_TICKS}))
        for rank, prompt in zip(call.ranks, call.prompts, strict=True):
            # A finished request stores its prompt and the generated tokens that have KV: all but the last.
            # The FAKE output tokens are negative numbers, so they equal no token id: not an allocated one, not
            # a seeded one and not an id of a text, which a pool can keep from 0 upwards.
            self.caches[rank].finish_prefill([*prompt, *range(-1, -max_new_tokens, -1)])
        if fault == "deadline":
            self.clock.advance(round(FAKE_TIMEOUT_SECONDS * TICKS_PER_SECOND))

        responses = [
            {
                "rid": rid,
                "prompt_tokens": len(prompt),
                "cached_tokens": hit,
                "completion_tokens": max_new_tokens,
                "finish_type": "length",
                "num_retractions": 0,
            }
            for rid, prompt, hit in zip(call.rids, call.prompts, cached, strict=True)
        ]
        if size > 1:
            # Under DP attention a response names the rank its request ran on.
            for response, rank in zip(responses, call.ranks, strict=True):
                response["dp_rank"] = rank
        if fault == "prompt_count":
            responses[0]["prompt_tokens"] += 1
        elif fault == "retraction":
            responses[-1]["num_retractions"] = 1
        elif fault == "finish_stop":
            responses[0]["finish_type"] = "stop"
        elif fault == "short_completion":
            responses[0]["completion_tokens"] -= 1
        elif fault == "cached_off":
            responses[0]["cached_tokens"] += 1
        elif fault == "missing_key":
            del responses[0]["cached_tokens"]
        elif fault == "short_list":
            responses.pop()
        elif fault == "wrong_rid":
            responses[0]["rid"] = FAKE_FOREIGN_RID
        elif fault == "no_dp_rank":
            del responses[0]["dp_rank"]
        elif fault == "dp_rank_none":
            responses[0]["dp_rank"] = None
        elif fault == "dp_rank_true":
            responses[0]["dp_rank"] = True
        if fault == "stop":
            # FAKE: the engine was told to stop while the call ran; the call still returned.
            self.stopped = True
        elif fault == "stop_answer":
            self.stopped = "yes"
        return responses

    def stop_requested(self) -> object:
        """Answer the question the driver asks after every call, as the engine object of the launcher does."""
        self.stop_questions += 1
        return self.stopped


# ---------------------------------------------------------------------------------------------------------------
# Running the driver against the fakes
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class _FakeRun:
    """One driver run against the fake engine, with what the test planned itself."""

    run: driver.BenchmarkRun
    engine: _FakeEngine
    clock: _FakeClock
    root: Path
    pod: Path
    recorder_dir: Path
    limits: grid.Limits
    settings: driver.RunSettings
    tokens: tuple[int, int]
    # What the test plans its own grid from: the mode, the caps and the text of the points file, or None.
    mode: str
    caps: grid.SampleCaps
    manifest: str | None
    # The text pool and the dataset record of a text run; both None in a run with seeded ids.
    text_pool: object = None
    dataset: dict | None = None

    @property
    def built(self) -> grid.Grid:
        """The grid, planned here by the grid module from the same limits, caps and points file."""
        manifest = None if self.manifest is None else grid.parse_points_manifest(self.manifest)
        return grid.build_grid(self.mode, self.limits, self.caps, manifest=manifest)

    def execute(self, on_grid=None) -> None:
        low, high = self.tokens
        if self.text_pool is None:
            # A run with seeded ids is started without the two arguments of a text run.
            self.run.execute(self.engine, token_low=low, token_high=high, on_grid=on_grid)
        else:
            self.run.execute(
                self.engine,
                token_low=low,
                token_high=high,
                text_pool=self.text_pool,
                dataset=self.dataset,
                on_grid=on_grid,
            )

    def payload(self) -> dict:
        """The one rank result of a run without DP attention."""
        (payload,) = self.run.payloads()
        return payload

    @property
    def dp_size(self) -> int:
        return self.run.dp_size

    def rank_paths(self) -> list[str]:
        """Where the rank files go: rank 0 at the output path, rank ``r`` beside it with ``_dp<r>``."""
        return [
            str(self.pod / ("benchmark.json" if rank == 0 else f"benchmark_dp{rank}.json"))
            for rank in range(self.dp_size)
        ]

    def rank_lines(self, rank: int) -> list[dict]:
        """The batch lines the FAKE leader of an attention-DP rank wrote, in file order."""
        text = (self.recorder_dir / f"sched-{FAKE_FIRST_PID + rank}.jsonl").read_text(encoding="utf-8")
        return [line for line in map(json.loads, text.splitlines()) if line["type"] == "batch"]

    def sent(self) -> list[dict]:
        """The parts of every request id the fake engine received, in order."""
        return [content.parse_request_id(rid) for call in self.engine.calls for rid in call.rids]

    def sent_benchmark_ids(self) -> set[int]:
        return {parts["benchmark_id"] for parts in self.sent()}

    def calls_of(self, benchmark_id: int, stage: str | None = None) -> list[_FakeCall]:
        return [
            call
            for call in self.engine.calls
            if call.key[0] == benchmark_id and (stage is None or call.key[1] == stage)
        ]


def _manifest_text(parsed: dict) -> str:
    """The text of a points file with the points of a parsed manifest (``sglbench_grid.parse_points_manifest``)."""
    return json.dumps(
        {
            "schema_version": parsed["schema_version"],
            "prefill": [
                {"batch_size": batch, "total_prefill_tokens": new, "total_kv_read_tokens": cached}
                for batch, new, cached in parsed["prefill"]
            ],
            "decode": [{"batch_size": batch, "total_kv_read_tokens": cached} for batch, cached in parsed["decode"]],
        }
    )


def _request_document(
    mode: str,
    limits: grid.Limits,
    *,
    processes: int,
    dp_size: int,
    output_path: str,
    caps: grid.SampleCaps,
    manifest: str | None,
    warmup_iterations: int,
    timeout_seconds: float,
) -> dict:
    """A FAKE request for the cell the fake engine stands in for, which SGLang's capability table accepts.

    One rank is a cell of a model without expert layers, tensor-parallel over the FAKE scheduler processes.
    More ranks are a cell of a model with expert layers, its experts spread over the ranks; such a cell declares
    the input blocker, and its prompts are dataset text. The limits are those a FAKE scheduler process reports.
    The token budget of a step is left to the engine: the FAKE limits hold two different budgets for the new
    tokens of a step, and a request names one for both.
    """
    expert = dp_size > 1
    points: dict = {"caps": {name: getattr(caps, field) for name, field in rules.CAP_FIELDS.items()}}
    if manifest is not None:
        points.update(source="manifest", manifest=manifest, sha256=contract.sha256_hex(manifest.encode("utf-8")))
    document = {
        "schema": "aisim.selfbench.request",
        "schema_version": 1,
        "run": {
            "cell_id": "fake-cell",
            "plan_sha256": FAKE_PLAN_SHA256,
            "attempt_id": "attempt",
            "output_path": output_path,
            # A whole number of seconds, as a request carries it; another value is left for the reader to refuse.
            "time_budget_seconds": int(timeout_seconds) if float(timeout_seconds).is_integer() else timeout_seconds,
            "label": FAKE_WORKER_ID,
        },
        "target": {
            "backend": "sglang",
            "backend_version": POD_SGLANG_VERSION,
            "model": {
                "path": FAKE_MODEL["path"],
                "served_name": "FAKE",
                "revision": None,
                "has_expert_layers": expert,
            },
            "layout": {
                "tp": processes // dp_size,
                "pp": 1,
                "dp": dp_size,
                "cp": 1,
                "moe_tp": 1,
                "moe_ep": dp_size if expert else 1,
                "nodes": 1,
            },
        },
        "engine": {
            "kv_cache_dtype": "fp8",
            "limits": {
                "max_num_batched_tokens": None,
                "max_num_seqs": limits.max_running_requests,
                "context_length": _fake_context_length(limits),
            },
        },
        "workload": {"phases": ["prefill", "decode"] if mode == "agg" else [mode], "points": points},
        "measurement": {"warmup_iterations": warmup_iterations},
    }
    if dp_size > 1:
        document["engine"]["environment"] = {rules.INPUT_BLOCKER_VARIABLE: "1"}
    return document


def _engine_parts(document: dict, processes: int) -> dict:
    """FAKE: what a launcher hands over of the ``engine`` block for the engine of ``document``.

    The sizes are the ones an SGLang that resolved the layout of the request reports: ``tp_size`` counts the
    scheduler processes of all ranks, and a model with expert layers has an expert-parallel size.
    """
    target = document["target"]
    expert = target["model"]["has_expert_layers"]
    return {
        "build": dict(FAKE_BUILD),
        "argv": list(FAKE_ARGV),
        "kv_cache": {"argument": FAKE_KV_ARGUMENT},
        "model": {**FAKE_MODEL, "has_expert_layers": expert},
        "native": {
            "tp_size": processes,
            "attn_dp_size": target["layout"]["dp"],
            "moe": {"ep_size": target["layout"]["moe_ep"]} if expert else None,
        },
    }


def _start(
    tmp_path: Path,
    mode: str = "prefill",
    page_size: int = 1,
    *,
    limits: grid.Limits | None = None,
    processes: int | None = None,
    dp_size: int = 1,
    faults: dict | None = None,
    evictions: dict | None = None,
    eviction_ranks: tuple[int, ...] | None = None,
    edit_header=None,
    headers: bool = True,
    prefill_graphs_replay: bool = True,
    tokens: tuple[int, int] = (TOKEN_LOW, TOKEN_HIGH),
    execute: bool = True,
    started_before_seconds: float = 0.0,
    text_pool: object = None,
    dataset: dict | None = None,
    seeded: bool = False,
    caps: grid.SampleCaps = SMALL_CAPS,
    manifest: str | dict | None = None,
    warmup_iterations: int = 5,
    timeout_seconds: float = FAKE_TIMEOUT_SECONDS,
    edit_request=None,
    edit_parts=None,
    pod_environment: dict | None = None,
    **overrides,
) -> _FakeRun:
    """Lay out a pod folder, start a fake engine, build a run and, unless told not to, execute it.

    ``started_before_seconds`` is the FAKE time between the start of the launcher and the run: what an engine
    build would take. ``text_pool`` and ``dataset`` make the run a text run. ``dp_size`` above 1 makes it a run
    with that many attention-DP ranks against a FAKE engine with one scheduler process per rank, for a cell of
    a model with expert layers. Such a run is a text run with the FAKE pool unless a pool is given or
    ``seeded`` is set, which then is a run the rules refuse. ``prefill_graphs_replay`` set to False makes that
    engine one that never turns a decode batch into an extend batch.

    The request is ``_request_document`` for ``mode``, the limits and the layout of the fake engine, ``caps``,
    ``manifest`` (the text of a points file, or a parsed one, which is written out again), the output tokens of
    the warm-up and ``timeout_seconds`` as the time budget. ``edit_request`` changes the document before it is
    written as the text the run is given, and ``edit_parts`` the launcher's parts of the ``engine`` block.
    ``pod_environment`` holds the FAKE variables of the pod the environment record is made from; a run with
    several ranks has the input blocker in it. ``overrides`` replace fields of ``RunSettings``.
    """
    limits = _limits(page_size) if limits is None else limits
    processes = dp_size if processes is None else processes
    if dp_size > 1 and text_pool is None and not seeded:
        text_pool, dataset = _fake_pool(), dict(FAKE_DATASET)
    pod = tmp_path / "pod"
    # Where the launcher puts the recorder files: under the directory of the output path.
    recorder_dir = pod / "sglbench-recorder" / FAKE_RUN_ID
    recorder_dir.mkdir(parents=True)
    clock = _FakeClock()
    engine = _FakeEngine(
        recorder_dir,
        limits,
        clock,
        processes=processes,
        dp_size=dp_size,
        faults=faults,
        evictions=evictions,
        eviction_ranks=eviction_ranks,
        edit_header=edit_header,
        headers=headers,
        prefill_graphs_replay=prefill_graphs_replay,
    )
    if isinstance(manifest, dict):
        manifest = _manifest_text(manifest)
    document = _request_document(
        mode,
        limits,
        processes=processes,
        dp_size=dp_size,
        output_path=str(pod / "benchmark.json"),
        caps=caps,
        manifest=manifest,
        warmup_iterations=warmup_iterations,
        timeout_seconds=timeout_seconds,
    )
    if edit_request is not None:
        edit_request(document)
    # The request as the launcher reads it: the document parsed from the bytes of the file, and their digest.
    data = json.dumps(document).encode("utf-8")
    request = json.loads(data)
    declared = document["engine"].get("environment", {})
    if pod_environment is None:
        pod_environment = dict(declared)
    parts = _engine_parts(document, processes)
    if edit_parts is not None:
        edit_parts(parts)
    values = {
        "request": request,
        "request_sha256": contract.request_sha256(data),
        "run_id": FAKE_RUN_ID,
        "started_at_utc": FAKE_STARTED_AT,
        "environment": contract.environment_record(pod_environment, declared, (), rules.ENVIRONMENT_PREFIXES),
        "expected_scheduler_processes": processes,
        "prefill_max_requests": None,
        "max_queued_requests": None,
        "engine": parts,
        "log_wait_seconds": 2.0,
        "header_wait_seconds": 2.0,
        "content_source": content.CONTENT_SEEDED_IDS if text_pool is None else content.CONTENT_TEXT_CHAINS,
    }
    values.update(overrides)
    settings = driver.RunSettings(**values)
    started_at = clock.read() - started_before_seconds
    run = driver.BenchmarkRun(
        settings,
        recorder_dir,
        started_at=started_at,
        clock=clock.read,
        sleep=clock.sleep,
        now=lambda: FAKE_COMPLETED_AT,
    )
    fake = _FakeRun(
        run,
        engine,
        clock,
        tmp_path,
        pod,
        recorder_dir,
        limits,
        settings,
        tokens,
        mode,
        caps,
        manifest,
        text_pool,
        dataset,
    )
    if execute:
        fake.execute()
    return fake


def _start_text(tmp_path: Path, mode: str = "prefill", page_size: int = 1, **options) -> _FakeRun:
    """``_start`` for a text run: a real pool over the FAKE conversations and the FAKE dataset record."""
    options.setdefault("text_pool", _fake_pool())
    options.setdefault("dataset", dict(FAKE_DATASET))
    return _start(tmp_path, mode, page_size, **options)


def _expected_sample(point: grid.Point, rank: int = 0) -> float:
    """The FAKE sample a point must carry on one attention-DP rank, worked out here from the FAKE timings.

    The batch size and the token counts of a point are those of ONE rank. The FAKE process of rank ``r``
    delivers every output seven ticks per rank later than rank 0, which shows in a prefill sample (launch to
    output) and not in a decode step (output to output).
    """
    if point.phase == grid.PREFILL:
        return (FAKE_EXTEND_BASE_TICKS + point.batch_size * point.new_tokens + 7 * rank) / TICKS_PER_SECOND
    return (FAKE_DECODE_BASE_TICKS + point.batch_size) * 10 / TICKS_PER_SECOND


def _expected_steps(point: grid.Point) -> list[float]:
    return [
        (FAKE_DECODE_BASE_TICKS + point.batch_size) * tenths / TICKS_PER_SECOND for tenths in FAKE_DECODE_STEP_TENTHS
    ]


def _expected_state(point: grid.Point) -> tuple[str, str | None]:
    """The state of a point's row and how it came to exist: real through a seed request, or not applicable."""
    if point.phase == grid.DECODE or point.cached_tokens:
        return "real", "radix_cache_seed"
    return "not_applicable", None


def _error(reason: str, engine_message: str | None = None) -> dict:
    """The ``error`` block of a failed result for a failure in one line: ``<word>`` or ``<word>: <detail>``."""
    word, _, detail = reason.partition(": ")
    return {"reason": word, "detail": detail or None, "engine_message": engine_message}


def _native(payload: dict) -> dict:
    """What a result holds under SGLang's own names and the driver's: its ``engine.native`` block."""
    return payload["engine"]["native"]


def _assert_step_record(fpm: dict, point: grid.Point, rank: int) -> None:
    """A step record holds the FAKE sample of its rank, every raw sample of the point and the worker id."""
    assert (fpm["dp_rank"], fpm["wall_time"], fpm["worker_id"]) == (rank, _expected_sample(point, rank), FAKE_WORKER_ID)
    assert fpm["scheduled_requests"] == artifact.scheduled_requests(point.as_dict())
    times = [sample["wall_time"] for sample in fpm["samples"]]
    if point.phase == grid.DECODE:
        # The six FAKE steps in order; the steps 3 to 5 are kept, and their upper median is the sample.
        kept = _expected_steps(point)[2:5]
        assert times == _expected_steps(point)
        assert fpm["estimate"] == {
            "method": "upper_median",
            "sample_indices": [2, 3, 4],
            "spread": pytest.approx((max(kept) - min(kept)) / _expected_sample(point)),
            "repeats": 0,
        }
        assert {sample["basis"] for sample in fpm["samples"]} == {"decode_step_output_to_output"}
        # A step starts where the step before it ended, on the clock of the rank's scheduler process.
        assert [sample["start"] for sample in fpm["samples"][1:]] == [sample["end"] for sample in fpm["samples"][:-1]]
    else:
        assert times == [_expected_sample(point, rank)]
        assert fpm["estimate"] == {"method": "single_sample", "sample_indices": [0], "spread": None, "repeats": 0}
        (sample,) = fpm["samples"]
        assert sample["basis"] == "extend_batch_launch_to_output"
    for sample in fpm["samples"]:
        assert list(sample) == ["index", "wall_time", "basis", "start", "end", "graph"]
        assert sample["end"] - sample["start"] == pytest.approx(sample["wall_time"], abs=1e-9)
        assert sample["graph"] is None


def _assert_ranks_accepted(fake: _FakeRun) -> list[dict]:
    """A complete run: write it, then the contract validator and the gate's check accept every file.

    Returns the rank files as they are on disk, in rank order.
    """
    built = fake.built
    size = fake.dp_size
    assert (fake.run.status, fake.run.reason, fake.run.stop_reason) == ("complete", None, None)
    assert fake.run.exit_code == 0
    written = fake.run.write()
    rank_paths = fake.rank_paths()
    merged_path = fake.pod / "benchmark_merged.json"
    assert written == {"status": "complete", "paths": [*rank_paths, str(merged_path)]}
    assert sorted(path.name for path in fake.pod.glob("benchmark*")) == sorted(
        [*(Path(path).name for path in rank_paths), merged_path.name]
    )
    on_disk = _contract(rank_paths, merged_path)
    assert on_disk == fake.run.payloads()
    measured = 0.0
    for point in built.points:
        measured += max(_expected_sample(point, rank) for rank in range(size))
    for rank, payload in enumerate(on_disk):
        assert (payload["status"], payload["valid"]) == ("complete", True)
        assert (payload["stop_reason"], payload["error"], payload["errors"]) == (None, None, [])
        assert payload["request"] == fake.settings.request
        assert (payload["engine"]["layout"]["dp_size"], payload["engine"]["layout"]["dp_rank"]) == (size, rank)
        assert payload["coverage"] == {
            "expected_points": len(built.points),
            "completed_points": len(built.points),
            "skipped_points": 0,
        }
        assert (payload["run"]["run_id"], payload["grid"]["digest"]) == (FAKE_RUN_ID, built.digest)
        # The time of a point is the slowest rank's sample, and the run's measured time their sum in id order.
        assert payload["run"]["measured_seconds"] == measured
        for point, row in zip(built.points, payload["results"], strict=True):
            # A row holds the record of its own rank: the rank's FAKE sample, and the batch size and the token
            # counts of ONE rank, which are the point's.
            (fpm,) = row["fpms"]
            assert (row["point"], row["state"], row["state_method"]) == (point.as_dict(), *_expected_state(point))
            _assert_step_record(fpm, point, rank)
        # The ranks differ in the rank of their layout and in the step record of each row, and in nothing else.
        assert {key: value for key, value in payload.items() if key not in ("engine", "results")} == {
            key: value for key, value in on_disk[0].items() if key not in ("engine", "results")
        }
        assert payload["engine"] == on_disk[0]["engine"] | {
            "layout": on_disk[0]["engine"]["layout"] | {"dp_rank": rank}
        }
    merged = json.loads(merged_path.read_text(encoding="utf-8"))
    assert merged["artifact_type"] == "merged"
    assert [entry["name"] for entry in merged["files"]] == [Path(path).name for path in rank_paths]
    for row, *rank_rows in zip(merged["results"], *(payload["results"] for payload in on_disk), strict=True):
        # A merged row holds the record of every rank.
        assert row["fpms"] == [rank_row["fpms"][0] for rank_row in rank_rows]
    gate = _gate(rank_paths, fake.mode)
    assert gate.returncode == GATE_ACCEPT, gate.stderr
    return on_disk


def _assert_accepted(fake: _FakeRun) -> dict:
    """A complete run without DP attention: both checkers accept it. Returns its one rank file as it is on disk."""
    (on_disk,) = _assert_ranks_accepted(fake)
    return on_disk


def _assert_rejected(fake: _FakeRun, status: str) -> dict:
    """A run that is not complete: write it, then the contract validator accepts the files and the gate fails the pod.

    Returns the file of rank 0. A run with several attention-DP ranks writes one file per rank, all with the
    same status.
    """
    written = fake.run.write()
    assert fake.run.status == status
    rank_paths = fake.rank_paths()
    merged_path = fake.pod / "benchmark_merged.json"
    if status == "failed":
        # A failed run has no merged file.
        assert written == {"status": "failed", "paths": rank_paths}
        assert not merged_path.exists()
        on_disk = _contract(rank_paths)
    else:
        assert written == {"status": "partial", "paths": [*rank_paths, str(merged_path)]}
        on_disk = _contract(rank_paths, merged_path)
    assert on_disk == fake.run.payloads()
    for rank, payload in enumerate(on_disk):
        assert (payload["status"], payload["valid"]) == (status, False)
        assert payload["request"] == fake.settings.request
        assert payload["stop_reason"] == fake.run.stop_reason
        if "engine" in payload:
            layout = payload["engine"]["layout"]
            assert (layout["dp_size"], layout["dp_rank"]) == (fake.dp_size, rank)
    gate = _gate(rank_paths, fake.mode)
    assert gate.returncode == GATE_INVALID
    assert f"status={status!r} valid=False" in gate.stderr
    return on_disk[0]


def _assert_point_failed(fake: _FakeRun, victim: grid.Point, reason: str) -> dict:
    """The run stopped at ``victim`` with ``reason``: nothing after it was sent and the result names it.

    ``reason`` is the failure in one line, ``<word>: <detail>``.
    """
    message = f"benchmark_id={victim.benchmark_id}: benchmark point failed: {reason}"
    assert (fake.run.status, fake.run.reason, fake.run.stop_reason) == ("failed", message, None)
    assert max(fake.sent_benchmark_ids()) == victim.benchmark_id
    on_disk = _assert_rejected(fake, "failed")
    word, _, detail = reason.partition(": ")
    assert on_disk["error"] == {
        "reason": word,
        "detail": f"benchmark_id={victim.benchmark_id}: {detail}",
        "engine_message": None,
    }
    assert (on_disk["errors"], on_disk["stop_reason"]) == ([message], None)
    assert fake.run.exit_code == 65
    # The failed point is recorded whole, and it is no skipped point: the run ended on it.
    assert {"kind": "failed_point", "point": victim.as_dict()} in on_disk["diagnostics"]
    assert on_disk["skipped_points"] == []
    assert on_disk["coverage"] == {
        "expected_points": len(fake.built.points),
        "completed_points": victim.benchmark_id - 1,
        "skipped_points": 0,
    }
    # The rows of the points before it are kept.
    assert [row["point"] for row in on_disk["results"]] == fake.built.point_dicts()[: victim.benchmark_id - 1]
    return on_disk


def _assert_failed_before_the_grid(fake: _FakeRun, reason: str) -> dict:
    """The run failed before it had a grid: no request was sent and the result has no grid and no expected point."""
    assert (fake.run.status, fake.run.reason) == ("failed", reason)
    assert fake.engine.calls == []
    on_disk = _assert_rejected(fake, "failed")
    assert (on_disk["error"], on_disk["errors"]) == (_error(reason), [reason])
    assert "grid" not in on_disk and "protocol" not in on_disk
    assert on_disk["coverage"] == {"expected_points": 0, "completed_points": 0, "skipped_points": 0}
    return on_disk


def _victim(fake: _FakeRun, *, batch: int = 2, cached: bool = True) -> grid.Point:
    """A planned point after the first two with at least ``batch`` requests and, if asked, cached tokens."""
    for point in fake.built.points[2:]:
        expected = grid.expected_cached_tokens(point.phase, point.cached_tokens, fake.limits.page_size)
        if point.batch_size >= batch and bool(expected) == cached:
            return point
    raise AssertionError("the planned grid has no such point")


def _plan_only(tmp_path: Path, mode: str, page_size: int = 1, **options) -> _FakeRun:
    """A run that is laid out but not executed, to pick a victim from its planned grid."""
    return _start(tmp_path / "plan", mode, page_size, execute=False, **options)


# ---------------------------------------------------------------------------------------------------------------
# Complete runs: both checkers accept
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("mode", ["prefill", "decode", "agg"])
def test_complete_run_of_the_default_grid_passes_the_validator_and_the_gate(tmp_path, mode, page_size):
    fake = _start(tmp_path, mode, page_size, caps=grid.SampleCaps())

    built = fake.built
    assert len(built.points) > 50 and built.missing_phases == () and built.source == "generated"
    on_disk = _assert_accepted(fake)

    assert list(on_disk) == [
        *("schema", "schema_version", "artifact_type", "status", "valid", "stop_reason", "error", "errors"),
        *("run", "producer", "request", "environment", "checks", "engine", "protocol", "grid"),
        *("coverage", "results", "skipped_points", "diagnostics"),
    ]
    assert (on_disk["schema"], on_disk["schema_version"], on_disk["artifact_type"]) == (
        "aisim.selfbench.result",
        4,
        "rank",
    )
    # The run block: the ids of the request, the digest of its bytes, the two FAKE wall-clock times, and the
    # elapsed time on the fake clock, from the start of execute to its end.
    assert on_disk["run"] == {
        "run_id": FAKE_RUN_ID,
        "cell_id": "fake-cell",
        "plan_sha256": FAKE_PLAN_SHA256,
        "attempt_id": "attempt",
        "request_sha256": fake.settings.request_sha256,
        "started_at": FAKE_STARTED_AT,
        "completed_at": FAKE_COMPLETED_AT,
        "elapsed_seconds": fake.clock.read() - 5000.0,
        "measured_seconds": sum(_expected_sample(point) for point in built.points),
    }
    assert on_disk["producer"] == {"name": "aisim_sglbench", "version": 2, "backend": "sglang", "variant": None}
    assert on_disk["environment"] == {"retired_set": [], "engine": {}, "declared": {}}
    # Every fact the request names was resolved as asked, and the rows are the ones the rules give for the
    # engine block of the result.
    assert [(row["rule"], row["verdict"]) for row in on_disk["checks"]] == [
        ("release", "pass"),
        ("layout", "pass"),
        ("model.has_expert_layers", "pass"),
        ("kv_cache.argument", "pass"),
        ("kv_cache.prefix_cache", "pass"),
        ("kv_cache.stored_dtype", "pass"),
        ("limits.context_length", "pass"),
        ("limits.max_num_seqs", "pass"),
    ]
    assert on_disk["checks"] == rules.fact_checks(fake.settings.request, on_disk["engine"])
    assert (on_disk["skipped_points"], on_disk["diagnostics"]) == ([], [])

    limits = fake.limits.as_dict()
    stats = _native(on_disk)["content"]["issued"]
    need = _native(on_disk)["first_token_need"]
    assert on_disk["engine"] == {
        "name": "sglang",
        "version": "0.5.23",
        "build": FAKE_BUILD,
        "argv": FAKE_ARGV,
        "layout": {"tp": 1, "pp": 1, "dp": 1, "cp": 1, "moe_tp": 1, "moe_ep": 1, "dp_size": 1, "dp_rank": 0},
        "limits": {
            "max_num_batched_tokens": limits["chunked_prefill_size"],
            "max_num_seqs": limits["max_running_requests"],
            "context_length": limits["max_req_input_len"] + 6,
            "max_kv_tokens": limits["max_total_num_tokens"],
            "kv_block_tokens": page_size,
            "scope": "identical",
        },
        "graphs": {
            "decode_batch_sizes": [1, 2, 4, 8],
            "prefill_token_sizes": [4, 8, 16, 32, 64],
            "resolution": "resolved",
        },
        "kv_cache": {
            "dtype": "fp8",
            "stored_dtype": FAKE_KV_STORED_DTYPE,
            "argument": FAKE_KV_ARGUMENT,
            "prefix_cache": True,
        },
        "model": {**FAKE_MODEL, "has_expert_layers": False},
        "host": FAKE_HOST,
        "native": {
            "tp_size": 1,
            "attn_dp_size": 1,
            "moe": None,
            "limits": limits,
            "staging": "one_batch_call",
            "recorder_format": 3,
            "scheduler_processes": 1,
            "enable_overlap": True,
            "content": {"issued": stats, "pool": None},
            "restaged_points": [],
            "self_test": ["batch_shape", "aligned_prefix", "unaligned_prompt", "seven_token_run"],
            "first_token_need": need,
        },
    }

    # How the points were measured. Both kinds of cached state are real, each for the phase that has it.
    real = {"requested": "auto", "resolved": "real", "method": "radix_cache_seed", "reason": None}
    none = {"requested": "auto", "resolved": None, "method": None, "reason": None}
    protocol = {
        "content": {
            "source": "seeded_token_ids",
            "seed": "0",
            "identity": "sglbench-content-v1",
            "token_range": [TOKEN_LOW, TOKEN_HIGH],
            "dataset": None,
        },
        "state": {
            "prefill_prefix": none if mode == "decode" else real,
            "decode_context": none if mode == "prefill" else real,
        },
        "timing": {
            "metric": "wall_time",
            "clock": "host",
            "requested": "host",
            "status": "unavailable",
            "reason": "an SGLang step is timed on the monotonic clock of its scheduler process; no GPU time is taken",
        },
        "warmup": {"iterations": 5, "prompt_tokens": 256},
        "ranks": {"alignment": None},
    }
    if mode != "decode":
        protocol["prefill"] = {"samples": 1, "basis": "extend_batch_launch_to_output"}
    if mode != "prefill":
        protocol["decode"] = {
            "raw_steps": 6,
            "kept_steps": [2, 3, 4],
            "reduction": "upper_median",
            "basis": "decode_step_output_to_output",
        }
    assert on_disk["protocol"] == protocol
    assert content.STREAM_DOMAIN == "sglbench-content-v1"

    # The grid block: the digest and the size of the grid this test planned itself, and the inputs the rule
    # function planned it from, with which it plans the same points again.
    inputs = on_disk["grid"]["inputs"]
    assert on_disk["grid"] == {
        "digest": built.digest,
        "source": "generated",
        "rules": {"name": "sglbench_rules", "version": 1},
        "inputs": inputs,
        "expected_points": len(built.points),
        "missing_phases": [],
        "excluded": on_disk["grid"]["excluded"],
    }
    assert inputs == {
        "phases": ["prefill", "decode"] if mode == "agg" else [mode],
        "source": "generated",
        "limits": limits,
        "caps": {
            "prefill_new_token_samples": 64,
            "prefill_cached_token_samples": 16,
            "prefill_batch_size_samples": 3,
            "decode_context_token_samples": 128,
            "decode_batch_size_samples": 128,
            "decode_max_batch_size": None,
        },
        "manifest": None,
    }
    again = rules.grid(inputs)
    assert (again["points"], again["digest"]) == (built.point_dicts(), built.digest)
    assert on_disk["grid"]["excluded"] == again["excluded"] and again["excluded"]

    # The first tokens the run was planned to take are the ones the content plan issued: no re-stage happened.
    zero_cached_batches = [
        point.batch_size for point in built.points if point.phase == "prefill" and not point.cached_tokens
    ]
    zero_cached = sum(zero_cached_batches)
    slot_batches = [point.batch_size for point in built.points if point.phase == "decode" or point.cached_tokens]
    assert need == {
        "slots": max(slot_batches),
        "zero_cached_prefill_prompts": 2 * zero_cached,
        "warmup_prompts": 1,
        "self_test_free_prompts": 4,
        "restage_reserve": 2 * max(zero_cached_batches, default=0),
        "total": need["total"],
    }
    assert need["total"] == sum(value for key, value in need.items() if key != "total")
    assert (stats["slots"], stats["zero_cached_prompts"], stats["free_prompts"]) == (
        need["slots"],
        need["zero_cached_prefill_prompts"],
        need["self_test_free_prompts"] + need["warmup_prompts"],
    )
    # A decode prompt is issued for the decode points only: the self-test sends none on a plan slot.
    assert stats["decode_prompts"] == sum(point.batch_size for point in built.points if point.phase == "decode")
    if mode == "agg":
        # AISim launches one phase per cell: a gate started for one phase refuses the file of both.
        assert _gate([str(fake.pod / "benchmark.json")], "prefill").returncode == GATE_INVALID


def test_the_stages_of_each_point_are_sent_in_order_with_the_planned_prompts(tmp_path):
    fake = _start(tmp_path, "agg")
    built = fake.built
    plan = content.ContentPlan("0", TOKEN_LOW, TOKEN_HIGH)

    for point in built.points:
        calls = fake.calls_of(point.benchmark_id)
        batch = point.batch_size
        if point.phase == "prefill":
            stages = ["seed", "warm", "meas"] if point.cached_tokens else ["warm", "meas"]
            assert [call.key for call in calls] == [(point.benchmark_id, stage, 0) for stage in stages]
            # Every call of a prefill point asks for one output token and ran as one extend batch, the seed
            # aside: a seed above the chunk budget is cut into several, which is allowed.
            assert [call.max_new_tokens for call in calls] == [1] * len(stages)
            warm, meas = calls[-2:]
            assert warm.modes == meas.modes == ["EXTEND"]
            assert all(set(call.modes) == {"EXTEND"} for call in calls)
            prompt_tokens = point.cached_tokens + point.new_tokens
            for call in (warm, meas):
                assert [len(prompt) for prompt in call.prompts] == [prompt_tokens] * batch
            if point.cached_tokens:
                # The seed is the slot's first k tokens, and both shots start with it and differ after it.
                assert calls[0].prompts == [plan.slot_prefix(0, slot, point.cached_tokens) for slot in range(batch)]
                for slot in range(batch):
                    assert warm.prompts[slot][: point.cached_tokens] == calls[0].prompts[slot]
                    assert meas.prompts[slot][: point.cached_tokens] == calls[0].prompts[slot]
                    assert warm.prompts[slot][point.cached_tokens] != meas.prompts[slot][point.cached_tokens]
        else:
            seed, run = calls
            assert [call.key for call in calls] == [(point.benchmark_id, "seed", 0), (point.benchmark_id, "run", 0)]
            assert (seed.max_new_tokens, run.max_new_tokens) == (1, 7)
            # The seed and the run send the same prompts: the slot's first k - 3 tokens.
            assert (
                seed.prompts
                == run.prompts
                == [plan.slot_prefix(0, slot, point.cached_tokens - 3) for slot in range(batch)]
            )
            assert run.modes[-6:] == ["DECODE"] * 6 and set(run.modes[:-6]) == {"EXTEND"}
        for call in calls:
            assert [content.parse_request_id(rid)["slot"] for rid in call.rids] == list(range(batch))
    # Points run in grid order and nothing else was sent for a point.
    order = [call.key[0] for call in fake.engine.calls if call.key[0]]
    assert order == sorted(order) and set(order) == {point.benchmark_id for point in built.points}


def test_request_fields(tmp_path):
    fake = _start(tmp_path, "agg")
    assert fake.run.status == "complete"

    rids = [rid for call in fake.engine.calls for rid in call.rids]
    for call in fake.engine.calls:
        # Three arguments and nothing else: no sampling option, priority, salt or logprob request.
        assert call.extra == ((), {})
        assert len(call.rids) == len(call.prompts) >= 1
        assert all(
            type(token) is int and TOKEN_LOW <= token < TOKEN_HIGH for prompt in call.prompts for token in prompt
        )
        benchmark_id, stage, attempt = call.key
        for slot, rid in enumerate(call.rids):
            # The id is the content module's, with the first eight characters of the run id, rank 0 and the slot.
            assert rid == f"sglb-{FAKE_RUN_TAG}-p{benchmark_id}-{stage}{attempt}-r0-s{slot}-e"
            assert rid == content.request_id(FAKE_RUN_ID[:8], benchmark_id, stage, attempt, 0, slot)
        assert call.max_new_tokens == {"seed": 1, "warm": 1, "meas": 1, "run": 7}.get(stage, call.max_new_tokens)
    # One id per request, never repeated, and none a prefix of another (SGLang aborts by id prefix).
    assert len(set(rids)) == len(rids)
    assert not any(longer.startswith(shorter) for shorter, longer in itertools.pairwise(sorted(rids)))
    # The calls outside any point come first: benchmark id 0, stage "free", numbered in the attempt field.
    free = [call for call in fake.engine.calls if call.key[0] == 0]
    assert fake.engine.calls[: len(free)] == free
    assert [call.key for call in free] == [(0, "free", number) for number in range(7)]
    assert [len(call.prompts) for call in free] == [2, 2, 2, 2, 2, 2, 1]
    assert [call.max_new_tokens for call in free] == [1, 1, 1, 1, 1, 7, 5]
    # The self-test: G = 16 tokens at page size 1. The warm-up: one prompt of 256 tokens.
    assert [len(call.prompts[0]) for call in free] == [16, 16, 32, 39, 39, 16, 256]
    assert free[FREE_UNALIGNED_SEED].prompts == free[FREE_UNALIGNED_AGAIN].prompts
    assert free[FREE_SEVEN_TOKEN_RUN].modes == ["EXTEND"] + ["DECODE"] * 6
    # No decode prompt was sent on a plan slot before the prefill points: the seven-token run of the self-test
    # starts with first tokens that no slot sequence owns.
    plan = content.ContentPlan("0", TOKEN_LOW, TOKEN_HIGH)
    slot_first_tokens = {plan.slot_prefix(0, slot, 1)[0] for slot in range(fake.limits.max_running_requests)}
    assert not {prompt[0] for prompt in free[FREE_SEVEN_TOKEN_RUN].prompts} & slot_first_tokens
    assert {prompt[0] for prompt in free[FREE_ALIGNED_SEED].prompts} <= slot_first_tokens


def test_a_manifest_point_that_does_not_fit_is_rejected_before_any_request(tmp_path):
    # A manifest point that does not fit is refused when the grid is planned, before any request.
    bad = json.dumps(
        {
            "schema_version": 1,
            "prefill": [{"batch_size": 1, "total_prefill_tokens": 8, "total_kv_read_tokens": 8}],
            "decode": [],
        }
    )
    refused = _start(tmp_path / "refused", "prefill", 16, limits=_limits(16), manifest=bad)
    assert refused.run.reason.startswith(
        "rejected: prefill[0]: explicit benchmark point is infeasible: reason=cached_not_page_aligned "
    )
    assert refused.run.exit_code == 64
    # No grid was planned: the result has no grid block and no expected point.
    on_disk = _assert_failed_before_the_grid(refused, refused.run.reason)
    # The facts of the engine had been accepted by then.
    assert "engine" in on_disk and {row["verdict"] for row in on_disk["checks"]} == {"pass"}


def test_a_points_file_that_cannot_be_parsed_is_rejected_before_any_request(tmp_path):
    fake = _start(tmp_path, "prefill", manifest="FAKE: not a points file")
    assert fake.run.reason.startswith("rejected: ") and fake.run.exit_code == 64
    _assert_failed_before_the_grid(fake, fake.run.reason)


def test_the_points_of_a_manifest_are_the_grid_of_the_run(tmp_path):
    points = {
        "schema_version": 3,
        "prefill": [{"batch_size": 2, "total_prefill_tokens": 8, "total_kv_read_tokens": 32}],
        "decode": [{"batch_size": 3, "total_kv_read_tokens": 96}],
    }
    text = json.dumps(points)
    fake = _start(tmp_path, "agg", manifest=text)

    built = fake.built
    assert built.source == "manifest" and [point.phase for point in built.points] == ["prefill", "decode"]
    on_disk = _assert_accepted(fake)
    # The request echo holds the text of the points file and its digest, and the grid block the parsed points
    # among the inputs the rule function plans the same grid from again.
    asked = on_disk["request"]["workload"]["points"]
    assert (asked["source"], asked["manifest"]) == ("manifest", text)
    assert asked["sha256"] == contract.sha256_hex(text.encode("utf-8"))
    inputs = on_disk["grid"]["inputs"]
    assert (inputs["source"], inputs["manifest"]) == (
        "manifest",
        {"schema_version": 3, "prefill": [[2, 8, 32]], "decode": [[3, 96]]},
    )
    assert on_disk["grid"] == {
        "digest": built.digest,
        "source": "manifest",
        "rules": {"name": "sglbench_rules", "version": 1},
        "inputs": inputs,
        "expected_points": 2,
        "missing_phases": [],
        "excluded": [],
    }
    again = rules.grid(inputs)
    assert (again["points"], again["digest"]) == (built.point_dicts(), built.digest)


# ---------------------------------------------------------------------------------------------------------------
# Re-stage after a wrong cached count
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_one_eviction_is_recovered_by_the_one_restage(tmp_path, mode):
    victim = _victim(_plan_only(tmp_path, mode))
    fake = _start(tmp_path, mode, evictions={victim.benchmark_id: 1})

    stages = ["seed", "warm", "meas"] if mode == "prefill" else ["seed", "run"]
    assert [call.key for call in fake.calls_of(victim.benchmark_id)] == [
        (victim.benchmark_id, stage, attempt) for attempt in (0, 1) for stage in stages
    ]
    # No other point was staged twice.
    assert {parts["benchmark_id"] for parts in fake.sent() if parts["attempt"] and parts["benchmark_id"]} == {
        victim.benchmark_id
    }
    on_disk = _assert_accepted(fake)
    assert _native(on_disk)["restaged_points"] == [victim.benchmark_id]


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_two_evictions_fail_the_point(tmp_path, mode):
    victim = _victim(_plan_only(tmp_path, mode))
    fake = _start(tmp_path, mode, evictions={victim.benchmark_id: 2})

    expected = grid.expected_cached_tokens(mode, victim.cached_tokens, 1)
    stage = "meas" if mode == "prefill" else "run"
    first_rid = f"sglb-{FAKE_RUN_TAG}-p{victim.benchmark_id}-{stage}1-r0-s0-e"
    on_disk = _assert_point_failed(
        fake,
        victim,
        f"cached_state_validation_failed: {victim.batch_size} of {victim.batch_size} request(s) report another "
        f"cached count than the planned {expected}: {first_rid} reports 0",
    )
    # The point was tried exactly twice.
    attempts = collections.Counter(call.key[2] for call in fake.calls_of(victim.benchmark_id, stage))
    assert attempts == {0: 1, 1: 1}
    assert _native(on_disk)["restaged_points"] == [victim.benchmark_id]


def test_a_wrong_cached_count_in_the_warm_shot_restages_at_once(tmp_path):
    victim = _victim(_plan_only(tmp_path, "prefill"))
    fake = _start(tmp_path, "prefill", faults={(victim.benchmark_id, "warm", 0): "cached_off"})

    # The measured shot of the first attempt was not sent.
    assert [call.key[1:] for call in fake.calls_of(victim.benchmark_id)] == [
        ("seed", 0),
        ("warm", 0),
        ("seed", 1),
        ("warm", 1),
        ("meas", 1),
    ]
    assert _native(_assert_accepted(fake))["restaged_points"] == [victim.benchmark_id]


def test_cached_tokens_of_the_measured_batch_that_differ_from_the_plan_restage_the_point(tmp_path):
    # The responses report the planned count and the recorder line of the kept batch does not.
    victim = _victim(_plan_only(tmp_path, "prefill"))
    once = _start(tmp_path / "once", "prefill", faults={(victim.benchmark_id, "meas", 0): "wrong_prefix_lens"})
    assert _native(_assert_accepted(once))["restaged_points"] == [victim.benchmark_id]

    faults = {(victim.benchmark_id, "meas", attempt): "wrong_prefix_lens" for attempt in (0, 1)}
    twice = _start(tmp_path / "twice", "prefill", faults=faults)
    planned = victim.batch_size * victim.cached_tokens
    _assert_point_failed(
        twice,
        victim,
        f"cached_state_validation_failed: sum_prefill_kv_tokens is {planned + 1} in the kept batch, "
        f"the point plans {planned}",
    )


def test_requests_of_the_kept_batch_that_trade_tokens_restage_the_point(tmp_path):
    # FAKE: the first request has one cached token fewer than planned and computes one more, and the second
    # makes up for it, so both sums of the recorder line are the planned ones. Each request is held to the
    # shape of the point: it is staged again as after an eviction, and fails as one on the second miss.
    victim = _victim(_plan_only(tmp_path, "prefill"))
    once = _start(tmp_path / "once", "prefill", faults={(victim.benchmark_id, "meas", 0): "tokens_traded"})
    assert _native(_assert_accepted(once))["restaged_points"] == [victim.benchmark_id]

    faults = {(victim.benchmark_id, "meas", attempt): "tokens_traded" for attempt in (0, 1)}
    twice = _start(tmp_path / "twice", "prefill", faults=faults)
    last = twice.calls_of(victim.benchmark_id, "meas")[-1]
    (line,) = [line for line in twice.rank_lines(0) if set(line["rids"]) & set(last.rids)]
    planned = (victim.batch_size * victim.cached_tokens, victim.batch_size * victim.new_tokens)
    assert (sum(line["prefix_lens"]), line["extend_num_tokens"]) == planned
    _assert_point_failed(
        twice,
        victim,
        f"cached_state_validation_failed: a request of the kept batch (seq {line['seq']}) has "
        f"{victim.cached_tokens - 1} cached tokens, the point plans {victim.cached_tokens} for each",
    )


def test_a_cached_count_in_the_line_of_a_decode_run_that_differs_from_the_plan_restages_the_point(tmp_path):
    # The responses report the planned cached count and every request computes the planned tokens, while the
    # recorder line of the run's extend batch gives one request another prefix. The context of the point is
    # then not the recorded one: it is staged again, and fails as a cache miss the second time.
    victim = _victim(_plan_only(tmp_path, "decode"))
    once = _start(tmp_path / "once", "decode", faults={(victim.benchmark_id, "run", 0): "wrong_prefix_lens"})
    assert _native(_assert_accepted(once))["restaged_points"] == [victim.benchmark_id]

    faults = {(victim.benchmark_id, "run", attempt): "wrong_prefix_lens" for attempt in (0, 1)}
    twice = _start(tmp_path / "twice", "decode", faults=faults)
    last = twice.calls_of(victim.benchmark_id, "run")[-1]
    extend = [line for line in twice.rank_lines(0) if line["mode"] == "EXTEND" and set(line["rids"]) & set(last.rids)]
    planned = grid.expected_cached_tokens("decode", victim.cached_tokens, 1)
    _assert_point_failed(
        twice,
        victim,
        f"cached_state_validation_failed: a request of extend batch seq {extend[0]['seq']} has "
        f"{planned + 1} cached tokens, the point plans {planned} for each",
    )


def test_a_kept_batch_that_missed_the_cache_is_restaged_and_not_blamed_on_its_token_count(tmp_path):
    # The recorder line of the kept batch says that nothing was cached and every prompt was computed whole,
    # while the responses report the planned counts. Two counters then differ from the plan. The cached tokens
    # are compared first, so the point is staged again as after an eviction, and fails as one on the second miss.
    victim = _victim(_plan_only(tmp_path, "prefill"))
    faults = {(victim.benchmark_id, "meas", attempt): "line_missed_the_cache" for attempt in (0, 1)}
    fake = _start(tmp_path, "prefill", faults=faults)

    planned = victim.batch_size * victim.cached_tokens
    _assert_point_failed(
        fake,
        victim,
        f"cached_state_validation_failed: sum_prefill_kv_tokens is 0 in the kept batch, the point plans {planned}",
    )
    assert _native(fake.payload())["restaged_points"] == [victim.benchmark_id]


# ---------------------------------------------------------------------------------------------------------------
# Validity checks: each one fails the point at once, with its reason
# ---------------------------------------------------------------------------------------------------------------

_RID = "sglb-fa4e0123-p{id}-{stage}0-r0-s{slot}-e"
_SIZE = "measured_batch_size_mismatch"
_TOKENS = "measured_prefill_tokens_mismatch"
_CONTEXT = "measured_decode_context_mismatch"
_INCOMPLETE = "sglang:request_not_completed"
_RECORDER = "sglang:recorder_fault: sched-4100.jsonl"

# The reasons are filled in from the victim and from the FAKE leader log. "{seq}" is the seq of the first batch
# of the faulty call, "{b}" the batch size, "{bn}" the planned new tokens of the batch, "{p}" the prompt tokens
# of a request, "{m}" the output tokens asked for and "{e}" the tokens a request computes in the extend batch
# of a decode run. "{n}" is the planned new tokens of one request. A digit after a name is added, and a zero
# subtracts one: "{b1}" is b + 1, "{b0}" is b - 1.
_FOREIGN_IN_EXTEND = (
    _SIZE + ": the extend batch (seq {seq}) holds {b1} request(s), 1 of them foreign, "
    "expected exactly the {b} of the call"
)
_SPLIT = _SIZE + ": the call ran as 2 extend batches of [1, 1] requests, expected one of 2"
_CHUNKED = _TOKENS + ": {rid0} is in 2 extend batches: the request was chunked"
_DECODE_AFTER = _TOKENS + ": a DECODE batch (seq {seq1}) holds requests of a one-token call"
_TOKENS_REPORTED = _TOKENS + ": the extend batch (seq {seq}) reports {bn1} computed tokens and its requests sum to {bn}"
_TOKENS_COUNTED = _TOKENS + ": sum_prefill_tokens is {bn1} in the kept batch, the point plans {bn}"
_UNEVEN = _TOKENS + ": a request of the kept batch (seq {seq}) computes {n1} tokens, the point plans {n} for each"
_PROMPT = _TOKENS + ": {rid0}: the engine reports {p1} prompt tokens, the prompt has {p}"
_RETRACTED = _INCOMPLETE + ": {rid_last}: finish_type='length', completion_tokens={m} of {m}, num_retractions=1"
_STOPPED = _INCOMPLETE + ": {rid0}: finish_type='stop', completion_tokens={m} of {m}, num_retractions=0"
_SHORT = _INCOMPLETE + ": {rid0}: finish_type='length', completion_tokens={m0} of {m}, num_retractions=0"
_RAISED = "engine_call_failed: RuntimeError: FAKE engine failure"
_NO_COPY_EVENT = _RECORDER + ": batch seq {seq} was stamped without a copy event (copy_done=False)"
_NO_LENS = _RECORDER + ": extend batch seq {seq} has no usable prefix_lens, extend_lens and extend_num_tokens"
_NO_TIME = _RECORDER + ": {what} took 0.0 s on the scheduler's clock"
_FAULT_LINE = _RECORDER + ": process_batch_result: FAKE recorder fault"
_EXTEND_TOKENS = (
    _CONTEXT + ": extend batch seq {seq} computes {lens} tokens ({total} in all), expected {e} for each request"
)
_SEQUENCE = _CONTEXT + ": the batches of the run are {found}, expected one or more EXTEND and then 6 DECODE"
_BETWEEN = _CONTEXT + ": a batch of other requests lies between the batches of the run (seq {seqs})"
_DECODE_IDS = _SIZE + ": decode batch 4 (seq {seq4}) holds {held} request(s), expected exactly the {b} of the run"

PREFILL_FAULTS = [
    # (stage, FAKE fault, reason). None stands for a reason that holds the repr of what the engine returned.
    ("meas", "foreign_id", _FOREIGN_IN_EXTEND),
    ("warm", "foreign_id", _FOREIGN_IN_EXTEND),
    ("meas", "split_extend", _SPLIT),
    ("meas", "chunked", _CHUNKED),
    ("meas", "decode_follows", _DECODE_AFTER),
    ("meas", "wrong_extend_tokens", _TOKENS_REPORTED),
    ("meas", "wrong_extend_lens", _TOKENS_COUNTED),
    # The sum is the planned one and the requests are not alike.
    ("meas", "uneven_extend_lens", _UNEVEN),
    ("meas", "prompt_count", _PROMPT),
    ("seed", "prompt_count", _PROMPT),
    ("meas", "retraction", _RETRACTED),
    ("meas", "finish_stop", _STOPPED),
    ("warm", "short_completion", _SHORT),
    ("meas", "raise", _RAISED),
    ("meas", "missing_key", "engine_call_failed: {rid0}: cached_tokens is None"),
    ("meas", "wrong_rid", None),
    ("meas", "short_list", None),
    ("meas", "copy_done_false", _NO_COPY_EVENT),
    ("meas", "no_lens", _NO_LENS),
    ("meas", "zero_duration", _NO_TIME.replace("{what}", "extend batch seq {seq}")),
    # A time that is not a JSON float was not read off the scheduler's clock.
    ("meas", "no_out_ts", _RECORDER + ": batch seq {seq} has out_ts=None"),
    ("meas", "whole_number_launch_ts", _RECORDER + ": batch seq {seq} has launch_ts=5000"),
    ("meas", "fault_line", _FAULT_LINE),
    # FAKE: the recorder writes nothing at all for the measured shot.
    (
        "meas",
        "silent",
        "no_step_record_before_deadline: sched-4100.jsonl holds no extend batch for {b} of {b} request(s) after 2.0 s",
    ),
]

DECODE_FAULTS = [
    ("run", "foreign_id", _CONTEXT + ": extend batch seq {seq} holds a foreign request"),
    ("run", "wrong_extend_lens", _EXTEND_TOKENS),
    ("run", "wrong_extend_tokens", _EXTEND_TOKENS),
    ("run", "second_extend_of_one_request", _CONTEXT + ": {rid0} is in 2 extend batches of the run"),
    ("run", "seven_decode", _SEQUENCE.replace("{found}", "1 EXTEND, 7 DECODE")),
    ("run", "extend_after_decode", _SEQUENCE.replace("{found}", "1 DECODE, 1 EXTEND, 5 DECODE")),
    ("run", "foreign_between", _BETWEEN),
    ("run", "decode_missing_id", _DECODE_IDS.replace("{held}", "{b0}")),
    ("run", "decode_foreign_id", _DECODE_IDS.replace("{held}", "{b1}")),
    (
        "run",
        "five_decode",
        "no_step_record_before_deadline: sched-4100.jsonl holds 5 of the 6 decode batch(es) after 2.0 s",
    ),
    ("run", "retraction", _RETRACTED),
    ("run", "short_completion", _SHORT),
    ("run", "finish_stop", _STOPPED),
    ("run", "copy_done_false", _NO_COPY_EVENT),
    ("run", "decode_copy_done_false", _NO_COPY_EVENT.replace("{seq}", "{seq4}")),
    ("run", "zero_duration", _NO_TIME.replace("{what}", "decode step 1 (seq {seq1})")),
]


def _fill(reason: str | None, fake: _FakeRun, victim: grid.Point, stage: str) -> str | None:
    """Fill the numbers of an expected reason in from the victim and from the FAKE leader log."""
    if reason is None:
        return None
    (call,) = fake.calls_of(victim.benchmark_id, stage)
    lines = [json.loads(line) for line in (fake.recorder_dir / LEADER_LOG).read_text(encoding="utf-8").splitlines()]
    mine = [line for line in lines if line["type"] == "batch" and set(line["rids"]) & set(call.rids)]
    seqs = [line["seq"] for line in mine]
    seq = seqs[0] if seqs else 0
    first = mine[0] if mine else {}
    batch = victim.batch_size
    planned_new = batch * victim.new_tokens
    extend = victim.new_tokens
    if victim.phase == grid.DECODE:
        extend = grid.expected_extend_tokens(grid.DECODE, 0, victim.cached_tokens, fake.limits.page_size)
    return reason.format(
        seq=seq,
        seq1=seq + 1,
        seq4=seq + 4,
        seqs=seqs,
        b=batch,
        b0=batch - 1,
        b1=batch + 1,
        bn=planned_new,
        bn1=planned_new + 1,
        n=victim.new_tokens,
        n1=victim.new_tokens + 1,
        p=len(call.prompts[0]),
        p1=len(call.prompts[0]) + 1,
        m=call.max_new_tokens,
        m0=call.max_new_tokens - 1,
        e=extend,
        lens=first.get("extend_lens"),
        total=first.get("extend_num_tokens"),
        rid0=_RID.format(id=victim.benchmark_id, stage=stage, slot=0),
        rid_last=_RID.format(id=victim.benchmark_id, stage=stage, slot=batch - 1),
    )


def _assert_stopped_at_a_check(fake: _FakeRun, victim: grid.Point, stage: str, reason: str | None) -> None:
    """The faulty call failed its point with ``reason``; nothing was staged again and nothing followed."""
    expected = _fill(reason, fake, victim, stage)
    if expected is None:
        start = f"benchmark_id={victim.benchmark_id}: benchmark point failed: engine_call_failed: "
        assert fake.run.reason.startswith(start), fake.run.reason
        expected = fake.run.reason.removeprefix(f"benchmark_id={victim.benchmark_id}: benchmark point failed: ")
    _assert_point_failed(fake, victim, expected)
    # No re-stage: only a wrong cached count is staged again.
    assert _native(fake.payload())["restaged_points"] == []
    assert {parts["attempt"] for parts in fake.sent() if parts["benchmark_id"]} == {0}
    # The calls of the point after the faulty one were not sent.
    stages = ["seed", "warm", "meas"] if victim.phase == grid.PREFILL else ["seed", "run"]
    sent = [call.key[1] for call in fake.calls_of(victim.benchmark_id)]
    assert sent == stages[: stages.index(stage) + 1]


@pytest.mark.parametrize(
    ("stage", "fault", "reason"), PREFILL_FAULTS, ids=[f"{row[0]}-{row[1]}" for row in PREFILL_FAULTS]
)
def test_a_prefill_point_that_fails_a_check_ends_the_run_with_its_reason(tmp_path, stage, fault, reason):
    victim = _victim(_plan_only(tmp_path, "prefill"))
    assert (victim.batch_size, victim.new_tokens) == (2, 4) and victim.cached_tokens > 0
    fake = _start(tmp_path, "prefill", faults={(victim.benchmark_id, stage, 0): fault})
    _assert_stopped_at_a_check(fake, victim, stage, reason)


@pytest.mark.parametrize(
    ("stage", "fault", "reason"), DECODE_FAULTS, ids=[f"{row[0]}-{row[1]}" for row in DECODE_FAULTS]
)
def test_a_decode_point_that_fails_a_check_ends_the_run_with_its_reason(tmp_path, stage, fault, reason):
    victim = _victim(_plan_only(tmp_path, "decode"))
    assert victim.batch_size >= 8 and grid.expected_cached_tokens("decode", victim.cached_tokens, 1) > 0
    fake = _start(tmp_path, "decode", faults={(victim.benchmark_id, stage, 0): fault})
    _assert_stopped_at_a_check(fake, victim, stage, reason)


@pytest.mark.parametrize(
    ("mode", "stage", "fault", "reason"),
    [
        ("prefill", "meas", "follower_missing", "sched-4101.jsonl lacks 1 of the 1 batch(es) of the call"),
        ("prefill", "warm", "follower_missing", "sched-4101.jsonl lacks 1 of the 1 batch(es) of the call"),
        ("prefill", "meas", "follower_other_ids", "sched-4101.jsonl lacks 1 of the 1 batch(es) of the call"),
        ("prefill", "meas", "follower_other_mode", "sched-4101.jsonl lacks 1 of the 1 batch(es) of the call"),
        ("decode", "run", "follower_missing", "sched-4101.jsonl lacks 7 of the 7 batch(es) of the call"),
    ],
)
def test_a_follower_log_without_the_batches_of_a_call_fails_the_point_at_the_deadline(
    tmp_path, mode, stage, fault, reason
):
    victim = _victim(_plan_only(tmp_path, mode, processes=2))
    fake = _start(tmp_path, mode, processes=2, faults={(victim.benchmark_id, stage, 0): fault})

    _assert_point_failed(fake, victim, f"no_step_record_before_deadline: {reason} after 2.0 s")
    # The driver waited on the FAKE clock for the whole of log_wait_seconds, in steps of the poll interval.
    assert fake.clock.sleeps == 2.0 / driver.POLL_SECONDS


@pytest.mark.parametrize(
    ("mode", "stage", "reason"),
    [("prefill", "meas", "measured_prefill_tokens_mismatch"), ("decode", "run", "measured_decode_context_mismatch")],
)
def test_a_follower_log_with_a_batch_of_a_call_that_the_leader_does_not_hold_fails_the_point(
    tmp_path, mode, stage, reason
):
    # The TP ranks of a call run the same batches. A follower that lacks one is waited for; one that holds a
    # batch more did not run the steps the leader was timed in, and nothing is waited for.
    victim = _victim(_plan_only(tmp_path, mode, processes=2))
    fake = _start(tmp_path, mode, processes=2, faults={(victim.benchmark_id, stage, 0): "follower_extra"})

    detail = "sched-4101.jsonl holds 1 batch(es) of the call that sched-4100.jsonl does not hold"
    _assert_point_failed(fake, victim, f"{reason}: {detail}")
    assert fake.clock.sleeps < 2.0 / driver.POLL_SECONDS


def test_a_follower_that_writes_late_is_waited_for(tmp_path):
    victim = _victim(_plan_only(tmp_path, "decode", processes=2))
    fake = _start(tmp_path, "decode", processes=2, faults={(victim.benchmark_id, "run", 0): "follower_late"})

    assert fake.clock.sleeps == 3 and fake.engine.late == []
    _assert_accepted(fake)


def test_a_fault_line_after_the_last_point_fails_a_run_that_has_every_row(tmp_path, monkeypatch):
    fake = _start(tmp_path, "decode", execute=False)
    real = artifact.build_measurement
    last = len(fake.built.points)

    def build_then_fault(record, rank_fpms):
        if record["benchmark_id"] == last:
            fake.engine.logs[0].write({"type": "fault", "where": "header", "error": "FAKE late fault"})
            fake.engine.logs[0].write({"type": "fault", "where": "header", "error": "FAKE second fault"})
        return real(record, rank_fpms)

    monkeypatch.setattr(artifact, "build_measurement", build_then_fault)
    fake.execute()

    assert fake.run.reason == "sglang:recorder_fault: sched-4100.jsonl: header: FAKE late fault (and 1 more)"
    on_disk = _assert_rejected(fake, "failed")
    assert on_disk["coverage"] == {"expected_points": last, "completed_points": last, "skipped_points": 0}


def test_a_fault_line_read_before_a_call_fails_the_run_and_the_call_is_not_sent(tmp_path, monkeypatch):
    # FAKE: the recorder writes a fault line after the seed of a point was checked, and the engine would
    # raise in the warm shot. The run reports the fault, not the call that followed it.
    victim = _victim(_plan_only(tmp_path, "prefill"))
    fake = _start(tmp_path, "prefill", faults={(victim.benchmark_id, "warm", 0): "raise"}, execute=False)
    real = content.request_id
    written = []

    def request_id_then_fault(run_id, benchmark_id, stage, attempt, rank, slot):
        # The driver names the requests of a call just before it reads the logs for that call.
        if (benchmark_id, stage) == (victim.benchmark_id, "warm") and not written:
            written.append(stage)
            record = {"type": "fault", "where": "process_batch_result", "error": "FAKE recorder fault"}
            fake.engine.logs[0].write(record)
        return real(run_id, benchmark_id, stage, attempt, rank, slot)

    monkeypatch.setattr(content, "request_id", request_id_then_fault)
    fake.execute()

    assert written == ["warm"]
    _assert_point_failed(fake, victim, _FAULT_LINE)
    assert [call.key[1] for call in fake.calls_of(victim.benchmark_id)] == ["seed"]


# ---------------------------------------------------------------------------------------------------------------
# Recorder headers
# ---------------------------------------------------------------------------------------------------------------


def test_a_missing_header_fails_the_run_after_the_header_wait(tmp_path):
    fake = _start(tmp_path, headers=False)

    _assert_failed_before_the_grid(
        fake, f"sglang:recorder_header_invalid: 0 of 1 recorder header(s) in {fake.recorder_dir} after 2.0 s"
    )
    assert fake.clock.sleeps == 2.0 / driver.POLL_SECONDS


def test_a_header_that_arrives_late_is_waited_for(tmp_path):
    fake = _start(tmp_path, "decode", headers=False, execute=False)

    def write_headers_late() -> None:
        if fake.clock.sleeps == 5:
            fake.engine.write_headers()

    fake.clock.on_sleep.append(write_headers_late)
    fake.execute()

    assert fake.clock.sleeps == 5
    _assert_accepted(fake)


def test_more_headers_than_scheduler_processes_fail_the_run(tmp_path):
    fake = _start(tmp_path, processes=2, expected_scheduler_processes=1)
    _assert_failed_before_the_grid(
        fake, "sglang:recorder_header_invalid: 2 recorder headers, expected 1: ['sched-4100.jsonl', 'sched-4101.jsonl']"
    )


def _drop(path: str):
    """A header edit: remove ``header[a][b]`` for ``path`` "a.b" from the header of every process."""

    def edit(index: int, header: dict) -> dict:
        *parents, last = path.split(".")
        target = header
        for key in parents:
            target = target[key]
        del target[last]
        return header

    return edit


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        # The stock scheduler was built: the class replacement did not apply.
        (_edit("class", "Scheduler"), "sched-4100.jsonl: class 'Scheduler', expected 'SglbenchRecorderScheduler'"),
        # A recorder of the format before: its header lacks the dtype of the KV pool.
        (_edit("format", 2), "sched-4100.jsonl: format 2, expected 3"),
        (_edit("leader", False), "0 leader header(s), expected exactly one: []"),
        (_edit("leader", 1), "sched-4100.jsonl: leader is 1, expected true or false"),
        (_edit("checks", {}), "sched-4100.jsonl: the header has no checks.disable_radix_cache"),
        (_edit("limits", {"page_size": 1}), "sched-4100.jsonl: the header has no limits.max_req_input_len"),
        (
            _edit("limits.max_total_num_tokens", 1185),
            "sched-4100.jsonl: limits: max_total_num_tokens 1185 is not a multiple of page_size 16",
        ),
        # The release is read as a text. Which releases a run is taken for is a rule of the facts check.
        (_edit("sglang_version", 523), "sched-4100.jsonl: sglang_version is 523, expected a string"),
        (_edit("sglang_version", ""), "sched-4100.jsonl: sglang_version is '', expected a string"),
        # A header that holds anything but the text of the dtype of the KV pool.
        (_edit("kv_cache_stored_dtype", None), "sched-4100.jsonl: kv_cache_stored_dtype is None, expected a string"),
        (_edit("kv_cache_stored_dtype", ""), "sched-4100.jsonl: kv_cache_stored_dtype is '', expected a string"),
        # The context length is a count of tokens.
        (_drop("context_length"), "sched-4100.jsonl: the header has no context_length"),
        (
            _edit("context_length", 0),
            "sched-4100.jsonl: context_length is 0, expected a whole number of at least 1",
        ),
        (
            _edit("context_length", "4096"),
            "sched-4100.jsonl: context_length is '4096', expected a whole number of at least 1",
        ),
        (
            _edit("context_length", True),
            "sched-4100.jsonl: context_length is True, expected a whole number of at least 1",
        ),
        # Only a boolean says whether the radix cache is off: a recorder that wrote another falsy value did
        # not write this format.
        (_edit("checks.disable_radix_cache", 0), "sched-4100.jsonl: disable_radix_cache is 0, expected true or false"),
        (
            _edit("checks.disable_radix_cache", None),
            "sched-4100.jsonl: disable_radix_cache is None, expected true or false",
        ),
        # The four values of the host. The recorder writes each of them, or marks it as one it could not read.
        (_drop("host"), "sched-4100.jsonl: the header has no host with gpu_model, gpu_count, torch, cuda"),
        (_edit("host", None), "sched-4100.jsonl: the header has no host with gpu_model, gpu_count, torch, cuda"),
        (_drop("host.cuda"), "sched-4100.jsonl: the header has no host with cuda"),
        (_edit("host.gpu_count", 0), "sched-4100.jsonl: host.gpu_count is 0"),
        (_edit("host.gpu_count", True), "sched-4100.jsonl: host.gpu_count is True"),
        (_edit("host.torch", 7), "sched-4100.jsonl: host.torch is 7"),
        (_edit("host.gpu_model", ""), "sched-4100.jsonl: host.gpu_model is ''"),
    ],
)
def test_an_invalid_header_fails_the_run(tmp_path, edit, reason):
    limits = _limits(16)
    fake = _start(tmp_path, limits=limits, edit_header=edit)
    on_disk = _assert_failed_before_the_grid(fake, f"sglang:recorder_header_invalid: {reason}")
    # The headers were not accepted, so the result says nothing about the engine and holds no fact row.
    assert "engine" not in on_disk and on_disk["checks"] == []
    assert fake.run.exit_code == 65


UNREADABLE = {"unreadable": "RuntimeError('FAKE: not published')"}


def _unreadable(path: str) -> tuple:
    """A header value the recorder could not read, and the rejection it must give."""
    return path, UNREADABLE, f"the recorder could not read {path} in sched-4100.jsonl: {UNREADABLE['unreadable']}"


_HYBRID = "hybrid SWA or state-space models are not supported ({name}=true)"
_POLICY = "schedule policy must be fcfs without priority scheduling ({name})"
_AMD = "only NVIDIA CUDA is supported (is_hip={v}); SGLang has AMD-only admission rules"
_INTERVAL = "prefill_decode_interval must be 0 (got {v}); SGLang sets 22 for some Qwen3-VL setups"
_OUTPUT_CAP = "SGLANG_MAX_NEW_TOKENS_LIMIT={v} is below the 7 output tokens of a decode run"
_OTHER_LAYOUT = (
    "the scheduler reports attn_dp_size={size} and attn_dp_enabled={enabled}, the run was set up for {planned} "
    "attention-DP rank(s)"
)

STAGE_H_REJECTIONS = [
    (
        "enable_overlap",
        False,
        "overlap scheduling is off (enable_overlap=false); the output time of a batch would not follow its GPU work",
    ),
    ("checks.is_hybrid_swa", True, _HYBRID.format(name="is_hybrid_swa")),
    ("checks.is_hybrid_ssm", True, _HYBRID.format(name="is_hybrid_ssm")),
    ("checks.is_mixed_chunk", True, "--enable-mixed-chunk is not supported (is_mixed_chunk=true)"),
    ("checks.enable_priority_scheduling", True, _POLICY.format(name="enable_priority_scheduling=true")),
    (
        "checks.prefill_delayer",
        True,
        "the prefill delayer is not supported (also check SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE)",
    ),
    ("checks.min_free_slots_delayer", True, "min_free_slots_delay must not be set (got min_free_slots_delayer=true)"),
    ("checks.recv_skipper", True, "scheduler_recv_interval must be 1 (got recv_skipper=true)"),
    (
        "checks.input_blocker",
        True,
        "SGLANG_ENABLE_COLOCATED_BATCH_GEN must be unset without DP attention (input_blocker=true)",
    ),
    ("checks.is_hip", True, _AMD.format(v="true")),
    ("checks.schedule_policy", "lpm", _POLICY.format(name="schedule_policy=lpm")),
    ("checks.prefill_decode_interval", 22, _INTERVAL.format(v="22")),
    ("checks.prefill_decode_interval", False, _INTERVAL.format(v="false")),
    ("checks.max_new_tokens_limit", 6, _OUTPUT_CAP.format(v="6")),
    ("checks.pp_max_micro_batch_size", 8, "pp_max_micro_batch_size 8 differs from the running cap 9"),
    # The run was set up without DP attention: a scheduler that reports another layout is refused.
    ("ranks.attn_dp_enabled", True, _OTHER_LAYOUT.format(size="1", enabled="true", planned=1)),
    ("ranks.attn_dp_size", 2, _OTHER_LAYOUT.format(size="2", enabled="false", planned=1)),
    ("ranks.pp_size", 2, "pipeline parallelism is not supported (pp_size=2)"),
    # A value the recorder could not read is never taken for an allowed one.
    _unreadable("leader"),
    _unreadable("kv_cache_stored_dtype"),
    _unreadable("context_length"),
    _unreadable("limits.page_size"),
    _unreadable("checks.recv_skipper"),
    _unreadable("checks.disable_radix_cache"),
]


@pytest.mark.parametrize(
    ("path", "value", "reason"), STAGE_H_REJECTIONS, ids=[f"{row[0]}={row[1]!r:.12}" for row in STAGE_H_REJECTIONS]
)
def test_a_scheduler_setting_the_rules_do_not_cover_is_rejected(tmp_path, path, value, reason):
    fake = _start(tmp_path, edit_header=_edit(path, value))
    on_disk = _assert_failed_before_the_grid(fake, f"rejected: {reason}")
    # The refusal came before the headers were accepted: the result holds no engine block and no fact row.
    assert "engine" not in on_disk and on_disk["checks"] == []
    assert fake.run.exit_code == 64


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("checks.prefill_decode_interval", None),
        ("checks.max_new_tokens_limit", 0),
        ("checks.max_new_tokens_limit", -1),
        ("checks.max_new_tokens_limit", 7),
        ("checks.max_new_tokens_limit", 4096),
        ("checks.max_queued_requests", 9),
        ("limits.chunked_prefill_size", None),
        ("decode_graph_sizes", []),
        ("prefill_graph_sizes", []),
        # A process that sees no CUDA build of torch reports none.
        ("host.cuda", None),
        # Ranks the checks do not use may be unreadable.
        ("ranks.attn_cp_rank", UNREADABLE),
    ],
)
def test_allowed_header_values_do_not_reject(tmp_path, path, value):
    fake = _start(tmp_path, "decode", edit_header=_edit(path, value), limits=_limits(1))
    assert (fake.run.status, fake.run.reason) == ("complete", None)
    # Both checkers accept the files. Some of these values change the limits the grid is planned from, so the
    # files are not held against a grid planned here.
    assert fake.run.write()["status"] == "complete"
    _contract(fake.rank_paths(), fake.pod / "benchmark_merged.json")
    assert _gate(fake.rank_paths(), "decode").returncode == GATE_ACCEPT


def test_a_run_on_the_other_tested_release_completes_for_a_request_that_names_it(tmp_path):
    def other_release(document: dict) -> None:
        document["target"]["backend_version"] = "0.5.22"

    fake = _start(tmp_path, "decode", edit_header=_edit("sglang_version", "0.5.22"), edit_request=other_release)
    on_disk = _assert_accepted(fake)
    assert on_disk["engine"]["version"] == "0.5.22"
    assert on_disk["checks"][0] == {"rule": "release", "verdict": "pass", "requested": "0.5.22", "resolved": "0.5.22"}


@pytest.mark.parametrize(
    ("path", "value", "reason"),
    [
        ("limits.page_size", 16, "page_size: [1, 16]"),
        ("limits.max_req_input_len", 427, "max_req_input_len: [428, 427]"),
        ("limits.max_total_num_tokens", 1200, "max_total_num_tokens: [1184, 1200]"),
        ("limits.max_prefill_tokens", 96, "max_prefill_tokens: [80, 96]"),
        ("limits.chunked_prefill_size", None, "chunked_prefill_size: [96, null]"),
        ("context_length", 4096, "context_length: [434, 4096]"),
        ("decode_graph_sizes", [1, 2, 4], "decode_graph_sizes: [[1, 2, 4, 8], [1, 2, 4]]"),
        ("prefill_graph_sizes", [], "prefill_graph_sizes: [[4, 8, 16, 32, 64], []]"),
        ("ranks.tp_size", 1, "tp_size: [2, 1]"),
        ("sglang_version", "0.5.22", 'sglang_version: ["0.5.23", "0.5.22"]'),
        # Every scheduler process holds a KV pool of its own: a process that stored another dtype fails the run.
        (
            "kv_cache_stored_dtype",
            "torch.bfloat16",
            'kv_cache_stored_dtype: ["torch.float8_e4m3fn", "torch.bfloat16"]',
        ),
        # And a radix cache of its own.
        ("checks.disable_radix_cache", True, "disable_radix_cache: [false, true]"),
    ],
)
def test_headers_that_disagree_are_rejected(tmp_path, path, value, reason):
    fake = _start(tmp_path, processes=2, edit_header=_edit(path, value, process=1))
    _assert_failed_before_the_grid(fake, f"rejected: scheduler processes disagree on {reason}")


def test_a_bad_setting_in_the_follower_alone_is_rejected(tmp_path):
    fake = _start(tmp_path, processes=2, edit_header=_edit("checks.is_mixed_chunk", True, process=1))
    _assert_failed_before_the_grid(fake, "rejected: --enable-mixed-chunk is not supported (is_mixed_chunk=true)")


# ---------------------------------------------------------------------------------------------------------------
# Grid, request caps and token range
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_a_phase_without_a_feasible_point_fails_the_run(tmp_path, mode):
    # An input limit of one token admits no prompt at all.
    fake = _start(tmp_path, mode, limits=_limits(16, max_req_input_len=1))

    reason = f"rejected: no feasible benchmark points for phase(s): {mode}"
    assert (fake.run.status, fake.run.reason, fake.run.exit_code) == ("failed", reason, 64)
    assert fake.engine.calls == []
    on_disk = _assert_rejected(fake, "failed")
    # The grid exists by then: the result carries its digest and names the phase it has no point for.
    assert (on_disk["error"], on_disk["grid"]["missing_phases"]) == (_error(reason), [mode])
    assert (on_disk["grid"]["digest"], on_disk["grid"]["expected_points"]) == (fake.built.digest, 0)
    assert on_disk["coverage"] == {"expected_points": 0, "completed_points": 0, "skipped_points": 0}


@pytest.mark.parametrize(
    ("overrides", "edit", "reason"),
    [
        ({"prefill_max_requests": 8}, None, "prefill_max_requests=8 is below the largest batch 9"),
        ({"max_queued_requests": 8}, None, "max_queued_requests=8 is below the largest batch 9"),
        ({"max_queued_requests": 0}, None, "max_queued_requests=0 is below the largest batch 9"),
        ({}, _edit("checks.max_queued_requests", 8), "max_queued_requests=8 is below the largest batch 9"),
        ({"prefill_max_requests": 9.0}, None, "prefill_max_requests=9.0 is below the largest batch 9"),
    ],
)
def test_a_request_cap_below_the_largest_batch_is_rejected(tmp_path, overrides, edit, reason):
    fake = _start(tmp_path, "decode", edit_header=edit, **overrides)

    assert max(point.batch_size for point in fake.built.points) == 9
    assert (fake.run.status, fake.run.reason) == ("failed", f"rejected: {reason}")
    assert fake.engine.calls == []
    # The grid exists by then: the result carries its digest and its size.
    on_disk = _assert_rejected(fake, "failed")
    assert on_disk["grid"]["digest"] == fake.built.digest
    assert on_disk["coverage"]["expected_points"] == len(fake.built.points)


def test_a_token_range_below_the_content_minimum_fails_the_run(tmp_path):
    fake = _start(tmp_path, tokens=(1000, 5095))

    reason = (
        "sglang:token_range_too_small: the token range [1000, 5095) holds 4095 ids, the content plan needs at "
        "least 4096"
    )
    assert (fake.run.status, fake.run.reason, fake.run.exit_code) == ("failed", reason, 65)
    assert fake.engine.calls == []
    _assert_rejected(fake, "failed")


def test_a_token_range_of_exactly_the_planned_need_is_enough(tmp_path, monkeypatch):
    # The content plan accepts a small range here, so that a small grid can fill it to the last id.
    monkeypatch.setattr(content, "MIN_VOCAB_SIZE", 16)
    need = _native(_start(tmp_path / "need", "prefill").payload())["first_token_need"]
    assert need["restage_reserve"] == 4 and need["warmup_prompts"] == 1

    exact = _start(tmp_path / "exact", "prefill", tokens=(1000, 1000 + need["total"]))
    assert exact.run.status == "complete"
    short = _start(tmp_path / "short", "prefill", tokens=(1000, 1000 + need["total"] - 1))
    assert short.run.reason.startswith(f"sglang:token_range_too_small: the run needs {need['total']} first tokens (")
    assert short.engine.calls == []
    # Without the warm-up the run needs one first token less.
    no_warmup = _start(tmp_path / "skip", "prefill", tokens=(1000, 1000 + need["total"] - 1), warmup_iterations=0)
    assert no_warmup.run.status == "complete"
    assert _native(no_warmup.payload())["first_token_need"]["total"] == need["total"] - 1
    # The result of such a run says that nothing was sent to warm the engine up.
    assert no_warmup.payload()["protocol"]["warmup"] == {"iterations": 0, "prompt_tokens": None}


# ---------------------------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------------------------

_FREE_RID = "sglb-fa4e0123-p0-free{call}-r0-s0-e"
_OTHER_COUNT = "{wrong} of 2 request(s) report another cached count than the planned {planned}: {rid} reports {got}"
_ALL_BUT_LAST = ["batch_shape", "aligned_prefix", "unaligned_prompt"]

SELF_TEST_FAULTS = [
    # (call, FAKE fault, reason after "sglang:self_test_failed: ", the checks that passed before)
    (FREE_BATCH_SHAPE, "split_extend", "batch_shape: " + _SPLIT, []),
    (
        FREE_BATCH_SHAPE,
        "cached_off",
        "batch_shape: " + _OTHER_COUNT.format(wrong=1, planned=0, rid=_FREE_RID.format(call=0), got=1),
        [],
    ),
    (
        FREE_ALIGNED_SHOTS,
        "evict",
        "aligned_prefix: " + _OTHER_COUNT.format(wrong=2, planned=16, rid=_FREE_RID.format(call=2), got=0),
        ["batch_shape"],
    ),
    (
        FREE_UNALIGNED_AGAIN,
        "evict",
        "unaligned_prompt: " + _OTHER_COUNT.format(wrong=2, planned=38, rid=_FREE_RID.format(call=4), got=0),
        ["batch_shape", "aligned_prefix"],
    ),
    (
        # An engine that counted the whole prompt as cached, with no token left to compute.
        FREE_UNALIGNED_AGAIN,
        "cached_off",
        "unaligned_prompt: " + _OTHER_COUNT.format(wrong=1, planned=38, rid=_FREE_RID.format(call=4), got=39),
        ["batch_shape", "aligned_prefix"],
    ),
    (
        FREE_SEVEN_TOKEN_RUN,
        "seven_decode",
        "seven_token_run: " + _SEQUENCE.replace("{found}", "1 EXTEND, 7 DECODE"),
        _ALL_BUT_LAST,
    ),
    (
        FREE_SEVEN_TOKEN_RUN,
        "split_extend",
        "seven_token_run: measured_decode_context_mismatch: the run has 2 extend batches, expected one",
        _ALL_BUT_LAST,
    ),
    (
        FREE_SEVEN_TOKEN_RUN,
        "cached_off",
        "seven_token_run: " + _OTHER_COUNT.format(wrong=1, planned=0, rid=_FREE_RID.format(call=5), got=1),
        _ALL_BUT_LAST,
    ),
]


@pytest.mark.parametrize(
    ("call", "fault", "reason", "passed"), SELF_TEST_FAULTS, ids=[f"{row[0]}-{row[1]}" for row in SELF_TEST_FAULTS]
)
def test_a_failed_self_test_check_ends_the_run_before_the_sweep(tmp_path, call, fault, reason, passed):
    fake = _start(tmp_path, "prefill", faults={(0, "free", call): fault})

    assert (fake.run.status, fake.run.reason) == ("failed", f"sglang:self_test_failed: {reason}")
    # No point was staged and no later check ran.
    assert fake.sent_benchmark_ids() == {0}
    assert [made.key[2] for made in fake.engine.calls] == list(range(call + 1))
    on_disk = _assert_rejected(fake, "failed")
    assert _native(on_disk)["self_test"] == passed
    assert (on_disk["skipped_points"], on_disk["coverage"]["completed_points"]) == ([], 0)
    assert on_disk["coverage"]["expected_points"] == len(fake.built.points)


def test_the_self_test_expects_the_cached_counts_of_the_page_size(tmp_path):
    fake = _start(tmp_path, "decode", limits=_limits(16))
    assert fake.run.status == "complete"

    unit = 16  # one page of 16 tokens: the smallest page multiple of at least 16 tokens
    free = [call for call in fake.engine.calls if call.key[0] == 0]
    assert [len(call.prompts[0]) for call in free[:6]] == [unit, unit, 2 * unit, 2 * unit + 7, 2 * unit + 7, unit]


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_an_engine_that_runs_one_request_at_a_time_passes_the_self_test_with_single_requests(tmp_path, mode):
    # ``--fpm-max-num-seqs 1`` gives the engine a running-request limit of 1. No call of two requests fits such
    # an engine, and its grid holds points of one request only.
    fake = _start(tmp_path, mode, limits=_limits(1, max_running_requests=1))

    assert (fake.run.status, fake.run.reason) == ("complete", None)
    assert fake.built.points and {point.batch_size for point in fake.built.points} == {1}
    # Every call of the self-test (benchmark id 0, before the warm-up) held one request, and all four checks
    # ran: the two free calls, the seed and the shot of the aligned prefix, and the unaligned prompt twice.
    unit = 16
    free = [call for call in fake.engine.calls if call.key[0] == 0]
    assert [[len(prompt) for prompt in call.prompts] for call in free[:6]] == [
        [unit],
        [unit],
        [2 * unit],
        [2 * unit + 7],
        [2 * unit + 7],
        [unit],
    ]
    native = _native(fake.payload())
    assert native["self_test"] == list(driver.SELF_TEST_CHECKS)
    # One slot and two free prompts for the self-test, where a pair takes two slots and four free prompts.
    pair = _native(_start(tmp_path / "pair", mode).payload())["first_token_need"]
    assert pair["self_test_free_prompts"] == 4
    assert native["first_token_need"]["self_test_free_prompts"] == 2
    if mode == "prefill":
        assert native["first_token_need"]["slots"] == 1


def test_a_self_test_call_that_one_request_does_not_fit_fails_in_the_words_of_one_request(tmp_path):
    # One running request, and a chunk budget below one cached unit: not even one request of 16 tokens fits.
    fake = _start(tmp_path, limits=_limits(1, max_running_requests=1, chunked_prefill_size=8))

    assert fake.run.reason == (
        "sglang:self_test_failed: batch_shape: the limits of this engine do not admit one request of 16 tokens in one "
        "extend batch: chunk_budget"
    )
    assert fake.engine.calls == []


def test_limits_that_do_not_admit_a_self_test_call_fail_the_self_test(tmp_path):
    # A chunk budget of one cached unit holds one request of 16 tokens, not two.
    fake = _start(tmp_path, limits=_limits(1, chunked_prefill_size=16))
    assert fake.run.reason == (
        "sglang:self_test_failed: batch_shape: the limits of this engine do not admit two requests of 16 tokens in one "
        "extend batch: chunk_budget"
    )
    assert fake.engine.calls == []


# ---------------------------------------------------------------------------------------------------------------
# Soft deadline
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_a_deadline_that_passes_between_two_points_gives_a_partial_run(tmp_path, mode):
    completed = 4
    stage = "meas" if mode == "prefill" else "run"
    fake = _start(tmp_path, mode, faults={(completed, stage, 0): "deadline"})

    assert (fake.run.status, fake.run.reason) == ("partial", "timeout")
    assert (fake.run.stop_reason, fake.run.failure, fake.run.exit_code) == ("timeout", None, 66)
    # Nothing was sent for a point after the deadline.
    assert fake.sent_benchmark_ids() == set(range(completed + 1))
    on_disk = _assert_rejected(fake, "partial")
    assert (on_disk["stop_reason"], on_disk["error"]) == ("timeout", None)
    points = len(fake.built.points)
    assert on_disk["errors"] == [f"the time budget ended the run after {completed} of {points} points"]
    assert on_disk["coverage"] == {"expected_points": points, "completed_points": completed, "skipped_points": 0}
    assert [row["point"] for row in on_disk["results"]] == fake.built.point_dicts()[:completed]
    assert on_disk["run"]["elapsed_seconds"] >= FAKE_TIMEOUT_SECONDS
    merged = json.loads((fake.pod / "benchmark_merged.json").read_text(encoding="utf-8"))
    assert (merged["artifact_type"], merged["status"], merged["valid"]) == ("merged", "partial", False)
    assert (merged["stop_reason"], len(merged["results"])) == ("timeout", completed)


def test_the_deadline_is_the_time_budget_of_the_request(tmp_path):
    # FAKE: the fault moves the clock on by 10,800 s after the second point. A request with a budget above
    # that is not cut short, and one with the budget of the fault is.
    longer = _start(
        tmp_path / "longer", "decode", faults={(2, "run", 0): "deadline"}, timeout_seconds=FAKE_TIMEOUT_SECONDS + 60
    )
    assert longer.run.status == "complete"
    assert longer.payload()["request"]["run"]["time_budget_seconds"] == 10_860
    exact = _start(tmp_path / "exact", "decode", faults={(2, "run", 0): "deadline"})
    assert (exact.run.status, exact.payload()["coverage"]["completed_points"]) == ("partial", 2)


def test_a_clock_that_reads_exactly_the_time_budget_between_two_points_ends_the_sweep(tmp_path, monkeypatch):
    completed = 2
    fake = _start(tmp_path, "decode", execute=False)
    at_the_budget = fake.clock.ticks + round(FAKE_TIMEOUT_SECONDS * TICKS_PER_SECOND)
    real = artifact.build_measurement

    def build_as_the_budget_ends(record, rank_fpms):
        # FAKE: when the second point is measured the clock reads the start of the launcher plus the time
        # budget, to the tick.
        if record["benchmark_id"] == completed:
            fake.clock.ticks = at_the_budget
        return real(record, rank_fpms)

    monkeypatch.setattr(artifact, "build_measurement", build_as_the_budget_ends)
    fake.execute()

    # The clock did not move again: the reading between the two points was the budget itself, and no point
    # starts at that reading.
    assert fake.clock.ticks == at_the_budget
    assert (fake.run.status, fake.run.reason, fake.sent_benchmark_ids()) == ("partial", "timeout", {0, 1, 2})
    assert fake.payload()["coverage"]["completed_points"] == completed


def test_the_deadline_counts_from_the_start_of_the_launcher_and_the_elapsed_time_from_execute(tmp_path):
    # FAKE: the launcher started long before the run, as it does when the engine build takes its time.
    in_time = _start(tmp_path / "in-time", "decode", started_before_seconds=FAKE_TIMEOUT_SECONDS - 1.0)
    assert in_time.run.status == "complete"
    # The elapsed time of the result is the benchmark's own: the FAKE engine build is not in it.
    elapsed = in_time.payload()["run"]["elapsed_seconds"]
    assert elapsed == in_time.clock.read() - 5000.0
    assert in_time.payload()["run"]["measured_seconds"] < elapsed < 1.0

    # With the whole budget gone before execute, the deadline has passed before the first point.
    late = _start(tmp_path / "late", "decode", started_before_seconds=FAKE_TIMEOUT_SECONDS)
    assert (late.run.status, late.run.reason, late.sent_benchmark_ids()) == ("partial", "timeout", {0})
    assert 0.0 < late.payload()["run"]["elapsed_seconds"] < 1.0
    # The grid existed by then, so the result is a partial one with its grid and no row.
    on_disk = _assert_rejected(late, "partial")
    assert (on_disk["results"], on_disk["grid"]["digest"]) == ([], late.built.digest)


def test_a_deadline_that_passes_after_the_last_point_leaves_the_run_complete(tmp_path):
    last = len(_plan_only(tmp_path, "decode").built.points)
    fake = _start(tmp_path, "decode", faults={(last, "run", 0): "deadline"})

    on_disk = _assert_accepted(fake)
    assert on_disk["stop_reason"] is None
    assert on_disk["run"]["elapsed_seconds"] >= FAKE_TIMEOUT_SECONDS


def test_final_prefill_measurement_finishes_when_the_deadline_passes_in_its_warm_shot(tmp_path):
    last = len(_plan_only(tmp_path, "prefill").built.points)
    fake = _start(tmp_path, "prefill", faults={(last, "warm", 0): "deadline"})

    on_disk = _assert_accepted(fake)
    assert on_disk["results"][-1]["point"] == fake.built.point_dicts()[-1]
    assert on_disk["run"]["elapsed_seconds"] >= FAKE_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    ("mode", "reason"),
    [("decode", "measured_decode_context_mismatch"), ("prefill", "measured_prefill_tokens_mismatch")],
)
def test_a_batch_that_is_written_late_for_the_last_call_before_the_deadline_fails_the_run(
    tmp_path, monkeypatch, mode, reason
):
    completed = 4
    fake = _start(tmp_path, mode, execute=False)
    real = artifact.build_measurement

    def build_then_late_batch_and_deadline(record, rank_fpms):
        # FAKE: the scheduler ran one decode batch more for the last call of point 4. Its line reaches the log
        # when that call has been checked, and the soft deadline passes before the next point.
        if record["benchmark_id"] == completed:
            late = {"mode": "DECODE", "rids": fake.engine.calls[-1].rids, "ticks": FAKE_DECODE_BASE_TICKS}
            fake.engine.logs[0].batch(late, fake.clock.ticks)
            fake.clock.advance(round(FAKE_TIMEOUT_SECONDS * TICKS_PER_SECOND))
        return real(record, rank_fpms)

    monkeypatch.setattr(artifact, "build_measurement", build_then_late_batch_and_deadline)
    fake.execute()

    # Not a partial run: the late batch fails it, and it names no point, as a late batch at the end of a sweep.
    assert (fake.run.status, fake.run.exit_code) == ("failed", 65)
    assert fake.run.reason.startswith(f"{reason}: a DECODE batch (seq ")
    assert fake.run.reason.endswith(
        ") holds requests of a call that had already been checked; the time budget of the run had passed"
    )
    # Nothing was sent for a point after the deadline.
    assert fake.sent_benchmark_ids() == set(range(completed + 1))
    on_disk = _assert_rejected(fake, "failed")
    # A failed result has a stop reason only when the run was told to stop. That the deadline had passed is
    # said in the detail, and the rows of the points that completed are kept.
    assert (on_disk["stop_reason"], on_disk["error"]) == (None, _error(fake.run.reason))
    # The sentence at the end of the written detail is the contract's, which is the same for every backend.
    assert driver.DEADLINE_PASSED == contract.DETAIL_TIME_BUDGET_PASSED
    assert on_disk["error"]["detail"].endswith(f"; {contract.DETAIL_TIME_BUDGET_PASSED}")
    assert on_disk["coverage"] == {
        "expected_points": len(fake.built.points),
        "completed_points": completed,
        "skipped_points": 0,
    }
    assert [row["point"] for row in on_disk["results"]] == fake.built.point_dicts()[:completed]


# ---------------------------------------------------------------------------------------------------------------
# record_failure, write, and stops
# ---------------------------------------------------------------------------------------------------------------


def test_a_failure_recorded_before_execute_is_written_without_an_engine_and_a_grid_block(tmp_path):
    fake = _start(tmp_path, execute=False)
    assert (fake.run.status, fake.run.reason, fake.run.failure, fake.run.stop_reason) == (None, None, None, None)
    with pytest.raises(RuntimeError, match="the run has no outcome yet"):
        _ = fake.run.exit_code

    fake.run.record_failure("rejected", "FAKE refusal before the engine was built")
    fake.run.record_failure("stopped", "FAKE later failure")  # the first failure is kept

    reason = "rejected: FAKE refusal before the engine was built"
    assert (fake.run.status, fake.run.reason, fake.run.stop_reason) == ("failed", reason, None)
    assert fake.run.failure == {"point": None, **_error(reason)}
    assert fake.run.exit_code == 64
    fake.clock.advance(3 * TICKS_PER_SECOND)  # FAKE: three seconds pass before the files are written
    on_disk = _assert_rejected(fake, "failed")
    # Nothing was executed, so no benchmark time has elapsed.
    assert (on_disk["run"]["elapsed_seconds"], on_disk["run"]["measured_seconds"]) == (0.0, 0.0)
    assert (on_disk["run"]["started_at"], on_disk["run"]["completed_at"]) == (FAKE_STARTED_AT, FAKE_COMPLETED_AT)
    assert (on_disk["error"], on_disk["errors"], on_disk["stop_reason"]) == (_error(reason), [reason], None)
    # The engine was never built: the result says what was asked and where it ran, and nothing about an engine.
    assert {"engine", "protocol", "grid"} & set(on_disk) == set()
    assert on_disk["coverage"] == {"expected_points": 0, "completed_points": 0, "skipped_points": 0}
    assert (on_disk["checks"], on_disk["results"], on_disk["diagnostics"]) == ([], [], [])
    assert on_disk["environment"] == fake.settings.environment
    # A run that already holds a failure sends nothing when it is executed.
    fake.execute()
    assert fake.engine.calls == [] and fake.run.reason == reason
    with pytest.raises(RuntimeError, match="execute was already called"):
        fake.execute()


def test_a_refusal_of_the_engine_is_recorded_with_its_own_text(tmp_path):
    fake = _start(tmp_path, execute=False)
    fake.run.record_failure("engine_refused", "the engine build raised", "FAKE: no such model")

    assert fake.run.reason == "engine_refused: the engine build raised"
    assert fake.run.exit_code == 64
    on_disk = _assert_rejected(fake, "failed")
    assert on_disk["error"] == {
        "reason": "engine_refused",
        "detail": "the engine build raised",
        "engine_message": "FAKE: no such model",
    }


@pytest.mark.parametrize(
    ("reason", "row"),
    [
        (
            "resolved_facts_mismatch",
            {"rule": "release", "verdict": "fail", "requested": "0.5.23", "resolved": "0.5.22"},
        ),
        (
            "undeclared_engine_environment",
            {"rule": "FAKE.engine_environment", "verdict": "fail", "requested": [], "resolved": ["SGLANG_FAKE"]},
        ),
    ],
)
def test_a_row_the_launcher_failed_before_the_build_is_written_with_its_reason_for_every_rank(tmp_path, reason, row):
    # FAKE: the launcher found the fact after the run was made and before it built an engine. Its list of rows
    # is read when the result is built, so the row it adds then is written.
    rows: list = []
    fake = _start(tmp_path, "prefill", dp_size=2, checks=rows, execute=False)
    rows.append(row)
    fake.run.record_failure(reason, "FAKE: found before the engine was built")

    text = f"{reason}: FAKE: found before the engine was built"
    assert (fake.run.status, fake.run.reason, fake.run.stop_reason, fake.run.exit_code) == ("failed", text, None, 64)
    _assert_rejected(fake, "failed")
    # One file for every rank of the request, each with the row and nothing about an engine.
    assert [Path(path).name for path in fake.rank_paths()] == ["benchmark.json", "benchmark_dp1.json"]
    for path in fake.rank_paths():
        on_disk = json.loads(Path(path).read_text(encoding="utf-8"))
        assert (on_disk["checks"], on_disk["error"]) == ([row], _error(text))
        assert {"engine", "protocol", "grid"} & set(on_disk) == set()


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        # The words of a failure are the contract's shared ones and SGLang's own; the detail is another argument.
        (("rejected: FAKE one text",), ValueError, "reason must be a shared reason word of the contract or sglang:"),
        (("recorder_fault", "FAKE"), ValueError, "reason must be a shared reason word of the contract or sglang:"),
        (("sglang:two words", "FAKE"), ValueError, "reason must be a shared reason word of the contract or sglang:"),
        ((None,), ValueError, "reason must be a shared reason word of the contract or sglang:"),
        (("rejected", ""), TypeError, "detail must be a str that is not empty, or None, got ''"),
        (("rejected", 7), TypeError, "detail must be a str that is not empty, or None, got 7"),
        (("rejected", "FAKE", b"x"), TypeError, "engine_message must be a str that is not empty, or None"),
        (("engine_refused", "FAKE"), ValueError, "the reason 'engine_refused' needs the engine's text"),
    ],
)
def test_record_failure_refuses_what_is_no_failure_of_a_result(tmp_path, arguments, error, message):
    fake = _start(tmp_path, execute=False)
    with pytest.raises(error, match=message):
        fake.run.record_failure(*arguments)
    assert fake.run.status is None
    # A word of a point and one of SGLang's own are reasons too.
    fake.run.record_failure("sglang:recorder_fault")
    assert (fake.run.reason, fake.run.exit_code) == ("sglang:recorder_fault", 65)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_a_failure_recorded_after_execute_fails_a_complete_run_and_keeps_its_rows(tmp_path, mode):
    fake = _start(tmp_path, mode)
    assert fake.run.status == "complete"

    fake.run.record_failure("stopped", "FAKE signal after the sweep")

    # A run that was told to stop failed, and its stop reason says so.
    assert (fake.run.status, fake.run.reason) == ("failed", "stopped: FAKE signal after the sweep")
    assert (fake.run.stop_reason, fake.run.exit_code) == ("signal", 65)
    on_disk = _assert_rejected(fake, "failed")
    assert (on_disk["stop_reason"], on_disk["error"]) == ("signal", _error("stopped: FAKE signal after the sweep"))
    points = len(fake.built.points)
    assert on_disk["coverage"] == {"expected_points": points, "completed_points": points, "skipped_points": 0}
    assert [row["fpms"][0]["wall_time"] for row in on_disk["results"]] == [
        _expected_sample(point) for point in fake.built.points
    ]
    assert {"engine", "protocol", "grid"} <= set(on_disk)


@pytest.mark.parametrize("stop", ["system_exit", "keyboard_interrupt"])
def test_a_stop_raised_by_the_engine_passes_through_execute(tmp_path, stop):
    # SGLang turns SIGTERM into SystemExit inside an engine call once the first request has been sent.
    victim = _victim(_plan_only(tmp_path, "decode"))
    fake = _start(tmp_path, "decode", execute=False, faults={(victim.benchmark_id, "run", 0): stop})

    with pytest.raises(SystemExit if stop == "system_exit" else KeyboardInterrupt):
        fake.execute()

    # The run has no outcome until the caller records the stop.
    assert (fake.run.status, fake.run.reason) == (None, None)
    with pytest.raises(RuntimeError, match="the run has no outcome yet"):
        fake.run.payloads()
    fake.run.record_failure("stopped", "FAKE SystemExit from an engine call")
    on_disk = _assert_rejected(fake, "failed")
    # The stop names no point, and the rows of the points before it are kept beside the facts of the engine.
    assert on_disk["error"] == _error("stopped: FAKE SystemExit from an engine call")
    assert (on_disk["stop_reason"], on_disk["skipped_points"], on_disk["diagnostics"]) == ("signal", [], [])
    assert on_disk["coverage"]["completed_points"] == victim.benchmark_id - 1
    assert [row["rule"] for row in on_disk["checks"]] == [
        row["rule"] for row in rules.fact_checks(fake.settings.request, on_disk["engine"])
    ]
    # The elapsed time ends where execute was left, not where the result was built.
    elapsed = on_disk["run"]["elapsed_seconds"]
    fake.clock.advance(TICKS_PER_SECOND)
    assert fake.payload()["run"]["elapsed_seconds"] == elapsed


@pytest.mark.parametrize(
    ("mode", "stage", "fault", "after"),
    [
        ("prefill", "meas", "stop", "the meas call of benchmark_id={id}"),
        ("prefill", "seed", "stop", "the seed call of benchmark_id={id}"),
        ("decode", "run", "stop", "the run call of benchmark_id={id}"),
        # A call that a stop cut short is no finding about the engine: the stop is reported, not the call.
        (
            "decode",
            "run",
            "stop_raise",
            "the run call of benchmark_id={id}, which raised RuntimeError: FAKE engine failure during a stop",
        ),
    ],
)
def test_a_stop_the_engine_reports_after_a_call_ends_the_run_with_the_points_measured_so_far(
    tmp_path, mode, stage, fault, after
):
    victim = _victim(_plan_only(tmp_path, mode))
    fake = _start(tmp_path, mode, faults={(victim.benchmark_id, stage, 0): fault})

    detail = "the run was told to stop; the engine said so after " + after.format(id=victim.benchmark_id)
    assert (fake.run.status, fake.run.reason) == ("failed", f"stopped: {detail}")
    assert (fake.run.stop_reason, fake.run.exit_code) == ("signal", 65)
    # Nothing was sent after the call the stop was found after, and the engine was asked after every call.
    assert fake.engine.calls[-1].key == (victim.benchmark_id, stage, 0)
    assert fake.engine.stop_questions == len(fake.engine.calls)
    on_disk = _assert_rejected(fake, "failed")
    # A stop is no finding about the point that was being staged: the failure names none.
    assert (on_disk["status"], on_disk["stop_reason"], on_disk["error"]) == (
        "failed",
        "signal",
        _error(f"stopped: {detail}"),
    )
    assert on_disk["diagnostics"] == []
    assert on_disk["coverage"] == {
        "expected_points": len(fake.built.points),
        "completed_points": victim.benchmark_id - 1,
        "skipped_points": 0,
    }
    assert [row["point"] for row in on_disk["results"]] == fake.built.point_dicts()[: victim.benchmark_id - 1]
    # The result of a run that was stopped after the build holds the engine block and the rows of its facts.
    assert on_disk["checks"] == rules.fact_checks(fake.settings.request, on_disk["engine"])


def test_a_stop_during_the_self_test_is_written_with_the_engine_block_and_no_rows(tmp_path):
    fake = _start(tmp_path, "decode", faults={(0, "free", FREE_BATCH_SHAPE): "stop"})

    reason = "stopped: the run was told to stop; the engine said so after the free call"
    assert (fake.run.status, fake.run.reason, len(fake.engine.calls)) == ("failed", reason, 1)
    on_disk = _assert_rejected(fake, "failed")
    assert (on_disk["stop_reason"], on_disk["results"]) == ("signal", [])
    assert {"engine", "protocol", "grid"} <= set(on_disk)
    assert on_disk["checks"] == rules.fact_checks(fake.settings.request, on_disk["engine"])


def test_the_engine_is_asked_for_a_stop_after_every_call_and_must_answer_with_a_bool(tmp_path):
    complete = _start(tmp_path / "complete", "agg")
    assert complete.run.status == "complete"
    assert complete.engine.stop_questions == len(complete.engine.calls) > 20

    # An engine object whose answer is no bool is a fault of the caller, not a stop.
    fake = _start(tmp_path / "answer", "prefill", faults={(0, "free", FREE_BATCH_SHAPE): "stop_answer"})
    assert fake.run.reason == ("internal_error: TypeError: engine.stop_requested() must return a bool, got 'yes'")
    assert (fake.run.stop_reason, fake.run.exit_code, len(fake.engine.calls)) == (None, 70, 1)


def test_an_unexpected_exception_is_recorded_as_an_internal_error(tmp_path, monkeypatch):
    fake = _start(tmp_path, "prefill", execute=False)
    real = artifact.build_fpm

    def fake_build_fpm(record, rank, samples, *, scheduled_requests, extra=None):
        if record["benchmark_id"] == 3:
            raise ZeroDivisionError("FAKE bug")
        return real(record, rank, samples, scheduled_requests=scheduled_requests, extra=extra)

    monkeypatch.setattr(artifact, "build_fpm", fake_build_fpm)
    fake.execute()

    # The text starts with the reason, so a caller can tell an internal error by it; the point that was being
    # staged is named at the end and is not recorded as a failed point.
    reason = "internal_error: ZeroDivisionError: FAKE bug (while staging benchmark_id=3)"
    assert (fake.run.status, fake.run.reason, fake.run.exit_code) == ("failed", reason, 70)
    assert max(fake.sent_benchmark_ids()) == 3
    on_disk = _assert_rejected(fake, "failed")
    assert (on_disk["error"], on_disk["skipped_points"], on_disk["diagnostics"]) == (_error(reason), [], [])
    assert on_disk["coverage"]["completed_points"] == 2


def _without(key: str):
    def edit(parts: dict) -> None:
        del parts[key]

    return edit


def _with(path: str, value):
    """An edit of the launcher's parts: set ``parts[a][b] = value`` for ``path`` "a.b"."""

    def edit(parts: dict) -> None:
        *parents, last = path.split(".")
        target = parts
        for key in parents:
            target = target[key]
        target[last] = value

    return edit


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (
            {"expected_scheduler_processes": 0},
            "internal_error: ValueError: settings.expected_scheduler_processes must be >= 1, got 0",
        ),
        (
            {"log_wait_seconds": -1.0},
            "internal_error: ValueError: settings.log_wait_seconds must be finite and >= 0, got -1.0",
        ),
        (
            {"content_source": "FAKE"},
            "internal_error: ValueError: settings.content_source must be one of ('seeded_token_ids', "
            "'dataset_text_chains'), got 'FAKE'",
        ),
        # The source of the prompts and the pool the run is given must say the same.
        (
            {"content_source": "dataset_text_chains"},
            "internal_error: TypeError: settings.content_source names dataset text, and execute was given no text pool",
        ),
        ({"checks": None}, "internal_error: TypeError: settings.checks must be a list, got NoneType"),
        ({"diagnostics": ()}, "internal_error: TypeError: settings.diagnostics must be a list, got tuple"),
        ({"engine": None}, "internal_error: TypeError: settings.engine must be a dict, got NoneType"),
        # A run that reaches execute has an engine, and the launcher hands over all its parts of the block.
        (
            {"edit_parts": _without("argv")},
            "internal_error: ValueError: settings.engine must have exactly the keys ['build', 'argv', 'kv_cache', "
            "'model', 'native'], got ['build', 'kv_cache', 'model', 'native']",
        ),
        (
            {"edit_parts": _with("kv_cache.stored_dtype", "torch.bfloat16")},
            "internal_error: ValueError: settings.engine['kv_cache'] must have exactly the key 'argument', got "
            "['argument', 'stored_dtype']",
        ),
        (
            {"edit_parts": _with("model", None)},
            "internal_error: TypeError: settings.engine['model'] must be a dict, got NoneType",
        ),
        # The keys of the native block the driver writes are not the launcher's to give.
        (
            {"edit_parts": _with("native.limits", {})},
            "internal_error: ValueError: settings.engine['native'] may not contain ['limits']: the driver writes "
            "these keys",
        ),
    ],
)
def test_a_bad_setting_is_recorded_as_an_internal_error_before_any_request(tmp_path, options, reason):
    fake = _start(tmp_path, **options)
    assert (fake.run.status, fake.run.reason, fake.run.exit_code) == ("failed", reason, 70)
    assert fake.engine.calls == []
    on_disk = _assert_failed_before_the_grid(fake, reason)
    assert "engine" not in on_disk


def test_a_text_pool_for_a_run_that_was_set_up_for_seeded_ids_is_an_internal_error(tmp_path):
    fake = _start_text(tmp_path, content_source="seeded_token_ids")
    assert fake.run.reason == (
        "internal_error: TypeError: settings.content_source names seeded token ids, and execute was given a text pool"
    )
    assert fake.engine.calls == []


@pytest.mark.parametrize(
    ("edit", "error", "message"),
    [
        # What the contract's reader refuses, in its words: the key path first.
        (
            lambda document: document["run"].update(time_budget_seconds=0),
            ValueError,
            r"^request\.run\.time_budget_seconds",
        ),
        (
            lambda document: document["workload"].update(phases=["decode", "prefill"]),
            ValueError,
            r"^request\.workload\.phases",
        ),
        (lambda document: document["target"]["model"].pop("path"), ValueError, r"^request\.target\.model"),
        (lambda document: document["run"].update(FAKE_key=1), ValueError, r"^request\.run: unknown key"),
        # An output path that names no file.
        (lambda document: document["run"].update(output_path="/results/"), ValueError, "output_path"),
    ],
)
def test_the_constructor_raises_for_a_request_no_result_can_be_written_for(tmp_path, edit, error, message):
    with pytest.raises(error, match=message):
        _start(tmp_path, execute=False, edit_request=edit)


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"run_id": 7}, TypeError, "settings.run_id must be a str, got int"),
        ({"run_id": ""}, ValueError, "run_id must be non-empty and use only "),
        # The barest failed result must pass the contract validator: these are its refusals.
        ({"request_sha256": "FAKE"}, ValueError, r"^result\.run\.request_sha256"),
        ({"started_at_utc": None}, ValueError, r"^result\.run\.started_at"),
        ({"environment": {"retired_set": []}}, ValueError, r"^result\.environment"),
        ({"environment": None}, ValueError, r"^result\.environment: must be an object, got null"),
    ],
)
def test_the_constructor_raises_for_settings_the_barest_failed_result_cannot_carry(tmp_path, overrides, error, message):
    with pytest.raises(error, match=message):
        _start(tmp_path, execute=False, **overrides)
    with pytest.raises(TypeError, match="settings must be a RunSettings record, got dict"):
        driver.BenchmarkRun({}, tmp_path, started_at=0.0)


def test_a_block_that_is_not_json_fails_at_the_dry_build_before_any_request(tmp_path):
    fake = _start(tmp_path, edit_parts=_with("build.handle", object()))

    assert fake.run.status == "failed"
    assert fake.run.reason.startswith("internal_error: TypeError: engine is not JSON data: ")
    assert fake.engine.calls == []
    # The failed result is written without the three blocks, which are what could not be written, and says so.
    on_disk = _assert_rejected(fake, "failed")
    text = fake.run.reason.removeprefix("internal_error: ")
    assert {"engine", "protocol", "grid"} & set(on_disk) == set()
    assert on_disk["diagnostics"] == [
        {"kind": "blocks_omitted", "blocks": ["results", "engine", "protocol", "grid"], "error": text}
    ]
    # The rows of the facts check are kept: they are the driver's own.
    assert [row["verdict"] for row in on_disk["checks"]] == ["pass"] * 8


@pytest.mark.parametrize(
    ("edit", "start"),
    [
        (_with("build.nan", float("nan")), "internal_error: ValueError: engine is not JSON data: "),
        # What the contract validator refuses in the launcher's parts of the engine block.
        (_with("argv", "--model-path /fake"), "internal_error: ValueError: result.engine.argv"),
        (_with("model.FAKE_key", 1), "internal_error: ValueError: result.engine.model"),
        (_with("model.dtype", 7), "internal_error: ValueError: result.engine.model.dtype"),
    ],
)
def test_a_block_the_result_refuses_fails_at_the_dry_build(tmp_path, edit, start):
    fake = _start(tmp_path, edit_parts=edit)
    assert fake.run.reason.startswith(start), fake.run.reason
    assert fake.engine.calls == []
    on_disk = _assert_rejected(fake, "failed")
    assert [entry["kind"] for entry in on_disk["diagnostics"]] == ["blocks_omitted"]
    assert "engine" not in on_disk


def test_write_leaves_the_rows_out_when_no_result_can_hold_them(tmp_path):
    # FAKE: a kept sample that is longer than the whole run. No result with that row can be built, so the
    # failed result is written without rows and the pod has its reason.
    fake = _start(tmp_path, "prefill")
    assert fake.run.status == "complete"
    for fpm in fake.run._measurements[0]["rank_fpms"].values():
        fpm["wall_time"] = 10.0

    on_disk = _assert_rejected(fake, "failed")
    text = fake.run.reason.removeprefix("internal_error: ")
    assert text.startswith("ValueError: the measured steps sum to ")
    assert (on_disk["error"], on_disk["results"]) == (_error(fake.run.reason), [])
    assert on_disk["coverage"]["completed_points"] == 0
    assert on_disk["diagnostics"] == [{"kind": "blocks_omitted", "blocks": ["results"], "error": text}]
    # What the run was is still there: only the rows went.
    assert {"engine", "protocol", "grid"} <= set(on_disk)
    assert fake.run.exit_code == 70


def test_write_leaves_the_rows_and_the_blocks_out_when_the_engine_block_cannot_be_written(tmp_path):
    # FAKE: the launcher adds something to its native block after the sweep that is no JSON data, as the text
    # of an exception object would be. A row cannot stand without the engine block, so both go.
    fake = _start(tmp_path, "decode")
    assert fake.run.status == "complete"
    fake.settings.engine["native"]["engine_shutdown_error"] = RuntimeError("FAKE: not JSON")

    on_disk = _assert_rejected(fake, "failed")
    text = fake.run.reason.removeprefix("internal_error: ")
    assert text.startswith("TypeError: engine is not JSON data: ")
    assert (on_disk["error"], on_disk["results"]) == (_error(fake.run.reason), [])
    assert {"engine", "protocol", "grid"} & set(on_disk) == set()
    assert on_disk["diagnostics"] == [
        {"kind": "blocks_omitted", "blocks": ["results", "engine", "protocol", "grid"], "error": text}
    ]
    assert [row["verdict"] for row in on_disk["checks"]] == ["pass"] * 8


def test_write_keeps_a_failed_point_in_the_detail_when_the_rows_are_left_out(tmp_path):
    victim = _victim(_plan_only(tmp_path, "prefill"))
    fake = _start(tmp_path, "prefill", faults={(victim.benchmark_id, "meas", 0): "raise"})
    assert fake.run.failure["point"] == victim.as_dict()
    for fpm in fake.run._measurements[0]["rank_fpms"].values():
        fpm["wall_time"] = 10.0

    on_disk = _assert_rejected(fake, "failed")
    # The failed point is the one after the last row, so it cannot be recorded as a point without the rows.
    # The failure keeps its words and names its point in the detail.
    detail = f"benchmark_id={victim.benchmark_id}: RuntimeError: FAKE engine failure"
    assert on_disk["error"] == {"reason": "engine_call_failed", "detail": detail, "engine_message": None}
    assert fake.run.reason == f"engine_call_failed: {detail}"
    assert (on_disk["results"], [entry["kind"] for entry in on_disk["diagnostics"]]) == ([], ["blocks_omitted"])
    assert on_disk["diagnostics"][0]["error"].startswith("ValueError: the measured steps sum to ")


def test_the_failed_point_of_a_run_is_held_to_the_order_of_the_ids_when_its_result_is_built(tmp_path):
    victim = _victim(_plan_only(tmp_path, "prefill"))
    fake = _start(tmp_path, "prefill", faults={(victim.benchmark_id, "meas", 0): "raise"})
    completed = len(fake.run._measurements)
    assert fake.run.failure["point"]["benchmark_id"] == completed + 1
    # FAKE: the failure names the point two ids after the last row. It is none that the run measured or
    # skipped, which is all that the shared builder asks of it.
    core = fake.run._core
    core._failure = {**core._failure, "point": {**core._failure["point"], "benchmark_id": completed + 2}}

    with pytest.raises(ValueError) as refused:
        core.payloads()
    assert str(refused.value) == (
        f"the failed point has benchmark_id={completed + 2}, but {completed} points completed before it"
    )


def test_write_ends_with_the_barest_failed_result_when_the_launcher_rows_cannot_be_written(tmp_path):
    # FAKE: a row of the launcher's facts check that is no JSON data. It stands in every result but the barest.
    fake = _start(tmp_path, "decode")
    assert fake.run.status == "complete"
    fake.settings.checks.append({"rule": "FAKE", "verdict": "pass", "requested": object(), "resolved": None})

    on_disk = _assert_rejected(fake, "failed")
    assert fake.run.exit_code == 70
    assert on_disk["error"]["reason"] == "internal_error"
    first, _, rest = on_disk["error"]["detail"].partition("; the run had failed with: ")
    assert first.startswith("TypeError: checks is not JSON data: ")
    assert rest == f"internal_error: {first}"
    assert (on_disk["checks"], on_disk["results"]) == ([], [])
    assert {"engine", "protocol", "grid"} & set(on_disk) == set()
    assert on_disk["diagnostics"] == [
        {
            "kind": "blocks_omitted",
            "blocks": ["results", "engine", "protocol", "grid", "checks", "diagnostics"],
            "error": first,
        }
    ]


def test_write_raises_what_is_no_refusal_of_a_result_and_writes_nothing_twice(tmp_path):
    fake = _start(tmp_path, "prefill")
    (fake.pod / "benchmark.json").mkdir()  # FAKE: a directory stands where the file of rank 0 goes

    with pytest.raises(OSError):
        fake.run.write()
    with pytest.raises(RuntimeError, match="write was already called for this run and did not finish"):
        fake.run.write()


def test_write_writes_once(tmp_path, monkeypatch):
    fake = _start(tmp_path, "prefill")
    first = fake.run.write()
    path = fake.pod / "benchmark.json"
    before = (path.stat().st_ino, path.read_bytes())

    # A failure recorded afterwards, as a late signal would, does not reach the files.
    fake.run.record_failure("stopped", "FAKE signal after the write")
    fake.run.add_diagnostic({"kind": "FAKE_late_entry"})
    calls = []
    monkeypatch.setattr(artifact, "write_artifacts", lambda *args: calls.append(args))
    second = fake.run.write()

    assert second == first == {"status": "complete", "paths": [str(path), str(fake.pod / "benchmark_merged.json")]}
    assert calls == [] and (path.stat().st_ino, path.read_bytes()) == before
    # The run keeps the outcome that was written.
    assert (fake.run.status, fake.run.reason, fake.payload()["status"]) == ("complete", None, "complete")
    assert fake.payload()["diagnostics"] == []
    second["paths"].clear()  # the returned dict is the caller's
    assert fake.run.write() == first


def test_a_run_without_an_outcome_is_written_as_failed(tmp_path):
    fake = _start(tmp_path, execute=False)

    written = fake.run.write()

    reason = "internal_error: the result files were written before the run had an outcome"
    assert (written["status"], fake.run.reason) == ("failed", reason)
    (on_disk,) = _contract(fake.rank_paths())
    assert on_disk["error"] == _error(reason)


# ---------------------------------------------------------------------------------------------------------------
# The request and the facts check
# ---------------------------------------------------------------------------------------------------------------


def _assert_facts_mismatch(fake: _FakeRun, detail: str, failed: list[str]) -> dict:
    """The run ended on its facts: no request was sent, and the result holds the engine block and the rows."""
    reason = f"resolved_facts_mismatch: {detail}"
    assert (fake.run.status, fake.run.reason) == ("failed", reason)
    assert (fake.run.stop_reason, fake.run.exit_code) == (None, 64)
    assert fake.engine.calls == []
    on_disk = _assert_rejected(fake, "failed")
    assert (on_disk["error"], on_disk["errors"]) == (_error(reason), [reason])
    # The facts are checked before the grid is planned.
    assert "engine" in on_disk and "grid" not in on_disk and "protocol" not in on_disk
    assert on_disk["checks"] == rules.fact_checks(fake.settings.request, on_disk["engine"])
    assert [row["rule"] for row in on_disk["checks"] if row["verdict"] == "fail"] == failed
    assert on_disk["results"] == []
    return on_disk


def _request_limit(name: str, value):
    def edit(document: dict) -> None:
        document["engine"]["limits"][name] = value

    return edit


@pytest.mark.parametrize(
    ("options", "detail", "failed"),
    [
        # SGLang can switch its radix cache off for a model when it builds the scheduler; only the header says so.
        (
            {"edit_header": _edit("checks.disable_radix_cache", True)},
            "kv_cache.prefix_cache: the radix cache is off (disable_radix_cache=true); SGLang may have disabled it "
            "for this model",
            ["kv_cache.prefix_cache"],
        ),
        # The dtype every KV pool stored is held against the KV-cache label of the request.
        (
            {"edit_header": _edit("kv_cache_stored_dtype", "torch.bfloat16")},
            "kv_cache.stored_dtype: the label 'fp8' stands for the stored dtype 'torch.float8_e4m3fn'",
            ["kv_cache.stored_dtype"],
        ),
        (
            {"edit_header": _edit("kv_cache_stored_dtype", "torch.float32")},
            "kv_cache.stored_dtype: the label 'fp8' stands for the stored dtype 'torch.float8_e4m3fn'",
            ["kv_cache.stored_dtype"],
        ),
        # The release every scheduler process reports is held against the release of the request.
        (
            {"edit_header": _edit("sglang_version", "0.5.22")},
            "release: SGLang 0.5.22 is installed, the cell is for 0.5.23",
            ["release"],
        ),
        # And against the tested releases, by the same rule: the driver has no list of its own to refuse a
        # header by, so the result of such a run holds the row and the engine block.
        (
            {"edit_header": _edit("sglang_version", "0.5.24")},
            "release: SGLang 0.5.24 is not a tested version (tested: 0.5.22, 0.5.23)",
            ["release"],
        ),
        # The limits of a rank, whole and together with SGLang's own.
        (
            {"edit_request": _request_limit("context_length", 4096)},
            "limits.context_length: the value of a rank must equal the requested one",
            ["limits.context_length"],
        ),
        (
            {"edit_request": _request_limit("max_num_seqs", 8)},
            "limits.max_num_seqs: a rank must run at most the requested number of requests",
            ["limits.max_num_seqs"],
        ),
        # The FAKE limits hold a chunk size of 96 and a prefill budget of 80: a request for 96 finds one of them.
        (
            {"edit_request": _request_limit("max_num_batched_tokens", 96)},
            "limits.prefill_token_budget: the value of a rank must equal the requested one",
            ["limits.prefill_token_budget"],
        ),
        (
            {"edit_request": _request_limit("max_num_batched_tokens", 64)},
            "limits.max_num_batched_tokens: the value of a rank must equal the requested one; "
            "limits.prefill_token_budget: the value of a rank must equal the requested one",
            ["limits.max_num_batched_tokens", "limits.prefill_token_budget"],
        ),
        # What the launcher resolved: the argument of the KV cache, the expert layers, the sizes.
        (
            {"edit_parts": _with("kv_cache.argument", None)},
            "kv_cache.argument: SGLang's resolved kv_cache_dtype is not the name of a dtype",
            ["kv_cache.argument"],
        ),
        (
            {"edit_parts": _with("native.tp_size", 2)},
            "layout: tp_size must be 1, SGLang resolved 2",
            ["layout"],
        ),
    ],
    ids=lambda value: value[0] if isinstance(value, list) else None,
)
def test_a_fact_the_engine_resolved_otherwise_ends_the_run_before_any_request(tmp_path, options, detail, failed):
    fake = _start(tmp_path, "decode", **options)
    on_disk = _assert_facts_mismatch(fake, detail, failed)
    # The engine block is the one the run would have measured with.
    assert _native(on_disk)["limits"] == fake.limits.as_dict()
    assert _native(on_disk)["self_test"] == [] and _native(on_disk)["first_token_need"] is None


def test_a_cap_of_running_requests_that_sglang_lowered_is_a_row_and_a_diagnostic_and_no_mismatch(tmp_path):
    # SGLang lowers an explicit cap of running requests to what the KV pool allows. The run goes on with the
    # lower cap, and its decode batch axis ends there.
    fake = _start(tmp_path, "decode", edit_request=_request_limit("max_num_seqs", 64))

    assert max(point.batch_size for point in fake.built.points) == 9
    on_disk = _assert_accepted(fake)
    row = {
        "rule": "limits.max_num_seqs",
        "verdict": "adjusted",
        "requested": 64,
        "resolved": 9,
        "detail": "SGLang lowered the cap of running requests; the decode batch axis ends at the lower cap",
    }
    assert on_disk["checks"][-1] == row
    assert [entry["verdict"] for entry in on_disk["checks"][:-1]] == ["pass"] * 7
    assert on_disk["diagnostics"] == [{"kind": "engine_limit_reduced", **row}]
    assert on_disk["engine"]["limits"]["max_num_seqs"] == 9


def test_a_request_that_names_no_limit_has_no_limit_row(tmp_path):
    def no_limits(document: dict) -> None:
        del document["engine"]["limits"]

    fake = _start(tmp_path, "prefill", edit_request=no_limits)
    on_disk = _assert_accepted(fake)
    assert [row["rule"] for row in on_disk["checks"]] == [
        "release",
        "layout",
        "model.has_expert_layers",
        "kv_cache.argument",
        "kv_cache.prefix_cache",
        "kv_cache.stored_dtype",
    ]


def test_a_request_for_both_token_budgets_passes_when_the_engine_resolved_both(tmp_path):
    limits = _limits(1, max_prefill_tokens=96)
    fake = _start(tmp_path, "prefill", limits=limits, edit_request=_request_limit("max_num_batched_tokens", 96))
    on_disk = _assert_accepted(fake)
    assert [(row["rule"], row["verdict"], row["resolved"]) for row in on_disk["checks"][-2:]] == [
        ("limits.max_num_batched_tokens", "pass", 96),
        ("limits.prefill_token_budget", "pass", 96),
    ]


def test_the_rows_of_the_launcher_stand_before_the_rows_of_the_driver_and_none_twice(tmp_path):
    # FAKE: the launcher checked two facts before it built the engine. One of them the driver finds again from
    # the headers, with the same values; that row is written once.
    release = {"rule": "release", "verdict": "pass", "requested": "0.5.23", "resolved": "0.5.23"}
    before = {"rule": "FAKE.before_the_build", "verdict": "pass", "requested": 1, "resolved": 1}
    fake = _start(tmp_path, "prefill", checks=[before, release])

    on_disk = _assert_accepted(fake)
    assert on_disk["checks"][:2] == [before, release]
    assert [row["rule"] for row in on_disk["checks"][2:]] == [
        "layout",
        "model.has_expert_layers",
        "kv_cache.argument",
        "kv_cache.prefix_cache",
        "kv_cache.stored_dtype",
        "limits.context_length",
        "limits.max_num_seqs",
    ]


def test_a_layout_the_engine_resolved_otherwise_than_the_request_names_it_is_rejected(tmp_path):
    # The fact row of the layout compares SGLang's own sizes and holds the expert tensor-parallel size of the
    # request against nothing. The six sizes of the result are held to the request as well.
    def other_expert_tp(document: dict) -> None:
        document["target"]["layout"]["moe_tp"] = 2

    fake = _start(tmp_path, "prefill", dp_size=2, edit_request=other_expert_tp)

    resolved = {"tp": 1, "pp": 1, "dp": 2, "cp": 1, "moe_tp": 1, "moe_ep": 2}
    reason = (
        f"rejected: SGLang resolved the layout {resolved} and the request names {resolved | {'moe_tp': 2}}; "
        "they differ in moe_tp"
    )
    assert (fake.run.status, fake.run.reason, fake.run.exit_code) == ("failed", reason, 64)
    assert fake.engine.calls == []
    on_disk = _assert_rejected(fake, "failed")
    assert {row["verdict"] for row in on_disk["checks"]} == {"pass"}
    assert "engine" in on_disk and "grid" not in on_disk


def test_sizes_that_are_no_layout_of_a_cell_are_rejected(tmp_path):
    fake = _start(tmp_path, "prefill", processes=3, edit_parts=_with("native.attn_dp_size", 2))
    assert fake.run.reason == (
        "rejected: the sizes SGLang resolved are not the layout of a cell: tp_size 3 is not a multiple of "
        "attn_dp_size 2"
    )
    on_disk = _assert_failed_before_the_grid(fake, fake.run.reason)
    assert "engine" not in on_disk


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        # The capability table of SGLang's rules, asked for the request as the launcher asks it.
        (
            lambda document: document["measurement"].update(clock="gpu"),
            "rejected: measurement.clock = gpu is not supported: an SGLang run times a step on the clock of the "
            "scheduler process",
        ),
        (
            lambda document: document["state"].update(decode_context="synthetic"),
            None,
        ),
        (
            lambda document: document["engine"].update(environment={"SGLANG_ENABLE_COLOCATED_BATCH_GEN": "1"}),
            "rejected: SGLANG_ENABLE_COLOCATED_BATCH_GEN must be unset without DP attention",
        ),
        # The content of the run is held to the word of the request.
        (
            lambda document: document["content"].update(source="dataset_text"),
            "rejected: the request asks for the content 'dataset_text' and the run was set up for 'seeded_token_ids'",
        ),
    ],
)
def test_a_request_the_rules_refuse_is_rejected_before_the_headers_are_waited_for(tmp_path, edit, reason):
    def with_blocks(document: dict) -> None:
        document.setdefault("state", {})
        document.setdefault("content", {})
        edit(document)

    fake = _start(tmp_path, "decode", headers=False, edit_request=with_blocks)

    assert fake.run.status == "failed" and fake.run.reason.startswith("rejected: ")
    if reason is not None:
        assert fake.run.reason == reason
    # The refusal came before anything was read or sent: no header was waited for.
    assert (fake.clock.sleeps, fake.engine.calls, fake.run.exit_code) == (0, [], 64)
    on_disk = _assert_failed_before_the_grid(fake, fake.run.reason)
    assert "engine" not in on_disk and on_disk["checks"] == []


def test_seeded_ids_for_a_model_with_expert_layers_are_rejected_before_any_request(tmp_path):
    # The request leaves the content to the backend, and the run was set up for seeded ids. A model with expert
    # layers is measured with dataset text, so no measured result could carry this run's protocol block.
    fake = _start(tmp_path, "prefill", dp_size=2, seeded=True)

    assert fake.run.reason == (
        "rejected: native SGLang rank artifact of a MoE plan did not send dataset text: expected "
        "protocol.content.source 'dataset_text', found 'seeded_token_ids'"
    )
    assert (fake.engine.calls, fake.run.exit_code) == ([], 64)
    on_disk = _assert_rejected(fake, "failed")
    # The grid was planned by then; the result holds what the run would have been.
    assert {"engine", "protocol", "grid"} <= set(on_disk)
    assert on_disk["protocol"]["content"]["source"] == "seeded_token_ids"


@pytest.mark.parametrize("clock", ["host", "auto"])
def test_the_timing_block_names_the_host_clock_for_every_word_a_request_can_ask_for(tmp_path, clock):
    fake = _start(tmp_path, "prefill", edit_request=lambda document: document["measurement"].update(clock=clock))
    on_disk = _assert_accepted(fake)
    # ``auto`` resolves to the host clock, and the status says that no GPU time stands beside the wall time.
    assert on_disk["protocol"]["timing"] == {
        "metric": "wall_time",
        "clock": "host",
        "requested": clock,
        "status": "unavailable",
        "reason": driver.TIMING_REASON,
    }


def test_the_label_of_the_request_is_the_worker_id_of_every_step_record(tmp_path):
    fake = _start(tmp_path, "decode", edit_request=lambda document: document["run"].update(label="FAKE-label-7"))
    assert fake.run.status == "complete"
    assert {row["fpms"][0]["worker_id"] for row in fake.payload()["results"]} == {"FAKE-label-7"}


def test_the_seed_and_the_state_words_of_the_request_are_written_into_the_protocol_block(tmp_path):
    def edit(document: dict) -> None:
        document["content"] = {"seed": "FAKE-seed-7"}
        document["state"] = {"prefill_prefix": "real", "decode_context": "auto"}

    fake = _start(tmp_path / "asked", "agg", edit_request=edit)
    default = _start(tmp_path / "default", "agg")

    on_disk = _assert_accepted(fake)
    assert on_disk["protocol"]["content"]["seed"] == "FAKE-seed-7"
    # Each word is echoed beside what the run resolved for it, which is real state for both.
    resolved = {"resolved": "real", "method": "radix_cache_seed", "reason": None}
    assert on_disk["protocol"]["state"] == {
        "prefill_prefix": {"requested": "real", **resolved},
        "decode_context": {"requested": "auto", **resolved},
    }
    assert default.payload()["protocol"]["content"]["seed"] == "0"
    # The seed is the seed of the prompts: the same calls carry other token ids.
    assert [call.rids for call in fake.engine.calls] == [call.rids for call in default.engine.calls]
    assert [call.prompts for call in fake.engine.calls] != [call.prompts for call in default.engine.calls]


# ---------------------------------------------------------------------------------------------------------------
# diagnostics[]
# ---------------------------------------------------------------------------------------------------------------


def test_a_host_value_the_recorder_could_not_read_is_null_in_the_engine_block_and_has_a_diagnostic(tmp_path):
    def unreadable_torch(index: int, header: dict) -> dict:
        header["host"]["torch"] = dict(UNREADABLE)
        header["host"]["cuda"] = None
        return header

    fake = _start(tmp_path, "prefill", edit_header=unreadable_torch)

    on_disk = _assert_accepted(fake)
    # The value that could not be read is null and has its entry; a null the recorder wrote has none.
    assert on_disk["engine"]["host"] == {**FAKE_HOST, "torch": None, "cuda": None}
    assert on_disk["diagnostics"] == [
        {"kind": "host_value_unreadable", "name": "torch", "error": UNREADABLE["unreadable"]}
    ]


def test_the_entries_of_the_launcher_and_of_add_diagnostic_are_written_once_each(tmp_path):
    shutdown = {"kind": "FAKE_engine_shutdown", "seconds": 1.5}
    fake = _start(tmp_path, "prefill", diagnostics=[shutdown], execute=False)

    notice = driver.pool_cut_diagnostic(["FAKE notice, line 1", "FAKE notice, line 2"])
    assert notice == {"kind": "kv_pool_cut", "lines": ["FAKE notice, line 1", "FAKE notice, line 2"]}
    fake.execute(on_grid=lambda: fake.run.add_diagnostic(notice))
    fake.run.add_diagnostic(notice)  # an entry the run already holds is not added again
    fake.run.add_diagnostic(dict(shutdown))  # nor one the launcher's list holds
    late = {"kind": "FAKE_after_the_sweep", "nested": {"values": [1, None, "x"]}}
    fake.run.add_diagnostic(late)
    late["nested"]["values"].append("changed afterwards")  # the entry was copied
    # Two entries are one when they are written as the same JSON, whatever the order of their keys: ``1`` and
    # ``true`` are two.
    fake.run.add_diagnostic({"kind": "FAKE_count", "value": 1})
    fake.run.add_diagnostic({"value": 1, "kind": "FAKE_count"})
    fake.run.add_diagnostic({"kind": "FAKE_count", "value": True})

    on_disk = _assert_accepted(fake)
    assert on_disk["diagnostics"] == [
        shutdown,
        notice,
        {"kind": "FAKE_after_the_sweep", "nested": {"values": [1, None, "x"]}},
        {"kind": "FAKE_count", "value": 1},
        {"kind": "FAKE_count", "value": True},
    ]
    assert [type(entry["value"]) for entry in on_disk["diagnostics"][3:]] == [int, bool]


@pytest.mark.parametrize(
    ("entry", "error", "message"),
    [
        (["kind"], TypeError, "a diagnostics entry must be a dict with a kind that is a str"),
        ({"lines": []}, TypeError, "a diagnostics entry must be a dict with a kind that is a str"),
        ({"kind": 7}, TypeError, "a diagnostics entry must be a dict with a kind that is a str"),
        ({"kind": ""}, TypeError, "a diagnostics entry must be a dict with a kind that is a str"),
        ({"kind": "FAKE", "value": object()}, TypeError, "a diagnostics entry must be JSON data: "),
        ({"kind": "FAKE", "value": float("nan")}, TypeError, "a diagnostics entry must be JSON data: "),
        ({"kind": "FAKE", 1: "x"}, TypeError, "a diagnostics entry must be JSON data with a str for every key"),
        # The entries of the retired names are made from the environment record, one for every name.
        (
            {"kind": "retired_environment_name", "name": "FAKE"},
            ValueError,
            "the entries of the retired names are made from the environment record",
        ),
    ],
)
def test_add_diagnostic_refuses_what_is_no_entry(tmp_path, entry, error, message):
    fake = _start(tmp_path, execute=False)
    with pytest.raises(error, match=message):
        fake.run.add_diagnostic(entry)


@pytest.mark.parametrize("lines", [[], ["FAKE line", 7], "FAKE line", iter(())])
def test_the_pool_cut_entry_needs_the_lines_of_the_notice(lines):
    with pytest.raises(TypeError, match="the lines of the pool-cut notice must be a list of str that is not empty"):
        driver.pool_cut_diagnostic(lines)
    # Any iterable of lines is taken.
    assert driver.pool_cut_diagnostic(iter(["FAKE line"])) == {"kind": "kv_pool_cut", "lines": ["FAKE line"]}


@pytest.mark.parametrize("executed", [False, True])
def test_every_retired_name_of_the_environment_record_has_its_entry_in_every_result(tmp_path, executed):
    # FAKE: the pod was started with two of the retired names, which the pod entry point does not read.
    retired = contract.RETIRED_ENV_NAMES[:2]
    pod_environment = {retired[1]: "FAKE", "FAKE_OTHER": "1", retired[0]: "FAKE"}
    # The launcher may hand the same entries over; each name still has one entry.
    given = [contract.retired_name_diagnostic(retired[0])]
    fake = _start(tmp_path, "prefill", pod_environment=pod_environment, diagnostics=given, execute=executed)
    assert fake.settings.environment["retired_set"] == sorted(retired)

    if not executed:
        fake.run.record_failure("rejected", "FAKE refusal before the engine was built")
        on_disk = _assert_rejected(fake, "failed")
    else:
        on_disk = _assert_accepted(fake)
    assert on_disk["diagnostics"] == [{"kind": "retired_environment_name", "name": name} for name in sorted(retired)]


# ---------------------------------------------------------------------------------------------------------------
# ordinary_token_range
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "excluded", "expected"),
    [
        (10, [], (0, 10)),
        (10, [0], (1, 10)),
        (10, [9], (0, 9)),
        (10, [5], (0, 5)),  # runs of 5 and of 4
        (10, [4], (5, 10)),  # runs of 4 and of 5
        (11, [5], (0, 5)),  # two runs of 5: the lower one
        (10, [0, 1, 2, 7], (3, 7)),
        (10, [7, 2, 0, 1, 2], (3, 7)),  # any order, repeats allowed
        (10, [10, 11, 500, -1], (0, 10)),  # ids outside [0, size) exclude nothing
        (1, [], (0, 1)),
        (151_936, [151_643, 151_644, 151_645, *range(151_646, 151_670)], (0, 151_643)),
        (32_000, [0, 1, 2, 31_999], (3, 31_999)),
    ],
)
def test_ordinary_token_range_is_the_longest_run_without_an_excluded_id(size, excluded, expected):
    low, high = driver.ordinary_token_range(size, excluded)
    assert (low, high) == expected
    # Checked against the definition: no excluded id inside, and no longer run anywhere.
    taken = set(excluded)
    assert not taken & set(range(low, high))
    free = [token not in taken for token in range(size)]
    longest = max(len(list(group)) for value, group in itertools.groupby(free) if value)
    assert high - low == longest
    assert driver.ordinary_token_range(size=size, excluded=iter(excluded)) == expected


# ---------------------------------------------------------------------------------------------------------------
# RecorderLogs
# ---------------------------------------------------------------------------------------------------------------


def _line(record: dict) -> bytes:
    return json.dumps(record, separators=(",", ":")).encode() + b"\n"


def _batch_line(seq: int, mode: str = "EXTEND", rids=("a",)) -> dict:
    return {"type": "batch", "seq": seq, "mode": mode, "rids": list(rids)}


def test_recorder_logs_read_only_what_was_appended_and_keep_a_half_written_line_back(tmp_path):
    logs = driver.RecorderLogs(tmp_path / "not-yet-there")
    logs.poll()  # a directory that does not exist holds no file
    assert (logs.headers, logs.faults, logs.batches("sched-1.jsonl")) == ({}, [], [])

    logs = driver.RecorderLogs(tmp_path)
    path = tmp_path / "sched-1.jsonl"
    header = {"type": "header", "format": 3}
    first = _line(_batch_line(1))
    path.write_bytes(_line(header) + first[:10])
    (tmp_path / "other.jsonl").write_bytes(b"not a recorder file\n")
    (tmp_path / "sched-2.json").write_bytes(b"not a recorder file\n")
    logs.poll()
    assert logs.headers == {"sched-1.jsonl": header}
    assert logs.batches("sched-1.jsonl") == []

    with path.open("ab") as handle:
        handle.write(first[10:] + _line(_batch_line(2, "DECODE", ["a", "b"]))[:-1])
    logs.poll()
    assert [line["seq"] for line in logs.batches("sched-1.jsonl")] == [1]
    with path.open("ab") as handle:
        handle.write(b"\n")
    logs.poll()
    logs.poll()  # nothing new: nothing is read twice
    assert logs.batches("sched-1.jsonl") == [_batch_line(1), _batch_line(2, "DECODE", ["a", "b"])]
    assert logs.faults == []

    # forget drops the lines read so far and keeps counting: the next line must have seq 3.
    logs.forget()
    assert logs.batches("sched-1.jsonl") == [] and logs.headers == {"sched-1.jsonl": header}
    with path.open("ab") as handle:
        handle.write(_line(_batch_line(3)) + _line(_batch_line(5)))
    logs.poll()
    assert logs.batches("sched-1.jsonl") == [_batch_line(3)]
    assert logs.faults == [
        {"file": "sched-1.jsonl", "where": "reader", "error": "line 5: batch line with seq 5, expected 4"}
    ]


def test_recorder_logs_list_fault_lines_and_everything_that_is_not_a_line_of_the_format(tmp_path):
    logs = driver.RecorderLogs(tmp_path)
    good = tmp_path / "sched-1.jsonl"
    good.write_bytes(
        _line({"type": "header", "format": 3})
        + _line(_batch_line(1))
        + _line({"type": "fault", "where": "run_batch", "error": "FAKE"})
        + b"not json\n"
        + _line({"type": "header", "format": 3})
        + _line(_batch_line(3))  # seq 2 was lost
        + _line(_batch_line(4))
    )
    (tmp_path / "sched-2.jsonl").write_bytes(_line(_batch_line(1)))
    logs.poll()

    assert list(logs.headers) == ["sched-1.jsonl"]
    # A line that is not format 3 is not kept.
    assert [line["seq"] for line in logs.batches("sched-1.jsonl")] == [1, 4]
    assert logs.batches("sched-2.jsonl") == []
    # The fault line is passed on as it is; the reader lists every other line with its number.
    assert logs.faults[0] == {"file": "sched-1.jsonl", "where": "run_batch", "error": "FAKE"}
    expected = [
        ("sched-1.jsonl", "line 4: not a JSON line: "),
        ("sched-1.jsonl", "line 5: a header that is not the first line of its file"),
        ("sched-1.jsonl", "line 6: batch line with seq 3, expected 2"),
        ("sched-2.jsonl", "line 1: a batch line in a file without a header"),
    ]
    assert [(fault["file"], fault["where"]) for fault in logs.faults[1:]] == [(name, "reader") for name, _ in expected]
    assert all(fault["error"].startswith(start) for fault, (_, start) in zip(logs.faults[1:], expected, strict=True))


# ---------------------------------------------------------------------------------------------------------------
# The leader's log, a follower's faults and late batches
# ---------------------------------------------------------------------------------------------------------------


def test_the_leader_is_found_by_its_header_and_not_by_the_order_of_the_files(tmp_path):
    # FAKE: the process with the higher pid is the leader. Its batches are seven ticks slower than those of the
    # other process, so a driver that took its times from the first file would show it in every sample.
    def flip(index: int, header: dict) -> dict:
        header["leader"] = index == 1
        header["ranks"]["attn_tp_rank"] = 1 - index
        return header

    fake = _start(tmp_path, "prefill", processes=2, edit_header=flip)

    assert (fake.run.status, fake.run.reason) == ("complete", None)
    assert [row["fpms"][0]["wall_time"] for row in fake.payload()["results"]] == [
        _expected_sample(point) + 7 / TICKS_PER_SECOND for point in fake.built.points
    ]


def test_a_fault_line_in_a_follower_log_fails_the_point(tmp_path):
    victim = _victim(_plan_only(tmp_path, "prefill", processes=2))
    fake = _start(tmp_path, "prefill", processes=2, faults={(victim.benchmark_id, "meas", 0): "follower_fault_line"})
    _assert_point_failed(
        fake, victim, "sglang:recorder_fault: sched-4101.jsonl: process_batch_result: FAKE recorder fault"
    )


@pytest.mark.parametrize(
    ("mode", "stage", "reason"),
    [
        ("decode", "run", "measured_decode_context_mismatch"),
        ("prefill", "meas", "measured_prefill_tokens_mismatch"),
        ("prefill", "warm", "measured_prefill_tokens_mismatch"),
    ],
)
def test_a_batch_that_is_written_after_its_call_was_checked_fails_the_run(tmp_path, mode, stage, reason):
    # FAKE: the scheduler ran one decode batch more for the call, and its line reaches the log only when the
    # next call starts, as the line of a batch does that overlap scheduling launched before the last output.
    victim = _victim(_plan_only(tmp_path, mode))
    fake = _start(tmp_path, mode, faults={(victim.benchmark_id, stage, 0): "late_decode"})

    assert fake.run.status == "failed"
    assert f"{reason}: a DECODE batch (seq " in fake.run.reason
    assert fake.run.reason.endswith(") holds requests of a call that had already been checked")
    # At most one more point was staged before the late line was found.
    assert max(fake.sent_benchmark_ids()) <= victim.benchmark_id + 1
    _assert_rejected(fake, "failed")


# ---------------------------------------------------------------------------------------------------------------
# Text runs: prompts made of the conversations of a text pool
# ---------------------------------------------------------------------------------------------------------------


def _longest_prompt(fake: _FakeRun) -> int:
    """The longest prompt a run sends, worked out here: the points, the self-test and the warm-up."""
    unit = grid.cached_unit(fake.limits.page_size)
    lengths = [2 * unit + 7, 256]
    for point in fake.built.points:
        lengths.append(point.cached_tokens + point.new_tokens if point.phase == "prefill" else point.cached_tokens - 3)
    return max(lengths)


@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("mode", ["prefill", "decode", "agg"])
def test_a_text_run_of_a_small_grid_passes_the_validator_and_the_gate(tmp_path, mode, page_size):
    fake = _start_text(tmp_path, mode, page_size)

    built = fake.built
    assert len(built.points) >= 8 and built.missing_phases == ()
    # Every cached count the fake engine's cache model reported was the planned one, although every FAKE
    # conversation starts with the same five ids: no point was staged twice.
    on_disk = _assert_accepted(fake)
    native = _native(on_disk)
    assert native["restaged_points"] == []

    # The protocol block names the source and the dataset, with the record of the file as it was given, and
    # the native block the pool, beside what a seeded run writes.
    pool = fake.text_pool
    assert on_disk["protocol"]["content"] == {
        "source": "dataset_text",
        "seed": "0",
        "identity": "sglbench-content-v1",
        "token_range": [TOKEN_LOW, TOKEN_HIGH],
        "dataset": FAKE_DATASET,
    }
    assert native["content"] == {
        "issued": native["content"]["issued"],
        "pool": {
            "id_range": [TOKEN_LOW, TOKEN_HIGH],
            "conversations": 64,
            "tokens": pool.tokens,
            "dropped_tokens": 3,
            "dropped_conversations": 1,
        },
    }
    assert pool.tokens == sum(len(row) for row in _fake_conversations()) - 3
    assert (driver.content.CONTENT_TEXT_CHAINS, driver.content.CONTENT_SEEDED_IDS) == (
        "dataset_text_chains",
        "seeded_token_ids",
    )
    seeded = _start(tmp_path / "seeded", mode, page_size).payload()
    assert set(native) == set(_native(seeded)) and set(on_disk) == set(seeded)
    # The cached state of a text run is real as that of a seeded run is, and its rows say so alike.
    assert on_disk["protocol"]["state"] == seeded["protocol"]["state"]
    assert [(row["state"], row["state_method"]) for row in on_disk["results"]] == [
        (row["state"], row["state_method"]) for row in seeded["results"]
    ]
    # The merged file names the dataset as the rank file does.
    merged = json.loads((fake.pod / "benchmark_merged.json").read_text(encoding="utf-8"))
    assert merged["protocol"] == on_disk["protocol"]
    # A prompt that is one slot prefix or one free prompt is text after its first token.
    free = [call for call in fake.engine.calls if call.key[0] == 0]
    whole = [free[number] for number in (FREE_BATCH_SHAPE, FREE_UNALIGNED_SEED, FREE_SEVEN_TOKEN_RUN, FREE_WARMUP)]
    whole += [call for call in fake.engine.calls if call.key[1] in ("seed", "run")]
    assert len(free) == 7 and len(whole) > 8
    for call in whole:
        assert all(_is_fake_text(prompt[1:]) for prompt in call.prompts)
    if mode == "prefill":
        # The one new token of a shot with one new token, the only token its timed batch computes for a
        # request, is text: with no cached tokens the whole prompt, and after a cached prefix the token that
        # follows it. The engine's cache model reported the planned count for each of them, warm and measured.
        one_new = {point.benchmark_id: point for point in built.points if point.new_tokens == 1}
        assert {point.cached_tokens > 0 for point in one_new.values()} == {False, True}
        shots = [call for call in fake.engine.calls if call.key[0] in one_new and call.key[1] in ("warm", "meas")]
        assert len(shots) == 2 * len(one_new)
        for call in shots:
            cached = one_new[call.key[0]].cached_tokens
            assert all(len(prompt) == cached + 1 and _is_fake_text(prompt[-1:]) for prompt in call.prompts)
        # A shot of more new tokens still has one allocated id in the place of its first new token.
        wider = {point.benchmark_id: point for point in built.points if point.new_tokens > 1}
        for call in fake.engine.calls:
            if call.key[0] in wider and call.key[1] == "meas":
                first_new = wider[call.key[0]].cached_tokens
                assert all(TOKEN_LOW <= prompt[first_new] < TOKEN_HIGH for prompt in call.prompts)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_a_text_pool_that_is_not_deeper_than_the_longest_prompt_fails_before_any_request(tmp_path, mode):
    need = _longest_prompt(_plan_only(tmp_path, mode)) + 1
    # Typed here on their own: the longest prefill prompt of this grid has 420 tokens, and the deepest decode
    # context is the input limit of 428 tokens, whose prompt has three tokens less.
    assert need == {"prefill": 421, "decode": 426}[mode]

    def pool_of(tokens: int):
        # Two FAKE conversations that hold ``tokens`` ids in all.
        ids = [FAKE_TEXT_LOW + step % 50 for step in range(tokens)]
        return _fake_pool([ids[:100], ids[100:]])

    fake = _start_text(tmp_path / "shallow", mode, text_pool=pool_of(need))
    reason = f"content_too_shallow: the text pool holds {need} tokens and the longest prompt needs {need}"
    assert (fake.run.status, fake.run.reason, fake.run.exit_code) == ("failed", reason, 65)
    assert fake.engine.calls == []
    on_disk = _assert_rejected(fake, "failed")
    # The grid exists by then.
    assert on_disk["coverage"]["expected_points"] == len(fake.built.points)
    assert on_disk["grid"]["digest"] == fake.built.digest

    # One token more is enough: every chain can then give the longest prompt and the token after it.
    deep = _start_text(tmp_path / "deep", mode, text_pool=pool_of(need + 1))
    assert (deep.run.status, deep.run.reason) == ("complete", None)
    _assert_accepted(deep)


@pytest.mark.parametrize(("mode", "page_size"), [("prefill", 1), ("decode", 64)])
def test_a_text_run_with_a_pool_wider_than_the_token_range_sends_the_ids_outside_it(tmp_path, mode, page_size):
    # The launcher's pool keeps the ids the model counts, so a text can hold ids outside the token range of
    # the run. Here the pool keeps the three FAKE ids that a pool over the token range drops.
    outside = {5, TOKEN_HIGH, TOKEN_HIGH + 7}
    pool = _fake_pool(tokens=(0, TOKEN_HIGH + 8))
    assert (pool.conversations, pool.dropped_tokens, pool.dropped_conversations) == (65, 0, 0)
    fake = _start_text(tmp_path, mode, page_size, text_pool=pool)

    # Every cached count the fake engine's cache model reported was the planned one: no point was staged twice.
    on_disk = _assert_accepted(fake)
    native = _native(on_disk)
    assert native["restaged_points"] == []
    assert on_disk["protocol"]["content"]["token_range"] == [TOKEN_LOW, TOKEN_HIGH]
    # The pool's own range is written beside the token range, which it holds.
    assert native["content"]["pool"] == {
        "id_range": [0, TOKEN_HIGH + 8],
        "conversations": 65,
        "tokens": sum(len(row) for row in _fake_conversations()),
        "dropped_tokens": 0,
        "dropped_conversations": 0,
    }
    prompts = [prompt for call in fake.engine.calls for prompt in call.prompts]
    # The first token of every prompt is an allocated one, from the token range; the text after it is not
    # held to the range, and ids outside it reached the engine.
    assert all(TOKEN_LOW <= prompt[0] < TOKEN_HIGH for prompt in prompts)
    sent_outside = {token for prompt in prompts for token in prompt if not TOKEN_LOW <= token < TOKEN_HIGH}
    assert sent_outside and sent_outside <= outside


def test_a_text_run_needs_the_pool_and_the_record_of_its_dataset_together(tmp_path):
    fake = _start(tmp_path, execute=False)
    low, high = fake.tokens
    with pytest.raises(TypeError, match="text_pool and dataset must be given together: text_pool was given"):
        fake.run.execute(fake.engine, token_low=low, token_high=high, text_pool=_fake_pool())
    with pytest.raises(TypeError, match="text_pool and dataset must be given together: dataset was given"):
        fake.run.execute(fake.engine, token_low=low, token_high=high, dataset=dict(FAKE_DATASET))
    with pytest.raises(TypeError, match="dataset must have the keys .*, it has no \\['sha256'\\]"):
        record = {key: value for key, value in FAKE_DATASET.items() if key != "sha256"}
        fake.run.execute(fake.engine, token_low=low, token_high=high, text_pool=_fake_pool(), dataset=record)
    # None of them started the run.
    assert (fake.run.status, fake.engine.calls) == (None, [])


_NOT_A_SHA256 = r"dataset\['sha256'\] must be the 64 lower-case hexadecimal digits of a SHA-256, got "
_NOT_A_COUNT = r"dataset\['conversations'\] must be a whole number of at least 1, got "
_NOT_A_POOL_NAME = r"dataset\['collection_pool'\] must be a text that is not empty, got "
_NOT_A_PATH = r"dataset\['path'\] must be a text that is not empty, got "
_NOT_AN_ADDRESS = r"dataset\['url'\] must be None or a text that is not empty, got "
_NOT_A_FOLDER = r"dataset\['cache_dir'\] must be None or a text that is not empty, got "
_NOT_A_BOOL = r"dataset\['downloaded'\] must be a bool, got "

# name -> (what is given as the record of the dataset, the message of the refusal)
BAD_DATASET_RECORDS = {
    "a-path": (FAKE_DATASET["path"], r"dataset must be a dict, got str$"),
    "path-missing": (
        {key: value for key, value in FAKE_DATASET.items() if key != "path"},
        r"dataset must have the keys .*, it has no \['path'\]$",
    ),
    # The content module writes seven keys, and the result takes the record as it is.
    "an-eighth-key": (
        {**FAKE_DATASET, "cache_dir": None, "FAKE_key": 1},
        r"dataset may have the keys .*'cache_dir'\) only, it has \['FAKE_key'\]$",
    ),
    "path-empty": ({**FAKE_DATASET, "path": ""}, _NOT_A_PATH + "''$"),
    "path-no-text": ({**FAKE_DATASET, "path": None}, _NOT_A_PATH + "None$"),
    "sha256-one-digit-short": (
        {**FAKE_DATASET, "sha256": "0123456789abcdef" * 3 + "0123456789abcde"},
        _NOT_A_SHA256 + r"'(0123456789abcdef){3}0123456789abcde'$",
    ),
    "sha256-upper-case": ({**FAKE_DATASET, "sha256": "0123456789ABCDEF" * 4}, _NOT_A_SHA256),
    "sha256-no-text": ({**FAKE_DATASET, "sha256": None}, _NOT_A_SHA256 + "None$"),
    "conversations-zero": ({**FAKE_DATASET, "conversations": 0}, _NOT_A_COUNT + "0$"),
    "conversations-a-bool": ({**FAKE_DATASET, "conversations": True}, _NOT_A_COUNT + "True$"),
    "conversations-a-text": ({**FAKE_DATASET, "conversations": "67"}, _NOT_A_COUNT + "'67'$"),
    "collection-pool-empty": ({**FAKE_DATASET, "collection_pool": ""}, _NOT_A_POOL_NAME + "''$"),
    "collection-pool-no-text": ({**FAKE_DATASET, "collection_pool": None}, _NOT_A_POOL_NAME + "None$"),
    # The three other keys: an address and a folder are None or a text, and whether the file was fetched is
    # a bool and no value that only counts as one.
    "url-empty": ({**FAKE_DATASET, "url": ""}, _NOT_AN_ADDRESS + "''$"),
    "url-no-text": ({**FAKE_DATASET, "url": 5}, _NOT_AN_ADDRESS + "5$"),
    "cache-dir-empty": ({**FAKE_DATASET, "cache_dir": ""}, _NOT_A_FOLDER + "''$"),
    "cache-dir-no-text": ({**FAKE_DATASET, "cache_dir": 5}, _NOT_A_FOLDER + "5$"),
    "downloaded-a-text": ({**FAKE_DATASET, "downloaded": "yes"}, _NOT_A_BOOL + "'yes'$"),
    "downloaded-a-number": ({**FAKE_DATASET, "downloaded": 0}, _NOT_A_BOOL + "0$"),
    "downloaded-none": ({**FAKE_DATASET, "downloaded": None}, _NOT_A_BOOL + "None$"),
}


@pytest.mark.parametrize("name", sorted(BAD_DATASET_RECORDS))
def test_a_bad_dataset_record_is_refused_before_the_run_starts(tmp_path, name):
    record, message = BAD_DATASET_RECORDS[name]
    fake = _start_text(tmp_path, execute=False)
    low, high = fake.tokens
    with pytest.raises(TypeError, match=f"^{message}"):
        fake.run.execute(fake.engine, token_low=low, token_high=high, text_pool=fake.text_pool, dataset=record)
    assert (fake.run.status, fake.engine.calls) == (None, [])


def test_a_dataset_record_with_the_seven_keys_of_the_content_module_is_written_as_it_is(tmp_path):
    record = {**FAKE_DATASET, "cache_dir": "/fake/cache/fpm_datasets"}
    fake = _start_text(tmp_path, dataset=record)
    assert fake.run.status == "complete"
    assert fake.payload()["protocol"]["content"]["dataset"] == record


# FAKE: an address that resolves nowhere and a folder that does not exist.
_FAKE_DATASET_ADDRESS = "https://datasets.fake.invalid/FAKE/FAKE_conversations.json"
_FAKE_DATASET_FOLDER = "/fake/cache/fpm_datasets"
# The three other keys in the forms the content module writes them for a local file, for a file an earlier run
# left in the cache folder and for a file this run fetched (selfbench_content.py ``resolve_dataset``), and a
# record without the three.
GOOD_DATASET_RECORDS = {
    "a-local-file": {**FAKE_DATASET, "url": None, "downloaded": False, "cache_dir": None},
    "a-cached-file": {
        **FAKE_DATASET,
        "url": _FAKE_DATASET_ADDRESS,
        "downloaded": False,
        "cache_dir": _FAKE_DATASET_FOLDER,
    },
    "a-fetched-file": {
        **FAKE_DATASET,
        "url": _FAKE_DATASET_ADDRESS,
        "downloaded": True,
        "cache_dir": _FAKE_DATASET_FOLDER,
    },
    "the-four-keys-alone": {key: FAKE_DATASET[key] for key in ("path", "sha256", "collection_pool", "conversations")},
}


@pytest.mark.parametrize("name", sorted(GOOD_DATASET_RECORDS))
def test_a_dataset_record_in_a_form_the_content_module_writes_is_taken(tmp_path, name):
    record = GOOD_DATASET_RECORDS[name]
    fake = _start_text(tmp_path, dataset=record)
    assert fake.run.status == "complete"
    assert fake.payload()["protocol"]["content"]["dataset"] == record


# ---------------------------------------------------------------------------------------------------------------
# Attention-DP ranks: balanced calls, every check per rank, the ranks held against each other
# ---------------------------------------------------------------------------------------------------------------

# Under FAKE DP attention the second FAKE process is the leader of rank 1.
RANK_1_LOG = "sched-4101.jsonl"
_PLACEMENT = "sglang:dp_rank_placement_mismatch"
_STEP = "sglang:dp_ranks_out_of_step"
_STEPS_DIFFER = _STEP + ": batch 1 of {of} (EXTEND) ran in the steps [{step}, {step1}], one forward_iter per rank"
_TOKENS_DIFFER = (
    _STEP + ": batch 1 of {of} (EXTEND) in step {step} has the global_num_tokens {tokens}, one list per rank; "
    "expected {expected}, the validated batch counts, as plain integers on every rank"
)
# A decode run in which the log of a rank holds a decode step that ran as an extend batch.
_DECODE_AS_EXTEND = (
    _STEP + ": rank {rank}: the batches of the run are {found}; the EXTEND batch(es) with seq {seqs} hold only "
    "requests that an earlier batch of the run had extended, which is how SGLang runs a decode step of a rank "
    "while another rank extends"
)


def _lines_of_call(fake: _FakeRun, rank: int, call: _FakeCall) -> list[dict]:
    """The batch lines of a rank's FAKE leader log that hold a request of that rank of a call, in log order."""
    wanted = set(call.rids[rank :: fake.dp_size])
    return [line for line in fake.rank_lines(rank) if wanted & set(line["rids"])]


def _assert_decode_steps_as_extend(lines: list[dict], rank: int, prompts: list[list[int]]) -> None:
    """``lines`` are the first decode steps of one rank of a call, which hold the requests of ``prompts``. The
    FAKE engine must have written each as SGLang writes a decode batch it has turned into an extend batch."""
    assert lines
    for step, line in enumerate(lines):
        assert (line["mode"], line["extend_lens"], line["extend_num_tokens"]) == (
            "EXTEND",
            [1] * len(prompts),
            len(prompts),
        )
        # Every request reads its prompt and the output tokens of the decode steps before this one.
        assert line["prefix_lens"] == [len(prompt) + step for prompt in prompts]
        # The count of the rank in the step is still the one of a decode batch: its requests.
        assert line["global_num_tokens"][rank] == len(prompts)


def _rank_rid(benchmark_id: int, stage: str, attempt: int, rank: int, slot: int) -> str:
    return f"sglb-{FAKE_RUN_TAG}-p{benchmark_id}-{stage}{attempt}-r{rank}-s{slot}-e"


def _line_of(fake: _FakeRun, rank: int, rid: str) -> dict:
    """The first batch line of a rank's FAKE leader log that holds a request."""
    return next(line for line in fake.rank_lines(rank) if rid in line["rids"])


def _assert_not_staged_again(fake: _FakeRun) -> None:
    assert _native(fake.run.payloads()[0])["restaged_points"] == []
    assert {parts["attempt"] for parts in fake.sent() if parts["benchmark_id"]} == {0}


@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("mode", ["prefill", "decode", "agg"])
def test_a_complete_run_with_two_ranks_passes_the_validator_and_the_gate(tmp_path, mode, page_size):
    # A cell with several ranks is a cell of a model with expert layers, whose prompts are dataset text; the
    # run with one rank it is held against is a text run on the same FAKE pool.
    fake = _start(tmp_path / "two", mode, page_size, dp_size=2)
    single = _start_text(tmp_path / "one", mode, page_size)

    built = fake.built
    # The grid is a grid of per-rank points: the one a run without DP attention plans from the same limits.
    assert built.points == single.built.points and len(built.points) >= 8
    on_disk = _assert_ranks_accepted(fake)

    # The native block says how the stages were sent. Its other keys are those of a run with one rank.
    native, one_rank = _native(on_disk[0]), _native(single.payload())
    assert native["staging"] == "balanced_batch_call" and one_rank["staging"] == "one_batch_call"
    assert (native["scheduler_processes"], native["recorder_format"]) == (2, 3)
    assert set(native) == set(one_rank)
    assert (native["limits"], native["self_test"]) == (fake.limits.as_dict(), list(driver.SELF_TEST_CHECKS))
    assert native["restaged_points"] == []
    # The first-token need is the need of one rank, and the plan issued it once for each of the two.
    assert native["first_token_need"] == one_rank["first_token_need"]
    issued, issued_by_one = native["content"]["issued"], one_rank["content"]["issued"]
    assert issued == {key: 2 * value for key, value in issued_by_one.items()}
    # The layout is the one of the request, a rank's limits are those of the run with one rank, and the result
    # names how the ranks were released together and the variable that was declared for it.
    assert on_disk[0]["engine"]["layout"] == {
        **{"tp": 1, "pp": 1, "dp": 2, "cp": 1, "moe_tp": 1, "moe_ep": 2},
        **{"dp_size": 2, "dp_rank": 0},
    }
    assert on_disk[0]["engine"]["limits"] == single.payload()["engine"]["limits"]
    assert on_disk[0]["protocol"]["ranks"] == {"alignment": "engine_blocker"}
    assert single.payload()["protocol"]["ranks"] == {"alignment": None}
    assert "engine_blocker" in contract.RANK_ALIGNMENTS
    assert on_disk[0]["environment"] == {
        "retired_set": [],
        "engine": {"SGLANG_ENABLE_COLOCATED_BATCH_GEN": {"value": "1"}},
        "declared": {"SGLANG_ENABLE_COLOCATED_BATCH_GEN": "1"},
    }

    # Every call is balanced: twice the requests of the same call of a run with one rank, slot by slot and rank
    # inside, and each request ran on the rank its id names.
    assert [call.key for call in fake.engine.calls] == [call.key for call in single.engine.calls]
    for call, one in zip(fake.engine.calls, single.engine.calls, strict=True):
        benchmark_id, stage, attempt = call.key
        slots = len(one.rids)
        assert call.rids == [
            _rank_rid(benchmark_id, stage, attempt, rank, slot) for slot in range(slots) for rank in range(2)
        ]
        assert call.ranks == [0, 1] * slots
        assert (call.max_new_tokens, call.extra) == (one.max_new_tokens, ((), {}))
        # Rank 0 is sent what the run with one rank sends: content depends on the seed, the rank and the slot.
        assert (call.prompts[0::2], call.rids[0::2]) == (one.prompts, one.rids)
        # Rank 1 is sent prompts of the same lengths and of its own content. A prompt of one token of text can
        # be the same on both ranks: the FAKE conversations begin with the same ids.
        assert [len(prompt) for prompt in call.prompts[1::2]] == [len(prompt) for prompt in one.prompts]
        pairs = zip(call.prompts[0::2], call.prompts[1::2], strict=True)
        assert all(own != other for own, other in pairs if len(own) > 1)
        # Both ranks ran the batches of the call in the same shape.
        assert call.rank_modes == [one.modes, one.modes]


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_a_complete_run_with_three_ranks_passes_the_validator_and_the_gate(tmp_path, mode):
    fake = _start(tmp_path, mode, dp_size=3)

    on_disk = _assert_ranks_accepted(fake)
    assert [Path(path).name for path in fake.rank_paths()] == [
        "benchmark.json",
        "benchmark_dp1.json",
        "benchmark_dp2.json",
    ]
    layouts = [payload["engine"]["layout"] for payload in on_disk]
    assert [(layout["dp"], layout["dp_size"], layout["dp_rank"]) for layout in layouts] == [
        (3, 3, rank) for rank in range(3)
    ]
    assert all(call.ranks == [0, 1, 2] * (len(call.rids) // 3) for call in fake.engine.calls)
    # The warm-up is one prompt of 256 tokens on every rank, and the self-test a pair on every rank.
    free = [call for call in fake.engine.calls if call.key[0] == 0]
    assert [len(call.prompts) for call in free] == [6, 6, 6, 6, 6, 6, 3]
    assert [len(prompt) for prompt in free[FREE_WARMUP].prompts] == [256, 256, 256]


@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_a_text_run_with_two_ranks_passes_the_validator_and_the_gate(tmp_path, mode, page_size):
    fake = _start_text(tmp_path, mode, page_size, dp_size=2)

    on_disk = _assert_ranks_accepted(fake)
    native = _native(on_disk[0])
    assert (native["staging"], native["restaged_points"]) == ("balanced_batch_call", [])
    # Every rank file names the source and the dataset in its protocol block, and the merged file with them.
    assert [payload["protocol"]["content"]["source"] for payload in on_disk] == ["dataset_text"] * 2
    assert [payload["protocol"]["content"]["dataset"] for payload in on_disk] == [FAKE_DATASET] * 2
    merged = json.loads((fake.pod / "benchmark_merged.json").read_text(encoding="utf-8"))
    assert merged["protocol"] == on_disk[0]["protocol"]
    # A prompt that is one slot prefix or one free prompt is text after its first token, on both ranks, and a
    # rank's prompts are its own.
    free = [call for call in fake.engine.calls if call.key[0] == 0]
    whole = [free[number] for number in (FREE_BATCH_SHAPE, FREE_UNALIGNED_SEED, FREE_SEVEN_TOKEN_RUN, FREE_WARMUP)]
    whole += [call for call in fake.engine.calls if call.key[1] in ("seed", "run")]
    assert len(whole) > 8
    for call in whole:
        assert all(_is_fake_text(prompt[1:]) for prompt in call.prompts)
    for call in fake.engine.calls:
        pairs = zip(call.prompts[0::2], call.prompts[1::2], strict=True)
        # A prompt of one token of text can be the same on both ranks: the FAKE conversations begin with the
        # same ids, and each rank has a cache of its own.
        assert all(own != other for own, other in pairs if len(own) > 1)


# -- placement


@pytest.mark.parametrize(
    ("mode", "measured", "fault", "found"),
    [
        ("prefill", True, "misplaced", "dp_rank 1"),
        ("decode", True, "misplaced", "dp_rank 1"),
        ("decode", False, "misplaced", "dp_rank 1"),
        ("prefill", True, "no_dp_rank", "no dp_rank"),
        ("prefill", True, "dp_rank_none", "no dp_rank"),
        # Only an int is a rank: the engine object hands over an int or None.
        ("prefill", True, "dp_rank_true", "dp_rank True"),
    ],
)
def test_a_request_that_did_not_run_on_its_planned_rank_fails_the_point(tmp_path, mode, fault, found, measured):
    victim = _victim(_plan_only(tmp_path, mode, dp_size=2))
    stage = "seed" if not measured else "meas" if mode == "prefill" else "run"
    fake = _start(tmp_path, mode, dp_size=2, faults={(victim.benchmark_id, stage, 0): fault})

    rid = _rank_rid(victim.benchmark_id, stage, 0, 0, 0)
    _assert_point_failed(
        fake, victim, f"{_PLACEMENT}: {rid}: the engine reports {found}, the request was planned for rank 0"
    )
    # Placement is looked at on every call, the seed included, and a point that was placed wrongly is not
    # staged again.
    _assert_not_staged_again(fake)
    assert fake.calls_of(victim.benchmark_id)[-1].key[1] == stage


# -- the same step on every rank


@pytest.mark.parametrize("stage", ["meas", "warm"])
def test_a_rank_that_runs_a_prefill_shot_one_step_late_fails_the_point(tmp_path, stage):
    victim = _victim(_plan_only(tmp_path, "prefill", dp_size=2))
    fake = _start(tmp_path, "prefill", dp_size=2, faults={(victim.benchmark_id, stage, 0): "late@1"})

    # Each rank's own log looks right: its one batch holds exactly its requests. Rank 1 idled in the step in
    # which rank 0 ran its batch, and rank 0 in the step of rank 1.
    (call,) = fake.calls_of(victim.benchmark_id, stage)
    assert call.rank_modes == [["EXTEND"], ["IDLE", "EXTEND"]]
    first = _line_of(fake, 0, call.rids[0])
    late = _line_of(fake, 1, call.rids[1])
    assert (first["mode"], late["mode"]) == ("EXTEND", "EXTEND")
    assert late["forward_iter"] == first["forward_iter"] + 1
    assert sorted(first["rids"]) == sorted(call.rids[0::2]) and sorted(late["rids"]) == sorted(call.rids[1::2])
    reason = _STEPS_DIFFER.format(of=1, step=first["forward_iter"], step1=late["forward_iter"])
    _assert_point_failed(fake, victim, reason)
    _assert_not_staged_again(fake)


def test_a_rank_that_runs_a_decode_run_one_step_late_fails_the_point_at_once(tmp_path):
    victim = _victim(_plan_only(tmp_path, "decode", dp_size=2))
    fake = _start(tmp_path, "decode", dp_size=2, faults={(victim.benchmark_id, "run", 0): "late@1"})

    # Rank 1 idled in the first step and extended in the second, in which rank 0 ran its first decode step.
    # The FAKE engine wrote that step of rank 0 as SGLang does: as an extend batch of one token per request.
    # So the log of rank 0 holds two EXTEND and five DECODE lines for the run.
    (run,) = fake.calls_of(victim.benchmark_id, "run")
    assert run.rank_modes == [["EXTEND", "EXTEND"] + ["DECODE"] * 5, ["IDLE", "EXTEND"] + ["DECODE"] * 6]
    on_time, late = _lines_of_call(fake, 0, run), _lines_of_call(fake, 1, run)
    assert (len(on_time), len(late)) == (7, 7)
    assert late[0]["forward_iter"] == on_time[1]["forward_iter"] == on_time[0]["forward_iter"] + 1
    _assert_decode_steps_as_extend(on_time[1:2], 0, run.prompts[0::2])
    # The line holds exactly the requests of rank 0, each of them for the second time in an extend batch.
    assert sorted(on_time[1]["rids"]) == sorted(on_time[0]["rids"]) == sorted(run.rids[0::2])
    reason = _DECODE_AS_EXTEND.format(rank=0, found="2 EXTEND, 5 DECODE", seqs=[on_time[1]["seq"]])
    _assert_point_failed(fake, victim, reason)
    _assert_not_staged_again(fake)
    # The run failed when its batches were looked at: the driver did not wait for a sixth DECODE line of rank 0
    # until the log wait ran out.
    assert fake.clock.sleeps == 0


def test_a_rank_that_runs_a_decode_run_one_step_late_on_an_engine_that_keeps_its_decode_batches(tmp_path):
    # FAKE: the prefill graphs cannot replay the step, so the decode step of rank 0 beside the extend batch of
    # rank 1 stays a decode batch, as SGLang leaves it then.
    victim = _victim(_plan_only(tmp_path, "decode", dp_size=2))
    faults = {(victim.benchmark_id, "run", 0): "late@1"}
    fake = _start(tmp_path, "decode", dp_size=2, faults=faults, prefill_graphs_replay=False)

    # Each rank's own log looks right: one extend batch and six decode batches with exactly its requests.
    # Rank 1 ran each of them one step after rank 0.
    (run,) = fake.calls_of(victim.benchmark_id, "run")
    assert run.rank_modes == [["EXTEND"] + ["DECODE"] * 6, ["IDLE", "EXTEND"] + ["DECODE"] * 6]
    first, late = _lines_of_call(fake, 0, run)[0], _lines_of_call(fake, 1, run)[0]
    assert late["forward_iter"] == first["forward_iter"] + 1
    reason = _STEPS_DIFFER.format(of=7, step=first["forward_iter"], step1=late["forward_iter"])
    _assert_point_failed(fake, victim, reason)
    _assert_not_staged_again(fake)
    assert fake.clock.sleeps == 0


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_a_seed_is_not_held_to_one_step_on_all_ranks(tmp_path, mode):
    # Nothing of a seed is kept: it only has to complete on its rank, in whatever steps.
    victim = _victim(_plan_only(tmp_path, mode, dp_size=2))
    fake = _start(tmp_path, mode, dp_size=2, faults={(victim.benchmark_id, "seed", 0): "late@1"})

    (seed,) = fake.calls_of(victim.benchmark_id, "seed")
    assert seed.rank_modes[1][0] == "IDLE"
    _assert_ranks_accepted(fake)


@pytest.mark.parametrize(
    ("fault", "tokens"),
    [
        # The lists of the two ranks differ.
        ("unequal_tokens@1", "[[8, 8], [8, 9]]"),
        # Both ranks hold the same list, and it says that rank 1 ran another number of tokens than rank 0.
        ("uneven_tokens@1", "[[8, 9], [8, 9]]"),
        # A rank whose batch holds no counts.
        ("no_global_tokens@0", "[null, [8, 8]]"),
        # Every rank holds the same list, and it has one entry where the run has two ranks: the lists are
        # equal and their entries are, so only their length tells.
        ("own_tokens_only", "[[8], [8]]"),
        # The ranks agree and the vector is balanced, but neither rank computed nine tokens.
        ("wrong_tokens", "[[9, 9], [9, 9]]"),
        # Float counts compare equal to integers, including in a follower's vector.
        ("float_tokens@0", "[[8.0, 8.0], [8, 8]]"),
        ("float_tokens@1", "[[8, 8], [8.0, 8.0]]"),
    ],
)
def test_token_counts_that_do_not_show_the_same_step_on_every_rank_fail_the_point(tmp_path, fault, tokens):
    victim = _victim(_plan_only(tmp_path, "prefill", dp_size=2))
    assert (victim.batch_size, victim.new_tokens) == (2, 4)  # eight computed tokens on each rank
    fake = _start(tmp_path, "prefill", dp_size=2, faults={(victim.benchmark_id, "meas", 0): fault})

    # The step number is the same on both ranks; only the token counts tell.
    rid = _rank_rid(victim.benchmark_id, "meas", 0, 0, 0)
    step = _line_of(fake, 0, rid)["forward_iter"]
    assert _line_of(fake, 1, _rank_rid(victim.benchmark_id, "meas", 0, 1, 0))["forward_iter"] == step
    _assert_point_failed(fake, victim, _TOKENS_DIFFER.format(of=1, step=step, tokens=tokens, expected="[8, 8]"))
    _assert_not_staged_again(fake)


@pytest.mark.parametrize("fault", ["wrong_decode_tokens", "float_decode_tokens@0", "float_decode_tokens@1"])
def test_decode_token_vectors_must_match_the_validated_request_counts(tmp_path, fault):
    victim = _victim(_plan_only(tmp_path, "decode", dp_size=2))
    fake = _start(tmp_path, "decode", dp_size=2, faults={(victim.benchmark_id, "run", 0): fault})
    assert fake.run.status == "failed"
    assert fake.run.reason.startswith(
        f"benchmark_id={victim.benchmark_id}: benchmark point failed: {_STEP}: batch 2 of 7 (DECODE)"
    )
    assert f"expected {[victim.batch_size] * 2}, the validated batch counts" in fake.run.reason
    # ID zero is the self-test and warm-up. No point after the failing one was sent.
    assert fake.sent_benchmark_ids() == set(range(victim.benchmark_id + 1))
    _assert_rejected(fake, "failed")
    _assert_not_staged_again(fake)


def test_a_rank_that_splits_the_extend_of_a_decode_run_fails_the_point(tmp_path):
    # The sequence of rank 1 is one a decode run may have: two extend batches and six decode batches with
    # exactly its requests. It took one extend batch more than rank 0.
    victim = _victim(_plan_only(tmp_path, "decode", dp_size=2))
    # FAKE: an engine whose prefill graphs cannot replay the step. Rank 0 then keeps its decode batches, and
    # each rank's own sequence is one a decode run may have. The ranks are held against each other.
    kept = _start(
        tmp_path / "kept",
        "decode",
        dp_size=2,
        faults={(victim.benchmark_id, "run", 0): "split_extend@1"},
        prefill_graphs_replay=False,
    )
    (run,) = kept.calls_of(victim.benchmark_id, "run")
    assert run.rank_modes == [["EXTEND"] + ["DECODE"] * 6, ["EXTEND", "EXTEND"] + ["DECODE"] * 6]
    _assert_point_failed(kept, victim, f"{_STEP}: the ranks ran the call as [7, 8] batches, one number per rank")
    _assert_not_staged_again(kept)


def test_a_decode_step_that_ran_as_an_extend_batch_is_never_kept_as_a_batch_of_the_point(tmp_path):
    victim = _victim(_plan_only(tmp_path, "decode", dp_size=2))
    fake = _start(tmp_path, "decode", dp_size=2, faults={(victim.benchmark_id, "run", 0): "decode_as_extend@0"})

    # FAKE: the first decode step of rank 0 ran as an extend batch, and so did that of rank 1, which the FAKE
    # engine turned into one because rank 0 extended in the step. The ranks are then in step with each other:
    # line for line the same mode, the same step number and the same token counts.
    (run,) = fake.calls_of(victim.benchmark_id, "run")
    assert run.rank_modes == [["EXTEND", "EXTEND"] + ["DECODE"] * 5] * 2
    lines = [_lines_of_call(fake, rank, run) for rank in range(2)]
    for own, other in zip(*lines, strict=True):
        assert (own["mode"], own["forward_iter"], own["global_num_tokens"]) == (
            other["mode"],
            other["forward_iter"],
            other["global_num_tokens"],
        )
        assert len(set(own["global_num_tokens"])) == 1
    for rank in range(2):
        _assert_decode_steps_as_extend(lines[rank][1:2], rank, run.prompts[rank::2])
    # At page size 1 a request of the run computes one token in its extend batch, as it does in such a line, so
    # the token counts of the line are those of a planned extend batch. The run still fails: it has five
    # lines of mode DECODE.
    assert grid.expected_extend_tokens(grid.DECODE, 0, victim.cached_tokens, 1) == 1
    reason = _DECODE_AS_EXTEND.format(rank=0, found="2 EXTEND, 5 DECODE", seqs=[lines[0][1]["seq"]])
    _assert_point_failed(fake, victim, reason)
    _assert_not_staged_again(fake)
    assert fake.clock.sleeps == 0


def test_a_step_number_that_is_not_a_count_is_a_recorder_fault(tmp_path):
    victim = _victim(_plan_only(tmp_path, "prefill", dp_size=2))
    fake = _start(tmp_path, "prefill", dp_size=2, faults={(victim.benchmark_id, "meas", 0): "no_forward_iter@1"})

    seq = _line_of(fake, 1, _rank_rid(victim.benchmark_id, "meas", 0, 1, 0))["seq"]
    _assert_point_failed(fake, victim, f"sglang:recorder_fault: {RANK_1_LOG}: batch seq {seq} has forward_iter=None")


@pytest.mark.parametrize("rank", [0, 1])
def test_an_idle_batch_inside_the_decode_run_of_a_rank_fails_the_point(tmp_path, rank):
    victim = _victim(_plan_only(tmp_path, "decode", dp_size=2))
    fake = _start(tmp_path, "decode", dp_size=2, faults={(victim.benchmark_id, "run", 0): f"idle_between@{rank}"})

    (run,) = fake.calls_of(victim.benchmark_id, "run")
    assert run.rank_modes[rank] == ["EXTEND", "DECODE", "DECODE", "IDLE", "DECODE", "DECODE", "DECODE", "DECODE"]
    seqs = [line["seq"] for line in fake.rank_lines(rank) if run.rids[rank] in line["rids"]]
    assert len(seqs) == 7 and seqs[-1] - seqs[0] == 7  # the idle line took one number between them
    _assert_point_failed(
        fake,
        victim,
        f"measured_decode_context_mismatch: rank {rank}: an IDLE batch without requests lies between the batches "
        f"of the run (seq {seqs})",
    )
    _assert_not_staged_again(fake)


# -- every check on every rank


# (mode, stage, FAKE fault, the reason a run with one rank gives for it, the rank the fault is on)
RANK_FAULTS = [
    ("prefill", "meas", "split_extend", _SPLIT, 1),
    ("prefill", "warm", "split_extend", _SPLIT, 1),
    ("prefill", "meas", "foreign_id", _FOREIGN_IN_EXTEND, 0),
    ("prefill", "meas", "wrong_extend_tokens", _TOKENS_REPORTED, 1),
    ("prefill", "meas", "wrong_extend_lens", _TOKENS_COUNTED, 1),
    ("decode", "run", "foreign_id", _CONTEXT + ": extend batch seq {seq} holds a foreign request", 1),
    ("decode", "run", "seven_decode", _SEQUENCE.replace("{found}", "1 EXTEND, 7 DECODE"), 1),
    ("decode", "run", "decode_missing_id", _DECODE_IDS.replace("{held}", "{b0}"), 1),
]


@pytest.mark.parametrize(
    ("mode", "stage", "fault", "reason", "rank"),
    RANK_FAULTS,
    ids=lambda value: str(value) if not isinstance(value, str) or " " not in value else None,
)
def test_a_check_that_fails_on_one_rank_fails_the_point_and_names_the_rank(tmp_path, mode, stage, fault, reason, rank):
    victim = _victim(_plan_only(tmp_path, mode, dp_size=2))
    fake = _start(tmp_path, mode, dp_size=2, faults={(victim.benchmark_id, stage, 0): f"{fault}@{rank}"})

    # The reason is the one a run with one rank gives, with the rank in front of its detail and the numbers of
    # that rank's log.
    (call,) = fake.calls_of(victim.benchmark_id, stage)
    mine = [line for line in fake.rank_lines(rank) if set(line["rids"]) & set(call.rids[rank::2])]
    seq = mine[0]["seq"]
    batch = victim.batch_size
    code, _, detail = reason.partition(": ")
    detail = detail.format(
        seq=seq,
        seq4=seq + 4,
        b=batch,
        b0=batch - 1,
        b1=batch + 1,
        bn=batch * victim.new_tokens,
        bn1=batch * victim.new_tokens + 1,
    )
    _assert_point_failed(fake, victim, f"{code}: rank {rank}: {detail}")
    _assert_not_staged_again(fake)


@pytest.mark.parametrize(
    ("mode", "stage", "fault", "reason"),
    [
        ("prefill", "meas", "copy_done_false", "batch seq {seq} was stamped without a copy event (copy_done=False)"),
        (
            "prefill",
            "meas",
            "no_lens",
            "extend batch seq {seq} has no usable prefix_lens, extend_lens and extend_num_tokens",
        ),
        (
            "decode",
            "run",
            "decode_copy_done_false",
            "batch seq {seq4} was stamped without a copy event (copy_done=False)",
        ),
        ("decode", "run", "fault_line", "process_batch_result: FAKE recorder fault"),
    ],
)
def test_a_recorder_fault_on_rank_1_names_the_log_of_rank_1(tmp_path, mode, stage, fault, reason):
    victim = _victim(_plan_only(tmp_path, mode, dp_size=2))
    fake = _start(tmp_path, mode, dp_size=2, faults={(victim.benchmark_id, stage, 0): f"{fault}@1"})

    seq = _line_of(fake, 1, _rank_rid(victim.benchmark_id, stage, 0, 1, 0))["seq"]
    _assert_point_failed(fake, victim, f"sglang:recorder_fault: {RANK_1_LOG}: " + reason.format(seq=seq, seq4=seq + 4))


@pytest.mark.parametrize(
    ("mode", "stage", "reason"),
    [("decode", "run", "measured_decode_context_mismatch"), ("prefill", "meas", "measured_prefill_tokens_mismatch")],
)
def test_a_late_batch_on_rank_1_fails_the_run_and_names_the_rank(tmp_path, mode, stage, reason):
    victim = _victim(_plan_only(tmp_path, mode, dp_size=2))
    fake = _start(tmp_path, mode, dp_size=2, faults={(victim.benchmark_id, stage, 0): "late_decode@1"})

    assert fake.run.status == "failed"
    assert f"{reason}: rank 1: a DECODE batch (seq " in fake.run.reason
    assert fake.run.reason.endswith(") holds requests of a call that had already been checked")
    _assert_rejected(fake, "failed")


# -- a wrong cached count on one rank


@pytest.mark.parametrize("ranks", [(1,), (0,), None], ids=["rank-1", "rank-0", "both-ranks"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_a_cache_miss_on_one_rank_stages_the_point_again_on_all_ranks(tmp_path, mode, ranks):
    victim = _victim(_plan_only(tmp_path, mode, dp_size=2))
    fake = _start(tmp_path, mode, dp_size=2, evictions={victim.benchmark_id: 1}, eviction_ranks=ranks)

    # Every stage of the point was sent twice, each time to both ranks, the seed included.
    stages = ["seed", "warm", "meas"] if mode == "prefill" else ["seed", "run"]
    calls = fake.calls_of(victim.benchmark_id)
    assert [call.key for call in calls] == [
        (victim.benchmark_id, stage, attempt) for attempt in (0, 1) for stage in stages
    ]
    assert all(call.ranks == [0, 1] * victim.batch_size for call in calls)
    assert {parts["benchmark_id"] for parts in fake.sent() if parts["attempt"] and parts["benchmark_id"]} == {
        victim.benchmark_id
    }
    on_disk = _assert_ranks_accepted(fake)
    assert _native(on_disk[0])["restaged_points"] == [victim.benchmark_id]


def _decode_point_above_the_chunk_budget(plan: _FakeRun) -> grid.Point:
    """A planned decode point whose prompts, once they are computed whole, do not fit one extend batch of a rank."""
    chunk = plan.limits.chunked_prefill_size
    return next(
        point
        for point in plan.built.points[2:]
        if point.batch_size >= 2 and point.batch_size * (point.cached_tokens - grid.DECODE_PROMPT_LEAD) > chunk
    )


def test_a_cache_miss_on_one_rank_in_a_decode_run_above_the_chunk_budget_is_staged_again(tmp_path):
    victim = _decode_point_above_the_chunk_budget(_plan_only(tmp_path, "decode", dp_size=2))
    fake = _start(tmp_path, "decode", dp_size=2, evictions={victim.benchmark_id: 1}, eviction_ranks=(1,))

    # First attempt. The rank that lost its cache computed its prompts again, in several extend batches. The
    # rank that hit its cache extended in the first step only and decoded from the second step on, beside the
    # further extend batches of the other rank. The FAKE engine wrote those decode steps as SGLang does, as
    # extend batches of one token per request, so the log of that rank holds fewer than six DECODE lines.
    first, second = fake.calls_of(victim.benchmark_id, "run")
    assert (first.key[2], second.key[2]) == (0, 1)

    # The driver saw the missed cache in the responses and staged the point again on both ranks, without
    # waiting for DECODE lines that were never written. The second attempt ran as planned and is kept.
    assert [call.key[1:] for call in fake.calls_of(victim.benchmark_id)] == [
        ("seed", 0),
        ("run", 0),
        ("seed", 1),
        ("run", 1),
    ]
    assert second.rank_modes == [["EXTEND"] + ["DECODE"] * 6] * 2
    assert fake.clock.sleeps == 0
    on_disk = _assert_ranks_accepted(fake)
    assert _native(on_disk[0])["restaged_points"] == [victim.benchmark_id]


# -- self-test


@pytest.mark.parametrize(
    ("call", "fault", "reason", "passed"),
    [
        (FREE_BATCH_SHAPE, "late@1", "batch_shape: " + _STEPS_DIFFER.format(of=1, step=1, step1=2), []),
        (
            FREE_BATCH_SHAPE,
            "uneven_tokens@1",
            "batch_shape: " + _TOKENS_DIFFER.format(of=1, step=1, tokens="[[32, 33], [32, 33]]", expected="[32, 32]"),
            [],
        ),
        (
            # The cache of rank 1 alone lost the seeded prefix.
            FREE_ALIGNED_SHOTS,
            "evict@1",
            "aligned_prefix: 2 of 4 request(s) report another cached count than the planned 16: "
            + _rank_rid(0, "free", 2, 1, 0)
            + " reports 0",
            ["batch_shape"],
        ),
        (
            # Rank 1 was released one step late. Rank 0 then ran its first decode step beside the extend batch
            # of rank 1, and the FAKE engine, as SGLang, wrote that step as an extend batch: line 7 of the log
            # of rank 0, after the five one-token calls and the extend batch of the run.
            FREE_SEVEN_TOKEN_RUN,
            "late@1",
            "seven_token_run: " + _DECODE_AS_EXTEND.format(rank=0, found="2 EXTEND, 5 DECODE", seqs=[7]),
            _ALL_BUT_LAST,
        ),
        (
            FREE_SEVEN_TOKEN_RUN,
            "misplaced",
            "seven_token_run: " + _PLACEMENT + ": " + _rank_rid(0, "free", 5, 0, 0) + ": the engine reports dp_rank 1, "
            "the request was planned for rank 0",
            _ALL_BUT_LAST,
        ),
    ],
    ids=lambda value: value if isinstance(value, str) and " " not in value else None,
)
def test_a_self_test_check_that_fails_on_one_rank_ends_the_run_before_the_sweep(tmp_path, call, fault, reason, passed):
    fake = _start(tmp_path, "prefill", dp_size=2, faults={(0, "free", call): fault})

    assert (fake.run.status, fake.run.reason) == ("failed", f"sglang:self_test_failed: {reason}")
    assert fake.sent_benchmark_ids() == {0}
    assert [made.key[2] for made in fake.engine.calls] == list(range(call + 1))
    on_disk = _assert_rejected(fake, "failed")
    assert _native(on_disk)["self_test"] == passed


# -- headers


def _edit_rank(path: str, value, *, rank: int):
    return _edit(path, value, process=rank)


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        # No leader for rank 1: its one scheduler process says it holds no request socket.
        (
            _edit_rank("leader", False, rank=1),
            "sglang:recorder_header_invalid: no leader header for attention-DP rank(s) [1], expected exactly one for "
            "each of [0, 1]: the leaders are ['sched-4100.jsonl']",
        ),
        # Two leaders for rank 0, and so none for rank 1.
        (
            _edit_rank("ranks.attn_dp_rank", 0, rank=1),
            "sglang:recorder_header_invalid: 2 leader headers for attention-DP rank 0, expected exactly one: "
            "['sched-4100.jsonl', 'sched-4101.jsonl']",
        ),
        (
            _edit_rank("ranks.attn_dp_rank", 2, rank=1),
            "sglang:recorder_header_invalid: sched-4101.jsonl: attn_dp_rank is 2, expected one of [0, 1]",
        ),
        # The layout a scheduler reports is not the one the run was set up for.
        (
            _edit("ranks.attn_dp_enabled", False),
            "rejected: " + _OTHER_LAYOUT.format(size="2", enabled="false", planned=2),
        ),
        # Without SGLang's input blocker the ranks would not be released together.
        (
            _edit("checks.input_blocker", False),
            "rejected: SGLANG_ENABLE_COLOCATED_BATCH_GEN must be set under DP attention (input_blocker=false); "
            "the launcher sets it before it builds the engine",
        ),
        (
            _edit_rank("checks.input_blocker", None, rank=1),
            "rejected: SGLANG_ENABLE_COLOCATED_BATCH_GEN must be set under DP attention (input_blocker=null); "
            "the launcher sets it before it builds the engine",
        ),
    ],
)
def test_a_header_that_does_not_fit_a_run_with_two_ranks_fails_the_run(tmp_path, edit, reason):
    fake = _start(tmp_path, dp_size=2, edit_header=edit)
    _assert_failed_before_the_grid(fake, reason)


def test_a_scheduler_process_without_a_request_socket_is_refused_under_dp_attention(tmp_path):
    # FAKE: a third scheduler process, the second TP rank inside attention-DP rank 1. Attention TP above 1
    # inside a rank is not supported.
    fake = _start(
        tmp_path, dp_size=2, expected_scheduler_processes=3, edit_header=_edit("ranks.tp_size", 3), execute=False
    )
    header = _fake_header(4102, 1, fake.limits, 3, dp_size=2, dp_rank=1)
    (fake.recorder_dir / "sched-4102.jsonl").write_text(json.dumps(header) + "\n", encoding="utf-8")
    fake.execute()

    _assert_failed_before_the_grid(
        fake,
        "rejected: attention TP above 1 inside an attention-DP rank is not supported: ['sched-4102.jsonl'] hold "
        "no request socket",
    )


# -- runs that do not complete


def test_a_run_with_two_ranks_that_is_cut_short_by_the_deadline_is_partial_in_every_rank_file(tmp_path):
    fake = _start(tmp_path, "decode", dp_size=2, faults={(3, "run", 0): "deadline"})

    assert (fake.run.status, fake.run.reason) == ("partial", "timeout")
    on_disk = _assert_rejected(fake, "partial")
    assert on_disk["coverage"]["completed_points"] == 3
    merged = json.loads((fake.pod / "benchmark_merged.json").read_text(encoding="utf-8"))
    assert (merged["status"], merged["stop_reason"]) == ("partial", "timeout")
    # The merged file holds the record of both ranks for every point that completed, and names both files.
    assert [[fpm["dp_rank"] for fpm in row["fpms"]] for row in merged["results"]] == [[0, 1]] * 3
    assert [entry["name"] for entry in merged["files"]] == ["benchmark.json", "benchmark_dp1.json"]


def test_a_failure_recorded_before_execute_is_written_for_every_rank(tmp_path):
    # The launcher records a refusal before the engine is built, when it knows the number of ranks from the
    # request alone.
    fake = _start(tmp_path, dp_size=2, execute=False)
    fake.run.record_failure("rejected", "FAKE refusal before the engine was built")

    on_disk = _assert_rejected(fake, "failed")
    assert on_disk["error"] == _error("rejected: FAKE refusal before the engine was built")
    # No engine was built, so neither file says anything about one.
    assert {"engine", "protocol", "grid"} & set(on_disk) == set()
    assert sorted(path.name for path in fake.pod.glob("benchmark*")) == ["benchmark.json", "benchmark_dp1.json"]


def test_a_stop_in_a_run_with_two_ranks_is_written_in_every_rank_file_with_the_rows_so_far(tmp_path):
    fake = _start(tmp_path, "decode", dp_size=2, faults={(3, "run", 0): "stop"})

    reason = "stopped: the run was told to stop; the engine said so after the run call of benchmark_id=3"
    assert (fake.run.status, fake.run.reason, fake.run.stop_reason) == ("failed", reason, "signal")
    _assert_rejected(fake, "failed")
    for rank, payload in enumerate(fake.run.payloads()):
        assert (payload["stop_reason"], payload["error"]) == ("signal", _error(reason))
        assert payload["coverage"]["completed_points"] == 2
        assert [row["fpms"][0]["dp_rank"] for row in payload["results"]] == [rank, rank]
        assert payload["checks"] == rules.fact_checks(fake.settings.request, payload["engine"])


# ---------------------------------------------------------------------------------------------------------------
# What the KV pool takes from the generated prefill block
# ---------------------------------------------------------------------------------------------------------------


def _pool_cut_entries(fake: _FakeRun) -> list[dict]:
    """The entries of ``grid.excluded[]`` of a run's result that say what the KV pool took."""
    return [entry for entry in fake.payload()["grid"]["excluded"] if entry["detail"] == "kv_pool_cut"]


def test_a_run_tells_what_the_kv_pool_takes_from_a_generated_prefill_block_and_nothing_otherwise(tmp_path):
    assert rules.DETAIL_POOL_CUT == "kv_pool_cut"
    for mode in ("prefill", "agg"):
        fake = _start(tmp_path / mode, mode, caps=grid.SampleCaps())
        assert fake.run.status == "complete"
        cut = grid.prefill_pool_cut(fake.limits, grid.SampleCaps())
        assert cut is not None and fake.run.prefill_pool_cut() == cut
        # The numbers of the record are in the grid block of the result.
        assert cut.dropped_pairs + cut.shortened_pairs > 0
        assert _pool_cut_entries(fake) == [
            {
                "phase": "prefill",
                "reason": "above_engine_limit",
                "detail": "kv_pool_cut",
                "count": cut.dropped_pairs + cut.shortened_pairs,
                "bounds": json.loads(json.dumps(dataclasses.asdict(cut))),
            }
        ]
    # Before the grid exists.
    assert _plan_only(tmp_path, "prefill", caps=grid.SampleCaps()).run.prefill_pool_cut() is None
    # The same limits with caps that plan no batch above two.
    small = _start(tmp_path / "small", "prefill")
    assert small.run.status == "complete" and small.run.prefill_pool_cut() is None
    assert _pool_cut_entries(small) == []
    # The default caps with the smallest pool that holds the whole grid.
    roomy = _start(tmp_path / "roomy", "prefill", limits=_limits(1, max_total_num_tokens=1709), caps=grid.SampleCaps())
    assert roomy.run.status == "complete" and roomy.run.prefill_pool_cut() is None
    assert _pool_cut_entries(roomy) == []
    # A decode run: its block is not looked at.
    decode = _start(tmp_path / "decode", "decode", caps=grid.SampleCaps())
    assert decode.run.status == "complete" and decode.run.prefill_pool_cut() is None
    assert _pool_cut_entries(decode) == []
    # A run with a points manifest, on the limits and caps of the generated runs above.
    points = [{"batch_size": 4, "total_prefill_tokens": 16, "total_kv_read_tokens": 64}]
    manifest = json.dumps({"schema_version": 3, "prefill": points, "decode": []})
    listed = _start(tmp_path / "manifest", "prefill", manifest=manifest, caps=grid.SampleCaps())
    assert listed.run.status == "complete" and listed.built.source == "manifest"
    assert listed.run.prefill_pool_cut() is None
    assert listed.payload()["grid"]["excluded"] == []


def test_the_grid_hook_is_called_once_when_the_grid_is_planned_and_before_any_request(tmp_path):
    fake = _start(tmp_path, "prefill", caps=grid.SampleCaps(), execute=False)
    seen = []

    fake.execute(on_grid=lambda: seen.append((fake.run.prefill_pool_cut(), len(fake.engine.calls))))

    # The answer was there when the hook ran, and no request had been sent.
    cut = grid.prefill_pool_cut(fake.limits, grid.SampleCaps())
    assert cut is not None and seen == [(cut, 0)]
    assert fake.run.status == "complete" and len(fake.engine.calls) > 0

    # The hook is also called for a grid that misses a phase.
    missing = _start(tmp_path / "missing", "prefill", 16, limits=grid.Limits(16, 100, 32, 8, 512, 256), execute=False)
    seen = []
    missing.execute(on_grid=lambda: seen.append(missing.run.prefill_pool_cut()))
    assert missing.run.status == "failed" and len(seen) == 1 and seen[0].dropped_pairs == seen[0].pairs

    # A hook that raises fails the run as any exception of the run does, before any request.
    raising = _start(tmp_path / "raising", "prefill", execute=False)

    def hook() -> None:
        raise RuntimeError("FAKE hook failure")

    raising.execute(on_grid=hook)
    assert raising.run.reason == "internal_error: RuntimeError: FAKE hook failure"
    assert (raising.engine.calls, raising.run.exit_code) == ([], 70)


# ---------------------------------------------------------------------------------------------------------------
# The power window of a point
# ---------------------------------------------------------------------------------------------------------------


def _ask_for_power(document: dict) -> None:
    """Make the request of a FAKE run one that asks for a power window, as SGLang's capability table accepts it:
    without graphs, with the window length of the collector."""
    document["measurement"]["power_window_seconds"] = rules.POWER_WINDOW_SECONDS
    document["engine"]["graphs"] = {"policy": "disabled"}


def _power_header(index: int, header: dict) -> dict:
    """The header of a FAKE scheduler process of a run with a power window: no captured graph, overlap on."""
    return {
        **header,
        "format": driver.POWER_RECORD_FORMAT,
        "power_mode": True,
        "enable_overlap": True,
        "gpu_uuid": f"GPU-{index}",
        "prefill_graph_sizes": [],
        "decode_graph_sizes": [],
    }


def _power_limits() -> grid.Limits:
    return _limits(
        1,
        max_req_input_len=16384,
        max_total_num_tokens=131072,
        max_prefill_tokens=16384,
        chunked_prefill_size=16384,
        prefill_graph_sizes=(),
        decode_graph_sizes=(),
    )


def _start_with_power(tmp_path: Path, mode: str, points: list[dict], **options) -> _FakeRun:
    """``_start`` for a run that asks for a power window: two FAKE scheduler processes of one rank, the points
    of a points file, and no graph."""
    manifest = {"schema_version": 3, "prefill": [], "decode": [], mode: points}
    options.setdefault("edit_header", _power_header)
    return _start(
        tmp_path,
        mode,
        processes=2,
        limits=_power_limits(),
        manifest=grid.parse_points_manifest(json.dumps(manifest)),
        edit_request=_ask_for_power,
        prefill_graphs_replay=False,
        **options,
    )


SMALL_PREFILL = [{"batch_size": 2, "total_prefill_tokens": 64, "total_kv_read_tokens": 0}]
POWER_HEADER_FAULTS = {
    "format 3": ({"format": 3}, "sched-4100.jsonl: format 3, expected 4"),
    "no power mode": ({"power_mode": False}, "SGLang power requires eager mode with overlap on (sched-4100.jsonl)"),
    "no overlap": ({"enable_overlap": False}, "SGLang power requires eager mode with overlap on (sched-4100.jsonl)"),
    "a prefill graph": (
        {"prefill_graph_sizes": [64]},
        "SGLang power requires eager mode with overlap on (sched-4100.jsonl)",
    ),
    "a decode graph": (
        {"decode_graph_sizes": [1]},
        "SGLang power requires eager mode with overlap on (sched-4100.jsonl)",
    ),
}


@pytest.mark.parametrize("name", POWER_HEADER_FAULTS)
def test_a_run_with_a_power_window_requires_format_four_headers_without_graphs_and_with_overlap(tmp_path, name):
    entries, reason = POWER_HEADER_FAULTS[name]
    fake = _start_with_power(
        tmp_path, "prefill", SMALL_PREFILL, edit_header=lambda index, header: _power_header(index, header) | entries
    )

    _assert_failed_before_the_grid(fake, f"sglang:recorder_header_invalid: {reason}")


def test_a_run_with_a_power_window_reports_the_window_of_a_point_outside_the_two_as_unavailable(tmp_path):
    fake = _start_with_power(tmp_path, "prefill", SMALL_PREFILL)

    assert (fake.run.status, fake.run.reason) == ("complete", None)
    payload = fake.payload()
    (row,) = payload["results"]
    # The point keeps its latency, and its step record says why it has no power. No call was sent for it.
    assert row["fpms"][0]["wall_time"] == _expected_sample(fake.built.points[0])
    assert row["fpms"][0]["power"] == artifact.unavailable_power("unsupported_power_point")
    assert not [call for call in fake.engine.calls if call.key[1].startswith("power")]
    assert _native(payload)["recorder_format"] == driver.POWER_RECORD_FORMAT == 4


@pytest.mark.parametrize("stage", ["power_seed", "power"])
def test_a_failed_engine_call_of_the_power_window_leaves_the_point_its_latency(tmp_path, stage):
    fake = _start_with_power(
        tmp_path, "decode", [{"batch_size": 4, "total_kv_read_tokens": 32768}], faults={(1, stage, 0): "raise"}
    )

    # The run is complete: the window is no latency sample, and its block says what went wrong.
    assert (fake.run.status, fake.run.reason) == ("complete", None)
    (row,) = fake.payload()["results"]
    assert row["fpms"][0]["wall_time"] == _expected_sample(fake.built.points[0])
    assert row["fpms"][0]["power"] == artifact.unavailable_power("power_engine_call")


def test_a_run_without_a_power_window_refuses_headers_of_the_power_format(tmp_path):
    fake = _start(tmp_path, edit_header=lambda _index, header: {**header, "format": 4})

    _assert_failed_before_the_grid(fake, "sglang:recorder_header_invalid: sched-4100.jsonl: format 4, expected 3")


def test_the_two_points_of_the_power_window_are_those_of_the_tested_run():
    # Four requests of 2,048 new tokens, and four requests with 8,192 tokens of context: per request, as a
    # point of the grid holds them.
    assert set(driver.POWER_POINTS) == {("prefill", 4, 2048, 0), ("decode", 4, 0, 8192)}
    assert (artifact.POWER_GATE_MIN_STEPS, recorder._POWER_MIN_DECODE_INTERVALS) == (10, 10)


@pytest.mark.parametrize("cache_mismatch", [False, True])
def test_the_decode_power_window_through_the_driver_and_the_recorder(tmp_path, monkeypatch, cache_mismatch):
    # FAKE TP2 engine: four 8192-token contexts, each decode step exactly 250 ms.
    monkeypatch.setattr(sys.modules[__name__], "FAKE_DECODE_BASE_TICKS", TICKS_PER_SECOND // 4 - 4)
    monkeypatch.setattr(sys.modules[__name__], "FAKE_DECODE_STEP_TENTHS", (1,) * 6)
    fake = _start_with_power(
        tmp_path,
        "decode",
        [{"batch_size": 4, "total_kv_read_tokens": 32768}],
        execute=False,
        faults={(1, "power", 0): "cached_off"} if cache_mismatch else None,
    )
    # The recorder of the leader, on the FAKE clock, with FAKE counters of 300 W on each of the two GPUs.
    monkeypatch.setattr(recorder, "time", SimpleNamespace(monotonic=fake.clock.read))
    monkeypatch.setattr(
        recorder,
        "_power_energy_reader",
        lambda: lambda: [{"gpu_uuid": f"GPU-{i}", "energy_mj": int(fake.clock.read() * 300_000)} for i in range(2)],
    )
    window = recorder._PowerWindow()
    leader = fake.engine.logs[0]
    write_batch = leader.batch

    def record_power(batch, start):
        write_batch(batch, start)
        event = window.observe(
            mode=batch["mode"], rids=batch["rids"], forward_iter=leader.forward_iter, out_ts=fake.clock.read()
        )
        if event is not None:
            leader.write(event)

    monkeypatch.setattr(leader, "batch", record_power)
    fake.execute()

    assert (fake.run.status, fake.run.reason) == ("complete", None)
    payload = fake.payload()
    (result,) = payload["results"]
    (fpm,) = result["fpms"]
    assert fpm["wall_time"] == 0.25
    power = fpm["power"]
    if cache_mismatch:
        assert power == artifact.unavailable_power("decode_cache_mismatch")
    else:
        assert (power["status"], power["window_s"], power["window_iterations"]) == ("measured", 2.5, 10)
        assert power["gpu_energy"] == [{"gpu_uuid": f"GPU-{i}", "energy_wms": 750_000} for i in range(2)]
        assert power["kv_drift_tokens"] == 40 and power["step_wall_times_s"] == [0.25] * 10
    # The window is a seed call and one call of the same prompts with a step for each repeat.
    seed, tagged = [call for call in fake.engine.calls if call.key[1].startswith("power")]
    assert seed.key[1] == "power_seed" and tagged.key[1] == "power"
    assert seed.prompts == tagged.prompts and [len(prompt) for prompt in tagged.prompts] == [8189] * 4
    assert seed.max_new_tokens == 1 and tagged.max_new_tokens == 18

    # The host qualifies the block of the rank as that of a cell on two GPUs: 750 J on each in 2.5 s.
    from collector.fpm_forward.native_artifact import _point_power_w, _validate_power

    cell = SimpleNamespace(cell_id="fake-cell", topology=SimpleNamespace(total_gpus=2))
    block = _validate_power(result["point"], power)
    assert _point_power_w(cell, result["point"], [block]) == (
        (None, "unavailable") if cache_mismatch else (300.0, "measured")
    )


@pytest.mark.parametrize(
    ("surplus_ids", "power_first", "retry", "power_shots"),
    [(1, False, False, 0), (3, False, False, 0), (4, False, False, 1), (9, False, False, 2), (9, True, True, 2)],
)
def test_the_prefill_power_window_spends_no_first_token_of_a_latency_call(
    tmp_path, surplus_ids, power_first, retry, power_shots
):
    # 510 points of four requests need 4,095 first tokens, of which eight are the reserve of one re-stage. A
    # call of the window takes four that are left over, and none when fewer than four are.
    lengths = [*range(1, 510), 2048]
    if power_first:
        lengths = [lengths[-1], *lengths[:-1]]
    points = [{"batch_size": 4, "total_prefill_tokens": 4 * n, "total_kv_read_tokens": 0} for n in lengths]
    fake = _start_with_power(
        tmp_path,
        "prefill",
        points,
        tokens=(TOKEN_LOW, TOKEN_LOW + 4095 + surplus_ids),
        faults={(510, "meas", 0): "cached_off"} if retry else None,
    )

    assert (fake.run.status, fake.run.reason) == ("complete", None)
    payload = fake.payload()
    assert _native(payload)["first_token_need"]["total"] == 4095
    assert len(payload["results"]) == 510
    assert _native(payload)["restaged_points"] == ([510] if retry else [])
    for point, result in zip(fake.built.points, payload["results"], strict=True):
        assert result["fpms"][0]["wall_time"] == _expected_sample(point)
    measured = payload["results"][0 if power_first else -1]["fpms"][0]
    assert measured["power"] == artifact.unavailable_power("token_range_too_small")
    assert sum(call.key[1] == "power" for call in fake.engine.calls) == power_shots


# The set-up of the energy reader can take longer than the idle gap between two calls and stays outside the window.
@pytest.mark.parametrize("setup_seconds", [0.0, 0.125, 0.5])
@pytest.mark.parametrize(("step_seconds", "intervals"), [(1.5, 2), (3.0, 1)])
def test_a_slow_prefill_window_is_opened_by_three_calls_and_counts_its_intervals(
    tmp_path, monkeypatch, step_seconds, intervals, setup_seconds
):
    fake = _start_with_power(tmp_path, "prefill", SMALL_PREFILL, execute=False)
    run = fake.run
    run._leaders = ["leader"]
    run._followers = ["follower"]
    run._plan = content.ContentPlan("0", TOKEN_LOW, TOKEN_HIGH)
    run._first_tokens = {"restage_reserve": 8}
    run._spare_first_tokens = 100
    events, batches = [], []
    headers = {
        name: {"gpu_uuid": uuid, "ranks": {"attn_tp_rank": rank}}
        for rank, (name, uuid) in enumerate([("leader", "GPU-a"), ("follower", "GPU-b")])
    }
    now = [0.0]
    monkeypatch.setattr(recorder, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def initialize_energy():
        now[0] += setup_seconds
        return lambda: [
            {"gpu_uuid": header["gpu_uuid"], "energy_mj": int(now[0] * 300_000)} for header in headers.values()
        ]

    monkeypatch.setattr(recorder, "_power_energy_reader", initialize_energy)
    window = recorder._PowerWindow()
    run.logs = SimpleNamespace(
        poll=lambda: None,
        forget=lambda: None,
        faults=[],
        headers=headers,
        power_events=lambda _: events,
        batches=lambda _: batches,
    )

    def generate(prompts, rids, outputs):
        step = len(batches) + 1
        launch = now[0] + 0.125  # FAKE idle between two calls
        now[0] = launch + step_seconds
        batch = {
            "mode": "EXTEND",
            "forward_iter": step,
            "rids": rids,
            "out_ts": now[0],
            "launch_ts": launch,
            "copy_done": True,
            "prefix_lens": [0] * 4,
            "extend_lens": list(map(len, prompts)),
            "extend_num_tokens": sum(map(len, prompts)),
        }
        batches.append(batch)
        event = window.observe(mode="EXTEND", rids=rids, forward_iter=step, out_ts=batch["out_ts"])
        if event is not None:
            events.append(event)
        return [
            {
                "rid": rid,
                "prompt_tokens": len(prompt),
                "cached_tokens": 0,
                "completion_tokens": outputs,
                "finish_type": "length",
                "num_retractions": 0,
            }
            for rid, prompt in zip(rids, prompts, strict=True)
        ]

    point = grid.Point(1, grid.PREFILL, 4, 2048, 0)
    engine = SimpleNamespace(generate=generate, stop_requested=lambda: False)
    power, diagnostics = run._measure_power(engine, point, point.as_dict(), step_seconds)

    assert power["status"] == "measured"
    assert power["window_iterations"] == intervals
    assert power["window_s"] == intervals * (step_seconds + 0.125)
    assert diagnostics["idle_s"] == intervals * 0.125
    assert diagnostics["idle_fraction"] == 0.125 / (step_seconds + 0.125)
    assert [entry["energy_wms"] / (1000 * power["window_s"]) for entry in power["gpu_energy"]] == [300.0] * 2
    assert [event["forward_iter"] for event in events] == [3, 3 + intervals]


@pytest.mark.parametrize(("version", "leader", "accepted"), [(4, True, True), (4, False, False), (3, True, False)])
def test_recorder_logs_take_power_lines_from_a_leader_of_the_power_format_alone(tmp_path, version, leader, accepted):
    name = "sched-123.jsonl"
    event = {"type": "power", "event": "open", "run": "pw-decode-run", "forward_iter": 3}
    records = [{"type": "header", "format": version, "leader": leader}, event]
    (tmp_path / name).write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    logs = driver.RecorderLogs(tmp_path)
    logs.poll()

    assert logs.power_events(name) == ([event] if accepted else [])
    assert bool(logs.faults) is not accepted
    assert logs.batches(name) == []
    logs.forget()
    assert logs.power_events(name) == []
    logs.poll()
    assert logs.power_events(name) == []
