# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# The fake resolved arguments, scheduler, batch and hook registry follow SGLang at v0.5.22 and v0.5.23; see
# THIRD_PARTY_NOTICES.md.
# Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d
# Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90
# The names of the retired environment variables and the dataset of a text run follow ai-dynamo/dynamo
# (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/backend_args.py and
# instrumented_scheduler.py at b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""CPU-only test of ``runtime/sglbench_launcher.py``. No SGLang, no GPU and no engine are involved.

The launcher, the driver, the recorder, the grid, the content plan and the artifact module are the real ones,
loaded flat from the runtime directory as the pod loads them. Everything that stands in for SGLang is FAKE and
is named so:

- A FAKE ``sglang`` package tree (``_fake_sglang_modules``) holds the names the benchmark imports from SGLang:
  a FAKE parser, a FAKE record of server arguments with a FAKE resolving view, FAKE platform facts, a FAKE
  model config, a FAKE hook registry, a FAKE scheduler entry and a FAKE engine class. A fixture puts the tree
  in ``sys.modules`` and pytest takes it out again. ``_FakeWorld`` holds what the fakes return and notes the
  order of the calls.
- The end-to-end tests replace no module of the benchmark. ``main`` runs with the real functions of
  ``sglbench_compat``, which reach the FAKE package: the engine is the subclass the real ``build_engine``
  makes of the FAKE engine class, and every call goes through the real ``generate_batch`` on an event loop.
- The other tests replace the functions of ``sglbench_compat`` by FAKE ones (``_install_fakes``), which note
  their calls and can be made to raise. They show what the launcher asks of that module and in which order.
- In both kinds ``_FakeEngine`` starts its FAKE scheduler processes as SGLang does: it calls the scheduler
  entry it was given with seven positional arguments. That entry is the launcher's choice, the REAL
  ``sglbench_recorder.recorder_entry``. It registers the REAL recorder class with the FAKE hook registry and
  calls the FAKE ``run_scheduler_process``, which builds the class on ``FakeBaseScheduler``. Each engine call
  then makes the fake engine call ``run_batch`` and ``process_batch_result`` of that object in the order of
  SGLang's overlap loop. So every line of the recorder log is written by the real recorder, and the real
  driver reads it.
- ``FakeBaseScheduler``, ``FakeBatch``, ``FakeRequest``, ``FakeResult`` and ``FakeCopyDone`` carry the
  attributes the recorder reads from SGLang's objects.
- The dtype of the KV pool is FAKE. The model runner of a FAKE scheduler holds a FAKE torch dtype
  (``_fake_torch_dtype``): no torch is involved. Which one follows the KV-cache dtype the FAKE resolution
  left, by a FAKE of SGLang's rule for an NVIDIA GPU and a FAKE model that loads in bfloat16 without a
  quantization config (``FAKE_STORED_KV_DTYPES``). A launch passes ``--kv-cache-dtype fp8_e4m3``, as the
  backend writes it for a cell whose KV-cache label is fp8 (sglang_backend.py ``render``), which the stand-in
  cell of these tests is. A test can pass another choice, give the FAKE resolution an override that names
  one, as SGLang's per-model overrides do, or make the FAKE engine one that stores another dtype than the
  argument says, as SGLang does for a model whose quantization config asks for an FP8 KV cache.
- With ``--attn-dp-size`` above 1 the FAKE engine is one with DP attention, modelled on what was read in
  SGLang's source and on what engines showed on 2026-11-18 (the module docstring of ``sglbench_launcher.py``
  says what ran). It starts one FAKE scheduler process for each attention-DP rank through the same entry, with
  the ten arguments SGLang passes there. A FAKE DP controller gives the requests of a call to the ranks in
  turn, from where the request before left off. Each rank has a FAKE prefix cache of its own. The ranks run in
  lockstep: in every step each rank runs one FAKE batch, an idle one when it has nothing left, and all batches
  of a step carry the same ``global_num_tokens``. A rank that decodes in a step in which another rank
  extends, and no rank idles, runs that step as SGLang runs a decode batch it has turned into an extend
  batch: mode ``EXTEND`` and one computed token per request (``_FakeEngine._fake_decode_to_extend``; read in
  the source, never seen on an engine). SGLang does that only when the prefill graphs of every rank can
  replay the step; those of the FAKE engine always can. A step takes as long as its slowest rank. Each answer
  names the rank its request ran on. A FAKE scheduler has an input blocker exactly when
  SGLANG_ENABLE_COLOCATED_BATCH_GEN is on in the environment at the moment it is built; the FAKE engine
  releases the requests of a call together either way, so the blocker shows in the recorder headers only.
- The cached-token counts come from ``PageCacheModel``, the model of SGLang's prefix cache written in
  ``test_fpm_sglbench_content.py``. They are model results, not measurements.
- Every time is FAKE. ``_FakeClock`` counts ticks of 2**-20 s and moves only when a FAKE batch runs or
  something sleeps on it. The launcher, the driver and the recorder all read it in the place of the real
  clock; each FAKE scheduler process reads it with an offset of its own. The batch durations are the
  ``FAKE_*`` constants. They were typed in to exercise the arithmetic and were never measured.
- A launch is ``launcher.main(["--request", <file>, "--", <SGLang arguments>])``. The request is FAKE:
  ``_request_document`` types in a request for the cell the FAKE engine stands in for, and ``_launch`` writes
  it to a file under pytest's temporary directory, outside the folder of the result files. Every result
  file of such a launch carries the label ``FAKE-cell-node0`` of that request in each of its step records.
  Every result file these tests write stays under pytest's temporary directory.
- A test that asks the host launches a collected cell (``_launch`` with ``cell``). The request is the FAKE
  one of that cell, and the fixture of the result files writes it into the cell folder with the record of
  its launch (``_pod`` of ``test_fpm_sglbench_artifact.py``). The pod is started with that request file and
  with SGLang's arguments of the record, which the real backend rendered for the request, so the FAKE parser
  holds every flag a cell is rendered with and the FAKE limits follow the limit flags. Where a test makes
  the pod run something other than its cell, it says what.
- torch is FAKE: ``FakeTorch`` of ``test_fpm_sglbench_recorder.py`` stands in ``sys.modules``, where the
  recorder looks for torch, and gives the four values of the header's ``host``. The dtype of the FAKE model
  config is a FAKE torch dtype as well.
- Signals are real, sent to the test process with ``signal.raise_signal``, and only while a handler of the
  launcher or ``SIG_IGN`` is in place. A fixture restores the handlers after every test.
- A standard error whose reader has gone is FAKE (``_FakeGoneStderr``) in every test but one. That one starts
  the launcher in a process of its own with a real pipe, closes the reading end and reads the exit status;
  the import of SGLang is refused in that process.
- One test looks names up in the SGLang source of both tested releases: the fields the dump hides. It needs
  a folder with one checkout per release (``AISIM_SGLBENCH_SGLANG_SOURCES``) and is skipped without it. It
  parses files and imports nothing.
- The dataset of a text run is FAKE: ``_fake_dataset_records`` types in records in the layout of the default
  dataset, and a test writes them to a file under pytest's temporary directory. ``_FakeTokenizer`` turns
  every word into one FAKE id; no tokenizer is involved. No test opens a connection: a fixture puts a
  refusal in the place of ``urllib.request.urlopen``, and the tests of a download put a FAKE response there.
  The same fixture points the default cache directory into the temporary directory.

The result files are held to the two checkers of the pod as shipped, through the helpers of
``test_fpm_sglbench_artifact.py``: the contract validator with SGLang's rules (``_contract``) and the result
check of the gate (``_gate``, the ``check-results`` command of ``runtime/selfbench_contract.py``). The tests
whose names say ``the_host``, the two tests of a DEP launch that end in ``_assert_ranks_accepted`` and the
test of the content word of a plan also ask the host: its validator (``_validate`` of the same file, which
calls ``validate_native_collection``), its writer of rows and its render of a cell. ``_pod`` writes the cell
folder for them: the request file, the record of the launch and the provenance file of an SGLang cell, with
``"backend": "sglang"`` and the release the FAKE ``sglang`` package reports.

The names and the texts the tests expect are typed here on their own: the fields of the request, the names
of the retired variables (Dynamo's vLLM worker), the fields of SGLang's resolved arguments with their
defaults (the field files of SGLang at both tags) and the refusal of each. The refusals of the host are the
exception: a test compares the whole text and takes it from the one function that words them
(``selfbench_host.refusal``), with the values typed here.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import enum
import fnmatch
import hashlib
import http.client
import inspect
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest
from collector.fpm_forward import selfbench_host
from collector.fpm_forward.database import aggregate_cell
from collector.fpm_forward.native_artifact import SglangPointsSource
from collector.fpm_forward.selfbench_api import REQUEST_FILENAME
from collector.fpm_forward.types import ParallelTopology

from .test_fpm_runner import _cell
from .test_fpm_sglbench_artifact import (
    GATE_ACCEPT,
    GATE_INVALID,
    _contract,
    _decode_points,
    _gate,
    _measurement,
    _pod,
    _sglang_plan,
    _validate,
)
from .test_fpm_sglbench_content import PageCacheModel
from .test_fpm_sglbench_preflight import SOURCES_ENV, seam_rows_not_in_source, sglang_source_roots
from .test_fpm_sglbench_recorder import FAKE_HOST, FakeTorch

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
MODULE_PATH = RUNTIME / "sglbench_launcher.py"
# The folder with one SGLang checkout per tested release, when a developer names one. It is read here because a
# fixture of this file takes the variable out of the environment of every test.
SGLANG_SOURCES_AT_IMPORT = os.environ.get(SOURCES_ENV)
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import selfbench_artifact as core_artifact
import selfbench_content as core_content
import selfbench_contract as contract
import selfbench_driver as core_driver
import sglbench_artifact as artifact
import sglbench_compat as compat
import sglbench_content as content
import sglbench_driver as driver
import sglbench_grid as grid
import sglbench_launcher as launcher
import sglbench_recorder as recorder
import sglbench_rules as rules

pytestmark = pytest.mark.unit

# The real writer of the result files. The tests put a wrapper around it that notes when it ran.
REAL_WRITE_RESULTS = core_artifact.write_results
# The functions of sglbench_compat the launcher calls, as they are before a test replaces them.
REAL_COMPAT = {
    name: getattr(compat, name)
    for name in (
        "sglang_version",
        "build_facts",
        "load_plugins",
        "parse_server_args",
        "resolve",
        "resolved_dict",
        "platform_facts",
        "model_expert_keys",
        "model_facts",
        "build_engine",
        "generate_batch",
        "vocabulary",
        "model_vocabulary_size",
        "encode_texts",
        "tokenizer_class",
        "stop_requested",
        "stop_subprocess_watchdog",
        "shutdown",
    )
}

RECORDER_ENV = "AISIM_SGLBENCH_RECORDER_DIR"
STREAMING_FLAG = "--incremental-streaming-output"

# FAKE run inputs.
FAKE_SGLANG_VERSION = "0.5.23"
# FAKE of what the installed package says about its build beside its version string.
FAKE_VERSION_TUPLE = (0, 5, 23)
FAKE_WORKER_ID = "FAKE-cell-node0"
FAKE_PLAN_SHA256 = "5" * 64
FAKE_MODEL_PATH = "fake/dense-model"
# FAKE of what SGLang's model config holds of the model beside its expert keys.
FAKE_ARCHITECTURES = ["FakeForCausalLM"]
FAKE_MODEL_DTYPE = "bfloat16"
FAKE_PORT_ARGS = "FAKE port args"
FAKE_FIRST_PID = 4100
# FAKE: the GPU the model runner of every FAKE scheduler process names.
FAKE_GPU_ID = 0
FAKE_VOCABULARY = {"size": 60_000, "excluded": [0, 1, 2, 50_000, 50_001, 59_999]}
# FAKE: the model's own bound is a little above the tokenizer's, so the smaller of the two is the tokenizer's.
FAKE_MODEL_VOCAB_SIZE = 60_010
# The longest run of ids in [0, 60000) without an excluded id.
FAKE_TOKEN_RANGE = [3, 50_000]
FAKE_TIMEOUT_SECONDS = 10_800

# FAKE timings, in clock ticks of 2**-20 s. An extend batch takes a base and one tick per computed token; the
# extend batch of a warm shot takes a little longer, so that a sample taken from the wrong shot would show.
# Decode batch i of a call takes (base + requests) * tenths[i]. Decode steps 3 to 5 are the items 2, 3 and 4,
# and their upper median is ten tenths.
TICKS_PER_SECOND = 1 << 20
FAKE_EXTEND_BASE_TICKS = 4096
FAKE_WARM_SHOT_EXTRA_TICKS = 500
FAKE_DECODE_BASE_TICKS = 300
FAKE_DECODE_STEP_TENTHS = (6, 15, 12, 9, 10, 3)
# FAKE host time the scheduler spends in one ``run_batch`` call.
FAKE_HOST_TICKS = 1
# Nothing sleeps this often on the fake clock in a test; a wait without end fails the test instead of hanging it.
FAKE_SLEEP_LIMIT = 20_000

# Few values on every axis: most tests need a run, not a dense grid.
SMALL_CAPS = grid.SampleCaps(
    prefill_max_new_token_samples=3,
    prefill_max_kv_read_token_samples=3,
    decode_max_kv_read_token_samples=3,
    decode_max_batch_size_samples=3,
    prefix_max_batch_size_samples=2,
)
# The caps of a request under ``workload.points.caps`` and the field of the grid's caps each one fills.
REQUEST_CAPS = {
    "prefill_new_token_samples": "prefill_max_new_token_samples",
    "prefill_cached_token_samples": "prefill_max_kv_read_token_samples",
    "prefill_batch_size_samples": "prefix_max_batch_size_samples",
    "decode_context_token_samples": "decode_max_kv_read_token_samples",
    "decode_batch_size_samples": "decode_max_batch_size_samples",
    "decode_max_batch_size": "benchmark_max_batch_size",
}

# The keys of ``engine.native`` in a result: the launcher's own in a run with one rank, and the driver's.
LAUNCHER_NATIVE_KEYS = (
    "tp_size",
    "attn_dp_size",
    "moe",
    "expert_keys",
    "streaming",
    "engine_call_timeout_seconds",
    "enable_nvidia_megakernel",
)
# One more key of the launcher, written only in a run with several attention-DP ranks.
DP_NATIVE_KEY = "dp_attention"
BLOCKER_ENV = "SGLANG_ENABLE_COLOCATED_BATCH_GEN"
DRIVER_NATIVE_KEYS = (
    "limits",
    "staging",
    "recorder_format",
    "scheduler_processes",
    "enable_overlap",
    "content",
    "restaged_points",
    "self_test",
    "first_token_need",
)
# The kind of the ``diagnostics[]`` entry for an engine shutdown that raised.
SHUTDOWN_ERROR_KIND = "engine_shutdown_error"

# The fields of SGLang's resolved arguments that the launcher reads, with the value a default single-GPU dense
# setup resolves to. Typed from the field files of SGLang at both tags (srt/arg_groups/fields: parallel.py,
# schedule.py, memory.py, serving.py, exec_.py, spec.py, disagg.py, device.py, model.py); ``device`` and
# ``prefill_decode_interval`` are None there and resolution fills them in. ``enable_nvidia_megakernel`` exists
# at v0.5.23 only. ``kv_cache_dtype`` (model.py) is ``auto`` unless the command or an override of SGLang's
# resolution names another choice. The seven fields of the expert layers have these defaults for every model
# (``ep_size``, ``moe_dense_tp_size`` and ``moe_dp_size`` in parallel.py, the other four in exec_.py
# ``ExecMoe``). The last
# four are read only with ``attn_dp_size`` above 1 (three in parallel.py, ``enable_tokenizer_batch_encode`` in
# serving.py); ``load_balance_method`` is ``auto`` there and resolution turns it into ``round_robin`` outside
# disaggregated serving (srt/arg_groups/serving_hook.py).
FAKE_RESOLVED_ARGUMENTS = {
    "nnodes": 1,
    "node_rank": 0,
    "tp_size": 1,
    "attn_dp_size": 1,
    "dp_size": 1,
    "pp_size": 1,
    "attn_cp_size": 1,
    "enable_prefill_cp": False,
    "dcp_size": 1,
    "dwdp_size": 1,
    "elastic_ep_backend": None,
    "ep_join_mode": None,
    "max_ep_size": None,
    "enable_elastic_expert_backup": False,
    "moe_a2a_backend": "none",
    "moe_dense_tp_size": None,
    "moe_dp_size": 1,
    "enable_eplb": False,
    "ep_num_redundant_experts": 0,
    "ep_size": 1,
    "moe_runner_backend": "auto",
    "speculative_algorithm": None,
    "decoupled_spec_role": "null",
    "disaggregation_mode": "null",
    "enable_pdmux": False,
    "enable_pd_role_switch": False,
    "dllm_algorithm": None,
    "tokenizer_worker_num": 1,
    "skip_tokenizer_init": False,
    "disable_radix_cache": False,
    "enable_hierarchical_cache": False,
    "enable_lmcache": False,
    "enable_flexkv": False,
    "enable_unified_cache_external_linker": False,
    "enable_session_radix_cache": False,
    "enable_hisparse": False,
    "radix_cache_backend": None,
    "hicache_storage_backend": None,
    "enable_mixed_chunk": False,
    "scheduler_recv_interval": 1,
    "schedule_policy": "fcfs",
    "enable_priority_scheduling": False,
    "prefill_decode_interval": 0,
    "pp_max_micro_batch_size": None,
    "min_free_slots_delay": None,
    "enable_prefill_delayer": False,
    "enable_kv_cache_sharding": False,
    "incremental_streaming_output": True,
    "stream_interval": 1,
    "preferred_sampling_params": None,
    "prefill_max_requests": None,
    "max_queued_requests": None,
    "device": "cuda",
    "enable_nvidia_megakernel": False,
    "kv_cache_dtype": "auto",
    "load_balance_method": "round_robin",
    "enable_dp_lm_head": False,
    "enable_dp_attention_local_control_broadcast": False,
    "enable_tokenizer_batch_encode": False,
}

_TIER = "only the built-in in-GPU radix cache is supported"
_ELASTIC = "elastic EP is not supported"
_DISAGG = "disaggregated serving is not supported"
_POLICY = "schedule policy must be fcfs without priority scheduling"
_SPEC = "speculative decoding is not supported"
_A2A = "only the MoE all-to-all backend none is supported"
_CP = "attention context parallelism is not supported"

# One refused value for every field the launcher tests on the resolved arguments, with the whole refusal.
STAGE_S_REFUSALS = [
    ("nnodes", 2, "more than one node is not supported (nnodes=2)"),
    ("node_rank", 1, "more than one node is not supported (node_rank=1)"),
    ("attn_dp_size", 0, "attn_dp_size must be a positive int (got 0)"),
    ("dp_size", 2, "data-parallel replicas are not supported (dp_size=2)"),
    ("pp_size", 2, "pipeline parallelism is not supported (pp_size=2)"),
    ("attn_cp_size", 2, f"{_CP} (attn_cp_size=2)"),
    ("enable_prefill_cp", True, f"{_CP} (enable_prefill_cp=true)"),
    ("dcp_size", 2, "decode context parallelism is not supported (dcp_size=2); it changes the cache page size"),
    ("dwdp_size", 2, "DWDP is not supported (dwdp_size=2)"),
    ("elastic_ep_backend", "mooncake", f"{_ELASTIC} (elastic_ep_backend=mooncake)"),
    ("ep_join_mode", "scale", f"{_ELASTIC} (ep_join_mode=scale)"),
    ("max_ep_size", 8, f"{_ELASTIC} (max_ep_size=8)"),
    ("enable_elastic_expert_backup", True, f"{_ELASTIC} (enable_elastic_expert_backup=true)"),
    ("moe_a2a_backend", "deepep", f"{_A2A} (moe_a2a_backend=deepep)"),
    ("moe_dense_tp_size", 1, "moe_dense_tp_size must not be set (got 1)"),
    ("moe_dp_size", 2, "moe_dp_size must be 1 (got 2)"),
    ("enable_eplb", True, "EPLB is not supported (enable_eplb=true)"),
    ("ep_num_redundant_experts", 2, "redundant experts are not supported (ep_num_redundant_experts=2)"),
    ("speculative_algorithm", "EAGLE", f"{_SPEC} (speculative_algorithm=EAGLE)"),
    ("decoupled_spec_role", "draft", f"{_SPEC} (decoupled_spec_role=draft)"),
    ("disaggregation_mode", "prefill", f"{_DISAGG} (disaggregation_mode=prefill)"),
    ("enable_pdmux", True, f"{_DISAGG} (enable_pdmux=true)"),
    ("enable_pd_role_switch", True, f"{_DISAGG} (enable_pd_role_switch=true)"),
    ("dllm_algorithm", "LowConfidence", "diffusion models are not supported (dllm_algorithm=LowConfidence)"),
    ("tokenizer_worker_num", 2, "more than one tokenizer worker is not supported (tokenizer_worker_num=2)"),
    ("skip_tokenizer_init", True, "--skip-tokenizer-init is not supported; the benchmark needs the tokenizer"),
    (
        "disable_radix_cache",
        True,
        "the radix cache is off (disable_radix_cache=true); SGLang may have disabled it for this model",
    ),
    ("enable_hierarchical_cache", True, f"{_TIER} (enable_hierarchical_cache=true)"),
    ("enable_lmcache", True, f"{_TIER} (enable_lmcache=true)"),
    ("enable_flexkv", True, f"{_TIER} (enable_flexkv=true)"),
    ("enable_unified_cache_external_linker", True, f"{_TIER} (enable_unified_cache_external_linker=true)"),
    ("enable_session_radix_cache", True, f"{_TIER} (enable_session_radix_cache=true)"),
    ("enable_hisparse", True, f"{_TIER} (enable_hisparse=true)"),
    ("radix_cache_backend", "flexkv", f"{_TIER} (radix_cache_backend=flexkv)"),
    ("hicache_storage_backend", "file", f"{_TIER} (hicache_storage_backend=file)"),
    ("enable_mixed_chunk", True, "--enable-mixed-chunk is not supported"),
    ("scheduler_recv_interval", 2, "scheduler_recv_interval must be 1 (got 2)"),
    ("schedule_policy", "lpm", f"{_POLICY} (schedule_policy=lpm)"),
    ("enable_priority_scheduling", True, f"{_POLICY} (enable_priority_scheduling=true)"),
    (
        "prefill_decode_interval",
        22,
        "prefill_decode_interval must be 0 (got 22); SGLang sets 22 for some Qwen3-VL setups",
    ),
    ("pp_max_micro_batch_size", 8, "pp_max_micro_batch_size must not be set (got 8)"),
    ("min_free_slots_delay", 4, "min_free_slots_delay must not be set (got 4)"),
    (
        "enable_prefill_delayer",
        True,
        "the prefill delayer is not supported (also check SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE)",
    ),
    ("enable_kv_cache_sharding", True, "KV cache sharding is not supported"),
    (
        "incremental_streaming_output",
        False,
        "incremental_streaming_output must be on (got false); the launcher passes --incremental-streaming-output",
    ),
    ("stream_interval", 2, "stream_interval must be 1 (got 2)"),
    (
        "preferred_sampling_params",
        {"stream_interval": 8},
        "--preferred-sampling-params is not supported (preferred_sampling_params={'stream_interval': 8}); "
        "it adds sampling settings to every request",
    ),
]

# More values that must be refused: a value of another type is never taken for the allowed one.
STAGE_S_MORE_REFUSALS = [
    ("attn_dp_size", -1, "attn_dp_size must be a positive int (got -1)"),
    ("attn_dp_size", True, "attn_dp_size must be a positive int (got true)"),
    # SGLang takes the text "none" for a backend that is set (it tests ``is not None``).
    ("elastic_ep_backend", "none", f"{_ELASTIC} (elastic_ep_backend=none)"),
    ("moe_a2a_backend", "flashinfer", f"{_A2A} (moe_a2a_backend=flashinfer)"),
    # SGLang itself allows 1 and the TP size; either gives the dense layers a TP size of their own.
    ("moe_dense_tp_size", 2, "moe_dense_tp_size must not be set (got 2)"),
    ("moe_dp_size", 0, "moe_dp_size must be 1 (got 0)"),
    ("moe_dp_size", True, "moe_dp_size must be 1 (got true)"),
    ("schedule_policy", "FCFS", f"{_POLICY} (schedule_policy=FCFS)"),
    (
        "prefill_decode_interval",
        False,
        "prefill_decode_interval must be 0 (got false); SGLang sets 22 for some Qwen3-VL setups",
    ),
    ("pp_max_micro_batch_size", 0, "pp_max_micro_batch_size must not be set (got 0)"),
    ("min_free_slots_delay", 0, "min_free_slots_delay must not be set (got 0)"),
    (
        "incremental_streaming_output",
        1,
        "incremental_streaming_output must be on (got 1); the launcher passes --incremental-streaming-output",
    ),
    ("stream_interval", 0, "stream_interval must be 1 (got 0)"),
]
# Values other than the default that pass.
STAGE_S_ACCEPTED = [
    # Any number of attention-DP ranks passes here; the layout is tested once the model config was read.
    ("attn_dp_size", 2),
    ("attn_dp_size", 8),
    ("dwdp_size", 0),
    ("scheduler_recv_interval", 0),
    ("scheduler_recv_interval", -1),
    ("prefill_decode_interval", None),
]

# SGLang's own variables: what is refused, with the whole refusal, and what passes. SGLang reads a boolean
# variable as true for true, 1, yes and y in any case (srt/environ.py ``EnvBool``), takes its default for a
# value it cannot read, and reads SGLANG_ENABLE_COLOCATED_BATCH_GEN with another function that knows only true
# and 1 (srt/utils/common.py ``get_bool_env_var``).
_TOKEN_LIMIT = "SGLANG_MAX_NEW_TOKENS_LIMIT={} is below the 7 output tokens of a decode run"
_PER_POLL = "SGLANG_SCHEDULER_MAX_RECV_PER_POLL must be unset (got {})"
_BLOCKER = "SGLANG_ENABLE_COLOCATED_BATCH_GEN must be unset without DP attention"
# SGLang's scheduler loop tests this integer variable for truth, so every integer but 0 switches the check on,
# a negative one too (srt/environ.py ``EnvInt``).
_BUSY_CHECK = (
    "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY must be unset or 0 (got {}): SGLang would check its KV pools "
    "inside every timed step"
)
SGLANG_ENV_REFUSALS = [
    ("SGLANG_MAX_NEW_TOKENS_LIMIT", "6", _TOKEN_LIMIT.format(6)),
    ("SGLANG_MAX_NEW_TOKENS_LIMIT", "1", _TOKEN_LIMIT.format(1)),
    ("SGLANG_MAX_NEW_TOKENS_LIMIT", " 3 ", _TOKEN_LIMIT.format(3)),
    ("SGLANG_RADIX_FORCE_MISS", "1", "SGLANG_RADIX_FORCE_MISS disables every cache hit"),
    ("SGLANG_RADIX_FORCE_MISS", "true", "SGLANG_RADIX_FORCE_MISS disables every cache hit"),
    ("SGLANG_RADIX_FORCE_MISS", "YES", "SGLANG_RADIX_FORCE_MISS disables every cache hit"),
    ("SGLANG_RADIX_FORCE_MISS", "y", "SGLANG_RADIX_FORCE_MISS disables every cache hit"),
    ("SGLANG_TEST_RETRACT", "True", "SGLANG_TEST_RETRACT is a test switch and must be unset"),
    ("SGLANG_TEST_SCRIPTED_RUNTIME", "1", "SGLANG_TEST_SCRIPTED_RUNTIME is a test switch and must be unset"),
    ("SGLANG_SCHEDULER_MAX_RECV_PER_POLL", "0", _PER_POLL.format(0)),
    ("SGLANG_SCHEDULER_MAX_RECV_PER_POLL", "4", _PER_POLL.format(4)),
    ("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY", "1", _BUSY_CHECK.format(1)),
    ("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY", "2", _BUSY_CHECK.format(2)),
    ("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY", " 1 ", _BUSY_CHECK.format(1)),
    ("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY", "-1", _BUSY_CHECK.format(-1)),
]
# The variables whose meaning depends on the number of attention-DP ranks, which is the number the request
# names: (ranks, name, value, the whole refusal).
_SKIP_GATHER = (
    "SGLANG_SCHEDULER_SKIP_ALL_GATHER must be unset under DP attention: the ranks would not tell each other "
    "what they run in a step"
)
_SPEC_COORDINATION = (
    "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION must be unset under DP attention: it changes what a rank runs "
    "in a step in which another rank extends"
)
DP_ENV_REFUSALS = [
    (1, BLOCKER_ENV, "1", _BLOCKER),
    (1, BLOCKER_ENV, "TRUE", _BLOCKER),
    (1, BLOCKER_ENV, "true", _BLOCKER),
    (2, "SGLANG_SCHEDULER_SKIP_ALL_GATHER", "1", _SKIP_GATHER),
    (2, "SGLANG_SCHEDULER_SKIP_ALL_GATHER", "True", _SKIP_GATHER),
    (4, "SGLANG_SCHEDULER_SKIP_ALL_GATHER", "y", _SKIP_GATHER),
    (2, "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION", "yes", _SPEC_COORDINATION),
    (3, "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION", "1", _SPEC_COORDINATION),
]
DP_ENV_ACCEPTED = [
    # One rank: the blocker variable off or unreadable, and a variable of DP attention, which SGLang does not
    # look at with one rank.
    (1, BLOCKER_ENV, "0"),
    (1, BLOCKER_ENV, "yes"),
    (1, "SGLANG_SCHEDULER_SKIP_ALL_GATHER", "1"),
    # Several ranks: whatever the blocker variable says, because the launcher sets it itself; and a variable
    # of DP attention that is off.
    (2, BLOCKER_ENV, "1"),
    (2, "SGLANG_SCHEDULER_SKIP_ALL_GATHER", "0"),
]
SGLANG_ENV_ACCEPTED = [
    ("SGLANG_MAX_NEW_TOKENS_LIMIT", "7"),
    ("SGLANG_MAX_NEW_TOKENS_LIMIT", "0"),
    ("SGLANG_MAX_NEW_TOKENS_LIMIT", "many"),
    ("SGLANG_RADIX_FORCE_MISS", "0"),
    ("SGLANG_RADIX_FORCE_MISS", "maybe"),
    ("SGLANG_SCHEDULER_MAX_RECV_PER_POLL", "-1"),
    ("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY", "0"),
]

# The refusal of seeded ids for a model with expert layers; the braces take the expert keys the pod found.
_SEEDED_WITH_EXPERTS = (
    "content.source = seeded_token_ids is not supported for a model with expert layers: the routing of a token "
    "to its experts depends on the content (the pod found {} in the model config)"
)
_NEEDS_THE_BLOCKER = (
    "engine.environment must declare SGLANG_ENABLE_COLOCATED_BATCH_GEN=1 for a cell with more than one "
    "attention-DP rank"
)
# Requests the reader takes and SGLang's capability table refuses: (fields put over the request of a small
# run, the refusal).
REQUEST_REFUSALS = [
    (
        {"workload.imbalanced": True},
        "workload.imbalanced = true is not supported: every request of a point is the same here",
    ),
    (
        {"engine.prefix_cache": False},
        "engine.prefix_cache = false is not supported: an SGLang run stages every cached prefix and every decode "
        "context through SGLang's radix cache",
    ),
    (
        {"workload.points.caps.prefill_new_token_samples": 1},
        "sample caps: prefill_max_new_token_samples must be >= 2, got 1",
    ),
    ({"target.layout.pp": 2}, "pipeline parallelism is not supported (pp_size=2)"),
    (
        {"engine.kv_cache_dtype": "nvfp4"},
        "engine.kv_cache_dtype = nvfp4 is not supported: no SGLang cell with an NVFP4 KV cache has run on an engine",
    ),
    (
        {"state.prefill_prefix": "synthetic"},
        "state.prefill_prefix = synthetic is not supported: the benchmark stages real cached state only "
        "(accepted: auto, real)",
    ),
    (
        {"engine.graphs.policy": "disabled"},
        "SGLang FPM eager collection is supported only with --fpm-measure-power: a plan without CUDA graphs is "
        "the plan of a power collection; leave --fpm-enforce-eager out, or give --fpm-measure-power with a points "
        "file",
    ),
    # A power window is measured for one layout without graphs: a request of another layout that asks for
    # one is refused for the first field outside it.
    (
        {"measurement.power_window_seconds": 2.0},
        "SGLang FPM power requires v0.5.23 and dense TP2/DP1: target.layout.tp = 1 is outside what the power "
        "window was measured for; leave --fpm-measure-power out to collect the cell without power; "
        "SGLang FPM power requires --fpm-enforce-eager and an explicit points file: engine.graphs.policy = "
        "engine; give both options, or leave --fpm-measure-power out to collect the cell without power; "
        "SGLang FPM power requires --fpm-enforce-eager and an explicit points file: workload.points.source = "
        "generated; give both options, or leave --fpm-measure-power out to collect the cell without power",
    ),
    # A model the request itself says has expert layers; the pod has read no model config yet.
    (
        {"target.model.has_expert_layers": True, "content.source": "seeded_token_ids"},
        "content.source = seeded_token_ids is not supported for a model with expert layers: the routing of a "
        "token to its experts depends on the content",
    ),
    # One rank declares nothing, and several ranks declare the input blocker.
    ({"engine.environment": {BLOCKER_ENV: "1"}}, _BLOCKER),
    ({"target.layout.dp": 2}, _NEEDS_THE_BLOCKER),
    # Every refusal of a request is in the detail, in the order of the table.
    (
        {"workload.imbalanced": True, "target.layout.dp": 2},
        f"{_NEEDS_THE_BLOCKER}; workload.imbalanced = true is not supported: every request of a point is the same here",
    ),
]

# The names the contract retires: a pod that has one of them set records the name and reads nothing from it.
# Typed here on their own from Dynamo's vLLM worker and from the variables AISim's run script exports.
RETIRED_NAMES = (
    "DYN_BENCHMARK_COLLECT_IMBALANCED",
    "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY",
    "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY",
    "DYN_BENCHMARK_HYBRID_LIVE_STATE",
    "DYN_BENCHMARK_MAX_BATCH_SIZE",
    "DYN_BENCHMARK_MODE",
    "DYN_BENCHMARK_OUTPUT_PATH",
    "DYN_BENCHMARK_POINTS_FILE",
    "DYN_BENCHMARK_POWER_WINDOW_S",
    "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY",
    "DYN_BENCHMARK_PREFILL_GRANULARITY",
    "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY",
    "DYN_BENCHMARK_RANDOMIZE_KDA_STATE",
    "DYN_BENCHMARK_TIMEOUT",
    "DYN_BENCHMARK_TIMING_SOURCE",
    "DYN_BENCHMARK_WARMUP_ITERATIONS",
    "DYN_BENCH_CONTENT_SEED",
    "DYN_BENCH_GIANT_KV_REPEATS",
    "DYN_BENCH_GIANT_KV_THRESHOLD",
    "DYN_BENCH_KV_WARMUP",
    "DYN_BENCH_KV_WARMUP_CACHE_DIR",
    "DYN_BENCH_KV_WARMUP_DATASET",
    "DYN_BENCH_KV_WARMUP_SHA256",
    "DYN_BENCH_POOL_TAG",
    "DYN_BENCH_PREFILL_CONTENT",
    "DYN_BENCH_PREFILL_REAL_SEED",
    "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES",
    "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES",
    "DYN_FORWARDPASS_METRIC_PORT",
    "DYN_FPM_BENCHMARK_OUTPUT_PATH",
    "DYN_FPM_BENCH_COLLECT_IMBALANCED",
    "DYN_FPM_GC_FREEZE_INTERVAL_S",
    "DYN_FPM_GC_POLICY",
    "DYN_FPM_WORKER_ID",
    "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES",
    "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES",
    "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES",
)
# Three of them, which the run script of a cell of Dynamo's vLLM worker sets for its engine and the run script
# of a declared cell does not: the label of the pod and the path of its result file, which the request carries,
# and the cache folder of the dataset, which the request names or the pod finds by itself.
ENV_WORKER_ID = "DYN_FPM_WORKER_ID"
ENV_OUTPUT_PATH = "DYN_FPM_BENCHMARK_OUTPUT_PATH"
ENV_CACHE_DIR = "DYN_BENCH_KV_WARMUP_CACHE_DIR"


# ---------------------------------------------------------------------------------------------------------------
# FAKE clock
# ---------------------------------------------------------------------------------------------------------------


class _FakeClock:
    """A FAKE monotonic clock in whole ticks of 2**-20 s, so the difference of two readings is exact."""

    def __init__(self) -> None:
        self.ticks = 7000 * TICKS_PER_SECOND
        self.sleeps: list[float] = []
        self.on_sleep: list = []

    def monotonic(self) -> float:
        return self.ticks / TICKS_PER_SECOND

    def advance(self, ticks: int) -> None:
        self.ticks += ticks

    def sleep(self, seconds: float) -> None:
        """FAKE sleep: nothing waits, the fake clock moves."""
        self.sleeps.append(seconds)
        assert len(self.sleeps) <= FAKE_SLEEP_LIMIT, "something waits without end"
        for hook in list(self.on_sleep):
            hook(seconds)
        self.ticks += max(1, round(seconds * TICKS_PER_SECOND))


# ---------------------------------------------------------------------------------------------------------------
# FAKE SGLang objects of a scheduler process
# ---------------------------------------------------------------------------------------------------------------


class FakeForwardMode(enum.IntEnum):
    """FAKE of SGLang's ForwardMode: an IntEnum whose member names the recorder logs."""

    EXTEND = 1
    DECODE = 2
    MIXED = 3
    IDLE = 4


class FakeRequest:
    """FAKE of SGLang's Req: only ``rid``."""

    def __init__(self, rid: str) -> None:
        self.rid = rid


@dataclasses.dataclass
class FakeBatch:
    """FAKE of SGLang's ScheduleBatch with the fields the recorder reads, and with its ``copy``."""

    reqs: list
    forward_mode: FakeForwardMode
    forward_iter: int | None = None
    launch_ts: float | None = None
    extend_num_tokens: int | None = None
    prefix_lens: list | None = None
    extend_lens: list | None = None
    # None without DP attention; with it, what every attention-DP rank runs in the step of this batch.
    global_num_tokens: list | None = None

    def copy(self) -> FakeBatch:
        return dataclasses.replace(self, reqs=self.reqs[:])


class FakeCopyDone:
    """FAKE of the copy event of a result: waiting on it moves the fake clock to the end of the FAKE GPU work."""

    def __init__(self, world: _FakeWorld, done_ticks: int) -> None:
        self._world = world
        self._done_ticks = done_ticks

    def synchronize(self) -> None:
        self._world.clock.ticks = max(self._world.clock.ticks, self._done_ticks)


class FakeResult:
    """FAKE of SGLang's GenerationBatchResult: only ``copy_done``."""

    def __init__(self, copy_done: FakeCopyDone) -> None:
        self.copy_done = copy_done


@dataclasses.dataclass
class _FakeProcess:
    """One FAKE scheduler process: its TP rank, its FAKE process id and the origin of its own FAKE clock.

    ``dp_rank`` is the attention-DP rank whose batches the process runs, 0 without DP attention.
    """

    tp_rank: int
    pid: int
    clock_offset_ticks: int
    parallel: types.SimpleNamespace
    dp_rank: int = 0


def _fake_torch_dtype(name: str) -> object:
    """A FAKE of a torch dtype: an object of a class ``dtype`` of a module ``torch`` with the text ``torch.<name>``.

    The recorder imports no torch and tells a dtype by the name of its class. No torch is installed for these
    tests, so what a real dtype looks like to the recorder was not run here.
    """
    return type("dtype", (), {"__module__": "torch", "__str__": lambda self: f"torch.{name}"})()


# FAKE of what a scheduler process of SGLang builds its KV pool with, by the resolved ``kv_cache_dtype``, on an
# NVIDIA GPU and for a FAKE model that loads in bfloat16 and has no quantization config: the dtype of the model
# for ``auto``, the FP8 dtype for ``fp8_e4m3``, and one FP4 dtype for both of SGLang's FP4 recipes, ``nvfp4``
# and ``fp4_mx_block16``. Typed from SGLang's srt/mem_cache/kv_cache_dtype.py ``configure_kv_cache_dtype`` at
# both tags; a real torch dtype has these names.
FAKE_STORED_KV_DTYPES = {
    "auto": "bfloat16",
    "bfloat16": "bfloat16",
    "fp8_e4m3": "float8_e4m3fn",
    "nvfp4": "float4_e2m1fn_x2",
    "fp4_mx_block16": "float4_e2m1fn_x2",
}
# The flag of SGLang's KV-cache dtype, and the choice a launch of these tests passes with it unless a test says
# otherwise: what the backend writes for a cell whose KV-cache label is fp8 (runtime/sglbench_rules.py
# ``KV_ARGUMENTS``), which the stand-in cell is.
KV_CACHE_FLAG = "--kv-cache-dtype"
FAKE_KV_CACHE_DTYPE = "fp8_e4m3"


def _fake_blocker_variable_is_on() -> bool:
    """FAKE of how SGLang reads the variable of its input blocker: only true and 1 count, in any letter case."""
    return os.environ.get(BLOCKER_ENV, "false").lower() in ("true", "1")


class FakeBaseScheduler:
    """FAKE of SGLang's Scheduler: the attributes the recorder reads and the two methods it wraps.

    ``run_batch`` stamps ``forward_iter`` and ``launch_ts`` on the batch as the stock method does and returns a
    result with a copy event.
    """

    def __init__(self, server_args: _FakeServerArgs, port_args: object) -> None:
        assert port_args == FAKE_PORT_ARGS
        world = server_args.world
        self.fake_world = world
        self.fake_process = world.current_process
        limits = world.limits
        self.page_size = limits.page_size
        self.max_req_input_len = limits.max_req_input_len
        self.max_total_num_tokens = limits.max_total_num_tokens
        self.max_running_requests = limits.max_running_requests
        self.max_prefill_tokens = limits.max_prefill_tokens
        self.chunked_prefill_size = limits.chunked_prefill_size
        self.tp_worker = types.SimpleNamespace(
            model_runner=types.SimpleNamespace(
                decode_cuda_graph_runner=types.SimpleNamespace(capture_bs=list(limits.decode_graph_sizes)),
                prefill_cuda_graph_runner=types.SimpleNamespace(capture_num_tokens=list(limits.prefill_graph_sizes)),
                # SGLang's runner holds the torch dtype it builds the KV pool with, and beside it a string
                # that the recorder must not read.
                kv_cache_dtype=world.fake_kv_pool_dtype(),
                kv_cache_dtype_str="FAKE: the string SGLang keeps beside the dtype",
                # The GPU the runner of this process runs on, which the recorder asks the FAKE torch about.
                gpu_id=FAKE_GPU_ID,
            ),
            # The context length the model worker of this process serves with.
            model_config=types.SimpleNamespace(context_len=_fake_context_length(limits)),
        )
        self.enable_overlap = True
        # Only the process with attention-TP rank 0 reads a request socket: one process without DP attention,
        # one for each attention-DP rank with it.
        self.recv_from_tokenizer = object() if self.fake_process.parallel.attn_tp_rank == 0 else None
        self.disable_radix_cache = False
        self.is_hybrid_swa = False
        self.is_hybrid_ssm = False
        self.max_queued_requests = None
        self.max_new_tokens_limit = None
        self.schedule_policy = "fcfs"
        self.enable_priority_scheduling = False
        self.is_mixed_chunk = False
        self.prefill_decode_interval = 0
        self.prefill_delayer = None
        self.min_free_slots_delayer = None
        self.recv_skipper = None
        # SGLang builds the blocker in every scheduler process, and only when the variable is on at that time.
        self.input_blocker = object() if _fake_blocker_variable_is_on() else None
        self.forward_ct = 0

    def run_batch(self, batch: FakeBatch) -> FakeResult:
        world = self.fake_world
        self.forward_ct += 1
        batch.forward_iter = self.forward_ct
        batch.launch_ts = world.scheduler_seconds()
        world.clock.advance(FAKE_HOST_TICKS)
        return FakeResult(FakeCopyDone(world, world.step_done_ticks))

    def process_batch_result(self, batch: FakeBatch, result: FakeResult) -> None:
        return None


class _FakeHookType(enum.Enum):
    REPLACE = "replace"


def _fake_sglang_modules(world: _FakeWorld) -> dict[str, types.ModuleType]:
    """A FAKE ``sglang`` package tree with only the names ``sglbench_recorder`` and ``sglbench_compat`` import.

    The recorder's names are used in every launch. The names of ``sglbench_compat`` are reached only when a
    test leaves the real compat functions in place.
    """

    def module(name: str, **attributes: object) -> types.ModuleType:
        made = types.ModuleType(name)
        made.__path__ = []  # a package, so that its submodules can be imported
        for key, value in attributes.items():
            setattr(made, key, value)
        return made

    registered: list[tuple] = []

    class FakeHookRegistry:
        """FAKE of SGLang's HookRegistry: it keeps what was registered."""

        @staticmethod
        def register(target: str, hook: object, hook_type: object) -> None:
            registered.append((target, hook, hook_type))

    scheduler_module = module("sglang.srt.managers.scheduler", Scheduler=FakeBaseScheduler)

    def run_scheduler_process(
        server_args,
        port_args,
        gpu_id,
        tp_rank,
        pp_rank,
        dp_rank,
        pipe_writer,
        display_tp_rank=None,
        display_dp_rank=None,
        display_moe_ep_rank=None,
    ):
        """FAKE of SGLang's scheduler entry: apply the class replacement, build the scheduler, report it.

        It takes the seven arguments SGLang's engine passes without DP attention and the three display ranks
        that follow them when the process was started for an attention-DP rank. The real entry then runs the
        event loop for the life of the process. Here the fake engine keeps the scheduler object and calls its
        two batch methods itself.
        """
        world.entry_calls.append((gpu_id, tp_rank, pp_rank, dp_rank))
        world.entry_displays.append((display_tp_rank, display_dp_rank, display_moe_ep_rank))
        stock = scheduler_module.Scheduler
        for target, hook, hook_type in registered:
            assert (target, hook_type) == ("sglang.srt.managers.scheduler.Scheduler", _FakeHookType.REPLACE)
            scheduler_module.Scheduler = hook
        try:
            scheduler = scheduler_module.Scheduler(server_args, port_args)
        finally:
            # The next FAKE process starts with the stock class and an empty registry, as a spawned one does.
            scheduler_module.Scheduler = stock
            registered.clear()
        pipe_writer.send(scheduler)

    scheduler_module.run_scheduler_process = run_scheduler_process

    # -- what sglbench_compat reaches

    def load_plugins() -> None:
        world.note("load_plugins")

    def prepare_server_args(argv):
        """FAKE of the parser of ``sglang serve``: a handful of its flags, among them every flag the backend
        writes for a cell (sglang_backend.py ``render``). An unknown flag exits 2."""
        world.note("prepare_server_args")
        parser = argparse.ArgumentParser(prog="sglang serve (FAKE)")
        parser.add_argument("--model-path", required=True)
        parser.add_argument("--served-model-name")
        parser.add_argument("--tp-size", type=int, default=1)
        parser.add_argument("--ep-size", type=int, default=1)
        parser.add_argument("--attn-dp-size", type=int, default=1)
        parser.add_argument("--page-size", type=int, default=1)
        parser.add_argument("--mem-fraction-static", type=float)
        parser.add_argument(KV_CACHE_FLAG, default="auto", choices=sorted(FAKE_STORED_KV_DTYPES))
        parser.add_argument("--context-length", type=int)
        parser.add_argument("--chunked-prefill-size", type=int)
        parser.add_argument("--max-prefill-tokens", type=int)
        parser.add_argument("--max-running-requests", type=int)
        parser.add_argument("--stream-interval", type=int, default=1)
        parser.add_argument(STREAMING_FLAG, action="store_true")
        parsed = parser.parse_args(argv)
        world.sglang_argv = list(argv)
        # The FAKE engine follows the flags, so a flag that does not reach this parser shows in the run.
        world.use(parsed.page_size, parsed.tp_size, parsed.attn_dp_size)
        world.use_limits(
            context_length=parsed.context_length,
            chunked_prefill_size=parsed.chunked_prefill_size,
            max_prefill_tokens=parsed.max_prefill_tokens,
            max_running_requests=parsed.max_running_requests,
        )
        world.resolved["ep_size"] = parsed.ep_size
        world.resolved["kv_cache_dtype"] = parsed.kv_cache_dtype
        world.resolved["stream_interval"] = parsed.stream_interval
        world.resolved["incremental_streaming_output"] = parsed.incremental_streaming_output
        world.server_args = FakeSglangServerArgs(world, list(argv))
        return world.server_args

    def get_platform():
        world.note("get_platform")
        return types.SimpleNamespace(**world.platform)

    class FakeModelConfig:
        """FAKE of SGLang's ModelConfig: the two Hugging Face configs, here one object, the place the model is
        loaded from and the dtype of its weights."""

        @classmethod
        def from_server_args(cls, server_args):
            assert server_args is world.server_args and server_args.resolved
            world.note("from_server_args")
            config = types.SimpleNamespace(
                vocab_size=FAKE_MODEL_VOCAB_SIZE, architectures=list(FAKE_ARCHITECTURES), **world.experts
            )
            return types.SimpleNamespace(
                hf_config=config,
                hf_text_config=config,
                vocab_size=FAKE_MODEL_VOCAB_SIZE,
                model_path=FAKE_MODEL_PATH,
                dtype=_fake_torch_dtype(FAKE_MODEL_DTYPE),
            )

    class FakeSglangEngine:
        """FAKE of ``sglang.srt.entrypoints.engine.Engine``, the class sglbench_compat subclasses.

        It has the seam (``run_scheduler_process_func``, read through ``self``), an event loop of its own,
        ``async_generate`` in its batch form with a stream of chunks, a tokenizer manager, and ``shutdown``.
        Under DP attention the stream of a batch call has the same form; the FAKE engine behind it deals the
        requests to the ranks.
        """

        run_scheduler_process_func = staticmethod(run_scheduler_process)

        def __init__(self, **kwargs) -> None:
            server_args = kwargs["server_args"]
            assert server_args is world.server_args and server_args.resolved
            world.note("Engine")
            # SGLang takes a loop of its own when none is running.
            self.loop = asyncio.new_event_loop()
            self.fake = _FakeEngine(world, server_args, self.run_scheduler_process_func)
            self.tokenizer_manager = types.SimpleNamespace(
                tokenizer=_FakeTokenizer(world),
                model_config=types.SimpleNamespace(vocab_size=FAKE_MODEL_VOCAB_SIZE),
                # SGLang's note of a stop signal it took for itself, and the watchdog of its child processes.
                gracefully_exit=False,
                _subprocess_watchdog=_FakeWatchdog(world),
            )
            world.stop_flags = self.tokenizer_manager

        async def async_generate(
            self, prompt=None, sampling_params=None, input_ids=None, stream=False, rid=None, **more
        ):
            world.engine_requests.append(
                {"prompt": prompt, "sampling_params": dict(sampling_params), "stream": stream, "more": more}
            )
            assert stream is True
            return self._fake_stream(input_ids, rid, sampling_params["max_new_tokens"])

        async def _fake_stream(self, prompts, rids, max_new_tokens):
            """FAKE stream of a batch call: one chunk per request and output token, requests interleaved."""
            fault = world.call_faults.get(_FakeCall(prompts, rids, max_new_tokens, None, []).key, "").partition("@")[0]
            if fault == "sglang_exit":
                # FAKE of SGLang after SIGTERM: a task of its own on the loop ends the process with sys.exit(0).
                async def fake_sigterm_watchdog() -> None:
                    sys.exit(0)

                world.tasks.append(self.loop.create_task(fake_sigterm_watchdog()))
                await asyncio.sleep(0)
            responses = self.fake.fake_generate(prompts, rids, max_new_tokens, None)
            for step in range(1, max_new_tokens + 1):
                for index, response in enumerate(responses):
                    finish = None
                    if step == max_new_tokens:
                        finish = {"type": "length", "length": max_new_tokens}
                    meta_info = {
                        "id": response["rid"],
                        "finish_reason": finish,
                        "prompt_tokens": response["prompt_tokens"],
                        "cached_tokens": response["cached_tokens"],
                        "completion_tokens": step,
                        "num_retractions": 0,
                    }
                    # SGLang sets the key in every chunk: the rank under DP attention, None without a DP
                    # controller.
                    meta_info["dp_rank"] = response["dp_rank"]
                    yield {"index": index, "text": "", "output_ids": [step - 1], "meta_info": meta_info}

        def get_all_child_pids(self) -> list[int]:
            return [process.pid for process in world.processes]

        def shutdown(self) -> None:
            world.shutdowns += 1
            world.note("Engine.shutdown")
            # Not SGLang's doing, only tidiness of the fake: what a stop left on the loop is cancelled, and the
            # loop is closed.
            pending = asyncio.all_tasks(self.loop)
            for task in pending:
                task.cancel()
            if pending:
                self.loop.run_until_complete(asyncio.wait(pending))
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            self.loop.close()

    hook_registry = module("sglang.srt.plugins.hook_registry", HookRegistry=FakeHookRegistry, HookType=_FakeHookType)
    plugins = module("sglang.srt.plugins", hook_registry=hook_registry, load_plugins=load_plugins)
    schedule_policy = module("sglang.srt.managers.schedule_policy", _IS_HIP=False)
    managers = module("sglang.srt.managers", scheduler=scheduler_module, schedule_policy=schedule_policy)
    runtime_context = module(
        "sglang.srt.runtime_context", get_parallel=lambda: world.current_process.parallel, get_platform=get_platform
    )
    server_args_module = module("sglang.srt.server_args", prepare_server_args=prepare_server_args)
    overrides = module("sglang.srt.arg_groups.overrides", resolving_view=_FakeResolvingView)
    arg_groups = module("sglang.srt.arg_groups", overrides=overrides)
    model_config = module("sglang.srt.configs.model_config", ModelConfig=FakeModelConfig)
    configs = module("sglang.srt.configs", model_config=model_config)
    engine_module = module("sglang.srt.entrypoints.engine", Engine=FakeSglangEngine)
    entrypoints = module("sglang.srt.entrypoints", engine=engine_module)
    srt = module(
        "sglang.srt",
        managers=managers,
        plugins=plugins,
        runtime_context=runtime_context,
        server_args=server_args_module,
        arg_groups=arg_groups,
        configs=configs,
        entrypoints=entrypoints,
    )
    version = module("sglang.version", __version__=world.version, __version_tuple__=FAKE_VERSION_TUPLE)
    top = module("sglang", srt=srt, version=version, __version__=world.version)
    made_modules = (
        top,
        version,
        srt,
        managers,
        scheduler_module,
        schedule_policy,
        runtime_context,
        plugins,
        hook_registry,
        server_args_module,
        arg_groups,
        overrides,
        configs,
        model_config,
        entrypoints,
        engine_module,
    )
    return {made.__name__: made for made in made_modules}


class _FakeWatchdog:
    """FAKE of SGLang's watchdog of its child processes: it notes that it was stopped."""

    def __init__(self, world: _FakeWorld) -> None:
        self.world = world

    def stop(self) -> None:
        self.world.note("watchdog.stop")


class FakeSglangServerArgs:
    """FAKE of SGLang's ServerArgs: the operator's input as fields, and what resolution declared beside them.

    As in SGLang, resolution writes no field. ``device`` and ``prefill_decode_interval`` stay None, as the
    operator left them, and their resolved values are only in ``declared``.
    """

    def __init__(self, world: _FakeWorld, argv: list[str]) -> None:
        self.world = world
        self.argv = argv
        self.resolved = False
        self.declared: dict = {}
        self.fields = {**world.resolved, "device": None, "prefill_decode_interval": None}

    def __getattr__(self, name: str) -> object:
        fields = self.__dict__.get("fields", {})
        if name not in fields:
            raise AttributeError(f"'FakeSglangServerArgs' object has no attribute {name!r}")
        return fields[name]

    def resolve_once(self) -> None:
        self.world.note("resolve_once")
        if not self.resolved:
            # FAKE of a per-model override: it declares its fields over the operator's input.
            self.world.resolved.update(self.world.overrides)
            declared = ("device", "prefill_decode_interval", *self.world.overrides)
            self.declared = {name: self.world.resolved[name] for name in declared}
            self.resolved = True

    def resolved_dict(self) -> dict:
        self.world.note("resolved_dict")
        return {**self.fields, **self.declared, "custom_sigquit_handler": _fake_limits}


class _FakeResolvingView:
    """FAKE of SGLang's resolving view: a declared value first, the field of the record otherwise."""

    def __init__(self, server_args: FakeSglangServerArgs) -> None:
        object.__setattr__(self, "_server_args", server_args)

    def __getattr__(self, name: str) -> object:
        server_args = object.__getattribute__(self, "_server_args")
        if name in server_args.declared:
            return server_args.declared[name]
        return getattr(server_args, name)


class _FakeTokenizer:
    """FAKE of the tokenizer SGLang serves with: the four attributes sglbench_compat reads and the batch call.

    The batch call turns every word of a text into one FAKE id inside the token range of the prompts. Three
    written forms stand for tokens outside it, as a real tokenizer gives the id of a special token for its
    written form inside a text: ``<FAKE-special>`` and ``<FAKE-added>``, whose ids the FAKE model counts, and
    ``<FAKE-beyond>``, whose id is the first one the FAKE model does not count.
    """

    vocab_size = FAKE_VOCABULARY["size"]
    all_special_ids = (0, 1, 2)
    additional_stop_token_ids = frozenset({59_999})

    def __init__(self, world: _FakeWorld | None = None) -> None:
        self.world = world

    def get_added_vocab(self) -> dict:
        return {"<FAKE added a>": 50_000, "<FAKE added b>": 50_001, "<FAKE special>": 2}

    @staticmethod
    def fake_id(word: str) -> int:
        if word == "<FAKE-special>":
            return 2
        if word == "<FAKE-added>":
            return 50_000
        if word == "<FAKE-beyond>":
            return FAKE_MODEL_VOCAB_SIZE
        return 100 + int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % 49_000

    def __call__(self, texts, add_special_tokens=True) -> dict:
        assert add_special_tokens is False, "the benchmark asks for no BOS or EOS around a text"
        world = self.world
        if world is not None:
            world.tokenizer_batches.append(list(texts))
            world.note("tokenizer")
        return {"input_ids": [[self.fake_id(word) for word in text.split()] for text in texts]}


# ---------------------------------------------------------------------------------------------------------------
# FAKE compat side: server arguments, resolved view, engine
# ---------------------------------------------------------------------------------------------------------------


class _FakeServerArgs:
    """FAKE of SGLang's ServerArgs record: what the fake parser was given."""

    def __init__(self, world: _FakeWorld, argv: list[str]) -> None:
        self.world = world
        self.argv = argv


class _FakeView:
    """FAKE of SGLang's view of the resolved arguments: a field is an attribute, any other name raises."""

    def __init__(self, fields: dict) -> None:
        object.__setattr__(self, "_fields", fields)

    def __getattr__(self, name: str) -> object:
        fields = object.__getattribute__(self, "_fields")
        if name not in fields:
            raise AttributeError(f"'FakeServerArgs' object has no attribute {name!r}")
        return fields[name]


@dataclasses.dataclass
class _FakeCall:
    """One call the launcher's engine adapter made through ``generate_batch``."""

    prompts: list[list[int]]
    rids: list[str]
    max_new_tokens: int
    timeout_seconds: object
    # The modes of the FAKE batches attention-DP rank 0 ran for the call; without DP attention that is all.
    modes: list[str]
    # The attention-DP rank each request ran on, and the modes of the FAKE batches each rank ran for the call.
    ranks: list[int] = dataclasses.field(default_factory=list)
    rank_modes: list[list[str]] = dataclasses.field(default_factory=list)

    @property
    def key(self) -> tuple[int, str, int]:
        parts = content.parse_request_id(self.rids[0])
        return parts["benchmark_id"], parts["stage"], parts["attempt"]


# FAKE: how far the context length of a FAKE scheduler process lies above its input limit, in tokens.
FAKE_CONTEXT_HEADROOM = 6


def _fake_context_length(limits: grid.Limits) -> int:
    """The FAKE context length a FAKE scheduler process reports beside its limits: six tokens above its input
    limit. The number is typed here; it says nothing about how SGLang derives one from the other."""
    return limits.max_req_input_len + FAKE_CONTEXT_HEADROOM


def _fake_limits(page_size: int) -> grid.Limits:
    """Small FAKE limits that grow with the page size and admit the 256-token warm-up prompt.

    They are the limits of one scheduler, so under DP attention of one attention-DP rank: every FAKE rank
    reports the same record.
    """
    unit = grid.cached_unit(page_size)
    return grid.Limits(
        page_size=page_size,
        max_req_input_len=8 * unit + 300,
        max_total_num_tokens=grid.floor_pages(24 * unit + 800, page_size),
        max_running_requests=9,
        max_prefill_tokens=5 * unit,
        chunked_prefill_size=6 * unit,
        decode_graph_sizes=(1, 2, 4, 8),
        prefill_graph_sizes=(4, 8, 16, 32, 64),
    )


class _FakeWorld:
    """Everything FAKE of one launch, and a note of what the launcher did with it."""

    def __init__(self, page_size: int = 1, tp_size: int = 1, dp_size: int = 1) -> None:
        self.clock = _FakeClock()
        self.limits = _fake_limits(page_size)
        # The number of FAKE scheduler processes, and the number of attention-DP ranks they form.
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.version = FAKE_SGLANG_VERSION
        self.resolved = {**FAKE_RESOLVED_ARGUMENTS, "tp_size": tp_size, "attn_dp_size": dp_size}
        self.platform = {"is_cuda": True, "is_hip": False}
        # FAKE of an override of SGLang's resolution: the fields it declares over the operator's input, as
        # SGLang's per-model overrides do. The FAKE model of most tests has none.
        self.overrides: dict = {}
        self.experts: dict = {}
        self.vocabulary = {"size": FAKE_VOCABULARY["size"], "excluded": list(FAKE_VOCABULARY["excluded"])}
        # FAKE resolved dict with values JSON cannot hold, as SGLang's can have.
        self.resolved_dict = {
            "model_path": "fake/dense-model",
            "page_size": page_size,
            "tp_size": tp_size,
            "custom_sigquit_handler": _fake_limits,
            "ranks": (0, 1),
            "nested": {"ratio": float("inf"), 3: "FAKE value under a key that is not text"},
        }
        # The names of the compat functions in the order they were called, with "write" and "sleep" between.
        self.events: list[str] = []
        # Compat function name -> exception it raises, or callable it runs first.
        self.raises: dict[str, BaseException] = {}
        self.hooks: dict[str, object] = {}
        # (benchmark id, stage, attempt) of an engine call -> what the FAKE engine does in it.
        self.call_faults: dict[tuple, str] = {}
        # The dtype every FAKE scheduler process builds its KV pool with. None: the one the FAKE rule gives for
        # the resolved ``kv_cache_dtype``. A test puts a FAKE dtype here for an engine that stores another one.
        self.kv_pool_dtype: object | None = None
        self.sglang_takes_sigterm = False
        # What holds SGLang's note of a stop signal it took for itself, once an engine is built.
        self.stop_flags: object = None
        self.sglang_sigterm_notes: list[int] = []
        # The texts of every batch call of the FAKE tokenizer.
        self.tokenizer_batches: list[list[str]] = []

        self.sglang_argv: list[str] | None = None
        self.server_args: object = None
        # What reached the FAKE engine class of the FAKE sglang package, call by call.
        self.engine_requests: list[dict] = []
        self.tasks: list = []
        self.entry: object = None
        self.entry_calls: list[tuple] = []
        # The three display ranks each call of the entry carried after its seven arguments, or three None.
        self.entry_displays: list[tuple] = []
        self.processes: list[_FakeProcess] = []
        self.current_process: _FakeProcess | None = None
        self.schedulers: list = []
        self.calls: list[_FakeCall] = []
        # FAKE scheduler steps so far. Every FAKE scheduler process runs one batch in each of them.
        self.batches_run = 0
        # One FAKE prefix cache for each attention-DP rank.
        self.caches = [PageCacheModel(page_size) for _rank in range(dp_size)]
        # FAKE of the counter of SGLang's DP controller: the rank the next request without a rank goes to.
        self.round_robin = 0
        self.gpu_free_ticks = 0
        self.step_done_ticks = 0
        self.shutdowns = 0

    def note(self, name: str) -> None:
        """Note a call among the events, run the hook a test put on it, raise the error a test put on it."""
        self.events.append(name)
        hook = self.hooks.get(name)
        if hook is not None:
            hook()
        if name in self.raises:
            raise self.raises[name]

    def use(self, page_size: int, tp_size: int, dp_size: int = 1) -> None:
        """Make the FAKE engine one with this page size, this many scheduler processes and this many ranks."""
        self.limits = _fake_limits(page_size)
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.caches = [PageCacheModel(page_size) for _rank in range(dp_size)]
        self.resolved["tp_size"] = tp_size
        self.resolved["attn_dp_size"] = dp_size

    def use_limits(
        self,
        *,
        context_length: int | None = None,
        chunked_prefill_size: int | None = None,
        max_prefill_tokens: int | None = None,
        max_running_requests: int | None = None,
    ) -> None:
        """Make the FAKE limits of a rank follow the limit flags of SGLang's command; None is a flag not given.

        FAKE of what SGLang makes of the four flags for one attention-DP rank. The chunk of a prefill batch
        and the running requests are the flag divided by the number of attention-DP ranks, and the token
        bound of a prefill batch is the flag as it is: the division the backend writes its arguments for
        (sglang_backend.py ``render``, the note on the limits of one rank). The input limit lies below the
        context length by the FAKE distance of ``_fake_context_length``.
        """
        changes: dict[str, int] = {}
        if context_length is not None:
            changes["max_req_input_len"] = context_length - FAKE_CONTEXT_HEADROOM
        if chunked_prefill_size is not None:
            changes["chunked_prefill_size"] = chunked_prefill_size // self.dp_size
        if max_prefill_tokens is not None:
            changes["max_prefill_tokens"] = max_prefill_tokens
        if max_running_requests is not None:
            changes["max_running_requests"] = max_running_requests // self.dp_size
        self.limits = dataclasses.replace(self.limits, **changes)

    def fake_kv_pool_dtype(self) -> object:
        """The FAKE dtype a FAKE scheduler process holds for its KV pool (``FAKE_STORED_KV_DTYPES``)."""
        if self.kv_pool_dtype is not None:
            return self.kv_pool_dtype
        return _fake_torch_dtype(FAKE_STORED_KV_DTYPES[self.resolved["kv_cache_dtype"]])

    def fake_eviction(self, rank: int) -> None:
        """FAKE fault: the engine needed room and dropped every cache entry of one attention-DP rank."""
        self.caches[rank] = PageCacheModel(self.limits.page_size)

    # -- FAKE clocks

    def scheduler_seconds(self) -> float:
        """The FAKE monotonic clock of the FAKE scheduler process that is running now."""
        return (self.clock.ticks + self.current_process.clock_offset_ticks) / TICKS_PER_SECOND

    def fake_sglang_sigterm_handler(self, signum: int, _frame: object) -> None:
        """FAKE of the handler SGLang puts on SIGTERM after its first request: it only notes the signal."""
        self.sglang_sigterm_notes.append(signum)


class _FakePipeWriter:
    def __init__(self) -> None:
        self.sent: list = []

    def send(self, message: object) -> None:
        self.sent.append(message)


def _fake_step_tokens(batch: dict) -> int:
    """What SGLang counts for one rank in one step: computed tokens, decoding requests, or 0 for an idle rank."""
    if batch["mode"] == "EXTEND":
        return sum(batch["extend_lens"])
    return len(batch["rids"]) if batch["mode"] == "DECODE" else 0


# The key of a FAKE batch that marks a decode step the FAKE engine ran as an extend batch. It is no field of
# SGLang's batch.
FAKE_DECODE_STEP = "fake_decode_step"


class _FakeEngine:
    """Stands in for SGLang's engine and its scheduler processes. Everything it reports is FAKE.

    With ``world.dp_size`` above 1 it is an engine with DP attention; the module docstring says what that
    fakes. A fault of ``world.call_faults`` that is about one attention-DP rank names it, ``"evict@1"``.
    """

    def __init__(self, world: _FakeWorld, server_args: _FakeServerArgs, scheduler_entry) -> None:
        self.world = world
        world.entry = scheduler_entry
        world.stop_flags = types.SimpleNamespace(gracefully_exit=False)
        writer = _FakePipeWriter()
        dp_size = world.dp_size
        # SGLang: a rank has tp_size // attn_dp_size scheduler processes, and the TP rank of a process says
        # which rank it belongs to and which place it has inside it.
        assert world.tp_size % dp_size == 0, "FAKE of SGLang's own refusal: tp_size is no multiple of attn_dp_size"
        processes_per_rank = world.tp_size // dp_size
        expert_groups = world.resolved.get("ep_size")
        expert_groups = expert_groups if type(expert_groups) is int and 0 < expert_groups <= world.tp_size else 1
        for tp_rank in range(world.tp_size):
            dp_rank = tp_rank // processes_per_rank
            parallel = types.SimpleNamespace(
                tp_size=world.tp_size,
                pp_size=1,
                attn_dp_size=dp_size,
                attn_dp_enabled=dp_size > 1,
                attn_tp_rank=tp_rank % processes_per_rank,
                attn_cp_rank=0,
                attn_dp_rank=dp_rank,
                pp_rank=0,
                pp_max_micro_batch_size=world.limits.max_running_requests,
            )
            # Every FAKE process has a clock origin of its own, as the monotonic clocks of real processes do.
            offset = (tp_rank + 1) * 1000 * TICKS_PER_SECOND
            process = _FakeProcess(tp_rank, FAKE_FIRST_PID + tp_rank, offset, parallel, dp_rank)
            world.processes.append(process)
            world.current_process = process
            if dp_size > 1:
                # Under DP attention SGLang starts the entry in a scheduler process with ten positional
                # arguments: the DP rank in the place of None, and after the pipe the three ranks it shows in
                # its log lines.
                expert_rank = tp_rank // (world.tp_size // expert_groups)
                scheduler_entry(
                    server_args, FAKE_PORT_ARGS, tp_rank, tp_rank, 0, dp_rank, writer, tp_rank, dp_rank, expert_rank
                )
            else:
                # SGLang's engine passes seven positional arguments when no DP controller is in the way:
                # server_args, port_args, gpu_id, tp_rank, pp_rank, dp_rank (None) and the pipe writer.
                scheduler_entry(server_args, FAKE_PORT_ARGS, tp_rank, tp_rank, 0, None, writer)
        world.schedulers = list(writer.sent)

    # -- the FAKE scheduler loop

    def _fake_batches(self, rids: list[str], prompts: list[list[int]], cached: list[int], output_tokens: int) -> list:
        """Extend batches filled up to the chunk budget, then one decode batch for every further output token.

        A request is charged its uncached tokens rounded up to whole pages. A request that does not fit what is
        left of the budget is cut: the part that fits goes into this batch and the rest into the next ones. A
        rank that got no request of a call forms no batch.
        """
        page, chunk = self.world.limits.page_size, self.world.limits.chunked_prefill_size
        batches: list[dict] = []
        current = {"mode": "EXTEND", "rids": [], "prefix_lens": [], "extend_lens": []}
        room = chunk
        for rid, prompt, hit in zip(rids, prompts, cached, strict=True):
            done = hit
            while done < len(prompt):
                left = len(prompt) - done
                part = left if grid.ceil_pages(left, page) <= room else grid.floor_pages(room, page)
                if part:
                    current["rids"].append(rid)
                    current["prefix_lens"].append(done)
                    current["extend_lens"].append(part)
                    done += part
                    room -= grid.ceil_pages(part, page)
                if done < len(prompt):
                    assert current["rids"], "FAKE limits with a chunk budget below one page"
                    batches.append(current)
                    current = {"mode": "EXTEND", "rids": [], "prefix_lens": [], "extend_lens": []}
                    room = chunk
        if current["rids"]:
            batches.append(current)
        if rids:
            batches.extend({"mode": "DECODE", "rids": list(rids)} for _step in range(output_tokens - 1))
        return batches

    def _fake_decode_to_extend(self, rank_batches: list[list[dict]], prompt_tokens: dict[str, int]) -> None:
        """FAKE of what SGLang does to a rank that decodes in a step in which another rank extends.

        Under DP attention SGLang turns such a decode batch into an extend batch, unless a rank idles in the
        step (srt/managers/scheduler_components/dp_attn.py
        ``SchedulerDPAttnAdapter.maybe_convert_decode_to_extend``). The batch keeps its requests and its token
        count of the step. Its mode becomes ``EXTEND``, every request computes one token after everything it
        holds so far, and ``extend_num_tokens`` is the number of requests (srt/managers/schedule_batch.py
        ``ScheduleBatch.convert_decode_to_extend``). SGLang does it only when every rank reports that its
        prefill graphs can replay the step (the vote in ``prepare_mlp_sync_batch_raw``); FAKE: every rank
        reports that they can, for every step alike. Read in the source at both tags; no engine showed such a
        batch.

        The batches are changed in place, so that the modes a test reads off a call are the ones the FAKE
        schedulers ran. Without DP attention nothing is changed.
        """
        if self.world.dp_size == 1:
            return
        for step in range(max(len(batches) for batches in rank_batches)):
            row = [batches[step] if step < len(batches) else {"mode": "IDLE", "rids": []} for batches in rank_batches]
            modes = {batch["mode"] for batch in row}
            if "EXTEND" not in modes or "IDLE" in modes:
                continue
            for batches, batch in zip(rank_batches, row, strict=True):
                if batch["mode"] != "DECODE":
                    continue
                # The decode step with zero-based index i reads the prompt and the i output tokens before it.
                steps_before = [
                    earlier["mode"] == "DECODE" or FAKE_DECODE_STEP in earlier for earlier in batches[:step]
                ]
                done = sum(steps_before)
                rids = list(batch["rids"])
                batches[step] = {
                    "mode": "EXTEND",
                    "rids": rids,
                    "prefix_lens": [prompt_tokens[rid] + done for rid in rids],
                    "extend_lens": [1] * len(rids),
                    FAKE_DECODE_STEP: True,
                }

    def _run_batches(self, rank_batches: list[list[dict]], stage: str) -> None:
        """Run the FAKE batches of one call, step by step, in the order of the overlap loop.

        ``rank_batches`` holds the batches of every attention-DP rank. In one step every rank runs its next
        batch, or an idle one when it has none left, on each of its FAKE scheduler processes. In one pass
        SGLang's overlap loop runs the next batch first and processes the result of the batch before it
        second. The result is processed on a copy of the batch.
        """
        world = self.world
        size = world.dp_size
        waiting: list = [None] * len(world.schedulers)
        last_extend: list[dict] = [{} for _rank in range(size)]
        decode_steps = [0] * size
        for step in range(max(len(batches) for batches in rank_batches)):
            row = []
            ticks = 0
            for rank, batches in enumerate(rank_batches):
                batch = batches[step] if step < len(batches) else {"mode": "IDLE", "rids": []}
                row.append(batch)
                if batch["mode"] == "EXTEND":
                    computed = sum(batch["extend_lens"])
                    rank_ticks = FAKE_EXTEND_BASE_TICKS + computed
                    rank_ticks += FAKE_WARM_SHOT_EXTRA_TICKS if stage == "warm" else 0
                    # A decode step that runs as an extend batch gets its three extend fields anew, as SGLang
                    # binds them anew on the batch object, and the decode batches after it carry those.
                    last_extend[rank] = {
                        "extend_num_tokens": computed,
                        "prefix_lens": list(batch["prefix_lens"]),
                        "extend_lens": list(batch["extend_lens"]),
                    }
                    decode_steps[rank] += 1 if FAKE_DECODE_STEP in batch else 0
                elif batch["mode"] == "DECODE":
                    tenths = FAKE_DECODE_STEP_TENTHS[decode_steps[rank] % len(FAKE_DECODE_STEP_TENTHS)]
                    rank_ticks = (FAKE_DECODE_BASE_TICKS + len(batch["rids"])) * tenths
                    decode_steps[rank] += 1
                else:
                    rank_ticks = 0  # a FAKE idle batch has no work of its own
                # The ranks run a step together: it takes as long as the slowest of them.
                ticks = max(ticks, rank_ticks)
            # Under DP attention every batch of a step carries what every rank runs in it.
            tokens = [_fake_step_tokens(batch) for batch in row] if size > 1 else None
            # FAKE GPU: it runs one step after the other.
            world.step_done_ticks = world.gpu_free_ticks = max(world.gpu_free_ticks, world.clock.ticks) + ticks
            world.batches_run += 1
            queued = []
            for scheduler in world.schedulers:
                world.current_process = scheduler.fake_process
                rank = scheduler.fake_process.dp_rank
                batch = row[rank]
                # A decode batch still carries the extend fields of the extend batch its object came from.
                fake_batch = FakeBatch(
                    reqs=[FakeRequest(rid) for rid in batch["rids"]],
                    forward_mode=FakeForwardMode[batch["mode"]],
                    global_num_tokens=None if tokens is None else list(tokens),
                    **last_extend[rank],
                )
                # As in SGLang's loop: the batch is run first, and the copy is taken after that.
                result = scheduler.run_batch(fake_batch)
                queued.append((fake_batch.copy(), result))
            for index, scheduler in enumerate(world.schedulers):
                if waiting[index] is not None:
                    world.current_process = scheduler.fake_process
                    scheduler.process_batch_result(*waiting[index])
            waiting = queued
        for index, scheduler in enumerate(world.schedulers):
            if waiting[index] is not None:
                world.current_process = scheduler.fake_process
                scheduler.process_batch_result(*waiting[index])

    # -- the call

    def fake_generate(self, prompts, rids, max_new_tokens, timeout_seconds) -> list[dict]:
        """Answer one batch call: one dict per request, in input order, as ``generate_batch`` returns them."""
        world = self.world
        call = _FakeCall([list(prompt) for prompt in prompts], list(rids), max_new_tokens, timeout_seconds, [])
        world.calls.append(call)
        if world.sglang_takes_sigterm and len(world.calls) == 1:
            # FAKE of what SGLang does at its first request: it puts a handler of its own on SIGTERM.
            signal.signal(signal.SIGTERM, world.fake_sglang_sigterm_handler)
        fault, _, named_rank = world.call_faults.get(call.key, "").partition("@")
        if fault == "sigterm":
            _deliver(signal.SIGTERM)
        if fault == "engine_error":
            raise compat.EngineCallError("FAKE: the engine call timed out")
        if fault == "sigterm_swallowed":
            # FAKE of library code that catches every exception: the launcher's handler notes the signal and
            # raises its stop, and the call swallows the stop and fails with an error of its own.
            try:
                _deliver(signal.SIGTERM)
            except BaseException as stop:
                raise compat.EngineCallError("FAKE: the engine call was interrupted") from stop
        if fault == "evict":
            world.fake_eviction(int(named_rank))
        if fault == "sglang_flag":
            # FAKE of the handler SGLang puts on a stop signal: it notes the signal, and the call goes on.
            world.stop_flags.gracefully_exit = True

        # FAKE placement. The call names no rank, so each request goes to the next rank in turn, from where
        # the request before it left off. Without DP attention that is rank 0 for all.
        size = world.dp_size
        call.ranks = [(world.round_robin + index) % size for index in range(len(call.rids))]
        world.round_robin = (world.round_robin + len(call.rids)) % size
        # A call is one batch of arrivals: every request is matched against the cache of its rank before any
        # is stored.
        cached = [world.caches[rank].cached(prompt) for rank, prompt in zip(call.ranks, call.prompts, strict=True)]
        rank_batches = []
        for rank in range(size):
            mine = [index for index, ran_on in enumerate(call.ranks) if ran_on == rank]
            rank_batches.append(
                self._fake_batches(
                    [call.rids[index] for index in mine],
                    [call.prompts[index] for index in mine],
                    [cached[index] for index in mine],
                    max_new_tokens,
                )
            )
        self._fake_decode_to_extend(
            rank_batches, {rid: len(prompt) for rid, prompt in zip(call.rids, call.prompts, strict=True)}
        )
        call.modes.extend(batch["mode"] for batch in rank_batches[0])
        call.rank_modes = [[batch["mode"] for batch in batches] for batches in rank_batches]
        self._run_batches(rank_batches, call.key[1])
        for rank, prompt in zip(call.ranks, call.prompts, strict=True):
            # A finished request stores its prompt and the generated tokens that have KV: all but the last.
            # The FAKE output tokens are negative numbers, so they equal no token id: not an allocated one, not
            # a seeded one and not an id of a text, which the pool keeps from 0 upwards.
            world.caches[rank].finish_prefill([*prompt, *range(-1, -max_new_tokens, -1)])
        if fault == "deadline":
            world.clock.advance(FAKE_TIMEOUT_SECONDS * TICKS_PER_SECOND)
        return [
            {
                "rid": rid,
                "prompt_tokens": len(prompt),
                "cached_tokens": hit,
                "completion_tokens": max_new_tokens,
                "finish_type": "length",
                "num_retractions": 0,
                # Under DP attention an answer names the rank its request ran on; without it SGLang reports
                # none.
                "dp_rank": rank if size > 1 else None,
            }
            for rid, prompt, hit, rank in zip(call.rids, call.prompts, cached, call.ranks, strict=True)
        ]


def _deliver(signum: int) -> None:
    """Send a real signal to the test process, but never one that would end it or interrupt pytest."""
    handler = signal.getsignal(signum)
    harmless = handler is signal.SIG_IGN or (callable(handler) and handler is not signal.default_int_handler)
    assert harmless, f"{signal.Signals(signum).name} has no handler of the launcher: {handler!r}"
    signal.raise_signal(signum)


def _install_fakes(monkeypatch, world: _FakeWorld, *, real_compat: bool = False, fake_pids: bool = False) -> None:
    """Put the FAKE clock, the FAKE torch and the FAKE ``sglang`` package in place and, unless told not to,
    FAKE compat functions.

    With ``real_compat`` the functions of ``sglbench_compat`` stay the real ones and reach the FAKE ``sglang``
    package; no module of the benchmark is replaced then.
    """
    step = world.note

    def sglang_version() -> str:
        step("sglang_version")
        return world.version

    def build_facts() -> dict:
        step("build_facts")
        return {"version_tuple": list(FAKE_VERSION_TUPLE)}

    def load_plugins() -> None:
        step("load_plugins")

    def parse_server_args(argv):
        step("parse_server_args")
        world.sglang_argv = list(argv)
        # FAKE parser: the one flag the launcher adds decides the field it stands for, and so does the flag
        # of the KV-cache dtype, which is ``auto`` without it as in SGLang.
        world.resolved["incremental_streaming_output"] = STREAMING_FLAG in argv
        if KV_CACHE_FLAG in argv:
            world.resolved["kv_cache_dtype"] = argv[argv.index(KV_CACHE_FLAG) + 1]
        world.server_args = _FakeServerArgs(world, list(argv))
        return world.server_args

    def resolve(server_args):
        assert server_args is world.server_args
        step("resolve")
        # FAKE of SGLang's resolution: an override decides over the operator's input.
        world.resolved.update(world.overrides)
        return _FakeView(world.resolved)

    def resolved_dict(server_args):
        assert server_args is world.server_args
        step("resolved_dict")
        return world.resolved_dict

    def platform_facts() -> dict:
        step("platform_facts")
        return dict(world.platform)

    def model_expert_keys(server_args) -> dict:
        assert server_args is world.server_args
        step("model_expert_keys")
        return dict(world.experts)

    def model_facts(server_args) -> dict:
        assert server_args is world.server_args
        step("model_facts")
        return {
            "path": FAKE_MODEL_PATH,
            "architectures": list(FAKE_ARCHITECTURES),
            "dtype": f"torch.{FAKE_MODEL_DTYPE}",
            "has_expert_layers": bool(world.experts),
        }

    def build_engine(server_args, scheduler_entry):
        assert server_args is world.server_args
        step("build_engine")
        return _FakeEngine(world, server_args, scheduler_entry)

    def generate_batch(engine, prompts, rids, max_new_tokens, timeout_seconds):
        assert isinstance(engine, _FakeEngine)
        return engine.fake_generate(prompts, rids, max_new_tokens, timeout_seconds)

    def vocabulary(engine) -> dict:
        assert isinstance(engine, _FakeEngine)
        step("vocabulary")
        return {key: (list(value) if isinstance(value, list) else value) for key, value in world.vocabulary.items()}

    def model_vocabulary_size(engine) -> int:
        assert isinstance(engine, _FakeEngine)
        step("model_vocabulary_size")
        return FAKE_MODEL_VOCAB_SIZE

    def encode_texts(engine, texts):
        assert isinstance(engine, _FakeEngine)
        step("encode_texts")
        return _FakeTokenizer(world)(texts, add_special_tokens=False)["input_ids"]

    def tokenizer_class(engine) -> str:
        assert isinstance(engine, _FakeEngine)
        step("tokenizer_class")
        return "fake_tokenizers.FakeTokenizer"

    def stop_requested(engine) -> bool:
        # Asked after every engine call, so it is not noted among the events.
        assert isinstance(engine, _FakeEngine)
        return world.stop_flags.gracefully_exit

    def stop_subprocess_watchdog(engine) -> bool:
        assert isinstance(engine, _FakeEngine)
        step("stop_subprocess_watchdog")
        return True

    def shutdown(engine) -> None:
        assert isinstance(engine, _FakeEngine)
        world.shutdowns += 1
        step("shutdown")

    fakes = (
        sglang_version,
        build_facts,
        load_plugins,
        parse_server_args,
        resolve,
        resolved_dict,
        platform_facts,
        model_expert_keys,
        model_facts,
        build_engine,
        generate_batch,
        vocabulary,
        model_vocabulary_size,
        encode_texts,
        tokenizer_class,
        stop_requested,
        stop_subprocess_watchdog,
        shutdown,
    )
    assert [fake.__name__ for fake in fakes] == list(REAL_COMPAT)
    if not real_compat:
        for fake in fakes:
            # A fake takes the arguments of the function it stands for, by the same names.
            real = REAL_COMPAT[fake.__name__]
            assert list(inspect.signature(fake).parameters) == list(inspect.signature(real).parameters)
            monkeypatch.setattr(compat, fake.__name__, fake)

    def sleep(seconds: float) -> None:
        world.events.append("sleep")
        world.clock.sleep(seconds)

    def monotonic() -> float:
        if "clock" not in world.events:
            # The first reading of the launcher's clock is noted among the events.
            world.events.append("clock")
        return world.clock.monotonic()

    # The launcher and the drivers read the fake clock in the place of time.monotonic and time.sleep. The
    # shared driver also reads the wall clock from its ``time``, which stays the real one. The recorder reads
    # the clock of the FAKE scheduler process that is running.
    monkeypatch.setattr(launcher, "time", types.SimpleNamespace(monotonic=monotonic, sleep=sleep))
    wall = {name: getattr(core_driver.time, name) for name in ("strftime", "gmtime")}
    monkeypatch.setattr(core_driver, "time", types.SimpleNamespace(monotonic=monotonic, sleep=sleep, **wall))
    monkeypatch.setattr(recorder, "time", types.SimpleNamespace(monotonic=world.scheduler_seconds))
    if fake_pids or world.tp_size > 1:
        # Two recorder objects in one process would share a process id and so a log file. Each FAKE scheduler
        # process gets a FAKE id; the recorder sees it through a stand-in for the ``os`` module.
        fake_os = types.SimpleNamespace(environ=os.environ, path=os.path, getpid=lambda: world.current_process.pid)
        monkeypatch.setattr(recorder, "os", fake_os)
    # The recorder takes torch from ``sys.modules`` for the header's ``host``; the FAKE one stands there.
    monkeypatch.setitem(sys.modules, "torch", FakeTorch())
    for name, made in _fake_sglang_modules(world).items():
        monkeypatch.setitem(sys.modules, name, made)

    if real_compat:
        return

    # Not a fake: the real writer of the result files, with a note of when it ran.
    def noted_write(output_path, rank_payloads, backend_rules):
        world.events.append("write")
        return REAL_WRITE_RESULTS(output_path, rank_payloads, backend_rules)

    monkeypatch.setattr(core_artifact, "write_results", noted_write)


# ---------------------------------------------------------------------------------------------------------------
# Launching
# ---------------------------------------------------------------------------------------------------------------


def _refuse_the_network(*args, **kwargs):
    raise AssertionError(f"a test tried to open a connection: urlopen{args!r}")


@pytest.fixture(autouse=True)
def _process_state(monkeypatch, tmp_path):
    """Every test starts without the variables the launcher records or reads and gets its signal handlers back.

    No test may reach the network or write outside pytest's temporary directory. ``urlopen`` is a refusal
    unless a test puts a FAKE response in its place, HF_HOME is unset, and the default cache directory of the
    dataset lies in the temporary directory.
    """
    for name in list(os.environ):
        if name.startswith(("DYN_", "SGLANG_", "SGL_", "FPM_", "AISIM_SGLBENCH_")) or name == "HF_HOME":
            monkeypatch.delenv(name)
    monkeypatch.setattr(launcher.urllib.request, "urlopen", _refuse_the_network)
    monkeypatch.setattr(core_content, "DEFAULT_DATASET_CACHE_DIR", str(tmp_path / "FAKE-default-cache"))
    # The launcher sets these variables for the life of its process: the first in every launch, the second
    # in a launch with several attention-DP ranks, the third in a launch whose request asks for a power
    # window. Setting and deleting them here makes pytest take the launcher's values out again after the test.
    for name in (RECORDER_ENV, BLOCKER_ENV, recorder.ENV_POWER):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    saved = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    yield
    for signum, handler in saved.items():
        if handler is not None:
            signal.signal(signum, handler)


def _fake_layout(tp_size: int = 1, dp_size: int = 1, ep_size: int = 1, experts: bool = False) -> dict:
    """The layout a request names for a cell that SGLang runs with these sizes, typed here on its own.

    SGLang's TP size counts the scheduler processes of all attention-DP ranks. Only a model with expert layers
    has a layout of them: ``ep_size`` expert groups, each over ``tp_size / ep_size`` processes.
    """
    layout = {"tp": tp_size // dp_size, "pp": 1, "dp": dp_size, "cp": 1, "moe_tp": 1, "moe_ep": 1, "nodes": 1}
    if experts:
        layout.update(moe_tp=tp_size // ep_size, moe_ep=ep_size)
    return layout


def _request_caps(caps: grid.SampleCaps) -> dict:
    """The caps of a request that plans the grid of ``caps``."""
    return {name: getattr(caps, field) for name, field in REQUEST_CAPS.items()}


def _request_document(
    mode: str,
    output_path: str,
    *,
    tp_size: int = 1,
    dp_size: int = 1,
    ep_size: int = 1,
    experts: bool = False,
    kv_cache: str = "fp8",
    caps: grid.SampleCaps | None = SMALL_CAPS,
) -> dict:
    """A FAKE request for the cell the FAKE engine stands in for, as text keys and values.

    Several attention-DP ranks declare SGLang's input blocker, as the capability table asks. ``caps`` None
    leaves the caps to the defaults of the request.
    """
    document = {
        "schema": "aisim.selfbench.request",
        "schema_version": 1,
        "run": {
            "cell_id": "FAKE-cell",
            "plan_sha256": FAKE_PLAN_SHA256,
            "attempt_id": "attempt",
            "output_path": output_path,
            "time_budget_seconds": FAKE_TIMEOUT_SECONDS,
            "label": FAKE_WORKER_ID,
        },
        "target": {
            "backend": "sglang",
            "backend_version": FAKE_SGLANG_VERSION,
            "model": {
                "path": FAKE_MODEL_PATH,
                "served_name": "FAKE",
                "revision": None,
                "has_expert_layers": experts,
            },
            "layout": _fake_layout(tp_size, dp_size, ep_size, experts),
        },
        "engine": {"kv_cache_dtype": kv_cache},
        "workload": {"phases": ["prefill", "decode"] if mode == "agg" else [mode]},
    }
    if caps is not None:
        document["workload"]["points"] = {"caps": _request_caps(caps)}
    if dp_size > 1:
        document["engine"]["environment"] = {BLOCKER_ENV: "1"}
    return document


def _put(document: dict, path: str, value: object) -> None:
    """Set the field ``path`` of a request, a dotted name, and make the objects on the way to it."""
    *parents, last = path.split(".")
    node = document
    for key in parents:
        node = node.setdefault(key, {})
    node[last] = value


def _write_request(directory: Path, document: object) -> Path:
    """Write a request file where no result file goes; returns its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "request.json"
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    return path


def _command(request_path: Path | str, engine_argv: list[str] | tuple = ()) -> list[str]:
    """The command line of the launcher: the request file, the separator and SGLang's own arguments."""
    return ["--request", str(request_path), "--", *engine_argv]


@dataclasses.dataclass
class _Launch:
    """One call of ``launcher.main`` against the fakes, with what the test planned itself."""

    code: int
    world: _FakeWorld
    mode: str
    cell: object
    root: Path
    pod: Path
    caps: grid.SampleCaps
    manifest: dict | None = None
    # The record of the FAKE dataset a text run must write, as the test worked it out; None otherwise.
    dataset: dict | None = None
    # The request the launch was given, as it was written to its file, and SGLang's arguments after ``--``.
    request: dict | None = None
    request_path: Path | None = None
    engine_argv: list | None = None

    @property
    def rank_path(self) -> Path:
        return self.pod / "benchmark.json"

    @property
    def merged_path(self) -> Path:
        return self.pod / "benchmark_merged.json"

    @property
    def dump_path(self) -> Path:
        """Where the dump of SGLang's resolved arguments goes: beside the result files, under a fixed name."""
        return self.pod / "resolved-config-node0.json"

    def rank_paths(self, dp_size: int) -> list[Path]:
        """The rank files of a run with ``dp_size`` attention-DP ranks, typed here on their own."""
        return [self.rank_path, *(self.pod / f"benchmark_dp{rank}.json" for rank in range(1, dp_size))]

    def rendered_argv(self) -> list[str]:
        """SGLang's arguments in the record of the launch that the cell folder of the launch holds."""
        return _rendered_argv(self.root)

    def result_files(self) -> list[str]:
        """The names of the result files in the pod directory, as the collector would sweep them."""
        return sorted(path.name for path in self.pod.glob("benchmark*.json"))

    def artifact(self) -> dict:
        return json.loads(self.rank_path.read_text(encoding="utf-8"))

    def planned(self) -> grid.Grid:
        """The grid, planned here from the FAKE limits and the caps the request carries."""
        return grid.build_grid(self.mode, self.world.limits, self.caps, manifest=self.manifest)

    def recorder_dirs(self) -> list[Path]:
        return sorted((self.pod / "sglbench-recorder").iterdir())

    def calls_of(self, benchmark_id: int) -> list[_FakeCall]:
        return [call for call in self.world.calls if call.key[0] == benchmark_id]


def _new_pod(tmp_path: Path, mode: str, sglang_version: str = FAKE_SGLANG_VERSION):
    cell = _cell(phase=mode, dp=1, strategy="single")
    return cell, _pod(tmp_path, cell, sglang_version=sglang_version)


def _cell_request(cell, output_path: str, *, experts: bool = False, caps: grid.SampleCaps | None = SMALL_CAPS) -> dict:
    """The FAKE request of the cell ``cell``: ``_request_document`` with the id of the cell, its phase, its
    layout and its KV-cache label, for a model with expert layers when ``experts`` says so."""
    topology = cell.topology
    document = _request_document(
        cell.workload_kind, output_path, dp_size=topology.dp, kv_cache=cell.kv_cache_dtype, caps=caps
    )
    document["run"]["cell_id"] = cell.cell_id
    document["target"]["model"]["has_expert_layers"] = experts
    layout = {axis: getattr(topology, axis) for axis in ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep")}
    document["target"]["layout"] = {**layout, "nodes": 1}
    return document


def _rendered_argv(cell_folder: Path) -> list[str]:
    """SGLang's arguments in the record of the launch of a cell folder (``selfbench_host.write_cell_documents``)."""
    record = json.loads((cell_folder / selfbench_host.LAUNCH_FILENAME).read_text(encoding="utf-8"))
    return record["engine_argv"]


def _with_flag(argv: list[str], flag: str, value: str | None) -> list[str]:
    """``argv`` with the value of the flag ``flag`` put to ``value``: in the place of the value it has, at the end
    when ``argv`` has no such flag, and without the flag for None."""
    argv = list(argv)
    if flag not in argv:
        return argv if value is None else [*argv, flag, value]
    index = argv.index(flag)
    argv[index : index + 2] = [] if value is None else [flag, value]
    return argv


def _launch(
    tmp_path: Path,
    monkeypatch,
    mode: str = "prefill",
    *,
    page_size: int = 1,
    tp_size: int = 1,
    dp_size: int = 1,
    flags: tuple | list = (),
    env: dict | None = None,
    prepare=None,
    pod: tuple | None = None,
    caps: grid.SampleCaps = SMALL_CAPS,
    write_caps: bool = True,
    manifest: str | None = None,
    real_compat: bool = False,
    kv_cache: str = FAKE_KV_CACHE_DTYPE,
    request: dict | None = None,
    cell: object | None = None,
    experts: bool | None = None,
    command: tuple | None = None,
    ran: dict | None = None,
) -> _Launch:
    """Lay out a pod, put the fakes in place, write the request of a small run and call ``launcher.main``.

    ``tp_size`` is the number of FAKE scheduler processes and ``dp_size`` the number of attention-DP ranks
    they form. With ``real_compat`` the FAKE engine gets its page size and both sizes from SGLang's arguments
    alone, through the FAKE parser of the FAKE ``sglang`` package. ``flags`` are more arguments of SGLang;
    they stand before the ones of ``_fake_sglang_argv``. ``kv_cache`` is the choice the command passes with
    ``--kv-cache-dtype``: ``fp8_e4m3`` for an fp8 cell, ``auto`` for a bfloat16 cell.

    The request is the one of the cell these arguments run: the layout of the sizes, with the
    expert-parallel size of an ``--ep-size`` among ``flags``; a model with expert layers exactly when the
    FAKE model config has expert keys once ``prepare`` ran; the KV-cache label the choice is sent for.
    ``manifest`` is the text of a points file the request carries. ``request`` puts fields over it, each
    under its dotted name. ``write_caps`` False leaves the caps out of the request; ``caps`` are then the
    ones the test expects of the defaults.

    With ``cell`` the launch is that of a collected cell, as the host starts it, and ``tmp_path`` is the cell
    folder; ``pod`` is not given. The request is the one of the cell (``_cell_request``), for a model with
    expert layers when ``experts`` says so and, without it, when the FAKE model config has expert keys.
    ``_pod`` writes it into the cell folder with the record of its launch, and the pod is started with that
    request file and with SGLang's arguments of the record, which the backend rendered for the request
    (sglang_backend.py ``render``). ``mode`` is the phase of the cell and the two sizes are those of its
    layout; ``flags``, ``page_size`` and ``kv_cache`` are not read. ``prepare`` gets the pod folder before
    it exists. Two keywords make the pod run something other than its cell. ``command`` is a flag of SGLang
    with the value the pod got for it in the place of the one in the record, None for a flag the pod did
    not get. ``ran`` are the fields in which the request of the pod differs from the request file of the
    cell folder, each under its dotted name.
    """
    of_a_cell = cell is not None
    if of_a_cell:
        assert pod is None and mode == cell.workload_kind
        tp_size, dp_size = cell.topology.tp * cell.topology.dp, cell.topology.dp
        pod_dir = tmp_path / "raw" / "pod-0"
    world = _FakeWorld() if real_compat else _FakeWorld(page_size, tp_size, dp_size)
    if not of_a_cell:
        cell, pod_dir = _new_pod(tmp_path, mode) if pod is None else pod
    if prepare is not None:
        prepare(world, pod_dir)
    # A command with another ``--tp-size`` than the layout of the cell can start more FAKE processes than one.
    _install_fakes(monkeypatch, world, real_compat=real_compat, fake_pids=tp_size > 1 or command is not None)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    output_path = str(pod_dir / "benchmark.json")
    if of_a_cell:
        has_expert_layers = bool(world.experts) if experts is None else experts
        document = _cell_request(cell, output_path, experts=has_expert_layers, caps=caps if write_caps else None)
    else:
        flags = list(flags)
        ep_size = int(flags[flags.index("--ep-size") + 1]) if "--ep-size" in flags else 1
        document = _request_document(
            mode,
            output_path,
            tp_size=tp_size,
            dp_size=dp_size,
            ep_size=ep_size,
            experts=bool(world.experts),
            kv_cache="fp8" if kv_cache == "fp8_e4m3" else "bfloat16",
            caps=caps if write_caps else None,
        )
    parsed = None
    if manifest is not None:
        _put(document, "workload.points.source", "manifest")
        _put(document, "workload.points.manifest", manifest)
        _put(document, "workload.points.sha256", hashlib.sha256(manifest.encode()).hexdigest())
        parsed = grid.parse_points_manifest(manifest.encode())
    for path, value in (request or {}).items():
        _put(document, path, value)
    if of_a_cell:
        assert _pod(tmp_path, cell, sglang_version=FAKE_SGLANG_VERSION, request=document) == pod_dir
        request_path = tmp_path / REQUEST_FILENAME
        engine_argv = _rendered_argv(tmp_path)
        if ran:
            document = copy.deepcopy(document)
            for path, value in ran.items():
                _put(document, path, value)
            request_path = _write_request(tmp_path / "FAKE-request", document)
        if command is not None:
            engine_argv = _with_flag(engine_argv, *command)
    else:
        request_path = _write_request(tmp_path / "FAKE-request", document)
        engine_argv = [*flags, *_fake_sglang_argv(page_size, tp_size, dp_size, kv_cache)]
    code = launcher.main(_command(request_path, engine_argv))
    return _Launch(
        code,
        world,
        mode,
        cell,
        tmp_path,
        pod_dir,
        caps,
        parsed,
        request=document,
        request_path=request_path,
        engine_argv=engine_argv,
    )


def _launch_rendered_cell(
    monkeypatch, request_path: Path, engine_argv: list[str], *, env: dict | None = None, prepare=None
) -> tuple[int, _FakeWorld]:
    """Call ``launcher.main`` as the pod of a rendered cell starts the launcher: with the request file of the
    cell folder, the separator and SGLang's arguments of the record of its launch.

    The FAKE ``sglang`` package and the real compat functions are in place, so the FAKE engine follows the
    arguments alone. ``prepare`` gets the FAKE world before the launch and ``env`` is put into the environment
    of the process. Returns the exit code and the FAKE world.
    """
    world = _FakeWorld()
    if prepare is not None:
        prepare(world)
    _install_fakes(monkeypatch, world, real_compat=True, fake_pids=True)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    return launcher.main(_command(request_path, engine_argv)), world


def _held_by_the_host(launch: _Launch, cell: object | None = None, **keywords):
    """The validator of the host for the cell folder of ``launch``, held against ``cell`` or else against the
    cell of the launch, as a caller without a plan calls it (``_validate`` of the fixture of the result files).
    ``keywords`` are what a caller with a plan adds: ``expected_moe`` and ``expected_points``."""
    return _validate(launch.cell if cell is None else cell, launch.root, **keywords)


def _evidence_refusal(launch: _Launch, name: str, /, **values: object) -> str:
    """The whole text with which the host refuses the result files of ``launch`` as not those of its launch: the
    text ``name`` of the evidence check, with ``values``, inside the text that names the cell and the pod folder
    (``selfbench_host.refusal``)."""
    error = selfbench_host.refusal(name, **values)
    return selfbench_host.refusal("evidence", cell_id=launch.cell.cell_id, folder=launch.pod, error=error)


def _not_complete_refusal(launch: _Launch, reason: str) -> str:
    """The whole text with which the host refuses the rank file of a run that the pod ended with the failure
    ``reason``, one line as ``_assert_failed`` takes it (``selfbench_host.refusal``)."""
    return selfbench_host.refusal("not_complete", path=launch.rank_path, status="failed", valid=False, errors=[reason])


# ---------------------------------------------------------------------------------------------------------------
# FAKE dataset of a text run
# ---------------------------------------------------------------------------------------------------------------

# A FAKE address. The top-level name ``invalid`` is reserved and resolves nowhere; no test connects to it.
FAKE_DATASET_URL = "https://datasets.fake.invalid/FAKE/resolve/main/FAKE_conversations.json?download=true"
FAKE_DATASET_NAME = "FAKE_conversations.json"


def _fake_dataset_records(count: int = 160) -> list[dict]:
    """FAKE records in the layout of the default dataset: an id and a list of turns with ``from`` and ``value``.

    Every record has two turns of numbered FAKE words. Some hold the written form of a FAKE special token, and
    some that of a FAKE token the model does not count.
    Three more records are ones the recipe drops or shortens: a text below 64 characters, a record without
    turns and a turn without a value.
    """
    records = []
    for index in range(count):
        words = [f"fake{(index * 31 + step * 7) % 400}" for step in range(40 + index % 30)]
        if index % 9 == 0:
            words.insert(5, "<FAKE-special>")
        if index % 13 == 4:
            words.insert(7, "<FAKE-beyond>")
        half = len(words) // 2
        turns = [
            {"from": "human", "value": " ".join(words[:half])},
            {"from": "gpt", "value": " ".join(words[half:])},
        ]
        if index % 11 == 0:
            turns.insert(1, {"from": "system"})
        records.append({"id": f"FAKE-{index}", "conversations": turns})
    records.append({"id": "FAKE-short", "conversations": [{"from": "human", "value": "FAKE: too short"}]})
    records.append({"id": "FAKE-no-turns"})
    return records


def _fake_kept_texts(records: list[dict]) -> list[str]:
    """The texts the recipe keeps of FAKE records, worked out here on its own.

    The values of a record joined by a newline; a text of at least 64 characters whose SHA-256 starts with an
    even byte is kept (Dynamo's ``_kvwarm_load_texts``).
    """
    texts = []
    for record in records:
        text = "\n".join(turn["value"] for turn in record.get("conversations", []) if turn.get("value"))
        if len(text) >= 64 and hashlib.sha256(text.encode()).digest()[0] % 2 == 0:
            texts.append(text)
    return texts


def _write_fake_dataset(directory: Path, records: object) -> tuple[Path, str]:
    """Write FAKE records as a JSON file under ``directory``; returns its path and its SHA-256."""
    directory.mkdir(parents=True, exist_ok=True)
    data = json.dumps(records).encode()
    path = directory / FAKE_DATASET_NAME
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


class _FakeResponse:
    """FAKE of what ``urllib.request.urlopen`` returns: a context manager with ``read``."""

    def __init__(self, data: bytes, fail_after: BaseException | None = None, on_read=None) -> None:
        self.data = data
        self.fail_after = fail_after
        self.on_read = on_read
        self.offset = 0

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_error: object) -> bool:
        return False

    def read(self, size: int) -> bytes:
        if self.on_read is not None:
            self.on_read()
        piece = self.data[self.offset : self.offset + size]
        self.offset += len(piece)
        if not piece and self.fail_after is not None:
            # FAKE: the transfer breaks off after its last piece.
            raise self.fail_after
        return piece


class _FakeUrlopen:
    """FAKE ``urlopen``: it answers with FAKE bytes or raises, and notes how it was called. No connection."""

    def __init__(self, data: bytes = b"", error: BaseException | None = None, fail_after=None, on_read=None) -> None:
        self.data = data
        self.error = error
        self.fail_after = fail_after
        self.on_read = on_read
        self.calls: list[tuple] = []

    def __call__(self, *args, **kwargs) -> _FakeResponse:
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return _FakeResponse(self.data, self.fail_after, self.on_read)


def _launch_text(
    tmp_path: Path,
    monkeypatch,
    mode: str = "decode",
    *,
    records: object = None,
    word: str | None = "dataset_text",
    request: dict | None = None,
    **options,
) -> _Launch:
    """``_launch`` for a text run: a FAKE dataset file as a local path, and the content source ``word``.

    ``word`` None leaves the source of the request to its default, ``auto``. ``request`` is put over both
    fields, so a test can point the dataset elsewhere. The launch carries the dataset record the result must
    hold.
    """
    records = _fake_dataset_records() if records is None else records
    path, digest = _write_fake_dataset(tmp_path / "FAKE-datasets", records)
    fields = {"content.dataset.uri": str(path), **({} if word is None else {"content.source": word}), **(request or {})}
    launch = _launch(tmp_path, monkeypatch, mode, request=fields, **options)
    launch.dataset = {
        "path": str(path),
        "sha256": digest,
        "collection_pool": "conversation_sha256_even",
        "conversations": len(_fake_kept_texts(records)) if isinstance(records, list) else 0,
        "url": None,
        "downloaded": False,
        # A local file is read where it lies: no folder was used to keep it.
        "cache_dir": None,
    }
    return launch


def _fake_pool_counts(texts: list[str]) -> dict:
    """The record of a pool over these texts as the result file holds it: its id range and its four counts.

    Worked out here from the FAKE tokenizer and the FAKE model's ids. A pool keeps every id the model counts,
    also one outside the token range of the prompts.
    """
    low, high = 0, FAKE_MODEL_VOCAB_SIZE
    counts = {
        "id_range": [low, high],
        "conversations": 0,
        "tokens": 0,
        "dropped_tokens": 0,
        "dropped_conversations": 0,
    }
    for text in texts:
        ids = [_FakeTokenizer.fake_id(word) for word in text.split()]
        kept = [token for token in ids if low <= token < high]
        counts["dropped_tokens"] += len(ids) - len(kept)
        counts["tokens"] += len(kept)
        counts["conversations" if kept else "dropped_conversations"] += 1
    return counts


def _tep_cell(mode: str, tp_size: int = 2):
    """A cell of the tensor- and expert-parallel layout: ``tp_size`` GPUs, one expert group per GPU."""
    cell = _cell(phase=mode, dp=1, strategy="tep")
    topology = ParallelTopology(tp=tp_size, pp=1, dp=1, moe_tp=1, moe_ep=tp_size, cp=1)
    return dataclasses.replace(cell, topology=topology)


def _pure_tp_cell(mode: str, tp_size: int = 2):
    """A cell of the pure tensor-parallel layout: ``tp_size`` GPUs, each with a slice of every expert."""
    cell = _cell(phase=mode, dp=1, strategy="pure_tp")
    topology = ParallelTopology(tp=tp_size, pp=1, dp=1, moe_tp=tp_size, moe_ep=1, cp=1)
    return dataclasses.replace(cell, topology=topology)


def _dep_cell(mode: str, dp_size: int = 2):
    """A cell of the layout AISim plans as ``dep``: ``dp_size`` GPUs, each one data-parallel rank and one
    expert group."""
    cell = _cell(phase=mode, dp=dp_size, strategy="dep")
    topology = cell.topology
    assert (topology.tp, topology.dp, topology.moe_tp, topology.moe_ep) == (1, dp_size, 1, dp_size)
    return cell


def _fake_sglang_argv(
    page_size: int = 1, tp_size: int = 1, dp_size: int = 1, kv_cache: str = FAKE_KV_CACHE_DTYPE
) -> list[str]:
    """Flags of SGLang's own parser, which the launcher has to hand on.

    ``--attn-dp-size`` is among them only above 1, as the backend writes it for a cell (sglang_backend.py
    ``render``). The KV-cache dtype is always among them, as the backend writes it: the one of an fp8 cell
    unless a test names another.
    """
    argv = ["--model-path", "fake/dense-model", "--page-size", str(page_size), "--tp-size", str(tp_size)]
    argv += [KV_CACHE_FLAG, kv_cache]
    return [*argv, "--attn-dp-size", str(dp_size)] if dp_size > 1 else argv


def _planned(mode: str, page_size: int = 1) -> grid.Grid:
    """The grid of a small run, planned here from the FAKE limits."""
    return grid.build_grid(mode, _fake_limits(page_size), SMALL_CAPS)


def _fake_expected_sample(point: grid.Point) -> float:
    """The FAKE sample a point must carry, worked out here from the FAKE timings."""
    if point.phase == grid.PREFILL:
        return (FAKE_EXTEND_BASE_TICKS + point.batch_size * point.new_tokens) / TICKS_PER_SECOND
    return (FAKE_DECODE_BASE_TICKS + point.batch_size) * 10 / TICKS_PER_SECOND


def _fake_expected_steps(point: grid.Point) -> list[float]:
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
    """What a result holds under SGLang's own names: its ``engine.native`` block."""
    return payload["engine"]["native"]


def _rows(payload: dict, rule: str) -> list[dict]:
    """The rows of ``checks[]`` of a result that one rule wrote."""
    return [row for row in payload["checks"] if row["rule"] == rule]


def _assert_accepted(launch: _Launch) -> dict:
    """A complete run: exit code 0, every planned point in the file, the contract validator and the gate's
    check accept the files. Returns the rank file as it is on disk."""
    built = launch.planned()
    assert launch.code == 0
    assert launch.result_files() == ["benchmark.json", "benchmark_merged.json"]
    (on_disk,) = _contract([launch.rank_path], launch.merged_path)
    assert (on_disk["status"], on_disk["valid"]) == ("complete", True)
    assert (on_disk["stop_reason"], on_disk["error"], on_disk["errors"]) == (None, None, [])
    # The request is echoed as the file held it, and no check of the run failed.
    assert on_disk["request"] == launch.request
    assert {row["verdict"] for row in on_disk["checks"]} <= {"pass", "adjusted"}
    assert on_disk["coverage"] == {
        "expected_points": len(built.points),
        "completed_points": len(built.points),
        "skipped_points": 0,
    }
    assert (on_disk["grid"]["digest"], on_disk["grid"]["expected_points"]) == (built.digest, len(built.points))
    # Every row carries the FAKE sample of the leader, the label of the request and, for decode, the six
    # FAKE steps.
    for point, row in zip(built.points, on_disk["results"], strict=True):
        (fpm,) = row["fpms"]
        assert (row["point"], row["state"], row["state_method"]) == (point.as_dict(), *_expected_state(point))
        assert (fpm["dp_rank"], fpm["wall_time"], fpm["worker_id"]) == (0, _fake_expected_sample(point), FAKE_WORKER_ID)
        if point.phase == grid.DECODE:
            assert [sample["wall_time"] for sample in fpm["samples"]] == _fake_expected_steps(point)
    gate = _gate([str(launch.rank_path)], launch.mode)
    assert gate.returncode == GATE_ACCEPT, gate.stderr
    return on_disk


def _assert_failed(
    launch: _Launch,
    code: int,
    reason: str,
    engine_message: str | None = None,
    *,
    error: dict | None = None,
    dp_size: int = 1,
) -> dict:
    """A failed run: the exit code, a failed result for each rank with the reason, no merged file. The contract
    validator takes the files as failed results, and the gate's check refuses the run.

    ``reason`` is the failure in one line, ``<word>`` or ``<word>: <detail>``; ``error`` is the ``error`` block
    where it is not the one of that line. Returns the file of rank 0.
    """
    assert launch.code == code
    rank_paths = launch.rank_paths(dp_size)
    assert launch.result_files() == sorted(path.name for path in rank_paths)
    on_disk, *others = _contract(rank_paths)
    assert (on_disk["status"], on_disk["valid"]) == ("failed", False)
    assert on_disk["error"] == (_error(reason, engine_message) if error is None else error)
    assert on_disk["errors"] == [reason]
    # A stop is the one failure with a stop reason.
    assert on_disk["stop_reason"] == ("signal" if on_disk["error"]["reason"] == "stopped" else None)
    assert on_disk["request"] == launch.request
    assert all((other["status"], other["error"]) == ("failed", on_disk["error"]) for other in others)
    assert not launch.merged_path.exists()
    gate = _gate([str(path) for path in rank_paths], launch.mode)
    assert gate.returncode == GATE_INVALID
    assert "status='failed' valid=False" in gate.stderr
    return on_disk


def _assert_failed_before_the_grid(
    launch: _Launch, code: int, reason: str, engine_message: str | None = None, *, dp_size: int = 1
) -> dict:
    """A run that failed before it had a grid: no request was sent, and the result has no grid block."""
    on_disk = _assert_failed(launch, code, reason, engine_message, dp_size=dp_size)
    assert launch.world.calls == []
    assert "grid" not in on_disk and "protocol" not in on_disk
    assert on_disk["coverage"] == {"expected_points": 0, "completed_points": 0, "skipped_points": 0}
    return on_disk


def _assert_point_failed(launch: _Launch, victim: grid.Point, reason: str, *, dp_size: int = 1) -> dict:
    """A run that ended on the point ``victim``: exit code 65, the failure of the point in the result, the
    point among the diagnostics and not among the skipped ones, and the rows of the points before it.

    ``reason`` is the failure in one line, ``<word>: <detail>``.
    """
    word, _, detail = reason.partition(": ")
    error = {"reason": word, "detail": f"benchmark_id={victim.benchmark_id}: {detail}", "engine_message": None}
    line = f"benchmark_id={victim.benchmark_id}: benchmark point failed: {reason}"
    on_disk = _assert_failed(launch, 65, line, error=error, dp_size=dp_size)
    assert {"kind": "failed_point", "point": victim.as_dict()} in on_disk["diagnostics"]
    assert on_disk["skipped_points"] == []
    assert on_disk["coverage"]["completed_points"] == victim.benchmark_id - 1
    # Nothing after the point was sent.
    assert max(call.key[0] for call in launch.world.calls) == victim.benchmark_id
    return on_disk


def _stderr_lines(capsys) -> list[str]:
    """The launcher's own lines. All of them go to stderr; it prints nothing on stdout."""
    captured = capsys.readouterr()
    assert captured.out == ""
    return [line for line in captured.err.splitlines() if line.startswith("[sglbench]")]


def _tree(directory: Path) -> dict[str, bytes]:
    """Every file under ``directory`` with its content."""
    return {
        str(path.relative_to(directory)): path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()
    }


# ---------------------------------------------------------------------------------------------------------------
# End to end: no module of the benchmark is replaced. The launcher, the real compat functions, the real
# recorder, the real driver and the real artifact module run against the FAKE sglang package alone.
# ---------------------------------------------------------------------------------------------------------------


def _assert_no_module_of_the_benchmark_is_replaced() -> None:
    assert all(getattr(compat, name) is real for name, real in REAL_COMPAT.items())
    assert core_artifact.write_results is REAL_WRITE_RESULTS
    assert launcher.compat is compat and launcher.driver is driver and launcher.recorder is recorder
    assert launcher.artifact is artifact and launcher.grid is grid and driver.content is content
    assert launcher.content is content and launcher.contract is contract and launcher.rules is rules


@pytest.mark.parametrize(("mode", "page_size"), [("prefill", 64), ("decode", 1)])
def test_end_to_end_run_passes_the_validator_and_the_gate(tmp_path, monkeypatch, capsys, mode, page_size):
    launch = _launch(tmp_path, monkeypatch, mode, page_size=page_size, real_compat=True)

    _assert_no_module_of_the_benchmark_is_replaced()
    built = launch.planned()
    assert len(built.points) >= 8 and built.missing_phases == ()
    on_disk = _assert_accepted(launch)
    world = launch.world
    # The page size of the FAKE engine came from the argument the launcher handed on to the FAKE parser.
    assert world.limits.page_size == page_size
    assert world.sglang_argv == [*_fake_sglang_argv(page_size), STREAMING_FLAG]
    # The result holds SGLang's arguments as the launcher received them, without the flag it added.
    assert on_disk["engine"]["argv"] == launch.engine_argv == _fake_sglang_argv(page_size)

    # The entry of every scheduler process was the recorder's, called as SGLang calls it.
    assert world.entry is recorder.recorder_entry
    assert world.entry_calls == [(0, 0, 0, None)]
    assert type(world.schedulers[0]).__name__ == "SglbenchRecorderScheduler"
    assert type(world.schedulers[0]).__mro__[1] is FakeBaseScheduler

    # The log of the run: one directory, one file, a header and one line for every FAKE batch, no fault.
    run = on_disk["run"]
    (recorder_dir,) = launch.recorder_dirs()
    assert recorder_dir.name == run["run_id"]
    (log,) = sorted(recorder_dir.iterdir())
    assert log.name == f"sched-{os.getpid()}.jsonl"
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["type"] == "header" and lines[0]["class"] == "SglbenchRecorderScheduler"
    assert (lines[0]["sglang_version"], lines[0]["leader"], lines[0]["enable_overlap"]) == ("0.5.23", True, True)
    assert lines[0]["limits"]["page_size"] == page_size
    assert [line["type"] for line in lines[1:]] == ["batch"] * world.batches_run
    # The entry was called with SGLang's seven arguments: no display rank followed the pipe.
    assert world.entry_displays == [(None, None, None)]
    # Every answer of the FAKE engine named no rank, and every request ran on the one rank there is.
    assert {rank for call in world.calls for rank in call.ranks} == {0}

    # The run block names the cell and the attempt of the request, and the file the request was read from.
    assert (run["cell_id"], run["plan_sha256"], run["attempt_id"]) == ("FAKE-cell", FAKE_PLAN_SHA256, "attempt")
    assert run["request_sha256"] == hashlib.sha256(launch.request_path.read_bytes()).hexdigest()
    assert on_disk["producer"] == {"name": "aisim_sglbench", "version": 2, "backend": "sglang", "variant": None}
    # No retired name and no variable of SGLang was set, and the request declares none.
    assert on_disk["environment"] == {"retired_set": [], "engine": {}, "declared": {}}
    # Every start-up check has its row, in the order the checks ran; the last one needs the built engine.
    assert [(row["rule"], row["verdict"]) for row in on_disk["checks"]] == [
        ("release", "pass"),
        ("kv_cache.argument", "pass"),
        ("kv_cache.prefix_cache", "pass"),
        ("model.has_expert_layers", "pass"),
        ("layout", "pass"),
        ("kv_cache.stored_dtype", "pass"),
    ]
    assert _rows(on_disk, "layout") == [
        {
            "rule": "layout",
            "verdict": "pass",
            "requested": {"tp": 1, "dp": 1, "moe_tp": 1, "moe_ep": 1},
            "resolved": {"tp_size": 1, "attn_dp_size": 1, "ep_size": None},
        }
    ]
    # The fields of the request the run was planned from, each with its default where the request names none.
    protocol = on_disk["protocol"]
    assert protocol["warmup"] == {"iterations": 5, "prompt_tokens": 256}
    assert (protocol["content"]["source"], protocol["content"]["seed"]) == ("seeded_token_ids", "0")
    assert (protocol["content"]["token_range"], protocol["content"]["dataset"]) == (FAKE_TOKEN_RANGE, None)
    assert (on_disk["grid"]["source"], on_disk["grid"]["inputs"]["manifest"]) == ("generated", None)
    assert on_disk["grid"]["inputs"]["caps"] == launch.request["workload"]["points"]["caps"]

    engine = on_disk["engine"]
    assert (engine["name"], engine["version"], engine["build"]) == ("sglang", "0.5.23", {"version_tuple": [0, 5, 23]})
    assert engine["layout"] == {
        "tp": 1,
        "pp": 1,
        "dp": 1,
        "cp": 1,
        "moe_tp": 1,
        "moe_ep": 1,
        "dp_size": 1,
        "dp_rank": 0,
    }
    assert engine["kv_cache"] == {
        # The label of the request, what the FAKE scheduler stored, and what SGLang resolved for the argument:
        # the choice the command named.
        "dtype": "fp8",
        "stored_dtype": "torch.float8_e4m3fn",
        "argument": "fp8_e4m3",
        "prefix_cache": True,
    }
    assert engine["model"] == {
        "path": FAKE_MODEL_PATH,
        "architectures": FAKE_ARCHITECTURES,
        "dtype": f"torch.{FAKE_MODEL_DTYPE}",
        "has_expert_layers": False,
    }
    assert engine["host"] == FAKE_HOST
    native = _native(on_disk)
    assert {key: native[key] for key in LAUNCHER_NATIVE_KEYS} == {
        "engine_call_timeout_seconds": 900.0,
        "streaming": {"stream": True, "incremental_streaming_output": True, "stream_interval": 1},
        "enable_nvidia_megakernel": False,
        "tp_size": 1,
        # One attention-DP rank: the size is written all the same, and nothing else about DP attention.
        "attn_dp_size": 1,
        # A model without expert layers: no expert key, and no layout of expert layers to record.
        "expert_keys": {},
        "moe": None,
    }
    assert set(native) == {*LAUNCHER_NATIVE_KEYS, *DRIVER_NATIVE_KEYS}
    assert DP_NATIVE_KEY not in native and native["staging"] == "one_batch_call"
    # The launcher left SGLang's blocker variable alone, and no FAKE scheduler has a blocker.
    assert BLOCKER_ENV not in os.environ and lines[0]["checks"]["input_blocker"] is False
    assert (native["scheduler_processes"], native["recorder_format"]) == (1, 3)
    assert (native["enable_overlap"], native["restaged_points"]) == (True, [])

    # What the launcher asked of the FAKE sglang package, in order, and then the final wait. The model config
    # is read twice: for its expert keys and for the facts of the model.
    assert world.events == [
        "clock",
        "load_plugins",
        "prepare_server_args",
        "resolve_once",
        "get_platform",
        "from_server_args",
        "from_server_args",
        "resolved_dict",
        "Engine",
        "Engine.shutdown",
        "sleep",
    ]
    said = _stderr_lines(capsys)
    assert said[0] == (
        f"[sglbench] run {run['run_id']}: request {launch.request_path} (SHA-256 {run['request_sha256']}), phases "
        f"{mode}, output {launch.rank_path}, recorder logs in {recorder_dir}"
    )
    assert said[-1] == f"[sglbench] complete: wrote {launch.rank_path}, {launch.merged_path}"
    # The dump holds what SGLang resolved, not what the operator left unset. It lies beside the result files
    # under the name the contract gives it.
    assert str(launch.dump_path) == contract.resolved_arguments_path(str(launch.rank_path))
    assert f"[sglbench] SGLang's resolved arguments are in {launch.dump_path}" in said
    dumped = json.loads(launch.dump_path.read_text(encoding="utf-8"))
    assert (dumped["producer"], dumped["sglang_version"]) == ("aisim_sglbench", "0.5.23")
    server_args = dumped["config"]["server_args"]
    assert (server_args["device"], server_args["prefill_decode_interval"]) == ("cuda", 0)
    assert server_args["custom_sigquit_handler"] == repr(_fake_limits)
    benchmark = dumped["config"]["benchmark"]
    assert (benchmark["run_id"], benchmark["request_sha256"]) == (run["run_id"], run["request_sha256"])
    assert (benchmark["phases"], benchmark["output_path"]) == ([mode], str(launch.rank_path))


# The variable through which a pod of Dynamo's vLLM worker is told the content of its prompts. The contract
# retires it: the request carries the word.
ENV_CONTENT = "DYN_BENCH_PREFILL_CONTENT"
# The words of that variable, each with the value of ``--fpm-content`` that asks a plan for the same content;
# None is a plan without the option.
_CONTENT_OPTIONS = {None: None, "": "auto", "random": "seeded_token_ids", "sharegpt_chain": "dataset_text"}


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("declared", list(_CONTENT_OPTIONS))
def test_collector_plan_owns_content_source_despite_inherited_environment(tmp_path, monkeypatch, mode, declared):
    # This test alone plans and renders a cell on the host, so what that takes is imported here.
    from collector.fpm_forward import runner

    from ._results_dir import redirect_results_dir
    from .test_fpm_selfbench_host import _render, _start_run_script
    from .test_fpm_sglang_backend import _cell as planned_cell
    from .test_fpm_sglang_backend import _plan

    option = _CONTENT_OPTIONS[declared]
    # The results folder of a pod is a folder of the test while the cell is rendered, so the request names the
    # path its run writes to and nothing of the folder is rewritten afterwards.
    results = tmp_path / "results"
    redirect_results_dir(monkeypatch, results)
    plan = _plan(tmp_path, monkeypatch, **({} if option is None else {"fpm_content": option}))
    cell_dir = tmp_path / "cell"
    _render(plan, planned_cell(plan, mode), cell_dir)
    # The word of the plan is in the request file of the cell, and a plan without one leaves it to the backend.
    request = json.loads((cell_dir / REQUEST_FILENAME).read_text(encoding="utf-8"))
    assert request["content"]["source"] == (option or "auto")
    assert request["run"]["output_path"] == str(results / "benchmark.json")

    # Run the rendered shell with a FAKE python3 in the place of the launcher. The pod inherits the retired
    # variable with a word that contradicts the plan in the default and in the explicit cases alike. The
    # script starts the launcher with the request file and leaves the variable as it was inherited.
    inherited = "random" if declared == "sharegpt_chain" else "sharegpt_chain"
    started = _start_run_script(tmp_path, cell_dir, **{ENV_CONTENT: inherited})
    _launcher_file, *command = started["argv"]
    engine_argv = _rendered_argv(cell_dir)
    assert command == _command(f"{runner.REMOTE_WORKDIR}/{REQUEST_FILENAME}", engine_argv)
    retired = {name: value for name, value in started["environ"].items() if name in contract.RETIRED_ENV_NAMES}
    assert retired[ENV_CONTENT] == inherited

    cached = Path(core_content.DEFAULT_DATASET_CACHE_DIR) / core_content.DEFAULT_DATASET_URI.rpartition("/")[2]
    data = json.dumps(_fake_dataset_records()).encode()
    if option == "dataset_text":
        # The request of a plan names no dataset, so the pod reads the default one from its cache folder, which
        # a fixture of this file points into the temporary directory. A FAKE file lies there under the name of
        # the default dataset, and its digest stands in for the pinned one.
        cached.parent.mkdir()
        cached.write_bytes(data)
        monkeypatch.setattr(core_content, "DEFAULT_DATASET_SHA256", _sha256(data))

    # Run the real launcher, driver and recorder against the FAKE SGLang engine with the request file and the
    # arguments of the cell and with every retired name the script left in the environment, and inspect the
    # rank file it wrote, not only the request.
    code, _world = _launch_rendered_cell(monkeypatch, cell_dir / REQUEST_FILENAME, engine_argv, env=retired)
    assert code == 0
    rank_path = results / "benchmark.json"
    (on_disk,) = _contract([rank_path], results / "benchmark_merged.json")
    assert (on_disk["status"], on_disk["valid"], on_disk["request"]) == ("complete", True, request)
    assert on_disk["coverage"]["completed_points"] == on_disk["coverage"]["expected_points"] > 1
    gate = _gate([str(rank_path)], mode)
    assert gate.returncode == GATE_ACCEPT, gate.stderr
    # The inherited variable is reported by its name and read by nobody: the content is that of the plan.
    assert on_disk["environment"]["retired_set"] == sorted(retired)
    recorded = on_disk["protocol"]["content"]
    if declared == "sharegpt_chain":
        # The texts are those of the file in the cache folder: nothing was fetched.
        assert recorded["source"] == "dataset_text"
        assert (recorded["dataset"]["path"], recorded["dataset"]["sha256"]) == (str(cached), _sha256(data))
        assert recorded["dataset"]["downloaded"] is False
    else:
        assert (recorded["source"], recorded["dataset"]) == ("seeded_token_ids", None)


def test_end_to_end_with_a_points_manifest(tmp_path, monkeypatch):
    document = {
        "schema_version": 3,
        "prefill": [
            {"batch_size": 2, "total_prefill_tokens": 64, "total_kv_read_tokens": 64},
            {"batch_size": 1, "total_prefill_tokens": 5, "total_kv_read_tokens": 0},
        ],
        "decode": [],
    }
    text = json.dumps(document, indent=1)

    launch = _launch(tmp_path, monkeypatch, "prefill", page_size=16, manifest=text, real_compat=True)

    _assert_no_module_of_the_benchmark_is_replaced()
    # The rows are the points the grid module plans from the text, in the text's order.
    on_disk = _assert_accepted(launch)
    assert [row["point"]["batch_size"] for row in on_disk["results"]] == [2, 1]
    assert on_disk["grid"]["source"] == "manifest"
    # The text travels in the request, with its digest: the pod is given no file of points, and writes none.
    points = on_disk["request"]["workload"]["points"]
    assert (points["manifest"], points["sha256"]) == (text, hashlib.sha256(text.encode()).hexdigest())
    assert not list(launch.root.rglob("benchmark-points*"))


def test_end_to_end_a_signal_inside_the_engines_event_loop_is_recorded_as_a_stop(tmp_path, monkeypatch):
    victim = _planned("decode").points[1]

    def prepare(world, _pod_dir):
        # The signal arrives while the engine's event loop runs a step of the engine call.
        world.call_faults[(victim.benchmark_id, "run", 0)] = "sigterm"

    launch = _launch(tmp_path, monkeypatch, "decode", prepare=prepare, real_compat=True)

    _assert_no_module_of_the_benchmark_is_replaced()
    on_disk = _assert_failed(launch, 65, "stopped: signal SIGTERM")
    assert on_disk["coverage"]["completed_points"] == victim.benchmark_id - 1
    # SGLang's watchdog of its child processes was stopped before the files were written, and the engine was
    # shut down after it.
    assert launch.world.events[-3:] == ["watchdog.stop", "Engine.shutdown", "sleep"]


def test_end_to_end_sglangs_own_exit_after_sigterm_is_recorded_as_a_stop(tmp_path, monkeypatch):
    victim = _planned("prefill").points[2]

    def prepare(world, _pod_dir):
        # FAKE of SGLang once it owns SIGTERM: a task on the engine's loop calls sys.exit(0) during a call.
        world.call_faults[(victim.benchmark_id, "warm", 0)] = "sglang_exit"

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare, real_compat=True)

    on_disk = _assert_failed(launch, 65, "stopped: SystemExit(0)")
    assert on_disk["coverage"]["completed_points"] == victim.benchmark_id - 1
    assert launch.world.events[-3:] == ["watchdog.stop", "Engine.shutdown", "sleep"]
    # The warm shot never reached the FAKE scheduler: the exit came first.
    assert not [call for call in launch.calls_of(victim.benchmark_id) if call.key[1] == "warm"]
    assert launch.world.shutdowns == 1


def test_end_to_end_an_argument_sglangs_parser_refuses_is_an_engine_refusal_with_its_message(
    tmp_path, monkeypatch, capfd
):
    launch = _launch(tmp_path, monkeypatch, "prefill", flags=["--no-such-flag"], real_compat=True)

    # What the parser wrote to standard error is the engine's message of the result, and it reached standard
    # error all the same.
    message = launch.artifact()["error"]["engine_message"]
    assert "unrecognized arguments: --no-such-flag" in message
    assert message == message.strip()
    _assert_failed_before_the_grid(launch, 64, "engine_refused: SGLang's argument parser exited with status 2", message)
    assert "Engine" not in launch.world.events
    said = capfd.readouterr().err
    assert "unrecognized arguments: --no-such-flag" in said
    assert f"[sglbench] SGLang's message: {' '.join(message.split())}\n" in said


def test_end_to_end_an_argument_sglang_takes_and_the_benchmark_refuses(tmp_path, monkeypatch):
    launch = _launch(tmp_path, monkeypatch, "prefill", flags=["--stream-interval", "4"], real_compat=True)

    _assert_failed_before_the_grid(launch, 64, "rejected: stream_interval must be 1 (got 4)")
    assert "Engine" not in launch.world.events


# ---------------------------------------------------------------------------------------------------------------
# Exit codes, and a failed result after each kind of failure
# ---------------------------------------------------------------------------------------------------------------


def test_exit_code_65_and_a_failed_result_when_a_point_fails(tmp_path, monkeypatch, capsys):
    victim = _planned("prefill").points[3]

    def prepare(world, _pod_dir):
        world.call_faults[(victim.benchmark_id, "meas", 0)] = "engine_error"

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    reason = "engine_call_failed: EngineCallError: FAKE: the engine call timed out"
    _assert_point_failed(launch, victim, reason)
    # The run stopped at the point, and the engine was still shut down before the write.
    assert launch.world.events[-3:] == ["shutdown", "write", "sleep"]
    lines = _stderr_lines(capsys)
    assert lines[-2:] == [
        f"[sglbench] FAILED: benchmark_id={victim.benchmark_id}: benchmark point failed: {reason}",
        f"[sglbench] wrote the failed result {launch.rank_path}",
    ]
    assert sum(line.startswith("[sglbench] FAILED: ") for line in lines) == 1


def test_exit_code_66_and_a_partial_result_at_the_time_budget(tmp_path, monkeypatch, capsys):
    planned = _planned("decode")
    last_done = planned.points[1]

    def prepare(world, _pod_dir):
        world.call_faults[(last_done.benchmark_id, "run", 0)] = "deadline"

    launch = _launch(tmp_path, monkeypatch, "decode", prepare=prepare)

    assert launch.code == 66
    # A partial run has a merged file. The contract validator takes the files as partial ones, and the
    # gate's check refuses the run.
    assert launch.result_files() == ["benchmark.json", "benchmark_merged.json"]
    (on_disk,) = _contract([launch.rank_path], launch.merged_path)
    assert (on_disk["status"], on_disk["valid"]) == ("partial", False)
    assert (on_disk["stop_reason"], on_disk["error"]) == ("timeout", None)
    done = last_done.benchmark_id
    assert on_disk["errors"] == [f"the time budget ended the run after {done} of {len(planned.points)} points"]
    assert on_disk["coverage"] == {
        "expected_points": len(planned.points),
        "completed_points": last_done.benchmark_id,
        "skipped_points": 0,
    }
    assert [row["point"] for row in on_disk["results"]] == planned.point_dicts()[: last_done.benchmark_id]
    gate = _gate([str(launch.rank_path)], "decode")
    assert gate.returncode == GATE_INVALID and "status='partial' valid=False" in gate.stderr
    assert _stderr_lines(capsys)[-1] == (
        f"[sglbench] PARTIAL: the time budget ended the run (timeout); wrote {launch.rank_path}, {launch.merged_path}"
    )
    # A run that ends by itself shuts the engine down before it writes.
    assert launch.world.events[-3:] == ["shutdown", "write", "sleep"]


def test_the_time_budget_counts_from_the_start_of_the_launcher(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        # FAKE: resolving the arguments and building the engine take longer than the whole time budget.
        world.hooks["resolve"] = lambda: world.clock.advance(4000 * TICKS_PER_SECOND)
        world.hooks["build_engine"] = lambda: world.clock.advance(7000 * TICKS_PER_SECOND)

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    # The self-test and the warm-up still ran, and no point did.
    assert launch.code == 66
    (on_disk,) = _contract([launch.rank_path], launch.merged_path)
    assert (on_disk["status"], on_disk["stop_reason"], on_disk["results"]) == ("partial", "timeout", [])
    assert on_disk["coverage"]["completed_points"] == 0
    assert {call.key[0] for call in launch.world.calls} == {0}


def test_a_stop_during_the_shutdown_after_the_time_budget_says_that_the_budget_had_passed(tmp_path, monkeypatch):
    planned = _planned("decode")
    last_done = planned.points[1]

    def prepare(world, _pod_dir):
        world.call_faults[(last_done.benchmark_id, "run", 0)] = "deadline"
        world.hooks["shutdown"] = lambda: _deliver(signal.SIGTERM)

    launch = _launch(tmp_path, monkeypatch, "decode", prepare=prepare)

    # The result is failed and not partial: the stop came before the write. Its detail keeps the fact that
    # the time budget had ended the sweep, and the rows of the points that completed stay.
    reason = f"stopped: signal SIGTERM before the result files were written; {contract.DETAIL_TIME_BUDGET_PASSED}"
    on_disk = _assert_failed(launch, 65, reason)
    # The written detail ends with the contract's sentence, which is the one the driver puts there.
    assert on_disk["error"]["detail"].endswith("; the time budget of the run had passed")
    assert driver.DEADLINE_PASSED == contract.DETAIL_TIME_BUDGET_PASSED
    assert on_disk["coverage"]["completed_points"] == last_done.benchmark_id
    assert launch.world.events[-3:] == ["shutdown", "write", "sleep"]


def test_a_failure_after_the_time_budget_is_a_failed_result_without_a_stop_reason(tmp_path, monkeypatch, capsys):
    completed = 2
    real = artifact.build_measurement
    seen = {}

    def prepare(world, _pod_dir):
        seen["world"] = world

    def build_then_late_batch_and_deadline(record, rank_fpms):
        # FAKE: the scheduler ran one decode batch more for the last call of the point. Its line reaches the
        # log when that call has been checked, and the time budget passes before the next point.
        world = seen["world"]
        if record["benchmark_id"] == completed:
            (scheduler,) = world.schedulers
            world.current_process = scheduler.fake_process
            late = FakeBatch(
                reqs=[FakeRequest(rid) for rid in world.calls[-1].rids], forward_mode=FakeForwardMode.DECODE
            )
            world.step_done_ticks = world.gpu_free_ticks = world.clock.ticks + FAKE_DECODE_BASE_TICKS
            result = scheduler.run_batch(late)
            scheduler.process_batch_result(late.copy(), result)
            world.clock.advance(FAKE_TIMEOUT_SECONDS * TICKS_PER_SECOND)
        return real(record, rank_fpms)

    monkeypatch.setattr(artifact, "build_measurement", build_then_late_batch_and_deadline)
    launch = _launch(tmp_path, monkeypatch, "decode", prepare=prepare)

    # Not a partial run: the late batch fails it. A failed result has a stop reason only when the run was told
    # to stop, so the detail is where it says that the time budget had passed.
    reason = launch.artifact()["errors"][0]
    assert reason.startswith("measured_decode_context_mismatch: a DECODE batch (seq ")
    assert reason.endswith(f") holds requests of a call that had already been checked; {driver.DEADLINE_PASSED}")
    on_disk = _assert_failed(launch, 65, reason)
    assert on_disk["stop_reason"] is None
    assert on_disk["coverage"]["completed_points"] == completed
    # Nothing was sent for a point after the deadline, and the run ended by itself: the engine was shut down
    # before the files were written.
    assert max(call.key[0] for call in launch.world.calls) == completed
    assert launch.world.events[-3:] == ["shutdown", "write", "sleep"]
    assert _stderr_lines(capsys)[-2:] == [
        f"[sglbench] FAILED: {reason}",
        f"[sglbench] wrote the failed result {launch.rank_path}",
    ]


def test_the_fields_of_the_request_reach_the_run(tmp_path, monkeypatch):
    caps = dataclasses.replace(SMALL_CAPS, benchmark_max_batch_size=2)

    launch = _launch(
        tmp_path,
        monkeypatch,
        "decode",
        caps=caps,
        request={"measurement.warmup_iterations": 0, "content.seed": "007"},
    )

    on_disk = _assert_accepted(launch)
    assert max(point.batch_size for point in launch.planned().points) == 2
    assert max(point.batch_size for point in _planned("decode").points) > 2
    assert on_disk["grid"]["inputs"]["caps"]["decode_max_batch_size"] == 2
    assert on_disk["protocol"]["warmup"]["iterations"] == 0
    # Every engine call went through the adapter with the per-call time limit.
    assert {call.timeout_seconds for call in launch.world.calls} == {900.0}
    assert type(launch.world.calls[0].timeout_seconds) is float
    # The warm-up is skipped at 0: six calls of the self-test come before the first point.
    assert [call.key[0] for call in launch.world.calls[:7]] == [0] * 6 + [1]
    # The seed is text and reaches the content plan: the first prompt is the plan's first free prompt.
    assert on_disk["protocol"]["content"]["seed"] == "007"
    plan = content.ContentPlan("007", *FAKE_TOKEN_RANGE)
    assert launch.world.calls[0].prompts[0] == plan.free_prompt(0, 16)
    assert launch.world.calls[0].prompts[0] != content.ContentPlan("7", *FAKE_TOKEN_RANGE).free_prompt(0, 16)


@pytest.mark.parametrize(
    ("asked", "verdict"),
    [(9, "pass"), (12, "adjusted"), (8, "fail")],
    ids=["the cap of the engine", "a cap the engine lowered", "a cap the engine exceeds"],
)
def test_a_limit_of_the_request_is_held_against_the_built_engine(tmp_path, monkeypatch, asked, verdict):
    launch = _launch(tmp_path, monkeypatch, "decode", request={"engine.limits.max_num_seqs": asked})

    running = launch.world.limits.max_running_requests
    assert running == 9
    if verdict == "fail":
        detail = "limits.max_num_seqs: a rank must run at most the requested number of requests"
        on_disk = _assert_failed(launch, 64, f"resolved_facts_mismatch: {detail}")
        # The engine was built for the check, no request was sent, and the engine was shut down.
        assert launch.world.calls == [] and launch.world.events[-3:] == ["shutdown", "write", "sleep"]
    else:
        on_disk = _assert_accepted(launch)
    (row,) = _rows(on_disk, "limits.max_num_seqs")
    assert (row["verdict"], row["requested"], row["resolved"]) == (verdict, asked, running)


def test_exit_code_64_and_a_failed_result_for_a_refused_request_before_anything_is_started(
    tmp_path, monkeypatch, capsys
):
    cell, pod_dir = _new_pod(tmp_path, "prefill")
    stale = {"benchmark.json": b'{"stale": "rank"}', "benchmark_merged.json": b'{"stale": "merged"}'}
    for name, data in stale.items():
        (pod_dir / name).write_bytes(data)

    launch = _launch(tmp_path, monkeypatch, "prefill", request={"workload.imbalanced": True}, pod=(cell, pod_dir))

    reason = "rejected: workload.imbalanced = true is not supported: every request of a point is the same here"
    on_disk = _assert_failed_before_the_grid(launch, 64, reason)
    # SGLang was not touched, no recorder directory was made and the variable was not set.
    assert launch.world.events == ["clock", "write", "sleep"]
    assert not (pod_dir / "sglbench-recorder").exists()
    assert RECORDER_ENV not in os.environ
    # The request is echoed as it was given, and nothing of an engine is in the result.
    assert on_disk["request"]["workload"]["imbalanced"] is True
    assert "engine" not in on_disk and on_disk["checks"] == []
    lines = _stderr_lines(capsys)
    assert lines[0].startswith(f"[sglbench] run {on_disk['run']['run_id']}: request {launch.request_path} ")
    assert lines[1:] == [
        f"[sglbench] FAILED: {reason}",
        f"[sglbench] wrote the failed result {launch.rank_path}",
    ]


@pytest.mark.parametrize(("fields", "refusal"), REQUEST_REFUSALS)
def test_a_request_the_capability_table_refuses_is_rejected_with_a_failed_result(
    tmp_path, monkeypatch, fields, refusal
):
    launch = _launch(tmp_path, monkeypatch, "prefill", request=fields)

    # A failed file for every rank the request names: the number of ranks is the request's until SGLang
    # resolved its own.
    _assert_failed_before_the_grid(launch, 64, f"rejected: {refusal}", dp_size=fields.get("target.layout.dp", 1))
    assert launch.world.events == ["clock", "write", "sleep"]


def test_the_time_budget_of_a_request_is_at_least_the_smallest_one_of_the_capability_table(tmp_path, monkeypatch):
    # The smallest budget is taken: the FAKE engine build and the FAKE run take no time.
    smallest = rules.TIME_BUDGET_MINIMUM_SECONDS
    launch = _launch(tmp_path / "smallest", monkeypatch, "decode", request={"run.time_budget_seconds": smallest})
    assert _assert_accepted(launch)["request"]["run"]["time_budget_seconds"] == smallest == 60

    below = _launch(tmp_path / "below", monkeypatch, "decode", request={"run.time_budget_seconds": smallest - 1})
    refusal = (
        "run.time_budget_seconds = 59 is not supported: the time budget of an SGLang run is counted from the "
        "start of the launcher and holds the build of the engine, so the smallest accepted value is 60 seconds"
    )
    on_disk = _assert_failed_before_the_grid(below, 64, f"rejected: {refusal}")
    # Nothing was started for it: SGLang was not touched and no recorder directory was made.
    assert "engine" not in on_disk and on_disk["checks"] == []
    assert below.world.events == ["clock", "write", "sleep"]
    assert not (below.pod / "sglbench-recorder").exists()


def _manifest_fields(text: str) -> dict:
    """The fields of a request that carries ``text`` as its points manifest, under their dotted names."""
    return {
        "workload.points.source": "manifest",
        "workload.points.manifest": text,
        "workload.points.sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


_MANIFEST_POINT = {"batch_size": 2, "total_prefill_tokens": 64, "total_kv_read_tokens": 64}
_NOT_A_MANIFEST = "benchmark points manifest must be an object with exactly the keys schema_version, prefill and decode"


def _manifest_with(**changes) -> str:
    """The text of a FAKE points manifest with one prefill point, and ``changes`` over its three keys."""
    return json.dumps({"schema_version": 3, "prefill": [_MANIFEST_POINT], "decode": [], **changes})


# Points manifests the grid module refuses without an engine: (what is wrong, the text, the grid module's words).
BAD_MANIFESTS = [
    (
        "not JSON",
        "FAKE: not a JSON document",
        "benchmark points manifest is not valid JSON: Expecting value: line 1 column 1 (char 0)",
    ),
    ("a list", json.dumps([json.loads(_manifest_with())]), _NOT_A_MANIFEST),
    ("an unknown key", _manifest_with(FAKE_key=1), _NOT_A_MANIFEST),
    (
        "schema version 9",
        _manifest_with(schema_version=9),
        "benchmark points manifest schema_version must be 1, 2 or 3, got 9",
    ),
    (
        "a negative value",
        _manifest_with(prefill=[{**_MANIFEST_POINT, "total_kv_read_tokens": -64}]),
        "prefill[0]: total_kv_read_tokens must be >= 0, got -64",
    ),
    (
        "a duplicate point",
        _manifest_with(prefill=[_MANIFEST_POINT, _MANIFEST_POINT]),
        "prefill[1]: duplicate of prefill[0]: (2, 64, 64)",
    ),
    (
        "points that are not uniform",
        _manifest_with(prefill=[{**_MANIFEST_POINT, "total_prefill_tokens": 65}]),
        "prefill[0]: uniform requests only: totals are not divisible by batch_size: "
        "point={'batch_size': 2, 'total_prefill_tokens': 65, 'total_kv_read_tokens': 64}",
    ),
]


@pytest.mark.parametrize(
    ("text", "words"), [row[1:] for row in BAD_MANIFESTS], ids=[row[0].replace(" ", "-") for row in BAD_MANIFESTS]
)
def test_a_points_manifest_the_grid_refuses_is_rejected_before_sglang_is_touched(tmp_path, monkeypatch, text, words):
    launch = _launch(tmp_path, monkeypatch, "prefill", page_size=16, request=_manifest_fields(text))

    # The refusal is the one the collector gives the points file of a plan: the grid module's words in the
    # sentence of the capability table.
    assert rules.points_file_refusal(text, ["prefill"]) == words
    reason = contract.capability_refusal(rules.capabilities(), rules.FEATURE_POINTS_FILE, words)
    assert reason == f"--fpm-benchmark-points-file is not supported with --backend sglang as it is: {words}"
    on_disk = _assert_failed_before_the_grid(launch, 64, f"rejected: {reason}")
    # The request is echoed with its manifest, and nothing of an engine is in the result.
    assert on_disk["request"]["workload"]["points"]["manifest"] == text
    assert "engine" not in on_disk and on_disk["checks"] == []
    # SGLang was not touched: no call of the FAKE engine's world, no recorder directory, no variable.
    assert launch.world.events == ["clock", "write", "sleep"]
    assert not (launch.pod / "sglbench-recorder").exists()
    assert RECORDER_ENV not in os.environ


def test_a_points_manifest_the_grid_takes_runs_its_points(tmp_path, monkeypatch):
    text = _manifest_with()

    launch = _launch(tmp_path, monkeypatch, "prefill", page_size=16, manifest=text)

    assert rules.points_file_refusal(text, ["prefill"]) is None
    on_disk = _assert_accepted(launch)
    assert on_disk["grid"]["source"] == "manifest"
    assert [row["point"]["batch_size"] for row in on_disk["results"]] == [2]


def _assert_manifest_rejected_before_sglang(launch: _Launch, text: str, words: str) -> None:
    """A launch whose points manifest ``text`` was refused with ``words`` in the sentence of the capability
    table: a failed result that echoes the manifest, and nothing of SGLang was touched."""
    reason = f"--fpm-benchmark-points-file is not supported with --backend sglang as it is: {words}"
    on_disk = _assert_failed_before_the_grid(launch, 64, f"rejected: {reason}")
    assert on_disk["request"]["workload"]["points"]["manifest"] == text
    assert "engine" not in on_disk and on_disk["checks"] == []
    # No call of the FAKE engine's world, no recorder directory, no variable.
    assert launch.world.events == ["clock", "write", "sleep"]
    assert not (launch.pod / "sglbench-recorder").exists()
    assert RECORDER_ENV not in os.environ


_NO_DECODE_POINT = (
    "decode: the file holds no point for a phase that runs: add decode points to the file, or plan the prefill "
    "phase alone with --fpm-worker-type prefill"
)
# Points manifests without a point for a phase of the request: (what is asked, the text, the mode of the pod,
# the phases of the request, the words of the rule).
MANIFESTS_WITHOUT_A_POINT = [
    ("a decode request of a file with a prefill point", _manifest_with(), "decode", ["decode"], _NO_DECODE_POINT),
    (
        "a request of both phases of a file with a prefill point",
        _manifest_with(),
        "prefill",
        ["prefill", "decode"],
        _NO_DECODE_POINT,
    ),
    # A file without any point: no request of one phase alone would run it either.
    (
        "a prefill request of a file without a point",
        _manifest_with(prefill=[]),
        "prefill",
        ["prefill"],
        "prefill: the file holds no point for a phase that runs: add prefill points to the file",
    ),
]


@pytest.mark.parametrize(
    ("text", "mode", "phases", "words"),
    [row[1:] for row in MANIFESTS_WITHOUT_A_POINT],
    ids=[row[0].replace(" ", "-") for row in MANIFESTS_WITHOUT_A_POINT],
)
def test_a_points_manifest_without_a_point_for_a_phase_of_the_request_is_rejected_before_sglang_is_touched(
    tmp_path, monkeypatch, text, mode, phases, words
):
    fields = {**_manifest_fields(text), "workload.phases": phases}

    launch = _launch(tmp_path, monkeypatch, mode, page_size=16, request=fields)

    # The refusal is the one the collector gives the points file of a plan that runs these phases.
    assert rules.points_file_refusal(text, phases) == words
    _assert_manifest_rejected_before_sglang(launch, text, words)


def test_a_points_manifest_with_a_point_for_the_phase_of_the_request_alone_runs_that_phase(tmp_path, monkeypatch):
    # The file of the first two rows above: the request of the phase it has a point for runs the point.
    text = _manifest_with()
    assert rules.points_file_refusal(text, ["decode"]) == _NO_DECODE_POINT

    launch = _launch(tmp_path, monkeypatch, "prefill", page_size=16, manifest=text)

    on_disk = _assert_accepted(launch)
    assert on_disk["request"]["workload"]["phases"] == ["prefill"]
    assert [row["point"]["point_type"] for row in on_disk["results"]] == ["prefill"]


def test_a_points_manifest_is_held_for_the_phases_of_the_request_and_for_no_other(tmp_path, monkeypatch):
    # A file with a point of each phase. The totals of the decode point do not divide over its two requests.
    uneven_decode = {"batch_size": 2, "total_kv_read_tokens": 65}
    text = _manifest_with(decode=[uneven_decode])
    words = (
        "decode[0]: uniform requests only: totals are not divisible by batch_size: "
        "point={'batch_size': 2, 'total_kv_read_tokens': 65}"
    )

    # A request that runs both phases is refused for the decode point.
    fields = {**_manifest_fields(text), "workload.phases": ["prefill", "decode"]}
    both = _launch(tmp_path / "both", monkeypatch, "prefill", page_size=16, request=fields)
    _assert_manifest_rejected_before_sglang(both, text, words)

    # The same file in a request that runs prefill alone: the decode point is not held, and the run measures
    # the prefill point.
    prefill = _launch(tmp_path / "prefill", monkeypatch, "prefill", page_size=16, manifest=text)
    on_disk = _assert_accepted(prefill)
    assert [row["point"]["point_type"] for row in on_disk["results"]] == ["prefill"]


def test_exit_code_70_and_a_failed_result_for_an_unexpected_error(tmp_path, monkeypatch, capsys):
    def prepare(world, _pod_dir):
        world.raises["platform_facts"] = TypeError("FAKE: get_platform().is_cuda is None, not a bool")

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    reason = "internal_error: TypeError: FAKE: get_platform().is_cuda is None, not a bool"
    _assert_failed_before_the_grid(launch, 70, reason)
    assert "build_engine" not in launch.world.events and "shutdown" not in launch.world.events
    assert _stderr_lines(capsys)[-2] == f"[sglbench] FAILED: {reason}"


# Launches that are refused without a file, before a request is known or for a request of another backend:
# (what is wrong, the reason the launcher prints, whether the reason is the whole line or its beginning).
# ``{request}`` is the path of the request file, ``{results}`` the folder the request would write to.
_USAGE = "usage: sglbench_launcher.py --request <request file> -- <SGLang arguments>"
_NOT_THE_COMMAND_LINE = f"the command line is not the launcher's; {_USAGE}"
# FAKE: a digest that is the one of another text than the manifest it travels with.
_DIGEST_OF_ANOTHER_TEXT = hashlib.sha256(b"FAKE: another points manifest").hexdigest()
_NO_FILE_WITHOUT_A_REQUEST = "no result file was written: only a request that was read names the output path"
_NO_FILE_FOR_ANOTHER_BACKEND = (
    "no result file was written or deleted: a result of this launcher is one of SGLang, "
    "which is not the backend of the request"
)
NO_REQUEST_LAUNCHES = [
    ("no argument", _NOT_THE_COMMAND_LINE, True),
    ("no separator", _NOT_THE_COMMAND_LINE, True),
    ("another flag first", _NOT_THE_COMMAND_LINE, True),
    ("a word before the separator", _NOT_THE_COMMAND_LINE, True),
    ("an empty path", _NOT_THE_COMMAND_LINE, True),
    ("a file that is not there", "the request file '{request}' cannot be read: FileNotFoundError: ", False),
    ("a file that is not JSON", "the request file '{request}' is refused: ", False),
    ("an unknown key", "the request file '{request}' is refused: request: unknown key \"unknown\"", True),
    (
        "an output path that names no file",
        "the request file '{request}' is refused: request.run.output_path: must name a file, got \"{results}/\"",
        True,
    ),
    # The digest of a manifest is the one of its text: the reader's refusal, with both digests.
    (
        "a points digest of another text",
        "the request file '{request}' is refused: request.workload.points.sha256: is "
        + _DIGEST_OF_ANOTHER_TEXT
        + ", the SHA-256 of the UTF-8 bytes of the manifest is "
        + hashlib.sha256(_manifest_with().encode("utf-8")).hexdigest(),
        True,
    ),
    # A request the reader takes and another backend's launcher runs: the contract's refusal.
    ("a request for vllm", "the request is for the backend 'vllm', not for 'sglang'", True),
    ("a request for trtllm", "the request is for the backend 'trtllm', not for 'sglang'", True),
    # The backend is held before the input files: a request of another backend whose own file is the rank
    # file it names is refused for its backend, with the note of another backend.
    (
        "a request for vllm that is its own rank file",
        "the request is for the backend 'vllm', not for 'sglang'",
        True,
    ),
]


@pytest.mark.parametrize(("wrong", "reason", "whole"), NO_REQUEST_LAUNCHES, ids=[row[0] for row in NO_REQUEST_LAUNCHES])
def test_exit_code_64_and_no_file_when_the_command_line_or_the_request_cannot_be_taken(
    tmp_path, monkeypatch, capsys, wrong, reason, whole
):
    world = _FakeWorld()
    _install_fakes(monkeypatch, world)
    results = tmp_path / "results"
    document = _request_document("prefill", str(results / "benchmark.json"))
    if wrong == "an unknown key":
        document["unknown"] = 1
    if wrong == "an output path that names no file":
        _put(document, "run.output_path", f"{results}/")
    if wrong == "a points digest of another text":
        for path, value in _manifest_fields(_manifest_with()).items():
            _put(document, path, value)
        _put(document, "workload.points.sha256", _DIGEST_OF_ANOTHER_TEXT)
    another_backend = wrong.startswith("a request for ")
    if another_backend:
        _put(document, "target.backend", wrong.removeprefix("a request for ").split()[0])
    if wrong.endswith("that is its own rank file"):
        # The output path is the place the request file is written to below.
        _put(document, "run.output_path", str(tmp_path / "FAKE-request" / "request.json"))
    request_path = _write_request(tmp_path / "FAKE-request", document)
    if wrong.endswith("that is its own rank file"):
        # The launch has both faults: the check of the input files would refuse it as well.
        read = core_driver.read_request(str(request_path))["request"]
        assert core_driver.input_problem(read, str(request_path), None) == (
            f"the request file {str(request_path)!r} is one of the result files of the run"
        )
    if wrong == "a file that is not there":
        request_path.unlink()
    if wrong == "a file that is not JSON":
        request_path.write_text("FAKE: not a JSON document", encoding="utf-8")
    engine_argv = _fake_sglang_argv()
    argv = {
        "no argument": [],
        "no separator": ["--request", str(request_path), *engine_argv],
        "another flag first": ["--benchmark-mode", "prefill", *_command(request_path, engine_argv)],
        "a word before the separator": ["--request", str(request_path), "--benchmark-mode", "prefill", "--"],
        "an empty path": _command("", engine_argv),
    }.get(wrong, _command(request_path, engine_argv))
    before = _tree(tmp_path)

    code = launcher.main(argv)

    # The exit code of a rejection, and not the 2 an argument parser would end the process with.
    assert code == 64
    # The clock was read, and nothing else happened: no file was written and none was deleted.
    assert world.events == ["clock"] and not results.exists()
    assert _tree(tmp_path) == before
    first, second = _stderr_lines(capsys)
    expected = "[sglbench] FAILED: rejected: " + reason.format(request=request_path, results=results)
    assert first == expected if whole else first.startswith(expected)
    # Why there is no file: without a request no output path is known, and for a request of another backend
    # no result of this launcher would be a valid one.
    note = _NO_FILE_FOR_ANOTHER_BACKEND if another_backend else _NO_FILE_WITHOUT_A_REQUEST
    assert second == f"[sglbench] {note}"


def test_the_launchers_names_of_the_exit_codes_are_the_codes_the_contract_gives_a_run():
    # The code that stands in for the launcher in the tests of the gate ends with these names, and the gate
    # holds its own codes apart from these numbers (collector/fpm_forward/runtime/fpm_exec.sh).
    failed = artifact.STATUS_FAILED
    assert launcher.EXIT_COMPLETE == contract.exit_code(artifact.STATUS_COMPLETE) == 0
    assert launcher.EXIT_PARTIAL == contract.exit_code(artifact.STATUS_PARTIAL) == 66
    assert launcher.EXIT_REJECTED == contract.exit_code(failed, driver.REASON_REJECTED) == 64
    assert launcher.EXIT_FAILED == contract.exit_code(failed, driver.REASON_DECODE_CONTEXT) == 65
    assert launcher.EXIT_INTERNAL == contract.exit_code(failed, driver.REASON_INTERNAL) == 70


def test_exit_code_70_and_no_file_when_not_even_a_failed_result_can_be_built(tmp_path, monkeypatch, capsys):
    world = _FakeWorld()
    _install_fakes(monkeypatch, world)
    results = tmp_path / "results"
    results.mkdir()
    (results / "benchmark.json").write_text('{"stale": "rank"}', encoding="utf-8")
    request_path = _write_request(tmp_path / "FAKE-request", _request_document("prefill", f"{results}/benchmark.json"))

    # FAKE: an environment record that no result can hold. The driver builds the barest failed result of a
    # launch once, at its start, and refuses this one.
    def fake_record(_environment, declared, *_names):
        return {"retired_set": ["FAKE_NAME_THAT_IS_NOT_RETIRED"], "engine": {}, "declared": dict(declared)}

    monkeypatch.setattr(contract, "environment_record", fake_record)
    before = _tree(tmp_path)

    code = launcher.main(_command(request_path, _fake_sglang_argv()))

    assert code == 70
    # Nothing was started, and the file of the earlier run is still there: no result of this launch replaces it.
    assert world.events == ["clock"] and _tree(tmp_path) == before
    first, second = _stderr_lines(capsys)
    assert first.startswith("[sglbench] FAILED: internal_error: no result can be written for this launch: ")
    assert second == "[sglbench] no result file was written or deleted"


@pytest.mark.parametrize("named", ["the output path", "the file of another rank", "a link to the merged file"])
def test_exit_code_64_and_nothing_deleted_when_the_request_file_is_a_result_file(tmp_path, monkeypatch, capsys, named):
    # The result files of an earlier run are deleted at the start and a failed result is written at the end:
    # a request file under one of their names would be gone before the run could echo it.
    world = _FakeWorld()
    _install_fakes(monkeypatch, world)
    results = tmp_path / "results"
    results.mkdir()
    output = results / "benchmark.json"
    if named == "the output path":
        request_path = output
    elif named == "the file of another rank":
        request_path = results / "benchmark_dp3.json"
    else:
        request_path = tmp_path / "request.json"
        request_path.symlink_to(results / "benchmark_merged.json")
    text = json.dumps(_request_document("prefill", str(output)))
    request_path.write_text(text, encoding="utf-8")
    before = sorted(path.name for path in results.iterdir())

    code = launcher.main(_command(request_path, _fake_sglang_argv()))

    # Refused before the cleanup that would delete the file and before the failed result that would replace it.
    assert code == 64
    assert world.events == ["clock"]
    assert request_path.read_text(encoding="utf-8") == text
    assert sorted(path.name for path in results.iterdir()) == before
    assert _stderr_lines(capsys) == [
        f"[sglbench] FAILED: rejected: the request file '{request_path}' is one of the result files of the run",
        "[sglbench] no result file was written or deleted: one of them is an input file of the run",
    ]


@pytest.mark.parametrize("named", ["the output path", "a link to the file of another rank", "the cached file of a URL"])
def test_exit_code_64_and_nothing_deleted_when_the_dataset_file_is_a_result_file(tmp_path, monkeypatch, capsys, named):
    # The dataset of a text run is read after the old result files were deleted: under one of their names
    # it would be gone before it was opened, and the failed result would then be written in its place.
    world = _FakeWorld()
    _install_fakes(monkeypatch, world)
    results = tmp_path / "results"
    results.mkdir()
    output = results / "benchmark.json"
    document = _request_document("decode", str(output))
    text = b'[{"conversations": []}]'
    said = "the dataset file"
    if named == "the output path":
        dataset = output
    elif named == "a link to the file of another rank":
        dataset = tmp_path / "dataset.json"
        dataset.symlink_to(results / "benchmark_dp1.json")
    else:
        # An address is kept in the cache folder under the last part of its path. An earlier run left it
        # there, and the cache folder is the results folder.
        dataset = results / "benchmark_merged.json"
        said = "the cached dataset file"
        _put(document, "content.dataset.cache_dir", str(results))
    dataset.write_bytes(text)
    before = sorted(path.name for path in results.iterdir())
    address = "https://example.invalid/data/benchmark_merged.json?x=1"
    _put(document, "content.dataset.uri", str(dataset) if said == "the dataset file" else address)
    request_path = _write_request(tmp_path / "FAKE-request", document)

    code = launcher.main(_command(request_path, _fake_sglang_argv()))

    assert code == 64
    assert world.events == ["clock"]
    assert dataset.read_bytes() == text
    assert sorted(path.name for path in results.iterdir()) == before
    assert _stderr_lines(capsys) == [
        f"[sglbench] FAILED: rejected: {said} '{dataset}' is one of the result files of the run",
        "[sglbench] no result file was written or deleted: one of them is an input file of the run",
    ]


def test_exit_code_64_when_a_dataset_url_would_be_fetched_to_the_name_of_a_rank_file(tmp_path, monkeypatch, capsys):
    # A cold cache: nothing is there yet. The download would put the dataset where the file of rank 1 goes.
    world = _FakeWorld()
    _install_fakes(monkeypatch, world)
    results = tmp_path / "results"
    results.mkdir()
    place = results / "benchmark_dp1.json"
    document = _request_document("decode", f"{results}/benchmark.json")
    _put(document, "content.dataset.cache_dir", str(results))
    _put(document, "content.dataset.uri", "https://example.invalid/data/benchmark_dp1.json")
    request_path = _write_request(tmp_path / "FAKE-request", document)

    code = launcher.main(_command(request_path, _fake_sglang_argv()))

    assert code == 64
    assert world.events == ["clock"] and list(results.iterdir()) == []
    assert _stderr_lines(capsys) == [
        f"[sglbench] FAILED: rejected: the cached dataset file '{place}' is one of the result files of the run",
        "[sglbench] no result file was written or deleted: one of them is an input file of the run",
    ]


def test_a_dataset_under_another_name_than_the_result_files_does_not_end_the_launch_without_a_file(tmp_path):
    # Beside the result files under a name of its own, and an address whose cached file has such a name: the
    # launch gets as far as a result file, which then says what is wrong with the place.
    dataset = tmp_path / "dataset.json"
    dataset.write_bytes(b"[]")
    (tmp_path / "benchmark_dp1.json").write_text("{}", encoding="utf-8")  # left by an earlier run
    request_path = str(tmp_path / "FAKE-request" / "request.json")

    for uri in (str(dataset), "https://example.invalid/benchmark.json"):
        document = _request_document("decode", f"{tmp_path}/benchmark.json")
        _put(document, "content.dataset.uri", uri)
        request = contract.read_request(document)
        assert core_driver.input_problem(request, request_path, None) is None
        assert core_driver.table_problem(rules.RULES, request, document) is None
        assert launcher._request_problem(request, request_path, None) is None


@pytest.mark.parametrize("place", ["a local file", "the cache folder of an address"])
def test_a_dataset_elsewhere_in_the_folder_of_the_result_files_is_rejected_with_a_failed_result(
    tmp_path, monkeypatch, place
):
    # The collector copies the folder of the result files whole, as what the run wrote: an input of the run
    # lies outside it.
    cell, pod_dir = _new_pod(tmp_path, "decode")
    if place == "a local file":
        inside, _ = _write_fake_dataset(pod_dir / "inputs", _fake_dataset_records())
        fields = {"content.dataset.uri": str(inside)}
    else:
        # Nothing is fetched for a place that is refused: ``urlopen`` is a refusal in every test.
        inside = pod_dir / "cache" / FAKE_DATASET_NAME
        fields = {"content.dataset.uri": FAKE_DATASET_URL, "content.dataset.cache_dir": str(pod_dir / "cache")}
    before = _tree(pod_dir)

    launch = _launch_text(tmp_path, monkeypatch, "decode", pod=(cell, pod_dir), request=fields)

    reason = (
        f"rejected: the dataset file '{inside}' lies in the folder of the result files, '{pod_dir}'; the inputs of "
        "a run lie outside it"
    )
    _assert_failed_before_the_grid(launch, 64, reason)
    # Refused before the engine was built, and the files that were in the folder are as they were.
    assert "build_engine" not in launch.world.events
    assert {name: data for name, data in _tree(pod_dir).items() if name in before} == before


def test_old_rank_files_are_deleted_in_the_directory_the_output_path_reaches(tmp_path):
    # /a/link is a link to /b/subdir, so /a/link/../benchmark.json is /b/benchmark.json: that is where the
    # writer puts the files, and not /a, which the path names once ``..`` is collapsed as text.
    (tmp_path / "b" / "subdir").mkdir(parents=True)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "link").symlink_to(tmp_path / "b" / "subdir")
    stale = tmp_path / "b" / "benchmark_dp1.json"
    bystander = tmp_path / "a" / "benchmark_dp1.json"
    for path in (stale, bystander, tmp_path / "b" / "benchmark.json", tmp_path / "b" / "benchmark_merged.json"):
        path.write_text("{}")

    core_driver.remove_old_outputs(f"{tmp_path}/a/link/../benchmark.json")

    assert sorted(path.name for path in (tmp_path / "b").iterdir()) == ["subdir"]
    assert bystander.exists()


# ---------------------------------------------------------------------------------------------------------------
# Order at the end of a run that ends by itself: shutdown, write, wait
# ---------------------------------------------------------------------------------------------------------------


def test_shutdown_comes_before_the_write_and_the_wait_after_it(tmp_path, monkeypatch, capsys):
    seen = {}

    def prepare(world, pod_dir):
        def at_shutdown():
            seen["files_at_shutdown"] = sorted(path.name for path in pod_dir.glob("benchmark*"))

        def at_sleep(seconds):
            seen.setdefault("sleeps", []).append(seconds)
            seen["files_at_wait"] = sorted(path.name for path in pod_dir.glob("benchmark*"))
            seen["tree_at_wait"] = _tree(pod_dir)
            seen["handlers"] = [signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)]
            seen.setdefault("stderr_at_wait", capsys.readouterr().err)

        world.hooks["shutdown"] = at_shutdown
        world.clock.on_sleep.append(at_sleep)

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    assert launch.code == 0
    assert launch.world.events[-3:] == ["shutdown", "write", "sleep"]
    assert launch.world.shutdowns == 1
    # Nobody told the run to stop, so SGLang's watchdog of its child processes was left alone.
    assert "stop_subprocess_watchdog" not in launch.world.events
    # The outcome is printed before the wait begins.
    assert "[sglbench] complete: wrote" in seen["stderr_at_wait"]
    # No result file existed when the engine was shut down; both existed when the wait began.
    assert seen["files_at_shutdown"] == []
    assert seen["files_at_wait"] == ["benchmark.json", "benchmark_merged.json"]
    # The wait is one sleep of five seconds on the fake clock, and nothing is written during or after it.
    assert seen["sleeps"] == [5.0]
    assert _tree(launch.pod) == seen["tree_at_wait"]
    # SIGTERM and SIGINT were ignored from the start of the write on.
    assert seen["handlers"] == [signal.SIG_IGN, signal.SIG_IGN]


def test_a_shutdown_error_does_not_spoil_a_complete_run(tmp_path, monkeypatch, capsys):
    def prepare(world, _pod_dir):
        world.raises["shutdown"] = RuntimeError("FAKE: 2 child processes\nwere not reaped in 60 s")

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    on_disk = _assert_accepted(launch)
    text = "RuntimeError: FAKE: 2 child processes were not reaped in 60 s"
    assert on_disk["diagnostics"] == [{"kind": SHUTDOWN_ERROR_KIND, "error": text}]
    assert launch.world.events[-3:] == ["shutdown", "write", "sleep"]
    lines = _stderr_lines(capsys)
    assert f"[sglbench] the engine shutdown failed: {text}" in lines
    assert not any(line.startswith("[sglbench] FAILED") for line in lines)


def test_a_failed_write_is_printed_and_ends_with_exit_code_70(tmp_path, monkeypatch, capsys):
    def prepare(world, pod_dir):
        # The results directory is taken away while the engine shuts down.
        world.hooks["shutdown"] = lambda: shutil.rmtree(pod_dir)

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    assert launch.code == 70 and not launch.pod.exists()
    (line,) = [line for line in _stderr_lines(capsys) if line.startswith("[sglbench] FAILED: ")]
    assert line.startswith("[sglbench] FAILED: internal_error: the result files could not be written: ")
    assert "FileNotFoundError" in line
    assert launch.world.events[-3:] == ["shutdown", "write", "sleep"]


def test_a_failed_write_does_not_hide_the_first_reason(tmp_path, monkeypatch, capsys):
    def prepare(world, pod_dir):
        # The pod finds expert layers in a model the request takes for a dense one and asks seeded ids for.
        # That is refused right after the model config was read.
        world.experts = {"num_experts": 8}
        world.hooks["model_expert_keys"] = lambda: shutil.rmtree(pod_dir)

    launch = _launch(
        tmp_path,
        monkeypatch,
        "prefill",
        prepare=prepare,
        request={"content.source": "seeded_token_ids", "target.model.has_expert_layers": False},
    )

    assert launch.code == 64
    lines = _stderr_lines(capsys)
    assert lines[-2] == f"[sglbench] FAILED: rejected: {_SEEDED_WITH_EXPERTS.format('num_experts=8')}"
    assert lines[-1].startswith("[sglbench] the failed result could not be written: FileNotFoundError")


# ---------------------------------------------------------------------------------------------------------------
# A standard error that takes no lines
# ---------------------------------------------------------------------------------------------------------------


class _FakeGoneStderr:
    """FAKE standard error whose reader goes away: it takes ``good_writes`` writes, and from then on every
    write fails as on a pipe without a reader, and every flush after such a write."""

    def __init__(self, good_writes: int = 0) -> None:
        self.good_writes = good_writes
        self.taken: list[str] = []
        self.refused: list[str] = []

    def write(self, text: str) -> int:
        if len(self.taken) < self.good_writes:
            self.taken.append(text)
            return len(text)
        self.refused.append(text)
        raise BrokenPipeError(32, "FAKE broken pipe")

    def flush(self) -> None:
        if self.refused:
            raise BrokenPipeError(32, "FAKE broken pipe")


@pytest.fixture
def lose_stderr(monkeypatch):
    """Returns a function that puts a ``_FakeGoneStderr`` in the place of ``sys.stderr``.

    pytest puts the stream of before back after the test. The sink the launcher opened is closed here.
    """

    def lose(good_writes: int = 0) -> _FakeGoneStderr:
        stream = _FakeGoneStderr(good_writes)
        monkeypatch.setattr(sys, "stderr", stream)
        return stream

    yield lose
    if getattr(sys.stderr, "name", None) == os.devnull:
        sys.stderr.close()


def _fake_unexpected_error(world, _pod_dir):
    world.raises["platform_facts"] = TypeError("FAKE: get_platform().is_cuda is None, not a bool")


# What happens in the launch, and the exit code and the status of the result it must end with.
GONE_STDERR_LAUNCHES = [
    pytest.param(None, 0, "complete", id="a complete run"),
    pytest.param(_fake_unexpected_error, 70, "failed", id="an unexpected error"),
]


# With 0 the reader has gone before the launcher's first line. With 2 it goes right after that line, which is
# two writes, so that in the launch with an unexpected error the traceback is the first thing that fails.
@pytest.mark.parametrize("good_writes", [0, 2])
@pytest.mark.parametrize(("prepare", "code", "status"), GONE_STDERR_LAUNCHES)
def test_a_launch_whose_stderr_takes_no_lines_ends_with_the_code_and_the_files_of_its_outcome(
    tmp_path, monkeypatch, lose_stderr, prepare, code, status, good_writes
):
    gone = lose_stderr(good_writes)

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    assert launch.code == code
    on_disk = launch.artifact()
    assert on_disk["status"] == status
    if status == "complete":
        _assert_accepted(launch)
    else:
        _assert_failed(launch, code, "internal_error: TypeError: FAKE: get_platform().is_cuda is None, not a bool")
    # The files were written and the final wait was kept.
    assert launch.world.events[-2:] == ["write", "sleep"]
    # One print failed on the stream and none was tried on it afterwards: the rest went to the sink.
    assert len(gone.taken) == good_writes and len(gone.refused) == 1
    assert sys.stderr is not gone and sys.stderr.name == os.devnull


def _bare_environ() -> dict[str, str]:
    """The environment of a child that must not read this session's variables: ``PATH``, and what the dynamic
    loader reads. A Python built with a shared library (the one a CI runner installs) finds ``libpython``
    through ``LD_LIBRARY_PATH`` and does not start without it."""
    loader = {name: os.environ[name] for name in ("LD_LIBRARY_PATH",) if name in os.environ}
    return {"PATH": os.environ.get("PATH", ""), **loader}


# A child process that runs the launcher without SGLang. It waits until the test has closed its standard input,
# which the test does once the reader of the child's standard error is gone, or kept.
_LAUNCH_WITHOUT_SGLANG = """
import sys

sys.stdin.read()


class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "sglang":
            raise ImportError("refused in this test: " + name)
        return None


sys.meta_path.insert(0, Refuse())
sys.path.append(sys.argv[1])
import selfbench_driver
import sglbench_launcher

# No gate polls the files of this test, so the launcher need not stay alive for it.
selfbench_driver.FINAL_WAIT_SECONDS = 0.0
sys.exit(sglbench_launcher.main(sys.argv[2:]))
"""


@pytest.mark.parametrize(
    ("fields", "code", "error"),
    [
        (
            {"workload.imbalanced": True},
            64,
            "rejected: workload.imbalanced = true is not supported: every request of a point is the same here",
        ),
        ({}, 70, "internal_error: ImportError: refused in this test: sglang"),
    ],
    ids=["a refused request", "a start without SGLang"],
)
def test_a_process_whose_stderr_reader_has_gone_exits_with_the_code_of_its_outcome(tmp_path, fields, code, error):
    """A real process and a real pipe. Python makes the exit status 120 when it cannot flush standard error at
    the end, whatever ``main`` returned, and only a process of its own shows that."""
    seen = {}
    for reader in ("kept", "gone"):
        output = tmp_path / reader / "benchmark.json"
        document = _request_document("prefill", str(output))
        for path, value in fields.items():
            _put(document, path, value)
        request_path = _write_request(tmp_path / f"FAKE-request-{reader}", document)
        command = [sys.executable, "-I", "-S", "-B", "-c", _LAUNCH_WITHOUT_SGLANG, str(RUNTIME)]
        command += _command(request_path, _fake_sglang_argv())
        read_end, write_end = os.pipe()
        try:
            child = subprocess.Popen(
                command,
                cwd=tmp_path,
                env=_bare_environ(),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=write_end,
            )
        finally:
            os.close(write_end)
        # A child that stalls is killed: that ends the read of its standard error too, which has no timeout.
        watchdog = threading.Timer(120, child.kill)
        watchdog.start()
        try:
            with os.fdopen(read_end, encoding="utf-8") as stderr:
                if reader == "gone":
                    stderr.close()
                # The child starts the launcher now.
                child.stdin.close()
                said = "" if stderr.closed else stderr.read()
            returncode = child.wait(timeout=120)
        finally:
            watchdog.cancel()
            if child.poll() is None:
                child.kill()
                child.wait()
        on_disk = json.loads(output.read_text(encoding="utf-8"))
        seen[reader] = (returncode, on_disk["status"], on_disk["error"])
        if reader == "kept":
            assert f"[sglbench] FAILED: {error}\n" in said

    # The same exit code and the same failed result, with a reader and without one.
    assert seen == {"kept": (code, "failed", _error(error)), "gone": (code, "failed", _error(error))}


# ---------------------------------------------------------------------------------------------------------------
# Stops
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("signum", "name"), [(signal.SIGTERM, "SIGTERM"), (signal.SIGINT, "SIGINT")])
@pytest.mark.parametrize("where", ["resolve", "build_engine"])
def test_a_signal_before_the_first_request_is_recorded_as_a_stop(tmp_path, monkeypatch, where, signum, name):
    def prepare(world, _pod_dir):
        world.hooks[where] = lambda: _deliver(signum)

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    _assert_failed_before_the_grid(launch, 65, f"stopped: signal {name}")
    # The engine object never came back from the build, so there is no watchdog to stop and nothing to shut
    # down.
    assert launch.world.events[-3:] == [where, "write", "sleep"]
    assert launch.world.shutdowns == 0


def test_a_signal_in_the_sweep_stops_the_watchdog_writes_and_only_then_shuts_the_engine_down(
    tmp_path, monkeypatch, capsys
):
    victim = _planned("decode").points[1]
    seen = {}

    def prepare(world, pod_dir):
        def files():
            return sorted(path.name for path in pod_dir.glob("benchmark*"))

        def at_shutdown():
            seen["files_at_shutdown"] = files()
            seen["handlers_at_shutdown"] = [signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)]
            seen["tree_at_shutdown"] = _tree(pod_dir)

        world.call_faults[(victim.benchmark_id, "run", 0)] = "sigterm"
        world.hooks["stop_subprocess_watchdog"] = lambda: seen.update(files_at_watchdog=files())
        world.hooks["shutdown"] = at_shutdown
        # SGLang's shutdown can raise when its child processes are slow to end.
        world.raises["shutdown"] = RuntimeError("FAKE: 2 child processes were not reaped in 60 s")

    launch = _launch(tmp_path, monkeypatch, "decode", prepare=prepare)

    on_disk = _assert_failed(launch, 65, "stopped: signal SIGTERM")
    assert on_disk["coverage"]["completed_points"] == victim.benchmark_id - 1
    # Whoever sent the stop waits a limited time, so the file comes first: the watchdog, which would end the
    # process when a scheduler process ends, is stopped; the file is written; then the engine is shut down.
    assert launch.world.events[-4:] == ["stop_subprocess_watchdog", "write", "shutdown", "sleep"]
    assert seen["files_at_watchdog"] == []
    assert seen["files_at_shutdown"] == ["benchmark.json"]
    assert seen["handlers_at_shutdown"] == [signal.SIG_IGN, signal.SIG_IGN]
    # The file is written once. What the shutdown raised afterwards is on standard error and not in the file.
    assert _tree(launch.pod) == seen["tree_at_shutdown"]
    assert on_disk["diagnostics"] == []
    lines = _stderr_lines(capsys)
    assert lines[-3:] == [
        "[sglbench] FAILED: stopped: signal SIGTERM",
        f"[sglbench] wrote the failed result {launch.rank_path}",
        "[sglbench] the engine shutdown failed: RuntimeError: FAKE: 2 child processes were not reaped in 60 s",
    ]


def test_a_stop_signal_sglang_took_for_itself_ends_the_run_as_stopped(tmp_path, monkeypatch):
    victim = _planned("prefill").points[2]

    def prepare(world, _pod_dir):
        # FAKE of SGLang once it owns the stop signals: its handler notes the signal, and the call goes on.
        world.call_faults[(victim.benchmark_id, "warm", 0)] = "sglang_flag"

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    on_disk = launch.artifact()
    assert on_disk["error"]["reason"] == "stopped" and on_disk["stop_reason"] == "signal"
    _assert_failed(launch, 65, on_disk["errors"][0])
    assert on_disk["error"]["detail"].startswith("the run was told to stop; the engine said so after ")
    # The point the call belonged to is not a row, and the order at the end is the one of a stop.
    assert on_disk["coverage"]["completed_points"] == victim.benchmark_id - 1
    assert launch.world.events[-4:] == ["stop_subprocess_watchdog", "write", "shutdown", "sleep"]


def test_a_stop_that_an_engine_call_swallowed_ends_the_run_as_stopped_after_that_call(tmp_path, monkeypatch):
    victim = _planned("decode").points[1]
    key = (victim.benchmark_id, "run", 0)

    def prepare(world, _pod_dir):
        world.call_faults[key] = "sigterm_swallowed"

    launch = _launch(tmp_path, monkeypatch, "decode", prepare=prepare)

    # SGLang's own flag stayed false, and the call ended with an error of the engine. The launcher had noted
    # the signal, and that alone answered the driver's question after the call.
    assert launch.world.stop_flags.gracefully_exit is False
    detail = (
        f"the run was told to stop; the engine said so after the run call of benchmark_id={victim.benchmark_id}, "
        "which raised EngineCallError: FAKE: the engine call was interrupted"
    )
    on_disk = _assert_failed(launch, 65, f"stopped: {detail}")
    assert on_disk["stop_reason"] == "signal"
    # Nothing was sent after that call, the point it belonged to is not a row, and the order at the end is
    # the one of a stop.
    assert launch.world.calls[-1].key == key
    assert on_disk["coverage"]["completed_points"] == victim.benchmark_id - 1
    assert launch.world.events[-4:] == ["stop_subprocess_watchdog", "write", "shutdown", "sleep"]


def test_a_signal_between_the_end_of_the_sweep_and_the_close_gets_the_order_of_a_stop(tmp_path, monkeypatch):
    disarm = core_driver.SignalStops.disarm

    def disarm_and_signal(stops):
        disarm(stops)
        # FAKE: the signal arrives when the sweep has ended and the engine is not closed yet.
        _deliver(signal.SIGTERM)

    monkeypatch.setattr(core_driver.SignalStops, "disarm", disarm_and_signal)

    launch = _launch(tmp_path, monkeypatch, "decode")

    # Every point completed, and the run is failed: the signal came before the write.
    on_disk = _assert_failed(launch, 65, "stopped: signal SIGTERM before the result files were written")
    assert on_disk["coverage"]["completed_points"] == on_disk["coverage"]["expected_points"] > 0
    # Whoever sent the signal waits a limited time: the watchdog is stopped, the files are written, and only
    # then the engine is shut down, once.
    assert launch.world.events[-4:] == ["stop_subprocess_watchdog", "write", "shutdown", "sleep"]
    assert launch.world.shutdowns == 1


def test_a_signal_during_the_shutdown_fails_the_run_because_nothing_is_written_yet(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        world.hooks["shutdown"] = lambda: _deliver(signal.SIGTERM)

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    # Every point completed, and the run is still failed: the signal came before the write.
    on_disk = _assert_failed(launch, 65, "stopped: signal SIGTERM before the result files were written")
    assert on_disk["coverage"]["completed_points"] == on_disk["coverage"]["expected_points"] > 0
    # The engine was shut down already, and is not shut down a second time.
    assert launch.world.events[-3:] == ["shutdown", "write", "sleep"]
    assert launch.world.shutdowns == 1


def test_no_signal_changes_anything_once_the_final_write_has_started(tmp_path, monkeypatch):
    seen = {}

    def prepare(world, pod_dir):
        def at_wait(_seconds):
            seen["tree"] = _tree(pod_dir)
            seen["handlers"] = [signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)]
            # The gate sends SIGTERM to the process group once it has accepted the files.
            _deliver(signal.SIGTERM)
            _deliver(signal.SIGINT)
            _deliver(signal.SIGTERM)

        world.clock.on_sleep.append(at_wait)

    launch = _launch(tmp_path, monkeypatch, "decode", prepare=prepare)

    assert seen["handlers"] == [signal.SIG_IGN, signal.SIG_IGN]
    assert launch.code == 0
    assert _tree(launch.pod) == seen["tree"]
    assert launch.world.events.count("write") == 1 and launch.world.events[-1] == "sleep"
    _assert_accepted(launch)


def test_the_stop_exception_leaves_an_event_loop_and_is_raised_once():
    # asyncio lets only SystemExit and KeyboardInterrupt leave a callback or a task step.
    assert issubclass(core_driver.StopRequested, SystemExit)
    assert not issubclass(core_driver.StopRequested, Exception)
    stops = core_driver.SignalStops()
    stops.install()
    assert signal.getsignal(signal.SIGTERM) == signal.getsignal(signal.SIGINT)

    with pytest.raises(core_driver.StopRequested) as raised:
        _deliver(signal.SIGINT)
    assert raised.value.what == "signal SIGINT"
    # The handler disarmed itself: a second signal is noted and does not interrupt the handling of the first.
    _deliver(signal.SIGTERM)
    assert stops.late == ["SIGTERM"]
    # Armed again and then disarmed by hand, the handler notes both signals and raises nothing.
    stops.install()
    stops.disarm()
    _deliver(signal.SIGTERM)
    _deliver(signal.SIGINT)
    assert stops.late == ["SIGTERM", "SIGTERM", "SIGINT"]


# What a stopped launch leaves behind, state by state in the order of a launch: the exit code of the process,
# the result files, and what every rank file says. It is the rule of ``selfbench_contract.py`` (the statuses in
# its module docstring, ``exit_code``, ``DETAIL_TIME_BUDGET_PASSED``) as ``sglbench_launcher.py`` and
# ``sglbench_driver.py`` keep it. A row names nothing of the FAKE engine, so the same rows can be held against
# the producer of another backend; ``STOP_DELIVERIES`` says how the FAKE world brings each state about. A stop
# in the sweep arrives in the second point of the grid. A time budget that ends the sweep passes while the
# second point is measured, so that point is the last one with a row.
#
# ``exit_code``                       the exit code of the process
# ``status``, ``valid``               of every rank file
# ``error_reason``, ``error_detail``  ``error.reason`` and ``error.detail``; None for a result without an error
# ``stop_reason``                     of every rank file
# ``errors``                          the lines of ``errors``
# ``blocks``                          True: the result has its ``engine``, ``protocol`` and ``grid`` blocks;
#                                     False: it has none of the three; None: the row leaves it open. Two stops
#                                     inside the driver have no row: one before the headers of the engine are
#                                     accepted has none of the three, and one after the facts of the engine are
#                                     checked and before the grid exists keeps the ``engine`` block alone
#                                     (``sglbench_driver.py`` ``BenchmarkRun._payload``)
# ``completed_points``                ``coverage.completed_points``: a count, or "every" for each point of the grid
# ``rows``                            how many rows ``results`` holds, a count or "every": the first points of
#                                     the grid, in its order
# ``merged_file``                     whether the merged file lies beside the rank files
#
# In a text, ``{signal}`` is the name of the stop signal, ``{completed}`` and ``{expected}`` are the two counts of
# ``coverage``, ``{time_budget_passed}`` is the sentence of the contract, and ``*`` is any text: a failure that
# is no stop has a reason and a detail of its own. The other words of a detail and of a line of ``errors`` are
# the ones this launcher writes (``selfbench_driver.py`` ``SignalStops`` and ``_finish``, ``sglbench_artifact.py``
# ``build_rank_artifact``); the contract fixes the sentence of the time budget and no other.
STOP_OUTCOMES = {
    "before_the_build": {
        "exit_code": 65,
        "status": "failed",
        "valid": False,
        "error_reason": "stopped",
        "error_detail": "signal {signal}",
        "stop_reason": "signal",
        "errors": ["stopped: signal {signal}"],
        "blocks": False,
        "completed_points": 0,
        "rows": 0,
        "merged_file": False,
    },
    "in_the_build": {
        "exit_code": 65,
        "status": "failed",
        "valid": False,
        "error_reason": "stopped",
        "error_detail": "signal {signal}",
        "stop_reason": "signal",
        "errors": ["stopped: signal {signal}"],
        "blocks": False,
        "completed_points": 0,
        "rows": 0,
        "merged_file": False,
    },
    "while_the_texts_are_encoded": {
        "exit_code": 65,
        "status": "failed",
        "valid": False,
        "error_reason": "stopped",
        "error_detail": "signal {signal}",
        "stop_reason": "signal",
        "errors": ["stopped: signal {signal}"],
        "blocks": None,
        "completed_points": 0,
        "rows": 0,
        "merged_file": False,
    },
    "in_the_self_test": {
        "exit_code": 65,
        "status": "failed",
        "valid": False,
        "error_reason": "stopped",
        "error_detail": "signal {signal}",
        "stop_reason": "signal",
        "errors": ["stopped: signal {signal}"],
        "blocks": True,
        "completed_points": 0,
        "rows": 0,
        "merged_file": False,
    },
    "in_the_sweep": {
        "exit_code": 65,
        "status": "failed",
        "valid": False,
        "error_reason": "stopped",
        "error_detail": "signal {signal}",
        "stop_reason": "signal",
        "errors": ["stopped: signal {signal}"],
        "blocks": True,
        "completed_points": 1,
        "rows": 1,
        "merged_file": False,
    },
    "at_the_time_budget": {
        "exit_code": 66,
        "status": "partial",
        "valid": False,
        "error_reason": None,
        "error_detail": None,
        "stop_reason": "timeout",
        "errors": ["the time budget ended the run after {completed} of {expected} points"],
        "blocks": True,
        "completed_points": 2,
        "rows": 2,
        "merged_file": True,
    },
    "during_the_shutdown": {
        "exit_code": 65,
        "status": "failed",
        "valid": False,
        "error_reason": "stopped",
        "error_detail": "signal {signal} before the result files were written",
        "stop_reason": "signal",
        "errors": ["stopped: signal {signal} before the result files were written"],
        "blocks": True,
        "completed_points": "every",
        "rows": "every",
        "merged_file": False,
    },
    "during_the_shutdown_after_the_time_budget": {
        "exit_code": 65,
        "status": "failed",
        "valid": False,
        "error_reason": "stopped",
        "error_detail": "signal {signal} before the result files were written; {time_budget_passed}",
        "stop_reason": "signal",
        "errors": ["stopped: signal {signal} before the result files were written; {time_budget_passed}"],
        "blocks": True,
        "completed_points": 2,
        "rows": 2,
        "merged_file": False,
    },
    "a_failure_after_the_time_budget": {
        "exit_code": 65,
        "status": "failed",
        "valid": False,
        "error_reason": "*",
        "error_detail": "*; {time_budget_passed}",
        "stop_reason": None,
        "errors": ["*: *; {time_budget_passed}"],
        "blocks": True,
        "completed_points": 2,
        "rows": 2,
        "merged_file": False,
    },
}

# How the FAKE world brings each state about: the mode of the launch; the compat call in which the stop signal
# arrives (``_FakeWorld.hooks``), or None; what the FAKE engine does in an engine call, by its (benchmark id,
# stage, attempt) (``_FakeWorld.call_faults``: ``sigterm`` sends SIGTERM inside the call, ``deadline`` lets the
# time budget pass in it); the point for whose last call a FAKE scheduler runs one decode batch more once that
# call is checked (``_fake_a_late_batch``), or None; and how often the FAKE engine is shut down. The call
# ``(0, "free", 1)`` is the second engine call of a run and belongs to its self-test, as the first one does. The
# stop of the self-test arrives in the second because a SIGTERM during the first engine call stays SGLang's
# (``selfbench_driver.py`` ``StopRequested``; ``_FakeWorld.sglang_takes_sigterm`` is the FAKE of it), and the
# test runs that state with the FAKE on and with it off. The point 2 is the second one of the grid.
STOP_DELIVERIES = {
    "before_the_build": ("prefill", "resolve", {}, None, 0),
    "in_the_build": ("prefill", "build_engine", {}, None, 0),
    "while_the_texts_are_encoded": ("prefill", "encode_texts", {}, None, 1),
    "in_the_self_test": ("decode", None, {(0, "free", 1): "sigterm"}, None, 1),
    "in_the_sweep": ("decode", None, {(2, "run", 0): "sigterm"}, None, 1),
    "at_the_time_budget": ("decode", None, {(2, "run", 0): "deadline"}, None, 1),
    "during_the_shutdown": ("decode", "shutdown", {}, None, 1),
    "during_the_shutdown_after_the_time_budget": ("decode", "shutdown", {(2, "run", 0): "deadline"}, None, 1),
    "a_failure_after_the_time_budget": ("decode", None, {(2, "run", 0): "deadline"}, 2, 1),
}


def _fake_a_late_batch(monkeypatch, world: _FakeWorld, benchmark_id: int) -> None:
    """FAKE: the scheduler of attention-DP rank 0 runs one decode batch more for the last call of the point
    ``benchmark_id``, and its line reaches the log when that call has been checked.

    The batch is run where the driver builds the record of the point (``sglbench_artifact.build_measurement``),
    which is after the check of the call and before the driver looks at the log again, as
    ``test_a_failure_after_the_time_budget_is_a_failed_result_without_a_stop_reason`` does it for one rank. It
    holds the requests of the call that ran on rank 0.
    """
    real = artifact.build_measurement

    def build_after_a_late_batch(record, rank_fpms):
        if record["benchmark_id"] == benchmark_id:
            scheduler = world.schedulers[0]
            world.current_process = scheduler.fake_process
            call = world.calls[-1]
            rids = [rid for rid, rank in zip(call.rids, call.ranks, strict=True) if rank == 0]
            late = FakeBatch(reqs=[FakeRequest(rid) for rid in rids], forward_mode=FakeForwardMode.DECODE)
            world.step_done_ticks = world.gpu_free_ticks = world.clock.ticks + FAKE_DECODE_BASE_TICKS
            result = scheduler.run_batch(late)
            scheduler.process_batch_result(late.copy(), result)
        return real(record, rank_fpms)

    monkeypatch.setattr(artifact, "build_measurement", build_after_a_late_batch)


def _assert_the_outcome_of_a_stop(launch: _Launch, outcome: dict, ranks: int, signal_name: str) -> None:
    """Hold what a launch with ``ranks`` attention-DP ranks left behind to one row of ``STOP_OUTCOMES``.

    The exit code and the names of the result files are the row's. The contract validator takes the rank files
    as one run, and the merged file as theirs where the row has one (``_contract``). Every rank file says what
    the row says, has no message of the engine and no skipped point, and counts as expected the points of the
    grid when it has a ``grid`` block and none without it. The exit code is the one the contract gives the
    status and the reason of the file (``selfbench_contract.exit_code``).
    """
    planned = launch.planned()
    every = len(planned.points)
    assert every > 0
    completed, rows = (every if count == "every" else count for count in (outcome["completed_points"], outcome["rows"]))
    rank_paths = launch.rank_paths(ranks)
    merged_path = launch.merged_path if outcome["merged_file"] else None
    assert launch.code == outcome["exit_code"]
    assert launch.result_files() == sorted(path.name for path in (*rank_paths, merged_path) if path is not None)

    def says(text: str | None, pattern: str | None, words: dict) -> bool:
        """Whether a text of a result is what a text of the row says; None stands for a text that is absent."""
        if text is None or pattern is None:
            return text is pattern
        return fnmatch.fnmatchcase(text, pattern.format(**words))

    for payload in _contract(rank_paths, merged_path):
        error = payload["error"] or {"reason": None, "detail": None, "engine_message": None}
        expected = every if "grid" in payload else 0
        words = {
            "signal": signal_name,
            "completed": completed,
            "expected": expected,
            "time_budget_passed": contract.DETAIL_TIME_BUDGET_PASSED,
        }
        assert (payload["status"], payload["valid"]) == (outcome["status"], outcome["valid"])
        assert says(error["reason"], outcome["error_reason"], words), (payload["error"], outcome["error_reason"])
        assert says(error["detail"], outcome["error_detail"], words), (payload["error"], outcome["error_detail"])
        assert error["engine_message"] is None
        assert payload["stop_reason"] == outcome["stop_reason"]
        assert len(payload["errors"]) == len(outcome["errors"]), (payload["errors"], outcome["errors"])
        for line, pattern in zip(payload["errors"], outcome["errors"], strict=True):
            assert says(line, pattern, words), (line, pattern)
        if outcome["blocks"] is not None:
            assert [name in payload for name in ("engine", "protocol", "grid")] == [outcome["blocks"]] * 3
        assert payload["coverage"] == {"expected_points": expected, "completed_points": completed, "skipped_points": 0}
        assert payload["skipped_points"] == []
        assert [row["point"] for row in payload["results"]] == planned.point_dicts()[:rows]
        assert contract.exit_code(payload["status"], error["reason"]) == launch.code

    if merged_path is not None:
        # The merged file is of the same run: its status, its stop reason and the points of its rows.
        merged = json.loads(merged_path.read_text(encoding="utf-8"))
        assert (merged["status"], merged["valid"]) == (outcome["status"], outcome["valid"])
        assert merged["stop_reason"] == outcome["stop_reason"]
        assert [row["point"] for row in merged["results"]] == planned.point_dicts()[:rows]


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize(
    ("state", "signal_name", "sglang_takes_sigterm"),
    [
        *(pytest.param(state, "SIGTERM", False, id=state) for state in STOP_OUTCOMES),
        pytest.param("during_the_shutdown", "SIGINT", False, id="during_the_shutdown-SIGINT"),
        pytest.param("in_the_self_test", "SIGTERM", True, id="in_the_self_test-sglang_takes_sigterm"),
    ],
)
def test_the_outcome_of_a_stop_in_every_state(tmp_path, monkeypatch, state, signal_name, sglang_takes_sigterm, ranks):
    """A launch that is stopped in a state leaves what the row of the state in ``STOP_OUTCOMES`` says, with one
    attention-DP rank and with two.

    The other tests of this section and those of the exit codes hold, for the states they run, the order of
    the calls, the signal handlers and the lines on standard error. No other test of this file stops a launch
    in its self-test, and the test of a stop while the texts are encoded stands with the text runs. This one
    holds the whole outcome of every state against one table.

    Both stop signals are held on one state, a stop during the shutdown; every other state that a signal
    brings about is run with SIGTERM. For a stop while the texts are encoded the table leaves open whether
    the result has its ``engine``, ``protocol`` and ``grid`` blocks: the engine is built by then, and the run
    has read none of its facts. Two stops inside the driver have no row (``sglbench_driver.py``,
    ``BenchmarkRun._payload``): a stop before the headers of the engine are accepted leaves none of the three
    blocks, and a stop after the facts of the engine are checked and before the grid exists leaves the
    ``engine`` block alone.

    The rows are the stops that the handler of the launcher takes, and the time budget: a stop that the
    handler raises and that reaches ``main``, a signal that it notes during the shutdown, a time budget that
    ends the sweep, and a failure after it. A stop signal that SGLang takes for itself, a stop that an engine
    call swallows and an exit of SGLang inside an engine call end as ``stopped`` with a detail of their own
    and have no row. They are held by ``test_a_stop_signal_sglang_took_for_itself_ends_the_run_as_stopped``,
    ``test_a_stop_that_an_engine_call_swallowed_ends_the_run_as_stopped_after_that_call`` and
    ``test_end_to_end_sglangs_own_exit_after_sigterm_is_recorded_as_a_stop``.

    Four more ways a launch can be stopped are not among the states, because a launch inside the test process
    against the FAKE engine cannot bring them about: a signal before the launcher has put its handlers in
    place; a signal while the build has started scheduler processes and has not returned; SGLang's watchdog
    of its child processes ending the launcher; a stop that reaches the launcher through the gate (what the
    gate does when it is told to stop is held in ``test_fpm_exec.py``). A time budget that ends before a
    grid exists is no state of this launcher: the driver looks at the time budget between two points of the
    grid and before the first one (``sglbench_driver.py``, ``BenchmarkRun._run``).
    """
    assert list(STOP_DELIVERIES) == list(STOP_OUTCOMES)
    mode, signal_in, call_faults, late_batch_of, shutdowns = STOP_DELIVERIES[state]

    def prepare(world, _pod_dir):
        world.sglang_takes_sigterm = sglang_takes_sigterm
        if signal_in is not None:
            world.hooks[signal_in] = lambda: _deliver(getattr(signal, signal_name))
        world.call_faults.update(call_faults)
        if late_batch_of is not None:
            _fake_a_late_batch(monkeypatch, world, late_batch_of)

    if ranks > 1:
        # A DEP cell, which is a text run.
        launch = _launch_dep(tmp_path, monkeypatch, mode, dp_size=ranks, prepare=prepare)
    elif signal_in == "encode_texts":
        # With one rank the FAKE model has no expert layers, and texts are encoded in a text run only.
        launch = _launch_text(tmp_path, monkeypatch, mode, prepare=prepare)
    else:
        launch = _launch(tmp_path, monkeypatch, mode, prepare=prepare)

    _assert_the_outcome_of_a_stop(launch, STOP_OUTCOMES[state], ranks, signal_name)
    assert launch.world.shutdowns == shutdowns


# ---------------------------------------------------------------------------------------------------------------
# The request decides, and the retired names decide nothing
# ---------------------------------------------------------------------------------------------------------------


RETIRED_NAME_KIND = "retired_environment_name"


def _retired_entries(on_disk: dict) -> list[dict]:
    """The ``diagnostics[]`` entries of a result that report a retired name."""
    return [entry for entry in on_disk["diagnostics"] if entry["kind"] == RETIRED_NAME_KIND]


def test_the_names_typed_here_are_the_names_the_contract_retires():
    assert len(RETIRED_NAMES) == len(set(RETIRED_NAMES)) == 37
    assert sorted(RETIRED_NAMES) == sorted(contract.RETIRED_ENV_NAMES)
    assert {ENV_WORKER_ID, ENV_OUTPUT_PATH, ENV_CACHE_DIR} <= set(RETIRED_NAMES)


def test_the_request_decides_where_the_label_and_the_output_path_of_the_variables_disagree(
    tmp_path, monkeypatch, capsys
):
    elsewhere = tmp_path / "FAKE-from-the-variables"
    env = {ENV_WORKER_ID: "FAKE-other-label", ENV_OUTPUT_PATH: str(elsewhere / "benchmark.json")}

    launch = _launch(tmp_path, monkeypatch, "decode", env=env)

    # The files are where the request says, and every row carries the label of the request.
    on_disk = _assert_accepted(launch)
    assert not elsewhere.exists()
    assert {fpm["worker_id"] for row in on_disk["results"] for fpm in row["fpms"]} == {FAKE_WORKER_ID}
    # Both names are reported, in the record of the environment and as an entry each, by name alone.
    assert on_disk["environment"]["retired_set"] == [ENV_OUTPUT_PATH, ENV_WORKER_ID]
    assert _retired_entries(on_disk) == [
        {"kind": RETIRED_NAME_KIND, "name": ENV_OUTPUT_PATH},
        {"kind": RETIRED_NAME_KIND, "name": ENV_WORKER_ID},
    ]
    written = "".join(path.read_text(encoding="utf-8") for path in launch.pod.rglob("*") if path.is_file())
    assert "FAKE-other-label" not in written and str(elsewhere) not in written
    said = _stderr_lines(capsys)
    line = f"[sglbench] set in the pod and not read, because the request decides: {ENV_OUTPUT_PATH}, {ENV_WORKER_ID}"
    assert line in said
    assert "FAKE-other-label" not in "".join(said) and str(elsewhere) not in "".join(said)


def test_the_pod_of_a_declared_cell_reports_no_retired_name(tmp_path, monkeypatch):
    """A pod of a declared cell whose operator set no retired name reports none.

    The run script AISim renders for a declared cell (src/aisim/generator/builders/fpm_builder.py) exports
    the environment of the worker and sets no retired name by itself. It sets none of the three that the run
    script of a cell of Dynamo's vLLM worker sets for its engine: the label of the pod
    (``DYN_FPM_WORKER_ID``), the path of its result file (``DYN_FPM_BENCHMARK_OUTPUT_PATH``,
    src/aisim/fpm_contract.py ``FPM_ENGINE_BENCHMARK_OUTPUT_ENV``) and, where the folder beside ``HF_HOME``
    cannot be written, a scratch folder for the dataset (``DYN_BENCH_KV_WARMUP_CACHE_DIR``). An SGLang pod
    takes the first two from its request and finds the folder by itself. So such a pod is started without a
    retired name, runs the request, and reports none: a name in the list or an entry of ``diagnostics[]``
    then says that something outside the request set it. The test below sets every name, each of these
    three with a value that disagrees with the request.
    """
    cell, pod_dir = _new_pod(tmp_path, "decode")

    launch = _launch(tmp_path, monkeypatch, "decode", pod=(cell, pod_dir))

    # No retired name was set while the pod ran: a fixture of this file starts every test without one.
    assert contract.retired_names_set(os.environ) == []
    # The run is that of the request: its label on every row, and its result file where the request names it.
    on_disk = _assert_accepted(launch)
    assert {fpm["worker_id"] for row in on_disk["results"] for fpm in row["fpms"]} == {FAKE_WORKER_ID}
    assert launch.rank_path == pod_dir / "benchmark.json"
    assert on_disk["environment"]["retired_set"] == []
    assert on_disk["diagnostics"] == []


def test_every_retired_name_that_is_set_is_reported_by_name_and_read_by_nobody(tmp_path, monkeypatch):
    elsewhere = tmp_path / "FAKE-from-the-variables"
    points_file = tmp_path / "FAKE-points" / "benchmark-points.json"
    points_file.parent.mkdir()
    points_file.write_text(
        json.dumps({"schema_version": 3, "prefill": [], "decode": [{"batch_size": 1, "total_kv_read_tokens": 16}]}),
        encoding="utf-8",
    )
    # Values that would give another run, were one of the names read: another mode, another output path,
    # another label, a file of points, text prompts from a dataset that is not there, another seed, no warm-up
    # and one value on every axis.
    values = {
        "DYN_BENCHMARK_MODE": "prefill",
        "DYN_BENCHMARK_OUTPUT_PATH": str(elsewhere / "from-the-other-name.json"),
        "DYN_FPM_BENCHMARK_OUTPUT_PATH": str(elsewhere / "benchmark.json"),
        "DYN_FPM_WORKER_ID": "FAKE-other-label",
        "DYN_BENCHMARK_POINTS_FILE": str(points_file),
        "DYN_BENCH_PREFILL_CONTENT": "sharegpt_chain",
        "DYN_BENCH_KV_WARMUP_DATASET": str(elsewhere / "FAKE-no-such-dataset.json"),
        "DYN_BENCH_KV_WARMUP_CACHE_DIR": str(elsewhere / "cache"),
        "DYN_BENCH_CONTENT_SEED": "FAKE-other-seed",
        "DYN_BENCHMARK_WARMUP_ITERATIONS": "0",
        "DYN_BENCHMARK_TIMEOUT": "1",
        "DYN_BENCHMARK_MAX_BATCH_SIZE": "1",
        "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES": "1",
        "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES": "1",
    }
    assert set(values) < set(RETIRED_NAMES)
    # Every other retired name is set and empty, which counts as set.
    env = {name: values.get(name, "") for name in RETIRED_NAMES}

    launch = _launch(tmp_path, monkeypatch, "decode", env=env)

    # The run of the request: its mode, its grid, its label and its files.
    on_disk = _assert_accepted(launch)
    assert not elsewhere.exists()
    assert (on_disk["grid"]["source"], on_disk["protocol"]["warmup"]["iterations"]) == ("generated", 5)
    assert (on_disk["protocol"]["content"]["source"], on_disk["protocol"]["content"]["seed"]) == (
        "seeded_token_ids",
        "0",
    )
    assert on_disk["environment"]["retired_set"] == sorted(RETIRED_NAMES)
    assert on_disk["diagnostics"] == [{"kind": RETIRED_NAME_KIND, "name": name} for name in sorted(RETIRED_NAMES)]
    # No value of a retired name is in a file of the run.
    written = "".join(path.read_text(encoding="utf-8") for path in launch.pod.rglob("*") if path.is_file())
    for value in ("FAKE-other-label", "FAKE-other-seed", str(elsewhere), str(points_file)):
        assert value not in written


@pytest.mark.parametrize("streaming_flag", [False, True], ids=["without the streaming flag", "with it"])
def test_the_arguments_after_the_separator_reach_sglang_unchanged_and_in_order(tmp_path, monkeypatch, streaming_flag):
    # Words the launcher has no meaning for: each goes to SGLang's parser as it was typed and in its place,
    # a word that looks like a flag of the benchmark and a second ``--request`` among them.
    flags = ["--benchmark-mode", "prefill", "--enable-metrics", "--request", "FAKE", "--", "--log-level", "info"]
    if streaming_flag:
        flags.insert(3, STREAMING_FLAG)

    launch = _launch(tmp_path, monkeypatch, "decode", flags=flags)

    on_disk = _assert_accepted(launch)
    assert launch.engine_argv[: len(flags)] == flags
    # SGLang gets the arguments with the streaming flag at the end, unless it is among them already. The
    # result holds them as the launcher received them.
    added = [] if streaming_flag else [STREAMING_FLAG]
    assert launch.world.sglang_argv == [*launch.engine_argv, *added]
    assert on_disk["engine"]["argv"] == launch.engine_argv


# ---------------------------------------------------------------------------------------------------------------
# Start-up checks on SGLang's arguments and variables
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("field", "value", "refusal"), [*STAGE_S_REFUSALS, *STAGE_S_MORE_REFUSALS])
def test_every_refused_setting_of_the_resolved_arguments(field, value, refusal):
    view = _FakeView({**FAKE_RESOLVED_ARGUMENTS, field: value})

    with pytest.raises(launcher._Failed) as raised:
        launcher._check_resolved(view)

    assert (raised.value.reason, raised.value.detail, raised.value.engine_message) == ("rejected", refusal, None)


@pytest.mark.parametrize(("field", "value"), STAGE_S_ACCEPTED)
def test_other_values_of_the_resolved_arguments_that_pass(field, value):
    launcher._check_resolved(_FakeView({**FAKE_RESOLVED_ARGUMENTS, field: value}))


_REFUSED_AT_LAUNCH = (
    "attn_dp_size",
    "moe_a2a_backend",
    "moe_dp_size",
    "enable_eplb",
    "incremental_streaming_output",
)
# The events of a launch that ends on what SGLang resolved, before the platform and the model are looked at.
_EVENTS_UP_TO_RESOLVE = [
    "clock",
    "sglang_version",
    "build_facts",
    "load_plugins",
    "parse_server_args",
    "resolve",
    "write",
    "sleep",
]


@pytest.mark.parametrize(
    ("field", "value", "refusal"), [row for row in STAGE_S_REFUSALS if row[0] in _REFUSED_AT_LAUNCH]
)
def test_a_refused_setting_ends_the_launch_before_the_engine_is_built(
    tmp_path, monkeypatch, capsys, field, value, refusal
):
    def prepare(world, _pod_dir):
        if field == "incremental_streaming_output":
            # FAKE: an SGLang that does not take the flag the launcher adds.
            world.hooks["resolve"] = lambda: world.resolved.update({field: value})
        else:
            world.resolved[field] = value

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    _assert_failed_before_the_grid(launch, 64, f"rejected: {refusal}")
    assert launch.world.events == _EVENTS_UP_TO_RESOLVE
    # No dump is written for a setup that was refused.
    assert not launch.dump_path.exists()
    assert f"[sglbench] FAILED: rejected: {refusal}" in _stderr_lines(capsys)


def test_a_prefix_cache_sglang_switched_off_is_a_mismatch_with_the_request(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        world.resolved["disable_radix_cache"] = True

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    # The request asks for the prefix cache, which it must for an SGLang cell, so the resolved fact is held
    # against it and the run ends on the row, with the sentence of the setting.
    detail = "the radix cache is off (disable_radix_cache=true); SGLang may have disabled it for this model"
    on_disk = _assert_failed_before_the_grid(launch, 64, f"resolved_facts_mismatch: kv_cache.prefix_cache: {detail}")
    assert _rows(on_disk, "kv_cache.prefix_cache") == [
        {"rule": "kv_cache.prefix_cache", "verdict": "fail", "requested": True, "resolved": False, "detail": detail}
    ]
    assert launch.world.events == _EVENTS_UP_TO_RESOLVE


def test_a_missing_field_ends_the_launch_as_an_internal_error(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        del world.resolved["dcp_size"]

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    reason = (
        "internal_error: AttributeError: SGLang's resolved arguments have no field 'dcp_size'; the start-up check "
        "that reads it cannot run"
    )
    _assert_failed_before_the_grid(launch, 70, reason)
    assert "build_engine" not in launch.world.events


@pytest.mark.parametrize("megakernel", [True, False, "absent"])
def test_a_field_that_only_one_release_has_is_recorded_with_a_default(tmp_path, monkeypatch, megakernel):
    def prepare(world, _pod_dir):
        if megakernel == "absent":
            # v0.5.22 has no such field.
            del world.resolved["enable_nvidia_megakernel"]
            world.version = "0.5.22"
        else:
            world.resolved["enable_nvidia_megakernel"] = megakernel

    # The request names the release that is installed in the pod.
    version = "0.5.22" if megakernel == "absent" else FAKE_SGLANG_VERSION
    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare, request={"target.backend_version": version})

    on_disk = _assert_accepted(launch)
    assert _native(on_disk)["enable_nvidia_megakernel"] == (None if megakernel == "absent" else megakernel)
    assert on_disk["engine"]["version"] == version
    assert launcher._ONE_RELEASE_FIELDS == (("enable_nvidia_megakernel", None),)


@pytest.mark.parametrize(
    ("setting", "value", "detail"),
    [("prefill_max_requests", 1, "prefill_max_requests=1"), ("max_queued_requests", 1, "max_queued_requests=1")],
)
def test_the_request_caps_of_the_resolved_arguments_reach_the_driver(tmp_path, monkeypatch, setting, value, detail):
    def prepare(world, _pod_dir):
        world.resolved[setting] = value

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    largest = max(point.batch_size for point in launch.planned().points)
    on_disk = _assert_failed(launch, 64, f"rejected: {detail} is below the largest batch {largest}")
    # The grid existed when the cap was compared, and no request was sent.
    assert on_disk["coverage"]["expected_points"] == len(launch.planned().points)
    assert launch.world.calls == [] and launch.world.events[-3:] == ["shutdown", "write", "sleep"]


@pytest.mark.parametrize(("name", "value", "refusal"), SGLANG_ENV_REFUSALS)
def test_refused_variables_of_sglang(name, value, refusal):
    checks = []

    with pytest.raises(launcher._Failed) as raised:
        launcher._check_sglang_environment({name: value}, {}, 1, checks)

    # The run ends with the word of a variable nobody declared harmless, and the row of the variable holds
    # the value as the pod has it.
    assert (raised.value.reason, raised.value.detail) == ("undeclared_engine_environment", refusal)
    assert checks == [
        {"rule": f"environment.{name}", "verdict": "fail", "requested": None, "resolved": value, "detail": refusal}
    ]


@pytest.mark.parametrize(("name", "value"), SGLANG_ENV_ACCEPTED)
def test_accepted_variables_of_sglang(name, value):
    checks = []

    launcher._check_sglang_environment({name: value}, {}, 1, checks)
    launcher._check_sglang_environment({}, {}, 1, checks)

    # A variable of the rules that is set has its row, also when its value changes nothing.
    assert checks == [{"rule": f"environment.{name}", "verdict": "pass", "requested": None, "resolved": value}]


@pytest.mark.parametrize("version", ["0.5.21", "0.5.24", "0.5.23.post1", "0.0.0.dev0", "0.5.230"])
def test_an_untested_release_is_refused_first(tmp_path, monkeypatch, version):
    def prepare(world, _pod_dir):
        world.version = version
        # A field the release lacks does not hide the reason.
        del world.resolved["dcp_size"]

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    detail = f"SGLang {version} is not a tested version (tested: 0.5.22, 0.5.23)"
    on_disk = _assert_failed_before_the_grid(launch, 64, f"resolved_facts_mismatch: release: {detail}")
    assert launch.world.events == ["clock", "sglang_version", "write", "sleep"]
    # The row of the release holds the version that is installed, and it is the only row.
    assert on_disk["checks"] == [
        {"rule": "release", "verdict": "fail", "requested": FAKE_SGLANG_VERSION, "resolved": version, "detail": detail}
    ]


def test_a_tested_release_that_is_not_the_one_of_the_request_is_a_mismatch(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        world.version = "0.5.22"

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    detail = "SGLang 0.5.22 is installed, the cell is for 0.5.23"
    on_disk = _assert_failed_before_the_grid(launch, 64, f"resolved_facts_mismatch: release: {detail}")
    assert launch.world.events == ["clock", "sglang_version", "write", "sleep"]
    assert [(row["rule"], row["verdict"], row["resolved"]) for row in on_disk["checks"]] == [
        ("release", "fail", "0.5.22")
    ]


@pytest.mark.parametrize(
    ("platform", "device", "shown"),
    [
        ({"is_cuda": False, "is_hip": False}, "cpu", "device=cpu, is_cuda=false, is_hip=false"),
        ({"is_cuda": True, "is_hip": True}, "cuda", "device=cuda, is_cuda=true, is_hip=true"),
        ({"is_cuda": False, "is_hip": True}, "cuda", "device=cuda, is_cuda=false, is_hip=true"),
        ({"is_cuda": True, "is_hip": False}, "xpu", "device=xpu, is_cuda=true, is_hip=false"),
        ({"is_cuda": True, "is_hip": False}, None, "device=null, is_cuda=true, is_hip=false"),
        ({"is_cuda": 1, "is_hip": False}, "cuda", "device=cuda, is_cuda=1, is_hip=false"),
        ({"is_cuda": True, "is_hip": None}, "cuda", "device=cuda, is_cuda=true, is_hip=null"),
    ],
)
def test_a_platform_that_is_not_nvidia_cuda_is_refused(tmp_path, monkeypatch, platform, device, shown):
    def prepare(world, _pod_dir):
        world.platform = platform
        world.resolved["device"] = device

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    reason = f"rejected: only NVIDIA CUDA is supported ({shown}); SGLang has AMD-only admission rules"
    _assert_failed_before_the_grid(launch, 64, reason)
    assert launch.world.events[-3:] == ["platform_facts", "write", "sleep"]


# FAKE expert keys of a model config, and how a refusal shows all of them.
EXPERT_KEY_SETS = [
    ({"num_local_experts": 8}, "num_local_experts=8"),
    ({"n_routed_experts": 256, "num_experts_per_tok": 8}, "n_routed_experts=256, num_experts_per_tok=8"),
    ({"moe_intermediate_size": 1408}, "moe_intermediate_size=1408"),
]


@pytest.mark.parametrize(("experts", "shown"), EXPERT_KEY_SETS)
def test_seeded_ids_are_refused_for_a_model_whose_expert_layers_only_the_pod_finds(
    tmp_path, monkeypatch, experts, shown
):
    def prepare(world, _pod_dir):
        world.experts = experts

    # The request takes the model for a dense one, so the capability table had nothing to refuse in it.
    fields = {"content.source": "seeded_token_ids", "target.model.has_expert_layers": False}
    launch = _launch(tmp_path, monkeypatch, "decode", prepare=prepare, request=fields)

    on_disk = _assert_failed_before_the_grid(launch, 64, f"rejected: {_SEEDED_WITH_EXPERTS.format(shown)}")
    assert launch.world.events[-4:] == ["model_expert_keys", "model_facts", "write", "sleep"]
    # The row of the model says who found the expert layers; that alone ends no run.
    (row,) = _rows(on_disk, "model.has_expert_layers")
    assert (row["verdict"], row["requested"], row["resolved"]) == ("adjusted", False, True)


def test_a_model_without_the_expert_layers_the_request_names_is_a_mismatch(tmp_path, monkeypatch):
    launch = _launch(tmp_path, monkeypatch, "decode", request={"target.model.has_expert_layers": True})

    detail = "the cell is for a model with expert layers, and the pod found none in the model it loaded"
    on_disk = _assert_failed_before_the_grid(launch, 64, f"resolved_facts_mismatch: model.has_expert_layers: {detail}")
    assert launch.world.events[-4:] == ["model_expert_keys", "model_facts", "write", "sleep"]
    (row,) = _rows(on_disk, "model.has_expert_layers")
    assert (row["verdict"], row["requested"], row["resolved"]) == ("fail", True, False)


SGLANG_STEPS = {
    "load_plugins": "loading its plugins",
    "parse_server_args": "parsing its arguments",
    "resolve": "resolving its arguments",
    "model_expert_keys": "reading the model config",
    "model_facts": "reading the model config",
}


@pytest.mark.parametrize("error_type", [ValueError, AssertionError, NotImplementedError, RuntimeError])
@pytest.mark.parametrize("step", list(SGLANG_STEPS))
def test_what_sglang_raises_to_refuse_a_setup_is_an_engine_refusal_with_its_text(
    tmp_path, monkeypatch, capsys, step, error_type
):
    text = "FAKE: --page-size must divide\n    the chunked prefill size"

    def prepare(world, _pod_dir):
        world.raises[step] = error_type(f"  {text}\n")

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    # The detail says what the launcher was doing; SGLang's text is kept as SGLang wrote it, line break
    # included, without the white space around it.
    reason = f"engine_refused: SGLang raised {error_type.__name__} while {SGLANG_STEPS[step]}"
    _assert_failed_before_the_grid(launch, 64, reason, text)
    assert launch.world.events[-3:] == [step, "write", "sleep"]
    assert _stderr_lines(capsys)[-3:] == [
        f"[sglbench] FAILED: {reason}",
        "[sglbench] SGLang's message: FAKE: --page-size must divide the chunked prefill size",
        f"[sglbench] wrote the failed result {launch.rank_path}",
    ]


def test_a_parser_that_exits_without_a_message_is_an_engine_refusal_with_a_sentence_in_its_place(
    tmp_path, monkeypatch, capsys
):
    def prepare(world, _pod_dir):
        world.raises["parse_server_args"] = SystemExit(2)

    before = sys.stderr
    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    message = "SGLang's argument parser ended the process and wrote no message to standard error"
    reason = "engine_refused: SGLang's argument parser exited with status 2"
    _assert_failed_before_the_grid(launch, 64, reason, message)
    assert launch.world.events[-3:] == ["parse_server_args", "write", "sleep"]
    # Standard error is the stream of before the parse again.
    assert sys.stderr is before
    assert _stderr_lines(capsys)[-3:] == [
        f"[sglbench] FAILED: {reason}",
        f"[sglbench] SGLang's message: {message}",
        f"[sglbench] wrote the failed result {launch.rank_path}",
    ]


def test_a_stop_during_the_parse_is_a_stop_and_not_a_refusal_of_the_parser(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        world.hooks["parse_server_args"] = lambda: _deliver(signal.SIGTERM)

    before = sys.stderr
    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    _assert_failed_before_the_grid(launch, 65, "stopped: signal SIGTERM")
    assert launch.world.events[-3:] == ["parse_server_args", "write", "sleep"]
    assert sys.stderr is before


# ---------------------------------------------------------------------------------------------------------------
# Engine build, token range
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error_type", "code", "reason", "message"),
    [
        # What SGLang raises to refuse a setup is a refusal of the engine, with SGLang's text.
        (ValueError, 64, "engine_refused: SGLang raised ValueError while building the engine", True),
        (AssertionError, 64, "engine_refused: SGLang raised AssertionError while building the engine", True),
        (NotImplementedError, 64, "engine_refused: SGLang raised NotImplementedError while building the engine", True),
        # Any other error is an engine that did not come up, a dead scheduler process for one: a failed run.
        (RuntimeError, 65, "engine_call_failed: the engine build raised RuntimeError: {}", False),
        (OSError, 65, "engine_call_failed: the engine build raised OSError: {}", False),
    ],
)
def test_an_error_of_the_engine_build_is_a_refusal_or_a_failed_run_by_its_type(
    tmp_path, monkeypatch, error_type, code, reason, message
):
    text = "FAKE: the engine build failed"

    def prepare(world, _pod_dir):
        world.raises["build_engine"] = error_type(text)

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    _assert_failed_before_the_grid(launch, code, reason.format(text), text if message else None)
    # No engine object exists, so nothing is shut down.
    assert launch.world.events[-3:] == ["build_engine", "write", "sleep"]


@pytest.mark.parametrize(
    ("vocabulary", "error", "detail"),
    [
        (None, AttributeError("FAKE: the tokenizer has no all_special_ids"), "AttributeError: FAKE: the tokenizer"),
        ({"size": 3, "excluded": [0, 1, 2]}, None, "ValueError: every token id in [0, 3) is excluded"),
    ],
)
def test_a_token_range_that_cannot_be_taken_is_a_rejection(tmp_path, monkeypatch, vocabulary, error, detail):
    def prepare(world, _pod_dir):
        if error is not None:
            world.raises["vocabulary"] = error
        else:
            world.vocabulary = vocabulary

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    assert launch.code == 64
    (line,) = launch.artifact()["errors"]
    assert line.startswith(f"rejected: the token range cannot be taken from the tokenizer: {detail}")
    _assert_failed_before_the_grid(launch, 64, line)
    # The engine was built, so it is shut down.
    assert launch.world.events[-4:] == ["vocabulary", "shutdown", "write", "sleep"]


# ---------------------------------------------------------------------------------------------------------------
# Old files, and two launches into one directory
# ---------------------------------------------------------------------------------------------------------------


OTHER_FILES = {
    "collector-provenance.json": None,
    "point_manifest_receipt.json": b'{"receipt": 1}',
    "etcd.log": b"etcd\n",
    "runtime-preflight.json": b"{}",
    "engine.stdout.log": b"out\n",
    "engine.stderr.log": b"err\n",
    "benchmark_merged_worker_probe.json": b'{"not": "ours"}',
    "resolved-config-node7.json": b'{"not": "ours"}',
    "sglbench-recorder/older-run/sched-1.jsonl": b'{"type":"header"}\n',
    # Names that look like the file of an attention-DP rank and are none: no digits, more than digits, another
    # stem, another ending, the merged file of another stem, and a rank file in another directory.
    "benchmark_dp.json": b'{"not": "ours"}',
    "benchmark_dpx.json": b'{"not": "ours"}',
    "benchmark_dp1x.json": b'{"not": "ours"}',
    "benchmark_dp-1.json": b'{"not": "ours"}',
    "benchmark_dp0.json": b'{"not": "ours"}',
    "benchmark_dp01.json": b'{"not": "ours"}',
    "benchmark_dp007.json": b'{"not": "ours"}',
    "benchmark_dp1.json.bak": b'{"not": "ours"}',
    "benchmark_dp1_merged.json": b'{"not": "ours"}',
    "other_dp1.json": b'{"not": "ours"}',
    "xbenchmark_dp1.json": b'{"not": "ours"}',
    "benchmark_dp1": b'{"not": "ours"}',
    "older/benchmark_dp1.json": b'{"not": "ours"}',
}
# What an earlier run in the same directory can have left: the file of every attention-DP rank it had, and the
# merged file. The launcher deletes all of them, whatever the number of ranks of the run is.
STALE_RESULT_FILES = {
    "benchmark.json": b'{"stale": "rank 0"}',
    "benchmark_merged.json": b'{"stale": "merged"}',
    "benchmark_dp1.json": b'{"stale": "rank 1"}',
    "benchmark_dp2.json": b'{"stale": "rank 2"}',
    "benchmark_dp13.json": b'{"stale": "rank 13"}',
}


@pytest.mark.parametrize("failing", [False, True])
def test_only_the_launchers_own_old_files_are_deleted(tmp_path, monkeypatch, failing):
    cell, pod_dir = _new_pod(tmp_path, "prefill")
    for name, data in OTHER_FILES.items():
        if data is not None:
            (pod_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (pod_dir / name).write_bytes(data)
    for name, data in STALE_RESULT_FILES.items():
        (pod_dir / name).write_bytes(data)
    before = {name: (pod_dir / name).read_bytes() for name in OTHER_FILES}
    seen = {}

    def prepare(world, _pod_dir):
        world.hooks["sglang_version"] = lambda: seen.update(at_start=sorted(p.name for p in pod_dir.glob("benchmark*")))
        if failing:
            world.experts = {"num_experts": 4}

    # The failing launch asks for seeded ids, and the pod finds expert layers in the model, which is refused.
    fields = {"content.source": "seeded_token_ids", "target.model.has_expert_layers": False} if failing else None
    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare, pod=(cell, pod_dir), request=fields)

    # Every old result file was gone before SGLang was touched, the files of the other ranks included, and
    # nothing else was: what is left starts with the same word and is not the launcher's.
    assert seen["at_start"] == sorted(name for name in OTHER_FILES if name.startswith("benchmark"))
    assert {name: (pod_dir / name).read_bytes() for name in OTHER_FILES} == before
    assert launch.code == (64 if failing else 0)
    assert launch.artifact()["status"] == ("failed" if failing else "complete")
    # A failed run has no merged file, also not the stale one. This run has one rank, and no file of another
    # rank is left beside its own.
    assert launch.merged_path.exists() is not failing
    assert not [name for name in STALE_RESULT_FILES if name.startswith("benchmark_dp") and (pod_dir / name).exists()]


def test_two_launches_of_one_request_differ_in_the_run_and_agree_in_the_grid(tmp_path, monkeypatch):
    cell, pod_dir = _new_pod(tmp_path, "decode")

    first = _launch(tmp_path, monkeypatch, "decode", pod=(cell, pod_dir))
    first_file = first.artifact()
    second = _launch(tmp_path, monkeypatch, "decode", pod=(cell, pod_dir))
    second_file = second.artifact()

    assert (first.code, second.code) == (0, 0)
    first_run, second_run = first_file["run"], second_file["run"]
    assert first_run["run_id"] != second_run["run_id"]
    # The same request file, so the same digest of it, the same echo and the same grid.
    assert first_run["request_sha256"] == second_run["request_sha256"]
    assert first_file["request"] == second_file["request"] == first.request
    assert first_file["grid"] == second_file["grid"]
    # The echo of the request and the grid block hold no value that names a run.
    text = json.dumps([first_file["request"], first_file["grid"]])
    assert first_run["run_id"] not in text and "sglbench-recorder" not in text
    # Each launch has a recorder directory of its own; the older one is kept.
    assert [path.name for path in second.recorder_dirs()] == sorted([first_run["run_id"], second_run["run_id"]])
    _assert_accepted(second)


# ---------------------------------------------------------------------------------------------------------------
# The dump of the resolved arguments
# ---------------------------------------------------------------------------------------------------------------


def test_the_dump_is_whole_before_the_engine_is_built_and_stays_after_a_failed_build(tmp_path, monkeypatch):
    cell, pod_dir = _new_pod(tmp_path, "prefill")
    dump = pod_dir / "resolved-config-node0.json"
    seen = {}

    def prepare(world, _pod_dir):
        def at_build():
            seen["dump_at_build"] = json.loads(dump.read_text(encoding="utf-8"))
            seen["names_at_build"] = sorted(path.name for path in pod_dir.iterdir())

        world.hooks["build_engine"] = at_build
        world.raises["build_engine"] = RuntimeError("FAKE: the engine did not come up")

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare, pod=(cell, pod_dir))

    # A run that fails in the build still leaves the dump.
    assert launch.code == 65 and launch.dump_path == dump
    content_now = json.loads(dump.read_text(encoding="utf-8"))
    assert content_now == seen["dump_at_build"]
    assert content_now["config"]["server_args"] == {
        "model_path": "fake/dense-model",
        "page_size": 1,
        "tp_size": 1,
        # What JSON cannot hold is written as its repr.
        "custom_sigquit_handler": repr(_fake_limits),
        "ranks": [0, 1],
        "nested": {"ratio": "inf", "<int> 3": "FAKE value under a key that is not text"},
    }
    # It is one JSON object without NaN or Infinity, and the environment is not in it.
    json.loads(dump.read_text(encoding="utf-8"), parse_constant=pytest.fail)
    assert "environ" not in dump.read_text(encoding="utf-8") and "DYN_" not in dump.read_text(encoding="utf-8")
    # It was whole when the engine build began, and no temporary file was left beside it.
    assert seen["names_at_build"] == ["collector-provenance.json", "resolved-config-node0.json", "sglbench-recorder"]
    assert launch.world.events.index("resolved_dict") < launch.world.events.index("build_engine")


def test_the_dump_names_the_points_of_the_request_by_their_caps_and_by_the_digest_of_a_manifest(tmp_path, monkeypatch):
    def dumped_benchmark(launch: _Launch) -> dict:
        return json.loads(launch.dump_path.read_text(encoding="utf-8"))["config"]["benchmark"]

    # A run whose grid is planned from caps: the six caps of the request, and no digest of points.
    capped = dumped_benchmark(_launch(tmp_path / "caps", monkeypatch, "prefill"))
    assert (capped["points_source"], capped["points_sha256"]) == ("generated", None)
    assert capped["caps"] == _request_caps(SMALL_CAPS)
    assert (capped["caps"]["prefill_new_token_samples"], capped["caps"]["prefill_batch_size_samples"]) == (3, 2)

    # A run whose points are a manifest: the digest of its text, as the request carries it, beside the caps.
    text = _manifest_with()
    listed = dumped_benchmark(_launch(tmp_path / "manifest", monkeypatch, "prefill", page_size=16, manifest=text))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert (listed["points_source"], listed["points_sha256"]) == ("manifest", digest)
    assert listed["caps"] == _request_caps(SMALL_CAPS)


@pytest.mark.parametrize("taken_by", ["the result file", "the request file", "the dataset file"])
def test_a_dump_that_would_take_the_place_of_a_file_of_the_run_is_rejected_with_a_failed_result(
    tmp_path, monkeypatch, capsys, taken_by
):
    # The dump has one name, beside the result files. A request whose output path, whose own file or whose
    # dataset has that name is refused before SGLang is touched.
    world = _FakeWorld()
    _install_fakes(monkeypatch, world)
    results = tmp_path / "results"
    results.mkdir()
    dump = results / "resolved-config-node0.json"
    output = dump if taken_by == "the result file" else results / "benchmark.json"
    document = _request_document("prefill", str(output))
    request_path = tmp_path / "FAKE-request" / "request.json"
    if taken_by == "the request file":
        request_path = dump
    if taken_by == "the dataset file":
        dump.write_bytes(b"[]")
        _put(document, "content.dataset.uri", str(dump))
    request_path.parent.mkdir(exist_ok=True)
    request_path.write_text(json.dumps(document), encoding="utf-8")
    inputs = {path: path.read_bytes() for path in (request_path, dump) if path.exists()}

    code = launcher.main(_command(request_path, _fake_sglang_argv()))

    said = "would be one of the result files" if taken_by == "the result file" else f"would replace {taken_by}"
    reason = f"rejected: the dump of the resolved arguments '{dump}' {said} of the run"
    assert code == 64
    assert world.events == ["clock", "write", "sleep"]
    if taken_by == "the result file":
        # The failed result is the one file under that name.
        assert sorted(path.name for path in results.iterdir()) == [dump.name]
    else:
        assert {path: path.read_bytes() for path in inputs} == inputs
    (on_disk,) = _contract([output])
    assert (on_disk["status"], on_disk["error"], on_disk["errors"]) == ("failed", _error(reason), [reason])
    assert _stderr_lines(capsys)[-2:] == [
        f"[sglbench] FAILED: {reason}",
        f"[sglbench] wrote the failed result {output}",
    ]


# ---------------------------------------------------------------------------------------------------------------
# The module itself
# ---------------------------------------------------------------------------------------------------------------


def test_the_module_imports_without_sglang_torch_or_numpy_and_changes_nothing(tmp_path):
    script = f"""
import importlib.abc, os, signal, sys

class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {{"sglang", "torch", "numpy", "aisim", "aisim_core", "collector", "dynamo"}}:
            raise ImportError(f"refused in this test: {{name}}")
        return None

sys.meta_path.insert(0, Refuse())
sys.path.append({str(RUNTIME)!r})

def state():
    handlers = [signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)]
    return dict(os.environ), handlers, sorted(os.listdir("."))

before = state()
import sglbench_launcher
assert state() == before
refused = {{"sglang", "torch", "numpy", "aisim", "aisim_core", "collector", "dynamo"}}
assert not [name for name in sys.modules if name.split(".")[0] in refused]
assert callable(sglbench_launcher.main)
print("imported")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert (result.stdout, result.stderr) == ("imported\n", "")
    assert list(tmp_path.iterdir()) == []


def test_started_by_path_without_a_request_the_script_exits_64_and_writes_nothing(tmp_path):
    # Started by path, Python puts the script's directory on sys.path; that is how the sibling modules are found.
    command = [sys.executable, "-S", "-B", str(MODULE_PATH)]
    options = {
        "cwd": tmp_path,
        "env": _bare_environ(),
        "capture_output": True,
        "text": True,
        "check": False,
        "timeout": 120,
    }

    # SGLang's arguments alone are not a command line of the launcher: the request and the separator are missing.
    missing = subprocess.run([*command, "--model-path", "fake/model"], **options)
    assert missing.returncode == 64
    assert missing.stderr.splitlines() == [
        f"[sglbench] FAILED: rejected: {_NOT_THE_COMMAND_LINE}",
        "[sglbench] no result file was written: only a request that was read names the output path",
    ]
    assert missing.stdout == "" and list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------------------------------------------
# More stops, the secrets of the dump, and SGLang's variables in the environment
# ---------------------------------------------------------------------------------------------------------------


def test_a_sigterm_after_sglang_took_the_handler_over_is_still_recorded_as_a_stop(tmp_path, monkeypatch):
    victim = _planned("decode").points[1]

    def prepare(world, _pod_dir):
        # FAKE of SGLang in a benchmark run: its handler notes the signal and its watchdog never gets to exit.
        world.sglang_takes_sigterm = True
        world.call_faults[(victim.benchmark_id, "run", 0)] = "sigterm"

    launch = _launch(tmp_path, monkeypatch, "decode", prepare=prepare)

    on_disk = _assert_failed(launch, 65, "stopped: signal SIGTERM")
    assert on_disk["coverage"]["completed_points"] == victim.benchmark_id - 1
    assert launch.world.events[-4:] == ["stop_subprocess_watchdog", "write", "shutdown", "sleep"]
    assert launch.world.sglang_sigterm_notes == []


def test_secrets_of_the_resolved_arguments_are_not_written_to_the_dump(tmp_path, monkeypatch):
    secrets_of_sglang = {
        "api_key": "sk-FAKE-secret",
        "admin_api_key": "adm-FAKE-secret",
        "ssl_keyfile_password": "FAKE-keyfile-password",
        "watermark_key": 123456789,
        "watermark_key_b": 987654321,
        "watermark_config": "/FAKE/watermark.json",
        # FAKE: the extra config of a storage backend, with the two keys of an object store in it.
        "hicache_storage_backend_extra_config": (
            '{"endpoint": "http://storage.fake.invalid:8333", "access_key": "FAKE-access-key", '
            '"secret_key": "FAKE-secret-key"}'
        ),
    }
    # Every field the launcher hides has a FAKE value here.
    assert set(secrets_of_sglang) == set(launcher._SECRET_FIELDS)

    def prepare(world, _pod_dir):
        world.resolved_dict.update(secrets_of_sglang)
        # FAKE: a secret field the operator left unset.
        world.resolved_dict["watermark_key_b"] = None

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    assert launch.code == 0
    text = launch.dump_path.read_text(encoding="utf-8")
    server_args = json.loads(text)["config"]["server_args"]
    given = {name: value for name, value in secrets_of_sglang.items() if name != "watermark_key_b"}
    assert {name: server_args[name] for name in given} == dict.fromkeys(given, "<redacted>")
    assert not any(str(value) in text for value in secrets_of_sglang.values())
    # The extra config is hidden whole, so the keys inside it are gone too. They are looked for by themselves:
    # the dump would write the quotes of that value with a backslash.
    assert "FAKE-access-key" not in text and "FAKE-secret-key" not in text
    # A field that is unset stays null, and the record the fake handed out is not changed.
    assert server_args["watermark_key_b"] is None
    assert launch.world.resolved_dict["api_key"] == "sk-FAKE-secret"


# Where SGLang defines the fields the dump hides, typed here on their own as ``(module, name, kind)``, the form
# of the seam rows (``SGLANG_SEAM_NAMES``) in ``runtime/sglbench_compat.py``.
SGLANG_SECRET_FIELD_ROWS = (
    ("sglang.srt.arg_groups.fields.serving", "Serving.api_key", "attribute"),
    ("sglang.srt.arg_groups.fields.serving", "Serving.admin_api_key", "attribute"),
    ("sglang.srt.arg_groups.fields.serving", "Serving.ssl_keyfile_password", "attribute"),
    ("sglang.srt.arg_groups.fields.exec_", "ExecFeatures.watermark_key", "attribute"),
    ("sglang.srt.arg_groups.fields.exec_", "ExecFeatures.watermark_key_b", "attribute"),
    ("sglang.srt.arg_groups.fields.exec_", "ExecFeatures.watermark_config", "attribute"),
    ("sglang.srt.arg_groups.fields.memory", "Memory.hicache_storage_backend_extra_config", "attribute"),
)


def test_the_tested_releases_have_one_list_and_the_driver_holds_no_copy_of_it():
    # The compat module names the tested releases and the rules module takes them from there for its release
    # rule. The driver holds the release of the recorder headers by that rule (``BenchmarkRun._check_facts``),
    # so a list of its own could only drift away from it.
    releases = tuple(compat.TESTED_VERSIONS)
    assert releases == rules.TESTED_RELEASES
    lists = {name: tuple(value) for name, value in vars(driver).items() if isinstance(value, (tuple, list))}
    assert [name for name, value in lists.items() if value == releases] == []


def test_the_hidden_fields_are_in_the_sglang_source_at_both_tags(monkeypatch):
    # Every field the launcher hides has a row.
    assert {name.partition(".")[2] for _module, name, _kind in SGLANG_SECRET_FIELD_ROWS} == set(launcher._SECRET_FIELDS)
    # Skipped from here on where no SGLang source is at hand. With it, each row is looked up in the parsed
    # files of both releases; nothing is imported. ``_process_state`` took the variable that names the source
    # out of the environment, so it is put back as it was when this file was imported.
    if SGLANG_SOURCES_AT_IMPORT is not None:
        monkeypatch.setenv(SOURCES_ENV, SGLANG_SOURCES_AT_IMPORT)
    for version, python_root in sglang_source_roots(compat.TESTED_VERSIONS).items():
        assert seam_rows_not_in_source(SGLANG_SECRET_FIELD_ROWS, python_root) == [], version
        # The look-up notices a field the source does not have.
        absent = ("sglang.srt.arg_groups.fields.serving", "Serving.no_such_field", "attribute")
        assert seam_rows_not_in_source((absent,), python_root)


def test_an_exit_raised_by_the_shutdown_does_not_stop_the_write(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        world.raises["shutdown"] = SystemExit(0)

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    on_disk = _assert_accepted(launch)
    assert on_disk["diagnostics"] == [{"kind": SHUTDOWN_ERROR_KIND, "error": "SystemExit: 0"}]
    assert launch.world.events[-3:] == ["shutdown", "write", "sleep"]


def test_an_unexpected_error_prints_its_traceback(tmp_path, monkeypatch, capsys):
    def prepare(world, _pod_dir):
        world.raises["platform_facts"] = TypeError("FAKE: is_cuda is None")

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    assert launch.code == 70
    err = capsys.readouterr().err
    assert "Traceback (most recent call last)" in err and "TypeError: FAKE: is_cuda is None" in err


def _value_digest(value: str) -> dict:
    """How the record of the environment holds a variable of SGLang that no rule names: by its digest."""
    return {"sha256": hashlib.sha256(value.encode()).hexdigest()}


def test_the_record_of_the_environment_holds_sglangs_variables_as_the_pod_was_given_them(tmp_path, monkeypatch):
    # A variable the rules name, with a value that changes nothing; two variables of SGLang no rule names,
    # one under its legacy prefix; and a variable that is not SGLang's.
    env = {
        "SGLANG_MAX_NEW_TOKENS_LIMIT": "7",
        "SGLANG_FAKE_PRIVATE_INPUT": "FAKE-private-value",
        "SGL_FAKE_LEGACY_NAME": "FAKE-legacy-value",
        "FPM_FAKE_OTHER": "FAKE-other-value",
    }

    launch = _launch(tmp_path, monkeypatch, "decode", env=env)

    on_disk = _assert_accepted(launch)
    # The value of a variable of the rules is kept, because the rules decide by it. Every other variable of
    # SGLang is there by the digest of its value, and a variable of another program is not recorded.
    assert on_disk["environment"] == {
        "retired_set": [],
        "engine": {
            "SGLANG_FAKE_PRIVATE_INPUT": _value_digest("FAKE-private-value"),
            "SGLANG_MAX_NEW_TOKENS_LIMIT": {"value": "7"},
            "SGL_FAKE_LEGACY_NAME": _value_digest("FAKE-legacy-value"),
        },
        "declared": {},
    }
    # The variable of the rules has its row, with nothing declared for it.
    assert _rows(on_disk, "environment.SGLANG_MAX_NEW_TOKENS_LIMIT") == [
        {"rule": "environment.SGLANG_MAX_NEW_TOKENS_LIMIT", "verdict": "pass", "requested": None, "resolved": "7"}
    ]
    assert [row["rule"] for row in on_disk["checks"] if row["rule"].startswith("environment.")] == [
        "environment.SGLANG_MAX_NEW_TOKENS_LIMIT"
    ]
    written = "".join(path.read_text(encoding="utf-8") for path in launch.pod.rglob("*") if path.is_file())
    assert "FAKE-private-value" not in written and "FAKE-legacy-value" not in written


def test_sglangs_variables_are_recorded_before_sglang_is_imported_and_tested_after_it(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        # FAKE of what importing sglang does with a variable under its legacy prefix (srt/environ.py
        # ``_handle_deprecated_envs``, called at the import of sglang): SGL_X becomes SGLANG_X.
        world.hooks["sglang_version"] = lambda: monkeypatch.setenv(
            "SGLANG_RADIX_FORCE_MISS", os.environ["SGL_RADIX_FORCE_MISS"]
        )

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare, env={"SGL_RADIX_FORCE_MISS": "1"})

    refusal = "SGLANG_RADIX_FORCE_MISS disables every cache hit"
    on_disk = _assert_failed_before_the_grid(launch, 64, f"undeclared_engine_environment: {refusal}")
    # The record is of what the pod was given: the legacy name, and not the name the import made of it.
    assert on_disk["environment"]["engine"] == {"SGL_RADIX_FORCE_MISS": _value_digest("1")}
    # The test is of the environment after the import, and its row holds the value under SGLang's name.
    assert _rows(on_disk, "environment.SGLANG_RADIX_FORCE_MISS") == [
        {
            "rule": "environment.SGLANG_RADIX_FORCE_MISS",
            "verdict": "fail",
            "requested": None,
            "resolved": "1",
            "detail": refusal,
        }
    ]
    # Refused once the arguments were parsed, and before SGLang resolved them.
    assert launch.world.events[-3:] == ["parse_server_args", "write", "sleep"]


def test_a_variable_that_sglangs_resolution_sets_is_held_as_well(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        # FAKE of a resolution step that sets one of SGLang's variables, as the one for DWDP does.
        world.hooks["resolve"] = lambda: monkeypatch.setenv("SGLANG_SCHEDULER_MAX_RECV_PER_POLL", "4")

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare)

    refusal = "SGLANG_SCHEDULER_MAX_RECV_PER_POLL must be unset (got 4)"
    on_disk = _assert_failed_before_the_grid(launch, 64, f"undeclared_engine_environment: {refusal}")
    # The pod was given no such variable, so the record of its environment has none; the row has the value.
    assert on_disk["environment"]["engine"] == {}
    (row,) = _rows(on_disk, "environment.SGLANG_SCHEDULER_MAX_RECV_PER_POLL")
    assert (row["verdict"], row["requested"], row["resolved"]) == ("fail", None, "4")
    assert launch.world.events[-3:] == ["resolve", "write", "sleep"]


def test_what_sglang_makes_of_its_variables_in_a_run_that_passes_is_not_in_the_record(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        # FAKE of the import of sglang, for a variable under the legacy prefix that no rule names, and of a
        # resolution step that sets a variable of the rules to a value that changes nothing.
        world.hooks["sglang_version"] = lambda: monkeypatch.setenv(
            "SGLANG_FAKE_LEGACY_NAME", os.environ["SGL_FAKE_LEGACY_NAME"]
        )
        world.hooks["resolve"] = lambda: monkeypatch.setenv("SGLANG_MAX_NEW_TOKENS_LIMIT", "7")

    env = {"SGL_FAKE_LEGACY_NAME": "FAKE-legacy-value"}
    launch = _launch(tmp_path, monkeypatch, "decode", prepare=prepare, env=env)

    on_disk = _assert_accepted(launch)
    # The record is of what the pod was given, in a run that goes on to its end as in one that is refused.
    assert on_disk["environment"]["engine"] == {"SGL_FAKE_LEGACY_NAME": _value_digest("FAKE-legacy-value")}
    # The variable that resolution set is held as it stands after resolution, and has its row.
    assert _rows(on_disk, "environment.SGLANG_MAX_NEW_TOKENS_LIMIT") == [
        {"rule": "environment.SGLANG_MAX_NEW_TOKENS_LIMIT", "verdict": "pass", "requested": None, "resolved": "7"}
    ]


# ---------------------------------------------------------------------------------------------------------------
# Text runs: the content word
# ---------------------------------------------------------------------------------------------------------------

# Whether a run is a text run: (``content.source`` of the request, None for a request without it; the expert
# keys of the model; text run).
CONTENT_TABLE = [
    (None, {}, False),
    ("auto", {}, False),
    ("seeded_token_ids", {}, False),
    ("dataset_text", {}, True),
    (None, {"num_experts": 8}, True),
    ("auto", {"num_experts": 8}, True),
    ("dataset_text", {"num_experts": 8}, True),
]


@pytest.mark.parametrize(("word", "experts", "text"), CONTENT_TABLE)
def test_a_launch_sends_what_the_content_word_and_the_model_ask_for(tmp_path, monkeypatch, word, experts, text):
    def prepare(world, _pod_dir):
        world.experts = experts

    if text:
        launch = _launch_text(tmp_path, monkeypatch, "prefill", prepare=prepare, word=word)
    else:
        # A run with seeded ids does not look at the dataset of its request: this one names nothing that
        # exists.
        fields = {
            "content.dataset.uri": str(tmp_path / "FAKE-no-such-file.json"),
            "content.dataset.sha256": "0" * 64,
            "content.dataset.cache_dir": "/FAKE/no/cache",
        }
        if word is not None:
            fields["content.source"] = word
        launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare, request=fields)

    on_disk = _assert_accepted(launch)
    content_block = on_disk["protocol"]["content"]
    assert content_block["source"] == ("dataset_text" if text else "seeded_token_ids")
    assert content_block["dataset"] == (launch.dataset if text else None)
    assert (_native(on_disk)["content"]["pool"] is not None) is text
    assert ("encode_texts" in launch.world.events) is text and ("tokenizer_class" in launch.world.events) is text
    assert _native(on_disk)["expert_keys"] == experts
    assert (_native(on_disk)["moe"] is None) is (not experts)
    assert on_disk["engine"]["model"]["has_expert_layers"] is bool(experts)


# ---------------------------------------------------------------------------------------------------------------
# Text runs: finding the dataset file
# ---------------------------------------------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dataset_request(tmp_path: Path, **dataset: object) -> dict:
    """A request with its defaults whose ``content.dataset`` has the given fields. Its result files would go
    to a folder of their own, which only the test of a temporary root inside that folder makes."""
    document = _request_document("decode", str(tmp_path / "FAKE-results" / "benchmark.json"))
    for key, value in dataset.items():
        _put(document, f"content.dataset.{key}", value)
    return contract.read_request(document)


def _dataset_failure(request: dict, environ: dict | None = None) -> tuple[str, str]:
    """The dataset cannot be had: the reason word and the detail of the failure, which is one line."""
    with pytest.raises(launcher._Failed) as raised:
        launcher._load_dataset(request, environ or {})
    assert "\n" not in raised.value.detail and raised.value.engine_message is None
    return raised.value.reason, raised.value.detail


def _fake_download(monkeypatch, data: bytes = b"[]", **options) -> _FakeUrlopen:
    """Put a FAKE ``urlopen`` in place that serves ``data``. Nothing is fetched."""
    fake = _FakeUrlopen(data, **options)
    monkeypatch.setattr(launcher.urllib.request, "urlopen", fake)
    return fake


# The random part in the name of a part file, made FAKE and fixed where a test has to name the file.
FAKE_PART_TOKEN = "FAKE0123456789ab"


def _fake_part_name(monkeypatch, cached: object) -> str:
    """Fix the random part of the next part files and return the name of the part file of ``cached``."""
    monkeypatch.setattr(core_content.secrets, "token_hex", lambda _bytes: FAKE_PART_TOKEN)
    return f"{cached}.{os.getpid()}.{FAKE_PART_TOKEN}.part"


def test_a_url_is_downloaded_once_into_the_cache_folder_of_the_request(tmp_path, monkeypatch, capsys):
    records = _fake_dataset_records(12)
    data = json.dumps(records).encode()
    cache = tmp_path / "cache" / "deeper"
    seen = {}
    fake = _fake_download(monkeypatch, data, on_read=lambda: seen.setdefault("during", sorted(os.listdir(cache))))
    request = _dataset_request(tmp_path, uri=FAKE_DATASET_URL, cache_dir=str(cache))
    part = _fake_part_name(monkeypatch, FAKE_DATASET_NAME)

    first, texts = launcher._load_dataset(request, {})

    cached = cache / FAKE_DATASET_NAME
    assert cached.read_bytes() == data and texts == _fake_kept_texts(records)
    # One call with the address and the socket timeout, and nothing else.
    assert fake.calls == [((FAKE_DATASET_URL,), {"timeout": 60})]
    # The whole address was fetched. What is printed and recorded leaves its query string out: a signed
    # address has its token there, and the record goes into every rank file.
    shown = FAKE_DATASET_URL.split("?")[0]
    assert shown != FAKE_DATASET_URL
    assert first == {
        "path": str(cached),
        "sha256": _sha256(data),
        "collection_pool": "conversation_sha256_even",
        "conversations": len(texts),
        "url": shown,
        "downloaded": True,
        # The folder that was used: the one the request names.
        "cache_dir": str(cache),
    }
    assert _stderr_lines(capsys) == [f"[sglbench] downloading the dataset {shown}"]
    # The bytes went into a part file named after this process and a random part, and were renamed into place.
    assert seen["during"] == [part]
    assert sorted(os.listdir(cache)) == [FAKE_DATASET_NAME]

    # The file is there now: it is hashed again and not fetched again.
    second, _ = launcher._load_dataset(request, {})
    assert second == {**first, "downloaded": False} and len(fake.calls) == 1
    # A dataset of one's own has no pinned digest: without a digest in the request the cached file is taken
    # as it is.
    other = json.dumps(_fake_dataset_records(5)).encode()
    cached.write_bytes(other)
    third, fewer = launcher._load_dataset(request, {})
    assert third == {**second, "sha256": _sha256(other), "conversations": len(fewer)} and len(fewer) < len(texts)
    assert len(fake.calls) == 1


def test_the_digest_of_the_request_is_compared_with_a_download_and_with_a_cached_file(tmp_path, monkeypatch):
    data = json.dumps(_fake_dataset_records(12)).encode()
    digest, wrong = _sha256(data), "f" * 64
    cache = tmp_path / "cache"
    fake = _fake_download(monkeypatch, data)
    fields = {"uri": FAKE_DATASET_URL, "cache_dir": str(cache)}
    cached = cache / FAKE_DATASET_NAME
    part = _fake_part_name(monkeypatch, cached)

    # A download with another digest is deleted and nothing is cached.
    failure = _dataset_failure(_dataset_request(tmp_path, **fields, sha256=wrong))
    assert failure == (
        "dataset_digest_mismatch",
        f"the downloaded dataset file {part} has the SHA-256 {digest}, expected {wrong}",
    )
    assert os.listdir(cache) == [] and len(fake.calls) == 1
    # With its own digest the same download is kept.
    assert launcher._load_dataset(_dataset_request(tmp_path, **fields, sha256=digest), {})[0]["downloaded"] is True
    assert os.listdir(cache) == [FAKE_DATASET_NAME] and len(fake.calls) == 2
    # A cached file with another digest fails the run. It is neither deleted nor fetched again.
    failure = _dataset_failure(_dataset_request(tmp_path, **fields, sha256=wrong))
    assert failure == (
        "dataset_digest_mismatch",
        f"the cached dataset file {cached} has the SHA-256 {digest}, expected {wrong}",
    )
    assert cached.read_bytes() == data and len(fake.calls) == 2


def test_the_default_dataset_is_dynamos_address_with_its_pinned_digest(tmp_path, monkeypatch):
    url, pinned = core_content.DEFAULT_DATASET_URI, core_content.DEFAULT_DATASET_SHA256
    data = b'[{"FAKE": "these bytes are not the default dataset"}]'
    cache = tmp_path / "cache"
    fake = _fake_download(monkeypatch, data)
    part = _fake_part_name(monkeypatch, cache / url.rpartition("/")[2])
    # A request that names no dataset, or names the default address itself: the default address. The FAKE
    # bytes do not have the pinned digest, so the download is refused and deleted.
    for fields in ({}, {"uri": url}):
        failure = _dataset_failure(_dataset_request(tmp_path, cache_dir=str(cache), **fields))
        assert failure == (
            "dataset_digest_mismatch",
            f"the downloaded dataset file {part} has the SHA-256 {_sha256(data)}, expected {pinned}",
        )
    assert [call[0] for call in fake.calls] == [(url,), (url,)] and os.listdir(cache) == []


def test_the_cache_folder_is_the_one_of_the_request_then_beside_hf_home_then_the_default(tmp_path, monkeypatch):
    _fake_download(monkeypatch, json.dumps(_fake_dataset_records(12)).encode())
    monkeypatch.chdir(tmp_path)
    hf_home = tmp_path / "models" / "hf-home"
    # The retired variable of the cache folder names another folder in every one of these environments. It
    # decides nothing, and its folder is never made.
    retired = tmp_path / "FAKE-from-the-variable"
    environ = {ENV_CACHE_DIR: str(retired), "HF_HOME": str(hf_home)}

    # The folder of the request decides, also over HF_HOME. It is made absolute and created with its parents.
    record, _ = launcher._load_dataset(
        _dataset_request(tmp_path, uri=FAKE_DATASET_URL, cache_dir="relative/cache"), environ
    )
    assert record["path"] == str(tmp_path / "relative" / "cache" / FAKE_DATASET_NAME)
    assert record["cache_dir"] == str(tmp_path / "relative" / "cache")
    assert not (tmp_path / "models").exists()
    # A request without one: ``fpm_datasets`` beside the directory HF_HOME names, which itself is not made.
    request = _dataset_request(tmp_path, uri=FAKE_DATASET_URL)
    record, _ = launcher._load_dataset(request, environ)
    assert record["path"] == str(tmp_path / "models" / "fpm_datasets" / FAKE_DATASET_NAME)
    assert sorted(entry.name for entry in (tmp_path / "models").iterdir()) == ["fpm_datasets"]
    # With neither, and with an HF_HOME that is set and empty: the default folder, which a fixture of this
    # file points into the temporary directory.
    for without in ({ENV_CACHE_DIR: str(retired)}, {ENV_CACHE_DIR: str(retired), "HF_HOME": ""}):
        record, _ = launcher._load_dataset(request, without)
        assert record["path"] == str(tmp_path / "FAKE-default-cache" / FAKE_DATASET_NAME)
    assert not retired.exists()


def test_a_folder_beside_hf_home_that_cannot_be_made_gives_a_fresh_folder_under_the_temporary_root(
    tmp_path, monkeypatch
):
    _fake_download(monkeypatch, json.dumps(_fake_dataset_records(12)).encode())
    # FAKE of a model cache on a volume that cannot be written: the parent of HF_HOME is a file here, so no
    # folder can be made beside HF_HOME.
    (tmp_path / "FAKE-read-only").write_text("FAKE", encoding="utf-8")
    scratch = tmp_path / "FAKE-scratch"
    scratch.mkdir()
    retired = tmp_path / "FAKE-from-the-variable"
    environ = {
        "HF_HOME": str(tmp_path / "FAKE-read-only" / "hf-home"),
        "TMPDIR": str(scratch),
        # The run script of a cell of Dynamo's vLLM worker answers the same case by exporting a folder under
        # this retired name. The pod finds its own folder and does not read the name.
        ENV_CACHE_DIR: str(retired),
    }

    record, _ = launcher._load_dataset(_dataset_request(tmp_path, uri=FAKE_DATASET_URL), environ)

    (folder,) = scratch.iterdir()
    assert folder.name.startswith("fpm_datasets.") and record["cache_dir"] == str(folder)
    assert record["path"] == str(folder / FAKE_DATASET_NAME) and record["downloaded"] is True
    assert not retired.exists()


def test_a_dataset_that_was_fetched_into_the_folder_of_the_result_files_is_rejected(tmp_path, monkeypatch):
    _fake_download(monkeypatch, json.dumps(_fake_dataset_records(12)).encode())
    # As above no folder can be made beside HF_HOME. The place the cache rule names first lies outside the
    # folder of the result files; the temporary root of the pod lies inside it, and so does the fresh folder
    # the file is fetched into.
    (tmp_path / "FAKE-read-only").write_text("FAKE", encoding="utf-8")
    request = _dataset_request(tmp_path, uri=FAKE_DATASET_URL)
    results = Path(request["run"]["output_path"]).parent
    scratch = results / "tmp"
    scratch.mkdir(parents=True)
    environ = {"HF_HOME": str(tmp_path / "FAKE-read-only" / "hf-home"), "TMPDIR": str(scratch)}

    reason, detail = _dataset_failure(request, environ)

    # The refusal names the file that was read, not the place that was looked at before the download.
    (folder,) = scratch.iterdir()
    assert folder.name.startswith("fpm_datasets.")
    assert (reason, detail) == (
        "rejected",
        f"the dataset file '{folder / FAKE_DATASET_NAME}' lies in the folder of the result files, '{results}'; "
        "the inputs of a run lie outside it",
    )


FAKE_DOWNLOAD_ERRORS = [
    (ConnectionResetError("FAKE: reset by peer"), "ConnectionResetError: FAKE: reset by peer"),
    (
        PermissionError("FAKE: the part file\ncannot be written"),
        "PermissionError: FAKE: the part file cannot be written",
    ),
    (ValueError("FAKE: unknown url type"), "ValueError: FAKE: unknown url type"),
    (http.client.IncompleteRead(b"FAKE"), "IncompleteRead: IncompleteRead(4 bytes read)"),
]


@pytest.mark.parametrize(
    ("error", "shown"), FAKE_DOWNLOAD_ERRORS, ids=[row[1].split(":")[0] for row in FAKE_DOWNLOAD_ERRORS]
)
@pytest.mark.parametrize("when", ["at the start", "in the transfer"])
def test_a_download_that_fails_is_unavailable_and_leaves_no_part_file(tmp_path, monkeypatch, error, shown, when):
    data = json.dumps(_fake_dataset_records(12)).encode()
    if when == "at the start":
        fake = _fake_download(monkeypatch, data, error=error)
    else:
        # FAKE: every byte arrives, and then the transfer breaks off.
        fake = _fake_download(monkeypatch, data, fail_after=error)
    cache = tmp_path / "cache"

    failure = _dataset_failure(_dataset_request(tmp_path, uri=FAKE_DATASET_URL, cache_dir=str(cache)))

    assert failure == ("dataset_unavailable", shown)
    # Nothing is tried a second time, and neither a part file nor a cached file is left.
    assert len(fake.calls) == 1 and os.listdir(cache) == []


def test_a_stop_during_a_download_passes_and_leaves_no_part_file(tmp_path, monkeypatch):
    _fake_download(monkeypatch, b"FAKE bytes", fail_after=KeyboardInterrupt())
    cache = tmp_path / "cache"

    with pytest.raises(KeyboardInterrupt):
        launcher._load_dataset(_dataset_request(tmp_path, uri=FAKE_DATASET_URL, cache_dir=str(cache)), {})

    assert os.listdir(cache) == []


def test_a_download_that_ends_before_the_announced_length_is_unavailable(tmp_path, monkeypatch):
    data = json.dumps(_fake_dataset_records(12)).encode()
    sent = len(data)

    def answer_announcing(length: str):
        # FAKE response with a ``Content-Length`` header; it serves every byte of ``data`` and then ends
        # without an error, as ``http.client`` ends a read with a size.
        response = _FakeResponse(data)
        response.headers = {"Content-Length": length}
        monkeypatch.setattr(launcher.urllib.request, "urlopen", lambda *_args, **_kwargs: response)

    cache = tmp_path / "cache"
    request = _dataset_request(tmp_path, uri=FAKE_DATASET_URL, cache_dir=str(cache))
    answer_announcing(str(sent + 100))
    failure = _dataset_failure(request)
    assert failure == (
        "dataset_unavailable",
        f"OSError: the transfer ended after {sent} of the {sent + 100} bytes the server announced",
    )
    # Nothing is cached, so a later run fetches the file again and does not find a part of it.
    assert os.listdir(cache) == []

    answer_announcing(str(sent))
    assert launcher._load_dataset(request, {})[0]["downloaded"] is True


# ---------------------------------------------------------------------------------------------------------------
# Text runs: the text pool and the run
# ---------------------------------------------------------------------------------------------------------------


def _assert_free_calls_are_text(world: _FakeWorld, text_ids: set[int]) -> None:
    """The seven calls before the first point are text after their allocated tokens.

    Every prompt starts with an allocated token. The shots of the aligned-prefix check, the third call, also
    have an allocated token after their cached unit.
    """
    unit = grid.cached_unit(world.limits.page_size)
    for number, call in enumerate(world.calls[:7]):
        assert call.key == (0, "free", number)
        allocated = {0, unit} if number == 2 else {0}
        for prompt in call.prompts:
            assert all(token in text_ids for position, token in enumerate(prompt) if position not in allocated)


def test_a_text_run_of_a_model_without_expert_layers_passes_the_validator_and_the_gate(tmp_path, monkeypatch):
    launch = _launch_text(tmp_path, monkeypatch, "decode", page_size=64)

    on_disk = _assert_accepted(launch)
    world = launch.world
    kept = _fake_kept_texts(_fake_dataset_records())
    # One tokenizer call, because the FAKE dataset has fewer texts than one batch holds.
    assert world.tokenizer_batches == [kept]

    # The content of the run: the source, the seed and the record of the dataset, with the folder a fetched
    # file would have been kept in. The record of the pool, its id range and its four counts, is SGLang's own.
    content_block = on_disk["protocol"]["content"]
    assert {key: content_block[key] for key in ("source", "seed", "token_range", "dataset")} == {
        "source": "dataset_text",
        "seed": "0",
        "token_range": FAKE_TOKEN_RANGE,
        "dataset": launch.dataset,
    }
    native = _native(on_disk)
    counts = _fake_pool_counts(kept)
    assert native["content"]["pool"] == counts
    # Some FAKE texts hold the written form of a FAKE token the model does not count. Those ids are dropped
    # and no other: the ids of the FAKE special token, which lie outside the token range, are text.
    beyond = sum(text.split().count("<FAKE-beyond>") for text in kept)
    special = sum(text.split().count("<FAKE-special>") for text in kept)
    assert counts["dropped_tokens"] == beyond > 0 and special > 0 and counts["dropped_conversations"] == 0
    assert counts["tokens"] == sum(len(text.split()) for text in kept) - beyond
    assert (native["expert_keys"], native["moe"]) == ({}, None)
    assert set(native) == {*LAUNCHER_NATIVE_KEYS, *DRIVER_NATIVE_KEYS}
    # The decode contexts are real cached state, made by a seed request.
    assert on_disk["protocol"]["state"]["decode_context"] == {
        "requested": "auto",
        "resolved": "real",
        "method": "radix_cache_seed",
        "reason": None,
    }

    # Every prompt is made of ids the FAKE tokenizer gave for words of the dataset, apart from the allocated
    # tokens: the first token of a prompt and the first new token of a shot with cached tokens.
    text_ids = {_FakeTokenizer.fake_id(word) for text in kept for word in text.split()} - {FAKE_MODEL_VOCAB_SIZE}
    assert 2 in text_ids and not FAKE_TOKEN_RANGE[0] <= 2 < FAKE_TOKEN_RANGE[1]
    built = launch.planned()
    _assert_free_calls_are_text(world, text_ids)
    for point in built.points:
        for call in launch.calls_of(point.benchmark_id):
            skipped = {0, point.cached_tokens} if call.key[1] in ("warm", "meas") else {0}
            for prompt in call.prompts:
                assert all(token in text_ids for position, token in enumerate(prompt) if position not in skipped)
                # The allocated tokens come from the token range. A token of the text can lie outside it.
                assert all(FAKE_TOKEN_RANGE[0] <= prompt[position] < FAKE_TOKEN_RANGE[1] for position in skipped)
    # No id the model does not count reached the engine, and the id of the FAKE special token did.
    sent = {token for call in world.calls for prompt in call.prompts for token in prompt}
    assert max(sent) < FAKE_MODEL_VOCAB_SIZE and 2 in sent


def test_the_pool_is_filled_batch_by_batch_in_dataset_order_until_it_holds_its_target(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "POOL_ENCODE_BATCH", 8)
    monkeypatch.setattr(launcher, "POOL_TOKEN_TARGET", 1500)

    launch = _launch_text(tmp_path, monkeypatch, "decode")

    on_disk = _assert_accepted(launch)
    kept = _fake_kept_texts(_fake_dataset_records())
    batches = launch.world.tokenizer_batches
    # Batches of eight texts in the order of the dataset, and no text after the batch that reached the target.
    assert all(len(batch) == 8 for batch in batches) and 2 < len(batches) < len(kept) // 8
    encoded = [text for batch in batches for text in batch]
    assert encoded == kept[: len(encoded)]
    counts = _fake_pool_counts(encoded)
    assert _native(on_disk)["content"]["pool"] == counts
    assert _fake_pool_counts(encoded[:-8])["tokens"] < 1500 <= counts["tokens"]
    # The record of the dataset still counts every kept text of the file, not only those in the pool.
    assert on_disk["protocol"]["content"]["dataset"]["conversations"] == len(kept) > len(encoded)


def test_a_text_run_takes_a_downloaded_dataset_and_then_the_cached_file(tmp_path, monkeypatch):
    records = _fake_dataset_records()
    data = json.dumps(records).encode()
    cache = tmp_path / "FAKE-cache"
    fake = _FakeUrlopen(data)
    fields = {
        "content.source": "dataset_text",
        "content.dataset.uri": FAKE_DATASET_URL,
        "content.dataset.cache_dir": str(cache),
        "content.dataset.sha256": _sha256(data),
    }
    # The retired name of the cache folder is set to another folder, as an image or a shell can set it. The
    # folder of the request is the one that is used.
    retired = tmp_path / "FAKE-from-the-variable"
    env = {ENV_CACHE_DIR: str(retired)}

    def prepare(_world, _pod_dir):
        monkeypatch.setattr(launcher.urllib.request, "urlopen", fake)

    first = _launch(tmp_path / "first", monkeypatch, "prefill", request=fields, env=env, prepare=prepare)
    second = _launch(tmp_path / "second", monkeypatch, "prefill", request=fields, env=env, prepare=prepare)

    record = {
        "path": str(cache / FAKE_DATASET_NAME),
        "sha256": _sha256(data),
        "collection_pool": "conversation_sha256_even",
        "conversations": len(_fake_kept_texts(records)),
        "url": FAKE_DATASET_URL.split("?")[0],  # without the query string
        "downloaded": True,
        "cache_dir": str(cache),
    }
    first_file, second_file = _assert_accepted(first), _assert_accepted(second)
    assert first_file["protocol"]["content"]["dataset"] == record
    assert second_file["protocol"]["content"]["dataset"] == {**record, "downloaded": False}
    assert fake.calls == [((FAKE_DATASET_URL,), {"timeout": 60})]
    assert not retired.exists() and first_file["environment"]["retired_set"] == [ENV_CACHE_DIR]
    # Both launches sent the same prompts: the content is a function of the seed and of the pool.
    assert [call.prompts for call in first.world.calls] == [call.prompts for call in second.world.calls]


# The reasons with which the launcher fails a text run: ``dataset_unavailable``, ``dataset_digest_mismatch``,
# ``dataset_empty`` and ``tokenizer_unavailable``. Each ends with exit code 65 and a failed result that carries
# the reason.


def test_a_dataset_that_cannot_be_had_fails_the_run_before_the_engine_is_built(tmp_path, monkeypatch, capsys):
    missing = tmp_path / "FAKE-no-such-dataset.json"
    reason = f"dataset_unavailable: the dataset path {missing} is not an existing file"

    launch = _launch_text(tmp_path, monkeypatch, "decode", request={"content.dataset.uri": str(missing)})

    on_disk = _assert_failed_before_the_grid(launch, 65, reason)
    # SGLang's arguments were resolved and dumped; nothing was built, so nothing is shut down.
    assert launch.world.events[-4:] == ["model_facts", "resolved_dict", "write", "sleep"]
    assert launch.dump_path.exists() and launch.world.shutdowns == 0
    # Every check before the dataset has its row, and each passed.
    assert [(row["rule"], row["verdict"]) for row in on_disk["checks"]] == [
        ("release", "pass"),
        ("kv_cache.argument", "pass"),
        ("kv_cache.prefix_cache", "pass"),
        ("model.has_expert_layers", "pass"),
        ("layout", "pass"),
    ]
    assert _stderr_lines(capsys)[-2:] == [
        f"[sglbench] FAILED: {reason}",
        f"[sglbench] wrote the failed result {launch.rank_path}",
    ]


def test_a_dataset_with_another_digest_fails_the_run_as_a_digest_mismatch(tmp_path, monkeypatch):
    wrong = "0" * 64

    launch = _launch_text(tmp_path, monkeypatch, "prefill", request={"content.dataset.sha256": wrong})

    path, digest = launch.dataset["path"], launch.dataset["sha256"]
    reason = f"dataset_digest_mismatch: the dataset file {path} has the SHA-256 {digest}, expected {wrong}"
    _assert_failed_before_the_grid(launch, 65, reason)
    assert "build_engine" not in launch.world.events


def test_a_dataset_file_that_is_replaced_after_it_was_hashed_fails_the_run(tmp_path, monkeypatch):
    path = tmp_path / "prompts.json"
    path.write_bytes(b'[{"FAKE": "the file that was hashed"}]')
    hashed = hashlib.sha256(path.read_bytes()).hexdigest()
    replaced = b'[{"FAKE": "the file another launcher put in its place"}]'
    resolve = core_content.resolve_dataset

    def resolve_then_replace(*args, **kwargs):
        resolved = resolve(*args, **kwargs)
        path.write_bytes(replaced)
        return resolved

    monkeypatch.setattr(core_content, "resolve_dataset", resolve_then_replace)

    failure = _dataset_failure(_dataset_request(tmp_path, uri=str(path)))

    assert failure == (
        "dataset_unavailable",
        f"{path} changed while it was read: its SHA-256 was {hashed} and is now {hashlib.sha256(replaced).hexdigest()}",
    )


def test_a_dataset_that_is_not_a_list_of_records_fails_the_run_as_dataset_unavailable(tmp_path, monkeypatch):
    launch = _launch_text(tmp_path, monkeypatch, "prefill", records={"FAKE": "not a list"})

    reason = (
        f"dataset_unavailable: {launch.dataset['path']}: ValueError: the dataset must be a list of records, got dict"
    )
    _assert_failed_before_the_grid(launch, 65, reason)
    assert "build_engine" not in launch.world.events


def test_a_dataset_without_a_kept_text_fails_the_run_as_dataset_empty(tmp_path, monkeypatch, capsys):
    records = [{"id": "FAKE", "conversations": [{"from": "human", "value": "FAKE: too short"}]}] * 9

    launch = _launch_text(tmp_path, monkeypatch, "decode", records=records)

    reason = (
        f"dataset_empty: the dataset {launch.dataset['path']} gives no text: no record has a text that the recipe keeps"
    )
    _assert_failed_before_the_grid(launch, 65, reason)
    assert launch.world.events[-4:] == ["model_facts", "resolved_dict", "write", "sleep"]
    assert f"[sglbench] FAILED: {reason}" in _stderr_lines(capsys)


def test_a_tokenizer_that_cannot_encode_the_texts_fails_the_run_as_tokenizer_unavailable(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        world.raises["encode_texts"] = RuntimeError("FAKE: the tokenizer has\n no batch call")

    launch = _launch_text(tmp_path, monkeypatch, "prefill", prepare=prepare)

    assert launch.code == 65
    (line,) = launch.artifact()["errors"]
    assert line.startswith("tokenizer_unavailable: RuntimeError: FAKE: the tokenizer has no batch call")
    _assert_failed_before_the_grid(launch, 65, line)
    assert launch.world.events[-4:] == ["encode_texts", "shutdown", "write", "sleep"]


def test_a_signal_while_the_texts_are_encoded_is_recorded_as_a_stop(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        world.hooks["encode_texts"] = lambda: _deliver(signal.SIGTERM)

    launch = _launch_text(tmp_path, monkeypatch, "prefill", prepare=prepare)

    _assert_failed_before_the_grid(launch, 65, "stopped: signal SIGTERM")
    # The engine is built by then, so the order is the one of a stop: the watchdog, the file, the shutdown.
    assert launch.world.events[-5:] == ["encode_texts", "stop_subprocess_watchdog", "write", "shutdown", "sleep"]


# ---------------------------------------------------------------------------------------------------------------
# Models with expert layers: the layout of the expert layers
# ---------------------------------------------------------------------------------------------------------------

FAKE_EXPERTS = {"num_experts": 60, "num_experts_per_tok": 4, "moe_intermediate_size": 1408}


_EP_WITHOUT_EXPERTS = "expert parallelism needs a model with expert layers (ep_size={})"
_EP_NOT_TP = "ep_size must be 1 or the TP size (ep_size={}, tp_size={})"


@pytest.mark.parametrize(
    ("ep_size", "tp_size", "experts", "refusal"),
    [
        # A model without expert layers has nothing the flag could spread.
        (2, 2, {}, _EP_WITHOUT_EXPERTS.format(2)),
        # A size between 1 and the TP size mixes two layouts, and a size above it is none.
        (2, 4, FAKE_EXPERTS, _EP_NOT_TP.format(2, 4)),
        (4, 2, FAKE_EXPERTS, _EP_NOT_TP.format(4, 2)),
        (0, 2, FAKE_EXPERTS, _EP_NOT_TP.format(0, 2)),
    ],
)
def test_any_other_expert_parallel_size_is_refused(ep_size, tp_size, experts, refusal):
    view = _FakeView({**FAKE_RESOLVED_ARGUMENTS, "ep_size": ep_size, "tp_size": tp_size})

    with pytest.raises(launcher._Failed) as raised:
        launcher._check_expert_parallel(view, experts)

    assert (raised.value.reason, raised.value.detail) == ("rejected", refusal)


@pytest.mark.parametrize(
    ("experts", "resolved", "refusal"),
    [
        ({}, {"ep_size": 2, "tp_size": 2}, _EP_WITHOUT_EXPERTS.format(2)),
        (FAKE_EXPERTS, {"ep_size": 2, "tp_size": 4}, _EP_NOT_TP.format(2, 4)),
    ],
)
def test_a_layout_of_expert_layers_the_benchmark_does_not_cover_ends_the_launch(
    tmp_path, monkeypatch, experts, resolved, refusal
):
    def prepare(world, _pod_dir):
        world.experts = experts
        world.resolved.update(resolved)

    launch = _launch_text(tmp_path, monkeypatch, "decode", prepare=prepare, word=None)

    on_disk = _assert_failed_before_the_grid(launch, 64, f"rejected: {refusal}")
    assert "build_engine" not in launch.world.events
    # Refused after the model config was read, as no layout of any cell: the row of the model is in the
    # result, and the row of the layout, which holds the sizes against one cell, was not reached.
    assert launch.world.events[-4:] == ["model_expert_keys", "model_facts", "write", "sleep"]
    (row,) = _rows(on_disk, "model.has_expert_layers")
    assert (row["verdict"], row["resolved"]) == ("pass", bool(experts))
    assert _rows(on_disk, "layout") == []


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_end_to_end_a_model_with_expert_layers_and_expert_parallelism_passes_the_validator_and_the_gate(
    tmp_path, monkeypatch, capsys, mode
):
    # The cell AISim plans for this layout: two GPUs, tensor and expert parallel, one expert group for each.
    cell = _tep_cell(mode)
    pod_dir = _pod(tmp_path, cell, sglang_version=FAKE_SGLANG_VERSION)

    def prepare(world, _pod_dir):
        world.experts = FAKE_EXPERTS

    # No content word: the expert keys of the FAKE model config make this a text run.
    launch = _launch_text(
        tmp_path,
        monkeypatch,
        mode,
        word=None,
        tp_size=2,
        flags=["--ep-size", "2"],
        prepare=prepare,
        pod=(cell, pod_dir),
        real_compat=True,
    )

    _assert_no_module_of_the_benchmark_is_replaced()
    assert (launch.cell.parallel_strategy, launch.cell.topology.moe_ep, launch.cell.topology.tp) == ("tep", 2, 2)
    # The request names the layout of that cell in the six sizes of the contract.
    assert launch.request["target"]["layout"] == {
        "tp": 2,
        "pp": 1,
        "dp": 1,
        "cp": 1,
        "moe_tp": 1,
        "moe_ep": 2,
        "nodes": 1,
    }
    assert launch.request["target"]["model"]["has_expert_layers"] is True
    on_disk = _assert_accepted(launch)
    world = launch.world
    # ``--ep-size 2`` and ``--tp-size 2`` reached the FAKE parser as they were typed.
    assert world.sglang_argv == ["--ep-size", "2", *_fake_sglang_argv(1, 2), STREAMING_FLAG]
    assert world.entry_calls == [(0, 0, 0, None), (1, 1, 0, None)]

    native = _native(on_disk)
    assert set(native) == {*LAUNCHER_NATIVE_KEYS, *DRIVER_NATIVE_KEYS}
    assert native["expert_keys"] == FAKE_EXPERTS
    assert native["moe"] == {
        "ep_size": 2,
        "moe_a2a_backend": "none",
        "moe_runner_backend": "auto",
        "moe_dense_tp_size": None,
        "enable_eplb": False,
    }
    assert (native["tp_size"], native["scheduler_processes"]) == (2, 2)
    # SGLang's sizes against the layout of the request, and the layout the result holds in the contract's sizes.
    assert _rows(on_disk, "layout") == [
        {
            "rule": "layout",
            "verdict": "pass",
            "requested": {"tp": 2, "dp": 1, "moe_tp": 1, "moe_ep": 2},
            "resolved": {"tp_size": 2, "attn_dp_size": 1, "ep_size": 2},
        }
    ]
    layout = on_disk["engine"]["layout"]
    assert {key: layout[key] for key in ("tp", "dp", "moe_tp", "moe_ep")} == {
        "tp": 2,
        "dp": 1,
        "moe_tp": 1,
        "moe_ep": 2,
    }
    assert on_disk["engine"]["model"]["has_expert_layers"] is True
    kept = _fake_kept_texts(_fake_dataset_records())
    content_block = on_disk["protocol"]["content"]
    assert (content_block["source"], content_block["seed"]) == ("dataset_text", "0")
    assert (content_block["token_range"], content_block["dataset"]) == (FAKE_TOKEN_RANGE, launch.dataset)
    assert native["content"]["pool"] == _fake_pool_counts(kept)
    if mode == "decode":
        # The decode contexts of a cell with expert parallelism are real cached state, in the rank file and
        # in the merged file alike.
        state = {"requested": "auto", "resolved": "real", "method": "radix_cache_seed", "reason": None}
        assert on_disk["protocol"]["state"]["decode_context"] == state
        merged = json.loads(launch.merged_path.read_text(encoding="utf-8"))
        assert merged["protocol"]["state"]["decode_context"] == state
        assert {row["state"] for row in on_disk["results"]} == {"real"}

    # What the launcher asked of the FAKE sglang package, in order: the model config before the engine, read
    # for its expert keys and for the facts of the model; the tokenizer after it, one batch call for the
    # texts of the FAKE dataset.
    assert world.events == [
        "clock",
        "load_plugins",
        "prepare_server_args",
        "resolve_once",
        "get_platform",
        "from_server_args",
        "from_server_args",
        "resolved_dict",
        "Engine",
        "tokenizer",
        "Engine.shutdown",
        "sleep",
    ]
    assert world.tokenizer_batches == [kept]
    # Every request went out as token ids, as in a run with seeded ids: no text reaches the engine.
    assert all(request["prompt"] is None and request["more"] == {} for request in world.engine_requests)
    text_ids = {_FakeTokenizer.fake_id(word) for text in kept for word in text.split()}
    _assert_free_calls_are_text(world, text_ids)
    lines = _stderr_lines(capsys)
    assert lines[-1] == f"[sglbench] complete: wrote {launch.rank_path}, {launch.merged_path}"
    (pool_line,) = [line for line in lines if line.startswith("[sglbench] the text pool holds ")]
    assert f"texts went through {__name__}._FakeTokenizer in " in pool_line


# The launcher's own end of a run whose sizes are not those of the layout its request names (runtime/
# sglbench_rules.py ``layout_check``), in one line. The braces take what the rule says of the sizes.
_POD_WANTS_THE_LAYOUT = "resolved_facts_mismatch: layout: {}"
# The same end for a request of a model with expert layers whose pod finds none (``expert_layers_check``). The
# rule fails when the model config is read, before the sizes are held against the layout.
_POD_WANTS_EXPERT_LAYERS = (
    "resolved_facts_mismatch: model.has_expert_layers: the cell is for a model with expert layers, and the pod "
    "found none in the model it loaded"
)
# name: (the strategy of the cell, its GPUs, the expert keys the pod finds, the content word of the request or
# None for none, what reached the pod in the place of the launch of the cell as keywords of ``_launch``, the
# line with which the pod ends the run itself or None for a complete run, the fields the host finds the
# echoed request to differ in from the request file of the cell folder or None)
_RUNS_OF_A_MOE_CELL = {
    "tep": ("tep", 2, FAKE_EXPERTS, None, {}, None, None),
    # The command of a pure TP cell has no --ep-size, and SGLang's expert-parallel size of 1 is its layout.
    "pure-tp": ("pure_tp", 2, FAKE_EXPERTS, None, {}, None, None),
    "one-gpu": ("single", 1, FAKE_EXPERTS, None, {}, None, None),
    "one-gpu-with-the-text-word": ("single", 1, FAKE_EXPERTS, "dataset_text", {}, None, None),
    # The command of a TEP cell reached the pod without --ep-size. The request names the layout of the cell,
    # so the launcher finds the expert-parallel size of another cell and ends the run before its first point.
    "tep-without-ep-size": (
        "tep",
        2,
        FAKE_EXPERTS,
        None,
        {"command": ("--ep-size", None)},
        _POD_WANTS_THE_LAYOUT.format("ep_size must be 2, SGLang resolved 1"),
        None,
    ),
    # The other way round: the command of a pure TP cell reached the pod with the --ep-size of the TEP cell.
    "pure-tp-with-ep-size": (
        "pure_tp",
        2,
        FAKE_EXPERTS,
        None,
        {"command": ("--ep-size", "2")},
        _POD_WANTS_THE_LAYOUT.format("ep_size must be 1, SGLang resolved 2"),
        None,
    ),
    # The pod found no expert layers in the model config, and the request says the model has them.
    "no-experts-found": ("single", 1, {}, None, {}, _POD_WANTS_EXPERT_LAYERS, None),
    # The pod ran the request of a cell of a model without expert layers, with seeded ids, and found none: a
    # complete run of another cell. The capability table refuses the seeded word in the request of this cell.
    "no-experts-found-with-the-seeded-word": (
        "single",
        1,
        {},
        None,
        {"ran": {"target.model.has_expert_layers": False, "content.source": "seeded_token_ids"}},
        None,
        "content.source, target.model.has_expert_layers",
    ),
    "no-experts-found-with-the-text-word": ("single", 1, {}, "dataset_text", {}, _POD_WANTS_EXPERT_LAYERS, None),
}


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("name", list(_RUNS_OF_A_MOE_CELL))
def test_end_to_end_the_host_holds_what_the_launcher_recorded_against_the_cell_of_a_moe_plan(
    tmp_path, monkeypatch, mode, name
):
    strategy, gpus, experts, word, reached, ended, differing = _RUNS_OF_A_MOE_CELL[name]
    # The cells AISim plans for a model with expert layers without DP attention: the one-GPU cell, the TEP cell
    # and the pure TP cell. The expert-parallel size is the GPU count in a TEP cell and 1 in the other two.
    if strategy == "single":
        cell = _cell(phase=mode, dp=1, strategy="single")
    else:
        cell = _tep_cell(mode, gpus) if strategy == "tep" else _pure_tp_cell(mode, gpus)
    assert (cell.parallel_strategy, cell.topology.tp) == (strategy, gpus)
    assert cell.topology.moe_ep == (gpus if strategy == "tep" else 1)

    def prepare(world, _pod_dir):
        world.experts = experts

    # The cell folder holds the request of the cell, of a model with expert layers, and the record of its launch.
    launch = _launch_text(
        tmp_path, monkeypatch, mode, word=word, prepare=prepare, cell=cell, experts=True, real_compat=True, **reached
    )

    _assert_no_module_of_the_benchmark_is_replaced()

    def held_against_the_cell():
        """The validator as the host calls it for a cell of an SGLang plan whose model has expert layers."""
        return _held_by_the_host(launch, expected_moe=True)

    if ended is not None:
        # The pod held the run against its request and ended it. The host publishes nothing of such a run.
        _assert_failed_before_the_grid(launch, 64, ended)
        refusal = _not_complete_refusal(launch, ended)
    elif differing is not None:
        # The run is complete for the launcher, the gate and the contract validator: it is the run of the
        # request the pod was given, which is not the request of the cell.
        _assert_accepted(launch)
        refusal = _evidence_refusal(launch, "echo", rank=0, request_file="request.json", fields=differing)
    else:
        _assert_accepted(launch)
        assert len(held_against_the_cell().points) == len(launch.planned().points)
        return
    with pytest.raises(ValueError) as refused:
        held_against_the_cell()
    assert str(refused.value) == refusal


def _dense_tp_cell(mode: str, tp_size: int = 2):
    """A cell of a model without expert layers under tensor parallelism: ``tp_size`` GPUs, every other size 1."""
    cell = _cell(phase=mode, dp=1, strategy="tp")
    return dataclasses.replace(cell, topology=ParallelTopology(tp=tp_size, pp=1, dp=1, moe_tp=1, moe_ep=1, cp=1))


# Expert keys the launcher looks up and the plan does not count (capabilities.py, ``_is_moe``, reads the three
# counts ``n_routed_experts``, ``num_local_experts`` and ``num_experts``): a model the plan takes for dense and
# the launcher for one with expert layers.
FAKE_EXPERTS_THE_PLAN_DOES_NOT_COUNT = {"moe_num_experts": 8, "num_experts_per_tok": 2}
# name: (the GPUs of the cell, the expert keys the pod finds, the sizes the launcher records as SGLang's TP
# size and its expert-parallel size, the second None for no moe block, the flag that reached the pod with
# another value than the launch of the cell has or None, the line with which the pod ends the run itself or
# None for a complete run)
_RUNS_OF_A_DENSE_CELL = {
    "one-gpu": (1, {}, (1, None), None, None),
    "tp": (2, {}, (2, None), None, None),
    # The command of a cell reached the pod with the --tp-size of the other cell. The request names the size
    # of its cell, so the launcher finds the size of another cell and ends the run before its first point.
    "tp-on-one-gpu": (
        2,
        {},
        (1, None),
        ("--tp-size", "1"),
        _POD_WANTS_THE_LAYOUT.format("tp_size must be 2, SGLang resolved 1"),
    ),
    "one-gpu-on-two": (
        1,
        {},
        (2, None),
        ("--tp-size", "2"),
        _POD_WANTS_THE_LAYOUT.format("tp_size must be 1, SGLang resolved 2"),
    ),
    # The pod found expert layers. Without --ep-size every rank holds a slice of every expert, which is the
    # tensor parallelism of the cell.
    "experts-found": (2, FAKE_EXPERTS_THE_PLAN_DOES_NOT_COUNT, (2, 1), None, None),
    "experts-found-on-one-gpu": (1, FAKE_EXPERTS_THE_PLAN_DOES_NOT_COUNT, (1, 1), None, None),
    # With an --ep-size of the tensor-parallel size SGLang runs the TEP layout, which is no cell of a model
    # without expert layers.
    "experts-found-with-ep-size": (
        2,
        FAKE_EXPERTS_THE_PLAN_DOES_NOT_COUNT,
        (2, 2),
        ("--ep-size", "2"),
        _POD_WANTS_THE_LAYOUT.format("ep_size must be 1, SGLang resolved 2"),
    ),
}


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("name", list(_RUNS_OF_A_DENSE_CELL))
def test_end_to_end_the_host_holds_what_the_launcher_recorded_against_the_cell_of_a_dense_plan(
    tmp_path, monkeypatch, mode, name
):
    gpus, experts, (tp_size, ep_size), command, ended = _RUNS_OF_A_DENSE_CELL[name]
    # The cells AISim plans for a model without expert layers: the one-GPU cell and the tensor-parallel cells.
    cell = _cell(phase=mode, dp=1, strategy="single") if gpus == 1 else _dense_tp_cell(mode, gpus)
    assert (cell.topology.tp, cell.topology.dp, cell.topology.moe_ep) == (gpus, 1, 1)

    def prepare(world, _pod_dir):
        world.experts = experts

    # The cell folder holds the request of the cell, of a model without expert layers, and the record of its
    # launch. No content word: the launcher sends seeded ids, or dataset text when it finds expert layers.
    launch = _launch_text(
        tmp_path,
        monkeypatch,
        mode,
        word=None,
        prepare=prepare,
        cell=cell,
        experts=False,
        command=command,
        real_compat=True,
    )

    _assert_no_module_of_the_benchmark_is_replaced()
    if ended is None:
        on_disk = _assert_accepted(launch)
    else:
        # The pod held the run against its request and ended it.
        on_disk = _assert_failed_before_the_grid(launch, 64, ended)
    # The sizes SGLang resolved, as the row of the layout rule holds them in the file of each of these runs.
    (row,) = _rows(on_disk, "layout")
    assert row["resolved"] == {"tp_size": tp_size, "attn_dp_size": 1, "ep_size": ep_size}
    assert row["verdict"] == ("pass" if ended is None else "fail")
    if ended is None:
        # They are the launcher's own three keys of a complete result: the ``moe`` key is there with null when
        # the launcher found no expert layers.
        native = _native(on_disk)
        recorded_ep_size = None if native["moe"] is None else native["moe"]["ep_size"]
        assert (native["tp_size"], native["attn_dp_size"], recorded_ep_size) == (tp_size, 1, ep_size)

    def held_against_the_cell():
        """The validator as the host calls it for a cell of an SGLang plan whose model has no expert layers."""
        return _held_by_the_host(launch, expected_moe=False)

    if ended is None:
        assert len(held_against_the_cell().points) == len(launch.planned().points)
    else:
        # The host publishes nothing of a run the pod ended.
        with pytest.raises(ValueError) as refused:
            held_against_the_cell()
        assert str(refused.value) == _not_complete_refusal(launch, ended)


# ---------------------------------------------------------------------------------------------------------------
# The KV cache: what SGLang resolved, what the engine stored, and the label of the cell
# ---------------------------------------------------------------------------------------------------------------

# The KV-cache labels an option can name for a cell: the three with a rule for the dtype they stand for
# (runtime/sglbench_rules.py ``KV_STORED_DTYPES``) and one without.
_KV_LABELS_OF_A_CELL = ("bfloat16", "fp8", "nvfp4", "int8")
# name: (the choice the command passes with --kv-cache-dtype, what a FAKE override of SGLang's resolution
# declares, the name of the FAKE dtype the FAKE scheduler processes store or None for the one the FAKE rule
# gives, the resolved argument and the stored dtype the result files must record, the labels whose stored
# dtype and argument the files hold)
_RUNS_OF_THE_KV_CACHE = {
    # The command of an fp8 cell and that of a bfloat16 cell, for a FAKE model that loads in bfloat16.
    "an-fp8-cell": ("fp8_e4m3", {}, None, "fp8_e4m3", "torch.float8_e4m3fn", ("fp8",)),
    "a-bfloat16-cell": ("auto", {}, None, "auto", "torch.bfloat16", ("bfloat16",)),
    # A FAKE engine whose model loads in float16, as SGLang loads a float16 or a float32 checkpoint. No label
    # stands for that pool: AISim has no KV-cache dtype for float16, and its rows may not pass for bfloat16.
    "a-bfloat16-cell-of-a-float16-model": ("auto", {}, "float16", "auto", "torch.float16", ()),
    # A FAKE engine that stores FP8 for ``auto``, as SGLang does for a model whose quantization config asks for
    # an FP8 KV cache. The argument still says ``auto``, and the files are those of an fp8 cell: the argument is
    # compared with nothing.
    "a-bfloat16-cell-of-a-model-that-asks-for-fp8": (
        "auto",
        {},
        "float8_e4m3fn",
        "auto",
        "torch.float8_e4m3fn",
        ("fp8",),
    ),
    # A FAKE override that makes ``fp8_e4m3`` of ``auto``, as SGLang's overrides do for some architectures. The
    # launcher records what resolution left, not what the command said.
    "a-bfloat16-cell-of-an-architecture-sglang-overrides": (
        "auto",
        {"kv_cache_dtype": "fp8_e4m3"},
        None,
        "fp8_e4m3",
        "torch.float8_e4m3fn",
        ("fp8",),
    ),
    # The command with the choice nvfp4, which is the name of that label as well. No plan carries the label.
    "an-nvfp4-cell": ("nvfp4", {}, None, "nvfp4", "torch.float4_e2m1fn_x2", ("nvfp4",)),
    # SGLang's other FP4 recipe stores the same dtype. No label stands for it: the argument tells the two apart.
    "the-other-fp4-recipe": ("fp4_mx_block16", {}, None, "fp4_mx_block16", "torch.float4_e2m1fn_x2", ()),
    # A FAKE engine that stores the FP4 dtype for ``auto``: the dtype of an nvfp4 cell without its argument.
    "a-bfloat16-cell-that-stored-fp4": ("auto", {}, "float4_e2m1fn_x2", "auto", "torch.float4_e2m1fn_x2", ()),
    # Dtypes no label stands for: another FP8 dtype of torch, and a float32 pool.
    "an-fp8-cell-that-stored-another-fp8-dtype": ("fp8_e4m3", {}, "float8_e5m2", "fp8_e4m3", "torch.float8_e5m2", ()),
    "a-bfloat16-cell-that-stored-float32": ("auto", {}, "float32", "auto", "torch.float32", ()),
}


# The labels a request may carry, each with the argument its cell is sent with and the stored dtype it stands
# for. Typed here on their own.
_KV_LABELS_OF_A_REQUEST = {"bfloat16": ("auto", "torch.bfloat16"), "fp8": ("fp8_e4m3", "torch.float8_e4m3fn")}
_ANOTHER_ARGUMENT = "SGLang resolved another argument than the cell was sent with; the stored dtype decides"
# The launcher's own end of a run whose engine stored another dtype than the label of its request stands for,
# in one line. The braces take what the rule says (runtime/sglbench_rules.py ``kv_stored_dtype_check``).
_POD_WANTS_THE_STORED_DTYPE = "resolved_facts_mismatch: kv_cache.stored_dtype: {}"


def _launch_of_the_kv_cache(tmp_path, monkeypatch, mode: str, name: str, label: str, cell: object | None = None):
    """Launch the run ``name`` of ``_RUNS_OF_THE_KV_CACHE`` for a request with the KV-cache label ``label``.

    Two GPUs under tensor parallelism: two FAKE scheduler processes, each with a KV pool of its own. With
    ``cell`` the launch is that of the collected cell ``cell``, whose label is ``label``: the pod gets the
    choice of the run where the record of the launch has the argument the label is sent as.
    """
    choice, overrides, stored_name, _resolved, _stored, _accepted = _RUNS_OF_THE_KV_CACHE[name]

    def prepare(world, _pod_dir):
        world.overrides = dict(overrides)
        if stored_name is not None:
            world.kv_pool_dtype = _fake_torch_dtype(stored_name)

    if cell is None:
        launch = _launch(
            tmp_path,
            monkeypatch,
            mode,
            tp_size=2,
            kv_cache=choice,
            prepare=prepare,
            real_compat=True,
            request={"engine.kv_cache_dtype": label},
        )
    else:
        assert (cell.topology.tp, cell.kv_cache_dtype) == (2, label)
        command = None if choice == _KV_LABELS_OF_A_REQUEST[label][0] else (KV_CACHE_FLAG, choice)
        launch = _launch(tmp_path, monkeypatch, mode, prepare=prepare, real_compat=True, cell=cell, command=command)
    _assert_no_module_of_the_benchmark_is_replaced()
    assert launch.world.sglang_argv[-3:-1] == [KV_CACHE_FLAG, choice]
    return launch


def _assert_the_kv_cache_of_the_run(launch: _Launch, name: str, label: str) -> dict | None:
    """What the pod makes of the run ``name`` for the label ``label``: the rank file of a complete run, or None
    for a run the pod ended because the engine stored another dtype than the label stands for."""
    _choice, _overrides, _stored_name, resolved, stored, _accepted = _RUNS_OF_THE_KV_CACHE[name]
    sent, stands_for = _KV_LABELS_OF_A_REQUEST[label]
    # The driver read what both headers of the real recorder report.
    assert [lines[0]["kv_cache_stored_dtype"] for lines in _rank_logs(launch)] == [stored, stored]
    kv_cache = {"dtype": label, "stored_dtype": stored, "argument": resolved, "prefix_cache": True}
    # Another argument than the label is sent as is no mismatch: SGLang resolves one by its own rules for some
    # models, and the stored dtype says which KV cache the rows are of.
    argument_row = {"rule": "kv_cache.argument", "verdict": "pass", "requested": sent, "resolved": resolved}
    if resolved != sent:
        argument_row.update(verdict="adjusted", detail=_ANOTHER_ARGUMENT)
    stored_row = {"rule": "kv_cache.stored_dtype", "verdict": "pass", "requested": label, "resolved": stored}
    if stored == stands_for:
        on_disk = _assert_accepted(launch)
        assert on_disk["engine"]["kv_cache"] == kv_cache
        assert (_rows(on_disk, "kv_cache.argument"), _rows(on_disk, "kv_cache.stored_dtype")) == (
            [argument_row],
            [stored_row],
        )
        return on_disk
    # The rows of the cell would be published under a label their KV cache is not the one of: the run ends
    # after the build, which is where the stored dtype is known, and before its first request.
    detail = f"the label {label!r} stands for the stored dtype {stands_for!r}"
    on_disk = _assert_failed_before_the_grid(launch, 64, _POD_WANTS_THE_STORED_DTYPE.format(detail))
    assert on_disk["engine"]["kv_cache"] == kv_cache
    assert (_rows(on_disk, "kv_cache.argument"), _rows(on_disk, "kv_cache.stored_dtype")) == (
        [argument_row],
        [{**stored_row, "verdict": "fail", "detail": detail}],
    )
    assert "Engine" in launch.world.events
    return None


@pytest.mark.parametrize("label", list(_KV_LABELS_OF_A_REQUEST))
@pytest.mark.parametrize("name", list(_RUNS_OF_THE_KV_CACHE))
def test_end_to_end_the_pod_holds_the_dtype_the_engine_stored_against_the_kv_cache_label_of_the_request(
    tmp_path, monkeypatch, name, label
):
    stored = _RUNS_OF_THE_KV_CACHE[name][4]

    launch = _launch_of_the_kv_cache(tmp_path, monkeypatch, "prefill", name, label)

    on_disk = _assert_the_kv_cache_of_the_run(launch, name, label)
    # Complete for exactly the label whose stored dtype the engine stored, whatever argument the command named.
    assert (on_disk is not None) == (stored == _KV_LABELS_OF_A_REQUEST[label][1])


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("name", list(_RUNS_OF_THE_KV_CACHE))
def test_end_to_end_the_host_holds_the_dtype_the_engine_stored_against_the_kv_cache_label_of_the_cell(
    tmp_path, monkeypatch, mode, name
):
    choice, _overrides, _stored_name, _resolved, _stored, accepted = _RUNS_OF_THE_KV_CACHE[name]
    # The cell carries the label whose KV cache the files hold where a request may carry it, and otherwise the
    # one the choice of the command stands for. Its request carries the same label.
    by_choice = "fp8" if choice == "fp8_e4m3" else "bfloat16"
    label = next((label for label in accepted if label in _KV_LABELS_OF_A_REQUEST), by_choice)
    sent, stands_for = _KV_LABELS_OF_A_REQUEST[label]
    cell = dataclasses.replace(_dense_tp_cell(mode, 2), kv_cache_dtype=label)

    launch = _launch_of_the_kv_cache(tmp_path, monkeypatch, mode, name, label, cell=cell)

    # The record of the launch has the argument the label is sent as, whatever choice reached the pod.
    rendered = launch.rendered_argv()
    assert rendered[rendered.index(KV_CACHE_FLAG) + 1] == sent
    on_disk = _assert_the_kv_cache_of_the_run(launch, name, label)
    # The validator as a caller without a plan calls it, and as the host calls it for a cell of an SGLang plan
    # whose model has no expert layers: what it holds of the KV cache is the same for both.
    for expected_moe in (None, False):
        if on_disk is None:
            # The pod ended the run itself: there are no rows, and the host publishes nothing of the run.
            assert label not in accepted
            detail = f"the label {label!r} stands for the stored dtype {stands_for!r}"
            refusal = _not_complete_refusal(launch, _POD_WANTS_THE_STORED_DTYPE.format(detail))
        elif choice != sent:
            # The engine stored what the label stands for, so the run is complete in the pod. It is the run of
            # another command than the one the host rendered for the cell, and the host refuses it by that.
            refusal = _evidence_refusal(
                launch, "argv", rank=0, found=launch.engine_argv, expected=rendered, launch_file="launch.json"
            )
        else:
            collection = _held_by_the_host(launch, expected_moe=expected_moe)
            assert len(collection.points) == len(launch.planned().points)
            continue
        with pytest.raises(ValueError) as refused:
            _held_by_the_host(launch, expected_moe=expected_moe)
        assert str(refused.value) == refusal
    if on_disk is None or choice != sent:
        return

    # The rows of a cell are published under the label of the cell. The files of the run are those of a cell
    # with the label of its request, and of a cell with no other label.
    for other in _KV_LABELS_OF_A_CELL:
        if other == label:
            continue
        with pytest.raises(ValueError) as refused:
            _held_by_the_host(launch, dataclasses.replace(cell, kv_cache_dtype=other))
        assert str(refused.value) == _evidence_refusal(launch, "kv_label", found=label, expected=other)


# ---------------------------------------------------------------------------------------------------------------
# Where the points come from: the request of a cell names it, and the host holds the result against the plan
# ---------------------------------------------------------------------------------------------------------------

# The variable a pod could inherit a points file through. The contract retires it: the request carries the text
# of a points file itself.
ENV_POINTS_FILE = "DYN_BENCHMARK_POINTS_FILE"
# A valid points file of one point for each phase, as a pod could inherit it from its image or its deployment.
ONE_POINT_MANIFEST = {
    "schema_version": 3,
    "prefill": [{"batch_size": 1, "total_prefill_tokens": 16, "total_kv_read_tokens": 0}],
    "decode": [{"batch_size": 1, "total_kv_read_tokens": 16}],
}
# What the host says a plan names for its points: the grid the launcher generates, or its frozen points file by
# the digest in the braces.
_THE_GENERATED_GRID = "the generated grid"
_THE_POINTS_FILE = "the points file with the digest {!r}"


def _inherited_points_file(tmp_path: Path) -> tuple[Path, str]:
    """Write the one-point file where no result file goes; return its path and the SHA256 of its bytes."""
    path = tmp_path / "inherited" / "points.json"
    path.parent.mkdir()
    path.write_text(json.dumps(ONE_POINT_MANIFEST), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _plan_without_a_points_file(cell):
    """The stand-in plan of the runner suite as an SGLang plan whose options hold no points file."""
    plan = _sglang_plan(cell)
    plan.options.benchmark_points_json = None
    plan.options.benchmark_points_sha256 = None
    return plan


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_end_to_end_a_pod_that_inherits_a_points_file_measures_the_grid_its_command_names(tmp_path, monkeypatch, mode):
    inherited, _digest = _inherited_points_file(tmp_path)
    cell = _dense_tp_cell(mode, 1)

    # The request of a cell whose plan has no points file names the generated grid.
    launch = _launch(tmp_path, monkeypatch, mode, env={ENV_POINTS_FILE: str(inherited)}, cell=cell)

    # The launcher measured its generated grid, which holds more than the one point of the inherited file. The
    # variable is reported by its name and read by nobody.
    on_disk = _assert_accepted(launch)
    planned = launch.planned().points
    assert on_disk["coverage"]["expected_points"] == on_disk["coverage"]["completed_points"] == len(planned) > 1
    assert (on_disk["grid"]["source"], on_disk["grid"]["inputs"]["manifest"]) == ("generated", None)
    assert on_disk["environment"]["retired_set"] == [ENV_POINTS_FILE]
    # The host takes the files for the plan, and the writer of the rows gives a row for every point.
    plan = _plan_without_a_points_file(cell)
    rows = aggregate_cell(plan, cell, launch.root, expected_attempt_id="attempt")
    assert len(rows) == len(planned)


def _launch_with_the_one_point_file(tmp_path: Path, monkeypatch, mode: str) -> tuple[_Launch, str]:
    """Launch a cell whose request carries the text of the one-point file, and hold the pod's side of the run.

    Returns the launch and the refusal of the host for a plan without a points file.
    """
    _inherited, digest = _inherited_points_file(tmp_path)
    cell = _dense_tp_cell(mode, 1)
    text = json.dumps(ONE_POINT_MANIFEST)
    assert hashlib.sha256(text.encode()).hexdigest() == digest
    launch = _launch(tmp_path, monkeypatch, mode, cell=cell, manifest=text)

    # The run is complete and accounts for every point it expected, which is one. The gate in the pod and
    # the rules of the validator that count points have nothing to hold against it.
    on_disk = _assert_accepted(launch)
    assert (on_disk["coverage"]["expected_points"], on_disk["coverage"]["completed_points"]) == (1, 1)
    assert on_disk["grid"]["source"] == "manifest"
    assert on_disk["request"]["workload"]["points"]["manifest"] == text
    refusal = _evidence_refusal(
        launch, "points_source", expected=_THE_GENERATED_GRID, found_source="manifest", found_digest=digest
    )
    return launch, refusal


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_end_to_end_the_host_refuses_the_points_of_an_inherited_file_for_a_plan_without_one(
    tmp_path, monkeypatch, mode
):
    # A request that carries the text of the one-point file, for a cell whose plan has no points file.
    launch, refusal = _launch_with_the_one_point_file(tmp_path, monkeypatch, mode)
    digest = launch.request["workload"]["points"]["sha256"]
    # A caller that says nothing of the points of the plan takes the files.
    assert len(_held_by_the_host(launch).points) == 1

    # Held against the plan, which has no points file, the files are refused, so that the one row is not
    # published as the cell.
    with pytest.raises(ValueError) as refused:
        _held_by_the_host(launch, expected_points=SglangPointsSource("generated"))
    assert str(refused.value) == refusal

    # The same files are those of a plan that froze this very file, and of no plan that froze another one.
    frozen = SglangPointsSource("manifest", digest, ONE_POINT_MANIFEST)
    assert len(_held_by_the_host(launch, expected_points=frozen).points) == 1
    other = "0" * 64
    with pytest.raises(ValueError) as refused:
        _held_by_the_host(launch, expected_points=SglangPointsSource("manifest", other, ONE_POINT_MANIFEST))
    assert str(refused.value) == _evidence_refusal(
        launch,
        "points_source",
        expected=_THE_POINTS_FILE.format(other),
        found_source="manifest",
        found_digest=digest,
    )


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_end_to_end_the_writer_of_rows_refuses_the_points_of_an_inherited_file_for_a_plan_without_one(
    tmp_path, monkeypatch, mode
):
    launch, refusal = _launch_with_the_one_point_file(tmp_path, monkeypatch, mode)

    # The writer of the rows holds the files against the plan as the validator does, with the same words.
    with pytest.raises(ValueError) as refused:
        aggregate_cell(
            _plan_without_a_points_file(launch.cell), launch.cell, launch.root, expected_attempt_id="attempt"
        )
    assert str(refused.value) == refusal


# ---------------------------------------------------------------------------------------------------------------
# DP attention: the launch of a DEP cell
# ---------------------------------------------------------------------------------------------------------------


def _fake_expected_rank_sample(point: grid.Point, rank: int) -> float:
    """The FAKE sample of one attention-DP rank, worked out here from the FAKE timings.

    The FAKE scheduler processes of a step launch their batches one after the other, each a FAKE host step
    after the one before, and the results of a step are on the host at one FAKE moment. A prefill sample runs
    from the launch of the rank's own batch, so rank ``r`` has ``r`` host steps less than rank 0. A decode
    sample is taken between two outputs, which are the same moments for every rank.
    """
    if point.phase == grid.PREFILL:
        ticks = FAKE_EXTEND_BASE_TICKS + point.batch_size * point.new_tokens - rank * FAKE_HOST_TICKS
        return ticks / TICKS_PER_SECOND
    return _fake_expected_sample(point)


def _launch_dep(
    tmp_path: Path,
    monkeypatch,
    mode: str = "decode",
    *,
    dp_size: int = 2,
    prepare=None,
    collected: bool = False,
    **options,
) -> _Launch:
    """Launch a DEP cell: a FAKE model with expert layers on ``dp_size`` attention-DP ranks, with dataset text.

    SGLang's arguments are the ones of the cell: ``--tp-size D --attn-dp-size D --ep-size D``. With the FAKE
    compat functions no parser reads ``--ep-size``, so the resolved value is put into the FAKE world here.
    The request names the layout of the cell and declares SGLang's input blocker for its ranks. It names no
    content word: the expert keys of the FAKE model config make this a text run.

    With ``collected`` the launch is that of the collected cell, for a test that asks the host: the cell folder
    holds the request and the record of the launch, and the pod runs both (``_launch``, ``cell``).
    """
    cell = _dep_cell(mode, dp_size)

    def prepare_dep(world, pod):
        world.experts = FAKE_EXPERTS
        world.resolved["ep_size"] = dp_size
        if prepare is not None:
            prepare(world, pod)

    if collected:
        return _launch_text(tmp_path, monkeypatch, mode, word=None, prepare=prepare_dep, cell=cell, **options)
    pod_dir = _pod(tmp_path, cell, sglang_version=FAKE_SGLANG_VERSION)
    return _launch_text(
        tmp_path,
        monkeypatch,
        mode,
        word=None,
        tp_size=dp_size,
        dp_size=dp_size,
        flags=["--ep-size", str(dp_size)],
        prepare=prepare_dep,
        pod=(cell, pod_dir),
        **options,
    )


def _assert_ranks_complete(launch: _Launch) -> list[dict]:
    """A complete run with two attention-DP ranks: exit code 0, one rank file per rank and the merged file,
    and the contract validator and the gate's check accept them. Returns the rank files, in rank order."""
    built = launch.planned()
    assert launch.code == 0
    rank_paths = launch.rank_paths(2)
    assert launch.result_files() == sorted([*(path.name for path in rank_paths), launch.merged_path.name])
    on_disk = _contract(rank_paths, launch.merged_path)
    for rank, payload in enumerate(on_disk):
        assert (payload["status"], payload["valid"]) == ("complete", True)
        assert (payload["stop_reason"], payload["error"], payload["errors"]) == (None, None, [])
        assert payload["request"] == launch.request
        assert {row["verdict"] for row in payload["checks"]} <= {"pass", "adjusted"}
        layout = payload["engine"]["layout"]
        assert (layout["dp"], layout["dp_size"], layout["dp_rank"]) == (2, 2, rank)
        assert payload["coverage"] == {
            "expected_points": len(built.points),
            "completed_points": len(built.points),
            "skipped_points": 0,
        }
        assert (payload["grid"]["digest"], payload["grid"]["expected_points"]) == (built.digest, len(built.points))
        for point, row in zip(built.points, payload["results"], strict=True):
            # A row holds the record of its own rank: the batch size and the token counts of ONE rank, which
            # are the point's, and the FAKE sample of that rank's own FAKE scheduler process.
            (fpm,) = row["fpms"]
            assert (row["point"], row["state"], row["state_method"]) == (point.as_dict(), *_expected_state(point))
            assert (fpm["dp_rank"], fpm["wall_time"], fpm["worker_id"]) == (
                rank,
                _fake_expected_rank_sample(point, rank),
                FAKE_WORKER_ID,
            )
            assert fpm["scheduled_requests"] == artifact.scheduled_requests(point.as_dict())
            if point.phase == grid.DECODE:
                assert [sample["wall_time"] for sample in fpm["samples"]] == _fake_expected_steps(point)
        # Every rank file carries the same run, the same checks and the same facts of the run.
        assert (payload["run"], payload["checks"]) == (on_disk[0]["run"], on_disk[0]["checks"])
        assert (payload["engine"]["native"], payload["protocol"]) == (_native(on_disk[0]), on_disk[0]["protocol"])
    # The merged file names both rank files and holds the record of every rank in every row.
    merged = json.loads(launch.merged_path.read_text(encoding="utf-8"))
    assert merged["artifact_type"] == "merged"
    assert [entry["name"] for entry in merged["files"]] == [path.name for path in rank_paths]
    for point, row in zip(built.points, merged["results"], strict=True):
        assert [(fpm["dp_rank"], fpm["wall_time"]) for fpm in row["fpms"]] == [
            (rank, _fake_expected_rank_sample(point, rank)) for rank in (0, 1)
        ]
    gate = _gate([str(path) for path in rank_paths], launch.mode)
    assert gate.returncode == GATE_ACCEPT, gate.stderr
    return on_disk


def _assert_ranks_accepted(launch: _Launch) -> list[dict]:
    """A complete run with two attention-DP ranks that the pod and the host accept. Returns the rank files, in
    rank order."""
    built = launch.planned()
    on_disk = _assert_ranks_complete(launch)
    # The validator as the host calls it for a cell of an SGLang plan whose model has expert layers. Both rank
    # files echo the request file of the cell folder, which names the layout of the cell, and the launcher
    # held the three sizes SGLang resolved against it: for a DEP cell of D ranks SGLang's TP size D, its
    # expert-parallel size D and D attention-DP ranks.
    collection = _held_by_the_host(launch, expected_moe=True)
    assert [measurement.point for measurement in collection.points] == built.point_dicts()
    assert [measurement.rank_wall_times for measurement in collection.points] == [
        tuple((rank, _fake_expected_rank_sample(point, rank)) for rank in (0, 1)) for point in built.points
    ]
    assert (collection.runtime_run_id, collection.runtime_grid_digest) == (on_disk[0]["run"]["run_id"], built.digest)
    return on_disk


def _rank_logs(launch: _Launch) -> list[list[dict]]:
    """The lines of every recorder log of the one run of a launch, in the order of the FAKE process ids."""
    (recorder_dir,) = launch.recorder_dirs()
    return [
        [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for path in sorted(recorder_dir.iterdir())
    ]


DP_ATTENTION_FACTS = {"local_control_broadcast": False, "input_blocker": True, "placement": "round_robin_checked"}
_DEP_LAYOUT = {"tp": 1, "pp": 1, "dp": 2, "cp": 1, "moe_tp": 1, "moe_ep": 2, "nodes": 1}


# What the pod inherits under the name of the blocker variable: nothing, or a value that switches it off.
@pytest.mark.parametrize("inherited", [None, "0"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_end_to_end_a_dep_launch_passes_the_contract_validator_and_the_gate(
    tmp_path, monkeypatch, capsys, mode, inherited
):
    seen = {}

    def prepare(world, _pod_dir):
        # What the FAKE scheduler processes inherit: the variable as it stands when the engine is built.
        world.hooks["Engine"] = lambda: seen.update(blocker=os.environ.get(BLOCKER_ENV))

    # No content word: the expert keys of the FAKE model config make this a text run.
    env = {} if inherited is None else {BLOCKER_ENV: inherited}
    launch = _launch_dep(tmp_path, monkeypatch, mode, prepare=prepare, real_compat=True, env=env)

    _assert_no_module_of_the_benchmark_is_replaced()
    topology = launch.cell.topology
    assert (launch.cell.parallel_strategy, topology.tp, topology.dp, topology.moe_ep) == ("dep", 1, 2, 2)
    # The request names that layout in the six sizes of the contract, and declares SGLang's input blocker for
    # its two ranks.
    assert launch.request["target"]["layout"] == _DEP_LAYOUT
    assert launch.request["engine"]["environment"] == {BLOCKER_ENV: "1"}
    built = launch.planned()
    assert len(built.points) >= 8 and built.missing_phases == ()
    on_disk = _assert_ranks_complete(launch)
    world = launch.world

    # The arguments of the cell reached the FAKE parser as they were typed, and nothing was added but the
    # streaming flag.
    assert world.sglang_argv == ["--ep-size", "2", *_fake_sglang_argv(1, 2, 2), STREAMING_FLAG]
    assert world.sglang_argv[-3:-1] == ["--attn-dp-size", "2"]
    # The record of the environment is of the pod as it was given, with what the request declares beside it.
    # The variable was held against the rules as the pod had it, which is what its row shows. Only then did
    # the launcher set it to the declared value, before the engine was built, and it left it set.
    engine_variables = {} if inherited is None else {BLOCKER_ENV: {"value": inherited}}
    assert on_disk[0]["environment"] == {
        "retired_set": [],
        "engine": engine_variables,
        "declared": {BLOCKER_ENV: "1"},
    }
    assert _rows(on_disk[0], f"environment.{BLOCKER_ENV}") == [
        {"rule": f"environment.{BLOCKER_ENV}", "verdict": "pass", "requested": "1", "resolved": inherited}
    ]
    assert seen == {"blocker": "1"} and os.environ[BLOCKER_ENV] == "1"

    # One FAKE scheduler process for each attention-DP rank, each started through the recorder's entry with
    # the ten arguments SGLang passes there: the DP rank, and after the pipe the three display ranks.
    assert world.entry is recorder.recorder_entry
    assert world.entry_calls == [(0, 0, 0, 0), (1, 1, 0, 1)]
    assert world.entry_displays == [(0, 0, 0), (1, 1, 1)]
    assert [type(scheduler).__name__ for scheduler in world.schedulers] == ["SglbenchRecorderScheduler"] * 2

    # Two logs, written by the real recorder. Both processes are the leader of their rank and have a blocker.
    logs = _rank_logs(launch)
    headers = [lines[0] for lines in logs]
    assert [(header["pid"], header["leader"], header["format"]) for header in headers] == [
        (4100, True, 3),
        (4101, True, 3),
    ]
    assert [header["checks"]["input_blocker"] for header in headers] == [True, True]
    assert headers[0]["limits"] == headers[1]["limits"]

    # Every call is SGLang's public batch call and nothing else: no request names a rank, and no field is
    # set beyond those of a run with one rank.
    assert len(world.engine_requests) == len(world.calls)
    for request, call in zip(world.engine_requests, world.calls, strict=True):
        assert request == {
            "prompt": None,
            "sampling_params": {"max_new_tokens": call.max_new_tokens, "temperature": 0.0, "ignore_eos": True},
            "stream": True,
            "more": {},
        }
    # Every call is balanced: slot by slot and rank inside. The request ids carry the planned rank, and the
    # FAKE DP controller, which deals the requests out in turn, placed each on that rank.
    for call in world.calls:
        slots, odd = divmod(len(call.rids), 2)
        assert odd == 0 and call.ranks == [0, 1] * slots
        parts = [content.parse_request_id(rid) for rid in call.rids]
        assert [(part["slot"], part["rank"]) for part in parts] == [
            (slot, rank) for slot in range(slots) for rank in (0, 1)
        ]
        assert call.rank_modes[0] == call.rank_modes[1] == call.modes
    order = [call.key[0] for call in world.calls if call.key[0]]
    assert order == sorted(order) and set(order) == {point.benchmark_id for point in built.points}

    native = _native(on_disk[0])
    assert set(native) == {*LAUNCHER_NATIVE_KEYS, DP_NATIVE_KEY, *DRIVER_NATIVE_KEYS}
    # The sizes SGLang resolved for the cell: its TP size counts the processes of both ranks.
    assert (native["tp_size"], native["attn_dp_size"], native["moe"]["ep_size"]) == (2, 2, 2)
    assert _rows(on_disk[0], "layout") == [
        {
            "rule": "layout",
            "verdict": "pass",
            "requested": {"tp": 1, "dp": 2, "moe_tp": 1, "moe_ep": 2},
            "resolved": {"tp_size": 2, "attn_dp_size": 2, "ep_size": 2},
        }
    ]
    assert native[DP_NATIVE_KEY] == DP_ATTENTION_FACTS
    assert (native["staging"], native["scheduler_processes"], native["recorder_format"]) == (
        "balanced_batch_call",
        2,
        3,
    )
    assert native["expert_keys"] == FAKE_EXPERTS and native["restaged_points"] == []
    kept = _fake_kept_texts(_fake_dataset_records())
    content_block = on_disk[0]["protocol"]["content"]
    assert (content_block["source"], content_block["seed"]) == ("dataset_text", "0")
    assert (content_block["token_range"], content_block["dataset"]) == (FAKE_TOKEN_RANGE, launch.dataset)
    assert native["content"]["pool"] == _fake_pool_counts(kept)
    if mode == "decode":
        # The decode contexts are real cached state on both ranks.
        state = {"requested": "auto", "resolved": "real", "method": "radix_cache_seed", "reason": None}
        assert on_disk[0]["protocol"]["state"]["decode_context"] == state
        assert {row["state"] for payload in on_disk for row in payload["results"]} == {"real"}

    lines = _stderr_lines(capsys)
    rank_0, rank_1 = launch.rank_paths(2)
    assert lines[-1] == f"[sglbench] complete: wrote {rank_0}, {rank_1}, {launch.merged_path}"
    assert (
        "[sglbench] DP attention with 2 ranks: SGLANG_ENABLE_COLOCATED_BATCH_GEN is set to 1 for the scheduler "
        "processes, as the request declares, and every call carries the same number of prompts for every rank"
    ) in lines


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_end_to_end_a_dep_launch_passes_the_validator_and_the_gate(tmp_path, monkeypatch, mode):
    launch = _launch_dep(tmp_path, monkeypatch, mode, real_compat=True, collected=True)

    # The files the contract validator and the gate's check take in the pod are the files of the DEP cell for
    # the host as well.
    _assert_ranks_accepted(launch)


# ---------------------------------------------------------------------------------------------------------------
# DP attention: what the launcher admits
# ---------------------------------------------------------------------------------------------------------------

_DEP_ONLY = (
    "attn_dp_size={} is supported only as the DEP layout of a model with expert layers "
    "(tp_size == attn_dp_size and ep_size == tp_size): {}"
)
_ROUND_ROBIN = (
    "load_balance_method must be round_robin under DP attention (got {}); the requests of a call are placed "
    "on the ranks in turn"
)
_LM_HEAD = "enable_dp_lm_head is not supported (enable_dp_lm_head={})"
_BATCH_ENCODE = (
    "enable_tokenizer_batch_encode must be off under DP attention (got {}); SGLang then sends a call as one "
    "batch message outside its block region, so the ranks are not released together"
)

# The three sizes of a DEP layout with two ranks.
_DEP_SIZES = {"attn_dp_size": 2, "tp_size": 2, "ep_size": 2}
# (expert keys of the model, resolved fields beside the defaults, the whole refusal)
DP_LAYOUT_REFUSALS = [
    # A model without expert layers has no cell with DP attention.
    ({}, {"attn_dp_size": 2, "tp_size": 2, "ep_size": 2}, _DEP_ONLY.format(2, "the model has no expert layers")),
    # Attention TP above 1 inside a DP rank: the TP size is a multiple of the number of ranks.
    (FAKE_EXPERTS, {"attn_dp_size": 2, "tp_size": 4, "ep_size": 4}, _DEP_ONLY.format(2, "tp_size=4")),
    # Every rank holds a slice of every expert: no cell is planned for that under DP attention.
    (FAKE_EXPERTS, {"attn_dp_size": 2, "tp_size": 2}, _DEP_ONLY.format(2, "ep_size=1")),
    # Inside the DEP layout: how the DP controller places a request, and the output head.
    (
        FAKE_EXPERTS,
        {"attn_dp_size": 2, "tp_size": 2, "ep_size": 2, "load_balance_method": "total_tokens"},
        _ROUND_ROBIN.format("total_tokens"),
    ),
    (FAKE_EXPERTS, {"attn_dp_size": 2, "tp_size": 2, "ep_size": 2, "enable_dp_lm_head": True}, _LM_HEAD.format("true")),
    # Inside the DEP layout: batch tokenization, with which SGLang sends a call as one message that its
    # block and unblock messages do not enclose.
    (
        FAKE_EXPERTS,
        {"attn_dp_size": 2, "tp_size": 2, "ep_size": 2, "enable_tokenizer_batch_encode": True},
        _BATCH_ENCODE.format("true"),
    ),
    # The settings are tested in this order, and the first that fails is named.
    (
        FAKE_EXPERTS,
        {**_DEP_SIZES, "enable_dp_lm_head": True, "enable_tokenizer_batch_encode": True},
        _LM_HEAD.format("true"),
    ),
]


@pytest.mark.parametrize(("experts", "resolved", "refusal"), DP_LAYOUT_REFUSALS)
def test_every_other_layout_with_dp_attention_is_refused(experts, resolved, refusal):
    view = _FakeView({**FAKE_RESOLVED_ARGUMENTS, **resolved})

    with pytest.raises(launcher._Failed) as raised:
        launcher._check_dp_attention(view, experts)

    assert (raised.value.reason, raised.value.detail) == ("rejected", refusal)


@pytest.mark.parametrize(
    ("experts", "resolved", "refusal"),
    [
        # A model without expert layers on two attention-DP ranks; the request asks for dataset text.
        ({}, {"attn_dp_size": 2, "tp_size": 2}, _DEP_ONLY.format(2, "the model has no expert layers; ep_size=1")),
        # The DEP layout with a setting the launcher refuses inside it.
        (FAKE_EXPERTS, {**_DEP_SIZES, "enable_dp_lm_head": True}, _LM_HEAD.format("true")),
    ],
)
def test_a_dp_attention_layout_the_benchmark_does_not_cover_ends_the_launch_with_64(
    tmp_path, monkeypatch, capsys, experts, resolved, refusal
):
    stale = b'{"stale": "rank 1 of an earlier run"}'

    def prepare(world, pod_dir):
        world.experts = experts
        world.resolved.update(resolved)
        (pod_dir / "benchmark_dp1.json").write_bytes(stale)

    # The request names one rank, and SGLang resolved two from its arguments.
    launch = _launch_text(tmp_path, monkeypatch, "decode", prepare=prepare)

    on_disk = _assert_failed_before_the_grid(launch, 64, f"rejected: {refusal}")
    # Refused after the model config was read and before anything was built, set or dumped.
    assert launch.world.events[-4:] == ["model_expert_keys", "model_facts", "write", "sleep"]
    assert "build_engine" not in launch.world.events and not launch.dump_path.exists()
    assert BLOCKER_ENV not in os.environ
    # The number of ranks is the one of the request: one failed rank file, at the output path, and the stale
    # file of another rank is gone. Nothing of the engine is in the result but the rows of the checks that ran.
    assert launch.result_files() == ["benchmark.json"]
    assert "engine" not in on_disk and "layout" not in {row["rule"] for row in on_disk["checks"]}
    assert _rows(on_disk, "model.has_expert_layers") == [
        {"rule": "model.has_expert_layers", "verdict": "pass", "requested": bool(experts), "resolved": bool(experts)}
    ]
    assert _stderr_lines(capsys)[-2:] == [
        f"[sglbench] FAILED: rejected: {refusal}",
        f"[sglbench] wrote the failed result {launch.rank_path}",
    ]


# ---------------------------------------------------------------------------------------------------------------
# The sizes SGLang resolved against the layout of the request
# ---------------------------------------------------------------------------------------------------------------


def test_sizes_sglang_resolved_for_another_layout_than_the_request_names_are_a_mismatch(tmp_path, monkeypatch):
    # Two scheduler processes under tensor parallelism, for a request that names one GPU.
    launch = _launch(tmp_path, monkeypatch, "prefill", tp_size=2, request={"target.layout.tp": 1})

    detail = "tp_size must be 1, SGLang resolved 2"
    on_disk = _assert_failed_before_the_grid(launch, 64, f"resolved_facts_mismatch: layout: {detail}")
    # The result holds the row that failed behind the rows of the checks before it.
    assert [(row["rule"], row["verdict"]) for row in on_disk["checks"]] == [
        ("release", "pass"),
        ("kv_cache.argument", "pass"),
        ("kv_cache.prefix_cache", "pass"),
        ("model.has_expert_layers", "pass"),
        ("layout", "fail"),
    ]
    assert _rows(on_disk, "layout") == [
        {
            "rule": "layout",
            "verdict": "fail",
            "requested": {"tp": 1, "dp": 1, "moe_tp": 1, "moe_ep": 1},
            "resolved": {"tp_size": 2, "attn_dp_size": 1, "ep_size": None},
            "detail": detail,
        }
    ]
    # Nothing was built or dumped for it.
    assert launch.world.events[-3:] == ["model_facts", "write", "sleep"]
    assert "build_engine" not in launch.world.events and not launch.dump_path.exists()


def test_a_layout_of_the_expert_layers_that_sglang_has_no_size_for_is_held_in_the_sizes_of_the_request(
    tmp_path, monkeypatch
):
    def prepare(world, _pod_dir):
        world.experts = FAKE_EXPERTS
        world.resolved["ep_size"] = 2

    # SGLang's three sizes are those of the request, so the fact row of the layout passes. The request names
    # two processes for each expert group, and with an expert-parallel size of 2 over a TP size of 2 SGLang
    # runs one.
    launch = _launch_text(
        tmp_path,
        monkeypatch,
        "decode",
        tp_size=2,
        flags=["--ep-size", "2"],
        prepare=prepare,
        request={"target.layout.moe_tp": 2},
    )

    resolved = {"tp": 2, "pp": 1, "dp": 1, "cp": 1, "moe_tp": 1, "moe_ep": 2}
    refusal = (
        f"SGLang resolved the layout {resolved} and the request names {resolved | {'moe_tp': 2}}; they differ in moe_tp"
    )
    on_disk = _assert_failed_before_the_grid(launch, 64, f"rejected: {refusal}")
    assert [row["verdict"] for row in _rows(on_disk, "layout")] == ["pass"]
    assert "build_engine" not in launch.world.events and not launch.dump_path.exists()


# ---------------------------------------------------------------------------------------------------------------
# DP attention: SGLang's variables
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("ranks", "name", "value", "refusal"), DP_ENV_REFUSALS)
def test_refused_variables_of_sglang_that_depend_on_the_number_of_ranks(ranks, name, value, refusal):
    checks: list = []

    with pytest.raises(launcher._Failed) as raised:
        launcher._check_dp_environment({name: value}, {}, ranks, checks)

    assert (raised.value.reason, raised.value.detail) == ("undeclared_engine_environment", refusal)
    assert checks == [
        {"rule": f"environment.{name}", "verdict": "fail", "requested": None, "resolved": value, "detail": refusal}
    ]
    # The check before resolution holds the same rule by the same number of ranks, the one of the request.
    with pytest.raises(launcher._Failed) as raised:
        launcher._check_sglang_environment({name: value}, {}, ranks, [])
    assert (raised.value.reason, raised.value.detail) == ("undeclared_engine_environment", refusal)


@pytest.mark.parametrize(("ranks", "name", "value"), DP_ENV_ACCEPTED)
def test_accepted_variables_of_sglang_that_depend_on_the_number_of_ranks(ranks, name, value):
    checks: list = []

    launcher._check_dp_environment({name: value}, {}, ranks, checks)
    launcher._check_dp_environment({}, {}, ranks, checks)

    assert checks == [{"rule": f"environment.{name}", "verdict": "pass", "requested": None, "resolved": value}]


def test_a_blocker_that_several_ranks_declare_and_the_pod_has_on_passes_with_both_values_in_its_row():
    checks: list = []

    launcher._check_dp_environment({BLOCKER_ENV: "true"}, {BLOCKER_ENV: "1"}, 2, checks)

    assert checks == [{"rule": f"environment.{BLOCKER_ENV}", "verdict": "pass", "requested": "1", "resolved": "true"}]


@pytest.mark.parametrize(("ranks", "name", "value", "refusal"), [row for row in DP_ENV_REFUSALS if row[0] == 2])
def test_a_variable_refused_under_dp_attention_ends_the_launch_before_the_engine_is_built(
    tmp_path, monkeypatch, ranks, name, value, refusal
):
    launch = _launch_dep(tmp_path, monkeypatch, "decode", dp_size=ranks, env={name: value})

    # The variable is held by the number of ranks the request names, before SGLang resolves its arguments. Both
    # ranks of the request get their failed file, with the row of the variable.
    on_disk = _assert_failed_before_the_grid(launch, 64, f"undeclared_engine_environment: {refusal}", dp_size=ranks)
    assert _rows(on_disk, f"environment.{name}") == [
        {"rule": f"environment.{name}", "verdict": "fail", "requested": None, "resolved": value, "detail": refusal}
    ]
    assert on_disk["environment"]["engine"] == {name: {"value": value}}
    assert launch.world.events[-3:] == ["parse_server_args", "write", "sleep"]
    # The declared blocker is set only for a run that goes on to build its engine.
    assert BLOCKER_ENV not in os.environ


def test_a_blocker_the_pod_has_on_for_one_rank_ends_the_launch_before_the_engine_is_built(tmp_path, monkeypatch):
    launch = _launch(tmp_path, monkeypatch, "decode", env={BLOCKER_ENV: "1"})

    on_disk = _assert_failed_before_the_grid(launch, 64, f"undeclared_engine_environment: {_BLOCKER}")
    assert _rows(on_disk, f"environment.{BLOCKER_ENV}") == [
        {
            "rule": f"environment.{BLOCKER_ENV}",
            "verdict": "fail",
            "requested": None,
            "resolved": "1",
            "detail": _BLOCKER,
        }
    ]
    assert launch.world.events[-3:] == ["parse_server_args", "write", "sleep"]


# ---------------------------------------------------------------------------------------------------------------
# DP attention: the blocker, a rank that idles, and the names of the result files
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("broadcast", [False, True])
def test_the_blocker_is_switched_on_in_the_mapping_it_is_given_and_recorded(broadcast):
    fields = {**FAKE_RESOLVED_ARGUMENTS, "enable_dp_attention_local_control_broadcast": broadcast}
    environ = {BLOCKER_ENV: "0", "FAKE_OTHER": "kept"}
    native: dict = {"attn_dp_size": 2}

    # The value is the one the request declares, whatever the variable held.
    launcher._switch_on_input_blocker(_FakeView(fields), environ, {BLOCKER_ENV: "1"}, native)

    assert environ == {BLOCKER_ENV: "1", "FAKE_OTHER": "kept"}
    assert native == {
        "attn_dp_size": 2,
        DP_NATIVE_KEY: {**DP_ATTENTION_FACTS, "local_control_broadcast": broadcast},
    }
    assert type(native[DP_NATIVE_KEY]["local_control_broadcast"]) is bool


def _launch_with_a_miss_on_rank_1_above_the_chunk_budget(tmp_path: Path, monkeypatch) -> tuple:
    """A DEP launch in which rank 1 alone drops its cache just before the run of a large decode point.

    The point is the decode point with the most tokens to compute once its cache is gone, more than one
    extend batch of a rank holds. The FAKE engine runs a decode step beside an extend batch as an extend
    batch. Returns the launch, the point and the call of its first run.
    """
    victim = max(_planned("decode").points, key=lambda point: point.batch_size * point.cached_tokens)
    assert victim.batch_size * (victim.cached_tokens - grid.DECODE_PROMPT_LEAD) > _fake_limits(1).chunked_prefill_size

    def prepare(world, _pod_dir):
        world.call_faults[(victim.benchmark_id, "run", 0)] = "evict@1"

    launch = _launch_dep(tmp_path, monkeypatch, "decode", prepare=prepare, collected=True)
    (run,) = [call for call in launch.world.calls if call.key == (victim.benchmark_id, "run", 0)]
    return launch, victim, run


def test_a_rank_that_idles_while_another_one_works_writes_idle_lines_the_run_does_not_trip_over(tmp_path, monkeypatch):
    launch, victim, run = _launch_with_a_miss_on_rank_1_above_the_chunk_budget(tmp_path, monkeypatch)

    # Rank 1 computed its whole prompts again, in more extend batches than the chunk budget lets rank 0 need,
    # and rank 0 had nothing left to run while rank 1 still worked.
    assert len(run.rank_modes[1]) > len(run.rank_modes[0]) == 7
    first, second = (lines[1:] for lines in _rank_logs(launch))
    idle = [line for line in first if line["mode"] == "IDLE"]
    assert len(idle) == len(run.rank_modes[1]) - len(run.rank_modes[0]) and not [
        line for line in second if line["mode"] == "IDLE"
    ]
    # The real recorder wrote each idle batch as a line without a request and without a fault: rank 0 ran
    # nothing in that step and rank 1 did.
    for line in idle:
        assert (line["rids"], line["extend_num_tokens"], line["prefix_lens"], line["extend_lens"]) == (
            [],
            None,
            None,
            None,
        )
        assert line["global_num_tokens"][0] == 0 < line["global_num_tokens"][1]
    # The driver read past the idle lines, saw the missed cache in the answers of rank 1 and staged the point
    # again on both ranks. The run is complete in the pod, and the result names the point it staged twice.
    on_disk = _assert_ranks_complete(launch)
    assert _native(on_disk[0])["restaged_points"] == [victim.benchmark_id]
    # The host takes the files of that run as the files of the cell.
    _assert_ranks_accepted(launch)


# The names the artifact module is asked to derive rank files from: the one AISim renders and the default.
OUTPUT_NAMES = ["benchmark.json", "benchmark_results.json"]


@pytest.mark.parametrize("name", OUTPUT_NAMES)
def test_the_name_of_a_rank_file_is_read_off_the_artifact_module(tmp_path, name):
    output = str(tmp_path / name)
    head, tail = core_driver.rank_file_frame(output)
    rank_0, merged = core_driver.result_paths(output)
    assert (rank_0, merged) == (output, core_artifact.merged_output_path(output))
    for rank in (1, 2, 9, 10, 11, 123, 4096):
        # The file the writer would write for this rank is one the launcher takes for a rank file.
        written = core_artifact.rank_output_path(output, rank)
        assert Path(written).name == f"{head}{rank}{tail}"
        assert core_driver.is_rank_file_name(Path(written).name, head, tail)
        assert core_driver.is_result_file(output, written)
    # The file of rank 0 and the merged file are result files and have no name of a rank above 0.
    for own in (rank_0, merged):
        assert core_driver.is_result_file(output, own) and not core_driver.is_rank_file_name(Path(own).name, head, tail)
    # A name with nothing, or with more than digits, in the place of the rank is none. The last one is a digit
    # of another script, which is no digit of a rank.
    for middle in ("", "0", "01", "007", "1x", chr(0x661)):
        assert chr(0x661).isdigit() and not core_driver.is_rank_file_name(f"{head}{middle}{tail}", head, tail), middle
    assert not core_driver.is_rank_file_name(f"x{head}1{tail}", head, tail)
    assert not core_driver.is_rank_file_name(f"{head}1{tail}x", head, tail)
    # The same name in another directory is another file.
    assert not core_driver.is_result_file(output, str(tmp_path / "other" / f"{head}1{tail}"))
    assert not core_driver.is_result_file(output, str(tmp_path / "other" / name))


# ---------------------------------------------------------------------------------------------------------------
# The two lines about a prefill grid the KV pool cut
# ---------------------------------------------------------------------------------------------------------------

# The second line: where a pool comes from. The same in every case.
POOL_LEVER_LINE = (
    "[sglbench] a larger pool needs a larger memory share (SGLang's --mem-fraction-static, which a plan of AISim's "
    "collector gives as --fpm-gpu-memory-utilization), or a larger --max-total-tokens where the command gives one"
)
# For the FAKE limits at page 1 and the default caps of a request, typed here on their own. The 34 pairs are
# batch 1, 2 and 4 for each n of 1, 2, 4, 5, 8, 9, 16 and 17, batch 1, 2 and 3 for 32, batch 1 and 2 for 33,
# batch 1 for 64, 65 and 96, and batch 2 and 4 for n = 3, where two requests cross the graph size 4 and four
# requests the size 8. The pool of 1,184 tokens ends the cached prefix of the 9 pairs at batch 4 and of the
# pair of n = 32 at batch 3, and the longest batch of four, 4 * (425 + 2) = 1,708 tokens, must stay below the
# pool.
POOL_CUT_LINES = [
    "[sglbench] the KV pool of one rank, 1184 tokens, cuts the prefill grid: of the 34 pairs of new tokens and "
    "batch size planned without the pool limit, pairs left out: 0, pairs that end at a shorter cached prefix: 10; "
    "a pool of 1709 tokens holds the whole grid",
    POOL_LEVER_LINE,
]
# A pool of 434 tokens at page 1, the FAKE input limit of 428 and 6: a pool that is not above the model's
# context. It keeps every pair and shortens the 11 at batch 2 (every n up to 33), the 9 at batch 4 and the one at
# batch 3. The limits do not say whether the pool is below the context or equal to it, so the line says "if".
POOL_CUT_LINES_NOT_ABOVE_THE_CONTEXT = [
    "[sglbench] the KV pool of one rank, 434 tokens, cuts the prefill grid: of the 34 pairs of new tokens and "
    "batch size planned without the pool limit, pairs left out: 0, pairs that end at a shorter cached prefix: 21; "
    "with the present input limit a pool of 1709 tokens holds the whole grid; the pool is not above the model's "
    "context: if it is below the context, SGLang took the input limit from the pool, and a larger pool raises "
    "the input limit too, which can lengthen the grid",
    POOL_LEVER_LINE,
]
# The same pool with batch 1 alone: it ends no axis itself; the grid can still be shorter, through the input
# limit.
POOL_LINES_OF_THE_INPUT_LIMIT_ALONE = [
    "[sglbench] the KV pool of one rank, 434 tokens, cuts nothing from the prefill grid of the present input "
    "limit; the pool is not above the model's context: if it is below the context, SGLang took the input limit "
    "from the pool, and a larger pool raises the input limit, which can lengthen the grid",
    POOL_LEVER_LINE,
]
# A request without caps: the defaults of the contract, which plan batch 1, 2 and 4 for prefill, or 3 where
# four requests no longer fit a step. They are the defaults of the grid module's caps.
DEFAULT_CAPS = {"caps": grid.SampleCaps(), "write_caps": False}
# The caps of a small run with batch 1 alone.
ONE_BATCH_CAPS = {"caps": dataclasses.replace(SMALL_CAPS, prefix_max_batch_size_samples=1)}
POOL_CUT_KIND = "kv_pool_cut"


def _pool_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if "KV pool" in line or "memory share" in line]


def _assert_pool_lines_said_twice(lines: list[str], pool_lines: list[str], outcome_lines: int) -> None:
    """The lines stand once where the grid is planned and once directly before the outcome, and nowhere else."""
    assert _pool_lines(lines) == [*pool_lines, *pool_lines]
    first = lines.index(pool_lines[0])
    # The grid is planned after the engine is built and, in a text run, after the text pool is made.
    assert lines[first - 1].startswith(("[sglbench] the engine is built", "[sglbench] the text pool holds "))
    assert lines[first + 1] == pool_lines[1]
    end = len(lines) - outcome_lines
    assert lines[end - len(pool_lines) : end] == pool_lines


def test_the_adapter_holds_the_rows_of_a_result_to_the_rules_of_the_artifact_module():
    adapter = launcher.SglangAdapter()
    points = _decode_points()
    rows = [_measurement(point, 1) for point in points]
    failure = {"point": points[2], "reason": "engine_call_failed", "detail": None, "engine_message": None}

    # The rows of a run in the order of their ids, and the point after them as the one the run failed on.
    assert adapter.check_rows(rows, 1, None) is None
    assert adapter.check_rows(rows[:2], 1, failure) is None
    # A row out of that order, a row without the record of a rank, and a failed point that is not the next one.
    with pytest.raises(ValueError, match=r"^measurements\[0\]: benchmark_id is 2, expected 1$"):
        adapter.check_rows(rows[1:], 1, None)
    with pytest.raises(ValueError, match=r"^measurements\[0\]: rank_fpms has ranks \[0\], expected \[0, 1\]$"):
        adapter.check_rows(rows, 2, None)
    with pytest.raises(ValueError, match="^the failed point has benchmark_id=3, but 1 points completed before it$"):
        adapter.check_rows(rows[:1], 1, failure)


def test_a_request_without_caps_plans_with_the_defaults_of_the_grid_module(tmp_path, monkeypatch):
    launch = _launch(tmp_path, monkeypatch, "prefill", **DEFAULT_CAPS)

    on_disk = _assert_accepted(launch)
    assert "points" not in launch.request["workload"]
    assert on_disk["grid"]["inputs"]["caps"] == _request_caps(grid.SampleCaps())


# The three texts of the first line: (the pool of the FAKE engine in tokens, None for the one of the FAKE limits;
# the caps of the launch; the two lines).
@pytest.mark.parametrize(
    ("pool", "caps", "pool_lines"),
    [
        (None, DEFAULT_CAPS, POOL_CUT_LINES),
        (434, DEFAULT_CAPS, POOL_CUT_LINES_NOT_ABOVE_THE_CONTEXT),
        (434, ONE_BATCH_CAPS, POOL_LINES_OF_THE_INPUT_LIMIT_ALONE),
    ],
    ids=["the pool cuts the grid", "the pool is not above the context", "only the input limit comes from the pool"],
)
def test_a_prefill_grid_the_kv_pool_cut_is_said_when_it_is_planned_and_before_the_outcome(
    tmp_path, monkeypatch, capsys, pool, caps, pool_lines
):
    def prepare(world, _pod_dir):
        if pool is not None:
            world.limits = dataclasses.replace(world.limits, max_total_num_tokens=pool)

    launch = _launch(tmp_path, monkeypatch, "prefill", prepare=prepare, **caps)

    assert launch.code == 0
    lines = _stderr_lines(capsys)
    _assert_pool_lines_said_twice(lines, pool_lines, 1)
    assert lines[-1] == f"[sglbench] complete: wrote {launch.rank_path}, {launch.merged_path}"
    # The result holds the lines once, as one entry of its diagnostics, and as the launcher worded them.
    for name in launch.result_files():
        diagnostics = json.loads((launch.pod / name).read_text(encoding="utf-8"))["diagnostics"]
        assert [entry for entry in diagnostics if entry["kind"] == POOL_CUT_KIND] == [
            {"kind": POOL_CUT_KIND, "lines": [line.removeprefix("[sglbench] ") for line in pool_lines]}
        ]


def test_a_fault_in_the_pool_note_changes_neither_the_outcome_nor_the_exit_code(tmp_path, monkeypatch, capsys):
    def broken(_run):
        raise RuntimeError("FAKE fault")

    monkeypatch.setattr(driver.BenchmarkRun, "prefill_pool_cut", broken)
    launch = _launch(tmp_path, monkeypatch, "prefill", **DEFAULT_CAPS)

    assert launch.code == 0
    on_disk = _assert_accepted(launch)
    note = "[sglbench] what the KV pool takes from the prefill grid could not be worked out: RuntimeError: FAKE fault"
    lines = _stderr_lines(capsys)
    assert [line for line in lines if "KV pool" in line] == [note, note]
    assert lines[-2:] == [note, f"[sglbench] complete: wrote {launch.rank_path}, {launch.merged_path}"]
    # A note that could not be worked out is no entry of the result.
    assert [entry for entry in on_disk["diagnostics"] if entry["kind"] == POOL_CUT_KIND] == []


# ---------------------------------------------------------------------------------------------------------------
# A request that asks for a power window
# ---------------------------------------------------------------------------------------------------------------

POWER_MANIFEST = json.dumps(
    {
        "schema_version": 3,
        "prefill": [{"batch_size": 2, "total_prefill_tokens": 64, "total_kv_read_tokens": 0}],
        "decode": [],
    }
)
POWER_REQUEST = {"measurement.power_window_seconds": 2.0, "engine.graphs.policy": "disabled"}


def test_a_request_with_a_power_window_switches_the_recorder_to_its_power_mode(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        # The FAKE engine of a run without graphs captured none.
        world.limits = dataclasses.replace(world.limits, decode_graph_sizes=(), prefill_graph_sizes=())

    launch = _launch(
        tmp_path, monkeypatch, "prefill", tp_size=2, manifest=POWER_MANIFEST, request=POWER_REQUEST, prepare=prepare
    )

    # The recorder of every scheduler process reads the variable when it starts, and writes the format of a
    # run with a power window. No energy counter can be read here, so the window of the point is unavailable.
    assert os.environ[recorder.ENV_POWER] == "1"
    on_disk = _assert_accepted(launch)
    assert on_disk["request"]["measurement"]["power_window_seconds"] == 2.0
    assert on_disk["engine"]["native"]["recorder_format"] == driver.POWER_RECORD_FORMAT
    assert [row["fpms"][0]["power"]["status"] for row in on_disk["results"]] == ["unavailable"]


def test_a_power_window_is_refused_for_a_model_whose_expert_layers_only_the_pod_finds(tmp_path, monkeypatch):
    def prepare(world, _pod_dir):
        world.limits = dataclasses.replace(world.limits, decode_graph_sizes=(), prefill_graph_sizes=())
        world.experts = {"num_experts": 8}

    # The request takes the model for a dense one, so the capability table had nothing to refuse in it.
    fields = {**POWER_REQUEST, "target.model.has_expert_layers": False, "target.layout.moe_tp": 1}
    launch = _launch_text(
        tmp_path, monkeypatch, "prefill", word=None, tp_size=2, manifest=POWER_MANIFEST, request=fields, prepare=prepare
    )

    refusal = (
        "SGLang FPM power requires v0.5.23 and dense TP2/DP1: target.model.has_expert_layers = true is outside "
        "what the power window was measured for; leave --fpm-measure-power out to collect the cell without power "
        "(the pod found num_experts=8 in the model config)"
    )
    on_disk = _assert_failed_before_the_grid(launch, 64, f"rejected: {refusal}")
    (row,) = _rows(on_disk, "model.has_expert_layers")
    assert (row["verdict"], row["requested"], row["resolved"]) == ("adjusted", False, True)


def test_a_request_without_a_power_window_clears_an_inherited_power_mode(tmp_path, monkeypatch):
    launch = _launch(tmp_path, monkeypatch, env={recorder.ENV_POWER: "1"})

    assert launch.code == 0
    assert recorder.ENV_POWER not in os.environ
    on_disk = _assert_accepted(launch)
    assert on_disk["engine"]["native"]["recorder_format"] == driver.RECORD_FORMAT
    assert not [row for row in on_disk["results"] if "power" in row["fpms"][0]]
