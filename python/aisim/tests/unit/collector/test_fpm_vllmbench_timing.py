# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# The fake records, details, stats object, config, worker timer and engine loop follow vLLM v0.35.0.
# See THIRD_PARTY_NOTICES.md.
# Source: https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914

"""CPU-only checks of ``runtime/vllmbench_timing.py``. No vLLM, no torch, no GPU and no engine are involved.

Everything that stands in for vLLM is FAKE and is named so:

- ``FakeDetails``, ``FakeWorkload``, ``FakeRecord`` and ``FakeStats`` carry the fields of vLLM's
  ``IterationDetails`` (``v1/core/sched/output.py``), ``ScheduledWorkload`` (``v1/metrics/iteration_workload.py``),
  ``SchedulerIterationDetails`` and ``SchedulerStats`` (``v1/metrics/stats.py``) that the module reads.
- ``FakeVllmConfig`` has the attributes that ``VllmConfig.gpu_iteration_timing`` (``config/vllm.py``) reads, and the
  property with the same seven conditions.
- ``FakeWorkerTimer`` and ``FakeWorker`` follow ``IterationTimer`` and the three decorated worker calls of
  ``v1/worker/iteration_timing.py``: an iteration gets its index when it finishes, a dropped record keeps its
  index, and records leave oldest first, with the first reply built after their end event completed: the reply of
  the call that finished the iteration, or of a later call. When an end event completes is FAKE: the test says how
  many of the newest iterations the GPU still works on.
- ``FakeEngine`` follows ``EngineCore.step_with_batch_queue`` and the pass of ``DPEngineCoreProc`` around it
  (``v1/engine/core.py``): a reply is handed back in the order the steps were scheduled, at most ``queue_size``
  steps are in flight, and a pass that executed nothing runs a dummy batch whose records are set on the object
  ``make_stats()`` just returned. It is test code, not vLLM.
- ``WiredScheduler`` is test code that calls the tracker at the four places the module docstring names.
- Every time value is FAKE. Elapsed times are typed-in or counted numbers and the clock of a flush budget is a
  number the test moves. Nothing was measured.

What the tests cannot show is that a running engine behaves as the fakes do.
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import importlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
import types
from pathlib import Path

import pytest

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# The pod holds the runtime files flat in one directory and imports them by their plain names. The directory
# goes to the END of the path so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_timing as timing

pytestmark = pytest.mark.unit

MODULE_PATH = RUNTIME / "vllmbench_timing.py"

# FAKE version texts of a vLLM that can time iterations and of one that cannot.
NEW_VLLM = "0.35.0"
OLD_VLLM = "0.34.0"


@pytest.fixture(autouse=True)
def _no_multiprocessing_override(monkeypatch):
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)


# ---------------------------------------------------------------------------------------------------------------
# FAKE vLLM objects
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FakeWorkload:
    sum_prefill_kv_tokens: int = 0
    var_prefill_length: float = 0.0
    sum_decode_kv_tokens: int = 0
    var_decode_kv_tokens: float = 0.0


@dataclasses.dataclass
class FakeDetails:
    num_prefill_requests: int = 0
    num_prefill_tokens: int = 0
    num_decode_requests: int = 0
    num_decode_tokens: int = 0
    num_encoder_inputs: int = 0
    num_encoder_output_tokens: int = 0
    scheduled_workload: object = None

    # vLLM's details have these four names as aliases; a record has them as fields.
    @property
    def num_ctx_requests(self) -> int:
        return self.num_prefill_requests

    @property
    def num_ctx_tokens(self) -> int:
        return self.num_prefill_tokens

    @property
    def num_generation_requests(self) -> int:
        return self.num_decode_requests

    @property
    def num_generation_tokens(self) -> int:
        return self.num_decode_tokens


@dataclasses.dataclass
class FakeRecord:
    iteration_index: object
    num_ctx_requests: int = 0
    num_ctx_tokens: int = 0
    num_generation_requests: int = 0
    num_generation_tokens: int = 0
    elapsed_ms: object = None
    num_encoder_inputs: int = 0
    num_encoder_output_tokens: int = 0
    is_dummy: bool = False
    scheduled_workload: object = None


@dataclasses.dataclass
class FakeStats:
    iteration_records: list = dataclasses.field(default_factory=list)


def make_details(step: int) -> FakeDetails:
    """FAKE details of a decode step of four requests whose context grows from step to step."""
    workload = FakeWorkload(sum_decode_kv_tokens=4 * (100 + step), var_decode_kv_tokens=2.5)
    return FakeDetails(num_decode_requests=4, num_decode_tokens=4, scheduled_workload=workload)


def make_record(index, details: FakeDetails, elapsed_ms=12.5, **changes) -> FakeRecord:
    """The record a worker returns for a step: an echo of the details, with a copy of the workload."""
    workload = details.scheduled_workload
    record = FakeRecord(
        iteration_index=index,
        num_ctx_requests=details.num_prefill_requests,
        num_ctx_tokens=details.num_prefill_tokens,
        num_generation_requests=details.num_decode_requests,
        num_generation_tokens=details.num_decode_tokens,
        elapsed_ms=elapsed_ms,
        num_encoder_inputs=details.num_encoder_inputs,
        num_encoder_output_tokens=details.num_encoder_output_tokens,
        scheduled_workload=dataclasses.replace(workload) if isinstance(workload, FakeWorkload) else workload,
    )
    return dataclasses.replace(record, **changes)


def dummy_record(index: int, elapsed_ms=0.75) -> FakeRecord:
    return FakeRecord(iteration_index=index, elapsed_ms=elapsed_ms, is_dummy=True)


def decision_for(requested: str = "auto") -> timing.TimingDecision:
    return timing.decide_timing_source(requested, NEW_VLLM, gpu_iteration_timing=True, collect_stats=True)


# ---------------------------------------------------------------------------------------------------------------
# Version
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "release", "supported"),
    [
        ("0.35.0", (0, 35, 0), True),
        ("v0.35.0", (0, 35, 0), True),
        (" 0.35.0\n", (0, 35, 0), True),
        ("0.35.0+cu130", (0, 35, 0), True),
        ("0.35.0.post1", (0, 35, 0), True),
        ("0.35.0.1", (0, 35, 0, 1), True),
        ("0.35.1", (0, 35, 1), True),
        ("0.35.1.dev7+g1a2b3c4", (0, 35, 1), True),
        ("0.36.0rc1", (0, 36, 0), True),
        ("0.36", (0, 36, 0), True),
        ("1", (1, 0, 0), True),
        ("1.0.0", (1, 0, 0), True),
        # A pre-release or a development build of 0.35.0 itself comes before 0.35.0.
        ("0.35.0rc1", (0, 35, 0), False),
        ("0.35.0RC2", (0, 35, 0), False),
        ("0.35.0a1", (0, 35, 0), False),
        ("0.35.0-beta.2", (0, 35, 0), False),
        ("0.35.0.dev12+g4cc0dd4cb", (0, 35, 0), False),
        ("0.35.0rc1.post2", (0, 35, 0), False),
        ("0.34.1", (0, 34, 1), False),
        ("0.34.1.dev300+gb24eda7", (0, 34, 1), False),
        ("0.34.0", (0, 34, 0), False),
        ("0.9.2", (0, 9, 2), False),
        ("0.34", (0, 34, 0), False),
    ],
)
def test_a_version_text_gives_its_release_numbers_and_whether_the_worker_can_time(text, release, supported):
    assert timing.parse_version(text) == release
    assert timing.supports_gpu_timing(text) is supported


@pytest.mark.parametrize("text", ["", "nightly", "0.35.0foo", "0.35.0+", "0.35.0+cu 130", ".35", None, 35, 0.35])
def test_a_text_that_is_no_version_is_not_parsed_and_supports_nothing(text):
    assert timing.parse_version(text) is None
    assert timing.supports_gpu_timing(text) is False


def test_the_minimum_version_is_the_one_the_reason_text_names():
    assert timing.MIN_GPU_TIMING_VERSION == (0, 35, 0)
    assert timing.REASON_VERSION_BELOW == "vllm_version_below_0.35.0"


# ---------------------------------------------------------------------------------------------------------------
# The timing-source decision
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("requested", "version", "gate", "stats", "detail", "enabled", "reason"),
    [
        # host: the flag decides, whatever the engine could do.
        ("host", NEW_VLLM, True, True, None, False, "disabled_by_flag"),
        ("host", OLD_VLLM, None, None, None, False, "disabled_by_flag"),
        ("host", "nightly", False, False, "device_type", False, "disabled_by_flag"),
        # The version comes next, for auto and for cuda-event alike.
        ("auto", OLD_VLLM, None, None, None, False, "vllm_version_below_0.35.0"),
        ("auto", OLD_VLLM, True, True, None, False, "vllm_version_below_0.35.0"),
        ("cuda-event", OLD_VLLM, None, None, None, False, "vllm_version_below_0.35.0"),
        ("auto", "0.35.0rc1", True, True, None, False, "vllm_version_below_0.35.0"),
        ("auto", "nightly", True, True, None, False, "vllm_version_unparsed"),
        ("cuda-event", None, None, None, None, False, "vllm_version_unparsed"),
        # Before a config exists the two facts are unknown and do not stand in the way.
        ("auto", NEW_VLLM, None, None, None, True, None),
        ("cuda-event", NEW_VLLM, None, None, None, True, None),
        ("auto", "0.35.1.dev7+g1a2b3c4", None, None, None, True, None),
        # With a config: the gate, then stats collection.
        ("auto", NEW_VLLM, True, True, None, True, None),
        ("cuda-event", NEW_VLLM, True, True, None, True, None),
        ("auto", NEW_VLLM, True, None, None, True, None),
        ("auto", NEW_VLLM, False, True, "api_process_count", False, "gate:api_process_count"),
        ("cuda-event", NEW_VLLM, False, True, "device_type", False, "gate:device_type"),
        ("auto", NEW_VLLM, False, True, None, False, "gate:gpu_iteration_timing"),
        ("auto", NEW_VLLM, False, None, "runner_type", False, "gate:runner_type"),
        ("auto", NEW_VLLM, True, False, None, False, "gate:collect_stats"),
        ("cuda-event", NEW_VLLM, None, False, None, False, "gate:collect_stats"),
        ("auto", NEW_VLLM, False, False, "device_type", False, "gate:device_type"),
    ],
)
def test_the_decision_table(requested, version, gate, stats, detail, enabled, reason):
    decision = timing.decide_timing_source(
        requested, version, gpu_iteration_timing=gate, collect_stats=stats, gate_detail=detail
    )

    assert decision == timing.TimingDecision(requested=requested, enabled=enabled, reason=reason)
    assert decision.status == ("available" if enabled else "unavailable")
    # Only a run that asked for cuda-event fails when GPU timing is not there.
    expected_failure = f"gpu_timing_unavailable:{reason}" if requested == "cuda-event" and not enabled else None
    assert timing.timing_failure(decision) == expected_failure


def test_the_three_sources_are_the_values_of_the_flag_and_auto_is_the_default():
    assert timing.TIMING_SOURCES == ("auto", "cuda-event", "host")
    assert timing.normalize_timing_source(None) == "auto"
    assert timing.normalize_timing_source("") == "auto"
    assert timing.normalize_timing_source("  ") == "auto"
    assert timing.normalize_timing_source(" CUDA-Event ") == "cuda-event"
    assert timing.decide_timing_source(" HOST", NEW_VLLM).requested == "host"


@pytest.mark.parametrize("value", ["gpu", "cuda_event", "cuda", "wall", 3, True, ["auto"]])
def test_another_source_than_the_three_is_refused(value):
    with pytest.raises(ValueError, match="timing source must be one of auto, cuda-event, host"):
        timing.normalize_timing_source(value)
    with pytest.raises(ValueError, match="timing source must be one of auto, cuda-event, host"):
        timing.decide_timing_source(value, NEW_VLLM)


def test_a_tracker_that_became_invalid_fails_only_a_run_that_requires_gpu_timing():
    reason = "iteration_index_gap:expected=1,got=2"

    assert timing.timing_failure(decision_for("auto"), reason) is None
    assert timing.timing_failure(decision_for("cuda-event"), reason) == f"gpu_timing_invalid:{reason}"
    assert timing.timing_failure(decision_for("cuda-event"), None) is None
    assert timing.timing_failure(timing.decide_timing_source("host", NEW_VLLM), reason) is None
    # A decision that never enabled GPU timing fails with its own reason, whatever a tracker says.
    unavailable = timing.decide_timing_source("cuda-event", OLD_VLLM)
    assert timing.timing_failure(unavailable, reason) == "gpu_timing_unavailable:vllm_version_below_0.35.0"


@pytest.mark.parametrize("requested", ["auto", "cuda-event"])
def test_a_run_that_gives_gpu_timing_up_before_its_first_step_is_one_that_never_timed_on_the_gpu(requested):
    """An attention-DP rank whose group holds a rank without GPU timing: the same request, not enabled, and the
    reason it was given. Nothing of an invalid run is left in it."""
    enabled = decision_for(requested)
    reason = "rank 1: gpu_timing_unavailable"

    given_up = timing.give_up_gpu_timing(enabled, reason)

    assert given_up == timing.TimingDecision(requested=requested, enabled=False, reason=reason)
    assert given_up.status == "unavailable"
    # The decision it was made from is not changed.
    assert enabled == timing.TimingDecision(requested=requested, enabled=True, reason=None)
    # The result file says what the file of a run without GPU timing says, whatever a tracker said before.
    for invalid_reason in (None, "ignored"):
        block = timing.gpu_timing_block(given_up, invalid_reason=invalid_reason)
        assert block == {"requested": requested, "status": "unavailable", "reason": reason, **CONSTANT_FIELDS}
    # Only a run that requires GPU timing fails, as one whose GPU timing is unavailable.
    failure = f"gpu_timing_unavailable:{reason}" if requested == "cuda-event" else None
    assert timing.timing_failure(given_up) == failure
    assert timing.timing_failure(given_up, "ignored") == failure


class FakeVllmConfig:
    """FAKE of ``VllmConfig``: what ``gpu_iteration_timing`` reads, and the property with its seven conditions."""

    def __init__(self) -> None:
        self.observability_config = types.SimpleNamespace(enable_logging_iteration_details=True)
        self.parallel_config = types.SimpleNamespace(_api_process_count=1, distributed_executor_backend="mp")
        self.model_config = types.SimpleNamespace(runner_type="generate")
        self.is_mm_encoder_only = False
        self.device_config = types.SimpleNamespace(device_type="cuda")

    @property
    def gpu_iteration_timing(self) -> bool:
        frontend_logs = (
            self.observability_config.enable_logging_iteration_details and self.parallel_config._api_process_count == 1
        )
        worker_returns_records = (
            self.model_config is not None
            and self.model_config.runner_type == "generate"
            and not self.is_mm_encoder_only
            and self.parallel_config.distributed_executor_backend in ("uni", "mp")
            and bool(int(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1")))
        )
        worker_times = self.device_config.device_type == "cuda"
        return bool(frontend_logs and worker_returns_records and worker_times)


# The name of a condition, where the FAKE config holds it, and a value with which it does not hold.
GATE_FAILURES = [
    ("enable_logging_iteration_details", "observability_config", "enable_logging_iteration_details", False),
    ("api_process_count", "parallel_config", "_api_process_count", 2),
    ("runner_type", "model_config", "runner_type", "pooling"),
    ("runner_type", None, "model_config", None),
    ("mm_encoder_only", None, "is_mm_encoder_only", True),
    ("distributed_executor_backend", "parallel_config", "distributed_executor_backend", "ray"),
    ("device_type", "device_config", "device_type", "cpu"),
]


def test_a_config_whose_gate_is_open_has_no_gate_detail():
    config = FakeVllmConfig()

    assert config.gpu_iteration_timing is True
    assert timing.gate_facts(config) == {"gpu_iteration_timing": True, "gate_detail": None}
    assert timing.decide_timing_source("auto", NEW_VLLM, collect_stats=True, **timing.gate_facts(config)).enabled


@pytest.mark.parametrize(("name", "part", "attribute", "value"), GATE_FAILURES)
def test_a_closed_gate_is_named_by_the_condition_that_does_not_hold(name, part, attribute, value):
    config = FakeVllmConfig()
    setattr(config if part is None else getattr(config, part), attribute, value)

    assert config.gpu_iteration_timing is False
    assert timing.gate_facts(config) == {"gpu_iteration_timing": False, "gate_detail": name}
    decision = timing.decide_timing_source("auto", NEW_VLLM, collect_stats=True, **timing.gate_facts(config))
    assert (decision.enabled, decision.reason) == (False, f"gate:{name}")


def test_the_multiprocessing_variable_closes_the_gate(monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    config = FakeVllmConfig()

    assert config.gpu_iteration_timing is False
    assert timing.gate_facts(config) == {"gpu_iteration_timing": False, "gate_detail": "v1_multiprocessing"}


@pytest.mark.parametrize(
    ("name", "part", "attribute", "value"),
    [
        *[row for row in GATE_FAILURES if row[0] != "enable_logging_iteration_details"],
        ("v1_multiprocessing", None, None, None),
    ],
)
def test_a_closed_gate_keeps_its_name_once_the_launcher_has_switched_the_option_off(
    monkeypatch, name, part, attribute, value
):
    """The launcher switches ``enable_logging_iteration_details`` off on a config whose gate another condition
    closed, and the scheduler decides again on that config: the rank file must name the launcher's condition."""
    config = FakeVllmConfig()
    if attribute is None:
        monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    else:
        setattr(config if part is None else getattr(config, part), attribute, value)
    launchers = timing.decide_timing_source("auto", NEW_VLLM, collect_stats=True, **timing.gate_facts(config))

    config.observability_config.enable_logging_iteration_details = False
    schedulers = timing.decide_timing_source("auto", NEW_VLLM, collect_stats=True, **timing.gate_facts(config))

    assert (launchers.enabled, launchers.reason) == (False, f"gate:{name}")
    assert timing.gpu_timing_block(schedulers)["reason"] == launchers.reason


def test_of_two_conditions_that_do_not_hold_the_first_in_vllms_order_is_named():
    config = FakeVllmConfig()
    config.device_config.device_type = "cpu"
    config.parallel_config._api_process_count = 4

    assert timing.gate_facts(config)["gate_detail"] == "api_process_count"


def test_a_closed_gate_that_no_known_condition_explains_and_a_config_without_the_property():
    # A later vLLM could close the gate for a reason this module does not know.
    unexplained = types.SimpleNamespace(**vars(FakeVllmConfig()), gpu_iteration_timing=False)
    assert timing.gate_facts(unexplained) == {"gpu_iteration_timing": False, "gate_detail": "gpu_iteration_timing"}

    # A condition that cannot be read is passed over; the next one that does not hold is named.
    partly = types.SimpleNamespace(gpu_iteration_timing=False, device_config=types.SimpleNamespace(device_type="cpu"))
    assert timing.gate_facts(partly) == {"gpu_iteration_timing": False, "gate_detail": "device_type"}

    missing = types.SimpleNamespace()
    assert timing.gate_facts(missing) == {"gpu_iteration_timing": False, "gate_detail": "gpu_iteration_timing_missing"}
    decision = timing.decide_timing_source("auto", NEW_VLLM, collect_stats=True, **timing.gate_facts(missing))
    assert decision.reason == "gate:gpu_iteration_timing_missing"

    class Raising:
        @property
        def gpu_iteration_timing(self):
            raise RuntimeError("FAKE failure of the property")

    assert timing.gate_facts(Raising())["gate_detail"] == "gpu_iteration_timing_missing"


# ---------------------------------------------------------------------------------------------------------------
# The tracker: delivery
# ---------------------------------------------------------------------------------------------------------------


def test_records_that_ride_their_own_output_pair_in_order():
    tracker = timing.IterationTracker(allow_dummy=False)

    for step in range(5):
        details = make_details(step)
        assert tracker.issue(details) == step
        assert tracker.pending() == 1
        assert not tracker.settled([step])
        assert tracker.elapsed_ms(step) is None
        assert tracker.iteration_index(step) is None
        assert tracker.sample_gpu_timing(step) is None

        assert tracker.complete([make_record(step, details, elapsed_ms=10.0 + step)]) == step

        assert tracker.pending() == 0
        assert tracker.settled(range(step + 1))
        assert tracker.elapsed_ms(step) == 10.0 + step
        # No dummy iterations: the worker's index is the step's ordinal.
        assert tracker.iteration_index(step) == step
        assert tracker.sample_gpu_timing(step) == {"iteration_index": step, "elapsed_ms": 10.0 + step}

    assert tracker.valid
    assert tracker.invalid_reason is None
    assert (tracker.issued_steps, tracker.completed_steps) == (5, 5)
    assert tracker.counters() == {
        "issued_steps": 5,
        "completed_steps": 5,
        "paired_steps": 5,
        "pending_steps": 0,
        "records_seen": 5,
        "dummy_records": 0,
        "duplicate_records": 0,
        "max_delivery_lag_steps": 0,
    }


@pytest.mark.parametrize("lag", [1, 2, 3])
def test_a_record_that_arrives_some_steps_late_is_paired_with_its_own_step(lag):
    tracker = timing.IterationTracker(allow_dummy=False)
    steps = 8
    details = [make_details(step) for step in range(steps + lag)]

    for step in range(steps + lag):
        assert tracker.issue(details[step]) == step
        # The reply of this step carries the record of the step `lag` steps before it.
        timed = step - lag
        records = [make_record(timed, details[timed], elapsed_ms=10.0 + timed)] if timed >= 0 else []
        assert tracker.complete(records) == step

        assert tracker.settled(range(timed + 1))
        assert not tracker.settled([timed + 1])
        assert tracker.elapsed_ms(timed + 1) is None
        assert tracker.pending() == min(step + 1, lag)

    for step in range(steps):
        assert tracker.elapsed_ms(step) == 10.0 + step
        assert tracker.iteration_index(step) == step
    assert tracker.valid
    counters = tracker.counters()
    assert counters["max_delivery_lag_steps"] == lag
    assert (counters["paired_steps"], counters["pending_steps"]) == (steps, lag)


def test_delivery_lags_count_how_late_every_paired_record_arrived():
    tracker = timing.IterationTracker(allow_dummy=True)
    details = [make_details(step) for step in range(5)]
    assert tracker.delivery_lags() == {}

    # Step 0: its record rides its own reply.
    tracker.issue(details[0])
    tracker.complete([make_record(0, details[0])])
    # Steps 1 and 2: both records come with the reply of step 2, one a step late and one on time.
    tracker.issue(details[1])
    tracker.complete([])
    tracker.issue(details[2])
    tracker.complete([make_record(1, details[1]), make_record(2, details[2])])
    # Step 3: its record comes with a dummy batch, on a stats object, before its own reply is handed back.
    tracker.issue(details[3])
    stats = tracker.remember_stats(FakeStats())
    stats.iteration_records = [make_record(3, details[3])]
    tracker.poll()
    tracker.complete([])
    # Step 4: issued, its record never comes.
    tracker.issue(details[4])
    tracker.complete([])

    assert tracker.delivery_lags() == {-1: 1, 0: 2, 1: 1}
    assert sum(tracker.delivery_lags().values()) == tracker.counters()["paired_steps"] == 4
    assert tracker.counters()["max_delivery_lag_steps"] == 1
    # A copy: the caller cannot change the tracker's count.
    tracker.delivery_lags()[0] = 99
    assert tracker.delivery_lags()[0] == 2


def test_several_late_records_in_one_reply_are_paired_oldest_first():
    tracker = timing.IterationTracker(allow_dummy=False)
    details = [make_details(step) for step in range(4)]
    for step in range(3):
        tracker.issue(details[step])
        tracker.complete([])

    tracker.issue(details[3])
    late = [make_record(step, details[step], elapsed_ms=10.0 + step) for step in range(3)]
    assert tracker.complete(late) == 3

    assert [tracker.elapsed_ms(step) for step in range(4)] == [10.0, 11.0, 12.0, None]
    assert tracker.counters()["max_delivery_lag_steps"] == 3
    assert tracker.valid


def test_records_that_come_only_on_stats_objects_are_read_after_vllm_set_them():
    tracker = timing.IterationTracker(allow_dummy=True)
    details = [make_details(step) for step in range(3)]
    for step in range(3):
        tracker.issue(details[step])
        # No reply carries a record.
        tracker.complete([])
    assert tracker.pending() == 3

    # EngineCoreProc.execute_dummy_batch: make_stats() returns the object, and only then are the records set.
    first = FakeStats()
    assert tracker.remember_stats(first) is first
    assert tracker.poll() == 0
    first.iteration_records = [
        make_record(0, details[0], elapsed_ms=10.0),
        make_record(1, details[1], elapsed_ms=11.0),
        dummy_record(2),
    ]
    # A lookup reads no stats object.
    assert not tracker.settled([0])
    assert tracker.poll() == 3
    assert tracker.settled([0, 1])
    assert not tracker.settled([2])
    # The same list is not read again.
    assert tracker.poll() == 0
    assert tracker.counters()["duplicate_records"] == 0

    # The next make_stats() call reads what the engine set on the object before it.
    second = tracker.remember_stats(FakeStats())
    second.iteration_records = [make_record(3, details[2], elapsed_ms=12.0), dummy_record(4)]
    third = tracker.remember_stats(FakeStats())
    assert tracker.settled([0, 1, 2])
    assert third.iteration_records == []

    assert [tracker.elapsed_ms(step) for step in range(3)] == [10.0, 11.0, 12.0]
    assert [tracker.iteration_index(step) for step in range(3)] == [0, 1, 3]
    assert tracker.valid
    assert tracker.counters()["records_seen"] == 5
    assert tracker.counters()["dummy_records"] == 2
    # The outputs of two later steps had been handed back when the record of step 0 arrived.
    assert tracker.counters()["max_delivery_lag_steps"] == 2


def test_issue_and_complete_read_remembered_stats_objects_and_none_is_no_stats_object():
    tracker = timing.IterationTracker(allow_dummy=True)
    details = [make_details(step) for step in range(3)]
    tracker.issue(details[0])
    tracker.complete([])

    # A scheduler that collects no stats returns None from make_stats().
    assert tracker.remember_stats(None) is None

    stats = tracker.remember_stats(FakeStats())
    stats.iteration_records = [make_record(0, details[0], elapsed_ms=10.0)]
    assert tracker.elapsed_ms(0) is None
    assert tracker.issue(details[1]) == 1
    assert tracker.elapsed_ms(0) == 10.0

    stats = tracker.remember_stats(FakeStats())
    stats.iteration_records = [make_record(1, details[1], elapsed_ms=11.0)]
    assert tracker.complete([]) == 1
    assert tracker.elapsed_ms(1) == 11.0


def test_a_record_seen_on_both_paths_is_paired_once():
    tracker = timing.IterationTracker(allow_dummy=False)
    details = [make_details(step) for step in range(2)]
    tracker.issue(details[0])
    tracker.issue(details[1])

    # Scheduler.update_from_output sets the list of the reply on the stats object as well.
    reply = [make_record(0, details[0], elapsed_ms=10.0)]
    stats = tracker.remember_stats(FakeStats())
    stats.iteration_records = reply
    assert tracker.complete(reply) == 0
    assert tracker.elapsed_ms(0) == 10.0
    assert tracker.counters()["records_seen"] == 1
    assert tracker.counters()["duplicate_records"] == 1

    # A later list repeats the record and brings the next one; a stats object brings both once more.
    reply = [make_record(0, details[0], elapsed_ms=10.0), make_record(1, details[1], elapsed_ms=11.0)]
    stats = tracker.remember_stats(FakeStats())
    stats.iteration_records = [dataclasses.replace(record) for record in reply]
    assert tracker.ingest(reply) == 1
    assert tracker.poll() == 0

    assert [tracker.elapsed_ms(step) for step in range(2)] == [10.0, 11.0]
    assert tracker.valid
    counters = tracker.counters()
    assert (counters["records_seen"], counters["paired_steps"], counters["duplicate_records"]) == (2, 2, 4)


def test_a_lower_index_than_the_next_one_is_a_repeat_and_no_violation():
    tracker = timing.IterationTracker(allow_dummy=False)
    details = [make_details(step) for step in range(2)]
    for step in range(2):
        tracker.issue(details[step])
        tracker.complete([make_record(step, details[step])])

    assert tracker.ingest([make_record(0, details[0]), make_record(1, details[1])]) == 0

    assert tracker.valid
    assert tracker.counters()["duplicate_records"] == 2


def test_dummy_records_take_an_index_and_no_step():
    tracker = timing.IterationTracker(allow_dummy=True)
    details = [make_details(step) for step in range(3)]
    for step in range(3):
        tracker.issue(details[step])

    # The worker's order: dummy, dummy, step 0, dummy, step 1, step 2, dummy.
    assert tracker.ingest([dummy_record(0), dummy_record(1)]) == 2
    assert tracker.pending() == 3
    assert tracker.ingest([make_record(2, details[0], elapsed_ms=10.0), dummy_record(3)]) == 2
    # A dummy record needs no elapsed time and echoes nothing.
    late = [
        make_record(4, details[1], elapsed_ms=11.0),
        make_record(5, details[2], elapsed_ms=12.0),
        dummy_record(6, elapsed_ms=None),
    ]
    assert tracker.ingest(late) == 3

    assert tracker.valid
    assert [tracker.elapsed_ms(step) for step in range(3)] == [10.0, 11.0, 12.0]
    # The index is the ordinal plus the dummy iterations before the step.
    assert [tracker.iteration_index(step) for step in range(3)] == [2, 4, 5]
    counters = tracker.counters()
    assert (counters["records_seen"], counters["dummy_records"], counters["paired_steps"]) == (7, 4, 3)


def test_a_dummy_record_where_the_engine_has_no_dummy_iterations_is_a_violation():
    tracker = timing.IterationTracker(allow_dummy=False)
    details = make_details(0)
    tracker.issue(details)

    assert tracker.ingest([dummy_record(0), make_record(1, details)]) == 0

    assert tracker.invalid_reason == "unexpected_dummy_record:index=0"
    assert tracker.elapsed_ms(0) is None


# ---------------------------------------------------------------------------------------------------------------
# The tracker: violations
# ---------------------------------------------------------------------------------------------------------------


def test_a_dropped_record_leaves_a_gap_and_ends_gpu_timing_for_the_run():
    tracker = timing.IterationTracker(allow_dummy=False)
    details = [make_details(step) for step in range(4)]
    for step in range(4):
        tracker.issue(details[step])
    assert tracker.complete([make_record(0, details[0], elapsed_ms=10.0)]) == 0
    assert tracker.elapsed_ms(0) == 10.0
    budget = timing.FlushBudget(tracker, [0, 1, 2])

    # The worker dropped the record of step 1 and kept its index; the next reply carries the record of step 2.
    assert tracker.complete([make_record(2, details[2], elapsed_ms=12.0)]) == 1

    assert tracker.invalid_reason == "iteration_index_gap:expected=1,got=2"
    assert not tracker.valid
    # It takes with it the times that were paired before, every later record and every later lookup.
    assert tracker.elapsed_ms(0) is None
    assert tracker.iteration_index(0) is None
    assert tracker.sample_gpu_timing(0) is None
    assert not tracker.settled([0])
    assert not tracker.settled([])
    assert tracker.pending() == 0
    assert tracker.complete([make_record(3, details[3], elapsed_ms=13.0)]) == 2
    assert tracker.ingest([make_record(1, details[1], elapsed_ms=11.0)]) == 0
    assert tracker.elapsed_ms(3) is None
    # Steps are still numbered, so the scheduler's own bookkeeping goes on.
    assert tracker.issue(make_details(4)) == 4
    assert tracker.complete([]) == 3
    assert tracker.pending() == 0
    assert budget.check() == timing.FLUSH_GIVE_UP
    # The first reason stays.
    tracker.invalidate("a later reason")
    assert tracker.invalid_reason == "iteration_index_gap:expected=1,got=2"

    block = timing.gpu_timing_block(decision_for("auto"), invalid_reason=tracker.invalid_reason)
    assert (block["status"], block["reason"]) == ("invalid", "iteration_index_gap:expected=1,got=2")
    assert timing.timing_failure(decision_for("auto"), tracker.invalid_reason) is None
    assert (
        timing.timing_failure(decision_for("cuda-event"), tracker.invalid_reason)
        == "gpu_timing_invalid:iteration_index_gap:expected=1,got=2"
    )
    counters = tracker.counters()
    assert (counters["issued_steps"], counters["completed_steps"], counters["records_seen"]) == (5, 4, 1)


def test_records_out_of_index_order_are_a_gap():
    tracker = timing.IterationTracker(allow_dummy=False)
    details = [make_details(step) for step in range(3)]
    for step in range(3):
        tracker.issue(details[step])
    tracker.ingest([make_record(0, details[0])])

    assert tracker.ingest([make_record(2, details[2]), make_record(1, details[1])]) == 0

    assert tracker.invalid_reason == "iteration_index_gap:expected=1,got=2"


def test_a_first_record_with_another_index_than_zero_is_a_gap():
    tracker = timing.IterationTracker(allow_dummy=True)
    details = make_details(0)
    tracker.issue(details)

    tracker.ingest([make_record(1, details)])

    assert tracker.invalid_reason == "iteration_index_gap:expected=0,got=1"


@pytest.mark.parametrize(
    ("changes", "difference"),
    [
        ({"num_ctx_requests": 1}, "num_ctx_requests=0!=1"),
        ({"num_ctx_tokens": 7}, "num_ctx_tokens=0!=7"),
        ({"num_generation_requests": 5}, "num_generation_requests=4!=5"),
        ({"num_generation_tokens": 8}, "num_generation_tokens=4!=8"),
        ({"num_encoder_inputs": 1}, "num_encoder_inputs=0!=1"),
        ({"num_encoder_output_tokens": 3}, "num_encoder_output_tokens=0!=3"),
        (
            {"scheduled_workload": FakeWorkload(sum_decode_kv_tokens=404, var_decode_kv_tokens=2.5)},
            "scheduled_workload=(0, 0.0, 400, 2.5)!=(0, 0.0, 404, 2.5)",
        ),
        (
            {"scheduled_workload": FakeWorkload(sum_decode_kv_tokens=400, var_decode_kv_tokens=2.75)},
            "scheduled_workload=(0, 0.0, 400, 2.5)!=(0, 0.0, 400, 2.75)",
        ),
        (
            {"scheduled_workload": FakeWorkload(sum_prefill_kv_tokens=9, sum_decode_kv_tokens=400)},
            "scheduled_workload=(0, 0.0, 400, 2.5)!=(9, 0.0, 400, 0.0)",
        ),
        ({"scheduled_workload": None}, "scheduled_workload=(0, 0.0, 400, 2.5)!=None"),
    ],
)
def test_a_record_that_does_not_echo_the_issued_details_is_a_violation(changes, difference):
    tracker = timing.IterationTracker(allow_dummy=False)
    details = make_details(0)
    tracker.issue(details)

    assert tracker.complete([make_record(0, details, **changes)]) == 0

    assert tracker.invalid_reason == f"echo_mismatch:ordinal=0,index=0,{difference}"
    assert tracker.elapsed_ms(0) is None


def test_a_step_that_was_not_issued_shifts_the_pairing_and_the_echo_catches_it():
    tracker = timing.IterationTracker(allow_dummy=False)
    details = [make_details(step) for step in range(3)]
    # The scheduler issued step 0 and step 2; the worker timed all three.
    tracker.issue(details[0])
    tracker.issue(details[2])

    tracker.ingest([make_record(0, details[0]), make_record(1, details[1]), make_record(2, details[2])])

    assert tracker.invalid_reason == (
        "echo_mismatch:ordinal=1,index=1,scheduled_workload=(0, 0.0, 408, 2.5)!=(0, 0.0, 404, 2.5)"
    )


def test_details_without_a_workload_pair_with_a_record_without_one():
    tracker = timing.IterationTracker(allow_dummy=False)
    details = FakeDetails(num_prefill_requests=2, num_prefill_tokens=300, num_encoder_inputs=1)
    tracker.issue(details)

    tracker.complete([make_record(0, details, elapsed_ms=3)])

    assert tracker.valid
    # A whole number of milliseconds is a time too; it is kept as a float.
    assert tracker.elapsed_ms(0) == 3.0
    assert isinstance(tracker.elapsed_ms(0), float)


def test_details_that_have_only_their_own_names_are_read_by_those():
    @dataclasses.dataclass
    class OwnNames:
        num_prefill_requests: int
        num_prefill_tokens: int
        num_decode_requests: int
        num_decode_tokens: int
        num_encoder_inputs: int = 0
        num_encoder_output_tokens: int = 0
        scheduled_workload: object = None

    tracker = timing.IterationTracker(allow_dummy=False)
    tracker.issue(OwnNames(1, 128, 3, 3))
    tracker.issue(OwnNames(1, 128, 3, 3))

    tracker.ingest([FakeRecord(0, 1, 128, 3, 3, elapsed_ms=4.0)])
    assert tracker.elapsed_ms(0) == 4.0

    tracker.ingest([FakeRecord(1, 1, 128, 3, 2, elapsed_ms=4.0)])
    assert tracker.invalid_reason == "echo_mismatch:ordinal=1,index=1,num_generation_tokens=3!=2"


def test_a_workload_of_another_shape_is_compared_as_it_is():
    tracker = timing.IterationTracker(allow_dummy=False)
    details = FakeDetails(num_decode_requests=1, num_decode_tokens=1, scheduled_workload=("opaque", 3))
    tracker.issue(details)
    tracker.issue(details)

    tracker.ingest([make_record(0, details, elapsed_ms=4.0)])
    assert tracker.elapsed_ms(0) == 4.0

    tracker.ingest([make_record(1, details, scheduled_workload=("opaque", 4))])
    assert tracker.invalid_reason == ("echo_mismatch:ordinal=1,index=1,scheduled_workload=('opaque', 3)!=('opaque', 4)")


@pytest.mark.parametrize("elapsed_ms", [None, 0, 0.0, -1.5, math.nan, math.inf, True, "12.5"])
def test_a_real_record_without_a_usable_elapsed_time_is_a_violation(elapsed_ms):
    tracker = timing.IterationTracker(allow_dummy=False)
    details = make_details(0)
    tracker.issue(details)

    tracker.complete([make_record(0, details, elapsed_ms=elapsed_ms)])

    assert tracker.invalid_reason == f"elapsed_ms_invalid:ordinal=0,index=0,elapsed_ms={elapsed_ms!r}"
    assert tracker.elapsed_ms(0) is None


@pytest.mark.parametrize("index", [None, -1, True, 1.0, "0"])
def test_a_record_without_a_usable_index_is_a_violation(index):
    tracker = timing.IterationTracker(allow_dummy=False)
    details = make_details(0)
    tracker.issue(details)

    tracker.complete([make_record(index, details)])

    assert tracker.invalid_reason == "record_without_iteration_index"


def test_an_object_that_is_no_record_is_a_violation():
    tracker = timing.IterationTracker(allow_dummy=False)
    tracker.issue(make_details(0))

    tracker.ingest([object()])

    assert tracker.invalid_reason == "record_without_iteration_index"


def test_a_real_record_when_no_issued_step_waits_is_a_violation():
    tracker = timing.IterationTracker(allow_dummy=False)

    tracker.ingest([make_record(0, make_details(0))])

    assert tracker.invalid_reason == "record_without_issued_step:index=0"


def test_an_output_without_an_issued_step_is_a_violation():
    tracker = timing.IterationTracker(allow_dummy=False)

    assert tracker.complete([]) == 0

    assert tracker.invalid_reason == "output_without_issued_step"


def test_a_step_without_iteration_details_is_a_violation_and_is_still_numbered():
    tracker = timing.IterationTracker(allow_dummy=False)
    assert tracker.issue(make_details(0)) == 0

    # vLLM leaves a step without details untimed and gives it no index.
    assert tracker.issue(None) == 1

    assert tracker.invalid_reason == "step_without_iteration_details:ordinal=1"
    assert tracker.issue(make_details(2)) == 2
    assert tracker.pending() == 0


def test_steps_that_wait_without_end_make_the_tracker_give_up():
    tracker = timing.IterationTracker(allow_dummy=False, max_pending=3)
    for step in range(3):
        tracker.issue(make_details(step))
    assert tracker.valid
    assert tracker.pending() == 3

    tracker.issue(make_details(3))

    assert tracker.invalid_reason == "pending_steps_exceeded:3"
    assert tracker.pending() == 0


def test_invalidate_keeps_the_first_reason():
    tracker = timing.IterationTracker(allow_dummy=False)
    details = make_details(0)
    tracker.issue(details)
    tracker.complete([make_record(0, details)])

    tracker.invalidate("first")
    tracker.invalidate("second")
    tracker.ingest([make_record(5, details)])

    assert tracker.invalid_reason == "first"
    assert not tracker.valid
    assert tracker.elapsed_ms(0) is None


def test_only_the_last_paired_steps_stay_available_and_older_ones_still_count_as_settled():
    tracker = timing.IterationTracker(allow_dummy=False, keep_last=2)
    for step in range(5):
        details = make_details(step)
        tracker.issue(details)
        tracker.complete([make_record(step, details, elapsed_ms=10.0 + step)])

    assert [tracker.elapsed_ms(step) for step in range(5)] == [None, None, None, 13.0, 14.0]
    assert tracker.settled(range(5))
    assert not tracker.settled([5])
    assert not tracker.settled([-1])


@pytest.mark.parametrize("arguments", [{"keep_last": 0}, {"max_pending": 0}, {"stats_capacity": 0}])
def test_a_tracker_refuses_a_bound_below_one(arguments):
    with pytest.raises(ValueError, match="at least 1"):
        timing.IterationTracker(allow_dummy=False, **arguments)


# ---------------------------------------------------------------------------------------------------------------
# The stats harvest
# ---------------------------------------------------------------------------------------------------------------


def test_the_harvest_holds_a_bounded_number_of_stats_objects():
    harvest = timing.StatsHarvest(capacity=3)
    held = [FakeStats() for _ in range(10)]
    for stats in held:
        harvest.remember(stats)

    assert len(harvest) == 3
    # Only the last three are read.
    for number, stats in enumerate(held):
        stats.iteration_records = [number]
    assert harvest.collect() == [[7], [8], [9]]


def test_the_harvest_returns_a_list_once_and_again_when_vllm_set_another_one():
    harvest = timing.StatsHarvest()
    never_set, set_later = FakeStats(), FakeStats()
    harvest.remember(None)
    harvest.remember(never_set)
    harvest.remember(set_later)
    harvest.remember(object())
    assert len(harvest) == 3
    assert harvest.collect() == []

    set_later.iteration_records = ["a", "b"]
    assert harvest.collect() == [["a", "b"]]
    assert harvest.collect() == []

    set_later.iteration_records = ["c"]
    never_set.iteration_records = ["d"]
    # Oldest object first.
    assert harvest.collect() == [["d"], ["c"]]
    assert harvest.collect() == []


def test_the_harvest_refuses_a_capacity_below_one():
    with pytest.raises(ValueError, match="at least 1"):
        timing.StatsHarvest(capacity=0)


@pytest.mark.parametrize("stats_capacity", [1, 2, 4])
def test_no_record_of_a_stats_object_is_lost_however_few_objects_are_held(stats_capacity):
    tracker = timing.IterationTracker(allow_dummy=True, stats_capacity=stats_capacity)

    # Twenty dummy batches in a row: each make_stats() call reads the object before it.
    for index in range(20):
        stats = tracker.remember_stats(FakeStats())
        stats.iteration_records = [dummy_record(index)]
    tracker.poll()

    assert tracker.valid
    assert tracker.counters()["records_seen"] == 20
    assert tracker.counters()["dummy_records"] == 20


# ---------------------------------------------------------------------------------------------------------------
# The flush budget
# ---------------------------------------------------------------------------------------------------------------


class FakeClock:
    """FAKE clock of a flush budget: a number the test moves."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def issue_and_complete(tracker, step: int, records=()) -> int:
    """One step of test code: issue it and hand its output back with ``records``."""
    ordinal = tracker.issue(make_details(step))
    tracker.complete(list(records))
    return ordinal


def test_the_default_bounds_are_small_and_inside_the_point_deadline():
    # The self-benchmark gives a point 8 seconds.
    assert 0 < timing.DEFAULT_FLUSH_TIME_LIMIT_S < 8.0
    assert 1 <= timing.DEFAULT_MAX_FLUSH_STEPS <= 8
    assert (timing.FLUSH_SETTLED, timing.FLUSH_KEEP_FLUSHING, timing.FLUSH_GIVE_UP) == (
        "settled",
        "keep_flushing",
        "give_up",
    )


def test_a_point_whose_records_are_there_is_settled_at_once():
    tracker = timing.IterationTracker(allow_dummy=False)
    for step in range(2):
        issue_and_complete(tracker, step, [make_record(step, make_details(step))])

    budget = timing.FlushBudget(tracker, [0, 1])

    assert budget.check() == timing.FLUSH_SETTLED
    assert (budget.flush_steps_issued, budget.flush_steps_completed, budget.flush_steps_in_flight) == (0, 0, 0)
    # A point without a recorded step waits for nothing.
    assert timing.FlushBudget(tracker, []).check() == timing.FLUSH_SETTLED


def test_the_budget_keeps_flushing_until_the_record_of_the_recorded_step_arrives():
    tracker = timing.IterationTracker(allow_dummy=False)
    issue_and_complete(tracker, 0)
    budget = timing.FlushBudget(tracker, [0], max_steps=4, clock=FakeClock())
    assert budget.check() == timing.FLUSH_KEEP_FLUSHING

    # The first flush step: its reply carries nothing yet.
    tracker.issue(make_details(1))
    assert (budget.flush_steps_issued, budget.flush_steps_completed, budget.flush_steps_in_flight) == (1, 0, 1)
    tracker.complete([])
    assert (budget.flush_steps_issued, budget.flush_steps_completed, budget.flush_steps_in_flight) == (1, 1, 0)
    assert budget.check() == timing.FLUSH_KEEP_FLUSHING

    # The second one brings the record.
    issue_and_complete(tracker, 2, [make_record(0, make_details(0), elapsed_ms=10.0)])
    assert budget.check() == timing.FLUSH_SETTLED

    assert tracker.valid
    assert tracker.elapsed_ms(0) == 10.0
    assert budget.flush_steps_completed == 2
    # The flush steps wait for their own records; no point asks for them.
    assert tracker.pending() == 2


def test_the_budget_gives_up_after_its_flush_steps_and_names_the_step_that_waits():
    tracker = timing.IterationTracker(allow_dummy=False)
    for step in range(3):
        issue_and_complete(tracker, step, [make_record(0, make_details(0))] if step == 0 else [])
    budget = timing.FlushBudget(tracker, [2, 0, 1], max_steps=2, clock=FakeClock())

    issue_and_complete(tracker, 3)
    assert budget.check() == timing.FLUSH_KEEP_FLUSHING
    issue_and_complete(tracker, 4)
    assert budget.check() == timing.FLUSH_GIVE_UP

    # Step 0 has its record; step 1 is the first that waits.
    assert tracker.invalid_reason == "flush_steps_exhausted:ordinal=1,flush_steps=2"
    assert budget.check() == timing.FLUSH_GIVE_UP
    assert tracker.invalid_reason == "flush_steps_exhausted:ordinal=1,flush_steps=2"
    assert tracker.elapsed_ms(0) is None


def test_a_flush_step_whose_output_is_still_out_does_not_count_against_the_budget():
    tracker = timing.IterationTracker(allow_dummy=False)
    issue_and_complete(tracker, 0)
    budget = timing.FlushBudget(tracker, [0], max_steps=2, clock=FakeClock())

    # With a batch queue the engine schedules the next step before it hands the last output back.
    for step in range(1, 4):
        tracker.issue(make_details(step))
        assert budget.check() == timing.FLUSH_KEEP_FLUSHING
    assert (budget.flush_steps_issued, budget.flush_steps_completed, budget.flush_steps_in_flight) == (3, 0, 3)

    tracker.complete([])
    assert budget.check() == timing.FLUSH_KEEP_FLUSHING
    tracker.complete([])
    assert budget.check() == timing.FLUSH_GIVE_UP
    assert tracker.invalid_reason == "flush_steps_exhausted:ordinal=0,flush_steps=2"
    assert budget.flush_steps_in_flight == 1


def test_the_budget_gives_up_when_its_time_is_over():
    tracker = timing.IterationTracker(allow_dummy=False)
    issue_and_complete(tracker, 0)
    clock = FakeClock(now=100.0)
    budget = timing.FlushBudget(tracker, [0], max_steps=50, time_limit_s=2.0, clock=clock)

    clock.now = 101.9
    assert budget.check() == timing.FLUSH_KEEP_FLUSHING
    clock.now = 102.0
    assert budget.check() == timing.FLUSH_KEEP_FLUSHING
    clock.now = 102.5
    assert budget.check() == timing.FLUSH_GIVE_UP

    assert tracker.invalid_reason == "flush_time_limit:ordinal=0,limit_s=2"


def test_a_record_that_is_there_when_the_time_is_over_still_settles_the_point():
    tracker = timing.IterationTracker(allow_dummy=False)
    issue_and_complete(tracker, 0)
    clock = FakeClock(now=100.0)
    budget = timing.FlushBudget(tracker, [0], max_steps=1, time_limit_s=2.0, clock=clock)

    issue_and_complete(tracker, 1, [make_record(0, make_details(0))])
    clock.now = 500.0

    assert budget.check() == timing.FLUSH_SETTLED
    assert tracker.valid


def test_a_budget_without_flush_steps_gives_up_at_the_first_check():
    tracker = timing.IterationTracker(allow_dummy=False)
    issue_and_complete(tracker, 0)

    assert timing.FlushBudget(tracker, [0], max_steps=0).check() == timing.FLUSH_GIVE_UP
    assert tracker.invalid_reason == "flush_steps_exhausted:ordinal=0,flush_steps=0"


def test_a_tracker_that_is_invalid_already_makes_the_budget_give_up_with_the_first_reason():
    tracker = timing.IterationTracker(allow_dummy=False)
    issue_and_complete(tracker, 0)
    budget = timing.FlushBudget(tracker, [0], max_steps=0)
    tracker.invalidate("an earlier reason")

    assert budget.check() == timing.FLUSH_GIVE_UP
    assert tracker.invalid_reason == "an earlier reason"


def test_a_dummy_batch_settles_a_point_without_a_flush_step():
    tracker = timing.IterationTracker(allow_dummy=True)
    issue_and_complete(tracker, 0)
    budget = timing.FlushBudget(tracker, [0], max_steps=1, clock=FakeClock())
    assert budget.check() == timing.FLUSH_KEEP_FLUSHING

    # The state machine issues nothing; the engine runs a dummy batch and sets its records on a stats object.
    stats = tracker.remember_stats(FakeStats())
    stats.iteration_records = [make_record(0, make_details(0), elapsed_ms=10.0), dummy_record(1)]

    assert budget.check() == timing.FLUSH_SETTLED
    assert budget.flush_steps_issued == 0
    assert tracker.elapsed_ms(0) == 10.0


def test_a_budget_refuses_steps_that_were_not_issued_and_negative_bounds():
    tracker = timing.IterationTracker(allow_dummy=False)
    tracker.issue(make_details(0))

    with pytest.raises(ValueError, match="ordinals must name steps that were issued"):
        timing.FlushBudget(tracker, [0, 1])
    with pytest.raises(ValueError, match="ordinals must name steps that were issued"):
        timing.FlushBudget(tracker, [-1])
    with pytest.raises(ValueError, match="must not be negative"):
        timing.FlushBudget(tracker, [0], max_steps=-1)
    with pytest.raises(ValueError, match="must not be negative"):
        timing.FlushBudget(tracker, [0], time_limit_s=-0.5)


# ---------------------------------------------------------------------------------------------------------------
# Result file
# ---------------------------------------------------------------------------------------------------------------

# Typed here on their own, not taken from the module: a reader of the result file is written against this text.
CONSTANT_FIELDS = {
    "source": "vllm_iteration_record",
    "timing_scope": "model_step_cuda",
    "clock": "cuda_event",
    "span": "execute_model_start_to_sample_tokens_return",
}


def test_the_gpu_timing_block_of_a_run_that_timed_every_sample():
    block = timing.gpu_timing_block(decision_for("cuda-event"), invalid_reason=None)

    assert block == {"requested": "cuda-event", "status": "complete", "reason": None, **CONSTANT_FIELDS}
    assert list(block) == ["requested", "status", "reason", "source", "timing_scope", "clock", "span"]
    assert json.loads(json.dumps(block)) == block


@pytest.mark.parametrize(
    ("requested", "version", "reason"),
    [
        ("host", NEW_VLLM, "disabled_by_flag"),
        ("auto", OLD_VLLM, "vllm_version_below_0.35.0"),
        ("cuda-event", OLD_VLLM, "vllm_version_below_0.35.0"),
    ],
)
def test_the_gpu_timing_block_of_a_run_on_the_host_clock(requested, version, reason):
    decision = timing.decide_timing_source(requested, version)

    # A tracker reason does not turn "unavailable" into "invalid": no tracker ran.
    for invalid_reason in (None, "ignored"):
        block = timing.gpu_timing_block(decision, invalid_reason=invalid_reason)
        assert block == {"requested": requested, "status": "unavailable", "reason": reason, **CONSTANT_FIELDS}


def test_the_gpu_timing_block_of_a_run_with_a_gate_reason_and_of_one_that_became_invalid():
    closed = timing.decide_timing_source("auto", NEW_VLLM, gpu_iteration_timing=False, gate_detail="device_type")
    assert timing.gpu_timing_block(closed) == {
        "requested": "auto",
        "status": "unavailable",
        "reason": "gate:device_type",
        **CONSTANT_FIELDS,
    }

    invalid = timing.gpu_timing_block(decision_for("auto"), invalid_reason="flush_time_limit:ordinal=7,limit_s=4")
    assert invalid == {
        "requested": "auto",
        "status": "invalid",
        "reason": "flush_time_limit:ordinal=7,limit_s=4",
        **CONSTANT_FIELDS,
    }
    assert (timing.STATUS_COMPLETE, timing.STATUS_UNAVAILABLE, timing.STATUS_INVALID) == (
        "complete",
        "unavailable",
        "invalid",
    )


def test_the_sample_pieces_and_the_counters_are_plain_json_values():
    tracker = timing.IterationTracker(allow_dummy=False)
    details = make_details(0)
    tracker.issue(details)
    tracker.complete([make_record(0, details, elapsed_ms=12.5)])

    sample = tracker.sample_gpu_timing(0)
    assert sample == {"iteration_index": 0, "elapsed_ms": 12.5}
    # gpu_time is in seconds, the unit of wall_time.
    assert timing.gpu_time_seconds(sample["elapsed_ms"]) == 0.0125
    assert timing.gpu_time_seconds(250) == 0.25
    assert json.loads(json.dumps(sample)) == sample
    counters = tracker.counters()
    assert json.loads(json.dumps(counters)) == counters
    assert all(type(value) is int for value in counters.values())


# ---------------------------------------------------------------------------------------------------------------
# A FAKE worker timer and a FAKE engine loop
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class FakeTimedIteration:
    index: int
    details: FakeDetails
    is_dummy: bool
    elapsed_ms: float
    done: bool = False

    def read(self) -> FakeRecord:
        return make_record(self.index, self.details, elapsed_ms=self.elapsed_ms, is_dummy=self.is_dummy)


class FakeWorkerTimer:
    """FAKE of vLLM's ``IterationTimer``. ``drop_index`` is the index of an iteration whose record is lost."""

    def __init__(self, drop_index: int | None = None) -> None:
        self._indices = itertools.count()
        self._started = None
        self._pending: collections.deque[FakeTimedIteration] = collections.deque()
        self._drop_index = drop_index

    def start(self, details, is_dummy: bool = False) -> None:
        # Without details the iteration is not timed; an iteration that never finished is dropped.
        self._started = None if details is None else (details, is_dummy)

    def finish(self, elapsed_ms: float) -> int | None:
        if self._started is None:
            return None
        details, is_dummy = self._started
        self._started = None
        # An iteration whose timing failed keeps its index.
        index = next(self._indices)
        if index != self._drop_index:
            self._pending.append(FakeTimedIteration(index, details, is_dummy, elapsed_ms))
        return index

    def gpu_finishes_all_but(self, newest: int) -> None:
        """The FAKE GPU: every pending iteration but the newest ``newest`` has completed its end event."""
        for iteration in list(self._pending)[: max(0, len(self._pending) - newest)]:
            iteration.done = True

    def take_ready(self) -> list[FakeRecord]:
        records = []
        while self._pending and self._pending[0].done:
            records.append(self._pending.popleft().read())
        return records


class FakeWorker:
    """FAKE of the output worker's three timed calls. ``lag()`` says how many iterations the GPU is behind."""

    def __init__(self, lag, drop_index: int | None = None) -> None:
        self.timer = FakeWorkerTimer(drop_index)
        self._lag = lag
        self._elapsed = itertools.count(1)
        # (index, elapsed_ms) of the iteration that finished last.
        self.last: tuple[int | None, float] | None = None

    def execute_model(self, scheduler_output) -> None:
        self.timer.start(scheduler_output.iteration_details)

    def sample_tokens(self) -> list[FakeRecord]:
        return self._finish()

    def execute_dummy_batch(self) -> list[FakeRecord]:
        self.timer.start(FakeDetails(), is_dummy=True)
        return self._finish()

    def _finish(self) -> list[FakeRecord]:
        # FAKE elapsed times 1.5, 2.5, ...: every iteration has its own.
        elapsed_ms = next(self._elapsed) + 0.5
        self.last = (self.timer.finish(elapsed_ms), elapsed_ms)
        self.timer.gpu_finishes_all_but(self._lag())
        return self.timer.take_ready()


class FakeSchedulerOutput:
    def __init__(self, details: FakeDetails | None) -> None:
        self.iteration_details = details
        self.total_num_scheduled_tokens = 0 if details is None else 1
        self.ordinal: int | None = None


class FakeModelRunnerOutput:
    def __init__(self, records: list) -> None:
        self.iteration_records = records


class WiredScheduler:
    """Test code: calls the tracker at the four places the module docstring names."""

    def __init__(self, tracker) -> None:
        self.gpu = tracker

    def schedule(self, output: FakeSchedulerOutput) -> FakeSchedulerOutput:
        if output.total_num_scheduled_tokens > 0:
            output.ordinal = self.gpu.issue(output.iteration_details)
        return output

    def update_from_output(self, scheduler_output, model_runner_output) -> None:
        # The parent: make_stats(), then the list of the reply is set on the stats object.
        stats = self.make_stats()
        stats.iteration_records = model_runner_output.iteration_records
        if scheduler_output.total_num_scheduled_tokens > 0:
            assert self.gpu.complete(model_runner_output.iteration_records) == scheduler_output.ordinal

    def make_stats(self) -> FakeStats:
        return self.gpu.remember_stats(FakeStats())


class FakeEngine:
    """FAKE of one pass of the engine loop: schedule, execute, hand the oldest reply back, maybe a dummy batch."""

    def __init__(self, scheduler: WiredScheduler, worker: FakeWorker, *, queue_size: int, dummy_batches: bool) -> None:
        self.scheduler = scheduler
        self.worker = worker
        self.queue_size = queue_size
        self.dummy_batches = dummy_batches
        self.queue: collections.deque = collections.deque()
        # ordinal -> (index, elapsed_ms) as the worker timed the step
        self.truth: dict[int, tuple[int | None, float]] = {}

    def step(self, details: FakeDetails | None) -> FakeSchedulerOutput:
        """One pass. ``details`` are those of the step the scheduler returns; ``None`` is a step without tokens."""
        output = self.scheduler.schedule(FakeSchedulerOutput(details))
        executed = output.total_num_scheduled_tokens > 0
        if executed:
            self.worker.execute_model(output)
            reply = FakeModelRunnerOutput(self.worker.sample_tokens())
            self.truth[output.ordinal] = self.worker.last
        else:
            # A step without tokens never reaches sample_tokens and brings no record.
            reply = FakeModelRunnerOutput([])
        self.queue.appendleft((output, reply))
        if not executed or len(self.queue) >= self.queue_size:
            self.scheduler.update_from_output(*self.queue.pop())
        if not executed and self.dummy_batches:
            # EngineCoreProc.execute_dummy_batch
            records = self.worker.execute_dummy_batch()
            if records:
                stats = self.scheduler.make_stats()
                stats.iteration_records = records
        return output

    def drain(self) -> None:
        while self.queue:
            self.scheduler.update_from_output(*self.queue.pop())


def random_details(rng: random.Random) -> FakeDetails:
    prefill = rng.randint(0, 3)
    decode = rng.randint(0 if prefill else 1, 64)
    workload = FakeWorkload(
        sum_prefill_kv_tokens=rng.randint(0, 10**6) if prefill else 0,
        var_prefill_length=rng.random() * 1e6 if prefill else 0.0,
        sum_decode_kv_tokens=rng.randint(0, 10**7),
        var_decode_kv_tokens=rng.random() * 1e9,
    )
    return FakeDetails(
        num_prefill_requests=prefill,
        num_prefill_tokens=prefill * rng.randint(1, 2048),
        num_decode_requests=decode,
        num_decode_tokens=decode,
        scheduled_workload=workload,
    )


def run_points(rng: random.Random, engine: FakeEngine, tracker, *, points: int, max_flush_steps: int = 8):
    """Test code in the place of the benchmark's state machine.

    Each point issues steps that are not recorded, then one to three recorded steps, then flushes until its
    flush budget settles. Returns ``(ordinals of the recorded steps that were checked, the last verdict)``.
    """
    checked: list[int] = []
    verdict = timing.FLUSH_SETTLED
    for _ in range(points):
        for _ in range(rng.randint(0, 2)):
            engine.step(random_details(rng))
        recorded = []
        for _ in range(rng.randint(1, 3)):
            recorded.append(engine.step(random_details(rng)).ordinal)
            if rng.random() < 0.3:
                # A pass that schedules nothing, as while a rank waits for the others.
                engine.step(None)
        if rng.random() < 0.2:
            # A make_stats() call on whose object vLLM sets nothing.
            engine.scheduler.make_stats()
        budget = timing.FlushBudget(tracker, recorded, max_steps=max_flush_steps, clock=FakeClock())
        for _ in range(100):
            verdict = budget.check()
            if verdict != timing.FLUSH_KEEP_FLUSHING:
                break
            if engine.dummy_batches and rng.random() < 0.5:
                engine.step(None)
            else:
                engine.step(random_details(rng))
        else:
            pytest.fail("the flush budget never came to a verdict")
        if verdict == timing.FLUSH_GIVE_UP:
            return checked, verdict
        # The point is saved now: every recorded step has the time and the index the worker gave it.
        for ordinal in recorded:
            index, elapsed_ms = engine.truth[ordinal]
            assert tracker.elapsed_ms(ordinal) == elapsed_ms
            assert tracker.iteration_index(ordinal) == index
            assert tracker.sample_gpu_timing(ordinal) == {"iteration_index": index, "elapsed_ms": elapsed_ms}
        checked.extend(recorded)
    return checked, verdict


def build_simulation(seed: int, *, queue_size: int, dummy_batches: bool, drop_index: int | None = None):
    rng = random.Random(seed)
    # Mostly the GPU still works on the newest iteration; sometimes it has caught up, sometimes it is three behind.
    worker = FakeWorker(lambda: rng.choice((0, 1, 1, 1, 2, 3)), drop_index)
    tracker = timing.IterationTracker(allow_dummy=dummy_batches)
    engine = FakeEngine(WiredScheduler(tracker), worker, queue_size=queue_size, dummy_batches=dummy_batches)
    return rng, engine, tracker


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(
    ("queue_size", "dummy_batches"),
    [(1, False), (2, False), (1, True), (2, True)],
    ids=["sync", "batch-queue", "sync-dp", "batch-queue-dp"],
)
def test_a_few_hundred_random_steps_pair_every_recorded_step_with_its_own_time(seed, queue_size, dummy_batches):
    rng, engine, tracker = build_simulation(seed, queue_size=queue_size, dummy_batches=dummy_batches)

    checked, verdict = run_points(rng, engine, tracker, points=110)
    engine.drain()

    assert verdict == timing.FLUSH_SETTLED
    assert tracker.valid, tracker.invalid_reason
    assert len(checked) >= 110
    counters = tracker.counters()
    assert counters["issued_steps"] >= 300
    assert counters["issued_steps"] == counters["completed_steps"] == len(engine.truth)
    assert counters["records_seen"] == counters["paired_steps"] + counters["dummy_records"]
    assert counters["paired_steps"] + counters["pending_steps"] == counters["issued_steps"]
    # The FAKE GPU is at most three iterations behind, so a point needs few flush steps.
    assert counters["pending_steps"] <= 4
    assert counters["max_delivery_lag_steps"] <= 4
    if dummy_batches:
        assert counters["dummy_records"] > 0
    else:
        assert counters["dummy_records"] == 0
        # Without dummy iterations the index of every step is its ordinal.
        assert all(index == ordinal for ordinal, (index, _elapsed) in engine.truth.items())
    # Every step the tracker still holds has the worker's time, recorded or not.
    for ordinal in range(counters["paired_steps"]):
        assert tracker.elapsed_ms(ordinal) == engine.truth[ordinal][1]
    block = timing.gpu_timing_block(decision_for("auto"), invalid_reason=tracker.invalid_reason)
    assert block["status"] == "complete"


@pytest.mark.parametrize("drop_index", [0, 57, 140])
@pytest.mark.parametrize(
    ("queue_size", "dummy_batches"), [(1, False), (2, False), (2, True)], ids=["sync", "batch-queue", "batch-queue-dp"]
)
def test_a_record_the_worker_drops_ends_gpu_timing_and_pairs_nothing_wrongly(drop_index, queue_size, dummy_batches):
    rng, engine, tracker = build_simulation(
        drop_index, queue_size=queue_size, dummy_batches=dummy_batches, drop_index=drop_index
    )

    # Every point that was saved before the gap was checked against the worker's own times inside run_points.
    _checked, verdict = run_points(rng, engine, tracker, points=80)

    assert verdict == timing.FLUSH_GIVE_UP
    assert tracker.invalid_reason == f"iteration_index_gap:expected={drop_index},got={drop_index + 1}"
    assert tracker.counters()["records_seen"] == drop_index
    assert all(tracker.elapsed_ms(ordinal) is None for ordinal in engine.truth)


def test_a_point_that_waits_longer_than_its_flush_steps_ends_gpu_timing():
    rng = random.Random(3)
    # A FAKE GPU that never finishes the six newest iterations.
    worker = FakeWorker(lambda: 6)
    tracker = timing.IterationTracker(allow_dummy=False)
    engine = FakeEngine(WiredScheduler(tracker), worker, queue_size=2, dummy_batches=False)

    _checked, verdict = run_points(rng, engine, tracker, points=5, max_flush_steps=3)

    assert verdict == timing.FLUSH_GIVE_UP
    assert tracker.invalid_reason.startswith("flush_steps_exhausted:ordinal=")
    assert tracker.invalid_reason.endswith(",flush_steps=3")


def scripted_pass(queue_size: int):
    """Two steps, then a pass without tokens, on a FAKE GPU that is always one iteration behind."""
    tracker = timing.IterationTracker(allow_dummy=True)
    engine = FakeEngine(WiredScheduler(tracker), FakeWorker(lambda: 1), queue_size=queue_size, dummy_batches=True)
    engine.step(make_details(0))
    engine.step(make_details(1))
    engine.step(None)
    engine.drain()
    return tracker


def test_with_a_batch_queue_of_two_the_dummy_batch_follows_the_replies_and_all_is_paired():
    tracker = scripted_pass(queue_size=2)

    assert tracker.valid
    assert tracker.settled([0, 1])
    assert [tracker.iteration_index(step) for step in range(2)] == [0, 1]


def test_with_a_batch_queue_of_three_a_dummy_batch_overtakes_a_reply_and_the_tracker_gives_up():
    # The dummy batch runs while the reply of step 1 is still in the queue. Its records (step 1) reach the
    # scheduler before the record that reply carries (step 0).
    tracker = scripted_pass(queue_size=3)

    assert tracker.invalid_reason == "iteration_index_gap:expected=0,got=1"


# ---------------------------------------------------------------------------------------------------------------
# The module itself
# ---------------------------------------------------------------------------------------------------------------


def test_the_module_imports_the_standard_library_only_at_every_level():
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            roots.add((node.module or "").split(".")[0])

    assert roots <= set(sys.stdlib_module_names)
    assert not {"vllm", "torch"} & roots


def test_the_module_is_importable_by_its_plain_name_and_as_a_module_of_the_package():
    packaged = importlib.import_module("collector.fpm_forward.runtime.vllmbench_timing")

    assert Path(packaged.__file__).resolve() == MODULE_PATH.resolve()
    assert Path(timing.__file__).resolve() == MODULE_PATH.resolve()
    public = {name for name in vars(timing) if not name.startswith("_")}
    assert public == {name for name in vars(packaged) if not name.startswith("_")}
    # The two are separate module objects that behave alike.
    assert packaged.decide_timing_source("auto", OLD_VLLM).reason == "vllm_version_below_0.35.0"
    tracker = packaged.IterationTracker(allow_dummy=False)
    details = make_details(0)
    tracker.issue(details)
    tracker.complete([make_record(0, details)])
    assert tracker.settled([0])


def test_every_public_name_of_the_module_docstring_exists():
    listed = [
        "TIMING_SOURCES",
        "normalize_timing_source",
        "parse_version",
        "supports_gpu_timing",
        "gate_facts",
        "decide_timing_source",
        "TimingDecision",
        "give_up_gpu_timing",
        "timing_failure",
        "IterationTracker",
        "StatsHarvest",
        "FlushBudget",
        "FLUSH_SETTLED",
        "FLUSH_KEEP_FLUSHING",
        "FLUSH_GIVE_UP",
        "gpu_timing_block",
        "gpu_time_seconds",
    ]
    methods = [
        "issue",
        "complete",
        "ingest",
        "remember_stats",
        "poll",
        "settled",
        "pending",
        "elapsed_ms",
        "iteration_index",
        "sample_gpu_timing",
        "invalidate",
        "valid",
        "invalid_reason",
        "counters",
    ]

    for name in listed:
        assert name in timing.__doc__
        assert hasattr(timing, name), name
    for name in methods:
        assert f"``{name}``" in timing.__doc__
        assert hasattr(timing.IterationTracker, name), name
    assert callable(timing.FlushBudget.check)


def test_the_module_imports_without_vllm_torch_or_aisim_and_changes_nothing(tmp_path):
    script = f"""
import importlib.abc, os, sys

REFUSED = {{"vllm", "torch", "numpy", "msgspec", "pydantic", "zmq", "aisim", "aisim_core", "collector", "dynamo"}}

class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in REFUSED:
            raise ImportError(f"refused in this test: {{name}}")
        return None

sys.meta_path.insert(0, Refuse())
sys.path.append({str(RUNTIME)!r})

def state():
    return dict(os.environ), sorted(os.listdir("."))

before = state()
import vllmbench_timing
assert state() == before
assert not [name for name in sys.modules if name.split(".")[0] in REFUSED]
assert not [name for name in sys.modules if name.startswith("vllmbench_") and name != "vllmbench_timing"]
decision = vllmbench_timing.decide_timing_source("auto", "0.35.0", gpu_iteration_timing=True, collect_stats=True)
assert decision.enabled
tracker = vllmbench_timing.IterationTracker(allow_dummy=False)
assert tracker.issue(object()) == 0
assert not [name for name in sys.modules if name.split(".")[0] in REFUSED]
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
