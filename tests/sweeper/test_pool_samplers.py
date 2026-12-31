# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``pool_gp`` and ``optuna`` samplers, which pick from the legal configurations of a branch."""

import math
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from aisim.sweeper.afd_parallel import AFDTopology
from aisim.sweeper.config_pool import ConfigPool
from aisim.sweeper.parallel_enum import DisaggParallelConfig, ParallelShape, ReplicaParallelConfig
from aisim.sweeper.pool_gp import _MAX_ROWS, _front, _GaussianProcess, _hypervolume_gain
from aisim.sweeper.replay import canonical_json
from aisim.sweeper.sampler import make_branch_sampler
from aisim.sweeper.search_space import BranchSpace, ConditionalDimensionSpace, IntegerRangeUnion

pytestmark = pytest.mark.timeout(300)

ALGORITHMS = ["pool_gp", "optuna"]
PARETO = [("throughput_per_gpu", True), ("ttft_ms", False)]


def _role(tp: int, replicas: int) -> ReplicaParallelConfig:
    return ReplicaParallelConfig(ParallelShape(tp=tp, dp=1, moe_tp=1, moe_ep=1), replicas=replicas)


def _branch(configs=None, **overrides) -> BranchSpace:
    configs = tuple(configs or (_role(tp, replicas) for tp in (1, 2, 4, 8) for replicas in range(1, 9)))
    choices = {"backend": ["vllm"], "agg_max_num_seqs": [64, 128, 256, 512], "policy": ["a", "b", "c"]}
    values = {
        "deployment_mode": "agg",
        "parallel_configs": configs,
        "supported_backends": {config: frozenset({"vllm"}) for config in configs},
        "knob_choices": choices,
    }
    return BranchSpace(**{**values, **overrides})


def _identity(suggestion) -> tuple:
    return suggestion.parallel_config, canonical_json(suggestion.selection)


def _score(suggestion) -> float:
    """A cliff between shapes, an interior optimum in replicas and sequences, and one good category."""
    shape, replicas = suggestion.parallel_config.shape, suggestion.parallel_config.replicas
    selection = suggestion.selection
    base = {1: 1.0, 2: 1.4, 4: 3.0, 8: 0.5}[shape.tp]
    return (
        base * math.exp(-((replicas - 6) ** 2) / 8)
        - 0.2 * abs(math.log2(selection["agg_max_num_seqs"] / 256))
        + (selection["policy"] == "b")
    )


def _run(sampler, trials: int, metrics, *, batch: int = 16) -> list:
    """Ask and tell; ``metrics`` returns ``None`` for an infeasible suggestion."""
    asked = []
    while len(asked) < trials:
        suggestions = sampler.suggest(min(batch, trials - len(asked)))
        if not suggestions:
            break
        for suggestion in suggestions:
            result = metrics(suggestion)
            if result is None:
                sampler.observe_infeasible(suggestion, "infeasible")
            else:
                sampler.observe(suggestion, result)
        asked += suggestions
    return asked


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_legal_configuration_is_suggested_once_and_no_other(algorithm):
    branch = _branch(_role(tp, replicas) for tp in (1, 2, 4) for replicas in (1, 2, 3))
    first, second = branch.parallel_configs[:2]
    # One topology runs on both backends, one only on the second, and the largest exceeds the budget.
    branch = replace(
        branch,
        gpu_budget=8,
        knob_choices={**branch.knob_choices, "backend": ["vllm", "sglang"]},
        supported_backends={
            **branch.supported_backends,
            first: frozenset({"vllm", "sglang"}),
            second: frozenset({"sglang"}),
        },
    )
    legal = {("vllm", config) for config in branch.parallel_configs if config != second and config.total_gpus <= 8}
    legal |= {("sglang", first), ("sglang", second)}
    sampler = make_branch_sampler(branch, study_id="s", algorithm=algorithm, first_batch_size=16)

    asked = _run(sampler, 10_000, lambda s: {"objective": _score(s)})

    assert len(asked) == len({_identity(s) for s in asked}) == len(legal) * 4 * 3
    assert {(s.selection["backend"], s.parallel_config) for s in asked} == legal
    assert sampler.exhausted
    assert sampler.suggest(4) == []


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("batch", [1, 16])
def test_model_concentrates_on_good_configurations(algorithm, batch):
    branch = _branch()
    pool = ConfigPool(branch)
    good = sorted(_score(pool.suggestion(point)) for point in range(pool.size))[-20]
    sampler = make_branch_sampler(branch, study_id="s", algorithm=algorithm, first_batch_size=batch, seed=5)

    asked = _run(sampler, 96, lambda s: {"objective": _score(s)}, batch=batch)

    # A random quarter of the 384 configurations holds 5 of the best 20.
    assert sum(_score(s) >= good for s in asked) >= 12


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_same_seed_gives_the_same_suggestions(algorithm):
    def run(seed):
        sampler = make_branch_sampler(_branch(), study_id="s", algorithm=algorithm, seed=seed)
        return [_identity(s) for s in _run(sampler, 48, lambda s: {"objective": _score(s)})]

    assert run(3) == run(3) != run(4)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("extra", [[], [("goodput", True)]], ids=["two", "three"])
def test_pareto_search_covers_the_front_in_every_direction(algorithm, extra):
    branch = _branch()

    def metrics(suggestion):
        config, sequences = suggestion.parallel_config, suggestion.selection["agg_max_num_seqs"]
        rate = config.shape.tp * math.log2(sequences) / config.replicas ** (0.2 if config.shape.tp == 4 else 0.6)
        return {"throughput_per_gpu": rate, "ttft_ms": 10.0 * sequences / config.replicas, "goodput": rate * 2}

    names = [name for name, _ in PARETO + extra]
    signs = np.array([1.0 if maximize else -1.0 for _, maximize in PARETO + extra])
    pool = ConfigPool(branch)
    values = np.array([[metrics(pool.suggestion(i))[name] for name in names] for i in range(pool.size)]) * signs
    front = {tuple(row) for row in values[_front(values)]}
    sampler = make_branch_sampler(branch, study_id="s", algorithm=algorithm, objectives=PARETO + extra, seed=1)

    asked = _run(sampler, 128, metrics)

    found = {tuple(np.array([metrics(s)[name] for name in names]) * signs) for s in asked}
    assert len(front & found) >= 0.7 * len(front)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_best_configuration_next_to_an_infeasible_region_is_found(algorithm):
    # More GPUs are better, but 44% of the space is over the limit and fails.
    def metrics(suggestion):
        config, selection = suggestion.parallel_config, suggestion.selection
        if config.total_gpus > 12:
            return None
        return {
            "objective": config.total_gpus
            - abs(math.log2(selection["agg_max_num_seqs"] / 256))
            + (selection["policy"] == "b")
        }

    sampler = make_branch_sampler(_branch(), study_id="s", algorithm=algorithm, seed=2)
    asked = _run(sampler, 96, metrics)
    # Two of the 384 configurations reach 13.
    assert max(metrics(s)["objective"] for s in asked if metrics(s)) == 13.0


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("batch", [4, 16])
def test_latency_distance_leads_to_the_few_feasible_configurations(algorithm, batch):
    """0.45% of the space meets the limit: half of all random searches with 160 trials find none."""
    branch = _branch(integer_ranges={"agg_max_num_batched_tokens": (1, 40)})

    def excess(suggestion):
        config, selection = suggestion.parallel_config, suggestion.selection
        load = selection["agg_max_num_seqs"] * (20 + abs(selection["agg_max_num_batched_tokens"] - 30))
        return math.log(load / (config.shape.tp * config.replicas) / 27)

    pool = ConfigPool(branch)
    assert np.mean([excess(pool.suggestion(point)) <= 0 for point in range(pool.size)]) < 0.005
    sampler = make_branch_sampler(branch, study_id="s", algorithm=algorithm, first_batch_size=batch, seed=3)

    def metrics(suggestion):
        sampler.observe_sla_excess(suggestion, excess(suggestion))
        return {"objective": -excess(suggestion)} if excess(suggestion) <= 0 else None

    assert sum(excess(suggestion) <= 0 for suggestion in _run(sampler, 160, metrics, batch=batch)) >= 10


def test_latency_distance_finds_feasible_configurations_near_the_limit():
    """The best feasible result touches a limit that few configurations meet."""

    def latency(suggestion):
        config = suggestion.parallel_config
        return 100.0 * suggestion.selection["agg_max_num_seqs"] / (config.shape.tp * config.replicas)

    def run(report_excess, seed):
        sampler = make_branch_sampler(_branch(), study_id="s", algorithm="pool_gp", seed=seed)

        def metrics(suggestion):
            excess = math.log(latency(suggestion) / 500)
            if report_excess:
                sampler.observe_sla_excess(suggestion, excess)
            return None if excess > 0 else {"objective": latency(suggestion)}

        return np.mean([latency(s) <= 500 for s in _run(sampler, 64, metrics)[16:]])

    informed, uninformed = (np.mean([run(report, seed) for seed in range(4)]) for report in (True, False))
    assert informed > uninformed


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_conditional_knobs_appear_only_with_their_selector(algorithm):
    branch = _branch(
        knob_choices={"backend": ["vllm"], "router": ["round_robin", "kv"]},
        conditional_dimensions=(
            ConditionalDimensionSpace(
                selector="router",
                values=("kv",),
                knob_choices={"load_model": ["none", "aic"], "policy": [{"scale": 1}, {"scale": 2, "mode": "x"}, None]},
                float_ranges={"kv_weight": (0.01, 10.0)},
                log_float_ranges=frozenset({"kv_weight"}),
            ),
        ),
    )
    sampler = make_branch_sampler(branch, study_id="s", algorithm=algorithm, seed=9)

    def metrics(suggestion):
        return {"objective": suggestion.selection.get("kv_weight", 0.0) + suggestion.parallel_config.replicas}

    asked = _run(sampler, 96, metrics)
    assert {s.selection["router"] for s in asked} == {"round_robin", "kv"}
    for suggestion in asked:
        conditional = {"load_model", "policy", "kv_weight"} & suggestion.selection.keys()
        assert len(conditional) == (3 if suggestion.selection["router"] == "kv" else 0)
        assert 0.01 <= suggestion.selection.get("kv_weight", 1.0) <= 10.0
    assert max(s.selection.get("kv_weight", 0.0) for s in asked) > 9.0


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_scheduler_domains_and_prefill_intervals_follow_the_topology(algorithm):
    small, large = _role(1, 1), _role(2, 1)
    eligible = ReplicaParallelConfig(ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2), replicas=1)
    knob, interval = "agg_max_num_batched_tokens", "prefill_schedule_interval"
    domains = _branch(
        [small, large],
        knob_choices={"backend": ["vllm"], "agg_max_num_seqs": [1, 2, 3]},
        integer_ranges={knob: (1, 100)},
        scheduler_domains=(((small,), {knob: range(1, 21)}), ((large,), {knob: (64,)})),
    )
    asked = _run(make_branch_sampler(domains, study_id="s", algorithm=algorithm), 1000, lambda s: {"objective": 1.0})
    assert len(asked) == 3 * 20 + 3
    assert {s.selection[knob] for s in asked if s.parallel_config == small} == set(range(1, 21))
    assert {s.selection[knob] for s in asked if s.parallel_config == large} == {64}

    intervals = _branch(
        [small, large, eligible],
        knob_choices={"backend": ["vllm"], "agg_max_num_seqs": list(range(1, 11))},
        prefill_interval_choices={interval: [1, 4, 8]},
    )
    asked = _run(make_branch_sampler(intervals, study_id="s", algorithm=algorithm), 1000, lambda s: {"objective": 1.0})
    assert len(asked) == (1 + 1 + 3) * 10
    assert {s.selection.get(interval) for s in asked if s.parallel_config == eligible} == {1, 4, 8}
    assert {s.selection.get(interval) for s in asked if s.parallel_config != eligible} == {None}


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_afd_and_mixed_worker_types(algorithm):
    topologies = [
        AFDTopology(
            n_a_nodes=a,
            n_f_nodes=f,
            gpus_per_node=8,
            a_tp_size=tp,
            batch_size_per_a_replica=batch,
            pipeline_layout=layout,
            is_moe=True,
            num_experts=64,
        )
        for a in (1, 2)
        for f in (1, 2, 4)
        for tp in (1, 2, 4)
        for batch in (16, 32)
        for layout in ("four_stage", "two_stage")
    ]
    flat = replace(_branch(topologies), flat_parallel_choices=True)
    pairs = [DisaggParallelConfig(prefill=_role(2, n), decode=decode) for n in (1, 2) for decode in topologies]
    pairs += [DisaggParallelConfig(prefill=_role(2, n), decode=_role(4, 1)) for n in (1, 2)]
    disagg = replace(_branch(pairs), deployment_mode="disagg")
    for branch in (flat, disagg):
        sampler = make_branch_sampler(branch, study_id="s", algorithm=algorithm)
        asked = _run(sampler, 64, lambda s: {"objective": 1.0 / s.parallel_config.total_gpus})
        assert len({_identity(s) for s in asked}) == 64


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_transient_failure_is_retried_once_and_does_not_block_new_points(algorithm):
    sampler = make_branch_sampler(_branch(), study_id="s", algorithm=algorithm, seed=4)
    failed = sampler.suggest(3)
    for suggestion in failed:
        sampler.retry(suggestion)  # the Sweeper queues the retry before it reports the failure
        sampler.observe_infeasible(suggestion, "timeout")

    batch = sampler.suggest(4)
    assert _identity(batch[0]) == _identity(failed[0])
    assert not {_identity(s) for s in batch[1:]} & {_identity(s) for s in failed}
    sampler.observe(batch[0], {"objective": 1.0})

    # Single-slot asks alternate between the pending retries and new points.
    singles = [sampler.suggest(1)[0] for _ in range(4)]
    assert [_identity(s) in {_identity(f) for f in failed} for s in singles].count(True) == 2
    sampler.retry(failed[1])
    assert not sampler._retries
    for suggestion in [*batch[1:], *singles]:
        sampler.observe(suggestion, {"objective": _score(suggestion)})
    assert len(_run(sampler, 32, lambda s: {"objective": _score(s)})) == 32


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_last_retry_is_served_before_the_space_counts_as_exhausted(algorithm):
    branch = _branch([_role(1, 1)], knob_choices={"backend": ["vllm"], "agg_max_num_seqs": list(range(20))})
    sampler = make_branch_sampler(branch, study_id="s", algorithm=algorithm)
    asked = _run(sampler, 20, lambda s: {"objective": 1.0})
    assert sampler.exhausted
    sampler.retry(asked[-1])
    assert not sampler.exhausted
    assert [_identity(s) for s in sampler.suggest(8)] == [_identity(asked[-1])]
    assert sampler.exhausted


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_space_with_more_than_64_bits_of_configurations(algorithm):
    branch = _branch(
        float_ranges={f"weight_{i}": (0.0, 1.0) for i in range(14)},
        integer_ranges={"tokens": (1, 10**9)},
        log_integer_ranges=frozenset({"tokens"}),
    )
    pool = ConfigPool(branch)
    assert pool.size > 2**64
    last = pool.suggestion(pool.size - 1)
    assert last.selection["tokens"] == 10**9 and last.selection["weight_13"] == 1.0
    sampler = make_branch_sampler(branch, study_id="s", algorithm=algorithm)
    asked = _run(sampler, 48, lambda s: {"objective": -abs(s.selection["weight_0"] - 0.5)})
    assert len({_identity(s) for s in asked}) == 48


def test_ranges_become_grids_that_keep_their_scale_and_legal_values():
    union = IntegerRangeUnion((range(1, 101), range(1000, 1101)))
    branch = _branch(
        [_role(1, 1)],
        knob_choices={"backend": ["vllm"]},
        float_ranges={"linear": (0.0, 1.0), "log": (0.01, 100.0), "fixed": (0.5, 0.5)},
        log_float_ranges=frozenset({"log"}),
        integer_ranges={"small": (3, 7), "gap": union},
    )
    knobs = dict(ConfigPool(branch).arms[0].knobs)
    assert knobs["fixed"] == [0.5]
    assert knobs["small"] == [3, 4, 5, 6, 7]
    assert (knobs["linear"][0], knobs["linear"][20], knobs["linear"][-1]) == (0.0, 0.5, 1.0)
    assert knobs["log"][20] == pytest.approx(1.0)
    assert (knobs["log"][0], knobs["log"][-1]) == (0.01, 100.0)
    assert knobs["gap"][0] == 1 and knobs["gap"][-1] == 1100
    assert all(value <= 100 or 1000 <= value <= 1100 for value in knobs["gap"])

    # One range alone would be used up after 41 trials, so it gets a finer grid.
    alone = replace(branch, float_ranges={"linear": (0.0, 1.0)}, integer_ranges={}, log_float_ranges=frozenset())
    assert ConfigPool(alone).size == 641


def test_default_search_runs_without_optional_packages(monkeypatch):
    # A new process, so that a module-level import of an optional package fails too.
    script = """
import sys

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"jax", "vizier", "optuna"}:
            raise ImportError(name)

sys.meta_path.insert(0, Blocker())
from aisim.config.common import OptimizerConfig
from aisim.sweeper.parallel_enum import ParallelShape, ReplicaParallelConfig
from aisim.sweeper.sampler import make_branch_sampler
from aisim.sweeper.search_space import BranchSpace

configs = tuple(ReplicaParallelConfig(ParallelShape(1, 1, 1, 1), replicas) for replicas in range(1, 65))
branch = BranchSpace("agg", configs, {c: frozenset({"vllm"}) for c in configs}, {"backend": ["vllm"]})
sampler = make_branch_sampler(branch, study_id="s", algorithm=OptimizerConfig().algorithm, first_batch_size=16)
for _ in range(2):
    for suggestion in sampler.suggest(16):
        sampler.observe(suggestion, {"objective": 1.0 * suggestion.parallel_config.replicas})
print(type(sampler).__name__, len(sampler._observed))
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert result.stdout.split() == ["PoolGPBranchSampler", "32"]

    monkeypatch.setitem(sys.modules, "optuna", None)
    with pytest.raises(ImportError, match=r"pip install 'aisim\[optuna\]'"):
        make_branch_sampler(_branch(), study_id="s", algorithm="optuna")


@pytest.mark.parametrize("conditional", [False, True])
def test_optuna_suggestions_come_from_tpe_and_know_the_infeasible_results(conditional):
    """Without the candidate filter, a large part of the picks would fall back to random configurations."""
    roles = [ReplicaParallelConfig(ParallelShape(1, dp, 1, dp), replicas) for dp in (1, 2, 4) for replicas in (1, 2, 3)]
    if conditional:
        intervals = {"prefill_schedule_interval": [1, 2, 4, 8]}
        branch = _branch(roles, prefill_interval_choices=intervals, integer_ranges={"tokens": (1, 20)})
    else:
        pairs = [DisaggParallelConfig(prefill, decode) for prefill in roles for decode in roles]
        branch = replace(_branch([p for p in pairs if p.total_gpus <= 9]), deployment_mode="disagg")
    sampler = make_branch_sampler(branch, study_id="s", algorithm="optuna", seed=1)
    ask, asked = sampler._ask, []
    sampler._ask = lambda: asked.append(ask()) or asked[-1]

    def metrics(suggestion):
        gpus = suggestion.parallel_config.total_gpus
        return None if gpus == 6 else {"objective": float(gpus - (suggestion.selection["policy"] == "a"))}

    suggestions = _run(sampler, 160, metrics)
    assert len(asked) == 144 and asked.count(None) <= 3
    violated = [trial for trial in sampler._study.trials if max(trial.constraints.values(), default=0.0) > 0]
    assert len(violated) == sum(metrics(suggestion) is None for suggestion in suggestions) > 0


def test_optuna_sampler_keeps_the_logging_level():
    import optuna

    before = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.INFO)
    try:
        make_branch_sampler(_branch(), study_id="s", algorithm="optuna")
        assert optuna.logging.get_verbosity() == optuna.logging.INFO
    finally:
        optuna.logging.set_verbosity(before)


def test_gaussian_process_gradient_and_interpolation():
    rng = np.random.default_rng(0)
    x = rng.random((30, 4))
    y = np.sin(4 * x[:, 0]) + x[:, 1] ** 2
    y = (y - y.mean()) / y.std()
    gp = _GaussianProcess(4, rng)
    theta = np.array([-0.3, 0.2, 0.5, 1.0, 0.3, -4.0])
    _, gradient = gp._loss(theta, x, y)
    step = 1e-6
    numeric = [
        (gp._loss(theta + step * unit, x, y)[0] - gp._loss(theta - step * unit, x, y)[0]) / (2 * step)
        for unit in np.eye(6)
    ]
    assert gradient == pytest.approx(numeric, rel=1e-4)
    gp.fit(x, y, restarts=1, iterations=50)
    mean, variance, _ = gp.predict(x)
    assert np.abs(mean - y).max() < 0.1
    assert (variance < 0.1).all()


def test_hypervolume_gain_matches_the_area_added():
    front = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [1.5, 1.5]])
    assert _front(front).tolist() == [0, 1, 2]
    reference = front.min(0) - 0.1 * np.ptp(front, axis=0)

    def area(points):
        total, floor = 0.0, reference[1]
        for a, b in sorted(map(tuple, points), reverse=True):
            total += max(a - reference[0], 0) * max(b - floor, 0)
            floor = max(floor, b)
        return total

    candidates = np.array([[2.5, 2.5], [4.0, 4.0], [1.0, 1.0], [0.0, 5.0], [3.5, 0.95]])
    expected = [area([*front, row]) - area(front) for row in candidates]
    assert _hypervolume_gain(candidates, front) == pytest.approx(expected, abs=1e-6)


def test_a_knob_with_many_categories_keeps_the_model_small():
    knobs = {"backend": ["vllm"], "encoder": [f"encoder-{index}" for index in range(2000)]}
    sampler = make_branch_sampler(_branch(knob_choices=knobs), study_id="s", algorithm="pool_gp")
    assert sampler._features.dim < 50
    codes = sampler._features(np.arange(2000))
    assert len(np.unique(codes, axis=0)) == 2000


def test_long_searches_fit_a_bounded_number_of_results(monkeypatch):
    sizes = []
    fit = _GaussianProcess.fit

    def record(self, x, y, **kwargs):
        sizes.append(len(x))
        return fit(self, x, y, **{**kwargs, "iterations": 1, "restarts": 0})

    monkeypatch.setattr(_GaussianProcess, "fit", record)
    branch = _branch(float_ranges={"kv_load_ratio": (0.0, 1.0)})
    sampler = make_branch_sampler(branch, study_id="s", algorithm="pool_gp", first_batch_size=512)

    def metrics(suggestion):
        return {"objective": _score(suggestion)} if suggestion.parallel_config.replicas > 1 else None

    asked = _run(sampler, 1536, metrics, batch=512)
    assert len({_identity(s) for s in asked}) == 1536
    assert max(sizes) == _MAX_ROWS
