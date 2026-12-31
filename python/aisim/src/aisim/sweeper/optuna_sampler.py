# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``algorithm: optuna``: Optuna's tree-structured Parzen estimator (TPE) over the legal configurations.

TPE proposes parameters independently of which topologies exist, so on a deployment search space most of
its candidates are illegal or already used. They are dropped before TPE ranks its candidates; asking again
for a whole new trial instead takes minutes per search.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import fields
from typing import Any

import numpy as np

from .afd_parallel import AFDTopology
from .config_pool import MAX_EXCESS, PoolArm, PoolBranchSampler, is_number, worker_roles
from .replay import canonical_json
from .search_space import BranchSpace

# Bounds on the work for one suggestion; after that a random new configuration takes the slot.
_TRIALS_PER_PICK = 10
_CANDIDATE_ROUNDS = 8


def _import_optuna() -> Any:
    try:
        import optuna
    except ImportError as exc:
        raise ImportError(
            "optimizer.algorithm 'optuna' requires the optuna extra. Run `python -m pip install 'aisim[optuna]'`."
        ) from exc
    return optuna


def _make_sampler(optuna: Any, usable: Callable[[dict[str, Any]], bool], seed: int) -> Any:
    """TPE whose candidates are restricted to those that ``usable`` accepts."""
    from optuna.samplers._tpe.parzen_estimator import _ParzenEstimator

    # With group=True, conditional parameters are sampled after the common ones, which are kept here.
    chosen: dict[str, Any] = {}

    class Estimator(_ParzenEstimator):
        def sample(self, rng: np.random.RandomState, size: int) -> dict[str, np.ndarray]:
            drawn = batch = super().sample(rng, size)
            kept: list[dict[str, np.ndarray]] = []
            found = 0
            for _ in range(_CANDIDATE_ROUNDS):
                columns = {
                    name: [distribution.to_external_repr(value) for value in batch[name].tolist()]
                    for name, distribution in self._search_space.items()
                }
                rows = (dict(zip(columns, row, strict=True)) for row in zip(*columns.values(), strict=True))
                mask = np.array([usable({**chosen, **row}) for row in rows])
                kept.append({name: column[mask] for name, column in batch.items()})
                found += int(mask.sum())
                if found >= size:
                    break
                batch = super().sample(rng, 4 * size)
            if not found:
                return drawn
            return {name: np.concatenate([part[name] for part in kept])[:size] for name in drawn}

    class Sampler(optuna.samplers.TPESampler):
        def before_trial(self, study: Any, trial: Any) -> None:
            chosen.clear()
            super().before_trial(study, trial)

        def _sample(self, study: Any, trial: Any, search_space: dict[str, Any]) -> dict[str, Any]:
            params = super()._sample(study, trial, search_space)
            chosen.update(params)
            return params

    with warnings.catch_warnings():
        # multivariate and group are marked experimental.
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        # The shared initial design replaces TPE's own random start.
        sampler = Sampler(seed=seed, n_startup_trials=1, multivariate=True, group=True, constant_liar=True)
    sampler._parzen_estimator_cls = Estimator
    return sampler


def _role_parameters(role: Any) -> dict[str, Any]:
    """A worker shape as one label, and how many of it run as numbers."""
    if isinstance(role, AFDTopology):
        counts = {"a_nodes": role.n_a_nodes, "f_nodes": role.n_f_nodes}
        rest = {f.name: getattr(role, f.name) for f in fields(role) if f.name not in {"n_a_nodes", "n_f_nodes"}}
        return {"shape": canonical_json(rest), **counts}
    return {"shape": canonical_json(role.shape), "replicas": role.replicas}


def _pair_parameters(pair: tuple[str, Any]) -> dict[str, Any]:
    backend, config = pair
    return {
        "topology::backend": backend,
        **{
            f"topology::{prefix}{name}": value
            for prefix, role in worker_roles(config).items()
            for name, value in _role_parameters(role).items()
        },
    }


class OptunaBranchSampler(PoolBranchSampler):
    """One Optuna study per branch, with conditional knobs as conditional parameters."""

    def __init__(self, branch: BranchSpace, *, objectives: list[tuple[str, bool]] | None, seed: int) -> None:
        self._optuna = optuna = _import_optuna()
        super().__init__(branch, objectives=objectives, seed=seed)
        self._space: dict[str, Any] = {}
        self._add_topologies()
        self._add_knobs()
        self._batch: list[int] = []
        self._pending: dict[int, Any] = {}
        self._used: dict[tuple[str, ...], tuple[set[int], Counter]] = {}
        tpe = _make_sampler(optuna, self._usable, int(self._rng.integers(2**31)))
        # Creating a study logs a line.
        verbosity = optuna.logging.get_verbosity()
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        try:
            self._study = optuna.create_study(directions=["maximize"] * len(self._names), sampler=tpe)
        finally:
            optuna.logging.set_verbosity(verbosity)

    def _add_topologies(self) -> None:
        arms: dict[int, list[PoolArm]] = {}
        for arm in self.pool.arms:
            arms.setdefault(id(arm.topologies), []).append(arm)
        self._pair_parameters: dict[tuple[str, Any], dict[str, Any]] = {}
        self._arms_of: dict[tuple[str, Any], list[PoolArm]] = {}
        for shared in arms.values():
            for pair in shared[0].topologies.pairs:
                self._pair_parameters.setdefault(pair, _pair_parameters(pair))
                # Most pools have one list of topologies, so the arms of a pair are one shared list.
                self._arms_of[pair] = self._arms_of[pair] + shared if pair in self._arms_of else shared
        distributions = self._optuna.distributions
        for name in dict.fromkeys(name for params in self._pair_parameters.values() for name in params):
            # A pool that mixes worker types has counts that only one of them uses.
            values = [params.setdefault(name, 1) for params in self._pair_parameters.values()]
            if len(set(values)) == 1:
                continue
            if all(map(is_number, values)):
                self._space[name] = distributions.IntDistribution(1, max(values), log=True)
            else:
                self._space[name] = distributions.CategoricalDistribution(sorted(set(values)))
        self._topology_names = tuple(self._space)
        self._pair_of = {
            tuple(params[name] for name in self._topology_names): pair for pair, params in self._pair_parameters.items()
        }

    def _add_knobs(self) -> None:
        domains: dict[str, dict[str, Any]] = {}
        self._digits: dict[int, dict[str, dict[str, int]]] = {}
        for arm in self.pool.arms:
            digits = self._digits[arm.offset] = {}
            for name, values in arm.knobs:
                keys = [canonical_json(value) for value in values]
                digits[name] = {key: digit for digit, key in enumerate(keys)}
                domains.setdefault(name, {}).update(zip(keys, values, strict=True))
        distributions = self._optuna.distributions
        # Numbers are searched by rank, everything else by its JSON text.
        self._ranked: dict[str, list[str]] = {}
        for name, domain in domains.items():
            if len(domain) == 1:
                continue
            if all(map(is_number, domain.values())):
                self._ranked[name] = sorted(domain, key=lambda key, values=domain: (values[key], key))
                self._space[name] = distributions.IntDistribution(0, len(domain) - 1)
            else:
                self._space[name] = distributions.CategoricalDistribution(sorted(domain))

    def _suggest(self, trial: Any, name: str) -> Any:
        distribution = self._space[name]
        if hasattr(distribution, "choices"):
            return trial.suggest_categorical(name, distribution.choices)
        return trial.suggest_int(name, distribution.low, distribution.high, log=distribution.log)

    def _digit(self, arm: PoolArm, name: str, value: Any) -> int | None:
        """Position of a parameter value among the arm's values of that knob."""
        key = self._ranked[name][value] if name in self._ranked else value
        return self._digits[arm.offset].get(name, {}).get(key)

    def _resolve(self, trial: Any) -> int | None:
        """Suggest every parameter of a trial. Returns the point it stands for, or ``None`` if it is not legal."""
        pair = self._pair_of.get(tuple(self._suggest(trial, name) for name in self._topology_names))
        if pair is None:
            return None
        arms = self._arms_of[pair]
        while len(arms) > 1:
            # A knob with one value per arm tells the arms apart, such as the selector of conditional knobs.
            first, *others = (self._digits[arm.offset] for arm in arms)
            selector = next(
                (
                    name
                    for name in first
                    if all(len(digits.get(name, ())) == 1 for digits in (first, *others))
                    and any(digits[name].keys() != first[name].keys() for digits in others)
                ),
                None,
            )
            if selector is None:
                break
            value = self._suggest(trial, selector)
            arms = [arm for arm in arms if self._digit(arm, selector, value) is not None]
        if not arms:
            return None
        arm = arms[0]
        point = arm.offset + arm.topologies.index[pair] * arm.grid
        for (name, values), stride in zip(arm.knobs, arm.strides, strict=True):
            if len(values) > 1:
                digit = self._digit(arm, name, self._suggest(trial, name))
                if digit is None:
                    return None
                point += digit * stride
        return point

    def _usable(self, params: dict[str, Any]) -> bool:
        """Whether a configuration with these parameters, which may be a part of all, is still unused."""
        if not params.keys() >= set(self._topology_names):
            return True
        pair = self._pair_of.get(tuple(params[name] for name in self._topology_names))
        arms = self._arms_of.get(pair, [])
        left = 0
        for arm in arms:
            count = 1
            for name, values in arm.knobs:
                if name not in params:
                    count *= len(values)
                # One value is fixed by the topology, unless it tells the arms of the topology apart.
                elif len(values) > 1 or len(arms) > 1:
                    count *= self._digit(arm, name, params[name]) is not None
            left += count
        return left > 0 and left > self._count_used(params)

    def _count_used(self, params: dict[str, Any]) -> int:
        names = tuple(sorted(params))
        counted, counter = self._used.setdefault(names, (set(), Counter()))
        for point in self._asked.union(self._batch) - counted:
            known = self._parameters(point).params
            counter[tuple(known.get(name) for name in names)] += 1
            counted.add(point)
        return counter[tuple(params[name] for name in names)]

    def _parameters(self, point: int) -> Any:
        """A trial with the parameters of a known point."""
        index, pair, knob = self.pool.locate(point)
        arm = self.pool.arms[index]
        known = dict(self._pair_parameters[arm.topologies.pairs[pair]])
        for (name, values), stride in zip(arm.knobs, arm.strides, strict=True):
            key = canonical_json(values[knob // stride % len(values)])
            known[name] = self._ranked[name].index(key) if name in self._ranked else key
        trial = self._optuna.trial.FixedTrial(known)
        self._resolve(trial)
        return trial

    def _ask(self) -> int | None:
        for _ in range(_TRIALS_PER_PICK):
            trial = self._study.ask()
            point = self._resolve(trial)
            if point is not None and point not in self._asked and point not in self._batch:
                self._pending[point] = trial
                return point
            self._study.tell(trial, state=self._optuna.trial.TrialState.FAIL)
        return None

    def _propose(self, count: int) -> list[int]:
        self._batch = []
        while len(self._batch) < count:
            point = self._ask()
            self._batch += self._design(1, self._batch) if point is None else [point]
        return self._batch

    def _tell(self, point: int) -> None:
        values = self._observed[point]
        # Optuna ranks infeasible trials by their violation; their values only have to be valid numbers.
        violation = 0.0 if self._feasible(values) else self._excess.get(point, MAX_EXCESS)
        values = np.nan_to_num(values).tolist()
        trial = self._pending.pop(point, None)
        if trial is not None:
            trial.set_constraint("violation", violation)
            self._study.tell(trial, values)
            return
        known = self._parameters(point)
        self._study.add_trial(
            self._optuna.trial.create_trial(
                params=known.params,
                distributions=known.distributions,
                values=values,
                constraints={"violation": violation},
            )
        )
