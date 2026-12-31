# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The legal configurations of a branch as one integer index, and a sampler base that picks from it.

A :class:`ConfigPool` numbers every legal ``backend/topology pair x knob value`` combination without
storing them. Optimizers built on it can only suggest configurations that the enumerator accepted, and
never suggest one twice, so no trial is spent on a projected or repeated candidate.

A float range, or an integer range too wide to list, is searched on a grid of values that is even on the
range's own scale.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain, cycle
from typing import Any

import numpy as np

from .parallel_enum import DisaggParallelConfig
from .replay import canonical_json
from .sampler import Suggestion, _expand_conditional_arms, legal_pairs
from .search_space import BranchSpace, IntegerRangeUnion

# Grid values per range. The finer grids are for small spaces, which the first one would exhaust too early.
_RANGE_LEVELS = (41, 161, 641)
_MIN_POOL = 4096
# Random configurations before an optimizer has enough results to learn from.
_INITIAL_DESIGN = 16
# Distances to a strict SLA that are enough to start earlier when most candidates miss it.
_INITIAL_DISTANCES = 6
# Latency misses beyond exp(1.5) times the limit are equally hopeless. A failed replay counts as one.
MAX_EXCESS = 1.5


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def worker_roles(config: Any) -> dict[str, Any]:
    """The worker pools of a topology, by name prefix."""
    if isinstance(config, DisaggParallelConfig):
        return {"prefill_": config.prefill, "decode_": config.decode}
    return {"": config}


def _float_grid(low: float, high: float, logarithmic: bool, levels: int) -> list[float]:
    return (np.geomspace if logarithmic else np.linspace)(low, high, levels if low < high else 1).tolist()


def _integer_grid(bounds: tuple[int, int] | IntegerRangeUnion, logarithmic: bool, levels: int) -> list[int]:
    if isinstance(bounds, IntegerRangeUnion):
        if len(bounds) <= levels:
            return list(bounds)
        picks = [bounds[bounds.index_at_fraction(index / (levels - 1), logarithmic)] for index in range(levels)]
        return sorted({*picks, bounds[-1]})
    low, high = bounds
    if high - low < levels:
        return list(range(low, high + 1))
    return sorted({round(value) for value in _float_grid(low, high, logarithmic, levels)})


class Topologies:
    """Legal backend/topology pairs, shared by the arms that differ only in their knobs."""

    def __init__(self, branch: BranchSpace) -> None:
        self.pairs = legal_pairs(branch)
        self.index = {pair: position for position, pair in enumerate(self.pairs)}


@dataclass(frozen=True)
class PoolArm:
    """One conditional arm: a block of ``len(pairs) * grid`` consecutive points."""

    topologies: Topologies
    knobs: tuple[tuple[str, list[Any]], ...]
    strides: tuple[int, ...]
    grid: int
    offset: int

    @property
    def size(self) -> int:
        return len(self.topologies.pairs) * self.grid


class ConfigPool:
    def __init__(self, branch: BranchSpace) -> None:
        self.branch = branch
        flat = [arm for _, arm in _expand_conditional_arms(branch)]
        shared: dict[Any, Topologies] = {}
        topologies = []
        for arm in flat:
            key = id(arm.parallel_configs), tuple(arm.knob_choices["backend"])
            if key not in shared:
                shared[key] = Topologies(arm)
            topologies.append(shared[key])
        for levels in _RANGE_LEVELS:
            self.arms: list[PoolArm] = []
            self.size = 0
            for arm, pairs in zip(flat, topologies, strict=True):
                self._add_arm(arm, pairs, levels)
            if self.size >= _MIN_POOL:
                break
        if not self.size:
            raise ValueError("search has no feasible configuration in the requested domains")
        # Python integers past 64 bits keep the index exact in very large spaces.
        self.dtype: Any = np.int64 if self.size < 2**63 else object
        self._offsets = np.array([arm.offset for arm in self.arms], self.dtype)

    def _add_arm(self, arm: BranchSpace, topologies: Topologies, levels: int) -> None:
        knobs = [
            # JSON identity preserves distinct bool/int/float and structured choices.
            (name, list({canonical_json(value): value for value in choices}.values()))
            for name, choices in arm.knob_choices.items()
            if name != "backend"
        ]
        for name, (low, high) in arm.float_ranges.items():
            knobs.append((name, _float_grid(low, high, name in arm.log_float_ranges, levels)))
        for name, bounds in arm.integer_ranges.items():
            knobs.append((name, _integer_grid(bounds, name in arm.log_integer_ranges, levels)))
        strides, grid = [], 1
        for _, values in reversed(knobs):
            strides.append(grid)
            grid *= len(values)
        if grid and topologies.pairs:
            self.arms.append(PoolArm(topologies, tuple(knobs), tuple(reversed(strides)), grid, self.size))
            self.size += self.arms[-1].size

    def arm_indices(self, points: np.ndarray | int) -> np.ndarray:
        return np.searchsorted(self._offsets, points, side="right") - 1

    def locate(self, point: int) -> tuple[int, int, int]:
        """Arm index, pair index and knob index of a point."""
        arm_index = int(self.arm_indices(point))
        arm = self.arms[arm_index]
        return arm_index, *divmod(int(point) - arm.offset, arm.grid)

    def suggestion(self, point: int) -> Suggestion:
        arm_index, pair, knob_index = self.locate(point)
        arm = self.arms[arm_index]
        backend, config = arm.topologies.pairs[pair]
        selection = {"deployment_mode": self.branch.deployment_mode, "backend": backend}
        for (name, values), stride in zip(arm.knobs, arm.strides, strict=True):
            selection[name] = values[knob_index // stride % len(values)]
        return Suggestion(selection=selection, parallel_config=config, handle=int(point))


class PoolBranchSampler:
    """Ask/tell state shared by the optimizers that pick points of a :class:`ConfigPool`.

    A subclass implements ``_propose`` and may override ``_tell``. A candidate that timed out or was
    refused by the host is tried once more. An ask has one retry, or more when no new points are left.
    """

    def __init__(self, branch: BranchSpace, *, objectives: list[tuple[str, bool]] | None, seed: int) -> None:
        self.branch = branch
        self.pool = ConfigPool(branch)
        self._names = [name for name, _ in objectives] if objectives else ["objective"]
        self._signs = np.array([1.0 if maximize else -1.0 for _, maximize in objectives or [("objective", True)]])
        self._rng = np.random.default_rng(seed)
        self._asked: set[int] = set()
        # Objectives with "higher is better"; NaN marks an infeasible or failed candidate.
        self._observed: dict[int, np.ndarray] = {}
        # Log of the worst latency over its strict limit, for the results that have one.
        self._excess: dict[int, float] = {}
        self._retries: deque[int] = deque()
        self._retried: set[int] = set()
        self._retry_turn = True
        self._pair_order = [cycle(self._rng.permutation(len(arm.topologies.pairs)).tolist()) for arm in self.pool.arms]
        # Between "arms are equal" and "configurations are equal", so that a small arm is not forgotten.
        weights = np.array([math.log2(1 + arm.grid) for arm in self.pool.arms])
        self._arm_weights = weights / weights.sum()

    @property
    def exhausted(self) -> bool:
        return len(self._asked) >= self.pool.size and not self._retries

    def suggest(self, count: int) -> list[Suggestion]:
        picks: list[int] = []
        unseen = self.pool.size - len(self._asked)
        # One slot alternates between retries and new points, so neither can starve the other.
        if count > 0 and self._retries and (count > 1 or self._retry_turn or not unseen):
            picks.append(self._retries.popleft())
        self._retry_turn = not picks
        fresh = min(count - len(picks), unseen)
        if fresh > 0:
            new = self._propose(fresh) if self._can_learn() else self._design(fresh)
            self._asked.update(new)
            picks += new
        while self._retries and len(picks) < count:
            picks.append(self._retries.popleft())
        return [self.pool.suggestion(point) for point in picks]

    def _can_learn(self) -> bool:
        feasible = sum(self._feasible(values) for values in self._observed.values())
        if len(self._observed) >= _INITIAL_DESIGN and feasible >= 2:
            return True
        # The Sweeper ends a branch that finds too few feasible candidates, so do not wait for them.
        return len(self._excess) >= _INITIAL_DISTANCES and 2 * feasible < len(self._observed)

    def observe_sla_excess(self, suggestion: Suggestion, excess: float) -> None:
        """Log of the worst latency over its strict limit; 0 or less meets every limit. Reported before the result."""
        self._excess[suggestion.handle] = excess

    def observe(self, suggestion: Suggestion, metrics: dict[str, float]) -> None:
        self._observed[suggestion.handle] = self._signs * np.array([metrics[name] for name in self._names], float)
        self._tell(suggestion.handle)

    def observe_infeasible(self, suggestion: Suggestion, reason: str) -> None:
        del reason
        self._observed[suggestion.handle] = np.full(len(self._names), np.nan)
        if suggestion.handle not in self._retries:
            self._tell(suggestion.handle)

    def retry(self, suggestion: Suggestion) -> None:
        """Queue one more attempt; until it reports, the point counts as infeasible."""
        if suggestion.handle not in self._retried:
            self._retried.add(suggestion.handle)
            self._retries.append(suggestion.handle)

    @staticmethod
    def _feasible(values: np.ndarray) -> bool:
        return bool(np.isfinite(values).all())

    def _tell(self, point: int) -> None:
        """Called with the final result of a point."""

    def _propose(self, count: int) -> list[int]:
        raise NotImplementedError

    def _below(self, bound: int) -> int:
        """A uniform integer in ``[0, bound)``, also past 64 bits."""
        if bound < 2**63:
            return int(self._rng.integers(bound))
        return int.from_bytes(self._rng.bytes(bound.bit_length() // 8 + 9), "little") % bound

    def _random_points(self, count: int, *, by_arm: bool = False) -> np.ndarray:
        """Random points of the whole space; ``by_arm`` uses the arm weights instead of the arm sizes."""
        sizes = np.array([float(arm.size) for arm in self.pool.arms])
        arms = self._rng.choice(len(sizes), count, p=self._arm_weights if by_arm else sizes / sizes.sum())
        points = [self.pool.arms[arm].offset + self._below(self.pool.arms[arm].size) for arm in arms]
        return np.array(points, self.pool.dtype)

    def _design(self, count: int, taken: tuple[int, ...] | list[int] = ()) -> list[int]:
        """New points that visit every topology of an arm once before any repeats, with random knobs."""
        picks: list[int] = []
        if count <= 0:
            return picks
        # When almost every point has been used, go through what is left.
        for point in chain(self._draws(400 * count), range(self.pool.size)):
            if point not in self._asked and point not in picks and point not in taken:
                picks.append(point)
                if len(picks) == count:
                    break
        return picks

    def _draws(self, count: int) -> Iterator[int]:
        for _ in range(count):
            index = int(self._rng.choice(len(self.pool.arms), p=self._arm_weights))
            arm = self.pool.arms[index]
            yield arm.offset + next(self._pair_order[index]) * arm.grid + self._below(arm.grid)
