# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``algorithm: pool_gp``: Bayesian optimization over the pool of legal configurations.

A Gaussian process predicts each objective from the features of the configuration that was replayed.
The next batch is chosen among legal configurations that have not been suggested yet, so the acquisition
function never has to be projected onto a valid topology. Runs on NumPy and SciPy only.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import fields
from typing import Any

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr

from .afd_parallel import AFDTopology
from .config_pool import MAX_EXCESS, ConfigPool, PoolBranchSampler, is_number, worker_roles
from .replay import canonical_json
from .search_space import BranchSpace

# Random candidates scored per ask, besides neighbours of the best results. A smaller space is scored completely.
_CANDIDATES = 12_000
# Values of one knob that count as its neighbours. The default grid of a range has fewer.
_MAX_STEPS = 64
# Slots per batch of 16 that do not follow the model: random points, and neighbours of the best results.
_RANDOM_SLOTS, _NEIGHBOUR_SLOTS = 2, 3
# Categories of one scalar knob with a feature each. More of them share random 32-bit codes. Fields of
# structured choices always get one feature per value.
_MAX_ONE_HOT = 64
# Results a model is fitted on. The cost grows with the cube of this number.
_MAX_ROWS = 800
# Lowest probability of feasibility, so a wrong model cannot exclude a region for good. Ten times lower
# when it is predicted from the distance to the limits.
_FEASIBILITY_FLOOR = 0.02


def _role_columns(prefix: str, role: Any) -> dict[str, float]:
    if isinstance(role, AFDTopology):
        columns = {}
        for item in fields(role):
            value = getattr(role, item.name)
            if is_number(value):
                columns[prefix + item.name] = math.log2(value) if value > 0 else 0.0
            else:
                columns[f"{prefix}{item.name}={value}"] = 1.0
        return {**columns, f"{prefix}gpus": math.log2(role.total_gpus)}
    shape = role.shape
    names = ("tp", "dp", "moe_tp", "moe_ep", "pp")
    return {
        **{prefix + name: math.log2(getattr(shape, name)) for name in names},
        f"{prefix}replicas": math.log2(role.replicas),
        f"{prefix}gpus": math.log2(role.total_gpus),
    }


def _pair_columns(backend: str, config: Any, backends: list[str]) -> dict[str, float]:
    row = {f"backend={name}": float(backend == name) for name in backends[1:]}
    roles = worker_roles(config)
    for prefix, role in roles.items():
        row |= _role_columns(prefix, role)
    if len(roles) > 1:
        row["prefill_share"] = math.log2(config.prefill.total_gpus / config.decode.total_gpus)
        row["total_gpus"] = math.log2(config.total_gpus)
    return row


def _knob_matrix(values: list[Any]) -> np.ndarray:
    """Numbers by rank, structured choices by field, everything else one-hot."""
    count = len(values)
    if count == 1:
        return np.zeros((1, 0))
    if all(isinstance(value, dict) for value in values):
        blocks = []
        for name in sorted({name for value in values for name in value}):
            column = [value.get(name) for value in values]
            known = list({canonical_json(value): value for value in column if value is not None}.values())
            if all(map(is_number, known)):
                known.sort()
                top = max(len(known) - 1, 1)
                blocks.append([[0.5 if value is None else bisect_left(known, value) / top] for value in column])
                blocks.append([[float(value is None)] for value in column])
            else:
                keys = sorted({canonical_json(value) for value in column})
                blocks.append([[float(canonical_json(value) == key) for key in keys[1:]] for value in column])
        matrix = np.hstack(blocks)
        return matrix[:, np.ptp(matrix, axis=0) > 0]
    if all(map(is_number, values)):
        return np.searchsorted(sorted(values), values)[:, None] / (count - 1)
    if count > _MAX_ONE_HOT:
        return np.random.default_rng(count).integers(0, 2, (count, 32)).astype(float)
    return np.eye(count)[:, 1:] if count == 2 else np.eye(count)


class _Features:
    """Feature rows of pool points. A knob that an arm does not have gets a neutral value."""

    def __init__(self, pool: ConfigPool) -> None:
        self._pool = pool
        shared = list({id(arm.topologies): arm.topologies for arm in pool.arms}.values())
        backends = sorted({backend for topologies in shared for backend, _ in topologies.pairs})
        rows = [_pair_columns(*pair, backends) for topologies in shared for pair in topologies.pairs]
        columns = dict.fromkeys(name for row in rows for name in row)
        matrix = np.array([[row.get(name, 0.0) for name in columns] for row in rows])
        matrix = matrix[:, np.ptp(matrix, axis=0) > 0]
        matrix = (matrix - matrix.min(0)) / np.ptp(matrix, axis=0)
        parts = np.split(matrix, np.cumsum([len(topologies.pairs) for topologies in shared])[:-1])
        by_id = {id(topologies): part for topologies, part in zip(shared, parts, strict=True)}
        self.pairs = [by_id[id(arm.topologies)] for arm in pool.arms]
        domains: dict[str, dict[str, Any]] = {}
        for arm in pool.arms:
            for name, values in arm.knobs:
                domains.setdefault(name, {}).update({canonical_json(value): value for value in values})
        self.dim = matrix.shape[1]
        self._slots: dict[str, slice] = {}
        codes: dict[str, dict[str, np.ndarray]] = {}
        for name, domain in domains.items():
            matrix = _knob_matrix(list(domain.values()))
            codes[name] = dict(zip(domain, matrix, strict=True))
            self._slots[name] = slice(self.dim, self.dim + matrix.shape[1])
            self.dim += matrix.shape[1]
        self._tables = [
            [np.array([codes[name][canonical_json(value)] for value in values]) for name, values in arm.knobs]
            for arm in pool.arms
        ]
        self._neutral = np.zeros(self.dim)
        for slot in self._slots.values():
            if slot.stop - slot.start == 1:
                self._neutral[slot] = 0.5

    def __call__(self, points: np.ndarray) -> np.ndarray:
        rows = np.tile(self._neutral, (len(points), 1))
        arms = self._pool.arm_indices(points)
        for index in np.unique(arms):
            arm, where = self._pool.arms[index], np.flatnonzero(arms == index)
            local = points[where] - arm.offset
            pair, knob = local // arm.grid, local % arm.grid
            matrix = self.pairs[index]
            rows[where[:, None], np.arange(matrix.shape[1])] = matrix[pair.astype(np.int64)]
            for (name, values), stride, table in zip(arm.knobs, arm.strides, self._tables[index], strict=True):
                rows[where, self._slots[name]] = table[(knob // stride % len(values)).astype(np.int64)]
        return rows


def _squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2.0 * a @ b.T, 0.0)


class _GaussianProcess:
    """Matern-3/2 kernel with one length scale per feature, fitted by maximum a posteriori.

    The log-normal length-scale prior grows with the dimension, which keeps the model usable when there
    are more features than results.
    """

    def __init__(self, dim: int, rng: np.random.Generator) -> None:
        self._dim, self._rng = dim, rng
        self._prior_mean = math.sqrt(2.0) + 0.5 * math.log(max(dim, 1))
        self._prior_sd = math.sqrt(3.0)
        # Logs of: length scales, signal variance, noise variance.
        self._theta = self._start(np.full(dim, self._prior_mean - 1.0))

    @staticmethod
    def _start(scales: np.ndarray) -> np.ndarray:
        return np.r_[scales, 0.0, math.log(1e-3)]

    def _loss(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        """Negative log posterior of the hyperparameters and its gradient."""
        dim = self._dim
        signal, noise = math.exp(theta[dim]), math.exp(theta[dim + 1])
        scaled = x / np.exp(theta[:dim])
        root = math.sqrt(3.0) * np.sqrt(_squared_distances(scaled, scaled))
        decay = np.exp(-root)
        kernel = signal * ((1.0 + root) * decay)
        try:
            factor = cholesky(kernel + (noise + 1e-8) * np.eye(len(x)), lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(theta)
        alpha = cho_solve((factor, True), y, check_finite=False)
        inverse = cho_solve((factor, True), np.eye(len(x)), check_finite=False)
        outer = np.outer(alpha, alpha) - inverse
        gradient = np.zeros_like(theta)
        base = outer * (signal * (3.0 * decay))
        gradient[:dim] = base.sum(1) @ (scaled * scaled) - ((base @ scaled) * scaled).sum(0)
        gradient[dim] = 0.5 * (outer * kernel).sum()
        gradient[dim + 1] = 0.5 * noise * np.trace(outer)
        loss = 0.5 * y @ alpha + np.log(np.diag(factor)).sum()
        z = (theta[:dim] - self._prior_mean) / self._prior_sd
        z_noise = (theta[dim + 1] - math.log(1e-3)) / 2.0
        loss += 0.5 * (z @ z + theta[dim] ** 2 + z_noise * z_noise)
        gradient = -gradient
        gradient[:dim] += z / self._prior_sd
        gradient[dim] += theta[dim]
        gradient[dim + 1] += z_noise / 2.0
        return loss, gradient

    def fit(self, x: np.ndarray, y: np.ndarray, *, restarts: int, iterations: int) -> None:
        bounds = [(math.log(0.02), math.log(100.0))] * self._dim + [(-4.0, 4.0), (math.log(1e-6), math.log(0.5))]
        low, high = np.array(bounds).T
        starts = [self._theta]
        starts += [self._start(self._rng.normal(self._prior_mean - 1.0, 1.0, self._dim)) for _ in range(restarts)]
        results = [
            minimize(
                self._loss,
                np.clip(start, low, high),
                args=(x, y),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": iterations},
            )
            for start in starts
        ]
        self._theta = min(results, key=lambda result: result.fun).x
        self._inverse_scales = np.exp(-self._theta[: self._dim])
        self.signal, self.noise = math.exp(self._theta[self._dim]), math.exp(self._theta[self._dim + 1])
        self._x, self._y = x, y
        kernel = self.covariance(x, x)
        kernel[np.diag_indices(len(x))] += self.noise + 1e-8
        self._factor = cholesky(kernel, lower=True, check_finite=False)

    def covariance(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        root = math.sqrt(3.0) * np.sqrt(_squared_distances(a * self._inverse_scales, b * self._inverse_scales))
        return self.signal * ((1.0 + root) * np.exp(-root))

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mean, variance, and the whitened covariance with the training rows."""
        whitened = solve_triangular(self._factor, self.covariance(self._x, x), lower=True, check_finite=False)
        mean = whitened.T @ solve_triangular(self._factor, self._y, lower=True, check_finite=False)
        return mean, np.maximum(self.signal - (whitened * whitened).sum(0), 1e-10), whitened


class _Posterior:
    """Predictions of one objective for the candidates, updated after each pick of a batch."""

    def __init__(self, gp: _GaussianProcess, x: np.ndarray, y: np.ndarray, candidates: np.ndarray, *, refit: bool):
        self._mean, self._sd = y.mean(), y.std() + 1e-9
        self._gp, self._candidates = gp, candidates
        gp.fit(x, (y - self._mean) / self._sd, restarts=int(refit), iterations=50 if refit else 20)
        mean, self._variance, self._whitened = gp.predict(candidates)
        self.mean = mean * self._sd + self._mean

    @property
    def sd(self) -> np.ndarray:
        return np.sqrt(self._variance) * self._sd

    def assume(self, index: int) -> float:
        """Condition on the predicted value of a pick before choosing the next one."""
        covariance = self._gp.covariance(self._candidates[index : index + 1], self._candidates)[0]
        row = covariance - self._whitened[:, index] @ self._whitened
        row /= math.sqrt(self._variance[index] + self._gp.noise)
        self._variance = np.maximum(self._variance - row * row, 1e-10)
        self._whitened = np.vstack([self._whitened, row])
        return self.mean[index]


def _log_expected_improvement(u: np.ndarray) -> np.ndarray:
    """``log(u * Phi(u) + phi(u))``, accurate far below the best result."""
    result = np.empty_like(u)
    near = u > -5.0
    v = u[near]
    result[near] = np.log(v * ndtr(v) + np.exp(-0.5 * v * v) / math.sqrt(2 * math.pi))
    v = u[~near]
    result[~near] = -0.5 * v * v - 0.5 * math.log(2 * math.pi) - 2.0 * np.log(-v)
    return result


def _front(values: np.ndarray) -> np.ndarray:
    """Indices of the non-dominated rows (higher is better)."""
    dominated = [((values >= row).all(1) & (values > row).any(1)).any() for row in values]
    return np.flatnonzero(~np.array(dominated, bool))


def _hypervolume_gain(values: np.ndarray, front: np.ndarray) -> np.ndarray:
    """How much each row adds to the area dominated by ``front`` (two objectives)."""
    reference = front.min(0) - 0.1 * (np.ptp(front, axis=0) + 1e-9)
    steps = front[_front(front)]
    steps = steps[np.argsort(-steps[:, 0])]
    right = np.r_[np.inf, steps[:, 0]]
    left = np.r_[steps[:, 0], reference[0]]
    floor = np.r_[reference[1], steps[:, 1]]
    gain = np.zeros(len(values))
    for upper, lower, base in zip(right, left, floor, strict=True):
        gain += np.clip(np.minimum(values[:, 0], upper) - lower, 0, None) * np.clip(values[:, 1] - base, 0, None)
    return gain


class PoolGPBranchSampler(PoolBranchSampler):
    """Gaussian-process search over one branch, conditional knobs included, with a single model."""

    def __init__(
        self,
        branch: BranchSpace,
        *,
        objectives: list[tuple[str, bool]] | None = None,
        seed: int = 42,
        batch_size: int | None = None,
    ) -> None:
        super().__init__(branch, objectives=objectives, seed=seed)
        self._features = _Features(self.pool)
        self._batch_size = batch_size or 16
        self._random_credit = self._neighbour_credit = 0.0
        self._models = [_GaussianProcess(self._features.dim, self._rng) for _ in self._names]
        self._feasibility_model = _GaussianProcess(self._features.dim, self._rng)
        self._near_pairs: dict[tuple[int, int], np.ndarray] = {}

    def _neighbours(self, point: int) -> np.ndarray:
        """One knob changed, a similar topology with the same knobs, or the same topology in another arm."""
        index, pair, knob = self.pool.locate(point)
        arm = self.pool.arms[index]
        blocks = []
        for (_, values), stride in zip(arm.knobs, arm.strides, strict=True):
            digit, digits = int(knob // stride % len(values)), np.arange(len(values))
            if len(digits) > _MAX_STEPS:
                near = digits[max(0, digit - _MAX_STEPS // 4) : digit + _MAX_STEPS // 4]
                digits = np.union1d(near, self._rng.choice(digits, _MAX_STEPS // 2, replace=False))
            blocks.append(point + (digits.astype(self.pool.dtype) - digit) * stride)
        key = id(arm.topologies), pair
        if key not in self._near_pairs:
            matrix = self._features.pairs[index]
            distance = ((matrix - matrix[pair]) ** 2).sum(1)
            self._near_pairs[key] = np.argsort(distance, kind="stable")[1:25].astype(self.pool.dtype)
        blocks.append(arm.offset + self._near_pairs[key] * arm.grid + knob)
        others = range(len(self.pool.arms))
        if len(others) > 64:
            others = self._rng.choice(len(others), 64, replace=False)
        for other in others:
            target = self.pool.arms[other]
            same = target.topologies.index.get(arm.topologies.pairs[pair])
            if other != index and same is not None:
                draws = [self._below(target.grid) for _ in range(4)]
                blocks.append(np.array([target.offset + same * target.grid + draw for draw in draws], self.pool.dtype))
        return np.concatenate(blocks)

    def _candidate_points(self, leaders: np.ndarray) -> np.ndarray:
        if self.pool.size <= _CANDIDATES:
            parts = [np.arange(self.pool.size)]
        else:
            parts = [self._random_points(_CANDIDATES // 3), self._random_points(_CANDIDATES // 6, by_arm=True)]
            for rank, leader in enumerate(map(int, leaders)):
                near = self._neighbours(leader)
                parts.append(near)
                if rank < 4:
                    # Two steps from the best results, and every topology with their knobs.
                    parts += [
                        self._neighbours(int(p)) for p in self._rng.choice(near, min(12, len(near)), replace=False)
                    ]
                    index, _, knob = self.pool.locate(leader)
                    arm = self.pool.arms[index]
                    pairs = np.arange(len(arm.topologies.pairs))
                    if len(pairs) > 1500:
                        pairs = self._rng.choice(len(pairs), 1500, replace=False)
                    parts.append(arm.offset + pairs.astype(self.pool.dtype) * arm.grid + knob)
        return np.setdiff1d(np.concatenate(parts), np.array(list(self._asked), self.pool.dtype))

    def _log_feasibility(
        self, points: np.ndarray, x: np.ndarray, feasible: np.ndarray, rows: np.ndarray, xc: np.ndarray, refit: bool
    ) -> np.ndarray | float:
        """Log probability that a candidate is feasible, from latency misses when the Sweeper reports them."""
        if feasible.all():
            return 0.0
        model = self._feasibility_model
        if self._excess:
            target = np.array([self._excess.get(int(point), math.nan) for point in points])
            target = np.where(np.isnan(target) & ~feasible, MAX_EXCESS, target)
            known = np.isfinite(target) & rows
            target = np.clip(target, -MAX_EXCESS, MAX_EXCESS)
            center, scale = target[known].mean(), target[known].std() + 1e-9
            model.fit(x[known], (target[known] - center) / scale, restarts=int(refit), iterations=40)
            mean, variance, _ = model.predict(xc)
            mean, variance = mean * scale + center, variance * scale * scale
            floor = _FEASIBILITY_FLOOR * 0.1
            return np.log(floor + (1 - floor) * ndtr(-mean / np.sqrt(variance + 1e-6)))
        target = np.where(feasible, 1.0, -1.0)
        center = 0.8 * target.mean()
        model.fit(x[rows], target[rows] - center, restarts=0, iterations=30)
        mean, variance, _ = model.predict(xc)
        probability = ndtr((mean + center) / np.sqrt(variance + 0.05))
        return np.log(_FEASIBILITY_FLOOR + (1 - _FEASIBILITY_FLOOR) * probability)

    def _scalarized(self, values: np.ndarray, front: np.ndarray) -> np.ndarray:
        """One objective as it is; several with random weights."""
        if values.shape[1] == 1:
            return values[:, 0]
        weights = self._rng.dirichlet(np.ones(values.shape[1]))
        low, high = front.min(0), front.max(0)
        unit = (values - low) / (high - low + 1e-9)
        return (weights * unit).min(1) + 0.05 * unit @ weights

    def _acquisition(self, posteriors: list[_Posterior], front: np.ndarray) -> np.ndarray:
        """Log expected improvement for one objective.

        For more, the log gain at an optimistic value: hypervolume for two, a randomly weighted score for
        three or more.
        """
        mean = np.stack([posterior.mean for posterior in posteriors], 1)
        sd = np.stack([posterior.sd for posterior in posteriors], 1)
        if len(posteriors) == 1:
            return _log_expected_improvement((mean[:, 0] - front[:, 0].max()) / sd[:, 0]) + np.log(sd[:, 0])
        upper = mean + self._rng.choice([0.5, 1.0, 1.8]) * sd
        if len(posteriors) == 2:
            gain = _hypervolume_gain(upper, front)
        else:
            both = self._scalarized(np.vstack([upper, front]), front)
            gain = both[: len(upper)] - both[len(upper) :].max()
        # Without any gain, keep a weak order by a random weighting.
        fallback = -800.0 + 1e-3 * (upper @ self._rng.dirichlet(np.ones(len(posteriors))))
        return np.where(gain > 0, np.log(np.maximum(gain, 1e-300)), fallback)

    def _slots(self, count: int) -> tuple[int, int]:
        """Random and neighbour slots of this ask.

        An ask smaller than the batch earns a fraction of a random slot, saved up across asks, and no
        neighbour slot.
        """
        neighbours = 0
        if count >= self._batch_size:
            self._neighbour_credit += _NEIGHBOUR_SLOTS * count / 16
            neighbours = int(self._neighbour_credit)
            self._neighbour_credit -= neighbours
        self._random_credit = min(
            self._random_credit + _RANDOM_SLOTS * count / 16, max(4.0, _RANDOM_SLOTS * count / 16)
        )
        room = count - neighbours - (self._batch_size > 1)
        randoms = min(int(self._random_credit), max(room, 0))
        self._random_credit -= randoms
        return randoms, neighbours

    def _propose(self, count: int) -> list[int]:
        points = np.array(list(self._observed), self.pool.dtype)
        values = np.array(list(self._observed.values()))
        feasible = np.isfinite(values).all(1)
        models = self._models
        if feasible.sum() < 2:
            # Nothing to improve yet: look for the smallest latency miss instead.
            excess = np.array([self._excess.get(int(point), math.nan) for point in points])
            values = -np.where(np.isfinite(excess), excess, np.nanmax(excess))[:, None]
            feasible = np.ones(len(points), bool)
            models = [self._feasibility_model]
        z = np.where(feasible[:, None], values, values[feasible].min(0))
        z = (z - z[feasible].mean(0)) / (z[feasible].std(0) + 1e-9)
        front = z[feasible]
        score = np.where(feasible, z[:, 0] if z.shape[1] == 1 else z.min(1) + 0.1 * z.sum(1), -np.inf)
        ranking = np.argsort(-score)
        leaders = points[ranking[: min(8, feasible.sum())]]
        if z.shape[1] > 1:
            leaders = np.unique(np.r_[leaders, points[feasible][_front(front)][:16]])
        rows = np.ones(len(points), bool)
        if len(points) > _MAX_ROWS:
            # The best results and a random part of the others.
            rows[ranking[_MAX_ROWS // 2 :]] = False
            rows[self._rng.choice(ranking[_MAX_ROWS // 2 :], _MAX_ROWS // 2, replace=False)] = True

        candidates = self._candidate_points(leaders)
        x, xc = self._features(points), self._features(candidates)
        refit = len(points) <= 64 or (len(points) // 16) % 2 == 0
        log_feasibility = self._log_feasibility(points, x, feasible, rows, xc, refit)
        fitted = feasible & rows
        posteriors = [
            _Posterior(model, x[fitted], z[fitted, column], xc, refit=refit) for column, model in enumerate(models)
        ]

        randoms, neighbours = self._slots(count)
        picks = self._design(randoms)
        for _ in range(neighbours):
            order = np.argsort(-np.where(feasible, self._scalarized(z, front), -np.inf))
            for start in order[: 1 + int(self._rng.integers(4))][::-1]:
                near = self._rng.permutation(np.unique(self._neighbours(int(points[start]))))
                pick = next((int(p) for p in near if int(p) not in self._asked and int(p) not in picks), None)
                if pick is not None:
                    picks.append(pick)
                    break
        taken = np.isin(candidates, np.array(picks, self.pool.dtype))
        # The Sweeper ends a branch whose round finds too few feasible candidates. When most recent ones
        # missed the limits, every second model slot stays where the limits are probably met.
        likely = (feasible[-32:].mean() < 0.25) & (log_feasibility >= math.log(0.5))
        turn = 0
        while len(picks) < count and not taken.all():
            turn += 1
            acquisition = np.where(taken, -np.inf, self._acquisition(posteriors, front) + log_feasibility)
            if turn % 2 and (likely & ~taken).any():
                acquisition = np.where(likely, acquisition, -np.inf)
            best = int(np.argmax(acquisition))
            taken[best] = True
            picks.append(int(candidates[best]))
            front = np.vstack([front, [posterior.assume(best) for posterior in posteriors]])
        return picks + self._design(count - len(picks), picks)
