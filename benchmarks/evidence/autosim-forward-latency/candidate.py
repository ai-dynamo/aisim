# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A one-step estimate of forward latency given (batch, query tokens, past KV tokens)."""

import numpy as np

FORM = "tiled"
COEFFICIENTS = {}


def basis(scalars):
    b, q, kv = scalars
    x, k = q / 512, kv / 2048
    features = [1, b - 1, x, k, x * k / b]
    if FORM != "linear":
        # Account for block launches and the transition from short to long prefills.
        features += [
            np.ceil(q / 128) / 8,
            np.log1p(q) / 6,
            max(0, x - 0.5),
            max(0, x - 1),
            np.log1p(kv / b) / 8,
        ]
    if FORM == "interaction":
        features += [x * (b - 1), k * (b - 1), np.ceil(q / (128 * b)) / 8]
    return np.array(features)


def fit_coefficients(design, latency):
    # A relative-error Huber fit reduces the leverage of slow, noisy calibration calls.
    relative = design / latency[:, None]
    weights = np.ones(len(latency))
    for _ in range(12):
        weighted = relative.T * weights
        penalty = np.eye(design.shape[1]) * 0.0000001
        coef = np.linalg.solve(
            weighted @ relative + penalty, weighted @ np.ones(len(latency))
        )
        weights = 1 / np.maximum(1, np.abs(relative @ coef - 1) / 0.015)
    return coef


def fit(train):
    for prefill in (False, True):
        subset = [s for s in train if (s["scalars"][1] > 0) == prefill]
        design = np.stack([basis(s["scalars"]) for s in subset])
        latency = np.array([float(s["data_out"][0, 0]) for s in subset])
        COEFFICIENTS[prefill] = fit_coefficients(design, latency)
    return "Fitted separate prefill and decode latency coefficients."


def rollout(initial_window, scalars, dt, n_steps):
    latency = max(0.001, float(basis(scalars) @ COEFFICIENTS[scalars[1] > 0]))
    return np.full((n_steps, 1), latency)
