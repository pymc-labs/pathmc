#   Copyright 2025 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Which residual covariances the pairwise shared-cause map can reach.

Each named pair ``(i, j)`` adds ``v v^T`` with ``v`` supported on ``i`` and
``j``, so ``Theta = diag(s^2) + sum v v^T``. On a tree of pairs every
positive-definite ``Theta`` with that pattern decomposes this way. Around a
cycle it does not: a pair with residual correlation ``r`` uses at least
``2 |r|`` of its members' unit variances (``a^2 + b^2 >= 2 |a b|``), so a
cycle whose pairs all have ``|r|`` reaches only ``|r| <= 1/2``. With one
negative correlation the 4-cycle stays positive definite up to
``|r| < 1/sqrt(2)``; the band between is unreachable.
"""

from __future__ import annotations

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from scipy import optimize

from pathmc.residuals import pairwise_cov

ROWS = np.array([0, 1, 2, 3])
COLS = np.array([1, 2, 3, 0])
SIGNS = np.array([1.0, 1.0, 1.0, -1.0])


def _target(r: float) -> np.ndarray:
    theta = np.eye(4)
    theta[ROWS, COLS] = theta[COLS, ROWS] = SIGNS * r
    return theta


def _build():
    params = pt.vector("params")
    cov = pairwise_cov(params[:4], params[4:8], params[8:], ROWS, COLS)
    return pytensor.function([params], cov)


def _best_error(r: float, starts: list[np.ndarray]) -> float:
    cov = _build()
    target = _target(r)
    tri = np.triu_indices(4)

    def residual(params: np.ndarray) -> np.ndarray:
        return (cov(params) - target)[tri]

    return min(np.abs(optimize.least_squares(residual, x0).fun).max() for x0 in starts)


def _starts(r: float, n: int = 8) -> list[np.ndarray]:
    a = np.sqrt(r)
    exact = np.concatenate([np.full(4, np.sqrt(1 - 2 * r)), np.full(4, a), SIGNS * a])
    rng = np.random.default_rng(0)
    return [exact] + [rng.normal(size=12) for _ in range(n)]


def test_frustrated_four_cycle_is_positive_definite_below_one_over_root_two():
    assert np.linalg.eigvalsh(_target(0.7)).min() > 0
    assert np.linalg.eigvalsh(_target(0.71)).min() < 0


def test_shared_causes_reach_the_cycle_up_to_one_half():
    assert _best_error(0.45, _starts(0.45)) < 1e-8


@pytest.mark.parametrize("r", [0.6, 0.65])
def test_shared_causes_miss_the_cycle_above_one_half(r):
    assert _best_error(r, _starts(0.5)) > 1e-3
