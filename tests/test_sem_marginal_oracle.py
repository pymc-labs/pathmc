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
"""The marginal likelihood against independently written moments.

The compiler builds the implied moments with RAM algebra. These tests
rebuild them at random parameter values without it: LISREL matrices
(``Lambda (I - B)^-1 Psi (I - B)^-T Lambda^T + Theta``) or covariance
algebra written out term by term. Then they compare the ``sem_obs`` log
density with SciPy's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import pathmc

CFA = """
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
F3 =~ y7 + y8 + y9
"""

SEM = """
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
F3 =~ y7 + y8 + y9
F3 ~ F1 + F2 + x
y1 ~~ y4
y2 ~~ y4
"""

MEDIATOR = """
F1 =~ y1 + y2 + y3
m ~ F1 + x
z ~ F1 + m
"""

PATH_BLOCK = """
F1 =~ y1 + y2 + y3
m ~ F1 + x
z ~ F1
m ~~ z
"""

SECOND_ORDER = """
G =~ F1 + F2 + F3
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
F3 =~ y7 + y8 + y9
"""

FACTOR_INDICATORS = {
    "F1": ("y1", "y2", "y3"),
    "F2": ("y4", "y5", "y6"),
    "F3": ("y7", "y8", "y9"),
}


def _frame(columns, n=60, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, 1))
    values = base + rng.normal(size=(n, len(columns)))
    return pd.DataFrame(values, columns=columns)


class _Point:
    """Constrained parameter values of a compiled model at a random point."""

    def __init__(self, pymc_model, seed):
        rng = np.random.default_rng(seed)
        self.model = pymc_model
        self.point = {
            k: v + rng.normal(scale=0.4, size=np.shape(v))
            for k, v in pymc_model.initial_point().items()
        }

    def __getitem__(self, name):
        if not hasattr(self, "_values"):
            names = [v.name for v in (*self.model.free_RVs, *self.model.deterministics)]
            outs = self.model.replace_rvs_by_values([self.model[n] for n in names])
            fn = self.model.compile_fn(
                outs,
                inputs=self.model.value_vars,
                point_fn=True,
                on_unused_input="ignore",
            )
            self._values = dict(zip(names, fn(self.point), strict=True))
        return np.asarray(self._values[name])

    def beta(self, lhs, predictor):
        preds = list(self.model.coords[f"{lhs}_predictors"])
        return float(self[f"beta_{lhs}"][preds.index(predictor)])

    def loading(self, indicator, factor):
        preds = list(self.model.coords.get(f"{indicator}_predictors", ()))
        if factor in preds:
            return self.beta(indicator, factor)
        if f"lambda_marker_{factor}" in self.model.named_vars:
            return float(self[f"lambda_marker_{factor}"])
        return 1.0

    def sd(self, var):
        if f"sigma_{var}" in self.model.named_vars:
            return float(self[f"sigma_{var}"])
        return 1.0

    def factor_cov(self, factors):
        """Factor covariance: LKJ correlation scaled by each factor's SD."""
        corr = self[f"chol_{'_'.join(factors)}_corr"]
        sd = np.array([self.sd(f) for f in factors])
        return corr * np.outer(sd, sd)

    def block_cov(self, name):
        return self[f"chol_{name}_corr"] * np.outer(
            self[f"chol_{name}_stds"], self[f"chol_{name}_stds"]
        )

    def logp(self):
        fn = self.model.compile_logp(vars=self.model.observed_RVs, jacobian=False)
        return float(fn(self.point))


def _assert_logp(m, p, mu, sigma):
    names = list(m._pymc_model.coords["sem_vars"])
    y = m._data.to_pandas()[names].to_numpy()
    mu = np.broadcast_to(mu, y.shape)
    expected = sum(
        stats.multivariate_normal(mu[i], sigma).logpdf(y[i]) for i in range(len(y))
    )
    np.testing.assert_allclose(p.logp(), expected, rtol=1e-8)


def _lambda(p, factors, indicators):
    lam = np.zeros((len(indicators), len(factors)))
    for factor, inds in FACTOR_INDICATORS.items():
        if factor not in factors:
            continue
        for y in inds:
            lam[indicators.index(y), factors.index(factor)] = p.loading(y, factor)
    return lam


@pytest.mark.parametrize("identification", ["marker", "std_lv"])
@pytest.mark.parametrize("seed", [0, 1])
def test_cfa(identification, seed):
    ys = [f"y{i}" for i in range(1, 10)]
    m = pathmc.model(CFA, data=_frame(ys), identification=identification)
    p = _Point(m._pymc_model, seed)
    factors = ["F1", "F2", "F3"]
    lam = _lambda(p, factors, ys)
    phi = p.factor_cov(factors)
    theta = np.diag([p.sd(y) ** 2 for y in ys])
    sigma = lam @ phi @ lam.T + theta
    mu = np.array([p.beta(y, "Intercept") for y in ys])
    _assert_logp(m, p, mu, sigma)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sem_with_covariate_and_overlapping_pairs(seed):
    ys = [f"y{i}" for i in range(1, 10)]
    m = pathmc.model(SEM, data=_frame([*ys, "x"]))
    p = _Point(m._pymc_model, seed)
    factors = ["F1", "F2", "F3"]
    lam = _lambda(p, factors, ys)
    b = np.zeros((3, 3))
    b[2, 0] = p.beta("F3", "F1")
    b[2, 1] = p.beta("F3", "F2")
    gamma = np.array([0.0, 0.0, p.beta("F3", "x")])
    psi = np.zeros((3, 3))
    psi[:2, :2] = p.factor_cov(["F1", "F2"])
    psi[2, 2] = p.sd("F3") ** 2
    theta = np.diag([p.sd(y) ** 2 for y in ys])
    a, c = p["rescov_load_a"], p["rescov_load_b"]
    for k, (i, j) in enumerate([(0, 3), (1, 3)]):
        theta[i, i] += a[k] ** 2
        theta[j, j] += c[k] ** 2
        theta[i, j] += a[k] * c[k]
        theta[j, i] += a[k] * c[k]
    inv = np.linalg.inv(np.eye(3) - b)
    sigma = lam @ inv @ psi @ inv.T @ lam.T + theta
    nu = np.array([p.beta(y, "Intercept") for y in ys])
    x = m._data.to_pandas()["x"].to_numpy()
    mu = nu + np.outer(x, lam @ inv @ gamma)
    assert list(m._pymc_model.coords["sem_vars"]) == ys
    _assert_logp(m, p, mu, sigma)


@pytest.mark.parametrize("seed", [0, 1])
def test_observed_mediator_and_outcome(seed):
    """Covariances of a factor, a mediator and an outcome, term by term."""
    cols = ["y1", "y2", "y3", "m", "z", "x"]
    m = pathmc.model(MEDIATOR, data=_frame(cols))
    p = _Point(m._pymc_model, seed)
    phi = p.sd("F1") ** 2
    lam = np.array([p.loading(y, "F1") for y in ("y1", "y2", "y3")])
    b_m, g_m = p.beta("m", "F1"), p.beta("m", "x")
    b_z, c_z = p.beta("z", "F1"), p.beta("z", "m")
    var_m = b_m**2 * phi + p.sd("m") ** 2
    cov_fm = b_m * phi
    cov_fz = b_z * phi + c_z * cov_fm
    var_z = b_z**2 * phi + 2 * b_z * c_z * cov_fm + c_z**2 * var_m + p.sd("z") ** 2
    cov_mz = b_z * cov_fm + c_z * var_m
    sigma = np.zeros((5, 5))
    sigma[:3, :3] = np.outer(lam, lam) * phi + np.diag([
        p.sd(y) ** 2 for y in ("y1", "y2", "y3")
    ])
    sigma[:3, 3] = sigma[3, :3] = lam * cov_fm
    sigma[:3, 4] = sigma[4, :3] = lam * cov_fz
    sigma[3, 3], sigma[4, 4] = var_m, var_z
    sigma[3, 4] = sigma[4, 3] = cov_mz
    x = m._data.to_pandas()["x"].to_numpy()
    mean_m = p.beta("m", "Intercept") + g_m * x
    mean_z = p.beta("z", "Intercept") + c_z * mean_m
    nu = [p.beta(y, "Intercept") for y in ("y1", "y2", "y3")]
    order = list(m._pymc_model.coords["sem_vars"])
    assert sorted(order) == ["m", "y1", "y2", "y3", "z"]
    full = {"y1": 0, "y2": 1, "y3": 2, "m": 3, "z": 4}
    perm = [full[v] for v in order]
    mu_full = np.column_stack([
        np.full_like(x, nu[0]),
        np.full_like(x, nu[1]),
        np.full_like(x, nu[2]),
        mean_m,
        mean_z,
    ])
    _assert_logp(m, p, mu_full[:, perm], sigma[np.ix_(perm, perm)])


def test_observed_path_block_uses_its_lkj_covariance():
    cols = ["y1", "y2", "y3", "m", "z", "x"]
    m = pathmc.model(PATH_BLOCK, data=_frame(cols))
    p = _Point(m._pymc_model, 3)
    phi = p.sd("F1") ** 2
    lam = np.array([p.loading(y, "F1") for y in ("y1", "y2", "y3")])
    b = np.array([p.beta("m", "F1"), p.beta("z", "F1")])
    eps = p.block_cov("m_z")
    sigma = np.zeros((5, 5))
    sigma[:3, :3] = np.outer(lam, lam) * phi + np.diag([
        p.sd(y) ** 2 for y in ("y1", "y2", "y3")
    ])
    sigma[:3, 3:] = np.outer(lam, b) * phi
    sigma[3:, :3] = sigma[:3, 3:].T
    sigma[3:, 3:] = np.outer(b, b) * phi + eps
    x = m._data.to_pandas()["x"].to_numpy()
    full = {"y1": 0, "y2": 1, "y3": 2, "m": 3, "z": 4}
    mu_full = np.column_stack([
        np.full_like(x, p.beta("y1", "Intercept")),
        np.full_like(x, p.beta("y2", "Intercept")),
        np.full_like(x, p.beta("y3", "Intercept")),
        p.beta("m", "Intercept") + p.beta("m", "x") * x,
        np.full_like(x, p.beta("z", "Intercept")),
    ])
    perm = [full[v] for v in m._pymc_model.coords["sem_vars"]]
    _assert_logp(m, p, mu_full[:, perm], sigma[np.ix_(perm, perm)])


@pytest.mark.parametrize("seed", [0, 1])
def test_second_order_factor(seed):
    ys = [f"y{i}" for i in range(1, 10)]
    m = pathmc.model(SECOND_ORDER, data=_frame(ys))
    p = _Point(m._pymc_model, seed)
    factors = ["F1", "F2", "F3"]
    lam = _lambda(p, factors, ys)
    gamma = np.array([p.loading(f, "G") for f in factors])
    cov_f = np.outer(gamma, gamma) * p.sd("G") ** 2 + np.diag([
        p.sd(f) ** 2 for f in factors
    ])
    sigma = lam @ cov_f @ lam.T + np.diag([p.sd(y) ** 2 for y in ys])
    mu = np.array([p.beta(y, "Intercept") for y in ys])
    _assert_logp(m, p, mu, sigma)
