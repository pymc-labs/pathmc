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
"""Conditional (factor-score) compilation of measurement models.

The oracles leave the compiler: log densities are recomputed with SciPy from
the parameter values at a random point, simulated moments are compared with
the LISREL covariance written out in NumPy, and ``do()`` results with
expressions read straight from the posterior.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import pathmc

SEM = """
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
F3 =~ y7 + y8 + y9
F3 ~ F1 + F2 + x
y1 ~~ y4
y2 ~~ y4
"""
FACTORS = ("F1", "F2", "F3")
INDICATORS = {
    "F1": ("y1", "y2", "y3"),
    "F2": ("y4", "y5", "y6"),
    "F3": ("y7", "y8", "y9"),
}
PAIRS = [("y1", "y4"), ("y2", "y4")]

DISTURBANCES = """
F1 =~ y1 + y2 + y3
E1 =~ y4 + y5 + y6
E2 =~ y7 + y8 + y9
E1 ~ F1
E2 ~ F1
E1 ~~ E2
"""


def _sem_frame(n: int = 150, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f12 = rng.multivariate_normal([0, 0], [[1.0, 0.4], [0.4, 1.0]], size=n)
    x = rng.normal(size=n)
    f3 = 0.5 * f12[:, 0] - 0.3 * f12[:, 1] + 0.4 * x + rng.normal(scale=0.6, size=n)
    eta = {"F1": f12[:, 0], "F2": f12[:, 1], "F3": f3}
    cols = {"x": x}
    for factor, inds in INDICATORS.items():
        for k, y in enumerate(inds):
            cols[y] = (
                2.0 + (1.0, 0.8, 1.2)[k] * eta[factor] + rng.normal(scale=0.5, size=n)
            )
    return pd.DataFrame(cols)


def _random_point(pymc_model, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    point = pymc_model.initial_point()
    return {k: v + rng.normal(scale=0.3, size=np.shape(v)) for k, v in point.items()}


def _values(pymc_model, point, names):
    outs = pymc_model.replace_rvs_by_values([pymc_model[n] for n in names])
    fn = pymc_model.compile_fn(
        outs, inputs=pymc_model.value_vars, point_fn=True, on_unused_input="ignore"
    )
    return dict(zip(names, fn(point), strict=True))


def _loading(values, coords, indicator, factor):
    """Loading of *indicator* on *factor*: marker 1, anchor, or free beta."""
    preds = list(coords[f"{indicator}_predictors"])
    if factor in preds:
        return values[f"beta_{indicator}"][preds.index(factor)]
    if f"lambda_marker_{factor}" in values and indicator == INDICATORS[factor][0]:
        return values[f"lambda_marker_{factor}"]
    return 1.0


def _intercept(values, coords, indicator):
    preds = list(coords[f"{indicator}_predictors"])
    return values[f"beta_{indicator}"][preds.index("Intercept")]


def _pair_theta(sigmas, load_a, load_b, members, pairs):
    """Hand-written shared-cause covariance for one block."""
    theta = np.diag(np.asarray(sigmas) ** 2)
    for p, (a, b) in enumerate(pairs):
        i, j = members.index(a), members.index(b)
        theta[i, i] += load_a[p] ** 2
        theta[j, j] += load_b[p] ** 2
        theta[i, j] += load_a[p] * load_b[p]
        theta[j, i] += load_a[p] * load_b[p]
    return theta


@pytest.mark.parametrize("identification", ["marker", "std_lv"])
@pytest.mark.parametrize("seed", [1, 2])
def test_conditional_logp_matches_scipy(identification, seed):
    df = _sem_frame()
    m = pathmc.model(
        SEM, data=df, identification=identification, formulation="conditional"
    )
    pmodel = m._pymc_model
    point = _random_point(pmodel, seed)
    names = [rv.name for rv in pmodel.free_RVs] + [
        d.name for d in pmodel.deterministics
    ]
    v = _values(pmodel, point, names)
    coords = pmodel.coords
    unit = identification == "std_lv"

    eta = {"F1": v["F1"], "F2": v["F2"], "F3": v["F3"]}
    expected_obs = 0.0
    paired = {"y1", "y2", "y4"}
    mu = {}
    for factor, inds in INDICATORS.items():
        for y in inds:
            mu[y] = (
                _intercept(v, coords, y) + _loading(v, coords, y, factor) * eta[factor]
            )
            if y not in paired:
                expected_obs += stats.norm.logpdf(df[y], mu[y], v[f"sigma_{y}"]).sum()
    members = ["y1", "y2", "y4"]
    theta = _pair_theta(
        [v[f"sigma_{y}"] for y in members],
        v["rescov_load_a"],
        v["rescov_load_b"],
        members,
        PAIRS,
    )
    resid = df[members].to_numpy() - np.column_stack([mu[y] for y in members])
    expected_obs += stats.multivariate_normal(np.zeros(3), theta).logpdf(resid).sum()

    logp_obs = pmodel.compile_logp(vars=pmodel.observed_RVs, jacobian=False)(point)
    np.testing.assert_allclose(logp_obs, expected_obs, rtol=1e-8)

    # Factors are sampled at unit variance: the raw block correlation and a
    # standard-normal disturbance for F3.
    corr_raw = v["chol_F1_F2_raw_corr"]
    expected_eta = (
        stats.multivariate_normal(np.zeros(2), corr_raw).logpdf(v["F1_F2_joint"]).sum()
    )
    expected_eta += stats.norm.logpdf(v["F3_z"]).sum()
    factor_rvs = [pmodel["F1_F2_joint"], pmodel["F3_z"]]
    logp_eta = pmodel.compile_logp(vars=factor_rvs, jacobian=False)(point)
    np.testing.assert_allclose(logp_eta, expected_eta, rtol=1e-8)

    # Reported values are the raw ones rescaled by each factor's c_f.
    raw = {f: v[f"lambda_marker_{f}_raw"] for f in FACTORS}
    c = {f: np.sign(raw[f]) if unit else raw[f] for f in FACTORS}
    np.testing.assert_allclose(v["F1"], c["F1"] * v["F1_F2_joint"][:, 0])
    np.testing.assert_allclose(v["F2"], c["F2"] * v["F1_F2_joint"][:, 1])
    signs = np.sign([c["F1"], c["F2"]])
    np.testing.assert_allclose(v["chol_F1_F2_corr"], corr_raw * np.outer(signs, signs))
    b = dict(zip(coords["F3_predictors"], v["beta_F3"], strict=True))
    b_raw = dict(zip(coords["F3_predictors"], v["beta_F3_raw"], strict=True))
    assert "Intercept" not in b
    for p in ("F1", "F2"):
        np.testing.assert_allclose(b[p], b_raw[p] * c["F3"] / c[p])
    np.testing.assert_allclose(b["x"], b_raw["x"] * c["F3"])
    mu_f3 = b["F1"] * v["F1"] + b["F2"] * v["F2"] + b["x"] * df["x"].to_numpy()
    np.testing.assert_allclose(v["F3"], mu_f3 + c["F3"] * v["F3_z"])
    for factor, inds in INDICATORS.items():
        preds = list(coords[f"{inds[1]}_predictors"])
        k = preds.index(factor)
        np.testing.assert_allclose(
            v[f"beta_{inds[1]}"][k], v[f"beta_{inds[1]}_raw"][k] / c[factor]
        )
        if unit:
            np.testing.assert_allclose(v[f"lambda_marker_{factor}"], abs(raw[factor]))
        else:
            np.testing.assert_allclose(v[f"sigma_{factor}"], abs(raw[factor]))


def test_std_lv_fixes_factor_scale_and_reports_a_positive_anchor():
    """The raw anchor is unrestricted; its reported value is positive."""
    m = pathmc.model(
        SEM, data=_sem_frame(), identification="std_lv", formulation="conditional"
    )
    pmodel = m._pymc_model
    free = {rv.name for rv in pmodel.free_RVs}
    deterministic = {d.name for d in pmodel.deterministics}
    assert not {f"sigma_{f}" for f in FACTORS} & (free | deterministic)
    assert {f"lambda_marker_{f}_raw" for f in FACTORS} <= free
    assert {f"lambda_marker_{f}" for f in FACTORS} <= deterministic
    point = {k: -np.abs(v) - 0.5 for k, v in pmodel.initial_point().items()}
    v = _values(pmodel, point, [f"lambda_marker_{f}" for f in FACTORS])
    for factor, inds in INDICATORS.items():
        assert factor not in pmodel.coords[f"{inds[0]}_predictors"]
        assert factor in pmodel.coords[f"{inds[1]}_predictors"]
        assert pmodel[f"lambda_marker_{factor}_raw"].owner.op.name == "normal"
        assert v[f"lambda_marker_{factor}"] > 0


def test_marker_loadings_are_fixed():
    m = pathmc.model(SEM, data=_sem_frame(), formulation="conditional")
    for factor, inds in INDICATORS.items():
        assert factor not in m._pymc_model.coords[f"{inds[0]}_predictors"]
        assert f"lambda_marker_{factor}" not in m._pymc_model.named_vars
        assert f"sigma_{factor}" in {d.name for d in m._pymc_model.deterministics}


def test_disturbance_pair_is_a_free_joint():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(80, 9)), columns=[f"y{i}" for i in range(1, 10)])
    m = pathmc.model(DISTURBANCES, data=df, formulation="conditional")
    pmodel = m._pymc_model
    assert "E1_E2_joint" in {rv.name for rv in pmodel.free_RVs}
    point = _random_point(pmodel, 5)
    v = _values(
        pmodel,
        point,
        ["sigma_E1", "sigma_E2", "rescov_load_a", "rescov_load_b"]
        + ["rescov_load_a_raw", "rescov_load_b_raw", "E1_E2_joint", "rescov_corr"]
        + ["lambda_marker_E1_raw", "lambda_marker_E2_raw"],
    )
    # The joint is sampled on the raw scale: unit unique variance per factor.
    psi_raw = _pair_theta(
        [1.0, 1.0],
        v["rescov_load_a_raw"],
        v["rescov_load_b_raw"],
        ["E1", "E2"],
        [("E1", "E2")],
    )
    expected = (
        stats.multivariate_normal(np.zeros(2), psi_raw).logpdf(v["E1_E2_joint"]).sum()
    )
    logp = pmodel.compile_logp(vars=[pmodel["E1_E2_joint"]], jacobian=False)(point)
    np.testing.assert_allclose(logp, expected, rtol=1e-8)
    # Reported: Psi = C Psi_raw C with c = the raw marker loadings.
    c = np.array([v["lambda_marker_E1_raw"], v["lambda_marker_E2_raw"]])
    psi = _pair_theta(
        [v["sigma_E1"], v["sigma_E2"]],
        v["rescov_load_a"],
        v["rescov_load_b"],
        ["E1", "E2"],
        [("E1", "E2")],
    )
    np.testing.assert_allclose(psi, psi_raw * np.outer(c, c))
    np.testing.assert_allclose(
        v["rescov_corr"], psi[0, 1] / np.sqrt(psi[0, 0] * psi[1, 1])
    )


def test_unit_variance_disturbance_pair_rejected():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(40, 9)), columns=[f"y{i}" for i in range(1, 10)])
    with pytest.raises(NotImplementedError, match="identification='marker'"):
        pathmc.model(DISTURBANCES, data=df, identification="std_lv")


class TestSimulate:
    PARAMS_MARKER = {
        "beta_y1": [2.0],
        "beta_y2": [1.0, 0.8],
        "beta_y3": [0.0, 1.2],
        "beta_y4": [2.0],
        "beta_y5": [1.0, 0.7],
        "beta_y6": [0.0, 1.1],
        "beta_y7": [3.0],
        "beta_y8": [1.0, 0.9],
        "beta_y9": [0.0, 1.3],
        "beta_F3": [0.5, -0.3, 0.4],
        # Only the correlation (0.4) of this packed factor is used; the factor
        # SDs (1.2, 0.8) come from sigma_F1 and sigma_F2.
        "chol_F1_F2": np.linalg.cholesky(np.array([[1.0, 0.4], [0.4, 1.0]]))[
            np.tril_indices(2)
        ],
        "sigma_F1": 1.2,
        "sigma_F2": 0.8,
        "sigma_F3": 0.6,
        "rescov_load_a": np.array([0.4, 0.3]),
        "rescov_load_b": np.array([0.5, -0.4]),
        **{f"sigma_y{i}": 0.5 for i in range(1, 10)},
    }

    def _lisrel(self, p, var_x):
        lam = np.zeros((9, 3))
        for f, (factor, loads) in enumerate([
            ("F1", (1.0, 0.8, 1.2)),
            ("F2", (1.0, 0.7, 1.1)),
            ("F3", (1.0, 0.9, 1.3)),
        ]):
            lam[3 * f : 3 * f + 3, f] = loads
        # eta = (F1, F2, F3, x); x enters as an exogenous variable.
        b = np.zeros((4, 4))
        b[2, :2] = p["beta_F3"][:2]
        b[2, 3] = p["beta_F3"][2]
        psi = np.zeros((4, 4))
        psi[:2, :2] = [[1.44, 0.384], [0.384, 0.64]]
        psi[2, 2] = p["sigma_F3"] ** 2
        psi[3, 3] = var_x
        inv = np.linalg.inv(np.eye(4) - b)
        cov_eta = inv @ psi @ inv.T
        theta = np.diag(np.full(9, 0.25))
        a, bb = p["rescov_load_a"], p["rescov_load_b"]
        for k, (i, j) in enumerate([(0, 3), (1, 3)]):
            theta[i, i] += a[k] ** 2
            theta[j, j] += bb[k] ** 2
            theta[i, j] += a[k] * bb[k]
            theta[j, i] += a[k] * bb[k]
        return lam @ cov_eta[:3, :3] @ lam.T + theta

    def test_template_lists_sem_parameters(self):
        frame = pd.DataFrame({"x": np.zeros(3)})
        template = pathmc.simulate_params_template(SEM, frame)
        assert set(template) == set(self.PARAMS_MARKER)
        assert template["chol_F1_F2"]["shape"] == (3,)
        assert template["sigma_F1"]["kind"] == "scalar"
        assert template["rescov_load_a"]["shape"] == (2,)

    def test_moments_match_lisrel(self):
        rng = np.random.default_rng(11)
        frame = pd.DataFrame({"x": rng.normal(size=20_000)})
        sim = pathmc.simulate(SEM, frame, self.PARAMS_MARKER, random_seed=7)
        ys = [f"y{i}" for i in range(1, 10)]
        sample = np.cov(sim[ys].to_numpy(), rowvar=False)
        expected = self._lisrel(self.PARAMS_MARKER, frame["x"].var())
        np.testing.assert_allclose(sample, expected, atol=0.08)
        means = sim[ys].mean().to_numpy()
        intercepts = [self.PARAMS_MARKER[f"beta_{y}"][0] for y in ys]
        np.testing.assert_allclose(means, intercepts, atol=0.06)

    def test_simulated_factors_are_returned(self):
        rng = np.random.default_rng(12)
        frame = pd.DataFrame({"x": rng.normal(size=5_000)})
        sim = pathmc.simulate(SEM, frame, self.PARAMS_MARKER, random_seed=8)
        assert {"F1", "F2", "F3"} <= set(sim.columns)
        np.testing.assert_allclose(sim["F1"].std(), 1.2, rtol=0.05)
        resid = sim["y3"] - 1.2 * sim["F1"]
        np.testing.assert_allclose(resid.std(), 0.5, rtol=0.05)


HI, LO = 3.0, -1.0


@pytest.fixture(scope="module", params=["conditional", "marginal"])
def fitted(request, mock_pymc_sample_module):
    m = pathmc.model(SEM, data=_sem_frame(), formulation=request.param)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(draws=40, tune=40, chains=2, random_seed=3)
    return m


def _post(m, name, coord=None):
    da = m._idata.posterior[name]
    if coord is not None:
        da = da.sel({da.dims[-1]: coord})
    return da.values


class TestDoOnFactors:
    def test_mean_do_on_exogenous_factor_moves_indicators(self, fitted):
        hi = fitted.do(set={"F1": HI}, kind="mean").mean("y2")
        lo = fitted.do(set={"F1": LO}, kind="mean").mean("y2")
        expected = (HI - LO) * _post(fitted, "beta_y2", "F1").mean()
        np.testing.assert_allclose(hi - lo, expected, rtol=1e-6)

    def test_mean_do_on_exogenous_factor_reaches_structural_outcome(self, fitted):
        hi = fitted.do(set={"F1": HI}, kind="mean").mean("y8")
        lo = fitted.do(set={"F1": LO}, kind="mean").mean("y8")
        path = _post(fitted, "beta_F3", "F1") * _post(fitted, "beta_y8", "F3")
        np.testing.assert_allclose(hi - lo, (HI - LO) * path.mean(), rtol=1e-6)

    def test_mean_query_uses_structural_factor_means(self, fitted):
        """Without an intervention, every factor sits at its structural mean."""
        result = fitted.do(set={"x": 0.0}, kind="mean")
        expected = _post(fitted, "beta_y2", "Intercept").mean()
        np.testing.assert_allclose(result.mean("y2"), expected, rtol=1e-6)
        np.testing.assert_allclose(result.mean("F1"), 0.0)

    def test_mean_do_on_endogenous_factor(self, fitted):
        hi = fitted.do(set={"F3": HI}, kind="mean").mean("y9")
        lo = fitted.do(set={"F3": LO}, kind="mean").mean("y9")
        expected = (HI - LO) * _post(fitted, "beta_y9", "F3").mean()
        np.testing.assert_allclose(hi - lo, expected, rtol=1e-6)

    def test_predictive_do_on_exogenous_factor(self, fitted):
        hi = fitted.do(set={"F1": HI}, kind="predictive", random_seed=1).mean("y2")
        lo = fitted.do(set={"F1": LO}, kind="predictive", random_seed=1).mean("y2")
        expected = (HI - LO) * _post(fitted, "beta_y2", "F1").mean()
        assert abs((hi - lo) - expected) < 0.1 * abs(expected) + 0.5

    def test_predictive_draws_resample_factors(self, fitted):
        """Predictive rows draw new factor values instead of the fitted scores.

        Within a draw, frozen factor scores would make predictive ``y3`` track
        the posterior ``F1`` row by row.
        """
        if "F1" not in fitted._idata.posterior:
            pytest.skip("a marginal posterior has no factor scores to freeze")
        result = fitted.do(set={"x": 0.0}, kind="predictive", random_seed=2)
        pred = result._ds["y3"].transpose("chain", "draw", "unit").values
        f1 = fitted._idata.posterior["F1"].transpose("chain", "draw", ...).values
        corr = [
            abs(np.corrcoef(p, f)[0, 1])
            for p, f in zip(
                pred.reshape(-1, pred.shape[-1]), f1.reshape(-1, f1.shape[-1])
            )
        ]
        assert float(np.mean(corr)) < 0.3


def test_bernoulli_indicator_is_a_logistic_item():
    """A binary indicator gets ``logit P(y=1) = intercept + loading * F``."""
    rng = np.random.default_rng(4)
    n = 80
    f = rng.normal(size=n)
    df = pd.DataFrame({
        "y1": f + rng.normal(scale=0.5, size=n),
        "y2": 0.8 * f + rng.normal(scale=0.5, size=n),
        "u": (rng.random(n) < 1 / (1 + np.exp(-1.5 * f))).astype(int),
    })
    m = pathmc.model(
        "F =~ y1 + y2 + u",
        data=df,
        families={"u": "bernoulli"},
        formulation="conditional",
    )
    pmodel = m._pymc_model
    point = _random_point(pmodel, 7)
    v = _values(pmodel, point, ["F", "beta_u"])
    preds = list(pmodel.coords["u_predictors"])
    logit = (
        v["beta_u"][preds.index("Intercept")] + v["beta_u"][preds.index("F")] * v["F"]
    )
    expected = stats.bernoulli.logpmf(df["u"], 1 / (1 + np.exp(-logit))).sum()
    logp = pmodel.compile_logp(vars=[pmodel["u"]], jacobian=False)(point)
    np.testing.assert_allclose(logp, expected, rtol=1e-8)
