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
"""Measurement-model outputs against oracles outside :mod:`pathmc.sem_results`.

- The NumPy implied moments reproduce the compiled marginal likelihood
  (PyTensor) at random parameter points, covariates included.
- On the conditional formulation they match a hand-written LISREL
  ``Lambda (I - B)^-1 Psi (I - B)^-T Lambda' + Theta``.
- The ML statistic equals twice the log-likelihood ratio computed with
  SciPy, and replicated statistics average ``p*`` at the true parameters.
- Factor scores match the one-factor regression formula.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import stats
from test_sem_factor_scale import _evaluate, _logp
from test_sem_factor_scale import _random_raw as _unconstrained

import pathmc
from pathmc import sem_results as sr

CFA = """
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
"""

SEM_PAIRS = """
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
F2 ~ F1
y1 ~~ y4
y2 ~~ y5
"""

MIMIC = """
F1 =~ y1 + y2 + y3
F1 ~ x1 + x2
"""

OBSERVED_PATHS = """
F1 =~ y1 + y2 + y3
m ~ F1 + x1
z ~ F1 + x2
m ~~ z
"""

DISTURBANCE_PAIR = """
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
F3 =~ y7 + y8 + y9
F2 ~ F1
F3 ~ F1
F2 ~~ F3
"""

FIXED_LOADINGS = """
F =~ y1 + 0.5*y2 + y3 + 0*y4
G =~ y5 + y6 + y7
"""

ZERO_LOADING = """
F =~ y1 + y2 + y3 + 0*y4
G =~ y5 + y6 + y7
"""

SECOND_ORDER = """
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
F3 =~ y7 + y8 + y9
G =~ F1 + F2 + F3
"""

COLUMNS = [f"y{i}" for i in range(1, 10)] + ["x1", "x2", "m", "z"]


def _frame(n: int = 50, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, 1))
    values = 0.6 * base + rng.normal(size=(n, len(COLUMNS)))
    return pd.DataFrame(values + 2.0, columns=COLUMNS)


def _random_raw(pmodel, seed: int) -> dict[str, np.ndarray]:
    """A random raw point inside every prior's support."""
    values = _unconstrained(pmodel, seed)
    rng = np.random.default_rng(seed + 1000)
    for name in values:
        if name.startswith("rescov_load_a"):
            values[name] = np.abs(values[name]) + 0.1
        if name.startswith("chol_") and not name.endswith("_raw"):
            k = int((np.sqrt(8 * values[name].size + 1) - 1) / 2)
            a = rng.normal(size=(k, k))
            chol = np.linalg.cholesky(a @ a.T + k * np.eye(k))
            values[name] = chol[np.tril_indices(k)]
    return values


def _model(spec: str, **kwargs) -> pathmc.PathModel:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pathmc.model(spec, data=_frame(), **kwargs)


def _posterior(pmodel, values_list: list[dict[str, np.ndarray]]) -> xr.Dataset:
    """A posterior with one chain whose draws are the given raw points."""
    names = [v.name for v in (*pmodel.free_RVs, *pmodel.deterministics)]
    evaluated = [_evaluate(pmodel, values, names) for values in values_list]
    dims = pmodel.named_vars_to_dims
    data = {}
    for name in names:
        stacked = np.stack([np.asarray(e[name]) for e in evaluated])[None]
        own = dims.get(name)
        own = (
            tuple(own)
            if own
            else tuple(f"{name}_dim_{i}" for i in range(stacked.ndim - 2))
        )
        data[name] = (("chain", "draw", *own), stacked)
    coords = {k: list(v) for k, v in pmodel.coords.items() if v is not None}
    coords.update({"chain": [0], "draw": list(range(len(values_list)))})
    return xr.Dataset(data, coords=coords)


def _matrices(m: pathmc.PathModel, post: xr.Dataset) -> sr.SEMMatrices:
    return sr.sem_matrices(m._spec, m._graph_info, post, m._data, m._families)


def _conditional_logpdf(matrices: sr.SEMMatrices, frame: pd.DataFrame) -> float:
    """Sum of the y | x log densities implied by the joint moments."""
    mean, cov = matrices.joint_moments()
    mean, cov = mean[0, 0], cov[0, 0]
    p = len(matrices.observed)
    y = frame[list(matrices.observed)].to_numpy()
    x = frame[list(matrices.covariates)].to_numpy()
    if not matrices.covariates:
        return float(stats.multivariate_normal(mean, cov).logpdf(y).sum())
    weights = cov[:p, p:] @ np.linalg.inv(cov[p:, p:])
    cond_cov = cov[:p, :p] - weights @ cov[p:, :p]
    rows = mean[:p] + (x - mean[p:]) @ weights.T
    return float(
        sum(
            stats.multivariate_normal(r, cond_cov).logpdf(v)
            for r, v in zip(rows, y, strict=True)
        )
    )


@pytest.mark.parametrize(
    ("spec", "identification"),
    [
        (CFA, "marker"),
        (CFA, "std_lv"),
        (SEM_PAIRS, "marker"),
        (MIMIC, "marker"),
        (MIMIC, "std_lv"),
        (OBSERVED_PATHS, "marker"),
        (DISTURBANCE_PAIR, "marker"),
        (SECOND_ORDER, "marker"),
        (FIXED_LOADINGS, "marker"),
        (ZERO_LOADING, "std_lv"),
    ],
)
@pytest.mark.parametrize("seed", [0, 1])
def test_reported_moments_reproduce_the_marginal_likelihood(spec, identification, seed):
    m = _model(spec, identification=identification)
    pmodel = m._pymc_model
    values = _random_raw(pmodel, seed)
    matrices = _matrices(m, _posterior(pmodel, [values]))
    expected = _logp(pmodel, values)
    np.testing.assert_allclose(
        _conditional_logpdf(matrices, _frame()), expected, rtol=1e-8
    )


def test_fixed_loadings_stay_at_their_values():
    m = _model(FIXED_LOADINGS)
    pmodel = m._pymc_model
    matrices = _matrices(m, _posterior(pmodel, [_random_raw(pmodel, 2)]))
    a_matrix = matrices.A[0, 0]
    assert a_matrix[matrices.index("y2"), matrices.index("F")] == pytest.approx(0.5)
    assert a_matrix[matrices.index("y4"), matrices.index("F")] == 0.0
    assert a_matrix[matrices.index("y1"), matrices.index("F")] == 1.0
    assert "sigma_F" in {v.name for v in pmodel.deterministics}


def test_std_lv_zero_loading_stays_at_zero_with_unit_variance():
    m = _model(ZERO_LOADING, identification="std_lv")
    pmodel = m._pymc_model
    matrices = _matrices(m, _posterior(pmodel, [_random_raw(pmodel, 2)]))
    assert matrices.A[0, 0][matrices.index("y4"), matrices.index("F")] == 0.0
    factor_var = matrices.S[0, 0][matrices.index("F"), matrices.index("F")]
    assert factor_var == pytest.approx(1.0)
    assert "sigma_F" not in {v.name for v in pmodel.deterministics}


def test_std_lv_with_a_nonzero_fixed_loading_is_rejected():
    with pytest.raises(NotImplementedError, match="identification='marker'"):
        _model(FIXED_LOADINGS, identification="std_lv")


def _scalar(post: xr.Dataset, name: str) -> float:
    return float(np.asarray(post[name].to_numpy()).reshape(-1)[0])


def _beta(post: xr.Dataset, lhs: str, rhs: str) -> float:
    return float(post[f"beta_{lhs}"].sel({f"{lhs}_predictors": rhs}).to_numpy()[0, 0])


@pytest.mark.parametrize("seed", [0, 3])
def test_conditional_reported_values_give_the_lisrel_covariance(seed):
    m = _model(SEM_PAIRS, formulation="conditional")
    pmodel = m._pymc_model
    post = _posterior(pmodel, [_random_raw(pmodel, seed)])
    ys = [f"y{i}" for i in range(1, 7)]
    lam = np.zeros((6, 2))
    lam[0, 0] = lam[3, 1] = 1.0
    for i, y in enumerate(ys):
        if i in (1, 2):
            lam[i, 0] = _beta(post, y, "F1")
        if i in (4, 5):
            lam[i, 1] = _beta(post, y, "F2")
    b = np.array([[0.0, 0.0], [_beta(post, "F2", "F1"), 0.0]])
    psi = np.diag([_scalar(post, "sigma_F1") ** 2, _scalar(post, "sigma_F2") ** 2])
    theta = np.diag([_scalar(post, f"sigma_{y}") ** 2 for y in ys])
    load_a = post["rescov_load_a"].to_numpy()[0, 0]
    load_b = post["rescov_load_b"].to_numpy()[0, 0]
    for k, (i, j) in enumerate([(0, 3), (1, 4)]):
        theta[i, i] += load_a[k] ** 2
        theta[j, j] += load_b[k] ** 2
        theta[i, j] = theta[j, i] = load_a[k] * load_b[k]
    reach = lam @ np.linalg.inv(np.eye(2) - b)
    expected = reach @ psi @ reach.T + theta

    matrices = _matrices(m, post)
    _, cov = matrices.joint_moments()
    order = [list(matrices.joint_names).index(y) for y in ys]
    np.testing.assert_allclose(cov[0, 0][np.ix_(order, order)], expected, rtol=1e-10)


@pytest.mark.parametrize("spec", [CFA, MIMIC, OBSERVED_PATHS])
def test_ml_statistic_is_twice_the_log_likelihood_ratio(spec):
    m = _model(spec)
    pmodel = m._pymc_model
    matrices = _matrices(m, _posterior(pmodel, [_random_raw(pmodel, 2)]))
    frame = _frame()
    joint = frame[list(matrices.joint_names)].to_numpy()
    saturated = stats.multivariate_normal(
        joint.mean(axis=0), np.cov(joint, rowvar=False, ddof=0)
    ).logpdf(joint)
    mean, cov = matrices.joint_moments()
    model = stats.multivariate_normal(mean[0, 0], cov[0, 0]).logpdf(joint)
    measures = sr.fit_measures(m._spec, m._graph_info, matrices, m._data, random_seed=0)
    np.testing.assert_allclose(
        measures.chi2[0, 0], 2.0 * (saturated.sum() - model.sum()), rtol=1e-9
    )


@pytest.mark.parametrize(
    ("spec", "n_moments", "n_free"),
    [
        # 6 indicators: 6 means + 21 (co)variances; 6 intercepts, 4 loadings,
        # 6 residual and 2 factor variances, 1 factor correlation.
        (CFA, 27, 19),
        # 3 indicators with 2 covariates: 3 means, 6 (co)variances, 6
        # covariances with x; 3 intercepts, 2 loadings, 2 paths, 3 + 1
        # variances.
        (MIMIC, 15, 11),
        # The pair loadings identify one covariance per pair.
        (SEM_PAIRS, 27, 6 + 4 + 1 + 6 + 2 + 2),
    ],
)
def test_moment_and_parameter_counts_follow_lavaan(spec, n_moments, n_free):
    m = _model(spec)
    assert sr.moment_count(m._graph_info) == n_moments
    assert sr.free_parameter_count(m._spec, m._graph_info) == n_free


def test_replicated_statistic_averages_the_moment_count_at_the_truth():
    """At the generating parameters ``chi2_rep`` is chi-square with ``p*`` df."""
    m = _model(MIMIC)
    pmodel = m._pymc_model
    truth = _random_raw(pmodel, 4)
    template = _posterior(pmodel, [truth])
    rng = np.random.default_rng(9)
    x = pd.DataFrame(rng.normal(size=(800, 2)), columns=["x1", "x2"])
    params = {
        name: np.asarray(template[name].to_numpy())[0, 0]
        for name in pathmc.simulate_params_template(MIMIC, x)
    }
    simulated = pathmc.simulate(MIMIC, params=params, data=x, random_seed=10)
    frame = simulated.drop(columns=["F1"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = pathmc.model(MIMIC, data=frame)
    n_draws = 1500
    post = xr.concat([template] * n_draws, dim="draw").assign_coords(
        draw=np.arange(n_draws)
    )
    matrices = sr.sem_matrices(
        fitted._spec, fitted._graph_info, post, fitted._data, fitted._families
    )
    measures = sr.fit_measures(
        fitted._spec, fitted._graph_info, matrices, fitted._data, random_seed=1
    )
    n_moments = sr.moment_count(fitted._graph_info)
    se = np.sqrt(2.0 * n_moments / n_draws)
    assert abs(float(np.mean(measures.chi2_rep)) - n_moments) < 4 * se + 0.3


def test_regression_factor_scores_match_the_one_factor_formula():
    m = _model("F1 =~ y1 + y2 + y3 + y4")
    pmodel = m._pymc_model
    post = _posterior(pmodel, [_random_raw(pmodel, 5)])
    matrices = _matrices(m, post)
    lam = np.array([1.0] + [_beta(post, f"y{i}", "F1") for i in (2, 3, 4)])
    nu = np.array([_beta(post, f"y{i}", "Intercept") for i in (1, 2, 3, 4)])
    psi = _scalar(post, "sigma_F1") ** 2
    theta = np.diag([_scalar(post, f"sigma_y{i}") ** 2 for i in (1, 2, 3, 4)])
    sigma = psi * np.outer(lam, lam) + theta
    y = _frame()[["y1", "y2", "y3", "y4"]].to_numpy()
    expected = (y - nu) @ np.linalg.solve(sigma, psi * lam)
    expected_var = psi - psi**2 * lam @ np.linalg.solve(sigma, lam)

    mean, cov = sr.factor_score_moments(matrices, m._data, ["F1"])
    np.testing.assert_allclose(mean[0, 0, :, 0], expected, rtol=1e-10)
    np.testing.assert_allclose(cov[0, 0, 0, 0], expected_var, rtol=1e-10)


# ---------------------------------------------------------------------------
# PathModel API on a posterior of random draws
# ---------------------------------------------------------------------------

POLITICAL = """
ind60 =~ x1 + x2 + x3
dem60 =~ y1 + a*y2 + y3 + y4
dem65 =~ y5 + y6 + y7 + y8
dem60 ~ b*ind60
dem65 ~ ind60 + dem60
y1 ~~ y5
y2 ~~ y4 + y6
indirect := a*b
"""


@pytest.fixture(scope="module")
def political():
    from pathmc.paths import data_dir

    df = pd.read_csv(data_dir / "political_democracy.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pathmc.model(POLITICAL, data=df)
    pmodel = m._pymc_model
    draws = [_random_raw(pmodel, seed) for seed in range(8)]
    halves = [_posterior(pmodel, draws[:4]), _posterior(pmodel, draws[4:])]
    post = xr.concat(halves, dim="chain").assign_coords(chain=[0, 1])
    m._idata = xr.DataTree.from_dict({"posterior": post})
    return m


def test_table_has_every_loading_path_and_pair_once(political):
    table = political.parameter_table()
    loadings = table[table["op"] == "=~"]
    assert sorted(zip(loadings["lhs"], loadings["rhs"], strict=True)) == sorted(
        [("ind60", x) for x in ("x1", "x2", "x3")]
        + [("dem60", y) for y in ("y1", "y2", "y3", "y4")]
        + [("dem65", y) for y in ("y5", "y6", "y7", "y8")]
    )
    paths = table[table["section"] == "Regressions"]
    assert sorted(zip(paths["lhs"], paths["rhs"], strict=True)) == [
        ("dem60", "ind60"),
        ("dem65", "dem60"),
        ("dem65", "ind60"),
    ]
    covs = table[table["section"] == "Covariances"]
    assert sorted(zip(covs["lhs"], covs["rhs"], strict=True)) == [
        ("y1", "y5"),
        ("y2", "y4"),
        ("y2", "y6"),
    ]
    assert list(dict.fromkeys(table["section"])) == list(sr.SECTIONS)


def test_markers_are_fixed_without_an_interval(political):
    table = political.parameter_table()
    markers = table[table["fixed"]]
    assert sorted(markers["rhs"]) == ["x1", "y1", "y5"]
    assert (markers["mean"] == 1.0).all()
    assert markers[["sd", "hdi_low", "hdi_high", "r_hat"]].isna().all().all()
    assert markers["std_all"].notna().all()


def test_table_values_are_the_posterior_means(political):
    table = political.parameter_table().set_index(["lhs", "op", "rhs"])
    post = political._idata["posterior"]
    beta = post["beta_dem65"].sel(dem65_predictors="dem60")
    assert table.loc[("dem65", "~", "dem60"), "mean"] == pytest.approx(
        float(beta.mean())
    )
    sigma = post["sigma_ind60"].to_numpy()
    assert table.loc[("ind60", "~~", "ind60"), "mean"] == pytest.approx(
        float(np.mean(sigma**2))
    )
    load_a = post["rescov_load_a"].to_numpy()
    load_b = post["rescov_load_b"].to_numpy()
    assert table.loc[("y1", "~~", "y5"), "mean"] == pytest.approx(
        float(np.mean(load_a[..., 0] * load_b[..., 0]))
    )


def test_defined_parameter_is_the_product_of_its_labels(political):
    rows = political._sem_rows(political._idata)
    by_label = {r.label: r.draws for r in rows if r.label}
    indirect = next(r for r in rows if r.op == ":=")
    np.testing.assert_allclose(indirect.draws, by_label["a"] * by_label["b"])


def test_std_all_divides_by_the_implied_sds(political):
    rows = political._sem_rows(political._idata)
    moments = political.implied_moments()
    sd_y2 = np.sqrt(moments["cov"].sel(variable="y2", variable_="y2").to_numpy())
    total = political.total_effects()
    row = next(r for r in rows if r.op == "=~" and r.rhs == "y2")
    # Var(y2) = loading^2 Var(dem60) + residual variance.
    resid = next(r for r in rows if r.op == "~~" and r.lhs == r.rhs == "y2").draws
    var_dem60 = (sd_y2**2 - resid) / row.draws**2
    np.testing.assert_allclose(row.std_all, row.draws * np.sqrt(var_dem60) / sd_y2)
    np.testing.assert_allclose(
        total.sel(outcome="y2", cause="dem60").to_numpy(), row.draws
    )


def test_standardized_reports_std_all_of_labeled_terms(political):
    frame = political.standardized()
    table = political.parameter_table().set_index("label")
    assert sorted(frame.index) == ["a", "b"]
    for label in ("a", "b"):
        assert frame.loc[label, "mean"] == pytest.approx(table.loc[label, "std_all"])
    assert frame.loc["a", "outcome"] == "y2"
    assert frame.loc["a", "predictor"] == "dem60"


def test_factor_scores_have_one_row_per_observation(political):
    eap = political.factor_scores()
    assert list(eap.columns) == ["ind60", "dem60", "dem65"]
    assert len(eap) == len(political._data)
    draws = political.factor_scores("draws", random_seed=0)
    assert draws.dims == ("chain", "draw", "obs", "factor")
    assert draws.shape == (2, 4, len(political._data), 3)


def test_factor_scores_reject_an_unknown_kind(political):
    with pytest.raises(ValueError, match="'eap'"):
        political.factor_scores("bartlett")


def test_report_renders_every_section(political):
    report = political.sem_report(random_seed=0)
    text = report.to_text()
    for section in sr.SECTIONS:
        assert f"{section}:" in text
    assert "  ind60 =~" in text
    assert ".y2 ~~" in text
    assert "indirect := a*b" in text
    assert report.header["Free parameters"] == str(
        sr.free_parameter_count(political._spec, political._graph_info)
    )
    assert "PPP" in report.header
    assert report.fit is not None and report.fit.df == 77 - report.fit.n_free
    assert report.header["CRMR"] == f"{report.fit.crmr_mean:.3f}"
    assert "SRMR" not in report.header


def _correlation(cov: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    return cov / (sd[..., :, None] * sd[..., None, :])


def test_crmr_averages_the_off_diagonal_correlation_residuals():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 4))
    sample = a @ a.T + 4 * np.eye(4)
    b = rng.normal(size=(3, 4, 4))
    model = b @ np.swapaxes(b, -1, -2) + 4 * np.eye(4)
    resid = _correlation(sample) - _correlation(model)
    rows, cols = np.tril_indices(4, k=-1)
    expected = np.sqrt(np.mean(resid[:, rows, cols] ** 2, axis=-1))
    np.testing.assert_allclose(sr.crmr(sample, model), expected, rtol=1e-12)


def test_posterior_mean_measures_use_the_averaged_residuals(political):
    from pathmc.paths import data_dir

    measures = political.fit_measures(random_seed=0)
    moments = political.implied_moments()
    names = [str(v) for v in moments["cov"]["variable"].to_numpy()]
    values = pd.read_csv(data_dir / "political_democracy.csv")[names].to_numpy(float)
    sample = np.cov(values, rowvar=False, ddof=0)
    cov = moments["cov"].to_numpy()
    sd = np.sqrt(np.diag(sample))
    rows, cols = np.tril_indices(len(names))
    bentler = ((sample - cov.mean(axis=(0, 1))) / np.outer(sd, sd))[rows, cols]
    assert measures.srmr_mean == pytest.approx(np.sqrt(np.mean(bentler**2)))
    lower = np.tril_indices(len(names), k=-1)
    bollen = (_correlation(sample) - _correlation(cov).mean(axis=(0, 1)))[lower]
    assert measures.crmr_mean == pytest.approx(np.sqrt(np.mean(bollen**2)))
    assert measures.crmr.shape == measures.srmr.shape == (2, 4)
    assert measures.srmr_mean <= float(np.mean(measures.srmr))
    assert measures.crmr_mean <= float(np.mean(measures.crmr))
    assert "crmr" in measures.summary().index


def test_residual_correlations_are_observed_minus_implied(political):
    from pathmc.paths import data_dir

    moments = political.implied_moments()
    names = [str(v) for v in moments["cov"]["variable"].to_numpy()]
    values = pd.read_csv(data_dir / "political_democracy.csv")[names].to_numpy(float)
    observed = np.corrcoef(values, rowvar=False)
    implied = _correlation(moments["cov"].to_numpy())

    draws = political.residual_correlations("draws")
    assert draws.dims == ("chain", "draw", "variable", "variable_")
    np.testing.assert_allclose(draws.to_numpy(), observed - implied, atol=1e-12)

    mean = political.residual_correlations()
    assert list(mean.index) == list(mean.columns) == names
    np.testing.assert_allclose(
        mean.to_numpy(), observed - implied.mean(axis=(0, 1)), atol=1e-12
    )
    np.testing.assert_allclose(np.diag(mean.to_numpy()), 0.0, atol=1e-12)
    np.testing.assert_allclose(mean.to_numpy(), mean.to_numpy().T, atol=1e-12)
    rows, cols = np.tril_indices(len(names), k=-1)
    crmr = np.sqrt(np.mean(mean.to_numpy()[rows, cols] ** 2))
    assert crmr == pytest.approx(political.fit_measures(random_seed=0).crmr_mean)


def test_residual_correlations_reject_an_unknown_kind(political):
    with pytest.raises(ValueError, match="'mean'"):
        political.residual_correlations("median")


def test_report_without_diagnostics_drops_their_columns(political):
    report = political.sem_report(diagnostics=False, fit=False)
    assert report.columns[-1] == "Std.all"
    assert all(len(line.cells) == 5 for line in report.lines() if line.kind == "param")
    assert "PPP" not in report.header


@pytest.mark.parametrize(
    ("spec", "identification", "label"),
    [
        (CFA, "marker", "marker"),
        (CFA, "std_lv", "std_lv"),
        (
            "F1 =~ NA*y1 + y2 + y3\nF2 =~ y4 + y5 + y6",
            "marker",
            "marker; unit variance: F1",
        ),
        (
            "F1 =~ NA*y1 + y2 + y3\nF2 =~ NA*y4 + y5 + y6",
            "marker",
            "marker; unit variance: F1, F2",
        ),
    ],
)
def test_report_names_the_requested_identification(spec, identification, label):
    m = _model(spec, identification=identification)
    pmodel = m._pymc_model
    post = _posterior(pmodel, [_random_raw(pmodel, seed) for seed in range(2)])
    m._idata = xr.DataTree.from_dict({"posterior": post})
    report = m.sem_report(fit=False)
    assert report.header["Identification"] == label


def test_report_html_and_markdown(political):
    report = political.sem_report(fit=False)
    page = report._repr_html_()
    assert page.count("<table") == 1
    assert "Latent variables" in page
    assert "ind60 =~" in page
    markdown = report.to_markdown()
    assert "| **Regressions** |" in markdown
    assert "| &nbsp;&nbsp;x1 | 1.000 | fixed |" in markdown


TINY = "F =~ y1 + y2"


@pytest.fixture
def tiny():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(30, 2)) + 1.0, columns=["y1", "y2"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pathmc.model(TINY, data=df)
    n = 4
    draws = np.linspace(0.0, 1.0, n)[None]
    post = xr.Dataset(
        {
            "beta_y1": (
                ("chain", "draw", "y1_predictors"),
                (0.5 + 0.1 * draws)[..., None],
            ),
            "beta_y2": (
                ("chain", "draw", "y2_predictors"),
                np.stack([1.0 + 0.1 * draws, 0.8 + 0.2 * draws], axis=-1),
            ),
            "sigma_y1": (("chain", "draw"), 0.5 + 0.0 * draws),
            "sigma_y2": (("chain", "draw"), 0.6 + 0.0 * draws),
            "sigma_F": (("chain", "draw"), 1.0 + 0.0 * draws),
        },
        coords={
            "chain": [0],
            "draw": np.arange(n),
            "y1_predictors": ["Intercept"],
            "y2_predictors": ["Intercept", "F"],
        },
    )
    m._idata = xr.DataTree.from_dict({"posterior": post})
    return m


TINY_LATEX = r"""\begin{table}[htbp]
\centering
\caption{CFA \& more}
\label{tab:cfa}
\begin{tabular}{lrrrrr}
\toprule
Parameter & Estimate & SD & 94\% HDI low & 94\% HDI high & Std.all \\
\midrule
\multicolumn{6}{l}{\textit{Latent variables}} \\
\quad F =\textasciitilde{} & & & & & \\
\qquad y1 & 1.00 & fixed &  &  & 0.89 \\
\qquad y2 & 0.90 & 0.07 & 0.80 & 1.00 & 0.83 \\
\addlinespace
\multicolumn{6}{l}{\textit{Variances}} \\
\qquad .y1 & 0.25 & 0.00 & 0.25 & 0.25 & 0.20 \\
\qquad .y2 & 0.36 & 0.00 & 0.36 & 0.36 & 0.31 \\
\qquad F & 1.00 & 0.00 & 1.00 & 1.00 & 1.00 \\
\addlinespace
\multicolumn{6}{l}{\textit{Intercepts}} \\
\qquad .y1 & 0.55 & 0.04 & 0.50 & 0.60 & 0.49 \\
\qquad .y2 & 1.05 & 0.04 & 1.00 & 1.10 & 0.97 \\
\bottomrule
\end{tabular}
\par\smallskip
\begin{minipage}{\linewidth}\footnotesize Estimates are posterior means; intervals are 94\% HDIs. Std.all standardises by the model-implied SDs of both variables. Rows marked fixed are set by the identification. A leading '.' marks a residual (co)variance or an intercept.\end{minipage}
\end{table}"""


def test_latex_golden(tiny):
    report = tiny.sem_report(decimals=2, diagnostics=False, fit=False, loo=False)
    report.header.clear()
    assert report.to_latex(caption="CFA & more", label="tab:cfa") == TINY_LATEX


def _summary_variables(summary: pd.DataFrame) -> set[str]:
    return {str(label).split("[")[0] for label in summary.index}


def test_summary_reports_the_reported_scale_only(political):
    shown = _summary_variables(political.summary())
    assert not {v for v in shown if v.endswith("_raw")}
    assert {"beta_y2", "beta_dem65", "sigma_ind60", "rescov_corr"} <= shown


def test_summary_raw_view_keeps_the_sampled_parameters(political):
    shown = _summary_variables(political.summary(raw=True))
    assert {"beta_y2_raw", "lambda_marker_dem60_raw", "beta_y2"} <= shown


CONDITIONAL = """
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
F3 =~ y7 + y8 + y9
F3 ~ F1
"""


def test_conditional_summary_drops_per_row_draws():
    m = _model(CONDITIONAL, formulation="conditional")
    pmodel = m._pymc_model
    post = _posterior(pmodel, [_random_raw(pmodel, seed) for seed in range(2)])
    m._idata = xr.DataTree.from_dict({"posterior": post})
    per_row = {"F1", "F2", "F3", "F1_F2_joint", "F3_z"}
    per_row |= {f"mu_{v}" for v in ("F3", *COLUMNS[:9])}

    shown = _summary_variables(m.summary())
    assert not shown & per_row
    assert not {v for v in shown if "_raw" in v}
    assert {"chol_F1_F2_corr", "sigma_F3", "beta_F3", "beta_y2"} <= shown

    raw = _summary_variables(m.summary(raw=True))
    assert per_row & set(post.data_vars) <= raw
    assert "chol_F1_F2_raw" in raw


def test_outputs_require_a_measurement_model():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(20, 2)), columns=["x", "y"])
    m = pathmc.model("y ~ x", data=df)
    m._idata = xr.DataTree.from_dict({
        "posterior": xr.Dataset(coords={"chain": [0], "draw": [0]})
    })
    with pytest.raises(ValueError, match="no factor"):
        m.parameter_table()
    with pytest.raises(ValueError, match="no factor"):
        m.residual_correlations()


def test_outputs_require_a_fit():
    m = _model(CFA)
    with pytest.raises(RuntimeError, match="fit"):
        m.sem_report()
