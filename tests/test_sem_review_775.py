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
"""Regressions from the review of #775, each against an oracle outside pathmc.

Each test is ``xfail(strict=True)`` until the phase that fixes it lands, so
a fix that arrives early, or a test that stops reproducing, fails loudly.

- P1-1: the conditional pair likelihood against a hand-written bivariate
  normal of the structural residuals, when the parent is imputed.
- P1-2: a labeled first loading under ``std_lv`` builds in both formulations.
- P1-3: labeled, path and defined effects equal the anchor's own draws.
- P2-4: free-parameter counts against a hand count of the model's terms.
- P2-5: the prior predictive names every indicator; one edge per covariance.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytensor.tensor as pt
import pytest
import xarray as xr
from scipy import stats
from test_sem_factor_scale import _evaluate
from test_sem_results import _posterior, _random_raw

import pathmc
from pathmc import sem_results as sr
from pathmc.measurement import identification_warnings
from pathmc.parse import parse_spec


def _frame(columns: list[str], n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, 1))
    values = 0.6 * base + rng.normal(size=(n, len(columns)))
    return pd.DataFrame(values + 1.0, columns=columns)


def _quiet_model(spec: str, data: pd.DataFrame | None = None, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pathmc.model(spec, data=data, **kwargs)


def _with_posterior(m: pathmc.PathModel, n_draws: int = 3) -> pathmc.PathModel:
    pmodel = m._pymc_model
    post = _posterior(pmodel, [_random_raw(pmodel, s) for s in range(n_draws)])
    m._idata = xr.DataTree.from_dict({"posterior": post})
    return m


def _constrained_to_value(pmodel, rv, values: dict[str, np.ndarray]) -> np.ndarray:
    value = np.asarray(values[rv.name], dtype=float)
    transform = pmodel.rvs_to_transforms.get(rv)
    if transform is not None:
        value = transform.forward(pt.as_tensor(value), *rv.owner.inputs).eval()
    return value


def _model_logp(pmodel, values: dict[str, np.ndarray]) -> float:
    """Joint log density of every term, free RVs set on the constrained scale."""
    logp = pmodel.compile_logp(jacobian=False)
    point = {
        pmodel.rvs_to_values[rv].name: _constrained_to_value(pmodel, rv, values)
        for rv in pmodel.free_RVs
    }
    return float(logp(point))


# P1-1 -----------------------------------------------------------------------

PAIR_WITH_PATH = """
F =~ y1 + y2 + y3 + y4
y2 ~ 2*y1
y1 ~~ y2
"""

PAIR_WITHOUT_PATH = """
F =~ y1 + y2 + y3 + y4
y1 ~~ y2
"""


def _pair_logp_change(spec: str, path: float) -> tuple[float, float]:
    """Model and oracle change in log density as imputed ``y1`` moves.

    The oracle is the bivariate normal of the structural residuals
    ``y1 - mu1`` and ``y2 - mu2 - path * y1`` with the pair's covariance.
    """
    df = _frame(["y1", "y2", "y3", "y4"])
    df.loc[0, "y1"] = np.nan
    m = _quiet_model(spec, df, formulation="conditional")
    pmodel = m._pymc_model
    values = _random_raw(pmodel, 0)
    imputed = next(rv.name for rv in pmodel.free_RVs if rv.name.endswith("_unobserved"))
    names = ["beta_y1", "beta_y2", "F", "sigma_y1", "sigma_y2"]
    reported = _evaluate(pmodel, values, [*names, "rescov_load_a", "rescov_load_b"])
    a = float(reported["rescov_load_a"][0])
    b = float(reported["rescov_load_b"][0])
    theta = np.array([
        [reported["sigma_y1"] ** 2 + a**2, a * b],
        [a * b, reported["sigma_y2"] ** 2 + b**2],
    ])
    f0 = float(reported["F"][0])
    preds = list(pmodel.coords["y2_predictors"])
    beta_y2 = dict(zip(preds, np.asarray(reported["beta_y2"]), strict=True))
    m1 = float(np.asarray(reported["beta_y1"])[0]) + f0  # marker loading 1
    m2 = beta_y2["Intercept"] + beta_y2["F"] * f0
    y2 = float(df.loc[0, "y2"])

    def oracle(y1: float) -> float:
        residual = [y1 - m1, y2 - m2 - path * y1]
        return float(stats.multivariate_normal(np.zeros(2), theta).logpdf(residual))

    lo, hi = -0.8, 1.4
    at_lo = dict(values, **{imputed: np.array([lo])})
    at_hi = dict(values, **{imputed: np.array([hi])})
    observed = _model_logp(pmodel, at_hi) - _model_logp(pmodel, at_lo)
    return observed, oracle(hi) - oracle(lo)


def test_pair_oracle_matches_the_likelihood_without_a_path():
    # Control: with no path between the pair, the existing likelihood is
    # correct, so this checks the oracle's names, means and covariance.
    observed, expected = _pair_logp_change(PAIR_WITHOUT_PATH, path=0.0)
    assert observed == pytest.approx(expected, rel=1e-8, abs=1e-10)


def test_conditional_pair_rejects_a_path_from_an_imputed_member():
    # The pair's joint density would need the imputed y1 inside itself.
    df = _frame(["y1", "y2", "y3", "y4"])
    df.loc[0, "y1"] = np.nan
    with pytest.raises(NotImplementedError, match=r"'y2' regresses on 'y1'.*missing"):
        _quiet_model(PAIR_WITH_PATH, df, formulation="conditional")


def test_conditional_pair_with_a_path_reads_observed_parent():
    # With y1 observed the pair density is the bivariate normal of the
    # structural residuals y1 - mu1 and y2 - mu2 - 2*y1.
    df = _frame(["y1", "y2", "y3", "y4"])
    m = _quiet_model(PAIR_WITH_PATH, df, formulation="conditional")
    pmodel = m._pymc_model
    values = _random_raw(pmodel, 0)
    names = ["beta_y1", "beta_y2", "F", "sigma_y1", "sigma_y2"]
    reported = _evaluate(pmodel, values, [*names, "rescov_load_a", "rescov_load_b"])
    a = float(reported["rescov_load_a"][0])
    b = float(reported["rescov_load_b"][0])
    theta = np.array([
        [reported["sigma_y1"] ** 2 + a**2, a * b],
        [a * b, reported["sigma_y2"] ** 2 + b**2],
    ])
    preds = list(pmodel.coords["y2_predictors"])
    beta_y2 = dict(zip(preds, np.asarray(reported["beta_y2"]), strict=True))
    f = np.asarray(reported["F"])
    y1, y2 = df["y1"].to_numpy(), df["y2"].to_numpy()
    mu1 = float(np.asarray(reported["beta_y1"])[0]) + f  # marker loading 1
    mu2 = beta_y2["Intercept"] + beta_y2["F"] * f + 2.0 * y1
    residuals = np.column_stack([y1 - mu1, y2 - mu2])
    expected = stats.multivariate_normal(np.zeros(2), theta).logpdf(residuals).sum()
    logp = pmodel.compile_logp(vars=[pmodel["y1_y2_obs"]], jacobian=False)
    point = {
        pmodel.rvs_to_values[rv].name: _constrained_to_value(pmodel, rv, values)
        for rv in pmodel.free_RVs
    }
    assert float(logp(point)) == pytest.approx(expected, rel=1e-8)


# P1-2 -----------------------------------------------------------------------


@pytest.mark.parametrize("formulation", ["marginal", "conditional"])
def test_std_lv_labeled_first_loading_is_free(formulation):
    df = _frame(["y1", "y2", "y3"])
    m = _quiet_model(
        "F =~ a*y1 + y2 + y3",
        df,
        identification="std_lv",
        formulation=formulation,
    )
    table = _with_posterior(m).parameter_table().set_index(["lhs", "op", "rhs"])
    row = table.loc[("F", "=~", "y1")]
    assert row["label"] == "a"
    assert not row["fixed"]


# P1-3 -----------------------------------------------------------------------

STD_LV_ANCHOR = """
F =~ 0*y1 + a*y2 + y3 + y4
doubled := a * 2
"""


@pytest.mark.parametrize("formulation", ["marginal", "conditional"])
def test_effects_read_the_std_lv_anchor_draws(formulation):
    df = _frame(["y1", "y2", "y3", "y4"])
    m = _with_posterior(
        _quiet_model(
            STD_LV_ANCHOR, df, identification="std_lv", formulation=formulation
        )
    )
    anchor = m._idata["posterior"]["lambda_marker_F"].to_numpy().reshape(-1)
    table = m.parameter_table().set_index("label")
    assert table.loc["a", "mean"] == pytest.approx(anchor.mean())
    path = np.asarray(m.effect("F -> y2").draws).reshape(-1)
    np.testing.assert_allclose(path, anchor)
    # effect() takes paths; labels and := parameters are summarised here.
    summary = m.effects_summary()
    assert summary.loc["a", "mean"] == pytest.approx(anchor.mean())
    assert summary.loc["a", "sd"] == pytest.approx(anchor.std(), rel=1e-6)
    assert summary.loc["doubled", "mean"] == pytest.approx(2.0 * anchor.mean())
    assert summary.loc["doubled", "sd"] == pytest.approx(2.0 * anchor.std(), rel=1e-6)


def test_effect_names_the_summary_for_a_label():
    m = _with_posterior(
        _quiet_model(
            STD_LV_ANCHOR, _frame(["y1", "y2", "y3", "y4"]), identification="std_lv"
        )
    )
    with pytest.raises(ValueError, match="effects_summary"):
        m.effect("a")


# P2-4 -----------------------------------------------------------------------

STOCHASTIC_MEDIATOR = """
F =~ y1 + y2 + y3
M ~ 0 + x
out ~ M
"""


def test_free_count_includes_a_stochastic_latent_disturbance():
    # Hand count: loadings y2, y3 (2); intercepts y1-y3 (3); residual SDs
    # y1-y3 (3); var(F) (1); M ~ x (1); sigma_M (1); out ~ M, its intercept
    # and its SD (3). Fourteen.
    m = _quiet_model(
        STOCHASTIC_MEDIATOR,
        _frame(["y1", "y2", "y3", "x", "out"]),
        latent=["M"],
        families={"M": "latent_normal"},
    )
    assert sr.free_parameter_count(m._spec, m._graph_info, m._families) == 14


FREE_PARAMETER_CASES = {
    "pairs": (
        "ind60 =~ x1 + x2 + x3\ndem60 =~ y1 + y2 + y3 + y4\n"
        "dem60 ~ ind60\ny1 ~~ y3\ny2 ~~ y4",
        {},
    ),
    "std_lv": ("F1 =~ y1 + y2 + y3\nF2 =~ y4 + y5 + y6", {"identification": "std_lv"}),
    "second_order": (
        "F1 =~ y1 + y2 + y3\nF2 =~ y4 + y5 + y6\nG =~ F1 + F2",
        {},
    ),
    "stochastic_mediator": (
        STOCHASTIC_MEDIATOR,
        {"latent": ["M"], "families": {"M": "latent_normal"}},
    ),
}


def _covariance_key(lhs: str, op: str, rhs: str) -> tuple[str, str, str]:
    if op == "~~" and rhs and lhs != rhs:
        lhs, rhs = sorted((lhs, rhs))
    return lhs, op, rhs


@pytest.mark.parametrize("case", sorted(FREE_PARAMETER_CASES))
@pytest.mark.parametrize("formulation", ["marginal", "conditional"])
def test_free_parameters_are_the_free_table_rows(case, formulation):
    spec, kwargs = FREE_PARAMETER_CASES[case]
    if formulation == "marginal" and "families" in kwargs:
        pytest.skip("a latent_normal latent needs the conditional formulation")
    measurements = parse_spec(spec).measurements
    factors = {m.factor for m in measurements}
    indicators = {t.variable for m in measurements for t in m.indicators}
    extra = ["x", "out"] if "families" in kwargs else []
    columns = sorted(indicators - factors) + extra
    m = _with_posterior(
        _quiet_model(spec, _frame(columns), formulation=formulation, **kwargs)
    )
    table = m.parameter_table()
    free_rows = table.loc[~table["fixed"].astype(bool)]
    expected = sorted(
        _covariance_key(*row)
        for row in free_rows[["lhs", "op", "rhs"]].itertuples(index=False)
    )
    listed = sr.free_parameters(m._spec, m._graph_info, m._families)
    assert sorted(_covariance_key(*p) for p in listed) == expected
    assert sr.free_parameter_count(m._spec, m._graph_info, m._families) == len(expected)


def test_t_rule_counts_an_na_factor_as_unit_variance():
    # NA* frees y1, so F has unit variance: 3 loadings + 3 intercepts + 3
    # residual SDs = 9 free parameters against 3*4/2 + 3 = 9 moments.
    messages = identification_warnings(parse_spec("F =~ NA*y1 + y2 + y3"))
    assert not [msg for msg in messages if "t-rule" in msg]


# P2-5 -----------------------------------------------------------------------


@pytest.mark.parametrize("formulation", ["marginal", "conditional"])
def test_prior_predictive_names_every_indicator(formulation):
    # The generative model draws outcomes as free variables, so a path
    # model's prior draws sit in the ``prior`` group; indicators follow it.
    m = _quiet_model(
        "F =~ y1 + y2 + y3 + y4\ny1 ~~ y2",
        _frame(["y1", "y2", "y3", "y4"]),
        formulation=formulation,
    )
    prior = m.sample_prior_predictive(draws=5, random_seed=0)
    assert {"y1", "y2", "y3", "y4"} <= set(prior["prior"].data_vars)
    assert "y1_y2_obs" not in prior["prior_predictive"].data_vars


def test_graph_draws_one_edge_per_factor_covariance():
    m = _quiet_model("F1 =~ y1 + y2 + y3\nF2 =~ y4 + y5 + y6\nF1 ~~ F2")
    edges = [
        line
        for line in m.graph().source.splitlines()
        if "F1" in line and "F2" in line and "~~" in line
    ]
    assert len(edges) == 1
