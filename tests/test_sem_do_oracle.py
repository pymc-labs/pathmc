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
"""``do()`` on a fitted SEM against total effects computed in NumPy.

For each posterior draw the oracle builds the structural matrix ``B`` among
the factors, inverts ``I - B`` and scales by the indicator's loading. The
mean effect of ``ind60`` on an indicator of ``dem65`` is then
``loading * [(I - B)^-1][dem65, ind60]``. Neither the RAM code nor ``do()``
is used to compute it.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import pathmc
from pathmc.paths import data_dir

SPEC = """
ind60 =~ x1 + x2 + x3
dem60 =~ y1 + y2 + y3 + y4
dem65 =~ y5 + y6 + y7 + y8
dem60 ~ ind60
dem65 ~ ind60 + dem60
y1 ~~ y5
y2 ~~ y4 + y6
y3 ~~ y7
y4 ~~ y8
y6 ~~ y8
"""
FACTORS = ["ind60", "dem60", "dem65"]
HI, LO = 1.5, -0.5


@pytest.fixture(scope="module", params=["marginal", "conditional"])
def fitted(request, mock_pymc_sample_module):
    df = pd.read_csv(data_dir / "political_democracy.csv")
    m = pathmc.model(SPEC, data=df, formulation=request.param)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(draws=30, tune=30, chains=2, random_seed=5)
    return m


def _coef(m, lhs, rhs):
    da = m._idata.posterior[f"beta_{lhs}"]
    return da.sel({f"{lhs}_predictors": rhs}).values.reshape(-1)


def _total_effects(m):
    """``(I - B)^-1`` per draw, rows and columns in ``FACTORS`` order."""
    n = _coef(m, "dem60", "ind60").size
    b = np.zeros((n, 3, 3))
    b[:, 1, 0] = _coef(m, "dem60", "ind60")
    b[:, 2, 0] = _coef(m, "dem65", "ind60")
    b[:, 2, 1] = _coef(m, "dem65", "dem60")
    return np.linalg.inv(np.eye(3) - b)


@pytest.mark.parametrize(
    ("indicator", "factor"),
    [("y6", "dem65"), ("y5", "dem65"), ("y3", "dem60"), ("x2", "ind60")],
)
def test_mean_effect_of_ind60_is_loading_times_total_effect(fitted, indicator, factor):
    total = _total_effects(fitted)[:, FACTORS.index(factor), 0]
    preds = list(fitted._pymc_model.coords.get(f"{indicator}_predictors", []))
    loading = _coef(fitted, indicator, factor) if factor in preds else 1.0
    expected = float(np.mean((HI - LO) * loading * total))
    hi = fitted.do(set={"ind60": HI}, kind="mean").mean(indicator)
    lo = fitted.do(set={"ind60": LO}, kind="mean").mean(indicator)
    np.testing.assert_allclose(hi - lo, expected, rtol=1e-6)


def test_ate_on_endogenous_factor(fitted):
    total = _total_effects(fitted)[:, 2, 1]
    result = fitted.ate("y7", "dem60", values=(LO, HI))
    expected = float(np.mean((HI - LO) * _coef(fitted, "y7", "dem65") * total))
    np.testing.assert_allclose(float(np.mean(result.draws())), expected, rtol=1e-6)


def test_predictive_do_on_dem60_leaves_ind60_alone(fitted):
    """Intervening downstream does not move an upstream factor's indicators."""
    base = fitted.do(set={"dem60": LO}, kind="predictive", random_seed=3)
    moved = fitted.do(set={"dem60": HI}, kind="predictive", random_seed=3)
    for indicator in ("x1", "x2", "x3"):
        sd = float(np.std(base._ds[indicator].values))
        assert abs(moved.mean(indicator) - base.mean(indicator)) < 0.1 * sd


def test_total_effects_match_the_oracle_and_do(fitted):
    """``total_effects()`` agrees with ``(I - B)^-1`` and with ``ate()``."""
    totals = fitted.total_effects()
    oracle = _total_effects(fitted)
    for i, outcome in enumerate(FACTORS):
        for j, cause in enumerate(FACTORS[:i]):
            np.testing.assert_allclose(
                totals.sel(outcome=outcome, cause=cause).to_numpy().reshape(-1),
                oracle[:, i, j],
                rtol=1e-10,
            )
    result = fitted.ate("y7", "dem60", values=(LO, HI))
    per_unit = totals.sel(outcome="y7", cause="dem60").to_numpy().reshape(-1)
    np.testing.assert_allclose(
        float(np.mean(result.draws())), (HI - LO) * float(np.mean(per_unit)), rtol=1e-6
    )


def test_report_runs_on_either_formulation(fitted):
    report = fitted.sem_report(random_seed=0)
    assert report.header["Formulation"] == fitted._formulation
    assert ("LOO ELPD" in report.header) == (fitted._formulation == "marginal")
    paths = report.table[report.table["section"] == "Regressions"]
    assert len(paths) == 3
