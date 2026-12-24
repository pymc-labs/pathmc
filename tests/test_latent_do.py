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
"""Cross-sectional do() that sets a latent node itself.

Earlier tests only intervene *through* a latent (``do(X)`` with ``X -> M``).
Setting the latent must reach its descendants. In ``Y ~ M`` the shift in the
mean of ``Y`` between ``do(M=hi)`` and ``do(M=lo)`` is ``(hi - lo) * beta_Y[M]``
for every posterior draw, which the tests compute directly from the posterior
rather than through ``do()``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import pathmc

HI, LO = 5.0, -5.0
SPEC = "M ~ X\nY ~ M\nM_obs ~ 0 + 1*M"


def _latent_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 120
    x = rng.normal(size=n)
    m_true = 0.8 * x + rng.normal(scale=0.3, size=n)
    y = 0.6 * m_true + rng.normal(scale=0.5, size=n)
    m_obs = np.full(n, np.nan)
    idx = rng.choice(n, size=40, replace=False)
    m_obs[idx] = m_true[idx] + rng.normal(scale=0.2, size=idx.size)
    return pd.DataFrame({"X": x, "Y": y, "M_obs": m_obs})


@pytest.fixture(scope="module", params=["latent_normal", "deterministic"])
def fitted(request, mock_pymc_sample_module):
    families = {"M": "latent_normal"} if request.param == "latent_normal" else {}
    m = pathmc.model(SPEC, data=_latent_data(), latent=["M"], families=families)
    m.fit(draws=50, tune=50, chains=2, random_seed=3)
    return m


def _expected_shift(m) -> float:
    beta = m._idata.posterior["beta_Y"].sel(Y_predictors="M").values
    return float((HI - LO) * beta.mean())


def test_mean_do_on_latent_reaches_descendant(fitted):
    hi = fitted.do(set={"M": HI}, kind="mean").mean("Y")
    lo = fitted.do(set={"M": LO}, kind="mean").mean("Y")
    np.testing.assert_allclose(hi - lo, _expected_shift(fitted), rtol=1e-6, atol=1e-8)


def test_predictive_do_on_latent_reaches_descendant(fitted):
    hi = fitted.do(set={"M": HI}, kind="predictive", random_seed=1).mean("Y")
    lo = fitted.do(set={"M": LO}, kind="predictive", random_seed=1).mean("Y")
    expected = _expected_shift(fitted)
    # Residual noise averages out over draws and rows; the shift is O(10).
    assert abs((hi - lo) - expected) < 0.05 * abs(expected) + 0.5


def test_do_on_latent_reports_set_value(fitted):
    result = fitted.do(set={"M": HI}, kind="mean")
    np.testing.assert_allclose(result.mean("M"), HI)


def test_predictive_do_resamples_imputed_rows(fitted):
    """Missing rows of an endogenous variable follow the intervention.

    ``M_obs ~ 0 + 1*M`` has two thirds of its rows missing. Under
    ``do(M=hi)`` every row of ``M_obs`` is centred on ``hi``; frozen posterior
    imputations would leave the missing rows near the fitted values instead.
    """
    data = _latent_data()
    missing = data["M_obs"].isna().to_numpy()
    result = fitted.do(set={"M": HI}, kind="predictive", random_seed=2)
    draws = result._ds["M_obs"]
    observed_rows = float(draws.isel(unit=np.where(~missing)[0]).mean())
    missing_rows = float(draws.isel(unit=np.where(missing)[0]).mean())
    sigma = float(fitted._idata.posterior["sigma_M_obs"].mean())
    assert abs(missing_rows - observed_rows) < 0.5 + 0.2 * sigma


def test_predictive_do_through_latent_resamples_it(fitted):
    """``do(X)`` moves ``Y`` through the latent by ``(hi - lo) * b_M * b_Y``.

    A stochastic latent's per-row draws are trace RVs. Freezing them would
    cut the path ``X -> M -> Y`` in predictive draws.
    """
    post = fitted._idata.posterior
    b_m = post["beta_M"].sel(M_predictors="X").values
    b_y = post["beta_Y"].sel(Y_predictors="M").values
    expected = float(((HI - LO) * b_m * b_y).mean())
    hi = fitted.do(set={"X": HI}, kind="predictive", random_seed=4).mean("Y")
    lo = fitted.do(set={"X": LO}, kind="predictive", random_seed=4).mean("Y")
    assert abs((hi - lo) - expected) < 0.1 * abs(expected) + 0.5
