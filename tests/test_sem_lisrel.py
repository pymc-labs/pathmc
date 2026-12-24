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
"""``PathModel.lisrel_matrices()``: the textbook blocks of the RAM matrices."""

from __future__ import annotations

import warnings

import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from test_sem_results import _posterior, _random_raw

import pathmc

PAIRS = """
ind60 =~ x1 + x2 + x3
dem60 =~ y1 + y2 + y3 + y4
dem65 =~ y5 + y6 + y7 + y8
dem60 ~ ind60
dem65 ~ ind60 + dem60
y1 ~~ y5
y2 ~~ y4
"""

MIMIC = """
F =~ y1 + y2 + y3
F ~ w1 + w2
"""

OBSERVED_MEDIATOR = """
F =~ y1 + y2 + y3
m ~ F
z ~ m
"""


def _fitted(spec: str, columns: list[str], **kwargs) -> pathmc.PathModel:
    rng = np.random.default_rng(0)
    base = rng.normal(size=(60, 1))
    values = 0.6 * base + rng.normal(size=(60, len(columns)))
    df = pd.DataFrame(values + 1.0, columns=columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pathmc.model(spec, data=df, **kwargs)
    pmodel = m._pymc_model
    post = _posterior(pmodel, [_random_raw(pmodel, s) for s in range(3)])
    m._idata = xr.DataTree.from_dict({"posterior": post})
    return m


def _pairs(**kwargs) -> pathmc.PathModel:
    columns = [f"x{i}" for i in range(1, 4)] + [f"y{i}" for i in range(1, 9)]
    return _fitted(PAIRS, columns, **kwargs)


@pytest.mark.parametrize("formulation", ["marginal", "conditional"])
@pytest.mark.parametrize("identification", ["marker", "std_lv"])
def test_lisrel_blocks_compose_to_the_implied_covariance(formulation, identification):
    # Lambda (I - B)^-1 Psi (I - B)^-T Lambda^T + Theta, written out by hand.
    m = _pairs(formulation=formulation, identification=identification)
    ds = m.lisrel_matrices()
    lam, b, psi, theta = (
        ds[k].to_numpy() for k in ("sem_Lambda", "sem_B", "sem_Psi", "sem_Theta")
    )
    inv = np.linalg.inv(np.eye(b.shape[-1]) - b)
    sigma = (
        lam @ inv @ psi @ np.swapaxes(inv, -1, -2) @ np.swapaxes(lam, -1, -2) + theta
    )
    observed = [str(v) for v in ds["sem_observed"].to_numpy()]
    implied = m.implied_moments()["cov"].sel(variable=observed, variable_=observed)
    np.testing.assert_allclose(sigma, implied.to_numpy(), rtol=1e-10, atol=1e-12)


def test_lisrel_entries_are_the_reported_coefficients():
    m = _pairs()
    ds = m.lisrel_matrices()
    post = m._idata["posterior"]
    lam = ds["sem_Lambda"]
    np.testing.assert_array_equal(lam.sel(sem_observed="x1", sem_latent="ind60"), 1.0)
    np.testing.assert_allclose(
        lam.sel(sem_observed="y2", sem_latent="dem60"),
        post["beta_y2"].sel(y2_predictors="dem60"),
    )
    assert float(np.abs(lam.sel(sem_observed="y2", sem_latent="ind60")).max()) == 0
    np.testing.assert_allclose(
        ds["sem_B"].sel(sem_latent="dem65", sem_latent_="dem60"),
        post["beta_dem65"].sel(dem65_predictors="dem60"),
    )
    np.testing.assert_allclose(
        ds["sem_nu"].sel(sem_observed="y3"),
        post["beta_y3"].sel(y3_predictors="Intercept"),
    )
    np.testing.assert_allclose(
        ds["sem_Theta"].sel(sem_observed="y3", sem_observed_="y3"),
        post["sigma_y3"] ** 2,
    )
    np.testing.assert_allclose(
        ds["sem_Psi"].sel(sem_latent="dem60", sem_latent_="dem60"),
        post["sigma_dem60"] ** 2,
    )
    paired = ds["sem_Theta"].sel(sem_observed="y1", sem_observed_="y5")
    assert float(np.abs(paired).min()) > 0
    assert "sem_Gamma" not in ds


def test_covariate_effects_are_in_gamma():
    m = _fitted(MIMIC, ["y1", "y2", "y3", "w1", "w2"])
    ds = m.lisrel_matrices()
    np.testing.assert_allclose(
        ds["sem_Gamma"].sel(sem_variable="F", sem_covariate="w2"),
        m._idata["posterior"]["beta_F"].sel(F_predictors="w2"),
    )


def test_observed_path_is_in_the_ram_matrix_only():
    m = _fitted(OBSERVED_MEDIATOR, ["y1", "y2", "y3", "m", "z"])
    ds = m.lisrel_matrices()
    np.testing.assert_allclose(
        ds["sem_A"].sel(sem_variable="z", sem_variable_="m"),
        m._idata["posterior"]["beta_z"].sel(z_predictors="m"),
    )
    np.testing.assert_allclose(
        ds["sem_Lambda"].sel(sem_observed="m", sem_latent="F"),
        m._idata["posterior"]["beta_m"].sel(m_predictors="F"),
    )


def test_add_to_posterior_stores_the_matrices_once():
    m = _pairs()
    returned_by_fit = m._idata
    before = set(returned_by_fit["posterior"].data_vars)
    ds = m.lisrel_matrices(add_to_posterior=True)
    m.lisrel_matrices(add_to_posterior=True)
    post = returned_by_fit["posterior"]
    assert set(post.data_vars) == before | set(ds.data_vars)
    summary = az.summary(m._idata, var_names=["sem_Lambda"], round_to="none")
    assert "sem_Lambda[y2, dem60]" in summary.index


def test_lisrel_matrices_need_a_fitted_measurement_model():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(30, 2)), columns=["x", "y"])
    path = pathmc.model("y ~ x", data=df)
    path._idata = xr.DataTree.from_dict({
        "posterior": xr.Dataset(coords={"chain": [0], "draw": [0]})
    })
    with pytest.raises(ValueError, match="measurement models"):
        path.lisrel_matrices()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unfitted = pathmc.model(
            "F =~ y1 + y2 + y3",
            data=pd.DataFrame(rng.normal(size=(30, 3)), columns=["y1", "y2", "y3"]),
        )
    with pytest.raises(RuntimeError):
        unfitted.lisrel_matrices()
