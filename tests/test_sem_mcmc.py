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
"""MCMC fits of the classic SEM datasets.

The suite clamps every ``pm.sample`` to 50 tuning steps and 50 draws on one
chain (``conftest.SAMPLE_KWARGS``), so these tests check coarse recovery of
the published lavaan ML estimates, not posterior precision. Only the marginal
formulation is held to recovery: the conditional formulation samples a
factor score per row and needs far more tuning than the clamp allows, so it
is checked for a finite, well-shaped posterior only.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import pathmc
from conftest import SAMPLE_KWARGS
from pathmc.paths import data_dir

pytestmark = pytest.mark.slow

HS_SPEC = """
visual  =~ x1 + x2 + x3
textual =~ x4 + x5 + x6
speed   =~ x7 + x8 + x9
"""
HS_LOADINGS = {
    ("x2", "visual"): 0.554,
    ("x3", "visual"): 0.729,
    ("x5", "textual"): 1.113,
    ("x6", "textual"): 0.926,
    ("x8", "speed"): 1.180,
    ("x9", "speed"): 1.082,
}

PD_SPEC = """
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
PD_PATHS = {
    ("dem60", "ind60"): 1.483,
    ("dem65", "ind60"): 0.572,
    ("dem65", "dem60"): 0.837,
}


def _fit(spec, csv, formulation, seed):
    df = pd.read_csv(data_dir / csv)
    m = pathmc.model(spec, data=df, formulation=formulation)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(**SAMPLE_KWARGS, random_seed=seed, progressbar=False)
    return m


def _mean(m, lhs, rhs):
    da = m._idata.posterior[f"beta_{lhs}"]
    return float(da.sel({f"{lhs}_predictors": rhs}).mean())


@pytest.fixture(scope="module")
def hs_marginal():
    return _fit(HS_SPEC, "holzinger_swineford_1939.csv", "marginal", 1)


@pytest.mark.parametrize(("indicator", "factor"), list(HS_LOADINGS))
def test_marginal_recovers_hs1939_loadings(hs_marginal, indicator, factor):
    ref = HS_LOADINGS[(indicator, factor)]
    assert _mean(hs_marginal, indicator, factor) == pytest.approx(ref, abs=0.15)


def test_marginal_hs1939_factor_correlations_are_positive(hs_marginal):
    corr = hs_marginal._idata.posterior["chol_speed_textual_visual_corr"]
    off = corr.mean(("chain", "draw")).values[np.triu_indices(3, 1)]
    assert np.all(off > 0.15)


def test_marginal_recovers_political_democracy_paths():
    m = _fit(PD_SPEC, "political_democracy.csv", "marginal", 2)
    for (lhs, rhs), ref in PD_PATHS.items():
        assert _mean(m, lhs, rhs) == pytest.approx(ref, abs=0.2), (lhs, rhs)
    corr = m._idata.posterior["rescov_corr"]
    assert corr.sizes["rescov_pairs"] == 6
    assert np.all(np.abs(corr.values) < 1)


def test_conditional_hs1939_runs_and_scores_every_row():
    m = _fit(HS_SPEC, "holzinger_swineford_1939.csv", "conditional", 1)
    post = m._idata.posterior
    for indicator, factor in HS_LOADINGS:
        draws = post[f"beta_{indicator}"].sel({f"{indicator}_predictors": factor})
        assert np.all(np.isfinite(draws.values))
    assert post["visual"].shape[-1] == 301


def test_hs1939_fails_the_posterior_predictive_check(hs_marginal):
    """lavaan rejects this CFA (chi-square 85.3 on 24 df); so should the PPP."""
    measures = hs_marginal.fit_measures(random_seed=0)
    assert measures.df == 24
    assert measures.ppp < 0.01


def test_political_democracy_residual_covariances_improve_the_ppp():
    """Bollen's correlated errors fix the misfit of the plain three-factor SEM."""
    plain = "\n".join(line for line in PD_SPEC.splitlines() if "~~" not in line)
    with_pairs = _fit(PD_SPEC, "political_democracy.csv", "marginal", 3)
    without = _fit(plain, "political_democracy.csv", "marginal", 3)
    ppp_with = with_pairs.fit_measures(random_seed=0).ppp
    ppp_without = without.fit_measures(random_seed=0).ppp
    assert ppp_with > ppp_without
    assert ppp_with > 0.05
