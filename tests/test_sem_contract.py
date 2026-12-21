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
"""Contracts between the marginal estimation model and the generative model.

A marginal posterior drives the conditional generative model behind
``do()`` and ``simulate()``, so both must name the same parameters with the
same coordinates. The marginal likelihood also has limits, each rejected
with an error that points at ``formulation="conditional"``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import pathmc

SEM = """
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
F3 =~ y7 + y8 + y9
F3 ~ F1 + F2 + x
y1 ~~ y4
y2 ~~ y4
"""
YS = [f"y{i}" for i in range(1, 10)]


def _frame(n=50, seed=0, columns=(*YS, "x")):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, len(columns))), columns=list(columns))


@pytest.mark.parametrize("identification", ["marker", "std_lv"])
def test_marginal_parameters_match_generative_model(identification):
    m = pathmc.model(SEM, data=_frame(), identification=identification)
    gen = m._gen_model
    draws = set(gen._pathmc_block_joint_rvs) | m._graph_info.endogenous
    expected = {rv.name for rv in gen.free_RVs} - draws
    assert {rv.name for rv in m._pymc_model.free_RVs} == expected
    for name in expected:
        assert m._pymc_model[name].type.shape == gen[name].type.shape, name
    for dim, labels in m._pymc_model.coords.items():
        if dim in gen.coords:
            assert list(labels) == list(gen.coords[dim]), dim


def test_default_formulation_is_marginal():
    m = pathmc.model(SEM, data=_frame())
    assert [rv.name for rv in m._pymc_model.observed_RVs] == ["sem_obs"]
    assert list(m._pymc_model.coords["sem_vars"]) == YS
    assert m._construction["formulation"] == "marginal"


def test_conditional_formulation_observes_each_indicator():
    m = pathmc.model(SEM, data=_frame(), formulation="conditional")
    observed = {rv.name for rv in m._pymc_model.observed_RVs}
    assert "sem_obs" not in observed
    assert {"y3", "y5", "y1_y2_y4_obs"} <= observed


def test_log_likelihood_is_per_row(mock_pymc_sample):
    m = pathmc.model(SEM, data=_frame(n=40))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        idata = m.fit(draws=10, tune=10, chains=2, random_seed=1)
    loglik = idata["log_likelihood"]["sem_obs"]
    assert loglik.sizes["chain"] == 2 and loglik.sizes["draw"] == 10
    assert loglik.ndim == 3 and 40 in loglik.shape


class TestRejections:
    def test_missing_indicator_needs_conditional(self):
        df = _frame()
        df.loc[3, "y5"] = np.nan
        with pytest.raises(NotImplementedError, match="formulation='conditional'"):
            pathmc.model(SEM, data=df)
        pathmc.model(SEM, data=df, formulation="conditional")

    def test_non_gaussian_indicator_needs_conditional(self):
        df = _frame()
        df["y3"] = (df["y3"] > 0).astype(int)
        with pytest.raises(NotImplementedError, match="formulation='conditional'"):
            pathmc.model(SEM, data=df, families={"y3": "bernoulli"})

    def test_nonlinear_term_needs_conditional(self):
        spec = "F1 =~ y1 + y2 + y3\nz ~ F1 + x + x:w"
        df = _frame(columns=("y1", "y2", "y3", "z", "x", "w"))
        with pytest.raises(NotImplementedError, match="interaction"):
            pathmc.model(spec, data=df)
        pathmc.model(spec, data=df, formulation="conditional")

    @pytest.mark.parametrize(
        "equation", ["z ~ F1 + x + F1:x", "z ~ logistic_saturation(F1, lam=l)"]
    )
    def test_nonlinear_factor_term_rejected(self, equation):
        spec = f"F1 =~ y1 + y2 + y3\n{equation}"
        with pytest.raises(NotImplementedError, match="nonlinear term"):
            pathmc.model(spec, formulation="conditional")

    def test_categorical_predictor_of_factor_rejected(self):
        spec = "F1 =~ y1 + y2 + y3\nF1 ~ C(region)"
        with pytest.raises(NotImplementedError, match="categorical"):
            pathmc.model(spec)

    @pytest.mark.parametrize(
        ("method", "kwargs"),
        [
            ("falsify", {}),
            ("refute_placebo", {"outcome": "y7", "treatment": "x"}),
            ("sensitivity", {"outcome": "y7", "treatment": "x"}),
            ("counterfactual", {"evidence": {}, "do": {"x": 1.0}}),
        ],
    )
    def test_methods_without_factor_support(self, method, kwargs):
        m = pathmc.model(SEM, data=_frame())
        with pytest.raises(NotImplementedError, match=f"{method}\\(\\) is not"):
            getattr(m, method)(**kwargs)

    def test_formulation_without_measurement_model(self):
        with pytest.raises(ValueError, match="no '=~'"):
            pathmc.model("Y ~ X", formulation="marginal")

    def test_unknown_formulation(self):
        with pytest.raises(ValueError, match="'conditional'"):
            pathmc.model(SEM, formulation="joint")

    def test_factor_name_clashes_with_column(self):
        df = _frame()
        df["F1"] = 0.0
        with pytest.raises(ValueError, match="also data columns"):
            pathmc.model(SEM, data=df)

    def test_reserved_name_clashes_with_column(self):
        spec = "F1 =~ y1 + y2 + y3\nF1 ~ sem_obs"
        df = _frame(columns=("y1", "y2", "y3", "sem_obs"))
        with pytest.raises(ValueError, match="reserved"):
            pathmc.model(spec, data=df)
