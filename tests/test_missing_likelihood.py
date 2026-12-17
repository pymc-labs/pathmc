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
"""Missing endogenous values keep the requested likelihood and parent.

A NaN in an outcome used to short-circuit the likelihood to a masked
Normal and return the structural mean. Children then ignored the parent
on rows where it was measured. The scan compiler had the same family drop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm
import pytest
from pytensor.graph import ancestors
from pytensor.graph.traversal import explicit_graph_inputs
from scipy import stats

import pathmc

_FAMILY_OP = {
    "bernoulli": "BernoulliRV",
    "poisson": "PoissonRV",
    "negbinomial": "NegBinomialRV",
    "studentt": "StudentTRV",
    "gaussian": "NormalRV",
}
_SCALELESS = frozenset({"bernoulli", "poisson", "negbinomial"})


def _column_with_nans(values: np.ndarray, at: tuple[int, ...] = (1, 8)) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    out[list(at)] = np.nan
    return out


def _observed_op_name(model: pm.Model, var: str) -> str:
    return type(model[f"{var}_observed"].owner.op).__name__


def _eval(model: pm.Model, expr, point: dict[str, np.ndarray]) -> np.ndarray:
    """Evaluate *expr* at the value variables *point* actually names.

    Shared data stays implicit. A full ``initial_point`` is not a valid
    call: unused transformed values are not inputs of this graph.
    """
    (replaced,) = model.replace_rvs_by_values([expr])
    inputs = [var for var in model.rvs_to_values.values() if var.name in point]
    used = {var.name for var in explicit_graph_inputs((replaced,))}
    inputs = [var for var in inputs if var.name in used]
    fn = model.compile_fn(replaced, inputs=inputs)
    return np.asarray(fn({var.name: point[var.name] for var in inputs}), dtype=float)


def _mu_at_point(model: pm.Model, var: str, point: dict[str, np.ndarray]) -> np.ndarray:
    return _eval(model, model[f"mu_{var}"], point)


def _set_beta(model: pm.Model, var: str, values: dict[str, float]) -> np.ndarray:
    coords = list(model.coords[f"{var}_predictors"])
    beta = np.zeros(len(coords))
    for name, value in values.items():
        beta[coords.index(name)] = value
    return beta


@pytest.mark.parametrize(
    ("family", "draw"),
    [
        ("bernoulli", lambda rng, n: rng.binomial(1, 0.5, size=n)),
        ("poisson", lambda rng, n: rng.poisson(2, size=n)),
        ("negbinomial", lambda rng, n: rng.negative_binomial(3, 0.4, size=n)),
        ("studentt", lambda rng, n: rng.standard_t(4, size=n)),
    ],
)
def test_missing_outcome_keeps_requested_family(family: str, draw) -> None:
    rng = np.random.default_rng(14)
    n = 40
    y = _column_with_nans(draw(rng, n), at=(1, 8, 20))
    data = pd.DataFrame({"X": np.linspace(-1, 1, n), "Y": y})
    model = pathmc.model("Y ~ X", data=data, families={"Y": family})
    pymc_model = model.pymc_model

    assert _observed_op_name(pymc_model, "Y") == _FAMILY_OP[family]
    free = {rv.name for rv in pymc_model.free_RVs}
    assert "Y_unobserved" in free
    if family in _SCALELESS:
        assert "sigma_Y" not in free
    else:
        assert "sigma_Y" in free
        assert "nu_Y" in free
    assert "Y" in pymc_model.named_vars


def test_missing_bernoulli_logp_is_not_gaussian() -> None:
    """The imputed likelihood must match Bernoulli, not a Normal on the logit."""
    rng = np.random.default_rng(14)
    n = 40
    x = np.linspace(-1, 1, n)
    y = _column_with_nans(rng.binomial(1, 0.5, size=n), at=(1, 8, 20))
    model = pathmc.model(
        "Y ~ X",
        data=pd.DataFrame({"X": x, "Y": y}),
        families={"Y": "bernoulli"},
    )
    pymc_model = model.pymc_model
    point = dict(pymc_model.initial_point())
    point["beta_Y"] = _set_beta(pymc_model, "Y", {"Intercept": 0.2, "X": 1.5})

    observed = pymc_model["Y_observed"]
    compiled = float(np.sum(_eval(pymc_model, pm.logp(observed, observed), point)))
    mu = _mu_at_point(pymc_model, "Y", point)
    finite = np.isfinite(y)
    p = 1.0 / (1.0 + np.exp(-mu[finite]))
    bernoulli = float(stats.bernoulli.logpmf(y[finite], p).sum())
    gaussian = float(stats.norm.logpdf(y[finite], loc=mu[finite], scale=1.0).sum())
    assert compiled == pytest.approx(bernoulli)
    assert compiled != pytest.approx(gaussian, rel=1e-3, abs=1e-3)


def test_missing_gaussian_mediator_is_conditioned_on() -> None:
    """Observed mediator rows center the child; the structural mean does not."""
    rng = np.random.default_rng(6)
    n = 80
    x = rng.normal(size=n)
    m = 0.5 + 1.2 * x + rng.normal(scale=0.8, size=n)
    y = -0.2 + 2.0 * m + rng.normal(scale=0.25, size=n)
    m_obs = m.copy()
    m_obs[:8] = np.nan
    data = pd.DataFrame({"X": x, "M": m_obs, "Y": y})
    model = pathmc.model("M ~ X\nY ~ M", data=data)
    pymc_model = model.pymc_model

    ancestor_names = {
        node.name
        for node in ancestors([pymc_model["Y"]])
        if getattr(node, "name", None)
    }
    assert "M" in ancestor_names
    assert "M_unobserved" in ancestor_names

    point = dict(pymc_model.initial_point())
    point["beta_M"] = _set_beta(pymc_model, "M", {"Intercept": 0.5, "X": 1.2})
    point["beta_Y"] = _set_beta(pymc_model, "Y", {"Intercept": -0.2, "M": 2.0})
    point["sigma_Y_log__"] = np.asarray(
        pymc_model.rvs_to_transforms[pymc_model["sigma_Y"]].forward(0.25).eval()
    )
    # Imputations are free. Pin them to the measured parent so the child
    # likelihood is identified; a structural-mean plug-in still ignores them.
    point["M_unobserved"] = m[~np.isfinite(m_obs)]
    mu_y = _mu_at_point(pymc_model, "Y", point)
    mu_m = _mu_at_point(pymc_model, "M", point)
    observed = np.isfinite(m_obs)
    np.testing.assert_allclose(mu_y[observed], -0.2 + 2.0 * m[observed])
    assert np.max(np.abs(mu_y - (-0.2 + 2.0 * mu_m))) > 0

    compiled = float(np.sum(_eval(pymc_model, pm.logp(pymc_model["Y"], y), point)))
    expected = float(stats.norm.logpdf(y, loc=-0.2 + 2.0 * m, scale=0.25).sum())
    plugged = float(stats.norm.logpdf(y, loc=-0.2 + 2.0 * mu_m, scale=0.25).sum())
    assert compiled == pytest.approx(expected)
    assert abs(compiled - plugged) > 100


def test_missing_bernoulli_mediator_is_conditioned_on() -> None:
    rng = np.random.default_rng(3)
    n = 30
    x = rng.normal(size=n)
    m = rng.binomial(1, 0.5, size=n).astype(float)
    y = -0.4 + 1.5 * m + rng.normal(scale=0.2, size=n)
    m_obs = _column_with_nans(m, at=(0, 4, 9))
    data = pd.DataFrame({"X": x, "M": m_obs, "Y": y})
    model = pathmc.model(
        "M ~ X\nY ~ M",
        data=data,
        families={"M": "bernoulli"},
    )
    pymc_model = model.pymc_model
    assert _observed_op_name(pymc_model, "M") == "BernoulliRV"
    assert "sigma_M" not in {rv.name for rv in pymc_model.free_RVs}

    point = dict(pymc_model.initial_point())
    point["beta_Y"] = _set_beta(pymc_model, "Y", {"Intercept": -0.4, "M": 1.5})
    mu_y = _mu_at_point(pymc_model, "Y", point)
    observed = np.isfinite(m_obs)
    np.testing.assert_allclose(mu_y[observed], -0.4 + 1.5 * m[observed])


def test_unknown_family_with_missing_values_does_not_become_normal() -> None:
    data = pd.DataFrame({
        "X": [0.0, 1.0, 2.0],
        "Y": [0.0, np.nan, 1.0],
    })
    with pytest.raises(ValueError, match="family 'gamma'"):
        pathmc.model("Y ~ X", data=data, families={"Y": "gamma"})


def _panel(columns: dict[str, np.ndarray]) -> pd.DataFrame:
    n_units, _n_times = next(iter(columns.values())).shape
    rows = []
    for unit in range(n_units):
        for time, _ in enumerate(columns["X"][unit], start=1):
            row = {"unit": f"U{unit}", "time": time}
            for name, values in columns.items():
                row[name] = values[unit, time - 1]
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("family", "draw"),
    [
        ("bernoulli", lambda rng: rng.binomial(1, 0.5, size=(2, 4))),
        ("poisson", lambda rng: rng.poisson(2, size=(2, 4))),
        ("negbinomial", lambda rng: rng.negative_binomial(3, 0.4, size=(2, 4))),
        ("studentt", lambda rng: rng.standard_t(4, size=(2, 4))),
    ],
)
def test_panel_missing_outcome_keeps_requested_family(family: str, draw) -> None:
    rng = np.random.default_rng(14)
    y = draw(rng).astype(float)
    y[0, 2] = np.nan
    x = np.arange(8, dtype=float).reshape(2, 4)
    model = pathmc.model(
        "Y ~ lag(Y) + X",
        data=_panel({"X": x, "Y": y}),
        panel={"unit": "unit", "time": "time"},
        families={"Y": family},
    )
    pymc_model = model.pymc_model

    assert _observed_op_name(pymc_model, "Y") == _FAMILY_OP[family]
    free = {rv.name for rv in pymc_model.free_RVs}
    assert "Y_unobserved" in free
    if family in _SCALELESS:
        assert "sigma_Y" not in free
    else:
        assert "sigma_Y" in free
        assert "nu_Y" in free


def test_panel_unknown_family_with_missing_values_does_not_become_normal() -> None:
    data = _panel({
        "X": np.arange(8, dtype=float).reshape(2, 4),
        "Y": np.array([[0.0, 1.0, np.nan, 0.0], [1.0, 0.0, 1.0, 0.0]]),
    })
    with pytest.raises(ValueError, match="family 'gamma'"):
        pathmc.model(
            "Y ~ lag(Y) + X",
            data=data,
            panel={"unit": "unit", "time": "time"},
            families={"Y": "gamma"},
        )


def test_panel_missing_gaussian_mediator_is_conditioned_on() -> None:
    """A non-Gaussian panel still reads measured mediator rows, not ``mu``."""
    mediator = np.array([[0.2, 1.5, np.nan, -0.4], [0.8, np.nan, 1.1, -0.2]])
    data = _panel({
        "X": np.arange(8, dtype=float).reshape(2, 4),
        "M": mediator,
        "Y": np.zeros((2, 4)),
    })
    model = pathmc.model(
        "M ~ X\nY ~ M + lag(X)",
        data=data,
        panel={"unit": "unit", "time": "time"},
        families={"Y": "studentt"},
    )
    pymc_model = model.pymc_model
    ancestor_names = {
        node.name
        for node in ancestors([pymc_model["mu_Y"]])
        if getattr(node, "name", None)
    }
    assert "_obs_carry_M" in ancestor_names

    point = dict(pymc_model.initial_point())
    point["beta_M"] = _set_beta(pymc_model, "M", {"Intercept": 0.0, "X": 0.0})
    point["beta_Y"] = _set_beta(
        pymc_model, "Y", {"Intercept": 0.0, "M": 1.0, "lag(X)": 0.0}
    )
    mu_y = _mu_at_point(pymc_model, "Y", point)
    observed = np.isfinite(mediator.T)
    np.testing.assert_allclose(mu_y[observed], mediator.T[observed])
    # Missing cells fall back to the structural mean. A mean plug-in is 0
    # on the measured cells too, which is the failure this rejects.
    np.testing.assert_allclose(mu_y[~observed], 0.0)
    assert np.max(np.abs(mu_y[observed])) > 0
