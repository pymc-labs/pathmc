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
import xarray as xr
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
    point["beta_M"] = _set_beta(pymc_model, "M", {"Intercept": 0.6, "X": 0.1})
    point["beta_Y"] = _set_beta(
        pymc_model, "Y", {"Intercept": 0.0, "M": 2.0, "lag(X)": 0.0}
    )
    point["M_unobserved"] = np.array([0.0, 0.0])
    expected = np.nan_to_num(mediator.T)
    np.testing.assert_allclose(_mu_at_point(pymc_model, "Y", point), 2 * expected)

    mark = ~np.isfinite(mediator.T)
    point["M_unobserved"] = np.array([1.0, -1.5])
    expected[mark] = point["M_unobserved"]
    np.testing.assert_allclose(_mu_at_point(pymc_model, "Y", point), 2 * expected)
    np.testing.assert_allclose(_eval(pymc_model, pymc_model["M"], point), expected)
    np.testing.assert_allclose(
        _mu_at_point(pymc_model, "M", point),
        0.6 + 0.1 * data.X.to_numpy().reshape(2, 4).T,
    )


@pytest.mark.parametrize(
    "family", ["gaussian", "studentt", "bernoulli", "poisson", "negbinomial"]
)
def test_panel_shared_gap_and_joint_likelihood(family: str) -> None:
    continuous = family in ("gaussian", "studentt")
    values = np.array([[np.nan, np.nan, 1.0, np.inf], [1.0, 0.0, 1.0, 0.0]])
    x = np.arange(8, dtype=float).reshape(2, 4) / 10
    y = (x + 0.2).T
    model = pathmc.model(
        "M ~ X + lag(M)\nY ~ M + lag(M)",
        data=_panel({"X": x, "M": values, "Y": y.T}),
        panel={"unit": "unit", "time": "time"},
        families={"M": family, "Y": "studentt"},
    ).pymc_model

    point = dict(model.initial_point())
    point["beta_M"] = _set_beta(
        model, "M", {"Intercept": -0.2, "X": 0.3, "lag(M)": 0.2}
    )
    point["beta_Y"] = _set_beta(
        model, "Y", {"Intercept": 0.3, "M": 1.5, "lag(M)": -0.4}
    )
    point["M_unobserved"] = (
        np.array([0.7, -1.5, 0.2]) if continuous else np.array([1, 0, 1])
    )
    point["sigma_Y_log__"] = np.log(0.65)
    nu_y = 6.0
    point[model.rvs_to_values[model["nu_Y"]].name] = np.asarray(
        model.rvs_to_transforms[model["nu_Y"]].forward(nu_y).eval()
    )

    completed = values.T.copy()
    completed[~np.isfinite(completed)] = point["M_unobserved"]
    lagged = np.concatenate([np.nan_to_num(values.T[:1]), completed[:-1]])
    mu_m = -0.2 + 0.3 * x.T + 0.2 * lagged
    mu_y = 0.3 + 1.5 * completed - 0.4 * lagged
    if continuous:
        point["sigma_M_log__"] = np.log(0.4)
    if family == "gaussian":
        m_logp = stats.norm.logpdf(completed, loc=mu_m, scale=0.4)
        response = mu_m
    elif family == "studentt":
        nu = 4.5
        point[model.rvs_to_values[model["nu_M"]].name] = np.asarray(
            model.rvs_to_transforms[model["nu_M"]].forward(nu).eval()
        )
        m_logp = stats.t.logpdf(completed, nu, loc=mu_m, scale=0.4)
        response = mu_m
    elif family == "bernoulli":
        response = 1 / (1 + np.exp(-mu_m))
        m_logp = stats.bernoulli.logpmf(completed, response)
    elif family == "poisson":
        response = np.exp(mu_m)
        m_logp = stats.poisson.logpmf(completed, response)
    else:
        alpha = 2.0
        point["alpha_disp_M_log__"] = np.log(alpha)
        response = np.exp(mu_m)
        m_logp = stats.nbinom.logpmf(completed, alpha, alpha / (alpha + response))
    y_logp = stats.t.logpdf(y, nu_y, loc=mu_y, scale=0.65)

    states = model.replace_rvs_by_values([
        model[name] for name in ("M", "mu_M", "mu_Y")
    ])
    logp = model.logp(
        vars=[
            model[name] for name in ("M_observed", "M_unobserved", "_gap_logp_M", "Y")
        ]
    )
    evaluate = model.compile_fn(
        [*states, logp],
        inputs=model.value_vars,
        on_unused_input="ignore",
        mode="FAST_COMPILE",
    )
    m_actual, mu_m_actual, mu_y_actual, logp_actual = evaluate(point)
    np.testing.assert_allclose(m_actual, completed)
    np.testing.assert_allclose(mu_m_actual, response, atol=1e-12)
    np.testing.assert_allclose(mu_y_actual, mu_y)
    assert logp_actual == pytest.approx((m_logp + y_logp).sum())
    if not continuous:
        point["M_unobserved"][0] = -1
        assert evaluate(point)[-1] == -np.inf


@pytest.mark.parametrize("panel", [False, True])
def test_predictive_do_resamples_sparse_mediator(panel: bool) -> None:
    x = np.linspace(0, 2, 8).reshape(2, 4)
    m = x.copy()
    m[:, 1] = np.nan
    if panel:
        data = _panel({"X": x, "M": m, "Y": x})
        model = pathmc.model(
            "M ~ X\nY ~ M + lag(M)",
            data=data,
            panel={"unit": "unit", "time": "time"},
            families={"M": "studentt"},
        )
    else:
        data = pd.DataFrame({"X": x.ravel(), "M": m.ravel(), "Y": x.ravel()})
        model = pathmc.model("M ~ X\nY ~ M", data=data)

    pymc_model = model.pymc_model
    draw_params = {
        "beta_M": _set_beta(pymc_model, "M", {"X": 2.0}),
        "beta_Y": _set_beta(pymc_model, "Y", {"M": 3.0}),
        "sigma_M": np.asarray(1e-5),
        "sigma_Y": np.asarray(1e-5),
        "M_unobserved": np.full(2, -100.0),
    }
    if panel:
        draw_params["nu_M"] = np.asarray(4.0)
        draw_params["carry_innovations_M"] = np.full((4, 2), 100_000.0)
    dataset = xr.Dataset({
        name: (
            ("chain", "draw", *(f"{name}_dim_{axis}" for axis in range(value.ndim))),
            np.broadcast_to(value, (1, 3, *value.shape)),
        )
        for name, value in draw_params.items()
    })
    model._idata = xr.DataTree.from_dict({"posterior": dataset})
    predictions = model.do(
        set={"X": 1.5},
        kind="predictive",
        simulate_over="time" if panel else None,
        random_seed=19,
    ).dataset
    np.testing.assert_allclose(predictions["M"], 3.0, atol=0.001)
    np.testing.assert_allclose(predictions["Y"], 9.0, atol=0.001)
    if panel:
        forecast = model.predict(
            one_step_ahead=False, extend_inferencedata=False, random_seed=19
        ).posterior_predictive
        np.testing.assert_allclose(
            forecast["M"], np.broadcast_to(2 * x.T, (1, 3, 4, 2)), atol=0.001
        )
        np.testing.assert_allclose(
            forecast["Y"], np.broadcast_to(6 * x.T, (1, 3, 4, 2)), atol=0.001
        )


@pytest.mark.parametrize("family", ["gaussian", "studentt"])
def test_sparse_same_time_parent_is_sampled_in_mixed_panel(family: str) -> None:
    model = pathmc.model(
        "M ~ 0 + 2*X\nY ~ 0 + 3*M + 0*lag(X)",
        data=_panel({
            "X": np.full((1, 4), 10.0),
            "M": np.array([[20.0, np.nan, 20.0, 20.0]]),
            "Y": np.array([[60.0, 60.0, np.nan, 60.0]]),
        }),
        panel={"unit": "unit", "time": "time"},
        families={"M": family, "Y": "studentt"},
    )
    assert "carry_innovations_M" not in model.pymc_model.named_vars

    prior = model.sample_prior_predictive(draws=40, random_seed=19).prior
    m_prior = prior["M"].to_numpy()
    np.testing.assert_allclose(prior["M_unobserved"], m_prior[..., 1, :])
    np.testing.assert_allclose(prior["Y_unobserved"], prior["Y"].to_numpy()[..., 2, :])
    np.testing.assert_allclose(prior["mu_Y"], 3.0 * m_prior)
    assert ((m_prior - 20) / prior["sigma_M"].to_numpy()[..., None, None]).std() > 0.65

    draw_params = {
        "sigma_M": np.asarray(2.0),
        "sigma_Y": np.asarray(1e-5),
        "nu_Y": np.asarray(8.0),
        "M_unobserved": np.asarray([-300.0]),
        "Y_unobserved": np.asarray([-100.0]),
        "M": np.array([[20.0], [-300.0], [20.0], [20.0]]),
        "Y": np.array([[60.0], [60.0], [-100.0], [60.0]]),
    }
    if family == "studentt":
        draw_params["nu_M"] = np.asarray(8.0)
    model._idata = xr.DataTree.from_dict({
        "posterior": xr.Dataset({
            name: (
                ("chain", "draw", *(f"{name}_dim_{i}" for i in range(value.ndim))),
                np.broadcast_to(value, (1, 40, *value.shape)),
            )
            for name, value in draw_params.items()
        })
    })
    forecast = model.predict(
        one_step_ahead=False, extend_inferencedata=False, random_seed=19
    ).posterior_predictive
    assert forecast["M"].std() > 1.3
    np.testing.assert_allclose(forecast["Y"], 3 * forecast["M"], atol=0.001)

    held = model.do(
        set={"X": 10.0}, kind="predictive", simulate_over="time", random_seed=19
    ).dataset
    assert held["M"].std() > 1.3
    np.testing.assert_allclose(held["Y"], 3 * held["M"], atol=0.001)

    one_step = model.predict(
        extend_inferencedata=False, random_seed=19
    ).posterior_predictive
    np.testing.assert_allclose(one_step["M"].to_numpy()[..., 1, 0], -300.0)
    np.testing.assert_allclose(one_step["Y"].to_numpy()[..., 1, 0], -900.0, atol=0.001)


@pytest.mark.parametrize("family", ["bernoulli", "poisson", "negbinomial"])
def test_sparse_terminal_prior_reports_discrete_gap_draw(family: str) -> None:
    model = pathmc.model(
        "Y ~ 0 + 0*lag(X)",
        data=_panel({
            "X": np.ones((1, 4)),
            "Y": np.array([[0.0, 1.0, np.nan, 0.0]]),
        }),
        families={"Y": family},
        panel={"unit": "unit", "time": "time"},
    )
    prior = model.sample_prior_predictive(draws=40, random_seed=42).prior
    y = prior["Y"].to_numpy()
    assert np.issubdtype(y.dtype, np.integer)
    assert y.std() > 0
    np.testing.assert_array_equal(prior["Y_unobserved"], y[..., 2, :])


def test_sparse_bernoulli_prior_reuses_draw_for_child() -> None:
    model = pathmc.model(
        "M ~ 0 + 0*lag(X)\nY ~ 0 + 3*M",
        data=_panel({
            "X": np.ones((1, 4)),
            "M": np.array([[0.0, 1.0, np.nan, 0.0]]),
            "Y": np.zeros((1, 4)),
        }),
        families={"M": "bernoulli"},
        panel={"unit": "unit", "time": "time"},
    )
    prior = model.sample_prior_predictive(draws=40, random_seed=42).prior
    mediator = prior["M"].to_numpy()
    assert np.issubdtype(mediator.dtype, np.integer)
    np.testing.assert_array_equal(np.unique(mediator), [0, 1])
    np.testing.assert_array_equal(prior["M_unobserved"], mediator[..., 2, :])
    np.testing.assert_array_equal(prior["mu_Y"], 3 * mediator)


def test_sparse_panel_reports_measured_studentt_parent_with_its_family() -> None:
    model = pathmc.model(
        "M ~ 0 + 2*X\nY ~ 0 + 3*lag(M)",
        data=_panel({
            "X": np.full((1, 4), 10.0),
            "M": np.full((1, 4), 20.0),
            "Y": np.array([[60.0, 60.0, np.nan, 60.0]]),
        }),
        panel={"unit": "unit", "time": "time"},
        families={"M": "studentt"},
    )
    generative = model._predictive_gen_model()
    innovations = generative["carry_innovations_M"]
    assert type(innovations.owner.op).__name__ == _FAMILY_OP["studentt"]

    prior = model.sample_prior_predictive(draws=6, random_seed=19).prior
    np.testing.assert_allclose(
        prior["mu_Y"].to_numpy()[..., 1:, :],
        3 * prior["M"].to_numpy()[..., :-1, :],
    )
