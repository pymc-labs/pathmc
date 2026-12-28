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
"""Interventions on a latent node must sever it for descendants."""

import numpy as np
import pandas as pd
import pytest

import pathmc


def _pin(model: pathmc.PathModel, values: dict[str, dict[str, float]]) -> None:
    posterior = model._idata.posterior.copy(deep=True)
    for name, coefs in values.items():
        for predictor, value in coefs.items():
            posterior[name].loc[
                {f"{name.removeprefix('beta_')}_predictors": predictor}
            ] = value
    model._idata["posterior"] = posterior


def test_deterministic_latent_intervention_uses_the_held_value(mock_pymc_sample):
    """A held latent mediator must not leak its structural equation into sales."""
    rng = np.random.default_rng(1)
    spend = rng.normal(0.4, 1.0, size=40)
    frame = pd.DataFrame({"spend": spend, "sales": 1 + 0.3 * spend})
    model = pathmc.model(
        "awareness ~ spend\nsales ~ spend + awareness",
        data=frame,
        latent=["awareness"],
    )
    model.fit(draws=4, tune=1, chains=1, random_seed=1, compute_log_likelihood=False)
    _pin(
        model,
        {
            "beta_awareness": {"Intercept": 0.5, "spend": 2.0},
            "beta_sales": {"Intercept": 1.0, "spend": 0.3, "awareness": 4.0},
        },
    )
    model._idata.posterior["sigma_sales"] = (
        model._idata.posterior["sigma_sales"] * 0 + 1e-8
    )
    expected_spend = float(np.mean(spend))
    held_at_zero = 1 + 0.3 * expected_spend
    parent_leak = held_at_zero + 4 * (0.5 + 2 * expected_spend)

    ate = model.ate("sales", "awareness", values=(0, 1))
    assert float(ate.mean()) == pytest.approx(4.0)
    assert float(ate.mean()) != pytest.approx(0.0)

    do_zero = model.do(set={"awareness": 0})
    do_one = model.do(set={"awareness": 1})
    assert float(do_zero.mean("awareness")) == pytest.approx(0.0)
    predictive = model.do(set={"awareness": 0}, kind="predictive", random_seed=1)
    assert float(predictive.mean("sales")) == pytest.approx(held_at_zero, abs=1e-5)

    assert float(do_one.mean("awareness")) == pytest.approx(1.0)
    assert float(do_zero.mean("sales")) == pytest.approx(held_at_zero)
    assert float(do_one.mean("sales")) == pytest.approx(held_at_zero + 4)
    assert float(do_zero.mean("sales")) != pytest.approx(parent_leak)

    # Ancestor intervention still flows through the unsevered latent equation.
    assert float(model.do(set={"spend": 1}).mean("sales")) == pytest.approx(
        1 + 0.3 + 4 * (0.5 + 2)
    )
    # Controlled direct effect holds the mediator, so only the spend slope remains.
    cde = model.cate("sales", "spend", values=(0, 1), condition={"awareness": 0})
    assert float(cde.mean()) == pytest.approx(0.3)
    assert float(cde.mean()) != pytest.approx(8.3)


def test_stochastic_latent_intervention_replaces_the_named_rv(mock_pymc_sample):
    """do(M=0) must not add 4 times the factual posterior mean of M."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({
        "X": rng.normal(size=30),
        "Y": rng.normal(size=30),
    })
    model = pathmc.model(
        "M ~ X\nY ~ M",
        data=frame,
        latent=["M"],
        families={"M": "latent_normal"},
    )
    model.fit(draws=4, tune=1, chains=1, random_seed=1, compute_log_likelihood=False)
    _pin(
        model,
        {
            "beta_M": {"Intercept": 2.0, "X": 0.5},
            "beta_Y": {"Intercept": 1.0, "M": 4.0},
        },
    )
    posterior_m = float(model._idata.posterior["M"].mean())
    leaked = 1 + 4 * posterior_m

    assert float(model.ate("Y", "M", values=(0, 1)).mean()) == pytest.approx(4.0)
    held = model.do(set={"M": 0})
    assert float(held.mean("M")) == pytest.approx(0.0)
    assert float(held.mean("Y")) == pytest.approx(1.0)
    assert float(held.mean("Y")) != pytest.approx(leaked)


@pytest.mark.parametrize(
    ("outcome", "coefs", "held_mean", "ate_mean"),
    [
        ("Z ~ 4*L", {"Intercept": 10.0}, 26.0, 4.0),
        ("Z ~ W + 4*L", {"Intercept": 10.0, "W": 1.0}, 28.0, 4.0),
        ("Z ~ L:W", {"Intercept": 10.0, "L:W": 4.0}, 42.0, 8.0),
        (
            "Z ~ L + L:W",
            {"Intercept": 10.0, "L": 4.0, "L:W": 3.0},
            50.0,
            10.0,
        ),
    ],
)
def test_latent_reading_block_member_is_severed(
    mock_pymc_sample, outcome, coefs, held_mean, ate_mean
):
    """A latent that reads a ``~~`` member is inlined with the observed column.

    Replacing the outermost product that uses ``beta_L`` (``4*L`` or ``L:W``)
    drops the coefficient or the other factor. Descendants must use the held
    latent value itself. ``Y1`` is not the intervention, so a factual leak fails.
    """
    frame = pd.DataFrame({
        "X": np.zeros(8),
        "Y1": np.full(8, 1.5),
        "Y2": np.zeros(8),
        "W": np.full(8, 2.0),
        "Z": np.zeros(8),
    })
    model = pathmc.model(
        f"Y1 ~ X\nY2 ~ X\nY1 ~~ Y2\nL ~ Y1\n{outcome}",
        data=frame,
        latent=["L"],
    )
    model.fit(draws=4, tune=1, chains=1, random_seed=1, compute_log_likelihood=False)
    _pin(model, {"beta_L": {"Intercept": 0.0, "Y1": 1.0}, "beta_Z": coefs})

    held = model.do(set={"L": 4})
    assert float(held.mean("L")) == pytest.approx(4.0)
    assert float(held.mean("Z")) == pytest.approx(held_mean)
    assert float(model.ate("Z", "L", values=(0, 1)).mean()) == pytest.approx(ate_mean)


@pytest.mark.parametrize("kind", ["mean", "predictive"])
def test_intervention_distinguishes_identical_latent_equations(mock_pymc_sample, kind):
    frame = pd.DataFrame({"X": [1.0, 3.0], "Y1": [0.0, 0.0], "Y2": [0.0, 0.0]})
    model = pathmc.model(
        "L1 ~ 0 + 1*X\nL2 ~ 0 + 1*X\nY1 ~ 0 + 4*L1\nY2 ~ 0 + 5*L2",
        data=frame,
        latent=["L1", "L2"],
    )
    model.fit(random_seed=1, compute_log_likelihood=False)
    for name in ("sigma_Y1", "sigma_Y2"):
        model._idata.posterior[name] = model._idata.posterior[name] * 0 + 1e-8

    one_held = model.do(set={"L1": 9}, kind=kind, random_seed=1)
    assert float(one_held.mean("L2")) == pytest.approx(2)
    assert float(one_held.mean("Y1")) == pytest.approx(36)
    assert float(one_held.mean("Y2")) == pytest.approx(10)

    both_held = model.do(set={"L1": 9, "L2": -2}, kind=kind, random_seed=1)
    assert float(both_held.mean("Y1")) == pytest.approx(36)
    assert float(both_held.mean("Y2")) == pytest.approx(-10)


def test_latent_intervention_preserves_unrelated_block_path(mock_pymc_sample):
    frame = pd.DataFrame({
        "X": [1.0, 3.0],
        "A": [7.0, 11.0],
        "B": [2.0, 6.0],
        "Y": [0.0, 0.0],
        "Z": [0.0, 0.0],
    })
    model = pathmc.model(
        "A ~ 0 + 1*X\nB ~ 0 + 2*X\nA ~~ B\nL ~ 0 + 3*A\nZ ~ 0 + 3*B\nY ~ 0 + 4*L",
        data=frame,
        latent=["L"],
    )
    model.fit(random_seed=1, compute_log_likelihood=False)

    held = model.do(set={"L": 9})
    assert float(held.mean("Y")) == pytest.approx(36)
    assert float(held.mean("Z")) == pytest.approx(12)

    # The reported latent mean uses structural A = X. Y's estimation
    # predictor uses the measured A rows, which differ from X here.
    unheld = model.do()
    assert float(unheld.mean("L")) == pytest.approx(6)
    assert float(unheld.mean("Y")) == pytest.approx(108)


@pytest.mark.parametrize("latent", ["Y_predictors", "beta_Y"])
def test_latent_name_can_match_a_pymc_coordinate_or_parameter(mock_pymc_sample, latent):
    frame = pd.DataFrame({
        "X": [1.0, 3.0],
        "A": [7.0, 11.0],
        "B": [2.0, 6.0],
        "Y": [0.0, 0.0],
    })
    model = pathmc.model(
        f"A ~ 0 + 1*X\nB ~ 0 + 2*X\nA ~~ B\n{latent} ~ 0 + 3*A\nY ~ 0 + {latent}",
        data=frame,
        latent=[latent],
    )
    model.fit(random_seed=1, compute_log_likelihood=False)
    _pin(model, {"beta_Y": {latent: 4.0}})
    model._idata.posterior["sigma_Y"] = model._idata.posterior["sigma_Y"] * 0 + 1e-8

    held = model.do(set={latent: 9})
    assert float(held.mean("Y")) == pytest.approx(36)

    predictive = model.do(set={latent: 9}, kind="predictive", random_seed=1)
    assert float(predictive.mean("Y")) == pytest.approx(36)

    parent_held = model.do(set={"A": 9}, kind="predictive", random_seed=1)
    assert float(parent_held.mean(latent)) == pytest.approx(27)
    assert float(parent_held.mean("Y")) == pytest.approx(108)
