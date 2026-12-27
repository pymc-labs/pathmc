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
"""Gate tests for M15: Random slopes."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pathmc


@pytest.fixture()
def panel_data():
    """Panel: 3 regions, 20 weeks, Y ~ X with varying slopes."""
    rng = np.random.default_rng(42)
    regions = ["A", "B", "C"]
    true_slopes = {"A": 0.3, "B": 0.8, "C": 1.5}
    rows = []
    for region in regions:
        for week in range(1, 21):
            x = rng.normal()
            y = 2.0 + true_slopes[region] * x + rng.normal(scale=0.3)
            rows.append({"region": region, "week": week, "X": x, "Y": y})
    return pd.DataFrame(rows)


class TestRandomSlopeCompilation:
    """Random slope RVs are created in the PyMC model."""

    def test_slope_rvs_exist(self, panel_data):
        model = pathmc.model(
            "Y ~ X",
            data=panel_data,
            panel={"unit": "region", "time": "week"},
            pooling={"intercept": True, "slopes": ["X"]},
        )
        rv_names = {rv.name for rv in model.pymc_model.free_RVs}
        assert "slope_Y_X" in model.pymc_model.named_vars
        assert "slope_Y_X_offset" in rv_names
        assert "mu_slope_Y_X" in rv_names
        assert "sigma_slope_Y_X" in rv_names

    def test_slope_has_unit_dim(self, panel_data):
        model = pathmc.model(
            "Y ~ X",
            data=panel_data,
            panel={"unit": "region", "time": "week"},
            pooling={"intercept": True, "slopes": ["X"]},
        )
        rv_names = {rv.name for rv in model.pymc_model.free_RVs}
        assert "slope_Y_X" in model.pymc_model.named_vars
        assert "slope_Y_X_offset" in rv_names
        coords = model.pymc_model.coords
        assert "unit" in coords

    def test_intercept_also_random(self, panel_data):
        model = pathmc.model(
            "Y ~ X",
            data=panel_data,
            panel={"unit": "region", "time": "week"},
            pooling={"intercept": True, "slopes": ["X"]},
        )
        rv_names = {rv.name for rv in model.pymc_model.free_RVs}
        assert "alpha_Y" in model.pymc_model.named_vars
        assert "alpha_Y_offset" in rv_names

    def test_fixed_coefficients_unchanged(self, panel_data):
        """Beta for X still exists as a fixed effect."""
        model = pathmc.model(
            "Y ~ X",
            data=panel_data,
            panel={"unit": "region", "time": "week"},
            pooling={"intercept": True, "slopes": ["X"]},
        )
        rv_names = {rv.name for rv in model.pymc_model.free_RVs}
        assert "beta_Y" in rv_names

    def test_slope_only_for_specified_vars(self, panel_data):
        """Only 'X' gets a random slope, not other predictors."""
        panel_data = panel_data.copy()
        rng = np.random.default_rng(99)
        panel_data["Z"] = rng.normal(size=len(panel_data))

        model = pathmc.model(
            "Y ~ X + Z",
            data=panel_data,
            panel={"unit": "region", "time": "week"},
            pooling={"intercept": True, "slopes": ["X"]},
        )
        rv_names = {rv.name for rv in model.pymc_model.free_RVs}
        assert "slope_Y_X" in model.pymc_model.named_vars
        assert "slope_Y_X_offset" in rv_names
        assert "slope_Y_Z" not in rv_names
        assert "slope_Y_Z_offset" not in rv_names


class TestRandomSlopePriors:
    """Priors table includes slope parameters."""

    def test_priors_include_slope_params(self, panel_data):
        model = pathmc.model(
            "Y ~ X",
            data=panel_data,
            panel={"unit": "region", "time": "week"},
            pooling={"intercept": True, "slopes": ["X"]},
        )
        prior_str = repr(model.priors())
        assert "mu_slope_Y_X" in prior_str
        assert "sigma_slope_Y_X" in prior_str
        assert "slope_Y_X" in prior_str


@pytest.mark.slow
class TestRandomSlopeSampling:
    """Random slope model samples without error."""

    def test_sampling_completes(self, panel_data):
        model = pathmc.model(
            "Y ~ X",
            data=panel_data,
            panel={"unit": "region", "time": "week"},
            pooling={"intercept": True, "slopes": ["X"]},
        )
        idata = model.fit(draws=200, tune=200, chains=2, cores=1, random_seed=42)
        assert idata is not None
        summary = model.summary()
        assert any("slope_Y_X" in idx for idx in summary.index)


# ---------------------------------------------------------------------------
# A random slope on a transformed term multiplies the transformed value
# ---------------------------------------------------------------------------
#
# ``pooling={"slopes": ["X"]}`` on ``Y ~ adstock(X)`` gives
# ``Y = (beta + slope[unit]) * stock``: the unit slope and the shared
# coefficient act on the same value. The posterior is pinned by hand, so
# each mean path is exact, and the oracles below are plain NumPy loops.

TRANSFORM_PANEL = {"unit": "unit", "time": "time"}
N_TIMES = 6
DECAY = 0.5
LAM = 1.0
BETA = 2.0
#: Unit slopes 0.5, 1.5, 2.5 average to 1.5. ``do(kind="mean")`` averages
#: over units, and a forced X gives every unit the same stock.
MU_SLOPE = 1.5
SLOPE_OFFSETS = np.array([-1.0, 0.0, 1.0])
MEAN_SLOPE = MU_SLOPE


def _transform_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    units = ["A", "B", "C"]
    return pd.DataFrame({
        "unit": np.repeat(units, N_TIMES),
        "time": np.tile(np.arange(N_TIMES), len(units)),
        "X": rng.uniform(0.0, 2.0, len(units) * N_TIMES),
        "Y": rng.normal(size=len(units) * N_TIMES),
    })


def _transform_model(spec: str, *, slopes: bool = True) -> pathmc.PathModel:
    return pathmc.model(
        spec,
        data=_transform_frame(),
        panel=TRANSFORM_PANEL,
        pooling={"intercept": True, "slopes": ["X"]} if slopes else None,
    )


def _pin_transform_posterior(
    model: pathmc.PathModel, beta: dict[str, float], **values: float
) -> None:
    """One draw: every free RV zero except *values* and the named betas.

    The unit slope is non-centered, ``mu + sigma * offset``, so it is pinned
    through its free RVs: ``mu_slope_Y_X = MU_SLOPE``, ``sigma = 1`` and one
    offset per unit.
    """
    pinned: dict[str, object] = {
        "mu_slope_Y_X": MU_SLOPE,
        "sigma_slope_Y_X": 1.0,
        "slope_Y_X_offset": SLOPE_OFFSETS,
        **values,
    }
    post = xr.Dataset(coords={"chain": [0], "draw": [0]})
    for rv in model.pymc_model.free_RVs:
        shape = tuple(int(s) for s in rv.shape.eval())
        array = np.zeros((1, 1, *shape))
        if rv.name in pinned:
            array[...] = pinned[rv.name]
        dims = ("chain", "draw", *(f"{rv.name}_dim_{i}" for i in range(len(shape))))
        post[rv.name] = (dims, array)
    labels = list(model.pymc_model.coords["Y_predictors"])
    unknown = set(beta) - set(labels)
    assert not unknown, f"beta labels {unknown} are not in Y_predictors {labels}"
    post["beta_Y"] = (
        ("chain", "draw", "Y_predictors"),
        np.array([[[beta.get(label, 0.0) for label in labels]]]),
    )
    post = post.drop_vars("beta_Y_dim_0", errors="ignore")
    post = post.assign_coords(Y_predictors=labels)
    model._idata = xr.DataTree.from_dict({"posterior": post})


def _mean_y(model: pathmc.PathModel, x: np.ndarray | float, *, over_time: bool):
    kwargs = {"simulate_over": "time"} if over_time else {}
    result = model.do(set={"X": x}, kind="mean", **kwargs)
    y = result.dataset["Y"]
    return np.atleast_1d(y.mean([d for d in y.dims if d != "time"]).values)


def _stock(x: np.ndarray) -> np.ndarray:
    """Geometric adstock: ``stock[t] = x[t] + decay * stock[t - 1]``."""
    stock, out = 0.0, []
    for value in x:
        stock = value + DECAY * stock
        out.append(stock)
    return np.array(out)


def _saturate(x: float) -> float:
    return (1 - np.exp(-LAM * x)) / (1 + np.exp(-LAM * x))


CONSTANT = np.ones(N_TIMES)
IMPULSE = np.r_[1.0, np.zeros(N_TIMES - 1)]


class TestRandomSlopeOnTransformedTerm:
    """The unit slope reads the same transformed value as the shared beta."""

    def test_issue_regression_slope_alone_follows_geometric_recursion(self):
        """The issue's check: beta = 0, every unit slope = 1, decay = 0.5.

        With the shared coefficient at 0, only the unit slope moves Y, so a
        constant ``do(X=1)`` must follow ``stock[t] = 1 + 0.5 * stock[t-1]``.
        The bug gave a flat 1, 1, 1, ... because the slope read raw X.
        """
        model = _transform_model("Y ~ 0 + adstock(X, decay=theta)")
        _pin_transform_posterior(
            model,
            beta={"X": 0.0},
            theta=0.5,
            mu_slope_Y_X=1.0,
            sigma_slope_Y_X=0.0,
            slope_Y_X_offset=0.0,
        )
        y = _mean_y(model, 1.0, over_time=True)
        np.testing.assert_allclose(y, [1.0, 1.5, 1.75, 1.875, 1.9375, 1.96875])

    @pytest.mark.parametrize(
        "spec",
        [
            "Y ~ 0 + adstock(X, decay=theta)",
            "Y ~ 0 + lag(Y) + adstock(X, decay=theta)",
        ],
        ids=["adstock", "adstock+lag"],
    )
    @pytest.mark.parametrize("beta", [0.0, BETA], ids=["beta0", "beta2"])
    @pytest.mark.parametrize("x", [CONSTANT, IMPULSE], ids=["constant", "impulse"])
    def test_adstock_slope_carries_the_stock(self, spec, beta, x):
        model = _transform_model(spec)
        # A lone adstock(X) keeps the coordinate label "X".
        _pin_transform_posterior(model, beta={"X": beta}, theta=DECAY)
        # Week 1 alone cannot tell stock from raw X; later weeks can.
        np.testing.assert_allclose(
            _mean_y(model, x, over_time=True), (beta + MEAN_SLOPE) * _stock(x)
        )

    @pytest.mark.parametrize("beta", [0.0, BETA], ids=["beta0", "beta2"])
    def test_saturation_slope_reads_the_saturated_value(self, beta):
        model = _transform_model("Y ~ 0 + logistic_saturation(X, lam=lam)")
        _pin_transform_posterior(model, beta={"X": beta}, lam=LAM)
        np.testing.assert_allclose(
            _mean_y(model, 1.0, over_time=False), (beta + MEAN_SLOPE) * _saturate(1.0)
        )

    @pytest.mark.parametrize(
        ("spec", "over_time"),
        [("Y ~ 0 + lag(Y) + X", True), ("Y ~ 0 + X", False)],
        ids=["scan", "non-scan"],
    )
    def test_plain_slope_still_reads_the_raw_column(self, spec, over_time):
        model = _transform_model(spec)
        _pin_transform_posterior(model, beta={"X": BETA})
        x = CONSTANT if over_time else 1.0
        np.testing.assert_allclose(
            _mean_y(model, x, over_time=over_time),
            (BETA + MEAN_SLOPE) * np.atleast_1d(x),
        )

    def test_plain_term_keeps_the_slope_when_both_are_present(self):
        """``Y ~ X + adstock(X)``: the slope stays on the plain X term."""
        model = _transform_model("Y ~ 0 + X + adstock(X, decay=theta)")
        _pin_transform_posterior(
            model,
            beta={"X": BETA, "adstock(X, decay=theta)": BETA},
            theta=DECAY,
        )
        np.testing.assert_allclose(
            _mean_y(model, CONSTANT, over_time=True),
            (BETA + MEAN_SLOPE) * CONSTANT + BETA * _stock(CONSTANT),
        )

    @pytest.mark.parametrize(
        "spec",
        [
            "Y ~ 0 + adstock(X, decay=theta) + logistic_saturation(X, lam=lam)",
            "Y ~ 0 + adstock(X, decay=a) + adstock(X, decay=b)",
        ],
    )
    def test_slope_on_several_transforms_is_rejected(self, spec):
        with pytest.raises(ValueError, match="several transformed terms"):
            _transform_model(spec)

    def test_without_slopes_beta_multiplies_the_stock(self):
        """Control: the shared coefficient alone was already correct."""
        model = _transform_model("Y ~ 0 + adstock(X, decay=theta)", slopes=False)
        _pin_transform_posterior(model, beta={"X": BETA}, theta=DECAY)
        np.testing.assert_allclose(
            _mean_y(model, CONSTANT, over_time=True), BETA * _stock(CONSTANT)
        )
