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
"""Categorical panel keys must not change the unit or time order (issue #746).

A pandas ``Categorical`` sorts by category order, while ``unit_labels`` and the
time coordinate use label order. The same data with plain keys is the oracle.
"""

from __future__ import annotations

import narwhals.stable.v1 as nw
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import pytest

import pathmc
from pathmc.panel import build_panel_info, panel_row_order
from pathmc.transforms import _apply_conv_panel

PANEL = {"unit": "geo", "time": "week"}
UNIT_ORDER = ["Z", "A"]
WEEK_ORDER = [3, 1, 2]

KEYS = pytest.mark.parametrize(
    "categories",
    [
        {"geo": UNIT_ORDER},
        {"week": WEEK_ORDER},
        {"geo": UNIT_ORDER, "week": WEEK_ORDER},
    ],
    ids=["unit", "time", "both"],
)


def _panel(categories: dict[str, list] | None = None) -> pd.DataFrame:
    """Two units over three weeks, in shuffled row order."""
    df = pd.DataFrame({
        "geo": ["A"] * 3 + ["Z"] * 3,
        "week": [1, 2, 3] * 2,
        "X": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        "Y": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    }).iloc[[4, 0, 5, 2, 3, 1]]
    for col, order in (categories or {}).items():
        df[col] = pd.Categorical(df[col], categories=order)
    return df


@KEYS
def test_lag_stays_within_unit_and_time(categories: dict[str, list]) -> None:
    model = pathmc.model(
        "Y ~ 0 + 1*lag(X)", data=_panel(categories), panel=PANEL, initial={"X": 0.0}
    )
    # (time, unit), units in label order: each unit's own previous week.
    expected = [[0.0, 0.0], [1.0, 10.0], [2.0, 20.0]]
    np.testing.assert_allclose(pm.draw(model.pymc_model["mu_Y"]), expected)


@KEYS
def test_adstock_state_matches_plain_keys(categories: dict[str, list]) -> None:
    def mu(df: pd.DataFrame) -> np.ndarray:
        model = pathmc.model("Y ~ 0 + 1*adstock(X, decay=theta)", data=df, panel=PANEL)
        fixed = pm.do(model.pymc_model, {"theta": 0.5})
        return pm.draw(fixed["mu_Y"])

    np.testing.assert_allclose(mu(_panel(categories)), mu(_panel()))


@KEYS
def test_convolution_follows_each_units_own_time_order(
    categories: dict[str, list],
) -> None:
    df = _panel(categories)
    data = nw.from_native(df, eager_only=True)
    info = build_panel_info(data, PANEL)
    # A running sum over time stands in for the kernel.
    out = _apply_conv_panel(
        lambda x: pt.cumsum(x, axis=0), pt.as_tensor(df["X"].to_numpy()), info, data
    ).eval()
    expected = _panel().sort_values(["geo", "week"]).groupby("geo")["X"].cumsum()
    np.testing.assert_allclose(out, expected.loc[df.index])


@KEYS
def test_panel_row_order_is_label_order(categories: dict[str, list]) -> None:
    df = _panel(categories)
    data = nw.from_native(df, eager_only=True)
    ordered = df.iloc[panel_row_order(data, build_panel_info(data, PANEL))]
    assert ordered["geo"].tolist() == ["A"] * 3 + ["Z"] * 3
    assert ordered["week"].tolist() == [1, 2, 3] * 2
