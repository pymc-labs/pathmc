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
"""Parsing of the lavaan measurement operator ``=~`` and lavaan-style ``~~``.

Only ``parse_spec`` is called: no data, no PyMC.
"""

from __future__ import annotations

import pytest

from pathmc.exceptions import DuplicateEquationError, ParseError
from pathmc.parse import Measurement, ResidualCov, Term, parse_spec

POLITICAL_DEMOCRACY = """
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


class TestMeasurementStatement:
    def test_plain_factor(self):
        spec = parse_spec("visual =~ x1 + x2 + x3")
        assert spec.measurements == [
            Measurement(
                factor="visual",
                indicators=[Term("x1"), Term("x2"), Term("x3")],
            )
        ]
        assert spec.regressions == []

    def test_labels_and_fixed_values(self):
        spec = parse_spec("F =~ y1 + l2*y2 + 0.5*y3")
        assert spec.measurements[0].indicators == [
            Term("y1"),
            Term("y2", label="l2"),
            Term("y3", fixed_value=0.5),
        ]

    def test_na_frees_an_indicator(self):
        spec = parse_spec("F =~ NA*y1 + y2 + y3")
        measurement = spec.measurements[0]
        assert measurement.indicators[0] == Term("y1")
        assert measurement.free == frozenset({"y1"})

    def test_continuation_lines(self):
        spec = parse_spec("F =~ y1 + y2\n     + y3")
        assert [t.variable for t in spec.measurements[0].indicators] == [
            "y1",
            "y2",
            "y3",
        ]

    def test_political_democracy(self):
        spec = parse_spec(POLITICAL_DEMOCRACY)
        assert [m.factor for m in spec.measurements] == ["ind60", "dem60", "dem65"]
        assert [r.lhs for r in spec.regressions] == ["dem60", "dem65"]
        assert spec.residual_covs == [
            ResidualCov("y1", "y5"),
            ResidualCov("y2", "y4"),
            ResidualCov("y2", "y6"),
            ResidualCov("y3", "y7"),
            ResidualCov("y4", "y8"),
            ResidualCov("y6", "y8"),
        ]

    def test_regression_spec_has_no_measurements(self):
        assert parse_spec("Y ~ X").measurements == []


class TestMeasurementErrors:
    @pytest.mark.parametrize(
        ("stmt", "match"),
        [
            ("F =~ ", "Missing right-hand side"),
            ("=~ y1 + y2", "Missing factor name"),
            ("2F =~ y1", "Invalid factor name"),
            ("F =~ y1 + adstock(y2, decay=d)", "plain indicator"),
            ("F =~ y1 + lag(y2)", "plain indicator"),
            ("F =~ y1 + y2:y3", "plain indicator"),
            ("F =~ y1 + C(y2)", "plain indicator"),
            ("F =~ y1 + (y2 |> adstock(decay=d))", "plain indicator"),
            ("F =~ 0 + y1 + y2", "intercept"),
            ("F =~ y1 + y1", "more than once"),
            ("F =~ F + y1", "measure itself"),
        ],
    )
    def test_rejected(self, stmt, match):
        with pytest.raises(ParseError, match=match):
            parse_spec(stmt)

    def test_factor_defined_twice(self):
        with pytest.raises(DuplicateEquationError, match="defined more than once"):
            parse_spec("F =~ y1 + y2\nF =~ y3")

    def test_label_shared_with_regression(self):
        with pytest.raises(DuplicateEquationError, match="Label 'a'"):
            parse_spec("F =~ y1 + a*y2\nG ~ a*F")

    def test_label_shared_between_factors(self):
        with pytest.raises(DuplicateEquationError, match="Label 'a'"):
            parse_spec("F =~ y1 + a*y2\nG =~ y3 + a*y4")


class TestResidualCovariance:
    def test_multiple_right_hand_sides(self):
        spec = parse_spec("Y1 ~ X\nY2 ~ X\nY3 ~ X\nY1 ~~ Y2 + Y3")
        assert spec.residual_covs == [ResidualCov("Y1", "Y2"), ResidualCov("Y1", "Y3")]

    @pytest.mark.parametrize("stmt", ["F1 ~~ 0*F2", "y1 ~~ a*y2", "F ~~ 1*F"])
    def test_modifiers_rejected(self, stmt):
        with pytest.raises(ParseError, match="not supported"):
            parse_spec(f"F =~ y1 + y2\n{stmt}")
