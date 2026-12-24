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
"""The resolved measurement description against hand-written expectations."""

from __future__ import annotations

import pytest

from pathmc.measurement import FactorAnchor, endogenous_factors
from pathmc.parse import parse_spec
from pathmc.sem_spec import resolve_measurement

SEM = """
ind60 =~ x1 + x2 + x3
dem60 =~ y1 + a*y2 + y3 + y4
dem65 =~ y5 + y6 + y7 + y8
dem60 ~ ind60
dem65 ~ ind60 + dem60
"""


def test_marker_resolution():
    resolved = resolve_measurement(parse_spec(SEM), "marker")
    assert resolved.identification == "marker"
    assert resolved.latent_factors == {"ind60", "dem60", "dem65"}
    assert resolved.endogenous_factors == {"dem60", "dem65"}
    assert resolved.exogenous_factors == {"ind60"}
    assert resolved.unit_factors == frozenset()
    assert resolved.anchors["dem60"] == FactorAnchor("y1", 1.0)
    assert dict(resolved.sign_anchors) == {}


def test_std_lv_resolution():
    resolved = resolve_measurement(parse_spec(SEM), "std_lv")
    assert resolved.unit_factors == {"ind60", "dem60", "dem65"}
    assert resolved.anchors["dem60"] == FactorAnchor("y1", None)
    assert resolved.sign_anchors["y1"] == {"dem60"}


def test_labeled_first_loading_under_std_lv():
    # Before #775's review this re-expanded with the marker rule and raised.
    resolved = resolve_measurement(parse_spec("F =~ a*y1 + y2 + y3"), "std_lv")
    assert resolved.unit_factors == {"F"}
    assert resolved.anchors["F"] == FactorAnchor("y1", None)


@pytest.mark.parametrize("identification", ["marker", "std_lv"])
def test_resolving_a_resolved_spec_changes_nothing(identification):
    once = resolve_measurement(parse_spec(SEM), identification)
    twice = resolve_measurement(once.spec, identification)
    assert twice == once


def test_endogenous_factors_ignore_identification():
    spec = parse_spec("F1 =~ a*y1 + y2 + y3\nF2 =~ y4 + y5 + y6\nG =~ F1 + F2\nF2 ~ x")
    # Labeled first loadings would raise under marker expansion; reading the
    # statements as written never expands.
    assert endogenous_factors(spec) == {"F1", "F2"}


def test_path_model_has_nothing_to_resolve():
    with pytest.raises(ValueError, match="=~"):
        resolve_measurement(parse_spec("y ~ x"), "marker")
