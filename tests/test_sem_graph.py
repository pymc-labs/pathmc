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
"""Expansion of ``=~`` into latent regressions and the resulting graph.

Data-free: no PyMC model is compiled.
"""

from __future__ import annotations

import pytest

import pathmc
from pathmc.graph import build_graph
from pathmc.measurement import expand_measurements, measurement_info
from pathmc.parse import Term, parse_spec

from test_sem_parse import POLITICAL_DEMOCRACY

HOLZINGER = """
visual =~ x1 + x2 + x3
textual =~ x4 + x5 + x6
speed =~ x7 + x8 + x9
"""


def _reg(spec, lhs):
    return next(r for r in spec.regressions if r.lhs == lhs)


class TestExpansion:
    def test_marker_fixed_and_others_free(self):
        spec = expand_measurements(parse_spec("F =~ y1 + l2*y2 + y3"))
        assert _reg(spec, "y1").terms == [Term("F", fixed_value=1.0)]
        assert _reg(spec, "y2").terms == [Term("F", label="l2")]
        assert _reg(spec, "y3").terms == [Term("F")]
        assert all(_reg(spec, y).has_intercept for y in ("y1", "y2", "y3"))

    def test_std_lv_frees_marker(self):
        spec = expand_measurements(parse_spec("F =~ y1 + y2 + y3"), "std_lv")
        assert _reg(spec, "y1").terms == [Term("F")]

    def test_na_frees_marker(self):
        raw = parse_spec("F =~ NA*y1 + y2 + y3")
        assert measurement_info(raw).markers == {"F": None}
        assert _reg(expand_measurements(raw), "y1").terms == [Term("F")]

    def test_explicit_fixed_loading_is_the_marker(self):
        raw = parse_spec("F =~ NA*y1 + 1*y2 + y3")
        assert measurement_info(raw).markers == {"F": "y2"}
        spec = expand_measurements(raw)
        assert _reg(spec, "y1").terms == [Term("F")]
        assert _reg(spec, "y2").terms == [Term("F", fixed_value=1.0)]

    def test_labeled_marker_rejected(self):
        with pytest.raises(ValueError, match="NA\\*y1"):
            expand_measurements(parse_spec("F =~ a*y1 + y2 + y3"))

    def test_factor_regressions_have_no_intercept(self):
        spec = expand_measurements(parse_spec(POLITICAL_DEMOCRACY))
        assert not _reg(spec, "dem60").has_intercept
        assert not _reg(spec, "dem65").has_intercept
        assert [t.variable for t in _reg(spec, "dem65").terms] == ["ind60", "dem60"]

    def test_merges_with_indicator_regression(self):
        spec = expand_measurements(parse_spec("F =~ y1 + y2 + y3\ny2 ~ x"))
        assert _reg(spec, "y2").terms == [Term("F"), Term("x")]

    def test_cross_loading(self):
        spec = expand_measurements(parse_spec("F =~ y1 + y2 + y3\nG =~ y4 + y3 + y5"))
        assert _reg(spec, "y3").terms == [Term("F"), Term("G")]

    def test_second_order_factor(self):
        raw = "F1 =~ y1 + y2 + y3\nF2 =~ y4 + y5 + y6\nG =~ F1 + F2"
        spec = expand_measurements(parse_spec(raw))
        assert _reg(spec, "F1").terms == [Term("G", fixed_value=1.0)]
        assert not _reg(spec, "F1").has_intercept

    def test_idempotent(self):
        once = expand_measurements(parse_spec(POLITICAL_DEMOCRACY))
        assert expand_measurements(once) == once

    @pytest.mark.parametrize(
        ("first", "again"), [("std_lv", "marker"), ("marker", "std_lv")]
    )
    def test_reexpansion_keeps_the_resolved_scale(self, first, again):
        once = expand_measurements(parse_spec(HOLZINGER), first)
        assert expand_measurements(once, again) == once
        markers = measurement_info(once, again).markers
        assert markers == measurement_info(parse_spec(HOLZINGER), first).markers

    def test_duplicate_loading_rejected(self):
        with pytest.raises(ValueError, match="declared twice"):
            expand_measurements(parse_spec("F =~ y1 + y2 + y3\ny2 ~ 2*F"))

    def test_self_variance_is_dropped(self):
        spec = expand_measurements(parse_spec("F =~ y1 + y2 + y3\ny1 ~~ y1"))
        assert spec.residual_covs == []


class TestGraph:
    def test_factors_are_latent_and_may_be_exogenous(self):
        gi = build_graph(parse_spec(HOLZINGER))
        assert gi.latent_factors == {"visual", "textual", "speed"}
        assert gi.latent_factors <= gi.latent
        assert gi.latent_factors <= gi.exogenous
        assert gi.is_measurement_edge("visual", "x2")
        assert not gi.is_measurement_edge("x2", "visual")

    def test_exogenous_factors_form_implicit_block(self):
        gi = build_graph(parse_spec(HOLZINGER))
        assert gi.factor_cov_blocks == [{"visual", "textual", "speed"}]
        assert gi.residual_blocks == []

    def test_political_democracy_pairs_stay_pairwise(self):
        gi = build_graph(parse_spec(POLITICAL_DEMOCRACY))
        assert gi.residual_pairs == [
            ("y1", "y5"),
            ("y2", "y4"),
            ("y2", "y6"),
            ("y3", "y7"),
            ("y4", "y8"),
            ("y6", "y8"),
        ]
        assert gi.residual_blocks == []
        # A single exogenous factor has no covariance block.
        assert gi.factor_cov_blocks == []
        assert gi.endogenous >= {"dem60", "dem65"}

    def test_observed_path_covariance_keeps_block_semantics(self):
        gi = build_graph(parse_spec("F =~ y1 + y2 + y3\nA ~ F\nB ~ F\nA ~~ B"))
        assert gi.residual_blocks == [{"A", "B"}]
        assert gi.residual_pairs == []

    def test_endogenous_factor_disturbance_pair(self):
        spec = "F =~ y1 + y2 + y3\nG =~ y4 + y5 + y6\nH =~ y7 + y8 + y9\nG ~ F\nH ~ F\nG ~~ H"
        assert build_graph(parse_spec(spec)).residual_pairs == [("G", "H")]

    @pytest.mark.parametrize(
        ("stmt", "match"),
        [
            ("y1 ~~ A", "observed path variable"),
            ("F ~~ y1", "factor with an indicator"),
            ("F ~~ G", "exogenous factor with the disturbance"),
        ],
    )
    def test_mixed_pairs_rejected(self, stmt, match):
        base = "F =~ y1 + y2 + y3\nG =~ y4 + y5 + y6\nG ~ F\nA ~ G\n"
        with pytest.raises(ValueError, match=match):
            build_graph(parse_spec(base + stmt))


class TestDataFreeModel:
    def test_inspection_works(self):
        m = pathmc.model(POLITICAL_DEMOCRACY)
        assert m.graph() is not None
        assert m.equations() is not None
        assert m.priors() is not None
        assert {"ind60", "dem60", "dem65"} <= m._latent

    def test_endogenous_factors_default_to_latent_normal(self):
        m = pathmc.model(POLITICAL_DEMOCRACY)
        assert m._families["dem60"] == "latent_normal"
        assert m._families["dem65"] == "latent_normal"
        assert "ind60" not in m._families

    def test_unknown_identification_rejected(self):
        with pytest.raises(ValueError, match="std_lv"):
            pathmc.model("Y ~ X", identification="bogus")

    @pytest.mark.parametrize("kwarg", ["panel", "pooling", "scaling"])
    def test_unsupported_options_rejected(self, kwarg):
        value = {"panel": {"unit": "u", "time": "t"}, "pooling": "partial"}
        with pytest.raises(NotImplementedError, match=f"{kwarg}="):
            pathmc.model("F =~ y1 + y2 + y3", **{kwarg: value.get(kwarg, object())})
