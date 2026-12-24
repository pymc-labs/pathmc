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
"""Graphical identification and identification heuristics for ``=~`` models."""

from __future__ import annotations

import warnings

import networkx as nx
import pytest

import pathmc
from pathmc.graph import build_graph
from pathmc.identify import (
    _with_residual_confounders,
    adjustment_sets,
    implied_independences,
    is_identifiable,
)
from pathmc.measurement import identification_warnings
from pathmc.parse import parse_spec

from test_sem_parse import POLITICAL_DEMOCRACY


class TestLatentProjection:
    def test_one_confounder_per_pair(self):
        gi = build_graph(parse_spec(POLITICAL_DEMOCRACY))
        dag, latent = _with_residual_confounders(gi)
        synthetic = latent - gi.latent
        assert len(synthetic) == 6
        assert sorted(sorted(dag.successors(u)) for u in synthetic) == [
            ["y1", "y5"],
            ["y2", "y4"],
            ["y2", "y6"],
            ["y3", "y7"],
            ["y4", "y8"],
            ["y6", "y8"],
        ]

    def test_chained_pairs_do_not_connect_their_ends(self):
        # y2 ~~ y4 and y4 ~~ y6: y4 is a collider between the two confounders,
        # so y2 and y6 stay d-separated given the factor. A block would link
        # them.
        gi = build_graph(parse_spec("F =~ y2 + y4 + y6 + y8\ny2 ~~ y4\ny4 ~~ y6"))
        dag, _ = _with_residual_confounders(gi)
        assert nx.is_d_separator(dag, {"y2"}, {"y6"}, {"F"})
        assert not nx.is_d_separator(dag, {"y2"}, {"y4"}, {"F"})

    def test_implicit_factor_covariance_is_a_confounder(self):
        spec = "F1 =~ a1 + a2 + a3\nF2 =~ b1 + b2 + b3\nG =~ c1 + c2 + c3\nG ~ F1 + F2"
        gi = build_graph(parse_spec(spec))
        # F1 <- U -> F2 -> G is an open backdoor through a latent, so no
        # observed adjustment set exists.
        assert not is_identifiable(gi, "F1", "G")
        assert adjustment_sets(gi, "F1", "G") == []

    def test_single_exogenous_factor_is_identified(self):
        gi = build_graph(parse_spec(POLITICAL_DEMOCRACY))
        assert is_identifiable(gi, "ind60", "dem65")

    def test_indicators_independent_given_factor(self):
        gi = build_graph(parse_spec("F =~ y1 + y2 + y3"))
        pairs = {(ci.x, ci.y): ci.conditioning_set for ci in implied_independences(gi)}
        assert pairs[("y1", "y2")] == frozenset({"F"})

    def test_paired_indicators_never_independent(self):
        gi = build_graph(parse_spec(POLITICAL_DEMOCRACY))
        pairs = {(ci.x, ci.y) for ci in implied_independences(gi)}
        assert ("y1", "y5") not in pairs
        assert ("y1", "y2") in pairs


class TestIdentificationWarnings:
    def test_holzinger_is_clean(self):
        spec = parse_spec("v =~ x1 + x2 + x3\nt =~ x4 + x5 + x6\ns =~ x7 + x8 + x9")
        assert identification_warnings(spec) == []

    def test_political_democracy_is_clean(self):
        assert identification_warnings(parse_spec(POLITICAL_DEMOCRACY)) == []

    def test_single_indicator(self):
        messages = identification_warnings(parse_spec("F =~ y1\nG =~ y2 + y3 + y4"))
        assert any("single indicator" in m for m in messages)

    def test_lone_two_indicator_factor(self):
        messages = identification_warnings(parse_spec("F =~ y1 + y2"))
        assert any("two indicators" in m for m in messages)

    def test_two_indicator_factor_with_structural_path_is_clean(self):
        # Wheaton's ses has two indicators but predicts the alienation factors.
        spec = parse_spec(
            "ses =~ education + sei\n"
            "alien67 =~ anomia67 + powerless67\n"
            "alien71 =~ anomia71 + powerless71\n"
            "alien67 ~ ses\nalien71 ~ alien67 + ses\n"
            "anomia67 ~~ anomia71\npowerless67 ~~ powerless71"
        )
        assert identification_warnings(spec) == []

    def test_two_indicator_factor_with_observed_outcome_is_clean(self):
        # An observed outcome of the factor acts as a third indicator.
        spec = parse_spec("F =~ x1 + x2\nx3 ~ F")
        assert identification_warnings(spec) == []

    def test_t_rule(self):
        spec = parse_spec("F =~ y1 + y2 + y3\ny1 ~~ y2\ny1 ~~ y3\ny2 ~~ y3")
        messages = identification_warnings(spec)
        assert any("t-rule" in m for m in messages)

    def test_model_emits_warnings(self):
        with pytest.warns(UserWarning, match="single indicator"):
            pathmc.model("F =~ y1\nG =~ y2 + y3 + y4")

    def test_clean_model_emits_none(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pathmc.model(POLITICAL_DEMOCRACY)
