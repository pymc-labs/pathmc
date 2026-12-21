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
"""``equations()``, ``priors()`` and ``graph()`` of measurement models.

The prior table is checked against the compiled model's free variables, so
it lists what is sampled rather than what the spec suggests.
"""

from __future__ import annotations

import warnings

import pytest
from test_sem_results import (
    CFA,
    DISTURBANCE_PAIR,
    MIMIC,
    OBSERVED_PATHS,
    SECOND_ORDER,
    SEM_PAIRS,
    _model,
)

import pathmc


@pytest.mark.parametrize(
    ("spec", "identification"),
    [
        (SEM_PAIRS, "marker"),
        (CFA, "std_lv"),
        (MIMIC, "marker"),
        (OBSERVED_PATHS, "marker"),
        (DISTURBANCE_PAIR, "marker"),
    ],
)
@pytest.mark.parametrize("formulation", ["marginal", "conditional"])
def test_priors_list_exactly_the_sampled_parameters(spec, identification, formulation):
    m = _model(spec, identification=identification, formulation=formulation)
    listed = set(m.priors()._entries)
    factors = m._graph_info.latent_factors
    scores = {f"{f}_z" for f in factors}
    blocks = [*m._graph_info.factor_cov_blocks, *m._graph_info.pair_blocks]
    scores |= {f"{'_'.join(sorted(b))}_joint" for b in blocks}
    sampled = {rv.name for rv in m._pymc_model.free_RVs} - scores
    # An observed LKJ block's members keep their sigma_* entries: they are the
    # block's SD prior (set_priors accepts them), as in path models.
    sd_priors = {f"sigma_{v}" for block in m._graph_info.residual_blocks for v in block}
    assert listed - sd_priors == sampled


def test_data_free_priors_match_the_data_bound_names():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        free = pathmc.model(SEM_PAIRS)
    assert set(free.priors()._entries) == set(_model(SEM_PAIRS).priors()._entries)


def test_equations_show_factor_distributions_and_pairs():
    text = str(_model(DISTURBANCE_PAIR).equations("structural"))
    assert "F1 ~ Normal(0, sigma_F1)" in text
    assert "F2 ~ Normal(mu_F2, sigma_F2) [stochastic]" in text
    assert "Cov(e_F2, e_F3) = rescov_load_a[0] * rescov_load_b[0]" in text


def test_equations_fix_unit_factor_scales():
    text = str(_model(CFA, identification="std_lv").equations("structural"))
    assert "(F1, F2) ~ MvNormal(0, chol_F1_F2_corr)" in text
    mimic = str(_model(MIMIC, identification="std_lv").equations("structural"))
    assert "F1 ~ Normal(mu_F1, 1) [stochastic]" in mimic
    latex = _model(MIMIC, identification="std_lv").equations("structural")
    assert r"\sigma_{F1}" not in latex._repr_latex_()


def test_graph_draws_factors_as_ellipses_and_observed_as_boxes():
    from pathmc.introspect import build_graph_description

    m = _model(MIMIC + "\nF2 =~ y4 + y5 + y6")
    description = build_graph_description(m._spec, m._graph_info, m._families)
    shapes = {node.name: node.shape for node in description.nodes}
    assert shapes["F1"] == shapes["F2"] == "ellipse"
    assert {shapes[v] for v in ("y1", "y4", "x1")} == {"box"}
    covs = {(e.source, e.target) for e in description.edges if e.label == "~~"}
    assert covs == set()


def test_graph_draws_the_implied_factor_covariances():
    from pathmc.introspect import build_graph_description

    m = _model(SECOND_ORDER.replace("G =~ F1 + F2 + F3\n", ""))
    description = build_graph_description(m._spec, m._graph_info, m._families)
    covs = {
        frozenset((e.source, e.target)) for e in description.edges if e.label == "~~"
    }
    assert covs == {frozenset(p) for p in [("F1", "F2"), ("F1", "F3"), ("F2", "F3")]}
