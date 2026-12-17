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
"""Tests for latent deterministic mediators."""

import numpy as np
import pandas as pd
import pytest

import pathmc
from pathmc.graph import build_graph
from pathmc.parse import parse_spec


# ---------------------------------------------------------------------------
# Graph layer
# ---------------------------------------------------------------------------


class TestGraphLatent:
    """build_graph accepts and validates latent variables."""

    def test_latent_stored_on_graph_info(self):
        spec = parse_spec("M ~ X\nY ~ M")
        gi = build_graph(spec, latent={"M"})
        assert gi.latent == {"M"}

    def test_latent_must_be_endogenous(self):
        spec = parse_spec("Y ~ X")
        with pytest.raises(ValueError, match="not endogenous"):
            build_graph(spec, latent={"X"})

    def test_latent_default_empty(self):
        spec = parse_spec("Y ~ X")
        gi = build_graph(spec)
        assert gi.latent == set()

    def test_latent_in_topological_order(self):
        spec = parse_spec("M ~ X\nY ~ M")
        gi = build_graph(spec, latent={"M"})
        order = gi.topological_order
        assert order.index("X") < order.index("M") < order.index("Y")


# ---------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------


class TestLatentCompilation:
    """Latent mediators compile without data columns."""

    @pytest.fixture
    def chain_data(self):
        rng = np.random.default_rng(42)
        n = 100
        X = rng.normal(size=n)
        Y = 0.5 * X + rng.normal(scale=0.5, size=n)
        return pd.DataFrame({"X": X, "Y": Y})

    def test_compiles_with_latent(self, chain_data):
        model = pathmc.model("M ~ X\nY ~ M", data=chain_data, latent=["M"])
        assert model.pymc_model is not None

    def test_latent_has_no_sigma(self, chain_data):
        model = pathmc.model("M ~ X\nY ~ M", data=chain_data, latent=["M"])
        free_names = [rv.name for rv in model.pymc_model.free_RVs]
        assert "sigma_M" not in free_names
        assert "sigma_Y" in free_names

    def test_latent_not_observed(self, chain_data):
        model = pathmc.model("M ~ X\nY ~ M", data=chain_data, latent=["M"])
        obs_names = {rv.name for rv in model.pymc_model.observed_RVs}
        assert "M" not in obs_names
        assert "Y" in obs_names

    def test_mu_deterministics_exist(self, chain_data):
        model = pathmc.model("M ~ X\nY ~ M", data=chain_data, latent=["M"])
        det_names = {d.name for d in model.pymc_model.deterministics}
        assert "mu_M" in det_names
        assert "mu_Y" in det_names

    def test_non_latent_endogenous_must_be_in_data(self):
        df = pd.DataFrame({"X": [1, 2, 3]})
        with pytest.raises(ValueError, match="not found in data"):
            pathmc.model("Y ~ X", data=df)


# ---------------------------------------------------------------------------
# Introspection
# ---------------------------------------------------------------------------


class TestLatentIntrospection:
    """Introspection methods reflect latent status."""

    @pytest.fixture
    def latent_model(self):
        rng = np.random.default_rng(42)
        n = 100
        X = rng.normal(size=n)
        Y = 0.5 * X + rng.normal(scale=0.5, size=n)
        df = pd.DataFrame({"X": X, "Y": Y})
        return pathmc.model("M ~ X\nY ~ M", data=df, latent=["M"])

    def test_equations_annotate_latent(self, latent_model):
        eqs = latent_model.equations()
        text = str(eqs)
        assert "deterministic" in text.lower()

    def test_graph_renders(self, latent_model):
        dot = latent_model.graph()
        assert dot is not None
        src = dot.source
        assert "M" in src

    def test_deterministic_chain_preserves_paths_and_labels(self):
        model = pathmc.model("M ~ a*X + b*Z\nN ~ M\nY ~ c*N + d*X", latent=["M", "N"])
        src = model.graph().source
        assert src.count("peripheries=2") == 2
        for name in ("M", "N"):
            assert f"{name} [peripheries=2 shape=ellipse style=dashed]" in src
        assert 'X -> M [label=a color="black:black"]' in src
        assert 'Z -> M [label=b color="black:black"]' in src
        assert 'M -> N [label="" color="black:black" style=dashed]' in src
        assert "N -> Y [label=c style=dashed]" in src
        assert "X -> Y [label=d]" in src
        assert src.count(" -> ") == 5

    def test_stochastic_latent_retains_ordinary_edges(self):
        model = pathmc.model(
            "M ~ X\nY ~ M", latent=["M"], families={"M": "latent_normal"}
        )
        src = model.graph().source
        assert 'M [shape=ellipse style="dashed,bold"]' in src
        assert 'X -> M [label=""]' in src
        assert 'M -> Y [label=""]' in src

    def test_priors_skip_sigma_for_latent(self, latent_model):
        priors = latent_model.priors()
        text = str(priors)
        assert "sigma_M" not in text
        assert "sigma_Y" in text


# ---------------------------------------------------------------------------
# do() with latent mediators
# ---------------------------------------------------------------------------


class TestLatentDo:
    """do() propagates through latent mediators correctly."""

    @pytest.fixture(scope="class")
    def fitted_latent_model(self):
        rng = np.random.default_rng(42)
        n = 300
        X = rng.normal(size=n)
        Y = 0.8 * X + rng.normal(scale=0.5, size=n)
        df = pd.DataFrame({"X": X, "Y": Y})

        model = pathmc.model(
            "M ~ X\nY ~ M",
            data=df,
            latent=["M"],
        )
        model.fit(draws=200, tune=200, chains=2, random_seed=42)
        return model

    @pytest.mark.slow
    def test_ate_through_latent(self, fitted_latent_model):
        ate = fitted_latent_model.ate("Y", "X")
        assert ate.mean("Y") > 0.3

    @pytest.mark.slow
    def test_do_mean_returns_values(self, fitted_latent_model):
        result = fitted_latent_model.do(set={"X": 1.0}, kind="mean")
        assert result.mean("Y") is not None
        assert result.mean("M") is not None

    @pytest.mark.slow
    def test_do_predictive_returns_values(self, fitted_latent_model):
        result = fitted_latent_model.do(set={"X": 1.0}, kind="predictive")
        y_mean = result.mean("Y")
        assert y_mean is not None

    @pytest.mark.slow
    def test_hdi_has_width(self, fitted_latent_model):
        ate = fitted_latent_model.ate("Y", "X")
        hdi = ate.hdi("Y")
        assert hdi[1] > hdi[0]
