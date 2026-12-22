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
"""Gate tests for AdjustmentModel (#437)."""

from __future__ import annotations

import numpy as np
import narwhals.stable.v1 as nw
import pandas as pd
import polars as pl
import pymc as pm
import pytest
from pymc_extras.prior import Prior

import pathmc
from pathmc.adjustment import AdjustmentModel
from pathmc.graph import build_graph
from pathmc.identify import collider_warnings, is_valid_adjustment_set
from pathmc.idata import posterior as _posterior
from pathmc.parse import parse_spec


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def _fork_df(rng: np.random.Generator, n: int = 200) -> pd.DataFrame:
    z = rng.normal(size=n)
    x = 0.7 * z + rng.normal(scale=0.5, size=n)
    y = 0.5 * x + 0.3 * z + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"X": x, "Z": z, "Y": y})


def _region_fork_df(rng: np.random.Generator, n: int = 90) -> pd.DataFrame:
    region = np.tile(["north", "south", "west"], n // 3)
    coded = np.where(region == "south", 1.0, np.where(region == "west", -1.0, 0.0))
    x = 0.7 * coded + rng.normal(scale=0.5, size=region.size)
    y = 0.5 * x + 0.3 * coded + rng.normal(scale=0.5, size=region.size)
    return pd.DataFrame({"X": x, "Y": y, "region": region})


def _n_posterior_samples(model) -> int:
    ds = _posterior(model._idata)
    return ds.sizes["chain"] * ds.sizes["draw"]


class TestForkDAGConstruction:
    """X ~ Z; Y ~ X + Z → auto set {Z}, formula Y ~ X + Z."""

    def test_auto_adjustment_set_and_formula(self, rng):
        df = _fork_df(rng)
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        adjusted = model.adjustment_model("X -> Y")
        assert adjusted.treatment == "X"
        assert adjusted.outcome == "Y"
        assert adjusted.adjustment_set == frozenset({"Z"})
        assert adjusted.formula == "Y ~ X + Z"


class TestEmptyAdjustmentSet:
    """Chain / total-effect DAGs with empty valid set."""

    def test_chain_formula_is_outcome_only_treatment(self, rng):
        df = pd.DataFrame({
            "X": rng.normal(size=100),
            "M": rng.normal(size=100),
            "Y": rng.normal(size=100),
        })
        model = pathmc.model("M ~ X\nY ~ M", data=df)
        adjusted = model.adjustment_model(treatment="X", outcome="Y")
        assert adjusted.adjustment_set == frozenset()
        assert adjusted.formula == "Y ~ X"

    def test_mediation_total_effect_empty_set(self, rng):
        df = pd.DataFrame({
            "X": rng.normal(size=100),
            "M": rng.normal(size=100),
            "Y": rng.normal(size=100),
        })
        model = pathmc.model("M ~ X\nY ~ M + X", data=df)
        adjusted = model.adjustment_model("X -> Y")
        assert adjusted.adjustment_set == frozenset()
        assert adjusted.formula == "Y ~ X"


class TestMultipleMinimalSets:
    MULTI_SPEC = "M1 ~ Z1 + X\nM2 ~ Z2\nY ~ M1 + M2\nX ~ Z2"

    def test_raises_and_lists_sets(self, rng):
        df = pd.DataFrame({
            v: rng.normal(size=80) for v in ["X", "Y", "Z1", "Z2", "M1", "M2"]
        })
        model = pathmc.model(self.MULTI_SPEC, data=df)
        with pytest.raises(ValueError, match="Several minimal") as exc_info:
            model.adjustment_model("X -> Y")
        message = str(exc_info.value)
        assert "{M2}" in message
        assert "{Z2}" in message
        assert 'adjustment_set="optimal"' in message

    def test_succeeds_with_explicit_set(self, rng):
        df = pd.DataFrame({
            v: rng.normal(size=80) for v in ["X", "Y", "Z1", "Z2", "M1", "M2"]
        })
        model = pathmc.model(self.MULTI_SPEC, data=df)
        adjusted = model.adjustment_model("X -> Y", adjustment_set={"Z2"})
        assert adjusted.adjustment_set == frozenset({"Z2"})
        assert "Z2" in adjusted.formula

    def test_optimal_set_is_nonminimal_and_formula_order_is_stable(self, rng):
        df = pd.DataFrame({
            v: rng.normal(size=80) for v in ["X", "Y", "Z1", "Z2", "M1", "M2"]
        })
        model = pathmc.model(self.MULTI_SPEC, data=df)
        adjusted = model.adjustment_model("X -> Y", adjustment_set="optimal")
        assert adjusted.adjustment_set == frozenset({"M2", "Z1"})
        assert adjusted.formula == "Y ~ X + M2 + Z1"

    def test_custom_formula_must_include_every_optimal_member(self, rng):
        df = pd.DataFrame({
            v: rng.normal(size=80) for v in ["X", "Y", "Z1", "Z2", "M1", "M2"]
        })
        model = pathmc.model(self.MULTI_SPEC, data=df)
        with pytest.raises(ValueError, match=r"Missing: \['M2', 'Z1'\]"):
            model.adjustment_model(
                "X -> Y",
                adjustment_set="optimal",
                formula="Y ~ X",
            )


class TestOptimalSelectionForms:
    SPEC = "X ~ I\nY ~ X + P"

    @staticmethod
    def _data(rng):
        return pd.DataFrame({
            name: rng.normal(size=80) for name in ["I", "X", "P", "Y", "W", "M"]
        })

    def test_default_remains_minimal_and_opt_in_adds_precision_variable(self, rng):
        model = pathmc.model(self.SPEC, data=self._data(rng))
        default = model.adjustment_model("X -> Y")
        optimal = model.adjustment_model("X -> Y", adjustment_set="optimal")
        assert default.adjustment_set == frozenset()
        assert default.formula == "Y ~ X"
        assert optimal.adjustment_set == frozenset({"P"})
        assert optimal.formula == "Y ~ X + P"

    def test_keyword_endpoints_and_direct_factory_dispatch(self, rng):
        model = pathmc.model(self.SPEC, data=self._data(rng))
        keyword = model.adjustment_model(
            treatment="X", outcome="Y", adjustment_set="optimal"
        )
        direct = AdjustmentModel.from_path_model(
            model,
            query="X -> Y",
            adjustment_set="optimal",
        )
        assert keyword.adjustment_set == frozenset({"P"})
        assert direct.adjustment_set == frozenset({"P"})

    def test_unknown_string_has_targeted_error(self, rng):
        model = pathmc.model(self.SPEC, data=self._data(rng))
        with pytest.raises(ValueError, match=r"Invalid adjustment_set='optmal'.*None"):
            model.adjustment_model("X -> Y", adjustment_set="optmal")  # type: ignore[arg-type]

    def test_variable_literally_named_optimal_is_an_explicit_set(self, rng):
        data = pd.DataFrame({
            name: rng.normal(size=80) for name in ["optimal", "X", "Y"]
        })
        model = pathmc.model("X ~ optimal\nY ~ X + optimal", data=data)
        adjusted = model.adjustment_model("X -> Y", adjustment_set={"optimal"})
        assert adjusted.adjustment_set == frozenset({"optimal"})

    def test_missing_optimal_data_column_uses_existing_construction_error(self, rng):
        model = pathmc.model(self.SPEC)
        data = self._data(rng).drop(columns=["P"])
        with pytest.raises(KeyError, match="P"):
            model.adjustment_model("X -> Y", adjustment_set="optimal", data=data)

    def test_valid_additional_formula_predictor_is_preserved(self, rng):
        spec = self.SPEC + "\nW ~ I"
        model = pathmc.model(spec, data=self._data(rng))
        adjusted = model.adjustment_model(
            "X -> Y",
            adjustment_set="optimal",
            formula="Y ~ X + P + W",
        )
        assert adjusted.adjustment_set == frozenset({"P"})
        assert adjusted.formula == "Y ~ X + P + W"

    def test_invalid_additional_formula_predictor_is_still_rejected(self, rng):
        model = pathmc.model("M ~ X\nY ~ M + P", data=self._data(rng))
        with pytest.raises(ValueError, match="descendant"):
            model.adjustment_model(
                "X -> Y",
                adjustment_set="optimal",
                formula="Y ~ X + P + M",
            )

    def test_bernoulli_outcome_constructs_with_graphical_option(self, rng):
        data = self._data(rng)
        data["Y"] = rng.binomial(1, 0.5, size=len(data)).astype(float)
        model = pathmc.model(self.SPEC, data=data, families={"Y": "bernoulli"})
        adjusted = model.adjustment_model("X -> Y", adjustment_set="optimal")
        assert adjusted.adjustment_set == frozenset({"P"})
        assert adjusted.outcome_model._families["Y"] == "bernoulli"

    def test_observed_o_set_unavailable_through_public_model(self):
        model = pathmc.model("M ~ X\nY ~ M\nQ ~ W\nM ~~ Q")
        with pytest.raises(ValueError, match=r"M ~~ Q.*explicit valid set"):
            model.adjustment_model("X -> Y", adjustment_set="optimal")

    def test_panel_guard_still_precedes_optimal_selection(self, rng):
        data = pd.DataFrame({
            "unit": ["a", "a", "b", "b"],
            "time": [0, 1, 0, 1],
            "X": rng.normal(size=4),
            "Y": rng.normal(size=4),
        })
        model = pathmc.model(
            "Y ~ X",
            data=data,
            panel={"unit": "unit", "time": "time"},
        )
        with pytest.raises(NotImplementedError, match="Panel adjustment models"):
            model.adjustment_model("X -> Y", adjustment_set="optimal")


class TestUnidentifiedQuery:
    def test_raises_without_compiling_inner_model(self, rng):
        # Y ~ T inside T ~~ Y is refused by model(). Residual confounding
        # through a mediator outside the block is still unidentifiable.
        spec = "T ~ Z\nM ~ T\nY ~ M\nT ~~ Y"
        df = pd.DataFrame({
            "T": rng.normal(size=80),
            "Y": rng.normal(size=80),
            "Z": rng.normal(size=80),
            "M": rng.normal(size=80),
        })
        model = pathmc.model(spec, data=df)
        with pytest.raises(ValueError, match="not identifiable"):
            model.adjustment_model("T -> Y")


class TestMultiHopQuery:
    def test_raises_mentioning_effect(self, rng):
        df = pd.DataFrame({
            "X": rng.normal(size=50),
            "M": rng.normal(size=50),
            "Y": rng.normal(size=50),
        })
        model = pathmc.model("M ~ X\nY ~ M", data=df)
        with pytest.raises(ValueError, match="effect\\(\\)"):
            model.adjustment_model("X -> M -> Y")


class TestQueryForms:
    def test_query_and_kwargs_agree(self, rng):
        df = _fork_df(rng)
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        adjusted = model.adjustment_model("X -> Y", treatment="X", outcome="Y")
        assert adjusted.treatment == "X"

    def test_mismatched_query_and_kwargs_error(self, rng):
        df = _fork_df(rng)
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        with pytest.raises(ValueError, match="specifies"):
            model.adjustment_model("X -> Y", treatment="Z", outcome="Y")


class TestDataBinding:
    def test_data_free_parent_requires_data(self):
        dag = pathmc.model("X ~ Z\nY ~ X + Z")
        with pytest.raises(ValueError, match="data="):
            dag.adjustment_model("X -> Y")

    def test_data_free_with_data_arg(self, rng):
        df = _fork_df(rng)
        dag = pathmc.model("X ~ Z\nY ~ X + Z")
        adjusted = dag.adjustment_model("X -> Y", data=df)
        assert adjusted.formula == "Y ~ X + Z"

    def test_data_bound_parent_works_without_data(self, rng):
        df = _fork_df(rng)
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        adjusted = model.adjustment_model("X -> Y")
        assert adjusted.outcome_model._data is not None


class TestInvalidAdjustmentAndFormulaVars:
    def test_descendant_in_adjustment_set(self, rng):
        df = pd.DataFrame({
            "X": rng.normal(size=80),
            "M": rng.normal(size=80),
            "Y": rng.normal(size=80),
        })
        model = pathmc.model("M ~ X\nY ~ M", data=df)
        with pytest.raises(ValueError, match="descendant"):
            model.adjustment_model("X -> Y", adjustment_set={"M"})

    def test_collider_in_adjustment_set(self, rng):
        df = pd.DataFrame({
            "X": rng.normal(size=80),
            "Y": rng.normal(size=80),
            "C": rng.normal(size=80),
        })
        model = pathmc.model("C ~ X + Y", data=df)
        with pytest.raises(ValueError, match="collider|descendant"):
            model.adjustment_model("X -> Y", adjustment_set={"C"})

    def test_descendant_in_formula_extra_term(self, rng):
        df = pd.DataFrame({
            "X": rng.normal(size=80),
            "Z": rng.normal(size=80),
            "M": rng.normal(size=80),
            "Y": rng.normal(size=80),
        })
        model = pathmc.model("Z ~ X\nM ~ X + Z\nY ~ M + Z", data=df)
        with pytest.raises(ValueError, match="descendant") as exc_info:
            model.adjustment_model(
                "X -> Y",
                formula="Y ~ X + Z + M",
            )
        assert "formula=" in str(exc_info.value)

    def test_formula_extras_that_open_a_path_together(self, rng):
        """Each collider is valid alone; conditioning on both opens the path.

        X <- U1 -> M <- U2 -> N <- U3 -> Y, with X -> Y. ``{M}`` stays
        blocked at N, and ``{N}`` stays blocked at M. ``{M, N}`` opens
        the only backdoor.
        """
        n = 60
        u1 = rng.normal(size=n)
        u2 = rng.normal(size=n)
        u3 = rng.normal(size=n)
        x = u1 + rng.normal(scale=0.2, size=n)
        spec = "M ~ U1 + U2\nN ~ U2 + U3\nX ~ U1\nY ~ X + U3"
        g = build_graph(parse_spec(spec))
        assert is_valid_adjustment_set(g, "X", "Y", {"M"})
        assert is_valid_adjustment_set(g, "X", "Y", {"N"})
        with pytest.raises(ValueError, match="does not block all backdoor"):
            is_valid_adjustment_set(g, "X", "Y", {"M", "N"})

        df = pd.DataFrame({
            "U1": u1,
            "U2": u2,
            "U3": u3,
            "M": u1 + u2 + rng.normal(scale=0.2, size=n),
            "N": u2 + u3 + rng.normal(scale=0.2, size=n),
            "X": x,
            "Y": 0.4 * x + u3 + rng.normal(scale=0.2, size=n),
        })
        model = pathmc.model(spec, data=df)
        with pytest.raises(ValueError, match="does not block all backdoor") as exc_info:
            model.adjustment_model(
                "X -> Y",
                adjustment_set=set(),
                formula="Y ~ X + M + N",
            )
        message = str(exc_info.value)
        assert "Formula predictors ['M', 'N']" in message
        assert "formula=" in message
        assert "adjustment_set=" not in message


class TestTreatmentAlwaysInFormula:
    def test_no_direct_edge_still_includes_treatment(self, rng):
        df = pd.DataFrame({
            "X": rng.normal(size=100),
            "Z": rng.normal(size=100),
            "M": rng.normal(size=100),
            "Y": rng.normal(size=100),
        })
        model = pathmc.model("Z ~ X\nM ~ X + Z\nY ~ M + Z", data=df)
        adjusted = model.adjustment_model("X -> Y")
        assert "X" in adjusted.formula
        assert adjusted.formula.startswith("Y ~ X")


class TestPriorInheritance:
    def test_sigma_copied_not_beta(self, rng):
        df = _fork_df(rng)
        model = pathmc.model(
            "X ~ Z\nY ~ X + Z",
            data=df,
            priors={"sigma_Y": Prior("HalfNormal", sigma=2.0)},
        )
        adjusted = model.adjustment_model("X -> Y")
        assert "sigma_Y" in adjusted.outcome_model._priors
        inherited = adjusted.outcome_model._priors["sigma_Y"]
        assert inherited.to_dict()["dist"] == "HalfNormal"
        assert inherited.to_dict()["kwargs"]["sigma"] == 2.0

    def test_beta_override_on_parent_raises(self, rng):
        df = _fork_df(rng)
        model = pathmc.model(
            "X ~ Z\nY ~ X + Z",
            data=df,
            priors={"beta_Y": Prior("Normal", mu=0, sigma=1)},
        )
        with pytest.raises(ValueError, match="beta_Y"):
            model.adjustment_model("X -> Y")

    def test_user_priors_on_adjustment_model(self, rng):
        df = _fork_df(rng)
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        adjusted = model.adjustment_model(
            "X -> Y",
            priors={"sigma_Y": Prior("HalfNormal", sigma=3.0)},
        )
        assert (
            adjusted.outcome_model._priors["sigma_Y"].to_dict()["kwargs"]["sigma"]
            == 3.0
        )

    def test_parent_beta_override_satisfied_by_user_priors(self, rng):
        df = _fork_df(rng)
        model = pathmc.model(
            "X ~ Z\nY ~ X + Z",
            data=df,
            priors={"beta_Y": Prior("Normal", mu=0, sigma=2.0)},
        )
        adjusted = model.adjustment_model(
            "X -> Y",
            priors={"beta_Y": Prior("Normal", mu=0, sigma=2.0)},
        )
        beta = adjusted.outcome_model._priors["beta_Y"].to_dict()
        assert beta["dist"] == "Normal"
        assert beta["kwargs"]["sigma"] == 2.0

    def test_parent_beta_override_without_user_beta_still_raises(self, rng):
        df = _fork_df(rng)
        model = pathmc.model(
            "X ~ Z\nY ~ X + Z",
            data=df,
            priors={"beta_Y": Prior("Normal", mu=0, sigma=2.0)},
        )
        with pytest.raises(ValueError, match="beta_Y"):
            model.adjustment_model(
                "X -> Y",
                priors={"sigma_Y": Prior("HalfNormal", sigma=3.0)},
            )

    def test_user_beta_override_keeps_inherited_dispersion(self, rng):
        df = _fork_df(rng)
        model = pathmc.model(
            "X ~ Z\nY ~ X + Z",
            data=df,
            priors={
                "beta_Y": Prior("Normal", mu=0, sigma=2.0),
                "sigma_Y": Prior("HalfNormal", sigma=4.0),
            },
        )
        adjusted = model.adjustment_model(
            "X -> Y",
            priors={"beta_Y": Prior("Normal", mu=0, sigma=5.0)},
        )
        priors = adjusted.outcome_model._priors
        assert priors["beta_Y"].to_dict()["kwargs"]["sigma"] == 5.0
        assert priors["sigma_Y"].to_dict()["kwargs"]["sigma"] == 4.0

    def test_set_priors_beta_override_requires_reduced_override(self, rng):
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=_fork_df(rng))
        model.set_priors({"beta_Y": Prior("Normal", mu=0, sigma=2)})

        with pytest.raises(ValueError, match=r"priors=\{'beta_Y'"):
            model.adjustment_model("X -> Y")

        adjusted = model.adjustment_model(
            "X -> Y", priors={"beta_Y": Prior("Normal", mu=0, sigma=3)}
        )
        assert (
            adjusted.outcome_model._priors["beta_Y"].to_dict()["kwargs"]["sigma"] == 3
        )

    def test_reset_beta_to_default_does_not_raise(self, rng):
        model = pathmc.model(
            "X ~ Z\nY ~ X + Z",
            data=_fork_df(rng),
            priors={"beta_Y": Prior("Normal", mu=0, sigma=2)},
        )
        model.set_priors({"beta_Y": Prior("Normal", mu=0, sigma=10)})

        adjusted = model.adjustment_model("X -> Y")
        assert adjusted.outcome_model._priors["beta_Y"] == model._priors["beta_Y"]

    def test_direct_pathmodel_beta_override_requires_reduced_override(self, rng):
        spec = parse_spec("X ~ Z\nY ~ X + Z")
        model = pathmc.PathModel(
            spec=spec,
            graph_info=build_graph(spec),
            data=nw.from_native(_fork_df(rng), eager_only=True),
            priors={"beta_Y": Prior("Normal", mu=0, sigma=2)},
        )

        with pytest.raises(ValueError, match=r"priors=\{'beta_Y'"):
            model.adjustment_model("X -> Y")

    def test_transform_parameter_prior_inherited_for_custom_formula(self, rng):
        formula = "Y ~ logistic_saturation(X, lam=lam_x) + Z"
        model = pathmc.model(
            f"X ~ Z\n{formula}",
            data=_fork_df(rng),
            priors={"lam_x": Prior("HalfNormal", sigma=7)},
        )

        adjusted = model.adjustment_model("X -> Y", formula=formula)
        assert adjusted.outcome_model._priors["lam_x"] == model._priors["lam_x"]

    def test_set_transform_parameter_prior_and_reduced_override(self, rng):
        formula = "Y ~ logistic_saturation(X, lam=lam_x) + Z"
        model = pathmc.model(f"X ~ Z\n{formula}", data=_fork_df(rng))
        model.set_priors({"lam_x": Prior("HalfNormal", sigma=7)})

        adjusted = model.adjustment_model("X -> Y", formula=formula)
        assert adjusted.outcome_model._priors["lam_x"] == model._priors["lam_x"]

        overridden = model.adjustment_model(
            "X -> Y",
            formula=formula,
            priors={"lam_x": Prior("HalfNormal", sigma=3)},
        )
        assert (
            overridden.outcome_model._priors["lam_x"].to_dict()["kwargs"]["sigma"] == 3
        )

    def test_explicit_categorical_coefficient_requires_override(self, rng):
        df = _region_fork_df(rng)
        parent_formula = "Y ~ X + C(region, reference='north')"
        model = pathmc.model(
            f"X ~ C(region)\n{parent_formula}",
            data=df,
            priors={
                "beta_Y_region": Prior(
                    "Normal",
                    mu=[10.0, -10.0],
                    sigma=1.0,
                    dims=("Y_region_levels",),
                )
            },
        )
        reduced = "Y ~ X + C(region, reference='south')"

        with pytest.raises(ValueError, match=r"priors=\{'beta_Y_region'"):
            model.adjustment_model("X -> Y", formula=reduced)

        adjusted = model.adjustment_model(
            "X -> Y",
            formula=reduced,
            priors={
                "beta_Y_region": Prior(
                    "Normal",
                    mu=[1.0, 2.0],
                    sigma=1.0,
                    dims=("Y_region_levels",),
                )
            },
        )
        mu = adjusted.outcome_model._priors["beta_Y_region"].to_dict()["kwargs"]["mu"]
        assert mu == [1.0, 2.0]

    def test_inferred_categorical_coefficient_requires_override(self, rng):
        df = _region_fork_df(rng)
        model = pathmc.model(
            "X ~ region\nY ~ X + region",
            data=df,
            priors={
                "beta_Y_region": Prior(
                    "Normal",
                    mu=[10.0, -10.0],
                    sigma=1.0,
                    dims=("Y_region_levels",),
                )
            },
        )

        with pytest.raises(ValueError, match=r"priors=\{'beta_Y_region'"):
            model.adjustment_model("X -> Y")

    def test_default_categorical_coefficient_does_not_raise(self, rng):
        df = _region_fork_df(rng)
        model = pathmc.model("X ~ region\nY ~ X + region", data=df)
        adjusted = model.adjustment_model("X -> Y")
        beta = adjusted.outcome_model._priors["beta_Y_region"].to_dict()
        assert beta["kwargs"]["sigma"] == 10
        assert beta["kwargs"]["mu"] == 0

    def test_hierarchical_categorical_hyperprior_is_inherited(self, rng):
        df = _region_fork_df(rng)
        parent = "Y ~ X + C(region, prior='hierarchical', reference='north')"
        reduced = "Y ~ X + C(region, prior='hierarchical', reference='south')"
        model = pathmc.model(
            f"X ~ C(region)\n{parent}",
            data=df,
            priors={"mu_beta_Y_region": Prior("Normal", mu=2.0, sigma=1.0)},
        )
        adjusted = model.adjustment_model("X -> Y", formula=reduced)
        mu = adjusted.outcome_model._priors["mu_beta_Y_region"].to_dict()
        assert mu["kwargs"]["mu"] == 2.0
        assert "beta_Y_region" not in adjusted.outcome_model._priors

    def test_vector_hierarchical_hyperprior_requires_override(self, rng):
        df = _region_fork_df(rng)
        parent = "Y ~ X + C(region, prior='hierarchical', reference='north')"
        reduced = "Y ~ X + C(region, prior='hierarchical', reference='south')"
        model = pathmc.model(
            f"X ~ C(region)\n{parent}",
            data=df,
            priors={
                "mu_beta_Y_region": Prior(
                    "Normal",
                    mu=[10.0, -10.0],
                    sigma=1.0,
                )
            },
        )

        with pytest.raises(
            ValueError, match=r"priors=\{'mu_beta_Y_region'"
        ) as exc_info:
            model.adjustment_model("X -> Y", formula=reduced)
        assert "coefficient" not in str(exc_info.value)

        adjusted = model.adjustment_model(
            "X -> Y",
            formula=reduced,
            priors={
                "mu_beta_Y_region": Prior(
                    "Normal",
                    mu=[1.0, 2.0],
                    sigma=1.0,
                    dims=("Y_region_levels",),
                )
            },
        )
        mu = adjusted.outcome_model._priors["mu_beta_Y_region"].to_dict()["kwargs"][
            "mu"
        ]
        assert mu == [1.0, 2.0]

    def test_beta_named_transform_parameter_is_inherited(self, rng):
        formula = "Y ~ logistic_saturation(X, lam=beta_lam) + Z"
        model = pathmc.model(
            f"X ~ Z\n{formula}",
            data=_fork_df(rng),
            priors={"beta_lam": Prior("HalfNormal", sigma=7)},
        )

        adjusted = model.adjustment_model("X -> Y", formula=formula)
        assert adjusted.outcome_model._priors["beta_lam"] == model._priors["beta_lam"]

    def test_unknown_shared_prior_fails_closed(self):
        from pathmc.adjustment import _resolve_reduced_priors

        spec = parse_spec("Y ~ X")
        custom = Prior("Normal", mu=0, sigma=2)
        default = Prior("Normal", mu=0, sigma=10)
        with pytest.raises(ValueError, match="kappa_Y") as exc_info:
            _resolve_reduced_priors(
                {"kappa_Y": custom},
                {"kappa_Y": default},
                {"kappa_Y": default},
                spec,
                "Y",
                None,
            )
        message = str(exc_info.value)
        assert "coefficient" not in message
        assert "priors={'kappa_Y'" in message

        inherited = _resolve_reduced_priors(
            {"kappa_Y": default},
            {"kappa_Y": default},
            {"kappa_Y": default},
            spec,
            "Y",
            None,
        )
        assert "kappa_Y" not in inherited

        overridden = _resolve_reduced_priors(
            {"kappa_Y": custom},
            {"kappa_Y": default},
            {"kappa_Y": default},
            spec,
            "Y",
            {"kappa_Y": Prior("Normal", mu=1, sigma=1)},
        )
        assert "kappa_Y" not in overridden


def _integer_region_fork(n: int = 8000, seed: int = 0) -> pd.DataFrame:
    """Fork where region codes are not linear in the confounding shift."""
    rng = np.random.default_rng(seed)
    region = rng.integers(1, 4, size=n)
    shift = np.array([0.0, 3.0, 0.2])[region - 1]
    x = 0.8 * shift + rng.normal(scale=0.5, size=n)
    y = 0.4 * x + shift + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"region": region, "X": x, "Y": y})


def _ols_slope(design: pd.DataFrame, y: np.ndarray, column: str) -> float:
    beta = np.linalg.lstsq(design.to_numpy(), y, rcond=None)[0]
    return float(beta[list(design.columns).index(column)])


class TestIntegerCategoricalAdjustment:
    """Integer codes declared with C() must stay factors in the reduced formula."""

    def test_default_formula_keeps_outcome_categorical_call(self):
        df = _integer_region_fork()
        model = pathmc.model(
            "X ~ C(region, reference=3)\nY ~ X + C(region, reference=1)",
            data=df,
        )
        adjusted = model.adjustment_model("X -> Y")

        assert adjusted.adjustment_set == frozenset({"region"})
        assert adjusted.formula == "Y ~ X + C(region, reference=1)"
        design = pd.DataFrame(adjusted.outcome_model.design("Y"))
        assert "region" not in design.columns
        assert {"region[T.2]", "region[T.3]"} <= set(design.columns)
        slope = _ols_slope(design, df["Y"].to_numpy(), "X")
        naive = _ols_slope(
            pd.DataFrame({"Intercept": 1.0, "X": df["X"]}),
            df["Y"].to_numpy(),
            "X",
        )
        assert abs(slope - 0.4) < 0.05
        assert abs(naive - slope) > 0.3

    def test_outcome_prior_and_reference_win_over_other_equations(self):
        df = _integer_region_fork(n=200)
        model = pathmc.model(
            "X ~ C(region, reference=3)\n"
            "Y ~ X + C(region, reference=1, prior='hierarchical')",
            data=df,
        )
        adjusted = model.adjustment_model("X -> Y")
        assert (
            adjusted.formula == "Y ~ X + C(region, reference=1, prior='hierarchical')"
        )
        columns = set(pd.DataFrame(adjusted.outcome_model.design("Y")).columns)
        assert "region" not in columns
        assert any(str(col).startswith("region[") for col in columns)

    def test_categorical_call_copied_when_outcome_omits_confounder(self):
        df = _integer_region_fork(n=400)
        # region -> X and region -> M -> Y, so region is a backdoor confounder
        # without appearing in the outcome equation.
        model = pathmc.model(
            "X ~ C(region, reference=2)\nM ~ C(region, reference=2)\nY ~ X + M",
            data=df.assign(M=df["region"]),
        )
        adjusted = model.adjustment_model("X -> Y", adjustment_set={"region"})
        assert adjusted.formula == "Y ~ X + C(region, reference=2)"

    @pytest.mark.parametrize(
        ("reference_source", "levels"),
        [
            ("1e20", (2e20, 1e20, 3e20)),
            (r"'A\x2bB'", ("A", "A+B", "B")),
            (r"'A\x2cB'", ("A", "A,B", "B")),
            (r"'A\x3bB'", ("A", "A;B", "B")),
            (r"'A\x7eB'", ("A", "A~B", "B")),
            (r"'A\x3a=B'", ("A", "A:=B", "B")),
        ],
    )
    def test_categorical_reference_source_round_trips(self, reference_source, levels):
        df = _integer_region_fork(n=90)
        df["region"] = df["region"].map(dict(enumerate(levels, start=1)))
        outcome_formula = f"Y ~ X + C(region, reference={reference_source})"
        model = pathmc.model(f"X ~ C(region)\n{outcome_formula}", data=df)
        adjusted = model.adjustment_model("X -> Y")

        assert adjusted.formula == outcome_formula
        pd.testing.assert_frame_equal(
            pd.DataFrame(adjusted.outcome_model.design("Y")),
            pd.DataFrame(model.design("Y")),
        )

    def test_categorical_treatment_keeps_nonlinear_level_contrasts(self):
        z = np.tile([1, 2, 3], 10)
        y = np.tile([0.0, 3.0, 0.2], 10)
        df = pd.DataFrame({"Z": z, "Y": y})
        model = pathmc.model("Y ~ C(Z, reference=1)", data=df)
        adjusted = model.adjustment_model("Z -> Y")

        assert adjusted.formula == "Y ~ C(Z, reference=1)"
        design = pd.DataFrame(adjusted.outcome_model.design("Y"))
        assert _ols_slope(design, y, "Z[T.2]") == pytest.approx(3.0)
        assert _ols_slope(design, y, "Z[T.3]") == pytest.approx(0.2)

    def test_custom_formula_with_c_is_unchanged(self):
        df = _integer_region_fork(n=400)
        model = pathmc.model(
            "X ~ C(region, reference=1)\nY ~ X + C(region, reference=1)",
            data=df,
        )
        custom = "Y ~ X + C(region, reference=3)"
        adjusted = model.adjustment_model("X -> Y", formula=custom)
        assert adjusted.formula == custom

    def test_integer_confounder_without_c_stays_continuous(self):
        rng = np.random.default_rng(0)
        n = 200
        z = rng.integers(0, 5, size=n)
        x = 0.7 * z + rng.normal(scale=0.5, size=n)
        y = 0.4 * x + 0.3 * z + rng.normal(scale=0.5, size=n)
        df = pd.DataFrame({"X": x, "Z": z, "Y": y})
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        adjusted = model.adjustment_model("X -> Y")
        assert adjusted.formula == "Y ~ X + Z"
        design = pd.DataFrame(adjusted.outcome_model.design("Y"))
        assert "Z" in design.columns
        assert not any(str(col).startswith("Z[") for col in design.columns)


@pytest.mark.parametrize("data_bound", [False, True])
def test_inferred_outcome_coding_takes_priority_over_hierarchical_confounder(
    rng, data_bound
):
    df = _region_fork_df(rng)
    spec = "X ~ C(region, prior='hierarchical')\nY ~ X + region"
    model = pathmc.model(spec, data=df if data_bound else None)
    adjusted = model.adjustment_model("X -> Y", data=None if data_bound else df)

    assert adjusted.formula == "Y ~ X + region"
    design = pd.DataFrame(adjusted.outcome_model.design("Y"))
    assert list(design.columns) == [
        "Intercept",
        "X",
        "region[T.south]",
        "region[T.west]",
    ]


class TestInnerModelTypes:
    def test_inner_is_pathmodel_with_pymc_model(self, rng):
        df = _fork_df(rng)
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        adjusted = model.adjustment_model("X -> Y")
        assert isinstance(adjusted.outcome_model, pathmc.PathModel)
        assert isinstance(adjusted.pymc_model, pm.Model)

    def test_no_bambi_import(self):
        import sys

        mods_before = set(sys.modules)
        import pathmc.adjustment  # noqa: F401

        new_mods = set(sys.modules) - mods_before
        assert "bambi" not in new_mods


class TestGraphVsReducedSpec:
    def test_graph_info_has_mediator_not_in_formula(self, rng):
        df = pd.DataFrame({
            "X": rng.normal(size=100),
            "M": rng.normal(size=100),
            "Y": rng.normal(size=100),
        })
        model = pathmc.model("M ~ X\nY ~ M", data=df)
        adjusted = model.adjustment_model("X -> Y")
        assert "M" in adjusted.graph_info.contemporaneous_dag.nodes
        inner_lhs = {reg.lhs for reg in adjusted.outcome_model._spec.regressions}
        assert inner_lhs == {"Y"}
        inner_predictors = {
            t.variable
            for reg in adjusted.outcome_model._spec.regressions
            for t in reg.terms
        }
        assert "M" not in inner_predictors


class TestFitAndEstimands:
    def test_ate_draws_shape(self, mock_pymc_sample, rng):
        df = _fork_df(rng)
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        adjusted = model.adjustment_model("X -> Y")
        adjusted.fit(draws=100, chains=2, random_seed=42)
        ate = adjusted.ate(values=(0.0, 1.0))
        assert "chain" in ate.dataset["Y"].dims
        assert "draw" in ate.dataset["Y"].dims
        assert len(ate.draws()) == 2 * 100

    def test_ate_without_outcome_treatment(self, mock_pymc_sample, rng):
        df = _fork_df(rng)
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        adjusted = model.adjustment_model("X -> Y")
        adjusted.fit(draws=50, chains=2, random_seed=42)
        ate_default = adjusted.ate()
        ate_values = adjusted.ate(values=(0, 1))
        assert ate_default.outcome == "Y"
        assert ate_values.treatment == "X"

    def test_wrong_treatment_raises(self, mock_pymc_sample, rng):
        df = _fork_df(rng)
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        adjusted = model.adjustment_model("X -> Y")
        adjusted.fit(draws=50, chains=1, random_seed=42)
        with pytest.raises(ValueError, match="This AdjustmentModel"):
            adjusted.ate("Y", "Z")

    def test_estimator_metadata(self, mock_pymc_sample, rng):
        df = _fork_df(rng)
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        adjusted = model.adjustment_model("X -> Y")
        adjusted.fit(draws=50, chains=2, random_seed=42)
        ate = adjusted.ate()
        assert ate.estimator == "regression_adjustment"
        assert ate.causal is True
        assert ate.interventional is True
        assert ate.identifiable is True
        assert ate.dataset.attrs["estimator"] == "regression_adjustment"

    def test_optimal_set_variables_are_stamped_on_estimand_and_interpret(
        self, mock_pymc_sample, rng
    ):
        spec = "M1 ~ Z1 + X\nM2 ~ Z2\nY ~ M1 + M2\nX ~ Z2"
        df = pd.DataFrame({
            v: rng.normal(size=80) for v in ["X", "Y", "Z1", "Z2", "M1", "M2"]
        })
        model = pathmc.model(spec, data=df)
        adjusted = model.adjustment_model("X -> Y", adjustment_set="optimal")
        adjusted.fit(draws=40, chains=2, random_seed=42)

        ate = adjusted.ate()
        comparisons = adjusted.comparisons(variable="X", average_by="all")

        assert ate.dataset.attrs["adjustment_set"] == ("M2", "Z1")
        assert comparisons.dataset.attrs["adjustment_set"] == ("M2", "Z1")
        assert ate.dataset.attrs["estimator"] == "regression_adjustment"
        assert comparisons.causal is True


class TestBernoulliATE:
    def test_ate_not_equal_treatment_coefficient(self, mock_pymc_sample, rng):
        n = 300
        x = rng.normal(size=n)
        p = 1 / (1 + np.exp(-(0.2 + 1.5 * x)))
        y = rng.binomial(1, p, size=n).astype(float)
        df = pd.DataFrame({"X": x, "Y": y})
        model = pathmc.model("Y ~ X", data=df, families={"Y": "bernoulli"})
        adjusted = model.adjustment_model("X -> Y")
        adjusted.fit(draws=100, chains=2, random_seed=42)
        ate = adjusted.ate(values=(0.0, 1.0))
        beta_post = _posterior(adjusted.outcome_model._idata)["beta_Y"]
        beta_x = float(beta_post.sel(Y_predictors="X").mean())
        ate_mean = ate.mean()
        assert ate.estimator == "regression_adjustment"
        # Coefficient is on logit scale; ATE is on probability scale.
        assert not np.isclose(ate_mean, beta_x, rtol=0.05, atol=0.05)


class TestPolarsInput:
    def test_polars_data_constructs(self, rng):
        pdf = _fork_df(rng)
        df = pl.from_pandas(pdf)
        model = pathmc.model("X ~ Z\nY ~ X + Z", data=df)
        adjusted = model.adjustment_model("X -> Y")
        assert adjusted.formula == "Y ~ X + Z"


class TestAttAtuSmoke:
    def test_att_smoke(self, mock_pymc_sample, rng):
        n = 200
        x = rng.normal(size=n)
        t = (rng.uniform(size=n) < 0.5).astype(float)
        y = 0.5 * t + 0.3 * x + rng.normal(scale=0.5, size=n)
        df = pd.DataFrame({"T": t, "X": x, "Y": y})
        model = pathmc.model("Y ~ T + X", data=df)
        adjusted = model.adjustment_model("T -> Y")
        adjusted.fit(draws=50, chains=2, random_seed=42)
        att = adjusted.att(values=(0, 1))
        assert att.estimator == "regression_adjustment"
        assert att._estimand == "ATT"

    def test_atu_smoke(self, mock_pymc_sample, rng):
        n = 200
        x = rng.normal(size=n)
        t = (rng.uniform(size=n) < 0.5).astype(float)
        y = 0.5 * t + 0.3 * x + rng.normal(scale=0.5, size=n)
        df = pd.DataFrame({"T": t, "X": x, "Y": y})
        model = pathmc.model("Y ~ T + X", data=df)
        adjusted = model.adjustment_model("T -> Y")
        adjusted.fit(draws=50, chains=2, random_seed=42)
        atu = adjusted.atu(values=(0, 1))
        assert atu.estimator == "regression_adjustment"


class TestNonMinimalSuperset:
    def test_valid_superset_accepted(self, rng):
        spec = "Z ~ W\nX ~ Z\nY ~ X + Z"
        df = pd.DataFrame({
            "W": rng.normal(size=100),
            "X": rng.normal(size=100),
            "Z": rng.normal(size=100),
            "Y": rng.normal(size=100),
        })
        model = pathmc.model(spec, data=df)
        adjusted = model.adjustment_model("X -> Y", adjustment_set={"Z", "W"})
        assert adjusted.adjustment_set == frozenset({"Z", "W"})
        assert "W" in adjusted.formula
        assert "Z" in adjusted.formula


class TestIsValidAdjustmentSet:
    def test_valid_minimal_and_superset(self):
        fork = build_graph(parse_spec("X ~ Z\nY ~ X + Z"))
        assert is_valid_adjustment_set(fork, "X", "Y", {"Z"})
        chain = build_graph(parse_spec("M ~ X\nY ~ M"))
        assert is_valid_adjustment_set(chain, "X", "Y", set())

    def test_descendant_raises(self):
        g = build_graph(parse_spec("M ~ X\nY ~ M"))
        with pytest.raises(ValueError, match="descendant"):
            is_valid_adjustment_set(g, "X", "Y", {"M"})

    def test_blocked_collider_is_valid(self):
        """M-bias plus a direct effect: {A, M} and {B, M} satisfy backdoor.

        M is a collider on X <- A -> M <- B -> Y, but A (or B) already
        blocks that path. Conditioning on M alone opens it.
        """
        g = build_graph(parse_spec("M ~ A + B\nX ~ A\nY ~ X + B"))
        assert is_valid_adjustment_set(g, "X", "Y", {"A", "M"})
        assert is_valid_adjustment_set(g, "X", "Y", {"B", "M"})
        warnings = collider_warnings(g, {"A", "M"}, "X", "Y")
        assert any("collider" in warning for warning in warnings)
        with pytest.raises(ValueError, match="does not block all backdoor"):
            is_valid_adjustment_set(g, "X", "Y", {"M"})

    def test_adjustment_model_accepts_blocked_collider(self, rng):
        n = 40
        a = rng.normal(size=n)
        b = rng.normal(size=n)
        noise = rng.normal(scale=0.3, size=n)
        x = a + rng.normal(scale=0.3, size=n)
        df = pd.DataFrame({
            "A": a,
            "B": b,
            "M": a + b + noise,
            "X": x,
            "Y": 0.5 * x + b + rng.normal(scale=0.3, size=n),
        })
        model = pathmc.model("M ~ A + B\nX ~ A\nY ~ X + B", data=df)
        adjusted = model.adjustment_model("X -> Y", adjustment_set={"A", "M"})
        assert adjusted.adjustment_set == frozenset({"A", "M"})


class TestResidualBlockValidation:
    """``is_valid_adjustment_set`` must honor ``~~`` blocks like ``adjustment_sets``."""

    IV_SPEC = "T ~ Z\nY ~ T\nT ~~ Y"
    COMPILABLE_SPEC = "T ~ Z\nM ~ T\nY ~ M\nT ~~ Y"

    def test_explicit_set_rejected_when_unidentifiable(self, rng):
        df = pd.DataFrame({
            "T": rng.normal(size=80),
            "Y": rng.normal(size=80),
            "Z": rng.normal(size=80),
            "M": rng.normal(size=80),
        })
        model = pathmc.model(self.COMPILABLE_SPEC, data=df)
        with pytest.raises(ValueError, match="not identifiable"):
            model.adjustment_model("T -> Y")

    def test_is_valid_adjustment_set_rejects_with_residual_block(self):
        g = build_graph(parse_spec(self.IV_SPEC))
        with pytest.raises(ValueError, match="does not block all backdoor"):
            is_valid_adjustment_set(g, "T", "Y", {"Z"})
