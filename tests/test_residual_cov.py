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
"""M7 gate tests: residual covariance (~~) compilation.

TestResidualCovCompilation verifies that ~~ produces MvNormal blocks.
TestResidualCovGuards verifies that ~~ is rejected for non-Gaussian outcomes.
"""

import numpy as np
import pandas as pd
import pymc as pm
import pytest

import pathmc

from conftest import PARALLEL_MEDIATORS_SPEC


@pytest.fixture(scope="module")
def fitted_parallel_mediators(mock_pymc_sample_module):
    """Parallel mediators model with ~~ fitted once for this module."""
    rng = np.random.default_rng(42)
    n = 200
    T = rng.normal(size=n)
    eps = rng.multivariate_normal([0, 0], [[0.16, 0.08], [0.08, 0.16]], size=n)
    M1 = 0.6 * T + eps[:, 0]
    M2 = 0.4 * T + eps[:, 1]
    Y = 0.5 * M1 + 0.3 * M2 + 0.2 * T + rng.normal(scale=0.5, size=n)
    data = pd.DataFrame({"T": T, "M1": M1, "M2": M2, "Y": Y})
    model = pathmc.model(PARALLEL_MEDIATORS_SPEC, data=data)
    model.fit(draws=100, tune=100, chains=1, random_seed=42)
    return model


class TestResidualCovCompilation:
    def test_residual_cov_compiles(self, parallel_mediators_data):
        model = pathmc.model(PARALLEL_MEDIATORS_SPEC, data=parallel_mediators_data)
        assert isinstance(model.pymc_model, pm.Model)

    def test_correlation_parameter_in_model(self, parallel_mediators_data):
        """The compiled model should contain an LKJ or correlation-related parameter."""
        model = pathmc.model(PARALLEL_MEDIATORS_SPEC, data=parallel_mediators_data)
        rv_names = {rv.name.lower() for rv in model.pymc_model.free_RVs}
        has_corr_param = any(
            keyword in name
            for name in rv_names
            for keyword in ("chol", "corr", "lkj", "rho")
        )
        assert has_corr_param, (
            f"No correlation parameter found in model. Free RV names: {rv_names}"
        )

    def test_residual_cov_model_has_observed(self, parallel_mediators_data):
        model = pathmc.model(PARALLEL_MEDIATORS_SPEC, data=parallel_mediators_data)
        assert len(model.pymc_model.observed_RVs) > 0


class TestResidualCovGuards:
    def test_residual_cov_requires_gaussian(self):
        """~~ between a Bernoulli and a Gaussian outcome should raise."""
        spec = "Y1 ~ X\nY2 ~ X\nY1 ~~ Y2"
        rng = np.random.default_rng(99)
        data = pd.DataFrame({
            "X": rng.normal(size=100),
            "Y1": rng.binomial(1, 0.5, size=100).astype(float),
            "Y2": rng.normal(size=100),
        })
        with pytest.raises(
            Exception, match="(?i)(gaussian|continuous|family|bernoulli|covariance)"
        ):
            pathmc.model(spec, data=data, families={"Y1": "bernoulli"})


class TestBlockVarDeterministics:
    """Block variables should have mu_{var} deterministics and wire through endogenous_rvs."""

    def test_mu_deterministics_exist(self, parallel_mediators_data):
        """Each block variable should have a mu_{var} Deterministic in the model."""
        model = pathmc.model(PARALLEL_MEDIATORS_SPEC, data=parallel_mediators_data)
        det_names = {d.name for d in model.pymc_model.deterministics}
        assert "mu_M1" in det_names, f"mu_M1 missing from deterministics: {det_names}"
        assert "mu_M2" in det_names, f"mu_M2 missing from deterministics: {det_names}"

    def test_block_vars_not_free_rvs(self, parallel_mediators_data):
        """Block variables should NOT appear as individual free RVs."""
        model = pathmc.model(PARALLEL_MEDIATORS_SPEC, data=parallel_mediators_data)
        free_rv_names = {rv.name for rv in model.pymc_model.free_RVs}
        assert "M1" not in free_rv_names
        assert "M2" not in free_rv_names
        assert not any(name.endswith("_joint") for name in free_rv_names)

    def test_lkj_prior_in_priors_output(self, parallel_mediators_data):
        """priors() should show the chol_{block} LKJ entry."""
        model = pathmc.model(PARALLEL_MEDIATORS_SPEC, data=parallel_mediators_data)
        prior_str = str(model.priors())
        assert "chol_M1_M2" in prior_str
        assert "LKJCholeskyCov" in prior_str


class TestBlockMemberDualWiring:
    """Downstream equations split estimation vs generative block wiring (#217)."""

    def test_likelihood_and_mu_det_use_different_block_inputs(
        self, parallel_mediators_data
    ):
        """Y's likelihood mu uses observed M1/M2; mu_Y uses structural mu_M1/mu_M2."""
        from pytensor.graph.traversal import ancestors

        model = pathmc.model(PARALLEL_MEDIATORS_SPEC, data=parallel_mediators_data)
        gen = model._gen_model

        def named_ancestors(var: object) -> set[str]:
            return {
                name
                for v in ancestors([var])
                if (name := getattr(v, "name", None)) is not None
            }

        y_likelihood_mu = gen["Y"].owner.inputs[2]
        mu_y_det = gen["mu_Y"]

        assert y_likelihood_mu is not mu_y_det
        assert "mu_M1" in named_ancestors(mu_y_det)
        assert "mu_M2" in named_ancestors(mu_y_det)
        assert "mu_M1" not in named_ancestors(y_likelihood_mu)
        assert "mu_M2" not in named_ancestors(y_likelihood_mu)

    def test_block_joint_scores_observed_mediator_values(self):
        """The fitted block likelihood uses the measured parent, not its mean."""
        data = pd.DataFrame({
            "X": [0.0, 1.0, 2.0, 3.0],
            "M": [3.0, -2.0, 4.0, -1.0],
            "Y1": [0.2, -0.4, 0.8, 0.1],
            "Y2": [-0.1, 0.5, 0.3, -0.2],
        })
        model = pathmc.model(
            "M ~ X\nY1 ~ M + X\nY2 ~ M + X\nY1 ~~ Y2", data=data
        ).pymc_model
        point = model.initial_point()
        likelihood = model.compile_logp(vars=[model["Y1_Y2_obs"]], sum=False)

        # Identity residual covariance: the independent Gaussian oracle is
        # evaluated at two coefficient allocations with very different means.
        centers_m = np.column_stack([3.0 * data["M"], np.zeros(len(data))])
        centers_x = np.column_stack([3.0 * data["X"], np.zeros(len(data))])
        observed = data[["Y1", "Y2"]].to_numpy()

        def gaussian_logp(center: np.ndarray) -> float:
            residual = observed - center
            return float(-0.5 * np.sum(residual**2) - len(data) * np.log(2 * np.pi))

        point_m = point.copy()
        point_m["beta_Y1"] = np.array([0.0, 3.0, 0.0])
        score_m = float(np.sum(likelihood(point_m)))
        point_x = point.copy()
        point_x["beta_Y1"] = np.array([0.0, 0.0, 3.0])
        score_x = float(np.sum(likelihood(point_x)))

        assert score_m == pytest.approx(gaussian_logp(centers_m))
        assert score_x == pytest.approx(gaussian_logp(centers_x))
        assert score_m != pytest.approx(score_x)

    def test_block_joint_uses_observed_bernoulli_parent(self):
        data = pd.DataFrame({
            "X": [0.0, 1.0, 2.0, 3.0],
            "B": [0.0, 1.0, 0.0, 1.0],
            "Y1": [0.2, -0.4, 0.8, 0.1],
            "Y2": [-0.1, 0.5, 0.3, -0.2],
        })
        model = pathmc.model(
            "B ~ X\nY1 ~ B\nY2 ~ B\nY1 ~~ Y2",
            data=data,
            families={"B": "bernoulli"},
        ).pymc_model
        point = model.initial_point()
        point["beta_Y1"] = np.array([0.0, 2.0])
        likelihood = model.compile_logp(vars=[model["Y1_Y2_obs"]], sum=False)
        actual = float(np.sum(likelihood(point)))
        observed = data[["Y1", "Y2"]].to_numpy()
        center = np.column_stack([2.0 * data["B"], np.zeros(len(data))])
        residual = observed - center
        expected = -0.5 * np.sum(residual**2) - len(data) * np.log(2 * np.pi)
        assert actual == pytest.approx(expected)

    def test_block_joint_uses_observed_and_imputed_parent_values(self):
        data = pd.DataFrame({
            "X": [0.0, 1.0, 2.0, 3.0],
            "M": [1.0, np.nan, -2.0, 0.5],
            "Y1": [0.2, -0.4, 0.8, 0.1],
            "Y2": [-0.1, 0.5, 0.3, -0.2],
        })
        model = pathmc.model("M ~ X\nY1 ~ M\nY2 ~ M\nY1 ~~ Y2", data=data).pymc_model
        point = model.initial_point()
        missing_name = next(name for name in point if name.startswith("M_unobserved"))
        point["beta_Y1"] = np.array([0.0, 2.0])
        likelihood = model.compile_logp(vars=[model["Y1_Y2_obs"]], sum=False)
        observed = data[["Y1", "Y2"]].to_numpy()

        def oracle(imputed: float) -> float:
            parent = np.array([1.0, imputed, -2.0, 0.5])
            residual = observed - np.column_stack([2.0 * parent, np.zeros(4)])
            return float(-0.5 * np.sum(residual**2) - 4 * np.log(2 * np.pi))

        low = point.copy()
        low[missing_name] = np.array([-1.0])
        high = point.copy()
        high[missing_name] = np.array([2.0])
        score_low = float(np.sum(likelihood(low)))
        score_high = float(np.sum(likelihood(high)))
        assert score_low == pytest.approx(oracle(-1.0))
        assert score_high == pytest.approx(oracle(2.0))
        assert score_low != pytest.approx(score_high)

    def test_downstream_block_conditions_on_upstream_block_observations(self):
        data = pd.DataFrame({
            "X": [0.0, 1.0, 2.0],
            "A1": [2.0, -1.0, 3.0],
            "A2": [0.2, 0.3, -0.1],
            "B1": [0.1, 0.2, 0.3],
            "B2": [-0.2, 0.4, -0.1],
        })
        model = pathmc.model(
            "A1 ~ X\nA2 ~ X\nB1 ~ A1\nB2 ~ A1\nA1 ~~ A2\nB1 ~~ B2",
            data=data,
        ).pymc_model
        point = model.initial_point()
        point["beta_B1"] = np.array([0.0, 2.0])
        actual = float(
            np.sum(model.compile_logp(vars=[model["B1_B2_obs"]], sum=False)(point))
        )
        observed = data[["B1", "B2"]].to_numpy()
        center = np.column_stack([2.0 * data["A1"], np.zeros(len(data))])
        residual = observed - center
        expected = -0.5 * np.sum(residual**2) - len(data) * np.log(2 * np.pi)
        assert actual == pytest.approx(expected)

    def test_incomplete_upstream_block_parent_keeps_structural_fallback(self):
        """Partial upstream blocks keep their prior structural-center behavior."""
        data = pd.DataFrame({
            "X": [0.0, 1.0, 2.0],
            "A1": [2.0, np.nan, 3.0],
            "A2": [0.2, 0.3, -0.1],
            "B1": [0.1, 0.2, 0.3],
            "B2": [-0.2, 0.4, -0.1],
        })
        model = pathmc.model(
            "A1 ~ X\nA2 ~ X\nB1 ~ A1\nB2 ~ A1\nA1 ~~ A2\nB1 ~~ B2",
            data=data,
        ).pymc_model
        point = model.initial_point()
        point["beta_A1"] = np.array([0.0, 1.0])
        point["beta_B1"] = np.array([0.0, 2.0])
        likelihood = model.compile_logp(vars=[model["B1_B2_obs"]], sum=False)
        actual = float(np.sum(likelihood(point)))

        observed = data[["B1", "B2"]].to_numpy()
        # Incomplete block parents keep the existing structural fallback for
        # the entire predictor column; this task does not schedule joint-level
        # imputations for an upstream residual block.
        center = np.column_stack([2.0 * data["X"], np.zeros(len(data))])
        residual = observed - center
        expected = -0.5 * np.sum(residual**2) - len(data) * np.log(2 * np.pi)
        assert actual == pytest.approx(expected)

    def test_prior_predictive_is_invariant_to_measured_upstream_block_values(self):
        x = np.arange(3.0)

        def prior_predictive(a: list[float]):
            data = pd.DataFrame({
                "X": x,
                "A": a,
                "C": [0.1, -0.2, 0.3],
                "Y": [0.1, 0.2, 0.3],
                "Z": [-0.1, 0.1, -0.2],
            })
            model = pathmc.model(
                "A ~ 0 + 1*X\nC ~ 0 + 0*X\nY ~ 0 + 2*A\nZ ~ 0 + 0*A\nA ~~ C\nY ~~ Z",
                data=data,
            )
            return model.sample_prior_predictive(
                var_names=["Y_Z_obs"], draws=40, random_seed=8
            )

        original = prior_predictive([3.0, -4.0, 6.0])
        changed = prior_predictive([10.0, 3.0, 13.0])

        assert set(original.children) == set(changed.children)
        assert {"prior", "prior_predictive", "observed_data"} <= set(original.children)
        assert set(original.prior_predictive.data_vars) == {"Y_Z_obs"}
        assert {"A_C_obs", "Y_Z_obs"} <= set(original.observed_data.data_vars)
        np.testing.assert_array_equal(
            original.prior_predictive["Y_Z_obs"].values,
            changed.prior_predictive["Y_Z_obs"].values,
        )
        assert not np.array_equal(
            original.observed_data["A_C_obs"].values,
            changed.observed_data["A_C_obs"].values,
        )

    def test_interaction_with_block_member_uses_observed_in_likelihood(self, rng):
        """Interaction terms on block members also resolve via observed data."""
        from pytensor.graph.traversal import ancestors

        n = 80
        t = rng.normal(size=n)
        eps = rng.multivariate_normal([0, 0], [[0.16, 0.08], [0.08, 0.16]], size=n)
        m1 = 0.6 * t + eps[:, 0]
        m2 = 0.4 * t + eps[:, 1]
        y = 0.3 * m1 * m2 + rng.normal(scale=0.5, size=n)
        data = pd.DataFrame({"T": t, "M1": m1, "M2": m2, "Y": y})
        spec = "M1 ~ T\nM2 ~ T\nY ~ M1:M2\nM1 ~~ M2"

        model = pathmc.model(spec, data=data)
        gen = model._gen_model

        def named_ancestors(var: object) -> set[str]:
            return {
                name
                for v in ancestors([var])
                if (name := getattr(v, "name", None)) is not None
            }

        y_likelihood_mu = gen["Y"].owner.inputs[2]
        mu_y_det = gen["mu_Y"]
        assert y_likelihood_mu is not mu_y_det
        assert "mu_M1" in named_ancestors(mu_y_det)
        assert "mu_M1" not in named_ancestors(y_likelihood_mu)


@pytest.mark.slow
class TestResidualCovSampling:
    def test_residual_cov_model_samples(self, fitted_parallel_mediators):
        """The model with ~~ should sample without errors."""
        summary = fitted_parallel_mediators.summary()
        assert summary is not None


@pytest.mark.slow
class TestBlockVarDoOperator:
    """do() should propagate through block variables correctly."""

    def test_do_through_block_vars_mean(self, fitted_parallel_mediators):
        """do() on an exogenous variable should propagate through block vars."""
        r0 = fitted_parallel_mediators.do(set={"T": 0.0}, kind="mean")
        r1 = fitted_parallel_mediators.do(set={"T": 1.0}, kind="mean")
        ate = r1.mean("Y") - r0.mean("Y")
        assert ate > 0, f"ATE of T on Y should be positive, got {ate}"

    def test_do_on_block_var_mean(self, fitted_parallel_mediators):
        """do() directly on a block variable runs and returns finite contrasts."""
        r0 = fitted_parallel_mediators.do(set={"M1": 0.0}, kind="mean")
        r1 = fitted_parallel_mediators.do(set={"M1": 1.0}, kind="mean")
        ate = r1.mean("Y") - r0.mean("Y")
        assert np.isfinite(ate), f"ATE of M1 on Y should be finite, got {ate}"

    def test_do_on_block_var_predictive(self, fitted_parallel_mediators):
        """do() directly on a block variable should work with kind='predictive'."""
        r0 = fitted_parallel_mediators.do(set={"M1": 0.0}, kind="predictive")
        r1 = fitted_parallel_mediators.do(set={"M1": 1.0}, kind="predictive")
        ate = r1.mean("Y") - r0.mean("Y")
        assert np.isfinite(ate), f"ATE of M1 on Y should be finite, got {ate}"


class TestResidualPredictiveDo:
    """Predictive do() must carry residual-block noise into descendants.

    The estimation graph observes block members, so a wrong implementation
    samples the descendant from observed parent columns. A hard intervention
    then leaves the descendant's predictive distribution unchanged, and an
    unintervened predictive draw omits upstream residual variance.
    """

    SPEC = "Y1 ~ X\nY2 ~ X\nZ ~ Y1\nY1 ~~ Y2"

    def _model(self) -> pathmc.PathModel:
        rng = np.random.default_rng(0)
        n = 80
        x = rng.normal(size=n)
        eps = rng.multivariate_normal([0, 0], [[1.0, 0.3], [0.3, 1.0]], size=n)
        y1 = 0.5 * x + eps[:, 0]
        y2 = -0.2 * x + eps[:, 1]
        z = 2.0 * y1 + rng.normal(scale=0.3, size=n)
        data = pd.DataFrame({"X": x, "Y1": y1, "Y2": y2, "Z": z})
        return pathmc.model(self.SPEC, data=data)

    def _fitted_point_model(self) -> pathmc.PathModel:
        import arviz as az

        model = self._model()
        free = [rv.name for rv in model.pymc_model.free_RVs]
        with model.pymc_model:
            prior = pm.sample_prior_predictive(draws=1, random_seed=1)
        point = prior["prior"].to_dataset().isel(chain=0, draw=0)
        n_draws = 40
        posterior = {}
        for name in free:
            arr = np.asarray(point[name].values)
            posterior[name] = np.broadcast_to(arr, (1, n_draws, *arr.shape)).copy()
        # Slope and intercept both 2: the Y1 contrast isolates the slope.
        posterior["beta_Z"][...] = 2.0
        posterior["sigma_Z"][...] = 0.3
        # Packed lower Cholesky of I_2: each block member has residual sd 1.
        posterior["chol_Y1_Y2"][...] = np.array([1.0, 0.0, 1.0])
        model._idata = az.from_dict({"posterior": posterior})
        return model

    def _point_model(
        self,
        spec: str,
        data: pd.DataFrame,
        overrides: dict[str, float | np.ndarray],
        latent: list[str] | None = None,
        families: dict[str, str] | None = None,
    ) -> pathmc.PathModel:
        import arviz as az

        model = pathmc.model(spec, data=data, latent=latent, families=families)
        free = [rv.name for rv in model.pymc_model.free_RVs]
        with model.pymc_model:
            prior = pm.sample_prior_predictive(draws=1, random_seed=1)
        point = prior["prior"].to_dataset().isel(chain=0, draw=0)
        n_draws = 40
        posterior = {}
        for name in free:
            arr = np.asarray(point[name].values)
            posterior[name] = np.broadcast_to(arr, (1, n_draws, *arr.shape)).copy()
        for name, value in overrides.items():
            posterior[name][...] = value
        model._idata = az.from_dict({"posterior": posterior})
        return model

    def test_sibling_wires_descendant_through_block_member(self):
        from pytensor.graph.traversal import ancestors

        model = self._model()
        sibling = model._predictive_gen_model()
        names = {getattr(v, "name", None) for v in ancestors([sibling["Z"]])}
        assert "Y1" in names
        assert "mu_Y1" not in names
        assert any(name and str(name).endswith("_joint") for name in names)
        free = {rv.name for rv in model.pymc_model.free_RVs}
        observed = {rv.name for rv in model.pymc_model.observed_RVs}
        assert "Y1" not in free
        assert "Z" in observed
        assert model.pymc_model.observed_RVs

    def test_mean_intervention_stays_structural(self):
        model = self._fitted_point_model()
        shift = model.do(set={"Y1": 1.0}, kind="mean").mean("Z") - model.do(
            set={"Y1": 0.0}, kind="mean"
        ).mean("Z")
        assert abs(shift - 2.0) < 1e-6, shift
        draws = model.do(set={"Y1": 1.0}, kind="mean").dataset["Z"].to_numpy()
        assert np.allclose(draws, draws.flat[0])

    def test_predictive_intervention_shifts_descendant_and_drops_block_noise(self):
        model = self._fitted_point_model()
        baseline = model.do(kind="predictive")
        at0 = model.do(set={"Y1": 0.0}, kind="predictive")
        at1 = model.do(set={"Y1": 1.0}, kind="predictive")
        shift = at1.mean("Z") - at0.mean("Z")
        assert abs(shift - 2.0) < 0.25, shift
        base_var = float(np.var(baseline.dataset["Z"].to_numpy()))
        fixed_var = float(np.var(at1.dataset["Z"].to_numpy()))
        assert base_var > 10 * fixed_var, (base_var, fixed_var)

    def test_predictive_intervention_shifts_within_block_descendant(self):
        """A within-block directed edge is refused, not compiled onto mu."""
        data = pd.DataFrame({"X": [0.0, 1.0], "Y1": [0.0, 1.0], "Y2": [0.1, 0.2]})
        with pytest.raises(NotImplementedError, match=r"Y2 ~ Y1"):
            pathmc.model("Y1 ~ X\nY2 ~ Y1\nY1 ~~ Y2", data=data)

    def test_within_block_descendant_reads_parent_residual(self):
        """Do not center a within-block child on the parent's structural mean."""
        data = pd.DataFrame({c: [0.0, 1.0] for c in ("X", "Y1", "Y2", "Y3")})
        with pytest.raises(NotImplementedError, match=r"Y2 ~ Y1") as exc:
            pathmc.model(
                "Y1 ~ X\nY2 ~ Y1\nY3 ~ Y2\nY1 ~~ Y2\nY2 ~~ Y3",
                data=data,
            )
        assert "Y3 ~ Y2" in str(exc.value)
        assert "Drop the within-block path" in str(exc.value)

    def test_predictive_within_block_keeps_upstream_residual(self):
        data = pd.DataFrame({c: [0.0, 1.0] for c in ("X", "Y1", "Y2", "Y3")})
        with pytest.raises(NotImplementedError, match="residual-covariance block"):
            pathmc.model(
                "Y1 ~ X\nY2 ~ Y1\nY3 ~ Y2\nY1 ~~ Y2\nY2 ~~ Y3",
                data=data,
            )

    def test_predictive_latent_reads_sampled_parent_joint(self):
        n = 40
        data = pd.DataFrame({
            "X": np.zeros(n),
            "Y1": np.zeros(n),
            "Y2": np.zeros(n),
            "Z": np.zeros(n),
        })
        model = self._point_model(
            "Y1 ~ X\nY2 ~ X\nL ~ Y1\nZ ~ L\nY1 ~~ Y2",
            data,
            {
                "beta_Y1": 3.0,
                "beta_L": 2.0,
                "beta_Z": 1.0,
                "sigma_Z": 0.3,
                "chol_Y1_Y2": np.array([1.0, 0.0, 1.0]),
            },
            latent=["L"],
        )
        # X is 0 and both Y1 coefficients are 3, so mu_Y1 is 3.
        # Both L coefficients are 2, so the structural latent is 2 + 2*3.
        structural = model.do(kind="mean").mean("L")
        predictive = model.do(kind="predictive")
        assert abs(structural - 8.0) < 1e-6, structural
        assert abs(predictive.mean("L") - structural) < 0.75, predictive.mean("L")
        assert float(np.var(predictive.dataset["L"].to_numpy())) > 1.0

    def test_reentry_parent_is_structural_not_data_column(self):
        """A block member must not read an outside parent from the data column.

        Compiling the block when the first member is referenced resolves the
        later member's parent before that parent exists, so the resolver falls
        back to the raw column. Predictive variance then collapses to the
        member's own residual.
        """
        from pytensor.graph.traversal import ancestors

        n = 80
        data = pd.DataFrame({c: np.zeros(n) for c in ("X", "Y1", "M", "Y2")})
        spec = "Y1 ~ X\nM ~ Y1\nY2 ~ M\nY1 ~~ Y2"
        model = self._point_model(
            spec,
            data,
            {
                "beta_Y1": 0.0,
                "beta_M": 1.0,
                "beta_Y2": 1.0,
                "sigma_M": 1.0,
                "chol_Y1_Y2": np.array([1.0, 0.0, 1.0]),
            },
        )
        est_mu = {
            getattr(v, "name", None) for v in ancestors([model.pymc_model["mu_Y2"]])
        }
        assert "mu_M" in est_mu
        sibling = model._predictive_gen_model()
        y2_names = {getattr(v, "name", None) for v in ancestors([sibling["Y2"]])}
        assert "M" in y2_names
        assert "Y1" in y2_names
        draws = model.do(kind="predictive")
        var_y2 = float(np.var(draws.dataset["Y2"].to_numpy()))
        # Y2 = M + e2 and M = Y1 + e_M, so variance is about 3, not Var(e2).
        assert var_y2 > 2.0, var_y2

    def test_mean_do_on_outside_parent_reaches_later_member(self):
        """do(M) must shift a later block member that reads M structurally.

        The mean walk used to replace only the free RV. Block members read
        ``mu_M``, so the intervention never arrived and ate() stayed 0.
        """
        n = 40
        data = pd.DataFrame({c: np.zeros(n) for c in ("X", "Y1", "M", "Y2", "Z")})
        model = self._point_model(
            "Y1 ~ X\nM ~ 0 + 2*Y1\nY2 ~ 0 + 4*M\nZ ~ 0 + 1*Y2\nY1 ~~ Y2",
            data,
            {"beta_Y1": 0.0},
        )
        shift = model.do(set={"M": 1.0}, kind="mean").mean("Y2") - model.do(
            set={"M": 0.0}, kind="mean"
        ).mean("Y2")
        assert abs(shift - 4.0) < 1e-6, shift
        assert abs(model.ate("Z", "M", kind="mean").mean() - 4.0) < 1e-6
        product = self._point_model(
            "Y1 ~ X\nM ~ Y1\nY2 ~ 0 + 4*M:X\nY1 ~~ Y2",
            pd.DataFrame({
                "X": np.ones(n),
                "Y1": np.zeros(n),
                "M": np.zeros(n),
                "Y2": np.zeros(n),
            }),
            {"beta_Y1": 0.0, "beta_M": 0.0},
        )
        product_shift = product.do(set={"M": 1.0}, kind="mean").mean("Y2") - product.do(
            set={"M": 0.0}, kind="mean"
        ).mean("Y2")
        assert abs(product_shift - 4.0) < 1e-6, product_shift

    def test_non_gaussian_parent_is_response_scale(self):
        """A Bernoulli parent of a block member is on the probability scale.

        Leaving ``mu_M`` on the logit scale makes an unintervened descendant
        track the linear predictor, and do(M) never reaches that descendant.
        """
        n = 60
        data = pd.DataFrame({
            "X": np.zeros(n),
            "M": np.zeros(n),
            "Y1": np.zeros(n),
            "Y2": np.zeros(n),
        })
        model = self._point_model(
            "M ~ X\nY1 ~ X\nY2 ~ 0 + 4*M\nY1 ~~ Y2",
            data,
            {"beta_M": np.array([1.0, 0.0]), "beta_Y1": np.array([0.0, 0.0])},
            families={"M": "bernoulli"},
        )
        expected = 4.0 / (1.0 + np.exp(-1.0))
        observed = model.do(kind="mean").mean("Y2")
        assert abs(observed - expected) < 1e-6, (observed, expected)
        shift = model.do(set={"M": 1.0}, kind="mean").mean("Y2") - model.do(
            set={"M": 0.0}, kind="mean"
        ).mean("Y2")
        assert abs(shift - 4.0) < 1e-6, shift


def _panel_residual_cov_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    regions = ["North", "South", "East"]
    rows = []
    for region in regions:
        for week in range(1, 26):
            rows.append({
                "region": region,
                "week": week,
                "X": rng.normal(),
                "Y1": rng.normal(),
                "Y2": rng.normal(),
            })
    return pd.DataFrame(rows)


PANEL = {"unit": "region", "time": "week"}


class TestScanPanelResidualCov:
    """Temporal Gaussian panels honor the same residual block as non-scan panels."""

    @pytest.mark.parametrize("term", ["X + lag(Y1)", "adstock(X, decay=theta)"])
    def test_model_scan_panel_has_joint_covariance(self, term):
        model = pathmc.model(
            f"Y1 ~ {term}\nY2 ~ X\nY1 ~~ Y2",
            data=_panel_residual_cov_data(),
            panel=PANEL,
        )
        assert "chol_Y1_Y2" in {rv.name for rv in model.pymc_model.free_RVs}
        assert {rv.name for rv in model.pymc_model.observed_RVs} == {"Y1_Y2_obs"}

    def test_simulate_params_template_scan_panel(self):
        template = pathmc.simulate_params_template(
            "Y1 ~ X + lag(Y1)\nY2 ~ X\nY1 ~~ Y2",
            data=_panel_residual_cov_data()[["region", "week", "X"]],
            panel=PANEL,
        )
        assert {k: v["shape"] for k, v in template.items()} == {
            "beta_Y1": (3,),
            "beta_Y2": (2,),
            "chol_Y1_Y2": (3,),
        }

    def test_model_panel_without_scan_still_has_chol(self):
        df = _panel_residual_cov_data()
        model = pathmc.model("Y1 ~ X\nY2 ~ X\nY1 ~~ Y2", data=df, panel=PANEL)
        free_rv_names = {rv.name for rv in model.pymc_model.free_RVs}
        assert "chol_Y1_Y2" in free_rv_names


class TestWithinBlockDirectedEdgeRefusal:
    """model() must refuse the density simulate() already refuses.

    A candidate that still centers ``mu_Y2`` on ``mu_Y1`` compiles these
    specs and fails here. A blanket ``~~`` refusal fails the clean-block case.
    """

    def test_model_and_simulate_refuse_within_block_edge(self):
        data = pd.DataFrame({
            "X": [0.0, 1.0, 2.0],
            "Y1": [0.2, -0.4, 0.1],
            "Y2": [0.0, 1.0, -1.0],
        })
        spec = "Y1 ~ X\nY2 ~ Y1\nY1 ~~ Y2"
        for caller in (
            lambda: pathmc.model(spec, data=data),
            lambda: pathmc.model(spec),
            lambda: pathmc.simulate(
                spec,
                data=data[["X"]],
                params={
                    "beta_Y1": [0.0, 1.0],
                    "beta_Y2": [0.0, 1.5],
                    "chol_Y1_Y2": [1.0, 0.0, 1.0],
                },
            ),
            lambda: pathmc.simulate_params_template(spec, data=data),
        ):
            with pytest.raises(NotImplementedError, match=r"Y2 ~ Y1") as exc:
                caller()
            message = str(exc.value)
            assert "residual-covariance block" in message
            assert "Drop the within-block path or the ~~ clause." in message

    def test_interaction_and_transform_are_the_same_refusal(self):
        data = pd.DataFrame({
            "X": [0.0, 1.0, 2.0],
            "Y1": [0.2, -0.4, 0.1],
            "Y2": [0.0, 1.0, -1.0],
        })
        with pytest.raises(NotImplementedError, match=r"Y2 ~ Y1"):
            pathmc.model("Y1 ~ X\nY2 ~ Y1:X\nY1 ~~ Y2", data=data)
        with pytest.raises(NotImplementedError, match=r"Y2 ~ Y1"):
            pathmc.model(
                "Y1 ~ X\nY2 ~ adstock(Y1, decay=theta)\nY1 ~~ Y2",
                data=data,
            )

    def test_clean_residual_block_still_compiles(self):
        data = pd.DataFrame({
            "X": [0.0, 1.0, 2.0],
            "Y1": [0.2, -0.4, 0.1],
            "Y2": [0.0, 1.0, -1.0],
            "Z": [1.0, 0.0, 1.0],
        })
        model = pathmc.model("Y1 ~ X\nY2 ~ X\nZ ~ Y1\nY1 ~~ Y2", data=data)
        assert "chol_Y1_Y2" in {rv.name for rv in model.pymc_model.free_RVs}
        drawn = pathmc.simulate(
            "Y1 ~ X\nY2 ~ X\nY1 ~~ Y2",
            data=data[["X"]],
            params={
                "beta_Y1": [0.0, 0.5],
                "beta_Y2": [0.0, -0.5],
                "chol_Y1_Y2": [1.0, 0.0, 1.0],
            },
            random_seed=0,
        )
        assert {"Y1", "Y2"} <= set(drawn.columns)


def _compiled_sd_logp(
    model: pathmc.PathModel, chol_name: str, value: np.ndarray
) -> float:
    """Log-density of the scale distribution cloned into an LKJ residual."""
    packed = model.pymc_model[chol_name]
    sd_dist = packed.owner.inputs[3]
    logp = pm.logp(sd_dist, np.asarray(value, dtype=float))
    return float(np.sum(logp.eval()))


def _reference_sd_logp(priors: list, value: np.ndarray) -> float:
    total = 0.0
    for prior, point in zip(priors, value, strict=True):
        params = {
            name: param
            for name, param in prior.parameters.items()
            if not hasattr(param, "create_variable")
        }
        dist = prior.pymc_distribution.dist(**params)
        total += float(pm.logp(dist, point).eval())
    return total


class TestResidualScalePriorIsCompiled:
    """A residual-scale prior the table shows is the scale LKJ compiles."""

    def test_issue_590_custom_halfnormal_is_compiled_scale(self):
        data = pd.DataFrame({
            "X": [0.0, 1.0, 2.0, 3.0],
            "M1": [0.1, 0.2, -0.1, 0.4],
            "M2": [0.2, -0.3, 0.1, 0.0],
        })
        model = pathmc.model(
            "M1 ~ X\nM2 ~ X\nM1 ~~ M2",
            data=data,
            priors={
                "sigma_M1": pathmc.Prior("HalfNormal", sigma=1e-6),
                "sigma_M2": pathmc.Prior("HalfNormal", sigma=1e-6),
            },
        )
        assert [rv.name for rv in model.pymc_model.free_RVs] == [
            "beta_M1",
            "beta_M2",
            "chol_M1_M2",
        ]
        packed = model.pymc_model["chol_M1_M2"]
        sd = packed.owner.inputs[3]
        scale = np.asarray(pm.compile([], sd.owner.inputs[3])())
        np.testing.assert_allclose(np.ravel(scale), 1e-6)
        prior_str = str(model.priors())
        assert "sigma_M1: HalfNormal(sigma=1e-06)" in prior_str
        assert "sd_dist=HalfNormal(1)" not in prior_str
        with pytest.raises(ValueError, match="Unknown prior key"):
            model.set_priors({"chol_M1_M2": pathmc.Prior("HalfNormal", sigma=1e-6)})

    def test_unequal_and_reset_scales_are_compiled(self):
        data = pd.DataFrame({
            "X": [0.0, 1.0, 2.0, 3.0],
            "M1": [0.1, 0.2, -0.1, 0.4],
            "M2": [0.2, -0.3, 0.1, 0.0],
            "M3": [0.0, 0.1, 0.2, -0.2],
        })
        model = pathmc.model(
            "M1 ~ X\nM2 ~ X\nM3 ~ X\nM1 ~~ M2\nM2 ~~ M3",
            data=data,
            priors={
                "sigma_M1": pathmc.Prior("HalfNormal", sigma=1e-6),
                "sigma_M2": pathmc.Prior("Exponential", lam=4.0),
                "sigma_M3": pathmc.Prior("HalfNormal", sigma=0.25),
            },
        )
        value = np.array([0.2, 0.4, 0.5])
        observed = _compiled_sd_logp(model, "chol_M1_M2_M3", value)
        expected = _reference_sd_logp(
            [
                pathmc.Prior("HalfNormal", sigma=1e-6),
                pathmc.Prior("Exponential", lam=4.0),
                pathmc.Prior("HalfNormal", sigma=0.25),
            ],
            value,
        )
        assert observed == pytest.approx(expected)
        assert "sd_dist=HalfNormal(1)" not in str(model.priors())

        model.set_priors({"sigma_M2": pathmc.Prior("HalfNormal", sigma=0.5)})
        packed = model.pymc_model["chol_M1_M2_M3"]
        scale = np.asarray(packed.owner.inputs[3].owner.inputs[3].eval())
        np.testing.assert_allclose(scale, [1e-6, 0.5, 0.25])


def test_nested_marginal_scale_in_mixed_block_has_bound_logp():
    """Nested scale priors are inputs to the mixed distribution's density."""
    data = pd.DataFrame({
        "X": [0.0, 1.0, -1.0],
        "a": [1.0, 2.0, 3.0],
        "b": [-1.0, 0.0, 1.0],
    })
    model = pathmc.model(
        "a ~ X\nb ~ X\na ~~ b",
        data,
        priors={
            "sigma_a": pathmc.Prior(
                "HalfNormal", sigma=pathmc.Prior("HalfNormal", sigma=0.4)
            ),
            "sigma_b": pathmc.Prior("Exponential", lam=2.0),
        },
    )
    graph = model.pymc_model
    assert "a_sigma" in {rv.name for rv in graph.free_RVs}
    assert np.isfinite(graph.compile_logp()(graph.initial_point()))
    assert np.isfinite(graph.compile_dlogp()(graph.initial_point())).all()
