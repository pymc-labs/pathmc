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
"""Maximum likelihood on the marginal model against published lavaan fits.

The marginal ``sem_obs`` log density is maximised with SciPy. Only the
likelihood is optimised: priors, the LKJ density and the transform
Jacobians are all left out, so the optimum is lavaan's ML estimate. The
reference numbers are transcribed from the lavaan tutorial (lavaan's
default ``sem()``/``cfa()`` settings, ML, N-divisor covariance):

- Holzinger & Swineford (1939), https://lavaan.ugent.be/tutorial/cfa.html
- Bollen's Political Democracy, https://lavaan.ugent.be/tutorial/sem.html
- Wheaton et al. (1977), https://lavaan.ugent.be/tutorial/cov.html, fitted
  here to rows with the published covariance (``data/generate_wheaton.py``)

lavaan prints three decimals. Residual covariances are compared as the
implied covariance, not the raw shared-cause loadings, which lie on a ridge.

The optimum also drives :mod:`pathmc.sem_results` as a one-draw posterior:
its test statistic, degrees of freedom, SRMR and ``std.all`` column are
compared with the same pages (``summary(fit, standardized = TRUE)`` and
``fit_measures = TRUE``). lavaan counts no intercepts for these models (no
mean structure); pathmc's count adds one per indicator and its moment count
adds the means, so the degrees of freedom agree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytensor.tensor as pt
import pytest
import xarray as xr
from pymc.blocking import DictToArrayBijection, RaveledVars
from scipy import optimize, stats

import pathmc
from pathmc import sem_results
from pathmc.paths import data_dir

HOLZINGER = """
visual  =~ x1 + x2 + x3
textual =~ x4 + x5 + x6
speed   =~ x7 + x8 + x9
"""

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

WHEATON = """
ses     =~ education + sei
alien67 =~ anomia67 + powerless67
alien71 =~ anomia71 + powerless71
alien71 ~ alien67 + ses
alien67 ~ ses
anomia67 ~~ anomia71
powerless67 ~~ powerless71
"""


class MLFit:
    """Maximise the observed log density of a compiled marginal model."""

    def __init__(
        self, path_model: pathmc.PathModel, seed: int = 0, n_starts: int = 4
    ) -> None:
        model = path_model._pymc_model
        self.model = model
        self.path_model = path_model
        value_vars = model.value_vars
        loglik = model.logp(vars=model.observed_RVs, jacobian=False)
        grads = pt.grad(loglik, value_vars)
        fn = model.compile_fn([loglik, *grads], inputs=value_vars, point_fn=False)
        info = DictToArrayBijection.map(model.initial_point()).point_map_info
        self._info = info

        def _unpack(x):
            return DictToArrayBijection.rmap(RaveledVars(x, info))

        def objective(x):
            point = _unpack(x)
            out = fn(*[point[v.name] for v in value_vars])
            grad = np.concatenate([np.ravel(g) for g in out[1:]])
            return -float(out[0]), -grad

        # The shared-cause loadings make the surface multimodal (a pair's
        # covariance can collapse onto a loading's boundary), so keep the
        # best of several starts.
        rng = np.random.default_rng(seed)
        result = None
        for _ in range(n_starts):
            start = model.initial_point()
            for name in start:
                if name.startswith("rescov_load"):
                    # The likelihood gradient vanishes when both loadings are 0.
                    start[name] = start[name] + 0.5 + rng.random(start[name].shape)
                if name.startswith("lambda_marker_"):
                    # A raw anchor of 0 switches its factor off (c_f = 0),
                    # where the gradient of every loading on it vanishes too.
                    start[name] = start[name] + 1.0 + rng.random(start[name].shape)
            trial = optimize.minimize(
                objective,
                DictToArrayBijection.map(start).data,
                jac=True,
                method="L-BFGS-B",
                options={
                    "maxiter": 20_000,
                    "maxfun": 40_000,
                    "gtol": 1e-9,
                    "ftol": 1e-15,
                },
            )
            if result is None or trial.fun < result.fun:
                result = trial
        assert result is not None
        self.result = result
        self.loglik = -float(result.fun)
        point = _unpack(result.x)
        names = [v.name for v in (*model.free_RVs, *model.deterministics)]
        outs = model.replace_rvs_by_values([model[n] for n in names])
        values = model.compile_fn(
            outs, inputs=value_vars, point_fn=False, on_unused_input="ignore"
        )(*[point[v.name] for v in value_vars])
        self.values = dict(zip(names, values, strict=True))

    def beta(self, lhs: str, predictor: str) -> float:
        preds = list(self.model.coords[f"{lhs}_predictors"])
        return float(self.values[f"beta_{lhs}"][preds.index(predictor)])

    def residual_cov(self, a: str, b: str) -> float:
        """Total residual (co)variance: unique part plus shared causes."""
        pairs = self.path_model._graph_info.residual_pairs
        load_a = self.values.get("rescov_load_a", np.zeros(0))
        load_b = self.values.get("rescov_load_b", np.zeros(0))
        if a == b:
            total = float(self.values[f"sigma_{a}"]) ** 2
            for k, (u, v) in enumerate(pairs):
                total += load_a[k] ** 2 if u == a else 0.0
                total += load_b[k] ** 2 if v == a else 0.0
            return total
        k = pairs.index(tuple(sorted((a, b))))
        return float(load_a[k] * load_b[k])

    def factor_cov(self, block: str, a: str, b: str) -> float:
        members = block.split("_")
        i, j = members.index(a), members.index(b)
        sd = [float(self.values[f"sigma_{f}"]) for f in members]
        return float(self.values[f"chol_{block}_corr"][i, j] * sd[i] * sd[j])

    def posterior(self) -> xr.Dataset:
        """The optimum as a posterior with one chain and one draw."""
        dims = self.model.named_vars_to_dims
        data = {}
        for name, value in self.values.items():
            value = np.asarray(value)
            own = dims.get(name)
            own = (
                tuple(own)
                if own
                else tuple(f"{name}_dim_{i}" for i in range(value.ndim))
            )
            data[name] = (("chain", "draw", *own), value[None, None])
        coords = {k: list(v) for k, v in self.model.coords.items() if v is not None}
        return xr.Dataset(data, coords={**coords, "chain": [0], "draw": [0]})

    def matrices(self) -> sem_results.SEMMatrices:
        m = self.path_model
        return sem_results.sem_matrices(
            m._spec, m._graph_info, self.posterior(), m._data, m._families
        )

    def table(self) -> pd.DataFrame:
        m = self.path_model
        rows = sem_results.parameter_rows(
            m._spec, m._graph_info, self.posterior(), self.matrices()
        )
        return sem_results.parameter_frame(rows).set_index(["lhs", "op", "rhs"])

    def fit_measures(self) -> sem_results.FitMeasures:
        m = self.path_model
        return sem_results.fit_measures(
            m._spec, m._graph_info, self.matrices(), m._data, random_seed=0
        )

    def chi_square(self) -> float:
        """Likelihood-ratio statistic against the saturated model, as lavaan."""
        y = self.path_model._data.to_pandas()[
            list(self.model.coords["sem_vars"])
        ].to_numpy()
        cov = np.cov(y, rowvar=False, ddof=0)
        saturated = stats.multivariate_normal(y.mean(axis=0), cov).logpdf(y).sum()
        return 2.0 * (saturated - self.loglik)


def _assert_residual_measures(measures, *, srmr: float, crmr: float) -> None:
    """Compare SRMR and CRMR at the ML point with lavaan's values.

    The references are lavaan 0.7.4 ``fitMeasures()`` on the same data files
    without a mean structure (``srmr`` and ``crmr``; equal to
    ``srmr_bentler_nomean`` and ``crmr_nomean`` with one). The tutorial pages
    publish only the Holzinger-Swineford SRMR. At a single draw the
    posterior-mean measures equal the per-draw ones.
    """
    assert abs(float(measures.srmr[0, 0]) - srmr) <= 5e-4
    assert abs(float(measures.crmr[0, 0]) - crmr) <= 5e-4
    assert measures.srmr_mean == pytest.approx(float(measures.srmr[0, 0]))
    assert measures.crmr_mean == pytest.approx(float(measures.crmr[0, 0]))


def _close(estimate: float, reference: float) -> None:
    """Agreement to lavaan's printed precision, allowing for its rounding."""
    assert abs(estimate - reference) <= 1.5e-3 + 2e-4 * abs(reference), (
        estimate,
        reference,
    )


@pytest.fixture(scope="module")
def holzinger():
    df = pd.read_csv(data_dir / "holzinger_swineford_1939.csv")
    return MLFit(pathmc.model(HOLZINGER, data=df[[f"x{i}" for i in range(1, 10)]]))


@pytest.fixture(scope="module")
def political_democracy():
    df = pd.read_csv(data_dir / "political_democracy.csv")
    return MLFit(pathmc.model(POLITICAL_DEMOCRACY, data=df))


@pytest.fixture(scope="module")
def wheaton():
    df = pd.read_csv(data_dir / "wheaton_1977.csv")
    return MLFit(pathmc.model(WHEATON, data=df))


class TestHolzingerSwineford:
    def test_converged(self, holzinger):
        assert holzinger.result.success, holzinger.result.message

    def test_chi_square(self, holzinger):
        assert abs(holzinger.chi_square() - 85.306) < 2e-3

    @pytest.mark.parametrize(
        ("indicator", "factor", "reference"),
        [
            ("x2", "visual", 0.554),
            ("x3", "visual", 0.729),
            ("x5", "textual", 1.113),
            ("x6", "textual", 0.926),
            ("x8", "speed", 1.180),
            ("x9", "speed", 1.082),
        ],
    )
    def test_loadings(self, holzinger, indicator, factor, reference):
        _close(holzinger.beta(indicator, factor), reference)

    @pytest.mark.parametrize(
        ("a", "b", "reference"),
        [
            ("visual", "visual", 0.809),
            ("textual", "textual", 0.979),
            ("speed", "speed", 0.384),
            ("visual", "textual", 0.408),
            ("visual", "speed", 0.262),
            ("textual", "speed", 0.173),
        ],
    )
    def test_factor_covariances(self, holzinger, a, b, reference):
        _close(holzinger.factor_cov("speed_textual_visual", a, b), reference)

    @pytest.mark.parametrize(
        ("indicator", "reference"),
        [
            ("x1", 0.549),
            ("x2", 1.134),
            ("x3", 0.844),
            ("x4", 0.371),
            ("x5", 0.446),
            ("x6", 0.356),
            ("x7", 0.799),
            ("x8", 0.488),
            ("x9", 0.566),
        ],
    )
    def test_residual_variances(self, holzinger, indicator, reference):
        _close(holzinger.residual_cov(indicator, indicator), reference)

    def test_fit_measures(self, holzinger):
        measures = holzinger.fit_measures()
        assert abs(float(measures.chi2[0, 0]) - 85.306) < 2e-3
        assert measures.df == 24
        assert measures.n_free == 21 + 9
        assert abs(float(measures.srmr[0, 0]) - 0.065) <= 5e-4 + 1e-9
        _assert_residual_measures(measures, srmr=0.06521, crmr=0.07290)


class TestPoliticalDemocracy:
    def test_converged(self, political_democracy):
        assert political_democracy.result.success, political_democracy.result.message

    def test_chi_square(self, political_democracy):
        assert abs(political_democracy.chi_square() - 38.125) < 2e-3

    @pytest.mark.parametrize(
        ("lhs", "rhs", "reference"),
        [
            ("x2", "ind60", 2.180),
            ("x3", "ind60", 1.819),
            ("y2", "dem60", 1.257),
            ("y3", "dem60", 1.058),
            ("y4", "dem60", 1.265),
            ("y6", "dem65", 1.186),
            ("y7", "dem65", 1.280),
            ("y8", "dem65", 1.266),
            ("dem60", "ind60", 1.483),
            ("dem65", "ind60", 0.572),
            ("dem65", "dem60", 0.837),
        ],
    )
    def test_loadings_and_paths(self, political_democracy, lhs, rhs, reference):
        _close(political_democracy.beta(lhs, rhs), reference)

    @pytest.mark.parametrize(
        ("a", "b", "reference"),
        [
            ("y1", "y5", 0.624),
            ("y2", "y4", 1.313),
            ("y2", "y6", 2.153),
            ("y3", "y7", 0.795),
            ("y4", "y8", 0.348),
            ("y6", "y8", 1.356),
            ("x1", "x1", 0.082),
            ("x2", "x2", 0.120),
            ("x3", "x3", 0.467),
            ("y1", "y1", 1.891),
            ("y2", "y2", 7.373),
            ("y3", "y3", 5.067),
            ("y4", "y4", 3.148),
            ("y5", "y5", 2.351),
            ("y6", "y6", 4.954),
            ("y7", "y7", 3.431),
            ("y8", "y8", 3.254),
        ],
    )
    def test_residual_covariances(self, political_democracy, a, b, reference):
        _close(political_democracy.residual_cov(a, b), reference)

    @pytest.mark.parametrize(
        ("factor", "reference"),
        [("ind60", 0.448), ("dem60", 3.956), ("dem65", 0.172)],
    )
    def test_factor_variances(self, political_democracy, factor, reference):
        sd = float(political_democracy.values[f"sigma_{factor}"])
        _close(sd**2, reference)

    def test_fit_measures(self, political_democracy):
        measures = political_democracy.fit_measures()
        assert abs(float(measures.chi2[0, 0]) - 38.125) < 2e-3
        assert measures.df == 35
        assert measures.n_free == 31 + 11
        _assert_residual_measures(measures, srmr=0.04442, crmr=0.04878)

    @pytest.mark.parametrize(
        ("lhs", "op", "rhs", "reference"),
        [
            ("ind60", "=~", "x1", 0.920),
            ("ind60", "=~", "x2", 0.973),
            ("ind60", "=~", "x3", 0.872),
            ("dem60", "=~", "y1", 0.850),
            ("dem60", "=~", "y2", 0.717),
            ("dem60", "=~", "y3", 0.722),
            ("dem60", "=~", "y4", 0.846),
            ("dem65", "=~", "y5", 0.808),
            ("dem65", "=~", "y6", 0.746),
            ("dem65", "=~", "y7", 0.824),
            ("dem65", "=~", "y8", 0.828),
            ("dem60", "~", "ind60", 0.447),
            ("dem65", "~", "ind60", 0.182),
            ("dem65", "~", "dem60", 0.885),
            ("y1", "~~", "y5", 0.296),
            ("y2", "~~", "y4", 0.273),
            ("y2", "~~", "y6", 0.356),
            ("y3", "~~", "y7", 0.191),
            ("y4", "~~", "y8", 0.109),
            ("y6", "~~", "y8", 0.338),
            ("x1", "~~", "x1", 0.154),
            ("x2", "~~", "x2", 0.053),
            ("x3", "~~", "x3", 0.239),
            ("y1", "~~", "y1", 0.277),
            ("y2", "~~", "y2", 0.486),
            ("y3", "~~", "y3", 0.478),
            ("y4", "~~", "y4", 0.285),
            ("y5", "~~", "y5", 0.347),
            ("y6", "~~", "y6", 0.443),
            ("y7", "~~", "y7", 0.322),
            ("y8", "~~", "y8", 0.315),
            ("ind60", "~~", "ind60", 1.000),
            ("dem60", "~~", "dem60", 0.800),
            ("dem65", "~~", "dem65", 0.039),
        ],
    )
    def test_std_all(self, political_democracy, lhs, op, rhs, reference):
        _close(political_democracy.table().loc[(lhs, op, rhs), "std_all"], reference)


class TestWheaton:
    def test_converged(self, wheaton):
        assert wheaton.result.success, wheaton.result.message

    def test_chi_square(self, wheaton):
        assert abs(wheaton.chi_square() - 4.735) < 2e-3

    @pytest.mark.parametrize(
        ("lhs", "rhs", "reference"),
        [
            ("sei", "ses", 5.219),
            ("powerless67", "alien67", 0.979),
            ("powerless71", "alien71", 0.922),
            ("alien71", "alien67", 0.607),
            ("alien71", "ses", -0.227),
            ("alien67", "ses", -0.575),
        ],
    )
    def test_loadings_and_paths(self, wheaton, lhs, rhs, reference):
        _close(wheaton.beta(lhs, rhs), reference)

    @pytest.mark.parametrize(
        ("a", "b", "reference"),
        [
            ("anomia67", "anomia71", 1.623),
            ("powerless67", "powerless71", 0.339),
            ("education", "education", 2.801),
            ("sei", "sei", 264.597),
            ("anomia67", "anomia67", 4.731),
            ("powerless67", "powerless67", 2.563),
            ("anomia71", "anomia71", 4.399),
            ("powerless71", "powerless71", 3.070),
        ],
    )
    def test_residual_covariances(self, wheaton, a, b, reference):
        _close(wheaton.residual_cov(a, b), reference)

    @pytest.mark.parametrize(
        ("factor", "reference"),
        [("ses", 6.798), ("alien67", 4.841), ("alien71", 4.083)],
    )
    def test_factor_variances(self, wheaton, factor, reference):
        _close(float(wheaton.values[f"sigma_{factor}"]) ** 2, reference)

    def test_fit_measures(self, wheaton):
        measures = wheaton.fit_measures()
        assert abs(float(measures.chi2[0, 0]) - 4.735) < 2e-3
        assert measures.df == 4
        assert measures.n_free == 17 + 6
        _assert_residual_measures(measures, srmr=0.00745, crmr=0.00881)

    @pytest.mark.parametrize(
        ("lhs", "op", "rhs", "reference"),
        [
            ("ses", "=~", "education", 0.842),
            ("ses", "=~", "sei", 0.642),
            ("alien67", "=~", "anomia67", 0.774),
            ("alien67", "=~", "powerless67", 0.852),
            ("alien71", "=~", "anomia71", 0.805),
            ("alien71", "=~", "powerless71", 0.832),
            ("alien71", "~", "alien67", 0.567),
            ("alien71", "~", "ses", -0.207),
            ("alien67", "~", "ses", -0.563),
            ("anomia67", "~~", "anomia71", 0.356),
            ("powerless67", "~~", "powerless71", 0.121),
            ("education", "~~", "education", 0.292),
            ("sei", "~~", "sei", 0.588),
            ("anomia67", "~~", "anomia67", 0.400),
            ("powerless67", "~~", "powerless67", 0.274),
            ("anomia71", "~~", "anomia71", 0.351),
            ("powerless71", "~~", "powerless71", 0.308),
            ("ses", "~~", "ses", 1.000),
            ("alien67", "~~", "alien67", 0.683),
            ("alien71", "~~", "alien71", 0.503),
        ],
    )
    def test_std_all(self, wheaton, lhs, op, rhs, reference):
        _close(wheaton.table().loc[(lhs, op, rhs), "std_all"], reference)


def _exact_moment_frame(cov: np.ndarray, n: int, seed: int = 0) -> pd.DataFrame:
    """Rows whose ML (``ddof=0``) sample covariance is exactly *cov*."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, len(cov)))
    z -= z.mean(axis=0)
    z = z @ np.linalg.inv(np.linalg.cholesky(z.T @ z / n)).T
    y = z @ np.linalg.cholesky(cov).T
    return pd.DataFrame(y + 1.0, columns=[f"x{i}" for i in range(1, len(cov) + 1)])


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize(
    ("statement", "loadings", "free"),
    [
        # x1 is the marker and x2's 0.5 is a constraint; x3 loads freely.
        ("F =~ x1 + 0.5*x2 + x3", [1.0, 0.5, 0.8], "x3"),
        # x1's 0.5 is the marker; x2 loads freely.
        ("F =~ 0.5*x1 + x2 + x3", [0.5, 0.8, 0.7], "x2"),
    ],
)
def test_fixed_loadings_allow_either_sign_on_a_free_one(
    statement, loadings, free, sign
):
    # The data reproduce a covariance with factor SD 0.8 exactly, so the ML
    # fit must recover the free loading's sign and the factor SD.
    lam = np.array(loadings)
    lam[int(free[1:]) - 1] *= sign
    cov = 0.64 * np.outer(lam, lam) + np.diag([0.6, 0.5, 0.4])
    fit = MLFit(pathmc.model(statement, data=_exact_moment_frame(cov, n=400)))
    assert fit.chi_square() < 1e-6
    assert fit.beta(free, "F") == pytest.approx(lam[int(free[1:]) - 1], abs=1e-4)
    assert float(fit.values["sigma_F"]) == pytest.approx(0.8, abs=1e-4)
