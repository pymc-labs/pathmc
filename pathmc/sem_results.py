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
"""Posterior summaries of a measurement model (``=~``), computed in NumPy.

Every quantity here is built from the reported parameters in a posterior
(``beta_*``, ``sigma_*``, ``lambda_marker_*``, ``chol_*_corr``,
``rescov_load_*``), which both formulations record under the same names. The
reticular action model (RAM) matrices of :mod:`pathmc.sem` are rebuilt per
draw on the reported scale:

- ``A`` holds loadings and structural paths among the stacked variables,
- ``gamma`` the effects of the exogenous observed covariates,
- ``S`` the factor (co)variances, disturbances and residual (co)variances,
- ``intercepts`` the equation intercepts.

The covariates are held at their sample moments (lavaan's ``fixed.x``), so
the implied joint moments of the observed variables and the covariates are
comparable with the sample moments as lavaan compares them.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import arviz as az
import narwhals.stable.v1 as nw
import numpy as np
import pandas as pd
import xarray as xr

from pathmc.graph import GraphInfo
from pathmc.idata import DEFAULT_HDI_PROB
from pathmc.measurement import factor_anchors, sign_anchors
from pathmc.parse import Spec
from pathmc.sem import ram_layout

__all__ = ["FitMeasures"]

SECTIONS: tuple[str, ...] = (
    "Latent variables",
    "Regressions",
    "Covariances",
    "Variances",
    "Intercepts",
    "Defined parameters",
)

TABLE_COLUMNS: tuple[str, ...] = (
    "section",
    "lhs",
    "op",
    "rhs",
    "label",
    "fixed",
    "residual",
    "mean",
    "sd",
    "hdi_low",
    "hdi_high",
    "std_all",
    "r_hat",
    "ess_bulk",
)


@dataclass(frozen=True)
class SEMMatrices:
    """Reported-scale RAM matrices of a measurement model, one per draw.

    Every array has leading ``(chain, draw)`` axes.

    Attributes
    ----------
    variables : tuple[str, ...]
        Endogenous variables and exogenous factors, in topological order.
    observed : tuple[str, ...]
        The members of ``variables`` with data.
    covariates : tuple[str, ...]
        Exogenous observed variables, held at their sample moments.
    A : np.ndarray, shape (chain, draw, m, m)
        ``A[i, j]`` is the effect of ``variables[j]`` on ``variables[i]``.
    S : np.ndarray, shape (chain, draw, m, m)
        Covariance of the disturbances of ``variables``.
    intercepts : np.ndarray, shape (chain, draw, m)
        Equation intercepts (0 for factors).
    gamma : np.ndarray, shape (chain, draw, m, k)
        Effects of the covariates.
    covariate_mean : np.ndarray, shape (k,)
        Sample means of the covariates.
    covariate_cov : np.ndarray, shape (k, k)
        Sample covariance of the covariates (``N`` divisor, as lavaan's ML).
    """

    variables: tuple[str, ...]
    observed: tuple[str, ...]
    covariates: tuple[str, ...]
    A: np.ndarray
    S: np.ndarray
    intercepts: np.ndarray
    gamma: np.ndarray
    covariate_mean: np.ndarray
    covariate_cov: np.ndarray
    _index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", {v: i for i, v in enumerate(self.variables)})

    def index(self, var: str) -> int:
        """Position of *var* among :attr:`variables`."""
        return self._index[var]

    def total(self) -> np.ndarray:
        """``(I - A)^-1``: total effects among the variables, plus the identity."""
        m = len(self.variables)
        return np.linalg.inv(np.eye(m) - self.A)

    def variable_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Implied mean and covariance of :attr:`variables`.

        The mean is taken at the covariate means.
        """
        total = self.total()
        total_t = np.swapaxes(total, -1, -2)
        cov = total @ self.S @ total_t
        mean = self.intercepts + self.gamma @ self.covariate_mean
        if self.covariates:
            reach = total @ self.gamma
            cov = cov + reach @ self.covariate_cov @ np.swapaxes(reach, -1, -2)
        return (total @ mean[..., None])[..., 0], cov

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Observed variables followed by the covariates."""
        return self.observed + self.covariates

    def joint_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Implied mean and covariance of :attr:`joint_names`.

        The covariate block equals the sample moments, so it fits exactly.
        """
        mean_v, cov_v = self.variable_moments()
        obs = np.asarray([self.index(v) for v in self.observed], dtype=int)
        mean = mean_v[..., obs]
        cov = cov_v[..., obs[:, None], obs[None, :]]
        if not self.covariates:
            return mean, cov
        shape = mean.shape[:-1]
        reach = (self.total() @ self.gamma)[..., obs, :]
        cross = reach @ self.covariate_cov
        k = len(self.covariates)
        x_cov = np.broadcast_to(self.covariate_cov, (*shape, k, k))
        top = np.concatenate([cov, cross], axis=-1)
        bottom = np.concatenate([np.swapaxes(cross, -1, -2), x_cov], axis=-1)
        x_mean = np.broadcast_to(self.covariate_mean, (*shape, k))
        return (
            np.concatenate([mean, x_mean], axis=-1),
            np.concatenate([top, bottom], axis=-2),
        )

    def total_sd(self) -> dict[str, np.ndarray]:
        """Implied total SD of every variable and covariate, per draw."""
        _, cov_v = self.variable_moments()
        sd = {v: np.sqrt(cov_v[..., i, i]) for i, v in enumerate(self.variables)}
        shape = cov_v.shape[:-2]
        for k, x in enumerate(self.covariates):
            sd[x] = np.broadcast_to(np.sqrt(self.covariate_cov[k, k]), shape)
        return sd


def check_linear_gaussian(
    spec: Spec, graph_info: GraphInfo, families: dict[str, str], method: str
) -> None:
    """Raise if *method* cannot summarise the model through RAM matrices."""
    hint = (
        f"{method}() summarises linear Gaussian measurement models. Use "
        "summary() for the raw posterior, or do() for interventional queries."
    )
    for reg in spec.regressions:
        for term in reg.terms:
            nonlinear = (
                term.transform is not None
                or term.interaction_of is not None
                or term.basis is not None
                or term.categorical is not None
                or term.lag_of is not None
            )
            if nonlinear:
                raise NotImplementedError(
                    f"The '{reg.lhs}' equation has the nonlinear term "
                    f"'{term.variable}'. {hint}"
                )
    for var in ram_layout(graph_info).variables:
        family = families.get(var, "gaussian")
        if family not in ("gaussian", "latent_normal"):
            raise NotImplementedError(f"'{var}' has family '{family}'. {hint}")


def _draws(posterior: xr.Dataset, name: str) -> np.ndarray:
    if name not in posterior:
        raise KeyError(
            f"The posterior has no '{name}'. Refit the model with this version "
            "of pathmc so it records every reported parameter."
        )
    return np.asarray(posterior[name].to_numpy(), dtype=float)


def _beta_draws(posterior: xr.Dataset, lhs: str, coordinate: str) -> np.ndarray:
    beta = posterior[f"beta_{lhs}"]
    return np.asarray(
        beta.sel({f"{lhs}_predictors": coordinate}).to_numpy(), dtype=float
    )


def _sample_shape(posterior: xr.Dataset) -> tuple[int, int]:
    return (int(posterior.sizes["chain"]), int(posterior.sizes["draw"]))


def term_values(
    spec: Spec, posterior: xr.Dataset
) -> dict[tuple[str, str], tuple[np.ndarray, bool, str | None]]:
    """Reported value of every linear term, keyed by ``(lhs, variable)``.

    Returns
    -------
    dict
        ``(lhs, variable)`` to ``(draws of shape (chain, draw), fixed,
        label)``. Intercepts use the variable ``"1"``.
    """
    from pathmc.effects import coefficient_draws, coefficient_source

    anchors = sign_anchors(spec)
    values: dict[tuple[str, str], tuple[np.ndarray, bool, str | None]] = {}
    for reg in spec.regressions:
        beta_name = f"beta_{reg.lhs}"
        coords = (
            set(posterior[beta_name].coords[f"{reg.lhs}_predictors"].to_numpy())
            if beta_name in posterior
            else set()
        )
        if "Intercept" in coords:
            values[(reg.lhs, "1")] = (
                _beta_draws(posterior, reg.lhs, "Intercept"),
                False,
                None,
            )
        for term in reg.terms:
            source = coefficient_source(reg, term, anchors)
            draws = np.asarray(coefficient_draws(posterior, source), dtype=float)
            fixed = source.kind == "fixed"
            values[(reg.lhs, term.variable)] = (draws, fixed, term.label)
    return values


def _sd(posterior: xr.Dataset, var: str, unit: set[str], shape: tuple[int, int]):
    if var in unit:
        return np.ones(shape)
    return _draws(posterior, f"sigma_{var}")


def sem_matrices(
    spec: Spec,
    graph_info: GraphInfo,
    posterior: xr.Dataset,
    data: nw.DataFrame,
    families: dict[str, str],
) -> SEMMatrices:
    """Build the reported-scale RAM matrices from a posterior.

    Parameters
    ----------
    spec : Spec
        Expanded specification (``=~`` rewritten as regressions).
    graph_info : GraphInfo
        Graph of the expanded specification.
    posterior : xr.Dataset
        Posterior (or prior) draws with ``chain`` and ``draw`` dimensions.
    data : nw.DataFrame
        The data the model was fitted to; it supplies the covariate moments.
    families : dict[str, str]
        Per-variable families.

    Returns
    -------
    SEMMatrices
    """
    layout = ram_layout(graph_info)
    shape = _sample_shape(posterior)
    variables = layout.variables
    index = {v: i for i, v in enumerate(variables)}
    cov_index = {v: k for k, v in enumerate(layout.covariates)}
    m, k = len(variables), len(layout.covariates)
    unit = {f for f, a in factor_anchors(spec).items() if a.fixed is None}

    A = np.zeros((*shape, m, m))
    gamma = np.zeros((*shape, m, k))
    intercepts = np.zeros((*shape, m))
    for (lhs, var), (draws, _, _) in term_values(spec, posterior).items():
        i = index[lhs]
        if var == "1":
            intercepts[..., i] = draws
        elif var in index:
            A[..., i, index[var]] = draws
        else:
            gamma[..., i, cov_index[var]] = draws

    S = np.zeros((*shape, m, m))
    covered: set[str] = set()
    for block in graph_info.factor_cov_blocks:
        members = sorted(block)
        corr = _draws(posterior, f"chol_{'_'.join(members)}_corr")
        sd = np.stack([_sd(posterior, f, unit, shape) for f in members], axis=-1)
        idx = np.asarray([index[f] for f in members])
        S[..., idx[:, None], idx[None, :]] = corr * sd[..., :, None] * sd[..., None, :]
        covered.update(members)
    for block in graph_info.residual_blocks:
        members = sorted(block)
        name = f"chol_{'_'.join(members)}"
        corr = _draws(posterior, f"{name}_corr")
        sd = _draws(posterior, f"{name}_stds")
        idx = np.asarray([index[v] for v in members])
        S[..., idx[:, None], idx[None, :]] = corr * sd[..., :, None] * sd[..., None, :]
        covered.update(members)
    if graph_info.residual_pairs:
        pair_vars = sorted({v for pair in graph_info.residual_pairs for v in pair})
        for var in pair_vars:
            S[..., index[var], index[var]] = _sd(posterior, var, unit, shape) ** 2
        load_a = _draws(posterior, "rescov_load_a")
        load_b = _draws(posterior, "rescov_load_b")
        for p, (a, b) in enumerate(graph_info.residual_pairs):
            i, j = index[a], index[b]
            S[..., i, i] += load_a[..., p] ** 2
            S[..., j, j] += load_b[..., p] ** 2
            S[..., i, j] = S[..., j, i] = load_a[..., p] * load_b[..., p]
        covered.update(pair_vars)
    for var in variables:
        if var in covered:
            continue
        if var in graph_info.latent and var not in graph_info.latent_factors:
            if families.get(var, "gaussian") != "latent_normal":
                continue
        S[..., index[var], index[var]] = _sd(posterior, var, unit, shape) ** 2

    if k:
        x = np.column_stack([
            np.asarray(data[v].to_numpy(), dtype=float) for v in layout.covariates
        ])
        x_mean = x.mean(axis=0)
        x_cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=0))
    else:
        x_mean, x_cov = np.zeros(0), np.zeros((0, 0))
    return SEMMatrices(
        variables=variables,
        observed=layout.observed,
        covariates=layout.covariates,
        A=A,
        S=S,
        intercepts=intercepts,
        gamma=gamma,
        covariate_mean=x_mean,
        covariate_cov=x_cov,
    )


def free_parameters(
    spec: Spec,
    graph_info: GraphInfo,
    families: Mapping[str, str] | None = None,
) -> list[tuple[str, str, str]]:
    """Every free reported parameter, as lavaan's ``(lhs, op, rhs)``.

    This is the one description of the model's free parameters: the fit
    measures, the report header and the t-rule all count it, and its
    entries are the non-fixed rows of :meth:`PathModel.parameter_table`.
    The shared-cause parameterisation spends two loadings on each ``~~``
    pair but identifies one covariance, and the raw anchors and LKJ scales
    are reparameterisations, so it lists the reported parameters:

    - ``"~1"``: free intercepts;
    - ``"=~"`` and ``"~"``: free loadings and paths (a unit-variance
      factor's sign-anchor loading included);
    - ``"~~"`` on one variable: residual and disturbance variances, a
      ``latent_normal`` mediator's included, unit-variance factors' not;
    - ``"~~"`` on two: factor and residual covariances.
    """
    from pathmc.compile import get_free_predictor_columns, predictor_coordinate

    anchors = sign_anchors(spec)
    unit = {f for f, a in factor_anchors(spec).items() if a.fixed is None}
    indicators = {
        m.factor: {t.variable for t in m.indicators} for m in spec.measurements
    }
    families = families or {}
    layout = ram_layout(graph_info)
    params: list[tuple[str, str, str]] = []
    for reg in spec.regressions:
        anchored = anchors.get(reg.lhs, set())
        columns = list(get_free_predictor_columns(reg, exclude_variables=anchored))
        by_column = {predictor_coordinate(reg, t): t.variable for t in reg.terms}
        for column in [*columns, *sorted(anchored)]:
            if column == "Intercept":
                params.append((reg.lhs, "~1", ""))
                continue
            variable = by_column.get(column, column)
            if reg.lhs in indicators.get(variable, ()):
                params.append((variable, "=~", reg.lhs))
            else:
                params.append((reg.lhs, "~", variable))
    for var in layout.variables:
        if var in unit:
            continue
        stochastic = families.get(var, "gaussian") == "latent_normal"
        if var in graph_info.latent and var not in graph_info.latent_factors:
            if not stochastic:
                continue
        params.append((var, "~~", var))
    for block in [*graph_info.factor_cov_blocks, *graph_info.residual_blocks]:
        members = sorted(block)
        params.extend(
            (a, "~~", b) for i, a in enumerate(members) for b in members[i + 1 :]
        )
    params.extend((a, "~~", b) for a, b in graph_info.residual_pairs)
    return params


def free_parameter_count(
    spec: Spec,
    graph_info: GraphInfo,
    families: Mapping[str, str] | None = None,
) -> int:
    """Number of free parameters, as lavaan counts them with means.

    The length of :func:`free_parameters`.
    """
    return len(free_parameters(spec, graph_info, families))


def moment_count(graph_info: GraphInfo) -> int:
    """Number of sample moments the model accounts for (lavaan's ``p*``).

    Means, variances and covariances of the observed variables, plus their
    covariances with the covariates; the covariates' own moments are fixed
    at their sample values and do not count (``fixed.x``).
    """
    layout = ram_layout(graph_info)
    p, k = len(layout.observed), len(layout.covariates)
    return p * (p + 3) // 2 + p * k


@dataclass(frozen=True)
class _Row:
    section: str
    lhs: str
    op: str
    rhs: str
    label: str | None
    fixed: bool
    residual: bool
    draws: np.ndarray
    std_all: np.ndarray | None


def parameter_rows(
    spec: Spec,
    graph_info: GraphInfo,
    posterior: xr.Dataset,
    matrices: SEMMatrices,
) -> list[_Row]:
    """One row per reported parameter, in lavaan's section order."""
    values = term_values(spec, posterior)
    sd = matrices.total_sd()
    S = matrices.S
    idx = matrices.index
    endogenous = set(graph_info.endogenous)
    loadings = {
        (term.variable, m.factor) for m in spec.measurements for term in m.indicators
    }
    unit = {f for f, a in factor_anchors(spec).items() if a.fixed is None}
    rows: list[_Row] = []

    for m in spec.measurements:
        for term in m.indicators:
            draws, fixed, label = values[(term.variable, m.factor)]
            std = draws * sd[m.factor] / sd[term.variable]
            rows.append(
                _Row(
                    "Latent variables",
                    m.factor,
                    "=~",
                    term.variable,
                    label,
                    fixed,
                    False,
                    draws,
                    std,
                )
            )
    for reg in spec.regressions:
        for term in reg.terms:
            if (reg.lhs, term.variable) in loadings:
                continue
            draws, fixed, label = values[(reg.lhs, term.variable)]
            std = draws * sd[term.variable] / sd[reg.lhs]
            rows.append(
                _Row(
                    "Regressions",
                    reg.lhs,
                    "~",
                    term.variable,
                    label,
                    fixed,
                    False,
                    draws,
                    std,
                )
            )

    def _cov_row(a: str, b: str) -> _Row:
        i, j = idx(a), idx(b)
        cov = S[..., i, j]
        std = cov / np.sqrt(S[..., i, i] * S[..., j, j])
        residual = a in endogenous
        return _Row("Covariances", a, "~~", b, None, False, residual, cov, std)

    spec_order = {m.factor: i for i, m in enumerate(spec.measurements)}
    for block in graph_info.factor_cov_blocks:
        members = sorted(block, key=lambda f: (spec_order.get(f, len(spec_order)), f))
        for p, a in enumerate(members):
            rows.extend(_cov_row(a, b) for b in members[p + 1 :])
    for block in graph_info.residual_blocks:
        members = sorted(block)
        for p, a in enumerate(members):
            rows.extend(_cov_row(a, b) for b in members[p + 1 :])
    rows.extend(_cov_row(a, b) for a, b in graph_info.residual_pairs)

    observed = [v for v in matrices.variables if v in matrices.observed]
    latent = [v for v in matrices.variables if v not in matrices.observed]
    for var in [*observed, *latent]:
        i = idx(var)
        variance = S[..., i, i]
        if not np.any(variance):
            continue
        rows.append(
            _Row(
                "Variances",
                var,
                "~~",
                var,
                None,
                var in unit,
                var in endogenous,
                variance,
                variance / sd[var] ** 2,
            )
        )
    for var in matrices.observed:
        if (var, "1") in values:
            draws = values[(var, "1")][0]
            rows.append(
                _Row(
                    "Intercepts",
                    var,
                    "~1",
                    "",
                    None,
                    False,
                    var in endogenous,
                    draws,
                    draws / sd[var],
                )
            )
    if spec.defined_params:
        from pathmc.effects import evaluate_defined_params

        shape = matrices.A.shape[:2]
        labeled = {r.label: r.draws.reshape(-1) for r in rows if r.label is not None}
        defined = evaluate_defined_params(spec, labeled)
        for dp in spec.defined_params:
            draws = np.broadcast_to(
                np.asarray(defined[dp.name]), (shape[0] * shape[1],)
            )
            rows.append(
                _Row(
                    "Defined parameters",
                    dp.name,
                    ":=",
                    dp.expression,
                    None,
                    False,
                    False,
                    draws.reshape(shape),
                    None,
                )
            )
    return rows


def parameter_frame(
    rows: list[_Row], hdi_prob: float = DEFAULT_HDI_PROB
) -> pd.DataFrame:
    """Summarise parameter rows into a tidy frame with :data:`TABLE_COLUMNS`."""
    records = []
    for row in rows:
        draws = np.asarray(row.draws, dtype=float)
        flat = draws.reshape(-1)
        std = float(np.mean(row.std_all)) if row.std_all is not None else float("nan")
        if row.fixed:
            sd = low = high = r_hat = ess = float("nan")
        else:
            sd = float(np.std(flat))
            low, high = (float(v) for v in az.hdi(flat, prob=hdi_prob))
            da = xr.DataArray(draws, dims=("chain", "draw"))
            r_hat = float(az.rhat(da)) if draws.shape[0] > 1 else float("nan")
            ess = float(az.ess(da, method="bulk"))
        records.append({
            "section": row.section,
            "lhs": row.lhs,
            "op": row.op,
            "rhs": row.rhs,
            "label": row.label,
            "fixed": row.fixed,
            "residual": row.residual,
            "mean": float(np.mean(flat)),
            "sd": sd,
            "hdi_low": low,
            "hdi_high": high,
            "std_all": std,
            "r_hat": r_hat,
            "ess_bulk": ess,
        })
    return pd.DataFrame.from_records(records, columns=list(TABLE_COLUMNS))


def _sample_moments(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Means and ``N``-divisor covariance over the second-to-last axis."""
    mean = values.mean(axis=-2)
    centred = values - mean[..., None, :]
    cov = np.swapaxes(centred, -1, -2) @ centred / values.shape[-2]
    return mean, cov


def ml_discrepancy(
    sample_mean: np.ndarray,
    sample_cov: np.ndarray,
    mean: np.ndarray,
    cov: np.ndarray,
    n_obs: int,
) -> np.ndarray:
    """lavaan's ML test statistic ``N * F_ML`` against the saturated model.

    ``F_ML = log|Sigma| - log|S| + tr(S Sigma^-1) - q + (m - mu)' Sigma^-1
    (m - mu)``, which is twice the log-likelihood ratio per observation.
    """
    q = cov.shape[-1]
    _, logdet_model = np.linalg.slogdet(cov)
    _, logdet_sample = np.linalg.slogdet(sample_cov)
    inv = np.linalg.inv(cov)
    trace = np.einsum("...ij,...ji->...", sample_cov, inv)
    diff = sample_mean - mean
    quad = np.einsum("...i,...ij,...j->...", diff, inv, diff)
    return n_obs * (logdet_model - logdet_sample + trace - q + quad)


def srmr(sample_cov: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Bentler's standardised root mean square residual of the covariances.

    Residuals are scaled by the sample SDs and averaged over the
    ``q (q + 1) / 2`` distinct elements, as lavaan's ``srmr`` without a
    mean structure.
    """
    sd = np.sqrt(np.diagonal(sample_cov, axis1=-2, axis2=-1))
    resid = (sample_cov - cov) / (sd[..., :, None] * sd[..., None, :])
    return _root_mean_square(resid, diagonal=True)


def _correlation(cov: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    return cov / (sd[..., :, None] * sd[..., None, :])


def _root_mean_square(resid: np.ndarray, *, diagonal: bool) -> np.ndarray:
    rows, cols = np.tril_indices(resid.shape[-1], k=0 if diagonal else -1)
    return np.sqrt(np.mean(resid[..., rows, cols] ** 2, axis=-1))


def crmr(sample_cov: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Correlation root mean square residual (lavaan's ``crmr``).

    Both matrices are converted to correlations, and the residuals are
    averaged over the ``q (q - 1) / 2`` off-diagonal elements, so the
    variances drop out of the comparison.
    """
    return _root_mean_square(
        _correlation(sample_cov) - _correlation(cov), diagonal=False
    )


@dataclass(frozen=True)
class FitMeasures:
    """Posterior fit measures of a measurement model.

    Each per-draw quantity has shape ``(chain, draw)``.

    Attributes
    ----------
    n_obs : int
        Number of rows.
    n_free : int
        Free parameters, counted as lavaan does with a mean structure.
    n_moments : int
        Sample moments the model accounts for (``p*``).
    df : int
        ``n_moments - n_free``, the degrees of freedom of the ML test.
    p_d : float
        Effective number of parameters used by the BRMSEA.
    chi2 : np.ndarray
        ML discrepancy of the observed data at each draw.
    chi2_rep : np.ndarray
        The same discrepancy for a dataset replicated from each draw.
    srmr : np.ndarray
        Standardised root mean square residual at each draw.
    crmr : np.ndarray
        Correlation root mean square residual at each draw.
    srmr_mean : float
        SRMR of the posterior-mean residuals: the residuals are averaged
        over draws before they are squared, so it does not grow with
        parameter uncertainty. At a single draw it equals ``srmr``.
    crmr_mean : float
        CRMR of the posterior-mean correlation residuals.
    brmsea : np.ndarray
        Bayesian RMSEA (Hoofs et al., 2018) at each draw.
    """

    n_obs: int
    n_free: int
    n_moments: int
    df: int
    p_d: float
    chi2: np.ndarray
    chi2_rep: np.ndarray
    srmr: np.ndarray
    crmr: np.ndarray
    srmr_mean: float
    crmr_mean: float
    brmsea: np.ndarray

    @property
    def ppp(self) -> float:
        """Posterior predictive p-value: share of draws with ``chi2_rep >= chi2``.

        Values near 0 say the observed data fit worse than data the model
        generates itself; values near 0.5 show no detectable misfit.
        """
        return float(np.mean(self.chi2_rep >= self.chi2))

    def summary(self, hdi_prob: float = DEFAULT_HDI_PROB) -> pd.DataFrame:
        """Posterior mean, SD and HDI of each per-draw measure.

        Parameters
        ----------
        hdi_prob : float, default 0.94
            Mass of the highest-density interval.

        Returns
        -------
        pd.DataFrame
            Index ``chi2``, ``chi2_rep``, ``srmr``, ``crmr``, ``brmsea``; columns
            ``mean``, ``sd``, ``hdi_low``, ``hdi_high``.
        """
        records = {}
        for name in ("chi2", "chi2_rep", "srmr", "crmr", "brmsea"):
            flat = np.asarray(getattr(self, name), dtype=float).reshape(-1)
            low, high = (float(v) for v in az.hdi(flat, prob=hdi_prob))
            records[name] = {
                "mean": float(np.mean(flat)),
                "sd": float(np.std(flat)),
                "hdi_low": low,
                "hdi_high": high,
            }
        return pd.DataFrame.from_dict(records, orient="index")

    def __repr__(self) -> str:
        return (
            f"FitMeasures(n_obs={self.n_obs}, df={self.df}, "
            f"chi2={float(np.mean(self.chi2)):.3f}, ppp={self.ppp:.3f}, "
            f"srmr_mean={self.srmr_mean:.3f}, crmr_mean={self.crmr_mean:.3f}, "
            f"brmsea={float(np.mean(self.brmsea)):.3f})"
        )


def _joint_data(matrices: SEMMatrices, data: nw.DataFrame) -> np.ndarray:
    values = np.column_stack([
        np.asarray(data[v].to_numpy(), dtype=float) for v in matrices.joint_names
    ])
    if np.isnan(values).any():
        raise NotImplementedError(
            "The data have missing values in the observed variables, but the "
            "fit measures compare complete-data sample moments. Drop the "
            "incomplete rows and refit."
        )
    return values


def fit_measures(
    spec: Spec,
    graph_info: GraphInfo,
    matrices: SEMMatrices,
    data: nw.DataFrame,
    *,
    families: Mapping[str, str] | None = None,
    p_d: float | None = None,
    random_seed: int | np.random.Generator | None = None,
    chunk: int = 256,
) -> FitMeasures:
    """Compute :class:`FitMeasures` from reported-scale RAM matrices.

    Parameters
    ----------
    spec : Spec
        Expanded specification.
    graph_info : GraphInfo
        Graph of the expanded specification.
    matrices : SEMMatrices
        Reported-scale matrices of each draw.
    data : nw.DataFrame
        The fitted data.
    families : Mapping[str, str], optional
        Merged families of the model; a ``latent_normal`` latent adds its
        disturbance variance to the free-parameter count.
    p_d : float, optional
        Effective number of parameters for the BRMSEA. Defaults to the
        free-parameter count.
    random_seed : int or Generator, optional
        Seed for the replicated datasets behind ``chi2_rep``.
    chunk : int, default 256
        Draws replicated at once, to bound memory.
    """
    rng = np.random.default_rng(random_seed)
    values = _joint_data(matrices, data)
    n_obs = values.shape[0]
    sample_mean, sample_cov = _sample_moments(values)
    mean, cov = matrices.joint_moments()
    chi2 = ml_discrepancy(sample_mean, sample_cov, mean, cov, n_obs)
    fit_srmr = srmr(sample_cov, cov)
    fit_crmr = crmr(sample_cov, cov)
    draw_axes = tuple(range(cov.ndim - 2))
    srmr_mean = float(srmr(sample_cov, cov.mean(axis=draw_axes)))
    crmr_mean = float(
        _root_mean_square(
            _correlation(sample_cov) - _correlation(cov).mean(axis=draw_axes),
            diagonal=False,
        )
    )

    p = len(matrices.observed)
    x = values[:, p:]
    shape = mean.shape[:-1]
    n_draws = int(np.prod(shape))
    total = matrices.total()
    obs = np.asarray([matrices.index(v) for v in matrices.observed], dtype=int)
    cond_cov = (total @ matrices.S @ np.swapaxes(total, -1, -2))[
        ..., obs[:, None], obs[None, :]
    ].reshape((n_draws, p, p))
    row_c = (total @ matrices.intercepts[..., None])[..., obs, 0].reshape((n_draws, p))
    reach = (total @ matrices.gamma)[..., obs, :].reshape((n_draws, p, x.shape[1]))
    flat_mean = mean.reshape(-1, mean.shape[-1])
    flat_cov = cov.reshape(-1, *cov.shape[-2:])
    chi2_rep = np.empty(flat_mean.shape[0])
    for start in range(0, flat_mean.shape[0], chunk):
        stop = min(start + chunk, flat_mean.shape[0])
        chol = np.linalg.cholesky(cond_cov[start:stop])
        noise = rng.standard_normal((stop - start, n_obs, p))
        y_rep = (
            row_c[start:stop, None, :]
            + x @ np.swapaxes(reach[start:stop], -1, -2)
            + noise @ np.swapaxes(chol, -1, -2)
        )
        joint = np.concatenate(
            [y_rep, np.broadcast_to(x, (stop - start, *x.shape))], axis=-1
        )
        rep_mean, rep_cov = _sample_moments(joint)
        chi2_rep[start:stop] = ml_discrepancy(
            rep_mean, rep_cov, flat_mean[start:stop], flat_cov[start:stop], n_obs
        )

    n_free = free_parameter_count(spec, graph_info, families)
    n_moments = moment_count(graph_info)
    effective = float(n_free if p_d is None else p_d)
    spare = n_moments - effective
    with np.errstate(invalid="ignore", divide="ignore"):
        brmsea = np.where(
            spare > 0,
            np.sqrt(np.maximum(chi2 - n_moments, 0.0) / (spare * n_obs)),
            np.nan,
        )
    return FitMeasures(
        n_obs=n_obs,
        n_free=n_free,
        n_moments=n_moments,
        df=n_moments - n_free,
        p_d=effective,
        chi2=chi2,
        chi2_rep=chi2_rep.reshape(shape),
        srmr=fit_srmr,
        crmr=fit_crmr,
        srmr_mean=srmr_mean,
        crmr_mean=crmr_mean,
        brmsea=brmsea,
    )


def correlation_residuals(
    matrices: SEMMatrices, data: nw.DataFrame, posterior: xr.Dataset
) -> xr.DataArray:
    """Observed minus model-implied correlations of each draw.

    The convention of lavaan's ``lavResiduals(type = "cor.bollen")``: a
    positive entry means the model under-predicts that correlation.
    Covariates are included at their sample moments, so their residuals
    with each other are 0.
    """
    _, sample_cov = _sample_moments(_joint_data(matrices, data))
    _, cov = matrices.joint_moments()
    names = list(matrices.joint_names)
    return xr.DataArray(
        _correlation(sample_cov) - _correlation(cov),
        dims=("chain", "draw", "variable", "variable_"),
        coords={
            "chain": posterior.coords["chain"].to_numpy(),
            "draw": posterior.coords["draw"].to_numpy(),
            "variable": names,
            "variable_": names,
        },
    )


def factor_score_moments(
    matrices: SEMMatrices, data: nw.DataFrame, factors: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of the factors given each row's data, per draw.

    Returns
    -------
    tuple
        Means of shape ``(chain, draw, n, f)`` and the (row-independent)
        covariance of shape ``(chain, draw, f, f)``.
    """
    values = _joint_data(matrices, data)
    p = len(matrices.observed)
    y, x = values[:, :p], values[:, p:]
    total = matrices.total()
    cov_v = total @ matrices.S @ np.swapaxes(total, -1, -2)
    mean_v = (total @ matrices.intercepts[..., None])[..., 0][..., None, :] + (
        x @ np.swapaxes(total @ matrices.gamma, -1, -2)
    )
    obs = np.asarray([matrices.index(v) for v in matrices.observed], dtype=int)
    eta = np.asarray([matrices.index(f) for f in factors], dtype=int)
    c_yy = cov_v[..., obs[:, None], obs[None, :]]
    c_ey = cov_v[..., eta[:, None], obs[None, :]]
    c_ee = cov_v[..., eta[:, None], eta[None, :]]
    weights = np.swapaxes(np.linalg.solve(c_yy, np.swapaxes(c_ey, -1, -2)), -1, -2)
    resid = y - mean_v[..., obs]
    mean = mean_v[..., eta] + resid @ np.swapaxes(weights, -1, -2)
    cov = c_ee - weights @ np.swapaxes(c_ey, -1, -2)
    return mean, cov


def total_effects(matrices: SEMMatrices, posterior: xr.Dataset) -> xr.DataArray:
    """Total effect of every variable and covariate on every variable.

    Entry ``[outcome, cause]`` is ``(I - A)^-1 - I`` among the variables and
    ``(I - A)^-1 gamma`` for a covariate.
    """
    total = matrices.total()
    m = len(matrices.variables)
    among = total - np.eye(m)
    effects = np.concatenate([among, total @ matrices.gamma], axis=-1)
    return xr.DataArray(
        effects,
        dims=("chain", "draw", "outcome", "cause"),
        coords={
            "chain": posterior.coords["chain"].to_numpy(),
            "draw": posterior.coords["draw"].to_numpy(),
            "outcome": list(matrices.variables),
            "cause": [*matrices.variables, *matrices.covariates],
        },
    )


def implied_moment_dataset(matrices: SEMMatrices, posterior: xr.Dataset) -> xr.Dataset:
    """Implied mean and covariance of the observed variables and covariates."""
    mean, cov = matrices.joint_moments()
    names = list(matrices.joint_names)
    return xr.Dataset(
        {
            "mean": (("chain", "draw", "variable"), mean),
            "cov": (("chain", "draw", "variable", "variable_"), cov),
        },
        coords={
            "chain": posterior.coords["chain"].to_numpy(),
            "draw": posterior.coords["draw"].to_numpy(),
            "variable": names,
            "variable_": names,
        },
    )


RESIDUAL_KINDS = (
    "'mean' for the posterior-mean residuals or 'draws' for the residuals of every draw"
)
SCORE_KINDS = "'eap' for posterior mean scores or 'draws' for sampled scores"


def check_kind(kind: str, allowed: tuple[str, ...], meaning: str) -> None:
    """Raise for a ``kind=`` argument outside *allowed*, naming each choice."""
    if kind not in allowed:
        raise ValueError(f"Unknown kind '{kind}'. Use {meaning}.")


@dataclass(frozen=True)
class SEMFit:
    """A fitted measurement model's description with its posterior.

    The NumPy queries of ``PathModel`` (parameter table, fit measures,
    implied moments, residuals, total effects, factor scores) read the
    reported-scale matrices built once here.
    """

    spec: Spec
    graph_info: GraphInfo
    families: Mapping[str, str]
    data: nw.DataFrame
    posterior: xr.Dataset

    @classmethod
    def from_idata(
        cls,
        spec: Spec,
        graph_info: GraphInfo,
        families: Mapping[str, str],
        data: nw.DataFrame,
        idata: xr.DataTree,
    ) -> SEMFit:
        """Read the posterior group of *idata*."""
        from pathmc.idata import posterior

        return cls(spec, graph_info, families, data, posterior(idata))

    @functools.cached_property
    def matrices(self) -> SEMMatrices:
        """Reported-scale RAM matrices of every draw."""
        return sem_matrices(
            self.spec,
            self.graph_info,
            self.posterior,
            self.data,
            dict(self.families),
        )

    @functools.cached_property
    def rows(self) -> list[_Row]:
        """Every reported parameter, one row each."""
        return parameter_rows(self.spec, self.graph_info, self.posterior, self.matrices)

    def free_parameter_count(self) -> int:
        """Number of free reported parameters."""
        return free_parameter_count(self.spec, self.graph_info, self.families)

    def fit_measures(
        self,
        *,
        p_d: float | None = None,
        random_seed: int | np.random.Generator | None = None,
    ) -> FitMeasures:
        """Posterior fit measures; see :func:`fit_measures`."""
        return fit_measures(
            self.spec,
            self.graph_info,
            self.matrices,
            self.data,
            families=self.families,
            p_d=p_d,
            random_seed=random_seed,
        )

    def implied_moments(self) -> xr.Dataset:
        """Implied mean and covariance of the observed variables."""
        return implied_moment_dataset(self.matrices, self.posterior)

    def residual_correlations(self, kind: str) -> pd.DataFrame | xr.DataArray:
        """Observed minus implied correlations, averaged or per draw."""
        resid = correlation_residuals(self.matrices, self.data, self.posterior)
        if kind == "draws":
            return resid
        names = [str(v) for v in resid["variable"].to_numpy()]
        return pd.DataFrame(
            resid.mean(("chain", "draw")).to_numpy(), index=names, columns=names
        )

    def total_effects(self) -> xr.DataArray:
        """Total effect of every variable and covariate on every variable."""
        return total_effects(self.matrices, self.posterior)

    def factor_scores(
        self, kind: str, random_seed: int | np.random.Generator | None
    ) -> pd.DataFrame | xr.DataArray:
        """Posterior mean scores, or one sampled score per draw."""
        factors = [
            v for v in self.matrices.variables if v in self.graph_info.latent_factors
        ]
        mean, cov = factor_score_moments(self.matrices, self.data, factors)
        if kind == "eap":
            return pd.DataFrame(mean.mean(axis=(0, 1)), columns=factors)
        rng = np.random.default_rng(random_seed)
        chol = np.linalg.cholesky(cov)
        noise = rng.standard_normal(mean.shape)
        scores = mean + noise @ np.swapaxes(chol, -1, -2)
        return xr.DataArray(
            scores,
            dims=("chain", "draw", "obs", "factor"),
            coords={
                "chain": self.posterior.coords["chain"].to_numpy(),
                "draw": self.posterior.coords["draw"].to_numpy(),
                "obs": np.arange(scores.shape[2]),
                "factor": factors,
            },
        )

    def lisrel_matrices(self) -> xr.Dataset:
        """Reported-scale LISREL blocks of the RAM matrices, per draw.

        ``sem_A`` and ``sem_S`` are the full RAM matrices over
        :attr:`SEMMatrices.variables`; the LISREL names are their blocks
        between the latent and the observed variables.
        """
        mats = self.matrices
        latent = [v for v in mats.variables if v not in mats.observed]
        observed = list(mats.observed)
        lat = np.asarray([mats.index(v) for v in latent], dtype=int)
        obs = np.asarray([mats.index(v) for v in observed], dtype=int)
        chain_draw = ("chain", "draw")
        coords: dict[str, Any] = {
            "chain": self.posterior.coords["chain"].to_numpy(),
            "draw": self.posterior.coords["draw"].to_numpy(),
            "sem_variable": list(mats.variables),
            "sem_variable_": list(mats.variables),
            "sem_latent": latent,
            "sem_latent_": latent,
            "sem_observed": observed,
            "sem_observed_": observed,
        }
        data = {
            "sem_A": ((*chain_draw, "sem_variable", "sem_variable_"), mats.A),
            "sem_S": ((*chain_draw, "sem_variable", "sem_variable_"), mats.S),
            "sem_Lambda": (
                (*chain_draw, "sem_observed", "sem_latent"),
                mats.A[..., obs[:, None], lat[None, :]],
            ),
            "sem_B": (
                (*chain_draw, "sem_latent", "sem_latent_"),
                mats.A[..., lat[:, None], lat[None, :]],
            ),
            "sem_Psi": (
                (*chain_draw, "sem_latent", "sem_latent_"),
                mats.S[..., lat[:, None], lat[None, :]],
            ),
            "sem_Theta": (
                (*chain_draw, "sem_observed", "sem_observed_"),
                mats.S[..., obs[:, None], obs[None, :]],
            ),
            "sem_nu": ((*chain_draw, "sem_observed"), mats.intercepts[..., obs]),
        }
        if mats.covariates:
            coords["sem_covariate"] = list(mats.covariates)
            data["sem_Gamma"] = (
                (*chain_draw, "sem_variable", "sem_covariate"),
                mats.gamma,
            )
        return xr.Dataset(data, coords=coords)

    def standardized(self) -> pd.DataFrame:
        """``std.all`` of every labeled coefficient, as ``standardized()``."""
        from pathmc.idata import hdi as _hdi

        records = []
        for row in self.rows:
            if row.label is None or row.std_all is None:
                continue
            draws = np.asarray(row.std_all, dtype=float).reshape(-1)
            low, high = _hdi(draws)
            outcome, predictor = (
                (row.rhs, row.lhs) if row.op == "=~" else (row.lhs, row.rhs)
            )
            records.append({
                "name": row.label,
                "predictor": predictor,
                "outcome": outcome,
                "mean": float(np.mean(draws)),
                "sd": float(np.std(draws)),
                "hdi_3%": float(low),
                "hdi_97%": float(high),
            })
        return pd.DataFrame(records).set_index("name")
