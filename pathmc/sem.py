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
"""Marginal likelihood for measurement models (``=~``).

The conditional formulation samples one value of every factor per row. The
marginal formulation integrates the factors out, as lavaan and blavaan do,
and evaluates each row's observed variables under the model-implied mean
and covariance.

Every endogenous variable and every exogenous factor is stacked into a
vector ``v`` (the reticular action model, RAM). With exogenous observed
covariates ``x`` held fixed (lavaan's ``fixed.x``)::

    v = c + A v + Gamma x + e,        Cov(e) = S
    mu(x) = (I - A)^-1 (c + Gamma x)
    Sigma = (I - A)^-1 S (I - A)^-T

``A`` holds loadings and structural paths, ``c`` the intercepts, and ``S``
the factor covariances, disturbances and residual covariances. The
observed rows of ``mu`` and ``Sigma`` give one multivariate normal per data
row.

``A`` and ``S`` are built from the raw parameters, with every factor at
unit (disturbance) variance; the reported parameters are Deterministics of
them (see :mod:`pathmc.factor_scale`). Both carry the same names as in the
conditional model, so a posterior from either formulation drives the
conditional generative model for ``do()`` and ``simulate()``. :func:`implied_moments` broadcasts over
leading axes so a group axis (multi-group models) can be added without
changing it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import narwhals.stable.v1 as nw
import numpy as np
import pymc as pm

from pathmc.factor_scale import FactorScales
from pathmc.graph import GraphInfo
from pathmc.measurement import (
    factor_anchors,
    rescaled_equations,
    sign_anchors,
    unit_variance_factors,
)
from pathmc.parse import Spec

__all__: list[str] = []

FORMULATIONS: tuple[str, ...] = ("marginal", "conditional")

RESERVED_NAMES: frozenset[str] = frozenset({"sem_obs", "sem_vars", "sem_rows"})


@dataclass(frozen=True)
class RAMLayout:
    """Order of the variables stacked by the RAM algebra.

    Attributes
    ----------
    variables : tuple[str, ...]
        Every endogenous variable and every exogenous factor, in
        topological order, so ``A`` is strictly lower triangular.
    observed : tuple[str, ...]
        The members of ``variables`` that have data: the stacked outcome.
    covariates : tuple[str, ...]
        Exogenous observed variables, held fixed.
    """

    variables: tuple[str, ...]
    observed: tuple[str, ...]
    covariates: tuple[str, ...]


def ram_layout(graph_info: GraphInfo) -> RAMLayout:
    """Stack the model's variables in topological order."""
    order = graph_info.topological_order
    variables = tuple(
        v for v in order if v in graph_info.endogenous or v in graph_info.latent_factors
    )
    observed = tuple(v for v in variables if v not in graph_info.latent)
    covariates = tuple(
        v
        for v in order
        if v in graph_info.exogenous and v not in graph_info.latent_factors
    )
    return RAMLayout(variables=variables, observed=observed, covariates=covariates)


def check_formulation(formulation: str) -> None:
    """Raise for an unknown formulation name."""
    if formulation not in FORMULATIONS:
        raise ValueError(
            f"Unknown formulation '{formulation}'. Use 'marginal' (integrate "
            "the factors out, as lavaan does) or 'conditional' (sample a "
            "factor score for every row)."
        )


def check_marginal_support(
    spec: Spec,
    graph_info: GraphInfo,
    families: dict[str, str],
    data: nw.DataFrame,
) -> None:
    """Raise if a measurement model cannot use the marginal likelihood.

    The RAM algebra needs a linear Gaussian model with complete rows. The
    conditional formulation has none of these limits.
    """
    hint = "Pass formulation='conditional', which samples the factors instead."
    for reg in spec.regressions:
        for term in reg.terms:
            kind = next(
                (
                    label
                    for label, present in (
                        ("transform", term.transform is not None),
                        ("interaction", term.interaction_of is not None),
                        ("basis", term.basis is not None),
                        ("categorical", term.categorical is not None),
                        ("lag", term.lag_of is not None),
                    )
                    if present
                ),
                None,
            )
            if kind is not None:
                raise NotImplementedError(
                    f"The '{reg.lhs}' equation has a {kind} term "
                    f"('{term.variable}'), but the marginal likelihood is "
                    f"linear in every variable. {hint}"
                )
    layout = ram_layout(graph_info)
    for var in layout.variables:
        family = families.get(var, "gaussian")
        allowed = (
            ("gaussian", "latent_normal") if var in graph_info.latent else ("gaussian",)
        )
        if family not in allowed:
            raise NotImplementedError(
                f"'{var}' has family '{family}', but the marginal likelihood is "
                f"multivariate normal. {hint}"
            )
    for var in layout.observed:
        values = np.asarray(data[var].to_numpy(), dtype=float)
        n_missing = int(np.isnan(values).sum())
        if n_missing:
            raise NotImplementedError(
                f"'{var}' has {n_missing} missing value(s), but the marginal "
                f"likelihood needs complete rows. {hint} It imputes them. Or "
                "drop the incomplete rows."
            )
    clashes = sorted(
        RESERVED_NAMES & (set(data.columns) | set(graph_info.topological_order))
    )
    if clashes:
        raise ValueError(
            f"{clashes} are reserved for the marginal likelihood. Rename the "
            "variable or column."
        )


def implied_moments(
    A: Any,
    S: Any,
    intercepts: Any,
    gamma: Any | None,
    covariates: Any | None,
    observed: list[int],
) -> tuple[Any, Any]:
    """Model-implied mean and covariance of the observed variables.

    Parameters
    ----------
    A : tensor, shape (..., m, m)
        Coefficients among the stacked variables; ``A[i, j]`` is the effect
        of variable ``j`` on variable ``i``.
    S : tensor, shape (..., m, m)
        Covariance of the stacked disturbances.
    intercepts : tensor, shape (..., m)
        Equation intercepts (0 for factors).
    gamma : tensor, shape (..., m, k), optional
        Effects of the ``k`` fixed covariates.
    covariates : tensor, shape (n, k), optional
        Covariate values per row.
    observed : list[int]
        Positions of the observed variables among the ``m``.

    Returns
    -------
    tuple
        Mean of shape ``(..., n, p)`` (``(..., p)`` without covariates) and
        covariance of shape ``(..., p, p)``.
    """
    import pytensor.tensor as pt

    m = A.shape[-1]
    total = pt.linalg.inv(pt.eye(m) - A)
    total_t = pt.swapaxes(total, -1, -2)
    sigma_v = total @ S @ total_t
    mean_v = intercepts
    if gamma is not None and covariates is not None:
        mean_v = intercepts[..., None, :] + covariates @ pt.swapaxes(gamma, -1, -2)
    mu_v = mean_v @ total_t
    idx = np.asarray(observed, dtype=int)
    sigma = sigma_v[..., idx, :][..., :, idx]
    return mu_v[..., idx], sigma


def compile_marginal(
    spec: Spec,
    data: nw.DataFrame,
    graph_info: GraphInfo,
    families: dict[str, str],
    priors: dict[str, Any],
) -> pm.Model:
    """Compile the marginal (factor-integrated) estimation model.

    Parameters
    ----------
    spec : Spec
        Expanded specification (``=~`` already rewritten as regressions).
    data : nw.DataFrame
        Observed data.
    graph_info : GraphInfo
        Graph of the expanded specification.
    families : dict[str, str]
        Per-variable families; endogenous factors are ``latent_normal``.
    priors : dict[str, Any]
        Merged prior configuration.

    Returns
    -------
    pm.Model
        A model with the conditional model's parameters and one observed
        ``sem_obs`` MvNormal over the rows of the observed variables.
    """
    import pytensor.tensor as pt

    from pathmc.compile import (
        LKJResidual,
        _create_beta,
        _create_prior_var,
        _reject_unit_variance_pairs,
        emit_rescov_corr,
        emit_shared_cause,
        factor_block_correlations,
        get_free_predictor_columns,
        predictor_coordinate,
        scale_layout,
    )

    check_marginal_support(spec, graph_info, families, data)
    layout = ram_layout(graph_info)
    index = {v: i for i, v in enumerate(layout.variables)}
    cov_index = {v: k for k, v in enumerate(layout.covariates)}
    unit = unit_variance_factors(spec)
    anchors = sign_anchors(spec)
    rescaled = rescaled_equations(spec)
    _reject_unit_variance_pairs(graph_info, unit)

    coords: dict[str, Any] = {
        "sem_rows": np.arange(len(data)),
        "sem_vars": list(layout.observed),
    }
    free_cols = {
        reg.lhs: get_free_predictor_columns(
            reg, exclude_variables=anchors.get(reg.lhs, set())
        )
        for reg in spec.regressions
    }
    for lhs, cols in free_cols.items():
        if cols:
            coords[f"{lhs}_predictors"] = cols
    if graph_info.residual_pairs:
        coords["rescov_pairs"] = [f"{a} ~~ {b}" for a, b in graph_info.residual_pairs]

    m = len(layout.variables)
    with pm.Model(coords=coords) as model:
        x_data = [
            pm.Data(v, np.asarray(data[v].to_numpy(), dtype=float))
            for v in layout.covariates
        ]
        scales = FactorScales(factor_anchors(spec), priors)
        scales.emit_reported_scales()

        paths: list[tuple[int, int, Any]] = []
        effects: list[tuple[int, int, Any]] = []
        intercepts: list[tuple[int, Any]] = []
        for reg in spec.regressions:
            cols = free_cols[reg.lhs]
            beta: Any = None
            if cols:
                beta = _create_beta(reg.lhs, cols, priors, scales, rescaled)
                if reg.lhs in rescaled:
                    beta = model[f"beta_{reg.lhs}_raw"]
            i = index[reg.lhs]
            if "Intercept" in cols:
                intercepts.append((i, beta[cols.index("Intercept")]))
            for term in reg.terms:
                if scales.is_anchor_term(reg.lhs, term.variable):
                    coef: Any = scales.raw[term.variable]
                elif term.fixed_value is not None:
                    coef = scales.raw_fixed(reg.lhs, term.variable, term.fixed_value)
                else:
                    coef = beta[cols.index(predictor_coordinate(reg, term))]
                if term.variable in index:
                    paths.append((i, index[term.variable], coef))
                else:
                    effects.append((i, cov_index[term.variable], coef))

        S = pt.zeros((m, m))
        covered: set[str] = set()

        def _place(members: list[str], block: Any) -> Any:
            idx = np.asarray([index[v] for v in members])
            covered.update(members)
            return pt.set_subtensor(S[idx[:, None], idx[None, :]], block)

        for members, corr in factor_block_correlations(graph_info, scales):
            S = _place(members, corr)
        for block in graph_info.residual_blocks:
            members = sorted(block)
            chol = LKJResidual().cholesky(members, priors)
            S = _place(members, chol @ chol.T)
        shared_cause = None
        if graph_info.residual_pairs:
            shared_cause = emit_shared_cause(graph_info.residual_pairs, priors, scales)
            for block in graph_info.pair_blocks:
                members = sorted(block)
                S = _place(members, shared_cause.covariance(members, priors))
        for var in layout.variables:
            if var in covered:
                continue
            if var in scales.latent_factors:
                variance: Any = 1.0
            elif var in graph_info.latent and var not in graph_info.latent_factors:
                if families.get(var, "gaussian") != "latent_normal":
                    continue
                variance = _create_prior_var(priors, f"sigma_{var}") ** 2
            else:
                variance = _create_prior_var(priors, f"sigma_{var}") ** 2
            S = pt.set_subtensor(S[index[var], index[var]], variance)

        A = _fill((m, m), [((i, j), coef) for i, j, coef in paths])
        c = _fill((m,), [((i,), coef) for i, coef in intercepts])
        gamma = (
            _fill((m, len(x_data)), [((i, k), coef) for i, k, coef in effects])
            if x_data
            else None
        )
        x = pt.stack(x_data, axis=-1) if x_data else None
        observed_idx = [index[v] for v in layout.observed]
        mu, sigma = implied_moments(A, S, c, gamma, x, observed_idx)
        if x is None:
            mu = pt.broadcast_to(mu, (len(data), len(observed_idx)))
        y = np.column_stack([
            np.asarray(data[v].to_numpy(), dtype=float) for v in layout.observed
        ])
        pm.MvNormal(
            "sem_obs",
            mu=mu,
            chol=pt.linalg.cholesky(sigma),
            observed=y,
            dims=("sem_rows", "sem_vars"),
        )
        if shared_cause is not None:
            emit_rescov_corr(shared_cause, scales)
    model._pathmc_ram_layout = layout
    model._pathmc_scale_layout = scale_layout(
        scales, rescaled, model.coords, graph_info
    )
    return model


def _fill(shape: tuple[int, ...], entries: list[tuple[Any, Any]]) -> Any:
    """A zero tensor of *shape* with each ``(position, value)`` entry set."""
    import pytensor.tensor as pt

    out = pt.zeros(shape)
    if not entries:
        return out
    positions = list(zip(*[np.atleast_1d(pos) for pos, _ in entries], strict=True))
    values = pt.stack([
        pt.cast(pt.as_tensor_variable(v), "float64") for _, v in entries
    ])
    return pt.set_subtensor(out[tuple(np.asarray(p) for p in positions)], values)
