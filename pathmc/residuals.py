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
"""Residual covariance structures for pathmc.

Provides a protocol for pluggable residual structures and the
default LKJ Cholesky implementation. The coefficient betas and mu
construction stay in the main compiler; the protocol only owns the
covariance parameterization and likelihood emission.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pymc as pm

__all__: list[str] = []


@runtime_checkable
class ResidualStructure(Protocol):
    """Protocol for residual covariance structures.

    Encapsulates how correlated residuals are parameterized and
    emitted as a joint likelihood. Implementations receive pre-built
    linear predictor tensors and emit the joint distribution.
    """

    def cholesky(self, block_vars: list[str], priors: dict[str, Any] | None) -> Any:
        """Create the shared covariance factor, without an observation RV."""
        ...

    def emit(
        self,
        block_vars: list[str],
        mu_dict: dict[str, Any],
        data_dict: dict[str, np.ndarray],
        priors: dict[str, Any] | None,
        *,
        observed: bool = True,
        chol: Any | None = None,
    ) -> Any:
        """Create covariance priors and emit the joint distribution.

        Parameters
        ----------
        block_vars : list[str]
            Sorted variable names in the residual block.
        mu_dict : dict[str, Any]
            Pre-built linear predictor tensors keyed by variable name.
        data_dict : dict[str, np.ndarray]
            Observed data arrays keyed by variable name.
        priors : dict[str, Any] | None
            Prior configuration (may contain structure-specific keys).
        observed : bool
            When True (estimation), emit an observed likelihood. When False
            (``simulate()``), emit a free joint RV whose draws are the
            realized correlated residuals.
        chol : Any | None
            Reuse a previously created factor instead of creating its prior.
        """
        ...

    def prior_keys(self, block_vars: list[str]) -> list[str]:
        """Return prior parameter names this structure introduces.

        Used by introspection to display customizable keys.

        Parameters
        ----------
        block_vars : list[str]
            Sorted variable names in the residual block.

        Returns
        -------
        list[str]
            Prior parameter names (e.g. ``["chol_M1_M2"]``).
        """
        ...


def validate_packed_factors(
    params: Mapping[str, Any], residual_blocks: list[set[str]]
) -> None:
    """Validate fixed scan factors after checking required parameter names.

    Each block uses sorted members and row-major lower-triangle packing.
    Parameters are in model units and must define a nonsingular covariance.
    """
    for block in residual_blocks:
        k = len(block)
        name = f"chol_{'_'.join(sorted(block))}"
        factor = np.asarray(params[name])
        shape = (k * (k + 1) // 2,)
        diagonal = np.cumsum(np.arange(1, k + 1)) - 1
        if (
            factor.shape != shape
            or not np.isfinite(factor).all()
            or not (factor[diagonal] > 0).all()
        ):
            raise ValueError(
                f"Parameter '{name}' must be a finite packed vector of shape "
                f"{shape} with strictly positive diagonal entries. Use "
                "pathmc.simulate_params_template() for the required shape "
                "and supply a nonsingular lower-triangular factor."
            )


def _sigma_priors(block_vars: list[str], priors: dict[str, Any] | None) -> list[Any]:
    """Return the residual-scale prior for each block member, in order."""
    from pymc_extras.prior import Prior

    result = []
    for var in block_vars:
        key = f"sigma_{var}"
        if priors and key in priors:
            result.append(priors[key])
        else:
            result.append(Prior("HalfNormal", sigma=1))
    return result


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    )


def _is_default_residual_scale(prior: Any) -> bool:
    params = getattr(prior, "parameters", None) or {}
    if getattr(prior, "distribution", None) != "HalfNormal":
        return False
    if getattr(prior, "transform", None) or not getattr(prior, "centered", True):
        return False
    if getattr(prior, "dims", None):
        return False
    if set(params) - {"sigma"}:
        return False
    sigma = params.get("sigma", 1)
    return _is_number(sigma) and float(sigma) == 1.0


def _same_family(specs: list[Any]) -> bool:
    first = specs[0]
    keys = tuple(first.parameters)
    return all(
        spec.distribution == first.distribution
        and tuple(spec.parameters) == keys
        and not spec.transform
        and spec.centered
        and not spec.dims
        for spec in specs
    )


def _vectorizable(specs: list[Any]) -> bool:
    if not _same_family(specs):
        return False
    for name in specs[0].parameters:
        values = [spec.parameters[name] for spec in specs]
        if all(_is_number(value) for value in values):
            continue
        if all(hasattr(value, "create_variable") for value in values):
            continue
        return False
    return True


def _format_param(value: Any) -> str:
    if hasattr(value, "distribution"):
        parts = ", ".join(
            f"{name}={_format_param(param)}" for name, param in value.parameters.items()
        )
        return f"{value.distribution}({parts})"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_param(item) for item in value) + "]"
    return str(value)


def _format_sd_dist(specs: list[Any]) -> str:
    if _vectorizable(specs):
        parts = []
        for name in specs[0].parameters:
            values = [spec.parameters[name] for spec in specs]
            if (
                all(_is_number(value) for value in values)
                and len({float(value) for value in values}) == 1
            ):
                parts.append(f"{name}={_format_param(values[0])}")
            else:
                parts.append(f"{name}={_format_param(values)}")
        return f"{specs[0].distribution}({', '.join(parts)})"
    members = [_format_param(spec) for spec in specs]
    return "[" + ", ".join(members) + "]"


def residual_sd_description(
    block_vars: list[str], priors: dict[str, Any] | None
) -> str:
    """Describe the residual-scale prior that compilation will use."""
    specs = _sigma_priors(block_vars, priors)
    if all(_is_default_residual_scale(spec) for spec in specs):
        return "LKJCholeskyCov(eta=2, sd_dist=HalfNormal(1))"
    return f"LKJCholeskyCov(eta=2, sd_dist={_format_sd_dist(specs)})"


def _mixed_sd_dist(block_vars: list[str], specs: list[Any]) -> Any:
    import pytensor.tensor as pt

    parameters = []
    names = []
    for var, spec in zip(block_vars, specs, strict=True):
        names.append(tuple(spec.parameters))
        for name, value in spec.parameters.items():
            parameters.append(
                pt.as_tensor_variable(
                    value.create_variable(f"{var}_{name}")
                    if hasattr(value, "create_variable")
                    else value
                )
            )

    def components(args: tuple[Any, ...]) -> list[Any]:
        result = []
        offset = 0
        for spec, keys in zip(specs, names, strict=True):
            params = dict(zip(keys, args[offset : offset + len(keys)], strict=True))
            result.append(spec.pymc_distribution.dist(**params))
            offset += len(keys)
        return result

    def dist_fn(*args: Any) -> Any:
        return pt.stack(components(args[:-1]))

    def logp(value: Any, *args: Any) -> Any:
        return pt.stack([
            pm.logp(comp, value[i]) for i, comp in enumerate(components(args))
        ])

    # Nested scale priors must be explicit inputs. Capturing their RVs in the
    # logp closure prevents PyMC from replacing them with sampler values.
    signature = (
        ",".join(
            "(" + ",".join(f"d{i}_{j}" for j in range(param.ndim)) + ")"
            for i, param in enumerate(parameters)
        )
        + "->(n)"
    )
    return pm.CustomDist.dist(
        *parameters,
        dist=dist_fn,
        logp=logp,
        signature=signature,
    )


def residual_sd_dist(block_vars: list[str], priors: dict[str, Any] | None) -> Any:
    """Build the LKJ ``sd_dist`` from each member's ``sigma_{var}`` prior."""
    import pytensor.tensor as pt

    specs = _sigma_priors(block_vars, priors)
    if all(_is_default_residual_scale(spec) for spec in specs):
        return pm.HalfNormal.dist(1.0)
    if not _vectorizable(specs):
        return _mixed_sd_dist(block_vars, specs)

    params: dict[str, Any] = {}
    vector = False
    for name in specs[0].parameters:
        values = [spec.parameters[name] for spec in specs]
        if all(_is_number(value) for value in values):
            if len({float(value) for value in values}) == 1:
                params[name] = float(values[0])
            else:
                params[name] = np.asarray(values, dtype=float)
                vector = True
        else:
            params[name] = pt.stack([
                value.create_variable(f"{var}_{name}")
                for var, value in zip(block_vars, values, strict=True)
            ])
            vector = True
    dist = specs[0].pymc_distribution
    if vector:
        return dist.dist(**params, shape=len(block_vars))
    return dist.dist(**params)


class LKJResidual:
    """Full LKJ Cholesky covariance for residual blocks.

    Parameterizes the residual covariance as an LKJ Cholesky factor.
    Marginal standard deviations follow each member's ``sigma_{var}``
    prior (default ``HalfNormal(1)``). Emits ``{block}_obs`` (observed
    MvNormal) when ``observed=True``, or a free ``{block}_joint`` RV
    when ``observed=False``.
    """

    def emit(
        self,
        block_vars: list[str],
        mu_dict: dict[str, Any],
        data_dict: dict[str, np.ndarray],
        priors: dict[str, Any] | None,
        *,
        observed: bool = True,
        chol: Any | None = None,
    ) -> Any:
        """Emit a batch-aware joint distribution, reusing ``chol`` if supplied."""
        block_name = "_".join(block_vars)

        mu_stacked = pm.math.stack([mu_dict[v] for v in block_vars], axis=-1)
        if chol is None:
            chol = self.cholesky(block_vars, priors)
        if observed:
            y_stacked = np.stack([data_dict[v] for v in block_vars], axis=-1)
            return pm.MvNormal(
                f"{block_name}_obs", mu=mu_stacked, chol=chol, observed=y_stacked
            )
        return pm.MvNormal(f"{block_name}_joint", mu=mu_stacked, chol=chol)

    def cholesky(self, block_vars: list[str], priors: dict[str, Any] | None) -> Any:
        """Create one LKJ factor with the configured marginal scale priors."""
        chol, _, _ = pm.LKJCholeskyCov(
            f"chol_{'_'.join(block_vars)}",
            n=len(block_vars),
            eta=2.0,
            sd_dist=residual_sd_dist(block_vars, priors),
            compute_corr=True,
        )
        return chol

    def prior_keys(self, block_vars: list[str]) -> list[str]:
        """Return LKJ-specific prior keys for introspection."""
        block_name = "_".join(block_vars)
        return [f"chol_{block_name}"]


def pairwise_cov(
    sigmas: Any,
    load_a: Any,
    load_b: Any,
    rows: Any,
    cols: Any,
) -> Any:
    """Build ``diag(sigmas**2) + V @ V.T`` for pairwise shared causes.

    Column ``p`` of ``V`` holds ``load_a[p]`` in row ``rows[p]`` and
    ``load_b[p]`` in row ``cols[p]``, so each named pair gains the
    covariance ``load_a[p] * load_b[p]`` and every other off-diagonal entry
    stays 0. The result is positive definite whenever every sigma is
    positive.

    Parameters
    ----------
    sigmas : tensor, shape (k,)
        Unique residual standard deviations.
    load_a, load_b : tensor, shape (n_pairs,)
        Loadings of the first and second member on each pair's shared cause.
    rows, cols : array of int, shape (n_pairs,)
        Positions of each pair's members within ``sigmas``.

    Returns
    -------
    tensor, shape (k, k)
        The residual covariance matrix.
    """
    import pytensor.tensor as pt

    rows = np.asarray(rows, dtype=int)
    cols = np.asarray(cols, dtype=int)
    k = sigmas.shape[0]
    n_pairs = len(rows)
    columns = np.arange(n_pairs)
    loadings = pt.zeros((k, n_pairs))
    loadings = pt.set_subtensor(loadings[rows, columns], load_a)
    loadings = pt.set_subtensor(loadings[cols, columns], load_b)
    return pt.diag(sigmas**2) + loadings @ loadings.T


class SharedCauseResidual:
    """Pairwise residual covariances, each from its own shared cause.

    Measurement models use lavaan's pairwise ``~~``: only the named pairs
    covary. Each pair ``(i, j)`` gets an unobserved standard-normal cause
    with loadings ``rescov_load_a`` on ``i`` and ``rescov_load_b`` on
    ``j``, so the block covariance is ``diag(sigma**2) + V V^T`` and is
    positive definite by construction. ``sigma_{var}`` is then the unique
    part of each member's residual SD, not its total.

    The loadings are created once per model for every pair; one instance
    serves all connected components (blocks) of the pair graph.

    Parameters
    ----------
    pairs : list[tuple[str, str]]
        Every residual pair in the model, in the order of the loading
        vectors.
    load_a, load_b : tensor, shape (n_pairs,)
        The shared-cause loadings.
    unit_members : set[str], optional
        Members whose unique SD is fixed at 1 rather than sampled: factors,
        whose disturbances are built on the unit-variance (raw) scale.
    """

    def __init__(
        self,
        pairs: list[tuple[str, str]],
        load_a: Any,
        load_b: Any,
        unit_members: set[str] | None = None,
    ) -> None:
        self.pairs = list(pairs)
        self.load_a = load_a
        self.load_b = load_b
        self.unit_members = set(unit_members or ())
        self.covariances: dict[str, tuple[list[str], Any]] = {}

    def _block_pairs(self, block_vars: list[str]) -> list[int]:
        members = set(block_vars)
        return [i for i, (a, b) in enumerate(self.pairs) if {a, b} <= members]

    def covariance(self, block_vars: list[str], priors: dict[str, Any] | None) -> Any:
        """Create each member's unique scale and return the block covariance."""
        import pytensor.tensor as pt

        sigmas = pt.stack([
            pt.constant(1.0)
            if var in self.unit_members
            else pt.as_tensor_variable(prior.create_variable(f"sigma_{var}"))
            for var, prior in zip(
                block_vars, _sigma_priors(block_vars, priors), strict=True
            )
        ])
        index = self._block_pairs(block_vars)
        position = {var: i for i, var in enumerate(block_vars)}
        rows = [position[self.pairs[p][0]] for p in index]
        cols = [position[self.pairs[p][1]] for p in index]
        theta = pairwise_cov(sigmas, self.load_a[index], self.load_b[index], rows, cols)
        self.covariances["_".join(block_vars)] = (list(block_vars), theta)
        return theta

    def cholesky(self, block_vars: list[str], priors: dict[str, Any] | None) -> Any:
        """Return the Cholesky factor of the block's residual covariance."""
        import pytensor.tensor as pt

        return pt.linalg.cholesky(self.covariance(block_vars, priors))

    def emit(
        self,
        block_vars: list[str],
        mu_dict: dict[str, Any],
        data_dict: dict[str, np.ndarray],
        priors: dict[str, Any] | None,
        *,
        observed: bool = True,
        chol: Any | None = None,
    ) -> Any:
        """Emit ``{block}_obs`` (observed) or a free ``{block}_joint``."""
        block_name = "_".join(block_vars)
        mu_stacked = pm.math.stack([mu_dict[v] for v in block_vars], axis=-1)
        if chol is None:
            chol = self.cholesky(block_vars, priors)
        if observed:
            y_stacked = np.stack([data_dict[v] for v in block_vars], axis=-1)
            return pm.MvNormal(
                f"{block_name}_obs", mu=mu_stacked, chol=chol, observed=y_stacked
            )
        return pm.MvNormal(f"{block_name}_joint", mu=mu_stacked, chol=chol)

    def correlations(self) -> Any:
        """Residual correlation of every pair, in the order of :attr:`pairs`."""
        import pytensor.tensor as pt

        values = []
        for a, b in self.pairs:
            for members, theta in self.covariances.values():
                if a in members and b in members:
                    i, j = members.index(a), members.index(b)
                    values.append(theta[i, j] / pt.sqrt(theta[i, i] * theta[j, j]))
                    break
            else:
                raise RuntimeError(
                    f"Residual pair '{a} ~~ {b}' was never compiled; this is an "
                    "internal ordering bug in the measurement-model compiler."
                )
        return pt.stack(values)

    def prior_keys(self, block_vars: list[str]) -> list[str]:
        """Return the shared-cause loading keys for introspection."""
        return ["rescov_load_a", "rescov_load_b"]
