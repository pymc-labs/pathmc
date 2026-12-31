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
"""Prior configuration for pathmc models.

Provides default prior specifications and utilities for customizing
priors using the ``Prior`` class from ``pymc_extras``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pymc_extras.prior import Prior

from pathmc.parse import Spec, TransformCall

if TYPE_CHECKING:
    from pathmc.panel import PanelInfo

PriorConfig = dict[str, Prior]
"""Mapping from parameter name to ``Prior`` specification."""

__all__: list[str] = []


def default_priors(
    spec: Spec,
    families: dict[str, str] | None = None,
    pooling: str | dict | None = None,
    latent: set[str] | None = None,
    panel_info: PanelInfo | None = None,
    *,
    data: Any | None = None,
) -> PriorConfig:
    """Build default priors for all customizable model parameters.

    Parameters
    ----------
    spec : Spec
        Parsed model specification.
    families : dict[str, str] | None
        Per-variable distribution families.
    pooling : str | dict | None
        Pooling specification for panel models.
    latent : set[str] | None
        Latent variables (no sigma/likelihood priors emitted).
    data : dataframe | None
        Observed frame. When present, each HSGP lengthscale default is
        scaled to that input column's range. Omitted data keeps the
        unit-span default.

    Returns
    -------
    PriorConfig
        Mapping from parameter name to default ``Prior``.
    """
    from pathmc.compile import (
        _is_scan_panel,
        _parse_by_var_pooling,
        get_free_predictor_columns,
    )

    if families is None:
        families = {}
    if latent is None:
        latent = set()

    has_intercepts = pooling == "partial" or (
        isinstance(pooling, dict) and pooling.get("intercept", False)
    )
    slope_vars: list[str] = []
    by_var_entries: dict[str, dict[str, Any]] = {}
    if isinstance(pooling, dict):
        slope_vars = list(pooling.get("slopes", []))
        # Dim names are validated against the panel at compile time; here
        # the grammar and variable names are still checked eagerly so
        # model() construction fails fast on malformed pooling configs.
        by_var_entries = _parse_by_var_pooling(pooling, spec, require_panel=False)

    def _is_coef_entry(entry: dict[str, Any]) -> bool:
        return entry["kind"] in ("coefficient", "none_coefficient")

    coef_names = {n for n, e in by_var_entries.items() if _is_coef_entry(e)}

    # Estimated initial conditions (``init_{var}``) exist only for latent
    # variables that feed a ``lag()`` term in scan-compiled panel models:
    # those are the latents whose recursion actually reads its t=0 state.
    lag_base_vars = (
        {
            term.lag_of
            for reg in spec.regressions
            for term in reg.terms
            if term.lag_of is not None
        }
        if _is_scan_panel(spec, panel_info)
        else set()
    )

    priors: PriorConfig = {}
    seen_transform_params: set[str] = set()

    for reg in spec.regressions:
        free_cols = get_free_predictor_columns(
            reg,
            pooling=pooling,
            panel_info=panel_info,
            exclude_variables=coef_names,
        )
        if free_cols:
            priors[f"beta_{reg.lhs}"] = Prior("Normal", mu=0, sigma=10)

        family = families.get(reg.lhs, "gaussian")
        if reg.lhs in latent:
            if family == "latent_normal":
                priors[f"sigma_{reg.lhs}"] = Prior("HalfNormal", sigma=1)
            if reg.lhs in lag_base_vars:
                priors[f"init_{reg.lhs}"] = Prior("Normal", mu=0, sigma=1)
        else:
            if family not in ("bernoulli", "poisson", "negbinomial"):
                priors[f"sigma_{reg.lhs}"] = Prior("HalfNormal", sigma=1)
            if family == "negbinomial":
                priors[f"alpha_disp_{reg.lhs}"] = Prior("HalfNormal", sigma=1)
            if family == "studentt":
                priors[f"nu_{reg.lhs}"] = Prior("Gamma", alpha=2, beta=0.1)

        if has_intercepts:
            priors[f"mu_alpha_{reg.lhs}"] = Prior("Normal", mu=0, sigma=10)
            priors[f"sigma_alpha_{reg.lhs}"] = Prior("HalfNormal", sigma=1)

        for svar in slope_vars:
            term_variables = {t.variable for t in reg.terms}
            if svar in term_variables:
                priors[f"mu_slope_{reg.lhs}_{svar}"] = Prior("Normal", mu=0, sigma=10)
                priors[f"sigma_slope_{reg.lhs}_{svar}"] = Prior("HalfNormal", sigma=1)

        for term in reg.terms:
            if term.categorical is not None:
                beta_name = f"beta_{reg.lhs}_{term.variable}"
                if term.categorical.prior == "hierarchical":
                    from pathmc.categorical import has_population_mean

                    if has_population_mean(reg, term.categorical):
                        priors[f"mu_{beta_name}"] = Prior("Normal", mu=0, sigma=10)
                    priors[f"sigma_{beta_name}"] = Prior("HalfNormal", sigma=1)
                else:
                    dim = f"{reg.lhs}_{term.variable}_levels"
                    priors[beta_name] = Prior("Normal", mu=0, sigma=10, dims=(dim,))
            if term.transform is not None:
                _collect_transform_defaults(
                    term.transform, priors, seen_transform_params
                )
            if term.basis is not None:
                from pathmc.basis import get_basis

                get_basis(term.basis.name).default_priors(reg.lhs, term.basis, priors)
                if data is not None and term.basis.name == "hsgp":
                    from pathmc.hsgp import apply_lengthscale_prior

                    apply_lengthscale_prior(
                        priors,
                        f"ell_{reg.lhs}_{term.basis.variable}",
                        data,
                        term.basis.variable,
                    )

    if spec.measurements:
        _add_measurement_priors(spec, priors, data)

    # --- by_var structured pooling ---
    for name, entry in by_var_entries.items():
        if entry["kind"] == "coefficient":
            key = entry["key"]
            priors[f"mu_{name}_{key}"] = Prior(
                "Normal", mu=0, sigma=10, dims=entry["dims"]
            )
            priors[f"sigma_{name}_{key}"] = Prior("HalfNormal", sigma=1)
        elif entry["kind"] == "none_coefficient":
            priors[f"beta_{name}"] = Prior("Normal", mu=0, sigma=10, dims=("unit",))
        elif name in priors:
            # "none" on a transform parameter: same default family, but
            # per-cell (one parameter per panel unit) instead of a shared scalar.
            per_cell = priors[name].deepcopy()
            per_cell.dims = ("unit",)
            priors[name] = per_cell

    return priors


def _column_sd(data: Any | None, column: str) -> float:
    """Sample SD of an observed column, or 1.0 without data."""
    if data is None or column not in getattr(data, "columns", ()):
        return 1.0
    values = np.asarray(data[column].to_numpy(), dtype=float)
    values = values[np.isfinite(values)]
    sd = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return sd if sd > 0 else 1.0


def _add_measurement_priors(spec: Spec, priors: PriorConfig, data: Any | None) -> None:
    """Add raw factor-scale and residual-pair priors on each indicator's scale.

    Factors are sampled with unit (disturbance) variance and an unrestricted
    anchor loading (see :mod:`pathmc.factor_scale`), so the priors here are
    on that raw scale: ``lambda_marker_{factor}_raw`` is the anchor's loading
    on a unit-variance factor, scaled by the anchor's observed SD, and
    ``beta_{var}_raw`` replaces ``beta_{var}`` in every equation whose
    coefficients are rescaled. No factor has a ``sigma_{factor}`` prior.
    Residual scales follow the observed SDs so indicators measured in
    different units get comparable prior support.
    """
    from pathmc.factor_scale import RAW_SUFFIX
    from pathmc.graph import build_graph
    from pathmc.measurement import (
        factor_anchors,
        measurement_info,
        rescaled_equations,
        sem_variables,
    )

    info = measurement_info(spec)
    factors = set(info.latent_factors)
    observed = sem_variables(spec) - factors
    for var in observed:
        key = f"sigma_{var}"
        if key in priors:
            priors[key] = Prior("HalfNormal", sigma=_column_sd(data, var))
    for factor in factors:
        priors.pop(f"sigma_{factor}", None)
    for lhs in rescaled_equations(spec):
        if f"beta_{lhs}" in priors:
            priors[f"beta_{lhs}{RAW_SUFFIX}"] = priors.pop(f"beta_{lhs}")

    def _sd(var: str) -> float:
        return 1.0 if var in factors else _column_sd(data, var)

    for factor, anchor in factor_anchors(spec).items():
        # A factor anchor relates two unit-variance factors; a standardised
        # loading near 1 needs a raw loading of 2 or more.
        sd = 2.0 if anchor.indicator in factors else _sd(anchor.indicator)
        priors[f"lambda_marker_{factor}{RAW_SUFFIX}"] = Prior("Normal", mu=0, sigma=sd)

    graph = build_graph(spec)
    if graph.residual_pairs:
        scales = [float(np.sqrt(_sd(a) * _sd(b))) for a, b in graph.residual_pairs]
        sigma: Any = scales[0] if len(set(scales)) == 1 else np.asarray(scales)
        suffix = (
            RAW_SUFFIX if any({a, b} & factors for a, b in graph.residual_pairs) else ""
        )
        priors[f"rescov_load_a{suffix}"] = Prior(
            "HalfNormal", sigma=sigma, dims="rescov_pairs"
        )
        priors[f"rescov_load_b{suffix}"] = Prior(
            "Normal", mu=0, sigma=sigma, dims="rescov_pairs"
        )


def merge_priors(
    defaults: PriorConfig,
    overrides: dict[str, Prior] | None,
) -> PriorConfig:
    """Merge user-specified prior overrides into default prior config.

    Parameters
    ----------
    defaults : PriorConfig
        Default priors built by :func:`default_priors`.
    overrides : dict[str, Prior] | None
        User-supplied overrides. Keys must exist in *defaults*.

    Returns
    -------
    PriorConfig
        Merged prior config.

    Raises
    ------
    ValueError
        If an override key does not match any default prior.
    """
    if overrides is None:
        return dict(defaults)

    unknown = set(overrides) - set(defaults)
    if unknown:
        valid = sorted(defaults.keys())
        raw = sorted(k for k in valid if k.endswith("_raw"))
        hint = (
            f" Measurement-model parameters are sampled on the unit-factor "
            f"scale, so their priors use the raw names: {raw}."
            if raw
            else ""
        )
        raise ValueError(
            f"Unknown prior key(s): {sorted(unknown)}. "
            f"Valid keys for this model: {valid}.{hint}"
        )

    merged = dict(defaults)
    merged.update(overrides)
    return merged


def _ensure_dims(prior: Prior, dims: tuple[str, ...] | str | None) -> Prior:
    """Return a copy of *prior* with structural dims set.

    If the prior already has matching dims, returns it unchanged.
    If the prior has no dims (``None`` or ``()``), a copy with the
    expected dims is returned. If the prior has conflicting dims,
    raises ``ValueError``.
    """
    if dims is None:
        return prior

    expected = (dims,) if isinstance(dims, str) else tuple(dims)

    if prior.dims is None or prior.dims == ():
        p = prior.deepcopy()
        p.dims = expected
        return p

    if prior.dims == expected:
        return prior

    raise ValueError(
        f"Prior has dims={prior.dims} but the model requires dims={expected}. "
        f"Either omit dims (they will be set automatically) or match the "
        f"expected dimensions."
    )


def _collect_transform_defaults(
    tc: TransformCall,
    priors: PriorConfig,
    seen: set[str],
) -> None:
    """Recursively add default transform parameter priors."""
    from pathmc.transforms import get_transform

    if isinstance(tc.input_expr, TransformCall):
        _collect_transform_defaults(tc.input_expr, priors, seen)

    transform = get_transform(tc.name)
    for param_key, param_name in tc.params.items():
        if param_name not in seen:
            seen.add(param_name)
            pspec = transform.param_specs[param_key]
            priors[param_name] = _default_prior_for_constraint(pspec.constraint)


def _default_prior_for_constraint(constraint: str) -> Prior:
    """Return the default Prior for a given parameter constraint."""
    if constraint == "unit_interval":
        return Prior("Beta", alpha=2, beta=2)
    if constraint == "positive":
        return Prior("HalfNormal", sigma=1)
    return Prior("Normal", mu=0, sigma=10)
