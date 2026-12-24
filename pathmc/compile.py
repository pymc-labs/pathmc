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
"""Structural equation compiler: Spec + data -> pm.Model.

Builds a **generative** PyMC model. Non-block endogenous variables are
free random variables (not observed). Residual-covariance members are an
observed ``MvNormal`` under estimation, or ``Deterministic`` slices of a
free ``{block}_joint`` RV when ``generative=True``. Exogenous inputs use
``pm.Data``, and linear predictors are tracked as
``pm.Deterministic("mu_{var}", ...)``.

The caller uses ``pm.observe()`` to condition free RVs on observed data
for estimation, and ``pm.do()`` on the generative model for
interventional simulation.

Regressions are compiled in topological order. A residual-block member is
not compiled until its endogenous parents exist, so a later member cannot
fall back to a raw parent column. Discrete parents are registered on the
response scale (``pathmc_resp_{var}``), not the link scale, for structural
means and intervention propagation. Fitted residual-block joints use the
realized predictor values, including observed and imputed endogenous parents,
while their named ``mu_{var}`` deterministics retain structural means. The
generative path emits a zero-mean joint, then realizes each member as its
equation at realized parents plus its own residual slice. Downstream equations
wire through those realized values, enabling PyMC-native do() interventions
via graph surgery.

Panel models with temporal dependencies (adstock transforms or lag
terms) are compiled using ``pytensor.scan`` so that the generative model
encodes the full temporal structure. This allows ``pm.do()`` to handle
panel interventions natively — no separate simulation engine needed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Collection, Literal, Sequence

import narwhals.stable.v1 as nw
import networkx as nx
import numpy as np
import pandas as pd
import patsy
import pymc as pm

from pathmc._warnings import _user_stacklevel
from pathmc.graph import GraphInfo, has_time_carrying_transform
from pathmc.factor_scale import RAW_SUFFIX, FactorScales, ScaleLayout
from pathmc.measurement import (
    factor_anchors,
    rescaled_equations,
    sign_anchors,
    unit_variance_factors,
)
from pathmc.panel import PanelInfo
from pathmc.parse import CategoricalCall, Regression, Spec, Term, TransformCall
from pathmc.policy import _POLICY_REQUIRES_SCAN, policy_scan_slots
from pathmc.residuals import LKJResidual, SharedCauseResidual
from pathmc.transforms import get_transform

__all__: list[str] = []


@dataclass
class PanelScanInfo:
    """Metadata stored on a scan-compiled panel model.

    Allows the caller to reshape flat observation arrays into the
    ``(n_times, n_units)`` layout expected by the scan model.
    Coherent Gaussian models also declare their state outputs, lag-boundary
    inputs, and exogenous trajectories for the private execution seam.
    """

    sort_idx: np.ndarray
    reverse_idx: np.ndarray
    n_units: int
    n_times: int
    unit_labels: list[str] = field(default_factory=list)
    time_values: list = field(default_factory=list)
    gaussian_states: tuple[str, ...] = ()
    sparse_outcomes: tuple[str, ...] = ()
    carry_noise: tuple[str, ...] = ()
    initial_nodes: dict[str, str] = field(default_factory=dict)
    initial_values: dict[str, np.ndarray] = field(default_factory=dict)
    exogenous: tuple[str, ...] = ()
    policy_action: str | None = None


def validate_panel_scan_shape(model: pm.Model, scan_info: "PanelScanInfo") -> None:
    """Raise a clear error if *model*'s panel ``pm.Data`` no longer matches
    the ``(n_times, n_units)`` shape baked in at compile time.

    ``_compile_scan_panel`` hard-codes ``n_units``/``n_times`` into the RV
    shapes and scan-carry initial values when the model is built. Swapping
    in differently-shaped data via ``pm.set_data`` does not resize those --
    ``pytensor.scan`` silently derives its step count from the *shortest*
    sequence, so e.g. adding more timepoints to an exogenous predictor
    while a carry/innovation RV keeps its original (shorter) length
    silently truncates the extra rows instead of raising. This function
    catches that mismatch before ``sample_posterior_predictive`` runs.

    Every 2-D ``pm.Data`` node in a scan-compiled panel model (exogenous
    predictors, lagged-exogenous carries, and observed-carry channels) has
    exactly the compile-time shape ``(n_times, n_units)``, so comparing
    against that is sufficient -- no per-variable bookkeeping is needed.

    Parameters
    ----------
    model : pm.Model
        The compiled (and possibly ``pm.set_data``-mutated) PyMC model.
    scan_info : PanelScanInfo
        The scan metadata recorded at compile time.

    Raises
    ------
    ValueError
        If any 2-D data node's shape no longer matches
        ``(scan_info.n_times, scan_info.n_units)``.
    """
    expected = (scan_info.n_times, scan_info.n_units)
    for name, var in model.named_vars.items():
        if not hasattr(var, "get_value"):
            continue
        value = var.get_value()
        if getattr(value, "ndim", None) != 2:
            continue
        if tuple(value.shape) != expected:
            raise ValueError(
                f"Data variable '{name}' has shape {tuple(value.shape)}, but "
                "this model was compiled for a panel with "
                f"{scan_info.n_times} time step(s) x {scan_info.n_units} "
                f"unit(s) (expected shape {expected}). Out-of-sample "
                "prediction on a differently-shaped panel is not supported "
                "for temporal (lag()/adstock()) panel models: n_units and "
                "n_times are baked into the scan graph at model-compile "
                "time, so swapping in new data via pm.set_data() would "
                "silently mis-reshape or truncate it rather than produce "
                "correct predictions. Build a new model with "
                "pathmc.model(..., data=new_data, panel=...) on the "
                "differently-shaped panel instead."
            )


@dataclass(frozen=True)
class PredictorSlot:
    """One slot in a linear predictor (one column of the design matrix).

    Classifies each predictor term by its structural kind so that the
    shared ``build_mu`` loop can delegate tensor resolution to a
    path-specific resolver.
    """

    name: str
    coeff_type: Literal["free", "fixed", "basis", "categorical"]
    # A fixed slot's coefficient: a number, or a dedicated RV such as a
    # measurement model's positive sign-anchor loading.
    coeff_value: Any | None = None
    kind: Literal[
        "intercept",
        "plain",
        "interaction",
        "transform",
        "lag",
        "basis",
        "categorical",
    ] = "plain"
    lag_of: str | None = None
    interaction_parts: tuple[str, ...] | None = None
    transform: TransformCall | None = None
    basis: Any | None = None
    categorical: CategoricalCall | None = None
    # NOTE: a ``basis`` slot carries its own basis weights and never draws a
    # scalar coefficient from ``beta``. Its ``coeff_type`` is the inert
    # ``"basis"`` marker (not ``"free"``) so that any ``coeff_type``-based
    # counting -- ``build_mu``'s ``free_idx`` and ``_compile_block_member``'s
    # ``has_free`` -- automatically excludes it.  Every consumer must
    # short-circuit ``kind == "basis"`` before reading ``coeff_type``.
    # ``categorical`` slots follow the same rule: they own a per-level
    # coefficient vector and never consume a ``beta`` entry.


@dataclass
class MuSpec:
    """Symbolic description of a linear predictor for one equation.

    A pure representation of the linear-predictor structure that
    decouples equation logic from tensor resolution.  Both the
    cross-sectional and scan compilation paths consume ``MuSpec``
    via ``build_mu``, each providing their own resolver.
    """

    lhs: str
    slots: list[PredictorSlot]


# ---------------------------------------------------------------------------
# Helpers: pooling / random effects
# ---------------------------------------------------------------------------


def _has_random_intercepts(pooling: str | dict | None) -> bool:
    """Whether pooling spec requests random intercepts."""
    if pooling == "partial":
        return True
    if isinstance(pooling, dict):
        return pooling.get("intercept", False)
    return False


def _get_slope_vars(pooling: str | dict | None) -> list[str]:
    """Extract variables that should get random slopes."""
    if isinstance(pooling, dict):
        return list(pooling.get("slopes", []))
    return []


def _drops_formula_intercept(
    pooling: str | dict | None,
    panel_info: PanelInfo | None,
) -> bool:
    """Whether the fixed formula intercept is absorbed by ``mu_alpha``."""
    return _has_random_intercepts(pooling) and panel_info is not None


def _effective_has_intercept(
    reg: Regression,
    pooling: str | dict | None = None,
    panel_info: PanelInfo | None = None,
) -> bool:
    """Whether a regression keeps its formula intercept in the design matrix."""
    from pathmc.categorical import absorbs_intercept

    if not reg.has_intercept:
        return False
    if _drops_formula_intercept(pooling, panel_info):
        return False
    if absorbs_intercept(reg):
        return False
    return True


def get_predictor_columns(
    reg: Regression,
    *,
    pooling: str | dict | None = None,
    panel_info: PanelInfo | None = None,
) -> list[str]:
    """Return *all* predictor column names for a regression equation.

    Includes both free and fixed-coefficient predictors.

    Parameters
    ----------
    reg : Regression
        Parsed regression with terms and intercept flag.
    pooling, panel_info
        When partial pooling with random intercepts is active on a panel
        model, the fixed ``Intercept`` column is dropped and ``mu_alpha``
        serves as the global intercept.

    Returns
    -------
    list[str]
        Column names including ``"Intercept"`` when applicable.
    """
    cols: list[str] = []
    if _effective_has_intercept(reg, pooling, panel_info):
        cols.append("Intercept")
    coords = _predictor_coordinates(reg)
    for term in reg.terms:
        if term.categorical is not None and term.categorical.columns:
            cols.extend(term.categorical.columns)
        else:
            cols.append(coords[id(term)])
    return cols


def get_free_predictor_columns(
    reg: Regression,
    *,
    pooling: str | dict | None = None,
    panel_info: PanelInfo | None = None,
    exclude_variables: Collection[str] | None = None,
) -> list[str]:
    """Return predictor column names that have free (estimated) coefficients.

    Fixed-value terms (e.g. ``1*X``) are excluded. *exclude_variables*
    drops flat-beta columns replaced by ``by_var`` coefficients, matched
    on the term's variable (the data column), not the coordinate label.
    """
    excluded = set(exclude_variables or ())
    cols: list[str] = []
    if _effective_has_intercept(reg, pooling, panel_info):
        cols.append("Intercept")
    # Basis terms carry their own weights (not a scalar beta column), so
    # they are excluded here to keep ``beta`` sized to the plain/free terms.
    coords = _predictor_coordinates(reg)
    cols.extend(
        coords[id(t)]
        for t in reg.terms
        if t.fixed_value is None
        and t.basis is None
        and t.categorical is None
        and t.variable not in excluded
    )
    return cols


def predictor_coordinate(reg: Regression, term: Term) -> str:
    """Return the beta coordinate compiled for *term*."""
    return _predictor_coordinates(reg)[id(term)]


def _predictor_coordinates(reg: Regression) -> dict[int, str]:
    """Map each non-categorical term to a unique predictor coordinate.

    A lone ``adstock(X)`` keeps the coordinate ``X``: that is the column
    name the rest of the compiler and the tests already select. Two terms
    that share ``term.variable`` must not share that coordinate, or
    ``.sel(Y_predictors="X")`` returns both columns and every label
    reports the mixture. A colliding transform is named from its call
    (``adstock(X, decay=theta)``); any remaining clash gets a ``#N``
    suffix.
    """
    counts: dict[str, int] = {}
    for term in reg.terms:
        if term.categorical is not None:
            continue
        counts[term.variable] = counts.get(term.variable, 0) + 1
    duplicated = {name for name, count in counts.items() if count > 1}
    taken: set[str] = set()
    coords: dict[int, str] = {}
    for term in reg.terms:
        if term.categorical is not None:
            continue
        if term.variable not in duplicated:
            name = term.variable
        elif term.transform is not None:
            name = _render_transform_call(term.transform)
        else:
            name = term.variable
        if name in taken:
            suffix = 2
            while f"{name}#{suffix}" in taken:
                suffix += 1
            name = f"{name}#{suffix}"
        taken.add(name)
        coords[id(term)] = name
    return coords


def get_fixed_coefficients(reg: Regression) -> dict[str, float]:
    """Return a mapping of predictor name -> fixed coefficient value."""
    return {t.variable: t.fixed_value for t in reg.terms if t.fixed_value is not None}


def _term_base_vars(term: Term) -> list[str]:
    """Return the base variable names a term depends on.

    For interaction terms, returns the constituent variables.
    For plain terms, returns a single-element list.
    """
    if term.interaction_of is not None:
        return list(term.interaction_of)
    return [term.variable]


# ---------------------------------------------------------------------------
# MuSpec construction
# ---------------------------------------------------------------------------


def build_mu_specs(
    spec: Spec,
    *,
    pooling: str | dict | None = None,
    panel_info: PanelInfo | None = None,
) -> dict[str, MuSpec]:
    """Convert Spec regressions into MuSpec intermediate representations.

    Pure transformation with no PyMC dependency.  Each ``Regression``
    becomes a ``MuSpec`` whose ``PredictorSlot`` list classifies every
    predictor column by structural kind (intercept, plain variable,
    interaction, transform, or lag).

    Parameters
    ----------
    spec : Spec
        Parsed model specification.

    Returns
    -------
    dict[str, MuSpec]
        Mapping from endogenous variable name to its ``MuSpec``.
    """
    result: dict[str, MuSpec] = {}

    for reg in spec.regressions:
        slots: list[PredictorSlot] = []

        if _effective_has_intercept(reg, pooling, panel_info):
            slots.append(
                PredictorSlot(
                    name="Intercept",
                    coeff_type="free",
                    kind="intercept",
                )
            )

        for term in reg.terms:
            if term.categorical is not None:
                slots.append(
                    PredictorSlot(
                        name=term.variable,
                        coeff_type="categorical",
                        kind="categorical",
                        categorical=term.categorical,
                    )
                )
                continue
            # Basis dispatch takes priority: it carries its own weights and
            # uses the inert ``coeff_type="basis"`` marker so free/fixed
            # coefficient bookkeeping skips it.
            if term.basis is not None:
                slots.append(
                    PredictorSlot(
                        name=term.variable,
                        coeff_type="basis",
                        kind="basis",
                        basis=term.basis,
                    )
                )
                continue

            coeff_type: Literal["free", "fixed"] = (
                "fixed" if term.fixed_value is not None else "free"
            )

            if term.transform is not None:
                kind: Literal[
                    "intercept",
                    "plain",
                    "interaction",
                    "transform",
                    "lag",
                    "basis",
                    "categorical",
                ] = "transform"
            elif term.interaction_of is not None:
                kind = "interaction"
            elif term.lag_of is not None:
                kind = "lag"
            else:
                kind = "plain"

            slots.append(
                PredictorSlot(
                    name=term.variable,
                    coeff_type=coeff_type,
                    coeff_value=term.fixed_value,
                    kind=kind,
                    lag_of=term.lag_of,
                    interaction_parts=term.interaction_of,
                    transform=term.transform,
                )
            )

        result[reg.lhs] = MuSpec(lhs=reg.lhs, slots=slots)

    return result


def build_design_matrix(
    reg: Regression,
    data: nw.DataFrame,
    *,
    pooling: str | dict | None = None,
    panel_info: PanelInfo | None = None,
) -> nw.DataFrame:
    """Build a patsy design matrix for a single regression equation.

    Parameters
    ----------
    reg : Regression
        Parsed regression with terms and intercept flag.
    data : nw.DataFrame
        Observed data containing the predictor columns.

    Returns
    -------
    nw.DataFrame
        Design matrix with named columns (including ``Intercept`` when
        applicable), backed by the same native backend as *data*. For
        equations with latent (unobserved) parents, returns a frame with
        correct column names but NaN for the latent columns.

    Notes
    -----
    The patsy path materialises *data* to pandas via ``data.to_pandas()``
    because ``patsy.dmatrix`` only understands pandas frames; the result is
    rewrapped to the input backend with ``nw.from_dict(...)``. Do not remove
    the ``.to_pandas()`` call — polars (and other non-pandas) inputs rely on it.
    """
    from pathmc.categorical import encode_categorical

    rhs_parts = [t.variable for t in reg.terms if t.categorical is None]
    n = len(data)

    missing: list[str] = []
    for term in reg.terms:
        for v in _term_base_vars(term):
            if v not in data.columns and v not in missing:
                missing.append(v)

    if missing:
        columns: dict[str, np.ndarray] = {}
        if _effective_has_intercept(reg, pooling, panel_info):
            columns["Intercept"] = np.ones(n)
        coords = _predictor_coordinates(reg)
        for term in reg.terms:
            v = term.variable
            if term.categorical is not None and v in data.columns:
                encoded = encode_categorical(term.categorical, data[v].to_numpy())
                for idx, name in enumerate(term.categorical.columns):
                    columns[name] = encoded[:, idx]
            elif term.categorical is not None:
                for name in term.categorical.columns:
                    columns[name] = np.full(n, np.nan)
            elif term.interaction_of is not None:
                product = np.ones(n)
                for part in term.interaction_of:
                    if part in data.columns:
                        product = product * data[part].to_numpy().astype(float)
                    else:
                        product = product * np.nan
                columns[coords[id(term)]] = product
            elif v in data.columns:
                columns[coords[id(term)]] = data[v].to_numpy().astype(float)
            else:
                columns[coords[id(term)]] = np.full(n, np.nan)
        return nw.from_dict(
            {
                c: columns[c]
                for c in get_predictor_columns(
                    reg, pooling=pooling, panel_info=panel_info
                )
            },
            backend=data.implementation,
        )

    if _effective_has_intercept(reg, pooling, panel_info):
        formula_str = " + ".join(rhs_parts) if rhs_parts else "1"
    else:
        formula_str = "0 + " + " + ".join(rhs_parts) if rhs_parts else "0"

    pandas_data = data.to_pandas()
    base_vars = {v for term in reg.terms for v in _term_base_vars(term)}
    numeric_object_kinds = {"complex", "decimal", "floating", "integer"}
    for variable in base_vars & set(pandas_data.columns):
        series = pandas_data[variable]
        if not pd.api.types.is_object_dtype(series.dtype):
            continue
        inferred = pd.api.types.infer_dtype(series, skipna=True)
        if inferred in numeric_object_kinds or inferred == "mixed-integer-float":
            pandas_data[variable] = pd.to_numeric(series)

    dm = patsy.dmatrix(formula_str, data=pandas_data, return_type="dataframe")
    columns = {str(col): dm[col].to_numpy() for col in dm.columns}
    coords = _predictor_coordinates(reg)
    for term in reg.terms:
        if term.categorical is not None:
            encoded = encode_categorical(
                term.categorical, data[term.variable].to_numpy()
            )
            for idx, name in enumerate(term.categorical.columns):
                columns[name] = encoded[:, idx]
            continue
        name = coords[id(term)]
        if name in columns:
            continue
        # Patsy collapses repeated variable names (``X + X``) and does not
        # know transform calls. The likelihood uses the slot resolver, not
        # this frame; the extra column keeps design() aligned with coords.
        if term.interaction_of is not None:
            product = np.ones(n)
            for part in term.interaction_of:
                product = product * pandas_data[part].to_numpy(dtype=float)
            columns[name] = product
        else:
            columns[name] = pandas_data[term.variable].to_numpy(dtype=float)
    return nw.from_dict(
        {
            name: columns[name]
            for name in get_predictor_columns(
                reg, pooling=pooling, panel_info=panel_info
            )
        },
        backend=data.implementation,
    )


def compile_to_pymc(
    spec: Spec,
    data: nw.DataFrame,
    design_matrices: dict[str, nw.DataFrame],
    families: dict[str, str] | None = None,
    panel_info: PanelInfo | None = None,
    pooling: str | dict | None = None,
    latent: set[str] | None = None,
    graph_info: GraphInfo | None = None,
    priors: dict[str, Any] | None = None,
    *,
    generative: bool = False,
    prior_predictive: bool = False,
    initial: Mapping[str, np.ndarray] | None = None,
    policy_plan: Any | None = None,
    policy_scaling: Any | None = None,
    replay_states: Mapping[Any, Any] | None = None,
) -> pm.Model:
    """Compile a structural specification into a generative PyMC model.

    Non-block endogenous variables are emitted as **free random variables**.
    Residual-covariance members are an observed ``MvNormal`` under
    estimation (``generative=False``) or ``Deterministic`` slices of a
    free ``{block}_joint`` RV when ``generative=True`` (``simulate()``).
    The caller should use ``pm.observe()`` to condition on observed data
    for estimation, and ``pm.do()`` on this generative model for
    interventional simulation.

    Downstream equations wire through the upstream free RV (not data
    columns), so ``pm.do()`` naturally propagates interventions through
    the causal chain.

    Parameters
    ----------
    spec : Spec
        Parsed model specification.
    data : nw.DataFrame
        Observed data.
    design_matrices : dict[str, nw.DataFrame]
        Pre-built design matrices keyed by endogenous variable name.
    families : dict[str, str] | None
        Per-variable distribution families. Defaults to ``"gaussian"``
        for all variables.
    panel_info : PanelInfo | None
        Panel metadata for hierarchical models.
    pooling : str | dict | None
        ``"partial"`` for random intercepts. Dict for random slopes.
    latent : set[str] | None
        Endogenous variables with no observed data (deterministic mediators).
    graph_info : GraphInfo | None
        Pre-built graph info. If ``None``, built from *spec*.
    priors : dict[str, Any] | None
        Custom prior configuration mapping parameter names to ``Prior``
        objects from ``pymc_extras``. If ``None``, sensible defaults are
        used. See :func:`pathmc.priors.default_priors` for the full
        list of parameter keys.
    generative : bool
        When True (``simulate()``, ``simulate_params_template()``, and
        predictive ``do()`` on residual-covariance models), residual-covariance
        blocks emit a free joint RV so descendants read realized correlated
        noise. Estimation must leave this False so the observed MvNormal
        likelihood is unchanged.
    prior_predictive : bool
        When True, row-wise residual-block observations use structural centers
        so their prior predictive draws do not depend on measured endogenous
        outcomes. This mode is separate from both fitted and generative models.

    Returns
    -------
    pm.Model
        Compiled PyMC model. Non-block endogenous variables are free RVs;
        residual-block members are an observed ``MvNormal`` (estimation)
        or ``Deterministic`` slices of a free ``{block}_joint`` RV
        (``generative=True``). Use ``pm.observe()`` to condition on data
        before sampling.

    Raises
    ------
    ValueError
        If ``~~`` is used between non-Gaussian variables.
    """
    from pathmc.priors import _ensure_dims, default_priors

    if families is None:
        families = {}
    if latent is None:
        latent = set()

    if priors is None:
        priors = default_priors(spec, families, pooling, latent, panel_info, data=data)

    if graph_info is None:
        from pathmc.graph import build_graph

        graph_info = build_graph(spec, latent=latent)

    _validate_residual_cov_families(spec, families)
    _validate_latent_families(families, latent)

    _validate_basis_capabilities(spec, panel_info)
    _reject_basis_in_residual_blocks(spec)
    if panel_info is not None and _spec_has_categorical(spec):
        raise NotImplementedError(
            "Categorical predictors are not supported in panel models yet. "
            "Fit the categorical effect in a cross-sectional model or encode "
            "the predictor manually."
        )
    categorical_vars = {
        term.variable
        for reg in spec.regressions
        for term in reg.terms
        if term.categorical is not None
    }
    _validate_scan_residual_cov(spec, panel_info, families, latent, data)
    _reject_nan_predictors(data, graph_info, categorical_vars=categorical_vars)

    if policy_plan is not None and not _is_scan_panel(spec, panel_info):
        raise ValueError(_POLICY_REQUIRES_SCAN)

    if _is_scan_panel(spec, panel_info):
        assert panel_info is not None
        return _compile_scan_panel(
            spec=spec,
            data=data,
            design_matrices=design_matrices,
            families=families,
            panel_info=panel_info,
            pooling=pooling,
            latent=latent,
            graph_info=graph_info,
            priors=priors,
            generative=generative,
            coherent=generative
            and not latent
            and all(
                families.get(r.lhs, "gaussian") == "gaussian" for r in spec.regressions
            ),
            initial=initial,
            policy_plan=policy_plan,
            policy_scaling=policy_scaling,
        )

    if initial is not None:
        raise ValueError(
            "initial= applies only to scan-compiled panel models with lag() "
            "terms. Omit initial=, or add lag() and panel=."
        )

    block_vars, blocks = _identify_residual_blocks(spec)

    has_random_intercepts = _has_random_intercepts(pooling)
    slope_vars = _get_slope_vars(pooling)
    by_var_entries = _parse_by_var_pooling(
        pooling, spec, panel_info.unit_columns if panel_info is not None else None
    )
    coef_entries, none_transform_flag = _split_by_var_entries(by_var_entries)
    pooled_by_lhs: dict[str, set[str]] = {}
    for reg_ in spec.regressions:
        term_vars = {t.variable for t in reg_.terms}
        names = {n for n in coef_entries if n in term_vars}
        if names:
            pooled_by_lhs[reg_.lhs] = names

    unit_idx: np.ndarray | None = None

    reg_by_lhs = {r.lhs: r for r in spec.regressions}
    anchors = sign_anchors(spec) if spec.measurements else {}
    flat_excluded = {
        lhs: pooled_by_lhs.get(lhs, set()) | anchors.get(lhs, set())
        for lhs in reg_by_lhs
    }

    coords: dict[str, Any] = {}
    for reg in spec.regressions:
        free_cols = get_free_predictor_columns(
            reg,
            pooling=pooling,
            panel_info=panel_info,
            exclude_variables=flat_excluded[reg.lhs],
        )
        if free_cols:
            coords[f"{reg.lhs}_predictors"] = free_cols
        for term in reg.terms:
            if term.basis is not None:
                from pathmc.basis import get_basis

                basis = get_basis(term.basis.name)
                coords[basis.weights_dim(reg.lhs, term.basis)] = list(
                    range(basis.n_basis(term.basis))
                )
            if term.categorical is not None:
                from pathmc.categorical import coefficient_levels

                coords[f"{reg.lhs}_{term.variable}_levels"] = [
                    str(level) for level in coefficient_levels(term.categorical)
                ]

    if graph_info.residual_pairs:
        coords["rescov_pairs"] = [f"{a} ~~ {b}" for a, b in graph_info.residual_pairs]

    needs_unit_coord = bool(coef_entries) or none_transform_flag or bool(slope_vars)
    if (has_random_intercepts or needs_unit_coord) and panel_info is not None:
        coords["unit"] = panel_info.unit_labels
        unit_idx = _build_unit_index(data, panel_info)

    if coef_entries and panel_info is not None:
        for pname, entry in coef_entries.items():
            if entry["kind"] != "coefficient":
                continue
            entry["dim_idx"], levels = _build_cell_group_index(
                data, panel_info, entry["dims"]
            )
            _warn_missing_by_var_cells(data, entry["dims"], levels, pname)
            for dim_name, level_list in levels.items():
                if dim_name not in coords:
                    coords[dim_name] = level_list

    transform_map = _build_transform_map(spec)
    mu_specs = build_mu_specs(spec, pooling=pooling, panel_info=panel_info)
    _exclude_pooled_from_flat_beta(mu_specs, pooled_by_lhs)

    sparse_data: dict[str, np.ma.MaskedArray] = {}
    for reg in spec.regressions:
        v = reg.lhs
        if v not in latent and v in data.columns:
            vals = np.asarray(data[v].to_numpy(), dtype=float)
            if not generative and not np.isfinite(vals).all():
                sparse_data[v] = np.ma.masked_invalid(vals)

    with pm.Model(coords=coords) as pymc_model:
        import pytensor.tensor as pt

        transform_param_rvs: dict[str, Any] = {}
        # Per-cell transform parameters ("none") are emitted first, with
        # dims enforced so a dim-less user override cannot silently collapse
        # to a shared scalar; the generic emitter below fills in the rest.
        if unit_idx is not None:
            for pname, entry in by_var_entries.items():
                if entry["kind"] == "none_transform" and pname in priors:
                    transform_param_rvs[pname] = _ensure_dims(
                        priors[pname], ("unit",)
                    ).create_variable(pname)

        transform_param_rvs.update(
            _emit_transform_priors(spec, priors, existing=transform_param_rvs)
        )

        if unit_idx is not None:
            for pname, entry in by_var_entries.items():
                if entry["kind"] == "none_transform" and pname in priors:
                    # Expand per-cell values to unsorted data rows.
                    transform_param_rvs[pname] = transform_param_rvs[pname][unit_idx]

        data_vars: dict[str, Any] = {}
        categorical_source_vars = {
            term.variable
            for reg in spec.regressions
            for term in reg.terms
            if term.categorical is not None
        }
        for var in graph_info.topological_order:
            if (
                var in graph_info.exogenous
                and var in data.columns
                and var not in categorical_source_vars
            ):
                data_vars[var] = pm.Data(var, data[var].to_numpy().astype(float))

        basis_states: dict[tuple[str, str, str, str | None], Any] = {}
        basis_data_vars: dict[tuple[str, str, str, str | None], Any] = {}
        from pathmc.basis import DataBasisBinding, get_basis

        basis_bindings: dict[str, DataBasisBinding] = {}

        for reg in spec.regressions:
            for term in reg.terms:
                if (
                    term.basis is None
                    or term.basis.variable not in graph_info.exogenous
                ):
                    continue
                basis = get_basis(term.basis.name)
                if basis.has_data_contract():
                    key = basis.binding_key(reg.lhs, term.basis)
                    stored = None if replay_states is None else replay_states.get(key)
                    state = (
                        basis.freeze_data_state(
                            data[term.basis.variable].to_numpy(), term.basis
                        )
                        if stored is None
                        else stored
                    )
                    columns, _ = basis.build_data(
                        data[term.basis.variable].to_numpy(), term.basis, state=state
                    )
                    data_name = basis.data_name(reg.lhs, term.basis)
                    basis_states[key] = state
                    basis_data_vars[key] = pm.Data(data_name, columns)
                    basis_bindings[data_name] = DataBasisBinding(
                        basis=basis, call=term.basis, state=state
                    )
        pymc_model._pathmc_basis_states = basis_states
        pymc_model._pathmc_data_bases = basis_bindings

        categorical_bases: dict[tuple[str, str], Any] = {}
        categorical_coefficients: dict[tuple[str, str], Any] = {}
        for reg in spec.regressions:
            for term in reg.terms:
                call = term.categorical
                if call is None:
                    continue
                cat_key = (reg.lhs, term.variable)
                indicator_name = f"_cat_{reg.lhs}_{term.variable}"
                indicators = np.column_stack([
                    design_matrices[reg.lhs][column].to_numpy()
                    for column in call.columns
                ])
                categorical_bases[cat_key] = pm.Data(indicator_name, indicators)
                dim = f"{reg.lhs}_{term.variable}_levels"
                beta_name = f"beta_{reg.lhs}_{term.variable}"
                if call.prior == "hierarchical":
                    from pathmc.categorical import (
                        contrast_indices,
                        has_population_mean,
                        sums_to_zero,
                    )

                    sigma = priors[f"sigma_{beta_name}"].create_variable(
                        f"sigma_{beta_name}"
                    )
                    if has_population_mean(reg, call):
                        mu = priors[f"mu_{beta_name}"].create_variable(
                            f"mu_{beta_name}"
                        )
                        categorical_coefficients[cat_key] = pm.Normal(
                            beta_name, mu=mu, sigma=sigma, dims=dim
                        )
                    elif sums_to_zero(reg, call):
                        # One coefficient per level, constrained to sum to zero.
                        # The design holds the non-reference contrasts, so the
                        # linear predictor uses that slice of the full vector.
                        full = pm.ZeroSumNormal(beta_name, sigma=sigma, dims=dim)
                        categorical_coefficients[cat_key] = full[contrast_indices(call)]
                    else:
                        categorical_coefficients[cat_key] = pm.Normal(
                            beta_name, mu=0.0, sigma=sigma, dims=dim
                        )
                else:
                    categorical_coefficients[cat_key] = _ensure_dims(
                        priors[beta_name], dim
                    ).create_variable(beta_name)

        endogenous_rvs: dict[str, Any] = {}
        observed_latent_predictors: dict[str, Any] = {}
        pymc_model._pathmc_observed_latent_predictors = observed_latent_predictors
        # Noise-free structural means on the response scale. Block members resolve
        # endogenous parents from here so a later member cannot fall back to a raw
        # data column, and a discrete parent is not left on the link scale.
        structural_means: dict[str, Any] = {}

        endogenous_names = set(reg_by_lhs)
        block_joint_rvs: set[str] = set()
        unit_factors = unit_variance_factors(spec) if spec.measurements else set()
        _reject_unit_variance_pairs(graph_info, unit_factors)
        scales = (
            FactorScales(factor_anchors(spec), priors) if spec.measurements else None
        )
        rescaled = rescaled_equations(spec) if spec.measurements else set()
        structures: list[Any] = [LKJResidual()] * len(blocks)
        latent_blocks: set[int] = set()
        shared_cause: SharedCauseResidual | None = None
        if graph_info.residual_pairs:
            shared_cause = emit_shared_cause(graph_info.residual_pairs, priors, scales)
            for pair_block in graph_info.pair_blocks:
                if pair_block & latent:
                    latent_blocks.add(len(blocks))
                structures.append(shared_cause)
                blocks.append(pair_block)
        # Latent blocks are always free joints; only observed members may be
        # read from data columns by estimation means.
        block_vars = set().union(*blocks) if blocks else set()
        observed_block_vars = block_vars - latent
        factor_rvs: dict[str, Any] = {}
        if scales is not None:
            _bind_sign_anchors(mu_specs, anchors, scales)
            scales.emit_reported_scales()
            factor_rvs, factor_joints = _emit_exogenous_factors(
                graph_info, scales, len(data)
            )
            block_joint_rvs |= factor_joints
        endogenous_rvs.update(factor_rvs)
        structural_means.update(factor_rvs)

        var_to_block_idx: dict[str, int] = {}
        for idx, block in enumerate(blocks):
            for v in block:
                var_to_block_idx[v] = idx
        residual_joints: dict[int, Any] = {}
        member_likelihood_mu: dict[int, dict[str, Any]] = {
            i: {} for i in range(len(blocks))
        }

        for var in graph_info.topological_order:
            if var not in reg_by_lhs:
                continue

            if var in block_vars:
                bidx = var_to_block_idx[var]
                # An exogenous member has no residual. Leave the block
                # uncompiled; falsify()/identify() reject it further up.
                if not blocks[bidx] <= endogenous_names:
                    continue
                joint, joint_name = _compile_block_member(
                    var,
                    blocks[bidx],
                    data,
                    mu_specs,
                    data_vars,
                    endogenous_rvs,
                    structural_means,
                    member_likelihood_mu[bidx],
                    transform_map,
                    transform_param_rvs,
                    panel_info,
                    priors,
                    categorical_bases,
                    categorical_coefficients,
                    observed_block_vars,
                    sparse_data,
                    residual_joints.get(bidx),
                    generative=generative or bidx in latent_blocks,
                    prior_predictive=prior_predictive,
                    endogenous_names=endogenous_names,
                    structure=structures[bidx],
                    scales=scales,
                    rescaled=rescaled,
                )
                if joint is not None:
                    residual_joints[bidx] = joint
                if joint_name is not None:
                    block_joint_rvs.add(joint_name)
                continue

            reg = reg_by_lhs[var]
            family = families.get(var, "gaussian")
            free_cols = get_free_predictor_columns(
                reg,
                pooling=pooling,
                panel_info=panel_info,
                exclude_variables=flat_excluded[var],
            )

            beta = None
            if free_cols:
                beta = _create_beta(var, free_cols, priors, scales, rescaled)

            resolver_gen = _make_cross_sectional_resolver(
                data,
                data_vars,
                endogenous_rvs,
                transform_map,
                transform_param_rvs,
                panel_info,
                lhs=var,
                priors=priors,
                basis_states=basis_states,
                basis_data_vars=basis_data_vars,
                block_vars=observed_block_vars,
                prefer_observed_block_members=False,
                categorical_bases=categorical_bases,
                categorical_coefficients=categorical_coefficients,
            )
            mu_gen = build_mu(mu_specs[var], resolver_gen, beta, pt.zeros(len(data)))

            observed_block_parents = not generative and _references_block_members(
                mu_specs[var], observed_block_vars
            )
            if observed_block_parents:
                resolver_est = _make_cross_sectional_resolver(
                    data,
                    data_vars,
                    endogenous_rvs,
                    transform_map,
                    transform_param_rvs,
                    panel_info,
                    lhs=var,
                    priors=priors,
                    basis_states=basis_states,
                    basis_data_vars=basis_data_vars,
                    block_vars=observed_block_vars,
                    prefer_observed_block_members=True,
                    categorical_bases=categorical_bases,
                    categorical_coefficients=categorical_coefficients,
                )
                mu_est = build_mu(
                    mu_specs[var], resolver_est, beta, pt.zeros(len(data))
                )
            else:
                mu_est = mu_gen

            if (
                has_random_intercepts
                and panel_info is not None
                and unit_idx is not None
            ):
                ri = _compile_random_intercept(var, unit_idx, priors)
                mu_gen = mu_gen + ri
                mu_est = mu_est + ri

            if slope_vars and panel_info is not None and unit_idx is not None:
                rs = _compile_random_slopes(
                    reg, slope_vars, data_vars, unit_idx, priors
                )
                mu_gen = mu_gen + rs
                mu_est = mu_est + rs

            if pooled_by_lhs.get(var):
                assert unit_idx is not None, "by_var pooling requires a unit index"
                contribution = _compile_by_var_coefficients(
                    reg,
                    {n: coef_entries[n] for n in sorted(pooled_by_lhs[var])},
                    data_vars,
                    unit_idx,
                    priors,
                )
                mu_gen = mu_gen + contribution
                mu_est = mu_est + contribution

            mu_det = pm.Deterministic(f"mu_{var}", mu_gen)
            if family in ("bernoulli", "poisson", "negbinomial"):
                structural_means[var] = pm.Deterministic(
                    f"pathmc_resp_{var}",
                    _response_structural_mean(mu_det, family),
                )
            else:
                structural_means[var] = mu_det

            is_factor = scales is not None and var in scales.latent_factors
            if var in latent and family != "latent_normal" and not is_factor:
                if observed_block_parents:
                    # Descendants read this measured-block expression. Keep its
                    # identity for interventions without claiming a PyMC name.
                    observed_latent_predictors[var] = mu_est
                else:
                    mu_est = mu_det

            if scales is not None and is_factor:
                # The unit-variance disturbance is the free RV; the factor is
                # its mean plus the disturbance on the reported scale.
                disturbance = pm.Normal(f"{var}_z", mu=0.0, sigma=1.0, shape=len(data))
                block_joint_rvs.add(f"{var}_z")
                rv = pm.Deterministic(var, mu_est + scales.scale(var) * disturbance)
            else:
                rv = _emit_free_rv(var, mu_est, family, latent, sparse_data, priors)
            if family in ("bernoulli", "poisson", "negbinomial"):
                endogenous_rvs[var] = pt.cast(rv, "float64")
            else:
                endogenous_rvs[var] = rv

        if shared_cause is not None:
            emit_rescov_corr(shared_cause, scales)

    pymc_model._pathmc_block_joint_rvs = block_joint_rvs
    if scales is not None:
        pymc_model._pathmc_scale_layout = scale_layout(
            scales, rescaled, pymc_model.coords, graph_info
        )
    pymc_model._pathmc_categorical_vars = categorical_source_vars
    pymc_model._pathmc_sparse_outcomes = tuple(sparse_data)
    pymc_model._pathmc_unconditioned_outcomes = generative
    return pymc_model


# ---------------------------------------------------------------------------
# Helpers: unified mu construction (shared by cross-sectional and scan paths)
# ---------------------------------------------------------------------------


def build_mu(
    mu_spec: MuSpec,
    resolver: Callable[[PredictorSlot], Any],
    beta: Any | None,
    zero: Any,
) -> Any:
    """Build a linear predictor from a ``MuSpec`` and a resolver.

    The shared coefficient loop handles free/fixed indexing and
    intercept logic.  The path-specific *resolver* maps each
    non-intercept ``PredictorSlot`` to its tensor value.

    Parameters
    ----------
    mu_spec : MuSpec
        Symbolic linear predictor description.
    resolver : Callable[[PredictorSlot], Any]
        Maps a ``PredictorSlot`` to a tensor variable.
    beta : Any | None
        Free coefficient vector (indexed for free slots).  ``None``
        when all coefficients are fixed.
    zero : Any
        Initial accumulator (e.g. ``pt.zeros(n_obs)``).

    Returns
    -------
    Any
        PyTensor expression for the linear predictor.
    """
    mu = zero
    free_idx = 0

    for slot in mu_spec.slots:
        # Basis and categorical slots are handled first, before any
        # coefficient bookkeeping: the resolver returns their full
        # owned-coefficient contribution, and we must not advance
        # ``free_idx`` (which is aligned with ``beta``, sized by
        # ``get_free_predictor_columns`` and excludes both slot kinds).
        if slot.kind in ("basis", "categorical"):
            mu = mu + resolver(slot)
            continue

        if slot.coeff_type == "fixed":
            coef: Any = slot.coeff_value
        else:
            assert beta is not None
            coef = beta[free_idx]
            free_idx += 1

        if slot.kind == "intercept":
            mu = mu + coef
        else:
            tensor = resolver(slot)
            mu = mu + coef * tensor

    return mu


def _predictor_names_in_mu_spec(mu_spec: MuSpec) -> list[str]:
    """Return predictor variable names referenced by *mu_spec* slots."""
    names: list[str] = []
    for slot in mu_spec.slots:
        if slot.kind == "plain" and slot.name is not None:
            names.append(slot.name)
        elif slot.kind == "interaction" and slot.interaction_parts is not None:
            names.extend(slot.interaction_parts)
        elif slot.kind == "lag" and slot.lag_of is not None:
            names.append(slot.lag_of)
        elif slot.kind == "transform" and slot.transform is not None:
            names.append(_get_adstock_input(slot.transform))
        elif slot.kind == "basis" and slot.name is not None:
            names.append(slot.name)
        elif slot.kind == "categorical" and slot.name is not None:
            names.append(slot.name)
    return names


def _references_block_members(mu_spec: MuSpec, block_vars: set[str]) -> bool:
    """Return True if any predictor slot references a residual-block member."""
    if not block_vars:
        return False
    return any(name in block_vars for name in _predictor_names_in_mu_spec(mu_spec))


def _make_cross_sectional_resolver(
    data: nw.DataFrame,
    data_vars: dict[str, Any],
    endogenous_rvs: dict[str, Any],
    transform_map: dict[str, TransformCall],
    transform_param_rvs: dict[str, Any],
    panel_info: PanelInfo | None,
    lhs: str | None = None,
    priors: dict[str, Any] | None = None,
    basis_states: dict[tuple[str, str, str, str | None], Any] | None = None,
    basis_data_vars: dict[tuple[str, str, str, str | None], Any] | None = None,
    *,
    block_vars: set[str] | None = None,
    prefer_observed_block_members: bool = False,
    categorical_bases: dict[tuple[str, str], Any] | None = None,
    categorical_coefficients: dict[tuple[str, str], Any] | None = None,
) -> Callable[[PredictorSlot], Any]:
    """Create a resolver for cross-sectional mu construction.

    Resolves tensors through ``pm.Data`` for exogenous inputs and
    upstream free RVs for endogenous inputs, enabling ``pm.do()``
    propagation. ``lhs`` and ``priors`` are required to resolve basis
    slots (which need equation context for their owned coefficients).

    When *prefer_observed_block_members* is True, block-member names are
    removed from the endogenous-RV map passed to resolution (including
    transform chains and interaction products) so downstream likelihoods
    wire through observed data columns.  ``mu_{var}`` deterministics
    (built with ``prefer_observed_block_members=False``) retain structural
    means for ``pm.do()``.
    """
    import pytensor.tensor as pt

    block_member_set = block_vars or set()
    active_endogenous = endogenous_rvs
    if prefer_observed_block_members and block_member_set:
        active_endogenous = {
            name: tensor
            for name, tensor in endogenous_rvs.items()
            if name not in block_member_set
        }

    def _resolve_var(name: str) -> Any:
        if name in active_endogenous:
            return active_endogenous[name]
        if name in data_vars:
            return data_vars[name]
        return pt.as_tensor_variable(data[name].to_numpy().astype(float))

    def resolve(slot: PredictorSlot) -> Any:
        if slot.kind == "categorical":
            assert lhs is not None
            assert categorical_bases is not None
            assert categorical_coefficients is not None
            cat_key = (lhs, slot.name)
            return categorical_bases[cat_key] @ categorical_coefficients[cat_key]
        if slot.kind == "basis":
            assert slot.basis is not None
            assert lhs is not None and priors is not None, (
                "Basis slot requires lhs and priors in the resolver."
            )
            from pathmc.basis import get_basis

            x = _resolve_var(slot.name)[:, None]
            basis = get_basis(slot.basis.name)
            key = basis.binding_key(lhs, slot.basis)
            if basis_data_vars is not None and key in basis_data_vars:
                return basis.contribution(
                    basis_data_vars[key],
                    (basis_states or {}).get(key),
                    lhs=lhs,
                    call=slot.basis,
                    priors=priors,
                )
            return basis.assemble_graph(
                x,
                lhs=lhs,
                call=slot.basis,
                priors=priors,
                state=(basis_states or {}).get(key),
            )
        if slot.kind == "transform":
            assert slot.transform is not None
            tc = transform_map[_transform_map_key(slot.transform)]
            return _apply_transform_chain(
                tc,
                data,
                transform_param_rvs,
                panel_info=panel_info,
                data_vars=data_vars,
                endogenous_rvs=active_endogenous,
            )
        if slot.kind == "interaction":
            assert slot.interaction_parts is not None
            product = _resolve_var(slot.interaction_parts[0])
            for part in slot.interaction_parts[1:]:
                product = product * _resolve_var(part)
            return product
        return _resolve_var(slot.name)

    return resolve


def _make_scan_resolver(
    exog_t: dict[str, Any],
    new_endo: dict[str, Any],
    prev_endo: dict[str, Any],
    prev_exog: dict[str, Any],
    transform_map: dict[str, TransformCall],
    ns_map: dict[str, Any],
    prev_adstock: dict[str, Any],
    next_adstock: dict[str, Any],
    current_transform: dict[str, Any],
    n_units: int,
) -> Callable[[PredictorSlot], Any]:
    """Create a resolver for scan-panel mu construction.

    Resolves tensors from per-step scan arguments: current-step
    exogenous slices, already-computed endogenous values, and
    previous-step carry state for lags.

    Stateful transforms read *prev_adstock* and write the next carry
    into *next_adstock*. *current_transform* caches this timestep's
    value, keyed by the transform call, so the same call shared by
    several equations advances once and every equation sees that value.
    Distinct calls on the same source column keep separate state.
    """
    import pytensor.tensor as pt

    def _resolve_var(name: str) -> Any:
        if name in new_endo:
            return new_endo[name]
        if name in exog_t:
            return exog_t[name]
        return pt.zeros(n_units)

    def resolve(slot: PredictorSlot) -> Any:
        if slot.kind == "basis":
            raise NotImplementedError(
                "Basis terms are not supported in panel/scan models yet. "
                "Use a cross-sectional model or remove the basis term."
            )
        if slot.kind == "transform":
            # A later equation must not step state already advanced by
            # an earlier equation in this same timestep. Distinct calls
            # on the same column are not that shared state.
            assert slot.transform is not None
            key = _transform_map_key(slot.transform)
            if key in current_transform:
                return current_transform[key]
            tc = transform_map[key]
            inp_name = _get_adstock_input(tc)
            raw = _resolve_var(inp_name)
            transformed, updated = _apply_step_transform(
                tc, raw, prev_adstock, ns_map, key
            )
            if _has_adstock(tc):
                next_adstock[key] = updated[key]
            current_transform[key] = transformed
            return transformed
        if slot.kind == "interaction":
            assert slot.interaction_parts is not None
            product = _resolve_var(slot.interaction_parts[0])
            for part in slot.interaction_parts[1:]:
                product = product * _resolve_var(part)
            return product
        if slot.kind == "lag":
            base_var = slot.lag_of
            if base_var is not None:
                if base_var in prev_endo:
                    return prev_endo[base_var]
                if base_var in prev_exog:
                    return prev_exog[base_var]
            return pt.zeros(n_units)
        return _resolve_var(slot.name)

    return resolve


# ---------------------------------------------------------------------------
# Helpers: pooling / random effects (continued)
# ---------------------------------------------------------------------------


def _parse_by_var_pooling(
    pooling: str | dict | None,
    spec: Spec | None = None,
    unit_columns: tuple[str, ...] | None = None,
    *,
    require_panel: bool = True,
) -> dict[str, dict[str, Any]]:
    """Validate and normalize ``pooling["by_var"]``.

    Returns a mapping from variable name to a normalized entry:

    - ``{"kind": "coefficient", "dims": (...), "key": "geo"}`` --
      hierarchical coefficient pooled over the requested panel dims
      (``dim_idx`` is filled in later by the compiler once data is at hand).
    - ``{"kind": "none_coefficient"}`` -- unpooled per-cell coefficient.
    - ``{"kind": "none_transform"}`` -- unpooled per-cell transform parameter.

    Parameters
    ----------
    pooling : str | dict | None
        Pooling specification; only ``pooling["by_var"]`` is read.
    spec : Spec | None
        Parsed specification, used to resolve which names are predictors
        vs transform parameters and to validate the entries.
    unit_columns : tuple[str, ...] | None
        The panel dimension columns. ``None`` means the dims cannot be
        checked here (compile time will validate them against the panel).
    require_panel : bool
        When True (the compiler paths), a non-empty ``by_var`` without
        *unit_columns* raises immediately. Priors registration passes
        False so defaults can be built before the panel is validated.
    """
    if not (isinstance(pooling, dict) and pooling.get("by_var")):
        return {}

    if unit_columns is None and require_panel:
        raise ValueError(
            "pooling['by_var'] requires a panel model. Pass "
            "panel={'unit': ..., 'time': ...} with the columns named in "
            "the by_var entries."
        )

    by_var = pooling["by_var"]
    if not isinstance(by_var, dict):
        raise ValueError(
            f"pooling['by_var'] must be a dict mapping variable names to "
            f"pooling specs, got {type(by_var).__name__}."
        )

    free_predictors: set[str] = set()
    fixed_predictors: set[str] = set()
    transform_leaves: set[str] = set()
    lhs_vars: set[str] = set()
    users: dict[str, list[str]] = {}
    transform_params: set[str] = set()
    if spec is not None:
        lhs_vars = {reg.lhs for reg in spec.regressions}
        for reg in spec.regressions:
            for t in reg.terms:
                if t.basis is not None:
                    continue
                if t.fixed_value is not None:
                    fixed_predictors.add(t.variable)
                else:
                    free_predictors.add(t.variable)
                    users.setdefault(t.variable, []).append(reg.lhs)
                if t.transform is not None:
                    transform_leaves.add(t.variable)
        transform_params = _collect_transform_param_names(spec)

    parsed: dict[str, dict[str, Any]] = {}
    for name, entry in by_var.items():
        if name in lhs_vars:
            raise ValueError(
                f"by_var entry '{name}' is an endogenous variable (the LHS of "
                f"a regression). by_var pooling applies to predictors and "
                f"transform parameters only; endogenous predictors are not "
                f"supported. Valid predictor names: {sorted(free_predictors)}."
            )
        if name in fixed_predictors:
            raise ValueError(
                f"by_var entry '{name}' has a fixed coefficient in the formula "
                f"(e.g. '1*{name}'). Fixed-coefficient terms cannot be pooled; "
                f"remove the fixed value or drop the by_var entry."
            )

        eq_users = users.get(name, [])
        if len(eq_users) > 1:
            raise ValueError(
                f"Predictor '{name}' appears in multiple equations "
                f"{sorted(set(eq_users))}. by_var pooling currently requires "
                f"each pooled predictor to appear in exactly one equation so "
                f"that its RV names stay unambiguous."
            )
        if name in transform_leaves:
            raise ValueError(
                f"by_var coefficient pooling is not supported for '{name}' "
                f"because it appears as a transformed term "
                f"(e.g. {name}(...) or a transform over {name}). Pooling its "
                f"raw column would bypass the transform. To express the MMM "
                f"pattern, pool the transform parameters instead (e.g. "
                f'"theta_{name}": "none" for one decay per cell), or pool an '
                f"untransformed predictor."
            )

        if isinstance(entry, str):
            if entry != "none":
                raise ValueError(
                    f"by_var entry for '{name}' must be \"none\" or "
                    f"a dict like {{'coefficient': dims}}, got {entry!r}."
                )
            if name in transform_params:
                parsed[name] = {"kind": "none_transform"}
            elif name in free_predictors:
                parsed[name] = {"kind": "none_coefficient"}
            else:
                raise ValueError(
                    f"Unknown by_var name '{name}'. Valid names are predictor "
                    f"variables {sorted(free_predictors)} or transform parameter "
                    f"names {sorted(transform_params)}."
                )
            continue

        if not (isinstance(entry, dict) and set(entry) == {"coefficient"}):
            raise ValueError(
                f"by_var entry for '{name}' must be \"none\" or a dict like "
                f"{{'coefficient': dims}} where dims names panel dimensions, "
                f"got {entry!r}."
            )
        raw_dims = entry["coefficient"]
        if isinstance(raw_dims, str):
            dims = (raw_dims,)
        elif isinstance(raw_dims, (tuple, list)):
            dims = tuple(raw_dims)
        else:
            raise ValueError(
                f"by_var coefficient dims for '{name}' must be a dim name or a "
                f"tuple of dim names, got {raw_dims!r}."
            )
        if not dims:
            raise ValueError(
                f"by_var coefficient dims for '{name}' must name at least one "
                f"panel dimension."
            )
        bad_types = [d for d in dims if not isinstance(d, str)]
        if bad_types:
            raise ValueError(
                f"by_var coefficient dims for '{name}' must all be strings, "
                f"got {bad_types!r}."
            )
        if len(set(dims)) != len(dims):
            raise ValueError(
                f"by_var coefficient dims for '{name}' contain duplicates: {dims}."
            )
        if unit_columns is not None:
            unknown = [d for d in dims if d not in unit_columns]
            if unknown:
                raise ValueError(
                    f"Unknown panel dimension(s) {unknown} in the by_var entry "
                    f"for '{name}'. Valid dimensions are the panel['unit'] "
                    f"columns: {list(unit_columns)}."
                )
        if name not in free_predictors:
            raise ValueError(
                f"by_var coefficient pooling applies to predictor variables, "
                f"but '{name}' is not a free predictor in this spec. Valid "
                f"predictor names: {sorted(free_predictors)}; transform "
                f'parameters accept only "none".'
            )
        generated = {
            f"beta_{name}",
            f"mu_{name}_{'_'.join(dims)}",
            f"sigma_{name}_{'_'.join(dims)}",
        }
        collisions = sorted(generated & transform_params)
        if collisions:
            raise ValueError(
                f"by_var entry for '{name}' would generate RV name(s) "
                f"{collisions} that collide with transform parameter name(s) "
                f"in the spec. Rename the transform parameter or the predictor."
            )
        parsed[name] = {
            "kind": "coefficient",
            "dims": dims,
            "key": "_".join(dims),
        }
    return parsed


def _collect_transform_param_names(spec: Spec) -> set[str]:
    """Collect every user-chosen transform parameter name in *spec*."""
    names: set[str] = set()

    def _walk(tc: TransformCall) -> None:
        if isinstance(tc.input_expr, TransformCall):
            _walk(tc.input_expr)
        names.update(tc.params.values())

    for reg in spec.regressions:
        for term in reg.terms:
            if term.transform is not None:
                _walk(term.transform)
    return names


def _warn_missing_by_var_cells(
    data: nw.DataFrame,
    dims: tuple[str, ...],
    levels: dict[str, list[Any]],
    var_name: str,
) -> None:
    """Warn when a rank-N hyperprior grid has cells with no observed units."""
    import itertools
    import warnings

    observed = {
        tuple(row[d] for d in dims)
        for row in data.select(dims).unique().iter_rows(named=True)
    }
    all_cells = set(itertools.product(*(levels[d] for d in dims)))
    missing = sorted(all_cells - observed)
    if not missing:
        return
    shown = ", ".join(str(cell) for cell in missing[:5])
    more = f" (and {len(missing) - 5} more)" if len(missing) > 5 else ""
    warnings.warn(
        f"by_var coefficient pooling for '{var_name}' over {dims} leaves "
        f"hyperprior cell(s) {shown}{more} without observed units; those "
        "cells sample from the prior and appear in the posterior as if "
        "estimated. Add rows for the missing combinations or pool over a "
        "dimension with full coverage.",
        UserWarning,
        stacklevel=4,
    )


def _build_cell_group_index(
    data: nw.DataFrame,
    panel_info: PanelInfo,
    dims: tuple[str, ...],
) -> tuple[tuple[np.ndarray, ...], dict[str, list[Any]]]:
    """Map each panel cell to per-dim indices for dim-subset pooling.

    Returns ``(dim_idx, levels)`` where *dim_idx* is a tuple of index
    arrays (one per dim in *dims*), each aligned with
    ``panel_info.unit_labels``, suitable for advanced indexing into a
    rank-N hyperprior tensor.
    """
    cols = [panel_info.unit] + [d for d in dims if d != panel_info.unit]
    combos = data.select(cols).unique(maintain_order=True)
    labels = combos[panel_info.unit].to_list()
    dim_values = [combos[d].to_list() for d in dims]
    label_to_vals = {
        lab: tuple(vals[i] for vals in dim_values) for i, lab in enumerate(labels)
    }

    levels = {d: sorted(data[d].unique().to_list()) for d in dims}
    level_idx = {d: {v: i for i, v in enumerate(levels[d])} for d in dims}

    dim_idx_arrays = [
        np.empty(len(panel_info.unit_labels), dtype=np.int64) for _ in dims
    ]
    for ci, lab in enumerate(panel_info.unit_labels):
        if lab not in label_to_vals:
            raise ValueError(
                f"Panel unit {lab!r} has no rows in the data; cannot derive "
                f"its ({', '.join(dims)}) group membership for by_var pooling."
            )
        vals = label_to_vals[lab]
        for di, d in enumerate(dims):
            dim_idx_arrays[di][ci] = level_idx[d][vals[di]]
    return tuple(dim_idx_arrays), levels


def _index_hyperprior(mu_hp: Any, dim_idx: tuple[np.ndarray, ...]) -> Any:
    """Index a rank-N hyperprior with per-dim unit index arrays."""
    if len(dim_idx) > 1:
        return mu_hp[dim_idx]
    return mu_hp[dim_idx[0]]


def _exclude_pooled_from_flat_beta(
    mu_specs: dict[str, MuSpec],
    pooled_by_lhs: dict[str, set[str]],
) -> dict[str, MuSpec]:
    """Zero out flat-beta slots replaced by ``by_var`` coefficients.

    Replaces ``mu_specs[lhs]`` with ``dataclasses.replace`` copies (the
    dict is mutated; the original ``MuSpec`` objects are not). The
    hierarchical contribution is added separately by the compiler,
    mirroring how random slopes bypass the flat beta vector.
    """
    for lhs, names in pooled_by_lhs.items():
        if not names:
            continue
        mu_spec = mu_specs[lhs]
        new_slots = [
            replace(s, coeff_type="fixed", coeff_value=0.0)
            if s.coeff_type == "free" and s.kind != "intercept" and s.name in names
            else s
            for s in mu_spec.slots
        ]
        mu_specs[lhs] = replace(mu_spec, slots=new_slots)
    return mu_specs


def _compile_by_var_coefficients(
    reg: Regression,
    entries: dict[str, dict[str, Any]],
    data_vars: dict[str, Any],
    unit_idx: np.ndarray,
    priors: dict[str, Any],
) -> Any:
    """Emit per-cell coefficients from ``by_var`` entries for one equation.

    Mirrors :func:`_compile_random_slopes`: uses the symbolic ``pm.Data``
    variables so ``pm.do()`` interventions propagate through the terms.
    """
    from pathmc.priors import _ensure_dims

    contribution = 0
    term_variables = {t.variable for t in reg.terms}
    for name, entry in entries.items():
        if name not in term_variables:
            continue
        if entry["kind"] == "coefficient":
            key = entry["key"]
            mu_hp = _ensure_dims(
                priors[f"mu_{name}_{key}"], entry["dims"]
            ).create_variable(f"mu_{name}_{key}")
            sigma_hp = priors[f"sigma_{name}_{key}"].create_variable(
                f"sigma_{name}_{key}"
            )
            beta = pm.Normal(
                f"beta_{name}",
                mu=_index_hyperprior(mu_hp, entry["dim_idx"]),
                sigma=sigma_hp,
                dims="unit",
            )
        else:
            beta = _ensure_dims(priors[f"beta_{name}"], ("unit",)).create_variable(
                f"beta_{name}"
            )
        contribution = contribution + beta[unit_idx] * data_vars[name]
    return contribution


def _split_by_var_entries(
    by_var_entries: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Split normalized by_var entries into coefficient entries plus a flag.

    Returns ``(coefficient_entries, needs_transform_indexing)`` where the
    flag is True when any ``"none"`` transform parameter must be indexed
    per cell (cross-sectional path only).
    """
    coef_entries = {
        n: e for n, e in by_var_entries.items() if e["kind"] != "none_transform"
    }
    needs_indexing = any(e["kind"] == "none_transform" for e in by_var_entries.values())
    return coef_entries, needs_indexing


def _emit_transform_priors(
    spec: Spec,
    priors: dict[str, Any] | None = None,
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit PyMC priors for all transform parameters. Returns name->RV mapping.

    Names already present in *existing* are skipped, so callers can
    pre-create RVs with custom dims.
    """
    emitted: dict[str, Any] = dict(existing) if existing else {}
    for reg in spec.regressions:
        for term in reg.terms:
            if term.transform is not None:
                _emit_transform_call_priors(term.transform, emitted, priors)
    return emitted


def _build_unit_index(data: nw.DataFrame, panel_info: PanelInfo) -> np.ndarray:
    """Map each row to an integer unit index."""
    label_to_idx = {label: i for i, label in enumerate(panel_info.unit_labels)}
    units = data[panel_info.unit].to_numpy()
    try:
        return np.array([label_to_idx[u] for u in units])
    except KeyError as exc:
        raise ValueError(
            f"Panel unit column '{panel_info.unit}' contains a value "
            f"({exc.args[0]!r}) that is not among the known unit labels. "
            f"This usually means a null/NaN unit id. Drop rows with missing "
            f"unit identifiers before fitting."
        ) from exc


def _noncentered_unit_effect(
    name: str,
    mu: Any,
    sigma: Any,
    *,
    mu_name: str,
    sigma_name: str,
) -> Any:
    """Unit-level effect outside the centered funnel.

    ``Normal(mu, sigma)`` makes the sampler walk a funnel when the group
    scale is weakly informed, which is the usual partial-pooling posterior.
    The free parameter is a unit-normal offset. ``name`` stays the centered
    effect so posterior tables and ``simulate(params=)`` keep that key.
    """
    offset_name = f"{name}_offset"
    offset = pm.Normal(offset_name, mu=0.0, sigma=1.0, dims="unit")
    centered = pm.Deterministic(name, mu + sigma * offset, dims="unit")
    model = pm.modelcontext(None)
    mapping = getattr(model, "_pathmc_noncentered", None)
    if mapping is None:
        mapping = {}
        model._pathmc_noncentered = mapping
    mapping[name] = (offset_name, mu_name, sigma_name)
    return centered


def _compile_random_intercept(
    var: str,
    unit_idx: np.ndarray,
    priors: dict[str, Any],
) -> Any:
    """Emit hierarchical random intercept for *var*, return alpha[unit_idx]."""
    mu_name = f"mu_alpha_{var}"
    sigma_name = f"sigma_alpha_{var}"
    mu_alpha = priors[mu_name].create_variable(mu_name)
    sigma_alpha = priors[sigma_name].create_variable(sigma_name)
    alpha = _noncentered_unit_effect(
        f"alpha_{var}",
        mu_alpha,
        sigma_alpha,
        mu_name=mu_name,
        sigma_name=sigma_name,
    )
    return alpha[unit_idx]


def _compile_random_slopes(
    reg: Regression,
    slope_vars: list[str],
    data_vars: dict[str, Any],
    unit_idx: np.ndarray,
    priors: dict[str, Any],
) -> Any:
    """Emit hierarchical random slopes for specified predictors.

    Uses the symbolic ``pm.Data`` variables so that ``pm.do()``
    interventions propagate through the random slope terms.
    """
    contribution = 0
    term_variables = {t.variable for t in reg.terms}
    for svar in slope_vars:
        if svar not in term_variables:
            continue
        mu_name = f"mu_slope_{reg.lhs}_{svar}"
        sigma_name = f"sigma_slope_{reg.lhs}_{svar}"
        mu_slope = priors[mu_name].create_variable(mu_name)
        sigma_slope = priors[sigma_name].create_variable(sigma_name)
        slope = _noncentered_unit_effect(
            f"slope_{reg.lhs}_{svar}",
            mu_slope,
            sigma_slope,
            mu_name=mu_name,
            sigma_name=sigma_name,
        )
        x_symbolic = data_vars[svar]
        contribution = contribution + slope[unit_idx] * x_symbolic
    return contribution


# ---------------------------------------------------------------------------
# Helpers: residual blocks (MvNormal with LKJ)
# ---------------------------------------------------------------------------


def _compile_block_member(
    var: str,
    block: set[str],
    data: nw.DataFrame,
    mu_specs: dict[str, MuSpec],
    data_vars: dict[str, Any],
    endogenous_rvs: dict[str, Any],
    structural_means: dict[str, Any],
    member_means: dict[str, Any],
    transform_map: dict[str, TransformCall],
    transform_param_rvs: dict[str, Any],
    panel_info: PanelInfo | None,
    priors: dict[str, Any] | None,
    categorical_bases: dict[tuple[str, str], Any] | None,
    categorical_coefficients: dict[tuple[str, str], Any] | None,
    all_block_vars: set[str],
    sparse_data: dict[str, np.ma.MaskedArray],
    residual_joint: Any | None,
    *,
    generative: bool,
    prior_predictive: bool,
    endogenous_names: set[str],
    structure: Any | None = None,
    scales: FactorScales | None = None,
    rescaled: set[str] | None = None,
) -> tuple[Any | None, str | None]:
    """Compile one residual-block member after its endogenous parents exist.

    ``mu_{var}`` is the noise-free structural mean: endogenous parents resolve
    to their structural means, never to a raw data column. On the generative
    path the named member is that equation evaluated at realized parents plus
    the member's own slice of a zero-mean joint. Estimation centers the
    observed joint on predictor values, using observed/imputed outcomes as
    parents. Prior-predictive compilation uses structural centers so its draws
    remain independent of measured endogenous outcomes.

    Returns the generative joint (existing or newly created) and the joint
    name when this call created it.
    """
    import pytensor.tensor as pt

    if structure is None:
        structure = LKJResidual()
    missing = [
        name
        for name in _predictor_names_in_mu_spec(mu_specs[var])
        if name in endogenous_names and name not in structural_means
    ]
    if missing:
        listed = ", ".join(sorted(missing))
        raise RuntimeError(
            f"Cannot compile '{var}': endogenous parent(s) {listed} are not "
            "compiled yet. Residual-block members must be compiled after their "
            "endogenous parents; this is an internal ordering bug."
        )

    ms = mu_specs[var]
    has_free = any(s.coeff_type == "free" for s in ms.slots)
    beta = None
    if has_free:
        cols = list(pm.modelcontext(None).coords[f"{var}_predictors"])
        beta = _create_beta(var, cols, priors, scales, rescaled or set())

    def _mean(
        endogenous_map: dict[str, Any],
        *,
        observed_block_parents: bool = False,
        observed_blocks: set[str] | None = None,
    ) -> Any:
        resolver = _make_cross_sectional_resolver(
            data,
            data_vars,
            endogenous_map,
            transform_map,
            transform_param_rvs,
            panel_info,
            lhs=var,
            priors=priors,
            block_vars=(all_block_vars if observed_blocks is None else observed_blocks),
            prefer_observed_block_members=observed_block_parents,
            categorical_bases=categorical_bases,
            categorical_coefficients=categorical_coefficients,
        )
        return build_mu(mu_specs[var], resolver, beta, pt.zeros(len(data)))

    mu_det = pm.Deterministic(f"mu_{var}", _mean(structural_means))
    structural_means[var] = mu_det
    block_sorted = sorted(block)
    joint = residual_joint
    created_name: str | None = None
    if generative:
        if joint is None:
            zeros = {name: pt.zeros(len(data)) for name in block_sorted}
            joint = structure.emit(block_sorted, zeros, {}, priors, observed=False)
            created_name = str(joint.name)
        draw = joint[:, block_sorted.index(var)]
        if scales is not None and var in scales.latent_factors:
            draw = scales.scale(var) * draw
        endogenous_rvs[var] = pm.Deterministic(var, _mean(endogenous_rvs) + draw)
    else:
        endogenous_rvs[var] = mu_det
        if prior_predictive:
            member_means[var] = mu_det
        else:
            estimation_parents = dict(endogenous_rvs)
            predictors = _predictor_names_in_mu_spec(ms)
            _reject_incomplete_parent_in_block(var, predictors, block, sparse_data)
            incomplete_block_parents = {
                parent
                for parent in predictors
                if parent in all_block_vars and parent in sparse_data
            }
            for parent in predictors:
                if parent in sparse_data and parent not in all_block_vars:
                    # PyMC's sparse observed Normal exposes the realized
                    # observed/imputed vector under the outcome name.
                    estimation_parents[parent] = pm.modelcontext(None)[parent]
            member_means[var] = _mean(
                estimation_parents,
                observed_block_parents=True,
                observed_blocks=all_block_vars - incomplete_block_parents,
            )
        if set(member_means) == block:
            data_dict = {name: data[name].to_numpy() for name in block_sorted}
            structure.emit(block_sorted, member_means, data_dict, priors, observed=True)
    return joint, created_name


def _reject_incomplete_parent_in_block(
    var: str,
    predictors: Collection[str],
    block: set[str],
    sparse_data: Mapping[str, Any],
) -> None:
    """Refuse a parent with missing values inside its child's ``~~`` group.

    The group's joint density reads the realized parent, but a missing
    parent value is imputed inside that same density, so the child's mean
    cannot see it.
    """
    missing = sorted(p for p in predictors if p in block and p in sparse_data)
    if not missing:
        return
    listed = ", ".join(f"'{p}'" for p in missing)
    raise NotImplementedError(
        f"'{var}' regresses on {listed} inside the same residual covariance "
        f"(~~), and {listed} has missing values. The pair's joint density "
        "would need the imputed value inside itself, which is not "
        "implemented. Drop the rows where it is missing, or remove the "
        "path or the ~~ statement."
    )


def _create_beta(
    var: str,
    cols: list[str],
    priors: dict[str, Any] | None,
    scales: FactorScales | None,
    rescaled: set[str],
) -> Any:
    """Create ``beta_{var}``, sampled raw when the equation involves a factor.

    A rescaled equation samples ``beta_{var}_raw`` on the unit-factor scale
    and reports ``beta_{var}`` as a Deterministic; see
    :mod:`pathmc.factor_scale`.
    """
    from pathmc.priors import _ensure_dims

    dim = f"{var}_predictors"
    if scales is None or var not in rescaled:
        if priors and f"beta_{var}" in priors:
            return _ensure_dims(priors[f"beta_{var}"], dim).create_variable(
                f"beta_{var}"
            )
        return pm.Normal(f"beta_{var}", mu=0, sigma=10, dims=dim)
    raw_name = f"beta_{var}{RAW_SUFFIX}"
    if priors and raw_name in priors:
        raw = _ensure_dims(priors[raw_name], dim).create_variable(raw_name)
    else:
        raw = pm.Normal(raw_name, mu=0, sigma=10, dims=dim)
    variables = tuple(c if c in scales.latent_factors else None for c in cols)
    return pm.Deterministic(
        f"beta_{var}", raw * scales.multiplier(var, variables), dims=dim
    )


def emit_shared_cause(
    pairs: list[tuple[str, str]],
    priors: dict[str, Any] | None,
    scales: FactorScales | None = None,
) -> SharedCauseResidual:
    """Create the shared-cause loadings for every measurement-model pair.

    ``rescov_load_a`` is positive so that ``(a, b)`` and ``(-a, -b)`` do not
    describe the same covariance twice. When a pair covaries factor
    disturbances, the loadings are sampled raw (unit-variance factors) as
    ``rescov_load_{a,b}_raw`` and reported rescaled.
    """
    from pathmc.priors import _ensure_dims

    factors = scales.latent_factors if scales is not None else set()
    raw = any({a, b} & factors for a, b in pairs)
    suffix = RAW_SUFFIX if raw else ""
    loads = []
    for name, fallback in (
        ("rescov_load_a", pm.HalfNormal),
        ("rescov_load_b", pm.Normal),
    ):
        key = f"{name}{suffix}"
        if priors and key in priors:
            loads.append(_ensure_dims(priors[key], "rescov_pairs").create_variable(key))
        else:
            loads.append(fallback(key, sigma=1.0, dims="rescov_pairs"))
    if raw:
        assert scales is not None
        mult_a, mult_b = scales.pair_multipliers(pairs)
        pm.Deterministic("rescov_load_a", loads[0] * mult_a, dims="rescov_pairs")
        pm.Deterministic("rescov_load_b", loads[1] * mult_b, dims="rescov_pairs")
    return SharedCauseResidual(pairs, loads[0], loads[1], unit_members=factors)


def emit_rescov_corr(
    shared_cause: SharedCauseResidual, scales: FactorScales | None
) -> None:
    """Add ``rescov_corr``, each pair's residual correlation on the reported scale."""
    import pytensor.tensor as pt

    corr = shared_cause.correlations()
    if scales is not None and any(
        {a, b} & scales.latent_factors for a, b in shared_cause.pairs
    ):
        corr = corr * pt.stack([
            scales.sign(a) * scales.sign(b) for a, b in shared_cause.pairs
        ])
    pm.Deterministic("rescov_corr", corr, dims="rescov_pairs")


def factor_block_correlations(
    graph_info: GraphInfo, scales: FactorScales
) -> list[tuple[list[str], Any]]:
    """Create the raw correlation of each block of covarying exogenous factors.

    Each block gets an LKJ correlation, read from ``chol_{block}_raw`` (whose
    own SDs are unused), and reports ``chol_{block}_corr`` with the factors'
    signs. Shared by the conditional and the marginal compilers.

    Returns
    -------
    list
        ``(sorted members, raw correlation)`` for each block.
    """
    blocks: list[tuple[list[str], Any]] = []
    for block in graph_info.factor_cov_blocks:
        members = sorted(block)
        name = f"chol_{'_'.join(members)}"
        # The LKJCholeskyCov supplies only the correlation: its marginal is
        # LKJ(eta) whatever the SD prior, so its own SDs are unused. They are
        # held near 1 because the packed Cholesky lives on the covariance
        # scale: a small SD squeezes the correlation's coordinates into a
        # funnel, which caused most HS1939 divergences under HalfNormal(1).
        # pm.LKJCorr would be direct, but pm.compute_log_likelihood fails on
        # it in PyMC 6.3.2. A vector sd_dist (one SD prior per factor) makes
        # nutpie's initial point fail with "cannot set WRITEABLE flag".
        _, corr, _ = pm.LKJCholeskyCov(
            f"{name}{RAW_SUFFIX}",
            n=len(members),
            eta=2.0,
            sd_dist=pm.LogNormal.dist(mu=0.0, sigma=0.1),
            compute_corr=True,
        )
        scales.reported_correlation(name, members, corr)
        blocks.append((members, corr))
    return blocks


def _emit_exogenous_factors(
    graph_info: GraphInfo,
    scales: FactorScales,
    n_rows: int,
) -> tuple[dict[str, Any], set[str]]:
    """Emit exogenous factors, one value per row, from unit-variance draws.

    A lone factor ``F`` is ``c_F * F_z`` with ``F_z ~ Normal(0, 1)``;
    covarying factors are slices of one ``{block}_joint`` with unit
    variances and the raw block correlation. Each factor is a named
    Deterministic so ``do()`` can replace it and indicators read it.

    Returns the factor tensors and the names of the free RVs that carry
    per-row draws (resampled by predictive queries, not parameters).
    """
    import pytensor.tensor as pt

    blocks = factor_block_correlations(graph_info, scales)
    grouped = {f for members, _ in blocks for f in members}
    tensors: dict[str, Any] = {}
    draws: set[str] = set()
    for factor in sorted(graph_info.latent_factors & graph_info.exogenous):
        if factor in grouped:
            continue
        z = pm.Normal(f"{factor}_z", mu=0.0, sigma=1.0, shape=n_rows)
        draws.add(f"{factor}_z")
        tensors[factor] = pm.Deterministic(factor, scales.scale(factor) * z)
    for members, corr in blocks:
        name = "_".join(members)
        joint = pm.MvNormal(
            f"{name}_joint",
            mu=pt.zeros(len(members)),
            chol=pt.linalg.cholesky(corr),
            shape=(n_rows, len(members)),
        )
        draws.add(f"{name}_joint")
        for i, factor in enumerate(members):
            tensors[factor] = pm.Deterministic(
                factor, scales.scale(factor) * joint[:, i]
            )
    return tensors, draws


def _bind_sign_anchors(
    mu_specs: dict[str, MuSpec],
    anchors: dict[str, set[str]],
    scales: FactorScales,
) -> None:
    """Read each unit-variance factor's anchor loading from ``lambda_marker_{f}``.

    The slot leaves the flat ``beta`` vector and becomes a fixed-type slot
    whose coefficient is the reported (positive) anchor loading, mirroring
    how ``by_var`` pooled terms leave ``beta``.
    """
    for lhs, factors in anchors.items():
        mu_spec = mu_specs[lhs]
        mu_specs[lhs] = replace(
            mu_spec,
            slots=[
                replace(
                    slot,
                    coeff_type="fixed",
                    coeff_value=scales.reported_anchor(slot.name),
                )
                if slot.kind == "plain" and slot.name in factors
                else slot
                for slot in mu_spec.slots
            ],
        )


def scale_layout(
    scales: FactorScales,
    rescaled: set[str],
    coords: dict[str, Any],
    graph_info: GraphInfo,
) -> ScaleLayout:
    """Record the raw-to-reported map so ``simulate()`` can invert it."""
    columns = {
        lhs: tuple(
            c if c in scales.latent_factors else None
            for c in coords[f"{lhs}_predictors"]
        )
        for lhs in sorted(rescaled)
        if f"{lhs}_predictors" in coords
    }
    pairs = graph_info.residual_pairs
    factor_pairs = any({a, b} & scales.latent_factors for a, b in pairs)
    return ScaleLayout(
        anchors=dict(scales.anchors),
        columns=columns,
        blocks=tuple(
            f"chol_{'_'.join(sorted(block))}" for block in graph_info.factor_cov_blocks
        ),
        pairs=tuple(pairs) if factor_pairs else (),
    )


def _reject_unit_variance_pairs(graph_info: GraphInfo, unit_factors: set[str]) -> None:
    """Raise for ``~~`` on a factor whose disturbance variance is fixed at 1.

    The shared-cause parameterisation adds to each member's variance, so it
    cannot keep a unit disturbance variance.
    """
    for a, b in graph_info.residual_pairs:
        fixed = sorted({a, b} & unit_factors)
        if fixed:
            raise NotImplementedError(
                f"'{a} ~~ {b}' covaries the disturbance of {fixed}, whose "
                "variance is fixed at 1 (identification='std_lv' or all "
                "loadings freed). Use identification='marker' for factors "
                "with correlated disturbances."
            )


def _spec_has_categorical(spec: Spec) -> bool:
    """Return True if any regression uses a categorical predictor."""
    return any(
        term.categorical is not None for reg in spec.regressions for term in reg.terms
    )


def _reject_basis_in_residual_blocks(spec: Spec) -> None:
    """Raise if a basis term sits on a variable in a ``~~`` block.

    The residual-block compiler sizes ``beta`` from ``{var}_predictors``,
    which excludes basis weights, so a basis term on a block member
    cannot be wired safely in Phase 1.
    """
    block_vars, _ = _identify_residual_blocks(spec)
    if not block_vars:
        return
    for reg in spec.regressions:
        if reg.lhs in block_vars and any(t.basis is not None for t in reg.terms):
            raise NotImplementedError(
                f"Basis terms are not supported on '{reg.lhs}', which participates "
                "in a ~~ residual-covariance block yet (see follow-up). Model the "
                "smooth outside the covariance block."
            )


def _validate_basis_capabilities(spec: Spec, panel_info: PanelInfo | None) -> None:
    """Reject combinations not declared by a basis's capability metadata."""
    from pathmc.basis import get_basis
    from pathmc.categorical import baseline_variable

    endogenous = {reg.lhs for reg in spec.regressions}
    for reg in spec.regressions:
        for term in reg.terms:
            if term.basis is None:
                continue
            basis = get_basis(term.basis.name)
            if panel_info is not None and not basis.capabilities.supports_panel:
                raise NotImplementedError(
                    f"{basis.name}() is not supported in panel models yet. "
                    "Fit a cross-sectional model or remove the basis term."
                )
            carries_mean = reg.has_intercept or baseline_variable(reg) is not None
            if basis.capabilities.requires_intercept and not carries_mean:
                raise ValueError(
                    f"{basis.name}() in the '{reg.lhs}' equation is centered, so "
                    "its contribution has mean zero and cannot carry the response "
                    f"mean. Drop the '0 +' prefix so '{reg.lhs} ~ {basis.name}(...)' "
                    "keeps an intercept, or keep a categorical that supplies the "
                    "baseline."
                )
            if term.basis.variable in endogenous:
                if not basis.capabilities.supports_endogenous:
                    raise NotImplementedError(
                        f"{basis.name}() input '{term.basis.variable}' in the "
                        f"'{reg.lhs}' equation is endogenous. This basis does not "
                        "support graph inputs; use an exogenous input or choose a "
                        "basis with graph-input support."
                    )
                if not basis.has_graph_contract():
                    raise NotImplementedError(
                        f"{basis.name}() input '{term.basis.variable}' in the "
                        f"'{reg.lhs}' equation is endogenous, but this basis does "
                        "not implement build_graph(). Implement build_graph() "
                        "for symbolic inputs or use an exogenous input."
                    )


def _reject_nan_predictors(
    data: nw.DataFrame,
    graph_info: GraphInfo,
    *,
    categorical_vars: set[str] | None = None,
) -> None:
    """Raise if a purely-exogenous (predictor) column contains NaN/inf.

    Outcome (endogenous, LHS) variables get missing-data support.
    ``_emit_free_rv`` and ``_compile_scan_panel`` emit the requested
    family with a masked observed array. A child equation conditions on
    measured parent rows, not on the structural mean everywhere.

    Predictors have no equivalent handling. A NaN predictor is fed
    straight into a ``pm.Data`` node and from there into ``mu`` via plain
    tensor arithmetic (row-wise) or a ``pytensor.scan`` sequence (panel).
    Either way a NaN silently poisons every downstream ``mu`` it touches,
    which usually surfaces much later as a non-finite logp / NUTS
    divergence with no indication that a NaN predictor was the cause.
    Reject it here, at compile time, with a message that names the
    column instead.

    Only checks ``graph_info.exogenous`` columns that are never the LHS of
    a regression -- i.e. genuine predictors -- so a NaN in an endogenous
    variable (which *does* have masked-likelihood support) is not
    double-flagged here.
    """
    for var in sorted(graph_info.exogenous):
        if var not in data.columns:
            continue
        if categorical_vars and var in categorical_vars:
            continue
        vals = np.asarray(data[var].to_numpy(), dtype=float)
        n_bad = int((~np.isfinite(vals)).sum())
        if n_bad == 0:
            continue
        raise ValueError(
            f"Predictor column '{var}' contains {n_bad} NaN/inf value(s). "
            "Missing-data handling is only supported for outcome "
            "(regression left-hand-side) variables, where it is modeled "
            "via a masked likelihood. A NaN in a predictor would instead "
            "propagate silently into every downstream 'mu' it feeds and "
            "surface later as a non-finite logp with no indication of the "
            f"cause. Impute or drop the missing '{var}' values before "
            "fitting."
        )


def _identify_residual_blocks(spec: Spec) -> tuple[set[str], list[set[str]]]:
    """Return variables in residual blocks and the blocks themselves.

    Only ``~~`` among observed path variables forms an LKJ block.
    Measurement-model pairs are compiled from ``GraphInfo.pair_blocks``.
    """
    from pathmc.measurement import path_residual_covs

    residual_covs = path_residual_covs(spec)
    if not residual_covs:
        return set(), []

    ug = nx.Graph()
    for rc in residual_covs:
        ug.add_edge(rc.var1, rc.var2)

    blocks = list(nx.connected_components(ug))
    block_vars = set().union(*blocks)
    return block_vars, blocks


def _response_structural_mean(mu: Any, family: str) -> Any:
    """Map a link-scale structural mean onto the response scale.

    Block members read parent structural means. Identity-link families are
    already on that scale. Bernoulli, Poisson, and negative binomial must
    not stay on the logit or log scale, or a descendant's likelihood centers
    on the linear predictor.
    """
    import pytensor.tensor as pt

    if family == "bernoulli":
        # Match simulate._apply_inverse_link so the two paths agree.
        return 1.0 / (1.0 + pt.exp(-mu))
    if family in ("poisson", "negbinomial"):
        return pt.exp(mu)
    return mu


# Families that can be emitted with a masked observation. An unknown family
# must not fall through to Normal once any value is missing.
_MASKABLE_FAMILIES = frozenset({
    "gaussian",
    "bernoulli",
    "poisson",
    "negbinomial",
    "studentt",
})
_INTEGER_OBSERVED_FAMILIES = frozenset({"bernoulli", "poisson", "negbinomial"})


def _observation_for_family(
    var: str,
    observed: np.ma.MaskedArray,
    family: str,
) -> np.ma.MaskedArray:
    """Return a masked observation PyMC can impute for *family*.

    Discrete families are integer-valued. Filling masked slots before the
    cast avoids an undefined NaN-to-int conversion; the mask is what PyMC
    imputes from.
    """
    if family not in _MASKABLE_FAMILIES:
        raise ValueError(
            f"Column '{var}' has missing values and family {family!r}, which "
            "cannot be compiled as a masked likelihood. Use gaussian, "
            "bernoulli, poisson, negbinomial, or studentt, or impute the "
            f"missing '{var}' values before fitting."
        )
    if family not in _INTEGER_OBSERVED_FAMILIES:
        return observed
    filled = np.ma.filled(observed, 0)
    codes = np.asarray(filled, dtype=int)
    return np.ma.array(codes, mask=np.ma.getmaskarray(observed))


def _emit_free_rv(
    var: str,
    mu: Any,
    family: str,
    latent: set[str],
    sparse_data: dict[str, np.ma.MaskedArray] | None = None,
    priors: dict[str, Any] | None = None,
) -> Any:
    """Emit a free random variable for an endogenous variable.

    Latent variables are emitted as ``pm.Deterministic`` (no noise)
    unless ``family="latent_normal"``, in which case they get a
    ``pm.Normal`` with process noise.

    Measurement variables with missing values are emitted as the requested
    family with a masked ``observed`` array. The returned tensor is the
    imputed variable PyMC registers under *var* (observed where measured,
    imputed only where missing), so downstream equations condition on it.
    ``mu_{var}`` remains the structural mean.

    Returns the RV tensor so downstream equations can wire through it.
    """
    if var in latent:
        if family == "latent_normal":
            sigma = _create_prior_var(priors, f"sigma_{var}")
            return pm.Normal(var, mu=mu, sigma=sigma)
        return mu

    observed_kw: dict[str, Any] = {}
    if sparse_data is not None and var in sparse_data:
        observed_kw["observed"] = _observation_for_family(var, sparse_data[var], family)

    if family == "bernoulli":
        return pm.Bernoulli(var, logit_p=mu, **observed_kw)
    if family == "poisson":
        return pm.Poisson(var, mu=pm.math.exp(mu), **observed_kw)
    if family == "negbinomial":
        alpha_disp = _create_prior_var(priors, f"alpha_disp_{var}")
        return pm.NegativeBinomial(
            var, mu=pm.math.exp(mu), alpha=alpha_disp, **observed_kw
        )
    if family == "studentt":
        sigma = _create_prior_var(priors, f"sigma_{var}")
        nu = _create_prior_var(priors, f"nu_{var}")
        return pm.StudentT(var, nu=nu, mu=mu, sigma=sigma, **observed_kw)

    sigma = _create_prior_var(priors, f"sigma_{var}")
    return pm.Normal(var, mu=mu, sigma=sigma, **observed_kw)


def _create_prior_var(priors: dict[str, Any] | None, name: str) -> Any:
    """Create a PyMC variable from a Prior in the config, or fall back to default."""
    if priors and name in priors:
        return priors[name].create_variable(name)
    return pm.HalfNormal(name, sigma=1)


# ---------------------------------------------------------------------------
# Helpers: transforms
# ---------------------------------------------------------------------------


def _transform_map_key(tc: TransformCall) -> str:
    """Identity of a transform call, including parameters and nesting.

    Not the source column alone: two calls on the same variable must not
    collapse to whichever was registered last.
    """
    return _render_transform_call(tc)


def _build_transform_map(spec: Spec) -> dict[str, TransformCall]:
    """Map each distinct transform call to its ``TransformCall``.

    Keyed by :func:`_transform_map_key`, not the source variable, so a
    later call on the same column does not replace an earlier one.
    Identical calls share one entry and therefore one scan carry.
    """
    tmap: dict[str, TransformCall] = {}
    for reg in spec.regressions:
        for term in reg.terms:
            if term.transform is not None:
                tmap[_transform_map_key(term.transform)] = term.transform
    return tmap


def _emit_transform_call_priors(
    tc: TransformCall,
    emitted: dict[str, Any],
    priors: dict[str, Any] | None = None,
) -> None:
    """Recursively emit priors for a (possibly nested) TransformCall."""
    if isinstance(tc.input_expr, TransformCall):
        _emit_transform_call_priors(tc.input_expr, emitted, priors)

    transform = get_transform(tc.name)
    for param_key, param_name in tc.params.items():
        if param_name not in emitted:
            if priors and param_name in priors:
                emitted[param_name] = priors[param_name].create_variable(param_name)
            else:
                pspec = transform.param_specs[param_key]
                emitted[param_name] = transform.emit_prior(param_name, pspec)


def _apply_transform_chain(
    tc: TransformCall,
    data: nw.DataFrame,
    param_rvs: dict[str, Any],
    panel_info: PanelInfo | None = None,
    data_vars: dict[str, Any] | None = None,
    endogenous_rvs: dict[str, Any] | None = None,
) -> Any:
    """Recursively apply a (possibly nested) transform chain.

    Uses ``pm.Data`` for exogenous inputs, upstream free RVs for
    endogenous inputs, or raw data tensors as fallback.
    """
    import pytensor.tensor as pt

    if isinstance(tc.input_expr, TransformCall):
        input_tensor = _apply_transform_chain(
            tc.input_expr,
            data,
            param_rvs,
            panel_info=panel_info,
            data_vars=data_vars,
            endogenous_rvs=endogenous_rvs,
        )
    else:
        if data_vars and tc.input_expr in data_vars:
            input_tensor = data_vars[tc.input_expr]
        elif endogenous_rvs and tc.input_expr in endogenous_rvs:
            input_tensor = endogenous_rvs[tc.input_expr]
        else:
            input_tensor = pt.as_tensor_variable(
                data[tc.input_expr].to_numpy().astype(float)
            )

    transform = get_transform(tc.name)
    params = {key: param_rvs[name] for key, name in tc.params.items()}
    return transform.apply_pymc(input_tensor, params, panel_info=panel_info, data=data)


def _validate_residual_cov_families(spec: Spec, families: dict[str, str]) -> None:
    """Raise if any variable in a ``~~`` pair is non-Gaussian.

    ``latent_normal`` is allowed: graph construction already rejects latents
    in observed path blocks, so it only reaches here as an endogenous
    factor's disturbance.
    """
    allowed = {"gaussian", "latent_normal"}
    for rc in spec.residual_covs:
        for var in (rc.var1, rc.var2):
            family = families.get(var, "gaussian")
            if family not in allowed:
                raise ValueError(
                    f"Residual covariance (~~) requires Gaussian family, "
                    f"but '{var}' has family '{family}'. "
                    f"Covariance modeling is only supported for continuous "
                    f"Gaussian outcomes."
                )


def _validate_latent_families(families: dict[str, str], latent: set[str]) -> None:
    """Raise if a latent variable is assigned a discrete family.

    Latent (unobserved) nodes only support two compilation modes:
    deterministic pass-through of the linear predictor ``mu`` (the
    default), or a stochastic Gaussian innovation via
    ``family="latent_normal"``. Any other family label
    (``"bernoulli"``, ``"poisson"``, ``"negbinomial"``) is silently
    ignored by the compiler -- the latent node still gets the raw,
    unbounded ``mu`` with no link function applied, which is not the
    Bernoulli probability / count rate a caller setting that family
    would reasonably expect. Reject the combination outright rather
    than silently compiling something else.
    """
    discrete_families = {"bernoulli", "poisson", "negbinomial"}
    for var in sorted(latent):
        family = families.get(var, "gaussian")
        if family in discrete_families:
            raise ValueError(
                f"Latent variable '{var}' has family '{family}', but latent "
                "nodes only support the deterministic default (any "
                "non-discrete family, treated as a pass-through of the "
                "linear predictor) or family='latent_normal' (a stochastic "
                "Gaussian innovation). Discrete families are not "
                "implemented for latent nodes: the compiler would silently "
                "use the raw, unbounded linear predictor instead of a "
                f"probability or rate. Remove '{var}' from `latent`, or "
                "drop the family override."
            )


def _render_transform_call(tc: TransformCall) -> str:
    """Recursively render a TransformCall back to its original syntax."""
    if isinstance(tc.input_expr, TransformCall):
        input_str = _render_transform_call(tc.input_expr)
    else:
        input_str = tc.input_expr

    if not tc.params:
        return f"{tc.name}({input_str})"

    param_strs = [f"{key}={val}" for key, val in tc.params.items()]
    return f"{tc.name}({input_str}, {', '.join(param_strs)})"


# ---------------------------------------------------------------------------
# Temporal dependency detection
# ---------------------------------------------------------------------------


def _build_lag_map(spec: Spec) -> dict[str, str]:
    """Map lag term variable names to their base variables.

    Returns a dict like ``{"lag(sales)": "sales"}`` built from
    ``Term.lag_of`` fields produced by the ``lag()`` DSL syntax.
    """
    lag_map: dict[str, str] = {}
    for reg in spec.regressions:
        for term in reg.terms:
            if term.lag_of is not None:
                lag_map[term.variable] = term.lag_of
    return lag_map


def _has_temporal_deps(spec: Spec) -> bool:
    """Return True if the model has adstock transforms or any lag terms.

    Detects temporal dependencies from:
    - ``lag()`` DSL syntax (``Term.lag_of``)
    - ``adstock()`` transforms (geometric only — triggers scan compilation)
    """
    for reg in spec.regressions:
        for term in reg.terms:
            if term.lag_of is not None:
                return True
            if term.transform is not None:
                tc: TransformCall | None = term.transform
                while tc is not None:
                    if tc.name == "adstock":
                        return True
                    tc = (
                        tc.input_expr
                        if isinstance(tc.input_expr, TransformCall)
                        else None
                    )
    return False


def _requires_rectangular_panel(spec: Spec, graph_info: GraphInfo) -> bool:
    """Return True if panel data must form a dense unit x time grid.

    The scan compiler and vectorized convolution transforms both reshape
    panel rows to ``(n_times, n_units)``; unbalanced panels must be
    rejected for either path.
    """
    return any(
        term.lag_of is not None or has_time_carrying_transform(term.transform)
        for reg in spec.regressions
        for term in reg.terms
    )


def _is_scan_panel(spec: Spec, panel_info: PanelInfo | None) -> bool:
    """True when compile_to_pymc will take the scan-panel path."""
    return panel_info is not None and _has_temporal_deps(spec)


def _validate_scan_residual_cov(
    spec: Spec,
    panel_info: PanelInfo | None,
    families: dict[str, str],
    latent: set[str],
    data: nw.DataFrame,
) -> None:
    """Validate the complete observed-Gaussian scan covariance contract."""
    if not spec.residual_covs or not _is_scan_panel(spec, panel_info):
        return
    block_vars, blocks = _identify_residual_blocks(spec)
    endogenous = {r.lhs for r in spec.regressions}
    exogenous = block_vars - endogenous
    if exogenous:
        raise ValueError(
            f"Scan residual covariance endpoints {sorted(exogenous)} have no equation. "
            "Use endogenous observed Gaussian outcomes with an equation for each endpoint."
        )
    singleton = sorted(next(iter(block)) for block in blocks if len(block) < 2)
    if singleton:
        raise ValueError(
            f"Residual covariance components {singleton} contain only one outcome. "
            "Connect at least two distinct endogenous Gaussian outcomes, or remove ~~."
        )
    unsupported = sorted(
        latent | {v for v in endogenous if families.get(v, "gaussian") != "gaussian"}
    )
    if unsupported:
        raise NotImplementedError(
            f"Scan residual covariance cannot include latent or non-Gaussian variables "
            f"{unsupported}. Use complete observed Gaussian equations throughout the model."
        )
    incomplete = sorted(
        v
        for v in endogenous
        if v not in data.columns
        or not np.isfinite(np.asarray(data[v].to_numpy(), dtype=float)).all()
    )
    if incomplete:
        raise NotImplementedError(
            f"Scan residual covariance requires complete finite outcomes; "
            f"{incomplete} contain missing or nonfinite observations. "
            "Impute or remove missing rows to fit complete observed Gaussian panels."
        )


def _transform_base_vars(tc: TransformCall) -> list[str]:
    """Return leaf variable names used by a transform chain."""
    if isinstance(tc.input_expr, TransformCall):
        return _transform_base_vars(tc.input_expr)
    return [tc.input_expr]


def _scan_term_base_vars(term: Term) -> list[str]:
    """Return base variables a scan predictor term reads from."""
    if term.lag_of is not None:
        return [term.lag_of]

    if term.transform is not None:
        return _transform_base_vars(term.transform)

    return _term_base_vars(term)


def _discrete_count_ppf(uniform: Any, cdf_at: Any, *, bits: int = 30) -> Any:
    """Invert a discrete CDF at *uniform* by binary search.

    ``cdf_at(k)`` is P(K <= k). ``bits`` covers counts up to ``2**bits - 1``,
    which sits above the scan rate clip ``exp(20)``. A per-time uniform keeps
    each step independent; an in-step RNG would broadcast one draw.
    """
    import pytensor.tensor as pt

    lo = pt.zeros_like(uniform)
    hi = pt.full_like(uniform, float(2**bits - 1))
    for _ in range(bits):
        mid = pt.floor((lo + hi) / 2.0)
        below = cdf_at(mid) < uniform
        lo = pt.switch(below, mid + 1.0, lo)
        hi = pt.switch(below, hi, mid)
    return lo


def _scan_discrete_sample_vars(
    spec: Spec,
    families: dict[str, str],
    latent: set[str],
) -> set[str]:
    """Return discrete endogenous vars that must carry sampled values in scan.

    Bernoulli/Poisson/NegativeBinomial nodes used as predictors (including
    via ``lag()`` or transforms) must propagate *sampled* values through the
    scan carry, not response-scale means (probabilities or rates).
    """
    discrete_families = {"bernoulli", "poisson", "negbinomial"}
    non_gaussian = {
        reg.lhs
        for reg in spec.regressions
        if reg.lhs not in latent
        and families.get(reg.lhs, "gaussian") in discrete_families
    }
    if not non_gaussian:
        return set()

    used_as_predictor: set[str] = set()
    for reg in spec.regressions:
        for term in reg.terms:
            for base_var in _scan_term_base_vars(term):
                if base_var in non_gaussian:
                    used_as_predictor.add(base_var)
    return used_as_predictor


def _scan_observed_contemporaneous_parents(
    spec: Spec,
    families: dict[str, str],
    latent: set[str],
    sparse_vars: set[str],
) -> set[str]:
    """Return endogenous vars a same-timestep child must read as observed.

    Lagged parents are already substituted by the carry sequences. This
    set is the contemporaneous remainder: Bernoulli, Poisson, and
    negative-binomial draws, Student-t structural means, and a Gaussian
    parent that has any missing value. A complete Gaussian parent stays
    on its structural mean.
    """
    nongauss = {"bernoulli", "poisson", "negbinomial", "studentt"}
    parents: set[str] = set()
    for reg in spec.regressions:
        for term in reg.terms:
            if term.lag_of is not None:
                continue
            for base_var in _scan_term_base_vars(term):
                if base_var in latent:
                    continue
                family = families.get(base_var, "gaussian")
                if family in nongauss or (
                    family == "gaussian" and base_var in sparse_vars
                ):
                    parents.add(base_var)
    return parents


# Bound applied to the linear predictor ``mu`` before exponentiating it into
# a Poisson/NegativeBinomial rate inside the temporal scan (see
# ``_compile_scan_panel``'s step function). Unlike the outer, non-scan
# compiler -- where each timestep's rate is a single ``pm.math.exp(mu)`` --
# the scan recomputes ``exp(mu)`` at every timestep and feeds the result back
# into the recursion (adstock carries, lagged endogenous predictors, ...). A
# transient blow-up in one step can compound through later steps and produce
# ``inf``/``nan`` that poisons the whole scan's logp, so the clip is a
# numerical-stability guard, not a modeling choice. ``exp(20) ~= 4.85e8`` and
# ``exp(-20) ~= 2.06e-9``: for realistic count/rate data this range contains
# the true rate, so the guard is inert. It truncates the rate when ``mu``
# approaches or exceeds the bound. Observed counts are checked at compile
# time. Once coefficients are numeric, including ``simulate()`` with no
# outcome column, the linear predictor itself is checked, so a silent
# ``exp(20)`` is not the result.
_SCAN_MU_CLIP_BOUND = 20.0
# Warn once within e^2 (~7x) of the clip bound. Shared by the observed-count
# check and the linear-predictor check so the two policies stay one policy.
_SCAN_MU_CLIP_MARGIN = 2.0
_SCAN_RATE_FAMILIES = frozenset({"poisson", "negbinomial"})


def _log_rate_past_clip(values: np.ndarray) -> float | None:
    """Return the max finite log-rate if it is inside the warning margin."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    max_mu = float(np.max(arr))
    if max_mu > _SCAN_MU_CLIP_BOUND - _SCAN_MU_CLIP_MARGIN:
        return max_mu
    return None


def _warn_linear_predictor_clip(var: str, max_mu: float) -> None:
    """Warn that a known scan linear predictor will be clipped."""
    import warnings

    warnings.warn(
        f"Linear predictor for '{var}' reaches {max_mu:.1f}, close to (or past) "
        f"the internal clip bound of {_SCAN_MU_CLIP_BOUND:g} applied before "
        f"exponentiating a Poisson/NegativeBinomial rate inside the temporal "
        f"scan. Rates beyond exp({_SCAN_MU_CLIP_BOUND:g}) ~= "
        f"{np.exp(_SCAN_MU_CLIP_BOUND):.3g} are truncated, which biases "
        f"predictions and effects for '{var}' downward. The check uses the "
        f"linear predictor, including simulate() with no outcome column and a "
        f"large intercept with small observed counts. Consider rescaling this "
        f"outcome if the log-rate is genuinely large.",
        UserWarning,
        stacklevel=_user_stacklevel(),
    )


def _warn_scan_rate_clip_at_fixed_coefficients(
    source_model: pm.Model,
    values: dict[str, np.ndarray],
) -> None:
    """Warn from the scan linear predictor once coefficients are numeric.

    The unclipped log-rate is a scan output, not a public deterministic.
    Evaluating it through a Python Op would force the discrete-mediator
    scan off the C linker. ``graph_replace`` keeps that scan on the C
    linker and only then checks the numeric log-rate. A private seed keeps
    the caller's observation draw unchanged.
    """
    tracked = getattr(source_model, "_pathmc_unclipped_log_rate", None)
    if not tracked or not values:
        return
    import pytensor.tensor as pt
    from pytensor.graph.replace import graph_replace

    replacements = {}
    for name, value in values.items():
        if name not in source_model.named_vars:
            continue
        rv = source_model[name]
        replacements[rv] = pt.as_tensor_variable(value, dtype=rv.dtype)
    if not replacements:
        return
    cloned = graph_replace(list(tracked.values()), replacements, strict=False)
    drawn = pm.draw(cloned, random_seed=0, backend="c")
    if not isinstance(drawn, list):
        drawn = [drawn]
    for var, value in zip(tracked, drawn, strict=True):
        max_mu = _log_rate_past_clip(np.asarray(value))
        if max_mu is not None:
            _warn_linear_predictor_clip(var, max_mu)


def _warn_high_rate_clip_risk(
    data: nw.DataFrame,
    families: dict[str, str],
    endogenous_order: list[str],
) -> None:
    """Warn if observed counts approach the scan's internal ``mu`` clip bound.

    The scan step function clips ``mu`` to
    ``[-_SCAN_MU_CLIP_BOUND, _SCAN_MU_CLIP_BOUND]`` before exponentiating it
    into a Poisson/NegativeBinomial rate (see the constant's docstring
    above). Observed counts are one symptom. A large intercept with small
    counts, or ``simulate()`` with no outcome column, is caught by
    ``_warn_scan_rate_clip_at_fixed_coefficients`` once coefficients are numeric.
    """
    import warnings

    for var in endogenous_order:
        if families.get(var, "gaussian") not in _SCAN_RATE_FAMILIES:
            continue
        if var not in data.columns:
            continue
        col = np.asarray(data[var].to_numpy(), dtype=float)
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        max_val = float(np.max(col))
        if max_val <= 0:
            continue
        implied_mu = float(np.log(max_val))
        if implied_mu > _SCAN_MU_CLIP_BOUND - _SCAN_MU_CLIP_MARGIN:
            warnings.warn(
                f"Observed values of '{var}' include {max_val:g}, implying a "
                f"log-rate of ~{implied_mu:.1f} -- close to (or past) the "
                f"internal clip bound of {_SCAN_MU_CLIP_BOUND:g} applied to "
                f"the linear predictor before exponentiating it into a rate "
                f"inside the temporal scan. Rates beyond "
                f"exp({_SCAN_MU_CLIP_BOUND:g}) ~= "
                f"{np.exp(_SCAN_MU_CLIP_BOUND):.3g} are silently truncated, "
                f"which biases predictions and effects for '{var}' downward. "
                "Consider rescaling this outcome (e.g. to smaller units) if "
                "the model shows poor fit for high-rate observations.",
                UserWarning,
                stacklevel=_user_stacklevel(),
            )


def _get_adstock_input(tc: TransformCall) -> str:
    """Return the leaf input variable name of a (possibly nested) transform chain."""
    current = tc
    while isinstance(current.input_expr, TransformCall):
        current = current.input_expr
    return current.input_expr


def _has_adstock(tc: TransformCall) -> bool:
    """Return True if the transform chain includes adstock."""
    current: Any = tc
    while current is not None:
        if isinstance(current, TransformCall) and current.name == "adstock":
            return True
        current = current.input_expr if isinstance(current, TransformCall) else None
    return False


# ---------------------------------------------------------------------------
# Scan-based panel compilation
# ---------------------------------------------------------------------------


def _reshape_to_panel(
    data_sorted: nw.DataFrame,
    column: str,
    n_units: int,
    n_times: int,
) -> np.ndarray:
    """Reshape a column from flat sorted data to ``(n_times, n_units)``."""
    return data_sorted[column].to_numpy().reshape(n_units, n_times).T


def _apply_step_transform(
    tc: TransformCall,
    x_t: Any,
    prev_adstock: dict[str, Any],
    param_rvs: dict[str, Any],
    col_name: str,
) -> tuple[Any, dict[str, Any]]:
    """Apply a (possibly nested) transform chain for one scan time step.

    Returns ``(transformed_value, updated_adstock_dict)``.
    """
    transform = get_transform(tc.name)
    params = {key: param_rvs[name] for key, name in tc.params.items()}

    if isinstance(tc.input_expr, TransformCall):
        x_t, prev_adstock = _apply_step_transform(
            tc.input_expr, x_t, prev_adstock, param_rvs, col_name
        )

    state = prev_adstock.get(col_name) if transform.has_state else None
    import pytensor.tensor as pt

    if state is None:
        state = pt.zeros_like(x_t)

    out, new_state = transform.step(x_t, state, params)

    if transform.has_state:
        prev_adstock = {**prev_adstock, col_name: new_state}

    return out, prev_adstock


def observed_lag_bases(spec: Spec, latent: set[str] | None = None) -> tuple[str, ...]:
    """Observed variables read by ``lag()``, excluding latent bases.

    This is not the legal ``initial=`` key set once a policy plan exists.
    Call :func:`required_initial_keys`.
    """
    hidden = latent or set()
    bases: list[str] = []
    for reg in spec.regressions:
        for term in reg.terms:
            base = term.lag_of
            if base is None or base in hidden or base in bases:
                continue
            bases.append(base)
    return tuple(sorted(bases))


def required_initial_keys(
    spec: Spec,
    plan: Any | None = None,
    *,
    latent: set[str] | None = None,
) -> tuple[str, ...]:
    """Exact ``initial=`` key set for ``model()``, ``do()``, and the compiler.

    Observed lag bases are always required. A policy plan also requires every
    ``previous()`` reference, excluding latent variables. Policy rules do not
    read latent state, so those names stay on their ``init_prior``.
    """
    hidden = set(latent or ())
    required = set(observed_lag_bases(spec, hidden))
    if plan is not None:
        required.update(name for name in plan.previous_deps if name not in hidden)
    return tuple(sorted(required))


@dataclass(frozen=True)
class _ScanLayout:
    """Named scan argument table. Groups are labels, not offsets.

    ``sequences`` and ``carries`` are ``(group, name)`` rows in scan order.
    ``trailing`` are non-carried outputs placed after the carries, including
    an optional policy action. The schedule, when present, is a sequence
    group of its own and is not an exogenous column.
    """

    sequences: tuple[tuple[str, str], ...]
    carries: tuple[tuple[str, str], ...]
    trailing: tuple[tuple[str, str], ...]

    def group(self, kind: str, group: str) -> tuple[str, ...]:
        rows = self.sequences if kind == "sequence" else self.carries
        return tuple(name for label, name in rows if label == group)

    def index(self, group: str, name: str) -> int:
        for offset, (label, item) in enumerate((*self.carries, *self.trailing)):
            if label == group and item == name:
                return offset
        raise KeyError((group, name))


def lag_base_kinds(spec: Spec, bases: tuple[str, ...] | list[str]) -> dict[str, str]:
    """Classify each lag base as an outcome or a regressor for scaling."""
    lhs = {reg.lhs for reg in spec.regressions}
    return {base: "outcome" if base in lhs else "regressor" for base in bases}


def _policy_step_action(
    plan: Any,
    *,
    schedule_t: Any,
    new_endo: dict[str, Any],
    exog_t: dict[str, Any],
    prev_endo: dict[str, Any],
    prev_exog: dict[str, Any],
    scaling: Any,
    unit_labels: Sequence[Any],
    unit_col: str,
    n_units: int,
) -> Any:
    """Lower one policy action. A missing dependency is left absent so it raises."""
    from pathmc.policy import lower_action

    current = {
        name: new_endo[name] if name in new_endo else exog_t[name]
        for name in plan.current_deps
        if name in new_endo or name in exog_t
    }
    previous = {
        name: prev_endo[name] if name in prev_endo else prev_exog[name]
        for name in plan.previous_deps
        if name in prev_endo or name in prev_exog
    }
    return lower_action(
        plan,
        schedule_t=schedule_t,
        current_tensors=current,
        previous_tensors=previous,
        scaling=scaling,
        unit_labels=unit_labels,
        unit_col=unit_col,
        n_units=n_units,
    )


def _scan_gap_reference(var: str, family: str, size: int) -> Any:
    """Give a centered gap value the support needed by the fitted sampler."""
    name = f"{var}_unobserved"
    if family == "bernoulli":
        return pm.Bernoulli(name, p=0.5, shape=size)
    if family == "poisson":
        return pm.Poisson(name, mu=1, shape=size)
    if family == "negbinomial":
        return pm.NegativeBinomial(name, mu=1, alpha=1, shape=size)
    if family == "studentt":
        return pm.StudentT(name, nu=4, shape=size)
    return pm.Normal(name, shape=size)


def _scan_likelihood(
    var: str, family: str, model: pm.Model, sigma_rvs: dict[str, Any]
) -> tuple[Any, str, dict[str, Any]]:
    """Return the scan likelihood, its response-mean argument and dispersion."""
    if family == "bernoulli":
        return pm.Bernoulli, "p", {}
    if family == "poisson":
        return pm.Poisson, "mu", {}
    if family == "negbinomial":
        return pm.NegativeBinomial, "mu", {"alpha": model[f"alpha_disp_{var}"]}
    if family == "studentt":
        return pm.StudentT, "mu", {"nu": model[f"nu_{var}"], "sigma": sigma_rvs[var]}
    return pm.Normal, "mu", {"sigma": sigma_rvs[var]}


def _compile_scan_panel(
    spec: Spec,
    data: nw.DataFrame,
    design_matrices: dict[str, nw.DataFrame],
    families: dict[str, str],
    panel_info: PanelInfo,
    pooling: str | dict | None,
    latent: set[str],
    graph_info: GraphInfo,
    priors: dict[str, Any] | None = None,
    coherent: bool = False,
    generative: bool = False,
    initial: Mapping[str, np.ndarray] | None = None,
    policy_plan: Any | None = None,
    policy_scaling: Any | None = None,
) -> pm.Model:
    """Compile a panel model with temporal deps using ``pytensor.scan``.

    The model encodes the full temporal structure with ``(n_times, n_units)``
    arrays in sorted panel order. In coherent Gaussian mode, named endogenous
    outputs are the realized scan states. Otherwise observation RVs use the
    conditional scan means for fitting, one-step prediction, and legacy means.
    """
    import pytensor
    import pytensor.tensor as pt

    from pathmc.priors import _ensure_dims, default_priors

    if priors is None:
        priors = default_priors(spec, families, pooling, latent, panel_info, data=data)

    from pathmc.residuals import LKJResidual

    block_vars, residual_blocks = _identify_residual_blocks(spec)
    blocks = tuple(sorted(tuple(sorted(block)) for block in residual_blocks))
    residual_structure = LKJResidual()

    gaussian_panel = not latent and all(
        families.get(r.lhs, "gaussian") == "gaussian" for r in spec.regressions
    )
    reg_by_lhs = {r.lhs: r for r in spec.regressions}
    transform_map = _build_transform_map(spec)
    mu_specs = build_mu_specs(spec, pooling=pooling, panel_info=panel_info)
    has_ri = _has_random_intercepts(pooling)
    slope_vars = _get_slope_vars(pooling)
    by_var_entries = _parse_by_var_pooling(pooling, spec, panel_info.unit_columns)
    coef_entries, _none_transform_flag = _split_by_var_entries(by_var_entries)
    pooled_by_lhs: dict[str, set[str]] = {}
    for reg_ in spec.regressions:
        term_vars = {t.variable for t in reg_.terms}
        names = {n for n in coef_entries if n in term_vars}
        if names:
            pooled_by_lhs[reg_.lhs] = names
    for pname, entry in coef_entries.items():
        if entry["kind"] == "coefficient":
            entry["dim_idx"], entry["levels"] = _build_cell_group_index(
                data, panel_info, entry["dims"]
            )
            _warn_missing_by_var_cells(data, entry["dims"], entry["levels"], pname)
    _exclude_pooled_from_flat_beta(mu_specs, pooled_by_lhs)

    endogenous_order = [
        v for v in graph_info.topological_order if v in graph_info.endogenous
    ]
    _warn_high_rate_clip_risk(data, families, endogenous_order)

    # --- sort data ---
    unit_col = panel_info.unit
    time_col = panel_info.time
    sorted_with_pos = data.with_row_index("__nw_row_pos__").sort([unit_col, time_col])
    sort_idx = sorted_with_pos["__nw_row_pos__"].to_numpy()
    data_sorted = sorted_with_pos.drop("__nw_row_pos__")
    reverse_idx = np.argsort(sort_idx)
    units = panel_info.unit_labels
    n_units = len(units)
    n_times = len(data) // n_units
    time_values = sorted(data_sorted[time_col].unique().to_list())

    # --- classify columns ---
    lag_map = _build_lag_map(spec)

    pure_exog = [
        v
        for v in graph_info.topological_order
        if v in graph_info.exogenous and v not in lag_map and v in data_sorted.columns
    ]
    lag_cols: dict[str, tuple[str, int]] = {
        col_name: (base_var, 1) for col_name, base_var in lag_map.items()
    }

    adstock_cols = [col for col, tc in transform_map.items() if _has_adstock(tc)]

    stochastic_latent = sorted(
        v for v in latent if families.get(v, "gaussian") == "latent_normal"
    )
    stochastic_latent_set = set(stochastic_latent)

    sparse_panel_data: dict[str, np.ma.MaskedArray] = {}
    for reg in spec.regressions:
        v = reg.lhs
        if v not in latent and v in data.columns:
            raw = np.asarray(data_sorted[v].to_numpy(), dtype=float)
            if not np.isfinite(raw).all():
                panel_vals = raw.reshape(n_units, n_times).T
                sparse_panel_data[v] = np.ma.masked_invalid(panel_vals)

    for var, observed in sparse_panel_data.items():
        sparse_panel_data[var] = _observation_for_family(
            var, observed, families.get(var, "gaussian")
        )
    predictor_names = {
        base
        for reg in spec.regressions
        for term in reg.terms
        for base in _scan_term_base_vars(term)
    }
    sparse_states = set(sparse_panel_data) & predictor_names
    fitted_gaps = set() if generative else sparse_states
    generate_sparse_trajectories = generative and bool(sparse_panel_data)

    # --- coords ---
    coords: dict[str, Any] = {}
    fixed_coeffs_by_var: dict[str, dict[str, float]] = {}
    for reg in spec.regressions:
        free_cols = get_free_predictor_columns(
            reg,
            pooling=pooling,
            panel_info=panel_info,
            exclude_variables=pooled_by_lhs.get(reg.lhs, ()),
        )
        if free_cols:
            coords[f"{reg.lhs}_predictors"] = free_cols
        fixed_coeffs_by_var[reg.lhs] = get_fixed_coefficients(reg)
    needs_unit_coord = bool(coef_entries) or any(
        e["kind"] == "none_transform" for e in by_var_entries.values()
    )
    if has_ri or needs_unit_coord or latent:
        # Latents need the coord so ``init_{var}`` priors resolve to a
        # per-unit (n_units,) shape via _ensure_dims.
        coords["unit"] = units
        for entry in coef_entries.values():
            if entry["kind"] != "coefficient":
                continue
            for dim_name, level_list in entry["levels"].items():
                if dim_name not in coords:
                    coords[dim_name] = level_list

    with pm.Model(coords=coords) as scan_model:
        # --- transform parameter priors ---
        tparam_rvs: dict[str, Any] = {}
        # Per-cell transform parameters ("none") are emitted first, with
        # dims enforced so a dim-less user override cannot silently collapse
        # to a shared scalar; the generic emitter below fills in the rest.
        for pname, entry in by_var_entries.items():
            if entry["kind"] == "none_transform" and pname in priors:
                tparam_rvs[pname] = _ensure_dims(
                    priors[pname], ("unit",)
                ).create_variable(pname)
        for reg in spec.regressions:
            for term in reg.terms:
                if term.transform is not None:
                    _emit_transform_call_priors(term.transform, tparam_rvs, priors)

        # --- regression parameter priors ---
        beta_rvs: dict[str, Any] = {}
        sigma_rvs: dict[str, Any] = {}
        for var in endogenous_order:
            free_cols = get_free_predictor_columns(
                reg_by_lhs[var],
                pooling=pooling,
                panel_info=panel_info,
                exclude_variables=pooled_by_lhs.get(var, ()),
            )
            family = families.get(var, "gaussian")
            if free_cols:
                beta_prior = _ensure_dims(priors[f"beta_{var}"], f"{var}_predictors")
                beta_rvs[var] = beta_prior.create_variable(f"beta_{var}")
            else:
                beta_rvs[var] = None
            if var not in latent:
                if family in ("gaussian", "studentt") and var not in block_vars:
                    sigma_rvs[var] = _create_prior_var(priors, f"sigma_{var}")
                if family == "studentt":
                    _create_prior_var(priors, f"nu_{var}")
                if family == "negbinomial":
                    _create_prior_var(priors, f"alpha_disp_{var}")
            elif family == "latent_normal":
                sigma_rvs[var] = _create_prior_var(priors, f"sigma_{var}")

        block_chols = {
            block: residual_structure.cholesky(list(block), priors) for block in blocks
        }

        # --- random effects ---
        alpha_rvs: dict[str, Any] = {}
        slope_rvs: dict[str, dict[str, Any]] = {}
        if has_ri:
            for var in endogenous_order:
                mu_name = f"mu_alpha_{var}"
                sigma_name = f"sigma_alpha_{var}"
                mu_a = priors[mu_name].create_variable(mu_name)
                sig_a = priors[sigma_name].create_variable(sigma_name)
                alpha_rvs[var] = _noncentered_unit_effect(
                    f"alpha_{var}",
                    mu_a,
                    sig_a,
                    mu_name=mu_name,
                    sigma_name=sigma_name,
                )
        for var in endogenous_order:
            reg = reg_by_lhs[var]
            term_variables = {t.variable for t in reg.terms}
            slope_rvs[var] = {}
            for svar in slope_vars:
                if svar in term_variables:
                    mu_name = f"mu_slope_{var}_{svar}"
                    sigma_name = f"sigma_slope_{var}_{svar}"
                    mu_s = priors[mu_name].create_variable(mu_name)
                    sig_s = priors[sigma_name].create_variable(sigma_name)
                    slope_rvs[var][svar] = _noncentered_unit_effect(
                        f"slope_{var}_{svar}",
                        mu_s,
                        sig_s,
                        mu_name=mu_name,
                        sigma_name=sigma_name,
                    )

        # --- by_var pooled / unpooled coefficients ---
        byvar_rvs: dict[str, Any] = {}

        for name, entry in sorted(coef_entries.items()):
            if entry["kind"] == "coefficient":
                key = entry["key"]
                mu_hp = _ensure_dims(
                    priors[f"mu_{name}_{key}"], entry["dims"]
                ).create_variable(f"mu_{name}_{key}")
                sigma_hp = priors[f"sigma_{name}_{key}"].create_variable(
                    f"sigma_{name}_{key}"
                )
                byvar_rvs[name] = pm.Normal(
                    f"beta_{name}",
                    mu=_index_hyperprior(mu_hp, entry["dim_idx"]),
                    sigma=sigma_hp,
                    dims="unit",
                )
            else:
                byvar_rvs[name] = _ensure_dims(
                    priors[f"beta_{name}"], ("unit",)
                ).create_variable(f"beta_{name}")

        # --- exogenous data as pm.Data (n_times, n_units) ---
        # Include both direct exogenous vars and base vars of lag columns.
        # Policy extras are candidate names from the slot table; only names
        # that are real data columns and not endogenous enter the exog sequences.
        endo_set = frozenset(endogenous_order)
        slots = policy_scan_slots(policy_plan)
        exog_data_vars = {v for v in pure_exog}
        for _col, (base, _k) in lag_cols.items():
            if base not in endo_set and base in data_sorted.columns:
                exog_data_vars.add(base)
        for name in slots.extra_exog:
            if name not in endo_set and name in data_sorted.columns:
                exog_data_vars.add(name)

        exog_data_nodes: dict[str, Any] = {}
        for var in sorted(exog_data_vars):
            mat = _reshape_to_panel(data_sorted, var, n_units, n_times)
            exog_data_nodes[var] = pm.Data(var, mat.astype(float))

        # --- scan setup ---
        endo_keys = list(endogenous_order)
        adstock_keys = sorted(adstock_cols)
        exog_keys = sorted(exog_data_nodes.keys())

        # Exogenous lag bases carry so the next step sees the previous value.
        # extra_carries adds an exogenous target and previous() reads that are
        # not already fitted lag bases. Names already carried keep their fitted
        # initial value; only the rest are zero-initialized.
        fitted_exog_lags = sorted({
            base for _col, (base, _k) in lag_cols.items() if base not in endo_set
        })
        exog_lag_bases = sorted(set(fitted_exog_lags) | set(slots.extra_carries))
        policy_only_carries = set(slots.zero_init) - set(fitted_exog_lags)
        if policy_plan is not None:
            covered = set(policy_plan.before) | set(policy_plan.after)
            if policy_plan.target in endo_set:
                covered.add(policy_plan.target)
            if covered != set(endo_keys):
                raise RuntimeError(
                    "Policy plan does not cover the endogenous "
                    f"variables {sorted(set(endo_keys) ^ covered)}. "
                    "This is an internal planner error."
                )

        init_endo: dict[str, np.ndarray] = {
            var: np.zeros(n_units, dtype="float64") for var in endo_keys
        }
        for lag_col, (base_var, _lag_k) in lag_cols.items():
            if base_var in init_endo and lag_col in data_sorted.columns:
                mat = _reshape_to_panel(data_sorted, lag_col, n_units, n_times)
                init_endo[base_var] = mat[0].astype("float64")
            elif base_var in init_endo and base_var in data_sorted.columns:
                mat = _reshape_to_panel(data_sorted, base_var, n_units, n_times)
                init_endo[base_var] = mat[0].astype("float64")

        # An unavailable first row cannot serve as the implicit pre-sample
        # state. Use the same zero baseline as a lag base without data.
        for base_var in set(lag_map.values()) & sparse_panel_data.keys():
            values = init_endo[base_var]
            init_endo[base_var] = np.where(np.isfinite(values), values, 0.0)

        init_exog_lag: dict[str, np.ndarray] = {}
        for base in exog_lag_bases:
            if base in policy_only_carries:
                # Not a fitted lag base: t=0 previous() is an explicit
                # absence, not the first observed row.
                init_exog_lag[base] = np.zeros(n_units, dtype="float64")
                continue
            lag_col_name = f"{base}_lag1"
            if lag_col_name in data_sorted.columns:
                mat = _reshape_to_panel(data_sorted, lag_col_name, n_units, n_times)
                init_exog_lag[base] = mat[0].astype("float64")
            elif base in data_sorted.columns:
                mat = _reshape_to_panel(data_sorted, base, n_units, n_times)
                init_exog_lag[base] = mat[0].astype("float64")
            else:
                init_exog_lag[base] = np.zeros(n_units, dtype="float64")

        init_adstock: dict[str, np.ndarray] = {
            col: np.zeros(n_units, dtype="float64") for col in adstock_keys
        }

        # Flag toggled by caller: 0 for generative recursion, 1 for observed carry.
        use_observed_carry = pm.Data("_use_observed_carry", np.array(0, dtype="int8"))
        discrete_scan_rng = pt.random.default_rng()

        endo_lag_bases = sorted({
            base for _col, (base, _k) in lag_cols.items() if base in endo_set
        })
        required_initial = required_initial_keys(spec, policy_plan, latent=latent)
        if initial is not None:
            missing = sorted(set(required_initial) - set(initial))
            unknown = sorted(set(initial) - set(required_initial))
            if missing or unknown:
                raise ValueError(
                    "initial must cover exactly "
                    f"{list(required_initial)}. Missing {missing or 'none'}; "
                    f"unknown {unknown or 'none'}. Validate business-unit "
                    "initial= before compilation."
                )
            for base, values in initial.items():
                arr = np.asarray(values, dtype="float64")
                if arr.shape != (n_units,):
                    raise ValueError(
                        f"initial[{base!r}] must have shape ({n_units},) in "
                        f"unit_labels order, got {arr.shape}."
                    )
                if base in init_endo:
                    init_endo[base] = arr
                else:
                    init_exog_lag[base] = arr
        initial_values = {
            base: np.array(
                init_endo[base] if base in init_endo else init_exog_lag[base],
                dtype="float64",
                copy=True,
            )
            for base in required_initial
        }

        discrete_sample_vars = sorted(
            _scan_discrete_sample_vars(spec, families, latent) - fitted_gaps
        )
        discrete_sample_set = set(discrete_sample_vars)
        discrete_count_vars = sorted(
            v
            for v in discrete_sample_vars
            if families.get(v, "gaussian") in ("poisson", "negbinomial")
        )
        discrete_carry_vars = sorted(
            v for v in discrete_sample_vars if v in endo_lag_bases
        )
        # kind="mean" sets this so a discrete predictor carries its response-scale
        # mean (rate or probability) instead of a sampled integer. Absent unless
        # a discrete outcome is actually used as a predictor.
        use_mean_carry = (
            pm.Data("_use_mean_carry", np.array(0, dtype="int8"))
            if discrete_sample_vars
            else None
        )
        discrete_bernoulli_vars = sorted(
            v
            for v in discrete_sample_vars
            if families.get(v, "gaussian") == "bernoulli"
        )
        continuous_carries = set(endo_keys if coherent else endo_lag_bases)
        if generative:
            continuous_carries |= sparse_states
        stochastic_carry_vars = sorted(
            v
            for v in continuous_carries - fitted_gaps
            if v not in latent
            and families.get(v, "gaussian") in ("gaussian", "studentt")
        )
        if not coherent:
            # Complete observations supply all block histories during fitting;
            # no auxiliary innovations belong in its posterior.
            stochastic_carry_vars = [
                v for v in stochastic_carry_vars if v not in block_vars
            ]
        lagged_observed_vars = set(stochastic_carry_vars) | set(discrete_carry_vars)
        # Contemporaneous parents are not in the lag carry. Estimation
        # still has to read the observed column, not an auxiliary draw or
        # the parent's structural mean (issue #596, issue #739).
        unlagged_observed_parents = sorted(
            _scan_observed_contemporaneous_parents(
                spec, families, latent, set(sparse_panel_data)
            )
            - lagged_observed_vars
        )
        unlagged_observed_parent_set = set(unlagged_observed_parents)
        unlagged_continuous_parents = [
            v for v in unlagged_observed_parents if v not in discrete_sample_set
        ]
        observed_carry_vars = sorted(
            lagged_observed_vars
            | unlagged_observed_parent_set
            | fitted_gaps
            | (set(endo_keys) if gaussian_panel else set())
        )
        carry_mu_vars = sorted(
            set(stochastic_carry_vars)
            | set(discrete_sample_vars)
            | set(unlagged_continuous_parents)
            | fitted_gaps
            | (set(endo_keys) if gaussian_panel else set())
        )
        carry_mu_vars = [var for var in carry_mu_vars if var not in slots.drop_carry_mu]

        # Non-latent Poisson/NegBinomial log-rates. Latent nodes are not
        # exponentiated, so they are not clipped and must not warn.
        rate_clip_vars = sorted(
            v
            for v in endo_keys
            if v not in latent and families.get(v, "gaussian") in _SCAN_RATE_FAMILIES
        )
        rate_clip_set = set(rate_clip_vars)
        observed_carry_nodes: dict[str, Any] = {}
        gaps: dict[str, Any] = {}
        gap_indices: dict[str, tuple[np.ndarray, ...]] = {}
        for var in observed_carry_vars:
            if var in fitted_gaps:
                observed_panel = np.ma.getdata(sparse_panel_data[var])
            elif var in data_sorted.columns:
                observed_panel = _reshape_to_panel(data_sorted, var, n_units, n_times)
            else:
                observed_panel = np.full((n_times, n_units), np.nan, dtype="float64")
            # pm.Data cannot store the NaN markers for simulated carry.
            observed_panel = np.where(
                np.isfinite(observed_panel), observed_panel, np.nan
            )
            observed = pytensor.shared(
                observed_panel.astype("float64"), name=f"_obs_carry_{var}"
            )
            if var in fitted_gaps:
                mask = np.ma.getmaskarray(sparse_panel_data[var])
                gap_indices[var] = np.nonzero(mask)
                gaps[var] = _scan_gap_reference(
                    var, families.get(var, "gaussian"), int(mask.sum())
                )
                observed = pt.set_subtensor(observed[gap_indices[var]], gaps[var])
            observed_carry_nodes[var] = observed

        latent_innovation_nodes: dict[str, Any] = {}
        for var in stochastic_latent:
            latent_innovation_nodes[var] = pm.Normal(
                f"innovations_{var}", mu=0, sigma=1, shape=(n_times, n_units)
            )

        carry_white_nodes: dict[str, Any] = {}
        for var in stochastic_carry_vars:
            name = f"carry_innovations_{var}"
            # The sparse generative graph reports these carries as outcomes.
            # Complete-data lag carries use unit Normal innovations.
            if generate_sparse_trajectories and families.get(var) == "studentt":
                carry_white_nodes[var] = pm.StudentT(
                    name, nu=scan_model[f"nu_{var}"], shape=(n_times, n_units)
                )
            else:
                carry_white_nodes[var] = pm.Normal(name, shape=(n_times, n_units))

        carry_residual_nodes = {
            var: sigma_rvs[var] * white
            for var, white in carry_white_nodes.items()
            if var not in block_vars
        }
        if coherent:
            for block, chol in block_chols.items():
                white = pt.stack([carry_white_nodes[v] for v in block], axis=-1)
                colored = pt.dot(white, chol.T)
                for i, var in enumerate(block):
                    carry_residual_nodes[var] = colored[..., i]

        # --- estimated latent initial conditions ---
        # Latent variables have no data column, so their t=0 scan carry
        # state cannot be seeded from data. Instead of defaulting to
        # zeros, each latent that feeds a ``lag()`` term gets an
        # ``init_{var}`` free parameter (one value per unit) used as the
        # scan outputs_info initial value. The default prior is
        # Normal(0, 1); override it via the priors config under the
        # ``init_{var}`` name. Applies to both deterministic and
        # stochastic (latent_normal) latents. Latents without a lag term
        # never read their carry state, so no init parameter is emitted.
        latent_init_rvs: dict[str, Any] = {}
        for var in sorted(set(latent) & set(endo_lag_bases)):
            # _ensure_dims forces the per-unit (n_units,) shape even when
            # the override was authored as a scalar prior.
            latent_init_rvs[var] = _ensure_dims(
                priors[f"init_{var}"], ("unit",)
            ).create_variable(f"init_{var}")

        # Exog lags use scan carry state (restored in #395 after pytensor#2252 / #333).

        discrete_uniform_nodes: dict[str, Any] = {}
        for var in discrete_bernoulli_vars:
            discrete_uniform_nodes[var] = pm.Uniform(
                f"discrete_uniforms_{var}",
                lower=0.0,
                upper=1.0,
                shape=(n_times, n_units),
            )
        for var in discrete_count_vars:
            discrete_uniform_nodes[var] = pm.Uniform(
                f"discrete_uniforms_{var}",
                lower=0.0,
                upper=1.0,
                shape=(n_times, n_units),
            )

        # do()-intervention override channel, one per endogenous var (incl.
        # latent), defaulting to all-NaN (no-op).  ``pm.do()`` graph surgery
        # on the top-level free RV / Deterministic named ``var`` cannot sever
        # the *internal* scan recursion: lag()/contemporaneous references
        # inside ``step_fn`` are resolved from the Python-level ``new_endo`` /
        # ``prev_endo`` dicts, which are built from this step's own structural
        # computation and never re-read the outer ``var`` node. Without this
        # channel, an intervention on an endogenous var is applied only
        # cosmetically to the reported value at the intervened timestep and
        # is invisible to every other equation and to future timesteps'
        # lag() terms -- issue #327 item 2. Wiring a switchable sequence
        # directly into ``step_fn`` (mirrors the exogenous pm.Data path,
        # which already propagates correctly) fixes this: ``do()`` sets
        # ``_do_intervene_{var}`` (see ``simulate._scan_do_intervention``)
        # and every downstream consumer inside the scan -- same timestep or
        # later -- sees the severed value.
        # ``pm.Data`` rejects NaN-valued arrays outright (it treats them as a
        # request for missing-data auto-imputation), so this NaN-sentinel
        # override channel is registered as a plain shared variable instead
        # -- ``pm.set_data`` only requires ``model[name]`` to resolve to a
        # ``SharedVariable``, which does not require going through
        # ``pm.Data()``.
        intervene_keys = [var for var in endo_keys if var not in slots.drop_intervene]
        do_intervene_nodes: dict[str, Any] = {}
        for var in intervene_keys:
            shared = pytensor.shared(
                np.full((n_times, n_units), np.nan, dtype="float64"),
                name=f"_do_intervene_{var}",
            )
            scan_model.register_data_var(shared)
            do_intervene_nodes[var] = shared

        schedule_node = None
        if slots.schedule_name is not None:
            assert policy_plan is not None and policy_plan.schedule is not None
            sched = np.asarray(policy_plan.schedule, dtype="float64")
            schedule_values = np.broadcast_to(sched[:, None], (n_times, n_units)).copy()
            schedule_node = pytensor.shared(
                schedule_values,
                name=slots.schedule_name,
                broadcastable=(False, False),
            )
            scan_model.register_data_var(schedule_node)

        layout = _ScanLayout(
            sequences=(
                *[("exog", name) for name in exog_keys],
                *[("obs_carry", name) for name in observed_carry_vars],
                *[("latent_innov", name) for name in stochastic_latent],
                *[("carry_residual", name) for name in stochastic_carry_vars],
                *[("discrete", name) for name in discrete_bernoulli_vars],
                *[("discrete", name) for name in discrete_count_vars],
                *[("intervene", name) for name in intervene_keys],
                *(
                    [("schedule", slots.schedule_name)]
                    if schedule_node is not None and slots.schedule_name is not None
                    else ()
                ),
            ),
            carries=(
                *[("endo", name) for name in endo_keys],
                *[("adstock", name) for name in adstock_keys],
                *[("exog_lag", name) for name in exog_lag_bases],
            ),
            trailing=(
                tuple(("mean", var) for var in carry_mu_vars)
                + (
                    (("action", slots.action_name),)
                    if slots.action_name is not None
                    else ()
                )
                + tuple(("log_rate", var) for var in rate_clip_vars)
            ),
        )
        sequence_by_group = {
            "exog": exog_data_nodes,
            "obs_carry": observed_carry_nodes,
            "latent_innov": latent_innovation_nodes,
            "carry_residual": carry_residual_nodes,
            "discrete": discrete_uniform_nodes,
            "intervene": do_intervene_nodes,
            "schedule": (
                {slots.schedule_name: schedule_node}
                if schedule_node is not None and slots.schedule_name is not None
                else {}
            ),
        }
        # PyMC 6.3.2 / PyTensor 3.3.6 shared-to-constant cloning can make a
        # singleton unit axis broadcastable *after* scan traces its inner
        # inputs (#85). Declare the existing fixed panel shape before tracing,
        # consistently for data, innovations, interventions and carry states.
        # SpecifyShape retains the shared values: it does not freeze the
        # generative model. Revisit when both JAX conversion paths support
        # singleton scans without these declarations at our dependency floor.
        sequences = [
            pt.specify_shape(sequence_by_group[label][name], (n_times, n_units))
            for label, name in layout.sequences
        ]

        initial_nodes: dict[str, str] = {}
        initial_tensors: dict[str, Any] = {}
        if coherent:
            for base in sorted(set(endo_lag_bases) | set(exog_lag_bases)):
                name = f"_initial_state_{base}"
                initial_nodes[base] = name
                values = init_endo[base] if base in init_endo else init_exog_lag[base]
                initial_tensors[base] = pm.Data(name, values)

        def _carry_init(group: str, name: str) -> Any:
            if group == "endo":
                if name in latent_init_rvs:
                    return latent_init_rvs[name]
                if name in initial_tensors:
                    return initial_tensors[name]
                return pt.as_tensor_variable(init_endo[name])
            if group == "adstock":
                return pt.as_tensor_variable(init_adstock[name])
            if name in initial_tensors:
                return initial_tensors[name]
            return pt.as_tensor_variable(init_exog_lag[name])

        outputs_info = [
            pt.specify_shape(_carry_init(group, name), (n_units,))
            for group, name in layout.carries
        ]
        outputs_info += [None for _ in layout.trailing]

        # Non-sequences: all parameters
        non_seq_list: list[Any] = []
        non_seq_names: list[str] = []
        beta_component_names: dict[str, list[str]] = {}
        non_seq_list.append(use_observed_carry)
        non_seq_names.append("_use_observed_carry")
        if use_mean_carry is not None:
            non_seq_list.append(use_mean_carry)
            non_seq_names.append("_use_mean_carry")
        non_seq_list.append(discrete_scan_rng)
        non_seq_names.append("_discrete_scan_rng")
        for var in endo_keys:
            if beta_rvs[var] is not None:
                beta_component_names[var] = []
                n_flat = len(
                    get_free_predictor_columns(
                        reg_by_lhs[var],
                        pooling=pooling,
                        panel_info=panel_info,
                        exclude_variables=pooled_by_lhs.get(var, ()),
                    )
                )
                for idx in range(n_flat):
                    component_name = f"beta_{var}__{idx}"
                    non_seq_list.append(beta_rvs[var][idx])
                    non_seq_names.append(component_name)
                    beta_component_names[var].append(component_name)
        for name, rv in tparam_rvs.items():
            non_seq_list.append(rv)
            non_seq_names.append(name)
        for var in endo_keys:
            if var in alpha_rvs:
                non_seq_list.append(alpha_rvs[var])
                non_seq_names.append(f"alpha_{var}")
        for var in endo_keys:
            for svar, srv in slope_rvs.get(var, {}).items():
                non_seq_list.append(srv)
                non_seq_names.append(f"slope_{var}_{svar}")
        for name, rv in byvar_rvs.items():
            non_seq_list.append(rv)
            non_seq_names.append(f"beta_{name}")
        for var in stochastic_latent:
            non_seq_list.append(sigma_rvs[var])
            non_seq_names.append(f"sigma_{var}")
        for var in discrete_sample_vars:
            if families.get(var, "gaussian") == "negbinomial":
                non_seq_list.append(scan_model[f"alpha_disp_{var}"])
                non_seq_names.append(f"alpha_disp_{var}")

        # Custom per-unit noise priors need the same contract as pooled
        # coefficients/transform parameters, or rewrites can lose the output's
        # singleton metadata. Normalize by declared dimensions at this seam.
        non_seq_list = [
            pt.specify_shape(value, (n_units,))
            if scan_model.named_vars_to_dims.get(value.name) == ("unit",)
            else value
            for value in non_seq_list
        ]

        def _unpack_step(args: tuple[Any, ...]) -> dict[str, Any]:
            n_seq = len(layout.sequences)
            n_carry = len(layout.carries)
            seq_body = args[:n_seq]
            carry_args = args[n_seq : n_seq + n_carry]
            ns_args = args[n_seq + n_carry :]
            grouped: dict[str, dict[str, Any]] = {}
            for (group, name), value in zip(layout.sequences, seq_body, strict=True):
                grouped.setdefault(group, {})[name] = value
            carried: dict[str, dict[str, Any]] = {}
            for (group, name), value in zip(layout.carries, carry_args, strict=True):
                carried.setdefault(group, {})[name] = value
            ns_map = dict(zip(non_seq_names, ns_args, strict=True))
            schedule = grouped.get("schedule", {})
            discrete = grouped.get("discrete", {})
            count_names = set(discrete_count_vars)
            prev_adstock = carried.get("adstock", {})
            return {
                "schedule_t": (
                    schedule.get(slots.schedule_name) if slots.schedule_name else None
                ),
                "exog_t": grouped.get("exog", {}),
                "obs_carry_t": grouped.get("obs_carry", {}),
                "latent_innov_t": grouped.get("latent_innov", {}),
                "carry_residual_t": grouped.get("carry_residual", {}),
                "discrete_uniform_t": {
                    name: value
                    for name, value in discrete.items()
                    if name not in count_names
                },
                "count_uniform_t": {
                    name: value
                    for name, value in discrete.items()
                    if name in count_names
                },
                "do_intervene_t": grouped.get("intervene", {}),
                "prev_endo": carried.get("endo", {}),
                "prev_adstock": prev_adstock,
                "new_adstock": dict(prev_adstock),
                "prev_exog": carried.get("exog_lag", {}),
                "ns_map": ns_map,
                "new_endo": {},
                "carry_mu": {},
                "unclipped_log_rate": {},
                "use_observed_carry_t": ns_map["_use_observed_carry"],
            }

        def _make_advance(state: dict[str, Any]):
            exog_t = state["exog_t"]
            new_endo = state["new_endo"]
            prev_endo = state["prev_endo"]
            prev_exog = state["prev_exog"]
            prev_adstock_state = state["prev_adstock"]
            new_adstock = state["new_adstock"]
            current_transform: dict[str, Any] = {}
            ns_map = state["ns_map"]
            obs_carry_t = state["obs_carry_t"]
            latent_innov_t = state["latent_innov_t"]
            carry_residual_t = state["carry_residual_t"]
            discrete_uniform_t = state["discrete_uniform_t"]
            count_uniform_t = state["count_uniform_t"]
            do_intervene_t = state["do_intervene_t"]
            carry_mu = state["carry_mu"]
            unclipped_log_rate = state["unclipped_log_rate"]
            use_observed_carry_t = state["use_observed_carry_t"]

            def _advance(var: str) -> None:
                beta_names = beta_component_names.get(var)
                beta = (
                    [ns_map[name] for name in beta_names]
                    if beta_names is not None
                    else None
                )
                resolver = _make_scan_resolver(
                    exog_t,
                    new_endo,
                    prev_endo,
                    prev_exog,
                    transform_map,
                    ns_map,
                    prev_adstock_state,
                    new_adstock,
                    current_transform,
                    n_units,
                )
                mu = build_mu(mu_specs[var], resolver, beta, pt.zeros(n_units))
                if f"alpha_{var}" in ns_map:
                    mu = mu + ns_map[f"alpha_{var}"]
                for svar in slope_vars:
                    skey = f"slope_{var}_{svar}"
                    if skey in ns_map:
                        x_val = exog_t.get(svar, new_endo.get(svar, pt.zeros(n_units)))
                        mu = mu + ns_map[skey] * x_val
                for bname in sorted(pooled_by_lhs.get(var, ())):
                    bkey = f"beta_{bname}"
                    if bkey in ns_map:
                        x_val = exog_t.get(
                            bname, new_endo.get(bname, pt.zeros(n_units))
                        )
                        mu = mu + ns_map[bkey] * x_val

                if var in rate_clip_set:
                    # Structural log-rate, before the do() switch and before
                    # the numerical clip. The reported deterministic warns
                    # from this tensor; the likelihood still uses the clip.
                    unclipped_log_rate[var] = pt.as_tensor_variable(mu)
                family = families.get(var, "gaussian")
                if gaussian_panel:
                    carry_mu[var] = mu
                if var in latent:
                    if var in stochastic_latent_set:
                        sigma_val = ns_map[f"sigma_{var}"]
                        new_endo[var] = mu + sigma_val * latent_innov_t[var]
                    else:
                        new_endo[var] = mu
                elif var in fitted_gaps:
                    if family in _SCAN_RATE_FAMILIES:
                        mu = pt.clip(mu, -_SCAN_MU_CLIP_BOUND, _SCAN_MU_CLIP_BOUND)
                    mean = _response_structural_mean(mu, family)
                    carry_mu[var] = mean
                    new_endo[var] = pt.switch(
                        use_observed_carry_t, obs_carry_t[var], mean
                    )
                elif var in discrete_sample_set:
                    if family == "bernoulli":
                        p = 1.0 / (1.0 + pt.exp(-mu))
                        carry_mu[var] = p
                        sampled_state = pt.cast(discrete_uniform_t[var] < p, "float64")
                    elif family == "poisson":
                        rate = pt.exp(
                            pt.clip(mu, -_SCAN_MU_CLIP_BOUND, _SCAN_MU_CLIP_BOUND)
                        )
                        carry_mu[var] = rate
                        sampled_state = _discrete_count_ppf(
                            count_uniform_t[var],
                            lambda k: pt.gammaincc(k + 1.0, rate),
                        )
                    elif family == "negbinomial":
                        rate = pt.exp(
                            pt.clip(mu, -_SCAN_MU_CLIP_BOUND, _SCAN_MU_CLIP_BOUND)
                        )
                        carry_mu[var] = rate
                        alpha_disp = ns_map[f"alpha_disp_{var}"]
                        p_nb = alpha_disp / (alpha_disp + rate)
                        sampled_state = _discrete_count_ppf(
                            count_uniform_t[var],
                            lambda k: pt.betainc(alpha_disp, k + 1.0, p_nb),
                        )
                    else:
                        raise RuntimeError(
                            f"unexpected discrete family {family!r} for {var!r}"
                        )
                    if not generative and (
                        var in discrete_carry_vars
                        or var in unlagged_observed_parent_set
                    ):
                        obs_state = obs_carry_t[var]
                        observed_or_sampled = pt.switch(
                            pt.isnan(obs_state), sampled_state, obs_state
                        )
                        propagated = pt.switch(
                            use_observed_carry_t, observed_or_sampled, sampled_state
                        )
                    else:
                        propagated = sampled_state
                    if "_use_mean_carry" in ns_map:
                        propagated = pt.switch(
                            ns_map["_use_mean_carry"], carry_mu[var], propagated
                        )
                    new_endo[var] = propagated
                elif var in stochastic_carry_vars:
                    carry_mu[var] = mu
                    sampled_state = mu + carry_residual_t[var]
                    if generative:
                        # The generative graph cannot condition future states on
                        # observations, even when its legacy carry flag is set.
                        new_endo[var] = sampled_state
                    else:
                        obs_state = obs_carry_t[var]
                        observed_or_sampled = pt.switch(
                            pt.isnan(obs_state), sampled_state, obs_state
                        )
                        new_endo[var] = pt.switch(
                            use_observed_carry_t,
                            observed_or_sampled,
                            sampled_state,
                        )
                elif var in unlagged_observed_parent_set:
                    # Continuous non-Gaussian parent (Student-t). The
                    # likelihood mean stays structural; children read the
                    # observation when estimation carry is on.
                    carry_mu[var] = mu
                    obs_state = obs_carry_t[var]
                    observed_or_structural = pt.switch(
                        pt.isnan(obs_state), mu, obs_state
                    )
                    new_endo[var] = pt.switch(
                        use_observed_carry_t, observed_or_structural, mu
                    )
                elif family == "bernoulli":
                    new_endo[var] = 1.0 / (1.0 + pt.exp(-mu))
                elif family in ("poisson", "negbinomial"):
                    # See ``_SCAN_MU_CLIP_BOUND`` above for why this clip
                    # exists and when it can bias results.
                    new_endo[var] = pt.exp(
                        pt.clip(mu, -_SCAN_MU_CLIP_BOUND, _SCAN_MU_CLIP_BOUND)
                    )
                else:
                    new_endo[var] = mu
                if gaussian_panel and not coherent and var not in stochastic_carry_vars:
                    observed = obs_carry_t[var]
                    new_endo[var] = pt.switch(
                        pt.neq(use_observed_carry_t, 0) & ~pt.isnan(observed),
                        observed,
                        new_endo[var],
                    )
                # Sever the structural equation for this timestep when a
                # do()-intervention value is present (non-NaN). This must
                # happen *inside* the scan, before any later var in this same
                # timestep or the next timestep's carry resolves ``var``
                # contemporaneously/via lag() -- see the do_intervene_nodes
                # comment above for why graph surgery on the outer model
                # cannot reach here.
                new_endo[var] = pt.switch(
                    pt.isnan(do_intervene_t[var]),
                    new_endo[var],
                    do_intervene_t[var],
                )

            return _advance

        def _pack_outputs(state: dict[str, Any], action: Any) -> list[Any]:
            packed: list[Any] = []
            for group, name in layout.carries:
                if group == "endo":
                    packed.append(state["new_endo"][name])
                elif group == "adstock":
                    packed.append(state["new_adstock"][name])
                else:
                    packed.append(state["exog_t"].get(name, pt.zeros(n_units)))
            for group, name in layout.trailing:
                if group == "action":
                    packed.append(action)
                elif group == "log_rate":
                    packed.append(state["unclipped_log_rate"][name])
                else:
                    packed.append(state["carry_mu"][name])
            return packed

        def _set_step(*args: Any) -> list[Any]:
            state = _unpack_step(args)
            advance = _make_advance(state)
            for var in endo_keys:
                advance(var)
            return _pack_outputs(state, None)

        def _policy_step(*args: Any) -> list[Any]:
            assert policy_plan is not None
            state = _unpack_step(args)
            advance = _make_advance(state)
            for var in policy_plan.before:
                advance(var)
            action = _policy_step_action(
                policy_plan,
                schedule_t=state["schedule_t"],
                new_endo=state["new_endo"],
                exog_t=state["exog_t"],
                prev_endo=state["prev_endo"],
                prev_exog=state["prev_exog"],
                scaling=policy_scaling,
                unit_labels=units,
                unit_col=panel_info.unit,
                n_units=n_units,
            )
            if policy_plan.target in endo_set:
                state["new_endo"][policy_plan.target] = action
            else:
                state["exog_t"][policy_plan.target] = action
            for var in policy_plan.after:
                advance(var)
            return _pack_outputs(state, action)

        # PyTensor traces only the function passed to scan. The set= trace
        # therefore contains no policy names, and the policy trace never
        # flattens the plan back into the equation loop.
        step_fn = _set_step if policy_plan is None else _policy_step

        results = pytensor.scan(
            fn=step_fn,
            sequences=sequences,
            outputs_info=outputs_info,
            non_sequences=non_seq_list,
            n_steps=n_times,
            strict=True,
            return_updates=False,
        )

        if not isinstance(results, list):
            results = [results]

        carry_mu_results: dict[str, Any] = {
            var: results[layout.index("mean", var)] for var in carry_mu_vars
        }
        if slots.action_name is not None:
            pm.Deterministic(
                slots.action_name,
                results[layout.index("action", slots.action_name)],
            )

        scan_model._pathmc_unclipped_log_rate = {
            var: results[layout.index("log_rate", var)] for var in rate_clip_vars
        }

        block_outputs: dict[str, Any] = {}
        if not coherent:
            for block, chol in block_chols.items():
                joint = residual_structure.emit(
                    list(block),
                    carry_mu_results,
                    {
                        v: _reshape_to_panel(data_sorted, v, n_units, n_times)
                        for v in block
                    },
                    priors,
                    chol=chol,
                )
                for i, var in enumerate(block):
                    block_outputs[var] = joint[..., i]

        # --- emit deterministics and free RVs ---
        for var in endo_keys:
            carry_all = results[layout.index("endo", var)]  # (n_times, n_units)
            mu_all = carry_mu_results.get(var, carry_all)
            if var in latent:
                if var in stochastic_latent_set:
                    pm.Deterministic(var, mu_all)
                else:
                    pm.Deterministic(f"mu_{var}", mu_all)
                continue

            pm.Deterministic(f"mu_{var}", mu_all)
            # Value downstream equations consumed. The observation RV is an
            # independent likelihood draw.
            if var in discrete_sample_set:
                pm.Deterministic(f"_scan_draw_{var}", carry_all)

            family = families.get(var, "gaussian")

            if coherent or (
                generate_sparse_trajectories
                and (var in stochastic_carry_vars or var in discrete_sample_set)
            ):
                states = (
                    pt.cast(carry_all, "int64")
                    if var in discrete_sample_set
                    else carry_all
                )
                outcome = pm.Deterministic(var, states)
            elif var in block_outputs:
                outcome = pm.Deterministic(var, block_outputs[var])
            else:
                dist, mean_arg, kwargs = _scan_likelihood(
                    var, family, scan_model, sigma_rvs
                )
                if var in fitted_gaps:
                    # The conditional mean may depend on an earlier gap via
                    # the scan. A reference RV supplies the centered gap value
                    # without creating a cycle. Its density cancels here,
                    # leaving the structural family density at that value.
                    masked = sparse_panel_data[var]
                    mask = np.ma.getmaskarray(masked)
                    gap = gaps[var]
                    gap_dist = dist.dist(
                        **kwargs, **{mean_arg: mu_all[gap_indices[var]]}
                    )
                    reference_logp = pm.logp(gap, gap)
                    # A proposal outside the support already has zero density
                    # under the reference RV. Avoid subtracting infinities.
                    correction = pt.switch(
                        pt.isinf(reference_logp),
                        0.0,
                        pm.logp(gap_dist, gap) - reference_logp,
                    )
                    pm.Potential(f"_gap_logp_{var}", correction)
                    measured = dist(
                        f"{var}_observed",
                        **kwargs,
                        **{mean_arg: mu_all[~mask]},
                        observed=masked.compressed(),
                    )
                    replicated = pt.set_subtensor(carry_all[~mask], measured)
                    outcome = pm.Deterministic(
                        var, pt.switch(use_observed_carry, replicated, carry_all)
                    )
                else:
                    shape: dict[str, Any] = {"shape": (n_times, n_units)}
                    if var in sparse_panel_data and not generative:
                        shape = {"observed": sparse_panel_data[var]}
                    outcome = dist(var, **kwargs, **{mean_arg: mu_all}, **shape)
            if generative and var in sparse_panel_data:
                mask = np.ma.getmaskarray(sparse_panel_data[var])
                pm.Deterministic(f"{var}_unobserved", outcome[mask])

    scan_model._pathmc_panel_scan = PanelScanInfo(
        sort_idx=sort_idx,
        reverse_idx=reverse_idx,
        n_units=n_units,
        n_times=n_times,
        unit_labels=units,
        time_values=time_values,
        gaussian_states=tuple(endo_keys) if coherent else (),
        sparse_outcomes=tuple(sorted(sparse_panel_data)),
        carry_noise=tuple(
            rv.name
            for nodes in (carry_white_nodes, discrete_uniform_nodes)
            for rv in nodes.values()
        ),
        initial_nodes=initial_nodes,
        initial_values=initial_values,
        exogenous=tuple(exog_keys),
        policy_action=slots.action_name,
    )
    return scan_model
