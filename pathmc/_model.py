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
"""PathModel: the primary user-facing object returned by model()."""

from __future__ import annotations

import ast
import sys
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal, TYPE_CHECKING, overload

import arviz as az
import graphviz
import narwhals.stable.v1 as nw
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr
from narwhals.stable.v1.typing import IntoFrame, IntoFrameT

from pathmc._query import QueryCache, mean_scenarios, current_data
from pathmc._query import run_prediction as _run_prepared_prediction
from pathmc.compile import (
    _requires_rectangular_panel,
    _build_lag_map,
    _identify_residual_blocks,
    _scan_discrete_sample_vars,
    _scan_term_base_vars,
    build_design_matrix,
    compile_to_pymc,
    get_predictor_columns,
    lag_base_kinds,
    required_initial_keys,
    validate_panel_scan_shape,
    _warn_scan_rate_clip_at_fixed_coefficients,
)
from pathmc.effects import (
    EffectResult,
    _has_labeled_terms,
    build_effects_summary,
    build_standardized_effects,
    compute_path_effect,
)
from pathmc.falsify import FalsificationResult, falsify_graph as _falsify_graph
from pathmc.graph import GraphInfo, build_graph
from pathmc.identify import (
    ConditionalIndependence,
    ImplicationTestResult,
    adjustment_sets as _adjustment_sets,
    collider_warnings as _collider_warnings,
    frontdoor_identifiable as _frontdoor_identifiable,
    implied_independences as _implied_independences,
    is_identifiable as _is_identifiable,
    optimal_adjustment_set as _optimal_adjustment_set,
    test_implications as _test_implications,
)
from pathmc.introspect import (
    EquationList,
    ModelEquations,
    PriorTable,
    build_dag_viz,
    build_equations,
    build_measurement_priors,
    build_priors,
    describe_do_graph,
)
from pathmc.interpret import (
    InterpretResult,
    comparisons as _interpret_comparisons,
    datagrid as _datagrid,
    predictions as _interpret_predictions,
    slopes as _interpret_slopes,
)
from pathmc.panel import (
    InitialBaseline,
    PanelInfo,
    attach_composite_unit,
    build_panel_info,
    drop_composite_unit,
    freeze_baseline,
    normalize_initial_states,
    observed_means_by_time,
)
from pathmc._warnings import _user_stacklevel
from pathmc.measurement import (
    _check_identification,
    identification_warnings,
)
from pathmc.parse import Spec, parse_spec
from pathmc.sem import check_formulation, compile_marginal
from pathmc.sem_spec import ResolvedMeasurement, resolve_measurement
from pathmc.sem_report import SEMReport
from pathmc.sem_results import FitMeasures
from pathmc.refute import PlaceboRefutationResult, refute_placebo as _refute_placebo
from pathmc.sensitivity import SensitivityResult, compute_sensitivity
from pathmc.scaling import (
    ScaleContext,
    Scaling,
    ScalingFactors,
    fit_scaling,
    validate_scaling_config,
)
from pathmc.simulate import (
    DoResult,
    EstimandResult,
    _forced_generative_carry,
    _to_business_units,
    _unscale_do_dataset,
    run_counterfactual,
    run_do_panel_unified,
    run_do_static_panel,
    run_do_pymc,
    _stack_sample,
)

if TYPE_CHECKING:
    from pathmc.adjustment import AdjustmentModel
    from pathmc.policy import TreatmentPolicy
    from pathmc.policy_result import PolicyRun

__all__ = ["DoResult", "EstimandResult", "PathModel", "model", "simulate"]

#: pm.Data flag on scan-compiled panel models. 1 makes the scan carry the
#: observed previous value of a lagged endogenous variable, 0 makes it carry
#: the model's own simulated value.
_OBSERVED_CARRY_FLAG = "_use_observed_carry"


@contextmanager
def _observed_carry(pymc_model: pm.Model, enabled: bool) -> Iterator[None]:
    """Temporarily set the observed-carry flag, restoring the old value.

    A no-op on models without the flag (anything but a scan-compiled panel
    model with a lagged endogenous term).
    """
    if _OBSERVED_CARRY_FLAG not in pymc_model.named_vars:
        yield
        return

    flag = pymc_model[_OBSERVED_CARRY_FLAG]
    previous = flag.get_value()
    flag.set_value(np.array(int(enabled), dtype="int8"))
    try:
        yield
    finally:
        flag.set_value(previous)


def _reject_hsgp_out_of_bounds(
    spec: Spec,
    data: nw.DataFrame,
    interventions: Mapping[str, float | np.ndarray],
) -> None:
    """Raise when an intervention falls outside an HSGP basis boundary."""
    from pathmc.hsgp import hsgp_intervention_bounds

    hsgp_bounds = hsgp_intervention_bounds(spec, data)
    for var, val in interventions.items():
        if var not in hsgp_bounds:
            continue
        lo, hi = hsgp_bounds[var]
        if isinstance(val, np.ndarray):
            outside = float(val.min()) < lo or float(val.max()) > hi
            val_desc = f"[{float(val.min()):.2f}, {float(val.max()):.2f}]"
        else:
            outside = val < lo or val > hi
            val_desc = f"{val:.2f}"
        if outside:
            raise ValueError(
                f"Intervention value {val_desc} for '{var}' is outside "
                f"the HSGP basis boundary [{lo:.2f}, {hi:.2f}] frozen "
                f"from the fitted data. Beyond this boundary the basis "
                f"eigenfunctions alias, so the result would be "
                f"meaningless rather than an extrapolation. Refit with "
                f"a larger c or an explicit L to widen the valid "
                f"region."
            )


def _scale_set_for_bounds(
    interventions: Mapping[str, float | np.ndarray],
    factors: ScalingFactors | None,
    data: nw.DataFrame,
) -> Mapping[str, float | np.ndarray]:
    """Convert user-facing (business-unit) interventions to internal units.

    HSGP boundary checks run against already-scaled ``_data``, so the values
    they see must be in the same units the model compiled. The extrapolation
    warning does not: it compares the business-unit query to the business-unit
    observed column. Non-numeric values, including categorical labels, have no
    scale factor and are left out so a mixed intervention map can be passed
    through.
    """
    if factors is None:
        return interventions
    out: dict[str, float | np.ndarray] = {}
    for var, val in interventions.items():
        if isinstance(val, (str, bytes)):
            continue
        array = np.asarray(val)
        if array.dtype.kind not in "biuf":
            continue
        vals = array.astype(float, copy=False)
        if vals.ndim == 0:
            vals = np.full(len(data), float(vals))
        elif vals.size != len(data):
            vals = np.broadcast_to(vals.reshape(-1, 1), (vals.size, len(data)))
        out[var] = np.asarray(
            factors.to_internal(
                vals,
                kind="regressor",
                dims=ScaleContext(term=var, data=data),
            )
        ).ravel()
    return out


def _business_observation_frame(
    data: nw.DataFrame,
    factors: ScalingFactors | None,
) -> nw.DataFrame:
    """Observed columns in the units interventional queries are specified in."""
    if factors is None or not factors:
        return data
    columns = factors.columns_present_in(data.columns)
    if not columns:
        return data
    return factors.to_business(
        data,
        kind="regressor",
        dims=ScaleContext(columns=columns),
    )


def _layout_unscaled_column(
    raw: np.ndarray,
    template: xr.DataArray,
    scan_info: Any | None,
) -> np.ndarray:
    """Reshape a per-row business-unit vector to match *template*."""
    sizes = tuple(int(template.sizes[d]) for d in template.dims)
    if scan_info is not None:
        mat = raw[scan_info.sort_idx].reshape(scan_info.n_units, scan_info.n_times).T
        if mat.shape == sizes:
            return mat
    if raw.shape == sizes:
        return raw
    raise ValueError(
        f"Cannot align unscaled column of length {raw.size} to observed_data "
        f"shape {sizes}. Shapes must match exactly; an equal element count "
        "does not establish dimension alignment."
    )


def _unscale_predict_groups(
    idata: Any,
    prediction_data: nw.DataFrame,
    fitted_data: nw.DataFrame,
    scaling_factors: ScalingFactors,
    scan_info: Any | None,
) -> None:
    """Map posterior_predictive and observed_data to business units in place.

    ``observed_data`` is always rebuilt from the internal-scale fitted
    *data* frame so a second ``predict()`` call does not double-unscale.
    """
    pp = getattr(idata, "posterior_predictive", None)
    if pp is not None:
        for var in list(pp.data_vars):
            pp[var] = _to_business_units(
                var, pp[var], prediction_data, scaling_factors, scan_info
            )
    obs = getattr(idata, "observed_data", None)
    if obs is None:
        return
    for var in list(obs.data_vars):
        if not scaling_factors.has_factor(var) or var not in fitted_data.columns:
            continue
        raw = np.asarray(
            scaling_factors.to_business(
                np.asarray(fitted_data[var].to_numpy(), dtype=float),
                kind="outcome",
                dims=ScaleContext(term=var, data=fitted_data),
            )
        )
        template = obs[var]
        values = _layout_unscaled_column(raw, template, scan_info)
        obs[var] = xr.DataArray(
            values,
            dims=template.dims,
            coords={d: template.coords[d] for d in template.coords},
        )


def _scale_scalar_intervention(var: str, val: float, factors: ScalingFactors) -> float:
    """Divide a unit-less scalar by a uniform fitted factor, or raise."""
    try:
        return float(
            factors.to_internal(
                val,
                kind="regressor",
                dims=ScaleContext(term=var, scalar="uniform"),
            )
        )
    except ValueError as exc:
        raise ValueError(
            f"Cannot apply per-unit scaling of {var!r} to a single scalar. "
            "Use do() on the panel, or pass a value already in scaled units "
            "on a model with a single global scale."
        ) from exc


def _raw_basis_input_vars(spec: Spec) -> set[str]:
    """Collect basis inputs whose declared units scaling must preserve."""
    from pathmc.basis import get_basis

    return {
        term.basis.variable
        for reg in spec.regressions
        for term in reg.terms
        if term.basis is not None
        and get_basis(term.basis.name).capabilities.requires_raw_input_units
    }


def _exclude_scaled_basis_inputs(
    scaling: Scaling | ScalingFactors,
    basis_inputs: set[str],
    target_columns: set[str],
    channel_columns: set[str],
) -> tuple[Scaling | ScalingFactors, set[str]]:
    """Preserve basis input units and report any requested scale exclusions."""
    if isinstance(scaling, ScalingFactors):
        excluded = {
            column
            for column in basis_inputs & (target_columns | channel_columns)
            if scaling.has_factor(column)
        }
        scaling = scaling.without_columns(excluded)
    elif isinstance(scaling, Scaling):
        excluded = set()
        if scaling.target is not None:
            excluded.update(basis_inputs & target_columns)
        if scaling.channel is not None:
            excluded.update(basis_inputs & channel_columns)
    else:
        return scaling, set()

    if excluded:
        warnings.warn(
            "Scaling was requested for basis input column(s) "
            f"{sorted(excluded)}, but those columns remain in their declared "
            "units so the basis parameters retain their meaning. Scaling is "
            "also skipped for plain-regressor uses of the same columns.",
            UserWarning,
            stacklevel=3,
        )
    return scaling, excluded


def _exclude_categorical_scaling(
    factors: ScalingFactors,
    categorical_vars: set[str],
) -> ScalingFactors:
    """Return fitted factors without categorical source columns.

    Numeric category labels identify groups rather than magnitudes. Filtering
    here also protects callers that reuse a pre-fitted ``ScalingFactors``
    object containing a column that is categorical in the current model.
    """
    if not any(factors.has_factor(column) for column in categorical_vars):
        return factors
    return factors.without_columns(categorical_vars)


def _warn_extrapolation(
    data: nw.DataFrame, interventions: Mapping[str, float | np.ndarray]
) -> None:
    """Warn when a numeric intervention is outside its observed data range.

    String, categorical, and object columns have no numeric range. Skipping
    them here means callers can pass a mixed intervention map without a
    private pre-filter, and a numeric-looking label is not cast to float.
    """
    for var, val in interventions.items():
        if var not in data.columns:
            continue
        column = np.asarray(data[var].to_numpy())
        if column.dtype.kind not in "biuf":
            continue
        col_min = data[var].min()
        col_max = data[var].max()
        if col_min is None or col_max is None:
            continue
        lo = float(col_min)
        hi = float(col_max)
        try:
            values = np.asarray(val, dtype=float)
        except (TypeError, ValueError):
            continue
        if values.ndim != 0:
            if values.size == 0:
                continue
            val_lo, val_hi = float(values.min()), float(values.max())
            out_of_range = val_lo < lo or val_hi > hi
            val_desc = f"[{val_lo:.2f}, {val_hi:.2f}]"
        else:
            value = float(values)
            out_of_range = value < lo or value > hi
            val_desc = f"{value:.2f}"
        if out_of_range:
            warnings.warn(
                f"Intervention value {val_desc} for '{var}' is outside "
                f"the observed data range [{lo:.2f}, {hi:.2f}]. Results are "
                "extrapolations and should be interpreted with caution.",
                UserWarning,
                stacklevel=3,
            )


def _expr_names(expr: str) -> set[str]:
    """Identifiers in a ``prob`` expression, excluding the ``np`` helper."""
    tree = ast.parse(expr, mode="eval")
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id != "np"
    }


def _per_unit_intervention(val: float | np.ndarray) -> bool:
    """True when an intervention is stored on a ``unit`` axis.

    Matches ``_broadcast_intervention``: a constant vector collapses to a
    scalar and is not a per-unit axis.
    """
    try:
        values = np.asarray(val, dtype=float).ravel()
    except (TypeError, ValueError):
        return False
    return values.size > 1 and int(np.unique(values).size) > 1


def _aligned_draw_namespace(result: DoResult, names: set[str]) -> dict[str, np.ndarray]:
    """Draws for *names* stacked on the same ``(chain, draw[, unit])`` axis.

    A variable with no ``unit`` dim is a constant across units (scalar
    intervention or exogenous fill). It is repeated onto ``unit`` so the
    comparison is elementwise. This must not be used to repeat an outcome
    that was averaged over units; callers request unit-level means first.
    """
    arrays: dict[str, xr.DataArray] = {}
    for name in names:
        if name not in result.dataset:
            continue
        da = result.dataset[name]
        if "time" in da.dims:
            da = da.mean(dim="time")
        arrays[name] = da
    if not arrays:
        return {}
    if not any("unit" in da.dims for da in arrays.values()):
        return {name: _stack_sample(da) for name, da in arrays.items()}

    ref = next(da for da in arrays.values() if "unit" in da.dims)
    unit = ref.coords["unit"]
    expanded: list[xr.DataArray] = []
    order: list[str] = []
    for name, da in arrays.items():
        if "unit" not in da.dims:
            da = da.expand_dims(unit=unit)
        expanded.append(da)
        order.append(name)
    aligned = xr.align(*expanded, join="exact")
    out: dict[str, np.ndarray] = {}
    for name, da in zip(order, aligned, strict=True):
        stack_dims = [dim for dim in ("chain", "draw", "unit") if dim in da.dims]
        stacked = da.stack(sample=stack_dims).transpose("sample")
        out[name] = np.asarray(stacked.values)
    return out


class PathModel:
    """A compiled Bayesian path model.

    Created by :func:`pathmc.model`. Holds the parsed specification, graph
    structure, design matrices, and the compiled PyMC model.

    When *data* is ``None``, the model operates in **data-free mode**:
    introspection (``graph()``, ``equations()``, ``priors()``) and
    identification helpers work, but methods requiring data or a compiled
    PyMC model raise ``RuntimeError``.

    Parameters
    ----------
    spec : Spec
        Parsed model specification.
    graph_info : GraphInfo
        DAG with topological order and node classification.
    data : nw.DataFrame | None
        Observed data used to build design matrices. ``None`` for
        data-free DAG exploration.
    families : dict[str, str] | None
        Per-variable distribution families.
    panel_info : PanelInfo | None
        Panel metadata (unit/time structure).
    pooling : str | dict | None
        Pooling specification for hierarchical panel models.
    latent : set[str] | None
        Endogenous variables with no observed data column.
    priors : dict | None
        Custom prior configuration mapping parameter names to ``Prior``
        objects from ``pymc_extras``. Overrides are merged with defaults.
    scaling_factors : ScalingFactors | None
        Fitted scale factors applied to the data before compilation (see
        :class:`pathmc.Scaling`). Exposed via :attr:`fitted_scaling`.
    """

    def __init__(
        self,
        spec: Spec,
        graph_info: GraphInfo,
        data: nw.DataFrame | None,
        families: dict[str, str] | None = None,
        panel_info: PanelInfo | None = None,
        pooling: str | dict | None = None,
        latent: set[str] | None = None,
        priors: dict[str, Any] | None = None,
        scaling_factors: ScalingFactors | None = None,
        *,
        initial_internal: Mapping[str, np.ndarray] | None = None,
        initial_explicit: bool = False,
        formulation: str | None = None,
    ) -> None:
        from pathmc.priors import default_priors, merge_priors

        self._spec = spec
        # "marginal" or "conditional" for a measurement model, None otherwise.
        self._formulation = formulation
        self._graph_info = graph_info
        self._data = data
        self._panel_info = panel_info
        self._pooling = pooling
        self._latent: set[str] = latent if latent is not None else set()
        self._families: dict[str, str] = families if families is not None else {}
        from pathmc.categorical import categorical_terms

        self._categorical_terms = categorical_terms(spec)
        self._categorical_vars: set[str] = {
            call.variable for _, call in self._categorical_terms
        }
        # Original model() arguments, recorded so refutation can faithfully
        # re-fit on perturbed data. Set by model(); None for direct
        # construction (in which case refute_placebo raises).
        self._scaling_factors = scaling_factors
        self._initial_internal = (
            None
            if initial_internal is None
            else {
                name: np.asarray(values, dtype=float)
                for name, values in initial_internal.items()
            }
        )
        self._initial_explicit = initial_explicit
        self._initial_baseline: InitialBaseline | None = None
        self._construction: dict[str, Any] | None = None
        self._measurement: ResolvedMeasurement | None = None
        self._query_cache = QueryCache()
        # Fit-time data-basis state. Later compiles (predictions, set_priors)
        # replay it so knots are not recomputed on a query frame.
        self._frozen_basis_states: dict[Any, Any] | None = None
        self._prior_predictive_model: pm.Model | None = None

        defaults = default_priors(
            spec,
            families=self._families,
            pooling=pooling,
            latent=self._latent,
            panel_info=panel_info,
            data=data,
        )
        self._priors = merge_priors(defaults, priors)

        if data is None:
            self._design_matrices: dict[str, nw.DataFrame] = {}
            self._gen_model: pm.Model | None = None
            self._pymc_model: pm.Model | None = None
            self._idata: xr.DataTree | None = None
            return

        self._design_matrices = {}
        for reg in spec.regressions:
            missing: list[str] = []
            for t in reg.terms:
                if t.interaction_of is not None:
                    for v in t.interaction_of:
                        if v not in data.columns and v not in missing:
                            missing.append(v)
                elif t.variable not in data.columns:
                    missing.append(t.variable)
            if missing:
                cols = get_predictor_columns(
                    reg, pooling=pooling, panel_info=panel_info
                )
                self._design_matrices[reg.lhs] = nw.from_dict(
                    {c: np.array([], dtype=float) for c in cols},
                    backend=data.implementation,
                )
            else:
                self._design_matrices[reg.lhs] = build_design_matrix(
                    reg, data, pooling=pooling, panel_info=panel_info
                )

        self._compile()

    def _require_data(self, method_name: str) -> None:
        """Raise RuntimeError if the model has no data."""
        if self._data is None:
            raise RuntimeError(
                f"{method_name}() requires data. Create a data-bound model: "
                f"m = pathmc.model(spec, data=df)"
            )

    def _reject_measurement_model(self, method_name: str) -> None:
        """Raise for a method that does not yet account for latent factors."""
        if self._graph_info.latent_factors:
            raise NotImplementedError(
                f"{method_name}() is not supported for measurement models (=~) "
                "yet: it assumes every variable without an equation is "
                "observed. Use do() for interventional queries, or fit the "
                f"structural part without '=~' to run {method_name}()."
            )

    def _require_fitted(self, method_name: str) -> xr.DataTree:
        """Return the posterior DataTree, or raise if not fitted.

        Also verifies the model is data-bound (a fitted model always has
        data), so callers can drop the separate ``_require_data`` check.
        """
        self._require_data(method_name)
        if self._idata is None:
            raise RuntimeError(
                f"No posterior samples available. Call .fit() before .{method_name}()."
            )
        return self._idata

    def _compile(self) -> None:
        """Compile the generative PyMC model and attach observations."""
        assert self._data is not None
        self._query_cache.clear()
        _reject_within_block_directed_edges(self._spec, caller="model")
        # Drop any generative sibling; it must be rebuilt against this compile.
        self._predictive_model = None
        self._prior_predictive_model = None
        self._gen_model = compile_to_pymc(
            self._spec,
            self._data,
            self._design_matrices,
            families=self._families,
            panel_info=self._panel_info,
            pooling=self._pooling,
            latent=self._latent,
            graph_info=self._graph_info,
            priors=self._priors,
            initial=self._initial_internal,
            replay_states=self._frozen_basis_states,
        )

        block_vars = set().union(*self._graph_info.joint_residual_groups)

        scan_info = getattr(self._gen_model, "_pathmc_panel_scan", None)

        observations: dict[str, Any] = {}
        for reg in self._spec.regressions:
            var = reg.lhs
            if var in block_vars:
                continue
            if var not in self._latent and var in self._data.columns:
                if not np.isfinite(self._data[var].to_numpy().astype(float)).all():
                    continue
                family = self._families.get(var, "gaussian")
                vals = self._data[var].to_numpy()
                if family in ("bernoulli", "poisson", "negbinomial"):
                    vals = vals.astype(int)

                if scan_info is not None:
                    vals = (
                        vals[scan_info.sort_idx]
                        .reshape(scan_info.n_units, scan_info.n_times)
                        .T
                    )
                observations[var] = vals

        if self._formulation == "marginal":
            # The conditional model stays the generative model behind do()
            # and simulate(); estimation integrates the factors out.
            self._pymc_model = compile_marginal(
                self._spec,
                self._data,
                self._graph_info,
                self._families,
                self._priors,
            )
        elif observations:
            self._pymc_model = pm.observe(self._gen_model, observations)
        else:
            self._pymc_model = self._gen_model
        self._pymc_model._pathmc_data_bases = getattr(
            self._gen_model, "_pathmc_data_bases", {}
        )
        self._pymc_model._pathmc_basis_states = getattr(
            self._gen_model, "_pathmc_basis_states", {}
        )
        if self._frozen_basis_states is None:
            self._frozen_basis_states = self._pymc_model._pathmc_basis_states

        # Enable the observed carry unconditionally, not only when
        # ``observations`` is non-empty. A variable with any NaN is skipped
        # above (its likelihood is already masked inside the compiled model),
        # so a model whose every outcome carries a NaN -- exactly the
        # ``y ~ lag(y)`` with missing outcomes case this branch exists to
        # unlock -- would otherwise leave the flag at 0 and fit a
        # free-running scan, silently using simulated instead of observed
        # previous values for the timesteps that *are* observed.
        if _OBSERVED_CARRY_FLAG in self._pymc_model.named_vars:
            with self._pymc_model:
                pm.set_data({_OBSERVED_CARRY_FLAG: np.array(1, dtype="int8")})
        if (
            scan_info is not None
            and not self._latent
            and all(
                self._families.get(r.lhs, "gaussian") == "gaussian"
                for r in self._spec.regressions
            )
        ):
            legacy_model = self._gen_model
            self._gen_model = compile_to_pymc(
                self._spec,
                self._data,
                self._design_matrices,
                families=self._families,
                panel_info=self._panel_info,
                pooling=self._pooling,
                latent=self._latent,
                graph_info=self._graph_info,
                priors=self._priors,
                generative=True,
                initial=self._initial_internal,
            )
            self._gen_model._pathmc_legacy_model = legacy_model
            if not observations:
                # Preserve the legacy flag-restoration contract for sparse
                # outcomes; coherent states do not read this compatibility flag.
                self._gen_model[_OBSERVED_CARRY_FLAG].set_value(
                    np.array(1, dtype="int8")
                )
        self._idata = None
        self._record_initial_baseline()

    def _record_initial_baseline(self) -> None:
        """Store the pre-sample states the scan actually compiled."""
        assert self._gen_model is not None
        scan = getattr(self._gen_model, "_pathmc_panel_scan", None)
        if scan is None or not scan.initial_values:
            self._initial_baseline = None
            return
        values = {
            name: xr.DataArray(
                np.array(arr, dtype=float, copy=True),
                dims=("unit",),
                coords={"unit": list(scan.unit_labels)},
            )
            for name, arr in scan.initial_values.items()
        }
        self._initial_baseline = freeze_baseline(
            explicit=self._initial_explicit, values=values
        )

    @property
    def fitted_scaling(self) -> ScalingFactors | None:
        """Fitted scale factors when the model was built with ``scaling=``, else None.

        Pass this object back as ``scaling=`` to :func:`pathmc.simulate`
        to reuse the exact estimation-time scales.
        """
        return self._scaling_factors

    @property
    def initial_baseline(self) -> InitialBaseline | None:
        """Pre-sample lag states in model units, or None without a lag scan.

        The first fitted time uses these values as the ``lag()`` input.
        They are not an extra period in ``do()`` or ``predict()``
        summaries. ``explicit`` is False when the values were inferred.
        An endogenous base then uses that unit's first observed value.
        An exogenous base uses a matching ``<variable>_lag1`` column when
        present, otherwise the first observed row, otherwise zeros.
        A ``do(initial=)`` override does not change this record. The returned
        arrays are a snapshot; editing them does not alter model execution.
        """
        if self._initial_baseline is None:
            return None
        return freeze_baseline(
            explicit=self._initial_baseline.explicit,
            values=self._initial_baseline.values,
        )

    @property
    def pymc_model(self) -> pm.Model:
        """The compiled PyMC model.

        Raises
        ------
        RuntimeError
            If the model was created without data.
        """
        self._require_data("pymc_model")
        assert self._pymc_model is not None  # guaranteed after _require_data
        return self._pymc_model

    def to_graphviz(self) -> graphviz.Digraph:
        """Render the underlying PyMC model as a graphviz plate diagram.

        Delegates to ``pm.Model.to_graphviz()`` on the compiled model,
        showing random variables, deterministics, observed data, and
        plate structure.

        Returns
        -------
        graphviz.Digraph
            Graphviz diagram of the PyMC model graph.

        Raises
        ------
        RuntimeError
            If the model was created without data.
        """
        self._require_data("to_graphviz")
        assert self._pymc_model is not None
        return self._pymc_model.to_graphviz()

    def design(self, var: str) -> IntoFrame:
        """Return the design matrix for an endogenous variable's equation.

        Parameters
        ----------
        var : str
            Name of the endogenous (LHS) variable.

        Returns
        -------
        IntoFrame
            Design matrix with named columns, backed by the same DataFrame
            library as the data passed to :func:`model`.

        Raises
        ------
        RuntimeError
            If the model was created without data.
        KeyError
            If *var* is not an endogenous variable in the model.
        """
        self._require_data("design")
        if var not in self._design_matrices:
            available = ", ".join(sorted(self._design_matrices))
            raise KeyError(
                f"No equation for '{var}'. Available endogenous variables: {available}"
            )
        return self._design_matrices[var].to_native()

    def graph(self) -> graphviz.Digraph:
        """Return a graphviz DAG of the structural model.

        Works before sampling. Exogenous nodes are drawn as boxes,
        endogenous nodes as ellipses. Latent nodes get dashed borders
        (bold for stochastic latent). Labeled coefficients appear on edges.
        """
        return build_dag_viz(self._spec, self._graph_info, families=self._families)

    def equations(
        self,
        show: Literal["all", "structural", "priors"] = "all",
    ) -> ModelEquations | EquationList | PriorTable:
        """Return model equations and/or prior specifications.

        Works before sampling. By default renders both structural
        equations and priors as combined LaTeX in Jupyter / Quarto.

        Parameters
        ----------
        show : {"all", "structural", "priors"}, default "all"
            What to display:

            - ``"all"`` — structural equations **and** priors (default).
            - ``"structural"`` — only the structural (regression) equations.
            - ``"priors"`` — only the prior distributions.

        Returns
        -------
        ModelEquations | EquationList | PriorTable
            ``ModelEquations`` when *show="all"*, ``EquationList`` when
            *show="structural"*, ``PriorTable`` when *show="priors"*.
        """
        if show == "structural":
            return self._build_equations()
        if show == "priors":
            return self._build_priors()
        if show == "all":
            return ModelEquations(self._build_equations(), self._build_priors())
        raise ValueError(
            f"Unknown show={show!r}. Choose from 'all', 'structural', or 'priors'."
        )

    def _build_equations(self) -> EquationList:
        """Build structural equations from the spec."""
        return build_equations(
            self._spec,
            latent=self._latent,
            families=self._families,
            graph_info=self._graph_info,
        )

    def _build_priors(self) -> PriorTable:
        """Build prior table from the spec and config."""
        if self._graph_info.latent_factors:
            return build_measurement_priors(self._spec, self._graph_info, self._priors)
        return build_priors(
            self._spec,
            families=self._families,
            pooling=self._pooling,
            latent=self._latent,
            prior_config=self._priors,
            panel_info=self._panel_info,
        )

    def priors(self) -> PriorTable:
        """Return a summary of prior distributions for all parameters.

        Works before sampling. The table reflects any custom priors
        set via ``set_priors()`` or the ``priors`` argument to
        :func:`pathmc.model`.

        .. tip::

            Use ``equations()`` for a unified view of both structural
            equations and priors.
        """
        return self._build_priors()

    def set_priors(self, overrides: dict[str, Any]) -> None:
        """Update prior distributions and recompile the model.

        Only the specified priors are changed; all others keep their
        current values. Any existing posterior samples are invalidated.

        On a data-free model, priors are updated without recompilation.

        Parameters
        ----------
        overrides : dict[str, Prior]
            Mapping from parameter name to ``Prior`` object. Use
            ``.equations()`` to see available parameter names.

        Raises
        ------
        ValueError
            If a key does not match any model parameter.
        """
        from pathmc.priors import merge_priors

        had_samples = self._idata is not None
        self._priors = merge_priors(self._priors, overrides)
        if self._data is not None:
            self._compile()
        if had_samples:
            warnings.warn(
                "Priors changed — previous posterior samples have been "
                "discarded. Call .fit() again.",
                stacklevel=2,
            )

    def sample_prior_predictive(self, **kwargs: Any) -> xr.DataTree:
        """Draw samples from the prior predictive distribution.

        Useful for checking whether default or custom priors generate
        plausible data ranges before running MCMC.

        Parameters
        ----------
        **kwargs
            Forwarded to ``pm.sample_prior_predictive()``.

        Returns
        -------
        xarray.DataTree
            Prior predictive samples.

        Notes
        -----
        For a temporal panel, prior predictive gap draws are sliced from the
        generated outcome trajectories. Use this method for those draws.
        The fitting graph exposed by ``pymc_model`` uses a conditional density
        for gaps, which PyMC's direct forward sampler ignores.
        """
        self._require_data("sample_prior_predictive")
        assert self._gen_model is not None
        assert self._data is not None
        sampling_model = self._gen_model
        if self._measurement is not None:
            sampling_model = self._predictive_gen_model()
        elif (
            self._graph_info.residual_blocks
            and getattr(self._gen_model, "_pathmc_panel_scan", None) is None
        ):
            prior_model = self._prior_predictive_model
            if prior_model is None:
                prior_model = compile_to_pymc(
                    self._spec,
                    self._data,
                    self._design_matrices,
                    families=self._families,
                    panel_info=self._panel_info,
                    pooling=self._pooling,
                    latent=self._latent,
                    graph_info=self._graph_info,
                    priors=self._priors,
                    generative=False,
                    prior_predictive=True,
                    initial=self._initial_internal,
                    replay_states=self._frozen_basis_states,
                )
                self._prior_predictive_model = prior_model
            self._sync_predictive_shared(prior_model)
            sampling_model = prior_model
        scan_info = getattr(sampling_model, "_pathmc_panel_scan", None)
        if scan_info is not None and scan_info.sparse_outcomes:
            sampling_model = self._predictive_gen_model()

        # Prior predictive is free-running by definition: the scan must carry
        # its own simulated previous values, never the observed ones. The
        # generative model can be the same object as the observation model
        # (when every outcome was skipped as NaN), so force the flag rather
        # than relying on it still being 0.
        with sampling_model, _observed_carry(sampling_model, False):
            return pm.sample_prior_predictive(**kwargs)

    @property
    def _sign_anchors(self) -> Mapping[str, frozenset[str]]:
        """The resolved measurement model's sign anchors; empty for path models."""
        if self._measurement is None:
            return {}
        return self._measurement.sign_anchors

    def summary(self, *, raw: bool = False) -> pd.DataFrame:
        """Return a posterior summary table.

        In a measurement model the sampler draws every factor on a unit
        scale with a sign-free anchor loading, so the sampled ``*_raw``
        parameters have two mirror-image modes and look unconverged across
        chains (see :mod:`pathmc.factor_scale`). By default the table shows
        only the reported parameters computed from them, which agree across
        modes, and leaves out the per-row factor values and draws of the
        conditional formulation. Path models are unaffected.

        Parameters
        ----------
        raw : bool, default False
            Include the sampled ``*_raw`` parameters and, under
            ``formulation="conditional"``, the per-row factor draws. Use it
            to inspect sampler behaviour, not to report estimates.

        Returns
        -------
        pd.DataFrame
            ArviZ summary of the model parameters. Columns are
            full-precision floats; apply ``.round()`` downstream as
            needed.

        Raises
        ------
        RuntimeError
            If the model was created without data, or called before
            ``.fit()``.
        """
        idata = self._require_fitted("summary")
        if not self._graph_info.latent_factors:
            return az.summary(idata, round_to="none")
        hidden = set() if raw else self._sampler_scale_variables()
        shown = [v for v in idata.posterior.data_vars if v not in hidden]
        # One call per variable: ArviZ stacks every variable over the union
        # of all their dims, and a conditional fit's per-row variables each
        # bring an unnamed dim, which overflows NumPy's 32-dimension limit.
        return pd.concat([
            az.summary(idata, var_names=[v], round_to="none") for v in shown
        ])

    def _sampler_scale_variables(self) -> set[str]:
        """Posterior variables of a measurement model that are not estimates.

        These are the raw parameters behind the reported ones, the
        Cholesky summaries PyMC adds for raw blocks, and the per-row factor
        values, disturbances and means of the conditional formulation.
        """
        factors = self._graph_info.latent_factors
        if not factors:
            return set()
        gen = self._gen_model
        hidden = set(factors)
        hidden |= getattr(gen, "_pathmc_block_joint_rvs", set())
        hidden |= {f"mu_{v}" for v in self._graph_info.topological_order}
        layout = getattr(gen, "_pathmc_scale_layout", None)
        if layout is not None:
            hidden |= set(layout.reported_names())
            for block in layout.blocks:
                hidden |= {f"{block}_raw_corr", f"{block}_raw_stds"}
        return hidden

    def effects_summary(self) -> pd.DataFrame:
        """Return a posterior summary of labeled coefficients and defined parameters.

        Returns
        -------
        pd.DataFrame
            Summary with mean, sd, and HDI for each labeled coefficient
            and ``:=`` defined parameter. On a scaled model, labeled
            coefficients are mapped to business units according to the
            term (linear/adstock: ``f_out / f_pred``; saturation/HSGP:
            ``f_out``; interaction: ``f_out / prod(f_pred_i)``), and
            defined parameters are evaluated from those rescaled
            draws so a product such as ``indirect := a*b`` agrees with
            the rows above it. Per-unit factors are reduced with a
            data-weighted mean — a ratio of means, not the mean of
            ratios.

        Raises
        ------
        RuntimeError
            If the model was created without data, or called before
            ``.fit()``.
        DuplicateEquationError
            If a defined parameter uses a coefficient label's name. The
            summary reports each labeled coefficient and each defined
            parameter, so the defined parameter must not occupy the label.
        """
        idata = self._require_fitted("effects_summary")
        if not _has_labeled_terms(self._spec) and not self._spec.defined_params:
            warnings.warn(
                "No labeled coefficients or defined parameters (:=) in the spec. "
                "effects_summary() only reports labeled terms. "
                "Use labels like 'Y ~ a*X' or add ':= ' definitions to see results here. "
                "For all coefficients, use .summary() instead.",
                UserWarning,
                stacklevel=2,
            )
        return build_effects_summary(
            self._spec,
            idata,
            scaling_factors=self._scaling_factors,
            data=self._data,
            sign_anchors=self._sign_anchors,
        )

    def standardized(self) -> pd.DataFrame:
        """Return stdyx-standardized coefficients for labeled effects.

        Each coefficient is standardized as ``coef * sd(X) / sd(Y)``,
        giving the expected change in Y (in SD units) per SD change in X.
        In a measurement model (``=~``), ``sd(X)`` and ``sd(Y)`` are the
        model-implied SDs of every variable, factors included, so the
        result is lavaan's ``std.all`` (see :meth:`parameter_table`).
        ``coef`` is the business-unit coefficient reported by
        ``effects_summary()``. ``sd(X)`` and ``sd(Y)`` are the observed
        marginal SDs of the data passed to ``model()``, including on a
        scaled model whose internal columns were divided by per-unit factors.
        Binary 0/1 predictors are omitted: their SD depends on the base rate.

        Returns
        -------
        pd.DataFrame
            Summary with mean, sd, and HDI for each standardized coefficient.

        Raises
        ------
        RuntimeError
            If the model was created without data, or called before
            ``.fit()``.
        """
        idata = self._require_fitted("standardized")
        if self._graph_info.latent_factors and _has_labeled_terms(self._spec):
            return self._standardized_from_table()
        if not _has_labeled_terms(self._spec):
            warnings.warn(
                "No labeled coefficients in the spec. "
                "standardized() only reports labeled terms. "
                "Use labels like 'Y ~ a*X + b*Z' to get standardized effects. "
                "For raw coefficients, use .summary() instead.",
                UserWarning,
                stacklevel=2,
            )
        assert self._data is not None
        return build_standardized_effects(
            self._spec,
            idata,
            self._data,
            latent=self._latent,
            families=self._families,
            scaling_factors=self._scaling_factors,
            sign_anchors=self._sign_anchors,
        )

    def _standardized_from_table(self) -> pd.DataFrame:
        """``standardized()`` for a measurement model, from ``std.all`` draws."""
        from pathmc.idata import hdi as _hdi

        idata = self._require_measurement_model("standardized")
        rows = [
            row
            for row in self._sem_rows(idata)
            if row.label is not None and row.std_all is not None
        ]
        records = []
        for row in rows:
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

    def _require_measurement_model(self, method_name: str) -> xr.DataTree:
        """Return the posterior of a fitted linear Gaussian measurement model."""
        from pathmc.sem_results import check_linear_gaussian

        idata = self._require_fitted(method_name)
        if not self._graph_info.latent_factors:
            raise ValueError(
                f"{method_name}() summarises measurement models (=~), and this "
                "model has no factor. Use summary() or effects_summary() for a "
                "path model."
            )
        check_linear_gaussian(self._spec, self._graph_info, self._families, method_name)
        return idata

    def _sem_matrices(self, idata: xr.DataTree) -> Any:
        from pathmc.idata import posterior
        from pathmc.sem_results import sem_matrices

        assert self._data is not None
        return sem_matrices(
            self._spec,
            self._graph_info,
            posterior(idata),
            self._data,
            self._families,
        )

    def _sem_rows(self, idata: xr.DataTree) -> list[Any]:
        from pathmc.idata import posterior
        from pathmc.sem_results import parameter_rows

        return parameter_rows(
            self._spec, self._graph_info, posterior(idata), self._sem_matrices(idata)
        )

    def parameter_table(self, hdi_prob: float = 0.94) -> pd.DataFrame:
        """Return every reported parameter of a measurement model, as lavaan does.

        The rows follow lavaan's ``parameterEstimates()``: loadings
        (``=~``), regressions (``~``), covariances and variances (``~~``),
        intercepts (``~1``) and defined parameters (``:=``). Values are on the
        reported scale whichever formulation was fitted: a marker loading is
        1 and its factor's variance is free, while under
        ``identification="std_lv"`` the factor variance is 1. Variances of
        indicators and endogenous factors are residual (disturbance)
        variances, including the part shared through ``~~`` pairs.

        Parameters
        ----------
        hdi_prob : float, default 0.94
            Mass of the highest-density interval.

        Returns
        -------
        pd.DataFrame
            One row per parameter with columns ``section``, ``lhs``, ``op``,
            ``rhs``, ``label``, ``fixed``, ``residual``, ``mean``, ``sd``,
            ``hdi_low``, ``hdi_high``, ``std_all``, ``r_hat`` and
            ``ess_bulk``. ``std_all`` is the posterior mean of lavaan's
            completely standardised value: a coefficient times
            ``sd(rhs) / sd(lhs)`` (``sd(factor) / sd(indicator)`` for a
            loading), a covariance divided by both SDs, and a variance
            divided by the total variance, with model-implied SDs. ``sd``,
            the interval and the diagnostics are ``NaN`` on fixed rows.

        Raises
        ------
        RuntimeError
            If the model was not fitted.
        ValueError
            If the model has no ``=~`` statement.
        NotImplementedError
            If an equation is nonlinear or a variable is non-Gaussian.
        """
        from pathmc.sem_results import parameter_frame

        idata = self._require_measurement_model("parameter_table")
        return parameter_frame(self._sem_rows(idata), hdi_prob=hdi_prob)

    def fit_measures(
        self,
        *,
        p_d: float | None = None,
        random_seed: int | np.random.Generator | None = None,
    ) -> FitMeasures:
        """Posterior fit measures of a measurement model.

        Each posterior draw implies a mean and covariance of the observed
        variables (with the exogenous covariates at their sample moments,
        lavaan's ``fixed.x``). From those this computes, per draw:

        - ``chi2``: lavaan's ML test statistic ``N * F_ML`` against the
          saturated model;
        - ``chi2_rep``: the same statistic for a dataset replicated from the
          draw, so ``ppp`` (the share of draws with ``chi2_rep >= chi2``) is
          the posterior predictive p-value of blavaan;
        - ``srmr``: Bentler's standardised root mean square residual of the
          covariances;
        - ``crmr``: the correlation root mean square residual, which leaves
          out the variances;
        - ``brmsea``: the Bayesian RMSEA of Hoofs et al. (2018),
          ``sqrt(max(0, chi2 - p*) / ((p* - p_D) N))``.

        Every draw's SRMR and CRMR also counts the distance of that draw from
        the posterior centre, so their posterior means exceed lavaan's ML
        values, more so in small samples. ``srmr_mean`` and ``crmr_mean``
        average the residuals over draws first, so they compare with
        lavaan's values and separate competing models more clearly.
        ``sem_report()`` shows ``crmr_mean``, which is not affected by
        uncertainty in the variances.

        Parameters
        ----------
        p_d : float, optional
            Effective number of parameters for the BRMSEA. Defaults to the
            free-parameter count; blavaan uses the LOO estimate instead.
        random_seed : int or Generator, optional
            Seed for the replicated datasets.

        Returns
        -------
        FitMeasures
            Per-draw measures with ``ppp``, ``df`` and ``summary()``.

        Raises
        ------
        RuntimeError
            If the model was not fitted.
        ValueError
            If the model has no ``=~`` statement.
        NotImplementedError
            If an equation is nonlinear, a variable is non-Gaussian, or the
            data have missing values.
        """
        from pathmc.sem_results import fit_measures

        idata = self._require_measurement_model("fit_measures")
        assert self._data is not None
        return fit_measures(
            self._spec,
            self._graph_info,
            self._sem_matrices(idata),
            self._data,
            families=self._families,
            p_d=p_d,
            random_seed=random_seed,
        )

    def implied_moments(self) -> xr.Dataset:
        """Model-implied mean and covariance of the observed variables, per draw.

        Covariates (exogenous observed variables) are included at their
        sample moments, as lavaan's ``fitted()`` reports them.

        Returns
        -------
        xr.Dataset
            ``mean`` with dims ``(chain, draw, variable)`` and ``cov`` with
            dims ``(chain, draw, variable, variable_)``.

        Raises
        ------
        RuntimeError
            If the model was not fitted.
        ValueError
            If the model has no ``=~`` statement.
        NotImplementedError
            If an equation is nonlinear or a variable is non-Gaussian.
        """
        from pathmc.idata import posterior
        from pathmc.sem_results import implied_moment_dataset

        idata = self._require_measurement_model("implied_moments")
        return implied_moment_dataset(self._sem_matrices(idata), posterior(idata))

    def residual_correlations(
        self, kind: Literal["mean", "draws"] = "mean"
    ) -> pd.DataFrame | xr.DataArray:
        """Observed minus model-implied correlations of the observed variables.

        Each entry is a sample correlation minus the correlation the model
        implies, as lavaan's ``lavResiduals()`` reports them. A large
        positive entry means the model under-predicts how strongly two
        variables move together, a common sign of a missing loading or
        residual covariance. The root mean square of the off-diagonal
        entries of the ``"mean"`` matrix is ``fit_measures().crmr_mean``.

        Parameters
        ----------
        kind : {"mean", "draws"}, default "mean"
            ``"mean"`` averages the residuals over the posterior draws.
            ``"draws"`` returns the residuals of every draw.

        Returns
        -------
        pd.DataFrame or xr.DataArray
            For ``"mean"``, a square frame indexed by variable. For
            ``"draws"``, an array with dims ``(chain, draw, variable,
            variable_)``.

        Raises
        ------
        RuntimeError
            If the model was not fitted.
        ValueError
            If the model has no ``=~`` statement, or *kind* is unknown.
        NotImplementedError
            If an equation is nonlinear, a variable is non-Gaussian, or the
            data have missing values.
        """
        from pathmc.idata import posterior
        from pathmc.sem_results import correlation_residuals

        if kind not in ("mean", "draws"):
            raise ValueError(
                f"Unknown kind '{kind}'. Use 'mean' for the posterior-mean "
                "residuals or 'draws' for the residuals of every draw."
            )
        idata = self._require_measurement_model("residual_correlations")
        assert self._data is not None
        resid = correlation_residuals(
            self._sem_matrices(idata), self._data, posterior(idata)
        )
        if kind == "draws":
            return resid
        names = [str(v) for v in resid["variable"].to_numpy()]
        return pd.DataFrame(
            resid.mean(("chain", "draw")).to_numpy(), index=names, columns=names
        )

    def total_effects(self) -> xr.DataArray:
        """Total effect of every variable on every endogenous variable and factor.

        The total effect sums every directed path: ``(I - B)^-1 - I`` among
        the variables, where ``B`` holds loadings and structural paths, and
        ``(I - B)^-1 Gamma`` for an exogenous covariate. It equals the
        average treatment effect of a unit shift, as :meth:`ate` estimates
        by simulation.

        Returns
        -------
        xr.DataArray
            Dims ``(chain, draw, outcome, cause)``.

        Raises
        ------
        RuntimeError
            If the model was not fitted.
        ValueError
            If the model has no ``=~`` statement.
        NotImplementedError
            If an equation is nonlinear or a variable is non-Gaussian.
        """
        from pathmc.idata import posterior
        from pathmc.sem_results import total_effects

        idata = self._require_measurement_model("total_effects")
        return total_effects(self._sem_matrices(idata), posterior(idata))

    def factor_scores(
        self,
        kind: Literal["eap", "draws"] = "eap",
        *,
        random_seed: int | np.random.Generator | None = None,
    ) -> pd.DataFrame | xr.DataArray:
        """Scores of every factor for every row of the data.

        Given a draw of the parameters, a row's factors are normal with the
        regression-method mean ``mu_eta + Cov(eta, y) Var(y)^-1 (y - mu_y)``
        and a covariance shared by all rows. This uses that closed form for
        either formulation.

        Parameters
        ----------
        kind : {"eap", "draws"}, default "eap"
            ``"eap"`` returns the posterior mean score (the expected a
            posteriori estimate). ``"draws"`` returns one sampled score per
            posterior draw, carrying both parameter and score uncertainty.
        random_seed : int or Generator, optional
            Seed for ``kind="draws"``.

        Returns
        -------
        pd.DataFrame or xr.DataArray
            For ``"eap"``, a frame with one column per factor and one row per
            data row. For ``"draws"``, an array with dims
            ``(chain, draw, obs, factor)``.

        Raises
        ------
        RuntimeError
            If the model was not fitted.
        ValueError
            If the model has no ``=~`` statement, or *kind* is unknown.
        NotImplementedError
            If an equation is nonlinear, a variable is non-Gaussian, or the
            data have missing values.
        """
        from pathmc.idata import posterior
        from pathmc.sem_results import factor_score_moments

        if kind not in ("eap", "draws"):
            raise ValueError(
                f"Unknown kind '{kind}'. Use 'eap' for posterior mean scores "
                "or 'draws' for sampled scores."
            )
        idata = self._require_measurement_model("factor_scores")
        assert self._data is not None
        matrices = self._sem_matrices(idata)
        factors = [
            v for v in matrices.variables if v in self._graph_info.latent_factors
        ]
        mean, cov = factor_score_moments(matrices, self._data, factors)
        if kind == "eap":
            return pd.DataFrame(mean.mean(axis=(0, 1)), columns=factors)
        rng = np.random.default_rng(random_seed)
        chol = np.linalg.cholesky(cov)
        noise = rng.standard_normal(mean.shape)
        scores = mean + noise @ np.swapaxes(chol, -1, -2)
        post = posterior(idata)
        return xr.DataArray(
            scores,
            dims=("chain", "draw", "obs", "factor"),
            coords={
                "chain": post.coords["chain"].to_numpy(),
                "draw": post.coords["draw"].to_numpy(),
                "obs": np.arange(scores.shape[2]),
                "factor": factors,
            },
        )

    def sem_report(
        self,
        hdi_prob: float = 0.94,
        *,
        decimals: int = 3,
        diagnostics: bool = True,
        fit: bool = True,
        loo: bool = True,
        random_seed: int | np.random.Generator | None = None,
    ) -> SEMReport:
        """A publication-style table of a fitted measurement model.

        The header gives the sample size, the free-parameter count, the
        formulation and identification, the sampler diagnostics (largest
        r-hat and smallest bulk ESS over the reported parameters, and the
        divergences) and the fit measures (:meth:`fit_measures`, and the
        LOO ELPD of the marginal likelihood). The table has one section per
        kind of parameter, as lavaan's ``summary()``.

        Parameters
        ----------
        hdi_prob : float, default 0.94
            Mass of the highest-density intervals.
        decimals : int, default 3
            Decimal places of the estimates.
        diagnostics : bool, default True
            Show the r-hat and bulk-ESS columns.
        fit : bool, default True
            Compute the fit measures for the header. They replicate one
            dataset per draw, which takes a few seconds on large posteriors.
        loo : bool, default True
            Add the LOO ELPD of the marginal likelihood to the header. It is
            left out for ``formulation="conditional"``, whose pointwise
            likelihood conditions on sampled factor scores and so does not
            score prediction of new rows.
        random_seed : int or Generator, optional
            Seed for the fit measures' replicated datasets.

        Returns
        -------
        SEMReport
            Print it, show it in a notebook, or export it with
            ``to_latex()``, ``to_markdown()``, ``to_html()`` or
            ``to_frame()``.

        Raises
        ------
        RuntimeError
            If the model was not fitted.
        ValueError
            If the model has no ``=~`` statement.
        NotImplementedError
            If an equation is nonlinear, a variable is non-Gaussian, or (with
            ``fit=True``) the data have missing values.
        """
        from pathmc.sem_report import SEMReport
        from pathmc.sem_results import free_parameter_count, parameter_frame

        idata = self._require_measurement_model("sem_report")
        assert self._data is not None
        assert self._measurement is not None
        table = parameter_frame(self._sem_rows(idata), hdi_prob=hdi_prob)
        identification = self._measurement.identification
        unit = self._measurement.unit_factors
        if identification == "marker" and unit:
            identification = f"marker; unit variance: {', '.join(sorted(unit))}"
        post = idata["posterior"]
        header = {
            "Observations": f"{len(self._data)}",
            "Free parameters": f"{free_parameter_count(self._spec, self._graph_info, self._families)}",
            "Formulation": f"{self._formulation}",
            "Identification": identification,
            "Draws": f"{post.sizes['chain']} chains x {post.sizes['draw']}",
        }
        free = table[~table["fixed"]]
        if free["r_hat"].notna().any():
            header["Max r-hat"] = f"{free['r_hat'].max():.3f}"
        header["Min bulk ESS"] = f"{free['ess_bulk'].min():.0f}"
        if "sample_stats" in idata and "diverging" in idata["sample_stats"]:
            header["Divergences"] = (
                f"{int(idata['sample_stats']['diverging'].to_numpy().sum())}"
            )
        measures = None
        if fit:
            measures = self.fit_measures(random_seed=random_seed)
            header["Chi-square (posterior mean)"] = (
                f"{float(np.mean(measures.chi2)):.{decimals}f} on {measures.df} df"
            )
            header["PPP"] = f"{measures.ppp:.{decimals}f}"
            header["CRMR"] = f"{measures.crmr_mean:.{decimals}f}"
            header["BRMSEA"] = f"{float(np.mean(measures.brmsea)):.{decimals}f}"
        if (
            loo
            and self._formulation == "marginal"
            and "log_likelihood" in idata
            and "sem_obs" in idata["log_likelihood"]
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = az.loo(idata, var_name="sem_obs")
            header["LOO ELPD"] = (
                f"{float(result.elpd):.{decimals}f} (SE {float(result.se):.{decimals}f})"
            )
        return SEMReport(
            table=table,
            fit=measures,
            header=header,
            hdi_prob=hdi_prob,
            decimals=decimals,
            diagnostics=diagnostics,
        )

    def effect(self, path: str) -> EffectResult:
        """Compute the effect along a causal path in the DAG.

        Uses the product-of-coefficients method, which assumes linear
        structural equations (identity link). For multi-edge paths that
        cross non-Gaussian link scales, use :meth:`simulate` with
        ``do()`` interventions instead.

        Parameters
        ----------
        path : str
            A path string like ``"X -> M -> Y"`` specifying the causal
            pathway. Each edge must correspond to a regression term.

        Returns
        -------
        EffectResult
            Posterior draws for the path-specific effect.

        Raises
        ------
        RuntimeError
            If the model was created without data, or called before
            ``.fit()``.
        ValueError
            If a node is not endogenous, an edge does not exist, or a drawn
            edge exists only as an interaction constituent. In that last case
            the error names the interaction term (for example ``X:Z``)
            instead of claiming the edge is absent.
        NotImplementedError
            If a multi-edge path includes a non-Gaussian edge target
            whose coefficient would be multiplied across link scales.
        """
        idata = self._require_fitted("effect")
        return compute_path_effect(
            path,
            self._spec,
            idata,
            families=self._families,
            scaling_factors=self._scaling_factors,
            data=self._data,
            sign_anchors=self._sign_anchors,
        )

    def fit(
        self,
        compute_log_likelihood: bool = True,
        **kwargs: Any,
    ) -> xr.DataTree:
        """Run MCMC sampling and store the resulting posterior DataTree.

        All keyword arguments are forwarded to ``pm.sample()``.

        Parameters
        ----------
        compute_log_likelihood : bool
            Whether to compute the pointwise log-likelihood after sampling
            (default ``True``). Set ``False`` to skip the extra pass when
            you do not need ``az.loo``/``az.waic`` — e.g. internal re-fits
            during refutation.
        **kwargs
            Keyword arguments forwarded to ``pm.sample()``. Common
            options include ``draws``, ``tune``, ``chains``,
            ``random_seed``, ``target_accept``, and ``nuts_sampler``.

        Returns
        -------
        xarray.DataTree
            Posterior samples.
        """
        self._require_data("fit")
        assert self._pymc_model is not None
        self._query_cache.clear()
        if sys.platform == "darwin" and "mp_ctx" not in kwargs:
            kwargs.setdefault("mp_ctx", "forkserver")
        with self._pymc_model:
            self._idata = pm.sample(**kwargs)
            if compute_log_likelihood:
                # Silent unless the caller explicitly asked for progress bars;
                # matches the pre-PyMC 6 behavior where the log-likelihood was
                # computed inside pm.sample() without its own bar.
                pm.compute_log_likelihood(
                    self._idata, progressbar=kwargs.get("progressbar", False)
                )
        return self._idata

    def predict(
        self,
        data: IntoFrame | None = None,
        *,
        one_step_ahead: bool = True,
        **kwargs: Any,
    ) -> xr.DataTree:
        """Run posterior predictive sampling.

        Wraps ``pm.sample_posterior_predictive()`` and extends the
        stored DataTree with a ``posterior_predictive`` group.

        Parameters
        ----------
        data : IntoFrame | None
            Optional predictor data for out-of-sample prediction. It must have
            the same number of rows as the fitted cross-sectional model.
            Categorical columns are encoded with the fitted level order and
            reference; unseen levels raise a clear error.
        one_step_ahead : bool
            Applies to panel models with temporal predictors such as
            ``lag()`` or ``adstock()``. When ``True`` (default) each
            time step conditions on the *observed* previous value, so
            the predictions are one-step-ahead forecasts — the posterior
            predictive distribution that matches the likelihood the
            model was fitted with, and the right choice for a posterior
            predictive check. When ``False`` the recursion is free-running:
            step *t* conditions on the model's own simulated value at
            *t-1*, giving a multi-step trajectory whose uncertainty
            compounds over time. With partially measured parents, one-step
            forecasts use the observed values and posterior imputations.
            Free-running forecasts generate new parent trajectories.
            Scan residual blocks jointly sample their original outcome names.
            One-step means use observed current parents and lag history; free
            trajectories propagate the same realized correlated states to
            descendants and later lags. Scan + ``~~`` requires complete,
            observed Gaussian equations throughout the model.
        **kwargs
            Passed directly to ``pm.sample_posterior_predictive()``.
            Pass ``extend_inferencedata=False`` to leave the stored
            DataTree untouched and get the standalone posterior
            predictive samples back instead.

        Returns
        -------
        xarray.DataTree
            The stored DataTree with a ``posterior_predictive``
            group added, or the standalone posterior predictive samples
            when ``extend_inferencedata=False`` is passed.

        Raises
        ------
        RuntimeError
            If the model was created without data, or called before
            ``.fit()``.
        ValueError
            For panel models with a temporal dependency (``lag()`` or
            ``adstock()``), if ``pm.set_data()`` was used to swap in a
            differently-shaped panel first. ``n_units``/``n_times`` are
            baked into the scan graph at model-compile time, so
            out-of-sample prediction on a new panel shape is not
            supported here: build a new model with ``pathmc.model(...,
            data=new_data, panel=...)`` on the new data instead.
        """
        idata = self._require_fitted("predict")
        assert self._pymc_model is not None
        kwargs.setdefault("extend_inferencedata", True)
        scan_info = getattr(self._gen_model, "_pathmc_panel_scan", None)
        if scan_info is not None:
            validate_panel_scan_shape(self._pymc_model, scan_info)
        with self._query_cache.lock, self._prediction_data(data) as prediction_data:
            with self._pymc_model, _observed_carry(self._pymc_model, one_step_ahead):
                if (
                    scan_info is not None
                    and (scan_info.gaussian_states or scan_info.sparse_outcomes)
                    and not one_step_ahead
                ):
                    generative_model = self._predictive_gen_model()
                    generative_scan = generative_model._pathmc_panel_scan
                    if kwargs.get("var_names") is None:
                        kwargs["var_names"] = [
                            r.lhs
                            for r in self._spec.regressions
                            if r.lhs not in self._latent
                        ]
                    requested = kwargs.pop("sample_vars", []) or []
                    if isinstance(requested, str):
                        requested = [requested]
                    free_names = {rv.name for rv in generative_model.free_RVs}
                    # A fitted imputation can define a same-named deterministic
                    # for a newly generated outcome.
                    sparse_rvs = free_names & set(generative_scan.sparse_outcomes)
                    kwargs["sample_vars"] = sorted(
                        set(requested) | set(generative_scan.carry_noise) | sparse_rvs
                    )
                    with _forced_generative_carry(generative_model):
                        prediction_model = pm.do(
                            generative_model,
                            {
                                name: self._pymc_model[name].get_value()
                                for name in scan_info.exogenous
                            },
                        )
                        pp = pm.sample_posterior_predictive(
                            idata, model=prediction_model, **kwargs
                        )
                else:
                    if scan_info is not None and self._spec.residual_covs:
                        # Block outcomes are named slices of joint observations.
                        # Include the slices and refresh their single joint draw.
                        if kwargs.get("var_names") is None:
                            kwargs["var_names"] = [
                                r.lhs for r in self._spec.regressions
                            ]
                        requested = kwargs.pop("sample_vars", []) or []
                        if isinstance(requested, str):
                            requested = [requested]
                        kwargs["sample_vars"] = sorted(
                            set(requested)
                            | {rv.name for rv in self._pymc_model.observed_RVs}
                        )
                    pp = _run_prepared_prediction(self, kwargs)
        result = pp if not kwargs["extend_inferencedata"] else idata
        if self._scaling_factors is not None and prediction_data is not None:
            assert self._data is not None
            _unscale_predict_groups(
                result,
                prediction_data,
                self._data,
                self._scaling_factors,
                scan_info,
            )
        return result

    @contextmanager
    def _prediction_data(self, data: IntoFrame | None) -> Iterator[nw.DataFrame | None]:
        """Temporarily update mutable predictor nodes for ``predict(data=...)``.

        Data-backed basis columns (e.g. ``fourier()``) are always replayed
        from the active raw input values so a caller who swapped raw data
        in with ``pm.set_data`` gets matching basis columns. Categorical
        indicator matrices are rebuilt from the frozen fit-time level set.
        """
        assert self._pymc_model is not None
        from pathmc.basis import replay_data_bases

        data_basis_bindings = getattr(self._pymc_model, "_pathmc_data_bases", {})

        if data is None:
            if data_basis_bindings:
                raw_values = {
                    binding.call.variable: self._pymc_model[
                        binding.call.variable
                    ].get_value()
                    for binding in data_basis_bindings.values()
                }
                basis_updates = replay_data_bases(data_basis_bindings, raw_values)
                if basis_updates:
                    with self._pymc_model:
                        pm.set_data(basis_updates)
            yield self._data
            return
        assert self._data is not None
        if self._panel_info is not None:
            raise NotImplementedError(
                "predict(data=...) with replacement data is currently supported "
                "for cross-sectional models only."
            )
        new_data = nw.from_native(data, eager_only=True)
        if len(new_data) != len(self._data):
            raise ValueError(
                f"predict(data=...) received {len(new_data)} row(s), but this "
                f"model was fitted with {len(self._data)}. Provide the same row "
                "count; variable-size posterior prediction is not supported yet."
            )
        if self._scaling_factors is not None:
            new_data = self._scaling_factors.transform(new_data)

        from pathmc.categorical import encode_categorical

        categorical_vars = self._categorical_vars
        updates: dict[str, np.ndarray] = {}
        for var in self._graph_info.exogenous - categorical_vars:
            if var not in self._pymc_model.named_vars:
                continue
            if var not in new_data.columns:
                raise ValueError(
                    f"Prediction data is missing predictor column '{var}'. Add "
                    "the column using values in the model's fitted scale."
                )
            updates[var] = np.asarray(new_data[var].to_numpy(), dtype=float)
        for lhs, call in self._categorical_terms:
            if call.variable not in new_data.columns:
                raise ValueError(
                    f"Prediction data is missing categorical predictor "
                    f"'{call.variable}'."
                )
            updates[f"_cat_{lhs}_{call.variable}"] = encode_categorical(
                call,
                new_data[call.variable].to_numpy(),
            )
        if data_basis_bindings:
            updates.update(replay_data_bases(data_basis_bindings, updates))

        shared: dict[str, Any] = {name: self._pymc_model[name] for name in updates}
        previous = {name: shared_var.get_value() for name, shared_var in shared.items()}
        for name, shared_var in shared.items():
            shared_var.set_value(updates[name])
        try:
            yield new_data
        finally:
            for name, shared_var in shared.items():
                shared_var.set_value(previous[name])

    def latent_trajectory(self, var: str) -> xr.DataArray:
        """Return the posterior latent state of a panel variable over time.

        For scan-compiled panel models with latent variables
        (``latent=[...]``), extracts the inferred latent trajectory from
        the posterior.

        Shape semantics
        ---------------
        The returned DataArray has dimensions
        ``(chain, draw, time, unit)``:

        - ``chain`` / ``draw``: posterior sampling dimensions.
        - ``time``: sorted unique time values from the model's panel
          structure (the ``time`` column values).
        - ``unit``: unit labels (the ``unit`` column values).

        The underlying posterior variable is the Deterministic registered
        at compile time: for stochastic latents (``latent_normal``
        family) the scan emits the realized state under the variable's
        own name (``var``); for deterministic latents it is stored as
        ``mu_{var}``. Each posterior slice is an ``(n_times, n_units)``
        matrix in time-major sorted order; this method attaches the
        matching time/unit coordinates.

        The default ``init_{var}`` prior is ``Normal(0, 1)`` and is not
        scale-free: override it when the latent is not O(1), otherwise
        t=0 is pinned near zero and early-period trajectories are biased.

        Parameters
        ----------
        var : str
            Name of a latent endogenous variable.

        Returns
        -------
        xarray.DataArray
            Posterior latent states with dims ``(chain, draw, time,
            unit)`` and ``time``/``unit`` coordinates.

        Raises
        ------
        RuntimeError
            If the model has no data or has not been fitted yet.
        ValueError
            If *var* is not a latent variable, or the model is not a
            scan-compiled panel model (no temporal terms).

        Examples
        --------
        >>> traj = m.latent_trajectory("awareness")  # doctest: +SKIP
        >>> traj.mean(dim=("chain", "draw"))  # doctest: +SKIP
        """
        idata = self._require_fitted("latent_trajectory")
        if var not in self._latent:
            raise ValueError(
                f"latent_trajectory() requires a latent variable, but "
                f"'{var}' is not a latent variable in this model. "
                f"Latent variables: {sorted(self._latent)}"
            )
        assert self._gen_model is not None
        scan_info = getattr(self._gen_model, "_pathmc_panel_scan", None)
        if scan_info is None:
            raise ValueError(
                f"latent_trajectory() requires a scan-compiled panel model "
                f"(one with temporal terms such as lag() or adstock()), but "
                f"'{var}' was compiled without temporal structure."
            )
        name = (
            var
            if self._families.get(var, "gaussian") == "latent_normal"
            else f"mu_{var}"
        )
        posterior = idata.posterior
        if name not in posterior:
            raise RuntimeError(
                f"Posterior has no variable '{name}' for latent '{var}'. "
                "This indicates a compiler/extractor mismatch; please report it."
            )
        values = np.asarray(posterior[name].values)
        n_times, n_units = scan_info.n_times, scan_info.n_units
        if values.shape[-2:] != (n_times, n_units):
            raise RuntimeError(
                f"Latent '{var}' posterior shape {values.shape} does not end "
                f"in ({n_times}, {n_units}); cannot attach panel coordinates."
            )
        time_coords = list(scan_info.time_values) or list(range(n_times))
        return xr.DataArray(
            values,
            dims=("chain", "draw", "time", "unit"),
            coords={
                "time": time_coords,
                "unit": list(scan_info.unit_labels),
            },
            name=name,
        )

    def adjustment_sets(
        self,
        treatment: str,
        outcome: str,
    ) -> list[set[str]]:
        """Find valid backdoor adjustment sets for the causal effect
        of *treatment* on *outcome*.

        .. note::

            This function reasons about the DAG structure declared in the
            model specification. It cannot detect omitted variables,
            missing edges, or other forms of misspecification. Use
            ``test_implications()`` to check whether the DAG's structural
            assumptions are consistent with observed data.

            A ``~~`` residual covariance block is a declaration of an
            unobserved common cause of its members, so it is expanded
            into a latent confounder node before the criterion is
            applied: no adjustment set can block it.

        Parameters
        ----------
        treatment : str
            Treatment variable name.
        outcome : str
            Outcome variable name.

        Returns
        -------
        list[set[str]]
            All valid minimal adjustment sets, sorted by size.
        """
        return _adjustment_sets(self._graph_info, treatment, outcome)

    def optimal_adjustment_set(self, treatment: str, outcome: str) -> set[str]:
        """Return the graphical variance-optimal adjustment set (O-set).

        This data-free query uses the contemporaneous causal DAG, including
        latent common causes declared through ``~~``. The returned O-set can
        include precision variables that are not required by any minimal
        identification set.

        The variance guarantee is asymptotic and applies to adjusted OLS in
        causal linear models. It is not a general finite-sample posterior-
        variance guarantee for pathmc's Bayesian GLM estimators, informative
        priors, or misspecified outcome regressions.

        Parameters
        ----------
        treatment : str
            Observed treatment variable name.
        outcome : str
            Observed outcome variable name. It must be a descendant of the
            treatment in the declared contemporaneous DAG.

        Returns
        -------
        set[str]
            Fresh set containing the observed O-set. An empty set is a valid
            result.

        Raises
        ------
        ValueError
            If the query is outside the observed, directed-path domain, no
            observed backdoor set exists, or the O-set requires a latent node.

        See Also
        --------
        adjustment_sets : Enumerate minimal identifying sets.
        adjustment_model : Fit an outcome regression with a selected set.
        """
        return _optimal_adjustment_set(self._graph_info, treatment, outcome)

    def is_identifiable(self, treatment: str, outcome: str) -> bool:
        """Check if the causal effect of *treatment* on *outcome* is
        identifiable via the backdoor criterion.

        .. note::

            This function reasons about the DAG structure declared in the
            model specification. It cannot detect omitted variables,
            missing edges, or other forms of misspecification. Use
            ``test_implications()`` to check whether the DAG's structural
            assumptions are consistent with observed data.

            A ``~~`` residual covariance block is a declaration of an
            unobserved common cause of its members, so it is expanded
            into a latent confounder node before the criterion is
            applied: no adjustment set can block it.

        Parameters
        ----------
        treatment : str
            Treatment variable name.
        outcome : str
            Outcome variable name.

        Returns
        -------
        bool
            True if at least one valid adjustment set exists.
        """
        return _is_identifiable(self._graph_info, treatment, outcome)

    def adjustment_model(
        self,
        query: str | None = None,
        *,
        treatment: str | None = None,
        outcome: str | None = None,
        adjustment_set: set[str] | Literal["optimal"] | None = None,
        formula: str | None = None,
        data: IntoFrame | None = None,
        families: dict[str, str] | None = None,
        priors: dict[str, Any] | None = None,
    ) -> AdjustmentModel:
        """Build a backdoor-adjusted single-equation outcome model.

        Returns an :class:`~pathmc.adjustment.AdjustmentModel` facade around
        a reduced ``Y ~ treatment + Z`` regression for the designated
        treatment–outcome query on this structural DAG.

        Parameters
        ----------
        query : str | None
            Treatment–outcome query, e.g. ``"X -> Y"``. Exactly one of
            *query* or both ``treatment=`` and ``outcome=`` must be passed.
        treatment : str | None
            Treatment variable name.
        outcome : str | None
            Outcome variable name.
        adjustment_set : set[str] | {"optimal"} | None
            Explicit backdoor adjustment set, or ``"optimal"`` to use the
            graphical O-set. With ``None``, the unique minimal set is
            auto-selected and several minimal sets raise for an explicit
            choice. The O-set can be nonminimal because it also includes
            precision variables. Its efficiency guarantee is asymptotic for
            adjusted OLS in causal linear models, not a general Bayesian GLM
            posterior-variance guarantee.
        formula : str | None
            Custom reduced regression formula. Must include the treatment
            and every member of the adjustment set.
        data : IntoFrame | None
            Observed data. Required when this model is data-free; overrides
            the parent's data when both are present.
        families : dict[str, str] | None
            Per-variable families for the reduced model only.
        priors : dict | None
            Prior overrides for the reduced equation. A shared key is
            inherited when its shape does not follow the predictor set or
            treatment coding: outcome dispersion priors, transform-parameter
            priors used by the reduced formula, and scalar hierarchical
            categorical hyperpriors (``mu_beta_*``, ``sigma_beta_*``).
            Otherwise a custom parent value must be passed here or
            construction raises. That includes coefficient priors and
            non-scalar hyperpriors. Unknown shared keys fail closed the
            same way. An explicit value here still wins.

        Returns
        -------
        AdjustmentModel
            Facade with ``fit()`` and ``ate()`` / ``att()`` / ``atu()`` /
            ``cate()`` delegating to the inner outcome model.

        Raises
        ------
        ValueError
            If this model has a custom prior on a shared key whose shape
            follows the predictor set or treatment coding, or on an unknown
            shared key, and ``priors`` does not override that key.

        See Also
        --------
        pathmc.adjustment.AdjustmentModel : The returned facade.
        optimal_adjustment_set : Inspect the O-set without constructing a model.
        pathmc.interpret.datagrid : Build a covariate grid for interpret queries.
        """
        from pathmc.adjustment import AdjustmentModel

        return AdjustmentModel.from_path_model(
            self,
            query=query,
            treatment=treatment,
            outcome=outcome,
            adjustment_set=adjustment_set,
            formula=formula,
            data=data,
            families=families,
            priors=priors,
        )

    def frontdoor_identifiable(
        self,
        treatment: str,
        mediator: str,
        outcome: str,
    ) -> tuple[bool, str]:
        """Check whether the front-door criterion identifies the causal
        effect of *treatment* on *outcome* through *mediator*.

        .. note::

            This function reasons about the DAG structure declared in the
            model specification. It cannot detect omitted variables,
            missing edges, or other forms of misspecification. Use
            ``test_implications()`` to check whether the DAG's structural
            assumptions are consistent with observed data. If the spec
            includes adjustment variables that add edges absent from the
            true causal DAG, the check may report false negatives. Build a
            separate ``GraphInfo`` from the causal structure for an
            accurate check in that case.

        Parameters
        ----------
        treatment : str
            Treatment variable name.
        mediator : str
            Mediator variable name.
        outcome : str
            Outcome variable name.

        Returns
        -------
        tuple[bool, str]
            ``(identifiable, message)`` where *message* explains the
            result or describes which condition fails.
        """
        return _frontdoor_identifiable(self._graph_info, treatment, mediator, outcome)

    def collider_warnings(
        self,
        adjustment_vars: set[str],
        treatment: str,
        outcome: str,
    ) -> list[str]:
        """Warn when a proposed adjustment variable is a collider on a
        path between treatment and outcome.

        This is a structural heuristic. It flags the collider even when
        the rest of the set keeps that path blocked.
        ``is_valid_adjustment_set()`` decides whether the set satisfies
        the backdoor criterion.

        .. note::

            This function reasons about the DAG structure declared in the
            model specification. It cannot detect omitted variables,
            missing edges, or other forms of misspecification. Use
            ``test_implications()`` to check whether the DAG's structural
            assumptions are consistent with observed data.

            A ``~~`` residual covariance block is a declaration of an
            unobserved common cause of its members, so it is expanded
            into a latent confounder node before colliders are searched
            for: a variable with only one declared parent can still
            become a collider once that synthetic confounder is added.

        Parameters
        ----------
        adjustment_vars : set[str]
            Proposed adjustment set.
        treatment : str
            Treatment variable name.
        outcome : str
            Outcome variable name.

        Returns
        -------
        list[str]
            Warning strings for problematic variables.
        """
        return _collider_warnings(self._graph_info, adjustment_vars, treatment, outcome)

    def implied_independences(self) -> list[ConditionalIndependence]:
        """List all conditional independences implied by the DAG.

        For each pair of non-adjacent nodes, returns the independence
        statement with the conditioning set derived from the basis set
        method (Shipley, 2000). Works before sampling — only the graph
        structure is needed.

        A ``~~`` residual covariance block declares an unobserved common
        cause of its members, so d-separation is checked with that
        confounder made explicit: two variables joined only by a
        declared ``~~`` edge are never reported as independent.

        Returns
        -------
        list[ConditionalIndependence]
            Implied independence statements, sorted alphabetically.
        """
        return _implied_independences(self._graph_info)

    def test_implications(
        self,
        alpha: float = 0.05,
    ) -> ImplicationTestResult:
        """Test all DAG-implied conditional independences against the data.

        For each implied independence X ⊥⊥ Y | Z, computes the partial
        correlation between X and Y controlling for Z and tests whether
        it is significantly different from zero.

        A significant result flags a *violation*: the data show an
        association that the DAG says should not exist, suggesting a
        missing edge or incorrect structure. Each row also reports
        ``requested_k``, ``effective_k``, ``rank_collapsed``, and ``df``.
        When a conditioner is constant, duplicated, collinear with the
        others, or a single-level categorical that contributed no columns,
        ``rank_collapsed`` is set, ``significant`` is false, and a warning
        is emitted. The p-value still refers to the columns that entered,
        not the independence implied by the DAG. ``n_violations`` equals
        ``results["significant"].sum()``. The display does not mark that
        row pass or fail. Drop the redundant variable and re-test.

        Uses the observed data, not the posterior. Statements that name
        a latent or any other column absent from the data are skipped;
        ``implied_independences()`` may still list them. Only observable
        implications are returned.

        Parameters
        ----------
        alpha : float
            Significance level for flagging violations (default 0.05).

        Returns
        -------
        ImplicationTestResult
            Test results with ``.violations``, ``.to_dataframe()``, and
            rich display in Jupyter via ``_repr_html_()``.
        """
        self._require_data("test_implications")
        assert self._data is not None
        indeps = self.implied_independences()
        return _test_implications(
            indeps,
            self._data,
            alpha=alpha,
            categorical_vars=self._categorical_vars,
        )

    def _sync_predictive_shared(self, sibling: pm.Model) -> None:
        """Copy current shared values onto a separately compiled model.

        ``do()`` rewrites categorical bases on the estimation model before
        sampling. Predictive and prior-predictive siblings are compiled once
        and must see those values, plus any other shared data, or their draws
        use stale covariates.
        """
        assert self._gen_model is not None
        for name, var in self._gen_model.named_vars.items():
            getter = getattr(var, "get_value", None)
            if getter is None:
                continue
            other = sibling.named_vars.get(name)
            setter = getattr(other, "set_value", None)
            if setter is None:
                continue
            value = np.array(getter(borrow=True), copy=True)
            dtype = getattr(other, "dtype", None)
            if dtype is not None:
                value = value.astype(dtype, copy=False)
            setter(value)

    def _predictive_gen_model(self) -> pm.Model:
        """Return the generative model for forward sampling.

        A generative sibling samples a new outcome on every row and
        transports its realized state to children of a partially measured
        parent. Row-wise residual blocks also share one generative draw.
        """
        assert self._gen_model is not None
        assert self._data is not None
        observed_groups = any(
            group - self._latent for group in self._graph_info.joint_residual_groups
        )
        scan = getattr(self._gen_model, "_pathmc_panel_scan", None)
        if scan is not None:
            if scan.gaussian_states or not scan.sparse_outcomes:
                return self._gen_model
        elif not (
            observed_groups
            or bool(getattr(self._gen_model, "_pathmc_sparse_outcomes", ()))
        ):
            return self._gen_model
        sibling = getattr(self, "_predictive_model", None)
        if sibling is None:
            sibling = compile_to_pymc(
                self._spec,
                self._data,
                self._design_matrices,
                families=self._families,
                panel_info=self._panel_info,
                pooling=self._pooling,
                latent=self._latent,
                graph_info=self._graph_info,
                priors=self._priors,
                generative=True,
                initial=self._initial_internal,
            )
            self._predictive_model = sibling
        self._sync_predictive_shared(sibling)
        return sibling

    def _run_do(
        self,
        set: dict[str, float | np.ndarray] | None,
        kind: str,
        *,
        subgroup_indices: np.ndarray | None = None,
        average_units: bool = True,
        random_seed: int | None = None,
    ) -> DoResult:
        """Run a cross-sectional do() via graph surgery on instance state.

        Centralizes the ``run_do_pymc`` call so the instance fields
        (generative model, graph, posterior, data, families) are wired in
        one place. Callers must have passed ``_require_fitted`` first.
        """
        assert self._gen_model is not None
        assert self._data is not None
        assert self._idata is not None
        if kind == "mean" and subgroup_indices is None:
            prepared = mean_scenarios(self, [set or {}], average_units)
            if prepared is not None:
                return prepared[0]
        with self._query_cache.lock, current_data(self):
            gen_model = (
                self._predictive_gen_model()
                if kind == "predictive"
                else self._gen_model
            )
            return run_do_pymc(
                gen_model=gen_model,
                graph_info=self._graph_info,
                idata=self._idata,
                data=self._data,
                set=set,
                kind=kind,
                families=self._families,
                subgroup_indices=subgroup_indices,
                scaling_factors=self._scaling_factors,
                categorical_vars=self._categorical_vars,
                average_units=average_units,
                random_seed=random_seed,
            )

    @contextmanager
    def _categorical_intervention(self, values: Mapping[str, Any]) -> Iterator[None]:
        """Temporarily replace fitted categorical bases for a hard intervention."""
        if not values:
            yield
            return
        assert self._gen_model is not None
        assert self._data is not None
        from pathmc.categorical import encode_categorical

        unknown = set(values) - self._categorical_vars
        if unknown:
            raise KeyError(f"Unknown categorical intervention(s): {sorted(unknown)!r}.")

        shared: dict[str, Any] = {}
        updates: dict[str, np.ndarray] = {}
        for lhs, call in self._categorical_terms:
            if call.variable not in values:
                continue
            value = values[call.variable]
            if np.asarray(value).ndim != 0:
                raise ValueError(
                    f"Categorical intervention for '{call.variable}' must be one "
                    "level label, not an array."
                )
            basis_name = f"_cat_{lhs}_{call.variable}"
            shared[basis_name] = self._gen_model[basis_name]
            updates[basis_name] = encode_categorical(
                call,
                np.repeat(value, len(self._data)),
            )

        previous = {name: var.get_value() for name, var in shared.items()}
        for name, var in shared.items():
            var.set_value(updates[name])
        try:
            yield
        finally:
            for name, var in shared.items():
                var.set_value(previous[name])

    def _subgroup_effect(
        self,
        method_name: str,
        outcome: str,
        treatment: str,
        values: tuple[float, float],
        subgroup_value: float,
        value_param: str,
        kind: str,
    ) -> EstimandResult:
        """Shared implementation of ``att`` and ``atu``.

        Estimates ``E[Y(hi) - Y(lo) | treatment = subgroup_value]`` by
        empirical integration over the covariate distribution of the
        subgroup whose treatment equals ``subgroup_value``.
        """
        self._require_fitted(method_name)
        assert self._data is not None
        assert self._gen_model is not None
        if self._panel_info is not None:
            raise NotImplementedError(
                f"{method_name}() is not yet supported for panel models. "
                "Use do() with manual subgroup selection instead."
            )

        subgroup_values: float | np.ndarray = subgroup_value
        if self._scaling_factors is not None:
            subgroup_values = np.asarray(
                self._scaling_factors.to_internal(
                    np.full(len(self._data), subgroup_value, dtype=float),
                    kind="regressor",
                    dims=ScaleContext(term=treatment, data=self._data),
                )
            )
        mask = np.isclose(
            np.asarray(self._data[treatment].to_numpy(), dtype=float),
            subgroup_values,
        )
        subgroup_idx = np.where(mask)[0]
        if len(subgroup_idx) == 0:
            raise ValueError(
                f"No observations with {treatment} ≈ {subgroup_value}. "
                f"Check the {value_param} parameter or data values."
            )

        lo, hi = values
        r_lo = self._run_do({treatment: lo}, kind, subgroup_indices=subgroup_idx)
        r_hi = self._run_do({treatment: hi}, kind, subgroup_indices=subgroup_idx)
        return EstimandResult.from_contrast(
            r_hi - r_lo,
            outcome=outcome,
            treatment=treatment,
            estimand=method_name.upper(),
        )

    def falsify(
        self,
        n_permutations: int | None = None,
        significance_level: float = 0.05,
        significance_ci: float = 0.05,
        include_unconditional: bool = True,
        random_seed: int | None = None,
    ) -> FalsificationResult:
        """Falsify the whole DAG against the data via a permutation test.

        Grades the entire DAG at once, rather than one missing edge at a
        time as :meth:`test_implications` does. It counts how many
        Local Markov Conditions (implied parental conditional
        independences) the data violate, then compares that count to a
        baseline of randomly relabeled competitor graphs.

        The DAG is reported as *informative* (falsifiable) when few node
        permutations share its Markov equivalence class. An informative
        DAG that violates fewer conditions than the permuted baseline is
        the positive case: *not contradicted and testable*. A
        non-informative DAG is also *not rejected*, but that verdict is
        vacuous — interpret it as *not falsifiable* rather than as
        evidence for the graph. This ports dowhy's
        ``gcm.falsify_graph`` (Eulig et al., 2023) using the same
        partial-correlation conditional independence methodology as
        :meth:`test_implications`. Because that test is linear, purely
        nonlinear dependencies are not detected, so a "not rejected"
        verdict is only as strong as the linear-Gaussian assumption.
        ``local_violations`` includes ``requested_k``, ``effective_k``,
        ``rank_collapsed``, and ``df`` for each test on this DAG. A
        rank-deficient parent set (a constant, duplicate, or collinear
        parent) sets ``rank_collapsed`` and warns. That row stays in the
        frame, but ``given_lmc_violations``, ``n_lmc_tests``,
        ``violations``, and the permutation fraction all exclude it.
        A permuted DAG that produced no written parental test is omitted
        from that fraction, not scored as zero violations. If every drawn
        permutation is omitted, ``falsified`` is unset and the summary,
        compact repr, and HTML say the LMC comparison was not run. The
        summary names the collapsed count separately. If every requested
        test collapses, the DAG cannot be evaluated.

        Uses the observed data, not the posterior, and works before
        sampling. Models with residual covariances (``~~``) are not
        supported and raise ``ValueError`` — falsify the directed
        structure without the ``~~`` terms instead.

        Parameters
        ----------
        n_permutations : int | None
            Number of permuted DAGs in the baseline. Defaults to
            ``round(1 / significance_level)``. For small graphs (at most
            7 nodes), if it meets or exceeds the number of distinct node
            relabelings (``n!``), all are enumerated exactly; otherwise
            random relabelings are sampled.
        significance_level : float
            Significance level for the permutation-based verdict
            (default 0.05).
        significance_ci : float
            Significance level for each conditional independence test
            (default 0.05).
        include_unconditional : bool
            Whether to also test unconditional independences implied by
            root nodes (default ``True``).
        random_seed : int | None
            Seed for the permutation sampler, for reproducible results.

        Returns
        -------
        FalsificationResult
            Verdict (``.falsified``, ``.falsifiable``), permutation
            p-values, per-test local violations, and a ``.plot()`` helper.
        """
        self._reject_measurement_model("falsify")
        self._require_data("falsify")
        assert self._data is not None
        return _falsify_graph(
            self._graph_info,
            self._data,
            n_permutations=n_permutations,
            significance_level=significance_level,
            significance_ci=significance_ci,
            include_unconditional=include_unconditional,
            random_seed=random_seed,
            categorical_vars=self._categorical_vars,
        )

    def _refit_permuted(
        self,
        treatment: str,
        seed: int,
        sample_kwargs: dict[str, Any],
    ) -> PathModel:
        """Rebuild and fit a copy of this model with *treatment* permuted.

        Row-shuffles the treatment column (severing its link to the
        outcome) and re-runs the full :func:`model` pipeline on the
        perturbed data, then fits. Used by :meth:`refute_placebo`. Requires
        a model created via :func:`model` (so ``_construction`` is set).
        """
        assert self._data is not None
        assert self._construction is not None

        rng = np.random.default_rng(seed)
        # Gather rows rather than rebuilding the column from a numpy array so
        # the dtype survives: a pandas Categorical keeps its declared level
        # order, which fixes the default reference on the refit.
        row_order = rng.permutation(len(self._data))
        permuted_column = self._data[row_order][treatment]
        permuted_data = self._data.with_columns(
            permuted_column.alias(treatment)
        ).to_native()

        c = self._construction
        clone = model(
            c["spec_string"],
            data=permuted_data,
            families=c["families"],
            panel=c["panel"],
            pooling=c["pooling"],
            latent=c["latent"],
            # Use the current merged priors (not the original model() argument)
            # so priors changed via set_priors() are honored on refit.
            priors=self._priors,
            # NOTE: no scaling= here. self._data already holds the scaled
            # columns, so the refit happens in the same internal units as
            # the original fit; re-fitting factors from permuted data
            # would change the scale mid-refutation.
            # Explicit initials are already in model units. Inferred
            # initials are re-read from the clone's (already scaled) frame.
            _initial_internal=(
                self._initial_internal if self._initial_explicit else None
            ),
        )
        # The per-fold seed is owned here so every fold is independent and the
        # whole refutation is reproducible; a random_seed in sample_kwargs would
        # otherwise couple all folds to one sampler seed, so it is dropped.
        fit_kwargs = {
            k: v
            for k, v in sample_kwargs.items()
            if k not in ("random_seed", "compute_log_likelihood")
        }
        fit_kwargs["random_seed"] = seed
        fit_kwargs.setdefault("progressbar", False)
        # Placebo refits only need the ATE posterior, never LOO/WAIC, so skip
        # the per-fold log-likelihood pass (J-times wasted work otherwise).
        clone.fit(compute_log_likelihood=False, **fit_kwargs)
        return clone

    def refute_placebo(
        self,
        outcome: str,
        treatment: str,
        *,
        values: tuple[float, float] = (0.0, 1.0),
        n_permutations: int = 4,
        significance_level: float = 0.05,
        sample_kwargs: dict[str, Any] | None = None,
        random_seed: int | None = None,
    ) -> PlaceboRefutationResult:
        """Refute the estimated effect with a Bayesian placebo treatment.

        Permutes the *treatment* column ``n_permutations`` times, re-fitting
        and re-estimating the ATE each time. A sound pipeline reports no
        effect for a permuted treatment. The per-permutation posterior
        summaries are pooled through a hierarchical normal-normal
        random-effects model that separates the systematic placebo bias
        ``mu_null`` (which should straddle zero) from the structural
        volatility ``tau_het``; the real effect is then calibrated against
        the resulting null predictive distribution.

        Each permutation triggers a full MCMC re-fit, so cost scales
        linearly with *n_permutations*.

        Parameters
        ----------
        outcome : str
            Outcome variable name.
        treatment : str
            Treatment variable to replace with a placebo. Must be an
            observed (non-latent) data column.
        values : tuple[float, float]
            ``(lo, hi)`` intervention values for the ATE contrast
            (default ``(0.0, 1.0)``), matching :meth:`ate`.
        n_permutations : int
            Number of placebo permutations / folds (default 4). Four is a
            floor — the between-fold volatility ``tau_het`` is
            prior-dominated at small J; use 8+ for a data-driven null
            spread (each fold is a full MCMC re-fit, so cost is linear).
        significance_level : float
            Threshold for the ``effect_survives`` verdict (default 0.05).
        sample_kwargs : dict | None
            Keyword arguments forwarded to ``.fit()`` for each placebo
            re-fit and to the hierarchical null model's sampler.
        random_seed : int | None
            Seed for reproducible permutations and hierarchical fit.

        Returns
        -------
        PlaceboRefutationResult
            Placebo null summary, verdicts (``.passes_placebo``,
            ``.effect_survives``), calibration (``.z_cal``, ``.p_tail``),
            and a ``.plot()`` helper.

        Raises
        ------
        RuntimeError
            If the model was created without data, called before
            ``.fit()``, or not created via :func:`pathmc.model`.
        ValueError
            If *treatment*/*outcome* are invalid or *n_permutations* < 2.
        NotImplementedError
            If the model is a panel model (not yet supported).
        """
        self._reject_measurement_model("refute_placebo")
        self._require_fitted("refute_placebo")
        return _refute_placebo(
            self,
            outcome,
            treatment,
            values=values,
            n_permutations=n_permutations,
            significance_level=significance_level,
            sample_kwargs=sample_kwargs,
            random_seed=random_seed,
        )

    def _normalize_query_initial(
        self,
        initial: Mapping[str, Any] | None,
        simulate_over: str | None,
    ) -> dict[str, xr.DataArray] | None:
        """Validate a query override before any execution model is built."""
        if initial is None:
            return None
        if self._data is None or self._panel_info is None:
            raise ValueError(
                "initial= cannot be aligned without data and a panel. "
                "Pass data= and panel= to model() so each unit label and "
                "scale can be resolved."
            )
        if simulate_over != "time":
            raise ValueError(
                "initial= is only used by time-forward panel simulation. "
                "Pass simulate_over='time', or omit initial=."
            )
        bases = required_initial_keys(self._spec, None, latent=set(self._latent))
        if not bases:
            raise ValueError(
                "initial= applies to observed lag() bases, and this model "
                "has none. Omit initial=. Adstock carry is not set through "
                "initial=."
            )
        return normalize_initial_states(
            initial,
            required=bases,
            unit_labels=self._panel_info.unit_labels,
            data=self._data,
            panel_info=self._panel_info,
            scaling_factors=self._scaling_factors,
            kinds=lag_base_kinds(self._spec, bases),
            latent=tuple(sorted(self._latent)),
        )

    def _compile_initial_override(
        self, normalized: Mapping[str, xr.DataArray], *, generative: bool = False
    ) -> pm.Model:
        """Compile a throwaway scan model with overridden pre-sample states.

        The stored model and posterior are left untouched. Gaussian
        predictive queries do not use this path; they replace the coherent
        model's initial nodes through the execution seam.
        """
        assert self._data is not None
        arrays = {
            name: np.asarray(value.values, dtype=float)
            for name, value in normalized.items()
        }
        return compile_to_pymc(
            self._spec,
            self._data,
            self._design_matrices,
            families=self._families,
            panel_info=self._panel_info,
            pooling=self._pooling,
            latent=self._latent,
            graph_info=self._graph_info,
            priors=self._priors,
            generative=generative,
            initial=arrays,
        )

    @overload
    def do(
        self,
        set: dict[str, Any] | None = None,
        shift: dict[str, float] | None = None,
        kind: str = "mean",
        simulate_over: str | None = None,
        random_seed: int | None = None,
        *,
        average_units: bool = True,
        initial: Mapping[str, Any] | None = None,
        policy: None = None,
        horizon: None = None,
        n_simulations: None = None,
        keep_trajectories: None = None,
    ) -> DoResult: ...

    @overload
    def do(
        self,
        set: dict[str, Any] | None = None,
        shift: dict[str, float] | None = None,
        kind: str = "mean",
        simulate_over: str | None = None,
        random_seed: int | None = None,
        *,
        average_units: bool = True,
        initial: Mapping[str, Any] | None = None,
        policy: TreatmentPolicy,
        horizon: int | None = None,
        n_simulations: int | None = None,
        keep_trajectories: bool | None = None,
    ) -> PolicyRun: ...

    def do(
        self,
        set: dict[str, Any] | None = None,
        shift: dict[str, float] | None = None,
        kind: str = "mean",
        simulate_over: str | None = None,
        random_seed: int | None = None,
        *,
        average_units: bool = True,
        initial: Mapping[str, Any] | None = None,
        policy: Any | None = None,
        horizon: int | None = None,
        n_simulations: int | None = None,
        keep_trajectories: bool | None = None,
    ) -> Any:
        """Simulate an intervention using the do-operator.

        Uses PyMC-native graph surgery: ``pm.do()`` on the generative model
        for interventions, then ``pm.sample_posterior_predictive()``
        (kind="predictive") or ``compute_deterministics`` (kind="mean")
        for propagation.

        Parameters
        ----------
        set : dict[str, float | np.ndarray] | None
            Variables to fix at specific values (hard intervention).
            For panel models with ``simulate_over="time"``, values can
            be arrays of shape ``(n_times,)`` for time-varying
            interventions (e.g., a temporary spend increase). A NaN in
            that array releases the step of an endogenous variable: the
            scan runs the variable's own equation there, and the reported
            path keeps the finite held values elsewhere. NaN does not
            release an exogenous input, which has no equation to fall
            back on.
            On a model compiled with ``scaling=``, values are in
            *business* units: pathmc divides by the fitted factor before
            graph surgery so ``do(set={"tv": 500})`` means 500 of the
            original column, not 500 scaled units.
        shift : dict[str, float] | None
            Not implemented; raises :exc:`NotImplementedError` if given.
        kind : str
            ``"mean"`` for deterministic propagation via mu Deterministics,
            ``"predictive"`` to include residual noise. Residual-covariance
            blocks are sampled from a generative sibling so that noise reaches
            descendants; the estimation likelihood is unchanged.
        simulate_over : str | None
            ``"time"`` to activate time-forward panel simulation. Required
            for models with ``lag()`` or ``adstock()``, which also require
            the model to have been fitted with ``panel=``.
        average_units : bool
            When ``True`` (default), ``kind="mean"`` averages response means
            over observation rows. ``prob`` sets this to ``False`` when the
            expression names both an endogenous variable and a per-unit
            intervention, so the comparison uses unit-level means.

        random_seed : int | None
            Seed for reproducible predictive process noise. Does not change
            stored posterior draws. Ignored for deterministic mean queries.
        initial : Mapping[str, Any] | None
            Pre-sample state for every observed ``lag()`` base, in business
            units. A scalar broadcasts to every fitted unit; a mapping must
            contain exactly the fitted unit labels. ``None`` reuses
            :attr:`initial_baseline`. An override is local to this call: it
            governs both mean and predictive recursion and does not refit
            the model or change the stored baseline. The values are the
            state before the first fitted time, not an extra outcome period.
        policy : TreatmentPolicy | None
            History-dependent treatment assigned inside the panel scan.
            Requires an explicit pre-sample baseline, ``simulate_over='time'``,
            and a Gaussian lag model. ``kind='predictive'`` is rejected:
            the policy path always integrates process noise.
        horizon : int | None
            Required. Must equal the fitted time count. Do not omit it.
        n_simulations : int | None
            Stochastic histories per posterior draw. Default 256. Minimum 2.
        keep_trajectories : bool | None
            Retain unit-level paths. Default False for a policy query.


        Returns
        -------
        DoResult | PolicyRun
            A ``set=`` or ``shift=`` query returns a ``DoResult``. A
            ``policy=`` query returns a ``PolicyRun``. The two are not one
            type and cannot be subtracted.

        Raises
        ------
        RuntimeError
            If called before ``.fit()``.
        ValueError
            If ``kind`` is not ``"mean"`` or ``"predictive"``. Also if
            ``simulate_over="time"`` without panel, or if an intervention
            on an ``hsgp()`` input falls outside the basis boundary
            ``[mid - L, mid + L]`` frozen from the fitted data (beyond it
            the basis aliases instead of extrapolating), or if a temporal
            scan model is simulated without ``simulate_over="time"``.
        """
        idata = self._require_fitted("do")
        assert self._data is not None
        assert self._gen_model is not None

        if shift:
            raise NotImplementedError(
                "do(shift=...) is not yet implemented. Use do(set=...) for hard "
                "interventions."
            )
        if (
            policy is not None
            or horizon is not None
            or n_simulations is not None
            or keep_trajectories is not None
        ):
            if policy is None:
                raise ValueError(
                    "horizon=, n_simulations=, and keep_trajectories= require "
                    "policy=. Pass a TreatmentPolicy, or omit those arguments."
                )
            from pathmc.policy_exec import run_policy_evaluation

            return run_policy_evaluation(
                self,
                policy,
                set_values=set,
                initial=initial,
                horizon=horizon,
                n_simulations=n_simulations,
                keep_trajectories=keep_trajectories,
                random_seed=random_seed,
                kind=kind,
                simulate_over=simulate_over,
            )

        scan_info = getattr(self._gen_model, "_pathmc_panel_scan", None)
        normalized_initial = self._normalize_query_initial(initial, simulate_over)
        if scan_info is not None and simulate_over != "time":
            raise ValueError(
                "This model has temporal dependencies (lag() or adstock()), so "
                "interventions must be simulated forward in time. Pass "
                "simulate_over='time' directly to do(), or as a keyword to "
                "ate(), cate(), prob(), or sensitivity()."
            )

        categorical_vars = self._categorical_vars
        categorical_set = {
            var: value for var, value in (set or {}).items() if var in categorical_vars
        }
        numeric_set = {
            var: value
            for var, value in (set or {}).items()
            if var not in categorical_vars
        }

        if numeric_set:
            scaled_set = _scale_set_for_bounds(
                numeric_set, self._scaling_factors, self._data
            )
            _reject_hsgp_out_of_bounds(self._spec, self._data, scaled_set)
            _warn_extrapolation(
                _business_observation_frame(self._data, self._scaling_factors),
                numeric_set,
            )

        if simulate_over == "time":
            if self._panel_info is None:
                raise ValueError(
                    "simulate_over='time' requires a panel model. "
                    "Pass panel={...} to model()."
                )

            n_times = (
                scan_info.n_times
                if scan_info is not None
                else len(self._data[self._panel_info.time].unique())
            )

            if numeric_set:
                for var, val in numeric_set.items():
                    if isinstance(val, np.ndarray) and len(val) != n_times:
                        raise ValueError(
                            f"Intervention array for '{var}' has length "
                            f"{len(val)}, expected {n_times} (one per time "
                            f"step)."
                        )

            if scan_info is not None:
                time_idx = (
                    np.array(scan_info.time_values)
                    if scan_info.time_values
                    else np.arange(scan_info.n_times)
                )
                observed_by_time = observed_means_by_time(
                    self._data,
                    self._panel_info,
                    time_idx,
                    list(self._graph_info.topological_order),
                    scaling_factors=self._scaling_factors,
                )
                exec_model = (
                    self._predictive_gen_model()
                    if kind == "predictive"
                    else self._gen_model
                )
                exec_scan = exec_model._pathmc_panel_scan
                seam_initial = None
                if normalized_initial is not None:
                    if scan_info.gaussian_states and kind == "predictive":
                        seam_initial = normalized_initial
                    else:
                        exec_model = self._compile_initial_override(
                            normalized_initial,
                            generative=kind == "predictive"
                            and bool(scan_info.sparse_outcomes),
                        )
                        exec_scan = exec_model._pathmc_panel_scan
                result = run_do_panel_unified(
                    gen_model=exec_model,
                    graph_info=self._graph_info,
                    idata=idata,
                    panel_info=self._panel_info,
                    scan_info=exec_scan,
                    set=numeric_set,
                    kind=kind,
                    families=self._families,
                    random_seed=random_seed,
                    observed_by_time=observed_by_time,
                    data=self._data,
                    scaling_factors=self._scaling_factors,
                    initial=seam_initial,
                )
            else:
                with self._categorical_intervention(categorical_set):
                    time_idx = np.asarray(
                        sorted(self._data[self._panel_info.time].unique().to_list())
                    )
                    observed_by_time = observed_means_by_time(
                        self._data,
                        self._panel_info,
                        time_idx,
                        list(self._graph_info.topological_order),
                    )
                    result = run_do_static_panel(
                        gen_model=(
                            self._predictive_gen_model()
                            if kind == "predictive"
                            else self._gen_model
                        ),
                        graph_info=self._graph_info,
                        idata=idata,
                        data=self._data,
                        panel_info=self._panel_info,
                        set=numeric_set,
                        kind=kind,
                        families=self._families,
                        scaling_factors=self._scaling_factors,
                        categorical_vars=self._categorical_vars,
                        observed_by_time=observed_by_time,
                        random_seed=random_seed,
                    )

        else:
            with self._categorical_intervention(categorical_set):
                result = self._run_do(
                    numeric_set,
                    kind,
                    average_units=average_units,
                    random_seed=random_seed,
                )

        result._graph_description = describe_do_graph(
            self._spec,
            self._graph_info,
            self._families,
            set or {},
            simulate_over,
        )
        return result

    def counterfactual(
        self,
        evidence: dict[str, Any],
        do: dict[str, Any],
        allow_partial_evidence: bool = False,
    ) -> DoResult:
        """Compute unit-level counterfactual outcomes.

        For each fitted parameter draw, infer the case's disturbances from
        the factual evidence, replace the intervened equations, and propagate
        the remaining equations with the same disturbances. This additional
        conditioning distinguishes the calculation from :meth:`do`. Supplying
        evidence does not refit the model or reweight parameter draws.

        Parameters
        ----------
        evidence : dict[str, Any]
            Observed values for a specific individual. Used in the
            abduction step to recover their exogenous (U) terms. A
            categorical predictor is given as one of its fitted level
            labels and must always be supplied, since a label has no
            population mean to fall back on.
        do : dict[str, Any]
            One scalar intervention value per target. A categorical
            predictor takes a fitted level label.
        allow_partial_evidence : bool
            By default, supply every variable. With ``True``, pathmc warns
            and uses zero for omitted numeric inputs during abduction and
            zero disturbance for omitted outcomes. This shortcut does not
            integrate over the missing evidence.

        Returns
        -------
        DoResult
            Posterior over counterfactual outcomes with ``.mean(var)``,
            ``.hdi(var)``, and contrast arithmetic.

        Raises
        ------
        RuntimeError
            If called before ``.fit()``.
        ValueError
            If *evidence* or *do* keys are invalid, an intervention on an
            ``hsgp()`` input falls outside the basis boundary frozen from
            the fitted data, or the model uses non-Gaussian families.
        NotImplementedError
            If the model includes a panel, latent variables, transforms,
            lags, or basis terms.
        """
        self._reject_measurement_model("counterfactual")
        idata = self._require_fitted("counterfactual")
        if self._panel_info is not None:
            raise NotImplementedError(
                "counterfactual() is not yet supported for panel models."
            )
        if self._graph_info.latent:
            latent = ", ".join(f"'{var}'" for var in sorted(self._graph_info.latent))
            raise NotImplementedError(
                "counterfactual() is not yet supported for models with latent "
                f"variables ({latent}). Abduction requires observed values for "
                "every structural variable."
            )
        assert self._data is not None
        # Labels have no numeric range and no scale factor. The helpers
        # below skip them, so this method does not grow a private pre-filter.
        scaled_do = _scale_set_for_bounds(do, self._scaling_factors, self._data)
        _reject_hsgp_out_of_bounds(self._spec, self._data, scaled_do)
        _warn_extrapolation(
            _business_observation_frame(self._data, self._scaling_factors),
            do,
        )
        if self._scaling_factors is not None:
            do = {
                var: (
                    val
                    if var in self._categorical_vars
                    else _scale_scalar_intervention(var, val, self._scaling_factors)
                )
                for var, val in do.items()
            }
            evidence = {
                var: (
                    val
                    if var in self._categorical_vars
                    else _scale_scalar_intervention(var, val, self._scaling_factors)
                )
                for var, val in evidence.items()
            }
        result = run_counterfactual(
            spec=self._spec,
            graph_info=self._graph_info,
            idata=idata,
            evidence=evidence,
            do=do,
            families=self._families,
            allow_partial_evidence=allow_partial_evidence,
        )
        if self._scaling_factors is not None:
            return DoResult(
                ds=_unscale_do_dataset(
                    result.dataset, self._data, self._scaling_factors
                ),
                scenario=result._scenario,
                evidence=result._evidence,
            )
        return result

    def ate(
        self,
        outcome: str,
        treatment: str,
        values: tuple[float, float] = (0.0, 1.0),
        **do_kwargs: Any,
    ) -> EstimandResult:
        """Compute the average treatment effect of *treatment* on *outcome*.

        Shorthand for ``do(set={treatment: hi}) - do(set={treatment: lo})``.

        Parameters
        ----------
        outcome : str
            Outcome variable name; the default target of the result's
            accessors (``.mean()``, ``.hdi()``, ``.prob()``).
        treatment : str
            Treatment variable to intervene on.
        values : tuple[float, float]
            ``(lo, hi)`` intervention values. Default ``(0.0, 1.0)``.
        **do_kwargs
            Passed to ``do()`` (e.g. ``kind``, ``simulate_over``).

        Returns
        -------
        EstimandResult
            Contrast ``do(treatment=hi) - do(treatment=lo)``, focused on
            *outcome*.
        """
        self._require_data("ate")
        lo, hi = values
        if do_kwargs.get("kind", "mean") == "mean" and not do_kwargs.keys() - {
            "kind",
            "average_units",
            "random_seed",
        }:
            self._require_fitted("do")
            prepared = mean_scenarios(
                self,
                [{treatment: lo}, {treatment: hi}],
                do_kwargs.get("average_units", True),
            )
            if prepared is not None:
                assert self._data is not None
                for value in (lo, hi):
                    _warn_extrapolation(self._data, {treatment: value})
                return EstimandResult.from_contrast(
                    prepared[1] - prepared[0],
                    outcome=outcome,
                    treatment=treatment,
                    estimand="ATE",
                )
        r_lo = self.do(set={treatment: lo}, **do_kwargs)
        r_hi = self.do(set={treatment: hi}, **do_kwargs)
        return EstimandResult.from_contrast(
            r_hi - r_lo, outcome=outcome, treatment=treatment, estimand="ATE"
        )

    def cate(
        self,
        outcome: str,
        treatment: str,
        values: tuple[float, float] = (0.0, 1.0),
        condition: dict[str, float] | None = None,
        **do_kwargs: Any,
    ) -> EstimandResult:
        """Compute the conditional average treatment effect.

        Like ``ate()`` but with additional variables fixed in both
        scenarios, enabling effect modification analysis.

        Parameters
        ----------
        outcome : str
            Outcome variable name; the default target of the result's
            accessors.
        treatment : str
            Treatment variable to intervene on.
        values : tuple[float, float]
            ``(lo, hi)`` intervention values.
        condition : dict[str, float] | None
            Variables to fix at specific values in both scenarios.
        **do_kwargs
            Passed to ``do()``.

        Returns
        -------
        EstimandResult
            Contrast with conditioning variables held fixed, focused on
            *outcome*.
        """
        self._require_data("cate")
        if condition is None:
            condition = {}
        lo, hi = values
        set_lo: dict[str, float | np.ndarray] = {treatment: lo, **condition}
        set_hi: dict[str, float | np.ndarray] = {treatment: hi, **condition}
        r_lo = self.do(set=set_lo, **do_kwargs)
        r_hi = self.do(set=set_hi, **do_kwargs)
        return EstimandResult.from_contrast(
            r_hi - r_lo, outcome=outcome, treatment=treatment, estimand="CATE"
        )

    def att(
        self,
        outcome: str,
        treatment: str,
        values: tuple[float, float] = (0.0, 1.0),
        treated_value: float = 1.0,
        kind: str = "mean",
    ) -> EstimandResult:
        """Compute the average treatment effect on the treated (ATT).

        Estimates ``E[Y(hi) - Y(lo) | T = treated_value]`` using
        subgroup-aware empirical integration over the covariate
        distribution of the treated subgroup.

        Unlike :meth:`ate`, which averages over the full covariate
        distribution, ``att()`` restricts to rows where the treatment
        variable equals *treated_value*. In linear models without
        interactions, ATT equals ATE; they diverge with effect
        modification or nonlinear link functions.

        Parameters
        ----------
        outcome : str
            Outcome variable name (used for documentation; the contrast
            is computed over all endogenous variables).
        treatment : str
            Treatment variable to intervene on.
        values : tuple[float, float]
            ``(lo, hi)`` intervention values. Default ``(0.0, 1.0)``.
        treated_value : float
            Value of the treatment variable identifying the treated
            subgroup (default ``1.0``).
        kind : str
            ``"mean"`` for deterministic propagation, ``"predictive"``
            to include residual noise.

        Returns
        -------
        EstimandResult
            Contrast ``do(treatment=hi) - do(treatment=lo)`` integrated
            over the treated subgroup's covariate distribution, focused on
            *outcome*.

        Raises
        ------
        RuntimeError
            If called before ``.fit()``.
        NotImplementedError
            If the model is a panel model (not yet supported).
        ValueError
            If no observations match *treated_value*.

        Examples
        --------
        >>> model = pathmc.model("Y ~ T + X", data=df)
        >>> model.fit(draws=1000, tune=1000)
        >>> att = model.att("Y", "T")
        >>> att.mean()  # E[Y(1) - Y(0) | T=1]
        """
        return self._subgroup_effect(
            "att",
            outcome,
            treatment,
            values,
            subgroup_value=treated_value,
            value_param="treated_value",
            kind=kind,
        )

    def atu(
        self,
        outcome: str,
        treatment: str,
        values: tuple[float, float] = (0.0, 1.0),
        untreated_value: float = 0.0,
        kind: str = "mean",
    ) -> EstimandResult:
        """Compute the average treatment effect on the untreated (ATU).

        Estimates ``E[Y(hi) - Y(lo) | T = untreated_value]`` using
        subgroup-aware empirical integration over the covariate
        distribution of the untreated subgroup.

        Unlike :meth:`ate`, which averages over the full covariate
        distribution, ``atu()`` restricts to rows where the treatment
        variable equals *untreated_value*. In linear models without
        interactions, ATU equals ATE; they diverge with effect
        modification or nonlinear link functions.

        Parameters
        ----------
        outcome : str
            Outcome variable name (used for documentation; the contrast
            is computed over all endogenous variables).
        treatment : str
            Treatment variable to intervene on.
        values : tuple[float, float]
            ``(lo, hi)`` intervention values. Default ``(0.0, 1.0)``.
        untreated_value : float
            Value of the treatment variable identifying the untreated
            subgroup (default ``0.0``).
        kind : str
            ``"mean"`` for deterministic propagation, ``"predictive"``
            to include residual noise.

        Returns
        -------
        EstimandResult
            Contrast ``do(treatment=hi) - do(treatment=lo)`` integrated
            over the untreated subgroup's covariate distribution, focused
            on *outcome*.

        Raises
        ------
        RuntimeError
            If called before ``.fit()``.
        NotImplementedError
            If the model is a panel model (not yet supported).
        ValueError
            If no observations match *untreated_value*.

        Examples
        --------
        >>> model = pathmc.model("Y ~ T + X", data=df)
        >>> model.fit(draws=1000, tune=1000)
        >>> atu = model.atu("Y", "T")
        >>> atu.mean()  # E[Y(1) - Y(0) | T=0]
        """
        return self._subgroup_effect(
            "atu",
            outcome,
            treatment,
            values,
            subgroup_value=untreated_value,
            value_param="untreated_value",
            kind=kind,
        )

    def sensitivity(
        self,
        outcome: str,
        treatment: str,
        gamma_range: tuple[float, float] = (0.0, 1.0),
        delta_range: tuple[float, float] = (0.0, 1.0),
        n_grid: int = 20,
        values: tuple[float, float] = (0.0, 1.0),
        **do_kwargs: Any,
    ) -> SensitivityResult:
        """Assess robustness of a causal effect to unmeasured confounding.

        Applies a hypothetical fixed bias γ × δ on the reported ATE's
        intervention-contrast scale. The adjusted ATE at each grid point is::

            adjusted ATE = observed ATE − γ × δ

        For an exact linear coefficient identity, δ is U's outcome
        coefficient conditional on treatment and observed covariates;
        γ is the treatment coefficient in the auxiliary regression of U
        on treatment and those covariates. A forward U → treatment
        coefficient generally requires variance scaling; unit variance
        U alone is insufficient. The supplied product must also include
        the intervention contrast: this method does not rescale bias
        when ``values`` changes.

        This fixed shift is not an exact Bayesian refit and does not
        propagate uncertainty in γ or δ. Nonlinear response functions
        need an appropriate bias model for a causal interpretation.
        The result includes a contour plot showing which scenarios
        nullify or reverse the fitted posterior mean. See the sensitivity
        analysis example for causal assumptions and calibration.

        Parameters
        ----------
        outcome : str
            Outcome variable name.
        treatment : str
            Treatment variable name.
        gamma_range : tuple[float, float]
            ``(min, max)`` range for γ sensitivity values; calibrate their
            product with δ to the reported contrast scale.
        delta_range : tuple[float, float]
            ``(min, max)`` range for δ sensitivity values, using the same
            bias calibration as γ.
        n_grid : int
            Number of grid points per dimension (default 20).
        values : tuple[float, float]
            ``(lo, hi)`` intervention values for computing the ATE
            (default ``(0.0, 1.0)``).
        **do_kwargs
            Passed to ``ate()`` and thence to ``do()``
            (e.g. ``kind``, ``simulate_over``).

        Returns
        -------
        SensitivityResult
            Sensitivity analysis results with ``.plot()`` method.

        Raises
        ------
        RuntimeError
            If called before ``.fit()``.
        ValueError
            If the ranges are invalid or ``n_grid < 2``.
        """
        self._reject_measurement_model("sensitivity")
        self._require_fitted("sensitivity")

        all_vars = self._graph_info.exogenous | self._graph_info.endogenous
        if treatment not in all_vars:
            raise ValueError(
                f"Treatment '{treatment}' not in model. "
                f"Available variables: {sorted(all_vars)}"
            )
        if outcome not in all_vars:
            raise ValueError(
                f"Outcome '{outcome}' not in model. "
                f"Available variables: {sorted(all_vars)}"
            )

        if gamma_range[0] >= gamma_range[1]:
            raise ValueError(
                f"gamma_range must be (min, max) with min < max, got {gamma_range}."
            )
        if delta_range[0] >= delta_range[1]:
            raise ValueError(
                f"delta_range must be (min, max) with min < max, got {delta_range}."
            )
        if n_grid < 2:
            raise ValueError(f"n_grid must be >= 2, got {n_grid}.")

        ate_result = self.ate(outcome, treatment, values=values, **do_kwargs)
        ate_draws = ate_result.draws(outcome)

        return compute_sensitivity(
            observed_ate_draws=ate_draws,
            outcome=outcome,
            treatment=treatment,
            gamma_range=gamma_range,
            delta_range=delta_range,
            n_grid=n_grid,
        )

    def prob(
        self,
        expr: str,
        set: dict[str, float | np.ndarray] | None = None,
        kind: str = "predictive",
        **do_kwargs: Any,
    ) -> float:
        """Compute the probability of an expression under an intervention.

        Evaluates ``P(expr | do(set))`` using posterior predictive draws.

        Parameters
        ----------
        expr : str
            Boolean expression over variable names, e.g. ``"Y > 0"``.
        set : dict[str, float] | None
            Intervention values for the do-operator.
        kind : str
            Propagation kind (default ``"predictive"`` to include
            residual noise, which is needed for meaningful probabilities).
        **do_kwargs
            Passed to ``do()``.

        Returns
        -------
        float
            Fraction of aligned comparisons that satisfy *expr*. For
            ``kind="mean"``, a per-unit intervention is compared to
            unit-level means, not to the outcome averaged over units.
        """
        self._require_data("prob")
        names = _expr_names(expr)
        unit_level = (
            kind == "mean"
            and do_kwargs.get("simulate_over") != "time"
            and self._mean_expr_needs_unit_means(names, set)
        )
        result = self.do(
            set=set,
            kind=kind,
            average_units=not unit_level,
            **do_kwargs,
        )
        if unit_level:
            namespace: dict[str, Any] = _aligned_draw_namespace(result, names)
        else:
            namespace = {
                str(var): result.draws(str(var)) for var in result.dataset.data_vars
            }
        namespace["np"] = np
        namespace["__builtins__"] = {}
        mask = eval(expr, namespace)  # noqa: S307
        return float(np.mean(mask))

    def _mean_expr_needs_unit_means(
        self,
        names: set[str],
        set: dict[str, float | np.ndarray] | None,
    ) -> bool:
        """Whether ``kind="mean"`` must keep unit-level outcome means.

        Averaging the outcome and then comparing it to a per-unit
        intervention broadcasts that average. The probability is the
        fraction of aligned unit-level comparisons instead.
        """
        unit_vars = {
            var
            for var, val in (set or {}).items()
            if _per_unit_intervention(val) and var in names
        }
        if not unit_vars:
            return False
        return bool(names & self._graph_info.endogenous)

    def predictions(
        self,
        outcome: str,
        *,
        set: dict[str, float | np.ndarray | str] | None = None,
        newdata: IntoFrame | None = None,
    ) -> InterpretResult:
        """Interventional or associational response-mean predictions.

        Parameters
        ----------
        outcome : str
            Outcome variable name.
        set : dict[str, float | str] or None
            Intervention values. A categorical predictor takes a fitted
            level label. When omitted, predictions are associational.
        newdata : IntoFrame or None
            Covariate grid or frame to predict on, in *business* units.
            Defaults to the fitted data. On a scaled model the grid is
            divided by the fitted factors before compilation, matching
            ``do(set=)``.

        Returns
        -------
        InterpretResult
            Unit-level posterior draws for the outcome.
        """
        self._require_data("predictions")
        return _interpret_predictions(self, outcome, set=set, newdata=newdata)

    def comparisons(
        self,
        outcome: str,
        variable: str,
        *,
        contrast: tuple[float, float] = (0.0, 1.0),
        comparison: Literal["diff", "ratio", "lift"] = "diff",
        conditional: dict[str, float | str] | None = None,
        average_by: Literal["all"] | None = "all",
    ) -> EstimandResult | InterpretResult:
        """Interventional contrasts between two values of a variable.

        With ``comparison="diff"`` and ``average_by="all"``, matches
        :meth:`ate` on the same contrast.

        Parameters
        ----------
        outcome : str
            Outcome variable name.
        variable : str
            Variable to vary under ``do()``.
        contrast : tuple[float, float]
            ``(lo, hi)`` intervention values.
        comparison : str
            ``"diff"``, ``"ratio"``, or ``"lift"``.
        conditional : dict[str, float | str] or None
            Additional variables held fixed at scalar values. A categorical
            predictor takes a fitted level label.
        average_by : str or None
            ``"all"`` collapses to :class:`EstimandResult`; ``None`` keeps
            unit-level :class:`InterpretResult` draws.

        Returns
        -------
        EstimandResult or InterpretResult
        """
        self._require_data("comparisons")
        return _interpret_comparisons(
            self,
            outcome,
            variable,
            contrast=contrast,
            comparison=comparison,
            conditional=conditional,
            average_by=average_by,
        )

    def slopes(
        self,
        outcome: str,
        wrt: str,
        *,
        slope: Literal["dydx", "eyex", "eydx", "dyex"] = "dydx",
        eps: float = 1e-4,
        conditional: dict[str, float | str] | None = None,
        average_by: Literal["all"] | None = "all",
    ) -> EstimandResult | InterpretResult:
        """Finite-difference interventional slopes.

        Parameters
        ----------
        outcome : str
            Outcome variable name.
        wrt : str
            Variable to differentiate with respect to.
        slope : str
            Slope type: ``"dydx"``, ``"eyex"``, ``"eydx"``, or ``"dyex"``.
        eps : float
            Finite-difference step size.
        conditional : dict[str, float | str] or None
            Additional variables held fixed at scalar values. A categorical
            predictor takes a fitted level label.
        average_by : str or None
            ``"all"`` collapses to :class:`EstimandResult`; ``None`` keeps
            unit-level draws.

        Returns
        -------
        EstimandResult or InterpretResult
        """
        self._require_data("slopes")
        return _interpret_slopes(
            self,
            outcome,
            wrt,
            slope=slope,
            eps=eps,
            conditional=conditional,
            average_by=average_by,
        )

    def datagrid(self, **cols: list[float] | list[int]) -> pd.DataFrame:
        """Build a business-unit covariate grid from the fitted data frame.

        On a model fitted with ``scaling=``, user-supplied values are already
        business units. Columns held at their fitted mean or mode are converted
        from the model's internal scale before the grid is returned. See
        :func:`pathmc.datagrid` for details.

        Parameters
        ----------
        **cols
            Column names mapped to lists of values to cross.

        Returns
        -------
        pd.DataFrame
            Cartesian product grid with unspecified columns held constant.
        """
        self._require_data("datagrid")
        assert self._data is not None
        grid = _datagrid(self._data, **cols)
        factors = self._scaling_factors
        if factors is None:
            return grid

        for column in factors.columns_present_in(grid.columns):
            if column in cols or column not in grid.columns:
                continue
            raw_values = np.asarray(
                factors.to_business(
                    np.asarray(self._data[column].to_numpy(), dtype=float),
                    kind="regressor",
                    dims=ScaleContext(term=column, data=self._data),
                )
            )
            grid[column] = float(raw_values.mean())
        return grid


def _within_block_directed_edges(spec: Spec) -> list[str]:
    """Return ``lhs ~ member`` edges inside one residual-covariance block."""
    block_var_set, blocks = _identify_residual_blocks(spec)
    if not block_var_set:
        return []
    var_to_block = {v: block for block in blocks for v in block}
    edges: list[str] = []
    for reg in spec.regressions:
        if reg.lhs not in var_to_block:
            continue
        own_block = var_to_block[reg.lhs]
        seen: set[str] = set()
        for term in reg.terms:
            for var in _scan_term_base_vars(term):
                if var in own_block and var != reg.lhs and var not in seen:
                    seen.add(var)
                    edges.append(f"{reg.lhs} ~ {var}")
    return edges


def _reject_within_block_directed_edges(spec: Spec, *, caller: str) -> None:
    """Refuse a directed edge inside a ``~~`` block before compiling its density.

    The residual-block likelihood centers every member on its structural mean.
    A within-block regression needs the realized parent, which is not implemented.
    """
    edges = _within_block_directed_edges(spec)
    if not edges:
        return
    shown = ", ".join(sorted(set(edges)))
    raise NotImplementedError(
        f"{caller}() cannot yet compile a directed edge inside a "
        f"residual-covariance block ({shown}): a residual-covariance block "
        "member reads another member of the same ~~ block. Drop the "
        "within-block path or the ~~ clause."
    )


def _prepare_measurement_model(
    spec: Spec,
    families: dict[str, str] | None,
    *,
    panel: dict[str, str] | None,
    pooling: str | dict | None,
    scaling: Scaling | ScalingFactors | None,
    identification: str,
) -> tuple[ResolvedMeasurement, dict[str, str]]:
    """Validate a measurement model and resolve its ``=~`` statements once.

    Endogenous factors default to ``latent_normal``: their equation carries a
    disturbance, as in lavaan. Identification heuristics are reported as
    warnings because they are necessary conditions, not proofs.
    """
    for name, value in (("panel", panel), ("pooling", pooling), ("scaling", scaling)):
        if value is not None:
            raise NotImplementedError(
                f"{name}= is not supported with measurement models (=~) yet. "
                f"Remove {name}=, or fit the structural part without '=~'."
            )
    for message in identification_warnings(spec, identification):
        warnings.warn(message, UserWarning, stacklevel=_user_stacklevel())
    resolved = resolve_measurement(spec, identification)
    merged = dict(families or {})
    for factor in sorted(resolved.endogenous_factors):
        merged.setdefault(factor, "latent_normal")
    _reject_nonlinear_factor_terms(resolved.spec)
    return resolved, merged


def _reject_nonlinear_factor_terms(spec: Spec) -> None:
    """Raise for a factor inside a nonlinear term or a categorical factor equation.

    Interactions and transforms of a factor make its indicators nonlinear in
    the factor, and a factor equation has no intercept to anchor a
    categorical baseline. Neither is supported in v1.
    """
    factors = {m.factor for m in spec.measurements}
    for reg in spec.regressions:
        for term in reg.terms:
            if reg.lhs in factors and term.categorical is not None:
                raise NotImplementedError(
                    f"The equation of factor '{reg.lhs}' has the categorical "
                    f"predictor '{term.variable}', which is not supported yet. "
                    "Encode it as numeric indicator columns."
                )
            if (
                term.interaction_of is None
                and term.transform is None
                and (term.basis is None and term.lag_of is None)
            ):
                continue
            touched = sorted(set(_scan_term_base_vars(term)) & factors)
            if term.basis is not None and term.basis.variable in factors:
                touched.append(term.basis.variable)
            if touched:
                raise NotImplementedError(
                    f"The '{reg.lhs}' equation uses factor(s) {touched} inside "
                    f"'{term.variable}', a nonlinear term. Latent interactions "
                    "and transforms of factors are not supported yet; use the "
                    "factor as a plain term."
                )


def model(
    spec_string: str,
    data: IntoFrame | None = None,
    families: dict[str, str] | None = None,
    panel: dict[str, str] | None = None,
    pooling: str | dict | None = None,
    latent: list[str] | None = None,
    priors: dict[str, Any] | None = None,
    scaling: Scaling | ScalingFactors | None = None,
    *,
    initial: Mapping[str, Any] | None = None,
    identification: str = "marker",
    formulation: str | None = None,
    _initial_internal: Mapping[str, np.ndarray] | None = None,
    **kwargs: Any,
) -> PathModel:
    """Parse a specification and compile a Bayesian path model.

    When *data* is ``None``, returns a data-free model suitable for DAG
    exploration: ``graph()``, ``equations()``, ``priors()``, and all
    identification helpers work immediately. Methods that require data
    (``fit()``, ``do()``, ``design()``, etc.) raise ``RuntimeError``
    with an actionable message.

    Parameters
    ----------
    spec_string : str
        Model specification in the pathmc DSL.
    data : IntoFrame | None
        Observed data as a pandas or polars DataFrame. When ``None``, the
        model is created in data-free mode for DAG exploration and
        identification.
    families : dict[str, str] | None
        Per-variable distribution families (default ``"gaussian"``).
    panel : dict[str, str] | None
        Panel structure with ``"unit"`` and ``"time"`` keys mapping to
        column names. Activates panel mode. Convolution adstock compiled
        without it treats row order as one series and warns.
    pooling : str | dict | None
        ``"partial"`` for random intercepts per unit. A dict like
        ``{"intercept": True, "slopes": ["var"]}`` enables random slopes.
        An optional ``"by_var"`` entry adds structured pooling: a dict
        mapping predictor names to ``{"coefficient": dims}`` (dims name
        ``panel['unit']`` columns to pool over, emitting hyperpriors
        ``mu_{var}_{dim}`` / ``sigma_{var}_{dim}``) or to the bare string
        ``"none"`` (unpooled per-cell parameters, including transform
        parameters such as adstock decay). ``None`` (default) means
        complete pooling (cross-sectional).
    latent : list[str] | None
        Variables to treat as latent deterministic mediators. These must
        appear as LHS of a regression but need not have a data column.
        The model compiles without a likelihood for these variables.
    priors : dict[str, Prior] | None
        Custom prior specifications mapping parameter names to ``Prior``
        objects from ``pymc_extras``. Only the specified parameters are
        overridden; all others use sensible defaults. Call
        ``.equations()`` on the returned model to see all parameter names.

        Example::

            from pymc_extras.prior import Prior

            m = pathmc.model(
                spec,
                data,
                priors={"beta_Y": Prior("Normal", mu=0, sigma=2)},
            )

    scaling : pathmc.Scaling | ScalingFactors | None
        Scale heterogeneous columns onto a common internal scale before
        compilation, so default priors stay calibrated across units of
        different magnitude. ``Scaling.target`` configures endogenous
        (outcome) columns and ``Scaling.channel`` exogenous (predictor)
        columns; see :class:`pathmc.Scaling` for the spec format. The
        fitted factors are stored on the returned model as
        ``fitted_scaling``.

        .. note:: User-facing inputs and outputs use *business* units:
           ``do(set=)`` values are divided by the fitted factor before graph
           surgery (including per-unit factors), and ``predict()`` / ``do()``
           outputs, ``effects_summary()``, and ``effect()`` are returned in
           business units. Internal estimation still runs on the scaled
           columns; ``model.fitted_scaling`` exposes the divisors for
           :func:`simulate` and manual transforms.

    initial : Mapping[str, Any] | None
        Pre-sample state for every observed ``lag()`` base, in business
        units. A key is the base variable named by ``lag()``, not a
        generated column. A value is a finite number broadcast to every
        fitted unit, or a mapping of exactly the fitted unit labels.
        These values are the state immediately before the first fitted
        time — not the first observed row, and not an extra outcome
        period. ``None`` keeps the legacy fill: an endogenous base uses
        that unit's first observed value; an exogenous base uses a
        ``<variable>_lag1`` column when present, otherwise the first
        observed row, otherwise zeros. Explicit values replace that fill
        for fitting and for ``do()``. Latent lag bases stay on their
        ``init_{variable}`` prior. The normalized model-unit record is
        :attr:`PathModel.initial_baseline`.

    identification : {"marker", "std_lv"}
        How a measurement model (``=~``) fixes each factor's scale.
        ``"marker"`` (default, lavaan's ``sem()``) fixes the first loading of
        each factor at 1; write ``NA*y1`` to free it. ``"std_lv"`` frees
        every loading and fixes factor variances at 1; a loading may then be
        fixed only at 0, and a non-zero fixed loading raises
        ``NotImplementedError``. Ignored for models without ``=~``.
    formulation : {"marginal", "conditional"} | None
        Likelihood of a measurement model (``=~``). ``"marginal"`` (default)
        integrates the factors out and fits one multivariate normal per row,
        as lavaan and blavaan do; it needs a linear Gaussian model with
        complete rows. ``"conditional"`` samples a score for every factor and
        row, which allows missing values and any term the compiler supports.
        Both create the same named parameters, and ``do()`` and
        ``simulate()`` use the conditional generative model either way. Only
        valid for models with ``=~``.

    _initial_internal
        Private. Refit passes already-normalized model-unit arrays when
        the working frame is already scaled. Do not combine with
        ``initial=``.

    Returns
    -------
    PathModel
        Compiled model ready for inspection and fitting, or a data-free
        model for exploration when ``data`` is ``None``.

    Raises
    ------
    ValueError
        If a latent variable is not endogenous, or an observed endogenous
        variable is missing from data.
    NotImplementedError
        If a directed edge lies inside a ``~~`` block (``Y2 ~ Y1`` together
        with ``Y1 ~~ Y2``). Drop the within-block path or the ``~~`` clause.
        The same refusal applies with or without data.
    """
    if initial is not None and _initial_internal is not None:
        raise ValueError("Pass initial= or already-normalized refit arrays, not both.")
    if initial is not None and data is None:
        raise ValueError(
            "initial= cannot be aligned without data. Pass data= to model() "
            "so each unit's scale and label can be resolved."
        )
    if initial is not None and panel is None:
        raise ValueError(
            "initial= requires a panel model with lag() terms. Pass "
            "panel={'unit': ..., 'time': ...} and include lag() in the "
            "formula, or omit initial=."
        )
    spec = parse_spec(spec_string)
    _reject_within_block_directed_edges(spec, caller="model")
    latent_set = set(latent) if latent is not None else set()
    _check_identification(identification)
    if formulation is not None:
        check_formulation(formulation)
        if not spec.measurements:
            raise ValueError(
                "formulation= applies to measurement models only, and this "
                "specification has no '=~' statement. Omit formulation=."
            )
    measurement: ResolvedMeasurement | None = None
    if spec.measurements:
        formulation = formulation or "marginal"
        measurement, families = _prepare_measurement_model(
            spec,
            families,
            panel=panel,
            pooling=pooling,
            scaling=scaling,
            identification=identification,
        )
        spec = measurement.spec

    nw_data = nw.from_native(data, eager_only=True) if data is not None else None
    categorical_vars: set[str] = set()
    if nw_data is not None:
        from pathmc.categorical import fit_categorical_terms

        categorical_vars = fit_categorical_terms(spec, nw_data)
    graph_info = build_graph(spec, latent=latent_set, identification=identification)
    latent_set |= graph_info.latent_factors
    if nw_data is not None:
        clashes = sorted(graph_info.latent_factors & set(nw_data.columns))
        if clashes:
            raise ValueError(
                f"Factor(s) {clashes} are also data columns, but a factor is "
                "unobserved. Rename the factor or drop the column."
            )

    has_lag_terms = any(
        term.lag_of is not None for reg in spec.regressions for term in reg.terms
    )
    if has_lag_terms and panel is None:
        raise ValueError(
            "lag() terms require a panel model. Pass panel={'unit': ..., "
            "'time': ...} to model()."
        )

    if nw_data is not None:
        endogenous_lhs = {reg.lhs for reg in spec.regressions}
        for var in endogenous_lhs:
            if var not in latent_set and var not in nw_data.columns:
                raise ValueError(
                    f"Endogenous variable '{var}' not found in data columns. "
                    f"If '{var}' is an unobserved mediator, declare it via "
                    f"latent=['{var}']."
                )

    panel_info: PanelInfo | None = None
    if panel is not None:
        if nw_data is None:
            raise ValueError(
                "panel= requires data. Provide data= alongside panel=, "
                "or omit panel= for data-free DAG exploration."
            )
        # The scan compiler and vectorized convolution transforms reshape rows
        # to a dense (n_times, n_units) grid; only row-wise panel models with
        # no lag/adstock convolution may be unbalanced.
        panel_info = build_panel_info(
            nw_data,
            panel,
            require_rectangular=_requires_rectangular_panel(spec, graph_info),
        )
        nw_data = attach_composite_unit(nw_data, panel_info)

    scaling_factors: ScalingFactors | None = None
    if scaling is not None:
        if nw_data is None:
            raise ValueError(
                "scaling= requires data. Provide data= alongside scaling=, "
                "or omit scaling= for data-free DAG exploration."
            )
        endogenous_lhs = {reg.lhs for reg in spec.regressions}
        term_vars: set[str] = set()
        for reg in spec.regressions:
            for t in reg.terms:
                term_vars.update(_scan_term_base_vars(t))
        target_columns = endogenous_lhs - latent_set
        channel_columns = term_vars - endogenous_lhs
        scaling, excluded = _exclude_scaled_basis_inputs(
            scaling,
            _raw_basis_input_vars(spec),
            target_columns,
            channel_columns,
        )
        scaling_factors = fit_scaling(
            scaling,
            nw_data,
            panel_info=panel_info,
            target_columns=target_columns - excluded,
            channel_columns=channel_columns - excluded - categorical_vars,
        )
        scaling_factors = _exclude_categorical_scaling(
            scaling_factors, categorical_vars
        )
        nw_data = scaling_factors.transform(nw_data)

    compiled_initial: Mapping[str, np.ndarray] | None = _initial_internal
    if initial is not None:
        assert nw_data is not None and panel_info is not None
        bases = required_initial_keys(spec, None, latent=latent_set)
        if not bases:
            raise ValueError(
                "initial= applies to observed lag() bases, and this model "
                "has none. Omit initial=. Adstock carry is not set through "
                "initial=."
            )
        normalized = normalize_initial_states(
            initial,
            required=bases,
            unit_labels=panel_info.unit_labels,
            data=nw_data,
            panel_info=panel_info,
            scaling_factors=scaling_factors,
            kinds=lag_base_kinds(spec, bases),
            latent=tuple(sorted(latent_set)),
        )
        compiled_initial = {
            name: np.asarray(value.values, dtype=float)
            for name, value in normalized.items()
        }

    path_model = PathModel(
        spec=spec,
        graph_info=graph_info,
        data=nw_data,
        families=families,
        panel_info=panel_info,
        pooling=pooling,
        latent=latent_set,
        priors=priors,
        scaling_factors=scaling_factors,
        initial_internal=compiled_initial,
        initial_explicit=initial is not None or _initial_internal is not None,
        formulation=formulation,
    )
    path_model._measurement = measurement
    path_model._construction = {
        "spec_string": spec_string,
        "families": families,
        "panel": panel,
        "pooling": pooling,
        "latent": latent,
        "scaling": scaling,
        "initial": initial,
        "identification": identification,
        "formulation": formulation,
        # Recorded for completeness only. _refit_permuted intentionally
        # rebuilds with the current merged self._priors (not this original
        # arg) so priors changed via set_priors() are honored on refit.
        "priors": priors,
    }
    return path_model


def _invert_generated_columns(
    factors: ScalingFactors,
    columns: dict[str, nw.Series],
    df: nw.DataFrame,
    backend: Any,
) -> dict[str, nw.Series]:
    """Multiply generated endogenous columns back into business units."""
    out: dict[str, nw.Series] = {}
    for var, series in columns.items():
        values = factors.to_business(
            np.asarray(series.to_numpy(), dtype=float),
            kind="outcome",
            dims=ScaleContext(term=var, data=df),
        )
        out[var] = nw.new_series(var, np.asarray(values), backend=backend)
    return out


def _prepare_simulation_frame(
    spec: Spec,
    nw_data: nw.DataFrame,
    panel_info: PanelInfo | None,
    scaling_factors: ScalingFactors | None,
) -> nw.DataFrame:
    """Zero-fill endogenous columns and apply scaling for simulate paths."""
    endogenous_lhs = [reg.lhs for reg in spec.regressions]
    data_sim = nw_data.with_columns([nw.lit(0.0).alias(var) for var in endogenous_lhs])
    if scaling_factors is not None:
        data_sim = scaling_factors.transform(data_sim)
    return data_sim


def _noncentered_mapping(gen_model: pm.Model) -> dict[str, tuple[str, str, str]]:
    return getattr(gen_model, "_pathmc_noncentered", {})


def _public_param_name(gen_model: pm.Model, name: str) -> str:
    for centered, (offset_name, _, _) in _noncentered_mapping(gen_model).items():
        if name == offset_name:
            return centered
    layout = getattr(gen_model, "_pathmc_scale_layout", None)
    if layout is not None:
        return layout.reported_names().get(name, name)
    return name


def _realize_factor_scales(
    gen_model: pm.Model, params: dict[str, Any]
) -> dict[str, Any]:
    """Turn reported measurement-model parameters into the raw ones sampled.

    ``simulate()`` takes reported loadings, factor SDs and correlations; the
    model samples them on the unit-factor scale (:mod:`pathmc.factor_scale`).
    """
    from pathmc.factor_scale import raw_params

    layout = getattr(gen_model, "_pathmc_scale_layout", None)
    if layout is None:
        return params
    return raw_params(params, layout)


def _realize_noncentered_params(
    gen_model: pm.Model, params: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Turn centered unit effects into the unit-normal offsets ``pm.do`` sets.

    Hierarchical intercepts and slopes are sampled as
    ``name_offset ~ N(0, 1)`` with ``name = mu + sigma * offset``. Callers
    still pass the centered vector. A scale at or below 1e-12 cannot
    represent a centered vector that differs from ``mu`` through that
    product, so those values are applied to the centered Deterministic
    itself. The offset is still fixed, at 0, so the free RV has a value.
    """
    mapping = _noncentered_mapping(gen_model)
    if not mapping:
        return params, {}
    params = dict(params)
    singular_values: dict[str, Any] = {}
    for centered, (offset_name, mu_name, sigma_name) in mapping.items():
        if centered not in params:
            continue
        if offset_name in params:
            raise ValueError(
                f"Pass '{centered}' or '{offset_name}', not both. "
                f"simulate() takes the centered '{centered}' unit vector."
            )
        if mu_name not in params or sigma_name not in params:
            raise ValueError(
                f"'{centered}' needs '{mu_name}' and '{sigma_name}' so "
                "simulate() can recover the unit-normal offset. Pass all three."
            )
        mu = np.asarray(params[mu_name], dtype=float)
        sigma = np.asarray(params[sigma_name], dtype=float)
        value = np.asarray(params.pop(centered), dtype=float)
        safe = np.where(np.abs(sigma) > 1e-12, sigma, 1.0)
        offset = (value - mu) / safe
        params[offset_name] = np.where(np.abs(sigma) > 1e-12, offset, 0.0)
        if np.any(np.abs(sigma) <= 1e-12):
            singular_values[centered] = value
    return params, singular_values


def simulate(
    spec_string: str,
    data: IntoFrameT,
    params: dict[str, Any],
    families: dict[str, str] | None = None,
    latent: list[str] | set[str] | None = None,
    panel: dict[str, str] | None = None,
    pooling: str | dict | None = None,
    scaling: Scaling | ScalingFactors | None = None,
    random_seed: int | np.random.Generator | None = None,
    *,
    identification: str = "marker",
) -> IntoFrameT:
    """Simulate data from a pathmc model with known parameter values.

    Builds a generative PyMC model from the specification, fixes all
    parameter random variables at the values in *params* using
    ``pm.do()``, and draws one simulated dataset.

    This is useful for:

    - **Simulate-and-recover** workflows: generate data from known
      parameters, build and fit the model, and verify that the posterior
      concentrates around the truth.
    - **Teaching**: create pedagogical datasets with exact causal
      structure matching the model DAG.
    - **Power analysis**: generate data under hypothesized effect
      sizes and check whether the model can detect them.

    Parameters
    ----------
    spec_string : str
        Model specification in the pathmc DSL. All regressions define
        the generative structure (e.g. ``"M ~ X\\nY ~ M + X"``).
    data : IntoFrame
        pandas or polars DataFrame containing the exogenous variables
        (predictors). Endogenous (outcome) columns need not be present —
        they will be simulated. If present, they are ignored.
    params : dict[str, Any]
        True parameter values keyed by PyMC variable name. Typical
        keys are ``"beta_{var}"`` (coefficient vector) and
        ``"sigma_{var}"``. For a Gaussian outcome, ``sigma_{var}`` is
        the residual standard deviation, which equals the distribution
        scale. For StudentT, ``sigma_{var}`` is the scale, not the
        residual standard deviation. ``simulate()`` leaves that supplied
        value unchanged so a posterior round-trip is not converted twice.
        Cross-sectional draws use that scale with ``nu_{var}``. Scan
        lag-carry reconstructs each state as ``mu + sigma_{var} * e``,
        where ``e`` is a unit normal innovation, so the innovation scale
        is ``sigma_{var}`` and ``nu`` is not used. For residual covariances
        (``~~``), supply ``"chol_{block_name}"`` as the packed
        lower-triangular Cholesky vector of length ``k(k+1)/2``
        (PyMC ``LKJCholeskyCov`` packing); block members' simulated
        columns share the correlated residuals. Descendants of block
        members receive the realized noisy draws. Within-block directed
        edges (one member regressing on another) still raise
        ``NotImplementedError``. Hierarchical unit effects
        (``alpha_{var}``, ``slope_{lhs}_{var}``) are passed as the
        centered unit vectors, not the ``*_offset`` free parameters
        the sampler uses. For ``hsgp()``
        terms, supply ``"ell_{lhs}_{var}"``, ``"eta_{lhs}_{var}"``, and
        ``"beta_hsgp_{lhs}_{var}"`` (length ``m``). Transform
        parameters are keyed by their user-chosen DSL names, e.g.
        ``adstock(tv, decay=theta_tv)`` expects ``"theta_tv"``, and
        nested chains honor each link's parameter. Use
        ``pathmc.model(...).equations()`` on a dummy dataset to discover
        expected names and shapes.
    families : dict[str, str] | None
        Per-variable distribution families (default ``"gaussian"``).
        Supports the same families as :func:`model`: ``"gaussian"``,
        ``"bernoulli"``, ``"poisson"``, ``"negbinomial"``,
        ``"studentt"``, ``"latent_normal"``.
    latent : list[str] | set[str] | None
        Variables to treat as latent (unobserved). These are compiled
        without a likelihood and their simulated values are included
        in the output. Deterministic latent nodes have no ``sigma``
        parameter; stochastic latent nodes (``families={"M":
        "latent_normal"}``) do.
    panel : dict[str, str] | None
        Panel structure ``{"unit": ..., "time": ...}`` mapping to column
        names, activating panel mode. Required when the spec uses
        ``lag()`` terms (an error is raised otherwise, mirroring
        :func:`model`). With *panel*, temporal state starts cold:
        lagged endogenous terms and adstock carry begin at zero at each
        unit's first time step, matching the compiler's init semantics.
        Residual blocks (``~~``) are supported for complete observed
        Gaussian scan panels, with one globally shared covariance and
        independent innovations across units and time before propagation.
        Packed factors must be finite vectors with positive diagonals;
        no separate member ``sigma`` parameter is required. Latent nodes
        and non-Gaussian equations cannot be combined with scan + ``~~``.
        Supplied endogenous columns are ignored, including NaN columns.
        Convolution adstock compiled without *panel* treats row order as
        one series and warns.
    pooling : str | dict | None
        Pooling configuration forwarded to the compiler, identical to
        :func:`model`: ``"partial"`` for random intercepts per unit
        (then *params* must supply the ``alpha_{var}`` unit vectors,
        and their hierarchical means/scales even though they are
        clamped), a dict with ``"by_var"`` entries (then *params* must
        supply the per-cell ``beta_{var}`` vectors and the dim-indexed
        ``mu_{var}_{dim}`` / scalar ``sigma_{var}_{dim}`` hyperpriors),
        or ``None`` for complete pooling.
    scaling : pathmc.Scaling | ScalingFactors | None
        Inverse-scaling hook mirroring the ``scaling=`` argument of
        :func:`model`. When given, exogenous channel columns are divided
        by the fitted factors before compilation — so *params* are
        interpreted in the same scaled units estimation uses — and every
        generated endogenous column is multiplied back by its factor, so
        outputs land in business units. Omit *scaling* entirely (the
        default) when your truth parameters already live in raw data
        units: nothing is scaled or inverted. Target specs must be
        grid-based (``"fixed"`` / ``"divide"``) here because outcome
        values do not exist before simulation; for the exact
        estimation-time scales of a ``"max"`` / ``"mean"`` fit, pass the
        fitted model's ``fitted_scaling`` object directly.

    Returns
    -------
    IntoFrame
        Copy of *data* (same backend as the input) with simulated
        endogenous columns appended (including latent variables).
        Internal composite unit keys derived for multi-dimensional
        panels are not returned.

    Raises
    ------
    ValueError
        If required parameter values are missing from *params*, if a
        parameter array has the wrong shape, or if the spec contains
        ``lag()`` terms but ``panel=`` was omitted.
    NotImplementedError
        If a directed edge lies inside a ``~~`` block. Drop the
        within-block path or the ``~~`` clause.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import pathmc
    >>> rng = np.random.default_rng(42)
    >>> exog = pd.DataFrame({"X": rng.normal(size=100)})
    >>> df = pathmc.simulate(
    ...     "Y ~ X",
    ...     data=exog,
    ...     params={"beta_Y": [2.0, 0.5], "sigma_Y": 1.0},
    ...     random_seed=42,
    ... )
    >>> list(df.columns)
    ['X', 'Y']
    """
    spec = parse_spec(spec_string)
    _check_identification(identification)
    if spec.measurements:
        measurement, families = _prepare_measurement_model(
            spec,
            families,
            panel=panel,
            pooling=pooling,
            scaling=scaling,
            identification=identification,
        )
        spec = measurement.spec
    latent_set = set(latent) if latent else set()
    endogenous_lhs = [reg.lhs for reg in spec.regressions]
    endo_set = set(endogenous_lhs)

    _reject_within_block_directed_edges(spec, caller="simulate")

    nw_data = nw.from_native(data, eager_only=True)
    from pathmc.categorical import fit_categorical_terms

    categorical_vars = fit_categorical_terms(spec, nw_data)
    graph_info = build_graph(spec, latent=latent_set, identification=identification)
    latent_set |= graph_info.latent_factors

    panel_info: PanelInfo | None = None
    if panel is not None:
        panel_info = build_panel_info(nw_data, panel)
        nw_data = attach_composite_unit(nw_data, panel_info)

    scaling_factors: ScalingFactors | None = None
    if scaling is not None:
        term_vars: set[str] = set()
        for reg in spec.regressions:
            for t in reg.terms:
                term_vars.update(_scan_term_base_vars(t))
        # Latent mediators are generated endogenous columns. They are absent
        # from the input frame, but a grid target spec still fits their factor
        # so the inverse scale lands them in business units with the other
        # generated columns.
        target_columns = endo_set
        channel_columns = term_vars - endo_set
        scaling, excluded = _exclude_scaled_basis_inputs(
            scaling,
            _raw_basis_input_vars(spec),
            target_columns,
            channel_columns,
        )
        # Channel factors are fitted on the supplied exogenous columns;
        # target factors must come from a grid (or the pre-fitted object)
        # because outcomes do not exist before simulation.
        scaling_factors = fit_scaling(
            scaling,
            nw_data,
            panel_info=panel_info,
            target_columns=target_columns - excluded,
            channel_columns=channel_columns - excluded - categorical_vars,
            roles_with_data=frozenset({"channel"}),
        )
        scaling_factors = _exclude_categorical_scaling(
            scaling_factors, categorical_vars
        )

    data_sim = _prepare_simulation_frame(spec, nw_data, panel_info, scaling_factors)

    design_matrices: dict[str, nw.DataFrame] = {}
    for reg in spec.regressions:
        design_matrices[reg.lhs] = build_design_matrix(reg, data_sim)

    has_lag_terms = any(
        term.lag_of is not None for reg in spec.regressions for term in reg.terms
    )
    if has_lag_terms and panel is None:
        raise ValueError(
            "lag() terms require a panel model. Pass panel={'unit': ..., "
            "'time': ...} to simulate()."
        )

    gen_model = compile_to_pymc(
        spec,
        data_sim,
        design_matrices,
        families=families,
        panel_info=panel_info,
        pooling=pooling,
        graph_info=graph_info,
        latent=latent_set,
        generative=True,
    )

    all_rv_names = {rv.name for rv in gen_model.free_RVs}
    endo_rv_names = endo_set & all_rv_names
    block_joint_rvs: set[str] = getattr(gen_model, "_pathmc_block_joint_rvs", set())

    scan_info = getattr(gen_model, "_pathmc_panel_scan", None)
    families_eff = families or {}
    stochastic_latent_vars = {
        v for v in latent_set if families_eff.get(v, "gaussian") == "latent_normal"
    }
    stochastic_carry_vars: set[str] = set()
    discrete_draw_vars: set[str] = set()
    innovation_rv_names: set[str] = set()
    if scan_info is not None:
        endo_lag_bases = {
            base for base in _build_lag_map(spec).values() if base in endo_set
        }
        stochastic_carry_vars = {
            v
            for v in endo_lag_bases
            if v not in latent_set
            and families_eff.get(v, "gaussian") in ("gaussian", "studentt")
        }
        discrete_draw_vars = _scan_discrete_sample_vars(spec, families_eff, latent_set)
        if scan_info.gaussian_states:
            stochastic_carry_vars = set(scan_info.gaussian_states)
        innovation_rv_names = {f"innovations_{v}" for v in stochastic_latent_vars} | {
            f"carry_innovations_{v}" for v in stochastic_carry_vars
        }
        # Per-time uniforms drive Poisson/NegativeBinomial structural draws.
        # They are simulation noise, like carry innovations, unless the caller
        # pins them. Bernoulli uniforms stay required parameters.
        count_uniform_names = {
            f"discrete_uniforms_{v}"
            for v in discrete_draw_vars
            if families_eff.get(v, "gaussian") in ("poisson", "negbinomial")
        }
        supplied_count_uniforms = count_uniform_names & set(params)
        innovation_rv_names |= count_uniform_names - supplied_count_uniforms

    # Innovation sequences drive the scan recursion itself; they are
    # simulation noise, not user-supplied parameters.
    param_rv_names = (
        all_rv_names - endo_rv_names - innovation_rv_names - block_joint_rvs
    )

    params = _realize_factor_scales(gen_model, params)
    params, singular_values = _realize_noncentered_params(gen_model, params)

    missing = param_rv_names - set(params.keys())
    if missing:
        public_missing = sorted(_public_param_name(gen_model, n) for n in missing)
        public_expected = sorted(
            _public_param_name(gen_model, n) for n in param_rv_names
        )
        raise ValueError(
            f"Missing parameter values for: {public_missing}. "
            f"All model parameters must be provided. "
            f"Expected: {public_expected}"
        )

    extra = set(params.keys()) - param_rv_names
    if extra:
        warnings.warn(
            f"Ignoring unknown parameter names: {sorted(extra)}. "
            f"Expected parameter names: "
            f"{sorted(_public_param_name(gen_model, n) for n in param_rv_names)}",
            UserWarning,
            stacklevel=2,
        )

    if scan_info is not None:
        from pathmc.residuals import validate_packed_factors

        validate_packed_factors(params, graph_info.residual_blocks)

    do_dict: dict[str, Any] = {}
    for name in param_rv_names:
        rv = gen_model[name]
        arr = np.asarray(params[name])
        shape = tuple(int(d) for d in rv.shape.eval())
        if arr.shape != shape:
            if arr.ndim == 0:
                arr = np.full(shape, arr)
            else:
                public = _public_param_name(gen_model, name)
                raise ValueError(
                    f"Parameter '{public}' has shape {arr.shape}, but the model "
                    f"requires {shape}. Scalar values are broadcast to the "
                    "required shape; arrays must match it exactly. Use "
                    "pathmc.simulate_params_template() to discover names and "
                    "shapes."
                )
        do_dict[name] = arr.astype(rv.dtype)
    for name, value in singular_values.items():
        rv = gen_model[name]
        arr = np.asarray(value)
        shape = tuple(int(d) for d in rv.shape.eval())
        if arr.shape != shape:
            if arr.ndim == 0:
                arr = np.full(shape, arr)
            else:
                raise ValueError(
                    f"Parameter '{name}' has shape {arr.shape}, but the model "
                    f"requires {shape}. Scalar values are broadcast to the "
                    "required shape; arrays must match it exactly. Use "
                    "pathmc.simulate_params_template() to discover names and "
                    "shapes."
                )
        do_dict[name] = arr.astype(rv.dtype)

    fixed_model = pm.do(gen_model, do_dict)
    # Coefficients are numeric only after they are bound. Evaluate the scan
    # linear predictor here so a large intercept warns even when the outcome
    # column is absent and observed counts cannot.
    _warn_scan_rate_clip_at_fixed_coefficients(gen_model, do_dict)
    if scan_info is not None:
        # Scan-compiled panel model: draw the temporal recursion in one pass.
        # The recursion consumes its own ``carry_innovations`` sequences, so
        # for gaussian/studentT lag-carry variables the realized state that
        # fed downstream equations is ``mu_{var} + sigma_{var} *
        # carry_innovations_{var}`` -- reconstructed here rather than drawn
        # from the (conditionally independent) observation RV.
        def _to_rows(mat: np.ndarray) -> np.ndarray:
            """Unsort an (n_times, n_units) matrix into original row order."""
            return mat.T.reshape(-1)[scan_info.reverse_idx]

        entries: list[tuple[str, str, list[Any]]] = []
        for var in graph_info.topological_order:
            if var not in endo_set:
                continue
            if var in latent_set:
                if var in stochastic_latent_vars:
                    entries.append(("latent", var, [fixed_model[var]]))
                else:
                    entries.append(("mu", var, [fixed_model[f"mu_{var}"]]))
            elif scan_info.gaussian_states:
                entries.append(("state", var, [fixed_model[var]]))
            elif var in stochastic_carry_vars:
                # The realized state that fed downstream equations is
                # mu + sigma * carry_innovations; reconstruct it from the
                # drawn pieces instead of drawing the observation RV.
                entries.append((
                    "carry",
                    var,
                    [
                        fixed_model[f"mu_{var}"],
                        fixed_model[f"sigma_{var}"],
                        fixed_model[f"carry_innovations_{var}"],
                    ],
                ))
            elif var in discrete_draw_vars:
                # Observation RVs are a second draw. Children already
                # consumed ``_scan_draw_{var}`` inside the scan.
                entries.append(("state", var, [fixed_model[f"_scan_draw_{var}"]]))
            else:
                entries.append(("obs", var, [fixed_model[var]]))

        flat = [t for _, _, ts in entries for t in ts]
        drawn_scan = pm.draw(flat, random_seed=random_seed)
        if not isinstance(drawn_scan, list):
            drawn_scan = [drawn_scan]

        new_columns: dict[str, nw.Series] = {}
        pos = 0
        for kind, var, ts in entries:
            pieces = [np.asarray(v) for v in drawn_scan[pos : pos + len(ts)]]
            pos += len(ts)
            vals = (
                _to_rows(pieces[0] + pieces[1] * pieces[2])
                if kind == "carry"
                else _to_rows(pieces[0])
            )
            new_columns[var] = nw.new_series(var, vals, backend=nw_data.implementation)

        new_columns = (
            _invert_generated_columns(
                scaling_factors, new_columns, nw_data, nw_data.implementation
            )
            if scaling_factors is not None
            else new_columns
        )
        result = nw_data.with_columns(list(new_columns.values()))
        return drop_composite_unit(result, panel_info).to_native()

    named_vars = gen_model.named_vars
    endo_order = [
        v for v in graph_info.topological_order if v in endo_set and v in named_vars
    ]

    det_names = {d.name for d in gen_model.deterministics}
    latent_det_vars = [
        v
        for v in graph_info.topological_order
        if v in latent_set and v not in endo_rv_names and f"mu_{v}" in det_names
    ]

    # Exogenous factors are drawn too, so simulate-and-recover can compare
    # factor scores with the truth.
    exogenous_factors = [
        v
        for v in graph_info.topological_order
        if v in graph_info.latent_factors and v in graph_info.exogenous
    ]
    latent_det_vars += exogenous_factors
    vars_to_draw = [fixed_model[var] for var in endo_order]
    latent_det_tensors = [
        fixed_model[v if v in exogenous_factors else f"mu_{v}"] for v in latent_det_vars
    ]

    all_to_draw = vars_to_draw + latent_det_tensors
    drawn = pm.draw(all_to_draw, random_seed=random_seed)
    if not isinstance(drawn, list):
        drawn = [drawn]

    n_endo = len(endo_order)
    new_columns_xs: dict[str, nw.Series] = {}
    for var, values in zip(endo_order, drawn[:n_endo]):
        new_columns_xs[var] = nw.new_series(
            var, np.asarray(values), backend=nw_data.implementation
        )
    for var, values in zip(latent_det_vars, drawn[n_endo:]):
        new_columns_xs[var] = nw.new_series(
            var, np.asarray(values), backend=nw_data.implementation
        )

    if scaling_factors is not None:
        new_columns_xs = _invert_generated_columns(
            scaling_factors, new_columns_xs, nw_data, nw_data.implementation
        )
    result = nw_data.with_columns(list(new_columns_xs.values()))
    return drop_composite_unit(result, panel_info).to_native()


def simulate_params_template(
    spec_string: str,
    data: IntoFrame,
    panel: dict[str, str] | None = None,
    pooling: str | dict | None = None,
    families: dict[str, str] | None = None,
    latent: list[str] | set[str] | None = None,
    scaling: Scaling | ScalingFactors | None = None,
    *,
    identification: str = "marker",
) -> dict[str, Any]:
    """List every parameter ``simulate()`` requires for a specification.

    Compiles the same zero-filled placeholder generative model that
    :func:`simulate` builds internally and reports, for each free
    parameter random variable, its name, shape, and dtype — without
    drawing any data or running MCMC. Use it to author the ``params``
    dictionary for simulate-and-recover workflows instead of inspecting
    a throwaway ``model().equations()`` printout.

    Each entry maps a parameter name to a descriptor dictionary with:

    - ``"kind"``: ``"scalar"``, ``"vector"``, ``"matrix"``, or
      ``"{n}-d array"`` for higher-rank values.
    - ``"shape"``: tuple of axis lengths (empty for scalars).
    - ``"dtype"``: NumPy dtype string of the underlying tensor.

    Shapes are concrete: under ``pooling="partial"`` with a ``panel=``,
    unit-indexed hierarchical parameters are reported as
    ``(n_units,)`` vectors (e.g. ``alpha_Y``), with their hierarchical
    means and scales as scalars (e.g. ``mu_alpha_Y``,
    ``sigma_alpha_Y``). Residual covariances (``~~``) report the packed
    Cholesky vector ``chol_{block}`` of length ``k(k+1)/2``, and
    ``hsgp()`` terms report ``ell_{lhs}_{var}`` and ``eta_{lhs}_{var}``
    scalars plus ``beta_hsgp_{lhs}_{var}`` of length ``m``.

    Parameters
    ----------
    spec_string : str
        Model specification in the pathmc DSL, exactly as passed to
        :func:`simulate`.
    data : IntoFrame
        Placeholder DataFrame. Column names and dtypes must be real
        (missing exogenous predictors raise the same errors as
        :func:`model`), but values are irrelevant — endogenous columns
        are zero-filled just as in :func:`simulate`. *scaling* is
        validated structurally but not fitted here (data-derived target
        scales require :func:`simulate` or a pre-fitted
        :class:`~pathmc.scaling.ScalingFactors`).
    panel : dict[str, str] | None
        Panel metadata ``{"unit": ..., "time": ...}`` when the spec uses
        ``lag()`` terms or partial pooling. Omitting it for a lagged
        spec raises the same error as :func:`model`.
    pooling : str | dict | None
        Pooling configuration (e.g. ``"partial"`` or a dict with
        ``"by_var"`` entries) forwarded to the compiler so hierarchical
        parameters appear in the template.
    families : dict[str, str] | None
        Per-variable distribution families, same as :func:`simulate`.
    latent : list[str] | set[str] | None
        Variables to treat as latent (unobserved). Deterministic latent
        variables contribute no parameters; stochastic ones
        (``"latent_normal"``) contribute their ``sigma_{var}``.
    scaling : pathmc.Scaling | ScalingFactors | None
        Accepted for symmetry with :func:`simulate` and validated
        structurally, but parameter shapes do not change with scaling:
        random variables live in the model's internal (scaled) units
        either way. Supply the same object you will pass to
        :func:`simulate`.

    Returns
    -------
    dict[str, Any]
        Parameter name -> descriptor dictionary (see above). Every key
        is required by ``params`` in a subsequent :func:`simulate`
        call; no other keys are accepted.
        For observed Gaussian scan residual blocks, includes one packed
        ``chol_{block}`` vector in sorted member order, with length
        ``k(k+1)/2``. Member scales and process innovations are not separate
        simulation parameters. Factors live in model units.

    Raises
    ------
    ValueError
        If the spec contains ``lag()`` terms but ``panel=`` was omitted,
        or if required exogenous columns are missing from *data*.
    NotImplementedError
        If a directed edge lies inside a ``~~`` block. Drop the
        within-block path or the ``~~`` clause.

    Examples
    --------
    >>> import pandas as pd
    >>> import pathmc
    >>> template = pathmc.simulate_params_template(
    ...     "M ~ X\\nY ~ M + X",
    ...     data=pd.DataFrame({"X": [0.0]}),
    ... )
    >>> sorted(template)
    ['beta_M', 'beta_Y', 'sigma_M', 'sigma_Y']
    >>> template["beta_Y"]
    {'kind': 'vector', 'shape': (3,), 'dtype': 'float64'}
    """
    spec = parse_spec(spec_string)
    _check_identification(identification)
    if spec.measurements:
        measurement, families = _prepare_measurement_model(
            spec,
            families,
            panel=panel,
            pooling=pooling,
            scaling=scaling,
            identification=identification,
        )
        spec = measurement.spec
    _reject_within_block_directed_edges(spec, caller="simulate_params_template")
    validate_scaling_config(scaling)
    latent_set = set(latent) if latent else set()

    nw_data = nw.from_native(data, eager_only=True)
    from pathmc.categorical import fit_categorical_terms

    fit_categorical_terms(spec, nw_data)
    graph_info = build_graph(spec, latent=latent_set, identification=identification)
    latent_set |= graph_info.latent_factors

    has_lag_terms = any(
        term.lag_of is not None for reg in spec.regressions for term in reg.terms
    )
    if has_lag_terms and panel is None:
        raise ValueError(
            "lag() terms require a panel model. Pass panel={'unit': ..., "
            "'time': ...} to simulate_params_template()."
        )

    panel_info: PanelInfo | None = None
    if panel is not None:
        panel_info = build_panel_info(nw_data, panel)
        nw_data = attach_composite_unit(nw_data, panel_info)

    endo_set = {reg.lhs for reg in spec.regressions}

    data_sim = _prepare_simulation_frame(spec, nw_data, panel_info, None)

    design_matrices: dict[str, nw.DataFrame] = {}
    for reg in spec.regressions:
        design_matrices[reg.lhs] = build_design_matrix(reg, data_sim)

    gen_model = compile_to_pymc(
        spec,
        data_sim,
        design_matrices,
        families=families,
        panel_info=panel_info,
        pooling=pooling,
        latent=latent_set,
        graph_info=graph_info,
        generative=True,
    )

    block_joint_rvs: set[str] = getattr(gen_model, "_pathmc_block_joint_rvs", set())

    mapping = _noncentered_mapping(gen_model)
    offset_names = {offset for offset, _, _ in mapping.values()}
    template: dict[str, Any] = {}
    families_eff = families or {}
    count_uniform_names = {
        f"discrete_uniforms_{v}"
        for v in _scan_discrete_sample_vars(spec, families_eff, latent_set)
        if families_eff.get(v, "gaussian") in ("poisson", "negbinomial")
    }

    def _record(name: str, rv: Any) -> None:
        shape = tuple(int(d) for d in rv.shape.eval())
        if len(shape) == 0:
            kind = "scalar"
        elif len(shape) == 1:
            kind = "vector"
        elif len(shape) == 2:
            kind = "matrix"
        else:
            kind = f"{len(shape)}-d array"
        template[name] = {
            "kind": kind,
            "shape": shape,
            "dtype": str(rv.dtype),
        }

    for rv in gen_model.free_RVs:
        # Stochastic endogenous RVs (observed outcomes / stochastic
        # latents) are simulation outputs, not params entries. The
        # ``innovations_*`` / ``carry_innovations_*`` sequences drive the
        # scan recursion itself: simulate() draws them internally.
        # Residual-block joint RVs are realized noise, not user params.
        # Poisson/NegativeBinomial per-time uniforms are the same kind of
        # noise. Bernoulli uniforms stay required parameters.
        # Hierarchical offsets are an internal sampler detail; the template
        # lists the centered unit effect instead.
        if (
            rv.name in endo_set
            or rv.name in block_joint_rvs
            or rv.name in count_uniform_names
            or rv.name in offset_names
            or rv.name.startswith((
                "innovations_",
                "carry_innovations_",
            ))
        ):
            continue
        _record(rv.name, rv)
    for centered in mapping:
        _record(centered, gen_model[centered])
    layout = getattr(gen_model, "_pathmc_scale_layout", None)
    if layout is not None:
        # Measurement models sample raw, unit-factor-scale parameters; the
        # template lists the reported ones simulate() takes instead.
        for raw_name, reported in layout.reported_names().items():
            template.pop(raw_name, None)
            node = gen_model[reported if reported in gen_model.named_vars else raw_name]
            _record(reported, node)
    return template
