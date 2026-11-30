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
"""do() operator: interventional simulation via posterior propagation.

Cross-sectional do() uses PyMC-native graph surgery: ``pm.do()`` on
the generative model + ``pm.sample_posterior_predictive()`` for
kind="predictive", or ``pm.do()`` + ``compute_deterministics`` for
kind="mean".

Panel do() for models with temporal dependencies (adstock, lags) uses
a scan-compiled generative model — the same ``pm.do()`` mechanism
handles temporal propagation natively.
"""

from __future__ import annotations

import builtins
import warnings
from collections.abc import Collection, Hashable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

import graphviz
import narwhals.stable.v1 as nw
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import xarray as xr
from pytensor.graph.replace import graph_replace
from pytensor.graph.traversal import ancestors

from pathmc.compile import MuSpec, PredictorSlot, build_mu, build_mu_specs
from pathmc.graph import GraphInfo
from pathmc.introspect import GraphDescription, render_graph_description
from pathmc.parse import Spec
from pathmc.idata import DEFAULT_HDI_PROB
from pathmc.idata import hdi as compute_hdi
from pathmc.idata import hdi_label
from pathmc.idata import posterior
from pathmc.panel import PanelInfo
from pathmc.reprs import ReprSpec, ResultReprMixin
from pathmc.scaling import ScaleContext, ScalingFactors

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure

__all__ = ["DoResult", "EstimandResult"]


#: pm.Data flag on scan-compiled panel models. Mirrors
#: ``pathmc._model._OBSERVED_CARRY_FLAG``; kept as a separate literal here
#: (rather than importing from ``pathmc._model``) to avoid a circular import,
#: since ``_model.py`` imports this module.
_OBSERVED_CARRY_FLAG = "_use_observed_carry"
#: Set only while ``kind="mean"`` so a discrete scan predictor carries its
#: response-scale mean instead of a sampled integer. See ``compile.py``.
_MEAN_CARRY_FLAG = "_use_mean_carry"


@contextmanager
def _scan_do_intervention(
    model: pm.Model, updates: Mapping[str, np.ndarray]
) -> Iterator[None]:
    """Temporarily set the scan's per-var do()-intervention override Data.

    ``updates`` maps ``_do_intervene_{var}`` node names (see
    ``compile.py::_compile_scan_panel``) to the ``(n_times, n_units)``
    intervention array. Restores the previous value (all-NaN in the common
    case) on exit so a reused generative model is left clean for the next
    call. A no-op when ``updates`` is empty or the model predates this
    channel (cross-sectional / no endogenous intervention requested).
    """
    if not updates:
        yield
        return
    # ``pm.set_data`` runs values through ``convert_observed_data``, which
    # auto-converts NaN-containing arrays to a ``numpy.ma.MaskedArray`` (the
    # observed-data missing-value convention) -- exactly the wrong thing for
    # this NaN-as-sentinel channel, and unsupported by the numba backend
    # ``compute_deterministics``/``sample_posterior_predictive`` may pick.
    # Set the underlying shared variable directly instead.
    shared_vars = {name: model[name] for name in updates}
    previous = {name: var.get_value() for name, var in shared_vars.items()}
    for name, var in shared_vars.items():
        var.set_value(updates[name])
    try:
        yield
    finally:
        for name, var in shared_vars.items():
            var.set_value(previous[name])


@contextmanager
def _forced_generative_carry(model: pm.Model) -> Iterator[None]:
    """Force the observed-carry flag off for the duration of the block.

    ``do()`` must always forward-simulate using the model's own propagated
    values -- never conditioning on observed data, which is what
    ``predict(one_step_ahead=True)`` is for. Interventional queries that
    silently fell back to observed carries would mix "what actually
    happened" into "what would happen under this intervention".

    The flag defaults to 0 on a freshly compiled generative model and stays
    there in the common case (``fit()``/``predict()`` operate on a separate
    ``pm.observe()`` clone), but nothing previously *forced* it for ``do()``.
    That made correctness depend on an implicit invariant rather than an
    explicit one -- e.g. it silently breaks for models with no non-latent
    observed vars, where the generative and observation models are the same
    object. Forcing (and restoring) the flag here, exactly like
    ``pathmc._model._observed_carry`` does for ``predict()``, removes that
    dependency. A no-op on models without the flag (anything but a
    scan-compiled panel model with a lagged endogenous term).

    The cross-sectional call sites retain this guard defensively; current
    scan-compiled models are dispatched to ``run_do_panel_unified`` instead.
    """
    if _OBSERVED_CARRY_FLAG not in model.named_vars:
        yield
        return

    flag = model[_OBSERVED_CARRY_FLAG]
    previous = flag.get_value()
    flag.set_value(np.array(0, dtype="int8"))
    try:
        yield
    finally:
        flag.set_value(previous)


@contextmanager
def _forced_mean_carry(model: pm.Model) -> Iterator[None]:
    """Carry discrete scan predictors at their response-scale mean.

    ``kind="mean"`` is noise-free propagation. A Bernoulli, Poisson, or
    NegativeBinomial node used as a lag or contemporaneous predictor otherwise
    feeds a sampled integer into the next step. The flag is a no-op on models
    that do not have one (Gaussian scan panels, cross-sectional models).
    """
    if _MEAN_CARRY_FLAG not in model.named_vars:
        yield
        return

    flag = model[_MEAN_CARRY_FLAG]
    previous = flag.get_value()
    flag.set_value(np.array(1, dtype="int8"))
    try:
        yield
    finally:
        flag.set_value(previous)


# ---------------------------------------------------------------------------
# xarray storage helpers
# ---------------------------------------------------------------------------


def _stack_sample(da: xr.DataArray) -> np.ndarray:
    """Flatten ``("chain", "draw")`` (and unit) into a 1-D ``sample`` axis.

    Returns a ``(n_samples,)`` numpy array, preserving the historical public
    contract of ``draws()``. A ``unit`` dim (present for ``kind="predictive"``
    results) is flattened into the sample axis — matching the prior
    ``raw.flatten()`` behaviour. A ``time`` dim is averaged over first (the
    cross-sectional view of a panel var).
    """
    dims = list(da.dims)
    if "time" in dims:
        da = da.mean(dim="time")
    stack_dims = [d for d in ("chain", "draw", "unit") if d in da.dims]
    if not stack_dims:
        return np.asarray(da.values).ravel()
    stacked = da.stack(sample=stack_dims)
    return stacked.transpose("sample").values


def _stack_sample_time(da: xr.DataArray) -> np.ndarray:
    """Flatten ``("chain", "draw")`` within each time step.

    Returns a ``(n_times, n_samples)`` numpy array for a panel per-time var.
    Panel producers average over units before storage, so no ``unit`` dim is
    expected here.
    """
    extra = [d for d in da.dims if d not in ("chain", "draw", "time", "unit")]
    if extra:
        da = da.mean(dim=extra)
    stack_dims = [d for d in ("chain", "draw") if d in da.dims]
    if not stack_dims:
        return np.asarray(da.values)
    stacked = da.stack(sample=stack_dims)
    return stacked.transpose("time", "sample").values


def _obs_dims(da: xr.DataArray) -> list[str]:
    """Observation dims of a PyMC output: everything except chain / draw."""
    return [str(d) for d in da.dims if d not in ("chain", "draw")]


def _chain_draw_ones(post: xr.Dataset) -> xr.DataArray:
    """A ``(chain, draw)`` array of ones carrying the posterior's coords.

    Multiplying by a value yields a labelled constant aligned with the
    propagated draws, so interventions and exogenous fills slot into the
    output Dataset without any manual coordinate bookkeeping.
    """
    return xr.ones_like(post["chain"] * post["draw"], dtype=float)


def _to_business_units(
    var: str,
    da: xr.DataArray,
    data: nw.DataFrame | None,
    scaling_factors: ScalingFactors | None,
    scan_info: Any | None = None,
) -> xr.DataArray:
    """Map internal-scale draws for *var* to business units."""
    if scaling_factors is None:
        return da
    if data is None:
        raise ValueError(
            "scaling_factors requires data= so per-row divisors can be aligned."
        )
    return scaling_factors.to_business(
        da,
        kind="outcome",
        dims=ScaleContext(
            term=var,
            data=data,
            scan_info=scan_info,
            scalar="mean",
        ),
    )


def _unscale_do_dataset(
    ds: xr.Dataset,
    data: nw.DataFrame,
    scaling_factors: ScalingFactors | None,
) -> xr.Dataset:
    """Return *ds* with scaled endogenous variables in business units."""
    if scaling_factors is None:
        return ds
    return scaling_factors.to_business(
        ds,
        kind="outcome",
        dims=ScaleContext(data=data, scalar="mean"),
    )


def _spread_over_time(
    ones: xr.DataArray, value: float | np.ndarray, time_index: np.ndarray
) -> xr.DataArray:
    """Broadcast a scalar or per-time intervention to ``(time, chain, draw)``."""
    per_time = xr.DataArray(
        np.broadcast_to(value, len(time_index)),
        dims="time",
        coords={"time": np.asarray(time_index)},
    )
    return (ones * per_time).transpose("time", "chain", "draw")


def _overlay_held(
    path: xr.DataArray,
    ones: xr.DataArray,
    value: float | np.ndarray,
    time_index: np.ndarray,
) -> xr.DataArray:
    """Report a NaN-padded intervention: held values, the scan path elsewhere."""
    held = _spread_over_time(ones, value, time_index)
    return xr.where(held.isnull(), path, held).transpose("time", "chain", "draw")


def _panel_unit_mean(da: xr.DataArray, time_index: np.ndarray) -> xr.DataArray:
    """Average over units, returning labelled ``(time, chain, draw)`` draws.

    Scan-compiled panel outputs carry ``(time, unit)`` observation dims in
    that order; units are averaged within each draw, leaving per-time draws.
    """
    time_dim, *unit_dims = _obs_dims(da)
    if unit_dims:
        da = da.mean(unit_dims)
    if time_dim != "time":
        da = da.rename({time_dim: "time"})
    return da.transpose("time", "chain", "draw").assign_coords(
        time=np.asarray(time_index)
    )


def _static_panel_time_index(data: nw.DataFrame, time_col: str) -> np.ndarray:
    """Sorted unique time labels, matching scan compilation order."""
    return np.asarray(sorted(data[time_col].unique().to_list()))


def _align_static_panel_intervention(
    var: str,
    val: float | np.ndarray,
    row_times: np.ndarray,
    time_index: np.ndarray,
) -> float | np.ndarray:
    """Map a scalar or length-``n_times`` intervention onto frame rows.

    A length-``n_times`` vector is in time order, not row order. Each row
    receives the value for its own time label.
    """
    arr = np.asarray(val)
    if arr.ndim == 0:
        return float(arr)
    flat = np.asarray(arr, dtype=float).reshape(-1)
    n_times = len(time_index)
    if arr.ndim != 1 or flat.size != n_times:
        raise ValueError(
            f"Intervention array for '{var}' has length {flat.size}, expected "
            f"{n_times} (one per time step)."
        )
    aligned = np.full(len(row_times), np.nan, dtype=float)
    for value, label in zip(flat, time_index, strict=True):
        aligned[row_times == label] = value
    if np.isnan(aligned).any():
        raise ValueError(
            f"Intervention for '{var}' could not be aligned to every panel row."
        )
    return aligned


def _fold_rows_to_time(
    da: xr.DataArray,
    row_times: np.ndarray,
    time_index: np.ndarray,
) -> xr.DataArray:
    """Average row-ordered draws within each time label.

    Cross-sectional propagation stores one value per frame row on ``unit``.
    Panel ``simulate_over="time"`` reports the unit mean at each time, in
    time order, so a shuffled frame cannot be mistaken for the trajectory.
    """
    if "unit" not in da.dims:
        folded = da.expand_dims(time=np.asarray(time_index))
    else:
        pieces = []
        for label in time_index:
            rows = np.flatnonzero(row_times == label)
            pieces.append(da.isel(unit=rows).mean("unit"))
        folded = xr.concat(pieces, dim="time")
    return folded.transpose("time", "chain", "draw").assign_coords(
        time=np.asarray(time_index)
    )


def run_do_static_panel(
    gen_model: pm.Model,
    graph_info: GraphInfo,
    idata: xr.DataTree,
    data: nw.DataFrame,
    panel_info: PanelInfo,
    set: dict[str, float | np.ndarray] | None = None,
    kind: str = "mean",
    families: dict[str, str] | None = None,
    scaling_factors: ScalingFactors | None = None,
    categorical_vars: set[str] | None = None,
    observed_by_time: Mapping[str, np.ndarray] | None = None,
    random_seed: int | None = None,
) -> DoResult:
    """Time-aligned ``do`` for a panel model that was not scan-compiled.

    Models without ``lag()`` or ``adstock()`` still have a time axis. A
    length-``n_times`` intervention is applied to the matching time of every
    unit, then averaged within time. The result carries a ``time`` dim so
    :meth:`DoResult.by_time` works. It is not the row-order average from
    cross-sectional ``do``.
    """
    if set is None:
        set = {}
    time_col = panel_info.time
    row_times = np.asarray(data[time_col].to_numpy())
    time_index = _static_panel_time_index(data, time_col)
    aligned = {
        var: _align_static_panel_intervention(var, val, row_times, time_index)
        for var, val in set.items()
    }
    result = run_do_pymc(
        gen_model=gen_model,
        graph_info=graph_info,
        idata=idata,
        data=data,
        set=aligned,
        kind=kind,
        families=families,
        average_units=False,
        scaling_factors=scaling_factors,
        categorical_vars=categorical_vars,
        random_seed=random_seed,
    )
    folded = {
        name: _fold_rows_to_time(da, row_times, time_index)
        for name, da in result.dataset.data_vars.items()
    }
    return DoResult(ds=xr.Dataset(folded), observed_by_time=observed_by_time)


def _fill_missing_posterior_rvs(
    posterior_ds: xr.Dataset,
    do_model: pm.Model,
    n_obs: int,
) -> xr.Dataset:
    """Add zero-filled dummy RVs missing from the posterior Dataset."""
    missing = [rv.name for rv in do_model.free_RVs if rv.name not in posterior_ds]
    if not missing:
        return posterior_ds
    n_chains = posterior_ds.sizes["chain"]
    n_draws = posterior_ds.sizes["draw"]
    fill_vars: dict[str, xr.DataArray] = {}
    for name in missing:
        rv = do_model[name]
        var_shape = tuple(s for s in rv.type.shape if s is not None) or (n_obs,)
        dummy = np.zeros((n_chains, n_draws, *var_shape), dtype=rv.dtype)
        dims = ["chain", "draw"] + [f"{name}_dim_{i}" for i in range(len(var_shape))]
        fill_vars[name] = xr.DataArray(dummy, dims=dims)
    return posterior_ds.assign(fill_vars)


def _predictive_source(
    ppc: Any,
    extra_det: xr.Dataset | None,
    var: str,
) -> xr.DataArray | None:
    """Return labelled predictive draws for *var*, if present."""
    if var in ppc.posterior_predictive:
        return ppc.posterior_predictive[var]
    if f"mu_{var}" in ppc.posterior_predictive:
        return ppc.posterior_predictive[f"mu_{var}"]
    if extra_det is not None and f"mu_{var}" in extra_det:
        return extra_det[f"mu_{var}"]
    return None


def _sample_count(da: xr.DataArray) -> int:
    """Posterior sample count matching :func:`_stack_sample` flattening."""
    if "time" in da.dims:
        da = da.mean(dim="time")
    n = da.sizes["chain"] * da.sizes["draw"]
    if "unit" in da.dims:
        n *= da.sizes["unit"]
    return n


def _has_by_time(ds: xr.Dataset) -> bool:
    """True when any variable carries a ``time`` dim."""
    return any("time" in ds[v].dims for v in ds.data_vars)


class _DrawStorageMixin:
    """Shared labelled xarray storage for draw-backed result types."""

    _ds: xr.Dataset

    @property
    def dataset(self) -> xr.Dataset:
        """Labeled draws as an :class:`xarray.Dataset`.

        Variables use dims ``("chain", "draw")`` for cross-sectional results,
        plus ``"unit"`` for ``kind="predictive"`` and ``"time"`` for panel
        per-time results. For a flat ``(n_samples,)`` numpy view, use
        :meth:`draws` instead.
        """
        return self._ds

    def _draw(self, var: str) -> np.ndarray:
        """Flat ``(n_samples,)`` draws for one variable."""
        return _stack_sample(self._ds[var])

    def _draw_by_time(self, var: str) -> np.ndarray:
        """Per-time ``(n_times, n_samples)`` draws for one panel variable."""
        return _stack_sample_time(self._ds[var])

    @property
    def _time_index(self) -> np.ndarray | None:
        """Time coord of the internal Dataset, or None."""
        if "time" in self._ds.coords:
            return np.asarray(self._ds["time"].values)
        return None

    @property
    def time_index(self) -> np.ndarray | None:
        """Time labels for the first axis of :meth:`by_time` results."""
        return self._time_index

    def _by_time_draws(self, var: str) -> np.ndarray:
        """Per-time draws, raising when no ``time`` dim is stored."""
        if not _has_by_time(self._ds):
            raise ValueError(
                "Per-time data not available. "
                "Use do(simulate_over='time') to get per-time results."
            )
        return self._draw_by_time(var)


def plot_panel_trajectory(
    var: str,
    draws: np.ndarray,
    time_coords: np.ndarray,
    *,
    overlay: np.ndarray | None = None,
    ax: matplotlib.axes.Axes | None = None,
    prob: float = DEFAULT_HDI_PROB,
) -> matplotlib.figure.Figure:
    """Draw a per-time mean and HDI band.

    Callers validate that *draws* is ``(n_times, n_samples)`` and that
    *time_coords* matches that length. This is the shared drawer for
    :class:`DoResult` and policy results; it does not construct either type.
    """
    import matplotlib.pyplot as plt

    n_times = draws.shape[0]
    means = np.mean(draws, axis=1)
    hdi_band = compute_hdi(draws, prob=prob)
    if hdi_band.ndim == 1 and hdi_band.shape[0] == 2:
        lo = np.full(n_times, float(hdi_band[0]))
        hi = np.full(n_times, float(hdi_band[1]))
    else:
        lo = hdi_band[:, 0]
        hi = hdi_band[:, 1]
    if overlay is not None and overlay.shape[0] != n_times:
        raise ValueError(
            f"observed must have length {n_times} (one per time step), "
            f"got {overlay.shape[0]}."
        )
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = cast("matplotlib.figure.Figure", ax.get_figure())
    x = np.arange(n_times)
    ax.fill_between(x, lo, hi, alpha=0.3, label=hdi_label(prob))
    ax.plot(x, means, color="C0", label="Counterfactual")
    if overlay is not None:
        ax.plot(x, overlay, color="C1", linestyle="--", label="Observed")
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in time_coords], rotation=45, ha="right")
    ax.set_xlabel("time")
    ax.set_ylabel(var)
    ax.legend(loc="best")
    ax.set_title(var)
    fig.tight_layout()
    return fig


class DoResult(_DrawStorageMixin, ResultReprMixin):
    """Container for propagated posterior draws under an intervention.

    Supports ``.mean(var)``, ``.hdi(var)``, and contrast arithmetic
    via subtraction (``scenario - baseline``).

    For panel ``do(simulate_over="time")``, the result also stores
    per-time-step draws accessible via :meth:`by_time`.

    Internal storage is an :class:`xarray.Dataset` exposed as :attr:`dataset`
    with named dims ``("chain", "draw")`` for cross-sectional draws and an
    additional ``"time"`` dim for panel per-time draws. Public accessors such
    as :meth:`draws` flatten ``chain``/``draw`` (and ``unit`` when present)
    into a 1-D numpy sample vector.

    Parameters
    ----------
    ds : xr.Dataset
        Labelled posterior draws with dims ``("chain", "draw")`` and,
        optionally, ``"unit"`` or ``"time"``.
    scenario : str
        Result origin. Internal metadata prevents contrasts between
        population-level and unit-level counterfactual simulations.
    evidence : Mapping[str, float] | None
        Individual evidence associated with a counterfactual result.
    observed_by_time : Mapping[str, np.ndarray] | None
        Unit-mean observed series per variable, aligned to :attr:`time_index`.
    graph_description : GraphDescription | None
        Detached structural graph snapshot attached by ``model.do()``.
    contrast : bool
        Whether this result is arithmetic between two scenarios.
    """

    def __init__(
        self,
        *,
        ds: xr.Dataset,
        scenario: str = "do",
        evidence: Mapping[str, float] | None = None,
        observed_by_time: Mapping[str, np.ndarray] | None = None,
        graph_description: GraphDescription | None = None,
        contrast: bool = False,
    ) -> None:
        self._ds = ds
        self._scenario = scenario
        self._evidence = dict(evidence) if evidence is not None else None
        self._observed_by_time = (
            {k: np.asarray(v, dtype=float) for k, v in observed_by_time.items()}
            if observed_by_time is not None
            else {}
        )
        self._graph_description = graph_description
        self._contrast = contrast

    @property
    def dataset(self) -> xr.Dataset:
        """Labeled posterior draws as an :class:`xarray.Dataset`.

        Cross-sectional results use dims ``("chain", "draw")``; panel
        ``do(simulate_over="time")`` results add ``"time"``. For a flat
        ``(n_samples,)`` numpy view, use :meth:`draws`.
        """
        return self._ds

    def graph(self) -> graphviz.Digraph:
        """Render the structural DAG after a supported hard intervention.

        Returns a fresh Graphviz object for notebook and Quarto display.
        Partial schedules, temporal and residual-covariance models, and
        contrasts have no graph representation in this initial API.
        """
        if self._contrast:
            raise ValueError(
                "A DoResult contrast is not one intervention scenario. "
                "Call graph() on each constituent scenario instead."
            )
        if self._scenario == "counterfactual":
            raise ValueError(
                "DoResult.graph() does not support counterfactual results. "
                "Use model.graph() to inspect the original structure."
            )
        if self._graph_description is None:
            raise ValueError(
                "DoResult.graph() has no graph metadata. Create the result "
                "with model.do(set=...) to inspect an intervention graph."
            )
        return render_graph_description(self._graph_description)

    def draws(self, var: str) -> np.ndarray:
        """Return raw posterior draws for *var* under this intervention.

        Parameters
        ----------
        var : str
            Variable name.

        Returns
        -------
        np.ndarray
            1-D array of posterior draws, shape ``(n_samples,)``.
        """
        return self._draw(var)

    def mean(self, var: str) -> float:
        """Return the posterior mean of *var* under this intervention."""
        return float(np.mean(self._draw(var)))

    def hdi(self, var: str, prob: float = DEFAULT_HDI_PROB) -> np.ndarray:
        """Return the highest-density interval for *var*.

        Parameters
        ----------
        var : str
            Variable name.
        prob : float
            Probability mass of the interval (default 0.94).

        Returns
        -------
        np.ndarray
            Array of ``[lower, upper]``.
        """
        return compute_hdi(self._draw(var), prob=prob)

    def by_time(self, var: str) -> np.ndarray:
        """Return per-time-step posterior draws, shape ``(n_times, n_samples)``.

        Only available for panel ``do(simulate_over="time")`` results.
        The time axis corresponds to :attr:`time_index`.

        Parameters
        ----------
        var : str
            Variable name.

        Returns
        -------
        np.ndarray
            Shape ``(n_times, n_samples)``.

        Raises
        ------
        ValueError
            If per-time data is not available (cross-sectional do).
        """
        return self._by_time_draws(var)

    def plot(
        self,
        var: str,
        *,
        vs: str | None = None,
        observed: np.ndarray | None = None,
        ax: matplotlib.axes.Axes | None = None,
        prob: float = DEFAULT_HDI_PROB,
    ) -> matplotlib.figure.Figure:
        """Plot a per-time trajectory with an HDI band.

        For panel ``do(simulate_over="time")`` results, draws the posterior
        mean over :attr:`time_index` with a shaded HDI band. Optionally overlays
        an observed series when ``vs="observed"`` or ``observed=`` is passed.

        Parameters
        ----------
        var : str
            Variable to plot.
        vs : str | None
            When ``"observed"``, overlay the unit-mean observed series attached
            at construction or supplied via ``observed=``.
        observed : np.ndarray | None
            Optional length-``n_times`` observed series; overrides attached
            metadata for the overlay.
        ax : matplotlib.axes.Axes | None
            Axes to plot on. Creates a new figure if ``None``.
        prob : float
            Probability mass of the HDI band (default 0.94).

        Returns
        -------
        matplotlib.figure.Figure
            The figure containing the trajectory plot.

        Raises
        ------
        KeyError
            If *var* is not stored on this result.
        ValueError
            If per-time data is unavailable (cross-sectional result), if
            ``vs="observed"`` is requested without a series, or if
            ``observed`` has the wrong length.
        """

        if var not in self._ds.data_vars:
            available = sorted(str(v) for v in self._ds.data_vars)
            raise KeyError(
                f"Unknown variable '{var}'. Available variables: {available}"
            )
        no_time_data = (
            not _has_by_time(self._ds)
            or "time" not in self._ds[var].dims
            or self._time_index is None
        )
        if no_time_data:
            raise ValueError(
                "DoResult.plot() requires per-time panel data. "
                "Use do(simulate_over='time') for trajectory plots, or "
                "DoResult.plot_dist() for cross-sectional marginal posteriors."
            )

        time_coords = self._time_index
        assert time_coords is not None

        draws = self._by_time_draws(var)
        n_times = draws.shape[0]
        overlay: np.ndarray | None = None
        if observed is not None:
            overlay = np.asarray(observed, dtype=float)
        elif vs == "observed":
            overlay = self._observed_by_time.get(var)
            if overlay is None:
                raise ValueError(
                    f"No observed series available for '{var}'. Pass observed= "
                    f"with a length-{n_times} array of unit-mean values."
                )
        elif vs is not None:
            raise ValueError(
                f"Unknown vs='{vs}'. Supported values: 'observed' or omit vs."
            )
        return plot_panel_trajectory(
            var,
            draws,
            time_coords,
            overlay=overlay,
            ax=ax,
            prob=prob,
        )

    def __sub__(self, other: DoResult) -> DoResult:
        """Element-wise contrast between two DoResults."""
        if not isinstance(other, DoResult):
            return NotImplemented
        if self._scenario != other._scenario:
            raise ValueError(
                "Cannot contrast a counterfactual result with a do() result. "
                "Compare two do() scenarios or two counterfactual scenarios instead."
            )
        if self._scenario == "counterfactual" and self._evidence != other._evidence:
            raise ValueError(
                "Counterfactual contrasts require identical evidence for the "
                "same individual."
            )
        common = [str(v) for v in self._ds.data_vars if v in other._ds.data_vars]
        return DoResult(
            ds=self._ds[common] - other._ds[common],
            scenario=self._scenario,
            evidence=self._evidence,
            contrast=True,
        )

    def _repr_compact(self) -> str:
        if not self._ds.data_vars:
            return "DoResult(empty)"
        vars_list = [str(v) for v in self._ds.data_vars]
        n_samples = _sample_count(self._ds[vars_list[0]])
        n_vars = len(vars_list)
        return f"DoResult({n_samples} draws, {n_vars} variables)"

    def _repr_spec(self) -> ReprSpec:
        if not self._ds.data_vars:
            return ReprSpec(title="DoResult (empty)", rows=[])
        vars_list = [str(v) for v in self._ds.data_vars]
        n_samples = _sample_count(self._ds[vars_list[0]])
        n_vars = len(vars_list)
        rows = []
        for var in vars_list:
            draws = self._draw(var)
            mean = float(np.mean(draws))
            lo, hi = compute_hdi(draws)
            rows.append([var, f"{mean:.2f}", f"[{lo:.2f}, {hi:.2f}]"])
        return ReprSpec(
            title=f"DoResult — {n_samples} draws, {n_vars} variables",
            rows=rows,
            columns=["variable", "mean", hdi_label()],
            footer="Methods: .draws() .mean() .hdi() .by_time() .plot() .dataset",
        )


class EstimandResult(_DrawStorageMixin, ResultReprMixin):
    """Posterior draws for a causal estimand (ATE, CATE, ATT, ATU).

    Unlike :class:`DoResult`, which describes the whole system under an
    intervention, an :class:`EstimandResult` knows which outcome was asked
    about, so its accessors default to that variable and no longer require
    the outcome to be re-specified.

    The same per-variable draws are retained, so ``mean(other_var)`` still
    works for any variable in the contrast.

    Internal storage mirrors :class:`DoResult`: an :class:`xarray.Dataset`
    exposed as :attr:`dataset` with dims ``("chain", "draw")`` (and
    ``"time"`` for panel estimands).

    Parameters
    ----------
    ds : xr.Dataset
        Labelled contrast draws.
    outcome : str
        The outcome variable; the default target of all accessors.
    treatment : str
        The treatment variable that was intervened on.
    estimand : str
        Estimand label, e.g. ``"ATE"``, ``"CATE"``, ``"ATT"``, ``"ATU"``.
    estimator : str
        Estimator label, e.g. ``"structural"`` or ``"regression_adjustment"``.
    causal : bool
        Whether the estimand is causal.
    interventional : bool
        Whether the estimand is interventional.
    identifiable : bool | None
        Whether the effect was identifiable; ``None`` when unknown.
    """

    def __init__(
        self,
        *,
        ds: xr.Dataset,
        outcome: str,
        treatment: str,
        estimand: str,
        estimator: str = "structural",
        causal: bool = True,
        interventional: bool = True,
        identifiable: bool | None = None,
    ) -> None:
        self._ds = ds
        self._default_var = outcome
        self._treatment = treatment
        self._estimand = estimand
        self._estimator = estimator
        self._causal = causal
        self._interventional = interventional
        self._identifiable = identifiable
        self._ds.attrs.update({
            "estimator": estimator,
            "causal": causal,
            "interventional": interventional,
            "identifiable": identifiable,
        })

    @classmethod
    def from_contrast(
        cls,
        contrast: DoResult,
        outcome: str,
        treatment: str,
        estimand: str,
        estimator: str = "structural",
        causal: bool = True,
        interventional: bool = True,
        identifiable: bool | None = None,
    ) -> EstimandResult:
        """Wrap a :class:`DoResult` contrast as a focused estimand result."""
        return cls(
            ds=contrast.dataset,
            outcome=outcome,
            treatment=treatment,
            estimand=estimand,
            estimator=estimator,
            causal=causal,
            interventional=interventional,
            identifiable=identifiable,
        )

    @property
    def outcome(self) -> str:
        """The outcome variable this estimand targets."""
        return self._default_var

    @property
    def treatment(self) -> str:
        """The treatment variable that was intervened on."""
        return self._treatment

    @property
    def estimator(self) -> str:
        """Estimator label (e.g. ``"structural"``, ``"regression_adjustment"``)."""
        return self._estimator

    @property
    def causal(self) -> bool:
        """Whether this estimand is causal."""
        return self._causal

    @property
    def interventional(self) -> bool:
        """Whether graph surgery / ``do()`` was used."""
        return self._interventional

    @property
    def identifiable(self) -> bool | None:
        """Whether the effect was identifiable; ``None`` when unknown."""
        return self._identifiable

    @property
    def dataset(self) -> xr.Dataset:
        """Labeled contrast draws as an :class:`xarray.Dataset`.

        Dims are ``("chain", "draw")``, plus ``"time"`` for panel estimands.
        For a flat ``(n_samples,)`` numpy view, use :meth:`draws`.
        """
        return self._ds

    def _resolve(self, var: str | None) -> str:
        key = self._default_var if var is None else var
        available = [str(v) for v in self._ds.data_vars]
        if key not in available:
            raise KeyError(
                f"Unknown variable '{key}'. Available variables: {sorted(available)}"
            )
        return key

    def draws(self, var: str | None = None) -> np.ndarray:
        """Return raw contrast draws, defaulting to the outcome variable.

        Parameters
        ----------
        var : str | None
            Variable name. Defaults to the outcome.

        Returns
        -------
        np.ndarray
            1-D array of posterior draws, shape ``(n_samples,)``.
        """
        return self._draw(self._resolve(var))

    def mean(self, var: str | None = None) -> float:
        """Return the posterior mean, defaulting to the outcome variable."""
        return float(np.mean(self._draw(self._resolve(var))))

    def hdi(self, var: str | None = None, prob: float = DEFAULT_HDI_PROB) -> np.ndarray:
        """Return the highest-density interval, defaulting to the outcome.

        Parameters
        ----------
        var : str | None
            Variable name. Defaults to the outcome.
        prob : float
            Probability mass of the interval (default 0.94).

        Returns
        -------
        np.ndarray
            Array of ``[lower, upper]``.
        """
        return compute_hdi(self._draw(self._resolve(var)), prob=prob)

    def prob(self, expr: str, var: str | None = None) -> float:
        """Return the posterior probability that the estimand satisfies *expr*.

        *expr* is a comparison applied to the (outcome) estimand draws, e.g.
        ``"> 0"`` returns ``P(estimand > 0)``.

        Parameters
        ----------
        expr : str
            A comparison such as ``"> 0"``, ``">= 1"``, or ``"< -0.5"``.
        var : str | None
            Variable name. Defaults to the outcome.

        Returns
        -------
        float
            Fraction of draws satisfying *expr*.
        """
        draws = self._draw(self._resolve(var))
        namespace: dict[str, Any] = {"x": draws, "np": np, "__builtins__": {}}
        try:
            mask = eval(f"x {expr}", namespace)  # noqa: S307
        except (SyntaxError, NameError) as err:
            raise ValueError(
                f"Could not parse prob() expression '{expr}'. "
                f"Pass a comparison applied to the estimand, e.g. '> 0'."
            ) from err
        return float(np.mean(mask))

    def summary(self, prob: float = DEFAULT_HDI_PROB) -> pd.DataFrame:
        """Return a one-row tidy summary of the estimand.

        Columns: ``outcome``, ``treatment``, ``mean``, ``sd``, ``hdi_3%``,
        ``hdi_97%``, ``p(>0)``. The index holds the estimand label.

        Parameters
        ----------
        prob : float
            Probability mass of the reported HDI (default 0.94).

        Returns
        -------
        pd.DataFrame
            Single-row summary indexed by the estimand label.
        """
        draws = self._draw(self._default_var)
        lo, hi = compute_hdi(draws, prob=prob)
        lower_pct = (1.0 - prob) / 2.0 * 100.0
        upper_pct = (1.0 + prob) / 2.0 * 100.0
        row = {
            "outcome": self._default_var,
            "treatment": self._treatment,
            "mean": float(np.mean(draws)),
            "sd": float(np.std(draws)),
            f"hdi_{lower_pct:.0f}%": float(lo),
            f"hdi_{upper_pct:.0f}%": float(hi),
            "p(>0)": float(np.mean(draws > 0)),
        }
        return pd.DataFrame([row], index=pd.Index([self._estimand], name="estimand"))

    def by_time(self, var: str | None = None) -> np.ndarray:
        """Return per-time-step contrast draws, shape ``(n_times, n_samples)``.

        Only available for panel ``simulate_over="time"`` estimands.

        Parameters
        ----------
        var : str | None
            Variable name. Defaults to the outcome.

        Returns
        -------
        np.ndarray
            Shape ``(n_times, n_samples)``.

        Raises
        ------
        ValueError
            If per-time data is not available (cross-sectional estimand).
        """
        return self._by_time_draws(self._resolve(var))

    def __float__(self) -> float:
        """Posterior mean of the estimand (outcome variable)."""
        return self.mean()

    def __sub__(self, other: EstimandResult) -> EstimandResult:
        """Element-wise contrast between two estimands, preserving the outcome."""
        common = [str(v) for v in self._ds.data_vars if v in other._ds.data_vars]
        return EstimandResult(
            ds=self._ds[common] - other._ds[common],
            outcome=self._default_var,
            treatment=self._treatment,
            estimand=self._estimand,
            estimator=self._estimator,
            causal=self._causal,
            interventional=self._interventional,
            identifiable=self._identifiable,
        )

    def _repr_compact(self) -> str:
        draws = self._draw(self._default_var)
        mean = float(np.mean(draws))
        lo, hi = compute_hdi(draws)
        label = hdi_label()
        return (
            f"{self._estimand}: {self._treatment}→{self._default_var}  "
            f"mean={mean:.2f}  {label}=[{lo:.2f}, {hi:.2f}]"
        )

    def _repr_spec(self) -> ReprSpec:
        draws = self._draw(self._default_var)
        mean = float(np.mean(draws))
        lo, hi = compute_hdi(draws)
        p_gt_0 = float(np.mean(draws > 0))
        n_samples = _sample_count(self._ds[self._default_var])
        label = hdi_label()
        return ReprSpec(
            title=f"{self._estimand} of {self._treatment} on {self._default_var}",
            rows=[
                ["Mean", f"{mean:.2f}"],
                [label, f"[{lo:.2f}, {hi:.2f}]"],
                ["P(> 0)", f"{p_gt_0:.2f}"],
                ["Draws", str(n_samples)],
            ],
            footer="Methods: .hdi() .prob() .summary() .draws() .by_time() .dataset",
        )


def _apply_inverse_link(mu_vals: Any, family: str) -> Any:
    """Map linear-predictor values back to the response scale.

    Accepts either an :class:`xarray.DataArray` (the ``kind="mean"`` draw
    pipeline) or a PyTensor expression (graph rewriting); ``exp`` / ``expit``
    dispatch on the input type so both stay symbolic-or-labelled end to end.
    """
    exp = np.exp if isinstance(mu_vals, xr.DataArray) else pt.exp
    if family == "bernoulli":
        return 1.0 / (1.0 + exp(-mu_vals))
    if family in ("poisson", "negbinomial"):
        return exp(mu_vals)
    return mu_vals


def _replace_graph(expr: Any, replacements: dict[Any, Any]) -> Any:
    """Clone *expr* with only the replacements that appear in its graph.

    One ``graph_replace`` call is required. Replacing keys one at a time
    clones the graph, so a later key is no longer the node in the clone
    and a downstream mediator is left as a free random variable.
    """
    if not replacements:
        return expr
    present = set(ancestors([expr]))
    relevant = {var: repl for var, repl in replacements.items() if var in present}
    if not relevant:
        return expr
    return graph_replace(expr, replace=relevant, strict=False)


def _float_descendants_of(source_var: Any, exprs: list[Any]) -> list[Any]:
    """Find float graph nodes that directly cast or transform *source_var*."""
    descendants: list[Any] = []
    seen: set[Any] = set()
    for expr in exprs:
        for node_var in ancestors([expr]):
            owner = getattr(node_var, "owner", None)
            dtype = getattr(node_var, "dtype", "")
            if (
                owner is not None
                and source_var in owner.inputs
                and str(dtype).startswith("float")
                and node_var not in seen
            ):
                descendants.append(node_var)
                seen.add(node_var)
    return descendants


def _slot_column_value(
    slot: PredictorSlot,
    values: Mapping[str, float | np.ndarray],
) -> float | np.ndarray:
    """Evaluate one design-matrix column from a value mapping."""
    if slot.kind == "intercept":
        return 1.0
    if slot.kind == "interaction":
        assert slot.interaction_parts is not None
        product = np.asarray(1.0, dtype=float)
        for part in slot.interaction_parts:
            if "(" in part:
                raise NotImplementedError(
                    "counterfactual() does not yet support transformed or lagged "
                    f"interaction terms ('{slot.name}')."
                )
            val = values[part]
            product = product * np.asarray(val, dtype=float)
        if product.ndim == 0:
            return float(product)
        return product
    if slot.kind in ("lag", "transform"):
        raise NotImplementedError(
            f"counterfactual() does not yet support {slot.kind} terms "
            f"('{slot.name}'). Use a cross-sectional model without transforms "
            f"or lags."
        )
    if slot.kind == "plain":
        val = values[slot.name]
        if isinstance(val, np.ndarray):
            return val.astype(float)
        return float(val)
    raise NotImplementedError(
        f"counterfactual() does not support predictor kind '{slot.kind}'. "
        "Use a model with supported linear predictor terms."
    )


def _categorical_contribution(
    slot: PredictorSlot,
    lhs: str,
    post: xr.Dataset,
    values: Mapping[str, Any],
) -> np.ndarray:
    """Posterior draws of one categorical term's contribution for one unit."""
    from pathmc.categorical import contrast_indices, encode_categorical

    assert slot.categorical is not None
    dim = f"{lhs}_{slot.name}_levels"
    beta = (
        post[f"beta_{lhs}_{slot.name}"]
        .transpose(dim, "chain", "draw")
        .values.reshape(post.sizes[dim], -1)
    )
    row = encode_categorical(slot.categorical, [values[slot.name]], variable=slot.name)
    return (row @ beta[contrast_indices(slot.categorical)])[0]


def _linear_predictor_draws(
    mu_spec: MuSpec,
    idata: xr.DataTree,
    values: Mapping[str, Any],
) -> np.ndarray:
    """Posterior draws of the linear predictor for one equation."""
    post = posterior(idata)
    n_draws = post.sizes["chain"] * post.sizes["draw"]
    beta: np.ndarray | None = None
    if any(slot.coeff_type == "free" for slot in mu_spec.slots):
        coord_name = f"{mu_spec.lhs}_predictors"
        beta = (
            post[f"beta_{mu_spec.lhs}"]
            .transpose(coord_name, "chain", "draw")
            .values.reshape(-1, n_draws)
        )

    def resolve(slot: PredictorSlot) -> Any:
        if slot.kind == "categorical":
            return _categorical_contribution(slot, mu_spec.lhs, post, values)
        return _slot_column_value(slot, values)

    return np.asarray(build_mu(mu_spec, resolve, beta, np.zeros(n_draws, dtype=float)))


def _validate_counterfactual_values(
    values: Mapping[str, Any],
    name: str,
    categorical_levels: Mapping[str, tuple[Any, ...]],
) -> dict[str, Any]:
    """Return validated scalar counterfactual inputs with descriptive errors.

    Numeric variables must be finite scalars; a categorical variable must be
    one of its fitted level labels.
    """
    result: dict[str, Any] = {}
    for var, value in values.items():
        if not isinstance(var, str):
            raise ValueError(f"{name} keys must be variable names, not {var!r}.")
        array = np.asarray(value)
        if var in categorical_levels:
            levels = categorical_levels[var]
            if array.ndim != 0 or value not in levels:
                raise ValueError(
                    f"{name} value for categorical '{var}' must be one fitted "
                    f"level label, not {value!r}. Fitted levels are "
                    f"{list(levels)!r}."
                )
            result[var] = value
            continue
        if array.ndim != 0 or isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"{name} value for '{var}' must be one finite scalar, not {value!r}."
            )
        try:
            numeric = float(array)
        except (TypeError, ValueError):
            raise ValueError(
                f"{name} value for '{var}' must be a number, not {value!r}. "
                "Labels are accepted only for categorical predictors."
            ) from None
        if not np.isfinite(numeric):
            raise ValueError(f"{name} value for '{var}' must be finite, not {value!r}.")
        result[var] = numeric
    return result


def run_counterfactual(
    spec: Spec,
    graph_info: GraphInfo,
    idata: xr.DataTree,
    evidence: dict[str, Any],
    do: dict[str, Any],
    families: dict[str, str] | None = None,
    allow_partial_evidence: bool = False,
) -> DoResult:
    """Three-step counterfactual using posterior draws.

    Implements Pearl's abduction → action → prediction procedure for
    linear Gaussian structural models. Categorical predictors are exogenous
    labels, not structural nodes: they are partitioned into a label map
    once, validated against fitted levels, and supplied to the linear
    predictor as constants. They have no structural noise to abduct and
    are not reported in the result.
    """
    from pathmc.categorical import categorical_terms

    if families is None:
        families = {}
    label_levels = {call.variable: call.levels for _, call in categorical_terms(spec)}
    structural = [
        var for var in graph_info.topological_order if var not in label_levels
    ]
    evidence = _validate_counterfactual_values(evidence, "evidence", label_levels)
    do = _validate_counterfactual_values(do, "do", label_levels)
    if not do:
        raise ValueError(
            "do must contain at least one intervention. "
            "Pass do={'var': value} for the counterfactual scenario."
        )

    model_vars = set(graph_info.topological_order)
    unknown_evidence = set(evidence) - model_vars
    if unknown_evidence:
        sorted_unknown = ", ".join(f"'{v}'" for v in sorted(unknown_evidence))
        raise ValueError(
            f"Unknown variable(s) in evidence: {sorted_unknown}. "
            f"Available variables: {sorted(model_vars)}."
        )
    unknown_do = set(do) - model_vars
    if unknown_do:
        sorted_unknown = ", ".join(f"'{v}'" for v in sorted(unknown_do))
        raise ValueError(
            f"Unknown variable(s) in do: {sorted_unknown}. "
            f"Available variables: {sorted(model_vars)}."
        )

    non_gaussian = sorted(
        var
        for var in graph_info.endogenous
        if families.get(var, "gaussian") not in ("gaussian", "")
    )
    if non_gaussian:
        vars_str = ", ".join(f"'{v}'" for v in non_gaussian)
        raise ValueError(
            f"counterfactual() currently supports Gaussian models only; "
            f"{vars_str} use non-Gaussian families. Algebraic abduction is "
            f"not yet available for those distributions."
        )

    mu_specs = build_mu_specs(spec)
    unsupported_slots = {
        slot.kind
        for mu_spec in mu_specs.values()
        for slot in mu_spec.slots
        if slot.kind in ("lag", "transform")
    }
    if unsupported_slots:
        kinds = ", ".join(sorted(unsupported_slots))
        raise NotImplementedError(
            f"counterfactual() does not yet support {kinds} predictor terms. "
            "Use a cross-sectional model without transforms or lags."
        )

    missing_evidence = model_vars - set(evidence)
    if missing_evidence and not allow_partial_evidence:
        missing_str = ", ".join(f"'{v}'" for v in sorted(missing_evidence))
        raise ValueError(
            f"evidence must include every model variable; missing {missing_str}. "
            "Pass allow_partial_evidence=True to use population means (U = 0) "
            "for missing variables."
        )
    missing_labels = sorted(missing_evidence & set(label_levels))
    if missing_labels:
        missing_str = ", ".join(f"'{v}'" for v in missing_labels)
        raise ValueError(
            f"evidence must include a level label for categorical predictor(s) "
            f"{missing_str}: a label has no population mean to fall back on, "
            "so allow_partial_evidence=True cannot fill it in."
        )
    if missing_evidence:
        missing_str = ", ".join(f"'{v}'" for v in sorted(missing_evidence))
        warnings.warn(
            f"evidence does not include {missing_str}. Missing variables are "
            "treated as population means (U = 0), mixing individual and "
            "population information for every counterfactual outcome.",
            UserWarning,
            stacklevel=3,
        )

    post = posterior(idata)
    n_chains = post.sizes["chain"]
    n_draws_per_chain = post.sizes["draw"]
    n_draws = n_chains * n_draws_per_chain

    # Labels are constants. Structural nodes are the only ones with noise,
    # so abduction, prediction, and the reported dataset walk that list once.
    factual_labels = {var: evidence[var] for var in label_levels if var in evidence}
    action_labels = {
        var: do[var] if var in do else factual_labels[var]
        for var in label_levels
        if var in do or var in factual_labels
    }
    factual_structural = {
        var: evidence[var] if var in evidence else 0.0 for var in structural
    }
    abduction_values = {**factual_labels, **factual_structural}

    u_values: dict[str, np.ndarray] = {}
    for var in structural:
        if var in graph_info.exogenous:
            u_values[var] = np.full(n_draws, factual_structural[var])
            continue
        if var not in evidence:
            u_values[var] = np.zeros(n_draws)
            continue
        if var not in mu_specs:
            u_values[var] = np.zeros(n_draws)
            continue
        lp = _linear_predictor_draws(mu_specs[var], idata, abduction_values)
        u_values[var] = evidence[var] - lp

    predicted: dict[str, Any] = {}
    for var in structural:
        if var in do:
            predicted[var] = np.full(n_draws, do[var])
            continue
        if var in graph_info.exogenous:
            predicted[var] = np.full(n_draws, factual_structural[var])
            continue
        pred_inputs = {**action_labels, **predicted}
        lp = _linear_predictor_draws(mu_specs[var], idata, pred_inputs)
        predicted[var] = lp + u_values[var]

    data_vars: dict[str, xr.DataArray] = {}
    ones = _chain_draw_ones(post)
    for var in structural:
        arr = predicted.get(var, u_values.get(var, np.zeros(n_draws)))
        arr_2d = np.asarray(arr, dtype=float).reshape(n_chains, n_draws_per_chain)
        data_vars[var] = xr.DataArray(
            arr_2d, dims=("chain", "draw"), coords=ones.coords
        )

    return DoResult(
        ds=xr.Dataset(data_vars),
        scenario="counterfactual",
        evidence=evidence,
    )


def _exogenous_fill(values: np.ndarray) -> float:
    """Mean used to fill an exogenous variable for empirical integration.

    Skips NaN/null entries (matching the historical pandas ``skipna=True``
    behavior) and maps an all-missing column to ``nan`` without emitting the
    ``RuntimeWarning`` that ``np.nanmean`` raises on an empty/all-NaN slice.
    Both the full-column and subgroup-slice paths share this policy so they
    cannot diverge on missing-value handling.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _intervention_array(val: float | np.ndarray, n: int) -> np.ndarray:
    """Broadcast a scalar or length-*n* vector to per-row intervention values."""
    arr = np.asarray(val)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    flat = arr.reshape(-1)
    if flat.shape[0] == n:
        return flat.astype(float, copy=False)
    if flat.shape[0] == 1:
        return np.full(n, float(flat[0]))
    raise ValueError(
        f"Intervention value must be a scalar or a 1-D array of length "
        f"{n}, got shape {arr.shape}."
    )


def _scale_cross_section_intervention(
    var: str,
    arr: np.ndarray,
    data: nw.DataFrame,
    scaling_factors: ScalingFactors | None,
) -> np.ndarray:
    """Divide a length-n intervention by the column's per-row scale factors."""
    if scaling_factors is None:
        return arr
    return np.asarray(
        scaling_factors.to_internal(
            arr,
            kind="regressor",
            dims=ScaleContext(term=var, data=data),
        )
    )


def _scale_scan_intervention(
    var: str,
    mat: np.ndarray,
    data: nw.DataFrame,
    scan_info: Any,
    scaling_factors: ScalingFactors | None,
) -> np.ndarray:
    """Divide a ``(n_times, n_units)`` intervention by scan-aligned factors."""
    if scaling_factors is None:
        return mat
    return np.asarray(
        scaling_factors.to_internal(
            mat,
            kind="regressor",
            dims=ScaleContext(term=var, data=data, scan_info=scan_info),
        )
    )


def _broadcast_intervention(
    ones: xr.DataArray, val: float | np.ndarray, n: int
) -> xr.DataArray:
    """Broadcast an intervention value to ``(chain, draw[, unit])``."""
    arr = _intervention_array(val, n)
    if np.unique(arr).size == 1:
        return ones * float(arr[0])
    per_unit = xr.DataArray(arr, dims=["unit"], coords={"unit": np.arange(n)})
    return ones * per_unit


def _as_unit_dim(mu: xr.DataArray) -> xr.DataArray:
    """Rename the first observation dim of *mu* to ``unit``."""
    obs = _obs_dims(mu)
    if not obs:
        return mu
    return mu.rename({obs[0]: "unit"})


def _business_exog_value(
    var: str,
    data: nw.DataFrame,
    subgroup_indices: np.ndarray | None,
    scaling_factors: ScalingFactors | None,
) -> float:
    """Empirical fill for an exogenous variable in business units."""
    if var not in data.columns:
        return 0.0
    values = np.asarray(data[var].to_numpy(), dtype=float)
    if scaling_factors is not None:
        values = np.asarray(
            scaling_factors.to_business(
                values,
                kind="regressor",
                dims=ScaleContext(term=var, data=data),
            ),
            dtype=float,
        )
    if subgroup_indices is not None:
        values = values[subgroup_indices]
    return _exogenous_fill(values)


def _residual_predictive_sample_kwargs(
    gen_model: pm.Model,
    do_model: pm.Model,
    graph_info: GraphInfo,
    intervened: dict[str, float | np.ndarray],
) -> dict[str, Any]:
    """Resample residual-block joints and keep noisy descendant draws.

    The estimation model observes block members, so predictive ``do()``
    samples a generative sibling. Those joints, and any non-intervened
    endogenous free RVs, must be listed in ``sample_vars``: a posterior
    that already contains them would otherwise freeze the estimation draws.
    ``var_names`` keeps the noisy block slices in the posterior predictive.
    """
    joint_names = set(getattr(gen_model, "_pathmc_block_joint_rvs", ()))
    if not joint_names:
        return {}
    free_names = {rv.name for rv in do_model.free_RVs}
    resample = [
        name
        for name in sorted(free_names)
        if name in joint_names or name in graph_info.endogenous
    ]
    # The sibling owns its own data nodes, so PyMC treats posterior
    # coefficients as stale unless they are explicitly frozen.
    freeze = [
        name
        for name in sorted(free_names)
        if name not in joint_names and name not in graph_info.endogenous
    ]
    var_names = []
    for var in graph_info.topological_order:
        if var not in graph_info.endogenous or var in intervened:
            continue
        if var in do_model.named_vars:
            var_names.append(var)
            continue
        # A deterministic latent is only ``mu_{var}``. Computing it later
        # from a zero-filled posterior drops the sampled parent joint.
        mu_name = f"mu_{var}"
        if mu_name in do_model.named_vars:
            var_names.append(mu_name)
    kwargs: dict[str, Any] = {}
    if resample:
        kwargs["sample_vars"] = resample
    if freeze:
        kwargs["freeze_vars"] = freeze
    if var_names:
        kwargs["var_names"] = var_names
    return kwargs


def _observed_endogenous_binding(
    data: nw.DataFrame,
    var: str,
    model_var: Any,
    mu_source_exprs: list[Any],
) -> dict[Any, Any]:
    """Map a free endogenous RV to its observed numeric column, if any.

    Used when associational predictions must evaluate downstream equations
    at the observed mediator instead of substituting its structural mean.
    Non-numeric columns are left unbound so categorical encodings keep the
    structural-mean path.
    """
    if var not in data.columns:
        return {}
    raw = np.asarray(data[var].to_numpy())
    if raw.dtype.kind not in "iufc":
        return {}
    observed_values = np.asarray(raw, dtype=float)
    if not np.isfinite(observed_values).all():
        return {}
    observed = pt.as_tensor_variable(observed_values)
    if str(getattr(model_var, "dtype", "")).startswith("float"):
        return {model_var: observed}
    return {key: observed for key in _float_descendants_of(model_var, mu_source_exprs)}


def _endogenous_ancestors(graph_info: GraphInfo, outcome: str) -> set[str]:
    """Strict endogenous ancestors of *outcome*, excluding latents.

    Associational predictions hold these mediators at observed values.
    The outcome itself is predicted, not required as a column. Off-path
    endogenous variables must not abort the query. Latents stay structural.
    """
    if outcome not in graph_info._dag:
        return set()
    seen: set[str] = set()
    stack = list(graph_info._dag.predecessors(outcome))
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(graph_info._dag.predecessors(node))
    return (seen & graph_info.endogenous) - graph_info.latent


def _name_in_graph(name: str, exprs: list[Any]) -> bool:
    """Whether *name* is a node in any of *exprs*."""
    for expr in exprs:
        for node in ancestors([expr]):
            if getattr(node, "name", None) == name:
                return True
    return False


def _panel_unspecified_exog(
    var: str,
    ones: xr.DataArray,
    data: nw.DataFrame | None,
    scaling_factors: ScalingFactors | None,
) -> xr.DataArray | None:
    """Broadcast the business-unit empirical fill used by the structural mean.

    Matches the cross-sectional result: ``(chain, draw)`` of the fitted-column
    mean after converting each row back to business units. A derived exogenous
    name with no fitted column (for example ``lag(Y)``) is omitted rather than
    reported as 0, because that 0 was never the value the scan used.
    """
    if data is None or var not in data.columns:
        return None
    try:
        fill = _business_exog_value(var, data, None, scaling_factors)
    except (TypeError, ValueError):
        # String and categorical labels are not a numeric fill. Derived names
        # with no fitted column are already omitted above.
        return None
    return ones * fill


_DO_KINDS = ("mean", "predictive")


def _require_do_kind(kind: str) -> None:
    """Reject a ``kind`` that would otherwise sample posterior predictive."""
    if kind not in _DO_KINDS:
        raise ValueError(f"kind must be 'mean' or 'predictive', got {kind!r}.")


def _unwrap_view(node: Any) -> Any:
    """Drop Deterministic view wrappers so a replacement hits the value tensor."""
    from pytensor.compile.ops import ViewOp

    while node.owner is not None and isinstance(node.owner.op, ViewOp):
        node = node.owner.inputs[0]
    return node


def _ancestor_ids(node: Any, cache: dict[int, set[int]]) -> set[int]:
    key = id(node)
    found = cache.get(key)
    if found is None:
        found = {key} | {id(ancestor) for ancestor in ancestors([node])}
        cache[key] = found
    return found


def _block_member_ids(model: pm.Model, graph_info: GraphInfo) -> set[int]:
    """Named tensors a ``~~`` member contributes to a structural equation."""
    if not graph_info.residual_blocks:
        return set()
    members = set().union(*graph_info.residual_blocks)
    found: set[int] = set()
    for name in members:
        for key in (name, f"mu_{name}"):
            if key not in model.named_vars:
                continue
            node = model[key]
            found.add(id(node))
            found.add(id(_unwrap_view(node)))
    return found


def _same_op(left: Any, right: Any) -> bool:
    left_op = left.owner.op
    right_op = right.owner.op
    if type(left_op) is not type(right_op):
        return False
    if str(getattr(left_op, "scalar_op", None)) != str(
        getattr(right_op, "scalar_op", None)
    ):
        return False
    return getattr(left_op, "new_order", None) == getattr(right_op, "new_order", None)


def _constant_equal(left: Any, right: Any) -> bool:
    from pytensor.graph.basic import Constant

    if not isinstance(left, Constant) or not isinstance(right, Constant):
        return False
    try:
        return bool(np.array_equal(np.asarray(left.data), np.asarray(right.data)))
    except (TypeError, ValueError):
        return False


def _same_latent_expression(
    structural: Any,
    candidate: Any,
    block_ids: set[int],
    memo: dict[tuple[int, int], bool],
) -> bool:
    """Whether *candidate* is *structural* with ``~~`` parents observed.

    Estimation inlines a latent that reads a block member using the observed
    column, not ``mu_{member}``. The multiply that consumes that copy
    (``4*L``, ``L:W``) is a different expression and must not match.
    """
    key = (id(structural), id(candidate))
    cached = memo.get(key)
    if cached is not None:
        return cached
    memo[key] = False
    if id(structural) in block_ids or id(_unwrap_view(structural)) in block_ids:
        memo[key] = True
        return True
    if structural is candidate:
        memo[key] = True
        return True
    left = _unwrap_view(structural)
    right = _unwrap_view(candidate)
    if left.owner is None or right.owner is None:
        matched = (
            left.owner is None and right.owner is None and _constant_equal(left, right)
        )
        memo[key] = matched
        return matched
    if not _same_op(left, right) or len(left.owner.inputs) != len(right.owner.inputs):
        return False
    matched = all(
        _same_latent_expression(inp, other, block_ids, memo)
        for inp, other in zip(left.owner.inputs, right.owner.inputs, strict=True)
    )
    memo[key] = matched
    return matched


def _latent_predictor_nodes(
    model: pm.Model, graph_info: GraphInfo, var: str
) -> list[Any]:
    """Return tensors other equations use as a deterministic latent's value.

    The compiler stores ``pm.Deterministic(f"mu_{var}", mu)`` and hands
    descendants the raw linear predictor, not that named node. ``pm.do``
    replaces only named variables, so an intervention on ``mu_{var}`` leaves
    the predictor in every descendant. A latent that reads a ``~~`` member
    is inlined again with that member's observed column, so descendants do
    not share ``mu_{var}`` either.
    """
    mu_name = f"mu_{var}"
    if mu_name not in model.named_vars or var in model.named_vars:
        return []
    structural = _unwrap_view(model[mu_name])
    found: list[Any] = []
    seen: set[int] = set()
    cache: dict[int, set[int]] = {}
    block_ids = _block_member_ids(model, graph_info)
    match_memo: dict[tuple[int, int], bool] = {}

    def add(node: Any) -> None:
        node = _unwrap_view(node)
        if id(node) in seen or getattr(node, "name", None):
            return
        seen.add(id(node))
        found.append(node)

    for other in graph_info.endogenous:
        if other == var:
            continue
        other_mu_name = f"mu_{other}"
        if other_mu_name not in model.named_vars:
            continue
        other_mu = model[other_mu_name]
        if id(structural) in _ancestor_ids(other_mu, cache):
            add(structural)
            continue
        for node in (other_mu, *ancestors([other_mu])):
            if _same_latent_expression(structural, node, block_ids, match_memo):
                add(node)
    return found


_PATHMC_MODEL_ATTRS = (
    "_pathmc_basis_states",
    "_pathmc_data_bases",
    "_pathmc_block_joint_rvs",
    "_pathmc_categorical_vars",
    "_pathmc_noncentered",
    "_pathmc_unclipped_log_rate",
    "_pathmc_panel_scan",
    "_pathmc_legacy_model",
)


def _sever_deterministic_latents(
    gen_model: pm.Model,
    graph_info: GraphInfo,
    interventions: Mapping[str, np.ndarray],
) -> pm.Model:
    """Replace unnamed latent predictors so descendants cannot recompute them.

    Returns *gen_model* unchanged when every intervened latent is already a
    named variable, or when a predictor is not in the cloned graph. The mean
    walk still binds whatever node the cloned graph actually contains.
    """
    pairs: list[tuple[Any, np.ndarray]] = []
    for var, arr in interventions.items():
        if var not in graph_info.latent:
            continue
        for node in _latent_predictor_nodes(gen_model, graph_info, var):
            pairs.append((node, np.asarray(arr, dtype=node.dtype)))
    if not pairs:
        return gen_model
    from pymc.model.fgraph import (
        fgraph_from_model,
        model_from_fgraph,
        toposort_replace,
    )

    fgraph, memo = fgraph_from_model(gen_model, inlined_views=True)
    replacements = []
    for node, value in pairs:
        cloned = memo.get(node)
        if cloned is None:
            return gen_model
        replacements.append((cloned, cloned.type.filter_variable(value)))
    toposort_replace(fgraph, tuple(replacements))
    severed = model_from_fgraph(fgraph, mutate_fgraph=True)
    for name in _PATHMC_MODEL_ATTRS:
        if hasattr(gen_model, name):
            setattr(severed, name, getattr(gen_model, name))
    return severed


def _bind_latent_intervention(
    replacements: dict[Any, Any],
    model: pm.Model,
    graph_info: GraphInfo,
    var: str,
    arr: np.ndarray,
) -> None:
    """Lock a latent intervention against a later parent substitution.

    The mean walk replaces upstream endogenous variables with their
    structural means. If the latent predictor is still in a descendant,
    that substitution recomputes the latent from its equation.
    """
    nodes: list[Any] = []
    if var in model.named_vars:
        nodes.append(model[var])
    mu_name = f"mu_{var}"
    if mu_name in model.named_vars:
        nodes.append(model[mu_name])
    nodes.extend(_latent_predictor_nodes(model, graph_info, var))
    for node in nodes:
        replacements[node] = pt.as_tensor_variable(arr).astype(node.dtype)


def run_do_pymc(
    gen_model: pm.Model,
    graph_info: GraphInfo,
    idata: xr.DataTree,
    data: nw.DataFrame,
    set: dict[str, float | np.ndarray] | None = None,
    kind: str = "mean",
    families: dict[str, str] | None = None,
    subgroup_indices: np.ndarray | None = None,
    average_units: bool = True,
    scaling_factors: ScalingFactors | None = None,
    categorical_vars: set[str] | None = None,
    random_seed: int | None = None,
    *,
    observed_endogenous: bool = False,
    observed_outcome: str | None = None,
) -> DoResult:
    """Run the do-operator using PyMC-native graph surgery.

    For ``kind="predictive"``: uses ``pm.do()`` on the generative model
    followed by ``pm.sample_posterior_predictive()`` to forward-sample
    through the causal chain with residual noise. Residual-block models
    pass a generative sibling whose block members are named Deterministics
    of a free joint, so a hard intervention replaces that Deterministic
    and descendants read the intervened value plus their own noise.

    For ``kind="mean"``: uses ``pm.do()`` for interventions, then computes
    cloned mu Deterministics with upstream endogenous variables replaced by
    their expected values for noise-free mean propagation.

    Parameters
    ----------
    gen_model : pm.Model
        The generative PyMC model (endogenous vars are free RVs).
    graph_info : GraphInfo
        DAG with topological order and node classification.
    idata : xarray.DataTree
        Posterior samples from ``pm.sample()``.
    data : nw.DataFrame
        Observed data (used for sizing intervention arrays).
    set : dict[str, float] | None
        Variables to intervene on, with their fixed values.
        ``observed_endogenous`` is ignored when this is non-empty.
    kind : str
        ``"mean"`` for deterministic propagation, ``"predictive"`` to
        include residual noise at each step.
    families : dict[str, str] | None
        Per-variable distribution families (e.g. ``{"Y": "bernoulli"}``).
        Used to apply the inverse link function for ``kind="mean"``.
    subgroup_indices : np.ndarray | None
        Row indices for subgroup-aware empirical integration. When
        provided, endogenous variable draws are averaged over only
        these rows (e.g., the treated subgroup for ATT). ``None``
        (default) uses all rows.
    average_units : bool
        When ``True`` (default), average response means over observation
        rows for g-computation. When ``False``, keep a ``unit`` dim.
    scaling_factors : ScalingFactors | None
        Fitted scale factors. When given, ``set`` values for scaled
        columns are treated as business units and divided by the
        per-row factor before graph surgery.
    observed_endogenous : bool
        When ``True`` and ``set`` is empty, downstream equations use the
        observed numeric values of endogenous covariates instead of those
        variables' structural means. Associational ``predictions()`` sets
        this so an omitted ``set`` does no graph surgery. ``do()`` leaves
        it false and still propagates structural means.
    observed_outcome : str | None
        Outcome whose strict endogenous ancestors must be fully observed
        when ``observed_endogenous`` is set. Residual-block members are
        bound through ``mu_{var}`` because they are not named RVs.
        ``None`` keeps the older any-successor guard.

    Returns
    -------
    DoResult
        Propagated posterior draws for every endogenous variable.
    """

    _require_do_kind(kind)
    if set is None:
        set = {}
    if families is None:
        families = {}
    if categorical_vars is None:
        categorical_vars = builtins.set()

    N = len(data)
    latent = graph_info.latent

    block_vars = {v for block in graph_info.residual_blocks for v in block}

    replacements: dict[str, Any] = {}
    scaled_interventions: dict[str, np.ndarray] = {}
    data_basis_bindings = getattr(gen_model, "_pathmc_data_bases", {})
    for var, val in set.items():
        # Generative siblings name the block member itself. Descendants
        # read that realized value, so replacing it drops the intervened
        # parent's residual and leaves the descendant's own joint slice.
        # Block members read the structural mean, so the mean walk below
        # also substitutes ``mu_{var}`` or ``pathmc_resp_{var}``.
        keys: list[str] = []
        if var in block_vars and var in gen_model.named_vars:
            keys.append(var)
            mu_name = f"mu_{var}"
            if mu_name in gen_model.named_vars:
                keys.append(mu_name)
        elif var in latent and var in gen_model.named_vars:
            # Stochastic latents are named RVs. Descendants read that RV;
            # replacing only ``mu_{var}`` leaves the factual posterior draws.
            keys.append(var)
            mu_name = f"mu_{var}"
            if mu_name in gen_model.named_vars:
                keys.append(mu_name)
        elif var in latent or var in block_vars:
            keys.append(f"mu_{var}")
        else:
            keys.append(var)
        arr = _scale_cross_section_intervention(
            var, _intervention_array(val, N), data, scaling_factors
        )
        scaled_interventions[var] = arr
        for key in keys:
            replacements[key] = arr.astype(gen_model[key].dtype)
        if data_basis_bindings:
            from pathmc.basis import replay_data_bases

            for data_name, columns in replay_data_bases(
                data_basis_bindings, {var: arr}
            ).items():
                replacements[data_name] = columns.astype(gen_model[data_name].dtype)

    gen_model = _sever_deterministic_latents(
        gen_model, graph_info, scaled_interventions
    )

    if kind == "mean":
        with _forced_generative_carry(gen_model):
            do_model = pm.do(gen_model, replacements)

        mean_det_names: dict[str, str] = {}
        expr_replacements: dict[Any, Any] = {}
        # Block members read the parent's structural mean, not its free RV.
        # pm.do already replaced the RV, which non-block equations read.
        for var, arr in scaled_interventions.items():
            if var in latent:
                _bind_latent_intervention(
                    expr_replacements, do_model, graph_info, var, arr
                )
                continue
            if var in block_vars:
                continue
            family = families.get(var, "")
            node_name = (
                f"pathmc_resp_{var}"
                if family in ("bernoulli", "poisson", "negbinomial")
                else f"mu_{var}"
            )
            if node_name not in do_model.named_vars:
                continue
            node = do_model[node_name]
            expr_replacements[node] = pt.as_tensor_variable(arr).astype(node.dtype)
        mu_source_exprs = [
            do_model[f"mu_{var}"] * 1
            for var in graph_info.topological_order
            if var in graph_info.endogenous
            and var not in set
            and f"mu_{var}" in do_model.named_vars
        ]
        required_observed = (
            _endogenous_ancestors(graph_info, observed_outcome)
            if observed_endogenous and not set and observed_outcome is not None
            else None
        )
        with do_model:
            for var in graph_info.topological_order:
                if var in graph_info.endogenous and var not in set:
                    mu_name = f"mu_{var}"
                    mu_expr = _replace_graph(do_model[mu_name] * 1, expr_replacements)
                    mean_name = f"pathmc_mean_{mu_name}"
                    pm.Deterministic(mean_name, mu_expr)
                    mean_det_names[var] = mean_name

                    response_expr = _apply_inverse_link(mu_expr, families.get(var, ""))
                    binding: dict[Any, Any] = {}
                    if observed_endogenous and not set and var not in graph_info.latent:
                        if required_observed is not None:
                            must_bind = var in required_observed
                        else:
                            must_bind = var in do_model.named_vars and (
                                _name_in_graph(var, mu_source_exprs)
                                or any(graph_info._dag.successors(var))
                            )
                        # Residual-block members are not named RVs. Descendants
                        # read mu_{var}, so bind that node instead of falling
                        # through to the structural mean.
                        if must_bind or var in do_model.named_vars:
                            if var in do_model.named_vars:
                                target = do_model[var]
                            elif mu_name in do_model.named_vars:
                                target = do_model[mu_name]
                            else:
                                target = None
                            if target is not None:
                                binding = _observed_endogenous_binding(
                                    data, var, target, mu_source_exprs
                                )
                        if must_bind and not binding:
                            raise ValueError(
                                f"predictions() without set= needs a fully observed "
                                f"numeric column '{var}' in the query frame. The "
                                "column is missing, not numeric, or has a non-finite "
                                "value, so the mediator cannot be held at its observed "
                                "value. Include it, or pass set= to intervene."
                            )
                    if binding:
                        expr_replacements.update(binding)
                    elif var in do_model.named_vars:
                        model_var = do_model[var]
                        if model_var.dtype.startswith("float"):
                            expr_replacements[model_var] = response_expr
                        else:
                            for key in _float_descendants_of(
                                model_var, mu_source_exprs
                            ):
                                expr_replacements[key] = response_expr
                    elif mu_name in do_model.named_vars:
                        expr_replacements[do_model[mu_name]] = response_expr

        posterior_ds = posterior(idata)
        posterior_ds = _fill_missing_posterior_rvs(posterior_ds, do_model, N)

        det = pm.compute_deterministics(
            posterior_ds,
            model=do_model,
            var_names=list(mean_det_names.values()),
            progressbar=False,
        )

        ones = _chain_draw_ones(posterior(idata))
        data_vars: dict[str, xr.DataArray] = {}
        for var in graph_info.topological_order:
            if var in set:
                data_vars[var] = _broadcast_intervention(ones, set[var], N)
            elif var in graph_info.exogenous:
                if var in categorical_vars:
                    continue
                data_vars[var] = ones * _business_exog_value(
                    var, data, subgroup_indices, scaling_factors
                )
            else:
                mu = _apply_inverse_link(
                    det[mean_det_names[var]], families.get(var, "")
                )
                mu = _to_business_units(var, mu, data, scaling_factors)
                if subgroup_indices is not None:
                    mu = mu.isel({_obs_dims(mu)[0]: subgroup_indices})
                if average_units:
                    # Average over observation rows: g-computation standardization.
                    data_vars[var] = mu.mean(_obs_dims(mu))
                else:
                    data_vars[var] = _as_unit_dim(mu)

        return DoResult(ds=xr.Dataset(data_vars))

    with _forced_generative_carry(gen_model):
        do_model = pm.do(gen_model, replacements)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Could not extract data from symbolic observation"
        )
        ppc_kwargs = _residual_predictive_sample_kwargs(
            gen_model, do_model, graph_info, set
        )
        with do_model:
            ppc = pm.sample_posterior_predictive(
                idata, progressbar=False, random_seed=random_seed, **ppc_kwargs
            )

    extra_det_names = [
        f"mu_{var}"
        for var in graph_info.topological_order
        if var not in set and (var in latent or var in block_vars)
    ]
    if extra_det_names:
        posterior_ds = _fill_missing_posterior_rvs(posterior(idata), do_model, N)

        extra_det = pm.compute_deterministics(
            posterior_ds,
            model=do_model,
            var_names=extra_det_names,
            progressbar=False,
        )
    else:
        extra_det = None

    ones = _chain_draw_ones(posterior(idata))
    predictive_vars: dict[str, xr.DataArray] = {}
    for var in graph_info.topological_order:
        if var in set:
            predictive_vars[var] = _broadcast_intervention(ones, set[var], N)
        elif var in graph_info.exogenous:
            if var in categorical_vars:
                continue
            predictive_vars[var] = ones * _business_exog_value(
                var, data, subgroup_indices, scaling_factors
            )
        elif (src := _predictive_source(ppc, extra_det, var)) is not None:
            src = _to_business_units(var, src, data, scaling_factors)
            if subgroup_indices is not None:
                src = src.isel({_obs_dims(src)[0]: subgroup_indices})
            # Each row is its own draw: keep them on a ``unit`` axis that
            # ``draws()`` later flattens into the sample dimension.
            obs = _obs_dims(src)
            predictive_vars[var] = src.rename({obs[0]: "unit"}) if obs else src

    return DoResult(ds=xr.Dataset(predictive_vars))


def _panel_predictive_sample_kwargs(
    do_model: pm.Model,
    graph_info: GraphInfo,
    set: dict[str, float | np.ndarray],
    released: Collection[str] = (),
) -> dict[str, Any]:
    """Keyword args for ``sample_posterior_predictive`` on intervened scan panels.

    Masked panel outcomes split into ``{var}_observed`` and
    ``{var}_unobserved`` free RVs. After ``pm.do()`` changes upstream
    nodes, PyMC freezes the unobserved imputations unless they are listed
    in ``sample_vars``. We resample every ``*_unobserved`` imputation RV in
    the do-model, not only those downstream of the intervention, so
    predictive draws stay consistent with the intervened generative graph.
    Requesting only ``sample_vars`` drops the merged outcome from
    ``posterior_predictive``, so ``var_names`` must name the non-latent
    endogenous variables we still read from the PPC output, including any
    ``released`` intervention (NaN-padded, so read on its released steps).
    Latents not in ``set`` are excluded from ``var_names`` and recovered through
    ``compute_deterministics`` with the fitted posterior (including
    ``innovations_{var}`` for stochastic latents), not fresh process noise.
    """
    if not set:
        return {}
    unobs = [rv.name for rv in do_model.free_RVs if rv.name.endswith("_unobserved")]
    if not unobs:
        return {}
    var_names = [
        var
        for var in graph_info.topological_order
        if var in graph_info.endogenous
        and (var not in set or var in released)
        and var not in graph_info.latent
    ]
    if not var_names:
        return {"sample_vars": unobs}
    return {"sample_vars": unobs, "var_names": var_names}


def _simulation_labels(innovations: xr.Dataset | None) -> tuple[Any, ...] | None:
    """Return simulation labels when every innovation shares that dimension."""
    if innovations is None or not innovations.data_vars:
        return None
    labelled = [
        name
        for name, value in innovations.data_vars.items()
        if "simulation" in value.dims
    ]
    if not labelled:
        return None
    if len(labelled) != len(innovations.data_vars):
        raise ValueError(
            "Innovations must all include a simulation dimension, or none of them. "
            f"Missing it: {sorted(str(name) for name in set(innovations.data_vars) - set(labelled))}."
        )
    reference = innovations[labelled[0]]
    if "simulation" not in reference.coords:
        raise ValueError(
            f"innovations[{labelled[0]!r}] has a simulation dimension but no coordinate."
        )
    labels = tuple(reference.coords["simulation"].values.tolist())
    for name in labelled[1:]:
        value = innovations[name]
        if "simulation" not in value.coords:
            raise ValueError(
                f"innovations[{name!r}] has a simulation dimension but no coordinate."
            )
        other = tuple(value.coords["simulation"].values.tolist())
        if other != labels:
            raise ValueError(
                "Innovation simulation coordinates must match exactly. "
                f"{labelled[0]!r} has {list(labels)}, {name!r} has {list(other)}."
            )
    return labels


def _repeat_draw_axis(trace: xr.Dataset, n_sim: int) -> xr.Dataset:
    """Repeat each posterior draw ``n_sim`` times along ``draw``.

    The repeated axis is draw-major: simulation varies fastest, matching the
    stacked noise layout ``di * n_sim + si``.
    """
    n_draw = int(trace.sizes["draw"])
    data_vars: dict[
        Hashable, xr.DataArray | tuple[tuple[Hashable, ...], np.ndarray]
    ] = {}
    for name, value in trace.data_vars.items():
        if "draw" not in value.dims:
            data_vars[name] = value
            continue
        axis = value.dims.index("draw")
        data_vars[name] = (
            value.dims,
            np.repeat(np.asarray(value.values), n_sim, axis=axis),
        )
    coords: dict[Hashable, Any] = {}
    for name, coord in trace.coords.items():
        if name == "draw":
            coords[name] = np.arange(n_draw * n_sim)
        elif "draw" in coord.dims:
            axis = coord.dims.index("draw")
            coords[name] = (
                coord.dims,
                np.repeat(np.asarray(coord.values), n_sim, axis=axis),
            )
        else:
            coords[name] = coord
    return xr.Dataset(data_vars, coords=coords)


def _unpack_simulation(
    result: Any,
    names: list[str],
    n_draw: int,
    sim_labels: tuple[Any, ...],
    coords: dict[str, Any],
) -> xr.Dataset:
    """Reshape stacked draws back to ``(chain, draw, simulation, unit, time)``."""
    if hasattr(result, "posterior"):
        result = result.posterior
    n_sim = len(sim_labels)
    data_vars = {}
    for name in names:
        values = np.asarray(result[name].values)
        expected = (values.shape[0], n_draw * n_sim, values.shape[-2], values.shape[-1])
        if values.shape != expected:
            raise RuntimeError(
                f"Executor output {name!r} has shape {values.shape}, expected {expected}. "
                "This is an internal error."
            )
        restored = values.reshape(
            values.shape[0], n_draw, n_sim, values.shape[-2], values.shape[-1]
        ).transpose(0, 1, 2, 4, 3)
        data_vars[name] = (("chain", "draw", "simulation", "unit", "time"), restored)
    return xr.Dataset(
        data_vars,
        coords={
            "chain": coords["chain"],
            "draw": coords["draw"],
            "simulation": list(sim_labels),
            "unit": coords["unit"],
            "time": coords["time"],
        },
    )


def _execute_gaussian_panel(
    gen_model: pm.Model,
    posterior: xr.Dataset,
    scan_info: Any,
    *,
    initial: Mapping[str, xr.DataArray] | None = None,
    innovations: xr.Dataset | None = None,
    interventions: Mapping[str, xr.DataArray] | None = None,
    random_seed: int | None = None,
) -> xr.Dataset:
    """Execute coherent Gaussian states before aggregation, in model units.

    Initial states cover all structural lag bases with ``(unit,)`` arrays.
    Interventions use ``(unit, time)`` arrays. An endogenous intervention
    may hold NaN on steps it releases: the scan runs that state's own
    equation there, and the returned state is the realized path. Supplied
    innovations cover all endogenous variables with standard-Normal epsilon
    arrays of dimensions ``(chain, draw, unit, time)``. For a residual block,
    these are independent white coordinates, stacked in sorted member order
    and colored once by its Cholesky factor before interventions sever states.
    Unheld members retain their marginal residual law. When every innovation
    also carries a
    ``simulation`` dimension, posterior draws are repeated along ``draw`` by
    that count and the noise is stacked into the same axis. The returned
    states then include ``simulation`` and, when the scan recorded one, the
    policy action. Omitted innovations are explicitly refreshed, independently
    of auxiliary draws in the posterior.
    """
    states = scan_info.gaussian_states
    if not states:
        raise ValueError("Coherent execution requires an observed Gaussian scan model.")
    coords = {
        "chain": posterior.coords["chain"].values,
        "draw": posterior.coords["draw"].values,
        "unit": scan_info.unit_labels,
        "time": scan_info.time_values,
    }

    def checked(
        value: xr.DataArray,
        dims: tuple[str, ...],
        name: str,
        expected=None,
        *,
        allow_nan: bool = False,
    ) -> np.ndarray:
        reference = coords if expected is None else expected
        if value.dims != dims or any(
            d not in value.coords or not np.array_equal(value.coords[d], reference[d])
            for d in dims
        ):
            raise ValueError(
                f"{name} must have dimensions {dims} and exactly matching coordinates; "
                "align it to the fitted unit/time and posterior chain/draw labels."
            )
        array = np.asarray(value, dtype=float)
        bad = np.isinf(array) if allow_nan else ~np.isfinite(array)
        if bad.any():
            raise ValueError(f"{name} contains nonfinite values; supply finite values.")
        return array

    replacements: dict[str, Any] = {}
    if initial is not None:
        if initial.keys() != scan_info.initial_nodes.keys():
            raise ValueError(
                f"initial must cover exactly {sorted(scan_info.initial_nodes)}; "
                "supply every structural lag base and remove other keys."
            )
        for var, value in initial.items():
            replacements[scan_info.initial_nodes[var]] = checked(value, ("unit",), var)
    for var, value in (interventions or {}).items():
        if var not in (*states, *scan_info.exogenous):
            raise ValueError(
                f"Unknown intervention {var!r}; use an endogenous or exogenous base variable."
            )
        key = f"_do_intervene_{var}" if var in states else var
        # NaN is the scan's release sentinel on ``_do_intervene_{var}`` only.
        # An exogenous input has no equation to fall back on.
        replacements[key] = checked(
            value, ("unit", "time"), var, allow_nan=var in states
        ).T

    # Only structural draws may bind the execution graph. In particular, stored
    # deterministics/imputations must not short-circuit a supplied-noise replay.
    noise_names = {f"carry_innovations_{var}" for var in states}
    parameter_names = [
        rv.name for rv in gen_model.free_RVs if rv.name not in noise_names
    ]
    missing = set(parameter_names) - set(posterior.data_vars)
    if missing:
        raise ValueError(
            f"Posterior is missing structural parameters {sorted(missing)}; "
            "supply fitted draws for every structural parameter."
        )
    trace = posterior[parameter_names].copy()
    sim_labels = _simulation_labels(innovations)
    action_name = getattr(scan_info, "policy_action", None)
    if innovations is not None:
        if set(innovations.data_vars) != set(states):
            raise ValueError(
                f"innovations must cover exactly {sorted(states)}; supply one array per state."
            )
        if sim_labels is None:
            for var in states:
                values = checked(
                    innovations[var], ("chain", "draw", "unit", "time"), var
                )
                trace[f"carry_innovations_{var}"] = (
                    ("chain", "draw", f"{var}_noise_time", f"{var}_noise_unit"),
                    values.transpose(0, 1, 3, 2),
                )

    with _forced_generative_carry(gen_model):
        execution_model = pm.do(gen_model, replacements)
        if innovations is None:
            result = pm.sample_posterior_predictive(
                trace,
                model=execution_model,
                var_names=list(states),
                sample_vars=sorted(noise_names),
                random_seed=random_seed,
                progressbar=False,
            ).posterior_predictive.dataset
        elif sim_labels is None:
            result = pm.compute_deterministics(
                trace,
                model=execution_model,
                var_names=list(states),
                progressbar=False,
            )
        else:
            n_sim = len(sim_labels)
            repeated = _repeat_draw_axis(trace, n_sim)
            noise_coords = {**coords, "simulation": list(sim_labels)}
            for var in states:
                values = checked(
                    innovations[var],
                    ("chain", "draw", "simulation", "unit", "time"),
                    var,
                    noise_coords,
                )
                stacked = values.transpose(0, 1, 2, 4, 3).reshape(
                    values.shape[0],
                    values.shape[1] * n_sim,
                    values.shape[4],
                    values.shape[3],
                )
                repeated[f"carry_innovations_{var}"] = (
                    ("chain", "draw", f"{var}_noise_time", f"{var}_noise_unit"),
                    stacked,
                )
            names = list(states)
            if action_name:
                names.append(action_name)
            simulated = pm.compute_deterministics(
                repeated,
                model=execution_model,
                var_names=names,
                progressbar=False,
            )
            return _unpack_simulation(
                simulated,
                names,
                int(posterior.sizes["draw"]),
                sim_labels,
                coords,
            )
    return xr.Dataset({
        var: xr.DataArray(
            result[var].values.transpose(0, 1, 3, 2),
            dims=("chain", "draw", "unit", "time"),
            coords=coords,
        )
        for var in states
    })


def run_do_panel_unified(
    gen_model: pm.Model,
    graph_info: GraphInfo,
    idata: xr.DataTree,
    panel_info: PanelInfo | None,
    scan_info: Any,
    set: dict[str, float | np.ndarray] | None = None,
    kind: str = "mean",
    families: dict[str, str] | None = None,
    observed_by_time: Mapping[str, np.ndarray] | None = None,
    data: nw.DataFrame | None = None,
    scaling_factors: ScalingFactors | None = None,
    random_seed: int | None = None,
    initial: Mapping[str, xr.DataArray] | None = None,
) -> DoResult:
    """Run the do-operator on a scan-compiled panel model.

    Uses the same ``pm.do()`` approach as cross-sectional, but handles
    the ``(n_times, n_units)`` output shape of the scan model and
    produces per-time-step results in :class:`DoResult`.

    Parameters
    ----------
    gen_model : pm.Model
        The scan-compiled generative model.
    graph_info : GraphInfo
        DAG with topological order and node classification.
    idata : xarray.DataTree
        Posterior samples.
    panel_info : PanelInfo
        Panel metadata (reserved for future time-label wiring).
    scan_info : PanelScanInfo
        Scan compilation metadata (sort indices, dimensions).
    set : dict[str, float | np.ndarray] | None
        Intervention values. Arrays of shape ``(n_times,)`` for
        time-varying interventions.
    kind : str
        ``"mean"`` or ``"predictive"``.
    families : dict[str, str] | None
        Per-variable distribution families.
    observed_by_time : Mapping[str, np.ndarray] | None
        Unit-mean observed series per variable for trajectory overlays.
    data : nw.DataFrame | None
        Fitted panel frame (row order matching ``scan_info.sort_idx``).
        Required when *scaling_factors* is given.
    scaling_factors : ScalingFactors | None
        Fitted scale factors. When given, ``set`` values for scaled
        columns are treated as business units and divided by the
        scan-aligned factor before graph surgery.
    """
    _require_do_kind(kind)
    legacy = getattr(gen_model, "_pathmc_legacy_model", gen_model)
    if kind == "mean" and legacy is not gen_model:
        with _forced_generative_carry(gen_model):
            return run_do_panel_unified(
                legacy,
                graph_info,
                idata,
                panel_info,
                legacy._pathmc_panel_scan,
                set=set,
                kind=kind,
                families=families,
                observed_by_time=observed_by_time,
                data=data,
                scaling_factors=scaling_factors,
                random_seed=random_seed,
                initial=initial,
            )
    if initial is not None and not (scan_info.gaussian_states and kind == "predictive"):
        raise RuntimeError(
            "A non-seam initial override must be compiled into the execution "
            "model before run_do_panel_unified. This is an internal error."
        )
    if set is None:
        set = {}
    if families is None:
        families = {}
    del panel_info  # reserved for future time-label wiring from panel metadata

    n_times = scan_info.n_times
    n_units = scan_info.n_units
    latent = graph_info.latent
    stochastic_latent = {
        v for v in latent if families.get(v, "gaussian") == "latent_normal"
    }

    # NaN steps in an endogenous intervention release it: the scan's
    # ``_do_intervene`` switch runs the structural equation there. Such a
    # variable is severed inside the scan only, and is reported like an
    # unintervened one with the held values laid over its path.
    released = {
        var
        for var, val in set.items()
        if var in graph_info.endogenous and np.isnan(np.asarray(val, dtype=float)).any()
    }

    replacements: dict[str, Any] = {}
    scan_intervene_updates: dict[str, np.ndarray] = {}
    scaled: dict[str, np.ndarray] = {}
    for var, val in set.items():
        if isinstance(val, np.ndarray):
            mat = np.broadcast_to(val[:, None], (n_times, n_units)).copy()
        else:
            mat = np.full((n_times, n_units), val)
        if scaling_factors is not None:
            if data is None:
                raise ValueError(
                    "scaling_factors requires data= so per-unit divisors "
                    "can be aligned to the scan layout."
                )
            mat = _scale_scan_intervention(var, mat, data, scan_info, scaling_factors)
        scaled[var] = mat
        # Outer graph-surgery replacement, as before: needed so the
        # intervened var is no longer a free RV that compute_deterministics /
        # sample_posterior_predictive must bind from the posterior (the
        # fitted idata never sampled it -- it is observed during fit()).
        # A released var keeps its outer node: on released steps that node
        # is the path we report.
        if var in latent and var not in stochastic_latent:
            key = f"mu_{var}"
        else:
            key = var
        if var not in released:
            replacements[key] = mat.astype(gen_model[key].dtype)
        if var in graph_info.endogenous:
            # Endogenous vars (incl. latent) *also* participate in the
            # scan's own temporal recursion: lag()/contemporaneous
            # references inside step_fn resolve from that step's internal
            # computation, never from the outer free RV / Deterministic
            # named ``var`` -- so the graph-surgery replacement above cannot
            # sever those edges. Set the dedicated override channel too, so
            # every downstream consumer *inside* the scan sees the severed
            # value (see the do_intervene_nodes comment in compile.py).
            node_name = f"_do_intervene_{var}"
            scan_intervene_updates[node_name] = mat.astype(gen_model[node_name].dtype)

    if scan_info.gaussian_states and kind == "predictive":
        interventions = {
            var: xr.DataArray(
                scaled[var].T,
                dims=("unit", "time"),
                coords={"unit": scan_info.unit_labels, "time": scan_info.time_values},
            )
            for var in set
        }
        states = _execute_gaussian_panel(
            gen_model,
            posterior(idata),
            scan_info,
            interventions=interventions,
            initial=initial,
            random_seed=random_seed,
        )
        variables = {}
        for var in scan_info.gaussian_states:
            raw = states[var].transpose("chain", "draw", "time", "unit")
            raw = _to_business_units(var, raw, data, scaling_factors, scan_info)
            variables[var] = _panel_unit_mean(raw, np.asarray(scan_info.time_values))
        ones = _chain_draw_ones(posterior(idata))
        for var in graph_info.exogenous:
            if var in set:
                variables[var] = _spread_over_time(
                    ones, set[var], np.asarray(scan_info.time_values)
                )
            else:
                filled = _panel_unspecified_exog(var, ones, data, scaling_factors)
                if filled is not None:
                    variables[var] = filled
        return DoResult(ds=xr.Dataset(variables), observed_by_time=observed_by_time)

    unheld = [
        var
        for var in graph_info.topological_order
        if var in graph_info.endogenous and (var not in set or var in released)
    ]

    if kind == "mean":
        for var in unheld:
            if var not in latent:
                # Scan ``mu_{var}`` for a discrete outcome is already the
                # response-scale mean (rate or probability). ``pm.do`` cannot
                # substitute that float for the integer outcome RV; the mean
                # trajectory is the ``mu_{var}`` deterministic computed below.
                # Float outcomes still replace the observation RV so
                # propagation stays noise-free.
                outcome = gen_model[var]
                if not str(outcome.dtype).startswith("float"):
                    continue
                replacements[var] = gen_model[f"mu_{var}"] * 1
        # A lagged Gaussian or Student-t outcome carries ``mu + sigma *
        # carry_innovations`` into the next step. Wherever the outcome was
        # observed, fitting read the observed lag instead, so the posterior of
        # those innovations is just their N(0, 1) prior. Binding them from the
        # trace would feed sampled noise into the mean path.
        for var in graph_info.endogenous:
            name = f"carry_innovations_{var}"
            if name in gen_model.named_vars:
                replacements[name] = np.zeros(
                    (n_times, n_units), dtype=gen_model[name].dtype
                )

        det_names = [var if var in stochastic_latent else f"mu_{var}" for var in unheld]

        with (
            _forced_generative_carry(gen_model),
            _forced_mean_carry(gen_model),
            _scan_do_intervention(gen_model, scan_intervene_updates),
        ):
            do_model = pm.do(gen_model, replacements)
            posterior_ds = _fill_missing_posterior_rvs(
                posterior(idata), do_model, n_times * n_units
            )
            # Poisson/NegativeBinomial scan carries draw inside the step.
            # That random op is still in the scan graph (the mean flag only
            # switches away from it). Numba cannot compile it; the C backend
            # can. Bernoulli carries use a Uniform free RV and do not need this.
            discrete_rate = any(
                families.get(var, "gaussian") in ("poisson", "negbinomial")
                for var in graph_info.endogenous
            )
            det = pm.compute_deterministics(
                posterior_ds,
                model=do_model,
                var_names=det_names,
                progressbar=False,
                backend="c" if discrete_rate else None,
            )
            # PyMC's deterministic adapter can regenerate default sample labels;
            # held/released paths must align with the original posterior labels.
            det = det.assign_coords(chain=posterior_ds.chain, draw=posterior_ds.draw)

        ones = _chain_draw_ones(posterior(idata))
        time_idx = (
            np.array(scan_info.time_values)
            if scan_info.time_values
            else np.arange(n_times)
        )
        data_vars: dict[str, xr.DataArray] = {}

        for var in graph_info.topological_order:
            if var in set and var not in released:
                data_vars[var] = _spread_over_time(ones, set[var], time_idx)
            elif var in graph_info.exogenous:
                filled = _panel_unspecified_exog(var, ones, data, scaling_factors)
                if filled is not None:
                    data_vars[var] = filled
            elif var in graph_info.endogenous:
                det_key = var if var in stochastic_latent else f"mu_{var}"
                raw = _to_business_units(
                    var,
                    det[det_key],
                    data,
                    scaling_factors,
                    scan_info,
                )
                data_vars[var] = _panel_unit_mean(raw, time_idx)
                if var in released:
                    data_vars[var] = _overlay_held(
                        data_vars[var], ones, set[var], time_idx
                    )

        return DoResult(
            ds=xr.Dataset(data_vars),
            observed_by_time=observed_by_time,
        )

    # kind == "predictive" (other values already raised)
    latent_det_names = [
        var if var in stochastic_latent else f"mu_{var}"
        for var in unheld
        if var in latent
    ]

    with (
        _forced_generative_carry(gen_model),
        _scan_do_intervention(gen_model, scan_intervene_updates),
    ):
        do_model = pm.do(gen_model, replacements)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Could not extract data from symbolic observation"
            )
            with do_model:
                ppc = pm.sample_posterior_predictive(
                    idata,
                    progressbar=False,
                    random_seed=random_seed,
                    **_panel_predictive_sample_kwargs(
                        do_model, graph_info, set, released
                    ),
                )

        if latent_det_names:
            # A fully observed outcome is a free RV of the generative graph
            # with no posterior draws. Latent states sit upstream of it, so a
            # placeholder binding cannot reach them.
            latent_det = pm.compute_deterministics(
                _fill_missing_posterior_rvs(
                    posterior(idata), do_model, n_times * n_units
                ),
                model=do_model,
                var_names=latent_det_names,
                progressbar=False,
            )
        else:
            latent_det = None

    ones = _chain_draw_ones(posterior(idata))
    time_idx = (
        np.array(scan_info.time_values) if scan_info.time_values else np.arange(n_times)
    )
    predictive_vars: dict[str, xr.DataArray] = {}

    for var in graph_info.topological_order:
        recovered = None
        if var in set and var not in released:
            predictive_vars[var] = _spread_over_time(ones, set[var], time_idx)
        elif var in graph_info.exogenous:
            filled = _panel_unspecified_exog(var, ones, data, scaling_factors)
            if filled is not None:
                predictive_vars[var] = filled
        elif var in ppc.posterior_predictive:
            recovered = ppc.posterior_predictive[var]
        elif latent_det is not None and (
            (var if var in stochastic_latent else f"mu_{var}") in latent_det
        ):
            det_key = var if var in stochastic_latent else f"mu_{var}"
            recovered = latent_det[det_key]
        elif var in released:
            raise ValueError(
                f"Released intervention {var!r} has no recovered trajectory "
                "to overlay held values on. NaN releases an endogenous "
                "variable the scan computes; supply finite values for an "
                "input with no equation."
            )
        if recovered is None:
            continue
        path = _panel_unit_mean(
            _to_business_units(var, recovered, data, scaling_factors, scan_info),
            time_idx,
        )
        if var in released:
            path = _overlay_held(path, ones, set[var], time_idx)
        predictive_vars[var] = path

    return DoResult(
        ds=xr.Dataset(predictive_vars),
        observed_by_time=observed_by_time,
    )
