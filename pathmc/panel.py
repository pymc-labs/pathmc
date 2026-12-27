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
"""Panel data utilities for longitudinal path models."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import narwhals.stable.v1 as nw
import numpy as np
import xarray as xr

__all__ = ["InitialBaseline", "PanelInfo"]


@dataclass
class PanelInfo:
    """Metadata describing panel structure in the data.

    Parameters
    ----------
    unit : str
        Column name identifying the panel unit. For multi-dimensional
        panels this is the derived composite key column (values joined
        with ``"|"``, e.g. ``"North|Acme"``), present in the working
        frame.
    time : str
        Column name identifying the time index (e.g. ``"week"``).
    unit_labels : list[str]
        Unique unit labels in sorted order.
    unit_columns : tuple[str, ...]
        Original data columns composing the unit identifier. A
        single-element tuple is the classic one-column panel.
    """

    unit: str
    time: str
    unit_labels: list[str]
    unit_columns: tuple[str, ...] = ()

    @property
    def is_multi_dim(self) -> bool:
        """True when the unit key spans more than one data column."""
        return len(self.unit_columns) > 1


_SEPARATOR = "|"


def _reject_separator_in_unit_values(
    df: nw.DataFrame, unit_columns: tuple[str, ...]
) -> None:
    """Raise if any multi-dim unit column value contains the composite separator."""
    if len(unit_columns) <= 1:
        return
    for col in unit_columns:
        vals = df[col].cast(nw.String).unique().to_list()
        bad = sorted({v for v in vals if v is not None and _SEPARATOR in v})
        if bad:
            raise ValueError(
                f"Panel unit column {col!r} contains the composite-key separator "
                f"{_SEPARATOR!r} in value(s) {bad[:5]}. Multi-dimensional panels "
                f"join panel['unit'] columns with {_SEPARATOR!r}, so these values "
                "would make distinct units indistinguishable. Recode the column "
                "(e.g. replace the separator) before passing it as a unit column."
            )


def _require_column(df: nw.DataFrame, col: str, label: str) -> None:
    """Raise ``KeyError`` if *col* is absent from *df*."""
    if col not in df.columns:
        raise KeyError(
            f"{label} '{col}' not found in data. "
            f"Available columns: {', '.join(df.columns)}"
        )


def _reject_null_identifiers(df: nw.DataFrame, col: str, label: str) -> None:
    """Raise ``ValueError`` if *col* contains any null/NaN values.

    Null unit or time identifiers break every downstream assumption: they
    cannot be sorted alongside non-null labels (``TypeError`` from Python's
    comparison operators), cannot be meaningfully grouped into a panel row
    count, and cannot be reshaped into a rectangular grid. Reject them here
    with an actionable message rather than letting a ``TypeError`` (or a
    silently wrong panel) surface later.
    """
    null_mask = df[col].is_null()
    n_null = int(null_mask.sum())
    if n_null == 0:
        return
    raise ValueError(
        f"{label} '{col}' contains {n_null} null/NaN value(s). Every row "
        "must have a valid unit and time identifier; drop or fill rows "
        f"with missing '{col}' values before building a panel model."
    )


def _validate_panel_shape(
    df: nw.DataFrame,
    unit_col: str,
    time_col: str,
    unit_labels: list[str],
    *,
    require_rectangular: bool = True,
) -> None:
    """Validate that panel rows form a complete, rectangular (unit x time) grid.

    The scan-based panel compiler (``pathmc/compile.py``) assumes the data
    can be losslessly reshaped to a dense ``(n_times, n_units)`` array via
    ``n_times = len(data) // n_units`` after sorting by ``(unit, time)``.
    That assumption silently breaks -- producing mis-aligned, garbage rows
    with no error -- if the panel is unbalanced, has duplicate ``(unit,
    time)`` rows, or has missing unit/time combinations. This function
    fails loudly with a descriptive error instead.

    The rectangularity requirement belongs to the scan path only. A panel
    model with no temporal dependency (no ``lag()`` term, no ``adstock()``
    transform) takes the row-wise compiler, which indexes rows by unit and
    never reshapes, so it supports unbalanced panels, unequal timepoints and
    repeated ``(unit, time)`` rows. Pass ``require_rectangular=False`` for
    that path: only the empty-panel check then applies.
    """
    n_rows = df.shape[0]
    n_units = len(unit_labels)

    if n_units == 0:
        raise ValueError(
            f"Panel unit column '{unit_col}' has no values; cannot build a "
            "panel model from empty data."
        )

    if not require_rectangular:
        return

    units = df[unit_col].to_list()
    times = df[time_col].to_list()

    # 1. Duplicate (unit, time) rows: reshape cannot represent them.
    pair_counts = Counter(zip(units, times))
    duplicates = sorted(
        (pair for pair, count in pair_counts.items() if count > 1),
        key=lambda p: (str(p[0]), str(p[1])),
    )
    if duplicates:
        shown = ", ".join(f"({u!r}, {t!r})" for u, t in duplicates[:5])
        more = f" (+{len(duplicates) - 5} more)" if len(duplicates) > 5 else ""
        raise ValueError(
            "Panel data has duplicate (unit, time) rows, which cannot be "
            f"reshaped into a rectangular panel: {shown}{more}. Each "
            f"combination of '{unit_col}' and '{time_col}' must appear "
            "exactly once."
        )

    # 2. Balanced panel: every unit must contribute the same row count.
    if n_rows % n_units != 0:
        raise ValueError(
            f"Panel data is unbalanced: {n_rows} row(s) do not divide "
            f"evenly across {n_units} unit(s) in '{unit_col}'. Every unit "
            "must have the same number of time observations. Found row "
            f"counts per unit: {
                dict(sorted(Counter(units).items(), key=lambda kv: str(kv[0])))
            }."
        )
    n_times = n_rows // n_units

    unit_row_counts = Counter(units)
    unbalanced_units = {
        unit: count for unit, count in unit_row_counts.items() if count != n_times
    }
    if unbalanced_units:
        raise ValueError(
            f"Panel data is unbalanced: expected {n_times} observations per "
            f"unit (based on {n_rows} total rows / {n_units} units), but "
            f"the following units have a different count: {unbalanced_units}. "
            "Ragged or missing panel rows are not supported; every unit "
            "must be observed at every timepoint."
        )

    # 3. Every unit must be observed at exactly the same set of timepoints,
    # in the same order once sorted -- otherwise column position within
    # the reshaped (n_times, n_units) array would refer to different
    # timepoints for different units.
    expected_times = sorted(set(times))
    if len(expected_times) != n_times:
        raise ValueError(
            f"Panel data is not rectangular: found {len(expected_times)} "
            f"distinct value(s) of '{time_col}' but {n_times} observations "
            "per unit. Every unit must be observed at exactly the same set "
            "of timepoints."
        )

    times_by_unit: dict[object, list] = {}
    for u, t in zip(units, times):
        times_by_unit.setdefault(u, []).append(t)

    mismatched = []
    for unit, unit_times in times_by_unit.items():
        if sorted(unit_times) != expected_times:
            mismatched.append(unit)
    if mismatched:
        raise ValueError(
            "Panel data is not rectangular: the following unit(s) are not "
            f"observed at the same timepoints as the rest of the panel: "
            f"{sorted(mismatched, key=str)}. Every unit must share an "
            f"identical set of '{time_col}' values."
        )


def build_panel_info(
    df: nw.DataFrame,
    panel: dict[str, str],
    *,
    require_rectangular: bool = True,
) -> PanelInfo:
    """Build panel metadata from data and panel specification.

    Parameters
    ----------
    df : nw.DataFrame
        Panel data.
    panel : dict[str, Any]
        Must contain ``"unit"`` and ``"time"`` keys. ``"unit"`` may be
        a single column name or a list of columns forming a composite
        unit key (multi-dimensional panel).
    require_rectangular : bool
        Whether the data must form a dense ``(unit x time)`` grid. True for
        models that compile to the temporal scan (any ``lag()`` term or
        ``adstock()`` transform), which reshapes the rows. False for
        non-temporal panel models, which take the row-wise compiler and
        place no shape constraint beyond a non-empty unit column.

    Returns
    -------
    PanelInfo
        Panel metadata for use by compiler and simulator. For
        multi-dimensional panels call :func:`attach_composite_unit` to
        add the derived composite key column (unit columns joined with
        ``"|"``, named in ``PanelInfo.unit``) to the working frame before
        compiling; all downstream unit indexing reads that column.

    Raises
    ------
    ValueError
        If any unit/time column contains null/NaN values, if the unit
        specification is empty, if the derived composite key collides with
        an existing column, or -- when *require_rectangular* is True --
        if the panel is unbalanced, ragged, has duplicate ``(unit, time)``
        rows, or units do not share an identical set of timepoints.

    """
    unit_spec: str | list[str] | tuple[str, ...] = panel["unit"]
    time_col = panel["time"]
    if isinstance(unit_spec, (list, tuple)):
        if not unit_spec:
            raise ValueError(
                "panel['unit'] must name at least one column, got an "
                "empty list. Example: panel={'unit': ['geo', 'brand'], "
                "'time': 'week'}."
            )
        unit_columns = tuple(unit_spec)
    else:
        unit_columns = (unit_spec,)

    for col in (*unit_columns, time_col):
        _require_column(df, col, "Panel column")

    _reject_separator_in_unit_values(df, unit_columns)

    if len(unit_columns) == 1:
        unit_col = unit_columns[0]
    else:
        unit_col = _SEPARATOR.join(unit_columns)
        if unit_col in df.columns:
            raise ValueError(
                f"The derived composite unit key {unit_col!r} collides with "
                f"an existing column. Rename either the column or the unit "
                "columns passed via panel['unit']."
            )
    # Validate on a local copy that carries the derived composite key;
    # callers materialize it in their working frame via
    # ``attach_composite_unit``.
    work = attach_composite_unit(
        df,
        PanelInfo(
            unit=unit_col,
            time=time_col,
            unit_labels=[],
            unit_columns=unit_columns,
        ),
    )
    _reject_null_identifiers(work, unit_col, "Panel unit column")
    _reject_null_identifiers(work, time_col, "Panel time column")
    unit_labels = sorted(work[unit_col].unique().to_list())
    _validate_panel_shape(
        work,
        unit_col,
        time_col,
        unit_labels,
        require_rectangular=require_rectangular,
    )
    return PanelInfo(
        unit=unit_col,
        time=time_col,
        unit_labels=unit_labels,
        unit_columns=unit_columns,
    )


def panel_row_order(data: nw.DataFrame, panel_info: PanelInfo) -> np.ndarray:
    """Row positions of *data* sorted by unit, then by time.

    Sorts by label value, the order of ``PanelInfo.unit_labels`` and of the
    scan's time values. A dataframe sort is not equivalent: it puts a
    categorical column in category order, which can be any order.
    """

    def ranks(col: str) -> np.ndarray:
        values = data[col].to_list()
        rank = {label: i for i, label in enumerate(sorted(set(values)))}
        return np.array([rank[value] for value in values], dtype=np.int64)

    # lexsort takes the primary key last.
    return np.lexsort((ranks(panel_info.time), ranks(panel_info.unit)))


def attach_composite_unit(df: nw.DataFrame, panel_info: PanelInfo) -> nw.DataFrame:
    """Add the derived composite unit key column to *df* when needed.

    Multi-dimensional panels (``panel={"unit": ["geo", "brand"], ...}``)
    index units by a composite key column (unit columns joined with
    ``"|"``) that all
    downstream unit indexing reads; single-column panels are returned
    unchanged.
    """
    if not panel_info.is_multi_dim:
        return df
    return df.with_columns(
        _composite_unit_column(df, panel_info.unit_columns).alias(panel_info.unit)
    )


def drop_composite_unit(df: nw.DataFrame, panel_info: PanelInfo | None) -> nw.DataFrame:
    """Remove the derived composite unit key so the frame matches the user's columns.

    :func:`attach_composite_unit` adds this column for internal indexing.
    Public returns (``simulate()``) must drop it so the result can be
    passed back to :func:`pathmc.model` without colliding with the
    derived key.
    """
    if panel_info is None or not panel_info.is_multi_dim:
        return df
    if panel_info.unit not in df.columns:
        return df
    return df.drop(panel_info.unit)


def _composite_unit_column(
    df: nw.DataFrame, unit_columns: tuple[str, ...]
) -> nw.Series:
    """Join the unit columns row-wise into one composite-key series."""
    keys = df[unit_columns[0]].cast(nw.String)
    for col in unit_columns[1:]:
        keys = keys + _SEPARATOR + df[col].cast(nw.String)
    return keys


def _business_observed_frame(
    data: nw.DataFrame, scaling_factors: Any | None
) -> nw.DataFrame:
    """Return *data* with fitted columns restored to business units.

    ``do()`` stores the estimation frame in internal units. The observed
    overlay has to be aggregated after that conversion: averaging first and
    then multiplying by one factor drops per-unit divisors.
    """
    if scaling_factors is None or not getattr(scaling_factors, "factors", None):
        return data
    columns = scaling_factors.columns_present_in(data.columns)
    if not columns:
        return data
    from pathmc.scaling import ScaleContext

    return scaling_factors.to_business(
        data,
        kind="outcome",
        dims=ScaleContext(columns=tuple(columns)),
    )


def observed_means_by_time(
    data: nw.DataFrame,
    panel_info: PanelInfo,
    time_index: np.ndarray,
    variables: list[str],
    scaling_factors: Any | None = None,
) -> dict[str, np.ndarray]:
    """Unit-mean observed series per time step, aligned to *time_index*.

    When *scaling_factors* is given, each fitted column is converted from the
    model's internal scale back to business units before the unit mean. A
    plot that overlays this series on a ``do()`` trajectory then compares
    like with like: both are business units, including when divisors differ
    by unit.

    Parameters
    ----------
    data : nw.DataFrame
        Panel data used to fit the model. Scaled models store this frame in
        internal units.
    panel_info : PanelInfo
        Panel column metadata.
    time_index : np.ndarray
        Time labels in the order used by panel ``do(simulate_over="time")``.
    variables : list[str]
        Variables to aggregate (ignored when absent from *data*).
    scaling_factors : ScalingFactors | None
        Fitted scale factors. ``None`` leaves *data* unchanged.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from variable name to a length-``n_times`` mean array, in
        business units when *scaling_factors* is given.
    """
    source = _business_observed_frame(data, scaling_factors)
    time_col = panel_info.time
    result: dict[str, np.ndarray] = {}
    for var in variables:
        if var not in source.columns:
            continue
        means: list[float] = []
        for t in time_index:
            mask = source[time_col] == t
            col = source.filter(mask)[var].to_numpy()
            arr = np.asarray(col, dtype=float)
            means.append(float(np.nanmean(arr)) if arr.size else float("nan"))
        result[var] = np.asarray(means, dtype=float)
    return result


@dataclass(frozen=True)
class InitialBaseline:
    """Pre-sample lag states used by a compiled panel model, in model units.

    ``explicit`` is True when the caller passed ``initial=``. Otherwise the
    values are the legacy fill. An endogenous base uses that unit's first
    observed value. An exogenous base uses a ``<variable>_lag1`` column
    when present, else the first observed row, else zeros. ``values``
    maps each observed lag base to a ``(unit,)`` array in fitted
    ``unit_labels`` order. These states sit immediately before the first
    fitted time; they are not an extra outcome period.
    """

    explicit: bool
    values: Mapping[str, xr.DataArray]


def _as_finite_number(value: Any, *, where: str) -> float:
    """Return *value* as a finite float, or raise an actionable error."""
    if isinstance(value, bool) or (
        isinstance(value, np.generic) and np.dtype(type(value)).kind == "b"
    ):
        raise ValueError(
            f"{where} is a boolean. Pass a finite number, not True or False."
        )
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError(
                f"{where} is {value!r}, not a finite number. "
                "Pass a finite numeric pre-sample state."
            )
        return number
    raise ValueError(
        f"{where} must be a finite number or a mapping of unit labels to "
        f"finite numbers, not {type(value).__name__}. "
        "Example: {'plot_1': 0.2, 'plot_2': -0.1}."
    )


def _unit_alignment_frame(data: nw.DataFrame, panel_info: PanelInfo) -> nw.DataFrame:
    """One row per fitted unit, in ``unit_labels`` order, for scale alignment."""
    frames = []
    unit_col = panel_info.unit
    for label in panel_info.unit_labels:
        rows = data.filter(nw.col(unit_col) == label)
        if rows.shape[0] == 0:
            raise ValueError(
                f"Cannot align initial= to unit {label!r}: it is missing from "
                "the panel data. Supply data that contains every fitted unit."
            )
        frames.append(rows.head(1))
    # Keep the stable-v1 boundary explicit across Narwhals typing versions.
    aligned = nw.concat(frames)
    assert isinstance(aligned, nw.DataFrame)
    return aligned


def normalize_initial_states(
    initial: Mapping[str, Any],
    *,
    required: Sequence[str],
    unit_labels: Sequence[str],
    data: nw.DataFrame,
    panel_info: PanelInfo,
    scaling_factors: Any | None = None,
    kinds: Mapping[str, str] | None = None,
    latent: Sequence[str] = (),
) -> dict[str, xr.DataArray]:
    """Scale business-unit pre-sample states onto model units.

    *required* is the exact key set. A policy planner may extend it beyond
    the structural lag bases; partial and unknown maps are rejected so an
    explicit baseline is never mixed with a legacy fill. Latent lag bases
    stay on their ``init_{variable}`` prior. Returned arrays use
    ``unit_labels`` order and a ``unit`` coordinate.
    """
    if not isinstance(initial, Mapping):
        raise ValueError(
            "initial= must be a mapping of lag-base names to pre-sample "
            f"states, not {type(initial).__name__}. "
            "Example: {'stress': {'plot_1': 0.2, 'plot_2': -0.1}, 'water': 0.0}."
        )
    required_set = set(required)
    latent_hits = sorted(set(initial) & set(latent))
    if latent_hits:
        names = ", ".join(repr(name) for name in latent_hits)
        priors = ", ".join(f"init_{name}" for name in latent_hits)
        raise ValueError(
            f"initial= cannot set latent lag base(s) {names}. "
            f"Set the {priors} prior instead, and pass only observed lag "
            f"bases ({', '.join(repr(name) for name in required)})."
        )
    missing = sorted(required_set - set(initial))
    extra = sorted(set(initial) - required_set)
    if missing or extra:
        raise ValueError(
            "initial= must cover exactly the observed lag bases "
            f"({', '.join(repr(name) for name in required)}). "
            f"Missing {missing or 'none'}; unknown {extra or 'none'}. "
            "Partial maps are not mixed with inferred baselines. Use the "
            "base variable named by lag(), not a generated column name."
        )
    if scaling_factors is not None and any(
        scaling_factors.has_factor(name) for name in required
    ):
        unit_frame = _unit_alignment_frame(data, panel_info)
    else:
        unit_frame = None
    kind_map = kinds or {}
    out: dict[str, xr.DataArray] = {}
    for name in required:
        raw = initial[name]
        where = f"initial[{name!r}]"
        if isinstance(raw, Mapping):
            missing_labels = [label for label in unit_labels if label not in raw]
            extra_labels = [key for key in raw if key not in unit_labels]
            if missing_labels or extra_labels:
                raise ValueError(
                    f"{where} must contain exactly the fitted unit labels "
                    f"{list(unit_labels)}. Missing {missing_labels or 'none'}; "
                    f"unknown {extra_labels or 'none'}. Align by label, not "
                    "by row position."
                )
            numbers = [
                _as_finite_number(raw[label], where=f"{where}[{label!r}]")
                for label in unit_labels
            ]
            array = np.asarray(numbers, dtype=float)
        else:
            array = np.full(
                len(unit_labels),
                _as_finite_number(raw, where=where),
                dtype=float,
            )
        if (
            scaling_factors is not None
            and unit_frame is not None
            and scaling_factors.has_factor(name)
        ):
            from pathmc.scaling import ScaleContext

            converted = scaling_factors.to_internal(
                array,
                kind=kind_map.get(name, "regressor"),
                dims=ScaleContext(term=name, data=unit_frame),
            )
            array = np.asarray(converted, dtype=float).copy()
        out[name] = xr.DataArray(
            array,
            dims=("unit",),
            coords={"unit": list(unit_labels)},
        )
    return out


def freeze_baseline(
    *,
    explicit: bool,
    values: Mapping[str, xr.DataArray],
) -> InitialBaseline:
    """Copy *values* into an immutable baseline record."""
    frozen = {
        name: xr.DataArray(
            np.array(value.values, dtype=float, copy=True),
            dims=("unit",),
            coords={"unit": list(value.coords["unit"].values)},
        )
        for name, value in values.items()
    }
    return InitialBaseline(explicit=explicit, values=MappingProxyType(frozen))
