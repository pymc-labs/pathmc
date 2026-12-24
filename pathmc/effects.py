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
"""Labeled coefficient extraction and defined parameter evaluation.

Provides the logic behind ``PathModel.effects_summary()`` and
``PathModel.effect(path)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set

import re
import warnings
from dataclasses import dataclass
from typing import Literal

import narwhals.stable.v1 as nw
import numpy as np
import pandas as pd
import xarray as xr

from pathmc.compile import predictor_coordinate
from pathmc.idata import DEFAULT_HDI_PROB, hdi, hdi_label
from pathmc.parse import (
    Regression,
    Spec,
    Term,
    _reject_defined_param_label_collisions,
)
from pathmc.reprs import ReprSpec, ResultReprMixin
from pathmc.scaling import ScaleContext, ScalingFactors

__all__ = ["EffectResult"]


def _stack_samples(var) -> np.ndarray:
    """Stack chain and draw. Keep later axes (for example ``unit``)."""
    arr = np.asarray(var)
    if arr.ndim < 2:
        return arr.reshape(-1)
    return arr.reshape(-1, *arr.shape[2:])


def _broadcast_samples(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Multiply draws that share a leading sample axis, broadcasting the rest."""
    left = np.asarray(left)
    right = np.asarray(right)
    while left.ndim < right.ndim:
        left = left[..., None]
    while right.ndim < left.ndim:
        right = right[..., None]
    return left * right


def _population_slope_addition(
    idata: xr.DataTree,
    lhs: str,
    variable: str,
) -> tuple[np.ndarray | None, str | None]:
    """Additive population slope for one edge, if the compiler emitted one.

    Random slopes enter the linear predictor as ``slope_{lhs}_{var}[unit] * x``
    on top of the flat coefficient. The population structural coefficient is
    that flat coefficient plus ``mu_slope_{lhs}_{var}``. When the hierarchical
    mean is absent, the addition is the mean of the unit slopes and the
    returned warning says so.
    """
    from pathmc.idata import posterior

    post = posterior(idata)
    mu_name = f"mu_slope_{lhs}_{variable}"
    slope_name = f"slope_{lhs}_{variable}"
    if mu_name in post:
        return np.asarray(post[mu_name]).reshape(-1), None
    if slope_name not in post:
        return None, None
    slope = post[slope_name]
    extra = [dim for dim in slope.dims if dim not in ("chain", "draw")]
    reduced = slope.mean(dim=extra) if extra else slope
    warning = (
        f"Edge '{variable} -> {lhs}' has unit slopes '{slope_name}' but no "
        f"hierarchical mean '{mu_name}'. effect() adds the mean of those "
        f"unit slopes to the flat coefficient. That value is the mean across "
        f"units, not a unit-specific effect."
    )
    return np.asarray(reduced).reshape(-1), warning


def _add_sample_vector(draws: np.ndarray, addition: np.ndarray) -> np.ndarray:
    """Add a per-draw vector on the leading sample axis. Do not add a unit axis."""
    draws = np.asarray(draws, dtype=float)
    addition = np.asarray(addition, dtype=float).reshape(-1)
    if draws.ndim == 0:
        return draws + addition
    if draws.shape[0] == 1 and addition.shape[0] != 1:
        draws = np.broadcast_to(
            draws, (addition.shape[0],) + tuple(draws.shape[1:])
        ).copy()
    elif addition.shape[0] == 1 and draws.shape[0] != 1:
        addition = np.broadcast_to(addition, (draws.shape[0],))
    extra = (1,) * (draws.ndim - 1)
    return draws + addition.reshape((-1,) + extra)


class _SampleDraws(np.ndarray):
    """Posterior draws whose arithmetic broadcasts extra axes after samples."""

    def __new__(cls, array):
        return np.asarray(array).view(cls)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__":
            return NotImplemented
        arrays = []
        for item in inputs:
            if isinstance(item, (np.ndarray, float, int, np.generic)):
                arrays.append(np.asarray(item))
            else:
                return NotImplemented
        nd = max((arr.ndim for arr in arrays), default=0)
        aligned = []
        for arr in arrays:
            if arr.ndim == 0:
                aligned.append(arr)
                continue
            while arr.ndim < nd:
                arr = arr[..., None]
            aligned.append(arr)
        result = getattr(ufunc, method)(*aligned, **kwargs)
        if isinstance(result, np.ndarray):
            return result.view(_SampleDraws)
        return result


def _is_compiled_by_var_edge(post, variable: str, *, fixed: bool) -> bool:
    """True when ``beta_{variable}`` is the compiler's per-cell replacement.

    A same-named RV from another equation (``beta_M`` on ``M ~ X``) is not
    that replacement. ``by_var`` emits ``beta_{variable}`` with a ``unit`` dim
    and only for a free coefficient.
    """
    if fixed:
        return False
    beta_var = f"beta_{variable}"
    if beta_var not in post:
        return False
    return "unit" in post[beta_var].dims


SignAnchors = Mapping[str, Set[str]]
"""Indicator to the unit-variance factors whose sign its loading carries."""


@dataclass(frozen=True)
class CoefficientSource:
    """Where the reported draws of one regression term live.

    Attributes
    ----------
    kind : {"fixed", "flat", "dedicated"}
        ``"fixed"``: a value written in the spec. ``"flat"``: an entry of
        ``beta_{lhs}`` along ``{lhs}_predictors`` (or a ``by_var`` term's own
        ``beta_{variable}``). ``"dedicated"``: a variable of its own, such as
        a unit-variance factor's sign-anchor loading ``lambda_marker_{F}``.
    lhs, variable : str
        The term's equation and predictor.
    coordinate : str | None
        The ``{lhs}_predictors`` label of a flat term.
    value : float | None
        The value of a fixed term.
    name : str | None
        The posterior variable of a dedicated term.
    """

    kind: Literal["fixed", "flat", "dedicated"]
    lhs: str
    variable: str
    coordinate: str | None = None
    value: float | None = None
    name: str | None = None


def coefficient_source(
    reg: Regression, term: Term, sign_anchors: SignAnchors | None = None
) -> CoefficientSource:
    """Locate the reported draws of *term* in *reg*'s equation.

    Every reader of coefficient draws (labels, path products, effect
    summaries and the SEM parameter table) goes through this, so they agree
    on where each coefficient lives. *sign_anchors* comes from the model's
    resolved measurement description; it is empty for path models.
    """
    if term.variable in (sign_anchors or {}).get(reg.lhs, ()):
        return CoefficientSource(
            "dedicated", reg.lhs, term.variable, name=f"lambda_marker_{term.variable}"
        )
    if term.fixed_value is not None:
        return CoefficientSource(
            "fixed", reg.lhs, term.variable, value=float(term.fixed_value)
        )
    return CoefficientSource(
        "flat", reg.lhs, term.variable, coordinate=predictor_coordinate(reg, term)
    )


def coefficient_draws(post: xr.Dataset, source: CoefficientSource) -> np.ndarray:
    """Draws of *source*, shaped ``(chain, draw, ...)``.

    A ``by_var`` predictor is compiled as its own ``beta_{variable}`` RV and
    removed from the flat ``beta_{lhs}`` vector. Read that RV. Do not index a
    ``beta_{lhs}`` entry the compiler dropped, and do not treat an unrelated
    ``beta_{variable}`` as this edge.
    """
    if source.kind == "dedicated":
        assert source.name is not None
        return np.asarray(post[source.name].to_numpy(), dtype=float)
    if source.kind == "fixed":
        assert source.value is not None
        shape = (int(post.sizes["chain"]), int(post.sizes["draw"]))
        return np.full(shape, source.value)
    coord = source.variable if source.coordinate is None else source.coordinate
    beta_lhs = f"beta_{source.lhs}"
    coord_name = f"{source.lhs}_predictors"
    kept_in_flat = False
    if beta_lhs in post:
        beta = post[beta_lhs]
        if coord_name in beta.coords:
            kept_in_flat = coord in np.asarray(beta.coords[coord_name])
    if not kept_in_flat and _is_compiled_by_var_edge(
        post, source.variable, fixed=False
    ):
        return np.asarray(post[f"beta_{source.variable}"].to_numpy())
    return np.asarray(post[beta_lhs].sel({coord_name: coord}).to_numpy())


def _term_draws(
    idata: xr.DataTree,
    reg: Regression,
    term: Term,
    sign_anchors: SignAnchors | None,
) -> np.ndarray:
    """Flattened draws of one term, read through :func:`coefficient_source`."""
    from pathmc.idata import posterior

    source = coefficient_source(reg, term, sign_anchors)
    return _stack_samples(coefficient_draws(posterior(idata), source))


def _has_labeled_terms(spec: Spec) -> bool:
    """Check whether any regression term has a user-supplied label."""
    return any(term.label is not None for reg in spec.regressions for term in reg.terms)


def _interacting_vars(reg) -> set[str]:
    """Variables that participate in any interaction term of a regression."""
    interacting: set[str] = set()
    for t in reg.terms:
        if t.interaction_of is not None:
            interacting.update(t.interaction_of)
    return interacting


def _unmatched_edge_error(
    source: str, target: str, terms: Sequence[Term]
) -> ValueError:
    """Error when ``source -> target`` has no main-effect term.

    If ``graph()`` draws that edge only because ``source`` is a constituent
    of an interaction, name those interaction terms. Do not claim the edge
    is absent. A genuinely missing edge keeps the ``No direct edge`` message.
    """
    interactions = [
        term
        for term in terms
        if term.interaction_of is not None and source in term.interaction_of
    ]
    if not interactions:
        return ValueError(
            f"No direct edge from '{source}' to '{target}' in the model. "
            f"Check the path specification."
        )
    names = ", ".join(repr(term.variable) for term in interactions)
    noun = "term" if len(interactions) == 1 else "terms"
    example = interactions[0].variable
    return ValueError(
        f"'{source} -> {target}' is drawn because of interaction {noun} {names}, "
        f"not a main-effect coefficient of '{source}'. "
        f"Request the interaction term, for example '{example} -> {target}'."
    )


def _interaction_affected_labels(spec: Spec) -> dict[str, str]:
    """Map label -> ``"source -> target"`` for labeled main-effect terms whose
    edge also carries an interaction term involving the same source variable.

    A defined parameter (or path effect) built from such a label reports only
    the linear coefficient and silently omits the interaction's contribution
    to the true, state-dependent marginal effect.
    """
    affected: dict[str, str] = {}
    for reg in spec.regressions:
        interacting = _interacting_vars(reg)
        if not interacting:
            continue
        for t in reg.terms:
            if (
                t.label is not None
                and t.interaction_of is None
                and t.variable in interacting
            ):
                affected[t.label] = f"{t.variable} -> {reg.lhs}"
    return affected


_INTERACTION_DEFINED_PARAM_WARNING = (
    "Defined parameter '{name} := {expression}' uses coefficient(s) ({labels}) "
    "from edge(s) ({edges}) whose regression also has an interaction term "
    "involving the same source variable. compute_path_effect()-style path "
    "multiplication only captures the linear (main-effect) coefficient, so "
    "'{name}' silently omits the interaction's contribution to the true "
    "(state-dependent) marginal effect."
)


@dataclass(repr=False)
class EffectResult(ResultReprMixin):
    """Posterior draws for a labeled or path-based effect."""

    name: str
    draws: np.ndarray

    @property
    def mean(self) -> float:
        """Posterior mean of the effect."""
        return float(np.mean(self.draws))

    @property
    def sd(self) -> float:
        """Posterior standard deviation of the effect."""
        return float(np.std(self.draws))

    @property
    def prob_gt_zero(self) -> float:
        """Posterior probability that the effect is greater than zero."""
        return float(np.mean(self.draws > 0))

    def hdi(self, prob: float = DEFAULT_HDI_PROB) -> np.ndarray:
        """Highest density interval for the effect."""
        return hdi(np.asarray(self.draws).reshape(-1), prob=prob)

    def _repr_compact(self) -> str:
        lo, hi = self.hdi()
        label = hdi_label()
        return (
            f"EffectResult('{self.name}', "
            f"mean={self.mean:.4f}, {label}=[{lo:.4f}, {hi:.4f}])"
        )

    def _repr_spec(self) -> ReprSpec:
        lo, hi = self.hdi()
        n = int(np.asarray(self.draws).size)
        label = hdi_label()
        return ReprSpec(
            title=f"EffectResult — {self.name}",
            rows=[
                ["Mean", f"{self.mean:.4f}"],
                ["SD", f"{self.sd:.4f}"],
                [label, f"[{lo:.4f}, {hi:.4f}]"],
                ["P(> 0)", f"{self.prob_gt_zero:.4f}"],
                ["Draws", str(n)],
            ],
            footer="Methods: .hdi() &nbsp;·&nbsp; Attributes: .mean .sd .prob_gt_zero .draws",
        )


def extract_labeled_draws(
    spec: Spec,
    idata: xr.DataTree,
    sign_anchors: SignAnchors | None = None,
) -> dict[str, np.ndarray]:
    """Extract posterior draws for all labeled coefficients.

    Parameters
    ----------
    spec : Spec
        Parsed model specification with labeled terms.
    idata : xarray.DataTree
        Posterior samples from MCMC.
    sign_anchors : Mapping[str, Set[str]] | None
        A measurement model's sign anchors (see :func:`coefficient_source`).

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from label name to flattened posterior draws.
    """
    labeled_draws: dict[str, np.ndarray] = {}
    for reg in spec.regressions:
        for term in reg.terms:
            if term.label is not None:
                labeled_draws[term.label] = _term_draws(idata, reg, term, sign_anchors)
    return labeled_draws


def evaluate_defined_params(
    spec: Spec,
    labeled_draws: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Evaluate ``:=`` expressions over posterior draws.

    Parameters
    ----------
    spec : Spec
        Parsed model specification containing defined parameter expressions.
    labeled_draws : dict[str, np.ndarray]
        Posterior draws for labeled coefficients.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from defined parameter name to computed draws.
    """
    defined_draws: dict[str, np.ndarray] = {}
    affected_labels = _interaction_affected_labels(spec)
    affected_names = set(affected_labels)

    for dp in spec.defined_params:
        namespace: dict = {k: _SampleDraws(v) for k, v in labeled_draws.items()}
        namespace.update({k: _SampleDraws(v) for k, v in defined_draws.items()})
        namespace["__builtins__"] = {}

        tokens = set(re.findall(r"[A-Za-z_]\w*", dp.expression))
        used_affected = sorted(tokens & affected_names)
        if used_affected:
            edges = sorted({
                affected_labels[name]
                for name in used_affected
                if name in affected_labels
            })
            warnings.warn(
                _INTERACTION_DEFINED_PARAM_WARNING.format(
                    name=dp.name,
                    expression=dp.expression,
                    labels=", ".join(used_affected),
                    edges=", ".join(edges) if edges else "unknown",
                ),
                UserWarning,
                stacklevel=2,
            )
            affected_names.add(dp.name)

        draws = eval(dp.expression, namespace)  # noqa: S307
        defined_draws[dp.name] = np.asarray(draws)

    return defined_draws


def _term_coefficient_scale(
    term: Term,
    outcome: str,
    scaling_factors: ScalingFactors,
    data: nw.DataFrame,
) -> float:
    """Internal-to-business multiplier for one regression coefficient.

    Linear and adstock terms use ``f_out / f_pred``. Unitless regressors
    (logistic saturation, HSGP) use ``f_out`` alone. Interactions use
    ``f_out / prod(f_pred_i)``.
    """
    return float(
        scaling_factors.to_business(
            1.0,
            kind="coefficient",
            dims=ScaleContext(term=term, outcome=outcome, data=data),
        )
    )


def _labeled_coef_business_scale(
    spec: Spec,
    label: str,
    scaling_factors: ScalingFactors,
    data: nw.DataFrame,
) -> float:
    """Map a labeled coefficient from internal to business units."""
    for reg in spec.regressions:
        for term in reg.terms:
            if term.label != label:
                continue
            return _term_coefficient_scale(term, reg.lhs, scaling_factors, data)
    return 1.0


def build_effects_summary(
    spec: Spec,
    idata: xr.DataTree,
    scaling_factors: ScalingFactors | None = None,
    data: nw.DataFrame | None = None,
    sign_anchors: SignAnchors | None = None,
) -> pd.DataFrame:
    """Build a summary DataFrame of labeled coefficients and defined parameters.

    Parameters
    ----------
    spec : Spec
        Parsed model specification.
    idata : xarray.DataTree
        Posterior samples.

    Returns
    -------
    pd.DataFrame
        Summary with mean, sd, hdi_3%, hdi_97% for each effect.

    Raises
    ------
    DuplicateEquationError
        If a defined parameter uses a coefficient label's name. The defined
        parameter must not replace that label in the summary.
    """
    _reject_defined_param_label_collisions(spec)
    labeled_draws = extract_labeled_draws(spec, idata, sign_anchors)
    if scaling_factors is not None and data is not None:
        converted: dict[str, np.ndarray] = {}
        for reg in spec.regressions:
            for term in reg.terms:
                if term.label is None or term.label not in labeled_draws:
                    continue
                converted[term.label] = np.asarray(
                    scaling_factors.to_business(
                        labeled_draws[term.label],
                        kind="coefficient",
                        dims=ScaleContext(term=term, outcome=reg.lhs, data=data),
                    )
                )
        labeled_draws = converted
    defined_draws = evaluate_defined_params(spec, labeled_draws)

    all_draws = {**labeled_draws, **defined_draws}

    rows = []
    for name, draws in all_draws.items():
        interval = hdi(np.asarray(draws).reshape(-1))
        rows.append({
            "name": name,
            "mean": float(np.mean(draws)),
            "sd": float(np.std(draws)),
            "hdi_3%": float(interval[0]),
            "hdi_97%": float(interval[1]),
        })

    if not rows:
        return pd.DataFrame(columns=["mean", "sd", "hdi_3%", "hdi_97%"]).rename_axis(
            "name"
        )
    return pd.DataFrame(rows).set_index("name")


_NON_GAUSSIAN_FAMILIES = frozenset({"bernoulli", "poisson", "negbinomial"})


def _observed_sd(
    data: nw.DataFrame,
    column: str,
    scaling_factors: ScalingFactors | None,
) -> float | None:
    """Sample SD of *column* on the data the caller passed.

    Unscaled columns keep the frame's own SD. Scaled columns are mapped
    back to business units first, so a heterogeneous divisor is not
    replaced by the SD of the internally divided column.
    """
    if scaling_factors is not None and scaling_factors.has_factor(column):
        observed = np.asarray(
            scaling_factors.to_business(
                np.asarray(data[column].to_numpy(), dtype=float),
                kind="outcome",
                dims=ScaleContext(term=column, data=data),
            ),
            dtype=float,
        )
        sd = pd.Series(observed).std()
    else:
        sd = data[column].std()
    if sd is None or not np.isfinite(float(sd)) or float(sd) == 0:
        return None
    return float(sd)


def _is_binary_01(column: nw.Series) -> bool:
    """Return whether observed values are only 0 and 1.

    STDYX for a 0/1 column depends on the base rate, not the scale of the
    effect, so those predictors are skipped. Non-numeric values are not
    treated as binary here.
    """
    values = column.drop_nulls().unique().to_list()
    if not values:
        return False
    observed: set[float] = set()
    for value in values:
        if isinstance(value, bool):
            observed.add(float(value))
            continue
        if isinstance(value, (int, float, np.integer, np.floating)):
            number = float(value)
        else:
            return False
        if not np.isfinite(number):
            return False
        observed.add(number)
    return observed <= {0.0, 1.0}


def _values_are_binary_01(values: np.ndarray, *, atol: float = 0.0) -> bool:
    """Return whether finite observed numbers are only 0 and 1.

    ``atol`` covers a rounding ulp when a channel scale is inverted. It is
    not used for the stored column, so a near-0/1 continuous column is kept.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False
    if atol == 0.0:
        return set(np.unique(finite).tolist()) <= {0.0, 1.0}
    close_0 = np.isclose(finite, 0.0, rtol=0.0, atol=atol)
    close_1 = np.isclose(finite, 1.0, rtol=0.0, atol=atol)
    return bool(np.any(close_0) and np.any(close_1) and np.all(close_0 | close_1))


def _predictor_is_binary_01(
    data: nw.DataFrame,
    variable: str,
    scaling_factors: ScalingFactors | None,
) -> bool:
    """Return whether the predictor is 0/1 in business units.

    Scaled frames store ``value / factor``. Classify the unscaled column so a
    0/1 treatment is still skipped after a channel scale.
    """
    column = data[variable]
    if scaling_factors is not None and scaling_factors.has_factor(variable):
        try:
            business = np.asarray(
                scaling_factors.to_business(
                    np.asarray(column.to_numpy(), dtype=float),
                    kind="regressor",
                    dims=ScaleContext(term=variable, data=data),
                ),
                dtype=float,
            )
        except (TypeError, ValueError):
            return _is_binary_01(column)
        return _values_are_binary_01(business, atol=16 * float(np.spacing(1.0)))
    return _is_binary_01(column)


def build_standardized_effects(
    spec: Spec,
    idata: xr.DataTree,
    data: nw.DataFrame,
    latent: set[str] | None = None,
    families: dict[str, str] | None = None,
    scaling_factors: ScalingFactors | None = None,
    sign_anchors: SignAnchors | None = None,
) -> pd.DataFrame:
    """Compute stdyx-standardized coefficients from posterior draws.

    For each labeled coefficient on edge X -> Y, computes::

        stdyx = coef * sd(X) / sd(Y)

    ``coef`` is the business-unit coefficient (the same scale
    ``effects_summary()`` reports). ``sd(X)`` and ``sd(Y)`` are the
    observed marginal SDs of the data the caller passed, not the SDs of
    internally divided columns. This gives the expected change in Y (in
    SD units) per SD change in X. Edges involving latent variables (no
    observed SD), binary 0/1 predictors, or non-Gaussian outcomes are
    skipped. A 0/1 predictor is skipped because its SD depends on the
    base rate, not the scale of the effect.

    Parameters
    ----------
    spec : Spec
        Parsed model specification with labeled terms.
    idata : xarray.DataTree
        Posterior samples from MCMC.
    data : nw.DataFrame
        Observed data used to compute variable standard deviations.
    latent : set[str] | None
        Latent variable names (skipped for standardization).
    families : dict[str, str] | None
        Per-variable distribution families. Non-Gaussian outcomes are
        skipped with a warning.
    scaling_factors : ScalingFactors | None
        Fitted scale factors. Used only to recover business-unit 0/1 codings.
        The stdyx formula still uses the observed SDs of ``data``.

    Returns
    -------
    pd.DataFrame
        Summary with columns: mean, sd, hdi_3%, hdi_97% of the
        standardized coefficient. Index is the label name.
    """
    if latent is None:
        latent = set()
    if families is None:
        families = {}

    labeled_draws = extract_labeled_draws(spec, idata, sign_anchors)

    skipped_non_gaussian: list[str] = []
    rows = []
    for reg in spec.regressions:
        lhs = reg.lhs
        if lhs in latent or lhs not in data.columns:
            continue
        if families.get(lhs, "gaussian") in _NON_GAUSSIAN_FAMILIES:
            skipped_non_gaussian.append(lhs)
            continue
        sd_y = _observed_sd(data, lhs, scaling_factors)
        if sd_y is None:
            continue

        for term in reg.terms:
            if term.label is None or term.label not in labeled_draws:
                continue

            if term.interaction_of is not None:
                continue

            var = term.variable
            if var in latent or var not in data.columns:
                continue
            # A 0/1 column's SD is the base rate, not a measurement scale.
            # Classify business units so a channel scale does not hide the coding.
            if _predictor_is_binary_01(data, var, scaling_factors):
                continue
            sd_x = _observed_sd(data, var, scaling_factors)
            if sd_x is None:
                continue

            raw_draws = labeled_draws[term.label]
            if scaling_factors is not None:
                raw_draws = np.asarray(
                    scaling_factors.to_business(
                        raw_draws,
                        kind="coefficient",
                        dims=ScaleContext(term=term, outcome=lhs, data=data),
                    )
                )
            std_draws = raw_draws * sd_x / sd_y
            interval = hdi(np.asarray(std_draws).reshape(-1))
            rows.append({
                "name": term.label,
                "predictor": var,
                "outcome": lhs,
                "mean": float(np.mean(std_draws)),
                "sd": float(np.std(std_draws)),
                "hdi_3%": float(interval[0]),
                "hdi_97%": float(interval[1]),
            })

    if skipped_non_gaussian:
        warnings.warn(
            f"standardized() skipped non-Gaussian outcomes {skipped_non_gaussian}. "
            f"STDYX standardization assumes identity-link (Gaussian) models. "
            f"For non-Gaussian families, coefficients are on the link-function "
            f"scale and sd(Y) is not meaningful.",
            UserWarning,
            stacklevel=3,
        )

    if not rows:
        return pd.DataFrame(
            columns=["predictor", "outcome", "mean", "sd", "hdi_3%", "hdi_97%"]
        ).rename_axis("name")
    return pd.DataFrame(rows).set_index("name")


def _guard_non_gaussian_path(
    nodes: list[str],
    families: dict[str, str] | None,
    path: str,
) -> None:
    """Raise if a multi-edge path crosses a non-Gaussian link scale.

    Each edge coefficient lives on the target regression's link scale. The
    product-of-coefficients estimator is only invalid when multiple such
    coefficients are multiplied across edges; a single-edge path has no
    cross-scale product, and the source node's family is irrelevant.
    """
    if not families or len(nodes) < 3:
        return
    targets = nodes[1:]
    bad = [n for n in targets if families.get(n, "gaussian") in _NON_GAUSSIAN_FAMILIES]
    if bad:
        raise NotImplementedError(
            f"effect('{path}') uses the product-of-coefficients method which "
            f"assumes linear structural equations. The following variables have "
            f"non-Gaussian families and coefficients on the link-function scale: "
            f"{bad}. Use do()-based simulation for causal effects involving "
            f"non-linear links."
        )


def compute_path_effect(
    path: str,
    spec: Spec,
    idata: xr.DataTree,
    families: dict[str, str] | None = None,
    scaling_factors: ScalingFactors | None = None,
    data: nw.DataFrame | None = None,
    sign_anchors: SignAnchors | None = None,
) -> EffectResult:
    """Compute the effect along a specified causal path.

    The product-of-coefficients estimator assumes linear structural equations.
    For non-Gaussian families (e.g. Bernoulli, Poisson), coefficients live on
    the link-function scale and their product is not interpretable as a
    mediated effect.

    Each edge's contribution is the linear (main-effect) regression
    coefficient of the source variable on the target, plus the population
    random slope on that edge when the compiler emitted one. A hierarchical
    random slope is ``beta + mu_slope_{outcome}_{predictor}``: the flat
    coefficient plus the hierarchical mean of the additive unit slope. The
    result stays one path coefficient, not a per-unit array. If unit slopes
    are present without ``mu_slope``, the addition is the mean of those unit
    slopes and a ``UserWarning`` says the value is that mean, not a
    unit-specific effect. The path effect is the product of these
    coefficients (Wright's tracing rule). A fixed coefficient is that term
    plus the same population slope when one exists. This is
    exact for linear-Gaussian structural models. If the target's
    regression also contains an interaction term involving the source
    variable (e.g. ``Y ~ b*M + g*M:X``), the interaction's contribution is
    *not* included and the true marginal effect becomes state-dependent
    (a function of the interacting variable's value); a ``UserWarning``
    is raised in that case.

    Parameters
    ----------
    path : str
        Path string like ``"X -> M -> Y"`` specifying the causal pathway.
    spec : Spec
        Parsed model specification.
    idata : xarray.DataTree
        Posterior samples.
    families : dict[str, str] | None
        Per-variable distribution families. Used to guard against
        uninterpretable results for non-Gaussian models.

    Returns
    -------
    EffectResult
        Posterior draws for the path-specific effect.

    Raises
    ------
    ValueError
        If *path* has no ``->``, a node in the path is not endogenous, or an
        edge does not exist.
        If the graph draws the edge only because the source is a constituent
        of an interaction (for example ``Y ~ X:Z`` and ``"X -> Y"``), the
        error names that interaction term instead of claiming the edge is
        absent.
    NotImplementedError
        If a multi-edge path includes a non-Gaussian edge target whose
        coefficient would be multiplied across link scales.
    """
    nodes = [n.strip() for n in path.split("->")]
    if len(nodes) < 2:
        raise ValueError(
            f"effect() takes a path such as 'X -> Y' or 'X -> M -> Y', got "
            f"'{path}'. For a labeled coefficient or a ':=' parameter, read its "
            "row in effects_summary()."
        )
    _guard_non_gaussian_path(nodes, families, path)
    edges = [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]

    reg_by_lhs = {r.lhs: r for r in spec.regressions}
    labeled_draws = extract_labeled_draws(spec, idata, sign_anchors)

    edge_draws: list[np.ndarray] = []
    for source, target in edges:
        if target not in reg_by_lhs:
            raise ValueError(
                f"Variable '{target}' is not endogenous (no regression equation). "
                f"Cannot compute path effect through it."
            )
        reg = reg_by_lhs[target]
        matched_term = None
        for t in reg.terms:
            if t.variable == source:
                matched_term = t
                break

        if matched_term is None:
            raise _unmatched_edge_error(source, target, reg.terms)

        interaction_terms = [
            t
            for t in reg.terms
            if t.interaction_of is not None and source in t.interaction_of
        ]
        if interaction_terms:
            names = ", ".join(t.label or t.variable for t in interaction_terms)
            warnings.warn(
                f"Edge '{source} -> {target}' has interaction term(s) ({names}) "
                f"involving '{source}' on the same regression. compute_path_effect() "
                f"only multiplies the linear (main-effect) coefficient along each edge "
                f"and does not account for interaction terms, so the product of "
                f"edge coefficients along this path will not equal the true "
                f"(state-dependent) marginal effect of the path's source variable "
                f"unless the interacting variable(s) are held at zero. This also means "
                f"a defined parameter such as 'total := direct + indirect' will silently "
                f"omit the interaction's contribution.",
                UserWarning,
                stacklevel=2,
            )

        # A leading fixed term (``1*X``) is not a posterior column. When a
        # later free term shares that variable, select that free column.
        # Selecting the fixed term's coordinate raises KeyError once the
        # two terms no longer share the label ``X``.
        coef_term = matched_term
        if not (matched_term.label is not None and matched_term.label in labeled_draws):
            for term in reg.terms:
                if (
                    term.variable == source
                    and term.fixed_value is None
                    and term.basis is None
                    and term.categorical is None
                ):
                    coef_term = term
                    break
        if coef_term.fixed_value is not None:
            draws = np.asarray([float(coef_term.fixed_value)])
        elif coef_term.label is not None and coef_term.label in labeled_draws:
            draws = labeled_draws[coef_term.label]
        else:
            draws = _term_draws(idata, reg, coef_term, sign_anchors)
        slope_addition, slope_warning = _population_slope_addition(
            idata, target, source
        )
        if slope_addition is not None:
            draws = _add_sample_vector(draws, slope_addition)
        if slope_warning is not None:
            warnings.warn(slope_warning, UserWarning, stacklevel=2)

        if scaling_factors is not None and data is not None:
            draws = np.asarray(
                scaling_factors.to_business(
                    draws,
                    kind="coefficient",
                    dims=ScaleContext(
                        term=coef_term,
                        outcome=target,
                        data=data,
                    ),
                )
            )
        edge_draws.append(draws)

    result_draws = edge_draws[0]
    for d in edge_draws[1:]:
        result_draws = _broadcast_samples(result_draws, d)

    return EffectResult(name=path, draws=result_draws)
