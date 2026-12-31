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
"""Spec-level logic for latent-variable measurement models (``=~``).

A measurement statement ``F =~ y1 + l2*y2 + y3`` is expanded into ordinary
regressions on a latent factor: ``y1 ~ 1*F``, ``y2 ~ l2*F`` and ``y3 ~ F``.
The rest of pathmc (graph, identification, compiler, ``do()``) then sees a
structural model whose factors are latent nodes. This module works from a
:class:`~pathmc.parse.Spec` alone: no data and no PyMC.

Conventions follow lavaan's ``sem()``/``cfa()`` defaults:

- ``identification="marker"`` fixes the first loading of each factor at 1
  unless that indicator is written ``NA*y`` or carries its own fixed value,
  which then sets the scale. Other fixed loadings (``0*y``, ``0.5*y``) are
  constraints and do not change which loading sets the scale.
- ``identification="std_lv"`` fixes factor (disturbance) variances at 1;
  fixed loadings stay constraints.
- Factor regressions have no intercept: latent means are fixed at 0 while
  indicator intercepts are free.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathmc.parse import Measurement, Regression, ResidualCov, Spec, Term

__all__: list[str] = []

IDENTIFICATIONS: tuple[str, ...] = ("marker", "std_lv")


@dataclass(frozen=True)
class MeasurementInfo:
    """Factor structure of a measurement model.

    Attributes
    ----------
    latent_factors : tuple[str, ...]
        Factor names in specification order.
    indicators : dict[str, tuple[str, ...]]
        Indicators of each factor, in specification order. An indicator may
        itself be a factor (second-order model).
    markers : dict[str, str | None]
        The indicator whose fixed loading sets each factor's scale, or
        ``None`` when the factor's variance is fixed at 1 instead
        (``std_lv``, or the first loading freed with ``NA*`` and no other
        loading fixed at a non-zero value).
    """

    latent_factors: tuple[str, ...]
    indicators: dict[str, tuple[str, ...]] = field(default_factory=dict)
    markers: dict[str, str | None] = field(default_factory=dict)

    @property
    def observed_indicators(self) -> set[str]:
        """Indicators that are not themselves factors."""
        names = {ind for inds in self.indicators.values() for ind in inds}
        return names - set(self.latent_factors)


def _check_identification(identification: str) -> None:
    if identification not in IDENTIFICATIONS:
        raise ValueError(
            f"Unknown identification '{identification}'. Use 'marker' (fix "
            "the first loading of each factor at 1) or 'std_lv' (fix factor "
            "variances at 1)."
        )


def measurement_info(spec: Spec, identification: str = "marker") -> MeasurementInfo:
    """Summarize the factors, indicators and scale markers of *spec*."""
    _check_identification(identification)
    indicators: dict[str, tuple[str, ...]] = {}
    markers: dict[str, str | None] = {}
    for m in spec.measurements:
        indicators[m.factor] = tuple(t.variable for t in m.indicators)
        markers[m.factor] = (
            m.marker
            if m.resolved
            else _marker(m.factor, m.indicators, m.free, identification)
        )
    return MeasurementInfo(
        latent_factors=tuple(indicators), indicators=indicators, markers=markers
    )


def _marker(
    factor: str,
    terms: list[Term],
    free: frozenset[str],
    identification: str,
) -> str | None:
    """Return the indicator whose loading sets the scale, by lavaan's rules.

    The first indicator sets the scale (at 1, or at its own fixed value)
    unless it is freed with ``NA*`` or fixed at 0. Then the first loading
    fixed at a non-zero value does. Other fixed loadings are constraints.
    """
    if identification == "std_lv":
        return None
    first = terms[0]
    if first.variable not in free:
        if first.fixed_value is None:
            if first.label is not None:
                raise ValueError(
                    f"The first indicator '{first.variable}' of factor "
                    f"'{factor}' carries the label '{first.label}', but marker "
                    "identification fixes its loading at 1. Write NA*"
                    f"{first.variable} to free it, move the label to another "
                    "indicator, or pass identification='std_lv'."
                )
            return first.variable
        if first.fixed_value != 0:
            return first.variable
    scaled = [t.variable for t in terms if t.fixed_value]
    if scaled:
        return scaled[0]
    if first.variable in free:
        return None
    # The first loading is fixed at 0 and nothing else sets the scale;
    # factor_anchors() reports it.
    return first.variable


def expand_measurements(spec: Spec, identification: str = "marker") -> Spec:
    """Rewrite each ``=~`` statement as regressions on a latent factor.

    The returned spec keeps ``measurements`` for rendering and adds:

    - one loading term per indicator, merged ahead of any regression the
      user wrote for that indicator (marker loadings become ``1*F``);
    - ``has_intercept=False`` on every regression whose outcome is a factor,
      so latent means stay fixed at 0;
    - no residual-variance statements (``y ~~ y``) for indicators or
      factors, since those variances are always free.

    Expansion is idempotent: a loading already present is not added again.

    Parameters
    ----------
    spec : Spec
        Parsed specification, possibly already expanded.
    identification : {"marker", "std_lv"}
        How each factor's scale is fixed.

    Returns
    -------
    Spec
        A new spec; *spec* is not modified.

    Raises
    ------
    ValueError
        If a loading is declared both by ``=~`` and by a regression, or the
        marker indicator carries a label under marker identification.
    NotImplementedError
        If a unit-variance factor (``identification="std_lv"``) has a
        loading fixed at a non-zero value.
    """
    if not spec.measurements:
        return spec
    info = measurement_info(spec, identification)
    factors = set(info.latent_factors)

    loadings: dict[str, list[Term]] = {}
    for m in spec.measurements:
        marker = info.markers[m.factor]
        for term in m.indicators:
            fixed = term.fixed_value
            if fixed is None and term.variable == marker:
                fixed = 1.0
            loadings.setdefault(term.variable, []).append(
                Term(variable=m.factor, label=term.label, fixed_value=fixed)
            )

    regressions: list[Regression] = []
    written = {reg.lhs: reg for reg in spec.regressions}
    order = list(written) + [v for v in loadings if v not in written]
    for lhs in order:
        user = written.get(lhs)
        user_terms = list(user.terms) if user is not None else []
        new_terms: list[Term] = []
        for loading in loadings.get(lhs, []):
            existing = [t for t in user_terms if t.variable == loading.variable]
            if not existing:
                new_terms.append(loading)
            elif existing[0] != loading:
                raise ValueError(
                    f"The loading of '{lhs}' on factor '{loading.variable}' is "
                    f"declared twice, by '{loading.variable} =~ ...' and by a "
                    f"regression '{lhs} ~ ...'. Keep only the '=~' statement."
                )
        has_intercept = user.has_intercept if user is not None else True
        if lhs in factors:
            has_intercept = False
        regressions.append(
            Regression(
                lhs=lhs, terms=new_terms + user_terms, has_intercept=has_intercept
            )
        )

    for m in spec.measurements:
        pinned = [t for t in m.indicators if t.fixed_value]
        if info.markers[m.factor] is None and pinned:
            raise NotImplementedError(
                f"Factor '{m.factor}' has unit variance and the loading of "
                f"'{pinned[0].variable}' fixed at {pinned[0].fixed_value:g}, "
                "which fixes the factor's sign. pathmc cannot yet sample such "
                "a factor reliably: chains can stick in a mode where every "
                "free loading has the wrong sign. Use "
                "identification='marker', where that loading sets the "
                "factor's scale and its variance is estimated, or free the "
                "loading."
            )

    sem_vars = factors | info.observed_indicators
    for rc in spec.residual_covs:
        if rc.var1 == rc.var2 and info.markers.get(rc.var1, "") is None:
            raise ValueError(
                f"'{rc.var1} ~~ {rc.var1}' asks for the variance of factor "
                f"'{rc.var1}', but its variance is fixed at 1 to set its "
                f"scale. Remove the statement, or fix one loading of "
                f"'{rc.var1}' (identification='marker' without NA* on its "
                "first indicator) to estimate the variance."
            )
    # A free variance restated with 'y ~~ y' is redundant, as in lavaan.
    residual_covs: list[ResidualCov] = [
        rc
        for rc in spec.residual_covs
        if not (rc.var1 == rc.var2 and rc.var1 in sem_vars)
    ]
    # Record the resolved scale on the =~ nodes, so expanding again (with any
    # identification) and measurement_info() see the same markers.
    measurements = [
        Measurement(
            factor=m.factor,
            indicators=[
                replace(t, fixed_value=1.0)
                if t.variable == info.markers[m.factor] and t.fixed_value is None
                else t
                for t in m.indicators
            ],
            free=frozenset(
                t.variable
                for t in m.indicators
                if t.variable != info.markers[m.factor] and t.fixed_value is None
            ),
            marker=info.markers[m.factor],
            resolved=True,
        )
        for m in spec.measurements
    ]
    return replace(
        spec,
        regressions=regressions,
        residual_covs=residual_covs,
        measurements=measurements,
    )


def endogenous_factors(spec: Spec) -> set[str]:
    """Factors that are the outcome of a structural or second-order equation.

    Read from the statements as written, so it needs no expansion and does
    not depend on identification: a factor regressed on something
    (``F ~ x``) or measured by a higher-order factor (``G =~ F + ...``).
    """
    factors = {m.factor for m in spec.measurements}
    structural = {reg.lhs for reg in spec.regressions if reg.lhs in factors}
    second_order = {
        t.variable for m in spec.measurements for t in m.indicators
    } & factors
    return structural | second_order


def identification_warnings(spec: Spec, identification: str = "marker") -> list[str]:
    """Return data-free warnings about a measurement model's identification.

    These are necessary-condition heuristics, not proofs:

    - a factor with one indicator is not identified;
    - an exogenous factor with two indicators is identified only through
      its covariance with another factor, a structural path, or an
      observed outcome that is not an indicator;
    - the t-rule: free parameters must not exceed the number of observed
      moments, p(p+1)/2 covariances plus p means. It is checked only when
      every observed variable is an indicator, because observed covariates
      add moments under lavaan's ``fixed.x`` convention.
    """
    if not spec.measurements:
        return []
    expanded = expand_measurements(spec, identification)
    info = measurement_info(expanded)
    factors = set(info.latent_factors)
    endogenous = endogenous_factors(expanded)
    exogenous = factors - endogenous
    structural = {
        reg.lhs: [t.variable for t in reg.terms if t.variable in factors]
        for reg in expanded.regressions
    }
    # A structural path or an observed outcome other than the factor's own
    # indicators supplies the covariances that identify its second loading.
    connected = {
        f
        for f in factors
        if any(
            f in parents
            for lhs, parents in structural.items()
            if lhs in factors or lhs not in info.observed_indicators
        )
    }
    messages: list[str] = []
    for factor in info.latent_factors:
        n = len(info.indicators[factor])
        if n == 1:
            messages.append(
                f"Factor '{factor}' has a single indicator, so its variance "
                "and that indicator's residual variance are not separately "
                "identified. Add indicators or fold the indicator in as an "
                "observed variable."
            )
        elif n == 2 and factor in exogenous and len(exogenous) == 1:
            if factor not in connected:
                messages.append(
                    f"Factor '{factor}' has two indicators and no covariance, "
                    "structural path or observed outcome, so its loading is "
                    "not identified. Add an indicator, or relate it to "
                    "another factor or an observed outcome."
                )

    observed = info.observed_indicators
    all_vars = {t.variable for reg in expanded.regressions for t in reg.terms} | {
        reg.lhs for reg in expanded.regressions
    }
    if all_vars - factors - observed:
        return messages

    p = len(observed)
    moments = p * (p + 1) // 2 + p
    free_loadings = sum(
        1
        for reg in expanded.regressions
        for t in reg.terms
        if t.fixed_value is None and reg.lhs in observed and t.variable in factors
    )
    paths = sum(
        1
        for reg in expanded.regressions
        if reg.lhs in factors
        for t in reg.terms
        if t.fixed_value is None
    )
    n_exo = len(exogenous)
    factor_variances = n_exo * (n_exo + 1) // 2 + len(endogenous)
    # Unit-variance factors (std_lv, or every loading freed with NA*) keep
    # their covariances but not their variances.
    factor_variances -= len(unit_variance_factors(expanded))
    pairs = {
        tuple(sorted((rc.var1, rc.var2)))
        for rc in expanded.residual_covs
        if rc.var1 != rc.var2
    }
    n_free = free_loadings + paths + factor_variances + 2 * p + len(pairs)
    if n_free > moments:
        messages.append(
            f"The model has {n_free} free parameters but only {moments} "
            f"observed moments ({p} indicators), so it is not identified "
            "(t-rule). Fix loadings, drop residual covariances or add "
            "indicators."
        )
    return messages


def sem_variables(spec: Spec) -> set[str]:
    """Factors and their observed indicators: the measurement-model variables."""
    if not spec.measurements:
        return set()
    factors = {m.factor for m in spec.measurements}
    indicators = {t.variable for m in spec.measurements for t in m.indicators}
    return factors | indicators


def path_residual_covs(spec: Spec) -> list[ResidualCov]:
    """``~~`` statements among observed path variables only.

    Covariances that touch a factor or an indicator are pairwise
    measurement-model covariances, not LKJ blocks; see
    :attr:`pathmc.graph.GraphInfo.residual_pairs`.
    """
    sem_vars = sem_variables(spec)
    if not sem_vars:
        return list(spec.residual_covs)
    return [
        rc
        for rc in spec.residual_covs
        if rc.var1 not in sem_vars and rc.var2 not in sem_vars
    ]


def unit_variance_factors(spec: Spec) -> set[str]:
    """Factors whose (disturbance) variance is fixed at 1 to set their scale.

    Read from an expanded spec, which records each factor's scale. This
    covers every factor under ``identification="std_lv"`` (whose fixed
    loadings may only be 0) and a factor whose first loading was freed with
    ``NA*`` while no other loading is fixed at a non-zero value.
    """
    return {f for f, marker in measurement_info(spec).markers.items() if marker is None}


def sign_anchors(spec: Spec) -> dict[str, set[str]]:
    """Indicators whose loading carries the sign of a unit-variance factor.

    With the factor variance fixed at 1, ``(F, loadings)`` and
    ``(-F, -loadings)`` fit equally well. The first free loading is
    reported positive (``lambda_marker_{factor}``) so both modes report the
    same values. Read from an expanded spec.

    Returns
    -------
    dict[str, set[str]]
        Anchor indicator to the factors it signs.
    """
    anchors: dict[str, set[str]] = {}
    for factor, anchor in factor_anchors(spec).items():
        if anchor.fixed is None:
            anchors.setdefault(anchor.indicator, set()).add(factor)
    return anchors


@dataclass(frozen=True)
class FactorAnchor:
    """The loading that carries a factor's sign, and its scale when fixed.

    Attributes
    ----------
    indicator : str
        The anchoring indicator: an observed variable or, in a second-order
        model, another factor.
    fixed : float | None
        The anchor's fixed loading under marker identification, or ``None``
        when the factor's (disturbance) variance is fixed at 1 instead.
    """

    indicator: str
    fixed: float | None


def factor_anchors(spec: Spec) -> dict[str, FactorAnchor]:
    """The anchor of every factor, read from an expanded spec.

    A factor scaled by a fixed loading is anchored by that loading (the
    marker). A unit-variance factor is anchored by its first free loading,
    which is reported positive.

    Raises
    ------
    ValueError
        If the loading that should set a factor's scale is fixed at 0, or a
        unit-variance factor has no free loading.
    """
    markers = measurement_info(spec).markers
    anchors: dict[str, FactorAnchor] = {}
    for m in spec.measurements:
        marker = markers[m.factor]
        if marker is None:
            free = [t.variable for t in m.indicators if t.fixed_value is None]
            if not free:
                raise ValueError(
                    f"Every loading of factor '{m.factor}' is fixed at 0, so "
                    "the factor does not enter the model. Free at least one "
                    "loading."
                )
            anchors[m.factor] = FactorAnchor(free[0], None)
            continue
        term = next(t for t in m.indicators if t.variable == marker)
        if not term.fixed_value:
            raise ValueError(
                f"The loading of '{marker}' sets the scale of factor "
                f"'{m.factor}' but is fixed at 0, so nothing sets its scale. "
                "Fix it at a non-zero value, fix another loading at a "
                "non-zero value, or free them all (NA*) so the factor's "
                "variance is fixed at 1."
            )
        anchors[m.factor] = FactorAnchor(marker, float(term.fixed_value))
    return anchors


def rescaled_equations(spec: Spec) -> set[str]:
    """Equations whose free coefficients are sampled on the unit-factor scale.

    These are the equations of factors and of every variable with a free
    coefficient on a factor (an anchor loading is sampled on its own).
    Read from an expanded spec.
    """
    anchors = factor_anchors(spec)
    rescaled: set[str] = set()
    for reg in spec.regressions:
        if reg.lhs in anchors:
            rescaled.add(reg.lhs)
            continue
        for term in reg.terms:
            if (
                term.variable in anchors
                and term.fixed_value is None
                and anchors[term.variable].indicator != reg.lhs
            ):
                rescaled.add(reg.lhs)
    return rescaled
