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
  unless that indicator is written ``NA*y`` or carries its own fixed value.
- ``identification="std_lv"`` leaves every loading free; the compiler then
  fixes factor (disturbance) variances at 1.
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
        The indicator whose loading fixes each factor's scale, or ``None``
        when no loading is fixed (``std_lv``, or every loading freed).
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
        markers[m.factor] = _marker(m.factor, m.indicators, m.free, identification)
    return MeasurementInfo(
        latent_factors=tuple(indicators), indicators=indicators, markers=markers
    )


def _marker(
    factor: str,
    terms: list[Term],
    free: frozenset[str],
    identification: str,
) -> str | None:
    """Return the indicator whose loading is fixed, applying lavaan's rules."""
    fixed = [t.variable for t in terms if t.fixed_value is not None]
    if fixed:
        return fixed[0]
    if identification == "std_lv":
        return None
    first = terms[0]
    if first.variable in free:
        return None
    if first.label is not None:
        raise ValueError(
            f"The first indicator '{first.variable}' of factor '{factor}' "
            f"carries the label '{first.label}', but marker identification "
            "fixes its loading at 1. Write NA*"
            f"{first.variable} to free it, move the label to another "
            "indicator, or pass identification='std_lv'."
        )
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

    sem_vars = factors | info.observed_indicators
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
    """Factors that are the outcome of a structural or second-order equation."""
    factors = {m.factor for m in spec.measurements}
    expanded = expand_measurements(spec) if spec.measurements else spec
    return {reg.lhs for reg in expanded.regressions if reg.lhs in factors}


def identification_warnings(spec: Spec, identification: str = "marker") -> list[str]:
    """Return data-free warnings about a measurement model's identification.

    These are necessary-condition heuristics, not proofs:

    - a factor with one indicator is not identified;
    - an exogenous factor with two indicators is identified only through
      its covariance with another factor or a structural path;
    - the t-rule: free parameters must not exceed the number of observed
      moments, p(p+1)/2 covariances plus p means. It is checked only when
      every observed variable is an indicator, because observed covariates
      add moments under lavaan's ``fixed.x`` convention.
    """
    if not spec.measurements:
        return []
    info = measurement_info(spec, identification)
    expanded = expand_measurements(spec, identification)
    factors = set(info.latent_factors)
    endogenous = endogenous_factors(spec)
    exogenous = factors - endogenous
    structural = {
        reg.lhs: [t.variable for t in reg.terms if t.variable in factors]
        for reg in expanded.regressions
    }
    connected = {
        f
        for f in factors
        if any(f in parents for lhs, parents in structural.items() if lhs in factors)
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
                    f"Factor '{factor}' has two indicators and no covariance "
                    "or structural path to another factor, so its loading is "
                    "not identified. Add an indicator or relate it to "
                    "another factor."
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
    if identification == "std_lv":
        factor_variances -= len(factors)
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
    """Factors with no fixed loading, whose (disturbance) variance is fixed at 1.

    Read from an expanded spec, where a marker loading is a fixed term. This
    covers every factor under ``identification="std_lv"`` and a factor whose
    loadings were all freed with ``NA*`` under marker identification.
    """
    indicators = {
        m.factor: {t.variable for t in m.indicators} for m in spec.measurements
    }
    scaled = {
        term.variable
        for reg in spec.regressions
        for term in reg.terms
        if term.variable in indicators
        and reg.lhs in indicators[term.variable]
        and term.fixed_value is not None
    }
    return set(indicators) - scaled


def sign_anchors(spec: Spec) -> dict[str, set[str]]:
    """Indicators whose loading carries the sign of a unit-variance factor.

    With the factor variance fixed at 1, ``(F, loadings)`` and
    ``(-F, -loadings)`` fit equally well. The first indicator's loading is
    kept positive (``lambda_marker_{factor}``) so the posterior has one
    mode. Read from an expanded spec.

    Returns
    -------
    dict[str, set[str]]
        Anchor indicator to the factors it signs.
    """
    unit = unit_variance_factors(spec)
    anchors: dict[str, set[str]] = {}
    for m in spec.measurements:
        if m.factor in unit:
            anchors.setdefault(m.indicators[0].variable, set()).add(m.factor)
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

    A factor with a fixed loading is anchored by its first non-zero fixed
    loading (the marker). A unit-variance factor is anchored by its first
    indicator, whose loading is reported positive.

    Raises
    ------
    ValueError
        If every fixed loading of a factor is 0, which leaves its scale
        unidentified.
    """
    unit = unit_variance_factors(spec)
    anchors: dict[str, FactorAnchor] = {}
    for m in spec.measurements:
        if m.factor in unit:
            anchors[m.factor] = FactorAnchor(m.indicators[0].variable, None)
            continue
        scaled = [t for t in m.indicators if t.fixed_value]
        if not scaled:
            raise ValueError(
                f"Every fixed loading of factor '{m.factor}' is 0, so nothing "
                "sets its scale. Fix one loading at a non-zero value, or free "
                "them all (NA*) so its variance is fixed at 1."
            )
        value = scaled[0].fixed_value
        assert value is not None
        anchors[m.factor] = FactorAnchor(scaled[0].variable, float(value))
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
