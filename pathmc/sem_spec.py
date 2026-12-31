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
"""One resolved description of a measurement model, built once per model.

``model()`` resolves the ``=~`` statements with the requested
identification exactly once. Validation, compilation, results and queries
read the decisions recorded here rather than deriving them again from the
spec, so they cannot disagree about which loading sets a factor's scale or
which factors have unit variance. Data-free: no PyMC objects.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from pathmc._warnings import _user_stacklevel
from pathmc.measurement import (
    FactorAnchor,
    endogenous_factors,
    expand_measurements,
    factor_anchors,
    identification_warnings,
    measurement_info,
    rescaled_equations,
    sign_anchors,
    unit_variance_factors,
)
from pathmc.parse import Spec

if TYPE_CHECKING:
    from pathmc.scaling import Scaling, ScalingFactors


@dataclass(frozen=True)
class ResolvedMeasurement:
    """The measurement-model decisions of one specification.

    Attributes
    ----------
    spec : Spec
        The expanded specification: one regression per indicator, with each
        factor's scale-setting loading recorded on its ``=~`` node.
    identification : str
        The identification passed to ``model()``: ``"marker"`` or
        ``"std_lv"``.
    latent_factors : frozenset[str]
        Every latent factor.
    endogenous_factors : frozenset[str]
        Factors that are the outcome of a structural or second-order
        equation.
    unit_factors : frozenset[str]
        Factors whose (disturbance) variance is fixed at 1: every factor
        under ``std_lv``, and a marker-mode factor with every loading freed.
    anchors : Mapping[str, FactorAnchor]
        The loading that carries each factor's sign, and its fixed value
        when it also sets the scale.
    sign_anchors : Mapping[str, frozenset[str]]
        Indicator to the unit-variance factors whose sign its loading
        carries (reported as ``lambda_marker_{factor}``).
    rescaled : frozenset[str]
        Equations whose free coefficients are sampled on the unit-factor
        scale (``beta_{lhs}_raw``).
    """

    spec: Spec
    identification: str
    latent_factors: frozenset[str]
    endogenous_factors: frozenset[str]
    unit_factors: frozenset[str]
    anchors: Mapping[str, FactorAnchor]
    sign_anchors: Mapping[str, frozenset[str]]
    rescaled: frozenset[str]

    @property
    def exogenous_factors(self) -> frozenset[str]:
        """Factors with no structural or second-order equation."""
        return self.latent_factors - self.endogenous_factors


def resolve_measurement(spec: Spec, identification: str) -> ResolvedMeasurement:
    """Expand *spec*'s ``=~`` statements once and record every decision.

    Parameters
    ----------
    spec : Spec
        A parsed specification with at least one ``=~`` statement.
    identification : {"marker", "std_lv"}
        How each factor's scale is fixed.

    Returns
    -------
    ResolvedMeasurement

    Raises
    ------
    ValueError
        If *spec* has no ``=~`` statement, or its loadings cannot set a
        factor's scale (see :func:`pathmc.measurement.expand_measurements`).
    NotImplementedError
        For identification choices pathmc cannot yet sample reliably.
    """
    if not spec.measurements:
        raise ValueError(
            "resolve_measurement() needs a specification with a '=~' "
            "statement. Path models have no measurement decisions to resolve."
        )
    expanded = expand_measurements(spec, identification)
    info = measurement_info(expanded)
    return ResolvedMeasurement(
        spec=expanded,
        identification=identification,
        latent_factors=frozenset(info.latent_factors),
        endogenous_factors=frozenset(endogenous_factors(expanded)),
        unit_factors=frozenset(unit_variance_factors(expanded)),
        anchors=MappingProxyType(dict(factor_anchors(expanded))),
        sign_anchors=MappingProxyType({
            indicator: frozenset(factors)
            for indicator, factors in sign_anchors(expanded).items()
        }),
        rescaled=frozenset(rescaled_equations(expanded)),
    )


def prepare_measurement_model(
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
    reject_nonlinear_factor_terms(resolved.spec)
    return resolved, merged


def reject_nonlinear_factor_terms(spec: Spec) -> None:
    """Raise for a factor inside a nonlinear term or a categorical factor equation.

    Interactions and transforms of a factor make its indicators nonlinear in
    the factor, and a factor equation has no intercept to anchor a
    categorical baseline. Neither is supported in v1.
    """
    from pathmc.compile import _scan_term_base_vars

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
