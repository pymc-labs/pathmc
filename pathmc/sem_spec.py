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

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from pathmc.measurement import (
    FactorAnchor,
    endogenous_factors,
    expand_measurements,
    factor_anchors,
    measurement_info,
    rescaled_equations,
    sign_anchors,
    unit_variance_factors,
)
from pathmc.parse import Spec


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
