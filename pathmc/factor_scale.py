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
"""Sampled (raw) and reported scales of measurement-model factors.

A factor's sign is not identified by the likelihood: ``(F, loadings)`` and
``(-F, -loadings)`` fit equally well. Fixing the sign inside the sampler
(a marker loading of 1 with a positive factor SD, or a positive anchor
loading) leaves a second, worse mode where the anchor is cut off from its
factor and the other loadings flip sign. A chain that starts there cannot
leave, because leaving means passing the anchor through 0.

Following Erosheva & Curtis (2017), every factor is instead sampled with
unit (disturbance) variance and an unrestricted anchor loading
``lambda_marker_{factor}_raw``. The posterior then has two mirror-image
modes, each chain stays in one, and the reported parameters are computed
from the raw ones so both modes give the same values. Each factor ``f``
gets a scale ``c_f`` (``c = 1`` for observed variables)::

    marker identification:  c_f = raw_f * c_anchor / k   (k: fixed loading)
    std_lv identification:  c_f = sign(raw_f * c_anchor)

and every reported quantity is the raw one rescaled::

    coefficient of p in v's equation:  beta = beta_raw * c_v / c_p
    factor value:                      F = c_F * F_raw
    factor SD (marker):                sigma_F = |c_F|
    anchor loading (std_lv):           lambda_marker_F = |raw_F * c_anchor|
    factor correlation:                sign(c_i) sign(c_j) corr_raw

Priors therefore apply to the raw, unit-factor-variance parameters.
:func:`raw_params` inverts the map for ``simulate(params=)``, which takes
the reported names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pymc as pm

from pathmc.measurement import FactorAnchor

__all__: list[str] = []

RAW_SUFFIX = "_raw"

_TINY = 1e-12


@dataclass(frozen=True)
class ScaleLayout:
    """The raw-to-reported map of one model, without PyMC objects.

    Attributes
    ----------
    anchors : dict[str, FactorAnchor]
        Anchor of every factor.
    columns : dict[str, tuple[str | None, ...]]
        For each rescaled equation, the variable behind each coefficient in
        ``{lhs}_predictors`` order (``None`` for an intercept or a term that
        is not a plain variable).
    blocks : tuple[str, ...]
        Names (``chol_{block}``) of the covarying exogenous-factor blocks.
    pairs : tuple[tuple[str, str], ...]
        Every ``~~`` pair when at least one touches a factor (their loadings
        are then rescaled too), otherwise empty.
    """

    anchors: dict[str, FactorAnchor]
    columns: dict[str, tuple[str | None, ...]] = field(default_factory=dict)
    blocks: tuple[str, ...] = ()
    pairs: tuple[tuple[str, str], ...] = ()

    def reported_names(self) -> dict[str, str]:
        """Map each raw parameter to the reported name ``simulate()`` takes.

        Several reported names feed one raw parameter's value (``sigma_F``
        enters every coefficient on ``F``); this map only names them.
        """
        names = {
            f"lambda_marker_{f}{RAW_SUFFIX}": (
                f"lambda_marker_{f}" if anchor.fixed is None else f"sigma_{f}"
            )
            for f, anchor in self.anchors.items()
        }
        names.update({f"beta_{v}{RAW_SUFFIX}": f"beta_{v}" for v in self.columns})
        names.update({f"{b}{RAW_SUFFIX}": b for b in self.blocks})
        if self.pairs:
            for load in ("rescov_load_a", "rescov_load_b"):
                names[f"{load}{RAW_SUFFIX}"] = load
        return names


class FactorScales:
    """Create the raw anchor loadings and the scale ``c_f`` they imply.

    Must be constructed inside a ``pm.Model`` context.

    Parameters
    ----------
    anchors : dict[str, FactorAnchor]
        Anchor of every factor.
    priors : dict[str, Any] | None
        Prior configuration; ``lambda_marker_{f}_raw`` falls back to
        ``Normal(0, 1)``.
    """

    def __init__(
        self, anchors: dict[str, FactorAnchor], priors: dict[str, Any] | None
    ) -> None:
        self.anchors = anchors
        self.raw: dict[str, Any] = {}
        self._scales: dict[str, Any] = {}
        self._reported_anchor: dict[str, Any] = {}
        for factor in sorted(anchors):
            name = f"lambda_marker_{factor}{RAW_SUFFIX}"
            if priors and name in priors:
                self.raw[factor] = priors[name].create_variable(name)
            else:
                self.raw[factor] = pm.Normal(name, mu=0.0, sigma=1.0)

    @property
    def latent_factors(self) -> set[str]:
        """Every factor."""
        return set(self.anchors)

    @property
    def unit(self) -> set[str]:
        """Factors whose reported variance is fixed at 1."""
        return {f for f, a in self.anchors.items() if a.fixed is None}

    def scale(self, var: str) -> Any:
        """The scale ``c`` of *var*: 1 for observed variables."""
        import pytensor.tensor as pt

        if var not in self.anchors:
            return pt.constant(1.0)
        if var not in self._scales:
            anchor = self.anchors[var]
            base = self.raw[var] * self.scale(anchor.indicator)
            # The prior's support point is a raw anchor of exactly 0, where
            # c_f = 0 would make the reported coefficients 0/0. Both guards
            # change c_f only at that point.
            if anchor.fixed is None:
                scale = pt.switch(pt.ge(base, 0.0), 1.0, -1.0)
            else:
                scale = pt.switch(pt.eq(base, 0.0), _TINY, base) / anchor.fixed
            self._scales[var] = scale
        return self._scales[var]

    def sign(self, var: str) -> Any:
        """The sign of *var*'s scale (1 for observed variables)."""
        import pytensor.tensor as pt

        return pt.sign(self.scale(var))

    def multiplier(self, lhs: str, variables: tuple[str | None, ...]) -> Any:
        """Factors turning ``beta_{lhs}_raw`` into the reported ``beta_{lhs}``."""
        import pytensor.tensor as pt

        return pt.stack([
            self.scale(lhs) / self.scale(v) if v is not None else self.scale(lhs)
            for v in variables
        ])

    def raw_fixed(self, lhs: str, variable: str, value: float) -> Any:
        """The raw coefficient behind a reported coefficient fixed at *value*."""
        return value * self.scale(variable) / self.scale(lhs)

    def is_anchor_term(self, lhs: str, variable: str) -> bool:
        """Whether ``lhs ~ variable`` is *variable*'s anchor loading."""
        anchor = self.anchors.get(variable)
        return anchor is not None and anchor.indicator == lhs

    def reported_anchor(self, factor: str) -> Any:
        """``lambda_marker_{factor}``: the positive anchor loading (std_lv)."""
        import pytensor.tensor as pt

        if factor not in self._reported_anchor:
            anchor = self.anchors[factor]
            self._reported_anchor[factor] = pm.Deterministic(
                f"lambda_marker_{factor}",
                pt.abs(self.raw[factor] * self.scale(anchor.indicator)),
            )
        return self._reported_anchor[factor]

    def emit_reported_scales(self) -> None:
        """Add the reported factor SDs and anchor loadings as Deterministics."""
        import pytensor.tensor as pt

        for factor in sorted(self.anchors):
            if factor in self.unit:
                self.reported_anchor(factor)
            else:
                pm.Deterministic(f"sigma_{factor}", pt.abs(self.scale(factor)))

    def reported_correlation(self, name: str, members: list[str], corr: Any) -> Any:
        """``{name}_corr``: a raw factor correlation with the factors' signs."""
        import pytensor.tensor as pt

        signs = pt.stack([self.sign(f) for f in members])
        return pm.Deterministic(f"{name}_corr", corr * signs[:, None] * signs[None, :])

    def pair_multipliers(self, pairs: list[tuple[str, str]]) -> tuple[Any, Any]:
        """Factors turning raw shared-cause loadings into reported ones.

        The raw covariance ``Theta_raw`` maps to ``C Theta_raw C``; the
        first loading of each pair keeps its positive sign.
        """
        import pytensor.tensor as pt

        mult_a = pt.stack([pt.abs(self.scale(a)) for a, _ in pairs])
        mult_b = pt.stack([self.sign(a) * self.scale(b) for a, b in pairs])
        return mult_a, mult_b


def raw_params(params: dict[str, Any], layout: ScaleLayout) -> dict[str, Any]:
    """Turn reported parameter values into the raw ones the model samples.

    The inverse of the map in the module docstring, choosing the positive
    mode (every ``c_f > 0``): ``c_f`` is ``sigma_F`` under marker
    identification and 1 for unit-variance factors.

    Raises
    ------
    ValueError
        If a reported value the raw parameters need is missing, or a factor
        SD is not positive.
    """
    params = dict(params)
    needed = sorted(set(layout.reported_names().values()) - set(params))
    if needed:
        raise ValueError(
            f"Missing parameter values for: {needed}. A measurement model "
            "needs every reported loading, factor SD and correlation; see "
            "pathmc.simulate_params_template()."
        )
    scales: dict[str, float] = {}

    def _scale(var: str | None) -> float:
        if var is None or var not in layout.anchors:
            return 1.0
        if var not in scales:
            anchor = layout.anchors[var]
            if anchor.fixed is None:
                scales[var] = 1.0
            else:
                sd = float(np.asarray(params[f"sigma_{var}"]))
                if not sd > 0:
                    raise ValueError(
                        f"sigma_{var} must be positive, got {sd}. It is the "
                        f"SD of factor '{var}' in its marker's units."
                    )
                scales[var] = sd
        return scales[var]

    raw: dict[str, Any] = {}
    for factor, anchor in layout.anchors.items():
        c_anchor = _scale(anchor.indicator)
        if anchor.fixed is None:
            loading = np.asarray(params[f"lambda_marker_{factor}"], dtype=float)
            raw[f"lambda_marker_{factor}{RAW_SUFFIX}"] = loading / c_anchor
        else:
            raw[f"lambda_marker_{factor}{RAW_SUFFIX}"] = np.asarray(
                anchor.fixed * _scale(factor) / c_anchor
            )
    for lhs, variables in layout.columns.items():
        beta = np.asarray(params[f"beta_{lhs}"], dtype=float)
        ratio = np.array([_scale(v) / _scale(lhs) for v in variables])
        raw[f"beta_{lhs}{RAW_SUFFIX}"] = beta * ratio
    for block in layout.blocks:
        raw[f"{block}{RAW_SUFFIX}"] = np.asarray(params[block], dtype=float)
    if layout.pairs:
        load_a = np.asarray(params["rescov_load_a"], dtype=float)
        load_b = np.asarray(params["rescov_load_b"], dtype=float)
        raw[f"rescov_load_a{RAW_SUFFIX}"] = load_a / np.array([
            _scale(a) for a, _ in layout.pairs
        ])
        raw[f"rescov_load_b{RAW_SUFFIX}"] = load_b / np.array([
            _scale(b) for _, b in layout.pairs
        ])
    consumed = set(layout.reported_names().values()) | {
        f"sigma_{f}" for f, a in layout.anchors.items() if a.fixed is not None
    }
    for name in consumed:
        params.pop(name, None)
    params.update(raw)
    return params


def sampler_scale_variables(
    latent_factors: set[str], order: list[str], gen: Any
) -> set[str]:
    """Posterior variables of a measurement model that are not estimates.

    These are the raw parameters behind the reported ones, the Cholesky
    summaries PyMC adds for raw blocks, and the per-row factor values,
    disturbances and means of the conditional formulation.
    """
    if not latent_factors:
        return set()
    hidden = set(latent_factors)
    hidden |= getattr(gen, "_pathmc_block_joint_rvs", set())
    hidden |= {f"mu_{v}" for v in order}
    layout = getattr(gen, "_pathmc_scale_layout", None)
    if layout is not None:
        hidden |= set(layout.reported_names())
        for block in layout.blocks:
            hidden |= {f"{block}_raw_corr", f"{block}_raw_stds"}
    return hidden
