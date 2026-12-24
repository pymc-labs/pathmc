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
"""Equations and priors of a measurement model, for ``equations()`` and ``priors()``.

The path-model rendering lives in :mod:`pathmc.introspect`; this module adds
what a measurement model has beyond it: the exogenous factors'
distributions, the pairwise residual covariances, and the priors the
compilers create on the unit-factor scale.
"""

from __future__ import annotations

from pathmc.graph import GraphInfo
from pathmc.introspect import (
    PriorTable,
    _latex_index,
    _latex_symbol,
    _latexify_name,
    _prior_to_str,
)
from pathmc.parse import Spec


def measurement_lines(
    graph_info: GraphInfo, unit: set[str]
) -> tuple[list[str], list[str]]:
    """Exogenous-factor distributions and pairwise ``~~`` of a measurement model."""
    lines: list[str] = []
    latex: list[str] = []
    in_block = set().union(*graph_info.factor_cov_blocks)
    exogenous = [
        f
        for f in graph_info.topological_order
        if f in graph_info.latent_factors and f in graph_info.exogenous
    ]
    for factor in exogenous:
        if factor in in_block:
            continue
        sd = "1" if factor in unit else f"sigma_{factor}"
        sd_latex = "1" if factor in unit else rf"\sigma_{{{_latex_index(factor)}}}"
        lines.append(f"{factor} ~ Normal(0, {sd})")
        latex.append(rf"{_latex_symbol(factor)} &\sim \text{{Normal}}(0,\, {sd_latex})")
    for block in graph_info.factor_cov_blocks:
        members = [f for f in exogenous if f in block]
        name = f"chol_{'_'.join(sorted(block))}_corr"
        sds = ", ".join("1" if f in unit else f"sigma_{f}" for f in members)
        cov = name if set(members) <= unit else f"diag({sds}) {name} diag({sds})"
        lines.append(f"({', '.join(members)}) ~ MvNormal(0, {cov})")
        symbols = r",\, ".join(_latex_symbol(f) for f in members)
        latex.append(
            rf"({symbols}) &\sim \text{{MvNormal}}(0,\, D\, R\, D)"
            rf"\quad R = {_latexify_name(name)}"
        )
    for k, (a, b) in enumerate(graph_info.residual_pairs):
        lines.append(
            f"Cov(e_{a}, e_{b}) = rescov_load_a[{k}] * rescov_load_b[{k}] "
            "[shared cause; sigma_* is the unique part]"
        )
        latex.append(
            rf"\operatorname{{Cov}}(\varepsilon_{{{_latex_index(a)}}},"
            rf"\, \varepsilon_{{{_latex_index(b)}}}) &= a_{{{k}}} b_{{{k}}}"
        )
    return lines, latex


def build_measurement_priors(
    spec: Spec, graph_info: GraphInfo, prior_config: dict[str, object]
) -> PriorTable:
    """The priors of a measurement model, as its compilers create them.

    Every configurable prior is in *prior_config* under the name
    ``set_priors()`` accepts: free coefficients of rescaled equations and
    the factors' anchor loadings are on the unit-factor scale (``_raw``).
    The LKJ correlation of covarying exogenous factors is fixed and listed
    last; its own SDs are unused.
    """
    from pathmc.residuals import residual_sd_description

    order: list[str] = []
    for reg in spec.regressions:
        order += [f"beta_{reg.lhs}", f"beta_{reg.lhs}_raw", f"sigma_{reg.lhs}"]
    order += [n for n in prior_config if n.startswith("lambda_marker_")]
    names = [n for n in order if n in prior_config]
    names += [n for n in prior_config if n not in names]
    entries = {name: _prior_to_str(prior_config[name]) for name in names}
    for block in graph_info.residual_blocks:
        members = sorted(block)
        entries[f"chol_{'_'.join(members)}"] = residual_sd_description(
            members, prior_config
        )
    for block in graph_info.factor_cov_blocks:
        name = f"chol_{'_'.join(sorted(block))}_raw"
        entries[name] = (
            "LKJCholeskyCov(eta=2, sd_dist=LogNormal(0, 0.1)) [correlation only]"
        )
    return PriorTable(entries)
