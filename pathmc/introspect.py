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
"""Introspection helpers for PathModel.

Provides human-readable views of model structure: DAG visualisation,
structural equations, and prior specifications. All work before sampling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

import graphviz
import numpy as np

from pathmc.categorical import (
    absorbs_intercept,
    has_population_mean,
    keeps_every_level,
    sums_to_zero,
)
from pathmc.graph import GraphInfo, has_time_carrying_transform
from pathmc.panel import PanelInfo
from pathmc.parse import CategoricalCall, Regression, Spec, Term, TransformCall

__all__: list[str] = []


@dataclass(frozen=True)
class GraphNode:
    """A rendered structural variable, detached from the fitted model."""

    name: str
    shape: str
    style: str | None = None
    label: str | None = None


@dataclass(frozen=True)
class GraphEdge:
    """A labeled structural relationship in a graph snapshot."""

    source: str
    target: str
    label: str = ""
    style: str | None = None
    direction: str | None = None


@dataclass(frozen=True)
class GraphDescription:
    """Immutable topology and rendering metadata for a structural DAG."""

    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    interventions: tuple[tuple[str, str], ...] = ()
    unsupported_reason: str | None = None

    def intervene(self, targets: tuple[tuple[str, str], ...]) -> GraphDescription:
        """Cut incoming structural edges and mark externally set variables."""
        names = {name for name, _ in targets}
        return replace(
            self,
            nodes=tuple(
                replace(node, label=f"{node.name}\n(externally set)")
                if node.name in names
                else node
                for node in self.nodes
            ),
            edges=tuple(edge for edge in self.edges if edge.target not in names),
            interventions=targets,
        )


def describe_do_graph(
    spec: Spec,
    graph_info: GraphInfo,
    families: dict[str, str],
    set_values: dict[str, Any],
    simulate_over: str | None,
) -> GraphDescription:
    """Snapshot a validated do-query's supported structural graph semantics."""
    description = build_graph_description(spec, graph_info, families)
    if graph_info.temporal_edges or any(
        has_time_carrying_transform(term.transform)
        for reg in spec.regressions
        for term in reg.terms
    ):
        return replace(
            description,
            unsupported_reason=(
                "DoResult.graph() does not yet represent temporal lag/adstock "
                "edges after intervention. Use model.graph() to inspect the "
                "original temporal structure."
            ),
        )
    if spec.residual_covs:
        return replace(
            description,
            unsupported_reason=(
                "DoResult.graph() does not yet represent residual covariance "
                "after intervention. Use model.graph() to inspect the original "
                "structure."
            ),
        )

    targets: list[tuple[str, str]] = []
    for name, value in sorted(set_values.items()):
        array = np.asarray(value)
        if array.ndim == 0:
            if array.dtype.kind in "biuf" and not np.isfinite(array).all():
                return replace(
                    description,
                    unsupported_reason=(
                        f"DoResult.graph() cannot represent a nonfinite set= "
                        f"value for '{name}'. Supply a finite hard intervention."
                    ),
                )
            targets.append((name, "scalar"))
        elif simulate_over == "time" and array.ndim == 1:
            if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
                return replace(
                    description,
                    unsupported_reason=(
                        f"DoResult.graph() cannot represent a partially released "
                        f"or nonfinite schedule for '{name}'. Supply a fully "
                        "specified finite schedule."
                    ),
                )
            targets.append((name, "schedule"))
        else:
            return replace(
                description,
                unsupported_reason=(
                    f"DoResult.graph() does not support the shape of set= for "
                    f"'{name}'. Use a scalar or a complete time schedule."
                ),
            )
    return description.intervene(tuple(targets))


def _format_categorical(reg: Regression, call: CategoricalCall) -> str:
    """Render a ``C(...)`` term, showing only the state that applies to it.

    The reference is shown only when the term does not keep every level, and
    levels only once they have been resolved from data.
    """
    parts = [call.variable]
    if _shows_reference(reg, call):
        parts.append(f"reference={call.reference!r}")
    if call.prior == "hierarchical":
        parts.append("prior='hierarchical'")
    if call.levels:
        levels = ", ".join(repr(level) for level in call.levels)
        parts.append(f"levels=[{levels}]")
    return f"C({', '.join(parts)})"


def _shows_reference(reg: Regression, call: CategoricalCall) -> bool:
    """Whether the reference level is meaningful enough to display.

    A term that keeps every level has no reference. Before data resolution
    only an explicit ``reference=`` is known, and it is shown when that term
    is not the baseline and is not hierarchical. After resolution a
    treatment-coded term always carries a reference.
    """
    if keeps_every_level(reg, call):
        return False
    if not call.levels:
        return call.reference is not None
    return True


_GREEK = {
    "alpha": r"\alpha",
    "beta": r"\beta",
    "gamma": r"\gamma",
    "delta": r"\delta",
    "ell": r"\ell",
    "epsilon": r"\epsilon",
    "zeta": r"\zeta",
    "eta": r"\eta",
    "theta": r"\theta",
    "iota": r"\iota",
    "kappa": r"\kappa",
    "lambda": r"\lambda",
    "lam": r"\lambda",
    "mu": r"\mu",
    "nu": r"\nu",
    "xi": r"\xi",
    "pi": r"\pi",
    "rho": r"\rho",
    "sigma": r"\sigma",
    "tau": r"\tau",
    "upsilon": r"\upsilon",
    "phi": r"\phi",
    "chi": r"\chi",
    "psi": r"\psi",
    "omega": r"\omega",
}

_GREEK_PATTERN = re.compile(
    r"^(" + "|".join(sorted(_GREEK.keys(), key=len, reverse=True)) + r")(?:_(.+))?$"
)


def _latex_index(name: str) -> str:
    r"""Render a name as the contents of a subscript group.

    Underscore-separated tokens become comma-separated indices, so
    ``hsgp_y_x`` -> ``hsgp,y,x``. A verbatim underscore inside a subscript
    group is a TeX double-subscript error (``\beta_{hsgp_y_x}``): KaTeX
    aborts the enclosing ``aligned`` block and renders the raw source.
    """
    return name.replace("_", ",")


def _latex_escape(text: str) -> str:
    r"""Escape underscores in literal text placed inside a TeX group.

    An unescaped ``_`` is a subscript operator in math mode and an outright
    parse error in ``\text{}``; either way KaTeX gives up on the enclosing
    block. ``\_`` renders the character itself in both modes.
    """
    return text.replace("_", r"\_")


def _latex_symbol(name: str) -> str:
    r"""Render a variable name as an upright math symbol.

    Underscores are escaped rather than turned into indices — the name is
    shown as written, not as a multi-index. ``\mathrm{y_t_1}`` is the same
    double-subscript error as in :func:`_latex_index`, so the escape is
    required, not cosmetic.
    """
    return rf"\mathrm{{{_latex_escape(name)}}}"


def _latexify_name(name: str) -> str:
    """Convert a parameter name to LaTeX, recognising Greek prefixes.

    Examples: ``theta_tv`` -> ``\\theta_{tv}``, ``b_tv`` -> ``b_{tv}``,
    ``sigma`` -> ``\\sigma``, ``beta_hsgp_y_x`` -> ``\\beta_{hsgp,y,x}``.

    Underscore-separated suffix tokens become comma-separated indices: a
    verbatim underscore inside the subscript is a TeX double-subscript
    error that makes MathJax render the whole block as raw source.
    """
    m = _GREEK_PATTERN.match(name)
    if m:
        base = _GREEK[m.group(1)]
        suffix = m.group(2)
        if suffix:
            return rf"{base}_{{{_latex_index(suffix)}}}"
        return base
    if "_" in name:
        head, tail = name.split("_", 1)
        return rf"{head}_{{{_latex_index(tail)}}}"
    return name


class EquationList:
    """Human-readable structural equations.

    Provides a readable ``__str__`` for plain text and ``_repr_latex_``
    for rich LaTeX rendering in Jupyter / Quarto notebooks.
    """

    def __init__(self, equations: list[str], latex_lines: list[str]) -> None:
        self._equations = equations
        self._latex_lines = latex_lines

    def __str__(self) -> str:
        return "\n".join(self._equations)

    def __repr__(self) -> str:
        return f"EquationList({self._equations!r})"

    def _repr_latex_(self) -> str:
        """LaTeX rendering for Jupyter/Quarto display."""
        sep = " \\\\\n"
        inner = sep.join(self._latex_lines)
        return f"$$\n\\begin{{aligned}}\n{inner}\n\\end{{aligned}}\n$$"

    def __iter__(self):
        return iter(self._equations)

    def __len__(self) -> int:
        return len(self._equations)


class PriorTable:
    """Summary of prior distributions for all model parameters.

    Provides a readable ``__str__`` table and ``_repr_latex_`` for rich
    LaTeX rendering in Jupyter / Quarto notebooks.
    """

    def __init__(self, entries: dict[str, str]) -> None:
        self._entries = entries

    def __str__(self) -> str:
        lines = []
        for name, prior_str in self._entries.items():
            lines.append(f"  {name}: {prior_str}")
        return "Priors:\n" + "\n".join(lines)

    def __repr__(self) -> str:
        return f"PriorTable({self._entries!r})"

    def _repr_latex_(self) -> str:
        """LaTeX rendering for Jupyter/Quarto display."""
        lines: list[str] = []
        for name, prior_str in self._entries.items():
            lhs = _latexify_name(name)
            rhs = _latexify_prior(prior_str)
            lines.append(rf"{lhs} &\sim {rhs}")
        sep = " \\\\\n"
        inner = sep.join(lines)
        return f"$$\n\\begin{{aligned}}\n{inner}\n\\end{{aligned}}\n$$"


class ModelEquations:
    """Combined structural equations and prior specifications.

    Provides a unified ``__str__`` for plain text and ``_repr_latex_``
    for rich LaTeX rendering in Jupyter / Quarto notebooks.
    """

    def __init__(self, equations: EquationList, priors: PriorTable) -> None:
        self._equations = equations
        self._priors = priors

    def __str__(self) -> str:
        return f"{self._priors}\n\n{self._equations}"

    def __repr__(self) -> str:
        return f"ModelEquations(equations={self._equations!r}, priors={self._priors!r})"

    def _repr_latex_(self) -> str:
        """LaTeX rendering combining priors and structural equations."""
        eq_sep = " \\\\\n"

        prior_lines: list[str] = []
        for name, prior_str in self._priors._entries.items():
            lhs = _latexify_name(name)
            rhs = _latexify_prior(prior_str)
            prior_lines.append(rf"{lhs} &\sim {rhs}")
        pr_inner = eq_sep.join(prior_lines)

        eq_inner = eq_sep.join(self._equations._latex_lines)

        return (
            f"$$\n\\begin{{aligned}}\n"
            f"{pr_inner}\n"
            f"\\\\[6pt]\n"
            f"{eq_inner}\n"
            f"\\end{{aligned}}\n$$"
        )


def _latexify_prior(prior_str: str) -> str:
    r"""Convert a prior string like ``Normal(0, 10)`` to LaTeX.

    Returns e.g. ``\text{Normal}(0,\, 10)``.
    """
    m = re.match(r"(\w+)\((.+)\)$", prior_str)
    if not m:
        return rf"\text{{{_latex_escape(prior_str)}}}"
    dist_name = m.group(1)
    args = m.group(2)
    args_latex = r",\, ".join(_latex_escape(a.strip()) for a in args.split(","))
    return rf"\text{{{_latex_escape(dist_name)}}}({args_latex})"


def build_dag_viz(
    spec: Spec,
    graph_info: GraphInfo,
    families: dict[str, str] | None = None,
) -> graphviz.Digraph:
    """Build a graphviz Digraph from the model's DAG.

    Parameters
    ----------
    spec : Spec
        Parsed specification.
    graph_info : GraphInfo
        Graph with edge information and latent set.
    families : dict[str, str] | None
        Per-variable distribution families. Stochastic latent nodes
        (``"latent_normal"``) are drawn with dashed + bold borders;
        deterministic latent nodes use dashed borders only.

    Returns
    -------
    graphviz.Digraph
        Renderable DAG for notebook display. Latent nodes are drawn
        with dashed borders to distinguish them from observed nodes.
    """
    return render_graph_description(build_graph_description(spec, graph_info, families))


def build_graph_description(
    spec: Spec,
    graph_info: GraphInfo,
    families: dict[str, str] | None = None,
) -> GraphDescription:
    """Snapshot graph topology and annotations without retaining model state."""
    families = families or {}
    lag_nodes = {v for _, v in graph_info.temporal_edges}
    # A path diagram of a measurement model draws every observed variable as
    # a box, so the factors (ellipses) stand out.
    measured = bool(graph_info.latent_factors)
    nodes: list[GraphNode] = []
    for name in graph_info.topological_order:
        if name in lag_nodes:
            continue
        if name in graph_info.latent:
            style = "dashed,bold" if families.get(name) == "latent_normal" else "dashed"
            nodes.append(GraphNode(name, "ellipse", style=style))
        elif name in graph_info.endogenous and not measured:
            nodes.append(GraphNode(name, "ellipse"))
        else:
            nodes.append(GraphNode(name, "box"))

    edges: list[GraphEdge] = []
    drawn_edges: set[tuple[str, str]] = set()
    for reg in spec.regressions:
        for term in reg.terms:
            if term.interaction_of is not None:
                for var in term.interaction_of:
                    if (var, reg.lhs) not in drawn_edges:
                        edges.append(GraphEdge(var, reg.lhs))
                        drawn_edges.add((var, reg.lhs))
                continue
            if term.fixed_value is not None:
                fv = (
                    int(term.fixed_value)
                    if term.fixed_value == int(term.fixed_value)
                    else term.fixed_value
                )
                edge_label = str(fv)
            else:
                edge_label = term.label or ""
            if term.transform is not None:
                edge_label = _format_transform(term.transform)
                if term.label:
                    edge_label = f"{term.label}*{edge_label}"
            if term.lag_of is not None:
                lag_label = f"{edge_label} (t\u22121)" if edge_label else "t\u22121"
                edges.append(
                    GraphEdge(term.lag_of, reg.lhs, label=lag_label, style="dashed")
                )
            else:
                edges.append(GraphEdge(term.variable, reg.lhs, label=edge_label))
            drawn_edges.add((term.variable, reg.lhs))

    order = {name: i for i, name in enumerate(graph_info.topological_order)}
    covariances = [(rc.var1, rc.var2) for rc in spec.residual_covs]
    for block in graph_info.factor_cov_blocks:
        members = sorted(block, key=order.__getitem__)
        covariances.extend(
            (a, b) for i, a in enumerate(members) for b in members[i + 1 :]
        )
    # An explicit ``F1 ~~ F2`` restates the implicit exogenous-factor block.
    drawn_covariances: set[frozenset[str]] = set()
    for a, b in covariances:
        if frozenset((a, b)) in drawn_covariances:
            continue
        drawn_covariances.add(frozenset((a, b)))
        edges.append(GraphEdge(a, b, label="~~", style="dashed", direction="both"))

    return GraphDescription(tuple(nodes), tuple(edges))


def render_graph_description(description: GraphDescription) -> graphviz.Digraph:
    """Render a fresh Graphviz object from detached structural metadata."""
    if description.unsupported_reason is not None:
        raise ValueError(description.unsupported_reason)

    dot = graphviz.Digraph(format="svg")
    dot.attr(rankdir="LR")
    for node in description.nodes:
        attrs = {"shape": node.shape}
        if node.style is not None:
            attrs["style"] = node.style
        if node.label is not None:
            attrs["label"] = node.label
            attrs["color"] = "#2171b5"
            attrs["penwidth"] = "2"
        dot.node(node.name, **attrs)
    for edge in description.edges:
        attrs = {"label": edge.label}
        if edge.style is not None:
            attrs["style"] = edge.style
        if edge.direction is not None:
            attrs["dir"] = edge.direction
        dot.edge(edge.source, edge.target, **attrs)

    return dot


def build_equations(
    spec: Spec,
    latent: set[str] | None = None,
    families: dict[str, str] | None = None,
    graph_info: GraphInfo | None = None,
) -> EquationList:
    """Build human-readable equations from the parsed specification.

    Parameters
    ----------
    spec : Spec
        Parsed specification.
    latent : set[str] | None
        Latent variable names. Deterministic latent equations are
        annotated ``[deterministic]``; stochastic latent (family
        ``latent_normal``) are annotated ``[stochastic]``.
    families : dict[str, str] | None
        Per-variable distribution families, used to distinguish
        stochastic latent nodes (``"latent_normal"``) from
        deterministic latent nodes.
    graph_info : GraphInfo | None
        Graph of the expanded specification. For a measurement model it
        adds the exogenous factors' distributions and the pairwise
        residual covariances, and fixes the disturbance SD of a
        unit-variance factor at 1.

    Returns
    -------
    EquationList
        Iterable, printable list of equation strings with LaTeX rendering.
    """
    if latent is None:
        latent = set()
    if families is None:
        families = {}
    unit: set[str] = set()
    if graph_info is not None and graph_info.latent_factors:
        from pathmc.measurement import unit_variance_factors

        unit = unit_variance_factors(spec)

    lines: list[str] = []
    latex_lines: list[str] = []
    for reg in spec.regressions:
        terms: list[str] = []
        latex_terms: list[str] = []
        if reg.has_intercept and not absorbs_intercept(reg):
            terms.append("1")
            latex_terms.append(rf"\beta_{{0,\,{_latex_index(reg.lhs)}}}")
        for t in reg.terms:
            terms.append(_format_term(t, reg))
            latex_terms.append(_format_term_latex(t, reg))

        is_stochastic_latent = (
            reg.lhs in latent and families.get(reg.lhs) == "latent_normal"
        )
        is_deterministic_latent = reg.lhs in latent and not is_stochastic_latent
        family = families.get(reg.lhs, "gaussian")

        if is_deterministic_latent:
            lines.append(f"{reg.lhs} = {' + '.join(terms)} [deterministic]")
            latex_lines.extend(
                _build_equation_latex(reg.lhs, latex_terms, deterministic=True)
            )
        else:
            lines.append(f"mu_{reg.lhs} = {' + '.join(terms)}")
            likelihood = _likelihood_text(reg.lhs, family)
            if reg.lhs in unit:
                likelihood = f"{reg.lhs} ~ Normal(mu_{reg.lhs}, 1)"
            if is_stochastic_latent:
                likelihood += " [stochastic]"
            lines.append(likelihood)
            eq_latex = _build_equation_latex(reg.lhs, latex_terms, family=family)
            if reg.lhs in unit:
                eq_latex[-1] = eq_latex[-1].replace(
                    rf"\sigma_{{{_latex_index(reg.lhs)}}}", "1"
                )
            latex_lines.extend(eq_latex)
    if graph_info is not None and graph_info.latent_factors:
        extra, extra_latex = _measurement_lines(graph_info, unit)
        lines.extend(extra)
        latex_lines.extend(extra_latex)
    for dp in spec.defined_params:
        lines.append(f"{dp.name} := {dp.expression}")
        latex_lines.append(
            rf"{_latexify_name(dp.name)} &\equiv {_latexify_expression(dp.expression)}"
        )
    return EquationList(lines, latex_lines)


def _measurement_lines(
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


def _format_term(t: Term, reg: Regression) -> str:
    """Format a term for equation display, including transform expressions."""
    prefix = ""
    if t.fixed_value is not None:
        fv = (
            int(t.fixed_value) if t.fixed_value == int(t.fixed_value) else t.fixed_value
        )
        prefix = f"{fv}*"
    elif t.label:
        prefix = f"{t.label}*"

    if t.basis is not None:
        from pathmc.basis import get_basis

        return get_basis(t.basis.name).render(t.basis)
    if t.categorical is not None:
        return _format_categorical(reg, t.categorical)
    if t.transform is not None:
        return f"{prefix}{_format_transform(t.transform)}"
    if t.interaction_of is not None:
        return f"{prefix}{' × '.join(t.interaction_of)}"
    return f"{prefix}{t.variable}" if prefix else t.variable


_MULTILINE_THRESHOLD = 4


def _likelihood_latex(lhs: str, family: str) -> str:
    """Build the distributional likelihood line in LaTeX."""
    lhs_latex = _latex_symbol(lhs)
    idx = _latex_index(lhs)
    mu = rf"\mu_{{{idx}}}"
    sigma = rf"\sigma_{{{idx}}}"

    if family == "bernoulli":
        return rf"{lhs_latex} &\sim \text{{Bernoulli}}(\text{{logit}}^{{-1}}({mu}))"
    if family == "poisson":
        return rf"{lhs_latex} &\sim \text{{Poisson}}(\exp({mu}))"
    if family == "negbinomial":
        alpha = rf"\alpha_{{\text{{disp}},\,{idx}}}"
        return rf"{lhs_latex} &\sim \text{{NegBinomial}}(\exp({mu}),\, {alpha})"
    if family == "studentt":
        nu = rf"\nu_{{{idx}}}"
        return rf"{lhs_latex} &\sim \text{{StudentT}}({nu},\, {mu},\, {sigma})"
    return rf"{lhs_latex} &\sim \text{{Normal}}({mu},\, {sigma})"


def _likelihood_text(lhs: str, family: str) -> str:
    """Build the distributional likelihood line in plain text."""
    mu = f"mu_{lhs}"
    sigma = f"sigma_{lhs}"

    if family == "bernoulli":
        return f"{lhs} ~ Bernoulli(logit_inv({mu}))"
    if family == "poisson":
        return f"{lhs} ~ Poisson(exp({mu}))"
    if family == "negbinomial":
        return f"{lhs} ~ NegBinomial(exp({mu}), alpha_disp_{lhs})"
    if family == "studentt":
        return f"{lhs} ~ StudentT(nu_{lhs}, {mu}, {sigma})"
    return f"{lhs} ~ Normal({mu}, {sigma})"


def _build_equation_latex(
    lhs: str,
    latex_terms: list[str],
    deterministic: bool = False,
    family: str = "gaussian",
) -> list[str]:
    r"""Build LaTeX lines for one equation using :math:`\mu` + likelihood form.

    Observed and stochastic equations produce a :math:`\mu` definition line
    (linear predictor) and a distributional likelihood line.
    Deterministic equations produce a single :math:`\equiv` line.
    Long linear predictors are split across multiple lines.
    """
    lhs_latex = _latex_symbol(lhs)

    if deterministic:
        if len(latex_terms) < _MULTILINE_THRESHOLD:
            rhs = " + ".join(latex_terms)
            return [rf"{lhs_latex} &\equiv {rhs}"]

        result: list[str] = []
        for i, term in enumerate(latex_terms):
            if i == 0:
                result.append(rf"{lhs_latex} &\equiv {term}")
            else:
                result.append(rf"&\quad + {term}")
        return result

    mu_lhs = rf"\mu_{{{_latex_index(lhs)}}}"

    if len(latex_terms) < _MULTILINE_THRESHOLD:
        rhs = " + ".join(latex_terms)
        result = [rf"{mu_lhs} &= {rhs}"]
    else:
        result = []
        for i, term in enumerate(latex_terms):
            if i == 0:
                result.append(rf"{mu_lhs} &= {term}")
            else:
                result.append(rf"&\quad + {term}")

    result.append(_likelihood_latex(lhs, family))
    return result


def _format_term_latex(t: Term, reg: Regression) -> str:
    """Format a term as LaTeX, including transform expressions."""
    if t.fixed_value is not None:
        fv = (
            int(t.fixed_value) if t.fixed_value == int(t.fixed_value) else t.fixed_value
        )
        prefix = rf"{fv} \cdot "
    elif t.label:
        prefix = rf"{_latexify_name(t.label)} \cdot "
    else:
        prefix = ""

    if t.basis is not None:
        from pathmc.basis import get_basis

        return get_basis(t.basis.name).render_latex(_latex_symbol(t.basis.variable))
    if t.categorical is not None:
        call = t.categorical
        parts = [_latex_symbol(call.variable)]
        if _shows_reference(reg, call):
            parts.append(rf"\mathrm{{ref}}={_latex_escape(str(call.reference))}")
        if call.prior == "hierarchical":
            parts.append(r"\mathrm{prior}=\mathrm{hierarchical}")
        if call.levels:
            levels = ", ".join(str(level) for level in call.levels)
            parts.append(rf"\mathrm{{levels}}=\{{{_latex_escape(levels)}\}}")
        separator = r";\,"
        return rf"\operatorname{{C}}({separator.join(parts)})"
    if t.transform is not None:
        return f"{prefix}{_format_transform_latex(t.transform)}"
    if t.interaction_of is not None:
        parts = [_latex_symbol(v) for v in t.interaction_of]
        expr = r" \times ".join(parts)
        return f"{prefix}{expr}"
    var_expr = _latex_symbol(t.variable)
    return f"{prefix}{var_expr}" if prefix else var_expr


def _format_transform(tc: TransformCall) -> str:
    """Recursively format a TransformCall as a string."""
    if isinstance(tc.input_expr, TransformCall):
        input_str = _format_transform(tc.input_expr)
    else:
        input_str = tc.input_expr
    param_strs = [f"{k}={v}" for k, v in tc.params.items()]
    all_args = [input_str] + param_strs
    return f"{tc.name}({', '.join(all_args)})"


def _format_transform_latex(tc: TransformCall) -> str:
    """Recursively format a TransformCall as LaTeX."""
    if isinstance(tc.input_expr, TransformCall):
        input_str = _format_transform_latex(tc.input_expr)
    else:
        input_str = _latex_symbol(tc.input_expr)
    param_strs = [rf"{_latexify_name(v)}" for v in tc.params.values()]
    all_args = [input_str] + param_strs
    name_latex = rf"\operatorname{{{_latex_escape(tc.name)}}}"
    joined = r",\, ".join(all_args)
    return rf"{name_latex}({joined})"


def _latexify_expression(expr: str) -> str:
    """Convert a defined-parameter expression like ``a*b`` to LaTeX."""
    tokens = re.split(r"(\*|\+|-|/)", expr)
    parts: list[str] = []
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if token == "*":
            parts.append(r" \cdot ")
        elif token in ("+", "-", "/"):
            parts.append(f" {token} ")
        else:
            parts.append(_latexify_name(token))
    return "".join(parts)


def _prior_to_str(prior: object) -> str:
    """Format a ``Prior`` object as a compact string for display."""
    dist = getattr(prior, "distribution", "?")
    params = getattr(prior, "parameters", {})
    parts = ", ".join(f"{k}={v}" for k, v in params.items())
    return f"{dist}({parts})"


def build_priors(
    spec: Spec,
    families: dict[str, str] | None = None,
    pooling: str | dict | None = None,
    latent: set[str] | None = None,
    prior_config: dict[str, object] | None = None,
    panel_info: PanelInfo | None = None,
) -> PriorTable:
    """Build a prior summary table from the model specification.

    Parameters
    ----------
    spec : Spec
        Parsed specification.
    families : dict[str, str] | None
        Per-variable distribution families.
    pooling : str | dict | None
        Pooling specification for panel models.
    latent : set[str] | None
        Latent variables (no sigma/likelihood priors emitted).
    prior_config : dict[str, Prior] | None
        Resolved prior configuration. If provided, entries are
        formatted from the actual ``Prior`` objects.

    Returns
    -------
    PriorTable
        Printable summary of all parameter priors.
    """
    if families is None:
        families = {}
    if latent is None:
        latent = set()

    has_intercepts = pooling == "partial" or (
        isinstance(pooling, dict) and pooling.get("intercept", False)
    )
    slope_vars: list[str] = []

    from pathmc.compile import (
        _is_scan_panel,
        _parse_by_var_pooling,
        get_free_predictor_columns,
    )

    by_var_entries: dict[str, dict[str, object]] = {}
    if isinstance(pooling, dict):
        slope_vars = list(pooling.get("slopes", []))
        try:
            by_var_entries = _parse_by_var_pooling(pooling, spec, require_panel=False)
        except ValueError:
            # Introspection is display-only; a malformed config will be
            # reported with full context when the model is compiled.
            pass

    coef_names = {
        n
        for n, e in by_var_entries.items()
        if e["kind"] in ("coefficient", "none_coefficient")
    }

    # Estimated initial conditions (``init_{var}``) exist only for latent
    # variables that feed a ``lag()`` term in scan-compiled panel models:
    # those are the latents whose recursion actually reads its t=0 state.
    lag_base_vars = (
        {
            term.lag_of
            for reg in spec.regressions
            for term in reg.terms
            if term.lag_of is not None
        }
        if _is_scan_panel(spec, panel_info)
        else set()
    )

    def _entry(key: str, default_str: str) -> str:
        if prior_config and key in prior_config:
            return _prior_to_str(prior_config[key])
        return default_str

    entries: dict[str, str] = {}
    seen_transform_params: set[str] = set()
    for reg in spec.regressions:
        free_cols = get_free_predictor_columns(reg, exclude_variables=coef_names)
        if free_cols:
            entries[f"beta_{reg.lhs}"] = _entry(f"beta_{reg.lhs}", "Normal(0, 10)")

        family = families.get(reg.lhs, "gaussian")
        if reg.lhs in latent:
            if family == "latent_normal":
                entries[f"sigma_{reg.lhs}"] = _entry(
                    f"sigma_{reg.lhs}", "HalfNormal(1)"
                )
            if reg.lhs in lag_base_vars:
                entries[f"init_{reg.lhs}"] = _entry(f"init_{reg.lhs}", "Normal(0, 1)")
        else:
            if family not in ("bernoulli", "poisson", "negbinomial"):
                entries[f"sigma_{reg.lhs}"] = _entry(
                    f"sigma_{reg.lhs}", "HalfNormal(1)"
                )
            if family == "negbinomial":
                entries[f"alpha_disp_{reg.lhs}"] = _entry(
                    f"alpha_disp_{reg.lhs}", "HalfNormal(1)"
                )
            if family == "studentt":
                entries[f"nu_{reg.lhs}"] = _entry(f"nu_{reg.lhs}", "Gamma(2, 0.1)")

        if has_intercepts:
            entries[f"mu_alpha_{reg.lhs}"] = _entry(
                f"mu_alpha_{reg.lhs}", "Normal(0, 10)"
            )
            entries[f"sigma_alpha_{reg.lhs}"] = _entry(
                f"sigma_alpha_{reg.lhs}", "HalfNormal(1)"
            )
            entries[f"alpha_{reg.lhs}"] = "Normal(mu_alpha, sigma_alpha)"
        for svar in slope_vars:
            term_variables = {t.variable for t in reg.terms}
            if svar in term_variables:
                entries[f"mu_slope_{reg.lhs}_{svar}"] = _entry(
                    f"mu_slope_{reg.lhs}_{svar}", "Normal(0, 10)"
                )
                entries[f"sigma_slope_{reg.lhs}_{svar}"] = _entry(
                    f"sigma_slope_{reg.lhs}_{svar}", "HalfNormal(1)"
                )
                entries[f"slope_{reg.lhs}_{svar}"] = "Normal(mu_slope, sigma_slope)"
        for term in reg.terms:
            if term.categorical is not None:
                beta_name = f"beta_{reg.lhs}_{term.variable}"
                if term.categorical.prior == "hierarchical":
                    entries[f"sigma_{beta_name}"] = _entry(
                        f"sigma_{beta_name}", "HalfNormal(1)"
                    )
                    if has_population_mean(reg, term.categorical):
                        entries[f"mu_{beta_name}"] = _entry(
                            f"mu_{beta_name}", "Normal(0, 10)"
                        )
                        entries[beta_name] = (
                            f"Normal(mu_{beta_name}, sigma_{beta_name})"
                        )
                    elif sums_to_zero(reg, term.categorical):
                        entries[beta_name] = f"ZeroSumNormal(0, sigma_{beta_name})"
                    else:
                        entries[beta_name] = f"Normal(0, sigma_{beta_name})"
                else:
                    entries[beta_name] = _entry(beta_name, "Normal(0, 10)")
            if term.transform is not None:
                _collect_transform_priors(
                    term.transform, entries, seen_transform_params, prior_config
                )
            if term.basis is not None:
                from pathmc.basis import get_basis

                basis = get_basis(term.basis.name)
                for name, description in basis.prior_descriptions(
                    reg.lhs, term.basis
                ).items():
                    entries[name] = _entry(name, description)

    # --- by_var structured pooling ---
    for name, entry in by_var_entries.items():
        if entry["kind"] == "coefficient":
            key = str(entry["key"])
            entries[f"mu_{name}_{key}"] = _entry(f"mu_{name}_{key}", "Normal(0, 10)")
            entries[f"sigma_{name}_{key}"] = _entry(
                f"sigma_{name}_{key}", "HalfNormal(1)"
            )
            entries[f"beta_{name}"] = f"Normal(mu_{name}_{key}, sigma_{name}_{key})"
        elif entry["kind"] == "none_coefficient":
            entries[f"beta_{name}"] = _entry(f"beta_{name}", "Normal(0, 10)")

    if spec.residual_covs:
        import networkx as nx

        from pathmc.residuals import residual_sd_description

        ug = nx.Graph()
        for rc in spec.residual_covs:
            ug.add_edge(rc.var1, rc.var2)
        for component in nx.connected_components(ug):
            block_name = "_".join(sorted(component))
            entries[f"chol_{block_name}"] = residual_sd_description(
                sorted(component), prior_config
            )

    return PriorTable(entries)


def _collect_transform_priors(
    tc: TransformCall,
    entries: dict[str, str],
    seen: set[str],
    prior_config: dict[str, object] | None = None,
) -> None:
    """Recursively add transform parameter priors to the entries dict."""
    from pathmc.transforms import get_transform

    if isinstance(tc.input_expr, TransformCall):
        _collect_transform_priors(tc.input_expr, entries, seen, prior_config)

    transform = get_transform(tc.name)
    for param_key, param_name in tc.params.items():
        if param_name not in seen:
            seen.add(param_name)
            if prior_config and param_name in prior_config:
                entries[param_name] = _prior_to_str(prior_config[param_name])
            else:
                pspec = transform.param_specs[param_key]
                entries[param_name] = pspec.default_prior
