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
"""Graph builder for pathmc structural models.

Converts a parsed Spec into a directed acyclic graph (DAG) with
topological ordering, node classification, and residual covariance blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

from pathmc.exceptions import CycleError
from pathmc.measurement import MeasurementInfo, expand_measurements, measurement_info
from pathmc.parse import ResidualCov, Spec, TransformCall

__all__: list[str] = []

_TIME_CARRYING_TRANSFORMS = frozenset({"adstock", "delayed_adstock", "weibull_adstock"})


def has_time_carrying_transform(call: TransformCall | None) -> bool:
    """Whether a nested transform chain carries values across time steps."""
    while call is not None:
        if call.name in _TIME_CARRYING_TRANSFORMS:
            return True
        call = call.input_expr if isinstance(call.input_expr, TransformCall) else None
    return False


@dataclass
class GraphInfo:
    """DAG representation of a structural model.

    Attributes
    ----------
    topological_order : list[str]
        Nodes in a valid topological sort of the directed graph.
    exogenous : set[str]
        Nodes with no parents (root causes).
    endogenous : set[str]
        Nodes with at least one parent (determined by other variables).
    residual_blocks : list[set[str]]
        Connected components of ``~~`` edges among observed path variables.
        Each block gets one full LKJ covariance.
    latent : set[str]
        Variables with no observed data column: declared latent mediators
        and every measurement-model factor.
    latent_factors : set[str]
        Factors defined by ``=~``. Unlike other latents they may be
        exogenous.
    residual_pairs : list[tuple[str, str]]
        Pairwise ``~~`` covariances between indicators, or between the
        disturbances of endogenous factors. Only the named pairs covary
        (lavaan semantics), so they never merge into blocks.
    factor_cov_blocks : list[set[str]]
        Exogenous factors that covary freely, as lavaan's ``sem()`` does by
        default. Empty when there are fewer than two exogenous factors.
    measurement : MeasurementInfo | None
        Factor structure, or ``None`` for a model without ``=~``.
    """

    topological_order: list[str]
    exogenous: set[str]
    endogenous: set[str]
    residual_blocks: list[set[str]] = field(default_factory=list)
    latent: set[str] = field(default_factory=set)
    latent_factors: set[str] = field(default_factory=set)
    residual_pairs: list[tuple[str, str]] = field(default_factory=list)
    factor_cov_blocks: list[set[str]] = field(default_factory=list)
    measurement: MeasurementInfo | None = None
    _dag: nx.DiGraph = field(repr=False, default_factory=nx.DiGraph)

    @property
    def pair_blocks(self) -> list[set[str]]:
        """Connected components of :attr:`residual_pairs`.

        Each component is one joint residual distribution. Only the named
        pairs inside it covary; the component exists so the compiler can
        emit one multivariate likelihood per group of linked variables.
        """
        ug = nx.Graph()
        ug.add_edges_from(self.residual_pairs)
        return [set(c) for c in nx.connected_components(ug)]

    @property
    def joint_residual_groups(self) -> list[set[str]]:
        """Every group of variables whose residuals are drawn jointly.

        The path-model ``~~`` blocks and the components of the pairwise
        measurement-model covariances. Forward sampling draws each group
        once per row, so a predictive model must name every member.
        """
        return [*self.residual_blocks, *self.pair_blocks]

    def is_measurement_edge(self, source: str, target: str) -> bool:
        """Return True if *source* is a factor measured by *target*."""
        return bool(self._dag.get_edge_data(source, target, {}).get("measurement"))

    def has_edge(self, source: str, target: str) -> bool:
        """Return True if a directed edge exists from *source* to *target*."""
        return self._dag.has_edge(source, target)

    @property
    def temporal_edges(self) -> list[tuple[str, str]]:
        """Temporal edges as ``(source, lag_node)`` pairs."""
        return [
            (u, v) for u, v, d in self._dag.edges(data=True) if d.get("temporal", False)
        ]

    @property
    def contemporaneous_dag(self) -> nx.DiGraph:
        """Subgraph with only contemporaneous (non-temporal) edges.

        Preserves all nodes from the full DAG so that isolated lag
        variables remain visible for classification and ordering.
        """
        g = nx.DiGraph()
        g.add_nodes_from(self._dag.nodes)
        g.add_edges_from(
            (u, v) for u, v, d in self._dag.edges(data=True) if not d.get("temporal")
        )
        return g


def build_graph(
    spec: Spec,
    latent: set[str] | None = None,
    identification: str = "marker",
) -> GraphInfo:
    """Build a DAG from a parsed specification.

    Measurement statements (``=~``) are expanded first, so each factor is a
    latent node with an edge to every indicator.

    Parameters
    ----------
    spec : Spec
        Parsed model specification (from ``parse_spec``).
    latent : set[str] | None
        Variables to treat as latent (unobserved deterministic mediators).
        Must be endogenous (appear as LHS of a regression). Factors are
        added automatically and may be exogenous.
    identification : {"marker", "std_lv"}
        Factor scaling used when expanding ``=~`` statements.

    Returns
    -------
    GraphInfo
        Graph with topological order, node classification, and residual blocks.

    Raises
    ------
    CycleError
        If the directed edges form a cycle.
    ValueError
        If a latent variable is not endogenous, or a ``~~`` statement mixes
        a measurement-model variable with an observed path variable.
    """
    if latent is None:
        latent = set()
    info = measurement_info(spec, identification) if spec.measurements else None
    factors = set(info.latent_factors) if info is not None else set()
    spec = expand_measurements(spec, identification)

    dag = nx.DiGraph()

    for reg in spec.regressions:
        dag.add_node(reg.lhs)
        for term in reg.terms:
            if term.interaction_of is not None:
                for var in term.interaction_of:
                    dag.add_node(var)
                    dag.add_edge(var, reg.lhs)
            else:
                dag.add_node(term.variable)
                dag.add_edge(term.variable, reg.lhs)

    for reg in spec.regressions:
        for term in reg.terms:
            if term.lag_of is not None:
                dag.add_edge(term.lag_of, term.variable, temporal=True)

    if info is not None:
        for factor, indicators in info.indicators.items():
            for indicator in indicators:
                dag.edges[factor, indicator]["measurement"] = True

    contemp_dag = nx.DiGraph()
    contemp_dag.add_nodes_from(dag.nodes)
    contemp_dag.add_edges_from(
        (u, v) for u, v, d in dag.edges(data=True) if not d.get("temporal")
    )

    if not nx.is_directed_acyclic_graph(contemp_dag):
        cycles = list(nx.simple_cycles(contemp_dag))
        cycle_str = " -> ".join(cycles[0] + [cycles[0][0]]) if cycles else "unknown"
        raise CycleError(
            f"Cycle detected: {cycle_str}. "
            "The structural model must be a directed acyclic graph (DAG). "
            "Remove or reverse an edge to break the cycle."
        )

    topological_order = list(nx.topological_sort(contemp_dag))

    endogenous = {reg.lhs for reg in spec.regressions}
    exogenous = set(dag.nodes) - endogenous

    for var in latent - factors:
        if var not in endogenous:
            raise ValueError(
                f"Latent variable '{var}' is not endogenous "
                f"(no regression equation). Only variables on the left-hand "
                f"side of a regression can be declared latent."
            )

    sem_vars = factors | (info.observed_indicators if info is not None else set())
    path_covs, residual_pairs = _split_residual_covs(
        spec.residual_covs, sem_vars, factors, endogenous
    )
    residual_blocks = _build_residual_blocks(path_covs)
    exogenous_factors = factors - endogenous
    factor_cov_blocks = [set(exogenous_factors)] if len(exogenous_factors) >= 2 else []

    block_vars = set().union(*residual_blocks) if residual_blocks else set()
    pair_vars = {v for pair in residual_pairs for v in pair}
    unknown_vars = (block_vars | pair_vars) - set(dag.nodes)
    if unknown_vars:
        sorted_vars = ", ".join(f"'{v}'" for v in sorted(unknown_vars))
        raise ValueError(
            f"Unknown variable(s) in residual covariance (~~): "
            f"{sorted_vars}. Every ~~ endpoint must be a variable that "
            f"appears elsewhere in the model (as a regression LHS or RHS "
            f"term). Available variables: {sorted(dag.nodes)}"
        )

    latent_in_blocks = latent & block_vars
    if latent_in_blocks:
        sorted_vars = ", ".join(f"'{v}'" for v in sorted(latent_in_blocks))
        raise ValueError(
            f"Latent variable(s) {sorted_vars} cannot appear in a residual "
            f"covariance block (~~). Latent variables have no observed data, "
            f"so residual covariance is undefined. Remove them from ~~ or "
            f"from the latent list."
        )

    return GraphInfo(
        topological_order=topological_order,
        exogenous=exogenous,
        endogenous=endogenous,
        residual_blocks=residual_blocks,
        latent=latent | factors,
        latent_factors=factors,
        residual_pairs=residual_pairs,
        factor_cov_blocks=factor_cov_blocks,
        measurement=info,
        _dag=dag,
    )


def _split_residual_covs(
    residual_covs: list[ResidualCov],
    sem_vars: set[str],
    factors: set[str],
    endogenous: set[str],
) -> tuple[list[ResidualCov], list[tuple[str, str]]]:
    """Separate observed-path ``~~`` blocks from measurement-model pairs.

    Exogenous factors already covary as one implicit block, so a ``~~``
    between two of them adds nothing and is dropped.
    """
    path_covs: list[ResidualCov] = []
    pairs: list[tuple[str, str]] = []
    for rc in residual_covs:
        in_sem = {rc.var1 in sem_vars, rc.var2 in sem_vars}
        if in_sem == {False}:
            path_covs.append(rc)
            continue
        if in_sem == {True, False}:
            raise ValueError(
                f"'{rc.var1} ~~ {rc.var2}' joins a measurement-model variable "
                "with an observed path variable. Residual covariances pair "
                "two indicators, two endogenous factors, or two observed "
                "path variables. Drop the statement, or measure the path "
                "variable with its own factor."
            )
        kinds = {"factor" if v in factors else "indicator" for v in (rc.var1, rc.var2)}
        if kinds == {"factor", "indicator"}:
            raise ValueError(
                f"'{rc.var1} ~~ {rc.var2}' pairs a factor with an indicator, "
                "which has no residual covariance. Drop the statement."
            )
        if kinds == {"factor"}:
            exogenous = {v for v in (rc.var1, rc.var2) if v not in endogenous}
            if len(exogenous) == 2:
                continue
            if exogenous:
                raise ValueError(
                    f"'{rc.var1} ~~ {rc.var2}' pairs an exogenous factor with "
                    "the disturbance of an endogenous factor. Add a "
                    "structural path between them instead, or drop the "
                    "statement."
                )
        pair = tuple(sorted((rc.var1, rc.var2)))
        if pair not in pairs:
            pairs.append(pair)  # type: ignore[arg-type]
    return path_covs, pairs


def _build_residual_blocks(residual_covs: list[ResidualCov]) -> list[set[str]]:
    """Find connected components from ``~~`` declarations."""
    if not residual_covs:
        return []

    ug = nx.Graph()
    for rc in residual_covs:
        ug.add_edge(rc.var1, rc.var2)

    return [comp for comp in nx.connected_components(ug)]
