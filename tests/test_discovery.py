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
"""Tests for pathmc.discovery (TBFPC causal-discovery front end)."""

import itertools
import warnings
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import pathmc
from pathmc import TBFPC
from pathmc import TestResult as _TestResult  # aliased: avoid pytest collection

TEST_RESULT_KEYS = {
    "bic0",
    "bic1",
    "delta_bic",
    "logBF10",
    "BF10",
    "independent",
    "conditioning_set",
}


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------


def _make(**kwargs) -> TBFPC:
    """Construct a TBFPC while suppressing the experimental UserWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TBFPC(**kwargs)


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Fixed standardized synthetic dataset matching the docstring example.

    A <- C, D <- C, B <- A, Y <- B + D + C (with target Y).
    """
    rng = np.random.default_rng(7)
    n = 2000
    C = rng.gamma(2, 1, n)
    A = 0.7 * C + rng.gamma(2, 1, n)
    D = 0.5 * C + rng.gamma(2, 1, n)
    B = 0.8 * A + rng.gamma(2, 1, n)
    Y = 0.9 * B + 0.6 * D + 0.7 * C + rng.gamma(2, 1, n)
    df = pd.DataFrame({"A": A, "B": B, "C": C, "D": D, "Y": Y})
    return (df - df.mean()) / df.std()


DRIVERS = ["A", "B", "C", "D"]


# ---------------------------------------------------------------------------
# __init__ warning
# ---------------------------------------------------------------------------


def test_init_emits_experimental_warning():
    with pytest.warns(UserWarning, match="experimental"):
        TBFPC(target="Y")


# ---------------------------------------------------------------------------
# Construction validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rule", ["bogus", "anything", "Any", ""])
def test_invalid_target_edge_rule_raises(rule):
    with pytest.raises(ValueError, match="target_edge_rule"):
        _make(target="Y", target_edge_rule=rule)


@pytest.mark.parametrize("bad_target", ["", 123, None, 1.5, ("Y",)])
def test_invalid_target_raises(bad_target):
    with pytest.raises(ValueError, match="target"):
        _make(target=bad_target)


@pytest.mark.parametrize("bad_thresh", [0, 0.0, -1.0, -5])
def test_non_positive_bf_thresh_raises(bad_thresh):
    with pytest.raises(ValueError, match="bf_thresh"):
        _make(target="Y", bf_thresh=bad_thresh)


@pytest.mark.parametrize(
    "required",
    [[("A", "C")], [("C", "A")]],
)
def test_required_conflicting_with_forbidden_raises(required):
    with pytest.raises(ValueError, match="conflict"):
        _make(
            target="Y",
            forbidden_edges=[("A", "C")],
            required_edges=required,
        )


@pytest.mark.parametrize("arg_name", ["forbidden_edges", "required_edges"])
def test_malformed_edges_raise(arg_name):
    # A non-pair entry should be rejected by _coerce_edges.
    with pytest.raises(ValueError):
        _make(target="Y", **{arg_name: [("A",)]})


# ---------------------------------------------------------------------------
# Parameter sweep over the public surface
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rule", ["any", "conservative", "fullS"])
@pytest.mark.parametrize("bf_thresh", [1.0, 3.0])
@pytest.mark.parametrize(
    "forbidden",
    [None, [("A", "C")], [("A", "B")]],
)
def test_param_sweep_public_surface(synthetic_df, rule, bf_thresh, forbidden):
    model = _make(
        target="Y",
        target_edge_rule=rule,
        bf_thresh=bf_thresh,
        forbidden_edges=forbidden,
    )
    returned = model.fit(synthetic_df, drivers=DRIVERS)
    assert returned is model

    # summary()
    summary = model.summary()
    assert isinstance(summary, str)
    assert "=== Directed edges ===" in summary
    assert "=== Undirected edges ===" in summary
    assert "=== Number of CI tests run ===" in summary

    # to_digraph()
    dot = model.to_digraph()
    assert isinstance(dot, str)
    assert dot.startswith("digraph G {")

    # directed / undirected edges are sorted lists of 2-tuples of str
    for getter in (model.get_directed_edges, model.get_undirected_edges):
        edges = getter()
        assert isinstance(edges, list)
        for e in edges:
            assert isinstance(e, tuple)
            assert len(e) == 2
            assert all(isinstance(x, str) for x in e)
        assert edges == sorted(edges)

    # forbidden pairs never appear in either direction
    for fb in forbidden or []:
        u, v = fb
        directed = model.get_directed_edges()
        undirected = model.get_undirected_edges()
        assert (u, v) not in directed
        assert (v, u) not in directed
        assert tuple(sorted((u, v))) not in undirected


# ---------------------------------------------------------------------------
# fit input validation
# ---------------------------------------------------------------------------


def test_fit_missing_driver_column_raises(synthetic_df):
    model = _make(target="Y")
    with pytest.raises(KeyError):
        model.fit(synthetic_df, drivers=["A", "B", "NOPE"])


def test_required_edge_unknown_node_raises_on_fit(synthetic_df):
    model = _make(target="Y", required_edges=[("A", "ZZZ")])
    with pytest.raises(ValueError, match="unknown nodes"):
        model.fit(synthetic_df, drivers=DRIVERS)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def test_key_is_sorted():
    model = _make(target="Y")
    assert model._key("B", "A") == ("A", "B")
    assert model._key("A", "B") == ("A", "B")


def test_set_sep_records_set():
    model = _make(target="Y")
    model._set_sep("A", "B", ["C"])
    assert model.sep_sets[("A", "B")] == {"C"}
    # keyed by sorted pair regardless of call order
    model._set_sep("B", "A", ["D"])
    assert model.sep_sets[("A", "B")] == {"D"}


def test_has_forbidden_both_directions():
    model = _make(target="Y", forbidden_edges=[("A", "C")])
    assert model._has_forbidden("A", "C") is True
    assert model._has_forbidden("C", "A") is True
    assert model._has_forbidden("A", "B") is False


def test_is_required_directional():
    model = _make(target="Y", required_edges=[("B", "Y")])
    assert model._is_required("B", "Y") is True
    assert model._is_required("Y", "B") is False


# ---------------------------------------------------------------------------
# Forbidden edge behaviour
# ---------------------------------------------------------------------------


def test_forbidden_edge_ci_independent_and_absent(synthetic_df):
    model = _make(target="Y", forbidden_edges=[("A", "Y")])

    model.fit(synthetic_df, drivers=DRIVERS)
    directed = model.get_directed_edges()
    undirected = model.get_undirected_edges()
    assert ("A", "Y") not in directed
    assert ("Y", "A") not in directed
    assert ("A", "Y") not in undirected
    assert tuple(sorted(("A", "Y"))) not in undirected


# ---------------------------------------------------------------------------
# Required edge behaviour
# ---------------------------------------------------------------------------


def test_required_edge_behaviour(synthetic_df):
    model = _make(target="Y", required_edges=[("B", "Y")])
    model.fit(synthetic_df, drivers=DRIVERS)

    assert ("B", "Y") in model.get_directed_edges()

    dot = model.to_digraph()
    assert "color=darkgreen" in dot

    summary = model.summary()
    assert "B -> Y [required]" in summary

    results = model.get_test_results("B", "Y")
    assert any(r.get("forced") is True for r in results)


# ---------------------------------------------------------------------------
# get_all_cdags_from_cpdag
# ---------------------------------------------------------------------------


def test_cdags_single_dag_when_no_undirected():
    # A fully directed CPDAG (no dashed edges) -> exactly one DAG.
    model = _make(target="Y", required_edges=[("A", "Y")])
    # Build a model state with only a directed edge and no undirected edges.
    model.nodes_ = ["A", "Y"]
    model._adj_directed = {("A", "Y")}
    model._adj_undirected = set()
    cdags = model.get_all_cdags_from_cpdag()
    assert isinstance(cdags, list)
    assert len(cdags) == 1
    assert cdags[0].startswith("digraph G {")
    assert "dashed" not in cdags[0]


def test_cdags_from_dot_with_undirected_edge():
    # CPDAG DOT with a single dashed/dir=none undirected edge A--B.
    dot = (
        "digraph G {\n"
        "  node [shape=ellipse];\n"
        '  "A";\n'
        '  "B";\n'
        '  "Y" [style=filled, fillcolor="#eef5ff"];\n'
        '  "A" -> "Y";\n'
        '  "A" -> "B" [style=dashed, dir=none];\n'
        "}"
    )
    model = _make(target="Y")
    cdags = model.get_all_cdags_from_cpdag(dot_cpdag=dot)
    assert isinstance(cdags, list)
    # A--B has two acyclic orientations; both are valid.
    assert len(cdags) == 2
    for c in cdags:
        assert c.startswith("digraph")
        assert "dashed" not in c


def test_cdags_multiple_orientations_on_fitted_model(synthetic_df):
    model = _make(target="Y", target_edge_rule="fullS")
    model.fit(synthetic_df, drivers=DRIVERS)
    assert len(model.get_undirected_edges()) > 0
    cdags = model.get_all_cdags_from_cpdag()
    assert len(cdags) > 1
    for c in cdags:
        assert c.startswith("digraph")
        assert "dashed" not in c


def test_cdags_invalid_dot_raises():
    model = _make(target="Y")
    with pytest.raises(ValueError, match="digraph"):
        model.get_all_cdags_from_cpdag(dot_cpdag="not a graph at all")


# ---------------------------------------------------------------------------
# get_test_results
# ---------------------------------------------------------------------------


def test_get_test_results_order_invariant_and_shape(synthetic_df):
    model = _make(target="Y", target_edge_rule="fullS")
    model.fit(synthetic_df, drivers=DRIVERS)

    forward = model.get_test_results("A", "Y")
    backward = model.get_test_results("Y", "A")
    assert forward == backward
    assert len(forward) > 0

    for entry in forward:
        assert TEST_RESULT_KEYS <= set(entry.keys())


# ---------------------------------------------------------------------------
# Determinism / recovery on the fixed synthetic dataset
# ---------------------------------------------------------------------------


def test_recovery_fullS_pins_directed_edges(synthetic_df):
    model = _make(target="Y", target_edge_rule="fullS")
    model.fit(synthetic_df, drivers=DRIVERS)
    # Compelled target edges stay directed. C—D is absent on this sample:
    # once the target is a candidate separator, the skeleton finds
    # C ⊥ D | {B, Y} (no smaller set separates) and deletes the edge.
    assert model.get_directed_edges() == [("B", "Y"), ("C", "Y"), ("D", "Y")]
    assert model.get_undirected_edges() == [
        ("A", "B"),
        ("A", "C"),
    ]


def test_fitting_twice_is_deterministic(synthetic_df):
    model = _make(target="Y", target_edge_rule="fullS")
    model.fit(synthetic_df, drivers=DRIVERS)
    first_directed = model.get_directed_edges()
    first_undirected = model.get_undirected_edges()

    model.fit(synthetic_df, drivers=DRIVERS)
    assert model.get_directed_edges() == first_directed
    assert model.get_undirected_edges() == first_undirected


# ---------------------------------------------------------------------------
# Public API exports
# ---------------------------------------------------------------------------


def test_public_api_exports():
    assert pathmc.TBFPC is TBFPC
    assert pathmc.TestResult is _TestResult


# ---------------------------------------------------------------------------
# Pinned-edge recovery for the remaining target_edge_rules (regression locks)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rule", "expected_directed"),
    [
        ("any", [("B", "Y"), ("C", "Y"), ("D", "Y")]),
        ("conservative", [("A", "Y"), ("B", "Y"), ("C", "Y"), ("D", "Y")]),
    ],
)
def test_recovery_pins_directed_edges_other_rules(
    synthetic_df, rule, expected_directed
):
    model = _make(target="Y", target_edge_rule=rule)
    model.fit(synthetic_df, drivers=DRIVERS)
    # Same skeleton as the fullS pin: compelled target edges stay directed,
    # and C—D is deleted given {B, Y}.
    assert model.get_directed_edges() == expected_directed
    assert model.get_undirected_edges() == [
        ("A", "B"),
        ("A", "C"),
    ]


# ---------------------------------------------------------------------------
# Cyclic-orientation exclusion in get_all_cdags_from_cpdag
# ---------------------------------------------------------------------------


def _cyclic_cpdag_dot(*, semicolons: bool) -> str:
    """Return a CPDAG DOT with A->B, B->C and an undirected A--C edge.

    Orienting the undirected A--C edge as C->A would close the cycle
    A -> B -> C -> A, so only the A->C orientation is acyclic.
    """
    term = ";" if semicolons else ""
    return (
        "digraph G {\n"
        f"  node [shape=ellipse]{term}\n"
        f'  "A"{term}\n'
        f'  "B"{term}\n'
        f'  "C"{term}\n'
        f'  "A" -> "B"{term}\n'
        f'  "B" -> "C"{term}\n'
        f'  "A" -> "C" [style=dashed, dir=none]{term}\n'
        "}"
    )


def test_cdags_excludes_cyclic_orientation():
    dot = _cyclic_cpdag_dot(semicolons=True)
    model = _make(target="Y")
    cdags = model.get_all_cdags_from_cpdag(dot_cpdag=dot)

    # Only the A->C orientation is acyclic (C->A would close A->B->C->A).
    assert len(cdags) == 1
    surviving = cdags[0]
    assert '"A" -> "C"' in surviving
    assert '"C" -> "A"' not in surviving

    # Every returned DAG must be acyclic (verified two independent ways).
    from pathmc._dot import parse_dot as _parse_dot

    for c in cdags:
        nodes, directed, undirected = _parse_dot(c)
        assert not undirected  # fully oriented, no dashed edges remain
        graph = nx.DiGraph()
        graph.add_nodes_from(nodes)
        graph.add_edges_from(directed)
        assert nx.is_directed_acyclic_graph(graph)
        assert TBFPC._is_acyclic(nodes, directed)


# ---------------------------------------------------------------------------
# Semicolon-less external dot_cpdag parses identically
# ---------------------------------------------------------------------------


def test_cdags_semicolonless_dot_matches_semicolon_version():
    model = _make(target="Y")
    with_semis = model.get_all_cdags_from_cpdag(
        dot_cpdag=_cyclic_cpdag_dot(semicolons=True)
    )
    without_semis = model.get_all_cdags_from_cpdag(
        dot_cpdag=_cyclic_cpdag_dot(semicolons=False)
    )
    assert len(without_semis) == len(with_semis)


# ---------------------------------------------------------------------------
# Log-space independence decision / inf-BF10 contract
# ---------------------------------------------------------------------------


def test_ci_independent_log_space_handles_inf_bf10():
    # A near-deterministic dependent pair: BF10 overflows float64 but the
    # log-space decision must still resolve to "dependent".
    rng = np.random.default_rng(123)
    n = 2000
    x = rng.normal(size=n)
    y = 5.0 * x + 1e-6 * rng.normal(size=n)
    df = pd.DataFrame({"X": x, "Y": y})
    df = (df - df.mean()) / df.std()

    model = _make(target="Y")
    assert model._tested_independent(df, "X", "Y", []) is False

    result = model.test_results[("X", "Y", frozenset())]
    assert np.isinf(result["BF10"])
    assert np.isfinite(result["logBF10"])
    assert result["independent"] is False


# ---------------------------------------------------------------------------
# max_conditioning_set_size
# ---------------------------------------------------------------------------


def test_max_conditioning_set_size_is_validated():
    with pytest.raises(TypeError, match="max_conditioning_set_size"):
        _make(target="Y", max_conditioning_set_size=2.0)
    with pytest.raises(ValueError, match="non-negative"):
        _make(target="Y", max_conditioning_set_size=-1)


def test_max_conditioning_set_size_bounds_search(synthetic_df):
    # A smaller cap means strictly fewer conditioning sets are ever tested.
    shallow = _make(target="Y", max_conditioning_set_size=0)
    shallow.fit(synthetic_df, drivers=DRIVERS)
    deep = _make(target="Y", max_conditioning_set_size=3)
    deep.fit(synthetic_df, drivers=DRIVERS)
    max_cond_shallow = max(len(k[2]) for k in shallow.test_results)
    assert max_cond_shallow == 0
    assert len(deep.test_results) > len(shallow.test_results)


# ---------------------------------------------------------------------------
# Markov-equivalence-class membership of enumerated DAGs
# ---------------------------------------------------------------------------


def test_cdags_exclude_orientations_outside_equivalence_class():
    # Path CPDAG A -- B -- C (no A--C edge). The Markov equivalence class has
    # exactly three members: the chains A->B->C, C->B->A, and the fork
    # A<-B->C. The collider A->B<-C adds a new v-structure and is NOT a member,
    # so it must not be returned.
    dot = (
        "digraph G {\n"
        '  "A";\n'
        '  "B";\n'
        '  "C";\n'
        '  "A" -> "B" [style=dashed, dir=none];\n'
        '  "B" -> "C" [style=dashed, dir=none];\n'
        "}"
    )
    model = _make(target="Y")
    cdags = model.get_all_cdags_from_cpdag(dot_cpdag=dot)
    # 4 acyclic orientations exist, but the collider is filtered out -> 3.
    assert len(cdags) == 3
    for c in cdags:
        assert pathmc.same_markov_equivalence_class(c, dot)


def test_cdags_are_all_markov_equivalent_to_cpdag(synthetic_df):
    # Every enumerated DAG must be a member of the CPDAG's equivalence class.
    model = _make(target="Y", target_edge_rule="fullS")
    model.fit(synthetic_df, drivers=DRIVERS)
    cpdag = model.to_digraph()
    cdags = model.get_all_cdags_from_cpdag()
    assert len(cdags) > 0
    for c in cdags:
        assert pathmc.same_markov_equivalence_class(c, cpdag)


# ---------------------------------------------------------------------------
# v-structure orientation in fit (identifiable colliders vs reversible edges)
# ---------------------------------------------------------------------------


def _collider_df() -> pd.DataFrame:
    """Standardized data from the collider A -> B <- C, with B -> Y."""
    rng = np.random.default_rng(0)
    n = 4000
    A = rng.normal(size=n)
    C = rng.normal(size=n)
    B = A + C + rng.normal(size=n)
    Y = B + rng.normal(size=n)
    df = pd.DataFrame({"A": A, "B": B, "C": C, "Y": Y})
    return (df - df.mean()) / df.std()


def _chain_df() -> pd.DataFrame:
    """Standardized data from the chain A -> B -> C, with B -> Y."""
    rng = np.random.default_rng(1)
    n = 4000
    A = rng.normal(size=n)
    B = A + rng.normal(size=n)
    C = B + rng.normal(size=n)
    Y = B + rng.normal(size=n)
    df = pd.DataFrame({"A": A, "B": B, "C": C, "Y": Y})
    return (df - df.mean()) / df.std()


def test_fit_orients_identifiable_collider():
    # A -> B <- C is identifiable: A and C are marginally independent, so B is
    # absent from sepset(A, C) and the v-structure must be oriented. The class
    # is then a singleton -> exactly one enumerated DAG, equal to the collider.
    model = _make(target="Y", target_edge_rule="any")
    model.fit(_collider_df(), drivers=["A", "B", "C"])

    directed = model.get_directed_edges()
    assert ("A", "B") in directed
    assert ("C", "B") in directed
    assert model.get_undirected_edges() == []

    cdags = model.get_all_cdags_from_cpdag()
    assert len(cdags) == 1
    collider = "digraph { A -> B; C -> B; B -> Y; }"
    assert pathmc.same_markov_equivalence_class(cdags[0], collider)


def test_fit_preserves_reversible_cpdag():
    # The chain A -- B -- C has no collider (B is in sepset(A, C)), so both
    # edges stay reversible: a genuine multi-member CPDAG must survive.
    model = _make(target="Y", target_edge_rule="any")
    model.fit(_chain_df(), drivers=["A", "B", "C"])

    assert len(model.get_undirected_edges()) > 0
    cdags = model.get_all_cdags_from_cpdag()
    assert len(cdags) > 1
    cpdag = model.to_digraph()
    for c in cdags:
        assert pathmc.same_markov_equivalence_class(c, cpdag)


def _strong_linear_df(columns: dict[str, np.ndarray]) -> pd.DataFrame:
    """Standardize columns from the n=8000, coefficient 1.6, noise sd 0.3 probes."""
    df = pd.DataFrame(columns)
    return (df - df.mean()) / df.std()


def _mediator_with_child_df() -> pd.DataFrame:
    """Standardized data from ``A → Y → B``, ``C → Y``."""
    rng = np.random.default_rng(1)
    n = 8000
    coef, sd = 1.6, 0.3
    a = rng.normal(size=n)
    c = rng.normal(size=n)
    y = coef * a + coef * c + rng.normal(scale=sd, size=n)
    b = coef * y + rng.normal(scale=sd, size=n)
    return _strong_linear_df({"A": a, "B": b, "C": c, "Y": y})


def _reversible_fork_df() -> pd.DataFrame:
    """Standardized data from ``B → A ← C``, ``B → Y`` (``Y`` is a sink)."""
    rng = np.random.default_rng(1)
    n = 8000
    coef, sd = 1.6, 0.3
    b = rng.normal(size=n)
    c = rng.normal(size=n)
    a = coef * b + coef * c + rng.normal(scale=sd, size=n)
    y = coef * b + rng.normal(scale=sd, size=n)
    return _strong_linear_df({"A": a, "B": b, "C": c, "Y": y})


def _chain_with_sink_df(seed: int) -> pd.DataFrame:
    """Standardized data from ``A → B → C``, ``B → Y``."""
    rng = np.random.default_rng(seed)
    n = 8000
    coef, sd = 1.6, 0.3
    a = rng.normal(size=n)
    b = coef * a + rng.normal(scale=sd, size=n)
    c = coef * b + rng.normal(scale=sd, size=n)
    y = coef * b + rng.normal(scale=sd, size=n)
    return _strong_linear_df({"A": a, "B": b, "C": c, "Y": y})


def _collider_at_b_df() -> pd.DataFrame:
    """Standardized data from the collider ``A → B ← C``."""
    rng = np.random.default_rng(1)
    n = 8000
    coef, sd = 1.6, 0.3
    a = rng.normal(size=n)
    c = rng.normal(size=n)
    b = coef * a + coef * c + rng.normal(scale=sd, size=n)
    return _strong_linear_df({"A": a, "B": b, "C": c})


def test_target_with_a_child_separates_drivers_and_orients_outward():
    # A → Y → B, C → Y. Given Y, A ⊥ B and C ⊥ B, so the driver skeleton must
    # drop those edges. The collider A → Y ← C plus Meek R1 compels Y → B;
    # committing every target edge toward Y reverses that compelled edge.
    model = _make(target="Y", target_edge_rule="any", bf_thresh=1.0)
    model.fit(_mediator_with_child_df(), drivers=["A", "B", "C"])

    assert model.get_directed_edges() == [("A", "Y"), ("C", "Y"), ("Y", "B")]
    assert model.get_undirected_edges() == []
    true = "digraph { A -> Y; C -> Y; Y -> B; }"
    assert pathmc.same_markov_equivalence_class(model.to_digraph(), true)
    cdags = model.get_all_cdags_from_cpdag()
    assert len(cdags) == 1
    assert pathmc.same_markov_equivalence_class(cdags[0], true)


def test_required_collider_side_does_not_reverse_the_other_parent():
    # A → Y is required, so that side is already directed when colliders are
    # read. C must still point into Y: skipping the mixed triple lets Meek R1
    # treat A → Y — C as a non-collider and orient Y → C.
    model = _make(
        target="Y",
        target_edge_rule="any",
        bf_thresh=1.0,
        required_edges=[("A", "Y")],
    )
    model.fit(_mediator_with_child_df(), drivers=["A", "B", "C"])

    assert model.get_directed_edges() == [("A", "Y"), ("C", "Y"), ("Y", "B")]
    assert ("Y", "C") not in model.get_directed_edges()
    assert model.get_undirected_edges() == []
    cdags = model.get_all_cdags_from_cpdag()
    assert cdags
    true = "digraph { A -> Y; C -> Y; Y -> B; }"
    assert pathmc.same_markov_equivalence_class(model.to_digraph(), true)
    assert pathmc.same_markov_equivalence_class(cdags[0], true)


def test_reversible_target_edge_stays_undirected_and_both_dags_are_enumerated():
    # Fork B → A ← C, B → Y. Compelled edges are only the collider into A.
    # B—Y is reversible: forcing it toward Y drops the other MEC member even
    # though same_markov_equivalence_class still accepts that DAG.
    model = _make(target="Y", target_edge_rule="any", bf_thresh=1.0)
    model.fit(_reversible_fork_df(), drivers=["A", "B", "C"])

    assert model.get_directed_edges() == [("B", "A"), ("C", "A")]
    assert model.get_undirected_edges() == [("B", "Y")]
    cdags = model.get_all_cdags_from_cpdag()
    assert len(cdags) == 2
    assert sum('"B" -> "Y"' in dag for dag in cdags) == 1
    assert sum('"Y" -> "B"' in dag for dag in cdags) == 1
    cpdag = model.to_digraph()
    for dag in cdags:
        assert pathmc.same_markov_equivalence_class(dag, cpdag)


def test_forbidden_driver_edge_keeps_compelled_target_orientation():
    # A → Y → B, C → Y, with A—B forbidden. The real separator is {Y}.
    # Storing the forbidden short-circuit's untested empty set makes A—Y—B
    # look like a collider and reverses the compelled Y → B.
    model = _make(
        target="Y",
        target_edge_rule="any",
        bf_thresh=1.0,
        forbidden_edges=[("A", "B")],
    )
    model.fit(_mediator_with_child_df(), drivers=["A", "B", "C"])

    assert model.get_directed_edges() == [("A", "Y"), ("C", "Y"), ("Y", "B")]
    assert model.get_undirected_edges() == []
    assert model.sep_sets[("A", "B")] == {"Y"}
    true = "digraph { A -> Y; C -> Y; Y -> B; }"
    assert pathmc.same_markov_equivalence_class(model.to_digraph(), true)


@pytest.mark.parametrize("seed", [1, 2, 3, 7, 11])
def test_forbidden_chain_nonedge_keeps_compelled_orientation(seed):
    # A → B → C, B → Y. A → B is required and A—C is forbidden. The real
    # separator is {B}. An untested empty separator orients the chain backward.
    model = _make(
        target="Y",
        target_edge_rule="any",
        bf_thresh=1.0,
        required_edges=[("A", "B")],
        forbidden_edges=[("A", "C")],
    )
    model.fit(_chain_with_sink_df(seed), drivers=["A", "B", "C"])

    assert ("B", "C") in model.get_directed_edges()
    assert ("C", "B") not in model.get_directed_edges()
    assert ("B", "Y") in model.get_directed_edges()
    assert ("A", "C") not in model.get_directed_edges()
    assert ("C", "A") not in model.get_directed_edges()
    assert model.sep_sets[("A", "C")] == {"B"}
    true = "digraph { A -> B; B -> C; B -> Y; }"
    assert pathmc.same_markov_equivalence_class(model.to_digraph(), true)


def test_forbidden_nonedge_on_a_collider_still_orients_inward():
    # A → B ← C, with A → B required and A—C forbidden. The empty set does
    # separate A and C, and B is not in it. Skipping the forbidden pair in
    # collider detection lets Meek R1 orient B → C.
    model = _make(
        target="B",
        target_edge_rule="any",
        bf_thresh=1.0,
        required_edges=[("A", "B")],
        forbidden_edges=[("A", "C")],
    )
    model.fit(_collider_at_b_df(), drivers=["A", "C"])

    assert model.get_directed_edges() == [("A", "B"), ("C", "B")]
    assert ("B", "C") not in model.get_directed_edges()
    assert model.get_undirected_edges() == []
    assert model.sep_sets[("A", "C")] == set()
    tested = model.get_test_results("A", "C")
    assert any(
        r["independent"] and r["conditioning_set"] == [] and not r.get("forced")
        for r in tested
    )


def test_fit_rejects_required_arrow_out_of_a_learned_collider():
    df = _collider_at_b_df()
    unconstrained = _make(target="B").fit(df, drivers=["A", "C"])
    assert unconstrained.sep_sets[("A", "C")] == set()
    assert unconstrained.get_directed_edges() == [("A", "B"), ("C", "B")]

    constrained = _make(target="B", required_edges=[("B", "A")])
    with pytest.raises(ValueError, match="no consistent DAG extension"):
        constrained.fit(df, drivers=["A", "C"])


def test_fit_rejects_required_arrows_into_a_learned_noncollider():
    df = _mediator_with_child_df()
    unconstrained = _make(target="Y").fit(df, drivers=["A", "B"])
    assert unconstrained.sep_sets[("A", "B")] == {"Y"}
    assert unconstrained.get_undirected_edges() == [("A", "Y"), ("B", "Y")]

    constrained = _make(target="Y", required_edges=[("A", "Y"), ("B", "Y")])
    with pytest.raises(ValueError, match="no consistent DAG extension"):
        constrained.fit(df, drivers=["A", "B"])


def test_fit_rejects_inconsistent_conservative_orientations():
    rng = np.random.default_rng(1)
    y = rng.normal(size=8000)
    b = 1.6 * y + rng.normal(size=len(y))
    c = 1.98 * y + rng.normal(size=len(y))
    d = 1.5 * b + 1.9 * c + rng.normal(size=len(y))
    a = 1.035 * d + rng.normal(size=len(y))
    df = _strong_linear_df({"Y": y, "B": b, "C": c, "D": d, "A": a})
    model = _make(
        target="Y", target_edge_rule="conservative", required_edges=[("Y", "B")]
    )
    model.fit(df, drivers=["B"])
    previous_graph = model.to_digraph()

    # Retaining conservative target adjacencies can make the collider
    # evidence incompatible with the true required edge Y -> B.
    with pytest.raises(ValueError, match="no consistent DAG extension"):
        model.fit(df, drivers=DRIVERS)

    assert model.to_digraph() == previous_graph
    assert model.get_directed_edges() == [("Y", "B")]
    assert len(model.get_all_cdags_from_cpdag()) == 1


def test_fit_rejects_chordless_cycle_without_colliders(monkeypatch):
    # Simulate CI results that leave A -- B -- C -- Y -- A with no identified
    # collider. Every acyclic orientation would introduce one.
    separators = {
        frozenset(("A", "C")): {"B", "Y"},
        frozenset(("B", "Y")): {"A", "C"},
    }

    def independent(df, x, y, cond):
        return set(cond) == separators.get(frozenset((x, y)))

    model = _make(target="Y")
    monkeypatch.setattr(model, "_tested_independent", independent)
    with pytest.raises(ValueError, match="no consistent DAG extension"):
        model.fit(pd.DataFrame(), drivers=["A", "B", "C"])

    assert model.get_directed_edges() == []
    assert model.get_undirected_edges() == []


@pytest.mark.parametrize(
    "required",
    [[("Y", "A"), ("A", "Y")], [("Y", "A"), ("A", "B"), ("B", "Y")]],
)
def test_required_cycle_raises_before_ci_tests(required):
    model = _make(target="Y", required_edges=required)
    with pytest.raises(ValueError, match="required_edges contains a directed cycle"):
        model.fit(pd.DataFrame(), drivers=["A", "B"])


def test_meek_closure_with_required_edge_orients_the_compelled_edge():
    rng = np.random.default_rng(1)
    a = rng.normal(size=8000)
    c = 1.4 * a + rng.normal(size=len(a))
    y = 0.8 * a + 1.3 * c + rng.normal(size=len(a))
    b = 0.65 * c + 0.9 * y + rng.normal(size=len(a))
    df = _strong_linear_df({"A": a, "C": c, "Y": y, "B": b})

    # A -> Y -> B and C -- A, with A and B nonadjacent. If B -> C, then
    # avoiding a new collider would require C -> A, closing the cycle.
    model = _make(target="Y", required_edges=[("A", "Y")]).fit(
        df, drivers=["A", "B", "C"]
    )
    assert model.get_directed_edges() == [("A", "Y"), ("C", "B"), ("Y", "B")]
    assert model.get_undirected_edges() == [("A", "C"), ("C", "Y")]
    assert len(model.get_all_cdags_from_cpdag()) == 3


@pytest.mark.parametrize("phase", ["_test_target_edges", "_test_driver_skeleton"])
def test_first_ci_separator_stops_generating_conditioning_sets(monkeypatch, phase):
    drivers = ["A", "B", "C", "D"]

    def guarded_combinations(items, size):
        if items is not drivers and size:
            pytest.fail("Generated a nonempty conditioning set after separation")
        return itertools.combinations(items, size)

    monkeypatch.setattr(
        pathmc.discovery, "it", SimpleNamespace(combinations=guarded_combinations)
    )
    model = _make(target="Y")
    monkeypatch.setattr(model, "_tested_independent", lambda *args: True)
    getattr(model, phase)(pd.DataFrame(), drivers)
    assert model.sep_sets
    assert not any(model.sep_sets.values())
