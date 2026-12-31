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
"""Raw (sampled) and reported factor scales.

Factors are sampled with unit variance and an unrestricted anchor loading,
so each factor's sign has two mirror-image modes. These tests check the two
properties that make that safe: reflecting a factor's raw parameters leaves
the likelihood and every reported value unchanged, and ``simulate()``'s
inverse map from reported to raw values is exact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytensor
import pytensor.tensor as pt
import pytest

import pathmc

SPEC = """
F =~ y1 + y2 + y3
G =~ y4 + y5 + y6
G ~ F + x
"""


def _frame(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f = rng.normal(size=n)
    x = rng.normal(size=n)
    g = 0.6 * f + 0.3 * x + rng.normal(scale=0.7, size=n)
    cols = {"x": x}
    for k, (y, eta) in enumerate([
        ("y1", f),
        ("y2", f),
        ("y3", f),
        ("y4", g),
        ("y5", g),
        ("y6", g),
    ]):
        cols[y] = 1.0 + (1.0, 0.8, 1.2)[k % 3] * eta + rng.normal(scale=0.5, size=n)
    return pd.DataFrame(cols)


def _evaluate(pmodel, values: dict[str, np.ndarray], names: list[str]) -> dict:
    """Evaluate named nodes with the free RVs set to *values*."""
    fn = pytensor.function(
        list(pmodel.free_RVs),
        [pmodel[n] for n in names],
        on_unused_input="ignore",
    )
    outs = fn(*[values[rv.name] for rv in pmodel.free_RVs])
    return dict(zip(names, outs, strict=True))


def _logp(pmodel, values: dict[str, np.ndarray]) -> float:
    """Observed log density with the free RVs set to *values*."""
    logp = pmodel.compile_logp(vars=pmodel.observed_RVs, jacobian=False)
    point = {}
    for rv in pmodel.free_RVs:
        value = np.asarray(values[rv.name], dtype=float)
        transform = pmodel.rvs_to_transforms.get(rv)
        if transform is not None:
            value = transform.forward(pt.as_tensor(value), *rv.owner.inputs).eval()
        point[pmodel.rvs_to_values[rv].name] = value
    return float(logp(point))


def _block_members(name: str) -> list[str]:
    """Factors of a ``chol_{members}_raw`` or ``{members}_joint`` name."""
    core = name.removeprefix("chol_").removesuffix("_raw").removesuffix("_joint")
    return core.split("_")


def _packed_size(length: int) -> int:
    return int((np.sqrt(8 * length + 1) - 1) / 2)


def _random_raw(pmodel, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    values = {}
    for rv in pmodel.free_RVs:
        shape = tuple(int(d) for d in rv.shape.eval())
        draw = rng.normal(size=shape)
        if rv.name.startswith("sigma_"):
            draw = np.abs(draw) + 0.3
        if rv.name.startswith("lambda_marker_"):
            draw = np.abs(draw) + 0.5
        if rv.name.startswith("chol_") and rv.name.endswith("_raw"):
            k = _packed_size(draw.size)
            a = rng.normal(size=(k, k))
            draw = np.linalg.cholesky(a @ a.T + k * np.eye(k))[np.tril_indices(k)]
        values[rv.name] = draw
    return values


def _reflect(pmodel, values: dict[str, np.ndarray], factor: str) -> dict:
    """Mirror *factor*: every raw quantity that carries its sign flips."""
    out = {k: np.array(v, copy=True) for k, v in values.items()}
    out[f"lambda_marker_{factor}_raw"] = -out[f"lambda_marker_{factor}_raw"]
    for name in list(out):
        if not (name.startswith("beta_") and name.endswith("_raw")):
            continue
        lhs = name[len("beta_") : -len("_raw")]
        cols = list(pmodel.coords[f"{lhs}_predictors"])
        flip = np.ones(len(cols))
        if lhs == factor:
            flip = -flip
        if factor in cols:
            flip[cols.index(factor)] *= -1
        out[name] = out[name] * flip
    if f"{factor}_z" in out:
        out[f"{factor}_z"] = -out[f"{factor}_z"]
    for name in list(out):
        if name.startswith("chol_") and name.endswith("_raw"):
            members = _block_members(name)
            if factor not in members:
                continue
            k = len(members)
            chol = np.zeros((k, k))
            chol[np.tril_indices(k)] = out[name]
            flip = np.ones(k)
            flip[members.index(factor)] = -1.0
            cov = flip[:, None] * (chol @ chol.T) * flip[None, :]
            out[name] = np.linalg.cholesky(cov)[np.tril_indices(k)]
        elif name.endswith("_joint") and factor in _block_members(name):
            out[name][..., _block_members(name).index(factor)] *= -1.0
    if "rescov_load_b_raw" in out:
        # The first loading stays positive; the pair's covariance flips
        # through the second.
        pairs = [tuple(p.split(" ~~ ")) for p in pmodel.coords["rescov_pairs"]]
        flip = np.array([-1.0 if factor in pair else 1.0 for pair in pairs])
        out["rescov_load_b_raw"] = out["rescov_load_b_raw"] * flip
    return out


REPORTED = ["beta_y2", "beta_y3", "beta_y5", "beta_y6", "beta_G"]


@pytest.mark.parametrize("formulation", ["marginal", "conditional"])
@pytest.mark.parametrize("identification", ["marker", "std_lv"])
@pytest.mark.parametrize("factor", ["F", "G"])
def test_reflected_mode_reports_the_same_values(formulation, identification, factor):
    m = pathmc.model(
        SPEC, data=_frame(), formulation=formulation, identification=identification
    )
    pmodel = m._pymc_model
    reported = REPORTED + (
        ["lambda_marker_F", "lambda_marker_G"]
        if identification == "std_lv"
        else ["sigma_F", "sigma_G"]
    )
    if formulation == "conditional":
        reported += ["F", "G"]
    values = _random_raw(pmodel, seed=3)
    mirror = _reflect(pmodel, values, factor)
    assert not np.allclose(
        values[f"lambda_marker_{factor}_raw"], mirror[f"lambda_marker_{factor}_raw"]
    )
    np.testing.assert_allclose(_logp(pmodel, mirror), _logp(pmodel, values))
    before = _evaluate(pmodel, values, reported)
    after = _evaluate(pmodel, mirror, reported)
    for name in reported:
        np.testing.assert_allclose(after[name], before[name], err_msg=name)


BLOCKS = """
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
E1 =~ y7 + y8 + y9
E2 =~ y10 + y11 + y12
E1 ~ F1 + F2
E2 ~ F1
E1 ~~ E2
y1 ~~ y4
"""


@pytest.mark.parametrize("formulation", ["marginal", "conditional"])
@pytest.mark.parametrize("factor", ["F1", "F2", "E1", "E2"])
def test_reflection_flips_correlations_and_pair_loadings(formulation, factor):
    """A factor's correlations and covarying disturbances carry its sign too."""
    rng = np.random.default_rng(6)
    frame = pd.DataFrame(
        rng.normal(size=(50, 12)), columns=[f"y{i}" for i in range(1, 13)]
    )
    m = pathmc.model(BLOCKS, data=frame, formulation=formulation)
    pmodel = m._pymc_model
    reported = [
        "beta_y2",
        "beta_y5",
        "beta_y8",
        "beta_y11",
        "beta_E1",
        "beta_E2",
        "sigma_F1",
        "sigma_F2",
        "sigma_E1",
        "sigma_E2",
        "chol_F1_F2_corr",
        "rescov_load_a",
        "rescov_load_b",
        "rescov_corr",
    ]
    if formulation == "conditional":
        reported += ["F1", "F2", "E1", "E2"]
    values = _random_raw(pmodel, seed=8)
    mirror = _reflect(pmodel, values, factor)
    np.testing.assert_allclose(_logp(pmodel, mirror), _logp(pmodel, values))
    before = _evaluate(pmodel, values, reported)
    after = _evaluate(pmodel, mirror, reported)
    for name in reported:
        np.testing.assert_allclose(after[name], before[name], err_msg=name)


def test_std_lv_reports_a_positive_anchor_in_either_mode():
    m = pathmc.model(SPEC, data=_frame(), identification="std_lv")
    pmodel = m._pymc_model
    values = _random_raw(pmodel, seed=4)
    for sign in (1.0, -1.0):
        values["lambda_marker_F_raw"] = np.asarray(sign * 0.9)
        out = _evaluate(pmodel, values, ["lambda_marker_F"])
        np.testing.assert_allclose(out["lambda_marker_F"], 0.9)


CORRELATED = """
F1 =~ y1 + y2 + y3
F2 =~ y4 + y5 + y6
E1 =~ y7 + y8 + y9
E2 =~ y10 + y11 + y12
E1 ~ F1 + F2
E2 ~ F1
E1 ~~ E2
y1 ~~ y4
"""

PARAMS = {
    "beta_y1": [2.0],
    "beta_y2": [1.0, 0.8],
    "beta_y3": [0.0, 1.2],
    "beta_y4": [2.0],
    "beta_y5": [1.0, 0.7],
    "beta_y6": [0.0, 1.1],
    "beta_y7": [3.0],
    "beta_y8": [1.0, 0.9],
    "beta_y9": [0.0, 1.3],
    "beta_y10": [1.0],
    "beta_y11": [0.5, 0.6],
    "beta_y12": [0.0, 1.4],
    "beta_E1": [0.5, -0.3],
    "beta_E2": [0.8],
    "chol_F1_F2": np.linalg.cholesky(np.array([[1.0, 0.4], [0.4, 1.0]]))[
        np.tril_indices(2)
    ],
    "sigma_F1": 1.2,
    "sigma_F2": 0.8,
    "sigma_E1": 0.6,
    "sigma_E2": 1.5,
    "rescov_load_a": np.array([0.4, 0.3]),
    "rescov_load_b": np.array([0.5, -0.4]),
    **{f"sigma_y{i}": 0.5 for i in range(1, 13)},
}


def test_simulate_params_map_back_to_the_reported_values():
    """The reported values recomputed from simulate()'s raw values match."""
    from pathmc._model import _realize_factor_scales
    from pathmc.compile import compile_to_pymc
    from pathmc.graph import build_graph
    from pathmc.measurement import expand_measurements
    from pathmc.parse import parse_spec

    template = pathmc.simulate_params_template(
        CORRELATED, pd.DataFrame({"y1": np.zeros(3)})
    )
    assert set(template) == set(PARAMS)

    spec = expand_measurements(parse_spec(CORRELATED))
    graph_info = build_graph(spec)
    frame = pd.DataFrame({"y1": np.zeros(4)})
    import narwhals.stable.v1 as nw

    gen = compile_to_pymc(
        spec,
        nw.from_native(frame),
        {},
        families={f: "latent_normal" for f in graph_info.latent_factors},
        latent=set(graph_info.latent_factors),
        graph_info=graph_info,
        generative=True,
    )
    raw = _realize_factor_scales(gen, dict(PARAMS))
    values = {}
    for rv in gen.free_RVs:
        shape = tuple(int(d) for d in rv.shape.eval())
        values[rv.name] = np.broadcast_to(
            np.asarray(raw.get(rv.name, np.zeros(shape)), dtype=float), shape
        )
    reported = [
        n
        for n in PARAMS
        if n in gen.named_vars and n not in {rv.name for rv in gen.free_RVs}
    ]
    out = _evaluate(gen, values, [*reported, "chol_F1_F2_corr"])
    for name in reported:
        np.testing.assert_allclose(out[name], PARAMS[name], err_msg=name)
    np.testing.assert_allclose(out["chol_F1_F2_corr"], [[1.0, 0.4], [0.4, 1.0]])
