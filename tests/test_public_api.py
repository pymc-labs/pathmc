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
"""Tests for the supported public API surface."""

from __future__ import annotations

from importlib import import_module

import pathmc


def test_top_level_public_api_is_explicit() -> None:
    assert pathmc.__all__ == [
        "AdjustmentModel",
        "Basis",
        "TBFPC",
        "BuildModelFromDAG",
        "DoResult",
        "EffectResult",
        "EstimandResult",
        "FalsificationResult",
        "FitMeasures",
        "ImplicationTestResult",
        "InterpretResult",
        "ParamSpec",
        "PathModel",
        "PlaceboRefutationResult",
        "Prior",
        "SEMReport",
        "Scaling",
        "ScalingFactors",
        "SensitivityResult",
        "TestResult",
        "TimeSchedule",
        "Transform",
        "TreatmentPolicy",
        "__version__",
        "current",
        "dag_to_spec",
        "datagrid",
        "model",
        "previous",
        "register_basis",
        "register_transform",
        "same_markov_equivalence_class",
        "simulate",
        "simulate_params_template",
        "where",
    ]


def test_public_submodule_exports_are_intentional() -> None:
    expected = {
        "pathmc.compile": [],
        "pathmc.cpdag": ["same_markov_equivalence_class"],
        "pathmc.dag": ["BuildModelFromDAG", "dag_to_spec"],
        "pathmc.discovery": ["TBFPC", "TestResult"],
        "pathmc.effects": ["EffectResult"],
        "pathmc.exceptions": ["CycleError", "DuplicateEquationError", "ParseError"],
        "pathmc.falsify": ["FalsificationResult", "falsify_graph"],
        "pathmc.graph": [],
        "pathmc.identify": ["ImplicationTestResult"],
        "pathmc.idata": [],
        "pathmc.interpret": ["InterpretResult", "datagrid"],
        "pathmc.introspect": [],
        "pathmc.panel": ["InitialBaseline", "PanelInfo"],
        "pathmc.parse": [],
        "pathmc.policy": [
            "TimeSchedule",
            "TreatmentPolicy",
            "current",
            "previous",
            "where",
        ],
        "pathmc.priors": [],
        "pathmc.refute": ["PlaceboRefutationResult", "refute_placebo"],
        "pathmc.residuals": [],
        "pathmc.scaling": ["Scaling", "ScalingFactors"],
        "pathmc.sem_report": ["SEMReport"],
        "pathmc.sem_results": ["FitMeasures"],
        "pathmc.sensitivity": ["SensitivityResult"],
        "pathmc.simulate": ["DoResult", "EstimandResult"],
        "pathmc.transforms": [
            "ParamSpec",
            "Transform",
            "register_transform",
        ],
    }

    for module_name, public_names in expected.items():
        module = import_module(module_name)
        assert module.__all__ == public_names


def test_top_level_public_symbols_import() -> None:
    for name in pathmc.__all__:
        assert getattr(pathmc, name) is not None


def test_pathmc_model_is_the_callable_not_a_submodule() -> None:
    # Regression for #329: `pathmc.model` must unambiguously resolve to the
    # `model()` function, never to a submodule, regardless of import order.
    # The implementation lives in the private `pathmc._model` module so the
    # public `model` name cannot be shadowed by a same-named submodule.
    assert callable(pathmc.model)

    # Importing the implementation module directly must not clobber the
    # public attribute (the failure mode the old `pathmc/model.py` had).
    import_module("pathmc._model")
    assert callable(pathmc.model)
