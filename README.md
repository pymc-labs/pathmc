# pathmc

<!-- PyPI resolves README images from absolute raw.githubusercontent.com URLs below at view time; do not move or rename docs/assets/logo_*.png or contributors.svg without updating README. -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pymc-labs/pathmc/main/docs/assets/logo_dark.png">
    <img src="https://raw.githubusercontent.com/pymc-labs/pathmc/main/docs/assets/logo_light.png" alt="pathmc logo" width="75%">
  </picture>
</p>

[![CI](https://github.com/pymc-labs/pathmc/actions/workflows/ci.yml/badge.svg)](https://github.com/pymc-labs/pathmc/actions/workflows/ci.yml)
[![Docs](https://github.com/pymc-labs/pathmc/actions/workflows/docs.yml/badge.svg)](https://pathmc.pymc-labs.com/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](https://github.com/pymc-labs/pathmc/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)

**Structural causal models with Bayesian estimation and interventional simulation via a concise DSL.**

## What is pathmc?

pathmc is a Python package for **Bayesian path analysis and structural causal modeling**. You write your causal assumptions as a small set of structural equations in a [lavaan](https://lavaan.ugent.be/)-inspired formula language, and pathmc compiles them into a generative [PyMC](https://www.pymc.io/) model in which every variable is wired through its structural parents in the DAG.

The result is a single model object that keeps the **directed acyclic graph (DAG) at the center of the workflow**. From that one object you can estimate effects with full posterior uncertainty, inspect the implied graph, check whether a causal effect is identifiable from your assumptions, falsify the graph against the data, run `do()`-operator interventions, and stress-test conclusions for unmeasured confounding, all without rewriting the model for each task.

pathmc is a good fit when you want the interpretability of path / structural equation modeling, the rigor of explicit causal identification, and the uncertainty quantification of full Bayesian inference, all in one place.

## Installation

```bash
pip install pathmc
```

pathmc requires Python ≥ 3.12 (3.12, 3.13, and 3.14) and PyMC ≥ 6.0.

## Quickstart

Pass a pandas DataFrame with columns matching the variables in your structural equations:

```python
import pandas as pd
import pathmc
from pathmc.paths import data_dir

df = pd.read_csv(data_dir / "mediation.csv")
#           X         M         Y
# 0 -1.315113 -1.534242 -0.926176
# 1  0.490564  0.187741  1.742414
# 2 -1.077202 -0.691821 -0.233461
# 3  0.077516  0.156411  1.285188
# 4  1.600833  0.232611  1.379142
# ...

spec = """
M ~ a*X
Y ~ b*M + c*X
indirect := a*b
"""

m = pathmc.model(spec, data=df)
m.fit(draws=1000, chains=2)

m.effects_summary()             # labeled coefficients + defined parameters
m.ate("Y", "X", values=(0, 1))  # average treatment effect via the do-operator
m.adjustment_sets("X", "Y")     # what to condition on for identification
m.comparisons("Y", "X")         # same estimand, or ratio/lift via comparison=

adj = m.adjustment_model("X -> Y")  # DAG-derived backdoor outcome regression
adj.fit(draws=1000, chains=2)
adj.ate(values=(0, 1))
```

The DSL mirrors lavaan: `~` defines a regression of an outcome on its parents, `label*var` attaches a name to a coefficient, and `:=` defines derived quantities (such as an indirect/mediated effect) that are tracked with full posterior uncertainty. `=~` defines a latent factor measured by observed indicators, so the same model can be a CFA or a full SEM.

## Talks

[![pathmc at PyData Global 2026](https://img.youtube.com/vi/qJEsS-CY6Qk/maxresdefault.jpg)](https://www.youtube.com/watch?v=qJEsS-CY6Qk)

[![An overview of pathmc: Bayesian structural causal modeling in PyMC](https://img.youtube.com/vi/gvhBqd9Myi8/maxresdefault.jpg)](https://www.youtube.com/watch?v=gvhBqd9Myi8)

## Capabilities

*For concepts, tutorials, and the full API reference, see the documentation at [pathmc.pymc-labs.com](https://pathmc.pymc-labs.com/).*

| Capability | What it lets you do |
| --- | --- |
| Model specification | Write structural equations in a compact lavaan-style formula language, with labeled coefficients and derived quantities such as mediated effects. |
| Latent variable models | Fit confirmatory factor analyses and structural equation models with `=~`, check them with posterior predictive fit measures, and report them in lavaan's layout with `sem_report()`. |
| Bayesian estimation | Fit with full-posterior MCMC and get coefficient and effect summaries, including standardized effects, all with quantified uncertainty. |
| Causal identification | Check whether an effect is identifiable from your DAG, find valid adjustment sets, and get warned about collider bias. |
| Regression adjustment | Derive a backdoor adjustment set from the DAG, fit a single outcome equation via `adjustment_model()`, and estimate ATE/ATT/ATU/CATE by outcome-regression standardization. |
| Graph falsification | Test the conditional independences your DAG implies against the data, including a whole-graph falsification test. |
| Interventional queries | Ask "what if?" with the `do`-operator: average and conditional treatment effects and intervention probabilities. |
| Predictions, comparisons, and slopes | Shared interpret layer on structural and adjustment models: response-scale grids, `diff`/`ratio`/`lift` contrasts, and local derivatives, with causal vs associational metadata. |
| Sensitivity analysis | Stress-test causal conclusions against unmeasured confounding. |
| Transforms & response curves | Apply nonlinear transforms such as adstock and saturation for marketing-mix and other media-response models. |
| Panel & longitudinal data | Build lagged predictors and run interventions on time-series and panel structures. |
| Inspection & visualization | Render the implied DAG, view the model equations, and inspect design matrices. |
| Simulation | Generate synthetic data from a specification for testing, teaching, and method validation. |

## Documentation

Documentation, concepts, and worked examples are available at [pathmc.pymc-labs.com](https://pathmc.pymc-labs.com/). The user guide covers the Bayesian workflow, model specification, transforms, identification, estimation approaches (structural vs regression adjustment), predictions/comparisons/slopes, standardized effects, and panel data, alongside runnable examples from foundations through applied models and the interpret gallery.

## Agent skill

pathmc ships an [Agent Skills](https://agentskills.io) skill that teaches AI coding agents how to use the library. Install it into Claude Code, Codex, Cursor or another agent with the [skills CLI](https://github.com/vercel-labs/skills):

```bash
npx skills add pymc-labs/pathmc --skill pathmc
```

The skill also ships in the wheel at `pathmc/skills/pathmc/SKILL.md`, so `great-docs skill install pathmc` installs the copy that matches your installed pathmc version.

## Contributing

Development setup, testing, and pull request guidance live in [CONTRIBUTING.md](https://github.com/pymc-labs/pathmc/blob/main/CONTRIBUTING.md).

## Citation

If you use pathmc in academic work, please cite the project using the metadata in the repository's [CITATION.cff](https://github.com/pymc-labs/pathmc/blob/main/CITATION.cff).

## Thanks to our contributors

<a href="https://github.com/pymc-labs/pathmc/graphs/contributors">
  <img src="https://raw.githubusercontent.com/pymc-labs/pathmc/main/docs/assets/contributors.svg" alt="pathmc contributors" />
</a>

The contributor image is regenerated weekly by a GitHub Actions workflow (`.github/workflows/contributors.yml`) that opens a PR when the contributor list changes.
