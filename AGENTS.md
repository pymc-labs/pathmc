# pathmc — Agent Guide

`pathmc` is a Python package for Bayesian path analysis (observed-variable SEM). It compiles a lavaan-inspired formula DSL into PyMC models, provides introspection, and supports a `do()` operator for interventional simulation.

Remember, when running into bugs or complex issues, it is not impossible we are finding bugs in external packages. In which case, flag potential issues to the user, suggesting the formation of an issue in the relevant upstream repo.

## The pathmc skill

Before writing a model spec, example, user-guide page, or docstring that uses the pathmc API, read [`pathmc/skills/pathmc/SKILL.md`](pathmc/skills/pathmc/SKILL.md). It is the guide users' agents get, and its gotchas apply here too. `skills.sh.json` points the skills CLI (`npx skills add pymc-labs/pathmc`) at `pathmc/skills/`; do not add copies or stubs of the skill under `.agents/skills/`, because the CLI would install those instead.

## Workflow

1. Add regression tests and maintain fixtures/setup for the agreed behavior. Existing fixtures may be corrected without separate approval when independent evidence shows they no longer construct the intended inputs; preserve assertions and expected results, and have an independent reviewer verify that the correction preserves the behavioral check. Changes to existing expected behavior still require human review. Never weaken assertions, narrow coverage, or skip a failing case to conceal a defect; remove obsolete tests only with evidence that their contract no longer applies.
2. Run the relevant gate tests, e.g. `uv run pytest tests/test_<module>.py -x -v`. `make test-fast` skips slow MCMC tests and the nightly job (Tier 5 plus the larger Hypothesis fuzz budget). `make test` runs the per-commit suite, including slow MCMC and the small fuzz budget, and excludes nightly Tier 5. CI runs that same selection on four computers with `make test-shard`; local `make test` stays one run and is not parameterized.
3. Run `make lint` before considering work done or committing. It runs `prek run --all-files` (ruff, ruff-format, mypy, YAML/TOML, license checks).

Before proposing or merging a PR, inspect its diff against the target branch. Review the diff stats and changed-file list, and inspect generated additions to verify that they belong to the requested change. Do this for each PR in a batch, even when CI is green. Before merging, surface any unusually large or surprising additions to the user with their size and purpose, even if they appear justified. If anything falls outside the agreed scope or its purpose is unclear, stop and flag it to the user before proceeding.

For final validation, run `make check-pr PR=<number>` for an existing pull request, or `make check-merge BASE=main` before creating one. These check the current target branch merged with the committed candidate in a disposable worktree; checking the feature head alone does not reproduce GitHub's merge checkout. The command records the validated head/base/tree and rejects changes to those inputs during the run. See the validation section in `CONTRIBUTING.md` for pushed heads versus unpublished descendants.

For `simulate()` and scaling, prefer tests that leave the module under test: hand-written NumPy oracles, or round-trips into a different entry point (`model()` on simulated frames, `do(raw)` vs `intercept + beta * raw/factor`). Simulate-and-recover alone is blind to silent DGP bugs because the same code generates and checks the data.

## Local investigations and scratch space (`.scratch/`)

Performance investigations and other exploratory work are local and inform decisions. Keep investigation scripts, notebooks, data, raw outputs, analyses, and reports in the gitignored `.scratch/` directory at the repo root. Never force-add these files or move them elsewhere in the tracked tree for a PR.

When an investigation leads to an agreed change, include the lasting production changes, regression tests, and any documentation updates required by that change. Commit the required `_freeze/` cache when updating executable documentation as described below.

Use `.scratch/` for other temporary files too, such as GitHub issue or PR description drafts. Create subdirectories as needed.

## Required Module Structure

Test files import from these fixed paths; internal helpers can be organized freely, but these imports must resolve.

```
pathmc/
  __init__.py     # Public API: model(), simulate(), Prior (re-export)
  parse.py        # parse_spec(spec_string) -> Spec
  graph.py        # build_graph(spec) -> GraphInfo
  compile.py      # Compiler -> pm.Model (Gaussian, Bernoulli, Poisson, etc.)
  simulate.py     # do() operator (cross-sectional + panel)
  effects.py      # Labeled coefficients, defined params, stdyx standardized
  introspect.py   # graph(), equations(), design(), priors()
  transforms.py   # Transform registry (adstock, logistic_saturation)
  identify.py     # Backdoor criterion, adjustment sets, collider warnings
  falsify.py      # Whole-DAG falsification (permutation test)
  sensitivity.py  # Unmeasured-confounding sensitivity analysis
  panel.py        # PanelInfo and panel validation
  scaling.py      # Scaling layer for heterogeneous units (Scaling, ScalingFactors)
  priors.py       # default_priors(), merge_priors(); Prior-based config
  residuals.py    # Residual covariance structures (LKJ Cholesky, pluggable)
  measurement.py  # =~ expansion, factor names, identification warnings (Spec only)
  sem_spec.py     # ResolvedMeasurement: =~ decisions resolved once per model
  sem_introspect.py # equations() and priors() lines of a measurement model
  factor_scale.py # Raw (sampled) vs reported factor-scale parameter names
  sem.py          # RAM matrices, implied moments, marginal SEM likelihood
  sem_results.py  # Parameter table, fit measures, factor scores (NumPy)
  sem_report.py   # SEMReport: publication tables (HTML, LaTeX, Markdown)
  idata.py        # Internal ArviZ InferenceData accessors
  exceptions.py   # CycleError, DuplicateEquationError, etc.
  _model.py       # PathModel; model() and simulate() defined here, re-exported from __init__.py
```

## Environment

A [uv](https://docs.astral.sh/uv/)-managed virtualenv at `.venv/`, pinned by `uv.lock` and `.python-version`. Create or update it with `make setup`, which also installs the `prek` git hooks (a fast pre-commit runner) so the lint checks run automatically on `git commit`. Run every Python command through `uv run` from the root of the checkout you are working in, including one-line helpers and `scripts/*.py` (e.g. `uv run pytest`, `uv run python -c "..."`). Bare `python3` may be a different interpreter, and a command run from another checkout can import that checkout's `pathmc`. The `make` targets already use `uv run`, so call them as plain `make <target>`, not `uv run make`.

The vendored Great Docs skills in `.agents/skills/` call `great-docs` and `python` bare: prefix those with `uv run`, and use `make setup` instead of their `setup-env.sh`.

This package targets **PyMC ≥ 6.0, ArviZ ≥ 1.1, PyTensor ≥ 3.0, and NumPy ≥ 2.0** — all recent majors with breaking API changes from earlier versions. Do not assume pre-6 PyMC or pre-1.0 ArviZ APIs; verify against the installed versions (`uv run python -c "import pymc, arviz; print(pymc.__version__, arviz.__version__)"`) or the current upstream docs when unsure.

## Building the docs

The site is built with [Great Docs](https://posit-dev.github.io/great-docs/) via `great-docs.yml`: `uv run great-docs build`. The output dir `great-docs/_site/` is ephemeral and gitignored — never edit it. Edit sources instead: `docs/user_guide/*.qmd`, `docs/examples/**/*.qmd`, `great-docs.yml`, and `pathmc/skills/pathmc/SKILL.md`.

Notebooks are frozen (`freeze: true`): the committed `_freeze/` cache supplies cell outputs and CI never spawns a kernel, so **local previews show the last-frozen output, not in-progress edits.** After editing an executable page, refresh and commit the cache:

```bash
make freeze-page PAGE=docs/examples/01-foundations/my_page.qmd
git add _freeze/
```


## Style

- `ruff` formatter/linter, line length 88. Type hints and docstrings on all public functions, methods, and classes.
- No global mutable state (no import-time mutable registries).
- Error messages must name the problem AND suggest a fix.
- No narrating comments — comments explain *why*, not *what*.
- No hard-wrapped prose in `.md`/`.qmd` files: one paragraph = one line (block elements and fenced code are exempt).
- Prefer clear, boring code over clever code.

## Architecture Principles

- Parser returns typed dataclass AST nodes, not raw strings or dicts.
- The graph layer is independent of the PyMC compiler — it works from a `Spec` alone, with no data or PyMC objects.
- The do() planner (propagation order) is logically separate from the do() executor (applies posterior draws).
- Residual covariance uses an abstraction layer, not hardcoded LKJ, so alternative structures can be added without major refactors.
- Parameter naming is predictable and stable across runs, via ArviZ/xarray coords.

## Agent skills

### Issue tracker

GitHub Issues (`gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

`ready-for-agent`, `needs-human`, `needs developer attention`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` + `docs/adr/`. See `docs/agents/domain.md`.
