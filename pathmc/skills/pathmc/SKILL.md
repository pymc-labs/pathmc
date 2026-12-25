---
name: pathmc
description: >
  Bayesian path analysis (observed-variable SEM) in PyMC. Compiles a
  lavaan-inspired formula DSL into a generative PyMC model, then layers
  introspection, identification diagnostics, the `do()` operator, and
  causal estimands (ATE/CATE/ATT/ATU/prob) on top. Use when the user
  asks to specify, fit, or query a Bayesian structural causal model;
  estimate average treatment effects via g-computation; check
  identification with adjustment sets or the front-door criterion;
  or simulate panel/longitudinal counterfactuals.
license: MIT
compatibility: Requires Python >=3.12, PyMC >=6.0.
metadata:
  author: drbenvincent
  version: "0.1"
  homepage: https://github.com/pymc-labs/pathmc
  tags:
    - causal-inference
    - bayesian
    - sem
    - path-analysis
    - pymc
---

# pathmc

`pathmc` lets you specify a system of structural equations as a string,
compile it to a generative PyMC model, fit with MCMC, and reason about
causal effects using the do-operator.

## Installation

```bash
pip install pathmc
# Optional faster samplers (nutpie, numpyro, jax):
pip install "pathmc[samplers]"
```

## Quick start

```python
import pathmc

spec = """
M ~ a*X
Y ~ b*M + c*X
indirect := a*b
"""

m = pathmc.model(spec, data=df)   # returns a PathModel (NOT a fitted result)
m.fit()                            # MCMC happens here

m.effects_summary()                # labeled coefficients + defined params
m.ate("Y", "X", values=(0, 1))     # average treatment effect via do()
m.adjustment_sets("X", "Y")        # valid backdoor adjustment sets
m.optimal_adjustment_set("X", "Y") # variance-optimal graphical O-set
```

The DSL is lavaan-inspired:

- `Y ~ X` — regression
- `Y ~~ X` — residual covariance
- `indirect := a*b` — defined parameter
- `a*X` — labeled coefficient
- `1*X`, `(-0.2)*X` — coefficient fixed at a finite number, not estimated. One pair of parentheses is optional; arithmetic is not supported (`(1/2)*X` is read as a label and estimated, so write `0.5*X`).
- Transforms: `adstock(x, decay=theta)`, `logistic_saturation(x, lam=lam)`; equivalent formula-string pipes such as `x |> adstock(decay=theta) |> logistic_saturation(lam=lam)`. Group a coefficient-prefixed chain: `a*(x |> adstock(decay=theta))`.
- Categorical predictors: string columns are treatment-coded
  automatically; `C(region, reference='north')` picks the reference and
  `C(store, prior='hierarchical')` pools one coefficient per level (no
  reference; the term takes over the intercept's role)

## Decision table

| Need                                              | Use                                                    |
| ------------------------------------------------- | ------------------------------------------------------ |
| Build a model from a spec + data                  | `m = pathmc.model(spec, data=df)`                      |
| Explore the DAG without data                      | `m = pathmc.model(spec)` (data-free mode)              |
| Inspect causal DAG                                | `m.graph()`                                            |
| Inspect structural equations + priors             | `m.equations()`                                        |
| Inspect priors only                               | `m.priors()`                                           |
| Refine priors                                     | `m.set_priors({"beta_Y": Prior(...)})`                 |
| Prior predictive check                            | `m.sample_prior_predictive()`                          |
| Run MCMC                                          | `m.fit()`                                              |
| Summarize posteriors                              | `m.summary()` or `m.effects_summary()`                 |
| Standardized (stdyx) coefficients                 | `m.standardized()`                                     |
| Path-specific effect (e.g. `X -> M -> Y`)         | `m.effect("X -> M -> Y")`                              |
| Posterior predictions                             | `m.predict(...)`                                       |
| **Average treatment effect**                      | `m.ate(outcome, treatment, values=(0, 1))`             |
| **Conditional ATE** (effect modification)         | `m.cate(outcome, treatment, condition={"Z": z0})`      |
| ATE on the treated / untreated                    | `m.att(...)` / `m.atu(...)`                            |
| **Backdoor-adjusted outcome regression**        | `adj = m.adjustment_model("X -> Y")` then `adj.fit()`  |
| Inspect adjustment set / formula before fit     | `adj.adjustment_set`, `adj.formula` (before `adj.fit()`) |
| Interventional / associational predictions      | `m.predictions(outcome, set={...})`                    |
| Interventional contrasts (structural model)     | `m.comparisons(outcome, variable, contrast=(0, 1))`    |
| Marginal slopes under intervention              | `m.slopes(outcome, wrt=...)`                           |
| Same interpret API on adjustment model          | `adj.comparisons(...)`, `adj.slopes(...)`, etc.         |
| Probability under intervention                    | `m.prob("Y > 0", set={"X": 1})`                        |
| Manual intervention                               | `m.do(set={"X": 1})`                                   |
| Intervene on a categorical level                  | `m.do(set={"region": "south"})`, `m.ate("Y", "region", values=("north", "south"))` |
| Declare an integer-coded column as labels         | `Y ~ C(store_type)`                                    |
| Counterfactual / time-forward (panel)             | `m.do(set={...}, simulate_over="time")`                |
| History-dependent panel treatment policy          | `m.do(policy=TreatmentPolicy(...), simulate_over="time", horizon=n_times)` |
| Adjustment sets for identification                | `m.adjustment_sets(treatment, outcome)`                |
| Variance-optimal graphical adjustment set         | `m.optimal_adjustment_set(treatment, outcome)`        |
| Yes/no identification check                       | `m.is_identifiable(treatment, outcome)`                |
| Front-door identification                         | `m.frontdoor_identifiable(treatment, mediator, outcome)` |
| Flag colliders on any path (heuristic; validity is `is_valid_adjustment_set`) | `m.collider_warnings(adjust, treatment, outcome)` |
| Enumerate implied conditional independences       | `m.implied_independences()`                            |
| Test DAG implications against data                | `m.test_implications()`                                |
| Falsify the whole DAG (permutation test)          | `m.falsify()`                                          |
| Sensitivity analysis (unmeasured confounding)     | `m.sensitivity(outcome, treatment)`                    |
| Placebo refutation of an estimated effect         | `m.refute_placebo(outcome, treatment)`                 |
| Simulate from a fully-specified model             | `pathmc.simulate(spec, data, params=...)`              |

## Gotchas

1. **`pathmc.model(...)` returns a `PathModel`, not a fitted result.**
   You must call `.fit()` separately. `model()` only parses, builds the
   DAG, and compiles the PyMC graph — it does not sample.
2. **`m.do(...)` is a structural intervention, not conditioning.**
   It applies `pm.do()` graph surgery and forward-simulates from the
   intervened model, propagating posterior uncertainty through the
   causal chain (g-computation; Robins, 1986). It is **not** the same as
   conditioning on observed values. For typical user-facing queries,
   prefer the wrappers `m.ate()`, `m.cate()`, `m.att()`, `m.atu()`,
   `m.prob()`.
3. **`ate()`/`cate()`/`att()`/`atu()` return an `EstimandResult`, not a `DoResult`.**
   It knows the outcome, so `r.mean()`, `r.hdi()`, and `r.prob("> 0")` need
   no variable argument, `float(r)` gives the posterior mean, and printing it
   shows a tidy summary. `m.do(set=...)` returns a `DoResult` describing the whole
   system, where accessors still take a variable name (`r.mean("Y")`).
   `m.do(policy=...)` returns a `PolicyRun`, not a `DoResult`.
4. **The DSL is lavaan-*inspired*, not a 1:1 reimplementation.**
   `~`, `~~`, `:=`, and labeled coefficients all work. A `:=` name must
   not match a coefficient label (`a := a * 2` is rejected; use a
   distinct name such as `twice := a * 2`). Latent-variable
   measurement models (`=~`) are out of scope in v0.1 — see the user
   guide for the full operator list.
5. **`Prior` is re-exported from `pymc_extras` for convenience.**
   `from pathmc import Prior` is a shortcut for
   `from pymc_extras.prior import Prior`. The canonical reference and
   list of supported distributions live in `pymc_extras`.
6. **Panel lag terms are declared in the model spec.**
   Use `lag(sales)` directly in the DSL and pass
   `panel={"unit": "region", "time": "week"}` to `pathmc.model(...)`.
   pathmc builds the lagged design internally.
7. **Data-free models have a partial method surface.**
   When `data=None`, `graph()`, `equations()`, `priors()`,
   `adjustment_sets()`, `optimal_adjustment_set()`, `is_identifiable()`, `collider_warnings()`,
   `implied_independences()` all work. `fit()`, `do()`, `ate()`,
   `cate()`, `design()`, `sample_prior_predictive()`,
   `test_implications()`, `falsify()`, `sensitivity()`,
   `refute_placebo()` raise `RuntimeError` until the model is rebuilt
   with data (and `refute_placebo()` also needs a prior `.fit()`).
8. **`PathModel` is in `pathmc.__all__`.** `model()` returns that class.
   Import it when an annotation needs the class (`from pathmc import PathModel`
   or `pathmc.PathModel`). The call that builds a model is still `model()`.
9. **`adjustment_model()` returns an `AdjustmentModel` facade.**
   Inspect `adj.adjustment_set` and `adj.formula` before calling
   `adj.fit()`. An empty set `{}` is valid when no covariates are
   needed to block backdoors; if no valid set exists, construction
   raises (effect not identifiable via backdoor). When several minimal sets exist, pass an explicit set or opt into `adjustment_set="optimal"`; the default does not pick among minimal sets. The O-set can include precision variables that are unnecessary for identification, and its efficiency guarantee is asymptotic for adjusted OLS in causal linear models, not a general Bayesian GLM posterior-variance guarantee. A required latent O-set member and a query with no directed causal path raise explicitly. Pass `data=` when the parent structural model is
   data-free. Panel models are not supported on the adjustment path.
   A shared prior key is inherited when its shape does not follow the
   predictor set or treatment coding: outcome dispersion (`sigma_Y`,
   `nu_Y`, `alpha_disp_Y`), transform parameters named in the reduced
   formula, and scalar hierarchical hyperpriors (`mu_beta_*`,
   `sigma_beta_*`). Otherwise a custom parent value must be passed in
   `priors=` or construction raises. That includes coefficient priors
   and non-scalar hyperpriors. Unknown shared keys fail closed the same
   way. An explicit `priors=` value still wins.
10. **`predictions()` / `comparisons()` / `slopes()` share one API on
   `PathModel` and `AdjustmentModel`.** On the structural model they
   use truncated-factorization g-computation; on
   `adjustment_model()` they delegate to the reduced outcome equation
   with `estimator="regression_adjustment"`. Read `result.causal`:
   only queries on the designated treatment support a causal reading;
   slopes or contrasts on adjustment covariates are interventional on
   the fitted surface, not causal effects of those covariates. See the
   user guide page *Predictions, Comparisons, and Slopes*.
11. **String columns become treatment-coded categoricals; integers stay
   continuous.** `Y ~ region` on a string column creates
   `beta_Y_region` indexed by level name (coordinate
   `Y_region_levels`), with the first sorted level as reference. Wrap
   integer codes in `C(...)` to treat them as labels. The level set is
   frozen at `model()` time: `do()`, `ate()`, `prob()`, and
   `predict(data=...)` accept labels, and an unseen label raises rather
   than re-inferring the coding. Categorical interactions, transforms,
   outcomes, and panel models are rejected with an explanatory error.
12. **`policy=` is a typed rule, not a Python callback.**
    `TreatmentPolicy` expressions (`current`, `previous`, `where`,
    `TimeSchedule`) are evaluated inside a Gaussian lag-panel scan.
    Pass `simulate_over="time"`, `horizon=` equal to the fitted time
    count, and an explicit pre-sample baseline. `horizon` is not
    inferred. `kind="predictive"` is rejected. Latent variables,
    non-Gaussian families, transforms, categoricals, and residual
    covariance are rejected rather than run on a weaker executor.

13. **Residual covariance works with Gaussian panel dynamics.** Complete observed Gaussian panels support `~~` together with `lag()` and geometric `adstock()`, including nested transforms. For example, `online ~ adstock(tv, decay=theta_tv) + lag(online); store ~ adstock(tv, decay=theta_tv) + lag(store); online ~~ store` uses `beta_online=[1, 0.8, 0.4]`, `beta_store=[2, 0.5, 0.2]`, `theta_tv=0.6`, and packed `chol_online_store=[1, 0.6, 0.8]` in `simulate()`. Members sort lexicographically, with row-major lower-triangle packing and positive diagonals. Covariance is global; innovations are independent across unit/time/block before temporal propagation. The template omits member `sigma`s; configure their marginal scale priors through `sigma_{member}`. Descendants consume realized states. One-step predictions condition on observed parents/history, while prior prediction, free-running prediction, and predictive hard `do(set=...)` generate correlated trajectories. Hard holds retain unheld members' marginal noise; NaN releases resume their equations. Mean `do()` uses zero process noise. Scaling converts covariance by `D @ Sigma @ D`. Latent nodes, any non-Gaussian equation, missing fitting outcomes, within-block directed dependencies (including cross-member lags), singleton/exogenous endpoints, and `policy=` are excluded. `~~` alone does not identify causal effects.

## Capabilities and boundaries

**Agents using pathmc can:**

- Write spec strings in the DSL (regressions, residual covariances,
  defined parameters, labeled coefficients, transforms, categorical
  predictors via inference or `C(...)`).
- Configure custom priors via `Prior` objects from `pymc_extras`.
- Run `fit()` with PyMC's NUTS sampler (or `nutpie` / `numpyro` via
  the `samplers` extra).

- Query `ate`/`cate`/`att`/`atu`/`prob`/`effect` with full posterior
  uncertainty.
- Fit a DAG-derived backdoor adjustment model via `adjustment_model()`
  when a single treatment-outcome query suffices.
- Run `predictions()` / `comparisons()` / `slopes()` on structural
  `PathModel` or fitted `AdjustmentModel` objects for interpret-style
  queries (check `result.causal` on adjustment models).
- Check identification (`adjustment_sets`, `optimal_adjustment_set`, `is_identifiable`,
  `frontdoor_identifiable`, `collider_warnings`).
- Test the DAG's conditional-independence implications against data
  (`test_implications`).
- Falsify the whole DAG with a permutation-based test (`falsify`),
  which grades the graph against randomly-rewired competitors (a port of
  dowhy's `gcm.falsify_graph`).
- Build hierarchical panel models with random intercepts/slopes and
  use `lag()` terms.
- Evaluate a history-dependent treatment policy on a fitted Gaussian
  lag panel with `do(policy=TreatmentPolicy(...), simulate_over="time",
  horizon=n_times)`. Contrast two `PolicyRun` results that share the posterior,
  baseline, seed, horizon, and simulation count; the contrast is the
  difference, not a winner. `simulation_mcse` keeps the posterior
  dimension.
- Run sensitivity analysis to quantify robustness to unmeasured
  confounding.
- Refute an estimated effect with a Bayesian placebo treatment
  (`refute_placebo`): permute the treatment, re-fit, and pool the
  per-permutation ATE posteriors through a hierarchical normal-normal
  null model whose null predictive should straddle zero. Upgrades
  dowhy's `placebo_treatment_refuter` with a calibrated `z_cal`/`p_tail`
  for the real effect.

**Out of scope (do not attempt):**

- **The `=~` measurement operator.** Supported latent dynamics use explicit state equations with `latent=[...]`, `families={"a": "latent_normal"}`, and observed indicators such as `y ~ 0 + 1*a` instead.
- **Categorical labels in the interpret API** (`predictions()`,
  `comparisons()`, `slopes()`, `att()`, `atu()`, `effect()`). Use
  `m.do(set={"region": "south"})`, `m.ate("Y", "region", values=(a, b))`,
  `m.prob(...)`, or `m.cate(..., condition={"region": ...})` instead.
- **Categorical outcomes, interactions, transforms, or panel models.**
  Only cross-sectional treatment / cell-means coding of predictors is
  supported.
- **Quasi-experimental designs** where identification comes from the
  study design rather than a DAG: difference-in-differences, synthetic
  control, interrupted time series, regression discontinuity or kink,
  and instrument-based designs. Point the user to
  [CausalPy](https://github.com/pymc-labs/CausalPy) and its
  choosing-causalpy-methods skill.
- **Editing the compiled `pm.Model` object directly.** pathmc owns the
  graph; mutating it bypasses the introspection layer and breaks
  `do()` propagation. To customize, change the spec or pass `priors=`
  / `families=` to `model()`.

## Patterns

### Select a sampling backend

Use `m.fit(nuts_sampler="pymc", ...)`, `m.fit(nuts_sampler="numpyro", ...)`, or `m.fit(nuts_sampler="nutpie", backend="numba", ...)` / `backend="jax"`. Nutpie's compiler backend and gradient backend are separate: JAX autodifferentiation uses `compile_kwargs={"gradient_backend": "jax"}`.

Sparse stochastic AR(1) panels with one and three units are tested on CPU with float64 using PyMC 6.3.2, PyTensor 3.3.6, nutpie 0.16.10, NumPyro 0.21.0, and JAX 0.10.1. Nutpie supports imputation in these tested cases. Use short fits to check execution. When comparing samplers, check multiple-chain convergence diagnostics and end-to-end effective samples per second. Keep the singleton unit axis and rebuild the model when the number of units or periods changes.

### Inspect before sampling (data-free DAG exploration)

```python
m = pathmc.model("""
    M ~ a*X
    Y ~ b*M + c*X
    indirect := a*b
""")
m.graph()                      # DAG plot
m.equations()                  # structural equations + priors
m.adjustment_sets("X", "Y")    # what to adjust for
m.optimal_adjustment_set("X", "Y")  # efficient O-set when supported
m.is_identifiable("X", "Y")    # can we estimate the effect at all?
```

### Standard fit-and-query workflow

```python
m = pathmc.model(spec, data=df)
m.fit()
m.effects_summary()                          # labeled coefs
m.ate("Y", "X", values=(0, 1))               # ATE
m.cate("Y", "X", condition={"Z": 1})         # CATE | Z=1
m.test_implications()                        # DAG vs data check
```

### Backdoor adjustment model

```python
m = pathmc.model(spec, data=df)              # structural DAG + data
adj = m.adjustment_model("X -> Y")           # inspect before fit
adj.adjustment_set                           # validated backdoor set
adj.formula                                  # reduced outcome equation
adj.fit()
adj.ate(values=(0, 1))                       # outcome-regression standardization
adj.comparisons(comparison="lift")             # same API as PathModel
adj.slopes(wrt="X")                            # defaults to designated treatment
```

When several minimal adjustment sets exist, pass an explicit `adjustment_set={...}` or opt into `adjustment_set="optimal"` after inspecting `m.optimal_adjustment_set(...)`.
When the structural model has no data, pass `data=` to `adjustment_model()`.

### Panel model

```python
import pathmc
m = pathmc.model(
    "sales ~ b*price + a*lag(sales) + trend",
    data=df,
    panel={"unit": "region", "time": "week"},
    pooling="partial",
)
m.fit()
m.do(set={"price": 1.5}, simulate_over="time")
```

### Custom priors

```python
from pathmc import Prior   # re-export of pymc_extras.prior.Prior

m = pathmc.model(
    spec,
    data=df,
    priors={
        "beta_Y": Prior("Normal", mu=0, sigma=2),
        "sigma_Y": Prior("HalfNormal", sigma=1),
    },
)
m.priors()                  # confirm overrides applied
m.sample_prior_predictive() # check the priors imply plausible data
```

## Resources

- Docs site: <https://pathmc.pymc-labs.com/>
- Interpret gallery: [Conditional Predictions](https://pathmc.pymc-labs.com/docs/examples/interpret/predictions.html), [Interventional Contrasts](https://pathmc.pymc-labs.com/docs/examples/interpret/comparisons.html), [Local Slopes](https://pathmc.pymc-labs.com/docs/examples/interpret/slopes.html)
- `llms.txt` — indexed API reference for LLMs
- `llms-full.txt` — comprehensive API documentation for LLMs
- GitHub: <https://github.com/pymc-labs/pathmc>
