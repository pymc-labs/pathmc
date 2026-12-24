# ADR 0001: Latent measurement models (`=~`)

**Status:** accepted

## Context

pathmc began as observed-variable path analysis: every variable in the DAG is a data column or a deterministic function of its parents. Confirmatory factor analysis (CFA) and structural equation models (SEM) with latent factors need three things the path layer lacked:

- a measurement operator, lavaan's `F =~ y1 + y2 + y3`;
- a likelihood that does not require a value of every factor for every row;
- outputs that SEM readers expect, such as loadings, standardised solutions, fit indices and factor scores.

lavaan and blavaan set the conventions users will compare against. Two implementations written directly in PyMC guided the design: the structural causal models chapter of *Bayesian Causal Inference* (Vincent and Forde) and the PyMC example "Bayesian Structural Equation Modelling". Both build loading, path and residual matrices by hand, and both compare the conditional and marginal formulations.

## Decisions

### 1. `=~` is rewritten into regressions

`F =~ y1 + l2*y2 + y3` parses to a `Measurement` node, and `expand_measurements()` rewrites it to `y1 ~ 1*F`, `y2 ~ l2*F` and `y3 ~ F`, with `F` latent. Fixed coefficients, labels, `:=`, the graph, the identification queries and `do()` then work unchanged. Cross-loadings, MIMIC models, observed mediators and outcomes of factors, and second-order factors follow from the rewrite. A factor's indicators must be listed in one `=~` statement.

### 2. The marginal likelihood is the default; the conditional model generates

`formulation="marginal"` (the default) integrates the factors out. Every endogenous variable and every exogenous factor is stacked in the reticular action model (RAM), which gives `mu(x) = (I - A)^-1 (c + Gamma x)` and `Sigma = (I - A)^-1 S (I - A)^-T`. Observed covariates are held fixed, as lavaan's `fixed.x`. The result is one multivariate normal per row. This is the estimator lavaan and blavaan use, and it samples a few dozen parameters instead of one factor score per row.

The hand-built references write the implied covariance in LISREL form, `Sigma_y = Lambda (I - B)^-1 Psi (I - B)^-T Lambda^T + Theta`, with a separate matrix for each kind of parameter. RAM (McArdle and McDonald, 1984) is the same algebra over one stacked vector. Ordering `v` as factors then indicators, `A = [[B, 0], [Lambda, 0]]` and `S = diag(Psi, Theta)`, so `(I - A)^-1 = [[(I - B)^-1, 0], [Lambda (I - B)^-1, I]]`, and the indicator block of `(I - A)^-1 S (I - A)^-T` is the LISREL formula. pathmc uses RAM because the rewrite in decision 1 turns every equation into edges, and in RAM every edge is one entry of `A` or `S`, whatever kinds of variable it joins. In LISREL, an observed outcome of a factor, an observed mediator, a MIMIC covariate or a second-order factor each need their own matrix or a different partition of the variables, so each would be a special case in the compiler. The cost is a larger solve: `I - A` is square in the factors plus the observed endogenous variables, where LISREL inverts only `I - B` over the factors. For the models in the examples this is a matrix of at most a few dozen rows per draw. `PathModel.lisrel_matrices()` cuts the reported-scale `A` and `S` back into `Lambda`, `B`, `Psi`, `Theta`, the intercepts and `Gamma`, so results can be read in the textbook form; paths LISREL has no block for stay in the full `A`.

`formulation="conditional"` samples every row's factor scores. It supports what the RAM algebra cannot: missing values, non-Gaussian indicators and nonlinear terms.

Both formulations create the same named parameters. The conditional model is always the generative model behind `do()`, `predictions()`, `sample_prior_predictive()` and `simulate()`. A marginal posterior therefore answers every interventional query without a second code path.

### 3. Factors are sampled at unit variance; the reported scale is derived

A factor's sign is not identified: `(F, loadings)` and `(-F, -loadings)` fit equally well. Fixing the sign during sampling, with a marker loading of 1 and a positive factor SD or with a positive `std_lv` anchor, leaves a second, worse local mode. In that mode the anchor indicator is cut off from its factor, and full-length chains on Holzinger and Swineford (1939) were trapped there.

Following Erosheva and Curtis (2017), every factor is sampled with unit (disturbance) variance and an anchor loading `lambda_marker_{factor}_raw` that may take either sign. A factor's scale `c_f` follows from the anchor: the raw anchor times its own scale, divided by the fixed loading (marker), or only the sign of that product (`std_lv`). The reported parameters (`beta_*`, `sigma_{factor}`, `lambda_marker_{factor}`, `chol_*_corr`, `rescov_load_*`, the factor values) are Deterministics of the raw ones. Both mirror-image solutions report the same values, so convergence is read on the reported parameters. Priors are placed on the raw parameters and carry the `_raw` suffix.

Other fixed loadings keep the mirror symmetry under marker identification: in `F =~ x1 + 0.5*x2`, the raw coefficient behind x2's 0.5 is scaled by `c_F`, so it flips together with x1's. Under `std_lv` a non-zero fixed loading breaks it, because the factor's variance and that loading are both fixed, so its sign is identified and no mirror mode remains. A chain that starts with the free loadings against the fixed one must push them through 0 to recover, which is the trap described above: about 30% of chains stuck in simulation, and moment-based starting values left about 10%. Making the fixed loading's sign the free part (`0.5 * sign(u)`) would put a step in the log density at `u = 0`, which HMC handles badly. pathmc therefore rejects this combination and points to marker identification or to freeing the loading. Loadings fixed at 0 say nothing about the sign and stay allowed.

### 4. `~~` is pairwise among indicators and factors

lavaan's `y1 ~~ y5` frees one residual covariance. pathmc gives each pair `(i, j)` a shared standard-normal cause with loadings `rescov_load_a` (positive) and `rescov_load_b`, so `Theta = diag(sigma^2) + sum_p v_p v_p^T`, which is positive definite by construction. Overlapping pairs such as Political Democracy's `y2 ~~ y4 + y6` and `y4 ~~ y8` therefore free only the named covariances. Between observed path variables `~~` keeps its LKJ blocks, which free every covariance in the connected component, so the operator has two meanings and the user guide states both. The two loadings of a pair lie on a ridge that only their product identifies, so results report the covariance and `rescov_corr`.

The map does not reach every positive-definite `Theta` with the named pattern. Each pair spends at least `2 |theta_ij|` of its members' variances (`a^2 + b^2 >= 2 |a b|`), so the attainable matrices are the factor-width-2 ones. When the pairs form a tree, every positive-definite `Theta` with that pattern is attainable. When they form a cycle, some are not: around a cycle whose pairs all have residual correlation `r`, shared causes reach only `|r| <= 1/2`, while with one negative correlation a 4-cycle stays positive definite up to `|r| < 1/sqrt(2)`. Political Democracy's pairs `y2 ~~ y4`, `y4 ~~ y8`, `y8 ~~ y6` and `y6 ~~ y2` form such a cycle; the ML fit through the shared-cause map reproduces lavaan's residual covariances and chi-square (`tests/test_sem_lavaan_reference.py`), so the restriction does not bind there. No warning is raised for cycles, because whether the restriction binds depends on the size of the residual correlations, not on the pattern. `tests/test_sem_shared_cause.py` checks the bound. A parameterisation that reaches every positive-definite matrix with the pattern can replace this one behind the `ResidualStructure` protocol.

Covarying exogenous factors form an implicit block, as in lavaan's `auto.cov.lv.x`. The block's correlation comes from an `LKJCholeskyCov` whose SDs are unused and held near 1, because small SDs squeeze the correlation's coordinates into a funnel.

### 5. Outputs are computed from reported parameters in NumPy

`parameter_table()`, `sem_report()`, `fit_measures()`, `implied_moments()`, `total_effects()`, `factor_scores()` and `lisrel_matrices()` rebuild the reported-scale RAM matrices for each draw. They give the same answer for either formulation and are checked against lavaan's published ML output, using the ML optimum as a one-draw posterior. Fit measures are per draw: lavaan's ML chi-square, the posterior predictive p-value, SRMR, CRMR and the BRMSEA of Hoofs et al. (2018). Per-draw residual measures grow with parameter uncertainty, so SRMR and CRMR are also reported at the posterior-mean residuals, which equal lavaan's values at the ML point. The report shows the posterior-mean CRMR, which leaves out the variances. std.all uses model-implied SDs throughout.

### 6. One resolved description of the measurement model

The rewrite, the two likelihoods, the generative model, the reported-scale outputs and `effect()` each need the same decisions: which loading sets each factor's scale, which factors have unit variance, which coefficients are sampled raw, which coefficient a term reads, which parameters are free and which variables share a residual distribution. When each part derived these from the spec on its own, they disagreed in ways only tests across parts could find. A labeled first loading under `std_lv` was free in one place and fixed in another, `effect()` could not find the sign-anchor loading, and the free-parameter count missed a stochastic latent's disturbance.

`model()` therefore resolves the measurement model once (`sem_spec.ResolvedMeasurement`) and every part reads that object. Four helpers make the remaining shared decisions in one place each:

- `effects.coefficient_source()` says whether a term's coefficient is fixed, a column of `beta_{lhs}` or the dedicated anchor `lambda_marker_{factor}`;
- `sem_results.free_parameters()` lists the free parameters for the fit measures and the report, and equals the free rows of `parameter_table()`;
- `GraphInfo.joint_residual_groups` names the variables drawn jointly, for the likelihoods and the predictive models;
- `sem_results.SEMFit` builds the reported-scale matrices once per query, for every NumPy output.

`PathModel` keeps the public SEM methods and their docstrings; their bodies call these modules.

## Consequences

- Users write lavaan models nearly verbatim and get Bayesian fits that can be checked against lavaan.
- Interventional queries on factors (`do(set={"ind60": 1})`, `ate("dem65", "ind60")`) work under either formulation.
- Raw-scale priors are less direct to set than priors on marker-scale loadings, which are ratios of raw parameters.
- The compiled PyMC model is harder to read than a hand-built one. It holds `*_raw` parameters and Deterministics, not `Lambda` and `B`, and passes through the rewrite, the graph, the resolved description and the raw-to-reported scale layer. `lisrel_matrices()` and `parameter_table()` give the reported-scale view; reading `m.pymc_model` needs the conventions in this record.
- The raw parameters have two mirror-image modes by design, so their traces and r-hat look unconverged even when the fit is sound. `summary()` hides them by default; convergence is read on the reported parameters.
- A model the formula language does not express cannot be fitted through `model()`, even where a hand-built PyMC model could fit it: an informative prior on a fixed covariance, a hierarchical `B`, a discrete-choice outcome under the marginal likelihood. Each unsupported form raises; there is no supported way to edit the compiled model and keep the outputs consistent.
- Variance statements that restate a free variance (`y1 ~~ y1`, `F ~~ F` on a factor scaled by a fixed loading) are dropped, as lavaan treats them; `F ~~ F` on a unit-variance factor raises.
- Not supported in v1: a non-zero fixed loading under `identification="std_lv"` (the fixed loading pins the factor's sign, so the unit-variance reflection cannot apply and a wrong-sign local mode traps chains), fixed or labeled covariances, `~~` between a measurement-model variable and an observed path variable, `~~` on a unit-variance disturbance, panel models, `scaling=`, latent interactions, `falsify()`, `refute_placebo()`, `sensitivity()` and `counterfactual()`. Each raises an error that names an alternative.

## Extension points

These are designed for but not built:

- **Multi-group models and invariance:** `implied_moments()` in `pathmc/sem.py` broadcasts over a leading group axis, so `group=` would index `mu[g]` and `Sigma[g]`.
- **Equality constraints:** shared labels across equations map onto index changes in the free-parameter vectors.
- **Free latent means:** fix marker intercepts at 0 and free the factor means.
- **Missing data under the marginal likelihood (FIML):** one multivariate normal per missingness pattern.
- **Other residual parameterisations:** implement them behind the `ResidualStructure` protocol in `pathmc/residuals.py`.

## References

- McArdle, J. J. and McDonald, R. P. (1984). Some algebraic properties of the reticular action model for moment structures. *British Journal of Mathematical and Statistical Psychology* 37, 234–251.
- Erosheva, E. A. and Curtis, S. M. (2017). Dealing with reflection invariance in Bayesian factor analysis. *Psychometrika* 82, 295–307.
- Hoofs, H., van de Schoot, R., Jansen, N. W. H. and Kant, I. (2018). Evaluating model fit in Bayesian confirmatory factor analysis with large samples: Simulation study introducing the BRMSEA. *Educational and Psychological Measurement* 78, 537–568.
- Rosseel, Y. (2012). lavaan: An R package for structural equation modeling. *Journal of Statistical Software* 48(2), 1–36.
- Merkle, E. C. and Rosseel, Y. (2018). blavaan: Bayesian structural equation models via parameter expansion. *Journal of Statistical Software* 85(4), 1–30.
