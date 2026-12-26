# Changelog

All notable changes are recorded here ([Keep a Changelog](https://keepachangelog.com)).


## [Unreleased]

## [0.8.0] - 2026-12-26

Headline: whole lives, bequests, and why the richest are so rich.

### Added

- `solve_life_cycle` and `LifeCycleProblem` in `dynecon.solvers`: saving by age with uncertain death, risky income,
  taxed bequests and wealth in the utility function. You supply the arrays; no particular model is assumed.
- New model `life_cycle` (Hubmer, Halvorsen, Salgado and Ozkan 2026): earnings, pensions, death and inheritance in
  Norway, with superstars, patient families or a wish to leave wealth. `history` follows any wealth group
  back to age 24, and `wealth_gap` splits its lead into inheritance, labour income, returns and saving. For the
  Basic and Superstar models, panel A of the paper's Table II is reproduced; the split for the top 0.1% is within 2 points
  for Superstar and 9 for Basic. Parameters with which fortunes grow without end are refused.
- Tutorial 14, "Why are the richest so rich?".

## [0.7.0] - 2026-12-26

Headline: business owners who can borrow only against their wealth, and whether to tax wealth or capital income.

### Added

- New model `entrepreneurs` (Boar and Midrigan 2023): business owners who can borrow only against their wealth, next
  to corporations without that limit. `reform` replaces the income tax by flat taxes on labour income, capital income
  and wealth and follows the economy through the transition. The paper's inequality and its ranking of the two taxes
  are reproduced; the welfare gains are 1.6 points higher than published.
- Tutorial 13, "Tax wealth or capital income?".

## [0.6.0] - 2026-12-26

Headline: taxes, public debt and a choice of hours; who gains from a tax reform, with the way there counted.

### Added

- Households can choose their hours: two new fields of the `saving` problem, `net_wage` and `hours`, solved by EGM.
  VFI, `solve_many`, exact derivatives, spending responses and `cev` refuse such problems for now.
- Built-in model `aiyagari_labour`: the Aiyagari economy with a choice of hours.
- Built-in model `public_debt` (Aiyagari and McGrattan 1998): income tax, transfers and public debt with
  a choice of hours and growth; `equilibrium(debt=...)` and `welfare_gain`. The paper's interest rates, tax rates and
  hours are reproduced closely; the best debt ratio only roughly, because welfare is nearly flat in debt.
- Built-in model `capital_tax` (Domeij and Heathcote 2004): taxes on capital, labour and consumption with
  public debt. `reform` follows a permanent change of the capital tax through the transition and reports who gains
  and loses. The average welfare effects of the paper's three experiments are reproduced to within 0.05 percentage
  points.
- Parameters can be `derived` from others and then follow them in `with_params`; `public_debt` uses this.
- Tutorial 12, "Should capital be taxed?".

## [0.5.0] - 2026-12-26

Headline: households can now differ permanently, and the library measures who spends a windfall.

### Added

- Built-in model `household_types`: populations whose permanent types differ in patience or returns, with
  finite lives and a quarterly income process; `solve_population` and `calibrate_population` (discount
  factor for a wealth target); `equilibrium_population` finds the interest rate that clears the capital
  market. Reproduces the one-asset results of Kaplan and Violante (2022), except the
  top 10% wealth share of the baseline (52.5% against 46.6%).
- Tutorial 11, "Who spends a windfall?".
- `simulation.mpc`, `average_mpc` and `hand_to_mouth_share`: marginal propensities to consume out of a
  windfall, on impact or within several periods, and the share of hand-to-mouth households.
- `saving` problems can name a `survival` parameter: households die and are replaced by newborns without wealth.
  Cross-sections, policy experiments, `average_mpc` and exact derivatives (`smm_exact`) take it into account;
  `simulate` refuses.

### Fixed

- `smm` reported standard errors of zero, and a perfect fit, for moments that do not depend on the simulation
  seed when `omega` was not given. It now asks for `omega`.
- Models whose `marginal_return` is not the slope of `resources` are now rejected when compiled. They were solved
  without a warning, to a wrong answer.

## [0.4.0] - 2026-12-26

Headline: the library can now follow an economy over time, not only compare steady states.

### Added

- `solvers.perturbation.second_order` and `simulate_pruned`: second-order perturbation with risk
  corrections, unconditional means and pruned simulation.
- Built-in model `search`: Mortensen-Pissarides unemployment with productivity shocks.
- `models.aiyagari.transition`: perfect-foresight transition path after a one-off TFP shock
  ("MIT shock"), or after a permanent parameter change with `initial=` the old equilibrium.
  Checked against the Sequence-Space Jacobian toolkit (`tests/crosscheck/test_transition_ssj.py`).

## [0.3.0] - 2026-12-25

Headline: the library is hardened against bad input and checked against other software and real data.
Every public non-plotting function is now either covered by a property-based contract test (a clear
`DyneconError` or finite output, never a raw error or a silent NaN) or exempted with a stated reason;
the Hamiltonian Monte Carlo sampler, the Smets-Wouters (2007) replication and an SCF wealth-moment fit
are new; and the Aiyagari (1994) Table II is reproduced to within 0.30 percentage points. Python 3.10
is no longer supported.

### Compared with 0.2.0

Everything here was measured on one Windows 11 machine on 2026-11-18, running the `v0.2.0` tag (extracted
from git) and this tree with the same scripts. Reproduce with the commands in the last column.

| | 0.2.0 | 0.3.0 | How measured |
|---|---:|---:|---|
| Tests collected | 336 | 752 | `pytest --collect-only` on each tree |
| Test code, non-blank non-comment lines (files) | 3,485 (44) | 6,017 (60) | line count of `tests/**/*.py` |
| Library code, same count (files) | 7,232 (102) | 9,059 (106) | line count of `dynecon/**/*.py` |
| Public API symbols (`docs/md/API_SURFACE.txt`) | 125 | 136 | 11 added, none removed (`MarkovChain`, `cartesian`, `gauss_chebyshev`, `lognormal_nodes`, `mvnormal_nodes`, `tensor_rule`, `trapezoid_rule`, `hmc`, `kalman_smoother`, `kalman_stationary`, `trust_builder_module`) |
| Property-based fuzz targets | 0 | 133 | `tests/api` (7 public functions exempt, each with a reason) |
| Hostile-input hunt, 105 identical attempts (`failure_hunt.py`): clear error / accepted / silent NaN or inf / raw crash | 70 / 27 / 6 / 2 | 78 / 27 / 0 / 0 | same script, same Python 3.14.8; no case got worse |
| Run time of 23 matching benchmark case/backend pairs | baseline | 18 of 23 within 0.95x to 1.11x | minimum of 3 alternating runs of `benchmarks.run --all --repeat 5` |

Caveats on the table: the hostile-input cases were chosen after the defects were known, so the 8 to 0
shows that they are fixed, not that no others exist; the 15 attempts added for 0.3.0 features (120 in
all) also gave no findings. Of the 5 benchmark pairs outside 0.95x to 1.11x, two NumPy EGM cases
(1.43x and 1.19x in the first runs) were re-run with 4 alternating rounds of 15 repeats and gave
1.00x to 1.02x, so they were noise; the other three are JAX cases (0.60x, 0.80x, 0.87x) whose run-to-run
spread (12% to 39%) is as large as the difference and which were not re-run. No performance regression
was found and no speed-up is claimed.

The re-recorded `docs/md/benchmarks.md` reports the `bellman_cs` goal (Numba at least 20x NumPy) as
**missed** at 18.44x, where the 0.2.0 record had it met at 20.43x. Alternating runs of both versions in one
session give 16.5x (0.2.0) and 15.9x (0.3.0) from the minimum of three runs (Numba 1.76 and 1.75 ms), so the
difference is between measurement sessions, on the NumPy side, and not between the versions. The goal is
not edited.

### Upgrading from 0.2.0

These changes can affect existing code:

- **Python 3.11 or newer** is required (see Removed).
- **`module:function` builders are refused unless trusted.** `build_model`, `Experiment.reproduce` and
  parallel sweeps import a builder named in a saved `config.json` only from `dynecon.*` or from a module
  you trust with `dynecon.experiment.trust_builder_module("mypkg")` (or `DYNECON_TRUSTED_BUILDERS`).
- **Bad input now raises `ValidationError`** where 0.2.0 returned NaN, raised a raw numpy or Python error,
  or ran for a very long time: non-integer, NaN, infinite or huge counts and options (caps: 5,000 states
  and quadrature orders, 1e6 grid points, 1e7 other counts, `mccall` `n_w` at most 1,500), mismatched
  shapes, non-numeric model parameters, and the cases listed under Fixed.
- **New warnings.** `GridWarning` when more than 1% of the stationary mass sits on the top asset node, and
  when EGM saves without bound; `ConvergenceWarning` for samplers on a flat target. The equilibrium search
  reports a `GridWarning` once, at the final price, instead of at every price tried.
- `gauss_hermite_normal` uses SciPy's nodes (NumPy's were NaN from about order 400); results differ from
  0.2.0 by at most 4e-15 for orders up to 100.
- `aiyagari.equilibrium` takes `check_convergence` and `convergence_tol` as keyword-only arguments, and
  `numerics.stationary_distribution` has an optional `backend` argument; both are backward compatible.
- `numerics.stationary_distribution` uses Numba when it is installed (first call compiles; results agree
  with the NumPy loop to 1e-16).

### Added
- `estimation.kalman_smoother` (Rauch-Tung-Striebel, missing data allowed; verified against the exact
  Gaussian conditional mean and covariance) and `estimation.kalman_stationary` (steady-state `P` and gain from
  the filtering Riccati equation; `P` agrees with QuantEcon to 1e-16).
- `MarkovChain.cyclic_classes`, `.cdfs` and `.get_index` (checked against QuantEcon on 60 random chains,
  periodic ones included); `numerics.stationary_distribution(P, backend=...)`.
- `dynecon.experiment.trust_builder_module`: `build_model` (and so `Experiment.reproduce` and parallel
  sweeps) now imports a `"module:function"` builder only from `dynecon.*` or an explicitly trusted
  module, closing a code-execution path through a reloaded `config.json`.
- `dynecon.estimation.hmc`: own Hamiltonian Monte Carlo sampler with dual-averaging step size, diagonal
  mass adaptation and divergence counting; `MCMCResult.divergences`.
- `smm_exact.quasi_posterior`: HMC over the Chernozhukov-Hong quasi-posterior of the moment
  conditions using the exact moment Jacobians (not a likelihood; tested on analytic moments only).
- `hmc(..., inv_mass=...)`: fixed dense or diagonal mass matrix (e.g. the inverse Hessian at a mode).
- `mixture_moments` and `patient=True` in `smm_exact` / `quasi_posterior`: a patient minority
  (`beta_patient`, `patient_share` on `consumption_savings`) with exact derivatives. Fitted to the
  2022 SCF it matches five wealth moments (just-identified); the single-type model is rejected.
- `GridWarning`: raised by `stationary_distribution_young` when more than 1% of the mass sits on the
  top asset node (a silent truncation before; patient households had mean assets biased by half).
- Scripts for real data (`scripts/real_scf_*.py`, `scripts/real_sw_*.py`): SCF wealth moments with a
  household bootstrap, and a Dynare linear-model reader that reproduces the Smets-Wouters (2007)
  posterior mode (log posterior -835.7 against Dynare's -836.1).
- `dynecon.utils.validation.check_int` and `check_finite`: the shared checks behind the hardening above.
- `tests/api/test_fuzz_contract.py`: property-based (Hypothesis) contract tests over 33 public routines,
  deterministic in CI; set `DYNECON_FUZZ_EXAMPLES` to explore deeper (each routine was also run with 500, 1,500,
  3,000 and 8,000 examples; every failure those runs found is fixed and has a regression test).
- `numerics.MarkovChain` (communication and recurrent classes, period, one stationary distribution per
  recurrent class; matches QuantEcon on 40 random chains), `solvers.lq` (`LQ`, `solve_discrete_riccati`;
  matches QuantEcon on 20 random systems), multivariate quadrature (`mvnormal_nodes`, `lognormal_nodes`,
  `gauss_chebyshev`, `trapezoid_rule`, `tensor_rule`) and `cartesian`.
- `solvers.perturbation.dynare_grad.loglik_and_grad` (needs the `jax` extra): exact gradient of a linear
  Dynare model's likelihood by implicit differentiation of the solution (about 10x cheaper than finite
  differences on Smets-Wouters; HMC with it is about 5x more efficient than a random walk).
- `solvers.perturbation.dynare`: read a Dynare `model(linear)` block, solve it with the Klein solver and
  evaluate the Kalman likelihood (`parse_linear_model`, `LinearDynareModel`). Reproduces the
  Smets-Wouters log posterior at Dynare's mode (-836.126).

### Changed
- `AR1Shock(width=3.0)` (Tauchen outer points in unconditional sds) and `aiyagari` options `income_width` and
  `equilibrium(check_convergence=True, convergence_tol=1e-4)`. The check re-solves with twice the asset
  points and warns if the interest rate moves more than the tolerance; it catches a case the top-node test
  misses (ceiling 2,000 on 300 points: no mass at the top, but r moves by 5.7e-4 on the finer grid) and is
  silent on the default grid (1.3e-5). It doubles the cost, so it is off by default.
- Tauchen width sweep against Aiyagari Table II (re-run 2026-11, exactly the same as the earlier run, and
  identical at 300 and 600 asset points): worst cell 1.260 / 0.679 / 0.263 / 0.146 / 0.105 / 0.086 / 0.088
  / 0.180 / 0.262 pp at m = 2.0 / 2.5 / 3.0 / 3.2 / 3.4 / 3.5 / 3.6 / 3.8 / 4.0. The default stays at the
  paper's stated 3, not at the best-fitting 3.5.
- `aiyagari`: new option `income_method` (`"rouwenhorst"` default, `"tauchen"`); the docstring explains the
  paper's unconditional `sigma` versus this model's innovation `sigma_e` (`sigma_e = sigma sqrt(1 - rho^2)`),
  and the default calibration is no longer labelled a Table II cell. With the paper's conventions all 24
  Table II cells of the net return are within 0.30 pp (worst 0.262 pp at 200 asset points; the default
  Rouwenhorst chain is up to 1.07 pp away); `tests/models/test_aiyagari_table2.py`.
- `solve_stationary_equilibrium` reports a `GridWarning` only for the final price, not for every price tried
  in the search (the default Aiyagari grid now gives none; a ceiling that binds at the answer still gives one).
- Benchmark record re-measured on 0.2.0 (`benchmarks/results/20261105_JayabrataBasu.json`); the
  EGM-vs-VFI 20x goal is documented as missed and retired. New `egm_cs_500` case (same grid as VFI).

### Fixed
- Phase 1b fuzzing (120 routines plus 47 multi-step pipelines): `mccall` `n_w` is capped (a large value built a
  multi-GB tensor); clear `ValidationError` instead of a raw error for non-integer or non-finite counts in
  `simulate`, `simulate_irf`, `simulate_linear`, `irf`, `theoretical_moments`; malformed pair moments in
  `model_moments`; missing or unknown `sim_options` in `make_moment_fn`; mismatched `cev` distribution shape;
  non-finite or tiny `n_sim` and non-finite Jacobians in `smm`; bad `tol`/bracket in
  `solve_stationary_equilibrium`; non-numeric model parameters; unrepresentable `rbc.steady_state`;
  `simulate_irf(log=True)` on non-positive paths.
- `block_bootstrap_se` no longer overflows to `inf` for data near 1e154 or more (it computes the standard
  deviation on unit-scale values) and refuses a non-finite bootstrap statistic. Found by the minimum-versions run,
  because the failure depended on the unseeded random draw.
- Also found by fuzzing the batch, sweep and exact-derivative routines: `price_one_period_claim` (payoff
  shape), `elasticities` (step size, non-positive or NaN metric), `solve_many` (malformed `param_grid`,
  `tol`, `max_iter`), `stationary_moments` / `mixture_moments` / `equilibrium_moments` (duplicate or
  empty parameter lists, NaN or non-numeric moments), `smm_exact` / `quasi_posterior` (`n_obs`, moments,
  `omega`, start vectors) and `kalman_loglik_jax` (inconsistent shapes) now raise `ValidationError`.
  The accounting test now lists no unfuzzed public function.
- Edge-case audit: degenerate inputs now raise `ValidationError` instead of a raw numpy/Python error or a
  silent NaN: non-finite Kalman system matrices, empty chains/series/start points (`stationary_distribution`,
  `quantile`, `fixed_point`, `metropolis`, `hmc`), negative or non-finite Lorenz/Gini weights, non-finite
  `exp_grid` curvature, non-finite bootstrap data, and bad `klein_solve` matrices.
- Input hardening found by a property-based contract (every target must give a `DyneconError` or finite
  output; 33 public routines fuzzed). Counts and options that were `nan`, `inf`, non-integer, a string or
  absurdly large now raise `ValidationError` in `tauchen`, `rouwenhorst` (also `sigma_e=inf`; at most 5,000
  states; overflowing grids refused), the quadrature rules (orders at most 5,000; infinite or non-finite
  bounds and means refused; `lognormal_nodes` refuses overflow), `uniform_grid`, `exp_grid` and `cartesian`
  (non-finite grids and overflow refused), `fixed_point` (options, `x0`), `metropolis`, `hmc`,
  `simulate_markov` (`n`, `init`), `hp_filter`, `baxter_king`, `hamilton_filter` and `kalman_filter`
  (also refuses a non-finite result instead of returning it).
- `gauss_hermite_normal` is stable at high order (SciPy's Hermite nodes; NumPy's `hermgauss` returned NaN
  from about order 400); results agree with the old ones to 4e-15 for orders up to 100. `hamilton_filter`
  refuses a regression that overflows instead of returning it.
- `fixed_point` raises `ConvergenceError` at once when the operator returns non-finite values (before: it
  iterated to `max_iter` and returned NaN with a warning).
- `hmc` validates the log density and the gradient shape (before: a raw broadcast error); `metropolis` and
  `hmc` warn (`ConvergenceWarning`) when the chains move on a perfectly flat, i.e. improper, target;
  `metropolis` refuses a log posterior of `+inf` (the chain would stick there).
- `solve(method="egm")` warns (`GridWarning`) when beta times the marginal return is at least one at the
  top of the grid in every shock state: the household saves without bound and the answer depends on the
  grid ceiling.
- `EquilibriumSolution.elapsed` is the time of the whole search (it was the last household solve's time).
- `gini` and `lorenz_curve` no longer overflow at extreme magnitudes (the curve is scale free); `quantile`
  validates `mass`, `grid` and `q` (an infinite grid value, zero or negative mass and a NaN `q` were accepted);
  `split_rhat` and `ess` are computed on unit-scale draws (R-hat was `inf` for draws near 1e153).
- `klein_solve` validates its inputs, raises `DeterminacyError` for a singular matrix pencil, for QZ
  failures and for a non-finite solution (before: infinite eigenvalues returned as a solution, a raw
  SciPy `ValueError`, or NaN for a nearly zero `B`).
- `LQ` and `solve_discrete_riccati` raise `ValidationError` for a singular control cost and for results
  that overflow (before: a raw `LinAlgError`, or NaN).

### Removed
- Python 3.10 (`requires-python >=3.11`). It passed its scheduled end of life on 2026-10-31, the last NumPy and
  SciPy releases that support it are old, and on 3.10 the optional `viz` extra can only resolve `pillow 12.3.0`,
  which has 39 known advisories (fixed in `pillow 13`, which needs Python 3.11+). pip on Python 3.10 keeps installing
  Dynecon 0.2.x. CI matrix, minimum-versions job (now Python 3.11 with the same dependency floors), ruff and mypy
  targets and the install notes are updated.

### Measured
- Stationary distribution (GTH) against QuantEcon's `gth_solve`, one Windows 11 machine, median of 200 / 200
  / 30 / 5 calls: before the Numba kernel Dynecon took 31x / 29x / 4.4x / 5.2x as long at 7 / 50 / 200 /
  1000 states (one run). After it, over three sequential runs: 6.5-6.9x then 2.9x at 7 states (microseconds,
  dominated by input checks), 1.0x at 50, 0.7-0.8x at 200 and 0.6-0.9x at 1000 (Dynecon faster at the large
  sizes). Results agree to 1e-16.
- Sequence-Jacobian toolkit (1.0.0), same Aiyagari-style household (200 x 7 states, CRRA 2, r 0.03,
  beta 0.96, identical grid and income chain), Python 3.12, numpy 2.5.4, numba 0.68.1, one Windows 11
  machine, 3 sequential runs after a warm-up: the two EGM solvers agree to 8e-12 (policy) and 3e-11
  (distribution) against each other. Median time for policy plus stationary distribution:
  Dynecon 41.5 / 45.1 / 90.0 ms against 27.6 / 51.9 / 72.9 ms at tolerance 1e-8 / 1e-10 / 1e-12
  (ratio 1.50 / 0.87 / 1.23). Run-to-run spread is as large as the gap (one case ranged 21-34 ms), so no
  speed difference at this size is claimed either way. Only Dynecon-vs-SSJ steady-state solves were
  timed, not SSJ's Jacobian methods, which Dynecon does not have.
- Regenerated `docs/md/crosscheck.md` and `docs/md/benchmarks.md` for 0.3.0 (QuantEcon cross-checks: all 103
  cases pass; Python 3.12.16, numpy 2.5.4, numba 0.68.1). The household-vs-SSJ timing was run three times:
  Dynecon (Numba, matched tolerances 1e-8 / 1e-10) over SSJ is 0.94 / 0.84 / 0.69 in the first run and
  1.82 / 1.38 / 1.44 and 1.79 / 1.23 / 1.02 in the second and third at 200 / 500 / 1000 assets. The first run's
  SSJ timing was twice as slow as in the other two (44 ms against 20 ms at 200 assets); the committed table
  is the last run. The QuantEcon `DiscreteDP` speed-up (policy iteration, dense form) was 7.3x / 34.4x / 40.2x
  at 180 / 300 / 450 states in one run, against 11.9x / 17.1x / 29.3x in the 0.2.0 record: only the order of
  magnitude is claimed.
- The 2.1e-10 stationary-distribution difference between Dynecon and QuantEcon at Tauchen rho 0.99,
  sigma_e 0.05, n 5 is conditioning: the two transition matrices differ by 1.1e-16 (one ulp), the linear
  system has condition number 5.4e8, and the exact (60-digit) stationary distributions of those two
  matrices already differ by 2.14e-10. Against the exact answer for its own matrix each solver is off by
  1.6e-10. For the same matrix the solvers agree to 1e-16 in every case tried (rho 0.9-0.999).
- The 1.7% of mass on the top node in the household cross-check is not a binding grid ceiling: it stays
  at exactly 1/60 whatever `a_max` is (50 to 400) because the discrete-choice solution has an absorbing
  top node and keeps its initial uniform mass there. Raising `a_max` does not remove it; the check
  (invariance under QuantEcon's own controlled chain) does not depend on it.
- HMC on the Smets-Wouters posterior (36 parameters, 2 chains x 300 draws, finite-difference gradients):
  no divergences, max R-hat 1.014, all posterior means within one sd of Dynare's mode. It is **not**
  more efficient than random-walk Metropolis there: median effective sample size per 1000 posterior
  evaluations was 1.1 for HMC (each gradient costs about 73 evaluations) against 3.4 for the adaptive
  random walk (4 x 40000 draws, max R-hat 1.076).
- With an exact gradient (differentiating the two matrix equations that define the solution, a
  Sylvester-type solve; `scripts/real_sw_grad.py`, 84 ms against 959 ms for finite differences,
  agreeing to 7e-6 relative) HMC does pay off: 4 chains x 300 draws, 0 divergences, max R-hat 1.016,
  median effective sample size 831 (min 203) for 2338 CPU-seconds, i.e. 0.36 effective draws per
  CPU-second against 0.073 for the random walk (about 5x; about 10x on the worst-mixing parameter).
  Posterior means agree with the finite-difference HMC run to within 0.15 sd.

### Known limits

- Fuzzing raises confidence; it cannot prove that no defect remains. The last deep runs (up to 8,000
  examples per routine) found only extreme-magnitude cases, near 1e150 and subnormals. `quasi_posterior`
  is fuzzed with an analytic stand-in for the model solve (a real call takes minutes), so its sampler glue
  and argument checks are covered, not its model solve; `kalman_loglik_jax` is checked for shapes only.
- The SCF wealth-moment fit with a patient minority is just-identified, so it is not a test of the model;
  the single-type model is rejected (J statistic 189 to 260 on the 2022 SCF depending on the
  specification, p below 1e-40 in both). Its standard errors ignore imputation variance.
- Aiyagari Table II is reproduced within 0.30 pp with the paper's conventions (worst cell 0.262 pp at 200
  asset points); the residual is not explained. It depends on the Tauchen width (0.086 pp at m = 3.5), and
  the default follows the paper's stated width of 3 rather than the best fit. The convergence-check
  tolerance (1e-4) was chosen from two cases and not validated on a wider set.
- HMC with finite-difference gradients is not more efficient than a random walk on Smets-Wouters; with the
  exact gradient it is about 5x better (see Measured).
- Speed comparisons are on one Windows machine and, for Sequence-Jacobian and QuantEcon, depend on the
  tolerance and input form (see `docs/md/landscape.md`); cross-OS timings are not yet recorded (the manual
  workflow `benchmarks-matrix.yml` exists but has not been run).
- Not provided: `LinearStateSpace`, `MarkovChain.digraph`, further quadrature rules, a QuantEcon-style
  stacked Riccati system.

## [0.2.0] - 2026-11-04

Headline: differentiable (exact-gradient) estimation of heterogeneous-agent models. Verified against
finite differences and on model-generated data; not yet tested on real data (planned for 0.3.0).

### Added
- `dynecon.estimation.sensitivity.stationary_moments`: exact Jacobian of stationary-distribution
  moments with respect to parameters (implicit differentiation of the EGM and Young-lottery
  equations; needs the `jax` extra). `equilibrium_moments` adds the market-clearing price via the
  implicit function theorem.
- `dynecon.estimation.smm_exact.smm_exact`: gradient-based SMM with those Jacobians (partial or
  general equilibrium). Tutorial 10 compares it with derivative-free `smm`.
- `smm_exact(starts=[...])` (multi-start) and a matrix-free GMRES path for models above 4000 states.
- `fixed_point(anderson=m)`: opt-in Anderson acceleration with safeguards.
- `AR1Shock(normalize=True)`: values divided by their stationary mean (unit-mean income).

### Changed
- EGM uses Anderson acceleration by default (`anderson=0` restores plain iteration): fewer
  iterations (about 2x at tolerance 1e-8, 20-35% less wall-clock time), same solution to the solver tolerance; it falls back to the plain iteration if the
  accelerated run fails. Provenance facts that cannot change within a process (including the git
  commit) are collected once instead of on every solve.
- Built-in `huggett` now has `rho`, `sigma_e` parameters and an `a_max` option like `aiyagari`.
- Built-in `aiyagari`: `rho` and `sigma_e` are now model parameters (so they can be estimated), the
  wage is computed from the parameter view instead of being fixed when the model is built, income is
  an `AR1Shock(normalize=True)`, and `a_max` can be fixed (`aiyagari.equilibrium(a_max=80.0)`).
  `aiyagari.excess_demand` is a JAX-traceable market-clearing function for `equilibrium_moments`.
  Numerical results are unchanged. `capital_demand` and `wage` no longer force `float`.

## [0.1.1] - 2026-11-04

### Changed
- Documentation is hosted at <https://dynecon.readthedocs.io>; project metadata and README link to it.
- CI fixes from the first public run: sweep workers use `spawn` (no fork after OpenMP),
  the `jax` availability check ignores a bare directory named `jax`, NumPy-stub typing fixes.
- GitHub Actions pinned by commit SHA.
- CI now tests Python 3.10 to 3.15 on Linux, macOS and Windows; added a
  minimum-dependency-versions job; classifiers and README state the supported range.

### Fixed
- `solve()` imported JAX (and Numba) just to record versions in provenance when they were installed;
  versions now come from package metadata, so the optional stacks load only when used.

## [0.1.0] - 2026-11-03

### Added
- **Core:** error hierarchy (`ValidationError`, `ModelSpecificationError`, `BackendError`,
  `ConvergenceError`/`ConvergenceWarning`, `DeterminacyError`, `IdentificationError`), `Solution`
  result type with `save`/`load`/`to_dict`/`policy_function`, RNG contract (`as_generator`,
  `spawn`), lazy `jit` decorator with pure-Python fallback, validation helpers, provenance.
- **Numerics:** uniform and curved grids, 1-D linear interpolation (NumPy, Numba, JAX) with
  clamp/linear extrapolation, Tauchen and Rouwenhorst, Gauss-Hermite/Legendre, Markov tools
  (exact GTH stationary distribution, chain simulation), the single `fixed_point` driver,
  numerical Jacobians.
- **Model DSL:** `saving`, `finite_dp`, `dsge` and `pricing` problem templates, AR(1)/Markov/IID
  shocks, `ParameterSet` with transforms, immutable `CompiledModel` with `with_params` and a
  SHA-256 fingerprint, collected validation errors.
- **Solvers:** `solve()` with vectorised and Numba VFI (Howard, monotone search), EGM, Euler
  errors, stationary-equilibrium engine, first-order perturbation (Klein/QZ) with IRFs and
  theoretical moments, Lucas-tree pricing, batched JAX EGM (`solve_many`).
- **Simulation:** panel simulation, Young histograms, moments and bootstrap helpers, Lorenz/Gini,
  generalised IRFs, linear simulation of DSGE solutions.
- **Estimation:** SMM (two-step, J-test), MLE with JAX gradients, Kalman filter and DSGE
  likelihood, adaptive Metropolis-Hastings with R-hat/ESS, priors, identification diagnostics.
- **Models:** consumption-savings, Brock-Mirman, RBC, McCall, Aiyagari, Huggett, two-period OLG,
  three-equation New Keynesian, Lucas tree.
- **Data, plots, experiments:** HP/Baxter-King/Hamilton filters, FRED parsing, 13 plot functions,
  `ParameterSweep`, `Experiment` with `reproduce()`, `PolicyExperiment` with CEV welfare,
  Monte Carlo and bootstrap, elasticities.
- **Engineering:** CI workflows, coverage and dead-code gates, benchmark harness with recorded
  results.

### Changed
- **Renamed to Dynecon** (`pip install dynecon`, `import dynecon`; was EconKit / `econkit`, a name taken on PyPI).
- **Licence is now BSD-3-Clause** (was GPL-3.0).
- Package layout rebuilt around the execution plan; version is single-sourced in
  `dynecon/_version.py`; SciPy is now a required dependency.
- `config.set_backend` validates names; default backend is `"auto"` (Numba when installed).

### Removed (git tag `v0.1.0-baseline` keeps the old code)
- `solvers/canonical.py` (pure-Python double-loop solvers and the liquid/illiquid prototype),
  `VFISolution`, `value_function_iteration`, `VFISolver`, convergence-artifact exporters,
  `simulate_markov_asset_policy`, `run_solve_simulate_moments_pipeline`, `core/types.py`,
  `core/protocols.py`, `Model.equation`/`EquationSpec`, JAX wrappers that only delegated to NumPy,
  `gauss_laguerre_exp`, `golden_section_max`, `brent_max`, `expectation_discrete`,
  `scripts/benchmark_solver_backends.py`.
