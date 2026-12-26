# Known limits (v1)

Honest list of what Dynecon v1 does not do or does only approximately.

- **One continuous state.** `saving` problems have a single endogenous asset plus discrete or
  discretised shocks. Multi-asset (HANK-style) and aggregate-risk (Krusell-Smith) models are
  not in v1.
- **VFI accuracy** is O(grid spacing) (no continuous-choice refinement); EGM is the accurate
  method and is the default whenever the marginal fields are supplied.
- **EGM needs concavity.** A non-monotone endogenous grid raises an error instead of falling
  back; use VFI.
- **VFI memory.** The payoff tensor is `n_a^2 n_z` doubles (guarded by `max_memory_gb`).
- **Perturbation is first order, with second-order terms, means and pruned simulation available**
  (`second_order`); impulse responses and estimation are first order. It is local, around the deterministic steady state; unit roots are
  treated as unstable.
- **Limited dynamics.** Transition paths cover TFP shocks and permanent parameter changes in the Aiyagari
  economy (`aiyagari.transition`) and changes of the capital tax (`capital_tax.reform`, with a constant new
  labour or consumption tax and unchanged spending), with an unchanged income process. No other markets
  and no aggregate risk in heterogeneous-agent models.
- **`household_types`** has permanent types only; `equilibrium_population` gives all of them the same
  return. Its baseline puts 52.5% of wealth in
  the top 10%, against 46.6% in Kaplan and Violante (2022); the difference is unexplained. Finer grids
  do not close it, and the paper's variant with quarterly shock arrival is matched (52.3% against 52.6%).
- **Labour choice** (`net_wage`, `hours`) is solved by EGM only. VFI, `solve_many`, exact derivatives, spending
  responses and `cev` refuse such models.
- **`public_debt`** compares long-run economies and ignores the cost of getting from one to the other. Against
  Aiyagari and McGrattan (1998) the interest rate, tax rate and hours agree to rounding or nearly so, and the welfare
  effects are close, but the best debt ratio is not pinned down: 0.57 against 0.67 in the benchmark, 0.32 against 0.5
  with less persistent earnings and 0.09 against 0.2 with high risk aversion. Welfare is so flat that the first
  difference is worth 0.001% of consumption. Results also depend on how earnings are discretised (Tauchen, as in
  the paper; Rouwenhorst gives 0.39) and on reading the paper's earnings risk as the spread of log productivity.
  An equilibrium takes seconds, up to a minute for unusual parameters.
- **`capital_tax`** matches Domeij and Heathcote (2004) in all three of their experiments except for one split: with a
  labour choice the average welfare change agrees (-3.08% against -3.04%), but the part due to total consumption is
  -0.67% against their -1.18%. The paper does not say how hours enter that part; none of the definitions tried gives
  their number. With a labour choice only their utility function is available (hours depend on the wage alone).
- **Policy values outside the asset grid are clamped** in simulation and histograms; check
  `mass_at_top` / `n_clamped` when choosing the grid.
- **SMM** is derivative-free; with few simulated periods the objective is noisy even with common
  random numbers. Standard errors rely on asymptotics and on a simulation-based `Omega`.
- **JAX** requires JAX-traceable equations for autodiff (use `dynecon.models.utility.log/exp`) and
  enables float64 globally; it is not faster than Numba on CPU.
- **FRED download** uses the public CSV export and has not been verified against the live
  service from this code base; tests never use the network.
- **Reproducibility** is guaranteed only for the same machine, versions, backend and threads.
- **Not in v1:** time iteration, projection methods, continuous-time models, SymPy
  front end, plotly/dashboards, C/Rust layers (see the plan, Part E).
