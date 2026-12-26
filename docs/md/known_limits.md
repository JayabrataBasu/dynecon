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
- **`entrepreneurs`** matches the inequality moments of Boar and Midrigan (2023) and the paths in their Figure 1, but its
  welfare gains are higher: 11.1% against 9.5% for the tax on capital income, 7.2% against 5.6% for the tax on wealth
  (the difference between the two, 3.9 points, agrees). Finer grids give 11.0% to 11.2%, so this is not
  numerical error. The transfers after the reform are also larger than theirs (32% of initial output against 30%). The paper does
  not publish its grids or the level of the entry cost, which is set here so that corporations make 63% of sales.
  The tax rates are the paper's; the library does not search for the best ones. The model has its own solver, so it
  is not in `models.available()` and the general tools (estimation, `cev`, `simulate`) do not apply to it.
- **`life_cycle`** reproduces the Basic and Superstar columns of Table II in Hubmer et al. (2026) only with a slip in the
  published program copied by the tests: its pension function does not stop at the right income group, so that all but the
  highest earners get a rate extrapolated from the top two groups. The library uses the pensions as described; wealth is
  then 5.3 (Basic) and 5.5 (Superstar) years of income instead of 6.4, and the top shares and the reasons
  behind them hardly change. In the Basic column the split of the top gap is only within 9 points of the paper, whose
  numbers rest on one simulated chain of 100,000 people. In the Beta column (`stochastic_beta`) the top 0.1% hold 12.3%
  against 9.3%; we could not explain this. The paper's warm-glow parameters have no steady state: fortunes above some 150
  times average wealth are expected to grow by 1% to 5% per generation, and the published number depends on the
  random draw and on the end of the wealth grid. They are refused; `CALIBRATIONS["warm_glow"]` is our own fit to the same wealth
  and top share, not the paper's. The columns Returns and Full (different returns, and business owners) are not included.
  The return is given, the capital market does not clear, and there is no transition between steady states. The general
  tools (estimation, `cev`, `simulate`) do not apply to it. Choices bunch where a tax bracket starts, which the
  solver resolves only up to one step of the wealth grid.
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
