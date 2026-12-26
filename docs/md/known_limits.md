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
- **Limited dynamics.** Transition paths (`aiyagari.transition`) cover TFP shocks and permanent
  parameter changes in the Aiyagari economy, with an unchanged income process. No other markets
  and no aggregate risk in heterogeneous-agent models.
- **`household_types`** has permanent types only; `equilibrium_population` gives all of them the same
  return. Its baseline puts 52.5% of wealth in
  the top 10%, against 46.6% in Kaplan and Violante (2022); the difference is unexplained. Finer grids
  do not close it, and the paper's variant with quarterly shock arrival is matched (52.3% against 52.6%).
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
