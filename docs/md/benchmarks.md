# Benchmarks

Generated from `20261118_JayabrataBasu.json` by `scripts/gen_bench_doc.py`. Timings are the **minimum** of the repeats; compile time is the first call minus the steady-state median. All numbers come from one machine; never compare across machines.

- Machine: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel, 12 logical cores, RAM 16.8 GB, Windows-11-10.0.26200-SP0
- Versions: dynecon 0.3.0, numpy 2.5.4, scipy 1.18.1, numba 0.68.1, jax 0.12.0.1, python 3.14.8
- Date: 2026-11-18

| case | backend | min (ms) | speedup vs NumPy | compile (s) | max abs diff vs NumPy |
|---|---|---:|---:|---:|---:|
| interp1d | numpy | 81.38 |  | 0.00 |  |
| interp1d | numba | 41.02 | 1.98x | 0.30 | 0.0e+00 |
| interp1d | jax | 66.31 | 1.23x | 0.61 | 1.1e-16 |
| bellman_cs | numpy | 29.96 |  | 0.00 |  |
| bellman_cs | numba | 1.63 | 18.44x | 0.02 | 0.0e+00 |
| bellman_cs | jax | 21.77 | 1.38x | 0.10 | 0.0e+00 |
| vfi_cs | numpy | 523.42 |  | 0.08 |  |
| vfi_cs | numba | 57.19 | 9.15x | 0.00 | 0.0e+00 |
| egm_cs | numpy | 160.54 |  | 0.00 |  |
| egm_cs | numba | 101.33 | 1.58x | 0.02 | 0.0e+00 |
| egm_cs | jax | 131.23 | 1.22x | 0.02 | 1.6e-13 |
| egm_cs_500 | numba | 60.63 |  | 0.00 |  |
| egm_rbc | numpy | 45.94 |  | 0.00 |  |
| egm_rbc | numba | 22.67 | 2.03x | 0.00 | 0.0e+00 |
| young_stationary | numpy | 15.09 |  | 0.00 |  |
| young_stationary | numba | 4.33 | 3.49x | 0.01 | 4.3e-19 |
| young_stationary | jax | 33.56 | 0.45x | 0.11 | 4.3e-19 |
| simulate_panel | numpy | 2990.30 |  | 0.00 |  |
| simulate_panel | numba | 178.81 | 16.72x | 0.01 | 0.0e+00 |
| aiyagari_ge | numpy | 352.08 |  | 0.27 |  |
| perturbation_rbc | numpy | 1.91 |  | 0.00 |  |
| perturbation_rbc | jax | 30.54 | 0.06x | 1.12 | 3.5e-10 |
| kalman_loglik | numpy | 13.71 |  | 0.00 |  |
| smm_ar1 | numpy | 510.81 |  | 0.30 |  |

## Goals versus measurements

Goals are never edited to fit results.

- `bellman_cs` (Numba >= 20x NumPy vectorised): measured 18.44x, goal 20x: **missed**
- `simulate_panel` (Numba >= 10x NumPy loop): measured 16.72x, goal 10x: met
- `young_stationary` (Numba >= 3x NumPy histogram step): measured 3.49x, goal 3x: met
- `vfi_cs` (full solve, Numba monotone + Howard vs vectorised NumPy): 9.15x, goal 5x: met
- `egm_cs` (EGM at n_a=1000 vs Numba VFI at n_a=500): 0.56x faster, goal 20x: **missed**
- `egm_cs_500` (EGM vs Numba VFI on the same grid, n_a=500): EGM is 0.94x as fast as VFI (above 1 means EGM is faster)

**Status of the EGM goal: missed, and retired (maintainer decision, 2026-11-05).** The 20x goal was set before anything was measured and compares EGM on a grid twice as large with VFI at n_a=500. It was missed in every recorded run and is not reachable by tuning: after Anderson acceleration (about half the iterations) EGM still spends its time in Python-level array passes, while the Numba VFI with Howard acceleration and monotone search needs few outer iterations. The line is kept here so the miss stays visible; no replacement goal has been set. A fused all-Numba EGM loop is untried and may help, but is not expected to reach 20x. EGM's advantages in this library are a continuous choice (accuracy) and no root-finding, not speed on small grids.

### Legacy pure-Python VFI (git tag `v0.1.0-baseline`)

One Bellman iteration at (n_a, n_z) = (200, 7): legacy 0.220 s (measured over 2 iterations in a temporary worktree), Numba kernel 0.125 ms: **1759x** per iteration (goal 50x for the full solve; Howard acceleration and monotone search reduce the iteration count further).

## Notes

- `simulate_panel` uses 2x10^4 agents (not 10^5) to keep peak memory modest.
- JAX is not claimed to be faster on CPU; it exists for autodiff, `vmap` and GPU.
- Timing is never a required CI check.
