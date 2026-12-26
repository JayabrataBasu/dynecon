# Stationary equilibrium

`solve_stationary_equilibrium(model_factory, price_name, bracket, excess_demand)` finds the price
that clears a market in a heterogeneous-agent economy.

```text
        price p ──► model_factory(p) ──► solve (warm-started) ──► Young distribution mu
           ▲                                                            │
           │                                                            ▼
      brentq on f(p) = excess_demand(p, solution, mu)  ◄───────── aggregates
```

- **Aiyagari** (`dynecon.models.aiyagari.equilibrium`): households save in capital; excess demand
  is `A(r) - K_d(r)` with `K_d = L ((r + delta) / alpha)^(1/(alpha-1))`. The equilibrium rate is
  below the complete-markets rate `1/beta - 1` (precautionary saving) and falls with income risk.
- **Huggett** (`dynecon.models.huggett.equilibrium`): bonds are in zero net supply; excess
  demand is aggregate bond holdings.

## What the result holds

`EquilibriumSolution` is a `Solution` of the household problem at the clearing price plus
`price`, `excess_demand`, `aggregates` (market-specific dict), `household_solution`,
`distribution` and `history` (evaluated prices, excess demands, inner iterations; the total is
`history["inner_iterations_total"]`).

## Extending to a new market

Provide (1) `model_factory(price) -> CompiledModel` and (2) `excess_demand(price, sol, mu) ->
(excess, aggregates)`. If excess demand has the same sign at both ends of `bracket` a
`ConvergenceError` reports the endpoint values. The asset grid's upper bound must stay well
above the stationary support at every candidate price (the built-in models scale it with
`1 / (1/beta - 1 - r)` and report `mass_at_top`).

## Transition after a TFP shock

`aiyagari.transition(tfp)` computes the perfect-foresight path after an unforeseen productivity
shock: the economy starts in the stationary equilibrium, `tfp[t]` is productivity in period `t`,
and it is 1 again after the last entry.

```python
import numpy as np
from dynecon.models import aiyagari

path = aiyagari.transition(1.0 + 0.01 * 0.8 ** np.arange(200), sigma=2.0, rho=0.9, sigma_e=0.1)
path.capital, path.r, path.wage, path.consumption, path.output
```

Each iteration solves household policies backwards from the stationary policy, pushes the
distribution forwards and moves the capital path a fraction `damping` towards what households
hold. Lower `damping` if it diverges. A `ConvergenceWarning` about the last period means the path
is too short.

For a permanent change, pass the old equilibrium as `initial` and the new parameters as overrides:

```python
old = aiyagari.equilibrium(sigma=2.0, rho=0.9, sigma_e=0.1)
path = aiyagari.transition(np.ones(200), initial=old, sigma=2.0, rho=0.9, sigma_e=0.1, delta=0.07)
```

The income process must be the same in both economies. Only the Aiyagari economy is covered.
