---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Who spends a windfall?

Suppose every household unexpectedly receives $500. How much is spent within three months? The answer,
the *marginal propensity to consume* (MPC), decides how strongly a stimulus payment moves the economy.
Surveys and natural experiments put it at roughly 15 to 25 per cent a quarter.

We follow Kaplan and Violante (2022, NBER WP 30013). One period is a quarter and wealth is measured in
units of average quarterly income, so $67,000 of annual earnings makes $500 a small number:

```{code-cell} ipython3
from dynecon.models.household_types import calibrate_population, equilibrium_population
from dynecon.simulation import average_mpc, hand_to_mouth_share

windfall = 500 / (67_000 / 4)
grid = dict(n_a=100, n_persistent=7, n_transitory=3)  # small grids, to run quickly
```

## Households that are all alike

Patience (the discount factor `beta`) is chosen so that average wealth is 4.1 years of income, as in the
United States without the richest 5 per cent:

```{code-cell} ipython3
beta, alike = calibrate_population(lambda b: [{"beta": b**0.25}], (0.97, 0.985), 4 * 4.1, **grid)

def describe(pop):
    groups = list(zip(pop.weights, pop.solutions, pop.distributions))
    return {
        "MPC, one quarter": sum(w * average_mpc(s, mu, windfall) for w, s, mu in groups),
        "MPC, one year": sum(
            w * average_mpc(s, mu, windfall, horizon=4, survival=s.params["survival"])
            for w, s, mu in groups
        ),
        "hand-to-mouth": sum(w * hand_to_mouth_share(s, mu, 1 / 6) for w, s, mu in groups),
        "median wealth, years of income": pop.median_wealth / 4,
        "wealth of the richest 10%": pop.top_share(0.1),
    }

print(f"annual discount factor {beta:.3f}")
one = describe(alike)
one
```

Households spend about 5 per cent, far below the evidence. Nearly all of them have built a buffer of
savings, so a small windfall changes little.

## Households that differ in patience

Now let there be five equally large groups, from impatient to patient, with the same average wealth:

```{code-cell} ipython3
steps = (-0.02, -0.01, 0.0, 0.01, 0.02)
_, mixed = calibrate_population(
    lambda b: [{"beta": b**0.25 + d} for d in steps], (0.91, 0.917), 4 * 4.1, **grid
)
many = describe(mixed)
many
```

The impatient groups live close to their income and spend much of the windfall:

```{code-cell} ipython3
by_group = [average_mpc(s, mu, windfall) for s, mu in zip(mixed.solutions, mixed.distributions)]
[round(m, 3) for m in by_group]
```

The average MPC is now in the range of the evidence. The price is the *missing middle*: median wealth
falls to a small fraction of the 1.5 years of income seen in the data, because the patient hold almost
everything. A model can match the MPC and average wealth and still be wrong about the typical household.

## When savings must equal firms' capital

So far the interest rate was given. In a closed economy it adjusts until households' wealth equals the
capital firms want to use:

```{code-cell} ipython3
small = dict(n_a=60, n_persistent=3, n_transitory=3)
types = [{"beta": 0.98}, {"beta": 0.99}]
r_few, _ = equilibrium_population(types, [0.7, 0.3], delta=0.015, **small)
r_many, _ = equilibrium_population(types, [0.3, 0.7], delta=0.015, **small)
print(f"annual interest rate: {4 * r_few:.2%} with 30% patient households, {4 * r_many:.2%} with 70%")
```

**Try it:** give the groups different returns instead (`{"beta": b**0.25, "r": r / 4}` for annual returns
of -3, 1 and 5 per cent), make the windfall larger, or turn it into a loss.

```{code-cell} ipython3
assert abs(one["MPC, one quarter"] - 0.046) < 0.012  # the paper's Table 1
assert abs(many["MPC, one quarter"] - 0.186) < 0.012  # its Table 3, column 3
assert many["median wealth, years of income"] < 0.25 < one["median wealth, years of income"]
assert by_group == sorted(by_group, reverse=True)
assert r_many < r_few
```
