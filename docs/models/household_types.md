# household_types

Populations of permanent household types: patience, returns and finite lives.

**Economics.** Households save in one asset against income risk, cannot borrow, and die with a constant
probability; newborns start with no wealth and replace the dead. When permanent types differ in
their discount factor or in the return they earn, the patient or high-return minority holds most
of the wealth while the rest stay close to the borrowing limit. A population can then match mean
wealth and still contain many poor households, which one common type cannot do.

Conventions (Kaplan and Violante, NBER WP 30013, section 2.1):

- One period is a quarter and mean income is 1 per *quarter*, so wealth divided by 4 is in units
  of mean annual earnings. ``beta`` and ``r`` are per quarter too; an annualised discount factor
  is ``beta**4``.
- ``beta`` is the *effective* discount factor: pure time preference times ``survival``. The
  household solution uses ``beta`` only; ``survival`` on its own governs the cross-section.
- Wealth is counted at the start of the period, before interest and income. The wealth of the dead
  leaves the economy (no bequests, no annuities).

**Equations.** Household as consumption-savings with log utility; $\ln z$ is an AR(1) plus an i.i.d. shock, each arriving with a fixed probability; a share $1-s$ dies each quarter and is replaced by newborns with $a=0$. Types differ in $\beta$ or $r$.

## Calibration

Source: Kaplan and Violante (2022), 'The Marginal Propensity to Consume in Heterogeneous Agent Models', NBER WP 30013: quarterly one-asset baseline (section 2.1) and quarterly baseline income process (Table A.2).

| parameter | default | bounds | description |
|---|---:|---|---|
| `beta` | 0.994962 | (0.5, 0.9999) | Effective discount factor (incl. survival) |
| `sigma` | 1 | (0.2, 10.0) | CRRA coefficient |
| `r` | 0.0025 | (-0.1, 0.2) | Net return on saving |
| `survival` | 0.995 | (0.5, 1.0) | Probability of surviving the period |

Structural options (not parameters): `rho=0.988`, `var_persistent=0.0439`, `arrival_persistent=0.25`, `var_transitory=0.6376`, `arrival_transitory=0.25`, `n_persistent=11`, `n_transitory=5`, `a_max=2000.0`, `n_a=200`, `curvature=9.0`.

## Solution method

EGM per type + histogram with death; Brent on the discount factor for a wealth target, or on the interest rate for market clearing.

## Usage

```python
import dynecon as ek
from dynecon import models
from dynecon.models import household_types
pop = household_types.solve_population([{'beta': 0.985}, {'beta': 0.995}])
```

## Benchmark and test

**Benchmark:** Kaplan and Violante (2022), one-asset wealth distributions and MPCs.

**What the test checks:** Paper's calibrated $\beta$, median wealth and wealth shares for the baseline and for types that differ in patience or returns; income moments; wealth accounting. (see `tests/models/` and `tests/solvers/perturbation/`).
