# aiyagari

Aiyagari (1994) economy: incomplete markets, idiosyncratic income risk, capital market.

**Economics.** Households self-insure against uninsurable income risk by holding capital. Precautionary
saving pushes the equilibrium interest rate below the complete-markets rate ``1/beta - 1``,
and more income risk lowers it further.

Reproducing the paper's Table II: the paper writes
``log l' = rho log l + sigma sqrt(1 - rho^2) eps``, so its ``sigma`` is the *unconditional*
sd while this model's ``sigma_e`` is the *innovation* sd:
pass ``sigma_e = sigma * sqrt(1 - rho**2)``. The paper's chain is a 7-state Tauchen chain
(``income_method="tauchen"``, outermost points 3 unconditional sd, ``income_width=3``); the
default is Rouwenhorst,
which differs from the paper by up to 1.1 percentage points in the net return at high persistence
and risk, against 0.27 for Tauchen (``tests/models/test_aiyagari_table2.py``).

**Equations.** Household as consumption-savings with wage $w(r)$; firm $r=\alpha(K/L)^{\alpha-1}-\delta$.

## Calibration

Source: Textbook calibration in the spirit of Aiyagari (1994): beta 0.96, alpha 0.36, delta 0.08, CRRA 3, rho 0.6, innovation sd 0.2 (unconditional sd 0.25, so not a cell of the paper's Table II; see the note on sigma_e in the module docstring).

| parameter | default | bounds | description |
|---|---:|---|---|
| `beta` | 0.96 | (0.5, 0.9999) | Discount factor |
| `sigma` | 3 | (0.2, 10.0) | CRRA coefficient |
| `alpha` | 0.36 | (0.05, 0.95) | Capital share |
| `delta` | 0.08 | (0.0, 1.0) | Depreciation |
| `rho` | 0.6 | (0.0, 0.99) | Income persistence |
| `sigma_e` | 0.2 | (0.01, 1.0) | Income innovation sd |

Structural options (not parameters): `r=0.03`, `n_a=200`, `n_z=7`, `a_max=None`, `income_method='rouwenhorst'`, `income_width=3.0`.

## Solution method

EGM + Young distribution + Brent on the capital market.

## Usage

```python
import dynecon as ek
from dynecon import models
from dynecon.models import aiyagari
eq = aiyagari.equilibrium(sigma=2.0, rho=0.9, sigma_e=0.2)
```

## Benchmark and test

**Benchmark:** $r^*<1/\beta-1$ strictly; $K/Y=\alpha/(r^*+\delta)$.

**What the test checks:** Market clearing, $r^*$ decreasing in income risk, warm starts save iterations. (see `tests/models/` and `tests/solvers/perturbation/`).
