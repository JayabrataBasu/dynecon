# public_debt

Taxes, transfers and public debt with uninsured income risk (Aiyagari and McGrattan 1998).

**Economics.** Public debt gives households one more safe asset to hold against bad luck, which helps those near
the borrowing limit. It also crowds out capital, and the interest on it needs taxes that
discourage work and saving. The two sides nearly cancel, so welfare is very flat in debt.

The economy grows at rate ``growth``. Assets, consumption, debt, spending and transfers are all
measured relative to output, on the balanced growth path. Utility is
``(c^eta l^(1-eta))^(1-sigma) / (1-sigma)`` with leisure ``l = 1 - h``; one flat tax rate on labour
and interest income balances the government budget.

**Equations.** $u=\frac{(c^{\eta}(1-h)^{1-\eta})^{1-\sigma}}{1-\sigma}$, $c+(1+g)a'=(1+(1-\tau)r)a+(1-\tau)wzh+\chi$; $\gamma+\chi+(r-g)b=\tau(1-\delta k+rb)$; $\int a=k+b$.

## Calibration

Source: Aiyagari and McGrattan (1998), equation 17. Their 0.3 for earnings risk is read as the standard deviation of log productivity, so the innovation has 0.3 sqrt(1 - 0.6^2) = 0.24.

| parameter | default | bounds | description |
|---|---:|---|---|
| `beta` | 0.991 | (0.5, 1.05) | Discount factor before growth |
| `sigma` | 1.5 | (0.2, 10.0) | Curvature of utility |
| `eta` | 0.328 | (0.05, 0.95) | Weight on consumption against leisure |
| `alpha` | 0.3 | (0.05, 0.95) | Capital share |
| `delta` | 0.075 | (0.001, 1.0) | Depreciation |
| `growth` | 0.0185 | (0.0, 0.2) | Growth rate of output per head |
| `rho` | 0.6 | (0.0, 0.99) | Persistence of labour productivity |
| `sigma_e` | 0.24 | (0.01, 1.0) | Innovation sd of productivity |
| `spending` | 0.217 | (0.0, 0.9) | Government purchases / output |
| `transfers` | 0.082 | (0.0, 0.9) | Lump-sum transfers / output |
| `debt` | 0.666667 | (-5.0, 10.0) | Public debt / output |

Structural options (not parameters): `r=0.045`, `labour=0.28`, `n_a=250`, `n_z=7`, `a_max=60.0`.

## Solution method

EGM with hours, then a search for the interest rate and labour supply that clear both markets.

## Usage

```python
import dynecon as ek
from dynecon import models
from dynecon.models import public_debt
us, none = public_debt.equilibrium(), public_debt.equilibrium(debt=0.0); public_debt.welfare_gain(us, none)
```

## Benchmark and test

**Benchmark:** Aiyagari and McGrattan (1998), benchmark and robustness cases.

**What the test checks:** Interest rate, tax rate, hours and welfare against the paper; goods market and government budget. (see `tests/models/` and `tests/solvers/perturbation/`).
