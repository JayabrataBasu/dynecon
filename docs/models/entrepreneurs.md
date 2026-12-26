# entrepreneurs

Business owners who can borrow only against their wealth (Boar and Midrigan 2023).

**Economics.** A few households can run a business. How much capital they use is limited by what they own, so
productive owners with little wealth stay too small. A tax on capital income falls on exactly the
owners who earn most from their wealth; a tax on wealth falls on all owners alike and lets the
productive ones grow. The wealth tax therefore wastes less, but it also takes less from the rich.

**Equations.** Owners produce $y=z^{1-\eta}(k^\alpha l^{1-\alpha})^\eta$ with $k\le\lambda a$; $u=\ln c-h^{1+\gamma}/(1+\gamma)$; $(1+\tau_s)c+a'=a+i-T(i)$, $i=ra+\pi+Weh$. Corporations have no borrowing limit; entry pays $F\nu^\zeta$. $\int a=K+B+Q$.

## Calibration

Source: Boar and Midrigan (2023), Table 1 (annual; output per head is 1).

| parameter | default | bounds | description |
|---|---:|---|---|
| `beta` | 0.969 | (0.5, 0.999) | Discount factor |
| `effort_curvature` | 2 | (0.2, 20.0) | Inverse Frisch elasticity of hours |
| `alpha` | 0.333333 | (0.05, 0.9) | Capital elasticity |
| `delta` | 0.06 | (0.0, 0.5) | Depreciation |
| `span` | 0.784 | (0.3, 0.97) | Returns to scale of a business |
| `leverage` | 2.303 | (1.0, 100.0) | Most capital per unit of the owner's wealth |
| `corporate_sales` | 0.63 | (0.05, 0.95) | Share of corporations in output |
| `exit_rate` | 0.04 | (0.001, 0.5) | Share of corporations that close each year |
| `entry_curvature` | 1.5 | (0.1, 50.0) | Rise of the entry cost with the number of entrants |
| `debt` | 1 | (-5.0, 10.0) | Public debt |
| `transfer` | 0.16 | (0.0, 1.0) | Transfer to every household |
| `tax_average` | 0.27 | (0.0, 0.8) | Income tax: marginal rate at income 1 |
| `tax_slope` | 0.05 | (0.0, 0.5) | Income tax: how fast the marginal rate rises |
| `tax_consumption` | 0.065 | (0.0, 2.0) | Consumption tax |
| `tax_corporate` | 0.36 | (0.0, 0.9) | Corporate profit tax |
| `tax_gains` | 0.2 | (0.0, 0.9) | Tax on the change in firm values when a reform is announced |
| `owners` | 0.117 | (0.01, 0.9) | Share of households with a business |
| `rho_labour` | 0.981 | (0.0, 0.999) | Persistence of labour productivity |
| `sigma_labour` | 0.198 | (0.0, 2.0) | Innovation sd of labour productivity |
| `rho_business` | 0.961 | (0.0, 0.999) | Persistence of business ability |
| `sigma_business` | 0.696 | (0.0, 3.0) | Innovation sd of business ability |
| `star_enter` | 2.1e-06 | (0.0, 0.1) | Chance to enter a state of very high productivity |
| `star_stay` | 0.985 | (0.0, 0.9999) | Chance to stay in it |
| `star_productivity` | 474 | (1.0, 5000.0) | Productivity in it, relative to the mean |

Structural options (not parameters): `n_a=120`, `n_labour=9`, `n_business=9`, `a_max=30000.0`.

## Solution method

Endogenous grid with a bracketed Newton step per state (hours and a tax on all income together); steady states by Broyden; transitions by the sequence-space Jacobian of the final steady state with Broyden updates.

## Usage

```python
import dynecon as ek
from dynecon import models
from dynecon.models import entrepreneurs
x = entrepreneurs.reform(entrepreneurs.equilibrium(), tax_labour=0.532, tax_capital=0.656); x.average_gain
```

## Benchmark and test

**Benchmark:** Boar and Midrigan (2023), Tables 1 and 2 and Figure 1.

**What the test checks:** Budgets, first-order conditions and the goods market; replacing a flat tax by itself changes nothing; inequality against the paper; ranking of the two taxes. (see `tests/models/` and `tests/solvers/perturbation/`).
