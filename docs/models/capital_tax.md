# capital_tax

Changing the tax on capital income when wealth is unequal (Domeij and Heathcote 2004).

**Economics.** Cutting the capital tax raises saving and, in the end, wages. But labour must be taxed more from
the first day, while capital builds up over decades. Households with little wealth pay at once and
gain late, so most lose, although long-run comparisons show a gain. The path between the two
steady states therefore decides the answer.

**Equations.** $c+a'=(1+(1-\tau_k)r)a+(1-\tau_n)wz$; $B_{t+1}=(1+(1-\tau_k)r_t)B_t+G-\tau_kr_tK_t-\tau_nw_t$; $\int a=K+B$.

## Calibration

Source: Domeij and Heathcote (2004), Table 1, benchmark economy (annual).

| parameter | default | bounds | description |
|---|---:|---|---|
| `beta` | 0.965 | (0.5, 0.9999) | Discount factor |
| `sigma` | 1 | (0.2, 10.0) | CRRA coefficient |
| `alpha` | 0.36 | (0.05, 0.95) | Capital share |
| `delta` | 0.06 | (0.0, 1.0) | Depreciation |
| `tax_capital` | 0.397 | (-0.5, 0.95) | Tax rate on asset income |
| `tax_labour` | 0.269 | (-0.5, 0.95) | Tax rate on labour income |
| `tax_consumption` | 0 | (-0.5, 5.0) | Tax rate on consumption |
| `frisch` | 0 | (0.0, 5.0) | Wage elasticity of hours (0: fixed) |

Structural options (not parameters): `r=0.047`, `productivity=(0.167, 0.839, 5.087)`, `transition=((0.9, 0.1, 0.0), (0.005, 0.99, 0.005), (0.0, 0.1, 0.9))`, `n_a=200`, `a_max=200.0`.

## Solution method

EGM steady states; capital path by accelerated damped iteration, labour tax by secant steps on public debt.

## Usage

```python
import dynecon as ek
from dynecon import models
from dynecon.models import capital_tax
x = capital_tax.reform(capital_tax.equilibrium(), 0.0); x.average_gain, x.in_favour
```

## Benchmark and test

**Benchmark:** Domeij and Heathcote (2004), Tables 3 to 5, benchmark economy.

**What the test checks:** Both steady states, welfare gains and support for abolishing the capital tax against the paper; goods market and government budget along the path. (see `tests/models/` and `tests/solvers/perturbation/`).
