# search

Mortensen-Pissarides search and matching model with aggregate productivity shocks.

**Economics.** Firms post vacancies until the expected cost of filling a job equals its value; wages split the
match surplus by Nash bargaining. Labour-market tightness (vacancies per unemployed worker) jumps
with productivity while unemployment adjusts slowly. Under this standard calibration tightness
barely responds to productivity, which is the volatility puzzle of Shimer (2005).

**Equations.** $u'=u+s(1-u)-m\theta^{1-\eta}u$, $v=\theta u$, $\frac{c\theta^{\eta}}{m}=\beta E[(1-\gamma)(z'-b)-\gamma c\theta'+(1-s)\frac{c\theta'^{\eta}}{m}]$.

## Calibration

Source: Monthly calibration in the spirit of Shimer (2005): separation 0.034, job finding 0.45, b 0.4, matching elasticity and bargaining weight 0.72; the vacancy cost puts tightness at 1.

| parameter | default | bounds | description |
|---|---:|---|---|
| `beta` | 0.996 | (0.5, 0.9999) | Discount factor |
| `s` | 0.034 | (0.001, 0.9) | Separation rate |
| `m` | 0.45 | (0.01, 1.0) | Matching efficiency |
| `eta` | 0.72 | (0.05, 0.95) | Matching elasticity of unemployment |
| `gamma` | 0.72 | (0.01, 0.99) | Worker bargaining weight |
| `b` | 0.4 | (0.0, 0.99) | Flow value of unemployment |
| `c` | 0.2088 | (0.001, 10.0) | Vacancy posting cost |
| `rho` | 0.983 | (0.0, 0.999) | Productivity persistence |
| `sigma_e` | 0.007 | (0.0001, 0.5) | Productivity innovation std |

Structural options (not parameters): none.

## Solution method

Perturbation.

## Usage

```python
import dynecon as ek
from dynecon import models

sol = ek.solve(models.load('search').compile()); irf = irf(sol, 'eps_z')
```

## Benchmark and test

**Benchmark:** Closed-form log-linear elasticity of tightness to productivity (`tightness_elasticity`).

**What the test checks:** Free entry and flow balance in the steady state; elasticity against the closed form; a higher $b$ amplifies. (see `tests/models/` and `tests/solvers/perturbation/`).
