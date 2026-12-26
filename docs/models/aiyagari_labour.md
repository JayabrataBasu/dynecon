# aiyagari_labour

Aiyagari economy in which households also choose how much to work.

**Economics.** Hours rise with the wage for given consumption and fall with wealth. That works in two directions:
poor households can work more to rebuild their savings, but the productive also work more, which
widens the income gaps households insure against. Capital per unit of labour can therefore be higher
or lower than with fixed hours. Utility is CRRA in consumption less
``psi h^(1+1/frisch) / (1+1/frisch)``, so ``frisch`` is the elasticity of hours to the wage at an
unchanged marginal utility of consumption.

**Equations.** $u=\frac{c^{1-\sigma}}{1-\sigma}-\psi\frac{h^{1+1/\varphi}}{1+1/\varphi}$, $c+a'=(1+r)a+w(r)zh$, $\psi h^{1/\varphi}=w(r)z\,c^{-\sigma}$; firms as in `aiyagari`.

## Calibration

Source: Illustrative annual calibration; not tied to a specific paper.

| parameter | default | bounds | description |
|---|---:|---|---|
| `beta` | 0.96 | (0.5, 0.9999) | Discount factor |
| `sigma` | 1.5 | (0.2, 10.0) | CRRA coefficient |
| `psi` | 1 | (0.001, 10000.0) | Weight on the disutility of work |
| `frisch` | 0.5 | (0.01, 5.0) | Frisch elasticity of hours |
| `alpha` | 0.36 | (0.05, 0.95) | Capital share |
| `delta` | 0.08 | (0.0, 1.0) | Depreciation |
| `rho` | 0.9 | (0.0, 0.99) | Persistence of labour efficiency |
| `sigma_e` | 0.2 | (0.01, 1.0) | Innovation sd of labour efficiency |

Structural options (not parameters): `r=0.03`, `n_a=200`, `n_z=7`, `a_max=None`.

## Solution method

EGM with the hours condition solved in closed form + Young distribution + Brent on $K/L$.

## Usage

```python
import dynecon as ek
from dynecon import models
from dynecon.models import aiyagari_labour
eq = aiyagari_labour.equilibrium(frisch=0.5); eq.aggregates['hours']
```

## Benchmark and test

**Benchmark:** The `aiyagari` economy as the Frisch elasticity goes to zero.

**What the test checks:** First-order conditions and the Euler inequality at the borrowing limit; goods market clears; convergence to fixed hours. (see `tests/models/` and `tests/solvers/perturbation/`).
