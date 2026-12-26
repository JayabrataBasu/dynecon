# life_cycle

Why are the wealthiest so wealthy? Lives, bequests and theories of the top (Hubmer et al. 2026).

**Economics.** People earn, save, retire and die, and their children inherit. In this plain story hardly anyone is
very rich. Something must be added: a few enormous salaries, some families who are far more patient,
or a wish to leave wealth behind that grows with wealth. All can be set to give a rich top 0.1%, but
they disagree on how those people got there: by saving a high salary, or by inheriting.

**Equations.** $c+a'=R(a)+y_h(e,\varepsilon)$ from age 24 to 100; $V_h=\max u(c)+\beta s_hE V_{h+1}(a')+(1-s_h)\,\omega\,u(b(a')+\kappa)$. A child inherits $b(a')$ after tax; log earnings are a random walk plus a blip, both mixtures of two normals.

## Calibration

Source: Hubmer, Halvorsen, Salgado and Ozkan (2026), replication package doi:10.5281/zenodo.20752290 (CC BY 4.0); Norway, annual; labour income per person averages 1 before transitory shocks and superstars.

| parameter | default | bounds | description |
|---|---:|---|---|
| `beta` | 0.975124 | (0.5, 1.2) | Discount factor |
| `beta_sd` | 0 | (0.0, 0.3) | Spread of the discount factor |
| `risk_aversion` | 1 | (0.2, 20.0) | Relative risk aversion |
| `r` | 0.0546901 | (-0.05, 0.3) | Return before tax |
| `bequest_weight` | 0 | (0.0, 10000.0) | Weight on leaving a bequest |
| `bequest_shift` | 1 | (1e-06, 1000000.0) | Bequest that counts as a start |
| `star_level` | 0 | (0.0, 10.0) | Log earnings of a superstar |
| `star_exit` | 0.355579 | (0.001, 1.0) | Chance to stop being one |
| `star_share` | 0 | (0.0, 0.05) | Long-run share of superstars |
| `type_persistence` | 0.24 | (0.0, 0.95) | Similarity of parent and child |
| `ability_sd` | 0.319927 | (0.01, 1.5) | Spread of lifelong ability |
| `tax_capital` | 0.28 | (0.0, 0.95) | Tax on capital income |
| `tax_wealth` | 0.002 | (0.0, 0.2) | Tax on wealth above the exemption |
| `tax_wealth_from` | 0.32 | (0.0, 10000.0) | Exemption, in units of average wealth in the data |
| `tax_bequest_scale` | 1 | (0.0, 5.0) | Scale of the bequest tax rates |

Structural options (not parameters): `n_a=200`, `a_max=70000.0`, `n_ability=5`, `n_beta=11`, `earnings_cuts=(0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 0.999)`, `tol=1e-09`.

## Solution method

Endogenous grid by age; exact bin-to-bin earnings chances; histogram by type and age; the steady state across generations directly from its linear map; the past of any wealth group by running the chances backwards.

## Usage

```python
import dynecon as ek
from dynecon import models
from dynecon.models import life_cycle
from dynecon.models.life_cycle import CALIBRATIONS
x = life_cycle.population(**CALIBRATIONS['superstar']); x.moments()
```

## Benchmark and test

**Benchmark:** Hubmer, Halvorsen, Salgado and Ozkan (2026), Table II, panel A and the top-group split of panel B, columns Basic and Superstar.

**What the test checks:** Closed form with bequests, brute force, infinite-horizon limit; people, bequests and budgets add up; wealth, top shares and the reasons for the top gap against the paper; endless fortunes refused. (see `tests/models/` and `tests/solvers/perturbation/`).
