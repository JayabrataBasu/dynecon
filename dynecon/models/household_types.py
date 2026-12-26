"""Populations of permanent household types: patience, returns and finite lives.

Economics note:
Households save in one asset against income risk, cannot borrow, and die with a constant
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
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import ConvergenceError, GridWarning, ValidationError
from dynecon.core.solution import Solution
from dynecon.model import Control, MarkovShock, Model, Param, State
from dynecon.models._equilibrium_helpers import open_unit
from dynecon.models.registry import register, split_overrides
from dynecon.models.utility import crra, crra_marginal, crra_marginal_inverse
from dynecon.numerics._dispatch import resolve_backend
from dynecon.numerics.discretization import rouwenhorst
from dynecon.numerics.fixedpoint import fixed_point
from dynecon.numerics.integration import gauss_hermite_normal
from dynecon.numerics.markov import stationary_distribution
from dynecon.simulation.distribution import (
    TOP_MASS_WARN,
    aggregate,
    lorenz_curve,
    lottery_step,
    marginal_distribution,
    quantile,
    stationary_distribution_young,
)
from dynecon.solvers.egm import solve_egm
from dynecon.utils.validation import check_array, check_finite, check_int

__all__ = [
    "CALIBRATION_SOURCE",
    "DEFAULTS",
    "PARAMS",
    "Population",
    "build",
    "calibrate_population",
    "equilibrium_population",
    "income_process",
    "solve_population",
    "stationary_distribution_with_death",
]

Array = npt.NDArray[np.float64]

CALIBRATION_SOURCE = (
    "Kaplan and Violante (2022), 'The Marginal Propensity to Consume in Heterogeneous Agent "
    "Models', NBER WP 30013: quarterly one-asset baseline (section 2.1) and quarterly baseline "
    "income process (Table A.2)."
)

PARAMS: dict[str, Param] = {
    "beta": Param(
        0.98**0.25, bounds=(0.5, 0.9999), description="Effective discount factor (incl. survival)"
    ),
    "sigma": Param(1.0, bounds=(0.2, 10.0), description="CRRA coefficient"),
    "r": Param(0.0025, bounds=(-0.1, 0.2), description="Net return on saving"),
    "survival": Param(
        1.0 - 1.0 / 200.0, bounds=(0.5, 1.0), description="Probability of surviving the period"
    ),
}
DEFAULTS: dict[str, Any] = {
    "rho": 0.988,
    "var_persistent": 0.0439,
    "arrival_persistent": 0.25,
    "var_transitory": 0.6376,
    "arrival_transitory": 0.25,
    "n_persistent": 11,
    "n_transitory": 5,
    "a_max": 2000.0,
    "n_a": 200,
    "curvature": 9.0,
}


def income_process(
    rho: float = DEFAULTS["rho"],
    var_persistent: float = DEFAULTS["var_persistent"],
    arrival_persistent: float = DEFAULTS["arrival_persistent"],
    var_transitory: float = DEFAULTS["var_transitory"],
    arrival_transitory: float = DEFAULTS["arrival_transitory"],
    n_persistent: int = DEFAULTS["n_persistent"],
    n_transitory: int = DEFAULTS["n_transitory"],
) -> MarkovShock:
    """Income ``exp(z + e)``, scaled to mean 1, whose shocks arrive only in some periods.

    ``z' = rho z + eta`` where ``eta`` is ``N(0, var_persistent)`` with probability
    ``arrival_persistent`` and zero otherwise; ``e`` is drawn afresh each period in the same way
    from ``var_transitory`` and ``arrival_transitory``. States are ordered with the persistent
    component varying slowest.

    The variance and all autocovariances of log income equal those of the continuous process:
    ``z`` is a Rouwenhorst chain with the innovation variance of ``eta``. It does not reproduce the
    kurtosis of ``eta``.

    The paper's equation (A.1) gives the shocks a mean of minus half their variance, but with its
    parameter estimates only mean-zero shocks reproduce the annual income moments it targets
    (variance 0.504, variance of one- and five-year growth 0.142 and 0.295), so they are used here.
    """
    q_z = open_unit(arrival_persistent, "arrival_persistent", right_closed=True)
    q_e = open_unit(arrival_transitory, "arrival_transitory", right_closed=True)
    v_z = check_finite(var_persistent, "var_persistent", positive=True)
    v_e = check_finite(var_transitory, "var_transitory", positive=True)
    z, P = rouwenhorst(rho, np.sqrt(q_z * v_z), n_persistent)
    n_e = check_int(n_transitory, "n_transitory", 1, 49)
    if n_e % 2 == 0:
        raise ValidationError(f"n_transitory must be odd (the middle state is 'no shock'): {n_e}")
    x, w = gauss_hermite_normal(n_e)
    e, pi_e = np.sqrt(v_e) * x, q_e * w
    pi_e[n_e // 2] += 1.0 - q_e
    with np.errstate(over="ignore", invalid="ignore"):
        y = np.exp(z[:, None] + e[None, :]).ravel()
        y = y / float(np.outer(stationary_distribution(P), pi_e).ravel() @ y)
    return MarkovShock(
        check_array(y, "income"), check_array(np.kron(P, np.tile(pi_e, (n_e, 1))), "P")
    )


def build(**overrides: Any) -> Model:
    """Saving problem of one household type; override ``PARAMS`` or ``DEFAULTS``."""
    opts = split_overrides(
        overrides, {**{k: v.value for k, v in PARAMS.items()}, **DEFAULTS}, "model"
    )
    m = Model("household_types")
    m.params(**{k: Param(opts[k], p.bounds, p.free, p.description) for k, p in PARAMS.items()})
    m.add_state(
        State(
            "assets",
            bounds=(0.0, opts["a_max"]),
            grid_type="exp",
            n_points=opts["n_a"],
            grid_curvature=opts["curvature"],
        )
    )
    income = (
        "rho",
        "var_persistent",
        "arrival_persistent",
        "var_transitory",
        "arrival_transitory",
        "n_persistent",
        "n_transitory",
    )
    m.add_state(State("income", shock=income_process(**{k: opts[k] for k in income})))
    m.add_control(Control("consumption"))
    m.set_problem(
        "saving",
        asset="assets",
        shock="income",
        control="consumption",
        discount="beta",
        utility=lambda c, p: crra(c, p.sigma),
        marginal_utility=lambda c, p: crra_marginal(c, p.sigma),
        inverse_marginal_utility=lambda x, p: crra_marginal_inverse(x, p.sigma),
        resources=lambda a, z, p: (1.0 + p.r) * a + z,
        marginal_return=lambda a, z, p: 1.0 + p.r,
    )
    return m


def stationary_distribution_with_death(solution: Solution) -> Array:
    """Stationary mass on the (asset, income) grid of a solved ``household_types`` model.

    Each household survives with probability ``survival`` (a model parameter). Newborns replace
    the dead: they hold no wealth and draw income from its stationary distribution.
    """
    if solution.model is None or solution.model.name != "household_types":
        raise ValidationError("solution must solve a household_types model")
    s = solution.params["survival"]
    if s == 1.0:
        return stationary_distribution_young(solution)
    a, a_next = solution.grids["assets"], solution.policy["assets_next"]
    P = solution.model.shock_process("income").P
    _, lottery = resolve_backend("distribution_lottery", backend=None)
    newborn = np.zeros_like(a_next)
    newborn[0] = stationary_distribution(P)

    def step(mu: Array) -> Array:
        out: Array = s * lottery_step(mu, a, a_next, P, lottery) + (1.0 - s) * newborn
        return out

    mu = fixed_point(
        step, newborn, tol=1e-11, max_iter=20_000, anderson=5, norm="l1", name="death"
    ).x
    if (top := float(mu[-1].sum())) > TOP_MASS_WARN:
        warnings.warn(
            f"{top:.1%} of the stationary mass sits on the top asset-grid node: raise a_max",
            GridWarning,
            stacklevel=2,
        )
    return mu


@dataclass(frozen=True)
class Population:
    """Permanent types solved side by side; entry ``i`` of each tuple belongs to type ``i``.

    Wealth is in units of mean income per period (divide by 4 for mean annual earnings).
    """

    weights: Array
    solutions: tuple[Solution, ...]
    distributions: tuple[Array, ...]  # each sums to one on its own (asset, income) grid
    wealth_grid: Array  # union of the types' asset grids
    wealth_mass: Array  # pooled population mass on wealth_grid

    @property
    def mean_wealth(self) -> float:
        return aggregate(self.wealth_mass, self.wealth_grid)

    @property
    def median_wealth(self) -> float:
        return quantile(self.wealth_mass, self.wealth_grid, 0.5)

    def share_below(self, wealth: float) -> float:
        """Share of households with wealth at or below ``wealth``."""
        return float(self.wealth_mass[self.wealth_grid <= check_finite(wealth, "wealth")].sum())

    def top_share(self, top: float = 0.1) -> float:
        """Share of all wealth held by the richest fraction ``top`` of households."""
        people, held = lorenz_curve(self.wealth_grid, self.wealth_mass)
        return float(1.0 - np.interp(1.0 - open_unit(top, "top"), people, held))


def _check_types(types: Any) -> None:
    if not isinstance(types, Sequence) or not all(isinstance(t, Mapping) for t in types):
        raise ValidationError("types must be a sequence of mappings of parameter overrides")


def _weights(weights: npt.ArrayLike | None, n: int) -> Array:
    if n == 0:
        raise ValidationError("types must contain at least one type")
    if weights is None:
        return np.full(n, 1.0 / n)
    w = check_array(weights, "weights", ndim=1)
    if w.size != n:
        raise ValidationError(f"need one weight per type: got {w.size} for {n} types")
    if np.any(w < 0.0) or abs(float(w.sum()) - 1.0) > 1e-8:
        raise ValidationError(f"weights must be non-negative and sum to one, got {w.tolist()}")
    return w


def _check_finite_wealth(params: Mapping[str, float], label: str) -> None:
    """Refuse a type whose problem has no solution or whose mean wealth is infinite.

    Rich households' wealth grows by ``(beta (1 + r))^(1/sigma)`` a period. With death that may
    exceed 1, as long as death outpaces it.
    """
    gross = 1.0 + params["r"]
    growth = (params["beta"] * gross) ** (1.0 / params["sigma"])
    if params["survival"] * growth >= 1.0 or 1.0 <= growth >= gross:
        raise ValidationError(
            f"{label}: beta * (1 + r) = {params['beta'] * gross:.6f} is too high (beta includes "
            f"survival): the wealth of rich households grows by a factor {growth:.6f} a period, "
            f"which with survival {params['survival']:g} leaves no finite mean wealth. Lower beta "
            "or r"
        )


def _solve(
    types: Sequence[Mapping[str, Any]],
    weights: npt.ArrayLike | None,
    common: Mapping[str, Any],
    start: Sequence[Array | None] | None = None,
) -> Population:
    _check_types(types)
    w = _weights(weights, len(types))
    models = [build(**{**common, **t}).compile() for t in types]
    for i, m in enumerate(models):
        _check_finite_wealth(m.parameters.values, f"type {i}")
    solutions = []
    for i, m in enumerate(models):
        with warnings.catch_warnings():
            # the solver's test assumes infinite lives; _check_finite_wealth is the one with death
            warnings.filterwarnings("ignore", r"beta \* \(marginal return\)", GridWarning)
            sol = solve_egm(m, initial=None if start is None else start[i])
        if not sol.converged:
            raise ConvergenceError(
                f"the household problem of type {i} did not converge: its beta * (1 + r) may be "
                "too close to the limit where wealth is infinite; lower beta, r or the bracket"
            )
        solutions.append(sol)
    mus = [stationary_distribution_with_death(sol) for sol in solutions]
    grid, node = np.unique(
        np.concatenate([sol.grids["assets"] for sol in solutions]), return_inverse=True
    )
    pooled = np.concatenate(
        [wi * marginal_distribution(mu, 0) for wi, mu in zip(w, mus, strict=True)]
    )
    mass = np.asarray(np.bincount(node, weights=pooled), dtype=np.float64)
    return Population(w, tuple(solutions), tuple(mus), grid, mass)


def solve_population(
    types: Sequence[Mapping[str, Any]], weights: npt.ArrayLike | None = None, **common: Any
) -> Population:
    """Solve permanent types and pool their wealth.

    ``types[i]`` holds the overrides of :func:`build` that set type ``i`` apart, for example
    ``[{"beta": 0.98}, {"beta": 0.99}]``; ``common`` overrides apply to every type. ``weights``
    are population shares (equal by default).
    """
    return _solve(types, weights, common)


def calibrate_population(
    types_at: Callable[[float], Sequence[Mapping[str, Any]]],
    bracket: tuple[float, float],
    target_wealth: float,
    weights: npt.ArrayLike | None = None,
    **common: Any,
) -> tuple[float, Population]:
    """Find ``x`` in ``bracket`` at which mean wealth is ``target_wealth``; ``(x, population)``.

    ``types_at(x)`` gives the types as in :func:`solve_population`; mean wealth must rise with
    ``x``. Five types around an annualised effective discount factor ``x``, spaced by 0.005 in the
    quarterly one (the spacing that reproduces the paper's Table 3, whose text calls it annual)::

        lambda x: [{"beta": x**0.25 + d} for d in (-0.01, -0.005, 0.0, 0.005, 0.01)]

    ``target_wealth`` is in units of mean income per period: 4 x 4.1 for 4.1 times mean annual
    earnings.
    """
    from scipy.optimize import brentq

    target = check_finite(target_wealth, "target_wealth", positive=True)
    lo, hi = check_finite(bracket[0], "bracket[0]"), check_finite(bracket[1], "bracket[1]")
    if not lo < hi:
        raise ValidationError("bracket must satisfy lo < hi")
    start: list[Array | None] | None = None
    means: dict[float, float] = {}

    def gap(x: float) -> float:
        nonlocal start
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", GridWarning)  # only the grid at the answer matters
            pop = _solve(types_at(x), weights, common, start)
        start = [sol.policy["consumption"] for sol in pop.solutions]
        means[x] = pop.mean_wealth
        return 1.0 - target / max(means[x], 1e-12)  # close to linear in x, unlike the mean

    g_lo, g_hi = gap(lo), gap(hi)
    if g_lo > 0.0 or g_hi < 0.0:
        raise ValidationError(
            f"target_wealth {target:g} cannot be reached on the bracket: mean wealth is "
            f"{means[lo]:g} at {lo:g} and {means[hi]:g} at {hi:g}"
        )
    # cached endpoints: brentq evaluates them again
    ends = {lo: g_lo, hi: g_hi}
    x = float(brentq(lambda v: ends[v] if v in ends else gap(v), lo, hi, xtol=1e-8, rtol=1e-12))
    return x, _solve(types_at(x), weights, common, start)


def equilibrium_population(
    types: Sequence[Mapping[str, Any]],
    weights: npt.ArrayLike | None = None,
    *,
    alpha: float = 0.36,
    delta: float = 0.02,
    **common: Any,
) -> tuple[float, Population]:
    """Interest rate at which the types' wealth equals firms' capital; ``(r, population)``.

    Firms are those of the ``aiyagari`` model, with capital share ``alpha`` and depreciation
    ``delta`` per period. With CRRA utility and no borrowing, wealth is proportional to the wage,
    so the population stays in units of mean labour income and firms demand
    ``K / w = alpha / ((1 - alpha) (r + delta))`` in the same units. All types earn ``r``: a type
    cannot set its own, because nothing here would pay for the difference. With ``survival`` below
    one the wealth of the dead leaves the economy, a loss of ``(1 - survival) E[a']`` a period.
    """
    from scipy.optimize import brentq

    alpha, delta = open_unit(alpha, "alpha"), open_unit(delta, "delta", right_closed=True)
    _check_types(types)
    if "r" in common or any("r" in t for t in types):
        raise ValidationError("r is the equilibrium price; do not override it")
    start: list[Array | None] | None = None

    def excess(r: float) -> float:
        nonlocal start
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", GridWarning)  # only the grid at the answer matters
            pop = _solve(types, weights, {**common, "r": r}, start)
        start = [sol.policy["consumption"] for sol in pop.solutions]
        # demand over supply, not the difference: close to linear where wealth explodes
        return 1.0 - alpha / ((1.0 - alpha) * (r + delta)) / max(pop.mean_wealth, 1e-12)

    full = [{**{k: v.value for k, v in PARAMS.items()}, **common, **t} for t in types]
    _weights(weights, len(full))
    # Wealth is infinite at the first r where a type's growth outpaces death.
    limit = min(
        open_unit(t["survival"], "survival", right_closed=True)
        ** -check_finite(t["sigma"], "sigma", positive=True)
        / open_unit(t["beta"], "beta")
        - 1.0
        for t in full
    )
    lo = -delta + 1e-4
    if limit <= lo:
        raise ValidationError(
            "no equilibrium: some type has infinite wealth at every r above -delta"
        )
    # Approach the limit from below and stop at the first excess supply: the household problem
    # stops converging close to it.
    hi, step = lo, limit - lo
    for _ in range(40):
        step *= 0.5
        hi = limit - step
        if excess(hi) > 0.0:
            break
        lo = hi
    else:
        raise ConvergenceError(f"no interest rate below {limit:.6f} clears the capital market")
    r = float(brentq(excess, lo, hi, xtol=1e-10, rtol=1e-12))
    return r, _solve(types, weights, {**common, "r": r}, start)


register("household_types", build)
