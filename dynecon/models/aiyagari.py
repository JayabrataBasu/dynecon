"""Aiyagari (1994) economy: incomplete markets, idiosyncratic income risk, capital market.

Economics note:
Households self-insure against uninsurable income risk by holding capital. Precautionary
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
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import ConvergenceWarning, GridWarning, ValidationError
from dynecon.model import AR1Shock, Control, Model, Param, State
from dynecon.models._equilibrium_helpers import asset_upper_bound, open_unit
from dynecon.models.registry import register, split_overrides
from dynecon.models.utility import crra, crra_marginal, crra_marginal_inverse, ieee
from dynecon.numerics._dispatch import resolve_backend
from dynecon.numerics.fixedpoint import fixed_point
from dynecon.simulation.distribution import TOP_MASS_WARN, aggregate, bracket, lottery_step
from dynecon.solvers.egm import egm_step
from dynecon.solvers.equilibrium import EquilibriumSolution, solve_stationary_equilibrium
from dynecon.utils.validation import check_array, check_finite

__all__ = [
    "ANALYTIC",
    "CALIBRATION_SOURCE",
    "DEFAULTS",
    "PARAMS",
    "TransitionPath",
    "build",
    "capital_demand",
    "equilibrium",
    "excess_demand",
    "transition",
    "wage",
]

CALIBRATION_SOURCE = (
    "Textbook calibration in the spirit of Aiyagari (1994): beta 0.96, alpha 0.36, delta 0.08, "
    "CRRA 3, rho 0.6, innovation sd 0.2 (unconditional sd 0.25, so not a cell of the paper's "
    "Table II; see the note on sigma_e in the module docstring)."
)

PARAMS: dict[str, Param] = {
    "beta": Param(0.96, bounds=(0.5, 0.9999), description="Discount factor"),
    "sigma": Param(3.0, bounds=(0.2, 10.0), description="CRRA coefficient"),
    "alpha": Param(0.36, bounds=(0.05, 0.95), description="Capital share"),
    "delta": Param(0.08, bounds=(0.0, 1.0), description="Depreciation"),
    "rho": Param(0.6, bounds=(0.0, 0.99), description="Income persistence"),
    "sigma_e": Param(0.2, bounds=(0.01, 1.0), description="Income innovation sd"),
}
# a_max=None: upper asset bound from beta and r (asset_upper_bound); a number fixes the grid.
DEFAULTS: dict[str, Any] = {
    "r": 0.03,
    "n_a": 200,
    "n_z": 7,
    "a_max": None,
    "income_method": "rouwenhorst",
    "income_width": 3.0,
}


def capital_demand(r: Any, alpha: Any, delta: Any, labour: float = 1.0) -> Any:
    """Firm demand ``K_d = L ((r + delta) / alpha)^(1/(alpha - 1))``."""
    r, alpha, delta = ieee(r), ieee(alpha), ieee(delta)
    return ieee(labour) * ((r + delta) / alpha) ** (1.0 / (alpha - 1.0))


def wage(r: Any, alpha: Any, delta: Any) -> Any:
    """Wage ``(1 - alpha) (K/L)^alpha`` implied by the interest rate (``L = 1``)."""
    alpha = ieee(alpha)
    return (1.0 - alpha) * capital_demand(r, alpha, delta) ** alpha


ANALYTIC = {
    "capital_demand": capital_demand,
    "wage": wage,
    "complete_markets_rate": lambda beta: 1.0 / beta - 1.0,
}


def build(**overrides: Any) -> Model:
    """Household problem at interest rate ``r`` (wage from the firm's first-order conditions)."""
    opts = split_overrides(
        overrides, {**{k: v.value for k, v in PARAMS.items()}, **DEFAULTS}, "model"
    )
    r = float(opts["r"])
    if opts["income_method"] not in ("rouwenhorst", "tauchen"):
        raise ValidationError(
            f"income_method must be 'rouwenhorst' or 'tauchen', got {opts['income_method']!r}"
        )
    m = Model("aiyagari")
    m.params(**{k: Param(opts[k], p.bounds, p.free, p.description) for k, p in PARAMS.items()})
    m.params(r=Param(r, bounds=(-opts["delta"], 1.0), description="Interest rate (price)"))
    m.add_state(
        State(
            "assets",
            bounds=(0.0, opts["a_max"] or asset_upper_bound(opts["beta"], r)),
            grid_type="exp",
            n_points=opts["n_a"],
            grid_curvature=4.0,
        )
    )
    m.add_state(
        State(
            "income",
            shock=AR1Shock(
                "rho",
                "sigma_e",
                opts["n_z"],
                log=True,
                normalize=True,
                method=opts["income_method"],
                width=opts["income_width"],
            ),
        )
    )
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
        resources=lambda a, zz, p: (1.0 + p.r) * a + wage(p.r, p.alpha, p.delta) * zz,
        marginal_return=lambda a, zz, p: 1.0 + p.r,
    )
    return m


def excess_demand(mu: Any, _c: Any, a_next: Any, _a_grid: Any, _z: Any, p: Any) -> Any:
    """Capital excess demand ``E[a'] - K_d(r)``; JAX-traceable (see ``equilibrium_moments``)."""
    return (mu * a_next).sum() - capital_demand(p.r, p.alpha, p.delta)


def equilibrium(
    *, check_convergence: bool = False, convergence_tol: float = 1e-4, **overrides: Any
) -> EquilibriumSolution:
    """Stationary equilibrium interest rate, aggregates and wealth distribution.

    ``check_convergence=True`` solves the economy again with twice as many asset points and
    warns (:class:`GridWarning`) if the interest rate moves by more than ``convergence_tol``
    (absolute, so 1e-4 is 0.01 percentage points); the change is stored in
    ``aggregates["price_change_finer_grid"]``. It doubles the cost. A grid ceiling that is high
    for the number of points can bias the answer with no mass at the top node, so that test
    alone does not show convergence.
    """
    if check_convergence:
        tol = check_finite(convergence_tol, "convergence_tol", positive=True)
        eq = equilibrium(**overrides)
        n_a = int(eq.model.grids["assets"].shape[0])  # type: ignore[union-attr]
        fine = equilibrium(**{**overrides, "n_a": 2 * n_a})
        change = float(abs(fine.price - eq.price))
        eq.aggregates["price_change_finer_grid"] = change
        if change > tol:
            warnings.warn(
                f"the interest rate moves by {change:.2e} on a grid twice as fine (tolerance "
                f"{tol:.1e}); raise n_a or lower a_max",
                GridWarning,
                stacklevel=2,
            )
        return eq
    opts = split_overrides(
        overrides, {**{k: v.value for k, v in PARAMS.items()}, **DEFAULTS}, "model"
    )
    if "r" in overrides:
        raise ValidationError("r is the equilibrium price; do not override it")
    kw = {k: v for k, v in opts.items() if k != "r"}
    alpha, delta = opts["alpha"], opts["delta"]
    beta = open_unit(opts["beta"], "beta", right_closed=True)

    def excess(r: float, sol: Any, mu: Any) -> tuple[float, dict[str, float]]:
        supply = aggregate(mu, sol.grids["assets"][:, None])
        demand = capital_demand(r, alpha, delta)
        return supply - demand, {
            "capital_supply": supply,
            "capital_demand": demand,
            "output": demand**alpha,
            "wage": wage(r, alpha, delta),
            "mass_at_top": float(mu[-1].sum()),
        }

    return solve_stationary_equilibrium(
        lambda r: build(r=r, **kw).compile(),
        "r",
        (-delta + 1e-4, 1.0 / beta - 1.0 - 1e-6),
        excess,
        tol=1e-10,
    )


@dataclass(frozen=True)
class TransitionPath:
    """Perfect-foresight paths after a one-off TFP shock; entry ``t`` of each array is period t."""

    tfp: npt.NDArray[np.float64]
    capital: npt.NDArray[np.float64]  # held entering period t, so capital[0] is the initial one
    r: npt.NDArray[np.float64]
    wage: npt.NDArray[np.float64]
    consumption: npt.NDArray[np.float64]
    output: npt.NDArray[np.float64]
    capital_end: float  # held after the last period
    steady_state: EquilibriumSolution  # the one the economy converges to
    converged: bool
    iterations: int
    residual: float  # largest undamped update of capital, relative to the steady state


def _initial_distribution(initial: Any, a: Any, z: Any, P: Any) -> Any:
    """The wealth distribution of ``initial`` on the asset grid ``a``, preserving mean wealth."""
    if (
        not isinstance(initial, EquilibriumSolution)
        or initial.model is None
        or initial.model.name != "aiyagari"
        or initial.distribution is None
    ):
        raise ValidationError("initial must be the result of aiyagari.equilibrium")
    shock = initial.model.shock_process("income")
    if shock.P.shape != P.shape or not (np.allclose(shock.P, P) and np.allclose(shock.values, z)):
        raise ValidationError("initial must have the same income process (rho, sigma_e, n_z)")
    mu, a_old = initial.distribution, initial.model.grids["assets"]
    k, w, _ = bracket(a, a_old)
    out = np.zeros((a.shape[0], z.shape[0]))
    np.add.at(out, k, mu * w[:, None])
    np.add.at(out, k + 1, mu * (1.0 - w[:, None]))
    lost = 1.0 - aggregate(out, a[:, None]) / aggregate(mu, a_old[:, None])
    if lost > 1e-6:
        warnings.warn(
            f"{lost:.2%} of initial wealth lies above the new asset grid and is cut: raise a_max",
            GridWarning,
            stacklevel=3,
        )
    return out


def transition(
    tfp: npt.ArrayLike,
    *,
    initial: EquilibriumSolution | None = None,
    damping: float = 0.05,
    tol: float = 1e-7,
    max_iter: int = 500,
    **overrides: Any,
) -> TransitionPath:
    """Transition path after an unforeseen, then perfectly foreseen, TFP path (an "MIT shock").

    The economy starts in the stationary equilibrium (TFP 1). ``tfp[t]`` is productivity in
    period ``t``; after the last entry it is 1 and households follow their stationary policy, so
    make the path long enough to die out (:class:`ConvergenceWarning` if capital has not
    returned within 0.1% of its level, or 5% of its largest deviation). The capital path is found
    by damped iteration with Anderson acceleration: lower ``damping`` if it diverges. ``tol`` is
    relative to the level of capital, so lower it in proportion for shocks well below 1%.
    ``overrides`` are those of :func:`equilibrium`.

    For a permanent change pass ``initial``, the :func:`equilibrium` of the old parameters: the
    economy starts from its wealth distribution and moves to the equilibrium of ``overrides``,
    which hold from period 0 (``tfp=np.ones(n)`` for no TFP shock). The income process must be
    the same in both.
    """
    z_path = check_array(tfp, "tfp", ndim=1)
    if z_path.size == 0 or not np.all(z_path > 0.0):
        raise ValidationError("tfp must be a non-empty path of positive numbers")
    damping = check_finite(damping, "damping")
    if not 0.0 < damping <= 1.0:
        raise ValidationError("damping must lie in (0, 1]")
    tol = check_finite(tol, "tol", positive=True)
    eq = equilibrium(**overrides)
    hh, model, mu_ss = eq.household_solution, eq.model, eq.distribution
    assert hh is not None and model is not None and mu_ss is not None
    prob: Any = model.problem
    p = model.p
    a = model.grids["assets"]
    shock = model.shock_process("income")
    z, P = shock.values, shock.P
    _, lottery = resolve_backend("distribution_lottery", backend=None)
    n_t = z_path.size
    k_ss = eq.aggregates["capital_supply"]
    mu_0, k_0 = mu_ss, k_ss
    if initial is not None:
        mu_0 = _initial_distribution(initial, a, z, P)
        k_0 = aggregate(mu_0, a[:, None])
    top = 0.0

    def prices(k: Any) -> tuple[Any, Any]:
        r = p.alpha * z_path * k ** (p.alpha - 1.0) - p.delta
        return r, (1.0 - p.alpha) * z_path * k**p.alpha

    def paths(k: Any) -> tuple[Any, Any]:
        """Household capital held after each period, and consumption, given capital ``k``."""
        nonlocal top
        r, w = prices(k)
        policy: list[Any] = [None] * n_t
        c_next, r_next = hh.policy["consumption"], eq.price
        for t in range(n_t - 1, -1, -1):  # backward: policies
            cash = (1.0 + r[t]) * a[:, None] + w[t] * z[None, :]
            gross = np.full(cash.shape, 1.0 + r_next)
            c_next = egm_step(c_next, prob, p, p.beta, a, P, gross, cash)
            policy[t] = (c_next, cash - c_next)
            r_next = r[t]
        mu, top = mu_0, 0.0
        held, cons = np.empty(n_t), np.empty(n_t)
        for t, (c, a_next) in enumerate(policy):  # forward: distribution
            cons[t] = np.sum(mu * c)
            mu = lottery_step(mu, a, a_next, P, lottery)
            held[t] = np.sum(mu * a[:, None])
            top = max(top, float(mu[-1].sum()))
        return held, cons

    def update(x: Any) -> Any:  # x = capital / steady-state capital
        held, _ = paths(x * k_ss)
        return np.concatenate([[k_0 / k_ss], held[:-1] / k_ss])

    start = np.ones(n_t)
    start[0] = k_0 / k_ss
    # Acceleration needs a damped map: the undamped one is strongly unstable. ``lower`` keeps
    # extrapolated capital positive.
    res = fixed_point(
        lambda x: x + damping * (update(x) - x),
        start,
        tol=tol * damping,
        max_iter=max_iter,
        anderson=5,
        lower=0.05,
        name="transition",
    )
    capital = res.x * k_ss
    held, cons = paths(capital)
    r, w = prices(capital)
    if top > TOP_MASS_WARN:
        warnings.warn(
            f"{top:.1%} of the mass reaches the top asset-grid node: raise a_max",
            GridWarning,
            stacklevel=2,
        )
    gap = abs(float(held[-1]) / k_ss - 1.0)
    # The second test catches small shocks; 1e-5 is numerical noise in the level.
    largest = float(np.max(np.abs(capital / k_ss - 1.0)))
    if res.converged and (gap > 1e-3 or gap > max(0.05 * largest, 1e-5)):
        warnings.warn(
            f"capital is still {gap:.2%} from the steady state after the last period: "
            "lengthen the tfp path",
            ConvergenceWarning,
            stacklevel=2,
        )
    return TransitionPath(
        tfp=z_path,
        capital=capital,
        r=r,
        wage=w,
        consumption=cons,
        output=z_path * capital**p.alpha,
        capital_end=float(held[-1]),
        steady_state=eq,
        converged=res.converged,
        iterations=res.iterations,
        residual=res.residual / damping,
    )


register("aiyagari", build)
