"""Taxes, transfers and public debt with uninsured income risk (Aiyagari and McGrattan 1998).

Economics note:
Public debt gives households one more safe asset to hold against bad luck, which helps those near
the borrowing limit. It also crowds out capital, and the interest on it needs taxes that
discourage work and saving. The two sides nearly cancel, so welfare is very flat in debt.

The economy grows at rate ``growth``. Assets, consumption, debt, spending and transfers are all
measured relative to output, on the balanced growth path. Utility is
``(c^eta l^(1-eta))^(1-sigma) / (1-sigma)`` with leisure ``l = 1 - h``; one flat tax rate on labour
and interest income balances the government budget.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np

from dynecon.core.errors import (
    ConvergenceError,
    GridWarning,
    ModelSpecificationError,
    ValidationError,
)
from dynecon.model import AR1Shock, Control, Model, Param, State
from dynecon.models.registry import register, split_overrides
from dynecon.models.utility import crra
from dynecon.simulation.distribution import aggregate, stationary_distribution_young
from dynecon.solvers.api import solve
from dynecon.solvers.equilibrium import EquilibriumSolution, solve_stationary_equilibrium

__all__ = ["CALIBRATION_SOURCE", "DEFAULTS", "PARAMS", "build", "equilibrium", "welfare_gain"]

CALIBRATION_SOURCE = (
    "Aiyagari and McGrattan (1998), equation 17. Their 0.3 for earnings risk is read as the "
    "standard deviation of log productivity, so the innovation has 0.3 sqrt(1 - 0.6^2) = 0.24."
)

PARAMS: dict[str, Param] = {
    "beta": Param(0.991, bounds=(0.5, 1.05), description="Discount factor before growth"),
    "sigma": Param(1.5, bounds=(0.2, 10.0), description="Curvature of utility"),
    "eta": Param(0.328, bounds=(0.05, 0.95), description="Weight on consumption against leisure"),
    "alpha": Param(0.3, bounds=(0.05, 0.95), description="Capital share"),
    "delta": Param(0.075, bounds=(0.001, 1.0), description="Depreciation"),
    "growth": Param(0.0185, bounds=(0.0, 0.2), description="Growth rate of output per head"),
    "rho": Param(0.6, bounds=(0.0, 0.99), description="Persistence of labour productivity"),
    "sigma_e": Param(0.24, bounds=(0.01, 1.0), description="Innovation sd of productivity"),
    "spending": Param(0.217, bounds=(0.0, 0.9), description="Government purchases / output"),
    "transfers": Param(0.082, bounds=(0.0, 0.9), description="Lump-sum transfers / output"),
    "debt": Param(2.0 / 3.0, bounds=(-5.0, 10.0), description="Public debt / output"),
}
DEFAULTS: dict[str, Any] = {"r": 0.045, "labour": 0.28, "n_a": 250, "n_z": 7, "a_max": 60.0}


def _capital(r: float, o: dict[str, Any]) -> float:
    """Capital / output at which firms pay the interest rate ``r``."""
    return float(o["alpha"] / (r + o["delta"]))


def _tax(r: float, o: dict[str, Any]) -> float:
    """Tax rate that pays for spending, transfers and the interest on debt net of growth."""
    base = 1.0 - o["delta"] * _capital(r, o) + r * o["debt"]
    need = o["spending"] + o["transfers"] + (r - o["growth"]) * o["debt"]
    if not (base > 0.0 and need < base):
        raise ModelSpecificationError(
            f"no income tax below 100% balances the government budget at r={r:.4g}"
        )
    return float(need / base)


def _discount(o: dict[str, Any]) -> float:
    return float(o["beta"] * (1.0 + o["growth"]) ** (o["eta"] * (1.0 - o["sigma"])))


def _options(overrides: dict[str, Any]) -> dict[str, Any]:
    return split_overrides(
        overrides, {**{k: v.value for k, v in PARAMS.items()}, **DEFAULTS}, "model"
    )


def build(**overrides: Any) -> Model:
    """Household problem at the interest rate ``r`` when effective labour per head is ``labour``.

    The parameters ``discount``, ``tax`` and ``net_return`` follow from the others.
    """
    o = _options(overrides)
    m = Model("public_debt")
    m.params(**{k: Param(o[k], p.bounds, p.free, p.description) for k, p in PARAMS.items()})
    m.params(
        r=Param(o["r"], bounds=(0.0, 1.0), description="Interest rate before tax (price)"),
        labour=Param(o["labour"], bounds=(1e-6, 1.0), description="Effective labour per head"),
    )
    derived: dict[str, tuple[Callable[[dict[str, Any]], float], str]] = {
        "discount": (_discount, "Discount factor adjusted for growth"),
        "tax": (lambda v: _tax(float(v["r"]), v), "Income tax rate"),
        "net_return": (
            lambda v: float((1.0 + (1.0 - v["tax"]) * v["r"]) / (1.0 + v["growth"])),
            "Gross return after tax, relative to growth",
        ),
    }
    values = dict(o)
    for name, (rule, description) in derived.items():
        values[name] = rule(values)
        m.params(**{name: Param(values[name], description=description, derived=rule)})
    m.add_state(
        State(
            "assets",
            bounds=(0.0, o["a_max"]),
            grid_type="exp",
            n_points=o["n_a"],
            grid_curvature=4.0,
        )
    )
    shock = AR1Shock("rho", "sigma_e", o["n_z"], log=True, normalize=True, method="tauchen")
    m.add_state(State("productivity", shock=shock))
    m.add_control(Control("consumption"))

    # Leisure is (1 - eta)/eta * c/w while that is below 1; above it the household does not work.
    def leisure(c: Any, w: Any, p: Any) -> Any:
        return np.minimum((1.0 - p.eta) / p.eta * c / w, 1.0)

    def marginal_utility(c: Any, w: Any, p: Any) -> Any:
        e = 1.0 - p.sigma
        return p.eta * c ** (p.eta * e - 1.0) * leisure(c, w, p) ** ((1.0 - p.eta) * e)

    def inverse_marginal_utility(x: Any, w: Any, p: Any) -> Any:
        e, k = 1.0 - p.sigma, (1.0 - p.eta) / p.eta
        working = (x / p.eta * (w / k) ** ((1.0 - p.eta) * e)) ** (-1.0 / p.sigma)
        idle = (x / p.eta) ** (1.0 / (p.eta * e - 1.0))
        return np.where(k * working < w, working, idle)

    m.set_problem(
        "saving",
        asset="assets",
        shock="productivity",
        control="consumption",
        discount="discount",
        utility=lambda c, h, p: crra(c**p.eta * (1.0 - h) ** (1.0 - p.eta), p.sigma),
        marginal_utility=marginal_utility,
        inverse_marginal_utility=inverse_marginal_utility,
        resources=lambda a, z, p: p.net_return * a + p.transfers,
        marginal_return=lambda a, z, p: p.net_return,
        net_wage=lambda z, p: (1.0 - p.tax) * (1.0 - p.alpha) / p.labour * z,
        hours=lambda c, w, p: 1.0 - leisure(c, w, p),
    )
    return m


def _highest_rate(o: dict[str, Any], low: float) -> float:
    """The interest rate at which households would save without bound (at most 1)."""
    from scipy.optimize import brentq

    def patience(r: float) -> float:
        gross = (1.0 + (1.0 - _tax(r, o)) * r) / (1.0 + o["growth"])
        return float(_discount(o) * gross - 1.0)

    if patience(low) >= 0.0:
        raise ValidationError("households are too patient for a positive interest rate")
    for r in np.geomspace(2.0 * low, 1.0, 100):  # stepwise: far above the root taxes may not exist
        if patience(float(r)) >= 0.0:
            return float(brentq(patience, low, float(r)))
    return 1.0


def _find_labour(gap: Callable[[float], float], start: float, step: float) -> float:
    """Root of ``gap``, which rises with labour, searching outwards from ``start``."""
    from scipy.optimize import brentq

    gap = cache(gap)  # repeated solves differ by rounding, which could flip a sign near the root
    low = high = start
    while low > 1e-4 and gap(low) > 0.0:
        high, low, step = low, max(low / step, 1e-4), step**2
    while high < 1.0 and gap(high) < 0.0:
        low, high, step = high, min(high * step, 1.0), step**2
    if gap(low) * gap(high) > 0.0:
        raise ConvergenceError("almost nobody works at a trial interest rate")
    return low if low == high else float(brentq(gap, low, high, xtol=1e-9))


def equilibrium(**overrides: Any) -> EquilibriumSolution:
    """Balanced growth path for a given ratio of public ``debt`` to output.

    The interest rate, labour supply and tax rate clear the asset and labour markets and balance
    the government budget. Only positive interest rates are searched. ``aggregates`` holds them,
    with everything but hours relative to output; compare welfare with :func:`welfare_gain`.
    """
    from scipy.optimize import root

    if {"r", "labour"} & set(overrides):
        raise ValidationError("r and labour are found in equilibrium; do not override them")
    o = _options(overrides)
    kw = {k: v for k, v in o.items() if k not in ("r", "labour")}
    build(**kw).compile()  # reports bad parameters before the search
    policy: dict[str, Any] = {}
    last = {"labour": 0.28, "step": 1.01}  # labour varies little with r: searches start here

    def supply(sol: Any, mu: Any) -> float:
        return float(aggregate(mu, sol.policy["hours"] * sol.grids["productivity"][None, :]))

    def household(r: float, labour: float) -> tuple[float, float]:
        """Mean assets, and effective labour assumed less supplied."""
        sol = solve(build(r=r, labour=labour, **kw).compile(), **policy)
        policy["initial"] = sol.policy["consumption"]
        with warnings.catch_warnings():  # the solver warns if the grid binds in equilibrium
            warnings.simplefilter("ignore", GridWarning)
            mu = stationary_distribution_young(sol)
        return aggregate(mu, sol.grids["assets"][:, None]), labour - supply(sol, mu)

    def wanted(r: float) -> float:
        """End-of-period assets that hold the capital stock and the public debt."""
        return float((1.0 + o["growth"]) * (_capital(r, o) + o["debt"]))

    def at(r: float) -> Any:
        """The household problem at ``r`` with the labour supply it leads to."""
        labour = _find_labour(lambda x: household(r, x)[1], last["labour"], last["step"])
        last["labour"] = labour
        return build(r=r, labour=labour, **kw).compile()

    def excess(r: float, sol: Any, mu: Any) -> tuple[float, dict[str, float]]:
        capital, hours = _capital(r, o), sol.policy["hours"]
        assets = aggregate(mu, sol.grids["assets"][:, None])
        p = sol.model.p
        return assets - wanted(r), {
            "capital": capital,
            "assets": assets / (1.0 + o["growth"]),
            "tax": p.tax,
            "after_tax_r": (1.0 - p.tax) * r,
            "labour": p.labour,
            "hours": aggregate(mu, hours),
            "not_working": aggregate(mu, hours == 0.0),
            "consumption": aggregate(mu, sol.policy["consumption"]),
            "mass_at_top": float(mu[-1].sum()),
        }

    low, top = 1e-4, _highest_rate(o, 1e-4) - 1e-5

    def both(x: Any) -> list[float]:
        r, labour = float(np.clip(x[0], low, top)), float(np.clip(x[1], 1e-4, 1.0))
        assets, gap = household(r, labour)
        return [(assets - wanted(r)) / _capital(r, o), gap]

    # Solving for both at once is fast but can fail; if it does, search the whole range of r.
    guess = root(both, [0.9 * top, 0.28], options={"xtol": 1e-8, "eps": 1e-6, "maxfev": 40})
    r = float(guess.x[0])
    if guess.success and low < r - 1e-6 and r + 1e-6 < top and 1e-4 < guess.x[1] < 1.0:
        last.update(labour=float(guess.x[1]), step=1.0001)
        try:
            return solve_stationary_equilibrium(at, "r", (r - 1e-6, r + 1e-6), excess, tol=1e-10)
        except ConvergenceError:
            last["step"] = 1.01
    return solve_stationary_equilibrium(at, "r", (low, top), excess, tol=1e-10)


def welfare_gain(base: EquilibriumSolution, other: EquilibriumSolution) -> float:
    """Rise in consumption, at every date and state of ``base``, worth as much as ``other``.

    Welfare is that of a household before it knows its wealth and productivity, which it draws from
    each economy's own long-run distribution: the paper's criterion. The cost of getting from one
    economy to the other is ignored. Leisure is held at its ``base`` values.
    """
    from dynecon.experiment.welfare import evaluate_policy_value  # it imports the models

    values = []
    for eq in (base, other):
        if (
            not isinstance(eq, EquilibriumSolution)
            or eq.model is None
            or eq.model.name != "public_debt"
            or eq.distribution is None
        ):
            raise ValidationError("welfare_gain compares two results of public_debt.equilibrium")
        values.append(aggregate(eq.distribution, evaluate_policy_value(eq)))
    p, q = base.model.p, other.model.p  # type: ignore[union-attr]
    fixed = ("beta", "sigma", "eta", "growth", "alpha")
    if any(getattr(p, k) != getattr(q, k) for k in fixed):
        raise ValidationError(f"the two economies must share {', '.join(fixed)}")

    def output(eq: EquilibriumSolution) -> float:  # values are for consumption relative to output
        g = eq.aggregates
        return float(g["labour"] * g["capital"] ** (p.alpha / (1.0 - p.alpha)))

    level = output(other) / output(base)
    if p.sigma == 1.0:
        return float(level * np.exp((1.0 - p.discount) * (values[1] - values[0]) / p.eta) - 1.0)
    return float(level * (values[1] / values[0]) ** (1.0 / (p.eta * (1.0 - p.sigma))) - 1.0)


register("public_debt", build)
