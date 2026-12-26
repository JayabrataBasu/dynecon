"""Business owners who can borrow only against their wealth (Boar and Midrigan 2023).

Economics note:
A few households can run a business. How much capital they use is limited by what they own, so
productive owners with little wealth stay too small. A tax on capital income falls on exactly the
owners who earn most from their wealth; a tax on wealth falls on all owners alike and lets the
productive ones grow. The wealth tax therefore wastes less, but it also takes less from the rich.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import ConvergenceError, ConvergenceWarning, GridWarning, ValidationError
from dynecon.model import Param
from dynecon.models.registry import split_overrides
from dynecon.numerics._dispatch import resolve_backend
from dynecon.numerics.discretization import rouwenhorst
from dynecon.numerics.interpolation import linear_interp_columns
from dynecon.numerics.markov import stationary_distribution
from dynecon.simulation.distribution import TOP_MASS_WARN, gini, lottery_step
from dynecon.utils.validation import check_finite, check_int

__all__ = [
    "CALIBRATION_SOURCE",
    "DEFAULTS",
    "EntrepreneurEconomy",
    "EntrepreneurReform",
    "PARAMS",
    "equilibrium",
    "reform",
]

Array = npt.NDArray[np.float64]

CALIBRATION_SOURCE = "Boar and Midrigan (2023), Table 1 (annual; output per head is 1)."

PARAMS: dict[str, Param] = {
    "beta": Param(0.969, bounds=(0.5, 0.999), description="Discount factor"),
    "effort_curvature": Param(
        2.0, bounds=(0.2, 20.0), description="Inverse Frisch elasticity of hours"
    ),
    "alpha": Param(1.0 / 3.0, bounds=(0.05, 0.9), description="Capital elasticity"),
    "delta": Param(0.06, bounds=(0.0, 0.5), description="Depreciation"),
    "span": Param(0.784, bounds=(0.3, 0.97), description="Returns to scale of a business"),
    "leverage": Param(
        2.303, bounds=(1.0, 100.0), description="Most capital per unit of the owner's wealth"
    ),
    "corporate_sales": Param(
        0.63, bounds=(0.05, 0.95), description="Share of corporations in output"
    ),
    "exit_rate": Param(
        0.04, bounds=(0.001, 0.5), description="Share of corporations that close each year"
    ),
    "entry_curvature": Param(
        1.5, bounds=(0.1, 50.0), description="Rise of the entry cost with the number of entrants"
    ),
    "debt": Param(1.0, bounds=(-5.0, 10.0), description="Public debt"),
    "transfer": Param(0.16, bounds=(0.0, 1.0), description="Transfer to every household"),
    "tax_average": Param(
        0.27, bounds=(0.0, 0.8), description="Income tax: marginal rate at income 1"
    ),
    "tax_slope": Param(
        0.05, bounds=(0.0, 0.5), description="Income tax: how fast the marginal rate rises"
    ),
    "tax_consumption": Param(0.065, bounds=(0.0, 2.0), description="Consumption tax"),
    "tax_corporate": Param(0.36, bounds=(0.0, 0.9), description="Corporate profit tax"),
    "tax_gains": Param(
        0.2,
        bounds=(0.0, 0.9),
        description="Tax on the change in firm values when a reform is announced",
    ),
    "owners": Param(0.117, bounds=(0.01, 0.9), description="Share of households with a business"),
    "rho_labour": Param(
        0.981, bounds=(0.0, 0.999), description="Persistence of labour productivity"
    ),
    "sigma_labour": Param(
        0.198, bounds=(0.0, 2.0), description="Innovation sd of labour productivity"
    ),
    "rho_business": Param(
        0.961, bounds=(0.0, 0.999), description="Persistence of business ability"
    ),
    "sigma_business": Param(
        0.696, bounds=(0.0, 3.0), description="Innovation sd of business ability"
    ),
    "star_enter": Param(
        2.1e-06, bounds=(0.0, 0.1), description="Chance to enter a state of very high productivity"
    ),
    "star_stay": Param(0.985, bounds=(0.0, 0.9999), description="Chance to stay in it"),
    "star_productivity": Param(
        474.0, bounds=(1.0, 5000.0), description="Productivity in it, relative to the mean"
    ),
}
DEFAULTS: dict[str, Any] = {"n_a": 120, "n_labour": 9, "n_business": 9, "a_max": 3e4}


@dataclass(frozen=True)
class _Progressive:
    """After-tax income ``keep i^(1 - slope) / (1 - slope) + transfer`` on all income together."""

    keep: float
    slope: float
    transfer: float


@dataclass(frozen=True)
class _Flat:
    """Shares kept of labour income, capital and business income, and wealth."""

    labour: float
    capital: float
    wealth: float
    transfer: float


@dataclass(frozen=True)
class EntrepreneurEconomy:
    """A stationary equilibrium. Household arrays are ``(wealth, type)``; output per head is 1
    before any reform."""

    r: float
    wage: float
    transfer: float
    output: float
    capital: float
    consumption: float
    labour: float  # effective
    firm_value: float  # of all corporations
    firms: float
    spending: float
    debt: float
    wealth: Array  # grid
    productivity: Array  # of labour, by type
    ability: Array  # of the business, by type; 0 for workers
    is_owner: npt.NDArray[np.bool_]  # by type
    policy: dict[str, Array]
    value: Array
    distribution: Array
    parameters: dict[str, Any]
    gap: float  # largest unmet equilibrium condition, relative to output or capital
    _tax: Any = field(repr=False)
    _guess: dict[str, Any] = field(repr=False)

    def moments(self) -> dict[str, float]:
        """Inequality and borrowing, to compare with data."""
        mu, a = self.distribution, np.broadcast_to(self.wealth[:, None], self.distribution.shape)
        own, income, k = self.is_owner, self.policy["income"], self.policy["capital"]
        total = float((mu * a).sum())
        used = float((mu * k).sum())
        short = k >= self.parameters["leverage"] * a * (1.0 - 1e-9)
        return {
            "wealth_to_income": total / float((mu * income).sum()),
            "owner_wealth_share": float((mu * a)[:, own].sum()) / total,
            "owner_income_share": float((mu * income)[:, own].sum() / (mu * income).sum()),
            "wealth_gini": float(gini(a, mu)),
            "income_gini": float(gini(income, mu)),
            "consumption_gini": float(gini(self.policy["consumption"], mu)),
            "debt_to_capital": float((mu * np.maximum(k - a, 0.0)).sum()) / used,
            "constrained_capital": float((mu * k * short).sum()) / used,
        }


@dataclass(frozen=True)
class EntrepreneurReform:
    """A permanent tax reform; entry ``t`` of each path is year ``t``.

    Gains are consumption equivalents: the rise in consumption at every date without the reform
    that is worth as much as the reform, the transition included.
    """

    r: Array  # rental rate less depreciation
    wage: Array
    transfer: Array
    output: Array
    capital: Array
    consumption: Array
    labour: Array
    firms: Array
    gains: Array  # by wealth and type at the time of the reform
    average_gain: float  # equal weight on everyone
    gain_by_third: tuple[float, float, float]  # poorest to best-off third in lifetime utility
    worker_gain: float
    owner_gain: float
    in_favour: float  # share of households that gain
    windfall: float  # unexpected change in the value of wealth at the announcement
    goods_gap: float  # largest excess supply of goods relative to output: a check, not imposed
    initial: EntrepreneurEconomy
    final: EntrepreneurEconomy


def _options(overrides: dict[str, Any]) -> Any:
    o = split_overrides(overrides, {**{k: q.value for k, q in PARAMS.items()}, **DEFAULTS}, "model")
    for name, q in PARAMS.items():
        assert q.bounds is not None
        o[name], (low, high) = check_finite(o[name], name), q.bounds
        if not low <= o[name] <= high:
            raise ValidationError(f"{name} must lie in [{low:g}, {high:g}]; got {o[name]:g}")
    o["n_a"] = check_int(o["n_a"], "n_a", 20)
    o["n_labour"] = check_int(o["n_labour"], "n_labour", 2)
    o["n_business"] = check_int(o["n_business"], "n_business", 2)
    o["a_max"] = check_finite(o["a_max"], "a_max", positive=True)
    return SimpleNamespace(**o)


def _types(p: Any) -> tuple[Array, Array, Array, Array]:
    """Labour productivity, business ability, transition matrix and shares of all types.

    Workers come first. Being an owner is permanent; a star returns to a random normal state.
    """
    log_e, P_e = rouwenhorst(p.rho_labour, p.sigma_labour, p.n_labour)
    log_z, P_z = rouwenhorst(p.rho_business, p.sigma_business, p.n_business)
    share = stationary_distribution(P_e)
    n = p.n_labour
    e = np.append(np.exp(log_e) / float(share @ np.exp(log_e)), p.star_productivity)
    P = np.zeros((n + 1, n + 1))
    P[:n, :n], P[:n, n] = P_e * (1.0 - p.star_enter), p.star_enter
    P[n, :n], P[n, n] = (1.0 - p.star_stay) * share, p.star_stay
    star = p.star_enter / (p.star_enter + 1.0 - p.star_stay)
    pi = np.append((1.0 - star) * share, star)
    nz = p.n_business
    T = np.zeros(((n + 1) * (1 + nz),) * 2)
    T[: n + 1, : n + 1], T[n + 1 :, n + 1 :] = P, np.kron(P, P_z)
    weights = np.append((1 - p.owners) * pi, p.owners * np.kron(pi, stationary_distribution(P_z)))
    ability = np.append(np.zeros(n + 1), np.tile(np.exp(log_z), n + 1))
    return np.append(e, np.repeat(e, nz)), ability, T, weights


def _business(p: Any, a: Any, z: Any, rent: Any, wage: Any) -> tuple[Array, Array, Array, Array]:
    """Profit, profit from one more unit of wealth, capital and output, hiring optimally."""
    nu = p.span * (1.0 - p.alpha)
    theta = p.alpha * p.span / (1.0 - nu)
    a = np.maximum(a, 0.0)
    scale = (z ** (1.0 - p.span) * (nu / wage) ** nu) ** (1.0 / (1.0 - nu))
    want = ((1.0 - nu) * theta * scale / rent) ** (1.0 / (1.0 - theta))
    k = np.minimum(want, p.leverage * a)
    y = scale * k**theta
    short = (k < want) & (k > 0.0)
    extra = np.where(
        short,
        p.leverage * ((1.0 - nu) * theta * scale * np.where(short, k, 1.0) ** (theta - 1.0) - rent),
        0.0,
    )
    return (1.0 - nu) * y - rent * k, extra, k, y


def _corporation(p: Any, rent: Any, wage: Any) -> tuple[Any, Any, Any]:
    """Profit, capital and output of one corporation: ability 1, no borrowing limit."""
    profit, _, k, y = _business(p, np.inf, np.ones(np.shape(rent)), rent, wage)
    return profit, k, y


def _choices(
    p: Any, tax: Any, a: Any, a_next: Any, pay: Any, r: float, business: Any, start: Any
) -> tuple[Array, Array, Array, Array, Array]:
    """Consumption, hours, income, and what one more unit of wealth yields after tax, given
    saving. Newton's method on consumption (flat taxes) or on income; also returns the solution
    of that search, which is the next starting point."""
    g, price = p.effort_curvature, 1.0 + p.tax_consumption
    base = r * a + business[0]
    if isinstance(tax, _Flat):
        rest = tax.wealth * a + tax.capital * base + tax.transfer - a_next
        q = (tax.labour * pay / price) ** (1.0 / g)
        low = np.maximum(rest / price, 1e-9)
        c = low if start is None else np.maximum(start, low)
        for _ in range(80):
            hours = q * c ** (-1.0 / g)
            f = price * c - tax.labour * pay * hours - rest
            new = c - f / (price + tax.labour * pay * hours / (g * c))
            new = np.where(new <= 0.0, 0.1 * c, new)
            done = np.max(np.abs(new / c - 1.0)) < 1e-11
            c = new
            if done:
                break
        else:
            raise ConvergenceError("no consumption found that satisfies the budget")
        hours = q * c ** (-1.0 / g)
        return c, hours, base + pay * hours, tax.wealth + tax.capital * (r + business[1]), c
    need = a_next - a - tax.transfer
    keep, s = tax.keep, tax.slope
    # Income must at least cover the business and asset income, and the saving.
    low = np.maximum(base, 1e-12)
    pays = (np.maximum(need, 1e-300) * (1.0 - s) / keep) ** (1.0 / (1.0 - s)) * (1.0 + 1e-12)
    low = np.where(need > 0.0, np.maximum(low, pays), low)
    x = low * (1.0 + 1e-9) + 0.3 * pay + 1e-9
    if start is not None:
        x = np.maximum(low * (1.0 + 1e-9) + 1e-12, start)
    for _ in range(120):
        marginal = keep * x ** (-s)
        c = (x * marginal / (1.0 - s) - need) / price
        bad = c <= 0.0
        c = np.where(bad, 1e-300, c)
        hours = (pay * marginal / (price * c)) ** (1.0 / g)
        slope = 1.0 + pay * hours / g * (s / x + marginal / (price * c))
        new = x - (x - base - pay * hours) / slope
        new = np.where(bad, 2.0 * x, np.where(new <= low, 0.5 * (x + low), new))
        done = np.max(np.abs(new / x - 1.0)) < 1e-11
        x = new
        if done:
            break
    else:
        raise ConvergenceError("no income found that satisfies the budget")
    marginal = keep * x ** (-s)
    c = (x * marginal / (1.0 - s) - need) / price
    hours = (pay * marginal / (price * c)) ** (1.0 / g)
    return c, hours, x, 1.0 + marginal * (r + business[1]), x


def _wealth_today(
    p: Any, tax: Any, c_end: Array, a_next: Any, pay: Any, z: Any, r: float, prices: Any, start: Any
) -> tuple[Array, Array]:
    """Wealth today (it may be negative) from which saving ``a_next`` is the right choice.

    ``c_end`` is the inverse of the marginal value of saving: consumption there is ``c_end`` times
    the price of consumption. Bracketed Newton on wealth or on log income, for all states at once.
    """
    g, price = p.effort_curvature, 1.0 + p.tax_consumption
    c, w, ability, saved = (
        np.broadcast_to(v, c_end.shape).ravel() for v in (c_end, pay, z, a_next)
    )
    total = price * c + saved - tax.transfer
    earned = w * (w / (price * c)) ** (1.0 / g)  # labour income if nothing were taxed
    flat = isinstance(tax, _Flat)
    if flat:
        total = total - earned * tax.labour ** (1.0 + 1.0 / g)
        x = 0.97 * saved
    else:
        earned = earned * tax.keep ** (1.0 / g)
        x = np.log(r * saved + np.minimum(earned, 1e6) + 1e-3)
    if start is not None:
        x = start.ravel().copy()
    active = np.arange(x.size)
    low, high = np.full(x.size, -np.inf), np.full(x.size, np.inf)
    for it in range(300):
        now, goal = x[active], total[active]
        if flat:
            profit, extra, _, _ = _business(p, now, ability[active], *prices)
            f = tax.wealth * now + tax.capital * (r * now + profit) - goal
            slope = tax.wealth + tax.capital * (r + extra)
        else:
            s, income = tax.slope, np.exp(now)
            marginal = tax.keep * income ** (-s)
            wealth = goal - income * marginal / (1.0 - s)
            wages = earned[active] * income ** (-s / g)
            profit, extra, _, _ = _business(p, wealth, ability[active], *prices)
            f = income - wages - r * wealth - profit
            slope = income * (1.0 + marginal * (r + extra)) + wages * s / g
        lo = np.where(f <= 0.0, np.maximum(low[active], now), low[active])
        hi = np.where(f >= 0.0, np.minimum(high[active], now), high[active])
        low[active], high[active] = lo, hi
        both = np.isfinite(lo) & np.isfinite(hi)
        middle = 0.5 * (np.where(both, lo, 0.0) + np.where(both, hi, 0.0))
        new = now - f / slope
        new = np.where(both & ((new <= lo) | (new >= hi) | (it % 4 == 3)), middle, new)
        width = np.where(both, hi - np.where(both, lo, 0.0), np.inf)
        done = (np.abs(f) < 1e-11 * (1.0 + np.abs(goal))) | (width < 1e-14 * (1.0 + np.abs(now)))
        x[active] = np.where(done, now, new)
        active = active[~done]
        if active.size == 0:
            break
    else:
        raise ConvergenceError("the household problem has states without a solution")
    if flat:
        return x.reshape(c_end.shape), x.reshape(c_end.shape)
    kept = tax.keep * np.exp(x * (1.0 - tax.slope)) / (1.0 - tax.slope)
    return (total - kept).reshape(c_end.shape), x.reshape(c_end.shape)


def _interp_weights(a: Array, a_next: Array) -> tuple[npt.NDArray[np.intp], Array]:
    i = np.clip(np.searchsorted(a, a_next, side="right") - 1, 0, a.size - 2)
    return i, np.clip((a_next - a[i]) / (a[i + 1] - a[i]), 0.0, 1.0)


class _Households:
    """Grids and types, with the household problem and the distribution on them."""

    def __init__(self, p: Any) -> None:
        self.p = p
        self.e, self.z, self.P, self.shares = _types(p)
        # Fine near zero, then constant relative steps: wealth spans six orders of magnitude.
        self.a = 0.02 * np.expm1(np.linspace(0.0, np.log1p(p.a_max / 0.02), p.n_a))
        self.A = self.a[:, None]
        self.owner = self.z > 0.0
        self.lottery = resolve_backend("distribution_lottery", backend=None)[1]
        self.a_next = np.repeat(0.97 * self.A, self.e.size, axis=1)
        self.wealth_start: Any = None
        self.choice_start: Any = None
        self.mu = np.zeros(self.a_next.shape)
        self.mu[0] = self.shares

    def expected(self, values: Array, weights: Any) -> Array:
        i, w = weights
        v = values @ self.P.T
        out = (1 - w) * np.take_along_axis(v, i, 0) + w * np.take_along_axis(v, i + 1, 0)
        return np.asarray(out, dtype=np.float64)

    def back(self, tax: Any, future: Array, r: float, prices: Any, starts: Any) -> dict[str, Any]:
        """Today's choices given ``future``, the discounted marginal value of saving."""
        p, pay = self.p, prices[1] * self.e
        wealth, x = _wealth_today(
            p, tax, 1.0 / future, self.A, pay, self.z, r, prices, starts and starts[0]
        )
        grid = np.broadcast_to(self.A, wealth.shape)
        a_next = linear_interp_columns(
            grid.T, wealth.T, grid.T, extrapolate="linear", check=False
        ).T
        a_next = np.where(self.A <= wealth[0], self.a[0], np.maximum(a_next, self.a[0]))
        out = self.at(tax, self.A, a_next, r, prices, starts and starts[1])
        out["starts"] = (x, out.pop("start"))
        return out

    def at(
        self, tax: Any, a: Array, a_next: Array, r: float, prices: Any, start: Any
    ) -> dict[str, Any]:
        """Everything a household does with wealth ``a`` and saving ``a_next``."""
        business = _business(self.p, a, self.z, *prices)
        c, hours, income, gross, start = _choices(
            self.p, tax, a, a_next, prices[1] * self.e, r, business, start
        )
        return {
            "wealth": np.broadcast_to(a, c.shape),
            "wealth_next": a_next,
            "consumption": c,
            "hours": hours,
            "income": income,
            "profit": np.broadcast_to(business[0], c.shape),
            "capital": np.broadcast_to(business[2], c.shape),
            "output": np.broadcast_to(business[3], c.shape),
            "future": self.p.beta * (gross / c) @ self.P.T,  # for the period before
            "start": start,
        }

    def solve(self, tax: Any, r: float, prices: Any, tol: float = 1e-7) -> dict[str, Any]:
        """The stationary household problem, starting from the last one solved."""
        now = self.at(tax, self.A, self.a_next, r, prices, None)
        starts: Any = None
        for _ in range(5000):
            new = self.back(tax, now["future"], r, prices, starts)
            starts = new["starts"]
            change = np.max(np.abs(new["wealth_next"] - now["wealth_next"]) / (1.0 + self.A))
            now = new
            if change < tol:
                self.a_next = now["wealth_next"]
                return now
        raise ConvergenceError("the household problem did not converge")

    def spread(self, a_next: Array, tol: float = 1e-9) -> Array:
        """The stationary distribution, starting from the last one found."""
        mu = self.mu
        for _ in range(50_000):
            new = lottery_step(mu, self.a, a_next, self.P, self.lottery)
            change = np.abs(new - mu).sum()
            mu = new
            if change < tol:
                self.mu = mu
                return mu
        raise ConvergenceError("the wealth distribution did not converge")

    def utility(self, now: dict[str, Any]) -> Array:
        g = 1.0 + self.p.effort_curvature
        return np.asarray(np.log(now["consumption"]) - now["hours"] ** g / g, dtype=np.float64)

    def value(self, now: dict[str, Any]) -> Array:
        u, w = self.utility(now), _interp_weights(self.a, now["wealth_next"])
        v, beta = u / (1.0 - self.p.beta), self.p.beta
        while True:  # a contraction
            new = u + beta * self.expected(v, w)
            if np.max(np.abs(new - v)) < 1e-9 * (1.0 + np.max(np.abs(v))):
                return np.asarray(new, dtype=np.float64)
            v = new

    def revenue(self, tax: Any, now: dict[str, Any], r: Any, wage: float) -> Array:
        """Taxes paid by each household, before the transfer."""
        c = self.p.tax_consumption * now["consumption"]
        if isinstance(tax, _Progressive):
            i = now["income"]
            return np.asarray(
                i - tax.keep * i ** (1 - tax.slope) / (1 - tax.slope) + c, dtype=np.float64
            )
        capital = (1.0 - tax.capital) * (r * now["wealth"] + now["profit"])
        labour = (1.0 - tax.labour) * wage * self.e * now["hours"]
        return np.asarray(
            capital + labour + (1.0 - tax.wealth) * now["wealth"] + c, dtype=np.float64
        )

    def totals(self, tax: Any, now: dict[str, Any], mu: Array, r: Any, wage: float) -> Array:
        """Wealth, effective labour, consumption, and businesses' capital and output; taxes."""
        each = (
            now["wealth"],
            now["hours"] * self.e,
            now["consumption"],
            now["capital"],
            now["output"],
            self.revenue(tax, now, r, wage),
        )
        return np.array([np.sum(mu * x) for x in each])


def _solve(
    f: Callable[[Array], Array], x: Array, steps: Any, limits: Any, tol: float, name: str
) -> Array:
    """Newton's method with a finite-difference Jacobian, kept up to date by Broyden's rule."""
    value = f(x)
    J = np.column_stack([(f(x + h) - value) / h.sum() for h in np.diag(steps)])
    for _ in range(40):
        if np.max(np.abs(value)) < tol:
            return x
        try:
            d = -np.linalg.solve(J, value)
        except np.linalg.LinAlgError:
            break
        d *= min(1.0, float(np.min(np.array(limits) / np.maximum(np.abs(d), 1e-14))))
        new = f(x + d)
        if not np.all(np.isfinite(new)):
            break
        J += np.outer(new - value - J @ d, d) / (d @ d)
        x, value = x + d, new
    raise ConvergenceError(f"no {name} found (largest gap {np.max(np.abs(value)):.2g})")


def _check_rate(r: float) -> None:
    if not 0.0 < r < 1.0:
        raise ConvergenceError(f"the search reached an interest rate of {r:.2%}")


def _economy(
    hh: _Households, tax: Any, now: dict[str, Any], mu: Array, scale: float, **found: Any
) -> EntrepreneurEconomy:
    if mu[-1].sum() > TOP_MASS_WARN:
        warnings.warn(
            f"{mu[-1].sum():.1%} of households are at the top of the wealth grid: raise a_max",
            GridWarning,
            stacklevel=4,
        )
    keys = ("wealth_next", "consumption", "hours", "income", "profit", "capital", "output")
    return EntrepreneurEconomy(
        transfer=tax.transfer,
        debt=hh.p.debt,
        wealth=hh.a,
        productivity=hh.e,
        ability=hh.z,
        is_owner=hh.owner,
        policy={k: np.array(now[k]) for k in keys},
        value=hh.value(now),
        distribution=mu,
        parameters=dict(vars(hh.p)),
        _tax=tax,
        _guess={"scale": scale},
        **found,
    )


def equilibrium(*, tol: float = 1e-6, **overrides: Any) -> EntrepreneurEconomy:
    """Stationary equilibrium under a progressive income tax, calibrated to output of 1 per head.

    The number of corporations gives them the share ``corporate_sales`` of output, and the general
    level of business ability gives output of 1; the level of the entry cost and government
    spending follow. ``overrides`` change any entry of ``PARAMS`` or ``DEFAULTS``. Takes about half
    a minute.
    """
    p = _options(overrides)
    tol = check_finite(tol, "tol", positive=True)
    hh = _Households(p)
    ability = hh.z
    tax = _Progressive(1.0 - p.tax_average, p.tax_slope, p.transfer)
    wage_bill = p.span * (1.0 - p.alpha)
    last: dict[str, Any] = {}

    def gaps(x: Array) -> Array:
        r, wage = float(x[0]), float(np.exp(x[1]))
        _check_rate(r)
        prices = (r + p.delta, wage)
        hh.z = ability * np.exp(x[2])
        now = hh.solve(tax, r, prices)
        mu = hh.spread(now["wealth_next"])
        wealth, labour, cons, k_own, y_own, revenue = hh.totals(tax, now, mu, r, wage)
        profit, k, y = _corporation(p, *prices)
        firms = p.corporate_sales / y
        worth = float((1.0 - p.tax_corporate) * firms * profit / (r + p.exit_rate))
        capital, output = float(k_own + firms * k), float(y_own + p.corporate_sales)
        last.update(
            r=r,
            wage=wage,
            output=output,
            capital=capital,
            consumption=float(cons),
            labour=float(labour),
            firm_value=worth,
            firms=float(firms),
            spending=float(revenue + p.tax_corporate * firms * profit - p.transfer - r * p.debt),
        )
        last["now"], last["mu"] = now, mu
        gap = np.array([(wealth - capital - p.debt - worth) / 7, labour * wage - wage_bill * output,
                        output - 1.0])  # fmt: skip
        last["gap"] = float(np.max(np.abs(gap)))
        return gap

    x = _solve(
        gaps,
        np.array([0.0275, np.log(0.566), np.log(0.0807)]),
        (1e-3, 0.01, 0.03),
        (0.004, 0.2, 0.5),
        tol,
        "equilibrium",
    )
    now, mu = last.pop("now"), last.pop("mu")
    return _economy(hh, tax, now, mu, float(np.exp(x[2])), **last)


def reform(
    initial: EntrepreneurEconomy,
    *,
    tax_labour: float,
    tax_capital: float,
    tax_wealth: float = 0.0,
    n_periods: int = 200,
    tol: float = 1e-5,
    max_iter: int = 60,
) -> EntrepreneurReform:
    """Replace the income tax by flat taxes on labour income, capital and business income, and
    wealth, for good and by surprise, starting from :func:`equilibrium`.

    Public debt and government spending stay as they were; the transfer to every household balances
    the budget each year. The economy is in its new steady state after ``n_periods``
    (:class:`ConvergenceWarning` if goods supply and demand then differ by more than 1% of
    output). Takes one to two minutes.
    """
    if not isinstance(initial, EntrepreneurEconomy) or not isinstance(initial._tax, _Progressive):
        raise ValidationError("initial must be the result of entrepreneurs.equilibrium")
    rates = {"tax_labour": tax_labour, "tax_capital": tax_capital, "tax_wealth": tax_wealth}
    for name, rate in rates.items():
        if not -0.5 <= check_finite(rate, name) <= 0.95:
            raise ValidationError(f"{name} must lie in [-0.5, 0.95]; got {rate:g}")
    n_t, max_iter = check_int(n_periods, "n_periods", 2), check_int(max_iter, "max_iter", 1)
    tol = check_finite(tol, "tol", positive=True)
    return _Reform(initial, 1.0 - tax_labour, 1.0 - tax_capital, 1.0 - tax_wealth, n_t).run(
        tol, max_iter
    )


class _Reform:
    """The new steady state, and the path of prices and transfers that leads to it."""

    def __init__(
        self, initial: EntrepreneurEconomy, labour: float, capital: float, wealth: float, n_t: int
    ) -> None:
        self.old, self.n_t, self.keep = initial, n_t, (labour, capital, wealth)
        self.p = p = _options(initial.parameters)
        self.hh = hh = _Households(p)
        hh.z = initial.ability
        hh.mu, hh.a_next = initial.distribution, initial.policy["wealth_next"]
        # Entry pays its cost, level * entrants^entry_curvature, in the initial equilibrium.
        price = initial.firm_value * (1.0 - p.exit_rate) / initial.firms
        entrants = p.exit_rate / (1.0 - p.exit_rate) * initial.firms
        self.level = price / entrants**p.entry_curvature
        self.end = self._steady_state()

    def tax(self, transfer: float) -> _Flat:
        return _Flat(*self.keep, transfer)

    def _steady_state(self) -> EntrepreneurEconomy:
        p, hh, old = self.p, self.hh, self.old
        wage_bill = p.span * (1.0 - p.alpha)
        last: dict[str, Any] = {}

        def gaps(x: Array) -> Array:
            r, wage, tax = float(x[0]), float(np.exp(x[1])), self.tax(float(x[2]))
            _check_rate(r)
            prices = (r + p.delta, wage)
            profit, k, y = _corporation(p, *prices)
            worth = float((1.0 - p.exit_rate) * (1.0 - p.tax_corporate) * profit)
            worth /= r + p.exit_rate
            entrants = (worth / self.level) ** (1.0 / p.entry_curvature)
            firms = float((1.0 - p.exit_rate) / p.exit_rate * entrants)
            now = hh.solve(tax, r, prices)
            mu = hh.spread(now["wealth_next"])
            wealth, labour, cons, k_own, y_own, revenue = hh.totals(tax, now, mu, r, wage)
            capital, output = float(k_own + firms * k), float(y_own + firms * y)
            value = worth * firms / (1.0 - p.exit_rate)
            left = revenue + p.tax_corporate * firms * profit - r * p.debt - old.spending
            last.update(
                r=r,
                wage=wage,
                output=output,
                capital=capital,
                consumption=float(cons),
                labour=float(labour),
                firm_value=value,
                firms=firms,
                spending=float(old.spending),
            )
            last["now"], last["mu"], last["tax"] = now, mu, tax
            gap = np.array([(wealth - capital - p.debt - value) / 7,
                            wage * labour - wage_bill * output, left - tax.transfer])  # fmt: skip
            last["gap"] = float(np.max(np.abs(gap)))
            return gap

        # First guess of the transfer: the new taxes on the old choices.
        now = {**old.policy, "wealth": np.broadcast_to(hh.A, old.distribution.shape)}
        paid = float(np.sum(old.distribution * hh.revenue(self.tax(0.0), now, old.r, old.wage)))
        profit = _corporation(p, old.r + p.delta, old.wage)[0]
        guess = paid + p.tax_corporate * old.firms * profit - old.r * p.debt - old.spending
        _solve(
            gaps,
            np.array([old.r, np.log(old.wage), max(0.8 * guess, 0.3 * old.transfer)]),
            (1e-3, 0.01, 0.01),
            (0.006, 0.1, 0.05),
            1e-6,
            "steady state after the reform",
        )
        now, mu, tax = last.pop("now"), last.pop("mu"), last.pop("tax")
        self.now, self.starts = now, now["starts"]
        return _economy(hh, tax, now, mu, 1.0, **last)

    def firms(self, rent: Array, wage: Array) -> dict[str, Any]:
        """Corporations along the path: their number and price follow from prices alone."""
        p, old, end = self.p, self.old, self.end
        profit, k, y = _corporation(p, rent, wage)
        stay, net = 1.0 - p.exit_rate, 1.0 - p.tax_corporate
        price = np.empty(self.n_t)
        ahead = end.firm_value * stay / end.firms, end.r
        pay = net * float(_corporation(p, end.r + p.delta, end.wage)[0])
        for t in range(self.n_t - 1, -1, -1):
            price[t] = stay / (1.0 + ahead[1]) * (ahead[0] + pay)
            ahead, pay = (price[t], rent[t] - p.delta), net * profit[t]
        entrants = (price / self.level) ** (1.0 / p.entry_curvature)
        number = np.empty(self.n_t)
        number[0] = old.firms
        for t in range(1, self.n_t):
            number[t] = stay * (number[t - 1] + entrants[t - 1])
        shares = np.append(old.firm_value, price[:-1] * (number[:-1] + entrants[:-1]))
        # What owners of capital and shares earn in year 0 beyond the return they expected.
        surprise = (rent[0] - p.delta - old.r) * old.capital
        surprise += number[0] * (net * profit[0] + price[0]) - (1.0 + old.r) * old.firm_value
        return {
            "number": number,
            "shares": shares,
            "capital": number * k,
            "output": number * y,
            "taxes": p.tax_corporate * number * profit,
            "entry_cost": price * entrants,
            "surprise": float(surprise),
        }

    def gaps(self, totals: Array, x: Array) -> tuple[Array, dict[str, Any]]:
        """Capital, labour and budget conditions in each year. They are linear in ``totals``."""
        p, old = self.p, self.old
        rent, wage, transfer = x.reshape(3, self.n_t)
        f = self.firms(rent, wage)
        capital = totals[0] - p.debt - f["shares"]
        capital[0] = old.capital
        output = totals[4] + f["output"]
        r = rent - p.delta
        r[0] = old.r  # interest on debt was agreed the year before
        revenue = totals[5] + f["taxes"]
        revenue[0] += p.tax_gains * f["surprise"]
        gap = np.concatenate(
            [
                (totals[3] + f["capital"] - capital) / old.capital,
                totals[1] - p.span * (1.0 - p.alpha) * output / wage,
                revenue - transfer - r * p.debt - old.spending,
            ]
        )
        return gap, {**f, "K": capital, "Y": output, "r": rent - p.delta}

    def path(self, x: Array) -> tuple[Array, Array, float]:
        """Household totals by year, lifetime utility at the reform, and mass at the top."""
        hh, p, old = self.hh, self.p, self.old
        rent, wage, transfer = x.reshape(3, self.n_t)
        held = float(np.sum(old.distribution * hh.A))
        windfall = (1.0 - p.tax_gains) * self.firms(rent, wage)["surprise"] / held
        future, starts, value = self.now["future"], self.starts, self.end.value
        years: list[Any] = [None] * self.n_t
        for t in range(self.n_t - 1, -1, -1):
            prices, tax = (rent[t], wage[t]), self.tax(transfer[t])
            r = rent[t] - p.delta if t else old.r
            now = hh.back(tax, future, r, prices, starts)
            if t == 0:  # wealth is revalued before anyone chooses; interest is on the old amount
                a = hh.A * (1.0 + windfall)
                saved = np.column_stack([np.interp(a[:, 0], hh.a, s) for s in now["wealth_next"].T])
                r = r / (1.0 + windfall)
                now = hh.at(tax, a, saved, r, prices, None)
            else:
                starts = now["starts"]
            years[t] = (now["wealth_next"], hh.totals, tax, now, r)
            value = hh.utility(now) + p.beta * hh.expected(
                value, _interp_weights(hh.a, now["wealth_next"])
            )
            future = now["future"]
        totals, mu, top = np.empty((6, self.n_t)), old.distribution, 0.0
        for t, (a_next, _, tax, now, r) in enumerate(years):
            totals[:, t] = hh.totals(tax, now, mu, r, wage[t])
            mu = lottery_step(mu, hh.a, a_next, hh.P, hh.lottery)
            top = max(top, float(mu[-1].sum()))
        return totals, value, top

    def responses(self) -> Array:
        """Response of each total in year t to each price in year s, at the final steady state.

        The sequence-space method of Auclert, Bardoczy, Rognlie and Straub (2021): one backward
        pass per price gives the responses to news at every horizon.
        """
        hh, n_t, end = self.hh, self.n_t, self.end
        p, mu, base = self.p, end.distribution, (end.r + self.p.delta, end.wage, end.transfer)
        w = _interp_weights(hh.a, self.now["wealth_next"])

        def news(d: Array) -> tuple[Array, Array]:
            totals, after = np.empty((n_t, 6)), np.empty((n_t, mu.size))
            future, starts = self.now["future"], self.starts
            for s in range(n_t):
                rent, wage, transfer = base + (d if s == 0 else 0.0 * d)
                tax = self.tax(float(transfer))
                now = hh.back(tax, future, rent - p.delta, (rent, wage), starts)
                totals[s] = hh.totals(tax, now, mu, rent - p.delta, wage)
                after[s] = lottery_step(mu, hh.a, now["wealth_next"], hh.P, hh.lottery).ravel()
                future, starts = now["future"], now["starts"]
            return totals, after

        still = news(np.zeros(3))
        tax, now = self.tax(end.transfer), self.now
        each = [now["wealth"], now["hours"] * hh.e, now["consumption"], now["capital"],
                now["output"], hh.revenue(tax, now, end.r, end.wage)]  # fmt: skip
        ahead = np.empty((n_t, 6, mu.size))
        for t in range(n_t):
            ahead[t] = [u.ravel() for u in each]
            each = [hh.expected(np.asarray(u), w) for u in each]
        out, size = np.empty((6, 3, n_t, n_t)), 1e-4
        for i in range(3):
            totals, after = news(size * np.eye(3)[i])
            totals, after = (totals - still[0]) / size, (after - still[1]) / size
            for k in range(6):
                J = np.vstack([totals[:, k], ahead[:-1, k] @ after.T])
                for t in range(1, n_t):
                    J[t, 1:] += J[t - 1, :-1]
                out[k, i] = J
        return out

    def run(self, tol: float, max_iter: int) -> EntrepreneurReform:
        n_t, end, old, p, hh = self.n_t, self.end, self.old, self.p, self.hh
        rest = np.repeat([end.r + p.delta, end.wage, end.transfer], n_t)
        flat = hh.totals(self.tax(end.transfer), self.now, end.distribution, end.r, end.wage)
        level = np.repeat(flat[:, None], n_t, axis=1)
        at_rest = self.gaps(level, rest)[0]
        J = np.column_stack(
            [(self.gaps(level, rest + h)[0] - at_rest) / 1e-6 for h in 1e-6 * np.eye(3 * n_t)]
        )
        response = self.responses()
        for k in range(6):
            bump = level.copy()
            bump[k] += 1.0
            weight = self.gaps(bump, rest)[0] - at_rest
            J += weight[:, None] * np.tile(np.concatenate(list(response[k]), axis=1), (3, 1))
        try:
            inverse = np.linalg.inv(J)
        except np.linalg.LinAlgError as err:
            raise ConvergenceError("the transition has no unique solution") from err
        updates: list[tuple[Array, Array]] = []

        def solve(v: Array) -> Array:
            d = inverse @ v
            for u, s in updates:
                d = d + u * (s @ d)
            return np.asarray(d, dtype=np.float64)

        x = rest.copy()
        x[n_t : 2 * n_t] += (old.wage - end.wage) * 0.93 ** np.arange(n_t)
        totals, value, top = self.path(x)
        gap, info = self.gaps(totals, x)
        for _ in range(max_iter):
            if np.max(np.abs(gap)) < tol:
                break
            d = -solve(gap)
            d *= min(1.0, 0.02 / np.max(np.abs(d[:n_t])), 0.1 / np.max(np.abs(d[n_t:])))
            totals, value, top = self.path(x + d)
            new, info = self.gaps(totals, x + d)
            change = solve(new - gap)
            updates.append(((d - change) / (d @ change), d))  # Broyden's "good" update
            x, gap = x + d, new
        if not np.max(np.abs(gap)) < tol:
            raise ConvergenceError(
                f"no transition path found (largest gap {np.max(np.abs(gap)):.2g})"
            )
        return self._result(x, totals, value, top, info)

    def _result(
        self, x: Array, totals: Array, value: Array, top: float, info: dict[str, Any]
    ) -> EntrepreneurReform:
        n_t, old, end, p = self.n_t, self.old, self.end, self.p
        if top > TOP_MASS_WARN:
            warnings.warn(
                f"{top:.1%} of households reach the top of the wealth grid: raise a_max",
                GridWarning,
                stacklevel=4,
            )
        capital = np.append(info["K"], end.capital)
        invested = capital[1:] - (1.0 - p.delta) * capital[:-1] + info["entry_cost"]
        excess = float(np.max(np.abs(1.0 - (totals[2] + invested + old.spending) / info["Y"])))
        if excess > 0.01:
            warnings.warn(
                f"goods supply and demand differ by up to {excess:.1%} of output: raise n_periods",
                ConvergenceWarning,
                stacklevel=4,
            )
        mu = old.distribution
        better = value - old.value

        def gain(who: Any) -> float:
            weight = mu * who
            total = float(np.sum(weight))
            mean = float(np.sum(weight * better)) / total if total > 0.0 else 0.0
            return float(np.expm1((1.0 - p.beta) * mean))

        order = np.argsort(old.value, axis=None)
        mass = mu.ravel()[order]
        rank = np.empty(mass.size)
        rank[order] = np.cumsum(mass) - 0.5 * mass
        third = np.minimum(np.floor(3.0 * rank.reshape(mu.shape)), 2.0)
        held = float(np.sum(mu * self.hh.A))
        _, wage, transfer = x.reshape(3, n_t)
        return EntrepreneurReform(
            r=info["r"],
            wage=wage.copy(),
            transfer=transfer.copy(),
            output=info["Y"],
            capital=info["K"],
            consumption=totals[2],
            labour=totals[1],
            firms=info["number"],
            gains=np.expm1((1.0 - p.beta) * better),
            average_gain=gain(1.0),
            gain_by_third=(gain(third == 0), gain(third == 1), gain(third == 2)),
            worker_gain=gain(~old.is_owner),
            owner_gain=gain(old.is_owner),
            in_favour=float(np.sum(mu * (better > 0.0))),
            windfall=info["surprise"] / held,
            goods_gap=excess,
            initial=old,
            final=end,
        )
