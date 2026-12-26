"""Changing the tax on capital income when wealth is unequal (Domeij and Heathcote 2004).

Economics note:
Cutting the capital tax raises saving and, in the end, wages. But labour must be taxed more from
the first day, while capital builds up over decades. Households with little wealth pay at once and
gain late, so most lose, although long-run comparisons show a gain. The path between the two
steady states therefore decides the answer.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import ConvergenceError, ConvergenceWarning, GridWarning, ValidationError
from dynecon.model import Control, MarkovShock, Model, Param, State
from dynecon.models._household_path import household_path
from dynecon.models.aiyagari import capital_demand, wage
from dynecon.models.registry import register, split_overrides
from dynecon.models.utility import crra, crra_marginal, crra_marginal_inverse
from dynecon.numerics.fixedpoint import fixed_point
from dynecon.numerics.markov import stationary_distribution
from dynecon.simulation.distribution import TOP_MASS_WARN, aggregate, build_transition_matrix
from dynecon.solvers.equilibrium import EquilibriumSolution, solve_stationary_equilibrium
from dynecon.utils.validation import check_finite, check_int

__all__ = [
    "CALIBRATION_SOURCE",
    "DEFAULTS",
    "PARAMS",
    "TaxReform",
    "build",
    "equilibrium",
    "reform",
]

Array = npt.NDArray[np.float64]

CALIBRATION_SOURCE = "Domeij and Heathcote (2004), Table 1, benchmark economy (annual)."

PARAMS: dict[str, Param] = {
    "beta": Param(0.965, bounds=(0.5, 0.9999), description="Discount factor"),
    "sigma": Param(1.0, bounds=(0.2, 10.0), description="CRRA coefficient"),
    "alpha": Param(0.36, bounds=(0.05, 0.95), description="Capital share"),
    "delta": Param(0.06, bounds=(0.0, 1.0), description="Depreciation"),
    "tax_capital": Param(0.397, bounds=(-0.5, 0.95), description="Tax rate on asset income"),
    "tax_labour": Param(0.269, bounds=(-0.5, 0.95), description="Tax rate on labour income"),
    "tax_consumption": Param(0.0, bounds=(-0.5, 5.0), description="Tax rate on consumption"),
    "frisch": Param(0.0, bounds=(0.0, 5.0), description="Wage elasticity of hours (0: fixed)"),
}
# Labour productivity: few households are very productive, and briefly, which makes wealth unequal.
DEFAULTS: dict[str, Any] = {
    "r": 0.047,
    "productivity": (0.167, 0.839, 5.087),
    "transition": ((0.9, 0.1, 0.0), (0.005, 0.99, 0.005), (0.0, 0.1, 0.9)),
    "n_a": 200,
    "a_max": 200.0,
}


def _options(overrides: dict[str, Any]) -> dict[str, Any]:
    return split_overrides(
        overrides, {**{k: v.value for k, v in PARAMS.items()}, **DEFAULTS}, "model"
    )


def _real_wage(w: Any, p: Any) -> Any:
    """What an hour of work at productivity 1 buys, after both taxes."""
    return (1.0 - p.tax_labour) * w / (1.0 + p.tax_consumption)


def _income(w: Any, z: Any, p: Any) -> Any:
    """Labour income after tax, less what the household must be paid for the effort."""
    pay = (_real_wage(w, p) * z) ** (1.0 + p.frisch) / (1.0 + p.frisch)
    return (1.0 + p.tax_consumption) * pay


def _effort(w: Any, labour: Any, p: Any) -> Any:
    """Mean cost of effort in units of consumption."""
    return p.frisch / (1.0 + p.frisch) * _real_wage(w, p) * labour


def build(**overrides: Any) -> Model:
    """Household problem at the interest rate ``r`` before tax, with the three taxes.

    ``productivity`` and ``transition`` define the Markov chain of labour productivity, which is
    rescaled to a mean of 1. With ``frisch > 0`` households choose hours and utility is CRRA in
    consumption less ``h^(1+1/frisch) / (1+1/frisch)`` (Greenwood, Hercowitz and Huffman 1988), so
    hours depend on the wage alone. The control is then spending, tax included, net of that cost.
    """
    o = _options(overrides)
    m = Model("capital_tax")
    m.params(**{k: Param(o[k], p.bounds, p.free, p.description) for k, p in PARAMS.items()})
    m.params(r=Param(o["r"], bounds=(-o["delta"], 1.0), description="Interest rate (price)"))
    P = np.asarray(o["transition"], dtype=np.float64)
    z = np.asarray(o["productivity"], dtype=np.float64)
    weights = stationary_distribution(P)
    if z.shape != weights.shape or not np.all(z > 0.0):
        raise ValidationError("productivity must be positive, with one value per row of transition")
    m.add_state(
        State(
            "assets",
            bounds=(0.0, o["a_max"]),
            grid_type="exp",
            n_points=o["n_a"],
            grid_curvature=5.0,
        )
    )
    m.add_state(State("productivity", shock=MarkovShock(z / float(weights @ z), P)))
    m.add_control(Control("consumption"))
    m.set_problem(
        "saving",
        asset="assets",
        shock="productivity",
        control="consumption",
        discount="beta",
        utility=lambda c, p: crra(c / (1.0 + p.tax_consumption), p.sigma),
        marginal_utility=lambda c, p: crra_marginal(c, p.sigma),  # up to a constant factor
        inverse_marginal_utility=lambda x, p: crra_marginal_inverse(x, p.sigma),
        resources=lambda a, z, p: (
            (1.0 + (1.0 - p.tax_capital) * p.r) * a + _income(wage(p.r, p.alpha, p.delta), z, p)
        ),
        marginal_return=lambda a, z, p: 1.0 + (1.0 - p.tax_capital) * p.r,
    )
    return m


def _skill(model: Any) -> float:
    """Labour supply per head at a real wage of 1: ``E[z^(1 + frisch)]``."""
    shock = model.shock_process("productivity")
    return float(stationary_distribution(shock.P) @ shock.values ** (1.0 + model.p.frisch))


def _revenue(r: Any, k: Any, w: Any, labour: Any, c: Any, p: Any) -> Any:
    return p.tax_capital * r * k + p.tax_labour * w * labour + p.tax_consumption * c


def _steady_state(
    o: dict[str, Any], debt_ratio: float | None, spending: float | None
) -> EquilibriumSolution:
    """Stationary equilibrium given debt / output, or given spending (debt balances the budget)."""
    kw = {k: v for k, v in o.items() if k != "r"}
    keep = 1.0 - o["tax_capital"]

    def excess(r: float, sol: Any, mu: Any) -> tuple[float, dict[str, float]]:
        p, w = sol.model.p, float(wage(r, o["alpha"], o["delta"]))
        labour = float(_real_wage(w, p) ** p.frisch * _skill(sol.model))
        ratio = float(capital_demand(r, o["alpha"], o["delta"]))
        capital, output = ratio * labour, ratio ** o["alpha"] * labour
        spent = aggregate(mu, sol.policy["consumption"]) / (1.0 + p.tax_consumption)
        consumption = float(spent + _effort(w, labour, p))
        revenue = _revenue(r, capital, w, labour, consumption, p)
        if spending is None:
            assert debt_ratio is not None
            debt = debt_ratio * output
        else:
            debt = (revenue - spending) / (keep * r)
        assets = aggregate(mu, sol.grids["assets"][:, None])
        return assets - capital - debt, {
            "capital": capital,
            "debt": float(debt),
            "output": output,
            "wage": w,
            "labour": labour,
            "consumption": consumption,
            "spending": float(revenue - keep * r * debt),
            "after_tax_r": keep * r,
            "mass_at_top": float(mu[-1].sum()),
        }

    top = (1.0 / o["beta"] - 1.0) / keep
    return solve_stationary_equilibrium(
        lambda r: build(r=r, **kw).compile(),
        "r",
        (1e-3 * top, top * (1.0 - 1e-3)),
        excess,
        tol=1e-11,
    )


def equilibrium(*, debt: float = 0.67, **overrides: Any) -> EquilibriumSolution:
    """Stationary equilibrium with public ``debt`` (relative to output) and the two tax rates.

    Government spending is whatever balances the budget. ``aggregates`` holds it with capital, debt,
    output, consumption, effective labour and the wage per head. Only positive interest rates are
    searched.
    """
    if "r" in overrides:
        raise ValidationError("r is the equilibrium price; do not override it")
    return _steady_state(_options(overrides), check_finite(debt, "debt"), None)


@dataclass(frozen=True)
class TaxReform:
    """A permanent change of the capital tax; entry ``t`` of each path is period ``t``.

    Gains are consumption equivalents: the rise in consumption at every date without the reform
    that is worth as much as the reform, the transition included.
    """

    tax_labour: float  # the constant new rates
    tax_consumption: float
    capital: Array  # held entering each period
    debt: Array
    r: Array  # before tax
    wage: Array
    consumption: Array
    output: Array
    labour: Array  # effective
    gains: Array  # by wealth and productivity at the time of the reform
    average_gain: float  # equal weight on everyone
    aggregate_gain: float  # if everyone kept their share of total consumption
    in_favour: float  # share of households that gain
    initial: EquilibriumSolution
    final: EquilibriumSolution
    converged: bool

    @property
    def distributional_gain(self) -> float:
        """The rest of the average gain: who gets the consumption, and when."""
        return (1.0 + self.average_gain) / (1.0 + self.aggregate_gain) - 1.0


def reform(
    initial: EquilibriumSolution,
    tax_capital: float,
    *,
    instrument: str = "tax_labour",
    n_periods: int = 250,
    damping: float = 0.05,
    tol: float = 1e-7,
    max_iter: int = 500,
) -> TaxReform:
    """Move the capital tax to ``tax_capital`` for good, starting from :func:`equilibrium`.

    The reform is a surprise in period 0. Spending stays at its initial level; ``instrument``
    (``"tax_labour"`` or ``"tax_consumption"``) jumps to the constant rate at which public debt
    settles down, and debt adjusts in between. The economy
    is in its new steady state after ``n_periods`` (:class:`ConvergenceWarning` if capital is
    still more than 0.1% away). Lower ``damping`` if the capital path diverges.
    """
    if (
        not isinstance(initial, EquilibriumSolution)
        or initial.model is None
        or initial.model.name != "capital_tax"
        or initial.distribution is None
    ):
        raise ValidationError("initial must be the result of capital_tax.equilibrium")
    tax_capital = check_finite(tax_capital, "tax_capital")
    n_t = check_int(n_periods, "n_periods", 2)
    damping, tol = check_finite(damping, "damping"), check_finite(tol, "tol", positive=True)
    if not 0.0 < damping <= 1.0:
        raise ValidationError("damping must lie in (0, 1]")
    if instrument not in ("tax_labour", "tax_consumption"):
        raise ValidationError("instrument must be 'tax_labour' or 'tax_consumption'")
    p, g, mu_0 = initial.model.p, initial.aggregates, initial.distribution
    shock, a = initial.model.shock_process("productivity"), initial.model.grids["assets"]
    base = {k: getattr(p, k) for k in PARAMS} | {
        "tax_capital": tax_capital,
        "productivity": tuple(shock.values),
        "transition": shock.P,
        "n_a": a.shape[0],
        "a_max": float(a[-1]),
    }
    keep, z = 1.0 - tax_capital, shock.values
    build(**base).compile()  # reports a bad tax rate before the search
    shape: list[Array] = []  # the last capital path, relative to its end: the next starting point

    skill = _skill(initial.model)

    def path(rate: float) -> dict[str, Any]:
        """The transition for one new tax rate, with debt working back from its final level."""
        end = _steady_state(_options({**base, instrument: rate}), None, g["spending"])
        k_end = end.aggregates["capital"]
        assert end.model is not None
        q: Any = end.model.p  # the parameters after the reform

        def paths(k: Array) -> dict[str, Any]:
            # The wage that equates labour demand to supply, (real wage)^frisch * skill.
            scale = _real_wage(1.0, q) ** q.frisch * skill
            w = ((1.0 - q.alpha) * (k / scale) ** q.alpha) ** (1.0 / (1.0 + q.alpha * q.frisch))
            labour = scale * w**q.frisch
            r = q.alpha * (k / labour) ** (q.alpha - 1.0) - q.delta
            policy, held, spent, top = household_path(
                end, 1.0 + keep * r, _income(w[:, None], z, q), 1.0 + keep * end.price, mu_0
            )
            cons = spent / (1.0 + q.tax_consumption) + _effort(w, labour, q)
            surplus = _revenue(r, k, w, labour, cons, q) - g["spending"]
            debt = np.empty(n_t + 1)
            debt[-1] = end.aggregates["debt"]
            for t in range(n_t - 1, -1, -1):
                debt[t] = (debt[t + 1] + surplus[t]) / (1.0 + keep * r[t])
            return {
                "r": r,
                "w": w,
                "labour": labour,
                "debt": debt,
                "policy": policy,
                "c": cons,
                "top": top,
                "next": held - debt[1:],
            }

        def update(x: Array) -> Array:
            return np.concatenate([x[:1], paths(x * k_end)["next"][:-1] / k_end])

        guess = 1.0 + (g["capital"] / k_end - 1.0) * 0.93 ** np.arange(n_t)
        start = np.array(shape[-1] if shape else guess, dtype=np.float64)
        start[0] = g["capital"] / k_end
        res = fixed_point(
            lambda x: x + damping * (update(x) - x),
            start,
            tol=tol * damping,
            max_iter=max_iter,
            anderson=5,
            lower=0.05,
            name="capital tax reform",
        )
        shape.append(res.x)
        k = res.x * k_end
        return {**paths(k), "k": k, "end": end, "converged": res.converged}

    def missing(rate: float) -> tuple[float, dict[str, Any]]:
        out = path(rate)
        return float(out["debt"][0] - g["debt"]) / g["output"], out

    # Secant steps on the new rate: the debt it can carry must be the debt there is.
    taxed = g["wage"] * g["labour"] if instrument == "tax_labour" else g["consumption"]
    lost = (p.tax_capital - tax_capital) * initial.price * g["capital"] / taxed
    x0 = getattr(p, instrument) + 0.8 * lost
    x1 = x0 + 0.002
    (m0, _), (m1, out) = missing(x0), missing(x1)
    for _ in range(12):
        if abs(m1) <= 1e-6 or m1 == m0:
            break
        x0, x1, m0 = x1, x1 - m1 * (x1 - x0) / (m1 - m0), m1
        m1, out = missing(x1)
    if not abs(m1) <= 1e-6:
        raise ConvergenceError(f"no {instrument} found that stabilises public debt (gap {m1:.2g})")
    return _result(initial, out)


class _Baseline:
    """Life without the reform, and what a rise in consumption would be worth there."""

    def __init__(self, initial: EquilibriumSolution) -> None:
        from dynecon.experiment.welfare import evaluate_policy_value  # it imports the models

        model, mu = initial.model, initial.distribution
        assert model is not None and mu is not None
        self.solution, self.mu, self.p = initial, mu, model.p
        z, w = model.shock_process("productivity").values, initial.aggregates["wage"]
        p: Any = model.p
        self.effort = p.frisch / (1.0 + p.frisch) * (_real_wage(w, p) * z) ** (1.0 + p.frisch)
        self.consumption = initial.policy["consumption"] / (1.0 + p.tax_consumption) + self.effort
        self.value = evaluate_policy_value(initial)

    def utility(self, c_ratio: float, h_ratio: float = 1.0) -> Array:
        """Utility per state with consumption and hours scaled by the two ratios."""
        p: Any = self.p
        effort = self.effort * h_ratio ** (1.0 + 1.0 / p.frisch) if p.frisch > 0.0 else 0.0
        left = c_ratio * self.consumption - effort
        if np.any(left <= 0.0):
            raise ConvergenceError("consumption would not make up for the hours worked")
        return np.asarray(crra(left, p.sigma), dtype=np.float64)

    def equivalent(self, value: Any) -> Any:
        """Consumption equivalent of ``value``: per state, or one number for its mean."""
        from dynecon.experiment.welfare import cev_from_values

        mean = np.ndim(value) == 0
        p: Any = self.p
        if p.frisch == 0.0:
            before = aggregate(self.mu, self.value) if mean else self.value
            return cev_from_values(before, value, p.sigma, p.beta)
        nodes, values = self._table
        if mean:
            table = np.array([[aggregate(self.mu, v)] for v in values])
        else:
            table = values.reshape(nodes.size, -1)
        target = np.ravel(value)
        if np.any(target < table[0]) or np.any(target > table[-1]):
            raise ConvergenceError("a welfare change is outside the range -50% to +200%")
        from scipy.interpolate import CubicSpline

        out = [CubicSpline(table[:, j], nodes)(x) for j, x in enumerate(target)]
        return np.reshape(out, np.shape(value))

    @cached_property
    def _table(self) -> tuple[Array, Array]:
        """Values of the baseline choices with consumption raised by each of a range of shares."""
        from scipy.sparse import identity
        from scipy.sparse.linalg import splu

        T = build_transition_matrix(self.solution)
        solver = splu((identity(T.shape[0], format="csc") - self.p.beta * T).tocsc())
        floor = float(np.max(self.effort / self.consumption)) - 1.0  # consumption covers effort
        nodes = np.expm1(np.linspace(np.log1p(max(-0.5, 0.9 * floor)), np.log(3.0), 90))
        values = [solver.solve(self.utility(1.0 + x).ravel()) for x in nodes]
        return nodes, np.array(values).reshape(nodes.size, *self.consumption.shape)


def _result(initial: EquilibriumSolution, out: dict[str, Any]) -> TaxReform:
    """Check the path and value it for every household."""
    from dynecon.experiment.welfare import evaluate_policy_value  # it imports the models

    end, k, cons = out["end"], out["k"], out["c"]
    model, mu = initial.model, initial.distribution
    assert model is not None and mu is not None
    p: Any = model.p
    a, P = model.grids["assets"], model.shock_process("productivity").P
    if out["top"] > TOP_MASS_WARN:
        warnings.warn(
            f"{out['top']:.1%} of the mass reaches the top asset-grid node: raise a_max",
            GridWarning,
            stacklevel=3,
        )
    left = abs(float(out["next"][-1]) / end.aggregates["capital"] - 1.0)
    if left > 1e-3:
        warnings.warn(
            f"capital is still {left:.2%} from the steady state after the last period: "
            "raise n_periods",
            ConvergenceWarning,
            stacklevel=3,
        )
    q: Any = end.model.p
    after = evaluate_policy_value(end)
    for c, a_next in reversed(out["policy"]):
        expected = after @ P.T
        after = crra(c / (1.0 + q.tax_consumption), p.sigma) + p.beta * np.column_stack(
            [np.interp(a_next[:, j], a, expected[:, j]) for j in range(P.shape[0])]
        )
    worth = _Baseline(initial)
    gains, average = worth.equivalent(after), worth.equivalent(aggregate(mu, after))
    # Scale everyone's consumption by the change in the total. Hours depend on the wage alone, so
    # everyone's change in proportion too.
    g, h = initial.aggregates, end.aggregates
    c_ratio = np.append(cons, h["consumption"]) / g["consumption"]
    h_ratio = np.append(out["labour"], h["labour"]) / g["labour"]
    weight = p.beta ** np.arange(c_ratio.size)
    weight[-1] /= 1.0 - p.beta
    flows = [aggregate(mu, worth.utility(x, y)) for x, y in zip(c_ratio, h_ratio, strict=True)]
    total = worth.equivalent(float(weight @ np.array(flows)))
    return TaxReform(
        tax_labour=q.tax_labour,
        tax_consumption=q.tax_consumption,
        capital=k,
        debt=out["debt"][:-1],
        r=out["r"],
        wage=out["w"],
        consumption=cons,
        output=k**p.alpha * out["labour"] ** (1.0 - p.alpha),
        labour=out["labour"],
        gains=gains,
        average_gain=float(average),
        aggregate_gain=float(total),
        in_favour=aggregate(mu, gains > 0.0),
        initial=initial,
        final=end,
        converged=bool(out["converged"]),
    )


register("capital_tax", build)
