"""Why are the wealthiest so wealthy? Lives, bequests and theories of the top (Hubmer et al. 2026).

Economics note:
People earn, save, retire and die, and their children inherit. In this plain story hardly anyone is
very rich. Something must be added: a few enormous salaries, some families who are far more patient,
or a wish to leave wealth behind that grows with wealth. All can be set to give a rich top 0.1%, but
they disagree on how those people got there: by saving a high salary, or by inheriting.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations
from typing import Any

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import ConvergenceError, GridWarning, ValidationError
from dynecon.model import Param
from dynecon.models.registry import split_overrides
from dynecon.numerics._dispatch import resolve_backend
from dynecon.numerics.discretization import rouwenhorst
from dynecon.numerics.markov import stationary_distribution
from dynecon.simulation.distribution import bracket, gini
from dynecon.solvers.life_cycle import LifeCycleProblem, LifeCycleSolution, solve_life_cycle
from dynecon.utils.validation import check_finite, check_int

__all__ = [
    "CALIBRATIONS",
    "CALIBRATION_SOURCE",
    "DEFAULTS",
    "LifeCyclePopulation",
    "PARAMS",
    "WealthHistory",
    "population",
    "wealth_gap",
]

Array = npt.NDArray[np.float64]

CALIBRATION_SOURCE = (
    "Hubmer, Halvorsen, Salgado and Ozkan (2026), replication package doi:10.5281/zenodo.20752290 "
    "(CC BY 4.0); Norway, annual; labour income per person averages 1 before "
    "transitory shocks and superstars."
)

FIRST_AGE, WORK_YEARS = 24, 42
#: Average wealth in the data, in units of average labour income; tax brackets are multiples of it.
MEAN_WEALTH = 6.368

PARAMS: dict[str, Param] = {
    "beta": Param(0.975124, bounds=(0.5, 1.2), description="Discount factor"),
    "beta_sd": Param(0.0, bounds=(0.0, 0.3), description="Spread of the discount factor"),
    "risk_aversion": Param(1.0, bounds=(0.2, 20.0), description="Relative risk aversion"),
    "r": Param(0.4 / 3.8208 - 0.05, bounds=(-0.05, 0.3), description="Return before tax"),
    "bequest_weight": Param(0.0, bounds=(0.0, 1e4), description="Weight on leaving a bequest"),
    "bequest_shift": Param(1.0, bounds=(1e-6, 1e6), description="Bequest that counts as a start"),
    "star_level": Param(0.0, bounds=(0.0, 10.0), description="Log earnings of a superstar"),
    "star_exit": Param(0.355579068, bounds=(0.001, 1.0), description="Chance to stop being one"),
    "star_share": Param(0.0, bounds=(0.0, 0.05), description="Long-run share of superstars"),
    "type_persistence": Param(
        0.24, bounds=(0.0, 0.95), description="Similarity of parent and child"
    ),
    "ability_sd": Param(0.319926505, bounds=(0.01, 1.5), description="Spread of lifelong ability"),
    "tax_capital": Param(0.28, bounds=(0.0, 0.95), description="Tax on capital income"),
    "tax_wealth": Param(0.002, bounds=(0.0, 0.2), description="Tax on wealth above the exemption"),
    "tax_wealth_from": Param(
        0.32, bounds=(0.0, 1e4), description="Exemption, in units of average wealth in the data"
    ),
    "tax_bequest_scale": Param(
        1.0, bounds=(0.0, 5.0), description="Scale of the bequest tax rates"
    ),
}

#: The paper's parameters for three of its six models. Those of its warm-glow model are refused: the
#: largest fortunes grow from each generation to the next, so there is no steady state.
CALIBRATIONS: dict[str, dict[str, float]] = {
    "basic": {},
    "superstar": {"beta": 0.971747094, "star_level": 4.683870269, "star_share": 0.0004279},
    "stochastic_beta": {"beta": 0.848141471, "beta_sd": 0.112723051},
}

DEFAULTS: dict[str, Any] = {
    "n_a": 200,
    "a_max": 7e4,
    "n_ability": 5,
    "n_beta": 11,
    #: Population shares at which the earnings bins are cut.
    "earnings_cuts": (0.001, 0.01, *(round(0.05 * i, 2) for i in range(1, 20)), 0.99, 0.999),
    "tol": 1e-9,
}

# Chance to die between ages 24 and 25, ..., 99 and 100 (couples, Norway).
# fmt: off
_DEATH = np.array([
    0.00008328, 0.00011366, 0.00012681, 0.00013654, 0.0001413, 0.0001457, 0.00014997,
    0.00015308, 0.00016066, 0.00016678, 0.00016977, 0.00018429, 0.0001948, 0.00020129,
    0.00021318, 0.00023025, 0.00025682, 0.00026677, 0.00028882, 0.00031125, 0.00034042,
    0.0003685, 0.0004022, 0.00043154, 0.00048692, 0.00052891, 0.00058658, 0.00064799,
    0.00070386, 0.00079049, 0.00087042, 0.00096127, 0.0010606, 0.00116299, 0.00133392,
    0.00150592, 0.00168223, 0.00194117, 0.00224447, 0.00257652, 0.00294726, 0.00339543,
    0.00412531, 0.0043574, 0.00513106, 0.00581494, 0.0067872, 0.00802385, 0.00938086,
    0.01088329, 0.01290343, 0.01537776, 0.01797466, 0.02133688, 0.02521331, 0.02965906,
    0.03599839, 0.04218829, 0.05029535, 0.05913197, 0.06813739, 0.07903538, 0.09214909,
    0.10710869, 0.12120543, 0.14051012, 0.15780732, 0.17814104, 0.19802478, 0.22035842,
    0.24268771, 0.26750859, 0.28871998, 0.31190103, 0.32178345, 0.34848496,
])
# fmt: on

# Log earnings: a permanent part (random walk) and a transitory one, both mixtures of two normals.
_PROFILE = (2.69657978, 1.4028, -0.6044444297, 0.072)
_WALK = ((-3.139894508, -0.038793173, -0.244884826), -0.29, (0.534140002, 0.052543536))
_BLIP = ((-2.114226228, -2.554628547, 0.488426314), -1.815640458, (0.179254392, 0.065580384))

# Pension relative to earnings, by earnings relative to the average (ten groups), and at the top.
_PENSION_AT = np.array(
    [0.3175, 0.5139, 0.6253, 0.7266, 0.8186, 0.9191, 1.0352, 1.1794, 1.4322, 2.4322]
)
# The program's factor is 2.212, next to a formula that does not stop at the right income group.
# With the right group, 1.868 gives the same average pension.
_PENSION = 1.868 * np.array(
    [0.9965, 0.6860, 0.5983, 0.5235, 0.4646, 0.4138, 0.3760, 0.3446, 0.2999, 0.1906]
)
_PENSION_TOP = 1.868 * 0.0341

_BEQUEST_RATES = np.array([0.0, 0.007, 0.021, 0.059, 0.105, 0.111, 0.134, 0.15])
_BEQUEST_FROM = np.array(
    [0.032005595, 0.048008393, 0.096016786, 0.176030774, 0.208036369, 0.240041964, 0.288050357]
)


@dataclass(frozen=True)
class WealthHistory:
    """Average path of a group of people, from age 24 to the age at which they were picked."""

    ages: npt.NDArray[np.int64]
    #: Wealth at each age; the first entry is what they inherited.
    wealth: Array
    #: Labour income or pension, after-tax return and share of income saved; not for the last age.
    income: Array
    returns: Array
    saving_rate: Array


@dataclass(frozen=True)
class LifeCyclePopulation:
    """Everyone alive in a steady state in which each person who dies is replaced by one heir."""

    parameters: dict[str, Any]
    #: One solved life per type of person (patience, then ability).
    lives: list[LifeCycleSolution]
    #: ``type_transition[i, j]``: chance that the child of type ``i`` is of type ``j``.
    type_transition: Array
    #: People by type and inherited wealth at age 24; it sums to 1.
    newborns: Array
    #: ``mass[type][age]``: people by wealth and earnings state, per newborn.
    mass: list[list[Array]]
    #: Bequests before tax, by the type of the parent, per newborn.
    bequests: Array
    #: Generations followed and how much the last one differed from the one before.
    generations: int
    residual: float

    @property
    def assets(self) -> Array:
        """The wealth grid."""
        return self.lives[0].problem.assets

    def _index(self, age: int) -> int:
        return check_int(age, "age", FIRST_AGE, FIRST_AGE + len(self.mass[0]) - 1) - FIRST_AGE

    def _sample(self, ages: tuple[int, int]) -> tuple[Array, Array, Array]:
        """Wealth, after-tax income and weight of everyone in an age range."""
        first, last = self._index(ages[0]), self._index(ages[1])
        if first > last:
            raise ValidationError(f"ages must run from young to old, got {ages}")
        a, wealth, income, weight = self.assets, [], [], []
        for life, mass in zip(self.lives, self.mass, strict=True):
            p = life.problem
            for h in range(first, last + 1):
                y = (p.resources - a)[:, None, None] + np.asarray(p.income[h])[None]
                m = mass[h][:, :, None] * p.shock_weights[h]
                wealth.append(np.broadcast_to(a[:, None, None], m.shape).ravel())
                income.append(y.ravel())
                weight.append(m.ravel())
        return np.concatenate(wealth), np.concatenate(income), np.concatenate(weight)

    def top_share(
        self, share: float = 0.001, ages: tuple[int, int] = (50, 54), of: str = "wealth"
    ) -> float:
        """Part of wealth (or after-tax income) held by the richest ``share`` of an age range."""
        if of not in ("wealth", "income"):
            raise ValidationError("of must be 'wealth' or 'income'")
        if not 0.0 < check_finite(share, "share") <= 1.0:
            raise ValidationError("share must lie in (0, 1]")
        wealth, income, weight = self._sample(ages)
        x = wealth if of == "wealth" else income
        order = np.argsort(x, kind="stable")
        x, m = x[order], weight[order] / weight.sum()
        return float((x * m * _between(m, 1.0 - share, 1.0)).sum() / (x * m).sum())

    def moments(self) -> dict[str, float]:
        """The paper's cross-section moments, and the flow of bequests per person."""
        a, people = self.assets, sum(m.sum() for mass in self.mass for m in mass)
        by_wealth = sum(m.sum(1) for mass in self.mass for m in mass)
        income = sum(
            float((m.sum(0) * (np.asarray(p.income[h]) @ p.shock_weights[h])).sum())
            for p, mass in (
                (life.problem, mass) for life, mass in zip(self.lives, self.mass, strict=True)
            )
            for h, m in enumerate(mass)
        )
        left = self.bequests.sum(0)
        net = self.lives[0].problem.net_bequest
        assert net is not None
        return {
            "wealth_to_income": float(by_wealth @ a / income),
            "mean_wealth": float(by_wealth @ a / people),
            "top_wealth_share": self.top_share(),
            "top_income_share": self.top_share(of="income"),
            "gini_wealth": gini(a, by_wealth),
            "bequests_left": float(left @ a / people),
            "bequests_received": float(self.newborns.sum(0) @ a / people),
            "bequest_tax": float(left @ (a - net) / people),
        }

    def history(
        self,
        age: int = 51,
        between: tuple[float, float] = (0.999, 1.0),
        started_between: tuple[float, float] = (0.0, 1.0),
    ) -> WealthHistory:
        """How the people in a part of the wealth ranking at ``age`` got there.

        ``between`` picks them by wealth among those of the same age: ``(0.999, 1)`` is the top 0.1%
        and ``(0.25, 0.75)`` the middle half. ``started_between`` narrows them by inheritance within
        that group: ``(0, 0.25)`` is new money and ``(0.75, 1)`` old money.
        """
        for name, pair in (("between", between), ("started_between", started_between)):
            if not 0.0 <= check_finite(pair[0], name) < check_finite(pair[1], name) <= 1.0:
                raise ValidationError(f"{name} needs two increasing ranks between 0 and 1")
        T, a, types = self._index(age), self.assets, range(len(self.lives))
        if T < 1:
            raise ValidationError(f"age must be above {FIRST_AGE}")
        picked = _between(np.stack([self.mass[t][T].sum(1) for t in types]).sum(0), *between)
        # chance to end in the group, for everybody at every earlier age
        chance = [[np.repeat(picked[:, None], self.mass[t][T].shape[1], 1)] for t in types]
        arrive: list[list[Array]] = [[] for _ in types]
        for t in types:
            p = self.lives[t].problem
            for h in range(T - 1, -1, -1):
                ahead = chance[t][-1] @ np.asarray(p.transitions[h]).T
                k, w, _ = bracket(a, self.lives[t].savings[h])
                e = np.arange(ahead.shape[1])[None, :, None]
                then = w * ahead[k, e] + (1.0 - w) * ahead[k + 1, e]
                arrive[t].append(then)
                chance[t].append(then @ np.asarray(p.shock_weights[h]))
        for t in types:
            chance[t].reverse()
            arrive[t].reverse()
        mass = self.mass
        if tuple(started_between) != (0.0, 1.0):
            begin = np.stack([mass[t][0] * chance[t][0] for t in types]).sum((0, 2))
            part = _between(begin, *started_between)
            mass = [_live(self.lives[t], mass[t][0] * part[:, None], T + 1)[0] for t in types]
        wealth, income, returns = np.empty(T + 1), np.empty(T), np.empty(T)
        for h in range(T + 1):
            m = [mass[t][h] * chance[t][h] for t in types]
            people = sum(x.sum() for x in m)
            wealth[h] = sum(float(x.sum(1) @ a) for x in m) / people
            if h == T:
                break
            earned = profit = 0.0
            for t in types:
                p = self.lives[t].problem
                each = mass[t][h][:, :, None] * arrive[t][h] * p.shock_weights[h]
                earned += float((each * np.asarray(p.income[h])[None]).sum())
                profit += float(m[t].sum(1) @ (p.resources - a))
            income[h] = earned / people
            # nobody in the group has wealth yet: the return does not matter
            returns[h] = profit / (wealth[h] * people) if wealth[h] > 0.0 else 0.0
        saved = np.diff(wealth) / (income + returns * wealth[:-1])
        return WealthHistory(
            np.arange(FIRST_AGE, FIRST_AGE + T + 1), wealth, income, returns, saved
        )


def _between(mass: Array, low: float, high: float) -> Array:
    """Part of each cell that lies between two ranks; the cells are ordered from poor to rich."""
    top = np.cumsum(mass) / mass.sum()
    top[-1] = 1.0
    bottom = np.concatenate([[0.0], top[:-1]])
    inside = np.minimum(top, high) - np.maximum(bottom, low)
    return np.asarray(np.clip(inside / np.maximum(top - bottom, 1e-300), 0.0, 1.0))


def wealth_gap(group: WealthHistory, reference: WealthHistory) -> dict[str, float]:
    """Split the wealth gap between two groups into the reasons for it, as shares that sum to 1.

    Each reason (inheritance, labour income, returns, saving rate) is replaced by the reference
    group's average, in every possible order, and gets the average change of the gap that follows
    (the Shapley-Owen rule).
    """
    if group.ages.shape != reference.ages.shape or np.any(group.ages != reference.ages):
        raise ValidationError("the two histories must cover the same ages")
    ref = reference
    earned = ref.income + ref.returns * ref.wealth[:-1]
    held = ref.wealth[:-1].sum()
    usual = [
        ref.wealth[0],
        np.full_like(ref.income, ref.income.mean()),
        np.full_like(
            ref.income, ref.returns @ ref.wealth[:-1] / held if held > 0.0 else ref.returns.mean()
        ),
        np.full_like(ref.income, ref.saving_rate @ earned / earned.sum()),
    ]

    def final(x: WealthHistory, replaced: frozenset[int]) -> float:
        own = [x.wealth[0], x.income, x.returns, x.saving_rate]
        start, y, r, s = (usual[i] if i in replaced else own[i] for i in range(4))
        wealth = float(start)
        for t in range(len(x.income)):
            wealth += (y[t] + r[t] * wealth) * s[t]
        return wealth

    def gap(replaced: frozenset[int]) -> float:
        return final(group, replaced) - final(reference, replaced)

    total = gap(frozenset())
    if abs(total) <= 1e-12 * max(1.0, abs(reference.wealth[-1])):
        raise ValidationError("the two groups end with the same wealth: there is no gap to explain")
    parts = np.zeros(4)
    for order in permutations(range(4)):
        for n, i in enumerate(order):
            parts[i] += gap(frozenset(order[:n])) - gap(frozenset(order[: n + 1]))
    names = ("inheritance", "labour_income", "returns", "saving_rate")
    return dict(zip(names, (parts / math.factorial(4) / total).tolist(), strict=True))


def _chance(coefficients: Sequence[float], decades: Array) -> Array:
    x = coefficients[0] + coefficients[1] * decades + coefficients[2] * decades**2
    return np.asarray(1.0 / (1.0 + np.exp(-x)))


def _earnings_bins(cuts: Array) -> tuple[Array, Array, Array]:
    """Average log earnings of each bin by age, bin sizes, and chances to move between bins.

    The distribution of the random walk is followed exactly on a fine grid, so every bin holds the
    same share of people at every age.
    """
    decades = np.arange(1, WORK_YEARS + 1) / 10.0
    coefficients, low_mean, sd = _WALK
    low = _chance(coefficients, decades)
    chance, mean = (
        np.array([low, 1.0 - low]),
        np.array([np.full_like(low, low_mean), -low_mean * low / (1.0 - low)]),
    )
    n, step = 2**14, 0.002
    x = (np.arange(n) - n // 2) * step
    frequency = 2.0 * np.pi * np.fft.rfftfreq(n, step)
    edges = np.concatenate([[0.0], cuts, [1.0]])
    n_bins = edges.size - 1
    level, move = np.zeros((n_bins, WORK_YEARS)), np.zeros((WORK_YEARS - 1, n_bins, n_bins))

    def bins(density: Array) -> Array:
        return np.stack(
            [_between(density, a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
        )

    density = np.zeros(n)
    density[n // 2] = 1.0
    inside = bins(density)
    for t in range(WORK_YEARS - 1):
        shock = sum(
            chance[i, t] * np.exp(-1j * frequency * mean[i, t] - 0.5 * (sd[i] * frequency) ** 2)
            for i in (0, 1)
        )
        moved = np.fft.irfft(np.fft.rfft(inside * density, axis=1) * shock, n, axis=1)
        moved = np.maximum(moved, 0.0)
        density = moved.sum(0) / moved.sum()
        inside = bins(density)
        held = inside * density
        level[:, t + 1] = held @ x / held.sum(1)
        move[t] = moved @ inside.T
        move[t] /= move[t].sum(1, keepdims=True)
    return level, np.diff(edges), move


def _pension(relative: Array) -> Array:
    """Pension divided by former earnings, by former earnings relative to the average worker."""
    rate = np.interp(relative, _PENSION_AT, _PENSION)
    top = _PENSION_AT[-1]
    beyond = (top * _PENSION[-1] + (relative - top) * _PENSION_TOP) / np.maximum(relative, top)
    return np.asarray(np.where(relative > top, beyond, rate))


def _star_entry(o: dict[str, Any], able: float) -> float:
    """Chance that one of the most able becomes a superstar, from the share who are."""
    among = o["star_share"] / able
    if not among < 1.0:
        raise ValidationError("star_share exceeds the share of people with the highest ability")
    enter = float(o["star_exit"] * among / (1.0 - among))
    if enter > 1.0:
        raise ValidationError("star_share is too high for this star_exit")
    return enter


def _with_star(move: Array, size: Array, chances: tuple[float, float] | None) -> Array:
    """Add the superstar state; without ``chances`` to enter and leave it stays empty."""
    n = size.size
    P = np.zeros((n + 1, n + 1))
    if chances is None:
        P[:n, :n], P[n, :n] = move, move[-1]
    else:
        enter, leave = chances
        P[:n, :n], P[:n, n] = move * (1.0 - enter), enter
        P[n, :n], P[n, n] = size * leave, 1.0 - leave
    return P


def _problems(o: dict[str, Any]) -> tuple[list[LifeCycleProblem], Array, Array]:
    """One life per type of person, the chances of a child's type, and the bin sizes at age 24."""
    cuts = np.asarray(o["earnings_cuts"], dtype=np.float64)
    if cuts.ndim != 1 or cuts.size < 1 or not (cuts > 0.0).all() or not (cuts < 1.0).all():
        raise ValidationError("earnings_cuts must be shares strictly between 0 and 1")
    if np.any(np.diff(cuts) <= 0.0):
        raise ValidationError("earnings_cuts must increase")
    level, size, move = _earnings_bins(cuts)
    alive = np.concatenate([1.0 - _DEATH, [0.0]])
    H = alive.size
    ages = np.cumprod(np.concatenate([[1.0], alive[:-1]]))
    ages /= ages.sum()

    persistence = o["type_persistence"]
    spread = math.sqrt(1.0 - persistence**2)
    ability, to_ability = rouwenhorst(persistence, o["ability_sd"] * spread, o["n_ability"])
    beta, to_beta = np.array([o["beta"]]), np.eye(1)
    if o["beta_sd"] > 0.0:
        gap, to_beta = rouwenhorst(persistence, o["beta_sd"] * spread, o["n_beta"])
        beta = np.maximum(o["beta"] + gap, 1e-6)
    share = stationary_distribution(to_ability)

    decades = np.arange(1, WORK_YEARS + 1) / 10.0
    profile = np.asarray(np.polynomial.polynomial.polyval(decades, _PROFILE), dtype=np.float64)
    working = ages[:WORK_YEARS]
    efficiency = (working * np.exp(profile)) @ (size @ np.exp(level)) * (share @ np.exp(ability))
    profile = profile - math.log(efficiency)
    average_worker = 1.0 / working.sum()
    typical = working @ np.exp(profile)

    node, weight = np.polynomial.hermite_e.hermegauss(3)
    weight = weight / weight.sum()
    coefficients, low_mean, sd = _BLIP
    low = _chance(coefficients, decades)[:, None]
    blip = np.hstack(
        [low_mean + sd[0] * node + 0.0 * low, -low_mean * low / (1.0 - low) + sd[1] * node]
    )
    blip_weight = np.hstack([low * weight, (1.0 - low) * weight])

    a = np.exp(np.linspace(math.log(0.1), math.log(o["a_max"] + 0.1), o["n_a"])) - 0.1
    a[0] = 0.0
    exempt = o["tax_wealth_from"] * MEAN_WEALTH
    growth = 1.0 + (1.0 - o["tax_capital"]) * o["r"]
    resources = growth * a - o["tax_wealth"] * np.maximum(a - exempt, 0.0)
    slope = growth - o["tax_wealth"] * (a > exempt)
    rates, brackets = o["tax_bequest_scale"] * _BEQUEST_RATES, _BEQUEST_FROM * MEAN_WEALTH
    net = a - np.maximum(a[:, None] - brackets, 0.0) @ np.diff(rates)
    net_slope = 1.0 - rates[np.searchsorted(brackets, a)]

    star, n_bins = o["star_share"] > 0.0, size.size
    enter = _star_entry(o, float(share[-1])) if star else 0.0
    problems = []
    for b in beta:
        for i, skill in enumerate(ability):
            income: list[Array] = []
            for h in range(WORK_YEARS):
                y = np.exp(skill + profile[h] + level[:, h, None] + blip[h])
                if star:
                    y = np.vstack(
                        [y, np.full((1, y.shape[1]), np.exp(skill + profile[h] + o["star_level"]))]
                    )
                income.append(y)
            former = np.exp(skill + level[:, -1]) * typical
            pension = (average_worker * _pension(former) * former)[:, None]
            if star:
                pension = np.vstack([pension, pension[-1:]])
            income += [pension] * (H - WORK_YEARS)
            stars = (enter, o["star_exit"]) if i == ability.size - 1 else None
            steps = [_with_star(P, size, stars) if star else P for P in move]
            steps += [np.eye(n_bins + star)] * (H - WORK_YEARS)
            problems.append(
                LifeCycleProblem(
                    assets=a,
                    resources=resources,
                    resources_slope=slope,
                    income=income,
                    shock_weights=[*blip_weight, *[np.ones(1)] * (H - WORK_YEARS)],
                    transitions=steps,
                    survival=alive,
                    beta=float(b),
                    risk_aversion=o["risk_aversion"],
                    bequest_weight=o["bequest_weight"],
                    bequest_shift=o["bequest_shift"],
                    net_bequest=net,
                    net_bequest_slope=net_slope,
                )
            )
    child = np.asarray(np.kron(to_beta, to_ability), dtype=np.float64)
    return (
        problems,
        child,
        np.asarray(np.concatenate([size, np.zeros(int(star))]), dtype=np.float64),
    )


def _fortune_growth(lives: list[LifeCycleSolution], child: Array) -> float:
    """Expected log growth of a very large fortune from one 24-year-old to the next.

    Labour income does not matter for such a fortune, so its path is followed without grid noise.
    It is minus infinity if some people leave nothing, as they do without a bequest motive.
    """
    growth = np.empty(len(lives))
    for t, life in enumerate(lives):
        p, a = life.problem, life.problem.assets
        start = wealth = a[-1] / 20.0
        alive, total = 1.0, 0.0
        for h, choice in enumerate(life.savings):
            wealth = float(np.interp(wealth, a, choice[:, 0, 0]))
            kept = float(np.interp(wealth, a, a if p.net_bequest is None else p.net_bequest))
            dead = alive * (1.0 - float(p.survival[h]))
            if dead > 0.0:
                total += dead * (math.log(kept / start) if kept > 0.0 else -math.inf)
            alive *= float(p.survival[h])
        growth[t] = total
    return float(stationary_distribution(child) @ growth)


def _live(
    life: LifeCycleSolution, start: Array, years: int | None = None
) -> tuple[list[Array], Array]:
    """People by wealth and state at each age, and the wealth of those who die."""
    p, a = life.problem, life.problem.assets
    step = resolve_backend("distribution_lottery", backend=None)[1]
    mass, left, m = [], np.zeros(a.size), start
    for h in range(len(p.income) if years is None else years):
        mass.append(m)
        weights = p.shock_weights[h]
        k, w, _ = bracket(a, life.savings[h].reshape(a.size, -1))
        moved = step((m[:, :, None] * weights).reshape(a.size, -1), k, w)
        moved = np.asarray(moved, np.float64).reshape(a.size, -1, weights.size).sum(2)
        left += (1.0 - p.survival[h]) * moved.sum(1)
        if h < len(p.income) - 1:
            m = p.survival[h] * (moved @ np.asarray(p.transitions[h]))
    return mass, left


def _check(o: dict[str, Any]) -> None:
    """Validate all options in place."""
    for name, q in PARAMS.items():
        value = check_finite(o[name], name)
        if q.bounds is not None and not q.bounds[0] <= value <= q.bounds[1]:
            raise ValidationError(f"{name} must lie in {q.bounds}, got {value}")
        o[name] = float(value)
    o["n_a"] = check_int(o["n_a"], "n_a", 10, 5000)
    o["n_ability"] = check_int(o["n_ability"], "n_ability", 2, 50)
    o["n_beta"] = check_int(o["n_beta"], "n_beta", 2, 50)
    o["a_max"] = check_finite(o["a_max"], "a_max", positive=True)
    o["tol"] = check_finite(o["tol"], "tol", positive=True)


def population(**overrides: Any) -> LifeCyclePopulation:
    """Solve every type's life and find the steady state across generations, at a given return.

    Start from one of the paper's theories with ``population(**CALIBRATIONS["superstar"])``. Prices
    are given: nothing here makes the capital market clear.
    """
    from scipy.sparse.linalg import ArpackError, LinearOperator, eigs

    o = split_overrides(overrides, {**{k: q.value for k, q in PARAMS.items()}, **DEFAULTS}, "model")
    _check(o)
    if o["star_level"] != 0.0 and o["star_share"] == 0.0:
        raise ValidationError("star_level has no effect without a star_share")
    problems, child, first = _problems(o)
    lives = [solve_life_cycle(p) for p in problems]
    growth = -math.inf
    if o["bequest_weight"] > 0.0:  # on a very long grid, so that a_max does not matter
        vast = _problems({**o, "a_max": max(o["a_max"], 1e10)})[0]
        growth = _fortune_growth([solve_life_cycle(p) for p in vast], child)
    if growth >= 0.0:
        raise ConvergenceError(
            f"the largest fortunes grow by {growth:.1%} from each generation to the next, so there "
            "is no steady state: lower beta, bequest_weight or r, or raise taxes"
        )
    a, n_types = problems[0].assets, len(problems)
    step = resolve_backend("distribution_lottery", backend=None)[1]
    net = problems[0].net_bequest
    assert net is not None
    k_net, w_net, _ = bracket(a, net[:, None])

    def generation(newborns: Array) -> tuple[Array, list[list[Array]], Array]:
        born = newborns.reshape(n_types, a.size)
        out = [_live(x, born[t][:, None] * first) for t, x in enumerate(lives)]
        left = np.stack([z[1] for z in out])
        kept = [np.asarray(step(z[:, None].copy(), k_net, w_net), np.float64)[:, 0] for z in left]
        return child.T @ np.stack(kept), [z[0] for z in out], left

    born = np.zeros((n_types, a.size))
    born[:, 0] = stationary_distribution(child)
    count, residual = 0, math.inf

    def follow(n: int) -> None:
        nonlocal born, count, residual
        for _ in range(n):
            new = generation(born)[0]
            residual = float(np.abs(new - born).sum())
            born, count = new / new.sum(), count + 1
            if residual <= o["tol"]:
                break

    follow(25)
    if residual > o["tol"]:  # fortunes that build up over many generations: solve for them directly
        operator = LinearOperator(
            (born.size, born.size),
            matvec=lambda x: generation(np.asarray(x))[0].ravel(),
            dtype=float,
        )
        try:
            _, vector = eigs(operator, k=1, v0=born.ravel(), tol=o["tol"] * 0.01)
            steady = np.abs(vector[:, 0].real)
            born = (steady / steady.sum()).reshape(born.shape)
        except ArpackError:
            pass  # the check below decides
        follow(25)
    if residual > o["tol"]:
        raise ConvergenceError(
            f"inheritances still change by {residual:.1e} from one generation to the next"
        )
    _, mass, left = generation(born)
    wealth = sum(float(m.sum(1) @ a) for x in mass for m in x)
    at_end = sum(float(m[-1].sum()) for x in mass for m in x) * a[-1] / wealth
    if at_end > 1e-3:
        warnings.warn(
            "more than 0.1% of all wealth sits at the end of the wealth grid: raise a_max",
            GridWarning,
            stacklevel=2,
        )
    return LifeCyclePopulation(o, lives, child, born, mass, left, count, residual)
