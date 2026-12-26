"""Households with a finite life: saving by age, with uncertain death and bequests.

Economics note:
A household knows its age. It saves for old age, against bad years and, if it cares about them, for
its heirs. At the last age only the heirs are left as a reason to save, so the problem is solved
backwards from there, one age at a time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import ValidationError
from dynecon.numerics.interpolation import linear_interp_columns
from dynecon.utils.validation import check_array, check_finite

__all__ = ["LifeCycleProblem", "LifeCycleSolution", "solve_life_cycle"]

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class LifeCycleProblem:
    """One household's life, from its first age ``0`` to its last age ``H - 1``.

    At age ``h`` in state ``e`` the household receives ``income[h][e, k]`` with probability
    ``shock_weights[h][k]``, on top of ``resources``, the after-tax value of its assets. It then
    picks next year's assets. It lives on with probability ``survival[h]``; otherwise the assets go
    to its heirs, who receive ``net_bequest``, worth
    ``bequest_weight * u(net_bequest + bequest_shift)`` to the household.
    """

    assets: Array
    #: After-tax value of each asset level, return included, and its slope.
    resources: Array
    resources_slope: Array
    income: Sequence[Array]
    shock_weights: Sequence[Array]
    #: ``transitions[h]`` moves states from age ``h`` to ``h + 1``.
    transitions: Sequence[Array]
    survival: Array
    beta: float
    risk_aversion: float = 1.0
    bequest_weight: float = 0.0
    bequest_shift: float = 1.0
    #: What heirs keep of each asset level, and its slope; the default is all of it.
    net_bequest: Array | None = None
    net_bequest_slope: Array | None = None
    #: Enjoy the payoff every year, not only on death (wealth in the utility function).
    wealth_in_utility: bool = False


@dataclass(frozen=True)
class LifeCycleSolution:
    """Choices by age: each entry has shape ``(assets, states, transitory shocks)``."""

    problem: LifeCycleProblem
    savings: list[Array]
    consumption: list[Array]
    #: Expected lifetime utility before the transitory shock is known, ``(assets, states)`` by age.
    value: list[Array]


def _validated(p: LifeCycleProblem) -> tuple[Array, Array, Array, Array]:
    a = check_array(p.assets, "assets", ndim=1)
    if a.size < 3 or np.any(np.diff(a) <= 0.0) or a[0] < 0.0:
        raise ValidationError("assets must be an increasing grid of at least 3 levels from 0 up")
    keep = a if p.net_bequest is None else check_array(p.net_bequest, "net_bequest", ndim=1)
    slope = (
        np.ones_like(a)
        if p.net_bequest_slope is None
        else check_array(p.net_bequest_slope, "net_bequest_slope", ndim=1)
    )
    if (p.net_bequest is None) != (p.net_bequest_slope is None):
        raise ValidationError("give net_bequest and net_bequest_slope together")
    r = check_array(p.resources, "resources", ndim=1)
    dr = check_array(p.resources_slope, "resources_slope", ndim=1)
    if not (keep.shape == slope.shape == r.shape == dr.shape == a.shape):
        raise ValidationError("resources, net_bequest and their slopes need one value per asset")
    if np.any(dr <= 0.0) or np.any(slope <= 0.0) or np.any(keep < 0.0):
        raise ValidationError("slopes must be positive and net_bequest cannot be negative")
    _check_slope(a, r, dr, "resources")
    _check_slope(a, keep, slope, "net_bequest")
    _check_ages(p, float(r[0] - a[0]))
    check_finite(p.beta, "beta", positive=True)
    check_finite(p.risk_aversion, "risk_aversion", positive=True)
    if check_finite(p.bequest_weight, "bequest_weight") < 0.0:
        raise ValidationError("bequest_weight cannot be negative")
    if p.bequest_weight > 0.0:
        check_finite(p.bequest_shift, "bequest_shift", positive=True)
    return a, r, keep, slope


def _check_slope(a: Array, level: Array, slope: Array, name: str) -> None:
    """Each step of ``level`` must lie between the slopes at its two ends (kinks may lie inside)."""
    steps = np.diff(level) / np.diff(a)
    low, high = np.minimum(slope[:-1], slope[1:]), np.maximum(slope[:-1], slope[1:])
    if np.any(steps < 0.99 * low) or np.any(steps > 1.01 * high):
        raise ValidationError(f"{name}_slope is not the slope of {name}")


def _check_ages(p: LifeCycleProblem, spare: float) -> None:
    """Income, chances and survival; ``spare`` is what the poorest can spend besides income."""
    s = check_array(p.survival, "survival", ndim=1)
    H = s.size
    if H < 1 or np.any(s < 0.0) or np.any(s > 1.0) or s[-1] != 0.0:
        raise ValidationError("survival needs chances in [0, 1], and 0 at the last age")
    if not (len(p.income) == len(p.shock_weights) == H and len(p.transitions) == H - 1):
        raise ValidationError("give income and shock_weights per age and transitions between ages")
    for h in range(H):
        y = check_array(p.income[h], f"income[{h}]", ndim=2)
        w = check_array(p.shock_weights[h], f"shock_weights[{h}]", ndim=1)
        if y.size == 0:
            raise ValidationError(f"income[{h}] is empty")
        if y.shape[1] != w.size or np.any(w < 0.0) or abs(w.sum() - 1.0) > 1e-9:
            raise ValidationError(f"shock_weights[{h}] must be chances, one per column of income")
        if not spare + float(np.min(y)) > 0.0:
            raise ValidationError(f"the poorest household cannot consume at age {h}")
        if h < H - 1:
            P = check_array(p.transitions[h], f"transitions[{h}]", ndim=2)
            if P.shape != (y.shape[0], np.shape(p.income[h + 1])[0]):
                raise ValidationError(f"transitions[{h}] does not match the states of income")
            if np.any(P < 0.0) or np.any(np.abs(P.sum(1) - 1.0) > 1e-9):
                raise ValidationError(f"the rows of transitions[{h}] must be chances that sum to 1")


def solve_life_cycle(problem: LifeCycleProblem) -> LifeCycleSolution:
    """Solve the household's problem from the last age back to the first."""
    p = problem
    a, r, keep, keep_slope = _validated(p)
    sigma, n_a, H = float(p.risk_aversion), a.size, len(p.income)

    def u(c: Array) -> Array:
        out = np.log(c) if sigma == 1.0 else c ** (1.0 - sigma) / (1.0 - sigma)
        return np.asarray(out, dtype=np.float64)

    if p.bequest_weight > 0.0:
        joy = p.bequest_weight * u(keep + p.bequest_shift)
        joy_slope = p.bequest_weight * (keep + p.bequest_shift) ** -sigma * keep_slope
    else:
        joy, joy_slope = np.zeros(n_a), np.zeros(n_a)

    savings: list[Array] = []
    consumption: list[Array] = []
    value: list[Array] = []
    V = dV = np.zeros((n_a, 1))
    for h in range(H - 1, -1, -1):
        y, w = np.asarray(p.income[h], np.float64), np.asarray(p.shock_weights[h], np.float64)
        n_e, n_k = y.shape
        cash = r[:, None, None] + y[None]
        weight = 1.0 if p.wealth_in_utility else 1.0 - float(p.survival[h])
        gain = np.repeat(weight * joy_slope[:, None], n_e, axis=1)
        later = np.repeat(weight * joy[:, None], n_e, axis=1)
        if p.survival[h] > 0.0:
            P, patience = np.asarray(p.transitions[h], np.float64), p.beta * float(p.survival[h])
            gain += patience * (dV @ P.T)
            later += patience * (V @ P.T)
        if np.any(gain > 0.0):
            # cash on hand at which saving a[i] is exactly right
            with np.errstate(divide="ignore", over="ignore"):
                knots = gain ** (-1.0 / sigma) + a[:, None]
            if not np.all(np.isfinite(knots)):
                raise ValidationError(
                    "marginal utility is too small to compute at the top of the asset grid: use "
                    "lower risk aversion or a shorter grid"
                )
            if np.any(np.diff(knots, axis=0) <= 0.0):
                raise ValidationError(
                    "the gain from saving must fall with assets: check that taxes do not become "
                    "lighter as assets rise"
                )
            query = cash.transpose(1, 0, 2).reshape(n_e, n_a * n_k)
            grid = np.broadcast_to(a, (n_e, n_a))
            a_next = linear_interp_columns(query, knots.T, grid, extrapolate="linear", check=False)
            a_next = np.maximum(a_next, a[0])
            a_next = a_next.reshape(n_e, n_a, n_k).transpose(1, 0, 2)
        else:
            a_next = np.full(cash.shape, a[0])
        c = cash - a_next
        ahead = linear_interp_columns(
            a_next.transpose(1, 0, 2).reshape(n_e, -1),
            np.broadcast_to(a, (n_e, n_a)),
            later.T,
            extrapolate="linear",
        )
        V = (u(c) + ahead.reshape(n_e, n_a, n_k).transpose(1, 0, 2)) @ w
        dV = np.asarray(p.resources_slope, np.float64)[:, None] * (c**-sigma @ w)
        savings.append(np.asarray(a_next, np.float64))
        consumption.append(c)
        value.append(V)
    return LifeCycleSolution(p, savings[::-1], consumption[::-1], value[::-1])
