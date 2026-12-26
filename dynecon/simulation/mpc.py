"""Marginal propensities to consume (MPC) out of a one-time windfall.

Economics note:
The response of spending to a transfer depends on how many households are at or near the
borrowing limit. Away from it consumption is almost linear in wealth and the MPC is close to the
small perfect-foresight value; at it an extra unit of cash is spent at once. Definitions follow
Kaplan and Violante (2022, NBER WP 30013), section 2.1 and Appendix D.
"""

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import GridWarning, ValidationError
from dynecon.core.solution import Solution
from dynecon.model.problems import SavingProblem
from dynecon.numerics._dispatch import resolve_backend
from dynecon.numerics.interpolation import linear_interp_columns
from dynecon.simulation.distribution import (
    TOP_MASS_WARN,
    _parts,
    aggregate,
    iterate_distribution,
    lottery_step,
    survival_rate,
)
from dynecon.solvers.egm import egm_step
from dynecon.utils.validation import check_array, check_finite, check_int

__all__ = ["average_mpc", "hand_to_mouth_share", "mpc"]

Array = npt.NDArray[np.float64]


def _policies(solution: Solution) -> tuple[SavingProblem, Array, Array]:
    """The problem, consumption and cash on hand on the (asset, shock) grid."""
    _, a_next, _ = _parts(solution)
    assert solution.model is not None and isinstance(solution.model.problem, SavingProblem)
    prob = solution.model.problem
    if prob.chooses_hours:
        raise ValidationError("spending responses do not support a labour choice yet")
    c = solution.policy[prob.control]
    return prob, c, c + a_next  # the budget constraint; VFI solutions do not store cash on hand


def _weights(mu: Array, shape: tuple[int, ...]) -> Array:
    m = check_array(mu, "mu", shape=shape)
    if np.any(m < 0.0) or not np.sum(m) > 0.0:
        raise ValidationError("mu must be non-negative with a positive sum")
    m = m / np.max(m)  # so that the sum cannot overflow
    return np.asarray(m / np.sum(m), dtype=np.float64)


def _gross_return(solution: Solution, prob: SavingProblem) -> Array:
    model = solution.model
    assert model is not None
    if prob.marginal_return is None:
        raise ValidationError("this needs a problem with marginal_return")
    a = solution.grids[prob.asset][:, None]
    z = model.shock_process(prob.shock).values[None, :]
    shape = solution.policy[prob.control].shape
    return np.broadcast_to(np.asarray(prob.marginal_return(a, z, model.p), dtype=np.float64), shape)


def _consumption_at(solution: Solution, cash: Array) -> Array:
    """Consumption at ``cash`` on hand, one column of increasing values per shock state."""
    a, _, P = _parts(solution)
    prob, c, m = _policies(solution)
    model = solution.model
    assert model is not None
    if "cash_on_hand" in solution.policy:
        # Interpolating between asset nodes would smear the kink where the borrowing limit stops
        # binding over a whole cell, right where most of the MPC comes from. One EGM step has
        # that kink as a knot.
        beta = model.parameters.values[prob.discount]
        gross = _gross_return(solution, prob)
        return egm_step(c, prob, model.p, beta, a, P, gross, cash)
    out = linear_interp_columns(cash.T, m.T, c.T, extrapolate="linear").T
    # The extrapolation below the grid ignores the borrowing limit.
    return np.asarray(np.minimum(out, cash - a[0]), dtype=np.float64)


def _with_and_without(solution: Solution, windfall: float) -> tuple[Array, Array, Array, float]:
    """Cash on hand, consumption without and with the windfall, and the windfall."""
    x = check_finite(windfall, "windfall")
    a, _, _ = _parts(solution)
    _, _, m = _policies(solution)
    if abs(x) <= 1e-12 * float(np.max(np.abs(m))):
        raise ValidationError(f"windfall must be non-zero and not lost to rounding, got {x}")
    room = float(np.min(m)) - float(a[0])
    if x <= -room:
        raise ValidationError(
            f"a loss of {-x} leaves the poorest household no positive consumption at the "
            f"borrowing limit; it must be smaller than {room:.6g}"
        )
    # Both sides use the same rule, so the solver's remaining error cancels in the difference.
    return m, _consumption_at(solution, m), _consumption_at(solution, m + x), x


def mpc(solution: Solution, windfall: float) -> Array:
    """Share of an unexpected ``windfall`` spent on impact, per (asset, shock) state.

    ``(c(m + x, z) - c(m, z)) / x`` with ``m`` cash on hand and ``x`` the windfall in the model's
    units. It is received as cash today, after interest is paid, so it earns interest only once
    saved. (The paper's equation 2 adds ``x`` to assets before interest, which is worth ``R x``
    of cash: ``R * mpc(solution, R * x)`` in this notation.)

    Consumption is linear in cash on hand between the endogenous grid points of an EGM step and
    beyond the last one; below the first one the borrowing limit binds and the household consumes
    all cash above the limit, so the MPC there is exactly one. ``x < 0`` is a loss. One that
    leaves any grid state without positive consumption at the borrowing limit raises
    ``ValidationError``.

    VFI solutions are interpolated between asset nodes instead. They restrict savings to those
    nodes, so consumption moves in steps and the MPC out of a small windfall is erratic, even
    outside [0, 1]; prefer an EGM solution.
    """
    _, c, c_x, x = _with_and_without(solution, windfall)
    return np.asarray((c_x - c) / x, dtype=np.float64)


def average_mpc(
    solution: Solution, mu: Array, windfall: float, horizon: int = 1, survival: float | None = None
) -> float:
    """Population-average share of ``windfall`` spent within ``horizon`` periods.

    ``horizon=1`` is the impact period alone, the ``mu``-weighted mean of :func:`mpc`; in a
    quarterly model ``horizon=4`` is the annual MPC. Later periods add the difference in mean
    consumption between the population with and without the windfall. ``mu`` is the mass over
    (asset, shock) states when the windfall arrives and is normalised to sum to one.

    ``survival`` is the probability of living from one period to the next (default: the model's own,
    or 1 if it has none). A recipient who dies
    spends nothing more, and whoever replaces them starts with the same assets with or without
    the windfall, so period ``t`` counts with weight ``survival**t``. The solution's discount
    factor must already include mortality; it is not adjusted here.

    Spending is not discounted, so with a positive interest rate the share can exceed one at long
    horizons: it is the present value of spending that adds up to the windfall. Savings above the
    asset grid are cut to its last node, as in the histogram method, which understates later
    spending; a ``GridWarning`` is raised when more than 1% of households are affected.
    """
    n = check_int(horizon, "horizon", 1, 10**6)
    s = survival_rate(solution) if survival is None else check_finite(survival, "survival")
    if not 0.0 < s <= 1.0:
        raise ValidationError(f"survival must lie in (0, 1], got {s}")
    m, c, c_x, x = _with_and_without(solution, windfall)
    weights = _weights(mu, c.shape)
    total = aggregate(weights, (c_x - c) / x)
    if n == 1:
        return total

    a, _, P = _parts(solution)
    a_next_x = m + x - c_x
    if (above := float(np.sum(weights[a_next_x > a[-1] + 1e-9]))) > TOP_MASS_WARN:
        warnings.warn(
            f"{above:.1%} of households save beyond the asset grid after the windfall, so later "
            "spending is understated. Raise a_max.",
            GridWarning,
            stacklevel=2,
        )
    _, lottery = resolve_backend("distribution_lottery")
    # The histogram step is linear in mass, so the gap between the two populations is propagated.
    gap = lottery_step(weights, a, a_next_x, P, lottery) - lottery_step(
        weights, a, m - c, P, lottery
    )
    for t in range(1, n):
        total += s**t * aggregate(gap, c) / x
        if t < n - 1:
            gap = iterate_distribution(gap, solution)
    return total


def hand_to_mouth_share(solution: Solution, mu: Array, income_fraction: float) -> float:
    """Share of households whose assets are below ``income_fraction`` of the period's income.

    The usual definition is wealth below half of *monthly* income: ``income_fraction`` is 1/6 in
    a quarterly model and 1/24 in an annual one. It has no default because a solution does not
    know its period length. Wealth is the asset held at the start of the period, before interest.
    Income is cash on hand less the gross return on assets, ``m - R(a, z) a``, which is labour
    income in the consumption-savings, Huggett and Aiyagari models.

    The histogram puts mass on grid nodes only, so a node counts in full when it lies strictly
    below its state's threshold and not at all otherwise. The share is therefore accurate to the
    mass of one grid cell; use a grid that is dense near the borrowing limit.
    """
    frac = check_finite(income_fraction, "income_fraction", positive=True)
    prob, _, m = _policies(solution)
    weights = _weights(mu, m.shape)
    a = solution.grids[prob.asset][:, None]
    income = m - _gross_return(solution, prob) * a
    return aggregate(weights, a < frac * income)
