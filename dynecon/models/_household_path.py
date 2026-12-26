"""Household choices and the wealth distribution along a known path of prices.

Economics note:
After a one-off surprise households know every future price. Their choices follow backwards from
the final steady state, and the cross-section then follows forwards from the initial one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from dynecon.core.solution import Solution
from dynecon.numerics._dispatch import resolve_backend
from dynecon.simulation.distribution import lottery_step
from dynecon.solvers.egm import egm_step

__all__ = ["household_path"]

Array = npt.NDArray[np.float64]


def household_path(
    end: Solution, gross: Array, income: Array, gross_end: float, mu: Array
) -> tuple[list[tuple[Array, Array]], Array, Array, float]:
    """Policies ``(c, a')`` per period, mean assets held after each, mean consumption, and the
    largest mass at the top of the grid.

    ``end`` solves the household problem of the final steady state, whose gross return is
    ``gross_end``. ``gross[t]`` is the return on assets in period ``t`` after tax and
    ``income[t]`` the other income in each shock state; ``mu`` is the initial distribution on the
    grid of ``end``.
    """
    assert end.model is not None
    model, prob = end.model, end.model.problem
    p: Any = model.p
    a = model.grids[prob.asset]  # type: ignore[union-attr]
    shock = model.shock_process(prob.shock)  # type: ignore[union-attr]
    beta = model.parameters.values[prob.discount]  # type: ignore[union-attr]
    _, lottery = resolve_backend("distribution_lottery", backend=None)
    n_t = gross.shape[0]
    policy: list[Any] = [None] * n_t
    c_next, gross_next = end.policy[prob.control], gross_end  # type: ignore[union-attr]
    for t in range(n_t - 1, -1, -1):
        cash = gross[t] * a[:, None] + income[t][None, :]
        c_next = egm_step(c_next, prob, p, beta, a, shock.P, np.full(cash.shape, gross_next), cash)  # type: ignore[arg-type]
        policy[t] = (c_next, cash - c_next)
        gross_next = float(gross[t])
    held, cons, top = np.empty(n_t), np.empty(n_t), 0.0
    for t, (c, a_next) in enumerate(policy):
        cons[t] = np.sum(mu * c)
        mu = lottery_step(mu, a, a_next, shock.P, lottery)
        held[t] = np.sum(mu * a[:, None])
        top = max(top, float(mu[-1].sum()))
    return policy, held, cons, top
