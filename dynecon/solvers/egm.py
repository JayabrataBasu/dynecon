"""Endogenous grid method (Carroll 2006) for ``saving`` problems.

Economics note:
EGM inverts the Euler equation on a grid of end-of-period assets, so the optimal
consumption for each level of cash-on-hand is recovered in closed form with no root
finding. A constrained segment (consume everything above the borrowing limit) handles
the borrowing constraint.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import (
    ConvergenceWarning,
    DyneconError,
    GridWarning,
    ModelSpecificationError,
    ValidationError,
)
from dynecon.core.solution import Solution
from dynecon.model.compiled import CompiledModel
from dynecon.model.problems import SavingProblem
from dynecon.numerics._dispatch import resolve_backend
from dynecon.numerics.fixedpoint import fixed_point
from dynecon.numerics.interpolation import linear_interp_columns
from dynecon.solvers.diagnostics import euler_errors, policy_monotone_in_assets
from dynecon.solvers.registry import SOLVERS, resolve_config
from dynecon.utils.provenance import collect_provenance
from dynecon.utils.validation import check_finite, check_int

__all__ = ["EGMConfig", "solve_egm"]

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class EGMConfig:
    """Options of :func:`solve_egm`; the single source of EGM option names and defaults."""

    tol: float = 1e-10
    max_iter: int = 10000
    damping: float = 1.0
    anderson: int = 5  # extrapolation memory; 0 = plain iteration (forced off when damping < 1)

    def __post_init__(self) -> None:
        check_finite(self.tol, "tol", positive=True)
        check_int(self.max_iter, "max_iter", 1)
        check_int(self.anderson, "anderson", 0)
        if not 0.0 < check_finite(self.damping, "damping") <= 1.0:
            raise ValidationError("damping must lie in (0, 1]")


def _require_egm(model: CompiledModel) -> SavingProblem:
    prob = model.problem
    if not isinstance(prob, SavingProblem):
        raise ValidationError("EGM needs a 'saving' problem")
    if not prob.supports_egm:
        raise ValidationError(
            "EGM needs marginal_utility, inverse_marginal_utility and marginal_return; "
            "use method='vfi'"
        )
    return prob


def egm_step(
    c_next: Array,
    prob: SavingProblem,
    p: Any,
    beta: float,
    a: Array,
    P: Array,
    gross_next: Array,
    m_grid: Array,
    backend: str | None = None,
    wage: Array | None = None,
    c_limit: Array | None = None,
) -> Array:
    """Consumption on the grid today, given consumption and the gross return next period.

    With a labour choice ``m_grid`` is cash before labour income, ``wage`` the net wage today per
    shock state and ``c_limit`` the output of :func:`constrained_consumption` for the two.
    """
    mu_fn, inv_mu_fn = prob.marginal_utility, prob.inverse_marginal_utility
    assert mu_fn is not None and inv_mu_fn is not None
    w = () if wage is None else (wage,)  # extra argument when households choose hours
    mu_next = np.asarray(mu_fn(c_next, *w, p))  # u'(c(a'_k, z'_j)) on the grid
    rhs = beta * ((gross_next * mu_next) @ P.T)  # [k, j]
    c_end = np.asarray(inv_mu_fn(rhs, *w, p), dtype=np.float64)
    m_end = c_end + a[:, None]
    if prob.hours is not None:
        assert wage is not None and c_limit is not None
        m_end = m_end - wage * np.asarray(prob.hours(c_end, wage, p))
    if np.any(np.diff(m_end, axis=0) <= 0.0):
        raise ModelSpecificationError(
            "endogenous grid is not monotone; the problem is non-concave, use method='vfi'"
        )
    if c_limit is not None:  # the constrained segment is not linear in cash, but known exactly
        free: Array = linear_interp_columns(
            m_grid.T, m_end.T, c_end.T, extrapolate="linear", backend=backend, check=False
        ).T
        return np.asarray(np.where(m_grid < m_end[0], c_limit, free), dtype=np.float64)
    constrained = m_grid[0] < m_end[0]  # per shock state: the borrowing constraint binds
    x0 = np.where(constrained, m_grid[0], m_end[0] - 1.0)
    f0 = np.where(constrained, m_grid[0] - a[0], c_end[0] - 1.0)
    xk = np.vstack([x0[None, :], m_end])
    fk = np.vstack([f0[None, :], c_end])
    out: Array = linear_interp_columns(
        m_grid.T, xk.T, fk.T, extrapolate="linear", backend=backend, check=False
    ).T
    return out


def constrained_consumption(
    prob: SavingProblem, p: Any, cash: Array, wage: Array, a_min: float
) -> Array:
    """Consumption of a household that chooses hours and leaves with ``a_min``.

    Solves ``c - w h(c, w) = cash - a_min``, whose left side rises with ``c``, by bisection in logs.
    """
    assert prob.hours is not None
    hours, x = prob.hours, cash - a_min

    def gap(c: Array) -> Array:
        out: Array = c - wage * np.asarray(hours(c, wage, p)) - x
        return out

    hi = np.maximum(1.0, x + wage * np.asarray(hours(np.ones_like(x), wage, p)))
    lo = hi.copy()
    for _ in range(200):
        above = gap(lo) > 0.0
        if not above.any():
            break
        lo = np.where(above, 0.1 * lo, lo)
    else:
        raise ModelSpecificationError(
            "some state has no positive consumption at the borrowing limit, whatever the hours"
        )
    for _ in range(70):
        mid = np.sqrt(lo * hi)
        above = gap(mid) > 0.0
        lo, hi = np.where(above, lo, mid), np.where(above, mid, hi)
    return np.asarray(np.sqrt(lo * hi), dtype=np.float64)


def _labour_terms(
    prob: SavingProblem, p: Any, z: Array, cash: Array, a_min: float
) -> tuple[Array | None, Array | None]:
    """Net wage per shock state and consumption at the borrowing limit (None with fixed hours)."""
    if prob.net_wage is None:
        return None, None
    wage = np.broadcast_to(
        np.asarray(prob.net_wage(z[None, :], p), dtype=np.float64), (1, z.shape[0])
    )
    return wage, constrained_consumption(prob, p, cash, wage, a_min)


def solve_egm(
    model: CompiledModel,
    *,
    backend: str | None = None,
    initial: Array | None = None,
    **options: Any,
) -> Solution:
    """Solve a ``saving`` problem by EGM (see :class:`EGMConfig` for options).

    ``initial`` optionally warm-starts the consumption iterate (used when re-solving at a
    nearby price); it is ignored if its shape does not match the grids.
    """
    cfg = resolve_config(EGMConfig, options)
    prob = _require_egm(model)
    assert prob.marginal_return is not None
    t0 = perf_counter()
    p = model.p
    a = model.grids[prob.asset]
    shock = model.shock_process(prob.shock)
    z, P = shock.values, shock.P
    n_a, n_z = a.shape[0], z.shape[0]
    beta = model.parameters.values[prob.discount]
    a_min = a[0]
    backend_used, _ = resolve_backend("linear_interp_1d", backend=backend)

    m_grid = np.broadcast_to(
        np.asarray(prob.resources(a[:, None], z[None, :], p)), (n_a, n_z)
    ).copy()
    if np.any(np.diff(m_grid, axis=0) <= 0.0):
        raise ModelSpecificationError(
            "resources must be strictly increasing in assets for every shock state"
        )
    gross = np.broadcast_to(np.asarray(prob.marginal_return(a[:, None], z[None, :], p)), (n_a, n_z))
    if beta * float(np.min(gross[-1])) >= 1.0:
        warnings.warn(
            "beta * (marginal return) >= 1 at the top of the asset grid in every shock state: "
            "the household saves without bound, no stationary distribution exists and the "
            "solution depends on the grid ceiling",
            GridWarning,
            stacklevel=2,
        )

    wage, c_limit = _labour_terms(prob, p, z, m_grid, a_min)
    C0 = np.maximum(m_grid - a_min, 1e-8) if c_limit is None else c_limit

    def operator(C: Array) -> Array:
        return egm_step(C, prob, p, beta, a, P, gross, m_grid, backend, wage, c_limit)

    if initial is not None and np.shape(initial) == C0.shape and np.all(np.asarray(initial) > 0):
        C0 = np.array(initial, dtype=np.float64)

    def run(m: int) -> Any:
        return fixed_point(
            operator,
            C0,
            tol=cfg.tol,
            max_iter=cfg.max_iter,
            damping=cfg.damping,
            anderson=m,
            lower=1e-8,
            name="egm",
        )

    accel = cfg.anderson if cfg.damping == 1.0 else 0
    with warnings.catch_warnings():
        warnings.simplefilter("error" if accel else "default", ConvergenceWarning)
        if accel:
            warnings.simplefilter("ignore", RuntimeWarning)  # garbage trial iterates
        try:
            res = run(accel)
        except (DyneconError, ConvergenceWarning, np.linalg.LinAlgError):
            if not accel:
                raise
            res = None
    if res is None or not np.isfinite(res.x).all():
        res = run(0)  # acceleration is an optimisation only: the plain iteration is the fallback
    cons = res.x
    labour: dict[str, Array] = {}
    if prob.hours is not None and wage is not None:
        labour["hours"] = np.asarray(prob.hours(cons, wage, p), dtype=np.float64)
        m_grid = m_grid + wage * labour["hours"]
    a_next = m_grid - cons
    sol = Solution(
        method="egm",
        converged=res.converged,
        iterations=res.iterations,
        residual=res.residual,
        elapsed=perf_counter() - t0,
        backend=backend_used,
        model_name=model.name,
        params=model.parameters.values,
        grids={prob.asset: a, **({prob.shock: z} if prob.shock else {})},
        policy={prob.control: cons, f"{prob.asset}_next": a_next, "cash_on_hand": m_grid, **labour},
        value=None,
        diagnostics={
            "monotone_policy": policy_monotone_in_assets(a_next),
            "max_feasibility_violation": float(max(0.0, -np.min(cons))),
            "n_binding": float(np.mean(a_next <= a_min + 1e-10)),
            "residual_history": list(res.history),
        },
        metadata={
            "fingerprint": model.fingerprint(),
            "provenance": collect_provenance(),
            "config": cfg,
        },
        model=model,
    )
    err = euler_errors(sol)
    if err.size:
        sol.diagnostics["euler_error_max"] = float(np.max(err))
        sol.diagnostics["euler_error_mean"] = float(np.mean(err))
    return sol


SOLVERS["egm"] = solve_egm
