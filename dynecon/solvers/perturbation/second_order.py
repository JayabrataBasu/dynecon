"""Second-order perturbation (Schmitt-Grohe and Uribe 2004) with pruned simulation.

Economics note:
A first-order solution is certainty equivalent: risk changes neither policies nor means. The
second-order terms add curvature and a constant that depends on the shock variance, so they
capture precautionary behaviour and the gap between average outcomes and the steady state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import ValidationError
from dynecon.model.problems import DSGEProblem, Vars
from dynecon.solvers.perturbation.analysis import PerturbationSolution
from dynecon.solvers.perturbation.steady_state import linearize
from dynecon.utils.rng import as_generator
from dynecon.utils.validation import check_finite, check_int

__all__ = ["SecondOrderSolution", "second_order", "simulate_pruned"]

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SecondOrderSolution:
    """Deviations ``y = C x + (G[x, x] + g) / 2``, ``x' = P x + (H[x, x] + h) / 2 + Sigma e'``.

    ``C``, ``P`` and ``Sigma`` come from ``first``; ``G`` has shape ``(n_y, n_x, n_x)`` (zero for
    the states, which come first) and ``H`` ``(n_x, n_x, n_x)``. ``g`` and ``h`` are the risk
    corrections and already include the shock variance.
    """

    first: PerturbationSolution
    G: Array
    H: Array
    g: Array
    h: Array

    @property
    def mean(self) -> dict[str, float]:
        """Unconditional mean of each variable's deviation (zero at first order)."""
        from scipy.linalg import solve_discrete_lyapunov

        P, S, C = self.first.P, self.first.Sigma, self.first.observation_matrix
        cov = solve_discrete_lyapunov(P, S @ S.T)
        x = np.linalg.solve(np.eye(len(P)) - P, (np.tensordot(self.H, cov) + self.h) / 2.0)
        y = C @ x + (np.tensordot(self.G, cov) + self.g) / 2.0
        return dict(zip(self.first.variables, y.tolist(), strict=True))


def second_order(solution: PerturbationSolution, *, fd_eps: float = 3e-4) -> SecondOrderSolution:
    """Add the second-order terms to a first-order ``solution`` of a ``dsge`` problem.

    ``fd_eps`` is the step of the central second differences of the model equations.
    """
    from scipy.linalg import schur

    fd_eps = check_finite(fd_eps, "fd_eps", positive=True)
    model = getattr(solution, "model", None)
    if not isinstance(solution, PerturbationSolution) or model is None:
        raise ValidationError("second_order needs the solution of a 'dsge' problem")
    prob, p, y_ss = model.problem, model.p, solution.steady_state
    assert isinstance(prob, DSGEProblem)
    names, n, n_x = prob.variables, len(prob.variables), len(prob.states)
    P, S, C = solution.P, solution.Sigma, solution.observation_matrix
    log_mask = np.array([v in prob.log_variables for v in names])

    def f(w: Array) -> Array:  # equations at the deviations w = (next period, today)
        yp, y = (np.where(log_mask, y_ss * np.exp(d), y_ss + d) for d in (w[:n], w[n:]))
        return np.asarray(prob.equations(Vars(names, yp), Vars(names, y), p), dtype=np.float64)

    def curvature(W: Array) -> Array:
        """``f''[W_i, W_j]`` for every pair of columns, shape ``(n, k, k)``."""
        k = W.shape[1]
        scale = np.maximum(np.max(np.abs(W), axis=0), 1e-300)
        D = fd_eps * W / scale
        out = np.empty((n, k, k))
        for i in range(k):
            for j in range(i + 1):
                a, b = D[:, i], D[:, j]
                d2 = f(a + b) - f(a - b) - f(b - a) + f(-a - b)
                out[:, i, j] = out[:, j, i] = d2 * (scale[i] * scale[j] / (4.0 * fd_eps**2))
        return out

    A, B, _ = linearize(prob, p, y_ss)
    on_h = A @ C  # coefficient of x'
    M1 = np.hstack([np.zeros((n, n_x)), A[:, n_x:]])
    M2 = np.hstack([on_h, -B[:, n_x:]])
    Q = curvature(np.vstack([C @ P, C])).reshape(n, -1)
    # M1 Z (P x P) + M2 Z = -Q for Z = [H; G_controls], column by column in the Schur basis of P
    T, U = schur(P.astype(np.complex128), output="complex")
    TT, UU = np.kron(T, T), np.kron(U, U)
    rhs = -Q @ UU
    Z = np.zeros((n, n_x**2), dtype=np.complex128)
    try:
        for j in range(n_x**2):
            Z[:, j] = np.linalg.solve(M1 * TT[j, j] + M2, rhs[:, j] - M1 @ (Z[:, :j] @ TT[:j, j]))
        terms = np.real(Z @ UU.conj().T).reshape(n, n_x, n_x)
        H, G = terms[:n_x], np.concatenate([np.zeros((n_x, n_x, n_x)), terms[n_x:]])
        risk = A @ np.tensordot(G, S @ S.T)
        risk += np.einsum("ijj->i", curvature(np.vstack([C @ S, np.zeros((n, S.shape[1]))])))
        const = np.linalg.solve(M1 + M2, -risk)
    except np.linalg.LinAlgError as exc:
        raise ValidationError("the second-order system is singular") from exc
    g = np.concatenate([np.zeros(n_x), const[n_x:]])
    if not all(np.isfinite(m).all() for m in (G, H, g, const)):
        raise ValidationError("the second-order terms are not finite")
    return SecondOrderSolution(solution, G, H, g, const[:n_x])


def simulate_pruned(
    solution: SecondOrderSolution,
    n_periods: int,
    *,
    burn_in: int = 200,
    rng: np.random.Generator | int | None = None,
) -> dict[str, Array]:
    """One simulated path per variable, as deviations from the steady state.

    Pruning (Kim, Kim, Schaumburg and Sims 2008) feeds only first-order states into the
    quadratic terms, so paths cannot explode when the first-order solution is stable.
    """
    if not isinstance(solution, SecondOrderSolution):
        raise ValidationError("simulate_pruned needs the result of second_order")
    n_periods, burn_in = check_int(n_periods, "n_periods", 1), check_int(burn_in, "burn_in", 0)
    first = solution.first
    P, S, C = first.P, first.Sigma, first.observation_matrix
    eps = as_generator(rng).standard_normal((burn_in + n_periods, S.shape[1]))
    x1, x2 = np.zeros(len(P)), np.zeros(len(P))
    out = np.empty((burn_in + n_periods, len(C)))
    for t, e in enumerate(eps):
        x2 = P @ x2 + (solution.H @ x1 @ x1 + solution.h) / 2.0
        x1 = P @ x1 + S @ e
        out[t] = C @ (x1 + x2) + (solution.G @ x1 @ x1 + solution.g) / 2.0
    return {name: out[burn_in:, i] for i, name in enumerate(first.variables)}
