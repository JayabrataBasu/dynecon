"""Kalman filter for linear-Gaussian state-space models and DSGE likelihoods.

Economics note:
A first-order DSGE solution is a linear state-space model; the Kalman filter delivers its
exact Gaussian likelihood, which makes likelihood-based estimation of DSGE models possible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import ValidationError
from dynecon.solvers.lq import solve_discrete_riccati
from dynecon.solvers.perturbation.analysis import PerturbationSolution
from dynecon.utils.validation import check_array

__all__ = [
    "KalmanResult",
    "SmootherResult",
    "kalman_filter",
    "kalman_smoother",
    "kalman_stationary",
    "loglik_state_space",
]

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class KalmanResult:
    """Output of :func:`kalman_filter`.

    ``predicted_state[t]`` / ``predicted_cov[t]`` are ``a_{t|t-1}``, ``P_{t|t-1}``;
    ``filtered_state[t]`` is ``a_{t|t}``; ``gains[t]`` the Kalman gain (zeros if unobserved).
    """

    loglik: float
    predicted_state: Array
    predicted_cov: Array
    filtered_state: Array
    gains: Array
    n_obs_used: int


def kalman_filter(
    y: npt.ArrayLike,
    Z: Array,
    H: Array,
    T: Array,
    Q: Array,
    a0: Array,
    P0: Array,
) -> KalmanResult:
    """Filter ``y = Z a + e``, ``a' = T a + eta`` with ``e ~ N(0, H)``, ``eta ~ N(0, Q)``.

    ``y`` has shape ``(n_periods, n_obs)``; NaN entries are treated as missing and skipped
    (the corresponding rows of ``Z`` and ``H`` are dropped for that period).
    """
    obs = check_array(y, "y", finite=False)  # NaN marks a missing observation
    if obs.ndim == 1:
        obs = obs[:, None]
    if obs.ndim != 2 or np.isinf(obs).any():
        raise ValidationError("y must be a (periods, observables) array without infinities")
    n_t, n_y = obs.shape
    names = ("Z", "H", "T", "Q", "a0", "P0")
    mats = (Z, H, T, Q, a0, P0)
    Z, H, T, Q, a0, P0 = (check_array(m, nm) for m, nm in zip(mats, names, strict=True))
    n_a = T.shape[0] if T.ndim else 0
    if Z.shape != (n_y, n_a) or H.shape != (n_y, n_y) or Q.shape != (n_a, n_a):
        raise ValidationError("inconsistent state-space matrix shapes")
    a, P = np.array(a0, dtype=np.float64), np.array(P0, dtype=np.float64)
    pred_a = np.empty((n_t, n_a))
    pred_P = np.empty((n_t, n_a, n_a))
    filt_a = np.empty((n_t, n_a))
    gains = np.zeros((n_t, n_a, n_y))
    loglik, used = 0.0, 0
    steady: tuple[Array, Array, float] | None = None  # (K, F^-1, log|F|) once P has converged
    const = n_y * np.log(2 * np.pi)
    for t in range(n_t):
        pred_a[t], pred_P[t] = a, P
        idx = np.flatnonzero(~np.isnan(obs[t]))
        if steady is not None and idx.size == n_y:  # time-invariant system, full data: P is fixed
            K, Finv, logdet = steady
            v = obs[t] - Z @ a
            loglik += -0.5 * (const + logdet + v @ Finv @ v)
            used += n_y
            gains[t] = K
            a_f = a + K @ v
            filt_a[t] = a_f
            a = T @ a_f
            continue
        steady = None  # a gap makes P move again; settle detection restarts
        if idx.size:
            Zt, Ht = Z[idx], H[np.ix_(idx, idx)]
            v = obs[t, idx] - Zt @ a
            F = Zt @ P @ Zt.T + Ht
            if not np.isfinite(F).all():
                raise ValidationError("innovation covariance is not finite (badly scaled system)")
            sign, logdet = np.linalg.slogdet(F)
            if sign <= 0:
                raise ValidationError("innovation covariance is not positive definite")
            try:
                Finv = np.asarray(np.linalg.inv(F), dtype=np.float64)
            except np.linalg.LinAlgError as exc:  # slogdet and inv can disagree (platform LAPACK)
                raise ValidationError("innovation covariance is singular (badly scaled)") from exc
            loglik += -0.5 * (idx.size * np.log(2 * np.pi) + logdet + v @ Finv @ v)
            used += idx.size
            K = P @ Zt.T @ Finv
            gains[t][:, idx] = K
            a_f = a + K @ v
            P_f = P - K @ Zt @ P
        else:
            a_f, P_f = a, P
        filt_a[t] = a_f
        a, P_new = T @ a_f, T @ P_f @ T.T + Q
        P_new = 0.5 * (P_new + P_new.T)
        if idx.size == n_y and np.max(np.abs(P_new - P)) <= 1e-13 * max(1.0, np.max(np.abs(P))):
            steady = (K, Finv, float(logdet))
        P = P_new
    if not all(np.isfinite(m).all() for m in (loglik, pred_a, pred_P, filt_a, gains)):
        raise ValidationError("the filter produced non-finite values: the system is badly scaled")
    return KalmanResult(float(loglik), pred_a, pred_P, filt_a, gains, used)


@dataclass(frozen=True)
class SmootherResult:
    """Output of :func:`kalman_smoother`: ``a_{t|T}`` and ``P_{t|T}`` given all observations."""

    smoothed_state: Array
    smoothed_cov: Array
    filtered: KalmanResult


def kalman_smoother(
    y: npt.ArrayLike, Z: Array, H: Array, T: Array, Q: Array, a0: Array, P0: Array
) -> SmootherResult:
    """Fixed-interval (Rauch-Tung-Striebel) smoother: state estimates using the whole sample.

    Runs :func:`kalman_filter` (same arguments, missing data allowed) and then the backward
    recursion ``a_{t|T} = a_{t|t} + J_t (a_{t+1|T} - a_{t+1|t})`` with
    ``J_t = P_{t|t} T' P_{t+1|t}^+``. The pseudo-inverse keeps it defined when the state noise is
    rank deficient, as in a DSGE state vector with fewer shocks than states.
    """
    res = kalman_filter(y, Z, H, T, Q, a0, P0)
    Zm, Tm = np.asarray(Z, dtype=np.float64), np.asarray(T, dtype=np.float64)
    n_t = res.predicted_state.shape[0]
    filt_P = res.predicted_cov - np.einsum("tij,jk,tkl->til", res.gains, Zm, res.predicted_cov)
    a_s, P_s = res.filtered_state.copy(), filt_P.copy()
    for t in range(n_t - 2, -1, -1):
        J = filt_P[t] @ Tm.T @ np.linalg.pinv(res.predicted_cov[t + 1])
        a_s[t] = res.filtered_state[t] + J @ (a_s[t + 1] - res.predicted_state[t + 1])
        P_s[t] = filt_P[t] + J @ (P_s[t + 1] - res.predicted_cov[t + 1]) @ J.T
        P_s[t] = 0.5 * (P_s[t] + P_s[t].T)
    if not (np.isfinite(a_s).all() and np.isfinite(P_s).all()):
        raise ValidationError("the smoother produced non-finite values: the system is badly scaled")
    return SmootherResult(a_s, P_s, res)


def kalman_stationary(Z: Array, H: Array, T: Array, Q: Array) -> tuple[Array, Array]:
    """Steady-state predicted covariance ``P`` and Kalman gain ``K`` of a time-invariant system.

    ``P`` solves the filtering Riccati equation
    ``P = Q + T P T' - T P Z' (Z P Z' + H)^-1 Z P T'`` (the dual of the control Riccati equation,
    solved by :func:`dynecon.solvers.lq.solve_discrete_riccati`), and ``K = P Z' (Z P Z' + H)^-1``
    is the gain applied to the innovation once the filter has settled.
    """
    Z, H, T, Q = (check_array(m, nm, ndim=2) for m, nm in zip((Z, H, T, Q), "ZHTQ", strict=True))
    n_a, n_y = T.shape[0], Z.shape[0]
    if (
        T.shape != (n_a, n_a)
        or Z.shape != (n_y, n_a)
        or H.shape != (n_y, n_y)
        or Q.shape != (n_a, n_a)
    ):
        raise ValidationError("inconsistent state-space matrix shapes")
    try:
        P = solve_discrete_riccati(T.T, Z.T, Q, H)
        K = P @ Z.T @ np.linalg.inv(Z @ P @ Z.T + H)
    except np.linalg.LinAlgError as exc:
        raise ValidationError(f"no stationary solution (singular system): {exc}") from exc
    if not (np.isfinite(P).all() and np.isfinite(K).all()):
        raise ValidationError("the stationary solution is not finite: the system is badly scaled")
    return P, np.asarray(K, dtype=np.float64)


def loglik_state_space(
    solution: PerturbationSolution,
    observables: list[str],
    data: npt.ArrayLike,
    measurement_error: float | npt.ArrayLike = 0.0,
) -> float:
    """Gaussian log-likelihood of ``data`` (deviations of ``observables``) under a DSGE solution.

    The state vector is the predetermined block ``x``; observables are rows of ``[I; F]``.
    ``measurement_error`` is the standard deviation (scalar or per observable) of additive
    noise; with fewer shocks than observables it must be positive (stochastic singularity).
    """
    from scipy.linalg import solve_discrete_lyapunov

    for name in observables:
        if name not in solution.variables:
            raise ValidationError(f"unknown observable {name!r}; have {list(solution.variables)}")
    rows = [solution.variables.index(n) for n in observables]
    Z = solution.observation_matrix[rows]
    sd = np.broadcast_to(np.asarray(measurement_error, dtype=np.float64), (len(rows),))
    H = np.diag(sd**2)
    P, S = solution.P, solution.Sigma
    Q = S @ S.T
    P0 = solve_discrete_lyapunov(P, Q)
    return kalman_filter(data, Z, H, P, Q, np.zeros(P.shape[0]), P0).loglik
