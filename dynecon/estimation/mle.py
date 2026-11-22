"""Maximum likelihood with numerical-Hessian standard errors.

Economics note:
Likelihood methods use the full distribution implied by a model; the curvature of the
log-likelihood at the maximum measures how precisely the data pin down each parameter.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import ValidationError
from dynecon.estimation.results import MLEResult
from dynecon.utils.validation import check_array, check_finite

__all__ = ["mle", "numerical_hessian"]

Array = npt.NDArray[np.float64]
_METHODS = ("Nelder-Mead", "Powell", "CG", "BFGS", "L-BFGS-B", "TNC", "COBYLA", "SLSQP")


def _check_bounds(bounds: list[tuple[float | None, float | None]] | None, n: int) -> None:
    if bounds is None:
        return
    if len(bounds) != n:
        raise ValidationError(f"bounds needs one (lower, upper) pair per parameter ({n})")
    for pair in bounds:
        lo, hi = pair
        if (lo is not None and np.isnan(lo)) or (hi is not None and np.isnan(hi)):
            raise ValidationError("bounds must not be NaN")
        if lo is not None and hi is not None and lo > hi:
            raise ValidationError(f"a lower bound exceeds its upper bound: {pair}")


def numerical_hessian(f: Callable[[Array], float], x: Array, eps: float = 1e-4) -> Array:
    """Central-difference Hessian of a scalar function (step ``eps * max(1, |x_i|)``)."""
    x = check_array(x, "x", ndim=1)
    n = x.size
    h = check_finite(eps, "eps", positive=True) * np.maximum(1.0, np.abs(x))
    H = np.empty((n, n))
    f0 = f(x)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h[i]
        H[i, i] = (f(x + ei) - 2.0 * f0 + f(x - ei)) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (
                f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)
            ) / (4.0 * h[i] * h[j])
    if not np.all(np.isfinite(H)):
        raise ValidationError("f returned non-finite values near x")
    return H


def mle(
    loglik: Callable[[Array], float],
    theta0: npt.ArrayLike,
    bounds: list[tuple[float | None, float | None]] | None = None,
    method: str = "L-BFGS-B",
    gradient: str | None = None,
) -> MLEResult:
    """Maximise ``loglik``; standard errors from the inverse of ``-H`` at the optimum.

    ``gradient="jax"`` uses exact JAX derivatives (gradient and Hessian); ``loglik`` must then
    be JAX-traceable. Otherwise derivatives are finite differences.
    """
    from scipy.optimize import minimize

    x0 = check_array(theta0, "theta0", ndim=1)
    if x0.size == 0:
        raise ValidationError("theta0 must not be empty")
    if method not in _METHODS:
        raise ValidationError(f"method must be one of {_METHODS}, got {method!r}")
    _check_bounds(bounds, x0.size)

    def neg(x: Array) -> float:
        v = float(loglik(x))
        return -v if np.isfinite(v) else 1e12

    jac = None
    hess_fn = None
    if gradient == "jax":
        import jax
        import jax.numpy as jnp

        from dynecon import _jax_setup  # noqa: F401  (enables float64)

        def neg_j(x: Any) -> Any:
            return -loglik(x)

        grad_j, hess_j = jax.jit(jax.grad(neg_j)), jax.jit(jax.hessian(neg_j))

        def jac(x: Array) -> Array:
            return np.asarray(grad_j(jnp.asarray(x)), dtype=np.float64)

        def hess_fn(x: Array) -> Array:
            return np.asarray(hess_j(jnp.asarray(x)), dtype=np.float64)

    elif gradient is not None:
        raise ValidationError("gradient must be None or 'jax'")
    kw = {"bounds": bounds} if method in ("L-BFGS-B", "TNC", "SLSQP", "Powell") else {}
    opts = {"ftol": 1e-14, "gtol": 1e-10} if method == "L-BFGS-B" else {}
    res = minimize(neg, x0, method=method, options=opts, jac=jac, **kw)
    theta = np.asarray(res.x, dtype=np.float64)
    # Hessian of the log-likelihood
    H = -hess_fn(theta) if hess_fn is not None else -numerical_hessian(neg, theta)
    cov = np.asarray(np.linalg.pinv(-H), dtype=np.float64)
    if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(cov))):
        raise ValidationError("the optimiser returned non-finite estimates: check the likelihood")
    return MLEResult(
        estimates=theta,
        std_errors=np.sqrt(np.clip(np.diag(cov), 0.0, None)),
        loglik=-float(res.fun),
        hessian=H,
        covariance=cov,
        converged=bool(res.success),
        n_iter=int(getattr(res, "nit", 0)),
    )
