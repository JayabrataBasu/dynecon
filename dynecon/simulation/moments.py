"""Sample moments and standard-error helpers for simulated series and panels.

Economics note:
Simulated moments (means, volatilities, persistence) are what structural estimation
matches to data; their sampling error determines how informative a moment is.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from dynecon.core.errors import ValidationError
from dynecon.utils.rng import as_generator
from dynecon.utils.validation import check_array, check_finite, check_int

__all__ = [
    "autocorrelation",
    "block_bootstrap_se",
    "bootstrap_statistics",
    "correlation",
    "newey_west_variance",
    "percentile",
    "regression_slope",
    "sample_mean",
    "sample_std",
]

Array = npt.NDArray[np.float64]


def _arr(x: npt.ArrayLike, name: str = "x") -> Array:
    """A finite, non-empty float array."""
    a = check_array(x, name)
    if a.size == 0:
        raise ValidationError(f"{name} must not be empty")
    return a


def _unit(a: Array) -> tuple[Array, float]:
    """``a`` divided by its largest magnitude (and that scale; 1 for all zeros), so that sums and
    squares of values near 1e154 or more do not overflow."""
    s = float(np.max(np.abs(a)))
    return (a / s, s) if s > 0.0 else (a, 1.0)


def _finite(value: float, what: str) -> float:
    if not math.isfinite(value):
        raise ValidationError(f"{what} overflows: rescale the data")
    return value


def sample_mean(x: npt.ArrayLike) -> float:
    """Mean pooled over all periods and agents."""
    u, s = _unit(_arr(x))
    return s * float(np.mean(u))


def sample_std(x: npt.ArrayLike) -> float:
    """Standard deviation (population, ``ddof=0``) pooled over periods and agents."""
    u, s = _unit(_arr(x))
    return s * float(np.std(u))


def percentile(x: npt.ArrayLike, q: float) -> float:
    """Pooled percentile ``q`` in [0, 100]."""
    q = check_finite(q, "q")
    if not 0.0 <= q <= 100.0:
        raise ValidationError("q must lie in [0, 100]")
    u, s = _unit(_arr(x))
    return s * float(np.percentile(u, q))


def _corr(a: Array, b: Array) -> float:
    """Correlation of two equal-shaped series; 0 when either is constant."""
    ua, _ = _unit(a)
    ub, _ = _unit(b)
    if np.std(ua) == 0.0 or np.std(ub) == 0.0:
        return 0.0
    return float(np.corrcoef(ua, ub)[0, 1])


def autocorrelation(x: npt.ArrayLike, lag: int = 1) -> float:
    """Lag-``lag`` autocorrelation; for a ``(T, N)`` panel pairs are formed within each agent."""
    a = _arr(x)
    lag = check_int(lag, "lag", 1, 10**9)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValidationError("x must be a series or a (T, N) panel")
    if a.shape[0] <= lag:
        raise ValidationError("series too short for the requested lag")
    return _corr(a[lag:].ravel(), a[:-lag].ravel())


def correlation(x: npt.ArrayLike, y: npt.ArrayLike) -> float:
    """Pooled correlation between two series of identical shape."""
    a, b = _arr(x, "x").ravel(), _arr(y, "y").ravel()
    if a.shape != b.shape:
        raise ValidationError("x and y must have the same shape")
    return _corr(a, b)


def regression_slope(y: npt.ArrayLike, x: npt.ArrayLike) -> float:
    """OLS slope of ``y`` on ``x`` (with intercept), pooled."""
    a, b = _arr(x, "x").ravel(), _arr(y, "y").ravel()
    if a.shape != b.shape:
        raise ValidationError("x and y must have the same shape")
    ua, sa = _unit(a)
    ub, sb = _unit(b)
    vx = np.var(ua)
    if vx == 0.0:
        raise ValidationError("x has zero variance")
    return _finite(float(np.cov(ua, ub, bias=True)[0, 1] / vx) * (sb / sa), "the slope")


def bootstrap_statistics(
    series: npt.ArrayLike,
    statistic_fn: object,
    block_len: int,
    n_boot: int,
    rng: np.random.Generator | int | None = None,
) -> Array:
    """Statistic on ``n_boot`` moving-block resamples (``block_len=1`` is the iid bootstrap)."""
    x = _arr(series, "series")
    if x.ndim != 1:
        raise ValidationError("series must be 1-D")
    n = x.shape[0]
    block_len = check_int(block_len, "block_len", 1, n)
    n_boot = check_int(n_boot, "n_boot", 1, 10**6)
    if not callable(statistic_fn):
        raise ValidationError("statistic_fn must be callable")
    gen = as_generator(rng)
    n_blocks = -(-n // block_len)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        starts = gen.integers(0, n - block_len + 1, n_blocks)
        idx = (starts[:, None] + np.arange(block_len)[None, :]).ravel()[:n]
        value = statistic_fn(x[idx])
        try:
            stats[b] = value
        except (TypeError, ValueError):
            raise ValidationError(
                f"statistic_fn must return a real number, got {value!r}"
            ) from None
    if not np.all(np.isfinite(stats)):
        raise ValidationError("statistic_fn returned non-finite values")
    return stats


def block_bootstrap_se(
    series: npt.ArrayLike,
    statistic_fn: object,
    block_len: int,
    n_boot: int = 200,
    rng: np.random.Generator | int | None = None,
) -> float:
    """Moving-block bootstrap standard error of ``statistic_fn(series)`` for a 1-D series."""
    n_boot = check_int(n_boot, "n_boot", 2, 10**6)  # a standard error needs two replications
    stats = np.asarray(bootstrap_statistics(series, statistic_fn, block_len, n_boot, rng))
    if not np.isfinite(stats).all():
        raise ValidationError("the statistic is not finite on a bootstrap sample: rescale the data")
    u, scale = _unit(stats)  # the sd of values near 1e154 or more would overflow in the squares
    return _finite(scale * float(np.std(u, ddof=1)), "the standard error")


def newey_west_variance(x: npt.ArrayLike, lags: int | None = None) -> float:
    """Newey-West long-run variance of the sample mean of ``x`` (Bartlett kernel)."""
    a, s = _unit(_arr(x).ravel())
    n = a.shape[0]
    if lags is None:
        lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    lags = check_int(lags, "lags", 0, n)
    d = a - a.mean()
    var = float(d @ d) / n
    for ell in range(1, lags + 1):
        var += 2.0 * (1.0 - ell / (lags + 1.0)) * float(d[ell:] @ d[:-ell]) / n
    return _finite((s * (var / n)) * s, "the variance")
