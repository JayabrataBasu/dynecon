"""Registry of fuzz targets for the contract in ``test_fuzz_contract.py``.

Contract: for generated arguments (valid values mixed with NaN, infinities, extreme magnitudes,
zero, negatives, non-integer counts, strings, None, empty and ragged shapes) a target must either
raise a ``DyneconError`` (a clear refusal), raise ``MemoryError`` (an honest resource limit) or return
a result whose float arrays are all finite (or whatever ``keep`` selects).

Every public function of the library must be a target's ``covers`` entry or have a written reason in
``EXEMPT`` (checked by ``test_every_public_function_is_accounted_for``).
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import dynecon
from dynecon.data import baxter_king, hamilton_filter, hp_filter
from dynecon.data.fred import parse_fred_csv
from dynecon.estimation import hmc, kalman_filter, kalman_smoother, kalman_stationary, metropolis
from dynecon.estimation.bayes import ess, split_rhat
from dynecon.estimation.mle import mle, numerical_hessian
from dynecon.estimation.moments import MomentTarget, quadratic_moment_loss
from dynecon.experiment.montecarlo import bootstrap_ci, monte_carlo
from dynecon.experiment.welfare import cev_from_values
from dynecon.numerics import (
    MarkovChain,
    cartesian,
    exp_grid,
    fixed_point,
    gauss_chebyshev,
    gauss_hermite_normal,
    gauss_legendre,
    linear_interp_1d,
    lognormal_nodes,
    mvnormal_nodes,
    rouwenhorst,
    simulate_markov,
    stationary_distribution,
    tauchen,
    trapezoid_rule,
    uniform_grid,
)
from dynecon.numerics.grids import make_grid
from dynecon.numerics.integration import tensor_rule
from dynecon.numerics.interpolation import linear_interp_columns
from dynecon.numerics.jacobian import numerical_jacobian
from dynecon.numerics.markov import markov_paths
from dynecon.simulation import gini, lorenz_curve, quantile
from dynecon.simulation.distribution import aggregate, cdf, marginal_distribution
from dynecon.simulation.moments import (
    autocorrelation,
    block_bootstrap_se,
    bootstrap_statistics,
    correlation,
    newey_west_variance,
    percentile,
    regression_slope,
    sample_mean,
    sample_std,
)
from dynecon.solvers.diagnostics import bellman_residual, policy_monotone_in_assets
from dynecon.solvers.lq import LQ, solve_discrete_riccati
from dynecon.solvers.perturbation.dynare import evaluate_assignments, parse_linear_model
from dynecon.solvers.perturbation.klein import klein_solve
from dynecon.utils import validation as V
from dynecon.utils.rng import as_generator, spawn
from dynecon.utils.serialization import decode, encode, numeric_leaves

# ---- value strategies -------------------------------------------------------------------------
wild = st.floats(allow_nan=True, allow_infinity=True)  # includes nan, inf, huge, tiny
near_unit = st.one_of(wild, st.floats(-1.2, 1.2))  # correlations, discount factors
positive = st.one_of(wild, st.floats(1e-3, 5.0))  # scales, tolerances
SPECIAL_COUNTS = [float("nan"), float("inf"), -float("inf"), 2.5, 1e300, 1e9, 1e15, "3", None]
counts = st.one_of(st.integers(-2, 25), st.sampled_from(SPECIAL_COUNTS))
real = st.one_of(wild, st.floats(-3.0, 3.0))
junk = st.sampled_from([None, "x", "3", [], {}, (1, 2), object(), True, b"a"])


def mostly(valid: Any, bad: Any, n: int = 9) -> Any:
    """Valid values most of the time (so the deep code is reached), bad ones now and then."""
    # (st.one_of de-duplicates repeated strategies, so repetition would not weight anything)
    return st.integers(0, n).flatmap(lambda i: bad if i == n else valid)


rngs = mostly(
    st.sampled_from([None, 0, 7, [1, 2], np.random.default_rng(3)]),
    st.sampled_from([1.5, -1, float("nan"), "a"]),
)


def vec(max_len: int = 8) -> st.SearchStrategy[Any]:
    """Vectors: mostly finite, some with NaN/inf/extreme entries."""
    finite = hnp.arrays(np.float64, st.integers(0, max_len), elements=st.floats(-3.0, 3.0))
    return mostly(finite, hnp.arrays(np.float64, st.integers(0, max_len), elements=real))


def ints(lo: int, hi: int) -> st.SearchStrategy[Any]:
    """Valid integers most of the time, the awkward counts otherwise."""
    return mostly(st.integers(lo, hi), counts)


def scalar(lo: float, hi: float) -> st.SearchStrategy[Any]:
    """Valid floats most of the time, NaN/inf/extremes otherwise."""
    return mostly(st.floats(lo, hi), wild)


def square(max_n: int = 4) -> st.SearchStrategy[Any]:
    return st.integers(0, max_n).flatmap(lambda n: hnp.arrays(np.float64, (n, n), elements=real))


def array_nd(max_dims: int = 3, max_side: int = 6) -> st.SearchStrategy[Any]:
    shapes = hnp.array_shapes(min_dims=0, max_dims=max_dims, min_side=0, max_side=max_side)
    return hnp.arrays(np.float64, shapes, elements=real)


def maybe_junk(s: st.SearchStrategy[Any]) -> st.SearchStrategy[Any]:
    return mostly(s, junk)


def stochastic() -> st.SearchStrategy[Any]:
    valid = st.integers(1, 5).flatmap(
        lambda n: hnp.arrays(np.float64, (n, n), elements=st.floats(0.01, 1.0)).map(
            lambda a: a / a.sum(axis=1, keepdims=True)
        )
    )
    return mostly(valid, square())


@st.composite
def pair(draw: st.DrawFn, max_len: int = 8) -> tuple[Any, Any]:
    """Two vectors that usually have the same length (a deliberate mismatch sometimes)."""
    n = draw(st.integers(0, max_len))
    elements = mostly(st.floats(-3.0, 3.0), real)
    a = draw(hnp.arrays(np.float64, n, elements=elements))
    m = n if draw(st.integers(0, 9)) else draw(st.integers(0, max_len))
    return a, draw(hnp.arrays(np.float64, m, elements=elements))


@st.composite
def bk_args(draw: st.DrawFn) -> tuple[Any, ...]:
    """Baxter-King arguments: a series long enough for the filter, plausible band and lag counts."""
    y = draw(hnp.arrays(np.float64, st.integers(0, 40), elements=st.floats(-3.0, 3.0)))
    return y, draw(ints(2, 8)), draw(ints(9, 40)), draw(ints(1, 6))


@st.composite
def interp_columns_args(draw: st.DrawFn) -> tuple[Any, ...]:
    """Row-wise interpolation: ``C`` rows of query points, strictly increasing knots and values;
    one entry is corrupted (NaN, inf, ties) about a quarter of the time."""
    c, n, nq = draw(st.integers(1, 3)), draw(st.integers(1, 6)), draw(st.integers(0, 6))
    xk = np.cumsum(draw(hnp.arrays(np.float64, (c, n), elements=st.floats(0.1, 2.0))), axis=1)
    fk = draw(hnp.arrays(np.float64, (c, n), elements=st.floats(-3.0, 3.0)))
    xq = draw(hnp.arrays(np.float64, (c, nq), elements=st.floats(-1.0, 12.0)))
    if draw(st.integers(0, 3)) == 0:
        target = draw(st.sampled_from([xq, xk, fk]))
        if target.size:
            target.flat[draw(st.integers(0, target.size - 1))] = draw(st.one_of(wild, st.just(0.0)))
    return xq, xk, fk


@st.composite
def interp_1d_args(draw: st.DrawFn) -> tuple[Any, ...]:
    """Query points, strictly increasing knots and values; one entry corrupted about a quarter of the time."""
    n, nq = draw(st.integers(1, 6)), draw(st.integers(0, 6))
    xp = np.cumsum(draw(hnp.arrays(np.float64, n, elements=st.floats(0.1, 2.0))))
    fp = draw(hnp.arrays(np.float64, n, elements=st.floats(-3.0, 3.0)))
    x = draw(hnp.arrays(np.float64, nq, elements=st.floats(-1.0, 12.0)))
    if draw(st.integers(0, 3)) == 0:
        target = draw(st.sampled_from([x, xp, fp]))
        if target.size:
            target[draw(st.integers(0, target.size - 1))] = draw(st.one_of(wild, st.just(0.0)))
    return x, xp, fp


@st.composite
def markov_paths_args(draw: st.DrawFn) -> tuple[Any, ...]:
    """A stochastic matrix, a period count, start states and uniform draws that usually match."""
    n = draw(st.integers(1, 4))
    p = draw(hnp.arrays(np.float64, (n, n), elements=st.floats(0.01, 1.0)))
    p = p / p.sum(axis=1, keepdims=True)
    t, k = draw(st.integers(1, 6)), draw(st.integers(1, 3))
    init = draw(hnp.arrays(np.int64, k, elements=st.integers(0, n - 1)))
    u = draw(hnp.arrays(np.float64, (t - 1, k), elements=st.floats(0.0, 1.0)))
    choice = draw(st.integers(0, 9))
    if choice == 0:
        t = draw(counts)
    elif choice == 1:
        init = init + draw(st.integers(-2, n + 2))
    elif choice == 2 and u.size:
        u = u * draw(st.floats(-3.0, 3.0))
    elif choice == 3:
        p = draw(stochastic())
    return p, t, init, u


_FRED = "DATE,GDP\n2020-01-01,1.5\n2020-04-01,.\n2020-07-01,2.5\n"


@st.composite
def mutated_fred(draw: st.DrawFn) -> tuple[str]:
    """FRED CSV text with up to three random character edits."""
    text = _FRED
    for _ in range(draw(st.integers(0, 3))):
        i = draw(st.integers(0, len(text)))
        ch = draw(st.sampled_from(list(',.\n-0123456789aDATE "')))
        op = draw(st.sampled_from(["delete", "insert", "replace"]))
        text = {
            "delete": text[:i] + text[i + 1 :],
            "insert": text[:i] + ch + text[i:],
            "replace": text[:i] + ch + text[i + 1 :],
        }[op]
    return (text,)


_MODEL = (
    "var p z pobs; varexo e; parameters a rho c; model(linear); "
    "p = a*p(+1) + z; z = rho*z(-1) + e; pobs = p + c; end;"
)


@st.composite
def mutated_model(draw: st.DrawFn) -> tuple[str]:
    """A valid linear Dynare model with up to three random character edits."""
    text = _MODEL
    for _ in range(draw(st.integers(0, 3))):
        i = draw(st.integers(0, len(text)))
        ch = draw(st.sampled_from(list(";()=*+-/ ^0123456789abcpzexv")))
        op = draw(st.sampled_from(["delete", "insert", "replace"]))
        text = {
            "delete": text[:i] + text[i + 1 :],
            "insert": text[:i] + ch + text[i:],
            "replace": text[:i] + ch + text[i + 1 :],
        }[op]
    return (text,)


def with_pair(
    before: tuple[st.SearchStrategy[Any], ...] = (),
    after: tuple[st.SearchStrategy[Any], ...] = (),
    max_len: int = 8,
) -> st.SearchStrategy[Any]:
    """Argument tuples ``(*before, a, b, *after)`` where ``a`` and ``b`` usually share a length."""
    k = len(before)
    return st.tuples(*before, pair(max_len), *after).map(lambda t: (*t[:k], *t[k], *t[k + 1 :]))


@st.composite
def matched_normal(draw: st.DrawFn) -> tuple[Any, Any, Any]:
    """Orders, mean and covariance of matching dimension (a mismatch sometimes)."""
    d = draw(st.integers(1, 3))
    orders = draw(
        st.one_of(st.integers(-1, 5), st.lists(st.integers(-1, 5), min_size=d, max_size=d))
    )
    mean = draw(hnp.arrays(np.float64, d, elements=real))
    a = draw(hnp.arrays(np.float64, (d, d), elements=st.one_of(wild, st.floats(-1.0, 1.0))))
    cov = a @ a.T if draw(st.booleans()) and np.isfinite(a).all() else a
    return orders, mean, cov


@st.composite
def kalman_args(draw: st.DrawFn) -> tuple[Any, ...]:
    na, ny, t = draw(st.integers(1, 3)), draw(st.integers(1, 2)), draw(st.integers(0, 6))

    def m(r: int, c: int) -> Any:
        return draw(hnp.arrays(np.float64, (r, c), elements=real))

    y = draw(hnp.arrays(np.float64, (t, ny), elements=real))
    return (
        y,
        m(ny, na),
        m(ny, ny),
        m(na, na),
        m(na, na),
        draw(hnp.arrays(np.float64, na, elements=real)),
        m(na, na),
    )


@st.composite
def lq_args(draw: st.DrawFn) -> tuple[Any, ...]:
    n, k = draw(st.integers(1, 3)), draw(st.integers(1, 2))

    def m(r: int, c: int) -> Any:
        wild_entries = (
            draw(st.integers(0, 4)) == 0
        )  # mostly finite, so the solver itself is reached
        return draw(
            hnp.arrays(np.float64, (r, c), elements=real if wild_entries else st.floats(-3.0, 3.0))
        )

    beta = near_unit if draw(st.integers(0, 3)) == 0 else st.floats(0.5, 1.0)
    return (m(k, k), m(n, n), m(n, n), m(n, k), draw(beta))


@st.composite
def klein_args(draw: st.DrawFn) -> tuple[Any, ...]:
    n = draw(st.integers(1, 3))
    A = draw(hnp.arrays(np.float64, (n, n), elements=real))
    B = draw(
        hnp.arrays(np.float64, (n, n) if draw(st.integers(0, 9)) else (n + 1, n + 1), elements=real)
    )
    return A, B, draw(st.integers(-1, 4))


# ---- targets ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Target:
    """One fuzz target: a function of the generated argument, what it covers and how to judge it."""

    fn: Callable[[Any], Any]
    strategy: st.SearchStrategy[Any]
    covers: tuple[Callable[..., Any], ...]
    keep: Callable[[Any], Any] | None = None  # which part of the result must be finite (None: all)
    min_valid: float = 0.02  # share of examples that must run to completion (strategy reach)
    max_examples: int | None = None  # cap for slow targets (solves, estimation)
    needs: str | None = None  # optional dependency the target requires (skipped when absent)


def agree_across_backends(f: Callable[..., Any], **fixed: Any) -> Callable[[Any], Any]:
    """Call ``f`` on the NumPy reference backend and on the default backend (Numba when installed);
    the results must agree, so a backend that returns wrong but finite numbers is caught."""

    def run(args: Any) -> Any:
        ref = f(*args, backend="numpy", **fixed)
        out = f(*args, **fixed)
        np.testing.assert_allclose(
            np.asarray(out, float), np.asarray(ref, float), rtol=1e-9, atol=1e-12, equal_nan=True
        )
        return out

    return run


def call(f: Callable[..., Any], strategy: st.SearchStrategy[Any], **kw: Any) -> Target:
    """Target that calls ``f(*args)`` for a tuple of generated arguments."""
    return Target(lambda a: f(*a), strategy, (f,), **kw)


T = st.tuples
NOCHECK: Callable[[Any], Any] = lambda out: ()  # noqa: E731 - only "no raw exception" is required


def _hmc_call(
    n_draws: Any, n_chains: Any, n_warmup: Any, init_scale: Any, target_accept: Any
) -> Any:
    return hmc(
        lambda x: (-0.5 * x @ x, -x),
        np.zeros(2),
        n_draws,
        n_chains=n_chains,
        n_warmup=n_warmup,
        init_scale=init_scale,
        target_accept=target_accept,
        rng=0,
    )


def _metropolis_call(n_draws: Any, n_chains: Any, burn_in: Any, init_scale: Any) -> Any:
    return metropolis(
        lambda x: -0.5 * x @ x,
        np.zeros(2),
        n_draws,
        n_chains=n_chains,
        burn_in=burn_in,
        init_scale=init_scale,
        rng=0,
    )


def _mle_call(theta0: Any, bounds: Any, method: Any, gradient: Any) -> Any:
    return mle(lambda th: float(-np.sum(np.asarray(th) ** 2)), theta0, bounds, method, gradient)


def _loss_call(names: Any, values: Any, weights: Any, sim: Any) -> Any:
    targets = [MomentTarget(n, v, w) for n, v, w in zip(names, values, weights, strict=False)]
    return quadratic_moment_loss(sim, targets)


def _statistic(name: Any) -> Any:
    return {"mean": np.mean, "std": np.std, "bad": "not callable", "none": None}.get(name, np.mean)


TARGETS: dict[str, Target] = {
    # -- numerics
    "tauchen": call(tauchen, T(near_unit, positive, counts, positive)),
    "rouwenhorst": call(rouwenhorst, T(near_unit, positive, counts)),
    "gauss_hermite_normal": call(gauss_hermite_normal, T(counts)),
    "gauss_legendre": call(gauss_legendre, T(counts, real, real)),
    "gauss_chebyshev": call(gauss_chebyshev, T(counts, real, real)),
    "trapezoid_rule": call(trapezoid_rule, T(counts, real, real)),
    "mvnormal_nodes": call(mvnormal_nodes, matched_normal(), min_valid=0.1),
    "lognormal_nodes": call(lognormal_nodes, matched_normal(), min_valid=0.05),
    "tensor_rule": call(tensor_rule, T(st.lists(vec(), max_size=3), st.lists(vec(), max_size=3))),
    "cartesian": Target(
        lambda a: cartesian(*a), st.lists(vec(), max_size=3).map(tuple), (cartesian,)
    ),
    "exp_grid": call(exp_grid, T(real, real, counts, real)),
    "uniform_grid": call(uniform_grid, T(real, real, counts)),
    "make_grid": call(
        make_grid,
        T(
            st.sampled_from(["uniform", "exp", "bogus", None, 3]),
            mostly(st.floats(-3.0, 0.0), real, n=2),
            mostly(st.floats(1.0, 3.0), real, n=2),
            ints(2, 25),
        ),
    ),
    "stationary_distribution": Target(
        agree_across_backends(stationary_distribution),
        T(stochastic()),
        (stationary_distribution,),
    ),
    "simulate_markov": call(simulate_markov, T(stochastic(), counts)),
    "markov_paths": call(
        markov_paths,
        markov_paths_args(),
        keep=NOCHECK,  # states are integers; only a raw exception is a failure
        min_valid=0.3,
    ),
    "MarkovChain.period": Target(
        lambda a: MarkovChain(a[0]).period, T(stochastic()), (MarkovChain,)
    ),
    "MarkovChain.classes": Target(
        lambda a: MarkovChain(a[0]).communication_classes, T(stochastic()), (MarkovChain,)
    ),
    "MarkovChain.stationary": Target(
        lambda a: MarkovChain(a[0]).stationary_distributions, T(stochastic()), (MarkovChain,)
    ),
    "linear_interp_1d": call(linear_interp_1d, interp_1d_args(), keep=NOCHECK, min_valid=0.3),
    "linear_interp_columns": call(linear_interp_columns, interp_columns_args()),
    "linear_interp_columns_backends": Target(
        agree_across_backends(linear_interp_columns, extrapolate="linear"),
        interp_columns_args(),
        (linear_interp_columns,),
    ),
    "linear_interp_1d_backends": Target(
        agree_across_backends(linear_interp_1d, extrapolate="linear"),
        interp_1d_args(),
        (linear_interp_1d,),
        min_valid=0.3,
    ),
    "markov_paths_backends": Target(
        agree_across_backends(markov_paths), markov_paths_args(), (markov_paths,), min_valid=0.3
    ),
    "numerical_jacobian": call(
        numerical_jacobian, T(st.just(lambda x: np.asarray(x) ** 2), vec(), positive, st.booleans())
    ),
    "fixed_point": Target(
        lambda a: fixed_point(lambda x: a[0] * x + a[1], a[2], tol=a[3], max_iter=a[4]),
        T(real, real, vec(), positive, counts),
        (fixed_point,),
    ),
    # -- filters and inequality
    "hp_filter": call(hp_filter, T(vec(30), scalar(1e-3, 5000.0))),
    "baxter_king": call(baxter_king, bk_args()),
    "hamilton_filter": call(hamilton_filter, T(vec(30), ints(1, 8), ints(1, 4))),
    "gini": call(gini, T(vec())),
    "gini_weighted": call(gini, with_pair()),
    "lorenz_curve": call(lorenz_curve, with_pair()),
    "quantile": call(
        quantile,
        st.tuples(with_pair(after=(scalar(0.0, 1.0),)), st.integers(0, 4)).map(
            lambda x: (np.abs(x[0][0]), *x[0][1:]) if x[1] else x[0]  # masses are non-negative
        ),
    ),
    "cdf": call(cdf, T(vec())),
    "aggregate": call(aggregate, T(array_nd(2), array_nd(2))),
    "marginal_distribution": call(marginal_distribution, T(array_nd(2), counts)),
    # -- sample statistics and resampling
    "autocorrelation": call(autocorrelation, T(vec(20), counts)),
    "correlation": call(correlation, with_pair(max_len=20)),
    "regression_slope": call(regression_slope, with_pair(max_len=20)),
    "newey_west_variance": call(newey_west_variance, T(vec(20), counts)),
    "percentile": call(percentile, T(vec(), real)),
    "sample_mean": call(sample_mean, T(vec())),
    "sample_std": call(sample_std, T(vec())),
    "bootstrap_statistics": call(
        bootstrap_statistics,
        T(
            vec(20),
            st.sampled_from(["mean", "std", "bad", "none"]).map(_statistic),
            ints(1, 8),
            ints(1, 25),
            rngs,
        ),
    ),
    "block_bootstrap_se": call(
        block_bootstrap_se,
        T(
            vec(20),
            st.sampled_from(["mean", "std", "bad", "none"]).map(_statistic),
            ints(1, 8),
            ints(2, 25),
            rngs,
        ),
    ),
    "bootstrap_ci": call(
        bootstrap_ci,
        T(
            vec(20),
            st.sampled_from([np.mean, np.std]),
            ints(5, 30),
            scalar(0.01, 0.5),
            st.one_of(st.none(), ints(1, 4)),
            st.one_of(st.none(), st.integers(0, 5), rngs),
        ),
        min_valid=0.1,
    ),
    "monte_carlo": call(
        monte_carlo, T(st.just(lambda g: float(g.standard_normal())), ints(1, 20), rngs)
    ),
    "cev_from_values": call(cev_from_values, with_pair(after=(positive, near_unit))),
    "bellman_residual": call(bellman_residual, with_pair()),
    "policy_monotone_in_assets": call(
        policy_monotone_in_assets, T(array_nd(2), real), keep=NOCHECK
    ),
    # -- estimation and optimisation
    "ess": call(ess, T(array_nd(3, 8))),
    "split_rhat": call(split_rhat, T(array_nd(3, 8))),
    "numerical_hessian": call(
        numerical_hessian, T(st.just(lambda x: float(np.sum(np.asarray(x) ** 2))), vec(3), positive)
    ),
    "mle": Target(
        lambda a: _mle_call(*a),
        T(
            vec(3),
            st.one_of(st.none(), st.lists(st.tuples(wild, wild), max_size=3)),
            st.sampled_from(["L-BFGS-B", "BFGS", "Nelder-Mead", "bogus", None]),
            st.sampled_from([None, "fd", "bogus"]),
        ),
        (mle,),
    ),
    "quadratic_moment_loss": Target(
        lambda a: _loss_call(*a),
        T(
            st.lists(st.sampled_from(["a", "b", "c"]), max_size=3),
            st.lists(real, max_size=3),
            st.lists(real, max_size=3),
            st.dictionaries(st.sampled_from(["a", "b", "c"]), real, max_size=3),
        ),
        (quadratic_moment_loss,),
    ),
    "kalman_filter": call(kalman_filter, kalman_args()),
    "kalman_smoother": call(kalman_smoother, kalman_args()),
    "kalman_stationary": Target(
        lambda a: kalman_stationary(*a[1:5]), kalman_args(), (kalman_stationary,), min_valid=0.02
    ),
    "hmc": Target(
        lambda a: _hmc_call(*a),
        T(ints(10, 16), ints(1, 1), ints(20, 24), scalar(0.01, 1.0), scalar(0.5, 0.95)),
        (hmc,),
        min_valid=0.08,
    ),
    "metropolis": Target(
        lambda a: _metropolis_call(*a),
        T(ints(10, 40), ints(1, 2), ints(0, 20), scalar(0.01, 1.0)),
        (metropolis,),
        min_valid=0.2,
    ),
    # -- control and linear rational expectations
    "LQ.stationary_values": Target(
        lambda a: LQ(a[0], a[1], a[2], a[3], beta=a[4]).stationary_values(), lq_args(), (LQ,)
    ),
    "solve_discrete_riccati": Target(
        lambda a: solve_discrete_riccati(a[2], a[3], a[1], a[0], beta=a[4]),
        lq_args(),
        (solve_discrete_riccati,),
    ),
    "klein_solve": Target(lambda a: klein_solve(*a)[:2], klein_args(), (klein_solve,)),
    # -- text parsers
    "evaluate_assignments": call(
        evaluate_assignments,
        T(
            st.one_of(
                st.text(alphabet="0123456789abxy_+-*/().,=; ^e", max_size=40),
                st.sampled_from(
                    [
                        "a = 9**9**9;",
                        "a = 9^9^9;",
                        "a = 1e308*10;",
                        "a = exp(1000);",
                        "a = log(0);",
                        "a = 2/0;",
                        "a = x;",
                        "a = (",
                        "1 = 2;",
                    ]
                ),
            ),
            st.dictionaries(st.sampled_from(["x", "y"]), real, max_size=2),
        ),
        keep=NOCHECK,
    ),
    "parse_linear_model": call(parse_linear_model, mutated_model(), keep=NOCHECK, min_valid=0.1),
    "parse_fred_csv": call(parse_fred_csv, mutated_fred(), keep=NOCHECK, min_valid=0.1),
    # -- utilities
    "check_array": call(
        V.check_array,
        T(
            maybe_junk(array_nd()),
            st.just("x"),
            st.one_of(st.none(), counts),
            st.one_of(st.none(), st.lists(st.one_of(st.none(), counts), max_size=3).map(tuple)),
            st.booleans(),
        ),
        keep=NOCHECK,  # finite=False lets NaN through by design
    ),
    "check_finite": Target(
        lambda a: V.check_finite(a[0], a[1], positive=a[2]),
        T(maybe_junk(wild), st.just("x"), st.booleans()),
        (V.check_finite,),
    ),
    "check_int": call(
        V.check_int, T(maybe_junk(counts), st.just("n"), st.integers(-3, 3), st.integers(0, 50))
    ),
    "check_increasing": call(
        V.check_increasing, T(array_nd(1), st.just("x"), st.booleans()), keep=NOCHECK
    ),
    "check_stochastic_matrix": call(
        V.check_stochastic_matrix, T(maybe_junk(stochastic()), st.just("P"), positive)
    ),
    "as_generator": call(as_generator, T(rngs), keep=NOCHECK),
    "spawn": call(spawn, T(rngs, counts), keep=NOCHECK),
    "encode_decode": Target(
        lambda a: decode(encode(a[0])), T(maybe_junk(array_nd())), (encode, decode), keep=NOCHECK
    ),
    "numeric_leaves": call(
        numeric_leaves,
        T(
            st.recursive(
                maybe_junk(wild),
                lambda c: (
                    st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=3), c, max_size=3)
                ),
                max_leaves=6,
            )
        ),
        keep=NOCHECK,
    ),
}

# ---- accounting -------------------------------------------------------------------------------
EXEMPT: dict[str, str] = {}


def public_functions() -> dict[str, Callable[..., Any]]:
    """Module-level functions exported in some ``__all__`` of the library, by qualified name."""
    found: dict[str, Callable[..., Any]] = {}
    for m in pkgutil.walk_packages(dynecon.__path__, "dynecon."):
        if any(x in m.name for x in ("dynare_grad", "jax_kernels", ".backends.")):
            continue
        try:
            mod = importlib.import_module(m.name)
        except ImportError:  # an optional dependency is missing
            continue
        for n in getattr(mod, "__all__", []):
            o = getattr(mod, n, None)
            if inspect.isfunction(o) and o.__module__ == mod.__name__:
                found[f"{mod.__name__.removeprefix('dynecon.')}.{n}"] = o
    return found
