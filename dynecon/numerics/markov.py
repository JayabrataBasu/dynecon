"""Markov-chain utilities: exact stationary distribution and chain simulation.

Economics note:
The stationary distribution of the shock chain weights the cross-section of
households; simulated chains drive panel simulation and SMM moments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from dynecon.core.errors import ValidationError
from dynecon.numerics._dispatch import resolve_backend
from dynecon.numerics._registry import register
from dynecon.numerics.backends.markov_kernels import (
    gth_numba,
    gth_numpy,
    markov_paths_numba,
    markov_paths_numpy,
)
from dynecon.utils.jit import NUMBA_AVAILABLE
from dynecon.utils.rng import as_generator
from dynecon.utils.validation import check_array, check_int, check_stochastic_matrix

__all__ = ["MarkovChain", "markov_paths", "simulate_markov", "stationary_distribution"]

Array = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

register("markov_paths", "numpy", markov_paths_numpy)
register("stationary_distribution", "numpy", gth_numpy)
if NUMBA_AVAILABLE:
    register("markov_paths", "numba", markov_paths_numba)
    register("stationary_distribution", "numba", gth_numba)


def stationary_distribution(P: Array, backend: str | None = None) -> Array:
    """Stationary distribution by the Grassmann-Taksar-Heyman algorithm (no eigensolver).

    GTH eliminates states using only additions of non-negative numbers, so it is
    accurate to machine precision even for nearly-decomposable chains. Compiled with Numba
    when available (``backend="numpy"`` forces the reference loop).
    """
    A = np.ascontiguousarray(check_stochastic_matrix(P, "P"), dtype=np.float64)
    _, impl = resolve_backend("stationary_distribution", backend=backend)
    pi, ok = impl(A)
    if not ok:
        raise ValidationError("P has a reducible structure; stationary distribution not unique")
    return np.asarray(pi, dtype=np.float64)


def markov_paths(
    P: Array,
    n_periods: int,
    init: IntArray,
    u: Array,
    backend: str | None = None,
) -> IntArray:
    """Simulate ``len(init)`` chains for ``n_periods`` using pre-drawn uniforms ``u`` (T-1, N)."""
    Pm = check_stochastic_matrix(P, "P")
    n_periods = check_int(n_periods, "n_periods", 1, 10**8)
    start = check_array(init, "init", ndim=1)
    if not np.array_equal(start, np.floor(start)):
        raise ValidationError("init must hold whole state indices")
    init = start.astype(np.int64)
    u = np.ascontiguousarray(check_array(u, "u", ndim=2))
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValidationError("u must hold uniform draws in [0, 1]")
    if u.shape != (n_periods - 1, init.shape[0]):
        raise ValidationError(f"u must have shape {(n_periods - 1, init.shape[0])}, got {u.shape}")
    if np.any(init < 0) or np.any(init >= Pm.shape[0]):
        raise ValidationError("init states out of range")
    cdf = np.cumsum(Pm, axis=1)
    cdf[:, -1] = 1.0
    _, impl = resolve_backend("markov_paths", backend=backend)
    return np.asarray(impl(cdf, u, init), dtype=np.int64)


def simulate_markov(
    P: Array,
    n: int,
    rng: np.random.Generator | int | None = None,
    init: int | None = None,
    backend: str | None = None,
) -> IntArray:
    """Simulate one chain of length ``n``; the initial state is drawn from the stationary law."""
    n = check_int(n, "n", 1, 10**8)
    gen = as_generator(rng)
    Pm = check_stochastic_matrix(P, "P")
    s0 = (
        check_int(init, "init", 0, Pm.shape[0] - 1)
        if init is not None
        else int(gen.choice(Pm.shape[0], p=stationary_distribution(Pm)))
    )
    u = gen.random((n - 1, 1))
    return markov_paths(Pm, n, np.array([s0], dtype=np.int64), u, backend=backend)[:, 0]


def _classes(P: Array) -> tuple[list[IntArray], list[bool]]:
    """Communication classes (strongly connected components) and whether each is closed."""
    _, label = connected_components(csr_matrix(P > 0), directed=True, connection="strong")
    classes = [np.flatnonzero(label == c).astype(np.int64) for c in range(label.max() + 1)]
    closed = [
        bool(np.all(P[np.ix_(c, np.flatnonzero(~np.isin(np.arange(len(P)), c)))] == 0))
        for c in classes
    ]
    return classes, closed


def _period_and_levels(P: Array, cls: IntArray) -> tuple[int, IntArray]:
    """Period of one communication class (gcd of ``d[u] + 1 - d[v]`` over its edges) and the BFS
    levels ``d`` from its first state."""
    sub = P[np.ix_(cls, cls)] > 0
    dist = np.full(len(cls), -1)
    dist[0] = 0
    frontier = [0]
    while frontier:
        nxt: list[int] = []
        for u in frontier:
            for v in np.flatnonzero(sub[u] & (dist < 0)):
                dist[v] = dist[u] + 1
                nxt.append(int(v))
        frontier = nxt
    g = 0
    for u, v in zip(*np.nonzero(sub), strict=True):
        g = math.gcd(g, int(dist[u] + 1 - dist[v]))
    return g, dist


def _period(P: Array, cls: IntArray) -> int:
    return _period_and_levels(P, cls)[0]


@dataclass(frozen=True)
class MarkovChain:
    """Finite Markov chain: structure (classes, period) and stationary distributions.

    ``stationary_distributions`` returns one distribution per recurrent class (a unique one when
    the chain has a single recurrent class), which :func:`stationary_distribution` cannot do for
    reducible chains. ``state_values`` labels the states (defaults to ``0, ..., n-1``).
    """

    P: Array
    state_values: Array = field(default_factory=lambda: np.empty(0))

    def __post_init__(self) -> None:
        P = check_stochastic_matrix(self.P, "P")
        object.__setattr__(self, "P", P)
        given = np.asarray(self.state_values)
        sv = np.arange(len(P), dtype=np.float64) if given.size == 0 else given
        if np.shape(sv)[0] != len(P):
            raise ValidationError("state_values must have one entry per state")
        object.__setattr__(self, "state_values", np.asarray(sv))

    @property
    def communication_classes(self) -> list[IntArray]:
        """State indices of each communication class."""
        return _classes(self.P)[0]

    @property
    def recurrent_classes(self) -> list[IntArray]:
        """Closed communication classes (the chain is eventually absorbed in one of them)."""
        classes, closed = _classes(self.P)
        return [c for c, is_closed in zip(classes, closed, strict=True) if is_closed]

    @property
    def is_irreducible(self) -> bool:
        """Whether every state can reach every other state."""
        return len(self.communication_classes) == 1

    @property
    def period(self) -> int:
        """Period of an irreducible chain (1 means aperiodic)."""
        if not self.is_irreducible:
            raise ValidationError("the period is defined per recurrent class for reducible chains")
        return _period(self.P, np.arange(len(self.P)))

    @property
    def is_aperiodic(self) -> bool:
        """Whether every recurrent class has period one."""
        return all(_period(self.P, c) == 1 for c in self.recurrent_classes)

    @property
    def cyclic_classes(self) -> list[IntArray]:
        """State indices of the ``period`` cyclic classes of an irreducible chain.

        Class ``k`` holds the states reachable from state 0 in a number of steps that is ``k``
        modulo the period; a step always moves from class ``k`` to class ``k + 1`` (mod period).
        """
        if not self.is_irreducible:
            raise ValidationError("cyclic classes are defined for irreducible chains")
        d, dist = _period_and_levels(self.P, np.arange(len(self.P)))
        return [np.flatnonzero(dist % d == k).astype(np.int64) for k in range(d)]

    @property
    def cdfs(self) -> Array:
        """Row-wise cumulative transition probabilities (last column exactly one)."""
        out = np.cumsum(self.P, axis=1)
        out[:, -1] = 1.0
        return out

    def get_index(self, value: npt.ArrayLike) -> IntArray | int:
        """Index (or indices) of the state(s) whose ``state_values`` entry equals ``value``."""
        sv = np.asarray(self.state_values)
        v = np.asarray(value)
        idx = np.array([np.flatnonzero(sv == x) for x in np.ravel(v)], dtype=object)
        if any(len(i) != 1 for i in idx):
            raise ValidationError(f"{value!r} is not (uniquely) one of the state values")
        out = np.array([int(i[0]) for i in idx], dtype=np.int64).reshape(v.shape)
        return int(out) if v.ndim == 0 else out

    @property
    def stationary_distributions(self) -> Array:
        """Rows: the stationary distribution supported on each recurrent class."""
        out = np.zeros((len(self.recurrent_classes), len(self.P)))
        for k, c in enumerate(self.recurrent_classes):
            sub = self.P[np.ix_(c, c)]
            out[k, c] = stationary_distribution(sub) if len(c) > 1 else 1.0
        return out

    def simulate(
        self, n: int, rng: np.random.Generator | int | None = None, init: int | None = None
    ) -> Array:
        """Simulate ``n`` periods; returns the visited ``state_values``."""
        if init is None and not self.is_irreducible:
            raise ValidationError("pass init for a reducible chain (no unique stationary law)")
        return np.asarray(self.state_values[simulate_markov(self.P, n, rng=rng, init=init)])
