"""Markov-chain path kernels: NumPy reference and Numba implementation.

Both take pre-drawn uniforms so results never depend on thread count or backend.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from dynecon.utils.jit import jit, prange

Array = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def markov_paths_numpy(cdf: Array, u: Array, init: IntArray) -> IntArray:
    """Paths ``s[t+1] = #{k : cdf[s[t], k] <= u[t]}``; ``u`` is (T-1, N), result (T, N)."""
    n_steps, n_agents = u.shape
    out = np.empty((n_steps + 1, n_agents), dtype=np.int64)
    out[0] = init
    last = cdf.shape[1] - 1
    for t in range(n_steps):
        rows = cdf[out[t]]
        out[t + 1] = np.minimum((rows <= u[t][:, None]).sum(axis=1), last)
    return out


@jit(parallel=True)
def markov_paths_numba(cdf: Array, u: Array, init: IntArray) -> IntArray:
    n_steps, n_agents = u.shape
    n_states = cdf.shape[1]
    out = np.empty((n_steps + 1, n_agents), dtype=np.int64)
    for a in prange(n_agents):
        s = init[a]
        out[0, a] = s
        for t in range(n_steps):
            k = 0
            while k < n_states - 1 and cdf[s, k] <= u[t, a]:
                k += 1
            s = k
            out[t + 1, a] = s
    return out


def gth_numpy(A: Array) -> tuple[Array, bool]:
    """Grassmann-Taksar-Heyman elimination on a copy of ``A``; ``(pi, False)`` if reducible."""
    A = A.copy()
    n = A.shape[0]
    for k in range(n - 1, 0, -1):
        s = A[k, :k].sum()
        if s <= 0.0:
            return np.zeros(n), False
        A[:k, k] /= s
        A[:k, :k] += np.outer(A[:k, k], A[k, :k])
    pi = np.zeros(n, dtype=np.float64)
    pi[0] = 1.0
    for j in range(1, n):
        pi[j] = pi[:j] @ A[:j, j]
    return pi / pi.sum(), True


@jit
def gth_numba(A: Array) -> tuple[Array, bool]:
    A = A.copy()
    n = A.shape[0]
    pi = np.zeros(n)
    for k in range(n - 1, 0, -1):
        s = 0.0
        for j in range(k):
            s += A[k, j]
        if s <= 0.0:
            return pi, False
        for i in range(k):
            A[i, k] /= s
        for i in range(k):
            for j in range(k):
                A[i, j] += A[i, k] * A[k, j]
    pi[0] = 1.0
    total = 1.0
    for j in range(1, n):
        v = 0.0
        for i in range(j):
            v += pi[i] * A[i, j]
        pi[j] = v
        total += v
    return pi / total, True
