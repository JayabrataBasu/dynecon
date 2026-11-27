"""The RTS smoother against the exact Gaussian conditional mean, and the stationary Riccati solution."""

import numpy as np

from dynecon.estimation import kalman_filter, kalman_smoother, kalman_stationary

rng = np.random.default_rng(11)
T_MAT = np.array([[0.8, 0.1], [0.0, 0.5]])
Z_MAT = np.array([[1.0, 0.5]])
Q_MAT = np.array([[0.20, 0.05], [0.05, 0.10]])
H_MAT = np.array([[0.30]])
A0, P0 = np.zeros(2), np.eye(2)


def _joint_conditional(y, n_t):
    """E[a_t | y] and Var[a_t | y] from the joint Gaussian of all states and observations."""
    n_a = 2
    # state vector stacked over time: a_0 ~ N(A0, P0), a_{t+1} = T a_t + eta (a_0 is the first filter prediction)
    cov_a = np.zeros((n_t * n_a, n_t * n_a))
    mean_a = np.zeros(n_t * n_a)
    Pt, mt = P0.copy(), A0.copy()
    blocks = []
    for t in range(n_t):
        blocks.append(Pt.copy())
        mean_a[t * n_a : (t + 1) * n_a] = mt
        Pt, mt = T_MAT @ Pt @ T_MAT.T + Q_MAT, T_MAT @ mt
    for i in range(n_t):
        for j in range(i, n_t):
            c = np.linalg.matrix_power(T_MAT, j - i) @ blocks[i]  # Cov(a_j, a_i) = T^(j-i) Var(a_i)
            cov_a[j * n_a : (j + 1) * n_a, i * n_a : (i + 1) * n_a] = c
            cov_a[i * n_a : (i + 1) * n_a, j * n_a : (j + 1) * n_a] = c.T
    seen = [t for t in range(n_t) if not np.isnan(y[t, 0])]
    Zb = np.zeros((len(seen), n_t * n_a))
    for k, t in enumerate(seen):
        Zb[k, t * n_a : (t + 1) * n_a] = Z_MAT[0]
    Vy = Zb @ cov_a @ Zb.T + H_MAT[0, 0] * np.eye(len(seen))
    gain = cov_a @ Zb.T @ np.linalg.inv(Vy)
    yo = y[seen, 0]
    mean = mean_a + gain @ (yo - Zb @ mean_a)
    cov = cov_a - gain @ Zb @ cov_a
    return mean.reshape(n_t, n_a), cov


def test_smoother_matches_the_exact_gaussian_conditional_with_a_missing_observation():
    n_t = 7
    y = rng.normal(size=(n_t, 1))
    y[3, 0] = np.nan  # a gap in the middle
    res = kalman_smoother(y, Z_MAT, H_MAT, T_MAT, Q_MAT, A0, P0)
    mean, cov = _joint_conditional(y, n_t)
    np.testing.assert_allclose(res.smoothed_state, mean, atol=1e-10)
    for t in range(n_t):
        np.testing.assert_allclose(
            res.smoothed_cov[t], cov[2 * t : 2 * t + 2, 2 * t : 2 * t + 2], atol=1e-10
        )
    np.testing.assert_allclose(
        res.smoothed_state[-1], res.filtered.filtered_state[-1]
    )  # last period: no future


def test_smoothing_never_increases_uncertainty():
    y = rng.normal(size=(40, 1))
    res = kalman_smoother(y, Z_MAT, H_MAT, T_MAT, Q_MAT, A0, P0)
    f = kalman_filter(y, Z_MAT, H_MAT, T_MAT, Q_MAT, A0, P0)
    filt_P = f.predicted_cov - np.einsum("tij,jk,tkl->til", f.gains, Z_MAT, f.predicted_cov)
    gap = filt_P - res.smoothed_cov
    assert min(np.linalg.eigvalsh(0.5 * (g + g.T)).min() for g in gap) > -1e-10


def test_stationary_covariance_is_what_the_filter_converges_to():
    P, K = kalman_stationary(Z_MAT, H_MAT, T_MAT, Q_MAT)
    f = kalman_filter(rng.normal(size=(300, 1)), Z_MAT, H_MAT, T_MAT, Q_MAT, A0, P0)
    np.testing.assert_allclose(f.predicted_cov[-1], P, atol=1e-10)
    np.testing.assert_allclose(f.gains[-1], K, atol=1e-10)
    resid = (
        Q_MAT
        + T_MAT @ P @ T_MAT.T
        - T_MAT @ P @ Z_MAT.T @ np.linalg.inv(Z_MAT @ P @ Z_MAT.T + H_MAT) @ Z_MAT @ P @ T_MAT.T
    )
    np.testing.assert_allclose(resid, P, atol=1e-10)


def test_stationary_rejects_a_singular_or_inconsistent_system():
    import pytest

    from dynecon.core.errors import ValidationError

    with pytest.raises(ValidationError):
        kalman_stationary(Z_MAT, H_MAT, np.eye(3), Q_MAT)
    with pytest.raises(ValidationError):
        kalman_stationary(
            np.zeros((1, 2)), np.zeros((1, 1)), T_MAT, np.zeros((2, 2))
        )  # nothing observed


def test_filter_refuses_an_unusable_innovation_covariance_with_a_clear_error():
    # Found by the fuzz contract on macOS: slogdet accepted F, then inv raised a raw LinAlgError.
    from dynecon.core import DyneconError

    args = (
        np.array([[0.0, 0.0]]),
        np.array([[1.5], [2.0]]),
        np.zeros((2, 2)),
        np.array([[0.0]]),
        np.array([[0.0]]),
        np.array([0.0]),
        np.array([[3.33231387e15]]),
    )
    for f in (kalman_filter, kalman_smoother):
        try:
            out = f(*args)
        except DyneconError:
            continue
        assert np.isfinite(out.loglik if hasattr(out, "loglik") else 0.0)
