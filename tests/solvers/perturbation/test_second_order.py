"""Second-order perturbation against exact derivatives and simulated means."""

import numpy as np
import pytest

from dynecon import models, solve
from dynecon.core import ValidationError
from dynecon.model import Model, Param
from dynecon.solvers.perturbation import SecondOrderSolution, second_order, simulate_pruned

ALPHA, BETA = 0.33, 0.95


def _brock_mirman_levels():
    """k' = alpha beta exp(a) k^alpha, with k and c in levels so the policy has curvature."""
    k = (ALPHA * BETA) ** (1 / (1 - ALPHA))
    m = Model("bm_levels")
    m.params(rho=Param(0.9), sd=Param(0.02))
    m.set_problem(
        "dsge",
        variables=["k", "a", "c"],
        states=["k", "a"],
        shocks=["e"],
        equations=lambda yp, y, p: [
            yp.k + y.c - np.exp(y.a) * y.k**ALPHA,
            yp.a - p.rho * y.a,
            1 / y.c - BETA * ALPHA * np.exp(yp.a) * yp.k ** (ALPHA - 1) / yp.c,
        ],
        shock_loadings=lambda p: np.array([[0.0], [p.sd]]),
        steady_state=lambda p: np.array([k, 0.0, k**ALPHA - k]),
    )
    return solve(m.compile()), k


def test_matches_the_exact_policy_derivatives() -> None:
    sol, k = _brock_mirman_levels()
    so = second_order(sol)
    # k' = s exp(a) k^alpha and c = (1 - s) exp(a) k^alpha with s = alpha beta
    curve = np.array(
        [
            [ALPHA * (ALPHA - 1) * k ** (ALPHA - 2), ALPHA * k ** (ALPHA - 1)],
            [ALPHA * k ** (ALPHA - 1), k**ALPHA],
        ]
    )
    np.testing.assert_allclose(so.H[0], ALPHA * BETA * curve, rtol=1e-5)
    np.testing.assert_allclose(so.G[2], (1 - ALPHA * BETA) * curve, rtol=1e-5)
    np.testing.assert_allclose(so.H[1], 0.0, atol=1e-6)
    np.testing.assert_allclose(np.r_[so.g, so.h], 0.0, atol=1e-8)  # log utility: no risk term


def test_matches_schmitt_grohe_uribe_2004_growth_model() -> None:
    sd = 0.1  # the paper's shock has unit variance; risk terms scale with it
    kw = dict(alpha=0.3, beta=0.95, delta=1.0, sigma=2.0, rho=0.0, sigma_e=sd)
    so = second_order(solve(models.load("rbc", **kw).compile()))
    c = so.first.variables.index("c")
    np.testing.assert_allclose(so.G[c], [[-0.0051, -0.0171], [-0.0171, -0.0569]], atol=6e-5)
    np.testing.assert_allclose(so.H[0], [[-0.0070, -0.0233], [-0.0233, -0.0778]], atol=6e-5)
    np.testing.assert_allclose([so.g[c] / sd**2, so.h[0] / sd**2], [-0.1921, 0.4820], atol=6e-5)


def test_risk_correction_is_precautionary_and_scales_with_the_variance() -> None:
    def terms(sigma_e: float) -> SecondOrderSolution:
        return second_order(solve(models.load("rbc", sigma=2.0, sigma_e=sigma_e).compile()))

    low, high = terms(0.01), terms(0.02)
    i = low.first.variables.index("c")
    assert low.g[i] < 0.0 < low.h[0]  # consume less, hold more capital
    np.testing.assert_allclose(high.g, 4 * low.g, rtol=1e-4)
    np.testing.assert_allclose(high.G, low.G, atol=1e-6)


def test_simulated_mean_matches_the_closed_form_mean() -> None:
    so = second_order(solve(models.load("rbc", sigma=5.0, sigma_e=0.05, rho=0.5).compile()))
    path = simulate_pruned(so, 60_000, burn_in=1000, rng=0)
    first = simulate_pruned(  # same shocks without the second-order terms: a control variate
        SecondOrderSolution(so.first, 0 * so.G, 0 * so.H, 0 * so.g, 0 * so.h),
        60_000,
        burn_in=1000,
        rng=0,
    )
    for name in ("k", "c", "y"):
        assert abs(so.mean[name]) > 1e-4
        assert np.mean(path[name] - first[name]) == pytest.approx(so.mean[name], rel=0.1)


def test_other_solutions_are_refused() -> None:
    with pytest.raises(ValidationError):
        second_order(solve(models.load("brock_mirman").compile()))
    with pytest.raises(ValidationError):
        simulate_pruned("x", 10)
