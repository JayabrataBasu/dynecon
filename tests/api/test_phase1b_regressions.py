"""Regressions for defects the Phase 1b pipeline fuzzing found: clear errors, not raw ones."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from builders import consumption_savings  # noqa: E402

import dynecon as ek  # noqa: E402
from dynecon.core.errors import ValidationError  # noqa: E402
from dynecon.estimation.moments import MomentSet, MomentTarget, model_moments  # noqa: E402
from dynecon.estimation.smm import make_moment_fn, smm  # noqa: E402
from dynecon.experiment.welfare import cev  # noqa: E402
from dynecon.models import mccall, rbc  # noqa: E402
from dynecon.simulation import simulate, simulate_irf  # noqa: E402
from dynecon.solvers.equilibrium import solve_stationary_equilibrium  # noqa: E402


@pytest.fixture(scope="module")
def sol():
    return ek.solve(consumption_savings(n_a=30, n_z=3).compile())


def test_mccall_n_w_is_capped():
    with pytest.raises(ValidationError, match="n_w"):
        mccall.build(n_w=10**6)


def test_rbc_steady_state_unrepresentable():
    with pytest.raises(ValidationError):
        rbc.steady_state(0.75, 3.8e-146, 0.0)


@pytest.mark.parametrize("bad", ["3", 2.5, None, float("nan")])
def test_simulate_rejects_bad_counts(sol, bad):
    with pytest.raises(ValidationError):
        simulate(sol, n_periods=bad)
    with pytest.raises(ValidationError):
        simulate_irf(sol, horizon=bad)


def test_model_moments_bad_pair_name(sol):
    sim = simulate(sol, n_periods=5, n_agents=2)
    with pytest.raises(ValidationError):
        model_moments(sim, ["corr:assets"])
    with pytest.raises(ValidationError):
        model_moments(sim, ["corr:assets:nope"])


def test_make_moment_fn_sim_options():
    ms = MomentSet((MomentTarget("mean_assets", 0.0),))
    with pytest.raises(ValidationError):
        make_moment_fn(ms, None, {})
    with pytest.raises(ValidationError):
        make_moment_fn(ms, None, {"n_periods": 5, "bogus": 1})


def test_cev_wrong_distribution_shape(sol):
    with pytest.raises(ValidationError):
        cev(sol, sol, np.ones((2, 2)))


def test_smm_rejects_tiny_n_sim():
    with pytest.raises(ValidationError):
        smm(None, ["x"], np.zeros(1), lambda m, s: np.zeros(1), n_obs=10, n_sim=1e-300)


def test_equilibrium_bad_tol_and_bracket():
    for kw in ({"tol": -1.0}, {"bracket": (float("nan"), 1.0)}):
        args = {"bracket": (0.0, 0.02), "tol": 1e-6, **kw}
        with pytest.raises(ValidationError):
            solve_stationary_equilibrium(None, "r", args["bracket"], None, tol=args["tol"])


def test_non_numeric_parameter_is_a_specification_error():
    with pytest.raises(Exception, match="not a number"):
        mccall.build(beta="3").compile()


def test_price_one_period_claim_checks_payoff():
    from dynecon.models import lucas_tree
    from dynecon.solvers.pricing import price_one_period_claim

    s = ek.solve(lucas_tree.build(n_z=5).compile())
    for bad in ({}, np.ones(4), np.full(5, np.nan), None):
        with pytest.raises(ValidationError):
            price_one_period_claim(s, bad)


def test_elasticities_rejects_bad_metric_and_step():
    from dynecon.experiment.sweep import elasticities

    m = consumption_savings(n_a=20, n_z=2).compile()
    with pytest.raises(ValidationError):
        elasticities(m, ["beta"], lambda s: 1.0, rel_change=1.5)
    with pytest.raises(ValidationError):
        elasticities(m, ["beta"], lambda s: float("nan"), rel_change=0.01)


jax_only = pytest.mark.skipif(
    pytest.importorskip("importlib").util.find_spec("jax") is None, reason="needs JAX"
)


@jax_only
def test_jax_estimation_inputs_are_checked():
    from dynecon.estimation.kalman_jax import kalman_loglik_jax
    from dynecon.estimation.sensitivity import stationary_moments
    from dynecon.estimation.smm_exact import quasi_posterior, smm_exact
    from dynecon.solvers.batch import solve_many

    model = consumption_savings(n_a=10, n_z=2).compile()
    ok = lambda mu, c, a_next, a_grid, z, p: [(mu * c).sum()]  # noqa: E731
    with pytest.raises(ValidationError):
        stationary_moments(model, ["beta", "beta"], ok)
    with pytest.raises(ValidationError):
        stationary_moments(model, ["beta"], lambda *a: [float("nan")])
    with pytest.raises(ValidationError):
        stationary_moments(model, ["beta"], lambda *a: "x")
    omega = np.eye(1)
    for bad in ({"n_obs": 0}, {"n_obs": 2.5}):
        with pytest.raises(ValidationError):
            smm_exact(model, ["beta"], [1.0], ok, omega, **bad)
    with pytest.raises(ValidationError):
        smm_exact(model, [], [1.0], ok, omega, n_obs=10)
    with pytest.raises(ValidationError):
        quasi_posterior(model, ["beta"], [1.0], ok, np.full((1, 1), np.nan), n_obs=10)
    for grid in (None, {"beta": 3}, [1.0], {"beta": [float("nan")]}):
        with pytest.raises(ValidationError):
            solve_many(model, grid)
    with pytest.raises(ValidationError):
        kalman_loglik_jax(
            np.zeros((3, 1)), np.eye(2), np.eye(1), np.eye(2), np.eye(2), np.zeros(2), np.eye(2)
        )


def test_bootstrap_se_does_not_overflow_on_huge_values():
    from dynecon.core.errors import DyneconError
    from dynecon.simulation.moments import block_bootstrap_se

    for seed in range(50):  # the random draw decides which values are resampled
        try:
            se = block_bootstrap_se(np.array([1.5674e174, 0.0]), np.mean, 1, 2, seed)
        except DyneconError:
            continue
        assert np.isfinite(se)
    x = np.random.default_rng(0).normal(size=200)
    assert 0.0 < block_bootstrap_se(x, np.mean, 5, 200, 1) < 1.0  # ordinary data is unaffected
