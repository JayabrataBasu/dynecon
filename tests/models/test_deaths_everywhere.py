"""Households that die: every cross-section must know about it."""

import numpy as np
import pytest

import dynecon as ek
from dynecon.core.errors import ModelSpecificationError, ValidationError
from dynecon.estimation import smm
from dynecon.experiment.policy import PolicyExperiment
from dynecon.models import consumption_savings, household_types
from dynecon.simulation import simulate
from dynecon.simulation.distribution import (
    aggregate,
    build_transition_matrix,
    stationary_distribution_young,
)
from dynecon.simulation.mpc import average_mpc

SMALL = {"n_a": 60, "n_persistent": 3, "n_transitory": 3}


def _wealth(**kw: float) -> float:
    sol = ek.solve(household_types.build(**SMALL, **kw).compile(), tol=1e-13)
    return aggregate(stationary_distribution_young(sol, tol=1e-14), sol.grids["assets"][:, None])


def test_distribution_solves_the_equation_with_deaths() -> None:
    sol = ek.solve(household_types.build(**SMALL).compile())
    s, mu = sol.params["survival"], stationary_distribution_young(sol)
    assert s < 1.0
    born = np.zeros_like(mu)
    born[0] = mu.sum(axis=0)  # income does not depend on age, so this is its stationary share
    after = s * (build_transition_matrix(sol).T @ mu.ravel()).reshape(mu.shape) + (1 - s) * born
    np.testing.assert_allclose(after, mu, atol=1e-10)
    assert average_mpc(sol, mu, 0.1, 8) == average_mpc(sol, mu, 0.1, 8, survival=s)
    with pytest.raises(ValidationError, match="die"):
        simulate(sol, n_periods=5)


def test_policy_experiment_counts_deaths() -> None:
    out = PolicyExperiment(household_types.build(**SMALL), {"survival": 0.99}).run()
    for mu, kw in zip(out.distributions.values(), ({}, {"survival": 0.99}), strict=True):
        grid = out.baseline.grids["assets"][:, None]
        assert aggregate(mu, grid) == pytest.approx(_wealth(**kw), rel=1e-6)


def test_exact_derivatives_count_deaths() -> None:
    pytest.importorskip("jax")
    from dynecon.estimation.sensitivity import stationary_moments

    model = household_types.build(**SMALL).compile()
    m, G = stationary_moments(
        model, ["beta", "survival"], lambda mu, c, a_next, a, z, p: (mu * a[:, None]).sum()
    )
    assert m[0] == pytest.approx(_wealth(), rel=1e-8)
    for i, (name, h) in enumerate((("beta", 1e-6), ("survival", 1e-6))):
        x = model.parameters.values[name]
        slope = (_wealth(**{name: x + h}) - _wealth(**{name: x - h})) / (2 * h)
        assert G[0, i] == pytest.approx(slope, rel=1e-4)


def test_smm_needs_omega_when_moments_are_not_random() -> None:
    model = consumption_savings.build(n_a=30).compile()
    args = (model, ["beta"], [0.9, 0.2], lambda m, seed: [m.p.beta, m.p.beta**2])
    with pytest.raises(ValidationError, match="omega"):
        smm(*args, n_obs=100, max_iter=40)
    assert smm(*args, n_obs=100, max_iter=40, omega=np.eye(2)).std_errors[0] > 0.0


def test_marginal_return_must_be_the_slope_of_resources() -> None:
    model = consumption_savings.build(n_a=30)
    model.compile()
    model._problem = type(model._problem)(
        **{**vars(model._problem), "marginal_return": lambda a, z, p: 1.05 + 0.0 * a}
    )
    with pytest.raises(ModelSpecificationError, match="slope of resources"):
        model.compile()
