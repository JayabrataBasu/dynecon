"""Marginal propensities to consume: limits, bounds, budget identities and validation."""

import numpy as np
import pytest
from builders import brock_mirman, consumption_savings, permanent_income

import dynecon as ek
from dynecon.core.errors import GridWarning, ValidationError
from dynecon.models.consumption_savings import mpc_perfect_foresight
from dynecon.simulation.distribution import (
    build_transition_matrix,
    stationary_distribution_young,
)
from dynecon.simulation.mpc import average_mpc, hand_to_mouth_share, mpc


@pytest.fixture(scope="module")
def sol():
    return ek.solve(consumption_savings(n_a=200, n_z=5, a_max=60.0, beta=0.94).compile())


@pytest.fixture(scope="module")
def mu(sol):
    return stationary_distribution_young(sol)


@pytest.fixture(scope="module")
def sol_r0():
    return ek.solve(consumption_savings(n_a=200, n_z=5, a_max=60.0, beta=0.94, r=0.0).compile())


@pytest.fixture(scope="module")
def sol_impatient():
    return ek.solve(consumption_savings(n_a=200, n_z=5, a_max=60.0, beta=0.85).compile())


@pytest.mark.parametrize("r", [0.02, 0.03])  # at r = 0 human wealth is unbounded: no such limit
def test_wealthy_households_approach_the_certainty_mpc(r: float) -> None:
    model = consumption_savings(n_a=300, n_z=3, a_max=2000.0, sigma_e=0.001, rho=0.0, r=r)
    exact = mpc_perfect_foresight(0.96, 2.0, r)
    # The interest rate matters here: a windfall received before interest would give R * exact.
    top = mpc(ek.solve(model.compile()), 0.1)[-20:]
    np.testing.assert_allclose(top, exact, rtol=2e-3)


def test_mpc_is_one_where_the_borrowing_limit_binds_after_the_windfall(sol_impatient) -> None:
    """Including windfalls much smaller than the first grid cell, where the limit stops binding."""
    a, a_next = sol_impatient.grids["assets"], sol_impatient.policy["assets_next"]
    binding = a_next[0] <= 1e-10
    x = 1e-3
    assert binding.sum() >= 3 and x < 0.05 * a[1]
    np.testing.assert_allclose(mpc(sol_impatient, x)[0, binding], 1.0, atol=1e-9)


def test_average_mpc_does_not_depend_on_the_grid() -> None:
    def average(n_a: int, horizon: int) -> float:
        s = ek.solve(consumption_savings(n_a=n_a, a_max=50.0).compile())
        return average_mpc(s, stationary_distribution_young(s), 0.0075, horizon)

    assert average(200, 1) == pytest.approx(average(2000, 1), rel=0.01)
    assert average(200, 4) == pytest.approx(average(2000, 4), rel=0.03)


@pytest.mark.parametrize("x", [0.01, 0.5, 5.0, -0.01, -0.2])
def test_mpc_lies_in_the_unit_interval_and_falls_with_wealth(sol, x: float) -> None:
    out = mpc(sol, x)
    assert out.shape == sol.policy["consumption"].shape
    assert out.min() > 0.0 and out.max() <= 1.0 + 1e-9
    assert np.all(np.diff(out, axis=0) <= 1e-6)


def test_concavity_makes_losses_cut_spending_more_than_gains_raise_it(sol) -> None:
    assert np.all(mpc(sol, -0.2) >= mpc(sol, 0.2) - 1e-9)
    assert np.all(mpc(sol, 0.1) >= mpc(sol, 1.0) - 1e-9)


def test_loss_below_the_grid_at_a_binding_limit_is_one_for_one(sol) -> None:
    j = 0
    while sol.policy["assets_next"][0, j] > 1e-10:
        j += 1
    room = sol.policy["cash_on_hand"].min()
    assert mpc(sol, -0.5 * room)[0, j] == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValidationError, match="borrowing limit"):
        mpc(sol, -room)


def test_negative_borrowing_limit_sets_the_feasible_loss() -> None:
    s = ek.solve(consumption_savings(n_a=80, n_z=3, a_min=-1.0, beta=0.9).compile())
    room = s.policy["cash_on_hand"].min() + 1.0
    out = mpc(s, -0.99 * room)
    assert 0.0 < out.min() and out.max() <= 1.0 + 1e-9
    with pytest.raises(ValidationError):
        mpc(s, -1.01 * room)


def test_impact_average_is_the_weighted_mean_and_ignores_the_scale_of_mu(sol, mu) -> None:
    direct = float(np.sum(mu * mpc(sol, 0.1)))
    assert average_mpc(sol, mu, 0.1) == pytest.approx(direct, abs=1e-14)
    assert average_mpc(sol, 7.0 * mu, 0.1) == pytest.approx(direct, abs=1e-14)


@pytest.mark.parametrize("survival", [1.0, 0.9])
@pytest.mark.parametrize("x", [0.3, -0.1])
def test_cumulative_mpc_matches_a_household_by_household_calculation(
    sol, mu, x: float, survival: float
) -> None:
    """Appendix D by backward recursion on expected consumption, not by moving the mass."""
    a, m, c = sol.grids["assets"], sol.policy["cash_on_hand"], sol.policy["consumption"]
    P = sol.model.shocks["income"].P
    T = build_transition_matrix(sol).toarray()
    n_z = c.shape[1]
    c_x = c + x * mpc(sol, x)  # c is the solver's, so agreement is to its tolerance
    saved = m + x - c_x
    expected = c.copy()  # E[c_t | state at the start of period 1]
    total = np.sum(mu * (c_x - c)) / x
    for t in range(1, 6):
        cont = expected @ P.T  # over (a', z)
        with_x = np.column_stack([np.interp(saved[:, j], a, cont[:, j]) for j in range(n_z)])
        without = (T @ expected.ravel()).reshape(c.shape)
        total += survival**t * np.sum(mu * (with_x - without)) / x
        assert average_mpc(sol, mu, x, t + 1, survival) == pytest.approx(total, abs=1e-8)
        expected = without


def test_cumulative_mpc_rises_to_one_without_interest(sol_r0) -> None:
    mu = stationary_distribution_young(sol_r0)
    path = [average_mpc(sol_r0, mu, 0.1, h) for h in (1, 2, 4, 20, 100, 1500)]
    assert np.all(np.diff(path) > 0.0)
    assert path[2] < 4 * path[0]
    assert path[-1] == pytest.approx(1.0, abs=1e-4)
    mortal = average_mpc(sol_r0, mu, 0.1, 1500, survival=0.98)
    assert path[0] < mortal < 0.99  # the dead leave part of the windfall unspent


def test_present_value_of_spending_equals_the_windfall(sol_impatient) -> None:
    R, mu = 1.03, stationary_distribution_young(sol_impatient)
    path = [average_mpc(sol_impatient, mu, 0.1, h) for h in range(1, 121)]
    flows = np.diff(path, prepend=0.0)
    assert np.sum(flows / R ** np.arange(flows.size)) == pytest.approx(1.0, abs=1e-3)
    assert path[-1] > 1.0


@pytest.mark.filterwarnings("ignore:beta")
def test_certainty_household_spends_the_annuity_value_each_period() -> None:
    """beta R = 1 without risk: a unit of cash raises consumption by 1 - 1/R for ever."""
    s = ek.solve(permanent_income(n_a=101, a_max=10.0).compile())
    mu = np.zeros((101, 1))
    mu[50] = 1.0
    per_period = 1.0 - 1.0 / 1.03
    np.testing.assert_allclose(mpc(s, 0.5), per_period, atol=1e-5)
    assert average_mpc(s, mu, 0.5, 4) == pytest.approx(4 * per_period, abs=1e-5)
    # Death with survival s: a geometric sum of the same annuity.
    expected = per_period * sum(0.9**t for t in range(4))
    assert average_mpc(s, mu, 0.5, 4, survival=0.9) == pytest.approx(expected, abs=1e-5)


def test_windfall_beyond_the_grid_warns(sol, mu) -> None:
    with pytest.warns(GridWarning, match="a_max"):
        average_mpc(sol, mu, 500.0, 2)


def test_nonlinear_resources_give_the_labour_share_as_income() -> None:
    """Brock-Mirman: cash on hand less the return on capital is (1 - alpha) y."""
    s = ek.solve(brock_mirman(n_k=200, n_z=3).compile())
    out = mpc(s, 1e-3)
    assert 0.0 < out.min() and out.max() <= 1.0 + 1e-9
    a = s.grids["k"][:, None]
    income = 0.64 * s.policy["cash_on_hand"]
    uniform = np.full(out.shape, 1.0 / out.size)
    assert hand_to_mouth_share(s, uniform, 0.5) == pytest.approx(np.mean(a < 0.5 * income))


def test_vfi_solution_is_accepted() -> None:
    model = consumption_savings(n_a=150, n_z=3, a_max=20.0, beta=0.9).compile()
    vfi, egm = ek.solve(model, method="vfi"), ek.solve(model)
    weights = stationary_distribution_young(egm)
    assert average_mpc(vfi, weights, 1.0) == pytest.approx(average_mpc(egm, weights, 1.0), abs=0.05)


def test_hand_to_mouth_share_counts_nodes_below_the_income_threshold(sol, mu) -> None:
    a, z = sol.grids["assets"], sol.model.shocks["income"].values
    expected = sum(mu[a < z[j] / 6, j].sum() for j in range(z.size))
    assert 0.0 < expected < 1.0
    assert hand_to_mouth_share(sol, mu, 1 / 6) == pytest.approx(expected, abs=1e-12)
    assert hand_to_mouth_share(sol, mu, 1e-9) == pytest.approx(mu[0].sum(), abs=1e-12)
    assert hand_to_mouth_share(sol, mu, 1e6) == pytest.approx(1.0)


def test_impatience_raises_the_hand_to_mouth_share_and_the_mpc(sol, mu, sol_impatient) -> None:
    mu_i = stationary_distribution_young(sol_impatient)
    assert hand_to_mouth_share(sol_impatient, mu_i, 1 / 24) > hand_to_mouth_share(sol, mu, 1 / 24)
    assert average_mpc(sol_impatient, mu_i, 0.01) > average_mpc(sol, mu, 0.01)


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf, "x", None, 1e-300])
def test_invalid_windfall(sol, bad) -> None:
    with pytest.raises(ValidationError):
        mpc(sol, bad)


def test_invalid_arguments(sol, mu) -> None:
    for kwargs in ({"horizon": 0}, {"horizon": 1.5}, {"survival": 0.0}, {"survival": 1.1}):
        with pytest.raises(ValidationError):
            average_mpc(sol, mu, 0.1, **kwargs)
    for bad_mu in (mu[:-1], -mu, 0.0 * mu, np.full_like(mu, np.nan)):
        with pytest.raises(ValidationError):
            average_mpc(sol, bad_mu, 0.1)
        with pytest.raises(ValidationError):
            hand_to_mouth_share(sol, bad_mu, 1 / 6)
    for bad in (0.0, -1.0, np.nan):
        with pytest.raises(ValidationError):
            hand_to_mouth_share(sol, mu, bad)


def test_solution_without_a_household_problem_is_refused(sol, mu) -> None:
    from dataclasses import replace

    with pytest.raises(ValidationError, match="saving"):
        mpc(replace(sol, model=None), 0.1)
