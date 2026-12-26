"""Permanent household types against the one-asset results of Kaplan and Violante (WP 30013)."""

import warnings

import numpy as np
import pytest

from dynecon import models, solve
from dynecon.core import GridWarning, ValidationError
from dynecon.models import aiyagari
from dynecon.models.household_types import (
    calibrate_population,
    equilibrium_population,
    income_process,
    solve_population,
    stationary_distribution_with_death,
)
from dynecon.numerics.markov import markov_paths, stationary_distribution
from dynecon.simulation.distribution import stationary_distribution_young
from dynecon.simulation.mpc import average_mpc

COARSE = {"n_a": 100, "n_persistent": 7, "n_transitory": 3}
SMALL = {"n_a": 60, "n_persistent": 3, "n_transitory": 3}
EARNINGS = 67_000  # mean annual, dollars; one unit of model wealth is a quarter of it


def paper_mpcs(pop) -> tuple[float, float]:
    """Mean quarterly and annual MPC out of $500; the paper pays it before interest."""
    x, quarterly, annual = 500 / (EARNINGS / 4), 0.0, 0.0
    for w, sol, mu in zip(pop.weights, pop.solutions, pop.distributions, strict=True):
        gross = 1.0 + sol.params["r"]
        quarterly += w * gross * average_mpc(sol, mu, gross * x)
        annual += w * gross * average_mpc(sol, mu, gross * x, 4, sol.params["survival"])
    return quarterly, annual


def paper_statistics(pop) -> list[float]:
    """Median wealth, % of households below $1k/5k/10k/50k/100k, % held by the top 10%."""
    below = [100 * pop.share_below(4 * d / EARNINGS) for d in (1e3, 5e3, 1e4, 5e4, 1e5)]
    return [pop.median_wealth / 4, *below, 100 * pop.top_share()]


@pytest.mark.parametrize("over", [{}, {"arrival_transitory": 1.0, "rho": 0.5}, {"n_persistent": 4}])
def test_income_matches_the_exact_second_moments(over) -> None:
    p = {"rho": 0.988, "var_persistent": 0.0439, "arrival_persistent": 0.25}
    p |= {"var_transitory": 0.6376, "arrival_transitory": 0.25, **over}
    shock = income_process(**p)
    pi = stationary_distribution(shock.P)
    assert pi @ shock.values == pytest.approx(1.0, abs=1e-12)
    x = np.log(shock.values)
    x = x - pi @ x
    var_z = p["arrival_persistent"] * p["var_persistent"] / (1 - p["rho"] ** 2)
    var_e = p["arrival_transitory"] * p["var_transitory"]
    assert pi @ x**2 == pytest.approx(var_z + var_e, rel=1e-9)
    ahead = x
    for lag in range(1, 9):
        ahead = shock.P @ ahead
        assert (pi * x) @ ahead == pytest.approx(p["rho"] ** lag * var_z, rel=1e-9)


def test_income_reproduces_the_annual_moments_the_paper_targets() -> None:
    shock, rng, n = income_process(), np.random.default_rng(0), 100_000
    pi = stationary_distribution(shock.P)
    paths = markov_paths(shock.P, 24, rng.choice(pi.size, n, p=pi), rng.random((23, n)))
    annual = np.log(shock.values[paths].reshape(6, 4, n).sum(axis=1))
    got = [annual[0].var(), (annual[1] - annual[0]).var(), (annual[5] - annual[0]).var()]
    np.testing.assert_allclose(got, [0.504, 0.142, 0.295], atol=0.012)


def test_baseline_wealth_distribution() -> None:
    x, pop = calibrate_population(lambda b: [{"beta": b**0.25}], (0.97, 0.985), 16.4, **COARSE)
    assert x == pytest.approx(0.980, abs=1e-3)
    assert pop.mean_wealth == pytest.approx(16.4, rel=1e-3)
    median, *below, top = paper_statistics(pop)
    assert median == pytest.approx(1.3, abs=0.1)
    np.testing.assert_allclose(below, [2.5, 11.6, 18.5, 40.3, 51.9], atol=2.0)
    # known mismatch: the paper reports 46.6. Finer grids give 52 to 54, and the paper itself has
    # 52.6 when the same shocks arrive every quarter (its Table E.2), which this model reproduces.
    assert top == pytest.approx(52.5, abs=1.5)
    np.testing.assert_allclose(paper_mpcs(pop), [0.046, 0.146], atol=0.012)


@pytest.mark.parametrize(
    "types_at, bracket, beta, expected, mpcs",
    [
        (  # Table 3, column 3: steps of 0.01 in the *quarterly* discount factor
            lambda b: [{"beta": b**0.25 + k * 0.01} for k in (-2, -1, 0, 1, 2)],
            (0.91, 0.917),
            0.915,
            [0.2, 10.0, 35.9, 49.7, 74.5, 81.0, 87.9],
            [0.186, 0.478],
        ),
        (  # column 7: annual returns of -3, 1 and 5 per cent
            lambda b: [{"beta": b**0.25, "r": r / 4} for r in (-0.03, 0.01, 0.05)],
            (0.945, 0.957),
            0.954,
            [0.3, 5.5, 23.7, 35.8, 62.5, 71.5, 74.0],
            [0.116, 0.331],
        ),
    ],
    ids=["patience", "returns"],
)
def test_heterogeneous_wealth_distributions(types_at, bracket, beta, expected, mpcs) -> None:
    x, pop = calibrate_population(types_at, bracket, 16.4, **COARSE)
    assert x == pytest.approx(beta, abs=1e-3)
    median, *rest = paper_statistics(pop)
    assert median == pytest.approx(expected[0], abs=0.06)
    np.testing.assert_allclose(rest, expected[1:], atol=2.0)
    np.testing.assert_allclose(paper_mpcs(pop), mpcs, atol=0.012)


def test_accounting_identities_and_pooling() -> None:
    weights = [0.3, 0.7]
    pop = solve_population([{"beta": 0.98}, {"beta": 0.99}], weights, **SMALL)
    means = []
    for sol, mu in zip(pop.solutions, pop.distributions, strict=True):
        a, z = sol.grids["assets"][:, None], sol.grids["income"]
        assert mu.sum() == pytest.approx(1.0, abs=1e-10) and mu.min() >= 0.0
        assert mu[0].sum() >= 0.005  # at least the newborns hold nothing
        np.testing.assert_allclose(
            mu.sum(axis=0), stationary_distribution(sol.model.shock_process("income").P), atol=1e-9
        )
        mean, saved = (mu * a).sum(), (mu * sol.policy["assets_next"]).sum()
        assert mean == pytest.approx(0.995 * saved, abs=1e-7)  # the dead leave nothing
        spent = (mu * sol.policy["consumption"]).sum()
        assert spent + saved == pytest.approx(1.0025 * mean + (mu * z).sum(), abs=1e-7)
        means.append(mean)
    assert means[0] < means[1]
    assert pop.wealth_mass.sum() == pytest.approx(1.0, abs=1e-10)
    assert pop.mean_wealth == pytest.approx(np.dot(weights, means), rel=1e-10)


def test_types_order_and_identical_types() -> None:
    low, high = solve_population([{"r": 0.0}, {"r": 0.005}], **SMALL).distributions
    assert np.all(np.cumsum(high.sum(1)) <= np.cumsum(low.sum(1)) + 1e-9)  # dominance
    one = solve_population([{}], **SMALL)
    two = solve_population([{}, {}], [0.25, 0.75], **SMALL)
    np.testing.assert_allclose(two.wealth_mass, one.wealth_mass, atol=1e-12)
    # a type with its own asset grid: pooling works on the union of the grids
    mixed = solve_population([{}, {"a_max": 1500.0}], **SMALL)
    assert mixed.wealth_grid.size > one.wealth_grid.size
    assert mixed.mean_wealth == pytest.approx(one.mean_wealth, rel=0.02)


def test_death_limits() -> None:
    immortal = solve_population([{"survival": 1.0, "beta": 0.98}], **SMALL)
    np.testing.assert_allclose(
        immortal.distributions[0], stationary_distribution_young(immortal.solutions[0])
    )
    nearly = solve_population([{"survival": 1.0 - 1e-6, "beta": 0.98}], **SMALL)
    np.testing.assert_allclose(nearly.wealth_mass, immortal.wealth_mass, atol=1e-4)


def test_patience_above_the_infinite_life_limit_is_allowed_only_with_enough_death() -> None:
    fast = {"beta": 0.9985, "r": 0.0025}  # beta (1 + r) = 1.001
    with warnings.catch_warnings():
        warnings.simplefilter("error", GridWarning)
        assert solve_population([fast], **SMALL).mean_wealth > 50.0
    with pytest.raises(ValidationError, match="type 1: beta"):
        solve_population([{}, {**fast, "survival": 0.9995}], **SMALL)


def test_equilibrium_with_one_type_is_the_aiyagari_economy() -> None:
    eq = aiyagari.equilibrium(sigma=1.0, rho=0.9, sigma_e=0.2, n_a=150, a_max=200.0)
    same = dict(rho=0.9, var_persistent=0.2**2, arrival_persistent=1.0, n_persistent=7)
    grid = dict(n_transitory=1, n_a=150, a_max=200.0 / eq.aggregates["wage"], curvature=4.0)
    r, _ = equilibrium_population([{"beta": 0.96}], delta=0.08, survival=1.0, **same, **grid)
    assert r == pytest.approx(eq.price, abs=1e-8)


def test_equilibrium_with_types_clears_the_markets() -> None:
    types, weights = [{"beta": 0.98}, {"beta": 0.99}], [0.7, 0.3]
    r, pop = equilibrium_population(types, weights, alpha=0.36, delta=0.015, **SMALL)
    capital = pop.mean_wealth
    assert capital == pytest.approx(0.36 / 0.64 / (r + 0.015), rel=1e-6)
    uses = sum(
        w * (mu * (sol.policy["consumption"] + sol.policy["assets_next"])).sum()
        for w, sol, mu in zip(pop.weights, pop.solutions, pop.distributions, strict=True)
    )
    assert uses - (1 - 0.015) * capital == pytest.approx(1 / 0.64, rel=1e-6)  # output over the wage
    r_patient, _ = equilibrium_population(types, [0.3, 0.7], delta=0.015, **SMALL)
    assert r_patient < r  # more patient households, more capital


def test_bad_inputs_are_refused() -> None:
    for bad in ([{"r": 0.01}], [], "x", [{"beta": 2.0}], [{"beta": "x"}], [{"bogus": 1.0}]):
        with pytest.raises(ValidationError):
            equilibrium_population(bad, **SMALL)
    for weights in ([0.5, 0.6], [1.5, -0.5], [1.0], [np.nan, 1.0]):
        with pytest.raises(ValidationError, match="weight"):
            solve_population([{}, {}], weights, **SMALL)
    with pytest.raises(ValidationError, match="at least one type"):
        solve_population([])
    with pytest.raises(ValidationError, match="sequence of mappings"):
        solve_population([0.98])
    with pytest.raises(ValidationError, match="unknown model option"):
        solve_population([{"patience": 0.9}])
    with pytest.raises(ValidationError, match="must be odd"):
        income_process(n_transitory=4)
    with pytest.raises(ValidationError, match="arrival_persistent"):
        income_process(arrival_persistent=0.0)

    def types_at(b):
        return [{"beta": b}]

    with pytest.raises(ValidationError, match="cannot be reached"):
        calibrate_population(types_at, (0.95, 0.96), 16.4, **SMALL)
    with pytest.raises(ValidationError, match="too high"):
        calibrate_population(types_at, (0.99, 0.9999), 16.4, r=0.01, **SMALL)
    with pytest.raises(ValidationError, match="lo < hi"):
        calibrate_population(types_at, (0.99, 0.98), 16.4)
    other = models.load("consumption_savings", n_a=10, n_z=2).compile()
    with pytest.raises(ValidationError, match="household_types"):
        stationary_distribution_with_death(solve(other))
