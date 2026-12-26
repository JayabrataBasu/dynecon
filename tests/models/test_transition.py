"""Aiyagari transition after a one-off TFP shock."""

import numpy as np
import pytest

from dynecon.core import ConvergenceWarning, GridWarning, ValidationError
from dynecon.models import aiyagari

KW = dict(sigma=2.0, rho=0.9, sigma_e=0.1, n_a=80, n_z=5)


def test_no_shock_stays_in_the_steady_state() -> None:
    path = aiyagari.transition(np.ones(40), **KW)
    k_ss = path.steady_state.aggregates["capital_supply"]
    assert path.converged
    np.testing.assert_allclose(path.capital, k_ss, rtol=1e-5)
    np.testing.assert_allclose(path.r, path.steady_state.price, atol=1e-6)


def test_tfp_shock_satisfies_the_resource_constraint_and_dies_out() -> None:
    tfp = 1.0 + 0.01 * 0.8 ** np.arange(200)
    path = aiyagari.transition(tfp, **KW)
    assert isinstance(path, aiyagari.TransitionPath) and path.converged
    capital_next = np.append(path.capital[1:], path.capital_end)
    # goods market clearing is not imposed by the solver, so it checks the whole path
    gap = path.consumption + capital_next - (1 - 0.08) * path.capital - path.output
    assert np.max(np.abs(gap)) < 1e-5 * path.output[0]
    k_ss = path.capital[0]
    assert path.capital.max() > k_ss * 1.001  # households save part of the windfall
    assert abs(path.capital_end / k_ss - 1) < 1e-3
    assert path.r[0] > path.steady_state.price  # capital is fixed on impact


def test_permanent_change_moves_between_the_two_steady_states() -> None:
    old = aiyagari.equilibrium(**KW)
    path = aiyagari.transition(np.ones(200), initial=old, **{**KW, "delta": 0.07})
    new = aiyagari.equilibrium(**{**KW, "delta": 0.07})
    assert path.converged
    np.testing.assert_allclose(path.capital[0], old.aggregates["capital_supply"], rtol=1e-6)
    np.testing.assert_allclose(path.capital_end, new.aggregates["capital_supply"], rtol=1e-3)
    capital_next = np.append(path.capital[1:], path.capital_end)
    gap = path.consumption + capital_next - (1 - 0.07) * path.capital - path.output
    assert np.max(np.abs(gap)) < 1e-5 * path.output[0]


def test_initial_equal_to_the_new_steady_state_changes_nothing() -> None:
    old = aiyagari.equilibrium(**KW)
    path = aiyagari.transition(np.ones(20), initial=old, **KW)
    np.testing.assert_allclose(path.capital, old.aggregates["capital_supply"], rtol=1e-5)


def test_initial_must_be_a_comparable_economy() -> None:
    old = aiyagari.equilibrium(**KW)
    with pytest.raises(ValidationError, match="income process"):
        aiyagari.transition(np.ones(5), initial=old, **{**KW, "rho": 0.5})
    with pytest.raises(ValidationError, match="aiyagari.equilibrium"):
        aiyagari.transition(np.ones(5), initial="x", **KW)
    with pytest.warns(GridWarning, match="initial wealth"):
        aiyagari.transition(np.ones(200), initial=old, **{**KW, "a_max": 15.0})


def test_bad_paths_are_refused_and_short_ones_warn() -> None:
    for bad in ([], [1.0, -1.0], [np.nan], np.ones((2, 2))):
        with pytest.raises(ValidationError):
            aiyagari.transition(bad, **KW)
    with pytest.warns(ConvergenceWarning, match="lengthen"):
        aiyagari.transition(np.full(5, 1.02), **KW)
    with pytest.warns(ConvergenceWarning, match="lengthen"):  # small shocks count too
        aiyagari.transition(1.0 + 1e-3 * 0.8 ** np.arange(20), **KW)
    with pytest.raises(ValidationError, match="damping"):
        aiyagari.transition([1.0], damping=0.0, **KW)


@pytest.mark.parametrize("change", [{"sigma": 0.5}, {"sigma": 1.0}, {"delta": 0.3}])
def test_defaults_converge_where_plain_damping_diverged(change: dict[str, float]) -> None:
    kw = {**KW, "rho": 0.6, "sigma_e": 0.2, **change}
    path = aiyagari.transition(1.0 + 0.01 * 0.9 ** np.arange(150), **kw)
    capital_next = np.append(path.capital[1:], path.capital_end)
    gap = path.consumption + capital_next - (1 - kw.get("delta", 0.08)) * path.capital - path.output
    assert path.converged and np.max(np.abs(gap)) < 1e-5 * path.output[0]
