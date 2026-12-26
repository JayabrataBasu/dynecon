"""Mortensen-Pissarides model against its closed forms."""

import numpy as np
import pytest

from dynecon import models, solve
from dynecon.core import ValidationError
from dynecon.models import search
from dynecon.solvers.perturbation import irf

P = {k: v.value for k, v in search.PARAMS.items()}
SS = {k: v for k, v in P.items() if k not in ("rho", "sigma_e")}


def test_steady_state_satisfies_free_entry_and_flow_balance() -> None:
    x = search.steady_state(**SS)
    assert x["theta"] == pytest.approx(1.0, abs=1e-3)  # what the vacancy cost is calibrated to
    assert P["s"] * (1 - x["u"]) == pytest.approx(x["finding"] * x["u"])
    filling = x["finding"] / x["theta"]
    job = (1 - x["wage"]) / (1 - P["beta"] * (1 - P["s"]))  # discounted profits of a match
    assert P["c"] / filling == pytest.approx(P["beta"] * job)


@pytest.mark.parametrize("over", [{}, {"b": 0.9}, {"rho": 0.5, "eta": 0.5, "gamma": 0.3, "c": 1.0}])
def test_tightness_response_matches_the_closed_form(over) -> None:
    sol = solve(models.load("search", **over).compile())
    expected = search.tightness_elasticity(
        **{k: v for k, v in {**P, **over}.items() if k != "sigma_e"}
    )
    np.testing.assert_allclose(sol.F[0], [0.0, expected], atol=1e-6)


def test_boom_lowers_unemployment_and_high_outside_option_amplifies() -> None:
    low = irf(solve(models.load("search").compile()), "eps_z")
    high = irf(solve(models.load("search", b=0.9).compile()), "eps_z")
    assert low["u"][0] == 0.0 and low["u"][1:].max() < 0.0
    assert high["theta"][0] > 3 * low["theta"][0]


def test_impossible_parameters_are_refused() -> None:
    with pytest.raises(ValidationError, match="job-finding"):
        search.steady_state(**{**SS, "c": 0.001})
    with pytest.raises(ValidationError):
        search.steady_state(**{**SS, "b": 1.0})
