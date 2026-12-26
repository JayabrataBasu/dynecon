"""Capital tax reform with its transition: Domeij and Heathcote (2004) and accounting checks."""

from typing import Any

import numpy as np
import pytest

from dynecon.core import ValidationError
from dynecon.models import aiyagari, capital_tax
from dynecon.models._household_path import household_path


@pytest.fixture(scope="module")
def abolished() -> Any:
    return capital_tax.reform(capital_tax.equilibrium(), 0.0)


def test_steady_states_match_table_3(abolished: Any) -> None:
    old, new = abolished.initial.aggregates, abolished.final.aggregates
    assert old["capital"] / old["output"] == pytest.approx(3.36, abs=0.01)
    assert old["spending"] / old["output"] == pytest.approx(0.216, abs=1e-3)
    assert old["after_tax_r"] == pytest.approx(0.0284, abs=1e-4)
    assert abolished.tax_labour == pytest.approx(0.350, abs=1e-3)
    assert new["capital"] / new["output"] == pytest.approx(3.98, abs=0.01)
    assert new["spending"] / new["output"] == pytest.approx(0.196, abs=1e-3)
    assert new["after_tax_r"] == pytest.approx(0.0305, abs=2e-4)
    assert new["debt"] / new["output"] == pytest.approx(0.918, abs=0.015)


def test_welfare_matches_tables_4_and_5(abolished: Any) -> None:
    x = abolished
    assert isinstance(x, capital_tax.TaxReform) and x.converged
    assert x.average_gain == pytest.approx(-0.0142, abs=3e-4)
    assert x.aggregate_gain == pytest.approx(0.0023, abs=3e-4)
    assert x.distributional_gain == pytest.approx(-0.0165, abs=3e-4)
    assert x.in_favour == pytest.approx(0.271, abs=5e-3)
    np.testing.assert_allclose(x.gains[0], [-0.0488, -0.0475, -0.0209], atol=4e-4)  # no wealth


def test_goods_market_and_government_budget_along_the_path(abolished: Any) -> None:
    x, p, g = abolished, abolished.final.model.p, abolished.initial.aggregates
    invest = x.capital[1:] - (1 - p.delta) * x.capital[:-1]
    used = x.consumption[:-1] + g["spending"] + invest
    np.testing.assert_allclose(used, x.output[:-1], rtol=1e-4)  # not imposed by the solver
    # The capital tax is zero, so the labour tax pays for everything.
    debt = (1 + x.r) * x.debt + g["spending"] - x.tax_labour * x.wage
    np.testing.assert_allclose(debt[:-1], x.debt[1:], rtol=1e-8)
    assert x.debt[0] == pytest.approx(g["debt"], abs=1e-5)


def test_no_change_is_worth_nothing() -> None:
    eq = capital_tax.equilibrium(sigma=2.0, beta=0.95, n_a=100)
    x = capital_tax.reform(eq, 0.397, n_periods=60)
    assert x.tax_labour == pytest.approx(0.269, abs=1e-5)
    np.testing.assert_allclose(x.gains, 0.0, atol=2e-5)
    assert abs(x.average_gain) < 1e-5 and abs(x.aggregate_gain) < 1e-5


def test_paying_with_a_consumption_tax() -> None:
    x = capital_tax.reform(capital_tax.equilibrium(), 0.0, instrument="tax_consumption")
    assert x.tax_consumption == pytest.approx(0.093, abs=1e-3) and x.tax_labour == 0.269
    assert x.average_gain == pytest.approx(-0.0041, abs=3e-4)
    assert x.aggregate_gain == pytest.approx(0.0021, abs=3e-4)
    assert x.in_favour == pytest.approx(0.277, abs=5e-3)
    np.testing.assert_allclose(x.gains[0], [-0.0203, -0.0190, 0.0055], atol=4e-4)


def test_when_households_choose_hours() -> None:
    kw: dict[str, Any] = {"beta": 0.961, "frisch": 0.3, "productivity": (0.170, 0.847, 4.740)}
    x = capital_tax.reform(capital_tax.equilibrium(**kw), 0.0)
    assert x.tax_labour == pytest.approx(0.361, abs=1e-3)
    assert x.average_gain == pytest.approx(-0.0304, abs=6e-4)
    assert x.in_favour == pytest.approx(0.253, abs=8e-3)
    np.testing.assert_allclose(x.gains[0], [-0.0670, -0.0655, -0.0383], atol=6e-4)
    g, p = x.initial.aggregates, x.final.model.p  # type: ignore[union-attr]
    invest = x.capital[1:] - (1 - p.delta) * x.capital[:-1]
    np.testing.assert_allclose(
        x.consumption[:-1] + g["spending"] + invest, x.output[:-1], rtol=1e-4
    )
    # Hours respond to the wage after tax with the chosen elasticity.
    pay = (1 - x.tax_labour) * x.wage / ((1 - 0.269) * g["wage"])
    np.testing.assert_allclose(x.labour / g["labour"], pay**0.3, rtol=1e-10)


def test_small_elasticity_is_close_to_fixed_hours() -> None:
    def gain(f: float) -> Any:
        eq = capital_tax.equilibrium(frisch=f, n_a=80, sigma=1.5, beta=0.95)
        return capital_tax.reform(eq, 0.2, n_periods=100)

    fixed, nearly = gain(0.0), gain(1e-5)
    np.testing.assert_allclose(nearly.gains, fixed.gains, atol=2e-5)
    assert nearly.average_gain == pytest.approx(fixed.average_gain, abs=2e-5)


def test_constant_prices_reproduce_the_steady_state() -> None:
    eq = capital_tax.equilibrium(n_a=80)
    n, g = 30, eq.aggregates
    gross, pay = 1 + g["after_tax_r"], (1 - 0.269) * g["wage"]
    mu = eq.distribution
    assert mu is not None
    policy, held, cons, _ = household_path(
        eq, np.full(n, gross), pay * np.ones((n, 1)) * eq.grids["productivity"], gross, mu
    )
    np.testing.assert_allclose(policy[0][0], eq.policy["consumption"], rtol=1e-6)
    np.testing.assert_allclose(held, g["capital"] + g["debt"], rtol=1e-6)
    np.testing.assert_allclose(cons, g["consumption"], rtol=1e-6)


def test_bad_requests_are_refused() -> None:
    eq = capital_tax.equilibrium(n_a=60)
    for bad in (
        lambda: capital_tax.equilibrium(r=0.03),
        lambda: capital_tax.build(productivity=(1.0, 2.0)),
        lambda: capital_tax.reform(aiyagari.equilibrium(n_a=40, n_z=3), 0.0),
        lambda: capital_tax.reform(eq, 0.0, damping=0.0),
        lambda: capital_tax.reform(eq, 0.0, instrument="lottery"),
        lambda: capital_tax.reform(eq, float("nan")),
    ):
        with pytest.raises(ValidationError):
            bad()


def test_cev_refuses_hours() -> None:
    from dynecon import solve
    from dynecon.experiment import cev

    a, b = (
        solve(capital_tax.build(n_a=40, frisch=0.3, tax_labour=t).compile()) for t in (0.27, 0.35)
    )
    with pytest.raises(ValidationError, match="consumption only"):
        cev(a, b)
