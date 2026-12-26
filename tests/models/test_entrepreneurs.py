"""Business owners with a borrowing limit (Boar and Midrigan 2023)."""

import numpy as np
import pytest

from dynecon.core.errors import ValidationError
from dynecon.models import entrepreneurs

SMALL = {"n_a": 60, "n_labour": 3, "n_business": 3}


@pytest.fixture(scope="module")
def economy() -> entrepreneurs.EntrepreneurEconomy:
    return entrepreneurs.equilibrium(**SMALL)


@pytest.fixture(scope="module")
def flat_economy() -> entrepreneurs.EntrepreneurEconomy:
    return entrepreneurs.equilibrium(tax_slope=0.0, **SMALL)


def test_accounts_and_household_budgets(economy: entrepreneurs.EntrepreneurEconomy) -> None:
    x, p = economy, economy.parameters
    assert x.output == pytest.approx(1.0, abs=1e-6)
    assert x.distribution.sum() == pytest.approx(1.0, abs=1e-12)
    # The goods market is not imposed: new firms cost what they are worth.
    used = x.consumption + p["delta"] * x.capital + p["exit_rate"] * x.firm_value + x.spending
    assert used == pytest.approx(x.output, abs=1e-5)
    c, h, i = (x.policy[k] for k in ("consumption", "hours", "income"))
    a = x.wealth[:, None]
    np.testing.assert_allclose(i, x.r * a + x.policy["profit"] + x.wage * x.productivity * h)
    keep, s = 1.0 - p["tax_average"], p["tax_slope"]
    after_tax = keep * i ** (1.0 - s) / (1.0 - s) + x.transfer
    spent = (1.0 + p["tax_consumption"]) * c + x.policy["wealth_next"]
    np.testing.assert_allclose(spent, after_tax + a, rtol=1e-9)
    # Hours: the cost of effort equals what the last hour buys.
    pay = x.wage * x.productivity * keep * i**-s / (1.0 + p["tax_consumption"])
    np.testing.assert_allclose(h ** p["effort_curvature"], pay / c, rtol=1e-8)
    assert np.all(x.policy["capital"] <= p["leverage"] * a * (1.0 + 1e-12))
    assert np.all(x.policy["capital"][:, ~x.is_owner] == 0.0)


def test_replacing_a_flat_tax_by_itself_changes_nothing(
    flat_economy: entrepreneurs.EntrepreneurEconomy,
) -> None:
    out = entrepreneurs.reform(flat_economy, tax_labour=0.27, tax_capital=0.27, n_periods=20)
    assert np.max(np.abs(out.gains)) < 1e-5
    np.testing.assert_allclose(out.output, 1.0, atol=1e-4)
    np.testing.assert_allclose(out.r, flat_economy.r, atol=1e-5)
    assert abs(out.windfall) < 1e-5


def test_who_wins_from_each_tax(economy: entrepreneurs.EntrepreneurEconomy) -> None:
    kw = {"n_periods": 350}  # stars are rare and long-lived, so small economies settle slowly
    income = entrepreneurs.reform(economy, tax_labour=0.532, tax_capital=0.656, **kw)
    wealth = entrepreneurs.reform(
        economy, tax_labour=0.556, tax_capital=0.0, tax_wealth=0.043, **kw
    )
    for out in (income, wealth):
        assert out.goods_gap < 0.01  # a check: the solver does not impose this market
        assert out.gain_by_third[0] > out.gain_by_third[1] > out.gain_by_third[2]
    # The paper's result: taxing capital income is better on average and worse for owners.
    assert income.average_gain > wealth.average_gain > 0.0
    assert income.owner_gain < wealth.owner_gain
    owners = [out.final.moments()["owner_wealth_share"] for out in (income, wealth)]
    assert owners[1] > owners[0]


@pytest.mark.slow
def test_published_economy() -> None:
    """Table 1 of the paper, at its parameters. Its grids are not published."""
    got = entrepreneurs.equilibrium().moments()
    paper = {
        "wealth_to_income": (6.6, 0.25),
        "owner_wealth_share": (0.44, 0.01),
        "owner_income_share": (0.28, 0.01),
        "wealth_gini": (0.87, 0.01),
        "income_gini": (0.66, 0.02),
        "debt_to_capital": (0.34, 0.01),
        "constrained_capital": (0.43, 0.01),
    }
    for name, (value, tol) in paper.items():
        assert got[name] == pytest.approx(value, abs=tol), name


def test_bad_input(economy: entrepreneurs.EntrepreneurEconomy) -> None:
    with pytest.raises(ValidationError, match="unknown"):
        entrepreneurs.equilibrium(levrage=2.0)
    with pytest.raises(ValidationError, match="leverage"):
        entrepreneurs.equilibrium(leverage=0.5)
    with pytest.raises(ValidationError, match="tax_labour"):
        entrepreneurs.reform(economy, tax_labour=1.2, tax_capital=0.3)
    with pytest.raises(ValidationError, match="initial"):
        entrepreneurs.reform("x", tax_labour=0.3, tax_capital=0.3)  # type: ignore[arg-type]
