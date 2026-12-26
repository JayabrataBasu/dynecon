"""Public debt with uninsured risk: accounting identities and Aiyagari-McGrattan (1998)."""

from typing import Any

import pytest

from dynecon.core import ModelSpecificationError, ValidationError
from dynecon.models import aiyagari, public_debt

GRID: dict[str, Any] = {"n_a": 120}


@pytest.fixture(scope="module")
def us() -> Any:
    return public_debt.equilibrium(**GRID)


def test_benchmark_matches_the_paper(us: Any) -> None:
    g = us.aggregates
    assert us.price == pytest.approx(0.045, abs=1e-3)
    assert g["after_tax_r"] == pytest.approx(0.028, abs=1e-3)
    assert g["tax"] == pytest.approx(0.376, abs=2e-3)
    assert g["labour"] == pytest.approx(0.28, abs=5e-3)
    assert g["capital"] == pytest.approx(2.5, abs=0.05)
    assert 0.0 < g["not_working"] < 0.2


def test_goods_market_and_government_budget(us: Any) -> None:
    g, p = us.aggregates, us.model.p
    used = g["consumption"] + p.spending + (p.growth + p.delta) * g["capital"]
    assert used == pytest.approx(1.0, abs=1e-6)  # not imposed by the solver
    income = 1.0 - p.delta * g["capital"] + us.price * p.debt
    outlays = p.spending + p.transfers + (us.price - p.growth) * p.debt
    assert g["tax"] * income == pytest.approx(outlays, rel=1e-10)


def test_welfare_is_flat_in_debt(us: Any) -> None:
    none = public_debt.equilibrium(debt=0.0, **GRID)
    assert none.price < us.price and none.aggregates["capital"] > us.aggregates["capital"]
    loss = public_debt.welfare_gain(us, none)
    assert -1.2e-3 < loss < -2e-4  # the paper: -0.08% of consumption
    assert public_debt.welfare_gain(us, us) == pytest.approx(0.0, abs=1e-12)
    back = public_debt.welfare_gain(none, us)
    assert (1.0 + loss) * (1.0 + back) == pytest.approx(1.0, rel=1e-10)


def test_impatient_households_favour_public_assets() -> None:
    kw = {"beta": 0.9806, **GRID}  # the paper: r 6%, gain of 0.48% at a debt ratio of -0.5
    base, assets = public_debt.equilibrium(**kw), public_debt.equilibrium(debt=-0.5, **kw)
    assert base.price == pytest.approx(0.06, abs=1e-3)
    assert public_debt.welfare_gain(base, assets) == pytest.approx(4.8e-3, abs=3e-4)


def test_log_utility_is_the_limit() -> None:
    kw = {"n_a": 60, "n_z": 3}
    gain = [
        public_debt.welfare_gain(
            public_debt.equilibrium(sigma=s, **kw), public_debt.equilibrium(sigma=s, debt=0.0, **kw)
        )
        for s in (1.0, 1.001)
    ]
    assert gain[0] == pytest.approx(gain[1], abs=1e-5)


def test_impossible_requests_are_refused(us: Any) -> None:
    with pytest.raises(ValidationError, match="found in equilibrium"):
        public_debt.equilibrium(r=0.03)
    with pytest.raises(ModelSpecificationError, match="no income tax"):
        public_debt.equilibrium(spending=0.8, transfers=0.5)
    with pytest.raises(ValidationError, match="too patient"):
        public_debt.equilibrium(beta=0.99995, growth=0.0)
    with pytest.raises(ValidationError, match="public_debt.equilibrium"):
        public_debt.welfare_gain(us, aiyagari.equilibrium(n_a=40, n_z=3))
