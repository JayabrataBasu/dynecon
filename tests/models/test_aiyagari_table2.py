"""Aiyagari (1994) Table II: all 24 cells of the net return to capital, with the paper's conventions.

Published values: S. R. Aiyagari, "Uninsured Idiosyncratic Risk and Aggregate Saving", Quarterly
Journal of Economics 109(3), 659-684, Table II (net return to capital in percent). Keys are
(sigma, rho, mu) = (unconditional sd of log labour, persistence, CRRA coefficient); beta 0.96,
alpha 0.36, delta 0.08, borrowing limit 0. The paper's sigma is unconditional, so the model's
innovation sd is sigma * sqrt(1 - rho**2), and its chain is a 7-state Tauchen chain.
"""

import math

import pytest

from dynecon.models import aiyagari

TABLE_II_NET_RETURN_PCT = {
    (0.2, 0.0, 1): 4.1666,
    (0.2, 0.0, 3): 4.1456,
    (0.2, 0.0, 5): 4.0858,
    (0.2, 0.3, 1): 4.1365,
    (0.2, 0.3, 3): 4.0432,
    (0.2, 0.3, 5): 3.9054,
    (0.2, 0.6, 1): 4.0912,
    (0.2, 0.6, 3): 3.8767,
    (0.2, 0.6, 5): 3.5857,
    (0.2, 0.9, 1): 3.9305,
    (0.2, 0.9, 3): 3.2903,
    (0.2, 0.9, 5): 2.526,
    (0.4, 0.0, 1): 4.0649,
    (0.4, 0.0, 3): 3.7816,
    (0.4, 0.0, 5): 3.4177,
    (0.4, 0.3, 1): 3.9554,
    (0.4, 0.3, 3): 3.4188,
    (0.4, 0.3, 5): 2.8032,
    (0.4, 0.6, 1): 3.7567,
    (0.4, 0.6, 3): 2.7835,
    (0.4, 0.6, 5): 1.807,
    (0.4, 0.9, 1): 3.3054,
    (0.4, 0.9, 3): 1.2894,
    (0.4, 0.9, 5): -0.3456,
}  # fmt: skip
TOLERANCE_PP = (
    0.30  # measured worst gap 0.262 pp (n_a = 200); the residual is not explained, see docs
)


@pytest.mark.slow
@pytest.mark.parametrize("cell", sorted(TABLE_II_NET_RETURN_PCT))
def test_table_ii_cell(cell):
    sigma, rho, mu = cell
    eq = aiyagari.equilibrium(
        sigma=float(mu),
        rho=rho,
        sigma_e=sigma * math.sqrt(1.0 - rho**2),
        income_method="tauchen",
    )
    assert abs(100.0 * float(eq.price) - TABLE_II_NET_RETURN_PCT[cell]) < TOLERANCE_PP


def test_income_method_is_validated():
    from dynecon.core.errors import ValidationError

    with pytest.raises(ValidationError, match="income_method"):
        aiyagari.build(income_method="bogus")


def test_grid_warning_only_at_the_final_price():
    import warnings

    from dynecon.core.errors import GridWarning

    def grid_warnings(**kw):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            aiyagari.equilibrium(**kw)
        return [w for w in caught if issubclass(w.category, GridWarning)]

    assert grid_warnings() == []  # the default grid: no noise from the search
    assert len(grid_warnings(a_max=12.0)) == 1  # a ceiling that binds at the answer: once


def test_convergence_check_flags_a_coarse_grid_that_the_top_node_test_misses():
    import warnings

    from dynecon.core.errors import GridWarning

    paper = {
        "sigma": 5.0,
        "rho": 0.9,
        "sigma_e": 0.4 * math.sqrt(1 - 0.9**2),
        "income_method": "tauchen",
    }
    with pytest.warns(
        GridWarning, match="twice as fine"
    ):  # ceiling 2000 on 300 points (review F-13)
        eq = aiyagari.equilibrium(check_convergence=True, a_max=2000.0, n_a=300, **paper)
    assert eq.aggregates["mass_at_top"] < 1e-6  # the top-node test sees nothing
    assert eq.aggregates["price_change_finer_grid"] > 1e-4
    with warnings.catch_warnings():
        warnings.simplefilter("error", GridWarning)  # the default grid is converged: silent
        ok = aiyagari.equilibrium(check_convergence=True, **paper)
    assert ok.aggregates["price_change_finer_grid"] < 1e-4


def test_tauchen_width_moves_the_chain_and_the_default_is_three():
    import numpy as np

    from dynecon.model import AR1Shock
    from dynecon.model.shocks import discretize_shock

    def top(width):
        return discretize_shock(AR1Shock(0.9, 0.1, 7, method="tauchen", width=width), {}).values[-1]

    sigma_z = 0.1 / math.sqrt(1 - 0.9**2)
    np.testing.assert_allclose(
        [top(2.0), top(3.0), top(4.0)], [2 * sigma_z, 3 * sigma_z, 4 * sigma_z]
    )
    assert AR1Shock(0.9, 0.1, 7).width == 3.0
    assert aiyagari.DEFAULTS["income_width"] == 3.0
