"""Household choice of hours: optimality of the EGM solution and the general equilibrium."""

import numpy as np
import pytest

from dynecon import models, solve
from dynecon.core import ModelSpecificationError, ValidationError
from dynecon.experiment.welfare import cev, evaluate_policy_value
from dynecon.model import Control, MarkovShock, Model, Param, State
from dynecon.models import aiyagari, aiyagari_labour
from dynecon.numerics.interpolation import linear_interp_1d
from dynecon.simulation.mpc import mpc

KW = dict(sigma=2.0, frisch=0.75, psi=3.0, n_a=120, n_z=5)


def test_the_household_solution_is_optimal() -> None:
    sol = solve(models.load("aiyagari_labour", r=0.02, **KW).compile())
    a, z = sol.grids["assets"], sol.grids["income"]
    c, h, a_next = (sol.policy[k] for k in ("consumption", "hours", "assets_next"))
    w = aiyagari.wage(0.02, 0.36, 0.08) * z
    np.testing.assert_allclose(3.0 * h ** (1 / 0.75), w * c**-2.0, rtol=1e-10)  # hours
    np.testing.assert_allclose(c + a_next, 1.02 * a[:, None] + w * h, rtol=1e-10)  # budget
    # The problem is concave, so with the Euler equation (an inequality at the limit) this suffices.
    P = sol.model.shock_process("income").P
    later = np.stack([linear_interp_1d(a_next, a, c[:, j]) for j in range(z.size)])
    expected = 0.96 * 1.02 * np.einsum("ij,jai->ai", P, later**-2.0)
    bound = a_next < 1e-9
    assert bound.any() and np.all(c[bound] ** -2.0 >= expected[bound] * (1 - 1e-10))
    inside = ~bound & (a_next < a[-1])
    np.testing.assert_allclose((expected[inside]) ** -0.5, c[inside], rtol=2e-3)
    assert np.all(np.diff(h, axis=0) < 0.0)  # richer households work less


def test_equilibrium_clears_the_goods_market() -> None:
    eq = aiyagari_labour.equilibrium(**KW)
    g = eq.aggregates
    spent = (eq.distribution * eq.policy["consumption"]).sum() + 0.08 * g["capital"]
    assert spent == pytest.approx(g["output"], rel=1e-7)  # not imposed by the solver
    assert -0.08 < eq.price < 1 / 0.96 - 1


def test_fixed_hours_are_the_limit() -> None:
    same = dict(sigma=2.0, rho=0.9, sigma_e=0.2, n_a=120, n_z=5)
    fixed = aiyagari.equilibrium(**same).price
    gaps = [
        abs(aiyagari_labour.equilibrium(frisch=f, psi=1.0, **same).price - fixed)
        for f in (0.04, 0.02)
    ]
    assert gaps[1] < 0.6 * gaps[0] and gaps[1] < 3e-4


def test_value_counts_the_disutility_of_work() -> None:
    sol = solve(models.load("aiyagari_labour", r=0.02, **KW).compile())
    v = evaluate_policy_value(sol)
    P, a, a_next = (
        sol.model.shock_process("income").P,
        sol.grids["assets"],
        sol.policy["assets_next"],
    )
    cont = sum(P[:, j] * linear_interp_1d(a_next, a, v[:, j]) for j in range(P.shape[0]))
    h, c = sol.policy["hours"], sol.policy["consumption"]
    flow = -1 / c - 3.0 * h ** (1 + 1 / 0.75) / (1 + 1 / 0.75)
    np.testing.assert_allclose(v, flow + 0.96 * cont, rtol=1e-8)


def test_tools_that_ignore_hours_refuse_the_model() -> None:
    model = models.load("aiyagari_labour", r=0.02, n_a=40, n_z=3).compile()
    sol = solve(model)
    for call in (
        lambda: solve(model, method="vfi"),
        lambda: mpc(sol, 0.1),
        lambda: cev(sol, sol),
        lambda: aiyagari_labour.equilibrium(r=0.02),
    ):
        with pytest.raises(ValidationError):
            call()


def test_incomplete_or_wrong_labour_fields_are_refused() -> None:
    from dataclasses import replace

    model = models.load("aiyagari_labour", r=0.02, n_a=40, n_z=3)
    good = model._problem
    for change in (
        dict(net_wage=None),
        dict(hours=None),
        dict(net_wage=lambda z, p: 0.0 * z),
        dict(hours=lambda c, w, p: c),
    ):
        model._problem = replace(good, **change)
        with pytest.raises(ModelSpecificationError):
            model.compile()


def test_leisure_that_changes_the_value_of_consumption() -> None:
    """Aiyagari-McGrattan (1998) preferences, with households who choose not to work."""
    eta, mu, r = 0.328, 1.5, 0.028
    e, g, k = eta * (1 - mu), (1 - eta) * (1 - mu), (1 - eta) / eta
    z = np.array([0.4, 1.0, 2.0])
    P = np.array([[0.7, 0.25, 0.05], [0.15, 0.7, 0.15], [0.05, 0.25, 0.7]])

    def marginal(c, w, p):  # leisure is k c / w, at most 1
        return eta * c ** (e - 1) * np.minimum(k * c / w, 1.0) ** g

    def inverse(x, w, p):
        works = (x / eta * (w / k) ** g) ** (-1 / mu)
        return np.where(k * works < w, works, (x / eta) ** (1 / (e - 1)))

    m = Model("leisure")
    m.params(beta=Param(0.96))
    m.add_state(State("a", bounds=(0.0, 40.0), n_points=300, grid_type="exp", grid_curvature=4.0))
    m.add_state(State("z", shock=MarkovShock(z, P)))
    m.add_control(Control("c"))
    m.set_problem(
        "saving", asset="a", shock="z", control="c", discount="beta",
        utility=lambda c, h, p: (c**eta * (1 - h) ** (1 - eta)) ** (1 - mu) / (1 - mu),
        marginal_utility=marginal, inverse_marginal_utility=inverse,
        resources=lambda a, z, p: (1 + r) * a, marginal_return=lambda a, z, p: 1 + r,
        net_wage=lambda z, p: 1.0 * z,
        hours=lambda c, w, p: np.maximum(1 - k * c / w, 0.0),
    )  # fmt: skip
    sol = solve(m.compile())
    a, c, h, a_next = sol.grids["a"], sol.policy["c"], sol.policy["hours"], sol.policy["a_next"]
    assert (h == 0.0).any() and (h > 0.0).any() and (a_next < 1e-9).any() and h.max() < 1.0
    np.testing.assert_allclose(c + a_next, (1 + r) * a[:, None] + z * h, rtol=1e-10)
    assert sol.diagnostics["euler_error_max"] < -2.5

    # An independent check: no other (hours, saving) pair on a fine grid does better.
    v = evaluate_policy_value(sol)
    work, save = np.linspace(0.0, 0.99, 100)[:, None], np.linspace(0.0, 40.0, 4001)[None, :]
    for i in (0, 60, 150, 250):
        for j in range(3):
            cons = (1 + r) * a[i] + z[j] * work - save
            later = sum(P[j, n] * linear_interp_1d(save[0], a, v[:, n]) for n in range(3))
            best = np.where(cons > 0, 1.0, np.nan) * (
                (np.maximum(cons, 1e-300) ** eta * (1 - work) ** (1 - eta)) ** (1 - mu) / (1 - mu)
                + 0.96 * later
            )
            assert np.nanmax(best) <= v[i, j] + 1e-4 * abs(v[i, j])
            assert np.nanmax(best) >= v[i, j] - 1e-3 * abs(v[i, j])
