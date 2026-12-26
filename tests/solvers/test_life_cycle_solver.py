"""The life-cycle solver against closed forms, brute force and the infinite-horizon solver."""

from dataclasses import replace

import numpy as np
import pytest

import dynecon as ek
from dynecon import models
from dynecon.core.errors import ValidationError
from dynecon.numerics.discretization import rouwenhorst
from dynecon.solvers import LifeCycleProblem, solve_life_cycle


def _problem(H=30, a=None, pay=1e-9, **kw):
    a = np.r_[0.0, np.geomspace(1e-3, 1e3, 2000)] if a is None else a
    survival = np.r_[np.ones(H - 1), 0.0]
    base = dict(
        assets=a,
        resources=1.03 * a,
        resources_slope=np.full(a.size, 1.03),
        income=[np.full((1, 1), pay)] * H,
        shock_weights=[np.ones(1)] * H,
        transitions=[np.eye(1)] * (H - 1),
        survival=survival,
        beta=0.95,
    )
    return LifeCycleProblem(**{**base, **kw})


@pytest.mark.parametrize("weight", [0.0, 2.0])
def test_log_utility_closed_form(weight):
    """Eat a fixed share of resources: 1 / (1 + beta + ... + bequest term)."""
    p = _problem(bequest_weight=weight, bequest_shift=1e-9)
    c = solve_life_cycle(p).consumption
    for h in (0, 12, 29):
        left = 29 - h
        divide = sum(0.95**t for t in range(left + 1)) + weight * 0.95**left
        assert c[h][1500, 0, 0] == pytest.approx(p.resources[1500] / divide, rel=1e-6)


def test_wealth_in_utility_closed_form():
    """Wealth enjoyed every year adds its weight at every age."""
    c = solve_life_cycle(
        _problem(H=3, bequest_weight=0.5, bequest_shift=1e-9, wealth_in_utility=True)
    ).consumption
    divide = 1.0
    for h in (2, 1, 0):
        divide = 1.0 + 0.5 + (0.95 * divide if h < 2 else 0.0)
        assert c[h][1500, 0, 0] == pytest.approx(1.03 * _problem().assets[1500] / divide, rel=1e-6)


@pytest.mark.parametrize(
    ("risk_aversion", "tax", "nodes", "tol"),
    # where a tax bracket starts, choices bunch within one grid step, so the error is of that order
    [
        (1.0, 0.0, 1201, 1e-4),
        (3.0, 0.0, 1201, 1e-4),
        (1.0, 0.3, 1201, 4e-4),
        (1.0, 0.3, 2401, 2e-4),
    ],
)
def test_values_match_brute_force(risk_aversion, tax, nodes, tol):
    """Risky income, uncertain death, taxed bequests and taxed wealth, against a search over a fine grid."""
    a = np.linspace(0.0, 12.0, nodes)
    net = a - tax * np.maximum(a - 2.0, 0.0)
    r = 1.03 * a - 0.01 * np.maximum(a - 3.0, 0.0)
    y, q = np.array([[0.5, 1.0], [1.5, 2.5]]), np.array([0.4, 0.6])
    P, live = np.array([[0.8, 0.2], [0.3, 0.7]]), np.array([0.9, 0.7, 0.0])
    w, shift, beta = 1.5, 0.8, 0.95
    p = _problem(
        H=3, a=a, resources=r, resources_slope=1.03 - 0.01 * (a > 3.0),
        income=[y] * 3, shock_weights=[q] * 3, transitions=[P] * 2, survival=live, beta=beta,
        risk_aversion=risk_aversion, bequest_weight=w, bequest_shift=shift,
        net_bequest=net, net_bequest_slope=1.0 - tax * (a >= 2.0),
    )  # fmt: skip
    got = solve_life_cycle(p).value

    def u(c):
        s = risk_aversion
        with np.errstate(all="ignore"):
            return np.where(c > 0, np.log(c) if s == 1 else c ** (1 - s) / (1 - s), -np.inf)

    V = np.zeros((a.size, 2))
    for h in (2, 1, 0):
        later = (1 - live[h]) * w * u(net + shift)[:, None] + beta * live[h] * (V @ P.T)
        V = np.array([
            [sum(q[k] * np.max(u(x + y[e, k] - a) + later[:, e]) for k in (0, 1)) for e in (0, 1)]
            for x in r
        ])  # fmt: skip
        assert np.max(np.abs(got[h] - V)[: 3 * nodes // 4]) < tol


def test_long_life_is_the_infinite_horizon():
    """With a constant chance to live on, the first choice of a long life is the stationary one."""
    sol = ek.solve(models.load("consumption_savings").compile(), method="egm")
    v = sol.model.parameters.values
    a = sol.grids["assets"]
    income = np.exp(rouwenhorst(v["rho"], v["sigma_e"], sol.policy["consumption"].shape[1])[0])
    P = sol.model.shock_process(sol.model.problem.shock).P
    H, live = 1500, 0.98
    y = v.get("w", 1.0) * income
    p = _problem(
        H=H, a=a, resources=(1 + v["r"]) * a, resources_slope=np.full(a.size, 1 + v["r"]),
        income=[y[:, None]] * H, transitions=[P] * (H - 1),
        survival=np.r_[np.full(H - 1, live), 0.0], beta=v["beta"] / live, risk_aversion=v["sigma"],
    )  # fmt: skip
    got = solve_life_cycle(p).savings[0][:, :, 0]
    assert np.max(np.abs(got - sol.policy["assets_next"])) < 1e-6


def test_no_wish_for_heirs_is_the_plain_problem():
    plain = solve_life_cycle(_problem(pay=1.0))
    tiny = solve_life_cycle(_problem(pay=1.0, bequest_weight=1e-13))
    for x, y in zip(plain.savings, tiny.savings, strict=True):
        assert np.max(np.abs(x - y)) < 1e-9


@pytest.mark.parametrize(
    "change",
    [
        {"assets": np.array([0.0, 2.0, 1.0])},
        {"survival": np.ones(30)},
        {"shock_weights": [np.array([0.9])] * 30},
        {"transitions": [np.array([[0.9]])] * 29},
        {"income": [np.ones((1, 1))] * 29},
        {"income": [np.zeros((1, 1))] * 30},
        {"net_bequest": np.zeros(2001)},
        {"beta": -1.0},
        {"resources_slope": np.full(2001, 2.06)},
        {"risk_aversion": 300.0},
        {"bequest_weight": -1.0},
    ],
)
def test_bad_input_is_refused(change):
    with pytest.raises(ValidationError):
        solve_life_cycle(replace(_problem(pay=1.0), **change))
