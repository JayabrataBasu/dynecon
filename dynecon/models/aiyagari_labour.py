"""Aiyagari economy in which households also choose how much to work.

Economics note:
Hours rise with the wage for given consumption and fall with wealth. That works in two directions:
poor households can work more to rebuild their savings, but the productive also work more, which
widens the income gaps households insure against. Capital per unit of labour can therefore be higher
or lower than with fixed hours. Utility is CRRA in consumption less
``psi h^(1+1/frisch) / (1+1/frisch)``, so ``frisch`` is the elasticity of hours to the wage at an
unchanged marginal utility of consumption.
"""

from __future__ import annotations

from typing import Any

from dynecon.core.errors import ValidationError
from dynecon.model import AR1Shock, Control, Model, Param, State
from dynecon.models._equilibrium_helpers import asset_upper_bound, open_unit
from dynecon.models.aiyagari import capital_demand, wage
from dynecon.models.registry import register, split_overrides
from dynecon.models.utility import crra, crra_marginal, crra_marginal_inverse, ieee
from dynecon.simulation.distribution import aggregate
from dynecon.solvers.equilibrium import EquilibriumSolution, solve_stationary_equilibrium

__all__ = ["CALIBRATION_SOURCE", "DEFAULTS", "PARAMS", "build", "equilibrium"]

CALIBRATION_SOURCE = "Illustrative annual calibration; not tied to a specific paper."

PARAMS: dict[str, Param] = {
    "beta": Param(0.96, bounds=(0.5, 0.9999), description="Discount factor"),
    "sigma": Param(1.5, bounds=(0.2, 10.0), description="CRRA coefficient"),
    "psi": Param(1.0, bounds=(1e-3, 1e4), description="Weight on the disutility of work"),
    "frisch": Param(0.5, bounds=(0.01, 5.0), description="Frisch elasticity of hours"),
    "alpha": Param(0.36, bounds=(0.05, 0.95), description="Capital share"),
    "delta": Param(0.08, bounds=(0.0, 1.0), description="Depreciation"),
    "rho": Param(0.9, bounds=(0.0, 0.99), description="Persistence of labour efficiency"),
    "sigma_e": Param(0.2, bounds=(0.01, 1.0), description="Innovation sd of labour efficiency"),
}
DEFAULTS: dict[str, Any] = {"r": 0.03, "n_a": 200, "n_z": 7, "a_max": None}


def build(**overrides: Any) -> Model:
    """Household problem at interest rate ``r`` (wage from the firm's first-order conditions)."""
    opts = split_overrides(
        overrides, {**{k: v.value for k, v in PARAMS.items()}, **DEFAULTS}, "model"
    )
    r = float(opts["r"])
    m = Model("aiyagari_labour")
    m.params(**{k: Param(opts[k], p.bounds, p.free, p.description) for k, p in PARAMS.items()})
    m.params(r=Param(r, bounds=(-opts["delta"], 1.0), description="Interest rate (price)"))
    m.add_state(
        State(
            "assets",
            bounds=(0.0, opts["a_max"] or asset_upper_bound(opts["beta"], r)),
            grid_type="exp",
            n_points=opts["n_a"],
            grid_curvature=4.0,
        )
    )
    m.add_state(
        State("income", shock=AR1Shock("rho", "sigma_e", opts["n_z"], log=True, normalize=True))
    )
    m.add_control(Control("consumption"))
    m.set_problem(
        "saving",
        asset="assets",
        shock="income",
        control="consumption",
        discount="beta",
        utility=lambda c, h, p: (
            crra(c, p.sigma) - p.psi * ieee(h) ** (1.0 + 1.0 / p.frisch) / (1.0 + 1.0 / p.frisch)
        ),
        marginal_utility=lambda c, w, p: crra_marginal(c, p.sigma),
        inverse_marginal_utility=lambda x, w, p: crra_marginal_inverse(x, p.sigma),
        resources=lambda a, z, p: (1.0 + p.r) * a,
        marginal_return=lambda a, z, p: 1.0 + p.r,
        net_wage=lambda z, p: wage(p.r, p.alpha, p.delta) * z,
        hours=lambda c, w, p: (w * crra_marginal(c, p.sigma) / p.psi) ** p.frisch,
    )
    return m


def equilibrium(**overrides: Any) -> EquilibriumSolution:
    """Stationary equilibrium: the interest rate at which capital per unit of labour supplied by
    households equals the ratio firms want. ``aggregates`` holds capital, effective labour, mean
    hours, output and the wage."""
    opts = split_overrides(
        overrides, {**{k: v.value for k, v in PARAMS.items()}, **DEFAULTS}, "model"
    )
    if "r" in overrides:
        raise ValidationError("r is the equilibrium price; do not override it")
    kw = {k: v for k, v in opts.items() if k != "r"}
    alpha, delta = opts["alpha"], opts["delta"]
    beta = open_unit(opts["beta"], "beta", right_closed=True)

    def excess(r: float, sol: Any, mu: Any) -> tuple[float, dict[str, float]]:
        capital = aggregate(mu, sol.grids["assets"][:, None])
        hours = sol.policy["hours"]
        labour = aggregate(mu, hours * sol.grids["income"][None, :])
        ratio = capital_demand(r, alpha, delta)
        return capital / labour - ratio, {
            "capital": capital,
            "labour": labour,
            "hours": aggregate(mu, hours),
            "output": ratio**alpha * labour,
            "wage": wage(r, alpha, delta),
            "mass_at_top": float(mu[-1].sum()),
        }

    return solve_stationary_equilibrium(
        lambda r: build(r=r, **kw).compile(),
        "r",
        (-delta + 1e-4, 1.0 / beta - 1.0 - 1e-6),
        excess,
        tol=1e-10,
    )


register("aiyagari_labour", build)
