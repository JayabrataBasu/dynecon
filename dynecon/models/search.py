"""Mortensen-Pissarides search and matching model with aggregate productivity shocks.

Economics note:
Firms post vacancies until the expected cost of filling a job equals its value; wages split the
match surplus by Nash bargaining. Labour-market tightness (vacancies per unemployed worker) jumps
with productivity while unemployment adjusts slowly. Under this standard calibration tightness
barely responds to productivity, which is the volatility puzzle of Shimer (2005).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from dynecon.core.errors import ValidationError
from dynecon.model import Model, Param
from dynecon.models._equilibrium_helpers import open_unit
from dynecon.models.registry import register, split_overrides
from dynecon.models.utility import log
from dynecon.utils.validation import check_finite

__all__ = [
    "ANALYTIC",
    "CALIBRATION_SOURCE",
    "PARAMS",
    "build",
    "steady_state",
    "tightness_elasticity",
]

CALIBRATION_SOURCE = (
    "Monthly calibration in the spirit of Shimer (2005): separation 0.034, job finding 0.45, "
    "b 0.4, matching elasticity and bargaining weight 0.72; the vacancy cost puts tightness at 1."
)

PARAMS: dict[str, Param] = {
    "beta": Param(0.996, bounds=(0.5, 0.9999), description="Discount factor"),
    "s": Param(0.034, bounds=(0.001, 0.9), description="Separation rate"),
    "m": Param(0.45, bounds=(0.01, 1.0), description="Matching efficiency"),
    "eta": Param(0.72, bounds=(0.05, 0.95), description="Matching elasticity of unemployment"),
    "gamma": Param(0.72, bounds=(0.01, 0.99), description="Worker bargaining weight"),
    "b": Param(0.4, bounds=(0.0, 0.99), description="Flow value of unemployment"),
    "c": Param(0.2088, bounds=(0.001, 10.0), description="Vacancy posting cost"),
    "rho": Param(0.983, bounds=(0.0, 0.999), description="Productivity persistence"),
    "sigma_e": Param(0.007, bounds=(0.0001, 0.5), description="Productivity innovation std"),
}


def steady_state(
    beta: float, s: float, m: float, eta: float, gamma: float, b: float, c: float
) -> dict[str, float]:
    """Deterministic steady state: unemployment, tightness, vacancies, job finding, wage."""
    from scipy.optimize import brentq

    beta = open_unit(beta, "beta", right_closed=True)
    s, eta, gamma = open_unit(s, "s"), open_unit(eta, "eta"), open_unit(gamma, "gamma")
    m, c = check_finite(m, "m", positive=True), check_finite(c, "c", positive=True)
    if not 0.0 <= check_finite(b, "b") < 1.0:
        raise ValidationError(f"b must lie in [0, 1), productivity being 1, got {b}")

    def entry(theta: float) -> float:  # increasing: value of a job minus cost of filling it
        cost = c * theta**eta / m * (1.0 - beta * (1.0 - s)) + beta * gamma * c * theta
        return float(cost - beta * (1.0 - gamma) * (1.0 - b))

    upper = (1.0 - gamma) * (1.0 - b) / (gamma * c)
    if not math.isfinite(upper) or not entry(upper) >= 0.0 or not math.isfinite(entry(upper)):
        raise ValidationError("parameters give a steady state that is not representable")
    theta = float(brentq(entry, 0.0, upper, xtol=1e-15 * upper, rtol=1e-15, maxiter=500))
    finding = m * theta ** (1.0 - eta)
    if not 0.0 < finding <= 1.0:
        raise ValidationError(f"the job-finding probability is {finding:.3g}, outside (0, 1]")
    u = s / (s + finding)
    wage = gamma * (1.0 + c * theta) + (1.0 - gamma) * b
    return {"u": u, "theta": theta, "v": theta * u, "finding": finding, "wage": wage}


def tightness_elasticity(
    beta: float,
    s: float,
    m: float,
    eta: float,
    gamma: float,
    b: float,
    c: float,
    rho: float,
) -> float:
    """Closed-form elasticity of tightness to productivity in the log-linear model."""
    if not 0.0 <= check_finite(rho, "rho") < 1.0:
        raise ValidationError(f"rho must lie in [0, 1), got {rho}")
    theta = steady_state(beta, s, m, eta, gamma, b, c)["theta"]
    job = c * theta**eta / m  # expected cost of filling a job
    slope = eta * job * (1.0 - beta * rho * (1.0 - s)) + beta * rho * gamma * c * theta
    return float(beta * rho * (1.0 - gamma) / slope)


ANALYTIC = {"steady_state": steady_state, "tightness_elasticity": tightness_elasticity}


def _ss_vector(p: Any) -> np.ndarray:
    x = steady_state(p.beta, p.s, p.m, p.eta, p.gamma, p.b, p.c)
    return np.array([x["u"], 1.0, x["theta"], x["v"]])


def build(**overrides: Any) -> Model:
    """Search model as a ``dsge`` problem in unemployment, productivity, tightness, vacancies."""
    opts = split_overrides(overrides, {k: v.value for k, v in PARAMS.items()}, "model")
    m = Model("search")
    m.params(**{k: Param(opts[k], p.bounds, p.free, p.description) for k, p in PARAMS.items()})
    m.set_problem(
        "dsge",
        variables=["u", "z", "theta", "v"],
        states=["u", "z"],
        shocks=["eps_z"],
        log_variables=["u", "z", "theta", "v"],
        equations=lambda yp, y, p: [
            yp.u - y.u - p.s * (1.0 - y.u) + p.m * y.theta ** (1.0 - p.eta) * y.u,
            log(yp.z) - p.rho * log(y.z),
            p.c * y.theta**p.eta / p.m
            - p.beta
            * (
                (1.0 - p.gamma) * (yp.z - p.b)
                - p.gamma * p.c * yp.theta
                + (1.0 - p.s) * p.c * yp.theta**p.eta / p.m
            ),
            y.v - y.theta * y.u,
        ],
        shock_loadings=lambda p: np.array([[0.0], [p.sigma_e]]),
        steady_state=_ss_vector,
    )
    return m


register("search", build)
