"""Fuzz targets that need a model: building and solving every registered model with garbage
parameters, everything downstream of a solved household (simulation, distributions, welfare, Euler
errors), the DSGE pipeline, equilibrium solvers, estimation and the closed-form helpers.

See ``fuzz_targets.py`` for the contract; these targets are slower, so most cap their examples.
"""

from __future__ import annotations

import functools
import importlib
import os
from functools import cache
from types import SimpleNamespace
from typing import Any

import numpy as np
from fuzz_targets import (
    NOCHECK,
    T,
    Target,
    array_nd,
    call,
    counts,
    ints,
    junk,
    kalman_args,
    mostly,
    real,
    rngs,
    scalar,
    square,
    stochastic,
    vec,
    wild,
)
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from scipy.signal import lfilter

from dynecon import models, solve
from dynecon.backends import is_available
from dynecon.estimation import MomentSet, MomentTarget, identification_report, loss_profile, smm
from dynecon.estimation.bayes import bayes_estimate
from dynecon.estimation.kalman import loglik_state_space
from dynecon.estimation.moments import model_moments
from dynecon.estimation.smm import make_moment_fn
from dynecon.experiment._build import TRUST_ENV, build_model, normalise_build, trust_builder_module
from dynecon.experiment.sweep import elasticities
from dynecon.experiment.welfare import cev, evaluate_policy_value
from dynecon.model import Model, Param
from dynecon.model.compiled import compile_spec
from dynecon.model.fingerprint import fingerprint_model
from dynecon.model.problems import FiniteDPProblem, SavingProblem
from dynecon.model.shocks import discretize_shock
from dynecon.model.validation import validate_model
from dynecon.models import (
    aiyagari,
    aiyagari_labour,
    brock_mirman,
    capital_tax,
    consumption_savings,
    entrepreneurs,
    household_types,
    huggett,
    life_cycle,
    lucas_tree,
    mccall,
    nk3,
    olg2,
    public_debt,
    rbc,
    search,
    utility,
)
from dynecon.models._equilibrium_helpers import asset_upper_bound
from dynecon.numerics._dispatch import resolve_backend
from dynecon.simulation import simulate, simulate_irf, stationary_distribution_young
from dynecon.simulation.distribution import aggregate, build_transition_matrix, iterate_distribution
from dynecon.simulation.mpc import average_mpc, hand_to_mouth_share, mpc
from dynecon.solvers.batch import solve_many
from dynecon.solvers.diagnostics import euler_error_grid, euler_errors
from dynecon.solvers.dp.vfi import build_payoff_tensor, solve_vfi
from dynecon.solvers.egm import EGMConfig, solve_egm
from dynecon.solvers.equilibrium import solve_stationary_equilibrium
from dynecon.solvers.life_cycle import LifeCycleProblem, solve_life_cycle
from dynecon.solvers.perturbation import second_order, simulate_pruned, solve_perturbation
from dynecon.solvers.perturbation.analysis import irf, simulate_linear, theoretical_moments
from dynecon.solvers.perturbation.steady_state import linearize, steady_state
from dynecon.solvers.pricing import price_one_period_claim, solve_pricing
from dynecon.solvers.registry import resolve_config


@cache
def _tax_economy():
    return capital_tax.equilibrium(n_a=60)


_CUTS = (0.1, 0.5, 0.9)


@cache
def _lives():
    return life_cycle.population(n_a=30, n_ability=2, earnings_cuts=_CUTS)


def _life(y, w, P, s, scalars):
    a = np.linspace(0.0, 10.0, 12)
    beta, sigma, weight, shift = scalars
    n = np.shape(P)[0] if np.ndim(P) == 2 else 1
    return solve_life_cycle(LifeCycleProblem(
        assets=a, resources=1.02 * a, resources_slope=np.full(12, 1.02), income=[np.resize(y, (n, np.size(w)))] * 3,
        shock_weights=[w] * 3, transitions=[P] * 2, survival=np.array([s, s, 0.0]), beta=beta, risk_aversion=sigma,
        bequest_weight=weight, bequest_shift=shift,
    ))


@cache
def _owners_economy():
    return entrepreneurs.equilibrium(n_a=20, n_labour=2, n_business=2)


def _optional(module: str, name: str) -> Any:
    try:
        return getattr(importlib.import_module(module), name)
    except ImportError:  # the optional dependency (JAX) is not installed
        return None


linearize_jax = _optional("dynecon.solvers.perturbation.jacobian_jax", "linearize_jax")
# the exact-derivative estimators import JAX at module level, so a core-only install must not import them
stationary_moments = _optional("dynecon.estimation.sensitivity", "stationary_moments")
mixture_moments = _optional("dynecon.estimation.sensitivity", "mixture_moments")
equilibrium_moments = _optional("dynecon.estimation.sensitivity", "equilibrium_moments")
smm_exact = _optional("dynecon.estimation.smm_exact", "smm_exact")
quasi_posterior = _optional("dynecon.estimation.smm_exact", "quasi_posterior")
kalman_loglik_jax = _optional("dynecon.estimation.kalman_jax", "kalman_loglik_jax")

# ---- exemptions: public functions with nothing to fuzz, each with its reason --------------------
EXEMPT_PIPELINES: dict[str, str] = {
    "models._household_path.household_path": "internal; inputs are checked by aiyagari.transition and capital_tax.reform, both fuzzed",
    "data.fred.fetch_fred": "network download of a FRED series; its text parser parse_fred_csv is fuzzed",
    "backends.available_backends": "takes no arguments",
    "backends.describe": "takes no arguments",
    "numerics._dispatch.ensure_jax": "takes no arguments",
    "utils.provenance.collect_provenance": "takes no arguments",
    "utils.jit.jit": "decorator factory applied to library code at import; arguments are fixed there",
    "models.registry.register": "mutates the global model registry; exercised by the registry tests",
}

# ---- registered models with garbage parameters --------------------------------------------------
_SIZE_KEYS = ("n_a", "n_z", "n_k", "n_w", "n_persistent", "n_transitory")


def _model_table() -> dict[str, dict[str, float]]:
    table: dict[str, dict[str, float]] = {}
    for name in models.available():
        mod = importlib.import_module(f"dynecon.models.{name}")
        keys = {k: float(v) for k, v in models.load(name).compile().parameters.values.items()}
        for k, v in (getattr(mod, "DEFAULTS", None) or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                keys.setdefault(k, float(v))
        table[name] = keys
    return table


MODEL_KEYS = _model_table()
_SEARCH_BOUNDS = (
    (0.9, 0.999),
    (0.01, 0.2),
    (0.05, 0.4),
    (0.2, 0.8),
    (0.2, 0.8),
    (0.0, 0.9),
    (0.3, 2.0),
)
_SEARCH = st.one_of(
    T(*(st.floats(lo, hi) for lo, hi in _SEARCH_BOUNDS)),
    T(*(scalar(lo, hi) for lo, hi in _SEARCH_BOUNDS)),
)


def _second_order(name: Any, fd_eps: Any) -> Any:
    so = second_order(_dsge(name), fd_eps=fd_eps)
    return so.G, so.H, so.g, so.h, so.mean


def _value(key: str, default: float) -> st.SearchStrategy[Any]:
    if key in _SIZE_KEYS:
        return ints(2, 12)
    lo, hi = (0.0, 0.3) if default == 0.0 else sorted((0.5 * default, 1.5 * default))
    return mostly(st.floats(lo, hi), st.one_of(wild, st.sampled_from([0.0, 1.0, -1.0, 100.0])), n=4)


@st.composite
def model_call(draw: st.DrawFn, only: tuple[str, ...] | None = None) -> tuple[str, dict[str, Any]]:
    """A registered model name (rarely a bogus one) and parameter or grid overrides."""
    names = sorted(only or MODEL_KEYS)
    name = draw(mostly(st.sampled_from(names), st.just("bogus")))
    keys = MODEL_KEYS.get(name, {"x": 1.0})
    chosen = draw(
        st.lists(st.sampled_from([*sorted(keys), "bogus_param"]), max_size=4, unique=True)
    )
    overrides = {k: draw(_value(k, keys.get(k, 1.0))) for k in chosen}
    for k in keys:  # keep grids small unless this example overrides them
        if k in _SIZE_KEYS and k not in overrides:
            overrides[k] = draw(st.integers(6, 12))
    return name, overrides


def _build(a: tuple[str, dict[str, Any]]) -> Any:
    return models.load(a[0], **a[1]).compile()


def _solve_model(a: tuple[str, dict[str, Any]]) -> Any:
    model = _build(a)
    options = (
        {"max_iter": 150} if isinstance(model.problem, (SavingProblem, FiniteDPProblem)) else {}
    )
    return solve(model, **options)


BUILDERS = (
    aiyagari.build, aiyagari_labour.build, public_debt.build, brock_mirman.build, capital_tax.build, consumption_savings.build, household_types.build, huggett.build, lucas_tree.build,
    mccall.build, nk3.build, olg2.build, rbc.build, search.build,
)  # fmt: skip

PIPELINES: dict[str, Target] = {
    "solve_registered_model": Target(
        _solve_model,
        model_call(),
        (
            models.load,
            models.available,
            solve,
            solve_egm,
            solve_vfi,
            build_payoff_tensor,
            solve_pricing,
            solve_perturbation,
            linearize,
            steady_state,
            compile_spec,
            validate_model,
            fingerprint_model,
            discretize_shock,
            asset_upper_bound,
            *BUILDERS,
        ),  # fmt: skip
        min_valid=0.1,
        max_examples=60,
    ),
}

# ---- populations of household types -------------------------------------------------------------
_TINY = {"n_a": 12, "n_persistent": 2, "n_transitory": 1}
_betas = mostly(st.lists(st.floats(0.9, 0.98), min_size=1, max_size=3), vec())
_shares = mostly(st.none(), vec())


def _population(pop: Any) -> Any:
    return pop.wealth_mass, pop.mean_wealth, pop.median_wealth


PIPELINES.update(
    {
        "income_process": Target(
            lambda a: (lambda s: (s.values, s.P))(household_types.income_process(*a)),
            T(scalar(0.0, 0.99), scalar(0.01, 1.0), scalar(0.05, 1.0), scalar(0.01, 1.0),
              scalar(0.05, 1.0), ints(2, 6), mostly(st.sampled_from([1, 3, 5]), ints(1, 6))),
            (household_types.income_process,), min_valid=0.1, max_examples=80,
        ),
        "solve_population": Target(
            lambda a: _population(
                household_types.solve_population([{"beta": b} for b in a[0]], a[1], survival=a[2], **_TINY)
            ),
            T(_betas, _shares, scalar(0.9, 1.0)),
            (household_types.solve_population, household_types.stationary_distribution_with_death),
            min_valid=0.1, max_examples=40,
        ),
        "equilibrium_population": Target(
            lambda a: _population(
                household_types.equilibrium_population([{"beta": b} for b in a[0]], a[1], alpha=a[2], delta=a[3], **_TINY)[1]
            ),
            T(_betas, _shares, scalar(0.2, 0.5), scalar(0.01, 0.1)),
            (household_types.equilibrium_population,), min_valid=0.05, max_examples=20,
        ),
        "calibrate_population": Target(
            lambda a: _population(
                household_types.calibrate_population(lambda b: [{"beta": b}], (a[0], a[1]), a[2], **_TINY)[1]
            ),
            T(scalar(0.8, 0.9), scalar(0.97, 0.99), scalar(0.5, 2.0)),
            (household_types.calibrate_population,), min_valid=0.05, max_examples=20,
        ),
    }
)  # fmt: skip

# ---- closed forms and scalar helpers -----------------------------------------------------------
_a, _b = scalar(0.05, 0.95), scalar(0.5, 0.999)
scalar_or_array = st.one_of(real, array_nd(1))
PIPELINES.update(
    {
        "brock_mirman.steady_state_capital": call(brock_mirman.steady_state_capital, T(_a, _b)),
        "mpc_perfect_foresight": call(
            consumption_savings.mpc_perfect_foresight, T(_b, scalar(0.2, 5.0), scalar(-0.05, 0.1))
        ),
        "log_utility_price_dividend": call(lucas_tree.log_utility_price_dividend, T(_b)),
        "reservation_wage_uniform": call(mccall.reservation_wage_uniform, T(_b, scalar(0.0, 2.0))),
        "nk3.closed_form_coefficients": call(
            nk3.closed_form_coefficients,
            T(_b, scalar(0.01, 1.0), scalar(0.2, 4.0), scalar(0.5, 3.0), scalar(0.0, 0.95)),
        ),
        "olg2.euler_steady_state": call(olg2.euler_steady_state, T(_a, _b, scalar(0.0, 1.0))),
        "olg2.steady_state_capital": call(olg2.steady_state_capital, T(_a, _b, scalar(0.0, 1.0))),
        "olg2.iterate_capital": call(
            olg2.iterate_capital, T(scalar(0.0, 2.0), ints(0, 10), _a, _b, scalar(0.0, 1.0))
        ),
        "rbc.steady_state": call(rbc.steady_state, T(_a, _b, scalar(0.0, 0.2))),
        "search.steady_state": call(search.steady_state, _SEARCH),
        "search.tightness_elasticity": call(
            search.tightness_elasticity,
            st.tuples(_SEARCH, scalar(0.0, 0.99)).map(lambda x: (*x[0], x[1])),
        ),
        "aiyagari.capital_demand": call(
            aiyagari.capital_demand,
            T(scalar(-0.08, 0.1), _a, scalar(0.0, 0.2), scalar(0.1, 2.0)),
            keep=NOCHECK,  # IEEE inf/nan outside the domain; only a raw Python error is a failure
        ),
        "aiyagari.wage": call(
            aiyagari.wage, T(scalar(-0.08, 0.1), _a, scalar(0.0, 0.2)), keep=NOCHECK
        ),
        "asset_upper_bound": call(
            asset_upper_bound,
            T(_b, scalar(-0.05, 0.1), scalar(0.1, 3.0), scalar(1.0, 100.0), scalar(100.0, 1000.0)),
        ),
        "crra": call(utility.crra, T(scalar_or_array, scalar(0.2, 5.0)), keep=NOCHECK),
        "crra_marginal": call(
            utility.crra_marginal, T(scalar_or_array, scalar(0.2, 5.0)), keep=NOCHECK
        ),
        "crra_marginal_inverse": call(
            utility.crra_marginal_inverse, T(scalar_or_array, scalar(0.2, 5.0)), keep=NOCHECK
        ),
        "utility.exp": call(utility.exp, T(scalar_or_array), keep=NOCHECK),
        "utility.log": call(utility.log, T(scalar_or_array), keep=NOCHECK),
        "is_available": call(
            is_available,
            T(st.one_of(st.text(max_size=8), junk, st.sampled_from(["numpy", "numba", "jax"]))),
            keep=NOCHECK,
        ),
        "resolve_backend": call(
            resolve_backend,
            T(
                st.sampled_from(["linear_interp_1d", "markov_paths", "bogus", None, 3]),
                st.sampled_from([None, "numpy", "numba", "jax", "bogus", 3]),
            ),
            keep=NOCHECK,
        ),
    }
)
PIPELINES["resolve_config"] = Target(
    lambda a: resolve_config(EGMConfig, a[0]),
    T(
        mostly(
            st.fixed_dictionaries({}, optional={"tol": scalar(1e-9, 1e-3), "max_iter": ints(1, 9)}),
            st.dictionaries(
                st.sampled_from(["tol", "max_iter", "damping", "anderson", "bogus"]),
                st.one_of(real, counts, junk),
                max_size=3,
            ),
            n=1,
        )
    ),
    (resolve_config,),
    keep=NOCHECK,
)


# ---- a solved household and everything downstream of it ----------------------------------------
_valid_household = st.tuples(
    st.floats(0.85, 0.985), st.floats(1.0, 4.0), st.floats(-0.01, 0.03), st.floats(0.0, 0.95),
    st.floats(0.02, 0.3), st.integers(8, 14), st.integers(2, 3),
)  # fmt: skip
_wild_household = st.tuples(
    scalar(0.85, 0.985), scalar(1.0, 4.0), scalar(-0.01, 0.03), scalar(0.0, 0.95),
    scalar(0.02, 0.3), ints(8, 14), ints(2, 3),
)  # fmt: skip
HOUSEHOLD = mostly(_valid_household, _wild_household)


def _household_model(key: tuple[Any, ...]) -> Any:
    beta, sigma, r, rho, sigma_e, n_a, n_z = key
    return models.load(
        "consumption_savings", beta=beta, sigma=sigma, r=r, rho=rho, sigma_e=sigma_e,
        n_a=n_a, n_z=n_z, a_max=20.0,
    ).compile()  # fmt: skip


@functools.lru_cache(maxsize=256)
def _household(key: tuple[Any, ...]) -> Any:
    return solve(_household_model(key), method="egm", max_iter=300)


def _mass(sol: Any, mode: str) -> Any:
    """A stationary mass, or one of several wrong ones."""
    mu = stationary_distribution_young(sol)
    return {
        "stationary": mu,
        "uniform": np.full(mu.shape, 1.0 / mu.size),
        "zeros": np.zeros(mu.shape),
        "wrong_shape": mu[:-1],
        "nan": np.where(np.arange(mu.size).reshape(mu.shape) == 0, np.nan, mu),
    }[mode]


_modes = st.sampled_from(["stationary", "uniform", "zeros", "wrong_shape", "nan"])
# mostly valid masses, so the iteration itself is reached; the bad ones stay in the mix
_iter_modes = st.sampled_from(
    ["stationary", "stationary", "uniform", "uniform", "zeros", "zeros", "wrong_shape", "nan"]
)
_hh_options = {
    "simulate": T(HOUSEHOLD, ints(1, 12), ints(1, 12), ints(0, 4), st.one_of(st.none(), scalar(0.0, 10.0)), rngs),
    "simulate_irf": T(HOUSEHOLD, ints(1, 3), ints(1, 8), ints(5, 20), ints(0, 6), st.booleans(), rngs),
    "young": T(HOUSEHOLD, scalar(1e-12, 1e-6), ints(5, 200)),
    "iterate": T(HOUSEHOLD, _iter_modes, ints(1, 5)),
    "cev": T(HOUSEHOLD, HOUSEHOLD, st.sampled_from(["none", "stationary", "uniform", "zeros", "wrong_shape"])),
}  # fmt: skip


def _cev(a: Any) -> Any:
    base, reform = _household(a[0]), _household(a[1])
    return cev(base, reform, None if a[2] == "none" else _mass(base, a[2]))


PIPELINES.update(
    {
        "simulate": Target(
            lambda a: simulate(
                _household(a[0]), n_periods=a[1], n_agents=a[2], burn_in=a[3], init=a[4], rng=a[5]
            ),
            _hh_options["simulate"],
            (simulate,),
            min_valid=0.1,
            max_examples=80,
        ),
        "simulate_irf": Target(
            lambda a: simulate_irf(
                _household(a[0]),
                shock_steps=a[1],
                horizon=a[2],
                n_paths=a[3],
                burn_in=a[4],
                log=a[5],
                rng=a[6],
            ),
            _hh_options["simulate_irf"],
            (simulate_irf,),
            min_valid=0.1,
            max_examples=40,
        ),
        "stationary_distribution_young": Target(
            lambda a: stationary_distribution_young(_household(a[0]), tol=a[1], max_iter=a[2]),
            _hh_options["young"],
            (stationary_distribution_young,),
            min_valid=0.1,
            max_examples=80,
        ),
        "iterate_distribution": Target(
            lambda a: iterate_distribution(_mass(_household(a[0]), a[1]), _household(a[0]), a[2]),
            _hh_options["iterate"],
            (iterate_distribution,),
            min_valid=0.1,
            max_examples=80,
        ),
        "mpc": Target(
            lambda a: mpc(_household(a[0]), a[1]),
            T(HOUSEHOLD, scalar(-1.0, 5.0)),
            (mpc,),
            min_valid=0.1,
            max_examples=60,
        ),
        "average_mpc": Target(
            lambda a: average_mpc(
                _household(a[0]), _mass(_household(a[0]), a[1]), a[2], a[3], a[4]
            ),
            T(HOUSEHOLD, _iter_modes, scalar(-0.5, 5.0), ints(1, 5), scalar(0.5, 1.0)),
            (average_mpc,),
            min_valid=0.1,
            max_examples=80,
        ),
        "hand_to_mouth_share": Target(
            lambda a: hand_to_mouth_share(_household(a[0]), _mass(_household(a[0]), a[1]), a[2]),
            T(HOUSEHOLD, _iter_modes, scalar(0.01, 1.0)),
            (hand_to_mouth_share,),
            min_valid=0.1,
            max_examples=60,
        ),
        "build_transition_matrix": Target(
            lambda a: build_transition_matrix(_household(a[0])),
            T(HOUSEHOLD),
            (build_transition_matrix,),
            min_valid=0.1,
            max_examples=60,
        ),
        "euler_errors": Target(
            lambda a: euler_errors(_household(a[0])),
            T(HOUSEHOLD),
            (euler_errors,),
            min_valid=0.1,
            max_examples=60,
        ),
        "euler_error_grid": Target(
            lambda a: euler_error_grid(_household(a[0])),
            T(HOUSEHOLD),
            (euler_error_grid,),
            keep=NOCHECK,
            min_valid=0.1,
            max_examples=60,  # NaN marks constrained states, by design
        ),
        "evaluate_policy_value": Target(
            lambda a: evaluate_policy_value(_household(a[0])),
            T(HOUSEHOLD),
            (evaluate_policy_value,),
            min_valid=0.1,
            max_examples=60,
        ),
        "cev": Target(_cev, _hh_options["cev"], (cev,), min_valid=0.05, max_examples=60),
    }
)


# ---- DSGE pipeline: solve, then impulse responses, simulation, moments, likelihood --------------
def _dsge_call(draw: st.DrawFn) -> tuple[str, tuple[tuple[str, float], ...]]:
    name = draw(st.sampled_from(["nk3", "olg2", "rbc"]))
    keys = MODEL_KEYS[name]
    chosen = draw(st.lists(st.sampled_from(sorted(keys)), max_size=3, unique=True))
    out: dict[str, float] = {}
    for k in chosen:
        d = keys[k]
        out[k] = draw(mostly(st.floats(0.7 * d, 1.3 * d), wild))
    return name, tuple(sorted(out.items()))


DSGE = st.composite(_dsge_call)()


@functools.lru_cache(maxsize=64)
def _dsge(key: tuple[str, tuple[tuple[str, float], ...]]) -> Any:
    return solve(models.load(key[0], **dict(key[1])).compile())


def _first(sol: Any, shock: Any) -> Any:
    return (sol.shocks[0] if sol.shocks else "none") if shock == "first" else shock


_shock_ids = st.sampled_from(["first", "first", 0, 1, -1, 7, "bogus", None])
_store = st.sampled_from([None, "all", ["bogus"], []])
_lags = st.one_of(st.just((1,)), st.lists(ints(0, 4), max_size=3).map(tuple), junk)


@st.composite
def _ll_inputs(draw: st.DrawFn) -> tuple[Any, ...]:
    key = draw(DSGE)
    obs = draw(st.sampled_from(["first", "first2", "bogus"]))
    t = draw(st.integers(0, 8))
    data = draw(hnp.arrays(np.float64, (t, draw(st.integers(1, 2))), elements=st.floats(-1.0, 1.0)))
    return key, obs, data, draw(scalar(0.0, 0.1))


def _loglik(a: Any) -> Any:
    sol = _dsge(a[0])
    obs = {"first": list(sol.variables[:1]), "first2": list(sol.variables[:2]), "bogus": ["bogus"]}[
        a[1]
    ]
    return loglik_state_space(sol, obs, a[2], a[3])


PIPELINES.update(
    {
        "irf": Target(
            lambda a: irf(_dsge(a[0]), _first(_dsge(a[0]), a[1]), a[2], a[3]),
            T(DSGE, _shock_ids, scalar(-2.0, 2.0), ints(1, 12)),
            (irf,), min_valid=0.1, max_examples=60,
        ),
        "simulate_linear": Target(
            lambda a: simulate_linear(
                _dsge(a[0]), n_periods=a[1], n_agents=a[2], burn_in=a[3], rng=a[4],
                store=list(_dsge(a[0]).variables) if a[5] == "all" else a[5],
            ),
            T(DSGE, ints(1, 12), ints(1, 6), ints(0, 5), rngs, _store),
            (simulate_linear,), min_valid=0.1, max_examples=60,
        ),
        "second_order": Target(
            lambda a: _second_order(a[0], a[1]), T(DSGE, scalar(1e-5, 1e-2)),
            (second_order,), min_valid=0.1, max_examples=40,
        ),
        "simulate_pruned": Target(
            lambda a: simulate_pruned(second_order(_dsge(a[0])), a[1], burn_in=a[2], rng=a[3]),
            T(DSGE, ints(1, 12), ints(0, 5), rngs),
            (simulate_pruned,), min_valid=0.1, max_examples=40,
        ),
        "theoretical_moments": Target(
            lambda a: theoretical_moments(_dsge(a[0]), a[1]),
            T(DSGE, _lags),
            (theoretical_moments,), min_valid=0.1, max_examples=60,
        ),
        "loglik_state_space": Target(
            _loglik, _ll_inputs(), (loglik_state_space,), min_valid=0.05, max_examples=60,
        ),
    }
)  # fmt: skip


# ---- stationary-equilibrium solvers ------------------------------------------------------------
def _sse(a: Any) -> Any:
    price, lo, hi, tol, warm, method, options = a

    def factory(r: float) -> Any:
        return models.load("consumption_savings", r=r, n_a=10, n_z=2, a_max=20.0).compile()

    def excess(r: float, sol: Any, mu: Any) -> Any:
        return aggregate(mu, sol.grids["assets"][:, None]) - 2.0, {}

    return solve_stationary_equilibrium(
        factory,
        price,
        (lo, hi),
        excess,
        tol=tol,
        warm_start=warm,
        method=method,
        solve_options=options,
    )


PIPELINES.update(
    {
        "solve_stationary_equilibrium": Target(
            _sse,
            T(
                st.sampled_from(["r", "r", "r", "bogus", None]), st.floats(-0.02, 0.0),
                st.floats(0.02, 0.04),
                scalar(1e-9, 1e-3), st.booleans(), st.sampled_from(["auto", "egm", "vfi", "bogus"]),
                st.one_of(st.none(), st.dictionaries(st.sampled_from(["max_iter", "bogus"]), ints(5, 100), max_size=2)),
            ),
            (solve_stationary_equilibrium,), min_valid=0.03, max_examples=25,
        ),
        "aiyagari.equilibrium": Target(
            lambda a: aiyagari.equilibrium(**a[1]), model_call(only=("aiyagari",)),
            (aiyagari.equilibrium,), min_valid=0.05, max_examples=15,
        ),
        "aiyagari.transition": Target(
            lambda a: aiyagari.transition(a[0], damping=a[1], max_iter=a[2], **a[3][1]),
            T(st.one_of(st.lists(st.floats(0.9, 1.1), min_size=1, max_size=6), vec()), scalar(0.05, 1.0),
              ints(1, 20), model_call(only=("aiyagari",))),
            (aiyagari.transition,), min_valid=0.02, max_examples=15,
        ),
        "huggett.equilibrium": Target(
            lambda a: huggett.equilibrium(**a[1]), model_call(only=("huggett",)),
            (huggett.equilibrium,), min_valid=0.05, max_examples=15,
        ),
        "aiyagari_labour.equilibrium": Target(
            lambda a: aiyagari_labour.equilibrium(**a[1]), model_call(only=("aiyagari_labour",)),
            (aiyagari_labour.equilibrium,), min_valid=0.05, max_examples=15,
        ),
        "public_debt.equilibrium": Target(
            lambda a: (lambda e: (e, public_debt.welfare_gain(e, e)))(public_debt.equilibrium(**a[1])), model_call(only=("public_debt",)),
            (public_debt.equilibrium, public_debt.welfare_gain), min_valid=0.0, max_examples=5,
        ),
        "capital_tax.equilibrium": Target(
            lambda a: capital_tax.equilibrium(**a[1]), model_call(only=("capital_tax",)),
            (capital_tax.equilibrium,), min_valid=0.0, max_examples=10,
        ),
        "capital_tax.reform": Target(
            lambda t: capital_tax.reform(_tax_economy(), t, n_periods=5, max_iter=5), scalar(-0.3, 0.6),
            (capital_tax.reform,), min_valid=0.0, max_examples=2,
        ),
        "entrepreneurs.equilibrium": Target(
            lambda a: entrepreneurs.equilibrium(**{"n_a": 20, "n_labour": 2, "n_business": 2, a[0]: a[1]}),
            T(st.sampled_from([*sorted(entrepreneurs.PARAMS), "tol", "bogus"]), scalar(-0.5, 1.5)),
            (entrepreneurs.equilibrium,), min_valid=0.0, max_examples=10,
        ),
        "entrepreneurs.reform": Target(
            lambda a: entrepreneurs.reform(_owners_economy(), tax_labour=a[0], tax_capital=a[1], tax_wealth=a[2], n_periods=5, max_iter=5),
            T(scalar(-0.6, 1.0), scalar(-0.6, 1.0), scalar(-0.1, 0.2)),
            (entrepreneurs.reform,), min_valid=0.0, max_examples=5,
        ),
        "solve_life_cycle": Target(
            lambda a: _life(*a[:4], a[4:]),
            T(vec(), mostly(st.sampled_from([np.ones(1), np.array([0.3, 0.7])]), vec()), stochastic(), scalar(0.0, 1.0), scalar(0.5, 1.1), scalar(0.5, 5.0), scalar(-0.5, 5.0), scalar(-0.5, 5.0)),
            (solve_life_cycle,), min_valid=0.0,
        ),
        "life_cycle.population": Target(
            lambda a: life_cycle.population(**{"n_a": 30, "n_ability": 2, "earnings_cuts": _CUTS, a[0]: a[1]}).moments(),
            T(st.sampled_from([*sorted(life_cycle.PARAMS), "a_max", "tol", "bogus"]), scalar(-0.5, 1.5)),
            (life_cycle.population,), min_valid=0.0, max_examples=10,
        ),
        "life_cycle.wealth_gap": Target(
            lambda a: life_cycle.wealth_gap(_lives().history(a[0], (a[1], a[2])), _lives().history(a[0])),
            T(st.integers(20, 105), scalar(-0.2, 1.2), scalar(-0.2, 1.2)),
            (life_cycle.wealth_gap,), min_valid=0.0, max_examples=20,
        ),
        "aiyagari.excess_demand": Target(
            lambda a: aiyagari.excess_demand(np.resize(a[0], np.shape(a[2])), *a[1:5], SimpleNamespace(r=a[5], alpha=a[6], delta=a[7])),
            T(array_nd(2), array_nd(2), array_nd(2), vec(), vec(), scalar(-0.08, 0.1), _a, scalar(0.0, 0.2)),
            (aiyagari.excess_demand,), keep=NOCHECK,
        ),
        "huggett.excess_demand": Target(
            lambda a: huggett.excess_demand(np.resize(a[0], np.shape(a[2])), *a[1:], None), T(array_nd(2), array_nd(2), array_nd(2), vec(), vec()),
            (huggett.excess_demand,), keep=NOCHECK,
        ),
        "reservation_wage": Target(
            lambda a: mccall.reservation_wage(_solve_model(("mccall", a[0]))),
            T(mostly(st.fixed_dictionaries({"beta": st.floats(0.6, 0.95), "n_w": ints(3, 15)}),
                     st.dictionaries(st.sampled_from(["beta", "c", "n_w"]), st.one_of(st.floats(0.0, 1.0), wild, ints(3, 15)), max_size=2), n=1)),
            (mccall.reservation_wage,), min_valid=0.1, max_examples=40, keep=NOCHECK,  # nan is the documented "no offer accepted"
        ),
        "build_model": Target(
            lambda a: build_model(a[0]),
            T(st.one_of(
                st.tuples(st.just("rbc"), st.fixed_dictionaries({"beta": st.floats(0.9, 0.99)})),
                st.sampled_from(["consumption_savings", "bogus", "x:y", "dynecon.models.rbc:build", "math:nope", "", None, 3]),
                st.tuples(st.sampled_from(["consumption_savings", "rbc"]), st.dictionaries(st.sampled_from(["beta", "bogus"]), real, max_size=2)),
                st.dictionaries(st.sampled_from(["name", "model", "overrides"]), junk, max_size=2),
            )),
            (build_model, normalise_build), keep=NOCHECK, min_valid=0.1,
        ),
    }
)  # fmt: skip

# ---- estimation on a pure-simulation model ------------------------------------------------------
_simulated = None


def _dummy_model() -> Any:
    m = Model("dummy")
    m.params(
        rho=Param(0.5, bounds=(0.0, 0.999), free=True),
        sigma=Param(1.0, bounds=(0.01, 5.0), free=True),
    )
    m.params(beta=Param(0.9))
    m.set_problem(
        "finite_dp",
        reward=lambda p: np.ones((1, 1)),
        transition=lambda p: np.ones((1, 1, 1)),
        discount="beta",
    )
    return m.compile()


def _ar_moments(model: Any, seed: int) -> Any:
    y = lfilter(
        [model.p.sigma], [1.0, -model.p.rho], np.random.default_rng(seed).standard_normal(150)
    )
    return np.array([y.var(), np.corrcoef(y[1:], y[:-1])[0, 1]])


_free = mostly(
    st.sampled_from([["rho", "sigma"], ["rho"]]), st.sampled_from([["bogus"], [], ["rho", "rho"]])
)


@functools.lru_cache(maxsize=1)
def _fitted() -> Any:
    return smm(
        _dummy_model(), ["rho", "sigma"], np.array([1.5, 0.5]), _ar_moments, n_obs=150, n_sim=1.0
    )


def _sim_for_moments() -> Any:
    global _simulated
    if _simulated is None:
        _simulated = simulate(
            _household((0.95, 2.0, 0.02, 0.9, 0.1, 10, 2)), n_periods=30, n_agents=5, rng=0
        )
    return _simulated


_moment_names = st.lists(
    st.sampled_from(
        [
            "mean_assets",
            "std_consumption",
            "var_assets",
            "autocorr_assets",
            "autocorr2_consumption",
            "p50_assets",
            "gini_assets",
            "corr:assets:consumption",
            "slope:consumption:assets",
            "bogus",
            "mean_bogus",
            "corr:assets",
            "p500_assets",
        ]
    ),
    max_size=4,
)


def _moment_fn_call(a: Any) -> Any:
    ms = MomentSet(tuple(MomentTarget(n, 0.0) for n in a[0]))
    fn = make_moment_fn(ms, a[1], a[2])
    return fn(_household_model((0.95, 2.0, 0.02, 0.9, 0.1, 10, 2)), a[3])


PIPELINES.update(
    {
        "model_moments": Target(
            lambda a: model_moments(_sim_for_moments(), a[0]), T(_moment_names),
            (model_moments,), min_valid=0.1, max_examples=80,
        ),
        "make_moment_fn": Target(
            _moment_fn_call,
            T(
                _moment_names,
                st.one_of(st.none(), st.dictionaries(st.sampled_from(["max_iter", "bogus"]), ints(5, 100), max_size=2)),
                mostly(
                    st.fixed_dictionaries({"n_periods": ints(2, 12)}, optional={"n_agents": ints(2, 12)}),
                    st.one_of(
                        st.none(),
                        st.dictionaries(st.sampled_from(["n_periods", "n_agents", "bogus"]), ints(2, 12), max_size=3),
                    ),
                ),
                ints(0, 5),
            ),
            (make_moment_fn,), min_valid=0.05, max_examples=30,
        ),
        "smm": Target(
            lambda a: smm(_dummy_model(), a[0], a[1], _ar_moments, n_obs=a[2], n_sim=a[3], weights=a[4]),
            T(_free, mostly(st.just(np.array([1.5, 0.5])), vec(2)), ints(20, 200), scalar(0.5, 3.0),
              mostly(st.sampled_from(["identity", "optimal"]), st.sampled_from(["bogus", None]))),
            (smm,), min_valid=0.05, max_examples=25,
        ),
        "identification_report": Target(
            lambda a: identification_report(_fitted(), a[0], a[1]), T(scalar(1e-6, 0.1), scalar(1e-9, 1e-3)),
            (identification_report,), min_valid=0.1, max_examples=40,
        ),
        "loss_profile": Target(
            lambda a: loss_profile(_fitted(), a[0], a[1], a[2]),
            T(st.sampled_from(["rho", "sigma", "bogus", None]), vec(4), st.booleans()),
            (loss_profile,), min_valid=0.05, max_examples=20,
        ),
        "bayes_estimate": Target(
            lambda a: bayes_estimate(
                _dummy_model(), a[0], lambda m: float(-50 * (m.p.rho - 0.5) ** 2 - 50 * (m.p.sigma - 1.0) ** 2),
                a[1], n_chains=a[2], burn_in=a[3], rng=a[4],
            ),
            T(_free, ints(10, 30), ints(1, 2), ints(0, 20), rngs),
            (bayes_estimate,), min_valid=0.05, max_examples=15,
        ),
    }
)  # fmt: skip


# ---- batch solves, sweeps and one-period claims -------------------------------------------------
_HH_KEY = (0.95, 2.0, 0.02, 0.9, 0.1, 10, 2)
_grid_values = st.lists(st.one_of(st.floats(0.85, 0.98), real), max_size=3)
_param_grids = mostly(
    st.fixed_dictionaries({"beta": st.lists(st.floats(0.85, 0.98), min_size=1, max_size=3)}),
    st.one_of(
        st.dictionaries(st.sampled_from(["beta", "sigma", "r", "bogus"]), _grid_values, max_size=2),
        st.lists(
            st.dictionaries(st.sampled_from(["beta", "sigma", "bogus"]), real, max_size=2),
            max_size=3,
        ),
        junk,
    ),
    n=4,
)
_metrics = {
    "mean_c": lambda sol: float(np.mean(sol.policy["consumption"])),
    "nan": lambda sol: float("nan"),
    "zero": lambda sol: 0.0,
    "text": lambda sol: "x",
}
_claim_payoffs = mostly(
    hnp.arrays(np.float64, (6,), elements=st.floats(-3.0, 3.0)),
    st.one_of(vec(), array_nd(), junk),
    n=2,
)

PIPELINES.update(
    {
        "price_one_period_claim": Target(
            lambda a: price_one_period_claim(_solve_model(("lucas_tree", {"n_z": 6})), a[0]),
            T(_claim_payoffs),
            (price_one_period_claim,),
            min_valid=0.2,
            max_examples=60,
        ),
        "elasticities": Target(
            lambda a: elasticities(
                _household_model(_HH_KEY), a[0], _metrics[a[1]], a[2], {"max_iter": 100}
            ),
            T(
                st.lists(st.sampled_from(["beta", "sigma", "r", "bogus"]), max_size=2),
                st.sampled_from(sorted(_metrics)),
                st.one_of(st.floats(0.001, 0.05), scalar(-1.0, 1.0)),
            ),
            (elasticities,),
            min_valid=0.05,
            max_examples=20,
        ),
        "solve_many": Target(
            lambda a: solve_many(_household_model(_HH_KEY), a[0], tol=a[1], max_iter=a[2]),
            T(_param_grids, scalar(1e-12, 1e-6), ints(5, 60)),
            (solve_many,),
            min_valid=0.03,
            max_examples=20,
            needs="jax",
        ),
    }
)  # fmt: skip


def _trust_call(name: Any) -> Any:
    """trust_builder_module edits the process environment; put it back after each example."""
    saved = os.environ.get(TRUST_ENV)
    try:
        return trust_builder_module(name)
    finally:
        if saved is None:
            os.environ.pop(TRUST_ENV, None)
        else:
            os.environ[TRUST_ENV] = saved


PIPELINES["trust_builder_module"] = Target(
    _trust_call,
    st.one_of(
        st.from_regex(r"[a-z_][a-z0-9_]{0,6}(\.[a-z_][a-z0-9_]{0,6}){0,2}", fullmatch=True),
        st.text(max_size=12),
        st.sampled_from(["mypkg", "a.b", "a:b", "a,b", "", " "]),
        junk,
    ),
    (trust_builder_module,),
    keep=NOCHECK,
    min_valid=0.2,
)


# ---- JAX kernels ---------------------------------------------------------------------------------
def _jax_perturbation(key: Any) -> Any:
    model = models.load(key[0], **dict(key[1])).compile()
    return solve_perturbation(model, backend="jax")


PIPELINES.update(
    {
        "solve_perturbation_jax": Target(
            lambda a: _jax_perturbation(a[0]), T(DSGE),
            (linearize_jax,), min_valid=0.05, max_examples=30, needs="jax",
        ),
        "kalman_loglik_jax": Target(
            lambda a: kalman_loglik_jax(*a), kalman_args(),
            (kalman_loglik_jax,), min_valid=0.2, max_examples=60, needs="jax",
            keep=NOCHECK,  # traced code cannot refuse values: NaN in gives NaN out by design
        ),
    }
)  # fmt: skip


# ---- exact-derivative estimation (JAX) ----------------------------------------------------------
def _sm_moments(kind: str) -> Any:
    def ok(mu: Any, c: Any, a_next: Any, a_grid: Any, z: Any, p: Any) -> Any:
        mean_a = (mu * a_next).sum()
        return [mean_a, (mu * c).sum(), (mu * a_next**2).sum() - mean_a**2]

    return {
        "ok": ok,
        "nan": lambda mu, c, a_next, a_grid, z, p: [float("nan"), (mu * c).sum()],
        "empty": lambda mu, c, a_next, a_grid, z, p: [],
        "text": lambda mu, c, a_next, a_grid, z, p: "x",
    }[kind]


_sm_kinds = mostly(st.just("ok"), st.sampled_from(["nan", "empty", "text"]))
_sm_free = mostly(
    st.sampled_from([["beta"], ["beta", "sigma_e"], ["sigma_e"], ["rho", "sigma_e"]]),
    st.sampled_from([[], ["bogus"], ["rho", "rho"], ["beta", "bogus"]]),
)
_sm_data = mostly(st.just(np.array([0.5, 1.0, 0.3])), vec(4))
_sm_opts = mostly(
    st.just({}),
    st.dictionaries(st.sampled_from(["tol", "max_iter"]), st.one_of(real, counts), max_size=2),
)
_sm_omega = mostly(st.just("diag3"), st.one_of(square(4), st.just("singular"), junk))
_sm_nobs = mostly(st.integers(10, 500), counts)


def _omega(spec: Any) -> Any:
    if isinstance(spec, str) and spec == "diag3":
        return np.diag([0.01, 0.01, 0.01])
    if isinstance(spec, str) and spec == "singular":
        return np.zeros((3, 3))
    return spec


def _sm_model() -> Any:
    return models.load("consumption_savings", n_a=8, n_z=2, a_max=20.0).compile()


@functools.lru_cache(maxsize=1)
def _sm_equilibrium_model() -> Any:
    """Aiyagari economy at its clearing rate, solved tightly enough for exact derivatives."""
    base = models.load("aiyagari", n_a=20, n_z=3, a_max=80.0).compile()

    def excess(r: float, sol: Any, mu: Any) -> Any:
        m = base.with_params(r=r)
        z = m.shock_process(sol.model.problem.shock).values
        args = (mu, sol.policy["consumption"], sol.policy["assets_next"], sol.grids["assets"], z)
        return float(aiyagari.excess_demand(*args, m.p)), {}

    beta, delta = base.parameters.values["beta"], base.parameters.values["delta"]
    eq = solve_stationary_equilibrium(
        lambda r: base.with_params(r=r), "r", (-delta + 1e-4, 1.0 / beta - 1.0 - 1e-4), excess,
        tol=1e-10, solve_options={"tol": 1e-11, "max_iter": 100_000},
    )  # fmt: skip
    return eq.model


def _quasi_posterior_call(a: Any) -> Any:
    """quasi_posterior with a cheap analytic moment map: each real evaluation is a JAX model solve
    (minutes per call under HMC), so the sampler glue and the argument checks are what is fuzzed."""
    from unittest import mock

    from dynecon.estimation import smm_exact as mod

    mat = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 3.0]])

    def evaluate(_m: Any, names: Any, _f: Any, _e: Any, theta: Any, _p: bool = False) -> Any:
        g = mat[:, : len(names)]
        return g @ np.asarray(theta), g

    with mock.patch.object(mod, "_evaluate", evaluate):
        return quasi_posterior(
            _sm_model(), a[0], a[1], _sm_moments(a[2]), _omega(a[3]), n_obs=a[4], n_draws=a[5],
            n_chains=a[6], n_warmup=a[7], rng=a[8],
        )  # fmt: skip


PIPELINES.update(
    {
        "stationary_moments": Target(
            lambda a: stationary_moments(_sm_model(), a[0], _sm_moments(a[1]), **a[2]),
            T(_sm_free, _sm_kinds, _sm_opts),
            (stationary_moments,), min_valid=0.05, max_examples=25, needs="jax",
        ),
        "mixture_moments": Target(
            lambda a: mixture_moments(
                models.load("consumption_savings", n_a=8, n_z=2, a_max=20.0).compile(),
                a[0], _sm_moments(a[1]), **a[2],
            ),
            T(_sm_free, _sm_kinds, _sm_opts),
            (mixture_moments,), min_valid=0.03, max_examples=20, needs="jax",
        ),
        "smm_exact": Target(
            lambda a: smm_exact(
                _sm_model(), a[0], a[1], _sm_moments(a[2]), _omega(a[3]), n_obs=a[4], weights=a[5],
                max_iter=a[6], starts=a[7], patient=a[8],
            ),
            T(
                _sm_free, _sm_data, _sm_kinds, _sm_omega, _sm_nobs,
                mostly(st.sampled_from(["identity", "optimal"]), st.sampled_from(["bogus", None])),
                mostly(st.integers(1, 30), counts),
                mostly(st.just([]), st.sampled_from([[[0.9, 0.1]], [[0.9]], "x"])),
                mostly(st.just(False), st.sampled_from([True, None])),
            ),
            (smm_exact,), min_valid=0.03, max_examples=20, needs="jax",
            keep=lambda r: (r.estimates, r.std_errors, r.loss, r.jacobian, r.model_moments),  # n_sim is inf by design
        ),
        "quasi_posterior": Target(
            _quasi_posterior_call,
            T(
                _sm_free, _sm_data, _sm_kinds, _sm_omega, _sm_nobs,
                mostly(st.integers(10, 20), counts), mostly(st.integers(1, 2), counts),
                mostly(st.integers(20, 30), counts), rngs,
            ),
            (quasi_posterior,), min_valid=0.02, max_examples=15, needs="jax",
        ),
        "equilibrium_moments": Target(
            lambda a: equilibrium_moments(
                _sm_equilibrium_model(), a[0], a[1], aiyagari.excess_demand, _sm_moments(a[2]), **a[3]
            ),
            T(
                _sm_free, mostly(st.just("r"), st.sampled_from(["beta", "bogus", None])),
                _sm_kinds, _sm_opts,
            ),
            (equilibrium_moments,), min_valid=0.02, max_examples=20, needs="jax",
        ),
    }
)  # fmt: skip
