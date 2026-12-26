"""Compare ``aiyagari.transition`` with the Sequence-Space Jacobian toolkit; print the references.

The output ends with the ``REF`` table of ``tests/crosscheck/test_transition_ssj.py``. Run it from
an environment of its own (the toolkit is not a Dynecon dependency)::

    pip install sequence-jacobian numba scipy
    python scripts/crosscheck_ssj_transition.py

The asset grid, income values and transition matrix come from Dynecon; the household, distribution,
steady state and transition are the toolkit's. It dates capital at the end of the period, so
``K_ssj[t]`` is ``capital[t + 1]`` here; r, w, Y, C and Z have the same dates in both.
"""

from __future__ import annotations

import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dynecon.models import aiyagari  # noqa: E402

KW: dict[str, Any] = dict(sigma=2.0, rho=0.9, sigma_e=0.1, n_a=80, n_z=5, a_max=200.0)
PERIODS = [0, 1, 2, 5, 10, 20, 40, 80, 150]
SHOCK = 0.8 ** np.arange(200)
NODES = [0, 10, 20, 30, 40, 50, 60]
FIELDS = {"K": "capital", "r": "r", "w": "wage", "Y": "output", "C": "consumption"}


def ssj_model() -> Any:
    from sequence_jacobian import (  # type: ignore[import-not-found]
        create_model,
        hetblocks,
        simple,
    )

    def income(w, e_grid):  # type: ignore[no-untyped-def]
        y = w * e_grid
        return y

    @simple
    def firm(K, Z, alpha, delta):  # type: ignore[no-untyped-def]
        r = alpha * Z * K(-1) ** (alpha - 1) - delta
        w = (1 - alpha) * Z * K(-1) ** alpha
        Y = Z * K(-1) ** alpha
        return r, w, Y

    @simple
    def market(K, A):  # type: ignore[no-untyped-def]
        asset_mkt = A - K
        return asset_mkt

    return create_model([hetblocks.hh_sim.hh.add_hetinputs([income]), firm, market])


def ssj_steady_state(model: Any, eq: Any, delta: float = 0.08) -> Any:
    shock = eq.model.shock_process("income")
    k = eq.aggregates["capital_supply"]
    return model.solve_steady_state(
        dict(beta=0.96, eis=0.5, alpha=0.36, delta=delta, Z=1.0)
        | dict(a_grid=eq.model.grids["assets"], e_grid=shock.values, Pi=shock.P),
        {"K": (0.95 * k, 1.05 * k)},
        ["asset_mkt"],
        solver="brentq",
        solver_kwargs=dict(rtol=1e-14),
        ttol=1e-12,
        options={"hh": dict(backward_tol=1e-13, forward_tol=1e-14)},
    )


def on_our_dates(ss: Any, impulse: Any, k_0: float) -> dict[str, Any]:
    """Toolkit deviations as levels, with capital moved to our beginning-of-period dates."""
    out = {name: ss[name] + impulse[name] for name in FIELDS}
    out["K"] = np.concatenate([[k_0], out["K"][:-1]])
    return out


def report(label: str, ours: dict[str, Any], theirs: dict[str, Any], ss: Any) -> None:
    gaps = {k: np.abs(ours[k] - theirs[k]).max() / np.abs(theirs[k] - ss[k]).max() for k in FIELDS}
    print(f"{label:34s}" + "  ".join(f"{k} {v:.1e}" for k, v in gaps.items()))


def levels(path: Any) -> dict[str, Any]:
    return {name: getattr(path, field) for name, field in FIELDS.items()}


def main() -> None:
    eq = aiyagari.equilibrium(**KW)
    model = ssj_model()
    ss = ssj_steady_state(model, eq)
    mass = ss.internals["hh"]["D"].T
    print(f"# sequence-jacobian {version('sequence-jacobian')}, numpy {np.__version__}")
    k_gap = eq.aggregates["capital_supply"] - ss["K"]
    print(f"steady state: r {eq.price - ss['r']:.1e}  K {k_gap:.1e}")
    print(f"distribution: largest difference {np.abs(eq.distribution - mass).max():.1e}")
    ref: dict[str, Any] = {
        "steady": [ss["r"], ss["K"], ss["C"]],
        "cdf": np.cumsum(mass.sum(axis=1))[NODES],
    }

    het = dict(hh=dict(h=1e-5, twosided=True))
    unit = model.solve_impulse_linear(ss, ["K"], ["asset_mkt"], {"Z": SHOCK}, options=het)
    linear = on_our_dates(ss, unit, ss["K"])
    ref["linear"] = {k: (linear[k] - ss[k])[PERIODS] for k in FIELDS}
    base = levels(aiyagari.transition(np.ones(200), tol=1e-12, **KW))
    for size in (1e-2, 1e-3, 1e-4, 1e-5, -1e-5):
        ours = levels(aiyagari.transition(1.0 + size * SHOCK, tol=1e-12, **KW))
        scaled = {k: ss[k] + (ours[k] - base[k]) / size for k in FIELDS}
        report(f"linear, shock {size:g}", scaled, linear, ss)

    solve = dict(tol=1e-11, maxit=60, verbose=False)
    for size in (0.01, 0.05, -0.05):
        theirs = on_our_dates(
            ss,
            model.solve_impulse_nonlinear(
                ss, ["K"], ["asset_mkt"], {"Z": size * SHOCK}, options={model.name: solve}
            ),
            ss["K"],
        )
        ref[f"{size:+g}"] = {k: theirs[k][PERIODS] for k in FIELDS}
        for tol in (1e-7, 1e-10):
            ours = levels(aiyagari.transition(1.0 + size * SHOCK, tol=tol, **KW))
            report(f"nonlinear {size:+g}, our tol {tol:g}", ours, theirs, ss)

    new = ssj_steady_state(model, aiyagari.equilibrium(**{**KW, "delta": 0.07}), delta=0.07)
    theirs = on_our_dates(
        new,
        model.solve_impulse_nonlinear(
            new, ["K"], ["asset_mkt"], {"Z": 0 * SHOCK}, ss_initial=ss, options={model.name: solve}
        ),
        ss["K"],
    )
    ref["delta"] = {k: theirs[k][PERIODS] for k in FIELDS}
    ours = levels(aiyagari.transition(np.ones(200), initial=eq, tol=1e-10, **{**KW, "delta": 0.07}))
    report("permanent, delta 0.08 to 0.07", ours, theirs, new)

    print("REF = {")
    for key, value in ref.items():
        if isinstance(value, dict):
            print(f'    "{key}": {{')
            for k, v in value.items():
                print(f'        "{k}": {[float(f"{x:.11g}") for x in v]},')
            print("    },")
        else:
            print(f'    "{key}": {[float(f"{x:.11g}") for x in value]},')
    print("}")


if __name__ == "__main__":
    main()
