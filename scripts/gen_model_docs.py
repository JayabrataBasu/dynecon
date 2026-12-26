"""Generate ``docs/models/*.md`` and ``docs/models/index.md`` from the model registry."""

from __future__ import annotations

import importlib
from pathlib import Path

from dynecon import models

ROOT = Path(__file__).resolve().parents[1]

# Per-model prose that cannot be derived from code: equations, method, benchmark and test.
META: dict[str, dict[str, str]] = {
    "consumption_savings": {
        "equations": "$V(a,z)=\\max_{a'\\ge a_{min}}u(c)+\\beta E[V(a',z')]$, $c=(1+r)a+z-a'$; $\\ln z$ AR(1).",
        "method": "EGM (default); VFI for comparison.",
        "benchmark": "Permanent-income limit ($\\beta(1+r)=1$, no risk: $a'=a$); the infinite-horizon MPC "
        "$1-\\beta^{1/\\sigma}(1+r)^{(1-\\sigma)/\\sigma}$ (informational).",
        "test": "Policy identity under permanent income; concavity of $c(a)$; the constraint binds only at "
        "low wealth and income.",
        "example": "sol = ek.solve(models.load('consumption_savings').compile())",
    },
    "brock_mirman": {
        "equations": "$k'=\\alpha\\beta zk^\\alpha$, $c=(1-\\alpha\\beta)zk^\\alpha$ with log utility and full depreciation.",
        "method": "VFI, EGM (`saving` form) and perturbation (`problem='dsge'`).",
        "benchmark": "The closed-form policy above (exact for every $z$ process).",
        "test": "VFI within two grid spacings, EGM to 1e-10, perturbation coefficients $(\\alpha,1)$ to 1e-10.",
        "example": "sol = ek.solve(models.load('brock_mirman', problem='dsge').compile())",
    },
    "rbc": {
        "equations": "Euler $c^{-\\sigma}=\\beta E[c'^{-\\sigma}(\\alpha z'k'^{\\alpha-1}+1-\\delta)]$, $k'=(1-\\delta)k+i$, $y=zk^\\alpha$.",
        "method": "Perturbation (default); EGM via `problem='saving'`.",
        "benchmark": "Steady state $k/y=\\alpha/(1/\\beta-1+\\delta)$, $i/y=\\delta k/y$.",
        "test": "Steady-state identities, $\\delta=1$ reproduces Brock-Mirman, perturbation vs EGM near the steady state, IRF shape.",
        "example": "sol = ek.solve(models.load('rbc').compile()); irf = irf(sol, 'eps_z')",
    },
    "search": {
        "equations": "$u'=u+s(1-u)-m\\theta^{1-\\eta}u$, $v=\\theta u$, $\\frac{c\\theta^{\\eta}}{m}=\\beta E[(1-\\gamma)(z'-b)-\\gamma c\\theta'+(1-s)\\frac{c\\theta'^{\\eta}}{m}]$.",
        "method": "Perturbation.",
        "benchmark": "Closed-form log-linear elasticity of tightness to productivity (`tightness_elasticity`).",
        "test": "Free entry and flow balance in the steady state; elasticity against the closed form; a higher $b$ amplifies.",
        "example": "sol = ek.solve(models.load('search').compile()); irf = irf(sol, 'eps_z')",
    },
    "mccall": {
        "equations": "$\\bar w=c+\\frac{\\beta}{1-\\beta}E[(w'-\\bar w)^+]$.",
        "method": "Tabular VFI on a `finite_dp` problem.",
        "benchmark": "Uniform offers: $k\\bar w^2-(2k+1)\\bar w+(k+c)=0$, $k=\\beta/(2(1-\\beta))$.",
        "test": "Reservation wage within one grid spacing; comparative statics in $c$ and $\\beta$; threshold rule.",
        "example": "w = mccall.reservation_wage(ek.solve(models.load('mccall').compile()))",
    },
    "aiyagari": {
        "equations": "Household as consumption-savings with wage $w(r)$; firm $r=\\alpha(K/L)^{\\alpha-1}-\\delta$.",
        "method": "EGM + Young distribution + Brent on the capital market.",
        "benchmark": "$r^*<1/\\beta-1$ strictly; $K/Y=\\alpha/(r^*+\\delta)$.",
        "test": "Market clearing, $r^*$ decreasing in income risk, warm starts save iterations.",
        "example": "eq = aiyagari.equilibrium(sigma=2.0, rho=0.9, sigma_e=0.2)",
    },
    "aiyagari_labour": {
        "equations": "$u=\\frac{c^{1-\\sigma}}{1-\\sigma}-\\psi\\frac{h^{1+1/\\varphi}}{1+1/\\varphi}$, $c+a'=(1+r)a+w(r)zh$, $\\psi h^{1/\\varphi}=w(r)z\\,c^{-\\sigma}$; firms as in `aiyagari`.",
        "method": "EGM with the hours condition solved in closed form + Young distribution + Brent on $K/L$.",
        "benchmark": "The `aiyagari` economy as the Frisch elasticity goes to zero.",
        "test": "First-order conditions and the Euler inequality at the borrowing limit; goods market clears; convergence to fixed hours.",
        "example": "eq = aiyagari_labour.equilibrium(frisch=0.5); eq.aggregates['hours']",
    },
    "public_debt": {
        "equations": "$u=\\frac{(c^{\\eta}(1-h)^{1-\\eta})^{1-\\sigma}}{1-\\sigma}$, $c+(1+g)a'=(1+(1-\\tau)r)a+(1-\\tau)wzh+\\chi$; $\\gamma+\\chi+(r-g)b=\\tau(1-\\delta k+rb)$; $\\int a=k+b$.",
        "method": "EGM with hours, then a search for the interest rate and labour supply that clear both markets.",
        "benchmark": "Aiyagari and McGrattan (1998), benchmark and robustness cases.",
        "test": "Interest rate, tax rate, hours and welfare against the paper; goods market and government budget.",
        "example": "us, none = public_debt.equilibrium(), public_debt.equilibrium(debt=0.0); public_debt.welfare_gain(us, none)",
    },
    "capital_tax": {
        "equations": "$c+a'=(1+(1-\\tau_k)r)a+(1-\\tau_n)wz$; $B_{t+1}=(1+(1-\\tau_k)r_t)B_t+G-\\tau_kr_tK_t-\\tau_nw_t$; $\\int a=K+B$.",
        "method": "EGM steady states; capital path by accelerated damped iteration, labour tax by secant steps on public debt.",
        "benchmark": "Domeij and Heathcote (2004), Tables 3 to 5, benchmark economy.",
        "test": "Both steady states, welfare gains and support for abolishing the capital tax against the paper; goods market and government budget along the path.",
        "example": "x = capital_tax.reform(capital_tax.equilibrium(), 0.0); x.average_gain, x.in_favour",
    },
    "entrepreneurs": {
        "equations": "Owners produce $y=z^{1-\\eta}(k^\\alpha l^{1-\\alpha})^\\eta$ with $k\\le\\lambda a$; $u=\\ln c-h^{1+\\gamma}/(1+\\gamma)$; $(1+\\tau_s)c+a'=a+i-T(i)$, $i=ra+\\pi+Weh$. Corporations have no borrowing limit; entry pays $F\\nu^\\zeta$. $\\int a=K+B+Q$.",
        "method": "Endogenous grid with a bracketed Newton step per state (hours and a tax on all income together); steady states by Broyden; transitions by the sequence-space Jacobian of the final steady state with Broyden updates.",
        "benchmark": "Boar and Midrigan (2023), Tables 1 and 2 and Figure 1.",
        "test": "Budgets, first-order conditions and the goods market; replacing a flat tax by itself changes nothing; inequality against the paper; ranking of the two taxes.",
        "example": "x = entrepreneurs.reform(entrepreneurs.equilibrium(), tax_labour=0.532, tax_capital=0.656); x.average_gain",
    },
    "life_cycle": {
        "equations": "$c+a'=R(a)+y_h(e,\\varepsilon)$ from age 24 to 100; $V_h=\\max u(c)+\\beta s_hE V_{h+1}(a')+(1-s_h)\\,\\omega\\,u(b(a')+\\kappa)$. A child inherits $b(a')$ after tax; log earnings are a random walk plus a blip, both mixtures of two normals.",
        "method": "Endogenous grid by age; exact bin-to-bin earnings chances; histogram by type and age; the steady state across generations directly from its linear map; the past of any wealth group by running the chances backwards.",
        "benchmark": "Hubmer, Halvorsen, Salgado and Ozkan (2026), Table II, panel A and the top-group split of panel B, columns Basic and Superstar.",
        "test": "Closed form with bequests, brute force, infinite-horizon limit; people, bequests and budgets add up; wealth, top shares and the reasons for the top gap against the paper; endless fortunes refused.",
        "example": "from dynecon.models.life_cycle import CALIBRATIONS\nx = life_cycle.population(**CALIBRATIONS['superstar']); x.moments()",
    },
    "household_types": {
        "equations": "Household as consumption-savings with log utility; $\\ln z$ is an AR(1) plus an i.i.d. shock, each arriving with a fixed probability; a share $1-s$ dies each quarter and is replaced by newborns with $a=0$. Types differ in $\\beta$ or $r$.",
        "method": "EGM per type + histogram with death; Brent on the discount factor for a wealth target, or on the interest rate for market clearing.",
        "benchmark": "Kaplan and Violante (2022), one-asset wealth distributions and MPCs.",
        "test": "Paper's calibrated $\\beta$, median wealth and wealth shares for the baseline and for types that differ in patience or returns; income moments; wealth accounting.",
        "example": "pop = household_types.solve_population([{'beta': 0.985}, {'beta': 0.995}])",
    },
    "huggett": {
        "equations": "Bonds in zero net supply; borrowing limit $-\\phi$.",
        "method": "EGM + Young distribution + Brent on the bond market.",
        "benchmark": "$r^*<1/\\beta-1$; a tighter limit lowers $r^*$.",
        "test": "Bond market clears; wealth Gini exceeds income Gini.",
        "example": "eq = huggett.equilibrium(phi=2.0)",
    },
    "olg2": {
        "equations": "$(1+n)k'=\\frac{\\beta}{1+\\beta}(1-\\alpha)k^\\alpha$.",
        "method": "Exact law of motion; perturbation for the slope; Euler root-finding as a check.",
        "benchmark": "$k^*=[\\beta(1-\\alpha)/((1+\\beta)(1+n))]^{1/(1-\\alpha)}$, globally stable.",
        "test": "Steady state three ways to 1e-10; convergence from three starting points.",
        "example": "sol = ek.solve(models.load('olg2').compile())",
    },
    "nk3": {
        "equations": "$\\pi=\\beta E\\pi'+\\kappa x$; $x=Ex'-(i-E\\pi')/\\sigma$; $i=\\phi_\\pi\\pi+\\phi_xx+v$.",
        "method": "Perturbation (Klein).",
        "benchmark": "With $\\phi_x=0$: $x=bv$, $b=-1/(\\sigma(1-\\rho)+\\kappa(\\phi_\\pi-\\rho)/(1-\\beta\\rho))$, $\\pi=\\kappa b v/(1-\\beta\\rho)$; "
        "determinate iff $\\kappa(\\phi_\\pi-1)+(1-\\beta)\\phi_x>0$.",
        "test": "Closed-form coefficients; determinacy grid; Bullard-Mitra case.",
        "example": "sol = ek.solve(models.load('nk3').compile())",
    },
    "lucas_tree": {
        "equations": "$p(y)u'(y)=\\beta E[u'(y')(p(y')+y')]$.",
        "method": "Fixed point of the price functional.",
        "benchmark": "Log utility: $p(y)/y=\\beta/(1-\\beta)$ for any dividend process.",
        "test": "Constant price-dividend ratio; sign of its slope for $\\sigma\\gtrless1$; risk-free rate two ways.",
        "example": "sol = ek.solve(models.load('lucas_tree', sigma=3.0).compile())",
    },
}


def main() -> int:
    out_dir = ROOT / "docs" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    # these have their own solver and result, so they are not in the registry of builders
    names = sorted([*models.available(), "entrepreneurs", "life_cycle"])
    for name in names:
        mod = importlib.import_module(f"dynecon.models.{name}")
        meta = META[name]
        rows = "\n".join(
            f"| `{k}` | {p.value:g} | {p.bounds} | {p.description} |" for k, p in mod.PARAMS.items()
        )
        defaults = getattr(mod, "DEFAULTS", {})
        opts = ", ".join(f"`{k}={v!r}`" for k, v in defaults.items()) or "none"
        text = f"""# {name}

{(mod.__doc__ or "").strip().split(chr(10) + chr(10))[0]}

**Economics.** {(mod.__doc__ or "").split("Economics note:")[-1].strip()}

**Equations.** {meta["equations"]}

## Calibration

Source: {mod.CALIBRATION_SOURCE}

| parameter | default | bounds | description |
|---|---:|---|---|
{rows}

Structural options (not parameters): {opts}.

## Solution method

{meta["method"]}

## Usage

```python
import dynecon as ek
from dynecon import models
{("from dynecon.models import " + name) if name in ("aiyagari", "aiyagari_labour", "public_debt", "capital_tax", "entrepreneurs", "household_types", "huggett", "life_cycle", "mccall") else ""}
{meta["example"]}
```

## Benchmark and test

**Benchmark:** {meta["benchmark"]}

**What the test checks:** {meta["test"]} (see `tests/models/` and `tests/solvers/perturbation/`).
"""
        (out_dir / f"{name}.md").write_text(text, encoding="utf-8")
    index = "# Built-in models\n\n```{toctree}\n:maxdepth: 1\n\n" + "\n".join(names) + "\n```\n"
    (out_dir / "index.md").write_text(index, encoding="utf-8")
    print(f"wrote {len(names)} model pages to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
