"""The life-cycle population against its own accounting and Table II of Hubmer et al. (2026)."""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from dynecon.core.errors import ConvergenceError, ValidationError
from dynecon.models import life_cycle
from dynecon.models.life_cycle import CALIBRATIONS, population, wealth_gap

CUTS = (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999)


@pytest.fixture(scope="module")
def small():
    return population(**CALIBRATIONS["superstar"], n_a=80, earnings_cuts=CUTS)


def _pension_of_the_paper(relative):
    """Their program does not stop at the right income group: below the top one it always
    extrapolates from the last two groups. Table II was computed with this."""
    at, rate = life_cycle._PENSION_AT, life_cycle._PENSION
    line = rate[8] + (relative - at[8]) / (at[9] - at[8]) * (rate[9] - rate[8])
    beyond = (at[9] * rate[9] + (relative - at[9]) * life_cycle._PENSION_TOP) / relative
    return np.where(relative > at[9], beyond, np.where(relative <= at[0], rate[0], line))


# wealth / income, top 0.1% wealth and income shares, then inheritance, labour, returns, saving (%)
TABLE_II = {
    "basic": (6.4, 0.8, 0.8, 33.3, 50.1, -0.1, 16.7),
    "superstar": (6.4, 9.3, 6.6, 6.6, 57.1, -0.2, 36.5),
}


@pytest.mark.parametrize("theory", list(TABLE_II))
def test_table_ii(monkeypatch, theory):
    monkeypatch.setattr(life_cycle, "_pension", _pension_of_the_paper)
    paper = TABLE_II[theory]
    e = population(**CALIBRATIONS[theory])
    m = e.moments()
    assert m["wealth_to_income"] == pytest.approx(paper[0], abs=0.1)
    assert 100 * m["top_wealth_share"] == pytest.approx(paper[1], abs=0.6)
    assert 100 * m["top_income_share"] == pytest.approx(paper[2], abs=0.6)
    why = wealth_gap(e.history(), e.history(between=(0.25, 0.75)))
    # their figures come from one simulated chain of 90,000 people, 7 of them picked per year of age
    noise = 9.0 if theory == "basic" else 2.0
    assert 100 * np.array(list(why.values())) == pytest.approx(paper[3:], abs=noise)


def test_accounts_add_up(small):
    alive = np.cumprod(np.r_[1.0, small.lives[0].problem.survival[:-1]])
    people = [sum(small.mass[t][h].sum() for t in range(5)) for h in range(77)]
    np.testing.assert_allclose(people, alive, atol=1e-12)
    m = small.moments()
    assert m["bequests_left"] == pytest.approx(m["bequests_received"] + m["bequest_tax"], abs=1e-8)
    # everything received is consumed, or is wealth a year later or a bequest
    a, spare = small.assets, 0.0
    for life, mass in zip(small.lives, small.mass, strict=True):
        p = life.problem
        for h, x in enumerate(mass):
            each = x[:, :, None] * p.shock_weights[h]
            spare += (each * (p.income[h][None] - life.consumption[h])).sum()
            spare += x.sum(1) @ (p.resources - a)
    left_over = small.bequests.sum(0) @ a - small.newborns.sum(0) @ a
    assert spare == pytest.approx(left_over, abs=1e-8 * len(people))


def test_history_ends_where_the_ranking_says(small):
    whole = small.history(between=(0.0, 1.0))
    T = 51 - 24
    at_51 = sum(small.mass[t][T].sum(1) for t in range(5))
    assert whole.wealth[-1] == pytest.approx(at_51 @ small.assets / at_51.sum(), rel=1e-10)
    top = small.history()
    assert top.wealth[-1] * 0.001 / whole.wealth[-1] == pytest.approx(
        small.top_share(ages=(51, 51)), rel=1e-10
    )
    quarters = [small.history(started_between=(q / 4, (q + 1) / 4)) for q in range(4)]
    np.testing.assert_allclose(np.mean([q.wealth[0] for q in quarters]), top.wealth[0], rtol=1e-8)
    assert quarters[0].wealth[0] < quarters[3].wealth[0]


def test_history_matches_following_people(small):
    """Going backwards through the chances agrees with simulating the same people."""
    rng, n, T = np.random.default_rng(0), 200_000, 6
    a, p, t = small.assets, small.lives[4].problem, 4
    start = small.mass[t][0].ravel() / small.mass[t][0].sum()
    i, e = np.unravel_index(rng.choice(start.size, n, p=start), small.mass[t][0].shape)
    path = [a[i]]
    for h in range(T):
        k = rng.choice(p.shock_weights[h].size, n, p=p.shock_weights[h])
        want = small.lives[t].savings[h][i, e, k]
        j = np.clip(np.searchsorted(a, want, side="right") - 1, 0, a.size - 2)
        i = j + (rng.random(n) < (want - a[j]) / (a[j + 1] - a[j]))
        e = (p.transitions[h].cumsum(1)[e] < rng.random(n)[:, None]).sum(1).clip(max=8 + 1)
        path.append(a[i])
    alone = replace(small, lives=[small.lives[t]], mass=[small.mass[t]])
    h = alone.history(age=24 + T, between=(0.9, 1.0))
    order = np.argsort(path[-1] + 1e-9 * rng.random(n))[int(0.9 * n) :]
    np.testing.assert_allclose([x[order].mean() for x in path], h.wealth, rtol=0.03)


def test_wealth_gap_adds_up(small):
    top, middle = small.history(), small.history(between=(0.25, 0.75))
    why = wealth_gap(top, middle)
    assert sum(why.values()) == pytest.approx(1.0, abs=1e-10)
    middle = replace(middle, returns=np.zeros_like(middle.returns))
    heir = replace(middle, wealth=middle.wealth + 5.0)
    why = wealth_gap(heir, middle)
    assert why["inheritance"] == pytest.approx(1.0, abs=1e-10)
    assert why["labour_income"] == pytest.approx(0.0, abs=1e-10)
    with pytest.raises(ValidationError, match="no gap"):
        wealth_gap(middle, middle)


def test_wealth_gap_by_hand():
    """Two years, two reasons: every order written out."""
    ages = np.array([24, 25])

    def person(start, y, s):
        end = start + y * s
        return life_cycle.WealthHistory(
            ages, np.array([start, end]), np.array([y]), np.zeros(1), np.array([s])
        )

    why = wealth_gap(person(0.0, 4.0, 0.5), person(0.0, 1.0, 0.1))
    gap = 4.0 * 0.5 - 1.0 * 0.1
    parts = {"y": 0.0, "s": 0.0}
    for order in permutations("ys"):
        now = {"y": 4.0, "s": 0.5}
        for name in order:
            before = now["y"] * now["s"]
            now[name] = {"y": 1.0, "s": 0.1}[name]
            parts[name] += (before - now["y"] * now["s"]) / 2
    assert why["labour_income"] == pytest.approx(parts["y"] / gap, abs=1e-12)
    assert why["saving_rate"] == pytest.approx(parts["s"] / gap, abs=1e-12)


@pytest.mark.parametrize("n_a", [80, 200])
def test_endless_fortunes_are_refused(n_a):
    """The paper's warm-glow parameters: the largest fortunes grow from generation to generation."""
    with pytest.raises(ConvergenceError, match="no steady state"):
        population(
            beta=0.95965219, bequest_weight=40.84671441, bequest_shift=84.6796,
            n_a=n_a, earnings_cuts=CUTS,
        )  # fmt: skip


def test_warm_glow_and_patience_make_heirs():
    """Both theories fill the top with heirs; superstars are self-made."""
    for theory in ("stochastic_beta", "warm_glow"):
        kw = {"n_beta": 5} if theory == "stochastic_beta" else {}
        e = population(**CALIBRATIONS[theory], n_a=80, earnings_cuts=CUTS, **kw)
        why = wealth_gap(e.history(), e.history(between=(0.25, 0.75)))
        assert why["inheritance"] > 0.5
        assert e.moments()["top_wealth_share"] > 0.05


@pytest.mark.parametrize(
    "bad",
    [{"beta": 2.0}, {"n_a": 3}, {"earnings_cuts": (0.5, 0.2)}, {"star_share": 0.05}, {"wage": 1.0}],
)
def test_bad_options_are_refused(bad):
    with pytest.raises(ValidationError):
        population(**bad)
