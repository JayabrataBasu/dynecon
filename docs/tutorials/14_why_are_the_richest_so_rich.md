---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Why are the richest so rich?

The richest one in a thousand hold about 9 per cent of all wealth in Norway. A model in which people work, save,
retire and leave something to their children gives them less than 1 per cent. What is missing? Economists have several
answers, and more than one can match that 9 per cent. They differ in *how* people get to the top.

We follow Hubmer, Halvorsen, Salgado and Ozkan (2026, *Econometrica*).

```{code-cell} ipython3
from dynecon.models.life_cycle import CALIBRATIONS, population, wealth_gap

coarse = dict(n_a=100, earnings_cuts=(0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999), n_beta=5)
theories = {name: population(**CALIBRATIONS[name], **coarse) for name in CALIBRATIONS}
for name, people in theories.items():
    m = people.moments()
    print(f"{name:16s} wealth / income {m['wealth_to_income']:.1f}, "
          f"top 0.1% hold {m['top_wealth_share']:.1%} of wealth, {m['top_income_share']:.1%} of income")
```

This tutorial uses coarse grids to run quickly; leave those options out for real work.

- *basic*: ordinary earnings, and bequests only by accident.
- *superstar*: about one worker in 2,500 earns an enormous salary for a few years.
- *stochastic_beta*: some families are much more patient than others.

## Follow the winners back

Take the richest 0.1 per cent at age 51 and look at them at age 24:

```{code-cell} ipython3
for name, people in theories.items():
    top = people.history(age=51)
    print(f"{name:16s} wealth at 24: {top.wealth[0]:7.1f}   at 51: {top.wealth[-1]:7.1f}"
          "   (in average yearly labour incomes)")
```

Superstars start with little and get rich by themselves. Among patient families the rich were born rich.

## Split the gap

Why do they have more than the middle half? `wealth_gap` gives each reason its share:

```{code-cell} ipython3
why = {}
for name, people in theories.items():
    why[name] = wealth_gap(people.history(), people.history(between=(0.25, 0.75)))
    print(f"{name:16s}", ", ".join(f"{reason} {share:+.0%}" for reason, share in why[name].items()))
```

In the Norwegian data the answer is a mix: 33 per cent inheritance, 3 per cent labour income, 25 per cent returns and
39 per cent saving. None of these theories gives that. All three pay everyone the same return, so returns explain
nothing here. That is the paper's point: matching how much the rich own is not enough to know why.

## How far to trust this

With the default grids the library gives 6.4 to 6.5 years of income as total wealth for *basic* and *superstar*, as in the
paper's Table II, and the same top shares to within about half a point. The split of the gap is close for *superstar* and
rougher for *basic*. For *stochastic_beta* the top share is about 12 per cent, above the paper's 9.3. The paper also
studies a wish to leave wealth behind; with its parameters the largest fortunes grow without end, and `population`
refuses them. The known limits page has the details.

```{code-cell} ipython3
assert theories["superstar"].moments()["top_wealth_share"] > 0.08 > theories["basic"].moments()["top_wealth_share"]
assert why["superstar"]["inheritance"] < 0.2 < 0.5 < why["stochastic_beta"]["inheritance"]
assert all(abs(sum(w.values()) - 1) < 1e-9 for w in why.values())
```
