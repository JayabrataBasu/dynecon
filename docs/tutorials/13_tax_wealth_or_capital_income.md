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

# Tax wealth or capital income?

Two people each own a million. One keeps it in the bank and earns 3 per cent; the other runs a business that
earns 20 per cent. A tax on *capital income* falls mostly on the second. A tax on *wealth* falls on both alike, so
the productive owner keeps more, and can grow. Does that make the wealth tax better?

We follow Boar and Midrigan (2023, *AER: Insights*). About one household in eight can run a business. Owners borrow
only against their wealth, so productive owners with little of it stay too small.

```{code-cell} ipython3
from dynecon.models import entrepreneurs

today = entrepreneurs.equilibrium(n_a=80, n_labour=5, n_business=5)
{k: round(v, 2) for k, v in today.moments().items()}
```

This tutorial uses a coarse grid to run quickly; leave the options out for the calibrated economy.

## Two reforms

Both replace today's income tax by flat taxes, at the rates the paper finds best for each kind of tax. All
extra revenue is paid out as an equal transfer to every household:

```{code-cell} ipython3
income_tax = entrepreneurs.reform(today, tax_labour=0.532, tax_capital=0.656, n_periods=300)
wealth_tax = entrepreneurs.reform(today, tax_labour=0.556, tax_capital=0.0, tax_wealth=0.043)
for name, x in (("capital income", income_tax), ("wealth", wealth_tax)):
    print(f"tax on {name}: average welfare {x.average_gain:+.1%}, output in the long run "
          f"{x.final.output - 1:+.0%}")
```

The wealth tax costs less output, as its supporters say. Yet the tax on capital income is better on average.

## Who gains?

```{code-cell} ipython3
for name, x in (("capital income", income_tax), ("wealth", wealth_tax)):
    poor, middle, rich = x.gain_by_third
    print(f"tax on {name}: poorest third {poor:+.0%}, middle {middle:+.0%}, best-off {rich:+.0%}; "
          f"workers {x.worker_gain:+.0%}, owners {x.owner_gain:+.0%}")
```

Both reforms mainly redistribute. Under the wealth tax productive owners are no longer taxed on what they earn, and
in the long run they hold far more of all wealth:

```{code-cell} ipython3
{
    name: round(x.moments()["owner_wealth_share"], 2)
    for name, x in (("today", today), ("capital income", income_tax.final), ("wealth", wealth_tax.final))
}
```

So the answer depends on how much society cares about equality, not only on efficiency. These numbers weigh every
household equally.

## How far to trust this

With the calibrated economy (no options) the library finds average gains of 11.1 and 7.2 per cent; the paper reports
9.5 and 5.6. The difference between the two taxes is the same, 3.9 points. We do not know why both levels are higher.

```{code-cell} ipython3
assert income_tax.average_gain > wealth_tax.average_gain > 0
assert income_tax.owner_gain < wealth_tax.owner_gain
assert max(income_tax.goods_gap, wealth_tax.goods_gap) < 0.01
```
