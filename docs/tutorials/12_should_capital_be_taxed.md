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

# Should capital be taxed?

A tax on capital discourages saving, and with less capital, wages are lower. In a textbook model with one
representative household the best long-run tax on capital is zero. What happens when wealth is unequal?

We follow Domeij and Heathcote (2004, *International Economic Review*). The economy is calibrated to the
United States: capital income is taxed at 39.7 per cent and labour income at 26.9 per cent, and the richest
10 per cent own 60 per cent of wealth.

```{code-cell} ipython3
from dynecon.models import capital_tax

today = capital_tax.equilibrium()
{k: round(today.aggregates[k], 3) for k in ("capital", "output", "wage", "after_tax_r")}
```

## Abolishing the capital tax

The government keeps its spending unchanged, so labour must be taxed more. `reform` finds the new constant
labour tax and follows the economy to its new steady state:

```{code-cell} ipython3
abolished = capital_tax.reform(today, 0.0)
print(f"labour tax: {today.params['tax_labour']:.1%} -> {abolished.tax_labour:.1%}")
print(f"capital in the long run: {abolished.final.aggregates['capital'] / today.aggregates['capital'] - 1:+.0%}")
```

In the long run there is much more capital, and more consumption. So is everyone better off?

```{code-cell} ipython3
print(f"average welfare: {abolished.average_gain:+.1%} of consumption")
print(f"in favour of the reform: {abolished.in_favour:.0%} of households")
```

No: most households lose. Two forces are at work, and `TaxReform` separates them:

```{code-cell} ipython3
print(f"more consumption in total: {abolished.aggregate_gain:+.1%}")
print(f"who gets it:               {abolished.distributional_gain:+.1%}")
```

## Why the path matters

Total consumption falls first, because the extra capital has to be saved:

```{code-cell} ipython3
change = abolished.consumption / today.aggregates["consumption"] - 1
{f"year {t}": f"{change[t]:+.1%}" for t in (0, 5, 10, 20, 50, 100)}
```

Labour taxes, however, rise on the first day. Households without wealth live from their wages, so they pay
at once and gain only decades later. Welfare changes for a household with typical productivity:

```{code-cell} ipython3
import numpy as np

wealth, mean = today.grids["assets"], today.aggregates["capital"] + today.aggregates["debt"]
{
    f"{x:g} times average wealth": f"{np.interp(x * mean, wealth, abolished.gains[:, 1]):+.1%}"
    for x in (0, 0.5, 1, 2, 5)
}
```

Comparing only the two steady states would miss this and recommend the reform.

## Try it yourself

- Pay for the reform with a consumption tax: `instrument="tax_consumption"`. The rich then pay part of it, and
  the average loss shrinks to 0.4 per cent.
- Let households choose their hours: `capital_tax.equilibrium(frisch=0.3)`. A higher labour tax now also
  discourages work, and the loss grows.
- Public debt is another way to redistribute between households: see `dynecon.models.public_debt`.

```{code-cell} ipython3
assert abs(abolished.average_gain + 0.0142) < 5e-4  # Domeij and Heathcote, Table 4
assert abs(abolished.in_favour - 0.271) < 0.01
```
