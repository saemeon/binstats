# binstats.charts

Four charts show how a distribution changes over time: a fan, stacked shares, a heatmap
and ridges. Each exists twice, with the same data and the same meaning:

| Chart | matplotlib | plotly |
|---|---|---|
| Fan | `plot_fan` | `plotly_fan` |
| Shares | `plot_shares` | `plotly_shares` |
| Heatmap | `plot_heatmap` | `plotly_heatmap` |
| Ridges | `plot_ridge` | `plotly_ridge` |

Each takes a histogram and the axis to measure:

```python
import numpy as np
import pandas as pd

import binstats
from binstats import charts

rng = np.random.default_rng(1)
trips = pd.DataFrame(
    {
        "date": np.repeat(pd.date_range("2022-01-01", periods=36, freq="MS"), 500),
        "delay": rng.gumbel(4, 4, 18_000),
    }
)
edges = [-np.inf, *range(-10, 51, 2), np.inf]
h = binstats.histogram(trips, {"date": None, "delay": edges})

grid = np.arange(-9, 50, 1.0)
static = charts.plot_ridge(h, "delay", grid, freq="Y")  # a matplotlib figure
interactive = charts.plotly_ridge(h, "delay", grid, freq="Y")  # a plotly figure
```

![Ridges over time with plotly](../images/views/chart-ridges_over_time.webp)

Both are drawn by [mplchartkit](https://pypi.org/project/mplchartkit/). The matplotlib
charts have more options for the look; for plotly, change the figure they return.

## Numbers of your own

Without an axis, a chart draws the numbers you give it: per period, the positions and the
values. They may come from any source, e.g. `np.quantile` of a sample:

```python
levels = [0.1, 0.25, 0.5, 0.75, 0.9]
numbers = {
    month: (levels, np.quantile(delays, levels))
    for month, delays in trips.groupby("date")["delay"]
}
figure = charts.plot_fan(numbers)
```

## A house style

Your organisation may have chart functions of its own. `drawn_with` makes one take a
histogram: binstats computes the numbers, your function draws them. It gets the numbers in
the form above, with a pair `(period, group)` as the key, and every option that is not
about the numbers.

```python
import matplotlib.pyplot as plt


def house_fan(numbers, *, title):
    figure, ax = plt.subplots()
    for (month, _), (_, values) in numbers.items():
        ax.vlines(month, values.min(), values.max(), color="grey")
    ax.set_title(title)
    return figure


plot_fan = charts.drawn_with("fan", house_fan)
figure = plot_fan(h, "delay", quantiles="deciles", title="Delay in minutes")
```

## Functions

::: binstats.charts
    options:
      show_root_heading: false
      show_root_toc_entry: false
      show_docstring_description: true
