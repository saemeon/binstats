# binstats.charts

Four charts show how a distribution changes over time: a fan, stacked shares, a heatmap
and ridges. Each exists twice, with the same data and the same meaning:

| Chart | matplotlib | plotly | Table from a histogram |
|---|---|---|---|
| Fan | `plot_fan` | `plotly_fan` | `binstats.prep_fan_plot` |
| Shares | `plot_shares` | `plotly_shares` | `binstats.prep_shares_plot` |
| Heatmap | `plot_heatmap` | `plotly_heatmap` | `binstats.prep_heatmap_plot` |
| Ridges | `plot_ridge` | `plotly_ridge` | `binstats.prep_ridge_plot` |

Make the table once, then draw it with either library:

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

table = binstats.prep_ridge_plot(h, "delay", np.arange(-9, 50, 1.0), freq="Y")
static = charts.plot_ridge(table, percent=False)  # a matplotlib figure
interactive = charts.plotly_ridge(table, percent=False)  # a plotly figure
```

![Ridges over time with plotly](../images/views/chart-ridges_over_time.webp)

The matplotlib charts have more options for the look. For plotly, change the figure they
return, or choose colours and labels when you make the table.

::: binstats.charts
    options:
      show_root_heading: false
      show_root_toc_entry: false
      show_docstring_description: true
