# binstats

binstats works with binned distributions. A histogram is a plain table: one row per
filled cell of its axes, with additive measures such as a count or a sum. From this
table you compute statistics, comparisons and charts, without going back to the records.

It has three parts:

| Part | What it does | Start here |
|---|---|---|
| `binstats` | Builds histograms from pandas, Polars or PySpark frames. Computes quantiles, means, inequality measures, comparisons and decompositions. | [Example](generated/gallery/1_binstats/plot_1_histogram_and_statistics.md), [functions](reference/binstats.md) |
| `binstats.charts` | Draws a distribution over time as a fan, shares, heatmap or ridges: `plot_fan` and the others with matplotlib, `plotly_fan` and the others with plotly. | [Example](generated/gallery/1_binstats/plot_1_charts_from_a_histogram.md), [functions](reference/charts.md) |
| `binstats.viz` | An interactive viewer in the browser, for any binstats histogram. | [Build a viewer](viewer.md), [all views](views.md) |

![A fan chart in the viewer](images/views/chart-fan.webp)

## Install

```bash
pip install binstats               # statistics on pandas and Polars
pip install "binstats[viz]"        # and the viewer
pip install "binstats[charts]"     # and the charts with matplotlib
pip install "binstats[plotly]"     # and the charts with plotly too
pip install "binstats[spark]"      # and PySpark 3.5.4
```

binstats needs Python 3.11 or later. It is an alpha release: names can still change.

## First steps

Build a histogram of train delays in minutes, then ask it questions:

```python
import numpy as np
import pandas as pd

import binstats

rng = np.random.default_rng(0)
trains = pd.DataFrame(
    {
        "date": rng.choice(pd.date_range("2024-01-01", periods=24, freq="MS"), 50_000),
        "line": rng.choice(["red", "blue"], 50_000),
        "delay": rng.gumbel(3, 5, 50_000),
    }
)
edges = [-np.inf, *range(-10, 51, 2), np.inf]
h = binstats.histogram(
    trains, {"date": None, "line": None, "delay": edges}, ["count", "sum_delay"]
)

medians = binstats.quantile(h, "delay", 0.5, by=["date", "line"])
means = binstats.average(h, "delay", by="line")
```

`{"date": None, "delay": edges}` names the axes: `None` keeps the values as they are,
a list of edges bins them.

Then open the same histogram in the viewer:

```python
from binstats.viz import Distribution, Facet, Page, build

page = Page(
    name="delays",
    path="/",
    title="Train delays",
    load=lambda: h,
    unit="trains",
    facets={"line": Facet("Line", labels={"red": "Red line", "blue": "Blue line"})},
    content=Distribution(axis="delay", axis_label="delay in minutes", format=".1f"),
)
app = build([page], title="Train delays")
```

Start it with `app.run()` and open http://127.0.0.1:8050. [Build a viewer](viewer.md)
explains every setting.

## Design notes

These pages explain why binstats is built as it is. You do not need them to use it:
[the histogram](histogram.md), [the API](histogram_api.md),
[how the viewer composes series](viz_composition.md).
