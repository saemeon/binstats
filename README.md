[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

# binstats

Statistics and charts from histograms, for pandas, Polars and PySpark.

A histogram here is a plain table: one row per filled bin, with the bin's edges, its group
and its count. Records are often too many to hold in memory, or too sensitive to pass on;
a histogram is small and still answers most questions about a distribution.

- **`binstats`** builds histograms and computes from them: quantiles, means, spread and
  inequality per group; how a distribution differs from another period or group; which
  groups explain a change. Each result comes back in the library of the input.
- **`binstats.charts`** draws a distribution over time as a fan, shares, a heatmap or
  ridges, with matplotlib or plotly.
- **`binstats.viz`** is an interactive viewer in the browser: describe a page, and it
  chooses the controls and the views.

**Documentation: https://saemeon.github.io/binstats/**

## Installation

```bash
pip install binstats               # statistics on pandas and Polars
pip install "binstats[charts]"     # and the charts with matplotlib
pip install "binstats[plotly]"     # and the charts with matplotlib and plotly
pip install "binstats[viz]"        # and the viewer
pip install "binstats[spark]"      # and PySpark 3.5.4 (Python 3.13 or earlier)
```

binstats needs Python 3.11 or later. It is an alpha release: names can still change.

## Example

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
edges = [-np.inf, *range(-10, 51), np.inf]  # minutes
h = binstats.histogram(
    trains, {"date": None, "line": None, "delay": edges}, ["count", "sum_delay"]
)

# medians per month and line
binstats.quantile(h, "delay", 0.5, by=["date", "line"])

# which line explains the change of the median since a year before
year = pd.DateOffset(years=1)
binstats.decompose_quantile(h, "delay", along="date", ref=year, group="line")
```

The same histogram in the viewer:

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
app = build([page], title="Train delays")  # app.run() starts it
```

## Development

```bash
uv sync
uv run pytest
uv run prek run --all-files
```

The Spark tests need Java 17. The viewer's demo: `uv run python examples/viz_demo/app.py`.

## License

MIT
