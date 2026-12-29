# A first histogram

This page builds a histogram of train delays and asks it four questions.

The records: one row per train, with its month, line, distance in km and delay in
minutes. A negative delay is an early train.

```python
import numpy as np
import pandas as pd

import binstats

rng = np.random.default_rng(0)
n = 60_000
trains = pd.DataFrame(
    {
        "date": rng.choice(pd.date_range("2024-01-01", periods=24, freq="MS"), n),
        "line": rng.choice(["red", "blue"], n, p=[0.6, 0.4]),
        "distance": rng.gamma(2, 40, n),
    }
)
late = 2 * (trains["line"] == "blue") + 1.5 * (trains["date"] >= "2025-01-01")
trains["delay"] = rng.gumbel(2 + late, 4)
```

## Build it

Name the axes. `None` keeps the values of a column as they are; a list of edges bins it.
Then name the measures: what is added up in each cell.

```python
h = binstats.histogram(
    trains,
    {
        "date": None,
        "line": None,
        "distance": [0, 50, 100, np.inf],
        "delay": [-np.inf, *range(-10, 51), np.inf],
    },
    ["count", "sum_delay"],
)
h.head()
```

`h` is an ordinary pandas frame. Save it, share it, filter it. The records are not needed
any more. [The histogram](../concepts/histogram.md) explains its columns.

## Ask it

`by` names the groups. All other axes are added up.

```python
# the median delay per line
median = binstats.quantile(h, "delay", 0.5, by="line")

# the mean, exact, from the stored sums
mean = binstats.average(h, "delay", by="line")

# the share of trains that are 5 minutes late or more, per month
late = binstats.share_above(h, "delay", 5, by="date")

# how much later each month is than the same month a year before
year = pd.DateOffset(years=1)
shift = binstats.distance(h, "delay", along="date", ref=year)
```

`shift` has a row for each month of 2025. Its column `wasserstein` says how many minutes
a train moved on average.

## Draw it

```python
from binstats import charts

table = binstats.prep_fan_plot(h, "delay", quantiles="deciles")
figure = charts.plot_fan(table, percent=False)
```

This needs the extra `charts`. The [how-to examples](../generated/gallery/index.md) show the
other charts, and how to explain a change. To explore the histogram in the browser, go
on to [a first viewer page](viewer.md).
