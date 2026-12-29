# binstats

binstats computes statistics from histograms. A histogram here is a plain table: one row
per filled bin, with the bin's edges, its group and its count.

**Why work with bins?** Records are often too many to hold in memory, or too sensitive to
pass on. A histogram is small, can be shared, and still answers most questions about a
distribution. You read the records once, and ask everything else of the histogram:

- medians, quantiles, means, spread and inequality, per group and period;
- how a distribution differs from another period or group, and which groups explain it;
- charts of a distribution over time;
- an interactive viewer in the browser.

It takes pandas, Polars and PySpark frames, and gives each result back in the same
library.

```python
import numpy as np
import pandas as pd

import binstats

rng = np.random.default_rng(0)
trains = pd.DataFrame(
    {"line": ["red", "blue"] * 25_000, "delay": rng.gumbel(3, 5, 50_000)}
)
edges = [-np.inf, *range(-10, 51), np.inf]  # minutes
h = binstats.histogram(trains, {"line": None, "delay": edges})

binstats.quantile(h, "delay", [0.5, 0.9], by="line")
```

![A fan chart of the viewer](images/views/chart-fan.webp)

## Install

```bash
pip install binstats               # statistics on pandas and Polars
pip install "binstats[charts]"     # and the charts with matplotlib
pip install "binstats[plotly]"     # and the charts with matplotlib and plotly
pip install "binstats[viz]"        # and the viewer
pip install "binstats[spark]"      # and PySpark 3.5.4
```

binstats needs Python 3.11 or later; the extra `spark` needs Python 3.13 or earlier. It
is an alpha release: names can still change. The [changelog](reference/changelog.md)
lists what did.

## Where to go

| You want to | Read |
|---|---|
| Try it | [A first histogram](start/histogram.md), then [a first viewer page](start/viewer.md) |
| Understand the table and the options | [The histogram](concepts/histogram.md), [open bins and spread](concepts/bins.md), [comparing with a reference](concepts/comparing.md) |
| Solve one task | [Which function?](howto/which_function.md) and the [how-to examples](generated/gallery/index.md) |
| Build an app | [Describe a page](viewer/describe.md), [all views](viewer/views.md) |
| Look up a name | [binstats](reference/binstats.md), [binstats.charts](reference/charts.md), [binstats.viz](reference/viz.md) |
