# A first viewer page

`binstats.viz` turns a histogram into an interactive page. You describe the page: where
the histogram comes from, what can be filtered, what is shown. The viewer chooses the
controls and the views from this description. You write no Dash code.

```bash
pip install "binstats[viz]"
```

The histogram: train delays in minutes, per month, region of departure, region of arrival
and distance.

```python
import numpy as np
import pandas as pd

import binstats

rng = np.random.default_rng(0)
n = 60_000
trains = pd.DataFrame(
    {
        "date": rng.choice(pd.date_range("2024-01-01", periods=24, freq="MS"), n),
        "origin": rng.choice(["N", "S", "W"], n, p=[0.5, 0.3, 0.2]),
        "distance": rng.gamma(2, 40, n),
        "delay": rng.gumbel(3, 5, n),
    }
)
moved = rng.random(n) < 0.4
trains["destination"] = trains["origin"].where(~moved, rng.choice(["N", "S", "W"], n))
edges = [-np.inf, *range(-10, 51), np.inf]
h = binstats.histogram(
    trains,
    {
        "date": None,
        "origin": None,
        "destination": None,
        "distance": [0, 50, 100, np.inf],
        "delay": edges,
    },
    ["count", "sum_delay", "sum_distance"],
)
```

A page needs a name, a path, a title, a histogram, a unit, facets and a content:

```python
from binstats.viz import Distribution, Facet, Page, build

REGIONS = {"N": "North", "S": "South", "W": "West"}


def load():
    return h


page = Page(
    name="delays",
    path="/",
    title="Train delays",
    load=load,
    unit="trains",
    facets={"destination": Facet("Region of arrival", labels=REGIONS)},
    by=("destination",),
    content=Distribution(axis="delay", axis_label="delay in minutes", format=".1f"),
)
app = build([page], title="My viewer")
```

Run it with `app.run()`, then open http://127.0.0.1:8050. The page has filters, a choice
of statistic, and every view that this histogram supports.

`build` checks each page against its histogram. If something does not fit, such as a
missing axis or a value without a label, it raises `PageError` with a list of all
problems.

[Describe a page](../viewer/describe.md) goes on with this page: more filters, bands, a map.
[All views](../viewer/views.md) shows a picture of each view.
