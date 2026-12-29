[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

# binstats

Statistics and interactive views of binned distributions. Two packages:

- **`binstats`**: a histogram is a plain long table, one row per filled cell of its
  axes (`<x>_lo` / `<x>_hi` interval axes, time and category axes) with additive
  measures (`count`, `sum_<x>`, ...). The package builds histograms, reshapes them
  (`project`, `rebin`, `filter`, `concat`) and computes statistics (quantiles, means,
  shares, Gini, Theil, L-moments, ...), comparisons along an axis (`distance`,
  `divergence`, `pair`) and exact decompositions (`decompose_mean`,
  `decompose_quantile`, Shapley splits, ...) on pandas, Polars (eager or lazy) and
  PySpark frames; every result comes back in the input's library. The design:
  [docs/histogram.md](docs/histogram.md).
- **`binstats.viz`**: a Dash app of views of any binstats histogram. Describe each page
  (`Page`: the histogram, facets, presets, a `Distribution` or `Contributions`, optionally
  a map) and call `build(pages, title)`. The design:
  [docs/viz_composition.md](docs/viz_composition.md). A page is also a
  backend of a dash-cockpit (`binstats.viz.backend.backend(page)`, plain mappings):
  [devdocs/cockpit_fit.md](devdocs/cockpit_fit.md).

## Installation

```bash
pip install binstats               # numpy, pandas, polars, narwhals
pip install "binstats[viz]"        # + dash, plotly, matplotlib, pyarrow: binstats.viz
pip install "binstats[spark]"      # + pyspark 3.5.4
pip install "binstats[charts]"     # + matplotlib: binstats.charts, binstats.prep_*_plot
```

For development (Python 3.13, all extras and the dev tools):

```bash
uv sync --all-extras --group dev
uv run pytest
uv run ruff check .
```

Spark tests need Java and are skipped without it; run them with
`PYSPARK_PYTHON=.venv/bin/python`.

## Quick start: binstats

```python
import numpy as np
import pandas as pd

import binstats

rng = np.random.default_rng(0)
panel = pd.DataFrame(
    {
        "date": rng.choice(pd.date_range("2024-01-01", periods=12, freq="MS"), 50_000),
        "group": rng.choice(["a", "b"], 50_000),
    }
)
panel["growth"] = rng.normal(0.015, 0.02, len(panel))
edges = [-np.inf, *np.round(np.arange(-0.05, 0.1001, 0.0025), 4), np.inf]

h = binstats.histogram(
    panel, {"date": None, "group": None, "growth": edges}, ["count", "sum_growth"]
)
binstats.quantile(h, "growth", 0.5, by=["date", "group"])  # medians per month and group
binstats.average(h, "growth", by="group")  # exact means from the sums
binstats.decompose_quantile(
    h, "growth", along="date", ref=pd.Timestamp("2024-01-01"), group="group"
)
```

More in `examples/binstats/` (mkdocs-gallery format; run by `tests/binstats/test_examples.py`).

## Quick start: binstats.viz

```python
from binstats.viz import Distribution, Facet, Page, build, statistics

page = Page(
    name="growth",
    path="/",
    title="Growth",
    load=lambda: h,
    unit="units",
    facets={"group": Facet("Group", labels={"a": "A", "b": "B"})},
    content=Distribution(
        axis="growth",
        axis_label="growth",
        bins=tuple(edges),
        bin_width="0.25 pp",
        display_range=(-0.05, 0.10),
        statistics={"mean": statistics.average("growth")},
    ),
)
build([page], title="Growth").run(debug=True)
```

A demo with four synthetic pages (a map, flows, contributions, a cross-section):

```bash
uv run python examples/viz_demo/app.py            # http://127.0.0.1:8050
uv run python examples/viz_demo/cockpit.py        # two pages in a dash-cockpit (test group)
```

Importing `binstats` or `binstats.viz` does not import Dash; `binstats.viz.build` does.
The distribution views of `binstats.viz` (fan, shares, heatmap, ridges) compute their
tables with `binstats.prep_*_plot`, so they need the `plot` extra.

## License

MIT
