# Build a viewer

`binstats.viz` turns a histogram into an interactive page. You describe the page:
where the histogram comes from, what can be filtered, what is shown. The viewer
chooses the controls and the views from this description. You write no Dash code.

This guide builds one page step by step, then lists every setting.
[All views](views.md) shows a picture of each view.

```bash
pip install "binstats[viz]"
```

## A first page

The guide uses one synthetic histogram: distances of bike rides in km, per month, start
district, end district and temperature.

```python
import numpy as np
import pandas as pd

import binstats

rng = np.random.default_rng(0)
n = 60_000
rides = pd.DataFrame(
    {
        "date": rng.choice(pd.date_range("2024-01-01", periods=24, freq="MS"), n),
        "start": rng.choice(["N", "S", "W"], n, p=[0.5, 0.3, 0.2]),
        "temperature": rng.normal(12, 8, n),
        "distance": rng.lognormal(1, 0.6, n),
    }
)
moved = rng.random(n) < 0.2
rides["end"] = rides["start"].where(~moved, rng.choice(["N", "S", "W"], n))
edges = [*np.arange(0, 12.1, 0.25), np.inf]
h = binstats.histogram(
    rides,
    {
        "date": None,
        "start": None,
        "end": None,
        "temperature": [-np.inf, 5, 15, np.inf],
        "distance": edges,
    },
    ["count", "sum_distance"],
)
```

A page needs a name, a path, a title, a histogram, a unit, facets and a content:

```python
from binstats.viz import Distribution, Facet, Page, build

DISTRICTS = {"N": "North", "S": "South", "W": "West"}


def load():
    return h


page = Page(
    name="rides",
    path="/",
    title="Bike rides",
    load=load,
    unit="rides",
    facets={"end": Facet("End district", labels=DISTRICTS)},
    by=("end",),
    content=Distribution(axis="distance", axis_label="distance in km", format=".1f"),
)
app = build([page], title="My viewer")
```

Run it with `app.run()`, then open http://127.0.0.1:8050. The page has filters, a
choice of statistic, and every view that this histogram supports.

`build` checks each page against its histogram. If something does not fit, such as a
missing axis or a value without a label, it raises `PageError` with a list of all
problems.

## Filters and groupings

A `Facet` is a filter on one axis. The same facet is offered under "Group by".

A category axis takes `labels`. An interval axis takes `grids`: named sets of bins. A
grid may merge stored bins but must not cut one. With several grids the page offers a
choice.

```python
from binstats.viz import Grid


def grid(edges, names):
    """Return a grid with one name per bin."""
    return Grid(tuple(edges), dict(zip(edges, names)))


facets = {
    "start": Facet("Start district", labels=DISTRICTS, closed=True),
    "end": Facet("End district", labels=DISTRICTS),
    "temperature": Facet(
        "Temperature",
        grids={
            "three classes": grid([-np.inf, 5, 15, np.inf], ["cold", "mild", "warm"]),
            "two classes": grid(
                [-np.inf, 15, np.inf], ["below 15 °C", "15 °C and more"]
            ),
        },
    ),
}
```

A `Preset` is a ready-made selection that applies before the facets. Each option is a
function of the histogram, or `None` for no selection.

```python
import polars as pl

from binstats.viz import Preset

presets = {
    "kind": Preset(
        "Rides",
        options={
            "All rides": None,
            "Into another district": lambda h: h.filter(
                pl.col("start") != pl.col("end")
            ),
        },
        default="All rides",
    )
}
```

The functions receive a Polars frame, whatever library made the histogram.

## Statistics

Every distribution page offers these statistics:

| Key | Statistic |
|---|---|
| `median`, `q10`, `q25`, `q75`, `q90` | Quantiles |
| `quantile` | Quantiles set with a slider, several at a time |
| `mean` | Mean, computed from the bins |
| `trimmed` | Mean without a share of the weight at each end |
| `fenced` | Mean of the values within the boxplot's fences |
| `between` | Mean of the values within a fixed range |
| `huber` | Huber centre: far values count less |
| `core` | Mean of the core, the bump around the mode |
| `core_share` | Share of the weight in the core |
| `mode` | Mode |
| `spread` | Distance between two quantiles |
| `mad` | Median absolute deviation |
| `skewness` | Kelley skewness |
| `total` | Total weight |

Add more under `Distribution.statistics`. The module `statistics` has a function for
each. "Needs" lists the measures the histogram must store.

| Function | Statistic | Needs |
|---|---|---|
| `average("x")` | Exact mean | `sum_x` |
| `std("x")` | Standard deviation | `sum_x`, `sum_x_sq` |
| `theil("x")` | Theil index | `sum_x`, `sum_x_log`, `sum_x_xlog` |
| `gini()` | Gini coefficient of a positive axis | |
| `quantile(0.95)` | One quantile | |
| `quantile_at()` | Quantiles set with a slider | |
| `quantile_ratio(0.9, 0.1)` | Ratio of two quantiles | |
| `spread(0.9, 0.1)` | Distance between two quantiles | |
| `skewness("bowley")` | A quantile-based shape measure | |
| `l_skewness()` | L-skewness | |
| `share("Label", lower, upper)` | Share of the weight in a range | |
| `share_above(at)` | Share of the weight at or above a value | |
| `ratio("Label", "sum_a", "sum_b")` | Ratio of two measures, less one | `sum_a`, `sum_b` |
| `binned_mean()` | Mean, computed from the bins | |
| `trimmed_mean()`, `fenced_mean()`, `mean_between()`, `huber()`, `core()`, `mad()`, `total()` | As in the first table, with your own defaults | |

If the histogram stores `sum_<axis>`, replace the binned mean with the exact one by
using the same key, `mean`:

```python
from binstats.viz import Band, statistics

content = Distribution(
    axis="distance",
    axis_label="distance in km",
    format=".1f",
    bin_width="250 m",
    display_range=(0, 12),
    stat="mean",
    statistics={
        "mean": statistics.average("distance"),
        "p90_p10": statistics.quantile_ratio(0.9, 0.1),
    },
    bands={
        "short": Band("Under 1 km", 0, 1),
        "middle": Band("1 to 5 km", 1, 5),
        "long": Band("5 km and more", 5, np.inf),
    },
    weights={"sum_distance": "distance"},
    level="temperature",
)
```

- `bands` name ranges of the axis. Each band's share becomes a statistic, and the
  page gets the views of shares over time.
- `weights` lets the user weigh by another measure. Here, half of all
  kilometres are in rides shorter than the distance-weighted median.
- `level` names an interval facet and adds the view "By percentile of the level".

For other bins in those share views than the bands, set `share_edges`.

## Time

By default the time axis is the column `date`, in months, and changes compare with 12
months earlier. A `TimeAxis` changes this:

```python
from binstats.viz import TimeAxis

time = TimeAxis(
    name="date",
    label="Month",
    format="%b %Y",
    ref=pd.DateOffset(months=12),
    ref_label="a year earlier",
    refs={
        "a year earlier": pd.DateOffset(months=12),
        "a quarter earlier": pd.DateOffset(months=3),
    },
)
```

Set `time=None` for a histogram of one period. The page then drops the views that need
time.

For seasonal adjustment, pass your own method. It receives one series in time order and
adds the column `<value>_sa`. If it cannot adjust a series, it raises `ValueError`, and
the series stays as it is.

```python
def seasonal_adjustment(frame, value, *, additive):
    """Subtract each calendar month's mean deviation."""
    x = frame[value]
    if x.count() < 24:
        raise ValueError("fewer than 24 months")
    month = pd.to_datetime(frame["date"]).dt.month
    effect = (x - x.mean()).groupby(month).transform("mean")
    return frame.assign(**{f"{value}_sa": x - effect})
```

If `additive` is True, adjusted parts must add up to the adjusted total. A method that
is not linear must take care of this.

## A map and flows

A `MapSpec` names the facet that holds the regions, and a `Geography`:

- `shapes`: GeoJSON, whose features' `id` are the regions' keys;
- `centres`: the longitude and latitude per region, for circles, bars and arrows;
- `tiles`: the column and row per region, for the tile grid;
- `total`: the name of all regions together.

`Flows` names two category facets with the same values. If the flows end on the map's
regions, the map also offers arrows.

```python
from binstats.viz import Flows, Geography, MapSpec

TILES = {"N": (1, 0), "W": (0, 1), "S": (1, 2)}


def square(key, column, row):
    """Return a region as a GeoJSON square."""
    x, y = column, -row
    ring = [[x, y], [x + 1, y], [x + 1, y - 1], [x, y - 1], [x, y]]
    return {
        "type": "Feature",
        "id": key,
        "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


geography = Geography(
    shapes={
        "type": "FeatureCollection",
        "features": [square(k, *t) for k, t in TILES.items()],
    },
    centres={k: (column + 0.5, -row - 0.5) for k, (column, row) in TILES.items()},
    tiles=TILES,
    total="All districts",
)
```

All parts together:

```python
page = Page(
    name="rides",
    path="/",
    title="Bike rides",
    about="Synthetic bike rides.",
    load=load,
    unit="rides",
    time=time,
    facets=facets,
    presets=presets,
    by=("end",),
    content=content,
    map=MapSpec(axis="end", geography=geography),
    flows=Flows(origin="start", destination="end"),
    seasonal_adjustment=seasonal_adjustment,
    views={"chart": "fan", "distribution": "cdf"},
)
app = build([page], title="My viewer")
```

![The largest flows as arrows on the map](images/views/map-arrows.webp)

## A page of contributions

A page can also show the parts of a total's change, for example power output by source.
For this, use `Contributions` as the content. Its `func` receives the histogram and the
grouping columns. It returns a table with the time axis, the grouping columns, `part`
and `contribution`. Contributions are fractions of the total in the reference period.

```python
from binstats.viz import Contributions, Measures

months = pd.date_range("2025-01-01", periods=12, freq="MS")
power = pl.DataFrame(
    [
        (month, region, source, now, before, now * output, before * output)
        for month in months
        for region in DISTRICTS
        for source, now, before, output in [
            ("wind", 40, 36, 900.0),
            ("solar", 260, 210, 90.0),
            ("gas", 9, 11, 2_100.0),
        ]
    ],
    schema=[
        "date",
        "region",
        "source",
        "sum_n_t",
        "sum_n_b",
        "sum_output_t",
        "sum_output_b",
    ],
    orient="row",
).with_columns(count=pl.col("sum_n_t") + pl.col("sum_n_b"))


def contributions(h, keys):
    """Return the change of the output by source, relative to the total before."""
    before = h.group_by("date").agg(before=pl.col("sum_output_b").sum())
    return (
        h.group_by("date", *keys, part="source")
        .agg(change=pl.col("sum_output_t").sum() - pl.col("sum_output_b").sum())
        .join(before, on="date")
        .select("date", *keys, "part", contribution=pl.col("change") / pl.col("before"))
    )


power_page = Page(
    name="power",
    path="/power",
    title="Power output",
    load=lambda: power,
    unit="power plants",
    facets={"region": Facet("District", labels=DISTRICTS)},
    keep=("source",),
    content=Contributions(
        func=contributions,
        parts={"wind": "Wind", "solar": "Solar", "gas": "Gas"},
        title="Growth of the power output",
        measures=Measures(
            "sum_n_t", "sum_n_b", "sum_output_t", "sum_output_b", label="output"
        ),
    ),
)
app = build([page, power_page], title="My viewer")
```

- `keep` names the axes that `func` needs and that are not facets. All other axes are
  summed out.
- `measures` names the units and the total, now (`_t`) and in the reference period
  (`_b`). It adds the view of the mean per unit.

![Contributions by group](images/views/chart-groups.webp)

## What the user can do on the page

**Series.** A series is one or more statistics with their own settings. "Add a series"
starts another one, "Duplicate" copies one. Each series can have:

| Setting | What it does |
|---|---|
| Weighted by | Another measure as weight (`Distribution.weights`) |
| Own: group by | A grouping different from the page's |
| Only some: … | A population of its own, for example one region |
| Only the range a statistic is built on | Drops values outside, for example, the core |
| Fixed composition | Holds the groups' shares at the first period |
| Seasonally adjusted | Applies the page's method |
| Moving mean | Averages over several periods |
| Compare with | Another series, a group, all groups together, the other groups, an earlier period or the first one |

A comparison is a difference, a relative difference, a log ratio or an index.

**Page settings.** Grouping, period, reference period, merging of neighbouring bins, and
the smallest weight a point needs to be drawn.

**Chart settings.** A switch "Own: …" gives one chart its own grouping, period,
reference period, seasonal adjustment or smallest weight. Which of these are offered
depends on the chart.

**Map.** A click on a region filters the page to it.

**Link and save.** "Link to this view" holds the current settings in an address.
"Save" under each chart downloads its data as CSV.

A page can start with series of its own choice:

```python
from binstats.viz import Card, Reference

cards = (
    Card(stats=("median",)),
    Card(
        stats=("median",),
        post=("rolling",),
        compare="ratio",
        against=Reference(
            "earlier", offset=pd.DateOffset(months=12), label="a year earlier"
        ),
    ),
)
```

Pass them as `Distribution(cards=cards, …)`. [How the viewer composes
series](viz_composition.md) explains the order in which these settings apply.

## Extend the viewer

### Your own statistic

A `Statistic` is a function of the histogram, the grouping columns and a context. It
returns a table with the grouping columns and `value`.

```python
from binstats.viz import Statistic


def interquartile_mean(h, by, context):
    """Return the mean of the middle half."""
    return binstats.trimmed_mean(
        h, context.axis, 0.25, by=by or None, weight=context.weight
    ).rename({"trimmed_mean": "value"})


midmean = Statistic("Mean of the middle half", interquartile_mean, of_axis=True)
```

Give it to one page with `Distribution.statistics`, or to all pages with `build`.

### Your own view

A `View` has a label, the facts a page needs to offer it, and a function that returns a
Plotly figure. The function reads the page's state: `state.selection` is the filtered
histogram, `state.period` the period.

```python
import plotly.graph_objects as go

from binstats.viz import View


def total_per_month(state):
    """Draw the total weight per month."""
    table = binstats.total(state.selection, "distance", by="date").sort("date")
    return go.Figure(go.Bar(x=table["date"].to_list(), y=table["total"].to_list()))


total_view = View(
    "Total per month", frozenset({"distribution", "time"}), total_per_month
)
app = build(
    [page, power_page],
    title="My viewer",
    views={"chart": {"total": total_view}},
    statistics={"midmean": midmean, "skewness": None},
)
```

`None` drops a statistic. A new place next to `chart`, `distribution` and the others
gets its own figure. The facts are the page's kind (`distribution` or `contributions`)
and:

| Fact | The page has |
|---|---|
| `time` | A time axis |
| `groups` | A facet to group by |
| `pooled` | No axis in `always_by` |
| `bands` | Bands |
| `shares` | Bands or `share_edges` |
| `level` | A level |
| `interval_facet` | An interval facet |
| `measures` | `Contributions.measures` |
| `map`, `flows` | A map, flows |
| `map_flows` | Flows that end on the map's regions |
| `positive` | An axis without negative values |
| `variance` | `sum_<axis>` and `sum_<axis>_sq` |
| `theil` | `sum_<axis>`, `sum_<axis>_log` and `sum_<axis>_xlog` |
| `measure:<name>` | This measure |

### Your own step

A `Step` changes the histogram before a statistic (`stage="pre"`) or its table after it
(`stage="post"`). `build` takes groups of steps: functions that receive the page and
return its steps.

```python
from binstats.viz import Step


def rounding(page):
    """Offer rounding on every page."""

    def apply(table, context):
        return table.with_columns(pl.col("value").round(2))

    return {"rounded": Step("Rounded", "post", apply)}


app = build([page], title="My viewer", steps={"rounding": rounding})
```

### Controls

Statistics, steps and views can have controls of their own, as a tuple of `Control`.
Its `kind` is `"select"`, `"multiselect"`, `"radio"`, `"checklist"`, `"switch"`,
`"slider"`, `"range"` or `"number"`. A statistic or step reads the value with
`context.param(key, default)`, a view with `state.option(key, default)`.

### Figures as files

"Save" gives the data of each chart. To offer figure files too, pass `Renderers`: per
kind of table, a function that draws it and returns the bytes of the file. It receives
the table, the settings of the save panel and the file format. Among the settings,
`axisformat` is the number format of the distribution's axis: use it to choose between
percent and plain numbers.
`examples/viz_demo/saving.py` does this with matplotlib and `binstats.charts`.

To use the viewer's charts over time without the viewer, e.g. in a notebook, see
[`binstats.charts`](reference/charts.md): `plotly_fan`, `plotly_shares`,
`plotly_heatmap` and `plotly_ridge` draw them.

### In a dash-cockpit

`binstats.viz.backend.backend(page)` returns a page as a backend for
[dash-cockpit](https://pypi.org/project/dash-cockpit/), where users arrange charts of
several pages. See `examples/viz_demo/cockpit.py`.

## All settings

### `build`

| Argument | Meaning |
|---|---|
| `pages`, `title` | The pages and the name of the app |
| `views` | More views, by place and key |
| `steps` | More groups of steps; `None` drops a group |
| `statistics` | More statistics for all pages; `None` drops one |
| `cards` | The most series a page holds |
| `arrangement` | Where the controls are: `"sidebar"`, `"cockpit"` (each chart opens its own panel) or `"cockpit-docked"` (the panel stays beside the charts) |
| `thousands_separator` | The separator in the filters' weights |
| `renderers` | Functions that draw figure files |

### `Page`

| Field | Meaning |
|---|---|
| `name` | The page's unique name |
| `path` | Its address, for example `/rides` |
| `title` | Its name in the navigation |
| `about` | A line above the charts |
| `load` | A function that returns the histogram (pandas or Polars). Pages with the same function share one copy. |
| `unit` | What the weight counts, in the plural |
| `weight` | The measure that statistics weigh by |
| `time` | The time axis, or `None` |
| `facets` | The filters, by axis |
| `by` | The grouping shown first |
| `always_by` | Axes that are always grouped, never added up |
| `presets` | Ready-made selections |
| `keep` | Axes that the content needs besides the facets |
| `content` | A `Distribution` or `Contributions` |
| `views` | The view shown first, by place |
| `map`, `flows` | A `MapSpec`, a `Flows` |
| `seasonal_adjustment` | The method of seasonal adjustment |
| `sa` | If True, the page starts seasonally adjusted |

### `Distribution`

| Field | Meaning |
|---|---|
| `axis` | The interval axis shown |
| `axis_label` | Its name in titles |
| `format` | Its number format ([d3](https://d3js.org/d3-format)), for example `".1f"`. The default shows percent. |
| `bins` | Coarser bins for the distribution charts |
| `bin_width` | The bins' width as text, for titles |
| `display_range` | The range drawn |
| `statistics` | More statistics; the same key replaces a standard one |
| `standard` | If False, the page offers only its own statistics |
| `stat` | The statistic shown first |
| `cards` | The series the page starts with |
| `bands` | Named ranges of the axis |
| `share_edges` | The bins of the views of shares over time, if not the bands |
| `level` | An interval facet for the view by percentile |
| `weights` | Other measures a series can weigh by |
| `min_count` | Points with a smaller weight are not drawn |
| `tail` | How the open outer bins are treated, as in binstats |
| `spread` | How the weight lies within a bin, as in binstats |

### `Contributions`

| Field | Meaning |
|---|---|
| `func` | The function that returns the parts |
| `parts` | The parts and their labels, in drawing order |
| `title` | The total's name |
| `measures` | Units and total at both ends, a `Measures` |
| `format` | The number format of the contributions |

### `TimeAxis`

| Field | Meaning |
|---|---|
| `name` | The column |
| `label` | The name of one step, for example "Month" |
| `format` | A period in titles (`strftime`) |
| `ref` | The reference period, as an offset back |
| `ref_label` | Its name |
| `refs` | The reference periods offered; empty: only `ref` |

## The demo

The repository has a demo with four pages, on which all views are drawn:

```bash
git clone https://github.com/saemeon/binstats
cd binstats
uv run python examples/viz_demo/app.py
```
