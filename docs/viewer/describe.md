# Describe a page

This guide goes on from [a first viewer page](../start/viewer.md): the histogram `h` of train
delays, `REGIONS` and `load` come from there. Each part below describes one part of the
page; [all parts together](#all-parts-together) builds it.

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
    "origin": Facet("Region of departure", labels=REGIONS, closed=True),
    "destination": Facet("Region of arrival", labels=REGIONS),
    "distance": Facet(
        "Distance",
        grids={
            "three classes": grid([0, 50, 100, np.inf], ["short", "middle", "long"]),
            "two classes": grid([0, 100, np.inf], ["below 100 km", "100 km and more"]),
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
        "Trains",
        options={
            "All trains": None,
            "Into another region": lambda h: h.filter(
                pl.col("origin") != pl.col("destination")
            ),
        },
        default="All trains",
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
    axis="delay",
    axis_label="delay in minutes",
    format=".1f",
    bin_width="1 minute",
    display_range=(-10, 40),
    stat="mean",
    statistics={
        "mean": statistics.average("delay"),
        "p90_p10": statistics.spread(0.9, 0.1),
    },
    bands={
        "early": Band("Early", -np.inf, 0),
        "on_time": Band("Up to 5 minutes late", 0, 5),
        "late": Band("5 minutes late or more", 5, np.inf),
    },
    weights={"sum_distance": "distance"},
    level="distance",
)
```

- `bands` name ranges of the axis. Each band's share becomes a statistic, and the
  page gets the views of shares over time.
- `weights` lets the user weigh by another measure. Here, half of all
  kilometres are in trains with a delay below the distance-weighted median.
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
    total="All regions",
)
```

## All parts together

```python
page = Page(
    name="delays",
    path="/",
    title="Train delays",
    about="Synthetic train delays.",
    load=load,
    unit="trains",
    time=time,
    facets=facets,
    presets=presets,
    by=("destination",),
    content=content,
    map=MapSpec(axis="destination", geography=geography),
    flows=Flows(origin="origin", destination="destination"),
    seasonal_adjustment=seasonal_adjustment,
    views={"chart": "fan", "distribution": "cdf"},
)
app = build([page], title="My viewer")
```

![The largest flows as arrows on the map](../images/views/map-arrows.webp)

## A page of contributions

A page can also show the parts of a total's change, for example power output by source.
The example leaves the trains: the parts of a total need another kind of data. Use `Contributions` as the content. Its `func` receives the histogram and the
grouping columns. It returns a table with the time axis, the grouping columns, `part`
and `contribution`. Contributions are fractions of the total in the reference period.

```python
from binstats.viz import Contributions, Measures

months = pd.date_range("2025-01-01", periods=12, freq="MS")
power = pl.DataFrame(
    [
        (month, region, source, now, before, now * output, before * output)
        for month in months
        for region in REGIONS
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
    facets={"region": Facet("Region", labels=REGIONS)},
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

![Contributions by group](../images/views/chart-groups.webp)

## The demo

The repository has a demo with four pages, on which all views are drawn:

```bash
git clone https://github.com/saemeon/binstats
cd binstats
uv run python examples/viz_demo/app.py
```
