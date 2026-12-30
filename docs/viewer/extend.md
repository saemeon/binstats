# Extend the viewer

The code on this page goes on from the `page` of [Describe a page](describe.md).

## Your own statistic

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

## Your own view

A `View` has a label, the facts a page needs to offer it, and a function that returns a
Plotly figure. The function reads the page's state: `state.selection` is the filtered
histogram, `state.period` the period.

```python
import plotly.graph_objects as go

from binstats.viz import View


def total_per_month(state):
    """Draw the total weight per month."""
    table = binstats.total(state.selection, "delay", by="date").sort("date")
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
| `around_zero` | An axis with values on both sides of zero |
| `variance` | `sum_<axis>` and `sum_<axis>_sq` |
| `theil` | `sum_<axis>`, `sum_<axis>_log` and `sum_<axis>_xlog` |
| `measure:<name>` | This measure |

## Your own step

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

## Controls

Statistics, steps and views can have controls of their own, as a tuple of `Control`.
Its `kind` is `"select"`, `"multiselect"`, `"radio"`, `"checklist"`, `"switch"`,
`"slider"`, `"range"` or `"number"`. A statistic or step reads the value with
`context.param(key, default)`, a view with `state.option(key, default)`.

## Figures as files

"Save" gives the data of each chart. To offer figure files too, pass `Renderers`: per
kind of chart, a function that draws it and returns the bytes of the file. It receives
the data, the settings of the save panel and the file format:

- For `lines` and `bars`, the data is a pandas table of the points.
- For `fan`, `shares`, `heatmap` and `ridge`, it is a `Drawing`: its `numbers` and
  `looks` are what `charts.plot_<kind>` takes, or a
  [house style's own function](../reference/charts.md#a-house-style).

`examples/viz_demo/saving.py` does this with matplotlib and `binstats.charts`.

To use the viewer's charts over time without the viewer, e.g. in a notebook, see
[`binstats.charts`](../reference/charts.md): `plotly_fan`, `plotly_shares`,
`plotly_heatmap` and `plotly_ridge` draw them.

## In a dash-cockpit

`binstats.viz.backend.backend(page)` returns a page as a backend for
[dash-cockpit](https://pypi.org/project/dash-cockpit/), where users arrange charts of
several pages. See `examples/viz_demo/cockpit.py`.
