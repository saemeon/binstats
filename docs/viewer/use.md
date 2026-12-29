# Use a page

What a user can set on a page of the viewer, without code.

## Series

A series is one or more statistics with their own settings. "Add a series"
starts another one, "Duplicate" copies one. Each series can have:

| Setting | What it does |
|---|---|
| Weighted by | Another measure as weight (`Distribution.weights`) |
| Own: group by | A grouping different from the page's |
| Only some: … | A population of its own, for example one region |
| Only the range a statistic is built on | Drops the values outside, for example outside the core |
| Fixed composition | Holds the groups' shares at the first period |
| Seasonally adjusted | Applies the page's method |
| Moving mean | Averages over several periods |
| Compare with | Another series, a group, all groups together, the other groups, an earlier period or the first one |

A comparison is a difference, a relative difference, a log ratio or an index.

## Page and chart settings

The page sets the grouping, the period, the reference period, the merging of
neighbouring bins, and the smallest weight a point needs to be drawn.

A switch "Own: …" gives one chart its own grouping, period,
reference period, seasonal adjustment or smallest weight. Which of these are offered
depends on the chart.

A click on a region of the map filters the page to it.

## Link and save

"Link to this view" holds the current settings in an address.
"Save" under each chart downloads its data as CSV.

## Start with chosen series

Whoever builds the page can choose the series it starts with:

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

Pass them as `Distribution(cards=cards, …)`.

## The order of the settings

Each series runs through these steps:

1. The page's filters and ready-made selections choose the population, for every series.
2. The steps before the statistic: a population of its own, only a range, a fixed
   composition.
3. The statistic, per group and period, with the series' weight.
4. The steps after it: seasonal adjustment, then the moving mean.
5. The comparison with another series, a group or a period. A group as
   reference runs through steps 2 to 4 too.

A setting "Own: …" starts from the page's value and replaces it for this chart or series
only.
