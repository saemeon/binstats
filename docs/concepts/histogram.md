# The histogram

A histogram is a plain data frame with one row per filled **cell**. A cell is one
combination of a value or bin on each **axis**. The other columns are **measures**.

| date | line | delay_lo | delay_hi | count | sum_delay |
|---|---|---|---|---|---|
| 2025-05-01 | red | 4 | 6 | 1240 | 6170 |

The column names say what is what. There is no special class: any frame with such columns
is a histogram, whoever made it.

## Axes

| Kind | Columns | Example |
|---|---|---|
| Interval axis | `<x>_lo`, `<x>_hi`: the bin's edges | `delay_lo`, `delay_hi` |
| Time axis | One column of dates | `date` |
| Category axis | Any other column that is not a measure | `line` |

A bin holds the values from `lo` up to but not including `hi`. The outer edges are
usually `-inf` and `inf`, so that no value is lost. Such an outer bin is an **open bin**;
[Open bins and spread](bins.md) says how statistics treat it.

A record without a value gets a cell without edges. It stays in the count, but not in the
statistics of that axis.

## Measures

| Measure | Meaning | When cells are merged |
|---|---|---|
| `count` | Number of records | Added up |
| `count_<x>` | Number of records with a value of `x` | Added up |
| `sum_<x>` | Sum of `x` | Added up |
| `share`, `share_<x>` | Share of a total, made by `normalize` | Added up |
| `min_<x>`, `max_<x>` | Smallest, largest `x` | Smallest, largest |

Only measures that merge exactly are stored. For this reason, medians and means are
computed when you ask and not stored in the histogram. The sum makes the mean exact:
`average` divides `sum_<x>` by the count.

Most functions weigh by `count`. The argument `weight` takes another measure: with
`weight="sum_distance"`, the median is the delay up to which half of all kilometres were
driven.

For squares or logs, add a column to the records and sum it: `std` reads `sum_<x>_sq`,
`theil` reads `sum_<x>_log` and `sum_<x>_xlog`.

## Two kinds of function

- An **operation** returns a histogram: `project` drops axes, `rebin` merges bins,
  `filter` keeps cells, `reweight` changes the mix of groups.
- A **statistic** returns one or a few values per group of `by`: `quantile`, `mean`,
  `gini`. The axes not in `by` are added up first.

Every function returns its result in the library of its input: pandas, Polars (eager or
lazy) or Spark. `binstats.schema(h)` names the axes and measures of a histogram,
`binstats.describe(h)` their ranges, and `binstats.check(h)` finds faults.

## Chain the steps

An operation returns a histogram, so the next function can take its result. A histogram
is a plain data frame, so its own `pipe` chains the functions:

```python
import pandas as pd

import binstats

h = pd.DataFrame(
    {
        "delay_lo": [-10.0, 0.0, 10.0, 30.0],
        "delay_hi": [0.0, 10.0, 30.0, 60.0],
        "count": [1, 2, 2, 1],
    }
)
# the mean of the delays from 0 to 30 minutes: 12.5
truncated = h.pipe(binstats.filter, delay=slice(0, 30)).pipe(binstats.mean, "delay")
```

This truncated mean needs no function of its own. The limits must be edges of the bins:
`filter` raises if a limit lies inside a filled bin. The same chain works on Polars
frames.

To cut a share of the weight at each end instead of fixed limits, use `trimmed_mean`.

## Choose the axes

A histogram answers only questions about the axes it has. Before you build it, plan:

- an axis for each filter and group you will need;
- the edges you will ask for: a share above 5 minutes is exact only if 5 is an edge;
- fine bins, since `rebin` can merge bins but nothing can split them;
- `sum_<x>` for each variable whose mean matters.

Each axis multiplies the number of cells. Leave out what you will not ask.
