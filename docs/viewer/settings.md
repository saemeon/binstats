# All settings

## `build`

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

## `Page`

| Field | Meaning |
|---|---|
| `name` | The page's unique name |
| `path` | Its address, for example `/delays` |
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

## `Distribution`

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

## `Contributions`

| Field | Meaning |
|---|---|
| `func` | The function that returns the parts |
| `parts` | The parts and their labels, in drawing order |
| `title` | The total's name |
| `measures` | Units and total at both ends, a `Measures` |
| `format` | The number format of the contributions |

## `TimeAxis`

| Field | Meaning |
|---|---|
| `name` | The column |
| `label` | The name of one step, for example "Month" |
| `format` | A period in titles (`strftime`) |
| `ref` | The reference period, as an offset back |
| `ref_label` | Its name |
| `refs` | The reference periods offered; empty: only `ref` |

The other classes, such as `Facet` and `Band`, are in the
[reference](../reference/viz.md).
