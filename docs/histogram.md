# The histogram: one object for binned distributions

The histogram is the object an analysis works with between the panel of records and the
outputs; `binstats` holds it with its statistics, comparisons and decompositions;
`binstats.charts` draws it.

## 1. Where it sits

```
records ─► panel ─► histogram ─► statistics, comparisons, charts, tables
           Spark    Spark → Parquet       any engine
```

- The **panel** (unit × month, ...) is retained: growth, moves, entry and exit require
  individual records, as does pairing the same units at two dates.
- The **histogram** is the panel binned along named axes, with additive measures per cell;
  it is built once (in Spark, for large data), saved, and read by every output.
- **Statistics, comparisons and charts** operate on the histogram or a projection of it.

A histogram designed so that later questions require no new pass over the records has
an axis for every filter, the sums its statistics need, and exact edges.

## 2. The object

A sparse long table, one row per non-empty cell:

| date | company_size | amount_lo | amount_hi | yoy_lo | yoy_hi | count | sum_yoy | sum_amount |
|---|---|---|---|---|---|---|---|---|
| 2025-05-01 | Large | 6000 | 9000 | 0.01 | 0.02 | 1240 | 18.4 | 9.1e6 |

A histogram is a plain data frame (pandas, Polars, PySpark), and columns are
identified by name; `binstats.schema(h)` returns its axes and measures as a frozen
`Schema` value.

**Axes.** A pair `<x>_lo`, `<x>_hi` is an interval axis (left-closed `[lo, hi)`, as
Spark's `Bucketizer`; outer edges `-inf`/`inf`, so no
value is lost and the outer bins are the open tails); a column of dates is a time axis;
any other column that is not a measure is a category axis. The edges make the table
readable without the grid definitions; category order and labels are the caller's.

**Measures.** The kinds of measure (`MEASURE_KINDS` in `binstats._axes`):

| Kind | Combines (`project`, `rebin`) | Scaled by `reweight` | In a cell on one side of a comparison |
|---|---|---|---|
| `count`, `count_<x>` (rows where `x` is not missing), `sum_<x>` | sum | yes | 0 |
| `share`, `share_<x>` (from `normalize`) | sum | yes | 0 |
| `min_<x>`, `max_<x>` | min, max | no | nothing |

Only measures that combine exactly are stored, so projection, rebinning and pooling are
exact and every result is again a histogram. Shares, medians and quantiles are computed,
not stored. Squares and products are not separate kinds: the column (`yoy_sq`) is added
to the panel and summed (`sum_yoy_sq`). Distinct counts (of units) do not combine by sum
and are kept outside the histogram.

**Missing values.** A row without a value gets null edges and is kept (`count` includes
it). Exact means therefore use only cells with a bin on the axis of the value (`sum_yoy`
excludes those rows).

## 3. Persistence

- A histogram is a plain table, stored as one Parquet file (file I/O is not part of
  `binstats`). A large Spark histogram is best transferred to the driver in chunks of
  consecutive periods, never all at once.
- Read as a Polars `LazyFrame`, every reader selects and projects before any data is
  read and collects only the small result.
- Projections for a product (filter, then `binstats.project`) are computed where they are
  read, not stored.
- `binstats.describe(h)` describes a histogram (kind and range per axis, measure
  ranges, filled cells) in one aggregation; on a file, `binstats.describe(pl.scan_parquet(path))`
  (read lazily). Nothing is computed on save.
- The contract (`binstats/schema.py`): measures `count`, `count_<x>`, `sum_<x>`,
  `min_<x>`, `max_<x>`, `share[_<x>]`, numeric; an interval axis is the numeric pair
  `<x>_lo`, `<x>_hi`; every other column is a time or category axis. `binstats.schema(h)`
  reads it from names and dtypes (no data) and raises on a broken contract; every
  function checks it on entry. `binstats.check(h, level=)` validates deeper, by cost:
  `"schema"`, `"rows"` (one pass: both edges or neither, `lo < hi`, no negative count),
  `"full"` (also unique cells and no overlapping bins).
- Results stay in the input's library and mode (pandas, Polars eager or lazy,
  Spark): converting is the caller's step. Statistics are sorted
  by their keys (`sort=True`, also on lazy engines; missing keys last, NaN and null
  alike); histogram operations are not (`sort=False`; pass `sort=True` where order
  matters).
- Errors: a measure a call needs but the histogram lacks raises `KeyError` (as a
  missing column does in pandas and Polars); an invalid option (`tail`, `spread`,
  `weight`, a level outside its range) raises `ValueError`.
- CSV is used only for tables read by people and for the chart coordinates.

## 4. The API

The interface is flat, as in pandas: every function is `binstats.<name>`. Every function
accepts native frames of any engine and returns its result in the input's library and mode
(decorator `_native.output`); the exceptions are the helpers that return no table:
`describe` (pandas), `schema` (a `Schema`), `check` (None), `unresolved` (a list),
`min_weight_edges` (a tuple), and `export` (numpy arrays per group, below). The rule: **an operation returns a histogram, or reduces one axis per group of
`by`.** Internally, the package is organized in layers, each built only on those before
it:

| Layer | Module | What | Rule |
|---|---|---|---|
| object and operations | `axes`, `schema`, `build`, `ops` | the conventions; build, reshape, filter, stack | return a histogram |
| representations | `representations` | `cdf`, `quantile`, `mass`, `density` | the only code that spreads weight within a bin and treats open bins |
| measures | `stats` | statistics of a distribution | computed from the sums or the representations only |
| comparisons | `comparison` | each level of `along` next to its reference `ref` | shared by the decompositions (and later the distances) |
| decompositions | `decomposition` | contributions, the mean / quantile / variance splits, Shapley, inequality into groups | parts that add up to a difference (or a level) |
| indices | `indices` | quantile shape and ratios, shares, rigidity, Lorenz shares, fixed-composition quantiles, quantile curves | arithmetic on measures and representations, no new statistic |
| export | `export` | `export(result, along, by=)` | a format step, no statistic: any long result (of `quantile`, `density`, `cdf`, ...) split into an `(along, values)` pair of numpy arrays per group, keyed by the group (numpy scalars); collected: the one layer that leaves the histogram world |

A measure is a new statistic of the distribution, whichever representation it is computed
from (the mode from the density is one); arithmetic on existing measures (a quantile
ratio, a skewness from quantiles) is an index. Established indices are in `indices`;
one-off arithmetic belongs to the analysis that uses it. `by` works as in pandas
`groupby`, dplyr `.by`, Polars and SQL: the axes not in `by` are summed out first;
`by=None` forms a single group; `by` accepts axis names (`"amount"`) or single columns
(`"amount_lo"`).

Operations (return a histogram):

| Function | What it does |
|---|---|
| `histogram(df, axes, measures)` | bin along the axes, sum the measures per cell; any engine (Spark uses `Bucketizer`, lazy engines expressions, eager ones numpy); a missing value or one outside the edges gets null edges everywhere |
| `bin(df, axes)` | add the edges of a column, for a class a row needs before aggregation |
| `project(h, *axes)` | keep the axes, combine the rest |
| `rebin(h, axis, edges)` / `rebin(h, axis, freq="Y")` | merge bins onto a subset of the edges; time into periods. A new edge matches an old one exactly, else the one equal to it to 9 decimals (edges typed by hand on a float grid); if several are (a one-float bin `[b, nextafter(b))`), it raises rather than pick one by row order. `mass` and `unresolved` match their edges the same way |
| `min_weight_edges(h, axis, min_weight, by=)` | edges for `rebin` that merge neighbouring bins until each holds `min_weight` in every group (sparse tails) |
| `filter(h, strict=, **constraints)`, `remove(...)` | keep (or remove) the rows that match all constraints, as Polars' `filter` and `remove`, one keyword per axis (`size="Small"`, `**{axis: value}`): a value, a list, `slice(lo, hi)` (an interval axis: the bins inside); a row without a value matches no constraint (`filter` drops it, `remove` keeps it); a slice bound inside a bin with weight raises (`strict=False`: no check) |
| `normalize(h, by=, ref=, along=)` | add `share`: each row's weight over its group's total (or the group's total at the reference level) |
| `reweight(h, group=, ref=, along=)` | rescale each group to its share at the reference level, to its share over all levels (`ref="pooled"`), or to an external target table (post-stratification, §5), totals kept (fixed composition: `reweight`, then `project`) |
| `concat({label: h}, axis=)` | stack histograms (same axes and measures) along a new axis; its levels may overlap |
| `with_labels(h, axis)` | add the label column `[lo, hi)` |
| `axes(columns)`, `measures(columns)` | the axes (each with its columns) and the measures of a column list, by the naming contract |

Names follow Polars where a function does what Polars' does (`filter`, `remove`,
`concat`, `quantile`, `mean`, `var`, `std`, `mode`, `schema`); the others, on purpose:

- there is no `select`: in Polars, PySpark and SQL it picks columns and keeps every
  row, which on a histogram works only for measures. Dropping an axis must merge the
  cells that differ only on it, so that is `project`; dropping measures is the frame's
  own `select` or `drop` (keep both `<x>_lo` and `<x>_hi` of every axis);
- `project` and `rebin` are boost-histogram's names (`GROUP BY` and `SUM` in SQL);
- `total`, not `sum`, which would shadow the builtin;
- `describe` lists the axes and measures, not summary statistics as in pandas and
  Polars;
- `how="outer"` as in pandas and PySpark (Polars says `"full"`);
- `var` and `std` default to `ddof=0`, the population variance, since a histogram
  usually holds a whole population; Polars and pandas default to 1;
- `mean` is the mean of the binned distribution (from the bin representatives),
  `average` the exact mean from the stored sums, as `var` and `std` are exact.

Statistics (along one interval axis, per group of `by`) use what the cells store about
the values: `min_<axis>` / `max_<axis>` close the open outer bins with `tail="minmax"`; `count` and
`sum_<axis>` give each bin its mean, the representative of the measures, and with
`spread="mean_split"` (in `quantile`, `cdf`, `mass`, `density`) each bin is split at its
mean into two evenly spread parts that keep its weight and mean (Blanchet, Fournier &
Piketty), which is closer to the raw quantiles in wide bins and tails. Without these
measures, a uniform spread and midpoints are used.

| Function | Result |
|---|---|
| `quantile(h, axis, q, by=, spread=, tail=)` | linear interpolation within the bin; several levels add `q`, all in one pass over the bins; exactly one bin per level and group (the intervals of cumulative weight tile, so float weights cannot miss or double a bin); a group without weight gives null; null in an open bin unless `tail="minmax"` closes it at `min_<axis>` / `max_<axis>`, `tail="pareto"` (an open top bin with a known mean, for levels) or `tail="edge"` (capped at the group's outermost finite edge, as the fan charts draw it) |
| `bins(h, axis, by=, weight=, spread=, tail=)` | the bins per group (`weight`, `mean`): the table every measure starts from, for a new statistic |
| `cdf(h, axis, at, by=)` | weight below each point (shared points, or each group's own); null inside an open bin with weight and at a missing point |
| `total`, `mass(h, axis, edges, by=)` | weight; weight per band (each bin's overlap with each band; edges off the grid raise unless `interpolate=True`, `unresolved` names them) |
| `density(h, axis, grid, by=, smooth=)` | weight per unit around grid points; smoothing (ridges) with numpy after collecting |
| `average(h, value, by=)` | exact mean `sum_<value> / count` (`count_<value>` if stored: missing values ignored); column `average` |
| `var`, `std(h, value, by=, ddof=)` | exact from `count`, `sum_<value>`, `sum_<value>_sq`; population (`ddof=0`) by default |
| `gini(h, axis, by=)` | for positive values (amount levels): exact between the bins, as bounds for the spread within (`gini_lower`, `gini_upper`) |
| `mean`, `whiskers`, `boxplot` | from bin representatives (the bin's mean if `sum_<axis>` is stored, else the midpoint); an open bin with weight and no known mean makes them null unless `tail` closes it, except an open bin wholly beyond a fence; the Tukey boxplot for `Axes.bxp` |
| `mad(h, axis, by=)` | median absolute deviation, exact on even bins (`1.4826 * mad` is a Gaussian's sd); NumPy per group, no joins |
| `huber(h, axis, by=, c=)` | Huber M-estimator of location on the bin representatives (null with weight in an open bin of unknown mean unless `tail` closes it), MAD as scale |
| `mode(dens, axis)`, `half_width(dens, axis, level)` | from a `density(h, axis, grid, by=, smooth=)` result: the mode; the distance from it to where the density falls to `level` of its peak, left and right (asymmetry, tail heaviness as their ratios) |
| `lmoments(h, axis, by=)` | L-moments from the binned quantile function (Hosking 1990): `l1` (mean), `l2` (half Gini's mean difference), `t3` (L-skewness), `t4` (L-kurtosis); NaN with an open bin unless `tail` closes it |
| `trimmed_mean(h, axis, trim, by=)` | mean between the quantiles `trim` and `1 - trim`, exact for the binned distribution; open tails in the trimmed part do not matter |
| `theil(h, value, by=)` | Theil T and mean log deviation, exact from `count`, `sum_<value>`, `sum_<value>_xlog`, `sum_<value>_log` (the panel adds `x log x` and `log x`) |
| `quantile_edges` | cut points of equal-mass groups (e.g. quintiles of a reference distribution) |
| `per_group(h, axis, reduce, names, by=)` | apply `reduce(lo, hi, weight)` to each group's bins: a statistic not built in |

Open outer bins stay open unless `tail` says otherwise, the same option on every
statistic: `"edge"` puts an open bin's weight on its finite edge, `"minmax"` closes it at
the stored `min_<x>` / `max_<x>`, `"pareto"` (quantiles only) fits a Pareto tail to an
open top bin with a known mean. Without it a statistic that needs the open bin's spread
is null, and so is a statistic on bin representatives with weight in an open bin of
unknown mean (`mean`, `huber`, the fences). `spread` (`"uniform"`, or
`"mean_split"` with the bin means) and `weight` are uniform too; the exact statistics
from stored sums (`average`, `var`, `theil`, `gini`, `lorenz`) take no `weight`: the
sums belong to `count`.

Indices (arithmetic on the above, per group of `by`). A measure or index computed from
another function's result takes that result, not the histogram with the other
function's options passed on: `mode` and `half_width` read a `density` result,
`quantile_shape` and `quantile_ratios` a `quantile` result, `share_ratios` a `lorenz`
result (their groups are the result's other columns). The caller computes the
representation once and chooses its options there.

| Function | Result |
|---|---|
| `quantile_shape(quantile(h, axis, QUANTILE_SHAPE_LEVELS, by=))` | `range_90_10`, `iqr`, Kelley and Bowley skewness, Moors and Crow-Siddiqui kurtosis (Guvenen, Ozkan & Song 2014) |
| `quantile_ratios(quantile(h, axis, levels, by=), pairs)` | `ratio_90_10`, `ratio_90_50`, `ratio_50_10` (levels) |
| `share_above(h, axis, at)`, `share_between(h, axis, lower, upper)` | breadth (share above inflation or last year's median, a point per group; null at a missing point), the zero share (at least one finite end) |
| `lorenz(h, axis, q)`, `share_ratios(lorenz(h, axis, SHARE_RATIO_LEVELS, by=))` | bounds of the Lorenz curve (needs `sum_<axis>`): values at the bin edges (`lorenz_lower`, most inequality) or the bin means (`lorenz_upper`); S80/S20 and Palma as bounds |
| `fixed_composition_quantile(h, axis, q, group=, ref=)` | `reweight`, then `quantile` |
| `quantile_curves(h, axis, q, along=, ref=)` | quantile-difference and growth incidence curves |

Indices with a subject-matter interpretation are not part of the package: they live
with their analysis, built on `quantile` and `share_above` with a point per group.

## 5. Comparisons

A comparison relates the levels of one or more axes, `along`, to their reference, `ref`;
`normalize`, `reweight` and the decompositions use the same two arguments.

- `ref` is a level (`"Small"`, a fixed base date, `"start"`), a function of the level
  (`binstats.first_of_year(times)`: the first time of the level's year in the data), a `pd.DateOffset` back (a calendar offset, never row positions: a
  missing month then has no result instead of a wrong pairing), `"pooled"` (the total
  over all levels: each group vs. all) or `"others"` (each group vs. the rest). A string
  other than these two is always a level. A level without a reference in the data gets no
  result; a fixed reference missing from the data raises.
- Several axes at once are configured like a join: `along=["date", "company_size"]`,
  `ref={"date": pd.DateOffset(months=12), "company_size": "Small"}`; the result keeps
  both keys (`date`, `date_ref`, ...); `how` (`"outer"`, `"inner"`, `"left"`) sets which
  cells are kept.
- **Whether a comparison is paired depends on how the data is built**: two months are two
  populations (`along="date"`); the same units measured twice (a matched panel) are
  paired when the panel is built, one row per unit, and summed per cell into two measures
  (`total`, `total_lag`). For a generic comparison, the two are reshaped into levels of
  an axis `side` (`start`, `end`), with `along="side", ref="start"` (with `concat`).
- Separate histograms, or overlapping samples (all units vs. large units, which one axis
  cannot hold since its levels partition the data), are stacked with `concat` and
  compared along the new axis; they are never summed over it.
- A cell present on one side only counts as 0 on the other; in a decomposition it has
  share 0 and the mean or distribution of the other side there, so it contributes only to
  composition (for the median this is exactly
  Daly, Hobijn & Wiles's entry and exit terms). The bins of an interval axis must not
  partly overlap between the sides; otherwise both must be rebinned onto common edges.
- **External targets (post-stratification)**: `reweight` also takes a target table as
  `ref`, to correct the representation of the groups in the data, e.g. wage bands against
  an earnings survey. The table has the key columns of the `group` axes (`wage_lo`,
  `wage_hi`; edges equal to the bins), optionally the `along` column (a target per level;
  then every level must be in it), and `share`; a dict `{level: share}` does for one
  category axis. Each cell's summed measures are multiplied by target share / observed
  share, and each level of `along` keeps its total (`along=None`: one level).
  `observed="level"` takes the observed shares per level, so every level matches the
  target; `observed="pooled"` takes them over all levels, so each cell has one fixed
  factor and the data's own composition changes remain. Several axes: one table over the
  joint cells, or a dict `{axis: table}` of margins, fitted by raking (iterative
  proportional fitting until no margin share is off by more than `tol`, else it raises
  after `max_iter` cycles). `strict=True` raises on shares that do not add up to 1, on a
  cell with weight but no target, and on a target with no weight in the data;
  `strict=False` drops these and rescales. The weight per cell of `along` and the group
  axes is collected once (histogram-sized). The result is a plain histogram and does
  not record the reweighting. The conditions: the axis means the same in the data and in
  the target, the data are missing at random within its cells, and the factors stay
  fixed or move slowly, else they move growth rates.

The decompositions:

| Function | Question | Parts | Method |
|---|---|---|---|
| `decompose_growth(h, measure, along=, ref=, group=, since=)` | which groups drive the change of a total; with `since`, since a fixed base from chained links | `contribution` | contributions to percent change, unit prices (BEA, Laspeyres); chained: each link weighted by the growth before it (national accounts, HICP) |
| `decompose_mean(h, value, ...)` | why a mean differs | `composition`, `structure`, `difference` | Kitagawa (1955), symmetric weights |
| `decompose_quantile(h, axis, q, ...)` | why a quantile differs (also several `q`, for the tails) | same | Daly, Hobijn & Wiles (2012): shifts of the groups' distribution functions at both quantiles, in units by the secant density; exact on bins, no counterfactual, no ordering |
| `decompose_variance(h, value, ...)` | why the dispersion differs | `within_composition`, `within_structure`, `between`, `difference` | law of total variance (needs `sum_<value>_sq`) |
| `decompose_mean_shapley(h, value, ..., groups=[...])` | composition split over several groupings | `composition_<grouping>`, `structure`, `difference` | Shapley / Das Gupta over the nested shares and the cell means; depends on the order of `groups` |
| `decompose_quantile_shapley(h, axis, q, ..., groups=[...])` | the same for a quantile (the median over size and amount at once) | same | Shapley over counterfactual distributions: the cells reweighted (DiNardo, Fortin & Lemieux), the cells' own distributions as `structure`; `tail` None or `"edge"` (a counterfactual mixes both sides' cells) |
| `decompose_inequality(h, value, group=, by=)` | how much inequality lies within and between groups (a level, not a difference) | `theil_within`, `theil_between`, `mld_within`, `mld_between` | the additive decomposition of the generalized entropy indices (Shorrocks 1980) |

Comparison measures, per level of `along` against `ref` (and group of `by`):

| Function | Result |
|---|---|
| `distance(h, axis, along=, ref=)` | `ks` (largest gap between the cdfs), `wasserstein` (area between them, in units of the axis; NaN if open tails differ), `auc` (P(X > Y), ties half); exact for even spread, bins may differ |
| `divergence(h, axis, along=, ref=)` | `tv`, `hellinger`, `js`, `kl` of the bin shares; common bins (they grow with finer bins) |
| `pair(h, along=, ref=, keys=, measures=)` | each level next to its reference, per cell: the input of the comparisons and decompositions, for a new one |
| `polarization(h, axis, along=, ref=)` | median-adjusted relative polarization `mrp`, `lrp`, `urp` (Handcock & Morris 1998): positive when weight moves to the reference's tails, negative to its middle |

Every decomposition adds up exactly to the difference of its statistic. Only the sum of
the composition parts is identified (the shares sum to one); per group it is measured
relative to the overall mean.

## 6. Charts

`binstats.prep_<kind>_plot(h, axis, x="date", group=, freq=, weight=, x_labels=)` (fan,
shares, heatmap, ridge), then `charts.plot_<kind>(table)`. A chart is three layers:
the statistic (`binstats`, then `export`), the table from plain numpy inputs
(`charts.<kind>_table`, no histogram: the inputs may as well come from `np.quantile` or
`np.histogram` of samples) and the drawing (`charts.plot_<kind>`). The first lives in
`binstats/plot.py`, the other two in `binstats.charts`, which needs no histogram
(whoever wants a fan of their own data calls it with numpy inputs).
`binstats/plot.py` imports the charts only inside its functions, so binstats loads
without matplotlib.

| Chart | Statistic (`binstats.prep_<kind>_plot`) | Layout input, per row and group |
|---|---|---|
| fan | `quantile` (open tails capped at the edge, labelled) | `(q, values)` |
| ridge | `density` (`drop` bins out of the curves, per unit of weight) | `(points, values)` |
| stacked, diverging shares | `normalize`, `mass` | `(bins, shares)`, bins as `(n, 2)` edges or `n + 1` edges |
| heatmap | the same | the same, one group |

The coords a `prep_<kind>_plot` returns are the interface to the external tool
(saved with `to_csv`): the layers must not change them. `x` may be a time, a category or an interval
axis (its lower edge is the row): one ridge per amount group is
`binstats.prep_ridge_plot(h, "yoy", grid, x="amount", x_labels=labels)`. Rows that are
not times are drawn at positions 0, 1, 2, ... in the order of `x_labels` and labelled
from it (coords column `row`). Every chart saves its coordinates for the external tool.

## 7. Engines and performance

Assumed of the environment, not managed by the package:

- **Spark with Arrow**: transfers from Spark to the driver use `toPandas`, fast only with
  Arrow (`spark.sql.execution.arrow.pyspark.enabled`, on by default from Spark 4; on
  Spark 3 set it in the session; `pyarrow` is a requirement);
- **driver memory for a histogram**: the per-group statistics and the Parquet writer
  collect histogram-sized tables (groups x bins rows; the writer in chunks of whole
  months), never the raw data; `spark.driver.memory` is set when the session starts and
  must hold the largest such table.

A single implementation serves all engines through Narwhals, used only inside
`binstats`; expressions run on the input's
engine where they can (decorator `_native.native`), per-group arrays and the layers above
work on the collected small result (Spark through its own `toPandas`, which keeps dates
naive), and `_native.output` returns every result in the input's library and mode. Binning is
engine-specific with one result: Spark's `Bucketizer` (values outside the edges are set
missing first), Narwhals expressions on lazy engines, numpy for pandas and Polars.
PySpark and PyArrow are imported only where used, so the package runs without them.
`tests/binstats/test_binstats_parity.py` runs every public function on Polars (eager
and lazy) and PySpark against pandas.

Benchmarks: `benchmarks/operations.py` times every operation on a synthetic histogram
(statistics on the `date × yoy` and `date × amount × yoy` projections), per engine.

Known pitfalls, to be observed when adding code:

- lazy engines refuse length-changing expressions (`select(col.unique())` →
  `select(col).unique()`), and build a query per expression: assemble results in one
  operation (`unpivot`), not by concatenating one select per band;
- Polars counts in 32 bits (`count` is cast to Int64);
- pandas: a computed expression inside `agg` takes a slow path (the column is computed
  first, then summed); `min_horizontal` does not broadcast a literal (use `when`);
- `replace_strict` needs an explicit `default` on lazy engines;
- Polars treats NaN as a value, not missing: write null for missing edges; Spark
  timestamps are UTC instants in Narwhals (match references in the column's dtype);
- a quantile's bin is picked from the previous bin's cumulative weight, not `cum - w`,
  which can miss or double a bin with float weights;
- per-group statistics (`mad`, `huber`, `lmoments`, `trimmed_mean`,
  `gini`, `lorenz`, `distance`, `polarization`, and `density`/`mass` with many bands or on
  Spark) run on groups x bins arrays (`_dense.py`), no Python loop per group: the
  edges are one shared row when the groups share a grid, else one row per group (its own
  bins, padded with empty bins at infinity; any grids, `spread="mean_split"`); arrays of
  more than `CHUNK_CELLS` (2M) cells are processed in row chunks, so memory stays bounded
  (20k groups x 1,127 bins: `mad` 1.4 GB, before 7 GB). A row-wise search ranks the lower
  edges once and searches integer keys (row, rank). Comparisons on per-group rows
  evaluate each pair at the union of its own finite edges. The MAD is found by bisection
  on the distance (the gap `F(m+d) - F(m-d)` grows with `d`), then interpolated in the
  last bracket: exact, without sorting the edge distances of every group. Where the gap
  equals half the weight over a stretch (possible with `mean_split`), any `d` there is a
  MAD; the smallest is returned;
- what still collects: the per-group statistics collect the bins table (groups x bins, the
  histogram's size, not the data's); composed indices collect it once. On Spark,
  `quantile`, `boxplot` and the expression functions stay distributed, so a histogram
  larger than the driver can hold only limits the per-group statistics;
- joins on group keys match null keys (`ops._join`): a null group is a group;
- lazy builds bin by bisection (log2(bins) deep), not one comparison per edge;
- composed indices (`share_above`, `share_between`) collect one
  projection and run their parts on it, instead of passing over the input per part;
- Narwhals accepts only elementary expressions in `over(partition_by=...)` on pandas:
  one window per ordered step (a quantile needs three).

## 8. Decisions and their reasons

- **Narwhals, not two implementations**: one code path for pandas, Polars and
  Spark; it is confined to the package, so replacing it affects only internals.
- **Not boost-histogram/hist or xarray as storage**: they are dense (a cube of a few axes with fine
  grids has hundreds of millions of cells), have no binned quantiles and no long tables.
- **No point masses** (`lo == hi`): `histogram()` never creates them; the zero bin is an
  ordinary narrow bin. Adding them would require: allow `lo == hi`, sort a point mass between the bins
  ending and starting at its value (the cumulative curve jumps), give `mass` a `closed=`
  for a point on a band edge.
- **No generic `agg` and no `decompose(stat=)` dispatcher**: each call site names one
  explicit statistic or decomposition.
- **No special measure kinds for squares or products**: the column is added to the panel.
- **Comparisons are reductions along an axis** with `along`/`ref`, not wide pair tables:
  a wide table (`count_ref`) would not be a histogram. `pair` is public only as the
  input of a new comparison or decomposition (section 5); no public `align`/`shift`;
  a reference where one axis depends on another is not supported (use `concat`).
- **One-sided cells are imputed** (share 0, the other side's value) rather than reported
  as separate terms; **a fixed base** for comparisons over long spans.
- **Describe from Parquet statistics only**: no computation on save.
- The ridge smoothing is retained (inexpensive: numpy on the small density).

## 9. Not built yet

Built: `var`/`std`, the use of
stored means and min/max (`spread`, `tail`), `distance`, `divergence`, `polarization`,
`gini`, `lmoments`, `trimmed_mean`, `theil`, `min_weight_edges`, the Shapley quantile
split, the inequality split and the indices. An axis transformation (shift or reflect,
then split bins onto a grid) is not needed: comparisons at shifted points use `cdf` with
the points of each group.

| Item | What it adds | Cost |
|---|---|---|
| uncertainty | Woodruff quantile intervals; replicate histograms (a Poisson bootstrap built in Spark: a `replicate` axis) for any measure | medium; low value with near-exhaustive data; a Spark design decision |

Judged not worth building: maximum-likelihood fits of the GB2 family, Esteban-Ray
polarization, moment skewness and kurtosis, Sheppard's correction by default, entropy;
out of scope: Theil on growth rates, regression-based detail splits (micro data),
moving averages and seasonal adjustment (data-frame work).
