# Architecture

The design is `devdocs/design/histogram.md` (§1–7 the object and API, §8 decisions) and `devdocs/design/viewer.md`. This page lists the layers and rules for working on the code. The dash-cockpit fit: `devdocs/cockpit_fit.md`.

## binstats layers
Each layer builds only on those before it.
- Operations that return a histogram: `build.py`, `ops.py`.
- Representations (`representations.py`): the only code that spreads weight within a bin.
- Measures along one axis per group of `by=` (`stats.py`), from the sums or the representations only.
- Comparisons along an axis (`comparison.py`: `along`, `ref` as a level, a function of the level, a `pd.DateOffset`, `"pooled"` or `"others"`) and the decompositions on them (`decomposition.py`, `decompose_*`). A fixed-composition counterfactual is `reweight`, then `project`.
- Indices, arithmetic on measures (`indices.py`). One-off arithmetic lives with the analysis that uses it.
- `_arrays.py` (`to_arrays`): a format step: a statistic's long result split into `(along, values)` numpy arrays per group; the one function that returns no frame of the input's engine.
- Charts, two parts. `_chart_numbers.py`: per kind the statistic, as numbers per `(x, group)`, without a look. `binstats.charts`: `plot_<kind>` (matplotlib, `charts` extra) and `plotly_<kind>` (`_plotly.py`, `plotly` extra) take the histogram and its axis, or numbers without an axis; they lay the numbers out in an internal table (`charts.<kind>.<kind>_table`: places, colours, labels). `plot_<kind>` turns the table into arrays, mplchartkit draws them, and binstats adds ticks, colourbar and legend; mplchartkit is imported inside the functions only (`_common.kit`), so `drawn_with` runs without it (tested). `plotly_<kind>` gives the same arrays to `mplchartkit.plotly` (`by_level`, `to_shares`, `to_cells`, `to_curves` turn a table into arrays for both). plotly is imported inside the functions only (tested). A house style draws the same numbers through `charts.drawn_with(kind, draw)`.
- Extension points for a new statistic or comparison: `bins` (the bin table), `per_group` (a reduce over each group's bins), `pair` (each level next to its reference).

## binstats rules
- Statistics are sorted by their keys (`sort=True`); histogram operations are not (`sort=False`).
- Column contract (measures by prefix, `<x>_lo`/`<x>_hi` pairs): `binstats/schema.py`, checked on entry by every function; `binstats.check(h, level="schema"|"rows"|"full")` validates deeper.
- Open bins close only on request (`tail="edge"|"minmax"|"pareto"`). Per-group statistics run vectorised on groups × bins arrays, in chunks of bounded memory (`_dense.py`).
- Filters: `binstats.filter` / `binstats.remove`, one keyword per axis (`size="Small"`).
- Bins are left-closed like Spark's `Bucketizer`, with open outer edges (`-inf`/`inf`). Zero is an ordinary narrow bin. Quantiles interpolate linearly within a bin.
- Statistics take the histogram, the axis and the groups, as pandas `groupby` / dplyr `.by`: other axes are summed out; no `by` is one group. The weight is a measure (`count` or a `sum_<x>`); shares come from `binstats.normalize(h, by=...)`.

## binstats.viz layers
Imports only numpy, pandas, polars, plotly, dash and its parent package, the last relatively through `_core` (`test_viz_is_generic`). Dash only in `layout`, `callbacks` and `app`. Each layer uses only those before it.
- `spec`: the page as frozen dataclasses (`Page`, `TimeAxis`, `Facet`, `Preset`, `Distribution` or `Contributions`, `MapSpec` with `Geography` and `Flows`); `validate(page)`, `check(page, h)` return every problem; `build` raises `PageError`.
- `keys` (every control's key, what a change redraws), `levels` (a chart's and a card's own settings).
- `statistics`: each a `Statistic` (`func(h, by, context)`) on binstats; `standard()` on every distribution page.
- `steps` (`spec.Step` before and after a statistic), `comparers` (a series against a `spec.Reference`).
- `data` (load, prepare, select, a bounded memo per page), `compute` (tables from binstats verbs, one file per topic: `_base`, `_series`, `_distribution`, `_decompositions`, `_regions`, each using only those before it; callers use `compute.<name>`), `export` (what a view saves: a table, or a `Drawing` of numbers and looks; figures through the project's `Renderers`), `figures` (the drawings only the viewer needs: contributions, waterfall, ridges and boxes by `mplchartkit.plotly`; lines, bars, scatter, heatmaps of any value, maps and Sankey in plotly; the charts over time are `binstats.charts.plotly_<kind>`).
- `state` (`ViewState`, the cards and their cascade; pure), `views` (each chart a `View` in a slot), `controls` (`spec.Control`, groups, coercion, the link).
- `layout` (`sidebar`, `cockpit`, `cockpit-docked`), `callbacks` (wiring only: one store per page), `app.build`.
- `backend`: a page as a dash-cockpit backend, plain mappings, importing nothing of dash-cockpit. A tile draws what the own app draws for the same values (tested).

Four concerns stay apart: computing (statistics, steps, compute), configuring (controls), placing (the arrangement), drawing a control (components). A project supplies data, presets, statistics, steps, views, renderers and the geography through the description and `build(...)`. The wiring is tested through Dash's update endpoint (`tests/viz/test_wiring.py`), with the demo's pages (`examples/viz_demo/pages.py`, `synthetic.py`).

## Conventions
- Signatures: the data, what is measured (`axis`, `value_col`) and the one defining argument (`q`, `edges`, `trim`) are positional; every option with a default is keyword-only. A defining argument has a default only if it is the conventional value (`q=0.5`).
- `binstats` docstrings use the same wording for the recurring parameters (`h`, `axis`, `by`, `weight`, `spread`, `along`, `ref`).
