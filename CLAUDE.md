# binstats — working notes for Claude

Two packages in `src/`: `binstats` (statistics on binned distributions) and
`binstats_viz` (its Dash viewer). Docs: `docs/histogram.md` (the object, the API, the
design and its reasons), `docs/histogram_api.md` (why functions, not methods),
`docs/binstats_viz_composition.md` (how the viewer composes series). Examples:
`examples/binstats/` (mkdocs-gallery), `examples/viz_demo/` (the viewer on synthetic
pages; `cockpit.py` two pages in dash-cockpit, `report.py` their Word report, headless). Benchmarks: `benchmarks/operations.py`.

## Environment

- `.venv` is Python 3.13 via uv (`requires-python >=3.11`):
  `uv sync --all-extras --group dev`. Extras: `viz` (dash, plotly), `spark`
  (`pyspark==3.5.4`: code must run on Spark 3; no PySpark-4-only arguments; Arrow is off
  by default there), `charts` (matplotlib: `binstats.charts` and `prep_*_plot`).
- pandas is pinned below 3 (pandas 3 changes results the tests check).
- Spark tests start a local session (fixture `spark` in `tests/binstats/conftest.py`)
  and are skipped without Java; run them with `PYSPARK_PYTHON=.venv/bin/python`.
- dash-cockpit is a test-only dependency from `../dash-cockpit` (editable,
  `[tool.uv.sources]`): the backend's tests skip without it.

## Validating a change — always

1. `uv run pytest` and `uv run ruff check .`.
2. Report results with their numbers (passed / skipped / failed); never claim a check
   that was not run.
3. Comments and docstrings only: the AST of each changed file, docstrings removed, is
   unchanged.

## binstats

Binned measures over named axes, one long table (`docs/histogram.md`), a flat interface
(`binstats.<name>`) on any engine (pandas, Polars, PySpark), in layers, each built only
on those before it:

- operations that return a histogram (`build.py`, `ops.py`);
- representations (`representations.py`), the only code that spreads weight within a bin;
- measures along one axis per group of `by=` (`stats.py`), computed from the sums or the
  representations only;
- comparisons along an axis (`comparison.py`: `along`, and `ref`: a level, a function of
  the level, a `pd.DateOffset`, `"pooled"` or `"others"`) and the decompositions on them
  (`decomposition.py`, all `decompose_*`; a fixed-composition counterfactual is
  `reweight`, then `project`);
- indices, arithmetic on measures (`indices.py`); one-off arithmetic lives with the
  analysis that uses it, not here;
- `export` (`export.py`): a format step, no statistic: a statistic's long result split
  into `(along, values)` numpy arrays per group; the one function that returns no frame
  of the input's engine;
- charts (`plot.py`): `prep_<kind>_plot` computes the statistic a chart needs and
  returns the chart's table from `binstats.charts.<kind>_table`, imported inside the
  functions only (tested); `binstats.charts` (matplotlib, the `charts` extra) draws it
  (`plot_<kind>`) on the axes it is given, with its default palette (`COLORS`) and the
  axes' own `zeroline` where they have one, so a house style wraps the charts from
  outside (its axes, frame and colours) without a change here;
- extension points for a new statistic or comparison: `bins` (the bin table),
  `per_group` (a reduce over each group's bins), `pair` (each level next to its
  reference).

Rules:

- The package holds statistical concepts and methods only; indices with a subject-matter
  interpretation belong to the analyses that use them, built on the public API.
- Every public function that returns a table returns it in the input's library and mode
  (pandas, Polars eager or lazy, Spark; decorator `_native.output`): converting is the
  caller's step. Narwhals is used inside the package only.
- Statistics are sorted by their keys (`sort=True`); histogram operations are not
  (`sort=False`, pass `sort=True` where order matters).
- The column contract (measures by prefix, `<x>_lo` / `<x>_hi` pairs) is
  `binstats/schema.py`: `binstats.schema(h)`, checked on entry by every function;
  `binstats.check(h, level="schema"|"rows"|"full")` validates deeper.
- Open bins close only on request (`tail="edge"|"minmax"|"pareto"`); per-group
  statistics run vectorised on groups x bins arrays, any grids, in chunks of bounded
  memory (`_dense.py`).
- Filters: `binstats.filter` / `binstats.remove`, one keyword per axis (`size="Small"`,
  as Polars).
- Bins are left-closed like Spark's `Bucketizer`, with open outer edges (`-inf` / `inf`).
  Zero is an ordinary narrow bin, no point masses. Quantiles interpolate linearly
  within a bin.
- Statistics take the histogram, the axis and the groups, as pandas `groupby` / dplyr
  `.by`: `binstats.quantile(h, "yoy", by=["date", "group"])` sums out the other axes,
  then takes the quantile per group; no `by` is one group overall. The weight is a
  measure (`count`, or another `sum_<x>`); shares come from `binstats.normalize(h, by=...)`.
- The package uses relative imports only and never its own module name, so it works when
  re-exported under another name (`sys.modules` aliasing).
- Spark: nothing may trigger a computation implicitly; collect only histogram-sized
  results.

## binstats_viz

Views of any binstats histogram as a Dash app. Generic: it imports only numpy, pandas,
polars, plotly, dash and binstats (`test_binstats_viz_is_generic`); Dash only in
`layout`, `callbacks` and `app`; `import binstats_viz` does not import Dash, `build`
does (tested). Layers, each using only those before it:

- `spec`: the page description as frozen dataclasses (`Page` with its `TimeAxis` or None
  for a cross-section, its `weight`, `Facet`s, `Preset`s, a `Distribution` or
  `Contributions`, optionally a `MapSpec` with a `Geography` and `Flows`);
  `validate(page)`, `check(page, h)` against the loaded histogram; both return every
  problem, `build` raises `PageError`;
- `keys` (every control's key, what a change redraws), `levels` (a chart's and a card's
  own settings, "Own: …");
- `statistics`: every statistic a `Statistic` (`func(h, by, context)`), built on
  binstats; its parameters are its controls; `standard()` on every distribution page;
- `steps`: transformations before and after a statistic (`spec.Step`); `comparers`: a
  series set against a `spec.Reference` (another card, a group along a facet, an
  earlier period);
- `data` (load, prepare, select, a bounded memo per page), `compute` (the tables, each
  from a binstats verb), `export` (a view's table and its figure through the project's
  `Renderers`; draws nothing itself), `figures` (Plotly);
- `state` (the `ViewState`, the cards and their cascade; pure functions), `views` (every
  chart a `View` in a slot, offered by what the page and histogram support, `facts`),
  `controls` (what can be set, as data: `spec.Control`, groups, coercion, the link);
- `layout` (how a kind of control looks, where sections go: `sidebar`, `cockpit`,
  `cockpit-docked`), `callbacks` (wiring only: one store of values per page), `app.build`;
- `backend`: a page as a backend of dash-cockpit (`~/Git/dash-cockpit`), plain mappings,
  importing nothing of it: the page one group (its controls, a checklist per facet,
  actions; in sections), each slot a view drawn by a tile that may own its chart's
  `CHART_OWN` keys (`ownable`), write-backs through `on_event`; a tile
  draws what the own app draws for the same values (tested). dash-cockpit is a test-only
  dependency (`check_backend`); the own app does not use it. What fits and what not:
  `docs/cockpit_fit.md`; example `examples/viz_demo/cockpit.py`.

Four concerns stay apart: computing (statistics, steps, compute: no UI), configuring
(controls), placing (the arrangement), drawing a control (components). What a project
supplies comes in through the description and `build(...)`: data, presets, statistics,
steps, views, renderers, the geography. A new view is a function and an entry; a new
statistic a `Statistic`; a new step a `Step` in a group; a new control a `Control`.
The wiring is tested through Dash's update endpoint (`tests/binstats_viz/test_wiring.py`).
The tests use the demo's pages (`examples/viz_demo/pages.py`, `synthetic.py`).

## Code style

- Signatures: the data, what is measured (`axis`, `value_col`) and the one argument that
  defines the statistic (`q`, `edges`, `trim`) are positional; every option with a
  default comes after `*` (keyword-only), flags always. A defining argument has a
  default only if it is the conventional value (`q=0.5`).
- KISS, explicit, functions rather than classes. Call module-qualified:
  `binstats.quantile`, `binstats.project`.
- No long return statements: a result built over more than a few lines is assigned to a
  named variable, then returned.
- Names follow Polars where a function does what Polars' does (`filter`, `remove`,
  `concat`, `quantile`, `mean`); the exceptions and their reasons are in
  `docs/histogram.md` §4.
- Docstrings are user-facing, numpy style, short and dry: a summary line of what the
  function does; an extended description only for something non-obvious; a parameter's
  meaning, options or unit in its `Parameters` entry, never its default. In `binstats`
  every parameter of a public function is documented, with the same wording for the
  recurring ones (`h`, `axis`, `by`, `weight`, `spread`, `along`, `ref`); a `Returns`
  section where the result needs describing (a table: its rows and columns); `Notes`
  (method, formulas, references); `Examples` only where they teach something.
  `binstats_viz` docstrings: a summary line, no `Returns`/`Notes`/`Examples`.
- Module docstrings: one to three lines, or none. No history of how the code came to be,
  no advertising; reasons for a design choice are fine.
- Line endings LF (`.gitattributes`).

## Follow-ups

- pandas 3: 21 tests fail (row order and dtypes); pinned below 3 until checked.
