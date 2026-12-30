# Log

Append-only. Format: `## [YYYY-MM-DD] decision|done|finding|revisit | title`.

## [2026-11-13] decision | Names follow Polars
Where a function does what Polars' does, it takes Polars' name (`filter`, `remove`, `concat`, `quantile`, `mean`, `var`, `std`, `mode`, `schema`). Exceptions and reasons: `docs/histogram.md` §4 (commit 484f734).

## [2026-11-13] finding | dash-cockpit fit
A spike checked how a binstats_viz page fits as a dash-cockpit backend: `devdocs/cockpit_fit.md` (was `docs/cockpit_fit.md`, never in the mkdocs nav).

## [2026-11-16] decision | Migrated to the toolkit conventions
Done with `/project-setup migrate` (toolkit spec §7, §8, §12). Labels: `hub: toolkit`, `kind: library`, `stage: alpha`, `naming reference: polars`. New: ROADMAP.md, `devdocs/log.md`, `devdocs/memory.md`, `devdocs/architecture.md`, `.claude/settings.json` with `autoMemoryEnabled: false`, `.python-version` 3.13 (`requires-python >=3.11` stays; owner decision 2026-11-15), `MANIFEST.in` (dev files out of the sdist).
CLAUDE.md 158 → 29 lines: the layer lists and rules went to `devdocs/architecture.md`, gotchas to `devdocs/memory.md`, the pandas 3 follow-up to ROADMAP.md. `docs/cockpit_fit.md` moved to `devdocs/` (README link fixed).
Dropped from CLAUDE.md: "report numbers, never claim an unrun check" (global "Verify before claiming"); KISS, module-qualified calls, named results, docstring rules for `binstats` and module docstrings (`rules/python.md`); LF line endings (`.gitattributes`). No auto-memory folder existed.
Not part of this migration: tooling to spec §9, including ruff `D417` (one toolkit item for all repos).

## [2026-11-16] done | Tooling baseline
Toolkit item "Tooling baseline".
- prek config from pytemplate (builtin hooks, ruff-pre-commit v0.17.5 with `ruff-check --fix` and `ruff-format`, ty).
- `uv.lock` committed (no longer ignored).
- `test` group pulls the extras `viz`, `spark`, `charts`, so `uv sync` sets up everything.
- ruff: library rules added (`B`, `C4`, `SIM`, `RUF`, `PERF`, `D417`); 220 errors fixed (177 by `--fix`), loop lambdas bind their loop variables as defaults, 3 `noqa` with reasons.
- Tests run in copies outside the repo, before (main) and after (branch): 836 passed → 836 passed.

## [2026-11-23] decision | Reweighting to external targets: one function
`reweight` takes a target table as `ref`; no separate `reweight_to`, to keep the API small (owner). Several axes: one frame over the joint cells, or a dict `{axis: frame}` of margins. `along` is optional with a target table.

## [2026-11-23] decision | Reweighting to external targets: observed share per level or pooled
Parameter `observed="level" | "pooled"`, default `"level"` (owner). Level: each level of `along` matches the target exactly. Pooled: one factor per cell from the shares over all levels, so the weights do not move the growth rate. Each level keeps its total weight.

## [2026-11-23] decision | Reweighting to external targets: fixed and time-varying targets
Both (owner). A target without an `along` column applies to every level; with one, every level of `along` must appear in it, else `reweight` raises (exact match, not as-of; the caller fills the gaps).

## [2026-11-23] decision | Reweighting to external targets: raking in scope
Several margins at once by iterative proportional fitting (owner). Stops when the largest margin share error is below `tol=1e-10`; raises after `max_iter=100` cycles.

## [2026-11-23] decision | Reweighting to external targets: weights applied, not stored
Every summed measure of a cell is multiplied by its factor, as `reweight` does. No `sum_weight` column: after the factor it equals the new `count`, and a later `reweight` would scale it again (owner).

## [2026-11-23] decision | Reweighting to external targets: no record in the frame
Polars and Spark frames have no metadata and pandas `attrs` get lost; the caller names the result (owner).

## [2026-11-23] decision | Reweighting to external targets: validation by strict
`strict=True` (default) raises when target shares do not add up to 1, a cell with weight has no target row, or a target row with share > 0 has no observed weight. `strict=False` drops those and rescales the target over the common cells, as `reweight` does with internal references (owner).

## [2026-11-23] decision | Reweighting to external targets: target form and engines
A frame in any library with the key columns of the group axes, optionally `along`, and `share`; edges match the bins exactly. Shortcut: a dict `{level: share}` for one category axis. All engines. Any target table collects the cell totals (`along` × group axes) once, documented in the docstring, so validation and raking share one code path (owner).

## [2026-11-23] done | Reweighting to external targets
`binstats.reweight` takes an external target table as `ref` (one axis, joint cells, raking over margins); commits 4d3a30c and 2bd9bc8. Check 2026-11-23: `uv run pytest -q -k reweight` 45 passed; `docs/histogram.md` describes target tables. Consumer: corp-labour item "Coverage and reweighting".

## [2026-11-24] decision | binstats_viz's own arrangements are frozen
binstats_viz's own arrangements (`sidebar`, `cockpit`, `cockpit-docked`) are frozen: they get no new shell features (owner). They are retired once `binstats_viz.backend` covers corp-labour's 10 dashboard pages in dash-cockpit. New shell features go to dash-cockpit; the adapter stays thin.
Why: the toolkit vision "generic core, thin adapters; dash-cockpit standardises the dashboard".
Rejected: keep both shells growing, because that builds every shell feature twice.
Revisit if dash-cockpit cannot reach production, since corp-labour's packed dashboard then still needs the own app.

## [2026-12-08] decision | binstats.charts stays; binstats is self-contained
`binstats.charts` stays in binstats, with `plot_<kind>` and `<kind>_table` (owner). The same charts also exist in the owner's plotting library since 2026-11-25; that duplicate is accepted. binstats refers to no other library of the owner: no import, no mention in code, docs or repo notes.
Rejected: return only the tables and delete `plot_<kind>`, because binstats must be usable alone.
Check 2026-12-08: a case-insensitive search of the tracked files for the organisation's short name finds nothing.

## [2026-12-08] decision | The viewer is the subpackage binstats.viz, by a hard cut
The viewer moved from the top-level package of its own to `binstats.viz` (owner), so the distribution installs one import name. No alias for the old name: binstats is alpha and not yet on PyPI, and a published name is costly to change.
The viewer reaches its parent package relatively through `viz/_core.py` and still calls it as `binstats.<name>`, so the rule "relative imports only" holds for the whole package.
Rejected: a second distribution for the viewer, because it doubles the release work for one maintainer.
Checks 2026-12-08: `uv run pytest -q` 866 passed before, 868 after (new: `import binstats` imports neither the viewer nor Dash; `_core` in the generic test); `uv run ty check` 582 errors before and after; the wheel's `top_level.txt` lists `binstats` only and holds `binstats/viz/assets/style.css`; `mkdocs build --strict` exits 0; the demo app builds and serves `/assets/style.css` (200). Not checked: the demo in a real browser.
The same change reformats the 31 changed Python files with `ruff format` (88 columns; the Stop hook runs the repo's prek hooks on changed files), so the move and the reformat are one diff. Two `noqa` comments that the reformat displaced are restored (`callbacks.py` with `fmt: skip`, `comparers.py`). After it: 868 passed, `ruff check` passes, 582 ty errors.

## [2026-12-08] done | Viewer as a subpackage
`src/binstats_viz` moved to `src/binstats/viz` (18 files, 7,261 lines), with tests, examples, docs, `pyproject.toml` and CLAUDE.md. Check 2026-12-08: the wheel's `top_level.txt` lists `binstats` only; `import binstats` imports neither the viewer nor Dash (tested); `uv run pytest -q` 869 passed.
Consumers updated in the same session, each in its own repo: corp-labour (8 Python files, CLAUDE.md, `devdocs/architecture.md`, `devdocs/memory.md`; `tests/dashboard` 189 passed), the toolkit wiki (3 tool pages), devstubs `pack.py` (leaves out `src/binstats/viz`; the pack lists 59 files, none of the viewer). Left as they are: dated design notes and logs, and corp-labour's ROADMAP.md (2 mentions).
Not checked: the demo in a real browser.

## [2026-12-08] done | pandas 3
The pin is `pandas>=2.2`; the lock holds pandas 3.1.2. Check 2026-12-08: `uv run pytest -q` 869 passed on pandas 3.1.2, and `uv run --with 'pandas<3' pytest -q` 869 passed on pandas 2.3.3.
Before: 24 failed on pandas 3, all in the engine-parity tests. Causes: the tests found string columns by `dtype == object`, and `quantile_shape`, `quantile_ratios` and `share_between` returned object-typed column labels after a pivot. The fix is in `_native.output`, with the regression test `test_pandas_results_label_columns_as_pandas_does`.

## [2026-12-08] done | ty errors
Check 2026-12-08: `uv run ty check` passes (582 errors before). No rule is switched off. 9 `ty: ignore` comments, all in the viewer and each with its reason (7 Polars, 1 pandas, 1 numpy stubs); 134 `cast` calls, most of them the pattern of `reweight` (a decorated function casts its Narwhals frame once). New helpers: `_native.frame_of`, `_axes.kind_of`, `charts._common.merged` and the type `Curves`, typed accessors in `viz/spec.py`. The four `prep_<kind>_plot` functions annotate `h` as a frame of any engine.
The same change formats all of `src` and `tests` with `ruff format`, so the diff holds format changes in files with no other change.

## [2026-12-08] decision | CI does not install dash-cockpit
dash-cockpit moves from the group `test` to its own group `cockpit` (owner); `dev` includes it, so `uv sync` on the developer's machine is unchanged. CI syncs with `--frozen --no-default-groups` and runs `uv run --no-sync`, because the lock names the path source `../dash-cockpit` and uv reads it for any sync that is not frozen. The 3 test modules that need dash-cockpit (30 tests) skip on CI.
Rejected: check out the sibling repos in CI (binstats' CI would fail when dash-cockpit's main fails); git URL sources (the local checkouts would no longer be editable).
Also: the group `lint` (ruff, prek, ty) for the type-check job, and `binstats[charts]` in the group `doc`, since the gallery's examples draw with matplotlib.

## [2026-12-08] done | CI green
Test, Docs and Checks pass on GitHub for main at commit ce1f83c (runs 48041112695, 48041112767, 48041112690). Test: 5 jobs, Python 3.11 to 3.14 on pandas 3 and Python 3.11 on pandas 2. Checks: `prek` and `typecheck`. Before: all three failed at 887005f (path source `../dash-cockpit` not found; end-of-file fixer, ruff format, ty).
CI installs without dash-cockpit, so the 3 test modules that need it (30 tests) run on the developer's machine only.

## [2026-12-08] decision | The first release is 0.0.1
The first release on PyPI gets the version 0.0.1, tag `v0.0.1` (owner). Rejected: 0.1.0, the proposal that matched the fallback version.

## [2026-12-08] decision | The package metadata names the author without an e-mail
`authors` and `maintainers` in `pyproject.toml` hold the name only (owner), since PyPI shows the metadata publicly.

## [2026-12-08] decision | No trial upload to TestPyPI
The first release goes to PyPI without a trial on TestPyPI (owner). The local sdist and wheel pass `twine check`. Risk accepted: a fault that shows only on upload or install costs the version number 0.0.1, and the fix is released as 0.0.2.

## [2026-12-08] done | First release on PyPI
binstats 0.0.1 is on PyPI: the owner published the GitHub release `v0.0.1` on commit 9a47e6d, and `publish.yml` uploaded by trusted publishing (run 48149033699, all steps passed). PyPI lists `binstats-0.0.1-py3-none-any.whl` and `binstats-0.0.1.tar.gz`, author by name, no e-mail.
Check 2026-12-08: `uv pip install binstats` from pypi.org in a fresh Python 3.13 environment installs 0.0.1 (with pandas 3.1.2); `import binstats` works, exposes 71 public names and imports neither Dash nor the viewer.
Before the release: sdist trimmed in `MANIFEST.in`, metadata completed, CHANGELOG section `[0.0.1]`. Not done: the docs site, which returns 404 until GitHub Pages is switched on (roadmap item "Docs site online").

## [2026-12-29] decision | dash-cockpit comes from PyPI
dash-cockpit 0.0.1 is on PyPI, so binstats takes it from there instead of the path `../dash-cockpit` (owner). It moves to the group `test`, so CI runs `test_backend.py` and `test_cockpit_example.py`. This replaces the main point of "CI does not install dash-cockpit" (2026-12-08).
`../dash-reportbuilder` stays a path source in the group `cockpit`: it is not on PyPI, and dash-cockpit's extra `report` needs it. CI keeps `--frozen --no-default-groups` and skips `test_report_example.py`.
Consequence: local changes in `~/Git/dash-cockpit` reach binstats only after a release.
Revisit if dash-reportbuilder is published: then drop the path source and the group `cockpit`.
Checks 2026-12-29, dash-cockpit 0.0.1: all tests in four runs, 869 passed; with the group `test` only, `tests/viz` and `test_smoke.py` 222 passed, 1 skipped (the report). CI itself has not run.

## [2026-12-29] done | The extra viz installs pyarrow
The README's viewer example failed on a clean install of 0.0.1: pandas 3 stores text as `str`, and `polars.from_pandas` needs pyarrow for it (`viz/data.py`). The tests did not see it, because the group `test` holds pyarrow. pyarrow is now in the extra `viz`; `test_the_viz_extra_installs_pyarrow` guards it (seen failing before the change).
Check 2026-12-29: a wheel built from this checkout, installed as `binstats[viz]` in a fresh Python 3.13 environment, runs the README's examples and serves the app. On PyPI only with the next release.

## [2026-12-29] done | Documentation of the viewer
New pages: `docs/index.md` (home), `docs/viewer.md` (guide, every setting), `docs/views.md` (45 views with a picture and what each needs), `docs/reference/` (functions, from the docstrings). The three design notes stay, under "Design". The pictures are committed (`docs/images/views`, 820 KB), since the Docs workflow has no Chrome; `examples/viz_demo/gallery.py` draws them anew.
`tests/viz/test_docs.py` runs the code of the guide and the home page, and fails if a view, setting, statistic or public function is missing (seen failing on five gaps made on purpose).

## [2026-12-29] decision | Examples on neutral themes
The demo, the examples, the benchmark, the docstrings and the documentation no longer use growth rates with a spike at zero, amount classes, size classes, or stayers, movers, entries and exits: their themes and bins looked like an internal project of the owner (owner). New: train delays in minutes, bike rides in km, power output by source, temperatures. Rejected: changing the bins of the picture "Ridges over time" only. Not changed: the axis names and golden files of `tests/binstats`, and what 0.0.1 and the git history already published.

## [2026-12-29] finding | Two viewer faults found by writing the documentation
Boxplot: the boxes of several groups lay at the same place, so one was visible (`figures.boxes` gave no `x`). Grid: edges given as whole numbers failed on selection with Polars 2 (`is_in`); `Grid` now holds floats. Both have a regression test, seen failing before the fix.

## [2026-12-29] finding | Two more viewer faults, hidden by percent data
Ridges over time: failed when the drawn range ended at the edge of an open outer bin, which is the default range (`compute._points` now keeps half a step away). Share charts: bins were named in percent on every axis (`compute.shares_table` now reads the page's format). Both have a regression test, seen failing before the fix.

## [2026-12-29] done | Saved figures know the unit of the distribution's axis
Renderers get the distribution's number format as `axisformat` (`export.FRAME`, set in `callbacks.py`), next to `yformat`. Before, a fan, shares, heatmap or ridge figure of an axis not in percent was drawn in percent. A renderer that passes its settings on unchanged must drop or read the new key. A cockpit's own download does not carry it.

## [2026-12-29] decision | The plotly charts belong to `binstats.charts`
The plotly versions of the fan, shares, heatmap and ridges moved from `viz/figures.py` to `binstats.charts` as `plotly_<kind>`, next to `plot_<kind>` (matplotlib); both take the same mapping or table. `binstats.viz` is the Dash viewer and draws with them; the drawings only the viewer needs (maps, flows, waterfalls, lines) stay in `viz/figures.py` (owner). Rejected: `charts.plotly.plot_<kind>` (says plot twice, a module named like the library), `backend="plotly"` (other return type and options), a package of its own (another release to keep in step; the split is mostly a move later). Promise: same table, same meaning; not the same options or look. Revisit if someone needs the charts without histograms, or when they are merged with a house-style copy.

## [2026-12-29] done | Faults found by the review of the package
Four review agents and an own check. Core and viewer faults fixed, each with a regression test in `tests/binstats/test_review_faults.py` and `tests/viz/test_review_faults.py`, seen failing on the old code; the list is in `CHANGELOG.md` (0.0.2). References in months match by month where each month has one date, one rule for core and viewer (`_axes.references`); weekly data match by day. `polarization` evaluates both sides' edges and counts weight where the reference has none.

## [2026-12-29] decision | One structure for the documentation
Home, get started, concepts, how-to, viewer, reference (owner). Each page has one purpose; the design notes moved to `devdocs/design/`; train delays are the one dataset, except for the contributions page of the viewer guide (power output) and the pictures of the views (the demo). The code of every page runs in the tests. Rejected: keeping the design notes in the user docs (they explain why, not how).

## [2026-12-29] decision | dash-reportbuilder is no dependency group any more
Its path source broke `uv sync` in a fresh clone. The Word report of the demo needs it installed by hand (`examples/viz_demo/report.py`). Revisit when it is on PyPI.

## [2026-12-29] decision | A Spark session that does not start fails in CI
CI skipped 299 tests per job without a sign. CI installs Java 17 and the fixture raises when `CI` is set; on Python 3.14 the Spark tests skip, since pyspark 3.5.4 does not support it.

## [2026-12-29] decision | No viewer statistic moves to the core
Considered: a truncated mean (`mean_between`), the distribution core, a group split (`contributions`). None moves (owner). The truncated mean is a chain, `h.pipe(filter, x=slice(a, b)).pipe(mean, "x")`; the core is a method of its own with several choices (smoothing, width, floor); the split of a change is `decompose_growth` and `decompose_mean`. No `truncate` either: it would be `filter`, and Polars uses the name for dates. Of the planned step on the viewer, only the split of `compute.py` remains; general one-period charts in `binstats.charts` and maps as an optional module wait for a need. Revisit if per-group limits are needed: `filter` could take a table of limits, as `cdf` takes its points.

## [2026-12-29] done | `viz/compute.py` split by topic
Now a package of five files (`_base`, `_series`, `_distribution`, `_decompositions`, `_regions`); `compute.<name>` stays as it was, and every function is unchanged (AST compared). `_band_edges` is `band_edges`, since the tests use it.

## [2026-12-29] decision | The charts take the histogram, their tables are internal
`charts.plot_<kind>(h, axis, ...)` and `plotly_<kind>` compute and draw. `binstats.prep_<kind>_plot` and `charts.<kind>_table` are no longer public (owner: with an export from the figure, nobody needs to write the tables). Rejected: renaming `prep_<kind>_plot` to `<kind>_table`, a better name for something nobody calls. Side effect: `percent` is False by default in every chart, since a chart of a histogram has one `percent`. Revisit if someone needs the table to draw a chart with another tool and `to_arrays` is not enough.

## [2026-12-29] decision | A house style draws the numbers itself
`charts.drawn_with(kind, draw)` hands the numbers of the statistic to another function; it replaces the parameter `subplots` of `plot_<kind>`. The viewer's renderers get the same numbers (`viz.Drawing`). Why: a figure export of a house style works on what its own functions draw; tested, it exported all four charts drawn that way, and only the fan of the charts binstats draws (the owner asked to align with such functions; the form is a proposal). Rejected: adapting the colours and labels of binstats' own charts to one export, because binstats stays generic.

## [2026-12-29] decision | Smaller public API in 0.0.2
Breaking, while the package is alpha (proposed to the owner, no objection). `export` is `to_arrays` (it had the name of its module). Removed: `whiskers` (`boxplot` takes `k`), `fixed_composition_quantile` (`reweight`, then `quantile`), `quantile_edges` (one caller, moved there), `axes` and `measures` (internal). `binstats.viz` exports what a page needs, plus `Renderers`, `Drawing` and `key_columns`. Rejected: deprecated aliases, since 0.0.1 is three weeks old. Revisit if a user of 0.0.1 reports a need.

## [2026-12-30] revisit | mplchartkit draws the charts, matplotlib and plotly
Replaces "binstats.charts stays; binstats is self-contained" (2026-12-08) for the drawing. `plot_<kind>` and `plotly_<kind>` compute, lay out and call `mplchartkit` and `mplchartkit.plotly`; the statistics, the tables and the functions stay (owner: move before 0.0.2 is released; then "move everything to the kit"). The viewer's contributions, waterfall, ridges and boxes are drawn by the kit too. Why: the drawing is then kept in one library. binstats may name mplchartkit, no other library of the owner.
Rejected: the live charts as exports of the matplotlib ones (`mplchartkit.to_plotly`). It was built and worked with the published 0.0.1, but needed repairs after each export and drew up to six times slower; the owner chose to switch to `mplchartkit.plotly` before the commit, although 0.0.2 then waits for the kit's next release. Rejected: import the kit with `binstats.charts`, because a house style (`drawn_with`) runs without it.
Still in plotly directly, because the kit has no function for them: lines and steps, scatter, plain bars and histograms, heatmaps of any value (the kit's shows positive shares of bins only), the matrix of flows, coloured maps, Sankey, tables. Revisit if the kit gets such a function.
Dropped, without a user in the repo or its projects: `colorbar_ends`, `front`, `baseline_properties`, tables as input of the charts.
mplchartkit comes from the path `../mplchartkit` until its release with `mplchartkit.plotly`. No release of binstats and no push before that: CI cannot install it.
