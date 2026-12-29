# binstats

hub: toolkit
kind: library
stage: alpha
naming reference: polars (boost-histogram for `project`, `rebin`)

One package in `src/`: `binstats`, statistics on binned distributions on any engine (pandas, Polars, PySpark), with the subpackage `binstats.viz`, its Dash viewer, and `binstats.charts`, the charts over time from one table, with matplotlib (`plot_<kind>`) and plotly (`plotly_<kind>`). User docs: `docs/histogram.md` (the object, API, design and reasons), `docs/histogram_api.md`, `docs/viz_composition.md`; the viewer's guide `docs/viewer.md` and gallery `docs/views.md` (pictures: `uv run python examples/viz_demo/gallery.py`, after a change to a view).

## Commands
- Setup: `uv sync` (the `test` group pulls dash-cockpit and the extras `viz`, `spark`, `charts`; the `cockpit` group pulls dash-reportbuilder)
- Tests: `uv run pytest -q`; Spark tests need Java and `PYSPARK_PYTHON=.venv/bin/python`, else they skip.
- Lint: `uv run prek run --all-files` (ruff, ruff-format, ty)
- Viewer demo: `examples/viz_demo/` (`cockpit.py`: two pages in dash-cockpit; `report.py`: their Word report, headless)
- Benchmarks: `benchmarks/operations.py`

## Facts
- Read `devdocs/memory.md` before larger tasks. Layers and rules: `devdocs/architecture.md`.
- Names follow Polars where a function does what Polars' does; the exceptions and reasons are in `docs/histogram.md` §4.
- Every public function that returns a table returns it in the input's library and mode (`_native.output`). Narwhals is used inside the package only.
- The package uses relative imports only and never its own module name: it is re-exported under another package name (devstubs).
- Spark: nothing may trigger a computation implicitly; collect only histogram-sized results. Code must run on Spark 3 (`pyspark==3.5.4`).
- `binstats` holds statistical concepts and methods only; indices with a subject-matter meaning belong to the analyses that use them.
- `binstats.viz` is generic and `import binstats.viz` does not import Dash; `import binstats` imports neither the viewer nor Dash (all tested). The viewer reaches the parent package through `viz/_core.py` and calls it as `binstats.<name>`. Its docstrings: a summary line only, no `Returns`/`Notes`/`Examples`.
- pandas 2.2 and pandas 3 are both supported; the lock holds pandas 3. Tests that compare strings accept `object` and `str` columns.
- dash-cockpit comes from PyPI, in the group `test`. `../dash-reportbuilder` (not on PyPI) is an editable `[tool.uv.sources]`, only for the demo's Word report, in the group `cockpit` that CI does not install (the report test skips there; CI syncs with `--frozen --no-default-groups`). In a worktree this relative path does not resolve.
- Comment- or docstring-only change: check that the AST of each changed file, docstrings removed, is unchanged.
- Python floor `>=3.11` for users; development runs on 3.13 (`.python-version`). `MANIFEST.in` keeps the dev files out of the sdist.
- The viewer is UI: check UI changes in a real browser (`examples/viz_demo`).
