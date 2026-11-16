# binstats

hub: toolkit
kind: library
stage: alpha
naming reference: polars (boost-histogram for `project`, `rebin`)

Two packages in `src/`: `binstats`, statistics on binned distributions on any engine (pandas, Polars, PySpark), and `binstats_viz`, its Dash viewer. User docs: `docs/histogram.md` (the object, API, design and reasons), `docs/histogram_api.md`, `docs/binstats_viz_composition.md`.

## Commands
- Setup: `uv sync` (the `test` group pulls the extras `viz`, `spark`, `charts`)
- Tests: `uv run pytest -q`; Spark tests need Java and `PYSPARK_PYTHON=.venv/bin/python`, else they skip.
- Lint: `uv run prek run --all-files` (ruff, ruff-format, ty)
- Viewer demo: `examples/viz_demo/` (`cockpit.py`: two pages in dash-cockpit; `report.py`: their Word report, headless)
- Benchmarks: `benchmarks/operations.py`

## Facts
- Read `devdocs/memory.md` before larger tasks. Layers and rules: `devdocs/architecture.md`.
- Names follow Polars where a function does what Polars' does; the exceptions and reasons are in `docs/histogram.md` §4.
- Every public function that returns a table returns it in the input's library and mode (`_native.output`). Narwhals is used inside the package only.
- The package uses relative imports only and never its own module name: it is re-exported as `snb_nets.binstats` (devstubs).
- Spark: nothing may trigger a computation implicitly; collect only histogram-sized results. Code must run on Spark 3 (`pyspark==3.5.4`).
- `binstats` holds statistical concepts and methods only; indices with a subject-matter meaning belong to the analyses that use them.
- `binstats_viz` is generic and `import binstats_viz` does not import Dash (both tested). Its docstrings: a summary line only, no `Returns`/`Notes`/`Examples`.
- pandas is pinned below 3 (ROADMAP item).
- `../dash-cockpit` and `../dash-reportbuilder` are editable `[tool.uv.sources]`; dash-cockpit is test-only (the backend's tests skip without it). In a worktree these relative paths do not resolve.
- Comment- or docstring-only change: check that the AST of each changed file, docstrings removed, is unchanged.
- Python floor `>=3.11` for users; development runs on 3.13 (`.python-version`). `MANIFEST.in` keeps the dev files out of the sdist.
- The viewer is UI: check UI changes in a real browser (`examples/viz_demo`).
