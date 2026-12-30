# Memory

Gotchas, quirks and "deliberate, not a bug". Curated: rewrite entries as things change. Under about 100 lines.

- pandas 3 changes row order and dtypes: 21 tests fail, so pandas is pinned below 3.
- Arrow is off by default in Spark 3; no PySpark-4-only arguments.
- The Spark fixture (`tests/binstats/conftest.py`) starts a local session and skips without Java.
- `uv sync` fails in a worktree under `.claude/worktrees/`: the `../dash-reportbuilder` source resolves inside the worktree. Run the tests there with the main checkout's `.venv/bin/python -m pytest` (it imports the main checkout's `src/`).
- `nw.narwhalify` refuses frames of two libraries in one call; `reweight` wraps a target frame given as `ref` (`ops._held_target`) so a pandas target works with a Polars or Spark histogram.
- More numeric gotchas (Polars count dtype, NaN versus null) are in `devdocs/design/histogram.md` §7.
- kaleido's `write_images` sometimes leaves out the first picture without an error. `examples/viz_demo/gallery.py` draws a missing one again; `tests/viz/test_report_example.py` can fail for it (one image short), then run it again.
