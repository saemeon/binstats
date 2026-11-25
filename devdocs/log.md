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
