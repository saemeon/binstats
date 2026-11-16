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
