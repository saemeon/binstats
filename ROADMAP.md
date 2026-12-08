# Roadmap
Statistics on binned distributions on any engine, and their Dash viewer.

## In progress
## Todo
- [ ] [First release on PyPI](#first-release-on-pypi) (owner)
## Review
- [ ] [CI green](#ci-green)
## Ideas
- Uncertainty of binned statistics (`docs/histogram.md` §9, not built yet); after the first release
- Viewer: `compute._date(period)` runs with an empty period when a page has a time axis but no period is chosen (`pd.Timestamp("")` is NaT); found while typing, behaviour not changed
- Viewer: `spec.validate` does not check that a `Reference` has the field its kind needs (`axis`, `card`, `offset`); found while typing
- Viewer: `state.selection_after` can return None for a checklist; found while typing

## Topics

### First release
Goal (owner, 2026-12-08): publish a first version of binstats on PyPI; clean up first, then release. The items run in this order, one after the other, because they change the same files.

#### CI green
done when: the workflows Test, Docs and Checks pass on GitHub for main
- [x] run the tests on pandas 2 and on pandas 3 in CI
- [x] CI installs without dash-cockpit (owner, 2026-12-08): own dependency group `cockpit`, CI syncs with `--frozen --no-default-groups`
- [x] end-of-file fixer, ruff format (also `benchmarks/operations.py` and the Python blocks of `docs/histogram_api.md`) and ty pass
- [ ] push, then read the three workflow results on GitHub (this session does not push)
- Check 2026-12-08, in a copy of the tree with no sibling repos: the old `uv sync --group test` fails as on GitHub; the new commands give `ty check` passed, 839 passed and 3 skipped on pandas 3.1.2, the same on pandas 2.3.3, and `mkdocs build --strict` exit 0 with the `doc` group only. In the repo: `prek run --all-files` passes, 869 passed.
- The Checks job `prek` skips the ty hook (`SKIP: ty`); the job `typecheck` runs it.

#### First release on PyPI
done when: `pip install binstats` in a fresh environment installs the released version from PyPI and `import binstats` works (owner)
- [ ] sdist holds only what a user needs: today it also ships `.vscode`, `.github`, `.copier-answers.yml`, `.pre-commit-config.yaml`, `uv.lock` and `benchmarks`
- [ ] metadata: `keywords`, a development-status classifier, a Documentation URL
- [ ] CHANGELOG: turn `[Unreleased]` into the release section
- [ ] trial upload to TestPyPI and install from there
- Q: Which version number does the first release get?
  - why: the build reports `0.1.0.post25` from the fallback, since the repository has no tag; the tag sets the number
  - options: 0.1.0 | 0.0.1
  - proposed: 0.1.0
- Q: Does the author e-mail stay in the package metadata?
  - why: PyPI shows it publicly on the project page
  - options: keep it | name only
  - proposed: keep it
- Q: Set up the trusted publisher on PyPI (project `binstats`, repository `saemeon/binstats`, workflow `publish.yml`, environment `pypi`) and the `pypi` environment on GitHub.
  - why: `publish.yml` publishes without a token; PyPI must know the workflow before the first release. Only the owner can log in.
  - options: done | later | drop
- Q: Publish the GitHub release that triggers `publish.yml`.
  - why: publishing to PyPI cannot be undone; a version number can be used once
  - options: done | later | drop
- The name `binstats` is free on PyPI (checked 2026-12-08: HTTP 404). A trial build passes `twine check`.
