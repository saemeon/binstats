# Roadmap
Statistics on binned distributions on any engine, and their Dash viewer.

## In progress
## Todo
- [ ] [First release on PyPI](#first-release-on-pypi) (owner)
## Review
## Ideas
- Uncertainty of binned statistics (`docs/histogram.md` §9, not built yet); after the first release
- Viewer: `compute._date(period)` runs with an empty period when a page has a time axis but no period is chosen (`pd.Timestamp("")` is NaT); found while typing, behaviour not changed
- Viewer: `spec.validate` does not check that a `Reference` has the field its kind needs (`axis`, `card`, `offset`); found while typing
- Viewer: `state.selection_after` can return None for a checklist; found while typing

## Topics

### First release
Goal (owner, 2026-12-08): publish a first version of binstats on PyPI; clean up first, then release. The items run in this order, one after the other, because they change the same files.

#### First release on PyPI
done when: `pip install binstats` in a fresh environment installs the released version from PyPI and `import binstats` works (owner)
- [x] sdist holds only what a user needs (`MANIFEST.in`): source, tests, docs, examples, `mkdocs.yml`, README, CHANGELOG, CONTRIBUTING, LICENSE
- [x] metadata: `keywords`, the classifier "Development Status :: 3 - Alpha", Documentation and Changelog URLs
- [x] CHANGELOG: the release section `[0.0.1]`; its date is 2026-12-08 and must match the day of the release
- [ ] trial upload to TestPyPI and install from there
- The first release is 0.0.1, tag `v0.0.1` (owner, 2026-12-08). The author's name stays in the metadata, the e-mail does not (owner, 2026-12-08).
- Check 2026-12-08: `uv build` gives an sdist without development files and a wheel with `top_level.txt` = `binstats`, 41 package files and `viz/assets/style.css`; `twine check` passes for both. Without a tag the build is named `0.1.0.post26`.
- Q: Switch on GitHub Pages for the repository, from the branch `documentation`.
  - why: the metadata and `mkdocs.yml` link to https://saemeon.github.io/binstats/, which returns 404 (checked 2026-12-08). The Docs workflow deploys to the branch `documentation`, but Pages is not switched on. It is a repository setting.
  - options: done | later | drop
- Q: Set up the trusted publisher on PyPI (project `binstats`, repository `saemeon/binstats`, workflow `publish.yml`, environment `pypi`).
  - why: `publish.yml` publishes without a token; PyPI must know the workflow before the first release. Only the owner can log in. The `pypi` environment on GitHub exists since 2026-12-08.
  - options: done | later | drop
- Q: Publish the GitHub release with the tag `v0.0.1`, which triggers `publish.yml`.
  - why: publishing to PyPI cannot be undone; a version number can be used once
  - options: done | later | drop
- The name `binstats` is free on PyPI (checked 2026-12-08: HTTP 404).
