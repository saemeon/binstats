# Roadmap
Statistics on binned distributions on any engine, and their Dash viewer.

## In progress
## Todo
- [ ] [Release 0.0.2](#release-002) (owner)
- [ ] [Docs site online](#docs-site-online) (owner)
## Review
## Ideas
- Uncertainty of binned statistics (`devdocs/design/histogram.md` §9, not built yet); after the first release
- Viewer: `compute._date(period)` runs with an empty period when a page has a time axis but no period is chosen (`pd.Timestamp("")` is NaT); found while typing, behaviour not changed
- Viewer: `spec.validate` does not check that a `Reference` has the field its kind needs (`axis`, `card`, `offset`); found while typing
- Viewer: `state.selection_after` can return None for a checklist; found while typing

## Topics

### After the first release
binstats 0.0.1 is on PyPI since 2026-12-08 (`devdocs/log.md`).

#### Release 0.0.2
done when: `pip install "binstats[charts]"` from PyPI gives 0.0.2 with mplchartkit
- Blocked by: a release of mplchartkit with `mplchartkit.plotly` (0.0.1 does not have it). Then remove `[tool.uv.sources]` in `pyproject.toml`, require that version in the extras and run `uv lock`; only then push.
- Redraw the pictures of the views (`examples/viz_demo/gallery.py`) and set the date in `CHANGELOG.md`.

#### Docs site online
done when: https://saemeon.github.io/binstats/ returns the documentation (owner)
- Q: Switch on GitHub Pages for the repository, from the branch `documentation`.
  - why: the PyPI page and `mkdocs.yml` link to https://saemeon.github.io/binstats/, which returns 404 (checked 2026-12-08). The Docs workflow deploys to the branch `documentation`, but Pages is not switched on. It is a repository setting.
  - options: done | later | drop
- The Docs workflow sets the default version `latest` only on a tag `v*`; check after the switch that the root URL redirects.
