# binstats_viz in a compute cockpit: what fits

The fit spike of 2026-11-13: can one binstats_viz page run in dash-cockpit's shell as one
group, with two independent fan-chart tiles, the map click and "Add series", and draw what
binstats_viz's own app draws? It can: **slot tiles** (each slot a tile of the page's
group), not "one tile draws the page". The backend is `binstats_viz/backend.py`; the
example `examples/viz_demo/cockpit.py`.

## The mapping

| binstats_viz | In the cockpit |
|---|---|
| a page and its controls (series, grouping, period, presets, bins, …) | one group, `"page"` |
| a facet (outside the store in the own app) | a group control: a checklist per facet and grid, every value checked at first; All / None as actions |
| a slot (map, chart, distribution, flows, weights, data) | a view; a tile draws it |
| the slot's menu of views, `view:<slot>` | a control of the tile |
| a view's own controls, `<slot>.<view>.<key>` | controls of the tile, same keys |
| a chart's own settings, `plot:<slot>:…` with "Own: …" | dropped: the cockpit's generic "Own" lets a tile set any key of its group |
| the page memo | one memo per page inside the backend (its keys already hold the selection and the series) |
| the store and its link (`?s=`, sparse) | node values; the cockpit's link (pinned by default, sparse as an option) |

The keys are binstats_viz's own, so a tile computes with `controls.coerce`,
`state.view_state` and the view's `draw`, exactly as the own app's callbacks do.

The five write-backs:

1. A click on the map: the map view's `on_event` (`state.clicked_region`) returns the
   region facet's checklist; the cockpit writes it into the group, so every tile follows.
2. A facet's All / None, Clear all: `action` controls of the group, answered by its
   `on_event`.
3. Add a series, Duplicate series i: actions; `on_event` returns the keys of
   `controls.compose`.
4. "Own: …": the cockpit's own, no hook.
5. The number of a statistic's handles: `on_event` of a `change` returns its slider
   respread (`state.spread_handles`).

## Checked

- `check_backend` passes for the four demo pages.
- Parity: for eight sets of values (fan, lines with two series and a grouping, shares
  with a moving mean, the distribution in another period, the map, a facet selection,
  a tile's own percentiles) every trace equals the figure the own app's callback draws
  (`tests/binstats_viz/test_backend.py`).
- Two fan tiles of one group diverge (their own `quantiles`); a tile that owns `by`
  groups by itself while the other tiles follow the group.
- In the browser (dash-cockpit's shell, two pages): every tile draws; a group control
  (a series' moving mean) redraws the tiles that use it; a click on the map selects the
  region for every tile and the navbar's checklist follows; Add series adds a line; a
  sparse link reproduces every tile.

## What does not fit (yet)

- **The navbar does not scroll.** A page's group has about 160 controls (four series,
  each statistic's parameters); about 30 are shown (a series' controls only while it is
  shown, `when` added by the backend), but they are longer than the window, and the
  navbar's overflow is visible: the controls below the window cannot be reached
  (dash-cockpit).
- **"Own" offers every inherited key.** A tile's settings list about 150 switches; the
  own app offered a chart five (`controls.CHART_OWN`). The cockpit has no way for a view
  to say which group keys a tile may own.
- **Sections are not drawn.** The controls' `section` (`card:<i>`, `filters`, `page`)
  is a hint the shell ignores: one flat list, where the own app has a panel per series.
- **Pinned links are long.** A page pins every key of its group (about 160 values and
  each facet's checked values): one page with five tiles gives a link of about 8,500
  characters; two pages 16,500, over dash-cockpit's limit of 16,000, so the link is
  refused ("link too long"). A sparse link of the same state has 1,700.
- **Facet counts stay in the own app.** The cockpit's options are static; the weights
  under the other filters (`update_facets`) and the chips of the active filters are not
  drawn.
- **The set-up is not lazy.** The controls depend on the histogram (its periods, the
  views it supports), so `backend(page)` loads it (lazily scanned) and checks it when the
  app is built, not on the first visit of the page.
- **Threads.** The backend computes one tile at a time (a lock): plotly builds figures
  with state that is not thread-safe. Run the app with `threaded=False` or accept the
  serialisation.
- "Add series" writes the new series' every key into the group (about 40 values), as the
  own app's store does.
- A failing view is a note "could not be computed" (the cockpit's), where the own app
  draws the error's type in the figure.
