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
| a chart's own settings, `plot:<slot>:…` with "Own: …" | the cockpit's "Own", limited to the same keys: each view's `ownable` is its slot's `controls.CHART_OWN` |
| the sidebar's sections (series, view, filters) | the controls' `section`: `Series <n>`, `View`, `Period`, `Bins`, `Filters`, one collapsible section each |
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
4. "Own: …": the cockpit's own, no hook, for the keys of the view's `ownable`.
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
- In the browser after the fixes below: the navbar scrolls to "Add series" (in View) and
  the click adds a series; the sections fold; a fan tile's settings offer "Own" for its
  four keys only, in the sections View and Period; the copied pinned link (compressed,
  about 2,100 characters) opens the same page with the same figures, and the other page
  draws too.

## Solved in dash-cockpit since the spike

- **The navbar scrolls** (it was `overflow: visible`): the controls below the window,
  "Add series" among them, can be reached.
- **"Own" offers only what a tile may own**: `View.ownable`, honoured by the settings
  drawer and by write-back. The backend gives each slot its `CHART_OWN` keys present in
  the group: the chart four or five switches (by, sa, period, ref, min_count; sa only on a
  page with seasonal adjustment), the distribution three, the map three or four, the
  others none. A key a tile may not own is written into the group.
- **Sections are drawn**: the controls of a group (navbar) and of the settings drawer
  are grouped by `section`, one collapsible section each, in first-seen order; a section
  whose controls are all hidden is hidden. The amounts page: Series 1–4, View, Period,
  Bins, Filters (Series 1 open).
- **Pinned links are compressed** when that is shorter (zlib, prefix `z.`): the example's
  two pages pin to 2,040 characters (16,518 plain; 351 sparse), within the limit of
  16,000 (tested). A link still over the limit is refused with a note, never written
  sparse instead.
- **The set-up is lazy**: `dash_cockpit.Lazy(page.name, partial(backend, page),
  page.title)`; the backend (and its histogram) is made once, on the first visit of its
  page. Copying a pinned link makes every page's backend (a pinned link needs every
  control).

## Solved in the adapter (2026-11-24)

- **A failing view shows the error's type and message**, as the own app does: the
  backend's `draw` catches the view's error, logs it and draws the own app's note figure
  ("<view>: cannot be drawn for this selection (<type>: <message>)"); a download of a
  failing view carries that figure and no table. Tested against `callbacks.draw`.
  Still needed after dash-cockpit's phase 3: its "Show error" fold-out (the traceback)
  is drawn in debug runs only, and in place of the figure; this note is drawn in every
  run.
- **Each tile describes its page by its `about`**: every slot's view `description`,
  which dash-cockpit (phase 3, 9fbaaa0) shows as the tile's (i), in "About" and under the
  tile's heading in reports. The backend has no `description`, so "About" does not
  show the text twice.

## What does not fit (yet)

- **Facet counts stay in the own app.** dash-cockpit's options and labels are static
  (`core.controls.Control.options`: pairs fixed when the backend is made; checked
  2026-11-24). The weights under the other filters (`update_facets`) and the chips of the
  active filters are not drawn. dash-cockpit would need one of:
  - a group's `options(values, context) -> {key: [(value, label), …]}`, called when the
    group's values change, that relabels the options of its checklists (the values stay
    the same, so links and coercion do not change); or
  - a control's `labels` callable of the same shape, per control.
  Either is a shell feature (navbar redraw), so it waits for dash-cockpit's hardening
  phase 3. The chips would be a display of the group's values (no write-back).
- **Slot descriptions and control help** (proposed, awaiting the owner). dash-cockpit
  shows a view's `description` and a control's `help` as an (i); binstats_viz has text
  for neither.
  - `Page.descriptions: Mapping[str, str]`: slot -> what its tile shows, added after the
    page's `about` in that slot's `description`.
  - `spec.Control.help: str`: what the control sets, passed as the cockpit control's
    `help` (the own app could show it as a tooltip, but its arrangements are frozen).
- **Threads.** The backend computes one tile at a time (a lock): plotly builds figures
  with state that is not thread-safe. Run the app with `threaded=False` or accept the
  serialisation.
- "Add series" writes the new series' every key into the group (about 40 values), as the
  own app's store does.
- A backend that fails to load draws a note on its page; its tiles say "Not available".
