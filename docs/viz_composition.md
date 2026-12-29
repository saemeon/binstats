# binstats.viz: composing series (cards, steps, comparers, levels, the store)

A design note for `src/binstats/viz/`. It describes how a user composes what the
charts show, and which parts a project can replace.

## The concepts

A **series** is a composition: a histogram selected and transformed, then a statistic,
then the statistic's table transformed, then compared with a reference:

    histogram ─(facets)→ population ─(pre-steps)→ histogram ─(statistic, grouping, weight)→ table ─(post-steps)→ series ─(comparer, reference)→ series

- **Facets** select the population for the whole page: which units count.
- **Pre-steps** transform the histogram for one card: keep the values within a
  statistic's region (the core, a fixed range, the untrimmed part), keep some values of
  a facet (a population of the card's own; an interval facet on its first grid),
  reweight to a fixed composition. `Step(stage="pre")`: `apply(h, context) -> h`. A
  pre-step works per group of the grouping the view computes by, and per period; one
  that needs every period says so (`Step.history`), the others run on the one period a
  view of one period shows.
- A **statistic** reduces each group's distribution to a value (`Statistic`), with its
  parameters as controls, weighed by the page's weight or the card's (`Card.weight`,
  offered from `Distribution.weights`: e.g. an distance-weighted median).
- **Post-steps** transform the statistic's table: seasonal adjustment, a moving mean
  over the calendar (a missing period leaves its windows empty).
  `Step(stage="post")`: `apply(table, context) -> table`; a step may change the unit
  (`Step.unit`, fixed or from the unit before).
- A **comparer** (`Comparer`) sets the series against a **reference** (`Reference`):
  another card's series (one method against another: mean − median, weekdays against
  weekends), a group along a facet (all groups pooled, the other groups, one group:
  `binstats.pair` gives the reference's histogram, and the same statistic, steps and
  weight are computed on it), or a period (earlier by one of `TimeAxis.refs`, the first).
  The operation is the comparer: a difference, a ratio less one, a log ratio, an index.
  A change since the reference period is a difference with an earlier period, a growth
  rate a ratio, an index an index on the first period: one concept for every
  comparison.
- A **card** composes one or more statistics with their parameters, a weight, a
  grouping, pre- and post-steps with theirs, and a comparison (`spec.Card`). The sidebar
  holds up to `cards` of them; each chosen statistic of each card is a series. A page
  may describe its first cards (`Distribution.cards`).

## A chart's and a card's own settings

The page's settings (grouping, seasonal adjustment, month, reference period, smallest
weight) are the defaults. A chart may set some of them itself (`controls.CHART_OWN`:
those its views use; a map is grouped by its regions), a card its grouping: each a
switch "Own: …" and a copy of the page's control, in force while the switch is on, the
copy starting from the page's value when it is switched on (`levels.overrides`). A
chart's state is the page's settings with the chart's own over them
(`state.view_state(slot=...)`); a card is resolved on top (`state.cascade`): its own
grouping or the chart's, the seasonal adjustment added to its post-steps
(`steps.SEASONAL`), and its group comparison's facet added to its grouping
(`comparers.grouped`, the one place a card's effective grouping is decided).

Two merges of dicts, no generic machinery: an earlier version had any number of
levels (a `ChainMap`, scopes and combination rules per control); only the chart's
settings and the card's grouping were used, so it was cut.

## What `build` takes

| Argument | Default | Entry |
|---|---|---|
| `views` | `views.VIEWS` | slot → key → `View` |
| `steps` | `steps.GROUPS` | name → `Page -> {key: Step}` |
| `statistics` | `statistics.standard()` | key → `Statistic` (then the page's own, `Distribution.statistics`) |
| `cards` | 4 | the most cards |
| `arrangement` | `"sidebar"` | where the sections of controls go (`layout.ARRANGEMENTS`: `sidebar`, `cockpit`, `cockpit-docked`) |

The control groups (`controls.GROUPS`), the kinds of control (`layout.COMPONENTS`), the
comparers (`comparers.COMPARERS`) and the cascade are the modules' own: replaceable by
editing them, not passed to `build` (no project replaced them). Steps apply in the
order of their registry (pre: population, region, reweighting; post: seasonal
adjustment, moving mean), then the comparison.

## The state is data; keys and redraws

A page's values live in one store (`dcc.Store`): every control's value, coerced (the
store, the link and the state hold one representation; a component converts at its
edge, `controls.to_component`), and the keys the last change touched. One callback keeps
it in step (`callbacks.sync`): a control's change writes it; adding (a card at its first
values) or duplicating a card, a switch "Own: …" (its copy starts from the page's value)
and the number of a slider's handles write it and the controls shown. Every other
callback reads the store, never the components: a control's component may be drawn
anywhere, or only while it is open. "Link to this view" carries the values that differ
from the defaults and the facets that are not all checked (`?s=`); opening it draws the
page at them, coerced (a link of another version takes the defaults where it does not
fit). The address bar is not rewritten on every change.

Every control's key is built and read in one module, `keys` (a card's controls
`card:<i>:…`, a statistic's or step's own `card:<i>:stat:<s>:…`, `card:<i>:step:<s>:…`,
a chart's own setting `plot:<slot>:…`, a view's own `<slot>.<view>.<key>`,
`view:<slot>`, `grid:<axis>`, `preset:<key>`). What a change redraws follows from the
key (`keys.redraws`): a chart's own settings that chart, anything else every chart; a
grid or a preset the facets' weights too. The slots of a page share one memo of their
results (`data.remember`, locked; a card's result keyed with every card that is on):
one change, one selection, one set of series; every view takes the cards through
`ViewState` (`series`, `by_group`, `regional`, `card_series`).

## The interface

- Controls sit in sections: `page`, `filters`, `plot:<slot>` (a chart's: its view, the
  view's own controls, its "Own: …" settings), `card:<i>`. An arrangement places them:
  - `sidebar`: every section in the sidebar, a chart's folded;
  - `cockpit` (after `dash-cockpit`): a slim sidebar (the page's settings, the series
    listed, the filters), every chart in a frame with a ⚙, and one panel that shows the
    settings opened, a chart's or a series', drawn from the store when opened;
    `cockpit-docked`: the panel beside the charts.
- Card *i*: its statistics (a multi-select), each chosen statistic's parameters, its
  weight, its own grouping, its pre- and post-steps, each chosen
  step's parameters, what it is compared with and how. A control may have several
  conditions (all hold), or a condition on any of several controls (a frozenset of keys).
- "Add a series" shows the next card; "Duplicate" copies a card's values into the next
  free one; a card's switch removes it. The sync callback writes the store and the
  controls shown. The panel of the cockpit is drawn anew when the store holds values it
  does not show, and closed when its series is switched off.
- The reference period (`TimeAxis.refs`) is one control, the page's or a chart's own:
  the decompositions, distances and changes of the distribution compare with it, and so
  does a card compared with "the reference period".

## Views and cards

- Views that draw several series (lines, one chart per group, bars by group, by
  percentile, the marks on the distribution) draw every card's statistics.
- "Contributions by group" shows each group's part of the shown card's statistic per
  period: of its level, where the statistic is a sum over groups (`Statistic.split`: a
  ratio of sums such as the growth of a count, a mean from stored sums, a share, a total:
  exact), or of its change since the reference period (`Statistic.decompose`: each
  group's composition and within parts; or, for a statistic that only splits, its
  part now less its part then). The view checks the parts' sum against the statistic
  and says how far apart they are where they do not add up. Contributions of flows to
  a total (e.g. of the sources of power output) are an accounting identity, not a
  statistic of one axis: a contributions page.
- Views that show one value (maps, heatmap, scatter, tiles, decompositions, fixed
  composition) draw one card's first statistic, with its steps and comparison: the card
  chosen under "Views of one value show" (the first by default).
- The distribution views show the page's population; the marks show each card's
  statistics on its own pre-stepped histogram, all groups together. A statistic's
  region is whole bins (`statistics.region`), so what is shaded is what the step
  "only the range" keeps.
- Series names: the statistic's name with its parameters, its weight, the steps'
  names, the comparison ("Median, weighted by distance, seasonally adjusted, minus all
  regions together"), then the group.

## Inspiration

- Grafana: a panel holds several queries (A, B, C), each with transformations, and
  field overrides on panel defaults, and expressions over queries (`$A - $B`): queries
  are cards, transformations steps, overrides the cascade, expressions comparers.
- Superset and Tableau: a metric with its own filter ("filtered metric", measure
  filters) next to the dashboard's filters: the card's population step next to the
  facets; table calculations ("difference from", "percent of total"): comparers.
- Vega-Lite: an ordered list of transforms before an encoding: the steps.
- The owner's Dash projects (`dash-cockpit`, `dash-fn-form`, `dash-reportbuilder`):
  controls as data with a kind-to-component table, values keyed by id, coercion as a
  pure function. None has a pipeline of steps or a cascade. `dash-cockpit` keeps its
  cards as a list in a `dcc.Store` and redraws its pane from it, and opens a card's
  settings in a pane beside the page (the `cockpit` arrangement); `dash-fn-form` marks
  the fields a user touched (a possible cascade: inherit until changed).

## Decisions that can change

- The number of cards is fixed (`build(cards=...)`): the controls are a fixed list. With
  the store, a card costs no component until it is opened (cockpit), so the number can
  be large; unlimited cards would build the card controls from the store.
- The cascade (`state.cascade`) adds the chart's seasonal adjustment and takes its
  grouping unless a card has its own.
- A chart may set five of the page's settings, a card its grouping (`CHART_OWN`); more
  levels or more settings per card would be more switches and copies, written out.
- What a change redraws follows from its key; views do not declare what they read (an
  earlier version did, `View.reads`, a second copy of what the memo keys know). The
  memo makes a redraw that changes nothing cheap.
- Two arrangements: `sidebar` and `cockpit` (docked or over the page); the drawer of an
  earlier version was the cockpit without the ⚙.
- Step order: the registry's, then the comparison. A step's own order within a card is
  not offered; a group of one's own can bundle steps in another order. A moving mean of
  a growth rate would need the comparison as a step before the moving mean.
- Later, if needed: the period comparisons (change, growth, index) as post-steps, so a
  growth rate could be smoothed; the facets' selection in the store itself (today the
  link carries it, the checklists hold it); `compute.py` split into the card
  composition and the distribution's representations.
- One comparison per card; a card compared with another uses that card's series
  before its own comparison (no chains, no cycles).
- A group reference runs along a category facet; the card is grouped by it.
- Regions are whole bins; a clipping verb in binstats (weight split at a range's ends)
  would let a step keep exactly a statistic's range. The trimmed and fenced means split
  bins at their ends, so "only the range" of them keeps slightly more than they use.
- A group reference replicates the histogram per group (`binstats.pair`): costly on a
  large histogram along a facet with many groups; the views keep it in the memo.
- `only:<interval facet>` finds the grid its histogram is on from the stored edges.
- The memo is per page and bounded by entries (`data.MEMO_SIZE`), not bytes; it is
  locked, and two threads may compute the same result once each.
