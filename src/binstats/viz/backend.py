"""A page as a backend of a compute cockpit: plain mappings of views, groups and controls (dash-cockpit's contract, imported by no module here).

One page is one group, ``"page"``: the page's controls, a checklist per facet, and
actions (the facets' All / None, Clear all, Add and Duplicate a series), in the
cockpit's sections (``section``). Each slot is a view, drawn by a tile: its menu of
views and their own controls are the tile's; a tile sets the page's settings its chart
may set in the own app (``controls.CHART_OWN``) itself through the cockpit's "Own". A
view's figure is the one binstats.viz's own app draws for the same values.
"""

import json
import logging
import math
import threading
from collections.abc import Callable, Mapping

import plotly.graph_objects as go
import polars as pl

from . import controls as controls_
from . import data, figures, keys, state
from . import export as export_
from . import statistics as statistics_
from . import steps as steps_
from .spec import Control, Page, Statistic, check, map_of, validate
from .views import SLOTS, View, facts, merged, offered

logger = logging.getLogger(__name__)

#: The key of the page's group.
GROUP = "page"


def facet_key(axis: str, grid: str | None) -> str:
    """Return the key of a facet's checklist (an interval facet: one per grid)."""
    return "facet:" + state.slot_key(axis, grid)


#: The cockpit's section of a page-wide control, by key (the rest of the page's: ``View``).
PAGE_SECTIONS: Mapping[str, str] = {
    "period": "Period",
    "ref": "Period",
    "k": "Bins",
    "zone": "Bins",
    "k_inside": "Bins",
}


def section(control: Control) -> str:
    """Return the cockpit's section of a group control: ``Series <n>`` (a card's), ``Filters``, ``Period``, ``Bins`` or ``View``."""
    i = keys.card_of(control.section)
    if i is not None:
        return f"Series {i + 1}"
    if control.section == "filters" or keys.changes_histogram(
        control.key
    ):  # a grid, a preset
        return "Filters"
    return PAGE_SECTIONS.get(control.key, "View")


def mapping(control: Control, *, when: tuple = (), section_: str = "") -> dict:
    """Return a control as the cockpit reads it (JSON-plain values, options as ordered pairs), with conditions ``when`` added to its own, in the cockpit's section ``section_`` (empty: none)."""
    found = {
        "key": control.key,
        "label": control.label,
        "kind": control.kind,
        "default": controls_.plain(control.default),
        "section": section_,
    }
    if control.options is not None:
        found["options"] = [
            (controls_.plain(value), str(label))
            for value, label in control.options.items()
        ]
    for name in ("min", "max", "step"):
        if getattr(control, name) is not None:
            found[name] = getattr(control, name)
    if control.marks:
        found["marks"] = dict(control.marks)
    conditions = (*controls_.conditions(control.when), *when)
    if conditions:
        found["when"] = conditions
    return found


def table(frame: pl.DataFrame) -> dict:
    """Return a frame as a cockpit table: columns and rows, dates as ``YYYY-MM-DD``, non-finite numbers as None."""
    frame = frame.with_columns(
        pl.col(c).cast(pl.String) for c, t in frame.schema.items() if t.is_temporal()
    )
    rows = [
        [None if isinstance(v, float) and not math.isfinite(v) else v for v in row]
        for row in frame.rows()
    ]
    return {"columns": list(frame.columns), "rows": rows}


def figure_element(slot: str, figure: go.Figure) -> dict:
    """Return a figure as a cockpit element, its id the slot (events name it)."""
    return {"kind": "figure", "id": slot, "data": json.loads(figure.to_json())}


def draw(view: View, view_state: state.ViewState) -> tuple[go.Figure, bool]:
    """Return the view's figure as the own app draws it (``callbacks.draw``), and whether the view failed: then a note with the error's type and message."""
    if view_state.selection.is_empty():
        return figures.message(figures.EMPTY), False
    try:
        return view.draw(view_state), False
    except Exception as error:
        logger.exception("view %r on page %r failed", view.label, view_state.page.name)
        return figures.message(
            f"{view.label}: cannot be drawn for this selection ({type(error).__name__}: {error})"[
                :300
            ]
        ), True


def _card_on(control: Control) -> tuple:
    """Return the condition that a series' control is shown only while the series is (none for series 1 and for its switch)."""
    i = keys.card_of(control.section)
    if not i or control.key == keys.card(i, "on"):
        return ()
    return ((keys.card(i, "on"), (True,)),)


def _facets(page: Page) -> list[dict]:
    """Return a checklist per facet (every value checked at first) with its All and None, in the order of ``state.slots``."""
    found = []
    choosable = page.choosable_grids()
    for axis, grid in state.slots(page):
        options = [
            (state.encode(v), str(label))
            for v, label in page.values(axis, {axis: grid}).items()
        ]
        when = ((keys.grid(axis), (grid,)),) if axis in choosable else ()
        title = page.facets[axis].title + (f" ({grid})" if when else "")
        found.append(
            {
                "key": facet_key(axis, grid),
                "label": title,
                "kind": "checklist",
                "default": [v for v, _ in options],
                "options": options,
                "when": when or None,
                "section": "Filters",
            }
        )
        for action, label in (("all", "all"), ("none", "none")):
            found.append(
                {
                    "key": f"{action}:{state.slot_key(axis, grid)}",
                    "label": f"{title}: {label}",
                    "kind": "action",
                    "when": when or None,
                    "section": "Filters",
                }
            )
    return found


def _actions(page: Page, cards: int) -> list[dict]:
    """Return Clear all, and on a distribution page with several series Add and Duplicate (each series while it is shown)."""
    found = [
        {
            "key": "clear",
            "label": "Clear all filters",
            "kind": "action",
            "section": "Filters",
        }
    ]
    if page.kind != "distribution" or cards < 2:
        return found
    found.append(
        {"key": "add", "label": "Add series", "kind": "action", "section": "View"}
    )
    for i in range(cards):
        when = None if i == 0 else (keys.card(i, "on"), (True,))
        found.append(
            {
                "key": f"duplicate:{i}",
                "label": f"Duplicate series {i + 1}",
                "kind": "action",
                "when": when,
                "section": f"Series {i + 1}",
            }
        )
    return found


def backend(
    page: Page,
    *,
    views: Mapping[str, Mapping[str, View]] | None = None,
    steps: Mapping[str, Callable | None] | None = None,
    statistics: Mapping[str, Statistic | None] | None = None,
    cards: int = 4,
) -> dict:
    """Return a page as a cockpit backend: a mapping with ``id`` (the page's name), ``title``, ``version``, ``groups`` and ``views``.

    The histogram is loaded (lazily, where it can be) and checked once, here: the
    controls depend on it (its periods, the views it supports). Raises ``ValueError``
    with every problem found.

    - ``views``, ``steps``, ``statistics``, ``cards``: as for ``build``.
    """
    registry = merged(views)
    page = statistics_.resolved(page, statistics)
    h = data.load(page)
    problems = [*validate(page), *check(page, h)]
    have = facts(page, h)
    offers = {slot: offered(slot_views, have) for slot, slot_views in registry.items()}
    page_steps = steps_.offered(page, steps_.merged(steps))
    setting = controls_.Setting(
        page, data.periods(h, page), offers, registry, page_steps, cards
    )
    # a chart's own settings ("Own: …", ``plot:``) are the cockpit's: a tile sets any key of its group
    every = [
        c
        for c in controls_.collect(setting, controls_.GROUPS)
        if not c.key.startswith("plot:")
    ]
    shared = [c for c in every if keys.slot_of(c.key) is None]
    shared_keys = {c.key for c in shared}
    problems += [
        f"{page.name}: control {c.key!r} has a key over 64 characters"
        for c in every
        if len(c.key) > 64
    ]
    if problems:
        raise ValueError("\n".join(problems))
    start = controls_.defaults(every)
    prepare = data.preparer(page, h)
    memo = data.memo()  # results the tiles share: one change, one selection
    lock = threading.Lock()  # plotly builds figures with state that is not thread-safe
    slots = state.slots(page)
    everything = state.everything(page)
    handles = {}
    for c in shared:
        parsed = keys.parse_param(c.key)
        if (
            parsed is not None
            and parsed[2] == "handles"
            and keys.param(parsed[0], parsed[1], "q") in start
        ):
            handles[c.key] = keys.param(parsed[0], parsed[1], "q")

    def page_event(values: Mapping, event: Mapping, context: Mapping) -> dict:
        """Return the changes of an action (the facets' All / None, Clear all, Add or Duplicate a series), or of a series' number of handles (its slider respread)."""
        source = str(event.get("source", ""))
        head, _, rest = source.partition(":")
        if event.get("type") == "change" and source in handles:
            return {handles[source]: state.spread_handles(event.get("data"))}
        if event.get("type") != "action":
            return {}
        if source == "clear":
            return {facet_key(a, g): everything[state.slot_key(a, g)] for a, g in slots}
        if head in ("all", "none") and rest in everything:
            return {"facet:" + rest: everything[rest] if head == "all" else []}
        if source == "add":
            return controls_.plain(controls_.compose(values, "add", None, cards, start))
        if head == "duplicate" and rest.isdigit():
            return controls_.plain(
                controls_.compose(values, "duplicate", int(rest), cards, start)
            )
        return {}

    def compute(
        slot: str, values: Mapping
    ) -> tuple[View, state.ViewState, go.Figure, bool]:
        """Return the slot's chosen view, its state, its figure as binstats.viz's own app draws them for these values, and whether the view failed."""
        coerced, _ = controls_.coerce(every, values)
        labels = offers[slot]
        stated = page.views.get(slot)
        first = (
            stated if stated is not None and stated in labels else next(iter(labels))
        )
        key = coerced.get(keys.view(slot)) or first
        checked = [
            values.get(facet_key(a, g), everything[state.slot_key(a, g)])
            for a, g in slots
        ]
        with lock:
            view_state = state.view_state(
                page,
                prepare,
                coerced,
                checked,
                options=keys.options_of(coerced, slot, key),
                slot=slot,
                steps=page_steps,
                most=cards,
                memo=memo,
            )
            view = registry[slot][key]
            figure, failed = draw(view, view_state)
        return view, view_state, figure, failed

    def slot_view(slot: str) -> dict:
        """Return a slot as a cockpit view: its figure; for a download also the table it draws and its kind."""

        def run(values: Mapping, context: Mapping) -> list[dict]:
            return [figure_element(slot, compute(slot, values)[2])]

        def export(values: Mapping, context: Mapping) -> list[dict]:
            view, view_state, figure, failed = compute(slot, values)
            element = figure_element(slot, figure)
            if failed or view_state.selection.is_empty():
                return [element]
            with lock:
                kind, drawn = (
                    view.export(view_state)
                    if view.export is not None
                    else export_.traces_table(figure)
                )
            element["table"] = table(drawn)
            if kind:
                element["export_kind"] = kind
            return [element]

        label = SLOTS[slot].label if slot in SLOTS else slot.capitalize()
        # a tile owns what the own app lets its chart own (``controls.CHART_OWN``)
        ownable = [k for k in controls_.CHART_OWN.get(slot, ()) if k in shared_keys]
        found = {
            "label": label,
            "run": run,
            "export": export,
            "controls": [mapping(c) for c in every if keys.slot_of(c.key) == slot],
            "ownable": ownable,
            "description": page.about,
        }
        if slot == "map" and page.map is not None:
            region = facet_key(page.map.axis, None)

            def on_event(values: Mapping, event: Mapping, context: Mapping) -> dict:
                """Return the map facet after a click on a region (``state.clicked_region``)."""
                if event.get("type") != "click":
                    return {}
                return {
                    region: state.clicked_region(
                        values.get(region) or [],
                        everything[state.slot_key(map_of(page).axis, None)],
                        event.get("data"),
                    )
                }

            found["on_event"] = on_event
        return found

    group = {
        "label": page.title,
        "controls": [
            *[mapping(c, when=_card_on(c), section_=section(c)) for c in shared],
            *_facets(page),
            *_actions(page, cards),
        ],
        "on_event": page_event,
    }
    found = {
        "id": page.name,
        "title": page.title,
        "version": 1,
        "groups": {GROUP: group},
        "views": {slot: slot_view(slot) for slot, labels in offers.items() if labels},
    }
    return found
