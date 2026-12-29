"""The Dash callbacks of a page: wiring only.

A page's values live in one store (``cid(page, "values")``: every control's value,
coerced, and the keys the last change touched), drawn from a shared link (``?s=``) when
the page is. One callback keeps it in step (``sync``): a control's change writes it;
adding or duplicating a card, a switch "Own: …" (its copy starts from the page's value)
and the number of a slider's handles write it and the controls shown. Every other
callback reads the store, never the components, so a control's component may be drawn
anywhere or only while it is open (an arrangement's business). What a change redraws
follows from its key (``keys.redraws``): a chart's own settings that chart, anything else
every chart.
"""

import logging
from collections.abc import Callable, Mapping
from typing import Any

import plotly.graph_objects as go
import polars as pl
from dash import ALL, Dash, Input, Output, State, ctx, dcc, no_update

from . import controls as controls_
from . import data, figures, keys, layout, state
from . import export as export_
from .layout import cid
from .spec import Control, Distribution, Page, Step, grids_of
from .state import ViewState, slot_key, slots
from .views import View

logger = logging.getLogger(__name__)


def draw(view: View, view_state: ViewState) -> go.Figure:
    """Return the view's figure; a note if the selection leaves nothing to compute on, or if the view fails (the page keeps working)."""
    if view_state.selection.is_empty():
        return figures.message(figures.EMPTY)
    try:
        return view.draw(view_state)
    except Exception as error:
        logger.exception("view %r on page %r failed", view.label, view_state.page.name)
        return figures.message(
            f"{view.label}: cannot be drawn for this selection ({type(error).__name__}: {error})"[
                :300
            ]
        )


def table_of(
    view: View, view_state: ViewState
) -> tuple[str | None, pl.DataFrame, str | None]:
    """Return what a view draws as ``(kind, table, yformat)``: its own table (``View.export``), else its figure's traces and the y axis's number format."""
    if view.export is not None:
        return (*view.export(view_state), None)
    figure = view.draw(view_state)
    return (*export_.traces_table(figure), figure.layout.yaxis.tickformat)


def raw_values(values: list, ids: list[dict]) -> dict[str, Any]:
    """Return the components' values by key, from a pattern-matched input and the matching ids."""
    return {id_["key"]: value for id_, value in zip(ids, values, strict=True)}


def concerns(slot: str, changed: list[str] | None) -> bool:
    """Return whether a change of the controls ``changed`` (None: something else, e.g. a facet) redraws ``slot`` (``keys.redraws``)."""
    return changed is None or any(keys.redraws(key, slot) for key in changed)


def handles_of(by_key: Mapping[str, Control]) -> dict[str, str]:
    """Return each statistic's count of handles by key, with the key of the slider it spreads (``keys.parse_param``)."""
    found = {}
    for key in by_key:
        parsed = keys.parse_param(key)
        if (
            parsed is not None
            and parsed[2] == "handles"
            and keys.param(parsed[0], parsed[1], "q") in by_key
        ):
            found[key] = keys.param(parsed[0], parsed[1], "q")
    return found


def synced(
    stored: Mapping[str, Any],
    present: Mapping[str, Any],
    by_key: Mapping[str, Control],
    handles: Mapping[str, str],
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Return the stored values after the components shown report theirs (``present``, as components hold them), the keys changed, and the values to write back to components.

    Written back: a switch "Own: …" turned on starts its copy from the page's value
    (``controls.inherited``); a slider follows its number of handles.
    """
    coerced = {
        key: controls_.plain(controls_.coerce_one(by_key[key], value)[0])
        for key, value in present.items()
        if key in by_key
    }
    changed = controls_.changed(stored, coerced)
    found = {**stored, **{key: coerced[key] for key in changed}}
    pushed = {}
    for key in changed:
        own = controls_.inherited(key, found) if found[key] is True else None
        if own is not None and own[0] in by_key:
            pushed[own[0]] = found[own[0]] = controls_.plain(own[1])
        if key in handles:
            pushed[handles[key]] = found[handles[key]] = state.spread_handles(
                found[key]
            )
    return found, [*changed, *pushed], pushed


def register(
    app: Dash,
    page: Page,
    prepare: Callable[[tuple, tuple], pl.DataFrame],
    registry: Mapping[str, Mapping[str, View]],
    offered: Mapping[str, Mapping[str, str]],
    controls: list[Control],
    *,
    separator: str = ",",
    steps: Mapping[str, Step] | None = None,
    most: int = 4,
    renderers: export_.Renderers | None = None,
) -> None:
    """Register a page's callbacks: the store kept in step, the link to the view, controls shown, grids shown, the selection, the facets' weights and chips, one figure per slot.

    ``steps``: the steps the page offers; ``most``: the number of cards; ``renderers``:
    the project's figure files per kind (none: data only). Where the
    controls are placed is the arrangement's (``layout.ARRANGEMENTS``), which registers
    its own callbacks.
    """
    steps = dict(steps or {})
    name = page.name
    memo = data.memo()  # results the page's slots share: one change, one selection
    checklists = [slot_key(axis, grid) for axis, grid in slots(page)]
    by_key = {c.key: c for c in controls}
    handles = handles_of(by_key)
    start = controls_.defaults(controls)
    store = cid(name, "values")
    stored_in = {"stored": Input(store, "data")}
    checked_in = [Input(cid(name, "facet", k), "value") for k in checklists]

    def values_of(stored: dict | None) -> tuple[dict, list[str]]:
        return controls_.coerce(controls, (stored or {}).get("values", {}))

    def changed_of(stored: dict | None) -> list[str] | None:
        """Return the keys the store's last change touched; None if anything else triggered too (a facet)."""
        triggered = list(ctx.triggered_prop_ids.values())
        if triggered != [store]:
            return None
        return list((stored or {}).get("changed", [])) or None

    @app.callback(
        Output(store, "data"),
        Output(cid(name, "control", ALL), "value", allow_duplicate=True),
        inputs={
            "values": Input(cid(name, "control", ALL), "value"),
            "add": Input(cid(name, "add", ALL), "n_clicks"),
            "duplicate": Input(cid(name, "duplicate", ALL), "n_clicks"),
        },
        state={
            "ids": State(cid(name, "control", ALL), "id"),
            "stored": State(store, "data"),
        },
        prevent_initial_call=True,
    )
    def sync(values, add, duplicate, ids, stored):  # noqa: ANN001, ANN202
        """Keep the store in step: a control's change (and what follows from it); Add or Duplicate."""
        current = dict((stored or {}).get("values") or start)
        trigger = ctx.triggered_id
        if isinstance(trigger, dict) and trigger.get("role") in ("add", "duplicate"):
            if not (
                ctx.triggered and ctx.triggered[0]["value"]
            ):  # a button only being drawn
                return no_update, [no_update] * len(ids)
            source = int(trigger["key"]) if trigger["role"] == "duplicate" else None
            pushed = controls_.compose(
                current,
                "duplicate" if source is not None else "add",
                source,
                most,
                start,
            )
            current, changed = {**current, **pushed}, list(pushed)
        else:
            current, changed, pushed = synced(
                current, raw_values(values, ids), by_key, handles
            )
        if not changed:
            return no_update, [no_update] * len(ids)
        writes = [
            controls_.to_component(by_key[id_["key"]], pushed[id_["key"]])
            if id_["key"] in pushed
            else no_update
            for id_ in ids
        ]
        return {"values": current, "changed": changed}, writes

    @app.callback(
        Output(cid(name, "link"), "href"), inputs={**stored_in, "checked": checked_in}
    )
    def link(stored, checked):  # noqa: ANN001, ANN202
        """Write the link to this view: the values that differ from the defaults and the facets that are not all checked."""
        every = state.everything(page)
        facets = {
            k: v
            for k, v in zip(checklists, checked, strict=True)
            if v is not None and set(v) != set(every[k])
        }
        return page.path + controls_.encode(
            name, (stored or {}).get("values", {}), controls, facets
        )

    @app.callback(
        Output(cid(name, "box", ALL), "style"),
        Output(cid(name, "control_notes"), "children"),
        inputs=stored_in,
    )
    def show_controls(stored):  # noqa: ANN001, ANN202
        """Show each control shown whose ``when`` holds; note values that had to change."""
        coerced, notes = values_of(stored)
        shown = controls_.visible(controls, coerced)
        styles = [
            {} if shown.get(output["id"]["key"], True) else {"display": "none"}
            for output in ctx.outputs_list[0]
        ]
        return styles, "; ".join(notes)

    choosable = [a for a in page.choosable_grids() if keys.grid(a) in by_key]
    if choosable:
        grid_slots = [(a, g) for a in choosable for g in grids_of(page.facets[a])]

        @app.callback(
            [Output(cid(name, "slot", slot_key(a, g)), "style") for a, g in grid_slots],
            inputs=stored_in,
        )
        def show_grid(stored):  # noqa: ANN001, ANN202
            """Show each interval facet's checklist of the chosen grid, hide the others."""
            chosen = state.grids_of(page, values_of(stored)[0])
            return [
                {} if g == chosen[a] else {"display": "none"} for a, g in grid_slots
            ]

    clicked = (
        [Input(cid(name, "graph", "map"), "clickData")] if offered.get("map") else []
    )

    @app.callback(
        output=[Output(cid(name, "facet", k), "value") for k in checklists],
        inputs={
            "links": [
                Input(cid(name, role, ALL), "n_clicks")
                for role in ("all", "none", "chip")
            ],
            "clear": Input(cid(name, "clear"), "n_clicks"),
            "clicked": clicked,
            "checked": [State(cid(name, "facet", k), "value") for k in checklists],
            "search": State("url", "search"),
        },
    )
    def set_selection(links, clear, clicked, checked, search):  # noqa: ANN001, ANN202
        """Check all or none: on loading (or a link's facets), a checklist's links, a chip's ✕, Clear all; a click on the map."""
        click = clicked[0] if clicked else None
        # a pattern-matched button that is only being drawn triggers with no clicks
        was_clicked = bool(ctx.triggered and ctx.triggered[0]["value"])
        found = state.selection_after(
            page, ctx.triggered_id, was_clicked, checked, click
        )
        if ctx.triggered_id is None:  # loading: the facets of a link, where it has them
            shared = controls_.decode(name, search, controls)[1]
            found = [shared.get(k, v) for k, v in zip(checklists, found, strict=True)]
        return found

    composition: dict[str, Any] = {"steps": steps, "most": most, "memo": memo}

    @app.callback(
        output=[
            *[Output(cid(name, "facet", k), "options") for k in checklists],
            Output(cid(name, "chips"), "children"),
            Output(cid(name, "clear"), "style"),
            Output(cid(name, "note"), "children"),
        ],
        inputs={**stored_in, "checked": checked_in},
    )
    def update_facets(stored, checked):  # noqa: ANN001, ANN202
        """Weigh each option under the other filters (latest period); list the active filters. Only a change of the histogram (a grid, a preset) or of a facet redraws them."""
        changed = changed_of(stored)
        if changed is not None and not any(keys.changes_histogram(k) for k in changed):
            return [no_update] * (len(checklists) + 3)
        view_state = state.view_state(
            page, prepare, values_of(stored)[0], checked, **composition
        )
        counts, latest = data.facet_counts(view_state.h, page, view_state.chosen)
        options = [
            layout.facet_options(
                page, axis, view_state.grids, counts[axis], separator=separator
            )
            if grid == view_state.grids.get(axis)
            else no_update
            for axis, grid in slots(page)
        ]
        chips = layout.chips(page, view_state.grids, view_state.chosen)
        when = f" in {page.period(f'{latest:%Y-%m-%d}')}" if latest is not None else ""
        note = f"Counts: {page.unit}{when}, under the other filters."
        return [
            *options,
            chips or layout.no_filters(),
            {} if chips else {"display": "none"},
            note,
        ]

    for slot, labels in offered.items():
        if not labels:
            continue
        first = (
            page.views.get(slot)
            if page.views.get(slot) in labels
            else next(iter(labels))
        )
        views = registry[slot]

        @app.callback(
            Output(cid(name, "graph", slot), "figure"),
            inputs={**stored_in, "checked": checked_in},
        )
        def update(stored, checked, slot=slot, first=first, views=views):  # noqa: ANN001, ANN202
            """Draw the slot's chosen view, with its own controls; skip a change of another chart's own settings."""
            if not concerns(slot, changed_of(stored)):
                return no_update
            coerced, _ = values_of(stored)
            key = coerced.get(keys.view(slot), first)
            options = keys.options_of(coerced, slot, key)
            return draw(
                views[key],
                state.view_state(
                    page,
                    prepare,
                    coerced,
                    checked,
                    options=options,
                    slot=slot,
                    **composition,
                ),
            )

        @app.callback(
            Output(cid(name, "save-size", slot), "options"),
            Output(cid(name, "save-size", slot), "value"),
            Input(cid(name, "graph", slot), "id"),
        )
        def sizes(_graph):  # noqa: ANN001, ANN202
            """Offer the project's figure sizes, the first chosen."""
            offered_sizes = list(renderers.sizes) if renderers is not None else []
            return [{"label": s, "value": s} for s in offered_sizes], (
                offered_sizes[0] if offered_sizes else None
            )

        @app.callback(
            Output(cid(name, "download", slot), "data"),
            Output(cid(name, "save-note", slot), "children"),
            inputs={
                "data_clicks": Input(cid(name, "save-data", slot), "n_clicks"),
                "figure_clicks": Input(cid(name, "save-figure", slot), "n_clicks"),
            },
            state={
                "stored": State(store, "data"),
                "checked": [State(cid(name, "facet", k), "value") for k in checklists],
                **{
                    key: State(cid(name, f"save-{key}", slot), "value")
                    for key in ("title", "subtitle", "sources", "size", "format")
                },
            },
            prevent_initial_call=True,
        )
        def save(data_clicks, figure_clicks, stored, checked, title, subtitle, sources, size, format, slot=slot, first=first, views=views):  # noqa: ANN001, ANN202  # fmt: skip
            """Save the slot's view: its table as CSV, or its figure through the project's renderer of its kind."""
            coerced, _ = values_of(stored)
            key = coerced.get(keys.view(slot), first)
            view_state = state.view_state(
                page,
                prepare,
                coerced,
                checked,
                options=keys.options_of(coerced, slot, key),
                slot=slot,
                **composition,
            )
            try:
                kind, table, yformat = table_of(views[key], view_state)
            except Exception as error:
                return no_update, f"Nothing to save ({type(error).__name__}: {error})"[
                    :200
                ]
            stem = f"{name}_{key}"
            if ctx.triggered_id["role"] == "save-data":
                return dcc.send_string(export_.csv_of(table), f"{stem}.csv"), ""
            render = (renderers.kinds if renderers is not None else {}).get(kind)
            if render is None:
                return no_update, "No figure file for this view: save its data."
            frame = export_.frame_of(
                {
                    "title": title,
                    "subtitle": subtitle,
                    "sources": sources,
                    "figsize": size,
                    "yformat": yformat,
                    "axisformat": page.content.format
                    if isinstance(page.content, Distribution)
                    else None,
                }
            )
            try:
                content = render(table.to_pandas(), frame, format or "png")
            except Exception as error:
                logger.exception("rendering %r on page %r failed", key, name)
                return (
                    no_update,
                    f"The figure failed ({type(error).__name__}: {error})"[:200],
                )
            return dcc.send_bytes(content, f"{stem}.{format or 'png'}"), ""
