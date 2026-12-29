"""A page's components: where the controls go (an ``Arrangement``), how each kind looks (``COMPONENTS``), one figure per slot.

Every component id is ``{"page", "role", "key"}`` (``cid``), so callbacks can match one
page's controls, facets, links and chips with ``ALL``. Each kind of control is drawn by
a function in ``COMPONENTS``; the sections of controls (the view, the cards, the
filters, each chart's own) are placed by an arrangement (``ARRANGEMENTS``: ``sidebar``, ``cockpit``).
A project adds a kind to ``COMPONENTS``; ``app.build(arrangement=...)`` takes an arrangement of its own.
"""

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from . import figures, keys
from .controls import coerce, default, defaults, to_component, visible
from .export import FORMATS
from .spec import Control, Page
from .state import encode, slot_key, slots
from .views import SLOTS


def cid(page: str, role: str, key: Any = "") -> dict:
    """Return the id of a page's component: its role and, for repeated ones, its key."""
    return {"page": page, "role": role, "key": key}


def _options(control: Control) -> list[dict]:
    """Return a control's options as Dash takes them."""
    return [
        {"label": label, "value": value}
        for value, label in (control.options or {}).items()
    ]


def _select(control: Control, id_: dict, value: Any) -> object:
    return dcc.Dropdown(_options(control), value, id=id_, clearable=False)


def _multiselect(control: Control, id_: dict, value: Any) -> object:
    return dcc.Dropdown(
        _options(control), list(value or []), id=id_, multi=True, clearable=False
    )


def _radio(control: Control, id_: dict, value: Any) -> object:
    return dcc.RadioItems(_options(control), value, id=id_, className="options")


def _checklist(control: Control, id_: dict, value: Any) -> object:
    return dcc.Checklist(
        _options(control), list(value or []), id=id_, className="options"
    )


def _switch(control: Control, id_: dict, value: Any) -> object:
    return dcc.Checklist(
        [{"label": control.label, "value": True}],
        list(value or []),
        id=id_,
        className="options",
    )


def _slider(control: Control, id_: dict, value: Any) -> object:
    return dcc.Slider(
        control.min, control.max, control.step, value=value, marks=control.marks, id=id_
    )


def _range(control: Control, id_: dict, value: Any) -> object:
    return dcc.RangeSlider(
        control.min, control.max, control.step, value=list(value or []), marks=control.marks,
        pushable=control.step or False, allowCross=False, id=id_, tooltip={"placement": "bottom"},
    )  # fmt: skip


def _number(control: Control, id_: dict, value: Any) -> object:
    # sent on Enter or leaving the field, not on every keystroke
    return dcc.Input(
        type="number",
        value=value,
        min=control.min,
        max=control.max,
        step=control.step,
        id=id_,
        debounce=True,
    )


#: The component of each kind of control: ``(control, id, value) -> component`` whose
#: ``value`` holds the control's value (as ``controls.to_component`` writes it).
COMPONENTS: Mapping[str, Callable[[Control, dict, Any], object]] = {
    "select": _select,
    "multiselect": _multiselect,
    "radio": _radio,
    "checklist": _checklist,
    "switch": _switch,
    "slider": _slider,
    "range": _range,
    "number": _number,
}


def control_box(
    page: Page,
    control: Control,
    components: Mapping[str, Callable],
    values: Mapping[str, Any] | None = None,
    shown: Mapping[str, bool] | None = None,
) -> html.Div:
    """Return a control with its label (a switch is its own label), at its stored value (``values``, coerced; none: its default), hidden while its ``when`` does not hold (``shown``; none: hidden if it has a ``when``)."""
    value = (values or {}).get(control.key, default(control))
    component = components[control.kind](
        control, cid(page.name, "control", control.key), to_component(control, value)
    )
    label = [] if control.kind == "switch" else [html.Label(control.label)]
    visible = (
        shown.get(control.key, True) if shown is not None else control.when is None
    )
    return html.Div(
        [*label, component],
        className="control",
        id=cid(page.name, "box", control.key),
        style={} if visible else {"display": "none"},
    )


def nav(page: Page, pages: list[Page]) -> html.Nav:
    """Return the links to every page, the current one marked."""
    links = [
        dcc.Link(p.title, href=p.path, className="current" if p is page else "")
        for p in pages
    ]
    return html.Nav(links, className="nav")


def section(title: str, *children: Any, is_open: bool = True) -> html.Details:
    """Return a collapsible section of the sidebar."""
    return html.Details(
        open=is_open, className="facet", children=[html.Summary(title), *children]
    )


def filters(
    page: Page,
    controls: list[Control],
    components: Mapping[str, Callable],
    values: Mapping[str, Any] | None = None,
) -> list:
    """Return the filter controls (presets) and the facets (checklists with All / None)."""
    name = page.name
    choices = [
        section(c.label, control_box(page, c, components, values))
        for c in controls
        if c.section == "filters"
    ]
    defaults = page.default_grids()
    facets = [
        section(
            facet.title,
            *[
                slot(name, axis, grid, shown=grid == defaults.get(axis))
                for a, grid in slots(page)
                if a == axis
            ],
            is_open=not facet.closed,
        )
        for axis, facet in page.facets.items()
    ]
    return [
        html.H3("Filters"),
        *choices,
        *facets,
        html.P(id=cid(name, "note"), className="note"),
    ]


def slot(name: str, axis: str, grid: str | None, *, shown: bool) -> html.Div:
    """Return a facet's checklist on one grid, with All / None; hidden unless its grid is chosen."""
    key = slot_key(axis, grid)
    links = [
        html.Button("All", id=cid(name, "all", key), className="link"),
        html.Button("None", id=cid(name, "none", key), className="link"),
    ]
    container = html.Div(
        [
            dcc.Checklist(id=cid(name, "facet", key), className="options"),
            html.Div(links, className="facet-links"),
        ],
        id=cid(name, "slot", key),
        style={} if shown else {"display": "none"},
    )
    return container


def facet_options(
    page: Page,
    axis: str,
    grids: Mapping[str, str],
    counts: Mapping,
    *,
    separator: str = ",",
) -> list[dict]:
    """Return a facet's options: each value's label and its weight, greyed out at zero."""
    options = [
        {
            "label": html.Span(
                [
                    html.Span(label),
                    html.Span(
                        figures.thousands(counts.get(value, 0), separator),
                        className="count",
                    ),
                ],
                className="option" if counts.get(value, 0) else "option empty",
            ),
            "value": encode(value),
        }
        for value, label in page.values(axis, grids).items()
    ]
    return options


def chips(page: Page, grids: Mapping[str, str], chosen: Mapping[str, list]) -> list:
    """Return a removable chip for every facet that leaves something out."""
    active = []
    for axis, kept in chosen.items():
        labels = page.values(axis, grids)
        if len(kept) < len(labels):
            text = f"{page.facets[axis].title}: " + (
                ", ".join(labels[v] for v in kept) or "none"
            )
            key = slot_key(axis, grids.get(axis))
            active.append(
                html.Button(
                    [text, html.Span("✕", className="x")],
                    id=cid(page.name, "chip", key),
                    className="chip",
                )
            )
    return active


def no_filters() -> html.Span:
    """Return the note shown in place of the chips when no facet leaves anything out."""
    return html.Span("No filters", className="note")


def values_store(
    page: Page, controls: list[Control], values: Mapping[str, Any] | None = None
) -> dcc.Store:
    """Return the page's store of values (every control's value as its component holds it, and the keys last changed): the defaults, then ``values`` (from a shared address)."""
    return dcc.Store(
        id=cid(page.name, "values"),
        data={"values": {**defaults(controls), **(values or {})}, "changed": []},
    )


def _main(page: Page, offered: Mapping[str, Mapping[str, str]]) -> list:
    """Return the main area: the page's note, the active filters, a figure for every slot with a view to offer."""
    name = page.name
    order = [*SLOTS, *(s for s in offered if s not in SLOTS)]
    graphs = [
        html.Div(
            [
                dcc.Graph(
                    id=cid(name, "graph", slot),
                    style={"height": SLOTS[slot].height if slot in SLOTS else "50vh"},
                    # no zoom on scrolling: the page scrolls past the map
                    config={"scrollZoom": False},
                ),
                save_panel(name, slot),
            ],
            className="figure",
        )
        for slot in order
        if offered.get(slot)
    ]
    main = [
        html.P(page.about, className="about") if page.about else None,
        html.Div(
            className="chips",
            children=[
                html.Div(id=cid(name, "chips"), className="chip-list"),
                html.Button("Clear all", id=cid(name, "clear"), className="link"),
                html.A(
                    "Link to this view",
                    id=cid(name, "link"),
                    href=page.path,
                    className="link share",
                ),
            ],
        ),
        *graphs,
    ]
    return main


def save_panel(name: str, slot: str) -> html.Details:
    """Return a slot's save panel, folded: its data as CSV, its figure as a file (title, subtitle, sources, size, format)."""
    fields = [
        dcc.Input(
            id=cid(name, f"save-{key}", slot),
            placeholder=key.capitalize(),
            type="text",
            className="save-field",
        )
        for key in ("title", "subtitle", "sources")
    ]
    panel = html.Details(
        [
            html.Summary("Save", className="link"),
            html.Div(
                [
                    html.Button(
                        "Data (CSV)", id=cid(name, "save-data", slot), className="link"
                    ),
                    *fields,
                    dcc.Dropdown(
                        id=cid(name, "save-size", slot),
                        clearable=False,
                        placeholder="Size",
                        className="save-choice",
                    ),
                    dcc.Dropdown(
                        id=cid(name, "save-format", slot),
                        options=[
                            {"label": label, "value": value}
                            for value, label in FORMATS.items()
                        ],
                        value="png",
                        clearable=False,
                        className="save-choice",
                    ),
                    html.Button(
                        "Figure", id=cid(name, "save-figure", slot), className="link"
                    ),
                    html.Span(id=cid(name, "save-note", slot), className="note"),
                ],
                className="save-panel",
            ),
            dcc.Download(id=cid(name, "download", slot)),
        ],
        className="save",
    )
    return panel


def card_numbers(controls: list[Control]) -> list[int]:
    """Return the numbers of the cards that have controls, ascending."""
    return sorted(
        {number for c in controls if (number := keys.card_of(c.section)) is not None}
    )


def card_on(
    controls: list[Control], i: int, values: Mapping[str, Any] | None = None
) -> bool:
    """Return whether card ``i`` is on at the stored values (none: at first; card 0 always)."""
    switch = next((c for c in controls if c.key == keys.card(i, "on")), None)
    if switch is None:
        return i == 0
    return i == 0 or bool((values or {}).get(switch.key, default(switch)))


def card_title(i: int) -> str:
    """Return a card's title."""
    return f"Series {i + 1}"


def _card_controls(
    page: Page,
    controls: list[Control],
    components: Mapping[str, Callable],
    i: int,
    values: Mapping[str, Any] | None = None,
) -> list:
    """Return a card's controls and its Duplicate link (cards other than the first can be removed with their switch)."""
    boxes = [
        control_box(page, c, components, values, _shown(controls, values))
        for c in controls
        if c.section == keys.section(i)
    ]
    actions = html.Div(
        [
            html.Button(
                "Duplicate", id=cid(page.name, "duplicate", str(i)), className="link"
            )
        ],
        className="card-actions",
    )
    return [*boxes, actions] if len(card_numbers(controls)) > 1 else boxes


def _add(page: Page, controls: list[Control]) -> list:
    """Return the link that shows the next card (none with a single card)."""
    return (
        [html.Button("+ Add a series", id=cid(page.name, "add", "0"), className="link")]
        if len(card_numbers(controls)) > 1
        else []
    )


def _shown(
    controls: list[Control], values: Mapping[str, Any] | None
) -> dict[str, bool]:
    """Return whether each control is shown at the stored values (none: the defaults)."""
    return visible(
        controls, coerce(controls, {**defaults(controls), **(values or {})})[0]
    )


def _view(
    page: Page,
    controls: list[Control],
    components: Mapping[str, Callable],
    values: Mapping[str, Any] | None = None,
) -> list:
    """Return the page-wide controls (the defaults every chart and card inherits), then each chart's own (its view, its view's controls, the settings it makes itself)."""
    boxes = [
        control_box(page, c, components, values, _shown(controls, values))
        for c in controls
        if c.section == "page"
    ]
    return [
        html.H3("View"),
        *boxes,
        *plot_sections(page, controls, components, values),
        html.P(id=cid(page.name, "control_notes"), className="note"),
    ]


def plot_sections(
    page: Page,
    controls: list[Control],
    components: Mapping[str, Callable],
    values: Mapping[str, Any] | None = None,
    *,
    is_open: bool = False,
) -> list:
    """Return a section per chart with controls of its own (``plot:<slot>``), in the order of the slots."""
    slots_ = list(
        dict.fromkeys(plot for c in controls if (plot := keys.plot_of(c.section)))
    )
    shown = _shown(controls, values)
    found = []
    for slot_ in slots_:
        boxes = [
            control_box(page, c, components, values, shown)
            for c in controls
            if c.section == keys.plot_section(slot_)
        ]
        title = SLOTS[slot_].label if slot_ in SLOTS else slot_.capitalize()
        found.append(
            html.Details(
                [html.Summary(title), *boxes],
                open=is_open,
                className="facet plot",
                id=cid(page.name, "plot", slot_),
            )
        )
    return found


@dataclass(frozen=True)
class Arrangement:
    """Where the controls are placed: ``layout(page, pages, controls, offered, components, values) -> component`` (``values``: the stored values to draw the controls at, e.g. from a shared address) and the callbacks of the placement itself, ``register(app, page, controls, components)`` (None: none).

    The controls are grouped by their ``section`` (``page``, ``filters``,
    ``plot:<slot>``, ``card:<i>``); an arrangement decides where each section goes. What a control sets, and how a
    kind of control looks (``COMPONENTS``), are not its business.
    """

    layout: Callable
    register: Callable | None = None


def sidebar_layout(
    page: Page,
    pages: list[Page],
    controls: list[Control],
    offered: Mapping[str, Mapping[str, str]],
    components: Mapping[str, Callable],
    values: Mapping[str, Any] | None = None,
) -> html.Div:
    """Return a page with every control in the sidebar: the page-wide view, each chart's own, the cards (one section each), the filters; at the stored ``values``."""
    cards = [
        html.Details(
            [html.Summary(card_title(i)), *_card_controls(page, controls, components, i, values)],
            open=True, className="facet card", id=cid(page.name, "card", str(i)), style={} if card_on(controls, i, values) else {"display": "none"},
        )
        for i in card_numbers(controls)
    ]  # fmt: skip
    series = [html.H3("Series"), *cards, *_add(page, controls)] if cards else []
    sidebar = [
        nav(page, pages),
        *_view(page, controls, components, values),
        *series,
        *filters(page, controls, components, values),
    ]
    main = html.Main(_main(page, offered), className="main")
    return html.Div(
        [
            html.Aside(sidebar, className="sidebar"),
            main,
            values_store(page, controls, values),
        ],
        className="page",
    )


def _register_sidebar(
    app: Dash, page: Page, controls: list[Control], components: Mapping[str, Callable]
) -> None:
    """Show each card while its switch is on."""
    numbers = [i for i in card_numbers(controls) if i > 0]
    if not numbers:
        return

    @app.callback(
        [Output(cid(page.name, "card", str(i)), "style") for i in numbers],
        Input(cid(page.name, "values"), "data"),
    )
    def show_cards(stored):  # noqa: ANN001, ANN202
        raw = (stored or {}).get("values", {})
        return [
            {} if raw.get(keys.card(i, "on")) else {"display": "none"} for i in numbers
        ]


def _series_label(page: Page, raw: Mapping[str, Any], i: int) -> str:
    """Return a card's name in a list of the series: its number, its statistics, its steps and comparison counted."""
    statistics = page.statistics()
    names = ", ".join(
        statistics[s].label
        for s in raw.get(keys.card(i, "stat")) or ()
        if s in statistics
    )
    extras = [
        f"{len(raw.get(keys.card(i, stage)) or ())} {stage}"
        for stage in ("pre", "post")
        if raw.get(keys.card(i, stage))
    ]
    extras += ["compared"] if raw.get(keys.card(i, "against")) else []
    return f"{card_title(i)}: {names}" + "".join(f" · {e}" for e in extras)


def _framed(
    page: Page, offered: Mapping[str, Mapping[str, str]], controls: list[Control]
) -> list:
    """Return the main area with every figure in a frame: its slot's name and a ⚙ that opens the chart's own settings (where it has some)."""
    main = _main(page, offered)
    owned = {keys.plot_of(c.section) for c in controls if keys.plot_of(c.section)}
    framed = []
    for item in main:
        # a figure: its graph and its save panel
        graph = (
            item.children[0]
            if isinstance(item, html.Div)
            and getattr(item, "className", None) == "figure"
            else None
        )
        slot_ = graph.id["key"] if graph is not None else None
        if slot_ is None:
            framed.append(item)
            continue
        title = SLOTS[slot_].label if slot_ in SLOTS else slot_.capitalize()
        gear = (
            [
                html.Button(
                    "⚙",
                    id=cid(page.name, "gear", slot_),
                    className="gear",
                    title=f"{title}: settings",
                )
            ]
            if slot_ in owned
            else []
        )
        framed.append(
            html.Div(
                [html.Div([html.Span(title), *gear], className="frame-head"), item],
                className="frame",
            )
        )
    return framed


def cockpit_layout(
    page: Page,
    pages: list[Page],
    controls: list[Control],
    offered: Mapping[str, Mapping[str, str]],
    components: Mapping[str, Callable],
    values: Mapping[str, Any] | None = None,
    *,
    docked: bool = False,
) -> html.Div:
    """Return a page with a slim sidebar (the page's settings, the series listed, the filters), every chart in a frame with a ⚙, and one panel that shows the settings opened (a chart's or a series'), drawn from the store when opened.

    ``docked``: the panel is a column beside the charts, not over them.
    """
    name, numbers = page.name, card_numbers(controls)
    raw = {**defaults(controls), **(values or {})}
    buttons = [
        html.Button(
            _series_label(page, raw, i),
            id=cid(name, "open", str(i)),
            className="series-button",
            style={} if card_on(controls, i, values) else {"display": "none"},
        )
        for i in numbers
    ]
    series = [html.H3("Series"), *buttons, *_add(page, controls)] if numbers else []
    boxes = [
        control_box(page, c, components, values, _shown(controls, values))
        for c in controls
        if c.section == "page"
    ]
    sidebar = [
        nav(page, pages),
        html.H3("View"),
        *boxes,
        html.P(id=cid(name, "control_notes"), className="note"),
        *series,
        *filters(page, controls, components, values),
    ]
    head = html.Div(
        [
            html.Span(id=cid(name, "panel_title")),
            html.Button("Close", id=cid(name, "close"), className="link"),
        ],
        className="drawer-head",
    )
    panel = html.Aside(
        [head, html.Div(id=cid(name, "panel_body"))],
        id=cid(name, "panel"),
        className="drawer docked" if docked else "drawer",
        style={"display": "none"},
    )
    main = html.Main(_framed(page, offered, controls), className="main")
    parts = [
        html.Aside(sidebar, className="sidebar slim"),
        main,
        panel,
        dcc.Store(id=cid(name, "opened")),
        values_store(page, controls, values),
    ]
    return html.Div(parts, className="page cockpit")


def opened_section(
    page: Page,
    controls: list[Control],
    components: Mapping[str, Callable],
    opened: str,
    values: Mapping[str, Any],
) -> tuple[str, list]:
    """Return the title and the controls of a section opened in the panel (``plot:<slot>`` or ``card:<i>``), drawn at the stored values."""
    slot_, card = keys.plot_of(opened), keys.card_of(opened)
    if card is not None:
        return card_title(card), _card_controls(
            page, controls, components, card, values
        )
    shown = _shown(controls, values)
    boxes = [
        control_box(page, c, components, values, shown)
        for c in controls
        if c.section == opened
    ]
    title = (
        SLOTS[slot_].label
        if slot_ is not None and slot_ in SLOTS
        else str(slot_).capitalize()
    )
    return f"{title}: settings", boxes


def _section_keys(controls: list[Control], opened: str) -> list[str]:
    """Return the keys of the controls of a section."""
    return [c.key for c in controls if c.section == opened]


def _register_cockpit(
    app: Dash, page: Page, controls: list[Control], components: Mapping[str, Callable]
) -> None:
    """Open a chart's or a series' settings in the panel, drawn from the store; close it; keep it in step with the store; list the series that are on, named after their statistics.

    The panel is drawn anew when the store holds values its controls do not show (a
    change made elsewhere, or one that came in while it opened), and closed when its
    series is switched off.
    """
    name, numbers = page.name, card_numbers(controls)
    by_key = {c.key: c for c in controls}

    @app.callback(
        [
            Output(cid(name, "panel"), "style"),
            Output(cid(name, "panel_title"), "children"),
            Output(cid(name, "panel_body"), "children"),
            Output(cid(name, "opened"), "data"),
        ],
        [
            Input(cid(name, "gear", ALL), "n_clicks"),
            Input(cid(name, "open", ALL), "n_clicks"),
            Input(cid(name, "close"), "n_clicks"),
            Input(cid(name, "values"), "data"),
        ],
        [
            State(cid(name, "opened"), "data"),
            State(cid(name, "control", ALL), "value"),
            State(cid(name, "control", ALL), "id"),
        ],
        prevent_initial_call=True,
    )
    def open_panel(gears, opens, close, stored, opened, drawn, ids):  # noqa: ANN001, ANN202
        trigger, values = ctx.triggered_id, (stored or {}).get("values", {})
        closed = ({"display": "none"}, "", [], None)
        if trigger == cid(
            name, "values"
        ):  # the store changed: close or redraw the panel if it is behind
            if opened is None:
                return no_update, no_update, no_update, no_update
            card = keys.card_of(opened)
            if card is not None and card > 0 and not values.get(keys.card(card, "on")):
                return closed
            shown = {id_["key"]: value for id_, value in zip(ids, drawn, strict=True)}
            behind = [
                k
                for k in _section_keys(controls, opened)
                if k in shown and to_component(by_key[k], values.get(k)) != shown[k]
            ]
            if not behind:
                return no_update, no_update, no_update, no_update
            title, body = opened_section(page, controls, components, opened, values)
            return no_update, title, body, opened
        if isinstance(trigger, dict) and trigger.get("role") == "close":
            return closed
        if not (ctx.triggered and ctx.triggered[0]["value"]):
            return (
                no_update,
                no_update,
                no_update,
                no_update,
            )  # a button only being drawn
        opened = (
            keys.plot_section(trigger["key"])
            if trigger.get("role") == "gear"
            else keys.section(int(trigger["key"]))
        )
        title, body = opened_section(page, controls, components, opened, values)
        return {}, title, body, opened

    if not numbers:
        return

    @app.callback(
        [
            *[Output(cid(name, "open", str(i)), "style") for i in numbers],
            *[Output(cid(name, "open", str(i)), "children") for i in numbers],
        ],
        Input(cid(name, "values"), "data"),
    )
    def list_series(stored):  # noqa: ANN001, ANN202
        values = (stored or {}).get("values", {})
        on = [
            {} if i == 0 or values.get(keys.card(i, "on")) else {"display": "none"}
            for i in numbers
        ]
        return [*on, *[_series_label(page, values, i) for i in numbers]]


#: The arrangements: ``sidebar`` (every control in the sidebar, a section per card and
#: chart), ``cockpit`` (a slim sidebar; a ⚙ on every chart and the series' list open
#: their settings in one panel over the page) and ``cockpit-docked`` (the panel beside
#: the charts).
#: ``app.build(arrangement=...)`` takes a name or an ``Arrangement`` of one's own.
ARRANGEMENTS: Mapping[str, Arrangement] = {
    "sidebar": Arrangement(sidebar_layout, _register_sidebar),
    "cockpit": Arrangement(cockpit_layout, _register_cockpit),
    "cockpit-docked": Arrangement(
        functools.partial(cockpit_layout, docked=True), _register_cockpit
    ),
}


def not_found(path: str, pages: list[Page]) -> html.Div:
    """Return a page for an unknown address, with the links to every page."""
    links = [html.Li(dcc.Link(p.title, href=p.path)) for p in pages]
    return html.Div([html.H3(f"No page at {path}"), html.Ul(links)], className="main")
