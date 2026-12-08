"""The app: one page per description, every histogram loaded and checked once, the first page at ``/``."""

from collections.abc import Callable, Mapping
from pathlib import Path

from dash import Dash, Input, Output, State, dcc, html

from . import callbacks, data, export, layout
from . import controls as controls_
from . import statistics as statistics_
from . import steps as steps_
from .spec import Page, Statistic, check, validate
from .views import View, facts, merged, offered


class PageError(ValueError):
    """Raised when page descriptions do not fit their histograms (every problem listed)."""


def build(
    pages: list[Page],
    title: str,
    *,
    views: Mapping[str, Mapping[str, View]] | None = None,
    steps: Mapping[str, Callable | None] | None = None,
    statistics: Mapping[str, Statistic | None] | None = None,
    cards: int = 4,
    arrangement: str | layout.Arrangement = "sidebar",
    thousands_separator: str = ",",
    renderers: export.Renderers | None = None,
) -> Dash:
    """Return the app: every page checked against its histogram, each histogram loaded once.

    - ``views``: slot -> key -> ``View``, added to the defaults (``views.VIEWS``) or
      replacing those of the same key; a new slot gets its own figure;
    - ``steps``: name -> step group (``Page -> {key: Step}``), added to the defaults
      (``steps.GROUPS``, whose order is the order the steps apply in) or replacing
      those of the same name; ``None`` drops a group;
    - ``statistics``: key -> ``Statistic``, added to the standard ones
      (``statistics.standard``) on every distribution page or replacing those of the
      same key; ``None`` drops one; a page's own statistics come after;
    - ``cards``: the most cards (composed series) a page holds; 1: no adding;
    - ``arrangement``: where the controls are placed, a name of
      ``layout.ARRANGEMENTS`` (``"sidebar"``, ``"cockpit"``, ``"cockpit-docked"``) or an
      ``Arrangement``;
    - ``thousands_separator``: in the facets' weights;
    - ``renderers``: the project's figure files per kind of view table (``export``):
      each chart's save panel draws its table with the renderer of its kind; none: the
      data only.

    The control groups (``controls.GROUPS``), the kinds of control
    (``layout.COMPONENTS``), the comparers (``comparers.COMPARERS``) and the cascade
    (``state.cascade``) are the modules' own: a project changes them there.

    Raises ``PageError`` with every problem found.
    """
    registry = merged(views)
    step_groups = steps_.merged(steps)
    placement = (
        layout.ARRANGEMENTS[arrangement]
        if isinstance(arrangement, str)
        else arrangement
    )
    kinds = layout.COMPONENTS
    pages = [statistics_.resolved(page, statistics) for page in pages]
    problems = [p for page in pages for p in validate(page)]
    for field in ("name", "path"):
        values = [getattr(page, field) for page in pages]
        problems += [
            f"two pages share the {field} {v!r}"
            for v in sorted(set(values))
            if values.count(v) > 1
        ]
    if problems:
        raise PageError("\n".join(problems))
    # pages with the same loader share one histogram
    loaded = {}
    for page in pages:
        if page.load not in loaded:
            loaded[page.load] = data.load(page)
    histograms = {page.name: loaded[page.load] for page in pages}
    offers, page_controls, page_steps = {}, {}, {}
    for page in pages:
        h = histograms[page.name]
        problems += check(page, h)
        have = facts(page, h)
        offers[page.name] = {
            slot: offered(slot_views, have) for slot, slot_views in registry.items()
        }
        for slot, key in page.views.items():
            if key not in offers[page.name].get(slot, {}):
                problems.append(
                    f"{page.name}: the view {key!r} is not one the slot {slot!r} offers"
                )
        page_steps[page.name] = steps_.offered(page, step_groups)
        setting = controls_.Setting(
            page,
            data.periods(h, page),
            offers[page.name],
            registry,
            page_steps[page.name],
            cards,
        )
        try:
            page_controls[page.name] = controls_.collect(setting, controls_.GROUPS)
        except ValueError as error:
            problems.append(str(error))
            continue
        problems += [
            f"{page.name}: control {c.key!r} has a kind without a component: {c.kind!r}"
            for c in page_controls[page.name]
            if c.kind not in kinds
        ]
    if problems:
        raise PageError("\n".join(problems))

    # the pages are drawn on navigation, so their components exist only then
    app = Dash(
        __name__,
        title=title,
        suppress_callback_exceptions=True,
        assets_folder=str(Path(__file__).parent / "assets"),
    )
    for page in pages:
        prepare = data.preparer(page, histograms[page.name])
        composition = {"steps": page_steps[page.name], "most": cards}
        callbacks.register(
            app,
            page,
            prepare,
            registry,
            offers[page.name],
            page_controls[page.name],
            separator=thousands_separator,
            renderers=renderers,
            **composition,
        )
        if placement.register is not None:
            placement.register(app, page, page_controls[page.name], kinds)
    app.layout = html.Div([dcc.Location(id="url"), html.Div(id="page")])
    by_path = {page.path: page for page in pages}

    @app.callback(
        Output("page", "children"), Input("url", "pathname"), State("url", "search")
    )
    def show(path: str, search: str | None) -> html.Div:
        """Draw a page, at the values of a shared link (``?s=``, coerced: a link of another version draws the defaults where it does not fit) if it has them."""
        if path in (None, "", "/") and "/" not in by_path:
            path = pages[0].path
        page = by_path.get(path)
        if page is None:
            return layout.not_found(path, pages)
        found = page_controls[page.name]
        values, _ = controls_.decode(page.name, search, found)
        return placement.layout(page, pages, found, offers[page.name], kinds, values)

    return app
