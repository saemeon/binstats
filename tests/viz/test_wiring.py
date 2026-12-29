"""The Dash wiring of ``binstats.viz``: the registered callbacks, driven as the browser drives them.

Each test posts to Dash's update endpoint (``/_dash-update-component`` on the Flask test
client), with the pattern-matched inputs, states and outputs the renderer sends; skipped
without ``dash``.
"""

import base64
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("dash")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "viz_demo"))

import pages

from binstats.viz import (
    build,
    comparers,
    controls,
    data,
    keys,
    layout,
    state,
    steps,
    views,
)
from binstats.viz.export import Renderers
from binstats.viz.layout import cid

PAGE = pages.RIDES


def _pid(id_: object) -> str:
    return (
        id_
        if isinstance(id_, str)
        else json.dumps(id_, sort_keys=True, separators=(",", ":"))
    )


def _prop(id_: object, name: str) -> str:
    return f"{_pid(id_)}.{name}"


def _item(id_: object, name: str, value: object = None, *, out: bool = False) -> dict:
    return (
        {"id": id_, "property": name}
        if out
        else {"id": id_, "property": name, "value": value}
    )


def _dispatch(
    app: object,
    key: str,
    inputs: list,
    state_: list,
    outputs: object,
    changed: list[str],
) -> dict:
    """Return a callback's response by ``id.prop`` ({} for no update)."""
    body = {
        "output": key,
        "outputs": outputs,
        "inputs": inputs,
        "state": state_,
        "changedPropIds": changed,
    }
    response = app.server.test_client().post("/_dash-update-component", json=body)
    assert response.status_code in (200, 204), response.data[:500]
    return (
        response.get_json().get("response", {}) if response.status_code == 200 else {}
    )


def _key(app: object, *fragments: str) -> str:
    found = [k for k in app.callback_map if all(f in k for f in fragments)]
    assert len(found) == 1, (fragments, found)
    return found[0]


def _drawn(tree: object) -> list[tuple[dict, object]]:
    """Return ``[(id, value)]`` of the control components in a layout, in order."""
    found = []

    def walk(node: object) -> None:
        if node is None or isinstance(node, str | int | float | bool):
            return
        if isinstance(node, list | tuple):
            for child in node:
                walk(child)
            return
        id_ = getattr(node, "id", None)
        if (
            isinstance(id_, dict)
            and id_.get("role") == "control"
            and id_.get("page") == PAGE.name
        ):
            found.append((id_, json.loads(json.dumps(getattr(node, "value", None)))))
        walk(getattr(node, "children", None))

    walk(tree)
    return found


@pytest.fixture(scope="module")
def cockpit() -> tuple:
    app = build([PAGE], "Test", arrangement="cockpit")
    h = data.load(PAGE)
    offers = {
        slot: views.offered(v, views.facts(PAGE, h)) for slot, v in views.VIEWS.items()
    }
    setting = controls.Setting(
        PAGE, data.periods(h, PAGE), offers, views.VIEWS, steps.offered(PAGE), 4
    )
    found = controls.collect(setting, controls.GROUPS)
    return app, found, offers


def _sync(app: object, present: list, stored: dict, changed: list[str]) -> dict:
    key = _key(app, '"role":"values"}.data', '"role":"control"}.value')
    inputs = [[_item(i, "value", v) for i, v in present], [], []]
    state_ = [
        [_item(i, "id", i) for i, _ in present],
        _item(cid(PAGE.name, "values"), "data", stored),
    ]
    outputs = [
        _item(cid(PAGE.name, "values"), "data", out=True),
        [_item(i, "value", out=True) for i, _ in present],
    ]
    return _dispatch(app, key, inputs, state_, outputs, changed)


def test_a_change_reaches_the_store_and_an_opened_panel_changes_nothing(cockpit):
    app, found, offers = cockpit
    stored = {"values": controls.defaults(found), "changed": []}
    sidebar = _drawn(
        layout.cockpit_layout(PAGE, [PAGE], found, offers, layout.COMPONENTS, {})
    )
    _, body = layout.opened_section(
        PAGE, found, layout.COMPONENTS, keys.section(0), stored["values"]
    )
    panel = _drawn(body)
    assert panel and not {i["key"] for i, _ in panel} & {i["key"] for i, _ in sidebar}
    present = [*sidebar, *panel]
    # the panel's components appear: they report what the store holds, nothing changes
    assert _sync(app, present, stored, [_prop(i, "value") for i, _ in panel]) == {}
    stat = cid(PAGE.name, "control", keys.card(0, "stat"))
    response = _sync(
        app,
        [(i, ["mean", "gini"] if i == stat else v) for i, v in present],
        stored,
        [_prop(stat, "value")],
    )
    new = response[_pid(cid(PAGE.name, "values"))]["data"]
    assert new["changed"] == [keys.card(0, "stat")] and new["values"][
        keys.card(0, "stat")
    ] == ["mean", "gini"]
    # closed and opened again: the panel shows the stored value
    _, body = layout.opened_section(
        PAGE, found, layout.COMPONENTS, keys.section(0), new["values"]
    )
    assert {i["key"]: v for i, v in _drawn(body)}[keys.card(0, "stat")] == [
        "mean",
        "gini",
    ]


def test_a_switch_own_starts_from_the_page_value(cockpit):
    app, found, _ = cockpit
    stored = {"values": {**controls.defaults(found), "by": ["region"]}, "changed": []}
    switch, copy = (
        cid(PAGE.name, "control", keys.plot("chart", "own:by")),
        cid(PAGE.name, "control", keys.plot("chart", "by")),
    )
    response = _sync(
        app, [(switch, [True]), (copy, ["bike"])], stored, [_prop(switch, "value")]
    )
    assert response[_pid(cid(PAGE.name, "values"))]["data"]["values"][
        keys.plot("chart", "by")
    ] == ["region"]
    assert response[_pid(copy)]["value"] == ["region"]


def test_show_controls_returns_one_style_per_box_present(cockpit):
    app, found, _ = cockpit
    key = _key(app, '"role":"box"}.style', "control_notes")
    stored = {"values": controls.defaults(found), "changed": []}
    for sections in (
        ("page",),
        ("page", keys.section(0)),
        ("page", keys.plot_section("chart")),
    ):
        boxes = [cid(PAGE.name, "box", c.key) for c in found if c.section in sections]
        outputs = [
            [_item(b, "style", out=True) for b in boxes],
            _item(cid(PAGE.name, "control_notes"), "children", out=True),
        ]
        response = _dispatch(
            app,
            key,
            [_item(cid(PAGE.name, "values"), "data", stored)],
            [],
            outputs,
            [_prop(cid(PAGE.name, "values"), "data")],
        )
        styles = {
            json.loads(k)["key"]: v["style"]
            for k, v in response.items()
            if '"box"' in k
        }
        assert set(styles) == {b["key"] for b in boxes}


def _panel(
    app: object,
    found: list,
    trigger: tuple,
    opened: object,
    values: dict,
    drawn: list = (),
) -> dict:
    key = _key(app, '"role":"panel"}.style')
    gears = [cid(PAGE.name, "gear", s) for s in ("map", "chart", "distribution")]
    opens = [cid(PAGE.name, "open", str(i)) for i in range(4)]
    clicked, prop = trigger
    store = {"values": values, "changed": []}
    inputs = [
        [_item(g, "n_clicks", 1 if g == clicked else None) for g in gears],
        [_item(o, "n_clicks", 1 if o == clicked else None) for o in opens],
        _item(cid(PAGE.name, "close"), "n_clicks", None),
        _item(cid(PAGE.name, "values"), "data", store),
    ]
    state_ = [
        _item(cid(PAGE.name, "opened"), "data", opened),
        [_item(i, "value", v) for i, v in drawn],
        [_item(i, "id", i) for i, _ in drawn],
    ]
    outputs = [
        _item(cid(PAGE.name, r), p, out=True)
        for r, p in (
            ("panel", "style"),
            ("panel_title", "children"),
            ("panel_body", "children"),
            ("opened", "data"),
        )
    ]
    return _dispatch(app, key, inputs, state_, outputs, [_prop(clicked, prop)])


def test_the_panel_opens_closes_and_follows_the_store(cockpit):
    app, found, _ = cockpit
    values = controls.defaults(found)
    opened = _pid(cid(PAGE.name, "opened"))
    response = _panel(
        app, found, (cid(PAGE.name, "gear", "chart"), "n_clicks"), None, values
    )
    assert response[opened]["data"] == "plot:chart" and keys.plot(
        "chart", "own:by"
    ) in json.dumps(response[_pid(cid(PAGE.name, "panel_body"))]["children"])
    # a series that is switched off closes its panel
    response = _panel(
        app,
        found,
        (cid(PAGE.name, "values"), "data"),
        keys.section(1),
        {**values, keys.card(1, "on"): False},
    )
    assert response[opened]["data"] is None
    # a panel behind the store is drawn anew; one in step is left alone
    _, body = layout.opened_section(
        PAGE, found, layout.COMPONENTS, keys.section(0), values
    )
    drawn = _drawn(body)
    newer = {**values, keys.card(0, "stat"): ["mean"]}
    assert _panel(
        app, found, (cid(PAGE.name, "values"), "data"), keys.section(0), newer, drawn
    )
    assert (
        _panel(
            app,
            found,
            (cid(PAGE.name, "values"), "data"),
            keys.section(0),
            values,
            drawn,
        )
        == {}
    )


def test_a_chart_skips_changes_of_another_charts_own_settings():
    app = build([PAGE], "Test")
    key = _key(app, '{"key":"chart","page":"rides","role":"graph"}.figure')
    found = controls.collect(
        controls.Setting(
            PAGE,
            data.periods(data.load(PAGE), PAGE),
            {"chart": {"lines": ""}},
            views.VIEWS,
            steps.offered(PAGE),
            4,
        ),
        controls.GROUPS,
    )
    every = state.everything(PAGE)
    values = controls.defaults(found)

    def redrawn(changed: list[str]) -> bool:
        inputs = [
            _item(
                cid(PAGE.name, "values"), "data", {"values": values, "changed": changed}
            ),
            *[_item(cid(PAGE.name, "facet", k), "value", every[k]) for k in every],
        ]
        return bool(
            _dispatch(
                app,
                key,
                inputs,
                [],
                _item(cid(PAGE.name, "graph", "chart"), "figure", out=True),
                [_prop(cid(PAGE.name, "values"), "data")],
            )
        )

    assert (
        redrawn(["by"])
        and redrawn([keys.plot("chart", "period")])
        and not redrawn([keys.plot("distribution", "by")])
        and not redrawn(["view:map"])
    )


@pytest.mark.parametrize(
    "values",
    [
        {keys.card(1, "on"): "yes"},
        {keys.card(0, "stat"): 3},
        {"zone": 5},
        {"by": "bike"},
    ],
)
def test_a_link_of_another_version_still_draws_the_page(values):
    app = build([PAGE], "Test")
    text = json.dumps(
        {"page": PAGE.name, "values": values}, sort_keys=True, separators=(",", ":")
    )
    search = "?s=" + base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")
    response = _dispatch(
        app,
        "page.children",
        [_item("url", "pathname", PAGE.path)],
        [_item("url", "search", search)],
        _item("page", "children", out=True),
        ["url.pathname"],
    )
    assert response["page"]["children"]


@pytest.mark.parametrize("arrangement", ["sidebar", "cockpit", "cockpit-docked"])
def test_every_fixed_id_a_callback_names_is_drawn(arrangement):
    app = build([PAGE], "Test", arrangement=arrangement)
    response = _dispatch(
        app,
        "page.children",
        [_item("url", "pathname", PAGE.path)],
        [_item("url", "search", "")],
        _item("page", "children", out=True),
        ["url.pathname"],
    )
    drawn = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            props = node.get("props", {})
            if "id" in props:
                drawn.add(_pid(props["id"]))
            walk(props.get("children"))
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(response["page"]["children"])
    drawn |= {"url", "page"}
    missing = set()
    for spec in app.callback_map.values():
        for dep in [*spec["inputs"], *spec["state"]]:
            if "ALL" not in dep["id"] and dep["id"] not in drawn:
                missing.add(dep["id"])
    assert not missing


def _view_state(
    page: object, values: dict, slot: str, memo: dict | None = None
) -> state.ViewState:
    h = data.load(page)
    offers = {s: views.offered(v, views.facts(page, h)) for s, v in views.VIEWS.items()}
    found = controls.collect(
        controls.Setting(
            page, data.periods(h, page), offers, views.VIEWS, steps.offered(page), 4
        ),
        controls.GROUPS,
    )
    coerced, _ = controls.coerce(found, {**controls.defaults(found), **values})
    every = state.everything(page)
    checked = [every[state.slot_key(a, g)] for a, g in state.slots(page)]
    return state.view_state(
        page,
        data.preparer(page, h),
        coerced,
        checked,
        steps=steps.offered(page),
        slot=slot,
        memo=memo,
    )


def test_a_card_compared_with_another_follows_that_card():
    values = {
        keys.card(1, "on"): True,
        keys.card(1, "stat"): ["median"],
        keys.card(0, "stat"): ["mean"],
        keys.card(0, "against"): "card:1",
        keys.card(0, "compare"): "difference",
    }
    memo = data.memo()
    first = _view_state(PAGE, values, "map", memo)
    first.regional(first.first)
    changed = {**values, keys.card(1, "stat"): ["q10"]}
    cached, fresh = (
        _view_state(PAGE, changed, "map", memo),
        _view_state(PAGE, changed, "map"),
    )
    assert (
        cached.regional(cached.first)["value"].to_list()
        == fresh.regional(fresh.first)["value"].to_list()
    )


def test_a_group_comparison_groups_every_view_alike():
    page = pages.DELAYS
    axis = next(iter(comparers.comparable(page)))
    values = {
        "by": [],
        keys.card(0, "against"): "pooled",
        keys.card(0, "along"): axis,
        keys.card(0, "compare"): "difference",
    }
    chart = _view_state(page, values, "chart")
    assert chart.cards[0].by == (axis,)
    assert views.group_bars(chart).data
    curves = views.VIEWS["chart"]["by_percentile"].draw(chart)
    assert (
        len(curves.data) == chart.selection[axis].n_unique()
    )  # one curve per group compared


@pytest.fixture(scope="module")
def saving_app() -> tuple:
    pytest.importorskip("matplotlib")  # the distribution views' figures
    import saving

    app = build([PAGE], "Test", renderers=saving.renderers())
    h = data.load(PAGE)
    offers = {
        slot: views.offered(v, views.facts(PAGE, h)) for slot, v in views.VIEWS.items()
    }
    setting = controls.Setting(
        PAGE, data.periods(h, PAGE), offers, views.VIEWS, steps.offered(PAGE), 4
    )
    return app, controls.collect(setting, controls.GROUPS)


def _save(app: object, found: list, which: str, view: str, fmt: str = "png") -> dict:
    slot = "chart"
    key = _key(app, f'"key":"{slot}","page":"{PAGE.name}","role":"download"}}.data')
    stored = {
        "values": {**controls.defaults(found), keys.view(slot): view},
        "changed": [],
    }
    grids = PAGE.default_grids()
    # every value checked, on each facet's grid
    checked = {
        state.slot_key(axis, grid): [
            state.encode(v)
            for v in PAGE.values(axis, {**grids, axis: grid} if grid else grids)
        ]
        for axis, grid in state.slots(PAGE)
    }
    inputs = [
        _item(
            cid(PAGE.name, "save-data", slot),
            "n_clicks",
            1 if which == "data" else None,
        ),
        _item(
            cid(PAGE.name, "save-figure", slot),
            "n_clicks",
            1 if which == "figure" else None,
        ),
    ]
    state_ = [
        _item(cid(PAGE.name, "values"), "data", stored),
        *(
            _item(cid(PAGE.name, "facet", k), "value", v) for k, v in checked.items()
        ),  # a dict grouping flattens the list
        *(
            _item(cid(PAGE.name, f"save-{k}", slot), "value", v)
            for k, v in (
                ("title", "A title"),
                ("subtitle", None),
                ("sources", "Test"),
                ("size", "publication_full"),
                ("format", fmt),
            )
        ),
    ]
    outputs = [
        _item(cid(PAGE.name, "download", slot), "data", out=True),
        _item(cid(PAGE.name, "save-note", slot), "children", out=True),
    ]
    changed = [
        _prop(
            cid(PAGE.name, "save-data" if which == "data" else "save-figure", slot),
            "n_clicks",
        )
    ]
    return _dispatch(app, key, inputs, state_, outputs, changed)


@pytest.mark.parametrize(
    "view",
    ["lines", "fan", "band_shares", "diverging", "ridges_over_time", "time_by_bins"],
)
def test_a_chart_saves_its_data_and_its_figure(saving_app, view):
    app, found = saving_app
    download = _pid(cid(PAGE.name, "download", "chart"))
    response = _save(app, found, "data", view)
    assert response[download]["data"]["filename"] == f"{PAGE.name}_{view}.csv"
    assert len(response[download]["data"]["content"].splitlines()) > 10
    response = _save(app, found, "figure", view)
    file = response[download]["data"]
    assert file["filename"] == f"{PAGE.name}_{view}.png" and file["base64"]
    assert base64.b64decode(file["content"])[:4] == b"\x89PNG"


@pytest.mark.parametrize("view", ["fan", "band_shares", "ridges_over_time", "lines"])
def test_a_renderer_learns_the_format_of_the_distributions_axis(saving_app, view):
    frames = []

    def render(table, frame, fmt):
        frames.append(frame)
        return b"file"

    kinds = dict.fromkeys(("fan", "shares", "ridge", "lines"), render)
    app = build([PAGE], "Test", renderers=Renderers(kinds=kinds, sizes=("s",)))
    _save(app, saving_app[1], "figure", view)
    # a view's own table comes without a figure, so its unit is said here
    assert [f.get("axisformat") for f in frames] == [PAGE.content.format]
