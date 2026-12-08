"""The page as a cockpit backend (``binstats.viz.backend``): conformance, parity with the own app, write-backs, links.

The conformance check and the cockpit's state functions come from dash-cockpit, a
test-only dependency; skipped without it.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("dash")
pytest.importorskip("dash_cockpit")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "viz_demo"))

import pages
from dash_cockpit.core import as_backend, check_backend
from dash_cockpit.core.controls import sections
from dash_cockpit.core.saved import decode_link, encode_link
from dash_cockpit.core.state import (
    handle_event,
    index,
    inherited,
    resolve,
    run_node,
    set_values,
    write,
)

from binstats.viz import build, controls, data, keys, state, steps, views
from binstats.viz.backend import GROUP, backend, facet_key
from binstats.viz.layout import cid

PAGE = pages.AMOUNTS
GROUP_ID, TILE = "amounts-1", "amounts-2"


@pytest.fixture(scope="module")
def backends() -> dict:
    return {PAGE.name: as_backend(backend(PAGE))}


@pytest.mark.parametrize("page", pages.PAGES, ids=lambda p: p.name)
def test_every_demo_page_conforms(page):
    found = as_backend(backend(page))
    assert check_backend(found) == []
    assert list(found.groups) == [GROUP]


def test_the_backend_imports_no_cockpit_and_no_dash():
    code = "import sys; import binstats.viz.backend; print('dash' in sys.modules, 'dash_cockpit' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip().splitlines()[-1] == "False False"


def test_a_tile_may_own_what_its_chart_owns_in_the_own_app(backends):
    found = backends[PAGE.name]
    assert {slot: view.ownable for slot, view in found.views.items()} == {
        "chart": ("by", "period", "ref", "min_count"), "distribution": ("by", "period", "min_count"), "map": ("period", "ref", "min_count"),
        "weights": (), "data": (),
    }  # fmt: skip
    assert [c.key for c in inherited(_state("chart"), TILE, backends)] == [
        "by",
        "period",
        "ref",
        "min_count",
    ]
    # a key the tile may not own is written into the group
    after, _ = write(
        set_values(_state("chart"), TILE, {keys.card(0, "stat"): ["mean"]}),
        TILE,
        {keys.card(0, "stat"): ["median"]},
        backends,
    )
    assert index(after)[GROUP_ID]["values"][keys.card(0, "stat")] == ["median"]


def test_the_group_controls_are_in_the_own_apps_sections(backends):
    controls = backends[PAGE.name].groups[GROUP].controls
    found = {name: [c.key for c in members] for name, members in sections(controls)}
    assert list(found) == [
        "Series 1",
        "Series 2",
        "Series 3",
        "Series 4",
        "View",
        "Period",
        "Bins",
        "Filters",
    ]
    assert all(
        k.startswith(keys.card(0, "")) or k == "duplicate:0" for k in found["Series 1"]
    )
    assert (
        {"by", "add"} <= set(found["View"])
        and found["Period"] == ["period", "ref"]
        and "clear" in found["Filters"]
    )
    assert "duplicate:1" in found["Series 2"] and all(c.section for c in controls)
    # a tile's own controls have no section: drawn as they are
    assert {c.section for c in backends[PAGE.name].views["chart"].controls} == {""}


def _state(slot: str, group: dict | None = None, tile: dict | None = None) -> dict:
    nodes = [
        {
            "id": GROUP_ID,
            "backend": PAGE.name,
            "group": GROUP,
            "values": dict(group or {}),
        },
        {
            "id": TILE,
            "backend": PAGE.name,
            "view": slot,
            "parent": GROUP_ID,
            "values": dict(tile or {}),
        },
    ]
    return {"v": 1, "nodes": nodes}


def _figure(backends: dict, state_: dict, node: str = TILE) -> dict:
    elements = run_node(state_, node, backends)
    assert elements[0]["kind"] == "figure", elements
    return elements[0]["data"]


# ---------------------------------------------------------------------------
# Parity: the backend's figure is the one the own app draws for the same values
# ---------------------------------------------------------------------------


def _pid(id_: object) -> str:
    return (
        id_
        if isinstance(id_, str)
        else json.dumps(id_, sort_keys=True, separators=(",", ":"))
    )


@pytest.fixture(scope="module")
def own() -> tuple:
    app = build([PAGE], "Test")
    h = data.load(PAGE)
    offers = {
        slot: views.offered(v, views.facts(PAGE, h)) for slot, v in views.VIEWS.items()
    }
    found = controls.collect(
        controls.Setting(
            PAGE, data.periods(h, PAGE), offers, views.VIEWS, steps.offered(PAGE), 4
        ),
        controls.GROUPS,
    )
    return app, controls.defaults(found)


def _own_figure(
    own: tuple, slot: str, values: dict, checked: dict | None = None
) -> dict:
    """Return the figure the own app's callback draws in ``slot`` for the stored values and the facets' checked values."""
    app, start = own
    graph = cid(PAGE.name, "graph", slot)
    key = next(k for k in app.callback_map if k == f"{_pid(graph)}.figure")
    every = {**state.everything(PAGE), **(checked or {})}
    store = cid(PAGE.name, "values")
    inputs = [
        {
            "id": store,
            "property": "data",
            "value": {"values": {**start, **values}, "changed": []},
        },
        *[
            {"id": cid(PAGE.name, "facet", k), "property": "value", "value": v}
            for k, v in every.items()
        ],
    ]
    body = {
        "output": key,
        "outputs": {"id": graph, "property": "figure"},
        "inputs": inputs,
        "state": [],
        "changedPropIds": [f"{_pid(store)}.data"],
    }
    response = app.server.test_client().post("/_dash-update-component", json=body)
    return response.get_json()["response"][_pid(graph)]["figure"]


def _traces(figure: dict) -> list:
    return [
        (t.get("name"), t.get("x"), t.get("y"), t.get("z"), t.get("locations"))
        for t in figure["data"]
    ]


REGION = facet_key("region", None)
SOME = ["'A'", "'B'", "'C'"]
SERIES_2 = {
    keys.card(1, "on"): True,
    keys.card(1, "stat"): ["mean"],
    keys.card(0, "stat"): ["median", "q90"],
}
CASES = [
    ("chart", {}, {keys.view("chart"): "fan"}),
    ("chart", {}, {keys.view("chart"): "lines"}),
    ("chart", {"by": ["region"], **SERIES_2}, {keys.view("chart"): "lines"}),
    ("chart", {keys.card(0, "post"): ["rolling"]}, {keys.view("chart"): "band_shares"}),
    ("distribution", {"period": "2024-06-01"}, {}),
    ("map", {keys.card(0, "stat"): ["gini"]}, {}),
    ("map", {REGION: SOME}, {}),
    (
        "chart",
        {REGION: SOME},
        {
            keys.view("chart"): "fan",
            keys.option("chart", "fan", "quantiles"): "quartiles",
        },
    ),
]


@pytest.mark.parametrize(("slot", "group", "tile"), CASES)
def test_a_tile_draws_what_the_own_app_draws(backends, own, slot, group, tile):
    mine = _figure(backends, _state(slot, group, tile))
    values = {k: v for k, v in {**group, **tile}.items() if not k.startswith("facet:")}
    checked = {
        k.removeprefix("facet:"): v for k, v in group.items() if k.startswith("facet:")
    }
    assert _traces(mine) == _traces(_own_figure(own, slot, values, checked))
    assert mine["data"]


def test_the_headline_statistic_is_the_own_apps(backends, own):
    # the median over time of the lines view, the selection's headline
    mine = _figure(backends, _state("chart", {"by": []}, {keys.view("chart"): "lines"}))
    theirs = _own_figure(own, "chart", {"by": [], keys.view("chart"): "lines"})
    assert len(mine["data"]) == 1 and mine["data"][0]["y"] == theirs["data"][0]["y"]


# ---------------------------------------------------------------------------
# Tiles and write-backs
# ---------------------------------------------------------------------------


def test_two_tiles_of_one_slot_diverge(backends):
    state_ = _state("chart", {}, {keys.view("chart"): "fan"})
    state_["nodes"].append(
        {
            "id": "amounts-3",
            "backend": PAGE.name,
            "view": "chart",
            "parent": GROUP_ID,
            "values": {
                keys.view("chart"): "fan",
                keys.option("chart", "fan", "quantiles"): "quartiles",
            },
        }
    )
    many, quartiles = _figure(backends, state_), _figure(backends, state_, "amounts-3")
    assert len(many["data"]) > len(quartiles["data"])


def test_a_tile_that_owns_a_setting_sets_it_for_itself(backends):
    state_ = _state("chart", {"by": []}, {keys.view("chart"): "lines"})
    state_["nodes"].append(
        {
            "id": "amounts-3",
            "backend": PAGE.name,
            "view": "chart",
            "parent": GROUP_ID,
            "values": {keys.view("chart"): "lines"},
        }
    )
    owned = set_values(state_, "amounts-3", {"by": ["group"]})
    assert len(_figure(backends, owned)["data"]) == 1
    assert len(_figure(backends, owned, "amounts-3")["data"]) == len(
        pages.synthetic.GROUPS
    )


def test_a_click_on_the_map_selects_the_region_in_the_group(backends):
    state_ = _state("map")
    figure = _figure(backends, state_)
    region = figure["data"][0]["locations"][0]
    click = {
        "points": [
            {"location": region, "customdata": figure["data"][0]["customdata"][0]}
        ]
    }
    after, notes = handle_event(
        state_, TILE, {"type": "click", "source": "map", "data": click}, backends
    )
    assert notes == [] and index(after)[GROUP_ID]["values"][REGION] == [
        state.encode(region)
    ]
    assert TILE not in [n["id"] for n in after["nodes"] if n["values"].get(REGION)]
    # a second click on it selects every region again
    again, _ = handle_event(
        after, TILE, {"type": "click", "source": "map", "data": click}, backends
    )
    assert len(index(again)[GROUP_ID]["values"][REGION]) == len(
        PAGE.facets["region"].labels
    )


def test_the_facets_actions_check_all_or_none(backends):
    state_ = _state("chart", {REGION: SOME})
    action = {"type": "action", "data": 1}
    none, _ = handle_event(
        state_, GROUP_ID, {**action, "source": "none:region|"}, backends
    )
    assert index(none)[GROUP_ID]["values"][REGION] == []
    assert "Nothing to show" in json.dumps(_figure(backends, none))
    every, _ = handle_event(none, GROUP_ID, {**action, "source": "clear"}, backends)
    assert index(every)[GROUP_ID]["values"][REGION] == state.everything(PAGE)["region|"]


def test_add_and_duplicate_a_series(backends, own):
    state_ = _state(
        "chart",
        {"by": [], keys.card(0, "stat"): ["mean"]},
        {keys.view("chart"): "lines"},
    )
    added, notes = handle_event(
        state_, GROUP_ID, {"type": "action", "source": "add", "data": 1}, backends
    )
    assert notes == [] and resolve(added, TILE, backends)[0][keys.card(1, "on")] is True
    copied, _ = handle_event(
        added,
        GROUP_ID,
        {"type": "action", "source": "duplicate:0", "data": 1},
        backends,
    )
    values = resolve(copied, TILE, backends)[0]
    assert values[keys.card(2, "on")] is True and values[keys.card(2, "stat")] == [
        "mean"
    ]
    group = index(copied)[GROUP_ID]["values"]
    assert _traces(_figure(backends, copied)) == _traces(
        _own_figure(own, "chart", {**group, keys.view("chart"): "lines"})
    )
    # a series' controls are shown only while it is
    control = next(
        c
        for c in backends[PAGE.name].groups[GROUP].controls
        if c.key == keys.card(3, "stat")
    )
    assert (keys.card(3, "on"), (True,)) in control.when


def test_a_number_of_handles_respreads_its_slider(backends):
    handles, q = keys.param(0, "quantile", "handles"), keys.param(0, "quantile", "q")
    state_ = set_values(_state("chart"), GROUP_ID, {handles: 5})
    after, _ = handle_event(
        state_, GROUP_ID, {"type": "change", "source": handles, "data": 5}, backends
    )
    assert index(after)[GROUP_ID]["values"][q] == [0.1, 0.3, 0.5, 0.7, 0.9]


def test_a_link_reproduces_every_tile(backends):
    state_ = _state(
        "chart",
        {REGION: SOME, "by": ["region"], **SERIES_2},
        {keys.view("chart"): "fan"},
    )
    state_["nodes"].append(
        {
            "id": "amounts-3",
            "backend": PAGE.name,
            "view": "map",
            "parent": GROUP_ID,
            "values": {},
        }
    )
    for follow in (False, True):
        back, page, notes = decode_link(
            encode_link(state_, backends, page=GROUP_ID, follow_defaults=follow)
        )
        assert notes == [] and page == GROUP_ID
        for node in (TILE, "amounts-3"):
            assert (
                resolve(back, node, backends)[0] == resolve(state_, node, backends)[0]
            )
            assert _traces(_figure(backends, back, node)) == _traces(
                _figure(backends, state_, node)
            )


def test_a_download_has_the_table_the_view_draws(backends):
    elements = run_node(
        _state("chart", {}, {keys.view("chart"): "fan"}), TILE, backends, export=True
    )
    assert elements[0]["export_kind"] == "fan"
    assert elements[0]["table"]["rows"] and "value" in elements[0]["table"]["columns"]
    json.dumps(elements, allow_nan=False)


# ---------------------------------------------------------------------------
# Errors and descriptions
# ---------------------------------------------------------------------------


def _broken(view_state):
    raise ValueError("no bins left")


BROKEN = views.View("Broken", frozenset(), _broken)


def test_a_failing_view_shows_the_errors_type_and_message_as_the_own_app():
    from binstats.viz import callbacks

    found = {PAGE.name: as_backend(backend(PAGE, views={"chart": {"broken": BROKEN}}))}
    state_ = _state("chart", {}, {keys.view("chart"): "broken"})
    mine = _figure(found, state_)
    assert (
        mine["layout"]["annotations"][0]["text"]
        == "Broken: cannot be drawn for this selection (ValueError: no bins left)"
    )
    view_state = state.view_state(
        PAGE,
        data.preparer(PAGE, data.load(PAGE)),
        {},
        list(state.everything(PAGE).values()),
        slot="chart",
    )
    assert mine == json.loads(callbacks.draw(BROKEN, view_state).to_json())
    # a download of a failing view carries the note, no table
    elements = run_node(state_, TILE, found, export=True)
    assert elements[0]["data"] == mine and "table" not in elements[0]


def test_every_tile_describes_its_page_by_its_about(backends):
    assert PAGE.about
    assert {v.description for v in backends[PAGE.name].views.values()} == {PAGE.about}
