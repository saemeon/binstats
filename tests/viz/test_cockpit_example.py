"""The example cockpit (``examples/viz_demo/cockpit.py``): every tile of its start state draws, and its pinned link round-trips; skipped without dash-cockpit."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("dash_mantine_components")
pytest.importorskip("dash_cockpit")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "viz_demo"))

import cockpit
import dash_cockpit
from dash_cockpit.core import as_backend
from dash_cockpit.core.saved import (
    COMPRESSED,
    decode_link,
    encode_link,
    encode_token,
    pin,
    too_long,
)
from dash_cockpit.core.state import resolve, run_node

TILES = [n["id"] for n in cockpit.START["nodes"] if "view" in n]


@pytest.fixture(scope="module")
def backends() -> dict:
    return {lazy.id: as_backend(lazy.load()) for lazy in cockpit.BACKENDS}


def test_the_example_cockpit_builds_without_loading_a_page():
    calls = []
    lazy = [
        dash_cockpit.Lazy(b.id, lambda b=b: calls.append(b.id), b.title)
        for b in cockpit.BACKENDS
    ]
    assert (
        dash_cockpit.build(lazy, title="Test", start=cockpit.START).layout is not None
    )
    assert calls == []


def test_the_example_cockpit_draws_every_tile(backends):
    for node in TILES:
        elements = run_node(cockpit.START, node, backends)
        assert [e["kind"] for e in elements] == ["figure"], (node, elements)


def test_the_pinned_link_of_both_pages_round_trips_compressed(backends):
    query = encode_link(cockpit.START, backends, page="growth-1")
    pinned = pin(cockpit.START, backends)
    # the plain token is over the cockpit's limit; the compressed one is not
    assert (
        len(
            encode_token(
                {"v": 1, "nodes": pinned["nodes"], "page": "growth-1"}, compress=False
            )
        )
        > 16_000
    )
    assert query.startswith("?s=" + COMPRESSED) and too_long(query) is None
    found, page, notes = decode_link(query)
    assert (
        notes == []
        and page == "growth-1"
        and found == {"v": 1, "nodes": pinned["nodes"]}
    )
    for node in TILES:
        assert (
            resolve(found, node, backends)[0]
            == resolve(cockpit.START, node, backends)[0]
        )
