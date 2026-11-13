"""The example cockpit (``examples/viz_demo/cockpit.py``): every tile of its start state draws; skipped without dash-cockpit."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("dash_mantine_components")
pytest.importorskip("dash_cockpit")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "viz_demo"))

import cockpit  # noqa: E402
import dash_cockpit  # noqa: E402
import pages  # noqa: E402
from dash_cockpit.core import as_backend  # noqa: E402
from dash_cockpit.core.state import run_node  # noqa: E402

from binstats_viz.backend import backend  # noqa: E402


def test_the_example_cockpit_draws_every_tile():
    found = {b["id"]: as_backend(b) for b in (backend(pages.AMOUNTS), backend(pages.GROWTH))}
    assert dash_cockpit.build(list(found.values()), title="Test", start=cockpit.START).layout is not None
    for node in cockpit.START["nodes"]:
        if "view" in node:
            elements = run_node(cockpit.START, node["id"], found)
            assert [e["kind"] for e in elements] == ["figure"], (node["id"], elements)
