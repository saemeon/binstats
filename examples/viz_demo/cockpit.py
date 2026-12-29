"""Two of the demo's pages in a compute cockpit (dash-cockpit), each page a group of tiles.

Needs dash-cockpit (``uv sync --group test`` installs it from ``../dash-cockpit``). Run
``uv run python examples/viz_demo/cockpit.py [port]`` (8050), then open
http://127.0.0.1:8050. The rides page has two fan charts with their own settings; a
click on the map selects a region for every tile of the page. Each page's backend is
lazy: its histogram is loaded on the first visit of the page.
"""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # pages, synthetic

import dash_cockpit
import pages

from binstats.viz import keys
from binstats.viz.backend import GROUP, backend

FAN = keys.view("chart")
QUANTILES = keys.option("chart", "fan", "quantiles")

START = {
    "v": 1,
    "nodes": [
        {
            "id": "rides-1",
            "backend": "rides",
            "group": GROUP,
            "title": "Bike rides",
            "values": {},
        },
        {
            "id": "rides-2",
            "backend": "rides",
            "view": "chart",
            "parent": "rides-1",
            "title": "Percentiles",
            "values": {FAN: "fan"},
        },
        {
            "id": "rides-3",
            "backend": "rides",
            "view": "chart",
            "parent": "rides-1",
            "title": "Quartiles",
            "values": {FAN: "fan", QUANTILES: "quartiles"},
        },
        {
            "id": "rides-4",
            "backend": "rides",
            "view": "map",
            "parent": "rides-1",
            "values": {},
        },
        {
            "id": "rides-5",
            "backend": "rides",
            "view": "chart",
            "parent": "rides-1",
            "title": "Lines",
            "values": {FAN: "lines"},
        },
        {
            "id": "rides-6",
            "backend": "rides",
            "view": "distribution",
            "parent": "rides-1",
            "values": {},
        },
        {
            "id": "delays-1",
            "backend": "delays",
            "group": GROUP,
            "title": "Train delays",
            "values": {},
        },
        {
            "id": "delays-2",
            "backend": "delays",
            "view": "chart",
            "parent": "delays-1",
            "title": "Percentiles",
            "values": {FAN: "fan"},
        },
        {
            "id": "delays-3",
            "backend": "delays",
            "view": "map",
            "parent": "delays-1",
            "values": {},
        },
        {
            "id": "delays-4",
            "backend": "delays",
            "view": "flows",
            "parent": "delays-1",
            "values": {},
        },
        {
            "id": "delays-5",
            "backend": "delays",
            "view": "distribution",
            "parent": "delays-1",
            "values": {},
        },
    ],
}

#: The pages' backends, each made on the first visit of its page.
BACKENDS = [
    dash_cockpit.Lazy(page.name, partial(backend, page), page.title)
    for page in (pages.RIDES, pages.DELAYS)
]

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8050
    app = dash_cockpit.build(BACKENDS, title="binstats.viz in a cockpit", start=START)
    # one request at a time: plotly builds figures with state that is not thread-safe
    app.run(port=port, debug=False, threaded=False)
