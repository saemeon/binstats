"""Two of the demo's pages in a compute cockpit (dash-cockpit), each page a group of tiles.

Needs dash-cockpit (``uv sync --group test`` installs it from ``../dash-cockpit``). Run
``uv run python examples/viz_demo/cockpit.py [port]`` (8050), then open
http://127.0.0.1:8050. The amounts page has two fan charts with their own settings; a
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
            "id": "amounts-1",
            "backend": "amounts",
            "group": GROUP,
            "title": "Amounts",
            "values": {},
        },
        {
            "id": "amounts-2",
            "backend": "amounts",
            "view": "chart",
            "parent": "amounts-1",
            "title": "Percentiles",
            "values": {FAN: "fan"},
        },
        {
            "id": "amounts-3",
            "backend": "amounts",
            "view": "chart",
            "parent": "amounts-1",
            "title": "Quartiles",
            "values": {FAN: "fan", QUANTILES: "quartiles"},
        },
        {
            "id": "amounts-4",
            "backend": "amounts",
            "view": "map",
            "parent": "amounts-1",
            "values": {},
        },
        {
            "id": "amounts-5",
            "backend": "amounts",
            "view": "chart",
            "parent": "amounts-1",
            "title": "Lines",
            "values": {FAN: "lines"},
        },
        {
            "id": "amounts-6",
            "backend": "amounts",
            "view": "distribution",
            "parent": "amounts-1",
            "values": {},
        },
        {
            "id": "growth-1",
            "backend": "growth",
            "group": GROUP,
            "title": "Growth",
            "values": {},
        },
        {
            "id": "growth-2",
            "backend": "growth",
            "view": "chart",
            "parent": "growth-1",
            "title": "Percentiles",
            "values": {FAN: "fan"},
        },
        {
            "id": "growth-3",
            "backend": "growth",
            "view": "map",
            "parent": "growth-1",
            "values": {},
        },
        {
            "id": "growth-4",
            "backend": "growth",
            "view": "flows",
            "parent": "growth-1",
            "values": {},
        },
        {
            "id": "growth-5",
            "backend": "growth",
            "view": "distribution",
            "parent": "growth-1",
            "values": {},
        },
    ],
}

#: The pages' backends, each made on the first visit of its page.
BACKENDS = [
    dash_cockpit.Lazy(page.name, partial(backend, page), page.title)
    for page in (pages.AMOUNTS, pages.GROWTH)
]

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8050
    app = dash_cockpit.build(BACKENDS, title="binstats.viz in a cockpit", start=START)
    # one request at a time: plotly builds figures with state that is not thread-safe
    app.run(port=port, debug=False, threaded=False)
