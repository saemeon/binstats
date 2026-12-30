"""The pictures of the documentation's page "Views": every view of the viewer, drawn on the demo's pages.

Needs kaleido (``uv pip install kaleido``) and Chrome. Run
``uv run python examples/viz_demo/gallery.py [folder]`` (default: ``docs/images/views``)
after a change to a view or to the demo's data; it writes ``<slot>-<view>.webp``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # pages, synthetic

import pages
import plotly.graph_objects as go
import plotly.io as pio

from binstats.viz import VIEWS
from binstats.viz.backend import backend
from binstats.viz.views import facts, offered

FOLDER = Path(__file__).resolve().parents[2] / "docs" / "images" / "views"
SIZE = {"width": 900, "height": 480}

#: The views whose picture needs a page or values of its own; the others are drawn on
#: the first page that offers them, at the page's first values.
SHOWN = {
    ("chart", "lines"): (pages.RIDES, {}),
    ("chart", "panels"): (pages.RIDES, {}),
    ("chart", "time_by_group"): (pages.DELAYS, {"by": ["region"]}),
    ("chart", "diverging"): (pages.DELAYS, {}),
    ("chart", "scatter"): (pages.DELAYS, {"by": ["region"]}),
    ("chart", "group_bars"): (pages.DELAYS, {"by": ["trip"]}),
    ("chart", "decomposition"): (pages.RIDES, {}),
    ("chart", "shapley"): (pages.RIDES, {}),
    ("chart", "fixed"): (pages.RIDES, {}),
    ("chart", "contributions"): (pages.RIDES, {"card:0:stat": ["mean"]}),
    ("chart", "weight_growth"): (pages.RIDES, {}),
    ("distribution", "shares"): (pages.RIDES, {}),
    ("distribution", "cdf"): (pages.RIDES, {}),
    ("distribution", "ridges"): (pages.DELAYS, {"by": ["trip"]}),
    ("distribution", "boxplot"): (pages.DELAYS, {"by": ["trip"]}),
    ("distribution", "quantile_curves"): (pages.RIDES, {}),
    ("chart", "parts"): (pages.POWER, {"by": []}),
    ("weights", "weights"): (pages.RIDES, {}),
}


def draw(slot: str, view: str, backends: dict) -> go.Figure:
    """Return the figure of a view, as the app draws it."""
    first = next(
        (p for p in pages.PAGES if view in offered(VIEWS[slot], facts(p, p.load()))),
        None,
    )
    page, values = SHOWN.get((slot, view), (first, {}))
    run = backends[page.name]["views"][slot]["run"]
    element = run({**values, f"view:{slot}": view}, {})[0]
    return go.Figure(element["data"])


def write(folder: Path) -> list[Path]:
    """Write every view's picture to ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    backends = {page.name: backend(page) for page in pages.PAGES}
    keys = [(slot, view) for slot, views in VIEWS.items() for view in views]
    figures = [draw(slot, view, backends) for slot, view in keys]
    paths = [folder / f"{slot}-{view}.webp" for slot, view in keys]
    for path in paths:
        path.unlink(missing_ok=True)  # an old picture would hide a missing one
    for _ in range(3):  # kaleido sometimes leaves out a picture without an error
        left = [i for i, path in enumerate(paths) if not path.exists()]
        if left:
            pio.write_images(
                [figures[i] for i in left], [paths[i] for i in left], **SIZE
            )
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        msg = f"not drawn: {', '.join(missing)}"
        raise RuntimeError(msg)
    return paths


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER
    print(f"{len(write(out))} pictures in {out}")
