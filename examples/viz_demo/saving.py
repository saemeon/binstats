"""The demo's figure files: each kind of view table drawn with matplotlib.

Lines and bars with plain matplotlib; the distributions with ``binstats.charts``, on the
table the view downloads as CSV.
"""

import io
from collections.abc import Callable, Mapping

import matplotlib as mpl

mpl.use("Agg")  # files only, no window (the server has no display)

import matplotlib.pyplot as plt
import pandas as pd

from binstats import charts
from binstats.viz.export import Renderers

#: The figure sizes offered, the first the default: name -> inches.
SIZES = {
    "publication_full": (6.3, 3.5),
    "publication_half": (3.1, 3.0),
    "word_full": (6.3, 4.5),
}


def _points(table: pd.DataFrame) -> pd.DataFrame:
    """Return a figure's points with dates as dates where ``x`` holds them."""
    dated = pd.to_datetime(table["x"], errors="coerce")
    return table.assign(x=dated) if dated.notna().all() else table


def _framed(figure: plt.Figure, frame: Mapping[str, str]) -> plt.Figure:
    """Return the figure with the frame's title, subtitle and sources."""
    if "title" in frame or "subtitle" in frame:
        figure.suptitle(
            "\n".join(frame[k] for k in ("title", "subtitle") if k in frame),
            x=0.02,
            ha="left",
        )
    if "sources" in frame:
        figure.text(0.02, 0.01, f"Source: {frame['sources']}", fontsize="small")
    return figure


def _lines(table: pd.DataFrame, frame: Mapping[str, str]) -> plt.Figure:
    figure, ax = plt.subplots(
        figsize=SIZES.get(frame.get("figsize", ""), SIZES["publication_full"])
    )
    for name, one in _points(table).groupby("series", sort=False):
        ax.plot(one["x"], one["y"], label=name)
    ax.legend(fontsize="small")
    return _framed(figure, frame)


def _bars(table: pd.DataFrame, frame: Mapping[str, str]) -> plt.Figure:
    figure, ax = plt.subplots(
        figsize=SIZES.get(frame.get("figsize", ""), SIZES["publication_full"])
    )
    wide = table.pivot_table(index="x", columns="series", values="y", sort=False)
    wide.plot.bar(ax=ax)
    return _framed(figure, frame)


def _file(
    draw: Callable[[pd.DataFrame, Mapping[str, str]], plt.Figure],
) -> Callable[[pd.DataFrame, Mapping[str, str], str], bytes]:
    """Return a renderer: the table drawn with the frame's settings, saved in the format asked, closed."""

    def render(table: pd.DataFrame, frame: Mapping[str, str], fmt: str) -> bytes:
        figure = draw(table, frame)
        buffer = io.BytesIO()
        figure.savefig(buffer, format=fmt)
        plt.close(figure)
        return buffer.getvalue()

    return render


def _distribution(
    plot: Callable[..., plt.Figure],
) -> Callable[[pd.DataFrame, Mapping[str, str]], plt.Figure]:
    """Return a chart of a ``binstats.prep_*`` table, in the frame's size, with its title and sources."""

    def draw(table: pd.DataFrame, frame: Mapping[str, str]) -> plt.Figure:
        _figure, ax = plt.subplots(
            figsize=SIZES.get(frame.get("figsize", ""), SIZES["publication_full"])
        )
        # the axis in percent only where the page shows it so
        percent = frame.get("axisformat", "%").endswith("%")
        return _framed(plot(table, ax=ax, percent=percent), frame)

    return draw


def renderers() -> Renderers:
    """Return the demo's renderers: lines and bars, and the distributions."""
    kinds = {
        "lines": _file(_lines),
        "bars": _file(_bars),
        "fan": _file(_distribution(charts.plot_fan)),
        "shares": _file(_distribution(charts.plot_shares)),
        "heatmap": _file(_distribution(charts.plot_heatmap)),
        "ridge": _file(_distribution(charts.plot_ridge)),
    }
    return Renderers(kinds=kinds, sizes=tuple(SIZES))
