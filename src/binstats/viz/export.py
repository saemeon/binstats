"""What a view saves: its data as a table, its figure as a file through the project's renderers.

A view may declare what it saves (``View.export``: the state to ``(kind, table)``, or
for the distribution views to a ``Drawing``); otherwise the table is read from its
figure's traces (one row per point: ``series``, ``x``, ``y``), of kind ``lines`` or
``bars`` where every trace is one. A figure file is the project's: ``Renderers`` maps a
kind to a function that draws it and returns the file's bytes (e.g. matplotlib), so this
package draws nothing itself.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import plotly.graph_objects as go
import polars as pl

#: The settings of a saved figure: those the dashboard asks for, and the number format of
#: the y axis (``yformat``, d3's, e.g. ``.1%``) where the view's figure states one, and
#: that of the distribution's axis (``axisformat``) on a distribution page: the unit of
#: the bins and quantiles of a fan, shares, heatmap or ridges.
FRAME = ("title", "subtitle", "sources", "figsize", "yformat", "axisformat")
#: The file formats offered.
FORMATS = {"png": "PNG", "svg": "SVG", "pdf": "PDF"}


@dataclass(frozen=True)
class Drawing:
    """A chart of a distribution over time: the numbers and options of a ``binstats.charts`` chart.

    ``kind``: ``fan``, ``shares``, ``heatmap`` or ``ridge``; ``numbers``: what
    ``charts.plot_<kind>`` draws; ``looks``: options the view sets, e.g. ``pivot``.
    """

    kind: str
    numbers: Mapping[Any, Any]
    looks: Mapping[str, Any]

    @property
    def table(self) -> pl.DataFrame:
        """The drawn chart as a table: one row per point or bin."""
        # the charts need matplotlib, which the other views do not
        from ..charts import fan, heatmap, ridge, shares

        make: Callable[..., Any] = {
            "fan": fan.fan_table,
            "shares": shares.shares_table,
            "heatmap": heatmap.heatmap_table,
            "ridge": ridge.ridge_table,
        }[self.kind]
        # the percent of a fan or ridgeline is only on its axis
        named = self.kind in ("shares", "heatmap")
        looks = {k: v for k, v in self.looks.items() if named or k != "percent"}
        return pl.from_pandas(make(self.numbers, **looks))


@dataclass(frozen=True)
class Renderers:
    """The project's renderers of a view to a file, and the figure sizes offered.

    ``kinds``: kind -> ``render(data, frame, fmt) -> bytes``, with ``data`` a pandas
    frame, or a ``Drawing`` for ``fan``, ``shares``, ``heatmap`` and ``ridge``; ``frame`` the settings of ``FRAME`` (empty ones left out) and ``fmt`` a key of
    ``FORMATS``; ``sizes``: the ``figsize`` values offered, the first the default.
    """

    kinds: Mapping[str, Callable[[Any, Mapping[str, str], str], bytes]] = field(
        default_factory=dict
    )
    sizes: tuple[str, ...] = ()


def traces_table(figure: go.Figure) -> tuple[str | None, pl.DataFrame]:
    """Return a figure's points as a long table, ``series``, ``x``, ``y``, and its kind: ``lines``, ``bars`` or None.

    Traces without points on both axes, and those hidden from the hover (the helpers of
    a filled band), are left out; horizontal bars have their values in ``y`` too.
    """
    rows, kinds = [], set()
    for trace in figure.data:
        x, y = getattr(trace, "x", None), getattr(trace, "y", None)
        if x is None or y is None or getattr(trace, "hoverinfo", None) == "skip":
            continue
        if getattr(trace, "orientation", None) == "h":
            x, y = y, x
        name = trace.name or ""
        rows.append(
            pl.DataFrame(
                {
                    "series": [name] * len(x),
                    "x": [str(v) for v in x],
                    "y": pl.Series(list(y), dtype=pl.Float64, strict=False),
                }
            )
        )
        kinds.add(
            "bars"
            if isinstance(trace, go.Bar)
            else "lines"
            if isinstance(trace, go.Scatter)
            else "other"
        )
    table = (
        pl.concat(rows)
        if rows
        else pl.DataFrame(schema={"series": pl.String, "x": pl.String, "y": pl.Float64})
    )
    kind = next(iter(kinds)) if len(kinds) == 1 and kinds != {"other"} else None
    return kind, table


def csv_of(table: pl.DataFrame) -> str:
    """Return a table as CSV text, dates as ``YYYY-MM-DD``."""
    return table.write_csv(date_format="%Y-%m-%d", datetime_format="%Y-%m-%d")


def frame_of(values: Mapping[str, str | None]) -> dict[str, str]:
    """Return the settings of ``FRAME`` that are filled in."""
    return {key: value for key in FRAME if (value := values.get(key))}
