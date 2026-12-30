"""Fan chart."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.ticker import PercentFormatter

from .. import _chart_numbers
from ._common import (
    COLORS,
    COORD_COLUMNS,
    Curves,
    add_colorbar,
    as_coords,
    as_rows,
    bin_label,
    check_coords,
    draw_zeroline,
    hex_color,
    is_category,
    kit,
    label_rows,
    merged,
    new_axes,
    numbers_of,
    row_group_keys,
    row_labels,
    row_positions,
)

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from narwhals.typing import IntoFrame

__all__ = ["plot_fan"]


def fan_table(
    quantiles: Curves,
    *,
    x_labels: Mapping[Any, str] | None = None,
    median: bool = True,
    color: Any = COLORS["dark_gray"],
    alpha: float | None = None,
) -> pd.DataFrame:
    """Return the table a fan chart is drawn from.

    Each level below 0.5 is paired with one above it, from the outside in: 10-90%,
    25-75%, ...


    Parameters
    ----------
    quantiles : mapping
        Quantiles to draw. A mapping from x values to pairs ``(q, values)``: the
        quantile levels and the values at them, as returned by ``np.quantile(a, q)``,
        one entry per x value.
        A time as key gives a time axis, a number a numeric axis; strings are
        categories, evenly spaced in sorted order or in the order of `x_labels`.

        Example:

        ```python
        data = {
            pd.Timestamp("2025-01-06"): ([0.1, 0.5, 0.9], [-0.02, 0.01, 0.03]),
            pd.Timestamp("2025-01-13"): ([0.1, 0.5, 0.9], [-0.01, 0.02, 0.04]),
            ...
        }
        ```

    x_labels : mapping, optional
        Tick labels of x values that are strings, keyed by the string; also their
        order.
    median : bool
        If True, draw the median; the levels must include 0.5.
    color : color
        Colour of the median and, at opacity `alpha`, of the bands.
    alpha : float, optional
        Opacity of each band; overlapping bands darken. If None, chosen so that
        where all bands overlap, the fan is as dark as six bands at 0.22.

    Returns
    -------
    pandas.DataFrame
        One row per band (or the median) and x value:

        - ``x``: the position on the x axis;
        - ``floor``, ``value``: the bottom and top of the band, ``dist`` the difference;
        - ``label``: the band's name, e.g. "10-90%";
        - ``color``: its colour, ``#rrggbbaa`` when transparent;
        - ``q_lo``, ``q_hi``: its quantile levels, 0.5 and 0.5 for the median;
        - ``group``, ``sub``: the group and its number;
        - ``row``: the label of the x value, if the x values are strings.
    """
    keys = row_group_keys(quantiles)
    groups = list(dict.fromkeys(g for _, g in keys))
    if len(groups) > 1:
        msg = f"a fan chart shows one group, got {len(groups)}; for several, draw one fan per group or a ridge chart"
        raise ValueError(msg)
    pairs = list(quantiles.values())
    levels = [float(v) for v in pairs[0][0]] if pairs else []
    if any([float(v) for v in p[0]] != levels for p in pairs):
        msg = "every key needs the same quantile levels"
        raise ValueError(msg)
    if len(set(levels)) < len(levels):
        msg = f"the quantile levels must be distinct, got {levels}"
        raise ValueError(msg)
    mid = 0.5  # level of the median
    lowers = sorted(v for v in levels if v < mid)
    uppers = sorted((v for v in levels if v > mid), reverse=True)
    if len(lowers) != len(uppers):
        msg = f"quantiles do not pair up around the median: {lowers} vs {uppers}"
        raise ValueError(msg)
    if median and mid not in levels:
        msg = "median=True needs the level 0.5"
        raise ValueError(msg)
    if alpha is None:
        # where all n bands overlap, the opacity is 1 - (1 - alpha) ** n; make it
        # that of six bands at 0.22, the look of a fan of six bands
        darkest = 1 - (1 - 0.22) ** 6
        alpha = 1 - (1 - darkest) ** (1 / max(len(lowers), 1))

    values = np.array([np.asarray(v, dtype=float) for _, v in pairs])
    w = pd.DataFrame(values.reshape(len(keys), len(levels)), columns=levels)
    w["row"] = as_rows([r for r, _ in keys])
    w["x"], _ = row_positions(w["row"], labels=x_labels)
    if is_category(w["row"]):
        w["row"] = row_labels(w["row"], labels=x_labels)

    def series(label: str, lo: float, hi: float, color: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "label": label,
                "group": groups[0] if groups else "all",
                "sub": 0,
                "x": w["x"],
                "floor": w[lo],
                "dist": w[hi] - w[lo],
                "value": w[hi],
                "color": color,
                "q_lo": lo,
                "q_hi": hi,
                "row": w["row"],
            }
        )

    band_color = hex_color(color, alpha=alpha)
    parts = [
        series(
            f"{ql * 100:g}-{qh * 100:g}%",
            ql,
            qh,
            band_color,
        )
        for ql, qh in zip(lowers, uppers, strict=True)
    ]
    if median:
        parts.append(series("median", mid, mid, hex_color(color)))
    c = pd.concat(parts, ignore_index=True)
    extra = ["row"] if is_category(c["row"]) else []
    return check_coords(c[[*COORD_COLUMNS, "q_lo", "q_hi", *extra]])


def by_level(coords: pd.DataFrame) -> pd.DataFrame:
    """Return the quantiles of a fan's table with one row per x and one column per level."""
    sides = [("q_lo", "floor"), ("q_hi", "value")]
    long = pd.concat(
        [
            coords[["x", q, v]].set_axis(["x", "level", "value"], axis=1)
            for q, v in sides
        ]
    )
    # the median is both sides of its band
    long = long.drop_duplicates(["x", "level"])
    return long.pivot(index="x", columns="level", values="value")  # noqa: PD010


def plot_fan(
    data: IntoFrame | Curves,
    axis: str | None = None,
    *,
    quantiles: Sequence[float] | str = "many",
    x: str = "date",
    freq: str | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
    x_labels: Mapping[Any, str] | None = None,
    median: bool = True,
    color: Any = COLORS["dark_gray"],
    alpha: float | None = None,
    ax: plt.Axes | None = None,
    band_properties: dict | None = None,
    median_properties: dict | None = None,
    legend: bool | Literal["colorbar"] = "colorbar",
    colorbar_fmt: Callable[[float, float], str] | None = None,
    colorbar_properties: dict | None = None,
    zeroline: bool = True,
    percent: bool = False,
) -> plt.Figure:
    """Plot a fan chart.

    Bands are drawn widest first, the median on top.

    Parameters
    ----------
    data : DataFrame or mapping
        Histogram: a pandas, Polars or PySpark frame, with `axis`. Or, without `axis`,
        the numbers to draw.
        Quantiles to draw. A mapping from x values to pairs ``(q, values)``: the
        quantile levels and the values at them, as returned by ``np.quantile(a, q)``,
        one entry per x value.
        A time as key gives a time axis, a number a numeric axis; strings are
        categories, evenly spaced in sorted order or in the order of `x_labels`.

        Example:

        ```python
        data = {
            pd.Timestamp("2025-01-06"): ([0.1, 0.5, 0.9], [-0.02, 0.01, 0.03]),
            pd.Timestamp("2025-01-13"): ([0.1, 0.5, 0.9], [-0.01, 0.02, 0.04]),
            ...
        }
        ```

    axis : str, optional
        Axis of the histogram to measure, e.g. ``"delay"``. If None, `data` holds the
        numbers to draw.
    quantiles : sequence of float or str
        Quantile levels, in (0, 1), or the name of a set in :data:`QUANTILE_SETS`.
        Levels below 0.5 pair with those above, from the outside in; the median,
        0.5, is always computed.
    x : str
        Axis along which the distributions line up: a time axis (e.g. ``"date"``), a
        category (e.g. ``"region"``) or an interval axis (e.g. ``"distance"``),
        each value at the lower edge of its bin; an open bin's edge, ``-inf``,
        cannot be placed.
    freq : {None, 'Y', 'Q', 'M'}
        Period of a time axis `x`: each time is replaced by the start of its year,
        quarter or month. If None, the times as they are.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    spread : {'uniform', 'mean_split'}
        How the weight is spread within a bin. If 'uniform', evenly. If 'mean_split',
        split at the bin's mean into two even parts that keep the bin's mean; needs
        ``count`` and ``sum_<axis>``.
    tail : {None, 'edge', 'minmax'}
        How an open outer bin is handled. If 'edge', its weight is put on its finite
        edge. If 'minmax', it is closed at the smallest or largest value
        (``min_<axis>``, ``max_<axis>``). If None, it stays open.
    x_labels : mapping, optional
        Tick labels of x values that are strings, keyed by the string; also their
        order.
    median : bool
        If True, draw the median; the levels must include 0.5.
    color : color
        Colour of the median and, at opacity `alpha`, of the bands.
    alpha : float, optional
        Opacity of each band; overlapping bands darken. If None, chosen so that
        where all bands overlap, the fan is as dark as six bands at 0.22.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If None, a new figure.
    band_properties : dict, optional
        Keyword arguments for :meth:`matplotlib.axes.Axes.fill_between`, drawing the
        bands; they override the defaults.
    median_properties : dict, optional
        Keyword arguments for :meth:`matplotlib.axes.Axes.plot`, drawing the median
        on the chart and the colourbar; they override the defaults.
    legend : bool or 'colorbar'
        If 'colorbar', a colourbar of the quantile levels, darker where more bands
        overlap, with the median. If True, a legend of the bands and the median. If
        False, neither.
    colorbar_fmt : callable, optional
        Function ``(lo, hi) -> str`` labelling the levels on the colourbar, called
        with ``lo == hi``. If None, percent.
    colorbar_properties : dict, optional
        Keyword arguments for :meth:`matplotlib.figure.Figure.colorbar`; they
        override the defaults.
    zeroline : bool
        If True, draw a line at zero.
    percent : bool
        If True, the values are fractions, shown in percent on the y axis. The
        quantile levels on the colourbar are in percent either way.

    Notes
    -----
    Parameters `quantiles` to `tail` say what is computed from a histogram, so they apply
    only with `axis`.

    Examples
    --------
    From a histogram ``h`` of train delays per day:

    >>> fig = charts.plot_fan(h, "delay", quantiles="deciles")

    From numbers of your own:

    >>> rng = np.random.default_rng(0)
    >>> weeks = pd.date_range("2025-01-06", periods=12, freq="W-MON")
    >>> samples = rng.normal(0.4, 0.1, (12, 1000))  # one row per week
    >>> q = [0.1, 0.25, 0.5, 0.75, 0.9]
    >>> values = np.quantile(samples, q, axis=1).T
    >>> fig = charts.plot_fan({w: (q, v) for w, v in zip(weeks, values)})
    """
    numbers = numbers_of(
        data,
        axis,
        _chart_numbers.fan,
        quantiles=quantiles,
        x=x,
        freq=freq,
        weight=weight,
        spread=spread,
        tail=tail,
    )
    coords = as_coords(
        numbers,
        fan_table,
        x_labels=x_labels,
        median=median,
        color=color,
        alpha=alpha,
    )
    if ax is None:
        _, ax = new_axes()

    bands = coords[coords["q_lo"] < coords["q_hi"]]
    line = coords[coords["q_lo"] == coords["q_hi"]].sort_values("x")
    if len(bands):
        values = by_level(coords)
        levels = values.columns.to_numpy(float)
        *rgb, opacity = to_rgba(bands["color"].iloc[0])
        drawn = kit().fan(
            ax,
            values.index.to_numpy(),
            levels,
            values.to_numpy(),
            color=rgb,
            alpha=opacity,
            **(band_properties or {}),
        )
        median_line = drawn.median
        handles = drawn.handles
        # the widest band first, as the kit draws them
        names = bands.sort_values("q_lo")["label"].drop_duplicates().tolist()
        for band, name in zip(drawn.bands, names, strict=True):
            band.set_label(name)
    else:
        (median_line,) = ax.plot(line["x"], line["value"], lw=1.2)
        handles, names = [median_line], []
    if len(line):
        look = merged(
            {"color": line["color"].iloc[0], "label": line["label"].iloc[0]},
            median_properties,
        )
        median_line.set(**look)
        names = [*names, str(median_line.get_label())]
    if zeroline:
        draw_zeroline(ax)
    label_rows(ax, coords)
    if legend == "colorbar" and len(bands):
        fmt = colorbar_fmt or bin_label(scale=100, unit="%")
        ticks = {q: fmt(q, q) for q in levels}
        cbar = add_colorbar(ax, drawn.scale, colorbar_properties, ticks=ticks)
        if len(line):
            cbar.ax.axhline(
                line["q_lo"].iloc[0],
                **merged(
                    {"color": line["color"].iloc[0], "lw": 1.2}, median_properties
                ),
            )
    elif legend is True:
        ax.legend(handles, names)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, symbol=""))
        ax.set_ylabel("%")
    # the axes of a chart lie in a figure, not in a subfigure
    return cast("plt.Figure", ax.figure)
