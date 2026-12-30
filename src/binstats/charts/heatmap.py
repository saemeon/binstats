"""Heatmap."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.colors import Normalize as ColorNorm
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .. import _chart_numbers
from ._common import (
    COLORS,
    COORD_COLUMNS,
    Curves,
    as_coords,
    bin_colorbar,
    bin_label,
    bin_table,
    check_coords,
    draw_zeroline,
    hex_color,
    is_category,
    label_rows,
    merged,
    new_axes,
    numbers_of,
    row_group_keys,
    row_labels,
    row_positions,
    row_widths,
    span,
)

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import numpy.typing as npt
    from narwhals.typing import IntoFrame

    from .._chart_numbers import Base, Normalize

__all__ = ["plot_heatmap"]


def _level_name(k: int, lo: float, hi: float, levels: int) -> str:
    """Return the name of density class ``k`` (0: no share), from ``lo`` to ``hi``."""
    if k == 0:
        return ""
    return f"≥ {lo:.3g}" if k == levels else f"{lo:.3g} to {hi:.3g}"


def heatmap_table(
    shares: Curves,
    *,
    color: Any = COLORS["dark_blue"],
    vmax: float | None = None,
    levels: int | None = None,
    x_labels: Mapping[Any, str] | None = None,
    percent: bool = False,
) -> pd.DataFrame:
    """Return the table a heatmap is drawn from.

    Parameters
    ----------
    shares : mapping
        Shares to draw. A mapping from x values to pairs ``(edges, shares)``: the
        finite bin edges, as returned by ``np.histogram``, and the share of each bin,
        one entry per x value.
        A time as key gives a time axis, a number a numeric axis; strings are
        categories, evenly spaced in sorted order or in the order of `x_labels`.

        Example:

        ```python
        edges = [-0.04, 0.0, 0.04, 0.08]
        data = {
            pd.Timestamp("2025-01-06"): (edges, [0.2, 0.5, 0.3]),
            pd.Timestamp("2025-01-13"): (edges, [0.1, 0.6, 0.3]),
            ...
        }
        ```

    color : color
        Colour of the cells: transparent at no share, opaque at `vmax`.
    vmax : float, optional
        Density at full opacity. If None, the largest density.
    levels : int, optional
        Number of classes of density, of equal width up to `vmax`; each class has
        one opacity, the last includes all above. If None, the opacity changes
        continuously.
    x_labels : mapping, optional
        Tick labels of x values that are strings, keyed by the string; also their
        order.
    percent : bool
        If True, the values are fractions, shown in percent in the labels of the bins
        and on the chart's y axis.

    Returns
    -------
    pandas.DataFrame
        One row per cell:

        - ``x``: the start of the cell on the x axis; ``width``: its width, in days for
          times;
        - ``floor``, ``value``: the bin's lower and upper edge, ``dist`` the difference;
          ``bin_lo``, ``bin_hi`` repeat them;
        - ``z``: the share per unit of the value, a density; ``vmax``: the density at
          full opacity;
        - ``label``: the bin's name;
        - ``color``: `color`, the more opaque the larger ``z``;
        - ``level``, ``level_lo``, ``level_hi``: with `levels`, the cell's class of
          density, its name and edges;
        - ``group``, ``sub``: the group and its number;
        - ``row``: the label of the x value, if the x values are strings.
    """
    groups = list(dict.fromkeys(g for _, g in row_group_keys(shares)))
    if len(groups) != 1:
        msg = f"a heatmap shows one group, got {groups}; one heatmap per group"
        raise ValueError(msg)
    s = bin_table(shares)
    if not np.isfinite(s[["lo", "hi"]].to_numpy()).all():
        msg = "heatmap bins must be finite"
        raise ValueError(msg)
    s["z"] = s["share"] / (s["hi"] - s["lo"])
    if s["z"].notna().sum() == 0:
        msg = "no finite bin with weight to colour"
        raise ValueError(msg)
    position, _ = row_positions(s["row"], labels=x_labels)
    extra = ["row"] if is_category(s["row"]) else []
    if extra:
        s["row"] = row_labels(s["row"], labels=x_labels)
    top = (vmax if vmax is not None else float(s["z"].max())) or 1.0
    z = np.nan_to_num(s["z"])
    if levels is None:
        opacity = np.clip(z / top, 0.0, 1.0)
    else:
        # classes (0, top / n], (top / n, 2 top / n], ..., the last open upward;
        # class 0 is no share
        k = np.clip(np.ceil(z / top * levels), 0, levels)
        opacity = k / levels
        lo, hi = (k - 1) * top / levels, np.where(k == levels, np.inf, k * top / levels)
        s["level_lo"] = np.where(k > 0, lo, np.nan)
        s["level_hi"] = np.where(k > 0, hi, np.nan)
        s["level"] = [
            _level_name(kk, a, b, levels) for kk, a, b in zip(k, lo, hi, strict=True)
        ]
        extra = ["level", "level_lo", "level_hi", *extra]

    fmt = bin_label(scale=100, unit="%") if percent else bin_label()
    c = pd.DataFrame(
        {
            "label": [fmt(lo, hi) for lo, hi in zip(s["lo"], s["hi"], strict=True)],
            "group": s["group"],
            "sub": 0,
            "x": position,
            "floor": s["lo"],
            "dist": s["hi"] - s["lo"],
            "value": s["hi"],
            "color": [hex_color(color, alpha=a) for a in opacity],
            "bin_lo": s["lo"],
            "bin_hi": s["hi"],
            "width": row_widths(position),
            "z": s["z"],
            "vmax": top,
            **{col: s[col] for col in extra},
        }
    )
    columns = [*COORD_COLUMNS, "bin_lo", "bin_hi", "width", "z", "vmax", *extra]
    return check_coords(c[columns])


def plot_heatmap(
    data: IntoFrame | Curves,
    axis: str | None = None,
    edges: npt.ArrayLike | None = None,
    *,
    x: str = "date",
    freq: str | None = None,
    weight: str = "count",
    normalize: Normalize = "self",
    base: Base = "first_of_year",
    interpolate: bool = False,
    color: Any = COLORS["dark_blue"],
    vmax: float | None = None,
    levels: int | None = None,
    x_labels: Mapping[Any, str] | None = None,
    percent: bool = False,
    ax: plt.Axes | None = None,
    cell_properties: dict | None = None,
    colorbar_ends: Literal["auto", "open", "closed"] = "auto",
    colorbar_properties: dict | None = None,
    colorbar_title: str | None = "share / unit",
    zeroline: bool = True,
    legend: bool | Literal["colorbar"] = "colorbar",
) -> plt.Figure:
    """Plot a heatmap.

    The opacity follows the share per unit of the value, so bins of different widths
    compare, and thin cells let the grid show through. A cell covers its x value up to
    the next.

    Parameters
    ----------
    data : DataFrame or mapping
        Histogram: a pandas, Polars or PySpark frame, with `axis`. Or, without `axis`,
        the numbers to draw.
        Shares to draw. A mapping from x values to pairs ``(edges, shares)``: the
        finite bin edges, as returned by ``np.histogram``, and the share of each bin,
        one entry per x value.
        A time as key gives a time axis, a number a numeric axis; strings are
        categories, evenly spaced in sorted order or in the order of `x_labels`.

        Example:

        ```python
        edges = [-0.04, 0.0, 0.04, 0.08]
        data = {
            pd.Timestamp("2025-01-06"): (edges, [0.2, 0.5, 0.3]),
            pd.Timestamp("2025-01-13"): (edges, [0.1, 0.6, 0.3]),
            ...
        }
        ```

    axis : str, optional
        Axis of the histogram to measure, e.g. ``"delay"``. If None, `data` holds the
        numbers to draw.
    edges : sequence of float, optional
        Bin edges along `axis`, finite and strictly increasing. Needed with
        `axis`.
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
    normalize : {'self', 'base', None}
        What the shares are relative to. If 'self', the total of the same value of
        `x`. If 'base', the total of the group's base period, see `base`. If None,
        the weights themselves.
    base : 'first_of_year' or callable
        Base period for ``normalize='base'``: the first time of the same year in the
        data, or a function from a time to its base time, which must be in the data.
    interpolate : bool
        If True, `edges` may cut through bins of the histogram, and such a bin's
        weight is split evenly. If False, such an edge raises.
    color : color
        Colour of the cells: transparent at no share, opaque at `vmax`.
    vmax : float, optional
        Density at full opacity. If None, the largest density.
    levels : int, optional
        Number of classes of density, of equal width up to `vmax`; each class has
        one opacity, the last includes all above. If None, the opacity changes
        continuously.
    x_labels : mapping, optional
        Tick labels of x values that are strings, keyed by the string; also their
        order.
    percent : bool
        If True, the values are fractions, shown in percent in the labels of the bins
        and on the chart's y axis.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If None, a new figure.
    cell_properties : dict, optional
        Keyword arguments for :meth:`matplotlib.axes.Axes.bar`, drawing the cells;
        they override the defaults.
    colorbar_ends : {'auto', 'open', 'closed'}
        Shape of the colourbar's ends: pointed if 'open' (with `levels`, both ends),
        square if 'closed'. If 'auto', the top is pointed when some density exceeds
        `vmax`, or with `levels`.
    colorbar_properties : dict, optional
        Keyword arguments for :meth:`matplotlib.figure.Figure.colorbar`; they
        override the defaults.
    colorbar_title : str, optional
        Title of the colourbar or the legend. If None, no title.
    zeroline : bool
        If True, draw a line at zero, above the cells.
    legend : bool or 'colorbar'
        If 'colorbar', a colourbar of the density, in blocks with `levels`. If True, a
        legend of the classes; needs `levels`. If False, neither.

    Notes
    -----
    Parameters `edges` to `interpolate` say what is computed from a histogram, so they apply
    only with `axis`.

    Examples
    --------
    From a histogram ``h`` of train delays per day:

    >>> fig = charts.plot_heatmap(h, "delay", np.linspace(-10, 50, 31), levels=5)

    From numbers of your own:

    >>> rng = np.random.default_rng(0)
    >>> weeks = pd.date_range("2025-01-06", periods=12, freq="W-MON")
    >>> edges = np.linspace(0, 0.8, 21)
    >>> counts = [np.histogram(rng.normal(0.4, 0.1, 1000), edges)[0] for _ in weeks]
    >>> shares = np.array(counts) / 1000  # one row per week
    >>> fig = charts.plot_heatmap({w: (edges, s) for w, s in zip(weeks, shares)})

    In classes, with a legend:

    >>> fig = charts.plot_heatmap(
    ...     {w: (edges, s) for w, s in zip(weeks, shares)}, levels=5, legend=True
    ... )
    """
    import matplotlib.pyplot as plt

    numbers = numbers_of(
        data,
        axis,
        _chart_numbers.heatmap,
        edges=edges,
        x=x,
        freq=freq,
        weight=weight,
        normalize=normalize,
        base=base,
        interpolate=interpolate,
    )
    coords = as_coords(
        numbers,
        heatmap_table,
        keep=("percent",),
        color=color,
        vmax=vmax,
        levels=levels,
        x_labels=x_labels,
        percent=percent,
    )
    classes = "level" in coords.columns
    if legend is True and not classes:
        msg = "legend=True needs levels: the cells in classes of density"
        raise ValueError(msg)
    if ax is None:
        _, ax = new_axes()
    ax.bar(
        coords["x"],
        coords["dist"],
        bottom=coords["floor"],
        width=span(coords["x"], coords["width"]),
        align="edge",
        **merged({"color": coords["color"], "lw": 0}, cell_properties),
    )
    if zeroline:
        draw_zeroline(ax)
    label_rows(ax, coords)
    # for an exporter: the drawn cells keep no values
    cast("Any", ax).binstats_heatmap = coords

    # the colourbar and legend come from the table: its colour and its vmax
    if classes:
        # every class, also those without a cell: their number follows from vmax and
        # the edges of any class present
        present = coords[coords["level"] != ""]
        top = float(coords["vmax"].iloc[0])
        a, b = float(present["level_lo"].iloc[0]), float(present["level_hi"].iloc[0])
        n = round(top / (b - a)) if np.isfinite(b) else round(top / (top - a))
        k = np.arange(1, n + 1)
        lo, hi = (k - 1) * top / n, np.where(k == n, np.inf, k * top / n)
        rgb = to_rgb(present["color"].iloc[0])
        level = pd.DataFrame(
            {
                "bin_lo": lo,
                "bin_hi": hi,
                "color": [hex_color(rgb, alpha=float(kk) / n) for kk in k],
                "level": [
                    _level_name(int(kk), float(low), float(high), n)
                    for kk, low, high in zip(k, lo, hi, strict=True)
                ],
            }
        )
    if legend == "colorbar" and classes:
        cbar = bin_colorbar(
            ax,
            level[["bin_lo", "bin_hi", "color"]],
            ends=colorbar_ends,
            edge_fmt=lambda lo, hi: f"{lo:.3g}",  # as the class names
            **merged({"fraction": 0.04, "pad": 0.02}, colorbar_properties),
        )
    elif legend == "colorbar":
        top = float(coords["vmax"].iloc[0])
        capped = float(coords["z"].max()) > top
        is_open = {"open": True, "closed": False, "auto": capped}[colorbar_ends]
        rgb = to_rgb(coords["color"].iloc[0])
        ramp = LinearSegmentedColormap.from_list("opacity", [(*rgb, 0.0), (*rgb, 1.0)])
        sm = plt.cm.ScalarMappable(cmap=ramp, norm=ColorNorm(0.0, top))
        defaults = {
            "fraction": 0.04,
            "pad": 0.02,
            "extend": "max" if is_open else "neither",
        }
        cbar = ax.figure.colorbar(sm, ax=ax, **merged(defaults, colorbar_properties))
        cbar.outline.set_visible(False)
    elif legend:
        # densest class first
        level = level.sort_values("bin_lo", ascending=False)
        handles = [
            Patch(color=color, label=name)
            for color, name in zip(level["color"], level["level"], strict=True)
        ]
        ax.legend(handles=handles, title=colorbar_title)
    if legend == "colorbar" and colorbar_title:
        cbar.ax.set_title(colorbar_title, fontsize=7)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, symbol=""))
        ax.set_ylabel("%")
    # the axes of a chart lie in a figure, not in a subfigure
    return cast("plt.Figure", ax.figure)
