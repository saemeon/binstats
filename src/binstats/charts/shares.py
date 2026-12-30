"""Stacked or diverging shares."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from .. import _chart_numbers
from ._common import (
    COLORS,
    COORD_COLUMNS,
    Curves,
    add_colorbar,
    as_coords,
    bin_label,
    bin_table,
    by_bin,
    check_coords,
    draw_zeroline,
    hex_color,
    is_category,
    kit,
    label_rows,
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

__all__ = ["plot_shares"]


def _bin_colors(bins: pd.DataFrame, colors: Any, pivot: float) -> dict[int, str]:
    """Return a colour per bin: given, from a colormap, or diverging at ``pivot``."""
    n = int(bins["bin"].max()) + 1
    if isinstance(colors, str):
        cmap = mpl.colormaps[colors]
        # from 0.15: the palest end of a colormap barely shows
        return {b: hex_color(cmap(v)) for b, v in enumerate(np.linspace(0.15, 1.0, n))}
    if colors is not None:
        if len(colors) < n:
            msg = f"need one colour per bin: {n} bins, {len(colors)} colours"
            raise ValueError(msg)
        return {b: hex_color(colors[b]) for b in range(n)}
    # reds below the pivot, blues above, each from white through its colour (at 0.6)
    # to the dark one; from 0.2, a light tint, near the pivot to 1 in the tails
    at = (bins["lo"] < pivot) & (bins["hi"] > pivot)  # the pivot bin
    below = bins[(bins["hi"] <= pivot) & ~at].sort_values("hi", ascending=False)
    above = bins[(bins["lo"] >= pivot) & ~at].sort_values("lo")
    reds = LinearSegmentedColormap.from_list(
        "reds",
        [(0, COLORS["white"]), (0.6, COLORS["light_red"]), (1, COLORS["dark_red"])],
    )
    blues = LinearSegmentedColormap.from_list(
        "blues",
        [(0, COLORS["white"]), (0.6, COLORS["light_blue"]), (1, COLORS["dark_blue"])],
    )
    return (
        {
            b: hex_color(reds(v))
            for b, v in zip(below["bin"], np.linspace(0.2, 1, len(below)), strict=True)
        }
        | {
            b: hex_color(blues(v))
            for b, v in zip(above["bin"], np.linspace(0.2, 1, len(above)), strict=True)
        }
        # the pivot bin: a very light blue, neutral between the two sides
        | {b: hex_color(blues(0.07)) for b in bins.loc[at, "bin"]}
    )


def _stack_up(s: pd.DataFrame) -> pd.DataFrame:
    """Add the floors of a stack from the lowest bin up."""
    s = s.sort_values(["row", "group", "bin"], ignore_index=True)
    s["floor"] = s.groupby(["row", "group"])["share"].cumsum() - s["share"]
    s["dist"] = s["share"]
    return s


def _stack_around(s: pd.DataFrame, pivot: float, pivot_side: str) -> pd.DataFrame:
    """Add the floors of a stack away from the pivot on both sides."""
    # side of each bin: "pos" above the axis, "neg" below, "mid" across it
    at_pivot = (s["lo"] < pivot) & (s["hi"] > pivot)
    s["side"] = np.where(s["lo"] >= pivot, "pos", "neg")
    s.loc[at_pivot, "side"] = {"positive": "pos", "negative": "neg", "center": "mid"}[
        pivot_side
    ]

    # nearest the pivot first: positives by lower edge, negatives by upper edge;
    # the pivot bin comes before its neighbours
    positive = s["side"] == "pos"
    s["near"] = np.where(positive, s["lo"] - pivot, pivot - s["hi"])
    s["tie"] = np.where(positive, s["hi"], -s["lo"])
    s = s.sort_values(["row", "group", "side", "near", "tie"], ignore_index=True)

    # a centred pivot bin pushes both stacks half its share away from the axis
    half = (
        s["share"]
        .where(s["side"] == "mid", 0.0)
        .groupby([s["row"], s["group"]])
        .transform("sum")
        / 2
    )
    before = s.groupby(["row", "group", "side"])["share"].cumsum() - s["share"]
    s["floor"] = np.select(
        [s["side"] == "pos", s["side"] == "neg"],
        [half + before, -(half + before)],
        default=-half,
    )
    s["dist"] = np.where(s["side"] == "neg", -s["share"], s["share"])

    return s


def shares_table(
    shares: Curves,
    *,
    pivot: float | None = None,
    pivot_side: Literal["positive", "negative", "center"] = "positive",
    label_fmt: Callable[[float, float], str] | None = None,
    colors: Any = None,
    alpha: float = 0.85,
    dodge: float = 0.8,
    gap: float = 0.15,
    x_labels: Mapping[Any, str] | None = None,
    percent: bool = False,
) -> pd.DataFrame:
    """Return the table stacked shares is drawn from.

    Without a pivot, the bins are stacked from the lowest up. With a pivot, the bins
    below it are stacked downward from zero and the others upward, the bins nearest
    the pivot next to the axis.


    Parameters
    ----------
    shares : mapping
        Shares to stack. A mapping from x values to pairs ``(edges, shares)``: the
        bin edges, as returned by ``np.histogram``, and the share of each bin, one
        entry per x value; ``-inf`` and ``inf`` mark open bins.
        A time as key gives a time axis, a number a numeric axis; strings are
        categories, evenly spaced in sorted order or in the order of `x_labels`.
        With keys ``(x, group)``, the groups' bars stand side by side.

        Example:

        ```python
        edges = [-np.inf, 0.0, 0.02, np.inf]
        data = {
            pd.Timestamp("2025-01-06"): (edges, [0.2, 0.5, 0.3]),
            pd.Timestamp("2025-01-13"): (edges, [0.1, 0.6, 0.3]),
            ...
        }
        # several groups
        data = {
            (pd.Timestamp("2025-01-06"), "tomatoes"): (edges, [0.2, 0.5, 0.3]),
            (pd.Timestamp("2025-01-06"), "peppers"): (edges, [0.3, 0.4, 0.3]),
            ...
        }
        ```

    pivot : float, optional
        Value at which the stacks split: the bins below it stack downward from zero,
        the others upward. The bin with the pivot strictly inside is the pivot bin.
        If None, all bins stack from the lowest up.
    pivot_side : {'positive', 'negative', 'center'}
        Where the pivot bin goes: first above the axis, first below it, or centred
        on it.
    label_fmt : callable, optional
        Function ``(lo, hi) -> str`` naming the bins. If None, the edges, in percent
        if `percent`.
    colors : sequence, str or mapping, optional
        Colours of the bins: one per bin, lowest first, or the name of a colormap. A
        mapping gives each group its own, keyed by the group. If None, reds below
        the pivot (or zero) and blues above, light near it.
    alpha : float
        Opacity of the bins.
    dodge : float
        Fraction of the space between x values taken by the bars of all groups
        together.
    gap : float
        Fraction of each group's space left empty, with several groups.
    x_labels : mapping, optional
        Tick labels of x values that are strings, keyed by the string; also their
        order.
    percent : bool
        If True, the values are fractions, shown in percent in the default labels of
        the bins and the colourbar. The shares are in percent either way.

    Returns
    -------
    pandas.DataFrame
        One row per bin, x value and group:

        - ``x``: where the bar starts on the x axis, moved right for the second and
          later groups;
        - ``width``: the bar's width, up to the next x (times `dodge`), in days for
          times;
        - ``floor``, ``value``: the bottom and top of the segment, ``dist`` the
          difference;
        - ``label``: the bin's name; ``bin_lo``, ``bin_hi``: its edges;
        - ``color``: its colour, ``#rrggbbaa`` when transparent;
        - ``group``, ``sub``: the group and its number;
        - ``row``: the label of the x value, if the x values are strings.
    """
    s = bin_table(shares)
    if pivot is not None and not s["lo"].min() <= pivot <= s["hi"].max():
        msg = f"the pivot {pivot:g} must lie within the edges"
        raise ValueError(msg)
    s = _stack_up(s) if pivot is None else _stack_around(s, pivot, pivot_side)
    bins = s[["bin", "lo", "hi"]].drop_duplicates("bin")
    at = 0.0 if pivot is None else pivot
    if isinstance(colors, Mapping):
        # a palette per group; a group not in ``colors`` gets the default
        palette = {g: _bin_colors(bins, colors.get(g), at) for g in s["group"].unique()}
        s["color"] = [
            hex_color(palette[g][b], alpha=alpha)
            for g, b in zip(s["group"], s["bin"], strict=True)
        ]
    else:
        color_of = _bin_colors(bins, colors, at)
        s["color"] = s["bin"].map(
            {b: hex_color(c, alpha=alpha) for b, c in color_of.items()}
        )

    # groups side by side within the period
    groups = list(dict.fromkeys(g for _, g in row_group_keys(shares)))
    position, _ = row_positions(s["row"], labels=x_labels)
    slot = dodge * row_widths(position) / len(groups)
    width = slot * (1 - gap) if len(groups) > 1 else slot
    sub = s["group"].map({g: k for k, g in enumerate(groups)})
    s["x"] = position + span(position, sub * slot)
    extra = ["row"] if is_category(s["row"]) else []
    if extra:
        s["row"] = row_labels(s["row"], labels=x_labels)

    fmt = label_fmt or (bin_label(scale=100, unit="%") if percent else bin_label())
    edges = s[["lo", "hi"]].drop_duplicates()
    labels = [fmt(lo, hi) for lo, hi in zip(edges["lo"], edges["hi"], strict=True)]
    if len(set(labels)) < len(labels):
        msg = "two bins get the same label; pass a label_fmt with more decimals"
        raise ValueError(msg)
    c = pd.DataFrame(
        {
            "label": [fmt(lo, hi) for lo, hi in zip(s["lo"], s["hi"], strict=True)],
            "group": s["group"],
            "sub": sub,
            "x": s["x"],
            "floor": s["floor"],
            "dist": s["dist"],
            "value": s["floor"] + s["dist"],
            "color": s["color"],
            "bin_lo": s["lo"],
            "bin_hi": s["hi"],
            "width": width,
            "row": s["row"],
        }
    )

    return check_coords(c[[*COORD_COLUMNS, "bin_lo", "bin_hi", "width", *extra]])


def to_shares(coords: pd.DataFrame) -> np.ndarray:
    """Return the shares of one group's table, one row per x and one column per bin."""
    values = by_bin(coords, "dist").abs()
    # a bin that a period lacks has no share; a period without any stays empty
    empty = values.isna().all(axis=1).to_numpy()
    values = values.fillna(0.0).to_numpy(copy=True)
    values[empty] = np.nan
    return values


def plot_shares(
    data: IntoFrame | Curves,
    axis: str | None = None,
    edges: npt.ArrayLike | None = None,
    *,
    x: str = "date",
    group: str | None = None,
    freq: str | None = None,
    weight: str = "count",
    normalize: Normalize = "self",
    base: Base = "first_of_year",
    interpolate: bool = False,
    pivot: float | None = None,
    pivot_side: Literal["positive", "negative", "center"] = "positive",
    label_fmt: Callable[[float, float], str] | None = None,
    colors: Any = None,
    alpha: float = 0.85,
    dodge: float = 0.8,
    gap: float = 0.15,
    x_labels: Mapping[Any, str] | None = None,
    percent: bool = False,
    kind: Literal["area", "step", "bar"] = "area",
    ax: plt.Axes | None = None,
    legend: bool | Literal["colorbar"] = "colorbar",
    colorbar_fmt: Callable[[float, float], str] | None = None,
    colorbar_properties: dict | None = None,
    zeroline: bool = True,
    band_properties: dict | None = None,
) -> plt.Figure:
    """Plot stacked or diverging shares.

    Parameters
    ----------
    data : DataFrame or mapping
        Histogram: a pandas, Polars or PySpark frame, with `axis`. Or, without `axis`,
        the numbers to draw.
        Shares to stack. A mapping from x values to pairs ``(edges, shares)``: the
        bin edges, as returned by ``np.histogram``, and the share of each bin, one
        entry per x value; ``-inf`` and ``inf`` mark open bins.
        A time as key gives a time axis, a number a numeric axis; strings are
        categories, evenly spaced in sorted order or in the order of `x_labels`.
        With keys ``(x, group)``, the groups' bars stand side by side.

        Example:

        ```python
        edges = [-np.inf, 0.0, 0.02, np.inf]
        data = {
            pd.Timestamp("2025-01-06"): (edges, [0.2, 0.5, 0.3]),
            pd.Timestamp("2025-01-13"): (edges, [0.1, 0.6, 0.3]),
            ...
        }
        # several groups
        data = {
            (pd.Timestamp("2025-01-06"), "tomatoes"): (edges, [0.2, 0.5, 0.3]),
            (pd.Timestamp("2025-01-06"), "peppers"): (edges, [0.3, 0.4, 0.3]),
            ...
        }
        ```

    axis : str, optional
        Axis of the histogram to measure, e.g. ``"delay"``. If None, `data` holds the
        numbers to draw.
    edges : sequence of float, optional
        Bin edges along `axis`, strictly increasing; ``-inf`` and ``inf`` make open
        outer bins. Needed with
        `axis`.
    x : str
        Axis along which the distributions line up: a time axis (e.g. ``"date"``), a
        category (e.g. ``"region"``) or an interval axis (e.g. ``"distance"``),
        each value at the lower edge of its bin; an open bin's edge, ``-inf``,
        cannot be placed.
    group : str, optional
        Axis or column whose values form groups, e.g. ``"region"``. If None,
        one group, ``"all"``.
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
    pivot : float, optional
        Value at which the stacks split: the bins below it stack downward from zero,
        the others upward. The bin with the pivot strictly inside is the pivot bin.
        If None, all bins stack from the lowest up.
    pivot_side : {'positive', 'negative', 'center'}
        Where the pivot bin goes: first above the axis, first below it, or centred
        on it.
    label_fmt : callable, optional
        Function ``(lo, hi) -> str`` naming the bins. If None, the edges, in percent
        if `percent`.
    colors : sequence, str or mapping, optional
        Colours of the bins: one per bin, lowest first, or the name of a colormap. A
        mapping gives each group its own, keyed by the group. If None, reds below
        the pivot (or zero) and blues above, light near it.
    alpha : float
        Opacity of the bins.
    dodge : float
        Fraction of the space between x values taken by the bars of all groups
        together.
    gap : float
        Fraction of each group's space left empty, with several groups.
    x_labels : mapping, optional
        Tick labels of x values that are strings, keyed by the string; also their
        order.
    percent : bool
        If True, the values are fractions, shown in percent in the default labels of
        the bins and the colourbar. The shares are in percent either way.
    kind : {'area', 'step', 'bar'}
        If 'area', areas through the x values; if 'step', steps held to the next x
        value; if 'bar', bars. Areas and steps allow one group only.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If None, a new figure.
    legend : bool or 'colorbar'
        If 'colorbar', a colourbar of the bins, one per group if the groups have
        their own `colors`; its open ends are pointed. It needs two finite edges and
        bins without gaps or zero width; other bins get a legend. If True, a legend of the bins, top to bottom. If False,
        neither.
    colorbar_fmt : callable, optional
        Function ``(lo, hi) -> str`` labelling the edges on the colourbar, called
        with ``lo == hi``. If None, the edge, in percent if `percent`.
    colorbar_properties : dict, optional
        Keyword arguments for :meth:`matplotlib.figure.Figure.colorbar`; they
        override the defaults.
    zeroline : bool
        If True, draw a line at zero.
    band_properties : dict, optional
        Keyword arguments for :meth:`matplotlib.axes.Axes.fill_between`, or
        :meth:`matplotlib.axes.Axes.bar`, drawing the bins; they override the
        defaults.

    Notes
    -----
    Parameters `edges` to `interpolate` say what is computed from a histogram, so they apply
    only with `axis`.

    Examples
    --------
    From a histogram ``h`` of train delays per day:

    >>> fig = charts.plot_shares(h, "delay", [-np.inf, 0, 6, np.inf], pivot=0.0)

    From numbers of your own:

    >>> rng = np.random.default_rng(0)
    >>> weeks = pd.date_range("2025-01-06", periods=12, freq="W-MON")
    >>> edges = np.array([-60, 0, 6, 15, 60])
    >>> counts = [np.histogram(rng.normal(6, 8, 1000), edges)[0] for _ in weeks]
    >>> shares = np.array(counts) / 1000  # one row per week
    >>> fig = charts.plot_shares({w: (edges, s) for w, s in zip(weeks, shares)})

    Diverging at zero, as bars:

    >>> fig = charts.plot_shares(
    ...     {w: (edges, s) for w, s in zip(weeks, shares)}, pivot=0.0, kind="bar"
    ... )
    """
    numbers = numbers_of(
        data,
        axis,
        _chart_numbers.shares,
        edges=edges,
        x=x,
        group=group,
        freq=freq,
        weight=weight,
        normalize=normalize,
        base=base,
        interpolate=interpolate,
    )
    coords = as_coords(
        numbers,
        shares_table,
        pivot=pivot,
        pivot_side=pivot_side,
        label_fmt=label_fmt,
        colors=colors,
        alpha=alpha,
        dodge=dodge,
        gap=gap,
        x_labels=x_labels,
        percent=percent,
    )
    groups = list(dict.fromkeys(coords["group"]))
    if kind != "bar" and len(groups) > 1:
        msg = f"kind={kind!r} shows one group, got {groups}; use kind='bar'"
        raise ValueError(msg)
    if ax is None:
        _, ax = new_axes()

    # groups with their own colours get a colourbar or legend entries each
    palettes = coords.groupby(["bin_lo", "bin_hi"])["color"].nunique().max() > 1
    sides: dict[str, Literal["high", "low", "both"]] = {
        "positive": "high",
        "negative": "low",
        "center": "both",
    }
    drawn = {}
    for name, part in coords.groupby("group", sort=False):
        values = to_shares(part)
        bins = part.drop_duplicates(["bin_lo", "bin_hi"]).sort_values(
            ["bin_lo", "bin_hi"]
        )
        prefix = f"{name}: " if palettes else ""
        width = part.drop_duplicates("x").sort_values("x")["width"].to_numpy(float)
        drawn[name] = kit().shares(
            ax,
            np.sort(part["x"].unique()),
            bins[["bin_lo", "bin_hi"]].to_numpy(float),
            values,
            pivot=pivot,
            pivot_side=sides[pivot_side],
            kind=kind,
            width=width if kind == "bar" else None,
            colors=bins["color"].tolist(),
            labels=[f"{prefix}{label}" for label in bins["label"]],
            **(band_properties or {}),
        )
    if zeroline:
        draw_zeroline(ax)

    label_rows(ax, coords)
    shown = drawn if palettes else dict(list(drawn.items())[:1])
    if legend == "colorbar" and all(part.scale for part in shown.values()):
        fmt = colorbar_fmt or (
            bin_label(scale=100, unit="%") if percent else bin_label()
        )
        for name, part in shown.items():
            ticks = {v: fmt(v, v) for v in part.scale.norm.boundaries}
            cbar = add_colorbar(ax, part.scale, colorbar_properties, ticks=ticks)
            if palettes:
                cbar.ax.set_title(str(name), fontsize=7)
    elif legend:
        # top to bottom as in the chart, group by group
        ax.legend(handles=[b for part in shown.values() for b in part.bins[::-1]])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, symbol=""))
    ax.set_ylabel("%")
    # the axes of a chart lie in a figure, not in a subfigure
    return cast("plt.Figure", ax.figure)
