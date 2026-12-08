"""Ridgeline chart."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from ._common import (
    COLORS,
    COORD_COLUMNS,
    Curves,
    as_coords,
    as_rows,
    check_coords,
    group_colors,
    hex_color,
    merged,
    new_axes,
    row_group_keys,
    row_labels,
    row_order,
)

if TYPE_CHECKING:
    import matplotlib.pyplot as plt

__all__ = ["plot_ridge", "ridge_table"]


def ridge_table(
    densities: Curves,
    *,
    scale: Literal["common", "peak"] = "common",
    height: float = 0.9,
    direction: Literal["up", "down"] = "up",
    order: Literal["newest_first", "oldest_first"] = "newest_first",
    time_fmt: str | None = None,
    line_labels: Mapping[Any, str] | None = None,
    color: Any = COLORS["dark_gray"],
    colors: Any = None,
) -> pd.DataFrame:
    """Return the table a ridgeline is drawn from.

    Parameters
    ----------
    densities : mapping
        Curves to draw, one per line. A mapping from line labels to pairs ``(x, y)``,
        e.g. a density evaluated on a grid, one entry per line. With keys
        ``(label, group)``, each line holds one curve per group.

        Example:

        ```python
        grid = np.linspace(-0.04, 0.08, 200)
        data = {
            "2024": (grid, density_2024),
            "2025": (grid, density_2025),
            ...
        }
        # several groups
        data = {
            ("2025", "tomatoes"): (grid, density_tomatoes),
            ("2025", "peppers"): (grid, density_peppers),
            ...
        }
        ```

    scale : {'common', 'peak'}
        If 'common', one scale for all curves: the 99.5th percentile of all values
        is drawn at `height`. If 'peak', each curve's peak is drawn at `height`.
    height : float
        Height in lines (1: up to the line above) of the 99.5th percentile of all
        values with ``scale='common'``, or of each curve's peak with 'peak'.
    direction : {'up', 'down'}
        If 'up', the curves rise above their baseline; if 'down', they hang below
        it.
    order : {'newest_first', 'oldest_first'}
        If 'newest_first', the last line is at the bottom; if 'oldest_first', the
        first.
    time_fmt : str, optional
        Format of line labels that are times, as for
        :meth:`datetime.datetime.strftime`. If None, years, months or days, as fine as
        the spacing of the times.
    line_labels : mapping, optional
        Labels of the lines, keyed by the line. These lines come first, in this
        order; the others follow, sorted.
    color : color
        Colour of the curves with a single group.
    colors : mapping or list, optional
        Colour per group, keyed by the group or in order of the groups. If None,
        `color` for a single group, else matplotlib's colour cycle.

    Returns
    -------
    pandas.DataFrame
        One row per point of a curve:

        - ``x``: the curve's x value;
        - ``floor``: the line's baseline; ``value``: the curve's top, ``dist`` the
          difference;
        - ``label``: the line's name; ``row``: its key;
        - ``color``: the curve's colour;
        - ``group``, ``sub``: the group and its number.
    """
    sign = {"up": 1.0, "down": -1.0}[direction]
    keys = row_group_keys(densities)
    groups = list(dict.fromkeys(g for _, g in keys))
    color_of = group_colors(groups, color=color, colors=colors)
    sub_of = {g: k for k, g in enumerate(groups)}
    # baselines 0, 1, 2, ... in row order, the last row at 0 with newest_first
    rows = row_order(as_rows([r for r, _ in keys]), labels=line_labels)
    rows = {"newest_first": rows[::-1], "oldest_first": rows}[order]
    floor_of = {r: float(i) for i, r in enumerate(rows)}

    # one row per key and point
    xs = [np.asarray(x, dtype=float) for x, _ in densities.values()]
    ys = [np.asarray(y, dtype=float) for _, y in densities.values()]
    n = [len(x) for x in xs]
    v = pd.DataFrame(
        {
            "row": as_rows(
                [r for (r, _), m in zip(keys, n, strict=True) for _ in range(m)]
            ),
            "group": [g for (_, g), m in zip(keys, n, strict=True) for _ in range(m)],
            "x": np.concatenate(xs) if xs else [],
            "y": np.concatenate(ys) if ys else [],
        }
    )
    if {"common": False, "peak": True}[scale]:
        peak = v.groupby(["row", "group"], sort=False)["y"].transform("max")
        y = np.where(peak > 0, v["y"] / peak, 0.0)
    else:
        # the 99.5th percentile of all curve values sets the common scale
        ref = float(np.nanquantile(v["y"], 0.995)) or 1.0
        y = v["y"] / ref
    dist = sign * y * height

    floor = v["row"].map(floor_of)
    c = pd.DataFrame(
        {
            "label": row_labels(v["row"], labels=line_labels, time_fmt=time_fmt),
            "group": v["group"],
            "sub": v["group"].map(sub_of),
            "x": v["x"],
            "floor": floor,
            "dist": dist,
            "value": floor + dist,
            "color": v["group"].map(color_of),
            "row": v["row"],
        }
    )
    return check_coords(c[[*COORD_COLUMNS, "row"]])


def plot_ridge(
    data: Curves | pd.DataFrame,
    *,
    scale: Literal["common", "peak"] = "common",
    height: float = 0.9,
    direction: Literal["up", "down"] = "up",
    order: Literal["newest_first", "oldest_first"] = "newest_first",
    time_fmt: str | None = None,
    line_labels: Mapping[Any, str] | None = None,
    color: Any = COLORS["dark_gray"],
    colors: Any = None,
    ax: plt.Axes | None = None,
    subplots: Callable[..., Any] | None = None,
    front: Literal["lower", "upper"] = "lower",
    fill: Any = "shade",
    shade: tuple[Any, Any] = (COLORS["black"], COLORS["light_gray"]),
    fill_properties: dict | None = None,
    line_properties: dict | None = None,
    baseline_properties: dict | None = None,
    tick_every: int = 1,
    legend: bool = True,
    zeroline: bool = True,
    percent: bool = True,
) -> plt.Figure:
    """Plot a ridgeline.

    Parameters
    ----------
    data : mapping or pandas.DataFrame
        Curves to draw, one per line. A mapping from line labels to pairs ``(x, y)``,
        e.g. a density evaluated on a grid, one entry per line. With keys
        ``(label, group)``, each line holds one curve per group. Alternatively, a
        table returned by :func:`ridge_table`.

        Example:

        ```python
        grid = np.linspace(-0.04, 0.08, 200)
        data = {
            "2024": (grid, density_2024),
            "2025": (grid, density_2025),
            ...
        }
        # several groups
        data = {
            ("2025", "tomatoes"): (grid, density_tomatoes),
            ("2025", "peppers"): (grid, density_peppers),
            ...
        }
        ```

    scale : {'common', 'peak'}
        If 'common', one scale for all curves: the 99.5th percentile of all values
        is drawn at `height`. If 'peak', each curve's peak is drawn at `height`.
    height : float
        Height in lines (1: up to the line above) of the 99.5th percentile of all
        values with ``scale='common'``, or of each curve's peak with 'peak'.
    direction : {'up', 'down'}
        If 'up', the curves rise above their baseline; if 'down', they hang below
        it.
    order : {'newest_first', 'oldest_first'}
        If 'newest_first', the last line is at the bottom; if 'oldest_first', the
        first.
    time_fmt : str, optional
        Format of line labels that are times, as for
        :meth:`datetime.datetime.strftime`. If None, years, months or days, as fine as
        the spacing of the times.
    line_labels : mapping, optional
        Labels of the lines, keyed by the line. These lines come first, in this
        order; the others follow, sorted.
    color : color
        Colour of the curves with a single group.
    colors : mapping or list, optional
        Colour per group, keyed by the group or in order of the groups. If None,
        `color` for a single group, else matplotlib's colour cycle.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If None, a new figure, its height fitted to the number of
        lines.
    subplots : callable, optional
        Creates the figure and axes when `ax` is None, called as
        ``subplots(figsize=...)`` or ``subplots()``; a house style passes its own. If
        None, :func:`matplotlib.pyplot.subplots`, an unset width (None) taken from
        ``rcParams``.
    front : {'lower', 'upper'}
        Lines drawn in front where curves overlap: 'lower' suits rising curves,
        'upper' hanging ones.
    fill : color, 'auto', 'shade' or None
        Fill between each curve and its baseline. If a colour, that colour. If
        'shade', a shade from the first colour of `shade` in front to the second at
        the back, with one group the lines too. If 'auto', white for a single group;
        for several, each group's colour, so transparent that where all overlap it is
        as dark as two groups at 0.18. If None, no fill.
    shade : (color, color)
        Front and back colour of ``fill='shade'``.
    fill_properties : dict, optional
        Keyword arguments for :meth:`matplotlib.axes.Axes.fill_between`, drawing the
        fills; they override the defaults.
    line_properties : dict, optional
        Keyword arguments for :meth:`matplotlib.axes.Axes.plot`, drawing the curves;
        they override the defaults.
    baseline_properties : dict, optional
        Keyword arguments for :meth:`matplotlib.axes.Axes.plot`, drawing the
        baselines; they override the defaults. ``{"visible": False}`` hides them.
    tick_every : int
        Label every `tick_every`-th line.
    legend : bool
        If True and there are several groups, draw a legend of the groups.
    zeroline : bool
        If True, draw a vertical line at zero.
    percent : bool
        If True, the values are fractions, shown in percent on the x axis.

    Notes
    -----
    Parameters `scale` to `colors` shape the table, so they apply only when `data` is a
    mapping; with a table, they must keep their defaults.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> edges = np.linspace(-0.04, 0.08, 49)
    >>> mids = (edges[:-1] + edges[1:]) / 2
    >>> samples = {str(y): rng.normal(0.02, 0.01, 1000) for y in range(2020, 2026)}
    >>> curves = {
    ...     y: (mids, np.histogram(v, edges, density=True)[0]) for y, v in samples.items()
    ... }
    >>> fig = charts.plot_ridge(curves)
    """
    import matplotlib.pyplot as plt

    coords = as_coords(
        data,
        ridge_table,
        scale=scale,
        height=height,
        direction=direction,
        order=order,
        time_fmt=time_fmt,
        line_labels=line_labels,
        color=color,
        colors=colors,
    )
    if tick_every < 1:
        msg = "tick_every must be at least 1"
        raise ValueError(msg)
    if ax is None:
        # 0.3 inch per row and 1 for the frame, between 4 and 15 inches
        n = coords["floor"].nunique()
        _, ax = (subplots or new_axes)(figsize=(None, min(15, max(4, 0.3 * n + 1))))
    n_groups = coords["group"].nunique()
    toward = {"lower": -1.0, "upper": 1.0}[front]  # front rows get the higher zorder

    shade_of = {}
    if fill == "shade":
        # front row first: the lowest baseline with front='lower'
        rows = sorted(coords["floor"].unique(), reverse=toward > 0)
        ramp = LinearSegmentedColormap.from_list("shade", list(shade))
        steps = np.linspace(0.0, 1.0, len(rows)) if len(rows) > 1 else [0.0]
        shade_of = {r: hex_color(ramp(v)) for r, v in zip(rows, steps, strict=True)}

    # every ridge above the grid lines (zorder < 1), stacked by ``front``; within a
    # ridge the fill, then the baseline, then the curve, groups in order
    z0 = float(coords["floor"].abs().max()) + 1.0
    labelled = set()
    for _, s in coords.groupby(["floor", "sub"], sort=True):
        s = s.sort_values("x")
        group = s["group"].iloc[0]
        # one legend entry per group: only its first curve is labelled
        label = f"_{group}" if group in labelled else group
        labelled.add(group)
        fl = float(s["floor"].iloc[0])
        z = z0 + toward * fl + 1e-3 * int(s["sub"].iloc[0])
        line = s["color"].iloc[0]
        face = fill
        if fill == "auto" and n_groups > 1:
            # where all groups overlap, as dark as two groups at 0.18
            face = hex_color(line, alpha=1 - (1 - 0.18) ** (2 / n_groups))
        elif fill == "auto":
            face = COLORS["white"]
        elif fill == "shade":
            # with several groups, the lines keep the groups' colours
            face = shade_of[fl]
            line = face if n_groups == 1 else line
        if face is not None:
            ax.fill_between(
                s["x"],
                fl,
                s["value"],
                **merged({"facecolor": face, "lw": 0}, fill_properties),
                zorder=z,
            )
        ax.plot(
            s["x"],
            s["value"],
            **merged({"color": line, "lw": 0.9, "label": label}, line_properties),
            zorder=z + 5e-4,
        )
        ax.plot(
            [s["x"].min(), s["x"].max()],
            [fl, fl],
            **merged({"color": COLORS["light_gray"], "lw": 0.6}, baseline_properties),
            zorder=z + 2e-4,
        )

    ticks = coords.drop_duplicates("floor").sort_values("floor")[["floor", "label"]]
    ticks = ticks.iloc[::tick_every]  # always keeps the bottom row
    ax.set_yticks(ticks["floor"].to_numpy(), ticks["label"].tolist())
    lo = min(coords["value"].min(), coords["floor"].min())
    hi = max(coords["value"].max(), coords["floor"].max())
    pad = 0.05 * (hi - lo or 1.0)  # 5% margin
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(left=False)
    if percent:
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, symbol=""))
        ax.set_xlabel("%")
    if zeroline:
        # as a zero line, vertical: above the grid, below the ridges
        ax.axvline(
            0.0, color=COLORS["gray"], lw=plt.rcParams["lines.linewidth"], zorder=0.9
        )
    if legend and n_groups > 1:
        ax.legend()
    # the axes of a chart lie in a figure, not in a subfigure
    return cast("plt.Figure", ax.figure)
