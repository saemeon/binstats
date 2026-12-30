"""The coords contract and the helpers the chart modules share.

A coords frame is what a chart draws, one row per point of a series ``label`` of
``group`` (order ``sub``) at ``x``: a band from ``floor`` to ``value = floor + dist`` in
``color`` (:data:`COORD_COLUMNS`); a plain pandas frame, saved with
``to_csv(path, index=False, sep=";")``.
"""

from __future__ import annotations

import datetime
import inspect
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Any, Literal, cast

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import BoundaryNorm, ListedColormap, to_hex, to_rgba

#: The charts' default colours; a caller passes its own palette through each chart's
#: colour arguments.
#: The curves of a chart: per key, the pair ``(along, values)`` as sequences or arrays
#: (the result of ``binstats.to_arrays``).
Curves = Mapping[Any, tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]]

COLORS: dict[str, str] = {
    "black": "#000000",
    "white": "#FFFFFF",
    "dark_gray": "#4d4d4d",
    "gray": "#7f7f7f",
    "light_gray": "#cccccc",
    "dark_blue": "#3e5570",
    "light_blue": "#7CA3C6",
    "dark_red": "#94282f",
    "light_red": "#e84133",
}


def new_axes(
    *, figsize: tuple[float | None, float | None] | None = None
) -> tuple[Any, Any]:
    """Return a new figure and axes from pyplot; an unset size (None) from ``rcParams``."""
    import matplotlib.pyplot as plt

    if figsize is not None:
        width, height = mpl.rcParams["figure.figsize"]
        figsize = (figsize[0] or width, figsize[1] or height)
    return plt.subplots(figsize=figsize)


def draw_zeroline(ax: Any) -> None:
    """Draw the horizontal line at zero: the axes' own ``zeroline`` where it has one."""
    if callable(getattr(ax, "zeroline", None)):
        ax.zeroline()
        return
    lo, hi = ax.get_ylim()
    if min(lo, hi) <= 0 <= max(lo, hi):
        ax.axhline(
            0.0, color=COLORS["black"], lw=mpl.rcParams["lines.linewidth"], zorder=0.9
        )


#: Column contract of a coords frame, in order.
COORD_COLUMNS: tuple[str, ...] = (
    "label",
    "group",
    "sub",
    "x",
    "floor",
    "dist",
    "value",
    "color",
)


def check_coords(c: pd.DataFrame) -> pd.DataFrame:
    """Return ``c`` after checking its columns and ``value == floor + dist``.

    Parameters
    ----------
    c : pandas.DataFrame
        Coords frame.
    """
    missing = [col for col in COORD_COLUMNS if col not in c.columns]
    if missing:
        msg = f"not the table of a chart, missing columns: {missing}; to draw a histogram, give its axis"
        raise ValueError(msg)
    ok = np.isclose(c["value"], c["floor"] + c["dist"], equal_nan=True)
    if not ok.all():
        msg = "value must equal floor + dist"
        raise ValueError(msg)
    return c


def as_coords(
    data: pd.DataFrame | Mapping[Any, Any],
    make: Callable[..., pd.DataFrame],
    *,
    keep: Collection[str] = (),
    **options: Any,
) -> pd.DataFrame:
    """Return ``data`` if it is a coords frame, else the coords ``make`` computes from it.

    With a coords frame, an option of ``make`` set to other than its default would have
    no effect and raises; the options in ``keep`` are allowed.

    Parameters
    ----------
    data : pandas.DataFrame or mapping
        Coords frame, or the inputs of ``make``.
    make : callable
        Export function, e.g. ``fan_table``.
    keep : collection of str
        Options of ``make`` that the plot uses too, allowed with a coords frame.
    **options
        Options of ``make``.
    """
    if isinstance(data, pd.DataFrame):
        defaults = inspect.signature(make).parameters
        unused = [
            k
            for k, v in options.items()
            if k not in keep and not _is_default(v, defaults[k].default)
        ]
        if unused:
            name = cast("Any", make).__name__  # a table function
            msg = f"{unused} only apply to a mapping, not to a table of {name}; leave them out"
            raise ValueError(msg)
        return check_coords(data)
    if isinstance(data, Mapping):
        return make(data, **options)
    msg = f"expected a histogram with its axis, or a mapping, got {type(data).__name__} without an axis"
    raise TypeError(msg)


def numbers_of(
    data: Any,
    axis: str | None,
    compute: Callable[..., Curves],
    **statistic: Any,
) -> Any:
    """Return the numbers of a chart: of the histogram ``data`` with ``axis``, else ``data`` itself.

    Parameters
    ----------
    data : DataFrame or mapping
        Histogram, or without ``axis`` the numbers.
    axis : str, optional
        Axis of the histogram to measure.
    compute : callable
        Function of ``binstats._chart_numbers``.
    **statistic
        Options of ``compute``; without ``axis`` they must keep their defaults.
    """
    parameters = inspect.signature(compute).parameters
    if axis is not None:
        for name, parameter in parameters.items():
            missing = statistic.get(name) is None and name not in ("h", "axis")
            if missing and parameter.default is inspect.Parameter.empty:
                msg = f"the chart of a histogram needs {name}"
                raise TypeError(msg)
        return compute(data, axis, **statistic)
    unused = [
        name
        for name, value in statistic.items()
        if value is not None and not _is_default(value, parameters[name].default)
    ]
    if unused:
        msg = f"{unused} only apply to a histogram: give its axis"
        raise TypeError(msg)
    return data


def split_options(
    options: Mapping[str, Any], compute: Callable[..., Curves]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the options of ``compute`` and the other ones."""
    names = inspect.signature(compute).parameters
    statistic = {k: v for k, v in options.items() if k in names}
    looks = {k: v for k, v in options.items() if k not in names}
    if "colors" in looks:
        looks["colors"] = named_colors(looks["colors"], statistic.get("labels"))
    return statistic, looks


def named_colors(colors: Any, labels: Mapping[Any, str] | None) -> Any:
    """Return ``colors`` keyed by the names that ``labels`` gives the groups, if it is a mapping."""
    if labels is None or not isinstance(colors, Mapping):
        return colors
    return {labels[g]: c for g, c in colors.items() if g in labels}


def _is_default(value: Any, default: Any) -> bool:
    """Return whether ``value`` is ``default``; an array or other ambiguous value is not."""
    if value is default:
        return True
    try:
        return bool(value == default)
    except (TypeError, ValueError):
        return False


def bin_label(
    *, scale: float = 1.0, unit: str = "", decimals: int | None = None
) -> Callable[[float, float], str]:
    """Return a bin-label function ``(lo, hi) -> str``.

    Open bins read ``< hi`` and ``≥ lo``, a bin with ``lo == hi`` its value.

    Parameters
    ----------
    scale : float
        Factor on the edges, e.g. 100 for fractions shown in percent.
    unit : str
        Suffix of the label, e.g. ``"%"``.
    decimals : int, optional
        Number of decimals. If None, the shortest form (``:g``).
    """

    def num(v: float) -> str:
        v = v * scale
        return f"{v:.{decimals}f}" if decimals is not None else f"{v:g}"

    def fmt(lo: float, hi: float) -> str:
        if lo == hi:
            return f"{num(lo)}{unit}"
        if np.isinf(lo):
            return f"< {num(hi)}{unit}"
        if np.isinf(hi):
            return f"≥ {num(lo)}{unit}"
        return f"{num(lo)} to {num(hi)}{unit}"

    return fmt


def merged(defaults: dict[str, Any], given: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the keyword arguments of an artist: `defaults`, then the caller's own."""
    return defaults | dict(given or {})


def hex_color(color: Any, *, alpha: float | None = None) -> str:
    """Return a matplotlib colour as hex, ``#rrggbbaa`` if ``alpha`` is given."""
    if alpha is None:
        return to_hex(color)
    return to_hex(to_rgba(color, alpha), keep_alpha=True)


def is_time(rows: pd.Series) -> bool:
    """Return whether the rows are times."""
    return pd.api.types.is_datetime64_any_dtype(rows)


def span(x: pd.Series, width: Any) -> Any:
    """Return ``width`` in units of ``x``: days for times, unchanged for positions."""
    return pd.to_timedelta(width, unit="D") if is_time(x) else width


def period_days(times: Iterable[Any]) -> float:
    """Return the median spacing of the times in days, 30 for a single time."""
    t = pd.to_datetime(pd.Series(sorted(set(times))))
    if len(t) < 2:
        return 30.0
    return float(t.diff().dt.total_seconds().median()) / 86400


def row_group_keys(mapping: Mapping[Any, Any]) -> list[tuple[Any, Any]]:
    """Return the keys as ``(row, group)``; a key that is no tuple is a row of group ``"all"``."""
    if not mapping:
        msg = "no data: the mapping is empty"
        raise ValueError(msg)
    return [k if isinstance(k, tuple) else (k, "all") for k in mapping]


def as_rows(rows: Sequence[Any]) -> pd.Series:
    """Return the rows as a Series; dates and periods become times.

    An array keeps the unit of numpy dates.
    """
    rows = list(rows)
    if rows and all(isinstance(r, pd.Period) for r in rows):
        return pd.Series(pd.PeriodIndex(rows).to_timestamp())
    if rows and all(
        isinstance(r, datetime.date) and not isinstance(r, datetime.datetime)
        for r in rows
    ):
        return pd.Series(pd.to_datetime(rows))
    if len({isinstance(r, str) for r in rows}) > 1:
        msg = "the keys mix strings and other values; pass them all as strings"
        raise ValueError(msg)
    return pd.Series(np.array(rows))


def is_category(rows: pd.Series) -> bool:
    """Return whether the rows are categories: neither times nor numbers."""
    return not is_time(rows) and not pd.api.types.is_numeric_dtype(rows)


def row_order(rows: pd.Series, *, labels: Mapping[Any, str] | None = None) -> list[Any]:
    """Return the distinct rows in order: those in ``labels`` first, then the rest sorted."""
    present = set(rows)
    first = [v for v in labels or {} if v in present]
    return first + sorted(present - set(first))


def row_positions(
    rows: pd.Series, *, labels: Mapping[Any, str] | None = None
) -> tuple[pd.Series, float]:
    """Return the position of each row on the x axis, and the typical spacing.

    Times and numbers are their own positions; the spacing is the median gap, in
    days for times. Other rows (strings) are numbered 0, 1, 2, ... in
    :func:`row_order`.
    """
    if is_time(rows):
        return rows, period_days(rows)
    if pd.api.types.is_numeric_dtype(rows) and not pd.api.types.is_bool_dtype(rows):
        values = np.unique(rows.to_numpy(float))
        if not np.isfinite(values).all():
            msg = "x values must be finite to be positions (an open bin's -inf or inf); pass strings for categories"
            raise ValueError(msg)
        return rows.astype(float), float(np.median(np.diff(values))) if len(
            values
        ) > 1 else 1.0
    order = {v: float(i) for i, v in enumerate(row_order(rows, labels=labels))}
    return rows.map(order), 1.0


def row_widths(position: pd.Series) -> pd.Series:
    """Return each row's distance to the next x, in days for times.

    The last row gets the median distance.
    """
    values = pd.Series(sorted(set(position)))
    gaps = values.diff().shift(-1)
    if is_time(values):
        gaps = gaps.dt.total_seconds() / 86400
        single = 30.0
    else:
        single = 1.0
    gaps = gaps.fillna(gaps.median() if gaps.notna().any() else single)
    return position.map(dict(zip(values, gaps, strict=True)))


def row_labels(
    rows: pd.Series,
    *,
    labels: Mapping[Any, str] | None = None,
    time_fmt: str | None = None,
) -> pd.Series:
    """Return the name of each row: from ``labels``, else its formatted value.

    Times are formatted with ``time_fmt``; if None, as years, months or days, as fine
    as their spacing.
    """
    if is_time(rows):
        if time_fmt is None:
            days = period_days(rows)
            time_fmt = "%Y" if days >= 365 else "%Y-%m" if days >= 28 else "%Y-%m-%d"
        default = pd.to_datetime(rows).dt.strftime(time_fmt)
    else:
        default = rows.map(lambda v: f"{v:g}" if isinstance(v, float) else str(v))
    if labels is None:
        return default
    return rows.map(labels).fillna(default)


def group_colors(
    groups: Sequence[Any], *, color: Any, colors: Any = None
) -> dict[Any, str]:
    """Return a colour per group from a mapping or a list.

    If ``colors`` is None, ``color`` for a single group, else matplotlib's colour cycle.
    """
    if colors is None and len(groups) == 1:
        return {groups[0]: hex_color(color)}
    if isinstance(colors, dict):
        return {g: hex_color(colors[g]) for g in groups}
    if colors is None:
        colors = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    palette = list(colors)
    return {g: hex_color(palette[i % len(palette)]) for i, g in enumerate(groups)}


def bin_table(
    shares: Curves,
) -> pd.DataFrame:
    """Return one row per key and bin, bins numbered over all keys from the lowest.

    ``row, group, bin, lo, hi, share``; a key's bins are an ``(n, 2)`` array of lower
    and upper edges or ``n + 1`` edges (as ``np.histogram`` returns them).
    """
    keys = row_group_keys(shares)
    bounds, values = [], []
    for b, v in shares.values():
        b = np.asarray(b, dtype=float)
        bounds.append(b if b.ndim == 2 else np.column_stack([b[:-1], b[1:]]))
        values.append(np.asarray(v, dtype=float))
    number = {
        bin_: i for i, bin_ in enumerate(sorted({tuple(r) for b in bounds for r in b}))
    }
    n = [len(b) for b in bounds]
    lo = np.concatenate([b[:, 0] for b in bounds]) if bounds else np.array([])
    hi = np.concatenate([b[:, 1] for b in bounds]) if bounds else np.array([])
    return pd.DataFrame(
        {
            "row": as_rows(
                [r for (r, _), m in zip(keys, n, strict=True) for _ in range(m)]
            ),
            "group": [g for (_, g), m in zip(keys, n, strict=True) for _ in range(m)],
            "bin": [number[(a, b)] for a, b in zip(lo, hi, strict=True)],
            "lo": lo,
            "hi": hi,
            "share": np.concatenate(values) if values else np.array([]),
        }
    )


def row_ticks(coords: pd.DataFrame) -> pd.Series | None:
    """Return the x tick of each row by its name; None if the coords have no ``row`` column.

    With a ``width`` column, a tick sits in the middle of its row's bars or cells.
    """
    if "row" not in coords.columns:
        return None
    rows = coords.groupby("row", sort=False)
    ticks = rows["x"].min()
    if "width" in coords.columns:
        ticks = (ticks + rows["x"].max() + rows["width"].first()) / 2
    return ticks.sort_values()


def label_rows(ax: Any, coords: pd.DataFrame) -> None:
    """Name the x ticks after the rows, if the coords have a ``row`` column."""
    ticks = row_ticks(coords)
    if ticks is not None:
        ax.set_xticks(ticks.to_numpy(), ticks.index.tolist())


def bin_colorbar(
    ax: Any,
    bins: pd.DataFrame,
    *,
    ends: Literal["auto", "open", "closed"] = "auto",
    edge_fmt: Callable[[float, float], str] | None = None,
    **kwargs: Any,
) -> Colorbar:
    """Add a colourbar with one equal block per bin, lowest bin first.

    Ticks sit at the edges between bins; a bin with ``lo == hi`` is labelled at
    its centre.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes the colourbar belongs to.
    bins : pandas.DataFrame
        Columns ``bin_lo``, ``bin_hi`` and ``color``, e.g. a coords frame; rows
        without edges are ignored.
    ends : {'auto', 'open', 'closed'}
        Outer blocks pointed (``'open'``) or square (``'closed'``); ``'auto'``:
        pointed where the outer edge is infinite.
    edge_fmt : callable, optional
        Label function ``(lo, hi) -> str`` as from :func:`bin_label`; an edge
        ``v`` reads ``edge_fmt(v, v)``. If None, ``bin_label()``.
    **kwargs
        Passed to :meth:`matplotlib.figure.Figure.colorbar`.
    """
    b = bins.dropna(subset=["bin_lo", "bin_hi"])
    b = b.drop_duplicates(["bin_lo", "bin_hi"]).sort_values(["bin_lo", "bin_hi"])
    lo, hi = b["bin_lo"].to_numpy(float), b["bin_hi"].to_numpy(float)
    colors, n = b["color"].tolist(), len(b)
    if n == 0:
        msg = "no bins to show"
        raise ValueError(msg)
    lower = {"open": True, "closed": False, "auto": bool(np.isinf(lo[0]))}[ends]
    upper = {"open": True, "closed": False, "auto": bool(np.isinf(hi[-1]))}[ends]
    # a colorbar needs at least one square block
    upper = upper and n - lower - upper >= 1
    lower = lower and n - lower - upper >= 1

    inner = colors[int(lower) : n - int(upper)]
    k = len(inner)
    cmap = ListedColormap(inner).with_extremes(
        under=colors[0] if lower else None, over=colors[-1] if upper else None
    )
    extend = {(0, 0): "neither", (1, 0): "min", (0, 1): "max", (1, 1): "both"}
    cbar = ax.figure.colorbar(
        ScalarMappable(norm=BoundaryNorm(np.arange(k + 1), k), cmap=cmap),
        ax=ax,
        extend=extend[int(lower), int(upper)],
        extendfrac=1 / k,
        **kwargs,
    )
    cbar.outline.set_visible(False)

    # bin i occupies [i - lower, i - lower + 1] on the colorbar's scale
    fmt = edge_fmt or bin_label()
    point = lo == hi
    ticks = {}
    for i in range(n):
        pos = i - int(lower)
        if point[i]:
            ticks[pos + 0.5] = fmt(lo[i], lo[i])
            continue
        if i == 0 and np.isfinite(lo[i]):
            ticks[pos] = fmt(lo[i], lo[i])
        if np.isfinite(hi[i]) and not (i + 1 < n and point[i + 1]):
            ticks[pos + 1] = fmt(hi[i], hi[i])
    shown = {p: t for p, t in ticks.items() if 0 <= p <= k}
    cbar.set_ticks(list(shown), labels=list(shown.values()))
    cbar.minorticks_off()
    return cbar
