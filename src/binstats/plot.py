"""Charts of a histogram: the statistic along an axis, as the table of a chart.

Each ``prep_<kind>_plot`` returns the table of a :mod:`binstats.charts` chart, which
``plot_<kind>`` draws. The charts (and matplotlib) are imported only there, so
binstats loads without them.
"""

from __future__ import annotations

import datetime
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import narwhals as nw
import numpy as np
import numpy.typing as npt
import pandas as pd

from . import ops
from ._axes import axes as axes_of
from ._axes import first_of_year
from .export import export
from .ops import project, rebin
from .representations import density, mass, quantile, unresolved
from .stats import total

if TYPE_CHECKING:
    from collections.abc import Hashable

    from matplotlib.typing import ColorType
    from narwhals.typing import IntoFrame

#: Normalization of shares: of the row's own total, of a base period's, or none.
Normalize = Literal["self", "base"] | None
#: Base period of ``normalize='base'``: the first time of the year, or a function.
Base = Literal["first_of_year"] | Callable[[Any], Any]

__all__ = [
    "QUANTILE_SETS",
    "prep_fan_plot",
    "prep_heatmap_plot",
    "prep_ridge_plot",
    "prep_shares_plot",
]


# ---------------------------------------------------------------------------
# cells and shares of a histogram
# ---------------------------------------------------------------------------


def _to_pandas(frame: IntoFrame) -> pd.DataFrame:
    """Return a small frame of any engine as pandas, dates as ``datetime64[ns]``."""
    out = ops._pandas(frame)
    dates = [c for c in out.columns if _is_date(out[c])]
    return out.assign(
        **{c: pd.to_datetime(out[c]).astype("datetime64[ns]") for c in dates}
    )


def _is_date(column: pd.Series) -> bool:
    """Return whether ``column`` holds dates not yet in ``datetime64[ns]``."""
    if pd.api.types.is_datetime64_any_dtype(column):
        return column.dtype != "datetime64[ns]"
    if column.dtype != object:
        return False
    values = column.dropna()
    return len(values) > 0 and isinstance(values.iloc[0], datetime.date)


def _cells(
    h: IntoFrame,
    axis: str,
    *,
    x: str = "date",
    group: str | None = None,
    freq: str | None = None,
    weight: str = "count",
    moments: bool = False,
) -> pd.DataFrame:
    """Return the weight per value of `x`, group and bin of `axis`.

    Columns ``row``, ``group``, ``x_lo``, ``x_hi`` and ``count`` (the weight). Cells
    without a bin on `axis` or without a group are left out.

    Parameters
    ----------
    h : DataFrame
        Histogram.
    axis : str
        Axis to measure, e.g. ``"delay"``.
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
    moments : bool
        If True, the weight is ``sum_weight``; ``count`` and ``sum_x``, ``min_x``,
        ``max_x`` hold the histogram's own, where it has them.
    """
    found = axes_of(nw.from_native(h).collect_schema().names())

    def axis_of(column: str) -> str:
        for a, cols in found.items():
            if column in cols:
                return a
        msg = f"{column!r} is no axis of the histogram"
        raise KeyError(msg)

    # an interval axis lines up, or groups, by its lower edge
    row = f"{x}_lo" if x in found and f"{x}_lo" in found[x] else x
    if group is not None and group in found and f"{group}_lo" in found[group]:
        group = f"{group}_lo"
    keep = [axis_of(row), *([axis_of(group)] if group else []), axis]
    p = project(h, *dict.fromkeys(keep), sort=True)
    if freq is not None:
        p = rebin(p, axis_of(row), freq=freq, sort=True)
    p = _to_pandas(p)  # small after the projection, on any engine
    lo, hi = f"{axis}_lo", f"{axis}_hi"
    p = p.dropna(subset=[lo, hi, *([group] if group else [])])
    out = pd.DataFrame(
        {
            "row": p[row],
            "group": p[group] if group else "all",
            "x_lo": p[lo].astype(float),
            "x_hi": p[hi].astype(float),
            "count": p[weight].astype(float),
        }
    )
    if moments:
        out = out.rename(columns={"count": "sum_weight"})
        stored = {"count": "count", **{f"{m}_{axis}": f"{m}_x" for m in ("sum", "min", "max")}}  # fmt: skip
        out = out.assign(**{new: p[old] for old, new in stored.items() if old in p})
    return out.sort_values(["row", "group", "x_lo", "x_hi"], ignore_index=True)


def _base_of(times: pd.Series, base: Base) -> Callable[[Any], Any]:
    """Map a time to its base period: ``base``, or the first time of its year."""
    return first_of_year(times) if base == "first_of_year" else base


def _shares(
    d: pd.DataFrame,
    edges: Sequence[float] | np.ndarray,
    *,
    normalize: Normalize,
    base: Base = "first_of_year",
    interpolate: bool = False,
) -> pd.DataFrame:
    """Return the share of each bin: columns ``row, group, bin, lo, hi, share``.

    Parameters
    ----------
    d : pandas.DataFrame
        Output of :func:`_cells`.
    edges : sequence of float
        Bin edges, strictly increasing; ``-inf`` and ``inf`` give open outer bins.
    normalize : {'self', 'base', None}
        ``'self'``: share of the row's own total. ``'base'``: share of the total
        of the group's base period. If None, the weights.
    base : 'first_of_year' or callable
        Base period for ``normalize='base'``: the earliest time of the same year
        in the data, or a function that maps a time to its base time, which must
        be in the data.
    interpolate : bool
        If True, edges not resolved by the histogram are allowed, and its bins are
        split evenly. If False, such edges raise.
    """
    by = ["row", "group"]
    if normalize is None:
        n = d.assign(share=d["count"])
    elif normalize == "self":
        n = ops.normalize(d, by=by, sort=True)
    elif normalize == "base":
        n = ops.normalize(
            d, by=by, ref=_base_of(d["row"], base), along="row", sort=True
        )
    else:
        msg = "normalize must be 'self', 'base' or None"
        raise ValueError(msg)
    m = mass(n, "x", edges, by=by, weight="share", interpolate=interpolate)
    return m.rename(columns={"x_lo": "lo", "x_hi": "hi"})


# ---------------------------------------------------------------------------
# fan
# ---------------------------------------------------------------------------


#: Named quantile sets for :func:`prep_fan_plot`.
QUANTILE_SETS: dict[str, tuple[float, ...]] = {
    "many": (0.1, 0.25, 0.35, 0.4, 0.45, 0.49, 0.51, 0.55, 0.6, 0.65, 0.75, 0.9),
    "narrow": (0.25, 0.45, 0.47, 0.53, 0.55, 0.75),
    "quartiles": (0.25, 0.75),
    "deciles": (0.1, 0.25, 0.75, 0.9),
}


def prep_fan_plot(
    h: IntoFrame,
    axis: str,
    *,
    quantiles: Sequence[float] | str = "many",
    x: str = "date",
    freq: str | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
    x_labels: Mapping[Any, str] | None = None,
    median: bool = True,
    color: ColorType = "#4d4d4d",  # charts.COLORS['dark_gray']
    alpha: float | None = None,
) -> pd.DataFrame:
    """Return the fan chart table of the quantiles of `axis` along `x`.

    The quantiles of `axis` per value of `x`, as the table of
    :func:`~binstats.charts.fan_table`, which lists its
    columns; :func:`~binstats.charts.plot_fan` draws it. A quantile in an open outer
    bin is set to the bin's finite edge, with a warning; a median there stays null.

    Parameters
    ----------
    h : DataFrame
        Histogram.
    axis : str
        Axis to measure, e.g. ``"delay"``.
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
        Tick labels of the values of `x` that are strings, keyed by the value; also
        their order.
    median : bool
        If True, the table includes the median.
    color : color
        Colour of the median and, at opacity `alpha`, of the bands.
    alpha : float, optional
        Opacity of each band. If None, chosen so that where all bands overlap, the
        fan is as dark as six bands at 0.22.

    Examples
    --------
    >>> table = binstats.prep_fan_plot(h, "delay", quantiles="deciles")
    >>> fig = binstats.charts.plot_fan(table)
    """
    if isinstance(quantiles, str):
        quantiles = QUANTILE_SETS[quantiles]
    levels = [
        *sorted(v for v in quantiles if v < 0.5),
        *sorted((v for v in quantiles if v > 0.5), reverse=True),
        0.5,
    ]
    d = _cells(h, axis, x=x, freq=freq, weight=weight, moments=True)
    by = ["row", "group"]
    options: Any = {"by": by, "weight": "sum_weight", "spread": spread}
    # every group, also one without weight (NaN)
    groups = total(d, "x", by=by, weight="sum_weight")
    plain = export(
        quantile(d, "x", levels, **options, tail=tail), "q", by=by, groups=groups
    )
    edge = export(
        quantile(d, "x", levels, **options, tail="edge"), "q", by=by, groups=groups
    )
    # a quantile in an open tail is capped at the outermost finite edge (the
    # median is not)
    capped, n_capped = {}, 0
    for key, (q, v) in plain.items():
        cap = np.isnan(v) & ~np.isnan(edge[key][1]) & (q != 0.5)
        capped[key] = (q, np.where(cap, edge[key][1], v))
        n_capped += int(cap.sum())
    if n_capped:
        warnings.warn(
            f"{n_capped} quantile values fall into an open tail; "
            "their bands are capped at the outermost finite edge",
            stacklevel=2,
        )
    from .charts.fan import fan_table

    return fan_table(
        capped,
        x_labels=x_labels,
        median=median,
        color=color,
        alpha=alpha,
    )


# ---------------------------------------------------------------------------
# ridge
# ---------------------------------------------------------------------------


def _drop_bins(d: pd.DataFrame, drop: Sequence[tuple[float, float]]) -> pd.DataFrame:
    """Set the weight of the bins inside each ``drop`` interval to 0.

    The bins stay, so their edges are known; each interval must be whole bins.
    """
    rest = d.copy()
    for lo, hi in drop:
        lo, hi = float(lo), float(hi)
        if lo >= hi:
            msg = f"drop interval ({lo:g}, {hi:g}) needs lo < hi"
            raise ValueError(msg)
        if bad := unresolved(rest, "x", [lo, hi], by=["row", "group"]):
            msg = (
                f"bins reach across the drop interval ({lo:g}, {hi:g}) at {bad}; "
                "use an interval on the data's bin edges"
            )
            raise ValueError(msg)
        inside = (rest["x_lo"] >= lo) & (rest["x_hi"] <= hi)
        rest.loc[inside, "count"] = 0.0
    return rest


def prep_ridge_plot(
    h: IntoFrame,
    axis: str,
    grid: npt.ArrayLike,
    *,
    x: str = "date",
    group: str | None = None,
    freq: str | None = None,
    weight: str = "count",
    smooth: float = 0.0,
    height: float = 0.9,
    normalize: Literal["area", "peak", "none"] = "area",
    direction: Literal["up", "down"] = "up",
    order: Literal["newest_first", "oldest_first"] = "newest_first",
    drop: Sequence[tuple[float, float]] = (),
    time_fmt: str | None = None,
    x_labels: Mapping[Any, str] | None = None,
    color: ColorType = "#4d4d4d",  # charts.COLORS['dark_gray']
    colors: Mapping[Hashable, ColorType] | Sequence[ColorType] | None = None,
    labels: Mapping[Any, str] | None = None,
) -> pd.DataFrame:
    """Return the ridgeline table of the density of `axis` along `x`.

    One curve per value of `x` and group: the density of `axis` on `grid`, smoothed if
    asked. The result is the table of
    :func:`~binstats.charts.ridge_table`, which lists its
    columns; :func:`~binstats.charts.plot_ridge` draws it.

    Parameters
    ----------
    h : DataFrame
        Histogram.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    grid : array_like
        Points along `axis` at which the density is evaluated, strictly increasing;
        they must stay out of open outer bins.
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
    smooth : float
        Width of the Gaussian smoothing: a standard deviation, in units of `axis`.
        With 0, no smoothing.
    height : float
        Height in lines (1: up to the line above) of the 99.5th percentile of all
        values, or with ``normalize='peak'`` of each curve's peak.
    normalize : {'area', 'peak', 'none'}
        What the heights show. If 'area', densities of the shares, on one scale for
        all curves. If 'peak', each curve's peak at `height`. If 'none', densities
        of the weight on one scale, so that the heights also show each line's total.
    direction : {'up', 'down'}
        If 'up', the curves rise above their baseline; if 'down', they hang below
        it.
    order : {'newest_first', 'oldest_first'}
        If 'newest_first', the last value of `x` is at the bottom; if
        'oldest_first', the first.
    drop : sequence of (float, float)
        Intervals ``(lo, hi)`` of whole bins left out of the curves, e.g. a spike of
        exact zeros ``[(-0.0025, 0.0025)]``; their weight still counts in each
        line's total.
    time_fmt : str, optional
        Format of line labels that are times, as for
        :meth:`datetime.datetime.strftime`. If None, years, months or days, as fine
        as their spacing.
    x_labels : mapping, optional
        Labels of the lines, keyed by the value of `x`. These lines come first, in
        this order; the others follow, sorted.
    color : color
        Colour of the curves with a single group.
    colors : mapping or list, optional
        Colour per group, keyed by the group or in order of the groups. If None,
        `color` for a single group, else matplotlib's colour cycle.
    labels : mapping, optional
        Names of the groups, keyed by the group. If given, only these groups are
        drawn, in this order.

    Examples
    --------
    >>> grid = np.linspace(-10, 50, 121)
    >>> table = binstats.prep_ridge_plot(h, "delay", grid, freq="Y")
    >>> fig = binstats.charts.plot_ridge(table)
    """
    d = _cells(h, axis, x=x, group=group, freq=freq, weight=weight)
    if labels is not None:
        # groups numbered in the order of ``labels``; the names replace the
        # numbers at the end
        rank = {g: i for i, g in enumerate(labels)}
        d = (
            d[d["group"].isin(rank)]
            .assign(group=lambda x: x["group"].map(rank))
            .sort_values(["row", "group", "x_lo", "x_hi"], ignore_index=True)
        )
        if isinstance(colors, Mapping):
            colors = {rank[g]: c for g, c in colors.items() if g in rank}
    grid = np.asarray(grid, dtype=float)

    full = d
    if drop:
        d = _drop_bins(d, drop)

    by = ["row", "group"]
    totals = total(full, "x", by=by).rename(columns={"total": "_total"})
    dd = density(d, "x", grid, by=by, smooth=float(smooth))
    if dd["density"].isna().any():
        msg = "the grid reaches into an open tail of the data; narrow the grid"
        raise ValueError(msg)
    if normalize == "area":
        # per unit of weight: the row's total includes the dropped bins
        dd = dd.merge(totals, on=by)
        dd["density"] = np.where(dd["_total"] > 0, dd["density"] / dd["_total"], 0.0)
        dd = dd.drop(columns="_total")
    elif normalize not in ("peak", "none"):
        msg = "normalize must be 'area', 'peak' or 'none'"
        raise ValueError(msg)
    curves = export(dd, "x", by=by, value="density")
    from .charts.ridge import ridge_table

    out = ridge_table(
        curves,
        scale="peak" if normalize == "peak" else "common",
        height=height,
        direction=direction,
        order=order,
        time_fmt=time_fmt,
        line_labels=x_labels,
        color=color,
        colors=colors,
    )
    if labels is None:
        return out
    names = list(labels.values())
    return out.assign(group=out["group"].map(lambda i: names[i]))


# ---------------------------------------------------------------------------
# stacked and diverging shares
# ---------------------------------------------------------------------------


def prep_shares_plot(
    h: IntoFrame,
    axis: str,
    edges: Sequence[float],
    *,
    x: str = "date",
    group: str | None = None,
    freq: str | None = None,
    weight: str = "count",
    x_labels: Mapping[Any, str] | None = None,
    percent: bool = True,
    pivot: float | None = None,
    pivot_side: Literal["positive", "negative", "center"] = "positive",
    normalize: Normalize = "self",
    base: Base = "first_of_year",
    interpolate: bool = False,
    label_fmt: Callable[[float, float], str] | None = None,
    colors: Sequence[ColorType]
    | str
    | Mapping[Hashable, Sequence[ColorType] | str]
    | None = None,
    alpha: float = 0.85,
    dodge: float = 0.8,
    gap: float = 0.15,
) -> pd.DataFrame:
    """Return the stacked shares table of the bins of `axis` along `x`.

    The weight of each bin of `edges` as a share, per value of `x` and group, as the
    table of :func:`~binstats.charts.shares_table`, which
    lists its columns; :func:`~binstats.charts.plot_shares` draws it.

    Parameters
    ----------
    h : DataFrame
        Histogram.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    edges : sequence of float
        Bin edges along `axis`, strictly increasing; ``-inf`` and ``inf`` make open
        outer bins.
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
    x_labels : mapping, optional
        Tick labels of the values of `x` that are strings, keyed by the value; also
        their order.
    percent : bool
        If True, the values of `axis` are fractions, shown in percent in the labels
        of the bins.
    pivot : float, optional
        Value at which the stacks split: the bins below it stack downward from zero,
        the others upward. The bin with the pivot strictly inside is the pivot bin.
        If None, all bins stack from the lowest up.
    pivot_side : {'positive', 'negative', 'center'}
        Where the pivot bin goes: first above the axis, first below it, or centred
        on it.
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
        Fraction of the space between values of `x` taken by the bars of all groups
        together.
    gap : float
        Fraction of each group's space left empty, with several groups.

    Examples
    --------
    >>> edges = [-np.inf, 0, 6, np.inf]  # early, on time, late
    >>> table = binstats.prep_shares_plot(h, "delay", edges, pivot=0.0, percent=False)
    >>> fig = binstats.charts.plot_shares(table, kind="bar", percent=False)
    """
    d = _cells(h, axis, x=x, group=group, freq=freq, weight=weight)
    s = _shares(
        d,
        np.asarray(edges, dtype=float),
        normalize=normalize,
        base=base,
        interpolate=interpolate,
    )
    from .charts.shares import shares_table

    return shares_table(
        export(s, ("lo", "hi"), by=["row", "group"], value="share"),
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


# ---------------------------------------------------------------------------
# heatmap
# ---------------------------------------------------------------------------


def prep_heatmap_plot(
    h: IntoFrame,
    axis: str,
    edges: Sequence[float],
    *,
    x: str = "date",
    freq: str | None = None,
    weight: str = "count",
    x_labels: Mapping[Any, str] | None = None,
    normalize: Normalize = "self",
    base: Base = "first_of_year",
    interpolate: bool = False,
    color: ColorType = "#3e5570",  # charts.COLORS['dark_blue']
    vmax: float | None = None,
    levels: int | None = None,
    percent: bool = True,
) -> pd.DataFrame:
    """Return the heatmap table of the density of `axis` along `x`.

    The share per unit of `axis` of each bin of `edges`, per value of `x`, as the table
    of :func:`~binstats.charts.heatmap_table`, which lists its
    columns; :func:`~binstats.charts.plot_heatmap` draws it.

    Parameters
    ----------
    h : DataFrame
        Histogram.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    edges : sequence of float
        Bin edges along `axis`, finite and strictly increasing.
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
    x_labels : mapping, optional
        Tick labels of the values of `x` that are strings, keyed by the value; also
        their order.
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
    percent : bool
        If True, the values of `axis` are fractions, shown in percent in the labels
        of the bins.

    Examples
    --------
    >>> table = binstats.prep_heatmap_plot(h, "delay", np.linspace(-10, 50, 31))
    >>> fig = binstats.charts.plot_heatmap(table, levels=5)
    """
    e = np.asarray(edges, dtype=float)
    if not np.isfinite(e).all() or (np.diff(e) <= 0).any():
        msg = "heatmap edges must be finite and strictly increasing"
        raise ValueError(msg)
    d = _cells(h, axis, x=x, freq=freq, weight=weight)
    s = _shares(d, e, normalize=normalize, base=base, interpolate=interpolate)
    from .charts.heatmap import heatmap_table

    return heatmap_table(
        export(s, ("lo", "hi"), by=["row", "group"], value="share"),
        color=color,
        vmax=vmax,
        levels=levels,
        x_labels=x_labels,
        percent=percent,
    )
