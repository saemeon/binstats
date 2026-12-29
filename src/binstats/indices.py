"""Indices computed from other statistics.

Quantile shape and ratios, shares, Lorenz bounds, fixed-composition quantiles, curves.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
import numpy as np
import pandas as pd

from . import _dense
from ._axes import axes as axes_of
from ._axes import keys as keys_of
from ._native import _in_library_of, frame_of, output
from .comparison import _pairs, _pooled_levels, _references
from .ops import _pandas, _wide, project, reweight
from .representations import _bins, _cdf, _local, _quantiles, quantile

if TYPE_CHECKING:
    from narwhals.typing import Frame, IntoFrame, IntoFrameT

    from ._axes import AxisRef, Ref

#: Levels :func:`quantile_shape` reads: P2.5, P10, the octiles (with the quartiles and
#: the median), P90, P97.5.
QUANTILE_SHAPE_LEVELS = (
    0.025,
    0.1,
    0.125,
    0.25,
    0.375,
    0.5,
    0.625,
    0.75,
    0.875,
    0.9,
    0.975,
)

#: Population shares :func:`share_ratios` reads from :func:`lorenz`.
SHARE_RATIO_LEVELS = (0.2, 0.4, 0.8, 0.9)


def _by_level(
    result: IntoFrame, levels: Sequence[float], value: str = "value"
) -> tuple[pd.DataFrame, list[str]]:
    """Return a long result per level (``q``) and its keys; check the levels."""
    long = _pandas(result)
    values = [c for c in long.columns if c == value or c.startswith("lorenz_")]
    keys = [c for c in long.columns if c != "q" and c not in values]
    missing = sorted(set(levels) - {float(q) for q in long["q"]})
    if missing:
        msg = f"the result lacks the levels {missing}"
        raise ValueError(msg)
    return long, keys


@output(sort=True)
def quantile_shape(quantiles: IntoFrameT) -> IntoFrameT:
    """Return quantile-based measures of spread, skewness and kurtosis per group.

    Reads the result of :func:`quantile` at (at least) the levels
    :data:`QUANTILE_SHAPE_LEVELS`. Only quantiles from P2.5 to P97.5 are used, so
    the measures do not depend on the open outer bins.

    Parameters
    ----------
    quantiles : DataFrame
        Result of :func:`quantile` with several levels (columns ``q`` and
        ``value``), on any engine; its other columns define the groups.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `quantiles`. One row per group:

        - the group columns of `quantiles`;
        - ``range_90_10``: P90 - P10;
        - ``iqr``: P75 - P25;
        - ``kelley``: (P90 + P10 - 2 P50) / (P90 - P10), a skewness;
        - ``bowley``: the same on the quartiles, (P75 + P25 - 2 P50) / (P75 - P25);
        - ``moors``: ((E7 - E5) + (E3 - E1)) / (E6 - E2), on the octiles E1 to E7, a
          kurtosis;
        - ``crow_siddiqui``: (P97.5 - P2.5) / (P75 - P25), a kurtosis.
    """
    long, keys = _by_level(quantiles, QUANTILE_SHAPE_LEVELS)
    w = _wide(long, keys, "q", "value")

    def p(level: float) -> pd.Series:
        return w[level]

    return w[keys].assign(
        range_90_10=p(0.9) - p(0.1),
        iqr=p(0.75) - p(0.25),
        kelley=(p(0.9) + p(0.1) - 2 * p(0.5)) / (p(0.9) - p(0.1)),
        bowley=(p(0.75) + p(0.25) - 2 * p(0.5)) / (p(0.75) - p(0.25)),
        moors=((p(7 / 8) - p(5 / 8)) + (p(3 / 8) - p(1 / 8))) / (p(6 / 8) - p(2 / 8)),
        crow_siddiqui=(p(0.975) - p(0.025)) / (p(0.75) - p(0.25)),
    )


@output(sort=True)
def quantile_ratios(
    quantiles: IntoFrameT,
    pairs: Sequence[tuple[float, float]] = ((0.9, 0.1), (0.9, 0.5), (0.5, 0.1)),
) -> IntoFrameT:
    """Return ratios of quantiles per group, for positive values (levels).

    Reads the result of :func:`quantile` at the levels of `pairs`.

    Parameters
    ----------
    quantiles : DataFrame
        Result of :func:`quantile` with several levels (columns ``q`` and
        ``value``), on any engine; its other columns define the groups.
    pairs : sequence of (float, float)
        Quantile levels of numerator and denominator, e.g. ``(0.9, 0.1)``.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `quantiles`. One row per group:

        - the group columns of `quantiles`;
        - ``ratio_<a>_<b>``: P_a / P_b per pair, with the levels in percent, e.g.
          ``ratio_90_10``.
    """
    levels = sorted({level for pair in pairs for level in pair})
    long, keys = _by_level(quantiles, levels)
    w = _wide(long, keys, "q", "value")
    ratios = {
        f"ratio_{100 * a:g}_{100 * b:g}".replace(".", "_"): w[a] / w[b]
        for a, b in pairs
    }
    return w[keys].assign(**ratios)


@output(sort=True)
def share_above(
    h: IntoFrameT,
    axis: str,
    at: float | Sequence[float] | IntoFrameT,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the share of the weight at or above each point per group.

    For example, the share of trains more than ten minutes late, or later than last
    year's median.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    at : float, sequence of float, or DataFrame
        Points on `axis`, the same for every group. Or a frame of the same engine
        with the column `axis` (the points) and some of the `by` columns, which
        gives each group its own points (e.g. a median per month).
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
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
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group and point:

        - the `by` columns;
        - the `axis` column: the point;
        - ``share_above``: the share of the weight at or above the point.
    """
    keys = keys_of(frame_of(h).collect_schema().names(), by, axis=axis)
    points: float | Sequence[float] | pd.DataFrame
    if isinstance(at, (int, float, Sequence, np.ndarray)):
        points = cast("float | Sequence[float]", at)
    else:
        points = _pandas(at)  # per-group points
    out = _below(_eager_bins(h, axis, by, weight, spread, tail), axis, points)
    out["share_above"] = 1 - out["cdf"] / out["total"]
    return out[[*keys, axis, "share_above"]]


@output(sort=True)
def share_between(
    h: IntoFrameT,
    axis: str,
    lower: float = -np.inf,
    upper: float = np.inf,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the share of the weight in ``[lower, upper)`` per group.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    lower : float
        Lower end of the interval, included; ``-inf`` for an open end. Exact at a bin
        edge, otherwise interpolated within the bin.
    upper : float
        Upper end of the interval, not included; ``inf`` for an open end (not both).
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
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
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - the `by` columns;
        - ``share_between``: the share of the weight in the interval.
    """
    if lower >= upper:
        msg = f"lower must lie below upper, got {lower} and {upper}"
        raise ValueError(msg)
    if not (np.isfinite(lower) or np.isfinite(upper)):
        msg = "share_between needs a finite lower or upper end"
        raise ValueError(msg)
    keys = keys_of(frame_of(h).collect_schema().names(), by, axis=axis)
    points = [x for x in (lower, upper) if np.isfinite(x)]
    below = _below(_eager_bins(h, axis, by, weight, spread, tail), axis, points)
    out = _wide(below, [*keys, "total"], axis, "cdf")  # the total is one per group
    below_upper = out[upper] if np.isfinite(upper) else out["total"]
    below_lower = out[lower] if np.isfinite(lower) else 0.0
    out["share_between"] = (below_upper - below_lower) / out["total"]
    return out[[*keys, "share_between"]]


def _eager_bins(
    h: IntoFrame,
    axis: str,
    by: str | Sequence[str] | None,
    weight: str,
    spread: str,
    tail: str | None,
) -> tuple[Frame, list[str], list[str], str, str]:
    """Return the bins of ``h`` (as :func:`_bins`), collected once."""
    d, keys, within, lo, hi = _bins(nw.from_native(h), axis, by, weight, spread, tail)
    return _local(d), keys, within, lo, hi


def _below(
    bins: tuple, axis: str, at: float | Sequence[float] | pd.DataFrame
) -> pd.DataFrame:
    """Return the weight below ``at`` and the total per group of ``bins``, as pandas."""
    d, keys, within, lo, hi = bins
    points: Any = at
    if isinstance(at, pd.DataFrame):
        points = nw.from_native(_in_library_of(at, d.to_native()))
    below = _pandas(_cdf(d, keys, within, lo, hi, points, axis).to_native())
    tot = d.group_by(within).agg(nw.col("_w").sum().alias("total"))
    tot = _pandas(tot.to_native())
    if not keys:
        return below.assign(total=tot["total"].iloc[0])
    return below.merge(tot[[*keys, "total"]], on=keys)


def _median(bins: tuple, tail: str | None) -> pd.DataFrame:
    """Return the median per group of ``bins`` (``keys``, ``median``), as pandas."""
    d, keys, within, lo, hi = bins
    pick = tail if tail == "edge" else None  # minmax has closed the bins already
    out = _pandas(_quantiles(d, within, lo, hi, [0.5], ["median"], pick).to_native())
    return out[[*keys, "median"]]


@output(sort=True)
def lorenz(
    h: IntoFrameT,
    axis: str,
    q: float | Sequence[float],
    *,
    by: str | Sequence[str] | None = None,
    tail: str | None = None,
) -> IntoFrameT:
    """Return lower and upper bounds of the Lorenz curve at population shares ``q``.

    The Lorenz curve at ``q`` is the share of the total of `axis` held by the bottom
    fraction ``q`` of the units. Binned data do not fix it, so two bounds are given.
    Meant for positive values (levels); needs ``count`` and ``sum_<axis>``. There is
    no `weight`: the curve uses the stored sums of the values, which belong to
    ``count``.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"value"``.
    q : float or sequence of float
        Population shares, in [0, 1].
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    tail : {None, 'edge', 'minmax'}
        How an open outer bin is handled. If 'edge', its weight is put on its finite
        edge. If 'minmax', it is closed at the smallest or largest value
        (``min_<axis>``, ``max_<axis>``). If None, it stays open.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group and level:

        - the `by` columns;
        - ``q``: the population share;
        - ``lorenz_lower``: the lower bound, with the values of each bin at its two
          edges (the most inequality the bins allow);
        - ``lorenz_upper``: the upper bound, with the values of each bin at its mean
          (the least inequality).

    Notes
    -----
    The bounds correspond to ``gini_upper`` and ``gini_lower`` of :func:`gini`.
    """
    if f"sum_{axis}" not in frame_of(h).collect_schema().names():
        msg = f"the Lorenz curve of {axis!r} needs the measure 'sum_{axis}'"
        raise KeyError(msg)
    levels = np.atleast_1d(np.asarray(q, dtype=float))
    if not ((levels >= 0) & (levels <= 1)).all():
        msg = f"q must lie in [0, 1], got {q}"
        raise ValueError(msg)
    d, keys, _, lo, hi = _bins(frame_of(h), axis, by, "count", tail=tail)
    bins = _pandas(d.to_native())
    dz = _dense.dense(bins, keys, lo, hi, ["_n", "_sx"])
    lower, upper = _dense.lorenz(dz, levels)
    out = dz.groups.loc[np.repeat(np.arange(len(dz.groups)), len(levels)), keys]
    return out.reset_index(drop=True).assign(
        q=np.tile(levels, len(dz.groups)),
        lorenz_lower=lower.ravel(),
        lorenz_upper=upper.ravel(),
    )


@output(sort=True)
def share_ratios(curve: IntoFrameT) -> IntoFrameT:
    """Return bounds of the ratios of top to bottom shares of the total.

    Reads the result of :func:`lorenz` at (at least) the levels
    :data:`SHARE_RATIO_LEVELS`. S80/S20 is the share of the top fifth over that of
    the bottom fifth; the Palma ratio is the share of the top tenth over that of the
    bottom 40%. The lower bounds come from the upper Lorenz curve, and the reverse.

    Parameters
    ----------
    curve : DataFrame
        Result of :func:`lorenz` (columns ``q``, ``lorenz_lower``,
        ``lorenz_upper``), on any engine; its other columns define the groups.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `curve`. One row per group:

        - the group columns of `curve`;
        - ``s80_s20_lower``, ``s80_s20_upper``: bounds of S80/S20;
        - ``palma_lower``, ``palma_upper``: bounds of the Palma ratio.
    """
    long, keys = _by_level(curve, SHARE_RATIO_LEVELS)
    out = None
    for bound, curve_bound in (("lower", "upper"), ("upper", "lower")):
        wide = _wide(long, keys, "q", f"lorenz_{curve_bound}")
        part = wide[keys].assign(
            **{
                f"s80_s20_{bound}": (1 - wide[0.8]) / wide[0.2],
                f"palma_{bound}": (1 - wide[0.9]) / wide[0.4],
            }
        )
        out = (
            part
            if out is None
            else (out.merge(part, on=keys) if keys else pd.concat([out, part], axis=1))
        )
    columns = [*keys, "s80_s20_lower", "s80_s20_upper", "palma_lower", "palma_upper"]
    out = out[columns]
    out.columns.name = None
    return out


@output(sort=True)
def fixed_composition_quantile(
    h: IntoFrameT,
    axis: str,
    q: float | Sequence[float] = 0.5,
    *,
    group: str,
    ref: AxisRef,
    along: str,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the quantile of `axis` with the mix of `group` held fixed.

    Each group is rescaled so that its share of the weight equals its share at the
    reference level (:func:`reweight`); then the quantile is taken per level of
    `along` and group of `by` (:func:`quantile`).

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    q : float or sequence of float
        Quantile level or levels, in (0, 1]. Several levels add the column ``q``.
    group : str
        Axis whose mix is held fixed, e.g. ``"distance"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, or ``"pooled"`` (the shares of
        the weight added up over all levels).
    along : str
        Axis whose levels `ref` refers to, e.g. ``"date"``.
    by : str or sequence of str, optional
        Axes or columns that define further groups besides `along`; the other axes
        are added up. If None, there are no further groups.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    spread : {'uniform', 'mean_split'}
        How the weight is spread within a bin. If 'uniform', evenly. If 'mean_split',
        split at the bin's mean into two even parts that keep the bin's mean; needs
        ``count`` and ``sum_<axis>``.
    tail : {None, 'edge', 'minmax', 'pareto'}
        How an open outer bin is handled. If 'edge', the quantile is capped at the
        group's outermost finite bin edge. If 'minmax', the bin is closed at the
        smallest or largest value (``min_<axis>``, ``max_<axis>``). If 'pareto', an
        open upper bin with a positive lower edge and a known mean gets a Pareto
        tail (for positive levels, not for changes). If None, a quantile in an
        open bin is null.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per level and group:

        - the `along` and `by` columns;
        - ``q``: the quantile level, with several levels;
        - ``value``: the quantile.

    Examples
    --------
    >>> year = pd.DateOffset(months=12)
    >>> binstats.fixed_composition_quantile(
    ...     h, "delay", group="distance", ref=year, along="date"
    ... )
    """
    extra = [] if by is None else [by] if isinstance(by, str) else list(by)
    fixed = reweight(h, group=group, ref=ref, along=along, weight=weight)
    return quantile(
        fixed, axis, q, by=[along, *extra], weight=weight, spread=spread, tail=tail
    )


@output(sort=True)
def quantile_curves(
    h: IntoFrameT,
    axis: str,
    q: Sequence[float] = (
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
    ),
    *,
    along: str | Sequence[str],
    ref: Ref,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return quantile-difference and growth incidence curves along an axis.

    For each quantile level, the quantile at a level of `along` is compared with the
    quantile at its reference.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"value"``.
    q : sequence of float
        Quantile levels, in (0, 1].
    along : str or sequence of str
        Axis or axes whose levels are compared, e.g. ``"date"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, ``"pooled"`` (all levels) or
        ``"others"`` (all other levels). With several axes in `along`, a dict from
        each axis to its reference.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"group"``; the other axes are
        added up. If None, all cells form one group.
        Each group is compared on its own.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    spread : {'uniform', 'mean_split'}
        How the weight is spread within a bin. If 'uniform', evenly. If 'mean_split',
        split at the bin's mean into two even parts that keep the bin's mean; needs
        ``count`` and ``sum_<axis>``.
    tail : {None, 'edge', 'minmax', 'pareto'}
        How an open outer bin is handled. If 'edge', the quantile is capped at the
        group's outermost finite bin edge. If 'minmax', the bin is closed at the
        smallest or largest value (``min_<axis>``, ``max_<axis>``). If 'pareto', an
        open upper bin with a positive lower edge and a known mean gets a Pareto
        tail (for positive levels, not for changes). If None, a quantile in an
        open bin is null.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per level, group of `by` and quantile
        level:

        - the `along` columns and ``<along>_ref``: the level and its reference;
        - the `by` columns;
        - ``q``: the quantile level;
        - ``value``, ``value_ref``: the quantile at the level and at the reference;
        - ``difference``: ``value - value_ref``, the quantile-difference curve;
        - ``growth``: ``value / value_ref - 1``, the growth incidence curve (for
          levels).
    """
    along_axes = [along] if isinstance(along, str) else list(along)
    refs = _references(along_axes, ref)
    columns = frame_of(h).collect_schema().names()
    by_keys = keys_of(columns, by)
    owners = {c: a for a, cols in axes_of(columns).items() for c in cols}
    kept = [*along_axes, *(owners.get(k, k) for k in by_keys), axis]
    p = _pandas(project(h, *dict.fromkeys(kept)))
    p, refs, decode = _pooled_levels(p, along_axes, refs)
    level = [*along_axes, *by_keys]
    v = _pandas(
        quantile(p, axis, list(q), by=level, weight=weight, spread=spread, tail=tail)
    )
    targets = [f"{a}_ref" for a in along_axes]
    w = _pairs(p, along_axes, refs).merge(v, on=along_axes)
    as_ref = {"value": "value_ref", **dict(zip(along_axes, targets, strict=True))}
    w = w.merge(v.rename(columns=as_ref), on=[*targets, *by_keys, "q"])
    w["difference"] = w["value"] - w["value_ref"]
    w["growth"] = w["value"] / w["value_ref"] - 1
    columns = [*along_axes, *targets, *by_keys, "q", "value", "value_ref"]
    out = decode(
        w[[*columns, "difference", "growth"]].sort_values(
            [*along_axes, *by_keys, "q"], ignore_index=True
        )
    )
    return out
