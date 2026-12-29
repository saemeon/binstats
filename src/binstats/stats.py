"""Measures of a distribution along one axis, per group.

Each is computed from the sums stored in the histogram or from its bins.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import narwhals as nw
import numpy as np
import pandas as pd

from . import _dense
from ._axes import keys as _keys_of
from ._native import frame_of, native, output
from .ops import _join, _pandas
from .representations import _bins, _quantiles

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from narwhals.typing import Frame, IntoFrame, IntoFrameT


@output(sort=True)
@native
def total(
    h: IntoFrameT,
    axis: str,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
) -> IntoFrameT:
    """Return the total weight per group.

    Only cells with a bin on `axis` count.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``total``: the sum of `weight`.
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    d, keys, within, _, _ = _bins(frame, axis, by, weight)
    out = d.group_by(within).agg(nw.col("_w").sum().alias("total"))
    return cast("IntoFrameT", out.select(*keys, "total"))


def _count_of(columns: Sequence[str], value: str) -> str:
    """Return the count of ``value``: ``count_<value>`` if stored, else ``count``."""
    return f"count_{value}" if f"count_{value}" in columns else "count"


@output(sort=True)
@native
def average(
    h: IntoFrameT, value: str, *, by: str | Sequence[str] | None = None
) -> IntoFrameT:
    """Return the exact mean of `value` per group, from its stored sum.

    This is the mean of the original values, not of the binned distribution (for that,
    see :func:`mean`). There is no `weight`: the stored sums belong to ``count``. If
    `value` is also an axis, only cells with a bin on it count.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    value : str
        Quantity whose sums are stored, e.g. ``"delay"`` for ``sum_delay``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``average``: the mean of `value`.

    Notes
    -----
    ``average = sum_<value> / n``, where ``n`` is ``count_<value>`` (the rows with a
    value) if the histogram has it, else ``count``. Null where ``n`` is zero.
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    total = f"sum_{value}"
    if total not in frame.collect_schema().names():
        msg = f"the exact mean of {value!r} needs the measure {total!r}"
        raise KeyError(msg)
    keys = _keys_of(frame.collect_schema().names(), by)
    if f"{value}_lo" in frame.collect_schema().names():
        frame = frame.filter(~nw.col(f"{value}_lo").is_null())
    count = _count_of(frame.collect_schema().names(), value)
    sums = [nw.col(count).sum(), nw.col(total).sum()]
    out = frame.group_by(keys).agg(*sums) if keys else frame.select(*sums)
    mean = nw.when(nw.col(count) > 0).then(nw.col(total) / nw.col(count))
    return cast("IntoFrameT", out.select(*keys, mean.alias("average")))


@output(sort=True)
@native
def var(
    h: IntoFrameT,
    value: str,
    *,
    by: str | Sequence[str] | None = None,
    ddof: int = 0,
) -> IntoFrameT:
    """Return the exact variance of `value` per group, from its stored sums.

    Needs the measures ``sum_<value>`` and ``sum_<value>_sq``; the second comes from a
    column ``<value>_sq`` added to the data before binning. There is no `weight`, and
    the cells that count are those of :func:`average`.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    value : str
        Quantity whose sums are stored, e.g. ``"delay"`` for ``sum_delay``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    ddof : int
        Delta degrees of freedom: the sum of squares is divided by ``count - ddof``.
        0 gives the population variance, 1 the sample variance.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``var``: the variance of `value`.

    Notes
    -----
    ``var = (sum_<value>_sq - sum_<value>**2 / n) / (n - ddof)``, with ``n`` as in
    :func:`average`. Null where ``n <= ddof``. The default is the population variance,
    since a histogram usually holds a whole population; Polars and pandas default to
    the sample variance (``ddof=1``).
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    total, squares = f"sum_{value}", f"sum_{value}_sq"
    missing = [m for m in (total, squares) if m not in frame.collect_schema().names()]
    if missing:
        msg = f"the variance of {value!r} needs the measures {missing}"
        raise KeyError(msg)
    keys = _keys_of(frame.collect_schema().names(), by)
    if f"{value}_lo" in frame.collect_schema().names():
        frame = frame.filter(~nw.col(f"{value}_lo").is_null())
    count = _count_of(frame.collect_schema().names(), value)
    sums = [nw.col(count).sum(), nw.col(total).sum(), nw.col(squares).sum()]
    out = frame.group_by(keys).agg(*sums) if keys else frame.select(*sums)
    n, s, q = nw.col(count), nw.col(total), nw.col(squares)
    expr = nw.when(n > ddof).then((q - s * s / n) / (n - ddof))
    return cast("IntoFrameT", out.select(*keys, expr.alias("var")))


@output(sort=True)
@native
def std(
    h: IntoFrameT,
    value: str,
    *,
    by: str | Sequence[str] | None = None,
    ddof: int = 0,
) -> IntoFrameT:
    """Return the exact standard deviation of `value` per group.

    It is the square root of :func:`var`, with the same needs.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    value : str
        Quantity whose sums are stored, e.g. ``"delay"`` for ``sum_delay``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    ddof : int
        Delta degrees of freedom: the sum of squares is divided by ``count - ddof``.
        0 gives the population variance, 1 the sample variance.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``std``: the standard deviation of `value`.
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    variance = var(
        frame, value, by=by, ddof=ddof, sort=False
    )  # Narwhals in, Narwhals out
    keys = _keys_of(frame.collect_schema().names(), by)
    return variance.select(*keys, (nw.col("var") ** 0.5).alias("std"))


def _representative(lo: str, hi: str) -> nw.Expr:
    """Return one value per bin: its mean if known, else its midpoint (null if open)."""
    low, up = nw.col(lo), nw.col(hi)
    midpoint = nw.when(low.is_finite() & up.is_finite()).then((low + up) / 2)
    return nw.when(~nw.col("_mean").is_null()).then(nw.col("_mean")).otherwise(midpoint)


def _fenced(
    d: Frame,
    within: list[str],
    lo: str,
    hi: str,
    k: float,
    quartiles: Frame | None = None,
) -> Frame:
    """Add the bin value ``_rep``, the quartiles and the fence flags."""
    if quartiles is None:
        quartiles = _quantiles(d, within, lo, hi, [0.25, 0.75], ["_q1", "_q3"])
    rep = _representative(lo, hi)
    iqr = nw.col("_q3") - nw.col("_q1")
    fence_lo, fence_hi = nw.col("_q1") - k * iqr, nw.col("_q3") + k * iqr
    low, up = nw.col(lo), nw.col(hi)
    inside = (
        (nw.col("_w") > 0) & (nw.col("_rep") >= fence_lo) & (nw.col("_rep") <= fence_hi)
    )
    # an open bin wholly beyond a fence is outside whatever its values; with an
    # unknown fence it is not (False, not null, on every engine)
    wholly = (~up.is_finite() & (low > fence_hi)) | (~low.is_finite() & (up < fence_lo))
    beyond = nw.when(wholly).then(nw.lit(value=True)).otherwise(nw.lit(value=False))
    unknown = (nw.col("_w") > 0) & nw.col("_rep").is_null() & ~beyond
    return (
        _join(d, quartiles, on=within, how="left")
        .with_columns(rep.alias("_rep"))
        .with_columns(
            nw.when(inside)
            .then(nw.lit(value=True))
            .otherwise(nw.lit(value=False))
            .alias("_inside"),
            nw.when(unknown)
            .then(nw.lit(value=True))
            .otherwise(nw.lit(value=False))
            .alias("_unknown"),
        )
    )


def _whiskers(
    d: Frame,
    within: list[str],
    lo: str,
    hi: str,
    k: float,
    quartiles: Frame | None = None,
) -> Frame:
    """Return the whiskers per group: columns ``within``, ``whislo``, ``whishi``."""
    rep = nw.when(nw.col("_inside")).then(nw.col("_rep"))
    unknown = nw.col("_unknown").cast(nw.Int8)
    out = (
        _fenced(d, within, lo, hi, k, quartiles)
        .with_columns(
            rep.alias("whislo"),
            rep.alias("whishi"),
            # an open bin of unknown position inside a fence: that whisker is unknown
            nw.when(~nw.col(lo).is_finite()).then(unknown).otherwise(0).alias("_ulo"),
            nw.when(~nw.col(hi).is_finite()).then(unknown).otherwise(0).alias("_uhi"),
        )
        .group_by(within)
        .agg(
            nw.col("whislo").min(),
            nw.col("whishi").max(),
            nw.col("_q1").min(),
            nw.col("_q3").min(),
            nw.col("_ulo", "_uhi").max(),
        )
    )
    return out.with_columns(
        nw.when(nw.col("_ulo") > 0)
        .then(nw.lit(None, dtype=nw.Float64))
        .when(nw.col("whislo").is_null())
        .then(nw.col("_q1"))
        .otherwise(nw.col("whislo"))
        .alias("whislo"),
        nw.when(nw.col("_uhi") > 0)
        .then(nw.lit(None, dtype=nw.Float64))
        .when(nw.col("whishi").is_null())
        .then(nw.col("_q3"))
        .otherwise(nw.col("whishi"))
        .alias("whishi"),
    ).select(*within, "whislo", "whishi")


@output(sort=True)
@native
def whiskers(
    h: IntoFrameT,
    axis: str,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    k: float = 1.5,
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the boxplot whiskers of `axis` per group.

    A whisker ends at the most extreme bin with weight that lies inside the fences,
    the limits ``k`` interquartile ranges beyond the quartiles. A bin is placed at its
    mean if known, else at its midpoint.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    k : float
        Distance of the fences beyond the quartiles, in interquartile ranges.
    spread : {'uniform', 'mean_split'}
        How the weight is spread within a bin. If 'uniform', evenly. If 'mean_split',
        split at the bin's mean into two even parts that keep the bin's mean; needs
        ``count`` and ``sum_<axis>``.
    tail : {None, 'edge', 'minmax'}
        How an open outer bin is handled. If 'edge', its weight is put on its finite
        edge. If 'minmax', it is closed at the smallest or largest value
        (``min_<axis>``, ``max_<axis>``). If None, it stays open: an open bin with
        weight and no known mean makes that whisker null, unless it lies wholly
        beyond the fence.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``whislo``: the lower whisker;
        - ``whishi``: the upper whisker.

    Notes
    -----
    The fences are ``Q1 - k * IQR`` and ``Q3 + k * IQR`` (Tukey), with
    ``IQR = Q3 - Q1``. A bin's mean is known from ``count`` and ``sum_<axis>``. Where
    no bin lies inside a fence, the whisker is the quartile.
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    d, keys, within, lo, hi = _bins(frame, axis, by, weight, spread, tail)
    return cast(
        "IntoFrameT", _whiskers(d, within, lo, hi, k).select(*keys, "whislo", "whishi")
    )


def _mean(
    d: Frame,
    within: list[str],
    lo: str,
    hi: str,
    k: float | None,
    quartiles: Frame | None = None,
    *,
    flag: bool = False,
) -> Frame:
    """Return the mean of the bin values per group; ``flag`` adds ``_open``."""
    if k is None:
        rep = _representative(lo, hi)
        frame, w = d.with_columns(rep.alias("_rep")), nw.col("_w")
        unknown = (w > 0) & nw.col("_rep").is_null()
    else:
        frame = _fenced(d, within, lo, hi, k, quartiles)
        w = nw.when(nw.col("_inside")).then(nw.col("_w")).otherwise(0)
        unknown = nw.col("_unknown")
    out = (
        frame.with_columns(
            (w * nw.col("_rep")).alias("_sum"),
            w.alias("_n"),
            nw.when(unknown).then(1).otherwise(0).alias("_open"),
        )
        .group_by(within)
        .agg(nw.col("_sum", "_n").sum(), nw.col("_open").max())
    )
    # weight in an open bin without a representative: the mean is unknown
    known = (nw.col("_n") != 0) & (nw.col("_open") == 0)
    mean = nw.when(known).then(nw.col("_sum") / nw.col("_n"))
    return out.select(*within, mean.alias("mean"), *(["_open"] if flag else []))


@output(sort=True)
@native
def mean(
    h: IntoFrameT,
    axis: str,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    k: float | None = None,
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the mean of the binned distribution of `axis` per group.

    Each bin counts with its weight at its mean if known (from ``count`` and
    ``sum_<axis>``), else at its midpoint. For the exact mean of the original values,
    see :func:`average`.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    k : float, optional
        If given, only bins inside the fences count: the limits ``k`` interquartile
        ranges beyond the quartiles (``k=1.5`` gives the mean of a boxplot). The mean
        is null where no bin lies inside. If None, all bins count.
    spread : {'uniform', 'mean_split'}
        How the weight is spread within a bin. If 'uniform', evenly. If 'mean_split',
        split at the bin's mean into two even parts that keep the bin's mean; needs
        ``count`` and ``sum_<axis>``.
    tail : {None, 'edge', 'minmax'}
        How an open outer bin is handled. If 'edge', its weight is put on its finite
        edge. If 'minmax', it is closed at the smallest or largest value
        (``min_<axis>``, ``max_<axis>``). If None, it stays open: an open bin with
        weight and no known mean makes the mean null. With `k`, an open bin wholly
        beyond a fence is left out.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``mean``: the weighted mean.
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    d, keys, within, lo, hi = _bins(frame, axis, by, weight, spread, tail)
    return cast("IntoFrameT", _mean(d, within, lo, hi, k).select(*keys, "mean"))


@output(sort=True)
@native
def boxplot(
    h: IntoFrameT,
    axis: str,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the boxplot statistics of `axis` per group.

    ``matplotlib.axes.Axes.bxp`` draws the result once its quartile columns have
    matplotlib's names: ``box.rename(columns={"Q1": "q1", "Q2": "med", "Q3": "q3"})``.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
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
        (``min_<axis>``, ``max_<axis>``). If None, it stays open: an open bin with
        weight and no known mean makes a whisker or the mean null, as in
        :func:`whiskers` and :func:`mean`.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``Q1``, ``Q2``, ``Q3``: the quartiles, as :func:`quantile`;
        - ``whislo``, ``whishi``: the whiskers, as :func:`whiskers` with ``k=1.5``;
        - ``mean``: the mean inside the fences, as :func:`mean` with ``k=1.5``; the
          median where no bin lies inside, null where the mean is unknown.

    Notes
    -----
    Tukey's boxplot: the fences lie 1.5 interquartile ranges beyond the quartiles.
    """
    # @native passes h as a Narwhals frame and converts the result back
    source = cast("Frame", h)
    d, keys, within, lo, hi = _bins(source, axis, by, weight, spread, tail)
    # the quartiles once, for the box and the fences
    out = _quantiles(d, within, lo, hi, [0.25, 0.5, 0.75], ["Q1", "Q2", "Q3"])
    quartiles = out.select(
        *within, nw.col("Q1").alias("_q1"), nw.col("Q3").alias("_q3")
    )
    for frame in (
        _whiskers(d, within, lo, hi, 1.5, quartiles),
        _mean(d, within, lo, hi, 1.5, quartiles, flag=True),
    ):
        out = _join(out, frame, on=within, how="left")
    # the median where no bin lies inside the fences; null where the mean is unknown
    out = out.with_columns(
        nw.when(nw.col("_open") > 0)
        .then(nw.lit(None, dtype=nw.Float64))
        .when(nw.col("mean").is_null())
        .then(nw.col("Q2"))
        .otherwise(nw.col("mean"))
        .alias("mean")
    )
    return cast(
        "IntoFrameT", out.select(*keys, "Q1", "Q2", "Q3", "whislo", "whishi", "mean")
    )


@output(sort=True)
def mad(
    h: IntoFrameT,
    axis: str,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the median absolute deviation of `axis` per group.

    It is the distance ``d`` from the median such that half the weight lies within
    ``median +- d``.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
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
        (``min_<axis>``, ``max_<axis>``). If None, it stays open: ``mad`` is null if
        ``d`` reaches into it.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``mad``: the median absolute deviation.

    Notes
    -----
    ``mad = median(|x - median(x)|)``, with the weight spread within each bin as
    `spread` says. For a normal distribution, ``1.4826 * mad`` equals the standard
    deviation. The bins are collected and computed for all groups at once.
    """
    keys, lo, hi, bins = _group_bins(h, axis, by, weight, spread, tail)
    dz = _dense.dense(bins, keys, lo, hi, ["_w"])
    _, out = _dense.median_mad(dz, dz.arrays["_w"])
    return cast("IntoFrameT", dz.groups.assign(mad=out))


def _group_bins(
    h: IntoFrame,
    axis: str,
    by: str | Sequence[str] | None,
    weight: str,
    spread: str,
    tail: str | None,
) -> tuple[list[str], str, str, pd.DataFrame]:
    """Return the bins of each group as pandas, with their representative ``_rep``."""
    d, keys, _, lo, hi = _bins(nw.from_native(h), axis, by, weight, spread, tail)
    bins = _pandas(d.with_columns(_representative(lo, hi).alias("_rep")).to_native())
    return keys, lo, hi, bins


@output(sort=True)
def huber(
    h: IntoFrameT,
    axis: str,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    c: float = 1.345,
    tol: float = 1e-9,
    max_iter: int = 100,
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the Huber estimate of the centre of `axis` per group.

    A robust mean: values far from the centre count less, instead of being dropped.
    Each bin is placed at its mean if known, else at its midpoint, as in :func:`mean`.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    c : float
        Tuning constant, in units of the scale; 1.345 gives 95% efficiency for normal
        data. Smaller values move the estimate towards the median, larger values
        towards the mean.
    tol : float
        The iteration stops when the estimate changes by less than ``tol`` times the
        scale.
    max_iter : int
        Maximum number of iterations.
    spread : {'uniform', 'mean_split'}
        How the weight is spread within a bin. If 'uniform', evenly. If 'mean_split',
        split at the bin's mean into two even parts that keep the bin's mean; needs
        ``count`` and ``sum_<axis>``.
    tail : {None, 'edge', 'minmax'}
        How an open outer bin is handled. If 'edge', its weight is put on its finite
        edge. If 'minmax', it is closed at the smallest or largest value
        (``min_<axis>``, ``max_<axis>``). If None, it stays open: with weight in an
        open bin and no known mean, the result is null.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``huber``: the estimate.

    Notes
    -----
    A Huber M-estimate of location with scale ``1.4826 * mad`` (:func:`mad`):
    residuals beyond ``c`` scales enter linearly instead of quadratically. It is
    computed by iteratively reweighted least squares, starting from the median. Where
    the median or the scale is missing, or the scale is zero, the weighted mean is
    returned. The bins are collected and computed for all groups at once.
    """
    keys, lo, hi, bins = _group_bins(h, axis, by, weight, spread, tail)
    dz = _dense.dense(bins, keys, lo, hi, ["_w", "_rep"])
    est = _huber_rows(dz, dz.arrays["_w"], dz.arrays["_rep"], c, tol, max_iter)
    return cast("IntoFrameT", dz.groups.assign(huber=est))


@_dense.by_rows
def _huber_rows(
    dz: _dense.Dense,
    w: np.ndarray,
    rep: np.ndarray,
    c: float,
    tol: float,
    max_iter: int,
) -> np.ndarray:
    """Return the Huber estimate per group by iteratively reweighted least squares."""
    open_ = ((w > 0) & np.isnan(rep)).any(axis=1)  # weight without a representative
    x = np.nan_to_num(rep)
    mu, mad_ = _dense.median_mad(dz, w)
    scale = 1.4826 * mad_
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (w * x).sum(axis=1) / w.sum(axis=1)
    robust = np.isfinite(mu) & np.isfinite(scale) & (scale > 0)
    est, done = np.where(robust, mu, mean), ~robust
    safe = np.where(robust, scale, 1.0)
    for _ in range(max_iter):
        r = np.abs(x - est[:, None]) / safe[:, None]
        weights = w * np.where(r <= c, 1.0, c / np.maximum(r, 1e-12))
        new = (weights * x).sum(axis=1) / weights.sum(axis=1)
        new = np.where(done, est, new)
        done = done | (np.abs(new - est) < tol * safe)
        est = new
        if done.all():
            break
    return np.where(open_, np.nan, est)


def _curves(
    density: IntoFrame, axis: str
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return a density result's groups, grid and densities (one row per group)."""
    d = _pandas(density)
    keys = [c for c in d.columns if c not in (axis, "density")]
    d = d.sort_values([*keys, axis], ignore_index=True)
    x = np.sort(d[axis].unique()).astype(float)
    if len(d) % len(x) or (keys and (d.groupby(keys).size() != len(x)).any()):
        msg = "every group of the density result needs the same grid"
        raise ValueError(msg)
    y = d["density"].to_numpy(float).reshape(-1, len(x))  # one row per grid point
    groups = d[keys].iloc[:: len(x)].reset_index(drop=True)
    return groups, x, y


def _peak(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the position of each row's maximum and whether the row has a peak (some weight)."""
    has = (np.isfinite(y) & (y > 0)).any(axis=1)
    return np.argmax(np.where(np.isfinite(y), y, -np.inf), axis=1), has


@output(sort=True)
def mode(density: IntoFrameT, axis: str) -> IntoFrameT:
    """Return the mode per group: the point of the highest density.

    Takes the result of :func:`density`, so the mode depends on its grid and smoothing.

    Parameters
    ----------
    density : DataFrame
        Result of :func:`density`, of any engine: the columns ``axis`` and
        ``density``; its other columns define the groups. Every group needs the
        same grid.
    axis : str
        Axis of the density, e.g. ``"delay"``.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `density`. One row per group of `density`:

        - ``mode``: the grid point of the highest density; null where the density is
          null throughout.
    """
    groups, x, y = _curves(density, axis)
    top, has = _peak(y)
    return cast("IntoFrameT", groups.assign(mode=np.where(has, x[top], np.nan)))


@output(sort=True)
def half_width(density: IntoFrameT, axis: str, level: float = 0.5) -> IntoFrameT:
    """Return the distances from the mode to where the density falls to `level`.

    Takes the result of :func:`density`, as :func:`mode` does.

    Parameters
    ----------
    density : DataFrame
        Result of :func:`density`, of any engine: the columns ``axis`` and
        ``density``; its other columns define the groups. Every group needs the
        same grid.
    axis : str
        Axis of the density, e.g. ``"delay"``.
    level : float
        Fraction of the peak density at which the width is measured, in (0, 1).
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `density`. One row per group of `density`:

        - ``mode``: the grid point of the highest density;
        - ``left``: the distance from the mode down to the crossing on the left;
        - ``right``: the distance from the mode up to the crossing on the right.

        A distance is null where the density does not fall that far within the grid.

    Notes
    -----
    Crossings are interpolated linearly between grid points. For a normal
    distribution, ``level=0.5`` gives the half-width at half maximum (1.177 standard
    deviations), ``exp(-0.5)`` one standard deviation and ``exp(-2)`` two.

    Ratios describe the shape: ``(right - left) / (right + left)`` the skewness, and
    the width at ``exp(-2)`` over the width at 0.5 the tails (1.70 for a normal
    distribution).
    """
    if not 0 < level < 1:
        msg = f"level must lie in (0, 1), got {level}"
        raise ValueError(msg)
    groups, x, y = _curves(density, axis)
    top, has = _peak(y)
    rows = np.arange(len(y))
    cut = level * y[rows, top]
    below = y < cut[:, None]  # NaN never counts as below
    pos = np.arange(y.shape[1])[None, :]
    # nearest point below the cut, left of the peak and right of it
    left_i = np.where(below & (pos <= top[:, None]), pos, -1).max(axis=1)
    right_i = np.where(below & (pos >= top[:, None]), pos, y.shape[1]).min(axis=1)

    def crossing(i: np.ndarray, j: np.ndarray, found: np.ndarray) -> np.ndarray:
        i, j = np.clip(i, 0, y.shape[1] - 1), np.clip(j, 0, y.shape[1] - 1)
        yi, yj = y[rows, i], y[rows, j]
        with np.errstate(invalid="ignore", divide="ignore"):
            at = x[j] + (cut - yj) / (yi - yj) * (x[i] - x[j])
        return np.where(found, at, np.nan)

    left = x[top] - crossing(left_i, left_i + 1, left_i >= 0)
    right = crossing(right_i, right_i - 1, right_i < y.shape[1]) - x[top]
    out = groups.assign(
        mode=np.where(has, x[top], np.nan),
        left=np.where(has, left, np.nan),
        right=np.where(has, right, np.nan),
    )
    return cast("IntoFrameT", out)


@output(sort=True)
def gini(
    h: IntoFrameT,
    axis: str,
    *,
    by: str | Sequence[str] | None = None,
    tail: str | None = None,
) -> IntoFrameT:
    """Return lower and upper bounds of the Gini coefficient of `axis` per group.

    For positive values (levels such as distances), weighted by ``count``; needs
    ``sum_<axis>``. There is no `weight`: the stored sums belong to ``count``. The
    histogram does not say how values spread within a bin, so the result is a range.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"distance"``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    tail : {None, 'edge', 'minmax'}
        How an open outer bin is handled. If 'edge', its weight is put on its finite
        edge. If 'minmax', it is closed at the smallest or largest value
        (``min_<axis>``, ``max_<axis>``). If None, it stays open: for
        ``gini_upper``, the limit as its open edge moves away.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``gini_lower``: the Gini if all values of a bin lie at the bin's mean;
        - ``gini_upper``: the Gini if they lie at the bin's two edges, keeping its mean.

    Notes
    -----
    The inequality between bins is exact: the Lorenz curve through the counts and
    sums of the bins. The unknown inequality within a bin adds between zero
    (``gini_lower``) and its maximum (``gini_upper``). For bins that do not overlap,
    the total is ``between + sum(p_k * s_k * G_k)``, with ``p_k`` the count share,
    ``s_k`` the sum share and ``G_k`` the Gini within bin ``k``. The bins are
    collected and computed for all groups at once.
    """
    frame = frame_of(h)
    if f"sum_{axis}" not in frame.collect_schema().names():
        msg = f"the Gini of {axis!r} needs the measures 'count' and 'sum_{axis}'"
        raise KeyError(msg)
    d, keys, _, lo, hi = _bins(frame, axis, by, "count", tail=tail)
    bins = _pandas(d)
    dz = _dense.dense(bins, keys, lo, hi, ["_n", "_sx"])
    lower, upper = _dense.gini_bounds(dz)
    return cast("IntoFrameT", dz.groups.assign(gini_lower=lower, gini_upper=upper))


@output(sort=True)
def per_group(
    h: IntoFrameT,
    axis: str,
    reduce: Callable[[np.ndarray, np.ndarray, np.ndarray], Iterable[float]],
    names: Sequence[str],
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Apply `reduce` to the bins of each group, for a statistic not built in.

    Each group's bins, as :func:`bins` gives them and sorted by their edges, are passed
    to `reduce` as NumPy arrays.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    reduce : callable
        ``reduce(lo, hi, weight)``: takes one group's lower edges, upper edges and
        weights as NumPy arrays and returns one value per name.
    names : sequence of str
        Names of the result columns.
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
        (``min_<axis>``, ``max_<axis>``). If None, it stays open: `reduce` gets its
        infinite edge.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group, with one column per name in
        `names`.

    Examples
    --------
    >>> def share_below(lo, hi, w):
    ...     return [w[hi <= 0].sum() / w.sum()]
    >>> binstats.per_group(h, "delay", share_below, ["below"], by="date")
    """
    d, keys, _, lo, hi = _bins(frame_of(h), axis, by, weight, spread, tail)
    bins = _pandas(d.to_native()).sort_values([*keys, lo, hi], ignore_index=True)
    # one sort, then each group's arrays are views between its boundaries
    if keys:
        gid = bins.groupby(keys, dropna=False, sort=True).ngroup().to_numpy()
        starts = np.r_[0, np.flatnonzero(np.diff(gid)) + 1]
        groups = bins.loc[starts, keys].reset_index(drop=True)
    else:
        starts, groups = np.array([0]), pd.DataFrame(index=[0])
    parts = [np.split(bins[c].to_numpy(float), starts[1:]) for c in (lo, hi, "_w")]
    rows = [list(reduce(*arrays)) for arrays in zip(*parts, strict=True)]
    return cast(
        "IntoFrameT",
        pd.concat([groups, pd.DataFrame(rows, columns=list(names))], axis=1),
    )


@output(sort=True)
def lmoments(
    h: IntoFrameT,
    axis: str,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the L-moments of `axis` per group.

    L-moments describe location, spread, skewness and tails, like ordinary moments,
    but are less sensitive to extreme values.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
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
        (``min_<axis>``, ``max_<axis>``). If None, it stays open: with weight in it,
        the result is null.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``l1``: the mean;
        - ``l2``: the L-scale, half of Gini's mean difference;
        - ``t3``: the L-skewness;
        - ``t4``: the L-kurtosis.

    Notes
    -----
    Computed from the probability-weighted moments of the binned quantile function
    (Hosking 1990). The bins are collected and computed for all groups at once.
    """

    def moments(
        b0: np.ndarray, b1: np.ndarray, b2: np.ndarray, b3: np.ndarray
    ) -> list[np.ndarray]:
        l2 = 2 * b1 - b0
        l3 = 6 * b2 - 6 * b1 + b0
        l4 = 20 * b3 - 30 * b2 + 12 * b1 - b0
        with np.errstate(invalid="ignore", divide="ignore"):
            return [b0, l2, l3 / l2, l4 / l2]

    keys, lo, hi, bins = _group_bins(h, axis, by, weight, spread, tail)
    dz = _dense.dense(bins, keys, lo, hi, ["_w"])
    b = _dense.integrals(dz, dz.arrays["_w"], [0, 1, 2, 3], (0.0, 1.0))
    out = dz.groups.assign(
        **dict(zip(["l1", "l2", "t3", "t4"], moments(*b), strict=True))
    )
    return cast("IntoFrameT", out)


@output(sort=True)
def trimmed_mean(
    h: IntoFrameT,
    axis: str,
    trim: float = 0.1,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the mean of `axis` between the quantiles `trim` and ``1 - trim``.

    The weight below the quantile `trim` and above ``1 - trim`` is cut off; the mean is
    exact for the binned distribution.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    trim : float
        Fraction of the weight cut off at each end, in [0, 0.5).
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
        (``min_<axis>``, ``max_<axis>``). If None, it stays open: it has no effect
        as long as it lies within the trimmed tails.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``trimmed_mean``: the trimmed mean.

    Notes
    -----
    The bins are collected and computed for all groups at once.
    """
    if not 0 <= trim < 0.5:
        msg = "trim must lie in [0, 0.5)"
        raise ValueError(msg)

    keys, lo, hi, bins = _group_bins(h, axis, by, weight, spread, tail)
    dz = _dense.dense(bins, keys, lo, hi, ["_w"])
    (integral,) = _dense.integrals(dz, dz.arrays["_w"], [0], (trim, 1 - trim))
    return cast("IntoFrameT", dz.groups.assign(trimmed_mean=integral / (1 - 2 * trim)))


@output(sort=True)
@native
def theil(
    h: IntoFrameT, value: str, *, by: str | Sequence[str] | None = None
) -> IntoFrameT:
    """Return the Theil index and the mean log deviation of `value` per group.

    Both are exact, computed from stored sums, for positive values (levels such as
    distances). There is no `weight`: the stored sums belong to ``count``. The cells that
    count are those of :func:`average`.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    value : str
        Quantity whose sums are stored, e.g. ``"distance"`` for ``sum_distance``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group:

        - ``theil``: the Theil index, more sensitive to the top of the distribution;
        - ``mld``: the mean log deviation, more sensitive to the bottom.

    Notes
    -----
    Needs the measures ``count``, ``sum_<value>``, ``sum_<value>_xlog`` and
    ``sum_<value>_log``: the last two come from columns ``<value>_xlog``
    (``x log x``) and ``<value>_log`` (``log x``) added to the data before binning.
    With mean ``m``, ``theil = sum(x log x) / sum(x) - log m`` (T, GE(1)) and
    ``mld = log m - sum(log x) / n`` (L, GE(0)). Both split exactly into a part
    within and a part between groups (:func:`decompose_inequality`).
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    sums = _inequality_sums(frame, value, by)
    keys = _keys_of(frame.collect_schema().names(), by)
    n, s, xlog, log = (nw.col(c) for c in ("_n", "_s", "_xlog", "_log"))
    mean = s / n
    t = xlog / s - mean.log()
    mld = mean.log() - log / n
    held = (n != 0) & (s != 0)  # a group without units or value has no index
    return cast(
        "IntoFrameT",
        sums.select(
            *keys,
            nw.when(held).then(t).alias("theil"),
            nw.when(held).then(mld).alias("mld"),
        ),
    )


def _inequality_sums(h: Frame, value: str, by: str | Sequence[str] | None) -> Frame:
    """Sum ``_n``, ``_s``, ``_xlog``, ``_log`` per group over the cells with a value."""
    names = {
        _count_of(h.collect_schema().names(), value): "_n",
        f"sum_{value}": "_s",
        f"sum_{value}_xlog": "_xlog",
        f"sum_{value}_log": "_log",
    }
    missing = [m for m in names if m not in h.collect_schema().names()]
    if missing:
        msg = f"the Theil index and MLD of {value!r} need the measures {missing}"
        raise KeyError(msg)
    keys = _keys_of(h.collect_schema().names(), by)
    if f"{value}_lo" in h.collect_schema().names():
        h = h.filter(~nw.col(f"{value}_lo").is_null())
    sums = [nw.col(m).sum().alias(a) for m, a in names.items()]
    out = h.group_by(keys).agg(*sums) if keys else h.select(*sums)
    return out.with_columns(nw.col(*names.values()).cast(nw.Float64()))
