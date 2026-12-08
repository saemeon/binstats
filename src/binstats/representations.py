"""Representations of a distribution along one axis: bins, cdf, quantile, mass, density.

The only code that spreads the weight within a bin and closes open bins.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
import numpy as np
import numpy.typing as npt
import pandas as pd

from . import _dense
from ._axes import edges as valid_edges
from ._axes import interval, measure_kind, snap, validated
from ._axes import keys as _keys_of
from ._native import native, output
from .ops import _collect, _pandas

if TYPE_CHECKING:
    from narwhals.typing import Frame, IntoFrame, IntoFrameT

#: Bands from which pandas and Polars compute band weights on arrays, not expressions.
_DENSE_FROM_BANDS = 20

#: Grids shorter than this are not smoothed.
_MIN_SMOOTH_LEN = 3


def _bins(
    h: Frame,
    axis: str,
    by: str | Sequence[str] | None,
    weight: str,
    spread: str = "uniform",
    tail: str | None = None,
) -> tuple[Frame, list[str], list[str], str, str]:
    """Sum ``weight`` into ``_w`` per group and bin of ``axis``, and its mean ``_mean``.

    Closes or collapses open bins as ``tail`` says, splits bins at their means for
    ``spread="mean_split"`` and drops rows without edges on ``axis``. Return the frame,
    the ``by`` columns, the grouping columns (``_all`` without ``by``) and the edge
    columns.
    """
    if tail not in (None, "edge", "minmax"):
        msg = f"tail must be None, 'edge' or 'minmax', got {tail!r}"
        raise ValueError(msg)
    if (measure_kind(weight) or ("",))[0] != "sum":
        msg = f"weight must be a summed measure (count, sum_<x>, share), got {weight!r}"
        raise ValueError(msg)
    lo, hi = interval(validated(h).collect_schema().names(), axis)
    keys = _keys_of(h.collect_schema().names(), by, axis=axis)
    within = keys or ["_all"]
    total, smallest, largest = f"sum_{axis}", f"min_{axis}", f"max_{axis}"
    sums = [nw.col(weight).sum().alias("_w")]
    has_mean = (
        "count" in h.collect_schema().names() and total in h.collect_schema().names()
    )
    if has_mean:
        sums += [nw.col("count").sum().alias("_n"), nw.col(total).sum().alias("_sx")]
    closing = (
        [c for c in (smallest, largest) if c in h.collect_schema().names()]
        if tail == "minmax"
        else []
    )
    if tail == "minmax" and not closing:
        msg = f"tail='minmax' needs the measure {smallest!r} or {largest!r}"
        raise KeyError(msg)
    if smallest in closing:
        sums.append(nw.col(smallest).min().alias("_min"))
    if largest in closing:
        sums.append(nw.col(largest).max().alias("_max"))
    d = (
        h.filter(~nw.col(lo).is_null() & ~nw.col(hi).is_null())
        .with_columns(nw.lit(0).alias("_all"))
        .group_by([*within, lo, hi])
        .agg(*sums)
    )
    low, up = nw.col(lo), nw.col(hi)
    if smallest in closing:  # close an open lower bin at the smallest value
        close = ~low.is_finite() & ~nw.col("_min").is_null() & (nw.col("_min") < up)
        d = d.with_columns(nw.when(close).then(nw.col("_min")).otherwise(low).alias(lo))
    if largest in closing:  # and an open upper bin at the largest
        close = ~up.is_finite() & ~nw.col("_max").is_null() & (nw.col("_max") > low)
        d = d.with_columns(nw.when(close).then(nw.col("_max")).otherwise(up).alias(hi))
    if tail == "edge":  # all weight of an open bin on its finite edge
        d = d.with_columns(
            nw.when(~low.is_finite()).then(up).otherwise(low).alias(lo),
            nw.when(~up.is_finite()).then(low).otherwise(up).alias(hi),
        )
    mean = nw.when(nw.col("_n") > 0).then(nw.col("_sx") / nw.col("_n"))
    d = d.with_columns(
        (mean if has_mean else nw.lit(None, nw.Float64())).alias("_mean")
    )
    if spread == "mean_split":
        if not has_mean:
            msg = f"spread='mean_split' needs the measures 'count' and {total!r}"
            raise KeyError(msg)
        d = _split_at_means(d, lo, hi)
    elif spread != "uniform":
        msg = "spread must be 'uniform' or 'mean_split'"
        raise ValueError(msg)
    return d, keys, within, lo, hi


@output(sort=True)
@native
def bins(
    h: IntoFrameT,
    axis: str,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the bins of `axis` per group, with their weight and mean.

    This is the table every statistic in this module starts from; a new statistic
    built on it sees the bins the same way. Rows without a bin on `axis` are left out.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"growth"``.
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
        How an open outer bin is handled. If 'edge', its weight is put on its
        finite edge. If 'minmax', it is closed at the smallest or largest value
        (needs ``min_<axis>`` or ``max_<axis>``). If None, it stays open.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group and bin:

        - the `by` columns;
        - ``<axis>_lo``, ``<axis>_hi``: the bin edges, after `tail` and `spread`;
        - ``weight``: the sum of `weight` in the bin;
        - ``mean``: the bin's mean, ``sum_<axis>`` / ``count``; null if the histogram
          has no ``count`` and ``sum_<axis>``.

    Notes
    -----
    With ``spread='mean_split'``, a finite bin whose mean (``sum_<axis>`` /
    ``count``) lies strictly inside it is split at the mean into two parts, each
    spread evenly: ``[lo, m)`` gets ``w (hi - m) / (hi - lo)`` and ``[m, hi)`` the
    rest. The two parts keep the bin's weight and mean (Blanchet, Fournier &
    Piketty).
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    d, keys, _, lo, hi = _bins(frame, axis, by, weight, spread, tail)
    out = d.select(
        *keys, lo, hi, nw.col("_w").alias("weight"), nw.col("_mean").alias("mean")
    )
    return cast("IntoFrameT", out)


def _local(frame: Frame) -> Frame:
    """Return a small Narwhals ``frame`` collected: Polars eagerly, others as pandas.

    For tables of histogram size that several steps read: on a lazy engine each step
    would otherwise recompute them (on Spark a job each).
    """
    if not isinstance(frame, nw.LazyFrame):
        return frame
    if frame.implementation.is_polars():
        return frame.collect()
    return nw.from_native(_pandas(frame.to_native()))


def _split_at_means(d: Frame, lo: str, hi: str) -> Frame:
    """Split each finite bin whose mean lies strictly inside into two uniform parts.

    ``[lo, m)`` receives ``w (hi - m) / (hi - lo)`` and ``[m, hi)`` the remainder,
    so that together they preserve the weight and mean of the bin.
    """
    low, up, m, w = nw.col(lo), nw.col(hi), nw.col("_mean"), nw.col("_w")
    inside = low.is_finite() & up.is_finite() & (m > low) & (m < up)
    inside = inside.fill_null(value=False)
    width = up - low
    left = d.filter(inside).with_columns(
        (w * (up - m) / width).alias("_w"), m.alias(hi), ((low + m) / 2).alias("_mean")
    )
    right = d.filter(inside).with_columns(
        (w * (m - low) / width).alias("_w"), m.alias(lo), ((m + up) / 2).alias("_mean")
    )
    columns = d.collect_schema().names()
    # the split parts have fractional weight: one dtype for the stack
    parts = [d.filter(~inside), left.select(*columns), right.select(*columns)]
    # all parts come from `d`: all eager or all lazy
    stack: Any = [f.with_columns(nw.col("_w").cast(nw.Float64)) for f in parts]
    return nw.concat(stack)


def _quantiles(
    d: Frame,
    within: list[str],
    lo: str,
    hi: str,
    levels: Sequence[float] | np.ndarray,
    names: Sequence[str],
    tail: str | None = None,
) -> Frame:
    """Return the quantiles at ``levels`` per group of ``within``, in columns ``names``.

    One pass over the bins for all levels; a group without weight gives nulls. ``tail``
    is None, ``"pareto"`` or ``"edge"`` (see :func:`quantile`).
    """
    if tail not in (None, "pareto", "edge"):
        msg = "tail must be None, 'pareto' or 'edge'"
        raise ValueError(msg)
    # Plainly, per group: walk the bins in order with the running weight; the quantile
    # q lies in the bin where before < q * total <= cum, interpolated:
    #     lo + (q * total - before) / w * (hi - lo)
    # As window expressions on any engine: cum, before and total on every row, every
    # row computes its value, only the bin holding the target keeps it (the others
    # null), and a max per group picks it.
    w, low, up = nw.col("_w"), nw.col(lo), nw.col(hi)
    # by hi too: a bin collapsed onto its edge comes before the bin above it
    order = [lo, hi]
    curve = d.with_columns(w.cum_sum().over(*within, order_by=order).alias("_cum"))
    # the previous bin's cumulative weight, not cum - w: the intervals then tile
    # exactly, so every target falls into one bin; the total is the last cum
    curve = curve.with_columns(
        nw.col("_cum")
        .shift(1)
        .over(*within, order_by=order)
        .fill_null(0)
        .alias("_before"),
        nw.col("_cum").max().over(*within).alias("_total"),
    )
    before, finite = nw.col("_before"), low.is_finite() & up.is_finite()
    values = []
    for q, name in zip(levels, names, strict=True):
        target = nw.col("_total") * float(q)
        value = nw.when(finite).then(low + (target - before) / w * (up - low))
        if tail == "pareto":
            m = nw.col("_mean")
            pareto = ~up.is_finite() & (low > 0) & (m > low)
            alpha = m / (m - low)
            above = 1 - (target - before) / w  # share of the bin above the quantile
            value = nw.when(pareto).then(low * above ** (-1 / alpha)).otherwise(value)
        elif tail == "edge":  # capped at the open bin's own finite edge
            value = (
                nw.when(~low.is_finite())
                .then(up)
                .when(~up.is_finite())
                .then(low)
                .otherwise(value)
            )
        picked = (w > 0) & (before < target) & (nw.col("_cum") >= target)
        values.append(nw.when(picked).then(value).alias(name))
    # one picked row per group and level: the max of the masked column is its value
    return curve.with_columns(*values).group_by(within).agg(nw.col(*names).max())


def _unpivot(wide: Frame, on: list[str], index: list[str], value: str) -> Frame:
    """Return ``wide`` in long form: ``index``, ``_name`` (one of ``on``), value."""
    return wide.unpivot(on=on, index=index, variable_name="_name", value_name=value)


def _check_levels(q: float | Sequence[float]) -> np.ndarray:
    """Return the quantile levels as an array; raise unless they lie in (0, 1]."""
    levels = np.atleast_1d(np.asarray(q, dtype=float))
    if ((levels <= 0) | (levels > 1)).any():
        msg = "quantile levels must lie in (0, 1]"
        raise ValueError(msg)
    return levels


@output(sort=True)
@native
def quantile(
    h: IntoFrameT,
    axis: str,
    q: float | Sequence[float] = 0.5,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    name: str = "value",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the q-th quantile of `axis` per group.

    The quantile is interpolated linearly within its bin. A quantile that falls into
    an open bin is null, unless `tail` says how to handle it. A group without weight
    gives null.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"growth"``.
    q : float or sequence of float
        Quantile level or levels, in (0, 1]. A sequence adds the column ``q``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    name : str
        Name of the result column.
    spread : {'uniform', 'mean_split'}
        How the weight is spread within a bin. If 'uniform', evenly. If 'mean_split',
        split at the bin's mean into two even parts that keep the bin's mean; needs
        ``count`` and ``sum_<axis>``.
    tail : {None, 'edge', 'minmax', 'pareto'}
        How an open outer bin is handled. If 'edge', the quantile is capped at the
        group's outermost finite bin edge. If 'minmax', the bin is closed at the
        smallest or largest value (needs ``min_<axis>`` or ``max_<axis>``). If
        'pareto', an open upper bin with a positive lower edge and a known mean is
        given a Pareto tail (for positive variables such as amounts, not for growth
        rates); a quantile in any other open bin stays null. If None, the quantile
        is null.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group (and level):

        - the `by` columns;
        - ``q``: the quantile level, only if `q` is a sequence;
        - `name`: the quantile.

    Notes
    -----
    Let ``W`` be the group's total weight. The quantile at level ``q`` lies in the bin
    ``[lo, hi)`` where the cumulative weight first reaches ``q W``. With ``C`` the
    weight of all bins below it and ``w`` the bin's own weight, the quantile is
    ``lo + (q W - C) / w * (hi - lo)``.

    With ``tail='pareto'``, the open upper bin ``[l, inf)`` with mean ``m > l`` follows
    a Pareto distribution with ``alpha = m / (m - l)``. With ``s = 1 - (q W - C) / w``,
    the share of the bin above the quantile, the quantile is ``l * s ** (-1 / alpha)``.

    With ``spread='mean_split'``, a finite bin whose mean (``sum_<axis>`` /
    ``count``) lies strictly inside it is split at the mean into two parts, each
    spread evenly: ``[lo, m)`` gets ``w (hi - m) / (hi - lo)`` and ``[m, hi)`` the
    rest. The two parts keep the bin's weight and mean (Blanchet, Fournier &
    Piketty).

    Examples
    --------
    >>> binstats.quantile(h, "growth", by="date")
    >>> binstats.quantile(h, "growth", [0.1, 0.5, 0.9], by="date")
    >>> binstats.quantile(h, "amount", 0.9, by="date", tail="pareto")
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    levels = _check_levels(q)
    # minmax closes the bins; edge and pareto act where the quantile is picked
    closing = "minmax" if tail == "minmax" else None
    picking = tail if tail in ("edge", "pareto") else None
    if tail not in (None, "edge", "minmax", "pareto"):
        msg = f"tail must be None, 'edge', 'minmax' or 'pareto', got {tail!r}"
        raise ValueError(msg)
    d, keys, within, lo, hi = _bins(frame, axis, by, weight, spread, closing)
    if np.ndim(q) == 0:
        out = _quantiles(d, within, lo, hi, levels, [name], picking)
        return cast("IntoFrameT", out.select(*keys, name))
    names = [f"_q{i}" for i in range(len(levels))]
    wide = _quantiles(d, within, lo, hi, levels, names, picking)
    long = _unpivot(wide, names, within, name)
    level = nw.col("_name").replace_strict(
        names,
        [float(v) for v in levels],
        default=float("nan"),  # never used: every row has a level
        return_dtype=nw.Float64(),
    )
    return cast("IntoFrameT", long.select(*keys, level.alias("q"), name))


@output(sort=True)
@native
def cdf(
    h: IntoFrameT,
    axis: str,
    at: float | Sequence[float] | IntoFrameT,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    name: str = "cdf",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the weight below each point of `at`, per group.

    The weight is not divided by the group's total: divide by :func:`total` to get a
    distribution function between 0 and 1.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"growth"``.
    at : float, sequence of float, or DataFrame
        Points along `axis`, the same for every group. Or a frame of the same
        engine with the column `axis` (the points) and some of the `by` columns, to
        give each group its own points (e.g. the median of each month).
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    spread : {'uniform', 'mean_split'}
        How the weight is spread within a bin. If 'uniform', evenly. If 'mean_split',
        split at the bin's mean into two even parts that keep the bin's mean; needs
        ``count`` and ``sum_<axis>``.
    name : str
        Name of the result column.
    tail : {None, 'edge', 'minmax'}
        How an open outer bin is handled. If 'edge', its weight is put on its
        finite edge. If 'minmax', it is closed at the smallest or largest value
        (needs ``min_<axis>`` or ``max_<axis>``). If None, it stays open.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group and point:

        - the `by` columns;
        - `axis`: the point;
        - `name`: the weight below the point.

    Notes
    -----
    A bin that lies wholly below a point counts in full. A bin that contains the point
    counts with the share of its width below the point (the weight is spread as
    `spread` says). The result is null where the point lies inside an open bin with
    weight, and where the point is missing.

    Examples
    --------
    >>> binstats.cdf(h, "growth", 0.0, by="date")
    >>> med = binstats.quantile(h, "growth", by="date", name="growth")
    >>> binstats.cdf(h, "growth", med, by=["date", "amount"])
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    d, keys, within, lo, hi = _bins(frame, axis, by, weight, spread, tail)
    # per-group points arrive as a Narwhals frame too
    points = cast("float | Sequence[float] | Frame", at)
    return cast("IntoFrameT", _cdf(d, keys, within, lo, hi, points, axis, name))


def _cdf(
    d: Frame,
    keys: list[str],
    within: list[str],
    lo: str,
    hi: str,
    at: float | Sequence[float] | Frame,
    axis: str,
    name: str = "cdf",
) -> Frame:
    """Return the weight below the points ``at`` per group of a bins table ``d``."""
    if isinstance(at, (nw.DataFrame, nw.LazyFrame)):
        on = [c for c in at.columns if c != axis]
        # the keys in the histogram's types: points from pandas carry dates as
        # datetimes, which a Polars date key does not join
        schema = d.collect_schema()
        points = at.select(
            *(
                nw.col(c).cast(schema[c]) if schema[c].is_temporal() else nw.col(c)
                for c in on
            ),
            nw.col(axis).alias("_at"),
        )
        # the points are in the library of `d`: both eager or both lazy
        bins: Any = d
        d = (
            bins.join(points, on=on, how="inner")
            if on
            else bins.join(points, how="cross")
        )
    else:
        values = np.atleast_1d(np.asarray(at, dtype=float))
        # every part comes from `d`: all eager or all lazy
        stack: Any = [d.with_columns(nw.lit(float(t)).alias("_at")) for t in values]
        d = nw.concat(stack)
    low, up, t = nw.col(lo), nw.col(hi), nw.col("_at")
    w = nw.col("_w").cast(nw.Float64())
    finite = low.is_finite() & up.is_finite()
    across = (low < t) & (up > t)
    # a bin collapsed onto a point is below t only if the point is
    below = nw.when(low == up).then(low < t).otherwise(up <= t)
    part = (
        nw.when(below)
        .then(w)
        .otherwise(
            nw.when(across & finite).then(w * (t - low) / (up - low)).otherwise(0.0)
        )
    )
    # unknown inside an open bin with weight, and at a missing point
    unknown = (
        nw.when(t.is_null() | t.is_nan())
        .then(1)
        .when(across & ~finite & (w != 0))
        .then(1)
        .otherwise(0)
    )
    out = (
        d.with_columns(part.alias("_c"), unknown.alias("_u"))
        .group_by([*within, "_at"])
        .agg(nw.col("_c", "_u").sum())
        .select(
            *keys,
            nw.col("_at").alias(axis),
            nw.when(nw.col("_u") == 0).then(nw.col("_c")).alias(name),
        )
    )
    return out


def _band_sums(
    d: Frame, within: list[str], lo: str, hi: str, bands: Sequence[float] | np.ndarray
) -> Frame:
    """Return the weight in each band of ``bands`` per group: ``within``, ``_m0``, ...

    A bin that crosses a band edge adds the share of its width inside the band; the
    result is null where that bin is open and has weight.
    """
    low, up, w = nw.col(lo), nw.col(hi), nw.col("_w").cast(nw.Float64())
    finite = low.is_finite() & up.is_finite()
    point = low == up
    # per-row columns first, then plain sums (fast on every engine)
    parts = []
    for i, (a, b) in enumerate(itertools.pairwise(bands)):
        # a bin collapsed onto a point (tail="edge") belongs to the band holding it
        inside = (
            nw.when(point)
            .then((low >= a) & (low < b))
            .otherwise((low >= a) & (up <= b))
        )
        outside = (
            nw.when(point)
            .then((low < a) | (low >= b))
            .otherwise((up <= a) | (low >= b))
        )
        # (min(hi, b) - max(lo, a)) / width; min_horizontal does not broadcast a
        # literal on pandas
        top = nw.when(up < b).then(up).otherwise(nw.lit(b))
        bottom = nw.when(low > a).then(low).otherwise(nw.lit(a))
        share = (top - bottom) / (up - low)
        part = (
            nw.when(inside)
            .then(w)
            .otherwise(nw.when(outside | ~finite).then(0.0).otherwise(w * share))
        )
        unknown = nw.when(~inside & ~outside & ~finite & (w != 0)).then(1).otherwise(0)
        parts += [part.alias(f"_m{i}"), unknown.alias(f"_o{i}")]
    names = [f"_{c}{i}" for i in range(len(bands) - 1) for c in "mo"]
    out = d.with_columns(*parts).group_by(within).agg(nw.col(*names).sum())
    return out.with_columns(
        nw.when(nw.col(f"_o{i}") == 0).then(nw.col(f"_m{i}")).alias(f"_m{i}")
        for i in range(len(bands) - 1)
    )


def _long(wide: Frame, within: list[str], n: int) -> Frame:
    """Reshape the band columns ``_m0, _m1, ...`` into rows ``_band``, ``_m``.

    One unpivot, not one select per band, so that a lazy engine runs the query once.
    """
    names = [f"_m{i}" for i in range(n)]
    long = _unpivot(wide, names, within, "_m")
    band = nw.col("_name").replace_strict(
        names, list(range(n)), default=-1, return_dtype=nw.Int64()
    )
    return long.with_columns(band.alias("_band"))


def _per_band(values: Sequence[float] | np.ndarray) -> nw.Expr:
    """Return the value of each row's band ``_band`` (e.g. its lower edge)."""
    return nw.col("_band").replace_strict(
        list(range(len(values))),
        [float(v) for v in values],
        default=float("nan"),  # never used: every row has a band
        return_dtype=nw.Float64(),
    )


def _unresolved(d: Frame, cuts: Sequence[float], lo: str, hi: str) -> list[float]:
    """Return the finite ``cuts`` that lie strictly inside a bin with weight."""
    finite = [t for t in cuts if np.isfinite(t)]
    if not finite:
        return []
    low, up, w = nw.col(lo), nw.col(hi), nw.col("_w")
    names = [f"_u{i}" for i in range(len(finite))]
    flags = d.with_columns(
        nw.when((low < t) & (up > t) & (w != 0)).then(1).otherwise(0).alias(name)
        for name, t in zip(names, finite, strict=True)
    ).select(nw.col(*names).max())
    row = _collect(flags).row(0)
    return sorted({t for t, f in zip(finite, row, strict=True) if f == 1})


@native
def unresolved(
    h: IntoFrame,
    axis: str,
    edges: Sequence[float],
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
) -> list[float]:
    """Return the `edges` at which some group cannot split its weight exactly.

    An edge is exact if no bin with weight has it strictly inside. The result is a
    sorted list of floats, empty if every edge is exact. Use it before :func:`mass` to
    see which edges need ``interpolate=True``.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"growth"``.
    edges : sequence of float
        Edges to check, without NaN; ``-inf`` and ``inf`` are always exact.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.

    Examples
    --------
    >>> binstats.unresolved(h, "growth", [-0.05, 0.0, 0.05], by="date")
    """
    cuts = [float(t) for t in edges]
    if np.isnan(cuts).any():
        msg = "edges must not contain NaN"
        raise ValueError(msg)
    # @native passes h as a Narwhals frame and converts the result back
    d, _, _, lo, hi = _bins(cast("Frame", h), axis, by, weight)
    return _unresolved(d, snap(cuts, d, lo, hi), lo, hi)


@output(sort=True)
@native
def mass(
    h: IntoFrameT,
    axis: str,
    edges: Sequence[float],
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    interpolate: bool = False,
    tail: str | None = None,
) -> IntoFrameT:
    """Return the weight in each bin of `edges`, per group.

    The bins of `edges` can be coarser than the histogram's, or, with `interpolate`,
    cut through them.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"growth"``.
    edges : sequence of float
        Bin edges, strictly increasing; ``-inf`` and ``inf`` give open outer
        bins.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    spread : {'uniform', 'mean_split'}
        How the weight is spread within a bin. If 'uniform', evenly. If 'mean_split',
        split at the bin's mean into two even parts that keep the bin's mean; needs
        ``count`` and ``sum_<axis>``.
    interpolate : bool
        If True, an edge may cut through a histogram bin with weight; the bin's
        weight is then split as `spread` says. If False, such an edge raises (see
        :func:`unresolved`).
    tail : {None, 'edge', 'minmax'}
        How an open outer bin is handled. If 'edge', its weight is put on its
        finite edge. If 'minmax', it is closed at the smallest or largest value
        (needs ``min_<axis>`` or ``max_<axis>``). If None, it stays open.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group and bin of `edges`, empty bins
        included:

        - the `by` columns;
        - ``bin``: the position of the bin, from 0;
        - ``<axis>_lo``, ``<axis>_hi``: the bin edges;
        - a float column named after `weight`: the weight in the bin.

    Notes
    -----
    A histogram bin that crosses an edge adds to each side the share of its width on
    that side. The weight is null where a bin of `edges` covers only part of an open
    histogram bin with weight.
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    d, keys, within, lo, hi = _bins(frame, axis, by, weight, spread, tail)
    bands = valid_edges(snap(valid_edges(edges), d, lo, hi))
    if not interpolate and _arrays_for(d, bands):
        d = _local(d)  # the check and the arrays read the bins: build them once
    if not interpolate:
        bad = _unresolved(d, bands, lo, hi)
        if bad:
            msg = (
                f"the histogram does not resolve the edges {bad}; use edges on its "
                "grid, or pass interpolate=True"
            )
            raise ValueError(msg)
    found = _dense_bands(d, keys, lo, hi, bands)
    if found is not None:  # one grid: vectorised over the groups
        groups, values = found
        n = len(bands) - 1
        columns = {"bin": np.arange(n), lo: bands[:-1], hi: bands[1:]}
        out = _long_bands(groups, values, columns)
        out[weight] = values.ravel()
        return cast("IntoFrameT", nw.from_native(out))
    band = _long(_band_sums(d, within, lo, hi, bands), within, len(bands) - 1)
    out = band.select(
        *keys,
        nw.col("_band").alias("bin"),
        _per_band(bands[:-1]).alias(lo),
        _per_band(bands[1:]).alias(hi),
        nw.col("_m").alias(weight),
    )
    return cast("IntoFrameT", out)


def _arrays_for(d: Frame, edges: Sequence[float] | np.ndarray) -> bool:
    """Return whether the bands of ``edges`` are computed on arrays, not expressions.

    pandas and Polars evaluate a few bands fastest as expressions; many bands, or
    Spark (one CASE per band, its code size limit), the array way.
    """
    in_memory = d.implementation.is_pandas_like() or d.implementation.is_polars()
    return not (in_memory and len(edges) <= _DENSE_FROM_BANDS)


def _dense_bands(
    d: Frame, keys: list[str], lo: str, hi: str, edges: Sequence[float] | np.ndarray
) -> tuple[pd.DataFrame, np.ndarray] | None:
    """Return the groups and their weight per band of ``edges``, or None.

    The vectorised path (see ``_dense``): the weight below each edge from the cumulative
    bins, differenced. None where expressions are faster.
    """
    if not _arrays_for(d, edges):
        return None
    bins = _pandas(d.select(*keys, lo, hi, "_w").to_native())
    dz = _dense.dense(bins, keys, lo, hi, ["_w"])
    return dz.groups, _dense.bands(dz, dz.arrays["_w"], np.asarray(edges, float))


def _long_bands(
    groups: pd.DataFrame, values: np.ndarray, columns: dict
) -> pd.DataFrame:
    """Return one row per group and band: group keys, ``columns`` per band, values."""
    n_groups, n_bands = values.shape
    out = groups.loc[groups.index.repeat(n_bands)].reset_index(drop=True)
    for name, per_band in columns.items():
        out[name] = np.tile(np.asarray(per_band), n_groups)
    return out


def _gauss_smooth(y: np.ndarray, sigma_bins: float) -> np.ndarray:
    """Smooth ``y`` with a Gaussian kernel, renormalized where it extends past ``y``."""
    if sigma_bins <= 0 or len(y) < _MIN_SMOOTH_LEN:
        return y
    # at most as wide as the grid: np.convolve(mode="same") returns the longer input
    r = min(int(max(1, round(3 * sigma_bins))), (len(y) - 1) // 2)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_bins) ** 2)
    k /= k.sum()
    return np.convolve(y, k, mode="same") / np.convolve(np.ones_like(y), k, mode="same")


def _cell_edges(grid: np.ndarray) -> np.ndarray:
    """Return the edges of the cells centred on the points of ``grid``.

    Inner edges are the midpoints; the outer edges lie half a step outside.
    """
    if len(grid) < 2 or (np.diff(grid) <= 0).any():
        msg = "grid must be strictly increasing with at least two points"
        raise ValueError(msg)
    mid = (grid[:-1] + grid[1:]) / 2
    return np.concatenate([[2 * grid[0] - mid[0]], mid, [2 * grid[-1] - mid[-1]]])


@output(sort=True)
@native
def density(
    h: IntoFrameT,
    axis: str,
    grid: npt.ArrayLike,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    smooth: float = 0.0,
    tail: str | None = None,
) -> IntoFrameT:
    """Return the weight per unit of `axis` around each grid point, per group.

    The density is not divided by the group's total: divide by :func:`total` for a
    density that integrates to 1.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"growth"``.
    grid : array_like
        Points along `axis` at which the density is measured, strictly increasing,
        at least two.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    spread : {'uniform', 'mean_split'}
        How the weight is spread within a bin. If 'uniform', evenly. If 'mean_split',
        split at the bin's mean into two even parts that keep the bin's mean; needs
        ``count`` and ``sum_<axis>``.
    smooth : float
        Standard deviation of a Gaussian smoothing kernel, in units of `axis`;
        needs an evenly spaced `grid`. ``0`` means no smoothing.
    tail : {None, 'edge', 'minmax'}
        How an open outer bin is handled. If 'edge', its weight is put on its
        finite edge. If 'minmax', it is closed at the smallest or largest value
        (needs ``min_<axis>`` or ``max_<axis>``). If None, it stays open.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group and grid point:

        - the `by` columns;
        - `axis`: the grid point;
        - ``density``: the weight in the point's cell divided by the cell's width.

    Notes
    -----
    Each grid point has a cell around it: the inner cell edges are the midpoints
    between grid points, and the outer edges lie half a step outside the first and last
    point. A histogram bin that crosses a cell edge adds to each cell the share of its
    width inside it. The density is null where a cell reaches into an open bin with
    weight.

    Smoothing convolves each group's densities with the kernel; near the ends of the
    grid, the kernel is rescaled to the part that lies on the grid. Smoothing collects
    the result.

    Examples
    --------
    >>> grid = np.arange(-0.1, 0.1001, 0.005)
    >>> binstats.density(h, "growth", grid, by="date")
    >>> binstats.density(h, "growth", grid, by="date", smooth=0.01)
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    grid = np.asarray(grid, dtype=float)
    cells = _cell_edges(grid)
    width = np.diff(cells)
    if smooth and not np.allclose(np.diff(grid), grid[1] - grid[0]):
        msg = "smoothing needs an evenly spaced grid"
        raise ValueError(msg)
    d, keys, within, lo, hi = _bins(frame, axis, by, weight, spread, tail)
    found = _dense_bands(d, keys, lo, hi, cells)
    if found is not None:  # one grid: vectorised over the groups
        groups, values = found
        density = values / width
        out = _long_bands(groups, density, {axis: grid})
        out["density"] = density.ravel()
        out = nw.from_native(out)
    else:
        band = _long(_band_sums(d, within, lo, hi, cells), within, len(grid))
        out = band.select(
            *keys,
            _per_band(grid).alias(axis),
            (nw.col("_m") / _per_band(width)).alias("density"),
        )
    if not smooth:
        return cast("IntoFrameT", out)
    # every group has one row per grid point: smooth the rows of a (groups, grid) array
    # pandas here; the output decorator returns it in the input's library
    out = _pandas(out.to_native()).sort_values([*keys, axis], ignore_index=True)
    y = out["density"].to_numpy(float).reshape(-1, len(grid))
    sigma = smooth / (grid[1] - grid[0])
    out["density"] = np.concatenate([_gauss_smooth(row, sigma) for row in y])
    return cast("IntoFrameT", nw.from_native(out))
