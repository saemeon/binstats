"""Operations that return a histogram: project, rebin, normalize, reweight, filter."""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np
import pandas as pd

from ._axes import axes as axes_of
from ._axes import edges as valid_edges
from ._axes import interval, label, labels, measure_kind, references, snap, validated
from ._axes import keys as keys_of
from ._axes import measures as measures_of
from ._native import native, output

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable

    from narwhals.dtypes import DType
    from narwhals.typing import Frame, IntoFrame, IntoFrameT

    from ._axes import AxisRef

#: pandas frequency to the period of ``dt.truncate``.
_PERIODS = {"Y": "1y", "Q": "1q", "M": "1mo"}


@output(sort=False)
@native
def project(h: IntoFrameT, *keep: str) -> IntoFrameT:
    """Return the histogram on fewer axes, adding up over all other axes.

    Cells that differ only on the dropped axes are merged into one. Summed measures
    (``count``, ``sum_<x>``, ``share``) are added; ``min_<x>`` and ``max_<x>`` take
    the minimum and maximum.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    *keep : str
        Axes to keep. If none are given, the result is one row of totals.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.
    """
    return _project(h, keep)


def _project(frame: Frame, keep: Sequence[str]) -> Frame:
    """Keep the axes ``keep`` of a Narwhals frame and combine the measures."""
    found = axes_of(validated(frame).collect_schema().names())
    missing = [a for a in keep if a not in found]
    if missing:
        msg = f"no axes {missing}; the histogram has {list(found)}"
        raise KeyError(msg)
    keys = [c for a in found if a in keep for c in found[a]]
    names = measures_of(frame.collect_schema().names())
    combined = [getattr(nw.col(m), measure_kind(m)[0])() for m in names]
    out = frame.group_by(keys).agg(*combined) if keys else frame.select(*combined)
    return out


def min_weight_edges(
    h: IntoFrame,
    axis: str,
    min_weight: float,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
) -> tuple[float, ...]:
    """Return edges of `axis` that merge bins until each holds `min_weight`.

    Bins are merged from the lowest upwards until the merged bin holds at least
    `min_weight` in every group of `by`. A remainder at the top joins the last bin.
    The result is one grid for all groups, to pass to :func:`rebin`, e.g. to merge
    sparse tails before a density. Rows without a bin of `axis` are ignored.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis whose bins are merged, e.g. ``"growth"``.
    min_weight : float
        Smallest weight a merged bin may hold, in every group.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    """
    frame = nw.from_native(h)
    columns = frame.collect_schema().names()
    lo, hi = interval(columns, axis)
    keys = keys_of(columns, by, axis=axis)
    # sum onto the groups and bins before collecting
    frame = (
        frame.filter(~nw.col(lo).is_null())
        .group_by([*keys, lo, hi])
        .agg(nw.col(weight).sum())
    )
    p = _pandas(frame.to_native())
    grid = sorted(set(p[lo]) | set(p[hi]))
    # one column per observed group, null keys included (not pivot_table's product)
    sums = p.groupby([lo, *keys], dropna=False)[weight].sum()
    wide = sums.unstack(keys, fill_value=0) if keys else sums.to_frame()  # noqa: PD010
    wide = wide.reindex(grid[:-1], fill_value=0)
    sums = wide.to_numpy(float).reshape(len(wide), -1)
    kept = [grid[0]]
    running = 0.0
    for i, row in enumerate(sums):
        running = running + row
        if (running >= min_weight).all():
            kept.append(grid[i + 1])
            running = 0.0
    if len(kept) == 1:
        return (grid[0], grid[-1])
    kept[-1] = grid[-1]  # a short last bin joins the one before
    return tuple(kept)


@output(sort=False)
@native
def rebin(
    h: IntoFrameT,
    axis: str,
    edges: Sequence[float] | None = None,
    *,
    freq: str | None = None,
) -> IntoFrameT:
    """Merge the bins of `axis` into coarser bins and combine the measures.

    Give either `edges`, for an interval axis, or `freq`, for a time axis. The
    measures of merged cells are combined as in :func:`project`.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Interval or time axis to merge, e.g. ``"growth"`` or ``"date"``.
    edges : sequence of float, optional
        New edges of an interval axis. Each old bin must lie within one new bin;
        otherwise a ``ValueError`` is raised. An edge that is not an edge of `h`
        exactly is moved onto the one that equals it to 9 decimals; if several do
        (a one-float bin ``[b, nextafter(b))``), a ``ValueError`` is raised. Rows
        without a bin are kept. A label column ``<axis>``, if present, gets the new labels. If None, `freq` is
        used.
    freq : {'Y', 'Q', 'M'}, optional
        Period of a time axis: year, quarter or month. Each time is replaced by the
        start of its period. If None, `edges` is used.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Examples
    --------
    >>> binstats.rebin(h, "growth", [-np.inf, -0.1, 0.0, 0.1, np.inf])
    >>> binstats.rebin(h, "date", freq="Q")
    """
    if (edges is None) == (freq is None):
        msg = "give either edges (interval axis) or freq (time axis)"
        raise ValueError(msg)
    if freq is not None:
        period = nw.col(axis).dt.truncate(_PERIODS[freq])
        zone = getattr(h.collect_schema()[axis], "time_zone", None)
        if zone and h.implementation.is_pandas_like():
            # pandas truncates aware times in UTC: truncate the local wall time
            local = nw.col(axis).dt.replace_time_zone(None)
            period = local.dt.truncate(_PERIODS[freq]).dt.replace_time_zone(zone)
        frame = h.with_columns(period)
    else:
        lo, hi = interval(h.collect_schema().names(), axis)
        frame = _rebin_interval(h, axis, valid_edges(snap(edges, h, lo, hi)))
    return _project(frame, list(axes_of(frame.collect_schema().names())))


def _rebin_interval(frame: Frame, axis: str, grid: tuple[float, ...]) -> Frame:
    """Replace the edges (and label) of ``axis`` with those of each row's new bin."""
    lo, hi = interval(frame.collect_schema().names(), axis)
    bins = list(zip(grid[:-1], grid[1:], labels(grid), strict=True))

    def pick(i: int) -> nw.Expr:
        # the new bin of each row: the last one whose lower edge is <= the old lower
        # edge, found by bisection, so the expression is only log2(bins) deep
        def bisect(a: int, b: int) -> nw.Expr:
            if b - a == 1:
                return nw.lit(bins[a][i])
            m = (a + b) // 2
            split = nw.col(lo) >= bins[m][0]
            return nw.when(split).then(bisect(m, b)).otherwise(bisect(a, m))

        # null below the first new edge, and where the row has no edges
        return nw.when(nw.col(lo) >= grid[0]).then(bisect(0, len(bins)))

    new = {lo: pick(0), hi: pick(1)}
    if axis in frame.collect_schema().names():
        new[axis] = pick(2)
    # a row with edges must lie inside one new bin
    fits = (nw.col(lo) >= grid[0]) & (nw.col(hi) <= pick(1))
    bad = nw.when(nw.col(lo).is_null()).then(nw.lit(value=False))
    bad = bad.otherwise(
        nw.when(fits).then(nw.lit(value=False)).otherwise(nw.lit(value=True))
    )
    out = frame.with_columns(bad.alias("_bad"), **new)
    if _collect(out.filter(nw.col("_bad")).select(nw.len())).item() > 0:
        msg = (
            f"some bins of {axis!r} reach across the new edges or lie outside them; "
            "the new edges must be edges of its bins"
        )
        raise ValueError(msg)
    return out.drop("_bad")


def _reference_column(frame: Frame, along: str, ref: AxisRef) -> nw.Expr:
    """Return the reference level of ``along`` of each row; null where there is none."""
    # as the engine sees them (Spark timestamps are UTC instants), so they match
    levels = _collect(frame.select(along).unique())[along].to_list()
    zones = {getattr(v, "tzinfo", None) for v in levels} - {None}
    if zones and frame.implementation.is_pyspark():
        # calendar offsets in the session's local time, where the months begin
        zone = frame.to_native().sparkSession.conf.get("spark.sql.session.timeZone")
        local = {v: pd.Timestamp(v).tz_convert(zone).tz_localize(None) for v in levels}
        if isinstance(ref, (pd.Timestamp, datetime.datetime)) and ref.tzinfo:
            ref = pd.Timestamp(ref).tz_convert(zone).tz_localize(None)
        back = {t: v for v, t in local.items()}  # local time -> the engine's instant
        found = references(list(local.values()), ref)
        refs = {back[t]: back[r] for t, r in found.items()}
    else:
        if (
            zones
            and isinstance(ref, (pd.Timestamp, datetime.datetime))
            and ref.tzinfo is None
        ):
            ref = pd.Timestamp(ref).tz_localize(zones.pop())  # a naive level: same zone
        refs = references(levels, ref)
    if not refs and not callable(ref) and not isinstance(ref, pd.DateOffset):
        msg = f"the reference level {ref!r} is not in the data"
        raise ValueError(msg)
    dtype = frame.collect_schema()[along]  # e.g. Datetime(ns), not inferred µs
    return nw.col(along).replace_strict(
        list(refs), list(refs.values()), default=None, return_dtype=dtype
    )


@output(sort=False)
@native
def normalize(  # noqa: PLR0913
    h: IntoFrameT,
    *,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    name: str = "share",
    ref: AxisRef | None = None,
    along: str | None = None,
) -> IntoFrameT:
    """Add the measure `name`: the `weight` of each row as a share of its group.

    The shares within each group of `by` add up to one. With `ref`, each row is
    divided instead by its group's total at the reference level, e.g. the same month
    a year earlier.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"group"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    name : str
        Name of the new measure: ``share`` or ``share_<x>``.
    ref : object, optional
        Reference for each level of `along`: a level, a function of the level, or a
        ``pd.DateOffset`` subtracted from the level. Each row is divided by the
        total of its group at the reference level; the share is null where a level
        has no reference in the data. `along` must then be in `by`. If None, each
        row is divided by the total of its own group.
    along : str, optional
        Axis whose levels `ref` refers to, e.g. ``"date"``. Needed with `ref`.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Examples
    --------
    >>> binstats.normalize(h, by="date")
    >>> binstats.normalize(
    ...     h, by=["date", "group"], weight="sum_amount", name="share_amount"
    ... )
    >>> binstats.normalize(h, by="date", ref=pd.DateOffset(years=1), along="date")
    """
    if name != "share" and not name.startswith("share_"):
        msg = f"name must be 'share' or 'share_<x>' (a measure), got {name!r}"
        raise ValueError(msg)
    keys = keys_of(h.collect_schema().names(), by)
    within = keys or ["_all"]
    frame = h.with_columns(nw.lit(0).alias("_all"))
    totals = frame.group_by(within).agg(nw.col(weight).sum().alias("_total"))
    if ref is None:
        out = _join(frame, totals, on=within, how="left")
    else:
        if along is None or along not in keys:
            msg = f"normalizing to a reference level needs along in by, got {along!r}"
            raise ValueError(msg)
        others = [k for k in within if k != along]
        out = frame.with_columns(_reference_column(frame, along, ref).alias("_ref"))
        out = _join(
            out, totals.rename({along: "_ref"}), on=[*others, "_ref"], how="left"
        ).drop("_ref")
    out = out.with_columns((nw.col(weight) / nw.col("_total")).alias(name))
    return out.drop("_all", "_total")


@output(sort=False)
@native
def reweight(
    h: IntoFrameT,
    *,
    group: str,
    ref: AxisRef,
    along: str,
    weight: str = "count",
) -> IntoFrameT:
    """Rescale each group so that its share of `weight` equals that at the reference.

    The result is a fixed-composition counterfactual: at each level of `along`
    (e.g. each month), the groups have the same shares as at the reference level,
    while the total `weight` of the level is unchanged. All summed measures of a
    group are multiplied by the same factor; ``min_<x>`` and ``max_<x>`` are not
    changed.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    group : str
        Axis whose composition is held fixed, e.g. ``"group"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, or ``"pooled"`` (the shares of
        the weight added up over all levels).
    along : str
        Axis whose levels `ref` refers to, e.g. ``"date"``.
    weight : str
        Measure whose shares are held fixed: ``count``, a ``sum_<x>`` or ``share``.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Notes
    -----
    With ``w`` the group's weight at a level, ``W`` the level's total, and ``s0``
    the group's share at the reference, the factor is ``s0 * W / w``. The shares
    ``s0`` are taken over the groups present at both levels and rescaled to add up
    to one. Groups absent at the reference level, and levels without a reference in
    the data, are dropped.

    Examples
    --------
    >>> binstats.reweight(h, group="group", ref="pooled", along="date")
    >>> binstats.reweight(h, group="group", ref=pd.DateOffset(years=1), along="date")
    """
    gkeys = keys_of(h.collect_schema().names(), group)
    cells = [along, *gkeys]
    w = nw.col("_w")
    tot = h.group_by(cells).agg(nw.col(weight).sum().alias("_w"))
    tot = tot.with_columns(
        (w / w.sum().over(along)).alias("_s"), w.sum().over(along).alias("_period")
    )
    if isinstance(ref, str) and ref == "pooled":
        # the group's share of the weight summed over all levels of along
        pooled = tot.group_by(gkeys).agg(nw.col("_w").sum().alias("_s0"))
        target = _join(tot, pooled, on=gkeys, how="inner")
    else:
        target = _join(
            tot.with_columns(_reference_column(tot, along, ref).alias("_ref")),
            tot.select(nw.col(along).alias("_ref"), *gkeys, nw.col("_s").alias("_s0")),
            on=["_ref", *gkeys],
            how="inner",
        )
    s0 = nw.col("_s0") / nw.col("_s0").sum().over(along)
    factor = nw.when(w > 0).then(s0 * nw.col("_period") / w).otherwise(0.0)
    target = target.select(*cells, factor.alias("_factor"))
    out = _join(h, target, on=cells, how="inner")
    names = measures_of(h.collect_schema().names())
    scaled = [m for m in names if measure_kind(m)[1]]
    out = out.with_columns(nw.col(m) * nw.col("_factor") for m in scaled).drop(
        "_factor"
    )
    return out


def _condition(
    columns: Sequence[str], axis: str, value: slice | Hashable | Collection[Hashable]
) -> nw.Expr:
    """Return the filter expression for ``value`` on ``axis`` (see :func:`filter`)."""
    if f"{axis}_lo" in columns and f"{axis}_hi" in columns:
        if not isinstance(value, slice):
            msg = f"{axis!r} is an interval axis: filter by a range, slice(lo, hi)"
            raise ValueError(msg)
        lo, hi = nw.col(f"{axis}_lo"), nw.col(f"{axis}_hi")
        expr = nw.lit(value=True)
        if value.start is not None:
            expr = expr & (lo >= value.start)
        if value.stop is not None:
            expr = expr & (hi <= value.stop)
        return expr
    if axis not in columns:
        msg = f"no axis {axis!r}"
        raise KeyError(msg)
    col = nw.col(axis)
    if isinstance(value, slice):
        expr = nw.lit(value=True)
        if value.start is not None:
            expr = expr & (col >= value.start)
        if value.stop is not None:
            expr = expr & (col < value.stop)
        return expr
    if isinstance(value, list | tuple | set | frozenset):
        return col.is_in(list(value))
    return col == value


@output(sort=False)
@native
def filter(  # noqa: A001
    h: IntoFrameT, /, *, strict: bool = True, **constraints: Any
) -> IntoFrameT:
    """Keep the rows that match all `constraints`, as Polars' ``filter``.

    A constraint is given per axis, by its name:

    - a value: rows equal to it;
    - a list, tuple or set: rows equal to one of its values;
    - ``slice(lo, hi)``: rows from ``lo`` up to but not including ``hi``; None
      leaves a side open.

    An interval axis takes only a slice; a bin matches if it lies within it. A row
    without a value on an axis matches no constraint on that axis, so it is dropped.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    strict : bool
        If True, raise when a slice bound on an interval axis lies inside a bin with
        weight: that bin would be dropped although part of it lies within the slice.
        If False, such bins are dropped silently.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.
    **constraints
        Constraint per axis, e.g. ``group="a"`` or ``duration=slice(365, None)``;
        ``**{axis: value}`` for an axis held in a variable. If none are given, all
        rows are kept. An axis cannot be named ``sort`` or ``strict``.

    Examples
    --------
    >>> binstats.filter(h, date=slice("2020-01-01", None))
    >>> binstats.filter(h, growth=slice(-0.1, 0.1), group=["a", "b"])
    """
    validated(h)  # an axis named like an option could not be constrained
    if not constraints:
        return h
    if strict:
        _check_resolved(h, constraints)
    return h.filter(_matches(h, constraints))


@output(sort=False)
@native
def remove(h: IntoFrameT, /, *, strict: bool = True, **constraints: Any) -> IntoFrameT:
    """Remove the rows that match all `constraints`, as Polars' ``remove``.

    The constraints are those of :func:`filter`. A row without a value on an axis
    matches no constraint on that axis, so it is kept.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    strict : bool
        If True, raise when a slice bound on an interval axis lies inside a bin with
        weight: that bin would be kept although part of it lies within the slice.
        If False, such bins are kept silently.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.
    **constraints
        Constraint per axis, e.g. flows within a set,
        ``origin=units, destination=units``. If none are given, no rows are removed.

    Examples
    --------
    >>> binstats.remove(h, group="a")
    >>> binstats.remove(h, origin=units, destination=units)
    """
    validated(h)
    if not constraints:
        return h
    if strict:
        _check_resolved(h, constraints)
    return h.filter(~_matches(h, constraints))


def _matches(h: Frame, constraints: Mapping[str, Any]) -> nw.Expr:
    """Return whether a row matches all ``constraints`` (false where a value is missing)."""
    columns = h.collect_schema().names()
    expr = nw.lit(value=True)
    for axis, value in constraints.items():
        expr = expr & _condition(columns, axis, value).fill_null(value=False)
    return expr


def _check_resolved(h: Frame, conditions: Mapping[str, Any]) -> None:
    """Raise if a slice bound of ``conditions`` lies inside a bin with weight."""
    columns = h.collect_schema().names()
    sums = [m for m in measures_of(columns) if measure_kind(m)[0] == "sum"]
    weights = ["count"] if "count" in columns else sums
    checks = []  # (axis, bound, expression counting the bins across it)
    for axis, value in conditions.items():
        lo, hi = f"{axis}_lo", f"{axis}_hi"
        if not (isinstance(value, slice) and lo in columns):
            continue
        for bound in (value.start, value.stop):
            if bound is None or not np.isfinite(bound):
                continue
            across = (nw.col(lo) < bound) & (nw.col(hi) > bound)
            if weights:
                across = across & (nw.col(weights[0]) != 0)
            count = nw.when(across).then(1).otherwise(0).sum()
            checks.append((axis, bound, count.alias(f"_c{len(checks)}")))
    if not checks:
        return
    row = _collect(h.select(*(c for _, _, c in checks))).row(0)
    for (axis, bound, _), n in zip(checks, row, strict=True):
        if n:
            msg = (
                f"{axis} bound {bound} lies inside {n} bin(s) with weight; "
                "use an edge of the histogram, or strict=False"
            )
            raise ValueError(msg)


@output(sort=False)
def concat(parts: Mapping[Any, Any], axis: str) -> IntoFrameT:
    """Stack histograms along a new axis `axis`, one level per histogram.

    The histograms must have the same axes and measures (only the column names are
    checked) and the same library. Their levels may overlap (e.g. all units and
    large units), so compare them along `axis`; do not add them up over it. The new
    axis is the first column.

    Parameters
    ----------
    parts : mapping
        Histogram (a pandas, Polars or PySpark frame) for each level of the
        new axis.
    axis : str
        Name of the new axis, e.g. ``"horizon"``.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.
    """
    frames = {k: nw.from_native(v) for k, v in parts.items()}
    if not frames:
        msg = "concat needs at least one histogram"
        raise ValueError(msg)
    columns = next(iter(frames.values())).columns
    for k, f in frames.items():
        if set(f.collect_schema().names()) != set(columns):
            other = sorted(set(f.collect_schema().names()) ^ set(columns))
            msg = f"part {k!r} has other columns: {other}"
            raise ValueError(msg)
    if axis in columns:
        msg = f"the histograms already have a column {axis!r}"
        raise ValueError(msg)
    out = nw.concat(
        [f.select(nw.lit(k).alias(axis), *columns) for k, f in frames.items()]
    ).to_native()
    return out


@output(sort=False)
@native
def with_labels(h: IntoFrameT, axis: str) -> IntoFrameT:
    """Add the label column ``<axis>``, e.g. ``[0.0, 0.1)``, before the edges of `axis`.

    The label is null where a row has no bin; an existing label column is replaced.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Interval axis to label, e.g. ``"growth"``.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.
    """
    lo, hi = interval(h.collect_schema().names(), axis)
    pairs = _collect(h.select(lo, hi).unique().filter(~nw.col(lo).is_null())).rows()
    names = {a: label(a, b) for a, b in pairs}
    if len(names) == len(pairs):  # one bin per lower edge: a lookup
        text = nw.col(lo).replace_strict(
            list(names), list(names.values()), default=None, return_dtype=nw.String()
        )
    else:  # mixed grids: by both edges
        text = nw.lit(None, nw.String())
        for a, b in pairs:
            match = (nw.col(lo) == a) & (nw.col(hi) == b)
            text = nw.when(match).then(nw.lit(label(a, b))).otherwise(text)
    columns = [c for c in h.collect_schema().names() if c != axis]
    at = columns.index(lo)
    out = h.with_columns(text.alias(axis))
    return out.select(*columns[:at], axis, *columns[at:])


def _collect(frame: Frame) -> nw.DataFrame:
    """Collect a lazy frame (Polars lazy, Spark); return an eager frame unchanged."""
    return frame.collect() if isinstance(frame, nw.LazyFrame) else frame


def _pandas(frame: IntoFrame) -> pd.DataFrame:
    """Collect a native frame of any engine into pandas."""
    f = nw.from_native(frame)
    if f.implementation.is_pyspark():
        # Spark's own conversion keeps dates naive (narwhals gives UTC timestamps,
        # shifted by the session's time zone)
        return f.to_native().toPandas()
    return (f.collect() if isinstance(f, nw.LazyFrame) else f).to_pandas()


def _wide(
    frame: pd.DataFrame, keys: list[str], column: str, value: str
) -> pd.DataFrame:
    """Spread ``value`` into one column per level of ``column``, a row per group."""
    if not keys:
        row = frame.set_index(column)[value]
        out = pd.DataFrame([row.to_numpy()], columns=list(row.index))
    else:
        # unstack, not pivot_table: only the observed groups
        out = frame.set_index([*keys, column])[value].unstack(column).reset_index()  # noqa: PD010
    out.columns.name = None
    return out


def _sentinel(dtype: DType) -> int | bool | datetime.date | str:
    """Return a placeholder of ``dtype`` that stands in for null in a join key."""
    if dtype.is_numeric():
        return 0
    if dtype == nw.Boolean():
        return False
    if dtype == nw.Date():
        return datetime.date(1970, 1, 1)
    if dtype.is_temporal():
        return datetime.datetime(1970, 1, 1)  # noqa: DTZ001
    return ""


def _join(left: Frame, right: Frame, *, on: list[str], how: str) -> Frame:
    """Join on ``on`` with null keys matching each other (a null group is a group)."""
    dtypes = left.collect_schema()
    flags = [f"_null_{k}" for k in on]

    def marked(frame: Frame) -> Frame:
        return frame.with_columns(
            *(nw.col(k).is_null().alias(f) for k, f in zip(on, flags, strict=True)),
            *(nw.col(k).fill_null(nw.lit(_sentinel(dtypes[k]), dtypes[k])) for k in on),
        )

    out = marked(left).join(marked(right), on=[*on, *flags], how=how)
    restored = (
        nw.when(~nw.col(f)).then(nw.col(k)).alias(k)
        for k, f in zip(on, flags, strict=True)
    )
    return out.with_columns(*restored).drop(*flags)
