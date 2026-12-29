"""Operations that return a histogram: project, rebin, normalize, reweight, filter."""

from __future__ import annotations

import datetime
import functools
import numbers
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import narwhals as nw
import numpy as np
import pandas as pd

from ._axes import axes as axes_of
from ._axes import edges as valid_edges
from ._axes import (
    interval,
    kind_of,
    label,
    labels,
    measure_kind,
    references,
    snap,
    validated,
)
from ._axes import keys as keys_of
from ._axes import measures as measures_of
from ._native import _in_library_of, frame_of, native, output

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable

    from narwhals.dtypes import DType
    from narwhals.typing import Frame, IntoFrame, IntoFrameT

    from ._axes import AxisRef

    #: An external target of :func:`reweight`: a frame, ``{level: share}``, or one
    #: of these per axis.
    Target = IntoFrame | Mapping[Any, Any]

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
    out = _project(cast("Frame", h), keep)
    return cast("IntoFrameT", out)


def _project(frame: Frame, keep: Sequence[str]) -> Frame:
    """Keep the axes ``keep`` of a Narwhals frame and combine the measures."""
    if any(not isinstance(a, str) for a in keep):
        msg = "project takes the axes one by one: project(h, 'date', 'region')"
        raise TypeError(msg)
    found = axes_of(validated(frame).collect_schema().names())
    missing = [a for a in keep if a not in found]
    if missing:
        msg = f"no axes {missing}; the histogram has {list(found)}"
        raise KeyError(msg)
    keys = [c for a in found if a in keep for c in found[a]]
    names = measures_of(frame.collect_schema().names())
    combined = [getattr(nw.col(m), kind_of(m)[0])() for m in names]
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
        Axis whose bins are merged, e.g. ``"delay"``.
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
        Interval or time axis to merge, e.g. ``"delay"`` or ``"date"``.
    edges : sequence of float, optional
        New edges of an interval axis. Each old bin must lie within one new bin;
        otherwise a ``ValueError`` is raised. An edge that is not an edge of `h`
        exactly is moved onto the one that equals it to 9 decimals; if several do
        (a one-float bin ``[b, nextafter(b))``), a ``ValueError`` is raised. Rows
        without a bin are kept. A label column ``<axis>``, if present, gets the new labels. If None, `freq` is
        used.
    freq : {None, 'Y', 'Q', 'M'}
        Period of a time axis: year, quarter or month. Each time is replaced by the
        start of its period. If None, `edges` is used.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Examples
    --------
    >>> binstats.rebin(h, "delay", [-np.inf, 0, 5, 30, np.inf])
    >>> binstats.rebin(h, "date", freq="Q")
    """
    if (edges is None) == (freq is None):
        msg = "give either edges (interval axis) or freq (time axis)"
        raise ValueError(msg)
    # @native passes h as a Narwhals frame and converts the result back
    source = cast("Frame", h)
    if freq is not None and freq not in _PERIODS:
        msg = f"freq must be one of {list(_PERIODS)}, got {freq!r}"
        raise ValueError(msg)
    if freq is not None:
        period = nw.col(axis).dt.truncate(_PERIODS[freq])
        zone = getattr(source.collect_schema()[axis], "time_zone", None)
        if zone and source.implementation.is_pandas_like():
            # pandas truncates aware times in UTC: truncate the local wall time
            local = nw.col(axis).dt.replace_time_zone(None)
            period = local.dt.truncate(_PERIODS[freq]).dt.replace_time_zone(zone)
        frame = source.with_columns(period)
    else:
        # edges is given here: exactly one of edges and freq is
        cuts = cast("Sequence[float]", edges)
        lo, hi = interval(source.collect_schema().names(), axis)
        frame = _rebin_interval(source, axis, valid_edges(snap(cuts, source, lo, hi)))
    out = _project(frame, list(axes_of(frame.collect_schema().names())))
    return cast("IntoFrameT", out)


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
def normalize(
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
    ...     h, by=["date", "group"], weight="sum_distance", name="share_distance"
    ... )
    >>> binstats.normalize(h, by="date", ref=pd.DateOffset(years=1), along="date")
    """
    if name != "share" and not name.startswith("share_"):
        msg = f"name must be 'share' or 'share_<x>' (a measure), got {name!r}"
        raise ValueError(msg)
    # @native passes h as a Narwhals frame and converts the result back
    source = cast("Frame", h)
    keys = keys_of(source.collect_schema().names(), by)
    within = keys or ["_all"]
    frame = source.with_columns(nw.lit(0).alias("_all"))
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
    out = out.with_columns(
        # a group without weight has no shares
        nw.when(nw.col("_total") != 0)
        .then(nw.col(weight) / nw.col("_total"))
        .alias(name)
    )
    return cast("IntoFrameT", out.drop("_all", "_total"))


#: Largest error of a target's shares from 1 that ``strict`` accepts.
_SHARE_TOL = 1e-9


class _Target:
    """A target table passed as ``ref``, kept apart from the histogram's backend."""

    def __init__(self, frame: Any) -> None:
        self.frame = frame


def _is_frame(value: Any) -> bool:
    """Return whether ``value`` is a data frame of any library, native or Narwhals."""
    found = nw.from_native(value, pass_through=True)
    return isinstance(found, (nw.DataFrame, nw.LazyFrame))


def _held_target(func: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``func`` so that a frame as ``ref`` may come from another library."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ref = kwargs.get("ref")
        if _is_frame(ref):
            kwargs["ref"] = _Target(ref)
        return func(*args, **kwargs)

    return wrapper


@_held_target
@output(sort=False)
@native
def reweight(
    h: IntoFrameT,
    *,
    group: str | Sequence[str],
    ref: AxisRef | Target,
    along: str | None = None,
    weight: str = "count",
    observed: str = "level",
    strict: bool = True,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> IntoFrameT:
    """Rescale each group so that its share of `weight` equals a reference share.

    The reference is a level of `along` in the data, or an external target table
    (post-stratification). At each level of `along` (e.g. each month), the groups
    then have the reference shares, while the total `weight` of the level is
    unchanged. All summed measures of a group are multiplied by the same factor;
    ``min_<x>`` and ``max_<x>`` are not changed. The result does not record that
    it was reweighted: name it so.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    group : str or sequence of str
        Axis or axes whose composition is set, e.g. ``"group"`` or
        ``["age", "region"]``.
    ref : object
        Reference shares. Inside the data: a level of `along`, a function of the
        level, a ``pd.DateOffset`` subtracted from the level, or ``"pooled"`` (the
        shares of the weight added up over all levels). External: a target table,
        a frame of any library with the key columns of the `group` axes
        (``<x>_lo``, ``<x>_hi`` for an interval axis), optionally the `along`
        column, and ``share``; a dict ``{level: share}`` for one category axis; or
        a dict ``{axis: target}`` of one target per `group` axis (margins, fitted
        by raking).
    along : str, optional
        Axis whose levels `ref` refers to, e.g. ``"date"``. Needed with a reference
        inside the data. With a target table, if None, the whole histogram is one
        level.
    weight : str
        Measure whose shares are set: ``count``, a ``sum_<x>`` or ``share``.
    observed : {'level', 'pooled'}
        With a target table, the observed shares that the factors correct. If
        ``"level"``, the shares at each level of `along`, so that each level
        matches the target. If ``"pooled"``, the shares over all levels, so that
        each cell has one factor at all levels and the data's own changes in
        composition remain.
    strict : bool
        With a target table: if True, raise when the target's shares do not add up
        to 1, a cell with weight has no target row, or a target row with a positive
        share has no weight in the data. If False, drop those cells and rows and
        rescale the target's shares over the remaining ones.
    tol : float
        With margins: raking stops when no margin share differs from its target by
        more than `tol`.
    max_iter : int
        With margins: number of raking cycles after which ``reweight`` raises.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Notes
    -----
    With ``w`` the group's weight at a level, ``W`` the level's total, and ``s0``
    the group's reference share, the factor is ``s0 * W / w``.

    Reference inside the data: the shares ``s0`` are taken over the groups present
    at both levels and rescaled to add up to one. Groups absent at the reference
    level, and levels without a reference in the data, are dropped.

    Target table: a target with an `along` column must name every level of
    `along`. With margins, the factors come from iterative proportional fitting,
    which matches each margin in turn until all match. With ``observed="pooled"``,
    the factors are then rescaled so that each level keeps its total. On a lazy
    frame (Polars lazy, Spark), the weight per cell of `along` and the `group`
    axes is collected once; the factors are joined back lazily.

    Examples
    --------
    >>> binstats.reweight(h, group="group", ref="pooled", along="date")
    >>> binstats.reweight(h, group="group", ref=pd.DateOffset(years=1), along="date")
    >>> binstats.reweight(h, group="region", ref={"north": 0.3, "south": 0.7})
    >>> binstats.reweight(
    ...     h, group=["age", "region"], ref={"age": ages, "region": regions}, along="date"
    ... )
    """
    if observed not in ("level", "pooled"):
        msg = f"observed must be 'level' or 'pooled', got {observed!r}"
        raise ValueError(msg)
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    if isinstance(ref, (_Target, Mapping)) or _is_frame(ref):
        out = _reweight_to(
            frame,
            group=group,
            ref=ref,
            along=along,
            weight=weight,
            observed=observed,
            strict=strict,
            tol=tol,
            max_iter=max_iter,
        )
        return cast("IntoFrameT", out)
    if along is None:
        msg = "a reference inside the data needs along"
        raise ValueError(msg)
    if observed != "level":
        msg = "observed='pooled' needs a target table as ref; use ref='pooled'"
        raise ValueError(msg)
    gkeys = keys_of(frame.collect_schema().names(), group)
    cells = [along, *gkeys]
    w = nw.col("_w")
    tot = frame.group_by(cells).agg(nw.col(weight).sum().alias("_w"))
    tot = tot.with_columns(
        (w / w.sum().over(along)).alias("_s"), w.sum().over(along).alias("_period")
    )
    if isinstance(ref, str) and ref == "pooled":
        # the group's share of the weight summed over all levels of along
        pooled = tot.group_by(gkeys).agg(nw.col("_w").sum().alias("_s0"))
        target = _join(tot, pooled, on=gkeys, how="inner")
    else:
        target = _join(
            tot.with_columns(
                _reference_column(tot, along, cast("AxisRef", ref)).alias("_ref")
            ),
            tot.select(nw.col(along).alias("_ref"), *gkeys, nw.col("_s").alias("_s0")),
            on=["_ref", *gkeys],
            how="inner",
        )
    s0 = nw.col("_s0") / nw.col("_s0").sum().over(along)
    factor = nw.when(w > 0).then(s0 * nw.col("_period") / w).otherwise(0.0)
    target = target.select(*cells, factor.alias("_factor"))
    out = _scaled(frame, target, cells)
    return cast("IntoFrameT", out)


def _scaled(h: Frame, factors: Frame, cells: list[str]) -> Frame:
    """Multiply the summed measures of ``h`` by ``_factor`` of ``factors`` per cell."""
    out = _join(h, factors, on=cells, how="inner")
    names = measures_of(h.collect_schema().names())
    scaled = [m for m in names if (kind := measure_kind(m)) is not None and kind[1]]
    out = out.with_columns(nw.col(m) * nw.col("_factor") for m in scaled).drop(
        "_factor"
    )
    return out


def _reweight_to(
    h: Frame,
    *,
    group: str | Sequence[str],
    ref: Any,
    along: str | None,
    weight: str,
    observed: str,
    strict: bool,
    tol: float,
    max_iter: int,
) -> Frame:
    """Reweight ``h`` to a target table (see :func:`reweight`)."""
    names = h.collect_schema().names()
    groups = [group] if isinstance(group, str) else list(group)
    if along is not None and along not in axes_of(names):
        msg = f"no axis {along!r}"
        raise KeyError(msg)
    if along in groups:
        msg = f"along {along!r} cannot be a group axis"
        raise ValueError(msg)
    margins = _margins(ref, groups, names, along, strict=strict)
    gkeys = [k for g in groups for k in keys_of(names, g)]
    cells = gkeys if along is None else [along, *gkeys]
    totals = h.group_by(cells).agg(nw.col(weight).sum().alias("_w"))
    observed_weight = _pandas(totals.to_native())  # the one collect, cell-sized
    factors = _target_factors(
        observed_weight,
        margins,
        gkeys,
        along,
        observed=observed,
        strict=strict,
        tol=tol,
        max_iter=max_iter,
    )
    table = nw.from_native(_in_library_of(factors, h.to_native()))
    dtypes = h.collect_schema()
    table = table.with_columns(nw.col(k).cast(dtypes[k]) for k in cells)
    return _scaled(h, table, cells)


def _margins(
    ref: Any,
    groups: list[str],
    names: list[str],
    along: str | None,
    *,
    strict: bool,
) -> list[tuple[list[str], pd.DataFrame]]:
    """Return each target of ``ref`` with its key columns, as pandas."""
    if isinstance(ref, _Target):
        ref = ref.frame
    if isinstance(ref, Mapping) and any(
        not isinstance(v, numbers.Real) for v in ref.values()
    ):
        if set(ref) != set(groups):
            msg = f"margins {list(ref)} must be given for the group axes {groups}"
            raise ValueError(msg)
        return [
            _target_table(ref[g], keys_of(names, g), along, strict=strict)
            for g in groups
        ]
    keys = [k for g in groups for k in keys_of(names, g)]
    return [_target_table(ref, keys, along, strict=strict)]


def _target_table(
    target: Any, keys: list[str], along: str | None, *, strict: bool
) -> tuple[list[str], pd.DataFrame]:
    """Return a target as pandas with the columns ``keys``, ``along`` and ``share``."""
    if isinstance(target, Mapping):
        if len(keys) != 1:
            msg = f"a dict {{level: share}} needs one category axis, not {keys}"
            raise ValueError(msg)
        frame = pd.DataFrame({keys[0]: list(target), "share": list(target.values())})
    else:
        native_target = (
            target.to_native()
            if isinstance(target, (nw.DataFrame, nw.LazyFrame))
            else target
        )
        frame = _pandas(native_target)
    timed = along is not None and along in frame.columns
    expected = [*([along] if timed else []), *keys, "share"]
    if sorted(frame.columns) != sorted(expected):
        msg = (
            f"a target table has the columns {expected} (along optional), "
            f"got {list(frame.columns)}"
        )
        raise ValueError(msg)
    index = expected[:-1]
    if frame.duplicated(index).any():
        msg = f"the target table has more than one row per {index}"
        raise ValueError(msg)
    if frame["share"].isna().any() or (frame["share"] < 0).any():
        msg = "target shares must be non-negative numbers"
        raise ValueError(msg)
    if strict:
        sums = frame.groupby(along)["share"].sum() if timed else frame["share"].sum()
        off = np.abs(np.asarray(sums, dtype=float) - 1.0)
        if (off > _SHARE_TOL).any():
            msg = (
                f"target shares must add up to 1, got {sums!r} (strict=False rescales)"
            )
            raise ValueError(msg)
    return keys, frame


def _aligned(values: pd.Series, like: pd.Series) -> pd.Series:
    """Return ``values`` converted to the type of the levels ``like``."""
    if like.dtype.kind == "M":
        out = pd.to_datetime(values)
        zone = getattr(like.dtype, "tz", None)
        if zone is not None and out.dt.tz is None:
            out = out.dt.tz_localize(zone)
        return out
    first = like.dropna().iloc[0] if like.notna().any() else None
    if isinstance(first, datetime.date) and not isinstance(first, datetime.datetime):
        return pd.to_datetime(values).dt.date
    return values.astype(like.dtype) if values.dtype != like.dtype else values


def _target_factors(
    observed_weight: pd.DataFrame,
    margins: list[tuple[list[str], pd.DataFrame]],
    gkeys: list[str],
    along: str | None,
    *,
    observed: str,
    strict: bool,
    tol: float,
    max_iter: int,
) -> pd.DataFrame:
    """Return the factor ``_factor`` of each cell of ``observed_weight``."""
    cells = gkeys if along is None else [along, *gkeys]
    if along is None:
        levels = [(None, observed_weight)]
    else:
        levels = list(observed_weight.groupby(along, dropna=False, sort=False))
        timed = []
        for keys, frame in margins:
            if along in frame.columns:
                frame = frame.assign(
                    **{along: _aligned(frame[along], observed_weight[along])}
                )
                present = set(frame[along])
                missing = [v for v, _ in levels if v not in present]
                if missing:
                    msg = f"the target table has no shares for the levels {missing}"
                    raise ValueError(msg)
            timed.append((keys, frame))
        margins = timed
    pooled = observed_weight.groupby(gkeys, dropna=False, sort=False)["_w"].sum()
    parts = []
    for level, rows in levels:
        where = "" if along is None else f" at {along}={level!r}"
        base = rows[[*gkeys, "_w"]] if observed == "level" else pooled.reset_index()
        level_targets = [
            (
                keys,
                frame[frame[along] == level].drop(columns=along)
                if along is not None and along in frame.columns
                else frame,
            )
            for keys, frame in margins
        ]
        fitted = _rake(
            base, level_targets, strict=strict, tol=tol, max_iter=max_iter, where=where
        )
        part = rows.merge(fitted, on=gkeys, how="inner")
        scaled = (part["_w"] * part["_factor"]).sum()
        if scaled > 0:
            # each level keeps its total, the weight of dropped cells included
            part["_factor"] *= rows["_w"].sum() / scaled
        parts.append(part[[*cells, "_factor"]])
    out = pd.concat(parts, ignore_index=True)
    return out


def _rake(
    base: pd.DataFrame,
    targets: list[tuple[list[str], pd.DataFrame]],
    *,
    strict: bool,
    tol: float,
    max_iter: int,
    where: str,
) -> pd.DataFrame:
    """Return the factor of each cell of ``base`` that fits it to all ``targets``.

    Cells without weight get the factor 0. With one target, the first cycle fits it
    exactly; with several, cycles of iterative proportional fitting run until no
    margin share differs from its target by more than ``tol``.
    """
    gkeys = [c for c in base.columns if c != "_w"]
    empty = base[base["_w"] <= 0].assign(_factor=0.0)
    cells = base[base["_w"] > 0].reset_index(drop=True)
    changed = True
    while changed:  # dropping cells for one margin can empty a row of another
        changed = False
        kept = []
        for keys, target in targets:
            found = cells.merge(target[keys], on=keys, how="left", indicator=True)
            unmatched = (found["_merge"] == "left_only").to_numpy()
            if unmatched.any():
                if strict:
                    sample = cells.loc[unmatched, keys].drop_duplicates().head(5)
                    msg = (
                        f"cells without a target share{where}: "
                        f"{sample.to_dict('records')} (strict=False drops them)"
                    )
                    raise ValueError(msg)
                cells = cells[~unmatched].reset_index(drop=True)
                changed = True
            having = target.merge(
                cells[keys].drop_duplicates(), on=keys, how="left", indicator=True
            )
            empty_rows = (
                (having["_merge"] == "left_only") & (having["share"] > 0)
            ).to_numpy()
            if empty_rows.any():
                if strict:
                    sample = having.loc[empty_rows, keys].head(5)
                    msg = (
                        f"target shares without weight in the data{where}: "
                        f"{sample.to_dict('records')} (strict=False drops them)"
                    )
                    raise ValueError(msg)
                target = target[~empty_rows].reset_index(drop=True)
                changed = True
            kept.append((keys, target))
        targets = kept
    if not strict:
        targets = [
            (k, t.assign(share=t["share"] / t["share"].sum())) for k, t in targets
        ]
    if cells.empty:
        return empty[[*gkeys, "_factor"]]
    total = cells["_w"].sum()
    fit = cells["_w"].to_numpy(dtype=float).copy()
    margins = []
    for keys, target in targets:
        codes = cells.groupby(keys, dropna=False, sort=False).ngroup().to_numpy()
        share = cells[keys].merge(target, on=keys, how="left")["share"].to_numpy()
        goal = np.zeros(codes.max() + 1 if len(codes) else 0)
        goal[codes] = share * total
        margins.append((codes, goal))
    error = np.inf
    for _ in range(max_iter):
        for codes, goal in margins:
            current = np.bincount(codes, weights=fit, minlength=len(goal))
            ratio = np.divide(goal, current, out=np.zeros_like(goal), where=current > 0)
            fit *= ratio[codes]
        error = max(
            (
                np.abs(
                    np.bincount(codes, weights=fit, minlength=len(goal)) - goal
                ).max()
                / total
                for codes, goal in margins
            ),
            default=0.0,
        )
        if error <= tol:
            break
    else:
        msg = (
            f"raking did not converge{where} in {max_iter} cycles "
            f"(largest share error {error:.2e})"
        )
        raise ValueError(msg)
    cells = cells.assign(_factor=fit / cells["_w"].to_numpy(dtype=float))
    out = pd.concat(
        [cells[[*gkeys, "_factor"]], empty[[*gkeys, "_factor"]]], ignore_index=True
    )
    return out


def _level(value: Any, dtype: Any) -> Any:
    """Return a constraint's value as the time axis holds it, a date given as text too."""
    if not isinstance(value, (str, np.datetime64, pd.Timestamp)):
        return value
    time = pd.Timestamp(value)
    if dtype == nw.Date:
        return time.date()
    if dtype.time_zone and time.tzinfo is None:
        time = time.tz_localize(dtype.time_zone)
    return time.to_pydatetime()


def _condition(
    h: Frame, axis: str, value: slice | Hashable | Collection[Hashable]
) -> nw.Expr:
    """Return the filter expression for ``value`` on ``axis`` (see :func:`filter`)."""
    schema = h.collect_schema()
    columns = schema.names()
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
    if isinstance(value, np.ndarray | pd.Series | pd.Index):
        value = list(pd.Index(value))
    # Spark compares a time with a text itself, in the session's time zone
    if schema[axis].is_temporal() and not h.implementation.is_pyspark():
        if isinstance(value, slice):
            value = slice(*(_level(v, schema[axis]) for v in (value.start, value.stop)))
        elif isinstance(value, list | tuple | set | frozenset):
            value = [_level(v, schema[axis]) for v in value]
        else:
            value = _level(value, schema[axis])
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
def filter(h: IntoFrameT, /, *, strict: bool = True, **constraints: Any) -> IntoFrameT:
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
    >>> binstats.filter(h, delay=slice(0, 10), group=["a", "b"])
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    validated(frame)  # an axis named like an option could not be constrained
    if not constraints:
        return h
    if strict:
        _check_resolved(frame, constraints)
    return cast("IntoFrameT", frame.filter(_matches(frame, constraints)))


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
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    validated(frame)
    if not constraints:
        return h
    if strict:
        _check_resolved(frame, constraints)
    return cast("IntoFrameT", frame.filter(~_matches(frame, constraints)))


def _matches(h: Frame, constraints: Mapping[str, Any]) -> nw.Expr:
    """Return whether a row matches all ``constraints`` (false where a value is missing)."""
    expr = nw.lit(value=True)
    for axis, value in constraints.items():
        expr = expr & _condition(h, axis, value).fill_null(value=False)
    return expr


def _check_resolved(h: Frame, conditions: Mapping[str, Any]) -> None:
    """Raise if a slice bound of ``conditions`` lies inside a bin with weight."""
    columns = h.collect_schema().names()
    sums = [m for m in measures_of(columns) if kind_of(m)[0] == "sum"]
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
        Interval axis to label, e.g. ``"delay"``.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.
    """
    # @native passes h as a Narwhals frame and converts the result back
    frame = cast("Frame", h)
    lo, hi = interval(frame.collect_schema().names(), axis)
    pairs = _collect(frame.select(lo, hi).unique().filter(~nw.col(lo).is_null())).rows()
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
    columns = [c for c in frame.collect_schema().names() if c != axis]
    at = columns.index(lo)
    out = frame.with_columns(text.alias(axis))
    return cast("IntoFrameT", out.select(*columns[:at], axis, *columns[at:]))


def _collect(frame: Frame) -> nw.DataFrame:
    """Collect a lazy frame (Polars lazy, Spark); return an eager frame unchanged."""
    return frame.collect() if isinstance(frame, nw.LazyFrame) else frame


def _pandas(frame: IntoFrame | Frame) -> pd.DataFrame:
    """Collect a frame of any engine, native or Narwhals, into pandas."""
    f = frame_of(frame)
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
        return datetime.datetime(1970, 1, 1)
    return ""


def _join(
    left: Frame, right: Frame, *, on: list[str], how: Literal["inner", "left"]
) -> Frame:
    """Join on ``on`` with null keys matching each other (a null group is a group)."""
    dtypes = left.collect_schema()
    flags = [f"_null_{k}" for k in on]

    def marked(frame: Frame) -> Frame:
        return frame.with_columns(
            *(nw.col(k).is_null().alias(f) for k, f in zip(on, flags, strict=True)),
            *(nw.col(k).fill_null(nw.lit(_sentinel(dtypes[k]), dtypes[k])) for k in on),
        )

    # both frames are eager or both lazy; the union type cannot say so
    out = cast("Any", marked(left)).join(marked(right), on=[*on, *flags], how=how)
    restored = (
        nw.when(~nw.col(f)).then(nw.col(k)).alias(k)
        for k, f in zip(on, flags, strict=True)
    )
    return out.with_columns(*restored).drop(*flags)
