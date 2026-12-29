"""Axes and measures of a histogram, told apart by column name."""

from __future__ import annotations

import datetime
import itertools
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from narwhals.typing import Frame

#: Reference of the levels of one axis: a level, a function of the level, a
#: ``pd.DateOffset`` subtracted from the level, ``"pooled"`` or ``"others"``.
AxisRef = pd.DateOffset | Callable[[Any], Any] | Hashable
#: A reference, or one per axis for several axes.
Ref = AxisRef | Mapping[str, AxisRef]

#: The kinds of measure, by exact name or name prefix: how two cells combine
#: (``project``, ``rebin``), whether ``reweight`` scales it, and its value in a cell
#: on one side of a comparison only. Every other column belongs to an axis.
MEASURE_KINDS: dict[str, tuple[str, bool, float | None]] = {
    "count": ("sum", True, 0),
    "count_": ("sum", True, 0),
    "sum_": ("sum", True, 0),
    "share": ("sum", True, 0),
    "share_": ("sum", True, 0),
    "min_": ("min", False, None),
    "max_": ("max", False, None),
}


def measure_kind(column: str) -> tuple[str, bool, float | None] | None:
    """Return how a measure column behaves, or None for an axis column.

    The result is a tuple ``(combine, scales, fill)``:

    - ``combine``: how two cells are merged, ``"sum"``, ``"min"`` or ``"max"``;
    - ``scales``: whether :func:`reweight` scales the measure;
    - ``fill``: its value in a cell that exists on one side of a comparison only.

    Parameters
    ----------
    column : str
        Column name.
    """
    for name, kind in MEASURE_KINDS.items():
        if column == name or (name.endswith("_") and column.startswith(name)):
            return kind
    return None


def is_measure(column: str) -> bool:
    """Return whether a column is a measure.

    Measures are the names in ``MEASURE_KINDS``: ``count``, ``share`` and the
    columns that start with ``count_``, ``sum_``, ``share_``, ``min_`` or ``max_``.

    Parameters
    ----------
    column : str
        Column name.
    """
    return measure_kind(column) is not None


def kind_of(measure: str) -> tuple[str, bool, float | None]:
    """Return ``(combine, scales, fill)`` of a measure column, as :func:`measure_kind`.

    Parameters
    ----------
    measure : str
        Name of a measure column; ``KeyError`` for an axis column.
    """
    kind = measure_kind(measure)
    if kind is None:
        raise KeyError(measure)
    return kind


def measures(columns: Iterable[str]) -> list[str]:
    """Return the measure columns, in their original order.

    Parameters
    ----------
    columns : iterable of str
        Column names of a histogram.
    """
    return [c for c in columns if is_measure(c)]


def axes(columns: Iterable[str]) -> dict[str, list[str]]:
    """Return each axis with its columns, in their original order.

    The pair ``<x>_lo``, ``<x>_hi`` forms the interval axis ``x``, together with a
    label column ``<x>`` if there is one. Every other column that is not a measure
    is an axis of its own.

    Parameters
    ----------
    columns : iterable of str
        Column names of a histogram.
    """
    columns = list(columns)
    out: dict[str, list[str]] = {}
    for c in columns:
        if is_measure(c):
            continue
        name = c
        for end in ("_lo", "_hi"):
            if c.endswith(end) and {f"{c[:-3]}_lo", f"{c[:-3]}_hi"} <= set(columns):
                name = c[:-3]
        out.setdefault(name, []).append(c)
    return out


#: Axis names that cannot be constraints of ``filter`` and ``remove``: their options.
RESERVED = ("sort", "strict")


def contract_problems(frame: Frame) -> list[str]:
    """Return one message for each naming or type rule the columns break.

    An empty list means the columns are valid. Measures and bin edges must be
    numeric; the label column of an interval axis must not be; no axis is named like
    an option of ``filter`` and ``remove`` (``sort``, ``strict``), whose constraints
    are keywords.

    Parameters
    ----------
    frame : Narwhals DataFrame or LazyFrame
        Histogram; only its column names and types are read.
    """
    columns = frame.collect_schema().names()
    dtypes = frame.collect_schema()
    out = [
        f"measure {m!r} is not numeric (rename a column that only looks like one)"
        for m in measures(columns)
        if not dtypes[m].is_numeric()
    ]
    found = axes(columns)
    out += [
        f"the axis name {name!r} is reserved: it is an option of filter and remove"
        for name in found
        if name in RESERVED
    ]
    for name, cols in found.items():
        edges = [c for c in cols if c.endswith(("_lo", "_hi"))]
        out += [
            f"edge {c!r} is not numeric" for c in edges if not dtypes[c].is_numeric()
        ]
        if len(edges) == 2 and name in cols and dtypes[name].is_numeric():
            out.append(f"the label column {name!r} of an interval axis is numeric")
    return out


def validated(frame: Frame) -> Frame:
    """Return `frame` unchanged; raise ``ValueError`` if its columns break a rule.

    The rules are those of :func:`contract_problems`.

    Parameters
    ----------
    frame : Narwhals DataFrame or LazyFrame
        Histogram; only its column names and types are read.
    """
    if problems := contract_problems(frame):
        msg = "not a valid histogram: " + "; ".join(problems)
        raise ValueError(msg)
    return frame


def keys(
    columns: Sequence[str], by: str | Sequence[str] | None, *, axis: str | None = None
) -> list[str]:
    """Return the columns that `by` names: all columns of an axis, or one column.

    Raises ``ValueError`` if `by` names `axis`, and ``KeyError`` if a name is
    neither an axis nor a column.

    Parameters
    ----------
    columns : sequence of str
        Column names of a histogram.
    by : str or sequence of str, optional
        Axes, or single columns such as ``"distance_lo"``. If None, no columns are
        returned.
    axis : str, optional
        Axis that a statistic measures; it must not be in `by`. If None, no axis is
        excluded.
    """
    if by is None:
        return []
    columns = list(columns)
    found = axes(columns)
    out: list[str] = []
    for b in [by] if isinstance(by, str) else by:
        if b == axis or (axis in found and b in found[axis]):
            msg = f"by must not contain the axis {axis!r} itself (got {b!r})"
            raise ValueError(msg)
        if b in found:
            out += found[b]
        elif b in columns:
            out.append(b)
        else:
            msg = f"no axis or column {b!r}; the histogram has {list(found)}"
            raise KeyError(msg)
    return out


def _months(ref: Any) -> int | None:
    """Return a ``pd.DateOffset`` in whole months; None for any other reference."""
    if not isinstance(ref, pd.DateOffset):
        return None
    kwds = dict(ref.kwds)
    if not kwds or set(kwds) - {"months", "years"}:
        return None
    return ref.n * (int(kwds.get("months", 0)) + 12 * int(kwds.get("years", 0)))


def _month(level: Any) -> int:
    """Return the month of a time, counted from year 0."""
    time = cast(
        "pd.Timestamp", pd.Timestamp(level)
    )  # a level of a time axis: never NaT
    return time.year * 12 + time.month


def references(levels: Iterable[Any], ref: AxisRef) -> dict[Any, Any]:
    """Return each level mapped to its reference level.

    Levels whose reference is not among `levels` are left out.

    Parameters
    ----------
    levels : iterable
        Levels of an axis.
    ref : object
        Reference for each level: a ``pd.DateOffset`` subtracted from the level (a
        ``datetime.date`` level stays a date; an offset in months or years goes by
        month where every month has at most one level, so month ends match), a function of the level, or one level
        for all levels. A string is always a level.
    """
    levels = list(levels)
    present = set(levels)
    n = _months(ref)
    if n is not None:
        months = {level: _month(level) for level in levels if not pd.isna(level)}
        by_month = {month: level for level, month in months.items()}
        if len(by_month) == len(months):  # one level per month: whatever its day
            found = {level: by_month.get(m - n) for level, m in months.items()}
            return {level: r for level, r in found.items() if r is not None}

    def target(level: Hashable) -> Hashable:
        if isinstance(ref, pd.DateOffset):
            # a level of a time axis: never NaT
            moved = cast("pd.Timestamp", pd.Timestamp(cast("Any", level))) - ref
            plain_date = isinstance(level, datetime.date) and not isinstance(
                level, datetime.datetime
            )
            return moved.date() if plain_date else moved
        return ref(level) if callable(ref) else ref

    pairs = {level: target(level) for level in levels}
    return {level: r for level, r in pairs.items() if r in present}


def first_of_year(times: Iterable[Any]) -> Callable[[Any], Any]:
    """Return a `ref` that maps a time to the first time of its year in `times`.

    Use it to compare each month with the first month of its year in the data.

    Parameters
    ----------
    times : iterable
        Times of the axis, e.g. its column.
    """
    t = pd.Series(pd.to_datetime(pd.unique(pd.Series(list(times)))))
    first = t.groupby(t.dt.year).min()
    return lambda time: first[pd.Timestamp(time).year]


def interval(columns: Iterable[str], axis: str) -> tuple[str, str]:
    """Return the edge columns ``<axis>_lo`` and ``<axis>_hi`` of an interval axis.

    Raises ``KeyError`` if they are not among `columns`.

    Parameters
    ----------
    columns : iterable of str
        Column names of a histogram.
    axis : str
        Name of the interval axis, e.g. ``"delay"``.
    """
    lo, hi = f"{axis}_lo", f"{axis}_hi"
    if {lo, hi} - set(columns):
        msg = f"{axis!r} is not an interval axis: no columns {lo!r} and {hi!r}"
        raise KeyError(msg)
    return lo, hi


def edges(values: Iterable[float]) -> tuple[float, ...]:
    """Return checked bin edges as a tuple of floats.

    Edges must be at least two, without NaN and strictly increasing; otherwise
    ``ValueError`` is raised. Bin ``i`` is ``[edges[i], edges[i+1])``; the outer
    edges ``-inf`` and ``inf`` give open bins.

    Parameters
    ----------
    values : iterable of float
        Bin edges.
    """
    out = tuple(float(v) for v in values)
    if len(out) < 2 or np.isnan(out).any() or (np.diff(out) <= 0).any():
        msg = f"edges must be at least two, without NaN, strictly increasing: {out}"
        raise ValueError(msg)
    return out


def snap(cuts: Sequence[float], frame: Frame, lo: str, hi: str) -> list[float]:
    """Return `cuts`, each moved onto an edge of `frame` that equals it to 9 decimals.

    Edges typed by hand, such as ``-0.05``, often differ in the last digits from a grid
    computed with floats, such as ``np.linspace``; snapped, they match it. A cut that is
    an edge of `frame` exactly stays as it is, so a grid with two edges closer than
    1e-9 (a one-float bin ``[b, nextafter(b))``) keeps them apart. A cut that is
    neither, and equals several edges to 9 decimals, is ambiguous: ``ValueError``
    is raised.

    Parameters
    ----------
    cuts : sequence of float
        Edges to snap.
    frame : DataFrame
        Narwhals frame (eager or lazy) with the edge columns `lo` and `hi`.
    lo, hi : str
        Names of the lower and upper edge columns.
    """
    # both parts come from `frame`: both eager or both lazy
    parts: Any = [
        frame.select(nw.col(lo).alias("_edge")).unique(),
        frame.select(nw.col(hi).alias("_edge")).unique(),
    ]
    found = nw.concat(parts)
    if isinstance(found, nw.LazyFrame):
        found = found.collect()
    exact = {
        e
        for e in (float(v) for v in found["_edge"].to_list() if v is not None)
        if np.isfinite(e)
    }
    by_round: dict[float, set[float]] = {}
    for e in exact:
        by_round.setdefault(round(e, 9), set()).add(e)
    snapped = []
    for t in (float(c) for c in cuts):
        near = by_round.get(round(t, 9), set())
        if t in exact or not near:
            snapped.append(t)
        elif len(near) == 1:
            snapped.append(next(iter(near)))
        else:
            msg = (
                f"edge {t!r} is ambiguous: it equals the edges {sorted(near)} to 9 "
                "decimals; give one of them exactly"
            )
            raise ValueError(msg)
    return snapped


def label(lo: float, hi: float) -> str:
    """Return the label ``[lo, hi)`` of a bin.

    Parameters
    ----------
    lo : float
        Lower edge of the bin.
    hi : float
        Upper edge of the bin.
    """

    def edge(x: float) -> str:
        return ("-inf" if x < 0 else "inf") if np.isinf(x) else f"{x:g}"

    return f"[{edge(lo)}, {edge(hi)})"


def labels(grid: tuple[float, ...]) -> list[str]:
    """Return the label ``[lo, hi)`` of each bin of a grid.

    Parameters
    ----------
    grid : tuple of float
        Bin edges.
    """
    return [label(a, b) for a, b in itertools.pairwise(grid)]


def is_coarsening(coarse: Sequence[float], fine: Sequence[float]) -> bool:
    """Return whether every edge of `coarse` is also an edge of `fine`.

    Edges are compared rounded to 9 decimals. If True, the bins of `fine` can be
    merged into those of `coarse`; :func:`rebin` also needs the outer edges to be the
    same.

    Parameters
    ----------
    coarse : sequence of float
        Bin edges of the coarser grid.
    fine : sequence of float
        Bin edges of the finer grid.
    """
    src = {round(e, 9) for e in fine}
    return all(round(e, 9) in src for e in coarse)


def quantile_edges(
    lo: Sequence[float],
    hi: Sequence[float],
    share: Sequence[float],
    *,
    n: int = 5,
    volume: bool = False,
) -> tuple[float, ...]:
    """Return the edges of `n` groups of equal mass, e.g. quintiles, from banded data.

    Use it to turn a published distribution in bands (e.g. distances by band) into
    group limits. The outer edges are ``-inf`` and ``inf``; the cut points are
    rounded to 0.01.

    Parameters
    ----------
    lo : sequence of float
        Lower edges of the bands, ascending.
    hi : sequence of float
        Upper edges of the bands; each equals the next band's `lo`. The last may be
        ``inf``.
    share : sequence of float
        Mass of each band, on any scale (counts, shares or percent).
    n : int
        Number of groups.
    volume : bool
        If True, the groups hold equal shares of the value volume (e.g. total income)
        instead of equal counts.

    Notes
    -----
    Within each band the mass is spread evenly, and each cut point is interpolated
    linearly. With `volume`, the value of a band is its midpoint, that of an open top
    band its lower edge; the volume up to ``x`` then grows with ``x**2`` within a
    band. A cut point in the open top band raises ``ValueError``.

    Examples
    --------
    >>> lo, hi = [0, 4000, 6000, 8000], [4000, 6000, 8000, np.inf]
    >>> binstats.quantile_edges(lo, hi, [30, 40, 20, 10])
    >>> binstats.quantile_edges(lo, hi, [30, 40, 20, 10], volume=True)
    """
    lows, highs, shares = (np.asarray(a, dtype=float) for a in (lo, hi, share))
    if not len(lows) == len(highs) == len(shares) or len(lows) == 0:
        msg = "lo, hi and share need the same, non-zero length"
        raise ValueError(msg)
    if (
        (np.diff(lows) <= 0).any()
        or (highs[:-1] != lows[1:]).any()
        or (highs <= lows).any()
    ):
        msg = "bands must be ascending and adjacent"
        raise ValueError(msg)
    value = np.where(np.isinf(highs), lows, (lows + highs) / 2)
    mass = shares * value if volume else shares
    if (mass < 0).any() or not mass.sum() > 0:
        msg = "the mass must be non-negative with a positive total"
        raise ValueError(msg)
    cum = np.concatenate([[0.0], np.cumsum(mass) / mass.sum()])
    cuts = []
    for k in range(1, n):
        b = int(np.searchsorted(cum, k / n, side="left")) - 1
        if np.isinf(highs[b]):
            msg = f"cut point {k}/{n} falls into the open band [{lows[b]}, inf)"
            raise ValueError(msg)
        f = (k / n - cum[b]) / (cum[b + 1] - cum[b])
        if volume:  # volume up to x grows with x**2 under an even spread
            cuts.append(
                float(np.sqrt(lows[b] ** 2 + f * (highs[b] ** 2 - lows[b] ** 2)))
            )
        else:
            cuts.append(float(lows[b] + f * (highs[b] - lows[b])))
    return edges([-np.inf, *np.round(cuts, 2), np.inf])
