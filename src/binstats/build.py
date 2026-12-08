"""Build a histogram from a panel: one row per unit in, one row per cell out."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
import numpy as np
from narwhals.dependencies import is_pyspark_dataframe

from ._axes import edges
from ._native import frame_of, native, output

if TYPE_CHECKING:
    from narwhals.typing import Frame, IntoFrameT
    from pyspark.sql import DataFrame as SparkDataFrame

#: Measures ``histogram`` builds besides ``count``, by prefix.
_BUILT = ("count_", "sum_", "min_", "max_")


@output(sort=False)
def histogram(
    df: IntoFrameT,
    axes: Mapping[str, Sequence[float] | None],
    measures: Sequence[str] = ("count",),
) -> IntoFrameT:
    """Return the histogram of a panel along the given axes.

    Each row of the panel is put into a bin on every axis, and the rows that share
    all their bins (a cell) are added up. Empty cells get no row.

    Parameters
    ----------
    df : DataFrame
        Panel with one row per observed unit: a pandas, Polars (eager or lazy) or
        PySpark frame.
    axes : mapping
        Column name to bin edges. Each binned column ``x`` becomes the columns
        ``<x>_lo`` and ``<x>_hi``; bins include their lower edge, not their upper
        one. A missing value, or a value outside the edges, gets null edges and
        the row is kept; ``-inf`` and ``inf`` as outer edges avoid the latter.
        None keeps the column as it is: a date or category axis, or edge columns
        made by `bin`.
    measures : sequence of str
        Measures to add up per cell:

        - ``count``: the number of rows;
        - ``count_<x>``: the number of rows where ``x`` is not missing (statistics
          of ``x`` then leave out missing values);
        - ``sum_<x>``: the sum of column ``x``;
        - ``min_<x>``, ``max_<x>``: the smallest or largest value of ``x``.

        For sums of squares or products, add the column to the panel first, e.g.
        ``growth_sq``, and ask for ``sum_growth_sq``.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `df`. One row per non-empty cell:

        - the axis columns, in the order of `axes`: ``<x>_lo`` and ``<x>_hi`` for a
          binned column ``x``, the column itself for an unbinned one;
        - the measures, in the order of `measures`.

    Examples
    --------
    >>> edges = [-np.inf, -0.1, 0.0, 0.1, np.inf]
    >>> h = binstats.histogram(panel, {"date": None, "growth": edges})
    >>> h = binstats.histogram(
    ...     panel, {"date": None, "growth": edges}, ["count", "sum_growth"]
    ... )
    """
    bad = [m for m in measures if m != "count" and not m.startswith(_BUILT)]
    if bad:
        msg = (
            "measures must be 'count', 'count_<x>', 'sum_<x>', 'min_<x>' or "
            f"'max_<x>', got {bad}"
        )
        raise ValueError(msg)
    grids = {x: g for x, g in axes.items() if g is not None}
    binned = bin(df, grids)
    keys = [c for x in axes for c in ((f"{x}_lo", f"{x}_hi") if x in grids else (x,))]
    return _sum_cells(binned, keys, measures)


@native
def _sum_cells(frame: Frame, keys: list[str], measures: Sequence[str]) -> Frame:
    """Group by ``keys`` and aggregate the measures."""
    if not keys:
        msg = "a histogram needs at least one axis"
        raise ValueError(msg)
    out = frame.group_by(keys).agg(*(_measure(m) for m in measures))
    counts = [m for m in measures if m == "count" or m.startswith("count_")]
    if counts:  # Polars counts in 32 bits
        out = out.with_columns(nw.col(*counts).cast(nw.Int64))
    return out


def bin(df: IntoFrameT, axes: Mapping[str, Sequence[float]]) -> IntoFrameT:
    """Add the bin edges ``<x>_lo`` and ``<x>_hi`` of each column ``x`` in `axes`.

    Use it when a row needs its bin before the rows are added up, e.g. the income
    group of a person. `histogram` takes the edge columns as they are (an axis with
    edges None). The result is the panel with the edge columns added.

    Parameters
    ----------
    df : DataFrame
        Panel with one row per observed unit: a pandas, Polars (eager or lazy) or
        PySpark frame.
    axes : mapping
        Column name to bin edges; bins include their lower edge, not their upper
        one. A missing value, or a value outside the edges, gets null edges.

    Examples
    --------
    >>> panel = binstats.bin(panel, {"amount": [-np.inf, 3000, 6000, np.inf]})
    >>> axes = {"date": None, "amount_lo": None, "amount_hi": None}
    >>> h = binstats.histogram(panel, axes)
    """
    grids = {x: edges(g) for x, g in axes.items()}
    if is_pyspark_dataframe(df):
        return cast("IntoFrameT", _bin_spark(cast("SparkDataFrame", df), grids))
    if isinstance(frame_of(df), nw.LazyFrame):
        return _bin_lazy(df, grids)
    return _bin_eager(df, grids)


def _measure(name: str) -> nw.Expr:
    """Return the aggregation expression of the measure ``name``."""
    if name == "count":
        return nw.len().alias("count")
    kind, column = name.split("_", 1)
    # count: the rows where the column is not missing
    return getattr(nw.col(column), kind)().alias(name)


@nw.narwhalify
def _bin_eager(
    df: nw.DataFrame[Any], grids: dict[str, tuple[float, ...]]
) -> nw.DataFrame[Any]:
    """Add the bin edges to a pandas or Polars frame."""
    # keeps the caller's pandas index (no ``native``)
    new = []
    for x, grid in grids.items():
        g = np.asarray(grid)
        v = df[x].cast(nw.Float64).to_numpy()  # missing values become NaN
        i = np.searchsorted(g, v, side="right") - 1
        valid = (i >= 0) & (i < len(grid) - 1)
        lower = np.where(valid, g[np.clip(i, 0, len(g) - 2)], np.nan)
        upper = np.where(valid, g[np.clip(i + 1, 1, len(g) - 1)], np.nan)
        for name, values in ((f"{x}_lo", lower), (f"{x}_hi", upper)):
            series = nw.new_series(
                name, values, nw.Float64(), backend=df.implementation
            )
            new.append(series)
    if not grids:
        return df
    # null, not NaN, for a missing edge: Polars treats NaN as a value
    names = [f"{x}_{end}" for x in grids for end in ("lo", "hi")]
    return df.with_columns(*new).with_columns(nw.col(*names).fill_nan(None))


@nw.narwhalify
def _bin_lazy(df: Frame, grids: dict[str, tuple[float, ...]]) -> Frame:
    """Add the bin edges to a lazy frame (Polars lazy) with expressions."""
    out = []
    for x, grid in grids.items():
        v = nw.col(x).cast(nw.Float64)

        def bisect(
            a: int, b: int, end: int, v: nw.Expr = v, grid: tuple = grid
        ) -> nw.Expr:
            # the bin holding v among bins a..b-1, found by bisection: log2(bins) deep
            if b - a == 1:
                return nw.lit(float(grid[a + end]))
            m = (a + b) // 2
            return (
                nw.when(v >= grid[m])
                .then(bisect(m, b, end))
                .otherwise(bisect(a, m, end))
            )

        inside = (v >= grid[0]) & (v < grid[-1]) & ~v.is_nan()
        n = len(grid) - 1
        for name, end in ((f"{x}_lo", 0), (f"{x}_hi", 1)):
            out.append(nw.when(inside).then(bisect(0, n, end)).alias(name))
    return df.with_columns(*out) if out else df


def _bin_spark(
    df: SparkDataFrame, grids: dict[str, tuple[float, ...]]
) -> SparkDataFrame:
    """Add the bin edges to a PySpark frame, using ``Bucketizer``."""
    import pyspark.sql.functions as sf
    from pyspark.ml.feature import Bucketizer

    for x, grid in grids.items():
        index, value = f"_{x}_bin", f"_{x}_value"
        # a value outside the edges is missing, as on the other engines (Bucketizer
        # raises on it, and puts the last edge into the last bin)
        inside = (sf.col(x) >= grid[0]) & (sf.col(x) < grid[-1])
        df = df.withColumn(value, sf.when(inside, sf.col(x).cast("double")))
        df = (
            Bucketizer(splits=list(grid), inputCol=value, outputCol=index)
            .setHandleInvalid("keep")
            .transform(df)
            .drop(value)
        )
        valid = sf.col(index) < len(grid) - 1
        position = sf.col(index).cast("int") + 1
        lower, upper = (sf.array(*map(sf.lit, g)) for g in (grid[:-1], grid[1:]))
        df = df.withColumns(
            {
                f"{x}_lo": sf.when(valid, sf.element_at(lower, position)),
                f"{x}_hi": sf.when(valid, sf.element_at(upper, position)),
            }
        ).drop(index)
    return df
