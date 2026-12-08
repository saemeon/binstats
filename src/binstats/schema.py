"""The histogram contract: what its columns mean, how to check and describe them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
import pandas as pd

from ._axes import axes as axes_of
from ._axes import contract_problems, kind_of, validated
from ._axes import measures as measures_of
from ._native import frame_of
from .ops import _collect

if TYPE_CHECKING:
    from collections.abc import Callable

    from narwhals.typing import Frame, IntoFrame

#: Columns of :func:`describe`.
DESCRIPTION_COLUMNS = ("name", "kind", "columns", "first", "last")

#: The levels of :func:`check`, from the cheapest.
LEVELS = ("schema", "rows", "full")


@dataclass(frozen=True)
class Axis:
    """An axis of a histogram: its name, kind and columns.

    ``kind`` is ``"interval"``, ``"time"`` or ``"category"``.
    """

    name: str
    kind: str
    columns: tuple[str, ...]


@dataclass(frozen=True)
class Schema:
    """The axes and measures of a histogram, as :func:`schema` reads them.

    ``axes`` maps each axis name to its :class:`Axis`; ``measures`` maps each
    measure to its kind, as :func:`_axes.measure_kind` gives it.
    """

    axes: dict[str, Axis]
    measures: dict[str, tuple[str, bool, float | None]]


def schema(h: IntoFrame) -> Schema:
    """Return the axes and measures of a histogram.

    Reads the column names and types only, no data. Raises ``ValueError`` if the
    columns break the rules below. The columns of a histogram are:

    - measures, numeric: ``count``, ``count_<x>`` (the rows where ``x`` is not
      missing), ``sum_<x>``, ``min_<x>``, ``max_<x>``, ``share``, ``share_<x>``;
    - an interval axis ``x``: the numeric pair ``<x>_lo``, ``<x>_hi``; a bin
      includes its lower edge, the outer edges may be infinite, and both are null
      for a row without a value;
    - every other column, a lone ``<x>_lo`` included: a time axis (a date or time
      column) or a category axis.

    The result is a :class:`Schema`. Each axis has the kind ``"interval"``,
    ``"time"`` or ``"category"``. Each measure has a kind ``(combine, scales,
    fill)``: how two cells are merged, whether :func:`reweight` scales it, and its
    value in a cell that exists on one side of a comparison only.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    """
    frame = validated(frame_of(h))
    dtypes = frame.collect_schema()
    axes = {}
    for name, cols in axes_of(dtypes.names()).items():
        if f"{name}_lo" in cols:
            kind = "interval"
        else:
            kind = "time" if dtypes[name].is_temporal() else "category"
        axes[name] = Axis(name, kind, tuple(cols))
    measures = {m: kind_of(m) for m in measures_of(dtypes.names())}
    return Schema(axes, measures)


def _row_problems(h: Frame) -> list[str]:
    """Return the row rules broken, counted in one pass."""
    found = axes_of(h.collect_schema().names())
    names = measures_of(h.collect_schema().names())
    rules = {}
    for a, cols in found.items():
        if f"{a}_lo" not in cols:
            continue
        low, up = nw.col(f"{a}_lo"), nw.col(f"{a}_hi")
        rules[f"{a}: one edge missing"] = low.is_null() != up.is_null()
        rules[f"{a}: lo >= hi"] = low >= up
    for m in names:
        if m == "count" or m.startswith("count_"):
            rules[f"negative {m}"] = nw.col(m) < 0
    for a, cols in found.items():
        # a stored mean of the axis lies in its bin
        if f"{a}_lo" in cols and f"sum_{a}" in names and "count" in names:
            mean = nw.col(f"sum_{a}") / nw.col("count")
            outside = (mean < nw.col(f"{a}_lo")) | (mean > nw.col(f"{a}_hi"))
            rules[f"{a}: bin mean outside its bin"] = (nw.col("count") > 0) & outside
    if not rules:
        return []
    flags = [f"_r{i}" for i in range(len(rules))]
    row = _collect(
        h.with_columns(
            nw.when(cond).then(1).otherwise(0).alias(f)
            for f, cond in zip(flags, rules.values(), strict=True)
        ).select(nw.col(*flags).sum())
    ).row(0)
    return [f"{n} rows: {rule}" for rule, n in zip(rules, row, strict=True) if n]


def _cell_problems(h: Frame) -> list[str]:
    """Return duplicate cells and overlapping bins (a group-by and a window)."""
    found = axes_of(h.collect_schema().names())
    keys = [c for cols in found.values() for c in cols]
    out = []
    duplicates = _collect(
        h.group_by(keys)
        .agg(nw.len().alias("_n"))
        .filter(nw.col("_n") > 1)
        .select(nw.len())
    ).item()
    if duplicates:
        out.append(f"{duplicates} cells appear more than once")
    for a, cols in found.items():
        lo, hi = f"{a}_lo", f"{a}_hi"
        if lo not in cols:
            continue
        # within a cell of the other axes, a bin starts where the previous one ends
        # or later
        others = [c for b, cs in found.items() if b != a for c in cs] or ["_all"]
        previous = nw.col(hi).shift(1).over(*others, order_by=lo)
        n = _collect(
            h.with_columns(nw.lit(0).alias("_all"))
            .filter(~nw.col(lo).is_null())
            .with_columns(previous.alias("_prev"))
            .filter(nw.col(lo) < nw.col("_prev"))
            .select(nw.len())
        ).item()
        if n:
            out.append(f"{n} bins of {a!r} overlap the previous bin in their cell")
    return out


@nw.narwhalify
def check(h: IntoFrame, *, level: str = "rows") -> None:
    """Raise ``ValueError`` if `h` is not a valid histogram.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    level : {'schema', 'rows', 'full'}
        How deep to check; each level adds to the one before and costs more. If
        'schema', the column names and types, no data (every function checks these).
        If 'rows', also, in one pass over the rows: both edges of a bin or neither,
        ``lo < hi``, no negative count, and the bin mean ``sum_<x> / count`` inside
        the bin. If 'full', also each cell at most once and, within a cell of the
        other axes, no overlapping bins of an interval axis (a group-by and a
        window).
    """
    if level not in LEVELS:
        msg = f"level must be one of {LEVELS}, got {level!r}"
        raise ValueError(msg)
    # narwhalify passes h as a Narwhals frame
    frame = cast("Frame", h)
    problems = contract_problems(frame)
    if level in ("rows", "full") and not problems:
        problems += _row_problems(frame)
    if level == "full" and not problems:
        problems += _cell_problems(frame)
    if problems:
        msg = "not a valid histogram: " + "; ".join(problems)
        raise ValueError(msg)


def _description(
    names: list[str],
    stats: dict[str, tuple[Any, Any]],
    cells: int,
    is_time: Callable[[str], bool],
) -> pd.DataFrame:
    """Return the table of :func:`describe` from column statistics."""
    rows = []
    for name, cols in axes_of(names).items():
        lo, hi = f"{name}_lo", f"{name}_hi"
        if lo in cols:
            first, _ = stats.get(lo, (None, None))
            _, last = stats.get(hi, (None, None))
            kind = "interval"
        else:
            first, last = stats.get(name, (None, None))
            kind = "time" if is_time(name) else "category"
        rows.append([name, kind, cols, first, last])
    for m in measures_of(names):
        first, last = stats.get(m, (None, None))
        rows.append([m, "measure", [m], first, last])
    rows.append(["cells", "cells", [], None, cells])
    return pd.DataFrame(rows, columns=list(DESCRIPTION_COLUMNS))


def describe(h: IntoFrame) -> pd.DataFrame:
    """Describe the axes, measures and number of filled cells of a histogram.

    Computed in one pass over the frame. The result is a pandas frame with one row
    per axis and measure:

    - ``name``: the axis or measure;
    - ``kind``: ``interval``, ``time``, ``category`` or ``measure``;
    - ``columns``: its columns;
    - ``first``, ``last``: the outer edges of an interval axis, the first and last
      value of another axis, or the smallest and largest value of a measure.

    A last row ``cells`` holds the number of filled cells in ``last``.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    """
    frame = nw.from_native(h)
    names = frame.collect_schema().names()
    dtypes = frame.collect_schema()
    aggs = [nw.len().alias("_cells")]
    for c in names:
        aggs += [nw.col(c).min().alias(f"{c}__min"), nw.col(c).max().alias(f"{c}__max")]
    row = _collect(frame.select(*aggs)).to_pandas().iloc[0]
    stats = {c: (row[f"{c}__min"], row[f"{c}__max"]) for c in names}
    return _description(
        names, stats, int(row["_cells"]), lambda n: dtypes[n].is_temporal()
    )
