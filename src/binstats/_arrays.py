"""Turn a statistic's result into numpy arrays per group, for code outside binstats.

It computes nothing and collects the result, so call it on a small result.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .ops import _pandas

if TYPE_CHECKING:
    import pandas as pd
    from narwhals.typing import IntoFrame


def to_arrays(
    result: IntoFrame,
    along: str | tuple[str, str],
    *,
    by: str | Sequence[str] | None = None,
    value: str = "value",
    groups: IntoFrame | None = None,
) -> dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]]:
    """Split a statistic's result into numpy arrays, one pair per group.

    The result is a dict with one entry per group, in sorted order:

    - key: a tuple of the group's `by` values as numpy scalars (a date as
      ``np.datetime64``, keeping its unit); ``()`` if `by` is None;
    - value: a pair of arrays ``(along, values)``:

      - ``along``: the sorted values of the column `along` (the levels of a
        quantile, the points of a density); for a pair of edge columns, the bins as
        an ``(n, 2)`` array of lower and upper edges (e.g. the bins of `mass`);
      - ``values``: the column `value` at each of them, NaN where it is null or
        missing.

    The pair follows numpy: ``(q, values)`` as ``np.quantile(a, q)`` gives
    ``values``. All groups share the same ``along`` array.

    Parameters
    ----------
    result : DataFrame
        Result of a statistic, with one row per group and value of `along`: a
        pandas, Polars or PySpark frame.
    along : str or (str, str)
        Column whose values form the first array, e.g. ``"q"``; or the lower and
        upper edge columns of a bin, e.g. ``("delay_lo", "delay_hi")``.
    by : str or sequence of str, optional
        Columns that define the groups. If None, the whole result is one group.
    value : str
        Column that holds the values, the second array.
    groups : DataFrame, optional
        Frame with the `by` columns of every group wanted, e.g.
        ``binstats.total(h, "delay", by="date")``. A group missing from `result`
        gets the common ``along`` array and NaN values. If None, the groups found
        in `result`.

    Examples
    --------
    >>> med = binstats.quantile(h, "delay", [0.25, 0.5, 0.75], by="date")
    >>> arrays = binstats.to_arrays(med, "q", by="date")
    >>> m = binstats.mass(h, "delay", [-np.inf, 0.0, np.inf], by="date")
    >>> edges = ("delay_lo", "delay_hi")
    >>> arrays = binstats.to_arrays(m, edges, by="date", value="count")
    """
    keys = [by] if isinstance(by, str) else list(by or [])
    cols = [along] if isinstance(along, str) else list(along)
    long = _pandas(result)
    if long.duplicated([*keys, *cols]).any():
        msg = f"result has several rows per group and value of {along!r}"
        raise ValueError(msg)
    # one point per value of ``along``: a number, or a bin (lo, hi)
    at = list(zip(*(long[c].to_numpy() for c in cols), strict=True))
    distinct = sorted(set(at))
    points = np.array(distinct) if len(cols) > 1 else np.array([a for (a,) in distinct])

    def tuples(frame: pd.DataFrame) -> list[tuple[Any, ...]]:
        # numpy scalars, so that a date keeps its unit (np.datetime64)
        if not keys:
            return [()] * len(frame)
        return list(zip(*(frame[k].to_numpy() for k in keys), strict=True))

    present = tuples(long)
    wanted = present if groups is None else tuples(_pandas(groups))
    out: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
    # a missing key last
    for key in sorted(
        set(wanted), key=lambda k: [(pd.isna(v), "" if pd.isna(v) else v) for v in k]
    ):
        out[key] = (points.copy(), np.full(len(points), np.nan))
    position = {v: i for i, v in enumerate(distinct)}
    for key, point, v in zip(present, at, long[value], strict=True):
        if key in out and v is not None and not np.isnan(v):
            out[key][1][position[point]] = v
    return out
