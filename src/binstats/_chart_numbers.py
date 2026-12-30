"""The numbers behind the charts of a histogram, one function per chart.

Each returns what the chart draws: a mapping from ``(x, group)`` to a pair of arrays,
as :mod:`binstats.charts` and the viewer take it.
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
from ._arrays import to_arrays
from ._axes import axes as axes_of
from ._axes import first_of_year
from .ops import project, rebin
from .representations import density, mass, quantile, unresolved
from .stats import total

if TYPE_CHECKING:
    from narwhals.typing import IntoFrame

#: What a chart draws: per ``(x, group)``, the positions and the values.
Curves = dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]]
#: Normalization of shares: of the row's own total, of a base period's, or none.
Normalize = Literal["self", "base"] | None
#: Base period of ``normalize='base'``: the first time of the year, or a function.
Base = Literal["first_of_year"] | Callable[[Any], Any]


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


#: Named quantile sets for :func:`fan`.
QUANTILE_SETS: dict[str, tuple[float, ...]] = {
    "many": (0.1, 0.25, 0.35, 0.4, 0.45, 0.49, 0.51, 0.55, 0.6, 0.65, 0.75, 0.9),
    "narrow": (0.25, 0.45, 0.47, 0.53, 0.55, 0.75),
    "quartiles": (0.25, 0.75),
    "deciles": (0.1, 0.25, 0.75, 0.9),
}


def fan(
    h: IntoFrame,
    axis: str,
    *,
    quantiles: Sequence[float] | str = "many",
    x: str = "date",
    freq: str | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> Curves:
    """Return the quantiles of `axis` per value of `x`, for a fan chart: ``(levels, values)``."""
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
    plain = to_arrays(
        quantile(d, "x", levels, **options, tail=tail), "q", by=by, groups=groups
    )
    edge = to_arrays(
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
    return capped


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


def ridge(
    h: IntoFrame,
    axis: str,
    grid: npt.ArrayLike,
    *,
    x: str = "date",
    group: str | None = None,
    freq: str | None = None,
    weight: str = "count",
    smooth: float = 0.0,
    normalize: Literal["area", "none"] = "area",
    drop: Sequence[tuple[float, float]] = (),
    labels: Mapping[Any, str] | None = None,
) -> Curves:
    """Return the density of `axis` on `grid` per value of `x` and group, for a ridgeline: ``(grid, density)``."""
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
    elif normalize != "none":
        msg = "normalize must be 'area' or 'none'"
        raise ValueError(msg)
    curves = to_arrays(dd, "x", by=by, value="density")
    if labels is None:
        return curves
    names = list(labels.values())
    return {(row, names[i]): curve for (row, i), curve in curves.items()}


# ---------------------------------------------------------------------------
# stacked and diverging shares
# ---------------------------------------------------------------------------


def shares(
    h: IntoFrame,
    axis: str,
    edges: Sequence[float],
    *,
    x: str = "date",
    group: str | None = None,
    freq: str | None = None,
    weight: str = "count",
    normalize: Normalize = "self",
    base: Base = "first_of_year",
    interpolate: bool = False,
) -> Curves:
    """Return the share of each bin of `edges` per value of `x` and group, for stacked shares: ``(bins, shares)``."""
    d = _cells(h, axis, x=x, group=group, freq=freq, weight=weight)
    s = _shares(
        d,
        np.asarray(edges, dtype=float),
        normalize=normalize,
        base=base,
        interpolate=interpolate,
    )
    return to_arrays(s, ("lo", "hi"), by=["row", "group"], value="share")


# ---------------------------------------------------------------------------
# heatmap
# ---------------------------------------------------------------------------


def heatmap(
    h: IntoFrame,
    axis: str,
    edges: Sequence[float],
    *,
    x: str = "date",
    freq: str | None = None,
    weight: str = "count",
    normalize: Normalize = "self",
    base: Base = "first_of_year",
    interpolate: bool = False,
) -> Curves:
    """Return the share of each bin of `edges` per value of `x`, for a heatmap: ``(bins, shares)``."""
    e = np.asarray(edges, dtype=float)
    if not np.isfinite(e).all() or (np.diff(e) <= 0).any():
        msg = "heatmap edges must be finite and strictly increasing"
        raise ValueError(msg)
    d = _cells(h, axis, x=x, freq=freq, weight=weight)
    s = _shares(d, e, normalize=normalize, base=base, interpolate=interpolate)
    return to_arrays(s, ("lo", "hi"), by=["row", "group"], value="share")
