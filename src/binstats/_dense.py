"""Groups x bins arrays: the vectorised path of the per-group statistics.

One row per group; the edges are one shared row (a common grid) or one row per group.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
import pandas as pd

#: Cells (groups x bins) computed at once; larger arrays are processed in row chunks.
CHUNK_CELLS = 2_000_000

# The layout, on an example. Group A has bins [0, 1) [1, 2), group B [0, 2) [2, 5)
# [5, inf). They share no grid, so each group gets its own row of edges, padded at
# the end with empty bins at infinity:
#
#            lo            hi            weight w
#     A   [0, 1, inf]   [1, 2, inf]   [3, 1, 0]
#     B   [0, 2, 5]     [2, 5, inf]   [2, 2, 1]
#
# With a shared grid, lo and hi are a single row that broadcasts over the groups.
# A statistic is then a few numpy operations on whole arrays instead of a loop over
# groups, e.g. the cumulative weight of every group is np.cumsum(w, axis=1).


@dataclass(frozen=True)
class Dense:
    """Bins of all groups: group keys, edges and ``(groups, bins)`` arrays.

    ``lo`` and ``hi`` are ``(1, bins)`` for a grid shared by all groups, else
    ``(groups, bins)``, each row a group's own bins padded at the end with empty
    bins at infinity.
    """

    groups: pd.DataFrame
    lo: np.ndarray
    hi: np.ndarray
    arrays: dict[str, np.ndarray]
    #: per-group rows only: the distinct lower edges and each edge's rank among them
    lo_values: np.ndarray | None = None
    lo_rank: np.ndarray | None = None


def _grid(bins: pd.DataFrame, lo: str, hi: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the edges of the grid all groups share, or None if they share none."""
    grid = bins[[lo, hi]].drop_duplicates().sort_values([lo, hi])
    edges_lo, edges_hi = grid[lo].to_numpy(float), grid[hi].to_numpy(float)
    # one grid: the bins do not overlap (a bin collapsed onto its edge may touch)
    if (edges_hi[:-1] > edges_lo[1:]).any():
        return None
    return edges_lo, edges_hi


def dense(
    bins: pd.DataFrame, keys: list[str], lo: str, hi: str, columns: list[str]
) -> Dense:
    """Return the bins as a :class:`Dense`.

    ``bins`` holds one row per group and bin (``keys``, ``lo``, ``hi``, ``columns``).
    """
    if keys:
        gid = bins.groupby(keys, dropna=False, sort=True).ngroup().to_numpy()
    else:
        gid = np.zeros(len(bins), dtype=int)
    lows, highs = bins[lo].to_numpy(float), bins[hi].to_numpy(float)
    grid = _grid(bins, lo, hi)
    # a shared grid places each bin by its edges; own rows need the bins in order
    order = np.arange(len(gid)) if grid is not None else np.lexsort((highs, lows, gid))
    gid, lows, highs = gid[order], lows[order], highs[order]
    if keys:
        first = np.unique(gid, return_index=True)[1]  # a row of each group, in order
        groups = bins[keys].iloc[order[first]].reset_index(drop=True)
    else:
        groups = pd.DataFrame(index=[0])
    n_groups = len(groups)
    if not len(bins):  # an empty histogram: one bin without weight
        empty = np.full((1, 1), np.inf)
        return Dense(
            groups, empty, empty, {c: np.zeros((n_groups, 1)) for c in columns}
        )
    if grid is not None:
        edges_lo, edges_hi = grid
        index = pd.MultiIndex.from_arrays([edges_lo, edges_hi])
        col = index.get_indexer(pd.MultiIndex.from_arrays([lows, highs]))
        edges_lo, edges_hi = edges_lo[None, :], edges_hi[None, :]
        n_bins = edges_lo.shape[1]
    else:  # each group its own bins, in order, padded with empty bins at infinity
        # a bin's column is its position within its group: its row minus the row
        # where its group starts (rows sorted by group, then edges)
        starts = np.r_[0, np.flatnonzero(np.diff(gid)) + 1]
        col = np.arange(len(gid)) - starts[gid]
        n_bins = int(col.max()) + 1
        edges_lo = np.full((n_groups, n_bins), np.inf)
        edges_hi = np.full((n_groups, n_bins), np.inf)
        edges_lo[gid, col] = lows
        edges_hi[gid, col] = highs
    arrays = {}
    for c in columns:
        a = np.zeros((n_groups, n_bins))
        values = bins[c].to_numpy(float)
        a[gid, col] = values if grid is not None else values[order]
        arrays[c] = a
    if grid is not None:
        return Dense(groups, edges_lo, edges_hi, arrays)
    values = np.unique(np.append(lows, np.inf))
    rank = np.searchsorted(values, edges_lo)
    return Dense(groups, edges_lo, edges_hi, arrays, values, rank)


def take(dz: Dense, rows: np.ndarray) -> Dense:
    """Return the groups ``rows`` (positions, repeats allowed) of ``dz``."""
    shared = dz.lo.shape[0] == 1
    return replace(
        dz,
        groups=dz.groups.iloc[rows].reset_index(drop=True),
        lo=dz.lo if shared else dz.lo[rows],
        hi=dz.hi if shared else dz.hi[rows],
        arrays={k: v[rows] for k, v in dz.arrays.items()},
        # the ranks exist whenever the grid is not shared
        lo_rank=None if shared else cast("np.ndarray", dz.lo_rank)[rows],
    )


def _rows(dz: Dense, start: int, stop: int) -> Dense:
    """Return the groups ``start:stop`` of ``dz``."""
    shared = dz.lo.shape[0] == 1
    return replace(
        dz,
        groups=dz.groups.iloc[start:stop].reset_index(drop=True),
        lo=dz.lo if shared else dz.lo[start:stop],
        hi=dz.hi if shared else dz.hi[start:stop],
        arrays={k: v[start:stop] for k, v in dz.arrays.items()},
        # the ranks exist whenever the grid is not shared
        lo_rank=None if shared else cast("np.ndarray", dz.lo_rank)[start:stop],
    )


def by_rows(func: Callable[..., Any]) -> Callable[..., Any]:
    """Run ``func(dz, *arrays)`` on chunks of at most ``CHUNK_CELLS`` cells.

    Arguments with one row per group (2-D) are split with ``dz``; the results (an array
    or a tuple of arrays, one row per group) are concatenated.
    """

    @functools.wraps(func)
    def wrapper(dz: Dense, *args: Any) -> Any:
        n_groups, n_bins = len(dz.groups), max(dz.lo.shape[1], 1)
        step = max(CHUNK_CELLS // n_bins, 1)
        if n_groups <= step:
            return func(dz, *args)
        parts = []
        for start in range(0, n_groups, step):
            stop = start + step
            sliced = [
                a[start:stop]
                if isinstance(a, np.ndarray) and a.ndim == 2 and len(a) == n_groups
                else a
                for a in args
            ]
            parts.append(func(_rows(dz, start, stop), *sliced))
        if isinstance(parts[0], (tuple, list)):
            joined = (np.concatenate(p, axis=0) for p in zip(*parts, strict=True))
            return type(parts[0])(joined)
        return np.concatenate(parts, axis=0)

    return wrapper


def _cumulative(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the cumulative weight before and through each bin, and the totals."""
    cum = np.cumsum(w, axis=1)
    before = np.zeros_like(cum)
    before[:, 1:] = cum[:, :-1]  # the previous cumulative weight: the intervals tile
    return before, cum, cum[:, -1]


def _search(dz: Dense, x: np.ndarray) -> np.ndarray:
    """Return the number of lower edges below each point, row by row (``searchsorted``).

    With per-group rows, ``lo < x`` holds exactly when the rank of ``lo`` among the
    distinct lower edges is below the number of them below ``x``: one search on
    integer keys (row, rank) for all rows.
    """
    if dz.lo.shape[0] == 1:
        return np.searchsorted(dz.lo[0], x, side="left")
    # Plainly, one search per row:
    #     for g in range(rows):
    #         out[g] = np.searchsorted(lo[g], x[g])
    # In one search: each edge becomes its rank among all distinct edges (an integer),
    # and row g is shifted by g * width, so all rows lie one after another in a single
    # sorted array:
    #     keys    = g * width + rank of lo[g, k]
    #     targets = g * width + number of distinct edges below x
    # Searching the targets in the keys counts the edges of the earlier rows (g * n)
    # plus the edges of row g below x; subtracting g * n leaves the latter.
    rows, n = x.shape[0], dz.lo.shape[1]
    # set with the ranks, whenever the grid is not shared
    lo_values = cast("np.ndarray", dz.lo_values)
    width = len(lo_values) + 1
    offset = np.arange(rows)[:, None] * width
    keys = (offset + dz.lo_rank).ravel()
    below = np.searchsorted(lo_values, x, side="left")
    return (
        np.searchsorted(keys, offset + below, side="left")
        - np.arange(rows)[:, None] * n
    )


def _below(
    dz: Dense, w: np.ndarray, x: np.ndarray, cumulative: tuple | None = None
) -> np.ndarray:
    """Return the weight below the points ``x`` (groups, points); NaN in an open bin.

    ``cumulative`` is :func:`_cumulative` of ``w``, if already computed.
    """
    # Plainly, per group and point x, with i the last bin starting below x:
    #     below = weight before bin i + w[i] * (x - lo[i]) / (hi[i] - lo[i])
    #     (all of bin i if x is at or past hi[i]; 0 if x is at or before the first
    #     edge; NaN if x is inside an open bin with weight)
    before, cum, _ = cumulative or _cumulative(w)
    rows = np.arange(w.shape[0])[:, None]
    # the last bin starting strictly below x: a bin collapsed onto x is not below it
    i = np.clip(_search(dz, x) - 1, 0, dz.lo.shape[1] - 1)
    edge = rows if dz.lo.shape[0] > 1 else np.zeros_like(rows)
    lo, hi = dz.lo[edge, i], dz.hi[edge, i]
    wi = w[rows, i]
    inside = (x > lo) & (x < hi)
    finite = np.isfinite(lo) & np.isfinite(hi)
    width = np.where(finite, hi - lo, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):  # open bins: masked below
        frac = np.where(inside & finite, (x - lo) / width, 0.0)
    value = np.where(x >= hi, cum[rows, i], before[rows, i] + wi * frac)
    value = np.where(x <= dz.lo[:, :1], 0.0, value)
    return np.where(inside & ~finite & (wi > 0), np.nan, value)


@by_rows
def median_mad(dz: Dense, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the median and the median absolute deviation per group.

    The MAD ``d`` solves ``F(m + d) - F(m - d) = total / 2``. That difference grows
    with ``d`` (a null, inside an open bin, counts as reached), so ``d`` is found by
    bisection, then interpolated linearly within the last bracket, where the
    difference is linear. NaN where an open bin with weight is needed.
    """
    # Plainly, per group:
    #     m      = the median: in the bin where the cumulative weight reaches half
    #     gap(d) = F(m + d) - F(m - d)       the weight within distance d of m
    #     mad    = the d where gap(d) = half
    # All groups bisect at once: 64 halvings of [0, far] (to float precision), then
    # one linear step within the last bracket.
    cumulative = _cumulative(w)
    before, cum, total = cumulative
    half = total / 2
    rows = np.arange(w.shape[0])
    edge = rows if dz.lo.shape[0] > 1 else np.zeros_like(rows)
    k = np.argmax(cum >= half[:, None], axis=1)
    lo, hi, wk = dz.lo[edge, k], dz.hi[edge, k], w[rows, k]
    ok = (total > 0) & np.isfinite(lo) & np.isfinite(hi) & (wk > 0)
    m = np.where(
        ok, lo + (half - before[rows, k]) / np.where(ok, wk, 1.0) * (hi - lo), np.nan
    )
    # the farthest finite edge bounds the search
    edges = np.concatenate([dz.lo, dz.hi], axis=1)
    finite = np.where(np.isfinite(edges), edges, np.nan)
    with np.errstate(invalid="ignore"):
        first, last = np.nanmin(finite, axis=1), np.nanmax(finite, axis=1)
    far = np.where(ok, np.fmax(m - first, last - m), 0.0)
    mm = np.where(ok, m, 0.0)

    def gap(d: np.ndarray) -> np.ndarray:
        x = np.stack([mm + d, mm - d], axis=1)
        below = _below(dz, w, x, cumulative)
        return below[:, 0] - below[:, 1]

    def reached(g: np.ndarray) -> np.ndarray:
        return np.nan_to_num(g, nan=np.inf) >= half

    d_lo, d_hi = np.zeros_like(far), far
    for _ in range(64):
        mid = (d_lo + d_hi) / 2
        up = reached(gap(mid))
        d_hi, d_lo = np.where(up, mid, d_hi), np.where(up, d_lo, mid)
    g0, g1 = gap(d_lo), gap(d_hi)
    valid = ok & reached(gap(far)) & np.isfinite(g0) & np.isfinite(g1)
    step = np.where(
        valid & (g1 != g0), (half - g0) / np.where(g1 != g0, g1 - g0, 1.0), 0.0
    )
    mad = np.where(valid, d_lo + step * (d_hi - d_lo), np.nan)
    return m, mad


@by_rows
def integrals(
    dz: Dense, w: np.ndarray, powers: list[int], window: tuple[float, float]
) -> list[np.ndarray]:
    """Return the integral of ``Q(u) u**r`` over ``window`` per group, for each power.

    ``Q`` is the quantile function of the bins (weight spread uniformly), linear
    within each bin; NaN where an open bin reaches into ``window`` or a group has no
    weight.
    """
    before, cum, total = _cumulative(w)
    with np.errstate(invalid="ignore", divide="ignore"):
        upper = cum / total[:, None]
        lower = before / total[:, None]
    a = np.maximum(lower, window[0])
    b = np.minimum(upper, window[1])
    inside = (b > a) & (w > 0)
    finite = np.isfinite(dz.lo) & np.isfinite(dz.hi)
    open_needed = (inside & ~finite).any(axis=1) | (total <= 0)
    span = np.where(inside, upper - lower, 1.0)
    lo = np.where(finite, dz.lo, 0.0)
    hi = np.where(finite, dz.hi, 0.0)
    slope = (hi - lo) / span
    start = lo - slope * lower  # Q(u) = start + slope * u within the bin
    # Within a bin, the integral of (start + slope * u) * u**r from a to b, in closed
    # form; summed over the parts of the bins inside the window.
    out = []
    for r in powers:
        part = start * (b ** (r + 1) - a ** (r + 1)) / (r + 1) + slope * (
            b ** (r + 2) - a ** (r + 2)
        ) / (r + 2)
        value = np.where(inside, part, 0.0).sum(axis=1)
        out.append(np.where(open_needed, np.nan, value))
    return out


@by_rows
def gini_bounds(dz: Dense) -> tuple[np.ndarray, np.ndarray]:
    """Return the lower and upper bounds of the Gini coefficient per group.

    From the counts ``_n`` and value sums ``_sx`` of the bins: exact between the
    bins; within a bin from none (all at the mean) to the most (two points at the
    edges, the limit for an open bin). NaN for a group without weight or value.
    """
    n, s = dz.arrays["_n"], dz.arrays["_sx"]
    filled = n > 0
    n, s = np.where(filled, n, 0.0), np.where(filled, s, 0.0)
    total_n, total_s = n.sum(axis=1), s.sum(axis=1)
    empty = (total_n <= 0) | (total_s == 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = n / total_n[:, None]
        share = s / total_s[:, None]
        lorenz = np.cumsum(share, axis=1)
        before = lorenz - share
        between = 1 - (p * (before + lorenz)).sum(axis=1)
        m = s / n
        a, b = dz.lo, dz.hi
        most = (m - a) * (b - m) / (m * (b - a))  # two points at the edges
        most = np.where(np.isinf(b) & np.isfinite(a), (m - a) / m, most)
        most = np.where(np.isinf(a) & np.isfinite(b), (b - m) / m, most)
        most = np.where(a == b, 0.0, most)  # a point has no spread
    known = np.where(filled, np.isfinite(most), True).all(axis=1)
    upper = between + np.where(filled, p * share * most, 0.0).sum(axis=1)
    lower = np.where(empty, np.nan, between)
    upper = np.where(empty | ~known, np.nan, upper)
    return lower, upper


@by_rows
def bands(dz: Dense, w: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Return the weight in each band of ``edges`` per group, as (groups, bands).

    The weight below each edge, differenced; NaN for a band with an edge inside an
    open bin with weight.
    """
    below = _below(dz, w, np.broadcast_to(edges, (w.shape[0], len(edges))))
    return np.diff(below, axis=1)


@by_rows
def cdfs(dz: Dense, w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Return the distribution functions at the points ``x``, rows of ``w``."""
    total = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _below(dz, w, x) / total[:, None]


def distances(x: np.ndarray, f: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return KS, Wasserstein-1 and P(X > Y) per row from two cdfs at the points ``x``.

    ``x`` is one row of points for all rows or one row per row.

    Both cdfs are linear between the points (uniform spread within a bin). Beyond
    the outer points (open bins) the Wasserstein distance is undefined unless the
    two cdfs agree there; for P(X > Y) the open bins count half.
    """
    d = f - g
    ks = np.abs(d).max(axis=1)
    width = np.diff(x, axis=-1) if x.ndim == 2 else np.diff(x)[None, :]
    # The area of |f - g| between two neighbouring points, d0 and d1 the differences
    # there: with the same sign a trapezoid, (|d0| + |d1|) / 2 * width; with opposite
    # signs two triangles meeting where f = g,
    # (d0**2 + d1**2) / (|d0| + |d1|) / 2 * width.
    d0, d1 = d[:, :-1], d[:, 1:]
    same = d0 * d1 >= 0
    with np.errstate(invalid="ignore", divide="ignore"):
        crossing = np.where(
            np.abs(d0) + np.abs(d1) > 0,
            (d0**2 + d1**2) / (np.abs(d0) + np.abs(d1)),
            0.0,
        )
    area = (np.where(same, (np.abs(d0) + np.abs(d1)) / 2, crossing / 2) * width).sum(
        axis=1
    )
    agree = (np.abs(d[:, 0]) < 1e-12) & (np.abs(d[:, -1]) < 1e-12)
    wasserstein = np.where(agree, area, np.nan)
    # P(X > Y) = the integral of G dF, by the trapezoid rule over the points, with the
    # cdfs 0 and 1 added at the ends (the open bins)
    ends = np.zeros((len(f), 1))
    fe = np.concatenate([ends, f, ends + 1], axis=1)
    ge = np.concatenate([ends, g, ends + 1], axis=1)
    auc = (np.diff(fe, axis=1) * (ge[:, :-1] + ge[:, 1:]) / 2).sum(axis=1)
    return ks, wasserstein, auc


def relative_polarization(q: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return MRP, LRP and URP per row from the relative cdf, points ``(q, r)`` 0 to 1.

    The relative density is constant between the points; the integrals of
    ``|t - 1/2|`` against it are evaluated piecewise, split at 1/2.
    """
    u0, u1, r0, r1 = q[:, :-1], q[:, 1:], r[:, :-1], r[:, 1:]
    valid = u1 > u0
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(valid, (r1 - r0) / np.where(valid, u1 - u0, 1.0), 0.0)
    a, b = u0, np.minimum(u1, 0.5)
    low = np.where(valid & (b > a), g * (b - a) * (0.5 - (a + b) / 2), 0.0)
    a, b = np.maximum(u0, 0.5), u1
    up = np.where(valid & (b > a), g * (b - a) * ((a + b) / 2 - 0.5), 0.0)
    # weight between two points of the same rank (no reference weight there) has it
    held = np.where(valid, 0.0, r1 - r0)
    low = low + held * np.maximum(0.5 - u0, 0.0)
    up = up + held * np.maximum(u0 - 0.5, 0.0)
    lower, upper = low.sum(axis=1), up.sum(axis=1)
    return 4 * (lower + upper) - 1, 8 * lower - 1, 8 * upper - 1


@by_rows
def lorenz(dz: Dense, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the lower and upper Lorenz bounds at the shares ``q`` (groups, levels).

    Each bin is replaced by point masses: two at its edges preserving its count and
    mean (the lower curve), one at its mean (the upper curve); an open edge gets no
    count and the rest of the value. Requires the arrays ``_n`` and ``_sx``.
    """
    # Each bin (count n, value sum s) becomes two point masses, (count, value):
    #     closed bin:      (c1, lo * c1) at lo and (n - c1, hi * (n - c1)) at hi,
    #                      c1 = (n * hi - s) / (hi - lo),
    #                      so counts add to n, values to s
    #     open above:      (n, lo * n) at lo and (0, s - lo * n) at infinity
    #     open below:      (0, s - hi * n) at -infinity and (n, hi * n) at hi
    #     a point (lo = hi): (n, s) and (0, 0)
    # The masses go into one row per group (c1, c2 of each bin in turn).
    n, s = dz.arrays["_n"], dz.arrays["_sx"]
    lo, hi = dz.lo, dz.hi
    with np.errstate(invalid="ignore", divide="ignore"):
        low = np.where(hi > lo, (n * hi - s) / (hi - lo), n)  # count at the lower edge
    open_hi = np.isinf(hi) & np.isfinite(lo)
    open_lo = np.isinf(lo) & np.isfinite(hi)
    closed = np.isfinite(lo) & np.isfinite(hi) & (hi > lo)
    zero = np.zeros_like(n)
    c1 = np.select([open_hi, open_lo, closed], [n, zero, low], n)
    c2 = np.select([open_hi, open_lo, closed], [zero, n, n - low], zero)
    with np.errstate(invalid="ignore"):
        v1 = np.select([open_hi, open_lo, closed], [lo * n, s - hi * n, lo * low], s)
        v2 = np.select([open_hi, open_lo, closed], [s - lo * n, hi * n, hi * (n - low)])
    empty = n <= 0
    edges = (
        np.stack([c1, c2], axis=2).reshape(len(n), -1),
        np.stack([v1, v2], axis=2).reshape(len(n), -1),
    )
    edges = tuple(np.where(np.repeat(empty, 2, axis=1), 0.0, a) for a in edges)
    means = (np.where(empty, 0.0, n), np.where(empty, 0.0, s))
    return _lorenz_shares(*edges, q), _lorenz_shares(*means, q)


def _lorenz_shares(counts: np.ndarray, values: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return the share of the value held by the bottom ``q`` of the count, per row."""
    # Plainly, per row and share q: the cumulative value at the cumulative count
    # q * total, interpolated within the mass that count falls into.
    rows = np.arange(len(counts))[:, None]
    zeros = np.zeros((len(counts), 1))
    c = np.concatenate([zeros, np.cumsum(counts, axis=1)], axis=1)
    v = np.concatenate([zeros, np.cumsum(values, axis=1)], axis=1)
    target = q[None, :] * c[:, -1:]
    # the first mass whose cumulative count reaches the target (per level: G x masses)
    j = np.stack([(c[:, 1:] < t[:, None]).sum(axis=1) for t in target.T], axis=1)
    j = np.clip(j, 0, counts.shape[1] - 1)
    k = counts[rows, j]
    per_unit = np.where(k > 0, values[rows, j] / np.where(k > 0, k, 1.0), 0.0)
    held = v[rows, j] + (target - c[rows, j]) * per_unit
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(q[None, :] >= 1, 1.0, held / v[:, -1:])
