"""Compare distributions along an axis: each level against its reference.

The histogram is first summed onto the compared axes and groups on its own engine;
the small result is compared in pandas.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import narwhals as nw
import numpy as np
import pandas as pd

from . import _dense
from ._axes import axes as axes_of
from ._axes import interval, kind_of, measure_kind, references
from ._axes import keys as keys_of
from ._native import frame_of, output
from .ops import _pandas, project
from .representations import _bins

if TYPE_CHECKING:
    from narwhals.typing import IntoFrame, IntoFrameT

    from ._axes import AxisRef, Ref

#: References that are not a level: the pooled total over the axis, and the
#: pooled total without the compared level's own cells.
POOLED_TOTAL, OTHERS = "pooled", "others"
POOLED = (POOLED_TOTAL, OTHERS)


def _pooled(ref: AxisRef) -> bool:
    """Return whether ``ref`` is the string ``"pooled"`` or ``"others"``."""
    return isinstance(ref, str) and ref in POOLED


def _check_bins(w: pd.DataFrame, keys: list[str], level: list[str]) -> None:
    """Raise if the bins of an interval axis in ``keys`` overlap between the sides."""
    for lo in [c for c in keys if c.endswith("_lo") and f"{c[:-3]}_hi" in keys]:
        hi = f"{lo[:-3]}_hi"
        others = [*level, *(c for c in keys if c not in (lo, hi))]
        d = w.dropna(subset=[lo]).sort_values([*others, lo])
        previous = d.groupby(others, dropna=False)[hi].shift(1)
        if (d[lo] < previous).any():
            msg = (
                f"the bins of {lo[:-3]!r} differ between the compared sides; "
                "rebin both onto common edges"
            )
            raise ValueError(msg)


def _check_along(columns: Sequence[str], along: Sequence[str]) -> None:
    """Raise if an axis of ``along`` is an interval axis: its levels are bins, not values."""
    for a in along:
        if f"{a}_lo" in columns and f"{a}_hi" in columns:
            msg = f"along takes time or category axes, not the interval axis {a!r}"
            raise ValueError(msg)


def _references(along: list[str], ref: Ref) -> dict[str, Any]:
    """Return the reference of each axis of ``along``: ``ref``, or its entry."""
    if isinstance(ref, Mapping):
        if set(ref) != set(along):
            msg = f"ref needs one reference per axis of along {along}, got {list(ref)}"
            raise ValueError(msg)
        return dict(ref)
    if len(along) > 1:
        msg = "with several axes in along, ref maps each axis to its reference"
        raise ValueError(msg)
    return {along[0]: ref}


def _with_value(h: IntoFrameT, value: str) -> IntoFrameT:
    """Keep the cells with a bin of ``value``, if ``value`` is an interval axis."""
    f = frame_of(h)
    if f"{value}_lo" not in f.collect_schema().names():
        return h
    return f.filter(~nw.col(f"{value}_lo").is_null()).to_native()


def _pooled_levels(
    p: pd.DataFrame, along: list[str], refs: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any], Any]:
    """Add a pooled reference as a level of ``along``; return ``p``, refs, a decoder."""
    special = [a for a in along if _pooled(refs[a])]
    if not special:
        return p, refs, lambda out: out
    if len(along) > 1:
        msg = "ref='pooled' or 'others' takes one axis in along"
        raise ValueError(msg)
    a = along[0]
    if refs[a] in set(p[a]):
        msg = f"{a!r} has a level named {refs[a]!r}; it cannot be the pooled reference"
        raise ValueError(msg)
    levels = sorted(p[a].dropna().unique())
    code = {level: i for i, level in enumerate(levels)}
    p = p.assign(**{a: p[a].map(code)})
    combine = {c: kind[0] for c in p.columns if (kind := measure_kind(c))}
    rest = [c for c in p.columns if c != a and c not in combine]
    pooled = p.groupby(rest, as_index=False, dropna=False).agg(combine)
    if refs[a] == POOLED_TOTAL:
        added = pd.concat([p, pooled.assign(**{a: -1})])
        labels = {-1: POOLED_TOTAL}
        new_refs = {a: lambda _: -1}
    else:
        summed = [c for c, how in combine.items() if how == "sum"]
        others = []
        for i, own in p.groupby(a):
            o = pooled.merge(
                own.drop(columns=a)[[*rest, *summed]],
                on=rest,
                how="left",
                suffixes=("", "_own"),
            )
            for c in summed:
                o[c] = o[c] - o.pop(f"{c}_own").fillna(0)
            o[[c for c in combine if c not in summed]] = np.nan
            # i is a level's integer code (see `code`)
            own_code = -2 - cast("int", i)
            others.append(o[(o[summed] != 0).any(axis=1)].assign(**{a: own_code}))
        added = pd.concat([p, *others])
        labels = {-2 - i: OTHERS for i, _ in enumerate(levels)}
        # the others of a level; a pooled level has no reference itself
        new_refs = {a: lambda level: -2 - level if level >= 0 else None}

    def decode(out: pd.DataFrame) -> pd.DataFrame:
        out = out.copy()
        out[a] = out[a].map(dict(enumerate(levels)))
        if f"{a}_ref" in out:
            out[f"{a}_ref"] = out[f"{a}_ref"].map(labels)
        return out

    return added, new_refs, decode


def _pairs(p: pd.DataFrame, along: list[str], refs: dict[str, Any]) -> pd.DataFrame:
    """Return each level of ``along`` in ``p`` with its reference ``<along>_ref``."""
    pairs = p[along].drop_duplicates()
    for a in along:
        if _pooled(refs[a]):
            if refs[a] in set(pairs[a]):
                msg = (
                    f"{a!r} has a level named {refs[a]!r}; "
                    "it cannot be the pooled reference"
                )
                raise ValueError(msg)
            pairs[f"{a}_ref"] = refs[a]
            continue
        mapping = references(pairs[a].unique(), refs[a])
        fixed = not callable(refs[a]) and not isinstance(refs[a], pd.DateOffset)
        if fixed and not mapping:
            msg = f"the reference level {refs[a]!r} of {a!r} is not in the data"
            raise ValueError(msg)
        pairs[f"{a}_ref"] = pairs[a].map(mapping)
    targets = [f"{a}_ref" for a in along]
    pairs = pairs.dropna(subset=targets)
    for a in along:  # keep the level's dtype, also without any reference left
        if not _pooled(refs[a]):
            pairs[f"{a}_ref"] = pairs[f"{a}_ref"].astype(pairs[a].dtype)
    return pairs[(pairs[along].to_numpy() != pairs[targets].to_numpy()).any(axis=1)]


def _sides(
    h: IntoFrame,
    along: str | Sequence[str],
    ref: Ref,
    keys: list[str],
    measures: list[str],
    how: Literal["left", "right", "inner", "outer"] = "outer",
) -> pd.DataFrame:
    """Return each level of ``along`` next to its reference, per group of ``keys``."""
    along = [along] if isinstance(along, str) else list(along)
    refs = _references(along, ref)
    found = axes_of(nw.from_native(h).collect_schema().names())
    _check_along(list(found) + [c for cols in found.values() for c in cols], along)
    owners = {c: a for a, cols in found.items() for c in cols}
    kept = dict.fromkeys([*along, *(owners[c] for c in keys)])
    p = _pandas(project(h, *kept))
    combine = {m: kind_of(m)[0] for m in measures}
    p = p.groupby([*along, *keys], as_index=False, dropna=False).agg(combine)
    targets = [f"{a}_ref" for a in along]
    pairs = _pairs(p, along, refs)
    # the reference side: the levels themselves, or the pooled total of an axis
    side = p
    for a in along:
        if _pooled(refs[a]):
            rest = [c for c in [*along, *keys] if c != a]
            if rest:
                side = side.groupby(rest, as_index=False, dropna=False).agg(combine)
            else:
                side = pd.DataFrame(
                    {m: [side[m].agg(how)] for m, how in combine.items()}
                )
            side[a] = refs[a]
    current = p.merge(pairs, on=along)
    reference = side.rename(columns=dict(zip(along, targets, strict=True))).merge(
        pairs, on=targets
    )
    level = [*along, *targets]
    w = current.merge(reference, on=[*level, *keys], how=how, suffixes=("", "_ref"))
    if any(_pooled(r) and r == OTHERS for r in refs.values()):  # without own cells
        if len(along) > 1 or any(k != "sum" for k in combine.values()):
            msg = "ref='others' takes one axis in along and summed measures only"
            raise ValueError(msg)
        for m in measures:
            w[f"{m}_ref"] = w[f"{m}_ref"].fillna(0) - w[m].fillna(0)
    both = [*measures, *(f"{m}_ref" for m in measures)]
    for m in both:  # a cell on one side only: 0 for sums, nothing for min and max
        fill = kind_of(m.removesuffix("_ref"))[2]
        if fill is not None:
            w[m] = w[m].fillna(fill)
    _check_bins(w, keys, level)
    return w[[*level, *keys, *both]].sort_values([*level, *keys], ignore_index=True)


@output(sort=True)
def pair(
    h: IntoFrameT,
    *,
    along: str | Sequence[str],
    ref: Ref,
    keys: str | Sequence[str] | None = None,
    measures: Sequence[str] = ("count",),
    how: Literal["left", "right", "inner", "outer"] = "outer",
) -> IntoFrameT:
    """Return each level of `along` next to its reference level, cell by cell.

    The result puts the measures of each level and those of its reference side by
    side, one row per cell of `keys`. It is the input of the comparisons and
    decompositions. Levels without a reference in the data, and the reference level
    itself, are left out.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    along : str or sequence of str
        Axis or axes whose levels are compared, e.g. ``"date"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, ``"pooled"`` (all levels) or
        ``"others"`` (all other levels). With several axes in `along`, a dict from
        each axis to its reference.
    keys : str or sequence of str, optional
        Axes or columns that define the cells compared, e.g. ``["group", "delay"]``;
        the other axes are added up. If None, each level is one cell.
    measures : sequence of str
        Measures to carry on both sides.
    how : {'outer', 'inner', 'left'}
        Which cells are kept. If 'outer', all: a cell on one side only gets 0 on the
        other side, or null for ``min_<x>`` and ``max_<x>``. If 'inner', the cells
        on both sides. If 'left', the cells of the compared level.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per level, reference and cell of `keys`:

        - the `along` axes: the compared level;
        - ``<along>_ref``: its reference level;
        - the `keys` columns;
        - the `measures` at the level;
        - ``<measure>_ref``: the same measures at the reference.

    Examples
    --------
    >>> binstats.pair(h, along="date", ref=pd.DateOffset(years=1), keys="delay")
    >>> binstats.pair(h, along="date", ref="pooled", measures=["count", "sum_delay"])
    """
    columns = keys_of(frame_of(h).collect_schema().names(), keys)
    out = _sides(h, along, ref, columns, list(measures), how)
    return cast("IntoFrameT", out)


def _level(along: str | Sequence[str]) -> list[str]:
    """Return the columns of a compared level: ``along`` and ``<along>_ref``."""
    axes = [along] if isinstance(along, str) else list(along)
    return [*axes, *(f"{a}_ref" for a in axes)]


def _level_arrays(
    p: pd.DataFrame,
    axis: str,
    level: list[str],
    weight: str,
    spread: str,
    tail: str | None,
) -> _dense.Dense:
    """Return the bins of each level of ``p`` as a ``_dense.Dense``."""
    d, _, _, lo, hi = _bins(nw.from_native(p), axis, level, weight, spread, tail)
    bins = _pandas(d.select(*level, lo, hi, "_w").to_native())
    return _dense.dense(bins, level, lo, hi, ["_w"])


def _chunks(n: int, width: int) -> list[slice]:
    """Return slices of ``n`` rows, each with at most ``_dense.CHUNK_CELLS`` cells."""
    step = max(_dense.CHUNK_CELLS // max(width, 1), 1)
    return [slice(start, start + step) for start in range(0, max(n, 1), step)]


def _finite_edges(dz: _dense.Dense, rows: np.ndarray) -> np.ndarray:
    """Return the edges of the groups ``rows``, one row each; NaN where not finite."""
    shared = dz.lo.shape[0] == 1  # one row for every group
    rows = np.zeros_like(rows) if shared else rows
    edges = np.concatenate([dz.lo[rows], dz.hi[rows]], axis=1)
    return np.where(np.isfinite(edges), edges, np.nan)


def _padded(x: np.ndarray) -> np.ndarray:
    """Return sorted points with trailing NaN replaced by each row's last point."""
    last = np.nanmax(np.where(np.isnan(x), -np.inf, x), axis=1, keepdims=True)
    return np.where(np.isnan(x), last, x)


def _pair_rows(
    dz: _dense.Dense, pairs: pd.DataFrame, along: list[str], by_keys: list[str]
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return the pairs per group of ``by`` on both sides, and their rows in ``dz``."""
    targets = [f"{a}_ref" for a in along]
    index = dz.groups.assign(_i=np.arange(len(dz.groups)))
    out = pairs.merge(index, on=along)
    renamed = {**dict(zip(along, targets, strict=True)), "_i": "_j"}
    out = out.merge(index.rename(columns=renamed), on=[*targets, *by_keys])
    return out[[*along, *targets, *by_keys]], out["_i"].to_numpy(), out["_j"].to_numpy()


@output(sort=True)
def distance(
    h: IntoFrameT,
    axis: str,
    *,
    along: str | Sequence[str],
    ref: Ref,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return distances between the distributions of `axis` at level and reference.

    Three distances, each answering a different question: how far apart the
    cumulative shares are at worst, how far values have to move, and how often a
    value at the level exceeds one at the reference.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    along : str or sequence of str
        Axis or axes whose levels are compared, e.g. ``"date"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, ``"pooled"`` (all levels) or
        ``"others"`` (all other levels). With several axes in `along`, a dict from
        each axis to its reference.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"group"``; the other axes are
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
        (``min_<axis>``, ``max_<axis>``). If None, it stays open.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per level of `along`, reference and group
        of `by`:

        - ``<along>_ref``: the reference level;
        - ``ks``: the Kolmogorov-Smirnov distance, the largest absolute gap between the
          two cumulative distributions;
        - ``wasserstein``: the area between the two cumulative distributions, in units
          of `axis`; null if the open outer bins differ;
        - ``auc``: the probability that a value at the level exceeds a value at the
          reference, ties counted as half; 0.5 means no shift.

    Notes
    -----
    The distances are exact when the weight is spread uniformly within each bin.
    The two sides may have different bin edges: the cumulative distributions are
    compared at the union of both sides' finite edges.
    """
    along_axes = [along] if isinstance(along, str) else list(along)
    refs = _references(along_axes, ref)
    columns = frame_of(h).collect_schema().names()
    _check_along(columns, along_axes)
    by_keys = keys_of(columns, by)
    owners = {c: a for a, cols in axes_of(columns).items() for c in cols}
    kept = dict.fromkeys([*along_axes, *(owners[c] for c in by_keys), axis])
    p = _pandas(project(h, *kept))
    p, refs, decode = _pooled_levels(p, along_axes, refs)
    lo, hi = interval(p.columns, axis)
    p = p.dropna(subset=[lo, hi])
    pairs = _pairs(p, along_axes, refs)
    targets = [f"{a}_ref" for a in along_axes]
    level = [*along_axes, *by_keys]
    pair = [*along_axes, *targets, *by_keys]
    columns_out = [*pair, "ks", "wasserstein", "auc"]

    dz = _level_arrays(p, axis, level, weight, spread, tail)
    w = dz.arrays["_w"]
    both, i, j = _pair_rows(dz, pairs, along_axes, by_keys)
    if dz.lo.shape[0] == 1:  # one grid: every pair at the grid's finite edges
        edges = np.unique(np.concatenate([dz.lo, dz.hi]))
        edges = edges[np.isfinite(edges)]
        f = _dense.cdfs(dz, w, np.broadcast_to(edges, (len(w), len(edges))))
        ks, wasserstein, auc = _dense.distances(edges, f[i], f[j])
    else:  # every pair at the union of both sides' finite edges, in chunks
        parts = []
        for c in _chunks(len(i), 4 * dz.lo.shape[1]):
            x = np.sort(
                np.concatenate(
                    [_finite_edges(dz, i[c]), _finite_edges(dz, j[c])], axis=1
                ),
                axis=1,
            )
            x = _padded(x)
            f = _dense.cdfs(_dense.take(dz, i[c]), w[i[c]], x)
            g = _dense.cdfs(_dense.take(dz, j[c]), w[j[c]], x)
            parts.append(_dense.distances(x, f, g))
        ks, wasserstein, auc = (np.concatenate(v) for v in zip(*parts, strict=True))
    out = both.reset_index(drop=True).assign(ks=ks, wasserstein=wasserstein, auc=auc)
    return decode(out[columns_out])


@output(sort=True)
def divergence(
    h: IntoFrameT,
    axis: str,
    *,
    along: str | Sequence[str],
    ref: Ref,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
) -> IntoFrameT:
    """Return divergences between the bin shares of `axis` at level and reference.

    Each divergence compares the share of weight in each bin at the level with that
    at the reference. Both sides need the same grid; a bin empty on one side is fine.

    A divergence is null where one side has no weight.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    along : str or sequence of str
        Axis or axes whose levels are compared, e.g. ``"date"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, ``"pooled"`` (all levels) or
        ``"others"`` (all other levels). With several axes in `along`, a dict from
        each axis to its reference.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"group"``; the other axes are
        added up. If None, all cells form one group.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per level of `along`, reference and group
        of `by`:

        - ``<along>_ref``: the reference level;
        - ``tv``: the total variation, the share of weight that would have to move;
        - ``hellinger``: the Hellinger distance;
        - ``js``: the Jensen-Shannon divergence, with the natural logarithm;
        - ``kl``: the Kullback-Leibler divergence of the level from the reference;
          infinite where a bin has weight at the level but none at the reference.

    Notes
    -----
    With ``p`` the bin shares at the level and ``q`` those at the reference, and
    ``m = (p + q) / 2``:

    - ``tv = sum |p - q| / 2``;
    - ``hellinger = sqrt(sum (sqrt(p) - sqrt(q))**2 / 2)``;
    - ``js = (sum p log(p / m) + sum q log(q / m)) / 2``;
    - ``kl = sum p log(p / q)``.

    A bin present on one side only has share 0 on the other. Rows without a bin of
    `axis` are left out. The divergences grow with finer bins, so they can be
    compared only on the same grid.
    """
    columns = frame_of(h).collect_schema().names()
    lo, hi = interval(columns, axis)
    by_keys = keys_of(columns, by)
    # rows without a bin are no bin of the distribution
    h = frame_of(h).filter(~nw.col(lo).is_null()).to_native()
    w = _sides(h, along, ref, [*by_keys, lo, hi], [weight])
    pair = [*_level(along), *by_keys]
    groups = w.groupby(pair, dropna=False, sort=True)
    total_p = groups[weight].transform("sum")
    total_q = groups[f"{weight}_ref"].transform("sum")
    p, q = w[weight] / total_p, w[f"{weight}_ref"] / total_q
    m = (p + q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = w[pair].assign(
            tv=np.abs(p - q) / 2,
            hellinger=(np.sqrt(p) - np.sqrt(q)) ** 2 / 2,
            js=(
                np.where(p > 0, p * np.log(p / m), 0.0)
                + np.where(q > 0, q * np.log(q / m), 0.0)
            )
            / 2,
            kl=np.where(p > 0, p * np.log(p / q), 0.0),
            _empty=((total_p <= 0) | (total_q <= 0)).astype(int),
        )
    out = terms.groupby(pair, dropna=False, sort=True).sum().reset_index()
    out["hellinger"] = np.sqrt(out["hellinger"])
    empty = out.pop("_empty") > 0  # a side without weight has no distribution
    out.loc[empty, ["tv", "hellinger", "js", "kl"]] = np.nan
    return out[[*pair, "tv", "hellinger", "js", "kl"]]


@output(sort=True)
def polarization(
    h: IntoFrameT,
    axis: str,
    *,
    along: str | Sequence[str],
    ref: Ref,
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Return the median-adjusted relative polarization against the reference level.

    Polarization measures whether the distribution of `axis` has moved out to the
    tails or in to the centre, compared with the reference, after removing any shift
    of the median.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    along : str or sequence of str
        Axis or axes whose levels are compared, e.g. ``"date"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, ``"pooled"`` (all levels) or
        ``"others"`` (all other levels). With several axes in `along`, a dict from
        each axis to its reference.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"group"``; the other axes are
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
        (``min_<axis>``, ``max_<axis>``). If None, it stays open.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per level of `along`, reference and group
        of `by`:

        - ``<along>_ref``: the reference level;
        - ``mrp``: the median relative polarization; 0 for the same shape, positive when
          the level puts more weight in the tails than the reference (measured in the
          reference's quantile ranks), negative when it puts more in the centre;
        - ``lrp``: the lower half, the polarization below the median;
        - ``urp``: the upper half, above the median; ``mrp = (lrp + urp) / 2``.

    Notes
    -----
    Handcock and Morris (1998): the distribution at the level is shifted so that its
    median equals that of the reference. Its values are then expressed as quantile
    ranks of the reference distribution (the relative distribution). The result is
    exact for the binned distributions; the bins of the two sides may differ. A value
    outside the reference's range has rank 0 or 1.
    """
    along_axes = [along] if isinstance(along, str) else list(along)
    refs = _references(along_axes, ref)
    columns = frame_of(h).collect_schema().names()
    _check_along(columns, along_axes)
    by_keys = keys_of(columns, by)
    owners = {c: a for a, cols in axes_of(columns).items() for c in cols}
    p = _pandas(
        project(h, *dict.fromkeys([*along_axes, *(owners[c] for c in by_keys), axis]))
    )
    p, refs, decode = _pooled_levels(p, along_axes, refs)
    lo, hi = interval(p.columns, axis)
    p = p.dropna(subset=[lo, hi])
    level = [*along_axes, *by_keys]
    pairs = _pairs(p, along_axes, refs)
    dz = _level_arrays(p, axis, level, weight, spread, tail)
    w = dz.arrays["_w"]
    m, _ = _dense.median_mad(dz, w)
    both, i, j = _pair_rows(dz, pairs, along_axes, by_keys)
    parts = []
    for c in _chunks(len(i), 4 * dz.lo.shape[1]):
        shift = (m[i[c]] - m[j[c]])[:, None]  # to the reference's median
        # the finite edges of both sides, the level's moved with its median
        own = _finite_edges(dz, i[c]) - shift
        edges = np.concatenate([_finite_edges(dz, j[c]), own], axis=1)
        edges = _padded(np.sort(edges, axis=1))
        q = _dense.cdfs(_dense.take(dz, j[c]), w[j[c]], edges)
        shifted = edges + shift
        r = _dense.cdfs(_dense.take(dz, i[c]), w[i[c]], shifted)
        ends = np.zeros((len(i[c]), 1))
        q = np.concatenate([ends, q, ends + 1], axis=1)
        r = np.concatenate([ends, r, ends + 1], axis=1)
        parts.append(_dense.relative_polarization(q, r))
    mrp, lrp, urp = (np.concatenate(v) for v in zip(*parts, strict=True))
    out = both.reset_index(drop=True).assign(mrp=mrp, lrp=lrp, urp=urp)
    return decode(out)
