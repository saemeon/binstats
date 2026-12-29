"""Split a difference between two levels of an axis into additive parts.

Growth contributions; composition and structure of a mean, quantile or variance.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd

from ._axes import axes as axes_of
from ._axes import interval
from ._axes import keys as keys_of
from ._native import frame_of, output
from .comparison import (
    _level,
    _pairs,
    _pandas,
    _pooled_levels,
    _references,
    _sides,
    _with_value,
)
from .ops import project
from .representations import cdf, quantile
from .stats import _inequality_sums
from .stats import total as total_of

if TYPE_CHECKING:
    import datetime
    from collections.abc import Callable

    from narwhals.typing import IntoFrameT

    from ._axes import Ref


@output(sort=True)
def decompose_growth(
    h: IntoFrameT,
    measure: str,
    *,
    along: str | Sequence[str],
    ref: Ref,
    group: str | Sequence[str],
    by: str | Sequence[str] | None = None,
    how: Literal["left", "right", "inner", "outer"] = "outer",
    since: str | datetime.date | np.datetime64 | None = None,
) -> IntoFrameT:
    """Split the growth of a total into the contributions of groups.

    For each level of `along`, the growth of the total `measure` against its reference
    is split into one contribution per group. The contributions add up to the growth
    of the total. With `since`, the yearly (or other) links are chained, so that the
    contributions add up to the growth since a base date.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    measure : str
        Measure whose total grows, e.g. ``count``; it must add up over cells.
    along : str or sequence of str
        Axis or axes whose levels are compared, e.g. ``"date"``, the ``"side"`` of
        a paired panel, or ``["date", "group"]``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, ``"pooled"`` (all levels) or
        ``"others"`` (all other levels). With several axes in `along`, a dict from
        each axis to its reference, e.g.
        ``{"date": pd.DateOffset(months=12), "group": "a"}``.
    group : str or sequence of str
        Axis or axes of the groups the total is split into.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"group"``; the other axes are
        added up. If None, all cells form one group.
        Each group is compared on its own.
    how : {'outer', 'inner', 'left'}
        Which cells are kept. If 'outer', all cells; a cell found on one side only
        counts as 0 on the other. If 'inner', only the cells found on both sides.
        If 'left', the cells of the compared level.
    since : time, optional
        Base date from which the links are chained. Needs a single time axis as
        `along` and a ``pd.DateOffset`` as `ref` (the length of a link). If None,
        the links are not chained.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per level, group of `by` and group of
        `group`:

        - the `along` columns and ``<along>_ref``: the level and its reference;
        - the `by` and `group` columns;
        - ``<measure>``, ``<measure>_ref``: the group's measure at the level and at the
          reference;
        - ``contribution``: the group's contribution to the growth of the total.

        With `since`, ``<along>_ref`` is the base date and there are no ``<measure>``
        columns.

    Notes
    -----
    Per group, with sums taken over the groups of a level::

        contribution = (m - m_ref) / sum(m_ref)

    These are contributions to percent change with unit prices, as in the national
    accounts.

    With `since`, the contributions of each link are weighted by the growth of the
    total from the base up to the start of that link, as for chained
    national-accounts and HICP contributions. A missing link ends the chain.

    Examples
    --------
    >>> year = pd.DateOffset(months=12)
    >>> binstats.decompose_growth(h, "count", along="date", ref=year, group="distance")
    >>> binstats.decompose_growth(
    ...     h, "count", along="date", ref=year, group="distance", since="2019-01-01"
    ... )
    """
    columns = frame_of(h).collect_schema().names()
    by_keys, group_keys = keys_of(columns, by), keys_of(columns, group)
    w = _sides(h, along, ref, [*by_keys, *group_keys], [measure], how)
    level = [*_level(along), *by_keys]
    total_ref = w.groupby(level, dropna=False)[f"{measure}_ref"].transform("sum")
    w["contribution"] = (w[measure] - w[f"{measure}_ref"]) / total_ref
    out = w[[*level, *group_keys, measure, f"{measure}_ref", "contribution"]]
    if since is None:
        return out
    if not isinstance(along, str) or not isinstance(ref, pd.DateOffset):
        msg = (
            "since chains links along one time axis: "
            "along one axis, ref a pd.DateOffset"
        )
        raise ValueError(msg)
    chained = _chain(out, group_keys, base=since, step=ref, at=along, by=by_keys)
    return cast("IntoFrameT", chained)


@output(sort=True)
def decompose_mean(
    h: IntoFrameT,
    value: str,
    *,
    along: str | Sequence[str],
    ref: Ref,
    group: str | Sequence[str],
    by: str | Sequence[str] | None = None,
    how: Literal["left", "right", "inner", "outer"] = "outer",
) -> IntoFrameT:
    """Split the difference of a mean into composition and structure.

    The mean of `value` differs between a level of `along` and its reference. One
    part comes from a change in the mix of the groups (composition), the other from
    changes of the group means (structure). Summed over the groups, the two parts
    add up to the difference of the overall means.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    value : str
        Variable whose mean is split, e.g. ``"delay"``; needs ``count`` and
        ``sum_<value>``.
    along : str or sequence of str
        Axis or axes whose levels are compared, e.g. ``"date"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, ``"pooled"`` (all levels) or
        ``"others"`` (all other levels). With several axes in `along`, a dict from
        each axis to its reference.
    group : str or sequence of str
        Axis or axes of the groups whose mix and means are separated.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"group"``; the other axes are
        added up. If None, all cells form one group.
        Each group is compared on its own.
    how : {'outer', 'inner', 'left'}
        Which cells are kept. If 'outer', all cells; a cell found on one side only
        counts as 0 on the other. If 'inner', only the cells found on both sides.
        If 'left', the cells of the compared level.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per level, group of `by` and group of
        `group`:

        - the `along` columns and ``<along>_ref``: the level and its reference;
        - the `by` and `group` columns;
        - ``share``, ``share_ref``: the group's share of ``count`` on each side;
        - ``mean``, ``mean_ref``: the group's mean of `value` on each side;
        - ``composition``, ``structure``: the two parts;
        - ``difference``: their sum.

    Notes
    -----
    The mean of a group is ``sum_<value> / count``; its share is its share of
    ``count``. With averages of the two sides (Kitagawa 1955), per group::

        composition = (share - share_ref) * (mean_avg - overall_avg)
        structure   = share_avg * (mean - mean_ref)
        difference  = composition + structure

    Summed over the groups, ``difference`` equals the difference of the overall
    means exactly. Only the sum of ``composition`` is identified; per group it is
    measured relative to the overall mean. A group found on one side only has share
    0 and the same mean on the other side, so it adds to composition only.

    Examples
    --------
    >>> year = pd.DateOffset(months=12)
    >>> binstats.decompose_mean(h, "delay", along="date", ref=year, group="distance")
    """
    columns = frame_of(h).collect_schema().names()
    by_keys, group_keys = keys_of(columns, by), keys_of(columns, group)
    total = f"sum_{value}"
    h = _with_value(h, value)
    w = _sides(h, along, ref, [*by_keys, *group_keys], ["count", total], how)
    level = [*_level(along), *by_keys]
    for end in ("", "_ref"):
        n = w[f"count{end}"]
        w[f"share{end}"] = n / n.groupby([w[k] for k in level], dropna=False).transform(
            "sum"
        )
        w[f"mean{end}"] = (w[f"{total}{end}"] / n).where(n > 0)
    w["mean"] = w["mean"].fillna(w["mean_ref"])
    w["mean_ref"] = w["mean_ref"].fillna(w["mean"])
    overall = (w["share"] * w["mean"]).groupby([w[k] for k in level], dropna=False)
    overall_ref = (w["share_ref"] * w["mean_ref"]).groupby(
        [w[k] for k in level], dropna=False
    )
    overall_avg = (overall.transform("sum") + overall_ref.transform("sum")) / 2
    mean_avg = (w["mean"] + w["mean_ref"]) / 2
    w["composition"] = (w["share"] - w["share_ref"]) * (mean_avg - overall_avg)
    w["structure"] = (w["share"] + w["share_ref"]) / 2 * (w["mean"] - w["mean_ref"])
    w["difference"] = w["composition"] + w["structure"]
    parts = ["share", "share_ref", "mean", "mean_ref", "composition", "structure"]
    return w[[*level, *group_keys, *parts, "difference"]]


@output(sort=True)
def decompose_quantile(
    h: IntoFrameT,
    axis: str,
    q: float | Sequence[float] = 0.5,
    *,
    along: str | Sequence[str],
    ref: Ref,
    group: str | Sequence[str],
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    spread: str = "uniform",
    tail: str | None = None,
) -> IntoFrameT:
    """Split the difference of a quantile into composition and structure.

    The quantile of `axis` differs between a level of `along` and its reference. One
    part comes from a change in the mix of the groups (composition), the other from
    changes of the distributions within the groups (structure). Summed over the
    groups, the two parts add up to the difference of the quantiles, in units of
    `axis`.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    q : float or sequence of float
        Quantile level or levels, in (0, 1]. Several levels (e.g. 0.1, 0.5, 0.9)
        add the column ``q``.
    along : str or sequence of str
        Axis or axes whose levels are compared, e.g. ``"date"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, ``"pooled"`` (all levels) or
        ``"others"`` (all other levels). With several axes in `along`, a dict from
        each axis to its reference.
    group : str or sequence of str
        Axis or axes of the groups whose mix and distributions are separated.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"group"``; the other axes are
        added up. If None, all cells form one group.
        Each group is compared on its own.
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
        In the library of `h`. One row per level, group of `by` and group of
        `group`:

        - ``q``: the quantile level, with several levels;
        - the `along` columns and ``<along>_ref``: the level and its reference;
        - the `by` and `group` columns;
        - ``share``, ``share_ref``: the group's share of the weight on each side;
        - ``composition``, ``structure``: the two parts;
        - ``difference``: their sum.

    Notes
    -----
    Daly, Hobijn & Wiles (2012). Let ``j`` and ``g`` be a group's shares on the
    reference and the compared side (``share_ref``, ``share``), F and G its
    distribution functions on the reference and the compared side, and ``w0`` and
    ``w1`` the overall quantiles of the two sides. Per group::

        structure   = j * (F(w0) - G(w0)) + g * (F(w1) - G(w1))
        composition = (F(w1) - q + G(w0) - q) * (j - g)

    These terms are shares of the distribution. They are turned into units of
    `axis` with the secant density between ``w0`` and ``w1`` (exact on binned data;
    the density at ``w0`` if the two quantiles coincide). Summed over the groups,
    ``difference`` equals ``w1 - w0`` exactly, with no counterfactual distribution
    and no ordering of factors.

    A group found on one side only has share 0 and the same distribution on the
    other side; its composition term is the entry or exit term of Daly, Hobijn &
    Wiles. As for the mean, only the sum of ``composition`` is identified.

    Examples
    --------
    >>> year = pd.DateOffset(months=12)
    >>> binstats.decompose_quantile(h, "delay", along="date", ref=year, group="distance")
    >>> binstats.decompose_quantile(
    ...     h, "delay", [0.1, 0.5, 0.9], along="date", ref=year, group="distance"
    ... )
    """
    along_axes = [along] if isinstance(along, str) else list(along)
    refs = _references(along_axes, ref)
    columns = frame_of(h).collect_schema().names()
    by_keys, group_keys = keys_of(columns, by), keys_of(columns, group)
    owners = {c: a for a, cols in axes_of(columns).items() for c in cols}
    level = [*along_axes, *by_keys]
    targets = [f"{a}_ref" for a in along_axes]
    kept = [*level, *(owners[c] for c in group_keys), axis]
    p = _pandas(project(h, *dict.fromkeys(owners.get(a, a) for a in kept)))
    if np.ndim(q) > 0:
        split = [
            decompose_quantile(
                p,  # one projection for every level
                axis,
                float(level),
                along=along,
                ref=ref,
                group=group,
                by=by,
                weight=weight,
                spread=spread,
                tail=tail,
            ).assign(q=float(level))
            for level in cast("Sequence[float]", q)
        ]
        out = pd.concat(split, ignore_index=True)
        return out[["q", *(c for c in out.columns if c != "q")]]
    p, refs, decode = _pooled_levels(p, along_axes, refs)

    # the quantiles of the two sides, per pair of levels
    pairs = _pairs(p, along_axes, refs)
    kw = {"weight": weight, "spread": spread, "tail": tail}
    value = quantile(p, axis, q, by=level, **kw)
    w = pairs.merge(value.rename(columns={"value": "w1"}), on=along_axes)
    as_ref = {"value": "w0", **dict(zip(along_axes, targets, strict=True))}
    w = w.merge(value.rename(columns=as_ref), on=[*targets, *by_keys])
    w = w.dropna(subset=["w0", "w1"])

    # each group's share and distribution function at both quantiles (and just
    # around w0, for the density when the quantiles coincide)
    eps = 1e-9
    points = {
        "w0": ("w0", 0.0),
        "w1": ("w1", 0.0),
        "lo": ("w0", -eps),
        "hi": ("w0", eps),
    }
    at = pd.concat(
        [
            w[[*cols, *by_keys]]
            .set_axis([*along_axes, *by_keys], axis=1)
            .assign(**{axis: w[base] + shift})
            for cols in (along_axes, targets)
            for base, shift in points.values()
        ]
    ).drop_duplicates()
    groups = [*level, *group_keys]
    dist = cdf(p, axis, at, by=groups, **kw).merge(
        total_of(p, axis, by=groups, weight=weight), on=groups
    )
    dist["F"] = dist["cdf"] / dist["total"]
    dist["share"] = dist["total"] / dist.groupby([*level, axis], dropna=False)[
        "total"
    ].transform("sum")

    def at_points(cols: list[str], end: str) -> pd.DataFrame:
        """Return the share and F of one side at the four points, per pair and group."""
        named = dist.rename(columns=dict(zip(along_axes, cols, strict=True)))
        frames = [
            w[[*along_axes, *targets, *by_keys]]
            .assign(**{axis: w[base] + shift})
            .merge(named, on=[*cols, *by_keys, axis])
            .assign(point=name)
            for name, (base, shift) in points.items()
        ]
        # unstack, not pivot_table: rows with a null key or only null F are kept
        index = [*along_axes, *targets, *by_keys, *group_keys]
        f = pd.concat(frames).groupby([*index, "point"], dropna=False)["F"].first()
        side = f.unstack("point")  # noqa: PD010
        side.columns = [f"F{end}_{c}" for c in side.columns]
        share = pd.concat(frames).groupby(index, dropna=False)["share"].first()
        return side.assign(**{f"share{end}": share})

    t = at_points(along_axes, "").join(at_points(targets, "_ref"), how="outer")
    for name in points:  # a group on one side only: share 0, the same distribution
        t[f"F_{name}"] = t[f"F_{name}"].fillna(t[f"F_ref_{name}"])
        t[f"F_ref_{name}"] = t[f"F_ref_{name}"].fillna(t[f"F_{name}"])
    g, j = t["share"].fillna(0.0), t["share_ref"].fillna(0.0)
    structure = j * (t["F_ref_w0"] - t["F_w0"]) + g * (t["F_ref_w1"] - t["F_w1"])
    composition = (t["F_ref_w1"] - q + t["F_w0"] - q) * (j - g)

    # into units of the axis: the secant density between w0 and w1, exact on bins
    pair = [*along_axes, *targets, *by_keys]
    total = (structure + composition).groupby(level=pair, dropna=False).transform("sum")
    density = (j * (t["F_ref_hi"] - t["F_ref_lo"]) + g * (t["F_hi"] - t["F_lo"])) / (
        2 * eps
    )
    # a merge, not a join on the index: it matches null keys
    step = t.index.to_frame(index=False).merge(
        w[[*pair, "w0", "w1"]], on=pair, how="left"
    )
    step.index = t.index
    scale = ((step["w1"] - step["w0"]) / total).where(
        total.abs() > 0, 1 / density.groupby(level=pair, dropna=False).transform("sum")
    )
    out = pd.DataFrame(
        {
            "share": g,
            "share_ref": j,
            "composition": composition * scale,
            "structure": structure * scale,
        }
    )
    out["difference"] = out["composition"] + out["structure"]
    return decode(out.reset_index())


@output(sort=True)
def decompose_variance(
    h: IntoFrameT,
    value: str,
    *,
    along: str | Sequence[str],
    ref: Ref,
    group: str | Sequence[str],
    by: str | Sequence[str] | None = None,
    how: Literal["left", "right", "inner", "outer"] = "outer",
) -> IntoFrameT:
    """Split the difference of a variance into within and between parts.

    The variance of `value` is the variance within the groups plus the variance of
    the group means. Its difference between a level of `along` and its reference is
    split into a change of the mix of the groups weighting the within variance
    (within composition), changes of the variance within the groups (within
    structure) and changes of the spread of the group means (between). Summed over
    the groups, the three parts add up to the difference of the overall variances.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    value : str
        Variable whose variance is split, e.g. ``"delay"``; needs ``count``,
        ``sum_<value>`` and ``sum_<value>_sq``.
    along : str or sequence of str
        Axis or axes whose levels are compared, e.g. ``"date"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, ``"pooled"`` (all levels) or
        ``"others"`` (all other levels). With several axes in `along`, a dict from
        each axis to its reference.
    group : str or sequence of str
        Axis or axes of the groups whose mix and values are separated.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"group"``; the other axes are
        added up. If None, all cells form one group.
        Each group is compared on its own.
    how : {'outer', 'inner', 'left'}
        Which cells are kept. If 'outer', all cells; a cell found on one side only
        counts as 0 on the other. If 'inner', only the cells found on both sides.
        If 'left', the cells of the compared level.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per level, group of `by` and group of
        `group`:

        - the `along` columns and ``<along>_ref``: the level and its reference;
        - the `by` and `group` columns;
        - ``share``, ``share_ref``: the group's share of ``count`` on each side;
        - ``mean``, ``mean_ref``: the group's mean of `value` on each side;
        - ``variance``, ``variance_ref``: the group's variance on each side;
        - ``within_composition``, ``within_structure``, ``between``: the three parts;
        - ``difference``: their sum.

    Notes
    -----
    By the law of total variance, the variance is the share-weighted variance within
    the groups plus the variance of the group means around the overall mean. With
    averages of the two sides, per group::

        within_composition = (share - share_ref) * variance_avg
        within_structure   = share_avg * (variance - variance_ref)
        between            = share * (mean - overall)**2 - (same, reference)
        difference         = within_composition + within_structure + between

    Summed over the groups, ``difference`` equals the difference of the overall
    (population) variances exactly. A group found on one side only has share 0 and
    the same mean and variance on the other side.
    """
    columns = frame_of(h).collect_schema().names()
    by_keys, group_keys = keys_of(columns, by), keys_of(columns, group)
    total, squares = f"sum_{value}", f"sum_{value}_sq"
    w = _sides(
        _with_value(h, value),
        along,
        ref,
        [*by_keys, *group_keys],
        ["count", total, squares],
        how,
    )
    level = [*_level(along), *by_keys]
    keys = [w[k] for k in level]
    for end in ("", "_ref"):
        n = w[f"count{end}"]
        w[f"share{end}"] = n / n.groupby(keys, dropna=False).transform("sum")
        w[f"mean{end}"] = (w[f"{total}{end}"] / n).where(n > 0)
        w[f"variance{end}"] = (w[f"{squares}{end}"] / n).where(n > 0) - w[
            f"mean{end}"
        ] ** 2
    for x in ("mean", "variance"):  # a group on one side only
        w[x] = w[x].fillna(w[f"{x}_ref"])
        w[f"{x}_ref"] = w[f"{x}_ref"].fillna(w[x])
    between = {}
    for end in ("", "_ref"):
        weighted = (w[f"share{end}"] * w[f"mean{end}"]).groupby(keys, dropna=False)
        overall = weighted.transform("sum")
        between[end] = w[f"share{end}"] * (w[f"mean{end}"] - overall) ** 2
    w["within_composition"] = (
        (w["share"] - w["share_ref"]) * (w["variance"] + w["variance_ref"]) / 2
    )
    w["within_structure"] = (
        (w["share"] + w["share_ref"]) / 2 * (w["variance"] - w["variance_ref"])
    )
    w["between"] = between[""] - between["_ref"]
    parts = ["within_composition", "within_structure", "between"]
    w["difference"] = w[parts].sum(axis=1)
    sides = ["share", "share_ref", "mean", "mean_ref", "variance", "variance_ref"]
    return w[[*level, *group_keys, *sides, *parts, "difference"]]


def _chain(
    contributions: pd.DataFrame,
    group: list[str],
    *,
    base: str | datetime.date | np.datetime64,
    step: pd.DateOffset,
    at: str,
    by: list[str],
) -> pd.DataFrame:
    """Chain the links of length ``step`` into contributions since ``base``."""
    group_keys, by_keys = group, by
    c = contributions[[*by_keys, at, *group_keys, "contribution"]]
    out = []
    parts = c.groupby(by_keys, dropna=False) if by_keys else [((), c)]
    for _, part in parts:
        # keyed by Timestamp: date levels compare unequal to Timestamps
        links = {pd.Timestamp(k): v for k, v in part.groupby(at)}
        index, since, end = 1.0, None, pd.Timestamp(base) + step
        while end in links:
            link = links[end].set_index(group_keys)["contribution"]
            weighted = index * link
            since = weighted if since is None else since.add(weighted, fill_value=0.0)
            index *= 1 + link.sum()
            row = since.rename("contribution").reset_index().assign(**{at: end})
            for k in by_keys:
                row[k] = part[k].iloc[0]
            out.append(row)
            end += step
    columns = [*by_keys, at, f"{at}_ref", *group_keys, "contribution"]
    if not out:
        return pd.DataFrame(columns=columns)
    chained = pd.concat(out, ignore_index=True).assign(
        **{f"{at}_ref": pd.Timestamp(base)}
    )
    return chained[columns]


def _nested_shares(
    w: pd.DataFrame, level: list[str], nested: list[list[str]], groups: Sequence[str]
) -> dict[str, dict[str, pd.Series]]:
    """Return the share of each grouping within the one before, per side."""
    factors: dict[str, dict[str, pd.Series]] = {}
    for end in ("", "_ref"):
        n = w[f"count{end}"]
        prefix = list(level)
        parent = n.groupby([w[k] for k in prefix], dropna=False).transform("sum")
        for g, keys in zip(groups, nested, strict=True):
            prefix += keys
            here = n.groupby([w[k] for k in prefix], dropna=False).transform("sum")
            factors.setdefault(g, {})[end] = (here / parent).where(parent > 0)
            parent = here
    return factors


def _shapley(
    factors: dict[str, dict[str, pd.Series]],
    statistic: Callable[[frozenset[str]], pd.Series],
) -> dict[str, pd.Series]:
    """Return the Shapley value of each factor for the change of ``statistic``.

    ``statistic`` maps the set of factors taken from the compared side (the others
    from the reference side) to a series per level. A factor undefined on one side
    (0/0) takes the value of the other side.
    """
    for sides in factors.values():
        sides[""], sides["_ref"] = (
            sides[""].fillna(sides["_ref"]),
            sides["_ref"].fillna(sides[""]),
        )
    names = list(factors)
    k = len(names)
    cache: dict[frozenset, pd.Series] = {}  # each subset is evaluated once

    def at(subset: frozenset) -> pd.Series:
        if subset not in cache:
            cache[subset] = statistic(subset)
        return cache[subset]

    values = {}
    for f in names:
        others = [g for g in names if g != f]
        value_f: Any = 0.0
        for size in range(k):
            weight = (
                math.factorial(size) * math.factorial(k - size - 1) / math.factorial(k)
            )
            for subset in itertools.combinations(others, size):
                s = frozenset(subset)
                value_f = value_f + weight * (at(s | {f}) - at(s))
        values[f] = value_f
    return values


def _switched(
    factors: dict[str, dict[str, pd.Series]], switched: frozenset
) -> pd.Series:
    """Multiply the factors, taking those in ``switched`` from the compared side."""
    product: Any = 1.0
    for f, sides in factors.items():
        product = product * sides["" if f in switched else "_ref"]
    return product.fillna(0.0)


@output(sort=True)
def decompose_mean_shapley(
    h: IntoFrameT,
    value: str,
    *,
    along: str | Sequence[str],
    ref: Ref,
    groups: str | Sequence[str],
    by: str | Sequence[str] | None = None,
) -> IntoFrameT:
    """Split the difference of a mean over several groupings at once.

    The mean of `value` is built from factors: the mix of the first grouping, the mix
    of the second within the first, and so on, and the cell means. The difference
    between a level of `along` and its reference is split into one part per factor.
    The parts add up to the difference of the means. The order of `groups` matters:
    region, then line within region, differs from the reverse.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    value : str
        Variable whose mean is split, e.g. ``"delay"``; needs ``count`` and
        ``sum_<value>``.
    along : str or sequence of str
        Axis or axes whose levels are compared, e.g. ``"date"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, ``"pooled"`` (all levels) or
        ``"others"`` (all other levels). With several axes in `along`, a dict from
        each axis to its reference.
    groups : sequence of str
        Groupings, outermost first, e.g. ``["region", "line"]``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"group"``; the other axes are
        added up. If None, all cells form one group.
        Each group is compared on its own.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per level and group of `by`:

        - the `along` columns and ``<along>_ref``: the level and its reference;
        - the `by` columns;
        - ``composition_<grouping>``: the part of the mix of that grouping, given the
          groupings before it;
        - ``structure``: the part of the cell means;
        - ``difference``: their sum.

    Notes
    -----
    The mean is a sum over cells of a product of factors: the share of the first
    grouping, the share of the second within the first, and so on, times the cell
    mean. Each factor gets its Shapley value: its average contribution over all
    orders in which the factors are switched from the reference side to the compared
    side (Das Gupta's standardization). The values add up to the difference
    exactly. With a single grouping, the parts equal the totals of
    :func:`decompose_mean`.
    """
    groups = [groups] if isinstance(groups, str) else list(groups)
    columns = frame_of(h).collect_schema().names()
    by_keys = keys_of(columns, by)
    nested = [keys_of(columns, g) for g in groups]
    cells = [c for keys in nested for c in keys]
    total = f"sum_{value}"
    w = _sides(_with_value(h, value), along, ref, [*by_keys, *cells], ["count", total])
    level = [*_level(along), *by_keys]
    factors = _nested_shares(w, level, nested, groups)
    factors["structure"] = {
        end: (w[f"{total}{end}"] / w[f"count{end}"]).where(w[f"count{end}"] > 0)
        for end in ("", "_ref")
    }
    keys = [w[k] for k in level]

    def mean(switched: frozenset) -> pd.Series:
        return _switched(factors, switched).groupby(keys, dropna=False).sum()

    values = _shapley(factors, mean)
    result = pd.DataFrame(
        {f if f == "structure" else f"composition_{f}": v for f, v in values.items()}
    )
    result["difference"] = result.sum(axis=1)
    return cast("IntoFrameT", result.reset_index())


@output(sort=True)
def decompose_quantile_shapley(
    h: IntoFrameT,
    axis: str,
    q: float | Sequence[float] = 0.5,
    *,
    along: str | Sequence[str],
    ref: Ref,
    groups: str | Sequence[str],
    by: str | Sequence[str] | None = None,
    weight: str = "count",
    tail: str | None = None,
) -> IntoFrameT:
    """Split the difference of a quantile over several groupings at once.

    As :func:`decompose_mean_shapley`, for a quantile of `axis`. The last factor,
    ``structure``, is the distribution of each cell over the bins of `axis`. The
    parts add up to the difference of the quantiles.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    axis : str
        Axis to measure, e.g. ``"delay"``.
    q : float or sequence of float
        Quantile levels, in (0, 1].
    along : str or sequence of str
        Axis or axes whose levels are compared, e.g. ``"date"``.
    ref : object
        Reference for each level of `along`: a level, a function of the level, a
        ``pd.DateOffset`` subtracted from the level, ``"pooled"`` (all levels) or
        ``"others"`` (all other levels). With several axes in `along`, a dict from
        each axis to its reference.
    groups : sequence of str
        Groupings, outermost first, e.g. ``["region", "line"]``.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"group"``; the other axes are
        added up. If None, all cells form one group.
        Each group is compared on its own.
    weight : str
        Measure to weight with: ``count``, a ``sum_<x>`` or ``share``.
    tail : {None, 'edge'}
        How an open outer bin is handled. If 'edge', its weight is put on its finite
        edge. If None, it stays open. Other options are not offered: a
        counterfactual mixes the cells of both sides, so stored minima, maxima and
        bin means do not carry over.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per level and group of `by`:

        - ``q``: the quantile level, with several levels;
        - the `along` columns and ``<along>_ref``: the level and its reference;
        - the `by` columns;
        - ``composition_<grouping>``: the part of the mix of that grouping, given the
          groupings before it;
        - ``structure``: the part of the distributions within the cells;
        - ``difference``: their sum.

    Notes
    -----
    Each switch of factors from the reference side to the compared side defines a
    counterfactual distribution, a reweighting of the cells (DiNardo, Fortin &
    Lemieux), and its quantile is taken. The Shapley values over all orders add up
    to the difference of the quantiles exactly.
    """
    if tail not in (None, "edge"):
        msg = "tail must be None or 'edge'"
        raise ValueError(msg)
    if np.ndim(q) > 0:
        kw: Any = {"along": along, "ref": ref, "groups": groups, "by": by}
        split = [
            _pandas(
                decompose_quantile_shapley(
                    h, axis, float(p), **kw, weight=weight, tail=tail
                )
            ).assign(q=float(p))
            for p in cast("Sequence[float]", q)
        ]
        out = pd.concat(split, ignore_index=True)
        found = out[["q", *(c for c in out.columns if c != "q")]]
        return cast("IntoFrameT", found)
    groups = [groups] if isinstance(groups, str) else list(groups)
    columns = frame_of(h).collect_schema().names()
    lo, hi = interval(columns, axis)
    by_keys = keys_of(columns, by)
    nested = [keys_of(columns, g) for g in groups]
    cells = [c for keys in nested for c in keys]
    w = _sides(h, along, ref, [*by_keys, *cells, lo, hi], [weight])
    if weight != "count":  # the shares below read the weight as count
        w = w.rename(columns={weight: "count", f"{weight}_ref": "count_ref"})
    level = [*_level(along), *by_keys]
    factors = _nested_shares(w, level, nested, groups)
    # the last factor is the bin itself: its share is the cell's distribution
    bins = _nested_shares(w, [*level, *cells], [[lo, hi]], ["structure"])
    factors["structure"] = bins["structure"]

    def value(switched: frozenset) -> pd.Series:
        frame = w[[*level, lo, hi]].assign(share=_switched(factors, switched))
        v = quantile(frame, axis, q, by=level, weight="share", tail=tail)
        return v.set_index(level)["value"]

    values = _shapley(factors, value)
    result = pd.DataFrame(
        {f if f == "structure" else f"composition_{f}": v for f, v in values.items()}
    )
    result["difference"] = result.sum(axis=1)
    return cast("IntoFrameT", result.reset_index())


@output(sort=True)
def decompose_inequality(
    h: IntoFrameT,
    value: str,
    *,
    group: str | Sequence[str],
    by: str | Sequence[str] | None = None,
) -> IntoFrameT:
    """Split the Theil index and the mean log deviation of a variable into groups.

    Each index is split into a part within each group and a part for the gap
    between the group mean and the overall mean. Summed over the groups, the within
    and between parts add up to the index of the whole.

    Parameters
    ----------
    h : DataFrame
        Histogram: a pandas, Polars or PySpark frame.
    value : str
        Variable whose inequality is measured, e.g. ``"value"``; needs ``count``,
        ``sum_<value>``, ``sum_<value>_xlog`` and ``sum_<value>_log``.
    group : str or sequence of str
        Axis or axes of the groups the index is split into.
    by : str or sequence of str, optional
        Axes or columns that define the groups, e.g. ``"date"``; the other axes are
        added up. If None, all cells form one group.
    sort : bool
        If True, sort the result by its keys. On a lazy frame, the sort is added to
        the plan.

    Returns
    -------
    DataFrame
        In the library of `h`. One row per group of `by` and group of `group`:

        - the `by` and `group` columns;
        - ``share_units``: the group's share of the units (``count``);
        - ``share_value``: the group's share of the total of `value`;
        - ``theil_within``, ``mld_within``: the index within the group, weighted by its
          value share (Theil) or by its unit share (mean log deviation);
        - ``theil_between``, ``mld_between``: the term for the gap between the group
          mean and the overall mean.
    """
    columns = frame_of(h).collect_schema().names()
    by_keys, group_keys = keys_of(columns, by), keys_of(columns, group)
    g = _pandas(_inequality_sums(frame_of(h), value, [*by_keys, *group_keys]))
    whole = (
        g.groupby(by_keys, dropna=False)[["_n", "_s"]].transform("sum")
        if by_keys
        else g[["_n", "_s"]].sum()
    )
    n, s = whole["_n"], whole["_s"]
    mean, mean_g = s / n, g["_s"] / g["_n"]
    g["share_units"], g["share_value"] = g["_n"] / n, g["_s"] / s
    g["theil_within"] = g["share_value"] * (g["_xlog"] / g["_s"] - np.log(mean_g))
    g["theil_between"] = g["share_value"] * np.log(mean_g / mean)
    g["mld_within"] = g["share_units"] * (np.log(mean_g) - g["_log"] / g["_n"])
    g["mld_between"] = g["share_units"] * np.log(mean / mean_g)
    parts = ["theil_within", "theil_between", "mld_within", "mld_between"]
    return g[[*by_keys, *group_keys, "share_units", "share_value", *parts]].sort_values(
        [*by_keys, *group_keys], ignore_index=True
    )
