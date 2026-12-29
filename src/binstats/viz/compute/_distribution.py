"""The distribution: in one period, over time, and against the reference period."""

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, cast

import pandas as pd
import polars as pl

from .. import _core as binstats
from ..spec import Card, Page, Step, distribution_of, time_of
from ._base import (
    CURVE_POINTS,
    _as_date,
    _date,
    _period,
    _ref,
    _weights,
    card_histogram,
    group_label,
    key_columns,
    kind_name,
    labelled,
    region,
    statistic,
    unit,
)


@dataclass(frozen=True)
class Merge:
    """How many neighbouring display bins to merge: ``inside`` the range ``[lower, upper)``, ``outside`` it (no range: ``outside`` everywhere)."""

    inside: int = 1
    outside: int = 1
    lower: float | None = None
    upper: float | None = None


#: No bins merged.
NO_MERGE = Merge()


def coarsen(edges: tuple[float, ...], k: int) -> tuple[float, ...]:
    """Return a grid with every ``k`` neighbouring bins merged into one, from the first finite edge; the open ends kept."""
    return coarsen_zones(edges, Merge(outside=k))


def coarsen_zones(edges: tuple[float, ...], merge: Merge) -> tuple[float, ...]:
    """Return a grid with ``merge.inside`` neighbouring bins merged within its range and ``merge.outside`` beyond it.

    The range's ends snap to the nearest edges of ``edges`` and are kept, as are the
    open ends; each zone merges from its own start. The result coarsens ``edges``, so
    a histogram on ``edges`` resolves it.
    """
    finite = [e for e in edges if abs(e) != float("inf")]
    if not finite or (merge.inside <= 1 and merge.outside <= 1):
        return tuple(edges)

    def nearest(x: float | None, default: float) -> float:
        return default if x is None else min(finite, key=lambda e: abs(e - x))

    lower, upper = nearest(merge.lower, finite[0]), nearest(merge.upper, finite[-1])
    zones = [
        ([e for e in finite if e <= lower], merge.outside),
        (
            [e for e in finite if lower <= e <= upper],
            merge.inside if merge.lower is not None else merge.outside,
        ),
        ([e for e in finite if e >= upper], merge.outside),
    ]
    kept = set()
    for zone, k in zones:
        if not zone:
            continue
        kept |= {*zone[:: max(k, 1)], zone[-1]}
    ends = {e for e in edges if abs(e) == float("inf")}
    return tuple(sorted(kept | ends))


def display_edges(
    page: Page, h: pl.DataFrame, merge: Merge = NO_MERGE
) -> tuple[float, ...]:
    """Return the distribution chart's edges: the page's bins, or the stored grid of the axis; neighbours merged as ``merge`` says (``coarsen_zones``)."""
    content = distribution_of(page)
    if content.bins is not None:
        return coarsen_zones(tuple(content.bins), merge)
    axis = content.axis
    ends = pl.concat([h[f"{axis}_lo"], h[f"{axis}_hi"]]).unique().sort()
    return coarsen_zones(tuple(ends.to_list()), merge)


def display_range(page: Page, edges: tuple[float, ...]) -> tuple[float, float]:
    """Return the range drawn: the page's, or that of the finite edges."""
    content = distribution_of(page)
    if content.display_range is not None:
        return content.display_range
    finite = [e for e in edges if abs(e) != float("inf")]
    return (finite[0], finite[-1]) if finite else (0.0, 1.0)


def _shares_by_bin(
    h: pl.DataFrame, page: Page, keys: list[str], merge: Merge = NO_MERGE
) -> pl.DataFrame:
    """Return the share per display bin of the axis per group of ``keys``, with ``x`` the bin's middle (``binstats.mass``).

    Shares of each group's whole weight: only the bins within the display range are
    returned, so they add up to less than one where weight lies beyond it (``beyond``).
    """
    content = distribution_of(page)
    axis = content.axis
    edges = display_edges(page, h, merge)
    weights = binstats.mass(
        h,
        axis,
        edges,
        by=keys or None,
        weight=page.weight,
        tail=content.tail,
        spread=content.spread,
    )
    shares = binstats.normalize(
        weights, by=key_columns(weights, keys) if keys else None, weight=page.weight
    )
    lower, upper = display_range(page, edges)
    shares = shares.filter(pl.col(f"{axis}_lo") >= lower, pl.col(f"{axis}_hi") <= upper)
    return shares.with_columns(x=(pl.col(f"{axis}_lo") + pl.col(f"{axis}_hi")) / 2)


def beyond(table: pl.DataFrame) -> float:
    """Return the largest share of a group's weight beyond the display range (a ``distribution`` table)."""
    if table.is_empty():
        return 0.0
    drawn = table.group_by("series").agg(pl.col("share").sum())["share"]
    return max(0.0, 1.0 - float(drawn.min()))  # ty: ignore[invalid-argument-type]  # polars types Series.min as any literal; the shares are floats


def _keep_groups(
    table: pl.DataFrame, h: pl.DataFrame, page: Page, by: list[str], min_count: int
) -> pl.DataFrame:
    """Keep the groups of ``by`` whose weight in ``h`` is at least ``min_count``."""
    if not by:
        return table
    columns = key_columns(h, by)
    return table.join(
        _weights(h, page, columns, "group_count"), on=columns, nulls_equal=True
    ).filter(pl.col("group_count") >= min_count)


def distribution(
    h: pl.DataFrame,
    page: Page,
    period: str | None,
    by: list[str],
    grids: Mapping[str, str],
    *,
    min_count: int = 0,
    merge: Merge = NO_MERGE,
) -> pl.DataFrame:
    """Return the share per display bin of the page's axis in ``period``, per group (``merge``: neighbouring bins merged).

    Columns: the keys, the bin, ``share``, ``x`` (the bin's middle) and ``series``.
    Groups below ``min_count`` in the period (over the whole axis) are left out.
    """
    in_period = _period(h, page, period)
    table = _keep_groups(
        _shares_by_bin(in_period, page, by, merge), in_period, page, by, min_count
    )
    return labelled(table, page, by, grids, ["x"])


def _curve_points(page: Page, h: pl.DataFrame) -> list[float]:
    """Return evenly spaced points across the display range, for densities and CDFs."""
    edges = display_edges(page, h)
    lower, upper = display_range(page, edges)
    return _points(lower, upper, edges)


def _points(lower: float, upper: float, edges: tuple[float, ...]) -> list[float]:
    """Return evenly spaced points from ``lower`` to ``upper``, half a step inside an end that touches an open outer bin.

    A density at a point covers half a step on either side (``binstats.density``): at
    the edge of an open bin it would reach into it.
    """
    half = 0.5 + 1e-6  # a rounding error must not reach into the bin either
    first = half if edges[0] == -math.inf and lower == edges[1] else 0.0
    last = half if edges[-1] == math.inf and upper == edges[-2] else 0.0
    step = (upper - lower) / (CURVE_POINTS - 1 + first + last)
    return [lower + step * (first + n) for n in range(CURVE_POINTS)]


def marks(
    h: pl.DataFrame,
    page: Page,
    period: str | None,
    cards: Sequence[Card],
    chosen: Mapping[str, list],
    steps: Mapping[str, Step] | None = None,
) -> pl.DataFrame:
    """Return what each card's statistics mark on the distribution in ``period``, all groups together, after the card's pre-steps.

    One row per value: ``statistic`` (its name with the card's pre-steps, or its
    part's), ``value``, ``fmt``, ``location`` (the value is a point on the axis),
    ``lower`` and ``upper`` (the range of the axis it is built on,
    ``Statistic.region``; null without one). A statistic with neither a location nor a
    region is left out.
    """
    steps = steps or {}
    pre = {k: v for k, v in steps.items() if v.stage == "pre"}
    rows = []
    for card in cards:
        # all groups together, the pre-steps too; a mark is the value itself, not compared
        card = replace(card, by=(), compare=None, against=None)
        in_period = card_histogram(h, page, card, chosen, steps, period=period or None)
        for stat in card.stats:
            statistic_ = page.statistics()[stat]
            if (
                not statistic_.location and statistic_.region is None
            ) or in_period.is_empty():
                continue
            params = card.params.get(stat)
            values = statistic(
                in_period,
                page,
                stat,
                [],
                chosen,
                params,
                single=False,
                weight=card.weight,
            )
            name = kind_name(page, card, stat, pre, chosen)
            values = values.with_columns(
                statistic=pl.col("part") if "part" in values.columns else pl.lit(name)
            )
            bounds = pl.DataFrame(
                {"lower": [None], "upper": [None]},
                schema={"lower": pl.Float64, "upper": pl.Float64},
            )
            if statistic_.region is not None:
                found_region = cast(  # the statistic has a region
                    "pl.DataFrame",
                    region(
                        in_period, page, stat, [], chosen, params, weight=card.weight
                    ),
                )
                bounds = found_region.select("lower", "upper")
            _, fmt = unit(page, stat)
            rows.append(
                values.select("statistic", pl.col("value").cast(pl.Float64))
                .join(bounds, how="cross")
                .with_columns(fmt=pl.lit(fmt), location=pl.lit(statistic_.location))
            )
    if not rows:
        return pl.DataFrame(
            schema={
                "statistic": pl.String,
                "value": pl.Float64,
                "lower": pl.Float64,
                "upper": pl.Float64,
                "fmt": pl.String,
                "location": pl.Boolean,
            }
        )
    return pl.concat(rows)


def cdf(
    h: pl.DataFrame,
    page: Page,
    period: str | None,
    by: list[str],
    grids: Mapping[str, str],
    *,
    min_count: int = 0,
) -> pl.DataFrame:
    """Return the cumulative share at points across the display range, per group (``binstats.cdf``): ``x``, ``share``, ``series``."""
    content = distribution_of(page)
    in_period = _period(h, page, period)
    shares = binstats.normalize(
        in_period, by=key_columns(in_period, by) or None, weight=page.weight
    )
    table = binstats.cdf(
        shares,
        content.axis,
        _curve_points(page, in_period),
        by=by or None,
        weight="share",
        tail=content.tail,
        spread=content.spread,
    )
    table = _keep_groups(
        table.rename({content.axis: "x", "cdf": "share"}),
        in_period,
        page,
        by,
        min_count,
    )
    return labelled(table, page, by, grids, ["x"])


def density(
    h: pl.DataFrame,
    page: Page,
    period: str | None,
    by: list[str],
    grids: Mapping[str, str],
    *,
    smooth: float = 0.0,
    min_count: int = 0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the density across the display range per group (``binstats.density``), and each group's mode (``binstats.mode``, ``binstats.half_width``).

    The density integrates to one per group. First table: ``x``, ``density``, ``series``;
    second: the keys, ``mode``, ``left``, ``right`` (where the density falls to half
    its peak), ``series``.
    """
    content = distribution_of(page)
    in_period = _period(h, page, period)
    shares = binstats.normalize(
        in_period, by=key_columns(in_period, by) or None, weight=page.weight
    )
    curve = binstats.density(
        shares,
        content.axis,
        _curve_points(page, in_period),
        by=by or None,
        weight="share",
        smooth=smooth,
        tail=content.tail,
        spread=content.spread,
    )
    curve = _keep_groups(curve, in_period, page, by, min_count)
    # the mode and where the density falls to half its peak on either side
    peaks = binstats.half_width(
        curve.select(*key_columns(curve, by), content.axis, "density"), content.axis
    )
    curve = labelled(curve.rename({content.axis: "x"}), page, by, grids, ["x"])
    peaks = labelled(peaks, page, by, grids, [])
    return curve, peaks


def boxplot(
    h: pl.DataFrame,
    page: Page,
    period: str | None,
    by: list[str],
    grids: Mapping[str, str],
    *,
    min_count: int = 0,
) -> pl.DataFrame:
    """Return the boxplot statistics per group (``binstats.boxplot``): ``Q1``, ``Q2``, ``Q3``, ``whislo``, ``whishi``, ``mean``, ``series``."""
    content = distribution_of(page)
    in_period = _period(h, page, period)
    table = binstats.boxplot(
        in_period,
        content.axis,
        by=by or None,
        weight=page.weight,
        tail=content.tail,
        spread=content.spread,
    )
    return labelled(
        _keep_groups(table, in_period, page, by, min_count), page, by, grids, []
    )


def bins(
    h: pl.DataFrame, page: Page, period: str | None, min_weight: float
) -> pl.DataFrame:
    """Return the bins of the axis merged to at least ``min_weight`` each (``binstats.min_weight_edges``), with their share and mean (``binstats.bins``).

    Columns: the bin, ``share``, ``density`` (share per unit of the axis), ``mean``.
    """
    content = distribution_of(page)
    axis = content.axis
    in_period = _period(h, page, period)
    projected = binstats.project(in_period, axis)
    edges = binstats.min_weight_edges(projected, axis, min_weight, weight=page.weight)
    rebinned = binstats.rebin(projected, axis, edges)
    table = binstats.bins(
        rebinned, axis, weight=page.weight, tail=content.tail, spread=content.spread
    )
    table = table.with_columns(share=pl.col("weight") / pl.col("weight").sum())
    width = pl.col(f"{axis}_hi") - pl.col(f"{axis}_lo")
    return table.with_columns(
        density=pl.when(width.is_finite()).then(pl.col("share") / width)
    )


def lorenz(
    h: pl.DataFrame,
    page: Page,
    period: str | None,
    by: list[str],
    grids: Mapping[str, str],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the Lorenz curve per group (``binstats.lorenz``, the share of the axis's total held by the lowest ``q``) and the top-to-bottom share ratios (``binstats.share_ratios``).

    The curve's bounds from the bins are averaged. First table: ``q``, ``lorenz``,
    ``series``; second: the keys, the ratios, ``series``.
    """
    content = distribution_of(page)
    in_period = _period(h, page, period)
    levels = sorted({*(n / 20 for n in range(21)), *binstats.SHARE_RATIO_LEVELS})
    curve = binstats.lorenz(
        in_period, content.axis, levels, by=by or None, tail=content.tail
    )
    ratios = labelled(binstats.share_ratios(curve), page, by, grids, [])
    curve = curve.with_columns(
        lorenz=(
            pl.col("lorenz_lower")
            + pl.col("lorenz_upper").fill_null(pl.col("lorenz_lower"))
        )
        / 2
    )
    curve = labelled(
        curve.filter(pl.col("q").is_in([n / 20 for n in range(21)])),
        page,
        by,
        grids,
        ["q"],
    )
    return curve, ratios


def joint(
    h: pl.DataFrame,
    page: Page,
    period: str | None,
    other: str,
    grids: Mapping[str, str],
    *,
    merge: Merge = NO_MERGE,
) -> pl.DataFrame:
    """Return the distribution of the axis within each bin of another interval facet: ``row`` (its label), ``x``, ``share`` (of the row's whole weight; the bins within the display range)."""
    in_period = _period(h, page, period)
    table = _shares_by_bin(in_period, page, [other], merge)
    return table.with_columns(row=group_label(table, page, [other], grids)).sort(
        f"{other}_lo", "x"
    )


def _chart_table(table: pd.DataFrame, **columns: object) -> pl.DataFrame:
    """Return a binstats.charts table as Polars, with constant ``columns`` added."""
    return pl.from_pandas(table.assign(**columns))


def band_edges(page: Page) -> list[float]:
    """Return the edges of the shares over time: the page's ``share_edges``, or its bands' edges; with open ends."""
    content = distribution_of(page)
    stated = content.share_edges or (
        e for band in content.bands.values() for e in (band.lower, band.upper)
    )
    edges = sorted(set(stated))
    return [
        *([-math.inf] if edges[0] != -math.inf else []),
        *edges,
        *([math.inf] if edges[-1] != math.inf else []),
    ]


def fan_table(h: pl.DataFrame, page: Page, *, quantiles: str = "many") -> pl.DataFrame:
    """Return the fan chart table of the page's axis over time, the selection as one population (``binstats.prep_fan_plot``)."""
    with warnings.catch_warnings():
        # quantiles in an open tail are capped at its edge
        warnings.simplefilter("ignore")
        content = distribution_of(page)
        fan = binstats.prep_fan_plot(
            h,
            content.axis,
            quantiles=quantiles,
            x=time_of(page).name,
            weight=page.weight,
            spread=content.spread,
            tail=content.tail,
        )
    return _chart_table(fan)


def shares_table(
    h: pl.DataFrame,
    page: Page,
    *,
    pivot: float | None = None,
    normalize: Literal["self", "base"] | None = "self",
) -> pl.DataFrame:
    """Return the shares of the page's bins over time, stacked or diverging around ``pivot``, the selection as one population (``binstats.prep_shares_plot``)."""
    table = binstats.prep_shares_plot(
        h,
        distribution_of(page).axis,
        band_edges(page),
        x=time_of(page).name,
        weight=page.weight,
        pivot=pivot,
        normalize=normalize,
        percent=distribution_of(page).format.endswith("%"),
        interpolate=True,
    )
    return _chart_table(table)


def heatmap_table(
    h: pl.DataFrame, page: Page, *, merge: Merge = NO_MERGE
) -> pl.DataFrame:
    """Return the density of the page's axis per display bin over time, all groups together (``binstats.prep_heatmap_plot``)."""
    edges = display_edges(page, h, merge)
    lower, upper = display_range(page, edges)
    inside = [e for e in edges if lower <= e <= upper and abs(e) != math.inf]
    table = binstats.prep_heatmap_plot(
        h,
        distribution_of(page).axis,
        inside,
        x=time_of(page).name,
        weight=page.weight,
        interpolate=True,
    )
    return _chart_table(table)


def ridge_table(
    h: pl.DataFrame, page: Page, *, freq: str = "Y", smooth: float = 0.0
) -> pl.DataFrame:
    """Return the density of the page's axis per period, one ridge each, the selection as one population (``binstats.prep_ridge_plot``).

    Parameters
    ----------
    h : pl.DataFrame
        Histogram of the selection.
    page : Page
        Page whose axis, time and weight are used.
    freq : {'Y', 'Q', 'M'}
        Period of a ridge.
    smooth : float
        Width of the smoothing, in units of the axis.
    """
    edges = display_edges(page, h)
    lower, upper = display_range(page, edges)
    finite = [e for e in edges if abs(e) != math.inf]
    # the grid stays out of the open outer bins
    lower, upper = max(lower, finite[0]), min(upper, finite[-1])
    grid = _points(lower, upper, edges)
    table = binstats.prep_ridge_plot(
        h,
        distribution_of(page).axis,
        grid,
        x=time_of(page).name,
        freq=freq,
        weight=page.weight,
        smooth=smooth,
    )
    return _chart_table(table)


def distance(
    h: pl.DataFrame, page: Page, by: list[str], grids: Mapping[str, str]
) -> pl.DataFrame:
    """Return how far each period's distribution lies from the reference period's: Kolmogorov-Smirnov and total variation, per group.

    ``binstats.distance`` and ``binstats.divergence``; columns: the time axis, ``value``,
    ``series`` (the measure, and the group).
    """
    content = distribution_of(page)
    keys = by or None
    ks = binstats.distance(
        h,
        content.axis,
        by=keys,
        weight=page.weight,
        tail=content.tail,
        spread=content.spread,
        **_ref(page),
    )
    tv = binstats.divergence(h, content.axis, by=keys, weight=page.weight, **_ref(page))
    columns = [time_of(page).name, *key_columns(ks, by)]
    table = pl.concat(
        [
            ks.select(*columns, value="ks", measure=pl.lit("Kolmogorov-Smirnov")),
            tv.select(*columns, value="tv", measure=pl.lit("total variation")),
        ]
    )
    table = _as_date(table, page)
    series = (
        pl.col("measure")
        if not by
        else pl.concat_str(
            [pl.col("measure"), group_label(table, page, by, grids)], separator=" · "
        )
    )
    return table.with_columns(series=series).sort(
        "measure", *key_columns(table, by), time_of(page).name
    )


def polarization(
    h: pl.DataFrame, page: Page, by: list[str], grids: Mapping[str, str]
) -> pl.DataFrame:
    """Return the median-adjusted relative polarization against the reference period, per group (``binstats.polarization``).

    Columns: the time axis, ``value`` (one per measure), ``series``.
    """
    content = distribution_of(page)
    table = binstats.polarization(
        h,
        content.axis,
        by=by or None,
        weight=page.weight,
        tail=content.tail,
        spread=content.spread,
        **_ref(page),
    )
    table = _as_date(table, page, f"{time_of(page).name}_ref")
    measures = [
        c
        for c in table.columns
        if c
        not in (
            *key_columns(table, [time_of(page).name, *by]),
            f"{time_of(page).name}_ref",
        )
    ]
    long = table.unpivot(
        measures,
        index=key_columns(table, [time_of(page).name, *by]),
        variable_name="measure",
    )
    series = (
        pl.col("measure")
        if not by
        else pl.concat_str(
            [pl.col("measure"), group_label(long, page, by, grids)], separator=" · "
        )
    )
    return long.with_columns(series=series).sort(
        "measure", *key_columns(long, by), time_of(page).name
    )


def quantile_curves(
    h: pl.DataFrame, page: Page, period: str, by: list[str], grids: Mapping[str, str]
) -> pl.DataFrame:
    """Return each percentile's change since the reference period, in ``period`` (``binstats.quantile_curves``): ``q``, ``difference``, ``series``."""
    content = distribution_of(page)
    table = binstats.quantile_curves(
        h,
        content.axis,
        by=by or None,
        weight=page.weight,
        tail=content.tail,
        spread=content.spread,
        **_ref(page),
    )
    table = _as_date(table, page, f"{time_of(page).name}_ref").filter(
        pl.col(time_of(page).name) == _date(period)
    )
    return labelled(table, page, by, grids, ["q"])


def change_of_shares(
    h: pl.DataFrame, page: Page, period: str, *, merge: Merge = NO_MERGE
) -> pl.DataFrame:
    """Return each display bin's share in ``period`` next to its share in the reference period (``binstats.pair``): ``x``, ``share``, ``share_ref``, ``change``."""
    content = distribution_of(page)
    axis, time = content.axis, time_of(page).name
    edges = display_edges(page, h, merge)
    shares = binstats.normalize(
        binstats.mass(
            h,
            axis,
            edges,
            by=[time],
            weight=page.weight,
            tail=content.tail,
            spread=content.spread,
        ),
        by=[time],
        weight=page.weight,
    )
    paired = binstats.pair(shares, keys=[axis], measures=("share",), **_ref(page))
    paired = (
        _as_date(paired, page, f"{time}_ref")
        .filter(pl.col(time) == _date(period))
        .fill_null(0)
    )
    lower, upper = display_range(page, edges)
    paired = paired.filter(pl.col(f"{axis}_lo") >= lower, pl.col(f"{axis}_hi") <= upper)
    return paired.with_columns(
        x=(pl.col(f"{axis}_lo") + pl.col(f"{axis}_hi")) / 2,
        change=pl.col("share") - pl.col("share_ref"),
    ).sort("x")


def unresolved(
    h: pl.DataFrame, page: Page, by: list[str], *, merge: Merge = NO_MERGE
) -> list[float]:
    """Return the display bins' edges at which some group cannot split its weight exactly (``binstats.unresolved``)."""
    content = distribution_of(page)
    edges = list(display_edges(page, h, merge))
    return binstats.unresolved(
        h, content.axis, edges, by=by or None, weight=page.weight
    )
