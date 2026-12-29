"""Regions on the map and flows between them."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import cast

import polars as pl

from .. import _core as binstats
from .. import comparers as comparers_
from ..spec import Card, Comparer, Page, Step, distribution_of, flows_of, map_of
from ._base import (
    _date,
    _of_time,
    _period,
    _weights,
    card_histogram,
    chosen_steps,
    comparison_of,
    statistic,
)
from ._series import card_series, references


def middle_part(table: pl.DataFrame) -> pl.DataFrame:
    """Keep one value per group of a statistic with several parts (e.g. quantiles): the middle part."""
    if "part" not in table.columns or table.is_empty():
        return table
    parts = sorted(table["part"].unique().to_list())
    return table.filter(pl.col("part") == parts[len(parts) // 2])


def map_problem(page: Page, card: Card, *, pooled: bool = False) -> str | None:
    """Return why a map cannot show a card's comparison (None: it can): a group reference along another facet gives several values per region; ``pooled``: a map's reference of all regions together takes no group reference at all."""
    ref = card.against if card.compare is not None else None
    if ref is None or ref.kind not in ("pooled", "others", "level"):
        return None
    if pooled or ref.axis != map_of(page).axis:
        along = cast("str", ref.axis)  # a group reference has an axis
        facet = page.facets[along].title.lower()
        return f"The map shows one value per region: a comparison along {facet} needs another view (lines, bars by group)."
    return None


def regional(
    h: pl.DataFrame,
    page: Page,
    card: Card,
    period: str | None,
    chosen: Mapping[str, list],
    *,
    min_count: int = 0,
    steps: Mapping[str, Step] | None = None,
    comparers: Mapping[str, Comparer] | None = None,
    available: Sequence[Card] = (),
    population: Callable[[str], pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """Return a card's first statistic per region in ``period``: the region, ``value``, ``count``; a region below ``min_count`` gets no value.

    The card is grouped by the regions (a card it is compared with too, among
    ``available``); with post-steps or a comparison, its series are computed over time
    (``card_series``), then the period taken; a statistic with several parts gives its
    middle one.
    """
    axis = map_of(page).axis
    card = comparers_.grouped(replace(card, stats=card.stats[:1]), (axis,))
    in_period = _period(h, page, period)
    if chosen_steps(card, steps or {}, "post") or comparison_of(card, comparers):
        others = references(
            h,
            page,
            [card],
            available,
            chosen,
            {},
            by=(axis,),
            steps=steps,
            comparers=comparers,
        )
        over_time, _ = card_series(
            h,
            page,
            card,
            chosen,
            {},
            steps=steps,
            prefix=False,
            comparers=comparers,
            others=others,
            population=population,
        )
        table = (
            over_time.filter(pl.col(page.time.name) == _date(_of_time(period)))
            if page.time is not None
            else over_time
        )
    else:
        selected = card_histogram(
            h, page, card, chosen, steps or {}, period=period or None
        )
        table = statistic(
            selected,
            page,
            card.stats[0],
            [axis],
            chosen,
            card.params.get(card.stats[0]),
            weight=card.weight,
        )
    table = middle_part(table).select(axis, "value")
    table = (
        _weights(in_period, page, [axis])
        .join(table, on=axis, how="left", nulls_equal=True)
        .with_columns(value=pl.when(pl.col("count") >= min_count).then(pl.col("value")))
    )
    return table.sort(axis)  # the regions in one order, run after run


def regional_bands(h: pl.DataFrame, page: Page, period: str | None) -> pl.DataFrame:
    """Return the share in each band of the axis per region in ``period``: region, ``band``, ``share``."""
    axis, content = map_of(page).axis, distribution_of(page)
    in_period = _period(h, page, period)
    shares = [
        binstats.share_between(
            in_period,
            content.axis,
            band.lower,
            band.upper,
            by=[axis],
            weight=page.weight,
            tail=content.tail,
            spread=content.spread,
        ).select(
            axis,
            pl.lit(band.label).alias("band"),
            pl.col("share_between").alias("share"),
        )
        for band in content.bands.values()
    ]
    return pl.concat(shares)


def regional_distance(h: pl.DataFrame, page: Page, period: str | None) -> pl.DataFrame:
    """Return each region's distance to all regions pooled in ``period`` (``binstats.distance``, Kolmogorov-Smirnov): the region, ``value``, ``count``."""
    axis, content = map_of(page).axis, distribution_of(page)
    in_period = _period(h, page, period)
    table = binstats.distance(
        in_period,
        content.axis,
        along=axis,
        ref="pooled",
        weight=page.weight,
        tail=content.tail,
        spread=content.spread,
    )
    return _weights(in_period, page, [axis]).join(
        table.select(axis, value="ks"), on=axis, how="left"
    )


def flows(
    h: pl.DataFrame, page: Page, period: str | None, *, within: bool = False
) -> pl.DataFrame:
    """Return the weight from each origin to each destination in ``period``: ``origin``, ``destination``, ``count``, largest first.

    Only pairs of two different values, unless ``within`` (the matrix's diagonal).
    """
    origin, destination = flows_of(page).origin, flows_of(page).destination
    table = (
        _weights(_period(h, page, period), page, [origin, destination])
        .rename({origin: "origin", destination: "destination"})
        .filter(pl.lit(within) | (pl.col("origin") != pl.col("destination")))
        .sort("count", descending=True)
    )
    return table


def net_flows(flows: pl.DataFrame, regions: list[str]) -> pl.DataFrame:
    """Return each region's inflow less its outflow (``flows``): ``region``, ``net``."""
    inflow = (
        flows.group_by("destination")
        .agg(pl.col("count").sum().alias("in"))
        .rename({"destination": "region"})
    )
    outflow = (
        flows.group_by("origin")
        .agg(pl.col("count").sum().alias("out"))
        .rename({"origin": "region"})
    )
    table = (
        pl.DataFrame({"region": regions})
        .join(inflow, on="region", how="left")
        .join(outflow, on="region", how="left")
        .fill_null(0)
        .with_columns(net=pl.col("in") - pl.col("out"))
    )
    return table
