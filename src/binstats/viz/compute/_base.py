"""What every table needs: a page's statistic with its context, unit and steps, the names of groups, periods."""

import datetime
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import cast

import pandas as pd
import polars as pl

from .. import _core as binstats
from .. import comparers as comparers_
from .. import statistics as statistics_
from ..spec import (
    Card,
    Comparer,
    Context,
    Page,
    Reference,
    Statistic,
    Step,
    distribution_of,
    time_of,
)

#: Points of a density or a CDF across the display range.
CURVE_POINTS = 121


def key_columns(h: pl.DataFrame, by: list[str]) -> list[str]:
    """Return the columns of the axes ``by`` (an interval axis has two)."""
    axes = binstats.schema(h).axes
    columns = [c for axis in by for c in axes[axis].columns]
    return columns


def _of_time(period: str | None) -> str:
    """Return the period of a page over time."""
    return cast("str", period)  # a page with a time axis has a period


def grouping_of(card: Card) -> list[str]:
    """Return a resolved card's grouping."""
    return list(cast("tuple[str, ...]", card.by))  # resolved: ``state.cascade``


def _split(statistic_: Statistic) -> Callable[..., pl.DataFrame]:
    """Return the split of a statistic that has one."""
    return cast(
        "Callable[..., pl.DataFrame]", statistic_.split
    )  # asked of a statistic that splits


def _date(period: str) -> datetime.date:
    """Return a period (``YYYY-MM-DD``) as a date."""
    return pd.Timestamp(period).date()  # ty: ignore[invalid-explicit-return]  # pandas types a Timestamp's date as maybe NaT; a period is a date


def _time(page: Page) -> list[str]:
    """Return the time axis as a list (empty without one), to prefix groupings."""
    return [page.time.name] if page.time is not None else []


def _as_date(table: pl.DataFrame, page: Page, *columns: str) -> pl.DataFrame:
    """Cast the time axis (and ``columns``, e.g. its reference) to dates; binstats may return datetimes."""
    names = [c for c in (*_time(page), *columns) if c in table.columns]
    return table.with_columns(pl.col(names).cast(pl.Date)) if names else table


def _weights(
    h: pl.DataFrame, page: Page, columns: list[str], name: str = "count"
) -> pl.DataFrame:
    """Return the summed weight per group of ``columns`` as ``name``."""
    return h.group_by(columns).agg(pl.col(page.weight).sum().alias(name))


def context(
    page: Page,
    chosen: Mapping[str, list],
    params: Mapping[str, object] | None = None,
    *,
    single: bool = True,
    weight: str | None = None,
) -> Context:
    """Return what a distribution page's statistics are computed on (``params``: the statistic's own controls; ``single``: one value per group; ``weight``: a measure instead of the page's)."""
    content = distribution_of(page)
    return Context(
        axis=content.axis,
        weight=weight or page.weight,
        tail=content.tail,
        spread=content.spread,
        chosen=chosen,
        params=dict(params or {}),
        single=single,
    )


def statistic(
    h: pl.DataFrame,
    page: Page,
    stat: str,
    by: list[str],
    chosen: Mapping[str, list],
    params: Mapping[str, object] | None = None,
    *,
    single: bool = True,
    weight: str | None = None,
) -> pl.DataFrame:
    """Return ``stat`` (a key of ``page.statistics()``) per group of ``by`` as the column ``value`` (and ``part``, with several values per group); no rows from an empty histogram."""
    if h.is_empty():
        columns = key_columns(h, by)
        return pl.DataFrame(
            schema={**{c: h.schema[c] for c in columns}, "value": pl.Float64}
        )
    return page.statistics()[stat].func(
        h, by, context(page, chosen, params, single=single, weight=weight)
    )


def label(
    page: Page,
    stat: str,
    params: Mapping[str, object] | None = None,
    *,
    single: bool = True,
) -> str:
    """Return a statistic's name given its parameters."""
    return page.statistics()[stat].title(context(page, {}, params, single=single))


def unit(
    page: Page,
    stat: str,
    post: Sequence[tuple[Step, Mapping]] = (),
    comparison: tuple[Comparer, Reference] | None = None,
) -> tuple[str, str]:
    """Return a statistic's unit after the post-steps and a comparison: ``axis`` for a statistic in the axis's units, else its key, each step changing it in turn (``Step.unit_after``), then the comparer (``Comparer.unit``); and its number format."""
    statistic_ = page.statistics()[stat]
    found = (
        ("axis", page.content.format)
        if statistic_.format is None
        else (stat, statistic_.format)
    )
    for step, params in post:
        found = step.unit_after(
            replace(context(page, {}), page=page, params=dict(params)), found
        )
    if comparison is not None:
        found = comparison[0].unit(found, comparison[1])
    return found


def comparison_of(
    card: Card, comparers: Mapping[str, Comparer] | None = None
) -> tuple[Comparer, Reference] | None:
    """Return a card's comparer and reference (None: no comparison, or a comparer the page does not offer)."""
    found = comparers_.COMPARERS if comparers is None else comparers
    if card.compare is None or card.against is None or card.compare not in found:
        return None
    return found[card.compare], card.against


def card_unit(
    page: Page,
    card: Card,
    stat: str,
    steps: Mapping[str, Step],
    comparers: Mapping[str, Comparer] | None = None,
) -> tuple[str, str]:
    """Return the unit and format of one statistic of a card, after its steps and comparison."""
    post = [(step, params) for _, step, params in chosen_steps(card, steps, "post")]
    return unit(page, stat, post, comparison_of(card, comparers))


def region(
    h: pl.DataFrame,
    page: Page,
    stat: str,
    by: list[str],
    chosen: Mapping[str, list],
    params: Mapping[str, object] | None = None,
    *,
    weight: str | None = None,
) -> pl.DataFrame | None:
    """Return the range of the axis ``stat`` is built on per group, in whole bins (``statistics.region``): the columns of ``by``, ``lower``, ``upper``; None without one."""
    return statistics_.region(
        page.statistics()[stat],
        h,
        by,
        context(page, chosen, params, single=False, weight=weight),
    )


def _left_raw(table: pl.DataFrame, series: list[str]) -> int:
    """Return the number of series of ``series`` a step left raw (its column ``raw``)."""
    return (
        table.filter(pl.col("raw")).select(series).unique().height
        if series
        else int(table["raw"].any())
    )


def chosen_steps(
    card: Card, steps: Mapping[str, Step], stage: str
) -> list[tuple[str, Step, Mapping]]:
    """Return a card's steps of one stage, in the order of the page's steps: key, step, parameters."""
    return [
        (key, step, card.step_params.get(key, {}))
        for key, step in steps.items()
        if step.stage == stage and key in (card.pre if stage == "pre" else card.post)
    ]


def step_context(
    page: Page,
    card: Card,
    keys: Sequence[str],
    params: Mapping,
    chosen: Mapping[str, list],
) -> Context:
    """Return the context a card's step is applied with (the card's weight too)."""
    stat_params = {
        stat: dict(card.params.get(stat, {})) for stat in card.stats
    }  # every statistic the card computes
    return replace(
        context(page, chosen, params, weight=card.weight),
        page=page,
        keys=tuple(keys),
        stat_params=stat_params,
    )


def card_histogram(
    h: pl.DataFrame,
    page: Page,
    card: Card,
    chosen: Mapping[str, list],
    steps: Mapping[str, Step],
    *,
    period: str | None = None,
) -> pl.DataFrame:
    """Return the histogram after a card's pre-steps, by the time axis and the card's grouping.

    ``period``: only that period (``YYYY-MM-DD``), taken first unless a pre-step needs
    every period (``Step.history``).
    """
    keys = [*_time(page), *(card.by or ())]
    chosen_pre = chosen_steps(card, steps, "pre")
    early = period is not None and not any(step.history for _, step, _ in chosen_pre)
    if early:
        h = _period(h, page, period)
    for _, step, params in chosen_pre:
        h = step.apply(h, step_context(page, card, keys, params, chosen))
    return h if early or period is None else _period(h, page, period)


def kind_name(
    page: Page,
    card: Card,
    stat: str,
    steps: Mapping[str, Step],
    chosen: Mapping[str, list] | None = None,
    comparers: Mapping[str, Comparer] | None = None,
) -> str:
    """Return the name of one statistic of a card: its name given its parameters, its weight, its steps' names, its comparison."""
    keys = [*_time(page), *(card.by or ())]
    names = [
        step.title(step_context(page, card, keys, params, chosen or {}))
        for stage in ("post", "pre")
        for _, step, params in chosen_steps(card, steps, stage)
    ]
    name = label(page, stat, card.params.get(stat), single=False)
    if card.weight and card.weight != page.weight and page.statistics()[stat].weighted:
        names.insert(
            0,
            f"weighted by {distribution_of(page).weights.get(card.weight, card.weight)}",
        )
    comparison = comparison_of(card, comparers)
    if comparison is not None:
        names.append(comparison[0].name(comparers_.reference_name(page, comparison[1])))
    return ", ".join([name, *names])


def group_label(
    table: pl.DataFrame, page: Page, by: list[str], grids: Mapping[str, str]
) -> pl.Expr | pl.Series:
    """Return each row's group as a label, e.g. ``[6000, 9000) · Large`` (``all`` without a grouping)."""
    parts = [
        table[page.column(axis)].replace_strict(
            page.values(axis, grids), default="?", return_dtype=pl.String
        )
        for axis in by
    ]
    label = pl.concat_str(parts, separator=" · ") if parts else pl.lit("all")
    return label


def labelled(
    table: pl.DataFrame,
    page: Page,
    by: list[str],
    grids: Mapping[str, str],
    order: list[str],
) -> pl.DataFrame:
    """Add ``series``, the group's label; sort in the groups' order, then by ``order``."""
    # an interval group by its lower edge, not its label's alphabetical order
    table = table.with_columns(series=group_label(table, page, by, grids))
    table = table.sort([*key_columns(table, by), *order])
    return table


def _period(h: pl.DataFrame, page: Page, period: str | None) -> pl.DataFrame:
    """Return the rows of one period (every row without a time axis)."""
    if page.time is None or not period:
        return h
    return h.filter(pl.col(page.time.name) == _date(period))


def _ref(page: Page) -> dict:
    """Return the comparison along time with the page's reference period, as binstats takes it."""
    return {"along": time_of(page).name, "ref": time_of(page).ref}


def described(h: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """Return the histogram's axes and measures with their kind and size (``binstats.describe``)."""
    table = binstats.describe(h)
    if isinstance(
        table, pd.DataFrame
    ):  # mixed types per column (numbers, dates, labels): as text
        table = pl.from_pandas(table.astype(str))
    return table
