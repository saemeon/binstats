"""A page's tables: statistics over time, representations of a distribution, comparisons, decompositions, regions, flows.

Every function takes a selected histogram (Polars) and returns a Polars table; a column
``series`` names each row's group as the charts label it. Statistics, representations,
comparisons and decompositions come from binstats; this module only arranges them.
"""

import datetime
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

import pandas as pd
import polars as pl

from . import _core as binstats
from . import comparers as comparers_
from . import statistics as statistics_
from . import steps as steps_
from .spec import (
    Card,
    Comparer,
    Context,
    Measures,
    Page,
    Reference,
    Statistic,
    Step,
    contributions_of,
    distribution_of,
    flows_of,
    map_of,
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


# ---------------------------------------------------------------------------
# Steps: a card's histogram and its statistics' tables
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# A statistic over time and by group
# ---------------------------------------------------------------------------


def time_series(
    h: pl.DataFrame,
    page: Page,
    stat: str,
    by: list[str],
    chosen: Mapping[str, list],
    grids: Mapping[str, str],
    *,
    params: Mapping[str, object] | None = None,
    single: bool = True,
    post: Sequence[tuple[Step, Mapping]] = (),
    card: Card | None = None,
    min_count: int = 0,
    weight: str | None = None,
) -> tuple[pl.DataFrame, int]:
    """Return ``stat`` per period and group, and the number of series left raw.

    Columns: the keys, ``value``, ``count`` (the weight) and ``series``. The post-steps
    (``post``: step and its parameters, in order; the seasonal adjustment is one,
    ``steps.seasonal``) apply on the whole series, then points below ``min_count`` are
    dropped. A statistic with several values per group (``single=False``, e.g. several
    quantiles) gives each its own series (``P10 · …``). ``card``: whose statistics'
    parameters the steps see; ``weight``: a measure instead of the page's.
    """
    keys = [*_time(page), *by]
    columns = key_columns(h, keys)
    table = _as_date(
        statistic(h, page, stat, keys, chosen, params, single=single, weight=weight),
        page,
    )
    parts = ["part"] if "part" in table.columns else []
    raw = 0
    card = card or Card(stats=(stat,), params={stat: dict(params or {})}, by=tuple(by))
    for step, step_params in post:  # before the minimum count, which would leave gaps
        table = _as_date(
            step.apply(table, step_context(page, card, keys, step_params, chosen)), page
        )
        if "raw" in table.columns:
            raw += _left_raw(table, [*key_columns(h, by), *parts])
            table = table.drop("raw")
    table = table.join(
        _weights(h, page, columns), on=columns, how="left", nulls_equal=True
    ).filter(pl.col("count") >= min_count)
    table = labelled(table, page, by, grids, [*parts, *_time(page)])
    if parts:  # each part's groups together
        table = table.with_columns(
            series=_prefixed(pl.col("part"), pl.col("series"))
        ).sort("part", maintain_order=True)
    return table, raw


def _prefixed(name: pl.Expr, series: pl.Expr) -> pl.Expr:
    """Return a series named after a statistic, then its group (none for ``all``)."""
    return pl.when(series == "all").then(name).otherwise(name + " · " + series)


def _named(
    table: pl.DataFrame,
    page: Page,
    stat: str,
    name: str,
    post: Sequence[tuple[Step, Mapping]],
    *,
    prefix: bool,
    comparison: tuple[Comparer, Reference] | None = None,
) -> pl.DataFrame:
    """Add ``statistic`` (its name, or its part's), ``unit``, ``unit_label`` and ``fmt``; with ``prefix``, name each series after the statistic too."""
    key, fmt = unit(page, stat, post, comparison)
    # in the axis's units (a change or difference of it too): the axis names the chart
    unit_label = (
        distribution_of(page).axis_label
        if key == "axis"
        else f"{distribution_of(page).axis_label}, {key[5:]}"
        if key.startswith("axis ")
        else name
    )
    if prefix and "part" not in table.columns:
        table = table.with_columns(series=_prefixed(pl.lit(name), pl.col("series")))
    statistic_name = pl.col("part") if "part" in table.columns else pl.lit(name)
    return table.with_columns(
        statistic=statistic_name,
        unit=pl.lit(key),
        unit_label=pl.lit(unit_label),
        fmt=pl.lit(fmt),
    )


def kinds(cards: Sequence[Card]) -> int:
    """Return the number of series kinds: every statistic of every card."""
    return sum(len(card.stats) for card in cards)


def _reference(
    source: pl.DataFrame,
    page: Page,
    card: Card,
    stat: str,
    table: pl.DataFrame,
    chosen: Mapping[str, list],
    grids: Mapping[str, str],
    *,
    steps: Mapping[str, Step],
    post: Sequence[tuple[Step, Mapping]],
    others: Mapping[int, pl.DataFrame],
    population: Callable[[str], pl.DataFrame] | None = None,
) -> tuple[pl.DataFrame, str | None]:
    """Return the reference of a card's statistic (``Card.against``) as ``ref``, by the keys it shares with the series, and why it has none (None: it has).

    - another card: its first statistic after its own steps; none if it is off or
      grouped by an axis this card is not;
    - a group: the reference's histogram (``comparers.reference_histogram``) from the
      population before the card's pre-steps and before the facet of the reference's
      axis (``population(axis)``; None: ``source``), then the card's pre-steps, the
      same statistic, post-steps and weight;
    - a period: the series itself, shifted or at the base period.
    """
    ref = cast("Reference", card.against)  # called for a card with a comparison
    by = list(card.by or ())
    keys = [*key_columns(source, by), *(["part"] if "part" in table.columns else [])]
    time = _time(page)
    nothing = pl.DataFrame(
        schema={**{c: table.schema[c] for c in time}, "ref": pl.Float64}
    )
    if ref.kind == "earlier":
        offset = cast("pd.DateOffset", ref.offset)  # an earlier period has an offset
        return comparers_.lagged(table, time[0], keys, offset), None
    if ref.kind == "base":
        return comparers_.based(table, time[0], keys), None
    if ref.kind == "card":
        number = cast("int", ref.card)  # a card reference names its card
        other = others.get(number)
        if other is None:
            return nothing, f"series {number + 1} is off"
        if not set(other.columns) - {"value"} <= set(table.columns):
            return nothing, f"series {number + 1} is grouped or split otherwise"
        return other.rename({"value": "ref"}), None
    along = cast("str", ref.axis)  # a group reference has an axis
    base = population(along) if population is not None else source
    try:
        reference_h = comparers_.reference_histogram(base, ref)
    except ValueError:  # e.g. the reference group is not in the population
        return nothing, f"{comparers_.reference_name(page, ref)}: not in the data"
    reference_h = card_histogram(reference_h, page, card, chosen, steps)
    if reference_h.is_empty():
        return nothing, f"{comparers_.reference_name(page, ref)}: none in the selection"
    found, _ = time_series(
        reference_h,
        page,
        stat,
        by,
        chosen,
        grids,
        params=card.params.get(stat),
        single=False,
        post=post,
        card=card,
        weight=card.weight,
    )
    return found.select(*time, *keys, ref=pl.col("value")), None


def card_series(
    h: pl.DataFrame,
    page: Page,
    card: Card,
    chosen: Mapping[str, list],
    grids: Mapping[str, str],
    *,
    steps: Mapping[str, Step] | None = None,
    min_count: int = 0,
    prefix: bool = True,
    comparers: Mapping[str, Comparer] | None = None,
    others: Mapping[int, pl.DataFrame] | None = None,
    population: Callable[[str], pl.DataFrame] | None = None,
) -> tuple[pl.DataFrame, int]:
    """Return a card's statistics over time: its pre-steps, each statistic by its grouping, its post-steps, its comparison; and the series left raw.

    Columns as ``time_series``, plus ``statistic``, ``unit`` (``axis``, the statistic's
    key, a post-step's or the comparer's unit), ``unit_label`` and ``fmt``. ``prefix``:
    name each series after its statistic and steps (with more than one kind of series);
    ``others``: the other cards' series by number, for a comparison with one
    (``references``); ``population(axis)``: the histogram without the facet of
    ``axis``, for a group reference. The comparison is computed before the smallest
    weight drops points; a reference that resolves to nothing is named in the series'
    name and leaves it without values.
    """
    steps = steps or {}
    card = comparers_.grouped(card)
    comparison = comparison_of(card, comparers)
    selected = card_histogram(h, page, card, chosen, steps)
    post = [(step, params) for _, step, params in chosen_steps(card, steps, "post")]
    tables, raw = [], 0
    for stat in card.stats:
        options = {
            "params": card.params.get(stat),
            "single": False,
            "post": post,
            "card": card,
            "weight": card.weight,
        }
        table, left_raw = time_series(
            selected,
            page,
            stat,
            list(card.by or ()),
            chosen,
            grids,
            min_count=0 if comparison else min_count,
            **options,
        )
        name = kind_name(page, card, stat, steps, chosen, comparers)
        if comparison is not None:
            found = {
                "steps": steps,
                "post": post,
                "others": others or {},
                "population": population,
            }
            reference_, problem = _reference(
                h, page, card, stat, table, chosen, grids, **found
            )
            table = comparers_.compared(table, reference_, comparison[0]).filter(
                pl.col("count") >= min_count
            )
            name += f" ({problem})" if problem else ""
        tables.append(
            _named(table, page, stat, name, post, prefix=prefix, comparison=comparison)
        )
        raw += left_raw
    return pl.concat(tables, how="diagonal_relaxed"), raw


def _first_series(
    h: pl.DataFrame,
    page: Page,
    card: Card,
    chosen: Mapping[str, list],
    grids: Mapping[str, str],
    **options: Any,
) -> pl.DataFrame:
    """Return a card's first statistic after its steps, without its comparison: the time axis, its groups' columns, ``part``, ``value``."""
    plain = replace(card, stats=card.stats[:1], compare=None, against=None)
    table, _ = card_series(h, page, plain, chosen, grids, prefix=False, **options)
    keys = [
        *_time(page),
        *key_columns(h, list(plain.by or ())),
        *(["part"] if "part" in table.columns else []),
    ]
    return table.select(*keys, "value")


def references(
    h: pl.DataFrame,
    page: Page,
    cards: Sequence[Card],
    available: Sequence[Card],
    chosen: Mapping[str, list],
    grids: Mapping[str, str],
    *,
    by: Sequence[str] | None = None,
    steps: Mapping[str, Step] | None = None,
    comparers: Mapping[str, Comparer] | None = None,
) -> dict[int, pl.DataFrame]:
    """Return the first series of every card the ``cards`` are compared with, among the cards that are on (``available``), by number.

    ``by``: the grouping of the view, for every referenced card too (None: each its own).
    """
    numbered = {
        card.number if card.number is not None else i: card
        for i, card in enumerate(available)
    }
    wanted = {
        c.against.card
        for c in cards
        if c.against is not None and c.against.kind == "card"
    }
    options = {"steps": steps, "comparers": comparers}
    found = {
        j: _first_series(
            h,
            page,
            numbered[j] if by is None else replace(numbered[j], by=tuple(by)),
            chosen,
            grids,
            **options,
        )
        for j in wanted
        if j in numbered
    }
    return found


def series(
    h: pl.DataFrame,
    page: Page,
    cards: Sequence[Card],
    chosen: Mapping[str, list],
    grids: Mapping[str, str],
    *,
    steps: Mapping[str, Step] | None = None,
    min_count: int = 0,
    comparers: Mapping[str, Comparer] | None = None,
    available: Sequence[Card] | None = None,
    population: Callable[[str], pl.DataFrame] | None = None,
) -> tuple[pl.DataFrame, int]:
    """Return every card's statistics over time (``card_series``; ``card``: its position), each series named after its statistic and steps when there are several, and the series left raw.

    A card compared with another (``Reference(kind="card")``) is set against that
    card's first statistic after its own steps, not its comparison; ``available``: the
    cards that are on (None: ``cards``), also those a view does not draw.
    """
    options: dict[str, Any] = {"steps": steps, "comparers": comparers}
    others = references(
        h,
        page,
        cards,
        available if available is not None else cards,
        chosen,
        grids,
        **options,
    )
    prefix = kinds(cards) > 1
    found = [
        card_series(
            h,
            page,
            card,
            chosen,
            grids,
            min_count=min_count,
            prefix=prefix,
            others=others,
            population=population,
            **options,
        )
        for card in cards
    ]
    table = pl.concat(
        [t.with_columns(card=pl.lit(i)) for i, (t, _) in enumerate(found)],
        how="diagonal_relaxed",
    )
    return table, sum(raw for _, raw in found)


def by_group(
    h: pl.DataFrame,
    page: Page,
    stat: str,
    period: str | None,
    by: list[str],
    chosen: Mapping[str, list],
    grids: Mapping[str, str],
    *,
    min_count: int = 0,
    params: Mapping[str, object] | None = None,
    single: bool = True,
    weight: str | None = None,
) -> pl.DataFrame:
    """Return ``stat`` per group in one period: the keys, ``value``, ``count``, ``series`` (and ``part``, with ``single=False``)."""
    in_period = _period(h, page, period)
    columns = key_columns(in_period, by)
    table = statistic(
        in_period, page, stat, by, chosen, params, single=single, weight=weight
    )
    if columns:
        table = table.join(
            _weights(in_period, page, columns), on=columns, how="left", nulls_equal=True
        )
    else:
        table = table.with_columns(count=pl.lit(in_period[page.weight].sum()))
    return labelled(
        table.filter(pl.col("count") >= min_count),
        page,
        by,
        grids,
        ["part"] if "part" in table.columns else [],
    )


def cards_by_group(
    h: pl.DataFrame,
    page: Page,
    cards: Sequence[Card],
    period: str | None,
    chosen: Mapping[str, list],
    grids: Mapping[str, str],
    *,
    steps: Mapping[str, Step] | None = None,
    min_count: int = 0,
    by: Sequence[str] | None = None,
    comparers: Mapping[str, Comparer] | None = None,
    available: Sequence[Card] | None = None,
    population: Callable[[str], pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """Return every card's statistics per group in one period, after its steps and comparison: columns as ``by_group``, plus those of ``card_series``; ``series`` stays the group.

    ``by``: the grouping of every card (None: each card's own); the pre-steps group by
    it too. A card with post-steps or a comparison is computed over time (``series``),
    then the period taken; the others in the period only.
    """
    steps = steps or {}
    cards = [comparers_.grouped(card, by) for card in cards]
    needs_time = [
        (page.time is None or bool(period))
        and bool(chosen_steps(c, steps, "post") or comparison_of(c, comparers))
        for c in cards
    ]
    tables = []
    over_time = [c for c, needed in zip(cards, needs_time, strict=True) if needed]
    if over_time:
        on = available if available is not None else cards
        on = [replace(c, by=tuple(by)) for c in on] if by is not None else on
        found, _ = series(
            h,
            page,
            over_time,
            chosen,
            grids,
            steps=steps,
            min_count=min_count,
            comparers=comparers,
            available=on,
            population=population,
        )
        found = (
            found.filter(pl.col(page.time.name) == _date(_of_time(period)))
            if page.time is not None
            else found
        )
        for i, card in enumerate(over_time):
            one = found.filter(pl.col("card") == i).drop("card")
            tables.append(
                one.with_columns(
                    series=group_label(one, page, grouping_of(card), grids)
                )
            )
    for card, needed in zip(cards, needs_time, strict=True):
        if needed:
            continue
        in_period = card_histogram(h, page, card, chosen, steps, period=period or None)
        for stat in card.stats:
            table = by_group(
                in_period,
                page,
                stat,
                period,
                grouping_of(card),
                chosen,
                grids,
                min_count=min_count,
                params=card.params.get(stat),
                single=False,
                weight=card.weight,
            )
            tables.append(
                _named(
                    table,
                    page,
                    stat,
                    kind_name(page, card, stat, steps, chosen, comparers),
                    (),
                    prefix=False,
                )
            )
    return pl.concat(tables, how="diagonal_relaxed")


def _period(h: pl.DataFrame, page: Page, period: str | None) -> pl.DataFrame:
    """Return the rows of one period (every row without a time axis)."""
    if page.time is None or not period:
        return h
    return h.filter(pl.col(page.time.name) == _date(period))


def level_and_change(series: pl.DataFrame, page: Page, period: str) -> pl.DataFrame:
    """Return each group's value in ``period`` and its change since the reference period: ``series``, ``value``, ``change``, ``count``.

    ``series`` is a ``time_series`` table; groups without the reference period are left out.
    """
    time = time_of(page).name
    now_date = _date(period)
    keys = [c for c in ("card", "statistic", "series") if c in series.columns]
    now = series.filter(pl.col(time) == now_date).select(*keys, "value", "count")
    lagged = comparers_.lagged(
        series.select(*keys, time, "value"), time, keys, time_of(page).ref
    )  # by month, whatever the day
    before = lagged.filter(pl.col(time) == now_date).select(
        *keys, pl.col("ref").alias("before")
    )
    table = (
        now.join(before, on=keys)
        .with_columns(change=pl.col("value") - pl.col("before"))
        .drop("before")
    )
    return table


def compare_regions(
    page: Page, by: list[str], chosen: Mapping[str, list], grids: Mapping[str, str]
) -> tuple[list[str], bool]:
    """Return the grouping and whether the map's regions are restricted (then compared with all of them).

    With some regions selected on the map (not all), the grouping gets the map's axis
    first, so each region is its own line, named after it.
    """
    if page.map is None:
        return by, False
    axis = page.map.axis
    selected, every = len(chosen[axis]), len(page.values(axis, grids))
    restricted = 0 < selected < every
    if restricted and axis not in by:
        by = [axis, *by]
    return by, restricted


def panels(
    table: pl.DataFrame, page: Page, by: list[str], grids: Mapping[str, str]
) -> pl.DataFrame:
    """Add ``panel``, the group of the first axis of ``by``, and relabel ``series`` by the rest (one chart per group)."""
    first, rest = by[:1], by[1:]
    # without a further grouping, each panel's line is named after the panel's axis, or the statistic
    named = "statistic" in table.columns and table["statistic"].n_unique() > 1
    if rest:
        series = group_label(table, page, rest, grids)
        series = pl.col("statistic") + " · " + series if named else series
    else:
        series = pl.col("statistic") if named else pl.lit(page.facets[first[0]].title)
    return table.with_columns(
        panel=group_label(table, page, first, grids), series=series
    )


def with_reference(
    table: pl.DataFrame,
    reference: pl.DataFrame,
    page: Page,
    label: str,
    *,
    panelled: bool,
) -> pl.DataFrame:
    """Add the reference series (e.g. all regions together) under ``label``, in every panel if ``panelled``."""
    reference = reference.with_columns(
        series=pl.when(pl.col("series") == "all")
        .then(pl.lit(label))
        .otherwise(pl.lit(label + " · ") + pl.col("series"))
    )
    if panelled:
        reference = reference.join(
            table.select("panel").unique(maintain_order=True), how="cross"
        )
    columns = [
        *_time(page),
        "value",
        "series",
        *(["panel"] if panelled else []),
        *(
            c
            for c in ("fmt", "unit_label")
            if c in table.columns and c in reference.columns
        ),
    ]
    return pl.concat([table.select(columns), reference.select(columns)])


def counts(
    h: pl.DataFrame, page: Page, by: list[str], grids: Mapping[str, str]
) -> pl.DataFrame:
    """Return the weight per period and group, with ``series``."""
    return labelled(
        _weights(h, page, key_columns(h, [*_time(page), *by])),
        page,
        by,
        grids,
        _time(page),
    )


# ---------------------------------------------------------------------------
# Representations of the distribution (one period)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Over time: the whole distribution, percentiles, comparisons with the reference period
# ---------------------------------------------------------------------------


def _chart_table(table: pd.DataFrame, **columns: object) -> pl.DataFrame:
    """Return a binstats.charts table as Polars, with constant ``columns`` added."""
    return pl.from_pandas(table.assign(**columns))


def _band_edges(page: Page) -> list[float]:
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
        _band_edges(page),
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


def _ref(page: Page) -> dict:
    """Return the comparison along time with the page's reference period, as binstats takes it."""
    return {"along": time_of(page).name, "ref": time_of(page).ref}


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


# ---------------------------------------------------------------------------
# Decompositions and fixed composition
# ---------------------------------------------------------------------------

#: The parts of a decomposition, in drawing order, with their labels.
DECOMPOSITION_PARTS = {
    "composition": "Composition (shares of the groups)",
    "structure": "Within the groups",
}


def _parts(table: pl.DataFrame, page: Page, labels: Mapping[str, str]) -> pl.DataFrame:
    """Return a decomposition's per-group parts added up per period, long: the time axis, ``part``, ``contribution``, ``series``, ``rank``."""
    time = time_of(page).name
    summed = table.group_by(time).agg(pl.col(list(labels)).sum())
    long = summed.unpivot(
        list(labels), index=time, variable_name="part", value_name="contribution"
    )
    order = {p: n for n, p in enumerate(labels)}
    long = long.with_columns(
        series=pl.col("part").replace_strict(dict(labels), return_dtype=pl.String),
        rank=pl.col("part").replace_strict(order, return_dtype=pl.Int64),
    )
    return _as_date(long, page).sort("rank", time)


def decomposition(
    h: pl.DataFrame,
    page: Page,
    stat: str,
    group: str,
    chosen: Mapping[str, list],
    *,
    shapley: bool = False,
    params: Mapping[str, object] | None = None,
    weight: str | None = None,
) -> pl.DataFrame | None:
    """Return the change of ``stat`` since the reference period split into the groups' composition and their own change, per period.

    ``binstats.decompose_quantile`` / ``decompose_mean`` (or their Shapley versions)
    through the statistic's ``decompose``; None if the statistic has none. Columns as
    ``_parts``.
    """
    decompose = page.statistics()[stat].decompose
    if decompose is None:
        return None
    table = decompose(
        h,
        context(page, chosen, params, weight=weight),
        group=group,
        shapley=shapley,
        **_ref(page),
    )
    return _parts(table, page, DECOMPOSITION_PARTS)


#: What a group's part may be of the change: composition and within together, or one of them.
CHANGE_PARTS = {
    "both": ("composition", "structure"),
    "composition": ("composition",),
    "within": ("structure",),
}


def contributions_by_group(
    h: pl.DataFrame,
    page: Page,
    stat: str,
    group: str,
    chosen: Mapping[str, list],
    grids: Mapping[str, str],
    *,
    of: str = "level",
    part: str = "both",
    params: Mapping[str, object] | None = None,
    weight: str | None = None,
    top: int = 7,
) -> tuple[pl.DataFrame, float]:
    """Return each group's contribution per period, and the largest gap between the parts' sum and what they split.

    ``of``: ``"level"``, the statistic's value split into each group's part
    (``Statistic.split``: exact for a sum over groups); ``"change"``, its change since the
    reference period split into each group's composition and within parts
    (``Statistic.decompose``; ``part``: ``"both"``, ``"composition"`` or ``"within"``;
    exact for a mean, a counterfactual for a quantile), or, for a statistic that only
    splits, each group's part now less its part then (exact). Columns as ``top_groups``: the
    time axis, ``contribution``, ``series`` (the ``top`` largest groups and ``Other``),
    ``rank``. The gap compares the parts with the statistic itself (its value, or its
    change): zero where they add up exactly.
    """
    time = time_of(page).name
    statistic_ = page.statistics()[stat]
    found = context(page, chosen, params, single=True, weight=weight)
    if of == "level":
        table = _as_date(_split(statistic_)(h, [time], group, found), page)
        whole = _as_date(
            statistic(h, page, stat, [time], chosen, params, weight=weight), page
        ).select(time, whole="value")
    else:
        values = _as_date(
            statistic(h, page, stat, [time], chosen, params, weight=weight), page
        )
        whole = values.join(
            comparers_.lagged(values, time, [], time_of(page).ref), on=time
        ).select(time, whole=pl.col("value") - pl.col("ref"))
        if statistic_.decompose is not None:
            parts = _as_date(
                statistic_.decompose(
                    h,
                    found,
                    group=group,
                    along=time,
                    ref=time_of(page).ref,
                    shapley=False,
                ),
                page,
                f"{time}_ref",
            )
            table = parts.select(
                time,
                *key_columns(parts, [group]),
                contribution=pl.sum_horizontal(CHANGE_PARTS[part]),
            )
        else:  # a statistic that splits its value splits its change: each group's part now less its part then
            levels = _as_date(_split(statistic_)(h, [time], group, found), page).rename(
                {"contribution": "value"}
            )
            keys = key_columns(levels, [group])
            # a group that is there in one of the two periods only has a part of 0 in the other
            every = (
                levels.select(time)
                .unique()
                .join(levels.select(keys).unique(), how="cross")
            )
            levels = (
                every.join(
                    levels.with_columns(_there=True),
                    on=[time, *keys],
                    how="left",
                    nulls_equal=True,
                )
                .with_columns(value=pl.when("_there").then("value").otherwise(0.0))
                .drop("_there")
            )
            then = comparers_.lagged(levels, time, keys, time_of(page).ref)
            table = levels.join(
                then, on=[time, *keys], how="left", nulls_equal=True
            ).select(
                time, *keys, contribution=pl.col("value") - pl.col("ref").fill_null(0)
            )
            table = table.filter(pl.col(time).is_in(whole[time].implode()))
    sums = table.group_by(time).agg(pl.col("contribution").sum()).join(whole, on=time)
    gap = (
        float(
            sums.select((pl.col("contribution") - pl.col("whole")).abs().max()).item()
            or 0.0
        )
        if part == "both"
        else float("nan")
    )
    return top_groups(table, page, [group], grids, top=top), gap


def fixed_composition(
    h: pl.DataFrame,
    page: Page,
    stat: str,
    group: str,
    chosen: Mapping[str, list],
    *,
    params: Mapping[str, object] | None = None,
    weight: str | None = None,
) -> pl.DataFrame:
    """Return ``stat`` as it is and with the groups' shares of the weight held at the first period (``binstats.reweight``): the time axis, ``value``, ``series``."""
    time = time_of(page).name
    first = h[time].min()
    actual = _as_date(
        statistic(h, page, stat, [time], chosen, params, weight=weight), page
    )
    reweighted = binstats.reweight(
        h, group=group, ref=first, along=time, weight=weight or page.weight
    )
    fixed = _as_date(
        statistic(reweighted, page, stat, [time], chosen, params, weight=weight), page
    )
    title = page.facets[group].title.lower()
    table = pl.concat(
        [
            actual.select(time, "value", series=pl.lit("as it is")),
            fixed.select(
                time, "value", series=pl.lit(f"{title} shares held at {first:%Y-%m}")
            ),
        ]
    )
    return table.sort("series", time)


def variance_parts(
    h: pl.DataFrame, page: Page, variable: str, group: str
) -> pl.DataFrame:
    """Return the change of the variance since the reference period split into within and between groups (``binstats.decompose_variance``)."""
    table = binstats.decompose_variance(h, variable, group=group, **_ref(page))
    parts = [
        c
        for c in table.columns
        if c.startswith(("within", "between")) and not c.endswith("_ref")
    ]
    labels = {p: p.replace("_", " ").capitalize() for p in parts}
    return _parts(_as_date(table, page), page, labels)


def inequality_parts(
    h: pl.DataFrame, page: Page, variable: str, group: str
) -> pl.DataFrame:
    """Return the Theil index per period split into within and between groups (``binstats.decompose_inequality``): the time axis, ``part``, ``contribution``, ``series``, ``rank``."""
    time = time_of(page).name
    table = _as_date(
        binstats.decompose_inequality(h, variable, group=group, by=[time]), page
    )
    parts = [
        c for c in table.columns if c.startswith("theil_") and c != "theil_total"
    ] or [c for c in table.columns if c.startswith(("within", "between"))]
    labels = {p: p.replace("theil_", "").replace("_", " ").capitalize() for p in parts}
    return _parts(table, page, labels)


def growth_by_group(
    h: pl.DataFrame, page: Page, group: str, grids: Mapping[str, str], *, top: int = 7
) -> pl.DataFrame:
    """Return the growth of the total weight since the reference period split into the groups' contributions (``binstats.decompose_growth``).

    Columns: the time axis, ``contribution``, ``series`` (the ``top`` groups and
    ``Other``), ``rank``.
    """
    time = time_of(page).name
    table = _as_date(
        binstats.decompose_growth(h, page.weight, group=group, **_ref(page)), page
    )
    return top_groups(
        table.select(time, *key_columns(table, [group]), "contribution"),
        page,
        [group],
        grids,
        top=top,
    )


def top_groups(
    table: pl.DataFrame,
    page: Page,
    by: list[str],
    grids: Mapping[str, str],
    *,
    top: int = 7,
) -> pl.DataFrame:
    """Return each group's contribution per period: the ``top`` largest on average (in absolute value), the others added up as ``Other``."""
    time = time_of(page).name
    keys = key_columns(table, by)
    summed = labelled(
        table.group_by(time, *keys).agg(pl.col("contribution").sum()),
        page,
        by,
        grids,
        [time],
    )
    largest = (
        summed.group_by("series")
        .agg(pl.col("contribution").abs().mean().alias("size"))
        .sort("size", descending=True)["series"]
        .head(top)
        .to_list()
    )
    kept = summed.filter(pl.col("series").is_in(largest)).select(
        time, "contribution", "series"
    )
    other = (
        summed.filter(~pl.col("series").is_in(largest))
        .group_by(time)
        .agg(pl.col("contribution").sum())
        .with_columns(series=pl.lit("Other"))
    )
    order = {name: n for n, name in enumerate([*largest, "Other"])}
    combined = pl.concat([kept, other.select(kept.columns)]).with_columns(
        rank=pl.col("series").replace_strict(order, return_dtype=pl.Int64)
    )
    return combined.sort("rank", time)


# ---------------------------------------------------------------------------
# Contributions pages
# ---------------------------------------------------------------------------


def contributions(
    h: pl.DataFrame,
    page: Page,
    by: list[str],
    grids: Mapping[str, str],
    *,
    sa: bool = False,
) -> tuple[pl.DataFrame, int]:
    """Return the parts' contributions per period and group, and the number of series left raw.

    Columns: the time axis, the keys, ``part``, ``contribution``, ``series`` (part and
    group) and ``rank`` (the part's order). Seasonally adjusted additively, so the parts
    add up to the adjusted total.
    """
    content = contributions_of(page)
    result = content.func(h, key_columns(h, by))
    table = _as_date(
        pl.from_pandas(result) if isinstance(result, pd.DataFrame) else result, page
    )
    raw = 0
    if sa and page.seasonal_adjustment is not None:
        keys = ["part", *key_columns(h, by)]
        table = steps_.adjust(table, page, "contribution", keys, additive=True)
        raw = _left_raw(table, keys)
        table = table.drop("raw")
    part = pl.col("part").replace_strict(
        dict(content.parts), default="?", return_dtype=pl.String
    )
    series = (
        part
        if not by
        else pl.concat_str([part, group_label(table, page, by, grids)], separator=" · ")
    )
    rank = pl.col("part").replace_strict(
        {p: n for n, p in enumerate(content.parts)},
        default=len(content.parts),
        return_dtype=pl.Int64,
    )
    # the parts in their order, each split by the groups
    table = table.with_columns(rank=rank, series=series).sort(
        "rank", *key_columns(table, by), *_time(page)
    )
    return table, raw


def contributions_within(
    h: pl.DataFrame,
    page: Page,
    by: list[str],
    grids: Mapping[str, str],
    *,
    sa: bool = False,
    max_panels: int = 6,
) -> tuple[pl.DataFrame, int]:
    """Return the parts of each group's own change (its own total as base), with ``panel`` the group.

    Columns as ``contributions`` plus ``panel``. Only the ``max_panels`` largest groups
    are drawn (by the total at the reference if the page names its measures, else by
    weight); select groups in the filter to choose others.
    """
    keys = key_columns(h, by)
    measures = contributions_of(page).measures
    size = measures.total_b if measures is not None else page.weight
    largest = (
        h.group_by(keys)
        .agg(pl.col(size).sum())
        .sort(size, descending=True)
        .head(max_panels)
    )
    h = h.join(largest.select(keys), on=keys)
    tables, raw = [], 0
    for group, rows in h.group_by(keys, maintain_order=True):
        table, left_raw = contributions(rows, page, [], grids, sa=sa)
        raw += left_raw
        tables.append(
            table.with_columns(
                *[pl.lit(v).alias(k) for k, v in zip(keys, group, strict=True)]
            )
        )
    combined = pl.concat(tables, how="diagonal")
    combined = combined.with_columns(panel=group_label(combined, page, by, grids)).sort(
        *keys, "rank", *_time(page)
    )
    return combined, raw


def mean_parts(h: pl.DataFrame, page: Page, group: str) -> pl.DataFrame:
    """Return the growth of the mean per unit (total over units) split into the groups' composition and their own change.

    The two ends of the change (``t``, ``b``) are stacked along an axis ``side``
    (``binstats.concat``) and decomposed with ``binstats.decompose_mean``; the parts are
    divided by the mean at ``b``, so together they are the growth of the mean.
    Columns as ``_parts``.
    """
    m = cast("Measures", contributions_of(page).measures)  # offered with measures only
    time = time_of(page).name
    keys = [time, *key_columns(h, [group])]

    def side(units: str, total: str) -> pl.DataFrame:
        return h.group_by(keys).agg(
            count=pl.col(units).sum(), sum_mean=pl.col(total).sum()
        )

    sides = binstats.concat(
        {"t": side(m.units_t, m.total_t), "b": side(m.units_b, m.total_b)}, "side"
    )
    table = _as_date(
        binstats.decompose_mean(
            sides, "mean", along="side", ref="b", group=group, by=[time]
        ),
        page,
    )
    base = _as_date(
        side(m.units_b, m.total_b)
        .group_by(time)
        .agg(mean_b=pl.col("sum_mean").sum() / pl.col("count").sum()),
        page,
    )
    table = table.join(base, on=time).with_columns(
        pl.col("composition", "structure") / pl.col("mean_b")
    )
    return _parts(table, page, DECOMPOSITION_PARTS)


def parts_in_period(table: pl.DataFrame, page: Page, period: str) -> pl.DataFrame:
    """Return a contributions table's parts in ``period``, added up over the groups, in the parts' order: ``part``, ``contribution``."""
    in_period = table.filter(pl.col(time_of(page).name) == _date(period))
    return (
        in_period.group_by("part")
        .agg(pl.col("contribution").sum(), pl.col("rank").first())
        .sort("rank")
    )


# ---------------------------------------------------------------------------
# Regions and flows
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# The histogram itself
# ---------------------------------------------------------------------------


def described(h: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """Return the histogram's axes and measures with their kind and size (``binstats.describe``)."""
    table = binstats.describe(h)
    if isinstance(
        table, pd.DataFrame
    ):  # mixed types per column (numbers, dates, labels): as text
        table = pl.from_pandas(table.astype(str))
    return table


def unresolved(
    h: pl.DataFrame, page: Page, by: list[str], *, merge: Merge = NO_MERGE
) -> list[float]:
    """Return the display bins' edges at which some group cannot split its weight exactly (``binstats.unresolved``)."""
    content = distribution_of(page)
    edges = list(display_edges(page, h, merge))
    return binstats.unresolved(
        h, content.axis, edges, by=by or None, weight=page.weight
    )
