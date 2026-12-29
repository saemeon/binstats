"""Statistics over time and by group: the cards' series, their references and panels."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

import pandas as pd
import polars as pl

from .. import comparers as comparers_
from ..spec import Card, Comparer, Page, Reference, Step, distribution_of, time_of
from ._base import (
    _as_date,
    _date,
    _left_raw,
    _of_time,
    _period,
    _time,
    _weights,
    card_histogram,
    chosen_steps,
    comparison_of,
    group_label,
    grouping_of,
    key_columns,
    kind_name,
    labelled,
    statistic,
    step_context,
    unit,
)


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
