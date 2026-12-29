"""Changes and levels split into parts: decompositions, fixed composition, contributions."""

from collections.abc import Mapping
from typing import cast

import pandas as pd
import polars as pl

from .. import _core as binstats
from .. import comparers as comparers_
from .. import steps as steps_
from ..spec import Measures, Page, contributions_of, time_of
from ._base import (
    _as_date,
    _date,
    _left_raw,
    _ref,
    _split,
    _time,
    context,
    group_label,
    key_columns,
    labelled,
    statistic,
)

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
