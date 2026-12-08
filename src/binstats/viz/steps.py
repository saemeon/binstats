"""Steps before and after a statistic (``spec.Step``), composed in a card: pure functions, no Dash.

A pre-step transforms the histogram a card's statistics are computed on (a population
of its own, the values within a statistic's region, a fixed composition); a post-step
transforms the statistic's table (seasonal adjustment, a moving mean). Comparisons with
a reference (a change, a growth rate, an index, a gap to another series or group) are
``comparers``. The step groups (``GROUPS``) are
functions of the page that return the steps it offers; ``offered`` lists a page's steps
in the groups' order, which is the order they apply in. ``app.build(steps=...)`` adds,
replaces or drops groups.
"""

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import cast

import pandas as pd
import polars as pl

from . import _core as binstats
from . import keys as keys_
from . import statistics as statistics_
from .spec import (
    Context,
    Control,
    Distribution,
    Grid,
    Page,
    Step,
    distribution_of,
    grids_of,
    labels_of,
    time_of,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def columns(h: pl.DataFrame, axes: tuple[str, ...] | list[str]) -> list[str]:
    """Return the columns of the axes (an interval axis has two)."""
    found = binstats.schema(h).axes
    return [c for axis in axes if axis in found for c in found[axis].columns]


def _context(context: Context, stat: str) -> Context:
    """Return a statistic's context from a step's: the card's parameters of that statistic if the card computes it, else the step's own (``<stat>.<key>``).

    So the range kept is the one the card's statistic is built on, as shaded.
    """
    if stat in context.stat_params:
        params = context.stat_params[stat]
    else:
        params = {
            key[len(stat) + 1 :]: value
            for key, value in context.params.items()
            if key.startswith(f"{stat}.")
        }
    return replace(context, params=dict(params), single=False)


def _time(context: Context) -> str:
    page = cast("Page", context.page)  # a step's context has its page
    return time_of(page).name


def _series_keys(table: pl.DataFrame, context: Context) -> list[str]:
    """Return the columns that name a series: the groups' and the part's (not the time axis)."""
    keys = [c for c in columns_of(table, context) if c != _time(context)]
    return [*keys, *(["part"] if "part" in table.columns else [])]


def columns_of(table: pl.DataFrame, context: Context) -> list[str]:
    """Return the key columns of a statistic's table: the time axis and the groups' columns present in it."""
    names = []
    for axis in context.keys:
        names += [c for c in (axis, f"{axis}_lo", f"{axis}_hi") if c in table.columns]
    return names


# ---------------------------------------------------------------------------
# Pre-steps: the histogram
# ---------------------------------------------------------------------------


def only(page: Page) -> dict[str, Step]:
    """Return per facet a step that keeps some of its values: a population of the card's own.

    An interval facet's values are the bins of the grid chosen for it, one checklist per
    grid (``values:<grid>``, shown while its grid is chosen); the histogram is on that
    grid, so its bins are kept or left out whole.
    """
    found = {}
    for axis, facet in page.facets.items():
        if facet.is_interval:
            _interval_only(page, axis, found)
            continue
        values = {str(v): label for v, label in labels_of(facet).items()}

        def apply(
            h: pl.DataFrame,
            context: Context,
            axis: str = axis,
            labels: Mapping = labels_of(facet),
        ) -> pl.DataFrame:
            kept = [
                v
                for v in labels
                if str(v) in set(context.param("values", tuple(str(v) for v in labels)))
            ]
            return h.filter(pl.col(axis).is_in(kept))

        def name(
            context: Context, title: str = facet.title, values: Mapping = values
        ) -> str:
            kept = [
                values[v] for v in context.param("values", tuple(values)) if v in values
            ]
            return f"{title.lower()}: {', '.join(kept) or 'none'}"

        control = Control("values", facet.title, "checklist", tuple(values), values)
        found[f"only:{axis}"] = Step(
            f"Only some: {facet.title.lower()}", "pre", apply, (control,), name
        )
    return found


def _grid_of(h: pl.DataFrame, axis: str, grids: Mapping[str, Grid]) -> str:
    """Return the grid a histogram's interval axis is on: the one whose lower edges are the stored ones, else the first that holds them all."""
    stored = set(h[f"{axis}_lo"].drop_nulls().to_list())
    exact = next(
        (name for name, grid in grids.items() if stored == set(grid.edges[:-1])), None
    )
    return exact or next(
        (name for name, grid in grids.items() if stored <= set(grid.edges)),
        next(iter(grids)),
    )


def _interval_only(page: Page, axis: str, found: dict[str, Step]) -> None:
    """Add the step that keeps some bins of an interval facet, on the grid chosen for it."""
    facet = page.facets[axis]
    grids = grids_of(facet)
    several = len(grids) > 1
    labels = {
        g: {repr(float(lo)): label for lo, label in grid.labels.items()}
        for g, grid in grids.items()
    }

    def apply(h: pl.DataFrame, context: Context) -> pl.DataFrame:
        grid = _grid_of(h, axis, grids)
        kept = [float(v) for v in context.param(f"values:{grid}", tuple(labels[grid]))]
        return h.filter(pl.col(f"{axis}_lo").is_in(kept))

    def name(context: Context) -> str:
        # the grids on which not every value is kept, with the values kept
        parts = []
        for g, values in labels.items():
            kept = [
                values[v]
                for v in context.param(f"values:{g}", tuple(values))
                if v in values
            ]
            if len(kept) < len(values):
                parts.append(", ".join(kept) or "none")
        return f"{facet.title.lower()}: {'; '.join(parts) or 'all'}"

    controls = tuple(
        Control(
            f"values:{g}",
            f"{facet.title} ({g})" if several else facet.title,
            "checklist",
            tuple(values),
            values,
            when=(keys_.grid(axis), (g,)) if several else None,
        )
        for g, values in labels.items()
    )
    found[f"only:{axis}"] = Step(
        f"Only some: {facet.title.lower()}", "pre", apply, controls, name
    )


def region(page: Page) -> dict[str, Step]:
    """Return the step that keeps the bins a statistic is built on (its region: the core, a fixed range, the untrimmed part, …), per group."""
    if not isinstance(page.content, Distribution):
        return {}
    statistics = page.statistics()
    with_region = {
        key: s.label for key, s in statistics.items() if s.region is not None
    }
    if not with_region:
        return {}
    first = "core" if "core" in with_region else next(iter(with_region))

    def apply(h: pl.DataFrame, context: Context) -> pl.DataFrame:
        stat = context.param("of", first)
        axis, by = (
            distribution_of(page).axis,
            [a for a in context.keys if a in binstats.schema(h).axes],
        )
        keys = columns(h, by)
        found = cast(  # the step offers statistics with a region only
            "pl.DataFrame",
            statistics_.region(statistics[stat], h, by, _context(context, stat)),
        )
        bounds = found.select(*keys, "lower", "upper")
        joined = (
            h.join(bounds, on=keys, nulls_equal=True)
            if keys
            else h.join(bounds, how="cross")
        )
        # the region is whole bins (``statistics.region``): the bins within it
        kept = joined.filter(
            (pl.col(f"{axis}_lo") >= pl.col("lower"))
            & (pl.col(f"{axis}_hi") <= pl.col("upper"))
        )
        return kept.drop("lower", "upper")

    def name(context: Context) -> str:
        stat = context.param("of", first)
        title = statistics[stat].title(_context(context, stat))
        return f"within the range of: {title.lower()}"

    # the chosen statistic's parameters, for its range: shown while it is chosen
    own = tuple(
        replace(
            c,
            key=f"{key}.{c.key}",
            label=f"{statistics[key].label} · {c.label}",
            when=("of", (key,)),
        )
        for key in with_region
        for c in statistics[key].controls
    )
    controls = (Control("of", "The range of", "select", first, with_region), *own)
    return {
        "region": Step(
            "Only the range a statistic is built on", "pre", apply, controls, name
        )
    }


def reweight(page: Page) -> dict[str, Step]:
    """Return the step that holds the shares of a facet's groups at the first period (``binstats.reweight``), within each group of the view's grouping."""
    groupable = [a for a in page.groupable if a not in page.always_by]
    if page.time is None or not groupable:
        return {}
    options = {a: page.facets[a].title for a in groupable}

    def apply(h: pl.DataFrame, context: Context) -> pl.DataFrame:
        # within each group the view computes by, the shares of the card's weight
        time, group = _time(context), context.param("group", groupable[0])
        within = columns(h, [a for a in context.keys if a not in (time, group)])
        parts = h.partition_by(within, maintain_order=True) if within else [h]
        reweighted = [
            binstats.reweight(
                part,
                group=group,
                ref=part[time].min(),
                along=time,
                weight=context.weight,
            )
            for part in parts
            if not part.is_empty()
        ]
        return pl.concat(reweighted, how="diagonal_relaxed") if reweighted else h

    def name(context: Context) -> str:
        return f"at the first period's composition by {options[context.param('group', groupable[0])].lower()}"

    control = Control("group", "Hold the shares of", "select", groupable[0], options)
    return {
        "reweight": Step(
            "Fixed composition", "pre", apply, (control,), name, history=True
        )
    }


# ---------------------------------------------------------------------------
# Post-steps: the statistic's table
# ---------------------------------------------------------------------------


def _method(page: Page) -> Callable:
    """Return the seasonal adjustment of a page that has one."""
    return cast(
        "Callable", page.seasonal_adjustment
    )  # the step is offered with a method only


def adjust(
    table: pl.DataFrame,
    page: Page,
    value: str,
    keys: list[str],
    *,
    additive: bool = False,
) -> pl.DataFrame:
    """Seasonally adjust ``value`` per series of ``keys`` with the page's method; a series it cannot adjust (``ValueError``: too short, a gap) stays raw (``raw``)."""
    time = time_of(page).name
    if table.is_empty():  # nothing to adjust (e.g. a card's population is empty)
        return table.with_columns(raw=pl.lit(False))
    frame = table.to_pandas()
    frame[time] = pd.to_datetime(frame[time])
    series = frame.groupby(keys, dropna=False, sort=False) if keys else [(None, frame)]
    adjusted = []
    for _, one in series:
        one = one.sort_values(time)
        try:
            one = _method(page)(one, value, additive=additive)
            one[value] = one.pop(f"{value}_sa")
            one["raw"] = False
        except ValueError:
            one["raw"] = True
        adjusted.append(one)
    result = pl.from_pandas(pd.concat(adjusted, ignore_index=True)).with_columns(
        pl.col(time).cast(pl.Date)
    )
    return result


#: The key of the seasonal adjustment, the step the page's switch adds to every card (``state.cascade``).
SEASONAL = "sa"


def seasonal(page: Page) -> dict[str, Step]:
    """Return the seasonal adjustment, where the page has a method."""
    if page.time is None or page.seasonal_adjustment is None:
        return {}

    def apply(table: pl.DataFrame, context: Context) -> pl.DataFrame:
        return adjust(table, page, "value", _series_keys(table, context))

    return {SEASONAL: Step("Seasonally adjusted", "post", apply)}


def month_index(time: str) -> pl.Expr:
    """Return a period's month as a number (year x 12 + month), whatever its day: month arithmetic for month-start and month-end dates alike."""
    return pl.col(time).dt.year().cast(pl.Int64) * 12 + pl.col(time).dt.month().cast(
        pl.Int64
    )


def calendar(table: pl.DataFrame, time: str) -> list[int] | None:
    """Return every month from the table's first period to its last at its frequency (``month_index``), or None where it is not monthly (two periods in one month)."""
    months = table.select(month_index(time).unique().sort()).to_series()
    if months.is_empty() or table[time].n_unique() != months.len():
        return None
    step = int(months.diff().drop_nulls().min() or 1)  # ty: ignore[invalid-argument-type]  # polars types Series.min as any literal; month indices are integers
    return list(range(int(months[0]), int(months[-1]) + 1, step))


def _complete(table: pl.DataFrame, context: Context) -> pl.DataFrame:
    """Return every series on the whole calendar (``calendar``), a missing month as a row with a null value (and no date), in time order; not monthly: as it is."""
    time, keys = _time(context), _series_keys(table, context)
    months = calendar(table, time)
    if months is None:
        return table.sort(*keys, time)
    indexed = table.with_columns(_month=month_index(time))
    periods = pl.DataFrame({"_month": months}, schema={"_month": pl.Int64})
    grid = indexed.select(keys).unique().join(periods, how="cross") if keys else periods
    completed = grid.join(indexed, on=[*keys, "_month"], how="left", nulls_equal=True)
    return completed.sort(*keys, "_month").drop("_month")


def smoothing(page: Page) -> dict[str, Step]:
    """Return the moving mean over the last periods of the calendar (a missing period leaves the windows over it empty)."""
    if page.time is None:
        return {}

    def apply(table: pl.DataFrame, context: Context) -> pl.DataFrame:
        window = int(context.param("window", 3))
        keys = _series_keys(table, context)
        mean = pl.col("value").rolling_mean(window, min_samples=window)
        completed = _complete(table, context)
        rolled = completed.with_columns(value=mean.over(keys) if keys else mean)
        # back to the periods the series had (the months added have no date)
        return rolled.filter(pl.col(_time(context)).is_not_null())

    def name(context: Context) -> str:
        return f"{int(context.param('window', 3))}-period mean"

    control = Control(
        "window",
        "Periods",
        "slider",
        3,
        min=2,
        max=12,
        step=1,
        marks={3: "3", 6: "6", 12: "12"},
    )
    return {"rolling": Step("Moving mean", "post", apply, (control,), name)}


#: The step groups, in the order the steps apply: each a function of the page that
#: returns the steps it offers. ``app.build(steps=...)`` adds groups, replaces them, or
#: drops them (``None``); passing the groups in another order changes the order.
GROUPS: Mapping[str, Callable[[Page], dict[str, Step]]] = {
    "only": only,
    "region": region,
    "reweight": reweight,
    "seasonal": seasonal,
    "smoothing": smoothing,
}


def merged(extra: Mapping[str, Callable | None] | None) -> dict[str, Callable]:
    """Return the step groups with ``extra`` added or replacing those of the same name; ``None`` drops a group."""
    groups = dict(GROUPS)
    for name, group in (extra or {}).items():
        if group is None:
            groups.pop(name, None)
        else:
            groups[name] = group
    return groups


def offered(
    page: Page, groups: Mapping[str, Callable[[Page], dict[str, Step]]] | None = None
) -> dict[str, Step]:
    """Return every step a page offers, in the order they apply."""
    found = {}
    for group in (GROUPS if groups is None else groups).values():
        found.update(group(page))
    return found
